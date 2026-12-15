#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch DDP BF16 trainer for ``GeoExpert`` (EE-local 3D Geometry Expert)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.sft.collect_3d_expert_data import apply_extrinsic_jitter  # noqa: E402
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    OCC_SURFACE,
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
)
from rlinf.utils.logging import get_logger  # noqa: E402

LOGGER = get_logger()
_DEFAULT_DINOV2_PATH = "/mnt/public/daibo/models/dinov2-base"
_LUMA_W = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32).reshape(1, 3, 1, 1)
_STRIP_PREFIXES = ("_orig_mod.", "module.")


def _strip_key(key: str) -> str:
    clean = key
    while any(clean.startswith(p) for p in _STRIP_PREFIXES):
        for prefix in _STRIP_PREFIXES:
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
    return clean


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    raw = model
    while isinstance(raw, DDP) or hasattr(raw, "_orig_mod"):
        raw = raw.module if isinstance(raw, DDP) else raw._orig_mod
    return raw


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _augment_multiview_rgb(
    rgb_vchw: np.ndarray, rng: np.random.Generator, gray_prob: float = 0.25
) -> np.ndarray:
    """Apply photometric jitter across views without altering calibrated geometry."""
    x = np.asarray(rgb_vchw, dtype=np.float32)
    x = x * float(rng.uniform(0.65, 1.35)) + float(rng.uniform(-0.06, 0.06))
    mean = float(x.mean())
    x = (x - mean) * float(rng.uniform(0.65, 1.35)) + mean
    gain = rng.uniform(0.80, 1.20, size=(1, 3, 1, 1)).astype(np.float32)
    x = x * gain
    luma = (x * _LUMA_W).sum(axis=1, keepdims=True)
    x = luma + (x - luma) * float(rng.uniform(0.45, 1.55))
    if gray_prob > 0.0 and float(rng.random()) < gray_prob:
        x = np.repeat((x * _LUMA_W).sum(axis=1, keepdims=True), 3, axis=1)
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


class GeoExpertDataset(Dataset):
    """Dataset of procedural multi-view z-buffer voxel samples produced by collector."""

    def __init__(
        self,
        data_dir: str | Path,
        entries: list[dict[str, Any]],
        grid_dims: tuple[int, int, int],
        *,
        augment: bool = True,
        extrinsic_jitter_deg: float = 2.0,
        extrinsic_jitter_cm: float = 2.0,
        seed: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.entries = list(entries)
        self.grid_dims = tuple(int(d) for d in grid_dims)
        self.augment = bool(augment)
        self.extrinsic_jitter_deg = float(extrinsic_jitter_deg)
        self.extrinsic_jitter_cm = float(extrinsic_jitter_cm)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        entry = self.entries[index]
        data = np.load(self.data_dir / entry["file"])
        rng = np.random.default_rng([self.seed & 0xFFFFFFFF, self.epoch, index])

        rgb = np.transpose(data["rgb"], (0, 3, 1, 2)).astype(np.float32) / 255.0
        intr = data["intrinsics"].astype(np.float32)
        ee2cam = data["ee2cam"].astype(np.float32)
        if self.augment:
            rgb = _augment_multiview_rgb(rgb, rng)
            if self.extrinsic_jitter_deg > 0.0 or self.extrinsic_jitter_cm > 0.0:
                ee2cam = apply_extrinsic_jitter(
                    ee2cam,
                    rng,
                    max_rot_deg=self.extrinsic_jitter_deg,
                    max_trans_cm=self.extrinsic_jitter_cm,
                )

        occ_gt = data["occ_gt"].astype(np.int64)
        nx, ny, nz = self.grid_dims
        subcell_gt = np.zeros((3, nx * ny * nz), dtype=np.float32)
        normal_gt = np.zeros((3, nx * ny * nz), dtype=np.float32)
        flat_idx = data["surface_flat_idx"].astype(np.int64)
        if flat_idx.size > 0:
            subcell_gt[:, flat_idx] = data["surface_subcell"].astype(np.float32).T
            normal_gt[:, flat_idx] = data["surface_normal"].astype(np.float32).T

        return {
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb)),
            "intrinsics": torch.from_numpy(np.ascontiguousarray(intr)),
            "ee2cam": torch.from_numpy(np.ascontiguousarray(ee2cam)),
            "occ_gt": torch.from_numpy(occ_gt),
            "subcell_gt": torch.from_numpy(subcell_gt.reshape(3, nx, ny, nz)),
            "normal_gt": torch.from_numpy(normal_gt.reshape(3, nx, ny, nz)),
        }


def compute_geo_expert_loss(
    preds: dict[str, torch.Tensor],
    occ_gt: torch.Tensor,
    subcell_gt: torch.Tensor,
    normal_gt: torch.Tensor,
    *,
    occ_weights: torch.Tensor,
    w_subcell: float = 2.0,
    w_normal: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute class-balanced CE + surface Smooth-L1 subcell + surface 1-cos normal loss."""
    occ_logits = preds["occ_logits"].float()
    subcell_pred = preds["subcell_offset"].float()
    normal_pred = F.normalize(preds["normal_ee"].float(), dim=1, eps=1e-6)

    occ_loss = F.cross_entropy(occ_logits, occ_gt, weight=occ_weights)
    surf_mask = occ_gt == OCC_SURFACE
    if bool(surf_mask.any()):
        mask3 = surf_mask.unsqueeze(1).expand_as(subcell_pred)
        subcell_loss = F.smooth_l1_loss(
            subcell_pred[mask3], subcell_gt.float()[mask3], beta=0.1
        )
        gt_n = normal_gt.float()
        gt_norm = gt_n.norm(dim=1)
        n_valid = surf_mask & (gt_norm > 0.5)
        if bool(n_valid.any()):
            gt_unit = gt_n / gt_norm.clamp_min(1e-6).unsqueeze(1)
            cos = (normal_pred * gt_unit).sum(dim=1)[n_valid].clamp(-1.0, 1.0)
            normal_loss = (1.0 - cos).mean()
        else:
            normal_loss = normal_pred.sum() * 0.0
    else:
        subcell_loss = subcell_pred.sum() * 0.0
        normal_loss = normal_pred.sum() * 0.0

    total = occ_loss + float(w_subcell) * subcell_loss + float(w_normal) * normal_loss
    return total, {
        "loss": total.detach(),
        "occ_loss": occ_loss.detach(),
        "subcell_loss": subcell_loss.detach(),
        "normal_loss": normal_loss.detach(),
    }


def _surface_points_ee(
    occ_mask: np.ndarray, subcell: np.ndarray, grid: VoxelGrid
) -> np.ndarray:
    ijk = np.argwhere(occ_mask)
    if len(ijk) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    off = subcell[:, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T
    origin = np.asarray(grid.origin, dtype=np.float64)
    return origin[None, :] + (ijk.astype(np.float64) + 0.5 + off) * float(
        grid.voxel_size
    )


@torch.no_grad()
def evaluate_geo_expert(
    model: torch.nn.Module,
    val_loader: DataLoader,
    data_dir: Path,
    shift15_pairs: list[dict[str, Any]],
    grid: VoxelGrid,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Evaluate surface F1, 3D surface P50/P90 (cm), normal error, and +15 cm shift check."""
    raw = _unwrap_model(model)
    was_training = raw.training
    raw.eval()

    tp = fp = fn = 0
    dists_cm: list[np.ndarray] = []
    ang_errs: list[np.ndarray] = []

    for batch in val_loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        intr = batch["intrinsics"].to(device, non_blocking=True)
        ee2cam = batch["ee2cam"].to(device, non_blocking=True)
        occ_gt = batch["occ_gt"].numpy()
        sub_gt = batch["subcell_gt"].numpy()
        nrm_gt = batch["normal_gt"].numpy()

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
        ):
            out = raw(rgb, intr, ee2cam)
        pred_occ = out["occ_logits"].argmax(dim=1).cpu().numpy()
        pred_sub = out["subcell_offset"].float().cpu().numpy()
        pred_nrm = out["normal_ee"].float().cpu().numpy()

        for bi in range(pred_occ.shape[0]):
            p_s = pred_occ[bi] == OCC_SURFACE
            g_s = occ_gt[bi] == OCC_SURFACE
            tp += int(np.sum(p_s & g_s))
            fp += int(np.sum(p_s & (~g_s)))
            fn += int(np.sum((~p_s) & g_s))

            pts_g = _surface_points_ee(g_s, sub_gt[bi], grid)
            pts_p = _surface_points_ee(p_s, pred_sub[bi], grid)
            if len(pts_g) > 0 and len(pts_p) > 0:
                d_m, _ = cKDTree(pts_p).query(pts_g, k=1)
                dists_cm.append(np.asarray(d_m, dtype=np.float64) * 100.0)
            if np.any(g_s):
                ng = nrm_gt[bi][:, g_s].T
                np_ = pred_nrm[bi][:, g_s].T
                valid_n = np.linalg.norm(ng, axis=-1) > 0.5
                if np.any(valid_n):
                    cos = np.clip(
                        np.sum(ng[valid_n] * np_[valid_n], axis=-1), -1.0, 1.0
                    )
                    ang_errs.append(np.rad2deg(np.arccos(cos)))

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
    all_d = np.concatenate(dists_cm) if dists_cm else np.array([float("nan")])
    all_a = np.concatenate(ang_errs) if ang_errs else np.array([float("nan")])

    # Matched +15 cm shift check on validation pairs.
    dz_errs_cm: list[float] = []
    shift_d_cm: list[np.ndarray] = []
    for pair in shift15_pairs:
        centroids_pred: list[float] = []
        centroids_gt: list[float] = []
        for key in ("dz0", "dz15"):
            npz = np.load(data_dir / pair[key])
            rgb_t = (
                torch.from_numpy(np.transpose(npz["rgb"], (0, 3, 1, 2)))
                .unsqueeze(0)
                .float()
                .div(255.0)
                .to(device)
            )
            intr_t = torch.from_numpy(npz["intrinsics"]).unsqueeze(0).float().to(device)
            ec_t = torch.from_numpy(npz["ee2cam"]).unsqueeze(0).float().to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                out = raw(rgb_t, intr_t, ec_t)
            p_occ = out["occ_logits"][0].argmax(dim=0).cpu().numpy() == OCC_SURFACE
            p_sub = out["subcell_offset"][0].float().cpu().numpy()
            g_occ = npz["occ_gt"] == OCC_SURFACE
            sub_arr = np.zeros((3, int(np.prod(grid.dims))), dtype=np.float32)
            fidx = npz["surface_flat_idx"].astype(np.int64)
            if fidx.size > 0:
                sub_arr[:, fidx] = npz["surface_subcell"].astype(np.float32).T
            pts_p = _surface_points_ee(p_occ, p_sub, grid)
            pts_g = _surface_points_ee(g_occ, sub_arr.reshape(3, *grid.dims), grid)
            if len(pts_p) > 0 and len(pts_g) > 0:
                centroids_pred.append(float(pts_p[:, 2].mean()))
                centroids_gt.append(float(pts_g[:, 2].mean()))
                d_m, _ = cKDTree(pts_p).query(pts_g, k=1)
                shift_d_cm.append(np.asarray(d_m, dtype=np.float64) * 100.0)
        if len(centroids_pred) == 2:
            pred_dz = (centroids_pred[1] - centroids_pred[0]) * 100.0
            gt_dz = (centroids_gt[1] - centroids_gt[0]) * 100.0
            dz_errs_cm.append(abs(pred_dz - gt_dz))

    if was_training:
        raw.train()
    return {
        "surface_f1": round(float(f1), 4),
        "surface_prec": round(float(prec), 4),
        "surface_rec": round(float(rec), 4),
        "surface_p50_cm": round(float(np.nanmedian(all_d)), 3),
        "surface_p90_cm": round(float(np.nanpercentile(all_d, 90)), 3)
        if np.any(np.isfinite(all_d))
        else float("nan"),
        "normal_err_deg": round(float(np.nanmedian(all_a)), 2),
        "shift15_p50_cm": round(float(np.nanmedian(np.concatenate(shift_d_cm))), 3)
        if shift_d_cm
        else float("nan"),
        "shift15_delta_z_err_cm": round(float(np.mean(dz_errs_cm)), 3)
        if dz_errs_cm
        else float("nan"),
    }


def _cosine_warmup_lr(
    step: int, max_lr: float, min_lr: float, warmup: int, total: int
) -> float:
    if warmup > 0 and step <= warmup:
        return max_lr * float(step) / float(warmup)
    progress = min(max(float(step - warmup) / float(max(total - warmup, 1)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_param_groups(
    model: torch.nn.Module, *, lr: float, weight_decay: float, dinov2_lr_scale: float
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {
        ("main", True): [],
        ("main", False): [],
        ("dinov2", True): [],
        ("dinov2", False): [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        branch = "dinov2" if "dinov2." in _strip_key(name) else "main"
        buckets[(branch, p.ndim >= 2)].append(p)
    groups: list[dict[str, Any]] = []
    for (branch, decay), params in buckets.items():
        if not params:
            continue
        scale = float(dinov2_lr_scale) if branch == "dinov2" else 1.0
        groups.append(
            {
                "params": params,
                "lr": float(lr) * scale,
                "lr_scale": scale,
                "weight_decay": float(weight_decay) if decay else 0.0,
            }
        )
    return groups


def save_checkpoint(
    output_dir: Path, step: int, model: torch.nn.Module, cfg: GeoExpertConfig
) -> Path:
    """Save GeoExpert weights, config.json, and CHECKPOINT_COMPLETE.json atomically."""
    step_dir = output_dir / f"global_step_{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        step_dir / "config.json", json.dumps(cfg.to_dict(), indent=2) + "\n"
    )
    raw = _unwrap_model(model)
    state = {_strip_key(k): v.detach().cpu() for k, v in raw.state_dict().items()}
    tmp = step_dir / f"model.pt.tmp.{os.getpid()}"
    torch.save(state, tmp)
    os.replace(tmp, step_dir / "model.pt")
    marker = {
        "global_step": int(step),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_type": "GeoExpert",
    }
    _atomic_write_text(step_dir / "CHECKPOINT_COMPLETE.json", json.dumps(marker) + "\n")
    return step_dir


def _setup_distributed() -> tuple[int, int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, local_rank, world, device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for DDP 3D Geometry Expert training."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--dinov2-model-path", type=str, default=_DEFAULT_DINOV2_PATH)
    ap.add_argument("--unfreeze-dinov2-blocks", type=int, default=0)
    ap.add_argument("--dinov2-lr-scale", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--global-batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--occ-class-weights", type=float, nargs=3, default=[1.0, 8.0, 1.0])
    ap.add_argument("--w-subcell", type=float, default=2.0)
    ap.add_argument("--w-normal", type=float, default=1.0)
    ap.add_argument("--extrinsic-jitter-deg", type=float, default=2.0)
    ap.add_argument("--extrinsic-jitter-cm", type=float, default=2.0)
    ap.add_argument("--use-checkpoint", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--val-interval", type=int, default=500)
    ap.add_argument("--save-interval", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run DDP BF16 training and validation for ``GeoExpert``."""
    args = parse_args(argv)
    rank, local_rank, world, device = _setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    step_batch = args.micro_batch_size * world
    if args.global_batch_size % step_batch != 0:
        raise ValueError(
            f"global_batch_size ({args.global_batch_size}) must be divisible by "
            f"micro_batch_size * world ({step_batch})"
        )
    grad_accum = args.global_batch_size // step_batch

    data_dir = args.data_dir.expanduser().resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    grid = VoxelGrid(
        origin=tuple(float(v) for v in manifest["grid_origin"]),
        voxel_size=float(manifest["voxel_size"]),
        dims=tuple(int(v) for v in manifest["grid_dims"]),
    )
    train_ds = GeoExpertDataset(
        data_dir,
        manifest["train"],
        grid.dims,
        augment=True,
        extrinsic_jitter_deg=args.extrinsic_jitter_deg,
        extrinsic_jitter_cm=args.extrinsic_jitter_cm,
        seed=args.seed,
    )
    val_ds = GeoExpertDataset(
        data_dir,
        manifest.get("val", []),
        grid.dims,
        augment=False,
        extrinsic_jitter_deg=0.0,
        extrinsic_jitter_cm=0.0,
        seed=args.seed,
    )

    cfg = GeoExpertConfig(
        grid_origin=grid.origin,
        voxel_size=grid.voxel_size,
        grid_dims=grid.dims,
        dinov2_model_path=args.dinov2_model_path,
        freeze_dinov2=True,
        unfreeze_dinov2_blocks=args.unfreeze_dinov2_blocks,
        use_checkpoint=args.use_checkpoint,
    )
    model: torch.nn.Module = GeoExpert(cfg, load_pretrained=True).to(device)
    if world > 1:
        ddp_kw = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DDP(model, **ddp_kw)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "GeoExpert ready: total=%.2fM trainable=%.2fM frozen=%.2fM "
            "grid=%s vs=%.4f world=%d gbs=%d mbs=%d accum=%d train=%d val=%d",
            n_total / 1e6,
            n_train / 1e6,
            (n_total - n_train) / 1e6,
            grid.dims,
            grid.voxel_size,
            world,
            args.global_batch_size,
            args.micro_batch_size,
            grad_accum,
            len(train_ds),
            len(val_ds),
        )

    optimizer = torch.optim.AdamW(
        _build_param_groups(
            model,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dinov2_lr_scale=args.dinov2_lr_scale,
        ),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    sampler = (
        DistributedSampler(
            train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
        )
        if world > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= step_batch),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.micro_batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=(device.type == "cuda"),
    )

    occ_weights = torch.tensor(
        args.occ_class_weights, device=device, dtype=torch.float32
    )
    use_amp = device.type == "cuda" and args.precision == "bf16"
    metrics_path = args.output_dir / "train_metrics.jsonl"

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    train_ds.epoch = epoch
    data_iter = iter(train_loader)
    t_log = time.monotonic()
    last_log = 0

    model.train()
    for step in range(1, args.max_steps + 1):
        base_lr = _cosine_warmup_lr(
            step, args.lr, args.min_lr, args.warmup_steps, args.max_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = base_lr * float(group["lr_scale"])

        optimizer.zero_grad(set_to_none=True)
        accum = torch.zeros(4, device=device, dtype=torch.float64)

        for micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                train_ds.epoch = epoch
                data_iter = iter(train_loader)
                batch = next(data_iter)

            rgb = batch["rgb"].to(device, non_blocking=True)
            intr = batch["intrinsics"].to(device, non_blocking=True)
            ee2cam = batch["ee2cam"].to(device, non_blocking=True)
            occ_gt = batch["occ_gt"].to(device, non_blocking=True)
            sub_gt = batch["subcell_gt"].to(device, non_blocking=True)
            nrm_gt = batch["normal_gt"].to(device, non_blocking=True)

            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and micro < grad_accum - 1
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                ):
                    preds = model(rgb, intr, ee2cam)
                    loss, m = compute_geo_expert_loss(
                        preds,
                        occ_gt,
                        sub_gt,
                        nrm_gt,
                        occ_weights=occ_weights,
                        w_subcell=args.w_subcell,
                        w_normal=args.w_normal,
                    )
                (loss / float(grad_accum)).backward()

            accum[0] += m["loss"].double() / grad_accum
            accum[1] += m["occ_loss"].double() / grad_accum
            accum[2] += m["subcell_loss"].double() / grad_accum
            accum[3] += m["normal_loss"].double() / grad_accum

        gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        finite = torch.isfinite(gnorm_t).to(device=device, dtype=torch.int32)
        if world > 1:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if bool(finite.item()):
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)

        if step in (1, args.max_steps) or (
            args.log_interval > 0 and step % args.log_interval == 0
        ):
            if world > 1:
                dist.all_reduce(accum, op=dist.ReduceOp.AVG)
            if is_main:
                dt = max(time.monotonic() - t_log, 1e-6)
                s_it = dt / float(max(step - last_log, 1))
                last_log = step
                hbm = (
                    torch.cuda.max_memory_allocated(device) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                rec = {
                    "step": step,
                    "lr": base_lr,
                    "loss": float(accum[0]),
                    "occ_loss": float(accum[1]),
                    "subcell_loss": float(accum[2]),
                    "normal_loss": float(accum[3]),
                    "grad_norm": float(gnorm_t)
                    if math.isfinite(float(gnorm_t))
                    else None,
                    "s_per_it": round(s_it, 3),
                    "peak_hbm_gb": round(hbm, 2),
                }
                LOGGER.info(
                    "step=%d/%d lr=%.2e loss=%.4f occ=%.4f sub=%.4f nrm=%.4f gnorm=%.3f s/it=%.3f hbm=%.2fGB",
                    step,
                    args.max_steps,
                    base_lr,
                    rec["loss"],
                    rec["occ_loss"],
                    rec["subcell_loss"],
                    rec["normal_loss"],
                    float(gnorm_t),
                    s_it,
                    hbm,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                t_log = time.monotonic()

        if len(val_ds) > 0 and (
            step == args.max_steps
            or (args.val_interval > 0 and step % args.val_interval == 0)
        ):
            if is_main:
                val_m = evaluate_geo_expert(
                    model,
                    val_loader,
                    data_dir,
                    manifest.get("shift15_pairs", []),
                    grid,
                    device,
                    use_amp,
                )
                LOGGER.info("val@%d: %s", step, json.dumps(val_m))
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": step, "val": val_m}) + "\n")
            if world > 1:
                dist.barrier()

        if step == args.max_steps or (
            args.save_interval > 0 and step % args.save_interval == 0
        ):
            if is_main:
                ckpt = save_checkpoint(args.output_dir, step, model, cfg)
                LOGGER.info("Saved GeoExpert checkpoint -> %s", ckpt)
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
