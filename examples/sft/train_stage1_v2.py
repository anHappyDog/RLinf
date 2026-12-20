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

"""High-MFU Stage 1 V2 DDP trainer with torch.compile and health checks."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.v2.dataset_v2 import (  # noqa: E402
    EpisodeWindowSampler,
    MultiSourceWindowSampler,
    Stage1V2Dataset,
    collate_stage1_v2,
    prepare_gpu_batch,
    resolve_degradation_mode,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (  # noqa: E402
    ENCODER_TYPES,
    OBJECTIVES,
    ORACLE_MODES,
    Stage1V2Config,
    Stage1V2Dynamics,
)

_LOSS_KEYS: tuple[str, ...] = (
    "loss",
    "loss_flow",
    "loss_boundary",
    "loss_saturation",
    "loss_strain",
)
_DIAG_KEYS: tuple[str, ...] = (
    "loss_flow_sim",
    "loss_flow_real",
    "loss_boundary_sim",
    "loss_boundary_real",
    "real_frac",
    "sup_valid_frac_real",
)
_ALL_METRIC_KEYS: tuple[str, ...] = _LOSS_KEYS + _DIAG_KEYS


class _TrainLossModule(nn.Module):
    """Thin wrapper routing ``compute_loss`` through ``forward`` for DDP + compile."""

    def __init__(self, core: Stage1V2Dynamics) -> None:
        super().__init__()
        self.core = core

    def forward(
        self, batch: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return self.core.compute_loss(batch)


def _init_distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _strip_prefixes(name: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in ("module.", "_orig_mod.", "core."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                changed = True
    return name


def _clean_state_dict(model: Stage1V2Dynamics) -> dict[str, torch.Tensor]:
    """Extract unwrapped CPU state_dict with any ``_orig_mod.`` / ``module.`` / ``core.`` stripped."""
    return {
        _strip_prefixes(k): v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
    }


def _update_ema(
    ema_state: dict[str, torch.Tensor],
    raw_model: Stage1V2Dynamics,
    decay: float,
    step: int,
) -> None:
    """In-place GPU EMA update with warmup-capped decay (zero CPU-GPU sync)."""
    eff_decay = min(decay, (1.0 + float(step)) / (10.0 + float(step)))
    one_minus = 1.0 - eff_decay
    with torch.no_grad():
        for k, cur_v in raw_model.state_dict().items():
            name = _strip_prefixes(k)
            ema_v = ema_state[name]
            if ema_v.is_floating_point():
                ema_v.lerp_(cur_v.detach().to(dtype=ema_v.dtype), one_minus)
            else:
                ema_v.copy_(cur_v.detach())


def _parse_csv_paths(raw_args: list[str] | None) -> list[Path]:
    if not raw_args:
        return []
    out: list[Path] = []
    for tok in raw_args:
        for part in tok.split(","):
            s = part.strip()
            if s:
                out.append(Path(s).resolve())
    return out


def _parse_csv_floats(raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_stride_choices(raw: str) -> tuple[int, ...]:
    vals = [max(1, int(x.strip())) for x in raw.split(",") if x.strip()]
    return tuple(sorted(set(vals))) if vals else (1,)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_ckpt_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="High-MFU Stage 1 V2/V3 DDP trainer.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument(
        "--real-data-dirs",
        type=str,
        nargs="*",
        default=None,
        help="Optional real dataset directories (space- or comma-separated).",
    )
    ap.add_argument(
        "--real-splits",
        type=str,
        default="train",
        help="Split name(s) for --real-data-dirs (single or comma-separated).",
    )
    ap.add_argument(
        "--real-dir-weights",
        type=str,
        default=None,
        help="Optional comma-separated weights matching --real-data-dirs (e.g. '0.4,0.6').",
    )
    ap.add_argument(
        "--real-mix-ratio",
        type=float,
        default=0.0,
        help="Per-batch fraction of real windows (0.0 = pure sim).",
    )
    ap.add_argument("--stride-choices", type=str, default="1,2")
    ap.add_argument("--edge-clamp-prob", type=float, default=0.15)
    ap.add_argument("--encoder", choices=ENCODER_TYPES, default="m1_sparse_voxel")
    ap.add_argument("--objective", choices=OBJECTIVES, default="cfm")
    ap.add_argument("--use-motion-slots", action="store_true")
    ap.add_argument("--oracle-mode", choices=ORACLE_MODES, default="cmd_only")
    ap.add_argument("--degradation-mode", type=str, default="train_mix")
    ap.add_argument(
        "--origin-mode",
        choices=("agent_anchored", "scene_median", "workspace"),
        default="agent_anchored",
    )
    ap.add_argument("--workspace-anchor", type=float, nargs=3, default=(0.45, 0.0, 0.0))
    ap.add_argument("--no-augment-yaw", action="store_true")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--hist-len", type=int, default=4)
    ap.add_argument("--num-register-tokens", type=int, default=4)
    ap.add_argument("--no-coarse-full-res", action="store_true")
    ap.add_argument("--huber-beta", type=float, default=0.6)
    ap.add_argument("--slot-residual-cap-m", type=float, default=0.015)
    ap.add_argument("--real-gt-bnd-noise-m", type=float, default=0.003)
    ap.add_argument("--num-queries", type=int, default=128)
    ap.add_argument("--num-scene-pts", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--cache-episodes", type=int, default=128)
    ap.add_argument("--block-episodes", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", type=str, default="default")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run Stage 1 V2/V3 training."""
    args = _parse_args(argv)
    rank, world_size, local_rank, device = _init_distributed()
    is_main = rank == 0
    out_dir = args.out_dir.resolve()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        _seed_everything(args.seed + rank * 1009)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats(device)

        cfg = Stage1V2Config(
            encoder_type=args.encoder,
            objective=args.objective,
            use_motion_slots=args.use_motion_slots,
            oracle_mode=args.oracle_mode,
            dim=args.dim,
            heads=args.heads,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            horizon=args.horizon,
            hist_len=args.hist_len,
            num_register_tokens=args.num_register_tokens,
            coarse_full_res=not args.no_coarse_full_res,
            huber_beta=args.huber_beta,
            slot_residual_cap_m=args.slot_residual_cap_m,
            real_gt_bnd_noise_m=args.real_gt_bnd_noise_m,
        )

        resolved_deg = resolve_degradation_mode(args.degradation_mode)
        stride_choices = _parse_stride_choices(args.stride_choices)
        sim_dataset = Stage1V2Dataset(
            args.data_dir,
            split=args.split,
            hist_len=cfg.hist_len,
            horizon=cfg.horizon,
            max_episodes=args.max_episodes if args.max_episodes > 0 else None,
            cache_episodes=args.cache_episodes,
            need_future_depth=False,
            training=True,
            stride_choices=stride_choices,
            edge_clamp_prob=args.edge_clamp_prob,
        )

        real_dirs = _parse_csv_paths(args.real_data_dirs)
        real_weights = _parse_csv_floats(args.real_dir_weights)
        real_datasets: list[Stage1V2Dataset] = []
        if real_dirs and args.real_mix_ratio > 0.0:
            raw_splits = [s.strip() for s in args.real_splits.split(",") if s.strip()]
            if len(raw_splits) == 1:
                real_splits = raw_splits * len(real_dirs)
            elif len(raw_splits) == len(real_dirs):
                real_splits = raw_splits
            else:
                raise ValueError(
                    f"--real-splits count ({len(raw_splits)}) must be 1 or match "
                    f"--real-data-dirs count ({len(real_dirs)})"
                )
            for r_dir, r_split in zip(real_dirs, real_splits):
                real_datasets.append(
                    Stage1V2Dataset(
                        r_dir,
                        split=r_split,
                        hist_len=cfg.hist_len,
                        horizon=cfg.horizon,
                        max_episodes=args.max_episodes
                        if args.max_episodes > 0
                        else None,
                        cache_episodes=args.cache_episodes,
                        need_future_depth=False,
                        training=True,
                        stride_choices=stride_choices,
                        edge_clamp_prob=args.edge_clamp_prob,
                        is_real_obs_override=True,
                    )
                )

        block_eps = min(args.block_episodes, max(1, args.cache_episodes // 2))
        train_dataset: Dataset[dict[str, Any]]
        sampler: Sampler[int]
        if real_datasets:
            eff_bs = max(2, args.batch_size)
            train_dataset = ConcatDataset([sim_dataset, *real_datasets])
            sampler = MultiSourceWindowSampler(
                sim_dataset,
                real_datasets,
                batch_size=eff_bs,
                real_mix_ratio=args.real_mix_ratio,
                real_dir_weights=real_weights,
                block_episodes=block_eps,
                shuffle=True,
                seed=args.seed,
                rank=rank,
                world_size=world_size,
            )
            drop_last = True
        else:
            train_dataset = sim_dataset
            sampler = EpisodeWindowSampler(
                sim_dataset,
                block_episodes=block_eps,
                shuffle=True,
                seed=args.seed,
                rank=rank,
                world_size=world_size,
            )
            eff_bs = min(args.batch_size, max(1, len(sampler)))
            drop_last = len(sampler) >= eff_bs

        loader_kwargs: dict[str, Any] = {
            "batch_size": eff_bs,
            "sampler": sampler,
            "num_workers": args.num_workers,
            "collate_fn": collate_stage1_v2,
            "pin_memory": device.type == "cuda",
            "drop_last": drop_last,
        }
        if args.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(train_dataset, **loader_kwargs)

        raw_model = Stage1V2Dynamics(cfg).to(device)
        start_step = 0
        ema_state: dict[str, torch.Tensor] | None = None
        if args.ema_decay > 0.0:
            ema_state = {
                _strip_prefixes(k): v.detach().clone()
                for k, v in raw_model.state_dict().items()
            }

        if args.resume is not None:
            ckpt_in = torch.load(
                args.resume.resolve(), map_location="cpu", weights_only=False
            )
            raw_sd = ckpt_in["model"] if "model" in ckpt_in else ckpt_in
            raw_model.load_state_dict(
                {_strip_prefixes(k): v for k, v in raw_sd.items()}, strict=True
            )
            start_step = int(ckpt_in.get("step", 0))
            if ema_state is not None:
                src_ema = ckpt_in.get("ema_state_dict") or raw_sd
                for k, v in src_ema.items():
                    nk = _strip_prefixes(k)
                    if nk in ema_state:
                        ema_state[nk].copy_(
                            v.to(device=device, dtype=ema_state[nk].dtype)
                        )

        train_mod: nn.Module = _TrainLossModule(raw_model)
        if args.compile:
            train_mod = torch.compile(train_mod, mode=args.compile_mode)
        if world_size > 1:
            train_mod = DDP(
                train_mod,
                device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )

        use_fused_opt = device.type == "cuda"
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=use_fused_opt,
        )
        n_params = sum(p.numel() for p in raw_model.parameters())
        ws_anchor = (
            float(args.workspace_anchor[0]),
            float(args.workspace_anchor[1]),
            float(args.workspace_anchor[2]),
        )
        augment_yaw = not args.no_augment_yaw
        total_real_windows = sum(len(ds) for ds in real_datasets)
        if is_main:
            print(
                f"[train_stage1_v2] world={world_size} device={device} "
                f"params={n_params / 1e6:.2f}M sim_win={len(sim_dataset)} "
                f"real_win={total_real_windows} real_mix={args.real_mix_ratio:.2f} "
                f"enc={cfg.encoder_type} obj={cfg.objective} "
                f"slots={cfg.use_motion_slots} oracle={cfg.oracle_mode} "
                f"bs={eff_bs} ema={args.ema_decay} compile={args.compile} "
                f"start_step={start_step}",
                flush=True,
            )

        epoch = 0
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)  # type: ignore[attr-defined]
        loader_iter = iter(loader)

        def _next_raw_batch() -> dict[str, Any]:
            nonlocal epoch, loader_iter
            try:
                return next(loader_iter)
            except StopIteration:
                epoch += 1
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)  # type: ignore[attr-defined]
                loader_iter = iter(loader)
                return next(loader_iter)

        def _sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def _build_ckpt_payload(step_i: int) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "schema_version": "stage1_v3_ckpt",
                "step": step_i,
                "config": cfg.to_dict(),
                "model": _clean_state_dict(raw_model),
                "train_meta": {
                    "origin_mode": args.origin_mode,
                    "workspace_anchor": list(ws_anchor),
                    "num_queries": args.num_queries,
                    "num_scene_pts": args.num_scene_pts,
                    "degradation_mode": args.degradation_mode,
                    "ema_decay": args.ema_decay,
                    "real_data_dirs": [str(p) for p in real_dirs],
                    "real_dir_weights": real_weights,
                    "real_mix_ratio": args.real_mix_ratio,
                    "stride_choices": list(stride_choices),
                    "edge_clamp_prob": args.edge_clamp_prob,
                },
            }
            if ema_state is not None:
                payload["ema_state_dict"] = {
                    k: v.detach().cpu().contiguous() for k, v in ema_state.items()
                }
            return payload

        # Zero per-step .item() sync accumulators on GPU.
        acc_metrics = {
            k: torch.zeros((), device=device, dtype=torch.float32)
            for k in _ALL_METRIC_KEYS
        }
        acc_grad = torch.zeros((), device=device, dtype=torch.float32)
        acc_steps = 0

        win_data_s = 0.0
        win_prep_s = 0.0
        win_t0 = time.perf_counter()
        train_t0 = win_t0
        deg_mix_counts: dict[str, int] = {}

        history: list[dict[str, Any]] = []
        milestones: dict[str, dict[str, Any]] = {}
        raw_model.train()

        for step in range(start_step + 1, args.steps + 1):
            lr_now = _cosine_lr(
                step,
                args.steps,
                args.lr,
                min(args.warmup_steps, max(args.steps // 5, 1)),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            t_s0 = time.perf_counter()
            raw_batch = _next_raw_batch()
            t_d1 = time.perf_counter()
            win_data_s += t_d1 - t_s0

            step_rng_seed = (args.seed + rank * 1_000_003 + step * 97) & 0x7FFFFFFF
            gpu_batch = prepare_gpu_batch(
                raw_batch,
                device,
                encoder_type=cfg.encoder_type,
                degradation_mode=resolved_deg,
                augment_yaw=augment_yaw,
                training=True,
                oracle_mode=cfg.oracle_mode,
                origin_mode=args.origin_mode,
                workspace_anchor=ws_anchor,
                num_queries=args.num_queries,
                num_scene_pts=args.num_scene_pts,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                rng_seed=step_rng_seed,
            )
            eff_deg = str(gpu_batch.get("effective_degradation_mode", resolved_deg))
            deg_mix_counts[eff_deg] = deg_mix_counts.get(eff_deg, 0) + 1
            t_p1 = time.perf_counter()
            win_prep_s += t_p1 - t_d1

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                losses, _ = train_mod(gpu_batch)
                loss = losses["loss"]

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), args.grad_clip
            )
            optimizer.step()
            if ema_state is not None:
                _update_ema(ema_state, raw_model, args.ema_decay, step)

            with torch.no_grad():
                for k in _ALL_METRIC_KEYS:
                    acc_metrics[k] += losses[k].detach().float()
                acc_grad += grad_norm.detach().float()
                acc_steps += 1

            need_log = step in (start_step + 1, 50, 500, args.steps) or (
                args.log_every > 0 and step % args.log_every == 0
            )
            if need_log:
                _sync()
                win_elapsed = max(time.perf_counter() - win_t0, 1e-6)
                inv_n = 1.0 / float(max(acc_steps, 1))
                vals = {
                    k: float((acc_metrics[k] * inv_n).item()) for k in _ALL_METRIC_KEYS
                }
                gn_val = float((acc_grad * inv_n).item())
                if not math.isfinite(vals["loss"]):
                    raise RuntimeError(
                        f"Non-finite loss detected at step {step}: {vals} grad_norm={gn_val}"
                    )
                s_per_it = win_elapsed / float(max(acc_steps, 1))
                ms_per_it = 1000.0 * s_per_it
                data_wait_pct = 100.0 * win_data_s / win_elapsed
                prep_pct = 100.0 * win_prep_s / win_elapsed
                samples_per_s = (eff_bs * world_size) / max(s_per_it, 1e-6)
                peak_hbm_gb = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "step": step,
                    "lr": lr_now,
                    **{k: round(v, 5) for k, v in vals.items()},
                    "grad_norm": round(gn_val, 4),
                    "ms_per_it": round(ms_per_it, 2),
                    "s_per_it": round(s_per_it, 4),
                    "samples_per_s": round(samples_per_s, 2),
                    "data_wait_pct": round(data_wait_pct, 2),
                    "gpu_prep_pct": round(prep_pct, 2),
                    "peak_hbm_gb": round(peak_hbm_gb, 3),
                }
                history.append(row)
                if step in (50, 500):
                    milestones[f"step_{step}"] = row
                if is_main:
                    print(
                        f"[step {step:6d}/{args.steps}] "
                        f"loss={vals['loss']:.4f} flow_sim={vals['loss_flow_sim']:.4f} "
                        f"flow_real={vals['loss_flow_real']:.4f} "
                        f"bnd_sim={vals['loss_boundary_sim']:.4f} "
                        f"bnd_real={vals['loss_boundary_real']:.4f} "
                        f"str={vals['loss_strain']:.4f} "
                        f"rf={vals['real_frac']:.2f} sup_r={vals['sup_valid_frac_real']:.2f} "
                        f"gn={gn_val:.2f} lr={lr_now:.2e} {ms_per_it:.1f}ms/it "
                        f"({samples_per_s:.1f} samp/s, io={data_wait_pct:.1f}%, "
                        f"prep={prep_pct:.1f}%, hbm={peak_hbm_gb:.2f}GB)",
                        flush=True,
                    )
                for k in _ALL_METRIC_KEYS:
                    acc_metrics[k].zero_()
                acc_grad.zero_()
                acc_steps = 0
                win_data_s = 0.0
                win_prep_s = 0.0
                win_t0 = time.perf_counter()

            if (
                args.save_every > 0
                and step % args.save_every == 0
                and step < args.steps
                and is_main
            ):
                _save_ckpt_atomic(
                    out_dir / f"ckpt_step{step:06d}.pt", _build_ckpt_payload(step)
                )

        _sync()
        total_elapsed_s = time.perf_counter() - train_t0
        peak_hbm_gb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
            if device.type == "cuda"
            else 0.0
        )

        if is_main:
            ckpt_path = out_dir / "ckpt_final.pt"
            _save_ckpt_atomic(ckpt_path, _build_ckpt_payload(args.steps))
            summary = {
                "schema_version": "stage1_v3_train_summary",
                "data_dir": str(args.data_dir.resolve()),
                "split": args.split,
                "num_episodes": len(sim_dataset.ep_paths),
                "num_windows": len(sim_dataset),
                "real_data_dirs": [str(p) for p in real_dirs],
                "real_dir_weights": real_weights,
                "real_mix_ratio": args.real_mix_ratio,
                "num_real_windows": total_real_windows,
                "stride_choices": list(stride_choices),
                "edge_clamp_prob": args.edge_clamp_prob,
                "ema_decay": args.ema_decay,
                "world_size": world_size,
                "batch_size_per_rank": eff_bs,
                "global_batch_size": eff_bs * world_size,
                "steps": args.steps,
                "params": n_params,
                "config": cfg.to_dict(),
                "degradation_mode": resolved_deg,
                "degradation_mix_counts": deg_mix_counts,
                "origin_mode": args.origin_mode,
                "workspace_anchor": list(ws_anchor),
                "augment_yaw": augment_yaw,
                "compiled": bool(args.compile),
                "elapsed_s": round(total_elapsed_s, 2),
                "peak_hbm_gb": round(peak_hbm_gb, 3),
                "milestones": milestones,
                "final": history[-1] if history else {},
                "history": history,
                "ckpt_path": str(ckpt_path),
            }
            _write_json_atomic(out_dir / "train_summary.json", summary)
            print(f"[train_stage1_v2] saved {ckpt_path}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
