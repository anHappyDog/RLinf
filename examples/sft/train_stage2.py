#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clean GPU-resident trainer for Stage 2: cache builder, ExecutionAdapter (2A), and CFM Policy (2B).

Hard invariant: Stage 2 trains strictly on MuJoCo robot interaction data ONLY (zero SAPIEN training data).
SAPIEN PhysX 5 is strictly held out for zero-shot closed-loop evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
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
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.data import (  # noqa: E402
    _resolve_ep_entries,
    collate_stage1,
    extract_window,
    prepare_gpu_batch,
)
from rlinf.models.embodiment.dynamics3d.fk import (  # noqa: E402
    ee_local_delta_pose6d_to_boundary,
    online_tracked_fk,
)
from rlinf.models.embodiment.dynamics3d.model import (  # noqa: E402
    Stage1Config,
    Stage1Dynamics,
)
from rlinf.models.embodiment.dynamics3d.schema import (  # noqa: E402
    EE_MODE_PARALLEL_JAW,
    quat_wxyz_to_rotmat_torch,
)
from rlinf.models.embodiment.dynamics3d.stage2 import (  # noqa: E402
    STAGE2_ARCHS,
    STAGE2_ARMS,
    ExecutionAdapter,
    Stage2ActionPolicy,
    Stage2Config,
    pose_seq_to_action_chunk,
    soft_patch_weights,
)


def assert_no_sapien_training_source(data_dir: Path) -> None:
    """Hard guardrail: SAPIEN / ManiSkill data must NEVER enter Stage 2 training."""
    low = str(data_dir.resolve()).lower()
    for bad in ("sapien", "maniskill", "physx"):
        if bad in low:
            raise ValueError(
                f"Forbidden Stage 2 training source {data_dir!r}: contains {bad!r} "
                "(SAPIEN PhysX 5 is strictly held out for zero-shot closed-loop eval)."
            )


def _load_frozen_stage1(ckpt_path: Path, device: torch.device) -> Stage1Dynamics:
    ckpt = torch.load(ckpt_path.resolve(), map_location="cpu", weights_only=False)
    cfg = Stage1Config.from_dict(ckpt["config"])
    model = Stage1Dynamics(cfg).to(device).eval()
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _rot_z_quat_wxyz(q_wxyz: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Left-multiply quaternion ``q_wxyz [..., 4]`` by ``R_z(yaw)``."""
    half = 0.5 * yaw.float()
    cz, sz = torch.cos(half), torch.sin(half)
    w, x, y, z = q_wxyz.float().unbind(dim=-1)
    return torch.stack(
        (cz * w - sz * z, cz * x - sz * y, cz * y + sz * x, cz * z + sz * w), dim=-1
    )


def _rot_z_vec(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw.float()), torch.sin(yaw.float())
    while c.ndim < v.ndim - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    x, y, z = v.float().unbind(dim=-1)
    return torch.stack((c * x - s * y, s * x + c * y, z), dim=-1)


def _extract_stage2_samples(
    data_dir: Path,
    split: str,
    *,
    hist_len: int,
    horizon: int,
    max_samples: int,
    seed: int,
    ee_mode: str = EE_MODE_PARALLEL_JAW,
) -> list[dict[str, Any]]:
    """Extract MuJoCo ``cond_mode==2`` windows with hindsight 3D surface goals + actions."""
    paths, metas, _ = _resolve_ep_entries(data_dir, split)
    cand = [
        p
        for p, m in zip(paths, metas)
        if int(m.get("cond_mode", 2)) == 2 and str(m.get("ee_mode", ee_mode)) == ee_mode
    ]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cand))
    out: list[dict[str, Any]] = []
    n_quiet, quiet_cap = 0, max(1, int(max_samples * 0.15))

    for ei in order:
        if len(out) >= max_samples:
            break
        with np.load(cand[int(ei)], allow_pickle=False) as z:
            if int(z["cond_mode"]) != 2 or not bool(z["ee_valid_cmd"].all()):
                continue
            if "ee_mode" in z.files and str(z["ee_mode"].item()) != ee_mode:
                continue
            ep = {k: np.array(z[k]) for k in z.files}
        t_len = int(ep["depth_0p1mm"].shape[0])
        t_lo, t_hi = hist_len - 1, t_len - 1 - horizon
        if t_hi < t_lo:
            continue
        bp = ep["body_poses"].astype(np.float32)  # [T, M, 7]
        ts = rng.permutation(np.arange(t_lo, t_hi + 1))
        picked_ep = 0
        for t in ts:
            t_i = int(t)
            disp_m = bp[t_i + 1 : t_i + 1 + horizon, :, :3] - bp[t_i : t_i + 1, :, :3]
            max_by_body = np.linalg.norm(disp_m, axis=-1).max(axis=0)  # [M]
            best_b = int(np.argmax(max_by_body))
            peak_m = float(max_by_body[best_b])
            if peak_m < 0.010:
                if n_quiet >= quiet_cap:
                    continue
                n_quiet += 1
            w = extract_window(ep, t_i, hist_len, horizon, 1, False)
            w["ee_pose_cur_w"] = ep["ee_pose_obs"][t_i].astype(np.float32)
            w["ee_pose_cmd_fut_w"] = ep["ee_pose_cmd"][
                t_i + 1 : t_i + 1 + horizon
            ].astype(np.float32)
            w["grip_cur"] = np.array([ep["grip_obs"][t_i]], dtype=np.float32)
            w["grip_cmd_fut"] = ep["grip_cmd"][t_i + 1 : t_i + 1 + horizon].astype(
                np.float32
            )
            w["anchor_w"] = bp[t_i, best_b, :3].copy()
            w["goal_disp_w"] = disp_m[:, best_b, :].copy()
            out.append(w)
            picked_ep += 1
            if picked_ep >= 3 or len(out) >= max_samples:
                break
    return out


def ee_yaw_from_quat_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Extract canonical horizontal EE yaw ``atan2(R[1,0], R[0,0])`` with vertical-X fallback."""
    rot = quat_wxyz_to_rotmat_torch(q_wxyz)
    yaw_x = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    yaw_y = torch.atan2(rot[..., 1, 1], rot[..., 0, 1]) - 0.5 * math.pi
    return torch.where(rot[..., 2, 0].abs() > 0.9, yaw_y, yaw_x)


def build_stage2_cache(args: argparse.Namespace, device: torch.device) -> Path:
    """Build hash-keyed atomic GPU-resident Stage 2 cache using frozen Stage 1 once."""
    assert_no_sapien_training_source(args.data_dir)
    stage1 = _load_frozen_stage1(args.stage1_ckpt, device)
    cfg1 = stage1.config
    key_obj = {
        "stage1_ckpt": str(args.stage1_ckpt.resolve()),
        "stage1_mtime": int(args.stage1_ckpt.stat().st_mtime),
        "data_dir": str(args.data_dir.resolve()),
        "train_n": args.train_samples,
        "val_n": args.val_samples,
        "horizon": args.horizon,
        "num_queries": args.num_queries,
        "deg": args.degradation_mode,
        "se2_ee_yaw": True,
        "seed": args.seed,
    }
    digest = hashlib.sha256(
        json.dumps(key_obj, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_dir / f"stage2_cache_{digest}.pt"
    if cache_path.is_file() and not args.overwrite_cache:
        print(f"[stage2_cache] reusing existing {cache_path}", flush=True)
        return cache_path

    def _encode_split(
        split: str, n_samp: int, deg: str, seed_s: int
    ) -> dict[str, torch.Tensor]:
        t0 = time.perf_counter()
        raw_list = _extract_stage2_samples(
            args.data_dir,
            split,
            hist_len=cfg1.hist_len,
            horizon=args.horizon,
            max_samples=n_samp,
            seed=seed_s,
        )
        print(
            f"[stage2_cache] extracted {len(raw_list)} {split} windows in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        buckets: dict[str, list[torch.Tensor]] = {}
        bs = 64
        with torch.inference_mode():
            for bi in range(0, len(raw_list), bs):
                chunk = raw_list[bi : bi + bs]
                raw_b = collate_stage1(chunk)
                po_w = raw_b["ee_pose_cur_w"].to(device=device, dtype=torch.float32)
                ee_yaw = ee_yaw_from_quat_wxyz(po_w[:, 3:7])
                gb = prepare_gpu_batch(
                    raw_b,
                    device,
                    degradation_mode=deg,
                    training=False,
                    num_queries=args.num_queries,
                    fine_voxel_size=cfg1.fine_voxel_size,
                    max_fine_voxels=cfg1.max_fine_voxels,
                    fine_core_half=cfg1.fine_core_half,
                    coarse_grid_size=cfg1.coarse_grid_size,
                    coarse_half=cfg1.coarse_half,
                    rng_seed=seed_s + bi,
                    frame_yaw_override=ee_yaw,
                )
                with torch.amp.autocast(
                    device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    sm = stage1.encode_scene(gb)
                    hq = stage1.decoder.encode_base_queries(
                        sm,
                        gb["query_pts"],
                        gb["query_normals"],
                        gb["query_valid"],
                        gb["ee_pts_obs"],
                        gb["ee_normals_obs"],
                        gb["ee_radii_obs"],
                        gb["ee_valid_obs"],
                    )
                orig = gb["frame_origin"].float()
                yaw = gb["frame_yaw"].float()
                pc_w = raw_b["ee_pose_cmd_fut_w"].to(device=device, dtype=torch.float32)
                gc_f = raw_b["grip_cmd_fut"].to(device=device, dtype=torch.float32)
                act = pose_seq_to_action_chunk(po_w, pc_w, gc_f)
                po_loc = torch.cat(
                    (
                        _rot_z_vec(po_w[:, :3] - orig, -yaw),
                        _rot_z_quat_wxyz(po_w[:, 3:7], -yaw),
                    ),
                    dim=-1,
                )
                anc_loc = _rot_z_vec(
                    raw_b["anchor_w"].to(device=device, dtype=torch.float32) - orig,
                    -yaw,
                )
                gdisp_loc = _rot_z_vec(
                    raw_b["goal_disp_w"].to(device=device, dtype=torch.float32), -yaw
                )
                items = {
                    "voxel_pos": gb["voxel_pos"].to(torch.bfloat16),
                    "voxel_feat": gb["voxel_feat"].to(torch.bfloat16),
                    "voxel_valid": gb["voxel_valid"].bool(),
                    "h_q": hq.to(torch.bfloat16),
                    "global_latent": sm["global_latent"].to(torch.bfloat16),
                    "query_pts": gb["query_pts"].float(),
                    "query_valid": gb["query_valid"].bool(),
                    "ee_pose_cur_loc": po_loc.float(),
                    "grip_cur": raw_b["grip_cur"].to(
                        device=device, dtype=torch.float32
                    ),
                    "ee_pts_obs_hist": gb["ee_pts_hist"].float(),
                    "ee_pts_cmd_hist": gb["ee_pts_cmd_hist"].float(),
                    "ee_pts_obs": gb["ee_pts_obs"].float(),
                    "ee_normals_obs": gb["ee_normals_obs"].float(),
                    "ee_radii_obs": gb["ee_radii_obs"].float(),
                    "ee_valid_obs": gb["ee_valid_obs"].bool(),
                    "ee_pts_obs_fut": gb["ee_pts_obs_future"].float(),
                    "ee_pts_cmd_fut": gb["ee_pts_cmd_future"].float(),
                    "dt_s": gb["dt_s"].float(),
                    "action_chunk": act.float(),
                    "anchor_loc": anc_loc.float(),
                    "goal_disp": gdisp_loc.float(),
                }
                for k, v in items.items():
                    buckets.setdefault(k, []).append(v.cpu())
        return {k: torch.cat(vs, dim=0) for k, vs in buckets.items()}

    payload = {
        "meta": key_obj,
        "stage1_dim": cfg1.dim,
        "train": _encode_split(
            "train", args.train_samples, args.degradation_mode, args.seed
        ),
        "val": _encode_split(
            "val_ood_geom", args.val_samples, "clean", args.seed + 1000
        ),
    }
    tmp = cache_path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, cache_path)
    sz_mb = cache_path.stat().st_size / (1024.0**2)
    print(f"[stage2_cache] saved {cache_path} ({sz_mb:.1f} MB)", flush=True)
    return cache_path


def _to_gpu_dict(
    d: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


def _slice_batch(
    d: dict[str, torch.Tensor], idx: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {k: v.index_select(0, idx) for k, v in d.items()}


class _PolicyLossStep(nn.Module):
    """Thin nn.Module wrapper for PyTorch 2.6 torch.compile (no mutable Generator arg)."""

    def __init__(self, policy: Stage2ActionPolicy) -> None:
        super().__init__()
        self.policy = policy
        self.has_phys = policy.config.arm in ("B2", "B3")

    def forward(
        self,
        batch: dict[str, Any],
        stage1: Stage1Dynamics | None,
        adapter: ExecutionAdapter | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.policy.compute_loss(batch, stage1=stage1, adapter=adapter)
        if not self.has_phys:
            return out["loss"]
        return out["loss"], out["loss_phys"], out["loss_feas"]


def _strip_orig_mod(k: str) -> str:
    return k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _sample_goal_mask(
    bsz: int,
    sparse_row: torch.Tensor,
    ones_mat: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """50% dense trajectory [1..1], 50% sparse endpoint [0..0, 1] (zero per-step H2D sync)."""
    dense = (torch.rand((bsz,), device=sparse_row.device, generator=gen) < 0.5)[:, None]
    return torch.where(dense, ones_mat, sparse_row.expand(bsz, -1))


def _cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    p = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    return base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p)))


def train_adapter(args: argparse.Namespace, device: torch.device) -> None:
    """Train embodiment-agnostic Module 2A ExecutionAdapter on GPU-resident MuJoCo cache."""
    cache = torch.load(
        args.cache_path.resolve(), map_location="cpu", weights_only=False
    )
    assert_no_sapien_training_source(Path(cache["meta"]["data_dir"]))
    tr = _to_gpu_dict(cache["train"], device)
    va = _to_gpu_dict(cache["val"], device)
    n_tr, n_va = tr["action_chunk"].shape[0], va["action_chunk"].shape[0]

    adapter = ExecutionAdapter(
        hist_len=tr["ee_pts_obs_hist"].shape[1], dim=args.adapter_dim
    ).to(device)
    adapter_step: Any = (
        torch.compile(adapter, mode="reduce-overhead") if args.compile else adapter
    )
    opt = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.perf_counter()
    acc_loss = torch.zeros((), device=device)
    acc_n = 0

    for step in range(1, args.steps + 1):
        lr_now = _cosine_lr(step, args.steps, args.lr, min(150, args.steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        idx = torch.randint(0, n_tr, (args.batch_size,), device=device, generator=gen)
        b = _slice_batch(tr, idx)
        pose_c = b["ee_pose_cur_loc"].float()
        # Train on both exact FK_diff(a_gt) (75%) and stored ee_pts_cmd_fut (25%) for robustness.
        b_fk, _, _ = ee_local_delta_pose6d_to_boundary(
            pose_c[:, :3],
            quat_wxyz_to_rotmat_torch(pose_c[:, 3:7]),
            b["grip_cur"].float().squeeze(-1),
            b["action_chunk"].float(),
            grip_mode="width",
        )
        use_cmd = (torch.rand((args.batch_size,), device=device, generator=gen) < 0.25)[
            :, None, None, None
        ]
        b_in = torch.where(use_cmd, b["ee_pts_cmd_fut"].float(), b_fk)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            pred = adapter_step(
                b["ee_pts_obs_hist"],
                b["ee_pts_cmd_hist"],
                b_in,
                b["voxel_pos"],
                b["voxel_valid"],
            )
            loss = F.smooth_l1_loss(
                pred.float() * 100.0, b["ee_pts_obs_fut"].float() * 100.0, beta=0.5
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        acc_loss += loss.detach().float()
        acc_n += 1
        if step in (1, 50, 500, args.steps) or step % 500 == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(
                f"[adapter_2a step {step:4d}/{args.steps}] loss={(acc_loss / acc_n).item():.4f} el={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            acc_loss.zero_()
            acc_n = 0

    adapter.eval()
    with torch.inference_mode():
        e_cmd, e_trk, e_2a = [], [], []
        for s in range(0, n_va, 128):
            idx = torch.arange(s, min(s + 128, n_va), device=device)
            b = _slice_batch(va, idx)
            pose_c = b["ee_pose_cur_loc"].float()
            b_fk, _, _ = ee_local_delta_pose6d_to_boundary(
                pose_c[:, :3],
                quat_wxyz_to_rotmat_torch(pose_c[:, 3:7]),
                b["grip_cur"].float().squeeze(-1),
                b["action_chunk"].float(),
                grip_mode="width",
            )
            p_2a = adapter(
                b["ee_pts_obs_hist"],
                b["ee_pts_cmd_hist"],
                b_fk,
                b["voxel_pos"],
                b["voxel_valid"],
            )
            p_tr = online_tracked_fk(b["ee_pts_obs_hist"], b["ee_pts_cmd_hist"], b_fk)
            gt = b["ee_pts_obs_fut"].float()
            e_cmd.append((b_fk - gt).norm(dim=-1).mean(dim=(1, 2)))
            e_trk.append((p_tr - gt).norm(dim=-1).mean(dim=(1, 2)))
            e_2a.append((p_2a - gt).norm(dim=-1).mean(dim=(1, 2)))
        m_cmd = float(torch.cat(e_cmd).mean().item() * 1000.0)
        m_trk = float(torch.cat(e_trk).mean().item() * 1000.0)
        m_2a = float(torch.cat(e_2a).mean().item() * 1000.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "adapter_2a.pt"
    torch.save(
        {
            "hist_len": adapter.hist_len,
            "dim": adapter.dim,
            "state_dict": {
                _strip_orig_mod(k): v.cpu() for k, v in adapter.state_dict().items()
            },
            "val_mujoco_ood_mm": {
                "fk_cmd": round(m_cmd, 2),
                "tracked_fk": round(m_trk, 2),
                "adapter_2a": round(m_2a, 2),
            },
        },
        out_p,
    )
    print(
        f"[adapter_2a] DONE in {time.perf_counter() - t0:.1f}s | MuJoCo OOD mm: fk_cmd={m_cmd:.2f}, tracked_fk={m_trk:.2f}, adapter_2a={m_2a:.2f} -> {out_p}",
        flush=True,
    )


def train_policy(args: argparse.Namespace, device: torch.device) -> None:
    """Train Stage 2 Module 2B policy (DiT/DP3 x B0/B1/B2/B3) on GPU-resident MuJoCo cache."""
    cache = torch.load(
        args.cache_path.resolve(), map_location="cpu", weights_only=False
    )
    assert_no_sapien_training_source(Path(cache["meta"]["data_dir"]))
    tr = _to_gpu_dict(cache["train"], device)
    va = _to_gpu_dict(cache["val"], device)
    n_tr, n_va = tr["action_chunk"].shape[0], va["action_chunk"].shape[0]
    hor = tr["action_chunk"].shape[1]

    stage1 = (
        _load_frozen_stage1(args.stage1_ckpt, device)
        if args.arm in ("B2", "B3")
        else None
    )
    adapter = None
    if args.arm in ("B2", "B3"):
        a_ck = torch.load(
            args.adapter_ckpt.resolve(), map_location="cpu", weights_only=False
        )
        adapter = (
            ExecutionAdapter(hist_len=a_ck["hist_len"], dim=a_ck["dim"])
            .to(device)
            .eval()
        )
        adapter.load_state_dict(a_ck["state_dict"], strict=True)
        for p in adapter.parameters():
            p.requires_grad_(False)

    cfg = Stage2Config(
        horizon=hor,
        hist_len=tr["ee_pts_obs_hist"].shape[1],
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
        arch=args.arch,
        arm=args.arm,
        stage1_dim=int(cache["stage1_dim"]),
        num_queries=int(tr["h_q"].shape[1]),
        goal_anchor_radius_m=args.goal_anchor_radius_m,
        patch_min_z_m=args.patch_min_z_m,
        phys_tau_min=args.phys_tau_min,
        phys_loss_weight=args.phys_loss_weight if args.arm in ("B2", "B3") else 0.0,
        feas_loss_weight=args.feas_loss_weight if args.arm in ("B2", "B3") else 0.0,
    )
    policy = Stage2ActionPolicy(cfg).to(device)
    if cfg.arm == "B3":
        policy.set_b3_scramble_bank(va["h_q"][:8], va["global_latent"][:8])
    ema = {
        _strip_orig_mod(k): v.detach().clone() for k, v in policy.state_dict().items()
    }
    step_mod: nn.Module = _PolicyLossStep(policy)
    if args.compile:
        c_mode = "default" if cfg.arm in ("B2", "B3") else "reduce-overhead"
        step_mod = torch.compile(step_mod, mode=c_mode)
    opt = torch.optim.AdamW(
        policy.parameters(),
        lr=args.lr,
        weight_decay=1e-3,
        fused=(device.type == "cuda"),
    )
    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[train_stage2] arm={cfg.arm} arch={cfg.arch} seed={args.seed} params={n_params / 1e6:.2f}M n_tr={n_tr} bs={args.batch_size} steps={args.steps} l_phys={cfg.phys_loss_weight}",
        flush=True,
    )

    gen = torch.Generator(device=device).manual_seed(args.seed)
    sparse_row = torch.zeros((1, hor), device=device, dtype=torch.float32)
    sparse_row[0, -1] = 1.0
    ones_mat = torch.ones((args.batch_size, hor), device=device, dtype=torch.float32)
    zero_s = torch.zeros((), device=device, dtype=torch.float32)
    t_win = t0 = time.perf_counter()
    acc = {
        k: torch.zeros((), device=device)
        for k in ("loss", "loss_cfm", "loss_phys", "loss_feas")
    }
    acc_n = 0
    history: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        lr_now = _cosine_lr(step, args.steps, args.lr, min(200, args.steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        idx = torch.randint(0, n_tr, (args.batch_size,), device=device, generator=gen)
        b = _slice_batch(tr, idx)
        b["goal_mask"] = _sample_goal_mask(args.batch_size, sparse_row, ones_mat, gen)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            res = step_mod(b, stage1, adapter)
        if isinstance(res, tuple):
            loss_tot, loss_p, loss_f = res
        else:
            loss_tot = res
            loss_p = loss_f = zero_s
        loss_tot.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            eff = min(0.995, (1.0 + step) / (10.0 + step))
            for k, v in policy.state_dict().items():
                ck = _strip_orig_mod(k)
                if ck.startswith("scramble_"):
                    continue
                if ema[ck].is_floating_point():
                    ema[ck].lerp_(v.detach().to(ema[ck].dtype), 1.0 - eff)
                else:
                    ema[ck].copy_(v.detach())
            lt = loss_tot.detach().float()
            lp = loss_p.detach().float()
            lf = loss_f.detach().float()
            lc = lt - cfg.phys_loss_weight * lp - cfg.feas_loss_weight * lf
            acc["loss"] += lt
            acc["loss_cfm"] += lc
            acc["loss_phys"] += lp
            acc["loss_feas"] += lf
            acc_n += 1

        if step in (1, 50, 500, args.steps) or step % 500 == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            el = max(time.perf_counter() - t_win, 1e-6)
            vals = {k: float((acc[k] / acc_n).item()) for k in acc}
            ms_it = 1000.0 * el / acc_n
            row = {
                "step": step,
                **{k: round(v, 5) for k, v in vals.items()},
                "ms_it": round(ms_it, 2),
            }
            history.append(row)
            print(
                f"[s2 {cfg.arm}/{cfg.arch} s{args.seed} step {step:4d}/{args.steps}] loss={vals['loss']:.4f} cfm={vals['loss_cfm']:.4f} phys={vals['loss_phys']:.4f} feas={vals['loss_feas']:.4f} {ms_it:.1f}ms/it",
                flush=True,
            )
            for k in acc:
                acc[k].zero_()
            acc_n = 0
            t_win = time.perf_counter()

    # Held-out MuJoCo OOD offline eval (sparse endpoint goal + Stage 1 predicted goal alignment).
    policy.load_state_dict(ema, strict=True)
    policy.eval()
    eval_s1 = stage1 or _load_frozen_stage1(args.stage1_ckpt, device)
    eval_ad = adapter
    if (
        eval_ad is None
        and args.adapter_ckpt is not None
        and args.adapter_ckpt.is_file()
    ):
        a_ck = torch.load(
            args.adapter_ckpt.resolve(), map_location="cpu", weights_only=False
        )
        eval_ad = (
            ExecutionAdapter(hist_len=a_ck["hist_len"], dim=a_ck["dim"])
            .to(device)
            .eval()
        )
        eval_ad.load_state_dict(a_ck["state_dict"], strict=True)

    dpos_errs, grip_errs, phys_errs, amp_ratios = [], [], [], []
    with torch.inference_mode():
        g_ev = torch.Generator(device=device).manual_seed(args.seed + 777)
        for s in range(0, n_va, 128):
            idx = torch.arange(s, min(s + 128, n_va), device=device)
            b = _slice_batch(va, idx)
            gm = torch.zeros((idx.shape[0], hor), device=device)
            gm[:, -1] = 1.0  # sparse endpoint goal matching closed-loop deployment
            b["goal_mask"] = gm
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                a_pred = policy.sample(b, nfe=8, generator=g_ev)
            dpos_errs.append(
                (a_pred[..., :3] - b["action_chunk"][..., :3]).norm(dim=-1).mean(dim=1)
            )
            grip_errs.append(
                (a_pred[..., 9] - b["action_chunk"][..., 9]).abs().mean(dim=1)
            )
            gt_mag = b["action_chunk"][..., :3].sum(dim=1).norm(dim=-1)
            pr_mag = a_pred[..., :3].sum(dim=1).norm(dim=-1)
            mv = gt_mag > 0.03
            if mv.any():
                amp_ratios.append(pr_mag[mv] / gt_mag[mv])
            if eval_ad is not None:
                pose_c = b["ee_pose_cur_loc"].float()
                b_fk, b_n, b_r = ee_local_delta_pose6d_to_boundary(
                    pose_c[:, :3],
                    quat_wxyz_to_rotmat_torch(pose_c[:, 3:7]),
                    b["grip_cur"].float().squeeze(-1),
                    a_pred,
                    grip_mode="width",
                )
                b_ex = eval_ad(
                    b["ee_pts_obs_hist"],
                    b["ee_pts_cmd_hist"],
                    b_fk,
                    b["voxel_pos"],
                    b["voxel_valid"],
                )
                with torch.amp.autocast(
                    device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    pd = eval_s1.decoder.readout_horizon(
                        b["h_q"],
                        b["query_pts"],
                        b["query_valid"],
                        b["ee_pts_obs"],
                        b["ee_normals_obs"],
                        b["ee_radii_obs"],
                        b["ee_valid_obs"],
                        b_ex,
                        b_n,
                        b_r,
                        torch.ones(b_r.shape, device=device, dtype=torch.bool),
                        b["dt_s"],
                    )
                wq = soft_patch_weights(
                    b["query_pts"],
                    b["query_valid"],
                    b["anchor_loc"],
                    cfg.goal_anchor_radius_m,
                    min_z_m=cfg.patch_min_z_m,
                )
                pp = torch.einsum("bq,bqhd->bhd", wq, pd.float())[:, -1]
                phys_errs.append((pp - b["goal_disp"][:, -1]).norm(dim=-1))

    val_metrics = {
        "dpos_mm": round(float(torch.cat(dpos_errs).mean().item() * 1000.0), 3),
        "grip_mm": round(float(torch.cat(grip_errs).mean().item() * 1000.0), 3),
        "amp_ratio": round(float(torch.cat(amp_ratios).mean().item()), 3)
        if amp_ratios
        else 1.0,
        "s1_goal_end_mm": round(float(torch.cat(phys_errs).mean().item() * 1000.0), 2)
        if phys_errs
        else 0.0,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "ema_state_dict": {k: v.cpu() for k, v in ema.items()},
            "val_metrics": val_metrics,
        },
        args.out_dir / "policy_final.pt",
    )
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "params": n_params,
        "config": cfg.to_dict(),
        "seed": args.seed,
        "val_metrics": val_metrics,
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[train_stage2] DONE {cfg.arm}/{cfg.arch} s{args.seed} in {summary['elapsed_s']}s | val={val_metrics}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Clean GPU-resident Stage 2 trainer.")
    ap.add_argument(
        "--mode",
        choices=("build_cache", "train_adapter", "train_policy"),
        required=True,
    )
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/mnt/public/daibo/pickup/runs/stage2_cache"),
    )
    ap.add_argument("--cache-path", type=Path, default=None)
    ap.add_argument("--adapter-ckpt", type=Path, default=None)
    ap.add_argument("--overwrite-cache", action="store_true")
    ap.add_argument("--train-samples", type=int, default=16384)
    ap.add_argument("--val-samples", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--num-queries", type=int, default=64)
    ap.add_argument("--degradation-mode", type=str, default="train_mix")
    ap.add_argument("--arm", choices=STAGE2_ARMS, default="B2")
    ap.add_argument("--arch", choices=STAGE2_ARCHS, default="dit")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--adapter-dim", type=int, default=128)
    ap.add_argument("--goal-anchor-radius-m", type=float, default=0.04)
    ap.add_argument("--patch-min-z-m", type=float, default=0.008)
    ap.add_argument("--phys-tau-min", type=float, default=0.85)
    ap.add_argument("--phys-loss-weight", type=float, default=0.08)
    ap.add_argument("--feas-loss-weight", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument(
        "--out-dir", type=Path, default=Path("/mnt/public/daibo/pickup/runs/stage2_out")
    )
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.mode == "build_cache":
        if args.data_dir is None:
            raise ValueError("--data-dir required for build_cache")
        build_stage2_cache(args, device)
    elif args.mode == "train_adapter":
        if args.cache_path is None:
            raise ValueError("--cache-path required for train_adapter")
        train_adapter(args, device)
    else:
        if args.cache_path is None:
            raise ValueError("--cache-path required for train_policy")
        train_policy(args, device)


if __name__ == "__main__":
    main()
