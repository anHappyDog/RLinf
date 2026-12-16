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

"""PyTorch DDP BF16 trainer for pure-3D ``GeoActionPolicy`` (Phase 1 Oracle & Phase 2 Mixed)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.geo_action import (  # noqa: E402
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    POINT_FEATURE_DIM,
    RAY_FEATURE_DIM,
    GeoActionConfig,
    GeoActionPolicy,
    compute_surface_goal_flow,
    transform_plucker_rays_rigid,
)
from rlinf.utils.logging import get_logger  # noqa: E402

LOGGER = get_logger()
_STRIP_PREFIXES = ("_orig_mod.", "module.")


def _strip_key(key: str) -> str:
    clean = key
    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_PREFIXES:
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                changed = True
    return clean


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    raw = model
    while isinstance(raw, DDP) or hasattr(raw, "_orig_mod"):
        raw = raw.module if isinstance(raw, DDP) else raw._orig_mod
    return raw


def _clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    raw = _unwrap_model(model)
    return {_strip_key(k): v.detach().cpu() for k, v in raw.state_dict().items()}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class WeightEma:
    """Exponential moving average of model weights with standard step warmup."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"Expected ema_decay in (0, 1), got {decay}")
        self.decay = float(decay)
        raw = _unwrap_model(model)
        self.shadow: dict[str, torch.Tensor] = {
            _strip_key(k): v.detach().clone() for k, v in raw.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> float:
        decay = min(self.decay, float(1 + step) / float(10 + step))
        one_minus = 1.0 - decay
        raw = _unwrap_model(model)
        for key, value in raw.state_dict().items():
            dst = self.shadow[_strip_key(key)]
            src = value.detach().to(device=dst.device, dtype=dst.dtype)
            if dst.is_floating_point():
                dst.lerp_(src, one_minus)
            else:
                dst.copy_(src)
        return decay

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def save_geo_action_checkpoint(
    output_dir: str | Path,
    global_step: int,
    model: torch.nn.Module,
    model_cfg: GeoActionConfig,
    *,
    ema: WeightEma | None = None,
    phase: int = 1,
) -> Path:
    """Save ``GeoActionPolicy`` checkpoint with atomic ``CHECKPOINT_COMPLETE.json``."""
    step_dir = Path(output_dir) / f"global_step_{int(global_step)}"
    actor_dir = step_dir / "actor"
    weights_dir = actor_dir / "model_state_dict"
    weights_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_text(
        actor_dir / "config.json",
        json.dumps(model_cfg.to_dict(), indent=2) + "\n",
    )
    weights_path = weights_dir / "full_weights.pt"
    tmp_weights = weights_path.with_name(f"full_weights.pt.tmp.{os.getpid()}")
    state_dict = ema.cpu_state_dict() if ema is not None else _clean_state_dict(model)
    torch.save(state_dict, tmp_weights)
    os.replace(tmp_weights, weights_path)

    marker = {
        "global_step": int(global_step),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "actor_path": str(actor_dir.resolve()),
        "model_type": "GeoActionPolicy",
        "phase": int(phase),
        "ema_decay": float(ema.decay) if ema is not None else 0.0,
    }
    _atomic_write_text(
        step_dir / "CHECKPOINT_COMPLETE.json",
        json.dumps(marker) + "\n",
    )
    return step_dir


def _random_small_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    if max_deg <= 0.0:
        return np.eye(3, dtype=np.float32)
    axis = rng.normal(size=3).astype(np.float64)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    theta = float(rng.uniform(-math.radians(max_deg), math.radians(max_deg)))
    kx, ky, kz = axis
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    rot = (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * k_mat
        + (1.0 - math.cos(theta)) * (k_mat @ k_mat)
    )
    return rot.astype(np.float32)


def _resample_occ_grid_rigid(
    occ_grid: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    *,
    occ_origin: np.ndarray | None = None,
    occ_voxel_size_m: float = 0.01,
) -> np.ndarray:
    """Rigidly resample 3D occupancy grid ``G`` under ``p' = rot @ p + trans`` (OOB -> UNKNOWN)."""
    nx, ny, nz = (int(v) for v in occ_grid.shape)
    voxel_size = float(occ_voxel_size_m)
    if occ_origin is not None:
        origin = np.asarray(occ_origin, dtype=np.float64).reshape(3)
    else:
        origin = -0.5 * np.array([nx, ny, nz], dtype=np.float64) * voxel_size

    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * voxel_size
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * voxel_size
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    p_dst = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)

    rot64 = np.asarray(rot, dtype=np.float64)
    trans64 = np.asarray(trans, dtype=np.float64).reshape(1, 3)
    p_src = (p_dst - trans64) @ rot64
    ijk = np.floor((p_src - origin[None, :]) / voxel_size).astype(np.int64)
    inb = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < nz)
    )
    out = np.full((nx, ny, nz), OCC_UNKNOWN, dtype=np.uint8)
    if np.any(inb):
        v = ijk[inb]
        out.reshape(-1)[inb] = occ_grid[v[:, 0], v[:, 1], v[:, 2]]
    return out


_RAY_IS_WRIST_IDX: int = 6
_EMPTY_FINE_BOX_MIN_DIST_M: float = 0.14


@overload
def augment_3d_sample(
    points: np.ndarray,
    valid_mask: np.ndarray,
    occ_grid: np.ndarray,
    *,
    rng: np.random.Generator,
    extrinsic_rot_deg: float = 0.0,
    extrinsic_trans_m: float = 0.0,
    active_mask_drop_prob: float = 0.0,
    point_drop_frac: float = 0.0,
    point_jitter_m: float = 0.0,
    occ_origin: np.ndarray | None = None,
    occ_voxel_size_m: float = 0.01,
    ray_tokens: None = None,
    ray_valid: None = None,
    empty_fine_box_prob: float = 0.0,
    single_view_ray_drop_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def augment_3d_sample(
    points: np.ndarray,
    valid_mask: np.ndarray,
    occ_grid: np.ndarray,
    *,
    rng: np.random.Generator,
    extrinsic_rot_deg: float = 0.0,
    extrinsic_trans_m: float = 0.0,
    active_mask_drop_prob: float = 0.0,
    point_drop_frac: float = 0.0,
    point_jitter_m: float = 0.0,
    occ_origin: np.ndarray | None = None,
    occ_voxel_size_m: float = 0.01,
    ray_tokens: np.ndarray,
    ray_valid: np.ndarray | None = None,
    empty_fine_box_prob: float = 0.0,
    single_view_ray_drop_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


def augment_3d_sample(
    points: np.ndarray,
    valid_mask: np.ndarray,
    occ_grid: np.ndarray,
    *,
    rng: np.random.Generator,
    extrinsic_rot_deg: float = 0.0,
    extrinsic_trans_m: float = 0.0,
    active_mask_drop_prob: float = 0.0,
    point_drop_frac: float = 0.0,
    point_jitter_m: float = 0.0,
    occ_origin: np.ndarray | None = None,
    occ_voxel_size_m: float = 0.01,
    ray_tokens: np.ndarray | None = None,
    ray_valid: np.ndarray | None = None,
    empty_fine_box_prob: float = 0.0,
    single_view_ray_drop_prob: float = 0.0,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Apply Phase-2 rigid extrinsic noise (``±rot/±trans``), ray transforms, and dropouts."""
    pts = np.array(points, dtype=np.float32, copy=True)
    valid = np.array(valid_mask, dtype=bool, copy=True)
    occ = np.array(occ_grid, dtype=np.uint8, copy=True)
    has_rays_arg = ray_tokens is not None
    rays: np.ndarray | None = (
        np.array(ray_tokens, dtype=np.float32, copy=True) if has_rays_arg else None
    )
    rvalid: np.ndarray | None = None
    if rays is not None:
        rvalid = (
            np.array(ray_valid, dtype=bool, copy=True)
            if ray_valid is not None
            else np.ones((rays.shape[0],), dtype=bool)
        )

    if extrinsic_rot_deg > 0.0 or extrinsic_trans_m > 0.0:
        rot = _random_small_rotation(rng, extrinsic_rot_deg)
        trans = (
            rng.uniform(-extrinsic_trans_m, extrinsic_trans_m, size=(3,)).astype(
                np.float32
            )
            if extrinsic_trans_m > 0.0
            else np.zeros(3, dtype=np.float32)
        )
        if np.any(valid):
            pts[valid, 0:3] = pts[valid, 0:3] @ rot.T + trans
            n_rot = pts[valid, 3:6] @ rot.T
            n_norm = np.linalg.norm(n_rot, axis=-1, keepdims=True)
            pts[valid, 3:6] = np.where(
                n_norm > 1e-6, n_rot / np.maximum(n_norm, 1e-6), 0.0
            )
            pts[valid, 8:11] = pts[valid, 8:11] @ rot.T
        occ = _resample_occ_grid_rigid(
            occ,
            rot,
            trans,
            occ_origin=occ_origin,
            occ_voxel_size_m=occ_voxel_size_m,
        )
        if rays is not None and rvalid is not None:
            rays = transform_plucker_rays_rigid(rays, rvalid, rot, trans)

    cleared_fine_box = False
    if (
        rays is not None
        and rvalid is not None
        and empty_fine_box_prob > 0.0
        and bool(np.any(rvalid))
    ):
        act_mask = valid & (pts[:, 7] > 0.5)
        n_active = int(np.sum(act_mask))
        is_far_or_empty = n_active == 0 or (
            float(np.linalg.norm(pts[act_mask, 0:3].mean(axis=0)))
            >= _EMPTY_FINE_BOX_MIN_DIST_M
        )
        if is_far_or_empty and float(rng.random()) < empty_fine_box_prob:
            valid[:] = False
            pts[:] = 0.0
            occ[:] = OCC_UNKNOWN
            cleared_fine_box = True

    if (
        rays is not None
        and rvalid is not None
        and single_view_ray_drop_prob > 0.0
        and (cleared_fine_box or not bool(np.any(valid)))
    ):
        ext_rays = rvalid & (rays[:, _RAY_IS_WRIST_IDX] < 0.5)
        wrist_rays = rvalid & (rays[:, _RAY_IS_WRIST_IDX] > 0.5)
        if bool(np.any(ext_rays)) and bool(np.any(wrist_rays)):
            if float(rng.random()) < single_view_ray_drop_prob:
                rvalid[wrist_rays] = False
                rays[wrist_rays] = 0.0

    if not cleared_fine_box:
        if point_jitter_m > 0.0 and np.any(valid):
            pts[valid, 0:3] += rng.normal(
                0.0, point_jitter_m, size=pts[valid, 0:3].shape
            ).astype(np.float32)

        if active_mask_drop_prob > 0.0 and float(rng.random()) < active_mask_drop_prob:
            act_ids = np.nonzero(valid & (pts[:, 7] > 0.5))[0]
            if len(act_ids) > 1:
                drop_frac = float(rng.uniform(0.15, 0.50))
                n_drop = max(
                    1, min(len(act_ids) - 1, int(round(len(act_ids) * drop_frac)))
                )
                chosen = rng.choice(act_ids, size=n_drop, replace=False)
                pts[chosen, 7] = 0.0
                pts[chosen, 8:11] = 0.0
                pts[chosen, 11] = 0.0

        if point_drop_frac > 0.0:
            val_ids = np.nonzero(valid)[0]
            if len(val_ids) > 4:
                frac = float(rng.uniform(0.0, point_drop_frac))
                n_drop = min(len(val_ids) - 4, int(round(len(val_ids) * frac)))
                if n_drop > 0:
                    chosen = rng.choice(val_ids, size=n_drop, replace=False)
                    valid[chosen] = False
                    pts[chosen] = 0.0

    pts[~valid] = 0.0
    if rays is not None and rvalid is not None:
        rays[~rvalid] = 0.0
        return pts, valid, occ, rays, rvalid
    return pts, valid, occ


def _pad_or_truncate_rays(
    ray_tokens: np.ndarray, ray_valid: np.ndarray, num_rays: int
) -> tuple[np.ndarray, np.ndarray]:
    if num_rays <= 0:
        return (
            np.zeros((0, RAY_FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )
    k = int(ray_tokens.shape[0])
    if k == num_rays:
        return (
            ray_tokens.astype(np.float32, copy=False),
            ray_valid.astype(bool, copy=False),
        )
    out_rays = np.zeros((num_rays, RAY_FEATURE_DIM), dtype=np.float32)
    out_val = np.zeros((num_rays,), dtype=bool)
    if k > num_rays:
        valid_idx = np.nonzero(ray_valid)[0]
        if len(valid_idx) >= num_rays:
            sel = valid_idx[
                np.linspace(0, len(valid_idx) - 1, num_rays, dtype=np.int64)
            ]
            out_rays[:] = ray_tokens[sel]
            out_val[:] = True
        else:
            m = len(valid_idx)
            if m > 0:
                out_rays[:m] = ray_tokens[valid_idx]
                out_val[:m] = True
        return out_rays, out_val
    out_rays[:k] = ray_tokens
    out_val[:k] = ray_valid
    return out_rays, out_val


def _infer_task_group(path: Path, root: Path) -> str:
    """Resolve top-level task directory name under ``root`` (or ``root/samples``)."""
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) >= 3 and parts[0] == "samples":
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return "default"


class TaskBalancedSampler(Sampler[int]):
    """Deterministic DDP-safe sampler balancing each epoch evenly across task groups."""

    def __init__(
        self,
        group_indices: dict[str, list[int]],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        samples_per_epoch: int | None = None,
    ) -> None:
        if num_replicas < 1 or not (0 <= rank < num_replicas):
            raise ValueError(
                f"Expected 0 <= rank ({rank}) < num_replicas ({num_replicas})"
            )
        self.groups: list[tuple[str, np.ndarray]] = [
            (k, np.asarray(v, dtype=np.int64))
            for k, v in sorted(group_indices.items())
            if len(v) > 0
        ]
        if not self.groups:
            raise ValueError(
                "TaskBalancedSampler requires at least one non-empty group"
            )
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

        total_raw = sum(len(idxs) for _, idxs in self.groups)
        target_total = (
            int(samples_per_epoch) if samples_per_epoch is not None else total_raw
        )
        n_groups = len(self.groups)
        lcm_step = math.lcm(n_groups, self.num_replicas)
        self.total_size = max(
            lcm_step,
            int(math.ceil(target_total / float(lcm_step))) * lcm_step,
        )
        self.per_group = self.total_size // n_groups
        self.num_samples = self.total_size // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch * 100_003)
        chunks: list[np.ndarray] = []
        for _, idxs in self.groups:
            n = len(idxs)
            reps = self.per_group // n
            rem = self.per_group % n
            parts: list[np.ndarray] = [rng.permutation(idxs) for _ in range(reps)]
            if rem > 0:
                parts.append(rng.choice(idxs, size=rem, replace=False))
            chunks.append(np.concatenate(parts, axis=0))
        all_indices = np.concatenate(chunks, axis=0)
        rng.shuffle(all_indices)
        rank_indices = all_indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices.tolist())

    def __len__(self) -> int:
        return self.num_samples


def _pad_or_truncate_points(
    points: np.ndarray, valid_mask: np.ndarray, max_points: int
) -> tuple[np.ndarray, np.ndarray]:
    n = int(points.shape[0])
    if n == max_points:
        return points.astype(np.float32, copy=False), valid_mask.astype(
            bool, copy=False
        )
    if n > max_points:
        valid_idx = np.nonzero(valid_mask)[0]
        if len(valid_idx) > max_points:
            act_idx = valid_idx[points[valid_idx, 7] > 0.5]
            inact_idx = valid_idx[points[valid_idx, 7] <= 0.5]
            if len(act_idx) >= max_points:
                sel = act_idx[
                    np.linspace(0, len(act_idx) - 1, max_points, dtype=np.int64)
                ]
            else:
                rem = max_points - len(act_idx)
                inact_sel = inact_idx[
                    np.linspace(0, len(inact_idx) - 1, rem, dtype=np.int64)
                ]
                sel = np.concatenate((act_idx, inact_sel), axis=0)
            return points[sel].astype(np.float32, copy=False), valid_mask[sel].astype(
                bool, copy=False
            )
        out_pts = np.zeros((max_points, POINT_FEATURE_DIM), dtype=np.float32)
        out_val = np.zeros((max_points,), dtype=bool)
        k = len(valid_idx)
        if k > 0:
            out_pts[:k] = points[valid_idx]
            out_val[:k] = True
        return out_pts, out_val
    out_pts = np.zeros((max_points, POINT_FEATURE_DIM), dtype=np.float32)
    out_val = np.zeros((max_points,), dtype=bool)
    out_pts[:n] = points
    out_val[:n] = valid_mask
    return out_pts, out_val


class GeoActionShardDataset(Dataset):
    """Dataset of pure-3D ``(S, valid_mask, G, state, actions)`` ``.npz`` samples.

    Supports Phase 1 (Oracle visible ``G, S``) and Phase 2 (mixing frozen 3D Expert
    predicted ``G, S`` from ``pred_data_dir`` with configurable extrinsic/mask noise).
    """

    def __init__(
        self,
        oracle_data_dir: str | Path,
        *,
        pred_data_dir: str | Path | None = None,
        pred_mix_ratio: float = 0.0,
        max_points: int = 4096,
        num_rays: int | None = None,
        recompute_goal_flow: bool = False,
        extrinsic_rot_deg: float = 0.0,
        extrinsic_trans_m: float = 0.0,
        active_mask_drop_prob: float = 0.0,
        point_drop_frac: float = 0.0,
        point_jitter_m: float = 0.0,
        empty_fine_box_prob: float = 0.0,
        single_view_ray_drop_prob: float = 0.0,
        task_balanced: bool = False,
        occ_voxel_size_m: float = 0.01,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= float(pred_mix_ratio) <= 1.0):
            raise ValueError(f"Expected pred_mix_ratio in [0, 1], got {pred_mix_ratio}")
        if float(pred_mix_ratio) > 0.0 and pred_data_dir is None:
            raise ValueError(
                f"pred_mix_ratio={pred_mix_ratio} > 0 requires pred_data_dir to be set"
            )
        if not (0.0 <= float(empty_fine_box_prob) <= 1.0):
            raise ValueError(
                f"Expected empty_fine_box_prob in [0, 1], got {empty_fine_box_prob}"
            )
        if not (0.0 <= float(single_view_ray_drop_prob) <= 1.0):
            raise ValueError(
                "Expected single_view_ray_drop_prob in [0, 1], "
                f"got {single_view_ray_drop_prob}"
            )
        oracle_root = Path(oracle_data_dir).expanduser()
        self.oracle_files = sorted(oracle_root.rglob("*.npz"))
        if not self.oracle_files:
            raise FileNotFoundError(
                f"No .npz samples found under oracle_data_dir={oracle_data_dir}"
            )
        self.group_indices: dict[str, list[int]] = {}
        self.file_groups: list[str] = []
        for idx, fpath in enumerate(self.oracle_files):
            grp = _infer_task_group(fpath, oracle_root)
            self.file_groups.append(grp)
            self.group_indices.setdefault(grp, []).append(idx)

        self.pred_files: list[Path] = []
        self.pred_files_by_group: dict[str, list[Path]] = {}
        if pred_data_dir is not None and pred_mix_ratio > 0.0:
            pred_root = Path(pred_data_dir).expanduser()
            self.pred_files = sorted(pred_root.rglob("*.npz"))
            if not self.pred_files:
                raise FileNotFoundError(
                    f"No .npz samples found under pred_data_dir={pred_data_dir}"
                )
            for fpath in self.pred_files:
                grp = _infer_task_group(fpath, pred_root)
                self.pred_files_by_group.setdefault(grp, []).append(fpath)

        if num_rays is None:
            with np.load(self.oracle_files[0]) as first_npz:
                self.num_rays = (
                    int(first_npz["ray_tokens"].shape[0])
                    if "ray_tokens" in first_npz
                    else 0
                )
        else:
            if int(num_rays) < 0:
                raise ValueError(f"Expected non-negative num_rays, got {num_rays}")
            self.num_rays = int(num_rays)

        self.pred_mix_ratio = float(pred_mix_ratio)
        self.max_points = int(max_points)
        self.recompute_goal_flow = bool(recompute_goal_flow)
        self.extrinsic_rot_deg = float(extrinsic_rot_deg)
        self.extrinsic_trans_m = float(extrinsic_trans_m)
        self.active_mask_drop_prob = float(active_mask_drop_prob)
        self.point_drop_frac = float(point_drop_frac)
        self.point_jitter_m = float(point_jitter_m)
        self.empty_fine_box_prob = float(empty_fine_box_prob)
        self.single_view_ray_drop_prob = float(single_view_ray_drop_prob)
        self.task_balanced = bool(task_balanced)
        self.occ_voxel_size_m = float(occ_voxel_size_m)
        self.seed = int(seed)
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch.fill_(int(value))

    def __len__(self) -> int:
        return len(self.oracle_files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        use_pred = bool(self.pred_files) and float(rng.random()) < self.pred_mix_ratio
        if use_pred:
            grp = self.file_groups[index]
            pred_pool = (
                self.pred_files_by_group.get(grp, self.pred_files)
                if self.task_balanced
                else self.pred_files
            )
            path = pred_pool[int(rng.integers(0, len(pred_pool)))]
        else:
            path = self.oracle_files[index]
        with np.load(path) as data:
            points = np.asarray(data["points"], dtype=np.float32)
            valid_mask = (
                np.asarray(data["valid_mask"], dtype=bool)
                if "valid_mask" in data
                else np.ones((points.shape[0],), dtype=bool)
            )
            occ_grid = np.asarray(data["occ_grid"], dtype=np.uint8)
            occ_origin = (
                np.asarray(data["occ_origin"], dtype=np.float64)
                if "occ_origin" in data
                else None
            )
            occ_voxel_size_m = (
                float(data["occ_voxel_size_m"])
                if "occ_voxel_size_m" in data
                else self.occ_voxel_size_m
            )
            state = np.asarray(data["state"], dtype=np.float32)
            state_mask = (
                np.asarray(data["state_mask"], dtype=np.float32)
                if "state_mask" in data
                else np.ones_like(state, dtype=np.float32)
            )
            actions = np.asarray(data["actions"], dtype=np.float32)
            action_mask = (
                np.asarray(data["action_mask"], dtype=np.float32)
                if "action_mask" in data
                else np.ones((actions.shape[0],), dtype=np.float32)
            )
            if "ray_tokens" in data and "ray_valid" in data:
                raw_rays = np.asarray(data["ray_tokens"], dtype=np.float32)
                raw_rvalid = np.asarray(data["ray_valid"], dtype=bool)
            else:
                raw_rays = np.zeros((self.num_rays, RAY_FEATURE_DIM), dtype=np.float32)
                raw_rvalid = np.zeros((self.num_rays,), dtype=bool)
            has_poses = all(
                k in data
                for k in ("ee_pose_base", "obj_pose_t_base", "obj_pose_goal_base")
            )
            if has_poses and (
                self.recompute_goal_flow or np.all(points[:, 8:11] == 0.0)
            ):
                points = points.copy()
                points[:, 8:11] = compute_surface_goal_flow(
                    points[:, 0:3],
                    data["ee_pose_base"],
                    data["obj_pose_t_base"],
                    data["obj_pose_goal_base"],
                    active_mask=points[:, 7] * valid_mask.astype(np.float32),
                )

        points, valid_mask = _pad_or_truncate_points(
            points, valid_mask, self.max_points
        )
        ray_tokens, ray_valid = _pad_or_truncate_rays(
            raw_rays, raw_rvalid, self.num_rays
        )
        points, valid_mask, occ_grid, ray_tokens, ray_valid = augment_3d_sample(
            points,
            valid_mask,
            occ_grid,
            rng=rng,
            extrinsic_rot_deg=self.extrinsic_rot_deg,
            extrinsic_trans_m=self.extrinsic_trans_m,
            active_mask_drop_prob=self.active_mask_drop_prob,
            point_drop_frac=self.point_drop_frac,
            point_jitter_m=self.point_jitter_m,
            occ_origin=occ_origin,
            occ_voxel_size_m=occ_voxel_size_m,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            empty_fine_box_prob=self.empty_fine_box_prob,
            single_view_ray_drop_prob=self.single_view_ray_drop_prob,
        )
        return {
            "points": torch.from_numpy(points),
            "valid_mask": torch.from_numpy(valid_mask),
            "occ_grid": torch.from_numpy(occ_grid),
            "ray_tokens": torch.from_numpy(ray_tokens),
            "ray_valid": torch.from_numpy(ray_valid),
            "state": torch.from_numpy(state),
            "state_mask": torch.from_numpy(state_mask),
            "actions": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
        }


class SyntheticGeoActionDataset(Dataset):
    """Deterministic synthetic 3D scene dataset for fast pipeline smoke verification."""

    def __init__(
        self,
        num_samples: int = 64,
        num_points: int = 512,
        grid_size: int = 16,
        action_horizon: int = 8,
        state_dim: int = 5,
        num_rays: int = 0,
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.num_points = int(num_points)
        self.grid_size = int(grid_size)
        self.action_horizon = int(action_horizon)
        self.state_dim = int(state_dim)
        self.num_rays = int(num_rays)
        self.seed = int(seed)
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch.fill_(int(value))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index)
        n = self.num_points
        n_act = n // 4
        pts = np.zeros((n, POINT_FEATURE_DIM), dtype=np.float32)

        center = rng.uniform(-0.12, 0.12, size=(3,)).astype(np.float32)
        center[2] = float(rng.uniform(0.08, 0.25))
        act_off = rng.normal(0.0, 0.025, size=(n_act, 3)).astype(np.float32)
        act_nrm = act_off / np.maximum(
            np.linalg.norm(act_off, axis=-1, keepdims=True), 1e-6
        )
        pts[:n_act, 0:3] = center + act_off
        pts[:n_act, 3:6] = act_nrm
        pts[:n_act, 6] = 0.05
        pts[:n_act, 7] = 1.0

        bg_p = rng.uniform(-0.25, 0.25, size=(n - n_act, 3)).astype(np.float32)
        bg_p[:, 2] = center[2] + 0.04
        pts[n_act:, 0:3] = bg_p
        pts[n_act:, 5] = -1.0
        pts[n_act:, 6] = 0.1

        # Compute exact goal flow via rigid translation + small rotation in EE frame.
        ee_pose = np.eye(4, dtype=np.float64)
        obj_t = np.eye(4, dtype=np.float64)
        obj_t[:3, 3] = center.astype(np.float64)
        obj_g = np.eye(4, dtype=np.float64)
        goal_shift = rng.uniform(-0.05, 0.05, size=(3,)).astype(np.float64)
        obj_g[:3, 3] = obj_t[:3, 3] + goal_shift
        pts[:, 8:11] = compute_surface_goal_flow(
            pts[:, 0:3], ee_pose, obj_t, obj_g, active_mask=pts[:, 7]
        )
        pts[:n_act, 11] = float(index % 4)

        g = self.grid_size
        occ = np.full((g, g, g), OCC_UNKNOWN, dtype=np.uint8)
        occ[:, :, : g // 2] = OCC_FREE
        occ[g // 3 : (2 * g) // 3, g // 3 : (2 * g) // 3, g // 2] = OCC_SURFACE

        state = np.zeros((self.state_dim,), dtype=np.float32)
        state[:5] = np.array([0.0, 0.0, -1.0, 1.0, float(index % 2)], dtype=np.float32)
        actions = np.zeros((self.action_horizon, 10), dtype=np.float32)
        for h in range(self.action_horizon):
            frac = float(h + 1) / float(self.action_horizon)
            actions[h, 0:3] = (goal_shift * frac).astype(np.float32)
            actions[h, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            actions[h, 9] = 1.0 if (index % 4) in (0, 3) else -1.0

        ray_tokens = np.zeros((self.num_rays, RAY_FEATURE_DIM), dtype=np.float32)
        ray_valid = np.zeros((self.num_rays,), dtype=bool)
        if self.num_rays > 0:
            raw_d = rng.normal(size=(self.num_rays, 3)).astype(np.float32)
            raw_d /= np.maximum(np.linalg.norm(raw_d, axis=-1, keepdims=True), 1e-6)
            cam_o = rng.uniform(-0.3, 0.3, size=(self.num_rays, 3)).astype(np.float32)
            ray_tokens[:, 0:3] = raw_d
            ray_tokens[:, 3:6] = np.cross(cam_o, raw_d)
            ray_tokens[self.num_rays // 2 :, _RAY_IS_WRIST_IDX] = 1.0
            ray_tokens[:, 7] = 1.0
            ray_valid[:] = True

        return {
            "points": torch.from_numpy(pts),
            "valid_mask": torch.ones((n,), dtype=torch.bool),
            "occ_grid": torch.from_numpy(occ),
            "ray_tokens": torch.from_numpy(ray_tokens),
            "ray_valid": torch.from_numpy(ray_valid),
            "state": torch.from_numpy(state),
            "state_mask": torch.ones((self.state_dim,), dtype=torch.float32),
            "actions": torch.from_numpy(actions),
            "action_mask": torch.ones((self.action_horizon,), dtype=torch.float32),
        }


def build_optimizer_param_groups(
    model: torch.nn.Module, *, lr: float, weight_decay: float
) -> list[dict[str, Any]]:
    """Split trainable parameters into weight-decayed (ndim >= 2) and non-decayed groups."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    return groups


def cosine_warmup_lr(
    step: int, lr: float, min_lr: float, warmup_steps: int, max_steps: int
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return lr * float(step) / float(warmup_steps)
    denom = max(max_steps - warmup_steps, 1)
    progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _parse_save_steps(spec: str) -> set[int]:
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


def _setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, local_rank, world_size, device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pure-3D GeoActionPolicy (DDP BF16)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--oracle-data-dir", type=Path, default=None)
    parser.add_argument("--pred-data-dir", type=Path, default=None)
    parser.add_argument("--pred-mix-ratio", type=float, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--recompute-goal-flow", action="store_true")

    # Model architecture defaults (~68M params).
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--num-anchors", type=int, default=256)
    parser.add_argument("--knn-k", type=int, default=32)
    parser.add_argument("--point-layers", type=int, default=4)
    parser.add_argument("--scene-fusion-layers", type=int, default=3)
    parser.add_argument("--dec-layers", type=int, default=8)
    parser.add_argument("--max-points", type=int, default=4096)
    parser.add_argument("--num-rays", type=int, default=0)
    parser.add_argument("--num-t-samples", type=int, default=8)
    parser.add_argument(
        "--loss-balance", choices=("subspace", "element"), default="subspace"
    )
    parser.add_argument("--ablate-zero-occ", action="store_true")
    parser.add_argument("--ablate-zero-normal", action="store_true")
    parser.add_argument("--ablate-zero-unc", action="store_true")
    parser.add_argument("--ablate-zero-contact-mode", action="store_true")

    # Phase 2 & v2 augmentation / sampling controls.
    parser.add_argument("--task-balanced", action="store_true")
    parser.add_argument("--empty-fine-box-prob", type=float, default=0.0)
    parser.add_argument("--single-view-ray-drop-prob", type=float, default=0.0)
    parser.add_argument("--extrinsic-rot-deg", type=float, default=None)
    parser.add_argument("--extrinsic-trans-m", type=float, default=None)
    parser.add_argument("--active-mask-drop-prob", type=float, default=None)
    parser.add_argument("--point-drop-frac", type=float, default=None)
    parser.add_argument("--point-jitter-m", type=float, default=0.0)

    # Optimization & runtime.
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--save-at-steps", type=str, default="500,5000,25000,50000")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _resolve_phase_defaults(args: argparse.Namespace) -> None:
    is_p2 = args.phase == 2
    if args.pred_mix_ratio is None:
        args.pred_mix_ratio = 0.5 if is_p2 else 0.0
    if args.extrinsic_rot_deg is None:
        args.extrinsic_rot_deg = 2.0 if is_p2 else 0.0
    if args.extrinsic_trans_m is None:
        args.extrinsic_trans_m = 0.02 if is_p2 else 0.0
    if args.active_mask_drop_prob is None:
        args.active_mask_drop_prob = 0.15 if is_p2 else 0.0
    if args.point_drop_frac is None:
        args.point_drop_frac = 0.15 if is_p2 else 0.0


def main(argv: list[str] | None = None) -> None:
    """Run DDP BF16 training for ``GeoActionPolicy``."""
    args = parse_args(argv)
    _resolve_phase_defaults(args)
    rank, local_rank, world_size, device = _setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    step_batch = args.micro_batch_size * world_size
    if args.global_batch_size % step_batch != 0:
        raise ValueError(
            f"global_batch_size ({args.global_batch_size}) must be divisible by "
            f"micro_batch_size * world_size ({step_batch})"
        )
    grad_accum = args.global_batch_size // step_batch

    resumed_model: GeoActionPolicy | None = None
    effective_num_rays = int(args.num_rays)
    if args.resume_from is not None:
        resumed_model = GeoActionPolicy.from_checkpoint(args.resume_from, device=device)
        if (
            effective_num_rays > 0
            and effective_num_rays != resumed_model.config.num_rays
        ):
            raise ValueError(
                f"--num-rays={effective_num_rays} mismatches resumed checkpoint "
                f"num_rays={resumed_model.config.num_rays}"
            )
        effective_num_rays = int(resumed_model.config.num_rays)

    if args.synthetic_smoke:
        smoke_state_dim = (
            int(resumed_model.config.state_dim) if resumed_model is not None else 5
        )
        dataset: Dataset = SyntheticGeoActionDataset(
            num_samples=max(args.global_batch_size * 2, 16),
            num_points=min(args.max_points, 512),
            state_dim=smoke_state_dim,
            num_rays=effective_num_rays,
            seed=args.seed,
        )
    else:
        if args.oracle_data_dir is None:
            raise ValueError("Provide --oracle-data-dir or pass --synthetic-smoke")
        dataset = GeoActionShardDataset(
            args.oracle_data_dir,
            pred_data_dir=args.pred_data_dir,
            pred_mix_ratio=args.pred_mix_ratio,
            max_points=args.max_points,
            num_rays=effective_num_rays,
            recompute_goal_flow=args.recompute_goal_flow,
            extrinsic_rot_deg=args.extrinsic_rot_deg,
            extrinsic_trans_m=args.extrinsic_trans_m,
            active_mask_drop_prob=args.active_mask_drop_prob,
            point_drop_frac=args.point_drop_frac,
            point_jitter_m=args.point_jitter_m,
            empty_fine_box_prob=args.empty_fine_box_prob,
            single_view_ray_drop_prob=args.single_view_ray_drop_prob,
            task_balanced=args.task_balanced,
            seed=args.seed,
        )

    inferred_state_dim = int(dataset[0]["state"].shape[-1])
    if resumed_model is not None:
        if int(resumed_model.config.state_dim) != inferred_state_dim:
            raise ValueError(
                f"Resumed checkpoint state_dim={resumed_model.config.state_dim} "
                f"mismatches dataset state_dim={inferred_state_dim}"
            )
        base_model = resumed_model
        base_model.config.num_t_samples = args.num_t_samples
        base_model.config.loss_balance = args.loss_balance
        if args.ablate_zero_occ:
            base_model.config.ablate_zero_occ = True
        if args.ablate_zero_normal:
            base_model.config.ablate_zero_normal = True
        if args.ablate_zero_unc:
            base_model.config.ablate_zero_unc = True
        if args.ablate_zero_contact_mode:
            base_model.config.ablate_zero_contact_mode = True
        base_model.config.__post_init__()
        model_cfg = base_model.config
    else:
        model_cfg = GeoActionConfig(
            dim=args.dim,
            heads=args.heads,
            num_anchors=args.num_anchors,
            knn_k=args.knn_k,
            point_layers=args.point_layers,
            scene_fusion_layers=args.scene_fusion_layers,
            dec_layers=args.dec_layers,
            num_rays=effective_num_rays,
            state_dim=inferred_state_dim,
            num_t_samples=args.num_t_samples,
            loss_balance=args.loss_balance,
            ablate_zero_occ=args.ablate_zero_occ,
            ablate_zero_normal=args.ablate_zero_normal,
            ablate_zero_unc=args.ablate_zero_unc,
            ablate_zero_contact_mode=args.ablate_zero_contact_mode,
        )
        base_model = GeoActionPolicy(model_cfg).to(device)

    model: torch.nn.Module = base_model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DDP(model, **ddp_kwargs)

    ema: WeightEma | None = (
        WeightEma(model, args.ema_decay) if is_main and args.ema_decay > 0.0 else None
    )
    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "GeoActionPolicy ready: params=%.2fM phase=%d pred_mix=%.2f ext_noise=(%.1fdeg,%.3fm) "
            "state_dim=%d num_rays=%d task_balanced=%d empty_fine_box=%.2f sv_ray_drop=%.2f "
            "ablate=(occ=%d,nrm=%d,unc=%d,cm=%d) world=%d gbs=%d mbs=%d accum=%d samples=%d",
            n_params / 1e6,
            args.phase,
            args.pred_mix_ratio,
            args.extrinsic_rot_deg,
            args.extrinsic_trans_m,
            model_cfg.state_dim,
            model_cfg.num_rays,
            int(args.task_balanced),
            args.empty_fine_box_prob,
            args.single_view_ray_drop_prob,
            int(model_cfg.ablate_zero_occ),
            int(model_cfg.ablate_zero_normal),
            int(model_cfg.ablate_zero_unc),
            int(model_cfg.ablate_zero_contact_mode),
            world_size,
            args.global_batch_size,
            args.micro_batch_size,
            grad_accum,
            len(dataset),
        )

    optimizer = torch.optim.AdamW(
        build_optimizer_param_groups(model, lr=args.lr, weight_decay=args.weight_decay),
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    sampler: DistributedSampler | TaskBalancedSampler | None
    if args.task_balanced and isinstance(dataset, GeoActionShardDataset):
        sampler = TaskBalancedSampler(
            dataset.group_indices,
            num_replicas=world_size,
            rank=rank,
            seed=args.seed,
        )
    elif world_size > 1:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
        )
    else:
        sampler = None
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    use_amp = device.type == "cuda" and args.precision == "bf16"
    save_steps = _parse_save_steps(args.save_at_steps) | {args.max_steps}
    metrics_path = args.output_dir / "train_metrics.jsonl"
    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    data_iter = iter(loader)
    step_t0 = time.monotonic()
    last_log_step = 0

    model.train()
    for step in range(1, args.max_steps + 1):
        cur_lr = cosine_warmup_lr(
            step, args.lr, args.min_lr, args.warmup_steps, args.max_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_metrics = torch.zeros(4, device=device, dtype=torch.float64)

        for micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                if hasattr(dataset, "epoch"):
                    dataset.epoch = epoch
                data_iter = iter(loader)
                batch = next(data_iter)

            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and micro < grad_accum - 1
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                ):
                    ray_tokens_in = (
                        batch["ray_tokens"].to(device, non_blocking=True)
                        if model_cfg.num_rays > 0
                        else None
                    )
                    ray_valid_in = (
                        batch["ray_valid"].to(device, non_blocking=True)
                        if model_cfg.num_rays > 0
                        else None
                    )
                    loss, metrics = model(
                        batch["points"].to(device, non_blocking=True),
                        batch["valid_mask"].to(device, non_blocking=True),
                        batch["occ_grid"].to(device, non_blocking=True),
                        batch["state"].to(device, non_blocking=True),
                        batch["actions"].to(device, non_blocking=True),
                        state_mask=batch["state_mask"].to(device, non_blocking=True),
                        action_mask=batch["action_mask"].to(device, non_blocking=True),
                        ray_tokens=ray_tokens_in,
                        ray_valid=ray_valid_in,
                    )
                (loss / float(grad_accum)).backward()

            accum_metrics[0] += metrics["loss"].double() / grad_accum
            accum_metrics[1] += metrics["position3"].double() / grad_accum
            accum_metrics[2] += metrics["rotation6"].double() / grad_accum
            accum_metrics[3] += metrics["gripper1"].double() / grad_accum

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        all_finite = torch.isfinite(grad_norm_t).to(device=device, dtype=torch.int32)
        if world_size > 1:
            dist.all_reduce(all_finite, op=dist.ReduceOp.MIN)
        grad_norm = float(grad_norm_t)
        if bool(all_finite.item()):
            optimizer.step()
            if ema is not None:
                ema.update(model, step)
        else:
            optimizer.zero_grad(set_to_none=True)
            if is_main:
                LOGGER.warning(
                    "Skipping step %d due to non-finite grad_norm=%s", step, grad_norm
                )

        should_log = step in (1, 50, 500, args.max_steps) or (
            args.log_interval > 0 and step % args.log_interval == 0
        )
        if should_log:
            if world_size > 1:
                dist.all_reduce(accum_metrics, op=dist.ReduceOp.AVG)
            if is_main:
                dt = max(time.monotonic() - step_t0, 1e-6)
                s_per_it = dt / float(max(step - last_log_step, 1))
                last_log_step = step
                peak_hbm = (
                    torch.cuda.max_memory_allocated(device) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                record = {
                    "step": step,
                    "lr": cur_lr,
                    "loss": float(accum_metrics[0]),
                    "position3": float(accum_metrics[1]),
                    "rotation6": float(accum_metrics[2]),
                    "gripper1": float(accum_metrics[3]),
                    "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                    "s_per_it": s_per_it,
                    "peak_hbm_gb": peak_hbm,
                }
                LOGGER.info(
                    "step=%d/%d lr=%.2e loss=%.5f pos3=%.5f rot6=%.5f grip1=%.5f gnorm=%.3f s/it=%.3f hbm=%.2fGB",
                    step,
                    args.max_steps,
                    cur_lr,
                    record["loss"],
                    record["position3"],
                    record["rotation6"],
                    record["gripper1"],
                    grad_norm,
                    s_per_it,
                    peak_hbm,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                step_t0 = time.monotonic()

        should_save = step in save_steps or (
            args.save_interval > 0 and step % args.save_interval == 0
        )
        if should_save:
            if is_main:
                ckpt_dir = save_geo_action_checkpoint(
                    args.output_dir,
                    step,
                    model,
                    model_cfg,
                    ema=ema,
                    phase=args.phase,
                )
                LOGGER.info("Saved GeoActionPolicy checkpoint to %s", ckpt_dir)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
