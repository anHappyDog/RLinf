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

"""High-MFU Stage 1 V2 dataset loader and shared GPU batch preprocessor."""

from __future__ import annotations

import json
import math
import random
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from .gpu_ops import (
    apply_window_degradation_gpu,
    morton3d_sort_voxels,
    projective_voxel_visibility_gpu,
    unproject_depth_batch,
)
from .raw_schema import (
    COND_INTERVENTIONAL,
    COND_PASSIVE,
    DT_S,
    NUM_EE_PTS,
    NUM_VIEWS,
    SEG_AGENT,
    SEG_IGNORE,
    SEG_OBJ_START,
    SEG_STATIC,
)

__all__ = [
    "EpisodeWindowSampler",
    "MultiSourceWindowSampler",
    "Stage1V2Dataset",
    "collate_stage1_v2",
    "prepare_gpu_batch",
    "quat_wxyz_to_rotmat_torch",
    "resolve_degradation_mode",
    "strip_supervision_keys",
]

_DEGRADATION_ALIASES: dict[str, str] = {
    "clean": "clean",
    "world_only": "world_only",
    "sensor_only": "sensor_only",
    "d435": "d435",
    "d435_holes": "d435",
    "train_mix": "train_mix",
    "heavy": "heavy",
}

# Explicit allow-list of legal inference keys (guarantees ZERO GT/metadata leakage).
_INFERENCE_ALLOW_KEYS: frozenset[str] = frozenset(
    {
        # Conditioning & local-to-world frame rotation
        "cond_mode",
        "dt_s",
        "frame_yaw",
        "frame_rot_w2l",
        # M0 point encoder inputs
        "scene_pts_hist",
        "scene_vis_hist",
        # M1 sparse voxel + coarse 3D U-Net inputs
        "voxel_centers",
        "voxel_feats",
        "voxel_valid",
        "coarse_grid",
        # Observed boundary history & future action command U
        "ee_pts_hist",
        "ee_normals_hist",
        "ee_radii_hist",
        "ee_valid_hist",
        "ee_pts_cmd_hist",
        "ee_pts_obs",
        "ee_normals_obs",
        "ee_radii_obs",
        "ee_valid_obs",
        "ee_pts_cmd_future",
        "ee_normals_cmd_future",
        "ee_radii_cmd_future",
        "ee_valid_cmd_future",
        # Query coordinates (no GT labels!)
        "query_pts",
        "query_normals",
        "query_valid",
    }
)
_ORACLE_FUTURE_BOUNDARY_KEYS: frozenset[str] = frozenset(
    {
        "ee_pts_obs_future",
        "ee_normals_obs_future",
        "ee_radii_obs_future",
        "ee_valid_obs_future",
    }
)


def resolve_degradation_mode(mode: str) -> str:
    """Normalize degradation mode aliases (e.g. ``d435_holes`` -> ``d435``)."""
    key = mode.strip().lower()
    if key not in _DEGRADATION_ALIASES:
        raise ValueError(
            f"Unsupported degradation_mode={mode!r}; expected one of "
            f"{sorted(_DEGRADATION_ALIASES)}"
        )
    return _DEGRADATION_ALIASES[key]


def quat_wxyz_to_rotmat_torch(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions ``(..., 4)`` in ``(w, x, y, z)`` order to ``(..., 3, 3)``."""
    q = quat_wxyz.float()
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    r1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    r2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def _rotate_z(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``[B, ..., 3]`` around ``+Z`` by per-batch ``yaw [B]`` (rad)."""
    c = torch.cos(yaw).to(dtype=vec.dtype)
    s = torch.sin(yaw).to(dtype=vec.dtype)
    shape = (vec.shape[0],) + (1,) * (vec.ndim - 2)
    c, s = c.view(shape), s.view(shape)
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    return torch.stack((c * x - s * y, s * x + c * y, z), dim=-1)


def _build_rot_w2l(
    yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor
) -> torch.Tensor:
    """Compose ``R_z(yaw) @ R_y(pitch) @ R_x(roll)`` into ``[B, 3, 3]`` FP32 matrices."""
    cz, sz = torch.cos(yaw.float()), torch.sin(yaw.float())
    cy, sy = torch.cos(pitch.float()), torch.sin(pitch.float())
    cx, sx = torch.cos(roll.float()), torch.sin(roll.float())
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def _apply_rot(vec: torch.Tensor, rot_w2l: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors ``[B, ..., 3]`` into local frame via ``rot_w2l [B, 3, 3]``."""
    return torch.einsum("b...j,bij->b...i", vec, rot_w2l.to(dtype=vec.dtype))


def _apply_rot_inv(vec: torch.Tensor, rot_w2l: torch.Tensor) -> torch.Tensor:
    """Rotate local vectors ``[B, ..., 3]`` back to world frame via ``rot_w2l^T``."""
    return torch.einsum("b...i,bij->b...j", vec, rot_w2l.to(dtype=vec.dtype))


def _axis_angle_to_rotmat(omega: torch.Tensor) -> torch.Tensor:
    """Exact Rodrigues rotation matrix for axis-angle vectors ``[..., 3]`` in FP32."""
    w = omega.float()
    th_sq = (w * w).sum(dim=-1, keepdim=True)
    small = th_sq < 1e-4
    safe_sq = torch.where(small, torch.ones_like(th_sq), th_sq)
    safe_th = torch.sqrt(safe_sq)
    a = torch.where(
        small, 1.0 - th_sq / 6.0 + (th_sq * th_sq) / 120.0, torch.sin(safe_th) / safe_th
    )
    b = torch.where(
        small,
        0.5 - th_sq / 24.0 + (th_sq * th_sq) / 720.0,
        (1.0 - torch.cos(safe_th)) / safe_sq,
    )
    wx, wy, wz = w.unbind(dim=-1)
    z = torch.zeros_like(wx)
    k = torch.stack(
        (
            torch.stack((z, -wz, wy), dim=-1),
            torch.stack((wz, z, -wx), dim=-1),
            torch.stack((-wy, wx, z), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=w.device, dtype=torch.float32).expand_as(k)
    return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * (k @ k)


def strip_supervision_keys(
    batch: dict[str, Any], oracle_mode: str = "cmd_only"
) -> dict[str, Any]:
    """Return an inference-safe shallow copy using an explicit key allow-list."""
    allow = set(_INFERENCE_ALLOW_KEYS)
    if oracle_mode == "cmd_only":
        pass
    elif oracle_mode == "gt_future_boundary":
        allow.update(_ORACLE_FUTURE_BOUNDARY_KEYS)
    else:
        raise ValueError(f"Unsupported oracle_mode={oracle_mode!r}")
    return {k: v for k, v in batch.items() if k in allow}


def _first_contact_t(contact_ee: np.ndarray) -> float:
    hits = np.flatnonzero(np.asarray(contact_ee, dtype=bool))
    return float(hits[0]) if hits.size > 0 else -1.0


def _load_episode_arrays(
    path: Path,
    *,
    need_depth_seg: bool,
) -> dict[str, Any]:
    """Load required arrays from an uncompressed ``dynamics3d_raw_v2`` NPZ."""
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        ep: dict[str, Any] = {
            "cam_K": np.asarray(z["cam_K"], dtype=np.float32),
            "cam2world": np.asarray(z["cam2world"], dtype=np.float32),
            "body_poses": np.asarray(z["body_poses"], dtype=np.float32),
            "ee_pts_obs": np.asarray(z["ee_pts_obs"], dtype=np.float32),
            "ee_normals_obs": np.asarray(z["ee_normals_obs"], dtype=np.float32),
            "ee_radii_obs": np.asarray(z["ee_radii_obs"], dtype=np.float32),
            "ee_valid_obs": np.asarray(z["ee_valid_obs"], dtype=bool),
            "ee_pts_cmd": np.asarray(z["ee_pts_cmd"], dtype=np.float32),
            "ee_normals_cmd": np.asarray(z["ee_normals_cmd"], dtype=np.float32),
            "ee_radii_cmd": np.asarray(z["ee_radii_cmd"], dtype=np.float32),
            "ee_valid_cmd": np.asarray(z["ee_valid_cmd"], dtype=bool),
            "contact_ee": np.asarray(z["contact_ee"], dtype=bool),
            "cond_mode": int(z["cond_mode"]),
            "hidden_locked": bool(z["hidden_locked"])
            if "hidden_locked" in files
            else False,
            "interaction_type": int(z["interaction_type"])
            if "interaction_type" in files
            else -1,
            "submode": str(z["subtype"])
            if "subtype" in files
            else (str(z["mode_name"]) if "mode_name" in files else ""),
            "pair_id": int(z["pair_id"]) if "pair_id" in files else -1,
            "pair_kind": str(z["pair_kind"]) if "pair_kind" in files else "",
            "pair_arm": int(z["pair_arm"]) if "pair_arm" in files else -1,
            "dt_s": float(np.asarray(z["dt_s"]).reshape(-1)[0])
            if "dt_s" in files
            else float(DT_S),
            "is_real_obs": bool(np.asarray(z["is_real_obs"]).reshape(-1)[0])
            if "is_real_obs" in files
            else False,
        }
        if need_depth_seg:
            ep["depth_0p1mm"] = np.asarray(z["depth_0p1mm"], dtype=np.uint16)
            ep["seg_id"] = np.asarray(z["seg_id"], dtype=np.uint8)
        ep["t_contact"] = _first_contact_t(ep["contact_ee"])
    return ep


class Stage1V2Dataset(Dataset[dict[str, Any]]):
    """Window-indexed Stage 1 V2 dataset reading raw NPZs with episode LRU cache."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        *,
        hist_len: int = 4,
        horizon: int = 4,
        max_episodes: int | None = None,
        cache_episodes: int = 128,
        edge_clamp_history: bool = False,
        window_stride: int = 1,
        need_future_depth: bool = False,
        training: bool = False,
        stride_choices: tuple[int, ...] | None = None,
        edge_clamp_prob: float = 0.15,
        is_real_obs_override: bool | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir).resolve()
        self.split = split
        self.hist_len = int(hist_len)
        self.horizon = int(horizon)
        self.cache_episodes = max(1, int(cache_episodes))
        self.edge_clamp_history = bool(edge_clamp_history)
        self.window_stride = max(1, int(window_stride))
        self.need_future_depth = bool(need_future_depth)
        self.training = bool(training)
        if stride_choices is None:
            self.stride_choices: tuple[int, ...] = (1, 2) if self.training else (1,)
        else:
            cleaned = tuple(sorted({max(1, int(s)) for s in stride_choices}))
            self.stride_choices = cleaned if cleaned else (1,)
        self.edge_clamp_prob = float(edge_clamp_prob)
        self.is_real_obs_override = (
            None if is_real_obs_override is None else bool(is_real_obs_override)
        )

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {self.data_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits_map: dict[str, list[str]] = manifest.get("splits", {})
        if split == "all":
            rel_paths = [p for s in sorted(splits_map) for p in splits_map[s]]
        elif split in splits_map:
            rel_paths = list(splits_map[split])
        else:
            raise KeyError(
                f"Split {split!r} not found in {manifest_path}; "
                f"available={sorted(splits_map)}"
            )
        if max_episodes is not None and max_episodes > 0:
            rel_paths = rel_paths[: int(max_episodes)]
        if not rel_paths:
            raise ValueError(
                f"No episodes found for split={split!r} in {self.data_dir}"
            )

        self.rel_paths: list[str] = rel_paths
        self.ep_paths: list[Path] = [self.data_dir / p for p in rel_paths]

        rec_by_path: dict[str, dict[str, Any]] = {
            str(r["path"]): r for r in manifest.get("episodes", []) if "path" in r
        }
        default_len = manifest.get("episode_len")
        self.ep_lengths: list[int] = []
        self.windows: list[tuple[int, int]] = []
        self.ep_window_indices: list[list[int]] = []

        for ep_idx, (rel, full_p) in enumerate(zip(self.rel_paths, self.ep_paths)):
            rec = rec_by_path.get(rel)
            if rec is not None and "num_frames" in rec:
                t_len = int(rec["num_frames"])
            elif default_len is not None:
                t_len = int(default_len)
            else:
                with np.load(full_p, allow_pickle=False) as z:
                    t_len = int(z["depth_0p1mm"].shape[0])
            self.ep_lengths.append(t_len)
            t_max = t_len - self.horizon - 1
            if t_max < 0:
                self.ep_window_indices.append([])
                continue
            t_min = (
                0
                if (self.edge_clamp_history or t_len < self.hist_len + self.horizon)
                else self.hist_len - 1
            )
            w_ids: list[int] = []
            for t in range(t_min, t_max + 1, self.window_stride):
                w_ids.append(len(self.windows))
                self.windows.append((ep_idx, t))
            self.ep_window_indices.append(w_ids)

        if not self.windows:
            raise ValueError(
                f"Zero valid windows for split={split!r} (hist_len={self.hist_len}, "
                f"horizon={self.horizon}) in {self.data_dir}"
            )

        self._lru: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def _get_episode(self, ep_idx: int) -> dict[str, Any]:
        cached = self._lru.get(ep_idx)
        if cached is not None:
            self._lru.move_to_end(ep_idx)
            return cached
        ep = _load_episode_arrays(self.ep_paths[ep_idx], need_depth_seg=True)
        self._lru[ep_idx] = ep
        if len(self._lru) > self.cache_episodes:
            self._lru.popitem(last=False)
        return ep

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ep_idx, t = self.windows[index]
        ep = self._get_episode(ep_idx)
        l_len = self.hist_len
        hor = self.horizon
        t_len = int(ep["body_poses"].shape[0])

        valid_strides = [s for s in self.stride_choices if t + s * hor < t_len]
        if not valid_strides:
            stride = 1
        elif len(valid_strides) == 1:
            stride = valid_strides[0]
        else:
            stride = random.choice(valid_strides)

        hist_idx = [max(0, t - stride * (l_len - 1 - i)) for i in range(l_len)]
        if (
            self.training
            and self.edge_clamp_prob > 0.0
            and l_len >= 2
            and random.random() < self.edge_clamp_prob
        ):
            k_rep = random.randint(0, l_len - 2)
            earliest = hist_idx[l_len - 1 - k_rep]
            hist_idx = [max(idx, earliest) for idx in hist_idx]

        fut_idx = [t + stride * (1 + h) for h in range(hor)]
        prev_t = max(0, t - stride)
        has_prev = t >= stride
        is_real = (
            ep["is_real_obs"]
            if self.is_real_obs_override is None
            else self.is_real_obs_override
        )

        item: dict[str, Any] = {
            "depth_hist": np.ascontiguousarray(ep["depth_0p1mm"][hist_idx]),
            "seg_hist": np.ascontiguousarray(ep["seg_id"][hist_idx]),
            "cam_K": np.ascontiguousarray(ep["cam_K"]),
            "cam2world_hist": np.ascontiguousarray(ep["cam2world"][hist_idx]),
            "body_poses_t": np.ascontiguousarray(ep["body_poses"][t]),
            "body_poses_prev": np.ascontiguousarray(ep["body_poses"][prev_t]),
            "body_poses_fut": np.ascontiguousarray(ep["body_poses"][fut_idx]),
            "has_prev": np.bool_(has_prev),
            "ee_pts_hist": np.ascontiguousarray(ep["ee_pts_obs"][hist_idx]),
            "ee_normals_hist": np.ascontiguousarray(ep["ee_normals_obs"][hist_idx]),
            "ee_radii_hist": np.ascontiguousarray(ep["ee_radii_obs"][hist_idx]),
            "ee_valid_hist": np.ascontiguousarray(ep["ee_valid_obs"][hist_idx]),
            "ee_pts_cmd_hist": np.ascontiguousarray(ep["ee_pts_cmd"][hist_idx]),
            "ee_pts_cmd_future": np.ascontiguousarray(ep["ee_pts_cmd"][fut_idx]),
            "ee_normals_cmd_future": np.ascontiguousarray(
                ep["ee_normals_cmd"][fut_idx]
            ),
            "ee_radii_cmd_future": np.ascontiguousarray(ep["ee_radii_cmd"][fut_idx]),
            "ee_valid_cmd_future": np.ascontiguousarray(ep["ee_valid_cmd"][fut_idx]),
            "ee_pts_obs_future": np.ascontiguousarray(ep["ee_pts_obs"][fut_idx]),
            "ee_normals_obs_future": np.ascontiguousarray(
                ep["ee_normals_obs"][fut_idx]
            ),
            "ee_radii_obs_future": np.ascontiguousarray(ep["ee_radii_obs"][fut_idx]),
            "ee_valid_obs_future": np.ascontiguousarray(ep["ee_valid_obs"][fut_idx]),
            "cond_mode": np.int64(ep["cond_mode"]),
            "dt_s": np.float32(ep["dt_s"] * float(stride)),
            "is_real_obs": np.bool_(is_real),
            "episode_id": np.int64(ep_idx),
            "timestep": np.int64(t),
            "hidden_locked": np.bool_(ep["hidden_locked"]),
            "contact_flag": np.bool_(ep["contact_ee"][t]),
            "t_contact": np.float32(ep["t_contact"]),
            "interaction_type": np.int64(ep["interaction_type"]),
            "submode": ep["submode"],
            "pair_id": np.int64(ep["pair_id"]),
            "pair_kind": ep["pair_kind"],
            "pair_arm": np.int64(ep["pair_arm"]),
        }
        if self.need_future_depth:
            item["depth_fut"] = np.ascontiguousarray(ep["depth_0p1mm"][fut_idx])
            item["cam2world_fut"] = np.ascontiguousarray(ep["cam2world"][fut_idx])
        return item


class EpisodeWindowSampler(Sampler[int]):
    """Block-shuffled episode-grouped sampler maximizing episode LRU cache hit rate."""

    def __init__(
        self,
        dataset: Stage1V2Dataset,
        *,
        block_episodes: int = 64,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.block_episodes = max(1, int(block_episodes))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0

        valid_eps = [i for i, ws in enumerate(dataset.ep_window_indices) if ws]
        if not valid_eps:
            raise ValueError("Dataset has zero episodes with valid windows")
        self._valid_eps = valid_eps
        self._num_samples = self._compute_rank_length()

    def _partition_episodes(
        self, ep_order: list[int], rank: int | None = None
    ) -> list[int]:
        if self.world_size == 1:
            return ep_order
        r_idx = self.rank if rank is None else rank
        n_total = len(ep_order)
        target_len = max(n_total, self.world_size)
        rem = target_len % self.world_size
        if rem > 0:
            target_len += self.world_size - rem
        if target_len > n_total:
            reps = (target_len + n_total - 1) // n_total
            ep_order = (ep_order * reps)[:target_len]
        return ep_order[r_idx :: self.world_size]

    def _compute_rank_length(self) -> int:
        if self.world_size == 1:
            return len(self.dataset)
        max_len = 0
        for r in range(self.world_size):
            eps_r = self._partition_episodes(list(self._valid_eps), rank=r)
            cnt = sum(len(self.dataset.ep_window_indices[e]) for e in eps_r)
            max_len = max(max_len, cnt)
        # Uniform per-rank window count across ranks for deadlock-free DDP.
        return max_len

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed for deterministic multi-epoch shuffling."""
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        ep_order = list(self._valid_eps)
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        if self.shuffle:
            rng.shuffle(ep_order)
        rank_eps = self._partition_episodes(ep_order)

        indices: list[int] = []
        step = self.block_episodes
        for start in range(0, len(rank_eps), step):
            block_w: list[int] = []
            for e_idx in rank_eps[start : start + step]:
                block_w.extend(self.dataset.ep_window_indices[e_idx])
            if self.shuffle and len(block_w) > 1:
                rng.shuffle(block_w)
            indices.extend(block_w)

        while len(indices) < self._num_samples:
            extra = self._num_samples - len(indices)
            indices.extend(indices[:extra])
        if len(indices) > self._num_samples:
            indices = indices[: self._num_samples]
        return iter(indices)

    def __len__(self) -> int:
        return self._num_samples


class MultiSourceWindowSampler(Sampler[int]):
    """DDP-safe fixed-ratio Sim + Real sampler for ``ConcatDataset([sim, *reals])``.

    Guarantees every batch of size ``batch_size`` contains an exact deterministic
    split ``n_sim + n_real`` with identical epoch length across all DDP ranks while
    preserving episode-blocked LRU cache locality inside each source dataset.
    """

    def __init__(
        self,
        sim_dataset: Stage1V2Dataset,
        real_datasets: list[Stage1V2Dataset],
        *,
        batch_size: int,
        real_mix_ratio: float = 0.25,
        real_dir_weights: list[float] | None = None,
        block_episodes: int = 64,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (0.0 <= real_mix_ratio < 1.0):
            raise ValueError(f"real_mix_ratio must be in [0, 1), got {real_mix_ratio}")
        self.batch_size = int(batch_size)
        self.real_mix_ratio = float(real_mix_ratio)
        self.epoch = 0

        self.sim_sampler = EpisodeWindowSampler(
            sim_dataset,
            block_episodes=block_episodes,
            shuffle=shuffle,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        self.real_samplers = [
            EpisodeWindowSampler(
                ds,
                block_episodes=block_episodes,
                shuffle=shuffle,
                seed=seed + 101 * (i + 1),
                rank=rank,
                world_size=world_size,
            )
            for i, ds in enumerate(real_datasets)
        ]
        if self.real_samplers:
            if real_dir_weights is None:
                raw_w = [1.0] * len(self.real_samplers)
            else:
                if len(real_dir_weights) != len(self.real_samplers):
                    raise ValueError(
                        f"real_dir_weights len ({len(real_dir_weights)}) != "
                        f"real_datasets len ({len(self.real_samplers)})"
                    )
                raw_w = [float(w) for w in real_dir_weights]
                if any(w <= 0.0 for w in raw_w):
                    raise ValueError(f"All real_dir_weights must be > 0, got {raw_w}")
            w_sum = sum(raw_w)
            self.real_weights = [w / w_sum for w in raw_w]
        else:
            self.real_weights = []

        self._offsets: list[int] = [0]
        cur = len(sim_dataset)
        for ds in real_datasets:
            self._offsets.append(cur)
            cur += len(ds)

        if self.real_samplers and self.real_mix_ratio > 0.0 and self.batch_size >= 2:
            n_real = max(1, int(round(self.batch_size * self.real_mix_ratio)))
            self.n_real_per_batch = min(n_real, self.batch_size - 1)
        else:
            self.n_real_per_batch = 0
        self.n_sim_per_batch = self.batch_size - self.n_real_per_batch
        self.n_batches = max(1, len(self.sim_sampler) // self.n_sim_per_batch)
        self._num_samples = self.n_batches * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.sim_sampler.set_epoch(self.epoch)
        for rs in self.real_samplers:
            rs.set_epoch(self.epoch)

    def __iter__(self) -> Iterator[int]:
        self.sim_sampler.set_epoch(self.epoch)
        sim_pool = list(self.sim_sampler)
        need_sim = self.n_batches * self.n_sim_per_batch
        while len(sim_pool) < need_sim:
            sim_pool.extend(sim_pool[: need_sim - len(sim_pool)])

        real_pools: list[list[int]] = []
        src_schedule: list[int] = []
        if self.n_real_per_batch > 0:
            need_real_total = self.n_batches * self.n_real_per_batch
            # Deterministic smooth weighted schedule (deficit tracking) hitting exact real_weights.
            acc = [0.0] * len(self.real_samplers)
            per_src_cnt = [0] * len(self.real_samplers)
            for _ in range(need_real_total):
                for j, wj in enumerate(self.real_weights):
                    acc[j] += wj
                best = max(range(len(acc)), key=lambda j: acc[j])
                acc[best] -= 1.0
                src_schedule.append(best)
                per_src_cnt[best] += 1

            for i, rs in enumerate(self.real_samplers):
                off = self._offsets[i + 1]
                sub_ep = 0
                pool: list[int] = []
                need_i = max(1, per_src_cnt[i])
                while len(pool) < need_i:
                    rs.set_epoch(self.epoch * 1009 + sub_ep)
                    pool.extend(off + idx for idx in rs)
                    sub_ep += 1
                real_pools.append(pool)

        indices: list[int] = []
        sim_cur = 0
        real_curs = [0] * len(real_pools)
        sched_pos = 0
        for _ in range(self.n_batches):
            indices.extend(sim_pool[sim_cur : sim_cur + self.n_sim_per_batch])
            sim_cur += self.n_sim_per_batch
            for _ in range(self.n_real_per_batch):
                src_i = src_schedule[sched_pos]
                sched_pos += 1
                c = real_curs[src_i]
                indices.append(real_pools[src_i][c])
                real_curs[src_i] = c + 1
        return iter(indices)

    def __len__(self) -> int:
        return self._num_samples


def _pad_views_arrays(
    samples: list[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    """Pad heterogeneous-view arrays to fixed ``max(NUM_VIEWS, max_v)`` (zero compile churn)."""
    bsz = len(samples)
    v_counts = [int(s["depth_hist"].shape[1]) for s in samples]
    v_max = max(NUM_VIEWS, max(v_counts))
    out: dict[str, torch.Tensor] = {}
    same_v = all(v == v_max for v in v_counts)

    if same_v:
        for k in ("depth_hist", "seg_hist", "cam_K", "cam2world_hist"):
            out[k] = torch.from_numpy(np.stack([s[k] for s in samples], axis=0))
        if "depth_fut" in samples[0]:
            out["depth_fut"] = torch.from_numpy(
                np.stack([s["depth_fut"] for s in samples], axis=0)
            )
            out["cam2world_fut"] = torch.from_numpy(
                np.stack([s["cam2world_fut"] for s in samples], axis=0)
            )
        return out

    l_len, _, img_h, img_w = samples[0]["depth_hist"].shape
    d_hist = np.zeros((bsz, l_len, v_max, img_h, img_w), dtype=np.uint16)
    s_hist = np.zeros((bsz, l_len, v_max, img_h, img_w), dtype=np.uint8)
    cam_k = np.broadcast_to(np.eye(3, dtype=np.float32), (bsz, v_max, 3, 3)).copy()
    c2w_h = np.broadcast_to(
        np.eye(4, dtype=np.float32), (bsz, l_len, v_max, 4, 4)
    ).copy()
    for i, s in enumerate(samples):
        v = v_counts[i]
        d_hist[i, :, :v] = s["depth_hist"]
        s_hist[i, :, :v] = s["seg_hist"]
        cam_k[i, :v] = s["cam_K"]
        c2w_h[i, :, :v] = s["cam2world_hist"]
    out["depth_hist"] = torch.from_numpy(d_hist)
    out["seg_hist"] = torch.from_numpy(s_hist)
    out["cam_K"] = torch.from_numpy(cam_k)
    out["cam2world_hist"] = torch.from_numpy(c2w_h)

    if "depth_fut" in samples[0]:
        hor = int(samples[0]["depth_fut"].shape[0])
        d_fut = np.zeros((bsz, hor, v_max, img_h, img_w), dtype=np.uint16)
        c2w_f = np.broadcast_to(
            np.eye(4, dtype=np.float32), (bsz, hor, v_max, 4, 4)
        ).copy()
        for i, s in enumerate(samples):
            v = v_counts[i]
            d_fut[i, :, :v] = s["depth_fut"]
            c2w_f[i, :, :v] = s["cam2world_fut"]
        out["depth_fut"] = torch.from_numpy(d_fut)
        out["cam2world_fut"] = torch.from_numpy(c2w_f)
    return out


def _pad_bodies(
    samples: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(samples)
    hor = int(samples[0]["body_poses_fut"].shape[0])
    m_max = max(1, max(int(s["body_poses_t"].shape[0]) for s in samples))

    p_t = np.zeros((bsz, m_max, 7), dtype=np.float32)
    p_prev = np.zeros((bsz, m_max, 7), dtype=np.float32)
    p_fut = np.zeros((bsz, hor, m_max, 7), dtype=np.float32)
    p_t[..., 3] = 1.0
    p_prev[..., 3] = 1.0
    p_fut[..., 3] = 1.0
    b_val = np.zeros((bsz, m_max), dtype=bool)

    for i, s in enumerate(samples):
        m = int(s["body_poses_t"].shape[0])
        if m > 0:
            p_t[i, :m] = s["body_poses_t"]
            p_prev[i, :m] = s["body_poses_prev"]
            p_fut[i, :, :m] = s["body_poses_fut"]
            b_val[i, :m] = True
    return (
        torch.from_numpy(p_t),
        torch.from_numpy(p_prev),
        torch.from_numpy(p_fut),
        torch.from_numpy(b_val),
    )


def collate_stage1_v2(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-body and variable-view raw windows with compact uint16/uint8 CPU tensors."""
    if not samples:
        raise ValueError("Cannot collate empty batch")
    p_t, p_prev, p_fut, b_val = _pad_bodies(samples)
    view_padded = _pad_views_arrays(samples)
    batch: dict[str, Any] = {
        "body_poses_t": p_t,
        "body_poses_prev": p_prev,
        "body_poses_fut": p_fut,
        "body_valid": b_val,
        **view_padded,
    }
    str_keys = ("submode", "pair_kind")
    skip_keys = {
        "body_poses_t",
        "body_poses_prev",
        "body_poses_fut",
        *view_padded.keys(),
        *str_keys,
    }
    for k in str_keys:
        batch[k] = [str(s[k]) for s in samples]
    for k in samples[0]:
        if k in skip_keys:
            continue
        vals = [s[k] for s in samples]
        first = vals[0]
        if isinstance(first, np.ndarray):
            batch[k] = torch.from_numpy(np.stack(vals, axis=0))
        else:
            batch[k] = torch.as_tensor(np.asarray(vals))
    return batch


def _masked_quantile_1d(
    values: torch.Tensor, mask: torch.Tensor, q: float
) -> torch.Tensor:
    """Zero-sync vectorized masked quantile along dim=1 for ``[B, K]``."""
    k_len = values.shape[1]
    v_inf = torch.where(mask, values, torch.full_like(values, float("inf")))
    v_sorted, _ = torch.sort(v_inf, dim=1)
    cnt = mask.long().sum(dim=1)
    idx = (cnt.float() * q).long().clamp(0, max(k_len - 1, 0))
    out = v_sorted.gather(1, idx.unsqueeze(1)).squeeze(1)
    return torch.where(cnt > 0, out, torch.zeros_like(out))


def _compute_scene_origin_gpu(
    xyz_t_w: torch.Tensor,
    valid_t: torch.Tensor,
    *,
    origin_mode: str,
    workspace_anchor: tuple[float, float, float],
    ee_pts_t: torch.Tensor | None = None,
    ee_valid_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute gravity-aligned window origin ``[B, 3]`` (ZERO ``obj_id``, ZERO world-Z clamp)."""
    bsz = xyz_t_w.shape[0]
    dev = xyz_t_w.device
    if origin_mode == "workspace":
        return (
            torch.tensor(workspace_anchor, device=dev, dtype=torch.float32)
            .unsqueeze(0)
            .expand(bsz, 3)
            .clone()
        )
    if origin_mode not in ("agent_anchored", "scene_median"):
        raise ValueError(
            f"Unsupported origin_mode={origin_mode!r}; "
            "expected 'agent_anchored', 'scene_median', or 'workspace'"
        )

    # Subsample dense grids/clouds for fast zero-sync quantile estimation (~2,700 pts).
    if xyz_t_w.ndim == 5:
        pts_s = xyz_t_w[:, :, ::4, ::4].reshape(bsz, -1, 3).float()
        val_s = valid_t[:, :, ::4, ::4].reshape(bsz, -1).bool()
    elif xyz_t_w.ndim == 3 and xyz_t_w.shape[1] > 4096:
        step = max(1, xyz_t_w.shape[1] // 2700)
        pts_s = xyz_t_w[:, ::step].float()
        val_s = valid_t[:, ::step].bool()
    else:
        pts_s = xyz_t_w.reshape(bsz, -1, 3).float()
        val_s = valid_t.reshape(bsz, -1).bool()

    z = pts_s[..., 2]
    z_med = _masked_quantile_1d(z, val_s, 0.50)
    near_m = val_s & (z >= z_med[:, None] - 0.50) & (z <= z_med[:, None] + 0.50)
    use_near = near_m.sum(dim=1, keepdim=True) >= 16
    base_m = torch.where(use_near, near_m, val_s)

    z_tbl = _masked_quantile_1d(z, base_m, 0.15)
    above_m = base_m & (z >= (z_tbl[:, None] + 0.015)) & (z <= (z_tbl[:, None] + 0.35))
    use_above = above_m.sum(dim=1, keepdim=True) >= 32
    xy_m = torch.where(use_above, above_m, base_m)

    ox = _masked_quantile_1d(pts_s[..., 0], xy_m, 0.50)
    oy = _masked_quantile_1d(pts_s[..., 1], xy_m, 0.50)
    scene_orig = torch.stack((ox, oy, z_tbl), dim=-1)

    if origin_mode == "scene_median" or ee_pts_t is None or ee_valid_t is None:
        return scene_orig

    # Agent-anchored mode: estimate local support plane purely relative to ee_c[:, 2].
    ev = ee_valid_t.to(device=dev, dtype=torch.bool)
    if ev.ndim == 1:
        ev = ev.unsqueeze(-1).expand(bsz, ee_pts_t.shape[1])
    has_ee = ev.any(dim=1)
    ee_c = torch.where(ev[..., None], ee_pts_t.float(), 0.0).sum(
        dim=1
    ) / ev.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    dxy = (pts_s[..., :2] - ee_c[:, None, :2]).norm(dim=-1)
    ee_z = ee_c[:, 2:3]
    local_m = val_s & (dxy <= 0.50) & (z >= ee_z - 0.45) & (z <= ee_z + 0.15)
    use_local = (local_m.sum(dim=1, keepdim=True) >= 16) & has_ee[:, None]
    z_local_raw = _masked_quantile_1d(z, torch.where(use_local, local_m, base_m), 0.15)
    z_local = torch.clamp(z_local_raw, min=ee_c[:, 2] - 0.35, max=ee_c[:, 2] + 0.05)
    z_ag = torch.maximum(z_local, ee_c[:, 2] - 0.16)
    ag_orig = torch.stack((ee_c[:, 0], ee_c[:, 1], z_ag), dim=-1)
    return torch.where(has_ee[:, None], ag_orig, scene_orig)


def _compute_normals_from_xyz_grid(
    xyz_w: torch.Tensor,
    valid: torch.Tensor,
    cam2world: torch.Tensor,
    *,
    edge_thresh_m: float = 0.04,
) -> torch.Tensor:
    """Fast cross-product world normals for ``[N, H, W, 3]`` degraded grids with edge rejection."""
    n, h, w, _ = xyz_w.shape
    nrm_w = torch.zeros_like(xyz_w)
    if h < 3 or w < 3:
        return nrm_w
    c_pt = xyz_w[:, 1:-1, 1:-1]
    dx = xyz_w[:, 1:-1, 2:] - xyz_w[:, 1:-1, :-2]
    dy = xyz_w[:, 2:, 1:-1] - xyz_w[:, :-2, 1:-1]
    cross = torch.linalg.cross(dy, dx, dim=-1)
    cn = cross.norm(dim=-1)
    edge_ok = (
        ((xyz_w[:, 1:-1, :-2] - c_pt).norm(dim=-1) < edge_thresh_m)
        & ((xyz_w[:, 1:-1, 2:] - c_pt).norm(dim=-1) < edge_thresh_m)
        & ((xyz_w[:, :-2, 1:-1] - c_pt).norm(dim=-1) < edge_thresh_m)
        & ((xyz_w[:, 2:, 1:-1] - c_pt).norm(dim=-1) < edge_thresh_m)
    )
    ok = (
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, :-2]
        & valid[:, 1:-1, 2:]
        & valid[:, :-2, 1:-1]
        & valid[:, 2:, 1:-1]
        & edge_ok
        & (cn > 1e-8)
    )
    unit = cross / cn.clamp_min(1e-8).unsqueeze(-1)
    cam_pos = cam2world[:, :3, 3].float().view(n, 1, 1, 3)
    to_cam = cam_pos - c_pt
    unit = torch.where((unit * to_cam).sum(dim=-1, keepdim=True) < 0.0, -unit, unit)
    nrm_w[:, 1:-1, 1:-1] = torch.where(ok.unsqueeze(-1), unit, 0.0)
    return nrm_w


def _sample_stratified_indices(
    valid: torch.Tensor,
    pref_mask: torch.Tensor,
    k: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync GPU top-k sampler preferring ``pref_mask`` then ``valid``."""
    m_rows, s_len = valid.shape
    dev = valid.device
    k_eff = min(k, s_len)
    u = torch.rand((m_rows, s_len), device=dev, generator=gen)
    score = torch.where(pref_mask, u + 2.0, torch.where(valid, u + 1.0, u - 2.0))
    _, idx = torch.topk(score, k=k_eff, dim=1, sorted=False)
    sel_valid = valid.gather(1, idx)
    if k_eff < k:
        pad = k - k_eff
        idx = torch.cat(
            (idx, torch.zeros((m_rows, pad), device=dev, dtype=idx.dtype)), dim=1
        )
        sel_valid = torch.cat(
            (sel_valid, torch.zeros((m_rows, pad), device=dev, dtype=torch.bool)), dim=1
        )
    return idx, sel_valid


def _sample_scene_points_m0(
    pts_l: torch.Tensor,
    nrm_l: torch.Tensor,
    valid: torch.Tensor,
    num_pts: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Stratified GPU sampling: half fine local core (<=0.25m) + half global (<=0.65m)."""
    bsz, win_l, s_len, _ = pts_l.shape
    m_rows = bsz * win_l
    pf = pts_l.reshape(m_rows, s_len, 3)
    nf = nrm_l.reshape(m_rows, s_len, 3)
    vf = valid.reshape(m_rows, s_len)

    n_loc = num_pts // 2
    n_glb = num_pts - n_loc
    in_loc = vf & (pf.abs().amax(dim=-1) < 0.25)
    in_glb = vf & (pf.abs().amax(dim=-1) < 0.65) & (~in_loc)

    idx_l, val_l = _sample_stratified_indices(vf, in_loc, n_loc, gen)
    idx_g, val_g = _sample_stratified_indices(vf, in_glb, n_glb, gen)
    idx = torch.cat((idx_l, idx_g), dim=1)
    sel_v = torch.cat((val_l, val_g), dim=1)

    idx3 = idx.unsqueeze(-1).expand(-1, -1, 3)
    p_s = torch.where(sel_v[..., None], pf.gather(1, idx3), 0.0)
    n_s = torch.where(sel_v[..., None], nf.gather(1, idx3), 0.0)
    out = torch.cat((p_s, n_s, sel_v.float().unsqueeze(-1)), dim=-1)
    return out.view(bsz, win_l, num_pts, 7)


def _build_m1_voxel_and_coarse(
    pts_l: torch.Tensor,
    nrm_l: torch.Tensor,
    valid: torch.Tensor,
    depth_t: torch.Tensor,
    cam_k: torch.Tensor,
    cam2world_t: torch.Tensor,
    origin_w: torch.Tensor,
    rot_w2l: torch.Tensor,
    *,
    fine_voxel_size: float = 0.005,
    max_fine_voxels: int = 2048,
    fine_core_half: float = 0.20,
    coarse_grid_size: int = 48,
    coarse_half: float = 0.60,
) -> dict[str, torch.Tensor]:
    """GPU Morton 5 mm voxelization + 48^3 coarse scatter + active-view normalized visibility."""
    bsz, win_l, s_len, _ = pts_l.shape
    dev = pts_l.device

    t_oh = (
        F.one_hot(torch.arange(win_l, device=dev), num_classes=win_l)
        .float()
        .view(1, win_l, 1, win_l)
        .expand(bsz, win_l, s_len, win_l)
        .reshape(bsz, win_l * s_len, win_l)
    )
    pts_flat = pts_l.reshape(bsz, win_l * s_len, 3)
    nrm_flat = nrm_l.reshape(bsz, win_l * s_len, 3)
    val_flat = valid.reshape(bsz, win_l * s_len)
    priority_mask = pts_flat[..., 2] > 0.012

    vox = morton3d_sort_voxels(
        pts_flat,
        val_flat,
        voxel_size=fine_voxel_size,
        max_voxels=max_fine_voxels,
        core_half=fine_core_half,
        feats=torch.cat((nrm_flat, t_oh), dim=-1),
        priority_mask=priority_mask,
    )
    vox_centers_l = vox["voxel_centers"]
    vox_valid = vox["voxel_valid"]
    vox_centers_w = _apply_rot_inv(vox_centers_l, rot_w2l) + origin_w[:, None, :]
    v_free, v_surf, v_unk = projective_voxel_visibility_gpu(
        vox_centers_w, depth_t, cam_k, cam2world_t, margin_m=0.015
    )
    v_vis = torch.stack((v_free, v_surf, v_unk), dim=-1)

    vf = vox["voxel_feats"]
    v_nrm = vf[..., :3]
    v_nrm = v_nrm / v_nrm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v_occ = (vf[..., 3 : 3 + win_l] * vox["voxel_counts"][..., None]).clamp(0.0, 1.0)
    sub_off = vox["subvoxel_offset"] / fine_voxel_size
    # Zero absolute XY beacon: use z-height above support plane only; 3D-RoPE carries relative XYZ.
    voxel_feats = torch.cat(
        (vox_centers_l[..., 2:3], sub_off, v_nrm, v_vis, v_occ), dim=-1
    ) * vox_valid.float().unsqueeze(-1)

    # 48^3 coarse 25 mm grid: [occ(L=4), vis_free, vis_surf, vis_unk, log1p(count / n_active_views)].
    g = coarse_grid_size
    cell = (2.0 * coarse_half) / float(g)
    in_b = val_flat & (pts_flat.abs().amax(dim=-1) < coarse_half)
    ijk = torch.floor((pts_flat + coarse_half) / cell).long().clamp(0, g - 1)
    lin = (ijk[..., 0] * g + ijk[..., 1]) * g + ijk[..., 2]

    occ_grid = torch.zeros((bsz, win_l, g * g * g), device=dev, dtype=torch.float32)
    occ_grid.scatter_add_(
        2,
        lin.unsqueeze(1).expand(bsz, win_l, -1),
        (t_oh * in_b.float().unsqueeze(-1)).transpose(1, 2),
    )
    occ_grid = occ_grid.clamp(0.0, 1.0)

    n_active_views = (
        (depth_t.to(dtype=torch.int32) > 200)
        .any(dim=(-2, -1))
        .float()
        .sum(dim=1)
        .clamp_min(1.0)
    )
    cnt_grid = torch.zeros((bsz, 1, g * g * g), device=dev, dtype=torch.float32)
    cnt_grid.scatter_add_(2, lin.unsqueeze(1), in_b.float().unsqueeze(1))
    cnt_grid = torch.log1p(cnt_grid / n_active_views[:, None, None])

    g_vis = g // 2 if (g >= 32 and g % 2 == 0) else g
    cell_vis = (2.0 * coarse_half) / float(g_vis)
    axis = (
        torch.arange(g_vis, device=dev, dtype=torch.float32) + 0.5
    ) * cell_vis - coarse_half
    gx, gy, gz = torch.meshgrid(axis, axis, axis, indexing="ij")
    c_local = (
        torch.stack((gx, gy, gz), dim=-1)
        .reshape(1, g_vis * g_vis * g_vis, 3)
        .expand(bsz, -1, -1)
    )
    c_world = _apply_rot_inv(c_local, rot_w2l) + origin_w[:, None, :]
    c_free, c_surf, c_unk = projective_voxel_visibility_gpu(
        c_world, depth_t, cam_k, cam2world_t, margin_m=0.025
    )
    vis_grid = torch.stack((c_free, c_surf, c_unk), dim=1).view(
        bsz, 3, g_vis, g_vis, g_vis
    )
    if g_vis != g:
        vis_grid = F.interpolate(
            vis_grid, size=(g, g, g), mode="trilinear", align_corners=False
        )
    coarse_grid = torch.cat(
        (
            occ_grid.view(bsz, win_l, g, g, g),
            vis_grid,
            cnt_grid.view(bsz, 1, g, g, g),
        ),
        dim=1,
    )
    return {
        "voxel_centers": vox_centers_l,
        "voxel_feats": voxel_feats,
        "voxel_valid": vox_valid,
        "coarse_grid": coarse_grid,
    }


def _sample_queries_and_propagate_gt(
    xyz_t_w: torch.Tensor,
    nrm_t_w: torch.Tensor,
    val_t: torch.Tensor,
    seg_t: torch.Tensor,
    origin_w: torch.Tensor,
    rot_w2l: torch.Tensor,
    body_poses_t: torch.Tensor,
    body_poses_prev: torch.Tensor,
    body_poses_fut: torch.Tensor,
    body_valid: torch.Tensor,
    has_prev: torch.Tensor,
    is_real_obs: torch.Tensor,
    *,
    num_queries: int,
    gen: torch.Generator,
    query_origin_w: torch.Tensor | None = None,
    table_z_w: torch.Tensor | None = None,
    val_t_deg: torch.Tensor | None = None,
    depth_fut: torch.Tensor | None = None,
    cam_k: torch.Tensor | None = None,
    cam2world_fut: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Sample visible queries (ZERO ``seg_id >= 2`` bias, ZERO ``SEG_IGNORE``) and SE(3) GT."""
    bsz = xyz_t_w.shape[0]
    hor = body_poses_fut.shape[1]
    m_max = body_poses_t.shape[1]

    pts_w = xyz_t_w.reshape(bsz, -1, 3).float()
    nrm_w = nrm_t_w.reshape(bsz, -1, 3).float()
    val_f = val_t.reshape(bsz, -1).bool()
    seg_f = seg_t.reshape(bsz, -1).long()
    val_deg_f = val_t_deg.reshape(bsz, -1).bool() if val_t_deg is not None else val_f

    # Purely geometric local coordinates for query selection — NEVER reads seg_id >= 2!
    sel_orig = origin_w if query_origin_w is None else query_origin_w
    pts_l_all = _apply_rot(pts_w - sel_orig[:, None, :], rot_w2l)
    in_core_xy = (pts_l_all[..., 0].abs() < 0.25) & (pts_l_all[..., 1].abs() < 0.25)
    above_core = (
        val_f & in_core_xy & (pts_l_all[..., 2] >= 0.008) & (pts_l_all[..., 2] <= 0.35)
    )
    fine_core = (
        val_f
        & in_core_xy
        & (pts_l_all[..., 2] >= -0.05)
        & (pts_l_all[..., 2] <= 0.40)
        & (~above_core)
    )
    coarse_zone = val_f & (pts_l_all.abs().amax(dim=-1) < 0.60) & (~in_core_xy)

    q_above = num_queries * 3 // 8
    q_core = num_queries * 3 // 8
    q_glob = num_queries - q_above - q_core

    i1, v1 = _sample_stratified_indices(val_f, above_core, q_above, gen)
    i2, v2 = _sample_stratified_indices(val_f, fine_core, q_core, gen)
    i3, v3 = _sample_stratified_indices(val_f, coarse_zone, q_glob, gen)
    q_idx = torch.cat((i1, i2, i3), dim=1)
    q_val = torch.cat((v1, v2, v3), dim=1)

    q_idx3 = q_idx.unsqueeze(-1).expand(-1, -1, 3)
    q_w = torch.where(q_val[..., None], pts_w.gather(1, q_idx3), 0.0)
    # Zero query_normals on pixels dropped/occluded in degraded frame t (no hidden normal leak).
    q_obs_t = q_val & val_deg_f.gather(1, q_idx)
    q_nrm_w = torch.where(q_obs_t[..., None], nrm_w.gather(1, q_idx3), 0.0)

    # Read seg_id STRICTLY as supervision label AFTER sampling!
    q_seg = seg_f.gather(1, q_idx)
    is_ignore_seg = q_seg == SEG_IGNORE
    is_static_seg = q_seg == SEG_STATIC
    raw_obj = torch.where(
        (q_seg >= SEG_OBJ_START) & (~is_ignore_seg),
        q_seg - (SEG_OBJ_START - 1),
        torch.zeros_like(q_seg),
    )
    in_body_range = (raw_obj >= 1) & (raw_obj <= m_max)
    b_idx = (raw_obj - 1).clamp(0, max(m_max - 1, 0))
    body_ok = body_valid.gather(1, b_idx) & in_body_range
    is_dyn = body_ok & (~is_static_seg) & (~is_ignore_seg)
    q_val = q_val & (~is_ignore_seg) & (is_static_seg | is_dyn)
    q_obj = torch.where(q_val & is_dyn, raw_obj, torch.zeros_like(raw_obj))
    q_w = torch.where(q_val[..., None], q_w, 0.0)
    q_nrm_w = torch.where(q_val[..., None], q_nrm_w, 0.0)

    # Exact SE(3) rigid-body material-point propagation (ZERO next-frame NN!).
    b_idx7 = b_idx.unsqueeze(-1).expand(-1, -1, 7)
    pose_t = body_poses_t.gather(1, b_idx7)  # [B, Q, 7]
    p_t, r_t = pose_t[..., :3], quat_wxyz_to_rotmat_torch(pose_t[..., 3:7])
    q_body = torch.einsum("bqij,bqi->bqj", r_t, q_w - p_t)

    # Future horizon positions y_i(t+h) = R_{b,t+h} @ q_body + p_{b,t+h}.
    b_idx_h7 = b_idx[:, None, :, None].expand(-1, hor, -1, 7)
    pose_f = body_poses_fut.gather(2, b_idx_h7).transpose(1, 2)  # [B, Q, H, 7]
    p_f, r_f = pose_f[..., :3], quat_wxyz_to_rotmat_torch(pose_f[..., 3:7])
    y_dyn_w = torch.einsum("bqhij,bqj->bqhi", r_f, q_body) + p_f
    q_fut_w = torch.where(
        is_dyn[:, :, None, None], y_dyn_w, q_w[:, :, None, :].expand(-1, -1, hor, -1)
    )
    q_fut_w = torch.where(q_val[:, :, None, None], q_fut_w, 0.0)

    # Previous step (t-1) material-point propagation for exact B1 / B_rigid.
    pose_prev = body_poses_prev.gather(1, b_idx7)
    p_pr, r_pr = pose_prev[..., :3], quat_wxyz_to_rotmat_torch(pose_prev[..., 3:7])
    y_prev_w = torch.einsum("bqij,bqj->bqi", r_pr, q_body) + p_pr
    q_prev_w = torch.where(is_dyn[:, :, None], y_prev_w, q_w)
    prev_ok = q_val & has_prev[:, None]
    prev_delta_w = torch.where(prev_ok[..., None], q_w - q_prev_w, 0.0)

    q_val_fut = q_val[:, :, None].expand(-1, -1, hor)
    if depth_fut is not None and cam_k is not None and cam2world_fut is not None:
        vis_steps: list[torch.Tensor] = []
        for h in range(hor):
            _, s_frac, _ = projective_voxel_visibility_gpu(
                q_fut_w[:, :, h, :],
                depth_fut[:, h],
                cam_k,
                cam2world_fut[:, h],
                margin_m=0.02,
            )
            vis_steps.append(s_frac > 0.0)
        q_vis_fut = torch.stack(vis_steps, dim=-1) & q_val_fut
    else:
        q_vis_fut = q_val_fut

    # Transform to scene-anchored local frame (+ yaw / tilt during training).
    q_l = _apply_rot(q_w - origin_w[:, None, :], rot_w2l) * q_val[..., None].float()
    q_nrm_l = _apply_rot(q_nrm_w, rot_w2l) * q_val[..., None].float()
    q_fut_l = (
        _apply_rot(q_fut_w - origin_w[:, None, None, :], rot_w2l)
        * q_val[:, :, None, None].float()
    )
    prev_delta_l = _apply_rot(prev_delta_w, rot_w2l) * prev_ok[..., None].float()

    # Zero forearm poisoning on real data: mask out above-tabletop SEG_STATIC queries
    # in both local frame and unjittered physical height above the support plane.
    above_tbl = q_l[..., 2] > 0.015
    if table_z_w is not None:
        above_tbl = above_tbl | ((q_w[..., 2] - table_z_w[:, None]) > 0.015)
    q_sup_mask = q_val & (~(is_real_obs[:, None] & is_static_seg & above_tbl))

    return {
        "query_pts": q_l,
        "query_normals": q_nrm_l,
        "query_valid": q_val,
        "query_sup_mask": q_sup_mask,
        "query_pts_future": q_fut_l,
        "query_valid_future": q_val_fut,
        "query_vis_future": q_vis_fut,
        "query_obj_id": q_obj,
        "query_link_id": q_obj,
        "query_prev_delta": prev_delta_l,
        "query_prev_valid": prev_ok,
        "query_pts_world": q_w,
        "query_pts_future_world": q_fut_w,
        "query_prev_delta_world": prev_delta_w,
    }


def _corrupt_agent_mask_gpu(
    seg_agent_only: torch.Tensor,
    is_real_obs: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """Randomly erode or drop a small patch of SEG_AGENT on 15% of sim samples."""
    bsz, win_l, n_v, img_h, img_w = seg_agent_only.shape
    dev = seg_agent_only.device
    do_corrupt = (torch.rand((bsz,), device=dev, generator=gen) < 0.15) & (~is_real_obs)
    is_ag = seg_agent_only == SEG_AGENT
    use_erode = torch.rand((bsz,), device=dev, generator=gen) < 0.50
    ag_flat = is_ag.reshape(bsz * win_l * n_v, 1, img_h, img_w).float()
    eroded = (-F.max_pool2d(-ag_flat, kernel_size=3, stride=1, padding=1) > 0.5).view(
        bsz, win_l, n_v, img_h, img_w
    )
    u_n = torch.linspace(0.0, 1.0, img_w, device=dev).view(1, 1, 1, 1, img_w)
    v_n = torch.linspace(0.0, 1.0, img_h, device=dev).view(1, 1, 1, img_h, 1)
    cx = torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen)
    cy = torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen)
    rx = 0.08 + 0.08 * torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen)
    ry = 0.08 + 0.08 * torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen)
    patched = is_ag & ((((u_n - cx) / rx) ** 2 + ((v_n - cy) / ry) ** 2) > 1.0)
    corrupted = torch.where(use_erode[:, None, None, None, None], eroded, patched)
    final_ag = torch.where(do_corrupt[:, None, None, None, None], corrupted, is_ag)
    return torch.where(
        final_ag,
        torch.full_like(seg_agent_only, SEG_AGENT),
        torch.zeros_like(seg_agent_only),
    )


def _jitter_extrinsics_gpu(
    c2w_hist: torch.Tensor,
    is_real_obs: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """Apply per-(batch, view) hand-eye calibration jitter (+-6 mm, +-1 deg) on 50% of sim."""
    bsz, _, n_v, _, _ = c2w_hist.shape
    dev = c2w_hist.device
    do_jit = (torch.rand((bsz,), device=dev, generator=gen) < 0.50) & (~is_real_obs)
    dt = (torch.rand((bsz, n_v, 3), device=dev, generator=gen) - 0.5) * 0.012
    max_rad = math.radians(1.0)
    dr = (torch.rand((bsz, n_v, 3), device=dev, generator=gen) - 0.5) * (2.0 * max_rad)
    m_b = do_jit[:, None, None].float()
    r_jit = _axis_angle_to_rotmat(dr * m_b)
    out = c2w_hist.clone()
    out[..., :3, :3] = torch.matmul(r_jit[:, None], c2w_hist[..., :3, :3])
    out[..., :3, 3] = c2w_hist[..., :3, 3] + (dt * m_b)[:, None]
    return out


def _to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, non_blocking=True)
    return x


def prepare_gpu_batch(
    raw_batch: dict[str, Any],
    device: torch.device,
    *,
    encoder_type: str = "m1_sparse_voxel",
    degradation_mode: str = "train_mix",
    augment_yaw: bool = False,
    training: bool = True,
    oracle_mode: str = "cmd_only",
    origin_mode: str = "agent_anchored",
    workspace_anchor: tuple[float, float, float] = (0.45, 0.0, 0.0),
    num_queries: int = 128,
    num_scene_pts: int = 1024,
    fine_voxel_size: float = 0.005,
    max_fine_voxels: int = 2048,
    fine_core_half: float = 0.20,
    coarse_grid_size: int = 48,
    coarse_half: float = 0.60,
    query_from_clean: bool | None = None,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    """Shared train/eval GPU batch preparation (zero ``obj_id`` input leakage!)."""
    req_deg = resolve_degradation_mode(degradation_mode)
    use_clean_queries = (
        (not training) if query_from_clean is None else bool(query_from_clean)
    )

    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    if rng_seed is not None:
        gen.manual_seed(int(rng_seed))
    else:
        gen.seed()

    with torch.no_grad(), torch.amp.autocast(dev.type, enabled=False):
        depth_hist = _to_device(raw_batch["depth_hist"], dev)  # [B, L, V, H, W] uint16
        seg_hist = _to_device(raw_batch["seg_hist"], dev)  # [B, L, V, H, W] uint8
        cam_k = _to_device(raw_batch["cam_K"], dev).float()  # [B, V, 3, 3]
        c2w_hist = _to_device(
            raw_batch["cam2world_hist"], dev
        ).float()  # [B, L, V, 4, 4]
        bsz, win_l, n_v, img_h, img_w = depth_hist.shape

        dt_s = (
            _to_device(raw_batch["dt_s"], dev).float().reshape(bsz)
            if "dt_s" in raw_batch
            else torch.full((bsz,), DT_S, device=dev, dtype=torch.float32)
        )
        is_real_obs = (
            _to_device(raw_batch["is_real_obs"], dev).bool().reshape(bsz)
            if "is_real_obs" in raw_batch
            else torch.zeros((bsz,), device=dev, dtype=torch.bool)
        )

        cam_k_hist = cam_k[:, None].expand(bsz, win_l, n_v, 3, 3).contiguous()
        # Strictly binary agent mask for scene unprojection (NEVER exposes seg_id >= 2!).
        seg_agent_clean = torch.where(
            seg_hist == SEG_AGENT,
            torch.full_like(seg_hist, SEG_AGENT),
            torch.zeros_like(seg_hist),
        )
        if training:
            seg_agent_obs = _corrupt_agent_mask_gpu(seg_agent_clean, is_real_obs, gen)
            c2w_obs_hist = _jitter_extrinsics_gpu(c2w_hist, is_real_obs, gen)
        else:
            seg_agent_obs = seg_agent_clean
            c2w_obs_hist = c2w_hist

        cond_mode = _to_device(raw_batch["cond_mode"], dev).long().view(bsz)
        is_passive = cond_mode == COND_PASSIVE
        is_interv = cond_mode == COND_INTERVENTIONAL

        ee_pts_hist_w = _to_device(raw_batch["ee_pts_hist"], dev).float()
        ee_nrm_hist_w = _to_device(raw_batch["ee_normals_hist"], dev).float()
        ee_rad_hist = _to_device(raw_batch["ee_radii_hist"], dev).float()
        ee_val_hist_t = _to_device(raw_batch["ee_valid_hist"], dev).bool()
        if ee_val_hist_t.ndim == 2:
            ee_val_hist = ee_val_hist_t.unsqueeze(-1).expand(bsz, win_l, NUM_EE_PTS)
        else:
            ee_val_hist = ee_val_hist_t
        ee_val_hist = ee_val_hist & (~is_passive)[:, None, None]

        # Unproject observation frames; skip normals when degradation will recompute them.
        need_clean_normals = req_deg == "clean" and not training
        xyz_obs_all, nrm_obs_all, val_obs_all = unproject_depth_batch(
            depth_hist,
            cam_k_hist,
            c2w_obs_hist,
            seg_id=seg_agent_obs,
            compute_normals=need_clean_normals,
        )
        if use_clean_queries and training:
            xyz_t_clean, _, val_t_clean = unproject_depth_batch(
                depth_hist[:, -1],
                cam_k,
                c2w_hist[:, -1],
                seg_id=seg_agent_clean[:, -1],
                compute_normals=False,
            )
        else:
            xyz_t_clean, val_t_clean = xyz_obs_all[:, -1], val_obs_all[:, -1]

        # Per-sample train_mix modes: sim 15/25/60 (clean/world_only/d435); real 35/65/0.
        if req_deg == "train_mix":
            u_mix = torch.rand((bsz,), device=dev, generator=gen)
            sm_sim = torch.where(u_mix < 0.15, 0, torch.where(u_mix < 0.40, 1, 2))
            sm_real = torch.where(u_mix < 0.35, 0, 1)
            sample_modes = torch.where(is_real_obs, sm_real, sm_sim)
        elif req_deg == "clean":
            sample_modes = torch.zeros((bsz,), device=dev, dtype=torch.long)
        elif req_deg == "world_only":
            sample_modes = torch.ones((bsz,), device=dev, dtype=torch.long)
        else:
            sample_modes = torch.where(
                is_real_obs,
                torch.ones((bsz,), device=dev, dtype=torch.long),
                torch.full((bsz,), 2, device=dev, dtype=torch.long),
            )

        if req_deg == "clean" and not training:
            depth_deg = torch.where(
                val_obs_all, depth_hist.to(dtype=torch.int32), 0
            ).to(dtype=torch.uint16)
            xyz_deg_w, val_deg = xyz_obs_all, val_obs_all
            nrm_deg_w = nrm_obs_all
        else:
            agent_pos_hint = torch.where(
                ee_val_hist[:, -1, :, None], ee_pts_hist_w[:, -1], 0.0
            ).sum(dim=1) / ee_val_hist[:, -1].float().sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            has_agent = ee_val_hist[:, -1].any(dim=1)
            fallback_anchor = _compute_scene_origin_gpu(
                xyz_obs_all[:, -1],
                val_obs_all[:, -1],
                origin_mode="scene_median",
                workspace_anchor=workspace_anchor,
            )
            agent_pos_arg = torch.where(
                has_agent[:, None], agent_pos_hint, fallback_anchor
            )
            deg_seed = (
                ((int(rng_seed) * 2654435761) & 0x7FFFFFFF)
                if rng_seed is not None
                else None
            )
            depth_deg, xyz_deg_w, val_deg = apply_window_degradation_gpu(
                depth_hist,
                xyz_obs_all,
                val_obs_all,
                cam_k_hist,
                c2w_obs_hist,
                agent_pos_arg,
                mode=req_deg,
                rng_seed=deg_seed,
                drop_views=True if training else None,
                is_real_obs=is_real_obs,
                sample_modes=sample_modes if req_deg == "train_mix" else None,
            )
            nrm_deg_w = _compute_normals_from_xyz_grid(
                xyz_deg_w.reshape(bsz * win_l * n_v, img_h, img_w, 3),
                val_deg.reshape(bsz * win_l * n_v, img_h, img_w),
                c2w_obs_hist.reshape(bsz * win_l * n_v, 4, 4),
                edge_thresh_m=0.04,
            ).view(bsz, win_l, n_v, img_h, img_w, 3)

        # 2x2 pixel stride for dense scene encoding (~2 mm spacing >> 5 mm voxels, 4x faster).
        xyz_scene_w = xyz_deg_w[:, :, :, ::2, ::2].reshape(bsz, win_l, -1, 3)
        nrm_scene_w = nrm_deg_w[:, :, :, ::2, ::2].reshape(bsz, win_l, -1, 3)
        val_scene = val_deg[:, :, :, ::2, ::2].reshape(bsz, win_l, -1)
        depth_t_deg = depth_deg[:, -1]
        val_t_deg = val_deg[:, -1]
        nrm_t_obs = nrm_deg_w[:, -1]

        # Compute gravity-aligned window origin STRICTLY from degraded frame-t observation + EE.
        origin_w_raw = _compute_scene_origin_gpu(
            xyz_scene_w[:, -1],
            val_scene[:, -1],
            origin_mode=origin_mode,
            workspace_anchor=workspace_anchor,
            ee_pts_t=ee_pts_hist_w[:, -1],
            ee_valid_t=ee_val_hist[:, -1],
        )
        origin_w = origin_w_raw
        if training:
            orig_jit_xy = (torch.rand((bsz, 2), device=dev, generator=gen) - 0.5) * 0.10
            orig_jit_z = (torch.rand((bsz, 1), device=dev, generator=gen) - 0.5) * 0.04
            origin_w = origin_w + torch.cat((orig_jit_xy, orig_jit_z), dim=-1)

            yaw = (
                torch.rand((bsz,), device=dev, generator=gen) * (2.0 * math.pi)
                if augment_yaw
                else torch.zeros((bsz,), device=dev, dtype=torch.float32)
            )
            max_tilt = math.radians(5.0)
            pitch = (torch.rand((bsz,), device=dev, generator=gen) - 0.5) * (
                2.0 * max_tilt
            )
            roll = (torch.rand((bsz,), device=dev, generator=gen) - 0.5) * (
                2.0 * max_tilt
            )
            rot_w2l = _build_rot_w2l(yaw, pitch, roll)
        else:
            yaw = torch.zeros((bsz,), device=dev, dtype=torch.float32)
            zeros_b = torch.zeros((bsz,), device=dev, dtype=torch.float32)
            rot_w2l = _build_rot_w2l(yaw, zeros_b, zeros_b)

        pts_scene_l = _apply_rot(xyz_scene_w - origin_w[:, None, None, :], rot_w2l)
        nrm_scene_l = _apply_rot(nrm_scene_w, rot_w2l)

        out: dict[str, Any] = {
            "cond_mode": cond_mode,
            "dt_s": dt_s,
            "is_real_obs": is_real_obs,
            "frame_origin_w": origin_w,
            "frame_yaw": yaw,
            "frame_rot_w2l": rot_w2l,
            "effective_degradation_mode": req_deg,
            "sample_degradation_mode": sample_modes,
            "episode_id": _to_device(raw_batch["episode_id"], dev).long(),
            "timestep": _to_device(raw_batch["timestep"], dev).long(),
            "hidden_locked": _to_device(raw_batch["hidden_locked"], dev).bool(),
            "contact_flag": _to_device(raw_batch["contact_flag"], dev).bool(),
            "t_contact": _to_device(raw_batch["t_contact"], dev).float(),
            "interaction_type": _to_device(raw_batch["interaction_type"], dev).long(),
            "submode": list(raw_batch["submode"]),
            "pair_id": _to_device(raw_batch["pair_id"], dev).long(),
            "pair_kind": list(raw_batch["pair_kind"]),
            "pair_arm": _to_device(raw_batch["pair_arm"], dev).long(),
        }

        if encoder_type == "m0_point":
            out["scene_pts_hist"] = _sample_scene_points_m0(
                pts_scene_l, nrm_scene_l, val_scene, num_scene_pts, gen
            )
        elif encoder_type == "m1_sparse_voxel":
            out.update(
                _build_m1_voxel_and_coarse(
                    pts_scene_l,
                    nrm_scene_l,
                    val_scene,
                    depth_t_deg,
                    cam_k,
                    c2w_obs_hist[:, -1],
                    origin_w,
                    rot_w2l,
                    fine_voxel_size=fine_voxel_size,
                    max_fine_voxels=max_fine_voxels,
                    fine_core_half=fine_core_half,
                    coarse_grid_size=coarse_grid_size,
                    coarse_half=coarse_half,
                )
            )
        else:
            raise ValueError(f"Unsupported encoder_type={encoder_type!r}")

        # Boundary tensors in scene-anchored local frame (+ world copies for eval baselines).
        ee_cmd_hist_w = _to_device(raw_batch["ee_pts_cmd_hist"], dev).float()
        ee_cmd_fut_w = _to_device(raw_batch["ee_pts_cmd_future"], dev).float()
        ee_cmd_nrm_w = _to_device(raw_batch["ee_normals_cmd_future"], dev).float()
        ee_cmd_rad = _to_device(raw_batch["ee_radii_cmd_future"], dev).float()
        ee_cmd_val_t = _to_device(raw_batch["ee_valid_cmd_future"], dev).bool()
        hor = ee_cmd_fut_w.shape[1]
        ee_cmd_val = (
            ee_cmd_val_t.unsqueeze(-1).expand(bsz, hor, NUM_EE_PTS)
            if ee_cmd_val_t.ndim == 2
            else ee_cmd_val_t
        ) & is_interv[:, None, None]

        ee_obs_fut_w = _to_device(raw_batch["ee_pts_obs_future"], dev).float()
        ee_obs_nrm_w = _to_device(raw_batch["ee_normals_obs_future"], dev).float()
        ee_obs_rad = _to_device(raw_batch["ee_radii_obs_future"], dev).float()
        ee_obs_val_t = _to_device(raw_batch["ee_valid_obs_future"], dev).bool()
        ee_obs_val = (
            ee_obs_val_t.unsqueeze(-1).expand(bsz, hor, NUM_EE_PTS)
            if ee_obs_val_t.ndim == 2
            else ee_obs_val_t
        ) & (~is_passive)[:, None, None]

        if training:
            # Consistent boundary point dropout (0..10 out of 32) across hist/cmd/obs.
            n_drop_ee = torch.randint(0, 11, (bsz, 1), device=dev, generator=gen)
            pt_rank = torch.argsort(
                torch.rand((bsz, NUM_EE_PTS), device=dev, generator=gen), dim=1
            )
            ee_keep = pt_rank >= n_drop_ee  # [B, 32]
            ee_val_hist = ee_val_hist & ee_keep[:, None, :]
            ee_cmd_val = ee_cmd_val & ee_keep[:, None, :]
            ee_obs_val = ee_obs_val & ee_keep[:, None, :]

            # Continuous radii multiplicative jitter U(0.65, 1.55) + 20% prob constant 0.010.
            r_scale = 0.65 + 0.90 * torch.rand((bsz, 1, 1), device=dev, generator=gen)
            use_const_r = torch.rand((bsz, 1, 1), device=dev, generator=gen) < 0.20
            ee_rad_hist = torch.where(
                use_const_r,
                torch.full_like(ee_rad_hist, 0.010),
                (ee_rad_hist * r_scale).clamp(0.004, 0.025),
            )
            ee_cmd_rad = torch.where(
                use_const_r,
                torch.full_like(ee_cmd_rad, 0.010),
                (ee_cmd_rad * r_scale).clamp(0.004, 0.025),
            )
            ee_obs_rad = torch.where(
                use_const_r,
                torch.full_like(ee_obs_rad, 0.010),
                (ee_obs_rad * r_scale).clamp(0.004, 0.025),
            )

        ee_pts_hist_l = (
            _apply_rot(ee_pts_hist_w - origin_w[:, None, None, :], rot_w2l)
            * ee_val_hist[..., None].float()
        )
        if training:
            # 50% prob 3 mm Gaussian jitter on observed boundary history inputs.
            do_ee_jit = (torch.rand((bsz,), device=dev, generator=gen) < 0.50)[
                :, None, None, None
            ]
            ee_noise = (
                torch.randn(ee_pts_hist_l.shape, device=dev, generator=gen) * 0.003
            )
            ee_pts_hist_l = (
                ee_pts_hist_l + torch.where(do_ee_jit, ee_noise, 0.0)
            ) * ee_val_hist[..., None].float()

        ee_nrm_hist_l = (
            _apply_rot(ee_nrm_hist_w, rot_w2l) * ee_val_hist[..., None].float()
        )
        ee_cmd_hist_l = (
            _apply_rot(ee_cmd_hist_w - origin_w[:, None, None, :], rot_w2l)
            * (ee_val_hist & is_interv[:, None, None])[..., None].float()
        )
        ee_cmd_fut_l = (
            _apply_rot(ee_cmd_fut_w - origin_w[:, None, None, :], rot_w2l)
            * ee_cmd_val[..., None].float()
        )
        ee_cmd_nrm_l = _apply_rot(ee_cmd_nrm_w, rot_w2l) * ee_cmd_val[..., None].float()
        ee_obs_fut_l = (
            _apply_rot(ee_obs_fut_w - origin_w[:, None, None, :], rot_w2l)
            * ee_obs_val[..., None].float()
        )
        ee_obs_nrm_l = _apply_rot(ee_obs_nrm_w, rot_w2l) * ee_obs_val[..., None].float()

        out.update(
            {
                "ee_pts_hist": ee_pts_hist_l,
                "ee_normals_hist": ee_nrm_hist_l,
                "ee_radii_hist": ee_rad_hist * ee_val_hist.float(),
                "ee_valid_hist": ee_val_hist,
                "ee_pts_cmd_hist": ee_cmd_hist_l,
                "ee_pts_obs": ee_pts_hist_l[:, -1],
                "ee_normals_obs": ee_nrm_hist_l[:, -1],
                "ee_radii_obs": (ee_rad_hist * ee_val_hist.float())[:, -1],
                "ee_valid_obs": ee_val_hist[:, -1],
                "ee_pts_cmd_future": ee_cmd_fut_l,
                "ee_normals_cmd_future": ee_cmd_nrm_l,
                "ee_radii_cmd_future": ee_cmd_rad * ee_cmd_val.float(),
                "ee_valid_cmd_future": ee_cmd_val,
                "ee_pts_obs_world": ee_pts_hist_w[:, -1]
                * ee_val_hist[:, -1, :, None].float(),
                "ee_pts_cmd_future_world": ee_cmd_fut_w * ee_cmd_val[..., None].float(),
                "ee_pts_obs_future_world": ee_obs_fut_w * ee_obs_val[..., None].float(),
                "ee_valid_obs_future_world": ee_obs_val,
            }
        )
        # Strictly isolate ee_pts_obs_future: ONLY for training loss or explicit oracle eval!
        if training or oracle_mode == "gt_future_boundary":
            out["ee_pts_obs_future"] = ee_obs_fut_l
            out["ee_normals_obs_future"] = ee_obs_nrm_l
            out["ee_radii_obs_future"] = ee_obs_rad * ee_obs_val.float()
            out["ee_valid_obs_future"] = ee_obs_val

        # Query sampling + exact SE(3) Lagrangian material-point propagation.
        depth_fut = (
            _to_device(raw_batch["depth_fut"], dev)
            if "depth_fut" in raw_batch
            else None
        )
        c2w_fut = (
            _to_device(raw_batch["cam2world_fut"], dev).float()
            if "cam2world_fut" in raw_batch
            else None
        )
        if use_clean_queries:
            q_src_xyz = xyz_t_clean
            q_src_val = val_t_clean
            # Clean query-selection origin ensures clean vs d435 eval compares IDENTICAL query sets.
            query_select_origin_w = _compute_scene_origin_gpu(
                xyz_t_clean,
                val_t_clean,
                origin_mode=origin_mode,
                workspace_anchor=workspace_anchor,
                ee_pts_t=ee_pts_hist_w[:, -1],
                ee_valid_t=ee_val_hist[:, -1],
            )
        else:
            # Degraded-observation query sampling during training eliminates clean-query/noisy-scene gap.
            q_src_xyz = xyz_deg_w[:, -1]
            q_src_val = val_t_deg
            query_select_origin_w = origin_w

        # Dedicated query RNG guarantees 100% identical query_pts_world across M0 vs M1
        # and across clean vs d435_holes (independent of scene point sampling).
        q_gen = torch.Generator(device=dev)
        if rng_seed is not None:
            q_gen.manual_seed((int(rng_seed) + 7919) & 0x7FFFFFFF)
        else:
            q_gen.seed()
        out.update(
            _sample_queries_and_propagate_gt(
                q_src_xyz,
                nrm_t_obs,
                q_src_val,
                seg_hist[:, -1],
                origin_w,
                rot_w2l,
                _to_device(raw_batch["body_poses_t"], dev).float(),
                _to_device(raw_batch["body_poses_prev"], dev).float(),
                _to_device(raw_batch["body_poses_fut"], dev).float(),
                _to_device(raw_batch["body_valid"], dev).bool(),
                _to_device(raw_batch["has_prev"], dev).bool(),
                is_real_obs,
                num_queries=num_queries,
                gen=q_gen,
                query_origin_w=query_select_origin_w,
                table_z_w=origin_w_raw[:, 2],
                val_t_deg=val_t_deg,
                depth_fut=depth_fut,
                cam_k=cam_k,
                cam2world_fut=c2w_fut,
            )
        )

    return out
