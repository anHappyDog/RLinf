# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clean variable-horizon Stage 1 datasets, paired-CF loader, and GPU batch builder."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .ops import (
    apply_depth_degradation,
    build_coarse_grid,
    compute_depth_normals,
    morton3d_voxelize,
    unproject_depth_batch,
)
from .schema import (
    DEPTH_SCALE_M,
    DT_S,
    SEG_AGENT,
    SEG_IGNORE,
    SEG_OBJ_START,
    exp_so3,
    quat_wxyz_to_rotmat_torch,
)

_MAX_VIEWS = 3
_SUP_KEYS: tuple[str, ...] = (
    "query_pts_future",
    "query_pts_future_world",
    "query_valid_future",
    "query_prev_delta_world",
    "query_obj_id",
    "query_link_id",
    "query_sup_mask",
    "is_real_obs",
    "hidden_locked",
)


def _resolve_ep_paths(data_dir: Path, split: str) -> list[Path]:
    man = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_list = man["splits"][split]
    out: list[Path] = []
    for item in raw_list:
        p = item["path"] if isinstance(item, dict) else item
        out.append(Path(p) if Path(p).is_absolute() else (data_dir / p))
    return out


class _EpCache:
    """Bounded per-worker LRU episode cache."""

    def __init__(self, cap: int = 64) -> None:
        self.cap = max(1, cap)
        self._d: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> dict[str, np.ndarray]:
        if path in self._d:
            self._d.move_to_end(path)
            return self._d[path]
        with np.load(path, allow_pickle=False) as z:
            arr = {
                k: np.array(z[k])
                for k in (
                    "depth_0p1mm",
                    "seg_id",
                    "cam_K",
                    "cam2world",
                    "body_poses",
                    "ee_pts_obs",
                    "ee_normals_obs",
                    "ee_radii_obs",
                    "ee_valid_obs",
                    "ee_pts_cmd",
                    "ee_normals_cmd",
                    "ee_radii_cmd",
                    "ee_valid_cmd",
                    "cond_mode",
                    "dt_s",
                    "contact_ee",
                    "hidden_locked",
                    "is_real_obs",
                    "subtype",
                    "mode_name",
                    "pair_id",
                    "pair_kind",
                    "pair_arm",
                )
                if k in z.files
            }
        self._d[path] = arr
        if len(self._d) > self.cap:
            self._d.popitem(last=False)
        return arr


def _pad_views(arr: np.ndarray, axis: int, fill: Any = 0) -> np.ndarray:
    cur = arr.shape[axis]
    if cur >= _MAX_VIEWS:
        return np.take(arr, range(_MAX_VIEWS), axis=axis)
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (0, _MAX_VIEWS - cur)
    return np.pad(arr, pad_w, mode="constant", constant_values=fill)


def _extract_window(
    ep: dict[str, np.ndarray],
    t_idx: int,
    hist_len: int,
    horizon: int,
    stride: int,
    is_real_override: bool | None = None,
) -> dict[str, Any]:
    t_len = int(ep["depth_0p1mm"].shape[0])
    h_ids = np.clip(t_idx - np.arange(hist_len - 1, -1, -1) * stride, 0, t_len - 1)
    f_ids = np.clip(t_idx + np.arange(1, horizon + 1) * stride, 0, t_len - 1)
    prev_id = max(0, t_idx - stride)

    depth_h = _pad_views(ep["depth_0p1mm"][h_ids], axis=1, fill=0)
    seg_h = _pad_views(ep["seg_id"][h_ids], axis=1, fill=0)
    cam_k = _pad_views(ep["cam_K"], axis=0, fill=0.0).astype(np.float32)
    c2w_h = _pad_views(ep["cam2world"][h_ids], axis=1, fill=0.0).astype(np.float32)
    n_v = int(ep["cam_K"].shape[0])
    if n_v < _MAX_VIEWS:
        cam_k[n_v:, 0, 0] = cam_k[n_v:, 1, 1] = cam_k[n_v:, 2, 2] = 1.0
        c2w_h[:, n_v:, :, :] = np.eye(4, dtype=np.float32)

    bp_all = ep["body_poses"].astype(np.float32)
    bp_t = bp_all[t_idx]
    bp_prev = bp_all[prev_id]
    bp_fut = bp_all[f_ids]
    dt_val = float(ep["dt_s"]) * stride if "dt_s" in ep else DT_S * stride
    real_flag = (
        bool(is_real_override)
        if is_real_override is not None
        else bool(ep.get("is_real_obs", False))
    )
    sub = (
        str(ep["mode_name"].item())
        if "mode_name" in ep
        else (str(ep["subtype"].item()) if "subtype" in ep else "unknown")
    )

    def _bcast_val(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(bool)
        if a.ndim == 1:
            return np.broadcast_to(a[:, None], (a.shape[0], 32)).copy()
        return a

    return {
        "depth_0p1mm": depth_h,
        "seg_id": seg_h,
        "cam_K": cam_k,
        "cam2world": c2w_h,
        "body_poses_t": bp_t,
        "body_poses_prev": bp_prev,
        "body_poses_fut": bp_fut,
        "ee_pts_hist": ep["ee_pts_obs"][h_ids].astype(np.float32),
        "ee_normals_hist": ep["ee_normals_obs"][h_ids].astype(np.float32),
        "ee_radii_hist": ep["ee_radii_obs"][h_ids].astype(np.float32),
        "ee_valid_hist": _bcast_val(ep["ee_valid_obs"][h_ids]),
        "ee_pts_cmd_hist": ep["ee_pts_cmd"][h_ids].astype(np.float32),
        "ee_pts_obs_future": ep["ee_pts_obs"][f_ids].astype(np.float32),
        "ee_normals_obs_future": ep["ee_normals_obs"][f_ids].astype(np.float32),
        "ee_radii_obs_future": ep["ee_radii_obs"][f_ids].astype(np.float32),
        "ee_valid_obs_future": _bcast_val(ep["ee_valid_obs"][f_ids]),
        "ee_pts_cmd_future": ep["ee_pts_cmd"][f_ids].astype(np.float32),
        "ee_normals_cmd_future": ep["ee_normals_cmd"][f_ids].astype(np.float32),
        "ee_radii_cmd_future": ep["ee_radii_cmd"][f_ids].astype(np.float32),
        "ee_valid_cmd_future": _bcast_val(ep["ee_valid_cmd"][f_ids]),
        "cond_mode": np.int64(ep["cond_mode"]),
        "dt_s": np.float32(dt_val),
        "is_real_obs": np.bool_(real_flag),
        "hidden_locked": np.bool_(ep.get("hidden_locked", False)),
        "submode": sub,
    }


class Stage1Dataset(Dataset[dict[str, Any]]):
    """Variable-horizon Stage 1 dataset with per-episode window indexing."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        *,
        hist_len: int = 4,
        horizon: int = 8,
        stride_choices: tuple[int, ...] = (1,),
        training: bool = False,
        max_episodes: int | None = None,
        cache_episodes: int = 64,
        is_real_override: bool | None = None,
    ) -> None:
        self.ep_paths = _resolve_ep_paths(Path(data_dir), split)
        if max_episodes:
            self.ep_paths = self.ep_paths[:max_episodes]
        self.hist_len, self.horizon = hist_len, horizon
        self.stride_choices = stride_choices
        self.training = training
        self.is_real_override = is_real_override
        self._cache = _EpCache(cache_episodes)
        # Probe episode length once from first episode (uniform within each dataset).
        ep0 = self._cache.get(self.ep_paths[0])
        t_len = int(ep0["depth_0p1mm"].shape[0])
        base_s = min(stride_choices)
        self.t_min = (hist_len - 1) * base_s
        self.t_max = max(self.t_min, t_len - 1 - horizon * base_s)
        self.win_per_ep = max(1, self.t_max - self.t_min + 1)

    def __len__(self) -> int:
        return len(self.ep_paths) * self.win_per_ep

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, loc = divmod(idx, self.win_per_ep)
        ep = self._cache.get(self.ep_paths[ep_i])
        t_len = int(ep["depth_0p1mm"].shape[0])
        stride = self.stride_choices[0]
        if self.training and len(self.stride_choices) > 1:
            rng = np.random.default_rng((idx * 1_000_003 + ep_i * 97) & 0x7FFFFFFF)
            cand = [
                s
                for s in self.stride_choices
                if (self.hist_len - 1 + self.horizon) * s < t_len
            ]
            if cand:
                stride = int(cand[int(rng.integers(0, len(cand)))])
        t_lo = (self.hist_len - 1) * stride
        t_hi = max(t_lo, t_len - 1 - self.horizon * stride)
        t_idx = t_lo + (loc % max(1, t_hi - t_lo + 1))
        out = _extract_window(
            ep, t_idx, self.hist_len, self.horizon, stride, self.is_real_override
        )
        out["episode_idx"] = np.int64(ep_i)
        return out


class PairedCFDataset(Dataset[dict[str, Any]]):
    """Paired counterfactual dataset sharing exact t=0 scene and rigid-body particle identity."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        *,
        hist_len: int = 4,
        horizon: int = 8,
        stride_choices: tuple[int, ...] = (1,),
        training: bool = True,
        max_pairs: int | None = None,
        cache_episodes: int = 128,
    ) -> None:
        paths = _resolve_ep_paths(Path(data_dir), split)
        by_key: dict[tuple[str, int], list[Path]] = {}
        for p in paths:
            # pair_0000_arm0.npz / pair_0000_arm1.npz
            stem = p.stem
            if "_arm" in stem:
                base, arm_s = stem.rsplit("_arm", 1)
                by_key.setdefault((str(p.parent), int(base.split("_")[-1])), []).append(
                    p
                )
        self.pairs: list[tuple[Path, Path]] = []
        for _, ps in sorted(by_key.items()):
            ps_s = sorted(ps)
            if len(ps_s) == 2:
                self.pairs.append((ps_s[0], ps_s[1]))
        if max_pairs:
            self.pairs = self.pairs[:max_pairs]
        self.hist_len, self.horizon = hist_len, horizon
        self.stride_choices = stride_choices
        self.training = training
        self._cache = _EpCache(cache_episodes)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pa, pb = self.pairs[idx]
        ea, eb = self._cache.get(pa), self._cache.get(pb)
        t_len = min(int(ea["depth_0p1mm"].shape[0]), int(eb["depth_0p1mm"].shape[0]))
        rng = (
            np.random.default_rng()
            if self.training
            else np.random.default_rng(idx + 17)
        )
        stride = (
            int(self.stride_choices[int(rng.integers(0, len(self.stride_choices)))])
            if len(self.stride_choices) > 1
            else self.stride_choices[0]
        )
        if (self.hist_len - 1 + self.horizon) * stride >= t_len:
            stride = 1
        t_lo = (self.hist_len - 1) * stride
        t_hi = max(t_lo, t_len - 1 - self.horizon * stride)

        # Find valid counterfactual windows where pre-t history matches (<1mm).
        pa_ee, pb_ee = ea["ee_pts_obs"], eb["ee_pts_obs"]
        ba_p, bb_p = ea["body_poses"][:, :, :3], eb["body_poses"][:, :, :3]
        active_ts, quiet_ts = [], []
        for t in range(t_lo, t_hi + 1):
            h_ids = np.clip(
                t - np.arange(self.hist_len - 1, -1, -1) * stride, 0, t_len - 1
            )
            f_ids = np.clip(t + np.arange(1, self.horizon + 1) * stride, 0, t_len - 1)
            if np.linalg.norm(pb_ee[h_ids] - pa_ee[h_ids], axis=-1).max() > 0.002:
                continue
            d_obj = float(np.linalg.norm(bb_p[f_ids] - ba_p[f_ids], axis=-1).max())
            d_ee = float(np.linalg.norm(pb_ee[f_ids] - pa_ee[f_ids], axis=-1).max())
            if d_obj > 0.004 or d_ee > 0.004:
                active_ts.append(t)
            else:
                quiet_ts.append(t)

        if active_ts and (not quiet_ts or float(rng.random()) < 0.85):
            t_idx = int(active_ts[int(rng.integers(0, len(active_ts)))])
        elif quiet_ts:
            t_idx = int(quiet_ts[int(rng.integers(0, len(quiet_ts)))])
        else:
            t_idx = t_lo

        wa = _extract_window(ea, t_idx, self.hist_len, self.horizon, stride, False)
        f_ids = np.clip(t_idx + np.arange(1, self.horizon + 1) * stride, 0, t_len - 1)
        wa["body_poses_fut_b"] = eb["body_poses"][f_ids].astype(np.float32)
        wa["ee_pts_obs_future_b"] = eb["ee_pts_obs"][f_ids].astype(np.float32)
        wa["ee_normals_obs_future_b"] = eb["ee_normals_obs"][f_ids].astype(np.float32)
        wa["ee_radii_obs_future_b"] = eb["ee_radii_obs"][f_ids].astype(np.float32)

        def _bv(a: np.ndarray) -> np.ndarray:
            b = a.astype(bool)
            return (
                np.broadcast_to(b[:, None], (b.shape[0], 32)).copy()
                if b.ndim == 1
                else b
            )

        wa["ee_valid_obs_future_b"] = _bv(eb["ee_valid_obs"][f_ids])
        wa["ee_pts_cmd_future_b"] = eb["ee_pts_cmd"][f_ids].astype(np.float32)
        wa["ee_normals_cmd_future_b"] = eb["ee_normals_cmd"][f_ids].astype(np.float32)
        wa["ee_radii_cmd_future_b"] = eb["ee_radii_cmd"][f_ids].astype(np.float32)
        wa["ee_valid_cmd_future_b"] = _bv(eb["ee_valid_cmd"][f_ids])
        wa["pair_kind"] = (
            str(ea["pair_kind"].item()) if "pair_kind" in ea else "unknown"
        )
        wa["pair_id"] = np.int64(ea["pair_id"]) if "pair_id" in ea else np.int64(idx)
        return wa


def collate_stage1(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable body-count arrays and stack tensors cleanly."""
    m_max = max(int(it["body_poses_t"].shape[0]) for it in items)
    out: dict[str, Any] = {}
    for k in items[0]:
        if isinstance(items[0][k], str):
            out[k] = [it[k] for it in items]
        elif k in ("body_poses_t", "body_poses_prev"):
            buf = np.zeros((len(items), m_max, 7), dtype=np.float32)
            buf[:, :, 3] = 1.0
            val = np.zeros((len(items), m_max), dtype=bool)
            for i, it in enumerate(items):
                m = it[k].shape[0]
                buf[i, :m], val[i, :m] = it[k], True
            out[k] = torch.from_numpy(buf)
            if k == "body_poses_t":
                out["body_valid"] = torch.from_numpy(val)
        elif k in ("body_poses_fut", "body_poses_fut_b"):
            hor = items[0][k].shape[0]
            buf = np.zeros((len(items), hor, m_max, 7), dtype=np.float32)
            buf[:, :, :, 3] = 1.0
            for i, it in enumerate(items):
                m = it[k].shape[1]
                buf[i, :, :m] = it[k]
            out[k] = torch.from_numpy(buf)
        else:
            out[k] = torch.from_numpy(
                np.stack([np.asarray(it[k]) for it in items], axis=0)
            )
    return out


class MultiSourceSampler(Sampler[int]):
    """Distributed sampler mixing Sim and Real windows at exact per-batch ratio."""

    def __init__(
        self,
        sim_len: int,
        real_len: int,
        *,
        batch_size: int,
        real_ratio: float = 0.0,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.sim_len, self.real_len = sim_len, real_len
        self.batch_size = batch_size
        self.n_real = (
            min(batch_size - 1, max(0, round(batch_size * real_ratio)))
            if real_len > 0
            else 0
        )
        self.n_sim = batch_size - self.n_real
        self.rank, self.world_size, self.seed, self.epoch = rank, world_size, seed, 0
        self.n_batches = max(1, sim_len // (self.n_sim * world_size))

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.n_batches * self.batch_size

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        sim_perm = rng.permutation(self.sim_len)
        real_perm = (
            rng.permutation(self.real_len)
            if self.n_real > 0
            else np.empty(0, dtype=np.int64)
        )
        s_ptr = (self.rank * self.n_batches * self.n_sim) % self.sim_len
        r_ptr = (self.rank * self.n_batches * self.n_real) % max(self.real_len, 1)
        for _ in range(self.n_batches):
            for _ in range(self.n_sim):
                yield int(sim_perm[s_ptr % self.sim_len])
                s_ptr += 1
            for _ in range(self.n_real):
                yield self.sim_len + int(real_perm[r_ptr % self.real_len])
                r_ptr += 1


def _rot_z_pts(pts: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    while c.ndim < pts.ndim - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    x, y, z = pts.unbind(dim=-1)
    return torch.stack((c * x - s * y, s * x + c * y, z), dim=-1)


def _propagate_rigid(
    q_w: torch.Tensor,
    q_obj: torch.Tensor,
    bp_t: torch.Tensor,
    bp_target: torch.Tensor,
    b_val: torch.Tensor,
) -> torch.Tensor:
    """Propagate 3D material points ``q_w [B, Q, 3]`` via exact body SE(3) poses."""
    m_max = bp_t.shape[1]
    b_idx = (q_obj - 1).clamp(0, max(m_max - 1, 0))
    is_dyn = (q_obj >= 1) & (q_obj <= m_max) & b_val.gather(1, b_idx)
    pt = bp_t.gather(1, b_idx.unsqueeze(-1).expand(-1, -1, 7))
    rt = quat_wxyz_to_rotmat_torch(pt[..., 3:7])
    q_loc = torch.einsum("bqij,bqi->bqj", rt, q_w - pt[..., :3])

    if bp_target.ndim == 3:
        p1 = bp_target.gather(1, b_idx.unsqueeze(-1).expand(-1, -1, 7))
        r1 = quat_wxyz_to_rotmat_torch(p1[..., 3:7])
        q1 = torch.einsum("bqij,bqj->bqi", r1, q_loc) + p1[..., :3]
        return torch.where(is_dyn[..., None], q1, q_w)

    hor = bp_target.shape[1]
    p_h = bp_target.gather(2, b_idx[:, None, :, None].expand(-1, hor, -1, 7))
    r_h = quat_wxyz_to_rotmat_torch(p_h[..., 3:7])
    q_h = torch.einsum("bhqij,bqj->bqhi", r_h, q_loc) + p_h[..., :3].transpose(1, 2)
    return torch.where(
        is_dyn[:, :, None, None], q_h, q_w[:, :, None, :].expand(-1, -1, hor, -1)
    )


def prepare_gpu_batch(
    raw: dict[str, Any],
    device: torch.device,
    *,
    degradation_mode: str = "clean",
    training: bool = False,
    num_queries: int = 128,
    fine_voxel_size: float = 0.005,
    max_fine_voxels: int = 2048,
    fine_core_half: float = 0.20,
    coarse_grid_size: int = 48,
    coarse_half: float = 0.60,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """GPU batch builder: D435 deg, agent-anchored SE(2)+Z frame, Morton voxels, exact rigid queries."""
    gen = torch.Generator(device=device).manual_seed(int(rng_seed) & 0x7FFFFFFF)
    depth_m = (
        raw["depth_0p1mm"].to(device=device, dtype=torch.float32, non_blocking=True)
        * DEPTH_SCALE_M
    )
    seg_id = raw["seg_id"].to(device=device, dtype=torch.long, non_blocking=True)
    cam_k = raw["cam_K"].to(device=device, dtype=torch.float32, non_blocking=True)
    c2w = raw["cam2world"].to(device=device, dtype=torch.float32, non_blocking=True)
    bsz, l_len, n_v, h, w = depth_m.shape

    # Strict binary agent mask ONLY (zero seg_id >= 2 leaked into model inputs).
    agent_mask = seg_id == SEG_AGENT
    depth_deg = apply_depth_degradation(depth_m, degradation_mode, generator=gen)
    pts_w, valid_d = unproject_depth_batch(depth_deg, cam_k, c2w)
    nrm_w = compute_depth_normals(pts_w, valid_d)
    scene_valid = valid_d & (~agent_mask)

    ee_hist_w = raw["ee_pts_hist"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_val_hist = raw["ee_valid_hist"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )
    # Agent-anchored local SE(2)+Z origin (fallback to scene centroid when passive).
    cur_ee = ee_hist_w[:, -1]
    cur_ev = ee_val_hist[:, -1]
    has_ee = cur_ev.any(dim=1)
    ee_ctr = (cur_ee * cur_ev.float()[..., None]).sum(dim=1) / cur_ev.float().sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    last_pts = pts_w[:, -1].reshape(bsz, -1, 3)
    last_val = scene_valid[:, -1].reshape(bsz, -1)
    sc_ctr = (last_pts * last_val.float()[..., None]).sum(dim=1) / last_val.float().sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    origin_w = torch.where(has_ee[:, None], ee_ctr, sc_ctr)
    origin_w = torch.stack(
        (origin_w[:, 0], origin_w[:, 1], torch.zeros_like(origin_w[:, 2])), dim=-1
    )

    yaw = (
        torch.rand((bsz,), device=device, generator=gen) * (2.0 * math.pi)
        if training
        else torch.zeros((bsz,), device=device)
    )
    # Randomize gravity tilt +/-5 deg & extrinsic jitter +/-6 mm on scene points only during training.
    pts_loc = _rot_z_pts(pts_w - origin_w[:, None, None, None, None, :], -yaw)
    nrm_loc = _rot_z_pts(nrm_w, -yaw)
    if training:
        tilt = torch.randn((bsz, 3), device=device, generator=gen) * math.radians(2.5)
        tilt[:, 2] = 0.0
        r_tilt = exp_so3(tilt)
        j_t = torch.randn((bsz, 1, 1, 1, 1, 3), device=device, generator=gen) * 0.003
        pts_loc = torch.einsum("bij,blvhwj->blvhwi", r_tilt, pts_loc) + j_t
        nrm_loc = torch.einsum("bij,blvhwj->blvhwi", r_tilt, nrm_loc)
    else:
        r_tilt = None

    # Flatten L*V*H*W points for Morton sparse voxels & 48^3 coarse grid (stride-2 subsampling for speed).
    pts_sub = pts_loc[:, :, :, ::2, ::2].reshape(bsz, -1, 3)
    nrm_sub = nrm_loc[:, :, :, ::2, ::2].reshape(bsz, -1, 3)
    val_sub = scene_valid[:, :, :, ::2, ::2].reshape(bsz, -1)
    n_per_f = pts_sub.shape[1] // l_len
    f_idx = (
        torch.arange(l_len, device=device)
        .repeat_interleave(n_per_f)
        .unsqueeze(0)
        .expand(bsz, -1)
    )
    z_ctr = torch.where(has_ee, ee_ctr[:, 2], sc_ctr[:, 2]).clamp(0.08, 0.45)
    vox_pos, vox_feat, vox_val = morton3d_voxelize(
        pts_sub,
        nrm_sub,
        val_sub,
        f_idx,
        z_center=z_ctr,
        hist_len=l_len,
        voxel_size=fine_voxel_size,
        max_voxels=max_fine_voxels,
        core_half=fine_core_half,
    )
    coarse_grid = build_coarse_grid(
        pts_sub,
        val_sub,
        f_idx,
        hist_len=l_len,
        grid_size=coarse_grid_size,
        half=coarse_half,
    )

    # Sample Q surface queries with explicit 75% object + 25% static-bg quota (zero fg-only leak).
    p_cur_w = pts_w[:, -1].reshape(bsz, -1, 3)
    n_cur_w = nrm_w[:, -1].reshape(bsz, -1, 3)
    s_cur = seg_id[:, -1].reshape(bsz, -1)
    v_cur = scene_valid[:, -1].reshape(bsz, -1)
    is_obj = v_cur & (s_cur >= SEG_OBJ_START) & (s_cur != SEG_IGNORE)
    is_bg = v_cur & (s_cur == 0)
    n_bg_q = max(1, num_queries // 4)
    n_obj_q = num_queries - n_bg_q
    u_rand = torch.rand((bsz, p_cur_w.shape[1]), device=device, generator=gen)
    obj_score = torch.where(
        is_obj, u_rand + 2.0, torch.where(is_bg, u_rand + 1.0, u_rand - 10.0)
    )
    bg_score = torch.where(
        is_bg, u_rand + 2.0, torch.where(is_obj, u_rand + 1.0, u_rand - 10.0)
    )
    q_idx = torch.cat(
        (obj_score.topk(n_obj_q, dim=1).indices, bg_score.topk(n_bg_q, dim=1).indices),
        dim=1,
    )
    q_idx3 = q_idx.unsqueeze(-1).expand(-1, -1, 3)
    q_pts_w = p_cur_w.gather(1, q_idx3)
    q_nrm_w = n_cur_w.gather(1, q_idx3)
    q_seg = s_cur.gather(1, q_idx)
    q_val = v_cur.gather(1, q_idx) & (q_seg != SEG_IGNORE)
    q_obj = torch.where(
        (q_seg >= SEG_OBJ_START) & (q_seg != SEG_IGNORE),
        q_seg - 1,
        torch.zeros_like(q_seg),
    )

    bp_t = raw["body_poses_t"].to(device=device, dtype=torch.float32, non_blocking=True)
    bp_prev = raw["body_poses_prev"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    bp_fut = raw["body_poses_fut"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    b_val = raw["body_valid"].to(device=device, dtype=torch.bool, non_blocking=True)

    q_fut_w = _propagate_rigid(q_pts_w, q_obj, bp_t, bp_fut, b_val)
    q_prev_w = _propagate_rigid(q_pts_w, q_obj, bp_t, bp_prev, b_val)
    q_prev_delta_w = q_pts_w - q_prev_w

    def _to_loc_p(t: torch.Tensor) -> torch.Tensor:
        out = _rot_z_pts(t - origin_w.view(bsz, *([1] * (t.ndim - 2)), 3), -yaw)
        if r_tilt is not None:
            out = torch.einsum("bij,b...j->b...i", r_tilt, out)
        return out

    def _to_loc_n(t: torch.Tensor) -> torch.Tensor:
        out = _rot_z_pts(t, -yaw)
        if r_tilt is not None:
            out = torch.einsum("bij,b...j->b...i", r_tilt, out)
        return out

    ee_nrm_h = raw["ee_normals_hist"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_rad_h = raw["ee_radii_hist"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_cmd_h = raw["ee_pts_cmd_hist"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )

    ee_obs_f = raw["ee_pts_obs_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_nrm_f = raw["ee_normals_obs_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_rad_f = raw["ee_radii_obs_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_val_f = raw["ee_valid_obs_future"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )

    ee_cmd_f = raw["ee_pts_cmd_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_cn_f = raw["ee_normals_cmd_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_cr_f = raw["ee_radii_cmd_future"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee_cv_f = raw["ee_valid_cmd_future"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )

    hor = bp_fut.shape[1]
    batch: dict[str, Any] = {
        "voxel_pos": vox_pos,
        "voxel_feat": vox_feat,
        "voxel_valid": vox_val,
        "coarse_grid": coarse_grid,
        "query_pts": _to_loc_p(q_pts_w),
        "query_normals": _to_loc_n(q_nrm_w),
        "query_valid": q_val,
        "query_sup_mask": q_val,
        "query_pts_future": _to_loc_p(q_fut_w),
        "query_valid_future": q_val[:, :, None].expand(-1, -1, hor),
        "query_obj_id": q_obj,
        "query_link_id": q_obj,
        "query_pts_world": q_pts_w,
        "query_pts_future_world": q_fut_w,
        "query_prev_delta_world": q_prev_delta_w,
        "ee_pts_hist": _to_loc_p(ee_hist_w),
        "ee_pts_cmd_hist": _to_loc_p(ee_cmd_h),
        "ee_pts_obs": _to_loc_p(ee_hist_w[:, -1]),
        "ee_normals_obs": _to_loc_n(ee_nrm_h[:, -1]),
        "ee_radii_obs": ee_rad_h[:, -1],
        "ee_valid_obs": ee_val_hist[:, -1],
        "ee_pts_obs_future": _to_loc_p(ee_obs_f),
        "ee_normals_obs_future": _to_loc_n(ee_nrm_f),
        "ee_radii_obs_future": ee_rad_f,
        "ee_valid_obs_future": ee_val_f,
        "ee_pts_cmd_future": _to_loc_p(ee_cmd_f),
        "ee_normals_cmd_future": _to_loc_n(ee_cn_f),
        "ee_radii_cmd_future": ee_cr_f,
        "ee_valid_cmd_future": ee_cv_f,
        "dt_s": raw["dt_s"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond_mode": raw["cond_mode"].to(
            device=device, dtype=torch.long, non_blocking=True
        ),
        "is_real_obs": raw["is_real_obs"].to(
            device=device, dtype=torch.bool, non_blocking=True
        ),
        "hidden_locked": raw["hidden_locked"].to(
            device=device, dtype=torch.bool, non_blocking=True
        ),
        "frame_yaw": yaw,
        "frame_origin": origin_w,
        "submode": raw["submode"],
    }
    if "body_poses_fut_b" in raw:
        bp_fb = raw["body_poses_fut_b"].to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        q_fb_w = _propagate_rigid(q_pts_w, q_obj, bp_t, bp_fb, b_val)
        batch["branch_b"] = {
            "query_pts": batch["query_pts"],
            "query_valid": q_val,
            "query_sup_mask": q_val,
            "query_obj_id": q_obj,
            "query_link_id": q_obj,
            "query_pts_future": _to_loc_p(q_fb_w),
            "query_pts_future_world": q_fb_w,
            "query_valid_future": batch["query_valid_future"],
            "ee_pts_obs_future": _to_loc_p(
                raw["ee_pts_obs_future_b"].to(device=device, dtype=torch.float32)
            ),
            "ee_normals_obs_future": _to_loc_n(
                raw["ee_normals_obs_future_b"].to(device=device, dtype=torch.float32)
            ),
            "ee_radii_obs_future": raw["ee_radii_obs_future_b"].to(
                device=device, dtype=torch.float32
            ),
            "ee_valid_obs_future": raw["ee_valid_obs_future_b"].to(
                device=device, dtype=torch.bool
            ),
            "ee_pts_cmd_future": _to_loc_p(
                raw["ee_pts_cmd_future_b"].to(device=device, dtype=torch.float32)
            ),
            "ee_normals_cmd_future": _to_loc_n(
                raw["ee_normals_cmd_future_b"].to(device=device, dtype=torch.float32)
            ),
            "ee_radii_cmd_future": raw["ee_radii_cmd_future_b"].to(
                device=device, dtype=torch.float32
            ),
            "ee_valid_cmd_future": raw["ee_valid_cmd_future_b"].to(
                device=device, dtype=torch.bool
            ),
        }
        batch["pair_kind"] = raw["pair_kind"]
        batch["pair_id"] = raw["pair_id"]
    return batch


def strip_supervision_keys(
    batch: dict[str, Any], *, keep_gt_boundary: bool = False
) -> dict[str, Any]:
    """Anti-cheat strip before inference (removes all GT future object/ID/real keys)."""
    drop = set(_SUP_KEYS)
    if not keep_gt_boundary:
        drop.update(
            {
                "ee_pts_obs_future",
                "ee_normals_obs_future",
                "ee_radii_obs_future",
                "ee_valid_obs_future",
            }
        )
    return {k: v for k, v in batch.items() if k not in drop and k != "branch_b"}
