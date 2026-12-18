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

"""Multi-view depth unprojection, EE-local foveation, and surface shift estimation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _finite_diff(
    pts: np.ndarray, valid: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute central finite differences with one-sided fallbacks on valid pixels."""
    fwd = np.zeros_like(pts)
    bwd = np.zeros_like(pts)
    fwd_v = np.zeros_like(valid, dtype=bool)
    bwd_v = np.zeros_like(valid, dtype=bool)

    if axis == 1:
        pair_v = valid[:, 1:] & valid[:, :-1]
        delta = pts[:, 1:] - pts[:, :-1]
        fwd[:, :-1] = delta
        bwd[:, 1:] = delta
        fwd_v[:, :-1] = pair_v
        bwd_v[:, 1:] = pair_v
    else:
        pair_v = valid[1:, :] & valid[:-1, :]
        delta = pts[1:, :] - pts[:-1, :]
        fwd[:-1, :] = delta
        bwd[1:, :] = delta
        fwd_v[:-1, :] = pair_v
        bwd_v[1:, :] = pair_v

    both = fwd_v & bwd_v
    diff = np.where(
        both[..., None],
        0.5 * (fwd + bwd),
        np.where(fwd_v[..., None], fwd, np.where(bwd_v[..., None], bwd, 0.0)),
    )
    return diff, fwd_v | bwd_v


def _unproject_and_normals(
    depth_m: np.ndarray,
    intrinsic: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject OpenCV depth map at pixel centers and compute camera-frame normals."""
    d = np.asarray(depth_m, dtype=np.float64)
    k = np.asarray(intrinsic, dtype=np.float64)
    h, w = d.shape
    valid = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    d_safe = np.where(valid, d, 0.0)

    u = np.arange(w, dtype=np.float64) + 0.5
    v = np.arange(h, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)

    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]
    pts_cam = np.stack(
        [(uu - cx) * d_safe / fx, (vv - cy) * d_safe / fy, d_safe],
        axis=-1,
    )

    du, du_v = _finite_diff(pts_cam, valid, axis=1)
    dv, dv_v = _finite_diff(pts_cam, valid, axis=0)
    n_cam = np.cross(dv, du)
    norm = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    n_ok = valid & du_v & dv_v & (norm[..., 0] > 1e-8)
    n_cam = np.where(n_ok[..., None], n_cam / np.maximum(norm, 1e-8), 0.0)

    # Orient normals toward the camera origin for view-consistent sign.
    away = np.sum(n_cam * pts_cam, axis=-1, keepdims=True) > 0.0
    n_cam = np.where(away, -n_cam, n_cam)
    return pts_cam, n_cam, valid


def _pack_points(
    pts_ee: np.ndarray,
    n_ee: np.ndarray,
    dist: np.ndarray,
    valid: np.ndarray,
    is_local: float,
) -> np.ndarray:
    """Pack [N, 8] features: [p_ee(3), n_ee(3), dist_norm(1), is_local(1)]."""
    n = pts_ee.shape[0]
    out = np.zeros((n, 8), dtype=np.float32)
    if not np.any(valid):
        return out
    v = valid
    out[v, 0:3] = pts_ee[v]
    out[v, 3:6] = n_ee[v]
    out[v, 6] = np.clip(dist[v] / 0.5, 0.0, 1.0)
    out[v, 7] = is_local
    return out


def foveate_multiview_depth(
    depths_m: Sequence[np.ndarray] | np.ndarray,
    cam2base_cv: Sequence[np.ndarray] | np.ndarray,
    intrinsics: Sequence[np.ndarray] | np.ndarray,
    p_ee_base: np.ndarray,
    r_ee_base: np.ndarray,
    *,
    local_radius_m: float = 0.12,
    n_local: int = 128,
    global_grid_hw: tuple[int, int] = (8, 16),
    min_depth_m: float = 0.03,
    max_depth_m: float = 2.5,
    surface_z_min_m: float = 0.005,
    surface_min_dist_m: float = 0.015,
    surface_max_dist_m: float = 0.10,
) -> dict[str, np.ndarray | bool]:
    """Build EE-local foveated point cloud and forward contact-zone surface centroid.

    Args:
        depths_m: Sequence or array of V depth images `[H, W]` in meters.
        cam2base_cv: Sequence or array of V `[4, 4]` OpenCV cam-to-base transforms.
        intrinsics: Sequence or array of V `[3, 3]` camera intrinsic matrices.
        p_ee_base: `[3]` end-effector position in base frame.
        r_ee_base: `[3, 3]` rotation matrix mapping EE frame to base frame.
        local_radius_m: Sphere radius around TCP for high-density local points.
        n_local: Fixed number of local points sampled per view.
        global_grid_hw: `(H_g, W_g)` grid size for coarse global context per view.
        min_depth_m: Minimum valid depth in meters.
        max_depth_m: Maximum valid depth in meters.
        surface_z_min_m: Minimum EE-local z coordinate for forward contact-zone points.
        surface_min_dist_m: Fallback minimum radial distance when forward zone is empty.
        surface_max_dist_m: Maximum radial distance for contact-zone surface centroid.

    Returns:
        Dictionary with `pts_ee` (`float32 [N_total, 8]`), `pts_valid`
        (`bool [N_total]`), `local_surface_ee` (`float32 [3]`), and
        `local_surface_valid` (`bool`).
    """
    p_ee_b = np.asarray(p_ee_base, dtype=np.float64).reshape(3)
    r_ee_b = np.asarray(r_ee_base, dtype=np.float64).reshape(3, 3)
    gh, gw = global_grid_hw

    feat_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    forward_surf_pts: list[np.ndarray] = []
    annulus_surf_pts: list[np.ndarray] = []

    for depth_v, c2b_v, k_v in zip(depths_m, cam2base_cv, intrinsics, strict=True):
        c2b = np.asarray(c2b_v, dtype=np.float64).reshape(4, 4)
        pts_cam, n_cam, valid = _unproject_and_normals(
            depth_v, k_v, min_depth_m, max_depth_m
        )
        r_c2b = c2b[:3, :3]
        t_c2b = c2b[:3, 3]
        pts_base = pts_cam @ r_c2b.T + t_c2b
        n_base = n_cam @ r_c2b.T

        pts_ee_hw = (pts_base - p_ee_b) @ r_ee_b
        n_ee_hw = n_base @ r_ee_b
        dist_hw = np.linalg.norm(pts_ee_hw, axis=-1)

        # High-resolution local points within local_radius_m (no median collapse).
        local_mask = valid & (dist_hw <= local_radius_m)
        loc_pts = pts_ee_hw[local_mask]
        loc_n = n_ee_hw[local_mask]
        loc_d = dist_hw[local_mask]

        loc_out = np.zeros((n_local, 8), dtype=np.float32)
        loc_valid = np.zeros(n_local, dtype=bool)
        m = loc_pts.shape[0]
        if m >= n_local and n_local > 0:
            idx = np.linspace(0, m - 1, n_local, dtype=np.int64)
            loc_valid[:] = True
            loc_out = _pack_points(
                loc_pts[idx], loc_n[idx], loc_d[idx], loc_valid, is_local=1.0
            )
        elif m > 0:
            loc_valid[:m] = True
            packed = _pack_points(
                loc_pts, loc_n, loc_d, np.ones(m, dtype=bool), is_local=1.0
            )
            loc_out[:m] = packed

        feat_chunks.append(loc_out)
        valid_chunks.append(loc_valid)

        if m > 0:
            fwd_mask = (loc_pts[:, 2] > surface_z_min_m) & (loc_d <= surface_max_dist_m)
            if np.any(fwd_mask):
                forward_surf_pts.append(loc_pts[fwd_mask])
            ann_mask = (loc_d >= surface_min_dist_m) & (loc_d <= surface_max_dist_m)
            if np.any(ann_mask):
                annulus_surf_pts.append(loc_pts[ann_mask])

        # Coarse global context via cell-center grid subsampling.
        h, w = pts_ee_hw.shape[:2]
        row_idx = np.clip(((np.arange(gh) + 0.5) * h / gh).astype(np.int64), 0, h - 1)
        col_idx = np.clip(((np.arange(gw) + 0.5) * w / gw).astype(np.int64), 0, w - 1)
        grid = np.ix_(row_idx, col_idx)
        g_pts = pts_ee_hw[grid].reshape(-1, 3)
        g_n = n_ee_hw[grid].reshape(-1, 3)
        g_d = dist_hw[grid].reshape(-1)
        g_valid = valid[grid].reshape(-1)
        feat_chunks.append(_pack_points(g_pts, g_n, g_d, g_valid, is_local=0.0))
        valid_chunks.append(g_valid)

    if feat_chunks:
        pts_ee = np.concatenate(feat_chunks, axis=0)
        pts_valid = np.concatenate(valid_chunks, axis=0)
    else:
        pts_ee = np.zeros((0, 8), dtype=np.float32)
        pts_valid = np.zeros(0, dtype=bool)

    surf_pool = forward_surf_pts if forward_surf_pts else annulus_surf_pts
    if surf_pool:
        surf_all = np.concatenate(surf_pool, axis=0)
        local_surface_ee = np.median(surf_all, axis=0).astype(np.float32)
        local_surface_valid = True
    else:
        local_surface_ee = np.zeros(3, dtype=np.float32)
        local_surface_valid = False

    return {
        "pts_ee": pts_ee,
        "pts_valid": pts_valid,
        "local_surface_ee": local_surface_ee,
        "local_surface_valid": local_surface_valid,
    }


def estimate_surface_relative_shift(
    prev_pts_base: np.ndarray,
    prev_valid: np.ndarray,
    curr_pts_base: np.ndarray,
    curr_valid: np.ndarray,
    p_ee_prev: np.ndarray,
    p_ee_curr: np.ndarray,
    r_ee_curr: np.ndarray,
    *,
    radius_m: float = 0.10,
) -> tuple[np.ndarray, bool]:
    """Estimate Channel-2 surface shift relative to TCP motion in EE-local frame.

    Computes `r_ee_curr^T @ ((c_curr_base - c_prev_base) - (p_ee_curr - p_ee_prev))`
    where `c_*_base` are robust median centroids of valid points within `radius_m`
    of the respective TCP positions.
    """
    prev_p = np.asarray(prev_pts_base, dtype=np.float64).reshape(-1, 3)
    prev_v = np.asarray(prev_valid, dtype=bool).reshape(-1)
    curr_p = np.asarray(curr_pts_base, dtype=np.float64).reshape(-1, 3)
    curr_v = np.asarray(curr_valid, dtype=bool).reshape(-1)

    ee_prev = np.asarray(p_ee_prev, dtype=np.float64).reshape(3)
    ee_curr = np.asarray(p_ee_curr, dtype=np.float64).reshape(3)
    r_curr = np.asarray(r_ee_curr, dtype=np.float64).reshape(3, 3)

    prev_ok = (
        prev_v
        & np.all(np.isfinite(prev_p), axis=-1)
        & (np.linalg.norm(prev_p - ee_prev, axis=-1) <= radius_m)
    )
    curr_ok = (
        curr_v
        & np.all(np.isfinite(curr_p), axis=-1)
        & (np.linalg.norm(curr_p - ee_curr, axis=-1) <= radius_m)
    )
    if not np.any(prev_ok) or not np.any(curr_ok):
        return np.zeros(3, dtype=np.float32), False

    c_prev = np.median(prev_p[prev_ok], axis=0)
    c_curr = np.median(curr_p[curr_ok], axis=0)
    delta_rel_base = (c_curr - c_prev) - (ee_curr - ee_prev)
    delta_rel_ee = (delta_rel_base @ r_curr).astype(np.float32)
    return delta_rel_ee, True
