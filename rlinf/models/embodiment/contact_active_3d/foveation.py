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

_UV_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_uv_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(H, W)` float32 pixel-center coordinate grids."""
    key = (h, w)
    cached = _UV_GRID_CACHE.get(key)
    if cached is None:
        u = np.arange(w, dtype=np.float32) + np.float32(0.5)
        v = np.arange(h, dtype=np.float32) + np.float32(0.5)
        cached = np.meshgrid(u, v)
        _UV_GRID_CACHE[key] = cached
    return cached


def _unproject_pixels(
    d: np.ndarray,
    valid: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    inv_fx: np.float32,
    inv_fy: np.float32,
    cx: np.float32,
    cy: np.float32,
) -> np.ndarray:
    """Unproject selected `(rows, cols)` OpenCV depth pixels into camera frame."""
    z = np.where(valid[rows, cols], d[rows, cols], np.float32(0.0))
    x = (cols.astype(np.float32) + np.float32(0.5) - cx) * z * inv_fx
    y = (rows.astype(np.float32) + np.float32(0.5) - cy) * z * inv_fy
    return np.stack([x, y, z], axis=-1)


def _sparse_unproject_and_normals(
    d: np.ndarray,
    valid: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    inv_fx: np.float32,
    inv_fy: np.float32,
    cx: np.float32,
    cy: np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject and compute finite-difference camera-frame normals on sparse pixels."""
    if rows.size == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty

    h, w = d.shape
    pv = valid[rows, cols]
    p_cam = _unproject_pixels(d, valid, rows, cols, inv_fx, inv_fy, cx, cy)

    c_r = np.minimum(cols + 1, w - 1)
    c_l = np.maximum(cols - 1, 0)
    r_ok = pv & (cols + 1 < w) & valid[rows, c_r]
    l_ok = pv & (cols > 0) & valid[rows, c_l]
    p_r = _unproject_pixels(d, valid, rows, c_r, inv_fx, inv_fy, cx, cy)
    p_l = _unproject_pixels(d, valid, rows, c_l, inv_fx, inv_fy, cx, cy)
    du = np.where(
        (r_ok & l_ok)[:, None],
        np.float32(0.5) * (p_r - p_l),
        np.where(
            r_ok[:, None],
            p_r - p_cam,
            np.where(l_ok[:, None], p_cam - p_l, np.float32(0.0)),
        ),
    )
    du_v = r_ok | l_ok

    r_d = np.minimum(rows + 1, h - 1)
    r_u = np.maximum(rows - 1, 0)
    d_ok = pv & (rows + 1 < h) & valid[r_d, cols]
    u_ok = pv & (rows > 0) & valid[r_u, cols]
    p_d = _unproject_pixels(d, valid, r_d, cols, inv_fx, inv_fy, cx, cy)
    p_u = _unproject_pixels(d, valid, r_u, cols, inv_fx, inv_fy, cx, cy)
    dv = np.where(
        (d_ok & u_ok)[:, None],
        np.float32(0.5) * (p_d - p_u),
        np.where(
            d_ok[:, None],
            p_d - p_cam,
            np.where(u_ok[:, None], p_cam - p_u, np.float32(0.0)),
        ),
    )
    dv_v = d_ok | u_ok

    n_cam = np.cross(dv, du)
    norm = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    n_ok = pv & du_v & dv_v & (norm[..., 0] > np.float32(1e-8))
    n_cam = np.where(
        n_ok[:, None], n_cam / np.maximum(norm, np.float32(1e-8)), np.float32(0.0)
    )

    # Orient normals toward the camera origin for view-consistent sign.
    away = np.sum(n_cam * p_cam, axis=-1, keepdims=True) > np.float32(0.0)
    n_cam = np.where(away, -n_cam, n_cam)
    return p_cam, n_cam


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
    out[v, 6] = np.clip(dist[v] / np.float32(0.5), np.float32(0.0), np.float32(1.0))
    out[v, 7] = np.float32(is_local)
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
    compute_surface_centroid: bool = True,
) -> dict[str, np.ndarray | bool]:
    """Build EE-local foveated point cloud and optional forward contact-zone centroid.

    Uses ROI-first float32 filtering in camera frame so finite-difference normals
    and SE(3) transforms run only on the sampled local and global pixels.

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
        compute_surface_centroid: Whether to compute `local_surface_ee` median centroid.

    Returns:
        Dictionary with `pts_ee` (`float32 [N_total, 8]`), `pts_valid`
        (`bool [N_total]`), `local_surface_ee` (`float32 [3]`), and
        `local_surface_valid` (`bool`).
    """
    p_ee_b = np.asarray(p_ee_base, dtype=np.float64).reshape(3)
    r_ee_b = np.asarray(r_ee_base, dtype=np.float64).reshape(3, 3)
    gh, gw = global_grid_hw
    r_lim = np.float32(local_radius_m)
    r_lim_sq = np.float32(local_radius_m * local_radius_m)
    min_d = np.float32(min_depth_m)
    max_d = np.float32(max_depth_m)

    feat_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    forward_surf_pts: list[np.ndarray] = []
    annulus_surf_pts: list[np.ndarray] = []

    for depth_v, c2b_v, k_v in zip(depths_m, cam2base_cv, intrinsics, strict=True):
        c2b = np.asarray(c2b_v, dtype=np.float64).reshape(4, 4)
        k = np.asarray(k_v, dtype=np.float64)
        d = np.asarray(depth_v, dtype=np.float32)
        h, w = d.shape
        valid = np.isfinite(d) & (d >= min_d) & (d <= max_d)

        r_c2b = c2b[:3, :3]
        t_c2b = c2b[:3, 3]
        p_ee_cam = (r_c2b.T @ (p_ee_b - t_c2b)).astype(np.float32)
        r_cam2ee = (r_c2b.T @ r_ee_b).astype(np.float32)

        inv_fx = np.float32(1.0 / float(k[0, 0]))
        inv_fy = np.float32(1.0 / float(k[1, 1]))
        cx = np.float32(float(k[0, 2]))
        cy = np.float32(float(k[1, 2]))

        # ROI-first local sphere selection in camera frame (SE(3)-invariant distance).
        z_ok = valid & (np.abs(d - p_ee_cam[2]) <= r_lim)
        cand_r, cand_c = np.nonzero(z_ok)
        if cand_r.size > 0:
            uu, vv = _get_uv_grid(h, w)
            d_c = d[cand_r, cand_c]
            dx_c = (uu[cand_r, cand_c] - cx) * d_c * inv_fx - p_ee_cam[0]
            dy_c = (vv[cand_r, cand_c] - cy) * d_c * inv_fy - p_ee_cam[1]
            dz_c = d_c - p_ee_cam[2]
            dist2_c = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c
            in_r = dist2_c <= r_lim_sq
            loc_r = cand_r[in_r]
            loc_c = cand_c[in_r]
            loc_d_all = np.sqrt(dist2_c[in_r])
        else:
            loc_r = np.empty(0, dtype=np.int64)
            loc_c = np.empty(0, dtype=np.int64)
            loc_d_all = np.empty(0, dtype=np.float32)
            dx_c = dy_c = dz_c = loc_d_all
            in_r = np.empty(0, dtype=bool)

        m = int(loc_r.size)
        if compute_surface_centroid and m > 0:
            loc_rel_cam = np.stack([dx_c[in_r], dy_c[in_r], dz_c[in_r]], axis=-1)
            loc_pts_all = loc_rel_cam @ r_cam2ee
            fwd_mask = (loc_pts_all[:, 2] > surface_z_min_m) & (
                loc_d_all <= surface_max_dist_m
            )
            if np.any(fwd_mask):
                forward_surf_pts.append(loc_pts_all[fwd_mask])
            ann_mask = (loc_d_all >= surface_min_dist_m) & (
                loc_d_all <= surface_max_dist_m
            )
            if np.any(ann_mask):
                annulus_surf_pts.append(loc_pts_all[ann_mask])

        if m >= n_local and n_local > 0:
            idx = np.linspace(0, m - 1, n_local, dtype=np.int64)
            sel_r = loc_r[idx]
            sel_c = loc_c[idx]
            sel_d = loc_d_all[idx]
        elif m > 0 and n_local > 0:
            sel_r = loc_r
            sel_c = loc_c
            sel_d = loc_d_all
        else:
            sel_r = np.empty(0, dtype=np.int64)
            sel_c = np.empty(0, dtype=np.int64)
            sel_d = np.empty(0, dtype=np.float32)

        # Coarse global context pixel indices.
        row_idx = np.clip(((np.arange(gh) + 0.5) * h / gh).astype(np.int64), 0, h - 1)
        col_idx = np.clip(((np.arange(gw) + 0.5) * w / gw).astype(np.int64), 0, w - 1)
        gr, gc = np.meshgrid(row_idx, col_idx, indexing="ij")
        gr_flat = gr.reshape(-1)
        gc_flat = gc.reshape(-1)
        g_valid = valid[gr_flat, gc_flat]

        # Compute normals + camera->EE SE(3) transform only on sampled pixels.
        n_sel = int(sel_r.size)
        all_r = np.concatenate([sel_r, gr_flat])
        all_c = np.concatenate([sel_c, gc_flat])
        all_p_cam, all_n_cam = _sparse_unproject_and_normals(
            d, valid, all_r, all_c, inv_fx, inv_fy, cx, cy
        )
        all_p_ee = (all_p_cam - p_ee_cam) @ r_cam2ee
        all_n_ee = all_n_cam @ r_cam2ee

        loc_out = np.zeros((n_local, 8), dtype=np.float32)
        loc_valid = np.zeros(n_local, dtype=bool)
        if n_sel > 0:
            loc_valid[:n_sel] = True
            loc_out[:n_sel] = _pack_points(
                all_p_ee[:n_sel],
                all_n_ee[:n_sel],
                sel_d,
                np.ones(n_sel, dtype=bool),
                is_local=1.0,
            )
        feat_chunks.append(loc_out)
        valid_chunks.append(loc_valid)

        g_pts = all_p_ee[n_sel:]
        g_n = all_n_ee[n_sel:]
        g_d = np.linalg.norm(g_pts, axis=-1)
        feat_chunks.append(_pack_points(g_pts, g_n, g_d, g_valid, is_local=0.0))
        valid_chunks.append(g_valid)

    if feat_chunks:
        pts_ee = np.concatenate(feat_chunks, axis=0)
        pts_valid = np.concatenate(valid_chunks, axis=0)
    else:
        pts_ee = np.zeros((0, 8), dtype=np.float32)
        pts_valid = np.zeros(0, dtype=bool)

    surf_pool = forward_surf_pts if forward_surf_pts else annulus_surf_pts
    if compute_surface_centroid and surf_pool:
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
    min_self_radius_m: float = 0.015,
) -> tuple[np.ndarray, bool]:
    """Estimate Channel-2 surface shift relative to TCP motion in EE-local frame.

    Crops both `prev_pts_base` and `curr_pts_base` around the same shared fixed
    center `p_ee_prev` so lateral sliding over a large flat surface does not
    cancel out, while excluding self-body points within `min_self_radius_m` of
    each frame's TCP when at least 8 points remain.
    """
    prev_p = np.asarray(prev_pts_base, dtype=np.float64).reshape(-1, 3)
    prev_v = np.asarray(prev_valid, dtype=bool).reshape(-1)
    curr_p = np.asarray(curr_pts_base, dtype=np.float64).reshape(-1, 3)
    curr_v = np.asarray(curr_valid, dtype=bool).reshape(-1)

    ee_prev = np.asarray(p_ee_prev, dtype=np.float64).reshape(3)
    ee_curr = np.asarray(p_ee_curr, dtype=np.float64).reshape(3)
    r_curr = np.asarray(r_ee_curr, dtype=np.float64).reshape(3, 3)

    prev_dist_prev = np.linalg.norm(prev_p - ee_prev, axis=-1)
    curr_dist_prev = np.linalg.norm(curr_p - ee_prev, axis=-1)
    curr_dist_curr = np.linalg.norm(curr_p - ee_curr, axis=-1)

    prev_ok = (
        prev_v & np.all(np.isfinite(prev_p), axis=-1) & (prev_dist_prev <= radius_m)
    )
    curr_ok = (
        curr_v & np.all(np.isfinite(curr_p), axis=-1) & (curr_dist_prev <= radius_m)
    )

    if min_self_radius_m > 0.0:
        prev_no_self = prev_ok & (prev_dist_prev > min_self_radius_m)
        if int(np.count_nonzero(prev_no_self)) >= 8:
            prev_ok = prev_no_self
        curr_no_self = curr_ok & (curr_dist_curr > min_self_radius_m)
        if int(np.count_nonzero(curr_no_self)) >= 8:
            curr_ok = curr_no_self

    if not np.any(prev_ok) or not np.any(curr_ok):
        return np.zeros(3, dtype=np.float32), False

    c_prev = np.median(prev_p[prev_ok], axis=0)
    c_curr = np.median(curr_p[curr_ok], axis=0)
    delta_rel_base = (c_curr - c_prev) - (ee_curr - ee_prev)
    delta_rel_ee = (delta_rel_base @ r_curr).astype(np.float32)
    return delta_rel_ee, True
