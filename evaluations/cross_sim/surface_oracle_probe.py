# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Visible-only metric 3D surface (G, S) and local two-finger contact-pair probe."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from evaluations.cross_sim import (
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    stress_test,
)

OCC_UNKNOWN: int = 0
OCC_FREE: int = 1
OCC_SURFACE: int = 2

CandidateKind = Literal["antipodal", "thin_rim"]


@dataclass
class CameraObservation:
    """Single calibrated camera depth + visible mask observation in robot-base frame."""

    depth_m: np.ndarray
    target_mask: np.ndarray
    ignore_mask: np.ndarray
    intrinsics: tuple[float, float, float, float]
    cam2base_cv: np.ndarray


@dataclass
class OccupancyGrid:
    """Local 3D ray-carved occupancy grid in robot-base coordinates."""

    origin: np.ndarray
    voxel_size_m: float
    occ: np.ndarray
    target_surface: np.ndarray
    obs_surface: np.ndarray


@dataclass
class SurfaceCloud:
    """Visible-only 3D surface points with camera-oriented outward normals."""

    points: np.ndarray
    normals: np.ndarray
    view_dirs: np.ndarray


@dataclass(frozen=True)
class GripperGeometry:
    """Physical two-finger parallel gripper geometry in TCP frame (+z approach, +-y close)."""

    max_open_width_m: float = 0.085
    min_grasp_width_m: float = 0.008
    max_grasp_width_m: float = 0.080
    pad_half_x_m: float = 0.011
    pad_thickness_y_m: float = 0.014
    pad_z_min_m: float = -0.033
    pad_z_max_m: float = 0.005
    knuckle_z_min_m: float = -0.078
    knuckle_extra_y_m: float = 0.010
    palm_half_x_m: float = 0.034
    palm_half_y_m: float = 0.040
    palm_z_min_m: float = -0.145
    palm_z_max_m: float = -0.075
    approach_clearance_m: float = 0.055


@dataclass
class GraspCandidate:
    """Collision-checked local two-finger contact-pair grasp candidate."""

    kind: CandidateKind
    tcp_pos_base: np.ndarray
    tcp_rot_base: np.ndarray
    grasp_width_m: float
    open_width_m: float
    score: float
    finger_unknown_frac: float
    palm_unknown_frac: float
    pocket_target_voxels: int
    contact_points_base: np.ndarray


@dataclass
class PlanOutcome:
    """Planner output with best feasible candidate or explicit abstain diagnostics."""

    best: GraspCandidate | None
    abstain_reason: str | None
    n_target_surfels: int
    n_obs_surfels: int
    n_antipodal_raw: int
    n_thin_rim_raw: int
    n_collision_rejected: int
    n_feasible: int


def _normalize_rows(
    vecs: np.ndarray, eps: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    valid = norms[..., 0] > eps
    out = np.zeros_like(vecs, dtype=np.float64)
    out[valid] = vecs[valid] / norms[valid]
    return out, valid


def backproject_depth_view(
    view: CameraObservation,
    *,
    min_depth_m: float = 0.03,
    max_depth_m: float = 2.5,
    max_neighbor_jump_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Backproject valid non-ignored pixels into robot-base frame with depth-patch normals."""
    depth = np.asarray(view.depth_m, dtype=np.float64)
    tmask = np.asarray(view.target_mask, dtype=bool)
    imask = np.asarray(view.ignore_mask, dtype=bool)
    h, w = depth.shape
    fx, fy, cx, cy = (float(x) for x in view.intrinsics)
    c2b = np.asarray(view.cam2base_cv, dtype=np.float64)
    rot_c2b = c2b[:3, :3]
    cam_pos_b = c2b[:3, 3]

    valid = (
        np.isfinite(depth) & (depth > min_depth_m) & (depth < max_depth_m) & (~imask)
    )
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_safe = np.where(valid, depth, 0.0)
    x_c = (us + 0.5 - cx) * z_safe / fx
    y_c = (vs + 0.5 - cy) * z_safe / fy
    pts_c = np.stack([x_c, y_c, z_safe], axis=-1)
    pts_b = np.einsum("ij,hwj->hwi", rot_c2b, pts_c) + cam_pos_b

    # Depth-patch finite-difference normals for interior pixels without depth jumps.
    normals_b = np.zeros((h, w, 3), dtype=np.float64)
    if h >= 3 and w >= 3:
        d_c = depth[1:-1, 1:-1]
        ok_u = (
            valid[1:-1, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
            & (np.abs(depth[1:-1, :-2] - d_c) < max_neighbor_jump_m)
            & (np.abs(depth[1:-1, 2:] - d_c) < max_neighbor_jump_m)
            & (tmask[1:-1, :-2] == tmask[1:-1, 1:-1])
            & (tmask[1:-1, 2:] == tmask[1:-1, 1:-1])
        )
        ok_v = (
            valid[1:-1, 1:-1]
            & valid[:-2, 1:-1]
            & valid[2:, 1:-1]
            & (np.abs(depth[:-2, 1:-1] - d_c) < max_neighbor_jump_m)
            & (np.abs(depth[2:, 1:-1] - d_c) < max_neighbor_jump_m)
            & (tmask[:-2, 1:-1] == tmask[1:-1, 1:-1])
            & (tmask[2:, 1:-1] == tmask[1:-1, 1:-1])
        )
        ok = ok_u & ok_v
        du = pts_b[1:-1, 2:] - pts_b[1:-1, :-2]
        dv = pts_b[2:, 1:-1] - pts_b[:-2, 1:-1]
        n_raw = np.cross(du, dv)
        n_unit, n_ok = _normalize_rows(n_raw.reshape(-1, 3))
        n_unit = n_unit.reshape(h - 2, w - 2, 3)
        ok = ok & n_ok.reshape(h - 2, w - 2)
        vdir_mid = cam_pos_b[None, None, :] - pts_b[1:-1, 1:-1]
        flip = np.sum(n_unit * vdir_mid, axis=-1, keepdims=True) < 0.0
        n_unit = np.where(flip, -n_unit, n_unit)
        normals_b[1:-1, 1:-1] = np.where(ok[..., None], n_unit, 0.0)

    # Filter 1-pixel silhouette depth/mask mismatch pixels (e.g. OpenGL MSAA depth vs flat seg):
    # a boundary pixel whose depth matches the *opposite* class (<8mm) while deviating (>25mm)
    # from its own class's 4-neighbors is a flying-pixel artifact, not a real surface.
    if h >= 3 and w >= 3:
        d_c = depth[1:-1, 1:-1]
        tm_c = tmask[1:-1, 1:-1]
        nbr_d = np.stack(
            [depth[:-2, 1:-1], depth[2:, 1:-1], depth[1:-1, :-2], depth[1:-1, 2:]],
            axis=0,
        )
        nbr_tm = np.stack(
            [tmask[:-2, 1:-1], tmask[2:, 1:-1], tmask[1:-1, :-2], tmask[1:-1, 2:]],
            axis=0,
        )
        nbr_val = np.stack(
            [valid[:-2, 1:-1], valid[2:, 1:-1], valid[1:-1, :-2], valid[1:-1, 2:]],
            axis=0,
        )
        same_cls = nbr_val & (nbr_tm == tm_c[None, :, :])
        diff_cls = nbr_val & (nbr_tm != tm_c[None, :, :])
        has_diff = np.any(diff_cls, axis=0)
        has_same = np.any(same_cls, axis=0)
        abs_diff = np.abs(nbr_d - d_c[None, :, :])
        min_diff_other = np.where(diff_cls, abs_diff, np.inf).min(axis=0)
        min_diff_same = np.where(same_cls, abs_diff, np.inf).min(axis=0)
        flying = (
            has_diff & has_same & (min_diff_other < 0.008) & (min_diff_same > 0.025)
        )
        valid[1:-1, 1:-1] &= ~flying

    ys, xs = np.nonzero(valid)
    pts_flat = pts_b[ys, xs]
    nrm_flat = normals_b[ys, xs]
    vdir_flat, _ = _normalize_rows(cam_pos_b[None, :] - pts_flat)
    is_target = tmask[ys, xs]
    is_obs = ~is_target
    return pts_flat, nrm_flat, vdir_flat, is_target, is_obs


def _voxel_downsample_surfels(
    points: np.ndarray,
    normals: np.ndarray,
    view_dirs: np.ndarray,
    *,
    leaf_size_m: float,
    pca_radius_m: float,
) -> SurfaceCloud:
    """Voxel-downsample visible points and fill/refine camera-oriented normals via PCA."""
    if len(points) == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return SurfaceCloud(points=empty, normals=empty.copy(), view_dirs=empty.copy())

    keys = np.floor(points / leaf_size_m).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    m = len(counts)
    p_sum = np.zeros((m, 3), dtype=np.float64)
    n_sum = np.zeros((m, 3), dtype=np.float64)
    v_sum = np.zeros((m, 3), dtype=np.float64)
    np.add.at(p_sum, inv, points)
    np.add.at(n_sum, inv, normals)
    np.add.at(v_sum, inv, view_dirs)

    pts_ds = p_sum / counts[:, None]
    v_ds, _ = _normalize_rows(v_sum)
    n_ds, n_valid = _normalize_rows(n_sum)

    # Orient existing depth-patch normals toward mean viewing ray.
    flip_init = np.sum(n_ds * v_ds, axis=-1, keepdims=True) < 0.0
    n_ds = np.where(flip_init, -n_ds, n_ds)

    # Fill missing normals (e.g., thin edges / depth discontinuities) via local 3D PCA.
    missing_idx = np.nonzero(~n_valid)[0]
    if len(missing_idx) > 0 and m >= 3:
        tree = cKDTree(pts_ds)
        for idx in missing_idx:
            nbrs = tree.query_ball_point(pts_ds[idx], r=pca_radius_m)
            if len(nbrs) < 3:
                k = min(6, m)
                _, nbrs = tree.query(pts_ds[idx], k=k)
                nbrs = np.atleast_1d(nbrs).tolist()
            local = pts_ds[nbrs]
            centered = local - local.mean(axis=0, keepdims=True)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            n_est = eigvecs[:, 0]
            if float(np.dot(n_est, v_ds[idx])) < 0.0:
                n_est = -n_est
            n_ds[idx] = n_est
    elif len(missing_idx) > 0:
        n_ds[missing_idx] = v_ds[missing_idx]

    return SurfaceCloud(points=pts_ds, normals=n_ds, view_dirs=v_ds)


def build_visible_surface_grid(
    views: list[CameraObservation],
    *,
    voxel_size_m: float = 0.005,
    grid_half_extent_m: float = 0.16,
    min_depth_m: float = 0.03,
    max_depth_m: float = 2.5,
) -> tuple[OccupancyGrid, SurfaceCloud, SurfaceCloud]:
    """Build ray-carved local occupancy grid G and visible surfels (S_target, S_obs)."""
    if voxel_size_m <= 0.0:
        raise ValueError(f"voxel_size_m must be > 0, got {voxel_size_m}")

    all_t_pts, all_t_nrm, all_t_vdir = [], [], []
    all_o_pts, all_o_nrm, all_o_vdir = [], [], []
    for view in views:
        pts, nrm, vdir, is_t, is_o = backproject_depth_view(
            view, min_depth_m=min_depth_m, max_depth_m=max_depth_m
        )
        if np.any(is_t):
            all_t_pts.append(pts[is_t])
            all_t_nrm.append(nrm[is_t])
            all_t_vdir.append(vdir[is_t])
        if np.any(is_o):
            all_o_pts.append(pts[is_o])
            all_o_nrm.append(nrm[is_o])
            all_o_vdir.append(vdir[is_o])

    if not all_t_pts:
        empty = np.zeros((0, 3), dtype=np.float64)
        empty_cloud = SurfaceCloud(empty, empty.copy(), empty.copy())
        grid = OccupancyGrid(
            origin=np.zeros(3, dtype=np.float64),
            voxel_size_m=float(voxel_size_m),
            occ=np.zeros((1, 1, 1), dtype=np.uint8),
            target_surface=np.zeros((1, 1, 1), dtype=bool),
            obs_surface=np.zeros((1, 1, 1), dtype=bool),
        )
        return grid, empty_cloud, empty_cloud

    t_pts = np.concatenate(all_t_pts, axis=0)
    t_nrm = np.concatenate(all_t_nrm, axis=0)
    t_vdir = np.concatenate(all_t_vdir, axis=0)

    # Center local workspace grid tightly around the visible target cloud (no GT center!).
    t_min = t_pts.min(axis=0)
    t_max = t_pts.max(axis=0)
    center = 0.5 * (t_min + t_max)
    half_xy = max(
        grid_half_extent_m,
        0.5 * float(max(t_max[0] - t_min[0], t_max[1] - t_min[1])) + 0.11,
    )
    half_z_lo = max(0.08, 0.5 * float(t_max[2] - t_min[2]) + 0.06)
    half_z_hi = max(0.18, 0.5 * float(t_max[2] - t_min[2]) + 0.16)
    lo = np.array(
        [center[0] - half_xy, center[1] - half_xy, center[2] - half_z_lo],
        dtype=np.float64,
    )
    hi = np.array(
        [center[0] + half_xy, center[1] + half_xy, center[2] + half_z_hi],
        dtype=np.float64,
    )
    # Snap origin to voxel grid for clean quantization consistency.
    origin = np.floor(lo / voxel_size_m) * voxel_size_m
    dims = np.maximum(np.ceil((hi - origin) / voxel_size_m).astype(np.int64), 4)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    any_free = np.zeros((nx, ny, nz), dtype=bool)
    target_surface = np.zeros((nx, ny, nz), dtype=bool)
    obs_surface = np.zeros((nx, ny, nz), dtype=bool)

    # Projective ray-carving: voxels strictly in front of first surface hit -> FREE.
    # Behind first surface hit or occluded by robot (ignore_mask) -> stays UNKNOWN.
    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * voxel_size_m
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * voxel_size_m
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * voxel_size_m
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vox_b = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    half_diag = 0.5 * math.sqrt(3.0) * voxel_size_m

    for view in views:
        depth = np.asarray(view.depth_m, dtype=np.float64)
        imask = np.asarray(view.ignore_mask, dtype=bool)
        h, w = depth.shape
        fx, fy, cx, cy = (float(x) for x in view.intrinsics)
        c2b = np.asarray(view.cam2base_cv, dtype=np.float64)
        rot_b2c = c2b[:3, :3].T
        cam_pos_b = c2b[:3, 3]

        vox_c = (vox_b - cam_pos_b[None, :]) @ rot_b2c.T
        z_v = vox_c[:, 2]
        in_front = z_v > min_depth_m
        if not np.any(in_front):
            continue
        idx_f = np.nonzero(in_front)[0]
        u_f = np.floor(fx * vox_c[idx_f, 0] / z_v[idx_f] + cx).astype(np.int64)
        v_f = np.floor(fy * vox_c[idx_f, 1] / z_v[idx_f] + cy).astype(np.int64)
        in_img = (u_f >= 0) & (u_f < w) & (v_f >= 0) & (v_f < h)
        if not np.any(in_img):
            continue
        idx_i = idx_f[in_img]
        u_i = u_f[in_img]
        v_i = v_f[in_img]
        d_meas = depth[v_i, u_i]
        is_ign = imask[v_i, u_i]
        d_valid = (
            np.isfinite(d_meas)
            & (d_meas > min_depth_m)
            & (d_meas < max_depth_m)
            & (~is_ign)
        )
        free_mask = d_valid & (z_v[idx_i] < (d_meas - half_diag))
        if np.any(free_mask):
            any_free.ravel()[idx_i[free_mask]] = True

    # Splat visible surface hits directly into G (SURFACE overrides FREE, FREE overrides UNKNOWN).
    def _splat(pts_arr: np.ndarray, dst: np.ndarray) -> None:
        if len(pts_arr) == 0:
            return
        ijk = np.floor((pts_arr - origin[None, :]) / voxel_size_m).astype(np.int64)
        inb = (
            (ijk[:, 0] >= 0)
            & (ijk[:, 0] < nx)
            & (ijk[:, 1] >= 0)
            & (ijk[:, 1] < ny)
            & (ijk[:, 2] >= 0)
            & (ijk[:, 2] < nz)
        )
        ijk = ijk[inb]
        if len(ijk) > 0:
            dst[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    _splat(t_pts, target_surface)

    if all_o_pts:
        o_pts_all = np.concatenate(all_o_pts, axis=0)
        o_nrm_all = np.concatenate(all_o_nrm, axis=0)
        o_vdir_all = np.concatenate(all_o_vdir, axis=0)
        in_box = np.all(
            (o_pts_all >= origin[None, :]) & (o_pts_all < hi[None, :]), axis=-1
        )
        o_pts = o_pts_all[in_box]
        o_nrm = o_nrm_all[in_box]
        o_vdir = o_vdir_all[in_box]
        _splat(o_pts, obs_surface)
    else:
        o_pts = np.zeros((0, 3), dtype=np.float64)
        o_nrm = np.zeros((0, 3), dtype=np.float64)
        o_vdir = np.zeros((0, 3), dtype=np.float64)

    occ = np.full((nx, ny, nz), OCC_UNKNOWN, dtype=np.uint8)
    occ[any_free] = OCC_FREE
    occ[target_surface | obs_surface] = OCC_SURFACE

    leaf_m = float(voxel_size_m)
    pca_r = max(0.015, 2.5 * voxel_size_m)
    s_target = _voxel_downsample_surfels(
        t_pts, t_nrm, t_vdir, leaf_size_m=leaf_m, pca_radius_m=pca_r
    )
    s_obs = _voxel_downsample_surfels(
        o_pts, o_nrm, o_vdir, leaf_size_m=leaf_m, pca_radius_m=pca_r
    )

    grid = OccupancyGrid(
        origin=origin,
        voxel_size_m=float(voxel_size_m),
        occ=occ,
        target_surface=target_surface,
        obs_surface=obs_surface,
    )
    return grid, s_target, s_obs


def _sample_box_points(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    step_m: float,
) -> np.ndarray:
    """Deterministically sample a 3D box in EE-local coordinates."""

    def _lin(lo: float, hi: float) -> np.ndarray:
        span = max(0.0, hi - lo)
        n = max(2, int(math.ceil(span / step_m)) + 1)
        return np.linspace(lo, hi, n, dtype=np.float64)

    xs, ys, zs = _lin(*x_bounds), _lin(*y_bounds), _lin(*z_bounds)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)


def _lookup_grid_states(
    grid: OccupancyGrid, pts_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query ``(occ, is_target, is_obs)`` for base-frame 3D points; OOB defaults to FREE."""
    n = len(pts_base)
    if n == 0:
        return (
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=bool),
        )
    ijk = np.floor((pts_base - grid.origin[None, :]) / grid.voxel_size_m).astype(
        np.int64
    )
    nx, ny, nz = grid.occ.shape
    inb = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < nz)
    )
    occ_out = np.full((n,), OCC_FREE, dtype=np.uint8)
    tgt_out = np.zeros((n,), dtype=bool)
    obs_out = np.zeros((n,), dtype=bool)
    if np.any(inb):
        v = ijk[inb]
        occ_out[inb] = grid.occ[v[:, 0], v[:, 1], v[:, 2]]
        tgt_out[inb] = grid.target_surface[v[:, 0], v[:, 1], v[:, 2]]
        obs_out[inb] = grid.obs_surface[v[:, 0], v[:, 1], v[:, 2]]
    return occ_out, tgt_out, obs_out


def check_swept_collision(
    grid: OccupancyGrid,
    tcp_pos_base: np.ndarray,
    tcp_rot_base: np.ndarray,
    open_width_m: float,
    geom: GripperGeometry = GripperGeometry(),
) -> tuple[bool, str | None, float, float, int]:
    """Check finger, palm, approach-corridor, and closing-pocket occupancy against G."""
    step = min(0.005, max(0.004, grid.voxel_size_m))
    half_open = 0.5 * float(open_width_m)

    # 1. Left & right finger pads + upper links + swept pre-grasp approach corridor.
    finger_parts = []
    for sign in (-1.0, 1.0):
        y0 = sign * half_open
        y1 = sign * (half_open + geom.pad_thickness_y_m)
        finger_parts.append(
            _sample_box_points(
                (-geom.pad_half_x_m, geom.pad_half_x_m),
                (min(y0, y1), max(y0, y1)),
                (geom.pad_z_min_m - geom.approach_clearance_m, geom.pad_z_max_m),
                step,
            )
        )
        yk0 = sign * (half_open + 0.004)
        yk1 = sign * (half_open + geom.pad_thickness_y_m + geom.knuckle_extra_y_m)
        finger_parts.append(
            _sample_box_points(
                (-geom.pad_half_x_m - 0.002, geom.pad_half_x_m + 0.002),
                (min(yk0, yk1), max(yk0, yk1)),
                (geom.knuckle_z_min_m, geom.pad_z_min_m),
                step * 1.5,
            )
        )
    finger_local = np.concatenate(finger_parts, axis=0)
    finger_base = tcp_pos_base[None, :] + finger_local @ tcp_rot_base.T
    f_occ, f_tgt, f_obs = _lookup_grid_states(grid, finger_base)
    if np.any(f_obs):
        return False, "finger_obs_collision", 1.0, 1.0, 0
    if np.any(f_tgt):
        return False, "finger_target_collision", 1.0, 1.0, 0
    finger_unknown_frac = float(np.mean(f_occ == OCC_UNKNOWN))

    # 2. Palm body above fingers.
    palm_local = _sample_box_points(
        (-geom.palm_half_x_m, geom.palm_half_x_m),
        (-geom.palm_half_y_m, geom.palm_half_y_m),
        (geom.palm_z_min_m, geom.palm_z_max_m),
        max(0.008, grid.voxel_size_m),
    )
    palm_base = tcp_pos_base[None, :] + palm_local @ tcp_rot_base.T
    p_occ, p_tgt, p_obs = _lookup_grid_states(grid, palm_base)
    if np.any(p_obs) or np.any(p_tgt):
        return False, "palm_collision", finger_unknown_frac, 1.0, 0
    palm_unknown_frac = float(np.mean(p_occ == OCC_UNKNOWN))

    # 3. Inner closing pocket between open pads: zero obstacle collision, positive target support.
    inner_half_y = max(0.004, half_open - 0.003)
    pocket_local = _sample_box_points(
        (-geom.pad_half_x_m, geom.pad_half_x_m),
        (-inner_half_y, inner_half_y),
        (geom.pad_z_min_m + 0.004, geom.pad_z_max_m - 0.001),
        step,
    )
    pocket_base = tcp_pos_base[None, :] + pocket_local @ tcp_rot_base.T
    _, k_tgt, k_obs = _lookup_grid_states(grid, pocket_base)
    if np.any(k_obs):
        return False, "pocket_obs_collision", finger_unknown_frac, palm_unknown_frac, 0
    pocket_target_voxels = int(np.sum(k_tgt))
    if pocket_target_voxels <= 0:
        return False, "empty_pocket", finger_unknown_frac, palm_unknown_frac, 0

    return True, None, finger_unknown_frac, palm_unknown_frac, pocket_target_voxels


def _build_ee_rot(
    closing_axis: np.ndarray,
    approach_axis: np.ndarray,
    ref_rot: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build right-handed EE frame ``[x_ee, y_ee=closing, z_ee=approach]`` with 180-deg symmetry pick."""
    y_ax = np.asarray(closing_axis, dtype=np.float64)
    yn = float(np.linalg.norm(y_ax))
    if yn < 1e-8:
        return None
    y_ax = y_ax / yn
    z_proj = (
        np.asarray(approach_axis, dtype=np.float64)
        - float(np.dot(approach_axis, y_ax)) * y_ax
    )
    zn = float(np.linalg.norm(z_proj))
    if zn < 1e-6:
        return None
    z_ax = z_proj / zn
    x_ax = np.cross(y_ax, z_ax)
    xn = float(np.linalg.norm(x_ax))
    if xn < 1e-6:
        return None
    x_ax = x_ax / xn
    rot_a = np.column_stack([x_ax, y_ax, z_ax])
    rot_b = np.column_stack([-x_ax, -y_ax, z_ax])
    if ref_rot is None:
        return rot_a if rot_a[0, 0] >= rot_b[0, 0] else rot_b
    tr_a = float(np.trace(ref_rot.T @ rot_a))
    tr_b = float(np.trace(ref_rot.T @ rot_b))
    return rot_a if tr_a >= tr_b else rot_b


def _subsample_indices(n: int, max_n: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, max_n, dtype=np.int64)


def plan_local_contact_grasp(
    grid: OccupancyGrid,
    target_surfels: SurfaceCloud,
    *,
    cur_ee_rot_base: np.ndarray | None = None,
    geom: GripperGeometry = GripperGeometry(),
    max_surfels_antipodal: int = 220,
    max_surfels_rim: int = 120,
    antipodal_cos_thresh: float = -0.3,
) -> PlanOutcome:
    """Generate and collision-check antipodal + thin-rim contact candidates from visible (G, S)."""
    pts = target_surfels.points
    nrm = target_surfels.normals
    n_t = len(pts)
    n_obs = int(np.sum(grid.obs_surface))
    if n_t < 3:
        return PlanOutcome(
            best=None,
            abstain_reason="abstain_no_feasible_contact:insufficient_target_surfels",
            n_target_surfels=n_t,
            n_obs_surfels=n_obs,
            n_antipodal_raw=0,
            n_thin_rim_raw=0,
            n_collision_rejected=0,
            n_feasible=0,
        )

    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z_max_all = float(pts[:, 2].max())
    raw_specs: list[
        tuple[CandidateKind, np.ndarray, np.ndarray, float, float, float, np.ndarray]
    ] = []

    # --- Mode A: Direct antipodal opposing-normal contact pairs ---
    sub_idx = _subsample_indices(n_t, max_surfels_antipodal)
    p_sub = pts[sub_idx]
    n_sub = nrm[sub_idx]
    diff = p_sub[None, :, :] - p_sub[:, None, :]  # (M, M, 3): p_j - p_i
    dist = np.linalg.norm(diff, axis=-1)
    iu, ju = np.triu_indices(len(sub_idx), k=1)
    d_ij = dist[iu, ju]
    w_ok = (d_ij >= geom.min_grasp_width_m) & (d_ij <= geom.max_grasp_width_m)
    iu, ju, d_ij = iu[w_ok], ju[w_ok], d_ij[w_ok]

    n_antipodal_raw = 0
    if len(iu) > 0:
        u_ij = (p_sub[ju] - p_sub[iu]) / d_ij[:, None]
        c1 = np.sum(n_sub[iu] * u_ij, axis=-1)
        c2 = np.sum(n_sub[ju] * (-u_ij), axis=-1)
        anti_ok = (
            (c1 < antipodal_cos_thresh)
            & (c2 < antipodal_cos_thresh)
            & (np.abs(u_ij[:, 2]) < 0.65)
        )
        anti_ids = np.nonzero(anti_ok)[0]
        if len(anti_ids) > 0:
            # Rank raw antipodal pairs by normal opposition quality, cap to top 160 for speed.
            anti_quality = -(c1[anti_ids] + c2[anti_ids])
            order = np.argsort(-anti_quality)[:160]
            for oi in order:
                k = int(anti_ids[oi])
                p1, p2 = p_sub[iu[k]], p_sub[ju[k]]
                w_g = float(d_ij[k])
                u_vec = u_ij[k]
                mid = 0.5 * (p1 + p2)
                rot = _build_ee_rot(u_vec, down, ref_rot=cur_ee_rot_base)
                if rot is None:
                    continue
                # Try both tight-clearance and wider open jaw widths + slight vertical pad offset.
                w_open = float(np.clip(w_g + 0.028, 0.042, geom.max_open_width_m))
                prior_q = 0.5 * float(-(c1[k] + c2[k]))
                for z_shift in (0.006, 0.0):
                    tcp_p = mid + z_shift * rot[:, 2]
                    raw_specs.append(
                        (
                            "antipodal",
                            tcp_p,
                            rot,
                            w_g,
                            w_open,
                            prior_q,
                            np.stack([p1, p2], axis=0),
                        )
                    )
                    n_antipodal_raw += 1

    # --- Mode B: Thin-rim / local ridge pinch candidates (for hollow rims & flat/single-view objects) ---
    # Prefer upper-band surfels (top 4 cm of visible target) where rims, ridges, and top edges live.
    top_band = np.nonzero(pts[:, 2] >= (z_max_all - 0.045))[0]
    if len(top_band) < 8:
        top_band = np.arange(n_t, dtype=np.int64)
    rim_seeds = top_band[_subsample_indices(len(top_band), max_surfels_rim)]
    tree_xy = cKDTree(pts[:, :2])
    r_pca = max(0.025, 3.0 * grid.voxel_size_m)
    n_thin_rim_raw = 0

    for s_idx in rim_seeds:
        p0 = pts[int(s_idx)]
        nbrs = tree_xy.query_ball_point(p0[:2], r=r_pca)
        if len(nbrs) < 3:
            continue
        loc_pts = pts[nbrs]
        # Keep points vertically near this rim/ridge slice.
        loc_pts = loc_pts[np.abs(loc_pts[:, 2] - p0[2]) <= 0.040]
        if len(loc_pts) < 3:
            continue
        xy_c = loc_pts[:, :2] - loc_pts[:, :2].mean(axis=0, keepdims=True)
        cov2 = xy_c.T @ xy_c
        evals, evecs = np.linalg.eigh(cov2)
        # Principal tangent t_xy (largest eigenvalue), perpendicular pinch axis u_xy (smallest).
        t_xy = evecs[:, 1]
        u_xy = evecs[:, 0]
        t_norm = float(np.linalg.norm(t_xy))
        if t_norm < 1e-8:
            continue
        t_xy = t_xy / t_norm
        u_xy = np.array([-t_xy[1], t_xy[0]], dtype=np.float64)

        # Measure local cross-section width along u_xy within a narrow slice along t_xy.
        rel_xy = pts[:, :2] - p0[:2][None, :]
        along_t = rel_xy @ t_xy
        along_u = rel_xy @ u_xy
        in_slice = (
            (np.abs(along_t) <= 0.014)
            & (np.abs(along_u) <= 0.044)
            & (np.abs(pts[:, 2] - p0[2]) <= 0.040)
        )
        if int(np.sum(in_slice)) < 2:
            continue
        u_vals = along_u[in_slice]
        u_min, u_max = float(u_vals.min()), float(u_vals.max())
        w_vis = u_max - u_min
        if w_vis > 0.072:
            continue
        u_mid = 0.5 * (u_min + u_max)
        c_xy = p0[:2] + u_mid * u_xy
        z_top_loc = float(pts[in_slice, 2].max())
        u_3d = np.array([u_xy[0], u_xy[1], 0.0], dtype=np.float64)
        rot = _build_ee_rot(u_3d, down, ref_rot=cur_ee_rot_base)
        if rot is None:
            continue

        w_grasp = float(max(geom.min_grasp_width_m, w_vis))
        w_open = float(np.clip(w_vis + 0.032, 0.046, geom.max_open_width_m))
        p_c1 = np.array(
            [p0[0] + u_min * u_xy[0], p0[1] + u_min * u_xy[1], z_top_loc],
            dtype=np.float64,
        )
        p_c2 = np.array(
            [p0[0] + u_max * u_xy[0], p0[1] + u_max * u_xy[1], z_top_loc],
            dtype=np.float64,
        )
        # Elongation ratio rewards crisp linear/curved rims or narrow shafts.
        elong = float(evals[1] / (evals[0] + evals[1] + 1e-9))

        for d_pen in (0.026, 0.018, 0.011, 0.007):
            # Place pad tip at z_top_loc - d_pen -> tcp_z = z_tip + pad_z_max_m.
            tcp_z = z_top_loc - d_pen + geom.pad_z_max_m
            tcp_p = np.array([c_xy[0], c_xy[1], tcp_z], dtype=np.float64)
            prior_q = 0.45 * elong + 0.55 * (d_pen / 0.026)
            raw_specs.append(
                (
                    "thin_rim",
                    tcp_p,
                    rot,
                    w_grasp,
                    w_open,
                    prior_q,
                    np.stack([p_c1, p_c2], axis=0),
                )
            )
            n_thin_rim_raw += 1

    # --- Collision filter & scoring ---
    feasible: list[GraspCandidate] = []
    n_rejected = 0
    obs_pts = np.argwhere(grid.obs_surface)
    obs_tree = (
        cKDTree(
            grid.origin[None, :]
            + (obs_pts.astype(np.float64) + 0.5) * grid.voxel_size_m
        )
        if len(obs_pts) > 0
        else None
    )

    for kind, tcp_p, tcp_r, w_g, w_open, prior_q, c_pts in raw_specs:
        ok, _, f_unk, p_unk, pocket_vox = check_swept_collision(
            grid, tcp_p, tcp_r, w_open, geom=geom
        )
        if not ok:
            n_rejected += 1
            continue
        # Reject grasps whose palm plunges deeply into uncarved unknown space.
        if p_unk > 0.45:
            n_rejected += 1
            continue

        # Obstacle clearance bonus (capped at 6 cm).
        if obs_tree is not None:
            d_obs = float(obs_tree.query(tcp_p)[0])
            obs_clear = min(d_obs, 0.06) / 0.06
        else:
            obs_clear = 1.0

        # Vertical approach alignment bonus.
        vert_align = float(np.clip(np.dot(tcp_r[:, 2], down), 0.0, 1.0))

        # Wrist smoothness bonus (minimal rotation from current EE).
        if cur_ee_rot_base is not None:
            rot_ang = float(
                np.linalg.norm(
                    Rotation.from_matrix(tcp_r @ cur_ee_rot_base.T).as_rotvec()
                )
            )
            wrist_smooth = max(0.0, 1.0 - rot_ang / math.pi)
        else:
            wrist_smooth = 1.0

        # Pocket target support normalized by voxel density.
        vox_scale = max(1.0, (0.01 / grid.voxel_size_m) ** 2)
        support_score = min(1.0, float(pocket_vox) / (6.0 * vox_scale))

        # Slight preference for antipodal when both are cleanly collision-free & low-unknown.
        kind_bonus = 0.25 if kind == "antipodal" else 0.0
        # Penalize unknown penetration so FREE-carved grasps always win over occluded guesses.
        unknown_pen = 0.85 * f_unk + 0.60 * p_unk

        score = (
            kind_bonus
            + 0.70 * prior_q
            + 0.55 * support_score
            + 0.40 * obs_clear
            + 0.25 * vert_align
            + 0.15 * wrist_smooth
            - unknown_pen
        )
        feasible.append(
            GraspCandidate(
                kind=kind,
                tcp_pos_base=tcp_p,
                tcp_rot_base=tcp_r,
                grasp_width_m=w_g,
                open_width_m=w_open,
                score=float(score),
                finger_unknown_frac=f_unk,
                palm_unknown_frac=p_unk,
                pocket_target_voxels=pocket_vox,
                contact_points_base=c_pts,
            )
        )

    if not feasible:
        return PlanOutcome(
            best=None,
            abstain_reason="abstain_no_feasible_contact",
            n_target_surfels=n_t,
            n_obs_surfels=n_obs,
            n_antipodal_raw=n_antipodal_raw,
            n_thin_rim_raw=n_thin_rim_raw,
            n_collision_rejected=n_rejected,
            n_feasible=0,
        )

    feasible.sort(key=lambda c: c.score, reverse=True)
    return PlanOutcome(
        best=feasible[0],
        abstain_reason=None,
        n_target_surfels=n_t,
        n_obs_surfels=n_obs,
        n_antipodal_raw=n_antipodal_raw,
        n_thin_rim_raw=n_thin_rim_raw,
        n_collision_rejected=n_rejected,
        n_feasible=len(feasible),
    )


def _resolve_libero_robot_geom_ids(env: Any) -> set[int]:
    """Resolve all MuJoCo geom IDs belonging to the robot arm, gripper, and mount."""
    sim = env.env.sim
    robot_bodies: set[int] = set()
    for bid in range(sim.model.nbody):
        bname = sim.model.body_id2name(bid) or ""
        if bname.startswith(("robot0_", "gripper0_", "mount0_")):
            robot_bodies.add(bid)
    return {
        gid
        for gid in range(sim.model.ngeom)
        if int(sim.model.geom_bodyid[gid]) in robot_bodies
    }


def capture_libero_views(
    env: Any,
    target_gids: set[int],
    robot_gids: set[int],
    *,
    width: int = 640,
    height: int = 360,
    camera_names: tuple[str, ...] = ("agentview", "robot0_eye_in_hand"),
) -> list[CameraObservation]:
    """Render metric depth & visible geom masks from LIBERO cameras in robot-base frame."""
    from robosuite.utils.camera_utils import get_real_depth_map

    sim = env.env.sim
    # Raw unrotated depth/seg maps pair directly with rotate_wrist_180=False extrinsics.
    cam_info = libero_env._get_libero_camera_info(
        env, width, height, rotate_wrist_180=False
    )
    key_map = {
        "agentview": "base_0_rgb",
        "robot0_eye_in_hand": "left_wrist_0_rgb",
    }
    import mujoco

    tgt_list = list(target_gids)
    rob_list = list(robot_gids)
    views: list[CameraObservation] = []
    for cname in camera_names:
        _, raw_d = sim.render(width=width, height=height, camera_name=cname, depth=True)
        depth_m = np.ascontiguousarray(
            get_real_depth_map(sim, raw_d)[::-1], dtype=np.float64
        )
        seg = np.ascontiguousarray(
            sim.render(
                width=width, height=height, camera_name=cname, segmentation=True
            )[::-1]
        )
        is_geom = seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        target_mask = is_geom & np.isin(seg[:, :, 1], tgt_list)
        # Exclude robot geoms AND non-physical MuJoCo sites (e.g. visual grip_site_cylinder).
        ignore_mask = (~is_geom) | np.isin(seg[:, :, 1], rob_list)
        entry = cam_info[key_map[cname]]
        views.append(
            CameraObservation(
                depth_m=depth_m,
                target_mask=target_mask,
                ignore_mask=ignore_mask,
                intrinsics=tuple(float(x) for x in entry["intrinsics"]),
                cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
            )
        )
    return views


def capture_maniskill_views(
    env: Any,
    obs: dict[str, Any],
    target_seg_id: int,
    robot_seg_ids: set[int],
    rp_w: np.ndarray,
    rr_w: np.ndarray,
    *,
    camera_names: tuple[str, ...] = ("base_camera", "hand_camera"),
) -> list[CameraObservation]:
    """Capture metric depth (mm->m) & actor segmentation masks from ManiSkill3 cameras."""
    key_map = {
        "base_camera": "base_0_rgb",
        "hand_camera": "left_wrist_0_rgb",
    }
    rob_list = list(robot_seg_ids)
    views: list[CameraObservation] = []
    # Capture sensor data first to obtain exact width/height.
    raw_caps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname in camera_names:
        sensor = env.unwrapped._sensors[cname]
        sensor.capture()
        out = sensor.get_obs(rgb=False, depth=True, segmentation=True, position=False)
        d_m = (
            out["depth"][0, :, :, 0].detach().cpu().numpy().astype(np.float64) / 1000.0
        )
        seg = out["segmentation"][0, :, :, 0].detach().cpu().numpy()
        raw_caps[cname] = (d_m, seg)

    ref_d = next(iter(raw_caps.values()))[0]
    h, w = int(ref_d.shape[0]), int(ref_d.shape[1])
    cam_info = maniskill_env._get_ms_camera_info(
        obs, rp_w, rr_w, w, h, rotate_wrist_180=False
    )
    for cname in camera_names:
        d_m, seg = raw_caps[cname]
        target_mask = (seg == int(target_seg_id)) & (d_m > 0.02)
        ignore_mask = np.isin(seg, rob_list)
        entry = cam_info[key_map[cname]]
        views.append(
            CameraObservation(
                depth_m=d_m,
                target_mask=target_mask,
                ignore_mask=ignore_mask,
                intrinsics=tuple(float(x) for x in entry["intrinsics"]),
                cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
            )
        )
    return views


def _interp_pose_step(
    cur_p: np.ndarray,
    cur_r: np.ndarray,
    goal_p: np.ndarray,
    goal_r: np.ndarray,
    *,
    max_trans_m: float = 0.022,
    max_rot_rad: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one bounded SE(3) step toward ``(goal_p, goal_r)``."""
    dp = goal_p - cur_p
    d = float(np.linalg.norm(dp))
    next_p = cur_p + dp * (max_trans_m / d) if d > max_trans_m else goal_p.copy()
    ang = float(np.linalg.norm(Rotation.from_matrix(goal_r @ cur_r.T).as_rotvec()))
    if ang > max_rot_rad:
        frac = max_rot_rad / ang
        slerp = Slerp(
            [0.0, 1.0], Rotation.from_matrix(np.stack([cur_r, goal_r], axis=0))
        )
        next_r = slerp([frac]).as_matrix()[0]
    else:
        next_r = goal_r.copy()
    return next_p, next_r


def _hover_viewpoint_from_views(
    views: list[CameraObservation],
    *,
    cur_rot_base: np.ndarray,
    hover_clearance_m: float = 0.17,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute a safe top-down wrist-inspection pose above visible target points."""
    pts_list = []
    for v in views:
        pts, _, _, is_t, _ = backproject_depth_view(v)
        if np.any(is_t):
            pts_list.append(pts[is_t])
    if not pts_list:
        return None
    t_pts = np.concatenate(pts_list, axis=0)
    c_xy = np.median(t_pts[:, :2], axis=0)
    z_top = float(np.percentile(t_pts[:, 2], 95))
    # Keep hover pose well above visible target so wrist camera views full top/rim.
    hover_p = np.array(
        [float(c_xy[0]), float(c_xy[1]), z_top + hover_clearance_m], dtype=np.float64
    )
    hover_r = _build_ee_rot(
        np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), ref_rot=cur_rot_base
    )
    assert hover_r is not None
    return hover_p, hover_r


def _plan_with_optional_wrist_reobs(
    initial_views: list[CameraObservation],
    *,
    voxel_size_m: float,
    cur_ee_rot_base: np.ndarray,
    geom: GripperGeometry,
    move_and_capture_wrist_fn: Any,
    reobs_unknown_thresh: float = 0.55,
) -> tuple[PlanOutcome, dict[str, Any]]:
    """Plan at t=0; optionally execute 1 mid-approach wrist re-observation if infeasible/occluded."""
    grid0, s_tgt0, _ = build_visible_surface_grid(
        initial_views, voxel_size_m=voxel_size_m
    )
    out0 = plan_local_contact_grasp(
        grid0, s_tgt0, cur_ee_rot_base=cur_ee_rot_base, geom=geom
    )
    wrist_px_t0 = (
        int(initial_views[1].target_mask.sum()) if len(initial_views) > 1 else 0
    )
    ext_px_t0 = int(initial_views[0].target_mask.sum()) if len(initial_views) > 0 else 0

    diag: dict[str, Any] = {
        "ext_target_px_t0": ext_px_t0,
        "wrist_target_px_t0": wrist_px_t0,
        "feasible_at_t0": out0.best is not None,
        "t0_kind": out0.best.kind if out0.best else None,
        "t0_finger_unknown_frac": round(out0.best.finger_unknown_frac, 4)
        if out0.best
        else None,
        "used_wrist_reobs": False,
    }

    need_reobs = (out0.best is None) or (
        wrist_px_t0 < 40 and out0.best.finger_unknown_frac > reobs_unknown_thresh
    )
    if not need_reobs:
        return out0, diag

    hover = _hover_viewpoint_from_views(initial_views, cur_rot_base=cur_ee_rot_base)
    if hover is None:
        return out0, diag

    extra_wrist = move_and_capture_wrist_fn(hover[0], hover[1])
    if extra_wrist is None:
        return out0, diag

    diag["used_wrist_reobs"] = True
    diag["wrist_reobs_target_px"] = int(extra_wrist.target_mask.sum())
    merged_views = [*initial_views, extra_wrist]
    grid1, s_tgt1, _ = build_visible_surface_grid(
        merged_views, voxel_size_m=voxel_size_m
    )
    out1 = plan_local_contact_grasp(
        grid1, s_tgt1, cur_ee_rot_base=cur_ee_rot_base, geom=geom
    )
    if out1.best is not None:
        return out1, diag
    return out0, diag


def run_libero_surface_oracle_episode(
    case: dict[str, Any],
    *,
    camera_view: libero_env.LiberoCameraView = "native",
    robot_uid: libero_robotiq_gripper.LiberoRobotUid = libero_robotiq_gripper.LIBERO_ROBOTIQ_UID,
    voxel_size_m: float = 0.005,
    max_steps: int = 400,
) -> tuple[contract.EpisodeMetrics, dict[str, Any]]:
    """Run one LIBERO episode with visible-only (G, S) and local contact-pair controller."""
    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    geom = GripperGeometry(
        max_open_width_m=libero_env._max_open_width_for_libero(robot_uid) - 0.001
    )
    cont_grip = robot_uid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    max_open_w = libero_env._max_open_width_for_libero(robot_uid)
    target_name = case["target_object"]
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    plan_diag: dict[str, Any] = {}

    try:
        b = benchmark.get_benchmark_dict()[case["suite"]]()
        init_states = b.get_task_init_states(int(case["task_id"]))
        bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
        env = libero_env._make_libero_env(
            bddl_abs, robot_uid=robot_uid, camera_heights=360, camera_widths=640
        )
        obs = libero_env._reset_libero_episode(
            env,
            seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
            init_state=init_states[int(case["init_idx"])],
            robot_uid=robot_uid,
            camera_view=camera_view,
            settle_steps=10,
        )

        sim = env.env.sim
        base_bid = sim.model.body_name2id("robot0_base")
        base_pos_w = sim.data.body_xpos[base_bid].astype(np.float64).copy()
        base_rot_w = (
            sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64).copy()
        )

        distractor_names = case.get(
            "distractor_objects",
            [
                n
                for n in case["all_objects"]
                if n != target_name and "basket" not in n and "plate" not in n
            ],
        )
        left_gids, right_gids = libero_env._resolve_gripper_finger_geom_ids(env)
        target_gids = libero_env._resolve_object_geom_ids(env, target_name)
        robot_gids = _resolve_libero_robot_geom_ids(env)
        init_t_z = float(libero_env._get_libero_body_pos(env, target_name)[2])
        init_d_z = {
            n: float(libero_env._get_libero_body_pos(env, n)[2])
            for n in distractor_names
        }
        tracker = contract.LiftHoldTracker(
            initial_target_z=init_t_z,
            initial_distractor_z=init_d_z,
            control_freq_hz=20.0,
        )

        step = 0

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p = obs["robot0_eef_pos"].astype(np.float64)
                cur_r = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                nxt_p, nxt_r = _interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = libero_env._osc_pose_feedback_action(
                    cur_p,
                    cur_r,
                    nxt_p,
                    nxt_r,
                    grip_closed,
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
                step += 1
                p_now = obs["robot0_eef_pos"].astype(np.float64)
                t_now = libero_env._get_libero_body_pos(env, target_name)
                d_now = {
                    n: libero_env._get_libero_body_pos(env, n) for n in distractor_names
                }
                in_c = libero_env._check_libero_gripper_contact(
                    env, left_gids, right_gids, target_gids
                )
                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=in_c,
                ):
                    return True
                if pos_tol > 0.0 and float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                    r_now = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    ang = float(
                        np.linalg.norm(
                            Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                        )
                    )
                    if ang < np.deg2rad(15.0):
                        return False
            return False

        p0_w = obs["robot0_eef_pos"].astype(np.float64)
        r0_w = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
        r0_b = base_rot_w.T @ r0_w

        views_t0 = capture_libero_views(env, target_gids, robot_gids)

        def _reobs_wrist(
            hover_p_b: np.ndarray, hover_r_b: np.ndarray
        ) -> CameraObservation | None:
            hp_w = base_pos_w + base_rot_w @ hover_p_b
            hr_w = base_rot_w @ hover_r_b
            _step_to(hp_w, hr_w, 0.0, max_n=60, pos_tol=0.020)
            re_views = capture_libero_views(
                env, target_gids, robot_gids, camera_names=("robot0_eye_in_hand",)
            )
            return re_views[0]

        outcome, diag = _plan_with_optional_wrist_reobs(
            views_t0,
            voxel_size_m=voxel_size_m,
            cur_ee_rot_base=r0_b,
            geom=geom,
            move_and_capture_wrist_fn=_reobs_wrist,
        )
        plan_diag = {
            **diag,
            "voxel_size_m": voxel_size_m,
            "abstain": outcome.best is None,
            "abstain_reason": outcome.abstain_reason,
            "n_target_surfels": outcome.n_target_surfels,
            "n_obs_surfels": outcome.n_obs_surfels,
            "n_antipodal_raw": outcome.n_antipodal_raw,
            "n_thin_rim_raw": outcome.n_thin_rim_raw,
            "n_collision_rejected": outcome.n_collision_rejected,
            "n_feasible": outcome.n_feasible,
        }

        if outcome.best is not None:
            cand = outcome.best
            plan_diag.update(
                {
                    "selected_kind": cand.kind,
                    "selected_score": round(cand.score, 4),
                    "grasp_width_mm": round(cand.grasp_width_m * 1000.0, 2),
                    "open_width_mm": round(cand.open_width_m * 1000.0, 2),
                    "finger_unknown_frac": round(cand.finger_unknown_frac, 4),
                    "palm_unknown_frac": round(cand.palm_unknown_frac, 4),
                    "pocket_target_voxels": cand.pocket_target_voxels,
                }
            )
            g_pos_w = base_pos_w + base_rot_w @ cand.tcp_pos_base
            g_rot_w = base_rot_w @ cand.tcp_rot_base
            approach_w = g_rot_w[:, 2]
            pre_pos_w = g_pos_w - 0.095 * approach_w
            open_closedness = float(
                np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
            )

            # Phase 1: move safely above pregrasp height if starting lower, then align pregrasp.
            safe_z = max(float(pre_pos_w[2]), float(p0_w[2]) - 0.02)
            mid_pre = np.array([pre_pos_w[0], pre_pos_w[1], safe_z], dtype=np.float64)
            if not _step_to(mid_pre, g_rot_w, open_closedness, max_n=80, pos_tol=0.018):
                if not _step_to(
                    pre_pos_w, g_rot_w, open_closedness, max_n=50, pos_tol=0.015
                ):
                    # Phase 2: descend straight along approach axis to grasp pose.
                    if not _step_to(
                        g_pos_w, g_rot_w, open_closedness, max_n=70, pos_tol=0.012
                    ):
                        # Phase 3: close gripper firmly while holding grasp pose.
                        _step_to(g_pos_w, g_rot_w, 1.0, max_n=24, pos_tol=0.0)
                        # Phase 4: lift & hold.
                        lift_w = g_pos_w + np.array([0.0, 0.0, 0.18], dtype=np.float64)
                        _step_to(
                            lift_w,
                            g_rot_w,
                            1.0,
                            max_n=max(40, max_steps - step),
                            pos_tol=0.0,
                        )
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "target_object": target_name,
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "plan": plan_diag,
    }
    return metrics, meta


def run_maniskill_surface_oracle_episode(
    case: dict[str, Any],
    *,
    camera_view: maniskill_env.CameraView = "native",
    robot_uid: maniskill_env.RobotUid = "fr3_robotiq_2f85_wristcam",
    target_dz_cm: float = 0.0,
    voxel_size_m: float = 0.005,
    max_steps: int = 300,
) -> tuple[contract.EpisodeMetrics, dict[str, Any]]:
    """Run one ManiSkill3 episode with visible-only (G, S) and local contact-pair controller."""
    geom = GripperGeometry(max_open_width_m=0.085)
    max_open_w = 0.086
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    plan_diag: dict[str, Any] = {}

    try:
        env = maniskill_env._make_single_episode_env(
            case, camera_view=camera_view, robot_uid=robot_uid
        )
        if target_dz_cm != 0.0:
            stress_test.apply_maniskill_elevation(
                env, seed=int(case["seed"]), target_dz_cm=float(target_dz_cm)
            )
        else:
            env.reset(seed=int(case["seed"]))
        obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)

        target_actor = env.unwrapped.obj_actors[int(case["target_idx"])]
        target_seg_id = int(target_actor.per_scene_id[0].item())
        robot_seg_ids = {
            int(link.per_scene_id[0].item()) for link in env.unwrapped.agent.robot.links
        }
        init_t_z = float(target_actor.pose.p[0, 2].item())
        distractors = {
            f"obj_{j}": env.unwrapped.obj_actors[j]
            for j in range(len(env.unwrapped.obj_actors))
            if j != int(case["target_idx"])
        }
        init_d_z = {k: float(a.pose.p[0, 2].item()) for k, a in distractors.items()}
        tracker = contract.LiftHoldTracker(
            initial_target_z=init_t_z,
            initial_distractor_z=init_d_z,
            control_freq_hz=15.0,
        )

        step = 0

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p, cur_r, _, _, rp_w, rr_w = maniskill_env._get_ms_state(env)
                nxt_p, nxt_r = _interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = maniskill_env._world_pose_to_ms_action(
                    nxt_p, nxt_r, grip_closed, rp_w, rr_w
                )
                obs, _, _, _, _ = env.step(act)
                step += 1
                p_now, r_now, _, _, _, _ = maniskill_env._get_ms_state(env)
                t_now = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
                d_now = {
                    kd: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                    for kd, a in distractors.items()
                }
                in_c = maniskill_env._check_ms_finger_contact(env, target_actor)
                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=in_c,
                ):
                    return True
                if pos_tol > 0.0 and float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                    ang = float(
                        np.linalg.norm(
                            Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                        )
                    )
                    if ang < np.deg2rad(8.0):
                        return False
            return False

        p0_w, r0_w, _, _, rp_w, rr_w = maniskill_env._get_ms_state(env)
        r0_b = rr_w.T @ r0_w
        views_t0 = capture_maniskill_views(
            env, obs, target_seg_id, robot_seg_ids, rp_w, rr_w
        )

        def _reobs_wrist(
            hover_p_b: np.ndarray, hover_r_b: np.ndarray
        ) -> CameraObservation | None:
            hp_w = rp_w + rr_w @ hover_p_b
            hr_w = rr_w @ hover_r_b
            _step_to(hp_w, hr_w, 0.0, max_n=45, pos_tol=0.020)
            re_views = capture_maniskill_views(
                env,
                obs,
                target_seg_id,
                robot_seg_ids,
                rp_w,
                rr_w,
                camera_names=("hand_camera",),
            )
            return re_views[0]

        outcome, diag = _plan_with_optional_wrist_reobs(
            views_t0,
            voxel_size_m=voxel_size_m,
            cur_ee_rot_base=r0_b,
            geom=geom,
            move_and_capture_wrist_fn=_reobs_wrist,
        )
        plan_diag = {
            **diag,
            "voxel_size_m": voxel_size_m,
            "target_dz_cm": float(target_dz_cm),
            "abstain": outcome.best is None,
            "abstain_reason": outcome.abstain_reason,
            "n_target_surfels": outcome.n_target_surfels,
            "n_obs_surfels": outcome.n_obs_surfels,
            "n_antipodal_raw": outcome.n_antipodal_raw,
            "n_thin_rim_raw": outcome.n_thin_rim_raw,
            "n_collision_rejected": outcome.n_collision_rejected,
            "n_feasible": outcome.n_feasible,
        }

        if outcome.best is not None:
            cand = outcome.best
            plan_diag.update(
                {
                    "selected_kind": cand.kind,
                    "selected_score": round(cand.score, 4),
                    "grasp_width_mm": round(cand.grasp_width_m * 1000.0, 2),
                    "open_width_mm": round(cand.open_width_m * 1000.0, 2),
                    "finger_unknown_frac": round(cand.finger_unknown_frac, 4),
                    "palm_unknown_frac": round(cand.palm_unknown_frac, 4),
                    "pocket_target_voxels": cand.pocket_target_voxels,
                }
            )
            g_pos_w = rp_w + rr_w @ cand.tcp_pos_base
            g_rot_w = rr_w @ cand.tcp_rot_base
            approach_w = g_rot_w[:, 2]
            pre_pos_w = g_pos_w - 0.095 * approach_w
            open_closedness = float(
                np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
            )

            safe_z = max(float(pre_pos_w[2]), float(p0_w[2]) - 0.02)
            mid_pre = np.array([pre_pos_w[0], pre_pos_w[1], safe_z], dtype=np.float64)
            if not _step_to(mid_pre, g_rot_w, open_closedness, max_n=60, pos_tol=0.018):
                if not _step_to(
                    pre_pos_w, g_rot_w, open_closedness, max_n=40, pos_tol=0.015
                ):
                    if not _step_to(
                        g_pos_w, g_rot_w, open_closedness, max_n=55, pos_tol=0.012
                    ):
                        _step_to(g_pos_w, g_rot_w, 1.0, max_n=18, pos_tol=0.0)
                        lift_w = g_pos_w + np.array([0.0, 0.0, 0.17], dtype=np.float64)
                        _step_to(
                            lift_w,
                            g_rot_w,
                            1.0,
                            max_n=max(35, max_steps - step),
                            pos_tol=0.0,
                        )
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=15.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "target_object": case["objects"][int(case["target_idx"])]["name"],
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "target_dz_cm": float(target_dz_cm),
        "plan": plan_diag,
    }
    return metrics, meta


def summarize_probe_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate contact recall, abstain rate, strict success, and failure breakdown."""
    n = len(records)
    if n == 0:
        return {"trials": 0}
    ok = sum(bool(r["metrics"]["strict_success"]) for r in records)
    abstain = sum(bool(r["meta"]["plan"].get("abstain", False)) for r in records)
    runtime_errors = sum(
        r["metrics"].get("failure_bucket") == "sim_or_policy_error"
        or (
            not r["meta"]["plan"].get("abstain", False)
            and r["meta"]["plan"].get("selected_kind") is None
        )
        for r in records
    )
    feasible = sum(
        not r["meta"]["plan"].get("abstain", False)
        and r["meta"]["plan"].get("selected_kind") is not None
        for r in records
    )
    feasible_t0 = sum(
        bool(r["meta"]["plan"].get("feasible_at_t0", False)) for r in records
    )
    reobs = sum(bool(r["meta"]["plan"].get("used_wrist_reobs", False)) for r in records)
    kinds = Counter(
        r["meta"]["plan"].get("selected_kind")
        for r in records
        if not r["meta"]["plan"].get("abstain", False)
        and r["meta"]["plan"].get("selected_kind") is not None
    )
    buckets = Counter(
        "abstain_no_feasible_contact"
        if r["meta"]["plan"].get("abstain", False)
        else r["metrics"]["failure_bucket"]
        for r in records
    )
    details = Counter(
        r["meta"]["plan"].get("abstain_reason") or "abstain_no_feasible_contact"
        if r["meta"]["plan"].get("abstain", False)
        else r["metrics"]["failure_detail"]
        for r in records
    )
    f_unks = [
        float(r["meta"]["plan"]["finger_unknown_frac"])
        for r in records
        if r["meta"]["plan"].get("finger_unknown_frac") is not None
    ]
    ci = contract.wilson_ci(ok, n)
    return {
        "trials": n,
        "feasible_contact_count": feasible,
        "feasible_contact_recall": round(feasible / n, 4),
        "feasible_at_t0_rate": round(feasible_t0 / n, 4),
        "wrist_reobs_rate": round(reobs / n, 4),
        "abstain_count": abstain,
        "abstain_rate": round(abstain / n, 4),
        "runtime_error_count": runtime_errors,
        "strict_success": ok,
        "strict_success_rate": round(ok / n, 4),
        "success_given_feasible_rate": round(ok / feasible, 4) if feasible else None,
        "wilson_95_ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
        "selected_kind_counts": dict(kinds),
        "mean_finger_unknown_frac": round(float(np.mean(f_unks)), 4)
        if f_unks
        else None,
        "failure_buckets": dict(buckets),
        "failure_details": dict(details),
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run_condition(
    *,
    env_name: Literal["libero", "maniskill3"],
    panel_path: Path,
    suite: str,
    limit: int,
    camera_view: str,
    voxel_size_m: float,
    target_dz_cm: float,
    out_json: Path,
    robot_uid: str | None = None,
) -> dict[str, Any]:
    """Run one experimental condition and save per-case + summary JSON."""
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    sha = contract.verify_panel_digest(panel, expected_env=env_name)
    cases = [c for c in panel["cases"] if c["suite"] == suite][:limit]
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        if env_name == "libero":
            r_uid = robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            m, meta = run_libero_surface_oracle_episode(
                case,
                camera_view=camera_view,  # type: ignore[arg-type]
                robot_uid=r_uid,  # type: ignore[arg-type]
                voxel_size_m=voxel_size_m,
            )
        else:
            r_uid = robot_uid or "fr3_robotiq_2f85_wristcam"
            m, meta = run_maniskill_surface_oracle_episode(
                case,
                camera_view=camera_view,  # type: ignore[arg-type]
                robot_uid=r_uid,  # type: ignore[arg-type]
                target_dz_cm=target_dz_cm,
                voxel_size_m=voxel_size_m,
            )
        records.append({"meta": meta, "metrics": dataclasses.asdict(m)})
        p_info = meta["plan"]
        print(
            f"[{idx + 1:02d}/{len(cases):02d}] {case['case_id']} "
            f"({meta['target_object']}): ok={m.strict_success} "
            f"bucket={'abstain' if p_info.get('abstain') else m.failure_bucket} "
            f"kind={p_info.get('selected_kind')} reobs={p_info.get('used_wrist_reobs')} "
            f"unk={p_info.get('finger_unknown_frac')} lift={m.max_target_lift_m:.3f}m",
            flush=True,
        )

    rep = {
        "env": env_name,
        "panel_path": str(panel_path),
        "panel_sha256": sha,
        "suite": suite,
        "camera_view": camera_view,
        "voxel_size_m": float(voxel_size_m),
        "target_dz_cm": float(target_dz_cm),
        "robot_uid": robot_uid
        or (
            libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            if env_name == "libero"
            else "fr3_robotiq_2f85_wristcam"
        ),
        "summary": summarize_probe_records(records),
        "cases": records,
    }
    _save_json(out_json, rep)
    return rep


def main() -> int:
    """CLI entrypoint for visible-only (G, S) oracle probe."""
    ap = argparse.ArgumentParser(
        description="Visible-only (G, S) local contact-pair oracle probe"
    )
    ap.add_argument("--env", choices=("libero", "maniskill3"), required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--suite", type=str, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument(
        "--camera-view", choices=("native", "d18_aligned"), default="native"
    )
    ap.add_argument("--voxel-size-m", type=float, default=0.005)
    ap.add_argument("--target-dz-cm", type=float, default=0.0)
    ap.add_argument("--robot-uid", type=str, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    rep = run_condition(
        env_name=args.env,
        panel_path=args.panel,
        suite=args.suite,
        limit=args.limit,
        camera_view=args.camera_view,
        voxel_size_m=args.voxel_size_m,
        target_dz_cm=args.target_dz_cm,
        out_json=args.out_json,
        robot_uid=args.robot_uid,
    )
    print(json.dumps(rep["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
