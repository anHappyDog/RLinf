#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Zero-training scripted 3D-point & privileged OBB manipulation baseline.

Directly answers how much the learned 3D Action DiT contributes beyond a
non-learned geometric controller given the exact same ``t=0`` 3D anchor and
calibrated dual-view depth cloud (``vlm_point_scripted``) or simulator
ground-truth object pose / OBB minor axis (``privileged_scripted``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import (  # noqa: E402
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    robodojo_env,
    stress_test,
)
from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev  # noqa: E402
from evaluations.cross_sim import eval_three_module_closed_loop as e3m  # noqa: E402
from evaluations.cross_sim import geometry_3d_probe as g3d  # noqa: E402
from evaluations.cross_sim import vlm_point_query as vpq  # noqa: E402
from rlinf.models.embodiment.rope3d_vla import (  # noqa: E402
    PRIMITIVE_NAME_TO_ID,
    resolve_primitive_id,
)

SkillKind = Literal["pick", "pnp", "push"]
BaselineMode = Literal["vlm_point_scripted", "privileged_scripted"]

# Neutral top-down D18 TCP rotation in robot-base frame:
#   D18 +X (jaw opening) = -y_base, D18 +Y = -x_base, D18 +Z (pointing down) = -z_base.
D18_NEUTRAL_TOP_DOWN_ROT = contract.panda_rot_to_d18_rot(
    np.diag([1.0, -1.0, -1.0]).astype(np.float64)
)

_MJ_GEOM_MESH = 7
_PICK_SUITES = frozenset(
    {"pick_d16", "general_pickup", "single_cube", "multi_object_daily", "libero_object"}
)
_PNP_SUITES = frozenset(
    {"libero_spatial", "pnp_general", "stacking_blocks", "stack_cube"}
)
_PUSH_SUITES = frozenset({"push_to_target"})


@dataclass(frozen=True)
class ScriptedConfig:
    """Parameters for the finite-state D18 TCP scripted controller."""

    max_step_m: float = 0.025
    max_rot_step_rad: float = 0.25
    pre_grasp_z_m: float = 0.10
    grasp_z_offset_m: float = -0.005
    table_clearance_m: float = 0.010
    max_finger_depth_m: float = 0.055
    close_dwell_steps: int = 6
    open_dwell_steps: int = 6
    pick_lift_z_m: float = 0.16
    pnp_lift_z_m: float = 0.14
    place_above_z_m: float = 0.12
    place_z_offset_m: float = 0.04
    retreat_z_m: float = 0.10
    push_standoff_m: float = 0.08
    push_above_z_m: float = 0.10
    pos_tol_m: float = 0.018
    descend_pos_tol_m: float = 0.008
    rot_tol_rad: float = 0.15
    max_phase_steps: int = 40
    pca_radius_m: float = 0.05
    cluster_radius_m: float = 0.075
    cluster_link_m: float = 0.018
    max_recenter_m: float = 0.045
    rim_width_threshold_m: float = 0.075
    rim_top_band_m: float = 0.012
    rim_grasp_depth_m: float = 0.015
    pca_z_band_m: float = 0.06
    pca_min_points: int = 5
    pca_anisotropy_ratio: float = 1.5
    table_margin_m: float = 0.008


def resolve_scripted_skill(
    task_suite: str,
    *,
    env: str | None = None,
    libero_eval_mode: str = "pick",
    prompt: str | None = None,
) -> SkillKind:
    """Map environment and task suite to one of ``pick``, ``pnp``, or ``push``."""
    if env == "libero":
        return "pnp" if libero_eval_mode == "e2e" else "pick"
    low = str(task_suite).strip().lower()
    if low in _PUSH_SUITES:
        return "push"
    if low in _PNP_SUITES:
        return "pnp"
    if low in _PICK_SUITES:
        return "pick"
    if env == "robodojo":
        intent = robodojo_env.infer_robodojo_task_intent(low)
        pid = resolve_primitive_id(intent, prompt=prompt)
    else:
        pid = resolve_primitive_id(low, prompt=prompt)
    if pid == PRIMITIVE_NAME_TO_ID["push"]:
        return "push"
    if pid in (PRIMITIVE_NAME_TO_ID["place"], PRIMITIVE_NAME_TO_ID["stack"]):
        return "pnp"
    return "pick"


def _canonicalize_xy_axis(axis_xy: np.ndarray) -> np.ndarray | None:
    """Normalize a 2D axis and pick the sign closest to neutral D18 +X ``(0, -1)``."""
    v = np.asarray(axis_xy, dtype=np.float64).reshape(2)
    nrm = float(np.linalg.norm(v))
    if not math.isfinite(nrm) or nrm < 1e-8:
        return None
    u = v / nrm
    if u[1] > 0.0 or (abs(u[1]) < 1e-12 and u[0] < 0.0):
        u = -u
    return u


def d18_top_down_rot_for_minor_axis(minor_axis_xy: np.ndarray | None) -> np.ndarray:
    """Build top-down D18 rotation aligning jaw opening ``+X`` along ``minor_axis_xy``.

    Falls back to ``D18_NEUTRAL_TOP_DOWN_ROT`` when ``minor_axis_xy`` is None or
    degenerate. Wraps wrist yaw into ``[-pi/2, +pi/2]`` around neutral.
    """
    if minor_axis_xy is None:
        return D18_NEUTRAL_TOP_DOWN_ROT.copy()
    u = _canonicalize_xy_axis(minor_axis_xy)
    if u is None:
        return D18_NEUTRAL_TOP_DOWN_ROT.copy()
    x_ax = np.array([u[0], u[1], 0.0], dtype=np.float64)
    y_ax = np.array([u[1], -u[0], 0.0], dtype=np.float64)
    z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.column_stack((x_ax, y_ax, z_ax))


def encode_d18_targets_to_ee_local(
    target_d18_positions: np.ndarray,
    target_d18_rotations: np.ndarray,
    gripper_closedness: np.ndarray,
    *,
    anchor_d18_pos: np.ndarray,
    anchor_d18_rot: np.ndarray,
) -> np.ndarray:
    """Encode robot-base D18 TCP targets into D18 ``ee_local_delta_pose6d`` ``(H, 10)``."""
    p_a = np.asarray(anchor_d18_pos, dtype=np.float64).reshape(3)
    r_a = np.asarray(anchor_d18_rot, dtype=np.float64).reshape(3, 3)
    pos = np.asarray(target_d18_positions, dtype=np.float64).reshape(-1, 3)
    rots = np.asarray(target_d18_rotations, dtype=np.float64).reshape(-1, 3, 3)
    grip = np.asarray(gripper_closedness, dtype=np.float64).reshape(-1)
    h = int(pos.shape[0])
    dp_local = np.einsum("ji,hj->hi", r_a, pos - p_a[None, :])
    dr_local = np.einsum("ji,hjk->hik", r_a, rots)
    rot6d = np.concatenate((dr_local[:, :, 0], dr_local[:, :, 1]), axis=-1)
    out = np.empty((h, 10), dtype=np.float32)
    out[:, 0:3] = dp_local
    out[:, 3:9] = rot6d
    out[:, 9] = np.clip(grip, 0.0, 1.0)
    return out


def unproject_depth_cloud_base(
    depths: list[np.ndarray],
    frames: list[e3m.MultiModalFrame],
    *,
    drop_ext: bool = False,
    target_min_dim: int = 120,
    min_depth_m: float = 0.03,
    max_depth_m: float = 3.5,
) -> np.ndarray:
    """Unproject calibrated multi-view depth images into a robot-base 3D point cloud."""
    clouds: list[np.ndarray] = []
    for vi, (dm, fr) in enumerate(zip(depths, frames, strict=True)):
        if drop_ext and vi > 0:
            continue
        arr = np.asarray(dm, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0:
            continue
        h, w = int(arr.shape[0]), int(arr.shape[1])
        stride = max(1, min(h, w) // max(1, int(target_min_dim)))
        sub = arr[::stride, ::stride]
        ok = np.isfinite(sub) & (sub > min_depth_m) & (sub < max_depth_m)
        if not np.any(ok):
            continue
        us = np.arange(0, w, stride, dtype=np.float64) + 0.5
        vs = np.arange(0, h, stride, dtype=np.float64) + 0.5
        uu = np.broadcast_to(us[None, :], sub.shape)[ok]
        vv = np.broadcast_to(vs[:, None], sub.shape)[ok]
        zz = sub[ok]
        fx, fy, cx, cy = (float(x) for x in fr.intrinsics)
        pc = np.stack(((uu - cx) * zz / fx, (vv - cy) * zz / fy, zz), axis=-1)
        c2b = np.asarray(fr.cam2base_cv, dtype=np.float64)
        clouds.append(pc @ c2b[:3, :3].T + c2b[:3, 3])
    if not clouds:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(clouds, axis=0)


def estimate_table_z_from_cloud(
    points_base: np.ndarray,
    anchor_base: np.ndarray,
    *,
    inner_radius_m: float = 0.075,
    outer_radius_m: float = 0.24,
    default_z_m: float = 0.0,
) -> float:
    """Estimate local support-table Z height in robot-base frame around ``anchor_base``."""
    pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return float(default_z_m)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return float(default_z_m)
    anc = np.asarray(anchor_base, dtype=np.float64).reshape(3)
    d_xy = np.linalg.norm(pts[:, :2] - anc[:2], axis=1)
    ann = pts[
        (d_xy >= inner_radius_m)
        & (d_xy <= outer_radius_m)
        & (pts[:, 2] <= anc[2] + 0.02)
    ]
    if ann.shape[0] >= 10:
        return float(np.percentile(ann[:, 2], 15))
    near = pts[d_xy <= outer_radius_m]
    if near.shape[0] >= 10:
        return float(np.percentile(near[:, 2], 10))
    return float(default_z_m)


def _pca_minor_axis_xy_from_points(
    xy: np.ndarray,
    *,
    min_points: int = 5,
    anisotropy_ratio: float = 1.5,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Run 2D XY PCA and return canonicalized minor axis or None if sparse/isotropic."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    n = int(pts.shape[0])
    if n < min_points:
        return None, {"status": "too_few_points", "n_points": n, "eig_ratio": None}
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lam_min = float(max(eigvals[0], 0.0))
    lam_max = float(max(eigvals[1], 0.0))
    if lam_max <= 1e-8:
        return None, {"status": "degenerate", "n_points": n, "eig_ratio": 1.0}
    ratio = float("inf") if lam_min <= 1e-12 else lam_max / lam_min
    if ratio < anisotropy_ratio:
        return None, {
            "status": "isotropic",
            "n_points": n,
            "eig_ratio": round(ratio, 3),
        }
    minor = _canonicalize_xy_axis(eigvecs[:, 0])
    return minor, {
        "status": "aligned" if minor is not None else "degenerate",
        "n_points": n,
        "eig_ratio": round(ratio, 3) if math.isfinite(ratio) else None,
    }


def _extract_seeded_xy_component(
    pts: np.ndarray,
    seed_xy: np.ndarray,
    *,
    link_m: float = 0.015,
    seed_radius_m: float = 0.025,
    max_pts: int = 400,
) -> np.ndarray:
    """Keep only the XY connected component seeded around ``seed_xy``."""
    n = int(pts.shape[0])
    if n <= 1:
        return pts
    work = pts
    if n > max_pts:
        idx = np.linspace(0, n - 1, max_pts).round().astype(np.int64)
        work = pts[idx]
    d_seed = np.linalg.norm(work[:, :2] - seed_xy[None, :], axis=1)
    visited = d_seed <= seed_radius_m
    if not np.any(visited):
        k = min(8, int(work.shape[0]))
        nearest = np.argsort(d_seed)[:k]
        visited[nearest] = True
    else:
        # If the inner seed sits in a lower hollow surrounded (>=3 quadrants) by an
        # elevated rim, include the surrounding upper rim in the connected component.
        z_hi = float(np.percentile(work[:, 2], 98))
        if float(work[visited, 2].max()) <= z_hi - 0.015:
            rim_mask = (work[:, 2] >= z_hi - 0.015) & (d_seed <= 0.068)
            rel = work[rim_mask, :2] - seed_xy[None, :]
            quads = (
                int(np.any((rel[:, 0] > 0) & (rel[:, 1] > 0)))
                + int(np.any((rel[:, 0] > 0) & (rel[:, 1] <= 0)))
                + int(np.any((rel[:, 0] <= 0) & (rel[:, 1] > 0)))
                + int(np.any((rel[:, 0] <= 0) & (rel[:, 1] <= 0)))
            )
            if quads >= 3:
                visited |= rim_mask
    xy = work[:, :2]
    d2_mat = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    adj = d2_mat <= (link_m * link_m)
    frontier = visited.copy()
    while np.any(frontier):
        nxt = np.any(adj[frontier], axis=0) & (~visited)
        visited |= nxt
        frontier = nxt
    return work[visited]


def _oriented_xy_spans(xy: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return ``(span_min, span_max, minor_eigvec)`` from oriented 2D PCA bounding box."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(max(pts.shape[0], 1))
    _, eigvecs = np.linalg.eigh(cov)
    v_min, v_max = eigvecs[:, 0], eigvecs[:, 1]
    p_min = centered @ v_min
    p_max = centered @ v_max
    if pts.shape[0] >= 20:
        s_min = float(np.percentile(p_min, 98) - np.percentile(p_min, 2))
        s_max = float(np.percentile(p_max, 98) - np.percentile(p_max, 2))
    else:
        s_min = float(p_min.max() - p_min.min())
        s_max = float(p_max.max() - p_max.min())
    return s_min, s_max, v_min


def _detect_rim_grasp(
    obj_pts: np.ndarray,
    xy_center: np.ndarray,
    table_z_m: float,
    cfg: ScriptedConfig,
) -> tuple[np.ndarray, float, np.ndarray, dict[str, Any]] | None:
    """Detect wide or hollow objects and compute a radial upper-rim grasp pose."""
    if obj_pts.shape[0] < cfg.pca_min_points:
        return None
    span_min, span_max, _ = _oriented_xy_spans(obj_pts[:, :2])
    z_max = float(
        np.percentile(obj_pts[:, 2], 98)
        if obj_pts.shape[0] >= 20
        else obj_pts[:, 2].max()
    )
    rim_pts = obj_pts[obj_pts[:, 2] >= z_max - cfg.rim_top_band_m]
    if rim_pts.shape[0] < 3:
        rim_pts = obj_pts[obj_pts[:, 2] >= z_max - 0.020]
    if rim_pts.shape[0] < 3:
        return None

    is_wide = span_min > cfg.rim_width_threshold_m
    is_hollow = False
    if not is_wide and span_min >= 0.055 and rim_pts.shape[0] >= 8:
        d_rim = np.linalg.norm(rim_pts[:, :2] - xy_center[None, :], axis=1)
        d_all = np.linalg.norm(obj_pts[:, :2] - xy_center[None, :], axis=1)
        inner_rim = int(np.sum(d_rim <= 0.020))
        inner_all = obj_pts[d_all <= 0.020]
        if float(np.median(d_rim)) >= 0.025 and inner_rim < 2:
            if (
                inner_all.shape[0] >= 3
                and float(np.percentile(inner_all[:, 2], 75)) <= z_max - 0.015
            ):
                is_hollow = True
            elif inner_all.shape[0] == 0:
                rel = rim_pts[:, :2] - xy_center[None, :]
                quads = (
                    (np.any((rel[:, 0] > 0) & (rel[:, 1] > 0)))
                    + (np.any((rel[:, 0] > 0) & (rel[:, 1] <= 0)))
                    + (np.any((rel[:, 0] <= 0) & (rel[:, 1] > 0)))
                    + (np.any((rel[:, 0] <= 0) & (rel[:, 1] <= 0)))
                )
                is_hollow = int(quads) >= 3

    if not (is_wide or is_hollow):
        return None

    # Pick the upper-rim cluster closest to robot base (-X_base / nearest origin) for clean reach.
    dist_base = np.linalg.norm(rim_pts[:, :2], axis=1)
    k_pick = max(1, min(5, int(rim_pts.shape[0] // 4) or 1))
    near_idx = np.argsort(dist_base)[:k_pick]
    rim_xy = rim_pts[near_idx, :2].mean(axis=0)
    z_rim = float(np.median(rim_pts[near_idx, 2]))
    z_grasp = float(
        max(z_rim - cfg.rim_grasp_depth_m, table_z_m + cfg.table_clearance_m)
    )
    radial = rim_xy - xy_center
    radial_axis = _canonicalize_xy_axis(radial)
    return (
        rim_xy,
        z_grasp,
        radial_axis if radial_axis is not None else np.array([0.0, -1.0]),
        {
            "status": "rim_wide" if is_wide else "rim_hollow",
            "n_points": int(obj_pts.shape[0]),
            "span_min_m": round(span_min, 4),
            "span_max_m": round(span_max, 4),
            "z_rim_m": round(z_rim, 4),
            "grasp_z_m": round(z_grasp, 4),
            "table_z_m": round(table_z_m, 4),
        },
    )


def analyze_object_grasp_geometry(
    obj_pts_base: np.ndarray,
    anchor_base: np.ndarray,
    table_z_m: float,
    *,
    cfg: ScriptedConfig | None = None,
    clamp_recenter: bool = True,
) -> dict[str, Any]:
    """Compute grasp XY, grasp Z, top Z, and D18 jaw axis from an object point cluster.

    Handles both standard solid objects (center XY + vertical midpoint Z + 2D PCA minor
    axis) and wide/hollow objects (radial upper-rim grasp) with zero object-name rules.
    """
    c = cfg or ScriptedConfig()
    anc = np.asarray(anchor_base, dtype=np.float64).reshape(3)
    pts = np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < c.pca_min_points:
        z_fb = float(max(anc[2] + c.grasp_z_offset_m, table_z_m + c.table_clearance_m))
        return {
            "grasp_xy": anc[:2].copy(),
            "grasp_offset_xy": np.zeros(2, dtype=np.float64),
            "grasp_z_m": z_fb,
            "z_top_m": float(anc[2]),
            "minor_axis_xy": None,
            "diag": {
                "status": "too_few_points",
                "n_points": int(pts.shape[0]),
                "table_z_m": round(float(table_z_m), 4),
            },
        }

    xy_center = 0.5 * (pts[:, :2].min(axis=0) + pts[:, :2].max(axis=0))
    if clamp_recenter:
        shift = xy_center - anc[:2]
        shift_n = float(np.linalg.norm(shift))
        if shift_n > c.max_recenter_m:
            xy_center = anc[:2] + shift * (c.max_recenter_m / shift_n)

    z_top = float(
        np.percentile(pts[:, 2], 95) if pts.shape[0] >= 10 else pts[:, 2].max()
    )
    rim_res = _detect_rim_grasp(pts, xy_center, table_z_m, c)
    if rim_res is not None:
        rim_xy, z_grasp, radial_ax, rim_diag = rim_res
        return {
            "grasp_xy": rim_xy,
            "grasp_offset_xy": (rim_xy - xy_center).copy(),
            "grasp_z_m": z_grasp,
            "z_top_m": z_top,
            "minor_axis_xy": radial_ax,
            "diag": rim_diag,
        }

    z_mid = 0.5 * (float(table_z_m) + z_top) + c.grasp_z_offset_m
    z_palm = z_top - c.max_finger_depth_m
    z_grasp = float(max(z_mid, z_palm, float(table_z_m) + c.table_clearance_m))
    minor, diag = _pca_minor_axis_xy_from_points(
        pts[:, :2],
        min_points=c.pca_min_points,
        anisotropy_ratio=c.pca_anisotropy_ratio,
    )
    diag["z_top_m"] = round(z_top, 4)
    diag["grasp_z_m"] = round(z_grasp, 4)
    diag["table_z_m"] = round(float(table_z_m), 4)
    return {
        "grasp_xy": xy_center,
        "grasp_offset_xy": np.zeros(2, dtype=np.float64),
        "grasp_z_m": z_grasp,
        "z_top_m": z_top,
        "minor_axis_xy": minor,
        "diag": diag,
    }


def estimate_local_grasp_from_cloud(
    points_base: np.ndarray,
    anchor_base: np.ndarray,
    *,
    cfg: ScriptedConfig | None = None,
    table_z_m: float | None = None,
    ee_z_m: float | None = None,
) -> dict[str, Any]:
    """Extract the local above-table object cluster around ``anchor_base`` and analyze it."""
    c = cfg or ScriptedConfig()
    pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    anc = np.asarray(anchor_base, dtype=np.float64).reshape(3)
    est_tz = (
        float(table_z_m)
        if table_z_m is not None
        else estimate_table_z_from_cloud(pts, anc)
    )
    if pts.shape[0] < c.pca_min_points:
        return analyze_object_grasp_geometry(
            pts, anc, est_tz, cfg=c, clamp_recenter=True
        )

    d_xy = np.linalg.norm(pts[:, :2] - anc[:2], axis=1)
    z_hi = anc[2] + 0.08
    if ee_z_m is not None and float(ee_z_m) > anc[2] + 0.05:
        z_hi = min(z_hi, float(ee_z_m) - 0.03)
    z_lo = max(est_tz + c.table_margin_m, anc[2] - 0.12)
    above = pts[
        (d_xy <= c.cluster_radius_m) & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    ]
    if above.shape[0] < c.pca_min_points:
        above = pts[
            (d_xy <= c.pca_radius_m)
            & (np.abs(pts[:, 2] - anc[2]) <= c.pca_z_band_m)
            & (pts[:, 2] <= z_hi)
        ]
    if above.shape[0] >= c.pca_min_points:
        above = _extract_seeded_xy_component(above, anc[:2], link_m=c.cluster_link_m)
    res = analyze_object_grasp_geometry(above, anc, est_tz, cfg=c, clamp_recenter=True)
    res["table_z_m"] = est_tz
    return res


def estimate_local_minor_axis_xy(
    points_base: np.ndarray,
    anchor_base: np.ndarray,
    *,
    radius_m: float = 0.05,
    z_band_m: float = 0.06,
    min_points: int = 5,
    anisotropy_ratio: float = 1.5,
    table_z_m: float | None = None,
    table_margin_m: float = 0.008,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Estimate object minor principal XY axis via 2D PCA in a local neighborhood."""
    pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < min_points:
        return None, {
            "status": "too_few_points",
            "n_points": int(pts.shape[0]),
            "eig_ratio": None,
            "table_z_m": table_z_m,
        }
    anc = np.asarray(anchor_base, dtype=np.float64).reshape(3)
    d_xy = np.linalg.norm(pts[:, :2] - anc[:2], axis=1)
    local = pts[(d_xy <= radius_m) & (np.abs(pts[:, 2] - anc[2]) <= z_band_m)]

    est_tz = table_z_m
    if est_tz is None:
        ann = pts[(d_xy > radius_m) & (d_xy <= 0.18) & (pts[:, 2] <= anc[2] + 0.02)]
        if ann.shape[0] >= 10:
            est_tz = float(np.percentile(ann[:, 2], 15))
    if est_tz is not None and anc[2] > est_tz + table_margin_m:
        above = local[local[:, 2] >= est_tz + table_margin_m]
        if above.shape[0] >= min_points:
            local = above

    minor, diag = _pca_minor_axis_xy_from_points(
        local[:, :2], min_points=min_points, anisotropy_ratio=anisotropy_ratio
    )
    diag["table_z_m"] = round(float(est_tz), 4) if est_tz is not None else None
    return minor, diag


def obb_minor_axis_xy_from_pose(
    rot_base: np.ndarray,
    dims_xyz: np.ndarray | list[float] | None,
    *,
    anisotropy_ratio: float = 1.5,
) -> np.ndarray | None:
    """Compute exact 2D XY minor principal axis of an oriented 3D bounding box."""
    if dims_xyz is None:
        return None
    dims = np.asarray(dims_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(dims)) or np.any(dims <= 0.0):
        return None
    rot = np.asarray(rot_base, dtype=np.float64).reshape(3, 3)
    signs = np.array(
        [
            [sx, sy, sz]
            for sx in (-0.5, 0.5)
            for sy in (-0.5, 0.5)
            for sz in (-0.5, 0.5)
        ],
        dtype=np.float64,
    )
    corners_xy = ((signs * dims[None, :]) @ rot.T)[:, :2]
    minor, _ = _pca_minor_axis_xy_from_points(
        corners_xy, min_points=4, anisotropy_ratio=anisotropy_ratio
    )
    return minor


def _step_pose_towards(
    cur_p: np.ndarray,
    cur_r: np.ndarray,
    goal_p: np.ndarray,
    goal_r: np.ndarray,
    *,
    max_step_m: float,
    max_rot_step_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    rem = goal_p - cur_p
    dist = float(np.linalg.norm(rem))
    next_p = cur_p + rem * (max_step_m / dist) if dist > max_step_m else goal_p.copy()
    rotvec = Rotation.from_matrix(cur_r.T @ goal_r).as_rotvec()
    ang = float(np.linalg.norm(rotvec))
    if ang > max_rot_step_rad:
        next_r = (
            cur_r @ Rotation.from_rotvec(rotvec * (max_rot_step_rad / ang)).as_matrix()
        )
    else:
        next_r = goal_r.copy()
    return next_p, next_r


def _rot_err_rad(r_cur: np.ndarray, r_tgt: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(r_cur.T @ r_tgt).as_rotvec()))


class ScriptedTrajectoryController:
    """Finite-state top-down D18 TCP controller for Pick, PnP/Stack, and Push."""

    def __init__(self, cfg: ScriptedConfig | None = None) -> None:
        self.cfg = cfg or ScriptedConfig()
        self.skill: SkillKind = "pick"
        self.raw_anchor_0: np.ndarray | None = None
        self.anchor_0: np.ndarray | None = None
        self.anchor_1: np.ndarray | None = None
        self.table_z_m: float = 0.0
        self._grasp_offset_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._grasp_z_override: float | None = None
        self._z_top_m: float | None = None
        self.grasp_rot: np.ndarray = D18_NEUTRAL_TOP_DOWN_ROT.copy()
        self.phase: str = "idle"
        self.phase_steps: int = 0
        self.dwell_elapsed: int = 0
        self.orientation_locked: bool = False
        self.pca_diag: dict[str, Any] = {}
        self._last_measured_p: np.ndarray | None = None
        self._stall_chunks: int = 0

    def reset(
        self,
        *,
        skill: SkillKind,
        anchor_0: np.ndarray | None,
        anchor_1: np.ndarray | None = None,
        minor_axis_xy: np.ndarray | None = None,
        table_z_m: float = 0.0,
        grasp_xy: np.ndarray | None = None,
        grasp_offset_xy: np.ndarray | None = None,
        grasp_z_m: float | None = None,
        z_top_m: float | None = None,
        pca_diag: dict[str, Any] | None = None,
    ) -> None:
        """Initialize episode targets, orientation, and starting FSM state."""
        self.skill = skill
        self.raw_anchor_0 = (
            np.asarray(anchor_0, dtype=np.float64).reshape(3).copy()
            if anchor_0 is not None
            else None
        )
        if self.raw_anchor_0 is not None:
            a0 = self.raw_anchor_0.copy()
            if grasp_xy is not None:
                a0[:2] = np.asarray(grasp_xy, dtype=np.float64).reshape(2)
            self.anchor_0 = a0
        else:
            self.anchor_0 = None
        self.anchor_1 = (
            np.asarray(anchor_1, dtype=np.float64).reshape(3).copy()
            if anchor_1 is not None
            else None
        )
        self.table_z_m = float(table_z_m)
        self._grasp_offset_xy = (
            np.asarray(grasp_offset_xy, dtype=np.float64).reshape(2).copy()
            if grasp_offset_xy is not None
            else np.zeros(2, dtype=np.float64)
        )
        self._grasp_z_override = float(grasp_z_m) if grasp_z_m is not None else None
        self._z_top_m = float(z_top_m) if z_top_m is not None else None
        self.pca_diag = dict(pca_diag or {})
        self.phase_steps = 0
        self.dwell_elapsed = 0
        self.orientation_locked = False
        self._last_measured_p = None
        self._stall_chunks = 0
        if self.anchor_0 is None:
            self.grasp_rot = D18_NEUTRAL_TOP_DOWN_ROT.copy()
            self.phase = "hold_missing_anchor"
            return
        if self.skill == "push":
            push_dir = self._push_dir_xy()
            perp = np.array([-push_dir[1], push_dir[0]], dtype=np.float64)
            self.grasp_rot = d18_top_down_rot_for_minor_axis(perp)
            self.orientation_locked = True
            self.phase = "pre_push"
        else:
            self.grasp_rot = d18_top_down_rot_for_minor_axis(minor_axis_xy)
            self.phase = "pre_grasp"

    def update_grasp_target(
        self,
        *,
        grasp_xy: np.ndarray | None = None,
        grasp_offset_xy: np.ndarray | None = None,
        grasp_z_m: float | None = None,
        z_top_m: float | None = None,
        minor_axis_xy: np.ndarray | None = None,
        table_z_m: float | None = None,
        pca_diag: dict[str, Any] | None = None,
    ) -> None:
        """Refine grasp XY, Z, and yaw during ``pre_grasp`` before locking for descent."""
        if (
            self.orientation_locked
            or self.phase != "pre_grasp"
            or self.anchor_0 is None
        ):
            return
        if table_z_m is not None:
            self.table_z_m = float(table_z_m)
        if grasp_xy is not None:
            self.anchor_0[:2] = np.asarray(grasp_xy, dtype=np.float64).reshape(2)
        if grasp_offset_xy is not None:
            self._grasp_offset_xy = (
                np.asarray(grasp_offset_xy, dtype=np.float64).reshape(2).copy()
            )
        if grasp_z_m is not None:
            self._grasp_z_override = float(grasp_z_m)
        if z_top_m is not None:
            self._z_top_m = float(z_top_m)
        self.grasp_rot = d18_top_down_rot_for_minor_axis(minor_axis_xy)
        if pca_diag is not None:
            self.pca_diag = dict(pca_diag)

    def maybe_update_orientation(
        self, minor_axis_xy: np.ndarray | None, pca_diag: dict[str, Any]
    ) -> None:
        """Refine top-down grasp yaw during pre-grasp before descending."""
        if self.orientation_locked or self.phase != "pre_grasp":
            return
        if minor_axis_xy is not None:
            self.grasp_rot = d18_top_down_rot_for_minor_axis(minor_axis_xy)
            self.pca_diag = dict(pca_diag)

    def _push_dir_xy(self) -> np.ndarray:
        assert self.anchor_0 is not None
        if self.anchor_1 is None:
            return np.array([1.0, 0.0], dtype=np.float64)
        d = self.anchor_1[:2] - self.anchor_0[:2]
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

    @property
    def grasp_z_m(self) -> float:
        """Clamped grasp height above the support surface."""
        assert self.anchor_0 is not None
        raw_z = (
            self._grasp_z_override
            if self._grasp_z_override is not None
            else (self.anchor_0[2] + self.cfg.grasp_z_offset_m)
        )
        return float(max(raw_z, self.table_z_m + self.cfg.table_clearance_m))

    def _phase_target(self, phase: str) -> tuple[np.ndarray, np.ndarray, float]:
        assert self.anchor_0 is not None
        c = self.cfg
        z_g = self.grasp_z_m
        z_ref_top = (
            self._z_top_m if self._z_top_m is not None else float(self.anchor_0[2])
        )
        if phase == "pre_grasp":
            z_pre = max(z_ref_top + c.pre_grasp_z_m, z_g + 0.08)
            return (
                np.array([self.anchor_0[0], self.anchor_0[1], z_pre]),
                self.grasp_rot,
                0.0,
            )
        if phase == "descend":
            return (
                np.array([self.anchor_0[0], self.anchor_0[1], z_g]),
                self.grasp_rot,
                0.0,
            )
        if phase == "close":
            return (
                np.array([self.anchor_0[0], self.anchor_0[1], z_g]),
                self.grasp_rot,
                1.0,
            )
        if phase == "lift":
            dz = (
                c.pnp_lift_z_m
                if (self.skill == "pnp" and self.anchor_1 is not None)
                else c.pick_lift_z_m
            )
            return (
                np.array([self.anchor_0[0], self.anchor_0[1], z_g + dz]),
                self.grasp_rot,
                1.0,
            )
        if phase == "move_above_dest":
            assert self.anchor_1 is not None
            place_xy = self.anchor_1[:2] + self._grasp_offset_xy
            z_pl = max(
                self.anchor_1[2] + c.place_z_offset_m,
                self.table_z_m + c.table_clearance_m,
            )
            z_ab = max(self.anchor_1[2] + c.place_above_z_m, z_pl + 0.08)
            return (
                np.array([place_xy[0], place_xy[1], z_ab]),
                self.grasp_rot,
                1.0,
            )
        if phase == "descend_dest":
            assert self.anchor_1 is not None
            place_xy = self.anchor_1[:2] + self._grasp_offset_xy
            z_pl = max(
                self.anchor_1[2] + c.place_z_offset_m,
                self.table_z_m + c.table_clearance_m,
            )
            return (
                np.array([place_xy[0], place_xy[1], z_pl]),
                self.grasp_rot,
                1.0,
            )
        if phase == "open":
            assert self.anchor_1 is not None
            place_xy = self.anchor_1[:2] + self._grasp_offset_xy
            z_pl = max(
                self.anchor_1[2] + c.place_z_offset_m,
                self.table_z_m + c.table_clearance_m,
            )
            return (
                np.array([place_xy[0], place_xy[1], z_pl]),
                self.grasp_rot,
                0.0,
            )
        if phase == "retreat":
            assert self.anchor_1 is not None
            place_xy = self.anchor_1[:2] + self._grasp_offset_xy
            z_pl = max(
                self.anchor_1[2] + c.place_z_offset_m,
                self.table_z_m + c.table_clearance_m,
            )
            return (
                np.array([place_xy[0], place_xy[1], z_pl + c.retreat_z_m]),
                self.grasp_rot,
                0.0,
            )
        if phase == "pre_push":
            p_dir = self._push_dir_xy()
            xy = self.anchor_0[:2] - c.push_standoff_m * p_dir
            z_ab = max(z_ref_top + c.push_above_z_m, z_g + 0.06)
            return np.array([xy[0], xy[1], z_ab]), self.grasp_rot, 0.0
        if phase == "descend_push":
            p_dir = self._push_dir_xy()
            xy = self.anchor_0[:2] - c.push_standoff_m * p_dir
            return np.array([xy[0], xy[1], z_g]), self.grasp_rot, 0.0
        if phase == "close_push":
            p_dir = self._push_dir_xy()
            xy = self.anchor_0[:2] - c.push_standoff_m * p_dir
            return np.array([xy[0], xy[1], z_g]), self.grasp_rot, 1.0
        if phase == "push":
            end_xy = (
                self.anchor_1[:2]
                if self.anchor_1 is not None
                else (self.anchor_0[:2] + 0.12 * self._push_dir_xy())
            )
            return np.array([end_xy[0], end_xy[1], z_g]), self.grasp_rot, 1.0
        raise ValueError(f"Unknown scripted phase: {phase!r}")

    def _next_phase(self, phase: str) -> str | None:
        if phase == "pre_grasp":
            return "descend"
        if phase == "descend":
            return "close"
        if phase == "close":
            return "lift"
        if phase == "lift":
            return (
                "move_above_dest"
                if (self.skill == "pnp" and self.anchor_1 is not None)
                else None
            )
        if phase == "move_above_dest":
            return "descend_dest"
        if phase == "descend_dest":
            return "open"
        if phase == "open":
            return "retreat"
        if phase == "pre_push":
            return "descend_push"
        if phase == "descend_push":
            return "close_push"
        if phase == "close_push":
            return "push"
        return None

    def _dwell_limit(self, phase: str) -> int:
        if phase in ("close", "close_push"):
            return int(self.cfg.close_dwell_steps)
        if phase == "open":
            return int(self.cfg.open_dwell_steps)
        return 0

    def _advance_motion_phase_if_reached(
        self, cur_p: np.ndarray, cur_r: np.ndarray
    ) -> None:
        if self.anchor_0 is None or self._dwell_limit(self.phase) > 0:
            return
        nxt = self._next_phase(self.phase)
        if nxt is None:
            return
        goal_p, goal_r, _ = self._phase_target(self.phase)
        pos_err = float(np.linalg.norm(cur_p - goal_p))
        rot_err = _rot_err_rad(cur_r, goal_r)
        if (
            self._last_measured_p is not None
            and float(np.linalg.norm(cur_p - self._last_measured_p)) < 0.002
        ):
            self._stall_chunks += 1
        else:
            self._stall_chunks = 0
        is_descend = self.phase in ("descend", "descend_dest", "descend_push")
        tol_m = self.cfg.descend_pos_tol_m if is_descend else self.cfg.pos_tol_m
        reached = pos_err <= tol_m and (
            self.phase != "pre_grasp" or rot_err <= self.cfg.rot_tol_rad
        )
        stalled_near = is_descend and self._stall_chunks >= 2 and pos_err <= 0.04
        timed_out = self.phase_steps >= self.cfg.max_phase_steps
        if reached or stalled_near or timed_out:
            if self.phase == "pre_grasp":
                self.orientation_locked = True
            self.phase = nxt
            self.phase_steps = 0
            self.dwell_elapsed = 0
            self._stall_chunks = 0

    def step_chunk(
        self,
        cur_p: np.ndarray,
        cur_r: np.ndarray,
        *,
        chunk_horizon: int = 8,
        exec_horizon: int = 4,
    ) -> np.ndarray:
        """Emit one ``(chunk_horizon, 10)`` D18 ``ee_local_delta_pose6d`` action chunk."""
        p0 = np.asarray(cur_p, dtype=np.float64).reshape(3)
        r0 = np.asarray(cur_r, dtype=np.float64).reshape(3, 3)
        h = max(1, int(chunk_horizon))
        eh = max(1, min(int(exec_horizon), h))
        if self.anchor_0 is None:
            pts = np.repeat(p0[None, :], h, axis=0)
            rots = np.repeat(r0[None, :, :], h, axis=0)
            grips = np.zeros((h,), dtype=np.float64)
            return encode_d18_targets_to_ee_local(
                pts, rots, grips, anchor_d18_pos=p0, anchor_d18_rot=r0
            )

        self._advance_motion_phase_if_reached(p0, r0)
        self._last_measured_p = p0.copy()

        sim_p, sim_r = p0.copy(), r0.copy()
        sim_phase = self.phase
        sim_dwell = self.dwell_elapsed
        pts_out = np.empty((h, 3), dtype=np.float64)
        rots_out = np.empty((h, 3, 3), dtype=np.float64)
        grips_out = np.empty((h,), dtype=np.float64)

        for k in range(h):
            dwell_lim = self._dwell_limit(sim_phase)
            if dwell_lim > 0 and sim_dwell >= dwell_lim:
                nxt = self._next_phase(sim_phase)
                if nxt is not None:
                    sim_phase = nxt
                    sim_dwell = 0
                    dwell_lim = self._dwell_limit(sim_phase)
            goal_p, goal_r, grip_c = self._phase_target(sim_phase)
            sim_p, sim_r = _step_pose_towards(
                sim_p,
                sim_r,
                goal_p,
                goal_r,
                max_step_m=self.cfg.max_step_m,
                max_rot_step_rad=self.cfg.max_rot_step_rad,
            )
            pts_out[k] = sim_p
            rots_out[k] = sim_r
            grips_out[k] = grip_c
            if dwell_lim > 0:
                sim_dwell += 1

        # Advance persistent counters for the exec_horizon steps that will execute.
        dwell_lim0 = self._dwell_limit(self.phase)
        if dwell_lim0 > 0:
            self.dwell_elapsed += eh
            if self.dwell_elapsed >= dwell_lim0:
                nxt = self._next_phase(self.phase)
                if nxt is not None:
                    rem_after = self.dwell_elapsed - dwell_lim0
                    self.phase = nxt
                    self.phase_steps = rem_after
                    self.dwell_elapsed = 0
                    self._stall_chunks = 0
        else:
            self.phase_steps += eh

        return encode_d18_targets_to_ee_local(
            pts_out, rots_out, grips_out, anchor_d18_pos=p0, anchor_d18_rot=r0
        )


def _extract_privileged_maniskill(
    env: Any,
    case: dict[str, Any],
    ta: Any,
    tb: Any | None,
    rpw: np.ndarray,
    rrw: np.ndarray,
    target_dz_cm: float,
    *,
    cfg: ScriptedConfig | None = None,
) -> dict[str, Any]:
    del env
    c = cfg or ScriptedConfig()
    t_pos_w = ta.pose.p[0].detach().cpu().numpy().astype(np.float64)
    tq_wxyz = ta.pose.q[0].detach().cpu().numpy().astype(np.float64)
    t_rot_w = Rotation.from_quat(
        [tq_wxyz[1], tq_wxyz[2], tq_wxyz[3], tq_wxyz[0]]
    ).as_matrix()
    t_pos_b = rrw.T @ (t_pos_w - rpw)
    t_rot_b = rrw.T @ t_rot_w
    dims = None
    if "objects" in case and "target_idx" in case:
        spec = case["objects"][int(case["target_idx"])]
        if "dims_xyz" in spec:
            dims = np.asarray(spec["dims_xyz"], dtype=np.float64).reshape(3)
            if "half_height" in spec:
                z_off_local = 0.5 * float(dims[2]) - float(spec["half_height"])
                t_pos_b = t_pos_b + t_rot_b @ np.array(
                    [0.0, 0.0, z_off_local], dtype=np.float64
                )
        elif "half_size" in spec:
            dims = np.full(3, 2.0 * float(spec["half_size"]), dtype=np.float64)
    table_z_b = float(
        (rrw.T @ (np.array([0.0, 0.0, float(target_dz_cm) / 100.0]) - rpw))[2]
    )
    minor = obb_minor_axis_xy_from_pose(t_rot_b, dims)
    if dims is not None:
        signs = np.array(
            [
                [sx, sy, sz]
                for sx in (-0.5, 0.5)
                for sy in (-0.5, 0.5)
                for sz in (-0.5, 0.5)
            ],
            dtype=np.float64,
        )
        corners_b = t_pos_b[None, :] + (signs * dims[None, :]) @ t_rot_b.T
        z_top = float(corners_b[:, 2].max())
    else:
        z_top = float(t_pos_b[2] + 0.02)
    z_grasp = float(
        max(
            0.5 * (table_z_b + z_top) + c.grasp_z_offset_m,
            z_top - c.max_finger_depth_m,
            table_z_b + c.table_clearance_m,
        )
    )
    a1 = None
    if tb is not None:
        tb_pos_w = tb.pose.p[0].detach().cpu().numpy().astype(np.float64)
        a1 = rrw.T @ (tb_pos_w - rpw)
    return {
        "anchor_0": t_pos_b,
        "anchor_1": a1,
        "grasp_xy": t_pos_b[:2].copy(),
        "grasp_z_m": z_grasp,
        "z_top_m": z_top,
        "minor_axis_xy": minor,
        "table_z_m": table_z_b,
        "diag": {
            "status": (
                "privileged_obb_aligned"
                if minor is not None
                else "privileged_isotropic"
            ),
            "z_top_m": round(z_top, 4),
            "grasp_z_m": round(z_grasp, 4),
        },
    }


def _libero_geoms_points_base(
    env: Any, gids: set[int], bp: np.ndarray, br: np.ndarray
) -> np.ndarray:
    sim = env.env.sim
    corners_unit = np.array(
        [
            [sx, sy, sz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    chunks: list[np.ndarray] = []
    for gid in sorted(gids):
        gpos = sim.data.geom_xpos[gid].astype(np.float64)
        gmat = sim.data.geom_xmat[gid].reshape(3, 3).astype(np.float64)
        is_mesh = int(sim.model.geom_type[gid]) == _MJ_GEOM_MESH
        mid = int(sim.model.geom_dataid[gid])
        if (
            is_mesh
            and mid >= 0
            and hasattr(sim.model, "mesh_vertadr")
            and int(sim.model.mesh_vertnum[mid]) > 0
        ):
            adr = int(sim.model.mesh_vertadr[mid])
            num = int(sim.model.mesh_vertnum[mid])
            verts = sim.model.mesh_vert[adr : adr + num].astype(np.float64)
            if verts.shape[0] > 512:
                idx = np.linspace(0, verts.shape[0] - 1, 512).round().astype(np.int64)
                verts = verts[idx]
            chunks.append(gpos[None, :] + verts @ gmat.T)
        else:
            sz = sim.model.geom_size[gid].astype(np.float64)
            if sz[1] <= 0.0 and sz[2] <= 0.0:
                box_sz = np.array([sz[0], sz[0], sz[0]], dtype=np.float64)
            elif sz[2] <= 0.0:
                box_sz = np.array([sz[0], sz[0], sz[1]], dtype=np.float64)
            else:
                box_sz = sz[:3]
            chunks.append(gpos[None, :] + (corners_unit * box_sz[None, :]) @ gmat.T)
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return (np.concatenate(chunks, axis=0) - bp[None, :]) @ br


def _extract_privileged_libero(
    env: Any,
    tname: str,
    tgids: set[int],
    d_obj: str | None,
    dgids: set[int] | None,
    bp: np.ndarray,
    br: np.ndarray,
    *,
    cfg: ScriptedConfig | None = None,
) -> dict[str, Any]:
    c = cfg or ScriptedConfig()
    pts_b = _libero_geoms_points_base(env, tgids, bp, br)
    if pts_b.shape[0] > 0:
        a0 = 0.5 * (pts_b.min(axis=0) + pts_b.max(axis=0))
        table_z_b = float(pts_b[:, 2].min())
        geom = analyze_object_grasp_geometry(
            pts_b, a0, table_z_b, cfg=c, clamp_recenter=False
        )
        grasp_xy = geom["grasp_xy"]
        grasp_offset_xy = geom["grasp_offset_xy"]
        grasp_z_m = geom["grasp_z_m"]
        z_top_m = geom["z_top_m"]
        minor = geom["minor_axis_xy"]
        diag = geom["diag"]
    else:
        a0 = br.T @ (libero_env._get_libero_body_pos(env, tname) - bp)
        table_z_b = float(a0[2] - 0.02)
        grasp_xy, grasp_z_m, z_top_m = a0[:2].copy(), float(a0[2]), float(a0[2])
        grasp_offset_xy = np.zeros(2, dtype=np.float64)
        minor, diag = None, {"status": "privileged_fallback"}
    a1 = None
    if d_obj is not None:
        if dgids:
            d_pts_b = _libero_geoms_points_base(env, dgids, bp, br)
            if d_pts_b.shape[0] > 0:
                d_mid = 0.5 * (d_pts_b.min(axis=0) + d_pts_b.max(axis=0))
                a1 = np.array([d_mid[0], d_mid[1], float(d_pts_b[:, 2].max())])
        if a1 is None:
            a1 = br.T @ (libero_env._get_libero_body_pos(env, d_obj) - bp)
    return {
        "anchor_0": a0,
        "anchor_1": a1,
        "grasp_xy": grasp_xy,
        "grasp_offset_xy": grasp_offset_xy,
        "grasp_z_m": grasp_z_m,
        "z_top_m": z_top_m,
        "minor_axis_xy": minor,
        "table_z_m": table_z_b,
        "diag": diag,
    }


def _extract_privileged_robodojo(
    session: robodojo_env.RoboDojoFR3Session,
    *,
    cfg: ScriptedConfig | None = None,
) -> dict[str, Any]:
    c = cfg or ScriptedConfig()
    tel = session.get_target_telemetry()
    center_b = tel.get("obj_center_base")
    a0 = (
        np.asarray(center_b, dtype=np.float64).reshape(3)
        if center_b is not None
        else None
    )
    grasp_xy: np.ndarray | None = a0[:2].copy() if a0 is not None else None
    grasp_offset_xy = np.zeros(2, dtype=np.float64)
    grasp_z_m: float | None = None
    z_top_m: float | None = float(a0[2]) if a0 is not None else None
    minor: np.ndarray | None = None
    table_z_b = 0.0
    diag: dict[str, Any] = {"status": "privileged_center_only"}
    if (
        session._target_inst_name is not None
        and session._target_verts_local is not None
    ):
        try:
            lm = session.env.scene_manager.layout_manager
            pos_w, rot_wxyz = lm.get_instance_pose(
                env_idx=0, inst_name=session._target_inst_name, relative=False
            )
            p_w = robodojo_env._np64(pos_w).reshape(3)
            r_w = robodojo_env._q2r(robodojo_env._np64(rot_wxyz))
            verts_w = p_w[None, :] + session._target_verts_local @ r_w.T
            rp_w, rq_w = session._root_pose_w()
            verts_b = (verts_w - rp_w[None, :]) @ robodojo_env._q2r(rq_w)
            a0 = verts_b.mean(axis=0)
            table_z_b = float(verts_b[:, 2].min())
            geom = analyze_object_grasp_geometry(
                verts_b, a0, table_z_b, cfg=c, clamp_recenter=False
            )
            grasp_xy = geom["grasp_xy"]
            grasp_offset_xy = geom["grasp_offset_xy"]
            grasp_z_m = geom["grasp_z_m"]
            z_top_m = geom["z_top_m"]
            minor = geom["minor_axis_xy"]
            diag = geom["diag"]
        except Exception:  # noqa: BLE001
            pass
    return {
        "anchor_0": a0,
        "anchor_1": None,
        "grasp_xy": grasp_xy,
        "grasp_offset_xy": grasp_offset_xy,
        "grasp_z_m": grasp_z_m,
        "z_top_m": z_top_m,
        "minor_axis_xy": minor,
        "table_z_m": table_z_b,
        "diag": diag,
    }


def validate_scripted_contract(args: argparse.Namespace) -> None:
    """Fail fast on incompatible baseline mode, anchor source, or environment options."""
    if args.baseline_mode == "vlm_point_scripted":
        if args.env == "robodojo" and args.anchor_source != "vllm_point":
            raise ValueError(
                "--env 'robodojo' has no GT segmentation masks; use --anchor-source "
                "vllm_point or --baseline-mode privileged_scripted"
            )
        if args.anchor_source == "vllm_point" and not args.vlm_url:
            raise ValueError(
                "--vlm-url is required for vlm_point_scripted with --anchor-source vllm_point"
            )
        if args.depth_source == "frustum_head" and args.depth_ckpt is None:
            raise ValueError("--depth-ckpt required for --depth-source frustum_head")
    elif args.env == "robodojo":
        skill = resolve_scripted_skill(str(args.task_suite), env="robodojo")
        if skill != "pick":
            raise ValueError(
                f"privileged_scripted on --env 'robodojo' only supports pick tasks "
                f"(resolved skill={skill!r} for task_suite={args.task_suite!r}; "
                "destination pose telemetry is unavailable)"
            )
    if bool(getattr(args, "counterfactual_swap", False)) and not (
        args.env == "libero" and args.libero_eval_mode == "pick"
    ):
        raise ValueError(
            "--counterfactual-swap is only supported for --env libero --libero-eval-mode pick"
        )


class ScriptedPointAgent:
    """Drop-in scripted baseline agent matching ``RoPE3DClosedLoopAgent.predict_chunk``."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        cfg: ScriptedConfig | None = None,
    ) -> None:
        self.args = args
        self.cfg = cfg or ScriptedConfig(
            max_step_m=float(getattr(args, "max_step_m", 0.025))
        )
        validate_scripted_contract(args)
        self.dev = torch.device(
            args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.controller = ScriptedTrajectoryController(self.cfg)
        self._vllm_opener: urllib.request.OpenerDirector | None = None
        self._vllm_chat_url: str | None = None
        self.depth: ev.DepthAdapter | None = None
        if args.baseline_mode == "vlm_point_scripted":
            if args.anchor_source == "vllm_point":
                self._vllm_opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({})
                )
                self._vllm_chat_url = (
                    f"{str(args.vlm_url).rstrip('/')}/v1/chat/completions"
                )
            self.depth = ev.DepthAdapter(
                args.depth_source,
                args.depth_ckpt,
                self.dev,
                args.dinov2_model_path,
                mask_non_overlap=bool(getattr(args, "mask_non_overlap", False)),
            )
        self._privileged_provider: Callable[[], dict[str, Any]] | None = None
        self._overhead_refined: bool = False

    def set_privileged_provider(
        self, provider: Callable[[], dict[str, Any]] | None
    ) -> None:
        """Bind per-episode ground-truth pose/OBB extractor for ``privileged_scripted``."""
        self._privileged_provider = provider

    def needs_gt_seg(self, chunk_idx: int) -> bool:
        """Return whether GT segmentation masks are required at ``chunk_idx``."""
        if self.args.baseline_mode != "vlm_point_scripted":
            return False
        if str(self.args.anchor_source) in ("vllm_point", "none"):
            return False
        return int(chunk_idx) == 0

    def _resolve_t0_anchors(
        self,
        ext_f: e3m.MultiModalFrame,
        wrist_f: e3m.MultiModalFrame,
        depths: list[np.ndarray],
        prompt: str,
        need_dest: bool,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """Resolve static ``t=0`` 3D surface anchors matching ``eval_rope3d_vla_closed_loop``."""
        v_ms = 0.0
        anchors: list[np.ndarray | None] = [None, None]
        if self.args.anchor_source == "vllm_point":
            assert self._vllm_opener is not None and self._vllm_chat_url is not None
            h, w = int(ext_f.rgb.shape[0]), int(ext_f.rgb.shape[1])
            for slot, role in ((0, "target"), (1, "dest")):
                if slot == 1 and not need_dest:
                    continue
                pt, dt_ms, _, _ = vpq.query_native_point_vllm(
                    self._vllm_opener,
                    self._vllm_chat_url,
                    str(self.args.vlm_model),
                    ext_f.rgb,
                    prompt,
                    role=role,
                )
                v_ms += dt_ms
                if pt is not None:
                    p3 = vpq.unproject_pixel_to_base(
                        depths[1],
                        ext_f.intrinsics,
                        ext_f.cam2base_cv,
                        pt[0] / 1000.0 * w,
                        pt[1] / 1000.0 * h,
                    )
                    if p3 is not None:
                        anchors[slot] = np.asarray(p3, dtype=np.float64)
        else:
            for slot, attr in ((0, "target_mask"), (1, "dest_mask")):
                if slot == 1 and not need_dest:
                    continue
                for dm, fr in ((depths[1], ext_f), (depths[0], wrist_f)):
                    m = np.asarray(getattr(fr, attr), dtype=bool)
                    ys, xs = np.nonzero(m)
                    if ys.size == 0:
                        continue
                    cu, cv = float(xs.mean()), float(ys.mean())
                    bi = int(np.argmin((xs - cu) ** 2 + (ys - cv) ** 2))
                    p3 = vpq.unproject_pixel_to_base(
                        dm,
                        fr.intrinsics,
                        fr.cam2base_cv,
                        float(xs[bi]) + 0.5,
                        float(ys[bi]) + 0.5,
                    )
                    if p3 is not None:
                        anchors[slot] = np.asarray(p3, dtype=np.float64)
                        break
        noise_mm = float(getattr(self.args, "anchor_noise_mm", 0.0))
        if noise_mm > 0.0:
            sigma_m = noise_mm / 1000.0
            for slot in range(2):
                if anchors[slot] is not None:
                    anchors[slot] = anchors[slot] + rng.normal(
                        0.0, sigma_m, size=(3,)
                    ).astype(np.float64)
        return anchors[0], anchors[1], v_ms

    def _lift_cloud_base(
        self,
        wrist_f: e3m.MultiModalFrame,
        ext_f: e3m.MultiModalFrame,
        depths: list[np.ndarray],
    ) -> np.ndarray:
        return unproject_depth_cloud_base(
            depths,
            [wrist_f, ext_f],
            drop_ext=bool(getattr(self.args, "drop_ext", False)),
        )

    @torch.inference_mode()
    def predict_chunk(
        self,
        wrist_f: e3m.MultiModalFrame,
        ext_f: e3m.MultiModalFrame,
        prompt: str,
        ee_p: np.ndarray,
        ee_r: np.ndarray,
        grip_norm: float,
        prev_delta: np.ndarray,
        chunk_idx: int,
        cached_s: dict[str, Any] | list[torch.Tensor] | None,
        rng: np.random.Generator,
        *,
        case_id: str = "ep",
        eval_seed: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, float]]:
        """Predict one 10D D18 action chunk via the finite-state scripted controller."""
        del grip_norm, prev_delta, case_id, eval_seed
        d_ms, v_ms = 0.0, 0.0
        s_state = cached_s if isinstance(cached_s, dict) else None
        skill = resolve_scripted_skill(
            str(self.args.task_suite),
            env=str(self.args.env),
            libero_eval_mode=str(getattr(self.args, "libero_eval_mode", "pick")),
            prompt=prompt,
        )
        need_dest = skill in ("pnp", "push")

        if self.args.baseline_mode == "privileged_scripted":
            tp0 = time.perf_counter()
            if chunk_idx == 0 or s_state is None:
                if self._privileged_provider is None:
                    raise RuntimeError(
                        "privileged_scripted requires a bound privileged provider"
                    )
                gt = self._privileged_provider()
                a0, a1 = gt.get("anchor_0"), gt.get("anchor_1")
                self.controller.reset(
                    skill=skill,
                    anchor_0=a0,
                    anchor_1=a1,
                    grasp_xy=gt.get("grasp_xy"),
                    grasp_offset_xy=gt.get("grasp_offset_xy"),
                    grasp_z_m=gt.get("grasp_z_m"),
                    z_top_m=gt.get("z_top_m"),
                    minor_axis_xy=gt.get("minor_axis_xy"),
                    table_z_m=float(gt.get("table_z_m", 0.0)),
                    pca_diag=gt.get("diag"),
                )
                pos_arr = np.zeros((2, 3), dtype=np.float32)
                val_arr = np.zeros((2,), dtype=bool)
                if a0 is not None:
                    pos_arr[0], val_arr[0] = a0, True
                if a1 is not None:
                    pos_arr[1], val_arr[1] = a1, True
                s_state = {"anchor_pos": pos_arr, "anchor_valid": val_arr}
            chunk = self.controller.step_chunk(
                ee_p, ee_r, chunk_horizon=8, exec_horizon=int(self.args.exec_horizon)
            )
            p_ms = (time.perf_counter() - tp0) * 1e3
            return (
                chunk,
                s_state,
                {"depth_ms": 0.0, "vlm_ms": 0.0, "policy_ms": p_ms, "total_ms": p_ms},
            )

        assert self.depth is not None
        depths, _, _, d_ms = self.depth.predict([wrist_f, ext_f])
        if chunk_idx == 0 or s_state is None or "anchor_pos" not in s_state:
            self._overhead_refined = False
            a0, a1, v_ms = self._resolve_t0_anchors(
                ext_f, wrist_f, depths, prompt, need_dest, rng
            )
            tp0 = time.perf_counter()
            if a0 is not None:
                pts_b = self._lift_cloud_base(wrist_f, ext_f, depths)
                geom = estimate_local_grasp_from_cloud(
                    pts_b, a0, cfg=self.cfg, ee_z_m=float(ee_p[2])
                )
                self.controller.reset(
                    skill=skill,
                    anchor_0=a0,
                    anchor_1=a1,
                    grasp_xy=geom["grasp_xy"],
                    grasp_offset_xy=geom["grasp_offset_xy"],
                    grasp_z_m=geom["grasp_z_m"],
                    z_top_m=geom["z_top_m"],
                    minor_axis_xy=geom["minor_axis_xy"],
                    table_z_m=geom["table_z_m"],
                    pca_diag=geom["diag"],
                )
            else:
                self.controller.reset(
                    skill=skill,
                    anchor_0=None,
                    anchor_1=a1,
                    table_z_m=0.0,
                    pca_diag={"status": "missing_anchor"},
                )
            pos_arr = np.zeros((2, 3), dtype=np.float32)
            val_arr = np.zeros((2,), dtype=bool)
            if a0 is not None:
                pos_arr[0], val_arr[0] = a0, True
            if a1 is not None:
                pos_arr[1], val_arr[1] = a1, True
            s_state = {"anchor_pos": pos_arr, "anchor_valid": val_arr}
        else:
            tp0 = time.perf_counter()
            if (
                not self._overhead_refined
                and not self.controller.orientation_locked
                and self.controller.phase == "pre_grasp"
                and self.controller.raw_anchor_0 is not None
                and self.controller.anchor_0 is not None
                and float(np.linalg.norm(ee_p[:2] - self.controller.anchor_0[:2]))
                <= 0.045
            ):
                pts_b = self._lift_cloud_base(wrist_f, ext_f, depths)
                geom = estimate_local_grasp_from_cloud(
                    pts_b,
                    self.controller.raw_anchor_0,
                    cfg=self.cfg,
                    table_z_m=self.controller.table_z_m,
                    ee_z_m=float(ee_p[2]),
                )
                self.controller.update_grasp_target(
                    grasp_xy=geom["grasp_xy"],
                    grasp_offset_xy=geom["grasp_offset_xy"],
                    grasp_z_m=geom["grasp_z_m"],
                    z_top_m=geom["z_top_m"],
                    minor_axis_xy=geom["minor_axis_xy"],
                    table_z_m=geom["table_z_m"],
                    pca_diag=geom["diag"],
                )
                self._overhead_refined = True

        chunk = self.controller.step_chunk(
            ee_p, ee_r, chunk_horizon=8, exec_horizon=int(self.args.exec_horizon)
        )
        p_ms = (time.perf_counter() - tp0) * 1e3
        return (
            chunk,
            s_state,
            {
                "depth_ms": d_ms,
                "vlm_ms": v_ms,
                "policy_ms": p_ms,
                "total_ms": d_ms + v_ms + p_ms,
            },
        )


def _dummy_frame() -> e3m.MultiModalFrame:
    z_rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    z_m = np.zeros((1, 1), dtype=bool)
    return e3m.MultiModalFrame(
        rgb=z_rgb,
        depth_m=None,
        target_mask=z_m,
        dest_mask=z_m,
        robot_mask=z_m,
        intrinsics=(1.0, 1.0, 0.5, 0.5),
        cam2base_cv=np.eye(4, dtype=np.float64),
    )


def _run_ms3_or_libero_privileged(
    agent: ScriptedPointAgent, case: dict[str, Any]
) -> dict[str, Any]:
    """Run one ManiSkill3 or LIBERO episode using simulator GT target pose + OBB."""
    env, e2e_ok = None, False
    try:
        if agent.args.env == "libero":
            libero_env._ensure_libero_importable()
            from libero.libero import benchmark, get_libero_path

            ruid = agent.args.robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            max_gw = libero_env._max_open_width_for_libero(ruid)
            cont_g = ruid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            b = benchmark.get_benchmark_dict()[case["suite"]]()
            env = libero_env._make_libero_env(
                os.path.join(get_libero_path("bddl_files"), case["bddl_rel"]),
                robot_uid=ruid,
                camera_heights=360,
                camera_widths=640,
            )
            sd_ep = int(case["task_id"]) * 100 + int(case["init_idx"])
            obs = libero_env._reset_libero_episode(
                env,
                seed=sd_ep,
                init_state=b.get_task_init_states(int(case["task_id"]))[
                    int(case["init_idx"])
                ],
                robot_uid=ruid,
                camera_view=agent.args.camera_view,
                settle_steps=10,
            )
            sim = env.env.sim
            bid = sim.model.body_name2id("robot0_base")
            bp = sim.data.body_xpos[bid].astype(np.float64).copy()
            br = sim.data.body_xmat[bid].reshape(3, 3).astype(np.float64).copy()
            tname = case["target_object"]
            e2e_mode = agent.args.libero_eval_mode == "e2e"
            if e2e_mode:
                prompt = str(b.get_task(int(case["task_id"])).language).strip()
                if prompt and not prompt.endswith("."):
                    prompt = f"{prompt}."
                d_obj = next(
                    (
                        o
                        for o in case["all_objects"]
                        if o != tname and ("basket" in o or "plate" in o)
                    ),
                    None,
                )
                dgids = (
                    libero_env._resolve_object_geom_ids(env, d_obj)
                    if d_obj is not None
                    else None
                )
            else:
                prompt = str(case.get("prompt") or f"Pick up {case['target_object']}.")
                d_obj, dgids = None, None
            lg, rg = libero_env._resolve_gripper_finger_geom_ids(env)
            pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
            tgids = libero_env._resolve_object_geom_ids(env, tname)
            dnames = case.get(
                "distractor_objects",
                [
                    n
                    for n in case["all_objects"]
                    if n != tname and "basket" not in n and "plate" not in n
                ],
            )
            if bool(getattr(agent.args, "counterfactual_swap", False)) and dnames:
                swap_obj = next((n for n in dnames if "bowl" in n), dnames[0])
                dnames = [n for n in dnames if n != swap_obj] + [tname]
                tname = swap_obj
                tgids = libero_env._resolve_object_geom_ids(env, tname)
            tracker = contract.LiftHoldTracker(
                initial_target_z=float(libero_env._get_libero_body_pos(env, tname)[2]),
                initial_distractor_z={
                    n: float(libero_env._get_libero_body_pos(env, n)[2]) for n in dnames
                },
                control_freq_hz=20.0,
            )
            agent.set_privileged_provider(
                lambda: _extract_privileged_libero(
                    env, tname, tgids, d_obj, dgids, bp, br, cfg=agent.cfg
                )
            )

            def _ee() -> tuple[np.ndarray, np.ndarray]:
                return br.T @ (
                    obs["robot0_eef_pos"].astype(np.float64) - bp
                ), contract.panda_rot_to_d18_rot(
                    br.T @ Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                )

            def _gw() -> float:
                return float(
                    libero_robotiq_gripper.get_libero_gripper_width_m(
                        env, obs, robot_uid=ruid, pad_geom_ids=pads
                    )
                )

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal obs, e2e_ok
                cp = obs["robot0_eef_pos"].astype(np.float64)
                cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                qc = obs["robot0_joint_pos"].astype(np.float64)
                dec = contract.decode_d18_ee_local_for_panda(
                    raw,
                    anchor_panda_pos=cp,
                    anchor_panda_rot=cr,
                    anchor_qpos=qc,
                    expected_horizon=int(raw.shape[0]),
                )
                hs = max(1, min(eh, int(raw.shape[0])))
                n20 = max(1, int(round(hs * 20.0 / 15.0)))
                p20, r20, g20 = libero_env._resample_chunk_for_20hz(
                    cp,
                    cr,
                    float(np.clip(1.0 - _gw() / max_gw, 0.0, 1.0)),
                    dec.target_positions[:hs],
                    dec.target_rotations[:hs],
                    dec.gripper_closedness[:hs],
                    n_out=n20,
                )
                for k in range(n20):
                    act = libero_env._osc_pose_feedback_action(
                        obs["robot0_eef_pos"].astype(np.float64),
                        Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix(),
                        p20[k],
                        r20[k],
                        float(g20[k]),
                        continuous_gripper=cont_g,
                    )
                    obs, _, _, _ = env.step(act)
                    picked = tracker.update(
                        tcp_pos=obs["robot0_eef_pos"].astype(np.float64),
                        target_pos=libero_env._get_libero_body_pos(env, tname),
                        distractor_positions={
                            n: libero_env._get_libero_body_pos(env, n) for n in dnames
                        },
                        target_in_contact=libero_env._check_libero_gripper_contact(
                            env, lg, rg, tgids
                        ),
                    )
                    if e2e_mode:
                        if bool(env.check_success()):
                            e2e_ok = True
                            return k + 1, True
                    elif picked:
                        return k + 1, True
                return n20, False

            lats = ev._rollout_loop(
                agent,  # type: ignore[arg-type]
                prompt,
                agent.args.max_steps or 460,
                max_gw,
                lambda: (_dummy_frame(), _dummy_frame()),
                _ee,
                _gw,
                _exec,
                sd_ep,
            )
        else:
            ruid = agent.args.robot_uid or "fr3_robotiq_2f85_wristcam"
            max_gw = 0.080 if ("panda" in ruid and "robotiq" not in ruid) else 0.086
            is_stack = agent.args.task_suite == "stack_cube"
            if is_stack:
                import gymnasium as gym
                import mani_skill.envs  # noqa: F401
                from mani_skill.utils.structs.types import SimConfig

                maniskill_env._ensure_robot_registered(ruid)
                env = gym.make(
                    "StackCube-v1",
                    obs_mode="rgb+depth+segmentation",
                    control_mode="pd_ee_pose",
                    robot_uids=ruid,
                    reward_mode="none",
                    render_mode="rgb_array",
                    max_episode_steps=None,
                    sensor_configs={
                        "base_camera": {"width": 640, "height": 360},
                        "hand_camera": {"width": 640, "height": 360},
                    },
                    sim_config=SimConfig(control_freq=15, sim_freq=120),
                )
                env.reset(seed=int(case["seed"]))
                q_init = torch.tensor(
                    maniskill_env._reset_qpos_for_robot(ruid),
                    dtype=torch.float32,
                    device=env.unwrapped.device,
                ).unsqueeze(0)
                env.unwrapped.agent.reset(q_init)
                maniskill_env.settle_maniskill_env(env, settle_steps=10)
                ta, tb = env.unwrapped.cubeA, env.unwrapped.cubeB
                _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                dists = {"cubeB": tb}
                prompt = "Stack the red cube onto the green cube."
            else:
                env = maniskill_env._make_single_episode_env(
                    case, camera_view=agent.args.camera_view, robot_uid=ruid
                )
                if agent.args.target_dz_cm != 0.0:
                    stress_test.apply_maniskill_elevation(
                        env,
                        seed=int(case["seed"]),
                        target_dz_cm=float(agent.args.target_dz_cm),
                    )
                else:
                    env.reset(seed=int(case["seed"]))
                maniskill_env.settle_maniskill_env(env, settle_steps=10)
                ta = env.unwrapped.obj_actors[int(case["target_idx"])]
                tb = None
                _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                dists = {
                    f"obj_{j}": env.unwrapped.obj_actors[j]
                    for j in range(len(env.unwrapped.obj_actors))
                    if j != int(case["target_idx"])
                }
                prompt = str(
                    case.get("prompt")
                    or f"Pick up the {case['objects'][int(case['target_idx'])]['name']}."
                )
            tracker = contract.LiftHoldTracker(
                initial_target_z=float(ta.pose.p[0, 2].item()),
                initial_distractor_z={
                    k: float(a.pose.p[0, 2].item()) for k, a in dists.items()
                },
                control_freq_hz=15.0,
            )
            agent.set_privileged_provider(
                lambda: _extract_privileged_maniskill(
                    env,
                    case,
                    ta,
                    tb,
                    rpw,
                    rrw,
                    float(agent.args.target_dz_cm),
                    cfg=agent.cfg,
                )
            )

            def _ee() -> tuple[np.ndarray, np.ndarray]:
                st = maniskill_env._get_ms_state(env)
                return rrw.T @ (st[0] - rpw), contract.panda_rot_to_d18_rot(
                    rrw.T @ st[1]
                )

            def _gw() -> float:
                return float(maniskill_env._get_ms_state(env)[3])

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal e2e_ok
                cp, cr, qc, _, rpn, rrn = maniskill_env._get_ms_state(env)
                dec = contract.decode_d18_ee_local_for_panda(
                    raw,
                    anchor_panda_pos=cp,
                    anchor_panda_rot=cr,
                    anchor_qpos=qc,
                    expected_horizon=int(raw.shape[0]),
                )
                he = max(1, min(eh, int(raw.shape[0])))
                for k in range(he):
                    env.step(
                        maniskill_env._world_pose_to_ms_action(
                            dec.target_positions[k],
                            dec.target_rotations[k],
                            float(dec.gripper_closedness[k]),
                            rpn,
                            rrn,
                        )
                    )
                    pnow = maniskill_env._get_ms_state(env)[0]
                    picked = tracker.update(
                        tcp_pos=pnow,
                        target_pos=ta.pose.p[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64),
                        distractor_positions={
                            kd: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                            for kd, a in dists.items()
                        },
                        target_in_contact=maniskill_env._check_ms_finger_contact(
                            env, ta
                        ),
                    )
                    if is_stack:
                        ev_m = env.unwrapped.evaluate()
                        if bool(ev_m["success"].item()):
                            e2e_ok = True
                            return k + 1, True
                    elif picked:
                        return k + 1, True
                return he, False

            lats = ev._rollout_loop(
                agent,  # type: ignore[arg-type]
                prompt,
                agent.args.max_steps or (460 if is_stack else 380),
                max_gw,
                lambda: (_dummy_frame(), _dummy_frame()),
                _ee,
                _gw,
                _exec,
                int(case["seed"]),
            )

        m = dataclasses.asdict(tracker.finalize())
        is_e2e_ep = (
            agent.args.env == "libero" and agent.args.libero_eval_mode == "e2e"
        ) or (agent.args.env == "maniskill3" and agent.args.task_suite == "stack_cube")
        ok_ep = bool(e2e_ok) if is_e2e_ep else bool(m["strict_success"])
        raw_bk = (
            "success"
            if ok_ep
            else (
                "place_fail"
                if (is_e2e_ep and bool(m["strict_success"]))
                else str(m["failure_bucket"])
            )
        )
        return {
            "case_id": str(case["case_id"]),
            "prompt": prompt,
            "success": ok_ep,
            "failure_bucket": ev._map_bucket(
                raw_bk,
                ok_ep,
                bool(m.get("wrong_object_lift")),
                bool(m.get("ever_target_contact")),
            ),
            "raw_bucket": raw_bk,
            "final_phase": agent.controller.phase,
            "pca_diag": dict(agent.controller.pca_diag),
            "latency": {k: ev._lat_stats(v) for k, v in lats.items()},
        }
    finally:
        agent.set_privileged_provider(None)
        if env is not None:
            env.close()


def _run_ms3_or_libero_case(
    agent: ScriptedPointAgent, case: dict[str, Any]
) -> dict[str, Any]:
    if agent.args.baseline_mode == "privileged_scripted":
        return _run_ms3_or_libero_privileged(agent, case)
    rec = ev._run_ms3_or_libero(agent, case)  # type: ignore[arg-type]
    rec["final_phase"] = agent.controller.phase
    rec["pca_diag"] = dict(agent.controller.pca_diag)
    return rec


def build_eval_report(
    args: argparse.Namespace, episodes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Assemble standard evaluation report JSON matching ``eval_rope3d_vla_closed_loop``."""
    n_ep = len(episodes)
    n_ok = sum(1 for e in episodes if e["success"])
    all_lat = {
        k: [
            e["latency"][k]["mean_ms"]
            for e in episodes
            if e["latency"][k]["mean_ms"] is not None
        ]
        for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    return {
        "env": args.env,
        "task_suite": args.task_suite,
        "baseline_mode": args.baseline_mode,
        "grounding_mode": (
            "privileged_gt"
            if args.baseline_mode == "privileged_scripted"
            else "anchor_point"
        ),
        "anchor_source": (
            None if args.baseline_mode == "privileged_scripted" else args.anchor_source
        ),
        "depth_source": (
            None if args.baseline_mode == "privileged_scripted" else args.depth_source
        ),
        "libero_eval_mode": getattr(args, "libero_eval_mode", "pick"),
        "camera_view": getattr(args, "camera_view", "d18_aligned"),
        "robot_uid": getattr(args, "robot_uid", None),
        "anchor_noise_mm": float(getattr(args, "anchor_noise_mm", 0.0)),
        "counterfactual_swap": bool(getattr(args, "counterfactual_swap", False)),
        "exec_horizon": int(getattr(args, "exec_horizon", 4)),
        "max_step_m": float(getattr(args, "max_step_m", 0.025)),
        "n_episodes": n_ep,
        "success_count": n_ok,
        "strict_success_rate": round(n_ok / max(n_ep, 1), 5),
        "success_rate_pct": round(100.0 * n_ok / max(n_ep, 1), 2),
        "failure_breakdown": dict(Counter(e["failure_bucket"] for e in episodes)),
        "latency_ms": {k: ev._lat_stats(v) for k, v in all_lat.items()},
        "episodes": episodes,
    }


def write_eval_report(
    args: argparse.Namespace, episodes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build and atomically save the evaluation report JSON."""
    report = build_eval_report(args, episodes)
    e3m.save_strict_json(args.out_json, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the scripted 3D-point & privileged OBB baseline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--env",
        choices=("maniskill", "maniskill3", "libero", "robodojo"),
        required=True,
    )
    ap.add_argument(
        "--baseline-mode",
        choices=("vlm_point_scripted", "privileged_scripted"),
        default="vlm_point_scripted",
    )
    ap.add_argument("--task-suite", default="all")
    ap.add_argument(
        "--camera-view", choices=("native", "d18_aligned"), default="d18_aligned"
    )
    ap.add_argument("--libero-eval-mode", choices=("pick", "e2e"), default="pick")
    ap.add_argument("--robot-uid", default=None)
    ap.add_argument("--target-dz-cm", type=float, default=0.0)
    ap.add_argument("--panel-path", type=Path, default=None)
    ap.add_argument(
        "--anchor-source",
        choices=("oracle_t0", "vllm_point"),
        default="oracle_t0",
    )
    ap.add_argument("--anchor-noise-mm", type=float, default=0.0)
    ap.add_argument("--counterfactual-swap", action="store_true")
    ap.add_argument("--vlm-url", type=str, default=None)
    ap.add_argument("--vlm-model", type=str, default="Qwen3.8-27B")
    ap.add_argument("--depth-source", choices=("gt", "frustum_head"), default="gt")
    ap.add_argument("--mask-non-overlap", action="store_true")
    ap.add_argument("--drop-ext", action="store_true")
    ap.add_argument("--depth-ckpt", type=Path, default=None)
    ap.add_argument("--dinov2-model-path", type=Path, default=None)
    ap.add_argument("--exec-horizon", type=int, default=4)
    ap.add_argument("--max-step-m", type=float, default=0.025)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run scripted baseline evaluation and write strict JSON report."""
    args = parse_args(argv)
    if args.env == "maniskill":
        args.env = "maniskill3"
    for attr in ("out_json", "panel_path", "depth_ckpt", "dinov2_model_path"):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(args, attr, Path(val).expanduser().resolve())
    validate_scripted_contract(args)

    if args.env == "robodojo":
        need_sim_depth = (
            args.baseline_mode == "vlm_point_scripted" and args.depth_source == "gt"
        )
        if args.baseline_mode == "privileged_scripted":
            args.depth_source = "none"
        with robodojo_env.RoboDojoFR3Session(
            args.task_suite,
            seed=args.seed,
            enable_depth=need_sim_depth,
            target_hw=(None if need_sim_depth else robodojo_env.ROBODOJO_TARGET_HW),
            rendering_mode="performance",
        ) as session:
            agent = ScriptedPointAgent(args)
            if args.baseline_mode == "privileged_scripted":
                agent.set_privileged_provider(
                    lambda: _extract_privileged_robodojo(session, cfg=agent.cfg)
                )
            episodes = ev._run_robodojo(agent, session)  # type: ignore[arg-type]
            write_eval_report(args, episodes)
        return

    agent = ScriptedPointAgent(args)
    if args.env == "maniskill3" and args.task_suite == "stack_cube":
        cases = [
            {"case_id": f"ms3_stack_cube_{i:03d}", "seed": int(args.seed) + i}
            for i in range(args.limit)
        ]
        episodes = [_run_ms3_or_libero_case(agent, c) for c in cases]
    else:
        pp = args.panel_path or (
            g3d.DEFAULT_LIBERO_PANEL if args.env == "libero" else g3d.DEFAULT_MS3_PANEL
        )
        panel = json.loads(pp.read_text(encoding="utf-8"))
        cases = [
            c
            for c in panel["cases"]
            if args.task_suite == "all" or c["suite"] == args.task_suite
        ][: args.limit]
        episodes = [_run_ms3_or_libero_case(agent, c) for c in cases]
    write_eval_report(args, episodes)


if __name__ == "__main__":
    main()
