#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert raw DexYCB RGB-D sequences into unified Stage 1 V2 ``dynamics3d_raw_v2`` NPZs."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2.asset_geometry import (  # noqa: E402
    mano_joints_to_boundary32,
)

_MIN_DEPTH_M: float = 0.05
_MAX_DEPTH_M: float = 2.50
_CONTACT_THRESH_M: float = 0.025
_TABLE_Z_THRESH_M: float = 0.015
_STATIC_MOTION_THRESH_M: float = 0.008
_WRIST_IGNORE_RADIUS_M: float = 0.35
_MANO_REORDER = [
    0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20
]  # fmt: skip
_CTX: dict[str, Any] = {}


class _ChStub:
    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


class _ManoUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy"):
            return _ChStub
        return super().find_class(module, name)


def _unwrap_ch(obj: Any) -> np.ndarray:
    if isinstance(obj, _ChStub):
        if hasattr(obj, "x"):
            return np.asarray(obj.x, dtype=np.float64)
        if hasattr(obj, "a") and hasattr(obj, "idxs"):
            arr = _unwrap_ch(obj.a).ravel()[np.asarray(obj.idxs)]
            return arr.reshape(obj.preferred_shape)
    return np.asarray(obj, dtype=np.float64)


class ManoLBS:
    """Chumpy-free pure-NumPy MANO LBS returning canonical 21 joints (meters)."""

    def __init__(self, pkl_path: Path, side: str = "right") -> None:
        with open(pkl_path, "rb") as f:
            d = _ManoUnpickler(f, encoding="latin1").load()
        self.v_template = np.asarray(d["v_template"], dtype=np.float64)
        self.shapedirs = _unwrap_ch(d["shapedirs"])
        self.posedirs = np.asarray(d["posedirs"], dtype=np.float64)
        self.j_reg = d["J_regressor"].toarray().astype(np.float64)
        self.weights = np.asarray(d["weights"], dtype=np.float64)
        self.hands_mean = np.asarray(d["hands_mean"], dtype=np.float64)
        self.parents = np.asarray(d["kintree_table"][0], dtype=np.int64)
        self.tip_vids = [745, 317, 444 if side == "right" else 445, 556, 673]

    def forward_joints21(
        self,
        pose48: np.ndarray,
        betas10: np.ndarray,
        trans3: np.ndarray,
        *,
        flat_hand_mean: bool = True,
    ) -> np.ndarray:
        p = np.asarray(pose48, dtype=np.float64).ravel()[:48].copy()
        if not flat_hand_mean:
            p[3:] += self.hands_mean
        rots = Rotation.from_rotvec(p.reshape(16, 3)).as_matrix()
        b = np.asarray(betas10, dtype=np.float64).ravel()[:10]
        v_s = self.v_template + np.tensordot(self.shapedirs, b, ([2], [0]))
        j_r = self.j_reg @ v_s
        p_feat = (rots[1:] - np.eye(3)[None]).reshape(135)
        v_p = v_s + np.tensordot(self.posedirs, p_feat, ([2], [0]))
        g = np.zeros((16, 4, 4), dtype=np.float64)
        g[0, :3, :3], g[0, :3, 3], g[0, 3, 3] = rots[0], j_r[0], 1.0
        for i in range(1, 16):
            par = int(self.parents[i])
            rel = np.eye(4, dtype=np.float64)
            rel[:3, :3], rel[:3, 3] = rots[i], j_r[i] - j_r[par]
            g[i] = g[par] @ rel
        g_skin = g.copy()
        for i in range(16):
            g_skin[i, :3, 3] -= g[i, :3, :3] @ j_r[i]
        t_mat = np.tensordot(self.weights, g_skin, ([1], [0]))
        v_h = np.concatenate((v_p, np.ones((778, 1))), axis=1)
        verts = np.einsum("vij,vj->vi", t_mat, v_h)[:, :3]
        j21 = np.concatenate((g[:, :3, 3], verts[self.tip_vids]), axis=0)[_MANO_REORDER]
        return j21 + np.asarray(trans3, dtype=np.float64).ravel()[:3][None, :]


def _mat4(v: Any) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :4] = np.asarray(v, dtype=np.float64).reshape(3, 4)
    return m


def _rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot).as_quat()
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return -wxyz if wxyz[0] < 0.0 else wxyz


def _isotropic_crop_box(
    h_in: int, w_in: int, h_out: int, w_out: int
) -> tuple[int, int, int, int]:
    """Return centered ``(x0, y0, w_crop, h_crop)`` matching ``w_out / h_out`` aspect."""
    ar_out, ar_in = float(w_out) / float(h_out), float(w_in) / float(h_in)
    if ar_in < ar_out - 1e-6:
        w_crop, h_crop = w_in, int(round(w_in / ar_out))
    elif ar_in > ar_out + 1e-6:
        h_crop, w_crop = h_in, int(round(h_in * ar_out))
    else:
        h_crop, w_crop = h_in, w_in
    return (w_in - w_crop) // 2, (h_in - h_crop) // 2, w_crop, h_crop


def _cropped_k_matrix(
    k_in: np.ndarray, h_in: int, w_in: int, h_out: int, w_out: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Compute exact pixel-center intrinsics after isotropic center-crop and resize."""
    x0, y0, wc, hc = _isotropic_crop_box(h_in, w_in, h_out, w_out)
    s = float(w_out) / float(wc)
    fx, fy = float(k_in[0, 0]) * s, float(k_in[1, 1]) * s
    cx = s * (float(k_in[0, 2]) - x0 + 0.5) - 0.5
    cy = s * (float(k_in[1, 2]) - y0 + 0.5) - 0.5
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return k, (x0, y0, wc, hc)


def _compute_body_vel(poses: np.ndarray, dt_s: float) -> np.ndarray:
    t_len, n_obj = poses.shape[:2]
    vel = np.zeros((t_len, n_obj, 6), dtype=np.float32)
    if t_len < 2 or dt_s <= 0.0:
        return vel
    inv_dt, inv_2dt = 1.0 / dt_s, 0.5 / dt_s
    for m in range(n_obj):
        pos = poses[:, m, :3].astype(np.float64)
        rots = [rs.quat_wxyz_to_rotmat(poses[t, m, 3:7]) for t in range(t_len)]
        vel[0, m, :3] = ((pos[1] - pos[0]) * inv_dt).astype(np.float32)
        vel[0, m, 3:6] = (
            Rotation.from_matrix(rots[1] @ rots[0].T).as_rotvec() * inv_dt
        ).astype(np.float32)
        for t in range(1, t_len - 1):
            vel[t, m, :3] = ((pos[t + 1] - pos[t - 1]) * inv_2dt).astype(np.float32)
            vel[t, m, 3:6] = (
                Rotation.from_matrix(rots[t + 1] @ rots[t - 1].T).as_rotvec() * inv_2dt
            ).astype(np.float32)
        vel[-1, m, :3] = ((pos[-1] - pos[-2]) * inv_dt).astype(np.float32)
        vel[-1, m, 3:6] = (
            Rotation.from_matrix(rots[-1] @ rots[-2].T).as_rotvec() * inv_dt
        ).astype(np.float32)
    return vel


def _estimate_table_cam2world(
    depth_m: np.ndarray, seg_id: np.ndarray, k: np.ndarray, obj_pos_cv: np.ndarray
) -> np.ndarray:
    """Estimate gravity/table-aligned static ``cam2world`` from background depth."""
    t_len, h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts_list = []
    for ti in sorted({0, t_len // 2, t_len - 1}):
        d = depth_m[ti].astype(np.float64)
        m = (seg_id[ti] == rs.SEG_STATIC) & (d > 0.15) & (d < 2.0)
        if m.sum() >= 32:
            xc = (u[m] - k[0, 2]) * d[m] / max(float(k[0, 0]), 1e-6)
            yc = (v[m] - k[1, 2]) * d[m] / max(float(k[1, 1]), 1e-6)
            pts_list.append(np.stack((xc, yc, d[m]), axis=-1))

    up_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    best_n, best_d, best_cnt = None, 0.0, 0
    if pts_list:
        pts = np.vstack(pts_list)
        if pts.shape[0] > 4096:
            pts = pts[np.linspace(0, pts.shape[0] - 1, 4096, dtype=np.int64)]
        rng = np.random.default_rng(0)
        for _ in range(200):
            tri = pts[rng.choice(pts.shape[0], size=3, replace=False)]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            ln = float(np.linalg.norm(n))
            if ln < 1e-6:
                continue
            n = -n / ln if float(np.dot(n, up_hint)) < 0.0 else n / ln
            if float(np.dot(n, up_hint)) < 0.35:
                continue
            d0 = -float(np.dot(n, tri[0]))
            cnt = int((np.abs(pts @ n + d0) <= 0.015).sum())
            if cnt > best_cnt:
                best_n, best_d, best_cnt = n, d0, cnt

    if best_n is not None and best_cnt >= 250:
        z_ax = best_n
        x_raw = np.array([1.0, 0.0, 0.0]) - float(z_ax[0]) * z_ax
        x_ax = x_raw / max(float(np.linalg.norm(x_raw)), 1e-8)
        r_wc = np.stack((x_ax, np.cross(z_ax, x_ax), z_ax), axis=0)
        ctr_c = np.median(obj_pos_cv, axis=0)
        t_wc = -(r_wc @ (ctr_c - (float(np.dot(z_ax, ctr_c)) + best_d) * z_ax))
    else:
        r_wc = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64
        )
        ctr_w = r_wc @ np.median(obj_pos_cv, axis=0)
        z_floor = (
            float(np.percentile((np.vstack(pts_list) @ r_wc.T)[:, 2], 5))
            if pts_list
            else float(ctr_w[2] - 0.10)
        )
        t_wc = np.array([-ctr_w[0], -ctr_w[1], -z_floor], dtype=np.float64)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3], c2w[:3, 3] = r_wc, t_wc
    return c2w


def _apply_forearm_ignore_mask(
    depth_m: np.ndarray,
    seg_id: np.ndarray,
    cam_k: np.ndarray,
    cam2world: np.ndarray,
    wrist_w: np.ndarray,
    wrist_valid: np.ndarray,
) -> None:
    """Label moving/above-table/near-wrist non-object pixels as ``SEG_IGNORE (255)``."""
    t_len, n_v, h, w = depth_m.shape
    u, v_grid = np.meshgrid(
        np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    )
    min_cnt = max(2, t_len // 2)
    cols = np.arange(h * w)
    thresh = _STATIC_MOTION_THRESH_M - 1e-4

    for vi in range(n_v):
        d = depth_m[:, vi].astype(np.float64)
        val = (d > _MIN_DEPTH_M) & (d < _MAX_DEPTH_M) & np.isfinite(d)
        k = cam_k[vi].astype(np.float64)
        xc = (u[None] - k[0, 2]) * d / max(k[0, 0], 1e-6)
        yc = (v_grid[None] - k[1, 2]) * d / max(k[1, 1], 1e-6)
        pc = np.stack((xc, yc, d), axis=-1)
        rot = cam2world[0, vi, :3, :3].astype(np.float64)
        trans = cam2world[0, vi, :3, 3].astype(np.float64)
        pw = pc @ rot.T + trans[None, None, None, :]

        d_s = np.sort(np.where(val, d, np.inf).reshape(t_len, -1), axis=0)
        cnt = val.sum(axis=0).reshape(-1)
        has_v = cnt > 0
        c_safe = np.maximum(cnt, 1)
        d_med = np.where(
            has_v, d_s[np.minimum(cnt // 2, t_len - 1), cols], 0.0
        ).reshape(h, w)
        i_p10 = np.minimum((c_safe - 1) // 10, t_len - 1)
        i_p90 = np.minimum(((c_safe - 1) * 9) // 10, t_len - 1)
        p10 = np.where(has_v, d_s[i_p10, cols], 0.0)
        p90 = np.where(has_v, d_s[i_p90, cols], 0.0)
        d_span = np.where(has_v, p90 - p10, np.inf).reshape(h, w)
        cnt_hw = cnt.reshape(h, w)

        jump = np.zeros_like(val)
        if t_len > 1:
            big = val[1:] & val[:-1] & (np.abs(d[1:] - d[:-1]) > thresh)
            jump[1:] |= big
            jump[:-1] |= big

        is_static = (
            (cnt_hw >= min_cnt)[None]
            & (d_span <= thresh)[None]
            & (np.abs(d - d_med[None]) <= thresh)
            & (~jump)
        )
        near_wrist = np.zeros_like(val)
        for t in range(t_len):
            if wrist_valid[t]:
                dist = np.linalg.norm(pw[t] - wrist_w[t][None, None, :], axis=-1)
                near_wrist[t] = dist <= _WRIST_IGNORE_RADIUS_M

        seg_v = seg_id[:, vi]
        above_bg = (seg_v == rs.SEG_STATIC) & val & (pw[..., 2] > _TABLE_Z_THRESH_M)
        seg_v[above_bg & ((~is_static) | near_wrist)] = rs.SEG_IGNORE


def _apply_moving_forearm_ignore(
    depth_m: np.ndarray,
    seg_id: np.ndarray,
    k: np.ndarray,
    c2w: np.ndarray,
    wrist_w: np.ndarray,
    wrist_val: np.ndarray,
) -> None:
    """Label moving/above-table/near-wrist pixels as ``SEG_IGNORE (255)`` under moving cam."""
    t_len, h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xyz_w = np.zeros((t_len, h, w, 3), dtype=np.float64)
    val = (depth_m > _MIN_DEPTH_M) & (depth_m < _MAX_DEPTH_M) & np.isfinite(depth_m)
    fx, fy = max(float(k[0, 0]), 1e-6), max(float(k[1, 1]), 1e-6)
    for t in range(t_len):
        d = depth_m[t].astype(np.float64)
        pc = np.stack(((u - k[0, 2]) * d / fx, (v - k[1, 2]) * d / fy, d), axis=-1)
        xyz_w[t] = pc @ c2w[t, :3, :3].T + c2w[t, :3, 3]
    for t in range(t_len):
        bg_above = (
            (seg_id[t] == rs.SEG_STATIC)
            & val[t]
            & (xyz_w[t, ..., 2] > _TABLE_Z_THRESH_M)
        )
        if not np.any(bg_above):
            continue
        pts = xyz_w[t][bg_above]
        matched = np.zeros(pts.shape[0], dtype=bool)
        conflict = np.zeros(pts.shape[0], dtype=bool)
        for tr in sorted({max(0, t - 1), min(t_len - 1, t + 1), 0, t_len - 1} - {t}):
            pr = (pts - c2w[tr, :3, 3]) @ c2w[tr, :3, :3]
            zr = pr[:, 2]
            ur = np.round(fx * pr[:, 0] / np.maximum(zr, 1e-4) + k[0, 2]).astype(int)
            vr = np.round(fy * pr[:, 1] / np.maximum(zr, 1e-4) + k[1, 2]).astype(int)
            idx = np.flatnonzero(
                (zr > _MIN_DEPTH_M) & (ur >= 0) & (ur < w) & (vr >= 0) & (vr < h)
            )
            if idx.size:
                dr = depth_m[tr, vr[idx], ur[idx]].astype(np.float64)
                ok = (dr > _MIN_DEPTH_M) & (dr < _MAX_DEPTH_M)
                diff = np.abs(zr[idx] - dr)
                matched[idx[ok & (diff <= _STATIC_MOTION_THRESH_M)]] = True
                conflict[idx[ok & (diff > 0.012)]] = True
        near_w = (
            np.linalg.norm(pts - wrist_w[t][None, :], axis=-1) <= _WRIST_IGNORE_RADIUS_M
            if wrist_val[t]
            else np.zeros(pts.shape[0], dtype=bool)
        )
        seg_id[t][bg_above] = np.where(
            (~matched) | conflict | near_w, rs.SEG_IGNORE, rs.SEG_STATIC
        ).astype(np.uint8)


def _alloc_ee_buffers(t_len: int) -> dict[str, np.ndarray]:
    """Allocate empty observed-hand buffers for an episode of length ``t_len``."""
    return {
        "ee_pts": np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32),
        "ee_nrm": np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32),
        "ee_rad": np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32),
        "ee_val": np.zeros(t_len, dtype=bool),
        "ee_pose": np.zeros((t_len, 7), dtype=np.float32),
        "grip": np.zeros(t_len, dtype=np.float32),
        "wrist_w": np.zeros((t_len, 3), dtype=np.float64),
    }


def _fill_mano_frame(
    buf: dict[str, np.ndarray],
    t: int,
    joints_cv: np.ndarray,
    c2w: np.ndarray,
    handedness: str,
) -> bool:
    """Populate frame ``t`` of observed-hand buffers from camera-frame 21 MANO joints."""
    pts32, nrm32, rad32, ok = mano_joints_to_boundary32(
        joints_cv,
        transform=c2w,
        handedness=handedness,  # type: ignore[arg-type]
    )
    if not ok:
        return False
    buf["ee_val"][t] = True
    buf["ee_pts"][t], buf["ee_nrm"][t], buf["ee_rad"][t] = pts32, nrm32, rad32
    jw = joints_cv.astype(np.float64) @ c2w[:3, :3].T + c2w[:3, 3]
    buf["wrist_w"][t] = jw[0]
    buf["ee_pose"][t] = np.array(
        [jw[0, 0], jw[0, 1], jw[0, 2], 1.0, 0.0, 0.0, 0.0], dtype=np.float32
    )
    buf["grip"][t] = np.float32(np.clip(np.linalg.norm(jw[4] - jw[8]), 0.0, 0.15))
    return True


def _run_pool(
    fn: Any, items: list[Any], init_fn: Any, ctx: dict[str, Any], workers: int
) -> list[Any]:
    """Run ``fn`` over ``enumerate(items)`` sequentially or via a spawn worker pool."""
    if workers <= 1 or len(items) <= 2:
        init_fn(ctx)
        return [fn(it) for it in enumerate(items)]
    with mp.get_context("spawn").Pool(
        min(workers, len(items)), init_fn, (ctx,)
    ) as pool:
        return list(pool.imap_unordered(fn, enumerate(items), 2))


def _save_real_obs_episode(
    out_path: Path,
    *,
    depth_m: np.ndarray,
    seg_id: np.ndarray,
    cam_k: np.ndarray,
    cam2world: np.ndarray,
    body_poses: np.ndarray,
    body_asset_refs: list[str],
    ee: dict[str, np.ndarray] | None = None,
    ee_pts: np.ndarray | None = None,
    ee_nrm: np.ndarray | None = None,
    ee_rad: np.ndarray | None = None,
    ee_val: np.ndarray | None = None,
    ee_pose: np.ndarray | None = None,
    grip: np.ndarray | None = None,
    contact_ee: np.ndarray | None = None,
    dt_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a canonical ``COND_OBSERVATIONAL`` real-world ``dynamics3d_raw_v2`` NPZ."""
    t_len = int(depth_m.shape[0])
    if ee is not None:
        ee_pts, ee_nrm, ee_rad = ee["ee_pts"], ee["ee_nrm"], ee["ee_rad"]
        ee_val, ee_pose, grip = ee["ee_val"], ee["ee_pose"], ee["grip"]
    assert (
        ee_pts is not None
        and ee_nrm is not None
        and ee_rad is not None
        and ee_val is not None
        and ee_pose is not None
        and grip is not None
    )
    if contact_ee is None:
        contact_ee = np.zeros(t_len, dtype=bool)
    depth_0p1mm = np.round(depth_m / rs.DEPTH_SCALE_M).astype(np.uint16)
    ep: dict[str, Any] = {
        "depth_0p1mm": depth_0p1mm,
        "seg_id": seg_id.astype(np.uint8),
        "cam_K": cam_k.astype(np.float32),
        "cam2world": cam2world.astype(np.float32),
        "body_poses": body_poses.astype(np.float32),
        "body_vel": _compute_body_vel(body_poses, dt_s),
        "body_asset_refs": np.asarray(body_asset_refs, dtype=str),
        "ee_pts_obs": ee_pts.astype(np.float32),
        "ee_normals_obs": ee_nrm.astype(np.float32),
        "ee_radii_obs": ee_rad.astype(np.float32),
        "ee_valid_obs": ee_val.astype(bool),
        "ee_pose_obs": ee_pose.astype(np.float32),
        "grip_obs": grip.astype(np.float32),
        "ee_pose_cmd": np.zeros_like(ee_pose, dtype=np.float32),
        "grip_cmd": np.zeros_like(grip, dtype=np.float32),
        "ee_pts_cmd": np.zeros_like(ee_pts, dtype=np.float32),
        "ee_normals_cmd": np.zeros_like(ee_nrm, dtype=np.float32),
        "ee_radii_cmd": np.zeros_like(ee_rad, dtype=np.float32),
        "ee_valid_cmd": np.zeros(t_len, dtype=bool),
        "contact_ee": contact_ee.astype(bool),
        "contact_obj_env": np.zeros(t_len, dtype=bool),
        "theta_act": np.zeros(6, dtype=np.float32),
        "has_theta_act": np.array(False, dtype=bool),
        "cond_mode": np.array(rs.COND_OBSERVATIONAL, dtype=np.uint8),
        "is_real_obs": np.bool_(True),
        "dt_s": np.array(dt_s, dtype=np.float32),
    }
    if extra:
        ep.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **ep)
    return ep


def _write_real_manifest_and_contract(
    out_dir: Path,
    *,
    source_dir: Path,
    split_name: str,
    dt_s: float,
    recs: list[dict[str, Any]],
    stats: dict[str, Any],
    groups: dict[str, dict[str, list[str]]],
    extra_manifest: dict[str, Any] | None = None,
    extra_contract: dict[str, Any] | None = None,
) -> None:
    """Write ``manifest.json`` and ``DATASET_CONTRACT.json`` for a real 4D dataset."""
    manifest: dict[str, Any] = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "dt_s": round(dt_s, 4),
        "depth_scale_m": rs.DEPTH_SCALE_M,
        "img_hw": [rs.IMG_H, rs.IMG_W],
        "splits": {split_name: [r["path"] for r in recs]},
        **groups,
        "episodes": recs,
        "stats": stats,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    contract: dict[str, Any] = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "source_dataset": str(source_dir),
        "storage_format": "uncompressed_npz",
        "zero_rgb": True,
        "is_real_obs": True,
        "isotropic_crop": True,
        "cond_mode": rs.COND_OBSERVATIONAL,
        "depth_clip_m": [_MIN_DEPTH_M, _MAX_DEPTH_M],
        "seg_id_contract": {
            "static": rs.SEG_STATIC,
            "agent": rs.SEG_AGENT,
            "objects_start": rs.SEG_OBJ_START,
            "ignore": rs.SEG_IGNORE,
            "inference_allowed_seg_values": [rs.SEG_AGENT],
        },
    }
    if extra_contract:
        contract.update(extra_contract)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (out_dir / "DATASET_CONTRACT.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )


def _remap_seg(raw_seg: np.ndarray, ordered_yids: list[int]) -> np.ndarray:
    out = np.full(raw_seg.shape, rs.SEG_STATIC, dtype=np.uint8)
    out[raw_seg == 255] = rs.SEG_AGENT
    for rank, yid in enumerate(ordered_yids, start=1):
        out[raw_seg == yid] = np.uint8(rs.obj_id_to_seg_id(rank))
    return out


def _group_capture_cameras(
    cams: list[str], ext: dict[str, Any], views_per_ep: int
) -> list[list[str]]:
    if views_per_ep <= 1:
        return [[c] for c in cams]
    n = len(cams)
    if n < views_per_ep:
        return []
    t_tag_inv = np.linalg.inv(_mat4(ext["apriltag"]))
    pos = np.stack([(t_tag_inv @ _mat4(ext[c]))[:3, 3] for c in cams], axis=0)
    ctr = pos[:, :2].mean(axis=0)
    ordered = [
        cams[i] for i in np.argsort(np.arctan2(pos[:, 1] - ctr[1], pos[:, 0] - ctr[0]))
    ]
    n_groups = n // views_per_ep
    step = (n - n_groups) // (views_per_ep - 1)
    return [
        [ordered[g + k * step] for k in range(views_per_ep)] for g in range(n_groups)
    ]


def _discover_tasks(
    raw: Path, cal: Path, views_per_ep: int, subjects: set[str] | None
) -> list[dict[str, Any]]:
    cap_entries: list[tuple[str, str, Path, list[str]]] = []
    manifest_p = raw / "MANIFEST.json"
    if manifest_p.is_file():
        by_cap: dict[str, list[str]] = defaultdict(list)
        for s in json.loads(manifest_p.read_text(encoding="utf-8"))["sequences"]:
            by_cap[s["capture"]].append(s["camera_serial"])
        sub_dirs = [p for p in sorted(raw.iterdir()) if p.is_dir()]
        for cname, cams in by_cap.items():
            cap_dir = next(
                (p / cname for p in sub_dirs if (p / cname / "meta.yml").is_file()),
                None,
            )
            if cap_dir is None or (subjects and cap_dir.parent.name not in subjects):
                continue
            cap_entries.append((cap_dir.parent.name, cname, cap_dir, cams))
    else:
        for subj_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
            if subjects and subj_dir.name not in subjects:
                continue
            for cap_dir in sorted(subj_dir.iterdir()):
                if not (cap_dir / "meta.yml").is_file():
                    continue
                meta = yaml.safe_load(
                    (cap_dir / "meta.yml").read_text(encoding="utf-8")
                )
                cams = [str(c) for c in meta["serials"] if (cap_dir / str(c)).is_dir()]
                cap_entries.append((subj_dir.name, cap_dir.name, cap_dir, cams))

    tasks: list[dict[str, Any]] = []
    ext_cache: dict[str, dict[str, Any]] = {}
    for subj, cname, cap_dir, cams in cap_entries:
        meta = yaml.safe_load((cap_dir / "meta.yml").read_text(encoding="utf-8"))
        ext_id = str(meta["extrinsics"])
        if ext_id not in ext_cache:
            ext_cache[ext_id] = yaml.load(
                (cal / f"extrinsics_{ext_id}/extrinsics.yml").read_text(
                    encoding="utf-8"
                ),
                Loader=yaml.FullLoader,
            )["extrinsics"]
        for gi, group in enumerate(
            _group_capture_cameras(cams, ext_cache[ext_id], views_per_ep)
        ):
            tasks.append(
                {
                    "subject_id": subj,
                    "capture": cname,
                    "cap_dir": str(cap_dir),
                    "cameras": group,
                    "sequence_id": f"{cname}/{'+'.join(group)}",
                    "view_group_idx": gi,
                }
            )
    return tasks


def _convert_episode(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, seq = task
    out, cal = Path(_CTX["out_dir"]), Path(_CTX["calib_dir"])
    cap_dir, cname, cams = Path(seq["cap_dir"]), seq["capture"], seq["cameras"]
    n_v = len(cams)
    meta = yaml.safe_load((cap_dir / "meta.yml").read_text(encoding="utf-8"))
    ycb_ids = [int(y) for y in meta["ycb_ids"]]
    gi = int(meta["ycb_grasp_ind"])
    order = [gi] + [i for i in range(len(ycb_ids)) if i != gi]
    ordered_yids = [ycb_ids[i] for i in order]
    asset_refs = [_CTX["ycb_names"][yid] for yid in ordered_yids]
    handedness = str(meta.get("mano_sides", ["right"])[0])
    m_obj = len(ordered_yids)

    ext = yaml.load(
        (cal / f"extrinsics_{meta['extrinsics']}/extrinsics.yml").read_text(
            encoding="utf-8"
        ),
        Loader=yaml.FullLoader,
    )["extrinsics"]
    t_tag_inv = np.linalg.inv(_mat4(ext["apriltag"]))
    t_tcs = [t_tag_inv @ _mat4(ext[c]) for c in cams]
    k_ins = []
    for c in cams:
        ci = yaml.load(
            (cal / f"intrinsics/{c}_640x480.yml").read_text(encoding="utf-8"),
            Loader=yaml.FullLoader,
        )["color"]
        k_ins.append(
            np.array(
                [
                    [ci["fx"], 0.0, ci["ppx"]],
                    [0.0, ci["fy"], ci["ppy"]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )

    f_ids = list(range(0, int(meta["num_frames"]), int(_CTX["stride"])))
    t_len, dt_s, h_out, w_out = (
        len(f_ids),
        float(_CTX["stride"]) / 30.0,
        rs.IMG_H,
        rs.IMG_W,
    )
    depth_m = np.zeros((t_len, n_v, h_out, w_out), dtype=np.float32)
    seg_id = np.zeros((t_len, n_v, h_out, w_out), dtype=np.uint8)
    cam_k = np.zeros((n_v, 3, 3), dtype=np.float32)
    cam2world = np.zeros((t_len, n_v, 4, 4), dtype=np.float32)
    for vi, t_tc in enumerate(t_tcs):
        cam2world[:, vi] = t_tc.astype(np.float32)

    body_poses = np.zeros((t_len, m_obj, 7), dtype=np.float32)
    ee_pts = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_rad = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    ee_val = np.zeros(t_len, dtype=bool)
    ee_pose = np.zeros((t_len, 7), dtype=np.float32)
    grip = np.zeros(t_len, dtype=np.float32)
    contact_ee = np.zeros(t_len, dtype=bool)
    wrist_w = np.zeros((t_len, 3), dtype=np.float64)
    crop_boxes: list[tuple[int, int, int, int] | None] = [None] * n_v

    for t, fi in enumerate(f_ids):
        obj_surf_w: list[np.ndarray] = []
        pose_done, hand_done = False, False
        for vi, cam in enumerate(cams):
            cam_dir = cap_dir / cam
            d_raw = cv2.imread(
                str(cam_dir / f"aligned_depth_to_color_{fi:06d}.png"),
                cv2.IMREAD_UNCHANGED,
            )
            if crop_boxes[vi] is None:
                cam_k[vi], crop_boxes[vi] = _cropped_k_matrix(
                    k_ins[vi], d_raw.shape[0], d_raw.shape[1], h_out, w_out
                )
            x0, y0, wc, hc = crop_boxes[vi]  # type: ignore[misc]
            dm = (
                cv2.resize(
                    d_raw[y0 : y0 + hc, x0 : x0 + wc],
                    (w_out, h_out),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)
                * 1e-3
            )
            valid_d = (dm > _MIN_DEPTH_M) & (dm < _MAX_DEPTH_M) & np.isfinite(dm)
            depth_m[t, vi] = np.where(valid_d, dm, 0.0)

            lbl = np.load(cam_dir / f"labels_{fi:06d}.npz")
            s_rs = cv2.resize(
                lbl["seg"][y0 : y0 + hc, x0 : x0 + wc],
                (w_out, h_out),
                interpolation=cv2.INTER_NEAREST,
            )
            seg_id[t, vi] = _remap_seg(s_rs, ordered_yids)

            t_tc = t_tcs[vi]
            if not pose_done:
                for m_i, raw_i in enumerate(order):
                    p_tbl = t_tc @ _mat4(lbl["pose_y"][raw_i])
                    body_poses[t, m_i, :3] = p_tbl[:3, 3].astype(np.float32)
                    body_poses[t, m_i, 3:7] = _rot_to_quat_wxyz(p_tbl[:3, :3]).astype(
                        np.float32
                    )
                    obj_surf_w.append(
                        _CTX["cad"][ordered_yids[m_i]] @ p_tbl[:3, :3].T + p_tbl[:3, 3]
                    )
                pose_done = True

            if not hand_done:
                pts32, nrm32, rad32, ok = mano_joints_to_boundary32(
                    lbl["joint_3d"][0],
                    transform=t_tc,
                    handedness=handedness,  # type: ignore[arg-type]
                )
                if ok:
                    ee_val[t], ee_pts[t], ee_nrm[t], ee_rad[t] = (
                        True,
                        pts32,
                        nrm32,
                        rad32,
                    )
                    jt = (
                        lbl["joint_3d"][0].astype(np.float64) @ t_tc[:3, :3].T
                        + t_tc[:3, 3]
                    )
                    wrist_w[t] = jt[0]
                    ee_pose[t] = np.array(
                        [jt[0, 0], jt[0, 1], jt[0, 2], 1.0, 0.0, 0.0, 0.0],
                        dtype=np.float32,
                    )
                    grip[t] = np.float32(
                        np.clip(np.linalg.norm(jt[4] - jt[8]), 0.0, 0.15)
                    )
                    tree = cKDTree(np.vstack(obj_surf_w))
                    contact_ee[t] = bool(
                        float(tree.query(pts32)[0].min()) <= _CONTACT_THRESH_M
                    )
                    hand_done = True

    _apply_forearm_ignore_mask(depth_m, seg_id, cam_k, cam2world, wrist_w, ee_val)
    rel = f"{_CTX['split']}/b{idx // 100:03d}/ep_{idx:05d}.npz"
    op = out / rel
    ep = _save_real_obs_episode(
        op,
        depth_m=depth_m,
        seg_id=seg_id,
        cam_k=cam_k,
        cam2world=cam2world,
        body_poses=body_poses,
        body_asset_refs=asset_refs,
        ee_pts=ee_pts,
        ee_nrm=ee_nrm,
        ee_rad=ee_rad,
        ee_val=ee_val,
        ee_pose=ee_pose,
        grip=grip,
        contact_ee=contact_ee,
        dt_s=dt_s,
        extra={
            "body_ycb_ids": np.asarray(ordered_yids, dtype=np.int32),
            "capture_id": np.array(cname),
            "subject_id": np.array(seq["subject_id"]),
            "ycb_id": np.array(ordered_yids[0], dtype=np.int32),
            "camera_serial": np.array(",".join(cams)),
            "camera_serials": np.asarray(cams, dtype=str),
        },
    )

    pv = ee_val[:-1] & ee_val[1:]
    ee_step_mm = (
        np.linalg.norm(ee_pts[1:][pv] - ee_pts[:-1][pv], axis=-1) * 1000.0
        if pv.any()
        else np.zeros(0, dtype=np.float32)
    )
    nan_count = sum(
        int(np.isnan(v).sum())
        for v in ep.values()
        if np.issubdtype(v.dtype, np.floating)
    )
    d_q = ep["depth_0p1mm"]
    valid_px = int((d_q > 0).sum())
    ignore_px = int(((seg_id == rs.SEG_IGNORE) & (d_q > 0)).sum())
    return {
        "path": rel,
        "sequence_id": seq["sequence_id"],
        "subject_id": seq["subject_id"],
        "capture_id": cname,
        "camera_serial": ",".join(cams),
        "num_views": n_v,
        "ycb_id": int(ordered_yids[0]),
        "body_ycb_ids": ordered_yids,
        "body_asset_refs": asset_refs,
        "num_frames": t_len,
        "bytes": int(op.stat().st_size),
        "ee_valid_frames": int(ee_val.sum()),
        "contact_frames": int(contact_ee.sum()),
        "ee_step_p50_mm": round(float(np.median(ee_step_mm)), 3)
        if ee_step_mm.size
        else None,
        "max_depth_m": round(float(d_q.max()) * rs.DEPTH_SCALE_M, 4),
        "seg_ignore_ratio": round(ignore_px / max(valid_px, 1), 4),
        "nan_count": nan_count,
    }


def _init_worker(ctx: dict[str, Any]) -> None:
    global _CTX
    _CTX = ctx
    mdirs = sorted(p for p in Path(ctx["models_dir"]).iterdir() if p.is_dir())
    cad, names = {}, {}
    for yid, mdir in enumerate(mdirs, start=1):
        names[yid] = mdir.name
        mesh = trimesh.load(mdir / "textured_simple.obj", force="mesh", process=False)
        pts, _ = trimesh.sample.sample_surface(mesh, 1024, seed=yid)
        cad[yid] = pts.astype(np.float64)
    _CTX["cad"], _CTX["ycb_names"] = cad, names


def main(argv: list[str] | None = None) -> None:
    """Convert DexYCB sequences into uncompressed ``dynamics3d_raw_v2`` episodes."""
    ap = argparse.ArgumentParser()
    base = "/mnt/public/daibo/pickup/datasets"
    ap.add_argument(
        "--input-dir", type=Path, default=Path(f"{base}/real_human_rgbd_eval")
    )
    ap.add_argument(
        "--output-dir", type=Path, default=Path(f"{base}/real_human_rgbd_eval_v2")
    )
    ap.add_argument("--calib-dir", type=Path, default=None)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--split-name", default="val_real_human")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--views-per-ep", type=int, default=1)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args(argv)

    if args.views_per_ep < 1:
        raise ValueError(f"--views-per-ep must be >= 1, got {args.views_per_ep}")
    raw, out = args.input_dir.resolve(), args.output_dir.resolve()
    cal = (args.calib_dir or (raw / "calibration")).resolve()
    models = (args.models_dir or (raw / "models")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subjects = {s.strip() for s in args.subjects.split(",") if s.strip()} or None
    tasks = _discover_tasks(raw, cal, int(args.views_per_ep), subjects)
    if not tasks:
        raise RuntimeError(f"Zero DexYCB tasks found in {raw} (subjects={subjects})")
    if args.max_episodes > 0:
        tasks = tasks[: args.max_episodes]

    ctx = {
        "raw_dir": str(raw),
        "calib_dir": str(cal),
        "models_dir": str(models),
        "out_dir": str(out),
        "stride": int(args.stride),
        "split": str(args.split_name),
    }
    t0 = time.perf_counter()
    if args.workers <= 1 or len(tasks) <= 2:
        _init_worker(ctx)
        recs = [_convert_episode(it) for it in enumerate(tasks)]
    else:
        n_w = min(int(args.workers), len(tasks))
        with mp.get_context("spawn").Pool(n_w, _init_worker, (ctx,)) as pool:
            recs = list(pool.imap_unordered(_convert_episode, enumerate(tasks), 2))
    recs.sort(key=lambda r: r["path"])

    by_cap: dict[str, list[str]] = defaultdict(list)
    by_ycb: dict[str, list[str]] = defaultdict(list)
    by_subj: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        by_cap[r["capture_id"]].append(r["path"])
        by_ycb[str(r["ycb_id"])].append(r["path"])
        by_subj[r["subject_id"]].append(r["path"])

    p50s = [r["ee_step_p50_mm"] for r in recs if r["ee_step_p50_mm"] is not None]
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "episodes": len(recs),
        "views_per_ep": int(args.views_per_ep),
        "unique_captures": len(by_cap),
        "unique_subjects": sorted(by_subj),
        "unique_target_ycbs": len(by_ycb),
        "total_frames": sum(r["num_frames"] for r in recs),
        "total_bytes": sum(r["bytes"] for r in recs),
        "nan_count": sum(r["nan_count"] for r in recs),
        "max_depth_m": max((r["max_depth_m"] for r in recs), default=0.0),
        "mean_seg_ignore_ratio": round(
            float(np.mean([r["seg_ignore_ratio"] for r in recs])), 4
        ),
        "ee_valid_ratio": round(
            sum(r["ee_valid_frames"] for r in recs)
            / max(sum(r["num_frames"] for r in recs), 1),
            4,
        ),
        "contact_ratio": round(
            sum(r["contact_frames"] for r in recs)
            / max(sum(r["num_frames"] for r in recs), 1),
            4,
        ),
        "ee_step_p50_mm_median": round(float(np.median(p50s)), 3) if p50s else None,
    }
    _write_real_manifest_and_contract(
        out,
        source_dir=raw,
        split_name=args.split_name,
        dt_s=args.stride / 30.0,
        recs=recs,
        stats=stats,
        groups={
            "groups_by_subject": dict(sorted(by_subj.items())),
            "groups_by_capture": dict(sorted(by_cap.items())),
            "groups_by_ycb_id": dict(sorted(by_ycb.items(), key=lambda kv: int(kv[0]))),
        },
        extra_manifest={"views_per_ep": int(args.views_per_ep)},
        extra_contract={
            "models_dir": str(models),
            "views_per_ep": int(args.views_per_ep),
            "split_grouping_keys": ["subject_id", "capture_id", "ycb_id"],
        },
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
