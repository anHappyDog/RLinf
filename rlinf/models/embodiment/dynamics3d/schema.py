# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Canonical 3D dynamics schema constants, SE(3) math, and surface primitives."""

from __future__ import annotations

import math

import numpy as np
import torch

DT_S: float = 0.066
IMG_H: int = 180
IMG_W: int = 320
DEPTH_SCALE_M: float = 1e-4
NUM_EE_PTS: int = 32
MIN_DEPTH_M: float = 0.05
MAX_DEPTH_M: float = 2.50

COND_PASSIVE: int = 0
COND_OBSERVATIONAL: int = 1
COND_INTERVENTIONAL: int = 2

SEG_STATIC: int = 0
SEG_AGENT: int = 1
SEG_OBJ_START: int = 2
SEG_IGNORE: int = 255

EE_MODE_PARALLEL_JAW: str = "parallel_jaw"
EE_MODE_POKER: str = "poker"
EE_MODE_HAND_PROXY: str = "hand_proxy"
EE_MODES: tuple[str, ...] = (
    EE_MODE_PARALLEL_JAW,
    EE_MODE_POKER,
    EE_MODE_HAND_PROXY,
)

PALM_HALF_X: float = 0.024
PALM_HALF_Y: float = 0.036
HAND_PALM_HALF_Y: float = 0.044
FINGER_HALF_X: float = 0.010
FINGER_THICK_Y: float = 0.012
POKER_RADIUS: float = 0.010


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(..., 4)`` in ``(w, x, y, z)`` order to ``(..., 3, 3)``."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    r1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    r2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([r0, r1, r2], axis=-2)


def quat_wxyz_to_rotmat_torch(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 4)`` ``(w, x, y, z)`` quaternion tensor to ``(..., 3, 3)`` in FP32."""
    q = quat_wxyz.float()
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    r1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    r2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def exp_so3(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues map ``(..., 3) -> (..., 3, 3)`` rotation matrix in FP32."""
    w = omega.float()
    theta = torch.linalg.norm(w, dim=-1, keepdim=True)
    t2 = theta * theta
    small = theta < 1e-4
    a = torch.where(small, 1.0 - t2 / 6.0, torch.sin(theta) / theta.clamp_min(1e-8))
    b = torch.where(
        small, 0.5 - t2 / 24.0, (1.0 - torch.cos(theta)) / t2.clamp_min(1e-8)
    )
    wx, wy, wz = w.unbind(dim=-1)
    zero = torch.zeros_like(wx)
    k = torch.stack(
        (
            torch.stack((zero, -wz, wy), dim=-1),
            torch.stack((wz, zero, -wx), dim=-1),
            torch.stack((-wy, wx, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=w.device, dtype=torch.float32).expand_as(k)
    return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * (k @ k)


def _palm_corners(
    palm_half_y: float, finger_len: float, palm_half_z: float
) -> tuple[np.ndarray, np.ndarray]:
    z0, z1 = float(finger_len), float(finger_len + 2.0 * palm_half_z)
    pts, nrms = [], []
    for sx in (-PALM_HALF_X, PALM_HALF_X):
        for sy in (-palm_half_y, palm_half_y):
            for sz, nz in ((z0, -1.0), (z1, 1.0)):
                pts.append([sx, sy, sz])
                v = np.array([math.copysign(1.0, sx), math.copysign(1.0, sy), nz])
                nrms.append(v / np.linalg.norm(v))
    return np.asarray(pts, dtype=np.float64), np.asarray(nrms, dtype=np.float64)


def ee_surface_from_pose(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    grip_w: float | np.ndarray,
    finger_len: float = 0.064,
    palm_half_z: float = 0.014,
    ee_mode: str = EE_MODE_PARALLEL_JAW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 32 boundary primitives ``(pts, normals, radii)`` in world frame."""
    if ee_mode not in EE_MODES:
        raise ValueError(f"Unknown ee_mode: {ee_mode!r}")
    pos_arr = np.asarray(pos, dtype=np.float64)
    quat_arr = np.asarray(quat_wxyz, dtype=np.float64)
    single = pos_arr.ndim == 1
    if single:
        pos_b, quat_b = pos_arr[None, :], quat_arr[None, :]
        gw_b = np.asarray([grip_w], dtype=np.float64)
    else:
        lead = pos_arr.shape[:-1]
        pos_b = pos_arr.reshape(-1, 3)
        quat_b = np.broadcast_to(quat_arr, (*lead, 4)).reshape(-1, 4)
        gw_b = np.broadcast_to(np.asarray(grip_w, dtype=np.float64), lead).reshape(-1)
    n = pos_b.shape[0]
    lp = np.empty((n, NUM_EE_PTS, 3), dtype=np.float64)
    ln = np.empty((n, NUM_EE_PTS, 3), dtype=np.float64)
    rad = np.empty((n, NUM_EE_PTS), dtype=np.float64)
    py = HAND_PALM_HALF_Y if ee_mode == EE_MODE_HAND_PROXY else PALM_HALF_Y
    p_pts, p_nrm = _palm_corners(py, finger_len, palm_half_z)
    lp[:, :8, :], ln[:, :8, :] = p_pts[None], p_nrm[None]
    rad[:, :8] = 0.015 if ee_mode == EE_MODE_HAND_PROXY else palm_half_z
    half_w, idx = 0.5 * np.maximum(gw_b, 0.0), 8
    if ee_mode == EE_MODE_POKER:
        for zf in (0.15, 0.55, 0.90):
            for ang in np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False):
                ca, sa = math.cos(float(ang)), math.sin(float(ang))
                lp[:, idx] = (POKER_RADIUS * ca, POKER_RADIUS * sa, zf * finger_len)
                ln[:, idx], rad[:, idx] = (ca, sa, 0.0), POKER_RADIUS
                idx += 1
        for tx in (0.0, 0.006, -0.006):
            lp[:, idx], ln[:, idx], rad[:, idx] = (
                (tx, 0.0, 0.0),
                (0.0, 0.0, -1.0),
                POKER_RADIUS,
            )
            idx += 1
    elif ee_mode == EE_MODE_HAND_PROXY:
        for fx, sgn, thick, r in (
            (0.016, 1.0, 0.016, 0.008),
            (-0.016, 1.0, 0.016, 0.008),
            (0.0, -1.0, 0.018, 0.009),
        ):
            for sz in (0.0, 0.33 * finger_len, 0.67 * finger_len, float(finger_len)):
                for oy, ns in ((0.0, -sgn), (thick, sgn)):
                    lp[:, idx, 0], lp[:, idx, 1], lp[:, idx, 2] = (
                        fx,
                        sgn * (half_w + oy),
                        sz,
                    )
                    ln[:, idx], rad[:, idx] = (0.0, ns, 0.0), r
                    idx += 1
    else:
        for sgn in (1.0, -1.0):
            for sx in (-FINGER_HALF_X, FINGER_HALF_X):
                for sz in (0.0, 0.5 * finger_len, float(finger_len)):
                    for oy, ns in ((0.0, -sgn), (FINGER_THICK_Y, sgn)):
                        lp[:, idx, 0], lp[:, idx, 1], lp[:, idx, 2] = (
                            sx,
                            sgn * (half_w + oy),
                            sz,
                        )
                        ln[:, idx], rad[:, idx] = (0.0, ns, 0.0), 0.5 * FINGER_THICK_Y
                        idx += 1
    rot = quat_wxyz_to_rotmat(quat_b)
    wp = np.einsum("nij,nkj->nki", rot, lp) + pos_b[:, None, :]
    wn = np.einsum("nij,nkj->nki", rot, ln)
    wn /= np.maximum(np.linalg.norm(wn, axis=-1, keepdims=True), 1e-12)
    if single:
        return (
            wp[0].astype(np.float32),
            wn[0].astype(np.float32),
            rad[0].astype(np.float32),
        )
    lead = pos_arr.shape[:-1]
    return (
        wp.reshape(*lead, NUM_EE_PTS, 3).astype(np.float32),
        wn.reshape(*lead, NUM_EE_PTS, 3).astype(np.float32),
        rad.reshape(*lead, NUM_EE_PTS).astype(np.float32),
    )
