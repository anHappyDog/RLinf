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

"""Raw-physics Stage 1 V2 schema constants and unified 6-DoF boundary primitives."""

from __future__ import annotations

import math

import numpy as np

RAW_SCHEMA_VERSION: str = "dynamics3d_raw_v2"

DT_S: float = 0.066
SIM_TIMESTEP_S: float = 0.001
SUBSTEPS_PER_FRAME: int = max(1, round(DT_S / SIM_TIMESTEP_S))  # 66 substeps/frame
EPISODE_LEN: int = 24
IMG_H: int = 180
IMG_W: int = 320
DEPTH_SCALE_M: float = 1e-4  # uint16 quantization at 0.1 mm
NUM_EE_PTS: int = 32
NUM_VIEWS: int = 3

# Non-mixable boundary-conditioning modes.
COND_PASSIVE: int = 0
COND_OBSERVATIONAL: int = 1
COND_INTERVENTIONAL: int = 2

# Canonical segmentation IDs (1-indexed objects map to seg_id = obj_id + 1).
SEG_STATIC: int = 0
SEG_AGENT: int = 1
SEG_OBJ_START: int = 2
SEG_IGNORE: int = (
    255  # Unsupervised unknown/unmasked foreground (e.g. human arm/torso).
)

# Stage 1 V2 physical interaction types.
INTERACTION_PASSIVE_FREE: int = 0
INTERACTION_PUSH_TOPPLE: int = 1
INTERACTION_GRASP_LIFT_SLIP: int = 2
INTERACTION_ARTICULATED: int = 3
INTERACTION_STACK_JAM: int = 4

INTERACTION_NAMES: dict[int, str] = {
    INTERACTION_PASSIVE_FREE: "passive_free",
    INTERACTION_PUSH_TOPPLE: "push_topple",
    INTERACTION_GRASP_LIFT_SLIP: "grasp_lift_slip",
    INTERACTION_ARTICULATED: "articulated",
    INTERACTION_STACK_JAM: "stack_jam",
}

# Procedural articulated geometry families.
ART_SLIDE_DRAWER: str = "slide_drawer"
ART_HINGE_DOOR: str = "hinge_door"
ART_HINGE_LID: str = "hinge_lid"
ART_TRANSVERSE_SLIDE: str = "transverse_slide"
ARTICULATED_SUBTYPES: tuple[str, ...] = (
    ART_SLIDE_DRAWER,
    ART_HINGE_DOOR,
    ART_HINGE_LID,
    ART_TRANSVERSE_SLIDE,
)

# End-effector contact morphology modes.
EE_MODE_PARALLEL_JAW: str = "parallel_jaw"
EE_MODE_POKER: str = "poker"
EE_MODE_HAND_PROXY: str = "hand_proxy"
EE_MODES: tuple[str, ...] = (
    EE_MODE_PARALLEL_JAW,
    EE_MODE_POKER,
    EE_MODE_HAND_PROXY,
)

# Canonical 6-DoF gripper palm/finger dimensions matching mujoco_scenes.py.
PALM_HALF_X: float = 0.024
PALM_HALF_Y: float = 0.036
HAND_PALM_HALF_Y: float = 0.044
FINGER_HALF_X: float = 0.010
FINGER_THICK_Y: float = 0.012
POKER_RADIUS: float = 0.010


def obj_id_to_seg_id(obj_id: int) -> int:
    """Map a 1-indexed object ID to its canonical segmentation ID."""
    if obj_id < 1:
        raise ValueError(f"obj_id must be >= 1, got {obj_id}")
    return obj_id + 1


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(..., 4)`` in ``(w, x, y, z)`` order to ``(..., 3, 3)``."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def euler_zyx_to_quat_wxyz(
    rz: float | np.ndarray,
    ry: float | np.ndarray,
    rx: float | np.ndarray,
) -> np.ndarray:
    """Convert intrinsic Z-Y-X Euler angles (rad) to ``(w, x, y, z)`` quaternion.

    Matches MuJoCo sequential body hinges ``ee_rz -> ee_ry -> ee_rx`` (``Rz @ Ry @ Rx``).
    """
    rz_a, ry_a, rx_a = (
        np.asarray(rz, dtype=np.float64),
        np.asarray(ry, dtype=np.float64),
        np.asarray(rx, dtype=np.float64),
    )
    cz, sz = np.cos(0.5 * rz_a), np.sin(0.5 * rz_a)
    cy, sy = np.cos(0.5 * ry_a), np.sin(0.5 * ry_a)
    cx, sx = np.cos(0.5 * rx_a), np.sin(0.5 * rx_a)
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    q = np.stack([w, x, y, z], axis=-1)
    return np.where(q[..., :1] < 0.0, -q, q)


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
    """Compute 32 unified boundary primitives ``(pts, normals, radii)`` in world frame.

    Args:
        pos: World fingertip TCP position, shape ``(3,)`` or ``(..., 3)``.
        quat_wxyz: World orientation quaternion ``(w, x, y, z)``, shape ``(4,)`` or ``(..., 4)``.
        grip_w: Total inner-face opening width (m), scalar or shape ``(...,)``.
        finger_len: Finger length along local ``+Z`` from TCP to palm base (m).
        palm_half_z: Half-thickness of the palm along local ``+Z`` (m).
        ee_mode: ``"parallel_jaw"``, ``"poker"``, or ``"hand_proxy"``.

    Returns:
        Tuple ``(pts, normals, radii)`` in ``float32`` with shapes
        ``(..., 32, 3)``, ``(..., 32, 3)`` (unit outward normals), and ``(..., 32)``.
    """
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
    local_p = np.empty((n, NUM_EE_PTS, 3), dtype=np.float64)
    local_n = np.empty((n, NUM_EE_PTS, 3), dtype=np.float64)
    radii = np.empty((n, NUM_EE_PTS), dtype=np.float64)

    py = HAND_PALM_HALF_Y if ee_mode == EE_MODE_HAND_PROXY else PALM_HALF_Y
    p_pts, p_nrm = _palm_corners(py, finger_len, palm_half_z)
    local_p[:, :8, :] = p_pts[None, :, :]
    local_n[:, :8, :] = p_nrm[None, :, :]
    radii[:, :8] = 0.015 if ee_mode == EE_MODE_HAND_PROXY else palm_half_z

    half_w = 0.5 * np.maximum(gw_b, 0.0)
    idx = 8
    if ee_mode == EE_MODE_POKER:
        angles = np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False)
        for z_frac in (0.15, 0.55, 0.90):
            for ang in angles:
                ca, sa = math.cos(float(ang)), math.sin(float(ang))
                local_p[:, idx, :] = (
                    POKER_RADIUS * ca,
                    POKER_RADIUS * sa,
                    z_frac * finger_len,
                )
                local_n[:, idx, :] = (ca, sa, 0.0)
                radii[:, idx] = POKER_RADIUS
                idx += 1
        for tx, ty in ((0.0, 0.0), (0.006, 0.0), (-0.006, 0.0)):
            local_p[:, idx, :] = (tx, ty, 0.0)
            local_n[:, idx, :] = (0.0, 0.0, -1.0)
            radii[:, idx] = POKER_RADIUS
            idx += 1
    elif ee_mode == EE_MODE_HAND_PROXY:
        z_lvls = (0.0, 0.33 * finger_len, 0.67 * finger_len, float(finger_len))
        # 2 fingers on +Y (x = +-0.016, r = 0.008) + 1 opposing thumb on -Y (x = 0, r = 0.009).
        for fx, sgn, thick, rad in (
            (0.016, 1.0, 0.016, 0.008),
            (-0.016, 1.0, 0.016, 0.008),
            (0.0, -1.0, 0.018, 0.009),
        ):
            for sz in z_lvls:
                for oy, n_sgn in ((0.0, -sgn), (thick, sgn)):
                    local_p[:, idx, 0] = fx
                    local_p[:, idx, 1] = sgn * (half_w + oy)
                    local_p[:, idx, 2] = sz
                    local_n[:, idx, :] = (0.0, n_sgn, 0.0)
                    radii[:, idx] = rad
                    idx += 1
    else:
        f_zs = (0.0, 0.5 * finger_len, float(finger_len))
        for sgn in (1.0, -1.0):
            for sx in (-FINGER_HALF_X, FINGER_HALF_X):
                for sz in f_zs:
                    for oy, n_sgn in ((0.0, -sgn), (FINGER_THICK_Y, sgn)):
                        local_p[:, idx, 0] = sx
                        local_p[:, idx, 1] = sgn * (half_w + oy)
                        local_p[:, idx, 2] = sz
                        local_n[:, idx, :] = (0.0, n_sgn, 0.0)
                        radii[:, idx] = 0.5 * FINGER_THICK_Y
                        idx += 1

    rot = quat_wxyz_to_rotmat(quat_b)
    world_p = np.einsum("nij,nkj->nki", rot, local_p) + pos_b[:, None, :]
    world_n = np.einsum("nij,nkj->nki", rot, local_n)
    world_n /= np.maximum(np.linalg.norm(world_n, axis=-1, keepdims=True), 1e-12)
    if single:
        return (
            world_p[0].astype(np.float32),
            world_n[0].astype(np.float32),
            radii[0].astype(np.float32),
        )
    lead = pos_arr.shape[:-1]
    return (
        world_p.reshape(*lead, NUM_EE_PTS, 3).astype(np.float32),
        world_n.reshape(*lead, NUM_EE_PTS, 3).astype(np.float32),
        radii.reshape(*lead, NUM_EE_PTS).astype(np.float32),
    )
