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

"""6-DoF MuJoCo V2 interaction planners, settle gate, and substep contact accumulator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .mujoco_scenes import SceneLayout, build_scene_xml, extract_body_state
from .raw_schema import (
    ART_HINGE_DOOR,
    ART_HINGE_LID,
    ART_SLIDE_DRAWER,
    ART_TRANSVERSE_SLIDE,
    ARTICULATED_SUBTYPES,
    EE_MODE_HAND_PROXY,
    EE_MODE_POKER,
    EE_MODES,
    EPISODE_LEN,
    FINGER_THICK_Y,
    INTERACTION_ARTICULATED,
    INTERACTION_GRASP_LIFT_SLIP,
    INTERACTION_PASSIVE_FREE,
    INTERACTION_PUSH_TOPPLE,
    INTERACTION_STACK_JAM,
    POKER_RADIUS,
    SUBSTEPS_PER_FRAME,
    ee_surface_from_pose,
    euler_zyx_to_quat_wxyz,
)


@dataclass(frozen=True)
class SettleResult:
    """Outcome of the t=0 physical settle and penetration hard gate."""

    ok: bool
    min_contact_dist_m: float
    max_drift_m: float
    max_lin_vel_mps: float
    reason: str


@dataclass(frozen=True)
class ContactStats:
    """Interval contact statistics accumulated across all physics substeps in a frame."""

    contact_ee: bool
    contact_obj_env: bool
    contact_onset_substep: int
    contact_duration_s: float
    contact_impulse_sum_ns: float
    ee_impulse_sum_ns: float
    obj_env_impulse_sum_ns: float
    max_penetration_m: float


@dataclass(frozen=True)
class TrajectoryPlan:
    """Commanded 6-DoF end-effector trajectory over ``T`` frames."""

    xyz: np.ndarray  # [T, 3] float64
    euler_zyx: np.ndarray  # [T, 3] float64 (rz, ry, rx)
    quat_wxyz: np.ndarray  # [T, 4] float64
    grip_w: np.ndarray  # [T] float64 total opening width (m)
    behavior: str


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / max(float(np.linalg.norm(axis)), 1e-12)
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _interp(
    arr: np.ndarray,
    t0: int,
    t1: int,
    v0: np.ndarray | float,
    v1: np.ndarray | float,
    *,
    profile: str = "linear",
    arc: np.ndarray | None = None,
) -> None:
    a, b = max(0, t0), min(arr.shape[0] - 1, t1)
    if a > b:
        return
    denom = max(b - a, 1)
    for t in range(a, b + 1):
        u = (t - a) / denom
        if profile == "min_jerk" or profile == "curved":
            w = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        elif profile == "hesitate":
            if u < 0.38:
                s = u / 0.38
                w = 0.54 * (3.0 * s * s - 2.0 * s * s * s)
            elif u < 0.60:
                s = (u - 0.38) / 0.22
                w = 0.54 - 0.08 * math.sin(math.pi * s)
            else:
                s = (u - 0.60) / 0.40
                w = 0.54 + 0.46 * (3.0 * s * s - 2.0 * s * s * s)
        else:
            w = u
        val = v0 + (v1 - v0) * w
        if arc is not None and profile == "curved":
            val = val + (4.0 * u * (1.0 - u)) * arc
        arr[t] = val


def _ee_world_extents(
    rz: float, ry: float, rx: float, grip_w: float, layout: SceneLayout
) -> tuple[np.ndarray, np.ndarray]:
    """Return conservative world-frame ``(bmin, bmax)`` of the rotated gripper at origin."""
    q = euler_zyx_to_quat_wxyz(rz, ry, rx)
    pts, _, rad = ee_surface_from_pose(
        np.zeros(3, dtype=np.float64),
        q,
        grip_w,
        finger_len=layout.gripper.finger_len,
        palm_half_z=layout.gripper.palm_half_z,
        ee_mode=layout.gripper.ee_mode,
    )
    bmin = (pts - rad[:, None]).min(axis=0).astype(np.float64)
    bmax = (pts + rad[:, None]).max(axis=0).astype(np.float64)
    # Finger tips lie directly on z_local=0 without extra Z-padding beyond box/cyl bottom.
    bmin[2] = float(pts[:, 2].min())
    return bmin, bmax


def _wrist_cam_dz(ry: float, rx: float, w_pos: tuple[float, float, float]) -> float:
    """World-Z offset of the wrist camera relative to ``ee_base`` under ZYX ``(rz, ry, rx)``."""
    sy, cy = math.sin(ry), math.cos(ry)
    sx, cx = math.sin(rx), math.cos(rx)
    return -sy * w_pos[0] + cy * sx * w_pos[1] + cy * cx * w_pos[2]


def _safe_wrist_angles(
    z_min: float,
    ry: float,
    rx: float,
    layout: SceneLayout,
    *,
    allow_flip_ry: bool = True,
) -> tuple[float, float]:
    """Ensure wrist camera stays strictly above the table (``z > 0.036``) under ``(ry, rx)``."""
    z_floor = max(0.038, layout.table_z + 0.040)
    wp = layout.gripper.wrist_pos
    cands = [(ry, rx), (ry, -rx)]
    if allow_flip_ry:
        cands.extend([(-ry, rx), (-ry, -rx)])
    for cy_r, cx_r in cands:
        if z_min + _wrist_cam_dz(cy_r, cx_r, wp) >= z_floor:
            return cy_r, cx_r
    for sc in (0.75, 0.5, 0.25, 0.0):
        ry_s = ry * sc if allow_flip_ry else ry
        for cx_r in (rx * sc, -rx * sc, 0.0):
            if z_min + _wrist_cam_dz(ry_s, cx_r, wp) >= z_floor:
                return ry_s, cx_r
    return (0.0 if allow_flip_ry else ry), 0.0


def _clamp_traj_wrist_z(xyz: np.ndarray, eul: np.ndarray, layout: SceneLayout) -> None:
    """Enforce wrist-camera height clearance across every frame of a planned trajectory."""
    if not layout.gripper.enabled:
        return
    z_floor = max(0.038, layout.table_z + 0.040)
    wp = layout.gripper.wrist_pos
    for t in range(xyz.shape[0]):
        if (
            float(xyz[t, 2]) + _wrist_cam_dz(float(eul[t, 1]), float(eul[t, 2]), wp)
            < z_floor
        ):
            eul[t, 1], eul[t, 2] = _safe_wrist_angles(
                float(xyz[t, 2]),
                float(eul[t, 1]),
                float(eul[t, 2]),
                layout,
                allow_flip_ry=(abs(float(eul[t, 1])) < 1.15),
            )
            if (
                float(xyz[t, 2]) + _wrist_cam_dz(float(eul[t, 1]), float(eul[t, 2]), wp)
                < z_floor
            ):
                eul[t, 2] = 0.0
                if (
                    float(xyz[t, 2]) + _wrist_cam_dz(float(eul[t, 1]), 0.0, wp)
                    < z_floor
                ):
                    eul[t, 1] *= 0.5


def _body_xy_grasp_frame(
    m: mujoco.MjModel, d: mujoco.MjData, body_id: int
) -> tuple[float, float, float]:
    """Return ``(long_axis_yaw_rad, narrow_width_m, long_width_m)`` in world XY via 2D PCA."""
    xy = _body_world_points(m, d, body_id)[:, :2]
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    _, eigvecs = np.linalg.eigh(cov)
    long_v = eigvecs[:, 1]
    short_v = eigvecs[:, 0]
    proj_short = centered @ short_v
    proj_long = centered @ long_v
    narrow_w = float(proj_short.max() - proj_short.min())
    long_w = float(proj_long.max() - proj_long.min())
    return math.atan2(float(long_v[1]), float(long_v[0])), narrow_w, long_w


def _body_world_points(m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> np.ndarray:
    pts: list[np.ndarray] = []
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) != int(body_id):
            continue
        pos = d.geom_xpos[gid]
        rot = d.geom_xmat[gid].reshape(3, 3)
        gtype = int(m.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            adr, num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            pts.append(m.mesh_vert[adr : adr + num] @ rot.T + pos[None, :])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sx, sy, sz = m.geom_size[gid]
            corners = np.array(
                [
                    [a * sx, b * sy, c * sz]
                    for a in (-1, 1)
                    for b in (-1, 1)
                    for c in (-1, 1)
                ],
                dtype=np.float64,
            )
            pts.append(corners @ rot.T + pos[None, :])
        elif gtype in (
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        ):
            r, h = float(m.geom_size[gid, 0]), float(m.geom_size[gid, 1])
            hz = h + (r if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            corners = np.array(
                [
                    [a * r, b * r, c * hz]
                    for a in (-1, 1)
                    for b in (-1, 1)
                    for c in (-1, 1)
                ],
                dtype=np.float64,
            )
            pts.append(corners @ rot.T + pos[None, :])
        else:
            r = float(m.geom_size[gid, 0])
            pts.append(np.vstack([pos - r, pos + r]))
    if not pts:
        p = d.xpos[body_id].copy()
        return np.vstack([p - 0.02, p + 0.02])
    return np.vstack(pts)


def body_world_aabb(
    m: mujoco.MjModel, d: mujoco.MjData, body_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight world-frame ``(bb_min, bb_max)`` across all geoms on ``body_id``."""
    all_pts = _body_world_points(m, d, body_id)
    return all_pts.min(axis=0), all_pts.max(axis=0)


def verify_initial_settle(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    dynamic_body_ids: Sequence[int],
    passive_drop: bool = False,
) -> SettleResult:
    """Hard gate: zero initial penetration (>= -0.5 mm), drift < 0.5 mm, lin vel < 5 mm/s over 0.1 s."""
    chk = mujoco.MjData(m)
    chk.qpos[:] = d.qpos
    chk.qvel[:] = d.qvel
    if m.nu > 0:
        chk.ctrl[:] = d.ctrl
    mujoco.mj_forward(m, chk)

    min_d = min((float(chk.contact[i].dist) for i in range(chk.ncon)), default=0.0)
    if passive_drop:
        ok = min_d >= -0.0005
        return SettleResult(
            ok, min_d, 0.0, 0.0, "ok" if ok else f"initial_penetration={min_d:.5f}"
        )

    bids = [int(b) for b in dynamic_body_ids]
    p0 = {b: chk.xpos[b].copy() for b in bids}
    n_steps = max(50, round(0.1 / float(m.opt.timestep)))
    for _ in range(n_steps):
        mujoco.mj_step(m, chk)
        if chk.ncon > 0:
            step_min = min(float(chk.contact[i].dist) for i in range(chk.ncon))
            min_d = min(min_d, step_min)

    max_drift = max(
        (float(np.linalg.norm(chk.xpos[b] - p0[b])) for b in bids), default=0.0
    )
    max_vel = max((float(np.linalg.norm(chk.cvel[b, 3:])) for b in bids), default=0.0)
    reasons = []
    if min_d < -0.0005:
        reasons.append(f"penetration={min_d * 1000:.3f}mm")
    if max_drift >= 0.0005:
        reasons.append(f"drift={max_drift * 1000:.3f}mm")
    if max_vel >= 0.005:
        reasons.append(f"lin_vel={max_vel * 1000:.3f}mm/s")
    ok = len(reasons) == 0
    return SettleResult(
        ok, min_d, max_drift, max_vel, "ok" if ok else ",".join(reasons)
    )


def settle_scene_objects(
    m: mujoco.MjModel, d: mujoco.MjData, layout: SceneLayout, max_steps: int = 1800
) -> SettleResult:
    """Pre-settle dynamic objects cleanly before t=0 (no-op for passive_drop)."""
    bids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in layout.obj_bodies
    ]
    if layout.passive_drop:
        mujoco.mj_forward(m, d)
        return verify_initial_settle(m, d, bids, passive_drop=True)

    # Temporarily park gripper high while objects settle on the table.
    if layout.gripper.enabled:
        jz = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ee_z")
        park_z = 0.55 + layout.table_z
        d.qpos[m.jnt_qposadr[jz]] = park_z
        if m.nu >= 3:
            d.ctrl[2] = park_z
    mujoco.mj_forward(m, d)

    free_dofs: list[int] = []
    for jid in range(m.njnt):
        if m.jnt_type[jid] == int(mujoco.mjtJoint.mjJNT_FREE):
            adr = int(m.jnt_dofadr[jid])
            free_dofs.extend(range(adr, adr + 6))

    if free_dofs:
        quiet = 0
        for step in range(max_steps):
            mujoco.mj_step(m, d)
            max_v = float(np.max(np.abs(d.qvel[free_dofs])))
            # Gentle damping while objects tip onto stable faces; stronger once slow.
            damp = 0.992 if (step < 400 or max_v > 0.12) else 0.97
            d.qvel[free_dofs] *= damp
            min_d = min((float(d.contact[i].dist) for i in range(d.ncon)), default=0.0)
            if max_v < 0.002 and min_d >= -0.00045:
                quiet += 1
                if quiet >= 20:
                    break
            else:
                quiet = 0
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

    return verify_initial_settle(m, d, bids, passive_drop=False)


def step_interval_with_contacts(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    substeps: int,
    ee_gids: set[int],
    obj_gids: set[int],
    env_gids: set[int],
    table_gids: set[int] | None = None,
    active_table_vel_mps: float = 0.05,
) -> ContactStats:
    """Step ``substeps`` physics substeps and accumulate interval contact statistics."""
    dt = float(m.opt.timestep)
    if table_gids is None:
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        tbl_gids = {int(tid)} if tid >= 0 else set()
    else:
        tbl_gids = set(table_gids)

    contact_ee = False
    contact_obj_env = False
    onset = -1
    active_steps = 0
    ee_impulse_ns = 0.0
    obj_env_impulse_ns = 0.0
    max_pen = 0.0
    f6 = np.zeros(6, dtype=np.float64)
    has_ee = len(ee_gids) > 0

    for s in range(substeps):
        mujoco.mj_step(m, d)
        step_ee = False
        step_env = False
        for ci in range(d.ncon):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            is_ee_obj = (g1 in ee_gids and g2 in obj_gids) or (
                g2 in ee_gids and g1 in obj_gids
            )
            is_obj_obj = (g1 in obj_gids) and (g2 in obj_gids)
            is_obj_static = (g1 in obj_gids and g2 in env_gids) or (
                g2 in obj_gids and g1 in env_gids
            )
            is_obj_env = is_obj_obj or is_obj_static
            if not (is_ee_obj or is_obj_env):
                continue

            pen = max(0.0, -float(con.dist))
            if pen > max_pen:
                max_pen = pen

            mujoco.mj_contactForce(m, d, ci, f6)
            fn = float(f6[0])
            if fn <= 0.0:
                continue

            if is_ee_obj:
                step_ee = True
                ee_impulse_ns += fn * dt
            elif is_obj_env:
                is_table_only = is_obj_static and (
                    (g1 in tbl_gids and g2 in obj_gids)
                    or (g2 in tbl_gids and g1 in obj_gids)
                )
                if is_table_only:
                    og = g1 if g1 in obj_gids else g2
                    obid = int(m.geom_bodyid[og])
                    v_lin = d.cvel[obid, 3:]
                    v_ang = d.cvel[obid, :3]
                    v_pt = v_lin + np.cross(v_ang, con.pos - d.subtree_com[obid])
                    speed = max(
                        float(np.linalg.norm(v_lin)), float(np.linalg.norm(v_pt))
                    )
                    is_active = speed > active_table_vel_mps
                else:
                    is_active = True
                if is_active:
                    step_env = True
                    obj_env_impulse_ns += fn * dt
        if step_ee:
            contact_ee = True
            active_steps += 1
            if onset < 0:
                onset = s
        if step_env:
            contact_obj_env = True
            if not has_ee:
                active_steps += 1
                if onset < 0:
                    onset = s

    return ContactStats(
        contact_ee=contact_ee,
        contact_obj_env=contact_obj_env,
        contact_onset_substep=onset,
        contact_duration_s=active_steps * dt,
        contact_impulse_sum_ns=ee_impulse_ns + obj_env_impulse_ns,
        ee_impulse_sum_ns=ee_impulse_ns,
        obj_env_impulse_sum_ns=obj_env_impulse_ns,
        max_penetration_m=max_pen,
    )


def apply_initial_ee_pose(
    m: mujoco.MjModel, d: mujoco.MjData, plan: TrajectoryPlan, layout: SceneLayout
) -> None:
    """Initialize 6-DoF gripper joints and actuators cleanly to frame 0 of ``plan``."""
    if not layout.gripper.enabled:
        return
    vals = [
        ("ee_x", float(plan.xyz[0, 0])),
        ("ee_y", float(plan.xyz[0, 1])),
        ("ee_z", float(plan.xyz[0, 2])),
        ("ee_rz", float(plan.euler_zyx[0, 0])),
        ("ee_ry", float(plan.euler_zyx[0, 1])),
        ("ee_rx", float(plan.euler_zyx[0, 2])),
    ]
    if not layout.gripper.poker_mode:
        hw = 0.5 * float(plan.grip_w[0])
        vals.extend([("finger_l", hw), ("finger_r", hw)])
    for ci, (jn, v) in enumerate(vals):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        d.qpos[m.jnt_qposadr[jid]] = v
        d.ctrl[ci] = v
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def plan_trajectory(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    layout: SceneLayout,
    rng: np.random.Generator,
    t_len: int = EPISODE_LEN,
    mode_override: str | None = None,
    *,
    lift_h_override: float | None = None,
    t_release_override: int | None = None,
    firm_grasp: bool = False,
) -> TrajectoryPlan:
    """Plan a 6-DoF command trajectory for all 5 V2 interaction types."""
    xyz = np.zeros((t_len, 3), dtype=np.float64)
    eul = np.zeros((t_len, 3), dtype=np.float64)  # (rz, ry, rx)
    max_open = layout.gripper.max_open
    grip = np.full(t_len, max_open, dtype=np.float64)
    behavior = mode_override or layout.submode

    if (
        not layout.gripper.enabled
        or layout.interaction_type == INTERACTION_PASSIVE_FREE
    ):
        quats = euler_zyx_to_quat_wxyz(eul[:, 0], eul[:, 1], eul[:, 2])
        return TrajectoryPlan(xyz, eul, quats, np.zeros(t_len), behavior)

    if layout.gripper.ee_mode not in EE_MODES:
        raise ValueError(f"Unknown ee_mode: {layout.gripper.ee_mode!r}")

    fl = layout.gripper.finger_len
    tz = layout.table_z
    prim_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, layout.primary_body)
    bb_min, bb_max = body_world_aabb(m, d, prim_bid)
    center = 0.5 * (bb_min + bb_max)
    ext = bb_max - bb_min
    if layout.gripper.ee_mode == EE_MODE_POKER:
        f_ext_y = POKER_RADIUS
    elif layout.gripper.ee_mode == EE_MODE_HAND_PROXY:
        f_ext_y = 0.018
    else:
        f_ext_y = FINGER_THICK_Y + 0.002

    if layout.interaction_type == INTERACTION_PUSH_TOPPLE:
        grip[:] = 0.004
        profile = str(rng.choice(("linear", "min_jerk", "curved", "hesitate")))
        t_desc = int(rng.integers(3, 7))
        ry0 = math.radians(
            float(
                rng.uniform(45.0, 72.0)
                if rng.random() < 0.18
                else rng.uniform(-35.0, 45.0)
            )
        )
        rx0 = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 45.0)))
        push_extra = float(rng.uniform(0.085, 0.175))
        z_push = max(float(bb_min[2]) + 0.45 * float(ext[2]), tz + 0.010)
        if behavior == "high_com_topple":
            z_push = float(bb_min[2]) + 0.80 * float(ext[2])
        ry0, rx0 = _safe_wrist_angles(z_push, ry0, rx0, layout)
        ee_min, ee_max = _ee_world_extents(0.0, ry0, rx0, 0.004, layout)
        z_push = max(z_push, tz + 0.004 - float(ee_min[2]))
        eul[:, 1] = ry0
        eul[:, 2] = rx0

        if behavior in ("ecc_left", "ecc_right"):
            sgn = 1.0 if behavior == "ecc_left" else -1.0
            x_pre = float(bb_min[0]) - (float(ee_max[0]) + 0.020)
            y_off = float(center[1]) + sgn * max(0.32 * float(ext[1]), 0.014)
            # Identical t=0 pose for left_vs_right twins; diverge during descent before eccentric push.
            p0 = np.array([x_pre, float(center[1]), z_push + 0.042])
            p1 = np.array([x_pre, y_off, z_push])
            p2 = np.array(
                [
                    float(bb_max[0]) + push_extra,
                    float(center[1]) - sgn * 0.055,
                    z_push,
                ]
            )
            _interp(xyz, 0, t_desc, p0, p1, profile="linear")
            _interp(xyz, t_desc, t_len - 1, p1, p2, profile=profile)
        elif behavior == "push_into_wall":
            x_pre = float(bb_min[0]) - (float(ee_max[0]) + 0.022)
            p0 = np.array([x_pre, float(center[1]), z_push + 0.042])
            p1 = np.array([x_pre, float(center[1]), z_push])
            p2 = np.array([float(bb_max[0]) + 0.125, float(center[1]), z_push])
            _interp(xyz, 0, t_desc, p0, p1)
            _interp(xyz, t_desc, t_len - 1, p1, p2, profile=profile)
        elif behavior == "push_a_into_b" and layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sb_min, sb_max = body_world_aabb(m, d, sec_bid)
            sc = 0.5 * (sb_min + sb_max)
            d_xy = np.array([sc[0] - center[0], sc[1] - center[1], 0.0])
            u = d_xy / max(float(np.linalg.norm(d_xy)), 1e-6)
            r_rad = 0.5 * float(np.hypot(ext[0], ext[1]))
            ee_r = max(
                abs(float(ee_min[0])),
                abs(float(ee_max[0])),
                abs(float(ee_min[1])),
                abs(float(ee_max[1])),
            )
            p1 = np.array([center[0], center[1], z_push]) - (r_rad + ee_r + 0.016) * u
            p0 = p1 + np.array([0.0, 0.0, 0.044])
            p2 = np.array([sc[0], sc[1], z_push]) + 0.035 * u
            _interp(xyz, 0, t_desc, p0, p1)
            _interp(xyz, t_desc, t_len - 1, p1, p2, profile=profile)
        elif behavior == "pull_drag":
            # Pull / drag / hook free object back toward -X or sideways along +-Y.
            rz_g, obj_span, _ = _body_xy_grasp_frame(m, d, prim_bid)
            use_pinch_drag = (
                (not layout.gripper.poker_mode)
                and (obj_span <= max_open - 0.012)
                and bool(rng.random() < 0.5)
            )
            drag_dir = (
                np.array([-1.0, 0.0, 0.0])
                if rng.random() < 0.5
                else np.array([0.0, float(rng.choice([-1.0, 1.0])), 0.0])
            )
            drag_dist = float(rng.uniform(0.10, 0.18))
            if use_pinch_drag:
                eul[:, 0] = rz_g
                ry_d = math.radians(float(rng.uniform(-22.0, 28.0)))
                rx_d = math.radians(
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 32.0))
                )
                z_d = max(float(bb_min[2]) + 0.004, float(center[2]) - 0.006)
                ry_d, rx_d = _safe_wrist_angles(z_d, ry_d, rx_d, layout)
                e_min, _ = _ee_world_extents(rz_g, ry_d, rx_d, max_open, layout)
                z_d = max(z_d, tz + 0.004 - float(e_min[2]))
                eul[:, 1], eul[:, 2] = ry_d, rx_d
                pre = np.array([float(center[0]), float(center[1]), z_d + 0.048])
                gr = np.array([float(center[0]), float(center[1]), z_d])
                end = gr + drag_dist * drag_dir
                arc = np.array([0.0, 0.0, 0.0])
                if profile == "curved":
                    perp = np.array([-drag_dir[1], drag_dir[0], 0.0])
                    arc = float(rng.uniform(-0.035, 0.035)) * perp
                t_cl = min(t_desc + 2, 8)
                t_go = min(t_cl + 2, 10)
                t_rel = t_len - 3
                grip[:t_cl] = max_open
                grip[t_cl:t_rel] = 0.0
                grip[t_rel:] = max_open
                _interp(xyz, 0, t_desc, pre, gr)
                xyz[t_desc:t_go] = gr
                _interp(xyz, t_go, t_rel, gr, end, profile=profile, arc=arc)
                xyz[t_rel:] = end + np.array([0.0, 0.0, 0.020])
            else:
                # Hook behind far side of object and drag along table.
                u_back = -drag_dir
                ee_r = max(
                    abs(float(ee_min[0])),
                    abs(float(ee_max[0])),
                    abs(float(ee_min[1])),
                    abs(float(ee_max[1])),
                )
                obj_r = 0.5 * (float(ext[0]) if abs(u_back[0]) > 0.5 else float(ext[1]))
                p1 = (
                    np.array([center[0], center[1], z_push])
                    + (obj_r + ee_r + 0.018) * u_back
                )
                p0 = p1 + np.array([0.0, 0.0, 0.036])
                p2 = (
                    np.array([center[0], center[1], z_push])
                    + (obj_r + drag_dist) * drag_dir
                )
                arc = (
                    float(rng.uniform(-0.035, 0.035))
                    * np.array([-drag_dir[1], drag_dir[0], 0.0])
                    if profile == "curved"
                    else None
                )
                t_drag_start = min(
                    t_desc + (2 if layout.gripper.kp_xyz[2] < 260.0 else 1), 8
                )
                _interp(xyz, 0, t_desc, p0, p1)
                xyz[t_desc:t_drag_start] = p1
                _interp(xyz, t_drag_start, t_len - 1, p1, p2, profile=profile, arc=arc)
        else:  # center_push, high_com_topple, or null_hover (8-15 mm clearance)
            gap = float(rng.uniform(0.009, 0.014))
            # Exact rotated gripper +Y extent ensures 0% accidental contact on null_hover.
            eff_y = max(f_ext_y, float(ee_max[1]) + 0.002)
            y_clr = float(bb_min[1]) - (eff_y + gap)
            p0 = np.array([float(center[0]), y_clr, z_push + 0.044])
            p1 = np.array([float(center[0]), y_clr, z_push])
            if "null_hover" in behavior:
                p2 = np.array([float(center[0]) + 0.065, y_clr, z_push])
                _interp(xyz, 0, t_desc, p0, p1)
                _interp(xyz, t_desc, t_len - 1, p1, p2, profile="linear")
            else:
                p2 = np.array([float(center[0]), float(bb_max[1]) + push_extra, z_push])
                arc = (
                    np.array([float(rng.uniform(-0.035, 0.035)), 0.0, 0.0])
                    if profile == "curved"
                    else None
                )
                _interp(xyz, 0, t_desc, p0, p1)
                _interp(xyz, t_desc, t_len - 1, p1, p2, profile=profile, arc=arc)
                d_rx = math.radians(float(rng.uniform(-12.0, 12.0)))
                _interp(eul[:, 2], t_desc, t_len - 1, rx0, rx0 + d_rx)

    elif layout.interaction_type == INTERACTION_GRASP_LIFT_SLIP:
        profile = str(
            rng.choice(
                ("min_jerk", "curved")
                if behavior == "fast_lift_transport"
                else ("linear", "min_jerk", "curved", "hesitate")
            )
        )
        is_side = behavior == "side_clean_lift" or (
            (not firm_grasp)
            and behavior in ("clean_lift", "true_slip_drop", "fast_lift_transport")
            and float(ext[2]) >= 0.095
            and (float(ext[2]) >= 0.160 or float(rng.random()) < 0.45)
        )
        if is_side:
            az = math.radians(float(rng.uniform(-35.0, 35.0)))
            u = np.array([math.cos(az), math.sin(az), 0.0])
            rz0 = math.atan2(-u[1], -u[0])
            ry0 = math.radians(float(rng.uniform(62.0, 90.0)))
            rx0 = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 40.0)))
            z_off = 0.0 if firm_grasp else float(rng.uniform(-0.015, 0.022))
            z_g = float(
                np.clip(
                    float(bb_min[2]) + 0.55 * float(ext[2]) + z_off,
                    float(bb_min[2]) + 0.018,
                    float(bb_max[2]) - 0.010,
                )
            )
            ry0, rx0 = _safe_wrist_angles(z_g, ry0, rx0, layout, allow_flip_ry=False)
            e_min, _ = _ee_world_extents(rz0, ry0, rx0, max_open, layout)
            z_g = max(z_g, tz + 0.004 - float(e_min[2]))
            pad_d = min(0.024, 0.40 * fl)
            pre = (
                np.array([center[0], center[1], z_g])
                - (0.5 * max(ext[0], ext[1]) + 0.044) * u
            )
            grasp = np.array([center[0], center[1], z_g]) + pad_d * u
            obj_span = float(min(ext[0], ext[1]))
        else:
            rz0, obj_span, long_span = _body_xy_grasp_frame(m, d, prim_bid)
            if firm_grasp:
                ry0 = math.radians(float(rng.uniform(-8.0, 8.0)))
                rx0 = math.radians(
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 7.0))
                )
                z_off = -0.012
                lat_off = 0.0
            else:
                ry0 = math.radians(float(rng.uniform(-35.0, 42.0)))
                rx0 = math.radians(
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 45.0))
                )
                z_off = float(rng.uniform(-0.015, 0.022))
                max_lat = min(0.012, 0.30 * max(long_span - 0.016, 0.0))
                lat_off = float(rng.uniform(-max_lat, max_lat))
            # Ensure BOTH lower open finger clears table AND upper closed finger engages below object top.
            z_lo = max(float(bb_min[2]) + 0.003, float(bb_max[2]) - fl + 0.008)
            z_hi_cap = (
                float(bb_min[2]) + 0.50 * float(ext[2])
                if float(ext[2]) < 0.035
                else float(bb_max[2]) - 0.010
            )
            z_g = float(np.clip(float(center[2]) + z_off, z_lo, max(z_lo, z_hi_cap)))
            ry0, rx0 = _safe_wrist_angles(z_g, ry0, rx0, layout)
            for sc in (1.0, 0.65, 0.35, 0.15, 0.0):
                ry_t, rx_t = ry0 * sc, rx0 * sc
                e_min, _ = _ee_world_extents(rz0, ry_t, rx_t, max_open, layout)
                z_cand = max(z_g, tz + 0.003 - float(e_min[2]))
                z_upper = z_cand + 0.5 * obj_span * abs(math.sin(rx_t))
                if z_upper <= max(z_lo, z_hi_cap) or sc == 0.0:
                    ry0, rx0, z_g = ry_t, rx_t, z_cand
                    break
            gx = float(center[0]) + lat_off * math.cos(rz0)
            gy = float(center[1]) + lat_off * math.sin(rz0)
            pre_h = (
                0.038
                if t_release_override is not None
                else float(rng.uniform(0.040, 0.056))
            )
            pre_z = max(z_g + pre_h, float(bb_max[2]) + 0.015 - float(e_min[2]))
            pre = np.array([gx, gy, pre_z])
            grasp = np.array([gx, gy, z_g])

        eul[:, 0], eul[:, 1], eul[:, 2] = rz0, ry0, rx0

        # Randomized phase timings (breaking t=7/14/15/16 memorization) respecting PD settling.
        kp_z = float(layout.gripper.kp_xyz[2])
        min_settle_gap = 4 if kp_z < 260.0 else (2 if kp_z < 420.0 else 1)
        if t_release_override is not None:
            t_close = max(
                4,
                min(
                    max(int(rng.integers(4, 7)), 2 + min(min_settle_gap, 3)),
                    t_release_override - 4,
                ),
            )
            t_desc = max(2, min(t_close - min(min_settle_gap, 3), 4))
            t_lift_start = t_close + 2
            t_lift_end = t_release_override
        elif behavior == "place_set_down":
            t_desc = 2 if kp_z < 260.0 else int(rng.integers(2, 4))
            t_close = min(t_desc + max(min_settle_gap, 2), 7)
            t_lift_start = t_close + 2
            t_lift_end = t_lift_start + 3
        else:
            t_close_lo = max(4, 2 + min_settle_gap)
            t_close = int(rng.integers(t_close_lo, 10))
            t_desc = int(rng.integers(2, max(3, min(6, t_close - min_settle_gap + 1))))
            t_lift_start = min(t_close + int(rng.integers(2, 4)), t_len - 8)
            lift_dur = (
                int(rng.integers(4, 7))
                if behavior == "fast_lift_transport"
                else int(rng.integers(4, 10))
            )
            t_lift_end = min(t_lift_start + lift_dur, t_len - 2)

        if lift_h_override is not None:
            lift_h = float(lift_h_override)
        elif behavior == "fast_lift_transport":
            lift_h = float(rng.uniform(0.14, 0.24))
        elif behavior == "place_set_down":
            lift_h = float(rng.uniform(0.06, 0.14))
        else:
            lift_h = float(rng.uniform(0.05, 0.24))

        # Occasional partial/weak grip (0.3..1.0) on non-counterfactual active grasps.
        if (
            (not firm_grasp)
            and behavior
            in (
                "clean_lift",
                "side_clean_lift",
                "fast_lift_transport",
                "place_set_down",
            )
            and rng.random() < 0.25
        ):
            grip_close = float(rng.uniform(0.30, 1.0))
            max_partial = 0.006 if behavior == "clean_lift" else 0.012
            grip_closed_w = max(
                0.0, (1.0 - grip_close) * min(obj_span * 0.25, max_partial)
            )
        else:
            grip_closed_w = 0.0

        _interp(xyz, 0, t_desc, pre, grasp, profile="linear")
        xyz[t_desc:t_lift_start] = grasp
        grip[:t_close] = max_open
        grip[t_close:] = grip_closed_w

        lift_hi = grasp + np.array([0.0, 0.0, lift_h])
        d_rz = math.radians(float(rng.uniform(-32.0, 32.0)))
        d_ry = math.radians(float(rng.uniform(-16.0, 16.0)))
        d_rx = math.radians(float(rng.uniform(-20.0, 20.0)))

        if behavior == "true_slip_drop":
            t_rel_lo = max(t_lift_start + 3, 11)
            t_rel_hi = min(t_len - 4, 20)
            t_rel = (
                int(rng.integers(t_rel_lo, t_rel_hi))
                if t_rel_lo < t_rel_hi
                else t_rel_lo
            )
            mid_h = min(max(0.055, 0.55 * lift_h), 0.15)
            lift_mid = grasp + np.array([0.0, 0.0, mid_h])
            lift_top = grasp + np.array([0.0, 0.0, max(lift_h, mid_h + 0.045)])
            _interp(xyz, t_lift_start, t_rel, grasp, lift_mid, profile=profile)
            _interp(xyz, t_rel, t_len - 1, lift_mid, lift_top, profile="linear")
            slip_w = min(max_open, max(obj_span + 0.007, 0.032))
            _interp(grip, t_rel, min(t_rel + 2, t_len - 1), grip_closed_w, slip_w)
            grip[min(t_rel + 2, t_len - 1) :] = slip_w
        elif behavior == "air_release":
            t_rel_lo = max(t_lift_start + 3, 11)
            t_rel_hi = min(t_len - 4, 20)
            t_rel = (
                int(rng.integers(t_rel_lo, t_rel_hi))
                if t_rel_lo < t_rel_hi
                else t_rel_lo
            )
            _interp(xyz, t_lift_start, t_rel, grasp, lift_hi, profile=profile)
            xyz[t_rel:] = lift_hi
            grip[t_rel:] = max_open
            _interp(eul[:, 0], t_lift_start, t_rel, rz0, rz0 + d_rz)
            _interp(eul[:, 2], t_lift_start, t_rel, rx0, rx0 + d_rx)
            eul[t_rel:, 0], eul[t_rel:, 2] = rz0 + d_rz, rx0 + d_rx
        elif behavior == "place_set_down":
            # Lift -> move laterally away from neighbors -> lower gently onto table -> open -> retract.
            sec_y = (
                float(
                    d.xpos[
                        mujoco.mj_name2id(
                            m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
                        )
                    ][1]
                )
                if layout.secondary_body is not None
                else float(center[1]) + 0.1
            )
            dy_sgn = -1.0 if sec_y >= float(center[1]) else 1.0
            dx_p = float(rng.uniform(-0.075, 0.075))
            dy_p = dy_sgn * float(rng.uniform(0.075, 0.135))
            above_dst = np.array([grasp[0] + dx_p, grasp[1] + dy_p, lift_hi[2]])
            place_pt = np.array([grasp[0] + dx_p, grasp[1] + dy_p, grasp[2] + 0.002])
            retract_pt = place_pt + np.array([0.0, 0.0, 0.060])
            t_move = min(t_lift_end + 4, t_len - 7)
            t_place = min(t_move + 3, t_len - 4)
            t_rel = min(t_place + 1, t_len - 3)
            arc = np.array([0.0, 0.0, 0.025])
            _interp(xyz, t_lift_start, t_lift_end, grasp, lift_hi, profile="min_jerk")
            _interp(
                xyz, t_lift_end, t_move, lift_hi, above_dst, profile="curved", arc=arc
            )
            _interp(xyz, t_move, t_place, above_dst, place_pt, profile="min_jerk")
            xyz[t_place : t_rel + 1] = place_pt
            _interp(xyz, t_rel + 1, t_len - 1, place_pt, retract_pt, profile="linear")
            grip[t_rel:] = max_open
            _interp(eul[:, 0], t_lift_end, t_move, rz0, rz0 + d_rz)
            eul[t_move:, 0] = rz0 + d_rz
        elif behavior == "fast_lift_transport":
            # High-speed fast lift & curved transport (25-45 mm/frame).
            ang = float(rng.uniform(-math.pi, math.pi))
            tr_dist = float(rng.uniform(0.12, 0.22))
            carry = lift_hi + np.array(
                [
                    tr_dist * math.cos(ang),
                    tr_dist * math.sin(ang),
                    float(rng.uniform(-0.02, 0.03)),
                ]
            )
            arc = np.array([0.0, 0.0, float(rng.uniform(0.015, 0.045))])
            _interp(xyz, t_lift_start, t_lift_end, grasp, lift_hi, profile="min_jerk")
            _interp(
                xyz, t_lift_end, t_len - 1, lift_hi, carry, profile="curved", arc=arc
            )
            _interp(
                eul[:, 0], t_lift_start, t_len - 1, rz0, rz0 + d_rz, profile="min_jerk"
            )
            _interp(
                eul[:, 1], t_lift_start, t_len - 1, ry0, ry0 + d_ry, profile="min_jerk"
            )
            _interp(
                eul[:, 2], t_lift_start, t_len - 1, rx0, rx0 + d_rx, profile="min_jerk"
            )
        elif behavior == "knock_neighbor" and layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sc = d.xpos[sec_bid].copy()
            low_lift = grasp + np.array([0.0, 0.0, 0.038])
            sweep = np.array(
                [sc[0], sc[1] + math.copysign(0.060, sc[1] - center[1]), low_lift[2]]
            )
            t_low = min(t_lift_start + 3, t_len - 5)
            _interp(xyz, t_lift_start, t_low, grasp, low_lift, profile="linear")
            _interp(xyz, t_low, t_len - 1, low_lift, sweep, profile=profile)
        else:
            carry = lift_hi + np.array(
                [
                    float(rng.uniform(-0.075, 0.075)),
                    float(rng.uniform(-0.085, 0.085)),
                    0.0,
                ]
            )
            arc = (
                np.array([float(rng.uniform(-0.03, 0.03)), 0.0, 0.02])
                if profile == "curved"
                else None
            )
            _interp(
                xyz, t_lift_start, t_lift_end, grasp, lift_hi, profile=profile, arc=arc
            )
            if t_lift_end < t_len - 1:
                _interp(xyz, t_lift_end, t_len - 1, lift_hi, carry, profile="min_jerk")
            _interp(eul[:, 0], t_lift_start, t_len - 1, rz0, rz0 + d_rz)
            _interp(eul[:, 2], t_lift_start, t_len - 1, rx0, rx0 + d_rx)

    elif (
        layout.interaction_type == INTERACTION_ARTICULATED
        and layout.articulated is not None
    ):
        anc = layout.articulated
        hdl0 = anc.handle_pos.copy()
        t_desc = int(rng.integers(3, 6))
        t_cl = t_desc + 1
        t_pull = min(t_cl + 2, 9)
        profile = str(rng.choice(("linear", "min_jerk")))
        rx_a = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 16.0)))
        grip[:t_cl] = max_open
        grip[t_cl:] = 0.0

        if anc.subtype == ART_SLIDE_DRAWER:
            if anc.top_handle:
                eul[:, 0] = anc.azimuth_rad
                _, rx_a = _safe_wrist_angles(float(hdl0[2]) - 0.010, 0.0, rx_a, layout)
                eul[:, 2] = rx_a
                pre = hdl0 + np.array([0.0, 0.0, 0.055])
                grasp = hdl0 - np.array([0.0, 0.0, 0.010])
            else:
                rz = math.atan2(anc.pull_dir[1], anc.pull_dir[0])
                _, rx_a = _safe_wrist_angles(
                    float(hdl0[2]), 0.5 * math.pi, rx_a, layout, allow_flip_ry=False
                )
                eul[:, 0], eul[:, 1], eul[:, 2] = rz, 0.5 * math.pi, rx_a
                pre = hdl0 + 0.055 * anc.pull_dir
                grasp = hdl0 - 0.010 * anc.pull_dir
            end = grasp + min(0.125, anc.max_travel) * anc.pull_dir
            _interp(xyz, 0, t_desc, pre, grasp)
            xyz[t_desc:t_pull] = grasp
            _interp(xyz, t_pull, t_len - 1, grasp, end, profile=profile)

        elif anc.subtype == ART_HINGE_DOOR and anc.hinge_pos is not None:
            rz0 = math.atan2(anc.pull_dir[1], anc.pull_dir[0])
            _, rx_a = _safe_wrist_angles(
                float(hdl0[2]), 0.5 * math.pi, rx_a, layout, allow_flip_ry=False
            )
            eul[:, 0], eul[:, 1], eul[:, 2] = rz0, 0.5 * math.pi, rx_a
            pre = hdl0 + 0.055 * anc.pull_dir
            grasp = hdl0 - 0.010 * anc.pull_dir
            _interp(xyz, 0, t_desc, pre, grasp)
            xyz[t_desc:t_pull] = grasp
            r0 = grasp - anc.hinge_pos
            for t in range(t_pull, t_len):
                u = (t - t_pull) / max(t_len - 1 - t_pull, 1)
                w = (
                    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    if profile == "min_jerk"
                    else u
                )
                th = 1.10 * w
                xyz[t] = anc.hinge_pos + _rodrigues(np.array([0.0, 0.0, -1.0]), th) @ r0
                eul[t, 0] = rz0 - th

        elif (
            anc.subtype == ART_HINGE_LID
            and anc.hinge_pos is not None
            and anc.hinge_axis is not None
        ):
            _, rx_a = _safe_wrist_angles(float(hdl0[2]) - 0.010, 0.0, rx_a, layout)
            eul[:, 0], eul[:, 2] = anc.azimuth_rad, rx_a
            pre = hdl0 + np.array([0.0, 0.0, 0.055])
            grasp = hdl0 - np.array([0.0, 0.0, 0.010])
            _interp(xyz, 0, t_desc, pre, grasp)
            xyz[t_desc:t_pull] = grasp
            r0 = grasp - anc.hinge_pos
            for t in range(t_pull, t_len):
                u = (t - t_pull) / max(t_len - 1 - t_pull, 1)
                w = (
                    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    if profile == "min_jerk"
                    else u
                )
                th = 1.05 * w
                xyz[t] = anc.hinge_pos + _rodrigues(anc.hinge_axis, th) @ r0
                eul[t, 1] = th

        elif anc.subtype == ART_TRANSVERSE_SLIDE:
            out_dir = np.array(
                [-math.cos(anc.azimuth_rad), -math.sin(anc.azimuth_rad), 0.0]
            )
            rz = math.atan2(out_dir[1], out_dir[0])
            _, rx_a = _safe_wrist_angles(
                float(hdl0[2]), 0.5 * math.pi, rx_a, layout, allow_flip_ry=False
            )
            eul[:, 0], eul[:, 1], eul[:, 2] = rz, 0.5 * math.pi, rx_a
            pre = hdl0 + 0.055 * out_dir
            grasp = hdl0 - 0.010 * out_dir
            end = grasp + min(0.105, anc.max_travel) * anc.pull_dir
            _interp(xyz, 0, t_desc, pre, grasp)
            xyz[t_desc:t_pull] = grasp
            _interp(xyz, t_pull, t_len - 1, grasp, end, profile=profile)
        else:
            raise ValueError(f"Unknown articulated subtype: {anc.subtype!r}")

    elif layout.interaction_type == INTERACTION_STACK_JAM:
        profile = str(rng.choice(("linear", "min_jerk")))
        if behavior == "wall_channel_jam":
            grip[:] = 0.004
            z_push = max(float(bb_min[2]) + 0.45 * float(ext[2]), tz + 0.012)
            ry0 = math.radians(float(rng.uniform(-20.0, 28.0)))
            rx0 = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 28.0)))
            ry0, rx0 = _safe_wrist_angles(z_push, ry0, rx0, layout)
            e_min, e_max = _ee_world_extents(0.0, ry0, rx0, 0.004, layout)
            z_push = max(z_push, tz + 0.004 - float(e_min[2]))
            eul[:, 1], eul[:, 2] = ry0, rx0
            x_pre = float(bb_min[0]) - (float(e_max[0]) + 0.022)
            p0 = np.array([x_pre, float(center[1]), z_push + 0.042])
            p1 = np.array([x_pre, float(center[1]), z_push])
            p2 = np.array([float(bb_max[0]) + 0.115, float(center[1]), z_push])
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2, profile=profile)
        elif layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sb_min, sb_max = body_world_aabb(m, d, sec_bid)
            sc = 0.5 * (sb_min + sb_max)
            z_g = max(float(bb_min[2]) + 0.004, float(center[2]) - 0.010)
            rx_s = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 12.0)))
            _, rx_s = _safe_wrist_angles(z_g, 0.0, rx_s, layout)
            eul[:, 2] = rx_s
            pre = np.array([float(center[0]), float(center[1]), z_g + 0.055])
            grasp = np.array([float(center[0]), float(center[1]), z_g])
            above_src = grasp + np.array([0.0, 0.0, float(rng.uniform(0.080, 0.115))])
            base_hx = 0.5 * float(sb_max[0] - sb_min[0])
            ecc = (base_hx + 0.008) if behavior == "stack_eccentric_topple" else 0.0
            place_z = (
                float(sb_max[2])
                + 0.5 * float(ext[2])
                - (float(center[2]) - z_g)
                + 0.004
            )
            above_dst = np.array([float(sc[0]) + ecc, float(sc[1]), place_z + 0.060])
            place = np.array([float(sc[0]) + ecc, float(sc[1]), place_z])
            retract = above_dst + np.array([0.0, 0.0, 0.030])
            _interp(xyz, 0, 3, pre, grasp)
            xyz[3:5] = grasp
            _interp(xyz, 5, 8, grasp, above_src, profile=profile)
            _interp(xyz, 8, 11, above_src, above_dst, profile=profile)
            _interp(xyz, 11, 13, above_dst, place)
            xyz[13:15] = place
            _interp(xyz, 15, 19, place, retract)
            xyz[19:] = retract
            grip[:3] = max_open
            grip[3:14] = 0.0
            grip[14:] = max_open

    _clamp_traj_wrist_z(xyz, eul, layout)
    quats = euler_zyx_to_quat_wxyz(eul[:, 0], eul[:, 1], eul[:, 2])
    return TrajectoryPlan(xyz, eul, quats, grip, behavior)


def rollout_trajectory(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    plan: TrajectoryPlan,
    layout: SceneLayout,
    *,
    lag_steps: int = 0,
    substeps: int = SUBSTEPS_PER_FRAME,
) -> dict[str, Any]:
    """Execute ``plan`` over ``T`` frames with substep contact accumulation and per-link tracking."""
    t_len = plan.xyz.shape[0]
    apply_initial_ee_pose(m, d, plan, layout)

    ee_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.ee_geoms
    }
    obj_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.obj_geoms
    }
    env_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.static_geoms
    }
    ee_bid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee_base")
        if layout.gripper.enabled
        else -1
    )
    art_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, layout.articulated.joint_name)
        if layout.articulated is not None
        else -1
    )
    has_fingers = layout.gripper.enabled and (not layout.gripper.poker_mode)
    fl_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")
        if has_fingers
        else -1
    )
    fr_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_r")
        if has_fingers
        else -1
    )
    tbl_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    table_gids = {int(tbl_id)} if tbl_id >= 0 else set()

    b0 = extract_body_state(m, d, layout)
    k = len(b0["body_ids"])
    body_poses = np.zeros((t_len, k, 7), dtype=np.float32)
    ee_pos = np.zeros((t_len, 3), dtype=np.float32)
    ee_quat = np.zeros((t_len, 4), dtype=np.float32)
    ee_grip_w = np.zeros(t_len, dtype=np.float32)
    ee_finger_qpos = np.zeros((t_len, 2), dtype=np.float32)
    art_qpos = np.zeros(t_len, dtype=np.float32)
    contacts: list[ContactStats] = []

    for t in range(t_len):
        if t == 0:
            contacts.append(ContactStats(False, False, -1, 0.0, 0.0, 0.0, 0.0, 0.0))
        else:
            if layout.gripper.enabled:
                ti = max(0, t - lag_steps)
                d.ctrl[:3] = plan.xyz[ti]
                d.ctrl[3:6] = plan.euler_zyx[ti]
                if not layout.gripper.poker_mode:
                    d.ctrl[6] = d.ctrl[7] = 0.5 * float(plan.grip_w[ti])
            contacts.append(
                step_interval_with_contacts(
                    m, d, substeps, ee_gids, obj_gids, env_gids, table_gids=table_gids
                )
            )

        st = extract_body_state(m, d, layout)
        body_poses[t] = st["body_poses"]
        if ee_bid >= 0:
            ee_pos[t] = d.xpos[ee_bid]
            q_ee = d.xquat[ee_bid]
            ee_quat[t] = -q_ee if q_ee[0] < 0.0 else q_ee
        if fl_jid >= 0 and fr_jid >= 0:
            ql = float(d.qpos[m.jnt_qposadr[fl_jid]])
            qr = float(d.qpos[m.jnt_qposadr[fr_jid]])
            ee_finger_qpos[t, 0] = ql
            ee_finger_qpos[t, 1] = qr
            ee_grip_w[t] = ql + qr
        if art_jid >= 0:
            art_qpos[t] = float(d.qpos[m.jnt_qposadr[art_jid]])

    return {
        "body_ids": b0["body_ids"],
        "body_poses": body_poses,
        "geom_to_body_id": b0["geom_to_body_id"],
        "geom_to_tracked_idx": b0["geom_to_tracked_idx"],
        "geom_to_seg_id": b0["geom_to_seg_id"],
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
        "ee_grip_w": ee_grip_w,
        "ee_finger_qpos": ee_finger_qpos,
        "art_qpos": art_qpos,
        "contacts": contacts,
    }


def build_counterfactual_pair(
    pair_kind: str,
    seed: int,
    *,
    d13_xml_paths: Sequence[str | Path] = (),
    t_len: int = EPISODE_LEN,
    articulated_subtype: str | None = None,
) -> tuple[
    tuple[mujoco.MjModel, mujoco.MjData, SceneLayout, TrajectoryPlan],
    tuple[mujoco.MjModel, mujoco.MjData, SceneLayout, TrajectoryPlan],
]:
    """Build counterfactual twin pair sharing identical init seed and bit-identical t=0 state.

    Supported clean single-factor pairs:
    - ``left_vs_right``: pure action counterfactual (ecc_left vs ecc_right)
    - ``push_vs_hover``: pure action counterfactual (center_push vs null_hover)
    - ``grasp_hold_vs_release``: pure action counterfactual (identical scene/xyz/euler, grip_w differs at t>=15)
    - ``locked_vs_unlocked``: pure hidden-physics counterfactual (identical TrajectoryPlan, joint lock differs)
    - ``lift_vs_slip``: pure hidden-physics counterfactual (identical TrajectoryPlan, friction/mass differ)
    """
    if pair_kind == "left_vs_right":
        itype = INTERACTION_PUSH_TOPPLE
        kw_a: dict[str, Any] = {"submode": "ecc_left"}
        kw_b: dict[str, Any] = {"submode": "ecc_right"}
    elif pair_kind == "push_vs_hover":
        itype = INTERACTION_PUSH_TOPPLE
        kw_a = {"submode": "center_push"}
        kw_b = {"submode": "null_hover"}
    elif pair_kind == "locked_vs_unlocked":
        itype = INTERACTION_ARTICULATED
        sub = articulated_subtype or str(
            np.random.default_rng(seed).choice(ARTICULATED_SUBTYPES)
        )
        kw_a = {"articulated_subtype": sub, "hidden_locked": False}
        kw_b = {"articulated_subtype": sub, "hidden_locked": True}
    elif pair_kind == "grasp_hold_vs_release":
        itype = INTERACTION_GRASP_LIFT_SLIP
        kw_a = {"submode": "clean_lift", "friction_scale": 1.5, "mass_scale": 0.8}
        kw_b = {"submode": "clean_lift", "friction_scale": 1.5, "mass_scale": 0.8}
    elif pair_kind == "lift_vs_slip":
        itype = INTERACTION_GRASP_LIFT_SLIP
        kw_a = {"submode": "clean_lift", "friction_scale": 1.6, "mass_scale": 0.65}
        kw_b = {"submode": "clean_lift", "friction_scale": 0.12, "mass_scale": 2.8}
    else:
        raise ValueError(f"Unknown pair_kind: {pair_kind}")

    out: list[tuple[mujoco.MjModel, mujoco.MjData, SceneLayout, TrajectoryPlan]] = []
    shared_settled_qpos: np.ndarray | None = None
    first_plan: TrajectoryPlan | None = None
    rng_pair = np.random.default_rng(seed + 7717)
    t_rel_cf = (
        int(rng_pair.integers(10, 19)) if pair_kind == "grasp_hold_vs_release" else None
    )
    lift_h_cf = (
        float(rng_pair.uniform(0.05, 0.22))
        if pair_kind == "grasp_hold_vs_release"
        else (
            float(rng_pair.uniform(0.09, 0.18)) if pair_kind == "lift_vs_slip" else None
        )
    )
    for arm_idx, kw in enumerate((kw_a, kw_b)):
        rng_scene = np.random.default_rng(seed)
        xml, layout = build_scene_xml(
            itype, rng_scene, d13_xml_paths=d13_xml_paths, **kw
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        if shared_settled_qpos is None:
            sr_pre = settle_scene_objects(m, d, layout)
            if not sr_pre.ok:
                raise RuntimeError(
                    f"Counterfactual {pair_kind!r} (seed={seed}) arm A failed settle: {sr_pre}"
                )
            shared_settled_qpos = d.qpos.copy()
        else:
            d.qpos[:] = shared_settled_qpos
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)

        if pair_kind == "grasp_hold_vs_release" and arm_idx == 1:
            assert first_plan is not None and t_rel_cf is not None
            grip_b = first_plan.grip_w.copy()
            grip_b[t_rel_cf:] = layout.gripper.max_open
            plan = TrajectoryPlan(
                xyz=first_plan.xyz.copy(),
                euler_zyx=first_plan.euler_zyx.copy(),
                quat_wxyz=first_plan.quat_wxyz.copy(),
                grip_w=grip_b,
                behavior="air_release",
            )
        else:
            rng_plan = np.random.default_rng(seed + 1009)
            plan = plan_trajectory(
                m,
                d,
                layout,
                rng_plan,
                t_len=t_len,
                lift_h_override=lift_h_cf,
                t_release_override=t_rel_cf,
                firm_grasp=pair_kind in ("grasp_hold_vs_release", "lift_vs_slip"),
            )
            if first_plan is None:
                first_plan = plan

        apply_initial_ee_pose(m, d, plan, layout)
        bids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in layout.obj_bodies
        ]
        sr_post = verify_initial_settle(m, d, bids, passive_drop=layout.passive_drop)
        if not sr_post.ok:
            arm_lbl = "A" if arm_idx == 0 else "B"
            raise RuntimeError(
                f"Counterfactual {pair_kind!r} (seed={seed}) arm {arm_lbl} failed t=0 settle gate: {sr_post}"
            )
        out.append((m, d, layout, plan))
    return out[0], out[1]
