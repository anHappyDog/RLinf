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
    HAND_PALM_HALF_Y,
    INTERACTION_ARTICULATED,
    INTERACTION_GRASP_LIFT_SLIP,
    INTERACTION_PASSIVE_FREE,
    INTERACTION_PUSH_TOPPLE,
    INTERACTION_STACK_JAM,
    PALM_HALF_Y,
    POKER_RADIUS,
    SUBSTEPS_PER_FRAME,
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
    arr: np.ndarray, t0: int, t1: int, v0: np.ndarray | float, v1: np.ndarray | float
) -> None:
    a, b = max(0, t0), min(arr.shape[0] - 1, t1)
    if a > b:
        return
    denom = max(b - a, 1)
    for t in range(a, b + 1):
        w = (t - a) / denom
        arr[t] = v0 + (v1 - v0) * w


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


def _body_xy_grasp_frame(
    m: mujoco.MjModel, d: mujoco.MjData, body_id: int
) -> tuple[float, float]:
    """Return ``(long_axis_yaw_rad, narrow_width_m)`` in world XY via 2D PCA."""
    xy = _body_world_points(m, d, body_id)[:, :2]
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    long_v = eigvecs[:, 1]
    short_v = eigvecs[:, 0]
    proj_short = centered @ short_v
    narrow_w = float(proj_short.max() - proj_short.min())
    return math.atan2(float(long_v[1]), float(long_v[0])), narrow_w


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
        d.qpos[m.jnt_qposadr[jz]] = 0.55
        if m.nu >= 3:
            d.ctrl[2] = 0.55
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
        z_push = max(float(bb_min[2]) + 0.45 * float(ext[2]), 0.010)
        if behavior == "high_com_topple":
            z_push = float(bb_min[2]) + 0.80 * float(ext[2])
        if behavior in ("ecc_left", "ecc_right"):
            sgn = 1.0 if behavior == "ecc_left" else -1.0
            x_pre = float(bb_min[0]) - (0.014 + 0.020)
            y_off = float(center[1]) + sgn * max(0.32 * float(ext[1]), 0.014)
            # Identical t=0 pose for left_vs_right twins; diverge at t=1..5 before oblique eccentric push.
            p0 = np.array([x_pre, float(center[1]), z_push + 0.040])
            p1 = np.array([x_pre, y_off, z_push])
            p2 = np.array(
                [float(bb_max[0]) + 0.090, float(center[1]) - sgn * 0.055, z_push]
            )
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2)
        elif behavior == "push_into_wall":
            x_pre = float(bb_min[0]) - (0.014 + 0.022)
            p0 = np.array([x_pre, float(center[1]), z_push + 0.042])
            p1 = np.array([x_pre, float(center[1]), z_push])
            p2 = np.array([float(bb_max[0]) + 0.115, float(center[1]), z_push])
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2)
        elif behavior == "push_a_into_b" and layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sb_min, sb_max = body_world_aabb(m, d, sec_bid)
            sc = 0.5 * (sb_min + sb_max)
            d_xy = np.array([sc[0] - center[0], sc[1] - center[1], 0.0])
            u = d_xy / max(float(np.linalg.norm(d_xy)), 1e-6)
            r_rad = 0.5 * float(np.hypot(ext[0], ext[1]))
            p1 = (
                np.array([center[0], center[1], z_push]) - (r_rad + f_ext_y + 0.016) * u
            )
            p0 = p1 + np.array([0.0, 0.0, 0.042])
            p2 = np.array([sc[0], sc[1], z_push]) + 0.030 * u
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2)
        else:  # center_push, high_com_topple, or null_hover (8-15 mm clearance)
            gap = float(rng.uniform(0.009, 0.014))
            palm_y = (
                HAND_PALM_HALF_Y
                if layout.gripper.ee_mode == EE_MODE_HAND_PROXY
                else PALM_HALF_Y
            )
            eff_y = (
                max(f_ext_y, palm_y)
                if float(bb_max[2]) > z_push + fl - 0.010
                else f_ext_y
            )
            y_clr = float(bb_min[1]) - (eff_y + gap)
            p0 = np.array([float(center[0]), y_clr, z_push + 0.042])
            p1 = np.array([float(center[0]), y_clr, z_push])
            if "null_hover" in behavior:
                p2 = np.array([float(center[0]) + 0.065, y_clr, z_push])
            else:
                p2 = np.array([float(center[0]), float(bb_max[1]) + 0.095, z_push])
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2)

    elif layout.interaction_type == INTERACTION_GRASP_LIFT_SLIP:
        is_side = behavior == "side_clean_lift" or (
            behavior in ("clean_lift", "true_slip_drop")
            and float(ext[2]) >= 0.095
            and float(rng.random()) < 0.45
        )
        if is_side:
            az = math.radians(float(rng.uniform(-35.0, 35.0)))
            u = np.array([math.cos(az), math.sin(az), 0.0])
            rz = math.atan2(-u[1], -u[0])
            eul[:, 0], eul[:, 1] = rz, 0.5 * math.pi
            z_g = float(bb_min[2]) + 0.55 * float(ext[2])
            pad_d = min(0.024, 0.40 * fl)
            pre = (
                np.array([center[0], center[1], z_g])
                - (0.5 * max(ext[0], ext[1]) + 0.042) * u
            )
            grasp = np.array([center[0], center[1], z_g]) + pad_d * u
            obj_span = float(min(ext[0], ext[1]))
        else:
            # Align finger opening (+-Y_ee) perpendicular to settled 2D PCA long axis of obj0.
            rz, obj_span = _body_xy_grasp_frame(m, d, prim_bid)
            eul[:, 0] = rz
            z_g = max(float(bb_min[2]) + 0.003, float(center[2]) - 0.014)
            pre = np.array([float(center[0]), float(center[1]), z_g + 0.045])
            grasp = np.array([float(center[0]), float(center[1]), z_g])

        lift_mid = grasp + np.array([0.0, 0.0, 0.060])
        lift_hi = grasp + np.array([0.0, 0.0, 0.108])
        _interp(xyz, 0, 4, pre, grasp)
        xyz[4:10] = grasp
        # Keep fingers open through t=6 so low-kp (150) actuators settle down before closing.
        grip[:7] = max_open
        grip[7:] = 0.0

        if behavior == "true_slip_drop":
            _interp(xyz, 10, 15, grasp, lift_mid)
            _interp(xyz, 15, t_len - 1, lift_mid, lift_hi)
            # Lift 4-6 cm cleanly first, then open marginally past object span to trigger real slip-drop.
            slip_w = min(max_open, max(obj_span + 0.006, 0.032))
            _interp(grip, 15, 17, 0.0, slip_w)
            grip[17:] = slip_w
        elif behavior == "air_release":
            _interp(xyz, 10, 16, grasp, lift_hi)
            xyz[16:] = lift_hi
            grip[16:] = max_open
        elif behavior == "knock_neighbor" and layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sc = d.xpos[sec_bid].copy()
            low_lift = grasp + np.array([0.0, 0.0, 0.036])
            sweep = np.array(
                [sc[0], sc[1] + math.copysign(0.055, sc[1] - center[1]), low_lift[2]]
            )
            _interp(xyz, 10, 13, grasp, low_lift)
            _interp(xyz, 13, t_len - 1, low_lift, sweep)
        else:
            _interp(xyz, 10, 18, grasp, lift_hi)
            carry = lift_hi + np.array([0.0, 0.045, 0.0])
            _interp(xyz, 18, t_len - 1, lift_hi, carry)

    elif (
        layout.interaction_type == INTERACTION_ARTICULATED
        and layout.articulated is not None
    ):
        anc = layout.articulated
        hdl0 = anc.handle_pos.copy()
        grip[:5] = max_open
        grip[5:] = 0.0

        if anc.subtype == ART_SLIDE_DRAWER:
            if anc.top_handle:
                eul[:, 0] = anc.azimuth_rad
                pre = hdl0 + np.array([0.0, 0.0, 0.055])
                grasp = hdl0 - np.array([0.0, 0.0, 0.010])
            else:
                rz = math.atan2(anc.pull_dir[1], anc.pull_dir[0])
                eul[:, 0], eul[:, 1] = rz, 0.5 * math.pi
                pre = hdl0 + 0.055 * anc.pull_dir
                grasp = hdl0 - 0.010 * anc.pull_dir
            end = grasp + min(0.125, anc.max_travel) * anc.pull_dir
            _interp(xyz, 0, 4, pre, grasp)
            xyz[4:8] = grasp
            _interp(xyz, 8, t_len - 1, grasp, end)

        elif anc.subtype == ART_HINGE_DOOR and anc.hinge_pos is not None:
            rz0 = math.atan2(anc.pull_dir[1], anc.pull_dir[0])
            eul[:, 0], eul[:, 1] = rz0, 0.5 * math.pi
            pre = hdl0 + 0.055 * anc.pull_dir
            grasp = hdl0 - 0.010 * anc.pull_dir
            _interp(xyz, 0, 4, pre, grasp)
            xyz[4:8] = grasp
            r0 = grasp - anc.hinge_pos
            for t in range(8, t_len):
                th = 1.10 * ((t - 8) / max(t_len - 9, 1))
                xyz[t] = anc.hinge_pos + _rodrigues(np.array([0.0, 0.0, -1.0]), th) @ r0
                eul[t, 0] = rz0 - th

        elif (
            anc.subtype == ART_HINGE_LID
            and anc.hinge_pos is not None
            and anc.hinge_axis is not None
        ):
            eul[:, 0] = anc.azimuth_rad
            pre = hdl0 + np.array([0.0, 0.0, 0.055])
            grasp = hdl0 - np.array([0.0, 0.0, 0.010])
            _interp(xyz, 0, 4, pre, grasp)
            xyz[4:8] = grasp
            r0 = grasp - anc.hinge_pos
            for t in range(8, t_len):
                th = 1.05 * ((t - 8) / max(t_len - 9, 1))
                xyz[t] = anc.hinge_pos + _rodrigues(anc.hinge_axis, th) @ r0
                eul[t, 1] = th

        elif anc.subtype == ART_TRANSVERSE_SLIDE:
            out_dir = np.array(
                [-math.cos(anc.azimuth_rad), -math.sin(anc.azimuth_rad), 0.0]
            )
            rz = math.atan2(out_dir[1], out_dir[0])
            eul[:, 0], eul[:, 1] = rz, 0.5 * math.pi
            pre = hdl0 + 0.055 * out_dir
            grasp = hdl0 - 0.010 * out_dir
            end = grasp + min(0.105, anc.max_travel) * anc.pull_dir
            _interp(xyz, 0, 4, pre, grasp)
            xyz[4:8] = grasp
            _interp(xyz, 8, t_len - 1, grasp, end)
        else:
            raise ValueError(f"Unknown articulated subtype: {anc.subtype!r}")

    elif layout.interaction_type == INTERACTION_STACK_JAM:
        if behavior == "wall_channel_jam":
            grip[:] = 0.004
            z_push = max(float(bb_min[2]) + 0.45 * float(ext[2]), 0.012)
            x_pre = float(bb_min[0]) - (0.014 + 0.022)
            p0 = np.array([x_pre, float(center[1]), z_push + 0.042])
            p1 = np.array([x_pre, float(center[1]), z_push])
            p2 = np.array([float(bb_max[0]) + 0.110, float(center[1]), z_push])
            _interp(xyz, 0, 5, p0, p1)
            _interp(xyz, 5, t_len - 1, p1, p2)
        elif layout.secondary_body is not None:
            sec_bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, layout.secondary_body
            )
            sb_min, sb_max = body_world_aabb(m, d, sec_bid)
            sc = 0.5 * (sb_min + sb_max)
            z_g = max(float(bb_min[2]) + 0.004, float(center[2]) - 0.010)
            pre = np.array([float(center[0]), float(center[1]), z_g + 0.055])
            grasp = np.array([float(center[0]), float(center[1]), z_g])
            above_src = grasp + np.array([0.0, 0.0, 0.085])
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
            _interp(xyz, 5, 8, grasp, above_src)
            _interp(xyz, 8, 11, above_src, above_dst)
            _interp(xyz, 11, 13, above_dst, place)
            xyz[13:15] = place
            _interp(xyz, 15, 19, place, retract)
            xyz[19:] = retract
            grip[:3] = max_open
            grip[3:14] = 0.0
            grip[14:] = max_open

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
        kw_a = {"submode": "clean_lift", "friction_scale": 1.6, "mass_scale": 0.7}
        kw_b = {"submode": "clean_lift", "friction_scale": 0.18, "mass_scale": 1.5}
    else:
        raise ValueError(f"Unknown pair_kind: {pair_kind}")

    out: list[tuple[mujoco.MjModel, mujoco.MjData, SceneLayout, TrajectoryPlan]] = []
    shared_settled_qpos: np.ndarray | None = None
    first_plan: TrajectoryPlan | None = None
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
            assert first_plan is not None
            grip_b = first_plan.grip_w.copy()
            grip_b[15:] = layout.gripper.max_open
            plan = TrajectoryPlan(
                xyz=first_plan.xyz.copy(),
                euler_zyx=first_plan.euler_zyx.copy(),
                quat_wxyz=first_plan.quat_wxyz.copy(),
                grip_w=grip_b,
                behavior="air_release",
            )
        else:
            rng_plan = np.random.default_rng(seed + 1009)
            plan = plan_trajectory(m, d, layout, rng_plan, t_len=t_len)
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
