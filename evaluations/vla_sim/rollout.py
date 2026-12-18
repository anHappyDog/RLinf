# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Simulator- and embodiment-agnostic closed-loop rollout engine, action decoding, and guards."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from vla_sim_datagen.backends.base import SimWorld
from vla_sim_datagen.config import PipelineConfig
from vla_sim_datagen.embodiments.base import ControlCommand, RobotEmbodiment
from vla_sim_datagen.geometry import (
    cam2world_gl_to_cv,
    rotation_error_vec,
    se3_inv,
)
from vla_sim_datagen.scene.builder import BuiltScene
from vla_sim_datagen.tasks.base import (
    EpisodeVerdict,
    ManipulationTask,
    TaskLayout,
    TrajectoryRecorder,
)

DEFAULT_MAX_JOINT_DELTA_RAD = 0.25
IK_BRANCH_JUMP_RAD = 0.60
IK_BEST_Q_POS_TOL_M = 0.03
IK_DIVERGE_CONSECUTIVE_STEPS = 8
CARTESIAN_DAMPING = 0.03
PICK_EARLY_STOP_STEPS = 8
PNP_EARLY_STOP_STEPS = 8
TAIL_HOLD_STEPS = 8

EE_LOCAL_REPRESENTATION = "ee_local_delta_pose6d"
EE_BASE_REPRESENTATION = "ee_delta_pose6d"
SUPPORTED_ACTION_REPRESENTATIONS = (
    EE_LOCAL_REPRESENTATION,
    EE_BASE_REPRESENTATION,
    "absolute",
    "joint_delta",
)


class PolicyActionError(RuntimeError):
    """Raised when a policy emits a malformed, non-finite, or degenerate action chunk."""

    def __init__(self, failure_mode: str, message: str) -> None:
        super().__init__(message)
        self.failure_mode = failure_mode


class EvalTelemetryRecorder(TrajectoryRecorder):
    """Render-free telemetry recorder sharing ``TrajectoryRecorder`` accounting.

    Must be instantiated AFTER ``rand_pipeline.apply_initial_state(...)`` so
    ``initial_obj_z`` reflects post-settle object heights. Overrides
    ``step_and_record`` directly so both scripted experts and closed-loop rollouts
    execute on the exact same render-free physics stepping path.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.wrong_object_contact_ever: bool = False
        self._pad_body_set: frozenset[str] = frozenset(self._pad_body_names)
        self._distractor_names: tuple[str, ...] = tuple(
            ename
            for ename in self.initial_obj_z
            if ename != self.layout.target_name and ename != self.layout.base_name
        )

    def _body_matches_entity(self, actual_body: str, logical_name: str) -> bool:
        world_matcher = getattr(self.world, "_matches_entity", None)
        if callable(world_matcher):
            return bool(world_matcher(actual_body, logical_name))
        return actual_body == logical_name or actual_body.startswith(logical_name + "/")

    def _check_contacts_and_lifts(self) -> tuple[bool, bool, float]:
        """Single-pass contact and lift check avoiding duplicate ``world.get_contacts()`` calls."""
        target_name = self.layout.target_name
        contacts = self.world.get_contacts()
        target_contact = False
        robot_target_contact = self.any_robot_target_contact_ever
        wrong_contact = self.wrong_object_contact_ever
        pad_bodies = self._pad_body_set
        robot_bodies = self._robot_body_names
        distractor_names = self._distractor_names

        for con in contacts:
            if con.distance_m > 0.002:
                continue
            ba, bb = con.body_a, con.body_b
            in_pad_a = ba in pad_bodies
            in_pad_b = bb in pad_bodies
            if in_pad_a != in_pad_b:
                other = bb if in_pad_a else ba
                if not target_contact and self._body_matches_entity(other, target_name):
                    target_contact = True
                    robot_target_contact = True
                if not wrong_contact and distractor_names:
                    for ename in distractor_names:
                        if self._body_matches_entity(other, ename):
                            wrong_contact = True
                            break
            if not robot_target_contact:
                in_rob_a = ba in robot_bodies
                in_rob_b = bb in robot_bodies
                if in_rob_a != in_rob_b:
                    other = bb if in_rob_a else ba
                    if self._body_matches_entity(other, target_name):
                        robot_target_contact = True

        if target_contact:
            self.correct_target_contact_ever = True
            self.any_robot_target_contact_ever = True
        elif robot_target_contact:
            self.any_robot_target_contact_ever = True
        if wrong_contact:
            self.wrong_object_contact_ever = True

        target_pos, _ = self.world.get_body_pose(target_name)
        lift = float(target_pos[2] - self.initial_obj_z[target_name])
        self.max_lift_m = max(self.max_lift_m, lift)

        wrong_lift = False
        for ename in distractor_names:
            pos, _ = self.world.get_body_pose(ename)
            dz = float(pos[2] - self.initial_obj_z[ename])
            if dz > 0.03 or dz < -0.04:
                wrong_lift = True
                self.wrong_grasp_objects.add(ename)

        return target_contact, wrong_lift, lift

    def step_and_record(
        self,
        cmd: ControlCommand,
        phase_name: str,
        *,
        is_hold: bool = False,
    ) -> None:
        """Record pre-step telemetry, apply control, step physics, and update contacts/lifts."""
        step_idx = len(self.time)
        t_cur = self.sim_t0 + step_idx * self.dt
        t_nxt = self.sim_t0 + (step_idx + 1) * self.dt

        qvec = self.embodiment.record_qpos_vector(self.world)
        ee = self.embodiment.get_ee_pose(self.world)
        tcp_mat = np.eye(4, dtype=np.float64)
        tcp_mat[:3, :3] = ee.rot
        tcp_mat[:3, 3] = ee.pos

        t_pos, t_rot = self.world.get_body_pose(self.layout.target_name)
        obj_mat = np.eye(4, dtype=np.float64)
        obj_mat[:3, :3] = t_rot
        obj_mat[:3, 3] = t_pos
        dist = float(np.linalg.norm(ee.pos - t_pos))
        self.min_tcp_target_distance_m = min(self.min_tcp_target_distance_m, dist)

        self.qpos.append(qvec)
        self.tcp_world.append(tcp_mat)
        self.object_pose.append(obj_mat)
        self.tcp_target_distance_m.append(dist)
        self.time.append(t_cur)
        self.next_time.append(t_nxt)
        self.phase.append(phase_name[:13])
        self.post_policy_hold.append(bool(is_hold))

        c_vec, a_vec = self.embodiment.record_action_vectors(cmd, cmd)
        self.commanded_action.append(c_vec)
        self.applied_target.append(a_vec)

        self.embodiment.apply_control(self.world, cmd)
        self.world.step(self.embodiment.substeps_per_control)

        t_contact, w_lift, lift_m = self._check_contacts_and_lifts()
        self.post_correct_target_contact.append(t_contact)
        self.post_wrong_object_lift.append(w_lift)
        self.post_lift_m.append(lift_m)

    def to_arrays(self, strict_success: bool) -> dict[str, np.ndarray]:
        raise NotImplementedError(
            "EvalTelemetryRecorder does not buffer per-step RGB frames"
        )


def rotation_from_6d(values: np.ndarray) -> np.ndarray:
    """Gram-Schmidt projection of 6D rotation representation onto SO(3), rejecting degenerate inputs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[-1] != 6 or not np.isfinite(arr).all():
        raise ValueError("Expected finite rotation6D values with final width 6")
    first = arr[..., :3]
    second = arr[..., 3:]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= 1e-8):
        raise ValueError("Degenerate rotation6D first column (norm <= 1e-8)")
    first = first / first_norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= 1e-8):
        raise ValueError("Degenerate rotation6D parallel columns (norm <= 1e-8)")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)


@dataclass(frozen=True)
class DecodedActionChunk:
    """Embodiment-agnostic decoded chunk in world EE pose or joint space."""

    mode: Literal["ee_world", "joint"]
    gripper_closedness: np.ndarray  # (H,) clipped to [0, 1]
    target_positions: np.ndarray | None = None  # (H, 3) world positions
    target_rotations: np.ndarray | None = None  # (H, 3, 3) world rotations
    target_joints: np.ndarray | None = None  # (H, arm_dof) joint targets


def decode_action_chunk_world(
    raw_chunk: np.ndarray,
    *,
    action_representation: str,
    anchor_ee_pos: np.ndarray,
    anchor_ee_rot: np.ndarray,
    anchor_qpos: np.ndarray,
    base_pose_matrix: np.ndarray,
    expected_horizon: int,
    expected_action_dim: int,
    arm_dof: int,
) -> DecodedActionChunk:
    """Decode physical-unit policy output directly into world EE poses or joint targets.

    Implements Option (a) zero-FK end-to-end world-frame decoding using the measured
    world anchor ``(p_a^W, R_a^W)`` and robot base transform ``T_WB``.
    """
    arr = np.asarray(raw_chunk, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (int(expected_horizon), int(expected_action_dim)):
        raise PolicyActionError(
            "policy_action_failure:invalid_policy_output",
            f"Expected action chunk shape ({expected_horizon}, {expected_action_dim}), got {arr.shape}",
        )
    if not np.isfinite(arr).all():
        raise PolicyActionError(
            "policy_action_failure:invalid_policy_output",
            "Policy output contains NaN or Inf values",
        )

    p_anchor = np.asarray(anchor_ee_pos, dtype=np.float64)
    r_anchor = np.asarray(anchor_ee_rot, dtype=np.float64)
    q_anchor = np.asarray(anchor_qpos, dtype=np.float64)
    t_wb = np.asarray(base_pose_matrix, dtype=np.float64)
    r_wb = t_wb[:3, :3]

    if action_representation == EE_LOCAL_REPRESENTATION:
        if expected_action_dim != 10:
            raise PolicyActionError(
                "policy_action_failure:invalid_policy_output",
                f"{EE_LOCAL_REPRESENTATION} requires action_dim=10, got {expected_action_dim}",
            )
        dp_local = arr[:, 0:3]
        try:
            dr_local = rotation_from_6d(arr[:, 3:9])
        except ValueError as exc:
            raise PolicyActionError(
                "policy_action_failure:invalid_ee_pose", str(exc)
            ) from exc
        target_pos = p_anchor[None, :] + np.einsum("ij,hj->hi", r_anchor, dp_local)
        target_rot = np.einsum("ij,hjk->hik", r_anchor, dr_local)
        closedness = np.clip(arr[:, 9], 0.0, 1.0)
        return DecodedActionChunk(
            mode="ee_world",
            gripper_closedness=closedness,
            target_positions=target_pos,
            target_rotations=target_rot,
        )

    if action_representation == EE_BASE_REPRESENTATION:
        if expected_action_dim != 10:
            raise PolicyActionError(
                "policy_action_failure:invalid_policy_output",
                f"{EE_BASE_REPRESENTATION} requires action_dim=10, got {expected_action_dim}",
            )
        dp_base = arr[:, 0:3]
        try:
            dr_base = rotation_from_6d(arr[:, 3:9])
        except ValueError as exc:
            raise PolicyActionError(
                "policy_action_failure:invalid_ee_pose", str(exc)
            ) from exc
        target_pos = p_anchor[None, :] + np.einsum("ij,hj->hi", r_wb, dp_base)
        dr_world = np.einsum("ij,hjk,lk->hil", r_wb, dr_base, r_wb)
        target_rot = np.einsum("hij,jk->hik", dr_world, r_anchor)
        closedness = np.clip(arr[:, 9], 0.0, 1.0)
        return DecodedActionChunk(
            mode="ee_world",
            gripper_closedness=closedness,
            target_positions=target_pos,
            target_rotations=target_rot,
        )

    if action_representation in ("absolute", "joint_delta"):
        if expected_action_dim != arm_dof + 1:
            raise PolicyActionError(
                "policy_action_failure:invalid_policy_output",
                f"{action_representation} requires action_dim={arm_dof + 1}, got {expected_action_dim}",
            )
        q_raw = arr[:, :arm_dof]
        target_joints = (
            q_raw
            if action_representation == "absolute"
            else (q_anchor[None, :] + q_raw)
        )
        closedness = np.clip(arr[:, arm_dof], 0.0, 1.0)
        return DecodedActionChunk(
            mode="joint",
            gripper_closedness=closedness,
            target_joints=target_joints,
        )

    raise ValueError(f"Unsupported action_representation: {action_representation!r}")


def clip_joint_delta_linf(
    q_cur: np.ndarray,
    q_target: np.ndarray,
    max_joint_delta_rad: float,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """Proportionally scale ``q_target - q_cur`` so its L_inf norm does not exceed ``max_joint_delta_rad``."""
    dq = np.asarray(q_target, dtype=np.float64) - np.asarray(q_cur, dtype=np.float64)
    if dq.size > 0 and max_joint_delta_rad > 0.0:
        max_abs = float(np.max(np.abs(dq)))
        if max_abs > max_joint_delta_rad:
            dq = dq * (float(max_joint_delta_rad) / max_abs)
    return np.clip(np.asarray(q_cur, dtype=np.float64) + dq, low, high)


def damped_jacobian_step(
    emb: RobotEmbodiment,
    world: SimWorld,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    *,
    q_cur: np.ndarray,
    max_joint_delta_rad: float,
    low: np.ndarray,
    high: np.ndarray,
    damping: float = CARTESIAN_DAMPING,
) -> tuple[np.ndarray | None, float]:
    """Compute one damped-least-squares Cartesian step via ``emb.compute_ee_jacobian``."""
    ee = emb.get_ee_pose(world)
    e_pos = np.asarray(target_pos, dtype=np.float64) - ee.pos
    pos_err = float(np.linalg.norm(e_pos))
    try:
        jac = np.asarray(emb.compute_ee_jacobian(world), dtype=np.float64)
    except NotImplementedError:
        return None, pos_err
    if jac.shape != (6, emb.arm_dof) or not np.isfinite(jac).all():
        return None, pos_err
    e_rot = rotation_error_vec(ee.rot, np.asarray(target_rot, dtype=np.float64))
    err = np.concatenate((e_pos, e_rot))
    jjt = jac @ jac.T + (float(damping) ** 2) * np.eye(6, dtype=np.float64)
    try:
        dq = jac.T @ np.linalg.solve(jjt, err)
    except np.linalg.LinAlgError:
        return None, pos_err
    if not np.isfinite(dq).all():
        return None, pos_err
    q_cmd = clip_joint_delta_linf(q_cur, q_cur + dq, max_joint_delta_rad, low, high)
    return q_cmd, pos_err


def compute_ee_controller_target(
    emb: RobotEmbodiment,
    world: SimWorld,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    *,
    controller: Literal["ik", "cartesian"] = "ik",
    max_joint_delta_rad: float = DEFAULT_MAX_JOINT_DELTA_RAD,
    ik_pos_tol_m: float = 0.004,
    ik_rot_tol_rad: float = 0.05,
) -> tuple[np.ndarray, bool, bool]:
    """Resolve one world-frame EE target into a bounded arm joint target.

    Returns ``(q_cmd, used_fallback, unreachable_step)``.
    """
    q_cur = emb.get_arm_qpos(world)
    low, high = emb.joint_limits(world)

    if controller == "cartesian":
        q_jac, _ = damped_jacobian_step(
            emb,
            world,
            target_pos,
            target_rot,
            q_cur=q_cur,
            max_joint_delta_rad=max_joint_delta_rad,
            low=low,
            high=high,
        )
        if q_jac is None:
            return q_cur.copy(), True, True
        return q_jac, False, False

    if controller != "ik":
        raise ValueError(
            f"Unknown controller {controller!r}; expected 'ik' or 'cartesian'"
        )

    q_sol, info = emb.solve_ik(
        world,
        np.asarray(target_pos, dtype=np.float64),
        np.asarray(target_rot, dtype=np.float64),
        q_init=q_cur,
        check_collision=False,
        pos_tol_m=ik_pos_tol_m,
        rot_tol_rad=ik_rot_tol_rad,
    )

    if q_sol is not None:
        q_sol_arr = np.asarray(q_sol, dtype=np.float64)
        linf_jump = (
            float(np.max(np.abs(q_sol_arr - q_cur))) if q_sol_arr.size > 0 else 0.0
        )
        if linf_jump <= IK_BRANCH_JUMP_RAD:
            q_cmd = clip_joint_delta_linf(
                q_cur, q_sol_arr, max_joint_delta_rad, low, high
            )
            return q_cmd, False, False
        # Branch jump detected (> 0.60 rad): reject and fall back to 1-step damped Jacobian.
        q_jac, _ = damped_jacobian_step(
            emb,
            world,
            target_pos,
            target_rot,
            q_cur=q_cur,
            max_joint_delta_rad=max_joint_delta_rad,
            low=low,
            high=high,
        )
        if q_jac is not None:
            return q_jac, True, False
        return q_cur.copy(), True, True

    # q_sol is None: inspect best_q only when within tolerance and branch-safe.
    pos_err_m = (
        float(info.get("pos_err_m", float("inf")))
        if isinstance(info, dict)
        else float("inf")
    )
    best_q = info.get("best_q") if isinstance(info, dict) else None
    if best_q is not None:
        best_q_arr = np.asarray(best_q, dtype=np.float64)
        best_linf = (
            float(np.max(np.abs(best_q_arr - q_cur))) if best_q_arr.size > 0 else 0.0
        )
        if pos_err_m <= IK_BEST_Q_POS_TOL_M and best_linf <= IK_BRANCH_JUMP_RAD:
            q_cmd = clip_joint_delta_linf(
                q_cur, best_q_arr, max_joint_delta_rad, low, high
            )
            return q_cmd, True, False

    q_jac, _ = damped_jacobian_step(
        emb,
        world,
        target_pos,
        target_rot,
        q_cur=q_cur,
        max_joint_delta_rad=max_joint_delta_rad,
        low=low,
        high=high,
    )
    if q_jac is not None:
        unreachable = bool(pos_err_m > IK_BEST_Q_POS_TOL_M)
        return q_jac, True, unreachable
    return q_cur.copy(), True, True


def _extract_ee_pose_base(
    world: SimWorld,
    emb: RobotEmbodiment,
) -> dict[str, list[Any]]:
    """Extract grasp-site position and rotation in robot base frame."""
    world_to_base = se3_inv(np.asarray(emb.base_pose_matrix(), dtype=np.float64))
    ee = emb.get_ee_pose(world)
    ee_pos_base = (
        world_to_base[:3, :3] @ np.asarray(ee.pos, dtype=np.float64)
        + world_to_base[:3, 3]
    )
    ee_rot_base = world_to_base[:3, :3] @ np.asarray(ee.rot, dtype=np.float64)
    return {
        "pos": ee_pos_base.tolist(),
        "rot": ee_rot_base.tolist(),
    }


def _extract_camera_info(
    world: SimWorld,
    emb: RobotEmbodiment,
    cam_slots: list[tuple[str, str]],
    slot_sizes: dict[str, tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    """Extract robot-base OpenCV extrinsics and intrinsics for external and wrist cameras."""
    if not (
        hasattr(world, "get_camera_world_pose")
        and hasattr(world, "get_camera_intrinsics")
    ):
        return {}
    world_to_base = se3_inv(np.asarray(emb.base_pose_matrix(), dtype=np.float64))
    camera_info: dict[str, dict[str, Any]] = {}
    for slot, cam_name in cam_slots:
        if slot not in ("base_0_rgb", "base_1_rgb", "left_wrist_0_rgb"):
            continue
        w, h = slot_sizes[slot]
        try:
            cam_pos_w, cam_rot_gl = world.get_camera_world_pose(cam_name)
            fx, fy, cx, cy = world.get_camera_intrinsics(cam_name, w, h)
        except NotImplementedError:
            return {}
        cam2world_gl = np.eye(4, dtype=np.float64)
        cam2world_gl[:3, :3] = cam_rot_gl
        cam2world_gl[:3, 3] = cam_pos_w
        cam2base_cv = world_to_base @ cam2world_gl_to_cv(cam2world_gl)
        camera_info[slot] = {
            "cam2base_cv": cam2base_cv.tolist(),
            "intrinsics": [float(fx), float(fy), float(cx), float(cy)],
            "image_size": [int(w), int(h)],
        }
    return camera_info


def capture_policy_observation(
    world: SimWorld,
    scene: BuiltScene,
    emb: RobotEmbodiment,
    *,
    render_size: tuple[int, int],
    cams: int = 2,
    blackout_external: bool = False,
    blackout_wrist: bool = False,
    capture_real_for_video: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Capture embodiment-agnostic canonical state and raw uint8 camera images.

    When ``capture_real_for_video`` is False, blacked-out cameras skip ``world.render_rgb``
    and synthesize all-zero ``uint8`` frames directly (bit-identical to rendering then zeroing).
    """
    if cams not in (2, 3):
        raise ValueError(f"Expected cams in (2, 3), got {cams}")
    render_w, render_h = int(render_size[0]), int(render_size[1])
    state = np.concatenate(
        [emb.get_arm_qpos(world), [emb.get_gripper_width(world)]]
    ).astype(np.float32)
    state_mask = np.ones(emb.arm_dof + 1, dtype=bool)

    cam_slots: list[tuple[str, str]] = [
        ("base_0_rgb", scene.primary_cam_name),
        ("left_wrist_0_rgb", scene.wrist_cam_name),
    ]
    if cams == 3:
        cam_slots.append(("base_1_rgb", scene.auxiliary_cam_name))

    raw_images: dict[str, np.ndarray] = {}
    video_frames: dict[str, np.ndarray] | None = {} if capture_real_for_video else None

    for slot, cam_name in cam_slots:
        is_ext = slot in ("base_0_rgb", "base_1_rgb")
        is_blacked = (blackout_external and is_ext) or (
            blackout_wrist and slot == "left_wrist_0_rgb"
        )
        if is_blacked and not capture_real_for_video:
            raw_images[slot] = np.zeros((render_h, render_w, 3), dtype=np.uint8)
            continue

        real_rgb = world.render_rgb(cam_name, render_w, render_h)
        if video_frames is not None:
            video_frames[slot] = real_rgb
        if is_blacked:
            raw_images[slot] = np.zeros((render_h, render_w, 3), dtype=np.uint8)
        else:
            raw_images[slot] = real_rgb

    obs: dict[str, Any] = {
        "state": state,
        "state_mask": state_mask,
        "raw_images": raw_images,
        "ee_pose_base": _extract_ee_pose_base(world, emb),
    }
    camera_info = _extract_camera_info(
        world,
        emb,
        cam_slots,
        {slot: (render_w, render_h) for slot, _ in cam_slots},
    )
    if camera_info:
        obs["camera_info"] = camera_info
    return obs, video_frames


def _classify_verify_failure(task_type: str, verdict: EpisodeVerdict) -> str:
    if verdict.strict_success:
        return "none"
    reason = verdict.reason.lower()
    if "wrong object" in reason:
        return "wrong_object_lift"
    if task_type == "pick":
        if "insufficient max lift" in reason:
            return "insufficient_lift"
        if "slipped" in reason:
            return "object_slipped"
    elif task_type == "pnp":
        if "tipped" in reason:
            return "receptacle_tipped"
        if "outside receptacle" in reason:
            return "outside_receptacle"
        if "still in contact" in reason:
            return "still_in_contact"
    elif task_type == "stacking":
        if "xy offset" in reason:
            return "stack_xy_offset"
        if "z gap" in reason:
            return "stack_z_gap"
        if "tilted" in reason:
            return "block_tilted"
        if "toppled" in reason:
            return "settle_toppled"
        if "still touching" in reason:
            return "still_in_contact"
    return verdict.status or "verify_failed"


_PLACE_OR_RELEASE_FAILURE_MODES = frozenset(
    {
        "outside_receptacle",
        "receptacle_tipped",
        "still_in_contact",
        "stack_xy_offset",
        "stack_z_gap",
        "block_tilted",
        "settle_toppled",
    }
)


def classify_failure_bucket(
    *,
    strict_success: bool,
    failure_mode: str,
    task_type: str,
    approach_5cm: bool,
    correct_target_contact_ever: bool,
    wrong_object_lift: bool,
    wrong_object_contact_ever: bool,
) -> str:
    """Classify an episode outcome into one of six coarse diagnostic buckets."""
    if strict_success:
        return "success"
    if str(failure_mode).startswith(("policy_action_failure:", "simulation_failure:")):
        return "sim_or_policy_error"
    if wrong_object_lift or (
        wrong_object_contact_ever and not correct_target_contact_ever
    ):
        return "wrong_target"
    if not approach_5cm and not correct_target_contact_ever:
        return "approach_miss"
    if (
        task_type in ("pnp", "stacking")
        and failure_mode in _PLACE_OR_RELEASE_FAILURE_MODES
    ):
        return "place_or_release_miss"
    return "grasp_slip"


def _make_last_command(
    emb: RobotEmbodiment, rec: EvalTelemetryRecorder, world: SimWorld
) -> ControlCommand:
    """Reconstruct the exact last commanded arm & gripper target (NEVER forces gripper open)."""
    if rec.commanded_action:
        last_vec = rec.commanded_action[-1]
        arm_target = np.asarray(last_vec[: emb.arm_dof], dtype=np.float64).copy()
        native_ctrl = float(last_vec[emb.arm_dof])
        closedness = float(emb.ctrl_to_closedness_norm(native_ctrl))
        return ControlCommand(
            arm_target=arm_target,
            gripper_closedness_norm=closedness,
            gripper_native_ctrl=native_ctrl,
        )
    q_cur = emb.get_arm_qpos(world)
    closedness = emb.width_to_closedness_norm(emb.get_gripper_width(world))
    return emb.make_command(q_cur, closedness)


def _check_instantaneous_task_satisfied(
    task_type: str,
    cfg: PipelineConfig,
    world: SimWorld,
    scene: BuiltScene,
    layout: TaskLayout,
    rec: EvalTelemetryRecorder,
) -> bool:
    """Evaluate real-time post-step task satisfaction predicate on physical world state."""
    any_wrong = bool(any(rec.post_wrong_object_lift))
    if any_wrong:
        return False

    if task_type == "pick":
        lift = float(rec.post_lift_m[-1]) if rec.post_lift_m else 0.0
        return bool(lift >= cfg.task.min_lift_m and rec.correct_target_contact_ever)

    if task_type == "pnp":
        assert layout.receptacle is not None
        rec_spec = layout.receptacle
        rec_pos, rec_rot = world.get_body_pose(rec_spec.name)
        obj_pos, _ = world.get_body_pose(layout.target_name)
        target_asset = scene.entities[layout.target_name].asset
        assert target_asset is not None
        upright = rec_spec.receptacle.is_upright(rec_rot, max_tilt_deg=15.0)
        inside = rec_spec.receptacle.is_inside(
            obj_pos, target_asset.half_extents, rec_pos, rec_rot
        )
        contact = (
            bool(rec.post_correct_target_contact[-1])
            if rec.post_correct_target_contact
            else False
        )
        return bool(upright and inside and not contact)

    if task_type == "stacking":
        assert layout.base_name is not None
        top_pos, top_rot = world.get_body_pose(layout.target_name)
        base_pos, base_rot = world.get_body_pose(layout.base_name)
        top_asset = scene.entities[layout.target_name].asset
        base_asset = scene.entities[layout.base_name].asset
        assert top_asset is not None and base_asset is not None
        xy_offset = float(np.linalg.norm(top_pos[:2] - base_pos[:2]))
        max_xy = max(
            0.012,
            0.72 * float(min(base_asset.half_extents[0], base_asset.half_extents[1])),
        )
        z_contact_err = float(
            abs(
                (top_pos[2] - top_asset.half_extents[2])
                - (base_pos[2] + base_asset.half_extents[2])
            )
        )
        top_tilt_deg = float(np.degrees(np.arccos(np.clip(top_rot[2, 2], -1.0, 1.0))))
        base_tilt_deg = float(np.degrees(np.arccos(np.clip(base_rot[2, 2], -1.0, 1.0))))
        contact = (
            bool(rec.post_correct_target_contact[-1])
            if rec.post_correct_target_contact
            else False
        )
        return bool(
            xy_offset <= max_xy
            and z_contact_err <= 0.008
            and top_tilt_deg <= 15.0
            and base_tilt_deg <= 15.0
            and not contact
        )

    return False


@dataclass
class EpisodeRolloutResult:
    """Structured per-episode outcome returned by ``EpisodeSession``."""

    strict_success: bool
    failure_mode: str
    steps: int
    chunks: int
    ik_fallback_steps: int
    early_stopped: bool
    wall_s: float
    verdict_metrics: dict[str, Any] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)
    video_frames: list[dict[str, np.ndarray]] = field(default_factory=list)


class EpisodeSession:
    """Stateful chunk-by-chunk closed-loop episode driver shared by tests and multi-env workers."""

    def __init__(
        self,
        *,
        world: SimWorld,
        scene: BuiltScene,
        layout: TaskLayout,
        task: ManipulationTask,
        cfg: PipelineConfig,
        action_representation: str,
        action_horizon: int,
        action_dim: int,
        max_steps: int,
        exec_chunk: int = 8,
        controller: Literal["ik", "cartesian"] = "ik",
        max_joint_delta_rad: float = DEFAULT_MAX_JOINT_DELTA_RAD,
        cams: int = 2,
        blackout_external: bool = False,
        blackout_wrist: bool = False,
        save_video: bool = False,
        render_observations: bool = True,
        asset_cache_dir: str | Path | None = None,
        scene_id: str | None = None,
        capture_real_for_video: bool | None = None,
        rtx_camera_slots: tuple[str, ...] | None = None,
        rtx_render_size: tuple[int, int] | None = None,
    ) -> None:
        if not (1 <= int(exec_chunk) <= int(action_horizon)):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= action_horizon ({action_horizon}), got {exec_chunk}"
            )
        self.world = world
        self.scene = scene
        self.emb = scene.embodiment
        self.layout = layout
        self.task = task
        self.cfg = cfg
        self.action_representation = action_representation
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.max_steps = int(max_steps)
        self.exec_chunk = int(exec_chunk)
        self.controller: Literal["ik", "cartesian"] = controller
        self.max_joint_delta_rad = float(max_joint_delta_rad)
        self.cams = int(cams)
        self.blackout_external = bool(blackout_external)
        self.blackout_wrist = bool(blackout_wrist)
        self.save_video = bool(save_video)
        self.render_observations = bool(render_observations)
        self.asset_cache_dir = (
            Path(asset_cache_dir) if asset_cache_dir is not None else None
        )
        self.scene_id = (
            str(scene_id) if scene_id is not None else f"{layout.task_type}_{id(self)}"
        )
        self.capture_real_for_video = (
            self.save_video
            if capture_real_for_video is None
            else bool(capture_real_for_video)
        )
        valid_cam_slots = {"base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"}
        if rtx_camera_slots is not None:
            rtx_tuple = tuple(str(s) for s in rtx_camera_slots)
            unknown = [s for s in rtx_tuple if s not in valid_cam_slots]
            if unknown:
                raise ValueError(
                    f"Unknown rtx_camera_slots entries: {unknown}; "
                    f"expected subset of {sorted(valid_cam_slots)}"
                )
            self.rtx_camera_slots: tuple[str, ...] | None = rtx_tuple
        else:
            self.rtx_camera_slots = None
        if rtx_render_size is not None:
            rw, rh = int(rtx_render_size[0]), int(rtx_render_size[1])
            if rw <= 0 or rh <= 0:
                raise ValueError(
                    f"Expected positive rtx_render_size=(width, height), got {rtx_render_size!r}"
                )
            self.rtx_render_size: tuple[int, int] | None = (rw, rh)
        else:
            self.rtx_render_size = None
        self._sent_scene_manifest = False
        self._tracked_gids: list[int] | None = None

        # Must be constructed AFTER apply_initial_state has already settled the world.
        self.rec = EvalTelemetryRecorder(
            world, scene, layout, render_size=cfg.embodiment.render_size, sim_t0=0.0
        )
        self.steps = 0
        self.chunks = 0
        self.ik_fallback_steps = 0
        self.consecutive_success_steps = 0
        self.consecutive_ik_unreachable = 0
        self.done = False
        self.early_stopped = False
        self.result: EpisodeRolloutResult | None = None
        self._video_frames: list[dict[str, np.ndarray]] = []
        self._t0 = time.monotonic()

    def get_observation(self) -> dict[str, Any]:
        """Capture current chunk-boundary observation for the policy."""
        if not self.render_observations:
            if self.cams not in (2, 3):
                raise ValueError(f"Expected cams in (2, 3), got {self.cams}")
            render_w, render_h = (
                int(self.cfg.embodiment.render_size[0]),
                int(self.cfg.embodiment.render_size[1]),
            )
            state = np.concatenate(
                [
                    self.emb.get_arm_qpos(self.world),
                    [self.emb.get_gripper_width(self.world)],
                ]
            ).astype(np.float32)
            state_mask = np.ones(self.emb.arm_dof + 1, dtype=bool)

            cam_slots: list[tuple[str, str]] = [
                ("base_0_rgb", self.scene.primary_cam_name),
                ("left_wrist_0_rgb", self.scene.wrist_cam_name),
            ]
            if self.cams == 3:
                cam_slots.append(("base_1_rgb", self.scene.auxiliary_cam_name))

            rtx_slot_set = (
                {slot for slot, _ in cam_slots}
                if self.rtx_camera_slots is None
                else set(self.rtx_camera_slots)
            )
            want_video = bool(self.save_video or self.capture_real_for_video)
            raw_images: dict[str, np.ndarray] = {}
            video_images: dict[str, np.ndarray] = {}
            skip_slots: list[str] = []

            for slot, cam_name in cam_slots:
                is_ext = slot in ("base_0_rgb", "base_1_rgb")
                is_blacked = (self.blackout_external and is_ext) or (
                    self.blackout_wrist and slot == "left_wrist_0_rgb"
                )
                if slot in rtx_slot_set:
                    if is_blacked and not want_video:
                        skip_slots.append(slot)
                    continue

                # Non-RTX slot: rendered locally by the sim backend and skipped by Isaac RTX.
                skip_slots.append(slot)
                if is_blacked and not want_video:
                    raw_images[slot] = np.zeros((render_h, render_w, 3), dtype=np.uint8)
                    continue

                real_rgb = self.world.render_rgb(cam_name, render_w, render_h)
                if want_video:
                    video_images[slot] = real_rgb
                if is_blacked:
                    raw_images[slot] = np.zeros((render_h, render_w, 3), dtype=np.uint8)
                else:
                    raw_images[slot] = real_rgb

            from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
                extract_frame_pose_state,
                extract_scene_manifest,
            )

            scene_manifest: dict[str, Any] | None = None
            if not self._sent_scene_manifest:
                if self.asset_cache_dir is None:
                    raise ValueError(
                        "asset_cache_dir is required when render_observations=False"
                    )
                scene_manifest = extract_scene_manifest(
                    self.world,
                    scene_id=self.scene_id,
                    asset_cache_dir=self.asset_cache_dir,
                )
                gids = [int(g["gid"]) for g in scene_manifest.get("geoms", ())]
                self._tracked_gids = gids if gids else None
                self._sent_scene_manifest = True

            effective_rtx_size = self.rtx_render_size or self.cfg.embodiment.render_size
            frame_kwargs: dict[str, Any] = {
                "scene_id": self.scene_id,
                "render_size": effective_rtx_size,
                "cams": self.cams,
                "skip_camera_slots": tuple(skip_slots),
            }
            if self._tracked_gids is not None:
                frame_kwargs["tracked_gids"] = self._tracked_gids
            frame_state = extract_frame_pose_state(
                self.world,
                self.scene,
                self.emb,
                **frame_kwargs,
            )
            slot_sizes = {
                slot: (
                    (int(effective_rtx_size[0]), int(effective_rtx_size[1]))
                    if slot in rtx_slot_set
                    else (render_w, render_h)
                )
                for slot, _ in cam_slots
            }
            camera_info = _extract_camera_info(
                self.world, self.emb, cam_slots, slot_sizes
            )
            obs_out: dict[str, Any] = {
                "state": state,
                "state_mask": state_mask,
                "raw_images": raw_images,
                "prompt": self.layout.prompt,
                "ee_pose_base": _extract_ee_pose_base(self.world, self.emb),
                "render_state": {
                    "frame_state": frame_state,
                    "scene_manifest": scene_manifest,
                },
            }
            if camera_info:
                obs_out["camera_info"] = camera_info
            if video_images:
                obs_out["video_images"] = video_images
            return obs_out

        obs, vframes = capture_policy_observation(
            self.world,
            self.scene,
            self.emb,
            render_size=self.cfg.embodiment.render_size,
            cams=self.cams,
            blackout_external=self.blackout_external,
            blackout_wrist=self.blackout_wrist,
            capture_real_for_video=self.save_video,
        )
        if vframes is not None:
            self._video_frames.append(vframes)
        obs["prompt"] = self.layout.prompt
        return obs

    def _step_physics_guarded(
        self, cmd: ControlCommand, phase_name: str, *, is_hold: bool = False
    ) -> bool:
        """Execute one control step; returns False if numerical divergence occurred."""
        bad_before = self.world.bad_qacc_count()
        self.rec.step_and_record(cmd, phase_name, is_hold=is_hold)
        if self.world.bad_qacc_count() > bad_before or not self.world.is_state_finite():
            return False
        return True

    def _build_result(
        self,
        *,
        strict_success: bool,
        failure_mode: str,
        verdict: EpisodeVerdict | None,
    ) -> EpisodeRolloutResult:
        min_dist = (
            float(self.rec.min_tcp_target_distance_m)
            if np.isfinite(self.rec.min_tcp_target_distance_m)
            else None
        )
        approach_5cm = bool(min_dist is not None and min_dist <= 0.05)
        correct_target_contact_ever = bool(self.rec.correct_target_contact_ever)
        wrong_object_contact_ever = bool(self.rec.wrong_object_contact_ever)
        wrong_object_lift = bool(any(self.rec.post_wrong_object_lift))
        failure_bucket = classify_failure_bucket(
            strict_success=bool(strict_success),
            failure_mode=failure_mode,
            task_type=str(self.layout.task_type),
            approach_5cm=approach_5cm,
            correct_target_contact_ever=correct_target_contact_ever,
            wrong_object_lift=wrong_object_lift,
            wrong_object_contact_ever=wrong_object_contact_ever,
        )
        telemetry = {
            "min_tcp_target_distance_m": min_dist,
            "approach_10cm": bool(min_dist is not None and min_dist <= 0.10),
            "approach_5cm": approach_5cm,
            "correct_target_contact_ever": correct_target_contact_ever,
            "wrong_object_contact_ever": wrong_object_contact_ever,
            "wrong_object_lift": wrong_object_lift,
            "wrong_grasp_objects": sorted(self.rec.wrong_grasp_objects),
            "max_lift_m": float(self.rec.max_lift_m),
            "final_lift_m": float(self.rec.post_lift_m[-1])
            if self.rec.post_lift_m
            else 0.0,
            "final_contact": bool(self.rec.post_correct_target_contact[-1])
            if self.rec.post_correct_target_contact
            else False,
            "recorded_total_steps": len(self.rec.time),
            "early_stopped": bool(self.early_stopped),
            "failure_bucket": failure_bucket,
        }
        verdict_metrics = dict(verdict.metrics) if verdict is not None else {}
        if verdict is not None and verdict.reason:
            verdict_metrics["verify_reason"] = verdict.reason
        res = EpisodeRolloutResult(
            strict_success=bool(strict_success),
            failure_mode=failure_mode,
            steps=int(self.steps),
            chunks=int(self.chunks),
            ik_fallback_steps=int(self.ik_fallback_steps),
            early_stopped=bool(self.early_stopped),
            wall_s=round(time.monotonic() - self._t0, 4),
            verdict_metrics=verdict_metrics,
            telemetry=telemetry,
            video_frames=self._video_frames if self.save_video else [],
        )
        self.done = True
        self.result = res
        return res

    def _run_terminal_tail_and_verify(self) -> EpisodeRolloutResult:
        """Execute timeout tail hold repeating ``last_cmd`` (never forcing gripper open), then verify."""
        last_cmd = _make_last_command(self.emb, self.rec, self.world)
        task_type = self.layout.task_type

        if task_type == "pick":
            final_lift = (
                float(self.rec.post_lift_m[-1]) if self.rec.post_lift_m else 0.0
            )
            if final_lift >= self.cfg.task.min_lift_m:
                for _ in range(TAIL_HOLD_STEPS):
                    if not self._step_physics_guarded(
                        last_cmd, "tail_hold", is_hold=True
                    ):
                        return self._build_result(
                            strict_success=False,
                            failure_mode="simulation_failure:mujoco_badqacc",
                            verdict=None,
                        )
        elif task_type == "pnp":
            for _ in range(TAIL_HOLD_STEPS):
                if not self._step_physics_guarded(last_cmd, "tail_hold", is_hold=True):
                    return self._build_result(
                        strict_success=False,
                        failure_mode="simulation_failure:mujoco_badqacc",
                        verdict=None,
                    )
        elif task_type == "stacking":
            settle_steps = int(self.cfg.task.stack_settle_steps)
            for _ in range(settle_steps):
                if not self._step_physics_guarded(
                    last_cmd, "settle_verify", is_hold=True
                ):
                    return self._build_result(
                        strict_success=False,
                        failure_mode="simulation_failure:mujoco_badqacc",
                        verdict=None,
                    )

        verdict = self.task.verify(
            self.world, self.scene, self.layout, self.rec, True, ""
        )
        return self._build_result(
            strict_success=verdict.strict_success,
            failure_mode=_classify_verify_failure(task_type, verdict),
            verdict=verdict,
        )

    def step_chunk(
        self, raw_chunk: np.ndarray
    ) -> tuple[dict[str, Any] | None, bool, EpisodeRolloutResult | None]:
        """Decode and execute up to ``exec_chunk`` steps from one predicted action chunk."""
        if self.done:
            return None, True, self.result

        self.chunks += 1
        ee_anchor = self.emb.get_ee_pose(self.world)
        q_anchor = self.emb.get_arm_qpos(self.world)
        base_pose = self.emb.base_pose_matrix()

        try:
            decoded = decode_action_chunk_world(
                raw_chunk,
                action_representation=self.action_representation,
                anchor_ee_pos=ee_anchor.pos,
                anchor_ee_rot=ee_anchor.rot,
                anchor_qpos=q_anchor,
                base_pose_matrix=base_pose,
                expected_horizon=self.action_horizon,
                expected_action_dim=self.action_dim,
                arm_dof=self.emb.arm_dof,
            )
        except PolicyActionError as exc:
            res = self._build_result(
                strict_success=False,
                failure_mode=exc.failure_mode,
                verdict=None,
            )
            return None, True, res

        steps_to_run = min(self.exec_chunk, self.max_steps - self.steps)
        task_type = self.layout.task_type
        settle_steps = int(self.cfg.task.stack_settle_steps)

        for k in range(steps_to_run):
            closedness = float(decoded.gripper_closedness[k])
            if decoded.mode == "ee_world":
                assert (
                    decoded.target_positions is not None
                    and decoded.target_rotations is not None
                )
                q_cmd, used_fb, unreachable = compute_ee_controller_target(
                    self.emb,
                    self.world,
                    decoded.target_positions[k],
                    decoded.target_rotations[k],
                    controller=self.controller,
                    max_joint_delta_rad=self.max_joint_delta_rad,
                )
                if used_fb:
                    self.ik_fallback_steps += 1
                if unreachable:
                    self.consecutive_ik_unreachable += 1
                    if self.consecutive_ik_unreachable >= IK_DIVERGE_CONSECUTIVE_STEPS:
                        res = self._build_result(
                            strict_success=False,
                            failure_mode="policy_action_failure:ik_diverged",
                            verdict=None,
                        )
                        return None, True, res
                else:
                    self.consecutive_ik_unreachable = 0
            else:
                assert decoded.target_joints is not None
                q_cur = self.emb.get_arm_qpos(self.world)
                low, high = self.emb.joint_limits(self.world)
                q_cmd = clip_joint_delta_linf(
                    q_cur,
                    decoded.target_joints[k],
                    self.max_joint_delta_rad,
                    low,
                    high,
                )

            cmd = self.emb.make_command(q_cmd, closedness)
            ok_sim = self._step_physics_guarded(cmd, "policy", is_hold=False)
            self.steps += 1
            if not ok_sim:
                res = self._build_result(
                    strict_success=False,
                    failure_mode="simulation_failure:mujoco_badqacc",
                    verdict=None,
                )
                return None, True, res

            # Real-time early-stop probe
            satisfied = _check_instantaneous_task_satisfied(
                task_type, self.cfg, self.world, self.scene, self.layout, self.rec
            )
            if satisfied:
                self.consecutive_success_steps += 1
            else:
                self.consecutive_success_steps = 0

            if (
                task_type == "pick"
                and self.consecutive_success_steps >= PICK_EARLY_STOP_STEPS
            ):
                verdict = self.task.verify(
                    self.world, self.scene, self.layout, self.rec, True, ""
                )
                if verdict.strict_success:
                    self.early_stopped = True
                    res = self._build_result(
                        strict_success=True,
                        failure_mode="none",
                        verdict=verdict,
                    )
                    return None, True, res
            elif (
                task_type == "pnp"
                and self.consecutive_success_steps >= PNP_EARLY_STOP_STEPS
            ):
                verdict = self.task.verify(
                    self.world, self.scene, self.layout, self.rec, True, ""
                )
                if verdict.strict_success:
                    self.early_stopped = True
                    res = self._build_result(
                        strict_success=True,
                        failure_mode="none",
                        verdict=verdict,
                    )
                    return None, True, res
            elif (
                task_type == "stacking"
                and self.consecutive_success_steps >= settle_steps + 1
                and len(self.rec.phase) >= settle_steps + 1
            ):
                # P0-2: rec.object_pose[i] records pre-step pose (after step i-1).
                # After 16 consecutive post-step valid steps (ending at index t),
                # slice [t - (settle_steps - 1) : t + 1] spans 15 post-first-valid poses.
                t = len(self.rec.phase) - 1
                start = t - (settle_steps - 1)
                saved_phases = list(self.rec.phase[start : t + 1])
                self.rec.phase[start : t + 1] = ["settle_verify"] * (t + 1 - start)
                verdict = self.task.verify(
                    self.world, self.scene, self.layout, self.rec, True, ""
                )
                if verdict.strict_success:
                    self.early_stopped = True
                    res = self._build_result(
                        strict_success=True,
                        failure_mode="none",
                        verdict=verdict,
                    )
                    return None, True, res
                # Probe failed (e.g., settle_drift > 0.006m): rollback phase tags immediately!
                self.rec.phase[start : t + 1] = saved_phases

            if self.steps >= self.max_steps:
                break

        if self.steps >= self.max_steps:
            res = self._run_terminal_tail_and_verify()
            return None, True, res

        return self.get_observation(), False, None


def run_closed_loop_episode(
    *,
    world: SimWorld,
    scene: BuiltScene,
    layout: TaskLayout,
    task: ManipulationTask,
    cfg: PipelineConfig,
    policy_fn: Callable[[dict[str, Any], int], np.ndarray],
    action_representation: str,
    action_horizon: int,
    action_dim: int,
    max_steps: int,
    exec_chunk: int = 8,
    controller: Literal["ik", "cartesian"] = "ik",
    max_joint_delta_rad: float = DEFAULT_MAX_JOINT_DELTA_RAD,
    cams: int = 2,
    blackout_external: bool = False,
    blackout_wrist: bool = False,
    save_video: bool = False,
) -> EpisodeRolloutResult:
    """Synchronous helper running one full episode through ``EpisodeSession``."""
    session = EpisodeSession(
        world=world,
        scene=scene,
        layout=layout,
        task=task,
        cfg=cfg,
        action_representation=action_representation,
        action_horizon=action_horizon,
        action_dim=action_dim,
        max_steps=max_steps,
        exec_chunk=exec_chunk,
        controller=controller,
        max_joint_delta_rad=max_joint_delta_rad,
        cams=cams,
        blackout_external=blackout_external,
        blackout_wrist=blackout_wrist,
        save_video=save_video,
    )
    obs: dict[str, Any] | None = session.get_observation()
    gen = 0
    while True:
        assert obs is not None
        raw_chunk = policy_fn(obs, gen)
        obs, done, res = session.step_chunk(raw_chunk)
        gen += 1
        if done:
            assert res is not None
            return res
