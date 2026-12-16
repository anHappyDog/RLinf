# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared geometry, observation, state, verdict, and statistics contract for cross-sim eval."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

EE_LOCAL_REPRESENTATION = "ee_local_delta_pose6d"


@dataclass(frozen=True)
class DecodedActionChunk:
    """Embodiment-agnostic decoded chunk in world/base EE pose or joint space."""

    mode: Literal["ee_world", "joint"]
    gripper_closedness: np.ndarray  # (H,) clipped to [0, 1]
    target_positions: np.ndarray | None = None  # (H, 3) target positions
    target_rotations: np.ndarray | None = None  # (H, 3, 3) target rotations
    target_joints: np.ndarray | None = None  # (H, arm_dof) joint targets


def _rotation_from_6d(values: np.ndarray) -> np.ndarray:
    """Convert 6D continuous rotation representations ``(..., 6)`` into ``SO(3)`` matrices."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected 6D rotation input, got shape {arr.shape}")
    a1 = arr[..., :3]
    a2 = arr[..., 3:6]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 < 1e-8):
        raise ValueError("Degenerate first basis vector in 6D rotation")
    b1 = a1 / n1
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    if np.any(n2 < 1e-8):
        raise ValueError("Degenerate second basis vector in 6D rotation")
    b2 = u2 / n2
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


# Rigid SO(3) change-of-basis C = R_z(+90 deg) mapping D18-local vectors into Panda-local coords:
#   R_WD = R_WP @ C,  det(C) == +1.0.
# At Panda neutral top-down R_WP = diag(1, -1, -1):
#   D18 +x -> -y_world, D18 +y -> -x_world, D18 +z -> -z_world (down).
PANDA_TO_D18_EE_ROT = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# D18 molmobot training q01 / q99 bounds for 8D state [j1..j7 (rad), gripper_width (m)].
D18_STATE_Q01 = np.array(
    [-0.3585, -0.8361, -0.5045, -2.9084, -0.3818, 1.4525, -1.8348, 0.0072],
    dtype=np.float64,
)
D18_STATE_Q99 = np.array(
    [0.3876, 0.3494, 0.4894, -1.8880, 0.4419, 2.9103, 1.7012, 0.0868],
    dtype=np.float64,
)

StateMode = Literal["real_qpos", "mask_arm_qpos", "mask_all_state"]


def panda_rot_to_d18_rot(panda_rot: np.ndarray) -> np.ndarray:
    """Compute R_WD = R_WP @ C from Panda-to-world rotation R_WP."""
    return np.asarray(panda_rot, dtype=np.float64) @ PANDA_TO_D18_EE_ROT


def d18_rot_to_panda_rot(d18_rot: np.ndarray) -> np.ndarray:
    """Compute R_WP = R_WD @ C^T from D18-to-world rotation R_WD."""
    return np.asarray(d18_rot, dtype=np.float64) @ PANDA_TO_D18_EE_ROT.T


def decode_d18_ee_local_chunk(
    raw_chunk: np.ndarray,
    *,
    anchor_d18_pos: np.ndarray,
    anchor_d18_rot: np.ndarray,
    expected_horizon: int = 8,
) -> DecodedActionChunk:
    """Decode D18 ``ee_local_delta_pose6d`` chunk ``(H, 10)`` into D18 TCP target poses."""
    arr = np.asarray(raw_chunk, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (int(expected_horizon), 10):
        raise ValueError(
            f"Expected action chunk shape ({expected_horizon}, 10), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Policy output contains NaN or Inf values")
    p_a = np.asarray(anchor_d18_pos, dtype=np.float64).reshape(3)
    r_a = np.asarray(anchor_d18_rot, dtype=np.float64).reshape(3, 3)
    dp_local = arr[:, 0:3]
    dr_local = _rotation_from_6d(arr[:, 3:9])
    target_pos = p_a[None, :] + np.einsum("ij,hj->hi", r_a, dp_local)
    target_rot = np.einsum("ij,hjk->hik", r_a, dr_local)
    closedness = np.clip(arr[:, 9], 0.0, 1.0)
    return DecodedActionChunk(
        mode="ee_world",
        gripper_closedness=closedness,
        target_positions=target_pos,
        target_rotations=target_rot,
    )


def decode_d18_ee_local_for_panda(
    raw_chunk: np.ndarray,
    *,
    anchor_panda_pos: np.ndarray,
    anchor_panda_rot: np.ndarray,
    anchor_qpos: np.ndarray,
    expected_horizon: int = 8,
) -> DecodedActionChunk:
    """Decode D18 ``ee_local_delta_pose6d`` chunk into world Panda TCP target poses."""
    del anchor_qpos
    anchor_d18_rot = panda_rot_to_d18_rot(anchor_panda_rot)
    decoded_d18 = decode_d18_ee_local_chunk(
        raw_chunk,
        anchor_d18_pos=anchor_panda_pos,
        anchor_d18_rot=anchor_d18_rot,
        expected_horizon=expected_horizon,
    )
    assert decoded_d18.target_positions is not None
    assert decoded_d18.target_rotations is not None
    panda_rots = np.einsum(
        "hij,jk->hik", decoded_d18.target_rotations, PANDA_TO_D18_EE_ROT.T
    )
    return DecodedActionChunk(
        mode="ee_world",
        gripper_closedness=decoded_d18.gripper_closedness,
        target_positions=decoded_d18.target_positions,
        target_rotations=panda_rots,
    )


def encode_panda_targets_to_d18_ee_local(
    target_panda_positions: np.ndarray,
    target_panda_rotations: np.ndarray,
    gripper_closedness: np.ndarray,
    *,
    anchor_panda_pos: np.ndarray,
    anchor_panda_rot: np.ndarray,
) -> np.ndarray:
    """Encode world Panda target poses into exact D18 ``ee_local_delta_pose6d`` (H, 10)."""
    p_a = np.asarray(anchor_panda_pos, dtype=np.float64)
    r_a_d18 = panda_rot_to_d18_rot(anchor_panda_rot)
    pos = np.asarray(target_panda_positions, dtype=np.float64)
    rots = np.asarray(target_panda_rotations, dtype=np.float64)
    grip = np.asarray(gripper_closedness, dtype=np.float64)

    h = pos.shape[0]
    dp_local = np.einsum("ji,hj->hi", r_a_d18, pos - p_a[None, :])
    r_tgt_d18 = np.einsum("hij,jk->hik", rots, PANDA_TO_D18_EE_ROT)
    dr_local = np.einsum("ji,hjk->hik", r_a_d18, r_tgt_d18)
    rot6d = np.concatenate((dr_local[:, :, 0], dr_local[:, :, 1]), axis=-1)
    out = np.empty((h, 10), dtype=np.float32)
    out[:, 0:3] = dp_local
    out[:, 3:9] = rot6d
    out[:, 9] = np.clip(grip, 0.0, 1.0)
    return out


def rotate_camera_info_180(cam_entry: dict[str, Any]) -> dict[str, Any]:
    """Adjust OpenCV camera extrinsics and intrinsics for a 180-deg RGB rotation.

    Rotating an image 180 deg maps pixel center ``(u, v) -> (W - u, H - v)``,
    negating the camera ``+X`` and ``+Y`` axes (preserving ``+Z`` forward with
    ``det(R) = +1``) and shifting the principal point to ``(W - cx, H - cy)``.
    """
    cam2base = np.array(cam_entry["cam2base_cv"], dtype=np.float64, copy=True)
    if cam2base.shape != (4, 4):
        raise ValueError(f"Expected 4x4 cam2base_cv matrix, got shape {cam2base.shape}")
    cam2base[:3, :2] *= -1.0
    fx, fy, cx, cy = (float(v) for v in cam_entry["intrinsics"])
    w, h = int(cam_entry["image_size"][0]), int(cam_entry["image_size"][1])
    return {
        **cam_entry,
        "cam2base_cv": cam2base.tolist(),
        "intrinsics": [fx, fy, float(w) - cx, float(h) - cy],
        "image_size": [w, h],
    }


def make_policy_obs(
    ext_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    *,
    prompt: str,
    joint_qpos7: np.ndarray,
    gripper_width_m: float,
    state_mode: StateMode = "real_qpos",
    rotate_wrist_180: bool = True,
    camera_info: dict[str, Any] | None = None,
    ee_pose_base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``VlaSimPolicy`` input dict with explicit wrist-180 and state-mode contract."""
    w_img = (
        np.ascontiguousarray(wrist_rgb[::-1, ::-1])
        if rotate_wrist_180
        else np.ascontiguousarray(wrist_rgb)
    )
    e_img = np.ascontiguousarray(ext_rgb)
    state = np.zeros((8,), dtype=np.float32)
    if state_mode == "real_qpos":
        state[:7] = np.asarray(joint_qpos7, dtype=np.float32)
        state[7] = float(gripper_width_m)
        state_mask = np.ones((8,), dtype=bool)
    elif state_mode == "mask_arm_qpos":
        state[7] = float(gripper_width_m)
        state_mask = np.array([False] * 7 + [True], dtype=bool)
    elif state_mode == "mask_all_state":
        state_mask = np.zeros((8,), dtype=bool)
    else:
        raise ValueError(f"Unsupported state_mode: {state_mode!r}")
    obs: dict[str, Any] = {
        "raw_images": {
            "base_0_rgb": e_img,
            "left_wrist_0_rgb": w_img,
        },
        "state": state,
        "state_mask": state_mask,
        "prompt": prompt,
    }
    if camera_info is not None:
        obs["camera_info"] = camera_info
    if ee_pose_base is not None:
        obs["ee_pose_base"] = ee_pose_base
    return obs


def check_state_bounds(state8: np.ndarray) -> dict[str, Any]:
    """Check finite 8D state against D18 training [q01, q99] percentile range."""
    arr = np.asarray(state8, dtype=np.float64)
    if arr.shape != (8,):
        raise ValueError(f"Expected 8D state, got shape {arr.shape}")
    non_finite = ~np.isfinite(arr)
    oob = non_finite | (arr < D18_STATE_Q01) | (arr > D18_STATE_Q99)
    return {
        "in_bounds": bool(not oob.any()),
        "oob_dims": [int(i) for i in np.nonzero(oob)[0]],
        "state8": [round(float(x), 4) if math.isfinite(x) else None for x in arr],
    }


def compute_panel_sha256(panel: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest over panel dict excluding ``panel_sha256``."""
    body = {k: v for k, v in panel.items() if k != "panel_sha256"}
    payload = json.dumps(body, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_panel_digest(panel: dict[str, Any], *, expected_env: str) -> str:
    """Verify frozen panel schema, environment tag, case count, unique IDs, and SHA-256."""
    if panel.get("env") != expected_env:
        raise ValueError(f"Panel env={panel.get('env')!r} != expected {expected_env!r}")
    cases = panel.get("cases")
    if not isinstance(cases, list) or len(cases) != panel.get("num_cases"):
        raise ValueError("Panel num_cases mismatch or missing cases list")
    case_ids = [c.get("case_id") for c in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Panel contains duplicate case_id entries")
    computed = compute_panel_sha256(panel)
    stored = panel.get("panel_sha256")
    if stored != computed:
        raise ValueError(
            f"Panel SHA-256 mismatch: stored={stored!r} != computed={computed!r}"
        )
    return computed


@dataclass
class EpisodeMetrics:
    """Unified strict Pick-up verdict and mutually exclusive failure bucket."""

    strict_success: bool
    failure_bucket: Literal[
        "success",
        "approach_miss",
        "grasp_slip",
        "wrong_target",
        "sim_or_policy_error",
    ]
    failure_detail: str
    approach_5cm: bool
    min_tcp_target_dist_m: float | None
    max_target_lift_m: float
    sustained_hold_steps: int
    required_hold_steps: int
    wrong_object_lift: bool
    ever_target_contact: bool
    steps_executed: int


class LiftHoldTracker:
    """Unified strict Pick-up success/failure tracker shared across all simulators.

    Hold duration requires ``ceil(hold_seconds * control_freq_hz) + 1`` consecutive
    qualifying control samples so the observed endpoint-to-endpoint interval is at least
    ``hold_seconds`` on every backend (sampled hold).
    """

    def __init__(
        self,
        *,
        initial_target_z: float,
        initial_distractor_z: dict[str, float],
        control_freq_hz: float,
        lift_threshold_m: float = 0.05,
        hold_seconds: float = 0.5,
        approach_threshold_m: float = 0.05,
    ) -> None:
        self.initial_target_z = float(initial_target_z)
        self.initial_distractor_z = {
            k: float(v) for k, v in initial_distractor_z.items()
        }
        self.lift_threshold_m = float(lift_threshold_m)
        # +1 sample so endpoint-to-endpoint span (N-1)/Hz >= hold_seconds
        self.required_hold_steps = math.ceil(hold_seconds * control_freq_hz) + 1
        self.approach_threshold_m = float(approach_threshold_m)

        self.min_tcp_target_dist_m: float | None = None
        self.min_tcp_distractor_dist_m: float | None = None
        self.max_target_lift_m = 0.0
        self.cur_hold_steps = 0
        self.max_hold_steps = 0
        self.wrong_object_lift = False
        self.ever_target_contact = False
        self.strict_success = False
        self.steps = 0

    def update(
        self,
        *,
        tcp_pos: np.ndarray,
        target_pos: np.ndarray,
        distractor_positions: dict[str, np.ndarray],
        target_in_contact: bool,
    ) -> bool:
        """Record one control step; returns True once strict success is achieved."""
        self.steps += 1
        tcp_arr = np.asarray(tcp_pos, dtype=np.float64)
        tgt_arr = np.asarray(target_pos, dtype=np.float64)
        if not (np.all(np.isfinite(tcp_arr)) and np.all(np.isfinite(tgt_arr))):
            raise ValueError("Non-finite tcp_pos or target_pos encountered in rollout")
        t_dist = float(np.linalg.norm(tcp_arr - tgt_arr))
        if self.min_tcp_target_dist_m is None or t_dist < self.min_tcp_target_dist_m:
            self.min_tcp_target_dist_m = t_dist

        for name, dpos in distractor_positions.items():
            d_arr = np.asarray(dpos, dtype=np.float64)
            if not np.all(np.isfinite(d_arr)):
                raise ValueError(f"Non-finite distractor {name!r} position in rollout")
            dd = float(np.linalg.norm(tcp_arr - d_arr))
            if (
                self.min_tcp_distractor_dist_m is None
                or dd < self.min_tcp_distractor_dist_m
            ):
                self.min_tcp_distractor_dist_m = dd
            z0 = self.initial_distractor_z.get(name)
            if z0 is not None and (float(d_arr[2]) - z0) >= self.lift_threshold_m:
                self.wrong_object_lift = True

        if target_in_contact:
            self.ever_target_contact = True

        lift_m = float(target_pos[2]) - self.initial_target_z
        if lift_m > self.max_target_lift_m:
            self.max_target_lift_m = lift_m

        if (
            lift_m >= self.lift_threshold_m
            and target_in_contact
            and not self.wrong_object_lift
        ):
            self.cur_hold_steps += 1
            if self.cur_hold_steps > self.max_hold_steps:
                self.max_hold_steps = self.cur_hold_steps
            if self.cur_hold_steps >= self.required_hold_steps:
                self.strict_success = True
        else:
            self.cur_hold_steps = 0
        return self.strict_success

    def finalize(self, *, sim_or_policy_error: str | None = None) -> EpisodeMetrics:
        """Emit mutually exclusive failure bucket and factual subreason."""
        approach_5cm = (
            self.min_tcp_target_dist_m is not None
            and self.min_tcp_target_dist_m <= self.approach_threshold_m
        )
        if sim_or_policy_error:
            bucket: Literal[
                "success",
                "approach_miss",
                "grasp_slip",
                "wrong_target",
                "sim_or_policy_error",
            ] = "sim_or_policy_error"
            detail = sim_or_policy_error
            success = False
        elif self.strict_success and not self.wrong_object_lift:
            bucket = "success"
            detail = "success"
            success = True
        elif self.wrong_object_lift:
            bucket = "wrong_target"
            detail = "wrong_object_lifted"
            success = False
        elif (not approach_5cm) and (not self.ever_target_contact):
            if (
                self.min_tcp_distractor_dist_m is not None
                and self.min_tcp_target_dist_m is not None
                and self.min_tcp_distractor_dist_m <= self.approach_threshold_m
                and self.min_tcp_distractor_dist_m < self.min_tcp_target_dist_m
            ):
                bucket = "wrong_target"
                detail = "approached_distractor"
            else:
                bucket = "approach_miss"
                detail = "approach_miss"
            success = False
        else:
            bucket = "grasp_slip"
            if not self.ever_target_contact:
                detail = "no_bilateral_contact"
            elif self.cur_hold_steps > 0:
                detail = "hold_truncated_at_timeout"
            elif self.max_hold_steps > 0:
                detail = "hold_interrupted"
            elif self.max_target_lift_m >= self.lift_threshold_m:
                detail = "lifted_without_bilateral_contact"
            else:
                detail = "below_lift_threshold"
            success = False

        min_dist_out = (
            round(float(self.min_tcp_target_dist_m), 4)
            if self.min_tcp_target_dist_m is not None
            else None
        )
        return EpisodeMetrics(
            strict_success=success,
            failure_bucket=bucket,
            failure_detail=detail,
            approach_5cm=approach_5cm,
            min_tcp_target_dist_m=min_dist_out,
            max_target_lift_m=round(float(self.max_target_lift_m), 4),
            sustained_hold_steps=int(self.max_hold_steps),
            required_hold_steps=int(self.required_hold_steps),
            wrong_object_lift=bool(self.wrong_object_lift),
            ever_target_contact=bool(self.ever_target_contact),
            steps_executed=int(self.steps),
        )


def wilson_ci(
    successes: int, total: int, z: float = 1.959964
) -> tuple[float, float] | None:
    """Return 95% Wilson score interval for binomial proportion, or None if total == 0."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt(
        (p * (1.0 - p) / total) + (z * z) / (4.0 * total * total)
    )
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)
