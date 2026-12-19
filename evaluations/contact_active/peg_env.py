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

"""ManiSkill3 PegInsertionSide-v1 closed-loop contact-active environment adapter."""

from __future__ import annotations

import copy
import math
from typing import Any

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import sapien.physx as physx
import torch
from mani_skill.utils.structs.types import SimConfig
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import maniskill_env as ms
from rlinf.models.embodiment.contact_active_3d import (
    ContactHistoryBuffer,
    estimate_surface_relative_shift,
    foveate_multiview_depth,
)

CAMERA_ORDER: tuple[str, str] = ("base_camera", "hand_camera")
DEFAULT_FRICTION = 0.30
PANDA_MAX_GRIP_WIDTH_M = 0.08
GL_TO_CV = np.diag([1.0, -1.0, -1.0])


def _pose_to_mat(pose_obj: Any) -> np.ndarray:
    p = pose_obj.p[0].detach().cpu().numpy().astype(np.float64)
    q = pose_obj.q[0].detach().cpu().numpy().astype(np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    mat[:3, 3] = p
    return mat


def _clone_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        if isinstance(v, dict):
            out[k] = _clone_state_dict(v)
        elif isinstance(v, torch.Tensor):
            out[k] = v.clone()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = copy.deepcopy(v)
    return out


def _depth_to_meters(depth_raw: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = (
        depth_raw.detach().cpu().numpy()
        if isinstance(depth_raw, torch.Tensor)
        else np.asarray(depth_raw)
    )
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    d = arr.astype(np.float32)
    d_m = d / 1000.0
    d_m[(d <= 0.0) | (d >= 30000.0)] = np.nan
    return d_m


def _build_topdown_grasp_rot_for_peg(peg_rot: np.ndarray) -> np.ndarray:
    """Align Panda TCP +X with peg +X, +Z downward, jaws (+Y) across peg width."""
    x_peg = peg_rot[:, 0].copy()
    x_peg[2] = 0.0
    x_peg /= np.linalg.norm(x_peg)
    z_tcp = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_tcp = np.cross(z_tcp, x_peg)
    y_tcp /= np.linalg.norm(y_tcp)
    x_tcp = np.cross(y_tcp, z_tcp)
    return np.column_stack([x_tcp, y_tcp, z_tcp])


def _delta_world_to_ms_action(
    env: gym.Env,
    dp_w: np.ndarray,
    dr_w_rotvec: np.ndarray,
    grip_closedness: float,
    max_step_pos: float = 0.03,
    max_step_rot: float = 0.09,
) -> np.ndarray:
    """Map world-frame EE delta to normalized ManiSkill `pd_ee_delta_pose`."""
    ctrl = env.unwrapped.agent.controller.controllers["arm"]
    cfg = ctrl.config
    _, r_w, _, _, _, rr_w = ms._get_ms_state(env)
    cur_r_b = rr_w.T @ r_w

    dp_b = rr_w.T @ dp_w
    d_norm = float(np.linalg.norm(dp_b))
    if d_norm > max_step_pos:
        dp_b = dp_b * (max_step_pos / d_norm)
    dp_cmd = (cur_r_b.T @ dp_b) if "body_translation" in cfg.frame else dp_b

    dr_b_vec = rr_w.T @ dr_w_rotvec
    ang = float(np.linalg.norm(dr_b_vec))
    if ang > max_step_rot:
        dr_b_vec = dr_b_vec * (max_step_rot / ang)
    if "body_aligned_body_rotation" in cfg.frame:
        r_err = cur_r_b.T @ Rotation.from_rotvec(dr_b_vec).as_matrix() @ cur_r_b
    else:
        r_err = Rotation.from_rotvec(dr_b_vec).as_matrix()
    deuler_xyz = Rotation.from_matrix(r_err).as_euler("XYZ", degrees=False)

    pos_hi = np.broadcast_to(np.asarray(cfg.pos_upper, dtype=np.float64), 3)
    pos_lo = np.broadcast_to(np.asarray(cfg.pos_lower, dtype=np.float64), 3)
    u_pos = np.clip((2.0 * dp_cmd - (pos_hi + pos_lo)) / (pos_hi - pos_lo), -1.0, 1.0)

    rot_scale = float(np.asarray(cfg.rot_lower).reshape(-1)[0])
    u_rot = deuler_xyz / rot_scale
    u_rot_norm = float(np.linalg.norm(u_rot))
    if u_rot_norm > 1.0:
        u_rot = u_rot / u_rot_norm

    u_grip = float(1.0 - 2.0 * np.clip(float(grip_closedness), 0.0, 1.0))
    return np.concatenate([u_pos, u_rot, [u_grip]]).astype(np.float32)


def _set_actor_friction(actor: Any, friction: float) -> None:
    comp = actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
    if comp is None:
        return
    for shape in comp.collision_shapes:
        mat = shape.physical_material
        mat.set_static_friction(float(friction))
        mat.set_dynamic_friction(float(friction))


class PegInsertionContactEnv:
    """Closed-loop contact-active wrapper around ManiSkill3 `PegInsertionSide-v1`."""

    def __init__(
        self,
        *,
        img_wh: tuple[int, int] = (256, 144),
        max_steps: int = 25,
        substeps: int = 5,
        max_step_m: float = 0.010,
        history_len: int = 6,
        local_radius_m: float = 0.12,
        n_local: int = 128,
        global_grid_hw: tuple[int, int] = (8, 16),
        gap_m: float = 0.0025,
        randomize_physics: bool = False,
    ) -> None:
        self.img_wh = (int(img_wh[0]), int(img_wh[1]))
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.max_step_m = float(max_step_m)
        self.history_len = int(history_len)
        self.local_radius_m = float(local_radius_m)
        self.n_local = int(n_local)
        self.global_grid_hw = (int(global_grid_hw[0]), int(global_grid_hw[1]))
        self.gap_m = float(gap_m)
        self.randomize_physics = bool(randomize_physics)

        self.env = gym.make(
            "PegInsertionSide-v1",
            obs_mode="depth",
            reward_mode="none",
            control_mode="pd_ee_delta_pose",
            robot_uids="panda_wristcam",
            sim_backend="cpu",
            render_mode="rgb_array",
            max_episode_steps=None,
            sensor_configs={"width": self.img_wh[0], "height": self.img_wh[1]},
            sim_config=SimConfig(control_freq=20, sim_freq=100),
        )
        self._history = ContactHistoryBuffer(max_len=self.history_len)
        self._step_count = 0
        self._seed = 0
        self._hidden_offset_m = 0.0
        self._hidden_dz_m = 0.0
        self._peg_friction = DEFAULT_FRICTION
        self._box_friction = DEFAULT_FRICTION
        self._applied_peg_friction: float | None = None
        self._applied_box_friction: float | None = None
        self._gain_scale = 1.0
        self._step_scale = 1.0
        self._prev_progress_m = 0.0
        self._hold_rot_w = np.eye(3, dtype=np.float64)
        self._hold_bias_pos_w = np.zeros(3, dtype=np.float64)
        self._hold_bias_rot_w = np.zeros(3, dtype=np.float64)
        self._start_p_ee_base = np.zeros(3, dtype=np.float64)
        self._start_r_ee_base = np.eye(3, dtype=np.float64)
        self._prev_p_ee_base = np.zeros(3, dtype=np.float64)
        self._prev_pts_base = np.zeros((0, 3), dtype=np.float64)
        self._prev_pts_valid = np.zeros(0, dtype=bool)
        self._last_obs: dict[str, np.ndarray] = {}

    def close(self) -> None:
        self.env.close()

    def _step_physics(self, act: np.ndarray) -> None:
        """Advance physics one control step without observation/reward overhead."""
        eu = self.env.unwrapped
        eu._step_action(act)
        eu._elapsed_steps += 1

    def _apply_friction(self, peg_friction: float, box_friction: float) -> None:
        """Apply peg/box friction only when values differ from cached PhysX state."""
        eu = self.env.unwrapped
        if self._applied_peg_friction != peg_friction:
            _set_actor_friction(eu.peg, peg_friction)
            self._applied_peg_friction = peg_friction
        if self._applied_box_friction != box_friction:
            _set_actor_friction(eu.box, box_friction)
            self._applied_box_friction = box_friction

    def _ee_base_pose(self) -> tuple[np.ndarray, np.ndarray, float]:
        p_w, r_w, _, grip_w, rp_w, rr_w = ms._get_ms_state(self.env)
        p_ee_base = rr_w.T @ (p_w - rp_w)
        r_ee_base = rr_w.T @ r_w
        return p_ee_base, r_ee_base, grip_w

    def _extract_multiview(
        self, raw_obs: dict[str, Any]
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        _, _, _, _, rp_w, rr_w = ms._get_ms_state(self.env)
        world_to_base = np.eye(4, dtype=np.float64)
        world_to_base[:3, :3] = rr_w.T
        world_to_base[:3, 3] = -rr_w.T @ rp_w

        depths: list[np.ndarray] = []
        cam2base_list: list[np.ndarray] = []
        intr_list: list[np.ndarray] = []
        for cam in CAMERA_ORDER:
            depths.append(_depth_to_meters(raw_obs["sensor_data"][cam]["depth"]))
            sp = raw_obs["sensor_param"][cam]
            c2w_gl = sp["cam2world_gl"][0].detach().cpu().numpy().astype(np.float64)
            c2w_cv = c2w_gl.copy()
            c2w_cv[:3, :3] = c2w_gl[:3, :3] @ GL_TO_CV
            cam2base_list.append(world_to_base @ c2w_cv)
            intr_list.append(
                sp["intrinsic_cv"][0].detach().cpu().numpy().astype(np.float64)
            )
        return depths, cam2base_list, intr_list

    def _render_foveation(
        self, raw_obs: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
        p_ee_base, r_ee_base, grip_w = self._ee_base_pose()
        depths, cam2base, intr = self._extract_multiview(raw_obs)
        fov = foveate_multiview_depth(
            depths,
            cam2base,
            intr,
            p_ee_base,
            r_ee_base,
            local_radius_m=self.local_radius_m,
            n_local=self.n_local,
            global_grid_hw=self.global_grid_hw,
            compute_surface_centroid=False,
        )
        pts_base = fov["pts_ee"][:, :3].astype(np.float64) @ r_ee_base.T + p_ee_base
        return fov, pts_base, p_ee_base, r_ee_base, grip_w

    def _build_obs(
        self,
        fov: dict[str, Any],
        p_ee_base: np.ndarray,
        r_ee_base: np.ndarray,
        grip_w: float,
    ) -> dict[str, np.ndarray]:
        """Build strictly unprivileged policy observation dictionary."""
        hist_feat, hist_valid = self._history.to_ee_features(r_ee_base)
        rel_start_ee = self._start_r_ee_base.T @ (p_ee_base - self._start_p_ee_base)
        grip_norm = float(np.clip(grip_w / PANDA_MAX_GRIP_WIDTH_M, 0.0, 1.0))
        proprio = np.array(
            [rel_start_ee[0], rel_start_ee[1], rel_start_ee[2], grip_norm],
            dtype=np.float32,
        )
        return {
            "pts_ee": np.asarray(fov["pts_ee"], dtype=np.float32),
            "pts_valid": np.asarray(fov["pts_valid"], dtype=bool),
            "hist_feat": hist_feat,
            "hist_valid": hist_valid,
            "proprio": proprio,
        }

    def _privileged_metrics(self) -> dict[str, Any]:
        eu = self.env.unwrapped
        ev = eu.evaluate()
        head_at_hole = (
            ev["peg_head_pos_at_hole"][0].detach().cpu().numpy().astype(np.float64)
        )
        peg_len = float(eu.peg_half_sizes[0, 0].item())
        peg_rad = float(eu.peg_half_sizes[0, 1].item())
        hole_rad = float(eu.box_hole_radii[0].item())
        in_hole_face = (
            abs(float(head_at_hole[1])) <= hole_rad + 0.008
            and abs(float(head_at_hole[2])) <= hole_rad + 0.008
        )
        progress_m = float(head_at_hole[0] - (-peg_len)) if in_hole_face else 0.0
        is_grasping = bool(eu.agent.is_grasping(eu.peg, max_angle=60).item())
        success = bool(ev["success"].item())
        return {
            "seed": self._seed,
            "step": self._step_count,
            "hidden_offset_mm": float(self._hidden_offset_m * 1000.0),
            "hidden_dz_mm": float(self._hidden_dz_m * 1000.0),
            "hole_progress_mm": float(progress_m * 1000.0),
            "peg_head_in_hole_yz_mm": [
                float(head_at_hole[1] * 1000.0),
                float(head_at_hole[2] * 1000.0),
            ],
            "peg_head_in_hole_xyz_mm": [float(v * 1000.0) for v in head_at_hole],
            "radial_clearance_mm": float((hole_rad - peg_rad) * 1000.0),
            "is_grasping": is_grasping,
            "success": success,
            "_progress_m": progress_m,
            "_peg_len_m": peg_len,
        }

    def _move_tcp_to(
        self,
        pos_t: np.ndarray,
        rot_t: np.ndarray,
        grip: float,
        *,
        max_iters: int = 80,
        pos_tol: float = 0.003,
        rot_tol: float = 0.02,
        speed: float = 0.03,
    ) -> None:
        for _ in range(max_iters):
            p_w, r_w, _, _, _, _ = ms._get_ms_state(self.env)
            dp_w = pos_t - p_w
            rv_w = Rotation.from_matrix(rot_t @ r_w.T).as_rotvec()
            act = _delta_world_to_ms_action(
                self.env,
                dp_w * 2.0,
                rv_w * 2.0,
                grip,
                max_step_pos=speed,
                max_step_rot=0.09,
            )
            self._step_physics(act)
            if float(np.linalg.norm(dp_w)) < pos_tol and (
                float(np.linalg.norm(rv_w)) < rot_tol
            ):
                return

    def _align_peg_head_free_space(
        self,
        target_head_xyz_hole: np.ndarray,
        r_hole: np.ndarray,
        p_hole: np.ndarray,
        *,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
        speed: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        eu = self.env.unwrapped
        int_pos = np.zeros(3, dtype=np.float64)
        int_rot = np.zeros(3, dtype=np.float64)
        tgt_head_w = r_hole @ target_head_xyz_hole + p_hole

        for _ in range(max_iters):
            t_peg = _pose_to_mat(eu.peg.pose)
            t_head = _pose_to_mat(eu.peg_head_pose)
            t_tcp = _pose_to_mat(eu.agent.tcp.pose)

            best_r = r_hole
            best_ang = 1e9
            for k90 in range(4):
                r_cand = (
                    r_hole @ Rotation.from_euler("x", k90 * math.pi / 2).as_matrix()
                )
                ang = float(
                    np.linalg.norm(
                        Rotation.from_matrix(r_cand @ t_peg[:3, :3].T).as_rotvec()
                    )
                )
                if ang < best_ang:
                    best_ang = ang
                    best_r = r_cand

            rv_err = Rotation.from_matrix(best_r @ t_peg[:3, :3].T).as_rotvec()
            r_tcp_to_head = t_head[:3, 3] - t_tcp[:3, 3]
            pos_err = tgt_head_w - t_head[:3, 3]
            if (
                float(np.linalg.norm(pos_err)) < pos_tol
                and float(np.linalg.norm(rv_err)) < rot_tol
            ):
                break

            int_pos = np.clip(int_pos + pos_err * 0.15, -0.02, 0.02)
            int_rot = np.clip(int_rot + rv_err * 0.15, -0.10, 0.10)
            rv_cmd = rv_err * 1.6 + int_rot
            rv_n = float(np.linalg.norm(rv_cmd))
            if rv_n > 0.08:
                rv_cmd = rv_cmd * (0.08 / rv_n)
            dp_cmd = (pos_err * 1.8 + int_pos) - np.cross(rv_cmd, r_tcp_to_head)
            act = _delta_world_to_ms_action(
                self.env, dp_cmd, rv_cmd, 1.0, max_step_pos=speed, max_step_rot=0.08
            )
            self._step_physics(act)
        return int_pos, int_rot

    def reset(
        self,
        seed: int | None = None,
        hidden_offset_range_mm: tuple[float, float] = (3.5, 5.5),
        sign_mode: str = "random",
        dz_offset_range_mm: tuple[float, float] = (0.0, 0.0),
        randomize_physics: bool | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset episode, stage peg 2.5 mm before hole with hidden lateral offset."""
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        self._seed = int(seed)
        rng = np.random.default_rng(self._seed + 104729)
        use_dr = (
            self.randomize_physics
            if randomize_physics is None
            else bool(randomize_physics)
        )

        off_lo, off_hi = (
            float(hidden_offset_range_mm[0]),
            float(hidden_offset_range_mm[1]),
        )
        mag_mm = float(rng.uniform(off_lo, off_hi)) if off_hi > off_lo else off_lo
        if sign_mode in ("pos", "+", "+1"):
            sign = 1.0
        elif sign_mode in ("neg", "-", "-1"):
            sign = -1.0
        elif sign_mode == "alt":
            sign = 1.0 if (self._seed % 2 == 0) else -1.0
        elif sign_mode == "random":
            sign = float(rng.choice([-1.0, 1.0]))
        else:
            raise ValueError(f"Unsupported sign_mode={sign_mode!r}")
        self._hidden_offset_m = sign * mag_mm / 1000.0

        dz_lo, dz_hi = float(dz_offset_range_mm[0]), float(dz_offset_range_mm[1])
        if dz_hi <= 0.0:
            self._hidden_dz_m = 0.0
        elif dz_lo <= 0.0:
            self._hidden_dz_m = float(rng.uniform(-dz_hi, dz_hi)) / 1000.0
        else:
            dz_sign = float(rng.choice([-1.0, 1.0]))
            self._hidden_dz_m = dz_sign * float(rng.uniform(dz_lo, dz_hi)) / 1000.0

        eu = self.env.unwrapped
        orig_obs_mode = getattr(eu, "_obs_mode", "depth")
        try:
            eu._obs_mode = "none"
            self.env.reset(seed=self._seed)
            self._applied_peg_friction = None
            self._applied_box_friction = None
            for _ in range(4):
                self._step_physics(np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32))

            peg_len = float(eu.peg_half_sizes[0, 0].item())
            t_peg0 = _pose_to_mat(eu.peg.pose)
            t_hole = _pose_to_mat(eu.box_hole_pose)
            r_hole, p_hole = t_hole[:3, :3], t_hole[:3, 3]

            g_tail_off = max(0.045, min(peg_len * 0.50 + 0.012, peg_len - 0.025))
            grasp_pos_w = (
                t_peg0[:3, :3] @ np.array([-g_tail_off, 0.0, 0.0]) + t_peg0[:3, 3]
            )
            grasp_rot_w = _build_topdown_grasp_rot_for_peg(t_peg0[:3, :3])

            self._move_tcp_to(
                grasp_pos_w + np.array([0.0, 0.0, 0.12]),
                grasp_rot_w,
                0.0,
                max_iters=70,
                pos_tol=0.005,
            )
            self._move_tcp_to(
                grasp_pos_w,
                grasp_rot_w,
                0.0,
                max_iters=60,
                pos_tol=0.003,
                speed=0.015,
            )
            for _ in range(20):
                p_w, r_w, _, _, _, _ = ms._get_ms_state(self.env)
                dp_w = grasp_pos_w - p_w
                rv_w = Rotation.from_matrix(grasp_rot_w @ r_w.T).as_rotvec()
                act = _delta_world_to_ms_action(
                    self.env, dp_w, rv_w, 1.0, max_step_pos=0.005, max_step_rot=0.05
                )
                self._step_physics(act)
            self._move_tcp_to(
                grasp_pos_w + np.array([0.0, 0.0, 0.10]),
                grasp_rot_w,
                1.0,
                max_iters=60,
                pos_tol=0.005,
                speed=0.015,
            )

            self._align_peg_head_free_space(
                np.array([-peg_len - 0.035, self._hidden_offset_m, self._hidden_dz_m]),
                r_hole,
                p_hole,
                max_iters=90,
                pos_tol=0.002,
                rot_tol=0.015,
                speed=0.03,
            )
            int_pos, int_rot = self._align_peg_head_free_space(
                np.array(
                    [-peg_len - self.gap_m, self._hidden_offset_m, self._hidden_dz_m]
                ),
                r_hole,
                p_hole,
                max_iters=90,
                pos_tol=0.00035,
                rot_tol=0.005,
                speed=0.012,
            )

            # Apply episode physics DR after clean free-space staging.
            if use_dr:
                self._peg_friction = float(rng.uniform(0.18, 0.55))
                self._box_friction = float(rng.uniform(0.18, 0.55))
                self._gain_scale = float(rng.uniform(0.75, 1.25))
                self._step_scale = float(rng.uniform(0.90, 1.10))
            else:
                self._peg_friction = DEFAULT_FRICTION
                self._box_friction = DEFAULT_FRICTION
                self._gain_scale = 1.0
                self._step_scale = 1.0
            self._apply_friction(self._peg_friction, self._box_friction)

            # Hold 6 settling steps while calibrating static gravity-sag feedforward.
            p_hold, r_hold, _, _, _, _ = ms._get_ms_state(self.env)
            self._hold_rot_w = r_hold.copy()
            bias_p = int_pos.copy()
            bias_r = int_rot.copy()
            pos_gain_hold = 1.6 * self._gain_scale
            for _ in range(6):
                p_cur, r_cur, _, _, _, _ = ms._get_ms_state(self.env)
                dp_e = p_hold - p_cur
                rv_e = Rotation.from_matrix(self._hold_rot_w @ r_cur.T).as_rotvec()
                bias_p = np.clip(bias_p + dp_e * 0.45, -0.02, 0.02)
                bias_r = np.clip(bias_r + rv_e * 0.45, -0.10, 0.10)
                act = _delta_world_to_ms_action(
                    self.env,
                    dp_e * pos_gain_hold + bias_p,
                    rv_e * 1.8 + bias_r,
                    1.0,
                    max_step_pos=0.012 * self._step_scale,
                    max_step_rot=0.05,
                )
                self._step_physics(act)
            self._hold_bias_pos_w = bias_p
            self._hold_bias_rot_w = bias_r
        finally:
            eu._obs_mode = orig_obs_mode

        raw_obs = eu.get_obs(info={})
        self._history.reset()
        self._step_count = 0
        fov, pts_base, p_ee_base, r_ee_base, grip_w = self._render_foveation(raw_obs)
        self._start_p_ee_base = p_ee_base.copy()
        self._start_r_ee_base = r_ee_base.copy()
        self._prev_p_ee_base = p_ee_base.copy()
        self._prev_pts_base = pts_base.copy()
        self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

        metrics = self._privileged_metrics()
        self._prev_progress_m = max(0.0, float(metrics.pop("_progress_m")))
        metrics.pop("_peg_len_m")
        metrics["physics_dr"] = {
            "enabled": use_dr,
            "peg_friction": round(self._peg_friction, 3),
            "box_friction": round(self._box_friction, 3),
            "gain_scale": round(self._gain_scale, 3),
            "step_scale": round(self._step_scale, 3),
        }

        obs = self._build_obs(fov, p_ee_base, r_ee_base, grip_w)
        self._last_obs = {k: v.copy() for k, v in obs.items()}
        return obs, metrics

    def _substep_targets_ee(self, u_cmd_ee: np.ndarray) -> list[np.ndarray]:
        """Schedule EE waypoints: align laterally before push, retract before shift."""
        n = self.substeps
        u_ax = np.array([u_cmd_ee[0], 0.0, 0.0], dtype=np.float64)
        u_lat = np.array([0.0, u_cmd_ee[1], u_cmd_ee[2]], dtype=np.float64)
        has_ax = abs(float(u_cmd_ee[0])) > 1e-5
        has_lat = float(math.hypot(u_cmd_ee[1], u_cmd_ee[2])) > 1e-5

        waypoints: list[np.ndarray] = []
        if has_ax and has_lat and n >= 2:
            n_first = max(1, n // 2)
            n_second = n - n_first
            first, second = (u_lat, u_ax) if u_cmd_ee[0] > 0.0 else (u_ax, u_lat)
            for k in range(1, n_first + 1):
                waypoints.append(first * (k / float(n_first)))
            for k in range(1, n_second + 1):
                waypoints.append(first + second * (k / float(n_second)))
            return waypoints

        for k in range(1, n + 1):
            waypoints.append(u_cmd_ee * (k / float(n)))
        return waypoints

    def step(
        self, action_3d: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one EE-local continuous macro-step and update contact history."""
        a = np.clip(np.asarray(action_3d, dtype=np.float64).reshape(3), -1.0, 1.0)
        u_cmd_ee = a * self.max_step_m
        u_exec_ee = u_cmd_ee * self._step_scale

        p_start_w, r_start_w, _, _, rp_w, rr_w = ms._get_ms_state(self.env)
        p_start_base = rr_w.T @ (p_start_w - rp_w)
        r_start_base = rr_w.T @ r_start_w
        u_cmd_base = r_start_base @ u_cmd_ee

        waypoints_ee = self._substep_targets_ee(u_exec_ee)
        pos_gain = 1.6 * self._gain_scale
        rot_gain = 1.8
        max_sub_pos = 0.012 * self._step_scale

        eu = self.env.unwrapped
        for wp_ee in waypoints_ee:
            p_tgt_w = p_start_w + r_start_w @ wp_ee
            p_cur, r_cur, _, _, _, _ = ms._get_ms_state(self.env)
            dp_e = p_tgt_w - p_cur
            rv_e = Rotation.from_matrix(self._hold_rot_w @ r_cur.T).as_rotvec()
            act = _delta_world_to_ms_action(
                self.env,
                dp_e * pos_gain + self._hold_bias_pos_w,
                rv_e * rot_gain + self._hold_bias_rot_w,
                1.0,
                max_step_pos=max_sub_pos,
                max_step_rot=0.05,
            )
            self._step_physics(act)

        self._step_count += 1
        raw_obs = eu.get_obs(info={})
        fov, pts_base, p_ee_base, r_ee_base, grip_w = self._render_foveation(raw_obs)

        dx_real_base = p_ee_base - p_start_base
        dp_surf_ee, surf_valid = estimate_surface_relative_shift(
            self._prev_pts_base,
            self._prev_pts_valid,
            pts_base,
            fov["pts_valid"],
            self._prev_p_ee_base,
            p_ee_base,
            r_ee_base,
        )
        dp_surf_base = r_ee_base @ dp_surf_ee.astype(np.float64)
        grip_norm = float(np.clip(grip_w / PANDA_MAX_GRIP_WIDTH_M, 0.0, 1.0))

        self._history.append(
            u_cmd_base=u_cmd_base,
            dx_real_base=dx_real_base,
            dp_surf_rel_base=dp_surf_base,
            surf_valid=surf_valid,
            grip_cmd=-1.0,
            grip_width_norm=grip_norm,
        )
        self._prev_p_ee_base = p_ee_base.copy()
        self._prev_pts_base = pts_base.copy()
        self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

        metrics = self._privileged_metrics()
        progress_m = float(metrics.pop("_progress_m"))
        peg_len_m = float(metrics.pop("_peg_len_m"))
        clipped_prog = float(np.clip(progress_m, 0.0, peg_len_m + 0.02))
        delta_prog = float(np.clip(clipped_prog - self._prev_progress_m, 0.0, 0.02))
        self._prev_progress_m = max(self._prev_progress_m, clipped_prog)

        success = bool(metrics["success"])
        is_grasping = bool(metrics["is_grasping"])
        reward = float(delta_prog * 20.0 - 0.02)
        if success:
            reward += 10.0
        elif not is_grasping:
            reward -= 2.0

        terminated = success or (not is_grasping)
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        dx_real_ee = r_start_base.T @ dx_real_base
        e_ee = u_cmd_ee - dx_real_ee
        metrics.update(
            {
                "u_cmd_ee_mm": [float(v * 1000.0) for v in u_cmd_ee],
                "dx_real_ee_mm": [float(v * 1000.0) for v in dx_real_ee],
                "e_axial_mm": float(e_ee[0] * 1000.0),
                "e_lateral_mm": float(e_ee[1] * 1000.0),
                "e_vertical_mm": float(e_ee[2] * 1000.0),
                "e_norm_mm": float(np.linalg.norm(e_ee) * 1000.0),
                "surf_shift_ee_mm": [float(v * 1000.0) for v in dp_surf_ee],
                "surf_shift_valid": bool(surf_valid),
                "made_progress": bool(delta_prog > 1e-4),
            }
        )

        obs = self._build_obs(fov, p_ee_base, r_ee_base, grip_w)
        self._last_obs = {k: v.copy() for k, v in obs.items()}
        return obs, reward, terminated, truncated, metrics

    def clone_state(self) -> dict[str, Any]:
        """Deep-clone full simulator, controller, and contact-history state."""
        eu = self.env.unwrapped
        ctrl_targets: dict[str, Any] = {}
        for name, ctrl in eu.agent.controller.controllers.items():
            tq = getattr(ctrl, "_target_qpos", None)
            ctrl_targets[name] = tq.clone() if isinstance(tq, torch.Tensor) else None
        return {
            "env_state": _clone_state_dict(eu.get_state_dict()),
            "ctrl_targets": ctrl_targets,
            "history": self._history.clone(),
            "step_count": self._step_count,
            "seed": self._seed,
            "hidden_offset_m": self._hidden_offset_m,
            "hidden_dz_m": self._hidden_dz_m,
            "peg_friction": self._peg_friction,
            "box_friction": self._box_friction,
            "gain_scale": self._gain_scale,
            "step_scale": self._step_scale,
            "prev_progress_m": self._prev_progress_m,
            "hold_rot_w": self._hold_rot_w.copy(),
            "hold_bias_pos_w": self._hold_bias_pos_w.copy(),
            "hold_bias_rot_w": self._hold_bias_rot_w.copy(),
            "start_p_ee_base": self._start_p_ee_base.copy(),
            "start_r_ee_base": self._start_r_ee_base.copy(),
            "prev_p_ee_base": self._prev_p_ee_base.copy(),
            "prev_pts_base": self._prev_pts_base.copy(),
            "prev_pts_valid": self._prev_pts_valid.copy(),
            "last_obs": {k: v.copy() for k, v in self._last_obs.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> dict[str, np.ndarray]:
        """Restore exact cloned state for bit-repeatable counterfactual branching."""
        eu = self.env.unwrapped
        eu.set_state_dict(_clone_state_dict(snap["env_state"]))
        for name, ctrl in eu.agent.controller.controllers.items():
            tq = snap["ctrl_targets"].get(name)
            if tq is not None:
                ctrl._target_qpos = tq.clone()
                ctrl.set_drive_targets(ctrl._target_qpos)

        self._history = snap["history"].clone()
        self._step_count = int(snap["step_count"])
        self._seed = int(snap["seed"])
        self._hidden_offset_m = float(snap["hidden_offset_m"])
        self._hidden_dz_m = float(snap["hidden_dz_m"])
        self._peg_friction = float(snap["peg_friction"])
        self._box_friction = float(snap["box_friction"])
        self._gain_scale = float(snap["gain_scale"])
        self._step_scale = float(snap["step_scale"])
        self._apply_friction(self._peg_friction, self._box_friction)

        self._prev_progress_m = float(snap["prev_progress_m"])
        self._hold_rot_w = snap["hold_rot_w"].copy()
        self._hold_bias_pos_w = snap["hold_bias_pos_w"].copy()
        self._hold_bias_rot_w = snap["hold_bias_rot_w"].copy()
        self._start_p_ee_base = snap["start_p_ee_base"].copy()
        self._start_r_ee_base = snap["start_r_ee_base"].copy()
        self._prev_p_ee_base = snap["prev_p_ee_base"].copy()
        self._prev_pts_base = snap["prev_pts_base"].copy()
        self._prev_pts_valid = snap["prev_pts_valid"].copy()
        self._last_obs = {k: v.copy() for k, v in snap["last_obs"].items()}
        return {k: v.copy() for k, v in self._last_obs.items()}

    def expert_action(self) -> np.ndarray:
        """Compute privileged closed-loop expert action in EE-local `[-1, 1]^3`."""
        eu = self.env.unwrapped
        t_hole = _pose_to_mat(eu.box_hole_pose)
        t_head = _pose_to_mat(eu.peg_head_pose)
        _, r_tcp_w, _, _, _, _ = ms._get_ms_state(self.env)

        r_hole, p_hole = t_hole[:3, :3], t_hole[:3, 3]
        peg_len = float(eu.peg_half_sizes[0, 0].item())
        head_in_hole = r_hole.T @ (t_head[:3, 3] - p_hole)
        x_prog = float(head_in_hole[0] - (-peg_len))
        y_err = float(-head_in_hole[1])
        z_err = float(-head_in_hole[2])
        radial_err = math.hypot(y_err, z_err)

        if x_prog < 0.004 and radial_err > 0.0012:
            dx_h = -0.003 if x_prog > -0.0015 else 0.0
            dy_h = float(np.clip(y_err * 1.15, -self.max_step_m, self.max_step_m))
            dz_h = float(np.clip(z_err * 1.15, -self.max_step_m, self.max_step_m))
        else:
            dx_h = self.max_step_m
            dy_h = float(np.clip(y_err, -0.003, 0.003))
            dz_h = float(np.clip(z_err, -0.003, 0.003))

        dp_w = r_hole @ np.array([dx_h, dy_h, dz_h], dtype=np.float64)
        u_ee = r_tcp_w.T @ dp_w
        return np.clip(u_ee / self.max_step_m, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def candidate_branch_actions() -> np.ndarray:
        """Return K=7 unprivileged EE-local continuous candidate branch actions.

        Order:
            0: fwd_push      (+10 mm axial)
            1: probe_+lat+fwd (+5 mm +Y_ee, then +8 mm axial)
            2: probe_-lat+fwd (-5 mm -Y_ee, then +8 mm axial)
            3: probe_+vert+fwd (+3 mm +Z_ee, then +8 mm axial)
            4: probe_-vert+fwd (-3 mm -Z_ee, then +8 mm axial)
            5: retract_+lat  (-3 mm axial, then +10 mm +Y_ee)
            6: retract_-lat  (-3 mm axial, then -10 mm -Y_ee)
        """
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.5, 0.0],
                [0.8, -0.5, 0.0],
                [0.8, 0.0, 0.3],
                [0.8, 0.0, -0.3],
                [-0.3, 1.0, 0.0],
                [-0.3, -1.0, 0.0],
            ],
            dtype=np.float32,
        )

    def lookahead_action(self) -> np.ndarray:
        """Return axial forward-push follow-up action for 2-step lookahead."""
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def is_blocked(self, obs: dict[str, np.ndarray]) -> bool:
        """Detect peg contact-blocked state (`|e| > 2 mm` and `rho < 0.45`)."""
        hist_valid = np.asarray(obs["hist_valid"], dtype=bool)
        valid_idx = np.flatnonzero(hist_valid)
        if valid_idx.size == 0:
            return False
        last = obs["hist_feat"][int(valid_idx[-1])]
        e_norm_m = float(np.linalg.norm(last[6:9]))
        rho = float(last[12])
        return (e_norm_m > 0.002) and (rho < 0.45)
