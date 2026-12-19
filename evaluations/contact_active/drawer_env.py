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

"""Cross-engine contact-active articulated drawer environment adapters.

Provides:
- `MuJoCoDrawerContactEnv`: source training adapter (`vla_sim_datagen`
  `drawer_open_close`, FR3 + Robotiq 2F-85) with randomized approach yaw
  mismatch, staging offset, slide friction/damping DR, and controller
  compliance DR.
- `LiberoDrawerContactEnv`: zero-shot cross-engine evaluation adapter
  (`libero_goal` Task 0 middle drawer, `panda_robotiq85`, `OSC_POSE`,
  `d18_aligned` cameras, configurable `kp in {50, 150, 300}`).

Both adapters share the exact same canonical D18 EE frame (`+Z_ee` pointing
horizontally into the drawer front panel, `-Z_ee` nominal pull direction,
`+X_ee = +Z_world` vertical jaw opening axis, `+Y_ee = Z_ee x X_ee` horizontal
axis along the handle bar), identical 4D continuous EE-local action space, and
identical unprivileged 3D foveated + dual-channel differential contact-history
observation contract.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import libero_env as le
from evaluations.cross_sim import libero_robotiq_gripper as lrg
from evaluations.cross_sim.contract import (
    d18_rot_to_panda_rot,
    panda_rot_to_d18_rot,
)

_DP_ROOT = Path("/mnt/public/daibo/pickup/data-generation/datapipeline20261202")
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])
_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)

_DEFAULT_VLA_SIM_ENV: dict[str, str] = {
    "VLA_SIM_FR3_MODEL_XML": (
        "/mnt/public/daibo/results/"
        "pickup_standard_eval_smoke_20261123T172922/franka_assets/model.xml"
    ),
    "VLA_SIM_GRIPPER_LUT_NPZ": (
        "/mnt/public/daibo/pickup/data-generation/fixed-scene/"
        "molmo_gripper_geometry.npz"
    ),
    "VLA_SIM_ASSETS_JSON": (
        "/mnt/public/daibo/pickup/assets/d13_sim2real_v2/ASSETS_D13.json"
    ),
    "VLA_SIM_TEXTURES_DIR": (
        "/mnt/public/daibo/pickup/assets/d13_sim2real_v2/textures"
    ),
}

_MUJOCO_CAMERAS: tuple[str, str] = (
    "calibrated_external",
    "robot_0/calibrated_wrist",
)
_LIBERO_CAMERA_OBS_KEYS: tuple[str, ...] = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "agentview_depth",
    "robot0_eye_in_hand_depth",
)

# Multi-seed elbow configurations for reliable horizontal FR3 IK across
# tangential cabinet placements and +/-40 deg approach yaw mismatch.
_FR3_HORIZONTAL_IK_SEEDS: tuple[np.ndarray, ...] = (
    np.array([0.0, -0.30, 0.0, -2.20, 0.0, 2.00, 0.0], dtype=np.float64),
    np.array([0.0, -0.30, 0.0, -2.20, 1.50, 2.00, 0.0], dtype=np.float64),
    np.array([0.0, -0.30, 0.0, -2.20, -1.50, 2.00, 0.0], dtype=np.float64),
    np.array([-0.30, 0.40, -0.80, -2.00, 1.60, 1.80, 0.0], dtype=np.float64),
    np.array([0.30, 0.40, 0.80, -2.00, -1.60, 1.80, 0.0], dtype=np.float64),
    np.array([0.0, 0.20, -0.50, -1.80, 1.40, 2.20, 0.70], dtype=np.float64),
    np.array([0.0, 0.20, 0.50, -1.80, -1.40, 2.20, -0.70], dtype=np.float64),
    np.array([0.0, 0.50, 0.0, -2.00, 0.0, 3.80, 0.0], dtype=np.float64),
)


def _contact_active_3d() -> tuple[Any, Any, Any]:
    """Lazily import contact-active 3D sensing primitives."""
    from rlinf.models.embodiment.contact_active_3d import (
        ContactHistoryBuffer,
        estimate_surface_relative_shift,
        foveate_multiview_depth,
    )

    return (
        foveate_multiview_depth,
        estimate_surface_relative_shift,
        ContactHistoryBuffer,
    )


def _ensure_vla_sim_datagen_importable() -> None:
    """Ensure `vla_sim_datagen` and default asset env vars are available."""
    if str(_DP_ROOT) not in sys.path:
        sys.path.insert(0, str(_DP_ROOT))
    for key, fallback in _DEFAULT_VLA_SIM_ENV.items():
        if not os.environ.get(key) and Path(fallback).exists():
            os.environ[key] = fallback


def _canonical_drawer_ee_rot(
    pull_dir_world: np.ndarray, yaw_offset_rad: float = 0.0
) -> np.ndarray:
    """Build canonical horizontal D18 EE rotation relative to a drawer face.

    Frame convention (identical on MuJoCo FR3 and LIBERO Panda-Robotiq):
        +X_ee = +Z_world (vertical up; gripper fingers open along +/-X_ee)
        +Z_ee = R_z(yaw_offset) @ (-pull_dir_horiz) (into cabinet front panel)
        +Y_ee = Z_ee x X_ee (horizontal along handle bar, right when facing drawer)
    """
    pull_h = np.asarray(pull_dir_world, dtype=np.float64).copy()
    pull_h[2] = 0.0
    norm = float(np.linalg.norm(pull_h))
    if norm < 1e-8:
        raise ValueError(f"Degenerate horizontal pull_dir: {pull_dir_world!r}")
    pull_h /= norm

    c, s = math.cos(yaw_offset_rad), math.sin(yaw_offset_rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    z_ee = rz @ (-pull_h)
    z_ee[2] = 0.0
    z_ee /= float(np.linalg.norm(z_ee))

    x_ee = _WORLD_UP.copy()
    y_ee = np.cross(z_ee, x_ee)
    y_ee /= float(np.linalg.norm(y_ee))
    return np.column_stack((x_ee, y_ee, z_ee))


def _intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _is_drawer_blocked(obs: dict[str, np.ndarray]) -> bool:
    """Detect drawer contact-blocked state from last valid history entry."""
    hist_valid = np.asarray(obs["hist_valid"], dtype=bool)
    valid_idx = np.flatnonzero(hist_valid)
    if valid_idx.size == 0:
        return False
    last = obs["hist_feat"][int(valid_idx[-1])]
    e_norm_m = float(np.linalg.norm(last[6:9]))
    rho = float(last[12])
    return (e_norm_m > 0.004) and (rho < 0.40)


def drawer_candidate_branch_actions() -> np.ndarray:
    """Return K=7 unprivileged EE-local continuous 4D candidate branch actions.

    Action layout `[dx_vert, dy_lat, dz_fwd, grip_a3]` in `[-1, 1]^4`:
        0: approach_open  (+20 mm into handle, open)
        1: close_grasp    (+4 mm gentle seat, close firmly)
        2: pull_straight  (-20 mm straight pull along -Z_ee, closed)
        3: pull_left35    (-sin(35) Y_ee, -cos(35) Z_ee, closed)
        4: pull_right35   (+sin(35) Y_ee, -cos(35) Z_ee, closed)
        5: push_realign   (+10 mm push/re-seat along +Z_ee, closed)
        6: open_retract   (-15 mm retract along -Z_ee, open)
    """
    s35 = math.sin(math.radians(35.0))
    c35 = math.cos(math.radians(35.0))
    return np.array(
        [
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 0.2, 1.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, -s35, -c35, 1.0],
            [0.0, s35, -c35, 1.0],
            [0.0, 0.0, 0.5, 1.0],
            [0.0, 0.0, -0.75, -1.0],
        ],
        dtype=np.float32,
    )


def _drawer_expert_feedback_action(
    *,
    p_ee_w: np.ndarray,
    r_ee_d18_w: np.ndarray,
    handle_pos_w: np.ndarray,
    pull_dir_w: np.ndarray,
    pad_forward_offset_m: float,
    grip_width_m: float,
    max_open_width_m: float,
    last_grip_cmd: float,
    bilateral_contact: bool,
    max_step_m: float,
) -> np.ndarray:
    """Privileged state-feedback expert action in canonical 4D EE-local space."""
    z_ee = r_ee_d18_w[:, 2]
    grasp_pos_w = handle_pos_w + pad_forward_offset_m * z_ee
    err_ee = r_ee_d18_w.T @ (grasp_pos_w - p_ee_w)
    ex, ey, ez = float(err_ee[0]), float(err_ee[1]), float(err_ee[2])

    near_handle = abs(ex) < 0.018 and abs(ey) < 0.040 and abs(ez) < 0.022
    gripper_holding = last_grip_cmd >= 0.70 and grip_width_m < max_open_width_m * 0.65
    engaged = bilateral_contact or (near_handle and gripper_holding)

    if engaged:
        u_ee = r_ee_d18_w.T @ (pull_dir_w * max_step_m)
        grip_a3 = 1.0
    elif abs(ex) < 0.011 and abs(ey) < 0.024 and abs(ez) < 0.012:
        # Aligned over handle bar: gently hold and close jaws.
        u_ee = np.clip(err_ee * 0.5, -0.005, 0.005)
        grip_a3 = 1.0
    else:
        # Align vertical (X_ee) and lateral (Y_ee) before sliding over bar (+Z_ee).
        grip_a3 = -1.0
        misaligned_xy = abs(ex) > 0.012 or abs(ey) > 0.024
        if misaligned_xy and ez < 0.030:
            dz = -0.015 if ez < 0.015 else 0.0
            u_ee = np.array([ex, ey, dz], dtype=np.float64)
        elif misaligned_xy:
            u_ee = np.array(
                [ex, ey, min(ez - 0.030, max_step_m * 0.5)], dtype=np.float64
            )
        else:
            u_ee = np.array([ex, ey, ez], dtype=np.float64)

    a_xyz = np.clip(u_ee / max_step_m, -1.0, 1.0)
    return np.array([a_xyz[0], a_xyz[1], a_xyz[2], grip_a3], dtype=np.float32)


class MuJoCoDrawerContactEnv:
    """Source MuJoCo contact-active drawer adapter (`vla_sim_datagen` FR3)."""

    def __init__(
        self,
        *,
        img_wh: tuple[int, int] = (256, 144),
        max_steps: int = 28,
        substeps: int = 6,
        max_step_m: float = 0.020,
        history_len: int = 6,
        local_radius_m: float = 0.12,
        n_local: int = 128,
        global_grid_hw: tuple[int, int] = (8, 16),
        success_slide_m: float = 0.10,
        yaw_mismatch_deg_range: tuple[float, float] = (-40.0, 40.0),
        staging_dist_range_m: tuple[float, float] = (0.055, 0.090),
        staging_offset_m: float = 0.025,
        randomize_physics: bool = True,
    ) -> None:
        _ensure_vla_sim_datagen_importable()
        from vla_sim_datagen.backends import get_backend
        from vla_sim_datagen.config import get_preset
        from vla_sim_datagen.embodiments import get_embodiment
        from vla_sim_datagen.scene.catalog import TextureLibrary
        from vla_sim_datagen.tasks import get_task

        self.img_wh = (int(img_wh[0]), int(img_wh[1]))
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.max_step_m = float(max_step_m)
        self.history_len = int(history_len)
        self.local_radius_m = float(local_radius_m)
        self.n_local = int(n_local)
        self.global_grid_hw = (int(global_grid_hw[0]), int(global_grid_hw[1]))
        self.success_slide_m = float(success_slide_m)
        self.yaw_mismatch_deg_range = (
            float(yaw_mismatch_deg_range[0]),
            float(yaw_mismatch_deg_range[1]),
        )
        self.staging_dist_range_m = (
            float(staging_dist_range_m[0]),
            float(staging_dist_range_m[1]),
        )
        self.staging_offset_m = float(staging_offset_m)
        self.randomize_physics = bool(randomize_physics)

        self._dp_cfg = get_preset("drawer_open_close", embodiment="fr3_robotiq2f85")
        self._emb = get_embodiment(self._dp_cfg.embodiment)
        self._backend = get_backend(self._dp_cfg.runtime.backend_name)
        self._task = get_task(self._dp_cfg)
        self._tex_lib = getattr(self._task, "_tex_lib", None) or TextureLibrary(
            self._dp_cfg.task.textures_dir_path,
            self._dp_cfg.randomization.texture_size,
        )
        self._use_egl = os.environ.get("MUJOCO_GL") != "osmesa"

        _, _, history_cls = _contact_active_3d()
        self._history = history_cls(max_len=self.history_len)

        self._world: Any | None = None
        self._cab: Any | None = None
        self._slide_dof_adr: int = -1
        self._base_slide_damping: float = 0.0
        self._base_slide_fricloss: float = 0.0
        self._arm_act_ids: np.ndarray = np.zeros(0, dtype=np.int64)
        self._base_arm_gainprm: np.ndarray = np.zeros(0, dtype=np.float64)
        self._base_arm_biasprm: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._pad_bodies: tuple[str, str] = self._emb.gripper_pad_body_names()
        self._world_to_base: np.ndarray = np.linalg.inv(self._emb.base_pose_matrix())

        self._seed: int = 0
        self._step_count: int = 0
        self._yaw_mismatch_deg: float = 0.0
        self._staging_offset_ee: np.ndarray = np.zeros(2, dtype=np.float64)
        self._slide_fric_scale: float = 1.0
        self._compliance_gain: float = 1.0
        self._arm_kp_scale: float = 1.0
        self._q_init_m: float = 0.0
        self._prev_slide_m: float = 0.0
        self._last_grip_cmd: float = 0.0
        self._hold_rot_w: np.ndarray = np.eye(3, dtype=np.float64)
        self._last_arm_q: np.ndarray = np.zeros(7, dtype=np.float64)
        self._prev_p_ee_base: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_pts_base: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._prev_pts_valid: np.ndarray = np.zeros(0, dtype=bool)
        self._last_obs: dict[str, np.ndarray] = {}

    def close(self) -> None:
        if self._world is not None:
            self._world.close()
            self._world = None

    def __enter__(self) -> MuJoCoDrawerContactEnv:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ee_base_pose(self) -> tuple[np.ndarray, np.ndarray, float]:
        assert self._world is not None
        ee = self._emb.get_ee_pose(self._world)
        r_wb = self._world_to_base[:3, :3]
        t_wb = self._world_to_base[:3, 3]
        p_base = r_wb @ ee.pos + t_wb
        r_base = r_wb @ ee.rot
        grip_w = float(self._emb.get_gripper_width(self._world))
        return p_base, r_base, grip_w

    def _get_handle_pose_and_pull_dir(self) -> tuple[np.ndarray, np.ndarray]:
        assert self._world is not None and self._cab is not None
        h_pos, h_rot = self._world.get_body_pose(self._cab.handle_name)
        pull_dir = h_rot[:, 0].astype(np.float64).copy()
        pull_dir /= max(float(np.linalg.norm(pull_dir)), 1e-9)
        return h_pos.astype(np.float64).copy(), pull_dir

    def _has_bilateral_handle_contact(self) -> bool:
        assert self._world is not None and self._cab is not None
        hname = self._cab.handle_name
        left_hit = False
        right_hit = False
        p_left, p_right = self._pad_bodies
        for c in self._world.get_contacts():
            if c.distance_m > 0.0025:
                continue
            pair = (c.body_a, c.body_b)
            if hname not in pair:
                continue
            if p_left in pair:
                left_hit = True
            if p_right in pair:
                right_hit = True
            if left_hit and right_hit:
                return True
        return False

    def _apply_physics_dr(
        self,
        *,
        slide_fric_scale: float,
        compliance_gain: float,
        arm_kp_scale: float,
    ) -> None:
        assert self._world is not None
        model = self._world.native_handle.model
        self._slide_fric_scale = float(slide_fric_scale)
        self._compliance_gain = float(compliance_gain)
        self._arm_kp_scale = float(arm_kp_scale)
        model.dof_damping[self._slide_dof_adr] = (
            self._base_slide_damping * self._slide_fric_scale
        )
        model.dof_frictionloss[self._slide_dof_adr] = (
            self._base_slide_fricloss * self._slide_fric_scale
        )
        for i, aid in enumerate(self._arm_act_ids):
            model.actuator_gainprm[aid, 0] = (
                self._base_arm_gainprm[i] * self._arm_kp_scale
            )
            model.actuator_biasprm[aid, 1] = (
                self._base_arm_biasprm[i, 1] * self._arm_kp_scale
            )
            model.actuator_biasprm[aid, 2] = self._base_arm_biasprm[i, 2] * math.sqrt(
                self._arm_kp_scale
            )

    def _solve_horizontal_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        *,
        q_init: np.ndarray | None = None,
        check_collision: bool = False,
    ) -> np.ndarray | None:
        assert self._world is not None
        seeds = (
            (q_init, *_FR3_HORIZONTAL_IK_SEEDS)
            if q_init is not None
            else _FR3_HORIZONTAL_IK_SEEDS
        )
        for qs in seeds:
            q_sol, _ = self._emb.solve_ik(
                self._world,
                target_pos,
                target_rot,
                q_init=qs,
                check_collision=check_collision,
                pos_tol_m=0.002,
                rot_tol_rad=0.04,
            )
            if q_sol is not None:
                return np.asarray(q_sol, dtype=np.float64)
        return None

    def _render_foveation(
        self,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
        assert self._world is not None
        foveate_multiview_depth, _, _ = _contact_active_3d()
        w, h = self.img_wh
        depths_mm, _ = self._world.render_geometry_multi(
            _MUJOCO_CAMERAS, w, h, class_entities={}
        )
        depths_m: list[np.ndarray] = []
        cam2base_list: list[np.ndarray] = []
        intr_list: list[np.ndarray] = []

        for cname, d_mm in zip(_MUJOCO_CAMERAS, depths_mm, strict=True):
            d_f = d_mm.astype(np.float32) * 1e-3
            d_f[d_mm == 0] = np.nan
            depths_m.append(d_f)

            cam_pos_w, cam_rot_mj = self._world.get_camera_world_pose(cname)
            cam2world_cv = np.eye(4, dtype=np.float64)
            cam2world_cv[:3, :3] = cam_rot_mj @ _GL_TO_CV
            cam2world_cv[:3, 3] = cam_pos_w
            cam2base_list.append(self._world_to_base @ cam2world_cv)

            fx, fy, cx, cy = self._world.get_camera_intrinsics(cname, w, h)
            intr_list.append(_intrinsics_matrix(fx, fy, cx, cy))

        p_ee_base, r_ee_base, grip_w = self._ee_base_pose()
        fov = foveate_multiview_depth(
            depths_m,
            cam2base_list,
            intr_list,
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
        r_ee_base: np.ndarray,
        grip_w: float,
    ) -> dict[str, np.ndarray]:
        """Build strictly unprivileged policy observation dictionary."""
        hist_feat, hist_valid = self._history.to_ee_features(r_ee_base)
        grip_norm = float(np.clip(grip_w / self._emb.max_open_width_m, 0.0, 1.0))
        step_frac = float(self._step_count) / float(max(1, self.max_steps))
        proprio = np.array(
            [grip_norm, self._last_grip_cmd, step_frac, 0.0],
            dtype=np.float32,
        )
        return {
            "pts_ee": np.asarray(fov["pts_ee"], dtype=np.float32),
            "pts_valid": np.asarray(fov["pts_valid"], dtype=bool),
            "hist_feat": hist_feat,
            "hist_valid": hist_valid,
            "proprio": proprio,
        }

    def _step_control_substep(self, q_arm: np.ndarray, closedness: float) -> None:
        assert self._world is not None
        cmd = self._emb.make_command(q_arm, float(np.clip(closedness, 0.0, 1.0)))
        self._emb.apply_control(self._world, cmd)
        self._world.step(self._emb.substeps_per_control)

    def reset(
        self,
        seed: int | None = None,
        *,
        yaw_mismatch_deg: float | None = None,
        randomize_physics: bool | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Build randomized cabinet scene and stage FR3 horizontally before handle."""
        import mujoco as mj
        from vla_sim_datagen.geometry import euler_to_mat, mat_to_quat
        from vla_sim_datagen.randomizers import build_default_randomization_pipeline
        from vla_sim_datagen.scene.builder import SceneBuilder

        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        self._seed = int(seed)
        use_dr = (
            self.randomize_physics
            if randomize_physics is None
            else bool(randomize_physics)
        )

        last_err: str = "IK failed"
        for attempt in range(8):
            self.close()
            rng = np.random.default_rng(self._seed + attempt * 9973)
            rp = build_default_randomization_pipeline(self._dp_cfg, self._tex_lib)
            sp = rp.sample_phase(["surface"], rng, {})["surface"]
            sr = rp.get("surface")
            layout = self._task.sample_layout(rng, self._emb, sr)
            assert layout.cabinet is not None
            cab = layout.cabinet

            # Place cabinet tangentially (handle at x~0.46..0.56, y~-0.16..-0.08,
            # pulling roughly along +Y) for 100% horizontal FR3 reachability and
            # unobstructed external+wrist views matching LIBERO geometry.
            cab_yaw_jitter_deg = float(rng.uniform(-16.0, 16.0))
            cab_x = float(rng.uniform(0.46, 0.56))
            cab_y = float(rng.uniform(-0.27, -0.21))
            height_m = float(rng.uniform(0.20, 0.25))
            cab_z = float(sr.support_surface_z(cab_x, cab_y))
            table_rot = np.asarray(sr.params["table_rotation"], dtype=np.float64)
            cab_rot = table_rot @ euler_to_mat(
                "z", [0.5 * math.pi + math.radians(cab_yaw_jitter_deg)]
            )
            cab = replace(
                cab,
                pos=np.array([cab_x, cab_y, cab_z], dtype=np.float64),
                quat_wxyz=mat_to_quat(cab_rot),
                height_m=height_m,
                initial_slide_q=0.0,
            )
            layout.extra_metadata["drawer_mode"] = "open"

            ws = self._dp_cfg.workspace
            cx = 0.5 * (ws.workspace_xy_min[0] + ws.workspace_xy_max[0])
            cy = 0.5 * (ws.workspace_xy_min[1] + ws.workspace_xy_max[1])
            tz = float(sr.support_surface_z(cx, cy))
            ctx = {
                "table_z_offset_m": sp["table_z_offset_m"],
                "table_z_center": tz,
                "wall_aabbs": sp.get("wall_aabbs", []),
                "robot_base_pose": self._emb.base_pose_matrix(),
                "critical_corners_world": layout.critical_corners_world,
                "workspace_center_world": [cx, cy, tz + 0.03],
                "sightline_points": self._emb.default_sightline_points(),
                "supports_midair_recovery": False,
                "target_entity": layout.target_name,
                "midair_dest_xy": None,
                "midair_dest_top_z": None,
            }
            rp.sample_phase(["visual", "camera", "dynamics", "initial_state"], rng, ctx)
            bp, scene = SceneBuilder(self._dp_cfg).build_blueprint(
                self._emb, [], None, rp, rng, cabinet=cab
            )
            world = self._backend.build_world(bp, self._emb, egl=self._use_egl)
            self._world = world
            self._cab = cab

            ctx.update({"built_scene": scene, "anchor_objects": []})
            rp.apply_initial_state(world, self._emb, ctx, rng)
            world.set_joint_qpos(cab.slide_joint_name, 0.0, forward=True)

            model = world.native_handle.model
            jid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, cab.slide_joint_name))
            self._slide_dof_adr = int(model.jnt_dofadr[jid])
            self._base_slide_damping = float(model.dof_damping[self._slide_dof_adr])
            self._base_slide_fricloss = float(
                model.dof_frictionloss[self._slide_dof_adr]
            )

            arm_aids = [
                int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, jn))
                for jn in self._emb.arm_joint_names()
            ]
            self._arm_act_ids = np.asarray(arm_aids, dtype=np.int64)
            self._base_arm_gainprm = np.array(
                [float(model.actuator_gainprm[a, 0]) for a in arm_aids],
                dtype=np.float64,
            )
            self._base_arm_biasprm = np.array(
                [model.actuator_biasprm[a, :3].copy() for a in arm_aids],
                dtype=np.float64,
            )

            h_pos, pull_dir = self._get_handle_pose_and_pull_dir()
            if yaw_mismatch_deg is None:
                lo_y, hi_y = self.yaw_mismatch_deg_range
                psi_deg = float(rng.uniform(lo_y, hi_y)) if hi_y > lo_y else lo_y
            else:
                psi_deg = float(yaw_mismatch_deg)
            self._yaw_mismatch_deg = psi_deg

            hold_rot = _canonical_drawer_ee_rot(pull_dir, math.radians(psi_deg))
            x_ee, y_ee, z_ee = hold_rot[:, 0], hold_rot[:, 1], hold_rot[:, 2]

            d_lo, d_hi = self.staging_dist_range_m
            stage_dist = float(rng.uniform(d_lo, d_hi)) if d_hi > d_lo else d_lo
            off_lim = self.staging_offset_m
            off_x = float(rng.uniform(-off_lim, off_lim)) if off_lim > 0.0 else 0.0
            off_y = float(rng.uniform(-off_lim, off_lim)) if off_lim > 0.0 else 0.0
            self._staging_offset_ee = np.array([off_x, off_y], dtype=np.float64)

            stage_pos = h_pos + stage_dist * (-z_ee) + off_x * x_ee + off_y * y_ee
            grasp_pos = h_pos + 0.004 * z_ee
            pull_pos = h_pos + 0.13 * pull_dir

            q_stage = self._solve_horizontal_ik(
                stage_pos, hold_rot, check_collision=True
            )
            if q_stage is None:
                q_stage = self._solve_horizontal_ik(
                    stage_pos, hold_rot, check_collision=False
                )
            if q_stage is None:
                last_err = "stage IK failed"
                continue
            q_grasp = self._solve_horizontal_ik(
                grasp_pos, hold_rot, q_init=q_stage, check_collision=False
            )
            if q_grasp is None:
                last_err = "grasp IK failed"
                continue
            q_pull = self._solve_horizontal_ik(
                pull_pos, hold_rot, q_init=q_grasp, check_collision=False
            )
            if q_pull is None:
                last_err = "pull IK failed"
                continue

            # Place arm directly at clean staged configuration with open jaws.
            self._emb.set_arm_qpos(world, q_stage)
            self._emb.set_gripper_width(world, self._emb.max_open_width_m)
            world.set_joint_qpos(cab.slide_joint_name, 0.0, forward=True)
            world.forward()
            for _ in range(3):
                self._step_control_substep(q_stage, 0.0)
            world.set_joint_qpos(cab.slide_joint_name, 0.0, forward=True)

            if use_dr:
                self._apply_physics_dr(
                    slide_fric_scale=float(rng.uniform(1.0, 5.0)),
                    compliance_gain=float(rng.uniform(0.60, 1.0)),
                    arm_kp_scale=float(rng.uniform(0.55, 1.0)),
                )
            else:
                self._apply_physics_dr(
                    slide_fric_scale=1.0,
                    compliance_gain=1.0,
                    arm_kp_scale=1.0,
                )

            self._hold_rot_w = hold_rot.copy()
            self._last_arm_q = self._emb.get_arm_qpos(world).copy()
            self._q_init_m = float(world.get_joint_qpos(cab.slide_joint_name))
            self._prev_slide_m = 0.0
            self._last_grip_cmd = 0.0
            self._step_count = 0
            self._history.reset()

            fov, pts_base, p_ee_base, r_ee_base, grip_w = self._render_foveation()
            self._prev_p_ee_base = p_ee_base.copy()
            self._prev_pts_base = pts_base.copy()
            self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

            obs = self._build_obs(fov, r_ee_base, grip_w)
            self._last_obs = {k: v.copy() for k, v in obs.items()}

            h_now, pull_now = self._get_handle_pose_and_pull_dir()
            info: dict[str, Any] = {
                "seed": self._seed,
                "step": 0,
                "slide_delta_m": 0.0,
                "success": False,
                "yaw_mismatch_deg": round(self._yaw_mismatch_deg, 2),
                "staging_offset_ee_mm": [
                    round(float(v * 1000.0), 2) for v in self._staging_offset_ee
                ],
                "ee_to_handle_mm": round(
                    float(np.linalg.norm(self._emb.get_ee_pose(world).pos - h_now))
                    * 1000.0,
                    2,
                ),
                "z_ee_dot_neg_pull": round(
                    float(np.dot(self._hold_rot_w[:, 2], -pull_now)), 4
                ),
                "physics_dr": {
                    "enabled": use_dr,
                    "slide_fric_scale": round(self._slide_fric_scale, 3),
                    "compliance_gain": round(self._compliance_gain, 3),
                    "arm_kp_scale": round(self._arm_kp_scale, 3),
                },
            }
            return obs, info

        raise RuntimeError(
            f"MuJoCoDrawerContactEnv.reset(seed={self._seed}) failed after 8 attempts: "
            f"{last_err}"
        )

    def step(
        self, action_4d: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one 4D EE-local continuous macro-step and update contact history."""
        assert self._world is not None and self._cab is not None
        from vla_sim_datagen.geometry import rotation_error_vec

        _, estimate_surface_relative_shift, _ = _contact_active_3d()
        a = np.clip(np.asarray(action_4d, dtype=np.float64).reshape(4), -1.0, 1.0)
        u_cmd_ee = a[:3] * self.max_step_m
        closedness = float(0.5 * (a[3] + 1.0))

        ee_start = self._emb.get_ee_pose(self._world)
        p_start_w = ee_start.pos.astype(np.float64).copy()
        p_start_base, _, _ = self._ee_base_pose()
        r_hold_base = self._world_to_base[:3, :3] @ self._hold_rot_w
        u_cmd_base = r_hold_base @ u_cmd_ee

        # Apply episode controller compliance DR to physical target displacement.
        u_exec_w = self._hold_rot_w @ (u_cmd_ee * self._compliance_gain)
        p_tgt_w = p_start_w + u_exec_w

        low, high = self._emb.joint_limits(self._world)
        last_q = self._last_arm_q.copy()
        n_interp = max(1, self.substeps - 2)
        n_settle = max(0, self.substeps - n_interp)

        for k in range(1, n_interp + 1):
            frac = k / float(n_interp)
            p_k = (1.0 - frac) * p_start_w + frac * p_tgt_w
            q_sol, _ = self._emb.solve_ik(
                self._world,
                p_k,
                self._hold_rot_w,
                q_init=last_q,
                check_collision=False,
                pos_tol_m=0.002,
                rot_tol_rad=0.04,
            )
            if q_sol is not None and float(np.max(np.abs(q_sol - last_q))) < 0.45:
                last_q = np.clip(np.asarray(q_sol, dtype=np.float64), low, high)
            else:
                ee_c = self._emb.get_ee_pose(self._world)
                q_now = self._emb.get_arm_qpos(self._world)
                jac = np.asarray(
                    self._emb.compute_ee_jacobian(self._world), dtype=np.float64
                )
                err = np.concatenate(
                    [p_k - ee_c.pos, rotation_error_vec(ee_c.rot, self._hold_rot_w)]
                )
                dq = jac.T @ np.linalg.solve(jac @ jac.T + (0.03**2) * np.eye(6), err)
                last_q = np.clip(q_now + np.clip(dq, -0.15, 0.15), low, high)
            self._step_control_substep(last_q, closedness)

        for _ in range(n_settle):
            self._step_control_substep(last_q, closedness)

        self._last_arm_q = last_q.copy()
        self._last_grip_cmd = closedness
        self._step_count += 1

        fov, pts_base, p_ee_base, r_ee_base, grip_w = self._render_foveation()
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
        grip_norm = float(np.clip(grip_w / self._emb.max_open_width_m, 0.0, 1.0))

        self._history.append(
            u_cmd_base=u_cmd_base,
            dx_real_base=dx_real_base,
            dp_surf_rel_base=dp_surf_base,
            surf_valid=surf_valid,
            grip_cmd=closedness,
            grip_width_norm=grip_norm,
        )
        self._prev_p_ee_base = p_ee_base.copy()
        self._prev_pts_base = pts_base.copy()
        self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

        q_cur = float(self._world.get_joint_qpos(self._cab.slide_joint_name))
        slide_delta_m = float(q_cur - self._q_init_m)
        delta_q = float(np.clip(slide_delta_m - self._prev_slide_m, -0.04, 0.04))
        self._prev_slide_m = slide_delta_m

        bilateral = self._has_bilateral_handle_contact()
        h_pos, _ = self._get_handle_pose_and_pull_dir()
        ee_now = self._emb.get_ee_pose(self._world)
        ee_h_dist = float(np.linalg.norm(ee_now.pos - h_pos))
        shaping = 0.05 if bilateral else 0.05 * max(0.0, 1.0 - ee_h_dist / 0.06)

        success = slide_delta_m >= self.success_slide_m
        reward = float(delta_q * 30.0 + shaping - 0.02 + (10.0 if success else 0.0))
        terminated = bool(success)
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        dx_real_ee = r_hold_base.T @ dx_real_base
        e_ee = u_cmd_ee - dx_real_ee
        obs = self._build_obs(fov, r_ee_base, grip_w)
        self._last_obs = {k: v.copy() for k, v in obs.items()}

        info: dict[str, Any] = {
            "seed": self._seed,
            "step": self._step_count,
            "slide_delta_m": slide_delta_m,
            "slide_delta_mm": round(slide_delta_m * 1000.0, 2),
            "made_progress": bool(delta_q > 1e-3),
            "success": success,
            "bilateral_handle_contact": bilateral,
            "ee_to_handle_mm": round(ee_h_dist * 1000.0, 2),
            "grip_width_mm": round(grip_w * 1000.0, 2),
            "u_cmd_ee_mm": [round(float(v * 1000.0), 2) for v in u_cmd_ee],
            "dx_real_ee_mm": [round(float(v * 1000.0), 2) for v in dx_real_ee],
            "e_ee_mm": [round(float(v * 1000.0), 2) for v in e_ee],
            "surf_shift_ee_mm": [round(float(v * 1000.0), 2) for v in dp_surf_ee],
            "surf_shift_valid": bool(surf_valid),
        }
        return obs, reward, terminated, truncated, info

    def clone_state(self) -> dict[str, Any]:
        """Deep-clone full MuJoCo physics, DR params, and contact-history state."""
        assert self._world is not None
        return {
            "world_snap": self._world.snapshot_state(),
            "history": self._history.clone(),
            "seed": self._seed,
            "step_count": self._step_count,
            "yaw_mismatch_deg": self._yaw_mismatch_deg,
            "staging_offset_ee": self._staging_offset_ee.copy(),
            "slide_fric_scale": self._slide_fric_scale,
            "compliance_gain": self._compliance_gain,
            "arm_kp_scale": self._arm_kp_scale,
            "q_init_m": self._q_init_m,
            "prev_slide_m": self._prev_slide_m,
            "last_grip_cmd": self._last_grip_cmd,
            "hold_rot_w": self._hold_rot_w.copy(),
            "last_arm_q": self._last_arm_q.copy(),
            "prev_p_ee_base": self._prev_p_ee_base.copy(),
            "prev_pts_base": self._prev_pts_base.copy(),
            "prev_pts_valid": self._prev_pts_valid.copy(),
            "last_obs": {k: v.copy() for k, v in self._last_obs.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> dict[str, np.ndarray]:
        """Restore exact cloned state for bit-repeatable counterfactual branching."""
        assert self._world is not None
        self._apply_physics_dr(
            slide_fric_scale=float(snap["slide_fric_scale"]),
            compliance_gain=float(snap["compliance_gain"]),
            arm_kp_scale=float(snap["arm_kp_scale"]),
        )
        self._world.restore_state(snap["world_snap"])
        self._history = snap["history"].clone()
        self._seed = int(snap["seed"])
        self._step_count = int(snap["step_count"])
        self._yaw_mismatch_deg = float(snap["yaw_mismatch_deg"])
        self._staging_offset_ee = snap["staging_offset_ee"].copy()
        self._q_init_m = float(snap["q_init_m"])
        self._prev_slide_m = float(snap["prev_slide_m"])
        self._last_grip_cmd = float(snap["last_grip_cmd"])
        self._hold_rot_w = snap["hold_rot_w"].copy()
        self._last_arm_q = snap["last_arm_q"].copy()
        self._prev_p_ee_base = snap["prev_p_ee_base"].copy()
        self._prev_pts_base = snap["prev_pts_base"].copy()
        self._prev_pts_valid = snap["prev_pts_valid"].copy()
        self._last_obs = {k: v.copy() for k, v in snap["last_obs"].items()}
        return {k: v.copy() for k, v in self._last_obs.items()}

    def expert_action(self) -> np.ndarray:
        """Compute privileged closed-loop expert action in EE-local `[-1, 1]^4`."""
        assert self._world is not None
        ee = self._emb.get_ee_pose(self._world)
        h_pos, pull_dir = self._get_handle_pose_and_pull_dir()
        grip_w = float(self._emb.get_gripper_width(self._world))
        return _drawer_expert_feedback_action(
            p_ee_w=ee.pos.astype(np.float64),
            r_ee_d18_w=self._hold_rot_w,
            handle_pos_w=h_pos,
            pull_dir_w=pull_dir,
            pad_forward_offset_m=0.004,
            grip_width_m=grip_w,
            max_open_width_m=self._emb.max_open_width_m,
            last_grip_cmd=self._last_grip_cmd,
            bilateral_contact=self._has_bilateral_handle_contact(),
            max_step_m=self.max_step_m,
        )

    @staticmethod
    def candidate_branch_actions() -> np.ndarray:
        """Return K=7 structured unprivileged 4D EE-local branch actions."""
        return drawer_candidate_branch_actions()

    def lookahead_action(self) -> np.ndarray:
        """Return closed-gripper pull follow-up action for 2-step lookahead."""
        return np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)

    def is_blocked(self, obs: dict[str, np.ndarray]) -> bool:
        """Detect drawer contact-blocked state (`|e| > 4 mm` and `rho < 0.40`)."""
        return _is_drawer_blocked(obs)


def _set_libero_all_camera_rendering(env: Any, enabled: bool) -> None:
    """Toggle RGB and depth camera observables on a LIBERO OffScreenRenderEnv."""
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    observables = getattr(rob, "_observables", None)
    if observables is None:
        return
    for name in _LIBERO_CAMERA_OBS_KEYS:
        if name in observables:
            observables[name]._enabled = enabled


def _set_libero_osc_kp(env: Any, kp_val: float) -> None:
    """Override LIBERO OSC_POSE proportional/critical-damping stiffness gains."""
    ctrl = env.env.robots[0].controller
    kp_arr = np.full(6, float(kp_val), dtype=np.float64)
    ctrl.kp = kp_arr
    ctrl.kd = 2.0 * np.sqrt(kp_arr)


class LiberoDrawerContactEnv:
    """Zero-shot target LIBERO-Goal Task 0 middle-drawer contact-active adapter."""

    def __init__(
        self,
        *,
        kp: float = 150.0,
        img_wh: tuple[int, int] = (256, 144),
        max_steps: int = 35,
        substeps: int = 8,
        max_step_m: float = 0.020,
        history_len: int = 6,
        local_radius_m: float = 0.12,
        n_local: int = 128,
        global_grid_hw: tuple[int, int] = (8, 16),
        yaw_perturb_deg: float = 0.0,
        staging_dist_m: float = 0.075,
        staging_offset_m: float = 0.0,
    ) -> None:
        le._ensure_libero_importable()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.kp = float(kp)
        self.img_wh = (int(img_wh[0]), int(img_wh[1]))
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.max_step_m = float(max_step_m)
        self.history_len = int(history_len)
        self.local_radius_m = float(local_radius_m)
        self.n_local = int(n_local)
        self.global_grid_hw = (int(global_grid_hw[0]), int(global_grid_hw[1]))
        self.yaw_perturb_deg = float(yaw_perturb_deg)
        self.staging_dist_m = float(staging_dist_m)
        self.staging_offset_m = float(staging_offset_m)

        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        task = suite.get_task(0)
        self._init_states: list[np.ndarray] = list(suite.get_task_init_states(0))
        bddl_abs = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        gripper_type = lrg.register_libero_robotiq_gripper()
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_abs,
            gripper_types=gripper_type,
            camera_heights=self.img_wh[1],
            camera_widths=self.img_wh[0],
            camera_depths=True,
            horizon=650,
            hard_reset=True,
        )
        try:
            le._assert_libero_runtime_contract(self.env)
        except Exception:
            self.env.close()
            raise

        _, _, history_cls = _contact_active_3d()
        self._history = history_cls(max_len=self.history_len)

        self._pad_gids: tuple[int, int] = (0, 0)
        self._left_fgids: set[int] = set()
        self._right_fgids: set[int] = set()
        self._handle_gids: set[int] = set()
        self._handle_bar_gid: int = -1
        self._mid_body_id: int = -1
        self._mid_qpos_adr: int = -1
        self._jnt_axis_local: np.ndarray = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        self._init_idx: int = 0
        self._seed: int = 0
        self._step_count: int = 0
        self._yaw_perturb_cur_deg: float = 0.0
        self._prev_pull_m: float = 0.0
        self._last_grip_cmd: float = 0.0
        self._hold_rot_d18_w: np.ndarray = np.eye(3, dtype=np.float64)
        self._hold_rot_panda_w: np.ndarray = np.eye(3, dtype=np.float64)
        self._prev_p_ee_base: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_pts_base: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._prev_pts_valid: np.ndarray = np.zeros(0, dtype=bool)
        self._raw_obs: dict[str, Any] = {}
        self._last_obs: dict[str, np.ndarray] = {}

    def close(self) -> None:
        _set_libero_all_camera_rendering(self.env, True)
        self.env.close()

    def __enter__(self) -> LiberoDrawerContactEnv:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _refresh_sim_ids(self) -> None:
        sim = self.env.env.sim
        m = sim.model
        self._pad_gids = lrg.resolve_libero_pad_geom_ids(self.env)
        self._left_fgids, self._right_fgids = le._resolve_gripper_finger_geom_ids(
            self.env
        )
        self._handle_bar_gid = int(m.geom_name2id("wooden_cabinet_1_g29"))
        self._handle_gids = {
            int(m.geom_name2id(name))
            for name in (
                "wooden_cabinet_1_g29",
                "wooden_cabinet_1_g30",
                "wooden_cabinet_1_g31",
            )
        }
        jid = int(m.joint_name2id("wooden_cabinet_1_middle_level"))
        self._mid_qpos_adr = int(m.jnt_qposadr[jid])
        self._mid_body_id = int(m.body_name2id("wooden_cabinet_1_cabinet_middle"))
        self._jnt_axis_local = m.jnt_axis[jid].astype(np.float64).copy()

    def _get_handle_pose_and_pull_dir(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.env.env.sim
        h_pos = sim.data.geom_xpos[self._handle_bar_gid].astype(np.float64).copy()
        brot = sim.data.body_xmat[self._mid_body_id].reshape(3, 3).astype(np.float64)
        axis_w = brot @ self._jnt_axis_local
        axis_w /= max(float(np.linalg.norm(axis_w)), 1e-9)
        return h_pos, -axis_w

    def _get_pull_dist_m(self) -> float:
        sim = self.env.env.sim
        return float(-sim.data.qpos[self._mid_qpos_adr])

    def _ee_world_and_base_pose(
        self, raw_obs: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        sim = self.env.env.sim
        base_bid = int(sim.model.body_name2id("robot0_base"))
        base_pos = sim.data.body_xpos[base_bid].astype(np.float64)
        base_rot = sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64)

        p_w = raw_obs["robot0_eef_pos"].astype(np.float64)
        r_panda_w = Rotation.from_quat(raw_obs["robot0_eef_quat"]).as_matrix()
        r_d18_w = panda_rot_to_d18_rot(r_panda_w)

        p_base = base_rot.T @ (p_w - base_pos)
        r_d18_base = base_rot.T @ r_d18_w
        grip_w = lrg.get_libero_gripper_width_m(
            self.env,
            raw_obs,
            robot_uid=lrg.LIBERO_ROBOTIQ_UID,
            pad_geom_ids=self._pad_gids,
        )
        return p_w, r_d18_w, p_base, r_d18_base, float(grip_w)

    def _render_foveation(
        self, raw_obs: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
        from robosuite.utils.camera_utils import get_real_depth_map

        foveate_multiview_depth, _, _ = _contact_active_3d()
        sim = self.env.env.sim
        w, h = self.img_wh
        cam_info = le._get_libero_camera_info(self.env, w, h, rotate_wrist_180=False)

        depths_m: list[np.ndarray] = []
        cam2base_list: list[np.ndarray] = []
        intr_list: list[np.ndarray] = []
        for depth_key, info_key in (
            ("agentview_depth", "base_0_rgb"),
            ("robot0_eye_in_hand_depth", "left_wrist_0_rgb"),
        ):
            raw_d = raw_obs[depth_key]
            if raw_d.ndim == 3 and raw_d.shape[-1] == 1:
                raw_d = raw_d[..., 0]
            # robosuite IMAGE_CONVENTION="opengl" returns bottom-up depth maps.
            real_d = get_real_depth_map(sim, raw_d)[::-1]
            depths_m.append(np.ascontiguousarray(real_d, dtype=np.float32))
            entry = cam_info[info_key]
            cam2base_list.append(np.asarray(entry["cam2base_cv"], dtype=np.float64))
            fx, fy, cx, cy = (float(v) for v in entry["intrinsics"])
            intr_list.append(_intrinsics_matrix(fx, fy, cx, cy))

        _, _, p_ee_base, r_ee_base, grip_w = self._ee_world_and_base_pose(raw_obs)
        fov = foveate_multiview_depth(
            depths_m,
            cam2base_list,
            intr_list,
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
        r_ee_base: np.ndarray,
        grip_w: float,
    ) -> dict[str, np.ndarray]:
        """Build strictly unprivileged policy observation dictionary."""
        hist_feat, hist_valid = self._history.to_ee_features(r_ee_base)
        grip_norm = float(np.clip(grip_w / lrg.ROBOTIQ_MAX_OPEN_WIDTH_M, 0.0, 1.0))
        step_frac = float(self._step_count) / float(max(1, self.max_steps))
        proprio = np.array(
            [grip_norm, self._last_grip_cmd, step_frac, 0.0],
            dtype=np.float32,
        )
        return {
            "pts_ee": np.asarray(fov["pts_ee"], dtype=np.float32),
            "pts_valid": np.asarray(fov["pts_valid"], dtype=bool),
            "hist_feat": hist_feat,
            "hist_valid": hist_valid,
            "proprio": proprio,
        }

    def _osc_step_toward(
        self,
        raw_obs: dict[str, Any],
        tgt_pos: np.ndarray,
        tgt_rot_panda: np.ndarray,
        grip_closedness: float,
        *,
        max_step_pos: float = 0.025,
        max_step_rot: float = 0.25,
    ) -> tuple[dict[str, Any], float, float]:
        cp = raw_obs["robot0_eef_pos"].astype(np.float64)
        cr = Rotation.from_quat(raw_obs["robot0_eef_quat"]).as_matrix()

        dp = tgt_pos - cp
        d_norm = float(np.linalg.norm(dp))
        step_pos = (
            cp + dp * (max_step_pos / d_norm) if d_norm > max_step_pos else tgt_pos
        )

        r_err = tgt_rot_panda @ cr.T
        rv = Rotation.from_matrix(r_err).as_rotvec()
        ang = float(np.linalg.norm(rv))
        step_rot = (
            Rotation.from_rotvec(rv * (max_step_rot / ang)).as_matrix() @ cr
            if ang > max_step_rot
            else tgt_rot_panda
        )

        act = le._osc_pose_feedback_action(
            cp,
            cr,
            step_pos,
            step_rot,
            grip_closedness,
            continuous_gripper=True,
        )
        next_obs, _, _, _ = self.env.step(act)
        return next_obs, d_norm, ang

    def reset(
        self,
        init_idx: int = 0,
        *,
        seed: int | None = None,
        kp: float | None = None,
        yaw_perturb_deg: float | None = None,
        staging_dist_m: float | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset LIBERO-Goal Task 0 and stage horizontally 6-9 cm before handle."""
        if kp is not None:
            self.kp = float(kp)
        self._init_idx = int(init_idx) % len(self._init_states)
        self._seed = int(42 + self._init_idx if seed is None else seed)
        rng = np.random.default_rng(self._seed + 31337)

        yaw_deg = (
            self.yaw_perturb_deg if yaw_perturb_deg is None else float(yaw_perturb_deg)
        )
        self._yaw_perturb_cur_deg = yaw_deg
        stage_dist = (
            self.staging_dist_m if staging_dist_m is None else float(staging_dist_m)
        )

        try:
            _set_libero_all_camera_rendering(self.env, False)
            self.env.seed(self._seed)
            self.env.reset()
            _set_libero_all_camera_rendering(self.env, False)
            lrg.apply_d18_aligned_cameras(self.env)
            raw_obs = lrg.apply_libero_init_state(
                self.env,
                self._init_states[self._init_idx],
                robot_uid=lrg.LIBERO_ROBOTIQ_UID,
            )
            self._refresh_sim_ids()
            _set_libero_osc_kp(self.env, 150.0)
            for _ in range(6):
                raw_obs, _, _, _ = self.env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            h0, pull_dir = self._get_handle_pose_and_pull_dir()
            self._hold_rot_d18_w = _canonical_drawer_ee_rot(
                pull_dir, math.radians(yaw_deg)
            )
            self._hold_rot_panda_w = d18_rot_to_panda_rot(self._hold_rot_d18_w)
            x_ee, y_ee, z_ee = (
                self._hold_rot_d18_w[:, 0],
                self._hold_rot_d18_w[:, 1],
                self._hold_rot_d18_w[:, 2],
            )

            off_lim = self.staging_offset_m
            off_x = float(rng.uniform(-off_lim, off_lim)) if off_lim > 0.0 else 0.0
            off_y = float(rng.uniform(-off_lim, off_lim)) if off_lim > 0.0 else 0.0

            # Clear cabinet front first, then move cleanly to horizontal staging pose.
            clear_pos = h0 + pull_dir * 0.14
            for _ in range(80):
                raw_obs, dp, dr = self._osc_step_toward(
                    raw_obs, clear_pos, self._hold_rot_panda_w, 0.0
                )
                if dp < 0.015 and dr < 0.08:
                    break

            stage_pos = h0 + stage_dist * (-z_ee) + off_x * x_ee + off_y * y_ee
            for _ in range(55):
                raw_obs, dp, dr = self._osc_step_toward(
                    raw_obs, stage_pos, self._hold_rot_panda_w, 0.0
                )
                if dp < 0.008 and dr < 0.06:
                    break

            # Switch to target evaluation stiffness kp and settle with cameras enabled.
            _set_libero_osc_kp(self.env, self.kp)
            self.env.env.robots[0].controller.reset_goal()
            _set_libero_all_camera_rendering(self.env, True)
            raw_obs, _, _ = self._osc_step_toward(
                raw_obs, stage_pos, self._hold_rot_panda_w, 0.0
            )
        finally:
            _set_libero_all_camera_rendering(self.env, True)

        self._raw_obs = raw_obs
        self._step_count = 0
        self._last_grip_cmd = 0.0
        self._prev_pull_m = self._get_pull_dist_m()
        self._history.reset()

        fov, pts_base, p_ee_base, r_ee_base, grip_w = self._render_foveation(raw_obs)
        self._prev_p_ee_base = p_ee_base.copy()
        self._prev_pts_base = pts_base.copy()
        self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

        obs = self._build_obs(fov, r_ee_base, grip_w)
        self._last_obs = {k: v.copy() for k, v in obs.items()}

        h_now, pull_now = self._get_handle_pose_and_pull_dir()
        p_w, r_d18_w, _, _, _ = self._ee_world_and_base_pose(raw_obs)
        info: dict[str, Any] = {
            "init_idx": self._init_idx,
            "seed": self._seed,
            "kp": self.kp,
            "step": 0,
            "pull_dist_m": self._prev_pull_m,
            "success": bool(self.env.check_success()),
            "yaw_perturb_deg": round(yaw_deg, 2),
            "ee_to_handle_mm": round(float(np.linalg.norm(p_w - h_now)) * 1000.0, 2),
            "z_ee_dot_neg_pull": round(float(np.dot(r_d18_w[:, 2], -pull_now)), 4),
        }
        return obs, info

    def step(
        self, action_4d: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one 4D EE-local continuous macro-step in LIBERO OSC_POSE."""
        _, estimate_surface_relative_shift, _ = _contact_active_3d()
        a = np.clip(np.asarray(action_4d, dtype=np.float64).reshape(4), -1.0, 1.0)
        u_cmd_ee = a[:3] * self.max_step_m
        closedness = float(0.5 * (a[3] + 1.0))

        p_start_w, _, p_start_base, _, _ = self._ee_world_and_base_pose(self._raw_obs)
        sim = self.env.env.sim
        base_bid = int(sim.model.body_name2id("robot0_base"))
        base_rot = sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64)
        r_hold_base = base_rot.T @ self._hold_rot_d18_w
        u_cmd_base = r_hold_base @ u_cmd_ee
        p_tgt_w = p_start_w + self._hold_rot_d18_w @ u_cmd_ee

        n_interp = max(1, self.substeps - 2)
        raw_obs = self._raw_obs
        try:
            for k in range(self.substeps):
                is_last = k == self.substeps - 1
                _set_libero_all_camera_rendering(self.env, is_last)
                frac = min(1.0, (k + 1) / float(n_interp))
                p_k = (1.0 - frac) * p_start_w + frac * p_tgt_w
                raw_obs, _, _ = self._osc_step_toward(
                    raw_obs,
                    p_k,
                    self._hold_rot_panda_w,
                    closedness,
                    max_step_pos=0.025,
                    max_step_rot=0.25,
                )
        finally:
            _set_libero_all_camera_rendering(self.env, True)

        self._raw_obs = raw_obs
        self._last_grip_cmd = closedness
        self._step_count += 1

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
        grip_norm = float(np.clip(grip_w / lrg.ROBOTIQ_MAX_OPEN_WIDTH_M, 0.0, 1.0))

        self._history.append(
            u_cmd_base=u_cmd_base,
            dx_real_base=dx_real_base,
            dp_surf_rel_base=dp_surf_base,
            surf_valid=surf_valid,
            grip_cmd=closedness,
            grip_width_norm=grip_norm,
        )
        self._prev_p_ee_base = p_ee_base.copy()
        self._prev_pts_base = pts_base.copy()
        self._prev_pts_valid = np.asarray(fov["pts_valid"], dtype=bool).copy()

        pull_m = self._get_pull_dist_m()
        delta_q = float(np.clip(pull_m - self._prev_pull_m, -0.04, 0.04))
        self._prev_pull_m = pull_m

        bilateral = le._check_libero_gripper_contact(
            self.env, self._left_fgids, self._right_fgids, self._handle_gids
        )
        h_pos, _ = self._get_handle_pose_and_pull_dir()
        p_now_w = raw_obs["robot0_eef_pos"].astype(np.float64)
        ee_h_dist = float(np.linalg.norm(p_now_w - h_pos))
        shaping = 0.05 if bilateral else 0.05 * max(0.0, 1.0 - ee_h_dist / 0.06)

        success = bool(self.env.check_success())
        reward = float(delta_q * 30.0 + shaping - 0.02 + (10.0 if success else 0.0))
        terminated = success
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        dx_real_ee = r_hold_base.T @ dx_real_base
        e_ee = u_cmd_ee - dx_real_ee
        obs = self._build_obs(fov, r_ee_base, grip_w)
        self._last_obs = {k: v.copy() for k, v in obs.items()}

        info: dict[str, Any] = {
            "init_idx": self._init_idx,
            "seed": self._seed,
            "kp": self.kp,
            "step": self._step_count,
            "pull_dist_m": pull_m,
            "pull_dist_mm": round(pull_m * 1000.0, 2),
            "made_progress": bool(delta_q > 1e-3),
            "success": success,
            "bilateral_handle_contact": bilateral,
            "ee_to_handle_mm": round(ee_h_dist * 1000.0, 2),
            "grip_width_mm": round(grip_w * 1000.0, 2),
            "u_cmd_ee_mm": [round(float(v * 1000.0), 2) for v in u_cmd_ee],
            "dx_real_ee_mm": [round(float(v * 1000.0), 2) for v in dx_real_ee],
            "e_ee_mm": [round(float(v * 1000.0), 2) for v in e_ee],
            "surf_shift_ee_mm": [round(float(v * 1000.0), 2) for v in dp_surf_ee],
            "surf_shift_valid": bool(surf_valid),
        }
        return obs, reward, terminated, truncated, info

    def clone_state(self) -> dict[str, Any]:
        """Deep-clone LIBERO sim, controller, gripper, and contact-history state."""
        sim = self.env.env.sim
        gripper = self.env.env.robots[0].gripper
        grip_act = np.asarray(gripper.current_action, dtype=np.float64).copy()
        return {
            "sim_state": copy.deepcopy(sim.get_state()),
            "timestep": int(getattr(self.env.env, "timestep", 0)),
            "done": bool(getattr(self.env.env, "done", False)),
            "gripper_action": grip_act,
            "kp": self.kp,
            "history": self._history.clone(),
            "init_idx": self._init_idx,
            "seed": self._seed,
            "step_count": self._step_count,
            "yaw_perturb_cur_deg": self._yaw_perturb_cur_deg,
            "prev_pull_m": self._prev_pull_m,
            "last_grip_cmd": self._last_grip_cmd,
            "hold_rot_d18_w": self._hold_rot_d18_w.copy(),
            "hold_rot_panda_w": self._hold_rot_panda_w.copy(),
            "prev_p_ee_base": self._prev_p_ee_base.copy(),
            "prev_pts_base": self._prev_pts_base.copy(),
            "prev_pts_valid": self._prev_pts_valid.copy(),
            "raw_obs": copy.deepcopy(self._raw_obs),
            "last_obs": {k: v.copy() for k, v in self._last_obs.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> dict[str, np.ndarray]:
        """Restore exact cloned LIBERO state for bit-repeatable branching."""
        sim = self.env.env.sim
        sim.set_state(copy.deepcopy(snap["sim_state"]))
        sim.forward()
        self.kp = float(snap["kp"])
        _set_libero_osc_kp(self.env, self.kp)
        ctrl = self.env.env.robots[0].controller
        ctrl.update(force=True)
        ctrl.reset_goal()
        self.env.env.robots[0].gripper.current_action = snap["gripper_action"].copy()
        self.env.env.timestep = int(snap["timestep"])
        self.env.env.done = bool(snap["done"])

        self._history = snap["history"].clone()
        self._init_idx = int(snap["init_idx"])
        self._seed = int(snap["seed"])
        self._step_count = int(snap["step_count"])
        self._yaw_perturb_cur_deg = float(snap["yaw_perturb_cur_deg"])
        self._prev_pull_m = float(snap["prev_pull_m"])
        self._last_grip_cmd = float(snap["last_grip_cmd"])
        self._hold_rot_d18_w = snap["hold_rot_d18_w"].copy()
        self._hold_rot_panda_w = snap["hold_rot_panda_w"].copy()
        self._prev_p_ee_base = snap["prev_p_ee_base"].copy()
        self._prev_pts_base = snap["prev_pts_base"].copy()
        self._prev_pts_valid = snap["prev_pts_valid"].copy()
        self._raw_obs = copy.deepcopy(snap["raw_obs"])
        self._last_obs = {k: v.copy() for k, v in snap["last_obs"].items()}
        return {k: v.copy() for k, v in self._last_obs.items()}

    def expert_action(self) -> np.ndarray:
        """Compute privileged closed-loop oracle action in canonical 4D EE space."""
        p_w, _, _, _, grip_w = self._ee_world_and_base_pose(self._raw_obs)
        h_pos, pull_dir = self._get_handle_pose_and_pull_dir()
        bilateral = le._check_libero_gripper_contact(
            self.env, self._left_fgids, self._right_fgids, self._handle_gids
        )
        # Robotiq 2F-85 pad center sits ~8 mm behind grip_site along -Z_ee.
        return _drawer_expert_feedback_action(
            p_ee_w=p_w,
            r_ee_d18_w=self._hold_rot_d18_w,
            handle_pos_w=h_pos,
            pull_dir_w=pull_dir,
            pad_forward_offset_m=0.008,
            grip_width_m=grip_w,
            max_open_width_m=lrg.ROBOTIQ_MAX_OPEN_WIDTH_M,
            last_grip_cmd=self._last_grip_cmd,
            bilateral_contact=bilateral,
            max_step_m=self.max_step_m,
        )

    @staticmethod
    def candidate_branch_actions() -> np.ndarray:
        """Return K=7 structured unprivileged 4D EE-local branch actions."""
        return drawer_candidate_branch_actions()

    def lookahead_action(self) -> np.ndarray:
        """Return closed-gripper pull follow-up action for 2-step lookahead."""
        return np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)

    def is_blocked(self, obs: dict[str, np.ndarray]) -> bool:
        """Detect drawer contact-blocked state (`|e| > 4 mm` and `rho < 0.40`)."""
        return _is_drawer_blocked(obs)
