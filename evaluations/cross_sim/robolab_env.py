# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboLab (Isaac Sim 5.0 / Isaac Lab 2.2 / DROID FR3 + Robotiq 2F-85) cross-sim adapter."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# EEF_OFFSET_ROT in RoboLab droid.py is wxyz=(0.5, -0.5, 0.5, -0.5) -> xyzw=(-0.5, 0.5, -0.5, 0.5).
# Maps Robotiq base_link directly to D18 EE convention (+X jaw opening, +Y palm normal, +Z down).
ROBOLAB_EEF_OFFSET_QUAT_XYZW: tuple[float, float, float, float] = (-0.5, 0.5, -0.5, 0.5)
ROBOLAB_EEF_OFFSET_ROT = Rotation.from_quat(ROBOLAB_EEF_OFFSET_QUAT_XYZW).as_matrix()
# Closed-jaw Robotiq 2F-85 pad center in franka_robotiq_2f_85_flattened.usd (+0.1445 m),
# matching MuJoCo D18 (+0.1442 m) and RoboDojo (+0.1445 m).
ROBOLAB_TCP_OFFSET_BASE_LINK = np.array([0.1445, 0.0, 0.0], dtype=np.float64)

# Analytical wrist_cam offset relative to base_link (droid.py _WRIST_CAM, OpenGL -> OpenCV).
ROBOLAB_WRIST_CAM_POS_BASE_LINK = np.array([0.011, -0.031, -0.074], dtype=np.float64)
ROBOLAB_WRIST_CAM_QUAT_GL_XYZW = (0.570, 0.576, -0.409, -0.420)
ROBOLAB_WRIST_CAM_ROT_CV = Rotation.from_quat(
    ROBOLAB_WRIST_CAM_QUAT_GL_XYZW
).as_matrix() @ np.diag([1.0, -1.0, -1.0])

ROBOLAB_MAX_OPEN_WIDTH_M: float = 0.0831
ROBOLAB_CONTROL_FREQ_HZ: float = 15.0
ROBOLAB_DEFAULT_IMAGE_HW: tuple[int, int] = (360, 640)
ROBOLAB_EXT_CAM_NAME: str = "over_shoulder_left_camera"
ROBOLAB_WRIST_CAM_NAME: str = "wrist_cam"
ROBOLAB_ROBOT_UID: str = "droid_fr3_robotiq_2f85"

_PICKUP_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROBOLAB_ROOT: Path = _PICKUP_ROOT / "third_party" / "robolab"
DEFAULT_ROBOLAB_OUTPUT_DIR: Path = _PICKUP_ROOT / "cache_robolab" / "robolab_out"

_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")
_STACK_TOKENS = frozenset({"stack", "stacking"})
_PUSH_TOKENS = frozenset({"push", "pushing", "slide"})
_DRAWER_TOKENS = frozenset({"drawer", "cabinet"})
_CLOSE_TOKENS = frozenset({"close", "shut", "push"})
_PLACE_TOKENS = frozenset(
    {"in", "into", "on", "onto", "to", "put", "place", "move", "transfer", "pour"}
)


def _quat_wxyz_to_rot(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _to_np64(tensor: Any) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def robolab_base_link_to_d18_tcp(
    pos_bl_base: np.ndarray, rot_bl_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Robotiq ``base_link`` pose in robot-base frame to D18 TCP ``(pos, rot)``."""
    p_bl = np.asarray(pos_bl_base, dtype=np.float64).reshape(3)
    r_bl = np.asarray(rot_bl_base, dtype=np.float64).reshape(3, 3)
    return p_bl + r_bl @ ROBOLAB_TCP_OFFSET_BASE_LINK, r_bl @ ROBOLAB_EEF_OFFSET_ROT


def d18_tcp_to_robolab_abs_ik_action(
    pos_tcp_base: np.ndarray, rot_d18_base: np.ndarray, grip_closed: float
) -> np.ndarray:
    """Convert D18 TCP pose + gripper closedness to ``DroidIKActionCfg`` 8D float32 action."""
    p_tcp = np.asarray(pos_tcp_base, dtype=np.float64).reshape(3)
    r_d18 = np.asarray(rot_d18_base, dtype=np.float64).reshape(3, 3)
    r_bl = r_d18 @ ROBOLAB_EEF_OFFSET_ROT.T
    p_bl = p_tcp - r_bl @ ROBOLAB_TCP_OFFSET_BASE_LINK
    q = Rotation.from_matrix(r_bl).as_quat()
    grip = float(np.clip(float(grip_closed), 0.0, 1.0))
    return np.array(
        [p_bl[0], p_bl[1], p_bl[2], q[3], q[0], q[1], q[2], grip], dtype=np.float32
    )


def compute_robolab_wrist_cam2base_cv(
    pos_bl_base: np.ndarray, rot_bl_base: np.ndarray
) -> np.ndarray:
    """Compute live analytical OpenCV ``cam2base_cv`` (4x4) for ``wrist_cam`` from ``base_link``."""
    p_bl = np.asarray(pos_bl_base, dtype=np.float64).reshape(3)
    r_bl = np.asarray(rot_bl_base, dtype=np.float64).reshape(3, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_bl @ ROBOLAB_WRIST_CAM_ROT_CV
    mat[:3, 3] = p_bl + r_bl @ ROBOLAB_WRIST_CAM_POS_BASE_LINK
    return mat


def compute_robolab_ext_cam2base_cv(
    cam_pos_w: np.ndarray,
    cam_quat_w_ros_wxyz: np.ndarray,
    robot_root_pos_w: np.ndarray,
    robot_root_quat_w_wxyz: np.ndarray | None = None,
) -> np.ndarray:
    """Compute OpenCV ``cam2base_cv`` (4x4) from Isaac Lab ``pos_w`` and ``quat_w_ros`` (wxyz)."""
    p_w = np.asarray(cam_pos_w, dtype=np.float64).reshape(3)
    rp_w = np.asarray(robot_root_pos_w, dtype=np.float64).reshape(3)
    rr_w = (
        _quat_wxyz_to_rot(robot_root_quat_w_wxyz)
        if robot_root_quat_w_wxyz is not None
        else np.eye(3, dtype=np.float64)
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rr_w.T @ _quat_wxyz_to_rot(cam_quat_w_ros_wxyz)
    mat[:3, 3] = rr_w.T @ (p_w - rp_w)
    return mat


def compute_robolab_gripper_width_m(
    left_inner_finger_pos: np.ndarray, right_inner_finger_pos: np.ndarray
) -> float:
    """Compute Robotiq 2F-85 jaw opening width in meters from inner-finger body positions."""
    p_l = np.asarray(left_inner_finger_pos, dtype=np.float64).reshape(3)
    p_r = np.asarray(right_inner_finger_pos, dtype=np.float64).reshape(3)
    return float(max(0.0, ROBOLAB_MAX_OPEN_WIDTH_M - float(np.linalg.norm(p_l - p_r))))


def resize_rgb_and_intrinsics(
    rgb: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    target_hw: tuple[int, int] = ROBOLAB_DEFAULT_IMAGE_HW,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Resize RGB ``[H, W, 3]`` and scale pinhole ``(fx, fy, cx, cy)`` preserving 3D rays."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected RGB [H, W, 3+], got {arr.shape}")
    arr = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
    dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    if (src_h, src_w) == (dst_h, dst_w):
        return arr, (fx, fy, cx, cy)

    from PIL import Image

    resample = (
        Image.Resampling.BILINEAR
        if (dst_h >= src_h and dst_w >= src_w)
        else Image.Resampling.BOX
    )
    out = np.asarray(
        Image.fromarray(arr).resize((dst_w, dst_h), resample=resample), dtype=np.uint8
    )
    sx, sy = float(dst_w) / float(src_w), float(dst_h) / float(src_h)
    return np.ascontiguousarray(out), (fx * sx, fy * sy, cx * sx, cy * sy)


def infer_robolab_task_intent(task_name: str, prompt: str = "") -> str:
    """Infer causal ``GeoAction`` task intent from RoboLab task class name and prompt."""
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(f"{task_name} {prompt}")}
    if tokens & _STACK_TOKENS:
        return "stacking_blocks"
    if tokens & _DRAWER_TOKENS:
        return "drawer_close" if (tokens & _CLOSE_TOKENS) else "drawer_open"
    if tokens & _PUSH_TOKENS:
        return "push_to_target"
    if tokens & _PLACE_TOKENS:
        return "pnp_general"
    return "pick_d16"


def resolve_active_gpu_idx(active_gpu: int | None = None) -> int:
    """Resolve physical GPU index for Omniverse ``--/renderer/activeGpu``."""
    if active_gpu is not None:
        return int(active_gpu)
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


class RoboLabSession:
    """Single Isaac Sim 5.0 / RoboLab session reused across all evaluation episodes."""

    def __init__(
        self,
        task_name: str,
        *,
        seed: int = 42,
        active_gpu: int | None = None,
        robolab_root: Path | None = None,
        output_dir: Path | None = None,
        target_hw: tuple[int, int] = ROBOLAB_DEFAULT_IMAGE_HW,
        enable_depth: bool = False,
        rendering_mode: str = "performance",
        disable_viewport_cam: bool = True,
    ) -> None:
        self.task_name = str(task_name)
        self.seed = int(seed)
        self.active_gpu = resolve_active_gpu_idx(active_gpu)
        self.robolab_root = Path(robolab_root or DEFAULT_ROBOLAB_ROOT).resolve()
        self.output_dir = Path(output_dir or DEFAULT_ROBOLAB_OUTPUT_DIR).resolve()
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self.enable_depth = bool(enable_depth)
        self.rendering_mode = str(rendering_mode)
        self.disable_viewport_cam = bool(disable_viewport_cam)
        self._orig_cwd: str | None = None
        self._sim_app: Any = None
        self.env: Any = None
        self.env_cfg: Any = None
        self.prompt: str = self.task_name
        self.max_episode_steps: int = 450
        self._body_idx: dict[str, int] = {}
        self._cached_intrinsics: dict[str, tuple[float, float, float, float]] = {}
        self._cached_ext_c2b: np.ndarray | None = None

    def _clear_episode_camera_cache(self) -> None:
        self._cached_intrinsics.clear()
        self._cached_ext_c2b = None

    def __enter__(self) -> RoboLabSession:
        # OpenCV MUST be imported before Isaac Sim AppLauncher initializes kit/Qt symbols.
        import cv2  # noqa: F401

        self._orig_cwd = os.getcwd()
        try:
            os.chdir(self.robolab_root)
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            from isaaclab.app import AppLauncher

            kit_args = (
                f"--/renderer/activeGpu={self.active_gpu} "
                "--/renderer/multiGpu/enabled=false --/rtx/verifyDriverVersion/enabled=false "
                "--/ngx/enabled=false --/rtx/post/aa/op=0 --/rtx-transient/dlssg/enabled=false "
                "--/plugins/carb.tasking.plugin/threadCount=8 "
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8"
            )
            self._sim_app = AppLauncher(
                headless=True, enable_cameras=True, device="cuda:0", kit_args=kit_args
            ).app

            import robolab.constants
            from robolab.core.environments.config import parse_env_cfg
            from robolab.core.environments.runtime import create_env
            from robolab.core.task.instruction import primary_instruction
            from robolab.registrations.droid.auto_env_registrations_abs_ik import (
                auto_register_droid_abs_ik_envs,
            )

            robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
            robolab.constants.set_output_dir(str(self.output_dir))
            auto_register_droid_abs_ik_envs(task=self.task_name)
            env_cfg = parse_env_cfg(
                self.task_name,
                device="cuda:0",
                seed=self.seed,
                num_envs=1,
                use_fabric=True,
            )
            # Render directly at target_hw (4x fewer pixels than 1280x720) with identical 16:9 FOV.
            th, tw = self.target_hw
            for cam_attr in (ROBOLAB_EXT_CAM_NAME, ROBOLAB_WRIST_CAM_NAME):
                cam_cfg = getattr(env_cfg.scene, cam_attr, None)
                if cam_cfg is not None:
                    cam_cfg.height = th
                    cam_cfg.width = tw
                    if self.enable_depth:
                        cam_cfg.data_types = ["rgb", "distance_to_image_plane"]
            # Keep lazy_sensor_update=True even with depth enabled: TiledCamera._update_buffers_impl()
            # refreshes both rgba and distance_to_image_plane on render, avoiding 7 wasted pre-render
            # sensor updates per decimation=8 policy step.
            env_cfg.scene.lazy_sensor_update = True
            if self.disable_viewport_cam:
                if hasattr(env_cfg.scene, "egocentric_mirrored_camera"):
                    env_cfg.scene.egocentric_mirrored_camera = None
                if hasattr(env_cfg.observations, "viewport_cam"):
                    env_cfg.observations.viewport_cam = None
            self.env, self.env_cfg = create_env(
                env_cfg,
                device="cuda:0",
                seed=self.seed,
                num_envs=1,
                policy="rlinf",
                renderer="realtime",
                rendering_mode=self.rendering_mode,
            )
            _, self.prompt = primary_instruction(self.env_cfg.instruction)
            self.max_episode_steps = int(getattr(self.env, "max_episode_length", 450))
            names = list(self.env.scene["robot"].data.body_names)
            self._body_idx = {
                k: names.index(k)
                for k in ("base_link", "left_inner_finger", "right_inner_finger")
            }
            # One-time Replicator annotator warmup so reset_episode(seed) only calls reset once.
            if callable(getattr(self.env, "reset", None)):
                self.env.reset()
                if callable(getattr(self.env, "reset_eval_state", None)):
                    self.env.reset_eval_state()
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._clear_episode_camera_cache()
        try:
            if self.env is not None:
                self.env.close()
        finally:
            self.env = None
            try:
                if self._sim_app is not None:
                    self._sim_app.close()
            finally:
                self._sim_app = None
                if self._orig_cwd is not None:
                    os.chdir(self._orig_cwd)
                    self._orig_cwd = None

    def reset_episode(self, seed: int) -> dict[str, Any]:
        """Reset frozen eval state and reset once with ``seed`` (preserving seeded layout)."""
        self._clear_episode_camera_cache()
        self.env.reset_eval_state()
        obs, _ = self.env.reset(seed=int(seed))
        sim = getattr(self.env, "sim", None)
        if sim is not None and callable(getattr(sim, "render", None)):
            sim.render()
            scene = getattr(self.env, "scene", None)
            if scene is not None and callable(getattr(scene, "update", None)):
                scene.update(dt=0.0)
            obs_mgr = getattr(self.env, "observation_manager", None)
            if obs_mgr is not None and callable(getattr(obs_mgr, "compute", None)):
                try:
                    obs = obs_mgr.compute(update_history=False)
                except TypeError:
                    obs = obs_mgr.compute()
        return obs

    @staticmethod
    def _supports_no_render_step(env: Any) -> bool:
        return (
            hasattr(env, "sim")
            and callable(getattr(env.sim, "step", None))
            and hasattr(env, "scene")
            and callable(getattr(env.scene, "write_data_to_sim", None))
            and callable(getattr(env.scene, "update", None))
            and hasattr(env, "action_manager")
            and callable(getattr(env.action_manager, "process_action", None))
            and callable(getattr(env.action_manager, "apply_action", None))
            and hasattr(env, "termination_manager")
            and callable(getattr(env.termination_manager, "compute", None))
            and hasattr(env, "cfg")
            and hasattr(env.cfg, "decimation")
            and hasattr(env, "episode_length_buf")
            and hasattr(env, "physics_dt")
            and hasattr(env, "step_dt")
            and callable(getattr(env, "_reset_idx", None))
        )

    def _step_no_render(self, act_t: Any) -> tuple[dict[str, Any], bool]:
        """Advance physics, action, termination, and subtask recorder without RTX rendering."""
        env = self.env
        if hasattr(env, "_has_stepped"):
            env._has_stepped = True
        frozen = getattr(env, "_frozen_envs", None)
        if frozen is not None:
            env._pre_step_frozen = frozen.clone()
            if frozen.any():
                act_t = act_t.clone()
                act_t[frozen] = 0.0
        env.action_manager.process_action(act_t)
        rec_mgr = getattr(env, "recorder_manager", None)
        if rec_mgr is not None:
            rec_mgr.record_pre_step()
        decimation = int(env.cfg.decimation)
        for _ in range(decimation):
            if hasattr(env, "_sim_step_counter"):
                env._sim_step_counter += 1
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        env.episode_length_buf += 1
        if hasattr(env, "common_step_counter"):
            env.common_step_counter += 1
        env.reset_buf = env.termination_manager.compute()
        env.reset_terminated = env.termination_manager.terminated
        env.reset_time_outs = env.termination_manager.time_outs
        rew_mgr = getattr(env, "reward_manager", None)
        if rew_mgr is not None:
            env.reward_buf = rew_mgr.compute(dt=env.step_dt)
        if rec_mgr is not None:
            rec_mgr.record_post_step()
        reset_env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            if rec_mgr is not None and callable(
                getattr(rec_mgr, "record_pre_reset", None)
            ):
                rec_mgr.record_pre_reset(reset_env_ids)
            env._reset_idx(reset_env_ids)
            if rec_mgr is not None and callable(
                getattr(rec_mgr, "record_post_reset", None)
            ):
                rec_mgr.record_post_reset(reset_env_ids)
        cmd_mgr = getattr(env, "command_manager", None)
        if cmd_mgr is not None:
            cmd_mgr.compute(dt=env.step_dt)
        evt_mgr = getattr(env, "event_manager", None)
        if evt_mgr is not None and "interval" in getattr(
            evt_mgr, "available_modes", ()
        ):
            evt_mgr.apply(mode="interval", dt=env.step_dt)
        done = self._is_episode_done(env, env.reset_terminated, env.reset_time_outs)
        if not done and len(reset_env_ids) > 0:
            self._clear_episode_camera_cache()
        return {}, done

    @staticmethod
    def _is_episode_done(env: Any, terminated: Any, truncated: Any) -> bool:
        """Honor ``RobolabEnv.all_terminated`` so ``ep_len <= 2`` artifact resets continue."""
        if hasattr(env, "_frozen_envs") and hasattr(env, "all_terminated"):
            return bool(env.all_terminated)
        return bool(
            getattr(env, "all_terminated", False)
            or bool(terminated[0].item())
            or bool(truncated[0].item())
        )

    def step_action(
        self, action_8d: np.ndarray, *, render: bool = True
    ) -> tuple[dict[str, Any], bool]:
        """Step ``DroidIKActionCfg`` with a float32 ``[8]`` action; return ``(obs, done)``.

        When ``render=False`` and the underlying env supports ``sim.step(render=False)``,
        advances physics, termination, and subtask recorders without triggering RTX
        raytracing or camera observation reads.
        """
        import torch

        act_t = torch.as_tensor(
            np.asarray(action_8d, dtype=np.float32).reshape(1, 8),
            dtype=torch.float32,
            device=self.env.device,
        )
        if not render and self._supports_no_render_step(self.env):
            return self._step_no_render(act_t)
        obs, _, terminated, truncated, _ = self.env.step(act_t)
        done = self._is_episode_done(self.env, terminated, truncated)
        if not done and (bool(terminated[0].item()) or bool(truncated[0].item())):
            self._clear_episode_camera_cache()
        return obs, done

    def step_chunk(self, actions_hd: np.ndarray) -> tuple[dict[str, Any], bool, int]:
        """Execute an ``(H, 8)`` chunk, rendering only on the final step."""
        acts = np.asarray(actions_hd, dtype=np.float32)
        if acts.ndim != 2 or acts.shape[1] != 8:
            raise ValueError(f"Expected actions_hd of shape (H, 8), got {acts.shape}")
        n = int(acts.shape[0])
        obs: dict[str, Any] = {}
        done = False
        executed = 0
        for k in range(n):
            obs, done = self.step_action(acts[k], render=(k == n - 1))
            executed += 1
            if done:
                break
        return obs, done, executed

    def get_base_link_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live Robotiq ``base_link`` ``(pos, rot)`` in robot-base frame."""
        robot = self.env.scene["robot"]
        rp_w, rq_w = (
            _to_np64(robot.data.root_pos_w[0]),
            _to_np64(robot.data.root_quat_w[0]),
        )
        rr_w = _quat_wxyz_to_rot(rq_w)
        bi = self._body_idx["base_link"]
        p_w = _to_np64(robot.data.body_pos_w[0, bi])
        q_w = _to_np64(robot.data.body_quat_w[0, bi])
        return rr_w.T @ (p_w - rp_w), rr_w.T @ _quat_wxyz_to_rot(q_w)

    def get_d18_tcp_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live D18-convention TCP ``(pos, rot)`` in robot-base frame."""
        return robolab_base_link_to_d18_tcp(*self.get_base_link_pose_base())

    def get_gripper_width_m(self) -> float:
        """Return current Robotiq 2F-85 jaw opening width in meters."""
        pos = self.env.scene["robot"].data.body_pos_w[0]
        return compute_robolab_gripper_width_m(
            _to_np64(pos[self._body_idx["left_inner_finger"]]),
            _to_np64(pos[self._body_idx["right_inner_finger"]]),
        )

    def capture_camera_views(
        self, obs: dict[str, Any]
    ) -> tuple[
        tuple[np.ndarray, tuple[float, float, float, float], np.ndarray],
        tuple[np.ndarray, tuple[float, float, float, float], np.ndarray],
    ]:
        """Extract calibrated ``(ext, wrist)`` tuples of ``(rgb, intrinsics, cam2base_cv)``."""
        img_obs, sensors = obs["image_obs"], self.env.scene.sensors
        p_bl, r_bl = self.get_base_link_pose_base()

        def _cam_rgb_intr(
            name: str,
        ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
            intr = self._cached_intrinsics.get(name)
            if intr is None:
                k_m = sensors[name].data.intrinsic_matrices[0].detach().cpu().numpy()
                intr = (
                    float(k_m[0, 0]),
                    float(k_m[1, 1]),
                    float(k_m[0, 2]),
                    float(k_m[1, 2]),
                )
                self._cached_intrinsics[name] = intr
            return resize_rgb_and_intrinsics(
                img_obs[name][0].detach().cpu().numpy(), intr, target_hw=self.target_hw
            )

        ext_rgb, ext_intr = _cam_rgb_intr(ROBOLAB_EXT_CAM_NAME)
        if self._cached_ext_c2b is None:
            robot = self.env.scene["robot"]
            rp_w = _to_np64(robot.data.root_pos_w[0])
            rq_w = _to_np64(robot.data.root_quat_w[0])
            ext_cam = sensors[ROBOLAB_EXT_CAM_NAME]
            self._cached_ext_c2b = compute_robolab_ext_cam2base_cv(
                _to_np64(ext_cam.data.pos_w[0]),
                _to_np64(ext_cam.data.quat_w_ros[0]),
                rp_w,
                rq_w,
            )
        ext_c2b = self._cached_ext_c2b.copy()
        wri_rgb, wri_intr = _cam_rgb_intr(ROBOLAB_WRIST_CAM_NAME)
        wri_c2b = compute_robolab_wrist_cam2base_cv(p_bl, r_bl)
        return (ext_rgb, ext_intr, ext_c2b), (wri_rgb, wri_intr, wri_c2b)

    def capture_views(
        self, obs: dict[str, Any], *, need_depth: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Extract calibrated ``(ext, wrist)`` dicts with optional metric ``depth_m``."""
        if need_depth and not self.enable_depth:
            raise ValueError(
                "RoboLabSession(enable_depth=True) is required when need_depth=True"
            )
        (ext_rgb, ext_intr, ext_c2b), (wri_rgb, wri_intr, wri_c2b) = (
            self.capture_camera_views(obs)
        )
        sensors = self.env.scene.sensors

        def _depth(name: str, rgb_hw: tuple[int, int]) -> np.ndarray | None:
            if not need_depth:
                return None
            raw = (
                sensors[name]
                .data.output["distance_to_image_plane"][0]
                .detach()
                .cpu()
                .numpy()
            )
            d = (raw[..., 0] if raw.ndim == 3 else raw).astype(np.float32, copy=False)
            if d.shape[:2] != rgb_hw:
                import cv2

                d = cv2.resize(
                    d, (rgb_hw[1], rgb_hw[0]), interpolation=cv2.INTER_NEAREST
                ).astype(np.float32)
            return np.ascontiguousarray(
                np.where(np.isfinite(d) & (d > 0.0), d, 0.0), dtype=np.float32
            )

        return (
            {
                "rgb": ext_rgb,
                "depth_m": _depth(ROBOLAB_EXT_CAM_NAME, ext_rgb.shape[:2]),
                "intrinsics": ext_intr,
                "cam2base_cv": ext_c2b,
            },
            {
                "rgb": wri_rgb,
                "depth_m": _depth(ROBOLAB_WRIST_CAM_NAME, wri_rgb.shape[:2]),
                "intrinsics": wri_intr,
                "cam2base_cv": wri_c2b,
            },
        )

    def get_episode_verdict(self) -> dict[str, Any]:
        """Return RoboLab native termination result and subtask progress telemetry."""
        from robolab.core.logging.results import get_current_subtask_info

        res = self.env.get_env_results()[0]
        sub = get_current_subtask_info(self.env, env_id=0)
        sub_d = sub if isinstance(sub, dict) else {}
        return {
            "success": bool(res.get("success") is True),
            "raw_success": res.get("success"),
            "term_step": res.get("step"),
            "subtask_score": sub_d.get("score"),
            "subtask_completed": sub_d.get("completed"),
            "subtask_total": sub_d.get("total"),
            "subtask_info": sub_d.get("info"),
            "subtask_status": sub_d.get("status"),
        }
