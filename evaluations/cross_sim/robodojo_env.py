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

"""RoboDojo (Isaac Sim 5.1 / single-arm Franka + Robotiq 2F-85 fork) cross-sim adapter."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# EEF_OFFSET_ROT matches RoboLab droid.py wxyz=(0.5,-0.5,0.5,-0.5) -> xyzw=(-0.5,0.5,-0.5,0.5).
ROBODOJO_EEF_OFFSET_QUAT_XYZW = (-0.5, 0.5, -0.5, 0.5)
ROBODOJO_EEF_OFFSET_ROT = Rotation.from_quat(ROBODOJO_EEF_OFFSET_QUAT_XYZW).as_matrix()
# Closed-jaw Robotiq 2F-85 pad center in USD (+0.1445 m), matching MuJoCo D18 (+0.1442 m).
ROBODOJO_TCP_OFFSET_BASE_LINK = np.array([0.1445, 0.0, 0.0], dtype=np.float64)

ROBODOJO_WRIST_CAM_POS_BASE_LINK = np.array([0.011, -0.031, -0.074], dtype=np.float64)
_RAW_WRI_Q = np.array([-0.420, 0.570, 0.576, -0.409], dtype=np.float64)
ROBODOJO_WRIST_CAM_QUAT_GL_WXYZ = _RAW_WRI_Q / np.linalg.norm(_RAW_WRI_Q)
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])

ROBODOJO_MAX_OPEN_WIDTH_M = 0.0831
ROBODOJO_FINGER_JOINT_MAX_RAD = math.pi / 4.0
ROBODOJO_MAX_LIN_VEL_MPS = 0.6
ROBODOJO_MAX_ANG_VEL_RADPS = 2.5
ROBODOJO_EXT_CAM_NAME = "cam_head"
ROBODOJO_WRIST_CAM_NAME = "cam_wrist"
ROBODOJO_TARGET_HW = (360, 640)
ROBODOJO_ROBOT_UID = "robodojo_fr3_robotiq_2f85"

_PICKUP_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROBODOJO_ROOT = _PICKUP_ROOT / "third_party" / "robodojo_fr3"
DEFAULT_ROBODOJO_ASSETS_ROOT = Path("/mnt/public/models/robodojo")
DEFAULT_ROBODOJO_CACHE_DIR = _PICKUP_ROOT / "cache_robodojo"


def _q2r(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _np64(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=np.float64)


def robodojo_cam_gl_to_base_cv(
    cam_pos_w: np.ndarray,
    cam_quat_wxyz_gl: np.ndarray,
    base_pos_w: np.ndarray,
    base_quat_wxyz: np.ndarray,
) -> np.ndarray:
    """Convert OpenGL camera world pose + robot base world pose to 4x4 OpenCV ``cam2base_cv``."""
    r_b = _q2r(base_quat_wxyz)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_b.T @ _q2r(cam_quat_wxyz_gl) @ _GL_TO_CV
    mat[:3, 3] = r_b.T @ (_np64(cam_pos_w).reshape(3) - _np64(base_pos_w).reshape(3))
    return mat


def compute_robodojo_wrist_cam2base_cv(
    p_bl_base: np.ndarray, r_bl_base: np.ndarray
) -> np.ndarray:
    """Compute live analytical OpenCV ``cam2base_cv`` (4x4) for ``cam_wrist`` from ``base_link``."""
    r_bl = _np64(r_bl_base).reshape(3, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_bl @ _q2r(ROBODOJO_WRIST_CAM_QUAT_GL_WXYZ) @ _GL_TO_CV
    mat[:3, 3] = _np64(p_bl_base).reshape(3) + r_bl @ ROBODOJO_WRIST_CAM_POS_BASE_LINK
    return mat


def robodojo_base_link_to_d18_tcp(
    p_bl_base: np.ndarray, r_bl_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Robotiq ``base_link`` pose in robot-base frame to D18 TCP ``(pos, rot)``."""
    r_bl = _np64(r_bl_base).reshape(3, 3)
    p_tcp = _np64(p_bl_base).reshape(3) + r_bl @ ROBODOJO_TCP_OFFSET_BASE_LINK
    return p_tcp, r_bl @ ROBODOJO_EEF_OFFSET_ROT


def d18_tcp_to_robodojo_base_link(
    p_tcp_base: np.ndarray, r_d18_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert target D18 TCP ``(pos, rot)`` in robot-base frame to Robotiq ``base_link`` pose."""
    r_bl = _np64(r_d18_base).reshape(3, 3) @ ROBODOJO_EEF_OFFSET_ROT.T
    return _np64(p_tcp_base).reshape(3) - r_bl @ ROBODOJO_TCP_OFFSET_BASE_LINK, r_bl


def compute_robodojo_gripper_width_m(
    left_finger_pos: np.ndarray, right_finger_pos: np.ndarray
) -> float:
    """Compute Robotiq 2F-85 jaw opening width in meters from inner-finger body positions."""
    dist = float(
        np.linalg.norm(
            _np64(left_finger_pos).reshape(3) - _np64(right_finger_pos).reshape(3)
        )
    )
    return float(max(0.0, ROBODOJO_MAX_OPEN_WIDTH_M - dist))


def grip_closedness_to_finger_joint_rad(grip_closedness: float) -> float:
    """Map scalar closedness in ``[0=open, 1=closed]`` to Robotiq ``finger_joint`` radians.

    Uses the same ``0.5`` binary close threshold as RoboLab's
    ``BinaryJointPositionZeroToOneAction`` and LIBERO's gripper adapter so
    position-controlled USD jaws apply full clamping torque on thin objects.
    """
    return ROBODOJO_FINGER_JOINT_MAX_RAD if float(grip_closedness) >= 0.5 else 0.0


def resolve_active_gpu_idx(active_gpu: int | None = None) -> int:
    """Resolve physical GPU index for Omniverse ``--/renderer/activeGpu``."""
    if active_gpu is not None:
        return int(active_gpu)
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().split(",")[0].strip()
    return int(first) if first.isdigit() else 0


def infer_robodojo_task_intent(task_name: str) -> str:
    """Infer coarse ``GeoAction`` task intent from a RoboDojo task identifier."""
    low = str(task_name).strip().lower()
    if "stack" in low or "tower" in low:
        return "stacking_blocks"
    if "push" in low or "press" in low:
        return "push_to_target"
    if "drawer" in low:
        return "drawer_open_close"
    if any(
        tok in low
        for tok in ("put_", "pack_", "classify_", "sort_", "insert_", "plug_", "hang_")
    ):
        return "pnp_general"
    return "pick_d16"


def _strip_depth_annotators(env_cfg: Any) -> None:
    """Remove distance_to_image_plane annotators from ``env_cfg.camera.annotator``."""
    cam_cfg = (
        env_cfg.get("camera")
        if hasattr(env_cfg, "get")
        else getattr(env_cfg, "camera", None)
    )
    ann_cfg = (
        cam_cfg.get("annotator")
        if hasattr(cam_cfg, "get")
        else getattr(cam_cfg, "annotator", None)
    )
    if ann_cfg is None or not hasattr(ann_cfg, "keys"):
        return
    try:
        from omegaconf import open_dict
    except ImportError:  # pragma: no cover
        open_dict = None

    def _delete_depth_keys(container: Any) -> None:
        for group_key in list(container.keys()):
            group = container[group_key]
            if not hasattr(group, "keys"):
                continue
            for key in list(group.keys()):
                val = group[key]
                is_depth = key == "distance_to_image_plane_capture" or (
                    hasattr(val, "get") and val.get("type") == "distance_to_image_plane"
                )
                if is_depth:
                    del group[key]

    if open_dict is not None and not isinstance(ann_cfg, dict):
        with open_dict(ann_cfg):
            _delete_depth_keys(ann_cfg)
    else:
        _delete_depth_keys(ann_cfg)


def _clip_vec_norm(vec: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale ``vec`` down if its Euclidean norm exceeds ``max_norm``."""
    norm = float(np.linalg.norm(vec))
    if norm > max_norm > 0.0:
        return vec * (max_norm / norm)
    return vec


class RoboDojoFR3Session:
    """Single Isaac Sim 5.1 / forked RoboDojo FR3+Robotiq session reused across episodes."""

    def __init__(
        self,
        task_name: str,
        *,
        seed: int = 0,
        active_gpu: int | None = None,
        robodojo_root: Path | None = None,
        assets_root: Path | None = None,
        decimation: int = 16,
        dls_lambda: float = 0.05,
        enable_depth: bool = True,
        target_hw: tuple[int, int] | None = ROBODOJO_TARGET_HW,
        rendering_mode: str = "performance",
        max_reset_retries: int = 3,
        save_dir: Path | None = None,
    ) -> None:
        self.task_name = str(task_name)
        self.seed = int(seed)
        self.active_gpu = resolve_active_gpu_idx(active_gpu)
        self.robodojo_root = Path(robodojo_root or DEFAULT_ROBODOJO_ROOT).resolve()
        self.assets_root = Path(assets_root or DEFAULT_ROBODOJO_ASSETS_ROOT).resolve()
        self.decimation = int(decimation)
        self.dls_lambda = float(dls_lambda)
        self.enable_depth = bool(enable_depth)
        self.target_hw = (
            (int(target_hw[0]), int(target_hw[1])) if target_hw is not None else None
        )
        self.rendering_mode = str(rendering_mode)
        self.max_reset_retries = max(1, int(max_reset_retries))
        self.save_dir = Path(save_dir or (DEFAULT_ROBODOJO_CACHE_DIR / "out")).resolve()
        self._app_launcher = self._sim_app = self.env = self._robot_art = (
            self._ik_controller
        ) = None
        self.prompt, self.max_episode_steps, self._closed, self._ik_device = (
            self.task_name,
            200,
            False,
            "cpu",
        )
        self._base_link_idx = self._left_finger_idx = self._right_finger_idx = (
            self._jacobi_body_idx
        ) = -1
        self._prev_bl_target: tuple[np.ndarray, np.ndarray] | None = None
        self._target_inst_name: str | None = None
        self._target_init_z: float | None = None
        self._target_verts_local: np.ndarray | None = None
        self._arm_joint_ids: list[int] = []
        self._gripper_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._eye6: Any = None
        self._zero_vel: Any = None

    def __enter__(self) -> RoboDojoFR3Session:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Initialize Isaac Sim 5.1 AppLauncher and forked RoboDojo CollectEnv once."""
        if self.env is not None:
            return
        self._closed = False
        try:
            import cv2  # noqa: F401 - must precede AppLauncher kit/Qt initialization

            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            os.environ["ROBODOJO_ROOT"] = str(self.robodojo_root)
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(self.assets_root)
            if str(self.robodojo_root) not in sys.path:
                sys.path.insert(0, str(self.robodojo_root))

            from isaaclab.app import AppLauncher

            kit_args = (
                f"--/renderer/activeGpu={self.active_gpu} --/renderer/multiGpu/enabled=false "
                "--/rtx/verifyDriverVersion/enabled=false --/ngx/enabled=false "
                "--/rtx/post/aa/op=0 --/rtx-transient/dlssg/enabled=false "
                "--/plugins/carb.tasking.plugin/threadCount=8 "
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8 "
                "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
            )
            self._app_launcher = AppLauncher(
                headless=True, enable_cameras=True, device="cuda:0", kit_args=kit_args
            )
            self._sim_app = self._app_launcher.app

            from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
            from omegaconf import OmegaConf
            from src.collect_client.collect_env import create_collect_env
            from utils.load_file import load_yaml
            from utils.pipeline_utils import process_config, process_randomization

            task_reg = __import__(
                f"task.{BENCHMARK}.task_registry", fromlist=["task_config_path"]
            )
            cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "single_franka_robotiq.yml"))
            cfg.update(
                task_name=self.task_name,
                num_envs=1,
                device_id=self.active_gpu,
                seed=self.seed,
                save_dir=str(self.save_dir),
            )
            cfg.setdefault("observation", {}).setdefault("vision", {}).update(
                depth=self.enable_depth,
                approximate_depth=self.enable_depth,
                intrinsic_matrix=True,
                extrinsic_matrix=True,
            )
            c_sub = cfg["config"]
            env_cfg = OmegaConf.create(
                {
                    k: load_yaml(os.path.join(ENV_CONFIG_PATH, k, c_sub[k] + ".yml"))
                    for k in ("sim", "scene", "camera", "robot")
                }
                | {
                    "task_env": load_yaml(
                        task_reg.task_config_path(
                            os.path.join(ROOT_DIR, "task", BENCHMARK, "config"),
                            self.task_name,
                        )
                    ),
                    "collect_cfg": cfg,
                    "eval_cfg": cfg,
                    "preserve_robot": True,
                    "preserve_camera": True,
                }
            )
            OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
            OmegaConf.update(env_cfg, "collect_cfg.num_envs", 1, force_add=True)
            if self.rendering_mode == "performance":
                OmegaConf.update(
                    env_cfg,
                    "sim.render",
                    {
                        "rendering_mode": "performance",
                        "enable_translucency": False,
                        "enable_reflections": False,
                        "enable_global_illumination": False,
                        "antialiasing_mode": "Off",
                        "dlss_mode": 0,
                        "enable_dl_denoiser": False,
                    },
                    force_add=True,
                )
            env_cfg = process_randomization(env_cfg)
            env_cfg, _ = process_config(
                env_cfg, task_name=self.task_name, preserve_robot=True
            )
            if not self.enable_depth:
                _strip_depth_annotators(env_cfg)
            OmegaConf.update(
                env_cfg,
                "camera.default_frequency",
                cfg["observation"].get("collect_freq", 0),
                force_add=True,
            )
            env_cfg.sim.seed = [0]
            self.env = create_collect_env(env_cfg, self._sim_app)
            self.max_episode_steps = int(getattr(self.env, "step_lim", 200))
        except Exception:
            self.close()
            raise

    def _bind_robot_and_ik(self) -> None:
        rm = self.env.robot_manager
        robot_meta, art = rm.robot_list[0], rm.robot_key[0]
        self._robot_art = art
        names = list(art.body_names)
        self._base_link_idx = names.index("base_link")
        self._left_finger_idx = names.index("left_inner_finger")
        self._right_finger_idx = names.index("right_inner_finger")
        self._arm_joint_ids = list(robot_meta.arm_joint_indices)
        self._gripper_joint_ids = list(robot_meta.gripper_joint_indices)
        self._jacobi_body_idx = (
            self._base_link_idx - 1 if art.is_fixed_base else self._base_link_idx
        )
        self._jacobi_joint_ids = (
            list(self._arm_joint_ids)
            if art.is_fixed_base
            else [i + 6 for i in self._arm_joint_ids]
        )
        dev = str(art.data.joint_pos.device)
        if self._ik_controller is None or self._ik_device != dev:
            import torch
            from isaaclab.controllers import (
                DifferentialIKController,
                DifferentialIKControllerCfg,
            )

            self._ik_device = dev
            ik_cfg = DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": self.dls_lambda},
            )
            self._ik_controller = DifferentialIKController(
                cfg=ik_cfg, num_envs=1, device=self._ik_device
            )
            self._eye6 = torch.eye(
                6, dtype=torch.float32, device=self._ik_device
            ).unsqueeze(0)
            self._zero_vel = torch.zeros(
                (1, len(self._arm_joint_ids)),
                dtype=torch.float32,
                device=self._ik_device,
            )

    def _cleanup_stale_scene_objects(self) -> None:
        """Relocate and disable descendant colliders on prior rigid/geometry objects.

        CPU ``SceneManager.reload_env_scene`` skips relocating ``rigid`` objects and
        ``GeometryPrim.disable_collision`` is a no-op when ``CollisionAPI`` lives on
        descendant USD prims, leaving zero-G ghost colliders on the table.
        """
        sm = getattr(self.env, "scene_manager", None)
        if sm is None:
            return
        try:
            from pxr import Usd, UsdPhysics
        except ImportError:
            Usd = UsdPhysics = None
        stage = getattr(sm, "stage", None)
        is_cuda = getattr(getattr(sm, "device", None), "type", "cpu") == "cuda"
        attrs = (
            ("_geometry_objects",)
            if is_cuda
            else ("_rigid_and_dynamic_objects", "_geometry_objects")
        )
        for attr in attrs:
            collections = getattr(sm, attr, None)
            if not collections or not isinstance(collections, list):
                continue
            for obj in list(collections[0].values()):
                prim_path = getattr(obj, "_prim_path", None)
                if (
                    Usd is not None
                    and UsdPhysics is not None
                    and stage is not None
                    and prim_path
                ):
                    root_prim = stage.GetPrimAtPath(prim_path)
                    if root_prim and root_prim.IsValid():
                        for prim in Usd.PrimRange(root_prim):
                            if prim.HasAPI(UsdPhysics.CollisionAPI):
                                UsdPhysics.CollisionAPI(
                                    prim
                                ).CreateCollisionEnabledAttr().Set(False)
                relocate = getattr(obj, "relocate_offscreen", None)
                if callable(relocate):
                    relocate()

    def _reset_robot_articulation_state(self) -> None:
        """Teleport robot articulation back to default joint pose before scene settle."""
        art = self._robot_art
        if art is None:
            rm = getattr(self.env, "robot_manager", None)
            rkeys = getattr(rm, "robot_key", None) if rm is not None else None
            if rkeys:
                art = rkeys[0]
        if art is None:
            return
        data = getattr(art, "data", None)
        def_pos = getattr(data, "default_joint_pos", None) if data is not None else None
        def_vel = getattr(data, "default_joint_vel", None) if data is not None else None
        if def_pos is None or def_vel is None:
            return
        if callable(getattr(art, "set_joint_position_target", None)):
            art.set_joint_position_target(def_pos.clone())
        if callable(getattr(art, "set_joint_velocity_target", None)):
            art.set_joint_velocity_target(def_vel.clone())
        if callable(getattr(art, "write_joint_state_to_sim", None)):
            art.write_joint_state_to_sim(def_pos.clone(), def_vel.clone())

    def reset_episode(self, seed: int) -> dict[str, Any]:
        """Reset to saved Eval_Layout ``seed`` with ghost-collider cleanup and retry."""
        from utils.cluttered_generator import UnStableError

        base_seed = int(seed)
        last_err: Exception | None = None
        for _ in range(self.max_reset_retries):
            self._cleanup_stale_scene_objects()
            self._reset_robot_articulation_state()
            try:
                self.env.reset(seed=base_seed)
                last_err = None
                break
            except UnStableError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        self._bind_robot_and_ik()
        self._ik_controller.reset()
        self._prev_bl_target = None
        self._cache_target_telemetry_metadata()
        inst = getattr(self.env.obs_manager, "instruction", None)
        if inst:
            self.prompt = str(inst[0])
        else:
            self.prompt = str(
                self.env.obs_manager.desc_manager.get_one_description()[0]
            )
        return {"prompt": self.prompt, "seed": base_seed}

    def _root_pose_w(self) -> tuple[np.ndarray, np.ndarray]:
        return _np64(self._robot_art.data.root_pos_w[0]).reshape(3), _np64(
            self._robot_art.data.root_quat_w[0]
        ).reshape(4)

    def get_base_link_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live Robotiq ``base_link`` ``(pos, rot)`` in robot-base frame."""
        rp_w, rq_w = self._root_pose_w()
        r_root = _q2r(rq_w)
        p_w = _np64(self._robot_art.data.body_pos_w[0, self._base_link_idx]).reshape(3)
        q_w = _np64(self._robot_art.data.body_quat_w[0, self._base_link_idx]).reshape(4)
        return r_root.T @ (p_w - rp_w), r_root.T @ _q2r(q_w)

    def get_d18_ee_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live D18-convention TCP ``(pos, rot)`` in robot-base frame."""
        return robodojo_base_link_to_d18_tcp(*self.get_base_link_pose_base())

    def get_gripper_width_m(self) -> float:
        """Return current Robotiq 2F-85 jaw opening width in meters."""
        bp = self._robot_art.data.body_pos_w[0]
        return compute_robodojo_gripper_width_m(
            _np64(bp[self._left_finger_idx]), _np64(bp[self._right_finger_idx])
        )

    def _cache_target_telemetry_metadata(self) -> None:
        """Cache read-only target instance metadata for post-hoc failure attribution."""
        self._target_inst_name = None
        self._target_init_z = None
        self._target_verts_local = None
        try:
            lm = self.env.scene_manager.layout_manager
            inst_name = lm.get_instance_name(env_idx=0, label="target")
            if inst_name is None:
                rm = self.env.reward_manager

                def _find_label(node: Any) -> str | None:
                    if isinstance(node, dict):
                        for key in ("label", "label_A"):
                            val = node.get(key)
                            if isinstance(val, str):
                                cand = lm.get_instance_name(env_idx=0, label=val)
                                if cand is not None:
                                    return str(cand)
                    elif isinstance(node, (list, tuple)):
                        for elem in node:
                            found = _find_label(elem)
                            if found is not None:
                                return found
                    return None

                for attr in ("check_list", "final_check_list"):
                    seq = getattr(rm, attr, None)
                    if isinstance(seq, (list, tuple)) and seq:
                        inst_name = _find_label(seq[0])
                        if inst_name is not None:
                            break
            if inst_name is None:
                return
            self._target_inst_name = str(inst_name)
            pre = getattr(self.env.reward_manager.func_parser, "pre_state", None)
            pre0 = (
                pre[0]
                if isinstance(pre, (list, tuple)) and pre
                else (pre.get(0) if isinstance(pre, dict) else None)
            )
            if isinstance(pre0, dict) and self._target_inst_name in pre0:
                self._target_init_z = float(pre0[self._target_inst_name]["pose"][2])
            verts = lm.get_instance_bbox_vertices(self._target_inst_name, env_idx=0)
            if verts is not None:
                v_arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
                if v_arr.size > 0:
                    self._target_verts_local = v_arr
        except Exception:  # noqa: BLE001
            return

    def get_target_telemetry(self) -> dict[str, Any]:
        """Return read-only live target OBB center (robot-base frame) and lift in cm."""
        if self._target_inst_name is None:
            return {}
        try:
            lm = self.env.scene_manager.layout_manager
            pos_env, _ = lm.get_instance_pose(
                env_idx=0, inst_name=self._target_inst_name, relative=True
            )
            pos_w, rot_wxyz = lm.get_instance_pose(
                env_idx=0, inst_name=self._target_inst_name, relative=False
            )
            p_env = _np64(pos_env).reshape(3)
            p_w = _np64(pos_w).reshape(3)
            r_w = _q2r(_np64(rot_wxyz))
            if self._target_verts_local is not None:
                verts_w = p_w[None, :] + self._target_verts_local @ r_w.T
                center_w = verts_w.mean(axis=0)
            else:
                center_w = p_w
            rp_w, rq_w = self._root_pose_w()
            center_base = _q2r(rq_w).T @ (center_w - rp_w)
            lift_cm = (
                float((p_env[2] - self._target_init_z) * 100.0)
                if self._target_init_z is not None
                else None
            )
            return {
                "target_inst": self._target_inst_name,
                "obj_center_base": center_base,
                "obj_lift_cm": lift_cm,
            }
        except Exception:  # noqa: BLE001
            return {}

    def capture_views(
        self, need_depth: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Render and return calibrated ``(ext_frame, wrist_frame)`` dicts."""
        if need_depth and not self.enable_depth:
            raise ValueError(
                "RoboDojoFR3Session(enable_depth=True) is required when need_depth=True"
            )
        obs_mgr = getattr(self.env, "obs_manager", None)
        if obs_mgr is not None and callable(getattr(obs_mgr, "get_obs", None)):
            # Direct obs_manager read avoids CollectEnv.get_obs()'s full deepcopy and
            # skips the extra render when depth flushing is not needed.
            self.env.render()
            if need_depth:
                # Flush Replicator's 1-frame-buffered depth annotator after render=False ticks.
                self.env.render()
            vision = obs_mgr.get_obs(env_idx_list=[0])[0]["vision"]
        else:
            self.env.render()
            vision = self.env.get_obs(env_idx=0)["vision"]
        rp_w, rq_w = self._root_pose_w()
        p_bl, r_bl = self.get_base_link_pose_base()
        cam_mgr = self.env.camera_manager
        names = list(cam_mgr.camera_names[0])

        def _frame(name: str, c2b: np.ndarray) -> dict[str, Any]:
            e = vision[name]
            k = np.asarray(e["intrinsic_matrix"], dtype=np.float64)
            rgb = np.array(e["color"][:, :, :3], dtype=np.uint8, copy=True)
            depth: np.ndarray | None = None
            if need_depth:
                raw_d = e.get("depth")
                if raw_d is None:
                    raise RuntimeError(
                        f"Missing depth buffer for RoboDojo camera {name!r}"
                    )
                d_arr = np.asarray(raw_d, dtype=np.float32)
                if d_arr.ndim == 3 and d_arr.shape[-1] == 1:
                    d_arr = d_arr[..., 0]
                depth = np.ascontiguousarray(
                    np.where(np.isfinite(d_arr) & (d_arr > 0.0), d_arr, 0.0),
                    dtype=np.float32,
                )
            fx, fy, cx, cy = (
                float(k[0, 0]),
                float(k[1, 1]),
                float(k[0, 2]),
                float(k[1, 2]),
            )
            sh, sw = int(rgb.shape[0]), int(rgb.shape[1])
            if self.target_hw is not None and (sh, sw) != self.target_hw:
                import cv2

                th, tw = self.target_hw
                sx, sy = float(tw) / float(sw), float(th) / float(sh)
                rgb = np.ascontiguousarray(
                    cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA),
                    dtype=np.uint8,
                )
                if depth is not None:
                    depth = np.ascontiguousarray(
                        cv2.resize(depth, (tw, th), interpolation=cv2.INTER_NEAREST),
                        dtype=np.float32,
                    )
                fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
            return {
                "rgb": rgb,
                "depth_m": depth,
                "intrinsics": (fx, fy, cx, cy),
                "cam2base_cv": c2b,
            }

        ext_pos_w, ext_quat_w = cam_mgr.cameras_xform[0][
            names.index(ROBODOJO_EXT_CAM_NAME)
        ].get_world_pose()
        ext_c2b = robodojo_cam_gl_to_base_cv(
            _np64(ext_pos_w), _np64(ext_quat_w), rp_w, rq_w
        )
        return _frame(ROBODOJO_EXT_CAM_NAME, ext_c2b), _frame(
            ROBODOJO_WRIST_CAM_NAME, compute_robodojo_wrist_cam2base_cv(p_bl, r_bl)
        )

    def step_d18_tcp(
        self,
        p_tcp_base: np.ndarray,
        r_d18_base: np.ndarray,
        grip_closedness: float,
        *,
        decimation: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Track target D18 TCP pose + gripper closedness via single-solve ramped DLS IK."""
        import torch
        from isaaclab.utils.math import (
            compute_pose_error,
            matrix_from_quat,
            quat_inv,
            subtract_frame_transforms,
        )

        p_bl, r_bl = d18_tcp_to_robodojo_base_link(p_tcp_base, r_d18_base)
        n_sub = max(1, int(decimation) if decimation is not None else self.decimation)
        n_ramp = max(1, int(math.floor(n_sub * 0.8))) if n_sub > 1 else 1
        phys_dt = float(
            getattr(getattr(self.env, "sim", None), "physics_dt", 0.004) or 0.004
        )
        dt_ramp = float(n_ramp) * phys_dt
        if self._prev_bl_target is None:
            prev_p_bl, prev_r_bl = self.get_base_link_pose_base()
        else:
            prev_p_bl, prev_r_bl = self._prev_bl_target

        rotvec_delta = Rotation.from_matrix(r_bl @ prev_r_bl.T).as_rotvec()
        v_lin = _clip_vec_norm((p_bl - prev_p_bl) / dt_ramp, ROBODOJO_MAX_LIN_VEL_MPS)
        v_ang = _clip_vec_norm(rotvec_delta / dt_ramp, ROBODOJO_MAX_ANG_VEL_RADPS)
        v_ee_b = torch.tensor(
            [[v_lin[0], v_lin[1], v_lin[2], v_ang[0], v_ang[1], v_ang[2]]],
            dtype=torch.float32,
            device=self._ik_device,
        )
        self._prev_bl_target = (p_bl.copy(), r_bl.copy())

        # Precompute ramped substep poses (80% ramp, 20% settle at final target with q_vel=0).
        ramp_targets: list[tuple[Any, Any]] = []
        for idx in range(n_ramp):
            alpha = float(idx + 1) / float(n_ramp)
            p_sub = (1.0 - alpha) * prev_p_bl + alpha * p_bl
            r_sub = (
                r_bl
                if idx == n_ramp - 1
                else Rotation.from_rotvec(alpha * rotvec_delta).as_matrix() @ prev_r_bl
            )
            q_xyzw = Rotation.from_matrix(r_sub).as_quat()
            p_t = torch.tensor(
                [[p_sub[0], p_sub[1], p_sub[2]]],
                dtype=torch.float32,
                device=self._ik_device,
            )
            q_t = torch.tensor(
                [[q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]],
                dtype=torch.float32,
                device=self._ik_device,
            )
            ramp_targets.append((p_t, q_t))
        final_p_t, final_q_t = ramp_targets[-1]

        grip_t = torch.tensor(
            [[grip_closedness_to_finger_joint_rad(grip_closedness)]],
            dtype=torch.float32,
            device=self._ik_device,
        )
        art = self._robot_art
        limits = art.data.soft_joint_pos_limits[:, self._arm_joint_ids, :]
        vel_limits = art.data.soft_joint_vel_limits[:, self._arm_joint_ids]
        if self._eye6 is None or str(self._eye6.device) != self._ik_device:
            self._eye6 = torch.eye(
                6, dtype=torch.float32, device=self._ik_device
            ).unsqueeze(0)
        if (
            self._zero_vel is None
            or str(self._zero_vel.device) != self._ik_device
            or self._zero_vel.shape[-1] != len(self._arm_joint_ids)
        ):
            self._zero_vel = torch.zeros(
                (1, len(self._arm_joint_ids)),
                dtype=torch.float32,
                device=self._ik_device,
            )
        eye6 = self._eye6
        zero_vel = self._zero_vel
        lam2 = float(self.dls_lambda) ** 2

        for sub_idx in range(n_sub):
            rp, rq = art.data.root_pos_w, art.data.root_quat_w
            ee_p, ee_q = subtract_frame_transforms(
                rp,
                rq,
                art.data.body_pos_w[:, self._base_link_idx],
                art.data.body_quat_w[:, self._base_link_idx],
            )
            jac_w = art.root_physx_view.get_jacobians()[
                :, self._jacobi_body_idx, :, self._jacobi_joint_ids
            ]
            rot_w2b = matrix_from_quat(quat_inv(rq))
            jac_b = jac_w.clone()
            jac_b[:, :3, :] = torch.bmm(rot_w2b, jac_w[:, :3, :])
            jac_b[:, 3:, :] = torch.bmm(rot_w2b, jac_w[:, 3:, :])
            tgt_p, tgt_q = (
                ramp_targets[sub_idx] if sub_idx < n_ramp else (final_p_t, final_q_t)
            )
            pos_err, rot_err = compute_pose_error(
                ee_p, ee_q, tgt_p, tgt_q, rot_error_type="axis_angle"
            )
            pose_err = torch.cat((pos_err, rot_err), dim=-1)
            jjt = torch.bmm(jac_b, jac_b.transpose(1, 2)) + lam2 * eye6
            if sub_idx < n_ramp:
                rhs = torch.stack((pose_err, v_ee_b), dim=-1)
                sol = torch.bmm(jac_b.transpose(1, 2), torch.linalg.solve(jjt, rhs))
                delta_q = sol[:, :, 0]
                q_vel = sol[:, :, 1]
            else:
                delta_q = torch.bmm(
                    jac_b.transpose(1, 2),
                    torch.linalg.solve(jjt, pose_err.unsqueeze(-1)),
                ).squeeze(-1)
                q_vel = zero_vel
            q_des = art.data.joint_pos[:, self._arm_joint_ids] + delta_q
            art.set_joint_position_target(
                torch.clamp(q_des, min=limits[..., 0], max=limits[..., 1]),
                joint_ids=self._arm_joint_ids,
            )
            art.set_joint_velocity_target(
                torch.clamp(q_vel, min=-vel_limits, max=vel_limits),
                joint_ids=self._arm_joint_ids,
            )
            art.set_joint_position_target(grip_t, joint_ids=self._gripper_joint_ids)
            self.env.sim_step(render=False)

        self.env.take_action_cnt[0] += 1
        self.env.reward_manager.step([0])
        return self.check_success(final=False)

    def check_success(self, *, final: bool = False) -> tuple[bool, dict[str, Any]]:
        """Return ``(strict_success, info_dict)`` with official and object-goal status.

        Intermediate steps use ``final=False`` so episode-end ``final_check_list`` /
        ``final_score_list`` entries are not evaluated or mutated prematurely.
        Pass ``final=True`` for episode-end verification.
        """
        rm = self.env.reward_manager
        if final:
            strict = bool(self.env.is_success(env_idx=0))
        else:
            get_reward = getattr(rm, "get_reward", None)
            if callable(get_reward):
                try:
                    reward_list = get_reward(final_check=False)
                    strict = bool(float(reward_list[0]) > 1.0 - 1e-3)
                except TypeError:
                    strict = bool(self.env.is_success(env_idx=0))
            else:
                strict = bool(self.env.is_success(env_idx=0))
        prog = rm.evaluate_object_goal_progress(env_idx=0)
        return strict, {
            "strict_success": strict,
            "object_goal_satisfied": bool(strict or prog["object_goal_satisfied"]),
            "requires_homing": bool(prog["requires_homing"]),
            "pending_checks": list(prog["pending_checks"]),
            "process_score": float(prog["process_score"]),
            "steps": int(self.env.take_action_cnt[0]),
        }

    def close(self) -> None:
        """Detach Replicator annotators and cleanly close RoboDojo env and Isaac Sim app."""
        if self._closed:
            return
        self._closed = True
        try:
            cap = getattr(self.env, "capture_manager", None)
            if cap is not None:
                for cam in getattr(cap, "tiled_cameras", []):
                    for ann in getattr(cam, "_annotators", {}).values():
                        ann.detach([cam._render_product_path])
                    if hasattr(cam, "_annotators"):
                        cam._annotators.clear()
            if self.env is not None:
                self.env.close()
        finally:
            self.env = None
            self._ik_controller = None
            self._eye6 = None
            self._zero_vel = None
            if self._sim_app is not None:
                try:
                    import omni.replicator.core as rep
                    from omni.syntheticdata import SyntheticData

                    SyntheticData.Get().reset(usd=False)
                    rep.orchestrator.set_capture_on_play(False)
                    rep.orchestrator.stop()
                    rep.orchestrator.wait_until_complete()
                except Exception:
                    pass
                try:
                    self._sim_app.close()
                finally:
                    self._sim_app = None
            self._app_launcher = None
