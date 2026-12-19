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

"""Unit tests for RoboDojo FR3+Robotiq adapter math and isolated fork pitfall fixes."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.robodojo_env import (
    DEFAULT_ROBODOJO_ROOT,
    ROBODOJO_EEF_OFFSET_ROT,
    ROBODOJO_FINGER_JOINT_MAX_RAD,
    ROBODOJO_MAX_OPEN_WIDTH_M,
    ROBODOJO_TCP_OFFSET_BASE_LINK,
    ROBODOJO_WRIST_CAM_POS_BASE_LINK,
    ROBODOJO_WRIST_CAM_QUAT_GL_WXYZ,
    compute_robodojo_gripper_width_m,
    compute_robodojo_wrist_cam2base_cv,
    d18_tcp_to_robodojo_base_link,
    grip_closedness_to_finger_joint_rad,
    resolve_active_gpu_idx,
    robodojo_base_link_to_d18_tcp,
    robodojo_cam_gl_to_base_cv,
)


def _rot_to_wxyz(rot: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(rot).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def test_cam_gl_to_base_cv_matches_table_viewing_geometry() -> None:
    """Tilted OpenGL cam_head over rotated FR3 base yields OpenCV +Z onto table."""
    base_pos_w = np.array([0.0, -0.50, 0.765], dtype=np.float64)
    # +90 deg around world +Z: robot +X -> world +Y, robot +Y -> world -X.
    base_quat_wxyz = np.array(
        [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64
    )

    cam_pos_w = np.array([0.0, -0.50, 1.55], dtype=np.float64)
    r_cam_gl = Rotation.from_euler("XYZ", [32.0, 0.0, 0.0], degrees=True).as_matrix()
    cam_quat_gl = _rot_to_wxyz(r_cam_gl)

    c2b = robodojo_cam_gl_to_base_cv(cam_pos_w, cam_quat_gl, base_pos_w, base_quat_wxyz)
    assert c2b.shape == (4, 4)
    np.testing.assert_allclose(c2b[:3, :3].T @ c2b[:3, :3], np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(c2b[:3, :3]), 1.0, atol=1e-12)

    # Camera is directly above base at dz = 1.55 - 0.765 = 0.785 m.
    np.testing.assert_allclose(c2b[:3, 3], [0.0, 0.0, 0.785], atol=1e-10)
    # Optical axis (+Z_cv) points forward along robot +X and down along robot -Z.
    z_axis_base = c2b[:3, 2]
    assert z_axis_base[0] > 0.5
    assert abs(z_axis_base[1]) < 1e-10
    assert z_axis_base[2] < -0.8
    # Image +X (right) points along world +X == robot -Y.
    np.testing.assert_allclose(c2b[:3, 0], [0.0, -1.0, 0.0], atol=1e-10)


def test_wrist_cam2base_cv_matches_world_gl_conversion() -> None:
    """Analytical wrist cam2base_cv agrees with world-frame GL->CV conversion."""
    rng = np.random.default_rng(7)
    base_pos_w = np.array([0.0, -0.50, 0.765], dtype=np.float64)
    r_base_w = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    base_quat_w = _rot_to_wxyz(r_base_w)

    p_bl_b = np.array([0.42, -0.08, 0.25], dtype=np.float64)
    r_bl_b = Rotation.random(random_state=rng).as_matrix()

    c2b_analytic = compute_robodojo_wrist_cam2base_cv(p_bl_b, r_bl_b)

    # Compose equivalent world pose of the wrist camera in OpenGL convention.
    p_bl_w = base_pos_w + r_base_w @ p_bl_b
    r_bl_w = r_base_w @ r_bl_b
    q_m = ROBODOJO_WRIST_CAM_QUAT_GL_WXYZ
    r_mount_gl = Rotation.from_quat([q_m[1], q_m[2], q_m[3], q_m[0]]).as_matrix()
    cam_pos_w = p_bl_w + r_bl_w @ ROBODOJO_WRIST_CAM_POS_BASE_LINK
    cam_quat_gl_w = _rot_to_wxyz(r_bl_w @ r_mount_gl)

    c2b_world = robodojo_cam_gl_to_base_cv(
        cam_pos_w, cam_quat_gl_w, base_pos_w, base_quat_w
    )
    np.testing.assert_allclose(c2b_analytic, c2b_world, atol=1e-12)


def test_d18_tcp_base_link_roundtrip_and_axis_mapping() -> None:
    """base_link <-> D18 TCP conversion is an exact SE(3) inverse with +0.1445 m offset."""
    np.testing.assert_allclose(ROBODOJO_TCP_OFFSET_BASE_LINK, [0.1445, 0.0, 0.0])
    # Identity base_link: +x_bl is TCP approach (+z_d18).
    p_tcp, r_d18 = robodojo_base_link_to_d18_tcp(np.zeros(3), np.eye(3))
    np.testing.assert_allclose(p_tcp, ROBODOJO_TCP_OFFSET_BASE_LINK, atol=1e-12)
    np.testing.assert_allclose(r_d18, ROBODOJO_EEF_OFFSET_ROT, atol=1e-12)
    np.testing.assert_allclose(r_d18[:, 2], [1.0, 0.0, 0.0], atol=1e-12)

    rng = np.random.default_rng(19)
    for _ in range(10):
        p_bl = rng.uniform(-0.5, 0.5, size=3)
        r_bl = Rotation.random(random_state=rng).as_matrix()
        p_t, r_t = robodojo_base_link_to_d18_tcp(p_bl, r_bl)
        p_rec, r_rec = d18_tcp_to_robodojo_base_link(p_t, r_t)
        np.testing.assert_allclose(p_rec, p_bl, atol=1e-12)
        np.testing.assert_allclose(r_rec, r_bl, atol=1e-12)


def test_gripper_width_and_closedness_mapping() -> None:
    """Robotiq jaw opening width and finger_joint closedness saturate cleanly."""
    assert compute_robodojo_gripper_width_m(np.zeros(3), np.zeros(3)) == pytest.approx(
        ROBODOJO_MAX_OPEN_WIDTH_M
    )
    assert compute_robodojo_gripper_width_m(
        np.array([0.0, 0.0, 0.0]), np.array([0.03, 0.04, 0.0])
    ) == pytest.approx(ROBODOJO_MAX_OPEN_WIDTH_M - 0.05)
    assert (
        compute_robodojo_gripper_width_m(
            np.array([0.0, 0.0, 0.0]), np.array([0.20, 0.0, 0.0])
        )
        == 0.0
    )

    assert grip_closedness_to_finger_joint_rad(0.0) == 0.0
    assert grip_closedness_to_finger_joint_rad(0.49) == 0.0
    assert grip_closedness_to_finger_joint_rad(0.5) == pytest.approx(
        ROBODOJO_FINGER_JOINT_MAX_RAD
    )
    assert grip_closedness_to_finger_joint_rad(0.85) == pytest.approx(
        ROBODOJO_FINGER_JOINT_MAX_RAD
    )
    assert grip_closedness_to_finger_joint_rad(1.0) == pytest.approx(
        ROBODOJO_FINGER_JOINT_MAX_RAD
    )
    assert grip_closedness_to_finger_joint_rad(-0.5) == 0.0
    assert grip_closedness_to_finger_joint_rad(2.0) == pytest.approx(
        ROBODOJO_FINGER_JOINT_MAX_RAD
    )


def test_resolve_active_gpu_idx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit GPU overrides env var; CUDA_VISIBLE_DEVICES falls back to 0."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    assert resolve_active_gpu_idx(0) == 0
    assert resolve_active_gpu_idx(None) == 3
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_active_gpu_idx(None) == 0


def test_fork_pitfalls_static_and_pure_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify isolated fork configs and pure-Python pitfall fixes without Isaac Sim."""
    fork_root = DEFAULT_ROBODOJO_ROOT
    assert fork_root.is_dir(), f"Missing fork directory {fork_root}"

    # Pitfall 1: default.yml & conveyor.yml must not spawn camera_stand.
    for scene_name in ("default.yml", "conveyor.yml"):
        text = (fork_root / "env_cfg" / "scene" / scene_name).read_text(
            encoding="utf-8"
        )
        assert "camera_stand" not in text

    # Pitfall 2: 1-DOF finger_joint & single-arm restore_name + FrankaRobotiq config.
    monkeypatch.setenv("ROBODOJO_ROOT", str(fork_root))
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "/mnt/public/models/robodojo")
    monkeypatch.syspath_prepend(str(fork_root))

    from env.robot_manager.control_manager import MetaControl
    from env.robot_manager.robot_class.franka_robotiq import FrankaRobotiq
    from env_cfg.camera.template import DROID_WRIST, GEMINI_345LG, THIRD_VIEW

    fr = FrankaRobotiq({"robot_type": "arm", "robot_name": "franka_robotiq"})
    assert fr.gripper_joints_name == ["finger_joint"]
    assert fr.gripper_move["sign"] == -1.0
    assert fr.gripper_move["mimic"] is None

    # Mock minimal RobotManager to test 1-DOF MetaControl.get_action.
    fr.arm_name = "arm"
    fr.gripper_name = "ee"
    stub_rm = SimpleNamespace(
        get_robot_obs_name=lambda: ["arm_joint_state", "ee_joint_state"],
        restore_name=lambda n: n[:-12] if n.endswith("_joint_state") else n,
        get_robot_by_gripper_name=lambda n: fr if n == "ee" else None,
        get_end_effector_real_val=lambda robot, env_idx_list: {0: np.array([0.0])},
    )
    mc = MetaControl(
        {
            "arm_joint_state": {"position": [0.0] * 7},
            "ee_joint_state": {"position": [0.1]},
        }
    )
    act = mc.get_action(stub_rm, env_idx=0)
    assert len(act["ee_joint_state"]["position"]) == 1
    assert act["ee_joint_state"]["position"][0] == pytest.approx(0.1)

    # Pitfall 3: sign == -1 openness formula in func_parser.py.
    fp_src = (fork_root / "env" / "reward_manager" / "func_parser.py").read_text(
        encoding="utf-8"
    )
    assert 'robot.gripper_move.get("sign", 1) == 1' in fp_src
    assert "(scale[1] - open_val) / (scale[1] - scale[0])" in fp_src

    # Pitfall 4: SeedManager layout_config_name decouples Eval_Layout lookup.
    from env.seed_manager.seed_manager import SeedManager

    sm = SeedManager(
        {
            "num_envs": 1,
            "task_name": "general_pickup",
            "config_name": "single_franka_robotiq",
            "layout_config_name": "arx_x5",
            "seed": 0,
        }
    )
    assert sm.layout_config_name == "arx_x5"
    if Path(
        "/mnt/public/models/robodojo/Assets/Eval_Layout/RoboDojo/arx_x5/0"
    ).is_dir():
        sm.init_eval()
        assert len(sm.seed_list) > 0

    # Pitfall 5: Exact fy = height * focal_length / vertical_aperture (square & non-square).
    for tmpl, expect_square in (
        (THIRD_VIEW, True),
        (DROID_WRIST, True),
        (GEMINI_345LG, False),
    ):
        w, h = tmpl["resolution"]
        fx = w * tmpl["focal_length"] / tmpl["horizontal_aperture"]
        fy = h * tmpl["focal_length"] / tmpl["vertical_aperture"]
        if expect_square:
            assert fx == pytest.approx(fy, rel=1e-6)
        else:
            assert not math.isclose(fx, fy, rel_tol=1e-3)

    # Pitfall 6: process_config preserves single_franka_robotiq override.
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config

    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(str(fork_root / "env_cfg" / "sim" / "sim_config.yml")),
            "scene": load_yaml(str(fork_root / "env_cfg" / "scene" / "default.yml")),
            "camera": load_yaml(
                str(fork_root / "env_cfg" / "camera" / "franka_robotiq_camera.yml")
            ),
            "robot": load_yaml(
                str(fork_root / "env_cfg" / "robot" / "single_franka_robotiq.yml")
            ),
            "preserve_robot": True,
            "preserve_camera": True,
        }
    )
    env_cfg, _ = process_config(
        env_cfg, task_name="general_pickup", preserve_robot=True
    )
    assert len(env_cfg.robot.robots) == 1
    assert env_cfg.robot.robots[0]["robot_name"] == "franka_robotiq"


def test_fork_reward_manager_gripper_sign_and_object_goal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test live Func_Parser.is_all_gripper_open (sign=-1/+1) and non-homing progress."""
    pytest.importorskip("shapely")
    fork_root = DEFAULT_ROBODOJO_ROOT
    monkeypatch.setenv("ROBODOJO_ROOT", str(fork_root))
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "/mnt/public/models/robodojo")
    monkeypatch.syspath_prepend(str(fork_root))

    from env.reward_manager.reward_manager import RewardManager

    rm = RewardManager(num_envs=1)
    # Pitfall 3 live test: Robotiq sign=-1 (0.0=open, pi/4=closed).
    robotiq = SimpleNamespace(
        type="target",
        gripper_scale=[0.0, math.pi / 4.0],
        gripper_move={"sign": -1.0, "mimic": None},
    )
    current_val = [0.0]
    rm.func_parser.robot_manager = SimpleNamespace(
        robot_list=[robotiq],
        get_end_effector_real_val=lambda robot, env_idx_list: {
            0: np.array(current_val)
        },
    )
    assert (
        rm.func_parser.is_all_gripper_open({"env_idx": 0, "open_threshold": 0.7}) == 1.0
    )
    current_val[0] = math.pi / 4.0
    assert (
        rm.func_parser.is_all_gripper_open({"env_idx": 0, "open_threshold": 0.7}) == 0.0
    )

    # Pitfall 7 live test: evaluate_object_goal_progress isolates object goal from homing.
    rm.func_parser._check_env_success = lambda env_idx: True
    rm.func_parser.is_lift = lambda args: 1.0
    rm.func_parser.all_robot_back_to_origin = lambda args: 0.0
    rm.check(
        [rm.is_lift(label="target", z_threshold=0.1), rm.all_robot_back_to_origin()]
    )
    progress = rm.evaluate_object_goal_progress(env_idx=0)
    assert progress["object_goal_satisfied"] is True
    assert progress["requires_homing"] is True
    assert len(rm.check_list[0]) == 1  # non-mutating
    assert rm.get_reward(final_check=True)[0] == 0.0


def test_robodojo_task_intent_and_evaluator_rejection() -> None:
    """Verify task intent mapping and strict zero-oracle guards in run_robodojo_episode."""
    from evaluations.cross_sim import eval_three_module_closed_loop as ev
    from evaluations.cross_sim import robodojo_env

    assert robodojo_env.infer_robodojo_task_intent("general_pickup") == "pick_d16"
    assert robodojo_env.infer_robodojo_task_intent("stack_blocks") == "stacking_blocks"
    assert robodojo_env.infer_robodojo_task_intent("push_T") == "push_to_target"
    assert (
        robodojo_env.infer_robodojo_task_intent("put_bottles_into_dustbin")
        == "pnp_general"
    )

    cfg = ev.ThreeModuleEvalConfig(
        env="robodojo",
        suite="general_pickup",
        task_suite="general_pickup",
        geo_source="geo_expert",
        vlm_source="oracle_mask",
        action_source="geo_action",
    )
    bundle = SimpleNamespace(cfg=cfg)
    with pytest.raises(ValueError, match="vllm"):
        ev.run_robodojo_episode(0, SimpleNamespace(), bundle)  # type: ignore[arg-type]


def test_robodojo_mocked_multi_res_resize_and_closed_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify capture_views resizes 480x640 ext + 360x640 wrist to shared HW and runs run_robodojo_episode."""
    from unittest import mock

    import torch

    from evaluations.cross_sim import eval_three_module_closed_loop as ev
    from evaluations.cross_sim import robodojo_env
    from evaluations.cross_sim import vlm_scaling_probe as vsp
    from rlinf.models.embodiment.geo_action import (
        V2_STATE_DIM,
        GeoActionConfig,
        GeoActionPolicy,
    )
    from rlinf.models.embodiment.geo_expert import VoxelGrid, get_normal_codebook

    # 1) Direct test of capture_views() resizing 480x640 cam_head and 360x640 cam_wrist to (360, 640).
    sess = robodojo_env.RoboDojoFR3Session("general_pickup", target_hw=(360, 640))
    sess._base_link_idx = 0
    sess._left_finger_idx = 1
    sess._right_finger_idx = 2
    sess._robot_art = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=np.array([[0.0, -0.5, 0.765]]),
            root_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]]),
            body_pos_w=np.array(
                [[[0.3, -0.5, 1.0], [0.3, -0.5, 1.0], [0.3, -0.5, 1.0]]]
            ),
            body_quat_w=np.array(
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]
            ),
        )
    )
    k_head = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    k_wri = np.array([[333.3, 0.0, 320.0], [0.0, 333.3, 180.0], [0.0, 0.0, 1.0]])
    call_order: list[str] = []

    def _mock_render() -> None:
        call_order.append("render")

    def _mock_get_obs(env_idx: int = 0) -> dict[str, object]:
        call_order.append("get_obs")
        return {
            "vision": {
                "cam_head": {
                    "color": np.full((480, 640, 4), 120, dtype=np.uint8),
                    "depth": np.full((480, 640), 0.9, dtype=np.float32),
                    "intrinsic_matrix": k_head,
                },
                "cam_wrist": {
                    "color": np.full((360, 640, 4), 100, dtype=np.uint8),
                    "depth": np.full((360, 640), 0.4, dtype=np.float32),
                    "intrinsic_matrix": k_wri,
                },
            }
        }

    sess.env = SimpleNamespace(
        render=_mock_render,
        get_obs=_mock_get_obs,
        camera_manager=SimpleNamespace(
            camera_names=[["cam_head", "cam_wrist"]],
            cameras_xform=[
                [
                    SimpleNamespace(
                        get_world_pose=lambda: (
                            np.array([0.0, 0.5, 1.4]),
                            np.array([1.0, 0.0, 0.0, 0.0]),
                        )
                    ),
                    SimpleNamespace(
                        get_world_pose=lambda: (
                            np.array([0.3, -0.5, 1.0]),
                            np.array([1.0, 0.0, 0.0, 0.0]),
                        )
                    ),
                ]
            ],
        ),
    )
    ext_f, wri_f = sess.capture_views(need_depth=True)
    assert call_order == ["render", "get_obs"]
    assert ext_f["rgb"].shape == (360, 640, 3)
    assert wri_f["rgb"].shape == (360, 640, 3)
    assert ext_f["depth_m"].shape == (360, 640)
    assert ext_f["intrinsics"] == pytest.approx((400.0, 300.0, 320.0, 180.0), rel=1e-6)

    # 2) Mocked end-to-end run_robodojo_episode with exec_horizon=4 verifying 15 Hz intermediate reads.
    from examples.sft.train_geo_action import WeightEma, save_geo_action_checkpoint

    cfg_pol = GeoActionConfig(
        dim=32,
        heads=4,
        num_anchors=8,
        knn_k=4,
        point_layers=1,
        scene_fusion_layers=1,
        dec_layers=1,
        state_dim=V2_STATE_DIM,
        num_rays=16,
        ablate_zero_contact_mode=True,
        ablate_zero_unc=True,
    )
    policy = GeoActionPolicy(cfg_pol)
    with torch.no_grad():
        policy.action_out_proj.weight.zero_()
        policy.action_out_proj.bias.copy_(
            torch.tensor([0.005, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5])
        )
    ckpt_dir = save_geo_action_checkpoint(
        tmp_path / "geo_action_v2",
        1000,
        policy,
        cfg_pol,
        ema=WeightEma(policy, decay=0.99),
        phase=2,
    )

    ee_reads = [0]
    step_calls = [0]

    class _FakeSession:
        prompt = "Pick up the mint green scissors by 10 cm."
        max_episode_steps = 8

        def reset_episode(self, seed: int) -> dict[str, object]:
            return {"prompt": self.prompt, "seed": seed}

        def get_d18_ee_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
            ee_reads[0] += 1
            return np.array([0.45, 0.0, 0.25]), np.diag([1.0, -1.0, -1.0])

        def get_gripper_width_m(self) -> float:
            return 0.0831

        def capture_views(
            self, need_depth: bool = False
        ) -> tuple[dict[str, object], dict[str, object]]:
            del need_depth
            return ext_f, wri_f

        def step_d18_tcp(
            self, p: np.ndarray, r: np.ndarray, g: float
        ) -> tuple[bool, dict[str, object]]:
            del p, r, g
            step_calls[0] += 1
            return False, {
                "strict_success": False,
                "object_goal_satisfied": True,
                "requires_homing": False,
                "pending_checks": [],
                "process_score": 1.0,
                "steps": step_calls[0],
            }

        def check_success(
            self, *, final: bool = False
        ) -> tuple[bool, dict[str, object]]:
            del final
            return True, {
                "strict_success": True,
                "object_goal_satisfied": True,
                "requires_homing": False,
                "pending_checks": [],
                "process_score": 1.0,
                "steps": step_calls[0],
            }

    grid = VoxelGrid(origin=(-0.16, -0.16, -0.04), voxel_size=0.005, dims=(64, 64, 64))
    fake_geo = SimpleNamespace(
        global_step=8000,
        predict_firewall=lambda *a, **kw: ev.GeoFirewallOutput(
            occ_grid=np.zeros((64, 64, 64), dtype=np.uint8),
            semantic_label=np.zeros((64, 64, 64), dtype=np.uint8),
            points=np.zeros((32, 12), dtype=np.float32),
            valid_mask=np.zeros((32,), dtype=bool),
            grid=grid,
            latency_ms=5.0,
            n_active_surfels=0,
            n_dest_surfels=0,
        ),
    )
    cfg_ok = ev.ThreeModuleEvalConfig(
        env="robodojo",
        suite="general_pickup",
        task_suite="general_pickup",
        geo_source="geo_expert",
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:18904/v1",
        vlm_model="Qwen3.8-27B",
        vlm_protocol="dual_view",
        vlm_trigger="initial_only",
        action_source="geo_action",
        geo_action_ckpt=ckpt_dir,
        exec_horizon=4,
        ode_steps=2,
        max_points=32,
        max_steps=4,
        precision="fp32",
        device="cpu",
    )
    bundle_ok = ev.ThreeModuleBundle(
        cfg=cfg_ok,
        vlm=ev.VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:18904/v1",
            vlm_model="Qwen3.8-27B",
            protocol="dual_view",
        ),
        geo_expert=fake_geo,  # type: ignore[arg-type]
        geo_action=ev.GeoActionRunner(ckpt_dir, device="cpu", precision="fp32"),
        grid=grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )
    with mock.patch.object(
        vsp,
        "_post_chat",
        return_value=(
            '{"external": {"bbox_2d": [200, 200, 400, 400]}, "wrist": {"bbox_2d": [200, 200, 400, 400]}}',
            5.0,
            None,
        ),
    ):
        rec = ev.run_robodojo_episode(0, _FakeSession(), bundle_ok)  # type: ignore[arg-type]
    assert rec["metrics"]["strict_success"] is True, rec["metrics"]
    assert step_calls[0] == 4
    # 1 initial read + 1 chunk anchor read + 3 intermediate step_obs_buf reads = 5
    assert ee_reads[0] >= 5


def test_target_telemetry_list_pre_state_and_nested_check_list() -> None:
    """Target telemetry handles list[dict] pre_state, nested check_list, and OBB offset."""
    from evaluations.cross_sim import robodojo_env

    sess = robodojo_env.RoboDojoFR3Session("custom_task", target_hw=None)
    sess._robot_art = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=np.array([[0.0, -0.5, 0.765]]),
            root_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]]),
        )
    )
    # Local OBB centered at (0.0, 0.0, +0.05) to simulate bottom-origin mesh offset.
    local_verts = np.array([[-0.02, -0.02, 0.02], [0.02, 0.02, 0.08]], dtype=np.float64)
    lm = SimpleNamespace(
        get_instance_name=lambda env_idx=0, label=None: (
            "corkscrew_0" if label == "obj_a" else None
        ),
        get_instance_bbox_vertices=lambda inst_name, env_idx=0: local_verts,
        get_instance_pose=lambda env_idx=0, inst_name=None, relative=True: (
            (np.array([0.4, 0.0, 0.85]), np.array([1.0, 0.0, 0.0, 0.0]))
            if relative
            else (np.array([0.4, -0.5, 0.85]), np.array([1.0, 0.0, 0.0, 0.0]))
        ),
    )
    sess.env = SimpleNamespace(
        scene_manager=SimpleNamespace(layout_manager=lm),
        reward_manager=SimpleNamespace(
            check_list=[[("is_lift", {"label_A": "obj_a"})]],
            final_check_list=[[]],
            func_parser=SimpleNamespace(
                pre_state=[{"corkscrew_0": {"pose": [0.4, 0.0, 0.77, 1, 0, 0, 0]}}]
            ),
        ),
    )
    sess._cache_target_telemetry_metadata()
    tel = sess.get_target_telemetry()
    assert tel["target_inst"] == "corkscrew_0"
    assert tel["obj_lift_cm"] == pytest.approx(8.0, abs=1e-6)
    # World OBB center = (0.4, -0.5, 0.90) -> base = (0.4, 0.0, 0.135)
    np.testing.assert_allclose(tel["obj_center_base"], [0.4, 0.0, 0.135], atol=1e-9)


def test_robodojo_check_success_non_destructive_and_final() -> None:
    """check_success(final=False) avoids final_check=True; final=True delegates to is_success."""
    from evaluations.cross_sim import robodojo_env

    sess = robodojo_env.RoboDojoFR3Session("general_pickup")
    calls: list[tuple[str, bool]] = []

    def _get_reward(*, final_check: bool = True) -> list[float]:
        calls.append(("get_reward", final_check))
        return [1.0 if final_check else 0.0]

    def _is_success(*, env_idx: int = 0) -> bool:
        del env_idx
        calls.append(("is_success", True))
        return True

    sess.env = SimpleNamespace(
        is_success=_is_success,
        take_action_cnt=[12],
        reward_manager=SimpleNamespace(
            get_reward=_get_reward,
            evaluate_object_goal_progress=lambda env_idx=0: {
                "object_goal_satisfied": False,
                "requires_homing": False,
                "pending_checks": ["final_only"],
                "process_score": 0.5,
            },
        ),
    )

    ok_mid, info_mid = sess.check_success()
    assert ok_mid is False
    assert info_mid["strict_success"] is False
    assert info_mid["steps"] == 12
    assert calls == [("get_reward", False)]

    ok_fin, info_fin = sess.check_success(final=True)
    assert ok_fin is True
    assert info_fin["strict_success"] is True
    assert calls == [("get_reward", False), ("is_success", True)]


def test_robodojo_strip_depth_annotators_and_start_failure_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """enable_depth=False strips depth annotators and start() failure closes _sim_app."""
    import sys
    import types

    from omegaconf import OmegaConf

    from evaluations.cross_sim import robodojo_env

    env_cfg = OmegaConf.create(
        {
            "camera": {
                "annotator": {
                    "common": {
                        "enabled": True,
                        "rgb_capture": {"type": "rgb", "device": "cpu"},
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        },
                    },
                    "cam_head": {
                        "enabled": True,
                        "rgb_capture": {"type": "rgb", "device": "cpu"},
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        },
                    },
                }
            }
        }
    )
    robodojo_env._strip_depth_annotators(env_cfg)
    assert "rgb_capture" in env_cfg.camera.annotator.common
    assert "distance_to_image_plane_capture" not in env_cfg.camera.annotator.common
    assert "rgb_capture" in env_cfg.camera.annotator.cam_head
    assert "distance_to_image_plane_capture" not in env_cfg.camera.annotator.cam_head

    closed = [False]

    class _FakeApp:
        def close(self) -> None:
            closed[0] = True

    class _FakeLauncher:
        def __init__(self, **_kw: object) -> None:
            self.app = _FakeApp()

    fake_isaaclab = types.ModuleType("isaaclab")
    fake_app_mod = types.SimpleNamespace(AppLauncher=_FakeLauncher)
    fake_collect_mod = types.SimpleNamespace(
        create_collect_env=lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError("boom_create")
        )
    )
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app_mod)
    monkeypatch.setitem(sys.modules, "src.collect_client.collect_env", fake_collect_mod)

    sess = robodojo_env.RoboDojoFR3Session("general_pickup", enable_depth=False)
    with pytest.raises(RuntimeError, match="boom_create"):
        sess.start()
    assert closed[0] is True
    assert sess._sim_app is None
    assert sess.env is None


def test_robodojo_reset_retry_preserves_seed_cleans_ghosts_and_reuses_ik(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry preserves Eval_Layout seed, cleans ghost colliders, and reuses IK controller."""
    import sys
    import types

    import torch

    from evaluations.cross_sim import robodojo_env

    class _FakeUnStableError(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "utils.cluttered_generator",
        types.SimpleNamespace(UnStableError=_FakeUnStableError),
    )

    ik_builds = [0]

    class _FakeIKCfg:
        def __init__(self, **kw: object) -> None:
            self.kw = kw

    class _FakeIK:
        def __init__(self, **kw: object) -> None:
            self.kw = kw
            ik_builds[0] += 1
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    monkeypatch.setitem(
        sys.modules,
        "isaaclab.controllers",
        types.SimpleNamespace(
            DifferentialIKController=_FakeIK,
            DifferentialIKControllerCfg=_FakeIKCfg,
        ),
    )

    vel_targets: list[torch.Tensor] = []
    pos_targets: list[torch.Tensor] = []
    eye6_ids: list[int] = []
    sim_steps = [0]
    reset_seeds: list[int] = []

    def _fake_reset(*, seed: int) -> None:
        if seed >= 55:
            raise ValueError(f"Seed {seed} not found in seed list.")
        reset_seeds.append(seed)
        if len(reset_seeds) == 1:
            raise _FakeUnStableError("unstable layout")

    jac = torch.zeros((1, 3, 6, 14), dtype=torch.float32)
    jac[0, 0, :6, 6:12] = torch.eye(6, dtype=torch.float32)
    joint_teleports = [0]
    stale_relocated = [0]
    geom_relocated = [0]
    stale_phys_disabled = [0]
    disabled_colliders: list[str] = []

    class _FakePrim:
        def __init__(
            self, path: str, *, has_collision: bool, children: list[_FakePrim] = ()
        ) -> None:
            self.path = path
            self.has_collision = has_collision
            self.children = list(children)

        def IsValid(self) -> bool:
            return True

        def HasAPI(self, api: object) -> bool:
            return api is _FakeCollisionAPI and self.has_collision

    class _FakeCollisionAPI:
        def __init__(self, prim: _FakePrim) -> None:
            self._prim = prim

        def CreateCollisionEnabledAttr(self) -> SimpleNamespace:
            return SimpleNamespace(
                Set=lambda val: disabled_colliders.append(f"{self._prim.path}:{val}")
            )

    def _prim_range(root: _FakePrim) -> list[_FakePrim]:
        out = [root]
        for ch in root.children:
            out.extend(_prim_range(ch))
        return out

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        types.SimpleNamespace(
            Usd=types.SimpleNamespace(PrimRange=_prim_range),
            UsdPhysics=types.SimpleNamespace(CollisionAPI=_FakeCollisionAPI),
        ),
    )

    prims_by_path = {
        "/World/env_0/stale_obj": _FakePrim(
            "/World/env_0/stale_obj",
            has_collision=False,
            children=[
                _FakePrim("/World/env_0/stale_obj/mesh_0", has_collision=True),
            ],
        ),
        "/World/env_0/geom_obj": _FakePrim(
            "/World/env_0/geom_obj",
            has_collision=False,
            children=[
                _FakePrim("/World/env_0/geom_obj/col_0", has_collision=True),
            ],
        ),
    }
    fake_stage = SimpleNamespace(GetPrimAtPath=lambda p: prims_by_path.get(p))

    class _FakeArt:
        body_names = ["base_link", "left_inner_finger", "right_inner_finger"]
        is_fixed_base = False
        data = SimpleNamespace(
            joint_pos=torch.zeros((1, 8), dtype=torch.float32),
            default_joint_pos=torch.zeros((1, 8), dtype=torch.float32),
            default_joint_vel=torch.zeros((1, 8), dtype=torch.float32),
            root_pos_w=torch.zeros((1, 3), dtype=torch.float32),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
            body_pos_w=torch.tensor(
                [[[0.3, 0.0, 0.3], [0.3, 0.0, 0.3], [0.3, 0.0, 0.3]]],
                dtype=torch.float32,
            ),
            body_quat_w=torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]],
                dtype=torch.float32,
            ),
            soft_joint_pos_limits=torch.tensor(
                [[[-3.0, 3.0]] * 8], dtype=torch.float32
            ),
            soft_joint_vel_limits=torch.full((1, 8), 10.0, dtype=torch.float32),
        )
        root_physx_view = SimpleNamespace(get_jacobians=lambda: jac)

        def set_joint_position_target(
            self, val: torch.Tensor, joint_ids: list[int] | None = None
        ) -> None:
            if joint_ids is not None and len(joint_ids) == 7:
                pos_targets.append(val.clone())

        def set_joint_velocity_target(
            self, val: torch.Tensor, joint_ids: list[int] | None = None
        ) -> None:
            if joint_ids is not None:
                vel_targets.append(val.clone())

        def write_joint_state_to_sim(
            self, pos: torch.Tensor, vel: torch.Tensor
        ) -> None:
            del pos, vel
            joint_teleports[0] += 1

    stale_obj = SimpleNamespace(
        relocate_offscreen=lambda: stale_relocated.__setitem__(
            0, stale_relocated[0] + 1
        ),
        _rigid_prim_view=SimpleNamespace(
            disable_rigid_body_physics=lambda: stale_phys_disabled.__setitem__(
                0, stale_phys_disabled[0] + 1
            )
        ),
        _prim_path="/World/env_0/stale_obj",
    )
    geom_obj = SimpleNamespace(
        relocate_offscreen=lambda: geom_relocated.__setitem__(0, geom_relocated[0] + 1),
        _prim_path="/World/env_0/geom_obj",
    )

    art = _FakeArt()
    robot_meta = SimpleNamespace(
        arm_joint_indices=list(range(7)), gripper_joint_indices=[7]
    )
    is_success_calls = [0]
    render_calls = [0]
    obs_mgr_calls = [0]

    def _obs_mgr_get_obs(env_idx_list: list[int]) -> dict[int, dict[str, object]]:
        obs_mgr_calls[0] += 1
        k_eye = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 180.0], [0.0, 0.0, 1.0]])
        return {
            env_idx_list[0]: {
                "vision": {
                    "cam_head": {
                        "color": np.full((360, 640, 3), 50, dtype=np.uint8),
                        "intrinsic_matrix": k_eye,
                    },
                    "cam_wrist": {
                        "color": np.full((360, 640, 3), 80, dtype=np.uint8),
                        "intrinsic_matrix": k_eye,
                    },
                }
            }
        }

    sess = robodojo_env.RoboDojoFR3Session(
        "general_pickup", decimation=5, enable_depth=False, max_reset_retries=3
    )
    sess.env = SimpleNamespace(
        reset=_fake_reset,
        sim=SimpleNamespace(physics_dt=0.004),
        sim_step=lambda render=False: sim_steps.__setitem__(0, sim_steps[0] + 1),
        render=lambda: render_calls.__setitem__(0, render_calls[0] + 1),
        get_obs=lambda env_idx=0: (_ for _ in ()).throw(
            AssertionError("Should use obs_manager directly")
        ),
        take_action_cnt=[0],
        is_success=lambda env_idx=0: is_success_calls.__setitem__(
            0, is_success_calls[0] + 1
        )
        or True,
        robot_manager=SimpleNamespace(robot_list=[robot_meta], robot_key=[art]),
        obs_manager=SimpleNamespace(
            instruction=["Pick cube"], get_obs=_obs_mgr_get_obs
        ),
        scene_manager=SimpleNamespace(
            layout_manager=SimpleNamespace(),
            device=torch.device("cpu"),
            stage=fake_stage,
            _rigid_and_dynamic_objects=[{"stale": stale_obj}],
            _geometry_objects=[{"geom": geom_obj}],
        ),
        camera_manager=SimpleNamespace(
            camera_names=[["cam_head", "cam_wrist"]],
            cameras_xform=[
                [
                    SimpleNamespace(
                        get_world_pose=lambda: (
                            np.array([0.0, 0.5, 1.4]),
                            np.array([1.0, 0.0, 0.0, 0.0]),
                        )
                    )
                ]
            ],
        ),
        reward_manager=SimpleNamespace(
            step=lambda env_ids: None,
            get_reward=lambda final_check=True: [0.0],
            evaluate_object_goal_progress=lambda env_idx=0: {
                "object_goal_satisfied": False,
                "requires_homing": False,
                "pending_checks": [],
                "process_score": 0.0,
            },
        ),
    )

    info1 = sess.reset_episode(10)
    assert reset_seeds == [10, 10]
    assert info1["seed"] == 10
    assert stale_relocated[0] == 2
    assert geom_relocated[0] == 2
    assert stale_phys_disabled[0] == 0  # must never trigger eDISABLE_SIMULATION
    assert disabled_colliders == [
        "/World/env_0/stale_obj/mesh_0:False",
        "/World/env_0/geom_obj/col_0:False",
        "/World/env_0/stale_obj/mesh_0:False",
        "/World/env_0/geom_obj/col_0:False",
    ]
    assert joint_teleports[0] == 2
    assert ik_builds[0] == 1
    sess.reset_episode(20)
    assert ik_builds[0] == 1  # DifferentialIKController reused across resets

    # CUDA scene_manager reuses rigid bodies across episodes -> only cleans geometry objects.
    sess.env.scene_manager.device = torch.device("cuda")
    disabled_colliders.clear()
    stale_before, geom_before = stale_relocated[0], geom_relocated[0]
    sess._cleanup_stale_scene_objects()
    assert stale_relocated[0] == stale_before
    assert geom_relocated[0] == geom_before + 1
    assert disabled_colliders == ["/World/env_0/geom_obj/col_0:False"]
    sess.env.scene_manager.device = torch.device("cpu")

    # Exhausting max_reset_retries re-raises UnStableError.
    orig_reset = sess.env.reset
    sess.env.reset = lambda *, seed: (_ for _ in ()).throw(
        _FakeUnStableError("persistent unstable")
    )
    with pytest.raises(_FakeUnStableError, match="persistent unstable"):
        sess.reset_episode(30)
    sess.env.reset = orig_reset

    # Direct obs_manager read renders once when need_depth=False (no double render/deepcopy).
    sess.capture_views(need_depth=False)
    assert render_calls[0] == 1
    assert obs_mgr_calls[0] == 1

    # Mock isaaclab.utils.math for step_d18_tcp single-solve ramped DLS verification.
    fake_math = types.SimpleNamespace(
        quat_inv=lambda q: q,
        matrix_from_quat=lambda q: torch.eye(3, dtype=torch.float32).unsqueeze(0),
        subtract_frame_transforms=lambda rp, rq, bp, bq: (bp - rp, bq),
        compute_pose_error=lambda t1, q1, t2, q2, rot_error_type="axis_angle": (
            t2 - t1,
            torch.zeros((1, 3), dtype=torch.float32),
        ),
    )
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", fake_math)

    # Command a large +1.0 m jump -> feedforward vel must be capped and final settle substep zeroed.
    p_tcp, r_d18 = robodojo_env.robodojo_base_link_to_d18_tcp(
        np.array([1.3, 0.0, 0.3]), np.eye(3)
    )
    eye6_ids.append(id(sess._eye6))
    done, _ = sess.step_d18_tcp(p_tcp, r_d18, 0.0, decimation=5)
    assert done is False
    assert is_success_calls[0] == 0  # non-destructive intermediate check
    assert sim_steps[0] == 5
    assert len(vel_targets) == 5
    # 80% of 5 = 4 ramp substeps (non-zero, capped at <= 0.6 m/s) + 1 settle substep (exact zero).
    for i in range(4):
        assert (
            0.1
            < float(torch.linalg.norm(vel_targets[i][0, :3]))
            <= (robodojo_env.ROBODOJO_MAX_LIN_VEL_MPS + 1e-4)
        )
    assert torch.allclose(vel_targets[4], torch.zeros_like(vel_targets[4]))
    assert id(sess._eye6) == eye6_ids[0]
