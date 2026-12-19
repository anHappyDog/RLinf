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

"""Unit tests for the RoboLab cross-sim adapter and evaluator integration."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import contract, robolab_env
from evaluations.cross_sim.eval_three_module_closed_loop import (
    GeoActionRunner,
    GeoExpertRunner,
    ThreeModuleBundle,
    ThreeModuleEvalConfig,
    VlmGrounder,
    VlmQueryOutcome,
    parse_args,
    run_evaluation,
    run_robolab_episode,
)
from examples.sft.train_3d_expert import save_checkpoint as save_geo_expert_checkpoint
from examples.sft.train_geo_action import WeightEma, save_geo_action_checkpoint
from rlinf.models.embodiment.geo_action import (
    V2_STATE_DIM,
    GeoActionConfig,
    GeoActionPolicy,
)
from rlinf.models.embodiment.geo_expert import (
    OCC_SURFACE as GEO_OCC_SURFACE,
)
from rlinf.models.embodiment.geo_expert import (
    GeoExpert,
    GeoExpertConfig,
    get_normal_codebook,
)

_TINY_DINOV2_CFG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2,
    "patch_size": 14,
    "image_size": 56,
}


def _tiny_geo_expert_ckpt(tmp_path: Path, step: int = 1000) -> Path:
    cfg = GeoExpertConfig(
        grid_origin=(-0.10, -0.10, 0.02),
        voxel_size=0.0125,
        grid_dims=(16, 16, 16),
        desc_channels=16,
        desc_groups=4,
        lateral_channels=(16, 32, 32),
        unet_channels=(16, 32, 64, 64),
        dinov2_config=dict(_TINY_DINOV2_CFG),
        freeze_dinov2=True,
    )
    torch.manual_seed(7)
    model = GeoExpert(cfg, load_pretrained=False)
    with torch.no_grad():
        model.unet.occ_head.bias[GEO_OCC_SURFACE] = 2.0
    return save_geo_expert_checkpoint(tmp_path / "geo_expert_run", step, model, cfg)


def _tiny_geo_action_v2_ckpt(tmp_path: Path, step: int = 2000) -> Path:
    cfg = GeoActionConfig(
        dim=64,
        heads=4,
        mlp_ratio=2.0,
        num_anchors=16,
        knn_k=8,
        point_layers=2,
        scene_fusion_layers=1,
        dec_layers=2,
        grid_out_size=(2, 2, 2),
        num_rays=16,
        state_dim=V2_STATE_DIM,
        num_t_samples=4,
    )
    torch.manual_seed(13)
    model = GeoActionPolicy(cfg)
    with torch.no_grad():
        model.action_out_proj.weight.normal_(0.0, 0.03)
        model.action_out_proj.bias.copy_(
            torch.tensor([0.005, -0.004, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.65])
        )
    ema = WeightEma(model, decay=0.99)
    return save_geo_action_checkpoint(
        tmp_path / "geo_action_v2_run", step, model, cfg, ema=ema, phase=2
    )


def test_base_link_d18_tcp_abs_ik_action_roundtrip() -> None:
    """base_link -> D18 TCP -> DroidIKActionCfg 8D action round-trips to machine precision."""
    assert np.isclose(np.linalg.det(robolab_env.ROBOLAB_EEF_OFFSET_ROT), 1.0)
    rng = np.random.default_rng(42)
    for grip_in in (-0.2, 0.0, 0.35, 1.0, 1.4):
        p_bl = rng.uniform([-0.3, -0.3, 0.1], [0.6, 0.3, 0.7])
        r_bl = Rotation.random(random_state=rng).as_matrix()

        p_tcp, r_d18 = robolab_env.robolab_base_link_to_d18_tcp(p_bl, r_bl)
        assert np.isclose(np.linalg.det(r_d18), 1.0)
        assert np.allclose(
            p_tcp - p_bl, r_bl @ np.array([0.1445, 0.0, 0.0]), atol=1e-12
        )

        act = robolab_env.d18_tcp_to_robolab_abs_ik_action(p_tcp, r_d18, grip_in)
        assert act.shape == (8,)
        assert act.dtype == np.float32
        assert np.allclose(act[:3], p_bl, atol=1e-5)
        r_rec = Rotation.from_quat([act[4], act[5], act[6], act[3]]).as_matrix()
        assert np.allclose(r_rec, r_bl, atol=1e-5)
        assert np.isclose(float(act[7]), float(np.clip(grip_in, 0.0, 1.0)), atol=1e-6)


def test_decode_d18_ee_local_matches_panda_conversion_for_robolab() -> None:
    """Direct D18 chunk decoding matches Panda-basis round-trip identically."""
    rng = np.random.default_rng(11)
    p_tcp = np.array([0.42, 0.05, 0.31], dtype=np.float64)
    r_d18 = Rotation.random(random_state=rng).as_matrix()
    r_panda = contract.d18_rot_to_panda_rot(r_d18)

    raw = np.zeros((8, 10), dtype=np.float32)
    raw[:, 0:3] = rng.uniform(-0.03, 0.03, size=(8, 3))
    for i in range(8):
        dr = Rotation.from_euler("xyz", rng.uniform(-0.15, 0.15, 3)).as_matrix()
        raw[i, 3:6] = dr[:, 0]
        raw[i, 6:9] = dr[:, 1]
    raw[:, 9] = np.linspace(0.0, 1.0, 8)

    dec_d18 = contract.decode_d18_ee_local_chunk(
        raw, anchor_d18_pos=p_tcp, anchor_d18_rot=r_d18, expected_horizon=8
    )
    dec_panda = contract.decode_d18_ee_local_for_panda(
        raw,
        anchor_panda_pos=p_tcp,
        anchor_panda_rot=r_panda,
        anchor_qpos=np.zeros(7),
        expected_horizon=8,
    )
    assert dec_d18.target_positions is not None and dec_d18.target_rotations is not None
    assert (
        dec_panda.target_positions is not None
        and dec_panda.target_rotations is not None
    )
    assert np.allclose(dec_d18.target_positions, dec_panda.target_positions, atol=1e-6)
    for k in range(8):
        r_d18_via_panda = contract.panda_rot_to_d18_rot(dec_panda.target_rotations[k])
        assert np.allclose(dec_d18.target_rotations[k], r_d18_via_panda, atol=1e-6)
        act_a = robolab_env.d18_tcp_to_robolab_abs_ik_action(
            dec_d18.target_positions[k],
            dec_d18.target_rotations[k],
            float(dec_d18.gripper_closedness[k]),
        )
        act_b = robolab_env.d18_tcp_to_robolab_abs_ik_action(
            dec_panda.target_positions[k],
            r_d18_via_panda,
            float(dec_panda.gripper_closedness[k]),
        )
        assert np.allclose(act_a[:3], act_b[:3], atol=1e-5)
        r_a = Rotation.from_quat([act_a[4], act_a[5], act_a[6], act_a[3]]).as_matrix()
        r_b = Rotation.from_quat([act_b[4], act_b[5], act_b[6], act_b[3]]).as_matrix()
        assert np.allclose(r_a, r_b, atol=1e-5)


def test_analytical_wrist_and_ext_cam2base_cv() -> None:
    """Analytical wrist_cam and quat_w_ros external cam2base_cv are proper SE(3) frames."""
    assert np.isclose(np.linalg.det(robolab_env.ROBOLAB_WRIST_CAM_ROT_CV), 1.0)
    p_bl = np.array([0.35, -0.10, 0.45], dtype=np.float64)
    r_bl = Rotation.from_euler("xyz", [0.2, -0.3, 0.7]).as_matrix()

    wc = robolab_env.compute_robolab_wrist_cam2base_cv(p_bl, r_bl)
    assert wc.shape == (4, 4)
    assert np.isclose(np.linalg.det(wc[:3, :3]), 1.0)
    assert np.allclose(wc[3], [0.0, 0.0, 0.0, 1.0])
    expected_pos = p_bl + r_bl @ np.array([0.011, -0.031, -0.074])
    assert np.allclose(wc[:3, 3], expected_pos, atol=1e-12)
    expected_rot = (
        r_bl
        @ Rotation.from_quat([0.570, 0.576, -0.409, -0.420]).as_matrix()
        @ np.diag([1.0, -1.0, -1.0])
    )
    assert np.allclose(wc[:3, :3], expected_rot, atol=1e-12)

    # External camera with non-trivial wxyz quaternion and robot root offset/rotation.
    q_cam_xyzw = Rotation.from_euler("xyz", [0.4, 0.5, -0.6]).as_quat()
    q_cam_wxyz = np.array([q_cam_xyzw[3], q_cam_xyzw[0], q_cam_xyzw[1], q_cam_xyzw[2]])
    q_root_xyzw = Rotation.from_euler("z", np.pi / 2.0).as_quat()
    q_root_wxyz = np.array(
        [q_root_xyzw[3], q_root_xyzw[0], q_root_xyzw[1], q_root_xyzw[2]]
    )
    cam_pos_w = np.array([0.05, 0.57, 0.66])
    root_pos_w = np.array([0.0, 0.10, 0.02])
    ext_c2b = robolab_env.compute_robolab_ext_cam2base_cv(
        cam_pos_w, q_cam_wxyz, root_pos_w, q_root_wxyz
    )
    r_root = Rotation.from_quat(q_root_xyzw).as_matrix()
    r_cam = Rotation.from_quat(q_cam_xyzw).as_matrix()
    assert np.isclose(np.linalg.det(ext_c2b[:3, :3]), 1.0)
    assert np.allclose(ext_c2b[:3, :3], r_root.T @ r_cam, atol=1e-12)
    assert np.allclose(ext_c2b[:3, 3], r_root.T @ (cam_pos_w - root_pos_w), atol=1e-12)


def test_gripper_width_resize_intent_and_gpu_helpers() -> None:
    """Gripper width formula, intrinsics resize ray invariance, task intent, and GPU index."""
    assert np.isclose(
        robolab_env.compute_robolab_gripper_width_m(
            np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])
        ),
        0.0831,
    )
    assert np.isclose(
        robolab_env.compute_robolab_gripper_width_m(
            np.array([0.0, 0.0, 0.0]), np.array([0.05, 0.0, 0.0])
        ),
        0.0331,
    )
    assert (
        robolab_env.compute_robolab_gripper_width_m(
            np.array([0.0, 0.0, 0.0]), np.array([0.10, 0.0, 0.0])
        )
        == 0.0
    )

    rgba = np.full((720, 1280, 4), 120, dtype=np.uint8)
    intr_hi = (500.0, 500.0, 640.0, 360.0)
    rgb_lo, intr_lo = robolab_env.resize_rgb_and_intrinsics(
        rgba, intr_hi, target_hw=(360, 640)
    )
    assert rgb_lo.shape == (360, 640, 3)
    assert np.allclose(intr_lo, (250.0, 250.0, 320.0, 180.0))
    # Verify normalized ray coordinates match at corresponding pixels.
    u_hi, v_hi = 900.0, 500.0
    u_lo, v_lo = u_hi * 0.5, v_hi * 0.5
    assert np.isclose(
        (u_hi - intr_hi[2]) / intr_hi[0], (u_lo - intr_lo[2]) / intr_lo[0]
    )
    assert np.isclose(
        (v_hi - intr_hi[3]) / intr_hi[1], (v_lo - intr_lo[3]) / intr_lo[1]
    )

    assert (
        robolab_env.infer_robolab_task_intent("GrabABagelTask", "Grab a bagel")
        == "pick_d16"
    )
    assert (
        robolab_env.infer_robolab_task_intent(
            "PickOrangeObjectTask", "Pick up the orange measuring cup"
        )
        == "pick_d16"
    )
    assert (
        robolab_env.infer_robolab_task_intent("BananaInBowlTask", "Put banana in bowl")
        == "pnp_general"
    )
    assert (
        robolab_env.infer_robolab_task_intent("StackCubesTask", "Stack the cubes")
        == "stacking_blocks"
    )
    assert (
        robolab_env.infer_robolab_task_intent("CloseDrawerTask", "Close the drawer")
        == "drawer_close"
    )

    with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "1,2"}, clear=False):
        assert robolab_env.resolve_active_gpu_idx() == 1
        assert robolab_env.resolve_active_gpu_idx(0) == 0
        assert robolab_env.resolve_active_gpu_idx(3) == 3
    with mock.patch.dict("os.environ", {}, clear=True):
        assert robolab_env.resolve_active_gpu_idx() == 0
        assert robolab_env.RoboLabSession("GrabABagelTask").active_gpu == 0
        assert (
            robolab_env.RoboLabSession("GrabABagelTask", active_gpu=2).active_gpu == 2
        )


def test_robolab_session_keeps_lazy_sensor_update_with_depth(tmp_path: Path) -> None:
    """RoboLabSession keeps lazy_sensor_update=True when enable_depth=True and passes activeGpu."""
    captured: dict[str, Any] = {}

    class _FakeApp:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _FakeAppLauncher:
        def __init__(self, **kwargs: Any) -> None:
            captured["launcher_kwargs"] = kwargs
            self.app = _FakeApp()

    ext_cam = types.SimpleNamespace(height=720, width=1280, data_types=["rgb"])
    wri_cam = types.SimpleNamespace(height=720, width=1280, data_types=["rgb"])
    scene_cfg = types.SimpleNamespace(
        lazy_sensor_update=True,
        over_shoulder_left_camera=ext_cam,
        wrist_cam=wri_cam,
        egocentric_mirrored_camera=object(),
    )
    obs_cfg = types.SimpleNamespace(viewport_cam=object())
    fake_env_cfg = types.SimpleNamespace(
        scene=scene_cfg, observations=obs_cfg, instruction="Grab a bagel"
    )

    class _FakeEnv:
        max_episode_length = 300

        def __init__(self) -> None:
            self.closed = False
            self.scene = {
                "robot": types.SimpleNamespace(
                    data=types.SimpleNamespace(
                        body_names=[
                            "base_link",
                            "left_inner_finger",
                            "right_inner_finger",
                        ]
                    )
                )
            }

        def close(self) -> None:
            self.closed = True

    fake_env = _FakeEnv()

    def _fake_create_env(env_cfg: Any, **kwargs: Any) -> tuple[Any, Any]:
        captured["env_cfg"] = env_cfg
        captured["create_env_kwargs"] = kwargs
        return fake_env, env_cfg

    robolab_constants = types.SimpleNamespace(
        ENABLE_SUBTASK_PROGRESS_CHECKING=False,
        set_output_dir=lambda d: captured.setdefault("output_dir", d),
    )
    robolab_pkg = types.ModuleType("robolab")
    robolab_pkg.constants = robolab_constants  # type: ignore[attr-defined]
    fake_modules = {
        "cv2": types.ModuleType("cv2"),
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.app": types.SimpleNamespace(AppLauncher=_FakeAppLauncher),
        "robolab": robolab_pkg,
        "robolab.constants": robolab_constants,
        "robolab.core": types.ModuleType("robolab.core"),
        "robolab.core.environments": types.ModuleType("robolab.core.environments"),
        "robolab.core.environments.config": types.SimpleNamespace(
            parse_env_cfg=lambda *_a, **_kw: fake_env_cfg
        ),
        "robolab.core.environments.runtime": types.SimpleNamespace(
            create_env=_fake_create_env
        ),
        "robolab.core.task": types.ModuleType("robolab.core.task"),
        "robolab.core.task.instruction": types.SimpleNamespace(
            primary_instruction=lambda instr: (0, instr)
        ),
        "robolab.registrations": types.ModuleType("robolab.registrations"),
        "robolab.registrations.droid": types.ModuleType("robolab.registrations.droid"),
        "robolab.registrations.droid.auto_env_registrations_abs_ik": types.SimpleNamespace(
            auto_register_droid_abs_ik_envs=lambda **_kw: None
        ),
    }

    with mock.patch.dict(sys.modules, fake_modules):
        with robolab_env.RoboLabSession(
            "GrabABagelTask",
            seed=7,
            active_gpu=2,
            robolab_root=tmp_path,
            output_dir=tmp_path / "out",
            target_hw=(360, 640),
            enable_depth=True,
        ) as sess:
            assert sess.active_gpu == 2
            assert "--/renderer/activeGpu=2 " in captured["launcher_kwargs"]["kit_args"]
            assert captured["env_cfg"].scene.lazy_sensor_update is True
            assert ext_cam.data_types == ["rgb", "distance_to_image_plane"]
            assert wri_cam.data_types == ["rgb", "distance_to_image_plane"]
            assert (ext_cam.height, ext_cam.width) == (360, 640)
            assert (wri_cam.height, wri_cam.width) == (360, 640)
            assert captured["env_cfg"].scene.egocentric_mirrored_camera is None
            assert captured["env_cfg"].observations.viewport_cam is None
    assert fake_env.closed is True


class _FakeRoboLabSession:
    """In-memory mock of ``RoboLabSession`` for zero-Isaac-Sim closed-loop testing."""

    instances: list[_FakeRoboLabSession] = []

    def __init__(
        self,
        task_name: str,
        *,
        seed: int = 42,
        succeed_at_step: int = 6,
    ) -> None:
        self.task_name = task_name
        self.seed = seed
        self.prompt = "Grab a bagel"
        self.max_episode_steps = 30
        self.succeed_at_step = succeed_at_step
        self.reset_seeds: list[int] = []
        self.actions: list[np.ndarray] = []
        self.render_flags: list[bool] = []
        self.width_queries: int = 0
        self.entered = 0
        self.exited = 0
        self._step_in_ep = 0
        self._p_bl = np.array([0.40, 0.0, 0.35], dtype=np.float64)
        self._r_bl = robolab_env.ROBOLAB_EEF_OFFSET_ROT.T.copy()
        self._grip_w = 0.082
        _FakeRoboLabSession.instances.append(self)

    def __enter__(self) -> _FakeRoboLabSession:
        self.entered += 1
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.exited += 1

    def reset_episode(self, seed: int) -> dict[str, Any]:
        self.reset_seeds.append(int(seed))
        self._step_in_ep = 0
        self._p_bl = np.array([0.40, 0.0, 0.35], dtype=np.float64)
        self._r_bl = robolab_env.ROBOLAB_EEF_OFFSET_ROT.T.copy()
        self._grip_w = 0.082
        return {"step": 0}

    def step_action(
        self, action_8d: np.ndarray, *, render: bool = True
    ) -> tuple[dict[str, Any], bool]:
        act = np.asarray(action_8d, dtype=np.float32)
        assert act.shape == (8,)
        self.actions.append(act.copy())
        self.render_flags.append(bool(render))
        self._p_bl = act[:3].astype(np.float64)
        self._r_bl = Rotation.from_quat([act[4], act[5], act[6], act[3]]).as_matrix()
        self._grip_w = 0.082 * (1.0 - float(np.clip(act[7], 0.0, 1.0)))
        self._step_in_ep += 1
        done = self._step_in_ep >= self.succeed_at_step
        return {"step": self._step_in_ep}, done

    def get_d18_tcp_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        return robolab_env.robolab_base_link_to_d18_tcp(self._p_bl, self._r_bl)

    def get_gripper_width_m(self) -> float:
        self.width_queries += 1
        return float(self._grip_w)

    def capture_camera_views(
        self, obs: dict[str, Any]
    ) -> tuple[
        tuple[np.ndarray, tuple[float, float, float, float], np.ndarray],
        tuple[np.ndarray, tuple[float, float, float, float], np.ndarray],
    ]:
        del obs
        h, w = 56, 56
        ext_rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        wri_rgb = np.full((h, w, 3), 140, dtype=np.uint8)
        intr = (56.0, 56.0, 28.0, 28.0)
        ext_c2b = np.eye(4, dtype=np.float64)
        ext_c2b[:3, 3] = np.array([0.10, 0.45, 0.55])
        wri_c2b = robolab_env.compute_robolab_wrist_cam2base_cv(self._p_bl, self._r_bl)
        return (ext_rgb, intr, ext_c2b), (wri_rgb, intr, wri_c2b)

    def get_episode_verdict(self) -> dict[str, Any]:
        ok = self._step_in_ep >= self.succeed_at_step
        return {
            "success": ok,
            "raw_success": ok,
            "term_step": self._step_in_ep if ok else None,
            "subtask_score": 1.0 if ok else 0.0,
            "subtask_completed": 1 if ok else 0,
            "subtask_total": 1,
            "subtask_info": "grab_a_bagel:done" if ok else "grab_a_bagel:pending",
            "subtask_status": "success" if ok else "running",
        }


def test_robolab_mocked_geo_action_loop_and_session_reuse(tmp_path: Path) -> None:
    """Mocked end-to-end GeoExpert + VLM + GeoAction v2 loop reuses one RoboLabSession."""
    ge_ckpt = _tiny_geo_expert_ckpt(tmp_path)
    ga_ckpt = _tiny_geo_action_v2_ckpt(tmp_path)

    args = parse_args(
        [
            "--env",
            "robolab",
            "--suite",
            "GrabABagelTask",
            "--limit",
            "2",
            "--geo-source",
            "geo_expert",
            "--geo-expert-ckpt",
            str(ge_ckpt),
            "--vlm-source",
            "vllm",
            "--vlm-url",
            "http://127.0.0.1:18914/v1",
            "--action-source",
            "geo_action",
            "--geo-action-ckpt",
            str(ga_ckpt),
            "--exec-horizon",
            "4",
            "--ode-steps",
            "2",
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    assert args.env == "robolab"
    assert args.suite == "GrabABagelTask"

    def _fake_vlm_query(
        _self: VlmGrounder,
        rgb_views: np.ndarray,
        _prompt: str,
        **_kwargs: Any,
    ) -> VlmQueryOutcome:
        n_v, h, w = rgb_views.shape[:3]
        masks = np.zeros((n_v, h, w), dtype=bool)
        masks[0, 10:46, 10:46] = True
        return VlmQueryOutcome(
            active_masks=masks,
            masked_view_indices=(0,),
            abstained=False,
            valid=True,
            vlm_calls=1,
            abstain_count=0,
            latency_ms=12.5,
            protocol_used="ext_only",
        )

    _FakeRoboLabSession.instances.clear()
    cfg = ThreeModuleEvalConfig(
        env="robolab",
        suite="GrabABagelTask",
        task_suite="GrabABagelTask",
        limit=2,
        seed=42,
        geo_source="geo_expert",
        geo_expert_ckpt=ge_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:18914/v1",
        vlm_model="Qwen3.5-27B",
        vlm_trigger="initial_only",
        uncertainty_samples=1,
        action_source="geo_action",
        geo_action_ckpt=ga_ckpt,
        exec_horizon=4,
        ode_steps=2,
        precision="fp32",
        device="cpu",
    )
    out_json = tmp_path / "robolab_report.json"

    with (
        mock.patch.object(robolab_env, "RoboLabSession", _FakeRoboLabSession),
        mock.patch.object(VlmGrounder, "query", _fake_vlm_query),
    ):
        report = run_evaluation(cfg, out_json)

    assert len(_FakeRoboLabSession.instances) == 1
    sess = _FakeRoboLabSession.instances[0]
    assert sess.entered == 1 and sess.exited == 1
    assert sess.reset_seeds == [42, 43]
    # 2 episodes * 6 steps each = 12 RoboLab abs-IK actions executed.
    assert len(sess.actions) == 12
    # Intermediate 15 Hz proprioception reads occur inside chunks (k < h_eff - 1).
    assert sess.width_queries > 2 * 2

    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["policy_metadata"]["env"] == "robolab"
    assert loaded["policy_metadata"]["robot_uid"] == robolab_env.ROBOLAB_ROBOT_UID
    assert loaded["summary"]["trials"] == 2
    assert loaded["summary"]["strict_success"] == 2
    assert loaded["summary"]["strict_success_rate"] == 1.0
    for ep in report["episodes"]:
        assert ep["metrics"]["strict_success"] is True
        assert ep["metrics"]["failure_bucket"] == "success"
        assert ep["diagnostics"]["subtask_score"] == 1.0
        assert ep["diagnostics"]["subtask_completed"] == 1
        assert ep["diagnostics"]["subtask_total"] == 1
        assert ep["diagnostics"]["subtask_info"] == "grab_a_bagel:done"
        assert ep["diagnostics"]["task_intent"] == "pick_d16"


def test_robolab_rejects_oracle_sources(tmp_path: Path) -> None:
    """RoboLab RGB-only runner rejects oracle geometry and oracle mask configs."""
    ge_ckpt = _tiny_geo_expert_ckpt(tmp_path)
    ga_ckpt = _tiny_geo_action_v2_ckpt(tmp_path)
    sess = _FakeRoboLabSession("GrabABagelTask")

    cfg_oracle_geo = ThreeModuleEvalConfig(
        env="robolab",
        suite="GrabABagelTask",
        task_suite="GrabABagelTask",
        geo_source="oracle",
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:18914/v1",
        action_source="geo_action",
        geo_action_ckpt=ga_ckpt,
        precision="fp32",
        device="cpu",
    )
    bundle_geo = ThreeModuleBundle(
        cfg=cfg_oracle_geo,
        vlm=VlmGrounder(source="vllm", vlm_url="http://127.0.0.1:18914/v1"),
        geo_expert=None,
        geo_action=GeoActionRunner(ga_ckpt, device="cpu", precision="fp32"),
        grid=GeoExpertRunner(ge_ckpt, device="cpu", precision="fp32").grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )
    with pytest.raises(ValueError, match="geo_expert"):
        run_robolab_episode(0, sess, bundle_geo)

    cfg_oracle_vlm = ThreeModuleEvalConfig(
        env="robolab",
        suite="GrabABagelTask",
        task_suite="GrabABagelTask",
        geo_source="geo_expert",
        geo_expert_ckpt=ge_ckpt,
        vlm_source="oracle_mask",
        action_source="geo_action",
        geo_action_ckpt=ga_ckpt,
        precision="fp32",
        device="cpu",
    )
    bundle_vlm = ThreeModuleBundle(
        cfg=cfg_oracle_vlm,
        vlm=VlmGrounder(source="oracle_mask"),
        geo_expert=GeoExpertRunner(ge_ckpt, device="cpu", precision="fp32"),
        geo_action=GeoActionRunner(ga_ckpt, device="cpu", precision="fp32"),
        grid=GeoExpertRunner(ge_ckpt, device="cpu", precision="fp32").grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )
    with pytest.raises(ValueError, match="vllm"):
        run_robolab_episode(0, sess, bundle_vlm)


def test_robolab_startup_failure_restores_cwd_and_closes_sim_app(
    tmp_path: Path,
) -> None:
    """Failure inside RoboLabSession.__enter__ restores CWD and closes _sim_app."""
    import os

    orig_cwd = os.getcwd()
    app_closed = [False]

    class _FakeApp:
        def close(self) -> None:
            app_closed[0] = True

    class _FakeAppLauncher:
        def __init__(self, **_kw: Any) -> None:
            self.app = _FakeApp()

    robolab_constants = types.SimpleNamespace(
        ENABLE_SUBTASK_PROGRESS_CHECKING=False,
        set_output_dir=lambda _d: None,
    )
    robolab_pkg = types.ModuleType("robolab")
    robolab_pkg.constants = robolab_constants  # type: ignore[attr-defined]
    fake_modules = {
        "cv2": types.ModuleType("cv2"),
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.app": types.SimpleNamespace(AppLauncher=_FakeAppLauncher),
        "robolab": robolab_pkg,
        "robolab.constants": robolab_constants,
        "robolab.core": types.ModuleType("robolab.core"),
        "robolab.core.environments": types.ModuleType("robolab.core.environments"),
        "robolab.core.environments.config": types.SimpleNamespace(
            parse_env_cfg=lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("parse_fail")
            )
        ),
        "robolab.core.environments.runtime": types.SimpleNamespace(
            create_env=lambda *_a, **_kw: None
        ),
        "robolab.core.task": types.ModuleType("robolab.core.task"),
        "robolab.core.task.instruction": types.SimpleNamespace(
            primary_instruction=lambda s: (0, s)
        ),
        "robolab.registrations": types.ModuleType("robolab.registrations"),
        "robolab.registrations.droid": types.ModuleType("robolab.registrations.droid"),
        "robolab.registrations.droid.auto_env_registrations_abs_ik": types.SimpleNamespace(
            auto_register_droid_abs_ik_envs=lambda **_kw: None
        ),
    }
    with mock.patch.dict(sys.modules, fake_modules):
        with pytest.raises(RuntimeError, match="parse_fail"):
            with robolab_env.RoboLabSession("GrabABagelTask", robolab_root=tmp_path):
                pass
    assert os.getcwd() == orig_cwd
    assert app_closed[0] is True


def test_robolab_single_seeded_reset_camera_cache_and_no_render_step() -> None:
    """reset_episode preserves seed in 1 reset, caches camera matrices, and step(render=False) skips RTX."""
    reset_calls: list[int | None] = []
    sim_render_calls = [0]
    sim_step_renders: list[bool] = []
    env_step_calls = [0]
    post_step_calls = [0]
    intr_reads = {"over_shoulder_left_camera": 0, "wrist_cam": 0}
    ext_pose_reads = [0]

    class _CountingCamData:
        def __init__(self, name: str) -> None:
            self._name = name
            self._k = torch.tensor(
                [[[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]]]
            )
            self._pos = torch.tensor([[0.1, 0.5, 0.6]])
            self._quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        @property
        def intrinsic_matrices(self) -> torch.Tensor:
            intr_reads[self._name] += 1
            return self._k

        @property
        def pos_w(self) -> torch.Tensor:
            ext_pose_reads[0] += 1
            return self._pos

        @property
        def quat_w_ros(self) -> torch.Tensor:
            return self._quat

    robot_data = types.SimpleNamespace(
        root_pos_w=torch.zeros((1, 3)),
        root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        body_pos_w=torch.zeros((1, 3, 3)),
        body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3]),
    )
    sensors = {
        "over_shoulder_left_camera": types.SimpleNamespace(
            data=_CountingCamData("over_shoulder_left_camera")
        ),
        "wrist_cam": types.SimpleNamespace(data=_CountingCamData("wrist_cam")),
    }

    class _FakeScene(dict):
        def __init__(self) -> None:
            super().__init__(robot=types.SimpleNamespace(data=robot_data))
            self.sensors = sensors

        def write_data_to_sim(self) -> None:
            pass

        def update(self, dt: float) -> None:
            del dt

    class _FakeTermMgr:
        terminated = torch.tensor([False])
        time_outs = torch.tensor([False])

        def compute(self) -> torch.Tensor:
            return self.terminated | self.time_outs

    hook_events: list[str] = []
    fake_env = types.SimpleNamespace(
        device="cpu",
        cfg=types.SimpleNamespace(decimation=4),
        physics_dt=0.01,
        step_dt=0.04,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
        common_step_counter=0,
        _sim_step_counter=0,
        _has_stepped=False,
        _frozen_envs=torch.tensor([False]),
        _pre_step_frozen=torch.tensor([False]),
        all_terminated=False,
        scene=_FakeScene(),
        sim=types.SimpleNamespace(
            render=lambda: sim_render_calls.__setitem__(0, sim_render_calls[0] + 1),
            step=lambda render=True: sim_step_renders.append(bool(render)),
        ),
        action_manager=types.SimpleNamespace(
            process_action=lambda _a: None, apply_action=lambda: None
        ),
        termination_manager=_FakeTermMgr(),
        reward_manager=types.SimpleNamespace(compute=lambda dt: torch.zeros(1)),
        recorder_manager=types.SimpleNamespace(
            record_pre_step=lambda: None,
            record_pre_reset=lambda ids: hook_events.append(f"pre_reset:{len(ids)}"),
            record_post_reset=lambda ids: hook_events.append(f"post_reset:{len(ids)}"),
            record_post_step=lambda: (
                post_step_calls.__setitem__(0, post_step_calls[0] + 1)
                or hook_events.append("post_step")
            ),
        ),
        command_manager=types.SimpleNamespace(compute=lambda dt: None),
        event_manager=types.SimpleNamespace(available_modes=()),
        observation_manager=types.SimpleNamespace(
            compute=lambda update_history=False: {"flushed": True}
        ),
        _reset_idx=lambda ids: hook_events.append(f"reset_idx:{len(ids)}"),
        reset_eval_state=lambda: None,
        reset=lambda seed=None: (reset_calls.append(seed) or {"seed": seed}, {}),
        step=lambda _act: (
            env_step_calls.__setitem__(0, env_step_calls[0] + 1) or {"rendered": True},
            torch.zeros(1),
            fake_env.termination_manager.terminated,
            fake_env.termination_manager.time_outs,
            {},
        ),
    )

    sess = robolab_env.RoboLabSession("GrabABagelTask", target_hw=(360, 640))
    sess.env = fake_env
    sess._body_idx = {
        "base_link": 0,
        "left_inner_finger": 1,
        "right_inner_finger": 2,
    }

    # 1) Single seeded reset (never discards seed with a second unseeded reset).
    obs0 = sess.reset_episode(seed=17)
    assert reset_calls == [17]
    assert sim_render_calls[0] == 1
    assert obs0 == {"flushed": True}

    # 2) Camera intrinsics and static external extrinsics are cached across chunks in an episode.
    img_obs = {
        "image_obs": {
            "over_shoulder_left_camera": torch.zeros(
                (1, 360, 640, 3), dtype=torch.uint8
            ),
            "wrist_cam": torch.zeros((1, 360, 640, 3), dtype=torch.uint8),
        }
    }
    sess.capture_camera_views(img_obs)
    sess.capture_camera_views(img_obs)
    assert intr_reads == {"over_shoulder_left_camera": 1, "wrist_cam": 1}
    assert ext_pose_reads[0] == 1
    # Next episode reset invalidates camera caches.
    sess.reset_episode(seed=18)
    sess.capture_camera_views(img_obs)
    assert intr_reads == {"over_shoulder_left_camera": 2, "wrist_cam": 2}
    assert ext_pose_reads[0] == 2

    # 3) step_chunk skips RTX rendering on intermediate steps and renders only on final step.
    chunk = np.zeros((3, 8), dtype=np.float32)
    chunk[:, 3] = 1.0
    obs_end, done, n_exec = sess.step_chunk(chunk)
    assert done is False and n_exec == 3
    assert obs_end == {"rendered": True}
    assert env_step_calls[0] == 1  # only final step called full env.step()
    assert sim_step_renders == [False] * 8  # 2 intermediate steps * decimation=4
    assert post_step_calls[0] == 2  # subtask recorder still ran on intermediate steps
    assert int(fake_env.episode_length_buf[0].item()) == 2
    assert fake_env._sim_step_counter == 8

    # 4) Early termination on render=False records post_step STRICTLY BEFORE
    # pre_reset -> reset_idx -> post_reset, honors all_terminated on ep_len<=2
    # artifact auto-resets, and invalidates camera caches.
    hook_events.clear()
    fake_env._frozen_envs = torch.tensor([False])
    fake_env.all_terminated = False
    fake_env.termination_manager.terminated = torch.tensor([True])
    _, done_artifact = sess.step_action(chunk[0], render=False)
    assert done_artifact is False
    assert post_step_calls[0] == 3
    assert hook_events == ["post_step", "pre_reset:1", "reset_idx:1", "post_reset:1"]
    assert sess._cached_intrinsics == {}
    assert sess._cached_ext_c2b is None
    sess.capture_camera_views(img_obs)
    assert intr_reads == {"over_shoulder_left_camera": 3, "wrist_cam": 3}
    assert ext_pose_reads[0] == 3

    # render=True artifact auto-reset also returns done=False and invalidates caches.
    _, done_render_artifact = sess.step_action(chunk[0], render=True)
    assert done_render_artifact is False
    assert sess._cached_intrinsics == {}
    assert sess._cached_ext_c2b is None

    hook_events.clear()
    fake_env.all_terminated = True
    _, done_early = sess.step_action(chunk[0], render=False)
    assert done_early is True
    assert post_step_calls[0] == 4
    assert hook_events == ["post_step", "pre_reset:1", "reset_idx:1", "post_reset:1"]

    # Fallback when _frozen_envs is absent trusts raw terminated/truncated flags.
    delattr(fake_env, "_frozen_envs")
    fake_env.all_terminated = False
    assert (
        sess._is_episode_done(fake_env, torch.tensor([True]), torch.tensor([False]))
        is True
    )
    assert (
        sess._is_episode_done(fake_env, torch.tensor([False]), torch.tensor([False]))
        is False
    )
