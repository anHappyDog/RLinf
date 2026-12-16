# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for 3-Module Pure-3D policy integration with ``vla_sim`` / Isaac RTX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.eval_three_module_closed_loop import (
    GeoFirewallOutput,
    OnlineV2ProprioHistory,
    VlmQueryOutcome,
    _make_se3,
)
from evaluations.vla_sim.policy_bridge import (
    RemoteVlaSimPolicy,
    build_parser,
    decode_predict_request,
    encode_predict_request,
    load_bridge_policy,
    start_policy_bridge_server,
    stop_policy_bridge_server,
)
from evaluations.vla_sim.three_module_policy import (
    EE_LOCAL_REPRESENTATION,
    ThreeModuleVlaSimPolicy,
    infer_task_intent,
)
from examples.sft.build_geo_action_shards import se3_inv
from rlinf.models.embodiment.geo_action import RAY_FEATURE_DIM
from rlinf.models.embodiment.geo_expert import VoxelGrid

_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def _cam2world_gl_to_cv(pose_gl: np.ndarray) -> np.ndarray:
    out = np.asarray(pose_gl, dtype=np.float64).copy()
    out[:3, :3] = out[:3, :3] @ _OPENGL_TO_OPENCV
    return out


def _decode_d18_ee_local_chunk(
    raw_chunk: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode D18 ``ee_local_delta_pose6d`` chunk matching ``rollout.decode_action_chunk_world``."""
    arr = np.asarray(raw_chunk, dtype=np.float64)
    c1 = arr[:, 3:6] / np.linalg.norm(arr[:, 3:6], axis=-1, keepdims=True)
    c2 = arr[:, 6:9] - np.sum(c1 * arr[:, 6:9], axis=-1, keepdims=True) * c1
    c2 = c2 / np.linalg.norm(c2, axis=-1, keepdims=True)
    dr = np.stack((c1, c2, np.cross(c1, c2)), axis=-1)
    pos = anchor_pos[None, :] + np.einsum("ij,hj->hi", anchor_rot, arr[:, 0:3])
    rot = np.einsum("ij,hjk->hik", anchor_rot, dr)
    return pos, rot, np.clip(arr[:, 9], 0.0, 1.0)


def _make_pose_se3(
    pos: tuple[float, float, float],
    euler_deg: tuple[float, float, float],
) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    mat[:3, 3] = np.asarray(pos, dtype=np.float64)
    return mat


def _make_obs(
    *,
    prompt: str = "pick up the red block",
    ee_pos: tuple[float, float, float] = (0.45, 0.02, 0.25),
    ee_euler_deg: tuple[float, float, float] = (180.0, 0.0, 0.0),
    grip_width_m: float = 0.08,
    ext_cam2base: np.ndarray | None = None,
    wri_cam2base: np.ndarray | None = None,
    img_hw: tuple[int, int] = (48, 64),
    calib_wh: tuple[int, int] | None = None,
    fill_ext: int = 10,
    fill_wri: int = 20,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h, w = img_hw
    cw, ch = (w, h) if calib_wh is None else calib_wh
    ee_rot = Rotation.from_euler("xyz", ee_euler_deg, degrees=True).as_matrix()
    ext_c2b = (
        _make_pose_se3((0.95, 0.0, 0.55), (-135.0, 0.0, 90.0))
        if ext_cam2base is None
        else ext_cam2base
    )
    wri_c2b = (
        _make_pose_se3(
            (ee_pos[0] - 0.05, ee_pos[1], ee_pos[2] + 0.06), (170.0, 0.0, 0.0)
        )
        if wri_cam2base is None
        else wri_cam2base
    )
    state = np.array(
        [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7, grip_width_m], dtype=np.float32
    )
    obs: dict[str, Any] = {
        "prompt": prompt,
        "state": state,
        "state_mask": np.ones(8, dtype=bool),
        "raw_images": {
            "base_0_rgb": np.full((h, w, 3), fill_ext, dtype=np.uint8),
            "left_wrist_0_rgb": np.full((h, w, 3), fill_wri, dtype=np.uint8),
        },
        "ee_pose_base": {
            "pos": list(ee_pos),
            "rot": ee_rot.tolist(),
        },
        "camera_info": {
            "base_0_rgb": {
                "cam2base_cv": ext_c2b.tolist(),
                "intrinsics": [60.0, 60.0, cw * 0.5, ch * 0.5],
                "image_size": [cw, ch],
            },
            "left_wrist_0_rgb": {
                "cam2base_cv": wri_c2b.tolist(),
                "intrinsics": [52.0, 52.0, cw * 0.5, ch * 0.5],
                "image_size": [cw, ch],
            },
        },
    }
    if extra:
        obs.update(extra)
    return obs


class _MockVlm:
    def __init__(self, *, mode: str = "wrist") -> None:
        self.mode = mode
        self.vlm_url = "http://127.0.0.1:18904/v1"
        self.vlm_model = "Qwen3.8-27B"
        self.calls: list[dict[str, Any]] = []

    def query(
        self,
        rgb_views: np.ndarray,
        prompt: str,
        *,
        oracle_masks: np.ndarray | None = None,
        robot_masks: np.ndarray | None = None,
        wrist_view_idx: int = 1,
    ) -> VlmQueryOutcome:
        self.calls.append(
            {
                "shape": tuple(rgb_views.shape),
                "prompt": prompt,
                "oracle_masks": oracle_masks,
                "robot_masks": robot_masks,
                "wrist_view_idx": wrist_view_idx,
            }
        )
        n_views, h, w = rgb_views.shape[:3]
        masks = np.zeros((n_views, h, w), dtype=bool)
        if self.mode == "ext":
            masks[0, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
            idx = (0,)
        else:
            w_i = min(wrist_view_idx, n_views - 1)
            masks[w_i, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
            idx = (w_i,)
        return VlmQueryOutcome(
            active_masks=masks,
            masked_view_indices=idx,
            abstained=False,
            valid=True,
            vlm_calls=1,
            abstain_count=0,
            latency_ms=1.0,
            protocol_used="dual_view",
        )


class _MockGeoExpert:
    def __init__(self, *, active_surfels_when_masked: int = 12) -> None:
        self.ckpt_path = Path("/mock/geo_expert_8k")
        self.global_step = 8000
        self.grid = VoxelGrid.fine_grasp()
        self.active_surfels_when_masked = active_surfels_when_masked
        self.calls: list[dict[str, Any]] = []
        self.relift_calls: list[dict[str, Any]] = []

    def _build_fw(
        self, active_masks: np.ndarray, masked_view_indices: tuple[int, ...] | None
    ) -> GeoFirewallOutput:
        occ = np.zeros(self.grid.dims, dtype=np.uint8)
        sem = np.zeros(self.grid.dims, dtype=np.uint8)
        pts = np.zeros((32, 12), dtype=np.float32)
        val = np.zeros((32,), dtype=bool)
        has_mask = bool(
            masked_view_indices
            and any(np.any(active_masks[i]) for i in masked_view_indices)
        )
        n_act = self.active_surfels_when_masked if has_mask else 0
        if n_act > 0:
            val[:n_act] = True
            pts[:n_act, 0] = np.linspace(-0.02, 0.02, n_act, dtype=np.float32)
            pts[:n_act, 2] = 0.08
            pts[:n_act, 5] = 1.0
            pts[:n_act, 7] = 1.0
        return GeoFirewallOutput(
            occ_grid=occ,
            semantic_label=sem,
            points=pts,
            valid_mask=val,
            grid=self.grid,
            latency_ms=2.0,
            n_active_surfels=n_act,
            n_dest_surfels=0,
            _raw_preds={"dummy": True},  # type: ignore[dict-item]
        )

    def predict_firewall(
        self,
        rgb_views: np.ndarray,
        intrinsics: np.ndarray,
        ee2cam: np.ndarray,
        active_masks: np.ndarray,
        *,
        dest_masks: np.ndarray | None = None,
        masked_view_indices: tuple[int, ...] | None = None,
        num_surfels: int = 2048,
    ) -> GeoFirewallOutput:
        self.calls.append(
            {
                "rgb": rgb_views.copy(),
                "intr": intrinsics.copy(),
                "ee2cam": ee2cam.copy(),
                "active_masks": active_masks.copy(),
                "dest_masks": dest_masks,
                "masked_view_indices": masked_view_indices,
                "num_surfels": num_surfels,
            }
        )
        return self._build_fw(active_masks, masked_view_indices)

    def lift_and_export(
        self,
        preds: Any,
        intrinsics: np.ndarray,
        ee2cam: np.ndarray,
        active_masks: np.ndarray,
        *,
        dest_masks: np.ndarray | None = None,
        masked_view_indices: tuple[int, ...] | None = None,
        num_surfels: int = 2048,
        latency_ms: float = 0.0,
    ) -> GeoFirewallOutput:
        del preds, intrinsics, ee2cam, num_surfels, latency_ms
        self.relift_calls.append(
            {
                "active_masks": active_masks.copy(),
                "dest_masks": dest_masks,
                "masked_view_indices": masked_view_indices,
            }
        )
        return self._build_fw(active_masks, masked_view_indices)


class _MockGeoAction:
    def __init__(self, *, action_var: float = 1e-5) -> None:
        self.ckpt_path = Path("/mock/geo_action_v2_p2_10k")
        self.global_step = 10000
        self.config = SimpleNamespace(
            action_horizon=8, action_dim=10, state_dim=15, num_rays=32
        )
        self.state_dim = 15
        self.num_rays = 32
        self.action_var = float(action_var)
        self.calls: list[dict[str, Any]] = []

    def predict_action_with_uncertainty(
        self,
        points: np.ndarray,
        valid_mask: np.ndarray,
        occ_grid: np.ndarray,
        state: np.ndarray,
        *,
        state_mask: np.ndarray | None = None,
        ray_tokens: np.ndarray | None = None,
        ray_valid: np.ndarray | None = None,
        num_samples: int = 4,
        ode_steps: int = 10,
        exec_horizon: int = 4,
        seed: int | None = None,
    ) -> tuple[np.ndarray, float, float]:
        self.calls.append(
            {
                "points": points.copy(),
                "valid_mask": valid_mask.copy(),
                "occ_grid_shape": tuple(occ_grid.shape),
                "state": state.copy(),
                "state_mask": None if state_mask is None else state_mask.copy(),
                "ray_tokens": None if ray_tokens is None else ray_tokens.copy(),
                "ray_valid": None if ray_valid is None else ray_valid.copy(),
                "num_samples": num_samples,
                "ode_steps": ode_steps,
                "exec_horizon": exec_horizon,
                "seed": seed,
            }
        )
        chunk = np.zeros((8, 10), dtype=np.float32)
        chunk[:, 0] = 0.005
        chunk[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        chunk[:, 9] = np.array(
            [0.1, 0.25, 0.5, 0.8, 0.9, 0.9, 0.9, 0.9], dtype=np.float32
        )
        return chunk, self.action_var, 3.0


def test_initialization_and_validation() -> None:
    vlm, geo_exp, geo_act = _MockVlm(), _MockGeoExpert(), _MockGeoAction()
    pol = ThreeModuleVlaSimPolicy(
        vlm=vlm,
        geo_expert=geo_exp,
        geo_action=geo_act,
        exec_chunk=4,
        ode_steps=10,
        precision="bf16",
    )
    assert pol.action_representation == EE_LOCAL_REPRESENTATION
    assert pol.action_horizon == 8
    assert pol.action_dim == 10
    assert pol.exec_chunk == 4
    assert pol.state_dim == 15
    assert pol.num_rays == 32
    meta = pol.metadata
    assert meta["model_type"] == "ThreeModuleVlaSimPolicy"
    assert meta["voxel_size_m"] == pytest.approx(0.005)
    assert meta["grid_dims"] == [64, 64, 64]
    assert meta["vlm_source"] == "vllm"
    assert meta["vlm_protocol"] == "dual_view"
    assert meta["precision"] == "bf16"

    assert infer_task_intent("pick up the red block") == "pick_d16"
    assert infer_task_intent("place the cup into the blue bowl") == "pnp_general"
    assert (
        infer_task_intent("stack the green block on the yellow block")
        == "stacking_blocks"
    )
    assert infer_task_intent("close the top drawer") == "drawer_close"
    assert infer_task_intent("open the bottom drawer") == "drawer_open"
    assert infer_task_intent("push the cube to the mark") == "push_to_target"
    assert infer_task_intent("any prompt", explicit="rim") == "rim_grasp_pick"

    with pytest.raises(ValueError, match="vlm_source='vllm'"):
        ThreeModuleVlaSimPolicy(
            vlm=vlm, geo_expert=geo_exp, geo_action=geo_act, vlm_source="oracle_mask"
        )
    with pytest.raises(ValueError, match="exec_chunk"):
        ThreeModuleVlaSimPolicy(
            vlm=vlm, geo_expert=geo_exp, geo_action=geo_act, exec_chunk=9
        )
    with pytest.raises(ValueError, match="vlm_url"):
        ThreeModuleVlaSimPolicy(geo_expert=geo_exp, geo_action=geo_act, vlm_url="")


def test_opencv_cam2base_and_ee2cam_parity_with_mujoco_d18() -> None:
    """Verify exact OpenCV cam2base_cv, ee2cam, and pixel projection parity."""
    base_to_world = _make_pose_se3((0.12, -0.34, 0.05), (0.0, 0.0, 35.0))
    world_to_base = se3_inv(base_to_world)
    ee_world = _make_pose_se3((0.55, -0.10, 0.30), (172.0, -8.0, 22.0))
    ext_gl = _make_pose_se3((1.10, 0.25, 0.68), (58.0, 12.0, 145.0))
    wri_gl = _make_pose_se3((0.50, -0.12, 0.37), (12.0, -15.0, 25.0))

    @dataclass
    class _Pose:
        pos: np.ndarray
        rot: np.ndarray

    class _FakeEmb:
        def base_pose_matrix(self) -> np.ndarray:
            return base_to_world

        def get_ee_pose(self, _world: Any) -> _Pose:
            return _Pose(pos=ee_world[:3, 3], rot=ee_world[:3, :3])

    class _FakeWorld:
        def get_camera_world_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
            m = ext_gl if name == "ext_cam" else wri_gl
            return m[:3, 3].copy(), m[:3, :3].copy()

        def get_camera_intrinsics(
            self, name: str, w: int, h: int
        ) -> tuple[float, float, float, float]:
            f = 420.0 if name == "ext_cam" else 310.0
            return (f, f, w * 0.5, h * 0.5)

    cam_slots = [("base_0_rgb", "ext_cam"), ("left_wrist_0_rgb", "wri_cam")]
    slot_sizes = {"base_0_rgb": (624, 352), "left_wrist_0_rgb": (624, 352)}

    # Exact eval_three_module_closed_loop.run_mujoco_dp_episode reference math:
    ref_ee_base = world_to_base @ ee_world
    ref_ext_c2b = world_to_base @ _cam2world_gl_to_cv(ext_gl)
    ref_wri_c2b = world_to_base @ _cam2world_gl_to_cv(wri_gl)
    ref_ee2cam = np.stack(
        [se3_inv(ref_ext_c2b) @ ref_ee_base, se3_inv(ref_wri_c2b) @ ref_ee_base], axis=0
    ).astype(np.float32)

    try:
        from evaluations.vla_sim.rollout import (
            _extract_camera_info,
            _extract_ee_pose_base,
        )

        cam_info = _extract_camera_info(_FakeWorld(), _FakeEmb(), cam_slots, slot_sizes)
        ee_pose_base = _extract_ee_pose_base(_FakeWorld(), _FakeEmb())
    except ImportError:
        # Pure-PyTorch venv without vla_sim_datagen/av: build exact rollout.py schema.
        cam_info = {}
        for slot, cam_name in cam_slots:
            w, h = slot_sizes[slot]
            c_pos, c_rot_gl = _FakeWorld().get_camera_world_pose(cam_name)
            fx, fy, cx, cy = _FakeWorld().get_camera_intrinsics(cam_name, w, h)
            c2b = world_to_base @ _cam2world_gl_to_cv(_make_se3(c_rot_gl, c_pos))
            cam_info[slot] = {
                "cam2base_cv": c2b.tolist(),
                "intrinsics": [fx, fy, cx, cy],
                "image_size": [w, h],
            }
        ee_pose_base = {
            "pos": ref_ee_base[:3, 3].tolist(),
            "rot": ref_ee_base[:3, :3].tolist(),
        }

    obs = {
        "prompt": "pick up the red block",
        "state": np.zeros(8, dtype=np.float32),
        "state_mask": np.ones(8, dtype=bool),
        "raw_images": {
            "base_0_rgb": np.zeros((352, 624, 3), dtype=np.uint8),
            "left_wrist_0_rgb": np.zeros((352, 624, 3), dtype=np.uint8),
        },
        "ee_pose_base": ee_pose_base,
        "camera_info": cam_info,
    }
    # Round-trip through policy_bridge binary wire protocol to confirm zero drift.
    dec_obs, dec_ids, dec_gens, dec_seed = decode_predict_request(
        encode_predict_request([obs], ["case_parity"], [0], eval_seed=7)
    )
    geo_exp, geo_act = _MockGeoExpert(), _MockGeoAction()
    pol = ThreeModuleVlaSimPolicy(
        vlm=_MockVlm(), geo_expert=geo_exp, geo_action=geo_act
    )
    pol.predict_batch(dec_obs, dec_ids, dec_gens, eval_seed=dec_seed)

    np.testing.assert_allclose(geo_exp.calls[0]["ee2cam"], ref_ee2cam, atol=1e-6)
    np.testing.assert_allclose(
        geo_exp.calls[0]["intr"][0], [420.0, 420.0, 312.0, 176.0], atol=1e-5
    )

    # Check intrinsics rescaling when rendered image dimensions differ from calibration size.
    obs_half = dict(obs)
    obs_half["raw_images"] = {
        "base_0_rgb": np.zeros((176, 312, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((176, 312, 3), dtype=np.uint8),
    }
    pol.predict_batch([obs_half], ["case_half"], [0], eval_seed=7)
    np.testing.assert_allclose(
        geo_exp.calls[1]["intr"][0], [210.0, 210.0, 156.0, 88.0], atol=1e-5
    )


def test_mocked_3module_closed_loop_3view_rays_and_d18_decode() -> None:
    vlm, geo_exp, geo_act = _MockVlm(mode="wrist"), _MockGeoExpert(), _MockGeoAction()
    pol = ThreeModuleVlaSimPolicy(
        vlm=vlm,
        geo_expert=geo_exp,
        geo_action=geo_act,
        exec_chunk=4,
        ode_steps=10,
        vlm_protocol="dual_view",
        vlm_trigger="initial_only",
    )

    wri_c2b_0 = _make_pose_se3((0.40, 0.00, 0.30), (170.0, 0.0, 0.0))
    wri_c2b_1 = _make_pose_se3((0.44, 0.03, 0.27), (170.0, 5.0, 0.0))
    obs_a0 = _make_obs(
        ee_pos=(0.45, 0.00, 0.24), wri_cam2base=wri_c2b_0, fill_ext=11, fill_wri=21
    )
    obs_b0 = _make_obs(ee_pos=(0.50, -0.05, 0.28), fill_ext=12, fill_wri=22)
    out0 = pol.predict_batch(
        [obs_a0, obs_b0], ["case_a", "case_b"], [0, 0], eval_seed=42
    )
    assert out0.shape == (2, 8, 10)
    assert out0.dtype == np.float32
    assert geo_exp.calls[0]["rgb"].shape == (2, 48, 64, 3)
    assert geo_act.calls[0]["occ_grid_shape"] == (64, 64, 64)
    assert geo_act.calls[0]["state"].shape == (15,)
    assert geo_act.calls[0]["ray_tokens"].shape == (32, RAY_FEATURE_DIM)
    assert int(np.sum(geo_act.calls[0]["ray_valid"])) > 0
    assert geo_act.calls[0]["ode_steps"] == 10
    assert geo_act.calls[0]["exec_horizon"] == 4

    # Decode chunk using D18 ee_local_delta_pose6d convention (and rollout.py when importable).
    anchor_pos = np.array(obs_a0["ee_pose_base"]["pos"], dtype=np.float64)
    anchor_rot = np.array(obs_a0["ee_pose_base"]["rot"], dtype=np.float64)
    pos_dec, rot_dec, grip_dec = _decode_d18_ee_local_chunk(
        out0[0], anchor_pos, anchor_rot
    )
    assert pos_dec.shape == (8, 3)
    assert rot_dec.shape == (8, 3, 3)
    assert grip_dec.shape == (8,)
    try:
        from evaluations.vla_sim.rollout import decode_action_chunk_world

        decoded = decode_action_chunk_world(
            out0[0],
            action_representation=pol.action_representation,
            anchor_ee_pos=anchor_pos,
            anchor_ee_rot=anchor_rot,
            anchor_qpos=obs_a0["state"][:7],
            base_pose_matrix=np.eye(4, dtype=np.float64),
            expected_horizon=pol.action_horizon,
            expected_action_dim=pol.action_dim,
            arm_dof=7,
        )
        assert decoded.mode == "ee_world"
        assert decoded.target_positions is not None
        np.testing.assert_allclose(decoded.target_positions, pos_dec, atol=1e-6)
    except ImportError:
        pass

    # Gen 1 on case_a must stack 3 views: [ext, wrist_1, wrist_0] in current EE frame.
    ee_p1 = (0.49, 0.04, 0.21)
    obs_a1 = _make_obs(ee_pos=ee_p1, wri_cam2base=wri_c2b_1, fill_ext=13, fill_wri=31)
    pol.predict_batch([obs_a1], ["case_a"], [1], eval_seed=42)
    c_a1 = geo_exp.calls[2]
    assert c_a1["rgb"].shape == (3, 48, 64, 3)
    assert int(c_a1["rgb"][1, 0, 0, 0]) == 31
    assert int(c_a1["rgb"][2, 0, 0, 0]) == 21
    t_ee_1 = _make_se3(
        np.asarray(obs_a1["ee_pose_base"]["rot"], dtype=np.float64),
        np.asarray(obs_a1["ee_pose_base"]["pos"], dtype=np.float64),
    )
    expected_prev_ee2cam = (se3_inv(wri_c2b_0) @ t_ee_1).astype(np.float32)
    np.testing.assert_allclose(c_a1["ee2cam"][2], expected_prev_ee2cam, atol=1e-6)

    # Episode reset at gen=0 drops wrist_prev and starts fresh with 2 views.
    pol.predict_batch([obs_a0], ["case_a"], [0], eval_seed=42)
    assert geo_exp.calls[3]["rgb"].shape == (2, 48, 64, 3)


def test_15hz_intermediate_proprio_parity() -> None:
    """Verify exact 15 Hz rolling 15D proprioception parity (both interpolated & explicit)."""
    vlm, geo_exp, geo_act = _MockVlm(mode="ext"), _MockGeoExpert(), _MockGeoAction()
    pol = ThreeModuleVlaSimPolicy(
        vlm=vlm, geo_expert=geo_exp, geo_action=geo_act, exec_chunk=4
    )

    p0 = np.array([0.40, 0.00, 0.28], dtype=np.float64)
    p4 = np.array([0.44, -0.04, 0.20], dtype=np.float64)
    w0, w4 = 0.080, 0.040
    ee_euler = (175.0, 5.0, -10.0)
    ee_rot = Rotation.from_euler("xyz", ee_euler, degrees=True).as_matrix()

    obs0 = _make_obs(ee_pos=tuple(p0), ee_euler_deg=ee_euler, grip_width_m=w0)
    chunk0 = pol.predict_batch([obs0], ["case_prop"], [0], eval_seed=0)[0]

    # Reference 15 Hz tracker fed with exact constant-velocity intermediate steps k=1,2,3.
    ref = OnlineV2ProprioHistory(task_intent="pick_d16")
    ref_s0, ref_m0 = ref.update(ee_rot, p0, w0)
    np.testing.assert_allclose(geo_act.calls[0]["state"], ref_s0, atol=1e-6)
    np.testing.assert_allclose(geo_act.calls[0]["state_mask"], ref_m0, atol=1e-6)

    inter_steps = []
    for k in range(1, 4):
        a = k / 4.0
        p_k = (1.0 - a) * p0 + a * p4
        w_k = (1.0 - a) * w0 + a * w4
        g_k = float(np.clip(chunk0[k - 1, -1], 0.0, 1.0))
        ref.observe_intermediate_step(p_k, w_k, grip_cmd=g_k)
        inter_steps.append((p_k.tolist(), w_k, g_k))
    ref.record_grip_cmd(float(np.clip(chunk0[3, -1], 0.0, 1.0)))
    ref_s1, ref_m1 = ref.update(ee_rot, p4, w4)

    # Path A: standard vla_sim obs (no intermediate_proprio -> interpolated 15 Hz parity).
    obs1 = _make_obs(ee_pos=tuple(p4), ee_euler_deg=ee_euler, grip_width_m=w4)
    pol.predict_batch([obs1], ["case_prop"], [1], eval_seed=0)
    np.testing.assert_allclose(geo_act.calls[1]["state"], ref_s1, atol=1e-6)
    np.testing.assert_allclose(geo_act.calls[1]["state_mask"], ref_m1, atol=1e-6)
    # Confirm ee_delta is 2-step (0.5 * (p4 - p0)), NOT full 4-step chunk delta!
    expected_delta = ee_rot.T @ (0.5 * (p4 - p0))
    np.testing.assert_allclose(
        geo_act.calls[1]["state"][7:10], expected_delta, atol=1e-6
    )
    assert geo_act.calls[1]["state"][6] == pytest.approx(float(chunk0[3, -1]), abs=1e-6)

    # Path B: explicit non-linear intermediate_proprio passed in obs.
    obs1_explicit = _make_obs(
        ee_pos=tuple(p4),
        ee_euler_deg=ee_euler,
        grip_width_m=w4,
        extra={"intermediate_proprio": inter_steps},
    )
    pol.predict_batch([obs0], ["case_exp"], [0], eval_seed=0)
    pol.predict_batch([obs1_explicit], ["case_exp"], [1], eval_seed=0)
    np.testing.assert_allclose(geo_act.calls[-1]["state"], ref_s1, atol=1e-6)


def test_zero_gt_mask_leakage_under_vllm_and_ext_caching() -> None:
    """Poisoned GT fields in obs must NEVER reach VLM, GeoExpert, or GeoAction."""
    vlm_clean, geo_exp_clean, geo_act_clean = (
        _MockVlm(mode="ext"),
        _MockGeoExpert(),
        _MockGeoAction(),
    )
    vlm_dirty, geo_exp_dirty, geo_act_dirty = (
        _MockVlm(mode="ext"),
        _MockGeoExpert(),
        _MockGeoAction(),
    )
    pol_clean = ThreeModuleVlaSimPolicy(
        vlm=vlm_clean, geo_expert=geo_exp_clean, geo_action=geo_act_clean
    )
    pol_dirty = ThreeModuleVlaSimPolicy(
        vlm=vlm_dirty, geo_expert=geo_exp_dirty, geo_action=geo_act_dirty
    )

    obs_clean = _make_obs()
    poison_mask = np.ones((48, 64), dtype=bool)
    obs_dirty = _make_obs(
        extra={
            "target_mask": poison_mask,
            "dest_mask": poison_mask,
            "robot_mask": poison_mask,
            "oracle_masks": np.ones((2, 48, 64), dtype=bool),
            "depth_m": np.ones((2, 48, 64), dtype=np.float32),
            "target_pos": [0.99, 0.99, 0.99],
            "dest_pos": [-0.50, 0.50, 0.10],
        }
    )

    c0 = pol_clean.predict_batch([obs_clean], ["c_leak"], [0], eval_seed=11)
    d0 = pol_dirty.predict_batch([obs_dirty], ["c_leak"], [0], eval_seed=11)
    np.testing.assert_array_equal(c0, d0)

    # VLM must receive oracle_masks=None and robot_masks=None; GeoExpert dest_masks=None.
    assert vlm_dirty.calls[0]["oracle_masks"] is None
    assert vlm_dirty.calls[0]["robot_masks"] is None
    assert geo_exp_dirty.calls[0]["dest_masks"] is None
    np.testing.assert_array_equal(
        geo_exp_dirty.calls[0]["active_masks"], geo_exp_clean.calls[0]["active_masks"]
    )
    np.testing.assert_array_equal(
        geo_act_dirty.calls[0]["points"], geo_act_clean.calls[0]["points"]
    )

    # Under ext_only + initial_only, gen=1 reuses static ext mask with zero extra VLM call.
    pol_dirty.predict_batch([obs_dirty], ["c_leak"], [1], eval_seed=11)
    assert len(vlm_dirty.calls) == 1
    assert geo_exp_dirty.calls[1]["masked_view_indices"] == (0,)


def test_policy_bridge_roundtrip_and_cli_parsing(tmp_path: Path) -> None:
    vlm, geo_exp, geo_act = _MockVlm(), _MockGeoExpert(), _MockGeoAction()
    pol = ThreeModuleVlaSimPolicy(
        vlm=vlm, geo_expert=geo_exp, geo_action=geo_act, exec_chunk=4, ode_steps=10
    )
    sock = tmp_path / "three_mod.sock"
    server, thread, endpoint = start_policy_bridge_server(pol, unix_socket=sock)
    try:
        client = RemoteVlaSimPolicy(endpoint)
        assert client.health() == {"status": "ok"}
        assert client.action_representation == EE_LOCAL_REPRESENTATION
        assert client.action_horizon == 8
        assert client.action_dim == 10
        assert client.exec_chunk == 4
        assert client.metadata["model_type"] == "ThreeModuleVlaSimPolicy"

        obs0 = _make_obs(ee_pos=(0.45, 0.0, 0.25))
        obs1 = _make_obs(ee_pos=(0.47, 0.01, 0.22))
        a0 = client.predict_batch([obs0], ["bridge_c0"], [0], eval_seed=5)
        a1 = client.predict_batch([obs1], ["bridge_c0"], [1], eval_seed=5)
        assert a0.shape == (1, 8, 10)
        assert a1.shape == (1, 8, 10)
        assert geo_exp.calls[1]["rgb"].shape == (3, 48, 64, 3)
    finally:
        stop_policy_bridge_server(server, thread, unix_socket=sock)

    parser = build_parser()
    args = parser.parse_args(
        [
            "--geo-expert-ckpt",
            "/tmp/geo_exp",
            "--geo-action-ckpt",
            "/tmp/geo_act",
            "--vlm-source",
            "vllm",
            "--vlm-url",
            "http://127.0.0.1:18904/v1",
            "--vlm-model",
            "Qwen3.8-27B",
            "--vlm-protocol",
            "dual_view",
            "--ode-steps",
            "10",
            "--precision",
            "bf16",
        ]
    )
    assert args.vlm_source == "vllm"
    assert args.vlm_protocol == "dual_view"
    assert args.ode_steps == 10
    assert args.precision == "bf16"
    assert args.exec_chunk is None  # defaults to 4 inside load_bridge_policy

    with pytest.raises(ValueError, match="not both"):
        load_bridge_policy(
            parser.parse_args(
                [
                    "--model",
                    "/tmp/m",
                    "--geo-expert-ckpt",
                    "/tmp/e",
                    "--geo-action-ckpt",
                    "/tmp/a",
                ]
            )
        )
    with pytest.raises(
        ValueError, match="both --geo-expert-ckpt and --geo-action-ckpt"
    ):
        load_bridge_policy(parser.parse_args(["--geo-expert-ckpt", "/tmp/e"]))
