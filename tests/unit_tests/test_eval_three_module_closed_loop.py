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

"""Unit tests for the unified 3-Module Decoupled 3D closed-loop evaluator."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from evaluations.cross_sim import contract, libero_robotiq_gripper
from evaluations.cross_sim import surface_oracle_probe as sop
from evaluations.cross_sim import vlm_scaling_probe as vsp
from evaluations.cross_sim.eval_three_module_closed_loop import (
    GeoActionRunner,
    GeoExpertRunner,
    MultiModalFrame,
    OnlineCausalContactModeTracker,
    OnlineV2ProprioHistory,
    ThreeModuleBundle,
    ThreeModuleEvalConfig,
    VlmGrounder,
    VlmQueryOutcome,
    VlmTriggerController,
    _acquire_and_plan_contact,
    _build_oracle_firewall_from_frames,
    _frames_to_arrays,
    _resolve_suite_and_camera_view,
    _run_geo_action_chunk_loop,
    apply_deterministic_extrinsic_jitter,
    build_geo_action_state,
    build_report,
    geo_expert_firewall_to_planner_inputs,
    grounding_to_mask,
    parse_args,
    populate_causal_surfel_channels,
    run_libero_episode,
    save_strict_json,
    summarize_episodes,
)
from examples.sft.build_geo_action_shards import (
    build_v2_causal_state,
    derive_causal_contact_modes,
)
from examples.sft.train_3d_expert import save_checkpoint as save_geo_expert_checkpoint
from examples.sft.train_geo_action import WeightEma, save_geo_action_checkpoint
from rlinf.models.embodiment.geo_action import (
    CONTACT_APPROACH,
    CONTACT_GRASP_CARRY,
    CONTACT_PUSH_PRESS,
    CONTACT_RELEASE,
    RAY_FEATURE_DIM,
    V2_STATE_DIM,
    GeoActionConfig,
    GeoActionPolicy,
)
from rlinf.models.embodiment.geo_expert import (
    OCC_FREE as GEO_OCC_FREE,
)
from rlinf.models.embodiment.geo_expert import (
    OCC_SURFACE as GEO_OCC_SURFACE,
)
from rlinf.models.embodiment.geo_expert import (
    OCC_UNKNOWN as GEO_OCC_UNKNOWN,
)
from rlinf.models.embodiment.geo_expert import (
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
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


def _make_lookat_ee2cam(cam_pos_ee: list[float], target_ee: list[float]) -> np.ndarray:
    cam = np.asarray(cam_pos_ee, dtype=np.float64)
    tgt = np.asarray(target_ee, dtype=np.float64)
    z_ax = tgt - cam
    z_ax /= np.linalg.norm(z_ax)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_ax, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot_c2e = np.column_stack((x_ax, y_ax, z_ax))
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot_c2e.T.astype(np.float32)
    mat[:3, 3] = (-(rot_c2e.T @ cam)).astype(np.float32)
    return mat


def _tiny_geo_expert_ckpt(tmp_path: Path, step: int = 2000) -> Path:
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
    torch.manual_seed(11)
    model = GeoExpert(cfg, load_pretrained=False)
    # Bias surface logits slightly at the grid center so test forward reliably yields surface hits.
    with torch.no_grad():
        model.unet.occ_head.bias[GEO_OCC_SURFACE] = 2.0
    return save_geo_expert_checkpoint(tmp_path / "geo_expert_run", step, model, cfg)


def _tiny_geo_action_ckpt(
    tmp_path: Path,
    step: int = 5000,
    *,
    num_rays: int = 0,
    state_dim: int = 5,
    ablate_zero_contact_mode: bool = False,
    ablate_zero_unc: bool = False,
    run_name: str = "geo_action_run",
) -> Path:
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
        num_rays=num_rays,
        state_dim=state_dim,
        num_t_samples=4,
        ablate_zero_contact_mode=ablate_zero_contact_mode,
        ablate_zero_unc=ablate_zero_unc,
    )
    torch.manual_seed(19)
    model = GeoActionPolicy(cfg)
    # Initialize action_out_proj with non-zero weights so multi-sample ODE produces valid rot6d & variance.
    with torch.no_grad():
        model.action_out_proj.weight.normal_(0.0, 0.05)
        model.action_out_proj.bias.copy_(
            torch.tensor([0.01, -0.01, 0.02, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3])
        )
    ema = WeightEma(model, decay=0.99)
    return save_geo_action_checkpoint(
        tmp_path / run_name, step, model, cfg, ema=ema, phase=2
    )


def test_geo_expert_checkpoint_load_firewall_and_planner_conversion(
    tmp_path: Path,
) -> None:
    """GeoExpert checkpoint loads offline, emits discrete (G, S), and remaps to planner frame."""
    ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    runner = GeoExpertRunner(ckpt, device="cpu", precision="fp32")
    assert runner.global_step == 2000
    assert runner.grid.dims == (16, 16, 16)

    h, w = 56, 56
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 255, size=(3, h, w, 3), dtype=np.uint8)
    intr = np.tile(np.array([56.0, 56.0, 28.0, 28.0], dtype=np.float32), (3, 1))
    ee2cam = np.stack(
        [
            _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]),
            _make_lookat_ee2cam([-0.04, 0.0, -0.18], [0.0, 0.0, 0.12]),
            _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.12]),
        ],
        axis=0,
    )
    active_masks = np.ones((3, h, w), dtype=bool)
    fw = runner.predict_firewall(
        rgb, intr, ee2cam, active_masks, num_surfels=128, pos_quantum_m=0.002
    )

    assert fw.occ_grid.shape == (16, 16, 16)
    assert fw.occ_grid.dtype == np.uint8
    assert fw.points.shape == (128, 12)
    assert fw.valid_mask.shape == (128,)
    assert int(fw.valid_mask.sum()) > 0
    assert fw.n_active_surfels > 0

    # Verify exact 2 mm position quantization and 162-direction spherical normal codebook membership.
    valid_pts = fw.points[fw.valid_mask]
    q_err = np.abs(valid_pts[:, 0:3] / 0.002 - np.rint(valid_pts[:, 0:3] / 0.002))
    assert float(q_err.max()) < 1e-4

    codebook = get_normal_codebook(torch.device("cpu")).numpy()
    dots = valid_pts[:, 3:6] @ codebook.T
    assert float(dots.max(axis=-1).min()) > 0.9999

    # Verify OCC enum remapping & EE-to-base transformation for contact planner.
    ee_p = np.array([0.45, -0.05, 0.30], dtype=np.float64)
    ee_r = np.diag([1.0, -1.0, -1.0])
    occ_base, s_tgt = geo_expert_firewall_to_planner_inputs(
        fw, ee_p, ee_r, voxel_size_m=0.0125
    )
    assert len(s_tgt.points) == fw.n_active_surfels
    assert int(np.sum(occ_base.target_surface)) > 0
    assert set(np.unique(occ_base.occ).tolist()).issubset(
        {sop.OCC_UNKNOWN, sop.OCC_FREE, sop.OCC_SURFACE}
    )


def test_geo_action_checkpoint_load_multisample_variance_and_decoding(
    tmp_path: Path,
) -> None:
    """GeoActionPolicy loads EMA checkpoint, computes K-sample variance, and decodes ee_local."""
    ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000)
    runner = GeoActionRunner(ckpt, device="cpu", precision="fp32")
    assert runner.global_step == 5000

    n_pts = 64
    pts = np.zeros((n_pts, 12), dtype=np.float32)
    pts[:24, 0:3] = np.linspace(-0.04, 0.04, 72, dtype=np.float32).reshape(24, 3)
    pts[:24, 2] += 0.14
    pts[:24, 5] = -1.0
    pts[:24, 7] = 1.0
    pts[:24, 10] = -0.10
    valid = np.zeros((n_pts,), dtype=bool)
    valid[:24] = True
    occ = np.full((16, 16, 16), GEO_OCC_UNKNOWN, dtype=np.uint8)
    occ[:, :, :8] = GEO_OCC_FREE
    occ[6:10, 6:10, 8] = GEO_OCC_SURFACE
    state, state_mask = build_geo_action_state(
        np.diag([1.0, -1.0, -1.0]), 0.08, task_intent="pick_d16"
    )

    chunk_a, var_a, ms_a = runner.predict_action_with_uncertainty(
        pts,
        valid,
        occ,
        state,
        state_mask=state_mask,
        num_samples=4,
        ode_steps=4,
        exec_horizon=4,
        seed=123,
    )
    chunk_b, var_b, _ = runner.predict_action_with_uncertainty(
        pts,
        valid,
        occ,
        state,
        state_mask=state_mask,
        num_samples=4,
        ode_steps=4,
        exec_horizon=4,
        seed=123,
    )
    assert chunk_a.shape == (8, 10)
    assert np.all(np.isfinite(chunk_a))
    assert ms_a >= 0.0
    assert var_a > 0.0
    assert np.allclose(chunk_a, chunk_b, atol=1e-6)
    assert math.isclose(var_a, var_b, rel_tol=1e-6, abs_tol=1e-9)

    # Verify exact ee_local_delta_pose6d -> world Panda TCP decoding with valid SO(3) rotations.
    anchor_p = np.array([0.50, 0.02, 0.28], dtype=np.float64)
    anchor_r = np.diag([1.0, -1.0, -1.0])
    decoded = contract.decode_d18_ee_local_for_panda(
        chunk_a,
        anchor_panda_pos=anchor_p,
        anchor_panda_rot=anchor_r,
        anchor_qpos=np.zeros(7, dtype=np.float64),
        expected_horizon=8,
    )
    assert decoded.target_positions is not None and decoded.target_rotations is not None
    assert decoded.target_positions.shape == (8, 3)
    assert decoded.target_rotations.shape == (8, 3, 3)
    dets = np.linalg.det(decoded.target_rotations)
    assert np.allclose(dets, 1.0, atol=1e-5)
    assert np.all(
        (decoded.gripper_closedness >= 0.0) & (decoded.gripper_closedness <= 1.0)
    )


def test_vlm_trigger_modes_and_event_uncertainty_logic() -> None:
    """Trigger controller obeys initial_only, periodic, and all event_uncertainty conditions."""
    # 1) initial_only: triggers at t=0 and only recovers on 0 active surfels.
    t_init = VlmTriggerController(mode="initial_only")
    assert t_init.should_query(step_idx=0) == (True, "initial")
    assert t_init.should_query(step_idx=1, n_active_surfels=50, action_var=9.0) == (
        False,
        None,
    )
    assert t_init.should_query(step_idx=2, n_active_surfels=0) == (
        True,
        "zero_active_surfels",
    )

    # 2) periodic: triggers at t=0, every refresh_every steps, and on 0 active surfels.
    t_per = VlmTriggerController(mode="periodic", refresh_every=3)
    assert t_per.should_query(step_idx=0) == (True, "initial")
    assert t_per.should_query(step_idx=1, n_active_surfels=10) == (False, None)
    assert t_per.should_query(step_idx=3, n_active_surfels=10) == (True, "periodic")
    assert t_per.should_query(step_idx=4, n_active_surfels=0) == (
        True,
        "zero_active_surfels",
    )

    # 3) event_uncertainty: hard events + edge-triggered subgoal + soft variance knob.
    t_ev = VlmTriggerController(
        mode="event_uncertainty", var_thresh=0.001, subgoal_thresh_m=0.02
    )
    assert t_ev.should_query(step_idx=0) == (True, "initial")
    assert t_ev.should_query(
        step_idx=1, n_active_surfels=40, goal_delta_norm_m=0.10, action_var=0.0002
    ) == (False, None)
    assert t_ev.should_query(step_idx=2, n_active_surfels=40, last_abstained=True) == (
        True,
        "abstain",
    )
    assert t_ev.should_query(step_idx=3, n_active_surfels=40, empty_grip_slip=True) == (
        True,
        "empty_grip_slip",
    )
    # Subgoal edge-triggers once when entering < 2 cm, does not spam while staying < 2 cm, re-arms after leaving.
    assert t_ev.should_query(
        step_idx=4, n_active_surfels=40, goal_delta_norm_m=0.015
    ) == (True, "subgoal_reached")
    assert t_ev.should_query(
        step_idx=5, n_active_surfels=40, goal_delta_norm_m=0.012
    ) == (False, None)
    assert t_ev.should_query(
        step_idx=6, n_active_surfels=40, goal_delta_norm_m=0.08
    ) == (False, None)
    assert t_ev.should_query(
        step_idx=7, n_active_surfels=40, goal_delta_norm_m=0.010
    ) == (True, "subgoal_reached")
    # Soft action variance knob.
    assert t_ev.should_query(
        step_idx=8, n_active_surfels=40, goal_delta_norm_m=0.10, action_var=0.0025
    ) == (True, "action_variance")

    dummy_out = VlmQueryOutcome(
        active_masks=np.zeros((2, 8, 8), dtype=bool),
        masked_view_indices=(0,),
        abstained=False,
        valid=True,
        vlm_calls=2,
        abstain_count=1,
        latency_ms=12.5,
        protocol_used="wrist_abstain_ext->ext_fallback",
    )
    t_ev.record_query("action_variance", dummy_out)
    t_ev.record_action_var(0.001)
    t_ev.record_action_var(0.003)
    s = t_ev.summary()
    assert s["vlm_calls"] == 2
    assert s["vlm_abstain_count"] == 1
    assert s["event_trigger_counts"] == {"action_variance": 1}
    assert math.isclose(s["mean_action_var"], 0.002, rel_tol=1e-6)


def test_vlm_grounder_protocols_and_mask_conversion() -> None:
    """VlmGrounder handles wrist_abstain_ext fallback, dual_view, and robot-mask exclusion."""
    rgb = np.zeros((2, 40, 60, 3), dtype=np.uint8)
    rob = np.zeros((2, 40, 60), dtype=bool)
    rob[0, 10:15, 20:25] = True

    # Verify grounding_to_mask excludes robot pixels and respects abstain.
    parsed_ok = vsp.parse_grounding_response(
        '{"bbox_2d": [200, 200, 600, 600]}', image_hw=(40, 60), allow_abstain=False
    )
    mask = grounding_to_mask(parsed_ok, (40, 60), robot_mask=rob[0])
    assert int(mask.sum()) > 0
    assert not bool(np.any(mask & rob[0]))

    parsed_abs = vsp.parse_grounding_response(
        '{"visible": false, "bbox_2d": null}', image_hw=(40, 60), allow_abstain=True
    )
    assert int(grounding_to_mask(parsed_abs, (40, 60)).sum()) == 0

    # Mock vLLM transport: wrist_closeup abstains -> automatic fallback to ext_only.
    grounder = VlmGrounder(
        source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        protocol="wrist_abstain_ext",
    )
    responses = [
        ('{"visible": false, "bbox_2d": null, "grasp_point": null}', 15.0, None),
        ('{"bbox_2d": [250, 250, 500, 500]}', 10.0, None),
    ]
    with mock.patch.object(vsp, "_post_chat", side_effect=responses):
        res = grounder.query(rgb, "Pick up the red mug.", robot_masks=rob)

    assert res.vlm_calls == 2
    assert res.abstain_count == 1
    assert res.masked_view_indices == (0,)
    assert res.valid and not res.abstained
    assert int(res.active_masks[0].sum()) > 0
    assert int(res.active_masks[1].sum()) == 0
    assert math.isclose(res.latency_ms, 25.0, rel_tol=1e-6)


def test_extrinsic_jitter_determinism_bounds_and_noop() -> None:
    """Extrinsic jitter is deterministic per (seed, key), valid SO(3), and exact no-op at zero."""
    base = np.stack([np.eye(4, dtype=np.float32) for _ in range(3)], axis=0)
    base[0, :3, 3] = np.array([0.1, -0.2, 0.5], dtype=np.float32)

    noop = apply_deterministic_extrinsic_jitter(
        base, rot_deg=0.0, trans_cm=0.0, seed=42, key="ep_0"
    )
    assert np.array_equal(noop, base)

    j1 = apply_deterministic_extrinsic_jitter(
        base, rot_deg=2.0, trans_cm=1.5, seed=42, key="ep_0"
    )
    j2 = apply_deterministic_extrinsic_jitter(
        base, rot_deg=2.0, trans_cm=1.5, seed=42, key="ep_0"
    )
    j3 = apply_deterministic_extrinsic_jitter(
        base, rot_deg=2.0, trans_cm=1.5, seed=42, key="ep_1"
    )
    assert np.array_equal(j1, j2)
    assert not np.allclose(j1, j3)

    for v in range(3):
        r_rel = j1[v, :3, :3] @ base[v, :3, :3].T
        assert np.allclose(r_rel @ r_rel.T, np.eye(3), atol=1e-5)
        assert math.isclose(float(np.linalg.det(r_rel)), 1.0, abs_tol=1e-5)
        cos_ang = np.clip(0.5 * (float(np.trace(r_rel)) - 1.0), -1.0, 1.0)
        ang_deg = math.degrees(math.acos(cos_ang))
        assert ang_deg <= 2.001
        dt_cm = np.abs(j1[v, :3, 3] - base[v, :3, 3]) * 100.0
        assert float(dt_cm.max()) <= 1.501

    with pytest.raises(ValueError):
        apply_deterministic_extrinsic_jitter(
            base, rot_deg=-1.0, trans_cm=0.0, seed=0, key="bad"
        )


def test_online_causal_contact_mode_parity_with_shard_builder() -> None:
    """OnlineCausalContactModeTracker matches build_geo_action_shards.derive_causal_contact_modes bit-for-bit."""
    widths = np.array(
        [0.085, 0.084, 0.055, 0.052, 0.052, 0.072, 0.080], dtype=np.float64
    )
    ee_pos = np.array(
        [
            [0.40, 0.0, 0.30],
            [0.45, 0.0, 0.15],
            [0.45, 0.0, 0.05],
            [0.45, 0.0, 0.15],
            [0.55, 0.1, 0.15],
            [0.55, 0.1, 0.10],
            [0.55, 0.1, 0.20],
        ],
        dtype=np.float64,
    )
    tgt_pos = np.array(
        [
            [0.45, 0.0, 0.04],
            [0.45, 0.0, 0.04],
            [0.45, 0.0, 0.04],
            [0.45, 0.0, 0.14],
            [0.55, 0.1, 0.14],
            [0.55, 0.1, 0.09],
            [0.55, 0.1, 0.06],
        ],
        dtype=np.float64,
    )
    dst_pos = np.tile(np.array([[0.55, 0.1, 0.05]], dtype=np.float64), (len(widths), 1))

    offline = derive_causal_contact_modes(
        widths, ee_pos, tgt_pos, dst_pos, task_intent="pnp_general"
    )
    tracker = OnlineCausalContactModeTracker(task_intent="pnp_general")
    online = []
    for t in range(len(widths)):
        m, _ = tracker.update(
            grip_width_m=float(widths[t]),
            ee_pos_base=ee_pos[t],
            target_pos_base=tgt_pos[t],
            dest_pos_base=dst_pos[t],
        )
        online.append(m)
    assert online == offline.tolist()
    assert online[0] == CONTACT_APPROACH
    assert CONTACT_GRASP_CARRY in online
    assert online[-1] == CONTACT_RELEASE

    push_tracker = OnlineCausalContactModeTracker(task_intent="push_to_target")
    m_push, slip = push_tracker.update(
        grip_width_m=0.0, ee_pos_base=ee_pos[0], target_pos_base=tgt_pos[0]
    )
    assert m_push == CONTACT_PUSH_PRESS and not slip

    # Verify causal goal flow population zeroes inactive surfels and computes exact EE delta.
    pts = np.zeros((4, 12), dtype=np.float32)
    pts[0, 0:3] = [0.0, 0.0, 0.12]
    pts[0, 7] = 1.0
    pts[1, 0:3] = [0.05, 0.0, 0.12]
    pts[1, 7] = 0.0
    valid = np.array([True, True, False, False], dtype=bool)
    t_ee = np.eye(4, dtype=np.float64)
    pts_out, gnorm = populate_causal_surfel_channels(
        pts,
        valid,
        t_ee_base=t_ee,
        target_pos_base=np.array([0.0, 0.0, 0.12]),
        goal_pos_base=np.array([0.0, 0.0, 0.26]),
        contact_mode=CONTACT_GRASP_CARRY,
    )
    assert math.isclose(gnorm, 0.14, abs_tol=1e-6)
    assert np.allclose(pts_out[0, 8:11], [0.0, 0.0, 0.14], atol=1e-5)
    assert pts_out[0, 11] == float(CONTACT_GRASP_CARRY)
    assert np.allclose(pts_out[1, 8:12], 0.0)


def test_closed_loop_chunk_driver_soft_uncertainty_requery(tmp_path: Path) -> None:
    """End-to-end 3-module chunk loop triggers soft action-variance VLM refresh cleanly."""
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000)
    cfg = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="ext_only",
        vlm_trigger="event_uncertainty",
        vlm_var_thresh=0.0,  # Force soft action-variance trigger on chunk >= 1.
        uncertainty_samples=4,
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:9999/v1",
            vlm_model="qwen3.5",
            protocol="ext_only",
        ),
        geo_expert=GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32"),
        geo_action=GeoActionRunner(act_ckpt, device="cpu", precision="fp32"),
        grid=VoxelGrid(
            origin=(-0.10, -0.10, 0.02), voxel_size=0.0125, dims=(16, 16, 16)
        ),
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    h, w = 56, 56
    ee_p = np.array([0.45, 0.0, 0.30], dtype=np.float64)
    ee_r = np.diag([1.0, -1.0, -1.0])
    t_ee = np.eye(4, dtype=np.float64)
    t_ee[:3, :3] = ee_r
    t_ee[:3, 3] = ee_p
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)
    c2b0 = t_ee @ np.linalg.inv(ec0)
    c2b1 = t_ee @ np.linalg.inv(ec1)

    def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
        f0 = MultiModalFrame(
            rgb=np.full((h, w, 3), 128, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b0,
        )
        f1 = MultiModalFrame(
            rgb=np.full((h, w, 3), 128, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b1,
        )
        return f0, f1

    trigger = VlmTriggerController(mode="event_uncertainty", var_thresh=0.0)
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}

    with mock.patch.object(
        vsp,
        "_post_chat",
        return_value=('{"bbox_2d": [100, 100, 900, 900]}', 5.0, None),
    ):
        diag = _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=trigger,
            prompt="Pick up the mug.",
            case_id="smoke_case",
            task_intent="pick_d16",
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=_cap,
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=lambda: np.array([0.45, 0.0, 0.18]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=lambda chunk, h_exec: (h_exec, False),
            latencies=latencies,
        )

    assert diag["chunks_executed"] == 2
    assert diag["steps_executed"] == 8
    vlm_s = trigger.summary()
    assert vlm_s["vlm_calls"] >= 2
    assert "initial" in vlm_s["event_trigger_counts"]
    assert "action_variance" in vlm_s["event_trigger_counts"]
    assert vlm_s["mean_action_var"] is not None and vlm_s["mean_action_var"] > 0.0


def test_strict_json_report_schema_and_cli_suite_resolution(tmp_path: Path) -> None:
    """Strict finite JSON report handles NaN sanitization, complete schema, and CLI aliases."""
    assert _resolve_suite_and_camera_view("libero", "d18_aligned", None, None) == (
        "all",
        "d18_aligned",
    )
    assert _resolve_suite_and_camera_view(
        "libero", "libero_spatial", None, "d18_aligned"
    ) == ("libero_spatial", "d18_aligned")
    assert _resolve_suite_and_camera_view(
        "maniskill3", "single_cube", None, "native"
    ) == ("single_cube", "native")

    args = parse_args(
        [
            "--env",
            "mujoco_dp",
            "--suite",
            "stacking_blocks",
            "--geo-source",
            "oracle",
            "--vlm-source",
            "oracle_mask",
            "--action-source",
            "geo_action",
            "--target-dz-cm",
            "15.0",
            "--extrinsic-jitter-deg",
            "2.0",
            "--extrinsic-jitter-cm",
            "1.0",
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    assert args.env == "mujoco_dp"
    assert args.suite == "stacking_blocks"
    assert args.target_dz_cm == 15.0

    cfg = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="oracle",
        vlm_source="oracle_mask",
        action_source="contact_planner",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(source="oracle_mask"),
        geo_expert=None,
        geo_action=None,
        grid=VoxelGrid.fine_grasp(),
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )
    episodes = [
        {
            "case_id": "c0",
            "suite": "libero_spatial",
            "target_object": "bowl",
            "prompt": "Pick up the bowl.",
            "metrics": {
                "strict_success": True,
                "failure_bucket": "success",
                "failure_detail": "success",
            },
            "latency_ms": {
                "geo_ms": 12.0,
                "vlm_ms": None,
                "action_ms": 4.0,
                "geo_samples": [12.0],
                "vlm_samples": [],
                "action_samples": [4.0],
                "wall_s": 1.2,
            },
            "vlm": {
                "vlm_calls": 1,
                "vlm_abstain_count": 0,
                "event_trigger_counts": {"initial": 1},
                "mean_action_var": 0.0001,
            },
            "diagnostics": {"abstain": False, "nan_probe": float("nan")},
        },
        {
            "case_id": "c1",
            "suite": "libero_spatial",
            "target_object": "mug",
            "prompt": "Pick up the mug.",
            "metrics": {
                "strict_success": False,
                "failure_bucket": "grasp_slip",
                "failure_detail": "below_lift_threshold",
            },
            "latency_ms": {
                "geo_ms": 14.0,
                "vlm_ms": 20.0,
                "action_ms": 6.0,
                "geo_samples": [14.0],
                "vlm_samples": [20.0],
                "action_samples": [6.0],
                "wall_s": 1.5,
            },
            "vlm": {
                "vlm_calls": 3,
                "vlm_abstain_count": 1,
                "event_trigger_counts": {"initial": 1, "action_variance": 2},
                "mean_action_var": 0.0005,
            },
            "diagnostics": {"abstain": False},
        },
    ]
    report = build_report(cfg, bundle, episodes, panel_sha256="deadbeef")
    out_path = tmp_path / "strict_report.json"
    save_strict_json(out_path, report)

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["policy_metadata"]["geo_source"] == "oracle"
    assert loaded["policy_metadata"]["vlm_source"] == "oracle_mask"
    assert loaded["policy_metadata"]["action_source"] == "contact_planner"
    assert loaded["summary"]["trials"] == 2
    assert loaded["summary"]["strict_success"] == 1
    assert loaded["summary"]["strict_success_rate"] == 0.5
    assert loaded["summary"]["vlm_calls_per_ep"] == 2.0
    assert loaded["summary"]["event_trigger_counts"] == {
        "initial": 2,
        "action_variance": 2,
    }
    assert loaded["episodes"][0]["diagnostics"]["nan_probe"] is None
    assert summarize_episodes([])["trials"] == 0


def test_p0_zero_gt_leakage_under_vllm_and_geo_expert(tmp_path: Path) -> None:
    """Under --vlm-source vllm --geo-source geo_expert, ZERO simulator GT pose or dest_mask is used."""
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000)
    cfg = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite="pnp_general",
        task_suite="pnp_general",
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="wrist_abstain_ext",
        vlm_trigger="initial_only",
        uncertainty_samples=2,
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    ge_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:9999/v1",
            vlm_model="qwen3.5",
            protocol="wrist_abstain_ext",
        ),
        geo_expert=ge_runner,
        geo_action=GeoActionRunner(act_ckpt, device="cpu", precision="fp32"),
        grid=ge_runner.grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    h, w = 56, 56
    ee_p = np.array([0.45, 0.0, 0.30], dtype=np.float64)
    ee_r = np.diag([1.0, -1.0, -1.0])
    t_ee = np.eye(4, dtype=np.float64)
    t_ee[:3, :3] = ee_r
    t_ee[:3, 3] = ee_p
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)
    c2b0 = t_ee @ np.linalg.inv(ec0)
    c2b1 = t_ee @ np.linalg.inv(ec1)

    # Simulator frames carry full True target_mask & dest_mask to prove neither leaks under vllm.
    def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
        f0 = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.ones((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b0,
        )
        f1 = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.ones((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b1,
        )
        return f0, f1

    def _forbid_gt_target() -> np.ndarray:
        raise AssertionError("GT target pose leaked under --vlm-source vllm!")

    def _forbid_gt_dest() -> np.ndarray | None:
        raise AssertionError("GT dest pose leaked under --vlm-source vllm!")

    dest_masks_seen: list[object] = []
    orig_lift = ge_runner.lift_and_export

    def _spy_lift(*args: object, **kwargs: object) -> object:
        dest_masks_seen.append(kwargs.get("dest_masks"))
        return orig_lift(*args, **kwargs)  # type: ignore[arg-type]

    trigger = VlmTriggerController(mode="initial_only")
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}

    # Step 0 target: wrist abstains -> ext returns unparseable (0 active surfels, tests None tgt_b path).
    # Step 0 dest: ext dest query also returns unparseable -> proves ZERO simulator dm_arr leakage.
    # Step 1 target: wrist returns valid box -> proves no stale wrist mask reuse & predicts target cleanly.
    responses = [
        ('{"visible": false, "bbox_2d": null}', 5.0, None),
        ("not valid json", 5.0, None),
        ("not valid json", 5.0, None),
        ('{"visible": true, "bbox_2d": [100, 100, 900, 900]}', 5.0, None),
    ]
    with (
        mock.patch.object(vsp, "_post_chat", side_effect=responses),
        mock.patch.object(ge_runner, "lift_and_export", side_effect=_spy_lift),
    ):
        diag = _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=trigger,
            prompt="Pick up the mug and place in basket.",
            case_id="zero_gt_leak",
            task_intent="pnp_general",
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=_cap,
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=_forbid_gt_target,
            get_dest_pos_base_fn=_forbid_gt_dest,
            execute_chunk_fn=lambda chunk, h_exec: (h_exec, False),
            latencies=latencies,
        )

    assert diag["chunks_executed"] == 2
    assert len(dest_masks_seen) >= 2
    assert all(dm is None for dm in dest_masks_seen)
    assert trigger.vlm_abstain_count == 1
    assert "zero_active_surfels" in trigger.event_trigger_counts


def test_p0_wrist_abstain_ext_hover_and_no_stale_wrist_reuse(tmp_path: Path) -> None:
    """wrist_abstain_ext grounding on wrist view at t=0 computes wrist_ray_plane hover without abstain."""
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    cfg = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="wrist_abstain_ext",
        vlm_trigger="initial_only",
        action_source="contact_planner",
        max_points=64,
        precision="fp32",
        device="cpu",
    )
    ge_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:9999/v1",
            vlm_model="qwen3.5",
            protocol="wrist_abstain_ext",
        ),
        geo_expert=ge_runner,
        geo_action=None,
        grid=ge_runner.grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    h, w = 56, 56
    ee_state = {
        "pos": np.array([0.45, 0.0, 0.35], dtype=np.float64),
        "rot": np.diag([1.0, -1.0, -1.0]),
    }

    def _make_cam(cam_pos_b: np.ndarray, tgt_b: np.ndarray) -> np.ndarray:
        z_ax = tgt_b - cam_pos_b
        z_ax /= np.linalg.norm(z_ax)
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(z_ax, up))) > 0.95:
            up = np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(z_ax, up)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        c2b = np.eye(4, dtype=np.float64)
        c2b[:3, :3] = np.column_stack((x_ax, y_ax, z_ax))
        c2b[:3, 3] = cam_pos_b
        return c2b

    tgt_b = np.array([0.50, 0.0, 0.06], dtype=np.float64)
    ext_c2b = _make_cam(np.array([0.05, 0.35, 0.55]), tgt_b)

    def _cap_ext(need_depth: bool = False) -> MultiModalFrame:
        return MultiModalFrame(
            rgb=np.full((h, w, 3), 100, dtype=np.uint8),
            depth_m=None,
            target_mask=np.zeros((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=ext_c2b,
        )

    def _cap_wri(need_depth: bool = False) -> MultiModalFrame:
        w_pos = ee_state["pos"] + np.array([0.0, -0.02, -0.02])
        return MultiModalFrame(
            rgb=np.full((h, w, 3), 100, dtype=np.uint8),
            depth_m=None,
            target_mask=np.zeros((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=_make_cam(w_pos, tgt_b),
        )

    def _move(p_b: np.ndarray, r_b: np.ndarray, g: float, n: int, tol: float) -> bool:
        ee_state["pos"] = p_b.copy()
        ee_state["rot"] = r_b.copy()
        return False

    trigger = VlmTriggerController(mode="initial_only")
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}

    # Wrist succeeds at t=0 (view 0 stays empty!), then at hover (after EE moved) triggers fresh query
    # instead of projecting stale t=0 wrist pixels.
    with mock.patch.object(
        vsp,
        "_post_chat",
        return_value=(
            '{"visible": true, "bbox_2d": [200, 200, 800, 800], "grasp_point": [500, 500]}',
            6.0,
            None,
        ),
    ):
        outcome, diag = _acquire_and_plan_contact(
            bundle=bundle,
            trigger=trigger,
            prompt="Pick up the bowl.",
            case_id="wrist_hover_case",
            capture_ext_fn=_cap_ext,
            capture_wrist_fn=_cap_wri,
            move_ee_base_fn=_move,
            get_ee_pose_base_fn=lambda: (ee_state["pos"], ee_state["rot"]),
            geom=sop.GripperGeometry(),
            latencies=latencies,
        )

    assert diag.get("hover_source") == "wrist_ray_plane"
    assert outcome.abstain_reason != "abstain_no_feasible_contact:no_target_mask"
    assert trigger.vlm_calls >= 2
    assert "zero_active_surfels" in trigger.event_trigger_counts


def test_p0_libero_gripper_width_signature_and_p1_oracle_mask_and_shared_jitter(
    tmp_path: Path,
) -> None:
    """Verify LIBERO pad_geom_ids contract, oracle masked_view_indices, and shared wrist jitter."""
    # 1) Verify run_libero_episode passes (env, obs, robot_uid=..., pad_geom_ids=...) cleanly.
    act_ckpt = _tiny_geo_action_ckpt(tmp_path, step=100)
    cfg = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="oracle",
        vlm_source="oracle_mask",
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=1,
        ode_steps=2,
        max_points=64,
        max_steps=1,
        precision="fp32",
        device="cpu",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(source="oracle_mask"),
        geo_expert=None,
        geo_action=GeoActionRunner(act_ckpt, device="cpu", precision="fp32"),
        grid=VoxelGrid(
            origin=(-0.10, -0.10, 0.02), voxel_size=0.0125, dims=(16, 16, 16)
        ),
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    fake_obs = {
        "robot0_eef_pos": np.array([0.45, 0.0, 0.30], dtype=np.float64),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "robot0_joint_pos": np.zeros(7, dtype=np.float64),
    }

    class _FakeSim:
        class model:
            @staticmethod
            def body_name2id(_name: str) -> int:
                return 0

        class data:
            body_xpos = np.zeros((1, 3), dtype=np.float64)
            body_xmat = np.eye(3, dtype=np.float64).reshape(1, 9)

    class _FakeInner:
        sim = _FakeSim()

    class _FakeEnv:
        env = _FakeInner()

        def step(self, _act: object) -> tuple[dict[str, np.ndarray], float, bool, dict]:
            return fake_obs, 0.0, False, {}

        def close(self) -> None:
            pass

    fake_frame = MultiModalFrame(
        rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        depth_m=np.full((16, 16), 0.3, dtype=np.float64),
        target_mask=np.ones((16, 16), dtype=bool),
        dest_mask=np.zeros((16, 16), dtype=bool),
        robot_mask=np.zeros((16, 16), dtype=bool),
        intrinsics=(16.0, 16.0, 8.0, 8.0),
        cam2base_cv=np.eye(4, dtype=np.float64),
    )
    gw_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _spy_gw(*args: object, **kwargs: object) -> float:
        # Assert exact required positional + keyword signature of get_libero_gripper_width_m.
        assert len(args) == 2
        assert kwargs["pad_geom_ids"] == (11, 12)
        assert "robot_uid" in kwargs
        gw_calls.append((args, kwargs))
        return 0.085

    fake_bench = mock.MagicMock()
    fake_bench.get_task_init_states.return_value = [np.zeros(4)]
    fake_libero = mock.MagicMock()
    fake_libero.benchmark.get_benchmark_dict.return_value = {
        "libero_spatial": lambda: fake_bench
    }
    fake_libero.get_libero_path.return_value = "/tmp"
    case = {
        "case_id": "lib_sig_0",
        "suite": "libero_spatial",
        "task_id": 0,
        "init_idx": 0,
        "bddl_rel": "dummy.bddl",
        "target_object": "bowl",
        "all_objects": ["bowl"],
        "prompt": "Pick up the bowl.",
    }
    with (
        mock.patch.dict(
            "sys.modules",
            {
                "libero": mock.MagicMock(libero=fake_libero),
                "libero.libero": fake_libero,
            },
        ),
        mock.patch("evaluations.cross_sim.libero_env._ensure_libero_importable"),
        mock.patch(
            "evaluations.cross_sim.libero_env._make_libero_env",
            return_value=_FakeEnv(),
        ),
        mock.patch(
            "evaluations.cross_sim.libero_env._reset_libero_episode",
            return_value=fake_obs,
        ),
        mock.patch(
            "evaluations.cross_sim.libero_env._resolve_gripper_finger_geom_ids",
            return_value=({1}, {2}),
        ),
        mock.patch(
            "evaluations.cross_sim.libero_env._resolve_object_geom_ids",
            return_value={3},
        ),
        mock.patch(
            "evaluations.cross_sim.surface_oracle_probe._resolve_libero_robot_geom_ids",
            return_value={4},
        ),
        mock.patch(
            "evaluations.cross_sim.libero_env._get_libero_body_pos",
            return_value=np.array([0.45, 0.0, 0.10]),
        ),
        mock.patch(
            "evaluations.cross_sim.libero_env._check_libero_gripper_contact",
            return_value=False,
        ),
        mock.patch.object(
            libero_robotiq_gripper,
            "resolve_libero_pad_geom_ids",
            return_value=(11, 12),
        ),
        mock.patch.object(
            libero_robotiq_gripper, "get_libero_gripper_width_m", side_effect=_spy_gw
        ),
        mock.patch(
            "evaluations.cross_sim.eval_three_module_closed_loop._capture_libero_multimodal",
            return_value=fake_frame,
        ),
    ):
        rec = run_libero_episode(case, bundle)
    assert rec["metrics"]["failure_bucket"] != "sim_or_policy_error", rec["metrics"]
    assert len(gw_calls) >= 2

    # 2) Verify P1-5: unmasked view 1 cannot outvote masked view 0 in _build_oracle_firewall_from_frames.
    grid = VoxelGrid(origin=(-0.10, -0.10, 0.02), voxel_size=0.01, dims=(20, 20, 24))
    ec0 = _make_lookat_ee2cam([0.0, 0.0, -0.20], [0.0, 0.0, 0.12])
    ec1 = _make_lookat_ee2cam([0.01, 0.0, -0.18], [0.0, 0.0, 0.12])
    d_patch = np.full((32, 32), 0.32, dtype=np.float64)
    f_ext = MultiModalFrame(
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        depth_m=d_patch,
        target_mask=np.ones((32, 32), dtype=bool),
        dest_mask=np.zeros((32, 32), dtype=bool),
        robot_mask=np.zeros((32, 32), dtype=bool),
        intrinsics=(32.0, 32.0, 16.0, 16.0),
        cam2base_cv=np.linalg.inv(ec0.astype(np.float64)),
    )
    f_wri = MultiModalFrame(
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        depth_m=np.full((32, 32), 0.30, dtype=np.float64),
        target_mask=np.zeros((32, 32), dtype=bool),
        dest_mask=np.zeros((32, 32), dtype=bool),
        robot_mask=np.zeros((32, 32), dtype=bool),
        intrinsics=(32.0, 32.0, 16.0, 16.0),
        cam2base_cv=np.linalg.inv(ec1.astype(np.float64)),
    )
    act_m = np.stack((np.ones((32, 32), dtype=bool), np.zeros((32, 32), dtype=bool)))
    fw_masked = _build_oracle_firewall_from_frames(
        [f_ext, f_wri],
        ee2cam=np.stack((ec0, ec1), axis=0),
        intrinsics=np.tile(
            np.array([32.0, 32.0, 16.0, 16.0], dtype=np.float32), (2, 1)
        ),
        active_masks=act_m,
        dest_masks=None,
        grid=grid,
        max_points=256,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
        masked_view_indices=(0,),
    )
    assert fw_masked.n_active_surfels > 0

    # 3) Verify P2: shared wrist calibration error across wrist_0 and wrist_1.
    _, _, ee2cam_j, _, _, _ = _frames_to_arrays(
        [f_ext, f_wri, f_wri],
        np.eye(4, dtype=np.float64),
        jitter_deg=2.0,
        jitter_cm=1.5,
        seed=7,
        jitter_key="shared_cam",
        camera_keys=("ext", "wrist", "wrist"),
    )
    assert np.allclose(ee2cam_j[1], ee2cam_j[2], atol=1e-6)
    assert not np.allclose(ee2cam_j[0], ee2cam_j[1])


def test_coarse_hover_on_empty_triggers_once_and_logs_counts() -> None:
    """Opt-in --coarse-hover-on-empty moves into the 5 mm box once when t=0 surfels < 20."""
    from evaluations.cross_sim.eval_three_module_closed_loop import (
        GeoFirewallOutput,
        ThreeModuleBundle,
        ThreeModuleEvalConfig,
        _run_geo_action_chunk_loop,
        parse_args,
    )

    parsed = parse_args(
        [
            "--env",
            "libero",
            "--suite",
            "libero_spatial",
            "--out-json",
            "/tmp/out.json",
            "--coarse-hover-on-empty",
        ]
    )
    assert parsed.coarse_hover_on_empty is True

    class _FakeGeoExpert:
        def __init__(self) -> None:
            self.calls = 0

        def predict_firewall(
            self, *args: object, **kwargs: object
        ) -> GeoFirewallOutput:
            self.calls += 1
            n_act = 2 if self.calls == 1 else 120
            pts = np.zeros((16, 12), dtype=np.float32)
            pts[: min(n_act, 16), 2] = 0.12
            pts[: min(n_act, 16), 6] = 1.0
            valid = np.zeros((16,), dtype=bool)
            valid[: min(n_act, 16)] = True
            return GeoFirewallOutput(
                occ_grid=np.zeros((8, 8, 8), dtype=np.uint8),
                points=pts,
                valid_mask=valid,
                semantic_label=np.zeros((16,), dtype=np.uint8),
                grid=VoxelGrid(
                    origin=(-0.16, -0.16, -0.04), voxel_size=0.005, dims=(64, 64, 64)
                ),
                n_active_surfels=n_act,
                n_dest_surfels=0,
                latency_ms=1.0,
            )

    class _FakeGeoAction:
        def predict_action_with_uncertainty(
            self, *args: object, **kwargs: object
        ) -> tuple[np.ndarray, float, float]:
            return np.zeros((8, 10), dtype=np.float32), 0.0, 1.0

    cam2base = np.eye(4, dtype=np.float64)
    cam2base[:3, 3] = np.array([0.5, 0.0, 0.5], dtype=np.float64)
    t_mask = np.zeros((32, 32), dtype=bool)
    t_mask[12:20, 12:20] = True
    fake_frame = MultiModalFrame(
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        depth_m=None,
        target_mask=t_mask,
        dest_mask=np.zeros((32, 32), dtype=bool),
        robot_mask=np.zeros((32, 32), dtype=bool),
        intrinsics=(32.0, 32.0, 16.0, 16.0),
        cam2base_cv=cam2base,
    )
    cfg = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="geo_expert",
        vlm_source="oracle_mask",
        action_source="geo_action",
        coarse_hover_on_empty=True,
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        grid=VoxelGrid(
            origin=(-0.16, -0.16, -0.04), voxel_size=0.005, dims=(64, 64, 64)
        ),
        codebook=np.zeros((64, 3), dtype=np.float64),
        vlm=mock.MagicMock(),
        geo_expert=_FakeGeoExpert(),
        geo_action=_FakeGeoAction(),
    )
    moves: list[tuple[np.ndarray, np.ndarray]] = []
    fake_hover = (
        np.array([0.45, 0.0, 0.27], dtype=np.float64),
        np.eye(3, dtype=np.float64),
        {"hover_source": "two_ray_triangulation"},
    )
    with mock.patch(
        "evaluations.cross_sim.eval_three_module_closed_loop._compute_hover_pose_any_view",
        return_value=fake_hover,
    ):
        diag = _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=VlmTriggerController(mode="initial_only"),
            prompt="pick up bowl",
            case_id="hover_test",
            task_intent="pick_d16",
            max_steps=4,
            max_gripper_width_m=0.085,
            capture_views_fn=lambda need_depth: (fake_frame, fake_frame),
            get_d18_ee_pose_base_fn=lambda: (
                np.array([0.2, 0.0, 0.4], dtype=np.float64),
                np.eye(3, dtype=np.float64),
            ),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=lambda: np.array([0.5, 0.0, 0.05]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=lambda raw, h: (4, True),
            latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
            move_ee_base_fn=lambda p, r, g, n, tol: (moves.append((p, r)) or False),
            get_panda_ee_pose_base_fn=lambda: (
                np.array([0.2, 0.0, 0.4], dtype=np.float64),
                np.eye(3, dtype=np.float64),
            ),
        )
    assert len(moves) == 1
    assert diag["coarse_hover_used"] is True
    assert diag["coarse_hover_source"] == "two_ray_triangulation"
    assert diag["active_surfels_before_hover"] == 2
    assert diag["active_surfels_after_hover"] == 120


def test_online_v2_proprio_history_parity_and_causality() -> None:
    """OnlineV2ProprioHistory matches build_v2_causal_state bit-for-bit across all 15 dims."""
    max_w = 0.0868
    ee_rots = [
        np.diag([1.0, -1.0, -1.0]),
        np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        np.diag([1.0, -1.0, -1.0]),
        np.eye(3, dtype=np.float64),
        np.diag([-1.0, 1.0, -1.0]),
    ]
    ee_pos = np.array(
        [
            [0.40, 0.00, 0.30],
            [0.45, 0.02, 0.25],
            [0.65, -0.05, 0.10],  # >0.15 m jump from t=0 to test [-0.15, 0.15] clip
            [0.66, -0.04, 0.11],
            [0.66, -0.04, 0.22],
        ],
        dtype=np.float64,
    )
    widths = np.array([0.0868, 0.0700, 0.0434, 0.0400, 0.0820], dtype=np.float64)
    state_masks_raw = np.ones((len(widths), 8), dtype=np.float32)
    actions_raw = np.zeros((len(widths), 8), dtype=np.float64)
    actions_raw[:, -1] = [0.15, 0.55, 0.90, 0.85, 0.05]

    tracker = OnlineV2ProprioHistory(
        task_intent="pnp_general", max_gripper_width_m=max_w
    )
    for t in range(len(widths)):
        t_ee = np.eye(4, dtype=np.float64)
        t_ee[:3, :3] = ee_rots[t]
        t_ee[:3, 3] = ee_pos[t]
        ref_s, ref_m = build_v2_causal_state(
            t,
            t_ee,
            ee_pos,
            widths,
            state_masks_raw,
            actions_raw,
            max_gripper_width_m=max_w,
            upright_lock=0.0,
            has_dest=True,
            is_push=False,
        )
        got_s, got_m = tracker.update(ee_rots[t], ee_pos[t], float(widths[t]))
        assert got_s.shape == (V2_STATE_DIM,) and got_s.dtype == np.float32
        assert got_m.shape == (V2_STATE_DIM,) and got_m.dtype == np.float32
        assert np.array_equal(got_s, ref_s), f"Mismatch at t={t}: {got_s} vs {ref_s}"
        assert np.array_equal(got_m, ref_m), f"Mask mismatch at t={t}"
        tracker.record_grip_cmd(float(actions_raw[t, -1]))

    # Verify static task-intent flags and NaN gripper width masking.
    rim_s, rim_m = OnlineV2ProprioHistory(task_intent="rim_grasp_pick").update(
        np.diag([1.0, -1.0, -1.0]), ee_pos[0], float("nan")
    )
    assert rim_s[12] == 1.0 and rim_s[13] == 0.0 and rim_s[14] == 0.0
    assert np.all(rim_m[3:7] == 0.0) and rim_m[10] == 0.0
    assert np.all(rim_m[0:3] == 1.0) and np.all(rim_m[12:15] == 1.0)

    push_s, _ = OnlineV2ProprioHistory(task_intent="push_to_target").update(
        np.diag([1.0, -1.0, -1.0]), ee_pos[0], 0.02
    )
    assert push_s[12] == 0.0 and push_s[13] == 1.0 and push_s[14] == 1.0

    close_s, _ = OnlineV2ProprioHistory(task_intent="drawer_close").update(
        np.diag([1.0, -1.0, -1.0]), ee_pos[0], 0.02
    )
    assert close_s[13] == 1.0 and close_s[14] == 1.0

    pick_s, _ = OnlineV2ProprioHistory(task_intent="pick_d16").update(
        np.diag([1.0, -1.0, -1.0]), ee_pos[0], 0.08
    )
    assert pick_s[12] == 0.0 and pick_s[13] == 0.0 and pick_s[14] == 0.0


def test_v2_geo_action_closed_loop_rays_empty_box_and_zero_vllm_leakage(
    tmp_path: Path,
) -> None:
    """v2 loop emits calibrated rays when fine box is empty, never leaks om_arr under vllm, and keeps v1 intact."""
    # 1) Verify _build_oracle_firewall_from_frames clip_to_grid drops out-of-box targets for v2 while keeping v1.
    grid = VoxelGrid(origin=(-0.10, -0.10, 0.02), voxel_size=0.01, dims=(20, 20, 20))
    ec0 = _make_lookat_ee2cam([0.0, 0.0, -0.20], [0.0, 0.0, 0.65])
    ec1 = _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.65])
    h, w = 32, 32
    far_depth = np.full(
        (h, w), 0.85, dtype=np.float64
    )  # z_ee ~ 0.65 m > grid max 0.22 m
    f_ext = MultiModalFrame(
        rgb=np.full((h, w, 3), 100, dtype=np.uint8),
        depth_m=far_depth,
        target_mask=np.ones((h, w), dtype=bool),
        dest_mask=np.ones((h, w), dtype=bool),
        robot_mask=np.zeros((h, w), dtype=bool),
        intrinsics=(32.0, 32.0, 16.0, 16.0),
        cam2base_cv=np.linalg.inv(ec0.astype(np.float64)),
    )
    f_wri = MultiModalFrame(
        rgb=np.full((h, w, 3), 100, dtype=np.uint8),
        depth_m=far_depth,
        target_mask=np.ones((h, w), dtype=bool),
        dest_mask=np.ones((h, w), dtype=bool),
        robot_mask=np.zeros((h, w), dtype=bool),
        intrinsics=(32.0, 32.0, 16.0, 16.0),
        cam2base_cv=np.linalg.inv(ec1.astype(np.float64)),
    )
    codebook = get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)
    intr_pair = np.tile(np.array([32.0, 32.0, 16.0, 16.0], dtype=np.float32), (2, 1))
    ec_pair = np.stack((ec0, ec1), axis=0)
    full_masks = np.ones((2, h, w), dtype=bool)

    fw_v1 = _build_oracle_firewall_from_frames(
        [f_ext, f_wri],
        ee2cam=ec_pair,
        intrinsics=intr_pair,
        active_masks=full_masks,
        dest_masks=None,
        grid=grid,
        max_points=128,
        codebook=codebook,
        clip_to_grid=False,
    )
    fw_v2 = _build_oracle_firewall_from_frames(
        [f_ext, f_wri],
        ee2cam=ec_pair,
        intrinsics=intr_pair,
        active_masks=full_masks,
        dest_masks=None,
        grid=grid,
        max_points=128,
        codebook=codebook,
        clip_to_grid=True,
    )
    assert fw_v1.n_active_surfels > 0
    assert fw_v2.n_active_surfels == 0

    # 2) End-to-end v2 chunk loop: empty fine box + vllm ext_only + event_uncertainty refresh.
    v2_ckpt = _tiny_geo_action_ckpt(
        tmp_path,
        step=7000,
        num_rays=32,
        state_dim=V2_STATE_DIM,
        ablate_zero_contact_mode=True,
        ablate_zero_unc=True,
        run_name="geo_action_v2_run",
    )
    v2_runner = GeoActionRunner(v2_ckpt, device="cpu", precision="fp32")
    assert v2_runner.num_rays == 32
    assert v2_runner.state_dim == V2_STATE_DIM

    cfg_v2 = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite="pnp_general",
        task_suite="pnp_general",
        geo_source="oracle",
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="ext_only",
        vlm_trigger="event_uncertainty",
        vlm_var_thresh=0.0,
        uncertainty_samples=4,
        action_source="geo_action",
        geo_action_ckpt=v2_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        coarse_hover_on_empty=False,
        precision="fp32",
        device="cpu",
    )
    bundle_v2 = ThreeModuleBundle(
        cfg=cfg_v2,
        vlm=VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:9999/v1",
            vlm_model="qwen3.5",
            protocol="ext_only",
        ),
        geo_expert=None,
        geo_action=v2_runner,
        grid=grid,
        codebook=codebook,
    )

    ee_p = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ee_r = np.eye(3, dtype=np.float64)
    seen_calls: list[dict[str, object]] = []
    orig_predict = v2_runner.predict_action_with_uncertainty

    def _spy_predict(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, float, float]:
        rt = kwargs.get("ray_tokens")
        rv = kwargs.get("ray_valid")
        seen_calls.append(
            {
                "state": np.array(args[3], copy=True),
                "ray_tokens": np.array(rt, copy=True) if rt is not None else None,
                "ray_valid": np.array(rv, copy=True) if rv is not None else None,
            }
        )
        return orig_predict(*args, **kwargs)  # type: ignore[arg-type]

    def _forbid_gt_target() -> np.ndarray:
        raise AssertionError("GT target pose leaked under vllm!")

    def _forbid_gt_dest() -> np.ndarray | None:
        raise AssertionError("GT dest pose leaked under vllm!")

    # Chunk 0: target VLM returns valid ext bbox, dest VLM returns invalid JSON -> proves ZERO dm_arr leakage.
    # Chunk 1: target VLM returns invalid JSON -> proves ZERO om_arr leakage (0 valid rays!).
    responses = [
        ('{"bbox_2d": [200, 200, 500, 500]}', 5.0, None),
        ("not valid json", 5.0, None),
        ("not valid json", 5.0, None),
    ]
    executed_chunks: list[np.ndarray] = []

    def _exec_rec(raw: np.ndarray, h_exec: int) -> tuple[int, bool]:
        executed_chunks.append(np.array(raw, copy=True))
        return h_exec, False

    trigger = VlmTriggerController(mode="event_uncertainty", var_thresh=0.0)
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}

    with (
        mock.patch.object(vsp, "_post_chat", side_effect=responses),
        mock.patch.object(
            v2_runner, "predict_action_with_uncertainty", side_effect=_spy_predict
        ),
    ):
        diag_v2 = _run_geo_action_chunk_loop(
            bundle=bundle_v2,
            trigger=trigger,
            prompt="Pick up the red mug and place in basket.",
            case_id="v2_empty_box_test",
            task_intent="pnp_general",
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=lambda need_depth: (f_ext, f_wri),
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.0434,
            get_fallback_target_base_fn=_forbid_gt_target,
            get_dest_pos_base_fn=_forbid_gt_dest,
            execute_chunk_fn=_exec_rec,
            latencies=latencies,
        )

    assert diag_v2["chunks_executed"] == 2
    assert diag_v2["min_active_surfels"] == 0
    assert diag_v2["coarse_hover_used"] is False
    assert diag_v2["mean_valid_rays"] > 0.0
    assert len(seen_calls) == 2

    # Chunk 0: valid rays from ext view ONLY (zero wrist mask & zero dest mask leakage).
    c0_state = seen_calls[0]["state"]
    c0_rt = seen_calls[0]["ray_tokens"]
    c0_rv = seen_calls[0]["ray_valid"]
    assert isinstance(c0_state, np.ndarray) and c0_state.shape == (V2_STATE_DIM,)
    assert math.isclose(float(c0_state[6]), 0.5, abs_tol=1e-5)  # 1 - 0.0434/0.0868
    assert c0_state[13] == 1.0  # static pnp_general has_dest without peeking GT dest
    assert isinstance(c0_rt, np.ndarray) and c0_rt.shape == (32, RAY_FEATURE_DIM)
    assert isinstance(c0_rv, np.ndarray) and c0_rv.shape == (32,)
    assert int(c0_rv.sum()) > 0
    assert np.all(c0_rt[c0_rv, 6] == 0.0)  # is_wrist == 0 (ext_only)
    assert np.all(c0_rt[c0_rv, 7] == 1.0)  # is_target == 1
    assert np.all(c0_rt[c0_rv, 8] == 0.0)  # is_dest == 0 (zero dest_mask leak)

    # Chunk 1: VLM failed -> ray_valid MUST be all-False despite full-True om_arr!
    c1_rv = seen_calls[1]["ray_valid"]
    assert isinstance(c1_rv, np.ndarray) and int(c1_rv.sum()) == 0
    # Chunk 1 last_grip_cmd matches exact clipped final gripper command from chunk 0.
    c1_state = seen_calls[1]["state"]
    expected_cmd0 = float(np.clip(executed_chunks[0][3, -1], 0.0, 1.0))
    assert isinstance(c1_state, np.ndarray)
    assert math.isclose(float(c1_state[6]), expected_cmd0, abs_tol=1e-6)

    # 2b) Verify soft action-variance VLM refresh recomputes ray_tokens within the same chunk.
    near_depth = np.full(
        (h, w), 0.32, dtype=np.float64
    )  # z_ee ~ 0.12 m inside fine box
    f_ext_near = MultiModalFrame(
        rgb=f_ext.rgb,
        depth_m=near_depth,
        target_mask=np.ones((h, w), dtype=bool),
        dest_mask=np.zeros((h, w), dtype=bool),
        robot_mask=np.zeros((h, w), dtype=bool),
        intrinsics=f_ext.intrinsics,
        cam2base_cv=f_ext.cam2base_cv,
    )
    f_wri_near = MultiModalFrame(
        rgb=f_wri.rgb,
        depth_m=near_depth,
        target_mask=np.ones((h, w), dtype=bool),
        dest_mask=np.zeros((h, w), dtype=bool),
        robot_mask=np.zeros((h, w), dtype=bool),
        intrinsics=f_wri.intrinsics,
        cam2base_cv=f_wri.cam2base_cv,
    )
    refresh_calls: list[np.ndarray] = []

    def _spy_refresh(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, float, float]:
        rt = kwargs.get("ray_tokens")
        assert isinstance(rt, np.ndarray)
        refresh_calls.append(np.array(rt, copy=True))
        chunk_out, _, ms_out = orig_predict(*args, **kwargs)  # type: ignore[arg-type]
        # Low var on chunk 0 so chunk 1 starts without querying VLM; high var on chunk 1 first pass -> refresh!
        forced_var = 0.0 if len(refresh_calls) == 1 else 0.5
        return chunk_out, forced_var, ms_out

    cfg_ref = dataclasses.replace(cfg_v2, vlm_var_thresh=0.1)
    bundle_ref = dataclasses.replace(bundle_v2, cfg=cfg_ref)
    ref_responses = [
        ('{"bbox_2d": [100, 100, 350, 350]}', 5.0, None),
        ('{"bbox_2d": [700, 700, 850, 850]}', 5.0, None),
        ('{"bbox_2d": [550, 550, 800, 800]}', 5.0, None),
    ]
    ref_trigger = VlmTriggerController(mode="event_uncertainty", var_thresh=0.1)
    with (
        mock.patch.object(vsp, "_post_chat", side_effect=ref_responses),
        mock.patch.object(
            v2_runner, "predict_action_with_uncertainty", side_effect=_spy_refresh
        ),
    ):
        _run_geo_action_chunk_loop(
            bundle=bundle_ref,
            trigger=ref_trigger,
            prompt="Pick up the mug.",
            case_id="v2_refresh_rays_test",
            task_intent="pnp_general",
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=lambda need_depth: (f_ext_near, f_wri_near),
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=_forbid_gt_target,
            get_dest_pos_base_fn=_forbid_gt_dest,
            execute_chunk_fn=lambda raw, h_exec: (h_exec, False),
            latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
        )
    assert len(refresh_calls) == 3  # chunk 0, chunk 1 pre-refresh, chunk 1 post-refresh
    assert "action_variance" in ref_trigger.event_trigger_counts
    assert np.allclose(refresh_calls[0], refresh_calls[1])  # static ext reuse
    assert not np.allclose(
        refresh_calls[1], refresh_calls[2]
    )  # recomputed after VLM refresh

    # 3) Verify v1 checkpoint (num_rays=0, state_dim=5) still works identically with zero rays.
    v1_ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000, run_name="geo_action_v1_run")
    v1_runner = GeoActionRunner(v1_ckpt, device="cpu", precision="fp32")
    assert v1_runner.num_rays == 0
    assert v1_runner.state_dim == 5

    v1_kwargs_seen: list[dict[str, object]] = []
    orig_v1_pred = v1_runner.predict_action_with_uncertainty

    def _spy_v1(*args: object, **kwargs: object) -> tuple[np.ndarray, float, float]:
        v1_kwargs_seen.append(dict(kwargs))
        return orig_v1_pred(*args, **kwargs)  # type: ignore[arg-type]

    cfg_v1 = ThreeModuleEvalConfig(
        env="libero",
        suite="libero_spatial",
        task_suite="libero_spatial",
        geo_source="oracle",
        vlm_source="oracle_mask",
        action_source="geo_action",
        geo_action_ckpt=v1_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=4,
        precision="fp32",
        device="cpu",
    )
    bundle_v1 = ThreeModuleBundle(
        cfg=cfg_v1,
        vlm=VlmGrounder(source="oracle_mask"),
        geo_expert=None,
        geo_action=v1_runner,
        grid=grid,
        codebook=codebook,
    )
    with mock.patch.object(
        v1_runner, "predict_action_with_uncertainty", side_effect=_spy_v1
    ):
        diag_v1 = _run_geo_action_chunk_loop(
            bundle=bundle_v1,
            trigger=VlmTriggerController(mode="initial_only"),
            prompt="Pick up the mug.",
            case_id="v1_compat_test",
            task_intent="pick_d16",
            max_steps=4,
            max_gripper_width_m=0.0868,
            capture_views_fn=lambda need_depth: (f_ext, f_wri),
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=lambda: np.array([0.0, 0.0, 0.65]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=lambda raw, h_exec: (h_exec, False),
            latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
        )
    assert diag_v1["chunks_executed"] == 1
    assert diag_v1["mean_valid_rays"] == 0.0
    assert diag_v1["mean_active_surfels"] > 0.0  # v1 keeps out-of-box target surfels
    assert len(v1_kwargs_seen) == 1
    assert "ray_tokens" not in v1_kwargs_seen[0]
    assert "ray_valid" not in v1_kwargs_seen[0]

    # 4) Regression test for P1/P2 fixes:
    #    - v2 ckpt saved with ablate_zero_unc=False & ablate_zero_contact_mode=False STILL zeroes
    #      pts_ready[:, 6] (unc) and pts_ready[:, 11] (contact_mode) in live eval.
    #    - step_obs_buffer keeps OnlineV2ProprioHistory at exact 15 Hz single-step cadence under exec_horizon=4.
    #    - oracle_mask with dest_pos_b=None sets has_dest=0.0 even for _DEST_INTENTS.
    v2_no_ablate_ckpt = _tiny_geo_action_ckpt(
        tmp_path,
        step=7100,
        num_rays=16,
        state_dim=V2_STATE_DIM,
        ablate_zero_contact_mode=False,
        ablate_zero_unc=False,
        run_name="geo_action_v2_no_ablate",
    )
    v2_na_runner = GeoActionRunner(v2_no_ablate_ckpt, device="cpu", precision="fp32")
    cfg_p1 = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite="pnp_general",
        task_suite="pnp_general",
        geo_source="oracle",
        vlm_source="oracle_mask",
        action_source="geo_action",
        geo_action_ckpt=v2_no_ablate_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    bundle_p1 = ThreeModuleBundle(
        cfg=cfg_p1,
        vlm=VlmGrounder(source="oracle_mask"),
        geo_expert=None,
        geo_action=v2_na_runner,
        grid=grid,
        codebook=codebook,
    )
    ee_traj = np.array(
        [[0.40 + 0.01 * t, -0.05 + 0.005 * t, 0.25 - 0.004 * t] for t in range(9)],
        dtype=np.float64,
    )
    grip_traj = np.array(
        [0.086, 0.080, 0.070, 0.055, 0.042, 0.040, 0.039, 0.038, 0.038],
        dtype=np.float64,
    )
    rot_fixed = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    sim_t = [0]
    buf: list[tuple[np.ndarray, float, float | None]] = []
    seen_p1: list[tuple[np.ndarray, np.ndarray]] = []
    orig_na_pred = v2_na_runner.predict_action_with_uncertainty

    def _spy_p1(*args: object, **kwargs: object) -> tuple[np.ndarray, float, float]:
        seen_p1.append((np.array(args[0], copy=True), np.array(args[3], copy=True)))
        return orig_na_pred(*args, **kwargs)  # type: ignore[arg-type]

    def _exec_p1(raw: np.ndarray, h_exec: int) -> tuple[int, bool]:
        for k in range(h_exec):
            sim_t[0] += 1
            if k < h_exec - 1:
                buf.append(
                    (
                        ee_traj[sim_t[0]].copy(),
                        float(grip_traj[sim_t[0]]),
                        float(np.clip(raw[k, -1], 0.0, 1.0)),
                    )
                )
        return h_exec, False

    orig_oracle_builder = _build_oracle_firewall_from_frames

    def _build_with_nonzero_unc(*args: object, **kwargs: object) -> object:
        fw_out = orig_oracle_builder(*args, **kwargs)  # type: ignore[arg-type]
        fw_out.points[fw_out.valid_mask, 6] = 0.6667  # simulate GeoExpert unc_bin
        return fw_out

    with (
        mock.patch(
            "evaluations.cross_sim.eval_three_module_closed_loop._build_oracle_firewall_from_frames",
            side_effect=_build_with_nonzero_unc,
        ),
        mock.patch.object(
            v2_na_runner, "predict_action_with_uncertainty", side_effect=_spy_p1
        ),
    ):
        _run_geo_action_chunk_loop(
            bundle=bundle_p1,
            trigger=VlmTriggerController(mode="initial_only"),
            prompt="Pick up mug and place in basket.",
            case_id="v2_p1_parity_test",
            task_intent="pnp_general",
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=lambda need_depth: (f_ext_near, f_wri_near),
            get_d18_ee_pose_base_fn=lambda: (ee_traj[sim_t[0]], rot_fixed),
            get_gripper_width_fn=lambda: float(grip_traj[sim_t[0]]),
            get_fallback_target_base_fn=lambda: np.array([0.0, 0.0, 0.12]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=_exec_p1,
            latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
            step_obs_buffer=buf,
        )
    assert len(seen_p1) == 2
    for pts_in, st_in in seen_p1:
        assert np.all(pts_in[:, 6] == 0.0)  # unc zeroed even when ablate_zero_unc=False
        assert np.all(
            pts_in[:, 11] == 0.0
        )  # contact_mode zeroed even when ablate_zero_contact_mode=False
        assert st_in[13] == 0.0  # oracle_mask + dest_pos_b=None -> has_dest=0.0
    # Chunk 1 (sim_t=4): state MUST match exact 15 Hz single-step history [t=2, t=3, t=4], NOT [0, 0, 4]!
    st_c1 = seen_p1[1][1]
    exp_w = np.clip(grip_traj[[2, 3, 4]] / 0.0868, 0.0, 1.0).astype(np.float32)
    assert np.allclose(st_c1[3:6], exp_w, atol=1e-6)
    assert math.isclose(float(st_c1[10]), float(exp_w[2] - exp_w[1]), abs_tol=1e-6)
    exp_delta = (rot_fixed.T @ (ee_traj[4] - ee_traj[2])).astype(np.float32)
    assert np.allclose(st_c1[7:10], exp_delta, atol=1e-6)
    assert math.isclose(
        float(st_c1[11]), float(np.linalg.norm(exp_delta)), abs_tol=1e-6
    )


def test_vlm_dest_grounding_prompt_and_query_dest() -> None:
    """build_protocol_request(target_role='dest') and VlmGrounder.query_dest ground destinations cleanly."""
    rgb = np.zeros((2, 40, 60, 3), dtype=np.uint8)
    prompt = "Pick up the red mug and place it in the wooden basket."

    tgt_payload, tgt_view, tgt_abs = vsp.build_protocol_request(
        "ext_only", rgb, prompt, "qwen3.5"
    )
    dst_payload, dst_view, dst_abs = vsp.build_protocol_request(
        "ext_only", rgb, prompt, "qwen3.5", target_role="dest"
    )
    assert tgt_view == 0 and dst_view == 0
    assert tgt_abs is False and dst_abs is False
    tgt_txt = tgt_payload["messages"][-1]["content"][-1]["text"]
    dst_txt = dst_payload["messages"][-1]["content"][-1]["text"]
    assert "target object" in tgt_txt
    assert "destination" in dst_txt and prompt in dst_txt
    assert dst_txt != tgt_txt

    with pytest.raises(ValueError, match="target_role"):
        vsp.build_protocol_request("ext_only", rgb, prompt, "qwen3.5", target_role="x")

    # Oracle source returns safe empty no-op with 0 calls.
    oracle_vlm = VlmGrounder(source="oracle_mask")
    oracle_res = oracle_vlm.query_dest(rgb, prompt)
    assert oracle_res.vlm_calls == 0 and not oracle_res.valid
    assert not bool(np.any(oracle_res.active_masks))

    # vLLM source grounds ext view 0 and excludes robot pixels.
    rob = np.zeros((2, 40, 60), dtype=bool)
    rob[0, 20:30, 30:40] = True
    vlm = VlmGrounder(
        source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        protocol="wrist_abstain_ext",
    )
    captured_payloads: list[dict[str, object]] = []

    def _fake_chat(
        _opener: object, _url: str, payload: dict[str, object], _timeout: float
    ) -> tuple[str, float, str | None]:
        captured_payloads.append(payload)
        return ('{"bbox_2d": [500, 500, 900, 900]}', 8.5, None)

    with mock.patch.object(vsp, "_post_chat", side_effect=_fake_chat):
        res = vlm.query_dest(rgb, prompt, robot_masks=rob)

    assert len(captured_payloads) == 1
    assert "destination" in str(captured_payloads[0])
    assert res.vlm_calls == 1 and res.valid and not res.abstained
    assert res.masked_view_indices == (0,)
    assert int(res.active_masks[0].sum()) > 0
    assert int(res.active_masks[1].sum()) == 0
    assert not bool(np.any(res.active_masks[0] & rob[0]))
    assert math.isclose(res.latency_ms, 8.5, rel_tol=1e-6)


@pytest.mark.parametrize(
    ("task_intent", "prompt"),
    [
        ("pnp_general", "Pick up the red mug and place it in the wooden basket."),
        ("stacking_blocks", "Stack the red cube on top of the green cube."),
        ("push_to_target", "Push the blue block onto the green target mat."),
    ],
)
def test_vllm_dest_grounding_flows_to_geo_expert_and_rays_without_gt_leak(
    tmp_path: Path,
    task_intent: str,
    prompt: str,
) -> None:
    """Multi-object destination tasks ground dest via live VLM once, zero GT leak, flowing to GeoExpert & rays."""
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(
        tmp_path,
        step=7000,
        num_rays=32,
        state_dim=V2_STATE_DIM,
        ablate_zero_contact_mode=True,
        ablate_zero_unc=True,
        run_name=f"geo_action_{task_intent}",
    )
    ge_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    ga_runner = GeoActionRunner(act_ckpt, device="cpu", precision="fp32")
    cfg = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite=task_intent,
        task_suite=task_intent,
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="wrist_abstain_ext",
        vlm_trigger="initial_only",
        uncertainty_samples=2,
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=VlmGrounder(
            source="vllm",
            vlm_url="http://127.0.0.1:9999/v1",
            vlm_model="qwen3.5",
            protocol="wrist_abstain_ext",
        ),
        geo_expert=ge_runner,
        geo_action=ga_runner,
        grid=ge_runner.grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    h, w = 56, 56
    ee_p = np.array([0.45, 0.0, 0.30], dtype=np.float64)
    ee_r = np.diag([1.0, -1.0, -1.0])
    t_ee = np.eye(4, dtype=np.float64)
    t_ee[:3, :3] = ee_r
    t_ee[:3, 3] = ee_p
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)
    c2b0 = t_ee @ np.linalg.inv(ec0)
    c2b1 = t_ee @ np.linalg.inv(ec1)

    # Simulator frames carry full-True GT masks to verify VLM sub-boxes replace them (zero GT leak).
    def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
        f0 = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.ones((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b0,
        )
        f1 = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.ones((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b1,
        )
        return f0, f1

    def _forbid_gt_target() -> np.ndarray:
        raise AssertionError("GT target pose leaked under --vlm-source vllm!")

    def _forbid_gt_dest() -> np.ndarray | None:
        raise AssertionError("GT dest pose leaked under --vlm-source vllm!")

    fw_calls: list[dict[str, object]] = []
    orig_predict_fw = ge_runner.predict_firewall

    def _spy_predict_fw(*args: object, **kwargs: object) -> object:
        fw_out = orig_predict_fw(*args, **kwargs)  # type: ignore[arg-type]
        dm = kwargs.get("dest_masks")
        fw_calls.append(
            {
                "dest_masks": np.array(dm, copy=True) if dm is not None else None,
                "dest_views": kwargs.get("dest_masked_view_indices"),
                "n_active": fw_out.n_active_surfels,  # type: ignore[attr-defined]
                "n_dest": fw_out.n_dest_surfels,  # type: ignore[attr-defined]
            }
        )
        return fw_out

    ray_calls: list[tuple[np.ndarray, np.ndarray]] = []
    orig_predict_act = ga_runner.predict_action_with_uncertainty

    def _spy_predict_act(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, float, float]:
        rt = kwargs.get("ray_tokens")
        rv = kwargs.get("ray_valid")
        assert isinstance(rt, np.ndarray) and isinstance(rv, np.ndarray)
        ray_calls.append((np.array(rt, copy=True), np.array(rv, copy=True)))
        return orig_predict_act(*args, **kwargs)  # type: ignore[arg-type]

    chat_prompts: list[str] = []

    def _fake_post_chat(
        _opener: object, _url: str, payload: dict[str, object], _timeout: float
    ) -> tuple[str, float, str | None]:
        msgs = payload["messages"]
        assert isinstance(msgs, list)
        text = str(msgs[-1]["content"][-1]["text"])
        chat_prompts.append(text)
        if "destination" in text:
            # Small non-overlapping ext-view destination sub-box (distinct from full-True GT dest_mask).
            return ('{"bbox_2d": [550, 550, 850, 850]}', 4.0, None)
        # Active target grounded on wrist view 1 (split-view: active on view 1, dest on view 0).
        return (
            '{"visible": true, "bbox_2d": [100, 100, 450, 450], "grasp_point": [275, 275]}',
            5.0,
            None,
        )

    trigger = VlmTriggerController(mode="initial_only")
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}

    with (
        mock.patch.object(vsp, "_post_chat", side_effect=_fake_post_chat),
        mock.patch.object(ge_runner, "predict_firewall", side_effect=_spy_predict_fw),
        mock.patch.object(
            ga_runner, "predict_action_with_uncertainty", side_effect=_spy_predict_act
        ),
    ):
        diag = _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=trigger,
            prompt=prompt,
            case_id=f"dest_flow_{task_intent}",
            task_intent=task_intent,
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=_cap,
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=_forbid_gt_target,
            get_dest_pos_base_fn=_forbid_gt_dest,
            execute_chunk_fn=lambda raw, h_exec: (h_exec, False),
            latencies=latencies,
        )

    assert diag["chunks_executed"] == 2
    # Destination queried strictly ONCE at t=0 and cached across chunk 1.
    dest_prompts = [p for p in chat_prompts if "destination" in p]
    assert len(dest_prompts) == 1
    assert prompt in dest_prompts[0]
    assert trigger.event_trigger_counts["dest_initial"] == 1

    # dest_masks flowed into predict_firewall on every chunk, strictly from VLM sub-box (not GT ones).
    assert len(fw_calls) == 2
    for call in fw_calls:
        dm = call["dest_masks"]
        assert isinstance(dm, np.ndarray)
        assert call["dest_views"] == (0,)
        assert 0 < int(dm[0].sum()) < h * w  # strict sub-box, zero GT full-True leak
        assert int(dm[1].sum()) == 0
    # Split-view lift on chunk 0 (active on wrist view 1, dest on ext view 0) yields BOTH surfels.
    assert int(fw_calls[0]["n_active"]) > 0
    assert int(fw_calls[0]["n_dest"]) > 0

    # extract_calibrated_ray_tokens received dest_masks and emitted dest rays (is_dest=1) on both chunks.
    assert len(ray_calls) == 2
    rt0, rv0 = ray_calls[0]
    assert bool(np.any(rt0[rv0, 7] == 1.0))  # target rays present
    assert bool(np.any(rt0[rv0, 8] == 1.0))  # destination rays present
    rt1, rv1 = ray_calls[1]
    assert bool(np.any(rt1[rv1, 8] == 1.0))  # cached static ext dest rays persist


@pytest.mark.parametrize(
    "task_intent",
    ["pick_d16", "drawer_open", "drawer_close", "rim_grasp_pick"],
)
def test_single_target_tasks_do_not_query_dest(
    tmp_path: Path,
    task_intent: str,
) -> None:
    """Single-target and drawer tasks never invoke VLM destination grounding under --vlm-source vllm."""
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(
        tmp_path,
        step=7000,
        num_rays=16,
        state_dim=V2_STATE_DIM,
        run_name=f"geo_action_{task_intent}",
    )
    ge_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    ga_runner = GeoActionRunner(act_ckpt, device="cpu", precision="fp32")
    cfg = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite="drawer_open_close" if "drawer" in task_intent else task_intent,
        task_suite="drawer_open_close" if "drawer" in task_intent else task_intent,
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        vlm_protocol="ext_only",
        vlm_trigger="initial_only",
        uncertainty_samples=1,
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=4,
        ode_steps=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    vlm = VlmGrounder(
        source="vllm",
        vlm_url="http://127.0.0.1:9999/v1",
        vlm_model="qwen3.5",
        protocol="ext_only",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=vlm,
        geo_expert=ge_runner,
        geo_action=ga_runner,
        grid=ge_runner.grid,
        codebook=get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64),
    )

    h, w = 56, 56
    ee_p = np.array([0.45, 0.0, 0.30], dtype=np.float64)
    ee_r = np.diag([1.0, -1.0, -1.0])
    t_ee = np.eye(4, dtype=np.float64)
    t_ee[:3, :3] = ee_r
    t_ee[:3, 3] = ee_p
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.04, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)
    c2b0 = t_ee @ np.linalg.inv(ec0)
    c2b1 = t_ee @ np.linalg.inv(ec1)

    def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
        f = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.ones((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=c2b0,
        )
        return f, dataclasses.replace(f, cam2base_cv=c2b1)

    fw_dests: list[object] = []
    orig_fw = ge_runner.predict_firewall

    def _spy_fw(*args: object, **kwargs: object) -> object:
        fw_dests.append(kwargs.get("dest_masks"))
        return orig_fw(*args, **kwargs)  # type: ignore[arg-type]

    ray_dest_flags: list[bool] = []
    orig_act = ga_runner.predict_action_with_uncertainty

    def _spy_act(*args: object, **kwargs: object) -> tuple[np.ndarray, float, float]:
        rt = kwargs.get("ray_tokens")
        rv = kwargs.get("ray_valid")
        assert isinstance(rt, np.ndarray) and isinstance(rv, np.ndarray)
        ray_dest_flags.append(bool(np.any(rt[rv, 8] > 0.5)))
        return orig_act(*args, **kwargs)  # type: ignore[arg-type]

    trigger = VlmTriggerController(mode="initial_only")
    with (
        mock.patch.object(
            vsp,
            "_post_chat",
            return_value=('{"bbox_2d": [200, 200, 700, 700]}', 4.0, None),
        ) as mock_chat,
        mock.patch.object(
            vlm, "query_dest", side_effect=AssertionError("query_dest must not run")
        ),
        mock.patch.object(ge_runner, "predict_firewall", side_effect=_spy_fw),
        mock.patch.object(
            ga_runner, "predict_action_with_uncertainty", side_effect=_spy_act
        ),
    ):
        _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=trigger,
            prompt="Pick up the mug.",
            case_id=f"single_{task_intent}",
            task_intent=task_intent,
            max_steps=8,
            max_gripper_width_m=0.0868,
            capture_views_fn=_cap,
            get_d18_ee_pose_base_fn=lambda: (ee_p, ee_r),
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=lambda: np.array([0.45, 0.0, 0.18]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=lambda raw, h_exec: (h_exec, False),
            latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
        )

    assert mock_chat.call_count == 1
    assert "dest_initial" not in trigger.event_trigger_counts
    assert trigger.vlm_calls == 1
    assert all(dm is None for dm in fw_dests)
    assert not any(ray_dest_flags)
