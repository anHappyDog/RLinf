# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the cross-simulator zero-shot evaluation contract."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    PANDA_TO_D18_EE_ROT,
    LiftHoldTracker,
    check_state_bounds,
    compute_panel_sha256,
    decode_d18_ee_local_for_panda,
    encode_panda_targets_to_d18_ee_local,
    exact_mcnemar_p,
    make_policy_obs,
    verify_panel_digest,
    wilson_ci,
)
from evaluations.cross_sim.libero_env import (
    _resample_chunk_for_20hz,
    libero_language_to_pickup_prompt,
)


def test_panda_d18_roundtrip_so3_and_translation():
    assert np.isclose(np.linalg.det(PANDA_TO_D18_EE_ROT), 1.0)
    rng = np.random.default_rng(7)
    anchor_pos = np.array([0.12, -0.04, 0.25], dtype=np.float64)
    anchor_rot = Rotation.from_euler("xyz", [3.1, 0.12, -0.4]).as_matrix()

    tgt_pos = anchor_pos[None, :] + rng.uniform(-0.08, 0.08, size=(8, 3))
    tgt_rots = np.stack(
        [
            anchor_rot
            @ Rotation.from_euler("xyz", rng.uniform(-0.2, 0.2, 3)).as_matrix()
            for _ in range(8)
        ],
        axis=0,
    )
    grip = np.linspace(0.0, 1.0, 8)

    chunk = encode_panda_targets_to_d18_ee_local(
        tgt_pos,
        tgt_rots,
        grip,
        anchor_panda_pos=anchor_pos,
        anchor_panda_rot=anchor_rot,
    )
    assert chunk.shape == (8, 10)
    decoded = decode_d18_ee_local_for_panda(
        chunk,
        anchor_panda_pos=anchor_pos,
        anchor_panda_rot=anchor_rot,
        anchor_qpos=np.zeros(7),
        expected_horizon=8,
    )
    assert np.allclose(decoded.target_positions, tgt_pos, atol=1e-5)
    assert np.allclose(decoded.target_rotations, tgt_rots, atol=1e-5)
    assert np.allclose(decoded.gripper_closedness, grip, atol=1e-5)


def test_d18_local_axes_align_with_panda_world_motion():
    panda_rot = np.diag([1.0, -1.0, -1.0])
    anchor_pos = np.array([0.0, 0.0, 0.30])
    raw = np.zeros((8, 10), dtype=np.float32)
    raw[:, 0] = 0.02  # +x_d18 -> -y_world
    raw[:, 1] = 0.03  # +y_d18 -> -x_world
    raw[:, 2] = 0.04  # +z_d18 -> -z_world (down)
    raw[:, 3:9] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
    dec = decode_d18_ee_local_for_panda(
        raw,
        anchor_panda_pos=anchor_pos,
        anchor_panda_rot=panda_rot,
        anchor_qpos=np.zeros(7),
    )
    expected = anchor_pos + np.array([-0.03, -0.02, -0.04])
    assert np.allclose(dec.target_positions[0], expected, atol=1e-6)


def test_make_policy_obs_rotates_wrist_180_and_state_modes():
    ext = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    wri = np.array([[[1, 0, 0], [2, 0, 0]], [[3, 0, 0], [4, 0, 0]]], dtype=np.uint8)
    obs = make_policy_obs(
        ext,
        wri,
        prompt="Pick up the red cube.",
        joint_qpos7=np.ones(7, dtype=np.float32),
        gripper_width_m=0.08,
        state_mode="mask_arm_qpos",
        rotate_wrist_180=True,
    )
    assert obs["raw_images"]["left_wrist_0_rgb"][0, 0, 0] == 4
    assert obs["raw_images"]["left_wrist_0_rgb"][1, 1, 0] == 1
    assert obs["state_mask"].tolist() == [False] * 7 + [True]
    assert np.isclose(obs["state"][7], 0.08)

    obs_all = make_policy_obs(
        ext,
        wri,
        prompt="Pick up the red cube.",
        joint_qpos7=np.ones(7, dtype=np.float32),
        gripper_width_m=0.08,
        state_mode="mask_all_state",
        rotate_wrist_180=True,
    )
    assert obs_all["state_mask"].tolist() == [False] * 8
    assert np.allclose(obs_all["state"], 0.0)


def test_lift_hold_tracker_sampled_hold_and_json_safety():
    # At 15 Hz, endpoint-to-endpoint >= 0.5 s requires ceil(7.5) + 1 = 9 consecutive samples
    tr = LiftHoldTracker(
        initial_target_z=0.02,
        initial_distractor_z={"d1": 0.02},
        control_freq_hz=15.0,
    )
    assert tr.required_hold_steps == 9
    for i in range(8):
        ok = tr.update(
            tcp_pos=np.array([0.0, 0.0, 0.08]),
            target_pos=np.array([0.0, 0.0, 0.08]),
            distractor_positions={"d1": np.array([0.2, 0.0, 0.02])},
            target_in_contact=True,
        )
        assert ok is False, f"Should not succeed on sample {i + 1} (< 0.5s span)"
    ok = tr.update(
        tcp_pos=np.array([0.0, 0.0, 0.08]),
        target_pos=np.array([0.0, 0.0, 0.08]),
        distractor_positions={"d1": np.array([0.2, 0.0, 0.02])},
        target_in_contact=True,
    )
    assert ok is True
    m = tr.finalize()
    assert m.strict_success is True and m.failure_bucket == "success"

    # Zero-step error produces JSON-valid None (not Infinity)
    tr_err = LiftHoldTracker(
        initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
    )
    assert tr_err.required_hold_steps == 11
    me = tr_err.finalize(sim_or_policy_error="runtime_error:boom")
    assert me.min_tcp_target_dist_m is None
    json.dumps({"min_dist": me.min_tcp_target_dist_m}, allow_nan=False)

    # Flung object without bilateral contact must NOT succeed
    tr_fling = LiftHoldTracker(
        initial_target_z=0.02, initial_distractor_z={}, control_freq_hz=15.0
    )
    for _ in range(12):
        tr_fling.update(
            tcp_pos=np.array([0.0, 0.0, 0.05]),
            target_pos=np.array([0.0, 0.0, 0.09]),
            distractor_positions={},
            target_in_contact=False,
        )
    mf = tr_fling.finalize()
    assert mf.strict_success is False
    assert mf.failure_bucket == "grasp_slip"
    assert mf.failure_detail == "no_bilateral_contact"


def test_state_bounds_nan_and_panel_digest():
    good = np.array([0.0, -0.25, 0.0, -2.35, 0.0, 2.15, 0.785, 0.08])
    assert check_state_bounds(good)["in_bounds"] is True
    nan_state = good.copy()
    nan_state[2] = np.nan
    res = check_state_bounds(nan_state)
    assert res["in_bounds"] is False and res["oob_dims"] == [2]

    panel = {"env": "maniskill3", "num_cases": 1, "cases": [{"case_id": "c0"}]}
    panel["panel_sha256"] = compute_panel_sha256(panel)
    assert (
        verify_panel_digest(panel, expected_env="maniskill3") == panel["panel_sha256"]
    )
    panel["cases"][0]["case_id"] = "tampered"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_panel_digest(panel, expected_env="maniskill3")

    assert wilson_ci(0, 0) is None
    ci = wilson_ci(80, 100)
    assert ci is not None and 0.70 < ci[0] < 0.80 < ci[1] < 0.88
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(12, 1) < 0.01


def test_libero_prompt_and_20hz_resampling_velocity_parity():
    assert (
        libero_language_to_pickup_prompt(
            "pick up the alphabet soup and place it in the basket"
        )
        == "Pick up the alphabet soup."
    )
    with pytest.raises(ValueError, match="Unsupported non-pickup"):
        libero_language_to_pickup_prompt("open the top drawer of the cabinet")

    dt_src = 33.0 / 500.0
    anchor_p = np.array([0.0, 0.0, 0.2])
    anchor_r = np.diag([1.0, -1.0, -1.0])
    tgt_p = np.stack(
        [anchor_p + np.array([0.10 * (k + 1) * dt_src, 0.0, 0.0]) for k in range(8)]
    )
    tgt_r = np.repeat(anchor_r[None, :, :], 8, axis=0)
    grip = np.linspace(0.0, 1.0, 8)
    p10, r10, g10 = _resample_chunk_for_20hz(
        anchor_p, anchor_r, 0.0, tgt_p, tgt_r, grip, n_out=10
    )
    assert p10.shape == (10, 3) and r10.shape == (10, 3, 3) and g10.shape == (10,)
    assert np.isclose(p10[0, 0], 0.005, atol=1e-6)
    assert np.isclose(p10[-1, 0], 0.050, atol=1e-6)
