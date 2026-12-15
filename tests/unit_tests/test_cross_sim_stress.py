# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for cross-sim reality stress tests and LIBERO chain audit."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.stress_test import (
    CalibPerturbPolicyWrapper,
    WristAcquisitionPolicyWrapper,
    apply_maniskill_elevation,
    perturb_cam2base_se3,
    project_base_point_to_camera,
    score_brain_grounding,
    summarize_libero_chain,
    summarize_stress_records,
)


def _cam(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, 3] = np.asarray(pos, dtype=np.float64)
    return {
        "cam2base_cv": c2b.tolist(),
        "intrinsics": [500.0, 500.0, 320.0, 180.0],
        "image_size": [640, 360],
    }


class _DummyPolicy:
    action_horizon = 8

    def __init__(self) -> None:
        self.seen: list[dict] = []

    def predict_batch(self, obs_list, case_ids, gens, eval_seed=0):
        del case_ids, gens, eval_seed
        self.seen.extend(obs_list)
        return np.zeros((len(obs_list), 8, 10), dtype=np.float32)


def test_perturb_cam2base_se3_exact_and_deterministic():
    base = np.eye(4, dtype=np.float64)
    base[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.5, 0.8]).as_matrix()
    base[:3, 3] = [0.25, -0.40, 0.60]

    p1 = perturb_cam2base_se3(base, rot_deg=5.0, trans_cm=3.0, seed=123)
    p2 = perturb_cam2base_se3(base, rot_deg=5.0, trans_cm=3.0, seed=123)
    p3 = perturb_cam2base_se3(base, rot_deg=5.0, trans_cm=3.0, seed=124)

    assert np.array_equal(p1, p2) and not np.allclose(p1, p3)
    assert np.allclose(p1[:3, :3].T @ p1[:3, :3], np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(p1[:3, :3]), 1.0, atol=1e-12)
    assert np.array_equal(p1[3], [0.0, 0.0, 0.0, 1.0])
    ang = np.rad2deg(
        np.linalg.norm(Rotation.from_matrix(base[:3, :3].T @ p1[:3, :3]).as_rotvec())
    )
    assert np.isclose(ang, 5.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(p1[:3, 3] - base[:3, 3]), 0.03, atol=1e-9)
    assert np.array_equal(perturb_cam2base_se3(base, 0.0, 0.0, seed=9), base)
    with pytest.raises(ValueError, match="Invalid SE\\(3\\)"):
        perturb_cam2base_se3(base, rot_deg=-1.0, trans_cm=0.0, seed=0)


def test_calib_wrapper_constant_per_episode_and_non_mutating():
    pol = _DummyPolicy()
    wrap = CalibPerturbPolicyWrapper(pol, rot_deg=4.0, trans_cm=2.0, seed=7)
    assert wrap.action_horizon == 8
    obs = {
        "camera_info": {
            "base_0_rgb": _cam((0.5, 0.2, 0.6)),
            "left_wrist_0_rgb": _cam((0.1, 0.0, 0.3)),
        }
    }
    orig = np.array(obs["camera_info"]["base_0_rgb"]["cam2base_cv"], copy=True)

    wrap.predict_batch([obs], ["ep_a"], [0])
    wrap.predict_batch([obs], ["ep_a"], [1])
    wrap.predict_batch([obs], ["ep_b"], [0])

    m_a0 = np.array(pol.seen[0]["camera_info"]["base_0_rgb"]["cam2base_cv"])
    m_a1 = np.array(pol.seen[1]["camera_info"]["base_0_rgb"]["cam2base_cv"])
    m_b0 = np.array(pol.seen[2]["camera_info"]["base_0_rgb"]["cam2base_cv"])
    assert np.array_equal(m_a0, m_a1) and not np.allclose(m_a0, m_b0)
    assert np.array_equal(obs["camera_info"]["base_0_rgb"]["cam2base_cv"], orig)
    assert (
        pol.seen[0]["camera_info"]["left_wrist_0_rgb"]
        == obs["camera_info"]["left_wrist_0_rgb"]
    )
    with pytest.raises(ValueError, match="Missing camera_info"):
        wrap.predict_batch([{"camera_info": {}}], ["ep_x"], [0])


def test_wrist_projection_acquisition_and_stress_summary():
    cam = _cam((0.0, 0.0, 0.0))
    u, v, z, ok = project_base_point_to_camera(np.array([0.0, 0.0, 0.20]), cam)
    assert ok and np.isclose(u, 320.0) and np.isclose(v, 180.0) and np.isclose(z, 0.20)
    assert not project_base_point_to_camera(np.array([0.0, 0.0, 0.01]), cam)[3]
    assert not project_base_point_to_camera(np.array([0.0, 0.0, -0.2]), cam)[3]
    assert not project_base_point_to_camera(np.array([5.0, 0.0, 0.20]), cam)[3]

    pol = _DummyPolicy()
    wrap = WristAcquisitionPolicyWrapper(pol, lambda _c: np.array([0.0, 0.0, 0.20]))
    obs_out = {
        "ee_pose_base": {"pos": [0.4, 0.0, 0.20]},
        "camera_info": {"left_wrist_0_rgb": _cam((0.4, 0.0, 0.0))},
    }
    obs_in = {
        "ee_pose_base": {"pos": [0.02, 0.0, 0.15]},
        "camera_info": {"left_wrist_0_rgb": cam},
    }
    wrap.predict_batch([obs_out], ["c0"], [0])
    wrap.predict_batch([obs_in], ["c0"], [1])
    wrap.predict_batch([obs_in], ["c0"], [2])
    st = wrap.stats["c0"]
    assert st["wrist_acquired"] is True and st["first_wrist_gen"] == 1
    assert np.isclose(st["min_ee_to_target_m"], np.hypot(0.02, 0.05), atol=1e-4)

    summary = summarize_stress_records(
        [
            {
                "metrics": {"strict_success": True, "failure_bucket": "success"},
                "wrist": {"wrist_acquired": True},
            },
            {
                "metrics": {"strict_success": False, "failure_bucket": "grasp_slip"},
                "wrist": {"wrist_acquired": True},
            },
            {
                "metrics": {"strict_success": False, "failure_bucket": "approach_miss"},
                "wrist": {"wrist_acquired": False},
            },
        ]
    )
    assert np.isclose(summary["strict_success_rate"], 1 / 3, atol=1e-4)
    assert np.isclose(summary["wrist_acquisition_rate"], 2 / 3, atol=1e-4)
    assert np.isclose(summary["post_wrist_strict_success_rate"], 0.5, atol=1e-4)
    assert summary["pre_wrist_fail_count"] == 1
    assert summary["failure_buckets"] == {
        "success": 1,
        "grasp_slip": 1,
        "approach_miss": 1,
    }


def test_libero_grounding_score_and_chain_audit_aggregation():
    uv = {"bowl_1": (0.30, 0.50), "bowl_2": (0.70, 0.50)}
    g_ok = score_brain_grounding((0.25, 0.45, 0.35, 0.55), uv, "bowl_1")
    g_bad = score_brain_grounding((0.65, 0.45, 0.75, 0.55), uv, "bowl_1")
    g_none = score_brain_grounding(None, uv, "bowl_1")
    assert g_ok["brain_nearest_is_target"] and g_ok["brain_box_contains_target"]
    assert (not g_bad["brain_nearest_is_target"]) and g_bad[
        "nearest_object"
    ] == "bowl_2"
    assert not g_none["brain_nearest_is_target"] and g_none["bbox_norm"] is None

    rep = summarize_libero_chain(
        [
            {
                "suite": "libero_object",
                "target_object": "milk_1",
                "grounding": g_ok,
                "eval_metrics": {"strict_success": True, "failure_bucket": "success"},
                "oracle_metrics": {"strict_success": True},
            },
            {
                "suite": "libero_spatial",
                "target_object": "bowl_1",
                "grounding": g_bad,
                "eval_metrics": {
                    "strict_success": False,
                    "wrong_object_lift": True,
                    "failure_bucket": "wrong_target",
                    "failure_detail": "wrong_object_lifted",
                },
                "oracle_metrics": {"strict_success": False},
            },
            {
                "suite": "libero_spatial",
                "target_object": "bowl_1",
                "grounding": g_ok,
                "eval_metrics": {
                    "strict_success": False,
                    "failure_bucket": "grasp_slip",
                },
                "oracle_metrics": {"strict_success": True},
            },
        ]
    )
    ov = rep["overall"]
    assert np.isclose(ov["brain_nearest_is_target_rate"], 2 / 3, atol=1e-4)
    assert ov["crosstab_by_nearest_target"]["target_nearest"]["strict_success"] == 1
    assert ov["crosstab_by_nearest_target"]["target_nearest"]["grasp_slip"] == 1
    assert (
        ov["crosstab_by_nearest_target"]["other_or_missing"]["wrong_object_lifted"] == 1
    )
    sp = rep["per_suite"]["libero_spatial"]
    assert sp["brain_nearest_is_target_rate"] == 0.5
    assert sp["oracle_per_object"]["bowl_1"]["strict_success_rate"] == 0.5


def test_maniskill_elevation_pedestal_settles_stably():
    pytest.importorskip("mani_skill")
    from evaluations.cross_sim.maniskill_env import (
        _make_single_episode_env,
        settle_maniskill_env,
    )

    case = {
        "case_id": "unit_cube",
        "suite": "single_cube",
        "seed": 42,
        "prompt": "Pick up the red cube.",
        "ambient_rgb": [0.35, 0.35, 0.35],
        "cam_yaw_deg": 38.0,
        "target_idx": 0,
        "objects": [
            {
                "kind": "cube",
                "name": "red cube",
                "half_size": 0.02,
                "rgba": [0.85, 0.12, 0.12, 1.0],
                "xy": [0.0, 0.0],
                "yaw": 0.0,
            }
        ],
    }
    env = _make_single_episode_env(case, camera_view="native")
    try:
        apply_maniskill_elevation(env, seed=42, target_dz_cm=8.0)
        settle_maniskill_env(env, settle_steps=10)
        assert np.isclose(
            float(env.unwrapped.obj_actors[0].pose.p[0, 2].item()), 0.10, atol=2e-3
        )
    finally:
        env.close()
