# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the scripted 3D-point and privileged OBB manipulation baseline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import contract
from evaluations.cross_sim import eval_three_module_closed_loop as e3m
from evaluations.cross_sim.scripted_point_baseline import (
    D18_NEUTRAL_TOP_DOWN_ROT,
    ScriptedConfig,
    ScriptedPointAgent,
    ScriptedTrajectoryController,
    _extract_privileged_maniskill,
    analyze_object_grasp_geometry,
    build_eval_report,
    d18_top_down_rot_for_minor_axis,
    encode_d18_targets_to_ee_local,
    estimate_local_grasp_from_cloud,
    estimate_local_minor_axis_xy,
    estimate_table_z_from_cloud,
    obb_minor_axis_xy_from_pose,
    parse_args,
    resolve_scripted_skill,
    validate_scripted_contract,
    write_eval_report,
)


def _make_rectangle_cloud(
    center_xyz: tuple[float, float, float],
    length_m: float,
    width_m: float,
    major_angle_deg: float,
    *,
    nx: int = 12,
    ny: int = 6,
) -> np.ndarray:
    """Create a 3D grid of points on an elongated horizontal rectangle."""
    xs = np.linspace(-0.5 * length_m, 0.5 * length_m, nx)
    ys = np.linspace(-0.5 * width_m, 0.5 * width_m, ny)
    gx, gy = np.meshgrid(xs, ys)
    local_xy = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    th = math.radians(major_angle_deg)
    rot2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    world_xy = local_xy @ rot2.T + np.array(center_xyz[:2], dtype=np.float64)
    z = np.full((world_xy.shape[0], 1), center_xyz[2], dtype=np.float64)
    return np.hstack((world_xy, z))


def _make_table_cloud(
    center_xy: tuple[float, float],
    z_table: float,
    *,
    half_extent: float = 0.25,
    grid_n: int = 25,
) -> np.ndarray:
    xs = np.linspace(center_xy[0] - half_extent, center_xy[0] + half_extent, grid_n)
    ys = np.linspace(center_xy[1] - half_extent, center_xy[1] + half_extent, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack((gx.ravel(), gy.ravel(), np.full(gx.size, z_table)), axis=-1)


@pytest.mark.parametrize("major_deg", [0.0, 25.0, -40.0, 65.0, 90.0])
def test_pca_minor_axis_alignment_on_elongated_rectangle(major_deg: float) -> None:
    """2D XY PCA recovers the narrow axis and aligns D18 jaw opening +X to it."""
    anchor = np.array([0.50, -0.05, 0.03], dtype=np.float64)
    pts = _make_rectangle_cloud(
        tuple(anchor), length_m=0.075, width_m=0.022, major_angle_deg=major_deg
    )
    minor, diag = estimate_local_minor_axis_xy(pts, anchor, radius_m=0.05)
    assert minor is not None
    assert diag["status"] == "aligned"
    assert diag["n_points"] >= 5

    th = math.radians(major_deg)
    expected_minor = np.array([-math.sin(th), math.cos(th)], dtype=np.float64)
    assert abs(float(np.dot(minor, expected_minor))) > 0.999

    r_d18 = d18_top_down_rot_for_minor_axis(minor)
    np.testing.assert_allclose(r_d18.T @ r_d18, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r_d18), 1.0, atol=1e-12)
    np.testing.assert_allclose(r_d18[:, 2], [0.0, 0.0, -1.0], atol=1e-12)
    assert abs(float(np.dot(r_d18[:2, 0], expected_minor))) > 0.999
    # Wrapped into wrist comfort half-plane (closest to neutral D18 +X = [0, -1, 0]).
    assert r_d18[1, 0] <= 1e-12

    # Panda local +y (finger closing axis) equals D18 +X.
    r_panda = contract.d18_rot_to_panda_rot(r_d18)
    np.testing.assert_allclose(r_panda[:, 1], r_d18[:, 0], atol=1e-12)


def test_pca_rejects_surrounding_table_points() -> None:
    """Table plane points inside the 5 cm radius do not wash out elongated object PCA."""
    anchor = np.array([0.45, 0.05, 0.035], dtype=np.float64)
    obj_pts = _make_rectangle_cloud(
        tuple(anchor), length_m=0.08, width_m=0.02, major_angle_deg=35.0
    )
    table_pts = _make_table_cloud(
        (0.45, 0.05), z_table=0.0, half_extent=0.22, grid_n=35
    )
    scene = np.vstack((obj_pts, table_pts))

    tz = estimate_table_z_from_cloud(scene, anchor)
    assert abs(tz - 0.0) < 0.005

    minor, diag = estimate_local_minor_axis_xy(scene, anchor, radius_m=0.05)
    assert minor is not None
    assert diag["status"] == "aligned"
    th = math.radians(35.0)
    expected_minor = np.array([-math.sin(th), math.cos(th)], dtype=np.float64)
    assert abs(float(np.dot(minor, expected_minor))) > 0.99


def test_pca_isotropic_and_sparse_fallbacks() -> None:
    """Isotropic clouds and <5 local points fall back cleanly to neutral top-down yaw."""
    anchor = np.array([0.40, 0.00, 0.03], dtype=np.float64)

    # Sparse (<5 points within 5 cm).
    sparse = anchor[None, :] + np.array(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [-0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]
    )
    minor_sp, diag_sp = estimate_local_minor_axis_xy(sparse, anchor, min_points=5)
    assert minor_sp is None
    assert diag_sp["status"] == "too_few_points"
    np.testing.assert_allclose(
        d18_top_down_rot_for_minor_axis(minor_sp), D18_NEUTRAL_TOP_DOWN_ROT, atol=1e-12
    )

    # Isotropic square patch.
    square = _make_rectangle_cloud(
        tuple(anchor), length_m=0.04, width_m=0.04, major_angle_deg=15.0, nx=8, ny=8
    )
    minor_iso, diag_iso = estimate_local_minor_axis_xy(square, anchor)
    assert minor_iso is None
    assert diag_iso["status"] == "isotropic"
    np.testing.assert_allclose(
        d18_top_down_rot_for_minor_axis(minor_iso), D18_NEUTRAL_TOP_DOWN_ROT, atol=1e-12
    )


def test_obb_minor_axis_from_pose_elongated_vs_cube() -> None:
    """Privileged OBB minor axis matches rotated narrow side and returns None for cubes."""
    r_z = Rotation.from_euler("z", math.radians(30.0)).as_matrix()
    minor = obb_minor_axis_xy_from_pose(r_z, [0.08, 0.025, 0.03])
    assert minor is not None
    expected_minor = r_z[:2, 1]
    assert abs(float(np.dot(minor, expected_minor))) > 0.999

    assert obb_minor_axis_xy_from_pose(r_z, [0.04, 0.04, 0.04]) is None


def test_d18_encode_decode_roundtrip_for_robodojo_and_panda() -> None:
    """Encoded D18 chunks decode identically under both D18-native and Panda adapters."""
    p_cur_b = np.array([0.35, -0.10, 0.25], dtype=np.float64)
    r_cur_d18_b = d18_top_down_rot_for_minor_axis(np.array([0.4, -0.9]))
    tgt_p = np.array([[0.37, -0.09, 0.23], [0.39, -0.08, 0.21]], dtype=np.float64)
    tgt_r = np.stack(
        [
            d18_top_down_rot_for_minor_axis(np.array([0.2, -0.98])),
            d18_top_down_rot_for_minor_axis(np.array([0.0, -1.0])),
        ],
        axis=0,
    )
    grips = np.array([0.0, 1.0], dtype=np.float64)
    raw = encode_d18_targets_to_ee_local(
        tgt_p, tgt_r, grips, anchor_d18_pos=p_cur_b, anchor_d18_rot=r_cur_d18_b
    )

    # RoboDojo path (direct base-frame D18).
    dec_d18 = contract.decode_d18_ee_local_chunk(
        raw, anchor_d18_pos=p_cur_b, anchor_d18_rot=r_cur_d18_b, expected_horizon=2
    )
    assert dec_d18.target_positions is not None and dec_d18.target_rotations is not None
    np.testing.assert_allclose(dec_d18.target_positions, tgt_p, atol=1e-6)
    np.testing.assert_allclose(dec_d18.target_rotations, tgt_r, atol=1e-6)
    np.testing.assert_allclose(dec_d18.gripper_closedness, grips, atol=1e-6)

    # ManiSkill3 / LIBERO path (world Panda frame with non-trivial robot base pose).
    bp = np.array([-0.615, 0.12, 0.85], dtype=np.float64)
    br = Rotation.from_euler("z", math.radians(20.0)).as_matrix()
    p_cur_w = bp + br @ p_cur_b
    r_cur_panda_w = br @ contract.d18_rot_to_panda_rot(r_cur_d18_b)
    dec_p = contract.decode_d18_ee_local_for_panda(
        raw,
        anchor_panda_pos=p_cur_w,
        anchor_panda_rot=r_cur_panda_w,
        anchor_qpos=np.zeros(7),
        expected_horizon=2,
    )
    assert dec_p.target_positions is not None and dec_p.target_rotations is not None
    for k in range(2):
        np.testing.assert_allclose(
            dec_p.target_positions[k], bp + br @ tgt_p[k], atol=1e-6
        )
        exp_r_w = br @ contract.d18_rot_to_panda_rot(tgt_r[k])
        np.testing.assert_allclose(dec_p.target_rotations[k], exp_r_w, atol=1e-6)


def _simulate_controller(
    ctrl: ScriptedTrajectoryController,
    start_p: np.ndarray,
    start_r: np.ndarray,
    *,
    n_chunks: int = 40,
    exec_horizon: int = 4,
) -> list[dict[str, Any]]:
    """Run an ideal-tracking closed-loop rollout recording every executed step."""
    cur_p, cur_r = start_p.copy(), start_r.copy()
    trace: list[dict[str, Any]] = []
    for _ in range(n_chunks):
        phase_before = ctrl.phase
        raw = ctrl.step_chunk(cur_p, cur_r, chunk_horizon=8, exec_horizon=exec_horizon)
        dec = contract.decode_d18_ee_local_chunk(
            raw, anchor_d18_pos=cur_p, anchor_d18_rot=cur_r, expected_horizon=8
        )
        assert dec.target_positions is not None and dec.target_rotations is not None
        for k in range(exec_horizon):
            nxt_p = dec.target_positions[k].copy()
            nxt_r = dec.target_rotations[k].copy()
            step_d = float(np.linalg.norm(nxt_p - cur_p))
            trace.append(
                {
                    "phase_before": phase_before,
                    "phase_after": ctrl.phase,
                    "pos": nxt_p,
                    "rot": nxt_r,
                    "grip": float(dec.gripper_closedness[k]),
                    "step_m": step_d,
                }
            )
            cur_p, cur_r = nxt_p, nxt_r
    return trace


@pytest.mark.parametrize("exec_horizon", [1, 4])
def test_pick_finite_state_trajectory_and_dwell(exec_horizon: int) -> None:
    """Pick FSM visits pre_grasp -> descend -> close (6 steps) -> lift (+0.16 m)."""
    cfg = ScriptedConfig(max_step_m=0.025, close_dwell_steps=6)
    ctrl = ScriptedTrajectoryController(cfg)
    anchor_0 = np.array([0.50, 0.08, 0.03], dtype=np.float64)
    ctrl.reset(skill="pick", anchor_0=anchor_0, table_z_m=0.0)

    start_p = np.array([0.30, 0.00, 0.30], dtype=np.float64)
    trace = _simulate_controller(
        ctrl,
        start_p,
        D18_NEUTRAL_TOP_DOWN_ROT,
        n_chunks=80 if exec_horizon == 1 else 25,
        exec_horizon=exec_horizon,
    )
    assert max(t["step_m"] for t in trace) <= cfg.max_step_m + 1e-6

    # Check gripper transitions from open (0.0) to closed (1.0) at z_grasp = 0.025 m.
    z_grasp = anchor_0[2] - 0.005
    closed_idx = [i for i, t in enumerate(trace) if t["grip"] >= 0.5]
    assert closed_idx, "Gripper never closed during pick rollout"
    first_close = closed_idx[0]
    assert all(t["grip"] == 0.0 for t in trace[:first_close])

    # Before first close, TCP visited pre-grasp (~anchor_0 + [0, 0, 0.10]) and descended to z_grasp.
    pre_pts = np.stack([t["pos"] for t in trace[:first_close]], axis=0)
    pre_target = anchor_0 + np.array([0.0, 0.0, 0.10])
    assert float(np.min(np.linalg.norm(pre_pts - pre_target, axis=1))) < 0.015
    np.testing.assert_allclose(
        trace[first_close]["pos"], [0.50, 0.08, z_grasp], atol=1e-3
    )

    # Exactly 6 steps dwell at grasp height with gripper closed before lifting.
    dwell_count = 0
    for t in trace[first_close:]:
        if abs(float(t["pos"][2]) - z_grasp) < 1e-4 and t["grip"] == 1.0:
            dwell_count += 1
        else:
            break
    assert dwell_count == 6

    # Final held pose is lifted +0.16 m above z_grasp with gripper closed.
    assert ctrl.phase == "lift"
    np.testing.assert_allclose(
        trace[-1]["pos"], [0.50, 0.08, z_grasp + 0.16], atol=1e-4
    )
    assert trace[-1]["grip"] == 1.0


def test_pnp_finite_state_trajectory() -> None:
    """PnP FSM completes grasp -> lift(+0.14) -> above_dest(+0.12) -> place(+0.04) -> open(6) -> retreat(+0.10)."""
    cfg = ScriptedConfig(max_step_m=0.025, close_dwell_steps=6, open_dwell_steps=6)
    ctrl = ScriptedTrajectoryController(cfg)
    a0 = np.array([0.48, -0.10, 0.03], dtype=np.float64)
    a1 = np.array([0.52, 0.14, 0.02], dtype=np.float64)
    ctrl.reset(skill="pnp", anchor_0=a0, anchor_1=a1, table_z_m=0.0)

    trace = _simulate_controller(
        ctrl,
        np.array([0.30, 0.0, 0.28]),
        D18_NEUTRAL_TOP_DOWN_ROT,
        n_chunks=45,
        exec_horizon=4,
    )
    assert max(t["step_m"] for t in trace) <= cfg.max_step_m + 1e-6

    seen_phases = []
    for t in trace:
        for p in (t["phase_before"], t["phase_after"]):
            if not seen_phases or seen_phases[-1] != p:
                seen_phases.append(p)
    for expected in (
        "pre_grasp",
        "descend",
        "close",
        "lift",
        "move_above_dest",
        "descend_dest",
        "open",
        "retreat",
    ):
        assert expected in seen_phases

    # Count open-dwell steps at place height z_place = a1[2] + 0.04 = 0.06.
    z_place = a1[2] + 0.04
    open_at_dest = [
        t
        for t in trace
        if t["grip"] == 0.0
        and float(np.linalg.norm(t["pos"][:2] - a1[:2])) < 1e-3
        and abs(float(t["pos"][2]) - z_place) < 1e-3
    ]
    assert len(open_at_dest) == 6

    # Ends retreated +0.10 m above place height with gripper open.
    assert ctrl.phase == "retreat"
    np.testing.assert_allclose(
        trace[-1]["pos"], [a1[0], a1[1], z_place + 0.10], atol=1e-4
    )
    assert trace[-1]["grip"] == 0.0


def test_push_finite_state_trajectory() -> None:
    """Push FSM approaches behind anchor_0 opposite (anchor_1 - anchor_0), closes, and pushes."""
    cfg = ScriptedConfig(max_step_m=0.025, close_dwell_steps=6)
    ctrl = ScriptedTrajectoryController(cfg)
    a0 = np.array([0.45, -0.05, 0.025], dtype=np.float64)
    a1 = np.array([0.45, 0.15, 0.025], dtype=np.float64)  # +Y push direction
    ctrl.reset(skill="push", anchor_0=a0, anchor_1=a1, table_z_m=0.0)

    trace = _simulate_controller(
        ctrl,
        np.array([0.30, 0.0, 0.25]),
        D18_NEUTRAL_TOP_DOWN_ROT,
        n_chunks=35,
        exec_horizon=4,
    )
    assert ctrl.phase == "push"
    first_close = next(i for i, t in enumerate(trace) if t["grip"] >= 0.5)
    # Closed behind anchor_0 at y = a0[1] - 0.08 = -0.13.
    np.testing.assert_allclose(
        trace[first_close]["pos"][:2], [0.45, -0.05 - cfg.push_standoff_m], atol=1e-3
    )
    # Finished at anchor_1 with gripper closed.
    np.testing.assert_allclose(trace[-1]["pos"][:2], a1[:2], atol=1e-3)
    assert trace[-1]["grip"] == 1.0


def test_table_clearance_clamp_prevents_table_collision() -> None:
    """Descend height is strictly clamped above table_z + table_clearance_m."""
    cfg = ScriptedConfig(grasp_z_offset_m=-0.005, table_clearance_m=0.010)
    ctrl = ScriptedTrajectoryController(cfg)

    # Low anchor on table at z=0.0 -> clamped to 0.010 m.
    ctrl.reset(skill="pick", anchor_0=np.array([0.50, 0.0, 0.006]), table_z_m=0.0)
    assert np.isclose(ctrl.grasp_z_m, 0.010, atol=1e-9)
    trace = _simulate_controller(
        ctrl, np.array([0.35, 0.0, 0.25]), D18_NEUTRAL_TOP_DOWN_ROT, n_chunks=20
    )
    assert min(float(t["pos"][2]) for t in trace) >= 0.010 - 1e-6

    # Elevated table at z=+0.10 m -> clamped to 0.110 m.
    ctrl.reset(skill="pick", anchor_0=np.array([0.50, 0.0, 0.103]), table_z_m=0.10)
    assert np.isclose(ctrl.grasp_z_m, 0.110, atol=1e-9)


def test_skill_resolution_and_contract_validation(tmp_path: Path) -> None:
    """Task-suite mapping and CLI contract checks enforce strict parity."""
    for name in (
        "pick_d16",
        "general_pickup",
        "single_cube",
        "multi_object_daily",
        "libero_object",
    ):
        assert resolve_scripted_skill(name) == "pick"
    for name in ("libero_spatial", "pnp_general", "stacking_blocks", "stack_cube"):
        assert resolve_scripted_skill(name) == "pnp"
    assert resolve_scripted_skill("push_to_target") == "push"
    assert (
        resolve_scripted_skill("libero_spatial", env="libero", libero_eval_mode="pick")
        == "pick"
    )
    assert (
        resolve_scripted_skill("libero_spatial", env="libero", libero_eval_mode="e2e")
        == "pnp"
    )

    out_json = str(tmp_path / "x.json")
    bad_rd = parse_args(
        [
            "--env",
            "robodojo",
            "--baseline-mode",
            "vlm_point_scripted",
            "--anchor-source",
            "oracle_t0",
            "--out-json",
            out_json,
        ]
    )
    with pytest.raises(ValueError, match="no GT segmentation masks"):
        validate_scripted_contract(bad_rd)

    bad_rd_priv = parse_args(
        [
            "--env",
            "robodojo",
            "--task-suite",
            "pnp_general",
            "--baseline-mode",
            "privileged_scripted",
            "--out-json",
            out_json,
        ]
    )
    with pytest.raises(ValueError, match="only supports pick tasks"):
        validate_scripted_contract(bad_rd_priv)

    bad_vlm = parse_args(
        [
            "--env",
            "maniskill3",
            "--baseline-mode",
            "vlm_point_scripted",
            "--anchor-source",
            "vllm_point",
            "--out-json",
            out_json,
        ]
    )
    with pytest.raises(ValueError, match="--vlm-url is required"):
        validate_scripted_contract(bad_vlm)

    ok_priv = parse_args(
        [
            "--env",
            "robodojo",
            "--task-suite",
            "general_pickup",
            "--baseline-mode",
            "privileged_scripted",
            "--out-json",
            out_json,
        ]
    )
    validate_scripted_contract(ok_priv)


def test_overhead_xy_z_recentering_and_distractor_isolation() -> None:
    """Oblique front-top corner anchor recenters to cube XY center and vertical midpoint Z."""
    cube_center = np.array([0.50, 0.04, 0.02], dtype=np.float64)
    # 4 cm cube top face at z=0.04 on z=0.0 table, plus a distractor 7 cm away.
    cube_top = _make_rectangle_cloud(
        (cube_center[0], cube_center[1], 0.04),
        length_m=0.04,
        width_m=0.04,
        major_angle_deg=0.0,
        nx=8,
        ny=8,
    )
    distractor_top = _make_rectangle_cloud(
        (cube_center[0] + 0.072, cube_center[1], 0.04),
        length_m=0.04,
        width_m=0.04,
        major_angle_deg=0.0,
        nx=8,
        ny=8,
    )
    table_pts = _make_table_cloud(
        (0.50, 0.04), z_table=0.0, half_extent=0.22, grid_n=35
    )
    cloud = np.vstack((cube_top, distractor_top, table_pts))

    # Simulated oblique t=0 anchor shifted +18 mm X, -16 mm Y onto front-top corner at z=0.04.
    oblique_anchor = np.array([0.518, 0.024, 0.040], dtype=np.float64)
    res = estimate_local_grasp_from_cloud(cloud, oblique_anchor, ee_z_m=0.15)
    np.testing.assert_allclose(res["grasp_xy"], cube_center[:2], atol=0.004)
    # Vertical midpoint: 0.5 * (0.0 + 0.04) - 0.005 = 0.015 m (not 0.035 m!).
    assert abs(float(res["grasp_z_m"]) - 0.015) < 0.003
    assert res["diag"]["status"] == "isotropic"


def test_rim_grasp_fallback_on_wide_hollow_bowl() -> None:
    """11.1 cm hollow cylinder/bowl triggers radial upper-rim grasp in both modes."""
    center_xy = np.array([0.52, -0.02], dtype=np.float64)
    radius_m = 0.0555  # 11.1 cm outer diameter > 7.5 cm threshold
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    rim_ring = np.stack(
        (
            center_xy[0] + radius_m * np.cos(angles),
            center_xy[1] + radius_m * np.sin(angles),
            np.full_like(angles, 0.055),
        ),
        axis=-1,
    )
    wall_ring = np.stack(
        (
            center_xy[0] + (radius_m - 0.004) * np.cos(angles),
            center_xy[1] + (radius_m - 0.004) * np.sin(angles),
            np.full_like(angles, 0.030),
        ),
        axis=-1,
    )
    inner_floor = _make_rectangle_cloud(
        (center_xy[0], center_xy[1], 0.012),
        length_m=0.05,
        width_m=0.05,
        major_angle_deg=0.0,
        nx=6,
        ny=6,
    )
    bowl_pts = np.vstack((rim_ring, wall_ring, inner_floor))

    # Privileged direct mesh path.
    priv_res = analyze_object_grasp_geometry(
        bowl_pts,
        np.array([center_xy[0], center_xy[1], 0.03]),
        table_z_m=0.0,
        clamp_recenter=False,
    )
    assert priv_res["diag"]["status"] == "rim_wide"
    # Rim point shifts to nearest-to-robot-base (-X) side of the bowl (~radius 5.5 cm from center).
    radial_vec = priv_res["grasp_xy"] - center_xy
    assert abs(float(np.linalg.norm(radial_vec)) - radius_m) < 0.006
    assert radial_vec[0] < -0.045
    assert abs(float(priv_res["grasp_z_m"]) - (0.055 - 0.015)) < 0.003
    # D18 jaw opening +X aligns radially along rim_xy - center_xy.
    r_rim = d18_top_down_rot_for_minor_axis(priv_res["minor_axis_xy"])
    radial_u = radial_vec / np.linalg.norm(radial_vec)
    assert abs(float(np.dot(r_rim[:2, 0], radial_u))) > 0.98

    # vlm_point_scripted cloud path with surrounding table points.
    table_pts = _make_table_cloud(
        tuple(center_xy), z_table=0.0, half_extent=0.22, grid_n=35
    )
    cloud_res = estimate_local_grasp_from_cloud(
        np.vstack((bowl_pts, table_pts)),
        np.array([center_xy[0], center_xy[1], 0.055]),
        ee_z_m=0.18,
    )
    assert cloud_res["diag"]["status"] == "rim_wide"
    assert (
        abs(float(np.linalg.norm(cloud_res["grasp_xy"] - center_xy)) - radius_m) < 0.008
    )
    assert abs(float(cloud_res["grasp_z_m"]) - 0.040) < 0.004
    # Rim grasp offset compensates PnP placement so the bowl center lands on anchor_1.
    ctrl = ScriptedTrajectoryController()
    dest = np.array([0.52, 0.16, 0.02], dtype=np.float64)
    ctrl.reset(
        skill="pnp",
        anchor_0=np.array([center_xy[0], center_xy[1], 0.055]),
        anchor_1=dest,
        grasp_xy=priv_res["grasp_xy"],
        grasp_offset_xy=priv_res["grasp_offset_xy"],
        grasp_z_m=priv_res["grasp_z_m"],
        minor_axis_xy=priv_res["minor_axis_xy"],
        table_z_m=0.0,
    )
    place_p, _, _ = ctrl._phase_target("descend_dest")
    np.testing.assert_allclose(
        place_p[:2] - priv_res["grasp_offset_xy"], dest[:2], atol=1e-6
    )


def test_descend_tight_tolerance_and_stall_fallback() -> None:
    """Descend holds at 12 mm error, advances at 6 mm error, and handles physical stall."""
    cfg = ScriptedConfig(pos_tol_m=0.018, descend_pos_tol_m=0.008)
    ctrl = ScriptedTrajectoryController(cfg)
    a0 = np.array([0.50, 0.0, 0.03], dtype=np.float64)
    ctrl.reset(skill="pick", anchor_0=a0, table_z_m=0.0)
    ctrl.phase = "descend"
    z_g = ctrl.grasp_z_m

    # At 12 mm above z_g (with motion), must NOT close early.
    ctrl.step_chunk(
        np.array([0.50, 0.0, z_g + 0.012]), D18_NEUTRAL_TOP_DOWN_ROT, exec_horizon=4
    )
    assert ctrl.phase == "descend"

    # At 6 mm above z_g (<= 8 mm), transitions cleanly into close.
    ctrl.step_chunk(
        np.array([0.50, 0.0, z_g + 0.006]), D18_NEUTRAL_TOP_DOWN_ROT, exec_horizon=4
    )
    assert ctrl.phase == "close"

    # Contact stall fallback: stuck at 20 mm above z_g across 3 chunks transitions cleanly.
    ctrl.reset(skill="pick", anchor_0=a0, table_z_m=0.0)
    ctrl.phase = "descend"
    stuck_p = np.array([0.50, 0.0, z_g + 0.020])
    for _ in range(3):
        ctrl.step_chunk(stuck_p, D18_NEUTRAL_TOP_DOWN_ROT, exec_horizon=4)
    assert ctrl.phase == "close"


def test_maniskill_privileged_mesh_bbox_z_center_offset() -> None:
    """MS3 privileged extractor shifts mesh origin by 0.5*dims_xyz[2] - half_height."""
    import torch

    class _FakePose:
        p = torch.tensor([[0.0, 0.0, 0.05]], dtype=torch.float32)
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    class _FakeActor:
        pose = _FakePose()

    case = {
        "target_idx": 0,
        "objects": [
            {
                "kind": "mesh",
                "dims_xyz": [0.06, 0.03, 0.10],
                "half_height": 0.02,  # mesh origin is 3 cm below bbox center
            }
        ],
    }
    gt = _extract_privileged_maniskill(
        env=None,
        case=case,
        ta=_FakeActor(),
        tb=None,
        rpw=np.array([-0.615, 0.0, 0.0]),
        rrw=np.eye(3),
        target_dz_cm=0.0,
    )
    # Bbox center Z = 0.05 + (0.5 * 0.10 - 0.02) = 0.08 m; z_top = 0.08 + 0.05 = 0.13 m.
    assert np.isclose(gt["anchor_0"][2], 0.08, atol=1e-6)
    assert np.isclose(gt["z_top_m"], 0.13, atol=1e-6)
    # Midpoint Z = 0.5*(0+0.13)-0.005 = 0.060, palm-clearance Z = 0.13 - 0.055 = 0.075.
    assert np.isclose(gt["grasp_z_m"], 0.075, atol=1e-6)


def test_agent_vlm_point_scripted_oracle_t0_and_missing_anchor(tmp_path: Path) -> None:
    """ScriptedPointAgent lifts synthetic dual-view depth, aligns yaw, and handles missing anchors."""
    h, w = 64, 64
    fx = fy = 120.0
    cx, cy = 32.0, 32.0
    # Top-down OpenCV camera at (0.50, 0.0, 0.50) looking straight down (-Z_base):
    # +X_cv -> +X_base, +Y_cv -> -Y_base, +Z_cv -> -Z_base.
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, :3] = np.diag([1.0, -1.0, -1.0])
    c2b[:3, 3] = [0.50, 0.0, 0.50]

    # Table at z=0.0 (depth 0.50 m); elongated bar along X_base (length ~8cm, width ~2.5cm, height 4cm).
    depth = np.full((h, w), 0.50, dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    mask[29:35, 22:42] = True
    depth[mask] = 0.46  # z_base = 0.04 m
    z_m = np.zeros((h, w), dtype=bool)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    frame = e3m.MultiModalFrame(rgb, depth, mask, z_m, z_m, (fx, fy, cx, cy), c2b)

    args = parse_args(
        [
            "--env",
            "maniskill3",
            "--task-suite",
            "multi_object_daily",
            "--baseline-mode",
            "vlm_point_scripted",
            "--anchor-source",
            "oracle_t0",
            "--depth-source",
            "gt",
            "--device",
            "cpu",
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    agent = ScriptedPointAgent(args)
    rng = np.random.default_rng(0)
    ee_p = np.array([0.40, 0.0, 0.25], dtype=np.float64)
    chunk, s_state, lats = agent.predict_chunk(
        frame,
        frame,
        "Pick up the elongated bar.",
        ee_p,
        D18_NEUTRAL_TOP_DOWN_ROT,
        1.0,
        np.zeros(9, dtype=np.float32),
        0,
        None,
        rng,
    )
    assert chunk.shape == (8, 10)
    assert np.isfinite(chunk).all()
    assert s_state is not None and bool(s_state["anchor_valid"][0])
    assert abs(float(s_state["anchor_pos"][0, 2]) - 0.04) < 0.005
    # Bar is elongated along X_base -> minor axis is Y_base -> D18 +X aligns with [0, -1, 0].
    assert abs(float(agent.controller.grasp_rot[1, 0])) > 0.98
    assert lats["policy_ms"] >= 0.0

    # Bar elongated along Y_base -> minor axis is X_base -> D18 +X rotates 90 deg to [1, 0, 0].
    depth_y = np.full((h, w), 0.50, dtype=np.float32)
    mask_y = np.zeros((h, w), dtype=bool)
    mask_y[22:42, 29:35] = True
    depth_y[mask_y] = 0.46
    frame_y = e3m.MultiModalFrame(rgb, depth_y, mask_y, z_m, z_m, (fx, fy, cx, cy), c2b)
    chunk_y, _, _ = agent.predict_chunk(
        frame_y,
        frame_y,
        "Pick up the vertical bar.",
        ee_p,
        D18_NEUTRAL_TOP_DOWN_ROT,
        1.0,
        np.zeros(9, dtype=np.float32),
        0,
        None,
        rng,
    )
    assert chunk_y.shape == (8, 10)
    assert abs(float(agent.controller.grasp_rot[0, 0])) > 0.98

    # Privileged mode uses bound GT provider without depth/VLM.
    priv_args = parse_args(
        [
            "--env",
            "robodojo",
            "--task-suite",
            "general_pickup",
            "--baseline-mode",
            "privileged_scripted",
            "--device",
            "cpu",
            "--out-json",
            str(tmp_path / "priv.json"),
        ]
    )
    priv_agent = ScriptedPointAgent(priv_args)
    priv_agent.set_privileged_provider(
        lambda: {
            "anchor_0": np.array([0.48, -0.04, 0.03], dtype=np.float64),
            "anchor_1": None,
            "minor_axis_xy": np.array([1.0, 0.0], dtype=np.float64),
            "table_z_m": 0.0,
            "diag": {"status": "privileged_obb_aligned"},
        }
    )
    assert agent.needs_gt_seg(0) is True
    assert agent.needs_gt_seg(1) is False
    assert priv_agent.needs_gt_seg(0) is False
    chunk_p, s_p, lats_p = priv_agent.predict_chunk(
        frame,
        frame,
        "Pick up the target.",
        ee_p,
        D18_NEUTRAL_TOP_DOWN_ROT,
        1.0,
        np.zeros(9, dtype=np.float32),
        0,
        None,
        rng,
        case_id="priv_case",
        eval_seed=42,
    )
    assert chunk_p.shape == (8, 10) and np.isfinite(chunk_p).all()
    assert s_p is not None and bool(s_p["anchor_valid"][0])
    assert lats_p["depth_ms"] == 0.0 and lats_p["vlm_ms"] == 0.0
    assert abs(float(priv_agent.controller.grasp_rot[0, 0])) > 0.999

    # Empty mask -> missing anchor -> holds current pose without crashing.
    empty_frame = e3m.MultiModalFrame(rgb, depth, z_m, z_m, z_m, (fx, fy, cx, cy), c2b)
    chunk_miss, s_miss, _ = agent.predict_chunk(
        empty_frame,
        empty_frame,
        "Pick up nothing.",
        ee_p,
        D18_NEUTRAL_TOP_DOWN_ROT,
        1.0,
        np.zeros(9, dtype=np.float32),
        0,
        None,
        rng,
    )
    assert s_miss is not None and not bool(s_miss["anchor_valid"][0])
    assert agent.controller.phase == "hold_missing_anchor"
    dec_miss = contract.decode_d18_ee_local_chunk(
        chunk_miss,
        anchor_d18_pos=ee_p,
        anchor_d18_rot=D18_NEUTRAL_TOP_DOWN_ROT,
        expected_horizon=8,
    )
    assert dec_miss.target_positions is not None
    np.testing.assert_allclose(
        dec_miss.target_positions, np.repeat(ee_p[None, :], 8, axis=0), atol=1e-5
    )


def test_eval_report_json_schema(tmp_path: Path) -> None:
    """Output JSON contains strict_success_rate, failure_breakdown, latency_ms, and episodes."""
    out_p = tmp_path / "scripted_report.json"
    args = argparse.Namespace(
        env="maniskill3",
        task_suite="multi_object_daily",
        baseline_mode="vlm_point_scripted",
        anchor_source="oracle_t0",
        depth_source="gt",
        libero_eval_mode="pick",
        camera_view="d18_aligned",
        robot_uid="fr3_robotiq_2f85_wristcam",
        anchor_noise_mm=0.0,
        counterfactual_swap=False,
        exec_horizon=4,
        max_step_m=0.025,
        out_json=out_p,
    )
    eps = [
        {
            "case_id": "ms_daily_000",
            "prompt": "Pick up the spoon.",
            "success": True,
            "failure_bucket": "success",
            "raw_bucket": "success",
            "latency": {
                "depth_ms": {"mean_ms": 1.0, "p50_ms": 1.0, "p95_ms": 1.0},
                "vlm_ms": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
                "policy_ms": {"mean_ms": 2.0, "p50_ms": 2.0, "p95_ms": 2.0},
                "total_ms": {"mean_ms": 3.0, "p50_ms": 3.0, "p95_ms": 3.0},
            },
        },
        {
            "case_id": "ms_daily_001",
            "prompt": "Pick up the banana.",
            "success": False,
            "failure_bucket": "grasp_fail",
            "raw_bucket": "grasp_slip",
            "latency": {
                "depth_ms": {"mean_ms": 1.2, "p50_ms": 1.2, "p95_ms": 1.2},
                "vlm_ms": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
                "policy_ms": {"mean_ms": 2.4, "p50_ms": 2.4, "p95_ms": 2.4},
                "total_ms": {"mean_ms": 3.6, "p50_ms": 3.6, "p95_ms": 3.6},
            },
        },
    ]
    report = write_eval_report(args, eps)
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    assert loaded == report == build_eval_report(args, eps)
    assert loaded["n_episodes"] == 2
    assert loaded["success_count"] == 1
    assert loaded["strict_success_rate"] == 0.5
    assert loaded["success_rate_pct"] == 50.0
    assert loaded["failure_breakdown"] == {"success": 1, "grasp_fail": 1}
    assert loaded["baseline_mode"] == "vlm_point_scripted"
    assert len(loaded["episodes"]) == 2
