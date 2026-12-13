# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LIBERO Robotiq 2F-85 gripper, D18 camera alignment, and CLI routing."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    PANDA_TO_D18_EE_ROT,
    check_state_bounds,
    make_policy_obs,
)
from evaluations.cross_sim.libero_env import (
    _max_open_width_for_libero,
    _osc_pose_feedback_action,
    _wrist_rotate_180_for_libero,
)
from evaluations.cross_sim.libero_robotiq_gripper import (
    _ROBOSUITE_RIGHT_HAND_Z,
    _ROBOTIQ_COUPLING_Z,
    _ROBOTIQ_TCP_Z,
    ALIGNED_LIBERO_ARM_QPOS,
    D18_PRIMARY_CAM2WORLD_CV,
    D18_PRIMARY_FOVY_DEG,
    D18_WRIST_FOVY_DEG,
    LIBERO_PANDA_UID,
    LIBERO_ROBOTIQ_UID,
    PANDA_MAX_OPEN_WIDTH_M,
    ROBOTIQ_MAX_OPEN_WIDTH_M,
    apply_libero_init_state,
    build_robotiq_2f85_mjcf,
    compute_d18_wrist_pose_in_right_hand,
)
from evaluations.cross_sim.runner import _resolve_robot_uid


def test_robotiq_mjcf_builder_deterministic_structure_and_meshes():
    p1 = build_robotiq_2f85_mjcf()
    p2 = build_robotiq_2f85_mjcf()
    assert p1 == p2 and p1.is_file()

    root = ET.parse(p1).getroot()
    assert root.tag == "mujoco"

    bodies = {el.attrib["name"]: el for el in root.iter("body")}
    for req_body in (
        "robotiq_85_adapter_link",
        "eef",
        "left_outer_knuckle",
        "left_inner_finger",
        "left_inner_knuckle",
        "right_outer_knuckle",
        "right_inner_finger",
        "right_inner_knuckle",
    ):
        assert req_body in bodies

    # Exact 4-bar parallelogram joint equality constraints for both fingers.
    eq_joints = root.findall("./equality/joint")
    assert len(eq_joints) == 4
    pairs = {
        (el.attrib["joint1"], el.attrib["joint2"], el.attrib["polycoef"])
        for el in eq_joints
    }
    assert ("left_inner_knuckle_joint", "finger_joint", "0 1 0 0 0") in pairs
    assert ("left_inner_finger_joint", "finger_joint", "0 -1 0 0 0") in pairs
    assert (
        "right_inner_knuckle_joint",
        "right_outer_knuckle_joint",
        "0 1 0 0 0",
    ) in pairs
    assert (
        "right_inner_finger_joint",
        "right_outer_knuckle_joint",
        "0 -1 0 0 0",
    ) in pairs

    # Total link7-to-TCP distance matches D18 262 mm within 0.5 mm.
    total_tcp_z = _ROBOSUITE_RIGHT_HAND_Z + _ROBOTIQ_COUPLING_Z + _ROBOTIQ_TCP_Z
    assert np.isclose(total_tcp_z, 0.2615, atol=1e-6)

    # All STL mesh references must be absolute paths existing on disk.
    meshes = [el.attrib["file"] for el in root.findall("./asset/mesh")]
    assert len(meshes) == 11
    for mpath in meshes:
        mp = Path(mpath)
        assert mp.is_absolute() and mp.is_file(), f"Invalid mesh path: {mpath}"


def test_d18_wrist_cam_pose_in_right_hand_and_fov():
    pos_rh, quat_wxyz = compute_d18_wrist_pose_in_right_hand()
    assert pos_rh.shape == (3,)
    assert quat_wxyz.shape == (4,)
    assert np.isclose(np.linalg.norm(quat_wxyz), 1.0, atol=1e-6)

    # MuJoCo OpenGL camera frame: +X right, +Y up, -Z forward.
    r_cam = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix()
    tcp_rh = np.array([0.0, 0.0, _ROBOTIQ_COUPLING_Z + _ROBOTIQ_TCP_Z])
    tcp_in_cam = r_cam.T @ (tcp_rh - pos_rh)
    depth = -tcp_in_cam[2]
    assert 0.15 < depth < 0.20
    assert abs(tcp_in_cam[0]) < 0.01
    assert 0.0 < tcp_in_cam[1] < 0.04

    # Left/right pads along right_hand +/-Y must project horizontally on opposite sides.
    left_pad_cam = r_cam.T @ (tcp_rh + np.array([0.0, -0.043, 0.0]) - pos_rh)
    right_pad_cam = r_cam.T @ (tcp_rh + np.array([0.0, +0.043, 0.0]) - pos_rh)
    assert left_pad_cam[0] * right_pad_cam[0] < 0.0
    assert np.isclose(D18_WRIST_FOVY_DEG, 43.22, atol=0.1)
    assert np.isclose(D18_PRIMARY_FOVY_DEG, 43.28, atol=0.1)
    assert np.isclose(np.linalg.det(D18_PRIMARY_CAM2WORLD_CV[:3, :3]), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.det(PANDA_TO_D18_EE_ROT), 1.0, atol=1e-6)


def test_aligned_arm_reset_bounds_and_wrist_rotation_contract():
    bounds = check_state_bounds(
        np.append(ALIGNED_LIBERO_ARM_QPOS, ROBOTIQ_MAX_OPEN_WIDTH_M)
    )
    assert bounds["in_bounds"] is True and bounds["oob_dims"] == []

    assert _wrist_rotate_180_for_libero("native") is True
    assert _wrist_rotate_180_for_libero("d18_aligned") is False
    with pytest.raises(ValueError, match="Unsupported LIBERO camera_view"):
        _wrist_rotate_180_for_libero("bad_view")  # type: ignore[arg-type]

    assert _max_open_width_for_libero(LIBERO_PANDA_UID) == PANDA_MAX_OPEN_WIDTH_M
    assert _max_open_width_for_libero(LIBERO_ROBOTIQ_UID) == ROBOTIQ_MAX_OPEN_WIDTH_M

    # Verify d18_aligned wrist image is preserved without 180-deg flip.
    ext = np.zeros((2, 2, 3), dtype=np.uint8)
    wri = np.array([[[1, 0, 0], [2, 0, 0]], [[3, 0, 0], [4, 0, 0]]], dtype=np.uint8)
    obs = make_policy_obs(
        ext,
        wri,
        prompt="Pick up the alphabet soup.",
        joint_qpos7=ALIGNED_LIBERO_ARM_QPOS,
        gripper_width_m=ROBOTIQ_MAX_OPEN_WIDTH_M,
        state_mode="mask_arm_qpos",
        rotate_wrist_180=_wrist_rotate_180_for_libero("d18_aligned"),
    )
    assert obs["raw_images"]["left_wrist_0_rgb"][0, 0, 0] == 1
    assert obs["raw_images"]["left_wrist_0_rgb"][1, 1, 0] == 4


def test_osc_feedback_gripper_modes_and_cli_robot_uid_routing():
    pos = np.zeros(3)
    rot = np.eye(3)
    # Binary mode for PandaGripper
    assert _osc_pose_feedback_action(pos, rot, pos, rot, 0.2, continuous_gripper=False)[
        6
    ] == pytest.approx(-1.0)
    assert _osc_pose_feedback_action(pos, rot, pos, rot, 0.6, continuous_gripper=False)[
        6
    ] == pytest.approx(1.0)
    # Continuous mode for Robotiq2F85AlignedGripper
    assert _osc_pose_feedback_action(pos, rot, pos, rot, 0.0, continuous_gripper=True)[
        6
    ] == pytest.approx(-1.0)
    assert _osc_pose_feedback_action(pos, rot, pos, rot, 0.5, continuous_gripper=True)[
        6
    ] == pytest.approx(0.0)
    assert _osc_pose_feedback_action(pos, rot, pos, rot, 1.0, continuous_gripper=True)[
        6
    ] == pytest.approx(1.0)

    # CLI resolver defaults and cross-env validation
    assert _resolve_robot_uid("maniskill3", None) == "panda_wristcam"
    assert (
        _resolve_robot_uid("maniskill3", "fr3_robotiq_2f85_wristcam")
        == "fr3_robotiq_2f85_wristcam"
    )
    assert _resolve_robot_uid("libero", None) == "panda"
    assert _resolve_robot_uid("libero", "panda_robotiq85") == "panda_robotiq85"
    with pytest.raises(ValueError, match="Unsupported LIBERO robot_uid"):
        _resolve_robot_uid("libero", "fr3_robotiq_2f85_wristcam")
    with pytest.raises(ValueError, match="Unsupported ManiSkill robot_uid"):
        _resolve_robot_uid("maniskill3", "panda_robotiq85")


def test_apply_libero_init_state_validates_state_length():
    fake_sim = SimpleNamespace(model=SimpleNamespace(nq=62, nv=55))
    fake_env = SimpleNamespace(env=SimpleNamespace(sim=fake_sim))
    # Expected Panda flattened state len = 1 + (62-4) + (55-4) = 110; pass wrong length 100.
    with pytest.raises(ValueError, match="init_state length mismatch"):
        apply_libero_init_state(
            fake_env, np.zeros(100, dtype=np.float64), robot_uid=LIBERO_ROBOTIQ_UID
        )
    with pytest.raises(ValueError, match="Unsupported LIBERO robot_uid"):
        apply_libero_init_state(
            fake_env,
            np.zeros(110, dtype=np.float64),
            robot_uid="bad_uid",  # type: ignore[arg-type]
        )
