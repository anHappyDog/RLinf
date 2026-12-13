# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ManiSkill3 FR3 + Robotiq 2F-85 + D18 wrist-cam agent."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    PANDA_TO_D18_EE_ROT,
    check_state_bounds,
    make_policy_obs,
)
from evaluations.cross_sim.fr3_robotiq_agent import (
    _LOOP_ANCHOR_INNER_FINGER,
    _LOOP_ANCHOR_INNER_KNUCKLE,
    _PAD_INNER_FACE_Y,
    _ROBOTIQ_COUPLING_Z,
    _ROBOTIQ_TCP_Z,
    ALIGNED_FR3_ROBOTIQ_RESET_QPOS,
    D18_WRIST_CAM_FOVY_RAD,
    D18_WRIST_CAM_POS,
    D18_WRIST_CAM_QUAT_SAPIEN_WXYZ,
    FR3_ROBOTIQ_UID,
    build_fr3_robotiq_urdf,
)
from evaluations.cross_sim.maniskill_env import (
    ALIGNED_PANDA_RESET_QPOS,
    DEFAULT_ROBOT_UID,
    _ensure_robot_registered,
    _reset_qpos_for_robot,
)


def test_urdf_builder_deterministic_structure_and_meshes():
    p1 = build_fr3_robotiq_urdf()
    p2 = build_fr3_robotiq_urdf()
    assert p1 == p2 and p1.is_file()

    root = ET.parse(p1).getroot()
    assert root.attrib["name"] == FR3_ROBOTIQ_UID

    link_names = {el.attrib["name"] for el in root.findall("link")}
    joint_elems = {el.attrib["name"]: el for el in root.findall("joint")}

    # Legacy Panda gripper & realsense links must be stripped.
    for old_link in (
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
        "camera_link",
    ):
        assert old_link not in link_names

    # Required arm + Robotiq 4-bar + TCP links must exist.
    for req_link in (
        "panda_link0",
        "panda_link7",
        "panda_link8",
        "robotiq_arg2f_base_link",
        "panda_hand_tcp",
        "left_outer_knuckle",
        "right_outer_knuckle",
        "left_inner_knuckle",
        "right_inner_knuckle",
        "left_inner_finger",
        "right_inner_finger",
        "left_inner_finger_pad",
        "right_inner_finger_pad",
    ):
        assert req_link in link_names

    # Active joint order must place panda_joint1..7 first (indices 0..6) for qpos[:7].
    active_joints = [
        el.attrib["name"]
        for el in root.findall("joint")
        if el.attrib.get("type") in ("revolute", "prismatic", "continuous")
    ]
    assert active_joints[:7] == [f"panda_joint{i}" for i in range(1, 8)]
    assert len(active_joints) == 13

    # Exact D18 TCP Z offset from panda_link7: 0.107 + 0.0108 + 0.1442 == 0.262 m.
    assert np.isclose(0.107 + _ROBOTIQ_COUPLING_Z + _ROBOTIQ_TCP_Z, 0.262, atol=1e-6)

    # Exact R_link7_tcp @ PANDA_TO_D18_EE_ROT == I (aligns Robotiq closing axis with D18 +x).
    base_rpy = [
        float(v)
        for v in joint_elems["robotiq_base_joint"].find("origin").attrib["rpy"].split()
    ]
    r_link7_tcp = Rotation.from_euler("xyz", base_rpy).as_matrix()
    assert np.allclose(r_link7_tcp @ PANDA_TO_D18_EE_ROT, np.eye(3), atol=1e-6)

    # All mesh paths must be absolute and exist inside installed site-packages.
    meshes = [m.attrib["filename"] for m in root.iter("mesh")]
    assert len(meshes) >= 20
    for mpath in meshes:
        mp = Path(mpath)
        assert mp.is_absolute() and mp.is_file(), f"Invalid mesh path: {mpath}"


def test_robotiq_4bar_parallelogram_closure_and_aperture():
    p_ik_anchor = np.array(_LOOP_ANCHOR_INNER_KNUCKLE, dtype=np.float64)
    p_if_anchor = np.array(_LOOP_ANCHOR_INNER_FINGER, dtype=np.float64)

    widths_mm: list[float] = []
    for theta in (0.0, 0.2, 0.4, 0.6, 0.8):
        pad_y = {}
        for side, sign, yaw in (("left", -1.0, np.pi), ("right", 1.0, 0.0)):
            r_side = Rotation.from_euler("z", yaw).as_matrix()
            p_a = np.array([0.0, sign * 0.0306011, 0.054904])
            p_b = np.array([0.0, sign * 0.0127, 0.06142])
            # Closing rotation around local -X by q=-theta equals +theta around +X.
            r_ok = r_side @ Rotation.from_euler("x", theta).as_matrix()
            p_c = p_a + r_ok @ p_ik_anchor
            p_d_ik = p_b + r_ok @ p_ik_anchor
            p_d_if = p_c + r_side @ p_if_anchor
            assert np.linalg.norm(p_d_ik - p_d_if) < 1e-12
            p_pad = p_c + r_side @ np.array([0.0, _PAD_INNER_FACE_Y, 0.03242])
            pad_y[side] = float(p_pad[1])
        widths_mm.append((pad_y["right"] - pad_y["left"]) * 1000.0)

    # Monotonically decreasing from ~86 mm open to ~1.5 mm at 0.8 rad.
    assert all(widths_mm[i] > widths_mm[i + 1] for i in range(len(widths_mm) - 1))
    assert 84.0 < widths_mm[0] < 87.5
    assert 0.0 < widths_mm[-1] < 3.0


def test_d18_wrist_cam_extrinsics_and_reset_pose_bounds():
    q_wxyz = np.array(D18_WRIST_CAM_QUAT_SAPIEN_WXYZ, dtype=np.float64)
    assert np.isclose(np.linalg.norm(q_wxyz), 1.0, atol=1e-6)
    r_sap = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
    ray_tcp = np.array([0.0, 0.0, 0.262]) - np.array(D18_WRIST_CAM_POS)
    tcp_in_cam = r_sap.T @ ray_tcp
    # SAPIEN camera: +X forward, +Y left, +Z up -> TCP must lie cleanly in front near center.
    assert 0.15 < tcp_in_cam[0] < 0.20
    assert abs(tcp_in_cam[1]) < 0.01
    assert 0.0 < tcp_in_cam[2] < 0.04
    assert np.isclose(np.rad2deg(D18_WRIST_CAM_FOVY_RAD), 43.22, atol=0.1)

    assert ALIGNED_FR3_ROBOTIQ_RESET_QPOS.shape == (13,)
    assert np.allclose(ALIGNED_FR3_ROBOTIQ_RESET_QPOS[7:], 0.0)
    bounds = check_state_bounds(np.append(ALIGNED_FR3_ROBOTIQ_RESET_QPOS[:7], 0.086))
    assert bounds["in_bounds"] is True and bounds["oob_dims"] == []


def test_robot_uid_defaults_validation_and_wrist_rotation_flag():
    assert DEFAULT_ROBOT_UID == "panda_wristcam"
    assert (
        _reset_qpos_for_robot("panda_wristcam").shape == ALIGNED_PANDA_RESET_QPOS.shape
    )
    assert _reset_qpos_for_robot(FR3_ROBOTIQ_UID).shape == (13,)
    with pytest.raises(ValueError, match="Unsupported ManiSkill robot_uid"):
        _ensure_robot_registered("not_a_robot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported ManiSkill robot_uid"):
        _reset_qpos_for_robot("not_a_robot")  # type: ignore[arg-type]

    # FR3 wrist camera is natively right-side-up (rotate_wrist_180=False).
    ext = np.zeros((2, 2, 3), dtype=np.uint8)
    wri = np.array([[[1, 0, 0], [2, 0, 0]], [[3, 0, 0], [4, 0, 0]]], dtype=np.uint8)
    obs = make_policy_obs(
        ext,
        wri,
        prompt="Pick up the red cube.",
        joint_qpos7=ALIGNED_FR3_ROBOTIQ_RESET_QPOS[:7],
        gripper_width_m=0.086,
        state_mode="mask_arm_qpos",
        rotate_wrist_180=False,
    )
    assert obs["raw_images"]["left_wrist_0_rgb"][0, 0, 0] == 1
    assert obs["raw_images"]["left_wrist_0_rgb"][1, 1, 0] == 4
