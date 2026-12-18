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


def test_apply_libero_init_state_resets_panda_controller_and_gripper():
    """apply_libero_init_state resets controller goal and gripper.current_action for panda."""
    ctrl_calls: list[str] = []
    ctrl = SimpleNamespace(
        update=lambda force=False: ctrl_calls.append(f"update:{force}"),
        reset_goal=lambda: ctrl_calls.append("reset_goal"),
    )
    gripper = SimpleNamespace(dof=1, current_action=np.array([0.85, -0.85]))
    fake_env = SimpleNamespace(
        set_init_state=lambda st: {"applied_len": len(st)},
        env=SimpleNamespace(robots=[SimpleNamespace(controller=ctrl, gripper=gripper)]),
    )
    obs = apply_libero_init_state(
        fake_env, np.zeros(10, dtype=np.float64), robot_uid=LIBERO_PANDA_UID
    )
    assert obs == {"applied_len": 10}
    assert ctrl_calls == ["update:True", "reset_goal"]
    np.testing.assert_allclose(gripper.current_action, np.zeros(1))


def test_reset_libero_episode_camera_state_and_zero_settle():
    """_reset_libero_episode always restores camera observables and supports settle_steps=0."""
    from evaluations.cross_sim import libero_env

    step_cam_states: list[bool] = []
    init_cam_states: list[bool] = []

    class _ObsFlag:
        def __init__(self, enabled: bool) -> None:
            self._enabled = enabled

    class _FakeRobEnv:
        def __init__(self) -> None:
            self._observables = {
                "agentview_image": _ObsFlag(False),
                "robot0_eye_in_hand_image": _ObsFlag(False),
            }
            self.robots = [
                SimpleNamespace(
                    controller=SimpleNamespace(
                        update=lambda force=False: None, reset_goal=lambda: None
                    ),
                    gripper=SimpleNamespace(dof=1, current_action=np.array([1.0])),
                )
            ]

    class _FakeLiberoWrapper:
        def __init__(self) -> None:
            self.env = _FakeRobEnv()

        def seed(self, _s: int) -> None:
            pass

        def reset(self) -> None:
            # Simulate hard_reset=True recreating enabled observables.
            self.env._observables = {
                "agentview_image": _ObsFlag(True),
                "robot0_eye_in_hand_image": _ObsFlag(True),
            }

        def set_init_state(self, _st: np.ndarray) -> dict[str, bool]:
            init_cam_states.append(self.env._observables["agentview_image"]._enabled)
            return {"agentview_image": True}

        def step(self, _act: list[float]):
            step_cam_states.append(self.env._observables["agentview_image"]._enabled)
            return {"agentview_image": True}, 0.0, False, {}

    # 1) skip_intermediate_renders=True with settle_steps=3 disables during init & steps 0..1, enables on step 2.
    env = _FakeLiberoWrapper()
    obs = libero_env._reset_libero_episode(
        env,
        seed=1,
        init_state=np.zeros(4),
        robot_uid=LIBERO_PANDA_UID,
        settle_steps=3,
        skip_intermediate_renders=True,
    )
    assert obs is not None
    assert init_cam_states == [False]
    assert step_cam_states == [False, False, True]
    assert env.env._observables["agentview_image"]._enabled is True

    # 2) settle_steps=0 returns valid obs and re-enables cameras left disabled by a prior run.
    env.env._observables["agentview_image"]._enabled = False
    env.env._observables["robot0_eye_in_hand_image"]._enabled = False
    init_cam_states.clear()
    step_cam_states.clear()
    obs0 = libero_env._reset_libero_episode(
        env,
        seed=2,
        init_state=np.zeros(4),
        robot_uid=LIBERO_PANDA_UID,
        settle_steps=0,
        skip_intermediate_renders=True,
    )
    assert obs0 == {"agentview_image": True}
    assert init_cam_states == [True]
    assert step_cam_states == []
    assert env.env._observables["agentview_image"]._enabled is True
    assert env.env._observables["robot0_eye_in_hand_image"]._enabled is True


def test_check_libero_gripper_contact_vectorized_prefilter(
    monkeypatch: pytest.MonkeyPatch,
):
    """_check_libero_gripper_contact pre-filters contacts before calling mj_contactForce."""
    import mujoco

    from evaluations.cross_sim import libero_env

    force_calls: list[int] = []

    def _fake_contact_force(_m, _d, idx: int, buf: np.ndarray) -> None:
        force_calls.append(idx)
        buf[:] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr(mujoco, "mj_contactForce", _fake_contact_force)

    class _FakeContactList:
        def __init__(self, pairs: list[tuple[int, int]]) -> None:
            self.geom1 = np.array([p[0] for p in pairs], dtype=np.int32)
            self.geom2 = np.array([p[1] for p in pairs], dtype=np.int32)
            self._items = [
                SimpleNamespace(frame=np.eye(3, dtype=np.float64).reshape(-1))
                for _ in pairs
            ]

        def __getitem__(self, idx: int) -> SimpleNamespace:
            return self._items[idx]

    def _make_env(pairs: list[tuple[int, int]]):
        sim = SimpleNamespace(
            model=SimpleNamespace(_model=None),
            data=SimpleNamespace(
                _data=None, ncon=len(pairs), contact=_FakeContactList(pairs)
            ),
        )
        return SimpleNamespace(env=SimpleNamespace(sim=sim))

    # Unilateral contact (only left finger hits target) -> short-circuits with 0 mj_contactForce calls.
    assert (
        libero_env._check_libero_gripper_contact(
            _make_env([(1, 9), (10, 50), (3, 4)]), {10}, {20}, {50}
        )
        is False
    )
    assert force_calls == []

    # Bilateral contact -> evaluates only the 2 matching contacts out of 4.
    assert (
        libero_env._check_libero_gripper_contact(
            _make_env([(1, 2), (10, 50), (3, 4), (50, 20)]), {10}, {20}, {50}
        )
        is True
    )
    assert force_calls == [1, 3]
