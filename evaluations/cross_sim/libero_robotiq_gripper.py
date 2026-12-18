# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""D18-aligned Robotiq 2F-85 gripper and camera alignment helpers for LIBERO (robosuite)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import PANDA_TO_D18_EE_ROT

LiberoRobotUid = Literal["panda", "panda_robotiq85"]
LIBERO_PANDA_UID: LiberoRobotUid = "panda"
LIBERO_ROBOTIQ_UID: LiberoRobotUid = "panda_robotiq85"
LIBERO_SUPPORTED_ROBOT_UIDS: tuple[LiberoRobotUid, ...] = (
    LIBERO_PANDA_UID,
    LIBERO_ROBOTIQ_UID,
)
ROBOTIQ_GRIPPER_NAME = "Robotiq2F85AlignedGripper"

# 7-DoF arm reset pose for LIBERO Robotiq 2F-85, frozen for benchmark comparability
# with historical EXP-016 panels. Matches ManiSkill3 ALIGNED_FR3_ROBOTIQ_RESET_QPOS on
# joints 1..6; j7=+pi/4 compensates robosuite panda/robot.xml right_hand's fixed -pi/4
# flange rotation (yielding a 90 deg Z-yaw relative to the URDF flange frame while
# keeping all 7 arm joints inside D18 [q01, q99]). Do not change silently.
ALIGNED_LIBERO_ARM_QPOS = np.array(
    [0.0, -0.30, 0.0, -2.20, 0.0, 1.90, np.pi / 4.0],
    dtype=np.float64,
)

# D18 calibrated primary camera in robot-base frame (OpenCV: +X right, +Y down, +Z fwd),
# from vla_sim_datagen/config.py:DEFAULT_PRIMARY_CAM2WORLD_CV & DEFAULT_PRIMARY_INTRINSICS.
D18_PRIMARY_CAM2WORLD_CV = np.array(
    [
        [
            -0.5419317260458737,
            -0.4029199587645309,
            0.737540175945778,
            -0.11750917724395007,
        ],
        [
            -0.8402047010071803,
            0.27972732837377967,
            -0.46455213073055934,
            0.35161732735353834,
        ],
        [
            -0.019132817627707854,
            -0.8714402610564058,
            -0.4901283573713814,
            0.593920675034698,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
D18_PRIMARY_FOVY_DEG = float(np.rad2deg(2.0 * np.arctan(720.0 / (2.0 * 907.5883))))

# D18 calibrated wrist camera on link7 (MuJoCo OpenGL: +X right, +Y up, -Z fwd),
# from vla_sim_datagen/config.py:DEFAULT_WRIST_POS / DEFAULT_WRIST_QUAT_WXYZ / DEFAULT_WRIST_INTRINSICS.
D18_WRIST_POS_LINK7 = np.array([-0.0111594, -0.0986077, 0.118217], dtype=np.float64)
_D18_WRIST_QUAT_RAW = np.array(
    [-0.0406168, 0.00948838, 0.969315, -0.242259], dtype=np.float64
)
D18_WRIST_QUAT_WXYZ = _D18_WRIST_QUAT_RAW / np.linalg.norm(_D18_WRIST_QUAT_RAW)
D18_WRIST_FOVY_DEG = float(np.rad2deg(2.0 * np.arctan(720.0 / (2.0 * 908.881))))

_CV_TO_MJ_CAM = np.diag([1.0, -1.0, -1.0])
# robosuite panda/robot.xml places right_hand at z=0.1065 m from link7.
_ROBOSUITE_RIGHT_HAND_Z = 0.1065
# Coupling (10.8 mm) + Robotiq base-to-pad-center (144.2 mm) = 155.0 mm (total 261.5 mm from link7).
_ROBOTIQ_COUPLING_Z = 0.0108
_ROBOTIQ_TCP_Z = 0.1442
# Pad box half-thickness in Y (12 mm solid backing to prevent MuJoCo tunneling), with inner
# contact face kept at exact y = -0.0251953 (center at -0.0251953 + 0.006 = -0.0191953).
_PAD_HALF_THICKNESS_Y = 0.006
_PAD_CENTER_Y = -0.0251953 + _PAD_HALF_THICKNESS_Y
ROBOTIQ_MAX_OPEN_WIDTH_M = 0.086
PANDA_MAX_OPEN_WIDTH_M = 0.080
_PANDA_GRIPPER_DOF = 2
_ROBOTIQ_GRIPPER_DOF = 6
# Smooth per-substep command rate limit (25 substeps/20Hz step -> full stroke in ~0.27 s).
_ROBOTIQ_ACTION_SPEED = 0.015


def _resolve_robotiq_mesh_dir() -> Path:
    """Resolve Robotiq 2F-85 STL meshes from installed ``robosuite`` without importing it."""
    spec = importlib.util.find_spec("robosuite")
    if spec is None or not spec.origin:
        raise FileNotFoundError(
            "Installed 'robosuite' package not found for Robotiq 2F-85 meshes"
        )
    mesh_dir = (
        Path(spec.origin).resolve().parent
        / "models"
        / "assets"
        / "grippers"
        / "meshes"
        / "robotiq_85_gripper"
    )
    required = (
        "robotiq_arg2f_base_link.stl",
        "robotiq_gripper_coupling_vis.stl",
        "robotiq_arg2f_85_outer_knuckle_vis.stl",
        "robotiq_arg2f_85_outer_knuckle.stl",
        "robotiq_arg2f_85_outer_finger_vis.stl",
        "robotiq_arg2f_85_outer_finger.stl",
        "robotiq_arg2f_85_inner_finger_vis.stl",
        "robotiq_arg2f_85_inner_finger.stl",
        "robotiq_arg2f_85_inner_knuckle_vis.stl",
        "robotiq_arg2f_85_inner_knuckle.stl",
        "robotiq_arg2f_85_pad_vis.stl",
    )
    missing = [f for f in required if not (mesh_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing Robotiq 2F-85 meshes in {mesh_dir}: {missing}"
        )
    return mesh_dir


def build_robotiq_2f85_mjcf() -> Path:
    """Deterministically build and atomically cache a 4-bar Robotiq 2F-85 MJCF for robosuite."""
    m = str(_resolve_robotiq_mesh_dir())
    finger_blocks = []
    for side, outer_joint, y_sign, quat_attr in (
        ("left", "finger_joint", -1.0, ' quat="0 0 0 1"'),
        ("right", "right_outer_knuckle_joint", 1.0, ""),
    ):
        finger_blocks.append(
            f"""      <body name="{side}_outer_knuckle" pos="0 {y_sign * 0.0306011:.7f} 0.054904"{quat_attr}>
        <inertial pos="0 0.030 0.015" mass="0.031" diaginertia="5.1e-5 4.9e-5 5.0e-6"/>
        <joint name="{outer_joint}" pos="0 0 0" axis="1 0 0" limited="true" range="0 0.85" damping="0.8"/>
        <geom type="mesh" contype="0" conaffinity="0" group="1" rgba="0.72 0.74 0.78 1" name="{side}_outer_knuckle_visual" mesh="robotiq_outer_knuckle_vis"/>
        <geom pos="0 0.0315 -0.0041" type="mesh" contype="0" conaffinity="0" group="1" rgba="0.14 0.14 0.14 1" name="{side}_outer_finger_visual" mesh="robotiq_outer_finger_vis"/>
        <geom pos="0 0.0315 -0.0041" type="mesh" group="0" contype="0" conaffinity="1" rgba="0.14 0.14 0.14 1" name="{side}_outer_finger_collision" mesh="robotiq_outer_finger" solref="0.005 1" solimp="0.95 0.99 0.001"/>
        <body name="{side}_inner_finger" pos="0 0.0376 0.043">
          <inertial pos="0 -0.010 0.020" mass="0.016" diaginertia="1.6e-5 1.5e-5 1.5e-6"/>
          <joint name="{side}_inner_finger_joint" pos="0 0 0" axis="1 0 0" limited="true" range="-0.90 0.10" damping="0.2"/>
          <geom type="mesh" contype="0" conaffinity="0" group="1" rgba="0.32 0.32 0.32 1" name="{side}_inner_finger_visual" mesh="robotiq_inner_finger_vis"/>
          <geom type="mesh" contype="0" conaffinity="0" group="1" rgba="0.22 0.22 0.22 1" name="{side}_pad_visual" mesh="robotiq_pad_vis"/>
          <geom size="0.011 {_PAD_HALF_THICKNESS_Y} 0.01875" pos="0 {_PAD_CENTER_Y:.7f} 0.03242" type="box" group="0" contype="1" conaffinity="1" condim="4" friction="2.0 0.05 0.0001" solref="0.005 1" solimp="0.95 0.99 0.001" name="{side}_fingerpad_collision"/>
        </body>
      </body>
      <body name="{side}_inner_knuckle" pos="0 {y_sign * 0.0127:.4f} 0.06142"{quat_attr}>
        <inertial pos="0 0.025 0.025" mass="0.027" diaginertia="2.8e-5 2.6e-5 2.8e-6"/>
        <joint name="{side}_inner_knuckle_joint" pos="0 0 0" axis="1 0 0" limited="true" range="-0.05 0.90" damping="0.2"/>
        <geom type="mesh" contype="0" conaffinity="0" group="1" rgba="0.14 0.14 0.14 1" name="{side}_inner_knuckle_visual" mesh="robotiq_inner_knuckle_vis"/>
      </body>"""
        )
    fingers_xml = "\n".join(finger_blocks)

    xml_text = f"""<mujoco model="robotiq_2f85_aligned">
  <asset>
    <mesh name="robotiq_coupling_vis" file="{m}/robotiq_gripper_coupling_vis.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_base" file="{m}/robotiq_arg2f_base_link.stl"/>
    <mesh name="robotiq_outer_knuckle" file="{m}/robotiq_arg2f_85_outer_knuckle.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_outer_finger" file="{m}/robotiq_arg2f_85_outer_finger.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_inner_finger" file="{m}/robotiq_arg2f_85_inner_finger.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_inner_knuckle" file="{m}/robotiq_arg2f_85_inner_knuckle.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_outer_knuckle_vis" file="{m}/robotiq_arg2f_85_outer_knuckle_vis.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_outer_finger_vis" file="{m}/robotiq_arg2f_85_outer_finger_vis.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_inner_finger_vis" file="{m}/robotiq_arg2f_85_inner_finger_vis.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_inner_knuckle_vis" file="{m}/robotiq_arg2f_85_inner_knuckle_vis.stl" scale="0.001 0.001 0.001"/>
    <mesh name="robotiq_pad_vis" file="{m}/robotiq_arg2f_85_pad_vis.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <equality>
    <joint joint1="left_inner_knuckle_joint" joint2="finger_joint" polycoef="0 1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="left_inner_finger_joint" joint2="finger_joint" polycoef="0 -1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="right_inner_knuckle_joint" joint2="right_outer_knuckle_joint" polycoef="0 1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="right_inner_finger_joint" joint2="right_outer_knuckle_joint" polycoef="0 -1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </equality>
  <actuator>
    <position name="finger_1" ctrllimited="true" kp="20" forcelimited="true" forcerange="-3.5 3.5" joint="finger_joint" ctrlrange="0 0.81"/>
    <position name="finger_2" ctrllimited="true" kp="20" forcelimited="true" forcerange="-3.5 3.5" joint="right_outer_knuckle_joint" ctrlrange="0 0.81"/>
  </actuator>
  <worldbody>
    <body name="robotiq_85_adapter_link" pos="0 0 {_ROBOTIQ_COUPLING_Z}">
      <site name="ft_frame" pos="0 0 0" size="0.01 0.01 0.01" rgba="1 0 0 1" type="sphere" group="1"/>
      <body name="eef" pos="0 0 {_ROBOTIQ_TCP_Z}" quat="1 0 0 0">
        <site name="grip_site" pos="0 0 0" size="0.01 0.01 0.01" rgba="1 0 0 0.5" type="sphere" group="1"/>
        <site name="ee_x" pos="0.1 0 0" size="0.005 0.1" quat="0.707105 0 0.707108 0" rgba="1 0 0 0" type="cylinder" group="1"/>
        <site name="ee_y" pos="0 0.1 0" size="0.005 0.1" quat="0.707105 0.707108 0 0" rgba="0 1 0 0" type="cylinder" group="1"/>
        <site name="ee_z" pos="0 0 0.1" size="0.005 0.1" quat="1 0 0 0" rgba="0 0 1 0" type="cylinder" group="1"/>
        <site name="grip_site_cylinder" pos="0 0 0" size="0.005 10" rgba="0 1 0 0.3" type="cylinder" group="1"/>
      </body>
      <inertial pos="0 0 0.035" mass="0.30" diaginertia="0.00026 0.00023 0.00015"/>
      <geom pos="0 0 -0.004" type="mesh" contype="0" conaffinity="0" group="1" rgba="0.14 0.14 0.14 1" name="coupling_visual" mesh="robotiq_coupling_vis"/>
      <geom type="mesh" contype="0" conaffinity="0" group="1" rgba="0.14 0.14 0.14 1" name="hand_visual" mesh="robotiq_base"/>
      <geom type="mesh" group="0" contype="0" conaffinity="1" rgba="0.14 0.14 0.14 1" mesh="robotiq_base" name="hand_collision"/>
{fingers_xml}
    </body>
  </worldbody>
  <sensor>
    <force name="force_ee" site="ft_frame"/>
    <torque name="torque_ee" site="ft_frame"/>
  </sensor>
</mujoco>
"""
    xml_bytes = xml_text.encode("utf-8")
    digest = hashlib.sha256(xml_bytes).hexdigest()[:12]
    out_path = Path(tempfile.gettempdir()) / f"rlinf_libero_robotiq2f85_{digest}.xml"
    if not out_path.is_file():
        tmp_path = out_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_path.write_bytes(xml_bytes)
        os.replace(tmp_path, out_path)
    return out_path


def register_libero_robotiq_gripper() -> str:
    """Idempotently register ``Robotiq2F85AlignedGripper`` into robosuite's gripper registry."""
    from robosuite.models.grippers import GRIPPER_MAPPING, GripperModel

    if ROBOTIQ_GRIPPER_NAME not in GRIPPER_MAPPING:
        xml_path = str(build_robotiq_2f85_mjcf())

        class Robotiq2F85AlignedGripper(GripperModel):
            """4-bar parallelogram Robotiq 2F-85 gripper with continuous [-1, 1] open/close control."""

            def __init__(self, idn: int = 0) -> None:
                super().__init__(xml_path, idn=idn)
                self.current_action = np.array([-1.0, -1.0], dtype=np.float64)

            def format_action(self, action: np.ndarray) -> np.ndarray:
                assert len(action) == 1
                cur = np.asarray(self.current_action, dtype=np.float64)
                if cur.shape != (2,):
                    cur = np.full(2, float(cur.reshape(-1)[0]), dtype=np.float64)
                target = float(np.clip(action[0], -1.0, 1.0))
                delta = np.clip(
                    target - cur,
                    -_ROBOTIQ_ACTION_SPEED,
                    _ROBOTIQ_ACTION_SPEED,
                )
                self.current_action = np.clip(cur + delta, -1.0, 1.0)
                return self.current_action

            @property
            def dof(self) -> int:
                return 1

            @property
            def init_qpos(self) -> np.ndarray:
                return np.zeros(_ROBOTIQ_GRIPPER_DOF, dtype=np.float64)

            @property
            def _important_geoms(self) -> dict[str, list[str]]:
                return {
                    "left_finger": [
                        "left_outer_finger_collision",
                        "left_fingerpad_collision",
                    ],
                    "right_finger": [
                        "right_outer_finger_collision",
                        "right_fingerpad_collision",
                    ],
                    "left_fingerpad": ["left_fingerpad_collision"],
                    "right_fingerpad": ["right_fingerpad_collision"],
                }

        GRIPPER_MAPPING[ROBOTIQ_GRIPPER_NAME] = Robotiq2F85AlignedGripper
    return ROBOTIQ_GRIPPER_NAME


def compute_d18_wrist_pose_in_right_hand() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos_xyz, quat_wxyz)`` of D18 wrist camera in robosuite ``right_hand`` frame."""
    pos_d18_from_rh = np.array(
        [
            D18_WRIST_POS_LINK7[0],
            D18_WRIST_POS_LINK7[1],
            D18_WRIST_POS_LINK7[2] - _ROBOSUITE_RIGHT_HAND_Z,
        ],
        dtype=np.float64,
    )
    pos_rh = PANDA_TO_D18_EE_ROT @ pos_d18_from_rh
    r_d18_wri = Rotation.from_quat(
        [
            D18_WRIST_QUAT_WXYZ[1],
            D18_WRIST_QUAT_WXYZ[2],
            D18_WRIST_QUAT_WXYZ[3],
            D18_WRIST_QUAT_WXYZ[0],
        ]
    ).as_matrix()
    r_rh_wri = PANDA_TO_D18_EE_ROT @ r_d18_wri
    q_xyzw = Rotation.from_matrix(r_rh_wri).as_quat()
    quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    return pos_rh, quat_wxyz


def apply_d18_aligned_cameras(env: Any) -> None:
    """Align LIBERO ``agentview`` and ``robot0_eye_in_hand`` cameras to D18 geometry.

    Must be called after every ``env.reset()`` (robosuite reloads XML on ``hard_reset=True``).
    """
    sim = env.env.sim
    m, d = sim.model, sim.data
    base_bid = m.body_name2id("robot0_base")
    base_pos = d.body_xpos[base_bid].astype(np.float64).copy()
    base_rot = d.body_xmat[base_bid].reshape(3, 3).astype(np.float64).copy()

    ext_cid = m.camera_name2id("agentview")
    if int(m.cam_bodyid[ext_cid]) != 0:
        raise RuntimeError(
            f"Expected 'agentview' attached to worldbody (0), got bodyid={m.cam_bodyid[ext_cid]}"
        )
    ext_pos_w = base_pos + base_rot @ D18_PRIMARY_CAM2WORLD_CV[:3, 3]
    ext_rot_mj = base_rot @ D18_PRIMARY_CAM2WORLD_CV[:3, :3] @ _CV_TO_MJ_CAM
    ext_q_xyzw = Rotation.from_matrix(ext_rot_mj).as_quat()
    m.cam_pos[ext_cid] = ext_pos_w
    m.cam_quat[ext_cid] = np.array(
        [ext_q_xyzw[3], ext_q_xyzw[0], ext_q_xyzw[1], ext_q_xyzw[2]], dtype=np.float64
    )
    m.cam_fovy[ext_cid] = D18_PRIMARY_FOVY_DEG

    wri_cid = m.camera_name2id("robot0_eye_in_hand")
    rh_bid = m.body_name2id("robot0_right_hand")
    if int(m.cam_bodyid[wri_cid]) != rh_bid:
        raise RuntimeError(
            f"Expected 'robot0_eye_in_hand' attached to robot0_right_hand ({rh_bid}), "
            f"got bodyid={m.cam_bodyid[wri_cid]}"
        )
    wri_pos_rh, wri_quat_wxyz = compute_d18_wrist_pose_in_right_hand()
    m.cam_pos[wri_cid] = wri_pos_rh
    m.cam_quat[wri_cid] = wri_quat_wxyz
    m.cam_fovy[wri_cid] = D18_WRIST_FOVY_DEG
    sim.forward()


def apply_libero_init_state(
    env: Any,
    init_state: np.ndarray,
    *,
    robot_uid: LiberoRobotUid,
) -> dict[str, Any]:
    """Apply frozen LIBERO ``init_state`` for either Panda (2-DoF) or Robotiq 2F-85 (6-DoF)."""
    if robot_uid == LIBERO_PANDA_UID:
        obs = env.set_init_state(init_state)
        robots = getattr(getattr(env, "env", None), "robots", None)
        if robots:
            robot0 = robots[0]
            ctrl = getattr(robot0, "controller", None)
            if ctrl is not None:
                if hasattr(ctrl, "update"):
                    ctrl.update(force=True)
                if hasattr(ctrl, "reset_goal"):
                    ctrl.reset_goal()
            gripper = getattr(robot0, "gripper", None)
            if gripper is not None and hasattr(gripper, "current_action"):
                dof = getattr(gripper, "dof", None)
                gripper.current_action = (
                    np.zeros(int(dof), dtype=np.float64)
                    if dof is not None
                    else np.zeros_like(
                        np.asarray(gripper.current_action, dtype=np.float64)
                    )
                )
        return obs
    if robot_uid != LIBERO_ROBOTIQ_UID:
        raise ValueError(f"Unsupported LIBERO robot_uid: {robot_uid!r}")

    sim = env.env.sim
    m = sim.model
    dof_diff = _ROBOTIQ_GRIPPER_DOF - _PANDA_GRIPPER_DOF
    nq_panda = int(m.nq) - dof_diff
    nv_panda = int(m.nv) - dof_diff
    expected_len = 1 + nq_panda + nv_panda
    arr = np.asarray(init_state, dtype=np.float64)
    if arr.shape != (expected_len,):
        raise ValueError(
            f"LIBERO init_state length mismatch for {robot_uid!r}: "
            f"got {arr.shape}, expected ({expected_len},)"
        )

    st = sim.get_state()
    st.time = float(arr[0])
    qpos_panda = arr[1 : 1 + nq_panda]
    qvel_panda = arr[1 + nq_panda :]
    st.qpos[:7] = ALIGNED_LIBERO_ARM_QPOS
    st.qpos[7 : 7 + _ROBOTIQ_GRIPPER_DOF] = 0.0
    st.qpos[7 + _ROBOTIQ_GRIPPER_DOF :] = qpos_panda[7 + _PANDA_GRIPPER_DOF :]
    st.qvel[:] = 0.0
    st.qvel[7 + _ROBOTIQ_GRIPPER_DOF :] = qvel_panda[7 + _PANDA_GRIPPER_DOF :]
    sim.set_state(st)
    sim.forward()
    ctrl = env.env.robots[0].controller
    ctrl.update(force=True)
    ctrl.reset_goal()
    env.env.robots[0].gripper.current_action = np.array([-1.0, -1.0], dtype=np.float64)
    env.check_success()
    env._post_process()
    env._update_observables(force=True)
    return env.env._get_observations()


def resolve_libero_pad_geom_ids(env: Any) -> tuple[int, int]:
    """Resolve exact ``(left_pad_gid, right_pad_gid)`` for physical aperture measurement."""
    sim = env.env.sim
    ig = env.env.robots[0].gripper.important_geoms
    left_pads = ig.get("left_fingerpad", [])
    right_pads = ig.get("right_fingerpad", [])
    if not left_pads or not right_pads:
        raise RuntimeError("Missing left_fingerpad / right_fingerpad in gripper geoms")
    return (
        int(sim.model.geom_name2id(left_pads[0])),
        int(sim.model.geom_name2id(right_pads[0])),
    )


def get_libero_gripper_width_m(
    env: Any,
    obs: dict[str, Any],
    *,
    robot_uid: LiberoRobotUid,
    pad_geom_ids: tuple[int, int],
) -> float:
    """Return physical gripper inner-pad aperture in meters."""
    if robot_uid == LIBERO_PANDA_UID:
        return float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])
    if robot_uid == LIBERO_ROBOTIQ_UID:
        sim = env.env.sim
        l_gid, r_gid = pad_geom_ids
        p_left = sim.data.geom_xpos[l_gid].astype(np.float64)
        p_right = sim.data.geom_xpos[r_gid].astype(np.float64)
        eef_rot = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
        center_dist = abs(float(np.dot(p_right - p_left, eef_rot[:, 1])))
        return float(max(0.0, center_dist - 2.0 * _PAD_HALF_THICKNESS_Y))
    raise ValueError(f"Unsupported LIBERO robot_uid: {robot_uid!r}")
