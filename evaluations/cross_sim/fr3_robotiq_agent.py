# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Custom ManiSkill3 FR3 + Robotiq 2F-85 + D18-aligned wrist-camera agent."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PassiveControllerConfig,
    PDEEPosControllerConfig,
    PDEEPoseControllerConfig,
    PDJointPosControllerConfig,
    PDJointPosMimicControllerConfig,
    deepcopy_dict,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.actor import Actor
from scipy.spatial.transform import Rotation

FR3_ROBOTIQ_UID = "fr3_robotiq_2f85_wristcam"

# 13-DoF reset pose: 7 arm joints inside D18 [q01, q99] with vertical top-down TCP at
# world [-0.1515, 0.0, 0.3512] (matching Panda workspace height) + 6 open gripper joints.
ALIGNED_FR3_ROBOTIQ_RESET_QPOS = np.array(
    [0.0, -0.30, 0.0, -2.20, 0.0, 1.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)

# D18 calibrated wrist camera on fr3_link7 (from vla_sim_datagen/config.py):
# MuJoCo OpenGL frame (+X right, +Y up, -Z fwd) mapped to SAPIEN (+X fwd, +Y left, +Z up).
D18_WRIST_CAM_POS = (-0.0111594, -0.0986077, 0.118217)
_D18_WRIST_QUAT_MJ_WXYZ = np.array(
    [-0.0406168, 0.00948838, 0.969315, -0.242259], dtype=np.float64
)
_MJ_TO_SAPIEN_CAM = np.array(
    [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], dtype=np.float64
)


def _compute_d18_wrist_quat_sapien_wxyz() -> tuple[float, float, float, float]:
    q = _D18_WRIST_QUAT_MJ_WXYZ / np.linalg.norm(_D18_WRIST_QUAT_MJ_WXYZ)
    r_mj = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    r_sap = r_mj @ _MJ_TO_SAPIEN_CAM
    q_xyzw = Rotation.from_matrix(r_sap).as_quat()
    return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


D18_WRIST_CAM_QUAT_SAPIEN_WXYZ = _compute_d18_wrist_quat_sapien_wxyz()
# Vertical FOV from D18 wrist intrinsics (fy=908.881 px at 720p): 43.22 deg.
D18_WRIST_CAM_FOVY_RAD = float(2.0 * np.arctan(720.0 / (2.0 * 908.881)))

# Robotiq 2F-85 4-bar parallelogram loop anchors (exact closure across [0, 0.85] rad).
_LOOP_ANCHOR_INNER_KNUCKLE = (0.0, 0.0376, 0.043)
_LOOP_ANCHOR_INNER_FINGER = (0.0, -0.0179011, 0.006516)
_PAD_HALF_THICKNESS_Y = 0.003175
_PAD_INNER_FACE_Y = -0.0251953
_PAD_CENTER_Z = 0.03242
# 10.8 mm coupling plate + 144.2 mm base-to-pad-center = 155.0 mm (D18 grasp_site at z=0.262).
_ROBOTIQ_COUPLING_Z = 0.0108
_ROBOTIQ_TCP_Z = 0.1442

_STRIP_PANDA_LINKS = frozenset(
    {
        "panda_hand",
        "panda_hand_tcp",
        "panda_leftfinger",
        "panda_rightfinger",
        "camera_base_link",
        "camera_link",
    }
)
_STRIP_PANDA_JOINTS = frozenset(
    {
        "panda_hand_joint",
        "panda_hand_tcp_joint",
        "panda_finger_joint1",
        "panda_finger_joint2",
        "realsense_joint",
        "camera_link_joint",
    }
)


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


def _build_robotiq_xml_fragment(mesh_dir: Path) -> str:
    """Return URDF XML links/joints for Robotiq 2F-85 mounted on ``panda_link8``."""
    m = str(mesh_dir)
    parts: list[str] = [
        """
  <material name="robotiq_black"><color rgba="0.14 0.14 0.14 1.0"/></material>
  <material name="robotiq_grey"><color rgba="0.32 0.32 0.32 1.0"/></material>
  <material name="robotiq_silver"><color rgba="0.72 0.74 0.78 1.0"/></material>
  <material name="robotiq_pad"><color rgba="0.22 0.22 0.22 1.0"/></material>
""",
        f"""
  <joint name="robotiq_base_joint" type="fixed">
    <parent link="panda_link8"/>
    <child link="robotiq_arg2f_base_link"/>
    <origin xyz="0 0 {_ROBOTIQ_COUPLING_Z}" rpy="0 0 -1.5707963267948966"/>
  </joint>
  <link name="robotiq_arg2f_base_link">
    <inertial>
      <origin xyz="0 0 0.035" rpy="0 0 0"/>
      <mass value="0.777441"/>
      <inertia ixx="0.00026" ixy="0" ixz="0" iyy="0.00023" iyz="0" izz="0.00015"/>
    </inertial>
    <visual>
      <origin xyz="0 0 -0.004" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_gripper_coupling_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_black"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_base_link.stl" scale="1 1 1"/></geometry>
      <material name="robotiq_black"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_base_link.stl" scale="1 1 1"/></geometry>
    </collision>
  </link>
  <link name="panda_hand_tcp"/>
  <joint name="panda_hand_tcp_joint" type="fixed">
    <parent link="robotiq_arg2f_base_link"/>
    <child link="panda_hand_tcp"/>
    <origin xyz="0 0 {_ROBOTIQ_TCP_Z}" rpy="0 0 0"/>
  </joint>
""",
    ]

    for side, sign, yaw in (
        ("left", -1.0, "3.141592653589793"),
        ("right", 1.0, "0"),
    ):
        parts.append(
            f"""
  <joint name="{side}_outer_knuckle_joint" type="revolute">
    <parent link="robotiq_arg2f_base_link"/>
    <child link="{side}_outer_knuckle"/>
    <origin xyz="0 {sign * 0.0306011:.7f} 0.054904" rpy="0 0 {yaw}"/>
    <axis xyz="-1 0 0"/>
    <limit lower="-0.85" upper="0.0" effort="100" velocity="2.0"/>
    <dynamics damping="0.05"/>
  </joint>
  <link name="{side}_outer_knuckle">
    <inertial>
      <origin xyz="0 0.030 0.015" rpy="0 0 0"/>
      <mass value="0.031146"/>
      <inertia ixx="5.1e-5" ixy="0" ixz="0" iyy="4.9e-5" iyz="0" izz="5.0e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_outer_knuckle_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_outer_knuckle.stl" scale="0.001 0.001 0.001"/></geometry>
    </collision>
  </link>
  <joint name="{side}_outer_finger_joint" type="fixed">
    <parent link="{side}_outer_knuckle"/>
    <child link="{side}_outer_finger"/>
    <origin xyz="0 0.0315 -0.0041" rpy="0 0 0"/>
  </joint>
  <link name="{side}_outer_finger">
    <inertial>
      <origin xyz="0 0.003 0.025" rpy="0 0 0"/>
      <mass value="0.0226"/>
      <inertia ixx="1.5e-5" ixy="0" ixz="0" iyy="1.5e-5" iyz="0" izz="2.0e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_outer_finger_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_black"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_outer_finger.stl" scale="0.001 0.001 0.001"/></geometry>
    </collision>
  </link>
  <joint name="{side}_inner_finger_joint" type="revolute">
    <parent link="{side}_outer_knuckle"/>
    <child link="{side}_inner_finger"/>
    <origin xyz="0 0.0376 0.043" rpy="0 0 0"/>
    <axis xyz="-1 0 0"/>
    <limit lower="-0.10" upper="0.95" effort="100" velocity="2.0"/>
  </joint>
  <link name="{side}_inner_finger">
    <inertial>
      <origin xyz="0 -0.010 0.020" rpy="0 0 0"/>
      <mass value="0.015639"/>
      <inertia ixx="1.6e-5" ixy="0" ixz="0" iyy="1.5e-5" iyz="0" izz="1.5e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_inner_finger_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_grey"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_inner_finger.stl" scale="0.001 0.001 0.001"/></geometry>
    </collision>
  </link>
  <joint name="{side}_inner_finger_pad_joint" type="fixed">
    <parent link="{side}_inner_finger"/>
    <child link="{side}_inner_finger_pad"/>
    <origin xyz="0 {_PAD_INNER_FACE_Y:.7f} {_PAD_CENTER_Z:.5f}" rpy="0 0 0"/>
  </joint>
  <link name="{side}_inner_finger_pad">
    <inertial>
      <origin xyz="0 {_PAD_HALF_THICKNESS_Y:.6f} 0" rpy="0 0 0"/>
      <mass value="0.005"/>
      <inertia ixx="1.0e-6" ixy="0" ixz="0" iyy="1.0e-6" iyz="0" izz="1.0e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 {-_PAD_INNER_FACE_Y:.7f} {-_PAD_CENTER_Z:.5f}" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_pad_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_pad"/>
    </visual>
    <collision>
      <origin xyz="0 {_PAD_HALF_THICKNESS_Y:.6f} 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.00635 0.0375"/></geometry>
    </collision>
  </link>
  <joint name="{side}_inner_knuckle_joint" type="revolute">
    <parent link="robotiq_arg2f_base_link"/>
    <child link="{side}_inner_knuckle"/>
    <origin xyz="0 {sign * 0.0127:.7f} 0.06142" rpy="0 0 {yaw}"/>
    <axis xyz="-1 0 0"/>
    <limit lower="-0.95" upper="0.10" effort="100" velocity="2.0"/>
  </joint>
  <link name="{side}_inner_knuckle">
    <inertial>
      <origin xyz="0 0.025 0.025" rpy="0 0 0"/>
      <mass value="0.027118"/>
      <inertia ixx="2.8e-5" ixy="0" ixz="0" iyy="2.6e-5" iyz="0" izz="2.8e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_inner_knuckle_vis.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="robotiq_black"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{m}/robotiq_arg2f_85_inner_knuckle.stl" scale="0.001 0.001 0.001"/></geometry>
    </collision>
  </link>
"""
        )
    return "\n".join(parts)


def build_fr3_robotiq_urdf() -> Path:
    """Deterministically build and atomically cache the FR3 + Robotiq 2F-85 URDF."""
    panda_dir = Path(PACKAGE_ASSET_DIR) / "robots" / "panda"
    src_urdf = panda_dir / "panda_v3.urdf"
    if not src_urdf.is_file():
        raise FileNotFoundError(f"ManiSkill Panda URDF not found: {src_urdf}")
    mesh_dir = _resolve_robotiq_mesh_dir()

    tree = ET.parse(src_urdf)
    root = tree.getroot()
    root.attrib["name"] = FR3_ROBOTIQ_UID

    for elem in list(root):
        if elem.tag == "link" and elem.attrib.get("name") in _STRIP_PANDA_LINKS:
            root.remove(elem)
        elif elem.tag == "joint" and elem.attrib.get("name") in _STRIP_PANDA_JOINTS:
            root.remove(elem)

    # Resolve Panda arm relative mesh paths to absolute paths inside PACKAGE_ASSET_DIR.
    for mesh_elem in root.iter("mesh"):
        fname = mesh_elem.attrib.get("filename", "")
        if fname and not os.path.isabs(fname):
            abs_mesh = (panda_dir / fname).resolve()
            if not abs_mesh.is_file():
                raise FileNotFoundError(f"Missing Franka mesh: {abs_mesh}")
            mesh_elem.attrib["filename"] = str(abs_mesh)

    frag = ET.fromstring(f"<wrapper>{_build_robotiq_xml_fragment(mesh_dir)}</wrapper>")
    for child in list(frag):
        root.append(child)

    urdf_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    digest = hashlib.sha256(urdf_bytes).hexdigest()[:12]
    out_path = (
        Path(tempfile.gettempdir()) / f"rlinf_ms3_{FR3_ROBOTIQ_UID}_{digest}.urdf"
    )
    if not out_path.is_file():
        tmp_path = out_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_path.write_bytes(urdf_bytes)
        os.replace(tmp_path, out_path)
    return out_path


@register_agent()
class FR3Robotiq2F85WristCam(BaseAgent):
    """Franka 7-DoF arm + Robotiq 2F-85 4-bar gripper + D18-aligned wrist camera."""

    uid = FR3_ROBOTIQ_UID
    _cached_urdf_path: str | None = None
    wrist_camera_rotate_180 = False

    @property
    def urdf_path(self) -> str:
        """Lazily build/cache URDF on first agent instantiation (no import-time I/O)."""
        if self._cached_urdf_path is None:
            type(self)._cached_urdf_path = str(build_fr3_robotiq_urdf())
        return self._cached_urdf_path

    urdf_config = {
        "_materials": {
            "gripper": {
                "static_friction": 2.0,
                "dynamic_friction": 2.0,
                "restitution": 0.0,
            }
        },
        "link": {
            "left_inner_finger_pad": {
                "material": "gripper",
                "patch_radius": 0.1,
                "min_patch_radius": 0.1,
            },
            "right_inner_finger_pad": {
                "material": "gripper",
                "patch_radius": 0.1,
                "min_patch_radius": 0.1,
            },
        },
    }

    keyframes = {
        "rest": Keyframe(
            qpos=ALIGNED_FR3_ROBOTIQ_RESET_QPOS.copy(),
            pose=sapien.Pose(),
        )
    }

    arm_joint_names = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ]
    gripper_joint_names = [
        "left_outer_knuckle_joint",
        "right_outer_knuckle_joint",
    ]
    gripper_passive_joint_names = [
        "left_inner_knuckle_joint",
        "right_inner_knuckle_joint",
        "left_inner_finger_joint",
        "right_inner_finger_joint",
    ]
    ee_link_name = "panda_hand_tcp"

    arm_stiffness = 1e3
    arm_damping = 1e2
    arm_force_limit = 100.0

    gripper_stiffness = 2e3
    gripper_damping = 1e2
    gripper_force_limit = 3.0
    gripper_friction = 0.05

    @property
    def _sensor_configs(self):
        return [
            CameraConfig(
                uid="hand_camera",
                pose=sapien.Pose(
                    p=list(D18_WRIST_CAM_POS),
                    q=list(D18_WRIST_CAM_QUAT_SAPIEN_WXYZ),
                ),
                width=640,
                height=360,
                fov=D18_WRIST_CAM_FOVY_RAD,
                near=0.01,
                far=100.0,
                mount=self.robot.links_map["panda_link7"],
            )
        ]

    @property
    def _controller_configs(self):
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1,
            pos_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1,
            pos_upper=0.1,
            rot_lower=-0.1,
            rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=None,
            pos_upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
            use_delta=False,
            normalize_action=False,
        )
        # Normalized [-1, 1] gripper action matches Panda: +1 -> 0.0 (open), -1 -> -0.85 (closed).
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=-0.85,
            upper=0.0,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            friction=self.gripper_friction,
            normalize_action=True,
            mimic={
                "right_outer_knuckle_joint": {
                    "joint": "left_outer_knuckle_joint",
                    "multiplier": 1.0,
                    "offset": 0.0,
                }
            },
        )
        gripper_passive = PassiveControllerConfig(
            joint_names=self.gripper_passive_joint_names,
            damping=0.0,
            friction=0.0,
        )
        controller_configs = {
            "pd_joint_pos": {
                "arm": arm_pd_joint_pos,
                "gripper": gripper_pd_joint_pos,
                "gripper_passive": gripper_passive,
            },
            "pd_ee_delta_pos": {
                "arm": arm_pd_ee_delta_pos,
                "gripper": gripper_pd_joint_pos,
                "gripper_passive": gripper_passive,
            },
            "pd_ee_delta_pose": {
                "arm": arm_pd_ee_delta_pose,
                "gripper": gripper_pd_joint_pos,
                "gripper_passive": gripper_passive,
            },
            "pd_ee_pose": {
                "arm": arm_pd_ee_pose,
                "gripper": gripper_pd_joint_pos,
                "gripper_passive": gripper_passive,
            },
        }
        return deepcopy_dict(controller_configs)

    def _after_loading_articulation(self):
        for side in ("left", "right"):
            inner_knuckle = self.robot.active_joints_map[
                f"{side}_inner_knuckle_joint"
            ].get_child_link()
            inner_finger = self.robot.active_joints_map[
                f"{side}_inner_finger_joint"
            ].get_child_link()
            drive = self.scene.create_drive(
                inner_knuckle,
                sapien.Pose(list(_LOOP_ANCHOR_INNER_KNUCKLE)),
                inner_finger,
                sapien.Pose(list(_LOOP_ANCHOR_INNER_FINGER)),
            )
            drive.set_limit_x(0.0, 0.0)
            drive.set_limit_y(0.0, 0.0)
            drive.set_limit_z(0.0, 0.0)

        # Disable intra-gripper & wrist-flange self-collisions (standard ManiSkill pattern).
        gripper_links = (
            "panda_link7",
            "robotiq_arg2f_base_link",
            "left_outer_knuckle",
            "right_outer_knuckle",
            "left_outer_finger",
            "right_outer_finger",
            "left_inner_knuckle",
            "right_inner_knuckle",
            "left_inner_finger",
            "right_inner_finger",
            "left_inner_finger_pad",
            "right_inner_finger_pad",
        )
        for name in gripper_links:
            self.robot.links_map[name].set_collision_group_bit(
                group=2, bit_idx=31, bit=1
            )

    def _after_init(self):
        self.finger1_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "left_inner_finger_pad"
        )
        self.finger2_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "right_inner_finger_pad"
        )
        self.tcp = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name
        )

    def get_gripper_width_m(self) -> float:
        """Return physical pad-to-pad aperture in meters along the closing axis."""
        p_left = self.finger1_link.pose.p[0].detach().cpu().numpy().astype(np.float64)
        p_right = self.finger2_link.pose.p[0].detach().cpu().numpy().astype(np.float64)
        # TCP local +Y points from left pad toward right pad.
        r_tcp = (
            self.tcp.pose.to_transformation_matrix()[0, :3, :3].detach().cpu().numpy()
        )
        closing_axis = r_tcp[:, 1]
        return float(max(0.0, np.dot(p_right - p_left, closing_axis)))

    def is_grasping(self, object: Actor, min_force: float = 0.5, max_angle: float = 85):
        """Return per-env bool tensor indicating bilateral pad grasp contact."""
        l_forces = self.scene.get_pairwise_contact_forces(self.finger1_link, object)
        r_forces = self.scene.get_pairwise_contact_forces(self.finger2_link, object)
        l_mag = torch.linalg.norm(l_forces, axis=1)
        r_mag = torch.linalg.norm(r_forces, axis=1)
        l_dir = self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        r_dir = self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        l_ang = common.compute_angle_between(l_dir, l_forces)
        r_ang = common.compute_angle_between(r_dir, r_forces)
        l_ok = torch.logical_and(l_mag >= min_force, torch.rad2deg(l_ang) <= max_angle)
        r_ok = torch.logical_and(r_mag >= min_force, torch.rad2deg(r_ang) <= max_angle)
        return torch.logical_and(l_ok, r_ok)

    def is_static(self, threshold: float = 0.2):
        qvel = self.robot.get_qvel()[..., :7]
        return torch.max(torch.abs(qvel), 1)[0] <= threshold

    @property
    def tcp_pos(self):
        return self.tcp.pose.p

    @property
    def tcp_pose(self):
        return self.tcp.pose
