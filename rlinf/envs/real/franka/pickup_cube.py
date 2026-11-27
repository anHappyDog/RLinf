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

import json
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from rlinf.data.datasets.openpi_official.action_space import decode_ee_pose, fr3_fk
from rlinf.envs.real.franka.base import FrankaEnv, FrankaEnvConfig
from rlinf.robotics.parts.cameras import CameraInfo
from rlinf.robotics.parts.end_effectors.grippers.base import BaseGripper


@dataclass
class FrankaPickupCubeConfig(FrankaEnvConfig):
    """Calibration and motion limits for native H8 EE pickup."""

    grasp_site_to_control: list[float] | None = None
    auto_home_on_reset: bool = False
    recorded_observation: str | None = None
    camera_resolution: tuple[int, int] = (1280, 720)
    camera_fps: int = 30
    trace_first_close: bool = False
    prompt_file: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.is_dummy:
            return
        if self.recorded_observation is not None:
            raise ValueError("Recorded observations require is_dummy=true")
        transform = np.asarray(self.grasp_site_to_control, dtype=np.float64)
        if (
            transform.shape != (7,)
            or not np.isfinite(transform).all()
            or not np.isclose(np.linalg.norm(transform[3:]), 1.0, atol=1e-5)
        ):
            raise ValueError(
                "grasp_site_to_control must be a calibrated xyz + unit xyzw pose"
            )
        limits = self.ee_pose_limit_min, self.ee_pose_limit_max
        if any(x.shape != (6,) or not np.isfinite(x).all() for x in limits) or np.any(
            limits[0] >= limits[1]
        ):
            raise ValueError(
                "Pickup requires ordered finite xyz and XYZ Euler pose limits"
            )


class FrankaPickupCubeEnv(FrankaEnv):
    """Execute canonical EE deltas against a single chunk-start FR3 joint state."""

    CONFIG_CLS = FrankaPickupCubeConfig
    ACTION_WRAPPERS = ()
    TRANSFORMS = ()
    TELEOP = ()
    TELEOP_DEFAULT = "none"

    def _validate_end_effector(self) -> None:
        super()._validate_end_effector()
        if not issubclass(self._ee_interface, BaseGripper):
            raise ValueError("Franka pickup requires a parallel-jaw gripper")

    def _build_camera_infos(self) -> list[CameraInfo]:
        return [
            replace(
                camera,
                resolution=tuple(self.config.camera_resolution),
                fps=self.config.camera_fps,
            )
            for camera in super()._build_camera_infos()
        ]

    def _initialize_pose(self) -> None:
        # Cube placement and the initial robot pose are set by the operator.
        self._franka_state = self._read_robot()
        self._verify_control_frame()

    def _init_action_obs_spaces(self) -> None:
        self._first_close_trace: deque | None = None
        self._trace_episode = 0
        self._eval_episode = 0
        camera_names = {camera.name for camera in self._camera_infos}
        if camera_names not in (
            {"external", "wrist"},
            {"external", "auxiliary", "wrist"},
        ):
            raise ValueError(
                "Franka pickup requires external and wrist cameras, with an optional auxiliary camera"
            )
        if self.config.recorded_observation is not None:
            with np.load(
                self.config.recorded_observation, allow_pickle=False
            ) as record:
                self._recorded = {
                    "state": {"qpos_width": record["state"].astype(np.float32)},
                    "frames": {name: record[name] for name in sorted(camera_names)},
                }
        else:
            self._recorded = None
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (10,), dtype=np.float32)
        frame_shapes = {
            camera.name: (
                (*camera.resolution[::-1], 3)
                if self._recorded is None
                else self._recorded["frames"][camera.name].shape
            )
            for camera in self._camera_infos
        }
        space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "qpos_width": gym.spaces.Box(
                            -np.inf, np.inf, (8,), dtype=np.float32
                        )
                    }
                ),
                "frames": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(0, 255, shape, dtype=np.uint8)
                        for name, shape in frame_shapes.items()
                    }
                ),
            }
        )
        self.observation_space = self._base_observation_space = space
        if self._recorded is not None and (
            not space.contains(self._recorded)
            or not np.isfinite(self._recorded["state"]["qpos_width"]).all()
            or any(
                frame.ndim != 3 or frame.shape[-1] != 3
                for frame in self._recorded["frames"].values()
            )
        ):
            raise ValueError(
                "Recorded pickup observation must contain finite state8 and RGB uint8 frames"
            )
        if not self.config.is_dummy:
            self._control_offset = np.asarray(
                self.config.grasp_site_to_control, dtype=np.float64
            )
            self._control_rotation = Rotation.from_quat(self._control_offset[3:])

    def _frames_from(self, reading: dict[str, Any]) -> tuple[dict, dict]:
        # Keep the camera field of view for the canonical MolmoBot crop.
        return {
            name: reading[name]["frame"][..., ::-1].copy() for name in self._cameras
        }, {}

    def _get_observation(self) -> dict[str, Any]:
        if self.config.is_dummy:
            return self._preview_observation
        state = self._franka_state
        return {
            "state": {
                "qpos_width": np.r_[
                    state.arm_joint_position, state.gripper_position
                ].astype(np.float32)
            },
            "frames": self._last_frames,
        }

    def _refresh_task_description(self) -> str:
        """Reload ``_task_description`` from ``prompt_file`` when configured and non-empty."""
        if not self.config.prompt_file:
            return self._task_description
        path = Path(self.config.prompt_file)
        if not path.is_file():
            return self._task_description
        text = path.read_text(encoding="utf-8").strip()
        if text:
            self._task_description = text
        return self._task_description

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the initial observation after the optional native joint reset."""
        gym.Env.reset(self, seed=seed)
        self._num_steps = 0
        self._last_closedness = None
        self._first_close_trace = None
        self._refresh_task_description()
        if self.config.is_dummy:
            self._preview_observation = self._recorded
            if self._preview_observation is None:
                self.observation_space.seed(seed)
                self._preview_observation = self.observation_space.sample()
                self._preview_observation["state"]["qpos_width"][:] = [
                    0.0,
                    -0.4,
                    0.0,
                    -2.1,
                    0.0,
                    1.7,
                    0.8,
                    0.08,
                ]
        else:
            self._end_effector.open()
            time.sleep(0.8)
            if self.config.auto_home_on_reset:
                self._arm.reset_joint(self.config.joint_reset_qpos)
            self._franka_state = self._read_robot()
        self.on_action_chunk_begin()
        return self._get_observation(), {}

    def read_eval_start_observation(self) -> dict[str, Any]:
        """Capture the pose and cameras after the operator places the cube."""
        self._franka_state = self._read_robot()
        self._verify_control_frame()
        self._eval_episode += 1
        self._refresh_task_description()
        self._logger.info(
            "FR3_EVAL_TRIAL_START %s",
            json.dumps(
                {"episode": self._eval_episode, "prompt": self._task_description},
                ensure_ascii=False,
            ),
        )
        if self.config.trace_first_close:
            self._trace_episode = self._eval_episode
            self._first_close_trace = deque(maxlen=5)
        return self._get_observation()

    def on_action_chunk_begin(self) -> None:
        """Anchor the complete policy chunk to the joints used for its observation."""
        self._anchor = self._get_observation()["state"]["qpos_width"].copy()

    def _grasp_to_control(
        self, position: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, Rotation]:
        return (
            position + rotation @ self._control_offset[:3],
            Rotation.from_matrix(rotation) * self._control_rotation,
        )

    def _verify_control_frame(self) -> None:
        measured = self._franka_state.tcp_pose
        xyz, rotation = self._grasp_to_control(
            *fr3_fk(self._franka_state.arm_joint_position)
        )
        error_m = np.linalg.norm(xyz - measured[:3])
        error_rad = (rotation * Rotation.from_quat(measured[3:]).inv()).magnitude()
        if error_m > 0.02 or error_rad > 0.10:
            raise ValueError(
                f"Grasp-site calibration differs from measured control pose by "
                f"{error_m:.3f} m and {error_rad:.3f} rad"
            )

    def _control_target(self, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        with_offset, orientation = self._grasp_to_control(position, rotation)
        low, high = self.config.ee_pose_limit_min, self.config.ee_pose_limit_max
        xyz = np.clip(with_offset, low[:3], high[:3])
        euler = orientation.as_euler("xyz")
        if np.any(euler < low[3:]) or np.any(euler > high[3:]):
            raise ValueError(
                "Requested Franka pickup orientation is outside the configured workspace"
            )
        return np.r_[xyz, orientation.as_quat()]

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply one EE target, or decode it without hardware in preview mode."""
        if self._num_steps >= self.config.max_num_steps:
            return self._get_observation(), 0.0, False, True, {}
        started = time.monotonic()
        position, rotation, closedness = decode_ee_pose(
            self._anchor, np.asarray(action)
        )
        gripper = int(np.rint(np.clip(closedness, 0.0, 1.0) * 255))
        if not self.config.is_dummy:
            target = self._control_target(position, rotation)
            trace = self._first_close_trace
            first_close = (
                trace is not None and gripper >= 128 and self._last_closedness != gripper
            )
            if trace is not None:
                raw_xyz, _ = self._grasp_to_control(position, rotation)
                trace.append(
                    {
                        "tick": self._num_steps,
                        "step_start_s": started,
                        "measured_tcp_before": self._franka_state.tcp_pose.tolist(),
                        "raw_target_xyz_m": raw_xyz.tolist(),
                        "command_tcp": target.tolist(),
                        "gripper_width_before_m": self._franka_state.gripper_position,
                        "gripper_command": gripper,
                    }
                )
            self.robot.send_action({"arm": {"tcp_pose": target}})
            if gripper != self._last_closedness:
                width = self._end_effector.max_width * (1.0 - gripper / 255.0)
                self._end_effector.move(width)
                self._last_closedness = gripper
            self._franka_state = self._read_robot()
            time.sleep(
                max(
                    0.0, 1.0 / self.config.step_frequency - (time.monotonic() - started)
                )
            )
            if first_close:
                self._logger.info(
                    "FR3_FIRST_CLOSE %s",
                    json.dumps(
                        {
                            "episode": self._trace_episode,
                            "steps": list(trace),
                            "measured_tcp_after": self._franka_state.tcp_pose.tolist(),
                            "gripper_width_after_m": self._franka_state.gripper_position,
                        }
                    ),
                )
                self._first_close_trace = None
        else:
            self._logger.info(
                "Pickup preview grasp_site=%s gripper_closedness=%.3f",
                position.tolist(),
                gripper / 255.0,
            )
        self._num_steps += 1
        return (
            self._get_observation(),
            0.0,
            False,
            self._num_steps >= self.config.max_num_steps,
            {},
        )
