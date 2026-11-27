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

"""A persistent native pickup simulator with chunk-boundary observations."""

import hashlib
import json
import os
import pickle
import random
import string
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from rlinf.envs.sim.molmobot.manifest import array_digest, load_manifest, resolve_path


def _make_config(case: dict[str, Any], root: Path, horizon: int) -> Any:
    from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
    from molmo_spaces.configs.camera_configs import CameraSystemConfig
    from molmo_spaces.configs.policy_configs import PickPlannerPolicyConfig
    from molmo_spaces.configs.robot_configs import FrankaRobotConfig
    from molmo_spaces.configs.task_configs import PickTaskConfig
    from molmo_spaces.configs.task_sampler_configs import BaseMujocoTaskSamplerConfig
    from molmo_spaces.tasks.pick_task import PickTask

    class EvaluationConfig(MlSpacesExpConfig):
        @property
        def tag(self) -> str:
            return "rlinf_molmobot_eval"

    robot_values = dict(case["robot"])
    robot_values["robot_dir"] = resolve_path(root, robot_values["robot_dir"])
    robot = FrankaRobotConfig(**robot_values)
    task = PickTaskConfig(task_cls=PickTask, **case["task"])
    camera = case["camera"]
    return EvaluationConfig(
        robot_config=robot,
        task_config=task,
        camera_config=CameraSystemConfig(
            img_resolution=(camera["width"], camera["height"]), cameras=[]
        ),
        policy_config=PickPlannerPolicyConfig(),
        task_sampler_config=BaseMujocoTaskSamplerConfig(
            house_inds=[case.get("house_id", 0)],
            samples_per_house=1,
            max_tasks=1,
            task_batch_size=1,
            sim_settle_timesteps=0,
        ),
        num_envs=1,
        use_passive_viewer=False,
        viewer_cam_dict={},
        **case["simulation"],
        task_type="pick",
        output_dir=root,
        profile=False,
        seed=0,
        task_horizon=horizon,
        end_on_success=False,
        scene_dataset=case.get("scene_dataset", "procthor-objaverse"),
        data_split=case.get("split", "val"),
        filter_for_successful_trajectories=False,
    )


class _SimulationInstability(RuntimeError):
    """MuJoCo reset the state after reporting a numerical instability."""


class MolmoBotEpisode(gym.Env):
    """Execute a frozen native pickup case in one EGL-bound subprocess.

    Actions contain absolute arm targets in radians and gripper closedness in
    [0, 1]. Physics and success metrics advance at every native tick; RGB is
    rendered only at reset and nonterminal chunk boundaries.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        case_manifest_path: str,
        egl_device_id: int,
        max_native_steps: int = 500,
        strict_lift_m: float = 0.05,
        strict_hold_s: float = 0.5,
        arm_delta_limit: float | None = None,
        ee_controller: Literal["chunk_ik", "cartesian"] = "chunk_ik",
        wrist_view: dict[str, Any] | None = None,
    ) -> None:
        """Load one compiled scene and retain its renderer across resets."""
        super().__init__()
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id)
        import mujoco
        from molmo_spaces.env.env import CPUMujocoEnv
        from molmo_spaces.tasks.pick_task import PickTask

        self._mujoco = mujoco
        self.egl_device_id = egl_device_id
        self.manifest_path = Path(case_manifest_path).resolve()
        self.case = load_manifest(self.manifest_path)
        self.root = self.manifest_path.parent
        self.max_native_steps = max_native_steps
        self.strict_lift_m = strict_lift_m
        self.strict_hold_s = strict_hold_s
        self.arm_delta_limit = arm_delta_limit
        self.ee_controller = ee_controller
        self._wrist_view = wrist_view
        if ee_controller not in ("chunk_ik", "cartesian"):
            raise ValueError(f"Unknown MolmoBot EE controller: {ee_controller}")
        if max_native_steps <= 0 or strict_lift_m < 0 or strict_hold_s < 0:
            raise ValueError(
                "Expected positive horizon and nonnegative strict thresholds"
            )
        self.config = _make_config(self.case, self.root, max_native_steps)
        self._model = mujoco.MjModel.from_binary_path(
            str(resolve_path(self.root, self.case["model_path"]))
        )
        self._env = None
        self._trace = None
        try:
            self._env = CPUMujocoEnv(
                self.config,
                lambda data: self.config.robot_config.robot_factory(data, self.config),
                self._model,
                str(resolve_path(self.root, self.case["scene_path"])),
                parallelize=False,
            )
            self._task = PickTask(self._env, self.config)
            self._robot = self._env.current_robot
            self._data = self._env.current_data
            self._view = self._robot.robot_view
            if wrist_view is not None:
                self._configure_wrist_view(wrist_view)
            self._target = self._env.object_managers[0].get_object_by_name(
                self.config.task_config.pickup_obj_name
            )
            self._bounds = np.concatenate(
                [
                    self._view.get_move_group(name).ctrl_limits
                    for name in ("arm", "gripper")
                ]
            )
            reset = self.case["reset"]
            with np.load(resolve_path(self.root, reset["state_path"])) as values:
                self._integration = values["integration"].copy()
            self._controller_state = json.loads(
                resolve_path(self.root, reset["controllers_path"]).read_text()
            )
            self._last_command = json.loads(
                resolve_path(self.root, reset["last_command_path"]).read_text()
            )
            self._rng = pickle.loads(
                resolve_path(self.root, reset["rng_path"]).read_bytes()
            )
        except Exception:
            self.close()
            raise
        camera = self.case["camera"]
        image_space = gym.spaces.Box(
            0, 255, shape=(camera["height"], camera["width"], 3), dtype=np.uint8
        )
        self.observation_space = gym.spaces.Dict(
            {
                "qpos_arm7": gym.spaces.Box(-np.inf, np.inf, (7,), dtype=np.float64),
                "qpos_gripper2": gym.spaces.Box(
                    -np.inf, np.inf, (2,), dtype=np.float64
                ),
                "primary_image": image_space,
                "wrist_image": image_space,
                "task": gym.spaces.Text(max_length=4096, charset=string.printable),
            }
        )
        low, high = self._bounds[:, 0].copy(), self._bounds[:, 1].copy()
        low[7], high[7] = 0.0, 1.0
        self.action_space = gym.spaces.Sequence(
            gym.spaces.Box(low=low, high=high, dtype=np.float64), stack=True
        )
        self._ready = False
        self._images = None
        self._verified_model = False
        self._ee_kinematics = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restore the complete frozen state; the seed does not randomize physics."""
        if options is not None and "case_manifest_path" in options:
            selected = Path(options["case_manifest_path"]).resolve()
            if selected != self.manifest_path:
                self.close()
                self.__init__(
                    str(selected),
                    self.egl_device_id,
                    self.max_native_steps,
                    self.strict_lift_m,
                    self.strict_hold_s,
                    self.arm_delta_limit,
                    self.ee_controller,
                    self._wrist_view,
                )
        self._close_trace()
        super().reset(seed=seed)
        self._task.reset()
        mj = self._mujoco
        mj.mj_setState(
            self._model, self._data, self._integration, mj.mjtState.mjSTATE_INTEGRATION
        )
        mj.mj_forward(self._model, self._data)
        if set(self._controller_state) != set(self._robot.controllers):
            raise ValueError(
                "Frozen controller names differ from native robot controllers"
            )
        for name, controller in self._robot.controllers.items():
            saved = self._controller_state[name]
            if controller.__class__.__name__ != saved["class"]:
                raise ValueError(f"Controller class differs for {name}")
            controller.target = np.asarray(saved["target"]).copy()
            controller._stationary = saved["stationary"]
        self._robot._last_unnoised_cmd_joint_pos = (
            None
            if self._last_command is None
            else {
                name: np.asarray(value).copy()
                for name, value in self._last_command.items()
            }
        )
        random.setstate(self._rng["python"])
        np.random.set_state(self._rng["numpy"])
        restored = np.empty(
            mj.mj_stateSize(self._model, mj.mjtState.mjSTATE_INTEGRATION)
        )
        mj.mj_getState(
            self._model, self._data, restored, mj.mjtState.mjSTATE_INTEGRATION
        )
        if not np.array_equal(restored, self._integration):
            raise ValueError("Frozen MuJoCo integration state was not restored exactly")
        if not self._verified_model:
            arrays = {
                name: getattr(self._model, name)
                for name in dir(self._model)
                if isinstance(getattr(self._model, name), np.ndarray)
            }
            if array_digest(arrays) != self.case["reset"]["model_numeric_sha256"]:
                raise ValueError("Native environment changed the frozen numeric model")
            self._verified_model = True
        self._step = 0
        self._clipped_elements = 0
        self._hold_start = None
        self._strict_success = False
        self._ever_official = False
        self._terminal_official = False
        self._max_lift = -np.inf
        self._max_hold = 0.0
        self._ready = True
        self._semantic_metrics = None
        if "semantic_intent" in self.case:
            from rlinf.envs.sim.molmobot.semantic_metrics import SemanticMetrics

            self._semantic_metrics = SemanticMetrics(
                self._model,
                self._mujoco,
                self.case["semantic_intent"]["evaluation_only_targets"],
                self._view.base.root_body_id,
                self.strict_lift_m,
                self.strict_hold_s,
            )
        self._record_metrics(self._task.get_info()[0])
        trace_path = (options or {}).get("trace_path")
        if trace_path is not None:
            trace_path = Path(trace_path)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._trace = trace_path.open("w")
            self._record_trace()
        self._handoff = None
        self._reopen_ticks = (options or {}).get("reopen_empty_ticks", 0)
        if self._reopen_ticks:
            with np.load(options["gripper_geometry_path"], allow_pickle=False) as table:
                self._reopen_geometry = tuple(
                    table[name] for name in ("angle", "left_inner_x", "right_inner_x")
                )
            self._empty_ticks = self._reopen_remaining = self._reopen_triggers = (
                self._forced_open_ticks
            ) = 0
        if "handoff" in self.case:
            self._replay_prefix(self.case["handoff"])
        self._target_cue = (options or {}).get("target_cue", False)
        self._policy_task = self.case["task_description"]
        if self._target_cue:
            from rlinf.data.datasets.openpi_official.target_cue import TARGET_PROMPT

            self._policy_task = TARGET_PROMPT
            self._target_visible = self._target_observations = 0
        self._images = self._render_images()
        return self._observation(), self._info(executed_steps=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute one native action chunk, truncating the final chunk at the horizon."""
        if not self._ready or self._step >= self.max_native_steps:
            raise RuntimeError("Reset the episode before stepping a new trial")
        values = np.asarray(actions)
        cartesian = False
        if values.shape in ((8, 10), (16, 10)):
            if self.ee_controller == "cartesian" and len(values) != 8:
                raise ValueError(
                    "Cartesian MolmoBot execution requires native H8 EE actions"
                )
            initial = self._view.get_qpos_dict()
            targets, failure = self._decode_ee_targets(values, initial["arm"])
            cartesian = self.ee_controller == "cartesian"
            if failure is None and not cartesian:
                values, failure = self._ee_joint_commands(*targets, initial)
            if failure is not None:
                self._strict_success = False
                self._ready = False
                self._close_trace()
                return (
                    self._observation(),
                    0.0,
                    True,
                    False,
                    {
                        **self._info(executed_steps=0),
                        "policy_action_failure": failure,
                    },
                )
        elif values.ndim != 2 or values.shape[1] != 8 or len(values) == 0:
            raise ValueError(
                f"Expected [chunk,8] joint or H8/H16 D10 EE actions, found {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError("Native action chunk contains nonfinite values")
        count = min(len(values), self.max_native_steps - self._step)
        start_step = self._step
        try:
            if cartesian:
                positions, rotations, closedness = targets
                for index in range(count):
                    self._advance_cartesian(
                        positions[index], rotations[index], closedness[index]
                    )
            else:
                for value in values[:count]:
                    self._advance(value, self.arm_delta_limit)
        except _SimulationInstability as error:
            self._strict_success = False
            self._terminal_official = False
            self._ready = False
            self._close_trace()
            return (
                self._observation(),
                0.0,
                True,
                False,
                {
                    **self._info(executed_steps=self._step - start_step),
                    "simulation_failure": {
                        "kind": "mujoco_badqacc",
                        "detail": str(error),
                    },
                },
            )
        truncated = self._step == self.max_native_steps
        if truncated:
            self._close_trace()
        else:
            self._images = self._render_images()
        return (
            self._observation(),
            float(self._terminal_official),
            False,
            truncated,
            self._info(executed_steps=count),
        )

    def _decode_ee_targets(
        self, actions: np.ndarray, joints: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict[str, Any] | None]:
        from rlinf.data.datasets.openpi_official.action_space import decode_ee_pose

        anchor = np.r_[np.asarray(joints, dtype=np.float32), np.float32(0)]
        try:
            positions, rotations, closedness = decode_ee_pose(anchor, actions)
        except ValueError as error:
            return None, {"kind": "invalid_ee_pose", "detail": str(error)}

        control_site = self.case.get("robot_control_site")
        if control_site is not None:
            # Convert policy-frame targets to the physical grasp site tracked by IK.
            control = self._data.site(control_site)
            grasp = self._view.get_move_group("arm").leaf_frame_to_world
            reference = control.xmat.reshape(3, 3).T
            positions += rotations @ (reference @ (grasp[:3, 3] - control.xpos))
            rotations = rotations @ (reference @ grasp[:3, :3])

        namespace = self.config.robot_config.robot_namespace
        link0 = self._data.body(f"{namespace}fr3_link0")
        rotation = link0.xmat.reshape(3, 3)
        return (
            positions @ rotation.T + link0.xpos,
            rotation @ rotations,
            closedness,
        ), None

    def _ee_joint_commands(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        closedness: np.ndarray,
        initial: dict[str, np.ndarray],
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        from molmo_spaces.kinematics.mujoco_kinematics import MlSpacesKinematics

        if self._ee_kinematics is None:
            self._ee_kinematics = MlSpacesKinematics(self.config.robot_config)
        mount_world = self._view.base.pose.copy()
        seed = np.asarray(initial["arm"], dtype=np.float32)
        joints = np.empty((len(positions), 7), dtype=np.float64)
        for index, (position, rotation) in enumerate(
            zip(positions, rotations, strict=True)
        ):
            target = np.eye(4)
            target[:3, :3] = rotation
            target[:3, 3] = position
            initial["arm"] = seed
            result = self._ee_kinematics.ik(
                "arm",
                target,
                ["arm"],
                initial,
                mount_world,
                eps=1e-5,
                max_iter=100,
                damping=1e-6,
                dt=0.5,
            )
            if result is None:
                return None, {"kind": "ik_did_not_converge", "pose_index": index}
            seed = result["arm"].copy()
            if not np.isfinite(seed).all() or np.any(
                (seed < self._bounds[:7, 0]) | (seed > self._bounds[:7, 1])
            ):
                return None, {"kind": "ik_native_control_limits", "pose_index": index}
            joints[index] = seed

        decoded = np.column_stack((joints, closedness)).astype(np.float32)
        decoded[:, 7] = np.clip(decoded[:, 7], 0, 1)
        if len(decoded) == 8:
            return decoded, None

        positions = np.arange(15, dtype=np.float64) * 0.066 * 16
        left = np.floor(positions).astype(np.int64)
        right = np.minimum(left + 1, 15)
        fraction = (positions - left)[:, None]
        native = decoded[left] * (1 - fraction) + decoded[right] * fraction
        native[:, 7] = decoded[left, 7]
        return native.astype(np.float32), None

    def _advance_cartesian(
        self, position: np.ndarray, rotation: np.ndarray, closedness: float
    ) -> None:
        from scipy.spatial.transform import Rotation

        arm = self._view.get_move_group("arm")
        self._mujoco.mj_fwdPosition(self._model, self._data)
        measured = arm.leaf_frame_to_world
        error = np.r_[
            position - measured[:3, 3],
            Rotation.from_matrix(rotation @ measured[:3, :3].T).as_rotvec(),
        ]
        jacobian = arm.get_jacobian()[:, arm.joint_veladr]
        # One damped Jacobian update from the state measured at this native tick.
        damping = 0.03
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(6), error
        )
        max_delta = 0.10 if self.arm_delta_limit is None else self.arm_delta_limit
        self._advance(
            np.r_[arm.joint_pos + delta, np.clip(closedness, 0.0, 1.0)], max_delta
        )

    def _advance(
        self,
        action: np.ndarray,
        arm_delta_limit: float | None,
        apply_reopen: bool = True,
    ) -> None:
        native = np.asarray(action, dtype=np.float64).copy()
        reopen = apply_reopen and self._reopen_ticks
        if reopen:
            policy_gripper = float(native[7])
            reopening = self._reopen_remaining > 0
            check_empty = (
                not reopening and policy_gripper == 1.0 and self._finger_gap() == 0.0
            )
            if reopening:
                native[7] = 0.0
        if arm_delta_limit is not None:
            measured = np.asarray(self._view.get_move_group("arm").joint_pos)
            delta = native[:7] - measured
            scale = float(np.max(np.abs(delta) / arm_delta_limit))
            if scale > 1:
                native[:7] = measured + delta / scale
        command = native.copy() if self._trace is not None else None
        native[7] *= 255.0
        executed = np.clip(native, self._bounds[:, 0], self._bounds[:, 1])
        self._clipped_elements += int(np.count_nonzero(native != executed))
        before = float(self._data.time)
        qacc_warning = self._data.warning[self._mujoco.mjtWarning.mjWARN_BADQACC]
        before_badqacc = qacc_warning.number
        _, _, _, _, infos = self._task.step(
            {"arm": executed[:7].copy(), "gripper": executed[7:].copy()}
        )
        dt = self.config.policy_dt_ms / 1000.0
        after = float(self._data.time)
        if qacc_warning.number > before_badqacc or (
            after < before and qacc_warning.number
        ):
            raise _SimulationInstability(
                f"QACC warning at DOF {qacc_warning.lastinfo}, simulation time {before:.6f} s"
            )
        if abs(after - before - dt) > 1e-9:
            raise RuntimeError(
                "Native action did not advance the configured control interval"
            )
        self._step += 1
        if self._task.episode_step_count != self._step:
            raise RuntimeError("Native task counter differs from executed action count")
        self._record_metrics(infos[0])
        if reopen:
            if reopening:
                self._reopen_remaining -= 1
                self._forced_open_ticks += 1
            else:
                empty = check_empty and self._finger_gap() == 0.0
                self._empty_ticks = self._empty_ticks + 1 if empty else 0
                if self._empty_ticks == self._reopen_ticks:
                    self._reopen_remaining = self._reopen_ticks
                    self._empty_ticks = 0
                    self._reopen_triggers += 1
        if command is not None:
            self._record_trace(command)

    def _finger_gap(self) -> float:
        grid, left, right = self._reopen_geometry
        driver_left, driver_right = self._view.get_move_group("gripper").joint_pos
        return max(
            float(
                np.interp(driver_right, grid, right)
                - np.interp(driver_left, grid, left)
            ),
            0.0,
        )

    def _physical_state(self) -> dict[str, Any]:
        arm = self._view.get_move_group("arm")
        gripper = self._view.get_move_group("gripper")
        return {
            "qpos9": np.r_[arm.joint_pos, gripper.joint_pos].tolist(),
            "object_pose": self._target.pose.tolist(),
            "tcp_world": (self._view.base.pose @ gripper.leaf_frame_to_robot).tolist(),
        }

    def _record_trace(self, action: np.ndarray | None = None) -> None:
        roots = self._model.body_rootid
        bodies = self._model.geom_bodyid
        robot, target = self._view.base.root_body_id, self._target.body_id
        contacts = []
        robot_contact = False
        for contact in self._data.contact:
            roots_in_contact = {
                roots[bodies[contact.geom1]],
                roots[bodies[contact.geom2]],
            }
            if target not in roots_in_contact:
                continue
            contacts.append(
                {
                    "geom1": int(contact.geom1),
                    "geom2": int(contact.geom2),
                    "dist_m": float(contact.dist),
                }
            )
            robot_contact |= robot in roots_in_contact
        row = {
            "step": self._step,
            "sim_time": float(self._data.time),
            **self._physical_state(),
            "command8_closedness": None if action is None else action.tolist(),
            "robot_contact": robot_contact,
            "contacts": contacts,
            "official": self._terminal_official,
            "strict": self._strict_success,
            "lift_m": float(
                self._target.position[2]
                - self.config.task_config.pickup_obj_start_pose[2]
            ),
        }
        if action is not None and self._reopen_ticks:
            row["gripper_gap_m"] = self._finger_gap()
            row["forced_open_ticks"] = self._forced_open_ticks
            row["emptygrasp_triggers"] = self._reopen_triggers
        self._trace.write(json.dumps(row, allow_nan=False) + "\n")

    def _close_trace(self) -> None:
        if self._trace is not None:
            self._trace.close()
            self._trace = None

    def _replay_prefix(self, prefix: dict[str, Any]) -> None:
        path = resolve_path(self.root, prefix["path"])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != prefix["sha256"]:
            raise ValueError(f"Replay prefix changed: {path}")
        rows = [json.loads(line) for line in content.splitlines()]
        tick = prefix["tick"]
        if not 0 <= tick < self.max_native_steps or len(rows) != tick + 1:
            raise ValueError(f"Invalid replay prefix for tick {tick}: {path}")
        for expected_step, row in enumerate(rows[1:], start=1):
            action = np.asarray(row["command8_closedness"], dtype=np.float64)
            if (
                row["step"] != expected_step
                or action.shape != (8,)
                or not np.isfinite(action).all()
            ):
                raise ValueError(
                    f"Invalid replay command at tick {expected_step}: {path}"
                )
            self._advance(action, arm_delta_limit=None, apply_reopen=False)
        state = self._physical_state()
        errors = {
            key: float(np.max(np.abs(np.asarray(value) - rows[-1][key])))
            for key, value in state.items()
        }
        if max(errors.values()) > 1e-7:
            raise ValueError(f"Replay prefix state differs at tick {tick}: {errors}")
        self._handoff = {
            "tick": tick,
            "q_error": errors["qpos9"],
            "object_pose_error": errors["object_pose"],
            "tcp_error": errors["tcp_world"],
        }

    def _record_metrics(self, info: dict[str, Any]) -> None:
        if self._semantic_metrics is not None:
            self._semantic_metrics.record(self._model, self._data)
        official = bool(info["success"])
        lift = float(
            self._target.position[2] - self.config.task_config.pickup_obj_start_pose[2]
        )
        self._terminal_official = official
        self._ever_official |= official
        self._max_lift = max(self._max_lift, lift)
        if official and lift >= self.strict_lift_m:
            if self._hold_start is None:
                self._hold_start = float(self._data.time)
            self._max_hold = max(
                self._max_hold, float(self._data.time) - self._hold_start
            )
            self._strict_success |= self._max_hold >= self.strict_hold_s
        else:
            self._hold_start = None

    def _configure_wrist_view(self, view: dict[str, Any]) -> None:
        namespace = self.config.robot_config.robot_namespace
        self._wrist_grasp = self._data.site(f"{namespace}gripper/grasp_site")
        self._wrist_pose = np.asarray(view["grasp_to_camera_opencv"], dtype=float)
        angle = np.deg2rad(view["gripper_roll_deg"])
        cos, sin = np.cos(angle), np.sin(angle)
        self._wrist_gripper_roll = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        root = self._model.body(f"{namespace}gripper/base").id
        gripper_body = np.zeros(self._model.nbody, dtype=bool)
        gripper_body[root] = True
        for body_id in range(root + 1, self._model.nbody):
            gripper_body[body_id] = gripper_body[self._model.body_parentid[body_id]]
        self._wrist_gripper_geom = gripper_body[self._model.geom_bodyid]
        width, height = self.case["camera"]["width"], self.case["camera"]["height"]
        source_width, source_height = view["image_size"]
        fx, fy, cx, cy = np.asarray(view["intrinsics"], dtype=float) * [
            width / source_width,
            height / source_height,
            width / source_width,
            height / source_height,
        ]
        self._wrist_frustum_scale = height / (2 * fy)
        self._wrist_image_affine = np.array(
            [[fx / fy, 0, cx - width / 2 * fx / fy], [0, 1, cy - height / 2]]
        )

    def _render_calibrated_wrist(self, renderer: Any) -> np.ndarray:
        import cv2

        grasp_rotation = self._wrist_grasp.xmat.reshape(3, 3)
        grasp_origin = self._wrist_grasp.xpos
        rotation = grasp_rotation @ self._wrist_pose[:3, :3]
        position = grasp_origin + grasp_rotation @ self._wrist_pose[:3, 3]
        scene = renderer.scene
        for eye in scene.camera:
            half = eye.frustum_near * self._wrist_frustum_scale
            eye.frustum_top, eye.frustum_bottom = half, -half
            eye.frustum_width = eye.frustum_center = 0.0
            eye.pos = position
            eye.forward = rotation[:, 2]
            eye.up = -rotation[:, 1]
        # Reorient only the wrist render meshes, leaving MuJoCo physics untouched.
        roll = grasp_rotation @ self._wrist_gripper_roll @ grasp_rotation.T
        geom_type = self._mujoco.mjtObj.mjOBJ_GEOM
        for geom_id in range(scene.ngeom):
            geom = scene.geoms[geom_id]
            if geom.objtype == geom_type and self._wrist_gripper_geom[geom.objid]:
                geom.pos = grasp_origin + roll @ (geom.pos - grasp_origin)
                geom.mat[:] = roll @ geom.mat
        image = renderer.render()
        return cv2.warpAffine(
            image,
            self._wrist_image_affine,
            (image.shape[1], image.shape[0]),
        )

    def _render_images(self) -> tuple[np.ndarray, np.ndarray]:
        camera = self.case["camera"]
        renderer = self._env._renderer
        images = []
        use_compiled_intrinsics = camera.get("use_compiled_intrinsics", False)
        if not use_compiled_intrinsics:
            pose = np.asarray(camera["primary_cam2world_gl"])
        for tag in ("primary", "wrist"):
            renderer.update(self._data, camera[f"{tag}_name"])
            if tag == "wrist" and self._wrist_view is not None:
                images.append(self._render_calibrated_wrist(renderer))
                continue
            if not use_compiled_intrinsics:
                fovy = float(camera[f"{tag}_fovy"])
                for eye in renderer.scene.camera:
                    half = float(eye.frustum_near) * np.tan(np.deg2rad(fovy) / 2.0)
                    eye.frustum_top, eye.frustum_bottom = half, -half
                    # Zero derives the horizontal half-width from the viewport.
                    eye.frustum_width = 0.0
                    eye.frustum_center = 0.0
                    if tag == "primary":
                        eye.pos = pose[:3, 3]
                        eye.forward = -pose[:3, 2]
                        eye.up = pose[:3, 1]
            image = renderer.render().copy()
            if tag == "primary" and self._target_cue:
                from molmo_spaces.utils.rendering_utils import get_geom_seg_mask

                from rlinf.data.datasets.openpi_official.target_cue import (
                    points_from_mask,
                    target_heatmap,
                    target_region,
                )

                renderer.enable_segmentation_rendering()
                try:
                    segmentation = renderer.render()
                finally:
                    renderer.disable_segmentation_rendering()
                points = points_from_mask(
                    get_geom_seg_mask(
                        self._model, segmentation[..., :2], self._target.body_id
                    )
                )
                self._target_observations += 1
                self._target_visible += bool(len(points))
                if self._target_cue == "heatmap":
                    self._target_heatmap = target_heatmap(image.shape, points)
                else:
                    image = target_region(image, points)
            images.append(image)
        return images[0], images[1]

    def _observation(self) -> dict[str, Any]:
        arm = np.asarray(self._view.get_move_group("arm").joint_pos).copy()
        gripper = np.asarray(self._view.get_move_group("gripper").joint_pos).copy()
        if (
            arm.shape != (7,)
            or gripper.shape != (2,)
            or not np.isfinite(np.r_[arm, gripper]).all()
        ):
            raise ValueError("Expected finite native arm7 and gripper2 observations")
        observation = {
            "qpos_arm7": arm,
            "qpos_gripper2": gripper,
            "primary_image": self._images[0],
            "wrist_image": self._images[1],
            "task": self._policy_task,
        }
        if self._target_cue == "heatmap":
            observation["target_heatmap"] = self._target_heatmap
        return observation

    def _info(self, executed_steps: int) -> dict[str, Any]:
        result = {
            "case_id": self.case["case_id"],
            "step": self._step,
            "sim_time": float(self._data.time),
            "strict_success": bool(self._strict_success),
            "ever_official": bool(self._ever_official),
            "terminal_official": bool(self._terminal_official),
            "max_lift_m": float(self._max_lift),
            "max_contact_hold_s": float(self._max_hold),
            "executed_steps": executed_steps,
            "clipped_elements": self._clipped_elements,
            "initial_state_sha256": self.case["reset"]["initial_state_sha256"],
        }
        if self._semantic_metrics is not None:
            result.update(self._semantic_metrics.report())
        if self._target_cue:
            result["target_cue"] = {
                "visible": self._target_visible,
                "observations": self._target_observations,
            }
        if self._handoff is not None:
            result["handoff"] = self._handoff
        if self._reopen_ticks:
            result["emptygrasp_triggers"] = self._reopen_triggers
            result["forced_open_ticks"] = self._forced_open_ticks
            result["completed_reopen_windows"] = (
                self._forced_open_ticks // self._reopen_ticks
            )
        return result

    def close(self) -> None:
        """Release this episode's native environment and EGL renderer."""
        self._close_trace()
        if self._env is not None:
            self._env.close()
            self._env = None
        self._ready = False
