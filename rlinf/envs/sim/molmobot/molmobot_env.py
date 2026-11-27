# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Expose frozen MolmoBot trials through the standard embodied EnvWorker."""

import json
import multiprocessing as mp
import re
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.envs.sim.molmobot.episode import MolmoBotEpisode
from rlinf.envs.sim.molmobot.manifest import verify_camera_calibration
from rlinf.envs.venv import SubprocVectorEnv
from rlinf.scheduler import WorkerInfo


class MolmoBotEnv:
    """Assign each frozen case and policy seed to exactly one evaluation slot."""

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: WorkerInfo,
    ) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.egl_device_id = worker_info.accelerator_rank
        self.max_episode_steps = int(cfg.max_episode_steps)
        self.is_start = True
        self._output_dir = (
            Path(cfg.trial_output_dir) if cfg.get("trial_output_dir") else None
        )
        self._pool = None
        self._epoch = 0

        if cfg.auto_reset or num_envs < 1 or self.max_episode_steps < 1:
            raise ValueError(
                "MolmoBot requires positive slots and horizon with auto_reset=false"
            )
        trials = self._build_trials(cfg)
        parallel_slots = num_envs * total_num_processes
        epochs = int(cfg.rollout_epoch)
        if len(trials) != parallel_slots * epochs:
            raise ValueError(
                f"Expected {parallel_slots * epochs} MolmoBot trials for "
                f"{parallel_slots} simultaneous slots and {epochs} epochs, found {len(trials)}"
            )
        start = seed_offset * num_envs
        self._batches = [
            trials[index : index + num_envs]
            for index in range(start, len(trials), parallel_slots)
        ]
        for path in {trial[0] for batch in self._batches for trial in batch}:
            case = json.loads(path.read_text())
            if "camera_calibration" in case:
                verify_camera_calibration(path, case)

    @staticmethod
    def _build_trials(cfg: DictConfig) -> list[tuple[Path, str, int]]:
        overrides = dict(cfg.get("case_seeds") or {})
        trials, case_ids = [], set()
        for name in cfg.case_manifests:
            path = Path(name).expanduser().resolve()
            case_id = json.loads(path.read_text())["case_id"]
            if case_id in case_ids or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]*", case_id
            ):
                raise ValueError(
                    f"Expected a unique safe MolmoBot case ID, found {case_id}"
                )
            case_ids.add(case_id)
            seeds = list(overrides.pop(case_id, cfg.seeds))
            if (
                not seeds
                or len(set(seeds)) != len(seeds)
                or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)
            ):
                raise ValueError(
                    f"Expected unique nonnegative policy seeds for {case_id}, found {seeds}"
                )
            trials.extend((path, case_id, seed) for seed in seeds)
        if overrides:
            raise ValueError(
                f"Policy seeds reference unknown cases: {sorted(overrides)}"
            )
        return trials

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restore the next epoch's frozen trial block and reset policy noise."""
        self._trials = self._batches[self._epoch]
        self._epoch = (self._epoch + 1) % len(self._batches)
        if self._pool is None:
            # EGL and native simulator state must be initialized inside each child.
            mp.set_start_method("spawn", force=True)
            wrist_view = self.cfg.get("wrist_view")
            if wrist_view is not None:
                wrist_view = OmegaConf.to_container(wrist_view, resolve=True)
            self._pool = SubprocVectorEnv(
                [
                    partial(
                        MolmoBotEpisode,
                        str(path),
                        self.egl_device_id,
                        max_native_steps=self.max_episode_steps,
                        strict_lift_m=self.cfg.strict_lift_m,
                        strict_hold_s=self.cfg.strict_hold_s,
                        arm_delta_limit=self.cfg.get("arm_delta_limit_rad"),
                        ee_controller=self.cfg.get("ee_controller", "chunk_ik"),
                        wrist_view=wrist_view,
                    )
                    for path, _, _ in self._trials
                ]
            )
        for worker, (path, case_id, seed) in zip(
            self._pool.workers, self._trials, strict=True
        ):
            options = {"case_manifest_path": str(path)}
            if self.cfg.get("trace", False) and self._output_dir is not None:
                options["trace_path"] = str(
                    self._output_dir.parent
                    / "traces"
                    / case_id
                    / f"seed_{seed:010d}.jsonl"
                )
            worker.send(None, seed=seed, options=options)
        results = [worker.recv() for worker in self._pool.workers]
        self._observations, self._infos = map(list, zip(*results, strict=True))
        self._generations = torch.zeros(self.num_envs, dtype=torch.int64)
        self._done = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._observations_for_policy(), {}

    def _observations_for_policy(self) -> dict[str, Any]:
        return {
            "main_images": torch.from_numpy(
                np.stack([obs["primary_image"] for obs in self._observations])
            ),
            "wrist_images": torch.from_numpy(
                np.stack([obs["wrist_image"] for obs in self._observations])
            ).unsqueeze(1),
            "states": torch.from_numpy(
                np.stack(
                    [
                        np.concatenate((obs["qpos_arm7"], obs["qpos_gripper2"]))
                        for obs in self._observations
                    ]
                )
            ),
            "task_descriptions": [obs["task"] for obs in self._observations],
            "policy_seed": torch.tensor(
                [seed for _, _, seed in self._trials], dtype=torch.int64
            ),
            "policy_generation": self._generations.clone(),
        }

    def chunk_step(
        self, actions: np.ndarray
    ) -> tuple[
        list[dict[str, Any]],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[dict[str, Any]],
    ]:
        """Execute D8 joint commands or decode a canonical EE action chunk."""
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or (actions.shape[2] != 8 and actions.shape[1:] not in ((8, 10), (16, 10)))
        ):
            raise ValueError(
                f"Expected [env,chunk,8] joint or H8/H16 D10 EE actions, got {actions.shape}"
            )
        native_steps = 15 if actions.shape[1:] == (16, 10) else actions.shape[1]
        rewards = torch.zeros((self.num_envs, native_steps), dtype=torch.float32)
        terminations = torch.zeros_like(rewards, dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        active = torch.where(~self._done)[0].tolist()
        if active:
            observations, values, terminated, truncated, infos = self._pool.step(
                actions[active], id=active
            )
            for index, slot in enumerate(active):
                self._observations[slot] = observations[index]
                info = infos[index]
                self._infos[slot] = info
                self._generations[slot] += 1
                end = max(0, info["executed_steps"] - 1)
                rewards[slot, end] = float(values[index])
                terminations[slot, end] = bool(terminated[index])
                truncations[slot, end] = bool(truncated[index])
                if terminated[index] or truncated[index]:
                    self._done[slot] = True
                    self._save_trial(slot)
        return (
            [self._observations_for_policy()],
            rewards,
            terminations,
            truncations,
            [{"episode": self._episode_metrics()}],
        )

    def _episode_metrics(self) -> dict[str, torch.Tensor]:
        return {
            key: torch.tensor([info[key] for info in self._infos])
            for key in (
                "strict_success",
                "ever_official",
                "terminal_official",
                "max_lift_m",
                "max_contact_hold_s",
            )
        }

    def _save_trial(self, slot: int) -> None:
        if self._output_dir is None:
            return
        manifest, case_id, seed = self._trials[slot]
        info = self._infos[slot]
        result = {
            **info,
            "manifest_path": str(manifest),
            "seed": seed,
            "status": "complete",
            "model_generations": int(self._generations[slot]),
        }
        path = self._output_dir / case_id / f"seed_{seed:010d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def update_reset_state_ids(self) -> None:
        """Check that the rollout budget covered every assigned native horizon."""
        if not self._done.all():
            raise ValueError(
                "MolmoBot rollout ended before every assigned trial reached its native horizon"
            )

    def close(self) -> None:
        """Close the vector simulator and its renderer subprocesses."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None
