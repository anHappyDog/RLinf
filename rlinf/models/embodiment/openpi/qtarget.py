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

"""Canonical qtarget transforms around RLinf's Pi0 implementation."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils._pytree import tree_map

from rlinf.data.datasets.openpi_official.action_space import EE_REPRESENTATIONS
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS
from rlinf.models.embodiment.openpi.pi0 import Pi0


def load_qtarget_assets(model_path: Path, manifest_dir: str | None) -> dict | None:
    """Load normalization from a prepared mixture or an exported checkpoint."""
    assets = None
    for directory in ("assets", "upstream_assets", "actor/upstream_assets"):
        path = model_path / directory / "canonical_qtarget.json"
        if path.is_file():
            assets = json.loads(path.read_text())
            break
    if manifest_dir is not None:
        from rlinf.data.datasets.openpi_official.qtarget import qtarget_assets

        requested = qtarget_assets(manifest_dir)
        if assets is not None and {
            k: v for k, v in requested.items() if k != "image_crop_mode"
        } != {k: v for k, v in assets.items() if k != "image_crop_mode"}:
            raise ValueError("Checkpoint and requested canonical qtarget assets differ")
        if assets is not None and "image_crop_mode" in assets:
            requested["image_crop_mode"] = assets["image_crop_mode"]
        assets = requested
    return assets


class CanonicalQtargetPi0(Pi0):
    """Use source-specific normalization without changing the Pi0 model core."""

    def __init__(
        self,
        config: Any,
        *,
        qtarget_assets: dict,
        use_wrist_image: bool = True,
        gripper_geometry_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self.qtarget_assets = qtarget_assets
        self.use_wrist_image = use_wrist_image
        self.image_keys = tuple(qtarget_assets.get("image_keys") or IMAGE_KEYS)
        self._input_transform = None
        self._output_transform = None
        self._gripper_geometry = None
        self._policy_noise = {}
        if gripper_geometry_path is not None:
            with np.load(gripper_geometry_path, allow_pickle=False) as geometry:
                self._gripper_geometry = (
                    geometry["angle"],
                    geometry["left_inner_x"],
                    geometry["right_inner_x"],
                )

    def forward(self, forward_type: ForwardType = ForwardType.SFT, **kwargs: Any):
        if forward_type == ForwardType.DEFAULT:
            observation = self._observation_to_device(kwargs["observation"])
            sampler = self.qtarget_assets.get("sampler_contract") or {}
            return self.sample_actions(
                observation,
                noise=kwargs.get("noise"),
                num_steps=kwargs.get("num_steps", self.num_steps),
                physical_action_dim=(
                    sampler["physical_action_dim"]
                    if sampler.get("name") == "known_zero_linear_fm_padding"
                    else None
                ),
            )
        return super().forward(forward_type, **kwargs)

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any] | list[dict],
        mode: str = "eval",
        *,
        noise: np.ndarray | torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict]:
        """Decode canonical actions from native rollout or preformatted observations."""
        if mode != "eval":
            raise NotImplementedError("Canonical qtarget prediction supports eval mode")
        if not isinstance(env_obs, dict):
            return self._predict_qtarget(env_obs, noise), {}

        normalization = self.qtarget_assets["normalization"]
        representation = normalization.get("model_adapter", {}).get(
            "action_representation"
        )
        if env_obs.get("wrist_images") is not None:
            observations = self._molmobot_observations(env_obs)
            if noise is None:
                noise = self._molmobot_noise(
                    env_obs["policy_seed"].tolist(),
                    env_obs["policy_generation"].tolist(),
                )
            actions = self._predict_qtarget(observations, noise)
            if representation in EE_REPRESENTATIONS:
                return actions, {}
            return self._molmobot_commands(actions), {}

        if env_obs.get("extra_view_images") is None:
            raise ValueError(
                "Expected simulator wrist_images or real extra_view_images"
            )
        if (
            representation not in EE_REPRESENTATIONS
            or normalization["action_horizon"] != 8
            or normalization["action_dim"] != 10
        ):
            raise ValueError("FR3 rollout requires a canonical H8/D10 EE checkpoint")
        observations = self._fr3_observations(env_obs)
        return self._predict_qtarget(observations, noise), {}

    def _predict_qtarget(
        self, observations: list[dict], noise: np.ndarray | torch.Tensor | None
    ) -> np.ndarray:
        if self._input_transform is None:
            from openpi.models.pi0_config import Pi0Config

            from rlinf.data.datasets.openpi_official.qtarget import (
                QtargetInputTransform,
                QtargetOutputTransform,
            )

            config = SimpleNamespace(
                model=Pi0Config(
                    pi05=self.pi05,
                    action_dim=self.action_dim,
                    action_horizon=self.action_horizon,
                    max_token_len=self.max_token_len,
                    discrete_state_input=self._config.discrete_state_input,
                )
            )
            self._input_transform = QtargetInputTransform(config, self.qtarget_assets)
            self._output_transform = QtargetOutputTransform(self.qtarget_assets)
        inputs = [self._input_transform(obs) for obs in observations]
        batch = tree_map(
            lambda *values: torch.as_tensor(np.stack(values), device=self.device),
            *inputs,
        )
        actions = self(
            forward_type=ForwardType.DEFAULT,
            observation=batch,
            noise=None if noise is None else torch.as_tensor(noise, device=self.device),
        )
        outputs = [
            self._output_transform(
                {
                    "actions": action.detach().cpu().numpy(),
                    "source_schema": obs["source_schema"],
                    "state": transformed["state"],
                }
            )["actions"]
            for action, obs, transformed in zip(
                actions, observations, inputs, strict=True
            )
        ]
        return np.stack(outputs)

    def _molmobot_observations(self, env_obs: dict[str, Any]) -> list[dict]:
        if self._gripper_geometry is None:
            raise ValueError("MolmoBot rollout requires openpi.gripper_geometry_path")
        grid, left, right = self._gripper_geometry
        raw_states = env_obs["states"].cpu().numpy()
        qpos, angles = raw_states[:, :7], raw_states[:, 7:]
        if not np.isfinite(angles).all() or np.any(
            (angles < grid[0]) | (angles > grid[-1])
        ):
            raise ValueError(
                "MolmoBot gripper angles must fall within the geometry table"
            )
        width = np.maximum(
            np.interp(angles[:, 1], grid, right) - np.interp(angles[:, 0], grid, left),
            0.0,
        ).astype(np.float32)
        states = np.column_stack((qpos, width)).astype(np.float32)
        primary = env_obs["main_images"].cpu().numpy()
        wrist = env_obs["wrist_images"][:, 0].cpu().numpy()
        return self._pickup_observations(
            states, primary, wrist, env_obs["task_descriptions"]
        )

    def _fr3_observations(self, env_obs: dict[str, Any]) -> list[dict]:
        states = env_obs["states"].cpu().numpy()
        if states.ndim != 2 or states.shape[1] != 8 or not np.isfinite(states).all():
            raise ValueError(
                "FR3 states require seven joint angles and aperture in meters"
            )
        extra = env_obs["extra_view_images"]
        if extra.ndim != 5 or extra.shape[1] not in (1, 2):
            raise ValueError(
                f"FR3 observations require 1 or 2 extra cameras, found {extra.shape}"
            )
        # RealWorldEnv._wrap_obs sorts non-main cameras alphabetically ("auxiliary" < "wrist").
        if extra.shape[1] == 2:
            auxiliary = extra[:, 0].cpu().numpy()
            wrist = extra[:, 1].cpu().numpy()
        else:
            auxiliary = None
            wrist = extra[:, 0].cpu().numpy()
        return self._pickup_observations(
            states,
            env_obs["main_images"].cpu().numpy(),
            wrist,
            env_obs["task_descriptions"],
            auxiliary=auxiliary,
        )

    def _pickup_observations(
        self,
        states: np.ndarray,
        primary: np.ndarray,
        wrist: np.ndarray,
        tasks: list[str],
        *,
        auxiliary: np.ndarray | None = None,
    ) -> list[dict]:
        from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image

        crop_mode = str(self.qtarget_assets.get("image_crop_mode", "default"))
        aux_list = [None] * len(tasks) if auxiliary is None else auxiliary
        observations = []
        for state, exterior, wrist_image, aux_image, task in zip(
            states, primary, wrist, aux_list, tasks, strict=True
        ):
            images = {
                "base_0_rgb": preprocess_molmo_image(
                    exterior, slot="base_0_rgb", crop_mode=crop_mode
                )
            }
            if self.use_wrist_image:
                images["left_wrist_0_rgb"] = preprocess_molmo_image(
                    wrist_image, slot="left_wrist_0_rgb", crop_mode=crop_mode
                )
            if aux_image is not None:
                images["base_1_rgb"] = preprocess_molmo_image(
                    aux_image, slot="base_1_rgb", crop_mode=crop_mode
                )
            observations.append(
                {
                    "state": state,
                    "state_mask": np.ones(8, dtype=bool),
                    "image": images,
                    "prompt": task,
                    "source_schema": "molmobot",
                }
            )
        return observations

    def _molmobot_noise(self, seeds: list[int], generations: list[int]) -> torch.Tensor:
        """Index the same random stream per trial regardless of its rollout slot."""
        noise = []
        for seed, generation in zip(seeds, generations, strict=True):
            previous, generator, draw = self._policy_noise.get(seed, (-1, None, None))
            if generator is None or generation < previous:
                generator = torch.Generator(device=self.device).manual_seed(seed)
                previous = -1
            for _ in range(previous + 1, generation + 1):
                draw = torch.randn(
                    (self.action_horizon, self.action_dim),
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
            self._policy_noise[seed] = (generation, generator, draw)
            noise.append(draw)
        return torch.stack(noise)

    def _molmobot_commands(self, actions: np.ndarray) -> np.ndarray:
        """Sample canonical targets at the simulator's 66 ms control period."""
        time_grid = self.qtarget_assets["normalization"].get("time_grid")
        if time_grid is None:
            commands = actions[:, : self.action_chunk].copy()
        else:
            position = np.arange(self.action_chunk, dtype=np.float64) * 0.066
            position *= time_grid["target_hz"]
            left = np.floor(position).astype(np.int64)
            right = np.minimum(left + 1, self.action_horizon - 1)
            fraction = (position - left)[None, :, None]
            commands = actions[:, left] * (1 - fraction) + actions[:, right] * fraction
            commands[..., -1] = actions[:, left, -1]
        commands[..., -1] = np.clip(commands[..., -1], 0, 1)
        return commands.astype(np.float32)
