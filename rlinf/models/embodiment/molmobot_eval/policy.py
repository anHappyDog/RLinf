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

"""Preserve checkpoint transforms while batching independent MolmoBot episodes."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class MolmoBotEvalPolicy:
    """Load one checkpoint per device and predict complete native action chunks.

    Observations contain ``qpos_arm7``, ``qpos_gripper2``, ``primary_image``,
    ``wrist_image`` and ``task``. Callers own episode-local random generators and
    pass float32 noise on this policy's device; prediction consumes no RNG.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        profile: str,
        device: str | torch.device,
        gripper_geometry_path: str | Path | None = None,
        num_steps: int = 10,
        known_zero_padding: bool = False,
        model_backend: str = "openpi_official",
    ) -> None:
        """Restore an official or canonical checkpoint and its own transforms."""
        from rlinf.models.embodiment import openpi, openpi_official
        from rlinf.models.embodiment.openpi_official.config import load_train_config
        from rlinf.models.embodiment.openpi_official.policy import (
            OfficialOpenPiPolicy,
            load_exported_policy,
        )

        if profile not in ("official", "canonical"):
            raise ValueError(f"Expected profile official or canonical, found {profile}")
        if num_steps <= 0:
            raise ValueError(f"Expected positive ODE steps, found {num_steps}")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.profile = profile
        self.device = torch.device(device)
        self.num_steps = num_steps
        package_root = Path(__file__).resolve().parents[3]
        if not Path(openpi_official.__file__).resolve().is_relative_to(package_root):
            raise RuntimeError(
                f"Expected model modules under {package_root}, "
                f"imported {openpi_official.__file__}"
            )
        weights = self.checkpoint_path / "model.safetensors"
        config_path = self.checkpoint_path / "assets/train_config.pkl"
        if profile == "official":
            # Register the checkpoint's pickled MolmoBot dataset configuration.
            import molmobot_pi0.config_openpi  # noqa: F401

        native = model_backend == "openpi"
        if native:
            from rlinf.models.embodiment.openpi.checkpoint import resolve_full_weights

            weights = resolve_full_weights(self.checkpoint_path)
            if profile != "canonical" or weights is None or known_zero_padding:
                raise ValueError(
                    "Native pickup eval requires a canonical RLinf checkpoint"
                )
            config_path = (
                weights.parent.parent / "upstream_assets/canonical_qtarget.json"
            )
            train_config = None
        else:
            train_config = load_train_config(str(self.checkpoint_path))
        if train_config is not None and train_config.model.action_horizon != 16:
            raise ValueError("MolmoBot evaluation expects checkpoint action_horizon=16")
        self.noise_shape = (16, 32 if native else int(train_config.model.action_dim))
        self._gripper_geometry = None
        geometry_path = None
        if profile == "official":
            if (
                train_config.model.pi05
                or train_config.model.action_dim != 8
                or not train_config.data.joint_pos_actions
            ):
                raise ValueError(
                    "Official profile requires the Pi0 H16 joint-position D8 checkpoint"
                )
            from molmo_spaces.policy.learned_policy.utils import resize_with_pad
            from molmobot_pi0.eval.utils import resize_with_crop

            self._resize_with_crop = resize_with_crop
            self._resize_with_pad = resize_with_pad
            upstream = load_exported_policy(
                train_config,
                self.checkpoint_path,
                pytorch_device="cpu",
                sample_kwargs={"num_steps": num_steps},
            )
            self._model = OfficialOpenPiPolicy(upstream).to(self.device).eval()
            representation = "absolute"
            norm_path = self.checkpoint_path / "assets/molmobot/norm_stats.json"
            sampler_contract = None
            target_dt = 0.066
        else:
            from omegaconf import OmegaConf

            from rlinf.data.datasets.openpi_official.image import (
                preprocess_molmo_image,
            )

            self._preprocess_image = preprocess_molmo_image
            assets_path = (
                config_path
                if native
                else self.checkpoint_path / "assets/canonical_qtarget.json"
            )
            assets = json.loads(assets_path.read_text())
            norm = assets["normalization"]
            time_grid = norm.get("time_grid")
            representation = norm.get("model_adapter", {}).get(
                "action_representation", "absolute"
            )
            if (
                (
                    not native
                    and (
                        not train_config.model.pi05
                        or train_config.model.action_dim != 32
                    )
                )
                or norm["action_dim"] != 8
                or (time_grid is not None and time_grid["target_hz"] != 16.0)
                or representation not in ("absolute", "joint_delta")
            ):
                raise ValueError(
                    "Canonical profile requires Pi05 D32, physical D8, "
                    "absolute/joint_delta targets on the native or 16Hz clock"
                )
            if "molmobot" not in norm["schemas"]:
                raise ValueError("Canonical checkpoint lacks MolmoBot normalization")
            if gripper_geometry_path is None:
                raise ValueError(
                    "Canonical physical-width state requires gripper_geometry_path"
                )
            geometry_path = Path(gripper_geometry_path).expanduser().resolve()
            with np.load(geometry_path, allow_pickle=False) as table:
                grid = table["angle"].copy()
                left = table["left_inner_x"].copy()
                right = table["right_inner_x"].copy()
            if (
                grid.ndim != 1
                or len(grid) < 2
                or left.shape != grid.shape
                or right.shape != grid.shape
                or not np.all(np.diff(grid) > 0)
                or not all(np.isfinite(x).all() for x in (grid, left, right))
            ):
                raise ValueError("Expected finite monotonic Robotiq linkage geometry")
            self._gripper_geometry = grid, left, right
            if native:
                self._model = (
                    openpi.get_model(
                        OmegaConf.create(
                            {
                                "model_path": str(self.checkpoint_path),
                                "precision": "bf16",
                                "pi05": True,
                                "num_steps": num_steps,
                                "num_action_chunks": 16,
                                "action_dim": 8,
                                "openpi": {
                                    "task": "eval",
                                    "action_horizon": 16,
                                    "model_action_dim": 32,
                                    "paligemma_variant": "gemma_2b",
                                    "action_expert_variant": "gemma_300m",
                                    "max_token_len": 200,
                                    "discrete_state_input": True,
                                    "attention_backend": "flash_attention_2",
                                    "torch_compile": False,
                                },
                            }
                        )
                    )
                    .to(self.device)
                    .eval()
                )
                sampler_contract = assets.get("sampler_contract")
            else:
                self._model = (
                    openpi_official.get_model(
                        OmegaConf.create(
                            {
                                "model_path": str(self.checkpoint_path),
                                "num_steps": num_steps,
                                "openpi_official": {
                                    "config_name": None,
                                    "freeze_vision": False,
                                },
                            }
                        )
                    )
                    .to(self.device)
                    .eval()
                )
                sampler_contract = assets.get("sampler_contract")
                if assets.get("loss_contract", {}).get("name") == "official_full32":
                    if (
                        self._model.physical_action_dim is not None
                        or sampler_contract
                        != {
                            "name": "official_full_action_fm",
                            "version": 1,
                            "action_dim": 32,
                        }
                    ):
                        raise ValueError(
                            "Official full32 checkpoint must use the learned full-dimensional sampler"
                        )
                else:
                    expected_dim = None if sampler_contract is None else 8
                    if self._model.physical_action_dim != expected_dim:
                        raise ValueError(
                            f"Checkpoint sampler requires physical_action_dim={expected_dim}, "
                            f"got {self._model.physical_action_dim}"
                        )
            norm_path = assets_path
            target_dt = 0.066 if time_grid is None else 1.0 / 16
        self._execute_horizon = (
            16 if profile == "canonical" and time_grid is None else 15
        )
        if known_zero_padding:
            if profile != "canonical" or sampler_contract is not None:
                raise ValueError(
                    "Known-zero padding requires a legacy unprojected canonical sampler"
                )
            self._model.physical_action_dim = 8
            sampler_contract = {
                "name": "diagnostic_known_clean_zero_padding",
                "physical_action_dim": 8,
                "model_action_dim": 32,
            }
        if native:
            from rlinf.models.embodiment.openpi import pi0 as sampler_module
            from rlinf.models.embodiment.openpi.modules import gemma as attention_module
        else:
            import openpi.models_pytorch.gemma_pytorch as attention_module
            import openpi.models_pytorch.pi0_pytorch as sampler_module

        self._metadata = {
            "profile": profile,
            "model_backend": model_backend,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_weights_bytes": weights.stat().st_size,
            "checkpoint_config_sha256": _digest(config_path),
            "normalization_asset": str(norm_path),
            "normalization_asset_sha256": _digest(norm_path),
            "gripper_geometry_sha256": _digest(geometry_path)
            if geometry_path is not None
            else None,
            "pi05": native or bool(train_config.model.pi05),
            "noise_shape": list(self.noise_shape),
            "physical_action_dim": 8,
            "action_representation": representation,
            "num_steps": num_steps,
            "model_target_dt_seconds": target_dt,
            "native_dt_seconds": 0.066,
            "execute_horizon": self._execute_horizon,
            "sampler_contract": sampler_contract,
            "loss_contract": assets.get("loss_contract")
            if profile == "canonical"
            else None,
            "strict_weight_restore": True,
            "parameter_storage": "checkpoint selective BF16 with FP32 restoration",
            "source_files": {
                str(path): _digest(path)
                for path in (
                    Path(__file__).resolve(),
                    Path((openpi if native else openpi_official).__file__).resolve(),
                    Path(sampler_module.__file__).resolve(),
                    Path(attention_module.__file__).resolve(),
                )
            },
        }
        export_path = self.checkpoint_path / "EXPORT.json"
        if export_path.is_file():
            export = json.loads(export_path.read_text())
            self._metadata["export_weights_sha256"] = export["model_sha256"]
            self._metadata["source_checkpoint"] = export.get("source_actor_dir")

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the checkpoint and runtime lineage written into evaluation results."""
        return self._metadata.copy()

    def _width(self, angles: np.ndarray) -> float:
        angles = np.asarray(angles, dtype=np.float64)
        grid, left, right = self._gripper_geometry
        if (
            angles.shape != (2,)
            or not np.isfinite(angles).all()
            or np.any(angles < grid[0])
            or np.any(angles > grid[-1])
        ):
            raise ValueError("Expected two finite driver angles inside geometry bounds")
        return float(
            np.maximum(
                np.interp(angles[1], grid, right) - np.interp(angles[0], grid, left),
                0.0,
            )
        )

    def _features(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.profile == "official":
            return {
                "observation/joint_position": np.asarray(observation["qpos_arm7"]),
                "observation/gripper_position": np.asarray(
                    observation["qpos_gripper2"]
                ),
                "prompt": observation["task"],
                "observation/exterior_image_1_left": self._resize_with_pad(
                    self._resize_with_crop(observation["primary_image"], 360, 640),
                    224,
                    224,
                ),
                "observation/wrist_image_left": self._resize_with_pad(
                    self._resize_with_crop(observation["wrist_image"], 360, 640),
                    224,
                    224,
                ),
            }
        return {
            "state": np.r_[
                np.asarray(observation["qpos_arm7"], dtype=np.float32),
                np.float32(self._width(observation["qpos_gripper2"])),
            ].astype(np.float32),
            "state_mask": np.ones(8, dtype=bool),
            "image": {
                "base_0_rgb": self._preprocess_image(observation["primary_image"]),
                "left_wrist_0_rgb": self._preprocess_image(observation["wrist_image"]),
                "base_1_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
            },
            "image_mask": {
                "base_0_rgb": True,
                "left_wrist_0_rgb": True,
                "base_1_rgb": False,
            },
            "prompt": observation["task"],
            "source_schema": "molmobot",
            **(
                {"target_heatmap": observation["target_heatmap"]}
                if "target_heatmap" in observation
                else {}
            ),
        }

    @torch.inference_mode()
    def predict(self, obs: list[dict], noise: torch.Tensor) -> np.ndarray:
        """Return native absolute joint targets and clipped gripper closedness."""
        expected = (len(obs), *self.noise_shape)
        if not obs or noise.shape != expected or noise.dtype != torch.float32:
            raise ValueError(
                f"Expected nonempty observations and float32 noise{expected}"
            )
        actions, _ = self._model.predict_action_batch(
            [self._features(value) for value in obs], noise=noise
        )
        actions = np.asarray(actions)
        if actions.shape != (len(obs), 16, 8) or not np.isfinite(actions).all():
            raise ValueError(
                f"Expected finite physical actions[B,16,8], found {actions.shape}"
            )
        if (
            self._metadata["model_target_dt_seconds"]
            == self._metadata["native_dt_seconds"]
        ):
            result = actions[:, : self._execute_horizon].copy()
        else:
            positions = np.arange(15, dtype=np.float64) * 0.066 * 16
            left = np.floor(positions).astype(np.int64)
            right = np.minimum(left + 1, 15)
            fraction = (positions - left)[None, :, None]
            result = actions[:, left] * (1 - fraction) + actions[:, right] * fraction
            result[..., 7] = actions[:, left, 7]
        result[..., 7] = np.clip(result[..., 7], 0, 1)
        return result.astype(np.float32)

    def warmup(self, batch_size: int) -> None:
        """Warm the actual batch shape using explicit zeros, without consuming RNG."""
        obs = {
            "qpos_arm7": np.zeros(7, dtype=np.float32),
            "qpos_gripper2": np.zeros(2, dtype=np.float32),
            "primary_image": np.zeros((352, 624, 3), dtype=np.uint8),
            "wrist_image": np.zeros((352, 624, 3), dtype=np.uint8),
            "task": "pick up the object",
        }
        if hasattr(getattr(self._model, "core", None), "target_heatmap_proj"):
            obs["target_heatmap"] = np.zeros((224, 224), dtype=np.uint8)
        noise = torch.zeros((batch_size, *self.noise_shape), device=self.device)
        self.predict([obs] * batch_size, noise)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
