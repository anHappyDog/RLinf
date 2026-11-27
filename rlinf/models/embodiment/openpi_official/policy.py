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

"""RLinf contracts around the unmodified upstream PyTorch model."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType


def load_exported_policy(
    train_config: Any,
    checkpoint_dir: str | Path,
    *,
    pytorch_device: str = "cpu",
    sample_kwargs: dict | None = None,
) -> Any:
    """Load an RLinf export without rounding its trained FP32 norm weights."""
    from openpi.policies.policy_config import create_trained_policy
    from safetensors.torch import load_model

    policy = create_trained_policy(
        train_config,
        checkpoint_dir,
        pytorch_device=pytorch_device,
        sample_kwargs=sample_kwargs,
    )
    # The upstream post-load BF16 cast rounds norm weights before returning them
    # to FP32. Restore values after the final parameter dtypes are established.
    load_model(
        policy._model,
        str(Path(checkpoint_dir) / "model.safetensors"),
        strict=True,
        device="cpu",
    )
    return policy


class OfficialOpenPiPolicy(nn.Module, BasePolicy):
    """Train and sample with an upstream core and its checkpoint transforms.

    Training batches contain an already transformed observation dictionary and
    normalized actions. Prediction accepts a list of raw upstream feature dicts
    and returns the selected profile's action units; robot conversion belongs to
    the environment adapter.
    """

    def __init__(
        self,
        policy: Any,
        *,
        freeze_vision: bool = False,
        arm_action_dim: int | None = None,
        physical_action_dim: int | None = None,
        tcp_path: nn.Module | None = None,
        tcp_path_weight: float | None = None,
    ):
        super().__init__()
        if arm_action_dim is not None and arm_action_dim not in (7, 9):
            raise ValueError("Grouped action loss expects 7 joint or 9 pose dimensions")
        self.arm_action_dim = arm_action_dim
        self.physical_action_dim = physical_action_dim
        self.tcp_path = tcp_path
        self.tcp_path_weight = tcp_path_weight
        self.core = policy._model
        from rlinf.data.datasets.openpi_official.image import (
            preprocess_pi05_observation,
        )

        self.core._preprocess_observation = preprocess_pi05_observation
        self._input_transform = policy._input_transform
        self._output_transform = policy._output_transform
        self._sample_kwargs = dict(policy._sample_kwargs)
        # The shared embedding/lm_head weight must stay in the root FSDP unit.
        self._fsdp_wrap_embeddings = False
        heads = ["action_in_proj", "action_out_proj"]
        if self.core.pi05:
            heads += ["time_mlp_in", "time_mlp_out"]
        else:
            heads += ["state_proj", "action_time_mlp_in", "action_time_mlp_out"]
        if hasattr(self.core, "target_heatmap_proj"):
            heads.append("target_heatmap_proj")
        if hasattr(self.core, "target_position_head"):
            heads.append("target_position_head")
        for name in heads:
            getattr(self.core, name)._fsdp_wrap_name = "openpi_fp32_projection"
        if freeze_vision:
            self.core.paligemma_with_expert.paligemma.vision_tower.requires_grad_(False)

    def forward(
        self,
        forward_type: ForwardType = ForwardType.DEFAULT,
        *,
        data: dict | None = None,
        observation: dict | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        num_steps: int = 10,
        return_loss_statistics: bool = False,
        loss_statistic_slices: tuple[slice, ...] = (slice(None),),
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        from openpi.models.model import Observation

        if forward_type == ForwardType.SFT:
            if self.arm_action_dim is not None and "action_loss_mask" not in data:
                raise ValueError("Grouped action loss requires an action_loss_mask")
            observation = data["observation"]
            cue = {}
            if "target_heatmap" in observation:
                cue["target_heatmap"] = observation["target_heatmap"]
            target_position = hasattr(self.core, "target_position_head")
            if target_position:
                cue["target_position"] = True
            tcp_path_enabled = self.tcp_path is not None
            if tcp_path_enabled:
                cue["return_clean_actions"] = True
            actions = data["actions"].to(dtype=torch.float32)
            output = self.core(
                Observation.from_dict(observation),
                actions,
                noise=noise,
                time=time,
                **cue,
            )
            auxiliary = {}
            if target_position:
                losses, target_prediction = output
                labels = data["target_aux_label"].to(
                    device=losses.device, dtype=torch.float32
                )
                targets, valid = labels[:, :3] / 0.5, labels[:, 3]
                position_error = F.smooth_l1_loss(
                    target_prediction.float(), targets, reduction="none", beta=0.1
                ).mean(dim=-1)
                valid_count = valid.sum()
                aux_loss = (position_error * valid).sum() / valid_count.clamp_min(1)
                with torch.no_grad():
                    error_m = (target_prediction.float() - targets).abs().mean(
                        dim=-1
                    ) * 0.5
                    error_sum_m = (error_m * valid).sum()
                    auxiliary = {
                        "target_aux_loss": aux_loss.detach(),
                        "target_aux_mae_m": error_sum_m / valid_count.clamp_min(1),
                        "target_aux_valid_fraction": valid.mean(),
                        "target_aux_statistics": torch.stack(
                            (error_sum_m, valid_count, valid.new_tensor(valid.numel()))
                        ),
                    }
            elif tcp_path_enabled:
                losses, clean_actions = output
                train_tcp_path = self.training and bool(self.tcp_path_weight)
                with torch.set_grad_enabled(torch.is_grad_enabled() and train_tcp_path):
                    tcp_loss, auxiliary = self.tcp_path(
                        clean_actions,
                        actions,
                        observation["state"],
                        data["tcp_path_mask"],
                    )
            else:
                losses = output
            sample_weight = data.get("sample_loss_weight")
            if "action_loss_mask" not in data:
                loss = losses.mean()
                if (
                    not return_loss_statistics
                    and sample_weight is None
                    and not target_position
                    and not tcp_path_enabled
                ):
                    return loss
                mask = torch.ones_like(losses)
            else:
                mask = data["action_loss_mask"].to(
                    device=losses.device, dtype=losses.dtype
                )
            if mask.shape != losses.shape:
                raise ValueError(
                    f"Expected action mask shape {losses.shape}, found {mask.shape}"
                )
            counts = mask.sum(dim=(-2, -1))
            empty = counts == 0
            if self.arm_action_dim is not None:
                arm = slice(0, self.arm_action_dim)
                gripper = slice(self.arm_action_dim, self.arm_action_dim + 1)
                arm_counts = mask[..., arm].sum(dim=(-2, -1))
                gripper_counts = mask[..., gripper].sum(dim=(-2, -1))
                empty = empty | (arm_counts == 0) | (gripper_counts == 0)
            if empty.any():
                indices = empty.nonzero(as_tuple=True)[0].tolist()
                raise ValueError(
                    "SFT action loss requires valid targets in each action group; "
                    f"empty action mask at sample indices {indices}"
                )
            per_sample = (losses * mask).sum(dim=(-2, -1)) / counts
            if self.arm_action_dim is not None:
                arm_loss = (losses[..., arm] * mask[..., arm]).sum(dim=(-2, -1))
                gripper_loss = (losses[..., gripper] * mask[..., gripper]).sum(
                    dim=(-2, -1)
                )
                per_sample = (7 / 8) * arm_loss / arm_counts + (
                    1 / 8
                ) * gripper_loss / gripper_counts
            if sample_weight is not None:
                per_sample_weighted = per_sample * sample_weight.to(per_sample)
                loss = per_sample_weighted.mean()
            elif "action_loss_mask" in data:
                loss = per_sample.mean()
            if target_position:
                auxiliary["action_loss"] = loss.detach()
                loss = loss + 0.1 * aux_loss
            if tcp_path_enabled:
                auxiliary["action_loss"] = loss.detach()
                if train_tcp_path:
                    loss = loss + self.tcp_path_weight * tcp_loss
            if not return_loss_statistics:
                return {"loss": loss, **auxiliary} if auxiliary else loss
            # Each component follows the objective's per-sample masked mean.
            # Statistics carry independent sums/counts; an absent target has count zero.
            statistics = []
            with torch.no_grad():
                detached = losses.detach().double()
                for component in loss_statistic_slices:
                    weights = mask[..., component].double()
                    counts = weights.sum(dim=(-2, -1))
                    means = (detached[..., component] * weights).sum(dim=(-2, -1))
                    means = means / counts.clamp_min(1)
                    if component == slice(None) and self.arm_action_dim is not None:
                        means = per_sample.detach().double()
                    statistics.append(
                        torch.stack((means, (counts > 0).double(), counts), dim=-1)
                    )
            return {
                "loss": loss,
                "loss_statistics": torch.stack(statistics, dim=1),
                **auxiliary,
            }
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(observation, noise=noise, num_steps=num_steps)
        raise NotImplementedError(f"Official OpenPI does not implement {forward_type}")

    def default_forward(
        self,
        observation: dict,
        *,
        noise: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> torch.Tensor:
        """Sample normalized action chunks from a transformed observation batch."""
        from openpi.models.model import Observation

        sampler_options = (
            {}
            if self.physical_action_dim is None
            else {"physical_action_dim": self.physical_action_dim}
        )
        if "target_heatmap" in observation:
            sampler_options["target_heatmap"] = observation["target_heatmap"]
        return self.core.sample_actions(
            observation["state"].device,
            Observation.from_dict(observation),
            noise=noise,
            num_steps=num_steps,
            **sampler_options,
        )

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: list[dict], *, noise: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict]:
        """Apply the upstream transforms to canonical, unbatched feature dicts."""
        import jax

        device = next(self.core.parameters()).device
        inputs = [
            self._input_transform(jax.tree.map(lambda x: x, obs)) for obs in env_obs
        ]
        batch = jax.tree.map(
            lambda *values: torch.as_tensor(np.stack(values), device=device), *inputs
        )
        if "target_heatmap" in env_obs[0]:
            batch["target_heatmap"] = torch.as_tensor(
                np.stack([obs["target_heatmap"] for obs in env_obs]), device=device
            )
        noise_tensor = None if noise is None else torch.as_tensor(noise, device=device)
        actions = self(
            observation=batch,
            noise=noise_tensor,
            num_steps=self._sample_kwargs.get("num_steps", 10),
        )
        outputs = []
        for index in range(len(inputs)):
            output_features = {
                "state": batch["state"][index].detach().cpu().numpy(),
                "actions": actions[index].detach().cpu().numpy(),
            }
            if "source_schema" in env_obs[index]:
                output_features["source_schema"] = env_obs[index]["source_schema"]
            output = self._output_transform(output_features)
            outputs.append(output["actions"])
        return np.stack(outputs), {}

    def gradient_checkpointing_enable(self) -> None:
        """Delegate activation checkpointing to the upstream model."""
        self.core.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        """Disable upstream activation checkpointing."""
        self.core.gradient_checkpointing_disable()
