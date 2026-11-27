# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable FR3 grasp-site path supervision for canonical joint targets."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rlinf.data.datasets.openpi.control_schema import unnormalize


class TcpPathLoss(nn.Module):
    """Compare denoised and teacher commands at their measured joint anchor."""

    def __init__(self, normalization: dict):
        super().__init__()
        schema = normalization["schemas"]["molmobot"]
        if (
            normalization["model_adapter"]["action_representation"] != "joint_delta"
            or normalization["action_dim"] != 8
            or normalization["action_horizon"] != 16
            or schema["robot_identity"]
            != {"robot_type": "franka_fr3", "gripper_type": "robotiq_2f85"}
            or any(
                schema[key]["transform"] != "quantile" for key in ("state", "action")
            )
        ):
            raise ValueError(
                "TCP path loss requires H16 FR3/Robotiq joint-delta quantiles"
            )

        for key in ("state", "action"):
            stats = schema[key]
            center = unnormalize(np.zeros(8, dtype=np.float32), stats)[:7]
            lo = np.asarray(stats["q01"], dtype=np.float32)[:7]
            hi = np.asarray(stats["q99"], dtype=np.float32)[:7]
            scale = (hi - lo) / 2
            scale[scale == 0] = 1
            indices = [
                index for index in stats.get("passthrough_indices", []) if index < 7
            ]
            scale[indices] = 1
            self.register_buffer(
                f"{key}_center", torch.from_numpy(center), persistent=False
            )
            self.register_buffer(
                f"{key}_scale", torch.from_numpy(scale), persistent=False
            )

        # Matches action_space.fr3_fk (fr3_link0 to Robotiq grasp_site).
        offsets = [
            [0, 0, 0.333],
            [0, 0, 0],
            [0, -0.316, 0],
            [0.0825, 0, 0],
            [-0.0825, 0.384, 0],
            [0, 0, 0],
            [0.088, 0, 0],
        ]
        cosines = [1, 0, 0, 0, 0, 0, 0]
        sines = [0, -1, 1, 1, -1, 1, 1]
        turns = [
            [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
            for cosine, sine in zip(cosines, sines, strict=True)
        ]
        self.register_buffer(
            "offsets", torch.tensor(offsets, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "turns", torch.tensor(turns, dtype=torch.float32), persistent=False
        )

    def position(self, joints: torch.Tensor) -> torch.Tensor:
        """Return the grasp site in the FR3 base frame."""
        rotation = torch.eye(3, device=joints.device, dtype=joints.dtype)
        position = joints.new_zeros((*joints.shape[:-1], 3))
        cosines = joints.cos().unsqueeze(-1)
        sines = joints.sin().unsqueeze(-1)
        for index, (offset, turn) in enumerate(
            zip(self.offsets, self.turns, strict=True)
        ):
            position = position + rotation @ offset.to(joints)
            x, y, z = (rotation @ turn.to(joints)).unbind(dim=-1)
            cosine = cosines[..., index, :]
            sine = sines[..., index, :]
            rotation = torch.stack(
                (x * cosine + y * sine, y * cosine - x * sine, z.expand_as(position)),
                dim=-1,
            )
        return position + rotation[..., :, 2] * (0.107 + 0.155)

    def forward(
        self,
        clean_actions: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor,
        precontact: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return masked Smooth L1 over the first eight precontact timestamps."""
        with torch.autocast(device_type=clean_actions.device.type, enabled=False):
            anchor = state[:, None, :7].float() * self.state_scale + self.state_center
            predicted = (
                clean_actions[:, :8, :7].float() * self.action_scale
                + self.action_center
                + anchor
            )
            teacher = (
                actions[:, :8, :7].float() * self.action_scale
                + self.action_center
                + anchor
            )
            delta = self.position(predicted) - self.position(teacher)
            valid = precontact[:, :8].to(device=delta.device, dtype=delta.dtype)
            count = valid.sum()
            element_loss = F.smooth_l1_loss(
                delta / 0.05, torch.zeros_like(delta), reduction="none", beta=1.0
            ).mean(dim=-1)
            loss = (element_loss * valid).sum() / count.clamp_min(1)
        with torch.no_grad():
            error_m = (delta.abs().mean(dim=-1) * valid).sum() / count.clamp_min(1)
            return loss, {
                "tcp_path_loss": loss.detach(),
                "tcp_path_mae_m": error_m,
                "tcp_path_valid_fraction": valid.mean(),
            }
