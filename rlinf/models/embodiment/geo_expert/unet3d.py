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

"""4-level residual 3D U-Net for EE-local surface occupancy, subcell offset, and normal."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _norm_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock3d(nn.Module):
    """Residual 3x3x3 conv block with GroupNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = _norm_groups(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class UNet3D(nn.Module):
    """4-level 3D U-Net with skip addition predicting occupancy, subcell offset, and normals.

    Default channel schedule ``(48, 96, 192, 384)`` gives ~27.2M trainable parameters.
    """

    def __init__(
        self,
        in_channels: int = 11,
        channels: tuple[int, int, int, int] = (48, 96, 192, 384),
        *,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 U-Net channel levels, got {channels}")
        c0, c1, c2, c3 = (int(c) for c in channels)
        self.channels = (c0, c1, c2, c3)
        self.use_checkpoint = bool(use_checkpoint)

        self.in_conv = nn.Sequential(
            nn.Conv3d(in_channels, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c0), c0),
            nn.SiLU(),
        )
        self.enc0 = nn.Sequential(_ResBlock3d(c0), _ResBlock3d(c0))
        self.down0 = nn.Sequential(
            nn.Conv3d(c0, c1, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c1), c1),
            nn.SiLU(),
        )
        self.enc1 = nn.Sequential(_ResBlock3d(c1), _ResBlock3d(c1))
        self.down1 = nn.Sequential(
            nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c2), c2),
            nn.SiLU(),
        )
        self.enc2 = nn.Sequential(_ResBlock3d(c2), _ResBlock3d(c2))
        self.down2 = nn.Sequential(
            nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c3), c3),
            nn.SiLU(),
        )
        self.bottleneck = nn.Sequential(_ResBlock3d(c3), _ResBlock3d(c3))

        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_norm_groups(c2), c2),
            nn.SiLU(),
        )
        self.dec2 = _ResBlock3d(c2)

        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_norm_groups(c1), c1),
            nn.SiLU(),
        )
        self.dec1 = _ResBlock3d(c1)

        self.up0 = nn.Sequential(
            nn.ConvTranspose3d(c1, c0, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_norm_groups(c0), c0),
            nn.SiLU(),
        )
        self.dec0 = _ResBlock3d(c0)

        self.occ_head = nn.Conv3d(c0, 3, kernel_size=1)
        self.subcell_head = nn.Conv3d(c0, 3, kernel_size=1)
        self.normal_head = nn.Conv3d(c0, 3, kernel_size=1)

    def _run_stage(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, volume: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run 4-level 3D U-Net on ``[B, C_in, X, Y, Z]`` volume.

        Returns:
            Dict with:
                - ``occ_logits``: ``[B, 3, X, Y, Z]`` (``0=free, 1=surface, 2=unknown``)
                - ``subcell_offset``: ``[B, 3, X, Y, Z]`` in ``[-0.5, +0.5]`` voxels
                - ``normal_ee``: ``[B, 3, X, Y, Z]`` unit-normalized EE-frame normals
        """
        if volume.ndim != 5:
            raise ValueError(
                f"Expected 5D volume [B, C, X, Y, Z], got {tuple(volume.shape)}"
            )
        nx, ny, nz = volume.shape[2], volume.shape[3], volume.shape[4]
        if (nx % 8) or (ny % 8) or (nz % 8):
            raise ValueError(
                f"3D U-Net requires spatial dims divisible by 8, got {(nx, ny, nz)}"
            )

        s0 = self._run_stage(self.enc0, self.in_conv(volume))
        s1 = self._run_stage(self.enc1, self.down0(s0))
        s2 = self._run_stage(self.enc2, self.down1(s1))
        h = self._run_stage(self.bottleneck, self.down2(s2))

        h = self._run_stage(self.dec2, self.up2(h) + s2)
        h = self._run_stage(self.dec1, self.up1(h) + s1)
        h = self._run_stage(self.dec0, self.up0(h) + s0)

        occ_logits = self.occ_head(h)
        subcell_offset = 0.5 * torch.tanh(self.subcell_head(h))
        normal_ee = F.normalize(self.normal_head(h), dim=1, eps=1e-6)
        return {
            "occ_logits": occ_logits,
            "subcell_offset": subcell_offset,
            "normal_ee": normal_ee,
        }
