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

"""EE-local calibrated multi-view cost volume on frozen DINOv2 + lateral CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class VoxelGrid:
    """Metric 3D voxel grid anchored strictly in the end-effector (EE) frame."""

    origin: tuple[float, float, float] = (-0.16, -0.16, -0.04)
    voxel_size: float = 0.005
    dims: tuple[int, int, int] = (64, 64, 64)

    def __post_init__(self) -> None:
        if self.voxel_size <= 0.0:
            raise ValueError(f"Expected positive voxel_size, got {self.voxel_size}")
        if len(self.origin) != 3 or len(self.dims) != 3:
            raise ValueError("origin and dims must each have length 3")
        if any(int(d) <= 0 for d in self.dims):
            raise ValueError(f"All grid dims must be positive, got {self.dims}")

    @classmethod
    def fine_grasp(cls) -> VoxelGrid:
        """Return default 5 mm ``64x64x64`` fine grasp volume in EE frame."""
        return cls(origin=(-0.16, -0.16, -0.04), voxel_size=0.005, dims=(64, 64, 64))

    @classmethod
    def coarse_reach(cls) -> VoxelGrid:
        """Return 10 mm ``64x64x48`` coarse reach volume in EE frame."""
        return cls(origin=(-0.32, -0.32, -0.12), voxel_size=0.010, dims=(64, 64, 48))

    @property
    def bounds_min(self) -> tuple[float, float, float]:
        """Lower corner ``(x_min, y_min, z_min)`` in meters."""
        return self.origin

    @property
    def bounds_max(self) -> tuple[float, float, float]:
        """Upper corner ``(x_max, y_max, z_max)`` in meters."""
        return (
            self.origin[0] + self.dims[0] * self.voxel_size,
            self.origin[1] + self.dims[1] * self.voxel_size,
            self.origin[2] + self.dims[2] * self.voxel_size,
        )

    def voxel_centers_ee(
        self, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Return EE-local 3D voxel centers with shape ``[X, Y, Z, 3]``."""
        ox, oy, oz = self.origin
        nx, ny, nz = self.dims
        vs = float(self.voxel_size)
        xs = ox + (torch.arange(nx, device=device, dtype=dtype) + 0.5) * vs
        ys = oy + (torch.arange(ny, device=device, dtype=dtype) + 0.5) * vs
        zs = oz + (torch.arange(nz, device=device, dtype=dtype) + 0.5) * vs
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        return torch.stack((gx, gy, gz), dim=-1)


def _norm_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock2d(nn.Module):
    """Residual 2D conv block with GroupNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = _norm_groups(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


def build_dinov2_backbone(
    model_path: str | None = None,
    config_dict: dict[str, Any] | None = None,
    *,
    load_pretrained: bool = True,
) -> nn.Module:
    """Instantiate a DINOv2 backbone from a local directory or explicit config dict."""
    from transformers import Dinov2Config, Dinov2Model

    if config_dict is not None:
        return Dinov2Model(Dinov2Config(**config_dict))
    if not model_path:
        raise ValueError("Either dinov2_model_path or dinov2_config must be provided")
    if load_pretrained:
        return Dinov2Model.from_pretrained(model_path, local_files_only=True)
    cfg = Dinov2Config.from_pretrained(model_path, local_files_only=True)
    return Dinov2Model(cfg)


class LateralFeatureEncoder(nn.Module):
    """Frozen DINOv2 fused with a trainable stride-4 CNN lateral encoder.

    Produces group-L2-normalized per-view descriptors ``[B, V, C_desc, H/4, W/4]``.
    """

    def __init__(
        self,
        *,
        dinov2_model_path: str | None = None,
        dinov2_config: dict[str, Any] | None = None,
        load_pretrained: bool = True,
        freeze_dinov2: bool = True,
        unfreeze_dinov2_blocks: int = 0,
        lateral_channels: tuple[int, int, int] = (64, 128, 256),
        desc_channels: int = 32,
        desc_groups: int = 8,
    ) -> None:
        super().__init__()
        if desc_channels % desc_groups != 0:
            raise ValueError(
                f"desc_channels ({desc_channels}) must be divisible by desc_groups ({desc_groups})"
            )
        self.freeze_dinov2 = bool(freeze_dinov2)
        self.unfreeze_dinov2_blocks = int(unfreeze_dinov2_blocks)
        self.desc_channels = int(desc_channels)
        self.desc_groups = int(desc_groups)

        self.dinov2 = build_dinov2_backbone(
            dinov2_model_path, dinov2_config, load_pretrained=load_pretrained
        )
        self.dinov2_patch_size = int(self.dinov2.config.patch_size)
        dino_dim = int(self.dinov2.config.hidden_size)
        self._apply_dinov2_freeze()

        c1, c2, c3 = (int(c) for c in lateral_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c2), c2),
            nn.SiLU(),
            _ResBlock2d(c2),
            nn.Conv2d(c2, c3, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c3), c3),
            nn.SiLU(),
            _ResBlock2d(c3),
            _ResBlock2d(c3),
        )
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim, c3, 1, bias=False),
            nn.GroupNorm(_norm_groups(c3), c3),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c3, c3, 3, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(c3), c3),
            nn.SiLU(),
            nn.Conv2d(c3, self.desc_channels, 1, bias=True),
        )
        self.register_buffer(
            "rgb_mean",
            torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _apply_dinov2_freeze(self) -> None:
        if hasattr(self.dinov2, "embeddings") and hasattr(
            self.dinov2.embeddings, "mask_token"
        ):
            self.dinov2.embeddings.mask_token.requires_grad_(False)
        if not self.freeze_dinov2:
            return
        for param in self.dinov2.parameters():
            param.requires_grad_(False)
        if self.unfreeze_dinov2_blocks > 0:
            layers = self.dinov2.encoder.layer
            for block in layers[-self.unfreeze_dinov2_blocks :]:
                for param in block.parameters():
                    param.requires_grad_(True)
            if hasattr(self.dinov2, "layernorm"):
                for param in self.dinov2.layernorm.parameters():
                    param.requires_grad_(True)
        else:
            self.dinov2.eval()

    def train(self, mode: bool = True) -> LateralFeatureEncoder:
        super().train(mode)
        if self.freeze_dinov2 and self.unfreeze_dinov2_blocks == 0:
            self.dinov2.eval()
        return self

    def _normalize_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 5:
            raise ValueError(f"Expected rgb [B, V, 3, H, W], got {tuple(rgb.shape)}")
        if rgb.shape[2] != 3 and rgb.shape[-1] == 3:
            rgb = rgb.permute(0, 1, 4, 2, 3)
        if rgb.shape[2] != 3:
            raise ValueError(f"Expected 3 RGB channels, got {tuple(rgb.shape)}")
        x = rgb.float().div(255.0) if rgb.dtype == torch.uint8 else rgb.float()
        mean = self.rgb_mean.to(device=x.device, dtype=x.dtype)
        std = self.rgb_std.to(device=x.device, dtype=x.dtype)
        return (x - mean.unsqueeze(0)) / std.unsqueeze(0)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Encode multi-view RGB ``[B, V, 3, H, W]`` into ``[B, V, C_desc, H/4, W/4]``."""
        x = self._normalize_rgb(rgb)
        b, v, _, h, w = x.shape
        x_flat = x.reshape(b * v, 3, h, w)
        lat = self.stem(x_flat)
        h4, w4 = lat.shape[-2], lat.shape[-1]

        p = self.dinov2_patch_size
        dh = max(p, int(round(h / float(p))) * p)
        dw = max(p, int(round(w / float(p))) * p)
        x_dino = (
            F.interpolate(x_flat, size=(dh, dw), mode="bilinear", align_corners=False)
            if (dh != h or dw != w)
            else x_flat
        )
        grad_dino = (not self.freeze_dinov2) or (self.unfreeze_dinov2_blocks > 0)
        with torch.set_grad_enabled(grad_dino and torch.is_grad_enabled()):
            tokens = self.dinov2(pixel_values=x_dino).last_hidden_state[:, 1:, :]
        hf, wf = dh // p, dw // p
        dino_map = tokens.transpose(1, 2).reshape(b * v, -1, hf, wf).to(dtype=lat.dtype)
        dino_up = F.interpolate(
            self.dino_proj(dino_map),
            size=(h4, w4),
            mode="bilinear",
            align_corners=False,
        )
        raw = self.fuse(torch.cat((lat, dino_up), dim=1))
        g = self.desc_groups
        cg = self.desc_channels // g
        grouped = F.normalize(raw.view(b, v, g, cg, h4, w4), dim=3, eps=1e-6)
        return grouped.reshape(b, v, self.desc_channels, h4, w4)


def build_multiview_cost_volume(
    descriptors: torch.Tensor,
    intrinsics: torch.Tensor,
    ee2cam: torch.Tensor,
    *,
    orig_hw: tuple[int, int],
    grid: VoxelGrid,
    desc_groups: int = 8,
    min_depth_m: float = 0.02,
) -> torch.Tensor:
    """Lift multi-view descriptors into an EE-local ``[B, G+3, X, Y, Z]`` consensus volume.

    Channels:
        - ``0..G-1``: group-wise normalized cosine similarity averaged over ALL
          ``V*(V-1)/2`` unordered view pairs (out-of-FOV pairs contribute ``0.0``).
        - ``G``: fraction of views with valid projection into image bounds.
        - ``G+1``: binary multi-view valid indicator (``valid_views >= 2``).
        - ``G+2``: max pairwise cosine baseline indicator ``max(1 - cos(theta_ij))``
          over valid view pairs (``0.0`` when fewer than 2 views observe the voxel).
    """
    b, v, c_desc, h4, w4 = descriptors.shape
    if v < 2:
        raise ValueError(f"Multi-view cost volume requires V >= 2 views, got {v}")
    if c_desc % desc_groups != 0:
        raise ValueError(
            f"Descriptor channels ({c_desc}) must be divisible by desc_groups ({desc_groups})"
        )
    cg = c_desc // desc_groups
    nx, ny, nz = grid.dims
    n_vox = nx * ny * nz
    h_orig, w_orig = float(orig_hw[0]), float(orig_hw[1])
    device = descriptors.device

    # Keep 3D projection geometry in float32 for sub-millimeter precision under BF16.
    pts_ee = grid.voxel_centers_ee(device, dtype=torch.float32).reshape(n_vox, 3)
    ee2cam_f = ee2cam.to(device=device, dtype=torch.float32)
    intr_f = intrinsics.to(device=device, dtype=torch.float32)
    rot = ee2cam_f[..., :3, :3]  # [B, V, 3, 3]
    trans = ee2cam_f[..., :3, 3]  # [B, V, 3]

    pts_cam = torch.einsum("bvij,nj->bvni", rot, pts_ee) + trans.unsqueeze(2)
    z_c = pts_cam[..., 2]
    z_safe = z_c.clamp_min(1e-6)
    fx = intr_f[..., 0:1]
    fy = intr_f[..., 1:2]
    cx = intr_f[..., 2:3]
    cy = intr_f[..., 3:4]
    u = fx * (pts_cam[..., 0] / z_safe) + cx
    v_px = fy * (pts_cam[..., 1] / z_safe) + cy
    in_fov = (
        (z_c > float(min_depth_m))
        & (u >= 0.0)
        & (u <= w_orig)
        & (v_px >= 0.0)
        & (v_px <= h_orig)
    )

    gx = 2.0 * u / w_orig - 1.0
    gy = 2.0 * v_px / h_orig - 1.0
    sample_grid = torch.stack((gx, gy), dim=-1).reshape(b * v, nx * ny, nz, 2)
    sampled = F.grid_sample(
        descriptors.reshape(b * v, c_desc, h4, w4),
        sample_grid.to(dtype=descriptors.dtype),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    sampled = sampled.reshape(b, v, desc_groups, cg, n_vox)
    sampled = F.normalize(sampled, dim=3, eps=1e-6)
    sampled = sampled * in_fov.unsqueeze(2).unsqueeze(3).to(dtype=sampled.dtype)

    # Unit viewing rays from each voxel center to each camera optical center in EE frame.
    cam_pos_ee = -torch.einsum("bvji,bvj->bvi", rot, trans)  # [B, V, 3]
    rays_ee = F.normalize(
        cam_pos_ee.unsqueeze(2) - pts_ee.view(1, 1, n_vox, 3), dim=-1, eps=1e-6
    )

    sim_sum = torch.zeros(
        (b, desc_groups, n_vox), device=device, dtype=descriptors.dtype
    )
    max_baseline = torch.zeros((b, n_vox), device=device, dtype=torch.float32)
    num_pairs = v * (v - 1) // 2
    for i in range(v):
        for j in range(i + 1, v):
            pair_ok = in_fov[:, i] & in_fov[:, j]  # [B, N]
            sim_ij = (sampled[:, i] * sampled[:, j]).sum(dim=2)  # [B, G, N]
            sim_sum = sim_sum + sim_ij * pair_ok.unsqueeze(1).to(dtype=sim_ij.dtype)
            cos_ij = (rays_ee[:, i] * rays_ee[:, j]).sum(dim=-1).clamp(-1.0, 1.0)
            base_ij = torch.where(pair_ok, 1.0 - cos_ij, torch.zeros_like(cos_ij))
            max_baseline = torch.maximum(max_baseline, base_ij)

    # Total-pair consensus normalization: out-of-FOV pairs contribute 0.0.
    sim_mean = sim_sum / float(num_pairs)
    valid_cnt = in_fov.float().sum(dim=1)  # [B, N]
    valid_frac = (valid_cnt / float(v)).unsqueeze(1).to(dtype=sim_mean.dtype)
    multi_valid = (valid_cnt >= 2.0).unsqueeze(1).to(dtype=sim_mean.dtype)
    baseline_ch = max_baseline.unsqueeze(1).to(dtype=sim_mean.dtype)

    vol = torch.cat((sim_mean, valid_frac, multi_valid, baseline_ch), dim=1)
    return vol.reshape(b, desc_groups + 3, nx, ny, nz)
