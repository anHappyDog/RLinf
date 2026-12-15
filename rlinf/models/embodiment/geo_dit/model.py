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

"""Resolution-agnostic Geo-DiT cerebellum policy with DINOv2 + 2D RoPE + Rectified Flow."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_WEIGHT_PREFIXES = ("_orig_mod.", "module.", "_fsdp_wrapped_module.")
_TIME_EMBED_DIM = 256
_ROPE_SPAN = 16.0
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_EXT_MODE_CHANNELS = {
    "plucker_moge": 12,
    "plucker_only": 8,
    "plucker_rgb": 11,
}


@dataclass
class GeoDitConfig:
    """Configuration for ``GeoDitPolicy`` (v2: DINOv2-Base + 3D Geo + 8L/8L FM-DiT)."""

    geo_hw: tuple[int, int] = (108, 192)
    patch_size: int = 12
    rgb_hw: tuple[int, int] = (126, 224)
    dim: int = 768
    enc_layers: int = 8
    dec_layers: int = 8
    heads: int = 12
    mlp_ratio: float = 4.0
    ext_channels: int = 6
    wri_channels: int = 4
    use_robot_frame: bool = False
    use_ee_plucker: bool = False
    plucker_frame: str = "base"
    ext_mode: str = "plucker_moge"
    use_wrist_edge: bool = False
    use_qk_norm: bool = False
    state_representation: str = "qpos8"
    use_rgb: bool = True
    dinov2_model_path: str | None = None
    dinov2_config: dict[str, Any] | None = None
    freeze_dinov2: bool = False
    rgb_drop_prob: float = 0.30
    state_dim: int = 8
    action_horizon: int = 8
    action_dim: int = 10
    time_sampling: str = "logit_normal"
    use_conv_stem: bool = False
    use_time_view_bias: bool = False
    num_t_samples: int = 1
    loss_balance: str = "element"

    def __post_init__(self) -> None:
        self.geo_hw = (int(self.geo_hw[0]), int(self.geo_hw[1]))
        self.rgb_hw = (int(self.rgb_hw[0]), int(self.rgb_hw[1]))
        if self.plucker_frame not in ("base", "ee_local"):
            raise ValueError(
                "Expected plucker_frame in ('base', 'ee_local'), "
                f"got {self.plucker_frame!r}"
            )
        if self.plucker_frame == "ee_local" and not self.use_ee_plucker:
            raise ValueError("plucker_frame='ee_local' requires use_ee_plucker=True")
        if self.ext_mode not in _EXT_MODE_CHANNELS:
            raise ValueError(
                f"Expected ext_mode in {tuple(_EXT_MODE_CHANNELS)}, got {self.ext_mode!r}"
            )
        if self.ext_mode != "plucker_moge" and not self.use_ee_plucker:
            raise ValueError(f"ext_mode={self.ext_mode!r} requires use_ee_plucker=True")
        if self.use_ee_plucker and self.use_robot_frame:
            raise ValueError(
                "use_ee_plucker and use_robot_frame are mutually exclusive"
            )
        if self.use_ee_plucker and self.use_wrist_edge:
            raise ValueError("use_ee_plucker and use_wrist_edge are mutually exclusive")
        if self.use_ee_plucker:
            expected_ext = _EXT_MODE_CHANNELS[self.ext_mode]
            if self.ext_channels == 6:
                self.ext_channels = expected_ext
            elif self.ext_channels != expected_ext:
                raise ValueError(
                    f"ext_mode={self.ext_mode!r} with use_ee_plucker=True requires "
                    f"ext_channels={expected_ext}, got {self.ext_channels}"
                )
            if self.wri_channels == 4:
                self.wri_channels = 10
            elif self.wri_channels != 10:
                raise ValueError(
                    f"use_ee_plucker=True requires wri_channels=10, got {self.wri_channels}"
                )
        else:
            if self.use_robot_frame and self.ext_channels == 6:
                self.ext_channels = 9
            if self.use_wrist_edge and self.wri_channels == 4:
                self.wri_channels = 5
        if self.state_representation not in ("qpos8", "ee_rot6d_grip", "ee_grav_grip"):
            raise ValueError(
                "Expected state_representation in ('qpos8', 'ee_rot6d_grip', 'ee_grav_grip'), "
                f"got {self.state_representation!r}"
            )
        if self.state_representation == "ee_rot6d_grip" and self.state_dim == 8:
            self.state_dim = 7
        elif self.state_representation == "ee_grav_grip" and self.state_dim == 8:
            self.state_dim = 4
        if self.state_dim <= 0:
            raise ValueError(f"Expected positive state_dim, got {self.state_dim}")
        if self.patch_size <= 0:
            raise ValueError(f"Expected positive patch_size, got {self.patch_size}")
        if self.use_conv_stem:
            if self.patch_size % 4 != 0:
                raise ValueError(
                    f"use_conv_stem=True requires patch_size divisible by 4, got {self.patch_size}"
                )
            mid = min(self.dim // 2, 256)
            if mid <= 0 or mid % 8 != 0:
                raise ValueError(
                    f"use_conv_stem=True requires min(dim // 2, 256) divisible by 8, got {mid}"
                )
        if self.dim % self.heads != 0:
            raise ValueError(
                f"Expected dim ({self.dim}) divisible by heads ({self.heads})"
            )
        head_dim = self.dim // self.heads
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE requires head_dim % 4 == 0, got {head_dim}")
        if not (0.0 <= self.rgb_drop_prob <= 1.0):
            raise ValueError(
                f"Expected rgb_drop_prob in [0, 1], got {self.rgb_drop_prob}"
            )
        if self.time_sampling not in ("logit_normal", "uniform", "uniform_stratified"):
            raise ValueError(
                "Expected time_sampling in ('logit_normal', 'uniform', "
                f"'uniform_stratified'), got {self.time_sampling!r}"
            )
        if self.num_t_samples <= 0:
            raise ValueError(
                f"Expected positive num_t_samples, got {self.num_t_samples}"
            )
        if self.loss_balance not in ("element", "subspace"):
            raise ValueError(
                f"Expected loss_balance in ('element', 'subspace'), got {self.loss_balance!r}"
            )

    @property
    def out_hw(self) -> tuple[int, int]:
        """Alias for ``geo_hw`` used by evaluation wrappers."""
        return self.geo_hw

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["geo_hw"] = list(self.geo_hw)
        data["rgb_hw"] = list(self.rgb_hw)
        data["model_type"] = "GeoDitPolicy"
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeoDitConfig:
        """Deserialize configuration from a checkpoint ``config.json`` dict."""
        fields = dict(data)
        model_type = fields.pop("model_type", None)
        if model_type is not None and model_type != "GeoDitPolicy":
            raise ValueError(f"Expected model_type='GeoDitPolicy', got {model_type!r}")
        for key in ("geo_hw", "rgb_hw"):
            if key in fields and fields[key] is not None:
                fields[key] = tuple(int(v) for v in fields[key])
        return cls(**fields)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope_1d(
    coords: torch.Tensor, dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.arange(0, dim, 2, device=coords.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (freqs / float(dim)))
    angles = coords.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    return torch.cos(angles).repeat(1, 2), torch.sin(angles).repeat(1, 2)


def _build_grid_rope_2d(
    gh: int, gw: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    ys = (
        (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh * 2.0 - 1.0
    ) * _ROPE_SPAN
    xs = (
        (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw * 2.0 - 1.0
    ) * _ROPE_SPAN
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cos_y, sin_y = _rope_1d(gy.reshape(-1), half)
    cos_x, sin_x = _rope_1d(gx.reshape(-1), half)
    return (cos_y.to(dtype), sin_y.to(dtype), cos_x.to(dtype), sin_x.to(dtype))


def _identity_rope_2d(
    count: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    ones = torch.ones((count, half), device=device, dtype=dtype)
    zeros = torch.zeros((count, half), device=device, dtype=dtype)
    return (ones, zeros, ones, zeros)


def _apply_rope_2d(
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    cos_y, sin_y, cos_x, sin_x = rope
    xy, xx = x.chunk(2, dim=-1)
    xy = xy * cos_y[None, None] + _rotate_half(xy) * sin_y[None, None]
    xx = xx * cos_x[None, None] + _rotate_half(xx) * sin_x[None, None]
    return torch.cat((xy, xx), dim=-1)


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


def _modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _build_dinov2(cfg: GeoDitConfig, *, load_pretrained: bool) -> nn.Module:
    from transformers import Dinov2Config, Dinov2Model

    if cfg.dinov2_config is not None:
        return Dinov2Model(Dinov2Config(**cfg.dinov2_config))
    if not cfg.dinov2_model_path:
        raise ValueError(
            "use_rgb=True requires dinov2_model_path or dinov2_config to be set"
        )
    if load_pretrained:
        return Dinov2Model.from_pretrained(cfg.dinov2_model_path, local_files_only=True)
    dino_cfg = Dinov2Config.from_pretrained(
        cfg.dinov2_model_path, local_files_only=True
    )
    return Dinov2Model(dino_cfg)


class _ConvPatchStem(nn.Module):
    """Residual convolutional patch stem preserving exact ``(H // p, W // p)`` grid."""

    def __init__(self, in_ch: int, dim: int, patch_size: int) -> None:
        super().__init__()
        mid = min(dim // 2, 256)
        self.in_channels = in_ch
        self.conv1 = nn.Conv2d(in_ch, mid, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.GroupNorm(8, mid)
        self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(8, mid)
        self.proj = nn.Conv2d(
            mid, dim, kernel_size=patch_size // 2, stride=patch_size // 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + F.silu(self.norm2(self.conv2(h)))
        return self.proj(h)


class _Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(round(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _EncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        *,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.k_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, mlp_ratio)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q).to(dtype=v.dtype)
            k = self.k_norm(k).to(dtype=v.dtype)
        q = _apply_rope_2d(q, rope)
        k = _apply_rope_2d(k, rope)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + self.mlp(self.norm2(x))
        return x


class _DecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        *,
        use_time_view_bias: bool = False,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale_shift_table = nn.Parameter(torch.zeros(9, dim))
        self.norm_sa = nn.LayerNorm(dim, elementwise_affine=False)
        self.sa_qkv = nn.Linear(dim, 3 * dim)
        self.sa_q_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.sa_k_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.sa_proj = nn.Linear(dim, dim)
        self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mem = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, dim)
        self.ca_kv = nn.Linear(dim, 2 * dim)
        self.ca_q_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.ca_k_norm: nn.Module | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else None
        )
        self.ca_proj = nn.Linear(dim, dim)
        self.time_view_bias: nn.Linear | None = None
        if use_time_view_bias:
            self.time_view_bias = nn.Linear(_TIME_EMBED_DIM, heads * 3)
            nn.init.zeros_(self.time_view_bias.weight)
            nn.init.zeros_(self.time_view_bias.bias)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = _Mlp(dim, mlp_ratio)

    def build_view_bias(
        self,
        t_act: torch.Tensor,
        view_counts: tuple[int, int, int],
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build additive ``[B, heads, 1, N_mem]`` cross-attention view bias."""
        assert self.time_view_bias is not None
        n_ext, n_wri, n_state = view_counts
        raw = self.time_view_bias(t_act).view(t_act.shape[0], self.heads, 1, 3)
        return torch.cat(
            (
                raw[..., 0:1].expand(-1, -1, -1, n_ext),
                raw[..., 1:2].expand(-1, -1, -1, n_wri),
                raw[..., 2:3].expand(-1, -1, -1, n_state),
            ),
            dim=-1,
        ).to(dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        t_mod: torch.Tensor,
        view_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, h_len, d = x.shape
        n_mem = mem.shape[1]
        mod = t_mod + self.scale_shift_table.unsqueeze(0)
        (
            shift_sa,
            scale_sa,
            gate_sa,
            shift_ca,
            scale_ca,
            gate_ca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = mod.unbind(dim=1)

        qkv = self.sa_qkv(_modulate(self.norm_sa(x), shift_sa, scale_sa)).view(
            b, h_len, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.sa_q_norm is not None and self.sa_k_norm is not None:
            q = self.sa_q_norm(q).to(dtype=v.dtype)
            k = self.sa_k_norm(k).to(dtype=v.dtype)
        sa = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h_len, d)
        )
        x = x + gate_sa.unsqueeze(1) * self.sa_proj(sa)

        q_ca = (
            self.ca_q(_modulate(self.norm_ca(x), shift_ca, scale_ca))
            .view(b, h_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_ca = self.ca_kv(self.norm_mem(mem)).view(
            b, n_mem, 2, self.heads, self.head_dim
        )
        k_ca, v_ca = kv_ca.permute(2, 0, 3, 1, 4).unbind(0)
        if self.ca_q_norm is not None and self.ca_k_norm is not None:
            q_ca = self.ca_q_norm(q_ca).to(dtype=v_ca.dtype)
            k_ca = self.ca_k_norm(k_ca).to(dtype=v_ca.dtype)
        attn_bias = view_bias.to(dtype=q_ca.dtype) if view_bias is not None else None
        ca = (
            F.scaled_dot_product_attention(q_ca, k_ca, v_ca, attn_mask=attn_bias)
            .transpose(1, 2)
            .reshape(b, h_len, d)
        )
        x = x + gate_ca.unsqueeze(1) * self.ca_proj(ca)

        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            _modulate(self.norm_mlp(x), shift_mlp, scale_mlp)
        )
        return x


class GeoDitPolicy(nn.Module):
    """DINOv2 + 3D-geometry pixel-aligned FM-DiT cerebellum with 2D RoPE."""

    def __init__(
        self,
        config: GeoDitConfig | None = None,
        *,
        load_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else GeoDitConfig()
        c = self.config
        p = c.patch_size

        self.ext_patch_embed: nn.Module
        self.wri_patch_embed: nn.Module
        if c.use_conv_stem:
            self.ext_patch_embed = _ConvPatchStem(c.ext_channels, c.dim, p)
            self.wri_patch_embed = _ConvPatchStem(c.wri_channels, c.dim, p)
        else:
            self.ext_patch_embed = nn.Conv2d(
                c.ext_channels, c.dim, kernel_size=p, stride=p
            )
            self.wri_patch_embed = nn.Conv2d(
                c.wri_channels, c.dim, kernel_size=p, stride=p
            )
        self.view_emb = nn.Parameter(torch.randn(3, c.dim) * 0.02)
        self.state_proj = nn.Sequential(
            nn.Linear(2 * c.state_dim, c.dim),
            nn.SiLU(),
            nn.Linear(c.dim, c.dim),
        )

        self.dinov2: nn.Module | None = None
        self.vis_proj: nn.Module | None = None
        if c.use_rgb:
            self.dinov2 = _build_dinov2(c, load_pretrained=load_pretrained)
            if c.dinov2_config is None:
                c.dinov2_config = self.dinov2.config.to_dict()
            if hasattr(self.dinov2, "embeddings") and hasattr(
                self.dinov2.embeddings, "mask_token"
            ):
                self.dinov2.embeddings.mask_token.requires_grad_(False)
            dino_dim = int(self.dinov2.config.hidden_size)
            self.vis_proj = nn.Sequential(
                nn.LayerNorm(dino_dim),
                nn.Linear(dino_dim, c.dim),
            )
            nn.init.normal_(self.vis_proj[1].weight, std=0.02)
            nn.init.zeros_(self.vis_proj[1].bias)
            if c.freeze_dinov2:
                for param in self.dinov2.parameters():
                    param.requires_grad_(False)
                self.dinov2.eval()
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

        self.encoder_blocks = nn.ModuleList(
            [
                _EncoderBlock(c.dim, c.heads, c.mlp_ratio, use_qk_norm=c.use_qk_norm)
                for _ in range(c.enc_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(c.dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(_TIME_EMBED_DIM, _TIME_EMBED_DIM),
            nn.SiLU(),
            nn.Linear(_TIME_EMBED_DIM, _TIME_EMBED_DIM),
        )
        self.ada_proj = nn.Linear(_TIME_EMBED_DIM, 9 * c.dim)
        self.action_in_proj = nn.Linear(c.action_dim, c.dim)
        self.action_pos_emb = nn.Parameter(
            torch.randn(1, c.action_horizon, c.dim) * 0.02
        )
        self.decoder_blocks = nn.ModuleList(
            [
                _DecoderBlock(
                    c.dim,
                    c.heads,
                    c.mlp_ratio,
                    use_time_view_bias=c.use_time_view_bias,
                    use_qk_norm=c.use_qk_norm,
                )
                for _ in range(c.dec_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(c.dim, elementwise_affine=False)
        self.final_ada = nn.Linear(_TIME_EMBED_DIM, 2 * c.dim)
        self.action_out_proj = nn.Linear(c.dim, c.action_dim)

        for layer in (self.ada_proj, self.final_ada, self.action_out_proj):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def train(self, mode: bool = True) -> GeoDitPolicy:
        super().train(mode)
        if self.dinov2 is not None and self.config.freeze_dinov2:
            self.dinov2.eval()
        return self

    def _patchify(
        self, x: torch.Tensor, embed: nn.Module, expected_channels: int, name: str
    ) -> tuple[torch.Tensor, int, int]:
        p = self.config.patch_size
        if x.ndim != 4 or x.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {name} [B, {expected_channels}, H, W], got {tuple(x.shape)}"
            )
        _, _, h, w = x.shape
        if h == 0 or w == 0:
            raise ValueError(f"Expected non-empty {name} spatial size, got {(h, w)}")
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        tokens = embed(x).flatten(2).transpose(1, 2)
        return tokens, (h + pad_h) // p, (w + pad_w) // p

    def _prepare_rgb(
        self, rgb: torch.Tensor, target_hw: tuple[int, int]
    ) -> torch.Tensor:
        x = rgb
        if x.ndim != 4:
            raise ValueError(
                f"Expected rgb [B, 3, H, W] or [B, H, W, 3], got {tuple(x.shape)}"
            )
        if x.shape[1] != 3 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3 RGB channels, got {tuple(x.shape)}")
        x = x.float().div(255.0) if x.dtype == torch.uint8 else x.float()
        if tuple(x.shape[-2:]) != target_hw:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return (x - self.rgb_mean) / self.rgb_std

    def _encode_visual(
        self, pixel_values: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        assert self.dinov2 is not None and self.vis_proj is not None
        if self.config.freeze_dinov2:
            with torch.no_grad():
                feats = self.dinov2(pixel_values=pixel_values).last_hidden_state[:, 1:]
        else:
            feats = self.dinov2(pixel_values=pixel_values).last_hidden_state[:, 1:]
        return self.vis_proj(feats.to(dtype=out_dtype))

    def encode_condition(
        self,
        ext_geo: torch.Tensor,
        wri_geo: torch.Tensor,
        state: torch.Tensor,
        state_mask: torch.Tensor | None = None,
        ext_rgb: torch.Tensor | None = None,
        wri_rgb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode pixel-aligned 3D geo + optional DINOv2 RGB + state once into memory tokens."""
        c = self.config
        ext_tok, ext_gh, ext_gw = self._patchify(
            ext_geo, self.ext_patch_embed, c.ext_channels, "ext_geo"
        )
        wri_tok, wri_gh, wri_gw = self._patchify(
            wri_geo, self.wri_patch_embed, c.wri_channels, "wri_geo"
        )

        if c.use_rgb and (ext_rgb is not None or wri_rgb is not None):
            assert self.dinov2 is not None
            dino_p = int(self.dinov2.config.patch_size)
            ext_rgb_hw = (ext_gh * dino_p, ext_gw * dino_p)
            wri_rgb_hw = (wri_gh * dino_p, wri_gw * dino_p)
            if ext_rgb is not None and wri_rgb is not None and ext_rgb_hw == wri_rgb_hw:
                both = torch.cat(
                    (
                        self._prepare_rgb(ext_rgb, ext_rgb_hw),
                        self._prepare_rgb(wri_rgb, wri_rgb_hw),
                    ),
                    dim=0,
                )
                ext_vis, wri_vis = self._encode_visual(both, ext_tok.dtype).chunk(
                    2, dim=0
                )
            else:
                ext_vis = (
                    self._encode_visual(
                        self._prepare_rgb(ext_rgb, ext_rgb_hw), ext_tok.dtype
                    )
                    if ext_rgb is not None
                    else None
                )
                wri_vis = (
                    self._encode_visual(
                        self._prepare_rgb(wri_rgb, wri_rgb_hw), wri_tok.dtype
                    )
                    if wri_rgb is not None
                    else None
                )
            keep: torch.Tensor | None = None
            if self.training and c.rgb_drop_prob > 0.0:
                keep = (
                    torch.rand((ext_tok.shape[0], 1, 1), device=ext_tok.device)
                    >= c.rgb_drop_prob
                ).to(dtype=ext_tok.dtype)
            if ext_vis is not None:
                ext_tok = ext_tok + (ext_vis * keep if keep is not None else ext_vis)
            if wri_vis is not None:
                wri_tok = wri_tok + (wri_vis * keep if keep is not None else wri_vis)

        ext_tok = ext_tok + self.view_emb[0]
        wri_tok = wri_tok + self.view_emb[1]

        if state_mask is None:
            mask_f = torch.ones_like(state, dtype=ext_tok.dtype)
        else:
            mask_f = state_mask.to(device=state.device, dtype=ext_tok.dtype)
        state_in = torch.cat((state.to(dtype=ext_tok.dtype) * mask_f, mask_f), dim=-1)
        state_tok = self.state_proj(state_in).unsqueeze(1) + self.view_emb[2]

        head_dim = c.dim // c.heads
        ext_rope = _build_grid_rope_2d(
            ext_gh, ext_gw, head_dim, ext_tok.device, ext_tok.dtype
        )
        wri_rope = _build_grid_rope_2d(
            wri_gh, wri_gw, head_dim, wri_tok.device, wri_tok.dtype
        )
        state_rope = _identity_rope_2d(1, head_dim, ext_tok.device, ext_tok.dtype)
        rope = tuple(
            torch.cat((er, wr, sr), dim=0)
            for er, wr, sr in zip(ext_rope, wri_rope, state_rope, strict=True)
        )

        tokens = torch.cat((ext_tok, wri_tok, state_tok), dim=1)
        for block in self.encoder_blocks:
            tokens = block(tokens, rope)
        return self.encoder_norm(tokens)

    def _view_token_counts(
        self, ext_geo: torch.Tensor, wri_geo: torch.Tensor
    ) -> tuple[int, int, int]:
        p = self.config.patch_size
        n_ext = ((ext_geo.shape[-2] + p - 1) // p) * ((ext_geo.shape[-1] + p - 1) // p)
        n_wri = ((wri_geo.shape[-2] + p - 1) // p) * ((wri_geo.shape[-1] + p - 1) // p)
        return (n_ext, n_wri, 1)

    def _sample_times(self, b: int, k: int, device: torch.device) -> torch.Tensor:
        mode = self.config.time_sampling
        if mode == "uniform_stratified":
            strata = torch.arange(k, device=device, dtype=torch.float32).unsqueeze(0)
            t = (
                strata + torch.rand((b, k), device=device, dtype=torch.float32)
            ) / float(k)
            return t.clamp(1e-4, 1.0 - 1e-4)
        if mode == "logit_normal":
            if k > 1:
                strata = torch.arange(k, device=device, dtype=torch.float32).unsqueeze(
                    0
                )
                u = (
                    (strata + torch.rand((b, k), device=device, dtype=torch.float32))
                    / float(k)
                ).clamp(1e-5, 1.0 - 1e-5)
                z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
            else:
                z = torch.randn((b, k), device=device, dtype=torch.float32)
            return torch.sigmoid(z).clamp(1e-4, 1.0 - 1e-4)
        return torch.rand((b, k), device=device, dtype=torch.float32).clamp(
            1e-4, 1.0 - 1e-4
        )

    def decode_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mem: torch.Tensor,
        *,
        view_counts: tuple[int, int, int] | None = None,
    ) -> torch.Tensor:
        """Predict rectified-flow velocity ``v_hat: [B, H, action_dim]`` from cached ``mem``."""
        b, h_len, _ = x_t.shape
        if h_len > self.config.action_horizon:
            raise ValueError(
                f"Expected horizon <= {self.config.action_horizon}, got {h_len}"
            )
        if view_counts is not None and sum(view_counts) != mem.shape[1]:
            raise ValueError(
                f"Expected sum(view_counts) == mem tokens ({mem.shape[1]}), got {view_counts}"
            )
        t_flat = t.reshape(-1)
        if t_flat.numel() == 1 and b > 1:
            t_flat = t_flat.expand(b)
        t_feat = self.time_mlp(
            _sinusoidal_time_embedding(t_flat, _TIME_EMBED_DIM).to(dtype=mem.dtype)
        )
        t_act = F.silu(t_feat)
        t_mod = self.ada_proj(t_act).view(b, 9, self.config.dim)

        h = (
            self.action_in_proj(x_t.to(dtype=mem.dtype))
            + self.action_pos_emb[:, :h_len]
        )
        for block in self.decoder_blocks:
            view_bias = (
                block.build_view_bias(t_act, view_counts, dtype=mem.dtype)
                if block.time_view_bias is not None and view_counts is not None
                else None
            )
            h = block(h, mem, t_mod, view_bias=view_bias)

        final_shift, final_scale = self.final_ada(t_act).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), final_shift, final_scale)
        return self.action_out_proj(h)

    def compute_loss(
        self,
        ext_geo: torch.Tensor,
        wri_geo: torch.Tensor,
        state: torch.Tensor,
        state_mask: torch.Tensor | None,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        ext_rgb: torch.Tensor | None = None,
        wri_rgb: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute masked Rectified Flow Matching MSE loss and per-group diagnostics."""
        b, h_len, d_act = actions.shape
        k = self.config.num_t_samples if (t is None and noise is None) else 1
        actions_f = actions.float()

        if k > 1:
            noise_bk = torch.randn(
                (b, k, h_len, d_act), device=actions.device, dtype=torch.float32
            )
            t_bk = self._sample_times(b, k, actions.device)
            actions_exp = actions_f.unsqueeze(1).expand(-1, k, -1, -1)
            t_view = t_bk.view(b, k, 1, 1)
            x_t = ((1.0 - t_view) * noise_bk + t_view * actions_exp).reshape(
                b * k, h_len, d_act
            )
            target_v = (actions_exp - noise_bk).reshape(b * k, h_len, d_act)
            t_in = t_bk.reshape(b * k)
        else:
            if noise is None:
                noise_f = torch.randn_like(actions, dtype=torch.float32)
            else:
                noise_f = noise.to(device=actions.device, dtype=torch.float32)
            if t is None:
                t_in = self._sample_times(b, 1, actions.device).squeeze(1)
            else:
                t_in = t.to(device=actions.device, dtype=torch.float32).reshape(b)
            t_view = t_in.view(b, 1, 1)
            x_t = (1.0 - t_view) * noise_f + t_view * actions_f
            target_v = actions_f - noise_f

        mem = self.encode_condition(
            ext_geo, wri_geo, state, state_mask, ext_rgb=ext_rgb, wri_rgb=wri_rgb
        )
        mem_in = (
            mem.unsqueeze(1)
            .expand(-1, k, -1, -1)
            .reshape(b * k, mem.shape[1], mem.shape[2])
            if k > 1
            else mem
        )
        if self.config.use_time_view_bias:
            v_hat = self.decode_velocity(
                x_t, t_in, mem_in, view_counts=self._view_token_counts(ext_geo, wri_geo)
            )
        else:
            v_hat = self.decode_velocity(x_t, t_in, mem_in)

        sq_err = (v_hat.float() - target_v).pow(2)
        if action_mask is None:
            mask_f = torch.ones_like(sq_err)
        else:
            mask_f = action_mask.to(device=sq_err.device, dtype=torch.float32)
            if mask_f.ndim == 2:
                mask_f = mask_f.unsqueeze(-1).expand(b, h_len, d_act)
            if k > 1:
                mask_f = (
                    mask_f.unsqueeze(1)
                    .expand(-1, k, -1, -1)
                    .reshape(b * k, h_len, d_act)
                )

        def _masked_mean(err: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return (err * m).sum() / m.sum().clamp_min(1.0)

        pos3_loss = _masked_mean(sq_err[:, :, :3], mask_f[:, :, :3])
        rot6_loss = _masked_mean(sq_err[:, :, 3:9], mask_f[:, :, 3:9])
        grip1_loss = _masked_mean(sq_err[:, :, 9:10], mask_f[:, :, 9:10])
        if self.config.loss_balance == "subspace":
            pos_on = (mask_f[:, :, :3].sum() > 0).to(dtype=sq_err.dtype)
            rot_on = (mask_f[:, :, 3:9].sum() > 0).to(dtype=sq_err.dtype)
            grip_on = (mask_f[:, :, 9:10].sum() > 0).to(dtype=sq_err.dtype)
            denom = (pos_on + rot_on + grip_on).clamp_min(1.0)
            loss = (
                pos3_loss * pos_on + rot6_loss * rot_on + grip1_loss * grip_on
            ) / denom
        else:
            loss = _masked_mean(sq_err, mask_f)
        metrics = {
            "loss": loss.detach(),
            "position3": pos3_loss.detach(),
            "rotation6": rot6_loss.detach(),
            "gripper1": grip1_loss.detach(),
        }
        return loss, metrics

    @torch.no_grad()
    def sample_actions(
        self,
        ext_geo: torch.Tensor,
        wri_geo: torch.Tensor,
        state: torch.Tensor,
        state_mask: torch.Tensor | None = None,
        *,
        ext_rgb: torch.Tensor | None = None,
        wri_rgb: torch.Tensor | None = None,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate the learned velocity field with Euler ODE after encoding condition once."""
        if num_steps <= 0:
            raise ValueError(f"Expected positive num_steps, got {num_steps}")
        mem = self.encode_condition(
            ext_geo, wri_geo, state, state_mask, ext_rgb=ext_rgb, wri_rgb=wri_rgb
        )
        view_counts = (
            self._view_token_counts(ext_geo, wri_geo)
            if self.config.use_time_view_bias
            else None
        )
        b = mem.shape[0]
        if noise is None:
            x = torch.randn(
                (b, self.config.action_horizon, self.config.action_dim),
                device=mem.device,
                dtype=torch.float32,
            )
        else:
            x = noise.to(device=mem.device, dtype=torch.float32).clone()

        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            t = torch.full((b,), step * dt, device=mem.device, dtype=torch.float32)
            if view_counts is not None:
                v = self.decode_velocity(x, t, mem, view_counts=view_counts).float()
            else:
                v = self.decode_velocity(x, t, mem).float()
            x = x + dt * v
        return x

    def forward(
        self,
        ext_geo: torch.Tensor,
        wri_geo: torch.Tensor,
        state: torch.Tensor,
        state_mask: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        *,
        ext_rgb: torch.Tensor | None = None,
        wri_rgb: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | torch.Tensor:
        """Run flow-matching loss when ``actions`` are given, otherwise sample actions."""
        if actions is not None:
            return self.compute_loss(
                ext_geo,
                wri_geo,
                state,
                state_mask,
                actions,
                action_mask,
                ext_rgb=ext_rgb,
                wri_rgb=wri_rgb,
                t=t,
                noise=noise,
            )
        return self.sample_actions(
            ext_geo,
            wri_geo,
            state,
            state_mask,
            ext_rgb=ext_rgb,
            wri_rgb=wri_rgb,
            num_steps=num_steps,
            noise=noise,
        )

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str | Path, *, device: str | torch.device = "cpu"
    ) -> GeoDitPolicy:
        """Load ``GeoDitPolicy`` from a saved ``global_step_<N>`` or actor checkpoint dir."""
        root = Path(ckpt_path).expanduser()
        cfg_path = next(
            (
                p
                for p in (root / "actor/config.json", root / "config.json")
                if p.is_file()
            ),
            None,
        )
        if cfg_path is None:
            raise FileNotFoundError(f"Missing GeoDitPolicy config.json under {root}")
        weights_path = next(
            (
                p
                for p in (
                    root / "actor/model_state_dict/full_weights.pt",
                    root / "model_state_dict/full_weights.pt",
                    root / "full_weights.pt",
                )
                if p.is_file()
            ),
            None,
        )
        if weights_path is None:
            raise FileNotFoundError(f"Missing full_weights.pt under {root}")

        cfg = GeoDitConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        model = cls(cfg, load_pretrained=False)
        raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        cleaned = {}
        for key, value in raw_state.items():
            clean_key = key
            for prefix in _WEIGHT_PREFIXES:
                while clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
            cleaned[clean_key] = value
        model.load_state_dict(cleaned, strict=True)
        return model.to(device)
