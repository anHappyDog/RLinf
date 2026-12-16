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

"""Pure-3D Flow-Matching Action Expert (``GeoActionPolicy``)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .point_encoder import (
    OCC_UNKNOWN,
    POINT_FEATURE_DIM,
    RAY_FEATURE_DIM,
    CalibratedRayEncoder,
    Local3DPointEncoder,
    OccupancyGridEncoder,
)

_WEIGHT_PREFIXES = ("_orig_mod.", "module.", "_fsdp_wrapped_module.")
_TIME_EMBED_DIM = 256


@dataclass
class GeoActionConfig:
    """Configuration for pure-3D ``GeoActionPolicy`` (~68M default parameters)."""

    dim: int = 512
    heads: int = 8
    mlp_ratio: float = 4.0
    num_anchors: int = 256
    knn_k: int = 32
    point_layers: int = 4
    scene_fusion_layers: int = 3
    dec_layers: int = 8
    grid_out_size: tuple[int, int, int] = (4, 4, 4)
    num_rays: int = 0
    state_dim: int = 5
    action_horizon: int = 8
    action_dim: int = 10
    use_qk_norm: bool = True
    time_sampling: str = "uniform_stratified"
    num_t_samples: int = 8
    loss_balance: str = "subspace"
    ablate_zero_occ: bool = False
    ablate_zero_normal: bool = False
    ablate_zero_unc: bool = False
    ablate_zero_contact_mode: bool = False

    def __post_init__(self) -> None:
        self.grid_out_size = tuple(int(v) for v in self.grid_out_size)  # type: ignore[assignment]
        if len(self.grid_out_size) != 3 or any(v <= 0 for v in self.grid_out_size):
            raise ValueError(
                f"Expected positive 3-tuple grid_out_size, got {self.grid_out_size}"
            )
        if self.dim <= 0 or self.heads <= 0 or self.dim % self.heads != 0:
            raise ValueError(
                f"Expected positive dim ({self.dim}) divisible by heads ({self.heads})"
            )
        if self.num_anchors <= 0 or self.knn_k <= 0:
            raise ValueError(
                f"Expected positive num_anchors and knn_k, got {(self.num_anchors, self.knn_k)}"
            )
        if self.num_rays < 0:
            raise ValueError(f"Expected non-negative num_rays, got {self.num_rays}")
        if (
            self.point_layers <= 0
            or self.dec_layers <= 0
            or self.scene_fusion_layers < 0
        ):
            raise ValueError(
                "Expected positive point_layers/dec_layers and non-negative scene_fusion_layers"
            )
        if self.state_dim <= 0 or self.action_horizon <= 0 or self.action_dim < 10:
            raise ValueError(
                f"Invalid state/action dims: state={self.state_dim}, "
                f"horizon={self.action_horizon}, action={self.action_dim}"
            )
        if self.time_sampling not in ("logit_normal", "uniform", "uniform_stratified"):
            raise ValueError(f"Unsupported time_sampling={self.time_sampling!r}")
        if self.num_t_samples <= 0:
            raise ValueError(
                f"Expected positive num_t_samples, got {self.num_t_samples}"
            )
        if self.loss_balance not in ("element", "subspace"):
            raise ValueError(
                f"Expected loss_balance in ('element', 'subspace'), got {self.loss_balance!r}"
            )
        if self.loss_balance == "subspace" and self.action_dim != 10:
            raise ValueError(
                "loss_balance='subspace' requires action_dim == 10 "
                f"([pos3, rot6, grip1]), got {self.action_dim}"
            )

    @property
    def num_grid_tokens(self) -> int:
        gx, gy, gz = self.grid_out_size
        return gx * gy * gz

    @property
    def num_scene_tokens(self) -> int:
        return self.num_anchors + self.num_grid_tokens + self.num_rays

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["grid_out_size"] = list(self.grid_out_size)
        data["model_type"] = "GeoActionPolicy"
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeoActionConfig:
        """Deserialize configuration from a checkpoint ``config.json`` dict."""
        fields = dict(data)
        model_type = fields.pop("model_type", None)
        if model_type is not None and model_type != "GeoActionPolicy":
            raise ValueError(
                f"Expected model_type='GeoActionPolicy', got {model_type!r}"
            )
        if "grid_out_size" in fields and fields["grid_out_size"] is not None:
            fields["grid_out_size"] = tuple(int(v) for v in fields["grid_out_size"])
        return cls(**fields)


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


class _Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(round(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _SceneFusionBlock(nn.Module):
    """Joint self-attention over pure-3D surface anchors and occupancy-grid tokens."""

    def __init__(
        self, dim: int, heads: int, mlp_ratio: float, *, use_qk_norm: bool = True
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q).to(dtype=v.dtype)
        k = self.k_norm(k).to(dtype=v.dtype)
        has_any = key_valid.any(dim=1, keepdim=True)
        safe_valid = torch.where(has_any, key_valid, torch.ones_like(key_valid))
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=safe_valid[:, None, None, :]
        )
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + self.mlp(self.norm2(x))
        return x * key_valid.unsqueeze(-1).to(dtype=x.dtype)


class _ActionDecoderBlock(nn.Module):
    """AdaLN-Zero action decoder block: bidirectional query SA + pure-3D scene CA."""

    def __init__(
        self, dim: int, heads: int, mlp_ratio: float, *, use_qk_norm: bool = True
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale_shift_table = nn.Parameter(torch.zeros(9, dim))

        self.norm_sa = nn.LayerNorm(dim, elementwise_affine=False)
        self.sa_qkv = nn.Linear(dim, 3 * dim)
        self.sa_q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.sa_k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.sa_proj = nn.Linear(dim, dim)

        self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mem = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, dim)
        self.ca_kv = nn.Linear(dim, 2 * dim)
        self.ca_q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.ca_k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.ca_proj = nn.Linear(dim, dim)

        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = _Mlp(dim, mlp_ratio)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        t_mod: torch.Tensor,
        mem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, d = x.shape
        n_mem = mem.shape[1]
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
        ) = (t_mod + self.scale_shift_table.unsqueeze(0)).unbind(dim=1)

        qkv = self.sa_qkv(_modulate(self.norm_sa(x), shift_sa, scale_sa)).view(
            b, q_len, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.sa_q_norm(q).to(dtype=v.dtype)
        k = self.sa_k_norm(k).to(dtype=v.dtype)
        sa = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, q_len, d)
        )
        x = x + gate_sa.unsqueeze(1) * self.sa_proj(sa)

        q_ca = (
            self.ca_q(_modulate(self.norm_ca(x), shift_ca, scale_ca))
            .view(b, q_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_ca = self.ca_kv(self.norm_mem(mem)).view(
            b, n_mem, 2, self.heads, self.head_dim
        )
        k_ca, v_ca = kv_ca.permute(2, 0, 3, 1, 4).unbind(0)
        q_ca = self.ca_q_norm(q_ca).to(dtype=v_ca.dtype)
        k_ca = self.ca_k_norm(k_ca).to(dtype=v_ca.dtype)
        attn_mask: torch.Tensor | None = None
        if mem_valid is not None:
            has_any = mem_valid.any(dim=1, keepdim=True)
            safe_valid = torch.where(has_any, mem_valid, torch.ones_like(mem_valid))
            attn_mask = safe_valid[:, None, None, :]
        ca = (
            F.scaled_dot_product_attention(q_ca, k_ca, v_ca, attn_mask=attn_mask)
            .transpose(1, 2)
            .reshape(b, q_len, d)
        )
        x = x + gate_ca.unsqueeze(1) * self.ca_proj(ca)

        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            _modulate(self.norm_mlp(x), shift_mlp, scale_mlp)
        )
        return x


class GeoActionPolicy(nn.Module):
    """Pure-3D local surface point-set + occupancy-grid Flow-Matching Action Expert.

    Strictly zero RGB and zero VLM-KV inputs. Context tokens (256 surface anchors + 64
    occupancy-grid tokens) are encoded once and never attend to action or state queries.
    """

    def __init__(self, config: GeoActionConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else GeoActionConfig()
        c = self.config

        self.point_encoder = Local3DPointEncoder(
            dim=c.dim,
            num_anchors=c.num_anchors,
            knn_k=c.knn_k,
            num_layers=c.point_layers,
            heads=c.heads,
            mlp_ratio=c.mlp_ratio,
            use_qk_norm=c.use_qk_norm,
        )
        self.grid_encoder = OccupancyGridEncoder(dim=c.dim, out_grid=c.grid_out_size)
        self.modality_emb = nn.Parameter(torch.randn(2, c.dim) * 0.02)
        if c.num_rays > 0:
            self.ray_encoder: CalibratedRayEncoder | None = CalibratedRayEncoder(
                dim=c.dim
            )
            self.ray_type_emb: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, 1, c.dim)
            )
        else:
            self.ray_encoder = None
            self.ray_type_emb = None
        self.scene_fusion_blocks = nn.ModuleList(
            [
                _SceneFusionBlock(
                    c.dim, c.heads, c.mlp_ratio, use_qk_norm=c.use_qk_norm
                )
                for _ in range(c.scene_fusion_layers)
            ]
        )
        self.scene_norm = nn.LayerNorm(c.dim)

        self.state_proj = nn.Sequential(
            nn.Linear(2 * c.state_dim, c.dim),
            nn.SiLU(),
            nn.Linear(c.dim, c.dim),
        )
        self.state_token_emb = nn.Parameter(torch.randn(1, 1, c.dim) * 0.02)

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
                _ActionDecoderBlock(
                    c.dim, c.heads, c.mlp_ratio, use_qk_norm=c.use_qk_norm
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

    def encode_scene(
        self,
        points: torch.Tensor,
        valid_mask: torch.Tensor,
        occ_grid: torch.Tensor,
        ray_tokens: torch.Tensor | None = None,
        ray_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(S, valid_mask, G[, rays])`` once into pure-3D scene tokens."""
        if (
            self.config.ablate_zero_normal
            or self.config.ablate_zero_unc
            or self.config.ablate_zero_contact_mode
        ):
            if points.ndim != 3 or points.shape[-1] != POINT_FEATURE_DIM:
                raise ValueError(
                    f"Expected points [B, N, {POINT_FEATURE_DIM}], got {tuple(points.shape)}"
                )
            points = points.clone()
            if self.config.ablate_zero_normal:
                points[..., 3:6] = 0.0
            if self.config.ablate_zero_unc:
                points[..., 6:7] = 0.0
            if self.config.ablate_zero_contact_mode:
                points[..., 11] = 0.0
        if self.config.ablate_zero_occ:
            occ_grid = torch.full_like(occ_grid, OCC_UNKNOWN)

        pt_tokens, pt_valid = self.point_encoder(points, valid_mask)
        grid_tokens = self.grid_encoder(occ_grid)
        grid_valid = torch.ones(
            (grid_tokens.shape[0], grid_tokens.shape[1]),
            device=grid_tokens.device,
            dtype=torch.bool,
        )
        pt_tokens = (pt_tokens + self.modality_emb[0]) * pt_valid.unsqueeze(-1).to(
            dtype=pt_tokens.dtype
        )
        grid_tokens = grid_tokens + self.modality_emb[1]

        if self.ray_encoder is not None:
            b = pt_tokens.shape[0]
            if ray_tokens is None:
                ray_tokens_in = torch.zeros(
                    (b, self.config.num_rays, RAY_FEATURE_DIM),
                    device=pt_tokens.device,
                    dtype=torch.float32,
                )
                ray_valid_in = torch.zeros(
                    (b, self.config.num_rays),
                    device=pt_tokens.device,
                    dtype=torch.bool,
                )
            else:
                if ray_tokens.shape[0] != b:
                    raise ValueError(
                        f"Expected ray_tokens batch {b}, got {tuple(ray_tokens.shape)}"
                    )
                ray_tokens_in = ray_tokens
                ray_valid_in = (
                    torch.ones(
                        ray_tokens.shape[:2],
                        device=ray_tokens.device,
                        dtype=torch.bool,
                    )
                    if ray_valid is None
                    else ray_valid
                )
            r_tokens, r_valid = self.ray_encoder(ray_tokens_in, ray_valid_in)
            assert self.ray_type_emb is not None
            r_tokens = (r_tokens + self.ray_type_emb) * r_valid.unsqueeze(-1).to(
                dtype=r_tokens.dtype
            )
            scene = torch.cat((pt_tokens, grid_tokens, r_tokens), dim=1)
            scene_valid = torch.cat((pt_valid, grid_valid, r_valid), dim=1)
        else:
            scene = torch.cat((pt_tokens, grid_tokens), dim=1)
            scene_valid = torch.cat((pt_valid, grid_valid), dim=1)

        for block in self.scene_fusion_blocks:
            scene = block(scene, scene_valid)
        scene = self.scene_norm(scene) * scene_valid.unsqueeze(-1).to(dtype=scene.dtype)
        return scene, scene_valid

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
        state: torch.Tensor,
        *,
        state_mask: torch.Tensor | None = None,
        mem_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict rectified-flow velocity ``[B, H, action_dim]`` from cached pure-3D ``mem``."""
        b, h_len, _ = x_t.shape
        if h_len > self.config.action_horizon:
            raise ValueError(
                f"Expected horizon <= {self.config.action_horizon}, got {h_len}"
            )
        if state.ndim != 2 or state.shape != (b, self.config.state_dim):
            raise ValueError(
                f"Expected state [{b}, {self.config.state_dim}], got {tuple(state.shape)}"
            )
        t_flat = t.reshape(-1)
        if t_flat.numel() == 1 and b > 1:
            t_flat = t_flat.expand(b)
        t_feat = self.time_mlp(
            _sinusoidal_time_embedding(t_flat, _TIME_EMBED_DIM).to(dtype=mem.dtype)
        )
        t_act = F.silu(t_feat)
        t_mod = self.ada_proj(t_act).view(b, 9, self.config.dim)

        state_d = state.to(dtype=mem.dtype)
        if state_mask is None:
            mask_f = torch.ones_like(state_d)
            masked_state = state_d
        else:
            mask_f = state_mask.to(device=state.device, dtype=mem.dtype)
            masked_state = torch.where(mask_f > 0.5, state_d, torch.zeros_like(state_d))
        state_in = torch.cat((masked_state, mask_f), dim=-1)
        state_tok = self.state_proj(state_in).unsqueeze(1) + self.state_token_emb
        act_tok = (
            self.action_in_proj(x_t.to(dtype=mem.dtype))
            + self.action_pos_emb[:, :h_len]
        )
        queries = torch.cat((state_tok, act_tok), dim=1)

        for block in self.decoder_blocks:
            queries = block(queries, mem, t_mod, mem_valid=mem_valid)

        act_out = queries[:, 1:, :]
        final_shift, final_scale = self.final_ada(t_act).chunk(2, dim=-1)
        act_out = _modulate(self.final_norm(act_out), final_shift, final_scale)
        return self.action_out_proj(act_out)

    def compute_loss(
        self,
        points: torch.Tensor,
        valid_mask: torch.Tensor,
        occ_grid: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        *,
        state_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        ray_tokens: torch.Tensor | None = None,
        ray_valid: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute masked Flow-Matching loss with subspace balancing across ``[pos3, rot6, grip1]``."""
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
            noise_f = (
                torch.randn_like(actions, dtype=torch.float32)
                if noise is None
                else noise.to(device=actions.device, dtype=torch.float32)
            )
            t_in = (
                self._sample_times(b, 1, actions.device).squeeze(1)
                if t is None
                else t.to(device=actions.device, dtype=torch.float32).reshape(b)
            )
            t_view = t_in.view(b, 1, 1)
            x_t = (1.0 - t_view) * noise_f + t_view * actions_f
            target_v = actions_f - noise_f

        mem, mem_valid = self.encode_scene(
            points, valid_mask, occ_grid, ray_tokens=ray_tokens, ray_valid=ray_valid
        )
        if k > 1:
            mem_in = (
                mem.unsqueeze(1)
                .expand(-1, k, -1, -1)
                .reshape(b * k, mem.shape[1], mem.shape[2])
            )
            valid_in = (
                mem_valid.unsqueeze(1)
                .expand(-1, k, -1)
                .reshape(b * k, mem_valid.shape[1])
            )
            state_in = (
                state.unsqueeze(1).expand(-1, k, -1).reshape(b * k, state.shape[1])
            )
            smask_in = (
                state_mask.unsqueeze(1)
                .expand(-1, k, -1)
                .reshape(b * k, state_mask.shape[1])
                if state_mask is not None
                else None
            )
        else:
            mem_in, valid_in, state_in, smask_in = mem, mem_valid, state, state_mask

        v_hat = self.decode_velocity(
            x_t, t_in, mem_in, state_in, state_mask=smask_in, mem_valid=valid_in
        )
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
    def predict_action(
        self,
        points: torch.Tensor,
        valid_mask: torch.Tensor,
        occ_grid: torch.Tensor,
        state: torch.Tensor,
        *,
        state_mask: torch.Tensor | None = None,
        ray_tokens: torch.Tensor | None = None,
        ray_valid: torch.Tensor | None = None,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate the learned flow field via ``num_steps`` Euler ODE steps."""
        if num_steps <= 0:
            raise ValueError(f"Expected positive num_steps, got {num_steps}")
        mem, mem_valid = self.encode_scene(
            points, valid_mask, occ_grid, ray_tokens=ray_tokens, ray_valid=ray_valid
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
            v = self.decode_velocity(
                x, t, mem, state, state_mask=state_mask, mem_valid=mem_valid
            ).float()
            x = x + dt * v
        return x

    sample_actions = predict_action

    def forward(
        self,
        points: torch.Tensor,
        valid_mask: torch.Tensor,
        occ_grid: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        *,
        state_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        ray_tokens: torch.Tensor | None = None,
        ray_valid: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | torch.Tensor:
        """Compute flow-matching loss if ``actions`` are provided, else sample actions."""
        if actions is not None:
            return self.compute_loss(
                points,
                valid_mask,
                occ_grid,
                state,
                actions,
                state_mask=state_mask,
                action_mask=action_mask,
                ray_tokens=ray_tokens,
                ray_valid=ray_valid,
                t=t,
                noise=noise,
            )
        return self.predict_action(
            points,
            valid_mask,
            occ_grid,
            state,
            state_mask=state_mask,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            num_steps=num_steps,
            noise=noise,
        )

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str | Path, *, device: str | torch.device = "cpu"
    ) -> GeoActionPolicy:
        """Load ``GeoActionPolicy`` from a saved ``global_step_<N>`` or actor directory."""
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
            raise FileNotFoundError(f"Missing GeoActionPolicy config.json under {root}")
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

        cfg = GeoActionConfig.from_dict(
            json.loads(cfg_path.read_text(encoding="utf-8"))
        )
        model = cls(cfg)
        raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        cleaned = {}
        for key, value in raw_state.items():
            clean_key = key
            changed = True
            while changed:
                changed = False
                for prefix in _WEIGHT_PREFIXES:
                    if clean_key.startswith(prefix):
                        clean_key = clean_key[len(prefix) :]
                        changed = True
            cleaned[clean_key] = value
        model.load_state_dict(cleaned, strict=True)
        return model.to(device)
