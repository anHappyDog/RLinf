# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Matched-data DP3 3D point-cloud baseline (Ze et al. RSS 2024) for RoPE3D-VLA."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from .model import RoPE3DActionDiT, _bounded_rel_vec, _ln_mlp, canonicalize_se2z


@dataclass
class DP3Config:
    """Configuration for ``DP3ActionPolicy``."""

    action_horizon: int = 8
    action_dim: int = 10
    num_t_samples: int = 4
    loss_balance: str = "subspace"
    conditioning_mode: str = "anchor_point"
    num_anchors: int = 2
    points_per_role: int = 1
    num_primitives: int = 8
    use_log_rho: bool = False
    use_dense_mask: bool = False
    local_radius_m: float = 0.0
    bounded_geom: bool = True
    point_dims: tuple[int, ...] = (128, 256, 512)
    point_out_dim: int = 256
    cond_dim: int = 128
    time_dim: int = 256
    down_dims: tuple[int, ...] = (256, 512, 960)
    kernel_size: int = 3
    n_groups: int = 8

    def __post_init__(self) -> None:
        self.point_dims = tuple(int(v) for v in self.point_dims)
        self.down_dims = tuple(int(v) for v in self.down_dims)
        stride = 2 ** max(len(self.down_dims) - 1, 0)
        if min(self.action_horizon, self.action_dim, self.num_t_samples) <= 0:
            raise ValueError("action_horizon, action_dim, num_t_samples must be > 0")
        if self.loss_balance not in ("subspace", "element"):
            raise ValueError(f"Unsupported loss_balance={self.loss_balance!r}")
        if self.conditioning_mode != "anchor_point":
            raise ValueError("DP3Config requires conditioning_mode='anchor_point'")
        if min(self.num_anchors, self.points_per_role, self.num_primitives) <= 0:
            raise ValueError("num_anchors, points_per_role, num_primitives must be > 0")
        if not math.isfinite(self.local_radius_m) or self.local_radius_m < 0.0:
            raise ValueError(f"Invalid local_radius_m={self.local_radius_m!r}")
        bad_dims = not self.point_dims or len(self.down_dims) < 2
        if bad_dims or self.action_horizon % stride:
            raise ValueError("Invalid point_dims/down_dims for action_horizon")
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0 or self.n_groups <= 0:
            raise ValueError("kernel_size must be positive odd and n_groups > 0")
        if any(c % self.n_groups != 0 for c in self.down_dims):
            raise ValueError("All down_dims must be divisible by n_groups")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["point_dims"], d["down_dims"] = list(self.point_dims), list(self.down_dims)
        return {**d, "model_type": "DP3ActionPolicy"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DP3Config:
        """Deserialize configuration from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k != "model_type"})


def _conv_gn(ci: int, co: int, k: int, g: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(ci, co, k, padding=k // 2), nn.GroupNorm(g, co), nn.SiLU()
    )


def _geom_feat(
    v: torch.Tensor,
    bounded: bool,
    mask: torch.Tensor | None = None,
    *,
    with_norm: bool = True,
) -> list[torch.Tensor]:
    if bounded:
        d, lg = _bounded_rel_vec(v)
        return [d, lg] if mask is None else [d * mask, lg * mask]
    nrm = v.norm(dim=-1, keepdim=True)
    lg = torch.log(nrm + 1e-3) * (1.0 if mask is None else mask)
    return [v, nrm, lg] if with_norm else [v, lg]


class FiLMResBlock1D(nn.Module):
    """Residual 1D convolutional block with FiLM scale-and-shift conditioning."""

    def __init__(self, ci: int, co: int, cd: int, k: int = 3, g: int = 8) -> None:
        super().__init__()
        self.c1, self.c2 = _conv_gn(ci, co, k, g), _conv_gn(co, co, k, g)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(cd, 2 * co))
        nn.init.zeros_(self.film[1].weight)
        nn.init.zeros_(self.film[1].bias)
        self.skip: nn.Module = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply FiLM-modulated residual 1D convolutions."""
        s, b = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        return self.c2(self.c1(x) * (1.0 + s) + b) + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """Conditional 1D Conv U-Net action head with FiLM conditioning."""

    def __init__(
        self, da: int, ddims: tuple[int, ...], cd: int, k: int = 3, g: int = 8
    ) -> None:
        super().__init__()
        dims, last = (da, *ddims), len(ddims) - 1
        self.downs = nn.ModuleList(
            nn.ModuleList(
                [
                    FiLMResBlock1D(ci, co, cd, k, g),
                    FiLMResBlock1D(co, co, cd, k, g),
                    nn.Conv1d(co, co, 3, 2, 1) if i < last else nn.Identity(),
                ]
            )
            for i, (ci, co) in enumerate(zip(dims[:-1], dims[1:]))
        )
        mc, c0 = ddims[-1], ddims[0]
        self.mid = nn.ModuleList([FiLMResBlock1D(mc, mc, cd, k, g) for _ in range(2)])
        self.ups = nn.ModuleList(
            nn.ModuleList(
                [
                    nn.ConvTranspose1d(ddims[i + 1], ddims[i], 4, 2, 1),
                    FiLMResBlock1D(2 * ddims[i], ddims[i], cd, k, g),
                    FiLMResBlock1D(ddims[i], ddims[i], cd, k, g),
                ]
            )
            for i in range(last - 1, -1, -1)
        )
        self.out = nn.Sequential(_conv_gn(c0, c0, k, g), nn.Conv1d(c0, da, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Denoise action chunk ``[B, H, D]`` conditioned on ``cond [B, C]``."""
        h, skips = x_t.transpose(1, 2), []
        for i, (r1, r2, ds) in enumerate(self.downs):
            h = r2(r1(h, cond), cond)
            if i < len(self.downs) - 1:
                skips.append(h)
            h = ds(h)
        for blk in self.mid:
            h = blk(h, cond)
        for up, r1, r2 in self.ups:
            h = r2(r1(torch.cat((up(h), skips.pop()), dim=1), cond), cond)
        return self.out(h).transpose(1, 2)


class DP3ActionPolicy(nn.Module):
    """DP3 baseline: PointNet-MaxPool 3D encoder + FiLM 1D Conv U-Net flow head."""

    forward = RoPE3DActionDiT.forward
    compute_loss = RoPE3DActionDiT.compute_loss
    sample_actions = RoPE3DActionDiT.sample_actions

    def __init__(self, config: DP3Config | None = None) -> None:
        super().__init__()
        c = self.config = config or DP3Config()
        act_scale = torch.ones(c.action_dim, dtype=torch.float32)
        act_scale[:3] = 20.0
        self.register_buffer("action_scale", act_scale, persistent=False)
        in_d = (8 if c.bounded_geom else 9) + int(c.use_log_rho) + 5 * c.num_anchors
        in_d += c.num_anchors if c.use_dense_mask else 0
        layers: list[nn.Module] = []
        for d in c.point_dims:
            layers.extend([nn.Linear(in_d, d), nn.LayerNorm(d), nn.SiLU()])
            in_d = d
        self.point_mlp = nn.Sequential(*layers)
        self.point_proj = nn.Sequential(
            nn.Linear(in_d, c.point_out_dim), nn.LayerNorm(c.point_out_dim)
        )
        self.ee_mlp = _ln_mlp(7, c.cond_dim)
        anc_d = (5 if c.bounded_geom else 6) * c.num_anchors * c.points_per_role
        self.anchor_mlp = _ln_mlp(anc_d, c.cond_dim)
        self.prim_emb = nn.Embedding(c.num_primitives, c.cond_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(256, c.time_dim), nn.SiLU(), nn.Linear(c.time_dim, c.time_dim)
        )
        cd = c.time_dim + c.point_out_dim + 3 * c.cond_dim
        self.unet = ConditionalUnet1D(
            c.action_dim, c.down_dims, cd, c.kernel_size, c.n_groups
        )

    def _encode_ctx(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor]:
        c, dev = self.config, obs["p_scene"].device
        b, n = obs["p_scene"].shape[:2]
        nr, kpr = c.num_anchors, c.points_per_role
        ka = nr * kpr
        sv = obs.get("scene_valid", torch.ones((b, n), device=dev, dtype=torch.bool))
        anc_pos = obs["anchor_pos"]
        if anc_pos.shape[1] != ka:
            raise ValueError(f"Bad anchor_pos {tuple(anc_pos.shape)} vs ka={ka}")
        av_def = torch.ones((b, ka), device=dev, dtype=torch.bool)
        anc_val = obs.get("anchor_valid", av_def)
        ps0 = torch.where(sv[..., None], obs["p_scene"], 0.0)
        ns0 = torch.where(sv[..., None], obs["n_scene"], 0.0)
        as0 = torch.where(anc_val[..., None], anc_pos, 0.0)
        p_all, n_all, pe, r6, _ = canonicalize_se2z(
            torch.cat((ps0, as0), 1),
            torch.cat((ns0, torch.zeros_like(as0)), 1),
            obs["p_ee"],
            obs["r_ee"],
            torch.zeros((b, 6), device=dev, dtype=ps0.dtype),
        )
        ps, ns = p_all[:, :n], n_all[:, :n]
        pa_c = torch.where(anc_val[..., None], p_all[:, n:], 0.0)
        av_f = anc_val.to(ps.dtype)
        if c.local_radius_m > 0.0:
            r_lim = float(c.local_radius_m)
            keep = (ps[:, :, None] - pe[:, None]).norm(dim=-1).amin(-1) <= r_lim
            for k in range(ka):
                dk = (ps - pa_c[:, k : k + 1]).norm(dim=-1)
                keep = keep | (anc_val[:, k : k + 1] & (dk <= r_lim))
            sv = sv & keep
        feats = [*_geom_feat(ps, c.bounded_geom), ns]
        if c.use_log_rho:
            feats.append(torch.where(sv[..., None], obs["log_rho"], 0.0))
        feats.append(torch.where(sv[..., None], obs["conf"], 0.0))
        for r in range(nr):
            s0, s1 = r * kpr, (r + 1) * kpr
            if kpr == 1:
                vk = av_f[:, s0 : s0 + 1, None]
                diff = (ps - pa_c[:, s0 : s0 + 1]) * vk
            else:
                vr = anc_val[:, s0:s1]
                vk = vr.any(-1).to(ps.dtype)[:, None, None]
                ds = ps[:, :, None] - pa_c[:, None, s0:s1]
                bi = ds.norm(dim=-1).masked_fill(~vr[:, None], 1e6).argmin(-1)
                idx = bi[:, :, None, None].expand(b, n, 1, 3)
                diff = ds.gather(2, idx).squeeze(2) * vk
            feats.extend(_geom_feat(diff, c.bounded_geom, vk, with_norm=False))
            feats.append(vk.expand(b, n, 1))
        if c.use_dense_mask:
            dm = obs["dense_mask"].to(ps.dtype)
            if dm.shape != (b, n, nr):
                raise ValueError(f"Bad dense_mask {tuple(dm.shape)} vs {(b, n, nr)}")
            feats.append(torch.where(sv[..., None], dm, 0.0))
        h = self.point_mlp(torch.cat(feats, dim=-1))
        mx = h.float().masked_fill(~sv[..., None], -1e9).max(1).values
        pooled = torch.where(sv.any(1, keepdim=True), mx, 0.0).to(h.dtype)
        z_3d = self.point_proj(pooled)
        z_ee = self.ee_mlp(torch.cat((r6, obs["grip"]), -1)).mean(1)
        anc_f = [*_geom_feat(pa_c, c.bounded_geom, av_f[..., None]), av_f[..., None]]
        z_anc = self.anchor_mlp(torch.cat(anc_f, -1).reshape(b, -1))
        p_def = torch.zeros((b,), device=dev, dtype=torch.long)
        z_prim = self.prim_emb(obs.get("primitive_id", p_def).long()).to(z_3d.dtype)
        return (torch.cat((z_3d, z_ee, z_anc, z_prim), -1),)

    def _prepare_decode_static(
        self,
        ctx: tuple[torch.Tensor, ...],
        h: int,
        attn_dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        del h
        empty = torch.empty(
            (ctx[0].shape[0], 0), device=ctx[0].device, dtype=attn_dtype
        )
        return None, empty, empty

    def _decode(
        self,
        ctx: tuple[torch.Tensor, ...],
        x_t: torch.Tensor,
        t: torch.Tensor,
        static: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        del static
        (g_cond,) = ctx
        fr = torch.exp(-math.log(1e4) * torch.arange(128, device=x_t.device) / 128.0)
        ang = t.float()[:, None] * fr[None]
        t_emb = self.time_mlp(torch.cat((ang.cos(), ang.sin()), -1).to(g_cond.dtype))
        return self.unet(x_t.to(g_cond.dtype), torch.cat((t_emb, g_cond), -1))
