# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pure Stage 1 3D contact-surface dynamics: SparseVoxelEncoder + strictly causal variable-H decoder."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import upsample_trilinear_2x
from .schema import DT_S, NUM_EE_PTS, exp_so3


def _attn_dtype(x: torch.Tensor) -> torch.dtype:
    return (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )


class RMSNorm(nn.Module):
    """AMP-safe RMSNorm casting weight to ``x.dtype``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def _mlp(in_dim: int, out_dim: int, hidden: int | None = None) -> nn.Sequential:
    h = out_dim if hidden is None else hidden
    return nn.Sequential(nn.Linear(in_dim, h), nn.GELU(), nn.Linear(h, out_dim))


def _sinusoidal_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Continuous sinusoidal embedding for arbitrary scalar/time tensor ``(...) -> (..., dim)``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    ang = t.float().unsqueeze(-1) * freqs
    emb = torch.cat((ang.sin(), ang.cos()), dim=-1)
    return F.pad(emb, (0, dim - emb.shape[-1])) if emb.shape[-1] < dim else emb


def bounded_rel_vec(vec: torch.Tensor, scale_m: float = 0.05) -> torch.Tensor:
    """Map 3D vector to bounded 4D ``(unit_dir, log1p(norm / scale_m))``."""
    v = vec.float()
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.cat((v / (norm + scale_m), torch.log1p(norm / scale_m)), dim=-1)


class RoPE3D(nn.Module):
    """Continuous multi-scale 3D RoPE spanning 3 mm to 5 m."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        freqs = torch.logspace(
            math.log10(0.003), math.log10(5.0), head_dim // 6, dtype=torch.float32
        )
        self.register_buffer("omega", 1.0 / freqs, persistent=False)

    def cos_sin(
        self, pos: torch.Tensor, mask: torch.Tensor, head_dim: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(pos.device.type, enabled=False):
            ang = (pos.float().unsqueeze(-1) * self.omega.float()).flatten(2)
            half = head_dim // 2
            if half > ang.shape[-1]:
                ang = F.pad(ang, (0, half - ang.shape[-1]))
            ang = ang * mask.unsqueeze(-1).float()
            return ang.cos().to(dtype).unsqueeze(1), ang.sin().to(dtype).unsqueeze(1)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


@dataclass
class Stage1Config:
    """Single canonical pure Stage 1 3D contact-surface dynamics config."""

    dim: int = 512
    heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 4
    readout_layers: int = 2
    mlp_ratio: float = 4.0
    hist_len: int = 4
    horizon: int = 8
    num_ee_pts: int = NUM_EE_PTS
    num_register_tokens: int = 4

    window_size: int = 64
    fine_voxel_size: float = 0.005
    fine_core_half: float = 0.20
    max_fine_voxels: int = 2048
    coarse_grid_size: int = 48
    coarse_half: float = 0.60
    coarse_base_channels: int = 48
    coarse_out_dim: int = 64

    disp_scale: float = 20.0
    huber_beta: float = 0.6
    static_env_weight: float = 0.3
    strain_loss_weight: float = 1.0
    cf_loss_weight: float = 1.0
    bnd_trans_noise_m: float = 0.002
    bnd_rot_noise_deg: float = 0.8
    bnd_sensor_noise_m: float = 0.0005

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stage1Config:
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in valid})


class _ConvBlock3d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoarseUNet3D(nn.Module):
    """48^3 -> 24^3 -> 12^3 -> 48^3 3D U-Net with zero-atomic 2x trilinear upsample."""

    def __init__(self, in_ch: int, base: int, out_ch: int) -> None:
        super().__init__()
        self.d0 = _ConvBlock3d(in_ch, base, stride=1)
        self.d1 = _ConvBlock3d(base, base * 2, stride=2)
        self.d2 = _ConvBlock3d(base * 2, base * 4, stride=2)
        self.u1 = _ConvBlock3d(base * 4 + base * 2, base * 2)
        self.u0 = _ConvBlock3d(base * 2 + base, out_ch)

    def _apply(self, fn: Any) -> CoarseUNet3D:
        super()._apply(fn)
        for p in self.parameters():
            if p.is_cuda and p.ndim == 5:
                p.data = p.data.to(memory_format=torch.channels_last_3d)
        return self

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = grid.to(memory_format=torch.channels_last_3d) if grid.is_cuda else grid
        f0 = self.d0(x)
        f1 = self.d1(f0)
        f2 = self.d2(f1)
        u1 = self.u1(torch.cat((upsample_trilinear_2x(f2), f1), dim=1))
        vol = self.u0(torch.cat((upsample_trilinear_2x(u1), f0), dim=1))
        # FP32 upcast before amax prevents Inductor BF16 tie backward NaN.
        glob = torch.cat(
            (f2.float().mean(dim=(2, 3, 4)), f2.float().amax(dim=(2, 3, 4))), dim=-1
        )
        return vol, glob.to(vol.dtype)


def _sample_coarse_vol(
    vol: torch.Tensor, pts: torch.Tensor, half: float
) -> torch.Tensor:
    norm_p = (pts.float() / half).clamp(-1.0, 1.0)
    # grid_sample expects (z, y, x) order for (D, H, W) matching grid layout (x, y, z) -> flip.
    g = norm_p.flip(-1)[:, None, None, :, :]
    out = F.grid_sample(
        vol.float(), g, mode="bilinear", padding_mode="border", align_corners=False
    )
    return out[:, :, 0, 0, :].transpose(1, 2).to(vol.dtype)


class _WindowBlock(nn.Module):
    """Morton local-window 3D-RoPE self-attention + global register bridge."""

    def __init__(
        self, dim: int, heads: int, win: int, n_reg: int, mlp_ratio: float
    ) -> None:
        super().__init__()
        self.heads, self.hd, self.win, self.n_reg = heads, dim // heads, win, n_reg
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = _mlp(dim, dim, int(dim * mlp_ratio))
        self.reg_norm = RMSNorm(dim)
        self.reg_qkv = nn.Linear(dim, 3 * dim)
        self.reg_proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        reg: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid: torch.Tensor,
        shift: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_tok, dim = x.shape
        if shift:
            half = self.win // 2
            x = torch.roll(x, shifts=-half, dims=1)
            cos = torch.roll(cos, shifts=-half, dims=2)
            sin = torch.roll(sin, shifts=-half, dims=2)
            valid = torch.roll(valid, shifts=-half, dims=1)

        nw = n_tok // self.win
        xw = self.norm1(x).view(bsz * nw, self.win, dim)
        qkv = self.qkv(xw).view(bsz * nw, self.win, 3, self.heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cw = (
            cos.view(bsz, 1, nw, self.win, -1)
            .transpose(1, 2)
            .reshape(bsz * nw, 1, self.win, -1)
        )
        sw = (
            sin.view(bsz, 1, nw, self.win, -1)
            .transpose(1, 2)
            .reshape(bsz * nw, 1, self.win, -1)
        )
        q, k = RoPE3D.apply(q, cw, sw), RoPE3D.apply(k, cw, sw)
        vw = valid.view(bsz * nw, self.win)
        safe_v = vw.clone()
        safe_v[:, 0] = safe_v[:, 0] | (~vw.any(dim=1))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=safe_v[:, None, None, :]
        )
        x = x + self.proj(out.transpose(1, 2).reshape(bsz, n_tok, dim)) * valid[
            ..., None
        ].to(x.dtype)

        if shift:
            x = torch.roll(x, shifts=self.win // 2, dims=1)
            valid = torch.roll(valid, shifts=self.win // 2, dims=1)

        # Register bridge exchanges global context across all windows.
        win_pool = (
            (x * valid[..., None].to(x.dtype)).view(bsz, nw, self.win, dim).mean(dim=2)
        )
        cat = self.reg_norm(torch.cat((reg, win_pool), dim=1))
        rqkv = self.reg_qkv(cat).view(bsz, self.n_reg + nw, 3, self.heads, self.hd)
        rq, rk, rv = [t.transpose(1, 2) for t in rqkv.unbind(dim=2)]
        rout = (
            F.scaled_dot_product_attention(rq, rk, rv)
            .transpose(1, 2)
            .reshape(bsz, self.n_reg + nw, dim)
        )
        rout = self.reg_proj(rout)
        reg = reg + rout[:, : self.n_reg]
        x = x + rout[:, self.n_reg :].repeat_interleave(self.win, dim=1) * valid[
            ..., None
        ].to(x.dtype)
        x = x + self.mlp(self.norm2(x)) * valid[..., None].to(x.dtype)
        return x, reg


class SparseVoxelEncoder(nn.Module):
    """5mm Morton sparse-voxel 3D-RoPE Transformer + 48^3 Coarse 3D U-Net."""

    def __init__(self, cfg: Stage1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.coarse = CoarseUNet3D(
            cfg.hist_len + 1, cfg.coarse_base_channels, cfg.coarse_out_dim
        )
        # Voxel raw feats: [z(1), sub_off(3), nrm(3), occ(hist_len)] + coarse_out_dim.
        in_dim = 7 + cfg.hist_len + cfg.coarse_out_dim
        self.in_mlp = _mlp(in_dim, cfg.dim)
        self.rope = RoPE3D(cfg.dim // cfg.heads)
        self.registers = nn.Parameter(
            torch.randn(1, cfg.num_register_tokens, cfg.dim) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                _WindowBlock(
                    cfg.dim,
                    cfg.heads,
                    cfg.window_size,
                    cfg.num_register_tokens,
                    cfg.mlp_ratio,
                )
                for _ in range(cfg.enc_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.dim)
        self.glob_fuse = _mlp(cfg.dim + 2 * cfg.coarse_base_channels * 4, cfg.dim)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        v_pos = batch["voxel_pos"].float()
        v_feat = batch["voxel_feat"]
        v_val = batch["voxel_valid"].bool()
        c_vol, c_glob = self.coarse(batch["coarse_grid"])
        c_samp = _sample_coarse_vol(c_vol, v_pos, self.cfg.coarse_half)
        w_dt = self.in_mlp[0].weight.dtype
        x = self.in_mlp(torch.cat((v_feat.to(w_dt), c_samp.to(w_dt)), dim=-1)) * v_val[
            ..., None
        ].to(w_dt)
        cos, sin = self.rope.cos_sin(
            v_pos, v_val, self.cfg.dim // self.cfg.heads, _attn_dtype(x)
        )
        reg = self.registers.to(x.dtype).expand(x.shape[0], -1, -1)
        for i, blk in enumerate(self.blocks):
            x, reg = blk(x, reg, cos, sin, v_val, shift=(i % 2 == 1))
        x = self.out_norm(x) * v_val[..., None].to(x.dtype)
        glob = self.glob_fuse(torch.cat((reg.mean(dim=1), c_glob.to(x.dtype)), dim=-1))
        return {
            "scene_tokens": x,
            "scene_pos": v_pos,
            "scene_valid": v_val,
            "coarse_vol": c_vol,
            "global_latent": glob,
        }


class _CrossBlock(nn.Module):
    """3D-RoPE self-attention + cross-attention + MLP block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.n1, self.n2, self.n3 = RMSNorm(dim), RMSNorm(dim), RMSNorm(dim)
        self.sqkv = nn.Linear(dim, 3 * dim)
        self.sproj = nn.Linear(dim, dim)
        self.cq = nn.Linear(dim, dim)
        self.ckv = nn.Linear(dim, 2 * dim)
        self.cproj = nn.Linear(dim, dim)
        self.mlp = _mlp(dim, dim, int(dim * mlp_ratio))

    def project_kv(
        self, mem: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m_len, _ = mem.shape
        kv = self.ckv(mem).view(bsz, m_len, 2, self.heads, self.hd)
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        return RoPE3D.apply(k, cos, sin), v

    def forward(
        self,
        q: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        q_mask: torch.Tensor,
        mk: torch.Tensor,
        mv: torch.Tensor,
        m_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, nq, dim = q.shape
        qkv = self.sqkv(self.n1(q)).view(bsz, nq, 3, self.heads, self.hd)
        sq, sk, sv = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        sq, sk = RoPE3D.apply(sq, q_cos, q_sin), RoPE3D.apply(sk, q_cos, q_sin)
        so = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=q_mask)
        q = q + self.sproj(so.transpose(1, 2).reshape(bsz, nq, dim))

        cq = self.cq(self.n2(q)).view(bsz, nq, self.heads, self.hd).transpose(1, 2)
        cq = RoPE3D.apply(cq, q_cos, q_sin)
        co = F.scaled_dot_product_attention(cq, mk, mv, attn_mask=m_mask)
        q = q + self.cproj(co.transpose(1, 2).reshape(bsz, nq, dim))
        return q + self.mlp(self.n3(q))


class _CausalStepBlock(nn.Module):
    """Strictly causal variable-horizon readout block (temporal self-attn + causal boundary cross-attn)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.nt, self.nb, self.nm = RMSNorm(dim), RMSNorm(dim), RMSNorm(dim)
        self.tqkv = nn.Linear(dim, 3 * dim)
        self.tproj = nn.Linear(dim, dim)
        self.bq = nn.Linear(dim, dim)
        self.bkv = nn.Linear(dim, 2 * dim)
        self.bproj = nn.Linear(dim, dim)
        self.mlp = _mlp(dim, dim, int(dim * mlp_ratio))

    def forward(
        self,
        x: torch.Tensor,  # [B, Q, H, D]
        q_cos: torch.Tensor,  # [B, 1, H*Q, hd//2]
        q_sin: torch.Tensor,
        b_tok: torch.Tensor,  # [B, (H+1)*P, D]
        b_cos: torch.Tensor,
        b_sin: torch.Tensor,
        causal_mask: torch.Tensor,  # [B, 1, H*Q, (H+1)*P]
    ) -> torch.Tensor:
        bsz, nq, hor, dim = x.shape
        # 1) Causal temporal self-attention per query across steps 1..H.
        xt = self.nt(x).reshape(bsz * nq, hor, dim)
        qkv = self.tqkv(xt).view(bsz * nq, hor, 3, self.heads, self.hd)
        tq, tk, tv = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        to = F.scaled_dot_product_attention(tq, tk, tv, is_causal=True)
        x = x + self.tproj(to.transpose(1, 2).reshape(bsz, nq, hor, dim))

        # 2) Strictly causal 3D-RoPE boundary cross-attention: step h attends ONLY to B_{0..h}.
        xf = self.nb(x).transpose(1, 2).reshape(bsz, hor * nq, dim)
        bq = self.bq(xf).view(bsz, hor * nq, self.heads, self.hd).transpose(1, 2)
        bq = RoPE3D.apply(bq, q_cos, q_sin)
        bkv = self.bkv(b_tok).view(bsz, b_tok.shape[1], 2, self.heads, self.hd)
        bk, bv = [t.transpose(1, 2) for t in bkv.unbind(dim=2)]
        bk = RoPE3D.apply(bk, b_cos, b_sin)
        bo = F.scaled_dot_product_attention(bq, bk, bv, attn_mask=causal_mask)
        bo = self.bproj(bo.transpose(1, 2).reshape(bsz, hor, nq, dim)).transpose(1, 2)
        x = x + bo
        return x + self.mlp(self.nm(x))


class CausalDynamicsDecoder(nn.Module):
    """Two-stage decoder: t=0 scene-spatial base + strictly causal variable-horizon readout."""

    def __init__(self, cfg: Stage1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.rope = RoPE3D(cfg.dim // cfg.heads)
        self.q_in = _mlp(4 + cfg.coarse_out_dim, cfg.dim)
        self.b_in = _mlp(12, cfg.dim)
        self.b_time = _mlp(cfg.dim, cfg.dim)
        self.q_time = _mlp(cfg.dim, cfg.dim)
        self.base_norm = RMSNorm(cfg.dim)
        self.b_norm = RMSNorm(cfg.dim)
        self.base_blocks = nn.ModuleList(
            [
                _CrossBlock(cfg.dim, cfg.heads, cfg.mlp_ratio)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.step_blocks = nn.ModuleList(
            [
                _CausalStepBlock(cfg.dim, cfg.heads, cfg.mlp_ratio)
                for _ in range(cfg.readout_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.dim)
        self.disp_head = _mlp(cfg.dim, 3, hidden=cfg.dim)

    def encode_base_queries(
        self,
        scene_mem: dict[str, torch.Tensor],
        q_pts: torch.Tensor,
        q_nrm: torch.Tensor,
        q_val: torch.Tensor,
        b0_pts: torch.Tensor,
        b0_nrm: torch.Tensor,
        b0_rad: torch.Tensor,
        b0_val: torch.Tensor,
    ) -> torch.Tensor:
        """Stage A: encode t=0 spatial queries against ``scene_mem + B_0`` (independent of ``H``)."""
        cfg = self.cfg
        dev = q_pts.device
        qv = q_val.bool()
        qp = torch.where(qv[..., None], q_pts.float(), 0.0)
        qn = torch.where(qv[..., None], q_nrm.float(), 0.0)
        c_feat = _sample_coarse_vol(scene_mem["coarse_vol"], qp, cfg.coarse_half)
        w_dt = self.q_in[0].weight.dtype
        q_tok = self.q_in(
            torch.cat((qp[..., 2:3].to(w_dt), qn.to(w_dt), c_feat.to(w_dt)), dim=-1)
        )
        q_tok = q_tok * qv[..., None].to(q_tok.dtype)

        # Build t=0 boundary tokens B_0 (delta=0 at t=0).
        zeros = torch.zeros_like(b0_pts.float())
        b0_f = torch.cat(
            (
                zeros,
                bounded_rel_vec(zeros, 0.05),
                b0_nrm.float(),
                b0_rad.float().unsqueeze(-1),
                b0_val.float().unsqueeze(-1),
            ),
            dim=-1,
        )
        b0_tok = self.b_in(b0_f.to(w_dt)) * b0_val.bool()[..., None].to(w_dt)

        mem = torch.cat(
            (scene_mem["scene_tokens"], scene_mem["global_latent"][:, None], b0_tok),
            dim=1,
        )
        m_pos = torch.cat(
            (
                scene_mem["scene_pos"],
                torch.zeros_like(b0_pts[:, :1]),
                torch.where(b0_val.bool()[..., None], b0_pts.float(), 0.0),
            ),
            dim=1,
        )
        m_val = torch.cat(
            (
                scene_mem["scene_valid"],
                torch.ones((q_pts.shape[0], 1), device=dev, dtype=torch.bool),
                b0_val.bool(),
            ),
            dim=1,
        )
        ad = _attn_dtype(q_tok)
        hd = cfg.dim // cfg.heads
        q_cos, q_sin = self.rope.cos_sin(qp, qv, hd, ad)
        m_cos, m_sin = self.rope.cos_sin(m_pos, m_val, hd, ad)
        q_safe = qv.clone()
        q_safe[:, 0] = q_safe[:, 0] | (~qv.any(dim=1))
        q_mask, m_mask = q_safe[:, None, None, :], m_val[:, None, None, :]
        for blk in self.base_blocks:
            mk, mv = blk.project_kv(mem, m_cos, m_sin)
            q_tok = blk(q_tok, q_cos, q_sin, q_mask, mk, mv, m_mask)
        return self.base_norm(q_tok) * qv[..., None].to(q_tok.dtype)

    def readout_horizon(
        self,
        h_q: torch.Tensor,  # [B, Q, D]
        q_pts: torch.Tensor,
        q_val: torch.Tensor,
        b0_pts: torch.Tensor,
        b0_nrm: torch.Tensor,
        b0_rad: torch.Tensor,
        b0_val: torch.Tensor,
        bf_pts: torch.Tensor,  # [B, H, P, 3]
        bf_nrm: torch.Tensor,
        bf_rad: torch.Tensor,
        bf_val: torch.Tensor,
        dt_s: torch.Tensor,  # [B]
    ) -> torch.Tensor:
        """Stage B: strictly causal variable-horizon readout for arbitrary ``H >= 1``."""
        cfg = self.cfg
        bsz, hor, n_p, _ = bf_pts.shape
        nq = q_pts.shape[1]
        dev = q_pts.device
        qv = q_val.bool()
        qp = torch.where(qv[..., None], q_pts.float(), 0.0)

        with torch.amp.autocast(dev.type, enabled=False):
            p0 = torch.where(b0_val.bool()[..., None], b0_pts.float(), 0.0)
            all_p = torch.cat((p0[:, None], bf_pts.float()), dim=1)
            all_n = torch.cat((b0_nrm.float()[:, None], bf_nrm.float()), dim=1)
            all_r = torch.cat((b0_rad.float()[:, None], bf_rad.float()), dim=1)
            all_v = torch.cat((b0_val.bool()[:, None], bf_val.bool()), dim=1)
            delta = torch.where(all_v[..., None], all_p - p0[:, None], 0.0)
            b_feat = torch.cat(
                (
                    delta,
                    bounded_rel_vec(delta, 0.05),
                    torch.where(all_v[..., None], all_n, 0.0),
                    torch.where(all_v, all_r, 0.0).unsqueeze(-1),
                    all_v.float().unsqueeze(-1),
                ),
                dim=-1,
            )
            t_steps = (
                torch.arange(hor + 1, device=dev, dtype=torch.float32)[None, :]
                * dt_s.float()[:, None]
            )
            t_emb_all = _sinusoidal_embed(t_steps * 10.0, cfg.dim)

        w_dt = self.b_in[0].weight.dtype
        b_tok = self.b_norm(
            self.b_in(b_feat.to(w_dt)) + self.b_time(t_emb_all.to(w_dt))[:, :, None, :]
        )
        b_tok = (b_tok * all_v[..., None].to(w_dt)).reshape(
            bsz, (hor + 1) * n_p, cfg.dim
        )
        b_pos = torch.where(all_v[..., None], all_p, 0.0).reshape(
            bsz, (hor + 1) * n_p, 3
        )
        b_val = all_v.reshape(bsz, (hor + 1) * n_p)

        x = h_q[:, :, None, :] + self.q_time(t_emb_all[:, 1:].to(w_dt))[:, None, :, :]
        x = x * qv[:, :, None, None].to(x.dtype)

        ad = _attn_dtype(x)
        hd = cfg.dim // cfg.heads
        qp_rep = qp[:, None, :, :].expand(bsz, hor, nq, 3).reshape(bsz, hor * nq, 3)
        qv_rep = qv[:, None, :].expand(bsz, hor, nq).reshape(bsz, hor * nq)
        q_cos, q_sin = self.rope.cos_sin(qp_rep, qv_rep, hd, ad)
        b_cos, b_sin = self.rope.cos_sin(b_pos, b_val, hd, ad)

        # Strict causal mask: query at step h in {1..H} attends ONLY to boundary steps 0..h.
        q_step = torch.arange(1, hor + 1, device=dev).repeat_interleave(nq)
        b_step = torch.arange(0, hor + 1, device=dev).repeat_interleave(n_p)
        causal_step = q_step[:, None] >= b_step[None, :]  # [H*Q, (H+1)*P]
        causal_mask = causal_step[None, None, :, :] & b_val[:, None, None, :]
        # Guard against all-False rows (passive episodes with no boundary points).
        has_any = causal_mask.any(dim=-1, keepdim=True)
        causal_mask = causal_mask.clone()
        causal_mask[..., 0:1] = causal_mask[..., 0:1] | (~has_any)

        for blk in self.step_blocks:
            x = blk(x, q_cos, q_sin, b_tok, b_cos, b_sin, causal_mask)
        h_out = self.out_norm(x) * qv[:, :, None, None].to(x.dtype)
        return (self.disp_head(h_out).float() / cfg.disp_scale) * qv.float()[
            :, :, None, None
        ]


class Stage1Dynamics(nn.Module):
    """Pure Stage 1 3D contact-surface dynamics (zero motor/controller/CFM/H=4 baggage)."""

    def __init__(self, cfg: Stage1Config) -> None:
        super().__init__()
        self.config = cfg
        self.encoder = SparseVoxelEncoder(cfg)
        self.decoder = CausalDynamicsDecoder(cfg)

    def encode_scene(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.encoder(batch)

    def perturb_boundary(
        self,
        pts: torch.Tensor,
        nrm: torch.Tensor,
        val: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply symmetric coherent per-frame SE(3) jitter + tiny sensor noise (preserves clearances)."""
        cfg = self.config
        dev = pts.device
        with torch.amp.autocast(dev.type, enabled=False):
            p = pts.float()
            n = nrm.float()
            v = val.bool()
            vf = v.float().unsqueeze(-1)
            ctr = (p * vf).sum(dim=2, keepdim=True) / vf.sum(
                dim=2, keepdim=True
            ).clamp_min(1.0)
            bsz, hor = p.shape[:2]
            rot_rad = math.radians(cfg.bnd_rot_noise_deg)
            omega = (
                torch.randn((bsz, hor, 3), device=dev, generator=generator) * rot_rad
            )
            rot = exp_so3(omega)
            trans = (
                torch.randn((bsz, hor, 1, 3), device=dev, generator=generator)
                * cfg.bnd_trans_noise_m
            )
            sens = (
                torch.randn(p.shape, device=dev, generator=generator)
                * cfg.bnd_sensor_noise_m
            )
            p_out = torch.einsum("bhij,bhpj->bhpi", rot, p - ctr) + ctr + trans + sens
            n_out = F.normalize(
                torch.einsum("bhij,bhpj->bhpi", rot, n), dim=-1, eps=1e-6
            )
            return torch.where(v[..., None], p_out, 0.0), torch.where(
                v[..., None], n_out, 0.0
            )

    def _dt_tensor(
        self, batch: dict[str, Any], bsz: int, dev: torch.device
    ) -> torch.Tensor:
        if "dt_s" not in batch:
            return torch.full((bsz,), DT_S, device=dev, dtype=torch.float32)
        t = torch.as_tensor(batch["dt_s"], device=dev, dtype=torch.float32).reshape(-1)
        return t.expand(bsz) if t.numel() == 1 else t.reshape(bsz)

    def _to_world(
        self, disp_local: torch.Tensor, batch: dict[str, Any]
    ) -> torch.Tensor:
        if "frame_yaw" not in batch:
            return disp_local
        yaw = batch["frame_yaw"].to(device=disp_local.device, dtype=torch.float32)
        c, s = torch.cos(yaw), torch.sin(yaw)
        while c.ndim < disp_local.ndim - 1:
            c, s = c.unsqueeze(-1), s.unsqueeze(-1)
        dx, dy, dz = disp_local.float().unbind(dim=-1)
        return torch.stack((c * dx - s * dy, s * dx + c * dy, dz), dim=-1)

    def forward(
        self,
        batch: dict[str, Any],
        *,
        scene_mem: dict[str, torch.Tensor] | None = None,
        bnd_override: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
        apply_bnd_noise: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        if scene_mem is None:
            scene_mem = self.encode_scene(batch)
        q_pts = batch["query_pts"].float()
        q_nrm = batch["query_normals"].float()
        q_val = batch["query_valid"].bool()
        b0_p, b0_n = batch["ee_pts_obs"].float(), batch["ee_normals_obs"].float()
        b0_r, b0_v = batch["ee_radii_obs"].float(), batch["ee_valid_obs"].bool()
        if bnd_override is not None:
            bf_p, bf_n, bf_r, bf_v = bnd_override
        else:
            bf_p, bf_n = (
                batch["ee_pts_obs_future"].float(),
                batch["ee_normals_obs_future"].float(),
            )
            bf_r, bf_v = (
                batch["ee_radii_obs_future"].float(),
                batch["ee_valid_obs_future"].bool(),
            )
        do_noise = self.training if apply_bnd_noise is None else apply_bnd_noise
        if do_noise and (
            self.config.bnd_trans_noise_m > 0.0 or self.config.bnd_rot_noise_deg > 0.0
        ):
            bf_p, bf_n = self.perturb_boundary(bf_p, bf_n, bf_v, generator=generator)

        h_q = self.decoder.encode_base_queries(
            scene_mem, q_pts, q_nrm, q_val, b0_p, b0_n, b0_r, b0_v
        )
        dt_s = self._dt_tensor(batch, q_pts.shape[0], q_pts.device)
        pred_disp = self.decoder.readout_horizon(
            h_q, q_pts, q_val, b0_p, b0_n, b0_r, b0_v, bf_p, bf_n, bf_r, bf_v, dt_s
        )
        return {
            "pred_disp": pred_disp,
            "pred_disp_world": self._to_world(pred_disp, batch),
            "scene_mem": scene_mem,
            "h_q": h_q,
        }

    def evaluate_candidates(
        self,
        scene_mem: dict[str, torch.Tensor],
        batch: dict[str, Any],
        cand_pts: torch.Tensor,  # [B, C, H, P, 3]
        cand_nrm: torch.Tensor,
        cand_rad: torch.Tensor,
        cand_val: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Batch-evaluate ``C`` candidate trajectories reusing ``scene_mem`` AND Stage-A ``h_q``."""
        bsz, n_c, hor, n_p, _ = cand_pts.shape
        q_pts, q_nrm, q_val = (
            batch["query_pts"].float(),
            batch["query_normals"].float(),
            batch["query_valid"].bool(),
        )
        b0_p, b0_n = batch["ee_pts_obs"].float(), batch["ee_normals_obs"].float()
        b0_r, b0_v = batch["ee_radii_obs"].float(), batch["ee_valid_obs"].bool()
        h_q = self.decoder.encode_base_queries(
            scene_mem, q_pts, q_nrm, q_val, b0_p, b0_n, b0_r, b0_v
        )

        def _rep(t: torch.Tensor) -> torch.Tensor:
            return t.repeat_interleave(n_c, dim=0)

        dt_bc = _rep(self._dt_tensor(batch, bsz, q_pts.device))
        pred_bc = self.decoder.readout_horizon(
            _rep(h_q),
            _rep(q_pts),
            _rep(q_val),
            _rep(b0_p),
            _rep(b0_n),
            _rep(b0_r),
            _rep(b0_v),
            cand_pts.reshape(bsz * n_c, hor, n_p, 3),
            cand_nrm.reshape(bsz * n_c, hor, n_p, 3),
            cand_rad.reshape(bsz * n_c, hor, n_p),
            cand_val.reshape(bsz * n_c, hor, n_p),
            dt_bc,
        )
        pred = pred_bc.view(bsz, n_c, q_pts.shape[1], hor, 3)
        return {"pred_disp": pred, "pred_disp_world": self._to_world(pred, batch)}

    def _flow_and_strain(
        self,
        pred_disp: torch.Tensor,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        dev = pred_disp.device
        with torch.amp.autocast(dev.type, enabled=False):
            q_pts = batch["query_pts"].float()
            q_val = batch["query_valid"].bool()
            q_sup = batch.get("query_sup_mask", q_val).bool()
            fut_val = batch["query_valid_future"].bool()
            sup = q_val[:, :, None] & q_sup[:, :, None] & fut_val
            gt_disp = torch.where(
                sup[..., None],
                batch["query_pts_future"].float() - q_pts[:, :, None, :],
                0.0,
            )
            gt_norm = gt_disp.norm(dim=-1)
            w = 1.0 + 3.0 * (gt_norm / 0.03).clamp(0.0, 1.0)
            if "query_obj_id" in batch:
                is_env = (batch["query_obj_id"].long() == 0)[:, :, None]
                w = torch.where(is_env, torch.full_like(w, cfg.static_env_weight), w)
            w = w * sup.float()
            elem = F.smooth_l1_loss(
                pred_disp.float() * cfg.disp_scale,
                gt_disp * cfg.disp_scale,
                beta=cfg.huber_beta,
                reduction="none",
            ).mean(dim=-1)
            loss_flow = (elem * w).sum() / w.sum().clamp_min(1.0)

            loss_strain = torch.zeros((), device=dev, dtype=torch.float32)
            if cfg.strain_loss_weight > 0.0 and "query_obj_id" in batch:
                lid = batch.get("query_link_id", batch["query_obj_id"]).long()
                nq = q_pts.shape[1]
                same = (lid[:, :, None] == lid[:, None, :]) & (lid[:, :, None] >= 1)
                triu = torch.triu(
                    torch.ones((nq, nq), device=dev, dtype=torch.bool), diagonal=1
                )
                p0 = torch.where(q_val[..., None], q_pts, 0.0)
                d0 = (p0[:, :, None, :] - p0[:, None, :, :]).norm(dim=-1)
                pm = same & triu.unsqueeze(0) & (d0 > 1e-3)
                pf = (p0[:, :, None, :] + pred_disp.float()).permute(0, 2, 1, 3)
                dp = (pf[:, :, :, None, :] - pf[:, :, None, :, :]).norm(dim=-1)
                sh = sup.permute(0, 2, 1)
                vp = (pm[:, None, :, :] & sh[:, :, :, None] & sh[:, :, None, :]).float()
                rel = (dp - d0[:, None, :, :]) / d0[:, None, :, :].clamp_min(1e-3)
                es = F.smooth_l1_loss(
                    rel, torch.zeros_like(rel), beta=0.02, reduction="none"
                )
                loss_strain = (es * vp).sum() / vp.sum().clamp_min(1.0)
            return loss_flow, loss_strain, elem, w

    def compute_loss(
        self, batch: dict[str, Any], *, generator: torch.Generator | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        out = self.forward(batch, generator=generator)
        loss_flow, loss_strain, elem, w = self._flow_and_strain(out["pred_disp"], batch)
        dev = loss_flow.device
        bsz = batch["query_pts"].shape[0]
        raw_real = batch.get("is_real_obs")
        real_b = (
            torch.as_tensor(raw_real, device=dev, dtype=torch.bool).reshape(bsz)
            if raw_real is not None
            else torch.zeros((bsz,), device=dev, dtype=torch.bool)
        )
        with torch.amp.autocast(dev.type, enabled=False):
            w_sim = w * (~real_b)[:, None, None].float()
            w_real = w * real_b[:, None, None].float()
            loss_sim = (elem * w_sim).sum() / w_sim.sum().clamp_min(1.0)
            loss_real = (elem * w_real).sum() / w_real.sum().clamp_min(1.0)
            total = loss_flow + self.config.strain_loss_weight * loss_strain
        losses = {
            "loss": total,
            "loss_flow": loss_flow,
            "loss_strain": loss_strain,
            "loss_flow_sim": loss_sim.detach(),
            "loss_flow_real": loss_real.detach(),
            "real_frac": real_b.float().mean().detach(),
        }
        return losses, out

    def compute_paired_cf_loss(
        self,
        batch_a: dict[str, Any],
        batch_b: dict[str, Any],
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode scene & Stage-A queries ONCE, decode both counterfactual branches, supervise diff."""
        cfg = self.config
        scene_mem = self.encode_scene(batch_a)
        q_pts, q_nrm, q_val = (
            batch_a["query_pts"].float(),
            batch_a["query_normals"].float(),
            batch_a["query_valid"].bool(),
        )
        b0_p, b0_n = batch_a["ee_pts_obs"].float(), batch_a["ee_normals_obs"].float()
        b0_r, b0_v = batch_a["ee_radii_obs"].float(), batch_a["ee_valid_obs"].bool()
        h_q = self.decoder.encode_base_queries(
            scene_mem, q_pts, q_nrm, q_val, b0_p, b0_n, b0_r, b0_v
        )
        dt_s = self._dt_tensor(batch_a, q_pts.shape[0], q_pts.device)

        def _dec(b: dict[str, Any]) -> torch.Tensor:
            fp, fn = b["ee_pts_obs_future"].float(), b["ee_normals_obs_future"].float()
            fr, fv = b["ee_radii_obs_future"].float(), b["ee_valid_obs_future"].bool()
            if self.training:
                fp, fn = self.perturb_boundary(fp, fn, fv, generator=generator)
            return self.decoder.readout_horizon(
                h_q, q_pts, q_val, b0_p, b0_n, b0_r, b0_v, fp, fn, fr, fv, dt_s
            )

        pred_a, pred_b = _dec(batch_a), _dec(batch_b)
        lf_a, ls_a, _, _ = self._flow_and_strain(pred_a, batch_a)
        lf_b, ls_b, _, _ = self._flow_and_strain(pred_b, batch_b)

        with torch.amp.autocast(pred_a.device.type, enabled=False):
            dyn = (batch_a["query_obj_id"].long() >= 1)[:, :, None]
            m = (
                q_val[:, :, None]
                & dyn
                & batch_a["query_valid_future"].bool()
                & batch_b["query_valid_future"].bool()
            )
            gt_a = batch_a["query_pts_future"].float() - q_pts[:, :, None, :]
            gt_b = batch_b["query_pts_future"].float() - q_pts[:, :, None, :]
            pred_diff = pred_b.float() - pred_a.float()
            gt_diff = gt_b - gt_a
            elem_cf = F.smooth_l1_loss(
                pred_diff * cfg.disp_scale,
                gt_diff * cfg.disp_scale,
                beta=cfg.huber_beta,
                reduction="none",
            ).mean(dim=-1)
            mf = m.float()
            loss_cf = (elem_cf * mf).sum() / mf.sum().clamp_min(1.0)
            p_n = (pred_diff.norm(dim=-1) * mf).sum() / mf.sum().clamp_min(1.0)
            g_n = (gt_diff.norm(dim=-1) * mf).sum() / mf.sum().clamp_min(1.0)
            cf_amp = p_n / (g_n + 1e-4)
            total = (
                0.5 * (lf_a + lf_b)
                + cfg.cf_loss_weight * loss_cf
                + 0.5 * cfg.strain_loss_weight * (ls_a + ls_b)
            )
        return {
            "loss": total,
            "loss_cf": loss_cf,
            "loss_flow_cf": (0.5 * (lf_a + lf_b)).detach(),
            "cf_amp_ratio": cf_amp.detach(),
        }
