# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Trainable Stage 2: embodiment-agnostic ExecutionAdapter (2A) + physics-aligned CFM policy (2B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fk import ee_local_delta_pose6d_to_boundary
from .model import RMSNorm, Stage1Dynamics, _mlp, _sinusoidal_embed
from .schema import EE_MODE_PARALLEL_JAW, quat_wxyz_to_rotmat_torch

STAGE2_ARMS: tuple[str, ...] = ("B0", "B1", "B2", "B3")
STAGE2_ARCHS: tuple[str, ...] = ("dit", "dp3")


@dataclass
class Stage2Config:
    """Single canonical trainable Stage 2 config (cross-arch DiT/DP3, 4 controlled arms)."""

    action_dim: int = 10
    horizon: int = 8
    hist_len: int = 4
    dim: int = 256
    heads: int = 4
    layers: int = 4
    arch: str = "dit"
    arm: str = "B2"
    stage1_dim: int = 640
    voxel_feat_dim: int = 11
    goal_anchor_radius_m: float = 0.04
    patch_min_z_m: float = 0.008
    phys_loss_weight: float = 0.08
    feas_loss_weight: float = 0.05
    phys_tau_min: float = 0.85
    table_z_floor_m: float = -0.005
    dpos_scale_m: float = 0.03
    grip_scale_m: float = 0.10
    num_queries: int = 64
    ee_mode: str = EE_MODE_PARALLEL_JAW

    def __post_init__(self) -> None:
        if self.arch not in STAGE2_ARCHS:
            raise ValueError(f"Unsupported arch={self.arch!r}; expected {STAGE2_ARCHS}")
        if self.arm not in STAGE2_ARMS:
            raise ValueError(f"Unsupported arm={self.arm!r}; expected {STAGE2_ARMS}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stage2Config:
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in valid})


def normalize_action(
    act: torch.Tensor, dpos_scale_m: float = 0.03, grip_scale_m: float = 0.10
) -> torch.Tensor:
    """Map physical ``[..., 10]`` ``(dpos3, rot6d, grip_w)`` into O(1) training scale."""
    return torch.cat(
        (
            act[..., :3] / float(dpos_scale_m),
            act[..., 3:9],
            (act[..., 9:10] / float(grip_scale_m)) * 2.0 - 1.0,
        ),
        dim=-1,
    )


def unnormalize_action(
    act_n: torch.Tensor, dpos_scale_m: float = 0.03, grip_scale_m: float = 0.10
) -> torch.Tensor:
    """Map normalized ``[..., 10]`` back to physical ``(dpos3_m, rot6d, grip_w_m)``."""
    return torch.cat(
        (
            act_n[..., :3] * float(dpos_scale_m),
            act_n[..., 3:9],
            ((act_n[..., 9:10] + 1.0) * 0.5 * float(grip_scale_m)).clamp(
                0.0, float(grip_scale_m)
            ),
        ),
        dim=-1,
    )


def pose_seq_to_action_chunk(
    ee_pose_cur: torch.Tensor,
    ee_pose_cmd_fut: torch.Tensor,
    grip_cmd_fut: torch.Tensor,
) -> torch.Tensor:
    """Convert ``(cur_pose [...,7], fut_cmd [...,H,7], grip_cmd [...,H])`` to SE(3)-invariant ``[...,H,10]``."""
    p_prev = ee_pose_cur[..., :3].float()
    r_prev = quat_wxyz_to_rotmat_torch(ee_pose_cur[..., 3:7])
    hor = ee_pose_cmd_fut.shape[-2]
    chunks: list[torch.Tensor] = []
    for h in range(hor):
        p_tgt = ee_pose_cmd_fut[..., h, :3].float()
        r_tgt = quat_wxyz_to_rotmat_torch(ee_pose_cmd_fut[..., h, 3:7])
        dpos = torch.einsum("...ji,...j->...i", r_prev, p_tgt - p_prev)
        drot = torch.matmul(r_prev.transpose(-1, -2), r_tgt)
        rot6 = torch.cat((drot[..., :, 0], drot[..., :, 1]), dim=-1)
        chunks.append(
            torch.cat((dpos, rot6, grip_cmd_fut[..., h : h + 1].float()), dim=-1)
        )
        p_prev, r_prev = p_tgt, r_tgt
    return torch.stack(chunks, dim=-2)


def soft_patch_weights(
    pts: torch.Tensor,
    valid: torch.Tensor,
    anchor: torch.Tensor,
    radius_m: float = 0.04,
    min_z_m: float | None = None,
) -> torch.Tensor:
    """Pure geometric soft Gaussian weights ``[B, N]`` around ``anchor`` (zero ``obj_id``)."""
    p = pts.float()
    d2 = (p - anchor.float()[:, None, :]).pow(2).sum(dim=-1)
    v = valid.bool()
    if min_z_m is not None:
        v_hi = v & (p[..., 2] > float(min_z_m))
        v = torch.where(v_hi.any(dim=-1, keepdim=True), v_hi, v)
    logits = torch.where(v, -0.5 * d2 / (float(radius_m) ** 2), -1e9)
    return torch.softmax(logits, dim=-1) * v.any(dim=-1, keepdim=True).float()


def _surface_clearance(
    pts: torch.Tensor,  # [B, H, P, 3]
    vox_pos: torch.Tensor,  # [B, V, 3]
    vox_valid: torch.Tensor,  # [B, V]
    max_v: int = 256,
) -> torch.Tensor:
    """Compute normalized nearest-surface clearance ``[B, H, P, 1]`` in ``[0, 1]``."""
    bsz, hor, n_p, _ = pts.shape
    stride = max(1, vox_pos.shape[1] // max_v)
    vp = vox_pos[:, ::stride].float()
    vv = vox_valid[:, ::stride].bool()
    d = torch.cdist(pts.float().reshape(bsz, hor * n_p, 3), vp)
    d = torch.where(vv[:, None, :], d, torch.full_like(d, 0.15))
    d_min = d.amin(dim=-1).clamp(0.0, 0.15) / 0.15
    return d_min.view(bsz, hor, n_p, 1)


class ExecutionAdapter(nn.Module):
    """Module 2A: embodiment-agnostic differentiable residual adapter ``B_fk -> B_exec``."""

    def __init__(self, hist_len: int = 4, dim: int = 128) -> None:
        super().__init__()
        self.hist_len = hist_len
        self.dim = dim
        self.hist_enc = _mlp(hist_len * 6, dim, hidden=dim)
        self.step_in = _mlp(7 + 2 * dim, dim, hidden=dim)
        self.tconv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=0)
        self.tconv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=0)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.out_head = nn.Linear(dim, 3)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        ee_obs_hist: torch.Tensor,  # [B, L, P, 3]
        ee_cmd_hist: torch.Tensor,  # [B, L, P, 3]
        ee_fk_fut: torch.Tensor,  # [B, H, P, 3]
        vox_pos: torch.Tensor,  # [B, V, 3]
        vox_valid: torch.Tensor,  # [B, V]
    ) -> torch.Tensor:
        bsz, hor, n_p, _ = ee_fk_fut.shape
        cur_obs = ee_obs_hist[:, -1].float()  # [B, P, 3]
        cur_ctr = cur_obs.mean(dim=1, keepdim=True)  # [B, 1, 3]
        h_rel = (ee_obs_hist.float() - cur_ctr[:, None]).permute(0, 2, 1, 3)
        h_err = (ee_cmd_hist.float() - ee_obs_hist.float()).permute(0, 2, 1, 3)
        h_feat = torch.cat((h_rel, h_err), dim=-1).reshape(bsz, n_p, -1)
        p_ctx = self.hist_enc(h_feat)  # [B, P, D]
        g_ctx = p_ctx.mean(dim=1, keepdim=True).expand(-1, n_p, -1)

        fk_f = ee_fk_fut.float()
        fk_rel = fk_f - cur_obs[:, None]
        fk_prev = torch.cat((cur_obs[:, None], fk_f[:, :-1]), dim=1)
        fk_vel = fk_f - fk_prev
        d_surf = _surface_clearance(fk_f, vox_pos, vox_valid)
        x = torch.cat(
            (
                fk_rel,
                fk_vel,
                d_surf,
                p_ctx[:, None].expand(-1, hor, -1, -1),
                g_ctx[:, None].expand(-1, hor, -1, -1),
            ),
            dim=-1,
        )
        h = self.step_in(x)  # [B, H, P, D]
        # Causal temporal conv per boundary point + permutation-equivariant global pooling.
        hc = h.permute(0, 2, 3, 1).reshape(bsz * n_p, self.dim, hor)
        hc = hc + F.gelu(self.tconv1(F.pad(hc, (2, 0))))
        h = self.norm1(hc.view(bsz, n_p, self.dim, hor).permute(0, 3, 1, 2))
        h = h + h.mean(dim=2, keepdim=True)
        hc2 = h.permute(0, 2, 3, 1).reshape(bsz * n_p, self.dim, hor)
        hc2 = hc2 + F.gelu(self.tconv2(F.pad(hc2, (2, 0))))
        h_out = self.norm2(hc2.view(bsz, n_p, self.dim, hor).permute(0, 3, 1, 2))
        return fk_f + self.out_head(h_out)


class _VoxelContextEncoder(nn.Module):
    """Symmetric 4-frame voxel encoder for B0 (Scratch) using identical Stage 1 inputs."""

    def __init__(
        self,
        voxel_feat_dim: int,
        dim: int,
        radius_m: float,
        min_z_m: float | None = 0.008,
    ) -> None:
        super().__init__()
        self.radius_m = radius_m
        self.min_z_m = min_z_m
        self.pt_mlp = _mlp(3 + voxel_feat_dim + 3, dim, hidden=dim)
        self.fuse = _mlp(dim * 3, dim, hidden=dim)

    def forward(
        self,
        vox_pos: torch.Tensor,
        vox_feat: torch.Tensor,
        vox_valid: torch.Tensor,
        anchor_loc: torch.Tensor,
    ) -> torch.Tensor:
        rel = vox_pos.float() - anchor_loc.float()[:, None, :]
        x = self.pt_mlp(torch.cat((vox_pos.float(), vox_feat.float(), rel), dim=-1))
        v = vox_valid.bool()
        vf = v.float()[..., None]
        w_anc = soft_patch_weights(
            vox_pos, v, anchor_loc, self.radius_m, min_z_m=self.min_z_m
        )
        p_anc = torch.einsum("bv,bvd->bd", w_anc, x)
        p_mean = (x * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        p_max = torch.where(v[..., None], x, torch.full_like(x, -1e4)).amax(dim=1)
        p_max = torch.where(v.any(dim=1, keepdim=True), p_max, torch.zeros_like(p_max))
        return self.fuse(torch.cat((p_anc, p_mean, p_max), dim=-1))


class _AdaLNDiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.n1, self.n2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = _mlp(dim, dim, dim * 4)
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(F.silu(c)).chunk(6, dim=-1)
        h = self.n1(x) * (1.0 + sc1[:, None]) + s1[:, None]
        bsz, hor, dim = h.shape
        qkv = self.qkv(h).view(bsz, hor, 3, self.heads, self.hd)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        a = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(bsz, hor, dim)
        )
        x = x + g1[:, None] * self.proj(a)
        h2 = self.n2(x) * (1.0 + sc2[:, None]) + s2[:, None]
        return x + g2[:, None] * self.mlp(h2)


class _FiLMResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, cond_dim: int) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(c_in, c_out, 3, padding=1)
        self.g1 = nn.GroupNorm(min(8, c_out), c_out)
        self.c2 = nn.Conv1d(c_out, c_out, 3, padding=1)
        self.g2 = nn.GroupNorm(min(8, c_out), c_out)
        self.film = nn.Linear(cond_dim, 2 * c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sc, sh = self.film(F.silu(c)).chunk(2, dim=-1)
        h = F.silu(self.g1(self.c1(x))) * (1.0 + sc[:, :, None]) + sh[:, :, None]
        return F.silu(self.g2(self.c2(h))) + self.skip(x)


class _DP3UNet1D(nn.Module):
    """Compact 1D FiLM-UNet backbone for cross-architecture DP3 verification."""

    def __init__(self, action_dim: int, dim: int) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(action_dim, dim, 3, padding=1)
        self.d1 = _FiLMResBlock1D(dim, dim, dim)
        self.down = nn.Conv1d(dim, dim * 2, 3, stride=2, padding=1)
        self.mid = _FiLMResBlock1D(dim * 2, dim * 2, dim)
        self.up = nn.ConvTranspose1d(dim * 2, dim, 4, stride=2, padding=1)
        self.u1 = _FiLMResBlock1D(dim * 2, dim, dim)
        self.out_conv = nn.Conv1d(dim, action_dim, 1)

    def forward(self, a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        hor = a.shape[1]
        x = self.in_conv(a.transpose(1, 2))
        h1 = self.d1(x, c)
        hm = self.mid(self.down(h1), c)
        hu = self.up(hm)[..., :hor]
        if hu.shape[-1] < hor:
            hu = F.pad(hu, (0, hor - hu.shape[-1]))
        return self.out_conv(self.u1(torch.cat((hu, h1), dim=1), c)).transpose(1, 2)


class Stage2ActionPolicy(nn.Module):
    """Module 2B: x1-CFM action policy supporting DiT/DP3 and controlled arms B0/B1/B2/B3."""

    def __init__(self, cfg: Stage2Config) -> None:
        super().__init__()
        self.config = cfg
        if cfg.arm == "B0":
            self.scene_enc: nn.Module = _VoxelContextEncoder(
                cfg.voxel_feat_dim,
                cfg.dim,
                cfg.goal_anchor_radius_m,
                min_z_m=cfg.patch_min_z_m,
            )
        else:
            self.scene_enc = _mlp(cfg.stage1_dim * 3, cfg.dim, hidden=cfg.dim)
        if cfg.arm == "B3":
            self.register_buffer(
                "scramble_hq",
                torch.zeros((8, cfg.num_queries, cfg.stage1_dim), dtype=torch.float32),
            )
            self.register_buffer(
                "scramble_glob",
                torch.zeros((8, cfg.stage1_dim), dtype=torch.float32),
            )
            self.register_buffer("scramble_ready", torch.tensor(False))
            self._b3_step = 0
        self.prop_enc = _mlp(cfg.hist_len * 6 + 7, cfg.dim, hidden=cfg.dim)
        self.goal_enc = _mlp(3 + cfg.horizon * 4, cfg.dim, hidden=cfg.dim)
        self.cond_norm = RMSNorm(cfg.dim)
        self.tau_mlp = _mlp(cfg.dim, cfg.dim, hidden=cfg.dim)
        if cfg.arch == "dit":
            self.act_in = nn.Linear(cfg.action_dim, cfg.dim)
            self.step_emb = nn.Parameter(torch.randn(1, cfg.horizon, cfg.dim) * 0.02)
            self.blocks = nn.ModuleList(
                [_AdaLNDiTBlock(cfg.dim, cfg.heads) for _ in range(cfg.layers)]
            )
            self.out_norm = RMSNorm(cfg.dim)
            self.act_out = nn.Linear(cfg.dim, cfg.action_dim)
        else:
            self.unet = _DP3UNet1D(cfg.action_dim, cfg.dim)

    def set_b3_scramble_bank(
        self, hq_bank: torch.Tensor, glob_bank: torch.Tensor
    ) -> None:
        """Populate real on-manifold Stage 1 latents for B3 bsz=1 inference."""
        if self.config.arm != "B3" or hq_bank.shape[0] == 0:
            return
        n_src = hq_bank.shape[0]
        n_dst = self.scramble_hq.shape[0]
        q = min(self.scramble_hq.shape[1], hq_bank.shape[1])
        idx = torch.arange(n_dst, device=hq_bank.device) % n_src
        with torch.no_grad():
            self.scramble_hq[:, :q].copy_(hq_bank[idx, :q].float())
            self.scramble_glob.copy_(glob_bank[idx].float())
            self.scramble_ready.fill_(True)

    def _encode_cond(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cfg = self.config
        eh = batch["ee_pts_obs_hist"].float()  # [B, L, P, 3]
        bsz = eh.shape[0]
        cur_rot = quat_wxyz_to_rotmat_torch(batch["ee_pose_cur_loc"][:, 3:7])
        cur_r6 = torch.cat((cur_rot[:, :, 0], cur_rot[:, :, 1]), dim=-1)
        prop_in = torch.cat(
            (
                eh.mean(dim=2).reshape(bsz, -1),
                eh.std(dim=2, correction=0).reshape(bsz, -1),
                cur_r6,
                batch["grip_cur"].float().view(bsz, 1),
            ),
            dim=-1,
        )
        c_prop = self.prop_enc(prop_in)

        anc = batch["anchor_loc"].float()
        g_mask = batch["goal_mask"].float()  # [B, H]
        g_disp = batch["goal_disp"].float() * g_mask[..., None]
        c_goal = self.goal_enc(
            torch.cat((anc, g_disp.reshape(bsz, -1), g_mask), dim=-1)
        )

        h_q_eff: torch.Tensor | None = None
        if cfg.arm == "B0":
            c_scene = self.scene_enc(
                batch["voxel_pos"], batch["voxel_feat"], batch["voxel_valid"], anc
            )
        else:
            hq = batch["h_q"].float()
            glob = batch["global_latent"].float()
            if cfg.arm == "B3":
                # Scrambled Stage 1 control: real mismatched on-manifold latents (exact norm parity).
                if bsz > 1:
                    hq = torch.roll(hq, shifts=1, dims=0)
                    glob = torch.roll(glob, shifts=1, dims=0)
                elif bool(self.scramble_ready.item()):
                    idx = self._b3_step % self.scramble_hq.shape[0]
                    self._b3_step += 1
                    q_n = hq.shape[1]
                    hq_b = self.scramble_hq[idx : idx + 1].to(hq.dtype)
                    if hq_b.shape[1] >= q_n:
                        hq = hq_b[:, :q_n]
                    else:
                        reps = (q_n + hq_b.shape[1] - 1) // hq_b.shape[1]
                        hq = hq_b.repeat(1, reps, 1)[:, :q_n]
                    glob = self.scramble_glob[idx : idx + 1].to(glob.dtype)
                else:
                    hq = torch.flip(hq, dims=[1])
            h_q_eff = hq
            qv = batch["query_valid"].bool()
            w_anc = soft_patch_weights(
                batch["query_pts"],
                qv,
                anc,
                cfg.goal_anchor_radius_m,
                min_z_m=cfg.patch_min_z_m,
            )
            hq_anc = torch.einsum("bq,bqd->bd", w_anc, hq)
            qvf = qv.float()[..., None]
            hq_mean = (hq * qvf).sum(dim=1) / qvf.sum(dim=1).clamp_min(1.0)
            c_scene = self.scene_enc(torch.cat((glob, hq_anc, hq_mean), dim=-1))

        return self.cond_norm(c_prop + c_goal + c_scene), h_q_eff

    def predict_x1(
        self, a_tau: torch.Tensor, tau: torch.Tensor, c_cond: torch.Tensor
    ) -> torch.Tensor:
        c = c_cond + self.tau_mlp(_sinusoidal_embed(tau * 100.0, self.config.dim))
        if self.config.arch == "dp3":
            return self.unet(a_tau, c)
        x = self.act_in(a_tau) + self.step_emb[:, : a_tau.shape[1]]
        for blk in self.blocks:
            x = blk(x, c)
        return self.act_out(self.out_norm(x))

    def compute_loss(
        self,
        batch: dict[str, Any],
        *,
        stage1: Stage1Dynamics | None = None,
        adapter: ExecutionAdapter | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        a_gt = batch["action_chunk"].float()
        bsz = a_gt.shape[0]
        dev = a_gt.device
        a_gt_n = normalize_action(a_gt, cfg.dpos_scale_m, cfg.grip_scale_m)
        # Stratified flow-time sampling preserving exact U(0,1) marginal with n_hi >= phys_tau_min.
        n_hi = max(1, int(round(bsz * (1.0 - cfg.phys_tau_min))))
        n_lo = bsz - n_hi
        t_lo = torch.rand((n_lo,), device=dev, generator=generator) * cfg.phys_tau_min
        t_hi = cfg.phys_tau_min + torch.rand(
            (n_hi,), device=dev, generator=generator
        ) * (1.0 - cfg.phys_tau_min)
        tau = torch.cat((t_lo, t_hi), dim=0)
        z = torch.randn(a_gt_n.shape, device=dev, generator=generator)
        a_tau = (1.0 - tau[:, None, None]) * z + tau[:, None, None] * a_gt_n

        c_cond, h_q_eff = self._encode_cond(batch)
        a1_n = self.predict_x1(a_tau, tau, c_cond)
        loss_cfm = F.smooth_l1_loss(a1_n, a_gt_n, beta=0.2)

        zero = torch.zeros((), device=dev, dtype=torch.float32)
        loss_phys, loss_feas = zero, zero
        if (
            cfg.arm in ("B2", "B3")
            and (cfg.phys_loss_weight > 0.0 or cfg.feas_loss_weight > 0.0)
            and n_hi > 0
        ):
            if stage1 is None or adapter is None or h_q_eff is None:
                raise ValueError(f"Arm {cfg.arm} requires frozen stage1 and adapter")
            s = slice(n_lo, bsz)
            a1_p = unnormalize_action(a1_n[s], cfg.dpos_scale_m, cfg.grip_scale_m)
            pose_c = batch["ee_pose_cur_loc"][s].float()
            b_fk, b_nrm, b_rad = ee_local_delta_pose6d_to_boundary(
                pose_c[:, :3],
                quat_wxyz_to_rotmat_torch(pose_c[:, 3:7]),
                batch["grip_cur"][s].float().squeeze(-1),
                a1_p,
                ee_mode=cfg.ee_mode,
                grip_mode="width",
                max_open=cfg.grip_scale_m,
            )
            b_exec = adapter(
                batch["ee_pts_obs_hist"][s],
                batch["ee_pts_cmd_hist"][s],
                b_fk,
                batch["voxel_pos"][s],
                batch["voxel_valid"][s],
            )
            b_val = torch.ones(b_rad.shape, device=dev, dtype=torch.bool)
            pred_disp = stage1.decoder.readout_horizon(
                h_q_eff[s].to(b_exec.dtype),
                batch["query_pts"][s],
                batch["query_valid"][s],
                batch["ee_pts_obs"][s],
                batch["ee_normals_obs"][s],
                batch["ee_radii_obs"][s],
                batch["ee_valid_obs"][s],
                b_exec,
                b_nrm,
                b_rad,
                b_val,
                batch["dt_s"][s],
            )
            wq = soft_patch_weights(
                batch["query_pts"][s],
                batch["query_valid"][s],
                batch["anchor_loc"][s],
                cfg.goal_anchor_radius_m,
                min_z_m=cfg.patch_min_z_m,
            )
            pred_patch = torch.einsum("bq,bqhd->bhd", wq, pred_disp.float())
            gm = batch["goal_mask"][s].float()
            gt_g = batch["goal_disp"][s].float()
            elem_p = F.smooth_l1_loss(
                pred_patch * 20.0, gt_g * 20.0, beta=0.6, reduction="none"
            ).mean(dim=-1)
            loss_phys = (elem_p * gm).sum() / gm.sum().clamp_min(1.0)
            loss_feas = F.relu(cfg.table_z_floor_m - b_exec[..., 2]).mean() * 20.0

        total = (
            loss_cfm
            + cfg.phys_loss_weight * loss_phys
            + cfg.feas_loss_weight * loss_feas
        )
        return {
            "loss": total,
            "loss_cfm": loss_cfm.detach().clone(),
            "loss_phys": loss_phys.detach().clone(),
            "loss_feas": loss_feas.detach().clone(),
        }

    @torch.inference_mode()
    def sample(
        self,
        batch: dict[str, Any],
        *,
        nfe: int = 8,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate x1-CFM ODE from standard Gaussian over ``nfe`` Euler steps."""
        cfg = self.config
        c_cond, _ = self._encode_cond(batch)
        if num_samples > 1:
            c_cond = c_cond.repeat_interleave(int(num_samples), dim=0)
        bsz = c_cond.shape[0]
        dev = c_cond.device
        a = torch.randn(
            (bsz, cfg.horizon, cfg.action_dim), device=dev, generator=generator
        )
        dt = 1.0 / float(max(nfe, 1))
        for k in range(max(nfe, 1)):
            t_val = k * dt
            tau = torch.full((bsz,), t_val, device=dev, dtype=torch.float32)
            a1 = self.predict_x1(a, tau, c_cond)
            if k == nfe - 1:
                a = a1
            else:
                a = a + dt * (a1 - a) / max(1.0 - t_val, 1e-4)
        return unnormalize_action(a, cfg.dpos_scale_m, cfg.grip_scale_m)
