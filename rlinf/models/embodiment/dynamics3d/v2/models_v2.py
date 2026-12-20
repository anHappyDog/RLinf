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

"""Stage 1 V2 high-MFU 3D dynamics suite (M0/M1, det/x1-CFM, BoundaryDynamics, M2)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpu_ops import morton3d_sort_voxels
from .raw_schema import (
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    DT_S,
    NUM_EE_PTS,
)


def resolve_attn_dtype(x: torch.Tensor) -> torch.dtype:
    """Resolve effective attention dtype under PyTorch AMP autocast."""
    dev_type = x.device.type
    return (
        torch.get_autocast_dtype(dev_type)
        if torch.is_autocast_enabled(dev_type)
        else x.dtype
    )


class RoPE3D(nn.Module):
    """Continuous multi-scale 3D RoPE spanning 3 mm to 5 m (half-split fast layout)."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        freqs = torch.logspace(
            math.log10(0.003), math.log10(5.0), head_dim // 6, dtype=torch.float32
        )
        self.register_buffer("omega", 1.0 / freqs, persistent=False)

    def cos_sin(
        self,
        pos: torch.Tensor,
        pos_mask: torch.Tensor,
        head_dim: int,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `[B, 1, S, head_dim // 2]` cosine and sine tables in FP32."""
        with torch.amp.autocast(pos.device.type, enabled=False):
            ang = (pos.float().unsqueeze(-1) * self.omega.float()).flatten(2)
            half = head_dim // 2
            if half > ang.shape[-1]:
                ang = F.pad(ang, (0, half - ang.shape[-1]))
            ang = ang * pos_mask.unsqueeze(-1).float()
            return ang.cos().to(out_dtype).unsqueeze(1), ang.sin().to(
                out_dtype
            ).unsqueeze(1)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply 2D rotations to half-split query or key tensor."""
        x1, x2 = x.chunk(2, dim=-1)
        if cos.dtype != x.dtype:
            cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def bounded_rel_vec(vec: torch.Tensor, scale_m: float = 0.05) -> torch.Tensor:
    """Map unbounded 3D vector to 4D `(unit_dir, log1p(norm / scale_m))`."""
    v = vec.to(dtype=torch.float32)
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    v_dir = v / (norm + scale_m)
    v_log = torch.log1p(norm / scale_m)
    return torch.cat([v_dir, v_log], dim=-1)


ENCODER_TYPES: tuple[str, ...] = ("m0_point", "m1_sparse_voxel")
OBJECTIVES: tuple[str, ...] = ("det", "cfm")
ORACLE_MODES: tuple[str, ...] = ("cmd_only", "gt_future_boundary")

_RETIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "cfm_param",
        "cfm_loss_type",
        "cfm_t_sampling",
        "use_contact_heads",
        "detach_contact_to_flow",
        "sdf_trunc_m",
        "phys_param_dim",
        "phys_loss_weight",
        "obs_loss_weight",
    }
)

__all__ = [
    "ENCODER_TYPES",
    "OBJECTIVES",
    "ORACLE_MODES",
    "BoundaryDynamics",
    "BoundaryPrimitiveEncoder",
    "MotionSlotHead",
    "PointFlowEncoder",
    "QueryDynamicsDecoder",
    "SparseVoxelEncoder",
    "Stage1V2Config",
    "Stage1V2Dynamics",
    "exp_so3",
    "sample_correlated_noise",
]


@dataclass
class Stage1V2Config:
    """Configuration for the Stage 1 V2 orthogonal 3D dynamics model suite."""

    encoder_type: str = "m1_sparse_voxel"
    objective: str = "cfm"
    use_motion_slots: bool = False
    oracle_mode: str = "cmd_only"

    dim: int = 384
    heads: int = 6
    enc_layers: int = 6
    dec_layers: int = 4
    boundary_layers: int = 2
    mlp_ratio: float = 4.0
    horizon: int = 4
    hist_len: int = 4
    num_ee_pts: int = NUM_EE_PTS
    num_registers: int = 4
    cmd_dropout_prob: float = 0.25
    gt_boundary_mix_prob: float = 0.25

    # Sparse Morton voxel & coarse 3D U-Net parameters (m1_sparse_voxel).
    window_size: int = 64
    fine_voxel_size: float = 0.005
    fine_core_half: float = 0.20
    max_fine_voxels: int = 2048
    num_register_tokens: int = 4
    coarse_grid_size: int = 48
    coarse_half: float = 0.60
    coarse_in_dim: int | None = None
    coarse_base_channels: int = 48
    coarse_out_dim: int = 64
    coarse_full_res: bool = True

    # x1-CFM & Motion-Slot (M2) parameters.
    disp_scale: float = 20.0
    cfm_noise_alpha: float = 0.0
    default_nfe: int = 4
    num_motion_slots: int = 8
    slot_residual_scale: float = 0.25
    slot_residual_cap_m: float = 0.015

    # Loss weights & real-OBS boundary jitter.
    huber_beta: float = 0.6
    real_gt_bnd_noise_m: float = 0.003
    mover_thresh_m: float = 0.005
    mover_weight: float = 4.0
    static_obj_weight: float = 1.0
    static_env_weight: float = 0.3
    boundary_loss_weight: float = 1.0
    saturation_loss_weight: float = 0.25
    strain_loss_weight: float = 0.20

    def __post_init__(self) -> None:
        if self.encoder_type not in ENCODER_TYPES:
            raise ValueError(
                f"Unsupported encoder_type={self.encoder_type!r}; expected {ENCODER_TYPES}"
            )
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"Unsupported objective={self.objective!r}; expected {OBJECTIVES}"
            )
        if self.oracle_mode not in ORACLE_MODES:
            raise ValueError(
                f"Unsupported oracle_mode={self.oracle_mode!r}; expected {ORACLE_MODES}"
            )
        if self.dim % self.heads != 0 or (self.dim // self.heads) < 6:
            raise ValueError("Invalid dim/heads: dim % heads == 0 and head_dim >= 6")
        if self.window_size < 4 or self.window_size % 2 != 0:
            raise ValueError(
                f"window_size must be an even int >= 4, got {self.window_size}"
            )
        if self.coarse_grid_size % 4 != 0:
            raise ValueError(
                f"coarse_grid_size must be divisible by 4, got {self.coarse_grid_size}"
            )
        min_coarse_in = self.hist_len + 4
        if self.coarse_in_dim is None:
            self.coarse_in_dim = min_coarse_in
        elif self.coarse_in_dim < min_coarse_in:
            raise ValueError(
                f"coarse_in_dim ({self.coarse_in_dim}) must be >= hist_len + 4 ({min_coarse_in})"
            )
        if not (0.0 <= self.cmd_dropout_prob <= 1.0):
            raise ValueError("cmd_dropout_prob must be in [0, 1]")
        if not (0.0 <= self.cfm_noise_alpha <= 1.0):
            raise ValueError("cfm_noise_alpha must be in [0, 1]")

    @property
    def fine_in_dim(self) -> int:
        """Feature width per Morton 5 mm voxel: z(1)+offset(3)+normal(3)+vis(3)+occ(L)."""
        return 10 + self.hist_len

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Stage1V2Config:
        """Deserialize configuration, rejecting retired incompatible modes while loading 50k ckpts."""
        raw = dict(data)
        obj = raw.get("objective", "cfm")
        has_legacy_keys = bool(_RETIRED_CONFIG_KEYS & raw.keys())
        cfm_param = raw.get("cfm_param")
        if cfm_param not in (None, "x1", "auto"):
            raise ValueError(
                f"Retired/unsupported cfm_param={cfm_param!r}; only x1-CFM is supported"
            )
        if raw.get("cfm_loss_type") not in (None, "huber"):
            raise ValueError(
                f"Retired/unsupported cfm_loss_type={raw.get('cfm_loss_type')!r}"
            )
        if raw.get("cfm_t_sampling") not in (None, "uniform", "low_t_mix"):
            raise ValueError(
                f"Unsupported cfm_t_sampling={raw.get('cfm_t_sampling')!r}"
            )
        if bool(raw.get("use_contact_heads", False)):
            raise ValueError("Retired M3 contact-head checkpoints are not supported")
        if (
            obj == "cfm"
            and not bool(raw.get("use_motion_slots", False))
            and (cfm_param == "auto" or (has_legacy_keys and cfm_param is None))
        ):
            raise ValueError(
                "Retired v-prediction non-slot CFM checkpoint is not supported"
            )
        for k in _RETIRED_CONFIG_KEYS:
            raw.pop(k, None)
        return cls(**raw)


class _RMSNorm(nn.Module):
    """AMP-safe RMSNorm casting weight to input dtype so PyTorch 2.11+ uses fused CUDA kernels."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)


def _mlp(in_dim: int, out_dim: int, hidden_dim: int | None = None) -> nn.Sequential:
    hid = out_dim if hidden_dim is None else hidden_dim
    return nn.Sequential(
        nn.Linear(in_dim, hid),
        _RMSNorm(hid, eps=1e-6),
        nn.SiLU(),
        nn.Linear(hid, out_dim),
    )


def _repeat_batch(x: torch.Tensor, reps: int) -> torch.Tensor:
    if reps == 1:
        return x
    if x.shape[0] == 1:
        return x.expand(reps, *x.shape[1:])
    return x.repeat_interleave(reps, dim=0)


def _safe_key_mask(valid: torch.Tensor) -> torch.Tensor:
    """Return `[..., S]` bool mask guaranteeing >= 1 True per row (no softmax NaN)."""
    v = valid.to(dtype=torch.bool)
    return v | (~v.any(dim=-1, keepdim=True))


def _local_disp_to_world(
    disp_local: torch.Tensor, batch: dict[str, Any]
) -> torch.Tensor:
    """Rotate local displacement `[B, ..., 3]` back to world vectors if frame is given."""
    rot_w2l = batch.get("frame_rot_w2l")
    if rot_w2l is not None:
        with torch.amp.autocast(disp_local.device.type, enabled=False):
            r = rot_w2l.to(device=disp_local.device, dtype=torch.float32)
            return torch.einsum("b...i,bij->b...j", disp_local.float(), r)
    frame_yaw = batch.get("frame_yaw")
    if frame_yaw is not None:
        with torch.amp.autocast(disp_local.device.type, enabled=False):
            yaw = frame_yaw.to(device=disp_local.device, dtype=torch.float32).reshape(
                disp_local.shape[0]
            )
            c = torch.cos(yaw)
            s = torch.sin(yaw)
            shape = (disp_local.shape[0],) + (1,) * (disp_local.ndim - 2)
            c, s = c.view(shape), s.view(shape)
            d = disp_local.float()
            x, y, z = d[..., 0], d[..., 1], d[..., 2]
            return torch.stack((c * x + s * y, -s * x + c * y, z), dim=-1)
    return disp_local


def _extract_dt_feat(
    batch: dict[str, Any], bsz: int, device: torch.device
) -> torch.Tensor:
    """Compute well-conditioned 4D frame-interval features (monotonic + phase-diverse)."""
    raw = batch.get("dt_s")
    if raw is None:
        dt = torch.full((bsz,), DT_S, device=device, dtype=torch.float32)
    else:
        dt = torch.as_tensor(raw, device=device, dtype=torch.float32).reshape(-1)
        dt = dt.expand(bsz) if dt.numel() == 1 else dt.reshape(bsz)
    dt = dt.clamp_min(1e-4)
    log_r = torch.log(dt / DT_S)
    lin_r = (dt - DT_S) / DT_S
    return torch.stack(
        (log_r, lin_r, torch.sin(2.0 * log_r), torch.cos(2.0 * log_r)), dim=-1
    )


def _sinusoidal_t_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous flow time ``t in [0, 1]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = t.float().reshape(-1, 1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    emb = torch.cat((args.sin(), args.cos()), dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def exp_so3(omega: torch.Tensor) -> torch.Tensor:
    """Exact Taylor-safe Rodrigues exponential map ``so(3) -> SO(3)`` in FP32.

    Args:
        omega: Axis-angle rotation vector ``[..., 3]`` (radians).

    Returns:
        Rotation matrices ``[..., 3, 3]`` in ``float32``.
    """
    with torch.amp.autocast(omega.device.type, enabled=False):
        w = omega.float()
        theta_sq = (w * w).sum(dim=-1, keepdim=True)
        small = theta_sq < 1e-4
        safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
        safe_theta = torch.sqrt(safe_sq)
        a = torch.where(
            small,
            1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            torch.sin(safe_theta) / safe_theta,
        )
        b = torch.where(
            small,
            0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
            (1.0 - torch.cos(safe_theta)) / safe_sq,
        )
        wx, wy, wz = w.unbind(dim=-1)
        z = torch.zeros_like(wx)
        k_mat = torch.stack(
            (
                torch.stack((z, -wz, wy), dim=-1),
                torch.stack((wz, z, -wx), dim=-1),
                torch.stack((-wy, wx, z), dim=-1),
            ),
            dim=-2,
        )
        eye = torch.eye(3, device=w.device, dtype=torch.float32).expand_as(k_mat)
        return eye + a.unsqueeze(-1) * k_mat + b.unsqueeze(-1) * (k_mat @ k_mat)


def sample_correlated_noise(
    query_pts: torch.Tensor,
    query_valid: torch.Tensor,
    horizon: int,
    *,
    alpha: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample CFM noise; defaults to pure non-leaking IID Gaussian (``alpha=0.0``).

    When ``alpha > 0``, blends global rigid + IID noise with unit marginal variance.
    """
    bsz, nq, _ = query_pts.shape
    dev = query_pts.device
    if alpha <= 0.0:
        return torch.randn(
            (bsz, nq, horizon, 3), device=dev, dtype=torch.float32, generator=generator
        )
    with torch.amp.autocast(dev.type, enabled=False):
        qv_bool = query_valid.to(dtype=torch.bool)
        pts = torch.where(qv_bool.unsqueeze(-1), query_pts.float(), 0.0)
        vf = qv_bool.to(dtype=torch.float32).unsqueeze(-1)
        cnt = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
        centroid = (pts * vf).sum(dim=1, keepdim=True) / cnt
        rel = (pts - centroid) * vf
        rms = torch.sqrt(
            ((rel * rel).sum(dim=-1, keepdim=True) * vf).sum(dim=1, keepdim=True) / cnt
        ).clamp_min(0.05)
        rel_unit = rel / rms  # [B, Q, 3]

        z_tr = torch.randn((bsz, horizon, 3), device=dev, generator=generator)
        z_rot = torch.randn((bsz, horizon, 3), device=dev, generator=generator)
        h_scale = torch.sqrt(
            torch.arange(1, horizon + 1, device=dev, dtype=torch.float32)
        ).view(1, horizon, 1)
        u_tr = torch.cumsum(z_tr, dim=1) / h_scale
        u_rot = torch.cumsum(z_rot, dim=1) / h_scale

        rot_field = torch.linalg.cross(
            u_rot[:, None, :, :].expand(bsz, nq, horizon, 3),
            rel_unit[:, :, None, :].expand(bsz, nq, horizon, 3),
            dim=-1,
        )
        eps_rigid = math.sqrt(0.75) * u_tr[:, None, :, :] + math.sqrt(0.375) * rot_field
        eps_iid = torch.randn((bsz, nq, horizon, 3), device=dev, generator=generator)
        beta = math.sqrt(max(1.0 - alpha * alpha, 0.0))
        return alpha * eps_rigid + beta * eps_iid


class SelfAttnRoPEBlock(nn.Module):
    """Pre-RMSNorm Transformer self-attention block with QK-RMSNorm, 3D-RoPE, and SDPA."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.heads = heads
        self.hdim = dim // heads
        ffn = int(round(dim * mlp_ratio))
        self.n1 = _RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = _RMSNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ffn),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run self-attention + FFN; ``key_mask`` is ``[B, 1, 1, S]`` bool."""
        bsz, seq, dim = x.shape
        q, k, v = (
            self.qkv(self.n1(x)).view(bsz, seq, 3, self.heads, self.hdim).unbind(2)
        )
        q = RoPE3D.apply(
            F.rms_norm(q, (self.hdim,), eps=1e-6).transpose(1, 2), cos, sin
        )
        k = RoPE3D.apply(
            F.rms_norm(k, (self.hdim,), eps=1e-6).transpose(1, 2), cos, sin
        )
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        x = x + self.proj(out.transpose(1, 2).reshape(bsz, seq, dim))
        return x + self.mlp(self.n2(x))


class CoupledDecoderBlock(nn.Module):
    """AdaLN-modulated Query Self-Attn (3D-RoPE) -> Cross-Attn -> FFN block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.hdim = dim // heads
        ffn = int(round(dim * mlp_ratio))

        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.sa_qkv = nn.Linear(dim, 3 * dim)
        self.sa_proj = nn.Linear(dim, dim)

        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ca_q = nn.Linear(dim, dim)
        self.ca_kv = nn.Linear(dim, 2 * dim)
        self.ca_proj = nn.Linear(dim, dim)

        self.n3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, ffn),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn, dim),
        )
        # Small weight init + gentle 0.1 gate preserves residual stability while
        # guaranteeing non-zero first-step gradients into both conditioning and blocks.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.normal_(self.ada[1].weight, std=1e-2)
        nn.init.zeros_(self.ada[1].bias)
        with torch.no_grad():
            for gate_slot in (2, 5, 8):
                self.ada[1].bias[gate_slot * dim : (gate_slot + 1) * dim].fill_(0.1)

    def project_kv(
        self,
        mem: torch.Tensor,
        m_cos: torch.Tensor,
        m_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project and rotate memory KV once for reuse across candidates / NFE steps."""
        bsz, mlen, _ = mem.shape
        k, v = self.ca_kv(mem).view(bsz, mlen, 2, self.heads, self.hdim).unbind(2)
        k = RoPE3D.apply(
            F.rms_norm(k, (self.hdim,), eps=1e-6).transpose(1, 2), m_cos, m_sin
        )
        return k, v.transpose(1, 2)

    def forward(
        self,
        q_tok: torch.Tensor,
        cond: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        mem_kv: tuple[torch.Tensor, torch.Tensor],
        *,
        q_key_mask: torch.Tensor | None = None,
        m_key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply Query Self-Attention -> Cross-Attention -> AdaLN FFN."""
        bsz, qlen, dim = q_tok.shape
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = (
            self.ada(cond).unsqueeze(1).chunk(9, dim=-1)
        )

        # 1) Query Self-Attention with 3D-RoPE so rigid-body points coordinate.
        h1 = self.n1(q_tok) * (1.0 + sc1) + s1
        sq, sk, sv = self.sa_qkv(h1).view(bsz, qlen, 3, self.heads, self.hdim).unbind(2)
        sq = RoPE3D.apply(
            F.rms_norm(sq, (self.hdim,), eps=1e-6).transpose(1, 2), q_cos, q_sin
        )
        sk = RoPE3D.apply(
            F.rms_norm(sk, (self.hdim,), eps=1e-6).transpose(1, 2), q_cos, q_sin
        )
        sv = sv.transpose(1, 2)
        sa_out = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=q_key_mask)
        q_tok = q_tok + g1 * self.sa_proj(
            sa_out.transpose(1, 2).reshape(bsz, qlen, dim)
        )

        # 2) Cross-Attention to cached scene memory + boundary tokens.
        h2 = self.n2(q_tok) * (1.0 + sc2) + s2
        mk, mv = mem_kv
        cq = self.ca_q(h2).view(bsz, qlen, self.heads, self.hdim)
        cq = RoPE3D.apply(
            F.rms_norm(cq, (self.hdim,), eps=1e-6).to(mv.dtype).transpose(1, 2),
            q_cos,
            q_sin,
        )
        ca_out = F.scaled_dot_product_attention(cq, mk, mv, attn_mask=m_key_mask)
        q_tok = q_tok + g2 * self.ca_proj(
            ca_out.transpose(1, 2).reshape(bsz, qlen, dim)
        )

        # 3) AdaLN-modulated FFN.
        return q_tok + g3 * self.mlp(self.n3(q_tok) * (1.0 + sc3) + s3)


def _project_scene_kv(
    blocks: nn.ModuleList,
    rope: RoPE3D,
    head_dim: int,
    scene_mem: dict[str, Any],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-project `[scene_tokens, global_anchor]` KV once per block for reuse."""
    sc_tok = scene_mem["scene_tokens"]
    sc_pos = scene_mem["scene_pos"]
    sc_val = scene_mem["scene_valid"]
    glob = scene_mem["global_latent"].unsqueeze(1).to(sc_tok.dtype)
    bsz, dev = sc_tok.shape[0], sc_tok.device
    mem = torch.cat((sc_tok, glob), dim=1)
    pos = torch.cat(
        (sc_pos, torch.zeros((bsz, 1, 3), device=dev, dtype=torch.float32)), dim=1
    )
    pmask = torch.cat(
        (sc_val, torch.zeros((bsz, 1), device=dev, dtype=torch.bool)), dim=1
    )
    cos, sin = rope.cos_sin(pos, pmask, head_dim, resolve_attn_dtype(mem))
    return [blk.project_kv(mem, cos, sin) for blk in blocks]


class ResBlock3D(nn.Module):
    """Lightweight 3D residual block with GroupNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CoarseConv3dUNet(nn.Module):
    """Global 25 mm (48^3 -> 24^3 -> 12^3 -> 24^3 -> 48^3) lightweight 3D U-Net branch."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        c1 = config.coarse_base_channels
        c0 = max(8, c1 // 2)
        c2 = 2 * c1
        c_out = config.coarse_out_dim
        g0 = 8 if c0 % 8 == 0 else (4 if c0 % 4 == 0 else 1)
        g_out = 8 if c_out % 8 == 0 else (4 if c_out % 4 == 0 else 1)
        assert config.coarse_in_dim is not None
        self.coarse_full_res = bool(config.coarse_full_res)
        self.stem48 = nn.Sequential(
            nn.Conv3d(config.coarse_in_dim, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g0, c0),
            nn.SiLU(),
        )
        self.stem = nn.Conv3d(c0, c1, kernel_size=2, stride=2, padding=0, bias=False)
        self.enc24 = nn.Sequential(ResBlock3D(c1), ResBlock3D(c1))
        self.down12 = nn.Conv3d(c1, c2, kernel_size=2, stride=2, padding=0, bias=False)
        self.mid12 = nn.Sequential(ResBlock3D(c2), ResBlock3D(c2))
        self.fuse24 = nn.Sequential(
            nn.Conv3d(c1 + c2, c_out, kernel_size=3, padding=1, bias=False),
            ResBlock3D(c_out),
            nn.GroupNorm(g_out, c_out),
            nn.SiLU(),
        )
        if self.coarse_full_res:
            self.fuse48 = nn.Sequential(
                nn.Conv3d(c0 + c_out, c_out, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(g_out, c_out),
                nn.SiLU(),
            )
        self.global_proj = _mlp(2 * c2, config.dim)

    def _apply(self, fn: Any, recurse: bool = True) -> CoarseConv3dUNet:
        super()._apply(fn, recurse=recurse)
        if recurse:
            for mod in self.modules():
                if isinstance(mod, nn.Conv3d) and mod.weight.device.type != "meta":
                    fmt = (
                        torch.channels_last_3d
                        if mod.weight.is_cuda
                        else torch.contiguous_format
                    )
                    mod.weight.data = mod.weight.data.to(memory_format=fmt)
        return self

    def forward(self, coarse_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, C_in, G, G, G]` into `(coarse_vol [B, C_out, G, G, G], global [B, D])`."""
        x_in = (
            coarse_grid.to(memory_format=torch.channels_last_3d)
            if coarse_grid.is_cuda
            else coarse_grid
        )
        d0 = self.stem48(x_in)
        x24 = self.enc24(self.stem(d0))
        x12 = self.mid12(self.down12(x24))
        x12_f = x12.float()
        g_avg = x12_f.mean(dim=(2, 3, 4))
        g_max = x12_f.amax(dim=(2, 3, 4))
        global_feat = self.global_proj(
            torch.cat((g_avg, g_max), dim=-1).to(dtype=x12.dtype)
        )
        up24 = F.interpolate(
            x12, size=x24.shape[-3:], mode="trilinear", align_corners=False
        )
        vol24 = self.fuse24(torch.cat((x24, up24), dim=1))
        if self.coarse_full_res:
            up48 = F.interpolate(
                vol24, size=d0.shape[-3:], mode="trilinear", align_corners=False
            )
            return self.fuse48(torch.cat((d0, up48), dim=1)), global_feat
        return vol24, global_feat


def _sample_coarse_vol(
    coarse_vol: torch.Tensor, pts_l: torch.Tensor, coarse_half: float
) -> torch.Tensor:
    """Trilinear lookup from `[B, C, D_x, D_y, D_z]` at local points `[B, N, 3]`."""
    bsz, npts, _ = pts_l.shape
    # grid_sample expects (z, y, x) order for [B, C, D_x, D_y, D_z] with align_corners=False.
    grid = (
        (pts_l.float() / coarse_half)
        .flip(-1)
        .view(bsz, npts, 1, 1, 3)
        .to(dtype=coarse_vol.dtype)
    )
    sampled = F.grid_sample(
        coarse_vol, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return sampled.squeeze(-1).squeeze(-1).transpose(1, 2)  # [B, N, C]


def _extract_scene_point_history(
    batch: dict[str, Any], hist_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(pts [B, L, N, 3], normals [B, L, N, 3], valid [B, L, N])` without seg/obj IDs."""
    if "scene_pts_hist" not in batch:
        raise KeyError("Batch must contain 'scene_pts_hist'")
    raw = batch["scene_pts_hist"]
    if raw.ndim != 4 or raw.shape[-1] < 7:
        raise ValueError(
            f"Expected scene_pts_hist [B, L, N, 7], got {tuple(raw.shape)}"
        )
    pts = raw[..., :3].float()
    nrm = raw[..., 3:6].float()
    val = raw[..., 6] > 0.5

    win_l = pts.shape[1]
    if win_l < hist_len:
        pad_l = hist_len - win_l
        pts = torch.cat((pts[:, :1].expand(-1, pad_l, -1, -1), pts), dim=1)
        nrm = torch.cat((nrm[:, :1].expand(-1, pad_l, -1, -1), nrm), dim=1)
        val = torch.cat(
            (torch.zeros_like(val[:, :1]).expand(-1, pad_l, -1), val), dim=1
        )
    elif win_l > hist_len:
        pts, nrm, val = pts[:, -hist_len:], nrm[:, -hist_len:], val[:, -hist_len:]
    return pts, nrm, val


class PointFlowEncoder(nn.Module):
    """M0: Multi-frame (L=4) 3D-RoPE spatiotemporal point Transformer encoder (zero XY beacon)."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        self.rope = RoPE3D(config.dim // config.heads)
        self.pt_mlp = _mlp(5, config.dim)
        self.time_emb = nn.Embedding(config.hist_len, config.dim)
        self.reg_tokens = nn.Parameter(
            torch.randn(1, config.num_registers, config.dim) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                SelfAttnRoPEBlock(config.dim, config.heads, config.mlp_ratio)
                for _ in range(config.enc_layers)
            ]
        )
        self.out_norm = _RMSNorm(config.dim, eps=1e-6)
        self.dt_mlp = _mlp(4, config.dim)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Encode multi-frame stratified local points into reusable ``scene_mem``."""
        cfg = self.config
        pts, nrm, val = _extract_scene_point_history(batch, cfg.hist_len)
        bsz, win_l, npts, _ = pts.shape
        dev = pts.device
        n_reg = cfg.num_registers
        seq = win_l * npts

        with torch.amp.autocast(dev.type, enabled=False):
            p_safe = torch.where(val[..., None], pts, 0.0)
            n_safe = torch.where(val[..., None], nrm, 0.0)
            pt_in = torch.cat(
                (p_safe[..., 2:3], n_safe, val.float().unsqueeze(-1)), dim=-1
            ).reshape(bsz, seq, 5)
            pos_pts = p_safe.reshape(bsz, seq, 3)
            val_flat = val.reshape(bsz, seq)
            dt_feat = _extract_dt_feat(batch, bsz, dev)

        w_dtype = self.pt_mlp[0].weight.dtype
        toks = self.pt_mlp(pt_in.to(w_dtype))
        t_ids = (
            torch.arange(win_l, device=dev)
            .view(1, win_l, 1)
            .expand(bsz, win_l, npts)
            .reshape(bsz, seq)
        )
        toks = (toks + self.time_emb(t_ids).to(toks.dtype)) * val_flat[..., None].to(
            toks.dtype
        )

        regs = self.reg_tokens.to(toks.dtype).expand(bsz, n_reg, -1)
        x = torch.cat((toks, regs), dim=1)
        pos_all = torch.cat(
            (pos_pts, torch.zeros((bsz, n_reg, 3), device=dev, dtype=torch.float32)),
            dim=1,
        )
        pos_mask = torch.cat(
            (val_flat, torch.zeros((bsz, n_reg), device=dev, dtype=torch.bool)), dim=1
        )
        valid_all = torch.cat(
            (val_flat, torch.ones((bsz, n_reg), device=dev, dtype=torch.bool)), dim=1
        )
        attn_dtype = resolve_attn_dtype(x)
        cos, sin = self.rope.cos_sin(
            pos_all, pos_mask, cfg.dim // cfg.heads, attn_dtype
        )
        key_mask = valid_all[:, None, None, :]

        for blk in self.blocks:
            x = blk(x, cos, sin, key_mask=key_mask)
        x = self.out_norm(x)
        scene_tokens = x[:, :seq] * val_flat[..., None].to(x.dtype)
        reg_out = x[:, seq:]
        dt_emb = self.dt_mlp(dt_feat.to(w_dtype)).to(x.dtype)
        return {
            "scene_tokens": scene_tokens,
            "scene_pos": pos_pts,
            "scene_valid": val_flat,
            "global_latent": reg_out.mean(dim=1) + dt_emb,
            "coarse_vol": None,
        }


class RegisterBridge(nn.Module):
    """O(M * R) bidirectional voxel <-> global register attention bridging Morton cliffs."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.r_heads = max(1, min(2, heads))
        hdim_r = max(8, (dim // 4) // self.r_heads)
        self.mid_dim = self.r_heads * hdim_r
        self.hdim_r = hdim_r

        self.n_r1 = _RMSNorm(dim, eps=1e-6)
        self.n_x1 = _RMSNorm(dim, eps=1e-6)
        self.r_q = nn.Linear(dim, self.mid_dim)
        self.x_kv = nn.Linear(dim, 2 * self.mid_dim)
        self.r_proj = nn.Linear(self.mid_dim, dim)

        self.n_x2 = _RMSNorm(dim, eps=1e-6)
        self.n_r2 = _RMSNorm(dim, eps=1e-6)
        self.x_q = nn.Linear(dim, self.mid_dim)
        self.r_kv = nn.Linear(dim, 2 * self.mid_dim)
        self.x_proj = nn.Linear(self.mid_dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        vox_valid: torch.Tensor,
        vox_key_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather voxels -> registers, then broadcast updated registers -> voxels."""
        bsz, mvox, _ = x.shape
        n_reg = r.shape[1]
        nh, hd = self.r_heads, self.hdim_r

        # 1) Gather: R registers attend to all M voxels.
        rq = self.r_q(self.n_r1(r)).view(bsz, n_reg, nh, hd)
        xk, xv = self.x_kv(self.n_x1(x)).view(bsz, mvox, 2, nh, hd).unbind(2)
        rq = F.rms_norm(rq, (hd,), eps=1e-6).transpose(1, 2)
        xk = F.rms_norm(xk, (hd,), eps=1e-6).transpose(1, 2)
        xv = xv.transpose(1, 2)
        r_upd = F.scaled_dot_product_attention(rq, xk, xv, attn_mask=vox_key_mask)
        has_vox = vox_valid.any(dim=1, keepdim=True).unsqueeze(-1).to(r.dtype)
        r = r + has_vox * self.r_proj(
            r_upd.transpose(1, 2).reshape(bsz, n_reg, self.mid_dim)
        )

        # 2) Broadcast: all M voxels attend to R updated registers.
        xq = self.x_q(self.n_x2(x)).view(bsz, mvox, nh, hd)
        rk, rv = self.r_kv(self.n_r2(r)).view(bsz, n_reg, 2, nh, hd).unbind(2)
        xq = F.rms_norm(xq, (hd,), eps=1e-6).transpose(1, 2)
        rk = F.rms_norm(rk, (hd,), eps=1e-6).transpose(1, 2)
        rv = rv.transpose(1, 2)
        x_upd = F.scaled_dot_product_attention(xq, rk, rv)
        x = x + vox_valid.unsqueeze(-1).to(x.dtype) * self.x_proj(
            x_upd.transpose(1, 2).reshape(bsz, mvox, self.mid_dim)
        )
        return x, r


class SparseVoxelEncoder(nn.Module):
    """M1: Fine 5 mm Morton shifted-window + global registers + 48^3 coarse 3D U-Net."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        self.rope = RoPE3D(config.dim // config.heads)
        self.coarse_unet = CoarseConv3dUNet(config)
        self.fine_mlp = _mlp(config.fine_in_dim + config.coarse_out_dim, config.dim)
        self.blocks = nn.ModuleList(
            [
                SelfAttnRoPEBlock(config.dim, config.heads, config.mlp_ratio)
                for _ in range(config.enc_layers)
            ]
        )
        self.num_register_tokens = int(config.num_register_tokens)
        if self.num_register_tokens > 0:
            self.reg_tokens = nn.Parameter(
                torch.randn(1, self.num_register_tokens, config.dim) * 0.02
            )
            self.reg_bridges = nn.ModuleList(
                [
                    RegisterBridge(config.dim, config.heads)
                    for _ in range(config.enc_layers)
                ]
            )
            self.reg_norm = _RMSNorm(config.dim, eps=1e-6)
            self.global_fuse = _mlp(3 * config.dim, config.dim)
        else:
            self.global_fuse = _mlp(2 * config.dim, config.dim)
        self.out_norm = _RMSNorm(config.dim, eps=1e-6)
        self.dt_mlp = _mlp(4, config.dim)

    def _build_coarse_grid_from_pts(
        self,
        pts: torch.Tensor,
        val: torch.Tensor,
        vis: torch.Tensor | None,
    ) -> torch.Tensor:
        """Vectorized GPU scatter of multi-frame points into `[B, C_in, G, G, G]`."""
        cfg = self.config
        bsz, win_l, npts, _ = pts.shape
        g = cfg.coarse_grid_size
        dev = pts.device
        cell = (2.0 * cfg.coarse_half) / float(g)
        assert cfg.coarse_in_dim is not None
        c_in = cfg.coarse_in_dim

        with torch.amp.autocast(dev.type, enabled=False):
            val_f = val.reshape(bsz, win_l * npts).bool()
            pts_f = torch.where(
                val_f[..., None], pts.reshape(bsz, win_l * npts, 3).float(), 0.0
            )
            in_b = val_f & (pts_f.abs().amax(dim=-1) < cfg.coarse_half)
            ijk = torch.floor((pts_f + cfg.coarse_half) / cell).long().clamp(0, g - 1)
            lin = (ijk[..., 0] * g + ijk[..., 1]) * g + ijk[..., 2]  # [B, L*N]

            # Build per-point channels: frame one-hot (L) + visibility (3) + count (1).
            t_oh = (
                F.one_hot(torch.arange(win_l, device=dev), num_classes=win_l)
                .float()
                .view(1, win_l, 1, win_l)
                .expand(bsz, win_l, npts, win_l)
                .reshape(bsz, win_l * npts, win_l)
            )
            if vis is not None:
                vis_f = torch.where(
                    in_b[..., None], vis.reshape(bsz, win_l * npts, 3).float(), 0.0
                )
            else:
                vis_f = torch.zeros(
                    (bsz, win_l * npts, 3), device=dev, dtype=torch.float32
                )
                vis_f[..., 1] = 1.0
            cnt_f = torch.ones((bsz, win_l * npts, 1), device=dev, dtype=torch.float32)
            ch = torch.cat((t_oh, vis_f, cnt_f), dim=-1)
            if ch.shape[-1] < c_in:
                ch = F.pad(ch, (0, c_in - ch.shape[-1]))
            elif ch.shape[-1] > c_in:
                ch = ch[..., :c_in]
            ch = torch.where(in_b[..., None], ch, 0.0)

            grid = torch.zeros((bsz, c_in, g * g * g), device=dev, dtype=torch.float32)
            grid.scatter_add_(
                2, lin.unsqueeze(1).expand(bsz, c_in, -1), ch.transpose(1, 2)
            )
            # Normalize occupancy/visibility channels smoothly without syncs.
            grid[:, :win_l] = grid[:, :win_l].clamp(0.0, 1.0)
            if c_in >= win_l + 4:
                cnt_c = grid[:, win_l + 3 : win_l + 4].clamp_min(1.0)
                grid[:, win_l : win_l + 3] = grid[:, win_l : win_l + 3] / cnt_c
                grid[:, win_l + 3 : win_l + 4] = torch.log1p(
                    grid[:, win_l + 3 : win_l + 4]
                )
            return grid.view(bsz, c_in, g, g, g)

    def _extract_voxels_and_coarse(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve `(vox_feats, vox_centers, vox_valid, coarse_grid)` from batch."""
        cfg = self.config
        if "voxel_centers" in batch and "voxel_feats" in batch:
            vox_centers_raw = batch["voxel_centers"].float()
            vox_valid = batch.get(
                "voxel_valid",
                torch.ones(vox_centers_raw.shape[:2], device=vox_centers_raw.device),
            ).bool()
            vox_centers = torch.where(vox_valid[..., None], vox_centers_raw, 0.0)
            vox_feats = torch.where(
                vox_valid[..., None], batch["voxel_feats"].float(), 0.0
            )
            if "coarse_grid" in batch:
                coarse_grid = batch["coarse_grid"].float()
            elif "scene_pts_hist" in batch:
                pts, _, val = _extract_scene_point_history(batch, cfg.hist_len)
                coarse_grid = self._build_coarse_grid_from_pts(
                    pts, val, batch.get("scene_vis_hist")
                )
            else:
                coarse_grid = self._build_coarse_grid_from_pts(
                    vox_centers.unsqueeze(1).expand(-1, cfg.hist_len, -1, -1),
                    vox_valid.unsqueeze(1).expand(-1, cfg.hist_len, -1),
                    None,
                )
            return vox_feats, vox_centers, vox_valid, coarse_grid

        pts, nrm, val = _extract_scene_point_history(batch, cfg.hist_len)
        bsz, win_l, npts, _ = pts.shape
        dev = pts.device
        vis = batch.get("scene_vis_hist")
        with torch.amp.autocast(dev.type, enabled=False):
            pts_safe = torch.where(val[..., None], pts, 0.0)
            nrm_safe = torch.where(val[..., None], nrm, 0.0)
            pts_flat = pts_safe.reshape(bsz, win_l * npts, 3)
            val_flat = val.reshape(bsz, win_l * npts)
            t_oh = (
                F.one_hot(torch.arange(win_l, device=dev), num_classes=win_l)
                .float()
                .view(1, win_l, 1, win_l)
                .expand(bsz, win_l, npts, win_l)
                .reshape(bsz, win_l * npts, win_l)
            )
            if vis is not None:
                vis_flat = torch.where(
                    val_flat[..., None], vis.reshape(bsz, win_l * npts, 3).float(), 0.0
                )
            else:
                vis_flat = torch.zeros(
                    (bsz, win_l * npts, 3), device=dev, dtype=torch.float32
                )
                vis_flat[..., 1] = 1.0
            feats_in = torch.cat(
                (nrm_safe.reshape(bsz, win_l * npts, 3), vis_flat, t_oh), dim=-1
            )
            vox = morton3d_sort_voxels(
                pts_flat,
                val_flat,
                voxel_size=cfg.fine_voxel_size,
                max_voxels=cfg.max_fine_voxels,
                core_half=cfg.fine_core_half,
                feats=feats_in,
                priority_mask=(pts_flat[..., 2] > 0.012),
            )
            vf = vox["voxel_feats"]
            v_nrm = vf[..., :3]
            v_nrm = v_nrm / v_nrm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_vis = vf[..., 3:6]
            v_occ = (vf[..., 6 : 6 + win_l] * vox["voxel_counts"][..., None]).clamp(
                0.0, 1.0
            )
            vox_valid = vox["voxel_valid"]
            vox_centers = torch.where(vox_valid[..., None], vox["voxel_centers"], 0.0)
            sub_off = torch.where(
                vox_valid[..., None], vox["subvoxel_offset"] / cfg.fine_voxel_size, 0.0
            )
            vox_feats = torch.where(
                vox_valid[..., None],
                torch.cat(
                    (vox_centers[..., 2:3], sub_off, v_nrm, v_vis, v_occ), dim=-1
                ),
                0.0,
            )
            coarse_grid = (
                batch["coarse_grid"].float()
                if "coarse_grid" in batch
                else self._build_coarse_grid_from_pts(pts_safe, val, vis)
            )
            return vox_feats, vox_centers, vox_valid, coarse_grid

    def _prepare_window_tables(
        self,
        pos: torch.Tensor,
        valid: torch.Tensor,
        attn_dtype: torch.dtype,
        *,
        shifted: bool,
    ) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute padded window 3D-RoPE tables and key masks once per parity."""
        bsz, mvox, _ = pos.shape
        win = self.config.window_size
        pad_left = (win // 2) if shifted else 0
        rem = (mvox + pad_left) % win
        pad_right = (win - rem) % win
        if pad_left > 0 or pad_right > 0:
            pos_p = F.pad(pos, (0, 0, pad_left, pad_right))
            val_p = F.pad(valid, (pad_left, pad_right), value=False)
        else:
            pos_p, val_p = pos, valid
        n_win = pos_p.shape[1] // win
        pw = pos_p.reshape(bsz * n_win, win, 3)
        vw = val_p.reshape(bsz * n_win, win)
        cos, sin = self.rope.cos_sin(
            pw, vw, self.config.dim // self.config.heads, attn_dtype
        )
        key_mask = _safe_key_mask(vw)[:, None, None, :]
        return pad_left, pad_right, n_win, cos, sin, key_mask, vw

    def _window_block(
        self,
        blk: SelfAttnRoPEBlock,
        x: torch.Tensor,
        tables: tuple[
            int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
    ) -> torch.Tensor:
        """Apply one non-shifted or half-shifted Morton window FlashAttention block."""
        bsz, mvox, dim = x.shape
        win = self.config.window_size
        pad_left, pad_right, n_win, cos, sin, key_mask, vw = tables
        x_p = (
            F.pad(x, (0, 0, pad_left, pad_right))
            if (pad_left > 0 or pad_right > 0)
            else x
        )
        xw = x_p.reshape(bsz * n_win, win, dim)
        yw = blk(xw, cos, sin, key_mask=key_mask) * vw.unsqueeze(-1).to(xw.dtype)
        y = yw.reshape(bsz, n_win * win, dim)
        return y[:, pad_left : pad_left + mvox]

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Encode Morton 5 mm fine voxels + registers + 48^3 coarse 3D U-Net."""
        cfg = self.config
        vox_feats, vox_centers, vox_valid, coarse_grid = (
            self._extract_voxels_and_coarse(batch)
        )
        bsz = vox_centers.shape[0]
        dev = vox_centers.device
        dt_feat = _extract_dt_feat(batch, bsz, dev)
        w_dtype = self.fine_mlp[0].weight.dtype
        coarse_vol, coarse_global = self.coarse_unet(coarse_grid.to(w_dtype))
        coarse_at_vox = _sample_coarse_vol(coarse_vol, vox_centers, cfg.coarse_half)

        fine_in = torch.cat((vox_feats.to(coarse_at_vox.dtype), coarse_at_vox), dim=-1)
        x = self.fine_mlp(fine_in) * vox_valid.unsqueeze(-1).to(coarse_at_vox.dtype)
        attn_dtype = resolve_attn_dtype(x)
        even_tables = self._prepare_window_tables(
            vox_centers, vox_valid, attn_dtype, shifted=False
        )
        odd_tables = (
            self._prepare_window_tables(
                vox_centers, vox_valid, attn_dtype, shifted=True
            )
            if len(self.blocks) > 1
            else even_tables
        )
        if self.num_register_tokens > 0:
            r = self.reg_tokens.to(x.dtype).expand(bsz, -1, -1)
            vox_key_mask = _safe_key_mask(vox_valid)[:, None, None, :]
            for idx, (blk, bridge) in enumerate(zip(self.blocks, self.reg_bridges)):
                x = self._window_block(
                    blk, x, odd_tables if (idx % 2 == 1) else even_tables
                )
                x, r = bridge(x, r, vox_valid, vox_key_mask)
            r = self.reg_norm(r)
        else:
            r = None
            for idx, blk in enumerate(self.blocks):
                x = self._window_block(
                    blk, x, odd_tables if (idx % 2 == 1) else even_tables
                )
        x = self.out_norm(x) * vox_valid.unsqueeze(-1).to(x.dtype)

        vf = vox_valid.float().unsqueeze(-1).to(x.dtype)
        fine_pool = (x * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        if r is not None:
            global_latent = self.global_fuse(
                torch.cat((coarse_global.to(x.dtype), fine_pool, r.mean(dim=1)), dim=-1)
            )
        else:
            global_latent = self.global_fuse(
                torch.cat((coarse_global.to(x.dtype), fine_pool), dim=-1)
            )
        global_latent = global_latent + self.dt_mlp(dt_feat.to(w_dtype)).to(
            global_latent.dtype
        )
        return {
            "scene_tokens": x,
            "scene_pos": vox_centers,
            "scene_valid": vox_valid,
            "global_latent": global_latent,
            "coarse_vol": coarse_vol,
        }


class BoundaryPrimitiveEncoder(nn.Module):
    """Permutation-invariant Set-Attention encoder over `(pts, normals, radii)` primitives."""

    def __init__(
        self, in_dim: int, dim: int, heads: int, mlp_ratio: float = 4.0
    ) -> None:
        super().__init__()
        self.rope = RoPE3D(dim // heads)
        self.pt_mlp = _mlp(in_dim, dim)
        self.set_block = SelfAttnRoPEBlock(dim, heads, mlp_ratio)
        self.norm = _RMSNorm(dim, eps=1e-6)
        self.pool_proj = _mlp(2 * dim, dim)

    def forward(
        self,
        pt_feats: torch.Tensor,
        pts: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, P, F]` boundary primitives into `(per_pt [B, P, D], pooled [B, D])`."""
        w_dtype = self.pt_mlp[0].weight.dtype
        v_bool = valid.to(dtype=torch.bool)
        feats_safe = torch.where(v_bool.unsqueeze(-1), pt_feats, 0.0)
        pts_safe = torch.where(v_bool.unsqueeze(-1), pts.float(), 0.0)
        x = self.pt_mlp(feats_safe.to(w_dtype))
        x = x * v_bool.unsqueeze(-1).to(x.dtype)

        attn_dtype = resolve_attn_dtype(x)
        cos, sin = self.rope.cos_sin(pts_safe, v_bool, self.set_block.hdim, attn_dtype)
        x = self.set_block(
            x, cos, sin, key_mask=_safe_key_mask(v_bool)[:, None, None, :]
        )
        x = self.norm(x) * v_bool.unsqueeze(-1).to(x.dtype)

        vf = v_bool.float().unsqueeze(-1).to(x.dtype)
        has_any = v_bool.any(dim=1, keepdim=True).to(x.dtype)
        p_mean = (x * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        p_max = (
            x.float().masked_fill(~v_bool.unsqueeze(-1), -1e4).amax(dim=1).to(x.dtype)
            * has_any
        )
        pooled = self.pool_proj(torch.cat((p_mean, p_max), dim=-1)) * has_any
        return x, pooled


class BoundaryDynamics(nn.Module):
    """Predicts realized future boundary `B_pred_future [B, H, P, 3]` and saturation witness."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        dim = config.dim
        self.rope = RoPE3D(dim // config.heads)
        # Per-point history input (zero absolute XY): z(1)+nrm(3)+rad(1)+hist_rel(4L)+cmd_err(4L)+val(L).
        hist_pt_dim = 5 + 9 * config.hist_len
        self.hist_enc = BoundaryPrimitiveEncoder(
            hist_pt_dim, dim, config.heads, config.mlp_ratio
        )
        self.cmd_fut_mlp = _mlp(12, dim)
        self.horizon_emb = nn.Embedding(config.horizon, dim)
        self.mode_emb = nn.Embedding(3, dim)
        self.dt_mlp = _mlp(4, dim)
        self.cond_fuse = _mlp(3 * dim, dim)
        self.blocks = nn.ModuleList(
            [
                CoupledDecoderBlock(dim, config.heads, config.mlp_ratio)
                for _ in range(config.boundary_layers)
            ]
        )
        self.out_norm = _RMSNorm(dim, eps=1e-6)
        self.delta_head = _mlp(dim, 3)
        # Zero-init residual head so initial predictions start right at the physics anchor.
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        self.sat_head = _mlp(2 * dim, 4, hidden_dim=dim // 2)

    @staticmethod
    def extract_history(
        batch: dict[str, Any], hist_len: int
    ) -> dict[str, torch.Tensor]:
        """Resolve boundary history `[B, L, P, ...]` and current frame `t`."""
        if "ee_pts_hist" not in batch:
            raise KeyError("Batch must contain 'ee_pts_hist'")
        pts_h = batch["ee_pts_hist"].float()
        bsz, win_l, n_p, _ = pts_h.shape
        dev = pts_h.device
        nrm_h = batch.get("ee_normals_hist", torch.zeros_like(pts_h)).float()
        rad_h = batch.get(
            "ee_radii_hist",
            torch.full((bsz, win_l, n_p), 0.01, device=dev, dtype=torch.float32),
        ).float()
        val_h = batch.get(
            "ee_valid_hist", torch.ones((bsz, win_l, n_p), device=dev)
        ).bool()
        cmd_h = batch.get("ee_pts_cmd_hist", pts_h).float()

        win_l = pts_h.shape[1]
        if win_l < hist_len:
            pad_l = hist_len - win_l
            pts_h = torch.cat((pts_h[:, :1].expand(-1, pad_l, -1, -1), pts_h), dim=1)
            cmd_h = torch.cat((cmd_h[:, :1].expand(-1, pad_l, -1, -1), cmd_h), dim=1)
            nrm_h = torch.cat((nrm_h[:, :1].expand(-1, pad_l, -1, -1), nrm_h), dim=1)
            rad_h = torch.cat((rad_h[:, :1].expand(-1, pad_l, -1), rad_h), dim=1)
            val_h = torch.cat(
                (torch.zeros_like(val_h[:, :1]).expand(-1, pad_l, -1), val_h), dim=1
            )
        elif win_l > hist_len:
            pts_h = pts_h[:, -hist_len:]
            cmd_h = cmd_h[:, -hist_len:]
            nrm_h = nrm_h[:, -hist_len:]
            rad_h = rad_h[:, -hist_len:]
            val_h = val_h[:, -hist_len:]

        return {
            "pts_hist": pts_h,
            "cmd_hist": cmd_h,
            "nrm_hist": nrm_h,
            "rad_hist": rad_h,
            "val_hist": val_h,
            "pts_cur": pts_h[:, -1],
            "nrm_cur": nrm_h[:, -1],
            "rad_cur": rad_h[:, -1],
            "val_cur": val_h[:, -1],
        }

    def prepare_scene_kv(
        self, scene_mem: dict[str, Any]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Pre-project scene + global-anchor KV per boundary block for candidate reuse."""
        return _project_scene_kv(
            self.blocks, self.rope, self.config.dim // self.config.heads, scene_mem
        )

    def forward(
        self,
        scene_mem: dict[str, Any],
        batch: dict[str, Any],
        *,
        apply_cmd_dropout: bool | None = None,
        scene_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        ee_cmd_future_override: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict future realized boundary points and 4D saturation witness."""
        cfg = self.config
        hist = self.extract_history(batch, cfg.hist_len)
        pts_h, cmd_h = hist["pts_hist"], hist["cmd_hist"]
        nrm_cur, rad_cur, val_cur = hist["nrm_cur"], hist["rad_cur"], hist["val_cur"]
        pts_cur, val_h = hist["pts_cur"], hist["val_hist"]
        bsz, n_p, _ = pts_cur.shape
        hor = cfg.horizon
        dev = pts_cur.device

        mode = batch["cond_mode"].to(device=dev, dtype=torch.long).reshape(bsz)
        is_passive = mode == COND_PASSIVE
        is_interv = mode == COND_INTERVENTIONAL

        do_drop = (
            self.training if apply_cmd_dropout is None else bool(apply_cmd_dropout)
        ) and (cfg.cmd_dropout_prob > 0.0)
        if do_drop:
            cmd_dropped = (
                torch.rand((bsz,), device=dev) < cfg.cmd_dropout_prob
            ) & is_interv
        else:
            cmd_dropped = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        use_cmd = is_interv & (~cmd_dropped)
        eff_mode = torch.where(
            is_passive,
            torch.full_like(mode, COND_PASSIVE),
            torch.where(
                use_cmd,
                torch.full_like(mode, COND_INTERVENTIONAL),
                torch.full_like(mode, COND_OBSERVATIONAL),
            ),
        )

        # Resolve future command U = B_cmd[t+1:t+H] (zeroed unless use_cmd is True).
        src_cmd = (
            ee_cmd_future_override if ee_cmd_future_override is not None else batch
        )
        zeros_fut = torch.zeros((bsz, hor, n_p, 3), device=dev, dtype=torch.float32)
        cmd_pts_f = src_cmd.get("ee_pts_cmd_future", zeros_fut).to(
            device=dev, dtype=torch.float32
        )
        cmd_nrm_f = src_cmd.get(
            "ee_normals_cmd_future", nrm_cur[:, None].expand(bsz, hor, n_p, 3)
        ).to(device=dev, dtype=torch.float32)
        cmd_rad_f = src_cmd.get(
            "ee_radii_cmd_future", rad_cur[:, None].expand(bsz, hor, n_p)
        ).to(device=dev, dtype=torch.float32)
        cmd_val_f = src_cmd.get(
            "ee_valid_cmd_future", val_cur[:, None].expand(bsz, hor, n_p)
        ).to(device=dev, dtype=torch.bool)

        with torch.amp.autocast(dev.type, enabled=False):
            active_b = ~is_passive
            val_cur_m = val_cur & active_b[:, None]
            val_h_m = val_h & active_b[:, None, None]
            pts_cur_m = torch.where(val_cur_m[..., None], pts_cur, 0.0)
            nrm_cur_m = torch.where(val_cur_m[..., None], nrm_cur, 0.0)
            rad_cur_m = torch.where(val_cur_m, rad_cur, 0.0)

            pts_h_m = torch.where(val_h_m[..., None], pts_h, 0.0)
            cmd_h_val = val_h_m & use_cmd[:, None, None]
            cmd_h_m = torch.where(cmd_h_val[..., None], cmd_h, 0.0)
            hist_diff = torch.where(
                val_h_m[..., None], pts_h_m - pts_cur_m[:, None, :, :], 0.0
            )
            hist_rel = torch.where(
                val_h_m[..., None], bounded_rel_vec(hist_diff, 0.05), 0.0
            )
            cmd_diff = torch.where(cmd_h_val[..., None], cmd_h_m - pts_h_m, 0.0)
            cmd_err = torch.where(
                cmd_h_val[..., None], bounded_rel_vec(cmd_diff, 0.08), 0.0
            )
            if self.training:
                # 40% random cmd_err dropout prevents overfitting MuJoCo PD stiffness.
                drop_cerr = torch.rand((bsz, 1, 1, 1), device=dev) < 0.40
                cmd_err = torch.where(drop_cerr, torch.zeros_like(cmd_err), cmd_err)

            hist_pt_in = torch.cat(
                (
                    pts_cur_m[..., 2:3],
                    nrm_cur_m,
                    rad_cur_m.unsqueeze(-1),
                    hist_rel.permute(0, 2, 1, 3).reshape(bsz, n_p, 4 * cfg.hist_len),
                    cmd_err.permute(0, 2, 1, 3).reshape(bsz, n_p, 4 * cfg.hist_len),
                    val_h_m.permute(0, 2, 1).float(),
                ),
                dim=-1,
            )

            bnd_val_fut = (
                torch.where(use_cmd[:, None, None], cmd_val_f, val_cur_m[:, None, :])
                & active_b[:, None, None]
            )
            u_mask4 = (use_cmd[:, None, None] & bnd_val_fut).unsqueeze(-1)
            cmd_pts_f_m = torch.where(u_mask4, cmd_pts_f, 0.0)
            cmd_delta = torch.where(
                u_mask4, cmd_pts_f_m - pts_cur_m[:, None, :, :], 0.0
            )
            cmd_nrm_m = torch.where(u_mask4, cmd_nrm_f, nrm_cur_m[:, None, :, :])
            cmd_rad_m = torch.where(
                u_mask4.squeeze(-1), cmd_rad_f, rad_cur_m[:, None, :]
            )
            cmd_in = torch.cat(
                (
                    cmd_delta,
                    bounded_rel_vec(cmd_delta, 0.05),
                    cmd_nrm_m,
                    cmd_rad_m.unsqueeze(-1),
                    u_mask4.float(),
                ),
                dim=-1,
            )
            # Physics anchor: commanded future pose on INT; damped constant-vel B1 on OBS.
            if pts_h_m.shape[1] >= 2:
                v_ok = (val_h_m[:, -1] & val_h_m[:, -2])[..., None]
                v_ee = torch.where(
                    v_ok, (pts_h_m[:, -1] - pts_h_m[:, -2]).clamp(-0.06, 0.06), 0.0
                )
            else:
                v_ee = torch.zeros_like(pts_cur_m)
            h_mult = torch.arange(1, hor + 1, device=dev, dtype=torch.float32).view(
                1, hor, 1, 1
            )
            obs_anchor = pts_cur_m[:, None, :, :] + h_mult * v_ee[:, None, :, :]
            base_pos = torch.where(
                bnd_val_fut[..., None],
                torch.where(u_mask4, cmd_pts_f_m, obs_anchor),
                0.0,
            )
            dt_feat = _extract_dt_feat(batch, bsz, dev)

        p_hist, g_hist = self.hist_enc(hist_pt_in, pts_cur_m, val_cur_m)
        w_dtype = self.cmd_fut_mlp[0].weight.dtype
        h_ids = torch.arange(hor, device=dev)
        q_hp = (
            p_hist[:, None, :, :]
            + self.cmd_fut_mlp(cmd_in.to(w_dtype)).to(p_hist.dtype)
            + self.horizon_emb(h_ids)[None, :, None, :].to(p_hist.dtype)
        )
        q_hp = q_hp * bnd_val_fut.unsqueeze(-1).to(q_hp.dtype)

        # Broadcast scene memory / KV cache if batch size > scene batch size (e.g. C candidates).
        sc_bsz = scene_mem["global_latent"].shape[0]
        reps = bsz // sc_bsz
        if reps * sc_bsz != bsz:
            raise ValueError(
                f"Batch size {bsz} is not a multiple of scene batch {sc_bsz}"
            )
        glob_sc = _repeat_batch(scene_mem["global_latent"], reps).to(q_hp.dtype)
        sc_val = _repeat_batch(scene_mem["scene_valid"], reps)
        if scene_kv_cache is None:
            scene_kv_cache = self.prepare_scene_kv(scene_mem)

        cond = self.cond_fuse(
            torch.cat(
                (
                    glob_sc,
                    g_hist.to(q_hp.dtype),
                    self.mode_emb(eff_mode).to(q_hp.dtype),
                ),
                dim=-1,
            )
        ) + self.dt_mlp(dt_feat.to(w_dtype)).to(q_hp.dtype)

        seq_hp = hor * n_p
        x = q_hp.reshape(bsz, seq_hp, cfg.dim)
        # Target-pose 3D-RoPE queries scene obstacles AT predicted/commanded future contact pose.
        pos_hp = base_pos.reshape(bsz, seq_hp, 3)
        val_hp = bnd_val_fut.reshape(bsz, seq_hp)
        attn_dtype = resolve_attn_dtype(x)
        q_cos, q_sin = self.rope.cos_sin(
            pos_hp, val_hp, cfg.dim // cfg.heads, attn_dtype
        )
        q_key_mask = _safe_key_mask(val_hp)[:, None, None, :]
        m_valid = torch.cat(
            (sc_val, torch.ones((bsz, 1), device=dev, dtype=torch.bool)), dim=1
        )
        m_key_mask = m_valid[:, None, None, :]

        for blk, (sk, sv) in zip(self.blocks, scene_kv_cache):
            mem_kv = (_repeat_batch(sk, reps), _repeat_batch(sv, reps))
            x = blk(
                x,
                cond,
                q_cos,
                q_sin,
                mem_kv,
                q_key_mask=q_key_mask,
                m_key_mask=m_key_mask,
            )
        x = self.out_norm(x).reshape(bsz, hor, n_p, cfg.dim)
        x = x * bnd_val_fut.unsqueeze(-1).to(x.dtype)

        res_delta = self.delta_head(x).float() / cfg.disp_scale
        ee_pred = torch.where(bnd_val_fut[..., None], base_pos + res_delta, 0.0)

        vf = bnd_val_fut.float().unsqueeze(-1).to(x.dtype)
        has_h = bnd_val_fut.any(dim=2, keepdim=True).to(x.dtype)
        h_mean = (x * vf).sum(dim=2) / vf.sum(dim=2).clamp_min(1.0)
        h_max = (
            x.float()
            .masked_fill(~bnd_val_fut.unsqueeze(-1), -1e4)
            .amax(dim=2)
            .to(x.dtype)
            * has_h
        )
        sat = self.sat_head(torch.cat((h_mean, h_max), dim=-1)).float() * has_h.float()

        return {
            "ee_pts_pred_future": ee_pred,
            "saturation_witness": sat,
            "bnd_valid_future": bnd_val_fut,
            "bnd_normals_future": cmd_nrm_m,
            "bnd_radii_future": cmd_rad_m,
            "pts_cur": pts_cur_m,
            "nrm_cur": nrm_cur_m,
            "rad_cur": rad_cur_m,
            "val_cur": val_cur_m,
            "cmd_dropped": cmd_dropped,
            "eff_mode": eff_mode,
        }


class MotionSlotHead(nn.Module):
    """M2: K=8 competitive Slot-Attention motion slots (2 iters) + capped residual."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        dim = config.dim
        k_slots = config.num_motion_slots
        self.k_slots = k_slots
        self.slot_queries = nn.Parameter(torch.randn(1, k_slots, dim) * 0.02)
        self.slot_n_q = _RMSNorm(dim, eps=1e-6)
        self.slot_n_k = _RMSNorm(dim, eps=1e-6)
        self.slot_q = nn.Linear(dim, dim)
        self.slot_k = nn.Linear(dim, dim)
        self.slot_v = nn.Linear(dim, dim)
        self.slot_out = _mlp(2 * dim, dim)
        self.slot_final_norm = _RMSNorm(dim, eps=1e-6)
        self.twist_head = _mlp(dim, 6 * config.horizon)
        self.assign_q = nn.Linear(dim, dim)
        self.assign_k = nn.Linear(dim, dim)
        self.res_head = _mlp(dim, 3 * config.horizon)

    def forward(
        self,
        h_q: torch.Tensor,
        query_pts: torch.Tensor,
        query_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Decompose predicted motion via competitive 2-iter Slot Attention + capped residual."""
        cfg = self.config
        bsz, nq, dim = h_q.shape
        hor = cfg.horizon
        k_s = self.k_slots
        scale = 1.0 / math.sqrt(float(dim))

        # 1) Competitive Slot Attention along dim=1 (slots), 2 iterations (zero obj_id used).
        sk = self.slot_k(self.slot_n_k(h_q))  # [B, Q, D]
        sv = self.slot_v(h_q)  # [B, Q, D]
        q_mask_f = query_valid.to(dtype=torch.bool).float().unsqueeze(1)  # [B, 1, Q]
        slots = self.slot_queries.to(h_q.dtype).expand(bsz, -1, -1)  # [B, K, D]
        for _ in range(2):
            sq = self.slot_q(self.slot_n_q(slots))  # [B, K, D]
            logits = torch.bmm(sq, sk.transpose(1, 2)) * scale  # [B, K, Q]
            attn_k = torch.softmax(logits.float(), dim=1) * q_mask_f
            attn_norm = attn_k / attn_k.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            updates = torch.bmm(attn_norm.to(sv.dtype), sv)  # [B, K, D]
            slots = slots + self.slot_out(torch.cat((slots, updates), dim=-1))
        s_lat = self.slot_final_norm(slots)

        # 2) Soft point-to-slot assignment weights w_ik: [B, Q, K].
        w_logits = (
            torch.bmm(self.assign_q(h_q), self.assign_k(s_lat).transpose(1, 2)) * scale
        )
        w_ik = torch.softmax(w_logits.float(), dim=-1)  # [B, Q, K]

        twist_raw = self.twist_head(s_lat).float().reshape(bsz, k_s, hor, 6)
        res_raw = self.res_head(h_q).float().reshape(bsz, nq, hor, 3)

        # 3) Shared slot centroids c_k (eliminates single-point self-pivot degeneracy!).
        with torch.amp.autocast(h_q.device.type, enabled=False):
            qv_bool = query_valid.to(dtype=torch.bool)
            pts = torch.where(qv_bool[..., None], query_pts.float(), 0.0)
            w_val = w_ik * qv_bool.float().unsqueeze(-1)
            w_sum = w_val.sum(dim=1).clamp_min(1e-6)  # [B, K]
            c_k = torch.einsum("bqk,bqd->bkd", w_val, pts) / w_sum.unsqueeze(
                -1
            )  # [B, K, 3]

            # 4) Shared se(3) twists (omega, trans) per slot & horizon via Rodrigues exp_so3.
            omega = math.pi * torch.tanh(twist_raw[..., :3] / math.pi)
            trans = twist_raw[..., 3:] / cfg.disp_scale
            rot = exp_so3(omega)  # [B, K, H, 3, 3]

            rel = pts[:, :, None, :] - c_k[:, None, :, :]  # [B, Q, K, 3]
            rot_rel = torch.einsum("bkhij,bqkj->bqkhi", rot, rel)
            disp_rigid_k = (rot_rel - rel[:, :, :, None, :]) + trans[:, None, :, :, :]
            disp_rigid = torch.einsum("bqk,bqkhd->bqhd", w_ik, disp_rigid_k)

            # 5) Capped per-point residual eps_i (|eps_i| <= slot_residual_cap_m = 15 mm).
            eps_i = cfg.slot_residual_cap_m * torch.tanh(res_raw)
            pred_m = (disp_rigid + eps_i) * query_valid.float()[:, :, None, None]

        return {
            "pred_m": pred_m,
            "slot_weights": w_ik,
            "slot_centroids": c_k,
            "slot_omega": omega,
            "slot_trans": trans,
            "slot_residual": eps_i,
        }


class QueryDynamicsDecoder(nn.Module):
    """Coupled 4-layer 3D-RoPE decoder (ZERO mode_emb, ZERO sat_proj, ZERO XY beacon)."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        dim = config.dim
        self.rope = RoPE3D(dim // config.heads)

        # Query input: z-height(1) + normal(3) [+ x_t(3H) for CFM] [+ coarse_out_dim for M1].
        q_in_dim = 4 + (3 * config.horizon if config.objective == "cfm" else 0)
        if config.encoder_type == "m1_sparse_voxel":
            q_in_dim += config.coarse_out_dim
        self.q_in_mlp = _mlp(q_in_dim, dim)

        self.bnd_tok_mlp = _mlp(12, dim)
        # horizon + 1 slots: h=0 current frame t, h=1..H future frames t+1..t+H.
        self.horizon_emb = nn.Embedding(config.horizon + 1, dim)
        self.dt_mlp = _mlp(4, dim)
        if config.objective == "cfm":
            self.t_mlp = _mlp(dim, dim)
        self.cond_fuse = _mlp(3 * dim, dim)

        self.blocks = nn.ModuleList(
            [
                CoupledDecoderBlock(dim, config.heads, config.mlp_ratio)
                for _ in range(config.dec_layers)
            ]
        )
        self.out_norm = _RMSNorm(dim, eps=1e-6)
        if config.use_motion_slots:
            self.slot_head = MotionSlotHead(config)
        else:
            self.disp_head = _mlp(dim, 3 * config.horizon)

    def prepare_scene_kv(
        self, scene_mem: dict[str, Any]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Pre-project `[scene_tokens, global_anchor]` KV once per decoder layer."""
        return _project_scene_kv(
            self.blocks, self.rope, self.config.dim // self.config.heads, scene_mem
        )

    def prepare_boundary_kv(
        self,
        bnd_pts_fut: torch.Tensor,
        bnd_nrm_fut: torch.Tensor,
        bnd_rad_fut: torch.Tensor,
        bnd_val_fut: torch.Tensor,
        pts_cur: torch.Tensor,
        nrm_cur: torch.Tensor | None = None,
        rad_cur: torch.Tensor | None = None,
        val_cur: torch.Tensor | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        """Encode current ``t=0`` + future ``t+1..t+H`` boundary tokens once across NFE steps."""
        cfg = self.config
        bsz, hor, n_p, _ = bnd_pts_fut.shape
        dev = bnd_pts_fut.device
        with torch.amp.autocast(dev.type, enabled=False):
            p0 = pts_cur.float()
            n0 = (
                torch.zeros_like(p0)
                if nrm_cur is None
                else nrm_cur.to(device=dev, dtype=torch.float32)
            )
            r0 = (
                torch.full((bsz, n_p), 0.01, device=dev, dtype=torch.float32)
                if rad_cur is None
                else rad_cur.to(device=dev, dtype=torch.float32)
            )
            v0 = (
                bnd_val_fut[:, 0].bool()
                if val_cur is None
                else val_cur.to(device=dev, dtype=torch.bool)
            )

            all_pts = torch.cat((p0[:, None], bnd_pts_fut.float()), dim=1)
            all_nrm = torch.cat((n0[:, None], bnd_nrm_fut.float()), dim=1)
            all_rad = torch.cat((r0[:, None], bnd_rad_fut.float()), dim=1)
            all_val = torch.cat((v0[:, None], bnd_val_fut.bool()), dim=1)
            hor_tot = hor + 1

            delta = torch.where(all_val[..., None], all_pts - p0[:, None], 0.0)
            b_in = torch.cat(
                (
                    delta,
                    bounded_rel_vec(delta, 0.05),
                    torch.where(all_val[..., None], all_nrm, 0.0),
                    torch.where(all_val, all_rad, 0.0).unsqueeze(-1),
                    all_val.float().unsqueeze(-1),
                ),
                dim=-1,
            )
            b_pos = torch.where(all_val[..., None], all_pts, 0.0).reshape(
                bsz, hor_tot * n_p, 3
            )
            b_val = all_val.reshape(bsz, hor_tot * n_p)

        w_dtype = self.bnd_tok_mlp[0].weight.dtype
        h_ids = torch.arange(hor_tot, device=dev)
        b_tok = self.bnd_tok_mlp(b_in.to(w_dtype)) + self.horizon_emb(h_ids)[
            None, :, None, :
        ].to(w_dtype)
        b_tok = (b_tok * all_val[..., None].to(b_tok.dtype)).reshape(
            bsz, hor_tot * n_p, cfg.dim
        )

        cos, sin = self.rope.cos_sin(
            b_pos, b_val, cfg.dim // cfg.heads, resolve_attn_dtype(b_tok)
        )
        b_kvs = [blk.project_kv(b_tok, cos, sin) for blk in self.blocks]
        vf = b_val.float().unsqueeze(-1).to(b_tok.dtype)
        b_pool = (b_tok * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        return b_kvs, b_val, b_pool

    def forward(
        self,
        scene_mem: dict[str, Any],
        query_pts: torch.Tensor,
        query_normals: torch.Tensor,
        query_valid: torch.Tensor,
        bnd_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        bnd_val_flat: torch.Tensor,
        bnd_pool: torch.Tensor,
        dt_feat: torch.Tensor,
        *,
        scene_kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        coarse_q_feat: torch.Tensor | None = None,
        x_t: torch.Tensor | None = None,
        t_cfm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode coupled 3D motion field for query points."""
        cfg = self.config
        bsz, nq, _ = query_pts.shape
        dev = query_pts.device
        qv = query_valid.to(device=dev, dtype=torch.bool)

        with torch.amp.autocast(dev.type, enabled=False):
            qp = torch.where(qv[..., None], query_pts.float(), 0.0)
            qn = torch.where(qv[..., None], query_normals.float(), 0.0)
            parts = [qp[..., 2:3], qn]
            if cfg.objective == "cfm":
                if x_t is None:
                    raise ValueError("CFM decoder requires noisy trajectory x_t")
                parts.append(x_t.float().reshape(bsz, nq, 3 * cfg.horizon))
            q_in = torch.cat(parts, dim=-1)

        w_dtype = self.q_in_mlp[0].weight.dtype
        if cfg.encoder_type == "m1_sparse_voxel":
            if coarse_q_feat is None:
                coarse_vol = scene_mem["coarse_vol"]
                reps_c = bsz // coarse_vol.shape[0]
                c_feat = _sample_coarse_vol(
                    _repeat_batch(coarse_vol, reps_c), qp, cfg.coarse_half
                )
            else:
                c_feat = coarse_q_feat.to(w_dtype)
            q_tok = self.q_in_mlp(torch.cat((q_in.to(c_feat.dtype), c_feat), dim=-1))
        else:
            q_tok = self.q_in_mlp(q_in.to(w_dtype))

        q_tok = q_tok * qv[..., None].to(q_tok.dtype)

        sc_bsz = scene_mem["global_latent"].shape[0]
        reps_sc = bsz // sc_bsz
        b_bsz = bnd_val_flat.shape[0]
        reps_b = bsz // b_bsz

        glob_sc = _repeat_batch(scene_mem["global_latent"], reps_sc).to(q_tok.dtype)
        sc_val = _repeat_batch(scene_mem["scene_valid"], reps_sc)
        b_val = _repeat_batch(bnd_val_flat, reps_b)
        b_pool_r = _repeat_batch(bnd_pool, reps_b).to(q_tok.dtype)
        dt_r = _repeat_batch(dt_feat, reps_b)
        dt_emb = self.dt_mlp(dt_r.to(w_dtype)).to(q_tok.dtype)

        cond = self.cond_fuse(torch.cat((glob_sc, b_pool_r, dt_emb), dim=-1))
        if cfg.objective == "cfm":
            if t_cfm is None:
                raise ValueError("CFM decoder requires flow time t_cfm")
            cond = cond + self.t_mlp(
                _sinusoidal_t_embed(t_cfm, cfg.dim).to(w_dtype)
            ).to(cond.dtype)

        attn_dtype = resolve_attn_dtype(q_tok)
        q_cos, q_sin = self.rope.cos_sin(qp, qv, cfg.dim // cfg.heads, attn_dtype)
        q_key_mask = _safe_key_mask(qv)[:, None, None, :]
        m_valid = torch.cat(
            (sc_val, torch.ones((bsz, 1), device=dev, dtype=torch.bool), b_val), dim=1
        )
        m_key_mask = m_valid[:, None, None, :]

        for blk, (sk, sv), (bk, bv) in zip(self.blocks, scene_kv_cache, bnd_kvs):
            mk = torch.cat(
                (_repeat_batch(sk, reps_sc), _repeat_batch(bk, reps_b)), dim=2
            )
            mv = torch.cat(
                (_repeat_batch(sv, reps_sc), _repeat_batch(bv, reps_b)), dim=2
            )
            q_tok = blk(
                q_tok,
                cond,
                q_cos,
                q_sin,
                (mk, mv),
                q_key_mask=q_key_mask,
                m_key_mask=m_key_mask,
            )
        h_q = self.out_norm(q_tok) * qv[..., None].to(q_tok.dtype)

        out: dict[str, torch.Tensor] = {}
        if cfg.use_motion_slots:
            slot_out = self.slot_head(h_q, qp, qv)
            out["slot_weights"] = slot_out["slot_weights"]
            out["slot_centroids"] = slot_out["slot_centroids"]
            out["slot_omega"] = slot_out["slot_omega"]
            out["slot_trans"] = slot_out["slot_trans"]
            out["pred_disp"] = slot_out["pred_m"]
        else:
            raw = self.disp_head(h_q).float().view(bsz, nq, cfg.horizon, 3)
            out["pred_disp"] = (raw / cfg.disp_scale) * qv.float()[:, :, None, None]
        return out


class Stage1V2Dynamics(nn.Module):
    """Unified Stage 1 V2/V3 3D world-dynamics model with joint boundary/scene decomposition."""

    def __init__(self, config: Stage1V2Config) -> None:
        super().__init__()
        self.config = config
        if config.encoder_type == "m0_point":
            self.encoder: nn.Module = PointFlowEncoder(config)
        else:
            self.encoder = SparseVoxelEncoder(config)
        self.boundary_dynamics = BoundaryDynamics(config)
        self.decoder = QueryDynamicsDecoder(config)

    def encode_scene(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Encode 3D scene once (zero ``obj_id``/``seg_id >= 2``) for candidate reuse."""
        return self.encoder(batch)

    def predict_boundary(
        self,
        scene_mem: dict[str, Any],
        batch: dict[str, Any],
        *,
        apply_cmd_dropout: bool | None = None,
        scene_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        ee_cmd_future_override: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict future realized contact boundary and saturation witness."""
        return self.boundary_dynamics(
            scene_mem,
            batch,
            apply_cmd_dropout=apply_cmd_dropout,
            scene_kv_cache=scene_kv_cache,
            ee_cmd_future_override=ee_cmd_future_override,
        )

    @staticmethod
    def _extract_gt_boundary(
        batch: dict[str, Any],
        nrm_f: torch.Tensor,
        rad_f: torch.Tensor,
        val_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = val_f.device
        gt_pts = batch["ee_pts_obs_future"].to(device=dev, dtype=torch.float32)
        gt_nrm = batch.get("ee_normals_obs_future", nrm_f).to(
            device=dev, dtype=torch.float32
        )
        gt_rad = batch.get("ee_radii_obs_future", rad_f).to(
            device=dev, dtype=torch.float32
        )
        gt_val = (
            batch.get("ee_valid_obs_future", val_f).to(device=dev, dtype=torch.bool)
            & val_f
        )
        return gt_pts, gt_nrm, gt_rad, gt_val

    def _select_future_boundary(
        self,
        bnd_out: dict[str, torch.Tensor],
        batch: dict[str, Any],
        *,
        gt_boundary_mix_prob: float | None = None,
        is_real_obs: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply joint decomposition & 2-level oracle ladder for ``B_future_cond``."""
        cfg = self.config
        pred_pts = bnd_out["ee_pts_pred_future"]
        nrm_f = bnd_out["bnd_normals_future"]
        rad_f = bnd_out["bnd_radii_future"]
        val_f = bnd_out["bnd_valid_future"]
        bsz, dev = pred_pts.shape[0], pred_pts.device

        if cfg.oracle_mode == "gt_future_boundary":
            if "ee_pts_obs_future" not in batch:
                raise KeyError(
                    "oracle_mode='gt_future_boundary' requires 'ee_pts_obs_future' in batch"
                )
            gt_pts, gt_nrm, gt_rad, gt_val = self._extract_gt_boundary(
                batch, nrm_f, rad_f, val_f
            )
            return torch.where(gt_val[..., None], gt_pts, 0.0), gt_nrm, gt_rad, gt_val

        # Default deploy mode: cmd_only. Strictly uses predicted boundary at eval.
        mix_p = (
            cfg.gt_boundary_mix_prob
            if gt_boundary_mix_prob is None
            else float(gt_boundary_mix_prob)
        )
        real_b = (
            is_real_obs.to(device=dev, dtype=torch.bool).reshape(bsz)
            if (is_real_obs is not None and self.training)
            else torch.zeros((bsz,), device=dev, dtype=torch.bool)
        )
        if (not self.training) or ("ee_pts_obs_future" not in batch):
            return pred_pts, nrm_f, rad_f, val_f
        if mix_p <= 0.0 and is_real_obs is None:
            return pred_pts, nrm_f, rad_f, val_f

        gt_pts, gt_nrm, gt_rad, gt_val = self._extract_gt_boundary(
            batch, nrm_f, rad_f, val_f
        )
        with torch.amp.autocast(dev.type, enabled=False):
            if cfg.real_gt_bnd_noise_m > 0.0:
                p_noise = (
                    torch.randn(
                        gt_pts.shape,
                        device=dev,
                        dtype=torch.float32,
                        generator=generator,
                    )
                    * cfg.real_gt_bnd_noise_m
                )
                n_noise = (
                    torch.randn(
                        gt_nrm.shape,
                        device=dev,
                        dtype=torch.float32,
                        generator=generator,
                    )
                    * 0.05
                )
                gt_pts_real = gt_pts + p_noise
                gt_nrm_real = F.normalize(gt_nrm + n_noise, dim=-1, eps=1e-6)
            else:
                gt_pts_real = gt_pts
                gt_nrm_real = gt_nrm

            gt_pts_eff = torch.where(real_b[:, None, None, None], gt_pts_real, gt_pts)
            gt_nrm_eff = torch.where(real_b[:, None, None, None], gt_nrm_real, gt_nrm)
            rand_gt = (
                (torch.rand((bsz,), device=dev, generator=generator) < mix_p)
                if mix_p > 0.0
                else torch.zeros((bsz,), device=dev, dtype=torch.bool)
            )
            use_gt = rand_gt | real_b
            pts_cond = torch.where(use_gt[:, None, None, None], gt_pts_eff, pred_pts)
            nrm_cond = torch.where(use_gt[:, None, None, None], gt_nrm_eff, nrm_f)
            rad_cond = torch.where(use_gt[:, None, None], gt_rad, rad_f)
            val_cond = torch.where(use_gt[:, None, None], gt_val, val_f)
        return (
            torch.where(val_cond[..., None], pts_cond, 0.0),
            nrm_cond,
            rad_cond,
            val_cond,
        )

    def _sample_coarse_query(
        self, scene_mem: dict[str, Any], q_pts: torch.Tensor
    ) -> torch.Tensor | None:
        return (
            _sample_coarse_vol(scene_mem["coarse_vol"], q_pts, self.config.coarse_half)
            if scene_mem["coarse_vol"] is not None
            else None
        )

    def _query_inputs(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_pts_raw = batch["query_pts"].float()
        q_val = batch.get(
            "query_valid", torch.ones(q_pts_raw.shape[:2], device=q_pts_raw.device)
        ).bool()
        q_pts = torch.where(q_val[..., None], q_pts_raw, 0.0)
        q_nrm_raw = batch.get("query_normals", torch.zeros_like(q_pts)).float()
        q_nrm = torch.where(q_val[..., None], q_nrm_raw, 0.0)
        return q_pts, q_nrm, q_val

    def _integrate_cfm(
        self,
        scene_mem: dict[str, Any],
        q_pts: torch.Tensor,
        q_nrm: torch.Tensor,
        q_val: torch.Tensor,
        bnd_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        bnd_val_flat: torch.Tensor,
        bnd_pool: torch.Tensor,
        dt_feat: torch.Tensor,
        *,
        scene_kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        coarse_q_feat: torch.Tensor | None,
        num_samples: int,
        nfe: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Euler-integrate x1-CFM from non-leaking IID Gaussian noise over `nfe` steps."""
        if nfe < 1:
            raise ValueError(f"nfe must be >= 1, got {nfe}")
        cfg = self.config
        bsz, nq, _ = q_pts.shape
        bk = bsz * num_samples
        dev = q_pts.device

        qp_k = _repeat_batch(q_pts, num_samples)
        qn_k = _repeat_batch(q_nrm, num_samples)
        qv_k = _repeat_batch(q_val, num_samples)
        cq_k = (
            _repeat_batch(coarse_q_feat, num_samples)
            if coarse_q_feat is not None
            else None
        )

        x = sample_correlated_noise(
            qp_k, qv_k, cfg.horizon, alpha=cfg.cfm_noise_alpha, generator=generator
        )
        dt = 1.0 / float(nfe)
        last_aux: dict[str, torch.Tensor] = {}
        for step in range(nfe):
            t_val = float(step) * dt
            t_cur = torch.full((bk,), t_val, device=dev, dtype=torch.float32)
            dec_out = self.decoder(
                scene_mem,
                qp_k,
                qn_k,
                qv_k,
                bnd_kvs,
                bnd_val_flat,
                bnd_pool,
                dt_feat,
                scene_kv_cache=scene_kv_cache,
                coarse_q_feat=cq_k,
                x_t=x,
                t_cfm=t_cur,
            )
            x1_hat = dec_out["pred_disp"] * cfg.disp_scale
            if step == nfe - 1:
                x = x1_hat
            else:
                v_pred = (x1_hat - x) / (1.0 - t_val)
                x = x + dt * v_pred
            last_aux = dec_out
        disp_m = last_aux["pred_disp"] * qv_k.float()[:, :, None, None]
        return disp_m.view(bsz, num_samples, nq, cfg.horizon, 3), last_aux

    def sample_flow(
        self,
        batch: dict[str, Any],
        *,
        scene_mem: dict[str, Any] | None = None,
        num_samples: int = 1,
        nfe: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Sample `[B, K, Q, H, 3]` future displacement trajectories (meters)."""
        cfg = self.config
        eff_nfe = cfg.default_nfe if nfe is None else int(nfe)
        if scene_mem is None:
            scene_mem = self.encode_scene(batch)
        bnd_out = self.boundary_dynamics(scene_mem, batch, apply_cmd_dropout=False)
        b_pts, b_nrm, b_rad, b_val = self._select_future_boundary(bnd_out, batch)
        q_pts, q_nrm, q_val = self._query_inputs(batch)
        dt_feat = _extract_dt_feat(batch, q_pts.shape[0], q_pts.device)

        scene_kv = self.decoder.prepare_scene_kv(scene_mem)
        bnd_kvs, bnd_val_flat, bnd_pool = self.decoder.prepare_boundary_kv(
            b_pts,
            b_nrm,
            b_rad,
            b_val,
            bnd_out["pts_cur"],
            bnd_out["nrm_cur"],
            bnd_out["rad_cur"],
            bnd_out["val_cur"],
        )
        coarse_q = self._sample_coarse_query(scene_mem, q_pts)

        if cfg.objective == "cfm":
            samples, aux = self._integrate_cfm(
                scene_mem,
                q_pts,
                q_nrm,
                q_val,
                bnd_kvs,
                bnd_val_flat,
                bnd_pool,
                dt_feat,
                scene_kv_cache=scene_kv,
                coarse_q_feat=coarse_q,
                num_samples=num_samples,
                nfe=eff_nfe,
                generator=generator,
            )
        else:
            dec_out = self.decoder(
                scene_mem,
                q_pts,
                q_nrm,
                q_val,
                bnd_kvs,
                bnd_val_flat,
                bnd_pool,
                dt_feat,
                scene_kv_cache=scene_kv,
                coarse_q_feat=coarse_q,
            )
            samples = (
                dec_out["pred_disp"].unsqueeze(1).expand(-1, num_samples, -1, -1, -1)
            )
            aux = dec_out

        out: dict[str, Any] = {
            "pred_disp": samples,
            "pred_disp_world": _local_disp_to_world(samples, batch),
            "pred_disp_mean": samples.mean(dim=1),
            "ee_pts_pred_future": bnd_out["ee_pts_pred_future"],
            "saturation_witness": bnd_out["saturation_witness"],
            "scene_mem": scene_mem,
        }
        bsz = q_pts.shape[0]
        if "slot_weights" in aux:
            for sk in ("slot_weights", "slot_omega", "slot_trans"):
                val = aux[sk]
                if num_samples > 1:
                    if val.shape[0] == bsz * num_samples:
                        val = val.view(bsz, num_samples, *val.shape[1:])
                    else:
                        val = val.unsqueeze(1).expand(bsz, num_samples, *val.shape[1:])
                out[sk] = val
        return out

    def evaluate_candidates(
        self,
        scene_mem: dict[str, Any],
        batch: dict[str, Any],
        candidate_ee_cmd_future: torch.Tensor,
        *,
        candidate_ee_normals_future: torch.Tensor | None = None,
        candidate_ee_radii_future: torch.Tensor | None = None,
        candidate_ee_valid_future: torch.Tensor | None = None,
        num_samples: int = 1,
        nfe: int = 2,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Evaluate `C` candidate future actions `U` reusing pre-encoded `scene_mem`."""
        cfg = self.config
        if candidate_ee_cmd_future.ndim != 5:
            raise ValueError(
                "Expected candidate_ee_cmd_future [B, C, H, P, 3], got "
                f"{tuple(candidate_ee_cmd_future.shape)}"
            )
        bsz, n_cand, hor, n_p, _ = candidate_ee_cmd_future.shape
        bc = bsz * n_cand
        q_pts, q_nrm, q_val = self._query_inputs(batch)
        dt_feat_b = _extract_dt_feat(batch, bsz, q_pts.device)
        dt_feat_bc = _repeat_batch(dt_feat_b, n_cand)

        # Precompute scene-only tensors ONCE at batch size B!
        bnd_scene_kv = self.boundary_dynamics.prepare_scene_kv(scene_mem)
        dec_scene_kv = self.decoder.prepare_scene_kv(scene_mem)
        coarse_q = self._sample_coarse_query(scene_mem, q_pts)

        # Tile only lightweight boundary history & mode to B * C.
        hist = self.boundary_dynamics.extract_history(batch, cfg.hist_len)
        cand_batch: dict[str, Any] = {
            "cond_mode": _repeat_batch(batch["cond_mode"].reshape(bsz), n_cand),
            "ee_pts_hist": _repeat_batch(hist["pts_hist"], n_cand),
            "ee_pts_cmd_hist": _repeat_batch(hist["cmd_hist"], n_cand),
            "ee_normals_hist": _repeat_batch(hist["nrm_hist"], n_cand),
            "ee_radii_hist": _repeat_batch(hist["rad_hist"], n_cand),
            "ee_valid_hist": _repeat_batch(hist["val_hist"], n_cand),
        }
        if "dt_s" in batch:
            dt_t = torch.as_tensor(
                batch["dt_s"], device=q_pts.device, dtype=torch.float32
            ).reshape(-1)
            dt_t = dt_t.expand(bsz) if dt_t.numel() == 1 else dt_t.reshape(bsz)
            cand_batch["dt_s"] = _repeat_batch(dt_t, n_cand)

        cmd_override: dict[str, torch.Tensor] = {
            "ee_pts_cmd_future": candidate_ee_cmd_future.reshape(bc, hor, n_p, 3)
        }
        if candidate_ee_normals_future is not None:
            cmd_override["ee_normals_cmd_future"] = candidate_ee_normals_future.reshape(
                bc, hor, n_p, 3
            )
        if candidate_ee_radii_future is not None:
            cmd_override["ee_radii_cmd_future"] = candidate_ee_radii_future.reshape(
                bc, hor, n_p
            )
        if candidate_ee_valid_future is not None:
            cmd_override["ee_valid_cmd_future"] = candidate_ee_valid_future.reshape(
                bc, hor, n_p
            )

        bnd_out = self.boundary_dynamics(
            scene_mem,
            cand_batch,
            apply_cmd_dropout=False,
            scene_kv_cache=bnd_scene_kv,
            ee_cmd_future_override=cmd_override,
        )
        bnd_kvs, bnd_val_flat, bnd_pool = self.decoder.prepare_boundary_kv(
            bnd_out["ee_pts_pred_future"],
            bnd_out["bnd_normals_future"],
            bnd_out["bnd_radii_future"],
            bnd_out["bnd_valid_future"],
            bnd_out["pts_cur"],
            bnd_out["nrm_cur"],
            bnd_out["rad_cur"],
            bnd_out["val_cur"],
        )

        qp_bc = _repeat_batch(q_pts, n_cand)
        qn_bc = _repeat_batch(q_nrm, n_cand)
        qv_bc = _repeat_batch(q_val, n_cand)
        cq_bc = _repeat_batch(coarse_q, n_cand) if coarse_q is not None else None

        if cfg.objective == "cfm":
            samples_bc, _ = self._integrate_cfm(
                scene_mem,
                qp_bc,
                qn_bc,
                qv_bc,
                bnd_kvs,
                bnd_val_flat,
                bnd_pool,
                dt_feat_bc,
                scene_kv_cache=dec_scene_kv,
                coarse_q_feat=cq_bc,
                num_samples=num_samples,
                nfe=nfe,
                generator=generator,
            )
        else:
            dec_out = self.decoder(
                scene_mem,
                qp_bc,
                qn_bc,
                qv_bc,
                bnd_kvs,
                bnd_val_flat,
                bnd_pool,
                dt_feat_bc,
                scene_kv_cache=dec_scene_kv,
                coarse_q_feat=cq_bc,
            )
            samples_bc = (
                dec_out["pred_disp"].unsqueeze(1).expand(-1, num_samples, -1, -1, -1)
            )

        nq = q_pts.shape[1]
        samples = samples_bc.reshape(bsz, n_cand, num_samples, nq, hor, 3)
        pred_disp = samples.mean(dim=2)
        return {
            "pred_disp": pred_disp,
            "pred_disp_world": _local_disp_to_world(pred_disp, batch),
            "pred_disp_samples": samples,
            "ee_pts_pred_future": bnd_out["ee_pts_pred_future"].reshape(
                bsz, n_cand, hor, n_p, 3
            ),
            "saturation_witness": bnd_out["saturation_witness"].reshape(
                bsz, n_cand, hor, 4
            ),
        }

    def forward(
        self,
        batch: dict[str, Any],
        *,
        scene_mem: dict[str, Any] | None = None,
        x_t: torch.Tensor | None = None,
        t_cfm: torch.Tensor | None = None,
        nfe: int | None = None,
        gt_boundary_mix_prob: float | None = None,
        _is_real_obs_train: torch.Tensor | None = None,
        _generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Run full forward pass (never reads ``obj_id``, ``seg_id >= 2``, or ``is_real_obs``)."""
        cfg = self.config
        if cfg.objective == "cfm" and x_t is None:
            res = self.sample_flow(batch, scene_mem=scene_mem, num_samples=1, nfe=nfe)
            res["pred_disp"] = res["pred_disp"].squeeze(1)
            res["pred_disp_world"] = res["pred_disp_world"].squeeze(1)
            return res

        if scene_mem is None:
            scene_mem = self.encode_scene(batch)
        bnd_out = self.boundary_dynamics(scene_mem, batch)
        b_pts, b_nrm, b_rad, b_val = self._select_future_boundary(
            bnd_out,
            batch,
            gt_boundary_mix_prob=gt_boundary_mix_prob,
            is_real_obs=_is_real_obs_train,
            generator=_generator,
        )
        q_pts, q_nrm, q_val = self._query_inputs(batch)
        dt_feat = _extract_dt_feat(batch, q_pts.shape[0], q_pts.device)

        scene_kv = self.decoder.prepare_scene_kv(scene_mem)
        bnd_kvs, bnd_val_flat, bnd_pool = self.decoder.prepare_boundary_kv(
            b_pts,
            b_nrm,
            b_rad,
            b_val,
            bnd_out["pts_cur"],
            bnd_out["nrm_cur"],
            bnd_out["rad_cur"],
            bnd_out["val_cur"],
        )
        coarse_q = self._sample_coarse_query(scene_mem, q_pts)

        dec_out = self.decoder(
            scene_mem,
            q_pts,
            q_nrm,
            q_val,
            bnd_kvs,
            bnd_val_flat,
            bnd_pool,
            dt_feat,
            scene_kv_cache=scene_kv,
            coarse_q_feat=coarse_q,
            x_t=x_t,
            t_cfm=t_cfm,
        )

        out: dict[str, Any] = {
            "ee_pts_pred_future": bnd_out["ee_pts_pred_future"],
            "saturation_witness": bnd_out["saturation_witness"],
            "bnd_valid_future": bnd_out["bnd_valid_future"],
            "cmd_dropped": bnd_out["cmd_dropped"],
            "scene_mem": scene_mem,
            "pred_disp": dec_out["pred_disp"],
        }
        out["pred_disp_world"] = _local_disp_to_world(out["pred_disp"], batch)

        for k in ("slot_weights", "slot_centroids", "slot_omega", "slot_trans"):
            if k in dec_out:
                out[k] = dec_out[k]
        return out

    def _compute_strain_loss(
        self,
        q_pts: torch.Tensor,
        pred_disp: torch.Tensor,
        link_id: torch.Tensor,
        sup_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized intra-link relative rigid strain loss (strictly ``link_id >= 1``)."""
        dev = q_pts.device
        nq = q_pts.shape[1]
        with torch.amp.autocast(dev.type, enabled=False):
            sup_b = sup_mask.to(device=dev, dtype=torch.bool)
            p0 = torch.where(sup_b.any(dim=-1, keepdim=True), q_pts.float(), 0.0)
            pd = torch.where(sup_b[..., None], pred_disp.float(), 0.0)
            lid = link_id.to(device=dev, dtype=torch.long)
            same_link = (lid[:, :, None] == lid[:, None, :]) & (lid[:, :, None] >= 1)
            triu = torch.triu(
                torch.ones((nq, nq), device=dev, dtype=torch.bool), diagonal=1
            )
            diff0 = p0[:, :, None, :] - p0[:, None, :, :]
            d0 = torch.sqrt((diff0 * diff0).sum(dim=-1).clamp_min(1e-12))
            pair_mask = same_link & triu.unsqueeze(0) & (d0 > 1e-3)

            p_fut = (p0[:, :, None, :] + pd).permute(0, 2, 1, 3)
            diff_p = p_fut[:, :, :, None, :] - p_fut[:, :, None, :, :]
            dp = torch.sqrt((diff_p * diff_p).sum(dim=-1).clamp_min(1e-12))

            sup_h = sup_b.permute(0, 2, 1)
            valid_pair = (
                pair_mask[:, None, :, :] & sup_h[:, :, :, None] & sup_h[:, :, None, :]
            )
            rel_err = (dp - d0[:, None, :, :]) / d0[:, None, :, :].clamp_min(1e-3)
            elem = F.smooth_l1_loss(
                rel_err, torch.zeros_like(rel_err), beta=0.02, reduction="none"
            )
            vf = valid_pair.float()
            return (elem * vf).sum() / vf.sum().clamp_min(1.0)

    def compute_loss(
        self,
        batch: dict[str, Any],
        *,
        generator: torch.Generator | None = None,
        gt_boundary_mix_prob: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Compute full Stage 1 V3 multi-branch loss with ZERO CPU-GPU syncs."""
        cfg = self.config
        q_pts_raw = batch["query_pts"].float()
        bsz = q_pts_raw.shape[0]
        dev = q_pts_raw.device
        q_val = batch.get(
            "query_valid", torch.ones(q_pts_raw.shape[:2], device=dev)
        ).bool()
        q_sup = batch.get("query_sup_mask", q_val).to(device=dev, dtype=torch.bool)
        q_pts = torch.where(q_val[..., None], q_pts_raw, 0.0)
        q_fut_raw = batch["query_pts_future"].float()
        fut_val = batch.get(
            "query_valid_future",
            batch.get(
                "query_vis_future",
                torch.ones(q_fut_raw.shape[:3], device=dev, dtype=torch.bool),
            ),
        ).bool()
        sup_mask = q_val[:, :, None] & q_sup[:, :, None] & fut_val
        q_fut = torch.where(sup_mask[..., None], q_fut_raw, 0.0)
        gt_disp = torch.where(sup_mask[..., None], q_fut - q_pts[:, :, None, :], 0.0)

        raw_real = batch.get("is_real_obs")
        if raw_real is not None:
            real_b = torch.as_tensor(raw_real, device=dev, dtype=torch.bool).reshape(
                bsz
            )
        else:
            real_b = torch.zeros((bsz,), device=dev, dtype=torch.bool)

        x_t: torch.Tensor | None = None
        t_cfm: torch.Tensor | None = None
        if cfg.objective == "cfm":
            with torch.amp.autocast(dev.type, enabled=False):
                x_1 = gt_disp * cfg.disp_scale
                x_0 = sample_correlated_noise(
                    q_pts,
                    q_val,
                    cfg.horizon,
                    alpha=cfg.cfm_noise_alpha,
                    generator=generator,
                )
                t_cfm = torch.rand((bsz,), device=dev, generator=generator) * 0.95
                t_view = t_cfm.reshape(bsz, 1, 1, 1)
                x_t = (1.0 - t_view) * x_0 + t_view * x_1

        out = self.forward(
            batch,
            x_t=x_t,
            t_cfm=t_cfm,
            gt_boundary_mix_prob=gt_boundary_mix_prob,
            _is_real_obs_train=real_b if raw_real is not None else None,
            _generator=generator,
        )

        with torch.amp.autocast(dev.type, enabled=False):
            zero = torch.zeros((), device=dev, dtype=torch.float32)

            # 1) Continuous mover-weighted motion flow loss (exact 0 grad on ~query_sup_mask).
            gt_norm = gt_disp.norm(dim=-1)
            mover_w = 1.0 + 3.0 * (gt_norm / 0.03).clamp(0.0, 1.0)
            if "query_obj_id" in batch:
                is_env = (batch["query_obj_id"].to(device=dev, dtype=torch.long) == 0)[
                    :, :, None
                ]
                w_flow = torch.where(
                    is_env,
                    torch.full_like(gt_norm, cfg.static_env_weight),
                    mover_w,
                )
            else:
                w_flow = mover_w
            w_flow = w_flow * sup_mask.float()

            elem_flow = F.smooth_l1_loss(
                out["pred_disp"].float() * cfg.disp_scale,
                gt_disp * cfg.disp_scale,
                beta=cfg.huber_beta,
                reduction="none",
            ).mean(dim=-1)
            loss_flow = (elem_flow * w_flow).sum() / w_flow.sum().clamp_min(1.0)

            sim_m = (~real_b)[:, None, None].float()
            real_m = real_b[:, None, None].float()
            w_flow_sim = w_flow * sim_m
            w_flow_real = w_flow * real_m
            loss_flow_sim = (elem_flow * w_flow_sim).sum() / w_flow_sim.sum().clamp_min(
                1.0
            )
            loss_flow_real = (
                elem_flow * w_flow_real
            ).sum() / w_flow_real.sum().clamp_min(1.0)

            # 2) Boundary dynamics loss (Sim INT | Sim OBS; strictly masked to 0 on is_real_obs)
            #    & saturation witness (strictly Sim INT & ~cmd_dropped).
            mode = batch["cond_mode"].to(device=dev, dtype=torch.long).reshape(bsz)
            is_active = mode != COND_PASSIVE
            is_interv = mode == COND_INTERVENTIONAL
            loss_bnd = zero
            loss_bnd_sim = zero
            loss_bnd_real = zero
            loss_sat = zero
            if "ee_pts_obs_future" in batch:
                ee_gt_raw = batch["ee_pts_obs_future"].to(
                    device=dev, dtype=torch.float32
                )
                ee_pred = out["ee_pts_pred_future"].float()
                ee_val = (
                    batch.get("ee_valid_obs_future", out["bnd_valid_future"]).to(
                        device=dev, dtype=torch.bool
                    )
                    & out["bnd_valid_future"]
                    & is_active[:, None, None]
                    & (~real_b)[:, None, None]
                )
                ee_gt = torch.where(ee_val[..., None], ee_gt_raw, 0.0)
                bf = ee_val.float()
                elem_b = F.smooth_l1_loss(
                    ee_pred * cfg.disp_scale,
                    ee_gt * cfg.disp_scale,
                    beta=0.2,
                    reduction="none",
                ).mean(dim=-1)
                loss_bnd = (elem_b * bf).sum() / bf.sum().clamp_min(1.0)
                loss_bnd_sim = loss_bnd
                bf_real = (ee_val & real_b[:, None, None]).float()
                loss_bnd_real = (elem_b * bf_real).sum() / bf_real.sum().clamp_min(1.0)

                ee_val_sat = ee_val & (is_interv & (~out["cmd_dropped"]))[:, None, None]
                sat_bf = ee_val_sat.float()
                sat_mask = ee_val_sat.any(dim=2).float()
                if "ee_pts_cmd_future" in batch:
                    ee_cmd_raw = batch["ee_pts_cmd_future"].to(
                        device=dev, dtype=torch.float32
                    )
                    ee_cmd = torch.where(ee_val_sat[..., None], ee_cmd_raw, 0.0)
                    ee_gt_sat = torch.where(ee_val_sat[..., None], ee_gt, 0.0)
                    lag_vec = torch.where(
                        ee_val_sat[..., None], ee_cmd - ee_gt_sat, 0.0
                    )
                    lag_n = lag_vec.norm(dim=-1)
                    cnt_h = sat_bf.sum(dim=2).clamp_min(1.0)
                    mean_lag = (lag_n * sat_bf).sum(dim=2) / cnt_h
                    max_lag = (lag_n * sat_bf).amax(dim=2)
                    z_lag = (lag_vec[..., 2] * sat_bf).sum(dim=2) / cnt_h
                    stall = torch.tanh(mean_lag / 0.01)
                    sat_gt = torch.stack(
                        (
                            mean_lag * cfg.disp_scale,
                            max_lag * cfg.disp_scale,
                            z_lag * cfg.disp_scale,
                            stall,
                        ),
                        dim=-1,
                    )
                    elem_s = F.smooth_l1_loss(
                        out["saturation_witness"].float(),
                        sat_gt,
                        beta=0.5,
                        reduction="none",
                    ).mean(dim=-1)
                    loss_sat = (elem_s * sat_mask).sum() / sat_mask.sum().clamp_min(1.0)

            # 3) Optional intra-link relative rigid strain loss (strictly link_id >= 1 & sup_mask).
            if cfg.strain_loss_weight > 0.0 and (
                "query_link_id" in batch or "query_obj_id" in batch
            ):
                link_id = batch.get("query_link_id", batch.get("query_obj_id"))
                loss_strain = self._compute_strain_loss(
                    q_pts, out["pred_disp"], link_id, sup_mask
                )
            else:
                loss_strain = zero

            total = (
                loss_flow
                + cfg.boundary_loss_weight * loss_bnd
                + cfg.saturation_loss_weight * loss_sat
                + cfg.strain_loss_weight * loss_strain
            )
            real_frac = real_b.float().mean()
            sup_real_num = (sup_mask.any(dim=-1) & real_b[:, None]).float().sum()
            sup_real_den = (q_val & real_b[:, None]).float().sum().clamp_min(1.0)
            sup_valid_frac_real = sup_real_num / sup_real_den

        losses = {
            "loss": total,
            "loss_flow": loss_flow,
            "loss_boundary": loss_bnd,
            "loss_saturation": loss_sat,
            "loss_strain": loss_strain,
            "loss_flow_sim": loss_flow_sim.detach(),
            "loss_flow_real": loss_flow_real.detach(),
            "loss_boundary_sim": loss_bnd_sim.detach(),
            "loss_boundary_real": loss_bnd_real.detach(),
            "real_frac": real_frac.detach(),
            "sup_valid_frac_real": sup_valid_frac_real.detach(),
        }
        return losses, out
