# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Camera-native 3D-lifted tokens, Visual Firewall, and RoPE3DActionDiT."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

TSeq = Sequence[torch.Tensor] | torch.Tensor
OSeq = Sequence[torch.Tensor | None] | None


PRIMITIVE_NAME_TO_ID: dict[str, int] = {
    "pick": 0,
    "place": 1,
    "stack": 2,
    "open": 3,
    "push": 4,
    "close": 5,
}
_PRIM_TOKEN_RE = re.compile(r"[a-z0-9]+")


def resolve_primitive_id(name: str, prompt: str | None = None) -> int:
    """Map a task-group/primitive label (and optional prompt) to a canonical primitive index.

    Grasp-style tasks (including rim grasps) unify under ``pick`` so 3D geometry alone
    determines grasp strategy, while articulation splits into ``open`` vs ``close`` by
    intent since handle geometry alone cannot disambiguate direction.
    """
    low = name.strip().lower()
    if low in PRIMITIVE_NAME_TO_ID:
        return PRIMITIVE_NAME_TO_ID[low]
    toks = set(_PRIM_TOKEN_RE.findall(low))
    if toks & {"drawer", "articulate", "cabinet", "door"}:
        intent_toks = set(_PRIM_TOKEN_RE.findall(prompt.lower())) if prompt else toks
        if (intent_toks & {"close", "closed", "shut"}) and not (
            intent_toks & {"open", "pull"}
        ):
            return PRIMITIVE_NAME_TO_ID["close"]
        return PRIMITIVE_NAME_TO_ID["open"]
    if "push" in toks:
        return PRIMITIVE_NAME_TO_ID["push"]
    if toks & {"stack", "stacking"}:
        return PRIMITIVE_NAME_TO_ID["stack"]
    if toks & {"pnp", "place"}:
        return PRIMITIVE_NAME_TO_ID["place"]
    return PRIMITIVE_NAME_TO_ID["pick"]


@dataclass
class RoPE3DVlaConfig:
    """Configuration for ``RoPE3DActionDiT``."""

    dim: int = 512
    depth: int = 10
    heads: int = 8
    text_dim: int = 2048
    action_horizon: int = 8
    action_dim: int = 10
    max_action_horizon: int = 16
    max_text_tokens: int = 32
    num_t_samples: int = 4
    loss_balance: str = "subspace"
    use_rope3d: bool = True
    use_obs_axes: bool = True
    use_text_pos: bool = False
    text_ctx_drop_prob: float = 0.0
    tie_text_proj: bool = False
    use_text_rope1d: bool = False
    token_salience_mode: str = "none"
    text_repr_mode: str = "embed"
    text_layer_frac: float = 0.75
    echo_prefill: bool = False
    conditioning_mode: str = "visual_firewall"
    num_anchors: int = 2
    points_per_role: int = 1
    num_primitives: int = 8
    use_prev_delta: bool = True
    use_log_rho: bool = True
    use_dense_mask: bool = False
    local_radius_m: float = 0.0
    spatial_decay_mode: str = "none"
    spatial_decay_scales_m: tuple[float, ...] = ()
    dual_center_decay: bool = False
    bounded_geom: bool = False
    num_registers: int = 0

    def __post_init__(self) -> None:
        self.spatial_decay_scales_m = tuple(
            float(v) for v in self.spatial_decay_scales_m
        )
        if (
            self.dim % self.heads != 0
            or self.depth <= 0
            or self.text_dim <= 0
            or self.max_text_tokens <= 0
        ):
            raise ValueError("Invalid dim/heads/depth/text_dim/max_text_tokens config")
        if not (0.0 <= self.text_ctx_drop_prob <= 1.0):
            raise ValueError(
                f"text_ctx_drop_prob must be in [0, 1], got {self.text_ctx_drop_prob!r}"
            )
        self.max_action_horizon = max(self.max_action_horizon, self.action_horizon)
        if self.loss_balance not in ("subspace", "element"):
            raise ValueError(f"Unsupported loss_balance={self.loss_balance!r}")
        if self.token_salience_mode not in ("none", "log_gate", "w_only"):
            raise ValueError(
                f"Unsupported token_salience_mode={self.token_salience_mode!r}"
            )
        if self.text_repr_mode not in ("embed", "echo_hidden"):
            raise ValueError(f"Unsupported text_repr_mode={self.text_repr_mode!r}")
        if not (0.0 < float(self.text_layer_frac) <= 1.0):
            raise ValueError(
                f"text_layer_frac must be in (0, 1], got {self.text_layer_frac!r}"
            )
        if self.conditioning_mode not in ("visual_firewall", "anchor_point"):
            raise ValueError(
                f"Unsupported conditioning_mode={self.conditioning_mode!r}"
            )
        if (
            self.num_anchors <= 0
            or self.points_per_role <= 0
            or self.num_primitives <= 0
        ):
            raise ValueError(
                "num_anchors, points_per_role, and num_primitives must be positive"
            )
        if not math.isfinite(self.local_radius_m) or self.local_radius_m < 0.0:
            raise ValueError(
                f"local_radius_m must be finite and >= 0, got {self.local_radius_m!r}"
            )
        if self.spatial_decay_mode not in ("none", "gaussian", "linear", "plateau"):
            raise ValueError(
                f"Unsupported spatial_decay_mode={self.spatial_decay_mode!r}"
            )
        if self.spatial_decay_mode == "none":
            if self.spatial_decay_scales_m:
                raise ValueError(
                    "spatial_decay_scales_m must be empty when spatial_decay_mode='none'"
                )
            if self.dual_center_decay:
                raise ValueError(
                    "dual_center_decay=True requires spatial_decay_mode != 'none'"
                )
        else:
            if len(self.spatial_decay_scales_m) != self.heads or any(
                (not math.isfinite(s)) or s <= 0.0 for s in self.spatial_decay_scales_m
            ):
                raise ValueError(
                    f"spatial_decay_scales_m must contain {self.heads} finite positive values, "
                    f"got {self.spatial_decay_scales_m!r}"
                )
        if self.num_registers < 0:
            raise ValueError(f"num_registers must be >= 0, got {self.num_registers!r}")
        if self.conditioning_mode == "visual_firewall" and (
            not self.use_log_rho
            or self.use_dense_mask
            or self.points_per_role != 1
            or self.local_radius_m > 0.0
            or self.spatial_decay_mode != "none"
            or self.dual_center_decay
            or self.bounded_geom
            or self.num_registers > 0
        ):
            raise ValueError(
                "Anchor-only options (use_log_rho=False, use_dense_mask=True, "
                "points_per_role!=1, local_radius_m>0, spatial_decay_mode!='none', "
                "bounded_geom=True, num_registers>0) require conditioning_mode='anchor_point'"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["spatial_decay_scales_m"] = list(self.spatial_decay_scales_m)
        return {**d, "model_type": "RoPE3DActionDiT"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoPE3DVlaConfig:
        """Deserialize configuration from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k != "model_type"})


def _f32(x: Any, dev: torch.device | None = None) -> torch.Tensor:
    return torch.as_tensor(x, device=dev, dtype=torch.float32)


_BOUNDED_GEOM_SCALE_M = 0.05


def _bounded_rel_vec(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map unbounded 3D vector to smooth bounded direction and log-compressed norm."""
    r = v.norm(dim=-1, keepdim=True)
    return v / (r + _BOUNDED_GEOM_SCALE_M), torch.log1p(r / _BOUNDED_GEOM_SCALE_M)


def _ln_mlp(in_d: int, out_d: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_d, out_d), nn.LayerNorm(out_d), nn.SiLU(), nn.Linear(out_d, out_d)
    )


def compute_observer_axes_base(cam2base_cv: torch.Tensor) -> torch.Tensor:
    """Compute gravity-projected horizontal observer ``[right, forward]`` axes."""
    fwd, alt = cam2base_cv[..., :2, 2], -cam2base_cv[..., :2, 1]
    nrm = fwd.norm(dim=-1, keepdim=True)
    f2 = torch.where(nrm > 1e-4, fwd / nrm.clamp_min(1e-8), F.normalize(alt, dim=-1))
    z = torch.zeros_like(f2[..., :1])
    return torch.cat((f2[..., 1:2], -f2[..., 0:1], z, f2, z), dim=-1)


def canonicalize_se2z(
    p_s: torch.Tensor,
    n_s: torch.Tensor,
    p_e: torch.Tensor,
    r_e: torch.Tensor,
    obs_axes: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Transform 3D inputs into the gravity-aligned primary EE heading frame."""
    f, alt = r_e[:, 0, :2, 0], r_e[:, 0, :2, 1]
    nrm = f.norm(dim=-1, keepdim=True)
    x = torch.where(nrm > 1e-4, f / nrm.clamp_min(1e-8), F.normalize(alt, dim=-1))
    z, o = torch.zeros_like(x[:, :1]), torch.ones_like(x[:, :1])
    c0, c1 = torch.cat((x, z), -1), torch.cat((-x[:, 1:2], x[:, :1], z), -1)
    ri = torch.stack((c0, c1, torch.cat((z, z, o), -1)), -1).transpose(-1, -2)
    pr = p_e.mean(1, keepdim=True)
    re = torch.einsum("bij,bkjl->bkil", ri, r_e)
    r6 = torch.cat((re[..., :, 0], re[..., :, 1]), -1)
    ke = p_e.shape[1]
    ok = obs_axes[:, None].expand(-1, ke, -1) if obs_axes.ndim == 2 else obs_axes
    oe_r = torch.einsum("bij,bkj->bki", ri, ok[..., :3])
    oe_f = torch.einsum("bij,bkj->bki", ri, ok[..., 3:6])
    return (
        torch.einsum("bij,bnj->bni", ri, p_s - pr),
        torch.einsum("bij,bnj->bni", ri, n_s),
        torch.einsum("bij,bkj->bki", ri, p_e - pr),
        r6,
        torch.cat((oe_r, oe_f), -1),
    )


def compute_fd_normals_base(
    depth_m: torch.Tensor,
    intr: torch.Tensor,
    c2b: torch.Tensor,
    max_jump: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject depth to base 3D points and masked 2D finite-diff outward normals."""
    d, dev = depth_m.float(), depth_m.device
    h, w = int(d.shape[0]), int(d.shape[1])
    fx, fy, cx, cy = (float(v) for v in intr.reshape(4))
    u = torch.arange(w, device=dev, dtype=torch.float32)[None] + 0.5
    v = torch.arange(h, device=dev, dtype=torch.float32)[:, None] + 0.5
    val = torch.isfinite(d) & (d > 0.03) & (d < 3.5)
    ds = torch.where(val, d, 0.0)
    pc = torch.stack(((u - cx) * ds / fx, (v - cy) * ds / fy, ds), -1)
    tc = _f32(c2b, dev)
    pts, nrm = pc @ tc[:3, :3].T + tc[:3, 3], torch.zeros_like(pc)
    if h >= 2 and w >= 2:
        p00, z00 = pts[:-1, :-1], d[:-1, :-1]
        nr = torch.linalg.cross(pts[:-1, 1:] - p00, pts[1:, :-1] - p00, dim=-1)
        nm = torch.linalg.norm(nr, dim=-1, keepdim=True)
        ok = val[:-1, :-1] & val[:-1, 1:] & val[1:, :-1] & (nm[..., 0] > 1e-8)
        ok &= (d[:-1, 1:] - z00).abs() <= max_jump
        ok &= (d[1:, :-1] - z00).abs() <= max_jump
        nu = nr / nm.clamp_min(1e-8)
        flip = (nu * (tc[:3, 3].view(1, 1, 3) - p00)).sum(-1, keepdim=True) < 0
        nrm[:-1, :-1] = torch.where(ok[..., None], torch.where(flip, -nu, nu), 0.0)
    return pts, nrm, val


def _patch(
    t: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor, gh: int, gw: int
) -> torch.Tensor:
    sub = t[ys][:, xs]
    sh, sw, tl = ys.numel() // gh, xs.numel() // gw, sub.shape[2:]
    perm = (0, 2, 1, 3, *range(4, 4 + len(tl)))
    return sub.view(gh, sh, gw, sw, *tl).permute(*perm).reshape(gh * gw, sh * sw, *tl)


def lift_multiview_depth_to_tokens(
    depths_m: TSeq,
    cam2base_cv: TSeq,
    intrinsics: TSeq,
    *,
    grid_sizes: Sequence[tuple[int, int]] | None = None,
    normals_base: OSeq = None,
    confidences: OSeq = None,
    s_rel_maps: OSeq = None,
    seg_maps: OSeq = None,
    depth_jump_m: float = 0.03,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Lift calibrated multi-view depths to 3D tokens (default 32x32 + 16x16 = 1280)."""
    nv = len(depths_m)
    grids = (
        tuple(grid_sizes)
        if grid_sizes
        else tuple((32, 32) if i == 0 else (16, 16) for i in range(nv))
    )
    keys = ("p_scene", "n_scene", "log_rho", "conf", "scene_valid", "s_rel", "seg_ids")
    res: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    for vi in range(nv):
        d = _f32(depths_m[vi], device)
        dev, (h, w), (gh, gw) = d.device, (int(d.shape[0]), int(d.shape[1])), grids[vi]
        c2b, intr = _f32(cam2base_cv[vi], dev), _f32(intrinsics[vi], dev)
        pts, fdn, val = compute_fd_normals_base(d, intr, c2b, depth_jump_m)
        nrm = (
            _f32(normals_base[vi], dev)
            if normals_base and normals_base[vi] is not None
            else fdn
        )
        cnf = (
            _f32(confidences[vi], dev)
            if confidences and confidences[vi] is not None
            else val.float()
        )
        sh, sw = min(8, max(1, h // gh)), min(8, max(1, w // gw))
        ys = torch.linspace(0, h - 1, gh * sh, device=dev).round().long()
        xs = torch.linspace(0, w - 1, gw * sw, device=dev).round().long()
        dp, vp = _patch(d, ys, xs, gh, gw), _patch(val, ys, xs, gh, gw)
        pp, np_ = _patch(pts, ys, xs, gh, gw), _patch(nrm, ys, xs, gh, gw)
        cp, hv = _patch(cnf, ys, xs, gh, gw), vp.any(1)
        dm = torch.where(vp, dp, float("nan")).nanmedian(1).values
        inl = vp & ((dp - torch.where(hv, dm, 0.0)[:, None]).abs() <= depth_jump_m)
        inl = torch.where(inl.any(1, keepdim=True), inl, vp)
        inf, cnt = inl.float(), inl.float().sum(1, keepdim=True).clamp_min(1.0)
        p_m = torch.where(inl[..., None], pp, float("nan")).nanmedian(1).values
        pm = torch.where(hv[:, None], p_m, 0.0)
        nok = inl & (np_.norm(dim=-1) > 1e-4)
        n_avg = F.normalize((np_ * nok.float()[..., None]).sum(1), dim=-1)
        v_fb = F.normalize(c2b[:3, 3].view(1, 3) - pm, dim=-1)
        nt = torch.where(
            hv[:, None], torch.where(nok.any(1, keepdim=True), n_avg, v_fb), 0.0
        )
        rho = ((pp - pm[:, None]).norm(dim=-1) * inf).sum(1, keepdim=True) / cnt
        res["p_scene"].append(pm)
        res["n_scene"].append(nt)
        res["log_rho"].append(torch.where(hv[:, None], torch.log(rho + 1e-4), 0.0))
        res["conf"].append(
            torch.where(hv[:, None], (cp * inf).sum(1, keepdim=True) / cnt, 0.0)
        )
        res["scene_valid"].append(hv)
        if s_rel_maps and s_rel_maps[vi] is not None:
            sm = _f32(s_rel_maps[vi], dev).permute(2, 0, 1)[None]
            rg = F.interpolate(sm, (gh, gw), mode="bilinear")[0]
            res["s_rel"].append(rg.permute(1, 2, 0).reshape(gh * gw, -1))
        if seg_maps and seg_maps[vi] is not None:
            sg = _patch(
                torch.as_tensor(seg_maps[vi], device=dev, dtype=torch.long),
                ys,
                xs,
                gh,
                gw,
            )
            tv, dv = ((sg == 1) & inl).sum(1), ((sg == 2) & inl).sum(1)
            bv = ((sg != 1) & (sg != 2) & inl).sum(1)
            st = torch.zeros(gh * gw, device=dev, dtype=torch.uint8)
            it = (tv > 0) & (tv >= dv) & (tv >= bv)
            st[it], st[(~it) & (dv > 0) & (dv >= bv)] = 1, 2
            res["seg_ids"].append(st)
    return {k: torch.cat(v) for k, v in res.items() if len(v) == nv}


class VisualFirewallFusion(nn.Module):
    """Absolute-gated Visual Firewall with separate LayerNorm geom/semantic branches."""

    def __init__(
        self,
        dim: int,
        text_dim: int,
        *,
        tie_text_proj: bool = False,
        token_salience_mode: str = "none",
    ) -> None:
        super().__init__()
        if token_salience_mode not in ("none", "log_gate", "w_only"):
            raise ValueError(f"Unsupported token_salience_mode={token_salience_mode!r}")
        self.tie_text_proj = bool(tie_text_proj)
        self.token_salience_mode = str(token_salience_mode)
        self.fg_bias = nn.Parameter(torch.tensor(0.5))
        self.log_fg_temp = nn.Parameter(torch.tensor(math.log(0.5)))
        self.log_sem_temp = nn.Parameter(torch.zeros(1))
        sem_in = dim if self.tie_text_proj else text_dim
        self.t_bg = nn.Parameter(torch.randn(1, 1, sem_in) * 0.02)
        self.geom_branch = _ln_mlp(10, dim)
        self.sem_branch: nn.Module = (
            nn.LayerNorm(dim) if self.tie_text_proj else _ln_mlp(text_dim, dim)
        )
        self.salience_norm: nn.Module | None = None
        self.salience_head: nn.Linear | None = None
        if self.token_salience_mode != "none":
            self.salience_norm = nn.LayerNorm(sem_in)
            self.salience_head = nn.Linear(sem_in, 1)
            nn.init.zeros_(self.salience_head.weight)
            nn.init.constant_(
                self.salience_head.bias,
                2.0 if self.token_salience_mode == "log_gate" else 0.0,
            )

    def compute_token_salience(self, t_txt: torch.Tensor) -> torch.Tensor:
        """Compute text-only token salience bias ``u [B, M]`` (``<= 0`` for ``log_gate``)."""
        if self.salience_norm is None or self.salience_head is None:
            return torch.zeros(
                t_txt.shape[:2], device=t_txt.device, dtype=torch.float32
            )
        raw = self.salience_head(self.salience_norm(t_txt)).squeeze(-1).float()
        return F.logsigmoid(raw) if self.token_salience_mode == "log_gate" else raw

    def compute_gate(
        self,
        s_rel: torch.Tensor,
        text_valid: torch.Tensor,
        t_txt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute absolute foreground gate ``g_i`` and role softmax weights ``w_i``."""
        s_g = s_rel.float()
        s_w = s_g
        if self.token_salience_mode != "none":
            if t_txt is None:
                raise ValueError(
                    f"t_txt is required when token_salience_mode={self.token_salience_mode!r}"
                )
            u = self.compute_token_salience(t_txt).unsqueeze(1)
            if self.token_salience_mode == "log_gate":
                s_g = s_g + u
                s_w = s_g
            else:
                s_w = s_g + u
        mask_invalid = ~text_valid.unsqueeze(1)
        ms_g = s_g.masked_fill(mask_invalid, -1e4)
        ms_w = s_w.masked_fill(mask_invalid, -1e4)
        ft = self.log_fg_temp.exp().clamp(0.1, 10.0)
        g = torch.sigmoid((ms_g.max(-1, keepdim=True).values - self.fg_bias) / ft)
        g = torch.where(text_valid.any(-1, keepdim=True).unsqueeze(1), g, 0.0)
        return g, F.softmax(ms_w / self.log_sem_temp.exp().clamp(0.1, 10.0), dim=-1)

    def forward(
        self,
        geom: torch.Tensor,
        s_rel: torch.Tensor,
        t_txt: torch.Tensor,
        tv: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse normalized 3D geometry and pure-text gated semantic embeddings."""
        g, w = self.compute_gate(s_rel, tv, t_txt)
        bg = self.t_bg.expand(s_rel.shape[0], s_rel.shape[1], -1)
        e_sem = (
            g.to(t_txt.dtype) * torch.bmm(w.to(t_txt.dtype), t_txt)
            + (1.0 - g.to(t_txt.dtype)) * bg
        )
        return self.geom_branch(geom) + self.sem_branch(e_sem)


class RoPE3D(nn.Module):
    """Continuous multi-scale 3D RoPE covering 3 mm to 5 m."""

    def __init__(self, head_dim: int = 64) -> None:
        super().__init__()
        lo, hi = math.log10(0.003), math.log10(5.0)
        sc = torch.logspace(lo, hi, head_dim // 6, dtype=torch.float64)
        self.register_buffer("omega", 1.0 / sc, persistent=False)

    def cos_sin(
        self, pos: torch.Tensor, mask: torch.Tensor, hdim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``[B, 1, S, head_dim]`` cosine and sine tables."""
        ang = (pos.double().unsqueeze(-1) * self.omega).flatten(2)
        if hdim // 2 > ang.shape[-1]:
            ang = F.pad(ang, (0, hdim // 2 - ang.shape[-1]))
        ang = ang * mask.unsqueeze(-1).double()
        c = ang.cos().to(pos.dtype).repeat_interleave(2, -1).unsqueeze(1)
        s = ang.sin().to(pos.dtype).repeat_interleave(2, -1).unsqueeze(1)
        return c, s

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply interleaved 2D rotations to query or key tensor."""
        xr = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
        return x * cos.to(x.dtype) + xr * sin.to(x.dtype)


class TextOrderBlock(nn.Module):
    """Single shift-invariant 1D-RoPE self-attention layer for static text tokens."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.hdim = heads, dim // heads
        inv_f = 1.0 / (
            10000.0 ** (torch.arange(0, self.hdim, 2, dtype=torch.float64) / self.hdim)
        )
        self.register_buffer("inv_freq", inv_f, persistent=False)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.qn = nn.RMSNorm(self.hdim, eps=1e-6)
        self.kn = nn.RMSNorm(self.hdim, eps=1e-6)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Contextualize Path-B text tokens with relative 1D-RoPE order."""
        b, m, d = x.shape
        pos = torch.arange(m, device=x.device, dtype=torch.float64)[:, None]
        ang = pos * self.inv_freq[None, :]
        cos = ang.cos().to(x.dtype).repeat_interleave(2, -1)[None, None]
        sin = ang.sin().to(x.dtype).repeat_interleave(2, -1)[None, None]
        q, k, v = self.qkv(self.norm(x)).view(b, m, 3, self.heads, self.hdim).unbind(2)
        q = RoPE3D.apply(self.qn(q).transpose(1, 2), cos, sin).to(v.dtype)
        k = RoPE3D.apply(self.kn(k).transpose(1, 2), cos, sin).to(v.dtype)
        safe_v = valid | ~valid.any(dim=-1, keepdim=True)
        amask = None if bool(safe_v.all()) else safe_v[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=amask)
        delta = self.proj(out.transpose(1, 2).reshape(b, m, d))
        return x + delta * valid[..., None].to(x.dtype)


class DiTBlock(nn.Module):
    """AdaLN-Zero DiT block with QK-Norm, 3D RoPE, and SDPA FlashAttention."""

    def __init__(self, dim: int = 512, heads: int = 8) -> None:
        super().__init__()
        self.heads, self.hdim = heads, dim // heads
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(self.hdim, eps=1e-6)
        self.kn = nn.RMSNorm(self.hdim, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        amask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one DiT block."""
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).unsqueeze(1).chunk(6, -1)
        h = self.n1(x) * (1.0 + sc1) + s1
        b, s, d = h.shape
        q, k, v = self.qkv(h).view(b, s, 3, self.heads, self.hdim).unbind(2)
        q = RoPE3D.apply(self.qn(q).transpose(1, 2), cos, sin).to(v.dtype)
        k = RoPE3D.apply(self.kn(k).transpose(1, 2), cos, sin).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=amask)
        x = x + g1 * self.proj(out.transpose(1, 2).reshape(b, s, d))
        return x + g2 * self.mlp(self.n2(x) * (1.0 + sc2) + s2)


class RoPE3DActionDiT(nn.Module):
    """~50M Camera-Native 3D RoPE DiT with Visual Firewall and observer conditioning."""

    def __init__(self, config: RoPE3DVlaConfig | None = None) -> None:
        super().__init__()
        c = self.config = config or RoPE3DVlaConfig()
        self.rope = RoPE3D(c.dim // c.heads)
        act_scale = torch.ones(c.action_dim, dtype=torch.float32)
        act_scale[:3] = 20.0
        self.register_buffer("action_scale", act_scale, persistent=False)
        self.firewall: VisualFirewallFusion | None = None
        self.text_proj: nn.Module | None = None
        self.text_pos: nn.Parameter | None = None
        self.text_order: TextOrderBlock | None = None
        self.anchor_scene_mlp: nn.Module | None = None
        self.anchor_geom_mlp: nn.Module | None = None
        self.anchor_role_emb: nn.Embedding | None = None
        self.prim_emb: nn.Embedding | None = None
        self.reg_tokens: nn.Parameter | None = None
        if c.spatial_decay_mode != "none":
            self.register_buffer(
                "spatial_decay_inv_scales",
                torch.tensor(
                    [1.0 / s for s in c.spatial_decay_scales_m], dtype=torch.float32
                ).view(1, c.heads, 1, 1),
                persistent=False,
            )
        else:
            self.spatial_decay_inv_scales = None
        ee_dim = 7 + (9 if c.use_prev_delta else 0) + (6 if c.use_obs_axes else 0)
        self.ee_proj = _ln_mlp(ee_dim, c.dim)
        if c.conditioning_mode == "anchor_point":
            base_geom = 8 if c.bounded_geom else 9
            geom_dim = base_geom + (1 if c.use_log_rho else 0)
            mask_dim = c.num_anchors if c.use_dense_mask else 0
            self.anchor_scene_mlp = _ln_mlp(
                geom_dim + 5 * c.num_anchors + mask_dim, c.dim
            )
            self.anchor_geom_mlp = _ln_mlp(4 if c.bounded_geom else 5, c.dim)
            self.anchor_role_emb = nn.Embedding(c.num_anchors, c.dim)
            self.prim_emb = nn.Embedding(c.num_primitives, c.dim)
            if c.num_registers > 0:
                self.reg_tokens = nn.Parameter(
                    torch.randn(1, c.num_registers, c.dim) * 0.02
                )
        else:
            self.firewall = VisualFirewallFusion(
                c.dim,
                c.text_dim,
                tie_text_proj=c.tie_text_proj,
                token_salience_mode=c.token_salience_mode,
            )
            self.text_proj = _ln_mlp(c.text_dim, c.dim)
            self.text_pos = (
                nn.Parameter(torch.randn(1, c.max_text_tokens, c.dim) * 0.02)
                if c.use_text_pos
                else None
            )
            self.text_order = (
                TextOrderBlock(c.dim, c.heads) if c.use_text_rope1d else None
            )
        self.act_proj = nn.Linear(c.action_dim, c.dim)
        self.act_pos = nn.Parameter(torch.randn(1, c.max_action_horizon, c.dim) * 0.02)
        self.t_mlp = nn.Sequential(
            nn.Linear(256, c.dim), nn.SiLU(), nn.Linear(c.dim, c.dim)
        )
        self.blocks = nn.ModuleList([DiTBlock(c.dim, c.heads) for _ in range(c.depth)])
        self.f_norm = nn.LayerNorm(c.dim, elementwise_affine=False, eps=1e-6)
        self.f_ada = nn.Sequential(nn.SiLU(), nn.Linear(c.dim, 2 * c.dim))
        self.head = nn.Linear(c.dim, c.action_dim)
        for lin in (self.f_ada[1], self.head):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _encode_ctx_anchor(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        assert (
            self.anchor_scene_mlp is not None
            and self.anchor_geom_mlp is not None
            and self.anchor_role_emb is not None
            and self.prim_emb is not None
        )
        b, n = obs["p_scene"].shape[:2]
        ke, dev = obs["p_ee"].shape[1], obs["p_scene"].device
        nr, kpr = self.config.num_anchors, self.config.points_per_role
        ka = nr * kpr
        sv = obs.get("scene_valid", torch.ones((b, n), device=dev, dtype=torch.bool))
        anc_pos = obs["anchor_pos"]
        if anc_pos.shape[1] != ka:
            raise ValueError(
                f"Expected anchor_pos shape [B, {ka}, 3], got {tuple(anc_pos.shape)}"
            )
        anc_val = obs.get(
            "anchor_valid", torch.ones((b, ka), device=dev, dtype=torch.bool)
        )
        obs_axes = obs.get("obs_axes")
        if obs_axes is None:
            if self.config.use_obs_axes:
                raise KeyError("obs_axes is required when use_obs_axes=True")
            obs_axes = torch.zeros((b, 6), device=dev, dtype=obs["p_scene"].dtype)
        # Jointly canonicalize scene points and 3D anchor points in the exact same SE(2)+Z frame.
        # Sanitize invalid anchors before canonicalization so NaN/Inf in unused slots cannot leak.
        anc_safe = torch.where(anc_val[..., None], anc_pos, 0.0)
        p_all = torch.cat((obs["p_scene"], anc_safe), dim=1)
        n_pad = torch.cat((obs["n_scene"], torch.zeros_like(anc_safe)), dim=1)
        p_all_c, n_all_c, pe, r6, oe = canonicalize_se2z(
            p_all, n_pad, obs["p_ee"], obs["r_ee"], obs_axes
        )
        ps, pa_c = p_all_c[:, :n], p_all_c[:, n:]
        ns = n_all_c[:, :n]
        av_f = anc_val.to(ps.dtype)
        pa_c = torch.where(anc_val[..., None], pa_c, 0.0)
        if self.config.local_radius_m > 0.0:
            r_lim = float(self.config.local_radius_m)
            keep = (ps[:, :, None, :] - pe[:, None, :, :]).norm(dim=-1).amin(
                dim=-1
            ) <= r_lim
            for k in range(ka):
                dk = (ps - pa_c[:, k : k + 1]).norm(dim=-1)
                keep = keep | (anc_val[:, k : k + 1] & (dk <= r_lim))
            sv = sv & keep
        if self.config.bounded_geom:
            ps_dir, ps_log = _bounded_rel_vec(ps)
            rel_feats: list[torch.Tensor] = [ps_dir, ps_log, ns]
        else:
            p_norm = ps.norm(dim=-1, keepdim=True)
            rel_feats = [
                ps,
                p_norm,
                torch.log(p_norm + 1e-3),
                ns,
            ]
        if self.config.use_log_rho:
            rel_feats.append(obs["log_rho"])
        rel_feats.append(obs["conf"])
        for r in range(nr):
            s0, s1 = r * kpr, (r + 1) * kpr
            if kpr == 1:
                vk = av_f[:, s0 : s0 + 1, None]
                diff = (ps - pa_c[:, s0 : s0 + 1]) * vk
            else:
                v_role = anc_val[:, s0:s1]
                vk = v_role.any(dim=-1).to(ps.dtype)[:, None, None]
                diffs = ps[:, :, None, :] - pa_c[:, None, s0:s1, :]
                dists = diffs.norm(dim=-1).masked_fill(~v_role[:, None, :], 1e6)
                bi = dists.argmin(dim=-1)
                diff = diffs.gather(2, bi[:, :, None, None].expand(b, n, 1, 3)).squeeze(
                    2
                )
                diff = diff * vk
            if self.config.bounded_geom:
                d_dir, d_log = _bounded_rel_vec(diff)
                rel_feats.append(d_dir * vk)
                rel_feats.append(d_log * vk)
            else:
                d_norm = diff.norm(dim=-1, keepdim=True)
                rel_feats.append(diff)
                rel_feats.append(torch.log(d_norm + 1e-3) * vk)
            rel_feats.append(vk.expand(b, n, 1))
        if self.config.use_dense_mask:
            dm = obs["dense_mask"].to(ps.dtype)
            if dm.shape != (b, n, nr):
                raise ValueError(
                    f"Expected dense_mask shape {(b, n, nr)}, got {tuple(dm.shape)}"
                )
            rel_feats.append(dm)
        ts = self.anchor_scene_mlp(torch.cat(rel_feats, dim=-1)) * sv[..., None].to(
            ps.dtype
        )
        ee_parts = [r6, obs["grip"]]
        if self.config.use_prev_delta:
            ee_parts.append(obs["prev_delta"])
        if self.config.use_obs_axes:
            ee_parts.append(oe)
        te = self.ee_proj(torch.cat(ee_parts, -1))
        if self.config.bounded_geom:
            anc_in = torch.cat(_bounded_rel_vec(pa_c), dim=-1)
        else:
            pa_norm = pa_c.norm(dim=-1, keepdim=True)
            anc_in = torch.cat((pa_c, pa_norm, torch.log(pa_norm + 1e-3)), dim=-1)
        role_ids = torch.arange(ka, device=dev) // kpr
        ta = (
            self.anchor_geom_mlp(anc_in) + self.anchor_role_emb(role_ids)[None]
        ) * av_f[..., None]
        prim_id = obs.get(
            "primitive_id", torch.zeros((b,), device=dev, dtype=torch.long)
        ).long()
        tp = self.prim_emb(prim_id)[:, None, :].to(ps.dtype)
        n_non_spatial = 1 + self.config.num_registers
        toks_list = [ts, te, ta, tp]
        if self.reg_tokens is not None:
            toks_list.append(self.reg_tokens.to(ps.dtype).expand(b, -1, -1))
        z_ns = torch.zeros((b, n_non_spatial, 3), device=dev, dtype=ps.dtype)
        s_ctx = n + ke + ka + n_non_spatial
        rc = torch.ones((b, s_ctx), device=dev, dtype=torch.bool)
        rc[:, n + ke + ka :] = False
        sc_mask = torch.zeros((b, s_ctx), device=dev, dtype=torch.bool)
        sc_mask[:, :n] = True
        anc_mask = torch.zeros((b, s_ctx), device=dev, dtype=torch.bool)
        anc_mask[:, n + ke : n + ke + ka] = anc_val
        vc = torch.cat(
            (
                sv,
                torch.ones((b, ke), device=dev, dtype=torch.bool),
                anc_val,
                torch.ones((b, n_non_spatial), device=dev, dtype=torch.bool),
            ),
            dim=1,
        )
        return (
            torch.cat(toks_list, dim=1),
            torch.cat((ps, pe, pa_c, z_ns), dim=1),
            rc,
            vc,
            pe,
            sc_mask,
            anc_mask,
        )

    def _encode_ctx(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if self.config.conditioning_mode == "anchor_point":
            return self._encode_ctx_anchor(obs)
        assert self.firewall is not None and self.text_proj is not None
        b, n, m = obs["s_rel"].shape
        ke, dev = obs["p_ee"].shape[1], obs["p_scene"].device
        tv = obs.get(
            "text_valid_mask", torch.ones((b, m), device=dev, dtype=torch.bool)
        )
        sv = obs.get("scene_valid", torch.ones((b, n), device=dev, dtype=torch.bool))
        obs_axes = obs.get("obs_axes")
        if obs_axes is None:
            if self.config.use_obs_axes:
                raise KeyError("obs_axes is required when use_obs_axes=True")
            obs_axes = torch.zeros((b, 6), device=dev, dtype=obs["p_scene"].dtype)
        ps, ns, pe, r6, oe = canonicalize_se2z(
            obs["p_scene"], obs["n_scene"], obs["p_ee"], obs["r_ee"], obs_axes
        )
        p_norm = ps.norm(dim=-1, keepdim=True)
        gm = torch.cat(
            (ps, p_norm, torch.log(p_norm + 1e-3), ns, obs["log_rho"], obs["conf"]),
            -1,
        )
        t_proj = self.text_proj(obs["t_txt"])
        fw_txt = t_proj if self.config.tie_text_proj else obs["t_txt"]
        ts = self.firewall(gm, obs["s_rel"], fw_txt, tv) * sv[..., None].to(ps.dtype)
        ee_parts = [r6, obs["grip"]]
        if self.config.use_prev_delta:
            ee_parts.append(obs["prev_delta"])
        if self.config.use_obs_axes:
            ee_parts.append(oe)
        te = self.ee_proj(torch.cat(ee_parts, -1))
        tt = t_proj
        if self.text_pos is not None:
            if m > self.text_pos.shape[1]:
                raise ValueError(
                    f"Text sequence length {m} exceeds max_text_tokens={self.text_pos.shape[1]}"
                )
            tt = tt + self.text_pos[:, :m]
        tv_ctx = tv
        if self.training and self.config.text_ctx_drop_prob > 0.0:
            keep = torch.rand((b, m), device=dev) >= self.config.text_ctx_drop_prob
            tv_ctx = tv & keep
        if self.text_order is not None:
            tt = self.text_order(tt, tv_ctx)
        tt = tt * tv_ctx[..., None].to(ps.dtype)
        z_m = torch.zeros((b, m, 3), device=dev, dtype=ps.dtype)
        rc = torch.ones((b, n + ke + m), device=dev, dtype=torch.bool)
        rc[:, n + ke :] = False
        vc = torch.cat(
            (sv, torch.ones((b, ke), device=dev, dtype=torch.bool), tv_ctx), 1
        )
        sc_mask = torch.zeros((b, n + ke + m), device=dev, dtype=torch.bool)
        sc_mask[:, :n] = True
        anc_mask = torch.zeros((b, n + ke + m), device=dev, dtype=torch.bool)
        return (
            torch.cat((ts, te, tt), 1),
            torch.cat((ps, pe, z_m), 1),
            rc,
            vc,
            pe,
            sc_mask,
            anc_mask,
        )

    def _build_attn_mask(
        self,
        pos_all: torch.Tensor,
        pos_mask: torch.Tensor,
        vm: torch.Tensor,
        sc_all: torch.Tensor,
        dtype: torch.dtype,
        anc_all: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.config.spatial_decay_mode == "none":
            if self.config.num_registers == 0:
                return None if bool(vm.all()) else vm[:, None, None, :]
            allow = vm[:, None, None, :] & ~(
                (~pos_mask)[:, None, :, None] & sc_all[:, None, None, :]
            )
            return allow
        assert self.spatial_decay_inv_scales is not None
        dist = torch.cdist(
            pos_all.float(),
            pos_all.float(),
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        if self.config.dual_center_decay and anc_all is not None:
            # Core/action queries measure distance to the nearest of {query pos, valid anchors};
            # scene-to-scene attention stays strictly pairwise to block multi-hop far-field leaks.
            d_anc = dist.masked_fill(~anc_all[:, :, None], float("inf")).amin(dim=1)
            core_to_scene = (pos_mask & ~sc_all)[:, :, None] & sc_all[:, None, :]
            dist = torch.where(
                core_to_scene,
                torch.minimum(dist, d_anc[:, None, :]),
                dist,
            )
        dist = dist.to(dtype)
        scaled = dist.unsqueeze(1) * self.spatial_decay_inv_scales.to(dtype)
        if self.config.spatial_decay_mode == "gaussian":
            bias = -0.5 * (scaled * scaled)
        elif self.config.spatial_decay_mode == "plateau":
            excess = F.relu(scaled - 1.0) * (1.0 / 0.35)
            bias = -0.5 * (excess * excess)
        else:
            bias = -scaled
        decay_pair = pos_mask[:, None, :, None] & sc_all[:, None, None, :]
        bias = torch.where(
            decay_pair, bias, torch.zeros((), device=pos_all.device, dtype=dtype)
        )
        block = (~vm[:, None, None, :]) | (
            (~pos_mask)[:, None, :, None] & sc_all[:, None, None, :]
        )
        return bias.masked_fill(block, float("-inf")).to(dtype)

    def _decode(
        self, ctx: tuple[torch.Tensor, ...], x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        c_tok, pos_c, rc, vc, pe, sc_mask, anc_mask = ctx
        b, h, dev, ke = x_t.shape[0], x_t.shape[1], x_t.device, pe.shape[1]
        ta = self.act_proj(x_t.to(c_tok.dtype)) + self.act_pos[:, :h]
        x = torch.cat((c_tok, ta), 1)
        pa = (
            pe[:, :1].expand(b, h, 3)
            if ke == 1
            else pe[:, torch.arange(h, device=dev) % ke]
        )
        oh = torch.ones((b, h), device=dev, dtype=torch.bool)
        pos_mask = torch.cat((rc, oh), 1)
        rm = (
            pos_mask
            if self.config.use_rope3d
            else torch.zeros((b, rc.shape[1] + h), device=dev, dtype=torch.bool)
        )
        vm = torch.cat((vc, oh), 1)
        sc_all = torch.cat(
            (sc_mask, torch.zeros((b, h), device=dev, dtype=torch.bool)), 1
        )
        anc_all = torch.cat(
            (anc_mask, torch.zeros((b, h), device=dev, dtype=torch.bool)), 1
        )
        pos_all = torch.cat((pos_c, pa), 1)
        attn_dtype = (
            torch.get_autocast_dtype(dev.type)
            if torch.is_autocast_enabled(dev.type)
            else c_tok.dtype
        )
        amask = self._build_attn_mask(
            pos_all, pos_mask, vm, sc_all, attn_dtype, anc_all=anc_all
        )
        hdim = self.config.dim // self.config.heads
        cos, sin = self.rope.cos_sin(pos_all, rm, hdim)
        fr = torch.exp(-math.log(1e4) * torch.arange(128, device=dev) / 128.0)
        ang = t.float()[:, None] * fr[None]
        cond = self.t_mlp(torch.cat((ang.cos(), ang.sin()), -1).to(c_tok.dtype))
        for blk in self.blocks:
            x = blk(x, cond, cos, sin, amask=amask)
        sf, scf = self.f_ada(cond).unsqueeze(1).chunk(2, -1)
        return self.head(self.f_norm(x[:, -h:]) * (1.0 + scf) + sf)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        *,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute FM loss if ``actions`` is given, else predict flow velocity."""
        if actions is not None:
            return self.compute_loss(obs, actions, action_mask=action_mask, t=t)
        assert x_t is not None and t is not None
        return self._decode(self._encode_ctx(obs), x_t, t)

    def compute_loss(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        *,
        action_mask: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute subspace-balanced Flow-Matching MSE with stratified time sampling."""
        b, h, da, dev = *actions.shape, actions.device
        af = actions.float() * self.action_scale.to(dev)
        k = self.config.num_t_samples if (t is None and noise is None) else 1
        eps = (
            torch.randn((b, k, h, da), device=dev)
            if noise is None
            else _f32(noise, dev)[:, None]
        )
        if t is None:
            ti = (
                (torch.arange(k, device=dev)[None] + torch.rand((b, k), device=dev)) / k
            ).reshape(b * k)
        else:
            ti = _f32(t, dev).reshape(b * k)
        ae, tv = af[:, None].expand(-1, k, -1, -1), ti.view(b, k, 1, 1)
        x_t = ((1 - tv) * eps + tv * ae).reshape(b * k, h, da)
        tv_gt = (ae - eps).reshape(b * k, h, da)
        ctx = self._encode_ctx(obs)
        if k > 1:
            ctx = tuple(z.repeat_interleave(k, dim=0) for z in ctx)
        sq = (self._decode(ctx, x_t, ti).float() - tv_gt).pow(2)
        mf = (
            torch.ones((b, h, da), device=dev)
            if action_mask is None
            else _f32(action_mask, dev)
        )
        if mf.ndim == 2:
            mf = mf.unsqueeze(-1).expand(b, h, da)
        mf = mf.repeat_interleave(k, dim=0) if k > 1 else mf
        p3 = (sq[..., :3] * mf[..., :3]).sum() / mf[..., :3].sum().clamp_min(1.0)
        r6 = (sq[..., 3:9] * mf[..., 3:9]).sum() / mf[..., 3:9].sum().clamp_min(1.0)
        g1 = (sq[..., 9:10] * mf[..., 9:10]).sum() / mf[..., 9:10].sum().clamp_min(1.0)
        loss = (
            (p3 + r6 + g1) / 3.0
            if self.config.loss_balance == "subspace"
            else (sq * mf).sum() / mf.sum().clamp_min(1.0)
        )
        return loss, {
            "loss": loss.detach(),
            "pos3": p3.detach(),
            "rot6": r6.detach(),
            "grip1": g1.detach(),
        }

    @torch.inference_mode()
    def sample_actions(
        self,
        obs: dict[str, torch.Tensor],
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate rectified-flow ODE from ``t=0`` to ``t=1`` in fixed Euler steps."""
        ctx, c = self._encode_ctx(obs), self.config
        b, dev = ctx[0].shape[0], ctx[0].device
        x = (
            torch.randn((b, c.action_horizon, c.action_dim), device=dev)
            if noise is None
            else _f32(noise, dev).clone()
        )
        dt = 1.0 / float(num_steps)
        for i in range(num_steps):
            x = (
                x
                + dt
                * self._decode(ctx, x, torch.full((b,), i * dt, device=dev)).float()
            )
        return x / self.action_scale.to(dev)
