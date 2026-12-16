# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Strictly-firewalled bounded-frustum depth, normal, and confidence head."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FrustumDepthConfig:
    """Configuration for ``FrustumDepthHead``."""

    num_planes: int = 64
    volume_channels: int = 48
    head_channels: int = 64
    num_3d_blocks: int = 3
    min_src_depth_m: float = 0.02
    conf_err_thresh_m: float = 0.015
    shift_equivariant: bool = False
    local_residual: bool = False
    local_window_radius: int = 4
    depth_only_3d: bool = False
    affinity_agg_passes: int = 0
    dino_hw: tuple[int, int] = (364, 644)

    def __post_init__(self) -> None:
        if (
            min(self.num_planes, self.volume_channels, self.head_channels) < 2
            or self.num_3d_blocks < 1
            or self.local_window_radius < 0
            or isinstance(self.affinity_agg_passes, bool)
            or not isinstance(self.affinity_agg_passes, int)
            or self.affinity_agg_passes < 0
        ):
            raise ValueError("Invalid FrustumDepthConfig dimensions")
        if (
            not isinstance(self.dino_hw, tuple)
            or len(self.dino_hw) != 2
            or not all(
                isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % 14 == 0
                for v in self.dino_hw
            )
        ):
            raise ValueError(
                f"dino_hw must be 2 positive ints divisible by 14, got {self.dino_hw!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["dino_hw"] = list(self.dino_hw)
        return {**d, "model_type": "FrustumDepthHead"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrustumDepthConfig:
        """Deserialize configuration from a dictionary."""
        fields = dict(data)
        if fields.pop("model_type", "FrustumDepthHead") != "FrustumDepthHead":
            raise ValueError("Unexpected model_type for FrustumDepthHead")
        if "dino_hw" in fields:
            raw_hw = fields["dino_hw"]
            if not isinstance(raw_hw, (list, tuple)) or len(raw_hw) != 2:
                raise ValueError(f"Invalid dino_hw: {raw_hw!r}")
            fields["dino_hw"] = (raw_hw[0], raw_hw[1])
        return cls(**fields)


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(next(k for k in range(min(8, ch), 0, -1) if ch % k == 0), ch)


def _resolve_log_depths(
    dr: tuple[float, float] | torch.Tensor, b: int, n_p: int, dev: torch.device
) -> torch.Tensor:
    t = torch.as_tensor(dr, device=dev, dtype=torch.float32)
    t = t.view(1, 2).expand(b, 2) if t.ndim == 1 else t
    if t.shape != (b, 2):
        raise ValueError(f"Expected depth_range [B, 2], got {tuple(t.shape)}")
    d0, d1 = t[:, 0:1], t[:, 1:2]
    if (d0 <= 0).any() or (d1 <= d0).any():
        raise ValueError("depth_range must satisfy 0 < d_min < d_max")
    a = torch.linspace(0.0, 1.0, n_p, device=dev).view(1, n_p)
    return torch.log(d0) + a * (torch.log(d1) - torch.log(d0))


def build_frustum_cost_volume(
    feats: torch.Tensor,
    intrinsics: torch.Tensor,
    cam2base: torch.Tensor,
    *,
    ref_idx: int,
    src_indices: Sequence[int],
    orig_hw: tuple[int, int],
    depth_range: tuple[float, float] | torch.Tensor,
    num_planes: int = 64,
    min_src_depth_m: float = 0.02,
    depth_chunk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build domain-invariant 4-ch volume ``[corr, valid_frac, log_d, sin_tri]``."""
    srcs = [int(s) for s in src_indices]
    if feats.ndim != 5 or not srcs:
        raise ValueError("Expected feats [B, V, C, H, W] and non-empty src_indices")
    b, _, cf, hf, wf = feats.shape
    dev, (ho, wo) = feats.device, (float(orig_hw[0]), float(orig_hw[1]))
    sx, sy = wf / wo, hf / ho
    log_d = _resolve_log_depths(depth_range, b, num_planes, dev)
    depths = torch.exp(log_d)
    intr_f = intrinsics.to(device=dev, dtype=torch.float32)
    c2b_f = cam2base.to(device=dev, dtype=torch.float32)

    gy = torch.arange(hf, device=dev, dtype=torch.float32).view(1, hf, 1) + 0.5
    gx = torch.arange(wf, device=dev, dtype=torch.float32).view(1, 1, wf) + 0.5
    fxr, fyr, cxr, cyr = (x[:, None, None] for x in intr_f[:, ref_idx].unbind(-1))
    ones = torch.ones((b, hf, wf), device=dev)
    rx, ry = (gx - cxr * sx) / (fxr * sx), (gy - cyr * sy) / (fyr * sy)
    rays_r = torch.stack((rx.expand_as(ones), ry.expand_as(ones), ones), 1)
    rays_r = rays_r.reshape(b, 3, hf * wf)
    rays_u = F.normalize(rays_r, dim=1, eps=1e-8)

    r_ref, t_ref = c2b_f[:, ref_idx, :3, :3], c2b_f[:, ref_idx, :3, 3]
    rf = F.normalize(feats[:, ref_idx].float(), dim=1, eps=1e-6)
    corr_s = torch.zeros((b, num_planes, hf, wf), device=dev)
    sin_s, v_cnt = torch.zeros_like(corr_s), torch.zeros_like(corr_s)
    step = max(1, int(depth_chunk))

    for s in srcs:
        sf = F.normalize(feats[:, s].float(), dim=1, eps=1e-6)
        rt = c2b_f[:, s, :3, :3].transpose(-1, -2)
        r_rel = torch.matmul(rt, r_ref)
        t_rel = torch.matmul(rt, (t_ref - c2b_f[:, s, :3, 3]).unsqueeze(-1))
        d_s, u1_s = torch.matmul(r_rel, rays_r), torch.matmul(r_rel, rays_u)
        fxs, fys, cxs, cys = (x[:, None, None] for x in intr_f[:, s].unbind(-1))

        for d0 in range(0, num_planes, step):
            d1 = min(num_planes, d0 + step)
            dc = d1 - d0
            ps = t_rel[:, None] + depths[:, d0:d1, None, None] * d_s[:, None]
            zs = ps[:, :, 2, :]
            zsafe = zs.clamp_min(1e-6)
            us = fxs * (ps[:, :, 0, :] / zsafe) + cxs
            vs = fys * (ps[:, :, 1, :] / zsafe) + cys
            ok = (zs > min_src_depth_m) & (us >= 0) & (us <= wo)
            ok = ok & (vs >= 0) & (vs <= ho)
            g = torch.stack((2.0 * us / wo - 1.0, 2.0 * vs / ho - 1.0), -1)
            sp = F.grid_sample(sf, g.reshape(b, dc * hf, wf, 2), align_corners=False)
            sp = F.normalize(sp.reshape(b, cf, dc, hf, wf), dim=1, eps=1e-6)
            corr = (sp * rf.unsqueeze(2)).sum(1)
            u2 = F.normalize(ps, dim=2, eps=1e-8)
            st = torch.linalg.cross(u1_s[:, None].expand_as(u2), u2, dim=2).norm(dim=2)
            m = ok.reshape(b, dc, hf, wf).float()
            corr_s[:, d0:d1] += corr * m
            sin_s[:, d0:d1] += st.clamp(0.0, 1.0).reshape(b, dc, hf, wf) * m
            v_cnt[:, d0:d1] += m

    hv, den, z0 = v_cnt > 0.0, v_cnt.clamp_min(1.0), torch.zeros_like(corr_s)
    c0, c3 = torch.where(hv, corr_s / den, z0), torch.where(hv, sin_s / den, z0)
    c1 = v_cnt / float(len(srcs))
    c2 = log_d[:, :, None, None].expand(b, num_planes, hf, wf)
    return torch.stack((c0, c1, c2, c3), dim=1), log_d, hv.any(dim=1, keepdim=True)


def compute_cam_fd_normals(
    depth_m: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    orig_hw: tuple[int, int] | None = None,
    min_depth_m: float = 0.05,
    max_jump_m: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute camera-frame masked 2D finite-difference unit normals (``n_z < 0``)."""
    z = depth_m[:, 0].float() if depth_m.ndim == 4 else depth_m.float()
    b, h, w = z.shape
    dev = z.device
    intr = intrinsics.to(device=dev, dtype=torch.float32)
    sx = w / float(orig_hw[1]) if orig_hw is not None else 1.0
    sy = h / float(orig_hw[0]) if orig_hw is not None else 1.0
    u = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w) + 0.5
    v = torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1) + 0.5
    fx, fy, cx, cy = (x.view(b, 1, 1) for x in intr.unbind(-1))
    px, py = (u - cx * sx) * z / (fx * sx), (v - cy * sy) * z / (fy * sy)
    pts = torch.stack((px, py, z), dim=-1)
    p00, z00, z01, z10 = pts[:, :-1, :-1], z[:, :-1, :-1], z[:, :-1, 1:], z[:, 1:, :-1]
    nr = torch.linalg.cross(pts[:, 1:, :-1] - p00, pts[:, :-1, 1:] - p00, dim=-1)
    nm = nr.norm(dim=-1, keepdim=True)
    ok = torch.isfinite(z00) & torch.isfinite(z01) & torch.isfinite(z10)
    ok = ok & (z00 > min_depth_m) & (nm[..., 0] > 1e-8)
    ok = ok & ((z01 - z00).abs() <= max_jump_m) & ((z10 - z00).abs() <= max_jump_m)
    nu = nr / nm.clamp_min(1e-8)
    nu = torch.where((nu * (-p00)).sum(-1, keepdim=True) < 0.0, -nu, nu)
    n_out = torch.zeros((b, 3, h, w), device=dev)
    v_out = torch.zeros((b, 1, h, w), device=dev, dtype=torch.bool)
    n_out[:, :, :-1, :-1] = torch.where(ok.unsqueeze(-1), nu, 0.0).permute(0, 3, 1, 2)
    v_out[:, 0, :-1, :-1] = ok
    return n_out, v_out


class _ResBlock(nn.Module):
    def __init__(
        self,
        conv_cls: type[nn.Module],
        ch: int,
        dil: Any = 1,
        padding_mode: str = "zeros",
        kernel_size: Any = 3,
        padding: Any | None = None,
    ) -> None:
        super().__init__()
        p1 = dil if padding is None else padding
        p2 = 1 if padding is None else padding
        self.c1 = conv_cls(
            ch,
            ch,
            kernel_size,
            padding=p1,
            dilation=dil,
            padding_mode=padding_mode,
            bias=False,
        )
        self.n1, self.n2 = _gn(ch), _gn(ch)
        self.c2 = conv_cls(
            ch,
            ch,
            kernel_size,
            padding=p2,
            padding_mode=padding_mode,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.n2(self.c2(F.silu(self.n1(self.c1(x))))))


def compute_ref_affinity_3x3(ref_feat: torch.Tensor) -> torch.Tensor:
    """Compute intra-view ``3x3`` scalar cosine similarity ``[B, 9, H, W]``."""
    if ref_feat.ndim != 4:
        raise ValueError(f"Expected ref_feat [B, C, H, W], got {tuple(ref_feat.shape)}")
    b, c, h, w = ref_feat.shape
    rf = F.normalize(ref_feat.float(), dim=1, eps=1e-6)
    pad = F.pad(rf, (1, 1, 1, 1), mode="replicate")
    nb = F.unfold(pad, kernel_size=3).view(b, c, 9, h, w)
    return (nb * rf.unsqueeze(2)).sum(dim=1)


def _aggregate_volume_by_affinity(
    v_in: torch.Tensor,
    ref_affinity: torch.Tensor,
    beta: torch.Tensor,
    passes: int,
) -> torch.Tensor:
    """Support-masked bilateral ``3x3`` aggregation of ``corr`` and ``sin_tri``."""
    b, _, d, h, w = v_in.shape
    if ref_affinity.shape != (b, 9, h, w):
        raise ValueError(
            f"Expected ref_affinity {(b, 9, h, w)}, got {tuple(ref_affinity.shape)}"
        )
    w0 = F.softmax(
        beta.to(device=v_in.device, dtype=torch.float32)
        * ref_affinity.to(device=v_in.device, dtype=torch.float32),
        dim=1,
    ).unsqueeze(1)
    corr = v_in[:, 0].float()
    vf = v_in[:, 1].float()
    c2 = v_in[:, 2].float()
    st = v_in[:, 3].float()
    sup = (vf > 0.0).float()
    sup_u = F.unfold(F.pad(sup, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(
        b, d, 9, h, w
    )
    wt = w0 * sup_u
    w_den = wt.sum(dim=2).clamp_min(1e-6)
    for _ in range(passes):
        c_u = F.unfold(F.pad(corr, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(
            b, d, 9, h, w
        )
        s_u = F.unfold(F.pad(st, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(
            b, d, 9, h, w
        )
        corr = torch.where(sup > 0.0, (wt * c_u).sum(dim=2) / w_den, corr)
        st = torch.where(sup > 0.0, (wt * s_u).sum(dim=2) / w_den, st)
    return torch.stack((corr, vf, c2, st), dim=1).to(v_in.dtype)


class FrustumDepthHead(nn.Module):
    """Lightweight 2.5D refinement head consuming ONLY the 4-channel frustum volume."""

    def __init__(self, config: FrustumDepthConfig | None = None) -> None:
        super().__init__()
        self.config = config or FrustumDepthConfig()
        c3, c2 = self.config.volume_channels, self.config.head_channels
        do3 = bool(self.config.depth_only_3d)
        lr = bool(self.config.local_residual or do3)
        pm = "replicate" if lr else "zeros"
        k3: Any = (3, 1, 1) if do3 else 3
        p3: Any = (1, 0, 0) if do3 else 1
        dils = (
            ((1, 1, 1), (1, 1, 1), (1, 1, 1))
            if lr
            else ((1, 1, 1), (2, 1, 1), (4, 1, 1))
        )
        n3 = self.config.num_3d_blocks
        b3 = [
            _ResBlock(
                nn.Conv3d,
                c3,
                dils[min(i, 2)],
                pm,
                kernel_size=k3,
                padding=p3 if do3 else None,
            )
            for i in range(n3)
        ]
        self.trunk3d = nn.Sequential(
            nn.Conv3d(4, c3, k3, padding=p3, padding_mode=pm, bias=False),
            _gn(c3),
            nn.SiLU(),
            *b3,
        )
        self.prob_head = nn.Conv3d(c3, 1, 1)
        if lr:
            self.corr_scale = nn.Parameter(torch.tensor(12.0))
            nn.init.zeros_(self.prob_head.weight)
            nn.init.zeros_(self.prob_head.bias)
        if self.config.affinity_agg_passes > 0:
            self.affinity_beta = nn.Parameter(torch.tensor(8.0))
        self.head2d = nn.Sequential(
            nn.Conv2d(c3 + 4, c2, 3, padding=1, bias=False),
            _gn(c2),
            nn.SiLU(),
            _ResBlock(nn.Conv2d, c2),
            _ResBlock(nn.Conv2d, c2),
        )
        self.normal_out, self.conf_out = nn.Conv2d(c2, 3, 1), nn.Conv2d(c2, 1, 1)

    def forward(
        self,
        volume: torch.Tensor,
        log_d: torch.Tensor,
        ref_affinity: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict metric ``depth_m``, camera ``normal_cam``, and ``confidence``."""
        if volume.ndim != 5 or volume.shape[1] != 4:
            raise ValueError(f"Expected [B, 4, D, H, W], got {tuple(volume.shape)}")
        use_local = bool(self.config.local_residual or self.config.depth_only_3d)
        v_in = volume
        if self.config.shift_equivariant or use_local:
            v_in = torch.stack(
                (
                    volume[:, 0],
                    volume[:, 1],
                    torch.zeros_like(volume[:, 2]),
                    volume[:, 3],
                ),
                dim=1,
            )
        if self.config.affinity_agg_passes > 0:
            if ref_affinity is None:
                raise ValueError(
                    "ref_affinity is required when affinity_agg_passes > 0"
                )
            v_in = _aggregate_volume_by_affinity(
                v_in,
                ref_affinity,
                F.softplus(self.affinity_beta),
                self.config.affinity_agg_passes,
            )
        if self.config.depth_only_3d:
            b_, _, d_, h_, w_ = v_in.shape
            v_ray = v_in.permute(0, 3, 4, 1, 2).reshape(b_ * h_ * w_, 4, d_, 1, 1)
            f3 = (
                self.trunk3d(v_ray)
                .reshape(b_, h_, w_, -1, d_)
                .permute(0, 3, 4, 1, 2)
                .contiguous()
            )
        else:
            f3 = self.trunk3d(v_in)
        logits = self.prob_head(f3).squeeze(1)
        if use_local:
            logits = self.corr_scale * v_in[:, 0] + logits
        vp = volume[:, 1] > 0.0
        ov = vp.any(dim=1, keepdim=True)
        mlog = torch.where(ov & (~vp), torch.full_like(logits, -1e4), logits)
        probs = F.softmax(mlog.float(), dim=1)
        ld = log_d.to(device=probs.device, dtype=torch.float32)[:, :, None, None]
        if use_local:
            pk = mlog.detach().argmax(dim=1, keepdim=True)
            idx = torch.arange(mlog.shape[1], device=mlog.device).view(1, -1, 1, 1)
            win = (idx - pk).abs() <= int(self.config.local_window_radius)
            wlog = torch.where(win & (vp | (~ov)), mlog, torch.full_like(mlog, -1e4))
            wprobs = F.softmax(wlog.float(), dim=1)
            depth_m = torch.exp((wprobs * ld).sum(dim=1, keepdim=True))
        else:
            depth_m = torch.exp((probs * ld).sum(dim=1, keepdim=True))

        f2 = (f3 * probs.to(f3.dtype).unsqueeze(1)).sum(dim=2)
        dt = f2.dtype
        mc = v_in[:, 0].amax(1, keepdim=True).to(dt)
        mv = volume[:, 1].amax(1, keepdim=True).to(dt)
        ent = -(probs * probs.clamp_min(1e-7).log()).sum(1, keepdim=True)
        ent = (ent / math.log(max(probs.shape[1], 2))).to(dt)
        h2 = self.head2d(torch.cat((f2, mc, mv, ov.to(dt), ent), dim=1))
        rn = self.normal_out(h2).float()
        nz = -F.softplus(rn[:, 2:3]) - 1e-4
        ncam = F.normalize(torch.cat((rn[:, 0:2], nz), dim=1), dim=1, eps=1e-6)
        clog = self.conf_out(h2).float()
        return {
            "depth_m": depth_m,
            "normal_cam": ncam,
            "confidence": torch.sigmoid(clog),
            "conf_logits": clog,
            "probs": probs,
            "overlap_mask": ov,
        }


def compute_frustum_loss(
    pred: dict[str, torch.Tensor],
    gt_depth_m: torch.Tensor,
    gt_valid: torch.Tensor,
    *,
    gt_normal_cam: torch.Tensor | None = None,
    gt_normal_valid: torch.Tensor | None = None,
    log_d: torch.Tensor | None = None,
    conf_err_thresh_m: float = 0.015,
    weights: tuple[float, float, float, float] = (1.0, 0.5, 0.5, 0.5),
) -> dict[str, torch.Tensor]:
    """Compute depth, multi-scale gradient, normal, and calibrated confidence losses."""
    dh, ov = pred["depth_m"].float(), pred["overlap_mask"].bool()
    gd, gv = gt_depth_m.float(), gt_valid.bool()
    ov_v = gv & ov
    zero = (
        dh.sum() + pred["normal_cam"].float().sum() + pred["conf_logits"].float().sum()
    ) * 0.0
    lp, lg = torch.log(dh.clamp_min(1e-4)), torch.log(gd.clamp_min(1e-4))
    l_dep = F.smooth_l1_loss(lp[ov_v], lg[ov_v], beta=0.05) if ov_v.any() else zero
    if log_d is not None and ov_v.any():
        ld_v = log_d.to(device=dh.device, dtype=torch.float32)[:, :, None, None]
        step_ld = (ld_v[:, 1:] - ld_v[:, :-1]).mean(dim=1, keepdim=True).clamp_min(1e-4)
        lg_s = torch.where(ov_v, lg, 0.0)
        tgt_p = F.softmax(-0.5 * ((ld_v - lg_s) / (1.5 * step_ld)) ** 2, dim=1)
        l_ce = -(tgt_p * pred["probs"].float().clamp_min(1e-7).log()).sum(1, True)
        l_dep = l_dep + 0.25 * l_ce[ov_v].mean()
    l1_mm = (dh.detach()[ov_v] - gd[ov_v]).abs().mean() * 1e3 if ov_v.any() else zero

    l_grad = zero
    for s in (1, 2):
        p, g, m = lp[:, :, ::s, ::s], lg[:, :, ::s, ::s], ov_v[:, :, ::s, ::s]
        dxg, dyg = g[:, :, :, 1:] - g[:, :, :, :-1], g[:, :, 1:, :] - g[:, :, :-1, :]
        mx = m[:, :, :, 1:] & m[:, :, :, :-1] & (dxg.abs() < 0.15)
        my = m[:, :, 1:, :] & m[:, :, :-1, :] & (dyg.abs() < 0.15)
        if mx.any():
            l_grad = l_grad + (p[:, :, :, 1:] - p[:, :, :, :-1] - dxg).abs()[mx].mean()
        if my.any():
            l_grad = l_grad + (p[:, :, 1:, :] - p[:, :, :-1, :] - dyg).abs()[my].mean()

    l_norm, n_deg = zero, zero
    if gt_normal_cam is not None and gt_normal_valid is not None:
        nv = ov_v & gt_normal_valid.bool()
        if nv.any():
            cos = (pred["normal_cam"].float() * gt_normal_cam.float()).sum(1, True)
            l_norm = (1.0 - cos[nv]).mean()
            n_deg = torch.rad2deg(torch.acos(cos.detach()[nv].clamp(-1, 1))).mean()

    tc = (ov & ((dh.detach() - gd).abs() < float(conf_err_thresh_m))).float()
    clog = pred["conf_logits"].float()
    l_conf = F.binary_cross_entropy_with_logits(clog[gv], tc[gv]) if gv.any() else zero
    wd, wg, wn, wc = weights
    tot = wd * l_dep + wg * l_grad + wn * l_norm + wc * l_conf
    return {
        "loss": tot,
        "loss_depth": l_dep.detach(),
        "loss_grad": l_grad.detach(),
        "loss_normal": l_norm.detach(),
        "loss_conf": l_conf.detach(),
        "depth_l1_mm": l1_mm.detach(),
        "normal_deg": n_deg.detach(),
    }


def upsample_frustum_outputs(
    depth_m: torch.Tensor,
    normal_cam: torch.Tensor,
    confidence: torch.Tensor,
    overlap_mask: torch.Tensor,
    hw: tuple[int, int],
    *,
    mask_non_overlap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upsample frustum predictions ``[B, ...]`` with optional normalized overlap masking."""
    if not mask_non_overlap:
        dm = F.interpolate(depth_m, hw, mode="bilinear", align_corners=False)[:, 0]
        nc = F.interpolate(normal_cam, hw, mode="bilinear", align_corners=False)
        cf = F.interpolate(confidence, hw, mode="bilinear", align_corners=False)[:, 0]
        return dm, nc, cf
    ov_lr = overlap_mask.to(dtype=depth_m.dtype)
    ov = F.interpolate(ov_lr, hw, mode="nearest")[:, 0] > 0.5
    den = F.interpolate(ov_lr, hw, mode="bilinear", align_corners=False)[:, 0]
    ok = ov & (den > 1e-6)
    safe_den = den.clamp_min(1e-6)
    dm_num = F.interpolate(depth_m * ov_lr, hw, mode="bilinear", align_corners=False)[
        :, 0
    ]
    nc_num = F.interpolate(normal_cam * ov_lr, hw, mode="bilinear", align_corners=False)
    cf_num = F.interpolate(
        confidence * ov_lr, hw, mode="bilinear", align_corners=False
    )[:, 0]
    dm = torch.where(ok, dm_num / safe_den, torch.zeros_like(dm_num))
    nc = torch.where(ok[:, None], nc_num / safe_den[:, None], torch.zeros_like(nc_num))
    cf = torch.where(ok, cf_num / safe_den, torch.zeros_like(cf_num))
    return dm, nc, cf
