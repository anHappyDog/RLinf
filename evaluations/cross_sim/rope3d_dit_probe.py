"""Pre-Experiment H4-Mini: Camera-Native 3D RoPE DiT architectural probe."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = (
    "pick bowl next to far from left right of and place on the plate ramekin cookie_box"
).split()
W2I = {w: i for i, w in enumerate(VOCAB)}
TPLS = (
    "pick bowl next to {lm} and place on the plate",
    "pick bowl far from {lm} and place on the plate",
    "pick bowl left of plate and place next to {lm}",
    "pick bowl right of plate and place next to {lm}",
)
POS_SCALE = 0.25
S_KEYS = ("p_scene", "n_scene", "log_rho", "conf", "s_rel")
E_KEYS = ("p_ee", "r_ee", "grip", "prev_delta")


def _rz(a: torch.Tensor) -> torch.Tensor:
    c, s, z, o = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    r = [
        torch.stack([c, -s, z], -1),
        torch.stack([s, c, z], -1),
        torch.stack([z, z, o], -1),
    ]
    return torch.stack(r, 1)


def _u(sh: tuple[int, ...], lo: float, hi: float, d: torch.device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(sh, device=d)


def canonicalize_se2z(
    ps: torch.Tensor, ns: torch.Tensor, pe: torch.Tensor, re: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform 3D inputs into the gravity-aligned EE heading frame (SE(2)+Z)."""
    f, alt = re[:, 0, :2, 0], re[:, 0, :2, 1]
    nrm = f.norm(dim=-1, keepdim=True)
    x = torch.where(nrm > 1e-4, f / nrm.clamp_min(1e-8), F.normalize(alt, dim=-1))
    z, o = torch.zeros_like(x[:, :1]), torch.ones_like(x[:, :1])
    c = [
        torch.cat([x, z], -1),
        torch.cat([-x[:, 1:2], x[:, :1], z], -1),
        torch.cat([z, z, o], -1),
    ]
    ri = torch.stack(c, -1).transpose(-1, -2)
    pr = pe.mean(1, keepdim=True)
    return (
        torch.einsum("bij,bnj->bni", ri, ps - pr),
        torch.einsum("bij,bnj->bni", ri, ns),
        torch.einsum("bij,bkj->bki", ri, pe - pr),
        torch.einsum("bij,bkjl->bkil", ri, re)[..., :2].reshape(*pe.shape[:2], 6),
    )


class RoPE3D(nn.Module):
    """Continuous multi-scale 3D RoPE covering 3 mm to 5 m."""

    def __init__(self, hdim: int = 64) -> None:
        super().__init__()
        sc = torch.logspace(
            math.log10(0.003), math.log10(5.0), hdim // 6, dtype=torch.float64
        )
        self.register_buffer("omega", 1.0 / sc, persistent=False)

    def cos_sin(
        self, pos: torch.Tensor, mask: torch.Tensor, hdim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute [B, 1, S, head_dim] cosine and sine tables."""
        ang = (pos.double().unsqueeze(-1) * self.omega).flatten(2)
        if hdim // 2 > ang.shape[-1]:
            ang = F.pad(ang, (0, hdim // 2 - ang.shape[-1]))
        ang = ang * mask.unsqueeze(-1).double()
        return (
            ang.cos().to(pos.dtype).repeat_interleave(2, -1).unsqueeze(1),
            ang.sin().to(pos.dtype).repeat_interleave(2, -1).unsqueeze(1),
        )

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply interleaved 2D rotations to Q or K."""
        xr = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
        return x * cos.to(x.dtype) + xr * sin.to(x.dtype)


class DiTBlock(nn.Module):
    """AdaLN-Zero DiT block with QK-Norm, 3D RoPE, and SDPA FlashAttention."""

    def __init__(self, dim: int = 512, heads: int = 8) -> None:
        super().__init__()
        self.heads, self.hdim = heads, dim // heads
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn, self.kn = (
            nn.RMSNorm(self.hdim, eps=1e-6),
            nn.RMSNorm(self.hdim, eps=1e-6),
        )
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
        self, x: torch.Tensor, c: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Run one DiT block."""
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).unsqueeze(1).chunk(6, -1)
        h = self.n1(x) * (1.0 + sc1) + s1
        b, s, d = h.shape
        q, k, v = self.qkv(h).view(b, s, 3, self.heads, self.hdim).unbind(2)
        q = RoPE3D.apply(self.qn(q).transpose(1, 2), cos, sin)
        k = RoPE3D.apply(self.kn(k).transpose(1, 2), cos, sin)
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        x = x + g1 * self.proj(out.transpose(1, 2).reshape(b, s, d))
        return x + g2 * self.mlp(self.n2(x) * (1.0 + sc2) + s2)


class RoPE3DActionDiT(nn.Module):
    """~50M Camera-Native 3D RoPE DiT with Visual Firewall semantic binding."""

    def __init__(
        self, dim: int = 512, depth: int = 10, heads: int = 8, collapsed: bool = False
    ) -> None:
        super().__init__()
        self.dim, self.heads = dim, heads
        self.rope = RoPE3D(dim // heads)
        self.log_tau, self.s_bg = (
            nn.Parameter(torch.zeros(1)),
            nn.Parameter(torch.tensor(1.0)),
        )
        self.t_bg = nn.Parameter(torch.randn(1, 1, 256) * 0.02)
        self.s_lin = nn.Linear(1, 256) if collapsed else None
        self.s_proj, self.e_proj = nn.Linear(261, dim), nn.Linear(17, dim)
        self.t_proj, self.a_proj = nn.Linear(256, dim), nn.Linear(10, dim)
        self.a_pos = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.f_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.f_ada, self.head = (
            nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim)),
            nn.Linear(dim, 10),
        )
        for lin in (self.f_ada[1], self.head):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(
        self, obs: dict[str, torch.Tensor], x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow velocity [B, H, 10] from camera-native 3D inputs."""
        b, n, m = obs["s_rel"].shape
        ke, h = obs["p_ee"].shape[1], x_t.shape[1]
        ps, ns, pe, r6 = canonicalize_se2z(
            obs["p_scene"], obs["n_scene"], obs["p_ee"], obs["r_ee"]
        )
        if self.s_lin is not None:
            es = self.s_lin(obs["s_rel"].mean(-1, keepdim=True) * math.sqrt(m))
        else:
            tau = self.log_tau.exp().clamp(0.1, 10.0)
            w = F.softmax(
                torch.cat([obs["s_rel"], self.s_bg.expand(b, n, 1)], -1) / tau, -1
            )
            es = torch.bmm(w, torch.cat([obs["t_txt"], self.t_bg.expand(b, 1, -1)], 1))
        ts = self.s_proj(torch.cat([ns, obs["log_rho"], obs["conf"], es], -1))
        te = self.e_proj(torch.cat([r6, obs["grip"], obs["prev_delta"]], -1))
        x = torch.cat(
            [ts, te, self.t_proj(obs["t_txt"]), self.a_proj(x_t) + self.a_pos[:, :h]], 1
        )
        pa = (
            pe[:, :1].expand(b, h, 3)
            if ke == 1
            else pe[:, torch.arange(h, device=pe.device) % ke]
        )
        pos = torch.cat(
            [ps, pe, torch.zeros(b, m, 3, device=ps.device, dtype=ps.dtype), pa], 1
        )
        mask = torch.ones(b, n + ke + m + h, device=ps.device, dtype=torch.bool)
        mask[:, n + ke : n + ke + m] = False
        cos, sin = self.rope.cos_sin(pos, mask, self.dim // self.heads)
        fr = torch.exp(
            -math.log(1e4) * torch.arange(128, device=t.device, dtype=t.dtype) / 128
        )
        cond = self.t_mlp(
            torch.cat([(t[:, None] * fr).cos(), (t[:, None] * fr).sin()], -1)
        )
        for blk in self.blocks:
            x = blk(x, cond, cos, sin)
        sf, scf = self.f_ada(cond).unsqueeze(1).chunk(2, -1)
        return self.head(self.f_norm(x[:, -h:]) * (1.0 + scf) + sf)

    @torch.inference_mode()
    def sample_ode(self, obs: dict[str, torch.Tensor], steps: int = 10) -> torch.Tensor:
        """Integrate rectified flow ODE from t=0 to t=1 in fixed Euler steps."""
        p = obs["p_scene"]
        x, dt = (
            torch.randn(p.shape[0], 16, 10, device=p.device, dtype=p.dtype),
            1.0 / steps,
        )
        for i in range(steps):
            x = x + dt * self(
                obs,
                x,
                torch.full((p.shape[0],), i * dt, device=p.device, dtype=p.dtype),
            )
        return x


def _raycast(
    cp: torch.Tensor,
    cr: torch.Tensor,
    oc: torch.Tensor,
    orad: torch.Tensor,
    zt: float,
    res: int,
    fov: float,
) -> tuple[torch.Tensor, ...]:
    b, k_obj, d = oc.shape[0], oc.shape[1], cp.device
    f = 0.5 / math.tan(math.radians(fov) * 0.5)
    g = torch.linspace(-0.5, 0.5, res, device=d)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dc = F.normalize(
        torch.stack([torch.full_like(xx, f), -xx, -yy], -1).reshape(-1, 3), dim=-1
    )
    dw, ow = torch.einsum("bij,nj->bni", cr, dc), cp[:, None]
    tb = ((zt - ow[..., 2]) / dw[..., 2].clamp_max(-1e-3)).clamp(0.05, 4.0)
    nb, oid = (
        torch.zeros_like(dw),
        torch.full((b, res * res), -1, device=d, dtype=torch.long),
    )
    nb[..., 2] = 1.0
    for i in range(k_obj):
        ir = 1.0 / orad[:, i : i + 1]
        o_c, rd = (ow - oc[:, i : i + 1]) * ir, dw * ir
        qa, qb, qc = (rd * rd).sum(-1), (o_c * rd).sum(-1), (o_c * o_c).sum(-1) - 1.0
        disc = qb * qb - qa * qc
        th = (-qb - disc.clamp_min(0).sqrt()) / qa.clamp_min(1e-6)
        hit = (disc > 0) & (th > 0.04) & (th < tb)
        nh = F.normalize(
            (ow + th[..., None] * dw - oc[:, i : i + 1]) * (ir * ir), dim=-1
        )
        tb, nb, oid = (
            torch.where(hit, th, tb),
            torch.where(hit[..., None], nh, nb),
            torch.where(hit, i, oid),
        )
    tn = (tb + torch.randn_like(tb) * 0.008).clamp_min(0.04)
    nb = F.normalize(nb + torch.randn_like(nb) * 0.03, dim=-1)
    lr = (2.0 * torch.log((tn / (f * res)).clamp_min(1e-5)))[..., None]
    cf = (0.95 - 0.12 * (tn / 2.0).clamp(0, 1) + torch.randn_like(tn) * 0.02).clamp(
        0.5, 1.0
    )
    return ow + tn[..., None] * dw, nb, lr, cf[..., None], oid


def generate_relational_batch(
    b: int, ve: torch.Tensor, split: str = "id", seed: int | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Generate synthetic 3D relational pick-and-place scenes (NOT a physics sim)."""
    d = ve.device
    if seed is not None:
        torch.manual_seed(seed)
    nd = 4 if split == "ood_yaw_dist" else 2
    sh = torch.tensor(
        [0.4, -0.3, 0.15] if split == "ood_shift" else [0.0, 0.0, 0.0], device=d
    )
    r_sc = _rz(
        (math.pi if split == "ood_yaw_dist" else 0.0)
        + _u((b,), -math.pi / 3, math.pi / 3, d)
    )
    pl = _u((b, 2), -0.04, 0.04, d)
    bl = pl + torch.stack([_u((b,), -0.12, 0.12, d), _u((b,), 0.12, 0.20, d)], -1)
    br = pl + torch.stack([_u((b,), -0.12, 0.12, d), -_u((b,), 0.12, 0.20, d)], -1)
    sw, nl = (
        torch.randint(0, 2, (b,), device=d).bool(),
        torch.randint(0, 2, (b,), device=d).bool(),
    )
    pa, pb = torch.where(sw[:, None], br, bl), torch.where(sw[:, None], bl, br)
    anc = torch.where(nl[:, None], bl, br)
    lm = anc + torch.stack(
        [
            _u((b,), -0.07, 0.07, d),
            torch.where(nl, 1.0, -1.0) * _u((b,), 0.10, 0.14, d),
        ],
        -1,
    )
    ad = (2 * math.pi * torch.arange(nd, device=d) / nd)[None] + _u(
        (b, nd), 0.0, 0.8, d
    )
    pd = pl[:, None] + _u((b, nd, 1), 0.26, 0.33, d) * torch.stack(
        [ad.cos(), ad.sin()], -1
    )
    xy = torch.cat([torch.stack([pa, pb, lm, pl], 1), pd], 1)
    rxy, rz = (
        _u((b, xy.shape[1]), 0.058, 0.072, d),
        _u((b, xy.shape[1]), 0.040, 0.056, d),
    )
    orad = torch.stack([rxy, rxy, rz], -1)
    ow = (
        torch.einsum("bij,bkj->bki", r_sc, torch.cat([xy, 0.5 * rz[..., None]], -1))
        + sh
    )
    tid, lmb, hold = (
        torch.randint(0, 4, (b,), device=d),
        torch.randint(0, 2, (b,), device=d),
        torch.randint(0, 2, (b,), device=d),
    )
    si = torch.where(
        tid == 0,
        (nl ^ sw).long(),
        torch.where(
            tid == 1,
            (~(nl ^ sw)).long(),
            torch.where(tid == 2, (~sw).long(), sw.long()),
        ),
    )
    ar = torch.arange(b, device=d)
    p_src, p_wrg = ow[ar, si], ow[ar, 1 - si]
    p_nlm = ow[:, 2].clone()
    p_nlm[:, :2] += 0.06 * F.normalize(ow[:, 3, :2] - ow[:, 2, :2], dim=-1)
    p_dst, p_alt = (
        torch.where((tid < 2)[:, None], ow[:, 3], p_nlm),
        torch.where((tid < 2)[:, None], p_nlm, ow[:, 3]),
    )
    p_ee = (
        torch.einsum(
            "bij,bj->bi",
            r_sc,
            torch.cat([_u((b, 2), -0.14, 0.14, d), _u((b, 1), 0.24, 0.32, d)], -1),
        )
        + sh
    )
    pr = _u((b,), -0.17, 0.17, d)
    cp, sp, z, o = pr.cos(), pr.sin(), torch.zeros_like(pr), torch.ones_like(pr)
    r_ee = r_sc @ torch.stack(
        [
            torch.stack([cp, z, sp], -1),
            torch.stack([z, o, z], -1),
            torch.stack([-sp, z, cp], -1),
        ],
        1,
    )
    vis = ow.clone()
    vis[hold.bool(), si[hold.bool()]] = p_ee[hold.bool()] + torch.tensor(
        [0.0, 0.0, 2.0], device=d
    )
    ep = (
        torch.einsum("bij,j->bi", r_sc, torch.tensor([-0.55, 0.0, 0.65], device=d)) + sh
    )
    ef = F.normalize(sh[None] - ep, dim=-1)
    el = F.normalize(
        torch.cross(torch.tensor([0.0, 0.0, 1.0], device=d).expand_as(ef), ef, dim=-1),
        dim=-1,
    )
    wf = F.normalize(
        torch.einsum("bij,j->bi", r_sc, torch.tensor([0.25, 0.0, -1.0], device=d)),
        dim=-1,
    )
    pe = _raycast(
        ep,
        torch.stack([ef, el, torch.cross(ef, el, dim=-1)], -1),
        vis,
        orad,
        float(sh[2]),
        16,
        60.0,
    )
    pw = _raycast(
        p_ee,
        torch.stack([wf, r_sc[:, :, 1], torch.cross(wf, r_sc[:, :, 1], dim=-1)], -1),
        vis,
        orad,
        float(sh[2]),
        32,
        76.0,
    )
    ps, ns, lr, cf, oid = (torch.cat([a, c], 1) for a, c in zip(pw, pe))
    tids, srel = (
        torch.zeros(b, 10, device=d, dtype=torch.long),
        torch.randn(b, ps.shape[1], 10, device=d) * 0.45,
    )
    for ti, tpl in enumerate(TPLS):
        for lv, lw in enumerate(("ramekin", "cookie_box")):
            sel = (tid == ti) & (lmb == lv)
            if not sel.any():
                continue
            ws = tpl.format(lm=lw).split()
            tids[sel], osel = torch.tensor([W2I[w] for w in ws], device=d), oid[sel]
            sig = 3.0 + torch.randn_like(osel.float()) * 0.5
            srel[sel, :, 1] += ((osel == 0) | (osel == 1)).float() * sig
            srel[sel, :, ws.index(lw)] += (osel == 2).float() * sig
            srel[sel, :, ws.index("plate")] += (osel == 3).float() * sig
            srel[sel, :, 1] += (
                (osel >= 4) & (torch.rand_like(osel.float()) < 0.10)
            ).float() * 1.4
    goal = torch.where(hold.bool()[:, None], p_dst, p_src) + torch.tensor(
        [0.0, 0.0, 0.04], device=d
    )
    dh = torch.einsum("bij,bj->bi", r_sc.transpose(-1, -2), goal - p_ee) / POS_SCALE
    alp = torch.linspace(1 / 16, 1.0, 16, device=d).view(1, 16, 1)
    chk = torch.zeros(b, 16, 10, device=d)
    chk[..., :3], chk[..., 3], chk[..., 7] = dh[:, None] * alp, 1.0, 1.0
    g0, g1 = (1.0 - hold.float()).view(b, 1, 1), hold.float().view(b, 1, 1)
    chk[..., 9:10] = torch.where(alp > 0.85, g1, g0)
    obs = {
        "p_scene": ps,
        "n_scene": ns,
        "log_rho": lr,
        "conf": cf,
        "s_rel": srel,
        "t_txt": ve[tids],
        "p_ee": p_ee[:, None],
        "r_ee": r_ee[:, None],
        "grip": g0,
        "prev_delta": torch.zeros(b, 1, 10, device=d),
    }
    meta = {
        "target_chunk": chk,
        "holding": hold,
        "r_scene": r_sc,
        "p_ee": p_ee,
        "p_src": p_src,
        "p_wrong": p_wrg,
        "p_dest": p_dst,
        "p_alt_dest": p_alt,
    }
    return obs, meta


def _slice_obs(
    obs: dict[str, torch.Tensor], nt: int, ke: int = 1
) -> dict[str, torch.Tensor]:
    idx = torch.arange(nt, device=obs["p_scene"].device) % obs["p_scene"].shape[1]
    return {
        k: (
            v[:, idx]
            if k in S_KEYS
            else (
                v.repeat(1, ke, *([1] * (v.ndim - 2))) if k in E_KEYS and ke > 1 else v
            )
        )
        for k, v in obs.items()
    }


def _time_cuda(
    fn: Callable[[], Any], warm: int, iters: int, d: torch.device
) -> list[float]:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(d)
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize(d)
        ts.append(e0.elapsed_time(e1))
    return ts


def _flow_step(
    m: RoPE3DActionDiT,
    opt: torch.optim.Optimizer,
    ob: dict[str, torch.Tensor],
    chk: torch.Tensor,
    clip: bool = False,
) -> float:
    opt.zero_grad(set_to_none=True)
    x0, ts = torch.randn_like(chk), torch.rand(chk.shape[0], device=chk.device)
    xt = (1.0 - ts[:, None, None]) * x0 + ts[:, None, None] * chk
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = F.mse_loss(m(ob, xt, ts), chk - x0)
    loss.backward()
    if clip:
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    return float(loss.item())


@torch.inference_mode()
def run_check1_invariance(m: RoPE3DActionDiT, ve: torch.Tensor) -> dict[str, Any]:
    """Check 1: Exact SE(2)+Z invariance, raw RoPE invariance, and multi-view/bimanual shapes."""
    d = ve.device
    m.eval()
    for blk in m.blocks:
        nn.init.normal_(blk.ada[1].weight, std=0.05)
    nn.init.normal_(m.f_ada[1].weight, std=0.05)
    nn.init.normal_(m.head.weight, std=0.1)
    obs, _ = generate_relational_batch(4, ve, "id", seed=123)
    x_t, t = torch.randn(4, 16, 10, device=d), torch.full((4,), 0.4, device=d)
    q, k, p = (
        torch.randn(2, 8, 64, 64, device=d),
        torch.randn(2, 8, 64, 64, device=d),
        torch.randn(2, 64, 3, device=d),
    )
    dp, m1 = (
        torch.tensor([1.5, -0.8, 0.15], device=d),
        torch.ones(2, 64, device=d, dtype=torch.bool),
    )
    c0, s0 = m.rope.cos_sin(p, m1, 64)
    c1, s1 = m.rope.cos_sin(p + dp, m1, 64)
    a0 = (RoPE3D.apply(q, c0, s0) @ RoPE3D.apply(k, c0, s0).transpose(-1, -2)) / 8.0
    a1 = (RoPE3D.apply(q, c1, s1) @ RoPE3D.apply(k, c1, s1).transpose(-1, -2)) / 8.0
    rope_err = float((a0 - a1).abs().max())
    v0 = m(obs, x_t, t)
    v0_max = float(v0.abs().max())
    errs = {"pure_rope_translation_max_err": rope_err, "v0_max_abs": v0_max}
    for deg in (0, 90, 180):
        rz = _rz(torch.tensor([math.radians(deg)], device=d))[0]
        ob2 = {
            **obs,
            "p_scene": obs["p_scene"] @ rz.T + dp,
            "n_scene": obs["n_scene"] @ rz.T,
            "p_ee": obs["p_ee"] @ rz.T + dp,
            "r_ee": rz @ obs["r_ee"],
        }
        errs[f"trans_plus_yaw{deg}_max_dv"] = float((v0 - m(ob2, x_t, t)).abs().max())
    cfgs = (
        ("V1_256_K1", 256, 1),
        ("V2_1280_K1", 1280, 1),
        ("V3_1536_K1", 1536, 1),
        ("V2_1280_K2_bimanual", 1280, 2),
    )
    shapes = {
        lbl: list(m(_slice_obs(obs, nt, ke), x_t, t).shape) for lbl, nt, ke in cfgs
    }
    max_dv = max(errs[f"trans_plus_yaw{deg}_max_dv"] for deg in (0, 90, 180))
    return {
        "pass": v0_max > 0.1 and max_dv < 1e-4 and rope_err < 1e-4,
        "errors": errs,
        "shapes": shapes,
    }


def run_check2_benchmark(m: RoPE3DActionDiT, ve: torch.Tensor) -> dict[str, Any]:
    """Check 2: CUDA-synced bf16 inference latency and training throughput/VRAM on A100."""
    d, inf_res, tr_res = ve.device, {}, {}
    m.eval()
    base, _ = generate_relational_batch(1, ve, "id", seed=7)
    for nt in (512, 832, 1280, 1536):
        ob = _slice_obs(base, nt)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(d)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tt = torch.tensor(_time_cuda(lambda: m.sample_ode(ob, 10), 8, 30, d))
        inf_res[f"N_{nt}"] = {
            "mean_ms": round(float(tt.mean()), 2),
            "p50_ms": round(float(tt.median()), 2),
            "p95_ms": round(float(torch.quantile(tt, 0.95)), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(d) / 1e9, 3),
        }
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    for bs in (32, 64):
        ob, meta = generate_relational_batch(bs, ve, "id", seed=11)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(d)
        ms = float(
            torch.tensor(
                _time_cuda(
                    lambda: _flow_step(m, opt, ob, meta["target_chunk"]), 5, 20, d
                )
            ).mean()
        )
        tr_res[f"BS_{bs}"] = {
            "ms_per_step": round(ms, 2),
            "samples_per_sec": round(bs * 1000.0 / ms, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(d) / 1e9, 3),
        }
    return {"inference_10step_ode_bf16": inf_res, "training_N1280_bf16": tr_res}


def _train_and_eval(
    ve: torch.Tensor, collapsed: bool, steps: int, bs: int
) -> dict[str, Any]:
    d = ve.device
    torch.manual_seed(42)
    m = RoPE3DActionDiT(collapsed=collapsed).to(d)
    opt = torch.optim.AdamW(
        m.parameters(), lr=4e-4, weight_decay=1e-2, betas=(0.9, 0.95)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    t0, losses = time.time(), []
    m.train()
    for step in range(steps):
        ob, meta = generate_relational_batch(bs, ve, "id")
        loss = _flow_step(m, opt, ob, meta["target_chunk"], clip=True)
        sched.step()
        if step in (0, steps // 4, steps // 2, steps - 1):
            losses.append(round(loss, 4))
    train_sec, splits = round(time.time() - t0, 1), {}
    m.eval()
    for si, split in enumerate(("id", "ood_shift", "ood_yaw_dist")):
        s_ok = s_n = d_ok = d_n = 0
        errs = []
        for ci in range(4):
            ob, mt = generate_relational_batch(
                50, ve, split, seed=10000 + si * 100 + ci
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = m.sample_ode(ob, steps=10).float()
            p_end = mt["p_ee"] + torch.einsum(
                "bij,bj->bi", mt["r_scene"], pred[:, -1, :3] * POS_SCALE
            )
            hold, pick = mt["holding"].bool(), ~mt["holding"].bool()
            goal = torch.where(hold[:, None], mt["p_dest"], mt["p_src"]) + torch.tensor(
                [0.0, 0.0, 0.04], device=d
            )
            errs.append((p_end - goal).norm(dim=-1) * 1000.0)
            if pick.any():
                s_ok += int(
                    (
                        (p_end[pick, :2] - mt["p_src"][pick, :2]).norm(dim=-1)
                        < (p_end[pick, :2] - mt["p_wrong"][pick, :2]).norm(dim=-1)
                    ).sum()
                )
                s_n += int(pick.sum())
            if hold.any():
                d_ok += int(
                    (
                        (p_end[hold, :2] - mt["p_dest"][hold, :2]).norm(dim=-1)
                        < (p_end[hold, :2] - mt["p_alt_dest"][hold, :2]).norm(dim=-1)
                    ).sum()
                )
                d_n += int(hold.sum())
        ae = torch.cat(errs)
        splits[split] = {
            "source_selection_acc_pct": round(100.0 * s_ok / max(s_n, 1), 2),
            "dest_selection_acc_pct": round(100.0 * d_ok / max(d_n, 1), 2),
            "endpoint_err_mean_mm": round(float(ae.mean()), 2),
            "endpoint_err_median_mm": round(float(ae.median()), 2),
            "n_pick": s_n,
            "n_place": d_n,
        }
    return {"train_sec": train_sec, "loss_milestones": losses, "splits": splits}


def main() -> None:
    """Run all three H4-Mini verification checks and write summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = torch.device("cuda:0")
    torch.manual_seed(0)
    ve = nn.init.orthogonal_(torch.empty(len(VOCAB), 256, device=d))
    m = RoPE3DActionDiT().to(d)
    summary = {
        "gpu": torch.cuda.get_device_name(d),
        "torch_version": torch.__version__,
        "param_count": sum(p.numel() for p in m.parameters()),
        "check1_invariance": run_check1_invariance(m, ve),
        "check2_benchmark": run_check2_benchmark(m, ve),
    }
    del m
    torch.cuda.empty_cache()
    summary["check3_relational_disambiguation"] = {
        "benchmark_scope": "controlled_synthetic_3d_relational_microbenchmark_not_physics_sim",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "model_a_full_tokenwise_sv": _train_and_eval(
            ve, False, args.steps, args.batch_size
        ),
        "model_b_collapsed_1scalar_sv": _train_and_eval(
            ve, True, args.steps, args.batch_size
        ),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
