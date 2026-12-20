# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Differentiable boundary FK, online actuation tracking, and 3D goal constraint energy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from . import schema as rs

ROBOTIQ_TCP_Z_M: float = 0.1442
ROBOTIQ_PAD_TIP_OFFSET_M: float = 0.01875
GOAL_KINDS = (
    "move_to_target",
    "pull_along_dir",
    "hold_and_transport",
    "clear_corridor",
)


@lru_cache(maxsize=64)
def _ee_template_np(
    fl: float, phz: float, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z3, q0 = np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0])
    p0, n0, r0 = rs.ee_surface_from_pose(z3, q0, 0.0, fl, phz, mode)
    p2, _, _ = rs.ee_surface_from_pose(z3, q0, 2.0, fl, phz, mode)
    return p0, np.round(p2 - p0).astype(np.float32), n0, r0


def ee_surface_from_pose_torch(
    pos: torch.Tensor,
    rot: torch.Tensor,
    grip_w: torch.Tensor | float,
    finger_len: float = 0.064,
    palm_half_z: float = 0.014,
    ee_mode: str = rs.EE_MODE_PARALLEL_JAW,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch replica of ``schema.ee_surface_from_pose``."""
    if pos.shape[-1] != 3 or rot.shape[-2:] != (3, 3):
        raise ValueError(f"Bad shapes: pos={pos.shape}, rot={rot.shape}")
    dt, dev = torch.promote_types(pos.dtype, rot.dtype), pos.device
    gw = torch.as_tensor(grip_w, device=dev, dtype=dt)
    lead = torch.broadcast_shapes(pos.shape[:-1], rot.shape[:-2], gw.shape)
    p_b, r_b = pos.to(dev, dt).expand(*lead, 3), rot.to(dev, dt).expand(*lead, 3, 3)
    hw = 0.5 * (gw.expand(*lead) if lead else gw).clamp(min=0.0)
    tpl = _ee_template_np(float(finger_len), float(palm_half_z), ee_mode)
    bp, dp, bn, br = (torch.as_tensor(a, device=dev, dtype=dt) for a in tpl)
    lp = bp + hw[..., None, None] * dp
    wp = torch.einsum("...ij,...kj->...ki", r_b, lp) + p_b.unsqueeze(-2)
    wn = F.normalize(torch.einsum("...ij,kj->...ki", r_b, bn), dim=-1, eps=1e-12)
    return wp, wn, br.expand(*lead, rs.NUM_EE_PTS).clone()


def robotiq_2f85_aperture_torch(
    grip_closedness: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Robotiq 2F-85 4-bar linkage ``(aperture_m, z_pad_in_tcp_m)``."""
    g = torch.as_tensor(grip_closedness)
    g = g if torch.is_floating_point(g) else g.float()
    th = 0.85 * g.clamp(0.0, 1.0)
    c, s = torch.cos(th), torch.sin(th)
    y_pad = 0.0054058 + 0.0376 * c - 0.043 * s
    z_pad = (0.087324 + 0.0376 * s + 0.043 * c) - ROBOTIQ_TCP_Z_M
    return (2.0 * y_pad).clamp(min=0.0), z_pad


def rot6d_to_rotmat_torch(rot6d: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Gram-Schmidt orthonormalization mapping ``(..., 6)`` to ``SO(3)`` ``(..., 3, 3)``."""
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Expected rot6d (..., 6), got {tuple(rot6d.shape)}")
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(eps)
    u2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = u2 / u2.norm(dim=-1, keepdim=True).clamp_min(eps)
    return torch.stack((b1, b2, torch.linalg.cross(b1, b2, dim=-1)), dim=-1)


def ee_local_delta_pose6d_to_boundary(
    cur_pos: torch.Tensor,
    cur_rot: torch.Tensor,
    cur_grip_w: torch.Tensor | float,
    action_chunk: torch.Tensor,
    *,
    finger_len: float = 0.064,
    palm_half_z: float = 0.014,
    ee_mode: str = rs.EE_MODE_PARALLEL_JAW,
    grip_mode: str = "width",
    max_open: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out ``action_chunk [..., H, 10]`` (local dpos3 + rot6d + grip) to boundary."""
    if action_chunk.shape[-1] != 10 or action_chunk.ndim < 2:
        raise ValueError(f"Expected (..., H, 10), got {tuple(action_chunk.shape)}")
    dt = torch.promote_types(cur_pos.dtype, cur_rot.dtype)
    dt = torch.promote_types(dt, action_chunk.dtype)
    dev, lead, hor = (
        action_chunk.device,
        action_chunk.shape[:-2],
        action_chunk.shape[-2],
    )
    p_h = cur_pos.to(dev, dt).expand(*lead, 3)
    r_h = cur_rot.to(dev, dt).expand(*lead, 3, 3)
    gw = torch.as_tensor(cur_grip_w, device=dev, dtype=dt)
    g_h = gw.expand(*lead) if lead else gw
    act = action_chunk.to(dev, dt)
    ps, rs_l, gs = [], [], []
    for h in range(hor):
        p_h = p_h + torch.einsum("...ij,...j->...i", r_h, act[..., h, :3])
        r_h = torch.matmul(r_h, rot6d_to_rotmat_torch(act[..., h, 3:9]))
        gr = act[..., h, 9]
        if grip_mode == "width":
            g_h = gr.clamp(0.0, max_open)
        elif grip_mode == "delta_width":
            g_h = (g_h + gr).clamp(0.0, max_open)
        elif grip_mode == "robotiq_closedness":
            g_h = robotiq_2f85_aperture_torch(gr)[0]
        else:
            raise ValueError(f"Unsupported grip_mode: {grip_mode!r}")
        ps.append(p_h)
        rs_l.append(r_h)
        gs.append(g_h)
    return ee_surface_from_pose_torch(
        torch.stack(ps, -2),
        torch.stack(rs_l, -3),
        torch.stack(gs, -1),
        finger_len,
        palm_half_z,
        ee_mode,
    )


def _step_clip(dx: torch.Tensor, cxy: torch.Tensor, cz: torch.Tensor) -> torch.Tensor:
    dc = dx.mean(dim=-2)
    nxy = dc[..., :2].norm(dim=-1, keepdim=True)
    shp = (*cxy.shape, *((1,) * (nxy.ndim - cxy.ndim)))
    cxy_v, cz_v = cxy.view(shp), cz.view(shp)
    cxy_s = torch.where(torch.isfinite(cxy_v), cxy_v, 1e6)
    cz_s = torch.where(torch.isfinite(cz_v), cz_v, 1e6)
    sc = torch.where(nxy > cxy_s, cxy_s / nxy.clamp_min(1e-8), 1.0)
    dc_c = torch.cat((dc[..., :2] * sc, dc[..., 2:3].clamp(-cz_s, cz_s)), dim=-1)
    return dx + (dc_c - dc).unsqueeze(-2)


def _fit_axis_clip(
    err: torch.Tensor,
    dx: torch.Tensor,
    cap: torch.Tensor,
    a_lin: torch.Tensor,
    m_lin: torch.Tensor,
    inf_b: torch.Tensor,
    is_vec: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mag = dx.norm(dim=-1) if is_vec else dx.abs()
    u = mag < 0.96 * cap[:, None]
    um = u[..., None] if is_vec else u
    den = (err * err * um).sum(1)
    num = (err * dx * um).sum(1)
    a_u = torch.where(den > 1e-6, ((num + 1e-7) / (den + 1e-7)).clamp(0.1, 1.0), 1.0)
    pred = a_u[:, None] * err
    if is_vec:
        nrm = pred.norm(dim=-1, keepdim=True)
        sc = torch.where(
            nrm > cap[:, None, None], cap[:, None, None] / nrm.clamp_min(1e-8), 1.0
        )
        mc = (pred * sc - dx).pow(2).mean((1, 2))
        ex = (err * err).sum((1, 2)) > 1e-4
    else:
        mc = (pred.clamp(-cap[:, None], cap[:, None]) - dx).pow(2).mean(1)
        ex = (err * err).sum(1) > 1e-4
    uc = (mc < 0.85 * m_lin - 1e-10) & (cap > 0.005) & ex
    a_out = torch.where(uc[:, None] if is_vec else uc, a_u, a_lin)
    return a_out, torch.where(uc, cap, inf_b), torch.where(uc, mc, m_lin)


def online_tracked_fk(
    ee_hist: torch.Tensor,
    ee_cmd_hist: torch.Tensor,
    ee_cmd_fut: torch.Tensor,
    *,
    fit_clip: bool = True,
    return_params: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Zero-param online 1st-order lag + delay ``d in {0, 1}`` + optional step-clip."""
    if ee_hist.ndim != 4 or ee_cmd_hist.shape != ee_hist.shape:
        raise ValueError("Expected matching [B, L, P, 3] histories")
    if ee_cmd_fut.ndim not in (4, 5):
        raise ValueError("Expected ee_cmd_fut [B, (C,) H, P, 3]")
    sq = ee_cmd_fut.ndim == 4
    fut = ee_cmd_fut.unsqueeze(1) if sq else ee_cmd_fut
    bsz, n_cand, hor = fut.shape[:3]
    dt, dev = fut.dtype, fut.device
    eh, ch = ee_hist.to(dev, dt), ee_cmd_hist.to(dev, dt)
    ec, cc = eh.mean(dim=2), ch.mean(dim=2)
    dx_c = ec[:, 1:] - ec[:, :-1]
    inf_b = torch.full((bsz,), float("inf"), device=dev, dtype=dt)
    cxy_h = dx_c[..., :2].norm(dim=-1).amax(1).clamp_min(0.004)
    cz_h = dx_c[..., 2].abs().amax(1).clamp_min(0.004)

    def _fit(d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        err = (cc[:, 1:] if d == 0 else cc[:, :-1]) - ec[:, :-1]
        num, den = (err * dx_c).sum(1), (err * err).sum(1)
        di = den.sum(-1)
        ai = torch.where(
            di > 1e-5, (num.sum(-1) / di.clamp_min(1e-7)).clamp(0.15, 1.0), 1.0
        )
        wp = 1e-7 + 1e-4 * torch.exp(-den / 2e-5)
        al = ((num + wp * ai[:, None]) / (den + wp)).clamp(0.1, 1.0)
        res = al[:, None] * err - dx_c
        mxy, mz = res[..., :2].pow(2).mean((1, 2)), res[..., 2].pow(2).mean(1)
        if not fit_clip:
            return al, inf_b, inf_b, (2.0 * mxy + mz) / 3.0
        axy, cxy, o_xy = _fit_axis_clip(
            err[..., :2], dx_c[..., :2], cxy_h, al[..., :2], mxy, inf_b, True
        )
        az, cz, o_z = _fit_axis_clip(
            err[..., 2], dx_c[..., 2], cz_h, al[..., 2], mz, inf_b, False
        )
        return torch.cat((axy, az[:, None]), dim=-1), cxy, cz, (2.0 * o_xy + o_z) / 3.0

    a0, x0, z0, m0 = _fit(0)
    a1, x1, z1, m1 = _fit(1)
    d1 = m1 < (m0 - 1e-10)
    alpha = torch.where(d1[:, None], a1, a0)
    cxy, cz = torch.where(d1, x1, x0), torch.where(d1, z1, z0)
    xc, cl = (
        eh[:, -1:].expand(bsz, n_cand, -1, -1),
        ch[:, -1:].expand(bsz, n_cand, -1, -1),
    )
    outs = []
    # Rigid-object contact clamp: if jaw history is stalled wider than commanded,
    # closing commands cannot penetrate narrower than current observed separation.
    has_jaw = eh.shape[2] == 32 and eh.shape[1] >= 2
    if has_jaw:
        sep_o = (eh[:, :, 8:20].mean(2) - eh[:, :, 20:32].mean(2)).norm(dim=-1)
        sep_c = (ch[:, :, 8:20].mean(2) - ch[:, :, 20:32].mean(2)).norm(dim=-1)
        sep_c_eff = torch.where(d1, sep_c[:, -2], sep_c[:, -1])
        stalled = (sep_o[:, -1] - sep_c_eff > 0.004) & (
            (sep_o[:, -1] - sep_o[:, -2]).abs() < 0.003
        )
        min_sep = sep_o[:, -1]  # [B]
    for h in range(hor):
        up = cl if h == 0 else fut[:, :, h - 1]
        uh = torch.where(d1[:, None, None, None], up, fut[:, :, h])
        if has_jaw:
            fl, fr = uh[:, :, 8:20].mean(2), uh[:, :, 20:32].mean(2)
            diff = fl - fr
            cur_s = diff.norm(dim=-1)
            need = stalled[:, None] & (cur_s < min_sep[:, None]) & (cur_s > 1e-4)
            shift = 0.5 * (min_sep[:, None] - cur_s).clamp_min(0.0)
            u_dir = diff / cur_s.clamp_min(1e-6)[..., None]
            dv = torch.where(need[..., None], shift[..., None] * u_dir, 0.0)
            uh = uh.clone()
            uh[:, :, 8:20] = uh[:, :, 8:20] + dv[:, :, None, :]
            uh[:, :, 20:32] = uh[:, :, 20:32] - dv[:, :, None, :]
        xc = xc + _step_clip(alpha[:, None, None] * (uh - xc), cxy, cz)
        outs.append(xc)
    out = torch.stack(outs, dim=2)
    out = out.squeeze(1) if sq else out
    if return_params:
        return out, {"delay": d1.long(), "alpha": alpha, "clip_xy": cxy, "clip_z": cz}
    return out


@dataclass(frozen=True)
class GoalConstraint:
    """Sparse relational 3D goal constraint (zero dense future flow, zero ``obj_id``)."""

    kind: str
    anchor_world: torch.Tensor | Sequence[float]
    anchor_radius_m: float = 0.06
    target_pos_world: torch.Tensor | Sequence[float] | None = None
    target_dir_world: torch.Tensor | Sequence[float] | None = None
    maintain_contact: bool = False
    clear_radius_m: float = 0.12
    sigma_m: float = 0.03

    def __post_init__(self) -> None:
        if self.kind not in GOAL_KINDS:
            raise ValueError(f"Unsupported goal kind={self.kind!r}")
        if self.anchor_radius_m <= 0.0 or self.sigma_m <= 0.0:
            raise ValueError("anchor_radius_m and sigma_m must be positive")


def _v3b(
    val: torch.Tensor | Sequence[float], b: int, dev: torch.device
) -> torch.Tensor:
    t = torch.as_tensor(val, device=dev, dtype=torch.float32)
    return (t.unsqueeze(0).expand(b, 3) if t.ndim == 1 else t).reshape(b, 3)


def score_candidates_3d(
    query_pts_w: torch.Tensor,
    query_valid: torch.Tensor,
    pred_disp_w: torch.Tensor,
    ee_pts_fut_w: torch.Tensor,
    goal: GoalConstraint,
    *,
    ee_pts_cur_w: torch.Tensor | None = None,
    table_z: float = 0.0,
    workspace_bounds: Sequence[tuple[float, float]] | None = None,
    w_goal: float = 1.0,
    w_app: float = 0.10,
    w_slip: float = 0.50,
    w_feas: float = 2.0,
    default_idx: int = 0,
    margin_delta: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Score ``C`` candidates via soft Gaussian patch weights (zero ``obj_id``)."""
    bsz, n_cand = pred_disp_w.shape[:2]
    dev, f32 = pred_disp_w.device, torch.float32
    qp, qv = query_pts_w.to(dev, f32), query_valid.to(dev, torch.bool)
    disp, ee_f = pred_disp_w.to(dev, f32), ee_pts_fut_w.to(dev, f32)
    anc, isig = _v3b(goal.anchor_world, bsz, dev), 1.0 / float(goal.sigma_m)

    d_a = (qp - anc[:, None]).norm(dim=-1)
    abv = qp[..., 2] > (float(table_z) + 0.008)
    ok_abv = (qv & (d_a <= 2.5 * goal.anchor_radius_m) & abv).sum(-1, keepdim=True) >= 4
    pm = qv & torch.where(ok_abv, abv, True)
    lw = torch.where(pm, -0.5 * (d_a / float(goal.anchor_radius_m)) ** 2, -1e9)
    wq = torch.softmax(lw, dim=-1) * pm.any(-1, keepdim=True).float()
    p0 = torch.einsum("bq,bqd->bd", wq, qp)
    dp = torch.einsum("bq,bcqhd->bchd", wq, disp)
    ph = p0[:, None, None] + dp
    ph_e, dp_e = ph[:, :, -1], dp[:, :, -1]

    if goal.kind in ("move_to_target", "hold_and_transport"):
        if goal.target_pos_world is None:
            raise ValueError(f"{goal.kind!r} requires target_pos_world")
        tgt = _v3b(goal.target_pos_world, bsz, dev)[:, None]
        e_goal = (ph_e - tgt).norm(dim=-1) * isig
    elif goal.kind == "pull_along_dir":
        if goal.target_dir_world is None:
            raise ValueError("'pull_along_dir' requires target_dir_world")
        u = F.normalize(_v3b(goal.target_dir_world, bsz, dev), dim=-1, eps=1e-8)[
            :, None
        ]
        prg = (dp_e * u).sum(-1)
        e_goal = (-prg + 0.25 * (dp_e - prg.unsqueeze(-1) * u).norm(dim=-1)) * isig
    else:
        if goal.target_pos_world is None:
            raise ValueError("'clear_corridor' requires target_pos_world")
        corr = _v3b(goal.target_pos_world, bsz, dev)[:, None]
        e_goal = (float(goal.clear_radius_m) - (ph_e - corr).norm(dim=-1)).clamp(
            min=0.0
        ) * isig

    e_app = (ee_f - anc[:, None, None, None]).norm(dim=-1).amin((-2, -1)) * isig
    if goal.maintain_contact:
        ec = ee_f.mean(-2)
        if ee_pts_cur_w is not None:
            r0 = (p0 - ee_pts_cur_w.to(dev, f32).mean(-2))[:, None, None]
        else:
            r0 = (p0[:, None] - ec[:, :, 0])[:, :, None]
        e_slip = ((ph - ec) - r0).norm(dim=-1).mean(-1) * isig
    else:
        e_slip = torch.zeros((bsz, n_cand), device=dev, dtype=f32)

    pen = ((float(table_z) - 0.002) - ee_f[..., 2]).clamp(min=0.0).amax((-2, -1))
    if workspace_bounds is not None:
        lo = torch.tensor([b[0] for b in workspace_bounds], device=dev, dtype=f32)
        hi = torch.tensor([b[1] for b in workspace_bounds], device=dev, dtype=f32)
        ws = (lo - ee_f).clamp(min=0.0) + (ee_f - hi).clamp(min=0.0)
        pen = pen + ws.amax((-3, -2, -1))
    e_feas = pen * isig

    e_tot = w_goal * e_goal + w_app * e_app + w_slip * e_slip + w_feas * e_feas
    bidx = e_tot.argmin(-1)
    margin = e_tot[:, default_idx] - e_tot.gather(1, bidx[:, None]).squeeze(1)
    abst = margin <= float(margin_delta)
    sidx = torch.where(abst, torch.full_like(bidx, int(default_idx)), bidx)
    return {
        "E_total": e_tot,
        "E_goal": e_goal,
        "E_app": e_app,
        "E_slip": e_slip,
        "E_feas": e_feas,
        "best_idx": bidx,
        "selected_idx": sidx,
        "margin": margin,
        "abstained": abst,
        "patch_weights": wq,
        "pred_patch_fut": ph,
    }
