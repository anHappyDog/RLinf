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

"""Anti-cheat Stage 1 V2 3D dynamics evaluation and audit metrics suite."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata

from .raw_schema import (
    ARTICULATED_SUBTYPES,
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    INTERACTION_ARTICULATED,
)

EVAL_SPLITS_V2: tuple[str, ...] = ("passive", "observational", "interventional")
SPLIT_TO_COND_MODE: dict[str, int] = {
    "passive": COND_PASSIVE,
    "observational": COND_OBSERVATIONAL,
    "interventional": COND_INTERVENTIONAL,
}
STRATA_V2: tuple[str, ...] = (
    "dynamic_mover",
    "contact_onset_mover",
    "dynamic_static",
    "static_env",
    "occluded",
)
LOCK_MODES: tuple[str, ...] = ("unlocked", "locked")
MOVER_THRESH_M: float = 0.005
PRE_CONTACT_AUROC_BOUNDS: tuple[float, float] = (0.45, 0.55)
POST_EXCITATION_AUROC_MIN: float = 0.80


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute exact tie-aware AUROC via Mann-Whitney U mid-ranks (constant -> 0.50)."""
    yt = np.asarray(y_true, dtype=bool).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos, n_neg = int(yt.sum()), int((~yt).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(ys, method="average")
    u_stat = float(ranks[yt].sum()) - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / float(n_pos * n_neg))


def paired_cluster_bootstrap_ci(
    values: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    *,
    denom_values: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    """Paired episode/pair cluster-bootstrap mean (or ratio) with 95% percentile CI."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_clusters": 0}
    cids = (
        np.arange(v.size)
        if cluster_ids is None
        else np.asarray(cluster_ids).reshape(-1)
    )
    _, inv = np.unique(cids, return_inverse=True)
    n_c = int(inv.max()) + 1
    c_num = np.bincount(inv, weights=v, minlength=n_c)
    if denom_values is not None:
        d = np.asarray(denom_values, dtype=np.float64).reshape(-1)
        c_den = np.bincount(inv, weights=d, minlength=n_c)
        pt_est = float(c_num.sum() / max(float(c_den.sum()), 1e-8))
    else:
        c_den = np.bincount(inv, minlength=n_c).astype(np.float64)
        pt_est = float(c_num.sum() / max(float(c_den.sum()), 1.0))

    if n_c <= 1 or n_bootstrap <= 0:
        return {
            "mean": pt_est,
            "ci95_low": pt_est,
            "ci95_high": pt_est,
            "n_clusters": n_c,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_bootstrap, n_c))
    b_est = c_num[idx].sum(axis=1) / np.maximum(c_den[idx].sum(axis=1), 1e-8)
    lo, hi = np.quantile(b_est, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return {
        "mean": pt_est,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_clusters": n_c,
    }


def kabsch_se3(
    src: torch.Tensor, dst: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Kabsch rigid alignment ``dst ~ src @ R^T + t`` in FP32."""
    sc = src.mean(dim=0, keepdim=True)
    dc = dst.mean(dim=0, keepdim=True)
    h_mat = (src - sc).transpose(0, 1) @ (dst - dc)
    u, _, vh = torch.linalg.svd(h_mat)
    rot = vh.transpose(0, 1) @ u.transpose(0, 1)
    if torch.linalg.det(rot) < 0.0:
        vh = vh.clone()
        vh[-1] = -vh[-1]
        rot = vh.transpose(0, 1) @ u.transpose(0, 1)
    return rot, dc.squeeze(0) - rot @ sc.squeeze(0)


def _energy_score_maps_mm(
    samples_m: torch.Tensor, target_m: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-element Energy Score (mm) and conditional spread (mm) maps ``[B, ...]``."""
    m_cnt = samples_m.shape[1]
    s_mm, t_mm = samples_m.float() * 1000.0, target_m.float() * 1000.0
    term1 = (s_mm - t_mm[:, None]).norm(dim=-1).mean(dim=1)
    if m_cnt > 1:
        diff_xx = (s_mm[:, :, None] - s_mm[:, None, :]).norm(dim=-1)
        pair_mean = diff_xx.sum(dim=(1, 2)) / float(m_cnt * (m_cnt - 1))
        term2 = 0.5 * pair_mean
        spread = s_mm.std(dim=1, unbiased=False).norm(dim=-1)
    else:
        term2 = torch.zeros_like(term1)
        spread = torch.zeros_like(term1)
    return term1 - term2, spread


def compute_energy_score_mm(
    samples_m: torch.Tensor, target_m: torch.Tensor, mask: torch.Tensor
) -> tuple[float, float]:
    """Compute marginal per-point Energy Score (mm) and conditional spread (mm)."""
    mb = mask.to(dtype=torch.bool)
    if not mb.any():
        return 0.0, 0.0
    es_map, spread_map = _energy_score_maps_mm(samples_m, target_m)
    return float(es_map[mb].mean().item()), float(spread_map[mb].mean().item())


def compute_scene_energy_score_mm(
    samples_m: torch.Tensor, target_m: torch.Tensor, mask: torch.Tensor
) -> tuple[float | None, float]:
    """Compute strictly proper joint scene-level Energy Score (RMS-mm) over ``[Q, H, 3]``.

    Returns ``(weighted_mean_mm, valid_point_weight)`` across windows with ``mask.any()``.
    Unlike marginal per-point ES, joint RMS norms evaluate full spatial coherence across
    all masked query-horizon points simultaneously.
    """
    m_cnt = samples_m.shape[1]
    s_mm, t_mm = samples_m.float() * 1000.0, target_m.float() * 1000.0  # [B,K,Q,H,3]
    mb = mask.to(dtype=torch.bool)  # [B,Q,H]
    mf = mb.float()
    w_b = mf.sum(dim=(1, 2))  # [B]
    valid_b = w_b > 0.0
    if not valid_b.any():
        return None, 0.0
    denom = w_b.clamp_min(1.0)
    mb_k = mb[:, None]
    diff_xy = torch.where(mb_k[..., None], s_mm - t_mm[:, None], 0.0)
    sq_xy = diff_xy.pow(2).sum(dim=-1).sum(dim=(2, 3))
    term1 = torch.sqrt((sq_xy / denom[:, None]).clamp_min(1e-12)).mean(dim=1)  # [B]
    if m_cnt > 1:
        diff_xx = torch.where(
            mb[:, None, None, ..., None], s_mm[:, :, None] - s_mm[:, None, :], 0.0
        )
        sq_xx = diff_xx.pow(2).sum(dim=-1).sum(dim=(3, 4))
        d_xx = torch.sqrt((sq_xx / denom[:, None, None]).clamp_min(1e-12))
        eye = torch.eye(m_cnt, device=samples_m.device, dtype=torch.bool)[None]
        d_xx = torch.where(eye, 0.0, d_xx)
        term2 = 0.5 * d_xx.sum(dim=(1, 2)) / float(m_cnt * (m_cnt - 1))
    else:
        term2 = torch.zeros_like(term1)
    es_b = term1 - term2
    w_sel = w_b[valid_b]
    tot_w = float(w_sel.sum().item())
    return float(((es_b[valid_b] * w_sel).sum() / w_sel.sum()).item()), tot_w


def compute_min_ade_k_mm(
    samples_m: torch.Tensor,
    target_m: torch.Tensor,
    mask: torch.Tensor,
    ks: tuple[int, ...] = (5, 8),
) -> dict[str, float | None]:
    """Compute joint scene-level ``minADE_K`` (mm) across ``K`` stochastic rollouts."""
    k_avail = samples_m.shape[1]
    err_mm = (samples_m.float() - target_m.float()[:, None]).norm(
        dim=-1
    ) * 1000.0  # [B,K,Q,H]
    mb = mask.to(dtype=torch.bool)  # [B,Q,H]
    w_b = mb.float().sum(dim=(1, 2))  # [B]
    valid_b = w_b > 0.0
    out: dict[str, float | None] = {}
    if not valid_b.any():
        for k in ks:
            out[f"minade_{k}_mm"] = None
        out["minade_all_mm"] = None
        return out
    err_masked = torch.where(mb[:, None], err_mm, 0.0)
    ade_bk = err_masked.sum(dim=(2, 3)) / w_b[:, None].clamp_min(1.0)
    w_sel = w_b[valid_b]
    for k in ks:
        if k_avail >= k:
            out[f"minade_{k}_mm"] = float(
                (
                    (ade_bk[valid_b, :k].min(dim=1).values * w_sel).sum() / w_sel.sum()
                ).item()
            )
        else:
            out[f"minade_{k}_mm"] = None
    out["minade_all_mm"] = float(
        ((ade_bk[valid_b].min(dim=1).values * w_sel).sum() / w_sel.sum()).item()
    )
    return out


def compute_baselines_v2(
    batch: dict[str, Any], q_pos: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Compute ``B0 (Copy-Last)``, ``B1 (Const-Vel)``, ``B_rigid (SE(3))``, and ``B_agent``."""
    bsz, nq, _ = q_pos.shape
    hor = int(batch["query_pts_future"].shape[2])
    dev = q_pos.device
    qp = q_pos.float()
    b0 = torch.zeros((bsz, nq, hor, 3), device=dev, dtype=torch.float32)

    has_prev = "query_prev_delta" in batch and "query_prev_valid" in batch
    if has_prev:
        prev_v = batch["query_prev_valid"].to(device=dev, dtype=torch.bool)
        prev_d = torch.where(
            prev_v[..., None],
            batch["query_prev_delta"].to(device=dev, dtype=torch.float32),
            0.0,
        )
        steps = torch.arange(1, hor + 1, device=dev, dtype=torch.float32).view(
            1, 1, hor, 1
        )
        b1 = prev_d[:, :, None, :] * steps
    else:
        prev_v = torch.zeros((bsz, nq), device=dev, dtype=torch.bool)
        prev_d = torch.zeros_like(qp)
        b1 = b0.clone()

    # B_rigid: per-link SE(3) historical extrapolation from (t-1 -> t) recursively over h=1..H.
    b_rigid = b0.clone()
    link_ids = batch.get(
        "query_link_id",
        batch.get("query_obj_id", torch.zeros((bsz, nq), device=dev, dtype=torch.long)),
    ).to(device=dev, dtype=torch.long)
    if has_prev:
        for b in range(bsz):
            for lid in torch.unique(link_ids[b][link_ids[b] > 0]).tolist():
                sel = link_ids[b] == lid
                fit = sel & prev_v[b]
                n_fit = int(fit.sum().item())
                if n_fit == 0:
                    continue
                if n_fit >= 3:
                    rot_s, t_s = kabsch_se3(qp[b, fit] - prev_d[b, fit], qp[b, fit])
                else:
                    rot_s = torch.eye(3, device=dev, dtype=torch.float32)
                    t_s = prev_d[b, fit].mean(dim=0)
                cur = qp[b, sel]
                for h in range(hor):
                    cur = cur @ rot_s.transpose(0, 1) + t_s
                    b_rigid[b, sel, h] = cur - qp[b, sel]

    # B_agent: mode-respecting SE(3) agent-conditioned rigid heuristic (zero in PASSIVE).
    b_agent = b0.clone()
    if "ee_pts_obs" in batch:
        ee_obs = batch["ee_pts_obs"].to(device=dev, dtype=torch.float32)
        n_ee = ee_obs.shape[1]
        ee_val_raw = batch.get("ee_valid_obs")
        if ee_val_raw is None:
            ee_val = torch.ones((bsz, n_ee), device=dev, dtype=torch.bool)
        else:
            ee_val = ee_val_raw.to(device=dev, dtype=torch.bool)
            if ee_val.ndim == 1:
                ee_val = ee_val.unsqueeze(-1).expand(bsz, n_ee)
        ee_val = ee_val & torch.isfinite(ee_obs).all(dim=-1)

        mode = batch["cond_mode"].to(device=dev, dtype=torch.long).view(bsz)
        noop_e = ee_obs[:, None, :, :].expand(bsz, hor, -1, -1)
        cmd_e = (
            batch["ee_pts_cmd_future"].to(device=dev, dtype=torch.float32)
            if batch.get("ee_pts_cmd_future") is not None
            else noop_e
        )
        obs_e = (
            batch["ee_pts_obs_future"].to(device=dev, dtype=torch.float32)
            if batch.get("ee_pts_obs_future") is not None
            else noop_e
        )
        ee_fut = torch.where(
            (mode == COND_INTERVENTIONAL)[:, None, None, None],
            cmd_e,
            torch.where(
                (mode == COND_OBSERVATIONAL)[:, None, None, None], obs_e, noop_e
            ),
        )

        ones_fv = torch.ones((bsz, hor, n_ee), device=dev, dtype=torch.bool)

        def _norm_fut_valid(key: str) -> torch.Tensor:
            v_raw = batch.get(key)
            if v_raw is None:
                return ones_fv
            v = v_raw.to(device=dev, dtype=torch.bool)
            if v.ndim == 2:
                return v.unsqueeze(-1).expand(bsz, hor, n_ee)
            return v.expand(bsz, hor, n_ee)

        ee_val_fut = torch.where(
            (mode == COND_INTERVENTIONAL)[:, None, None],
            _norm_fut_valid("ee_valid_cmd_future"),
            torch.where(
                (mode == COND_OBSERVATIONAL)[:, None, None],
                _norm_fut_valid("ee_valid_obs_future"),
                torch.zeros((bsz, hor, n_ee), device=dev, dtype=torch.bool),
            ),
        )
        ee_val_fut = ee_val_fut & torch.isfinite(ee_fut).all(dim=-1)

        obj_id = batch.get("query_obj_id", link_ids).to(device=dev, dtype=torch.long)
        for b in range(bsz):
            if int(mode[b].item()) == COND_PASSIVE or not ee_val[b].any():
                continue
            src_ee = ee_obs[b, ee_val[b]]
            d_ee = torch.cdist(qp[b], src_ee).min(dim=1).values
            near = (obj_id[b] > 0) & (d_ee <= 0.08)
            # Propagate contact flag across the contacted rigid link if link_id > 0.
            active = near.clone()
            for lid in torch.unique(link_ids[b][near & (link_ids[b] > 0)]).tolist():
                active |= link_ids[b] == lid
            if not active.any():
                continue
            for h in range(hor):
                pair_val = ee_val[b] & ee_val_fut[b, h]
                if not pair_val.any():
                    continue
                src_h = ee_obs[b, pair_val]
                dst_h = ee_fut[b, h, pair_val]
                if src_h.shape[0] >= 3:
                    rot_e, t_e = kabsch_se3(src_h, dst_h)
                else:
                    rot_e = torch.eye(3, device=dev, dtype=torch.float32)
                    t_e = (dst_h - src_h).mean(dim=0)
                b_agent[b, active, h] = (
                    qp[b, active] @ rot_e.transpose(0, 1) + t_e
                ) - qp[b, active]

    return {
        "b0_copy_last": b0,
        "b1_const_vel": b1,
        "b_rigid": b_rigid,
        "b_agent": b_agent,
    }


def _intralink_strain_and_pose_stats(
    q_pos: torch.Tensor,
    pred_disp: torch.Tensor,
    gt_disp: torch.Tensor,
    link_id: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_edge_m: float = 1e-3,
) -> dict[str, float | int]:
    """Return additive sufficient statistics for intra-link rigid strain and Kabsch 6-DoF."""
    p0 = q_pos.float()
    p_pr = p0[:, :, None, :] + pred_disp.float()
    p_gt = p0[:, :, None, :] + gt_disp.float()
    strain_sum, strain_cnt = 0.0, 0
    trans_sum, rot_sum, pose_cnt = 0.0, 0.0, 0
    bsz, _, hor, _ = p_pr.shape
    for b in range(bsz):
        lids = torch.unique(link_id[b][link_id[b] >= 1]).tolist()
        for lid in lids:
            sel = link_id[b] == lid
            for h in range(hor):
                v = sel & mask[b, :, h]
                cnt = int(v.sum().item())
                if cnt < 2:
                    continue
                src, pp, pg = p0[b, v], p_pr[b, v, h], p_gt[b, v, h]
                d0 = torch.cdist(src, src, compute_mode="donot_use_mm_for_euclid_dist")
                dp = torch.cdist(pp, pp, compute_mode="donot_use_mm_for_euclid_dist")
                triu = torch.triu(d0 > min_edge_m, diagonal=1)
                if triu.any():
                    s_edges = ((dp[triu] - d0[triu]).abs() / d0[triu]) * 100.0
                    strain_sum += float(s_edges.sum().item())
                    strain_cnt += int(s_edges.numel())
                if cnt >= 3:
                    r_p, _ = kabsch_se3(src, pp)
                    r_g, _ = kabsch_se3(src, pg)
                    # Centroid translation error is strictly coordinate-origin invariant.
                    trans_sum += float(
                        (pp.mean(dim=0) - pg.mean(dim=0)).norm().item() * 1000.0
                    )
                    r_rel = r_p.transpose(0, 1) @ r_g
                    skew = torch.stack(
                        [
                            r_rel[2, 1] - r_rel[1, 2],
                            r_rel[0, 2] - r_rel[2, 0],
                            r_rel[1, 0] - r_rel[0, 1],
                        ]
                    )
                    sin_t = float(0.5 * skew.norm().item())
                    cos_t = float(0.5 * (r_rel.trace().item() - 1.0))
                    rot_sum += float(math.degrees(math.atan2(sin_t, cos_t)))
                    pose_cnt += 1
    return {
        "strain_sum": strain_sum,
        "strain_cnt": strain_cnt,
        "trans_sum": trans_sum,
        "rot_sum": rot_sum,
        "pose_cnt": pose_cnt,
    }


def compute_intralink_strain_and_pose(
    q_pos: torch.Tensor,
    pred_disp: torch.Tensor,
    gt_disp: torch.Tensor,
    link_id: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_edge_m: float = 1e-3,
) -> dict[str, float | None]:
    """Intra-link relative rigid strain (% of original edge, strictly ``link_id >= 1``) + Kabsch 6-DoF."""
    st = _intralink_strain_and_pose_stats(
        q_pos, pred_disp, gt_disp, link_id, mask, min_edge_m=min_edge_m
    )
    sc, pc = int(st["strain_cnt"]), int(st["pose_cnt"])
    return {
        "intralink_strain_pct": float(st["strain_sum"]) / sc if sc > 0 else None,
        "kabsch_trans_mm": float(st["trans_sum"]) / pc if pc > 0 else None,
        "kabsch_rot_deg": float(st["rot_sum"]) / pc if pc > 0 else None,
    }


def apply_matched_rigid_ee_perturbation(
    ee_a: torch.Tensor,
    ee_b: torch.Tensor,
    *,
    ee_valid: torch.Tensor | None = None,
    seed: int = 0,
    rot_frac: float = 0.35,
) -> torch.Tensor:
    """Create a rigid SE(3) perturbation of ``ee_a`` with exact Frobenius norm ``||ee_b - ee_a||_F``."""
    a, b = ee_a.float(), ee_b.float()  # [B, H, P, 3]
    bsz, hor, n_p, _ = a.shape
    dev = a.device
    if ee_valid is None:
        vm = torch.ones((bsz, hor, n_p), device=dev, dtype=torch.bool)
    else:
        vm_in = ee_valid.to(device=dev, dtype=torch.bool)
        if vm_in.ndim == 2:
            vm = (
                vm_in.unsqueeze(1).expand(bsz, hor, n_p)
                if vm_in.shape[1] == n_p
                else vm_in.unsqueeze(2).expand(bsz, hor, n_p)
            )
        else:
            vm = vm_in.expand(bsz, hor, n_p)
    vm3 = vm.unsqueeze(-1)
    target = torch.where(vm3, b - a, 0.0).reshape(bsz, -1).norm(dim=-1)  # [B]
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # 1) Horizon-ramped pure rigid rotation around valid centroid: theta_h = theta * (w_h / hor).
    w_h = torch.arange(1, hor + 1, device=dev, dtype=torch.float32).view(1, hor, 1, 1)
    frac_h = w_h / float(hor)
    ctr = torch.where(vm3, a, 0.0).sum(dim=2, keepdim=True) / vm.float().sum(
        dim=2, keepdim=True
    ).clamp_min(1.0).unsqueeze(-1)
    rel = torch.where(vm3, a - ctr, 0.0)
    u_rot = torch.randn((bsz, 3), device=dev, generator=gen)
    u_rot = u_rot / u_rot.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    uxr = torch.linalg.cross(u_rot[:, None, None, :].expand_as(rel), rel, dim=-1)
    # 2 * sin(theta_h / 2) <= theta * frac_h guarantees ||d_rot||_F <= rot_frac * target.
    r_perp_h = torch.where(vm3, uxr * frac_h, 0.0).reshape(bsz, -1).norm(dim=-1)
    theta = torch.minimum(
        torch.full_like(target, 0.5),
        (rot_frac * target) / r_perp_h.clamp_min(1e-8),
    ).clamp(0.0, 0.5)
    theta_h = theta[:, None, None, None] * frac_h
    ct, st = torch.cos(theta_h), torch.sin(theta_h)
    u_dot = (rel * u_rot[:, None, None, :]).sum(dim=-1, keepdim=True)
    p_rot = ctr + rel * ct + uxr * st + u_rot[:, None, None, :] * u_dot * (1.0 - ct)
    d_rot = torch.where(vm3, p_rot - a, 0.0)

    # 2) Rigid per-horizon translation solving ||d_rot + alpha * v||_F^2 = target^2 exactly.
    u_tr = torch.randn((bsz, 3), device=dev, generator=gen)
    u_tr = u_tr / u_tr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v_raw = torch.where(vm3, (w_h * u_tr[:, None, None, :]).expand_as(a), 0.0)
    v_norm = v_raw.reshape(bsz, -1).norm(dim=-1).clamp_min(1e-8)
    v_unit = v_raw / v_norm[:, None, None, None]
    dot_rv = (d_rot * v_unit).reshape(bsz, -1).sum(dim=-1)
    rem = (target * target - d_rot.reshape(bsz, -1).pow(2).sum(dim=-1)).clamp_min(0.0)
    alpha = -dot_rv + torch.sqrt((dot_rv * dot_rv + rem).clamp_min(0.0))
    pert = p_rot + (alpha / v_norm)[:, None, None, None] * (
        w_h * u_tr[:, None, None, :]
    )
    pert = torch.where(vm3, pert, a)
    return torch.where((target > 1e-8)[:, None, None, None], pert, a)


def compute_counterfactual_metrics_v2(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    gt_a: torch.Tensor,
    gt_b: torch.Tensor,
    mask: torch.Tensor,
    *,
    pred_swap: torch.Tensor | None = None,
    pred_noise: torch.Tensor | None = None,
    pred_noise_b: torch.Tensor | None = None,
    noise_is_rigid_proxy: bool = False,
    pair_ids: np.ndarray | torch.Tensor | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute symmetric ``E_cf``, ``R_cf_swap``, ``R_cf_noise``, and ranking CIs."""
    mb = mask.to(dtype=torch.bool)
    mf = mb.float()
    w = mf.sum(dim=(1, 2)).clamp_min(1.0)  # [B]

    def _per_item_mm(diff: torch.Tensor) -> np.ndarray:
        safe = torch.where(mb[..., None], diff.float(), 0.0)
        return ((safe.norm(dim=-1) * 1000.0).sum(dim=(1, 2)) / w).detach().cpu().numpy()

    valid_b = (mf.sum(dim=(1, 2)) > 0.0).detach().cpu().numpy()
    pids = (
        None
        if pair_ids is None
        else np.asarray(
            pair_ids.detach().cpu().numpy()
            if isinstance(pair_ids, torch.Tensor)
            else pair_ids
        ).reshape(-1)[valid_b]
    )

    e_cf = _per_item_mm((pred_a - pred_b) - (gt_a - gt_b))[valid_b]
    pred_cf = _per_item_mm(pred_a - pred_b)[valid_b]
    gt_eff = _per_item_mm(gt_a - gt_b)[valid_b]
    epe_a_true = _per_item_mm(pred_a - gt_a)[valid_b]
    p_sw = pred_b if pred_swap is None else pred_swap
    epe_a_swap = _per_item_mm(p_sw - gt_a)[valid_b]
    epe_b_true = _per_item_mm(pred_b - gt_b)[valid_b]
    epe_b_swap = _per_item_mm(pred_a - gt_b)[valid_b]

    # Bidirectional symmetric errors so Arm-B-only collapse (e.g. grasp release) cannot hide.
    epe_true = 0.5 * (epe_a_true + epe_b_true)
    epe_swap = 0.5 * (epe_a_swap + epe_b_swap)
    rank_ok = 0.5 * (
        (epe_a_true < epe_a_swap).astype(np.float64)
        + (epe_b_true < epe_b_swap).astype(np.float64)
    )

    ci_ecf = paired_cluster_bootstrap_ci(e_cf, pids, n_bootstrap=n_bootstrap, seed=seed)
    ci_true = paired_cluster_bootstrap_ci(
        epe_true, pids, n_bootstrap=n_bootstrap, seed=seed + 1
    )
    ci_swap = paired_cluster_bootstrap_ci(
        epe_swap, pids, n_bootstrap=n_bootstrap, seed=seed + 2
    )
    ci_r_swap = paired_cluster_bootstrap_ci(
        epe_swap, pids, denom_values=epe_true, n_bootstrap=n_bootstrap, seed=seed + 3
    )
    ci_rank = paired_cluster_bootstrap_ci(
        rank_ok, pids, n_bootstrap=n_bootstrap, seed=seed + 6
    )
    gt_eff_mean = float(gt_eff.mean()) if gt_eff.size else 0.0
    out: dict[str, Any] = {
        "e_cf_mm": ci_ecf["mean"],
        "e_cf_ci95": [ci_ecf["ci95_low"], ci_ecf["ci95_high"]],
        "pred_cf_norm_mm": float(pred_cf.mean()) if pred_cf.size else 0.0,
        "gt_cf_effect_mm": gt_eff_mean,
        "e_cf_ratio": float(ci_ecf["mean"]) / max(gt_eff_mean, 1e-6),
        "epe_true_mm": ci_true["mean"],
        "epe_a_true_mm": float(epe_a_true.mean()) if epe_a_true.size else 0.0,
        "epe_b_true_mm": float(epe_b_true.mean()) if epe_b_true.size else 0.0,
        "epe_swap_mm": ci_swap["mean"],
        "r_cf_swap": ci_r_swap["mean"],
        "r_cf_swap_ci95": [ci_r_swap["ci95_low"], ci_r_swap["ci95_high"]],
        "cf_action_rank_acc": ci_rank["mean"],
        "cf_action_rank_acc_ci95": [ci_rank["ci95_low"], ci_rank["ci95_high"]],
        "noise_is_rigid_proxy": bool(noise_is_rigid_proxy),
        "n_clusters": ci_ecf["n_clusters"],
    }
    if pred_noise is not None:
        epe_n_a = _per_item_mm(pred_noise - gt_a)[valid_b]
        if pred_noise_b is not None:
            epe_n_b = _per_item_mm(pred_noise_b - gt_b)[valid_b]
            epe_noise = 0.5 * (epe_n_a + epe_n_b)
            denom_noise = epe_true
        else:
            epe_noise = epe_n_a
            denom_noise = epe_a_true
        ci_noise = paired_cluster_bootstrap_ci(
            epe_noise, pids, n_bootstrap=n_bootstrap, seed=seed + 4
        )
        ci_r_noise = paired_cluster_bootstrap_ci(
            epe_noise,
            pids,
            denom_values=denom_noise,
            n_bootstrap=n_bootstrap,
            seed=seed + 5,
        )
        out["epe_noise_mm"] = ci_noise["mean"]
        out["r_cf_noise"] = ci_r_noise["mean"]
        out["r_cf_noise_ci95"] = [ci_r_noise["ci95_low"], ci_r_noise["ci95_high"]]
        out["r_cf_net_ratio"] = float(ci_r_swap["mean"]) / max(
            float(ci_r_noise["mean"]), 1e-6
        )
    return out


def audit_hidden_locked_v2(
    hidden_locked: np.ndarray,
    pred_motion_score: np.ndarray,
    timestep: np.ndarray,
    *,
    contact_flag: np.ndarray | None = None,
    episode_id: np.ndarray | None = None,
    t_contact: np.ndarray | None = None,
    interaction_type: np.ndarray | None = None,
    submode: np.ndarray | None = None,
    allowed_submodes: tuple[str, ...] = ARTICULATED_SUBTYPES,
    pre_contact_margin: int | np.ndarray = 0,
    min_episodes_per_class: int = 0,
    n_bootstrap: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Fixed hidden-locked audit on articulated drawer families (pre-contact vs post-excitation)."""
    locked = np.asarray(hidden_locked, dtype=bool).reshape(-1)
    scores = np.asarray(pred_motion_score, dtype=np.float64).reshape(-1)
    ts = np.asarray(timestep, dtype=np.int64).reshape(-1)
    n = locked.size

    art_mask = np.ones(n, dtype=bool)
    if interaction_type is not None:
        art_mask &= (
            np.asarray(interaction_type, dtype=np.int64).reshape(-1)
            == INTERACTION_ARTICULATED
        )
    if submode is not None:
        sub_arr = np.asarray(submode).reshape(-1)
        art_mask &= np.isin(sub_arr, list(allowed_submodes))

    ep = None if episode_id is None else np.asarray(episode_id).reshape(-1)
    if t_contact is not None:
        tc = np.asarray(t_contact, dtype=np.float64).reshape(-1)
        tc = np.where((tc < 0.0) | np.isnan(tc), np.inf, tc)
    else:
        cf = (
            np.zeros(n, dtype=bool)
            if contact_flag is None
            else np.asarray(contact_flag, dtype=bool).reshape(-1)
        )
        ep_tc = np.zeros(n, dtype=np.int64) if ep is None else ep
        tc = np.full(n, np.inf, dtype=np.float64)
        for eid in np.unique(ep_tc):
            m_ep = ep_tc == eid
            hit = m_ep & cf
            if np.any(hit):
                tc[m_ep] = float(ts[hit].min())

    margin = np.asarray(pre_contact_margin, dtype=np.float64)
    pre_m = art_mask & ((ts + margin) < tc)
    post_m = art_mask & (ts >= (tc + 2.0))
    pre_auc = compute_auroc(~locked[pre_m], scores[pre_m])
    post_auc = compute_auroc(~locked[post_m], scores[post_m])
    lo, hi = PRE_CONTACT_AUROC_BOUNDS

    pre_locked_eps: int | None = None
    pre_unlocked_eps: int | None = None
    pre_ci95: list[float] | None = None
    if ep is not None and np.any(pre_m):
        ep_pre = ep[pre_m]
        lk_pre = locked[pre_m]
        sc_pre = scores[pre_m]
        lk_u = np.unique(ep_pre[lk_pre])
        ul_u = np.unique(ep_pre[~lk_pre])
        pre_locked_eps = int(lk_u.size)
        pre_unlocked_eps = int(ul_u.size)
        if pre_locked_eps >= 2 and pre_unlocked_eps >= 2 and n_bootstrap > 0:
            rng = np.random.default_rng(seed)
            lk_frames = [sc_pre[ep_pre == e] for e in lk_u]
            ul_frames = [sc_pre[ep_pre == e] for e in ul_u]
            boot_aucs: list[float] = []
            for _ in range(n_bootstrap):
                il = rng.integers(0, pre_locked_eps, size=pre_locked_eps)
                iu = rng.integers(0, pre_unlocked_eps, size=pre_unlocked_eps)
                s_l = np.concatenate([lk_frames[int(i)] for i in il])
                s_u = np.concatenate([ul_frames[int(i)] for i in iu])
                y_b = np.concatenate(
                    [np.zeros(s_l.size, dtype=bool), np.ones(s_u.size, dtype=bool)]
                )
                s_b = np.concatenate([s_l, s_u])
                a = compute_auroc(y_b, s_b)
                if a is not None:
                    boot_aucs.append(a)
            if boot_aucs:
                q_lo, q_hi = np.quantile(boot_aucs, [0.025, 0.975])
                pre_ci95 = [float(q_lo), float(q_hi)]

    if pre_auc is None:
        pre_ok: bool | None = None
    elif (
        min_episodes_per_class > 0
        and pre_locked_eps is not None
        and pre_unlocked_eps is not None
        and min(pre_locked_eps, pre_unlocked_eps) < min_episodes_per_class
    ):
        pre_ok = None
    elif min_episodes_per_class > 0 and pre_ci95 is not None:
        pre_ok = bool((pre_ci95[0] <= 0.50 <= pre_ci95[1]) or (lo <= pre_auc <= hi))
    else:
        pre_ok = bool(lo <= pre_auc <= hi)
    post_ok = None if post_auc is None else bool(post_auc >= POST_EXCITATION_AUROC_MIN)

    if pre_ok is False:
        status = "LEAKAGE_WARNING"
    elif post_ok is False:
        status = "UNDER_IDENTIFIED"
    elif pre_ok is None or post_ok is None:
        status = "INSUFFICIENT_DATA"
    else:
        status = "OK"
    return {
        "n_articulated_frames": int(art_mask.sum()),
        "pre_contact_auroc": pre_auc,
        "pre_contact_auroc_ci95": pre_ci95,
        "pre_contact_count": int(pre_m.sum()),
        "pre_locked_episodes": pre_locked_eps,
        "pre_unlocked_episodes": pre_unlocked_eps,
        "pre_contact_ok": pre_ok,
        "post_excitation_auroc": post_auc,
        "post_excitation_count": int(post_m.sum()),
        "post_excitation_ok": post_ok,
        "status": status,
    }


def _to_obs3(
    obj: torch.Tensor | dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    allow_logits: bool,
    name: str,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if isinstance(obj, dict):
        t = torch.stack(
            [obj["free"].float(), obj["surface"].float(), obj["unknown"].float()],
            dim=-1,
        )
    elif isinstance(obj, (tuple, list)):
        t = torch.stack([x.float() for x in obj], dim=-1)
    else:
        t = obj.float()
    if t.shape[-1] != 3:
        raise ValueError(f"{name} must have last dim 3, got shape {tuple(t.shape)}")
    if t.numel() == 0 or not valid_mask.any():
        return t
    t_chk = t[valid_mask]
    if not bool(torch.isfinite(t_chk).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    not_simplex = (
        bool((t_chk < -1e-4).any().item())
        or bool((t_chk > 1.0001).any().item())
        or bool(((t_chk.sum(dim=-1) - 1.0).abs() > 1e-3).any().item())
    )
    if not_simplex:
        if allow_logits and not isinstance(obj, (dict, tuple, list)):
            return torch.softmax(t, dim=-1)
        raise ValueError(
            f"{name} must contain valid simplex probabilities in [0, 1] summing to 1"
        )
    return t


def _physical_vs_observability_stats(
    pred_phys: dict[str, torch.Tensor],
    gt_phys: dict[str, torch.Tensor],
    pred_obs: torch.Tensor | dict[str, torch.Tensor],
    gt_obs: torch.Tensor | dict[str, torch.Tensor],
    *,
    valid_mask: torch.Tensor | None = None,
    sdf_trunc_m: float = 0.03,
) -> dict[str, Any]:
    """Compute additive sufficient statistics for physical vs observability metrics."""
    p_sdf = pred_phys["sdf"].float().squeeze(-1)
    g_sdf = gt_phys["sdf"].float().squeeze(-1).clamp(-sdf_trunc_m, sdf_trunc_m)
    vm = (
        torch.ones_like(g_sdf, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=g_sdf.device, dtype=torch.bool)
    )
    po = _to_obs3(pred_obs, allow_logits=True, name="pred_obs", valid_mask=vm)
    go = _to_obs3(gt_obs, allow_logits=False, name="gt_obs", valid_mask=vm)

    # Physical metrics never mask out unobserved points or conflate SOLID with UNKNOWN.
    abs_err_mm = (p_sdf - g_sdf).abs() * 1000.0
    unobs_m = vm & (go[..., 2] >= 0.99)
    obs_m = vm & (go[..., 2] < 0.99)
    p_solid = (
        (pred_phys["solid_prob"].float().squeeze(-1) >= 0.5)
        if "solid_prob" in pred_phys
        else (p_sdf <= 0.0)
    )
    g_solid = (
        gt_phys["solid"].bool().squeeze(-1) if "solid" in gt_phys else (g_sdf <= 0.0)
    )
    deep_solid = vm & (g_sdf < -0.005)

    nrm_deg_sum, nrm_cnt = 0.0, 0
    if "normals" in pred_phys and "normals" in gt_phys:
        gn = gt_phys["normals"].float()
        near = vm & (g_sdf.abs() < 0.015) & (gn.norm(dim=-1) > 0.5)
        if near.any():
            pn = pred_phys["normals"].float()[near]
            pn = pn / pn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            gu = gn[near] / gn[near].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            angles = torch.rad2deg(torch.acos((pn * gu).sum(dim=-1).clamp(-1.0, 1.0)))
            nrm_deg_sum = float(angles.sum().item())
            nrm_cnt = int(angles.numel())

    # Observability metrics use consistent majority-unknown (>= 0.5) thresholds across V views.
    obs_diff = (po - go).abs()
    pred_unk = po[..., 2] >= 0.5
    gt_unk = go[..., 2] >= 0.5
    vm_cnt = int(vm.sum().item())
    return {
        "sdf_err_sum": float(abs_err_mm[vm].sum().item()) if vm_cnt > 0 else 0.0,
        "sdf_cnt": vm_cnt,
        "sdf_obs_err_sum": float(abs_err_mm[obs_m].sum().item())
        if obs_m.any()
        else 0.0,
        "sdf_obs_cnt": int(obs_m.sum().item()),
        "sdf_unobs_err_sum": float(abs_err_mm[unobs_m].sum().item())
        if unobs_m.any()
        else 0.0,
        "sdf_unobs_cnt": int(unobs_m.sum().item()),
        "nrm_deg_sum": nrm_deg_sum,
        "nrm_cnt": nrm_cnt,
        "solid_tp": int((p_solid & g_solid & vm).sum().item()),
        "solid_fp": int((p_solid & (~g_solid) & vm).sum().item()),
        "solid_fn": int(((~p_solid) & g_solid & vm).sum().item()),
        "pr_gt5mm_sum": float((p_sdf[deep_solid] > 0.0).float().sum().item())
        if deep_solid.any()
        else 0.0,
        "pr_gt5mm_cnt": int(deep_solid.sum().item()),
        "obs_l1_sum": float(obs_diff[vm].sum().item()) if vm_cnt > 0 else 0.0,
        "obs_free_sum": float(obs_diff[..., 0][vm].sum().item()) if vm_cnt > 0 else 0.0,
        "obs_surf_sum": float(obs_diff[..., 1][vm].sum().item()) if vm_cnt > 0 else 0.0,
        "obs_unk_sum": float(obs_diff[..., 2][vm].sum().item()) if vm_cnt > 0 else 0.0,
        "obs_cnt": vm_cnt,
        "unk_tp": int((pred_unk & gt_unk & vm).sum().item()),
        "unk_fp": int((pred_unk & (~gt_unk) & vm).sum().item()),
        "unk_fn": int(((~pred_unk) & gt_unk & vm).sum().item()),
        "unk_true": gt_unk[vm].detach().cpu().numpy(),
        "unk_score": po[..., 2][vm].detach().cpu().numpy(),
    }


def _finalize_physical_vs_observability(
    st: dict[str, Any],
) -> dict[str, dict[str, float | None]]:
    tp, fp, fn = int(st["solid_tp"]), int(st["solid_fp"]), int(st["solid_fn"])
    utp, ufp, ufn = int(st["unk_tp"]), int(st["unk_fp"]), int(st["unk_fn"])
    sc, oc = int(st["sdf_cnt"]), int(st["obs_cnt"])
    phys_out: dict[str, float | None] = {
        "sdf_mae_mm": float(st["sdf_err_sum"]) / sc if sc > 0 else 0.0,
        "sdf_mae_observed_mm": float(st["sdf_obs_err_sum"]) / int(st["sdf_obs_cnt"])
        if int(st["sdf_obs_cnt"]) > 0
        else None,
        "sdf_mae_unobserved_mm": float(st["sdf_unobs_err_sum"])
        / int(st["sdf_unobs_cnt"])
        if int(st["sdf_unobs_cnt"]) > 0
        else None,
        "normal_angle_deg": float(st["nrm_deg_sum"]) / int(st["nrm_cnt"])
        if int(st["nrm_cnt"]) > 0
        else None,
        "solid_iou": float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None,
        "solid_f1": float(2 * tp / (2 * tp + fp + fn))
        if (2 * tp + fp + fn) > 0
        else None,
        "pr_gt5mm": float(st["pr_gt5mm_sum"]) / int(st["pr_gt5mm_cnt"])
        if int(st["pr_gt5mm_cnt"]) > 0
        else None,
    }
    obs_out: dict[str, float | None] = {
        "obs_l1_err": float(st["obs_l1_sum"]) / oc if oc > 0 else 0.0,
        "obs_free_mae": float(st["obs_free_sum"]) / oc if oc > 0 else 0.0,
        "obs_surface_mae": float(st["obs_surf_sum"]) / oc if oc > 0 else 0.0,
        "obs_unknown_mae": float(st["obs_unk_sum"]) / oc if oc > 0 else 0.0,
        "obs_unknown_auroc": compute_auroc(st["unk_true"], st["unk_score"]),
        "obs_unknown_f1": float(2 * utp / (2 * utp + ufp + ufn))
        if (2 * utp + ufp + ufn) > 0
        else None,
    }
    return {"physical": phys_out, "observability": obs_out}


def compute_physical_vs_observability_metrics_v2(
    pred_phys: dict[str, torch.Tensor],
    gt_phys: dict[str, torch.Tensor],
    pred_obs: torch.Tensor | dict[str, torch.Tensor],
    gt_obs: torch.Tensor | dict[str, torch.Tensor],
    *,
    valid_mask: torch.Tensor | None = None,
    sdf_trunc_m: float = 0.03,
) -> dict[str, dict[str, float | None]]:
    """Evaluate physical SDF/occupancy strictly orthogonal to camera observability."""
    st = _physical_vs_observability_stats(
        pred_phys,
        gt_phys,
        pred_obs,
        gt_obs,
        valid_mask=valid_mask,
        sdf_trunc_m=sdf_trunc_m,
    )
    return _finalize_physical_vs_observability(st)


def _to_1d_np(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().reshape(-1)
    return np.asarray(val).reshape(-1)


def _empty_stratum() -> dict[str, Any]:
    return {
        "count": 0.0,
        "epe": 0.0,
        "b0": 0.0,
        "b1": 0.0,
        "b_rigid": 0.0,
        "b_agent": 0.0,
        "es_sum": 0.0,
        "scene_es_sum": 0.0,
        "scene_es_w": 0.0,
        "disp_sum": 0.0,
        "dir_cos": 0.0,
        "signed_disp": 0.0,
        "pred_norm": 0.0,
        "gt_norm": 0.0,
        "mover_cnt": 0.0,
        "h_epe": None,
        "h_b1": None,
        "h_cnt": None,
        "minade": {5: [0.0, 0.0], 8: [0.0, 0.0], "all": [0.0, 0.0]},
    }


def _empty_phys_obs_accum() -> dict[str, Any]:
    return {
        "sdf_err_sum": 0.0,
        "sdf_cnt": 0,
        "sdf_obs_err_sum": 0.0,
        "sdf_obs_cnt": 0,
        "sdf_unobs_err_sum": 0.0,
        "sdf_unobs_cnt": 0,
        "nrm_deg_sum": 0.0,
        "nrm_cnt": 0,
        "solid_tp": 0,
        "solid_fp": 0,
        "solid_fn": 0,
        "pr_gt5mm_sum": 0.0,
        "pr_gt5mm_cnt": 0,
        "obs_l1_sum": 0.0,
        "obs_free_sum": 0.0,
        "obs_surf_sum": 0.0,
        "obs_unk_sum": 0.0,
        "obs_cnt": 0,
        "unk_tp": 0,
        "unk_fp": 0,
        "unk_fn": 0,
    }


class SplitMetricsTrackerV2:
    """Streaming Stage 1 V2 tracker enforcing split, lock-mode, and stratum isolation."""

    def __init__(self, split_name: str, *, minade_ks: tuple[int, ...] = (5, 8)) -> None:
        if split_name not in SPLIT_TO_COND_MODE:
            raise ValueError(
                f"split_name={split_name!r} must be one of {EVAL_SPLITS_V2}"
            )
        self.split_name = split_name
        self.expected_mode = SPLIT_TO_COND_MODE[split_name]
        self.minade_ks = minade_ks
        self._strata: dict[str, dict[str, dict[str, Any]]] = {
            lm: {s: _empty_stratum() for s in STRATA_V2} for lm in ("all", *LOCK_MODES)
        }
        self._es_sum: float = 0.0
        self._disp_sum: float = 0.0
        self._es_cnt: float = 0.0
        self._strain_sum: float = 0.0
        self._strain_cnt: int = 0
        self._kt_sum: float = 0.0
        self._kr_sum: float = 0.0
        self._pose_cnt: int = 0
        self._pen_viol: int = 0
        self._pen_cnt: int = 0
        self._has_phys_obs: bool = False
        self._phys_obs_acc: dict[str, Any] = _empty_phys_obs_accum()
        self._unk_true_parts: list[np.ndarray] = []
        self._unk_score_parts: list[np.ndarray] = []
        self._lock_rows: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "locked",
                "score",
                "ts",
                "hor",
                "contact",
                "t_contact",
                "ep",
                "itype",
                "submode",
            )
        }

    def _acc_stratum(
        self,
        dst: dict[str, Any],
        m: torch.Tensor,
        samples: torch.Tensor,
        pred_mean: torch.Tensor,
        gt: torch.Tensor,
        errs: dict[str, torch.Tensor],
        es_map: torch.Tensor,
        disp_map: torch.Tensor,
    ) -> None:
        cnt = float(m.sum().item())
        if cnt <= 0.0:
            return
        dst["count"] += cnt
        for k in ("epe", "b0", "b1", "b_rigid", "b_agent"):
            dst[k] += float(errs[k][m].sum().item())
        dst["es_sum"] += float(es_map[m].sum().item())
        dst["disp_sum"] += float(disp_map[m].sum().item())
        ses_val, ses_w = compute_scene_energy_score_mm(samples, gt, m)
        if ses_val is not None and ses_w > 0.0:
            dst["scene_es_sum"] += ses_val * ses_w
            dst["scene_es_w"] += ses_w
        hor = gt.shape[2]
        if dst["h_cnt"] is None:
            dst["h_cnt"] = np.zeros(hor, dtype=np.float64)
            dst["h_epe"] = np.zeros(hor, dtype=np.float64)
            dst["h_b1"] = np.zeros(hor, dtype=np.float64)
        mf = m.float()
        dst["h_cnt"] += mf.sum(dim=(0, 1)).detach().cpu().numpy()
        dst["h_epe"] += (
            torch.where(m, errs["epe"], 0.0).sum(dim=(0, 1)).detach().cpu().numpy()
        )
        dst["h_b1"] += (
            torch.where(m, errs["b1"], 0.0).sum(dim=(0, 1)).detach().cpu().numpy()
        )

        ma = compute_min_ade_k_mm(samples, gt, m, ks=self.minade_ks)
        for k_key, m_key in (
            *[(k, f"minade_{k}_mm") for k in self.minade_ks],
            ("all", "minade_all_mm"),
        ):
            if ma.get(m_key) is not None:
                dst["minade"].setdefault(k_key, [0.0, 0.0])
                dst["minade"][k_key][0] += float(ma[m_key]) * cnt
                dst["minade"][k_key][1] += cnt

        gn = gt.norm(dim=-1)
        mv = m & (gn > MOVER_THRESH_M)
        mcnt = float(mv.sum().item())
        if mcnt > 0.0:
            pn = pred_mean[mv].norm(dim=-1)
            gv = gt[mv]
            gnv = gn[mv]
            dot = (pred_mean[mv] * gv).sum(dim=-1)
            cos = torch.where(
                pn > 1e-6, dot / (pn.clamp_min(1e-6) * gnv), torch.zeros_like(pn)
            )
            dst["dir_cos"] += float(cos.sum().item())
            dst["signed_disp"] += float((dot / gnv).sum().item() * 1000.0)
            dst["pred_norm"] += float(pn.sum().item() * 1000.0)
            dst["gt_norm"] += float(gnv.sum().item() * 1000.0)
            dst["mover_cnt"] += mcnt

    def update(self, batch: dict[str, Any], pred_out: dict[str, Any]) -> None:
        """Accumulate metrics from one batch while enforcing non-mixable conditioning mode."""
        modes = batch["cond_mode"].long().reshape(-1)
        if not bool((modes == self.expected_mode).all().item()):
            raise ValueError(
                f"Mixed cond_mode in split={self.split_name!r}: {modes.unique().tolist()}"
            )

        if "pred_disp_world" not in pred_out:
            raise KeyError(
                "pred_out must explicitly provide 'pred_disp_world' in world coordinates"
            )
        samples = pred_out["pred_disp_world"].float()
        if samples.ndim == 4:
            samples = samples.unsqueeze(1)
        pred_mean = samples.mean(dim=1)
        q_pos = batch["query_pts"].float()
        gt_disp = batch["query_pts_future"].float() - q_pos[:, :, None, :]
        bsz = q_pos.shape[0]
        hor = int(gt_disp.shape[2])

        obj_id = batch["query_obj_id"].long()
        link_id = batch.get("query_link_id", obj_id).long()
        vis_fut = batch["query_vis_future"].bool()
        valid_fut = batch.get("query_valid_future", vis_fut).bool()
        q_valid0 = batch.get(
            "query_valid", torch.ones_like(obj_id, dtype=torch.bool)
        ).bool()
        sup = q_valid0[:, :, None] & valid_fut

        bases = compute_baselines_v2(batch, q_pos)
        errs = {
            "epe": (pred_mean - gt_disp).norm(dim=-1) * 1000.0,
            "b0": (bases["b0_copy_last"] - gt_disp).norm(dim=-1) * 1000.0,
            "b1": (bases["b1_const_vel"] - gt_disp).norm(dim=-1) * 1000.0,
            "b_rigid": (bases["b_rigid"] - gt_disp).norm(dim=-1) * 1000.0,
            "b_agent": (bases["b_agent"] - gt_disp).norm(dim=-1) * 1000.0,
        }
        es_map, disp_map = _energy_score_maps_mm(samples, gt_disp)
        gn = gt_disp.norm(dim=-1)
        is_dyn, is_env = (obj_id > 0)[:, :, None], (obj_id == 0)[:, :, None]
        # Contact-onset stratum: stationary at t (|v_prev| < 2 mm) then moves >5 mm (B0=B1=B_rigid=0!).
        if "query_prev_delta" in batch:
            pv_d = batch["query_prev_delta"].to(
                device=q_pos.device, dtype=torch.float32
            )
            pv_ok = batch.get(
                "query_prev_valid", torch.ones_like(obj_id, dtype=torch.bool)
            ).to(device=q_pos.device, dtype=torch.bool)
            was_still = (pv_ok & (pv_d.norm(dim=-1) < 0.002))[:, :, None]
        else:
            was_still = torch.zeros_like(is_dyn)
        strata_masks = {
            "dynamic_mover": sup & vis_fut & is_dyn & (gn > MOVER_THRESH_M),
            "contact_onset_mover": (
                sup & vis_fut & is_dyn & (gn > MOVER_THRESH_M) & was_still
            ),
            "dynamic_static": sup & vis_fut & is_dyn & (gn <= MOVER_THRESH_M),
            "static_env": sup & vis_fut & is_env,
            "occluded": sup & (~vis_fut),
        }
        # Physical non-penetration rate: dynamic points whose GT stays above table (z >= -5 mm)
        # but prediction sinks >5 mm below table plane (z_pred < -5 mm).
        gt_z = q_pos[:, :, None, 2] + gt_disp[..., 2]
        pred_z = q_pos[:, :, None, 2] + pred_mean[..., 2]
        pen_elig = sup & is_dyn & (gt_z >= -0.005)
        if pen_elig.any():
            self._pen_viol += int((pen_elig & (pred_z < -0.005)).sum().item())
            self._pen_cnt += int(pen_elig.sum().item())
        locked_b = (
            batch.get(
                "hidden_locked", torch.zeros(bsz, device=q_pos.device, dtype=torch.bool)
            )
            .bool()
            .view(bsz)
        )
        lock_masks = {
            "all": torch.ones(bsz, device=q_pos.device, dtype=torch.bool),
            "unlocked": ~locked_b,
            "locked": locked_b,
        }
        for lm_name, lm_b in lock_masks.items():
            for s_name, sm in strata_masks.items():
                self._acc_stratum(
                    self._strata[lm_name][s_name],
                    sm & lm_b[:, None, None],
                    samples,
                    pred_mean,
                    gt_disp,
                    errs,
                    es_map,
                    disp_map,
                )

        if sup.any():
            self._es_sum += float(es_map[sup].sum().item())
            self._disp_sum += float(disp_map[sup].sum().item())
            self._es_cnt += float(sup.sum().item())
        sp = _intralink_strain_and_pose_stats(q_pos, pred_mean, gt_disp, link_id, sup)
        self._strain_sum += float(sp["strain_sum"])
        self._strain_cnt += int(sp["strain_cnt"])
        self._kt_sum += float(sp["trans_sum"])
        self._kr_sum += float(sp["rot_sum"])
        self._pose_cnt += int(sp["pose_cnt"])

        if (
            "physical" in pred_out
            and "observability" in pred_out
            and "gt_physical" in batch
            and "gt_observability" in batch
        ):
            self._has_phys_obs = True
            po_st = _physical_vs_observability_stats(
                pred_out["physical"],
                batch["gt_physical"],
                pred_out["observability"],
                batch["gt_observability"],
                valid_mask=batch.get("physical_valid_mask"),
            )
            for k in self._phys_obs_acc:
                self._phys_obs_acc[k] += po_st[k]
            self._unk_true_parts.append(po_st["unk_true"])
            self._unk_score_parts.append(po_st["unk_score"])

        if "hidden_locked" in batch and "timestep" in batch:
            dyn_sup = sup & (obj_id > 0)[:, :, None]
            pm = np.array(
                [
                    float(pred_mean[b][dyn_sup[b]].norm(dim=-1).max().item() * 1000.0)
                    if dyn_sup[b].any()
                    else 0.0
                    for b in range(bsz)
                ],
                dtype=np.float64,
            )
            self._lock_rows["locked"].append(locked_b.detach().cpu().numpy())
            self._lock_rows["score"].append(pm)
            self._lock_rows["ts"].append(_to_1d_np(batch["timestep"]))
            self._lock_rows["hor"].append(np.full(bsz, hor, dtype=np.int64))
            if batch.get("contact_flag") is not None:
                self._lock_rows["contact"].append(_to_1d_np(batch["contact_flag"]))
            if batch.get("t_contact") is not None:
                self._lock_rows["t_contact"].append(
                    _to_1d_np(batch["t_contact"]).astype(np.float64)
                )
            ep_val = batch.get("episode_id")
            if ep_val is not None:
                self._lock_rows["ep"].append(_to_1d_np(ep_val))
            if batch.get("interaction_type") is not None:
                self._lock_rows["itype"].append(_to_1d_np(batch["interaction_type"]))
            if batch.get("submode") is not None:
                self._lock_rows["submode"].append(_to_1d_np(batch["submode"]))

    def _finish_stratum(self, d: dict[str, Any]) -> dict[str, Any]:
        cnt = max(d["count"], 1.0)
        epe = d["epe"] / cnt
        b0, b1, br, ba = (
            d["b0"] / cnt,
            d["b1"] / cnt,
            d["b_rigid"] / cnt,
            d["b_agent"] / cnt,
        )
        h_epe = (
            (d["h_epe"] / np.maximum(d["h_cnt"], 1.0)).tolist()
            if d["h_cnt"] is not None
            else []
        )
        h_b1 = (
            (d["h_b1"] / np.maximum(d["h_cnt"], 1.0)).tolist()
            if d["h_cnt"] is not None
            else []
        )
        mcnt = max(d["mover_cnt"], 1.0)
        out: dict[str, Any] = {
            "count": int(d["count"]),
            "mean_epe_mm": epe,
            "b0_copy_last_mm": b0,
            "b1_const_vel_mm": b1,
            "b_rigid_mm": br,
            "b_agent_mm": ba,
            # Explicitly EPE-based Normalized Skill Score vs B1 Const-Vel: 1 - EPE / B1_EPE.
            "nss_epe": (1.0 - epe / b1) if b1 > 1e-6 else 0.0,
            "nss_epe_formula": "1 - mean_epe_mm / b1_const_vel_mm",
            "nss_vs_b0": (1.0 - epe / b0) if b0 > 1e-6 else 0.0,
            "nss_vs_b_rigid": (1.0 - epe / br) if br > 1e-6 else 0.0,
            "nss_vs_b_agent": (1.0 - epe / ba) if ba > 1e-6 else 0.0,
            "dir_cos": (d["dir_cos"] / mcnt) if d["mover_cnt"] > 0 else None,
            "signed_disp_mm": (d["signed_disp"] / mcnt) if d["mover_cnt"] > 0 else None,
            "amp_ratio": (d["pred_norm"] / d["gt_norm"])
            if d["gt_norm"] > 1e-6
            else None,
            "energy_score_mm": (d["es_sum"] / cnt) if d["count"] > 0 else None,
            "scene_energy_score_mm": (d["scene_es_sum"] / d["scene_es_w"])
            if d["scene_es_w"] > 0.0
            else None,
            "conditional_dispersion_mm": (d["disp_sum"] / cnt)
            if d["count"] > 0
            else None,
            "per_horizon_epe_mm": h_epe,
            "per_horizon_b1_epe_mm": h_b1,
            "per_horizon_nss_epe": [
                (1.0 - e / b) if b > 1e-6 else 0.0 for e, b in zip(h_epe, h_b1)
            ],
        }
        for k in self.minade_ks:
            s, w = d["minade"].get(k, [0.0, 0.0])
            out[f"minade_{k}_mm"] = (s / w) if w > 0 else None
        s_a, w_a = d["minade"].get("all", [0.0, 0.0])
        out["minade_all_mm"] = (s_a / w_a) if w_a > 0 else None
        return out

    def summarize(
        self,
        *,
        oracle_mode: str = "cmd_only",
        min_lock_episodes: int = 0,
    ) -> dict[str, Any]:
        """Return full Stage 1 V2 anti-cheat evaluation summary for this split."""
        lock_audit: dict[str, Any] = {
            "status": "INSUFFICIENT_DATA",
            "pre_contact_auroc": None,
            "post_excitation_auroc": None,
        }
        if self._lock_rows["locked"]:
            n_rows = sum(len(a) for a in self._lock_rows["locked"])

            def _opt_cat(key: str) -> np.ndarray | None:
                arrs = self._lock_rows[key]
                if not arrs:
                    return None
                cat = np.concatenate(arrs)
                return cat if cat.size == n_rows else None

            # Both OBSERVATIONAL and oracle future-boundary modes expose ee_pts_obs_future
            # across [t+1..t+H], so strictly pre-contact requires t + H < t_contact.
            uses_future_obs = (self.expected_mode == COND_OBSERVATIONAL) or (
                oracle_mode != "cmd_only"
            )
            pre_margin: int | np.ndarray = (
                np.concatenate(self._lock_rows["hor"]) if uses_future_obs else 0
            )
            lock_audit = audit_hidden_locked_v2(
                np.concatenate(self._lock_rows["locked"]),
                np.concatenate(self._lock_rows["score"]),
                np.concatenate(self._lock_rows["ts"]),
                contact_flag=_opt_cat("contact"),
                episode_id=_opt_cat("ep"),
                t_contact=_opt_cat("t_contact"),
                interaction_type=_opt_cat("itype"),
                submode=_opt_cat("submode"),
                pre_contact_margin=pre_margin,
                min_episodes_per_class=min_lock_episodes,
            )
        strata_out = {
            s: self._finish_stratum(self._strata["all"][s]) for s in STRATA_V2
        }
        summary: dict[str, Any] = {
            "split": self.split_name,
            "cond_mode": self.expected_mode,
            "strata": strata_out,
            "by_lock_mode": {
                lm: {s: self._finish_stratum(self._strata[lm][s]) for s in STRATA_V2}
                for lm in LOCK_MODES
            },
            "energy_score_mm": (self._es_sum / self._es_cnt)
            if self._es_cnt > 0.0
            else 0.0,
            "dynamic_mover_energy_score_mm": strata_out["dynamic_mover"][
                "energy_score_mm"
            ],
            "dynamic_mover_scene_energy_score_mm": strata_out["dynamic_mover"][
                "scene_energy_score_mm"
            ],
            "conditional_dispersion_mm": (self._disp_sum / self._es_cnt)
            if self._es_cnt > 0.0
            else 0.0,
            "intralink_strain_pct": (self._strain_sum / self._strain_cnt)
            if self._strain_cnt > 0
            else None,
            "kabsch_trans_mm": (self._kt_sum / self._pose_cnt)
            if self._pose_cnt > 0
            else None,
            "kabsch_rot_deg": (self._kr_sum / self._pose_cnt)
            if self._pose_cnt > 0
            else None,
            "table_penetration_rate": (self._pen_viol / self._pen_cnt)
            if self._pen_cnt > 0
            else 0.0,
            "hidden_locked_audit": lock_audit,
        }
        if self._has_phys_obs:
            st = dict(self._phys_obs_acc)
            st["unk_true"] = (
                np.concatenate(self._unk_true_parts)
                if self._unk_true_parts
                else np.empty(0, dtype=bool)
            )
            st["unk_score"] = (
                np.concatenate(self._unk_score_parts)
                if self._unk_score_parts
                else np.empty(0, dtype=np.float64)
            )
            fin = _finalize_physical_vs_observability(st)
            summary["physical"] = fin["physical"]
            summary["observability"] = fin["observability"]
        return summary
