# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pre-experiments H1 & H3: unbounded log-depth plane-sweep and 3D patch tokens."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from evaluations.cross_sim.geometry_3d_probe import (
    CONDITIONS,
    DEFAULT_DINOV2_DIR,
    DEFAULT_OUT_DIR,
    _load_pack_entries,
    _save_json,
    unproject_depth_to_base,
)

DEFAULT_PACK = DEFAULT_OUT_DIR / "probe_pack"
DEFAULT_OUT = Path(
    "/mnt/public/daibo/pickup/evaluations/arch_v3_preexp_20261216/h1_h3_pointmap_patch"
)
CFGS = (
    ("16x16_both", 16, 16),
    ("24w_16e", 16, 24),
    ("24x24_both", 24, 24),
    ("32w_16e", 16, 32),
)
M1 = "tgt_p50 tgt_p75 tgt_c ws_p50 ws_p75 far32_p50 nt_p50 nt_p75 nw_p50 nw_p75"
N1 = "tgt_val ws_val far32_val nt_w15 nw_w15 tgt_sim tgt_margin tgt_ent m_lt20 m_gt50 e_lt20 e_gt50"


def _st(vs: list[Any], q: float | None = None) -> float | None:
    a = np.array([v for v in vs if v is not None and math.isfinite(v)], float)
    return (
        round(float(a.mean() if q is None else np.quantile(a, q)), 3)
        if a.size
        else None
    )


def _sync(d: torch.device) -> None:
    if d.type == "cuda":
        torch.cuda.synchronize()


def _up(t: torch.Tensor, hw: tuple[int, int]) -> np.ndarray:
    return F.interpolate(t[None, None], size=hw, mode="nearest")[0, 0].cpu().numpy()


def _ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _box_cov(p: np.ndarray, z0: float) -> float:
    x, y, z = np.abs(p[:, 0]), np.abs(p[:, 1]), p[:, 2] - z0
    return float(np.mean((x <= 0.16) & (y <= 0.16) & (z >= -0.04) & (z <= 0.28)))


def _agg(rs: list[dict[str, Any]], med: str, mn: str) -> dict[str, Any]:
    out = {k: _st([r.get(k) for r in rs], 0.5) for k in med.split()}
    return {**out, **{k: _st([r.get(k) for r in rs]) for k in mn.split()}}


def extract_dinov2_feats(
    m: Any, rgb: np.ndarray, mu: torch.Tensor, sd: torch.Tensor
) -> torch.Tensor:
    """Extract L2-normalized DINOv2-Base patch features ``(S, C, 26, 46)``."""
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(mu.device).float() / 255.0
    x = F.interpolate(x, (364, 644), mode="bicubic", antialias=True).clamp(0.0, 1.0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t = m(pixel_values=(x - mu) / sd).last_hidden_state[:, 1:, :]
    return F.normalize(t.float().transpose(1, 2).reshape(len(rgb), -1, 26, 46), dim=1)


def log_depth_plane_sweep(
    feats: torch.Tensor,
    intr: np.ndarray,
    c2b: np.ndarray,
    ref_i: int,
    srcs: list[int],
    hw: tuple[int, int],
    d_lim: tuple[float, float],
    cv_hw: tuple[int, int] = (90, 160),
    n_p: int = 64,
) -> dict[str, Any]:
    """Calibrated log-depth plane-sweep with argmax, local soft-argmax, confidence."""
    dev, (ho, wo), (hc, wc) = feats.device, hw, cv_hw
    sx, sy = wc / float(wo), hc / float(ho)
    rf = F.normalize(
        F.interpolate(feats[ref_i : ref_i + 1], cv_hw, mode="bilinear"), dim=1
    )[0].half()
    log_d = torch.linspace(math.log(d_lim[0]), math.log(d_lim[1]), n_p, device=dev)
    depths = torch.exp(log_d)
    fx, fy, cx, cy = (float(v) for v in intr[ref_i])
    gy, gx = torch.meshgrid(
        torch.arange(hc, device=dev).float() + 0.5,
        torch.arange(wc, device=dev).float() + 0.5,
        indexing="ij",
    )
    rays = torch.stack(
        [(gx - cx * sx) / (fx * sx), (gy - cy * sy) / (fy * sy), torch.ones_like(gx)]
    ).reshape(3, -1)
    tr = torch.as_tensor(c2b[ref_i], device=dev, dtype=torch.float32)
    cr, ray_b = tr[:3, 3:4], tr[:3, :3] @ rays
    sim_s = torch.zeros((n_p, hc, wc), device=dev)
    vis_c = torch.zeros_like(sim_s)
    for j in srcs:
        sf = F.normalize(feats[j : j + 1], dim=1).half()
        ts = torch.as_tensor(c2b[j], device=dev, dtype=torch.float32)
        rb = ts[:3, :3].T
        o_s, d_s = rb @ (cr - ts[:3, 3:4]), rb @ ray_b
        ps = o_s[None] + depths[:, None, None] * d_s[None]
        zs = ps[:, 2, :]
        fjx, fjy, cjx, cjy = (float(v) for v in intr[j])
        us = fjx * (ps[:, 0, :] / zs.clamp_min(1e-6)) + cjx
        vs = fjy * (ps[:, 1, :] / zs.clamp_min(1e-6)) + cjy
        inf = ((zs > 0.05) & (us >= 0) & (us <= wo) & (vs >= 0) & (vs <= ho)).reshape(
            n_p, hc, wc
        )
        g = torch.stack([2 * us / wo - 1, 2 * vs / ho - 1], -1).reshape(n_p, hc, wc, 2)
        sp = F.grid_sample(sf.expand(n_p, -1, -1, -1), g.half(), align_corners=False)
        sp = F.normalize(sp, dim=1, eps=1e-6)
        sim_s += torch.where(inf, (sp * rf[None]).sum(1).float(), 0.0)
        vis_c += inf.float()
    val = vis_c > 0
    cv = torch.where(val, sim_s / float(max(len(srcs), 1)), -2.0)
    ms, ai = cv.max(0)
    ha, nan = val.any(0), torch.tensor(float("nan"), device=dev)
    wr = ai[None] + torch.arange(-2, 3, device=dev)[:, None, None]
    wi = wr.clamp(0, n_p - 1)
    wok = (wr >= 0) & (wr < n_p) & torch.gather(val, 0, wi)
    wp = torch.softmax(torch.where(wok, torch.gather(cv, 0, wi) / 0.05, -1e9), 0)
    na = val & ((torch.arange(n_p, device=dev)[:, None, None] - ai[None]).abs() > 2)
    sec = torch.where(na, cv, -2.0).max(0).values
    fp = torch.softmax(torch.where(val, cv / 0.05, -1e9), 0)
    ent = -(fp * fp.clamp_min(1e-9).log()).sum(0) / math.log(n_p)
    return {
        "depth_argmax": torch.where(ha, depths[ai], nan),
        "depth_soft": torch.where(ha, torch.exp((wp * log_d[wi]).sum(0)), nan),
        "max_sim": torch.where(ha, ms, nan),
        "peak_margin": torch.where(ha, ms - torch.where(na.any(0), sec, 0.0), nan),
        "norm_entropy": torch.where(ha, ent, nan),
        "cv_intr": np.array([fx * sx, fy * sy, cx * sx, cy * sy], float),
    }


def unproject_and_fd_normals(
    d: torch.Tensor, intr: np.ndarray, c2b: np.ndarray
) -> torch.Tensor:
    """Unproject GPU depth and compute masked 2D finite-difference normals."""
    h, w, dev = *d.shape, d.device
    fx, fy, cx, cy = (float(v) for v in intr)
    u = torch.arange(w, device=dev).float()[None, :] + 0.5
    v = torch.arange(h, device=dev).float()[:, None] + 0.5
    tc = torch.as_tensor(c2b, device=dev, dtype=torch.float32)
    pc = torch.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], -1)
    pts = pc @ tc[:3, :3].T + tc[:3, 3]
    p00, z00, z01, z10 = pts[:-1, :-1], d[:-1, :-1], d[:-1, 1:], d[1:, :-1]
    nr = torch.linalg.cross(pts[:-1, 1:] - p00, pts[1:, :-1] - p00, dim=-1)
    nm = torch.linalg.norm(nr, dim=-1, keepdim=True)
    ok = torch.isfinite(z00) & torch.isfinite(z01) & torch.isfinite(z10) & (z00 > 0.05)
    ok &= (
        ((z01 - z00).abs() <= 0.03) & ((z10 - z00).abs() <= 0.03) & (nm[..., 0] > 1e-8)
    )
    nu = nr / nm.clamp_min(1e-8)
    nu = torch.where(
        (nu * (tc[:3, 3].view(1, 1, 3) - p00)).sum(-1, keepdim=True) < 0, -nu, nu
    )
    out = torch.full_like(pts, float("nan"))
    out[:-1, :-1] = torch.where(ok.unsqueeze(-1), nu, float("nan"))
    return out


def compute_gt_pca_normals(
    pts_b: np.ndarray,
    ws: np.ndarray,
    qm: np.ndarray,
    cam: np.ndarray,
    dev: torch.device,
) -> tuple[np.ndarray, float]:
    """Compute camera-oriented k=16 kNN-PCA normals on full-res GT workspace points."""
    t0 = time.perf_counter()
    wp, qp = pts_b[ws].astype(np.float32), pts_b[qm].astype(np.float32)
    nb = torch.from_numpy(wp[cKDTree(wp).query(qp, k=16, workers=4)[1]]).to(dev)
    c = nb - nb.mean(1, keepdim=True)
    n = torch.linalg.eigh(torch.matmul(c.transpose(1, 2), c) / 16.0)[1][:, :, 0]
    vw = torch.as_tensor(cam, device=dev).float().view(1, 3)
    n = torch.where(
        (n * (vw - torch.from_numpy(qp).to(dev))).sum(-1, keepdim=True) < 0, -n, n
    )
    _sync(dev)
    return n.cpu().numpy(), (time.perf_counter() - t0) * 1000.0


def _err(pp: np.ndarray, gp: np.ndarray, m: np.ndarray, p: str) -> dict[str, Any]:
    ok = np.all(np.isfinite(pp[m]), -1) if m.any() else np.zeros(0, bool)
    if not ok.any():
        return {f"{p}val": 0.0, f"{p}p50": None, f"{p}p75": None, f"{p}c": None}
    ps, gs = pp[m][ok], gp[m]
    e, gc, pc = np.linalg.norm(ps - gs[ok], axis=-1) * 1000.0, gs.mean(0), ps.mean(0)
    out: dict[str, Any] = {f"{p}val": float(ok.mean()), f"{p}p50": float(np.median(e))}
    out[f"{p}p75"] = float(np.quantile(e, 0.75))
    out[f"{p}c"] = float(np.linalg.norm(pc - gc) * 1000.0)
    out[f"{p}gc"], out[f"{p}pc"] = gc, pc
    return out


def _nerr(pn: np.ndarray, gn: np.ndarray, m: np.ndarray, p: str) -> dict[str, Any]:
    pq = pn[m]
    ok = np.all(np.isfinite(pq), -1) & np.all(np.isfinite(gn), -1)
    if not ok.any():
        return {f"{p}p50": None, f"{p}p75": None, f"{p}w15": 0.0}
    a = _ang(pq[ok], gn[ok])
    return {
        f"{p}p50": float(np.median(a)),
        f"{p}p75": float(np.quantile(a, 0.75)),
        f"{p}w15": float(np.mean(a <= 15)),
    }


def _tokens(
    pts: np.ndarray, dm: np.ndarray, fdn: np.ndarray, tgt: np.ndarray, g: int, agg: str
) -> tuple[Any, ...]:
    h, w = dm.shape
    rb, cb = np.linspace(0, h, g + 1, dtype=int), np.linspace(0, w, g + 1, dtype=int)
    tp, tn, tt, tr, cov = [], [], [], [], np.zeros((h, w), dtype=bool)
    for i in range(g):
        r0, r1, rm = rb[i], rb[i + 1], (rb[i] + rb[i + 1]) // 2
        for j in range(g):
            c0, c1, cm = cb[j], cb[j + 1], (cb[j] + cb[j + 1]) // 2
            if agg == "patch_center":
                if not (np.isfinite(dm[rm, cm]) and 0.05 < dm[rm, cm] < 2.2):
                    continue
                pm, nt, is_t, rho = pts[rm, cm], fdn[rm, cm], bool(tgt[rm, cm]), 0.0
            else:
                dz = dm[r0:r1, c0:c1]
                ok = np.isfinite(dz) & (dz > 0.05) & (dz < 2.2)
                if not ok.any():
                    continue
                inl = ok & (
                    np.abs(dz - float(np.sort(dz[ok])[int(ok.sum()) // 2])) <= 0.03
                )
                pin, nin = pts[r0:r1, c0:c1][inl], fdn[r0:r1, c0:c1][inl]
                pm, nok = np.median(pin, 0), np.all(np.isfinite(nin), -1)
                nm = nin[nok].mean(0) if nok.any() else np.full(3, np.nan)
                nt = nm / max(float(np.linalg.norm(nm)), 1e-6) if nok.any() else nm
                is_t = float(tgt[r0:r1, c0:c1][inl].mean()) >= 0.5
                rho = float(np.median(np.linalg.norm(pin - pm, axis=-1)) * 1000.0)
            tp.append(pm)
            tn.append(nt)
            tt.append(is_t)
            tr.append(rho)
            cov[r0:r1, c0:c1] = True
    return np.asarray(tp), np.asarray(tn), np.asarray(tt, bool), np.asarray(tr), cov


def _h3g(rs: list[dict[str, Any]]) -> dict[str, Any]:
    nt = [r["n_tgt"] for r in rs]
    b = {
        "n_tgt_min": int(min(nt)),
        "n_tgt_p10": _st(nt, 0.1),
        "n_tgt_med": _st(nt, 0.5),
    }
    return {
        **b,
        **_agg(
            rs, "g2t_p50 g2t_p90 t2g_p50 ch_p50 n_p50 rho_p50", "lt4 zero cov_t cov_w"
        ),
    }


def run_probe(
    pack_dir: Path, model_dir: Path, out_json: Path, cv_hw: tuple[int, int] = (90, 160)
) -> dict[str, Any]:
    """Run H1 (log-depth sweep + FD normals) and H3 (patch tokens + 32cm box)."""
    from transformers import Dinov2Model

    entries = _load_pack_entries(pack_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Dinov2Model.from_pretrained(str(model_dir)).to(dev).eval()
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    wd = np.load(pack_dir / entries[0]["npz_file"])
    hw0 = (int(wd["rgb"].shape[1]), int(wd["rgb"].shape[2]))
    for _ in range(5):
        wf = extract_dinov2_feats(model, wd["rgb"], mu, sd)
        log_depth_plane_sweep(
            wf, wd["intrinsics"], wd["cam2base_cv"], 1, [0, 2], hw0, (0.08, 1.2), cv_hw
        )
        log_depth_plane_sweep(
            wf, wd["intrinsics"], wd["cam2base_cv"], 0, [1, 2], hw0, (0.25, 2.5), cv_hw
        )
    _sync(dev)

    h1, h3, cov, lats = [], [], [], []
    gt_fd_r: dict[str, list[dict[str, Any]]] = {"wrist_0": [], "ext": []}
    for i_s, ent in enumerate(entries):
        d = np.load(pack_dir / ent["npz_file"])
        rgb, dg, mg, c2b, intr = (
            d["rgb"],
            d["depth_m"],
            d["target_mask"],
            d["cam2base_cv"],
            d["intrinsics"],
        )
        hw = (int(rgb.shape[1]), int(rgb.shape[2]))
        _sync(dev)
        t0 = time.perf_counter()
        ft = extract_dinov2_feats(model, rgb, mu, sd)
        _sync(dev)
        t1 = time.perf_counter()
        sw_w = log_depth_plane_sweep(ft, intr, c2b, 1, [0, 2], hw, (0.08, 1.2), cv_hw)
        _sync(dev)
        t2 = time.perf_counter()
        sw_e = log_depth_plane_sweep(ft, intr, c2b, 0, [1, 2], hw, (0.25, 2.5), cv_hw)
        _sync(dev)
        t3 = time.perf_counter()
        pn = {}
        for vn, vi, sw in (("wrist_0", 1, sw_w), ("ext", 0, sw_e)):
            for dk in ("depth_argmax", "depth_soft"):
                nc = unproject_and_fd_normals(sw[dk], sw["cv_intr"], c2b[vi]).permute(
                    2, 0, 1
                )
                pn[(vn, dk)] = (
                    F.interpolate(nc[None], hw, mode="nearest")[0]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
        _sync(dev)
        t4 = time.perf_counter()

        vd: dict[str, Any] = {}
        fd_ms = pca_ms = 0.0
        for vn, vi in (("ext", 0), ("wrist_0", 1)):
            gp = unproject_depth_to_base(dg[vi], intr[vi], c2b[vi])
            ws = np.isfinite(dg[vi]) & (dg[vi] > 0.05) & (dg[vi] < 2.2)
            tg = mg[vi].astype(bool) & np.isfinite(dg[vi]) & (dg[vi] > 0.05)
            wq = np.zeros_like(ws)
            wq[::4, ::4] = ws[::4, ::4]
            _sync(dev)
            tf = time.perf_counter()
            fdn = (
                unproject_and_fd_normals(
                    torch.from_numpy(dg[vi]).to(dev).float(), intr[vi], c2b[vi]
                )
                .cpu()
                .numpy()
            )
            _sync(dev)
            fd_ms += (time.perf_counter() - tf) * 1000.0
            pt, mt = compute_gt_pca_normals(gp, ws, tg, c2b[vi, :3, 3], dev)
            pw, mw = compute_gt_pca_normals(gp, ws, wq, c2b[vi, :3, 3], dev)
            pca_ms += mt + mw
            vd[vn] = (gp, ws, tg, wq, fdn, pt, pw)
            gt_fd_r[vn].append(
                {**_nerr(fdn, pt, tg, "tgt_"), **_nerr(fdn, pw, wq, "ws_")}
            )

        lt = {
            "dinov2_3view": (t1 - t0) * 1e3,
            "sweep_wrist0_64p": (t2 - t1) * 1e3,
            "sweep_ext_64p": (t3 - t2) * 1e3,
        }
        lt["fd_normals_dual_cv"] = (t4 - t3) * 500
        lt["total_e2e_dual_view"] = (t3 - t0) * 1e3 + (t4 - t3) * 500
        lt["gt_fd_2view_360p"], lt["gt_pca_2view"] = fd_ms, pca_ms
        lats.append(lt)
        for vn, vi, sw in (("wrist_0", 1, sw_w), ("ext", 0, sw_e)):
            gp, ws, tg, wq, _, pt, pw = vd[vn]
            far = ws & (np.linalg.norm(gp - c2b[1, :3, 3], axis=-1) > 0.32)
            su, mu_, eu = (
                _up(sw["max_sim"], hw),
                _up(sw["peak_margin"], hw),
                _up(sw["norm_entropy"], hw),
            )
            for dk, mn in (
                ("depth_argmax", "argmax"),
                ("depth_soft", "local_soft_argmax"),
            ):
                pp = unproject_depth_to_base(_up(sw[dk], hw), intr[vi], c2b[vi])
                okw = ws & np.all(np.isfinite(pp), -1)
                erw = np.linalg.norm(pp[okw] - gp[okw], axis=-1) * 1000.0
                l2, g5 = erw < 20.0, erw > 50.0
                r = {
                    "key": f"{vn}__{mn}",
                    "cond": ent["condition"],
                    "pk": ent["pair_key"],
                }
                r.update(_err(pp, gp, tg, "tgt_"))
                r.update(_err(pp, gp, ws, "ws_"))
                r.update(_err(pp, gp, far, "far32_"))
                r.update(_nerr(pn[(vn, dk)], pt, tg, "nt_"))
                r.update(_nerr(pn[(vn, dk)], pw, wq, "nw_"))
                r["tgt_sim"], r["tgt_margin"], r["tgt_ent"] = (
                    float(np.nanmean(su[tg])),
                    float(np.nanmean(mu_[tg])),
                    float(np.nanmean(eu[tg])),
                )
                r["m_lt20"] = float(np.nanmean(mu_[okw][l2])) if l2.any() else None
                r["m_gt50"] = float(np.nanmean(mu_[okw][g5])) if g5.any() else None
                r["e_lt20"] = float(np.nanmean(eu[okw][l2])) if l2.any() else None
                r["e_gt50"] = float(np.nanmean(eu[okw][g5])) if g5.any() else None
                h1.append(r)

        gpe, wse, tge, _, fdne, pte, _ = vd["ext"]
        gpw, _, tgw, _, fdnw, ptw, _ = vd["wrist_0"]
        gt_tu, gt_tn = np.concatenate([gpe[tge], gpw[tgw]]), np.concatenate([pte, ptw])
        gt_tr = cKDTree(gt_tu)
        pwt, pww = (
            (gt_tu - c2b[1, :3, 3]) @ c2b[1, :3, :3],
            (gpe[wse] - c2b[1, :3, 3]) @ c2b[1, :3, :3],
        )
        cov.append(
            {
                "cond": ent["condition"],
                "box32_cam_tgt": _box_cov(pwt, 0.0),
                "box32_tcp10_tgt": _box_cov(pwt, 0.1),
                "box32_cam_ws": _box_cov(pww, 0.0),
                "box32_tcp10_ws": _box_cov(pww, 0.1),
            }
        )
        for cn, ge, gw in CFGS:
            for agg in ("patch_center", "depth_masked_median"):
                pe, ne, te, re, ce = _tokens(gpe, dg[0], fdne, tge, ge, agg)
                pw_, nw, twk, rwk, cw = _tokens(gpw, dg[1], fdnw, tgw, gw, agg)
                pa, na = np.concatenate([pe, pw_]), np.concatenate([ne, nw])
                ta, ra = np.concatenate([te, twk]), np.concatenate([re, rwk])
                g2t = cKDTree(pa).query(gt_tu, k=1)[0] * 1000.0
                ntok, t2g_p, ch_p, n_p, r_p = int(ta.sum()), None, None, None, None
                if ntok > 0:
                    t2g, nng = gt_tr.query(pa[ta], k=1)
                    t2g_p = float(np.median(t2g * 1000.0))
                    ch_p = 0.5 * (float(np.median(g2t)) + t2g_p)
                    nok = np.all(np.isfinite(na[ta]), -1)
                    n_p = (
                        float(np.median(_ang(na[ta][nok], gt_tn[nng][nok])))
                        if nok.any()
                        else None
                    )
                    r_p = float(np.median(ra[ta]))
                r3: dict[str, Any] = {
                    "key": f"{cn}__{agg}",
                    "toks": ge * ge + gw * gw,
                    "cond": ent["condition"],
                }
                r3["n_tgt"], r3["lt4"], r3["zero"] = (
                    ntok,
                    float(ntok < 4),
                    float(ntok == 0),
                )
                r3["g2t_p50"], r3["g2t_p90"], r3["t2g_p50"] = (
                    float(np.median(g2t)),
                    float(np.quantile(g2t, 0.9)),
                    t2g_p,
                )
                r3["ch_p50"], r3["n_p50"], r3["rho_p50"] = ch_p, n_p, r_p
                r3["cov_t"] = float(
                    (ce[tge].sum() + cw[tgw].sum()) / max(tge.sum() + tgw.sum(), 1)
                )
                r3["cov_w"] = float(ce[wse].mean())
                h3.append(r3)
        if (i_s + 1) % 10 == 0:
            print(
                f"[h1-h3] {i_s + 1}/{len(entries)} scenes (cv_hw={cv_hw})", flush=True
            )

    modes = {}
    for k in sorted({r["key"] for r in h1}):
        sa = [r for r in h1 if r["key"] == k]
        d0 = {r["pk"]: r for r in sa if r["cond"] == "ms3_single_cube_dz0"}
        d15 = {r["pk"]: r for r in sa if r["cond"] == "ms3_single_cube_dz15"}
        pks = [
            p
            for p in sorted(set(d0) & set(d15))
            if "tgt_pc" in d0[p] and "tgt_pc" in d15[p]
        ]
        pdz = [(d15[p]["tgt_pc"][2] - d0[p]["tgt_pc"][2]) * 1000 for p in pks]
        gdz = [(d15[p]["tgt_gc"][2] - d0[p]["tgt_gc"][2]) * 1000 for p in pks]
        dzb = [a - b for a, b in zip(pdz, gdz)]
        fl = {}
        for sk in ("libero_spatial", "libero_object"):
            ma = {r["pk"]: r for r in sa if r["cond"] == f"{sk}_d18_aligned"}
            mb = {r["pk"]: r for r in sa if r["cond"] == f"{sk}_native"}
            sh = [
                float(np.linalg.norm(mb[p]["tgt_pc"] - ma[p]["tgt_pc"]) * 1000)
                for p in sorted(set(ma) & set(mb))
                if "tgt_pc" in ma[p] and "tgt_pc" in mb[p]
            ]
            fl[sk] = {"p50_mm": _st(sh, 0.5), "mean_mm": _st(sh)}
        dz_d = {"n": len(pdz), "gt_mean_mm": _st(gdz), "pred_mean_mm": _st(pdz)}
        dz_d["pred_std_mm"] = round(float(np.std(pdz)), 2) if pdz else None
        dz_d["bias_mm"], dz_d["mae_mm"] = _st(dzb), _st([abs(x) for x in dzb])
        modes[k] = {
            "overall": {
                **_agg(sa, M1, N1),
                "tgt_c_mean": _st([r.get("tgt_c") for r in sa]),
            },
            "dz15_shift": dz_d,
            "flip_180": fl,
            "by_condition": {
                c: _agg([r for r in sa if r["cond"] == c], M1, N1) for c in CONDITIONS
            },
        }
    ck2 = [k for k in cov[0] if k != "cond"]
    lat_s = {
        k: {
            "mean": _st([x[k] for x in lats]),
            "p50": _st([x[k] for x in lats], 0.5),
            "p95": _st([x[k] for x in lats], 0.95),
        }
        for k in lats[0]
    }
    h3_c = {
        k: {
            "total_tokens": next(r["toks"] for r in h3 if r["key"] == k),
            "overall": _h3g([r for r in h3 if r["key"] == k]),
            "by_condition": {
                c: _h3g([r for r in h3 if r["key"] == k and r["cond"] == c])
                for c in CONDITIONS
            },
        }
        for k in sorted({r["key"] for r in h3})
    }
    box_s = {
        "overall": {k: _st([r[k] for r in cov]) for k in ck2},
        "by_condition": {
            c: {k: _st([r[k] for r in cov if r["cond"] == c]) for k in ck2}
            for c in CONDITIONS
        },
    }
    gt_s = {
        v: _agg(rs, "tgt_p50 tgt_p75 ws_p50 ws_p75", "tgt_w15 ws_w15")
        for v, rs in gt_fd_r.items()
    }
    summary = {
        "num_scenes": len(entries),
        "cv_hw": list(cv_hw),
        "h1_plane_sweep": {"modes": modes, "latency_ms": lat_s},
        "h1_gt_fd_vs_pca": gt_s,
        "h3_patch_tokens": {"configs": h3_c, "box32_coverage": box_s},
    }
    _save_json(out_json, summary)
    print(f"[h1-h3] saved -> {out_json}", flush=True)
    return summary


def main() -> int:
    """CLI entrypoint for H1 & H3 probes."""
    ap = argparse.ArgumentParser(description="H1 & H3 unbounded pointmap/token probes")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT / "summary.json")
    ap.add_argument("--cv-hw", type=int, nargs=2, default=(90, 160))
    ns = ap.parse_args()
    run_probe(ns.pack_dir, ns.model_dir, ns.out_json, tuple(ns.cv_hw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
