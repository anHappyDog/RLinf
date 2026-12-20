#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clean variable-horizon anti-cheat Stage 1 evaluator (gtB, tracked_fk, cmd_direct, Paired CF)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.data import (  # noqa: E402
    HIDDEN_PHYSICS_PAIR_KINDS,
    PairedCFDataset,
    Stage1Dataset,
    collate_stage1,
    extract_window,
    prepare_gpu_batch,
    strip_supervision_keys,
)
from rlinf.models.embodiment.dynamics3d.fk import online_tracked_fk  # noqa: E402
from rlinf.models.embodiment.dynamics3d.model import (  # noqa: E402
    Stage1Config,
    Stage1Dynamics,
)


def _select_bnd(
    gb: dict[str, Any], mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if mode == "gt_future_boundary":
        return (
            gb["ee_pts_obs_future"],
            gb["ee_normals_obs_future"],
            gb["ee_radii_obs_future"],
            gb["ee_valid_obs_future"],
        )
    if mode == "tracked_fk":
        p_tr = online_tracked_fk(
            gb["ee_pts_hist"], gb["ee_pts_cmd_hist"], gb["ee_pts_cmd_future"]
        )
        return (
            p_tr,
            gb["ee_normals_cmd_future"],
            gb["ee_radii_cmd_future"],
            gb["ee_valid_cmd_future"],
        )
    if mode == "cmd_direct":
        return (
            gb["ee_pts_cmd_future"],
            gb["ee_normals_cmd_future"],
            gb["ee_radii_cmd_future"],
            gb["ee_valid_cmd_future"],
        )
    raise ValueError(f"Unknown boundary mode: {mode!r}")


def _compute_strain_pct(
    q_pts: torch.Tensor,
    pred_disp: torch.Tensor,
    obj_id: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[float, int]:
    same = (obj_id[:, :, None] == obj_id[:, None, :]) & (obj_id[:, :, None] >= 1)
    nq = q_pts.shape[1]
    triu = torch.triu(
        torch.ones((nq, nq), device=q_pts.device, dtype=torch.bool), diagonal=1
    )
    d0 = (q_pts[:, :, None, :] - q_pts[:, None, :, :]).norm(dim=-1)
    pm = same & triu.unsqueeze(0) & (d0 > 1e-3) & valid[:, :, None] & valid[:, None, :]
    if not pm.any():
        return 0.0, 0
    pf = (q_pts[:, :, None, :] + pred_disp).permute(0, 2, 1, 3)
    dp = (pf[:, :, :, None, :] - pf[:, :, None, :, :]).norm(dim=-1)
    rel = ((dp - d0[:, None, :, :]).abs() / d0[:, None, :, :].clamp_min(1e-3)) * 100.0
    m = pm[:, None, :, :].expand_as(rel)
    return float(rel[m].sum().item()), int(m.sum().item())


def _cluster_boot_ratio_ci(
    ep_num: dict[int, float],
    ep_den: dict[int, float],
    ep_b1: dict[int, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[list[float], list[float], int]:
    ep_ids = sorted(k for k, v in ep_den.items() if v > 0.0)
    n_ep = len(ep_ids)
    if n_ep < 2:
        val = (
            sum(ep_num.values()) / max(sum(ep_den.values()), 1.0) if n_ep == 1 else 0.0
        )
        b1 = sum(ep_b1.values()) / max(sum(ep_den.values()), 1.0) if n_ep == 1 else 1.0
        nss = 1.0 - val / max(b1, 1e-6)
        return [round(val, 3), round(val, 3)], [round(nss, 4), round(nss, 4)], n_ep
    nums = np.asarray([ep_num[i] for i in ep_ids], dtype=np.float64)
    dens = np.asarray([ep_den[i] for i in ep_ids], dtype=np.float64)
    b1s = np.asarray([ep_b1[i] for i in ep_ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    d_sum = np.maximum(dens[idx].sum(axis=1), 1.0)
    mv_b = nums[idx].sum(axis=1) / d_sum
    b1_b = np.maximum(b1s[idx].sum(axis=1) / d_sum, 1e-6)
    nss_b = 1.0 - mv_b / b1_b
    mv_lo, mv_hi = np.percentile(mv_b, [2.5, 97.5])
    n_lo, n_hi = np.percentile(nss_b, [2.5, 97.5])
    return (
        [round(float(mv_lo), 3), round(float(mv_hi), 3)],
        [round(float(n_lo), 4), round(float(n_hi), 4)],
        n_ep,
    )


def _auroc_binary(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    p = np.asarray(pos_scores, dtype=np.float64)[:, None]
    n = np.asarray(neg_scores, dtype=np.float64)[None, :]
    return float(((p > n).astype(np.float64) + 0.5 * (p == n)).mean())


def _eval_split(
    model: Stage1Dynamics,
    data_dir: Path,
    split: str,
    horizon: int,
    deg: str,
    bmode: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    window_stride: int = 1,
    num_queries: int = 192,
) -> dict[str, Any]:
    ds: Any = Stage1Dataset(
        data_dir,
        split,
        hist_len=model.config.hist_len,
        horizon=horizon,
        stride_choices=(1,),
        training=False,
    )
    if window_stride > 1:
        ds = torch.utils.data.Subset(ds, range(0, len(ds), window_stride))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_stage1,
        pin_memory=(device.type == "cuda"),
    )

    def _new_acc() -> dict[str, Any]:
        return {
            "mv_epe": 0.0,
            "mv_b1": 0.0,
            "mv_cos": 0.0,
            "mv_n": 0.0,
            "st_epe": 0.0,
            "st_n": 0.0,
            "str_sum": 0.0,
            "str_n": 0.0,
            "ep_mv": defaultdict(float),
            "ep_b1": defaultdict(float),
            "ep_n": defaultdict(float),
        }

    by_cond: dict[int, dict[str, Any]] = defaultdict(_new_acc)
    by_sub: dict[str, dict[str, Any]] = defaultdict(_new_acc)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for bi, raw in enumerate(loader):
            cfg = model.config
            gb = prepare_gpu_batch(
                raw,
                device,
                degradation_mode=deg,
                training=False,
                num_queries=num_queries,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                rng_seed=bi,
            )
            bnd = _select_bnd(gb, bmode)
            clean = strip_supervision_keys(
                gb, keep_gt_boundary=(bmode == "gt_future_boundary")
            )
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = model.forward(clean, bnd_override=bnd, apply_bnd_noise=False)
            pred_w = out["pred_disp_world"].float()
            q_w = gb["query_pts_world"].float()
            gt_w = gb["query_pts_future_world"].float() - q_w[:, :, None, :]
            prev_d = gb["query_prev_delta_world"].float()
            h_idx = torch.arange(1, horizon + 1, device=device, dtype=torch.float32)[
                None, None, :, None
            ]
            b1_w = prev_d[:, :, None, :] * h_idx

            epe = (pred_w - gt_w).norm(dim=-1) * 1000.0
            b1_e = (b1_w - gt_w).norm(dim=-1) * 1000.0
            gt_n = gt_w.norm(dim=-1)
            cos = (pred_w * gt_w).sum(dim=-1) / (
                pred_w.norm(dim=-1).clamp_min(1e-6) * gt_n.clamp_min(1e-6)
            )

            qv = gb["query_valid"].bool()
            is_dyn = qv & (gb["query_obj_id"].long() >= 1)
            is_mv = is_dyn[:, :, None] & (gt_n > 0.005)
            is_st = is_dyn[:, :, None] & (gt_n <= 0.005)

            cmodes = gb["cond_mode"].tolist()
            subs = gb["submode"]
            ep_ids = raw["episode_idx"].tolist()
            for i in range(q_w.shape[0]):
                ssum, sn = _compute_strain_pct(
                    q_w[i : i + 1],
                    pred_w[i : i + 1],
                    gb["query_obj_id"][i : i + 1],
                    qv[i : i + 1],
                )
                ep_i = int(ep_ids[i])
                for bucket in (
                    by_cond[int(cmodes[i])],
                    by_sub[f"{subs[i]}_cm{int(cmodes[i])}"],
                ):
                    mv_i, st_i = is_mv[i], is_st[i]
                    if mv_i.any():
                        e_s = float(epe[i][mv_i].sum().item())
                        b_s = float(b1_e[i][mv_i].sum().item())
                        n_s = float(mv_i.sum().item())
                        bucket["mv_epe"] += e_s
                        bucket["mv_b1"] += b_s
                        bucket["mv_cos"] += float(cos[i][mv_i].sum().item())
                        bucket["mv_n"] += n_s
                        bucket["ep_mv"][ep_i] += e_s
                        bucket["ep_b1"][ep_i] += b_s
                        bucket["ep_n"][ep_i] += n_s
                    if st_i.any():
                        bucket["st_epe"] += float(epe[i][st_i].sum().item())
                        bucket["st_n"] += float(st_i.sum().item())
                    bucket["str_sum"] += ssum
                    bucket["str_n"] += float(sn)

    def _fmt(b: dict[str, Any]) -> dict[str, Any]:
        mv = b["mv_epe"] / max(b["mv_n"], 1.0)
        b1 = b["mv_b1"] / max(b["mv_n"], 1.0)
        mv_ci, nss_ci, n_ep = _cluster_boot_ratio_ci(b["ep_mv"], b["ep_n"], b["ep_b1"])
        return {
            "dyn_mv_epe_mm": round(mv, 3),
            "dyn_mv_epe_ci95": mv_ci,
            "b1_epe_mm": round(b1, 3),
            "nss_b1": round(1.0 - mv / max(b1, 1e-6), 4),
            "nss_b1_ci95": nss_ci,
            "dir_cos": round(b["mv_cos"] / max(b["mv_n"], 1.0), 4),
            "dyn_st_epe_mm": round(b["st_epe"] / max(b["st_n"], 1.0), 3),
            "strain_pct": round(b["str_sum"] / max(b["str_n"], 1.0), 3),
            "n_mv_pts": int(b["mv_n"]),
            "n_episodes": n_ep,
        }

    cmap = {0: "passive", 1: "observational", 2: "interventional"}
    return {
        "horizon": horizon,
        "degradation": deg,
        "boundary_mode": bmode,
        "window_stride": window_stride,
        "num_queries": num_queries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_cond_mode": {
            cmap.get(k, str(k)): _fmt(v) for k, v in sorted(by_cond.items())
        },
        "by_submode": {k: _fmt(v) for k, v in sorted(by_sub.items())},
    }


def _eval_hidden_locked_audit(
    model: Stage1Dynamics,
    ds: PairedCFDataset,
    horizon: int,
    device: torch.device,
    num_queries: int,
) -> dict[str, Any]:
    """Audit locked_vs_unlocked under identical cmd_direct: pre-contact ~0.50 (no leak), post-contact high."""
    pre_unlk, pre_lock, pre_diffs = [], [], []
    post_unlk, post_lock = [], []
    cfg = model.config
    hl = cfg.hist_len

    def _run_pair_window(
        ea: dict[str, Any], eb: dict[str, Any], t_i: int, seed: int
    ) -> tuple[float, float] | None:
        wa = extract_window(ea, t_i, hl, horizon, 1, False)
        wb = extract_window(eb, t_i, hl, horizon, 1, False)
        # Share identical world-space future command BEFORE per-arm local-frame centering.
        for k in (
            "ee_pts_cmd_future",
            "ee_normals_cmd_future",
            "ee_radii_cmd_future",
            "ee_valid_cmd_future",
        ):
            wb[k] = wa[k]

        scores: list[float] = []
        for w_arm in (wa, wb):
            gb = prepare_gpu_batch(
                collate_stage1([w_arm]),
                device,
                degradation_mode="clean",
                training=False,
                num_queries=num_queries,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                rng_seed=seed,
            )
            bnd = _select_bnd(gb, "cmd_direct")
            clean = strip_supervision_keys(gb, keep_gt_boundary=False)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                pred = model.forward(clean, bnd_override=bnd, apply_bnd_noise=False)[
                    "pred_disp_world"
                ].float()
            dyn = gb["query_valid"][0].bool() & (gb["query_obj_id"][0].long() >= 1)
            if not dyn.any():
                return None
            scores.append(float(pred[0][dyn].norm(dim=-1).mean().item() * 1000.0))
        return scores[0], scores[1]

    with torch.inference_mode():
        for pi, (pa, pb) in enumerate(ds.pairs):
            ea, eb = ds.load_episode(pa), ds.load_episode(pb)
            if str(ea.get("pair_kind", "")) != "locked_vs_unlocked":
                continue
            la, lb = (
                bool(ea.get("hidden_locked", False)),
                bool(eb.get("hidden_locked", False)),
            )
            if la == lb:
                continue
            if la:
                ea, eb = eb, ea  # ea = unlocked, eb = locked
            t_len = min(
                int(ea["depth_0p1mm"].shape[0]), int(eb["depth_0p1mm"].shape[0])
            )
            t_lo, t_hi = hl - 1, t_len - 1 - horizon
            if t_hi < t_lo:
                continue
            ee_d = np.linalg.norm(
                eb["ee_pts_obs"][:t_len] - ea["ee_pts_obs"][:t_len], axis=-1
            ).max(axis=-1)
            ob_d = np.linalg.norm(
                eb["body_poses"][:t_len, :, :3] - ea["body_poses"][:t_len, :, :3],
                axis=-1,
            ).max(axis=-1)
            pre_ts = [
                t
                for t in range(t_lo, t_hi + 1)
                if ee_d[t - hl + 1 : t + 1].max() < 0.002
                and ob_d[t - hl + 1 : t + 1].max() < 0.002
            ]
            post_ts = [
                t
                for t in range(t_lo, t_hi + 1)
                if max(ee_d[t - hl + 1 : t + 1].max(), ob_d[t - hl + 1 : t + 1].max())
                >= 0.005
            ]
            if pre_ts:
                res = _run_pair_window(ea, eb, pre_ts[0], seed=pi * 2)
                if res is not None:
                    pre_unlk.append(res[0])
                    pre_lock.append(res[1])
                    pre_diffs.append(abs(res[0] - res[1]))
            if post_ts:
                res = _run_pair_window(ea, eb, post_ts[-1], seed=pi * 2 + 1)
                if res is not None:
                    post_unlk.append(res[0])
                    post_lock.append(res[1])
    return {
        "n_pre": len(pre_unlk),
        "pre_contact_auroc": round(_auroc_binary(pre_unlk, pre_lock), 4),
        "pre_contact_mean_abs_diff_mm": round(float(np.mean(pre_diffs)), 4)
        if pre_diffs
        else 0.0,
        "n_post": len(post_unlk),
        "post_contact_auroc": round(_auroc_binary(post_unlk, post_lock), 4),
        "post_unlocked_mean_mm": round(float(np.mean(post_unlk)), 2)
        if post_unlk
        else 0.0,
        "post_locked_mean_mm": round(float(np.mean(post_lock)), 2)
        if post_lock
        else 0.0,
    }


def _eval_paired_cf(
    model: Stage1Dynamics,
    data_dir: Path,
    split: str,
    horizon: int,
    bmode: str,
    device: torch.device,
    batch_size: int,
    num_queries: int = 192,
) -> dict[str, Any]:
    ds = PairedCFDataset(
        data_dir,
        split,
        hist_len=model.config.hist_len,
        horizon=horizon,
        stride_choices=(1,),
        training=False,
        action_only=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_stage1,
    )
    by_kind: dict[str, list[tuple[float, float, float, float, float, float]]] = (
        defaultdict(list)
    )

    with torch.inference_mode():
        for bi, raw in enumerate(loader):
            cfg = model.config
            gb = prepare_gpu_batch(
                raw,
                device,
                degradation_mode="clean",
                training=False,
                num_queries=num_queries,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                rng_seed=bi,
            )
            bb = gb["branch_b"]
            bnd_a = _select_bnd(gb, bmode)
            if bmode == "gt_future_boundary":
                bnd_b = (
                    bb["ee_pts_obs_future"],
                    bb["ee_normals_obs_future"],
                    bb["ee_radii_obs_future"],
                    bb["ee_valid_obs_future"],
                )
            elif bmode == "tracked_fk":
                pb = online_tracked_fk(
                    gb["ee_pts_hist"], gb["ee_pts_cmd_hist"], bb["ee_pts_cmd_future"]
                )
                bnd_b = (
                    pb,
                    bb["ee_normals_cmd_future"],
                    bb["ee_radii_cmd_future"],
                    bb["ee_valid_cmd_future"],
                )
            else:
                bnd_b = (
                    bb["ee_pts_cmd_future"],
                    bb["ee_normals_cmd_future"],
                    bb["ee_radii_cmd_future"],
                    bb["ee_valid_cmd_future"],
                )

            clean = strip_supervision_keys(
                gb, keep_gt_boundary=(bmode == "gt_future_boundary")
            )
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                sm = model.encode_scene(clean)
                pa = model.forward(
                    clean, scene_mem=sm, bnd_override=bnd_a, apply_bnd_noise=False
                )["pred_disp_world"].float()
                pb = model.forward(
                    clean, scene_mem=sm, bnd_override=bnd_b, apply_bnd_noise=False
                )["pred_disp_world"].float()

            q_w = gb["query_pts_world"].float()
            ga = gb["query_pts_future_world"].float() - q_w[:, :, None, :]
            gb_gt = bb["query_pts_future_world"].float() - q_w[:, :, None, :]
            dyn = gb["query_valid"].bool() & (gb["query_obj_id"].long() >= 1)

            for i, kind in enumerate(gb["pair_kind"]):
                if kind in HIDDEN_PHYSICS_PAIR_KINDS:
                    continue
                m = dyn[i]
                if not m.any():
                    continue
                d_gt = (gb_gt[i][m] - ga[i][m]).norm(dim=-1).mean().item() * 1000.0
                if d_gt < 5.0:
                    continue
                d_pr = (pb[i][m] - pa[i][m]).norm(dim=-1).mean().item() * 1000.0
                e_cf = ((pb[i][m] - pa[i][m]) - (gb_gt[i][m] - ga[i][m])).norm(
                    dim=-1
                ).mean().item() * 1000.0
                ea_t = (pa[i][m] - ga[i][m]).norm(dim=-1).mean().item() * 1000.0
                eb_t = (pb[i][m] - gb_gt[i][m]).norm(dim=-1).mean().item() * 1000.0
                ea_s = (pb[i][m] - ga[i][m]).norm(dim=-1).mean().item() * 1000.0
                eb_s = (pa[i][m] - gb_gt[i][m]).norm(dim=-1).mean().item() * 1000.0
                rank_ok = 0.5 * (float(ea_t < ea_s) + float(eb_t < eb_s))
                by_kind[kind].append(
                    (
                        e_cf,
                        rank_ok,
                        d_pr,
                        d_gt,
                        0.5 * (ea_t + eb_t),
                        0.5 * (ea_s + eb_s),
                    )
                )

    def _agg(
        rows: list[tuple[float, float, float, float, float, float]],
    ) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        arr = np.asarray(rows, dtype=np.float64)
        return {
            "n": len(rows),
            "e_cf_mm": round(float(arr[:, 0].mean()), 2),
            "rank_acc": round(float(arr[:, 1].mean()), 4),
            "pred_cf_norm_mm": round(float(arr[:, 2].mean()), 2),
            "gt_cf_effect_mm": round(float(arr[:, 3].mean()), 2),
            "r_cf_swap": round(
                float(arr[:, 5].mean() / max(arr[:, 4].mean(), 1e-6)), 3
            ),
        }

    all_rows = [r for rs in by_kind.values() for r in rs]
    res: dict[str, Any] = {
        "overall": _agg(all_rows),
        "by_pair_kind": {k: _agg(v) for k, v in sorted(by_kind.items())},
    }
    if bmode == "cmd_direct":
        res["hidden_locked_audit"] = _eval_hidden_locked_audit(
            model, ds, horizon, device, num_queries
        )
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Clean variable-horizon Stage 1 evaluator."
    )
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", type=str, required=True)
    ap.add_argument("--eval-horizons", type=str, default="4,8")
    ap.add_argument("--degradation-modes", type=str, default="clean")
    ap.add_argument(
        "--boundary-modes", type=str, default="gt_future_boundary,tracked_fk"
    )
    ap.add_argument("--paired-cf", action="store_true")
    ap.add_argument("--window-stride", type=int, default=1)
    ap.add_argument("--num-queries", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt.resolve(), map_location="cpu", weights_only=False)
    cfg = Stage1Config.from_dict(ckpt["config"])
    model = Stage1Dynamics(cfg).to(device).eval()
    sd = ckpt.get("ema_state_dict") or ckpt["model"]
    model.load_state_dict(sd, strict=True)

    out: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "data_dir": str(args.data_dir),
        "split": args.split,
        "window_stride": args.window_stride,
        "num_queries": args.num_queries,
        "runs": {},
    }
    for h in [int(x) for x in args.eval_horizons.split(",") if x.strip()]:
        for bm in [x.strip() for x in args.boundary_modes.split(",") if x.strip()]:
            if args.paired_cf:
                key = f"H{h}__{bm}__paired_cf"
                out["runs"][key] = _eval_paired_cf(
                    model,
                    args.data_dir,
                    args.split,
                    h,
                    bm,
                    device,
                    args.batch_size,
                    num_queries=args.num_queries,
                )
                print(f"[eval_stage1] {key}: {out['runs'][key]['overall']}", flush=True)
            else:
                for deg in [
                    x.strip() for x in args.degradation_modes.split(",") if x.strip()
                ]:
                    key = f"H{h}__{deg}__{bm}"
                    out["runs"][key] = _eval_split(
                        model,
                        args.data_dir,
                        args.split,
                        h,
                        deg,
                        bm,
                        device,
                        args.batch_size,
                        args.num_workers,
                        window_stride=args.window_stride,
                        num_queries=args.num_queries,
                    )
                    print(
                        f"[eval_stage1] {key}: {out['runs'][key]['by_cond_mode']}",
                        flush=True,
                    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
