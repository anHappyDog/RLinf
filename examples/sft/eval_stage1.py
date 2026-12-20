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
    PairedCFDataset,
    Stage1Dataset,
    collate_stage1,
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

    def _new_acc() -> dict[str, float]:
        return {
            "mv_epe": 0.0,
            "mv_b1": 0.0,
            "mv_cos": 0.0,
            "mv_n": 0.0,
            "st_epe": 0.0,
            "st_n": 0.0,
            "str_sum": 0.0,
            "str_n": 0.0,
        }

    by_cond: dict[int, dict[str, float]] = defaultdict(_new_acc)
    by_sub: dict[str, dict[str, float]] = defaultdict(_new_acc)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for bi, raw in enumerate(loader):
            cfg = model.config
            gb = prepare_gpu_batch(
                raw,
                device,
                degradation_mode=deg,
                training=False,
                num_queries=128,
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
            for i in range(q_w.shape[0]):
                ssum, sn = _compute_strain_pct(
                    q_w[i : i + 1],
                    pred_w[i : i + 1],
                    gb["query_obj_id"][i : i + 1],
                    qv[i : i + 1],
                )
                for bucket in (
                    by_cond[int(cmodes[i])],
                    by_sub[f"{subs[i]}_cm{int(cmodes[i])}"],
                ):
                    mv_i, st_i = is_mv[i], is_st[i]
                    if mv_i.any():
                        bucket["mv_epe"] += float(epe[i][mv_i].sum().item())
                        bucket["mv_b1"] += float(b1_e[i][mv_i].sum().item())
                        bucket["mv_cos"] += float(cos[i][mv_i].sum().item())
                        bucket["mv_n"] += float(mv_i.sum().item())
                    if st_i.any():
                        bucket["st_epe"] += float(epe[i][st_i].sum().item())
                        bucket["st_n"] += float(st_i.sum().item())
                    bucket["str_sum"] += ssum
                    bucket["str_n"] += float(sn)

    def _fmt(b: dict[str, float]) -> dict[str, float]:
        mv = b["mv_epe"] / max(b["mv_n"], 1.0)
        b1 = b["mv_b1"] / max(b["mv_n"], 1.0)
        return {
            "dyn_mv_epe_mm": round(mv, 3),
            "b1_epe_mm": round(b1, 3),
            "nss_b1": round(1.0 - mv / max(b1, 1e-6), 4),
            "dir_cos": round(b["mv_cos"] / max(b["mv_n"], 1.0), 4),
            "dyn_st_epe_mm": round(b["st_epe"] / max(b["st_n"], 1.0), 3),
            "strain_pct": round(b["str_sum"] / max(b["str_n"], 1.0), 3),
            "n_mv_pts": int(b["mv_n"]),
        }

    cmap = {0: "passive", 1: "observational", 2: "interventional"}
    return {
        "horizon": horizon,
        "degradation": deg,
        "boundary_mode": bmode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_cond_mode": {
            cmap.get(k, str(k)): _fmt(v) for k, v in sorted(by_cond.items())
        },
        "by_submode": {k: _fmt(v) for k, v in sorted(by_sub.items())},
    }


def _eval_paired_cf(
    model: Stage1Dynamics,
    data_dir: Path,
    split: str,
    horizon: int,
    bmode: str,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    ds = PairedCFDataset(
        data_dir,
        split,
        hist_len=model.config.hist_len,
        horizon=horizon,
        stride_choices=(1,),
        training=False,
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
                num_queries=128,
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
                if kind in ("locked_vs_unlocked", "lift_vs_slip"):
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
    return {
        "overall": _agg(all_rows),
        "by_pair_kind": {k: _agg(v) for k, v in sorted(by_kind.items())},
    }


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
        "runs": {},
    }
    for h in [int(x) for x in args.eval_horizons.split(",") if x.strip()]:
        for bm in [x.strip() for x in args.boundary_modes.split(",") if x.strip()]:
            if args.paired_cf:
                key = f"H{h}__{bm}__paired_cf"
                out["runs"][key] = _eval_paired_cf(
                    model, args.data_dir, args.split, h, bm, device, args.batch_size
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
                    )
                    print(
                        f"[eval_stage1] {key}: {out['runs'][key]['by_cond_mode']}",
                        flush=True,
                    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
