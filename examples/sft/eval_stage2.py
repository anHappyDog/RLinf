#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clean Stage 2 cloned-state tournament evaluator using pure Stage 1 + OnlineTrackedFK."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.fk import (  # noqa: E402
    GoalConstraint,
    online_tracked_fk,
    score_candidates_3d,
)
from rlinf.models.embodiment.dynamics3d.model import (  # noqa: E402
    Stage1Config,
    Stage1Dynamics,
)
from rlinf.models.embodiment.dynamics3d.ops import (  # noqa: E402
    apply_depth_degradation,
    build_coarse_grid,
    compute_depth_normals,
    morton3d_voxelize,
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.schema import (  # noqa: E402
    DEPTH_SCALE_M,
    DT_S,
    SEG_AGENT,
    SEG_IGNORE,
)


def _avg_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks, sa, i = np.empty(len(a), dtype=np.float64), a[order], 0
    while i < len(sa):
        j = i + 1
        while j < len(sa) and sa[j] == sa[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def _boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    if len(vals) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _to_t(z: Any, k: str, dev: torch.device, dt: Any = np.float32) -> torch.Tensor:
    return torch.from_numpy(z[k].astype(dt)).unsqueeze(0).to(dev)


def _build_scene(
    z: Any,
    goal: GoalConstraint,
    cfg: Stage1Config,
    dev: torch.device,
    deg: str,
    seed: int,
    nq: int = 128,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Build leak-free Stage 1 scene batch (binary agent mask ONLY, zero seg_id >= 2)."""
    gen = torch.Generator(device=dev).manual_seed(int(seed) & 0x7FFFFFFF)
    depth_m = _to_t(z, "depth_hist", dev) * DEPTH_SCALE_M
    seg, cam_k, c2w = (
        _to_t(z, "seg_hist", dev, np.int64),
        _to_t(z, "cam_K", dev),
        _to_t(z, "cam2world_hist", dev),
    )
    l_len = depth_m.shape[1]
    pts_w, vd = unproject_depth_batch(
        apply_depth_degradation(depth_m, deg, generator=gen), cam_k, c2w
    )
    nrm_w = compute_depth_normals(pts_w, vd)
    sv = vd & (seg != SEG_AGENT) & (seg != SEG_IGNORE)
    ee_p, ee_n, ee_r = (
        _to_t(z, "ee_pts_hist", dev),
        _to_t(z, "ee_normals_hist", dev),
        _to_t(z, "ee_radii_hist", dev),
    )
    ctr = ee_p[:, -1].mean(dim=1)
    orig = torch.stack((ctr[:, 0], ctr[:, 1], torch.zeros_like(ctr[:, 2])), dim=-1)
    p_sub = (pts_w - orig[:, None, None, None, None, :])[:, :, :, ::2, ::2].reshape(
        1, -1, 3
    )
    n_sub = nrm_w[:, :, :, ::2, ::2].reshape(1, -1, 3)
    v_sub = sv[:, :, :, ::2, ::2].reshape(1, -1)
    f_idx = (
        torch.arange(l_len, device=dev)
        .repeat_interleave(p_sub.shape[1] // l_len)
        .unsqueeze(0)
    )
    vp, vf, vv = morton3d_voxelize(
        p_sub,
        n_sub,
        v_sub,
        f_idx,
        z_center=ctr[:, 2].clamp(-0.50, 0.80),
        hist_len=l_len,
        voxel_size=cfg.fine_voxel_size,
        max_voxels=cfg.max_fine_voxels,
        core_half=cfg.fine_core_half,
    )
    cg = build_coarse_grid(
        p_sub,
        v_sub,
        f_idx,
        hist_len=l_len,
        grid_size=cfg.coarse_grid_size,
        half=cfg.coarse_half,
    )
    pc, nc, vc = (
        pts_w[:, -1].reshape(1, -1, 3),
        nrm_w[:, -1].reshape(1, -1, 3),
        sv[:, -1].reshape(1, -1),
    )
    anc = torch.as_tensor(goal.anchor_world, device=dev, dtype=torch.float32)
    da, abv = (
        (pc - anc[None, None]).norm(dim=-1),
        vc & (pc[..., 2] > float(z["table_z"]) + 0.008),
    )
    ur, nl = torch.rand(vc.shape, device=dev, generator=gen), int(round(nq * 0.75))
    ls = torch.where(
        abv & (da <= 2.5 * goal.anchor_radius_m),
        3.0 - da + 0.01 * ur,
        torch.where(abv, 1.0 - da + 0.01 * ur, ur - 10.0),
    )
    bs = torch.where(vc, ur + 1.0, ur - 10.0)
    qi = torch.cat((ls.topk(nl, dim=1).indices, bs.topk(nq - nl, dim=1).indices), dim=1)
    q3 = qi.unsqueeze(-1).expand(-1, -1, 3)
    qw = pc.gather(1, q3)
    return {
        "voxel_pos": vp,
        "voxel_feat": vf,
        "voxel_valid": vv,
        "coarse_grid": cg,
        "query_pts": qw - orig[:, None, :],
        "query_normals": nc.gather(1, q3),
        "query_valid": vc.gather(1, qi),
        "query_pts_world": qw,
        "ee_pts_obs": ee_p[:, -1] - orig[:, None, :],
        "ee_normals_obs": ee_n[:, -1],
        "ee_radii_obs": ee_r[:, -1],
        "ee_valid_obs": torch.ones(ee_r[:, -1].shape, device=dev, dtype=torch.bool),
        "dt_s": torch.tensor([DT_S], device=dev, dtype=torch.float32),
        "frame_yaw": torch.zeros((1,), device=dev, dtype=torch.float32),
    }, orig


def _summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _c(k: str) -> np.ndarray:
        return np.asarray([r[k] for r in rows], dtype=np.float64)

    return {
        "n_scenes": len(rows),
        "oracle_at_k": round(float(_c("oracle").mean()), 4),
        "top1_success": round(float(_c("succ").mean()), 4),
        "top1_success_ci95": _boot_ci(_c("succ")),
        "mean_utility": round(float(_c("util").mean()), 4),
        "mean_utility_ci95": _boot_ci(_c("util")),
        "true_regret": round(float(_c("regret").mean()), 4),
        "true_regret_ci95": _boot_ci(_c("regret")),
        "spearman_rho": round(float(_c("rho").mean()), 4),
        "spearman_rho_ci95": _boot_ci(_c("rho")),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Clean Stage 2 tournament evaluator.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--degradation-mode", type=str, default="clean")
    ap.add_argument("--n-perm-seeds", type=int, default=10)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt.resolve(), map_location="cpu", weights_only=False)
    cfg = Stage1Config.from_dict(ckpt["config"])
    model = Stage1Dynamics(cfg).to(dev).eval()
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model"], strict=True)

    meta = json.loads((args.bank_dir / "bank_meta.json").read_text(encoding="utf-8"))
    arms = (
        "P0_default",
        "G0_geom",
        "S1_gtB",
        "S1_tracked_fk",
        "S1_cmd_direct",
        "S0_action",
        "Blindfold_scene",
    )
    recs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    rng_p, t0 = np.random.default_rng(2026), time.perf_counter()

    with torch.inference_mode():
        for si, fn in enumerate(meta["scene_files"]):
            with np.load(args.bank_dir / fn, allow_pickle=False) as z:
                task, thr, tz = (
                    str(z["task"]),
                    float(z["success_thresh"]),
                    float(z["table_z"]),
                )
                utils = z["utilities"].astype(np.float64)
                orc, goal = (
                    float(utils.max() >= thr),
                    GoalConstraint(**json.loads(str(z["goal_json"]))),
                )
                batch, orig = _build_scene(z, goal, cfg, dev, args.degradation_mode, si)
                eh_o, eh_c = (
                    _to_t(z, "ee_pts_hist", dev),
                    _to_t(z, "ee_pts_cmd_hist", dev),
                )
                c_obs = tuple(
                    _to_t(z, f"cand_ee_{x}_obs", dev)
                    for x in ("pts", "normals", "radii")
                )
                c_cmd = tuple(
                    _to_t(z, f"cand_ee_{x}_cmd", dev)
                    for x in ("pts", "normals", "radii")
                )

            c_tr = (online_tracked_fk(eh_o, eh_c, c_cmd[0]), c_cmd[1], c_cmd[2])
            c_val = torch.ones(c_obs[2].shape, device=dev, dtype=torch.bool)
            blind_b = {
                **batch,
                "voxel_feat": torch.zeros_like(batch["voxel_feat"]),
                "voxel_valid": torch.zeros_like(batch["voxel_valid"]),
                "coarse_grid": torch.zeros_like(batch["coarse_grid"]),
            }
            amp = torch.amp.autocast(
                dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            )
            with amp:
                sm, sm_bl = model.encode_scene(batch), model.encode_scene(blind_b)

            def _pred(
                mem: dict[str, torch.Tensor], c: tuple[torch.Tensor, ...]
            ) -> torch.Tensor:
                with amp:
                    return model.evaluate_candidates(
                        mem,
                        batch,
                        c[0] - orig[:, None, None, None, :],
                        c[1],
                        c[2],
                        c_val,
                    )["pred_disp_world"].float()

            def _ev(dw: torch.Tensor, cp: torch.Tensor) -> tuple[int, np.ndarray]:
                sc = score_candidates_3d(
                    batch["query_pts_world"],
                    batch["query_valid"],
                    dw,
                    cp,
                    goal,
                    ee_pts_cur_w=eh_o[:, -1],
                    table_z=tz,
                )
                return (
                    int(sc["selected_idx"][0].item()),
                    sc["E_total"][0].detach().cpu().numpy().astype(np.float64),
                )

            def _add(a: str, s: float, u: float, r: float, p: float) -> None:
                recs[a].append(
                    {
                        "task": task,
                        "oracle": orc,
                        "succ": s,
                        "util": u,
                        "regret": r,
                        "rho": p,
                    }
                )

            def _add_i(a: str, i: int, e: np.ndarray | None) -> None:
                u = float(utils[i])
                _add(
                    a,
                    float(u >= thr),
                    u,
                    float(utils.max() - u),
                    _spearman_1d(-e, utils) if e is not None else 0.0,
                )

            _add_i("P0_default", 0, None)
            d_gt, d_tr, d_cd, d_bl = (
                _pred(sm, c_obs),
                _pred(sm, c_tr),
                _pred(sm, c_cmd),
                _pred(sm_bl, c_tr),
            )
            _add_i("G0_geom", *_ev(torch.zeros_like(d_tr), c_tr[0]))
            _add_i("S1_gtB", *_ev(d_gt, c_obs[0]))
            _add_i("S1_tracked_fk", *_ev(d_tr, c_tr[0]))
            _add_i("S1_cmd_direct", *_ev(d_cd, c_cmd[0]))
            _add_i("Blindfold_scene", *_ev(d_bl, c_tr[0]))

            # S0_action: permute Stage 1 predicted motion across candidates holding E_app/E_feas fixed.
            ps = []
            for _ in range(args.n_perm_seeds):
                ip, ep = _ev(
                    d_tr[:, torch.from_numpy(rng_p.permutation(len(utils))).to(dev)],
                    c_tr[0],
                )
                up = float(utils[ip])
                ps.append(
                    (
                        float(up >= thr),
                        up,
                        float(utils.max() - up),
                        _spearman_1d(-ep, utils),
                    )
                )
            _add("S0_action", *[float(np.mean(c)) for c in zip(*ps)])

    tasks = sorted({r["task"] for r in recs["P0_default"]})
    dm = np.asarray(
        [
            a["succ"] - b["succ"]
            for a, b in zip(recs["S1_tracked_fk"], recs["S0_action"])
        ],
        dtype=np.float64,
    )
    out = {
        "ckpt": str(args.ckpt),
        "bank_dir": str(args.bank_dir),
        "degradation_mode": args.degradation_mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "overall": {a: _summarize_arm(recs[a]) for a in arms},
        "by_task": {
            t: {a: _summarize_arm([r for r in recs[a] if r["task"] == t]) for a in arms}
            for t in tasks
        },
        "delta_mapping_tracked_vs_S0": {
            "mean": round(float(dm.mean()), 4),
            "ci95": _boot_ci(dm),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[eval_stage2] {out['elapsed_s']}s | "
        + " ".join(f"{a}={out['overall'][a]['top1_success']:.3f}" for a in arms)
        + f" | d_map={out['delta_mapping_tracked_vs_S0']['mean']:+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
