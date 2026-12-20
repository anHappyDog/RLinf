#!/usr/bin/env python3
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

"""Non-bypassable End-to-End Physical Closure Data Gate for Stage 1 V2 datasets."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2.asset_geometry import (  # noqa: E402
    AssetGeometry,
    sample_balanced_surface_points,
    scene_sdf_and_grad,
)
from rlinf.models.embodiment.dynamics3d.v2.gpu_ops import (  # noqa: E402
    apply_window_degradation_gpu,
    morton3d_sort_voxels,
    projective_voxel_visibility_gpu,
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.v2.metrics_v2 import (  # noqa: E402
    SplitMetricsTrackerV2,
    compute_baselines_v2,
    compute_counterfactual_metrics_v2,
)


def _resolve_device(gpu_id: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        vis = [int(x.strip()) for x in cvd.split(",") if x.strip()]
        if gpu_id in vis:
            return torch.device(f"cuda:{vis.index(gpu_id)}")
        return torch.device("cuda:0")
    return torch.device(f"cuda:{gpu_id}")


def _load_manifest_and_contract(
    dataset_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    contract_p = dataset_dir / "DATASET_CONTRACT.json"
    contract = (
        json.loads(contract_p.read_text(encoding="utf-8"))
        if contract_p.is_file()
        else {}
    )
    return manifest, contract


def _select_episode_paths(manifest: dict[str, Any], max_eps: int) -> list[str]:
    """Select up to ``max_eps`` episode paths stratified across all manifest splits."""
    splits: dict[str, list[str]] = manifest.get("splits", {})
    non_empty = [(s, list(paths)) for s, paths in sorted(splits.items()) if paths]
    if not non_empty:
        return []
    total = sum(len(p) for _, p in non_empty)
    if max_eps <= 0 or total <= max_eps:
        return [p for _, paths in non_empty for p in paths]

    # Reserve paired episodes in pairs when slicing val_paired_intervention.
    selected: list[str] = []
    remaining = max_eps
    for idx, (sname, paths) in enumerate(non_empty):
        splits_left = len(non_empty) - idx
        quota = max(1, remaining // splits_left)
        if sname == "val_paired_intervention" and quota % 2 == 1 and quota > 1:
            quota -= 1
        take = min(len(paths), quota)
        if take == len(paths):
            chosen = paths
        elif sname == "val_paired_intervention":
            n_pairs = take // 2
            step = max(1, (len(paths) // 2) // max(n_pairs, 1))
            chosen = []
            for p_i in range(0, len(paths) // 2, step):
                if len(chosen) >= 2 * n_pairs:
                    break
                chosen.extend(paths[2 * p_i : 2 * p_i + 2])
        else:
            inds = np.linspace(0, len(paths) - 1, take, dtype=np.int64)
            chosen = [paths[int(i)] for i in inds]
        selected.extend(chosen)
        remaining -= len(chosen)
    return selected


def _build_compound_geometry(
    prim_geoms: list[dict[str, Any]], cache_dir: Path
) -> AssetGeometry:
    geoms_xml = []
    for i, g in enumerate(prim_geoms):
        gtype = str(g["type"])
        pos = " ".join(f"{float(x):.6g}" for x in g.get("pos", (0.0, 0.0, 0.0)))
        sz = " ".join(f"{float(x):.6g}" for x in g["size"])
        geoms_xml.append(
            f'<geom name="g{i}" type="{gtype}" pos="{pos}" size="{sz}" '
            f'contype="1" conaffinity="1"/>'
        )
    xml = f'<mujoco><worldbody><body name="b">{"".join(geoms_xml)}</body></worldbody></mujoco>'
    m = mujoco.MjModel.from_xml_string(xml)
    return AssetGeometry.from_mujoco_body(m, "b", cache_dir=cache_dir)


def _load_episode_geometries(
    kind: str,
    ep: dict[str, np.ndarray],
    contract: dict[str, Any],
    geom_cache: dict[Any, AssetGeometry],
    sdf_cache_dir: Path,
) -> list[AssetGeometry]:
    geoms: list[AssetGeometry] = []
    if kind == "mujoco":
        records = json.loads(str(ep["body_assets_json"]))
        for rec in records:
            sk = rec["source_kind"]
            if sk == "d13_xml":
                key = (
                    "d13_xml",
                    str(rec["xml_path"]),
                    bool(rec["abs_scale"]),
                    round(float(rec["scale_mult"]), 6),
                )
                if key not in geom_cache:
                    geom_cache[key] = AssetGeometry.from_mujoco_xml(
                        rec["xml_path"],
                        geom_role="collision",
                        abs_scale=bool(rec["abs_scale"]),
                        scale_mult=float(rec["scale_mult"]),
                        cache_dir=sdf_cache_dir,
                    )
                geoms.append(geom_cache[key])
            elif sk == "primitive" and len(rec["prim_geoms"]) == 1:
                g = rec["prim_geoms"][0]
                key = (
                    "prim",
                    str(g["type"]),
                    tuple(round(float(x), 6) for x in g["size"]),
                )
                if key not in geom_cache:
                    geom_cache[key] = AssetGeometry.from_primitive(
                        g["type"],
                        g["size"],  # type: ignore[arg-type]
                    )
                geoms.append(geom_cache[key])
            else:
                key = ("compound", json.dumps(rec["prim_geoms"], sort_keys=True))
                if key not in geom_cache:
                    geom_cache[key] = _build_compound_geometry(
                        rec["prim_geoms"], sdf_cache_dir
                    )
                geoms.append(geom_cache[key])
        return geoms

    if kind == "sapien":
        he = ep["body_half_extents"]
        for oi in range(he.shape[0]):
            key = ("sapien_box", tuple(round(float(x), 6) for x in he[oi]))
            if key not in geom_cache:
                geom_cache[key] = AssetGeometry.from_primitive("box", he[oi])
            geoms.append(geom_cache[key])
        return geoms

    if kind == "dexycb":
        models_dir = Path(
            contract.get("models_dir") or (Path(contract["source_dataset"]) / "models")
        )
        for ref in ep["body_asset_refs"]:
            ref_s = str(ref)
            key = ("dexycb", ref_s)
            if key not in geom_cache:
                geom_cache[key] = AssetGeometry.from_mesh(
                    models_dir / ref_s / "textured_simple.obj",
                    cache_dir=sdf_cache_dir,
                )
            geoms.append(geom_cache[key])
        return geoms

    raise ValueError(f"Unknown dataset kind: {kind!r}")


def _sample_episode_frames(t_len: int) -> list[int]:
    if t_len <= 4:
        return list(range(t_len))
    return sorted({0, t_len // 3, (2 * t_len) // 3, t_len - 1})


def _gate1_sdf_closure(
    datasets: dict[str, tuple[Path, dict[str, Any], dict[str, Any], list[str]]],
    device: torch.device,
    geom_cache: dict[Any, AssetGeometry],
    sdf_cache_dir: Path,
) -> dict[str, Any]:
    """Gate 1: Depth -> gpu_ops -> AssetGeometry object-pixel median |SDF| closure."""
    thresholds = {
        "mujoco": 2.0,
        "sapien": 2.0,
        "dexycb": 5.0,
        "ho3d": 5.0,
        "hoi4d": 5.0,
    }
    results: dict[str, Any] = {}
    all_ok = True
    rng = np.random.default_rng(101)

    for kind, (ds_dir, _, contract, paths) in datasets.items():
        if kind in ("ho3d", "hoi4d"):
            results[kind] = {
                "passed": True,
                "skipped": "no_cad_mesh_contract",
                "threshold_mm": thresholds[kind],
            }
            continue
        abs_errs: list[np.ndarray] = []
        check_paths = paths[: min(len(paths), 64)]
        for rel in check_paths:
            with np.load(ds_dir / rel) as npz:
                ep = {k: npz[k] for k in npz.files}
            t_len = int(ep["depth_0p1mm"].shape[0])
            ts = _sample_episode_frames(t_len)
            geoms = _load_episode_geometries(
                kind, ep, contract, geom_cache, sdf_cache_dir
            )

            d_t = torch.from_numpy(ep["depth_0p1mm"][ts].astype(np.int32)).to(
                device=device, dtype=torch.uint16
            )
            k_t = (
                torch.from_numpy(ep["cam_K"])
                .to(device=device)
                .unsqueeze(0)
                .expand(len(ts), -1, -1, -1)
                .contiguous()
            )
            c2w_t = torch.from_numpy(ep["cam2world"][ts]).to(device=device)
            seg_t = torch.from_numpy(ep["seg_id"][ts]).to(device=device)
            xyz_w, _, val_m = unproject_depth_batch(d_t, k_t, c2w_t, seg_id=seg_t)
            xyz_np = xyz_w.cpu().numpy()
            val_np = val_m.cpu().numpy()
            seg_np = ep["seg_id"][ts]

            for oi, geom in enumerate(geoms):
                sval = rs.obj_id_to_seg_id(oi + 1)
                for ti, t in enumerate(ts):
                    mask = val_np[ti] & (seg_np[ti] == sval)
                    pts = xyz_np[ti][mask]
                    if pts.shape[0] == 0:
                        continue
                    if pts.shape[0] > 1024:
                        pick = rng.choice(pts.shape[0], size=1024, replace=False)
                        pts = pts[pick]
                    pose = ep["body_poses"][t, oi]
                    rot = rs.quat_wxyz_to_rotmat(pose[3:7])
                    sdf, _ = geom.sdf_and_grad_world(pts, pose[:3], rot)
                    abs_errs.append(np.abs(sdf) * 1000.0)

        if not abs_errs:
            results[kind] = {
                "passed": False,
                "reason": "zero_object_pixels",
                "threshold_mm": thresholds[kind],
            }
            all_ok = False
            continue
        all_e = np.concatenate(abs_errs)
        med = float(np.median(all_e))
        p95 = float(np.percentile(all_e, 95))
        ok = med < thresholds[kind]
        results[kind] = {
            "passed": ok,
            "median_abs_sdf_mm": round(med, 4),
            "p95_abs_sdf_mm": round(p95, 4),
            "threshold_mm": thresholds[kind],
            "n_pixels": int(all_e.size),
            "n_episodes_checked": len(check_paths),
        }
        all_ok &= ok

    return {"passed": all_ok, "datasets": results}


def _episode_max_surface_disp_mm(
    ep: dict[str, np.ndarray],
    geoms: list[AssetGeometry],
    rng: np.random.Generator,
) -> float:
    """Max 3D displacement (mm) across tracked rigid bodies including rotation (hinges/topples)."""
    poses = ep["body_poses"]  # [T, M, 7]
    t_len, n_obj = poses.shape[:2]
    max_d_m = 0.0
    for oi in range(n_obj):
        p = poses[:, oi, :3].astype(np.float64)
        orig_d = float(np.linalg.norm(p - p[0:1], axis=-1).max())
        max_d_m = max(max_d_m, orig_d)
        if oi < len(geoms):
            lp, _ = geoms[oi].sample_surface_local(64, rng)
            if lp.shape[0] > 0:
                lp64 = lp.astype(np.float64)
                r0 = rs.quat_wxyz_to_rotmat(poses[0, oi, 3:7])
                w0 = lp64 @ r0.T + p[0][None, :]
                for t in range(1, t_len):
                    rt = rs.quat_wxyz_to_rotmat(poses[t, oi, 3:7])
                    wt = lp64 @ rt.T + p[t][None, :]
                    d_t = float(np.linalg.norm(wt - w0, axis=-1).max())
                    if d_t > max_d_m:
                        max_d_m = d_t
    return max_d_m * 1000.0


def _gate2_active_physics(
    mj_dir: Path,
    mj_paths: list[str],
    contract: dict[str, Any],
    geom_cache: dict[Any, AssetGeometry],
    sdf_cache_dir: Path,
) -> dict[str, Any]:
    """Gate 2: Active MuJoCo displacement >= 25 mm, null_hover contact == 0%, lift_vs_slip."""
    rng = np.random.default_rng(202)
    active_disps_by_fam: dict[str, list[float]] = defaultdict(list)
    active_disps_all: list[float] = []
    null_hover_contacts = 0
    null_hover_count = 0
    lift_pairs: dict[int, dict[int, dict[str, np.ndarray]]] = defaultdict(dict)

    for rel in mj_paths:
        with np.load(mj_dir / rel) as npz:
            ep = {k: npz[k] for k in npz.files}
        itype = int(ep["interaction_type"])
        subtype = str(ep["subtype"])
        locked = bool(ep["hidden_locked"])
        pkind = str(ep["pair_kind"])
        pid = int(ep["pair_id"])
        parm = int(ep["pair_arm"])

        if pkind == "lift_vs_slip" and pid >= 0:
            lift_pairs[pid][parm] = ep
        if "null_hover" in subtype:
            null_hover_count += 1
            if bool(ep["contact_ee"].any()):
                null_hover_contacts += 1
            continue
        if itype == rs.INTERACTION_PASSIVE_FREE or locked:
            continue
        if pkind == "lift_vs_slip" and parm == 1:
            continue

        geoms = _load_episode_geometries(
            "mujoco", ep, contract, geom_cache, sdf_cache_dir
        )
        disp_mm = _episode_max_surface_disp_mm(ep, geoms, rng)
        active_disps_all.append(disp_mm)
        active_disps_by_fam[rs.INTERACTION_NAMES[itype]].append(disp_mm)

    overall_med = float(np.median(active_disps_all)) if active_disps_all else 0.0
    per_fam_med = {
        fam: round(float(np.median(vals)), 3)
        for fam, vals in sorted(active_disps_by_fam.items())
    }
    disp_ok = bool(active_disps_all) and overall_med >= 25.0

    hover_rate = (
        float(null_hover_contacts) / float(null_hover_count)
        if null_hover_count > 0
        else -1.0
    )
    hover_ok = null_hover_count > 0 and null_hover_contacts == 0

    lift_a_dzs: list[float] = []
    slip_b_end_dzs: list[float] = []
    pair_both_ok = 0
    for pid, arms in sorted(lift_pairs.items()):
        if 0 not in arms or 1 not in arms:
            continue
        pa, pb = arms[0]["body_poses"], arms[1]["body_poses"]
        a_max_dz = float((pa[:, 0, 2] - pa[0, 0, 2]).max() * 1000.0)
        b_end_dz = float((pb[-1, 0, 2] - pb[0, 0, 2]) * 1000.0)
        lift_a_dzs.append(a_max_dz)
        slip_b_end_dzs.append(b_end_dz)
        if a_max_dz >= 40.0 and b_end_dz < 15.0:
            pair_both_ok += 1

    med_a = float(np.median(lift_a_dzs)) if lift_a_dzs else 0.0
    med_b = float(np.median(slip_b_end_dzs)) if slip_b_end_dzs else 999.0
    lift_ok = bool(lift_a_dzs) and (med_a >= 40.0) and (med_b < 15.0)

    return {
        "passed": bool(disp_ok and hover_ok and lift_ok),
        "active_disp": {
            "passed": disp_ok,
            "n_episodes": len(active_disps_all),
            "median_max_disp_mm": round(overall_med, 3),
            "threshold_mm": 25.0,
            "per_family_median_mm": per_fam_med,
        },
        "null_hover": {
            "passed": hover_ok,
            "n_episodes": null_hover_count,
            "contact_episodes": null_hover_contacts,
            "contact_rate": hover_rate,
        },
        "lift_vs_slip": {
            "passed": lift_ok,
            "n_pairs": len(lift_a_dzs),
            "arm_a_median_max_dz_mm": round(med_a, 3),
            "arm_b_median_end_dz_mm": round(med_b, 3),
            "pairs_meeting_both": pair_both_ok,
        },
    }


def _gate3_pre_contact_zero_leakage(
    mj_dir: Path,
    mj_paths: list[str],
    contract: dict[str, Any],
    geom_cache: dict[Any, AssetGeometry],
    sdf_cache_dir: Path,
) -> dict[str, Any]:
    """Gate 3: locked_vs_unlocked pre-contact pose/handle diff < 0.1 mm & depth diff < 0.5 mm."""
    rng = np.random.default_rng(303)
    pairs: dict[int, dict[int, dict[str, np.ndarray]]] = defaultdict(dict)
    for rel in mj_paths:
        with np.load(mj_dir / rel) as npz:
            if str(npz["pair_kind"]) != "locked_vs_unlocked":
                continue
            ep = {k: npz[k] for k in npz.files}
        pairs[int(ep["pair_id"])][int(ep["pair_arm"])] = ep

    max_pose_mm = 0.0
    max_depth_mm = 0.0
    checked_pairs = 0
    min_t_contact = 10**9
    bad_pairs: list[str] = []

    for pid, arms in sorted(pairs.items()):
        if 0 not in arms or 1 not in arms:
            continue
        ep_a, ep_b = arms[0], arms[1]
        c_any = ep_a["contact_ee"] | ep_b["contact_ee"]
        hits = np.flatnonzero(c_any)
        if hits.size == 0 or int(hits[0]) < 1:
            bad_pairs.append(f"pair_{pid}:no_pre_contact_or_no_contact")
            continue
        t_c = int(hits[0])
        min_t_contact = min(min_t_contact, t_c)
        checked_pairs += 1

        # Compare body origins, transformed body/handle surface points, and EE obs poses.
        pa, pb = ep_a["body_poses"][:t_c], ep_b["body_poses"][:t_c]
        orig_diff = float(
            np.linalg.norm(pa[..., :3] - pb[..., :3], axis=-1).max() * 1000.0
        )
        ee_diff = float(
            np.linalg.norm(
                ep_a["ee_pose_obs"][:t_c, :3] - ep_b["ee_pose_obs"][:t_c, :3], axis=-1
            ).max()
            * 1000.0
        )
        surf_diff = 0.0
        geoms = _load_episode_geometries(
            "mujoco", ep_a, contract, geom_cache, sdf_cache_dir
        )
        for oi, geom in enumerate(geoms):
            lp, _ = geom.sample_surface_local(64, rng)
            if lp.shape[0] == 0:
                continue
            lp64 = lp.astype(np.float64)
            for t in range(t_c):
                wa = lp64 @ rs.quat_wxyz_to_rotmat(pa[t, oi, 3:7]).T + pa[t, oi, :3]
                wb = lp64 @ rs.quat_wxyz_to_rotmat(pb[t, oi, 3:7]).T + pb[t, oi, :3]
                surf_diff = max(
                    surf_diff, float(np.linalg.norm(wa - wb, axis=-1).max() * 1000.0)
                )
        max_pose_mm = max(max_pose_mm, orig_diff, ee_diff, surf_diff)

        da = ep_a["depth_0p1mm"][:t_c].astype(np.float32) * (rs.DEPTH_SCALE_M * 1000.0)
        db = ep_b["depth_0p1mm"][:t_c].astype(np.float32) * (rs.DEPTH_SCALE_M * 1000.0)
        max_depth_mm = max(max_depth_mm, float(np.max(np.abs(da - db))))

    ok = (
        checked_pairs > 0
        and len(bad_pairs) == 0
        and max_pose_mm < 0.1
        and max_depth_mm < 0.5
    )
    return {
        "passed": ok,
        "n_pairs_checked": checked_pairs,
        "min_t_contact": None if checked_pairs == 0 else int(min_t_contact),
        "max_pose_handle_diff_mm": round(max_pose_mm, 6),
        "pose_threshold_mm": 0.1,
        "max_pixel_depth_diff_mm": round(max_depth_mm, 6),
        "depth_threshold_mm": 0.5,
        "bad_pairs": bad_pairs,
    }


def _check_forearm_poisoning_episode(
    ep: dict[str, np.ndarray], device: torch.device
) -> tuple[int, int, int, int]:
    """Return ``(motion_px, motion_denom, near_wrist_px, above_static_px)`` for real-obs NPZ."""
    d_m = (
        torch.from_numpy(ep["depth_0p1mm"].astype(np.int32)).to(
            device=device, dtype=torch.float32
        )
        * rs.DEPTH_SCALE_M
    )  # [T, V, H, W]
    seg_t = torch.from_numpy(ep["seg_id"]).to(device=device)
    cam_k = torch.from_numpy(ep["cam_K"]).to(device=device, dtype=torch.float32)
    c2w = torch.from_numpy(ep["cam2world"]).to(device=device, dtype=torch.float32)
    t_len, n_v, h, w = d_m.shape
    val = (d_m > 0.05) & (d_m < 2.5) & torch.isfinite(d_m)

    u = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)
    v = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1)
    fx = cam_k[:, 0, 0].clamp_min(1e-6).view(1, n_v, 1, 1)
    fy = cam_k[:, 1, 1].clamp_min(1e-6).view(1, n_v, 1, 1)
    cx = cam_k[:, 0, 2].view(1, n_v, 1, 1)
    cy = cam_k[:, 1, 2].view(1, n_v, 1, 1)
    pc = torch.stack(((u - cx) * d_m / fx, (v - cy) * d_m / fy, d_m), dim=-1)
    xyz_w = (
        torch.einsum("tvij,tvhwj->tvhwi", c2w[..., :3, :3], pc)
        + c2w[..., :3, 3][:, :, None, None, :]
    )

    st_above = (seg_t == rs.SEG_STATIC) & val & (xyz_w[..., 2] > 0.015)
    above_px = int(st_above.sum().item())
    near_wrist_px = 0
    if "ee_valid_obs" in ep and "ee_pose_obs" in ep and bool(ep["ee_valid_obs"].any()):
        ev = torch.from_numpy(ep["ee_valid_obs"]).to(device=device, dtype=torch.bool)
        wp = torch.from_numpy(ep["ee_pose_obs"][:, :3]).to(
            device=device, dtype=torch.float32
        )
        dist = (xyz_w - wp[:, None, None, None, :]).norm(dim=-1)
        near_wrist_px = int(
            (st_above & ev[:, None, None, None] & (dist <= 0.35)).sum().item()
        )

    motion_px, motion_denom = 0, 0
    if t_len > 1:
        is_static_cam = bool((c2w[1:] - c2w[:-1]).abs().max().item() < 1e-4)
        if is_static_cam:
            both = st_above[1:] & st_above[:-1]
            motion_denom = int(both.sum().item())
            motion_px = int((both & ((d_m[1:] - d_m[:-1]).abs() > 0.015)).sum().item())
        else:
            for t in range(t_len - 1):
                for vi in range(n_v):
                    m = st_above[t, vi]
                    if not bool(m.any().item()):
                        continue
                    pts = xyz_w[t, vi][m]
                    p_nxt = (pts - c2w[t + 1, vi, :3, 3]) @ c2w[t + 1, vi, :3, :3]
                    zn = p_nxt[:, 2]
                    un = torch.round(
                        cam_k[vi, 0, 0] * p_nxt[:, 0] / zn.clamp_min(1e-4)
                        + cam_k[vi, 0, 2]
                    ).long()
                    vn = torch.round(
                        cam_k[vi, 1, 1] * p_nxt[:, 1] / zn.clamp_min(1e-4)
                        + cam_k[vi, 1, 2]
                    ).long()
                    ib = (zn > 0.05) & (un >= 0) & (un < w) & (vn >= 0) & (vn < h)
                    if not bool(ib.any().item()):
                        continue
                    dn = d_m[t + 1, vi, vn[ib], un[ib]]
                    ok = (dn > 0.05) & (dn < 2.5)
                    motion_denom += int(ok.sum().item())
                    motion_px += int((ok & ((zn[ib] - dn).abs() > 0.015)).sum().item())
    return motion_px, motion_denom, near_wrist_px, above_px


def _gate4_cross_domain_contract(
    datasets: dict[str, tuple[Path, dict[str, Any], dict[str, Any], list[str]]],
    device: torch.device,
) -> dict[str, Any]:
    """Gate 4: 0 NaNs, views in {1,2,3}, SEG_IGNORE(255), is_real_obs & forearm check."""
    results: dict[str, Any] = {}
    all_ok = True

    for kind, (ds_dir, _, _, paths) in datasets.items():
        nan_or_inf = 0
        underground_wrist_pts = 0
        wrist_cam_min_z = float("inf")
        grip_min, grip_max = float("inf"), float("-inf")
        seg_oob = 0
        bad_view_eps = 0
        bad_real_obs_eps = 0
        neg_w_count = 0
        wrist_eps = 0
        real_obs_eps = 0
        fp_motion_px = 0
        fp_motion_denom = 0
        fp_wrist_px = 0
        fp_above_px = 0

        for rel in paths:
            with np.load(ds_dir / rel) as npz:
                ep = {k: npz[k] for k in npz.files}

            for v in ep.values():
                if np.issubdtype(v.dtype, np.floating):
                    nan_or_inf += int((~np.isfinite(v)).sum())

            n_v = int(ep["depth_0p1mm"].shape[1])
            if (
                n_v not in (1, 2, 3)
                or int(ep["seg_id"].shape[1]) != n_v
                or int(ep["cam_K"].shape[0]) != n_v
                or int(ep["cam2world"].shape[1]) != n_v
            ):
                bad_view_eps += 1

            is_real = False
            if "is_real_obs" in ep:
                ro = ep["is_real_obs"]
                if ro.ndim != 0 or ro.dtype != np.bool_:
                    bad_real_obs_eps += 1
                else:
                    is_real = bool(ro)

            g = ep["grip_obs"].astype(np.float64)
            grip_min = min(grip_min, float(g.min()))
            grip_max = max(grip_max, float(g.max()))

            m_obj = int(ep["body_poses"].shape[1])
            max_valid_seg = rs.SEG_OBJ_START + m_obj - 1
            seg = ep["seg_id"]
            valid_seg = (seg <= max_valid_seg) | (seg == rs.SEG_IGNORE)
            if seg.dtype != np.uint8 or not bool(valid_seg.all()):
                seg_oob += 1

            if is_real:
                real_obs_eps += 1
                m_px, m_den, w_px, a_px = _check_forearm_poisoning_episode(ep, device)
                fp_motion_px += m_px
                fp_motion_denom += m_den
                fp_wrist_px += w_px
                fp_above_px += a_px

            for qk in ("body_poses", "ee_pose_obs", "ee_pose_cmd"):
                if qk in ep:
                    neg_w_count += int((ep[qk][..., 3] < -1e-6).sum())

            wrist_v: int | None = None
            if kind == "mujoco" and bool(ep["ee_valid_obs"].any()):
                wrist_v = 2
            elif kind == "sapien" and ep["cam2world"].shape[1] >= 2:
                wrist_v = 1

            if wrist_v is not None:
                wrist_eps += 1
                cz = float(ep["cam2world"][:, wrist_v, 2, 3].min())
                wrist_cam_min_z = min(wrist_cam_min_z, cz)

                t_len = int(ep["depth_0p1mm"].shape[0])
                d_w = torch.from_numpy(
                    ep["depth_0p1mm"][:, wrist_v : wrist_v + 1].astype(np.int32)
                ).to(device=device, dtype=torch.uint16)
                k_w = (
                    torch.from_numpy(ep["cam_K"][wrist_v : wrist_v + 1])
                    .to(device=device)
                    .unsqueeze(0)
                    .expand(t_len, -1, -1, -1)
                    .contiguous()
                )
                c2w_w = torch.from_numpy(ep["cam2world"][:, wrist_v : wrist_v + 1]).to(
                    device=device
                )
                s_w = torch.from_numpy(ep["seg_id"][:, wrist_v : wrist_v + 1]).to(
                    device=device
                )
                xyz_w, _, val_w = unproject_depth_batch(d_w, k_w, c2w_w, seg_id=s_w)
                underground_wrist_pts += int(
                    (val_w & (xyz_w[..., 2] < -0.05)).sum().item()
                )

        fp_motion_ratio = fp_motion_px / max(fp_motion_denom, 1)
        fp_wrist_ratio = fp_wrist_px / max(fp_above_px, 1)
        forearm_ok = (real_obs_eps == 0) or (
            fp_motion_ratio < 0.01 and fp_wrist_ratio < 0.01
        )
        wrist_z_ok = (wrist_eps == 0) or (wrist_cam_min_z > 0.03)
        grip_ok = (grip_min >= -1e-6) and (grip_max <= 0.15 + 1e-6)
        ok = (
            nan_or_inf == 0
            and underground_wrist_pts == 0
            and wrist_z_ok
            and grip_ok
            and seg_oob == 0
            and bad_view_eps == 0
            and bad_real_obs_eps == 0
            and neg_w_count == 0
            and forearm_ok
        )
        results[kind] = {
            "passed": ok,
            "n_episodes": len(paths),
            "nan_or_inf_count": nan_or_inf,
            "underground_wrist_pts": underground_wrist_pts,
            "wrist_episodes": wrist_eps,
            "wrist_cam_min_z_m": None if wrist_eps == 0 else round(wrist_cam_min_z, 4),
            "grip_obs_range_m": [round(grip_min, 4), round(grip_max, 4)],
            "seg_id_oob_episodes": seg_oob,
            "bad_view_count_episodes": bad_view_eps,
            "bad_real_obs_flag_episodes": bad_real_obs_eps,
            "negative_quat_w_count": neg_w_count,
            "forearm_poisoning": {
                "passed": forearm_ok,
                "real_obs_episodes": real_obs_eps,
                "above_static_motion_ratio": round(fp_motion_ratio, 6),
                "above_static_near_wrist_ratio": round(fp_wrist_ratio, 6),
                "threshold_ratio": 0.01,
                "motion_px": fp_motion_px,
                "checked_px": fp_motion_denom,
                "near_wrist_px": fp_wrist_px,
            },
        }
        all_ok &= ok

    return {"passed": all_ok, "datasets": results}


def _gate5_gpu_degradation_and_morton(
    datasets: dict[str, tuple[Path, dict[str, Any], dict[str, Any], list[str]]],
    device: torch.device,
) -> dict[str, Any]:
    """Gate 5: GPU apply_window_degradation_gpu (d435 + world_only) + morton3d_sort_voxels."""
    results: dict[str, Any] = {}
    all_ok = True

    for kind, (ds_dir, _, _, paths) in datasets.items():
        b_paths = paths[: min(4, len(paths))]
        d_list, s_list, k_list, c2w_list, a_list, ctr_list = [], [], [], [], [], []
        win_l = 4
        for rel in b_paths:
            with np.load(ds_dir / rel) as npz:
                t_len = int(npz["depth_0p1mm"].shape[0])
                l_use = min(win_l, t_len)
                d_list.append(npz["depth_0p1mm"][:l_use].astype(np.int32))
                s_list.append(npz["seg_id"][:l_use])
                k_list.append(
                    np.broadcast_to(
                        npz["cam_K"][None], (l_use, *npz["cam_K"].shape)
                    ).copy()
                )
                c2w_list.append(npz["cam2world"][:l_use])
                if bool(npz["ee_valid_obs"][:l_use].any()):
                    a_list.append(npz["ee_pts_obs"][:l_use])
                else:
                    a_list.append(
                        np.broadcast_to(
                            npz["body_poses"][0:1, 0:1, :3], (l_use, rs.NUM_EE_PTS, 3)
                        ).copy()
                    )
                ctr_list.append(npz["body_poses"][l_use - 1, 0, :3].astype(np.float32))

        depth_b = torch.from_numpy(np.stack(d_list, axis=0)).to(
            device=device, dtype=torch.uint16
        )
        seg_b = torch.from_numpy(np.stack(s_list, axis=0)).to(device=device)
        cam_k_b = torch.from_numpy(np.stack(k_list, axis=0)).to(device=device)
        c2w_b = torch.from_numpy(np.stack(c2w_list, axis=0)).to(device=device)
        agent_b = torch.from_numpy(np.stack(a_list, axis=0)).to(device=device)
        ctr_b = torch.from_numpy(np.stack(ctr_list, axis=0)).to(device=device)

        xyz_w, _, val_w = unproject_depth_batch(depth_b, cam_k_b, c2w_b, seg_id=seg_b)
        mode_res: dict[str, Any] = {}
        ds_ok = True
        for mode_i, mode in enumerate(("d435", "world_only")):
            d_out, x_out, v_out = apply_window_degradation_gpu(
                depth_b,
                xyz_w,
                val_w,
                cam_k_b,
                c2w_b,
                agent_b,
                mode=mode,
                rng_seed=505 + mode_i,
            )
            nan_cnt = int((~torch.isfinite(x_out)).sum().item())
            z_out = d_out.to(dtype=torch.float32) * rs.DEPTH_SCALE_M
            phantom_cnt = int((v_out & (z_out < 0.05)).sum().item())

            pts_l = x_out[:, -1].reshape(len(b_paths), -1, 3) - ctr_b[:, None, :]
            val_l = v_out[:, -1].reshape(len(b_paths), -1)
            mv = morton3d_sort_voxels(
                pts_l, val_l, voxel_size=0.005, max_voxels=2048, core_half=0.20
            )
            morton_nans = sum(
                int((~torch.isfinite(t)).sum().item())
                for t in mv.values()
                if t.is_floating_point()
            )
            vox_cnts = mv["voxel_valid"].sum(dim=1).cpu().tolist()
            codes_ok = True
            for bi in range(len(b_paths)):
                vc = mv["morton_code"][bi, mv["voxel_valid"][bi]]
                if vc.numel() > 1 and bool((vc[1:] < vc[:-1]).any().item()):
                    codes_ok = False

            ok_m = (
                nan_cnt == 0
                and phantom_cnt == 0
                and morton_nans == 0
                and codes_ok
                and all(c > 0 for c in vox_cnts)
            )
            mode_res[mode] = {
                "passed": ok_m,
                "nan_count": nan_cnt,
                "lt_0p05m_phantoms": phantom_cnt,
                "morton_nans": morton_nans,
                "morton_sorted": codes_ok,
                "valid_voxels_per_item": vox_cnts,
            }
            ds_ok &= ok_m

        results[kind] = {"passed": ds_ok, "modes": mode_res}
        all_ok &= ds_ok

    return {"passed": all_ok, "datasets": results}


def _build_episode_query_trajectories(
    ep: dict[str, np.ndarray],
    geoms: list[AssetGeometry],
    t0: int,
    horizon: int,
    n_pts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample surface points on tracked bodies and propagate rigidly across ``horizon``."""
    samp = sample_balanced_surface_points(geoms, n_pts, rng)
    loc = samp["local_pts"].astype(np.float64)
    oids = samp["obj_id"].astype(np.int64)
    poses = ep["body_poses"]

    def _world_at(t: int) -> np.ndarray:
        out = np.zeros_like(loc)
        for oi in range(1, len(geoms) + 1):
            m = oids == oi
            if not np.any(m):
                continue
            p = poses[t, oi - 1]
            out[m] = loc[m] @ rs.quat_wxyz_to_rotmat(p[3:7]).T + p[:3]
        return out

    q0 = _world_at(t0)
    q_prev = _world_at(max(0, t0 - 1))
    q_fut = np.stack([_world_at(t0 + h) for h in range(1, horizon + 1)], axis=1)
    return (
        q0.astype(np.float32),
        (q0 - q_prev).astype(np.float32),
        q_fut.astype(np.float32),
        oids,
    )


def _gate6_metrics_v2_sanity(
    datasets: dict[str, tuple[Path, dict[str, Any], dict[str, Any], list[str]]],
    device: torch.device,
    geom_cache: dict[Any, AssetGeometry],
    sdf_cache_dir: Path,
) -> dict[str, Any]:
    """Gate 6: Oracle EPE/E_cf/strain==0 & obs_unknown_f1==1; zero-pred AUROC==0.50; DexYCB b_agent."""
    rng = np.random.default_rng(606)
    horizon = 8
    out: dict[str, Any] = {}
    all_ok = True

    # 1) Oracle + 2) Zero-predictor pre-contact AUROC on MuJoCo.
    if "mujoco" in datasets:
        mj_dir, _, contract, mj_paths = datasets["mujoco"]
        tracker_oracle = SplitMetricsTrackerV2("interventional")
        tracker_zero = SplitMetricsTrackerV2("interventional")

        paired_by_id: dict[int, dict[int, dict[str, np.ndarray]]] = defaultdict(dict)
        oracle_eps: list[dict[str, np.ndarray]] = []
        locked_eps: list[tuple[int, dict[str, np.ndarray]]] = []

        for eid, rel in enumerate(mj_paths):
            with np.load(mj_dir / rel) as npz:
                ep = {k: npz[k] for k in npz.files}
            if int(ep["cond_mode"]) == rs.COND_INTERVENTIONAL and len(oracle_eps) < 8:
                oracle_eps.append(ep)
            if int(ep["pair_id"]) >= 0:
                paired_by_id[int(ep["pair_id"])][int(ep["pair_arm"])] = ep
            if (
                int(ep["interaction_type"]) == rs.INTERACTION_ARTICULATED
                and int(ep["cond_mode"]) == rs.COND_INTERVENTIONAL
            ):
                locked_eps.append((eid, ep))

        # Oracle check on real interventional episodes with real SDF + projective observability.
        for ep in oracle_eps:
            t0 = 4
            geoms = _load_episode_geometries(
                "mujoco", ep, contract, geom_cache, sdf_cache_dir
            )
            q0, q_prev_d, q_fut, oids = _build_episode_query_trajectories(
                ep, geoms, t0, horizon, 128, rng
            )
            gt_disp = q_fut - q0[:, None, :]

            # Build physical + observability probes: surface points + occluded rear/interior points.
            n_probe = 128
            probe_pts = np.concatenate(
                [
                    q0[: n_probe // 2],
                    q0[: n_probe // 2] + np.array([0.0, 0.0, -0.025], np.float32),
                ],
                axis=0,
            )
            gt_sdf, _ = scene_sdf_and_grad(probe_pts, geoms, ep["body_poses"][t0])
            p_t = torch.from_numpy(probe_pts[None]).to(device=device)
            d_t = torch.from_numpy(ep["depth_0p1mm"][t0 : t0 + 1].astype(np.int32)).to(
                device=device, dtype=torch.uint16
            )
            k_t = torch.from_numpy(ep["cam_K"][None]).to(device=device)
            c2w_t = torch.from_numpy(ep["cam2world"][t0 : t0 + 1]).to(device=device)
            f_p, s_p, u_p = projective_voxel_visibility_gpu(p_t, d_t, k_t, c2w_t)
            gt_obs = torch.stack([f_p, s_p, u_p], dim=-1)
            gt_sdf_t = torch.from_numpy(gt_sdf.astype(np.float32)[None]).to(
                device=device
            )
            gt_phys = {"sdf": gt_sdf_t, "solid": gt_sdf_t <= 0.0}

            batch = {
                "cond_mode": torch.tensor([rs.COND_INTERVENTIONAL], device=device),
                "query_pts": torch.from_numpy(q0[None]).to(device=device),
                "query_pts_future": torch.from_numpy(q_fut[None]).to(device=device),
                "query_prev_delta": torch.from_numpy(q_prev_d[None]).to(device=device),
                "query_prev_valid": torch.ones(
                    (1, len(q0)), device=device, dtype=torch.bool
                ),
                "query_obj_id": torch.from_numpy(oids[None]).to(device=device),
                "query_link_id": torch.from_numpy(oids[None]).to(device=device),
                "query_vis_future": torch.ones(
                    (1, len(q0), horizon), device=device, dtype=torch.bool
                ),
                "ee_pts_obs": torch.from_numpy(ep["ee_pts_obs"][t0 : t0 + 1]).to(
                    device=device
                ),
                "ee_valid_obs": torch.from_numpy(ep["ee_valid_obs"][t0 : t0 + 1]).to(
                    device=device
                ),
                "ee_pts_cmd_future": torch.from_numpy(
                    ep["ee_pts_cmd"][t0 + 1 : t0 + 1 + horizon][None]
                ).to(device=device),
                "ee_valid_cmd_future": torch.from_numpy(
                    ep["ee_valid_cmd"][t0 + 1 : t0 + 1 + horizon][None]
                ).to(device=device),
                "gt_physical": gt_phys,
                "gt_observability": gt_obs,
            }
            pred_oracle = {
                "pred_disp_world": torch.from_numpy(gt_disp[None]).to(device=device),
                "physical": {
                    "sdf": gt_sdf_t.clamp(-0.03, 0.03),
                    "solid_prob": (gt_sdf_t <= 0.0).float(),
                },
                "observability": gt_obs,
            }
            tracker_oracle.update(batch, pred_oracle)

        oracle_sum = tracker_oracle.summarize()
        epe_dyn = float(oracle_sum["strata"]["dynamic_mover"]["mean_epe_mm"])
        strain_pct = oracle_sum["intralink_strain_pct"]
        unk_f1 = oracle_sum.get("observability", {}).get("obs_unknown_f1")

        # Paired counterfactual Oracle E_cf == 0.0.
        gt_a_list, gt_b_list, pid_list = [], [], []
        for pid, arms in sorted(paired_by_id.items()):
            if 0 not in arms or 1 not in arms:
                continue
            ep_a, ep_b = arms[0], arms[1]
            geoms = _load_episode_geometries(
                "mujoco", ep_a, contract, geom_cache, sdf_cache_dir
            )
            samp = sample_balanced_surface_points(geoms, 64, rng)
            loc = samp["local_pts"].astype(np.float64)
            oids = samp["obj_id"].astype(np.int64)
            t0_cf = 0
            h_cf = int(ep_a["body_poses"].shape[0]) - 1

            def _disp_seq(ep_x: dict[str, np.ndarray]) -> np.ndarray:
                ps = ep_x["body_poses"]
                w0 = np.zeros_like(loc)
                for oi in range(1, len(geoms) + 1):
                    m = oids == oi
                    if np.any(m):
                        w0[m] = (
                            loc[m] @ rs.quat_wxyz_to_rotmat(ps[t0_cf, oi - 1, 3:7]).T
                            + ps[t0_cf, oi - 1, :3]
                        )
                fut = np.zeros((len(loc), h_cf, 3), dtype=np.float32)
                for hi in range(h_cf):
                    t_f = t0_cf + 1 + hi
                    wt = np.zeros_like(loc)
                    for oi in range(1, len(geoms) + 1):
                        m = oids == oi
                        if np.any(m):
                            wt[m] = (
                                loc[m] @ rs.quat_wxyz_to_rotmat(ps[t_f, oi - 1, 3:7]).T
                                + ps[t_f, oi - 1, :3]
                            )
                    fut[:, hi] = (wt - w0).astype(np.float32)
                return fut

            gt_a_list.append(_disp_seq(ep_a))
            gt_b_list.append(_disp_seq(ep_b))
            pid_list.append(pid)

        if gt_a_list:
            ga_t = torch.from_numpy(np.stack(gt_a_list, axis=0)).to(device=device)
            gb_t = torch.from_numpy(np.stack(gt_b_list, axis=0)).to(device=device)
            m_cf = torch.ones(ga_t.shape[:3], device=device, dtype=torch.bool)
            cf_res = compute_counterfactual_metrics_v2(
                ga_t,
                gb_t,
                ga_t,
                gb_t,
                m_cf,
                pair_ids=np.asarray(pid_list),
                n_bootstrap=200,
            )
            e_cf_mm = float(cf_res["e_cf_mm"])
            gt_cf_eff = float(cf_res["gt_cf_effect_mm"])
        else:
            e_cf_mm, gt_cf_eff = -1.0, 0.0

        oracle_ok = (
            epe_dyn < 1e-5
            and e_cf_mm >= 0.0
            and e_cf_mm < 1e-5
            and gt_cf_eff > 1.0
            and strain_pct is not None
            and strain_pct < 1e-4
            and unk_f1 is not None
            and abs(float(unk_f1) - 1.0) < 1e-6
        )
        out["oracle"] = {
            "passed": oracle_ok,
            "dynamic_mover_epe_mm": epe_dyn,
            "e_cf_mm": e_cf_mm,
            "gt_cf_effect_mm": round(gt_cf_eff, 3),
            "obs_unknown_f1": unk_f1,
            "intralink_strain_pct": strain_pct,
        }
        all_ok &= oracle_ok

        # Constant zero predictor on articulated episodes -> pre-contact locked AUROC == 0.50.
        for eid, ep in locked_eps[:24]:
            t_len = int(ep["body_poses"].shape[0])
            geoms = _load_episode_geometries(
                "mujoco", ep, contract, geom_cache, sdf_cache_dir
            )
            for t in range(0, t_len - horizon):
                q0, _, q_fut, oids = _build_episode_query_trajectories(
                    ep, geoms, t, horizon, 32, rng
                )
                batch_z = {
                    "cond_mode": torch.tensor([rs.COND_INTERVENTIONAL], device=device),
                    "query_pts": torch.from_numpy(q0[None]).to(device=device),
                    "query_pts_future": torch.from_numpy(q_fut[None]).to(device=device),
                    "query_obj_id": torch.from_numpy(oids[None]).to(device=device),
                    "query_link_id": torch.from_numpy(oids[None]).to(device=device),
                    "query_vis_future": torch.ones(
                        (1, len(q0), horizon), device=device, dtype=torch.bool
                    ),
                    "hidden_locked": torch.tensor(
                        [bool(ep["hidden_locked"])], device=device
                    ),
                    "timestep": np.array([t], dtype=np.int64),
                    "contact_flag": np.array([bool(ep["contact_ee"][t])], dtype=bool),
                    "episode_id": np.array([eid], dtype=np.int64),
                    "interaction_type": np.array(
                        [int(ep["interaction_type"])], dtype=np.int64
                    ),
                    "submode": np.array([str(ep["subtype"])]),
                }
                pred_z = {
                    "pred_disp_world": torch.zeros(
                        (1, len(q0), horizon, 3), device=device, dtype=torch.float32
                    )
                }
                tracker_zero.update(batch_z, pred_z)

        z_audit = tracker_zero.summarize()["hidden_locked_audit"]
        pre_auc = z_audit.get("pre_contact_auroc")
        zero_ok = pre_auc is not None and abs(float(pre_auc) - 0.50) < 1e-6
        out["zero_predictor_locked_audit"] = {
            "passed": zero_ok,
            "pre_contact_auroc": pre_auc,
            "pre_contact_count": z_audit.get("pre_contact_count"),
            "n_articulated_episodes": min(len(locked_eps), 24),
        }
        all_ok &= zero_ok

    # 3) DexYCB b_agent missing-hand non-teleportation sanity.
    if "dexycb" in datasets:
        dx_dir, _, dx_contract, dx_paths = datasets["dexycb"]
        case_a_cnt, case_b_cnt = 0, 0
        case_a_natural = 0
        max_err_missing_fut = 0.0
        max_err_missing_cur = 0.0
        max_valid_step_m = 0.0
        has_nan = False

        def _eval_dx_window(
            ep: dict[str, np.ndarray],
            geoms: list[AssetGeometry],
            t0: int,
            fut_pts: np.ndarray,
            fut_v: np.ndarray,
        ) -> tuple[torch.Tensor, bool]:
            q0, q_prev_d, q_fut, oids = _build_episode_query_trajectories(
                ep, geoms, t0, horizon, 64, rng
            )
            cur_ok = bool(ep["ee_valid_obs"][t0])
            if cur_ok:
                q0[0] = ep["ee_pts_obs"][t0, 0] + np.array([0.02, 0.0, 0.0], np.float32)
                oids[0] = 1
            q0_t = torch.from_numpy(q0[None]).to(device=device)
            batch_dx = {
                "cond_mode": torch.tensor([rs.COND_OBSERVATIONAL], device=device),
                "query_pts": q0_t,
                "query_pts_future": torch.from_numpy(q_fut[None]).to(device=device),
                "query_prev_delta": torch.from_numpy(q_prev_d[None]).to(device=device),
                "query_prev_valid": torch.ones(
                    (1, len(q0)), device=device, dtype=torch.bool
                ),
                "query_obj_id": torch.from_numpy(oids[None]).to(device=device),
                "query_link_id": torch.from_numpy(oids[None]).to(device=device),
                "ee_pts_obs": torch.from_numpy(ep["ee_pts_obs"][t0 : t0 + 1]).to(
                    device=device
                ),
                "ee_valid_obs": torch.from_numpy(ep["ee_valid_obs"][t0 : t0 + 1]).to(
                    device=device
                ),
                "ee_pts_obs_future": torch.from_numpy(fut_pts[None]).to(device=device),
                "ee_valid_obs_future": torch.from_numpy(fut_v[None]).to(device=device),
            }
            ba = compute_baselines_v2(batch_dx, q0_t)["b_agent"][0]  # [Q, H, 3]
            return ba, bool(torch.isfinite(ba).all().item())

        fallback_valid_eps: list[tuple[dict[str, np.ndarray], list[AssetGeometry]]] = []
        for rel in dx_paths:
            if case_a_cnt >= 12 and case_b_cnt >= 12:
                break
            with np.load(dx_dir / rel) as npz:
                ep = {k: npz[k] for k in npz.files}
            ev = ep["ee_valid_obs"]
            t_len = int(ev.shape[0])
            if t_len <= horizon or bool(ev.all()) or not bool(ev.any()):
                continue
            geoms = _load_episode_geometries(
                "dexycb", ep, dx_contract, geom_cache, sdf_cache_dir
            )
            if len(fallback_valid_eps) < 12:
                fallback_valid_eps.append((ep, geoms))

            for t0 in range(0, t_len - horizon):
                cur_ok = bool(ev[t0])
                fut_v = ev[t0 + 1 : t0 + 1 + horizon]
                is_a = cur_ok and (not bool(fut_v.all())) and case_a_cnt < 12
                is_b = (not cur_ok) and bool(fut_v.any()) and case_b_cnt < 12
                if not (is_a or is_b):
                    continue
                ba, ok_fin = _eval_dx_window(
                    ep, geoms, t0, ep["ee_pts_obs"][t0 + 1 : t0 + 1 + horizon], fut_v
                )
                has_nan |= not ok_fin
                if is_a:
                    case_a_cnt += 1
                    case_a_natural += 1
                    miss_h = torch.from_numpy(~fut_v).to(device=device)
                    max_err_missing_fut = max(
                        max_err_missing_fut, float(ba[:, miss_h].abs().max().item())
                    )
                    if bool(fut_v.any()):
                        val_h = torch.from_numpy(fut_v).to(device=device)
                        max_valid_step_m = max(
                            max_valid_step_m,
                            float(ba[:, val_h].norm(dim=-1).max().item()),
                        )
                elif is_b:
                    case_b_cnt += 1
                    max_err_missing_cur = max(
                        max_err_missing_cur, float(ba.abs().max().item())
                    )

        # DexYCB hands enter the view early (missing->valid); also test valid->missing by
        # substituting a real missing-hand frame from the same episode into a valid horizon.
        if case_a_cnt == 0:
            for ep, geoms in fallback_valid_eps:
                ev = ep["ee_valid_obs"]
                t_len = int(ev.shape[0])
                miss_idx = int(np.flatnonzero(~ev)[0])
                val_starts = [
                    t
                    for t in range(0, t_len - horizon)
                    if bool(ev[t : t + 1 + horizon].all())
                ]
                if not val_starts:
                    continue
                t0 = val_starts[0]
                fut_pts = ep["ee_pts_obs"][t0 + 1 : t0 + 1 + horizon].copy()
                fut_v = ev[t0 + 1 : t0 + 1 + horizon].copy()
                # Inject the real missing-hand frame at mid-horizon (all zeros, valid=False).
                drop_h = horizon // 2
                fut_pts[drop_h] = ep["ee_pts_obs"][miss_idx]
                fut_v[drop_h] = False
                ba, ok_fin = _eval_dx_window(ep, geoms, t0, fut_pts, fut_v)
                has_nan |= not ok_fin
                case_a_cnt += 1
                max_err_missing_fut = max(
                    max_err_missing_fut, float(ba[:, drop_h].abs().max().item())
                )
                val_h = torch.from_numpy(fut_v).to(device=device)
                max_valid_step_m = max(
                    max_valid_step_m, float(ba[:, val_h].norm(dim=-1).max().item())
                )

        dx_ok = (
            case_a_cnt > 0
            and case_b_cnt > 0
            and not has_nan
            and max_err_missing_fut == 0.0
            and max_err_missing_cur == 0.0
            and max_valid_step_m > 1e-4
            and max_valid_step_m < 0.8
        )
        out["dexycb_b_agent_missing_hand"] = {
            "passed": dx_ok,
            "case_valid_to_missing": case_a_cnt,
            "case_valid_to_missing_natural": case_a_natural,
            "case_missing_to_valid": case_b_cnt,
            "max_disp_on_missing_future_m": max_err_missing_fut,
            "max_disp_on_missing_current_m": max_err_missing_cur,
            "max_disp_on_valid_future_m": round(max_valid_step_m, 4),
            "has_nan": has_nan,
        }
        all_ok &= dx_ok

    return {"passed": all_ok, "checks": out}


def main(argv: list[str] | None = None) -> None:
    """Execute all 6 physical closure gates and exit non-zero if any gate fails."""
    ap = argparse.ArgumentParser(
        description="End-to-End Physical Closure Data Gate for Stage 1 V2 datasets."
    )
    ap.add_argument("--mujoco-dir", type=Path, default=None)
    ap.add_argument("--sapien-dir", type=Path, default=None)
    ap.add_argument("--dexycb-dir", type=Path, default=None)
    ap.add_argument("--ho3d-dir", type=Path, default=None)
    ap.add_argument("--hoi4d-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--max-eps", type=int, default=256)
    ap.add_argument("--gpu-id", type=int, default=1)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = _resolve_device(args.gpu_id)
    datasets: dict[str, tuple[Path, dict[str, Any], dict[str, Any], list[str]]] = {}
    for kind, dpath in (
        ("mujoco", args.mujoco_dir),
        ("sapien", args.sapien_dir),
        ("dexycb", args.dexycb_dir),
        ("ho3d", args.ho3d_dir),
        ("hoi4d", args.hoi4d_dir),
    ):
        if dpath is None:
            continue
        p = dpath.resolve()
        manifest, contract = _load_manifest_and_contract(p)
        paths = _select_episode_paths(manifest, args.max_eps)
        if not paths:
            raise RuntimeError(f"Dataset {kind} at {p} has zero episodes")
        datasets[kind] = (p, manifest, contract, paths)

    if not datasets:
        raise ValueError(
            "Provide at least one of --mujoco-dir, --sapien-dir, --dexycb-dir, "
            "--ho3d-dir, or --hoi4d-dir"
        )

    sdf_cache_dir = Path("/tmp/stage1_v2_sdf_cache")
    geom_cache: dict[Any, AssetGeometry] = {}

    gates: dict[str, Any] = {}
    gates["gate1_sdf_closure"] = _gate1_sdf_closure(
        datasets, device, geom_cache, sdf_cache_dir
    )
    if "mujoco" in datasets:
        mj_dir, _, mj_contract, mj_paths = datasets["mujoco"]
        gates["gate2_active_physics"] = _gate2_active_physics(
            mj_dir, mj_paths, mj_contract, geom_cache, sdf_cache_dir
        )
        gates["gate3_pre_contact_zero_leakage"] = _gate3_pre_contact_zero_leakage(
            mj_dir, mj_paths, mj_contract, geom_cache, sdf_cache_dir
        )
    gates["gate4_cross_domain_contract"] = _gate4_cross_domain_contract(
        datasets, device
    )
    gates["gate5_gpu_degradation_morton"] = _gate5_gpu_degradation_and_morton(
        datasets, device
    )
    gates["gate6_metrics_v2_sanity"] = _gate6_metrics_v2_sanity(
        datasets, device, geom_cache, sdf_cache_dir
    )

    all_passed = all(bool(g["passed"]) for g in gates.values())
    report = {
        "all_passed": all_passed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "datasets": {k: str(v[0]) for k, v in datasets.items()},
        "gates": gates,
    }
    payload = json.dumps(report, indent=2)
    if args.out_json is not None:
        out_p = args.out_json.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    print(payload)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
