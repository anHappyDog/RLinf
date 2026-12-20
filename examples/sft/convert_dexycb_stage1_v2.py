#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert raw DexYCB RGB-D sequences into unified Stage 1 V2 ``dynamics3d_raw_v2`` NPZs."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2.asset_geometry import (  # noqa: E402
    mano_joints_to_boundary32,
)

_MIN_DEPTH_M: float = 0.05
_MAX_DEPTH_M: float = 2.50
_CONTACT_THRESH_M: float = 0.025
_CTX: dict[str, Any] = {}


def _mat4(v: Any) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :4] = np.asarray(v, dtype=np.float64).reshape(3, 4)
    return m


def _rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot).as_quat()  # xyzw
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return -wxyz if wxyz[0] < 0.0 else wxyz


def _scaled_intrinsics(
    ci: dict[str, Any], h_in: int, w_in: int, h_out: int, w_out: int
) -> np.ndarray:
    sx, sy = float(w_out) / float(w_in), float(h_out) / float(h_in)
    return np.array(
        [
            [float(ci["fx"]) * sx, 0.0, float(ci["ppx"]) * sx],
            [0.0, float(ci["fy"]) * sy, float(ci["ppy"]) * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _compute_body_vel(poses: np.ndarray, dt_s: float) -> np.ndarray:
    t_len, n_obj = poses.shape[:2]
    vel = np.zeros((t_len, n_obj, 6), dtype=np.float32)
    if t_len < 2 or dt_s <= 0.0:
        return vel
    inv_dt = 1.0 / dt_s
    inv_2dt = 0.5 * inv_dt
    for m in range(n_obj):
        pos = poses[:, m, :3].astype(np.float64)
        rots = [rs.quat_wxyz_to_rotmat(poses[t, m, 3:7]) for t in range(t_len)]
        vel[0, m, :3] = ((pos[1] - pos[0]) * inv_dt).astype(np.float32)
        vel[0, m, 3:6] = (
            Rotation.from_matrix(rots[1] @ rots[0].T).as_rotvec() * inv_dt
        ).astype(np.float32)
        for t in range(1, t_len - 1):
            vel[t, m, :3] = ((pos[t + 1] - pos[t - 1]) * inv_2dt).astype(np.float32)
            dr = rots[t + 1] @ rots[t - 1].T
            vel[t, m, 3:6] = (Rotation.from_matrix(dr).as_rotvec() * inv_2dt).astype(
                np.float32
            )
        vel[-1, m, :3] = ((pos[-1] - pos[-2]) * inv_dt).astype(np.float32)
        vel[-1, m, 3:6] = (
            Rotation.from_matrix(rots[-1] @ rots[-2].T).as_rotvec() * inv_dt
        ).astype(np.float32)
    return vel


def _remap_seg(raw_seg: np.ndarray, ordered_yids: list[int]) -> np.ndarray:
    out = np.full(raw_seg.shape, rs.SEG_STATIC, dtype=np.uint8)
    out[raw_seg == 255] = rs.SEG_AGENT
    for rank, yid in enumerate(ordered_yids, start=1):
        out[raw_seg == yid] = np.uint8(rs.obj_id_to_seg_id(rank))
    return out


def _convert_sequence(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, seq = task
    raw, out, cname = Path(_CTX["raw_dir"]), Path(_CTX["out_dir"]), seq["capture"]
    cap_dir = next(
        p / cname for p in raw.iterdir() if (p / cname / "meta.yml").is_file()
    )
    cam, cam_dir = seq["camera_serial"], cap_dir / seq["camera_serial"]
    meta = yaml.safe_load((cap_dir / "meta.yml").read_text(encoding="utf-8"))
    ycb_ids = [int(y) for y in meta["ycb_ids"]]
    gi = int(meta["ycb_grasp_ind"])
    order = [gi] + [i for i in range(len(ycb_ids)) if i != gi]
    ordered_yids = [ycb_ids[i] for i in order]
    asset_refs = [_CTX["ycb_names"][yid] for yid in ordered_yids]
    handedness = str(meta.get("mano_sides", ["right"])[0])
    m_obj = len(ordered_yids)

    cal = raw / "calibration"
    ci = yaml.load(
        (cal / f"intrinsics/{cam}_640x480.yml").read_text(encoding="utf-8"),
        Loader=yaml.FullLoader,
    )["color"]
    ext = yaml.load(
        (cal / f"extrinsics_{meta['extrinsics']}/extrinsics.yml").read_text(
            encoding="utf-8"
        ),
        Loader=yaml.FullLoader,
    )["extrinsics"]
    t_tc = np.linalg.inv(_mat4(ext["apriltag"])) @ _mat4(ext[cam])
    f_ids = list(range(0, int(meta["num_frames"]), int(_CTX["stride"])))
    t_len = len(f_ids)
    dt_s = float(_CTX["stride"]) / 30.0
    h_out, w_out = rs.IMG_H, rs.IMG_W

    depth_0p1mm = np.zeros((t_len, 1, h_out, w_out), dtype=np.uint16)
    seg_id = np.zeros((t_len, 1, h_out, w_out), dtype=np.uint8)
    cam2world = np.broadcast_to(t_tc.astype(np.float32), (t_len, 1, 4, 4)).copy()
    body_poses = np.zeros((t_len, m_obj, 7), dtype=np.float32)
    ee_pts_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_rad_obs = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    ee_valid_obs = np.zeros(t_len, dtype=bool)
    ee_pose_obs = np.zeros((t_len, 7), dtype=np.float32)
    grip_obs = np.zeros(t_len, dtype=np.float32)
    contact_ee = np.zeros(t_len, dtype=bool)
    cam_k: np.ndarray | None = None

    for t, fi in enumerate(f_ids):
        d_raw = cv2.imread(
            str(cam_dir / f"aligned_depth_to_color_{fi:06d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        h_in, w_in = d_raw.shape[:2]
        if cam_k is None:
            cam_k = _scaled_intrinsics(ci, h_in, w_in, h_out, w_out)[None, :, :]
        d_rs = cv2.resize(d_raw, (w_out, h_out), interpolation=cv2.INTER_NEAREST)
        dm = d_rs.astype(np.float32) * 1e-3
        valid_d = (dm > _MIN_DEPTH_M) & (dm < _MAX_DEPTH_M) & np.isfinite(dm)
        dm_clean = np.where(valid_d, dm, 0.0)
        depth_0p1mm[t, 0] = np.round(dm_clean / rs.DEPTH_SCALE_M).astype(np.uint16)

        lbl = np.load(cam_dir / f"labels_{fi:06d}.npz")
        s_rs = cv2.resize(lbl["seg"], (w_out, h_out), interpolation=cv2.INTER_NEAREST)
        seg_id[t, 0] = _remap_seg(s_rs, ordered_yids)

        obj_surf_w: list[np.ndarray] = []
        for m_i, raw_i in enumerate(order):
            p_tbl = t_tc @ _mat4(lbl["pose_y"][raw_i])
            q_wxyz = _rot_to_quat_wxyz(p_tbl[:3, :3])
            body_poses[t, m_i, :3] = p_tbl[:3, 3].astype(np.float32)
            body_poses[t, m_i, 3:7] = q_wxyz.astype(np.float32)
            cad_pts = _CTX["cad"][ordered_yids[m_i]]
            obj_surf_w.append(cad_pts @ p_tbl[:3, :3].T + p_tbl[:3, 3])

        pts32, nrm32, rad32, ok = mano_joints_to_boundary32(
            lbl["joint_3d"][0],
            transform=t_tc,
            handedness=handedness,  # type: ignore[arg-type]
        )
        ee_valid_obs[t] = ok
        if ok:
            ee_pts_obs[t], ee_nrm_obs[t], ee_rad_obs[t] = pts32, nrm32, rad32
            jt_raw = (
                lbl["joint_3d"][0].astype(np.float64) @ t_tc[:3, :3].T + t_tc[:3, 3]
            )
            ee_pose_obs[t] = np.array(
                [jt_raw[0, 0], jt_raw[0, 1], jt_raw[0, 2], 1.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )
            grip_obs[t] = np.float32(
                np.clip(np.linalg.norm(jt_raw[4] - jt_raw[8]), 0.0, 0.15)
            )
            tree = cKDTree(np.vstack(obj_surf_w))
            contact_ee[t] = bool(float(tree.query(pts32)[0].min()) <= _CONTACT_THRESH_M)

    assert cam_k is not None
    ep = {
        "depth_0p1mm": depth_0p1mm,
        "seg_id": seg_id,
        "cam_K": cam_k,
        "cam2world": cam2world,
        "body_poses": body_poses,
        "body_vel": _compute_body_vel(body_poses, dt_s),
        "body_asset_refs": np.asarray(asset_refs, dtype=str),
        "body_ycb_ids": np.asarray(ordered_yids, dtype=np.int32),
        "ee_pts_obs": ee_pts_obs,
        "ee_normals_obs": ee_nrm_obs,
        "ee_radii_obs": ee_rad_obs,
        "ee_valid_obs": ee_valid_obs,
        "ee_pose_obs": ee_pose_obs,
        "grip_obs": grip_obs,
        "ee_pose_cmd": np.zeros_like(ee_pose_obs),
        "grip_cmd": np.zeros_like(grip_obs),
        "ee_pts_cmd": np.zeros_like(ee_pts_obs),
        "ee_normals_cmd": np.zeros_like(ee_nrm_obs),
        "ee_radii_cmd": np.zeros_like(ee_rad_obs),
        "ee_valid_cmd": np.zeros(t_len, dtype=bool),
        "contact_ee": contact_ee,
        "contact_obj_env": np.zeros(t_len, dtype=bool),
        "theta_act": np.zeros(6, dtype=np.float32),
        "has_theta_act": np.array(False, dtype=bool),
        "cond_mode": np.array(rs.COND_OBSERVATIONAL, dtype=np.uint8),
        "dt_s": np.array(dt_s, dtype=np.float32),
        "capture_id": np.array(cname),
        "ycb_id": np.array(ordered_yids[0], dtype=np.int32),
        "camera_serial": np.array(cam),
    }

    rel = f"{_CTX['split']}/b{idx // 100:03d}/ep_{idx:05d}.npz"
    op = out / rel
    op.parent.mkdir(parents=True, exist_ok=True)
    np.savez(op, **ep)

    pv = ee_valid_obs[:-1] & ee_valid_obs[1:]
    ee_step_mm = (
        np.linalg.norm(ee_pts_obs[1:][pv] - ee_pts_obs[:-1][pv], axis=-1) * 1000.0
        if pv.any()
        else np.zeros(0, dtype=np.float32)
    )
    nan_count = sum(
        int(np.isnan(v).sum())
        for v in ep.values()
        if np.issubdtype(v.dtype, np.floating)
    )
    max_depth_m = float(depth_0p1mm.max()) * rs.DEPTH_SCALE_M
    return {
        "path": rel,
        "sequence_id": seq["sequence_id"],
        "capture_id": cname,
        "camera_serial": cam,
        "ycb_id": int(ordered_yids[0]),
        "body_ycb_ids": ordered_yids,
        "body_asset_refs": asset_refs,
        "num_frames": t_len,
        "bytes": int(op.stat().st_size),
        "ee_valid_frames": int(ee_valid_obs.sum()),
        "contact_frames": int(contact_ee.sum()),
        "ee_step_p50_mm": round(float(np.median(ee_step_mm)), 3)
        if ee_step_mm.size
        else None,
        "max_depth_m": round(max_depth_m, 4),
        "nan_count": nan_count,
    }


def _init_worker(ctx: dict[str, Any]) -> None:
    global _CTX
    _CTX = ctx
    mdirs = sorted(p for p in (Path(ctx["raw_dir"]) / "models").iterdir() if p.is_dir())
    cad, names = {}, {}
    for yid, mdir in enumerate(mdirs, start=1):
        names[yid] = mdir.name
        mesh = trimesh.load(mdir / "textured_simple.obj", force="mesh", process=False)
        pts, _ = trimesh.sample.sample_surface(mesh, 1024, seed=yid)
        cad[yid] = pts.astype(np.float64)
    _CTX["cad"] = cad
    _CTX["ycb_names"] = names


def main(argv: list[str] | None = None) -> None:
    """Convert DexYCB sequences into uncompressed ``dynamics3d_raw_v2`` episodes and manifest."""
    ap = argparse.ArgumentParser()
    base = "/mnt/public/daibo/pickup/datasets"
    ap.add_argument(
        "--input-dir", type=Path, default=Path(f"{base}/real_human_rgbd_eval")
    )
    ap.add_argument(
        "--output-dir", type=Path, default=Path(f"{base}/real_human_rgbd_eval_v2")
    )
    ap.add_argument("--split-name", default="val_real_human")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args(argv)

    raw, out = args.input_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    seqs = json.loads((raw / "MANIFEST.json").read_text(encoding="utf-8"))["sequences"]
    if args.max_episodes > 0:
        seqs = seqs[: args.max_episodes]
    ctx = {
        "raw_dir": str(raw),
        "out_dir": str(out),
        "stride": int(args.stride),
        "split": str(args.split_name),
    }

    t0 = time.perf_counter()
    if args.workers <= 1 or len(seqs) <= 2:
        _init_worker(ctx)
        recs = [_convert_sequence(it) for it in enumerate(seqs)]
    else:
        n_w = min(int(args.workers), len(seqs))
        with mp.get_context("spawn").Pool(n_w, _init_worker, (ctx,)) as pool:
            recs = list(pool.imap_unordered(_convert_sequence, enumerate(seqs), 2))
    recs.sort(key=lambda r: r["path"])

    by_cap: dict[str, list[str]] = defaultdict(list)
    by_ycb: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        by_cap[r["capture_id"]].append(r["path"])
        by_ycb[str(r["ycb_id"])].append(r["path"])

    p50s = [r["ee_step_p50_mm"] for r in recs if r["ee_step_p50_mm"] is not None]
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "episodes": len(recs),
        "unique_captures": len(by_cap),
        "unique_target_ycbs": len(by_ycb),
        "total_frames": sum(r["num_frames"] for r in recs),
        "total_bytes": sum(r["bytes"] for r in recs),
        "nan_count": sum(r["nan_count"] for r in recs),
        "max_depth_m": max((r["max_depth_m"] for r in recs), default=0.0),
        "ee_valid_ratio": round(
            sum(r["ee_valid_frames"] for r in recs)
            / max(sum(r["num_frames"] for r in recs), 1),
            4,
        ),
        "contact_ratio": round(
            sum(r["contact_frames"] for r in recs)
            / max(sum(r["num_frames"] for r in recs), 1),
            4,
        ),
        "ee_step_p50_mm_median": round(float(np.median(p50s)), 3) if p50s else None,
    }
    manifest = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "dt_s": round(args.stride / 30.0, 4),
        "depth_scale_m": rs.DEPTH_SCALE_M,
        "img_hw": [rs.IMG_H, rs.IMG_W],
        "splits": {args.split_name: [r["path"] for r in recs]},
        "groups_by_capture": dict(sorted(by_cap.items())),
        "groups_by_ycb_id": dict(sorted(by_ycb.items(), key=lambda kv: int(kv[0]))),
        "episodes": recs,
        "stats": stats,
    }
    contract = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "source_dataset": str(raw),
        "storage_format": "uncompressed_npz",
        "zero_rgb": True,
        "cond_mode": rs.COND_OBSERVATIONAL,
        "depth_clip_m": [_MIN_DEPTH_M, _MAX_DEPTH_M],
        "seg_id_contract": {
            "static": rs.SEG_STATIC,
            "agent": rs.SEG_AGENT,
            "objects_start": rs.SEG_OBJ_START,
            "inference_allowed_seg_values": [rs.SEG_AGENT],
        },
        "split_grouping_keys": ["capture_id", "ycb_id"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "DATASET_CONTRACT.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
