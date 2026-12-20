#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert HO-3D v3 real human-object RGB-D sequences into Stage 1 V2 NPZs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from examples.sft import convert_dexycb_stage1_v2 as dx  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402

_HO3D_DEPTH_SCALE: float = 0.00012498664727900177
_MIN_DEPTH_M, _MAX_DEPTH_M, _CONTACT_THRESH_M = 0.05, 2.50, 0.025
_R_GL2CV: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
# HO-3D MANO order -> canonical [wrist, thumb(1..4), index(5..8), middle(9..12), ring(13..16), pinky(17..20)].
HO3D_TO_CANON_JOINTS: tuple[int, ...] = (
    0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20
)  # fmt: skip
_CTX: dict[str, Any] = {}


def decode_ho3d_depth(img: np.ndarray) -> np.ndarray:
    """Decode official HO-3D BGR PNG depth ``(R + 256*G) * depth_scale`` to meters."""
    if img.ndim == 3:
        raw = img[:, :, 2].astype(np.float32) + img[:, :, 1].astype(np.float32) * 256.0
        dm = raw * _HO3D_DEPTH_SCALE
    else:
        dm = img.astype(np.float32) * 1e-3
    ok = (dm > _MIN_DEPTH_M) & (dm < _MAX_DEPTH_M) & np.isfinite(dm)
    return np.where(ok, dm, 0.0).astype(np.float32)


def decode_ho3d_seg(seg_bgr: np.ndarray) -> np.ndarray:
    """Decode rendered HO-3D BGR seg PNG (Blue=hand, Green=object) to canonical IDs."""
    out = np.full(seg_bgr.shape[:2], rs.SEG_STATIC, dtype=np.uint8)
    out[seg_bgr[:, :, 0] > 128] = rs.SEG_AGENT
    out[seg_bgr[:, :, 1] > 128] = np.uint8(rs.obj_id_to_seg_id(1))
    return out


def _read_seg(seq_name: str, fid: str, seq_dir: Path) -> np.ndarray | None:
    p_local = seq_dir / "seg" / f"{fid}.png"
    if p_local.is_file():
        return cv2.imread(str(p_local), cv2.IMREAD_UNCHANGED)
    if _CTX.get("seg_dir"):
        p_ext = Path(_CTX["seg_dir"]) / "train" / seq_name / "seg" / f"{fid}.png"
        if p_ext.is_file():
            return cv2.imread(str(p_ext), cv2.IMREAD_UNCHANGED)
    zf: zipfile.ZipFile | None = _CTX.get("seg_zf")
    key = f"train/{seq_name}/seg/{fid}.png"
    if zf is not None and key in _CTX["seg_names"]:
        return cv2.imdecode(np.frombuffer(zf.read(key), np.uint8), cv2.IMREAD_UNCHANGED)
    return None


def _convert_clip(task: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
    idx, clip = task
    seq_name, seq_dir, fids = clip["seq"], Path(clip["seq_dir"]), clip["fids"]
    t_len, dt_s = len(fids), float(_CTX["stride"]) / 30.0
    h_out, w_out = rs.IMG_H, rs.IMG_W
    depth_m = np.zeros((t_len, 1, h_out, w_out), dtype=np.float32)
    seg_id = np.zeros((t_len, 1, h_out, w_out), dtype=np.uint8)
    obj_t_cv = np.zeros((t_len, 4, 4), dtype=np.float64)
    joints_cv: list[np.ndarray | None] = [None] * t_len
    contact_ee = np.zeros(t_len, dtype=bool)
    cam_k: np.ndarray | None = None
    crop_box: tuple[int, int, int, int] | None = None
    obj_name = ""

    for t, fid in enumerate(fids):
        with open(seq_dir / "meta" / f"{fid}.pkl", "rb") as f:
            meta = pickle.load(f, encoding="latin1")
        if meta.get("objRot") is None or meta.get("objTrans") is None:
            return None
        d_raw = cv2.imread(str(seq_dir / "depth" / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
        s_raw = _read_seg(seq_name, fid, seq_dir)
        if d_raw is None or s_raw is None:
            return None
        if cam_k is None:
            k_raw = np.asarray(meta["camMat"], dtype=np.float64)
            cam_k, crop_box = dx._cropped_k_matrix(
                k_raw, d_raw.shape[0], d_raw.shape[1], h_out, w_out
            )
            obj_name = str(meta.get("objName", "unknown_ycb"))
        x0, y0, wc, hc = crop_box  # type: ignore[misc]
        dm_c = decode_ho3d_depth(d_raw)[y0 : y0 + hc, x0 : x0 + wc]
        depth_m[t, 0] = cv2.resize(
            dm_c, (w_out, h_out), interpolation=cv2.INTER_NEAREST
        )
        sx0, sy0, swc, shc = dx._isotropic_crop_box(
            s_raw.shape[0], s_raw.shape[1], h_out, w_out
        )
        s_c = s_raw[sy0 : sy0 + shc, sx0 : sx0 + swc]
        seg_id[t, 0] = decode_ho3d_seg(
            cv2.resize(s_c, (w_out, h_out), interpolation=cv2.INTER_NEAREST)
        )
        r_gl = Rotation.from_rotvec(
            np.asarray(meta["objRot"], dtype=np.float64).ravel()
        ).as_matrix()
        t_gl = np.asarray(meta["objTrans"], dtype=np.float64).ravel()
        obj_t_cv[t] = np.eye(4, dtype=np.float64)
        obj_t_cv[t, :3, :3], obj_t_cv[t, :3, 3] = _R_GL2CV @ r_gl, _R_GL2CV @ t_gl
        j_gl = meta.get("handJoints3D")
        if (
            isinstance(j_gl, np.ndarray)
            and j_gl.shape == (21, 3)
            and np.all(np.isfinite(j_gl))
        ):
            joints_cv[t] = (
                j_gl[list(HO3D_TO_CANON_JOINTS)].astype(np.float64) @ _R_GL2CV.T
            )
        hvc, hvd = meta.get("handVertContact"), meta.get("handVertDist")
        if (hvc is not None and np.any(hvc)) or (
            hvd is not None
            and np.isfinite(hvd).any()
            and float(np.nanmin(hvd)) <= _CONTACT_THRESH_M
        ):
            contact_ee[t] = True

    assert cam_k is not None
    c2w = dx._estimate_table_cam2world(
        depth_m[:, 0], seg_id[:, 0], cam_k, obj_t_cv[:, :3, 3]
    )
    cam2world = np.broadcast_to(c2w.astype(np.float32), (t_len, 1, 4, 4)).copy()
    body_poses = np.zeros((t_len, 1, 7), dtype=np.float32)
    ee = dx._alloc_ee_buffers(t_len)
    for t in range(t_len):
        t_wo = c2w @ obj_t_cv[t]
        body_poses[t, 0, :3] = t_wo[:3, 3]
        body_poses[t, 0, 3:7] = dx._rot_to_quat_wxyz(t_wo[:3, :3])
        if joints_cv[t] is not None:
            dx._fill_mano_frame(ee, t, joints_cv[t], c2w, "right")

    dx._apply_forearm_ignore_mask(
        depth_m, seg_id, cam_k[None], cam2world, ee["wrist_w"], ee["ee_val"]
    )
    rel = f"{_CTX['split']}/b{idx // 100:03d}/ep_{idx:05d}.npz"
    op = Path(_CTX["out_dir"]) / rel
    seq_id = f"{seq_name}_{fids[0]}_{fids[-1]}"
    dx._save_real_obs_episode(
        op,
        depth_m=depth_m,
        seg_id=seg_id,
        cam_k=cam_k[None],
        cam2world=cam2world,
        body_poses=body_poses,
        body_asset_refs=[obj_name],
        ee_pts=ee["ee_pts"],
        ee_nrm=ee["ee_nrm"],
        ee_rad=ee["ee_rad"],
        ee_val=ee["ee_val"],
        ee_pose=ee["ee_pose"],
        grip=ee["grip"],
        contact_ee=contact_ee,
        dt_s=dt_s,
        extra={"sequence_id": np.array(seq_id)},
    )
    return {
        "path": rel,
        "sequence_id": seq_id,
        "sequence_name": seq_name,
        "obj_name": obj_name,
        "num_frames": t_len,
        "bytes": int(op.stat().st_size),
        "ee_valid_frames": int(ee["ee_val"].sum()),
        "contact_frames": int(contact_ee.sum()),
    }


def _init_worker(ctx: dict[str, Any]) -> None:
    global _CTX
    _CTX = dict(ctx)
    if ctx.get("seg_zip"):
        zf = zipfile.ZipFile(ctx["seg_zip"], "r")
        _CTX["seg_zf"], _CTX["seg_names"] = zf, set(zf.namelist())


def main(argv: list[str] | None = None) -> None:
    """Convert HO-3D v3 train sequences into held-out real Stage 1 V2 NPZs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seg-zip", type=Path, default=None)
    ap.add_argument("--seg-dir", type=Path, default=None)
    ap.add_argument("--split-name", default="val_ho3d_real")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--clip-len", type=int, default=36)
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--sequences", default="")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args(argv)

    raw, out = args.input_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    train_root = raw / "train" if (raw / "train").is_dir() else raw
    seq_filter = {s.strip() for s in args.sequences.split(",") if s.strip()} or None
    clips: list[dict[str, Any]] = []
    for sdir in sorted(p for p in train_root.iterdir() if p.is_dir()):
        if (seq_filter and sdir.name not in seq_filter) or not (
            (sdir / "meta").is_dir() and (sdir / "depth").is_dir()
        ):
            continue
        fids = sorted(p.stem for p in (sdir / "meta").glob("*.pkl"))[:: args.stride]
        for start in range(0, len(fids), args.clip_len):
            chunk = fids[start : start + args.clip_len]
            if len(chunk) >= args.min_frames:
                clips.append({"seq": sdir.name, "seq_dir": str(sdir), "fids": chunk})
    if args.max_episodes > 0:
        clips = clips[: args.max_episodes]
    if not clips:
        raise RuntimeError(f"Zero HO-3D v3 clips discovered under {train_root}")

    cands = (
        raw / "HO3D_v3_segmentations_rendered.zip",
        raw.parent / "HO3D_v3_segmentations_rendered.zip",
    )
    seg_zip = args.seg_zip or next((c for c in cands if c.is_file()), None)
    ctx = {
        "out_dir": str(out),
        "seg_zip": str(seg_zip.resolve()) if seg_zip else None,
        "seg_dir": str(args.seg_dir.resolve()) if args.seg_dir else None,
        "stride": int(args.stride),
        "split": str(args.split_name),
    }
    t0 = time.perf_counter()
    raw_recs = dx._run_pool(_convert_clip, clips, _init_worker, ctx, int(args.workers))
    recs = sorted((r for r in raw_recs if r is not None), key=lambda r: r["path"])
    by_seq: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        by_seq[r["sequence_name"]].append(r["path"])
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "episodes": len(recs),
        "unique_sequences": len(by_seq),
        "total_frames": sum(r["num_frames"] for r in recs),
        "total_bytes": sum(r["bytes"] for r in recs),
    }
    dx._write_real_manifest_and_contract(
        out,
        source_dir=raw,
        split_name=args.split_name,
        dt_s=args.stride / 30.0,
        recs=recs,
        stats=stats,
        groups={"groups_by_sequence": dict(sorted(by_seq.items()))},
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
