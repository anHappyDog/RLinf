#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert HOI4D rigid & articulated real 4D RGB-D sequences into Stage 1 V2 NPZs."""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from examples.sft import convert_dexycb_stage1_v2 as dx  # noqa: E402
from examples.sft.convert_dexycb_stage1_v2 import ManoLBS  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402

_MIN_D, _MAX_D = 0.05, 2.50
_HAND_IDX = {"C8": {2, 6}, "C17": {2, 6}, "C20": {2, 3}}
_VOC_BGR = np.array(
    [[sum(((i >> (3 * j + k)) & 1) << (7 - j) for j in range(8)) for k in (2, 1, 0)] for i in range(10)],
    dtype=np.uint8,
)  # fmt: skip
_CTX: dict[str, Any] = {}


def _load_cam_params(path: Path) -> dict[str, np.ndarray]:
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            return {
                Path(n).parent.name: np.load(io.BytesIO(zf.read(n))).astype(np.float64)
                for n in zf.namelist()
                if n.endswith("intrin.npy")
            }
    return {p.parent.name: np.load(p).astype(np.float64) for p in path.rglob("intrin.npy")}  # fmt: skip


def parse_output_log(path: Path) -> list[np.ndarray]:
    """Parse Redwood/Open3D ``output.log`` into per-frame ``cam2world`` matrices."""
    ls = [x.strip() for x in path.read_text("utf-8").splitlines() if x.strip() and x[0] != "#"]  # fmt: skip
    return [
        np.array([[float(v) for v in ls[i + 1 + r].split()[:4]] for r in range(4)], np.float64)
        for i in range(0, len(ls) - 4, 5)
    ]  # fmt: skip


def _decode_depth(root: Path) -> np.ndarray:
    ad = root / "align_depth"
    if ad.is_dir() and (pngs := sorted(ad.glob("*.png"), key=lambda p: int(p.stem))):
        return np.stack([cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in pngs], 0)
    avi = ad / "depth_video.avi"
    if not avi.is_file():
        return np.zeros((0, 0, 0), np.uint16)
    cap = cv2.VideoCapture(str(avi))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = None
    if exe and w > 0 and h > 0:
        cmd = [exe, "-v", "error", "-i", str(avi), "-vf", "fps=15", "-f", "rawvideo", "-pix_fmt", "gray16le", "-"]  # fmt: skip
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        n = len(raw) // (w * h * 2)
        return np.frombuffer(raw[: n * w * h * 2], np.uint16).reshape(n, h, w).copy()
    cap, frs = cv2.VideoCapture(str(avi)), []
    while (res := cap.read())[0]:
        frs.append((res[1][:, :, 0] if res[1].ndim == 3 else res[1]).astype(np.uint16))
    cap.release()
    return np.stack(frs, 0) if frs else np.zeros((0, 0, 0), np.uint16)


def _find_f(folder: Path, fi: int, exts: tuple[str, ...]) -> Path | None:
    return next((p for s in (f"{fi:05d}", str(fi)) for e in exts if (p := folder / f"{s}{e}").is_file()), None)  # fmt: skip


def _parse_objpose(path: Path) -> list[tuple[str, np.ndarray]]:
    data = json.loads(path.read_text("utf-8"))
    out: list[tuple[str, np.ndarray]] = []
    for it in data.get("dataList", data.get("objects", [])):
        c, r, t4 = it["center"], it["rotation"], np.eye(4, dtype=np.float64)
        eul = [float(r["x"]), float(r["y"]), float(r["z"])]
        t4[:3, :3] = Rotation.from_euler("XYZ", eul).as_matrix()
        t4[:3, 3] = [float(c["x"]), float(c["y"]), float(c["z"])]
        out.append((f"{it.get('id', 0)}_{it.get('label', it.get('name', 'obj'))}", t4))
    return out


def _mask_ctr(d: np.ndarray, mask: np.ndarray, k: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask & (d > _MIN_D))
    if ys.size < 8:
        return None
    dv = d[ys, xs].astype(np.float64)
    xc, yc = (xs - k[0, 2]) * dv / k[0, 0], (ys - k[1, 2]) * dv / k[1, 1]
    return np.median(np.stack((xc, yc, dv), axis=-1), axis=0)


def _match_seg(
    s_cls: np.ndarray, dm_a: np.ndarray, k: np.ndarray, obj: np.ndarray, hands: set[int]
) -> dict[int, int]:
    c2s = dict.fromkeys(hands, rs.SEG_AGENT)
    cs = [int(x) for x in np.unique(s_cls) if x > 0 and x not in hands]
    rows, valid_cs = [], []
    for c in cs:
        ds = [
            np.linalg.norm(ctr - obj[t, :, :3, 3], axis=-1)
            for t in range(len(s_cls))
            if (ctr := _mask_ctr(dm_a[t], s_cls[t] == c, k)) is not None
        ]
        if ds and obj.shape[1] > 0:
            rows.append(np.median(ds, axis=0))
            valid_cs.append(c)
    if rows:
        cost = np.stack(rows, axis=0)
        for ri, ci in zip(*linear_sum_assignment(cost)):
            c2s[valid_cs[ri]] = rs.obj_id_to_seg_id(int(ci) + 1) if cost[ri, ci] <= 0.25 else rs.SEG_IGNORE  # fmt: skip
    return c2s


def _load_hand(hp_root: Path, fi: int, ee: dict[str, np.ndarray], t: int, c2w_t: np.ndarray) -> bool:  # fmt: skip
    if _CTX.get("mano_r") is None:
        return False
    for sub in ("handpose", "refinehandpose_right", "refinehandpose_left"):
        if not (hp_root / sub).is_dir() or (hp := _find_f(hp_root / sub, fi, (".pickle", ".pkl"))) is None:  # fmt: skip
            continue
        side = "left" if "left" in sub else "right"
        mano = _CTX["mano_l"] if side == "left" and _CTX["mano_l"] else _CTX["mano_r"]
        with open(hp, "rb") as f:
            hd = pickle.load(f, encoding="latin1")
        return dx._fill_mano_frame(ee, t, mano.forward_joints21(hd["poseCoeff"], hd["beta"], hd["trans"]), c2w_t, side)  # fmt: skip
    return False


def _convert_seq(task: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
    base_idx, info = task
    sdir, cat, cam = Path(info["seq_dir"]), info["cat"], info["cam"]
    k_raw = _CTX["cam_params"].get(cam)
    log_p, op_d, seg_d = sdir / "3Dseg/output.log", sdir / "objpose", sdir / "2Dseg/mask"  # fmt: skip
    if k_raw is None or not (log_p.is_file() and op_d.is_dir() and seg_d.is_dir()):
        return []
    slam = parse_output_log(log_p)
    dr = Path(_CTX["depth_dir"]) / info["cam_rel"] if _CTX["depth_dir"] else sdir
    depth_all = _decode_depth(dr if (dr / "align_depth").is_dir() else sdir)
    n_av, min_f = min(len(slam), int(depth_all.shape[0])), int(_CTX["min_frames"])
    if n_av < min_f:
        return []
    ho, wo, stride = rs.IMG_H, rs.IMG_W, int(_CTX["stride"])
    hi, wi = depth_all.shape[1], depth_all.shape[2]
    cam_k, (x0, y0, wc, hc) = dx._cropped_k_matrix(k_raw, hi, wi, ho, wo)
    hands = _HAND_IDX.get(cat, {2})
    hpr = Path(_CTX["handpose_dir"]) / info["cam_rel"] if _CTX["handpose_dir"] else sdir
    fids, recs, clen = list(range(0, n_av, stride)), [], int(_CTX["clip_len"])

    for ci, st in enumerate(range(0, len(fids), clen)):
        chunk = fids[st : st + clen]
        if len(chunk) < min_f:
            continue
        ops = [_parse_objpose(p) if (p := _find_f(op_d, fi, (".json",))) else [] for fi in chunk]  # fmt: skip
        if not ops[0]:
            continue
        t_len, bkeys = len(chunk), [k for k, _ in ops[0]]
        m_obj = len(bkeys)
        dm_a = np.zeros((t_len, ho, wo), np.float32)
        s_cls = np.zeros((t_len, ho, wo), np.uint8)
        o_cv = np.zeros((t_len, m_obj, 4, 4), np.float64)
        for t, fi in enumerate(chunk):
            dc = depth_all[fi, y0 : y0 + hc, x0 : x0 + wc]
            dm = cv2.resize(dc, (wo, ho), interpolation=cv2.INTER_NEAREST) * np.float32(1e-3)  # fmt: skip
            dm_a[t] = np.where((dm > _MIN_D) & (dm < _MAX_D), dm, 0.0)
            if (mp_f := _find_f(seg_d, fi, (".png",))) is None:
                break
            sc = cv2.imread(str(mp_f), cv2.IMREAD_UNCHANGED)[y0 : y0 + hc, x0 : x0 + wc]
            im = cv2.resize(sc, (wo, ho), interpolation=cv2.INTER_NEAREST)
            for ic in range(1, 10):
                s_cls[t][np.all(im == _VOC_BGR[ic], axis=-1)] = ic
            bk_map = dict(ops[t])
            for mi, bk in enumerate(bkeys):
                prev = o_cv[t - 1, mi] if t > 0 else np.eye(4)
                o_cv[t, mi] = bk_map.get(bk, prev)
        else:
            c2s = _match_seg(s_cls, dm_a, cam_k, o_cv, hands)
            seg_id = np.full((t_len, ho, wo), rs.SEG_STATIC, np.uint8)
            for ic in range(1, 10):
                seg_id[s_cls == ic] = np.uint8(c2s.get(ic, rs.SEG_IGNORE))
            tw0 = dx._estimate_table_cam2world(dm_a[:1], seg_id[:1], cam_k, o_cv[0, :, :3, 3])  # fmt: skip
            s0i = np.linalg.inv(slam[chunk[0]])
            c2w = np.stack([tw0 @ s0i @ slam[fi] for fi in chunk], 0)
            bposes = np.zeros((t_len, m_obj, 7), np.float32)
            ee, w_ok = dx._alloc_ee_buffers(t_len), np.zeros(t_len, bool)
            for t, fi in enumerate(chunk):
                for mi in range(m_obj):
                    t_wo = c2w[t] @ o_cv[t, mi]
                    bposes[t, mi, :3], bposes[t, mi, 3:7] = t_wo[:3, 3], dx._rot_to_quat_wxyz(t_wo[:3, :3])  # fmt: skip
                w_ok[t] = _load_hand(hpr, fi, ee, t, c2w[t])
                if not w_ok[t] and (hc_c := _mask_ctr(dm_a[t], seg_id[t] == rs.SEG_AGENT, cam_k)) is not None:  # fmt: skip
                    ee["wrist_w"][t], w_ok[t] = (
                        c2w[t, :3, :3] @ hc_c + c2w[t, :3, 3],
                        True,
                    )
            dx._apply_moving_forearm_ignore(dm_a, seg_id, cam_k, c2w, ee["wrist_w"], w_ok)  # fmt: skip
            eid = base_idx * 32 + ci
            rel = f"{_CTX['split']}/b{eid // 100:03d}/ep_{eid:05d}.npz"
            op, sid = Path(_CTX["out_dir"]) / rel, f"{info['cam_rel']}_{ci}"
            dx._save_real_obs_episode(
                op, depth_m=dm_a[:, None], seg_id=seg_id[:, None], cam_k=cam_k[None], cam2world=c2w[:, None],
                body_poses=bposes, body_asset_refs=[f"{cat}_{k}" for k in bkeys], ee=ee, dt_s=float(stride) / 15.0,
                extra={"category_id": np.array(cat), "sequence_id": np.array(sid)},
            )  # fmt: skip
            recs.append({"path": rel, "sequence_id": sid, "category_id": cat, "num_frames": t_len, "num_bodies": m_obj, "bytes": int(op.stat().st_size)})  # fmt: skip
    return recs


def _init_worker(ctx: dict[str, Any]) -> None:
    global _CTX
    _CTX = dict(ctx)
    _CTX["cam_params"] = _load_cam_params(Path(ctx["camera_params"]))
    md = Path(ctx["mano_dir"])
    pr, pl = md / "MANO_RIGHT.pkl", md / "MANO_LEFT.pkl"
    _CTX["mano_r"] = ManoLBS(pr, "right") if pr.is_file() else None
    _CTX["mano_l"] = ManoLBS(pl, "left") if pl.is_file() else None


def main(argv: list[str] | None = None) -> None:
    """Convert HOI4D sequences with category split filtering into Stage 1 V2 NPZs."""
    ap = argparse.ArgumentParser()
    for name, kw in [
        ("--input-dir", {"type": Path, "required": True}), ("--output-dir", {"type": Path, "required": True}),
        ("--camera-params", {"type": Path, "required": True}), ("--depth-dir", {"type": Path, "default": None}),
        ("--handpose-dir", {"type": Path, "default": None}),
        ("--mano-dir", {"type": Path, "default": Path("/mnt/public/daibo/datasets/mano/mano_v1_2/models")}),
        ("--split-name", {"default": "train_hoi4d"}), ("--include-cats", {"default": ""}),
        ("--exclude-cats", {"default": ""}), ("--stride", {"type": int, "default": 1}),
        ("--clip-len", {"type": int, "default": 36}), ("--min-frames", {"type": int, "default": 16}),
        ("--max-episodes", {"type": int, "default": 0}), ("--workers", {"type": int, "default": min(16, os.cpu_count() or 4)}),
    ]:  # fmt: skip
        ap.add_argument(name, **kw)  # type: ignore[arg-type]
    args = ap.parse_args(argv)
    raw, out = args.input_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inc = {c.strip() for c in args.include_cats.split(",") if c.strip()} or None
    exc = {c.strip() for c in args.exclude_cats.split(",") if c.strip()}
    seqs: list[dict[str, Any]] = []
    for op_d in sorted(raw.rglob("objpose")):
        ps = op_d.parent.relative_to(raw).parts
        cat = next((p for p in ps if p.startswith("C") and p[1:].isdigit()), "")
        ci = next((i for i, p in enumerate(ps) if p.startswith("ZY")), -1)
        if cat and ci >= 0 and (not inc or cat in inc) and (cat not in exc):
            seqs.append({"seq_dir": str(op_d.parent), "cam_rel": str(Path(*ps[ci:])), "cat": cat, "cam": ps[ci]})  # fmt: skip
    if args.max_episodes > 0:
        seqs = seqs[: args.max_episodes]
    if not seqs:
        raise RuntimeError(f"Zero HOI4D sequences found under {raw}")
    ctx = {
        "out_dir": str(out), "camera_params": str(args.camera_params.resolve()),
        "depth_dir": str(args.depth_dir.resolve()) if args.depth_dir else None,
        "handpose_dir": str(args.handpose_dir.resolve()) if args.handpose_dir else None,
        "mano_dir": str(args.mano_dir.resolve()), "stride": int(args.stride),
        "clip_len": int(args.clip_len), "min_frames": int(args.min_frames), "split": str(args.split_name),
    }  # fmt: skip
    t0 = time.perf_counter()
    res = dx._run_pool(_convert_seq, seqs, _init_worker, ctx, int(args.workers))
    recs = sorted((r for b in res for r in b), key=lambda r: r["path"])
    if args.max_episodes > 0:
        recs = recs[: args.max_episodes]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        by_cat[r["category_id"]].append(r["path"])
    stats = {"elapsed_s": round(time.perf_counter() - t0, 2), "episodes": len(recs), "categories": sorted(by_cat), "total_frames": sum(r["num_frames"] for r in recs)}  # fmt: skip
    dx._write_real_manifest_and_contract(
        out, source_dir=raw, split_name=args.split_name, dt_s=args.stride / 15.0,
        recs=recs, stats=stats, groups={"groups_by_category": dict(sorted(by_cat.items()))},
        extra_contract={"include_cats": sorted(inc) if inc else None, "exclude_cats": sorted(exc) if exc else None},
    )  # fmt: skip
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
