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

"""D18 target 2D bbox reconstruction and sharded MoGe-2 geometry + RGB cache builder."""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

LOGGER = logging.getLogger("extract_d18_moge2_cache")

SHARD_STREAMS: dict[str, tuple[int, np.dtype, str]] = {
    "primary": (4, np.dtype(np.int8), "i8"),
    "aux": (4, np.dtype(np.int8), "i8"),
    "wrist": (4, np.dtype(np.int8), "i8"),
    "primary_rgb": (3, np.dtype(np.uint8), "u8"),
    "aux_rgb": (3, np.dtype(np.uint8), "u8"),
    "wrist_rgb": (3, np.dtype(np.uint8), "u8"),
}
_WRIST_CAMERA_FIELDS = (
    "wrist_cam_pos_local",
    "wrist_cam_quat_local_wxyz",
    "wrist_intrinsics",
)
_INLINE_CAMERA_FIELDS = (
    "primary_cam2base_cv",
    "aux_cam2base_cv",
    "primary_intrinsics",
    "aux_intrinsics",
    "calib_size",
    *_WRIST_CAMERA_FIELDS,
)
_CAMERA_JSONL_FIELDS = ("ep_idx", "catalog_id", *_INLINE_CAMERA_FIELDS)
_BBOX_WORKER: dict[str, Any] = {}


def _default_pickup_root() -> Path:
    parents = Path(__file__).resolve().parents
    return parents[3] if len(parents) > 3 else Path.cwd()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _abs_path(base_dir: Path, raw: str) -> str:
    p = Path(raw)
    return str(p) if p.is_absolute() else str((base_dir / p).resolve())


def shard_filename(shard_id: int, stream: str) -> str:
    """Return canonical binary filename for ``(shard_id, stream)``."""
    _, _, ext = SHARD_STREAMS[stream]
    return f"shard_{shard_id:03d}_{stream}.{ext}"


def project_obb_xyxy_norm(
    corners_world: np.ndarray,
    cam2world_cv: np.ndarray,
    intrinsics_fx_fy_cx_cy: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> tuple[list[float], bool]:
    """Project 3D OBB corners to normalized ``[x1, y1, x2, y2]`` in ``[0, 1]``."""
    pts = np.asarray(corners_world, dtype=np.float64)
    cam = np.asarray(cam2world_cv, dtype=np.float64)
    fx, fy, cx, cy = (float(v) for v in intrinsics_fx_fy_cx_cy)
    width, height = float(image_size[0]), float(image_size[1])
    optical = (pts - cam[:3, 3]) @ cam[:3, :3]
    z = optical[:, 2]
    all_in_front = bool(np.all(z > 0.03))
    safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = fx * optical[:, 0] / safe_z + cx
    v = fy * optical[:, 1] / safe_z + cy
    raw = np.array(
        [u.min() / width, v.min() / height, u.max() / width, v.max() / height],
        dtype=np.float64,
    )
    finite = bool(np.all(np.isfinite(raw)))
    clipped = np.clip(raw, 0.0, 1.0) if finite else np.zeros(4, dtype=np.float64)
    valid = bool(
        all_in_front and finite and clipped[2] > clipped[0] and clipped[3] > clipped[1]
    )
    return [float(x) for x in clipped], valid


def encode_normal_i8(normal: torch.Tensor, geo_hw: tuple[int, int]) -> torch.Tensor:
    """Resize, L2-renormalize, and quantize surface normals to ``[B, 3, H, W]`` int8."""
    x = normal.float()
    if x.ndim == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
        x = x.permute(0, 3, 1, 2)
    if x.shape[-2:] != tuple(geo_hw):
        x = F.interpolate(x, size=geo_hw, mode="bilinear", align_corners=False)
    norm = x.norm(dim=1, keepdim=True)
    x = torch.where(norm > 1e-6, x / norm.clamp_min(1e-6), torch.zeros_like(x))
    return torch.clamp(x, -1.0, 1.0).mul(127.0).round().to(torch.int8)


def decode_normal_i8(q: torch.Tensor, *, renormalize: bool = True) -> torch.Tensor:
    """Dequantize ``int8`` normals back to unit vectors in ``[-1, 1]``."""
    x = q.float().div(127.0)
    if not renormalize:
        return x
    norm = x.norm(dim=-3, keepdim=True)
    return torch.where(norm > 1e-6, x / norm.clamp_min(1e-6), torch.zeros_like(x))


def encode_rel_depth_i8(
    depth: torch.Tensor, mask: torch.Tensor, geo_hw: tuple[int, int]
) -> torch.Tensor:
    """Compute per-frame robust log-depth over valid mask and quantize to ``int8``."""
    d = depth.float()
    valid = (mask > 0.5) & torch.isfinite(d) & (d > 0.0)
    safe_d = torch.where(valid, d, torch.ones_like(d)).clamp_min(1e-4)
    log_d = torch.where(valid, torch.log(safe_d), torch.zeros_like(safe_d))
    if d.shape[-2:] != tuple(geo_hw):
        m_f = valid.float().unsqueeze(1)
        m_ds = F.interpolate(m_f, size=geo_hw, mode="bilinear", align_corners=False)
        log_ds = F.interpolate(
            log_d.unsqueeze(1) * m_f, size=geo_hw, mode="bilinear", align_corners=False
        ) / m_ds.clamp_min(1e-6)
        log_d = log_ds.squeeze(1)
        valid = m_ds.squeeze(1) > 0.5
    flat = torch.where(valid, log_d, torch.full_like(log_d, float("nan"))).flatten(1)
    med = torch.nan_to_num(torch.nanmedian(flat, dim=1).values, nan=0.0)
    mad = torch.nan_to_num(
        torch.nanmedian(torch.abs(flat - med.unsqueeze(1)), dim=1).values, nan=0.0
    )
    normed = torch.clamp(
        (log_d - med[:, None, None]) / (mad[:, None, None] + 1e-4), -4.0, 4.0
    )
    rel = torch.where(valid, normed, torch.zeros_like(normed))
    return (
        torch.clamp(rel.unsqueeze(1) / 4.0, -1.0, 1.0).mul(127.0).round().to(torch.int8)
    )


def decode_rel_depth_i8(q: torch.Tensor) -> torch.Tensor:
    """Dequantize ``int8`` robust log-depth back to ``[-4.0, 4.0]``."""
    return q.float().div(127.0).mul(4.0)


def encode_rgb_u8(rgb: torch.Tensor, geo_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinear-resize RGB ``[B, 3, H0, W0]`` (uint8 or float [0,1]) to ``uint8``."""
    x = rgb.float() if rgb.dtype == torch.uint8 else rgb.float().mul(255.0)
    if x.shape[-2:] != tuple(geo_hw):
        x = F.interpolate(
            x, size=geo_hw, mode="bilinear", align_corners=False, antialias=True
        )
    return x.round().clamp(0.0, 255.0).to(torch.uint8)


def shard_slice(total: int, num_shards: int, shard_id: int) -> tuple[int, int]:
    """Return contiguous ``[start, end)`` episode slice for ``shard_id``."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id={shard_id} out of range [0, {num_shards})")
    return (total * shard_id) // num_shards, (total * (shard_id + 1)) // num_shards


def resolve_shard_ids(
    num_shards: int,
    shard_ids: str | None,
    rank: int | None,
    world_size: int | None,
) -> list[int]:
    """Resolve which shards this worker processes."""
    if shard_ids is not None:
        ids = [int(tok.strip()) for tok in shard_ids.split(",") if tok.strip()]
        for sid in ids:
            if not (0 <= sid < num_shards):
                raise ValueError(f"Invalid shard id {sid} for num_shards={num_shards}")
        return ids
    if rank is not None:
        if world_size is None or world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} / world_size={world_size}")
        return [s for s in range(num_shards) if s % world_size == rank]
    return list(range(num_shards))


def open_shard_memmap(
    out_dir: Path,
    shard_id: int,
    stream: str,
    total_frames: int,
    geo_hw: tuple[int, int],
) -> np.ndarray:
    """Open a completed shard binary stream as a read-only ``[N, C, H, W]`` memmap."""
    channels, dtype, _ = SHARD_STREAMS[stream]
    if total_frames == 0:
        return np.empty((0, channels, *geo_hw), dtype=dtype)
    path = out_dir / shard_filename(shard_id, stream)
    return np.memmap(
        path, dtype=dtype, mode="r", shape=(total_frames, channels, *geo_hw)
    )


class ShardWriter:
    """Streaming atomic writer for one shard's 3 geometry (.i8) + 3 RGB (.u8) files."""

    def __init__(
        self,
        out_dir: Path,
        shard_id: int,
        num_shards: int,
        geo_hw: tuple[int, int],
        input_hw: tuple[int, int],
        num_tokens: int,
    ) -> None:
        self.out_dir = out_dir
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.geo_hw = (int(geo_hw[0]), int(geo_hw[1]))
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.num_tokens = int(num_tokens)
        self.total_frames = 0
        self.episodes: list[dict[str, Any]] = []
        self._final_paths = {
            s: out_dir / shard_filename(shard_id, s) for s in SHARD_STREAMS
        }
        self._tmp_paths = {
            s: out_dir / f"{shard_filename(shard_id, s)}.tmp.{os.getpid()}"
            for s in SHARD_STREAMS
        }
        self._fhs: dict[str, Any] = {}
        self._committed = False

    def __enter__(self) -> ShardWriter:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for stream, path in self._tmp_paths.items():
            self._fhs[stream] = path.open("wb", buffering=8 * 1024 * 1024)
        return self

    def append_episode(
        self, ep_meta: dict[str, Any], arrays: dict[str, np.ndarray]
    ) -> None:
        """Append one episode's 6 stream arrays to the shard."""
        frames = int(ep_meta["frames"])
        h, w = self.geo_hw
        for stream, (ch, dtype, _) in SHARD_STREAMS.items():
            if stream not in arrays:
                raise KeyError(f"Missing stream {stream!r} for ep {ep_meta['ep_idx']}")
            arr = arrays[stream]
            expected = (frames, ch, h, w)
            if arr.dtype != dtype or arr.shape != expected:
                raise ValueError(
                    f"Shard {self.shard_id} {stream} expected {expected} {dtype}, "
                    f"got {arr.shape} {arr.dtype}"
                )
            self._fhs[stream].write(np.ascontiguousarray(arr).tobytes())
        ep_entry: dict[str, Any] = {
            "ep_idx": int(ep_meta["ep_idx"]),
            "catalog_id": ep_meta["catalog_id"],
            "episode_id": ep_meta["episode_id"],
            "data_file": ep_meta["data_file"],
            "frames": frames,
            "shard_frame_offset": self.total_frames,
            "bbox_primary_xyxy": ep_meta["bbox_primary_xyxy"],
            "bbox_aux_xyxy": ep_meta["bbox_aux_xyxy"],
            "valid_bbox": bool(ep_meta.get("valid_bbox", True)),
        }
        for key in _INLINE_CAMERA_FIELDS:
            if key in ep_meta:
                ep_entry[key] = ep_meta[key]
        self.episodes.append(ep_entry)
        self.total_frames += frames

    def commit(self) -> dict[str, Any]:
        """Flush, verify exact byte sizes, and atomically rename shard files & meta."""
        h, w = self.geo_hw
        for fh in self._fhs.values():
            fh.flush()
            fh.close()
        self._fhs.clear()
        for stream, tmp_path in self._tmp_paths.items():
            ch, dtype, _ = SHARD_STREAMS[stream]
            exp_bytes = self.total_frames * ch * h * w * dtype.itemsize
            got_bytes = tmp_path.stat().st_size
            if got_bytes != exp_bytes:
                raise RuntimeError(
                    f"Byte size mismatch for {tmp_path}: expected {exp_bytes}, got {got_bytes}"
                )
        for stream, tmp_path in self._tmp_paths.items():
            os.replace(tmp_path, self._final_paths[stream])
        meta = {
            "shard_id": self.shard_id,
            "num_shards": self.num_shards,
            "total_frames": self.total_frames,
            "geo_hw": [h, w],
            "input_hw": [self.input_hw[0], self.input_hw[1]],
            "num_tokens": self.num_tokens,
            "files": {s: shard_filename(self.shard_id, s) for s in SHARD_STREAMS},
            "shapes": {
                s: [self.total_frames, ch, h, w]
                for s, (ch, _, _) in SHARD_STREAMS.items()
            },
            "dtypes": {s: dt.name for s, (_, dt, _) in SHARD_STREAMS.items()},
            "complete": True,
            "episodes": self.episodes,
        }
        _atomic_write_text(
            self.out_dir / f"shard_{self.shard_id:03d}_meta.json",
            json.dumps(meta, indent=2) + "\n",
        )
        self._committed = True
        return meta

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for fh in self._fhs.values():
            fh.close()
        self._fhs.clear()
        if not self._committed:
            for tmp_path in self._tmp_paths.values():
                if tmp_path.exists():
                    tmp_path.unlink()


def _shard_is_valid(
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    geo_hw: tuple[int, int],
    expected_ep_count: int,
) -> bool:
    meta_path = out_dir / f"shard_{shard_id:03d}_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not meta.get("complete") or meta.get("num_shards") != num_shards:
        return False
    if meta.get("geo_hw") != [geo_hw[0], geo_hw[1]]:
        return False
    if len(meta.get("episodes", [])) != expected_ep_count:
        return False
    total_frames = int(meta["total_frames"])
    for stream, (ch, dtype, _) in SHARD_STREAMS.items():
        p = out_dir / shard_filename(shard_id, stream)
        exp = total_frames * ch * geo_hw[0] * geo_hw[1] * dtype.itemsize
        if not p.is_file() or p.stat().st_size != exp:
            return False
    return True


def _init_bbox_worker(
    cfg_dict: dict[str, Any], wps: dict[int, int], src_dir: str, datagen_root: str
) -> None:
    if datagen_root not in sys.path:
        sys.path.insert(0, datagen_root)
    from vla_sim_datagen.config import PipelineConfig
    from vla_sim_datagen.embodiments import get_embodiment
    from vla_sim_datagen.scene.catalog import TextureLibrary
    from vla_sim_datagen.tasks import get_task

    cfg = PipelineConfig.from_dict(cfg_dict)
    tex = TextureLibrary(cfg.task.textures_dir_path, cfg.randomization.texture_size)
    _BBOX_WORKER.update(
        cfg=cfg,
        emb=get_embodiment(cfg.embodiment),
        task=get_task(cfg),
        tex=tex,
        wps=wps,
        src=Path(src_dir),
    )


def _replay_episode_bbox(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    from vla_sim_datagen.geometry import (
        OPENCV_TO_OPENGL,
        euler_to_mat,
        focal_scale_for_fovy,
        fovy_from_intrinsics,
        mat_to_quat,
        quat_to_mat,
    )
    from vla_sim_datagen.randomizers import build_default_randomization_pipeline
    from vla_sim_datagen.tasks.base import object_world_corners
    from vla_sim_datagen.tools.generate_spatial_prompts import parse_episode_coords

    ep_idx, row = item
    cfg, emb, src = _BBOX_WORKER["cfg"], _BBOX_WORKER["emb"], _BBOX_WORKER["src"]
    cid = row["catalog_id"]
    s, w, att = parse_episode_coords(cid)
    g_att = s * 100000 + att * _BBOX_WORKER["wps"][s] + w
    seed = int(
        np.random.SeedSequence([int(cfg.runtime.seed), s, w, g_att]).generate_state(1)[
            0
        ]
    )
    rng = np.random.default_rng(seed)
    rand = build_default_randomization_pipeline(cfg, _BBOX_WORKER["tex"])
    surf = rand.sample_phase(["surface"], rng, {})["surface"]
    s_rand = rand.get("surface")
    assert s_rand is not None
    layout = _BBOX_WORKER["task"].sample_layout(rng, emb, s_rand)
    ws = cfg.workspace
    cx = 0.5 * (float(ws.workspace_xy_min[0]) + float(ws.workspace_xy_max[0]))
    cy = 0.5 * (float(ws.workspace_xy_min[1]) + float(ws.workspace_xy_max[1]))
    tz = s_rand.support_surface_z(cx, cy)
    base_pose = np.asarray(emb.base_pose_matrix(), dtype=np.float64)
    ctx = {
        "table_z_offset_m": surf["table_z_offset_m"],
        "table_z_center": tz,
        "wall_aabbs": surf.get("wall_aabbs", []),
        "robot_base_pose": base_pose,
        "critical_corners_world": layout.critical_corners_world,
        "workspace_center_world": [cx, cy, tz + 0.03],
        "sightline_points": emb.default_sightline_points(),
        "supports_midair_recovery": layout.supports_midair_recovery,
        "target_entity": layout.target_name,
        "midair_dest_xy": layout.midair_dest_xy,
        "midair_dest_top_z": layout.midair_dest_top_z,
    }
    cam = rand.sample_phase(["visual", "camera"], rng, ctx)["camera"]
    tgt = next(o for o in layout.objects if o.is_target)
    if ("task_by_camera" not in row and layout.prompt != row["task"]) or (
        row.get("asset_id") and tgt.asset.asset_id != row["asset_id"]
    ):
        raise RuntimeError(f"Scene replay mismatch on {cid}")
    exp_aux = (row.get("auxiliary_camera") or {}).get("camera_to_robot_base_opencv")
    if exp_aux is not None:
        got = np.asarray(
            cam["auxiliary_camera_contract"]["camera_to_robot_base_opencv"], float
        )
        if not np.allclose(got, np.asarray(exp_aux, float), atol=1e-9):
            raise RuntimeError(f"Aux camera replay mismatch on {cid}")
    corners = object_world_corners(tgt)
    base_inv = np.linalg.inv(base_pose)
    primary_cam2world = np.asarray(cam["primary_cam2world_cv"], dtype=np.float64)
    aux_cam2world = np.asarray(cam["aux_cam2world_cv"], dtype=np.float64)
    primary_cam2base_cv = (base_inv @ primary_cam2world).tolist()
    aux_cam2base_cv = (base_inv @ aux_cam2world).tolist()
    primary_intrinsics = [float(v) for v in cam["primary_intrinsics"]]
    aux_intrinsics = [float(v) for v in cam["aux_intrinsics"]]
    calib_size = (
        int(cfg.workspace.primary_image_size[0]),
        int(cfg.workspace.primary_image_size[1]),
    )
    wrist_spec = emb.default_camera_rig()["wrist"]
    nom_rot_gl = quat_to_mat(np.asarray(wrist_spec.quat_wxyz, dtype=np.float64))
    nom_rot_cv = nom_rot_gl @ OPENCV_TO_OPENGL
    jitter_cv = euler_to_mat("xyz", cam["wrist_rpy_delta_deg"], degrees=True)
    new_rot_gl = (nom_rot_cv @ jitter_cv) @ OPENCV_TO_OPENGL
    wrist_cam_pos_local = (
        np.asarray(wrist_spec.pos, dtype=np.float64)
        + np.asarray(cam["wrist_shift_m"], dtype=np.float64)
    ).tolist()
    wrist_cam_quat_local_wxyz = mat_to_quat(new_rot_gl).tolist()
    w_w, w_h = int(wrist_spec.resolution[0]), int(wrist_spec.resolution[1])
    w_fx0, w_fy0, w_cx0, w_cy0 = (float(v) for v in wrist_spec.intrinsics_fx_fy_cx_cy)
    w_f_scale = focal_scale_for_fovy(
        fovy_from_intrinsics(w_h, w_fy0), float(cam["wrist_fovy_scale"])
    )
    sx_w = float(calib_size[0]) / float(w_w)
    sy_w = float(calib_size[1]) / float(w_h)
    wrist_intrinsics = [
        float(w_fx0 * w_f_scale * sx_w),
        float(w_fy0 * w_f_scale * sy_w),
        float(w_cx0 * sx_w),
        float(w_cy0 * sy_w),
    ]
    box_p, ok_p = project_obb_xyxy_norm(
        corners,
        primary_cam2world,
        tuple(primary_intrinsics),
        calib_size,
    )
    box_a, ok_a = project_obb_xyxy_norm(
        corners,
        aux_cam2world,
        tuple(aux_intrinsics),
        calib_size,
    )
    videos = row["videos"]
    return {
        "ep_idx": ep_idx,
        "catalog_id": cid,
        "episode_id": cid.split(":", 1)[-1],
        "frames": int(row["frames"]),
        "data_file": _abs_path(src, row["data_file"]),
        "bbox_primary_xyxy": box_p,
        "bbox_aux_xyxy": box_a,
        "valid_bbox": bool(ok_p and ok_a),
        "valid_bbox_primary": ok_p,
        "valid_bbox_aux": ok_a,
        "primary_cam2base_cv": primary_cam2base_cv,
        "aux_cam2base_cv": aux_cam2base_cv,
        "primary_intrinsics": primary_intrinsics,
        "aux_intrinsics": aux_intrinsics,
        "calib_size": [calib_size[0], calib_size[1]],
        "wrist_cam_pos_local": wrist_cam_pos_local,
        "wrist_cam_quat_local_wxyz": wrist_cam_quat_local_wxyz,
        "wrist_intrinsics": wrist_intrinsics,
        "primary_video": _abs_path(src, videos["base_0_rgb"]["path"]),
        "aux_video": _abs_path(src, videos["base_1_rgb"]["path"]),
        "wrist_video": _abs_path(src, videos["left_wrist_0_rgb"]["path"]),
    }


def _replay_dataset_episodes(
    dataset_dir: Path,
    *,
    datagen_root: Path,
    workers: int = 16,
    limit_episodes: int | None = None,
) -> list[dict[str, Any]]:
    dataset_dir = dataset_dir.resolve()
    if str(datagen_root) not in sys.path:
        sys.path.insert(0, str(datagen_root))
    from vla_sim_datagen.tools.generate_spatial_prompts import infer_workers_per_shard

    cfg_dict = json.loads(
        (dataset_dir / "COLLECTION_CONFIG.json").read_text(encoding="utf-8")
    )
    all_rows = [
        json.loads(ln)
        for ln in (dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    wps = infer_workers_per_shard(dataset_dir, all_rows)
    rows = all_rows[:limit_episodes] if limit_episodes is not None else all_rows
    items = list(enumerate(rows))
    if workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_bbox_worker,
            initargs=(cfg_dict, wps, str(dataset_dir), str(datagen_root)),
        ) as ex:
            return list(ex.map(_replay_episode_bbox, items, chunksize=64))
    _init_bbox_worker(cfg_dict, wps, str(dataset_dir), str(datagen_root))
    return [_replay_episode_bbox(it) for it in items]


def compute_episode_bboxes(
    dataset_dir: Path,
    out_dir: Path | None,
    *,
    datagen_root: Path,
    workers: int = 16,
    limit_episodes: int | None = None,
) -> dict[str, Any]:
    """Stage 1: replay scenes and write exact normalized target 2D bboxes."""
    metas = _replay_dataset_episodes(
        dataset_dir,
        datagen_root=datagen_root,
        workers=workers,
        limit_episodes=limit_episodes,
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in metas)
        _atomic_write_text(out_dir / "episode_meta.jsonl", payload)
    valid_both = sum(1 for m in metas if m["valid_bbox"])
    return {
        "total_episodes": len(metas),
        "valid_primary": sum(1 for m in metas if m["valid_bbox_primary"]),
        "valid_aux": sum(1 for m in metas if m["valid_bbox_aux"]),
        "valid_both": valid_both,
        "invalid_episodes": len(metas) - valid_both,
        "total_frames": sum(m["frames"] for m in metas),
    }


def compute_episode_cameras(
    dataset_dir: Path,
    out_dir: Path,
    *,
    datagen_root: Path,
    workers: int = 16,
    limit_episodes: int | None = None,
) -> dict[str, Any]:
    """Replay scenes in parallel and write ``episode_cameras.jsonl`` without touching shards."""
    metas = _replay_dataset_episodes(
        dataset_dir,
        datagen_root=datagen_root,
        workers=workers,
        limit_episodes=limit_episodes,
    )
    camera_rows = [
        {
            k: m[k]
            for k in _CAMERA_JSONL_FIELDS
            if k in m or k not in _WRIST_CAMERA_FIELDS
        }
        for m in metas
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in camera_rows)
    out_path = out_dir / "episode_cameras.jsonl"
    _atomic_write_text(out_path, payload)
    return {
        "total_episodes": len(camera_rows),
        "out_file": str(out_path.resolve()),
    }


def _decode_video_rgb(path: str, expected_frames: int) -> np.ndarray:
    import av

    with av.open(path) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    if len(frames) != expected_frames:
        raise RuntimeError(
            f"Video frame count mismatch for {path}: expected {expected_frames}, got {len(frames)}"
        )
    return np.stack(frames, axis=0)


def _decode_episode_stacked(ep: dict[str, Any]) -> np.ndarray:
    n = int(ep["frames"])
    return np.concatenate(
        [
            _decode_video_rgb(ep["primary_video"], n),
            _decode_video_rgb(ep["aux_video"], n),
            _decode_video_rgb(ep["wrist_video"], n),
        ],
        axis=0,
    )


def pad_batch_for_static_shape(
    tensor: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, int]:
    """Pad dim 0 to exact ``batch_size`` so CUDA Graphs never recompile on tail batches."""
    n = int(tensor.shape[0])
    if n > batch_size:
        raise ValueError(f"Input batch {n} exceeds static batch_size={batch_size}")
    if n == batch_size:
        return tensor, n
    pad = tensor[-1:].expand(batch_size - n, *tensor.shape[1:])
    return torch.cat([tensor, pad], dim=0), n


class FastMoGeRunner:
    """Static-batch compiled MoGe-2 geometry + compact RGB extractor (skips scale_head)."""

    def __init__(
        self,
        model: Any,
        *,
        device: torch.device,
        batch_size: int,
        input_hw: tuple[int, int],
        geo_hw: tuple[int, int],
        num_tokens: int,
        precision: str,
        compile_mode: str,
    ) -> None:
        from moge.utils.geometry_torch import (
            normalized_view_plane_uv,
            recover_focal_shift,
        )

        self.model = model
        self._recover_focal_shift = recover_focal_shift
        self.device = device
        self.batch_size = int(batch_size)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.geo_hw = (int(geo_hw[0]), int(geo_hw[1]))
        self.num_tokens = int(num_tokens)
        self.amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        self.use_amp = device.type == "cuda"
        self.use_cudagraphs = device.type == "cuda" and compile_mode in {
            "reduce-overhead",
            "max-autotune",
        }
        aspect_ratio = self.input_hw[1] / float(self.input_hw[0])
        self.base_h = round((self.num_tokens / aspect_ratio) ** 0.5)
        self.base_w = round((self.num_tokens * aspect_ratio) ** 0.5)
        uv_dtype = self.amp_dtype if self.use_amp else torch.float32
        self._uvs = [
            normalized_view_plane_uv(
                width=self.base_w * (2**lv),
                height=self.base_h * (2**lv),
                aspect_ratio=aspect_ratio,
                dtype=uv_dtype,
                device=device,
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
            .expand(self.batch_size, -1, -1, -1)
            .contiguous()
            for lv in range(5)
        ]
        if compile_mode != "none" and device.type == "cuda":
            for attr in ("encoder", "neck", "points_head", "normal_head", "mask_head"):
                setattr(
                    self.model,
                    attr,
                    torch.compile(getattr(self.model, attr), mode=compile_mode),
                )

    @classmethod
    def from_pretrained(
        cls,
        moge_ckpt: Path,
        third_party_dir: Path,
        *,
        device: torch.device,
        batch_size: int,
        input_hw: tuple[int, int],
        geo_hw: tuple[int, int],
        num_tokens: int,
        precision: str,
        compile_mode: str,
    ) -> FastMoGeRunner:
        """Load MoGe-2 checkpoint from ``third_party_dir`` and compile active heads."""
        for pkg in ("MoGe", "utils3d"):
            p = str((third_party_dir / pkg).resolve())
            if p not in sys.path:
                sys.path.insert(0, p)
        from moge.model.v2 import MoGeModel

        model = MoGeModel.from_pretrained(str(moge_ckpt)).to(device).eval()
        return cls(
            model,
            device=device,
            batch_size=batch_size,
            input_hw=input_hw,
            geo_hw=geo_hw,
            num_tokens=num_tokens,
            precision=precision,
            compile_mode=compile_mode,
        )

    @torch.inference_mode()
    def run_batch(self, rgb_hwc_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run one static-padded batch; return ``(geo_i8[N,4,H,W], rgb_u8[N,3,H,W])``."""
        x_u8 = (
            torch.from_numpy(np.ascontiguousarray(rgb_hwc_u8))
            .to(device=self.device, non_blocking=True)
            .permute(0, 3, 1, 2)
        )
        rgb_out_u8 = encode_rgb_u8(x_u8, self.geo_hw)
        x_f = x_u8.float().div_(255.0)
        if x_f.shape[-2:] != self.input_hw:
            x_f = F.interpolate(
                x_f,
                size=self.input_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)
        x_pad, n_valid = pad_batch_for_static_shape(x_f, self.batch_size)
        if self.use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            feat = self.model.encoder(
                x_pad, self.base_h, self.base_w, return_class_token=False
            )
            feats = [
                torch.cat([feat, self._uvs[0]], dim=1),
                self._uvs[1],
                self._uvs[2],
                self._uvs[3],
                self._uvs[4],
            ]
            feats = self.model.neck(feats)
            pts_raw = self.model.points_head(feats)[-1][:n_valid].float().clone()
            nrm_raw = self.model.normal_head(feats)[-1][:n_valid].float().clone()
            msk_raw = self.model.mask_head(feats)[-1][:n_valid].float().clone()
        msk = (
            F.interpolate(
                msk_raw, size=self.geo_hw, mode="bilinear", align_corners=False
            )
            .squeeze(1)
            .sigmoid()
            > 0.5
        )
        pts_ds = self.model._remap_points(
            F.interpolate(
                pts_raw, size=self.geo_hw, mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
        )
        _, shift = self._recover_focal_shift(pts_ds, msk)
        depth = pts_ds[..., 2] + shift[:, None, None]
        msk = msk & torch.isfinite(depth) & (depth > 0.0)
        nrm_ds = F.normalize(
            F.interpolate(
                nrm_raw, size=self.geo_hw, mode="bilinear", align_corners=False
            ),
            dim=1,
        )
        nrm_ds = torch.where(msk.unsqueeze(1), nrm_ds, torch.zeros_like(nrm_ds))
        nrm_i8 = encode_normal_i8(nrm_ds, self.geo_hw)
        dep_i8 = encode_rel_depth_i8(depth, msk, self.geo_hw)
        geo_i8 = torch.cat([nrm_i8, dep_i8], dim=1)
        return geo_i8.cpu().numpy(), rgb_out_u8.cpu().numpy()


def _pop_frames(chunks: deque[np.ndarray], count: int) -> tuple[np.ndarray, int]:
    parts: list[np.ndarray] = []
    need = count
    while need > 0:
        head = chunks[0]
        if head.shape[0] <= need:
            parts.append(chunks.popleft())
            need -= head.shape[0]
        else:
            parts.append(head[:need])
            chunks[0] = head[need:]
            need = 0
    return (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)), count


def _iter_prefetched_episodes(
    shard_eps: list[dict[str, Any]], decode_threads: int, prefetch_episodes: int
):
    q: queue.Queue[Any] = queue.Queue(maxsize=max(2, prefetch_episodes))
    sentinel = object()

    def _producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=max(1, decode_threads)) as pool:
                pending: deque[tuple[dict[str, Any], Any]] = deque()
                for ep in shard_eps:
                    pending.append((ep, pool.submit(_decode_episode_stacked, ep)))
                    if len(pending) >= max(2, prefetch_episodes):
                        ep0, fut0 = pending.popleft()
                        q.put((ep0, fut0.result()))
                while pending:
                    ep0, fut0 = pending.popleft()
                    q.put((ep0, fut0.result()))
        except BaseException as exc:
            q.put(exc)
        finally:
            q.put(sentinel)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    worker.join()


def _flush_completed_episodes(
    writer: ShardWriter,
    in_flight: deque[dict[str, Any]],
    out_geo: deque[np.ndarray],
    out_rgb: deque[np.ndarray],
    out_len: int,
) -> int:
    while in_flight:
        t_len = int(in_flight[0]["frames"])
        need = 3 * t_len
        if out_len < need:
            break
        ep = in_flight.popleft()
        geo_ep, _ = _pop_frames(out_geo, need)
        rgb_ep, _ = _pop_frames(out_rgb, need)
        out_len -= need
        writer.append_episode(
            ep,
            {
                "primary": geo_ep[:t_len],
                "aux": geo_ep[t_len : 2 * t_len],
                "wrist": geo_ep[2 * t_len :],
                "primary_rgb": rgb_ep[:t_len],
                "aux_rgb": rgb_ep[t_len : 2 * t_len],
                "wrist_rgb": rgb_ep[2 * t_len :],
            },
        )
    return out_len


def extract_shards(
    out_dir: Path,
    *,
    moge_ckpt: Path,
    third_party_dir: Path,
    input_hw: tuple[int, int],
    geo_hw: tuple[int, int],
    num_tokens: int,
    batch_size: int,
    num_shards: int,
    shard_ids: list[int],
    limit_episodes: int | None = None,
    decode_threads: int = 4,
    prefetch_episodes: int = 6,
    precision: str = "fp16",
    compile_mode: str = "reduce-overhead",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stage 2: run compiled batched MoGe-2 extraction + compact RGB shard writing."""
    meta_file = out_dir / "episode_meta.jsonl"
    if not meta_file.is_file():
        raise FileNotFoundError(
            f"Missing {meta_file}; run `--mode bboxes` before `--mode extract`."
        )
    all_eps = [
        json.loads(ln)
        for ln in meta_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if limit_episodes is not None:
        all_eps = all_eps[:limit_episodes]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner: FastMoGeRunner | None = None
    processed: list[int] = []
    skipped: list[int] = []
    for sid in shard_ids:
        start, end = shard_slice(len(all_eps), num_shards, sid)
        shard_eps = all_eps[start:end]
        if not overwrite and _shard_is_valid(
            out_dir, sid, num_shards, geo_hw, len(shard_eps)
        ):
            LOGGER.info("Skipping completed shard %03d (%d eps)", sid, len(shard_eps))
            skipped.append(sid)
            continue
        if runner is None:
            runner = FastMoGeRunner.from_pretrained(
                moge_ckpt,
                third_party_dir,
                device=device,
                batch_size=batch_size,
                input_hw=input_hw,
                geo_hw=geo_hw,
                num_tokens=num_tokens,
                precision=precision,
                compile_mode=compile_mode,
            )
        t0 = time.monotonic()
        with ShardWriter(
            out_dir, sid, num_shards, geo_hw, input_hw, num_tokens
        ) as writer:
            in_buf: deque[np.ndarray] = deque()
            out_geo: deque[np.ndarray] = deque()
            out_rgb: deque[np.ndarray] = deque()
            in_flight: deque[dict[str, Any]] = deque()
            in_len = 0
            out_len = 0
            last_log_eps = 0
            for ep, stacked in _iter_prefetched_episodes(
                shard_eps, decode_threads, prefetch_episodes
            ):
                in_buf.append(stacked)
                in_len += int(stacked.shape[0])
                in_flight.append(ep)
                while in_len >= batch_size:
                    batch, taken = _pop_frames(in_buf, batch_size)
                    in_len -= taken
                    g_b, r_b = runner.run_batch(batch)
                    out_geo.append(g_b)
                    out_rgb.append(r_b)
                    out_len += taken
                    out_len = _flush_completed_episodes(
                        writer, in_flight, out_geo, out_rgb, out_len
                    )
                done = len(writer.episodes)
                if done - last_log_eps >= 25:
                    dt = max(time.monotonic() - t0, 1e-6)
                    LOGGER.info(
                        "Shard %03d: %d/%d eps (%d frames, %.1f img/s)",
                        sid,
                        done,
                        len(shard_eps),
                        writer.total_frames,
                        3.0 * writer.total_frames / dt,
                    )
                    last_log_eps = done
            if in_len > 0:
                tail, taken = _pop_frames(in_buf, in_len)
                in_len -= taken
                g_b, r_b = runner.run_batch(tail)
                out_geo.append(g_b)
                out_rgb.append(r_b)
                out_len += taken
                out_len = _flush_completed_episodes(
                    writer, in_flight, out_geo, out_rgb, out_len
                )
            if in_flight or out_len != 0 or in_len != 0:
                raise RuntimeError(
                    f"Shard {sid:03d} flush invariant failed: "
                    f"in_flight={len(in_flight)}, in_len={in_len}, out_len={out_len}"
                )
            writer.commit()
            dt = max(time.monotonic() - t0, 1e-6)
            LOGGER.info(
                "Shard %03d DONE: %d eps (%d frames, %.1f img/s)",
                sid,
                len(shard_eps),
                writer.total_frames,
                3.0 * writer.total_frames / dt,
            )
        processed.append(sid)
    return {"processed_shards": processed, "skipped_shards": skipped}


def finalize_cache(
    out_dir: Path,
    dataset_dir: Path,
    num_shards: int,
    expected_episodes: list[dict[str, Any]] | None = None,
    *,
    limit_episodes: int | None = None,
) -> dict[str, Any]:
    """Stage 3: verify all shard memmaps and merge into manifest + episode index."""
    if expected_episodes is None:
        meta_file = out_dir / "episode_meta.jsonl"
        if meta_file.is_file():
            expected_episodes = [
                json.loads(ln)
                for ln in meta_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
    if expected_episodes is not None and limit_episodes is not None:
        expected_episodes = expected_episodes[:limit_episodes]
    shard_summaries: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    geo_hw: list[int] | None = None
    input_hw: list[int] | None = None
    num_tokens: int | None = None
    total_frames = 0
    for sid in range(num_shards):
        mpath = out_dir / f"shard_{sid:03d}_meta.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing shard metadata: {mpath}")
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if not meta.get("complete"):
            raise RuntimeError(f"Shard {sid:03d} is not marked complete")
        sh_hw = list(meta["geo_hw"])
        sh_in = list(meta.get("input_hw", [252, 448]))
        sh_tok = int(meta.get("num_tokens", 768))
        if geo_hw is None:
            geo_hw, input_hw, num_tokens = sh_hw, sh_in, sh_tok
        elif sh_hw != geo_hw or sh_in != input_hw or sh_tok != num_tokens:
            raise RuntimeError(
                f"Shard {sid:03d} config ({sh_hw},{sh_in},{sh_tok}) "
                f"mismatches ({geo_hw},{input_hw},{num_tokens})"
            )
        sh_frames = int(meta["total_frames"])
        for stream, (ch, dtype, _) in SHARD_STREAMS.items():
            fpath = out_dir / shard_filename(sid, stream)
            exp_bytes = sh_frames * ch * geo_hw[0] * geo_hw[1] * dtype.itemsize
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing shard memmap: {fpath}")
            got_bytes = fpath.stat().st_size
            if got_bytes != exp_bytes:
                raise RuntimeError(
                    f"Shard {sid:03d} {stream} byte size mismatch: "
                    f"expected {exp_bytes}, got {got_bytes}"
                )
        offset = 0
        for ep in meta["episodes"]:
            if int(ep["shard_frame_offset"]) != offset:
                raise RuntimeError(
                    f"Non-contiguous offset in shard {sid:03d} ep {ep['ep_idx']}: "
                    f"expected {offset}, got {ep['shard_frame_offset']}"
                )
            offset += int(ep["frames"])
            index_rows.append({"shard_id": sid, **ep})
        if offset != sh_frames:
            raise RuntimeError(
                f"Shard {sid:03d} frame sum {offset} != total_frames {sh_frames}"
            )
        total_frames += sh_frames
        shard_summaries.append(
            {
                "shard_id": sid,
                "num_episodes": len(meta["episodes"]),
                "total_frames": sh_frames,
                "files": {s: shard_filename(sid, s) for s in SHARD_STREAMS},
                "shapes": {
                    s: [sh_frames, ch, geo_hw[0], geo_hw[1]]
                    for s, (ch, _, _) in SHARD_STREAMS.items()
                },
                "meta_file": f"shard_{sid:03d}_meta.json",
            }
        )
    index_rows.sort(key=lambda r: int(r["ep_idx"]))
    seen_ids = [int(r["ep_idx"]) for r in index_rows]
    if len(seen_ids) != len(set(seen_ids)):
        raise RuntimeError("Duplicate ep_idx detected across shards")
    if expected_episodes is not None:
        exp_ids = [int(r["ep_idx"]) for r in expected_episodes]
        if seen_ids != sorted(exp_ids):
            missing = sorted(set(exp_ids) - set(seen_ids))[:10]
            extra = sorted(set(seen_ids) - set(exp_ids))[:10]
            raise RuntimeError(
                f"Episode coverage mismatch: missing={missing}, extra={extra}"
            )
    _atomic_write_text(
        out_dir / "episode_index.jsonl",
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in index_rows),
    )
    manifest = {
        "version": 2,
        "dataset_dir": str(dataset_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "num_shards": num_shards,
        "num_episodes": len(index_rows),
        "total_frames": total_frames,
        "geo_hw": geo_hw or [108, 192],
        "input_hw": input_hw or [252, 448],
        "num_tokens": num_tokens if num_tokens is not None else 768,
        "dtypes": {s: dt.name for s, (_, dt, _) in SHARD_STREAMS.items()},
        "channels": {
            "primary": ["nx", "ny", "nz", "rel_depth"],
            "aux": ["nx", "ny", "nz", "rel_depth"],
            "wrist": ["nx", "ny", "nz", "rel_depth"],
            "primary_rgb": ["r", "g", "b"],
            "aux_rgb": ["r", "g", "b"],
            "wrist_rgb": ["r", "g", "b"],
        },
        "shards": shard_summaries,
        "complete": True,
    }
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for bbox reconstruction, extraction, and finalization."""
    pickup = _default_pickup_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=["bboxes", "cameras", "extract", "finalize"],
        default="extract",
    )
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--moge-ckpt",
        type=Path,
        default=Path("/mnt/public/daibo/models/MoGe-2-vitl-normal/model.pt"),
    )
    ap.add_argument("--third-party-dir", type=Path, default=pickup / "third_party")
    ap.add_argument(
        "--datagen-root",
        type=Path,
        default=pickup / "data-generation" / "datapipeline20261202",
    )
    ap.add_argument("--input-hw", type=int, nargs=2, default=[252, 448])
    ap.add_argument("--geo-hw", type=int, nargs=2, default=[108, 192])
    ap.add_argument("--num-tokens", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--compile-mode",
        choices=["none", "default", "reduce-overhead", "max-autotune"],
        default="reduce-overhead",
    )
    ap.add_argument("--num-shards", type=int, default=24)
    ap.add_argument("--shard-ids", type=str, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--decode-threads", type=int, default=4)
    ap.add_argument("--prefetch-episodes", type=int, default=6)
    ap.add_argument("--precision", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--limit-episodes", type=int, default=None)
    ap.add_argument("--verify-bboxes-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    mode = "bboxes" if args.verify_bboxes_only else args.mode
    if mode != "bboxes" and args.out_dir is None:
        raise ValueError(f"--out-dir is required for --mode {mode}")
    if mode == "bboxes":
        summary = compute_episode_bboxes(
            args.dataset_dir,
            None if args.verify_bboxes_only and args.out_dir is None else args.out_dir,
            datagen_root=args.datagen_root,
            workers=args.workers,
            limit_episodes=args.limit_episodes,
        )
        LOGGER.info("BBox summary: %s", json.dumps(summary))
    elif mode == "cameras":
        summary = compute_episode_cameras(
            args.dataset_dir,
            args.out_dir,
            datagen_root=args.datagen_root,
            workers=args.workers,
            limit_episodes=args.limit_episodes,
        )
        LOGGER.info("Camera summary: %s", json.dumps(summary))
    elif mode == "extract":
        sids = resolve_shard_ids(
            args.num_shards, args.shard_ids, args.rank, args.world_size
        )
        res = extract_shards(
            args.out_dir,
            moge_ckpt=args.moge_ckpt,
            third_party_dir=args.third_party_dir,
            input_hw=(args.input_hw[0], args.input_hw[1]),
            geo_hw=(args.geo_hw[0], args.geo_hw[1]),
            num_tokens=args.num_tokens,
            batch_size=args.batch_size,
            num_shards=args.num_shards,
            shard_ids=sids,
            limit_episodes=args.limit_episodes,
            decode_threads=args.decode_threads,
            prefetch_episodes=args.prefetch_episodes,
            precision=args.precision,
            compile_mode=args.compile_mode,
            overwrite=args.overwrite,
        )
        LOGGER.info("Extract summary: %s", json.dumps(res))
    else:
        manifest = finalize_cache(
            args.out_dir,
            args.dataset_dir,
            args.num_shards,
            limit_episodes=args.limit_episodes,
        )
        LOGGER.info(
            "Finalized cache: %d episodes, %d frames across %d shards",
            manifest["num_episodes"],
            manifest["total_frames"],
            manifest["num_shards"],
        )


if __name__ == "__main__":
    main()
