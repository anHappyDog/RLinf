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

"""Offline Stage B ``GeoExpert`` prediction and multi-task Stage B dataset export CLI.

Provides two subcommands bridging ``vla_sim_datagen`` datasets, Stage B ``GeoExpert``,
and Stage C Phase 2 ``GeoActionPolicy``:

1. ``predict-stagec``: Runs batched BF16 Stage B ``GeoExpert`` inference over 3-view
   ``[ext(t), wrist(t_prev), wrist(t)]`` RGB frames, lifts 2D target/dest masks onto the
   predicted visible surface, attaches strictly causal goal flow and contact mode, and
   writes Lustre-friendly ``.npz`` shards directly consumable by ``GeoActionShardDataset``.
2. ``export-stageb``: Exports multi-task ``vla_sim_datagen`` frames into the exact
   ``.npz`` + ``manifest.json`` schema consumed by ``examples/sft/train_3d_expert.py``,
   optionally merging with an existing Stage B directory without copying existing files.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import socket
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.sft.build_geo_action_shards import (  # noqa: E402
    _PUSH_TASK_INTENTS,
    _REQUIRED_POSE_KEYS,
    _UPRIGHT_TASK_MODES,
    DEFAULT_MAX_GRIPPER_WIDTH_M,
    DEFAULT_NUM_RAYS,
    DEFAULT_PICK_LIFT_GOAL_M,
    POS_QUANTUM_M,
    SEG_DEST,
    SEG_TARGET,
    _atomic_save_npz,
    _deterministic_seed,
    _encode_action_chunk,
    _load_episode_meta,
    _load_intrinsics,
    _resolve_task_modes,
    build_v2_causal_state,
    compute_causal_goal_pose,
    derive_causal_contact_modes,
    discover_episode_dirs,
    load_dataset_episode_prompts,
    pose7_to_se3,
    resolve_causal_task_intent,
    se3_inv,
)
from examples.sft.collect_3d_expert_data import (  # noqa: E402
    apply_extrinsic_jitter,
    build_zbuffer_voxel_labels,
)
from examples.sft.train_3d_expert import _strip_key  # noqa: E402
from rlinf.data.datasets.openpi_official.action_space import (  # noqa: E402
    EE_LOCAL_REPRESENTATION,
)
from rlinf.models.embodiment.geo_action import (  # noqa: E402
    V2_STATE_DIM,
    compute_surface_goal_flow,
    extract_calibrated_ray_tokens,
)
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    OCC_SURFACE,
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
    export_discrete_interface,
    lift_visible_masks_to_surface,
)

DEFAULT_HW: tuple[int, int] = (180, 320)
DEFAULT_WRIST_PARALLAX_DT: int = 5
_MERGE_MATCH_KEYS: tuple[str, ...] = (
    "geo_expert_ckpt",
    "grid_dims",
    "orig_hw",
    "sample_stride",
    "seed",
    "v2_interface",
    "num_rays",
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically with a host/PID/UUID-unique temp sibling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def scale_intrinsics(
    intr: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]
) -> np.ndarray:
    """Scale pinhole intrinsics ``[fx, fy, cx, cy]`` from ``src_hw`` to ``dst_hw``."""
    src_h, src_w = int(src_hw[0]), int(src_hw[1])
    dst_h, dst_w = int(dst_hw[0]), int(dst_hw[1])
    arr = np.asarray(intr, dtype=np.float64).reshape(4)
    if src_h == dst_h and src_w == dst_w:
        return arr.astype(np.float32)
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    return np.array(
        [arr[0] * sx, arr[1] * sy, arr[2] * sx, arr[3] * sy], dtype=np.float32
    )


def resolve_camera_video_path(episode_dir: Path, cam: str) -> Path | None:
    """Locate ``<cam>_rgb.mp4`` inside ``episode_dir`` or ``episode_dir/videos``."""
    direct = episode_dir / f"{cam}_rgb.mp4"
    if direct.is_file():
        return direct
    nested = episode_dir / "videos" / f"{cam}_rgb.mp4"
    if nested.is_file():
        return nested
    return None


def decode_mp4_frames(
    video_path: Path,
    frame_indices: set[int],
    *,
    target_hw: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    """Sequentially decode exact RGB frames at ``frame_indices`` using OpenCV."""
    if not frame_indices:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Failed to open video file: {video_path}")
    max_idx = max(frame_indices)
    out: dict[int, np.ndarray] = {}
    try:
        for idx in range(max_idx + 1):
            if idx in frame_indices:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if target_hw is not None and rgb.shape[:2] != target_hw:
                    th, tw = int(target_hw[0]), int(target_hw[1])
                    interp = (
                        cv2.INTER_AREA
                        if (th < rgb.shape[0] or tw < rgb.shape[1])
                        else cv2.INTER_LINEAR
                    )
                    rgb = cv2.resize(rgb, (tw, th), interpolation=interp)
                out[idx] = np.ascontiguousarray(rgb, dtype=np.uint8)
            else:
                if not cap.grab():
                    break
    finally:
        cap.release()
    if len(out) != len(frame_indices):
        missing = sorted(frame_indices.difference(out))
        raise ValueError(
            f"Video {video_path} missing requested frames (first missing: {missing[:5]})"
        )
    return out


def _resize_mask_nearest(mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(target_hw[0]), int(target_hw[1])
    if mask.shape[:2] == (th, tw):
        return mask
    return cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)


def load_geo_expert(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    dinov2_model_path: str | None = None,
) -> tuple[GeoExpert, GeoExpertConfig]:
    """Load a trained Stage B ``GeoExpert`` checkpoint in eval mode."""
    resolved = Path(ckpt_path).expanduser().resolve()
    if resolved.is_file():
        weights_path = resolved
        ckpt_dir = resolved.parent
    else:
        ckpt_dir = resolved
        weights_path = ckpt_dir / "model.pt"

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing GeoExpert config.json at {cfg_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing GeoExpert weights at {weights_path}")

    cfg = GeoExpertConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    if dinov2_model_path is not None:
        cfg.dinov2_model_path = str(dinov2_model_path)

    model = GeoExpert(cfg, load_pretrained=False)
    raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict):
        raise ValueError(
            f"Expected state_dict mapping in {weights_path}, got {type(raw_state).__name__}"
        )
    clean_state = {_strip_key(k): v for k, v in raw_state.items()}
    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cfg


def _build_3view_inputs(
    *,
    ext_rgb: np.ndarray,
    wrist_prev_rgb: np.ndarray,
    wrist_cur_rgb: np.ndarray,
    ext_intr: np.ndarray,
    wrist_prev_intr: np.ndarray,
    wrist_cur_intr: np.ndarray,
    ext_c2b: np.ndarray,
    wrist_prev_c2b: np.ndarray,
    wrist_cur_c2b: np.ndarray,
    t_ee: np.ndarray,
    geo_hw_ext: tuple[int, int],
    geo_hw_wrist: tuple[int, int],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble calibrated 3-view ``[ext(t), wrist(t_prev), wrist(t)]`` tensors."""
    rgb = np.stack((ext_rgb, wrist_prev_rgb, wrist_cur_rgb), axis=0)
    intr = np.stack(
        (
            scale_intrinsics(ext_intr, geo_hw_ext, target_hw),
            scale_intrinsics(wrist_prev_intr, geo_hw_wrist, target_hw),
            scale_intrinsics(wrist_cur_intr, geo_hw_wrist, target_hw),
        ),
        axis=0,
    ).astype(np.float32)
    ee2cam = np.stack(
        (
            se3_inv(ext_c2b) @ t_ee,
            se3_inv(wrist_prev_c2b) @ t_ee,
            se3_inv(wrist_cur_c2b) @ t_ee,
        ),
        axis=0,
    ).astype(np.float32)
    return rgb, intr, ee2cam


def _load_episode_parquet(
    pq_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | str:
    try:
        table = pq.read_table(pq_path)
    except Exception as exc:  # noqa: BLE001
        return f"parquet_read_error: {exc}"
    cols = set(table.column_names)
    if "action" not in cols or "observation.state" not in cols:
        return "missing_action_or_state_column"

    states_raw = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    actions_raw = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    if states_raw.ndim != 2 or actions_raw.ndim != 2 or states_raw.shape[0] < 1:
        return "invalid_state_or_action_shape"
    if actions_raw.shape[-1] not in (8, 10) or (
        actions_raw.shape[-1] == 8 and states_raw.shape[-1] != 8
    ):
        return (
            f"unsupported_action_state_width: action={actions_raw.shape[-1]}, "
            f"state={states_raw.shape[-1]}"
        )
    if "observation.state_mask" in cols:
        state_masks_raw = np.asarray(
            table["observation.state_mask"].to_pylist(), dtype=np.float64
        )
    else:
        state_masks_raw = np.isfinite(states_raw).astype(np.float64)
    if "source.post_policy_hold" in cols:
        holds = np.asarray(table["source.post_policy_hold"].to_pylist(), dtype=bool)
    else:
        holds = np.zeros((states_raw.shape[0],), dtype=bool)
    return states_raw, state_masks_raw, actions_raw, holds


def _validate_cam_keys(
    geo_files: set[str],
    geo: Any,
    cam: str,
    t_len: int,
    *,
    load_depth: bool,
) -> dict[str, np.ndarray] | None:
    required = ("seg", "cam2base_cv", "intrinsics")
    if load_depth:
        required = ("depth_mm", *required)
    for suffix in required:
        if f"{cam}_{suffix}" not in geo_files:
            return None

    seg = np.asarray(geo[f"{cam}_seg"], dtype=np.uint8)
    c2b = np.asarray(geo[f"{cam}_cam2base_cv"], dtype=np.float64)
    intr = np.asarray(geo[f"{cam}_intrinsics"], dtype=np.float64)
    if seg.ndim != 3 or int(seg.shape[0]) != t_len:
        return None
    if c2b.shape != (t_len, 4, 4) or intr.shape not in ((4,), (t_len, 4)):
        return None

    out: dict[str, np.ndarray] = {
        "seg": seg,
        "cam2base_cv": c2b,
        "intrinsics": intr,
    }
    if load_depth:
        depth = np.asarray(geo[f"{cam}_depth_mm"])
        if depth.ndim != 3 or depth.shape != seg.shape:
            return None
        out["depth_mm"] = depth
    return out


def _load_episode_geometry(
    geo_path: Path, expected_len: int | None, *, load_depth: bool = True
) -> dict[str, Any] | str:
    try:
        geo = np.load(geo_path)
    except Exception as exc:  # noqa: BLE001
        return f"geometry_gt_read_error: {exc}"
    with geo:
        geo_files = set(geo.files)
        missing_poses = [k for k in _REQUIRED_POSE_KEYS if k not in geo_files]
        if missing_poses:
            return f"missing_pose_keys: {missing_poses}"

        ee_pose7 = np.asarray(geo["ee_pose_base"], dtype=np.float64)
        tgt_pose7 = np.asarray(geo["target_pose_base"], dtype=np.float64)
        dest_pose7 = np.asarray(geo["dest_pose_base"], dtype=np.float64)
        t_len = int(ee_pose7.shape[0])
        if (
            t_len < 1
            or ee_pose7.shape != (t_len, 7)
            or tgt_pose7.shape != (t_len, 7)
            or dest_pose7.shape != (t_len, 7)
            or (expected_len is not None and t_len != expected_len)
        ):
            return (
                f"pose_or_length_mismatch: ee={ee_pose7.shape}, tgt={tgt_pose7.shape}, "
                f"dest={dest_pose7.shape}, expected_len={expected_len}"
            )
        wrist_arrs = _validate_cam_keys(
            geo_files, geo, "wrist", t_len, load_depth=load_depth
        )
        if wrist_arrs is None:
            return "invalid_or_missing_wrist_camera_arrays"

        cam_arrays: dict[str, dict[str, np.ndarray]] = {"wrist": wrist_arrs}
        ext_choices: list[str] = []
        for cam in ("primary", "auxiliary"):
            arrs = _validate_cam_keys(geo_files, geo, cam, t_len, load_depth=load_depth)
            if arrs is not None:
                cam_arrays[cam] = arrs
                ext_choices.append(cam)
        if not ext_choices:
            return "invalid_or_missing_external_camera_arrays"
    return {
        "t_len": t_len,
        "ee_pose7": ee_pose7,
        "tgt_pose7": tgt_pose7,
        "dest_pose7": dest_pose7,
        "ext_choices": ext_choices,
        "cam_arrays": cam_arrays,
    }


# ---------------------------------------------------------------------------
# Subcommand 1: predict-stagec
# ---------------------------------------------------------------------------


@dataclass
class _StageCStepItem:
    dataset_idx: int
    out_path: Path
    ext_cam: str
    contact_mode: int
    rgb: np.ndarray  # [3, H, W, 3] uint8
    intrinsics: np.ndarray  # [3, 4] float32
    ee2cam: np.ndarray  # [3, 4, 4] float32
    active_masks: np.ndarray  # [2, H, W] bool  (ext(t), wrist(t))
    dest_masks: np.ndarray  # [2, H, W] bool  (ext(t), wrist(t))
    state: np.ndarray  # [5] or [15] float32
    state_mask: np.ndarray  # [5] or [15] float32
    actions: np.ndarray  # [H, 10] float32
    action_mask: np.ndarray  # [H] float32
    t_ee: np.ndarray  # [4, 4] float64
    t_obj_0: np.ndarray  # [4, 4] float64
    t_obj_g: np.ndarray  # [4, 4] float64
    ray_tokens: np.ndarray | None = None  # [K, 10] float32
    ray_valid: np.ndarray | None = None  # [K] bool


def _prepare_stagec_episode(
    episode_dir: Path,
    *,
    output_dir: Path,
    dataset_tag: str,
    dataset_idx: int,
    episode_idx: int,
    task_mode: str,
    target_hw: tuple[int, int],
    wrist_parallax_dt: int,
    pick_lift_goal_m: float,
    action_horizon: int,
    sample_stride: int,
    include_hold_steps: bool,
    max_gripper_width_m: float,
    samples_per_subdir: int,
    base_seed: int,
    episode_meta: dict[str, Any] | None,
    skip_existing: bool,
    v2_interface: bool = False,
    num_rays: int = DEFAULT_NUM_RAYS,
) -> tuple[list[_StageCStepItem], str | None]:
    """Decode and assemble strictly causal per-step inputs for one episode."""
    ep_name = episode_dir.name
    pq_res = _load_episode_parquet(episode_dir / "episode.parquet")
    if isinstance(pq_res, str):
        return [], pq_res
    states_raw, state_masks_raw, actions_raw, holds = pq_res

    geo_res = _load_episode_geometry(
        episode_dir / "geometry_gt.npz",
        expected_len=int(states_raw.shape[0]),
        load_depth=False,
    )
    if isinstance(geo_res, str):
        return [], geo_res

    ee_pose7: np.ndarray = geo_res["ee_pose7"]
    tgt_pose7: np.ndarray = geo_res["tgt_pose7"]
    dest_pose7: np.ndarray = geo_res["dest_pose7"]
    t_len: int = geo_res["t_len"]
    cam_arrays: dict[str, dict[str, np.ndarray]] = geo_res["cam_arrays"]
    ext_choices: list[str] = geo_res["ext_choices"]

    if not np.isfinite(tgt_pose7[0]).all():
        return [], "non_finite_initial_target_pose"

    video_paths: dict[str, Path] = {}
    wrist_vid = resolve_camera_video_path(episode_dir, "wrist")
    if wrist_vid is None:
        return [], "missing_video_file: wrist"
    video_paths["wrist"] = wrist_vid

    valid_ext_choices: list[str] = []
    for cam in ext_choices:
        vp = resolve_camera_video_path(episode_dir, cam)
        if vp is not None:
            video_paths[cam] = vp
            valid_ext_choices.append(cam)
    if not valid_ext_choices:
        return [], "missing_video_file: external"

    merged_meta = _load_episode_meta(episode_dir, episode_meta)
    task_intent, explicit_cm = resolve_causal_task_intent(task_mode, merged_meta)
    grip_width_m = states_raw[:, -1]
    contact_modes = derive_causal_contact_modes(
        grip_width_m,
        ee_pose7[:, :3],
        tgt_pose7[:, :3],
        dest_pose7[:, :3],
        task_intent=task_intent,
        explicit_contact_mode=explicit_cm,
    )
    upright_lock = 1.0 if task_intent in _UPRIGHT_TASK_MODES else 0.0

    est_per_ep = max(1, t_len // max(1, int(sample_stride)))
    bucket_div = max(1, int(samples_per_subdir) // est_per_ep)
    bucket_id = int(episode_idx) // max(1, bucket_div)
    sample_dir = output_dir / "samples" / dataset_tag / f"shard_{bucket_id:04d}"

    # Determine valid steps and exact frame indices to decode per video stream.
    step_plans: list[tuple[int, int, str, Path, np.ndarray, np.ndarray]] = []
    frames_needed: dict[str, set[int]] = {cam: set() for cam in video_paths}
    dt = max(0, int(wrist_parallax_dt))
    stride = max(1, int(sample_stride))

    for t in range(0, t_len, stride):
        if not include_hold_steps and bool(holds[t]):
            continue
        if not (
            np.isfinite(ee_pose7[t]).all()
            and np.isfinite(tgt_pose7[t]).all()
            and np.isfinite(states_raw[t]).all()
            and np.linalg.norm(ee_pose7[t, 3:7]) > 1e-6
            and np.linalg.norm(tgt_pose7[t, 3:7]) > 1e-6
        ):
            continue
        out_path = sample_dir / f"{ep_name}_t{t:04d}.npz"
        if skip_existing and out_path.is_file():
            continue

        actions_10, action_mask = _encode_action_chunk(
            states_raw, state_masks_raw, actions_raw, t, action_horizon
        )
        if not bool(action_mask.any()):
            continue

        step_rng = np.random.default_rng(
            _deterministic_seed(base_seed, dataset_idx, ep_name, t)
        )
        ext_cam = valid_ext_choices[int(step_rng.integers(0, len(valid_ext_choices)))]
        t_prev = max(0, t - dt)
        frames_needed[ext_cam].add(t)
        frames_needed["wrist"].add(t_prev)
        frames_needed["wrist"].add(t)
        step_plans.append((t, t_prev, ext_cam, out_path, actions_10, action_mask))

    if not step_plans:
        return [], None

    decoded_rgb: dict[str, dict[int, np.ndarray]] = {}
    for cam, idxs in frames_needed.items():
        if not idxs:
            continue
        try:
            decoded_rgb[cam] = decode_mp4_frames(
                video_paths[cam], idxs, target_hw=target_hw
            )
        except Exception as exc:  # noqa: BLE001
            return [], f"video_decode_error({cam}): {exc}"

    wrist_geo_hw = (
        int(cam_arrays["wrist"]["seg"].shape[1]),
        int(cam_arrays["wrist"]["seg"].shape[2]),
    )
    items: list[_StageCStepItem] = []
    for t, t_prev, ext_cam, out_path, actions_10, action_mask in step_plans:
        t_ee = pose7_to_se3(ee_pose7[t])
        t_obj_0 = pose7_to_se3(tgt_pose7[t])
        t_obj_g = compute_causal_goal_pose(
            tgt_pose7[t],
            tgt_pose7[0],
            dest_pose7[t],
            pick_lift_goal_m=pick_lift_goal_m,
        )
        ext_geo_hw = (
            int(cam_arrays[ext_cam]["seg"].shape[1]),
            int(cam_arrays[ext_cam]["seg"].shape[2]),
        )
        rgb, intr, ee2cam = _build_3view_inputs(
            ext_rgb=decoded_rgb[ext_cam][t],
            wrist_prev_rgb=decoded_rgb["wrist"][t_prev],
            wrist_cur_rgb=decoded_rgb["wrist"][t],
            ext_intr=_load_intrinsics(cam_arrays[ext_cam]["intrinsics"], t),
            wrist_prev_intr=_load_intrinsics(cam_arrays["wrist"]["intrinsics"], t_prev),
            wrist_cur_intr=_load_intrinsics(cam_arrays["wrist"]["intrinsics"], t),
            ext_c2b=cam_arrays[ext_cam]["cam2base_cv"][t],
            wrist_prev_c2b=cam_arrays["wrist"]["cam2base_cv"][t_prev],
            wrist_cur_c2b=cam_arrays["wrist"]["cam2base_cv"][t],
            t_ee=t_ee,
            geo_hw_ext=ext_geo_hw,
            geo_hw_wrist=wrist_geo_hw,
            target_hw=target_hw,
        )
        seg_ext = _resize_mask_nearest(cam_arrays[ext_cam]["seg"][t], target_hw)
        seg_wrist = _resize_mask_nearest(cam_arrays["wrist"]["seg"][t], target_hw)
        active_masks = np.stack(
            (seg_ext == SEG_TARGET, seg_wrist == SEG_TARGET), axis=0
        )
        dest_masks = np.stack((seg_ext == SEG_DEST, seg_wrist == SEG_DEST), axis=0)

        ray_tokens: np.ndarray | None = None
        ray_valid: np.ndarray | None = None
        if v2_interface:
            ray_tokens, ray_valid = extract_calibrated_ray_tokens(
                active_masks,
                intr[[0, 2]],
                ee2cam[[0, 2]],
                num_rays=num_rays,
                is_wrist_flags=(False, True),
                dest_masks=dest_masks,
            )
            state, state_mask = build_v2_causal_state(
                t,
                t_ee,
                ee_pose7[:, :3],
                grip_width_m,
                state_masks_raw,
                actions_raw,
                max_gripper_width_m=max_gripper_width_m,
                upright_lock=upright_lock,
                has_dest=bool(np.isfinite(dest_pose7[t, :3]).all()),
                is_push=(task_intent in _PUSH_TASK_INTENTS),
            )
        else:
            g_ee = (-t_ee[:3, :3][2, :]).astype(np.float32)
            grip_valid = bool(
                state_masks_raw[t, -1] > 0.5 and np.isfinite(grip_width_m[t])
            )
            grip_norm = (
                float(np.clip(grip_width_m[t] / float(max_gripper_width_m), 0.0, 1.0))
                if grip_valid
                else 0.0
            )
            state = np.array(
                [g_ee[0], g_ee[1], g_ee[2], grip_norm, upright_lock], dtype=np.float32
            )
            state_mask = np.array(
                [1.0, 1.0, 1.0, 1.0 if grip_valid else 0.0, 1.0], dtype=np.float32
            )
        items.append(
            _StageCStepItem(
                dataset_idx=dataset_idx,
                out_path=out_path,
                ext_cam=ext_cam,
                contact_mode=int(contact_modes[t]),
                rgb=rgb,
                intrinsics=intr,
                ee2cam=ee2cam,
                active_masks=active_masks,
                dest_masks=dest_masks,
                state=state,
                state_mask=state_mask,
                actions=actions_10,
                action_mask=action_mask,
                t_ee=t_ee,
                t_obj_0=t_obj_0,
                t_obj_g=t_obj_g,
                ray_tokens=ray_tokens,
                ray_valid=ray_valid,
            )
        )
    return items, None


@torch.no_grad()
def _infer_and_pack_batch(
    model: GeoExpert,
    batch_items: list[_StageCStepItem],
    *,
    grid: VoxelGrid,
    device: torch.device,
    use_amp: bool,
    max_points: int,
    depth_tol_voxels: float,
    min_active_points: int,
    v2_interface: bool = False,
) -> tuple[list[tuple[Path, dict[str, np.ndarray]]], dict[str, Any]]:
    """Run batched ``GeoExpert`` inference, lift masks, attach causal flow, and pack."""
    rgb_np = np.stack([it.rgb for it in batch_items], axis=0)  # [B, 3, H, W, 3]
    intr_np = np.stack([it.intrinsics for it in batch_items], axis=0)  # [B, 3, 4]
    ee2cam_np = np.stack([it.ee2cam for it in batch_items], axis=0)  # [B, 3, 4, 4]
    act_np = np.stack([it.active_masks for it in batch_items], axis=0)  # [B, 2, H, W]
    dst_np = np.stack([it.dest_masks for it in batch_items], axis=0)  # [B, 2, H, W]

    rgb_t = (
        torch.from_numpy(np.ascontiguousarray(rgb_np.transpose(0, 1, 4, 2, 3)))
        .to(device=device, dtype=torch.float32, non_blocking=True)
        .div_(255.0)
    )
    intr_t = torch.from_numpy(intr_np).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    ee2cam_t = torch.from_numpy(ee2cam_np).to(
        device=device, dtype=torch.float32, non_blocking=True
    )

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        preds = model(rgb_t, intr_t, ee2cam_t, grid=grid)

    occ_hat = preds["occ_logits"].detach().argmax(dim=1).to(torch.uint8)
    # Time-t mask lifting strictly uses [ext(t), wrist(t)] (view indices 0 and 2).
    view_idx = torch.tensor([0, 2], device=device, dtype=torch.long)
    act_t = torch.from_numpy(act_np).to(device=device, non_blocking=True)
    dst_t = torch.from_numpy(dst_np).to(device=device, non_blocking=True)
    lifted = lift_visible_masks_to_surface(
        occ_hat,
        act_t,
        intr_t.index_select(1, view_idx),
        ee2cam_t.index_select(1, view_idx),
        grid=grid,
        dest_mask=dst_t,
        depth_tol_voxels=depth_tol_voxels,
        min_depth_m=model.config.min_depth_m,
    )
    fw = export_discrete_interface(
        preds["occ_logits"],
        preds["subcell_offset"],
        preds["normal_ee"],
        grid=grid,
        semantic_label=lifted["semantic_label"],
        num_surfels=max_points,
        pos_quantum_m=POS_QUANTUM_M,
    )

    occ_out = fw["occ_grid"].cpu().numpy()
    pts_out = fw["surfels"].cpu().numpy()
    msk_out = fw["surfel_mask"].cpu().numpy()

    occ_origin = np.asarray(grid.origin, dtype=np.float64)
    occ_voxel_size = np.float64(grid.voxel_size)

    writes: list[tuple[Path, dict[str, np.ndarray]]] = []
    mode_counts: Counter[int] = Counter()
    ext_counts: Counter[str] = Counter()
    ds_counts: Counter[int] = Counter()
    active_counts: list[int] = []
    surface_counts: list[int] = []

    for bi, item in enumerate(batch_items):
        points = pts_out[bi].copy()
        valid_mask = msk_out[bi].copy()
        occ_grid = occ_out[bi]

        n_active = int(np.sum(valid_mask & (points[:, 7] > 0.5)))
        if v2_interface:
            n_rays_valid = (
                int(item.ray_valid.sum()) if item.ray_valid is not None else 0
            )
            if n_active < int(min_active_points) and n_rays_valid < 2:
                continue
        elif n_active < int(min_active_points):
            continue

        act_valid = points[:, 7] * valid_mask.astype(np.float32)
        points[:, 8:11] = compute_surface_goal_flow(
            points[:, 0:3],
            item.t_ee,
            item.t_obj_0,
            item.t_obj_g,
            active_mask=act_valid,
        )
        if v2_interface:
            points[:, 6] = 0.0
            points[:, 11] = 0.0
        else:
            points[:, 11] = np.where(
                act_valid > 0.5, float(item.contact_mode), 0.0
            ).astype(np.float32)
        points[~valid_mask] = 0.0

        payload: dict[str, np.ndarray] = {
            "points": points,
            "valid_mask": valid_mask,
            "occ_grid": occ_grid,
            "occ_origin": occ_origin,
            "occ_voxel_size_m": occ_voxel_size,
            "state": item.state,
            "state_mask": item.state_mask,
            "actions": item.actions,
            "action_mask": item.action_mask,
            "ee_pose_base": item.t_ee.astype(np.float32),
            "obj_pose_t_base": item.t_obj_0.astype(np.float32),
            "obj_pose_goal_base": item.t_obj_g.astype(np.float32),
        }
        if v2_interface and item.ray_tokens is not None and item.ray_valid is not None:
            payload["ray_tokens"] = item.ray_tokens
            payload["ray_valid"] = item.ray_valid
        writes.append((item.out_path, payload))
        mode_counts[item.contact_mode] += 1
        ext_counts[item.ext_cam] += 1
        ds_counts[item.dataset_idx] += 1
        active_counts.append(n_active)
        surface_counts.append(int(np.sum(occ_grid == OCC_SURFACE)))

    stats = {
        "mode_counts": mode_counts,
        "ext_counts": ext_counts,
        "ds_counts": ds_counts,
        "active_counts": active_counts,
        "surface_counts": surface_counts,
    }
    return writes, stats


def _merge_stagec_shard_manifests(
    out_root: Path, num_shards: int
) -> dict[str, Any] | None:
    """Merge completed per-GPU shard manifests into ``out_root/manifest.json``."""
    shard_paths = [
        out_root / f"manifest_shard_{idx:02d}_of_{num_shards:02d}.json"
        for idx in range(num_shards)
    ]
    if not all(p.is_file() for p in shard_paths):
        return None
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in shard_paths]
    base = dict(parts[0])
    for idx, part in enumerate(parts[1:], start=1):
        for key in _MERGE_MATCH_KEYS:
            if part.get(key) != base.get(key):
                raise ValueError(
                    f"Shard manifest mismatch on {key!r}: shard 0 has "
                    f"{base.get(key)!r}, shard {idx} has {part.get(key)!r}"
                )
    ds_by_idx: dict[int, dict[str, Any]] = {}
    mode_totals: Counter[str] = Counter()
    ext_totals: Counter[str] = Counter()
    total_conv = total_skip = total_samp = 0
    act_sum = surf_sum = zero_act = 0
    act_min: int | None = None
    act_max = 0
    surf_min: int | None = None
    surf_max = 0

    for part in parts:
        total_conv += int(part["total_episodes_converted"])
        total_skip += int(part["total_episodes_skipped"])
        n_s = int(part["total_samples"])
        total_samp += n_s
        for k, v in part.get("contact_mode_counts", {}).items():
            mode_totals[str(k)] += int(v)
        for k, v in part.get("ext_camera_counts", {}).items():
            ext_totals[str(k)] += int(v)
        for ds in part.get("datasets", []):
            idx = int(ds["dataset_idx"])
            if idx not in ds_by_idx:
                ds_by_idx[idx] = {
                    **ds,
                    "episodes_converted": 0,
                    "episodes_skipped": 0,
                    "samples_written": 0,
                }
            ds_by_idx[idx]["episodes_converted"] += int(ds["episodes_converted"])
            ds_by_idx[idx]["episodes_skipped"] += int(ds["episodes_skipped"])
            ds_by_idx[idx]["samples_written"] += int(ds["samples_written"])
        if n_s > 0:
            ast = part["active_points_stats"]
            act_sum += int(ast["sum"])
            act_min = (
                int(ast["min"]) if act_min is None else min(act_min, int(ast["min"]))
            )
            act_max = max(act_max, int(ast["max"]))
            zero_act += int(ast["zero_active_samples"])
            sst = part["surface_voxels_stats"]
            surf_sum += int(sst["sum"])
            surf_min = (
                int(sst["min"]) if surf_min is None else min(surf_min, int(sst["min"]))
            )
            surf_max = max(surf_max, int(sst["max"]))

    merged = {
        **base,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "shard_index": None,
        "num_shards": num_shards,
        "total_episodes_converted": total_conv,
        "total_episodes_skipped": total_skip,
        "total_samples": total_samp,
        "contact_mode_counts": {
            str(i): int(mode_totals.get(str(i), 0)) for i in range(4)
        },
        "ext_camera_counts": {
            "primary": int(ext_totals.get("primary", 0)),
            "auxiliary": int(ext_totals.get("auxiliary", 0)),
        },
        "active_points_stats": {
            "sum": act_sum,
            "mean": round(act_sum / max(total_samp, 1), 2),
            "min": int(act_min) if act_min is not None else 0,
            "max": int(act_max),
            "zero_active_samples": int(zero_act),
        },
        "surface_voxels_stats": {
            "sum": surf_sum,
            "mean": round(surf_sum / max(total_samp, 1), 2),
            "min": int(surf_min) if surf_min is not None else 0,
            "max": int(surf_max),
        },
        "datasets": [ds_by_idx[k] for k in sorted(ds_by_idx)],
        "elapsed_s": round(max(float(p["elapsed_s"]) for p in parts), 2),
    }
    _atomic_write_text(out_root / "manifest.json", json.dumps(merged, indent=2) + "\n")
    return merged


def predict_stagec_shards(
    dataset_dirs: list[Path],
    output_dir: Path,
    geo_expert_ckpt: Path,
    *,
    task_modes: list[str] | None = None,
    dinov2_model_path: str | None = None,
    hw: tuple[int, int] = DEFAULT_HW,
    wrist_parallax_dt: int = DEFAULT_WRIST_PARALLAX_DT,
    max_points: int = 2048,
    depth_tol_voxels: float = 1.0,
    pick_lift_goal_m: float = DEFAULT_PICK_LIFT_GOAL_M,
    action_horizon: int = 8,
    sample_stride: int = 1,
    include_hold_steps: bool = False,
    min_active_points: int = 0,
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
    max_episodes_per_dataset: int | None = None,
    samples_per_subdir: int = 1000,
    shard_index: int = 0,
    num_shards: int = 1,
    batch_size: int = 16,
    device_str: str = "cuda:0",
    precision: str = "bf16",
    num_io_workers: int = 4,
    skip_existing: bool = False,
    seed: int = 42,
    v2_interface: bool = False,
    num_rays: int = DEFAULT_NUM_RAYS,
) -> dict[str, Any]:
    """Generate Stage C Phase 2 predicted ``(G_hat, S_hat)`` shards via Stage B ``GeoExpert``."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(
            f"Expected 0 <= shard_index ({shard_index}) < num_shards ({num_shards})"
        )
    if batch_size < 1:
        raise ValueError(f"Expected positive batch_size, got {batch_size}")

    t0 = time.monotonic()
    out_root = output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if num_shards > 1:
        stale_manifest = (
            out_root / f"manifest_shard_{shard_index:02d}_of_{num_shards:02d}.json"
        )
        stale_manifest.unlink(missing_ok=True)
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda" and precision == "bf16"

    model, cfg = load_geo_expert(
        geo_expert_ckpt, device, dinov2_model_path=dinov2_model_path
    )
    grid = cfg.grid
    target_hw = (int(hw[0]), int(hw[1]))
    resolved_modes = _resolve_task_modes(dataset_dirs, task_modes)

    all_tasks: list[dict[str, Any]] = []
    ds_meta: list[dict[str, Any]] = []
    for ds_idx, (ds_dir, mode) in enumerate(zip(dataset_dirs, resolved_modes)):
        ds_resolved = ds_dir.expanduser().resolve()
        episodes = discover_episode_dirs(ds_resolved)
        if max_episodes_per_dataset is not None:
            episodes = episodes[: int(max_episodes_per_dataset)]
        ep_prompts = load_dataset_episode_prompts(ds_resolved)
        ds_tag = f"ds{ds_idx:02d}_{mode}"
        ds_meta.append(
            {
                "dataset_idx": ds_idx,
                "dataset_dir": str(ds_resolved),
                "dataset_tag": ds_tag,
                "task_mode": mode,
                "episodes_found": len(episodes),
                "episodes_converted": 0,
                "episodes_skipped": 0,
                "samples_written": 0,
            }
        )
        for ep_idx, ep_dir in enumerate(episodes):
            all_tasks.append(
                {
                    "episode_dir": ep_dir,
                    "dataset_tag": ds_tag,
                    "dataset_idx": ds_idx,
                    "episode_idx": ep_idx,
                    "task_mode": mode,
                    "episode_meta": ep_prompts.get(ep_dir.name),
                }
            )

    if not all_tasks:
        raise FileNotFoundError(
            f"No valid episodes (geometry_gt.npz + episode.parquet) found under {dataset_dirs}"
        )

    shard_tasks = [
        task for gi, task in enumerate(all_tasks) if gi % num_shards == shard_index
    ]

    mode_totals: Counter[int] = Counter()
    ext_totals: Counter[str] = Counter()
    total_converted = 0
    total_skipped = 0
    total_samples = 0
    active_sum = 0
    active_min: int | None = None
    active_max = 0
    zero_active = 0
    surf_sum = 0
    surf_min: int | None = None
    surf_max = 0

    pending: list[_StageCStepItem] = []
    write_futures: list[Future[None]] = []
    writer_pool = (
        ThreadPoolExecutor(max_workers=int(num_io_workers))
        if int(num_io_workers) > 0
        else None
    )

    def _drain_writes(limit: int = 0) -> None:
        while len(write_futures) > limit:
            write_futures.pop(0).result()

    def _flush_batch(items: list[_StageCStepItem]) -> None:
        nonlocal total_samples, active_sum, active_min, active_max, zero_active
        nonlocal surf_sum, surf_min, surf_max
        writes, stats = _infer_and_pack_batch(
            model,
            items,
            grid=grid,
            device=device,
            use_amp=use_amp,
            max_points=max_points,
            depth_tol_voxels=depth_tol_voxels,
            min_active_points=min_active_points,
            v2_interface=v2_interface,
        )
        for path, payload in writes:
            if writer_pool is not None:
                write_futures.append(
                    writer_pool.submit(_atomic_save_npz, path, payload)
                )
            else:
                _atomic_save_npz(path, payload)
        if writer_pool is not None:
            _drain_writes(limit=max(batch_size * 4, 64))

        n_w = len(writes)
        total_samples += n_w
        mode_totals.update(stats["mode_counts"])
        ext_totals.update(stats["ext_counts"])
        for d_idx, cnt in stats["ds_counts"].items():
            ds_meta[d_idx]["samples_written"] += int(cnt)
        for n_act in stats["active_counts"]:
            active_sum += n_act
            active_min = n_act if active_min is None else min(active_min, n_act)
            active_max = max(active_max, n_act)
            if n_act == 0:
                zero_active += 1
        for n_surf in stats["surface_counts"]:
            surf_sum += n_surf
            surf_min = n_surf if surf_min is None else min(surf_min, n_surf)
            surf_max = max(surf_max, n_surf)

    try:
        for done_ep, task in enumerate(shard_tasks, start=1):
            items, skip_reason = _prepare_stagec_episode(
                task["episode_dir"],
                output_dir=out_root,
                dataset_tag=task["dataset_tag"],
                dataset_idx=task["dataset_idx"],
                episode_idx=task["episode_idx"],
                task_mode=task["task_mode"],
                target_hw=target_hw,
                wrist_parallax_dt=wrist_parallax_dt,
                pick_lift_goal_m=pick_lift_goal_m,
                action_horizon=action_horizon,
                sample_stride=sample_stride,
                include_hold_steps=include_hold_steps,
                max_gripper_width_m=max_gripper_width_m,
                samples_per_subdir=samples_per_subdir,
                base_seed=seed,
                episode_meta=task["episode_meta"],
                skip_existing=skip_existing,
                v2_interface=v2_interface,
                num_rays=num_rays,
            )
            if skip_reason is not None:
                ds_meta[task["dataset_idx"]]["episodes_skipped"] += 1
                total_skipped += 1
            else:
                ds_meta[task["dataset_idx"]]["episodes_converted"] += 1
                total_converted += 1
                pending.extend(items)
                while len(pending) >= batch_size:
                    _flush_batch(pending[:batch_size])
                    pending = pending[batch_size:]

            if done_ep % 200 == 0 or done_ep == len(shard_tasks):
                elapsed = time.monotonic() - t0
                rate = total_samples / max(elapsed, 1e-6)
                print(
                    f"[predict-stagec shard {shard_index}/{num_shards}] "
                    f"episodes={done_ep}/{len(shard_tasks)} samples={total_samples} "
                    f"({rate:.1f} samp/s) elapsed={elapsed:.1f}s",
                    flush=True,
                )

        if pending:
            _flush_batch(pending)
            pending.clear()
        _drain_writes(limit=0)
    finally:
        if writer_pool is not None:
            writer_pool.shutdown(wait=True)

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "source_type": "geo_expert_predicted",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "geo_expert_ckpt": str(Path(geo_expert_ckpt).expanduser().resolve()),
        "causal_goal_source": "dest_pose_base_or_initial_z_lift",
        "grid_origin": list(grid.origin),
        "grid_voxel_size_m": float(grid.voxel_size),
        "grid_dims": list(grid.dims),
        "orig_hw": list(target_hw),
        "wrist_parallax_dt": int(wrist_parallax_dt),
        "max_points": int(max_points),
        "pos_quantum_m": float(POS_QUANTUM_M),
        "action_horizon": int(action_horizon),
        "action_representation": EE_LOCAL_REPRESENTATION,
        "pick_lift_goal_m": float(pick_lift_goal_m),
        "sample_stride": int(sample_stride),
        "include_hold_steps": bool(include_hold_steps),
        "max_gripper_width_m": float(max_gripper_width_m),
        "v2_interface": bool(v2_interface),
        "num_rays": int(num_rays) if v2_interface else 0,
        "state_dim": int(V2_STATE_DIM) if v2_interface else 5,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "seed": int(seed),
        "total_episodes_converted": total_converted,
        "total_episodes_skipped": total_skipped,
        "total_samples": total_samples,
        "contact_mode_counts": {str(i): int(mode_totals.get(i, 0)) for i in range(4)},
        "ext_camera_counts": {
            "primary": int(ext_totals.get("primary", 0)),
            "auxiliary": int(ext_totals.get("auxiliary", 0)),
        },
        "active_points_stats": {
            "sum": int(active_sum),
            "mean": round(active_sum / max(total_samples, 1), 2),
            "min": int(active_min) if active_min is not None else 0,
            "max": int(active_max),
            "zero_active_samples": int(zero_active),
        },
        "surface_voxels_stats": {
            "sum": int(surf_sum),
            "mean": round(surf_sum / max(total_samples, 1), 2),
            "min": int(surf_min) if surf_min is not None else 0,
            "max": int(surf_max),
        },
        "datasets": ds_meta,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if num_shards == 1:
        _atomic_write_text(
            out_root / "manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
        return manifest

    shard_manifest_path = (
        out_root / f"manifest_shard_{shard_index:02d}_of_{num_shards:02d}.json"
    )
    _atomic_write_text(shard_manifest_path, json.dumps(manifest, indent=2) + "\n")
    merged = _merge_stagec_shard_manifests(out_root, num_shards)
    return merged if merged is not None else manifest


# ---------------------------------------------------------------------------
# Subcommand 2: export-stageb
# ---------------------------------------------------------------------------


def _episode_is_val(
    dataset_tag: str, episode_name: str, val_ratio: float, seed: int
) -> bool:
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.blake2b(
        f"stageb_split:{seed}:{dataset_tag}:{episode_name}".encode(), digest_size=8
    ).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    return u < val_ratio


def _select_stageb_timesteps(
    valid_steps: list[int],
    *,
    frames_per_episode: int,
    sample_stride: int,
    wrist_parallax_dt: int,
) -> list[int]:
    if not valid_steps:
        return []
    if frames_per_episode > 0:
        prefer = [t for t in valid_steps if t >= wrist_parallax_dt]
        pool = prefer if len(prefer) >= frames_per_episode else valid_steps
        if len(pool) <= frames_per_episode:
            return pool
        idx = np.round(np.linspace(0, len(pool) - 1, frames_per_episode)).astype(
            np.int64
        )
        return [pool[int(i)] for i in np.unique(idx)]
    stride = max(1, int(sample_stride))
    return valid_steps[::stride]


def _export_stageb_episode(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: export selected frames from one ``vla_sim_datagen`` episode to Stage B ``.npz``."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    episode_dir = Path(task["episode_dir"])
    out_root = Path(task["output_dir"])
    ep_name = episode_dir.name
    ds_idx = int(task["dataset_idx"])
    ds_tag = str(task["dataset_tag"])
    mode = str(task["task_mode"])
    split = str(task["split"])
    grid = VoxelGrid(
        origin=tuple(float(v) for v in task["grid_origin"]),
        voxel_size=float(task["voxel_size"]),
        dims=tuple(int(v) for v in task["grid_dims"]),
    )
    target_hw = (int(task["hw"][0]), int(task["hw"][1]))
    dt = max(0, int(task["wrist_parallax_dt"]))
    min_surface = int(task["min_surface_voxels"])
    jitter_deg = float(task["jitter_deg"])
    jitter_cm = float(task["jitter_cm"])
    base_seed = int(task["seed"])

    geo_res = _load_episode_geometry(episode_dir / "geometry_gt.npz", expected_len=None)
    if isinstance(geo_res, str):
        return {
            "dataset_idx": ds_idx,
            "skipped": True,
            "reason": geo_res,
            "records": [],
        }

    t_len: int = geo_res["t_len"]
    ee_pose7: np.ndarray = geo_res["ee_pose7"]
    tgt_pose7: np.ndarray = geo_res["tgt_pose7"]
    cam_arrays: dict[str, dict[str, np.ndarray]] = geo_res["cam_arrays"]
    ext_choices: list[str] = geo_res["ext_choices"]

    holds = np.zeros((t_len,), dtype=bool)
    pq_path = episode_dir / "episode.parquet"
    if pq_path.is_file() and not bool(task["include_hold_steps"]):
        try:
            tbl = pq.read_table(pq_path, columns=["source.post_policy_hold"])
            arr = np.asarray(tbl["source.post_policy_hold"].to_pylist(), dtype=bool)
            if arr.shape == (t_len,):
                holds = arr
        except Exception:  # noqa: BLE001
            pass

    wrist_vid = resolve_camera_video_path(episode_dir, "wrist")
    if wrist_vid is None:
        return {
            "dataset_idx": ds_idx,
            "skipped": True,
            "reason": "missing_video_file: wrist",
            "records": [],
        }
    video_paths: dict[str, Path] = {"wrist": wrist_vid}
    valid_ext_choices: list[str] = []
    for cam in ext_choices:
        vp = resolve_camera_video_path(episode_dir, cam)
        if vp is not None:
            video_paths[cam] = vp
            valid_ext_choices.append(cam)
    if not valid_ext_choices:
        return {
            "dataset_idx": ds_idx,
            "skipped": True,
            "reason": "missing_video_file: external",
            "records": [],
        }

    valid_steps = [
        t
        for t in range(t_len)
        if not bool(holds[t])
        and np.isfinite(ee_pose7[t]).all()
        and np.linalg.norm(ee_pose7[t, 3:7]) > 1e-6
    ]
    chosen_steps = _select_stageb_timesteps(
        valid_steps,
        frames_per_episode=int(task["frames_per_episode"]),
        sample_stride=int(task["sample_stride"]),
        wrist_parallax_dt=dt,
    )
    if not chosen_steps:
        return {"dataset_idx": ds_idx, "skipped": False, "records": []}

    frames_needed: dict[str, set[int]] = {cam: set() for cam in video_paths}
    step_ext: dict[int, tuple[str, int]] = {}
    for t in chosen_steps:
        step_rng = np.random.default_rng(
            _deterministic_seed(base_seed, ds_idx, ep_name, t)
        )
        ext_cam = valid_ext_choices[int(step_rng.integers(0, len(valid_ext_choices)))]
        t_prev = max(0, t - dt)
        step_ext[t] = (ext_cam, t_prev)
        frames_needed[ext_cam].add(t)
        frames_needed["wrist"].add(t_prev)
        frames_needed["wrist"].add(t)

    decoded_rgb: dict[str, dict[int, np.ndarray]] = {}
    for cam, idxs in frames_needed.items():
        if not idxs:
            continue
        try:
            decoded_rgb[cam] = decode_mp4_frames(
                video_paths[cam], idxs, target_hw=target_hw
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "dataset_idx": ds_idx,
                "skipped": True,
                "reason": f"video_decode_error({cam}): {exc}",
                "records": [],
            }

    est_per_ep = max(1, len(chosen_steps))
    bucket_div = max(1, int(task["samples_per_subdir"]) // est_per_ep)
    bucket_id = int(task["episode_idx"]) // max(1, bucket_div)
    sample_dir = out_root / "samples" / ds_tag / f"shard_{bucket_id:04d}"

    wrist_geo_hw = (
        int(cam_arrays["wrist"]["depth_mm"].shape[1]),
        int(cam_arrays["wrist"]["depth_mm"].shape[2]),
    )
    table_z_est = float(tgt_pose7[0, 2]) if np.isfinite(tgt_pose7[0, 2]) else 0.0

    records: list[dict[str, Any]] = []
    for t in chosen_steps:
        ext_cam, t_prev = step_ext[t]
        t_ee = pose7_to_se3(ee_pose7[t])
        ext_geo_hw = (
            int(cam_arrays[ext_cam]["depth_mm"].shape[1]),
            int(cam_arrays[ext_cam]["depth_mm"].shape[2]),
        )
        ext_intr_geo = _load_intrinsics(cam_arrays[ext_cam]["intrinsics"], t)
        w_prev_intr_geo = _load_intrinsics(cam_arrays["wrist"]["intrinsics"], t_prev)
        w_cur_intr_geo = _load_intrinsics(cam_arrays["wrist"]["intrinsics"], t)

        rgb, intr_target, ee2cam = _build_3view_inputs(
            ext_rgb=decoded_rgb[ext_cam][t],
            wrist_prev_rgb=decoded_rgb["wrist"][t_prev],
            wrist_cur_rgb=decoded_rgb["wrist"][t],
            ext_intr=ext_intr_geo,
            wrist_prev_intr=w_prev_intr_geo,
            wrist_cur_intr=w_cur_intr_geo,
            ext_c2b=cam_arrays[ext_cam]["cam2base_cv"][t],
            wrist_prev_c2b=cam_arrays["wrist"]["cam2base_cv"][t_prev],
            wrist_cur_c2b=cam_arrays["wrist"]["cam2base_cv"][t],
            t_ee=t_ee,
            geo_hw_ext=ext_geo_hw,
            geo_hw_wrist=wrist_geo_hw,
            target_hw=target_hw,
        )

        # Always build z-buffer GT strictly from current-time views [ext(t), wrist(t)]
        # so wrist(t_prev) never projects moved robot/object pixels as ghost surfaces.
        ext_depth_m = cam_arrays[ext_cam]["depth_mm"][t].astype(np.float32) * 1e-3
        wrist_depth_m = cam_arrays["wrist"]["depth_mm"][t].astype(np.float32) * 1e-3
        if ext_geo_hw != wrist_geo_hw:
            wh, ww = wrist_geo_hw
            ext_depth_m = cv2.resize(
                ext_depth_m, (ww, wh), interpolation=cv2.INTER_NEAREST
            )
            ext_intr_gt = scale_intrinsics(ext_intr_geo, ext_geo_hw, wrist_geo_hw)
        else:
            ext_intr_gt = ext_intr_geo
        depths_gt = np.stack((ext_depth_m, wrist_depth_m), axis=0)
        intr_gt = np.stack((ext_intr_gt, w_cur_intr_geo), axis=0)
        ee2cam_gt = ee2cam[[0, 2]]

        labels = build_zbuffer_voxel_labels(depths_gt, intr_gt, ee2cam_gt, grid)
        n_surf = int(labels["surface_flat_idx"].shape[0])
        if n_surf < min_surface:
            continue

        jit_rng = np.random.default_rng(
            _deterministic_seed(base_seed + 7919, ds_idx, ep_name, t)
        )
        ee2cam_jit = apply_extrinsic_jitter(
            ee2cam, jit_rng, max_rot_deg=jitter_deg, max_trans_cm=jitter_cm
        )

        out_path = sample_dir / f"{ep_name}_t{t:04d}.npz"
        _atomic_save_npz(
            out_path,
            {
                "rgb": rgb,
                "intrinsics": intr_target,
                "ee2cam": ee2cam,
                "ee2cam_jittered": ee2cam_jit,
                "occ_gt": labels["occ_gt"],
                "surface_flat_idx": labels["surface_flat_idx"],
                "surface_subcell": labels["surface_subcell"],
                "surface_normal": labels["surface_normal"],
                "table_z_m": np.float32(table_z_est),
            },
        )
        records.append(
            {
                "file": str(out_path.relative_to(out_root)),
                "split": split,
                "n_surface": n_surf,
                "target_kind": mode,
                "source": ds_tag,
                "table_z_m": round(table_z_est, 4),
            }
        )

    return {"dataset_idx": ds_idx, "skipped": False, "records": records}


def _load_and_validate_base_stageb(
    base_dir: Path,
    grid: VoxelGrid,
    target_hw: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load an existing Stage B ``manifest.json`` and resolve entries to absolute paths."""
    resolved_base = base_dir.expanduser().resolve()
    manifest_path = resolved_base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Stage B manifest.json at {manifest_path}")
    base = json.loads(manifest_path.read_text(encoding="utf-8"))

    base_origin = tuple(float(v) for v in base["grid_origin"])
    base_vs = float(base["voxel_size"])
    base_dims = tuple(int(v) for v in base["grid_dims"])
    if (
        not np.allclose(base_origin, grid.origin, atol=1e-6)
        or not math.isclose(base_vs, grid.voxel_size, abs_tol=1e-6)
        or base_dims != grid.dims
    ):
        raise ValueError(
            "Grid mismatch with --merge-with-stageb-dir: "
            f"base=({base_origin}, {base_vs}, {base_dims}) vs "
            f"export=({grid.origin}, {grid.voxel_size}, {grid.dims})"
        )
    if int(base.get("num_views", 0)) != 3:
        raise ValueError(
            "View-count mismatch with --merge-with-stageb-dir: "
            f"base num_views={base.get('num_views')!r} (expected 3)"
        )
    if "orig_hw" in base:
        base_hw = (int(base["orig_hw"][0]), int(base["orig_hw"][1]))
        if base_hw != target_hw:
            raise ValueError(
                f"Resolution mismatch with --merge-with-stageb-dir: "
                f"base={base_hw} vs export={target_hw}"
            )

    def _resolve_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in entries:
            abs_file = str((resolved_base / rec["file"]).resolve())
            out.append(
                {
                    **rec,
                    "file": abs_file,
                    "source": rec.get("source", resolved_base.name),
                }
            )
        return out

    shift_pairs: list[dict[str, Any]] = []
    for pair in base.get("shift15_pairs", []):
        resolved_pair = dict(pair)
        for key in ("dz0", "dz15"):
            if key in resolved_pair:
                resolved_pair[key] = str((resolved_base / resolved_pair[key]).resolve())
        shift_pairs.append(resolved_pair)

    return (
        _resolve_entries(base.get("train", [])),
        _resolve_entries(base.get("val", [])),
        shift_pairs,
    )


def export_stageb_dataset(
    dataset_dirs: list[Path],
    output_dir: Path,
    *,
    task_modes: list[str] | None = None,
    grid_preset: str = "fine",
    hw: tuple[int, int] = DEFAULT_HW,
    wrist_parallax_dt: int = DEFAULT_WRIST_PARALLAX_DT,
    frames_per_episode: int = 4,
    sample_stride: int = 8,
    include_hold_steps: bool = False,
    min_surface_voxels: int = 120,
    val_ratio: float = 0.05,
    jitter_deg: float = 2.0,
    jitter_cm: float = 2.0,
    max_episodes_per_dataset: int | None = None,
    max_samples_per_dataset: int | None = None,
    samples_per_subdir: int = 1000,
    merge_with_stageb_dir: Path | None = None,
    num_workers: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Export multi-task ``vla_sim_datagen`` frames into Stage B ``GeoExpertDataset`` format."""
    t0 = time.monotonic()
    out_root = output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    grid = VoxelGrid.fine_grasp() if grid_preset == "fine" else VoxelGrid.coarse_reach()
    target_hw = (int(hw[0]), int(hw[1]))
    resolved_modes = _resolve_task_modes(dataset_dirs, task_modes)

    base_train: list[dict[str, Any]] = []
    base_val: list[dict[str, Any]] = []
    shift15_pairs: list[dict[str, Any]] = []
    if merge_with_stageb_dir is not None:
        base_train, base_val, shift15_pairs = _load_and_validate_base_stageb(
            merge_with_stageb_dir, grid, target_hw
        )

    tasks: list[dict[str, Any]] = []
    for ds_idx, (ds_dir, mode) in enumerate(zip(dataset_dirs, resolved_modes)):
        ds_resolved = ds_dir.expanduser().resolve()
        episodes = discover_episode_dirs(ds_resolved)
        if not episodes:
            continue
        ds_tag = f"ds{ds_idx:02d}_{mode}"
        rng = np.random.default_rng(seed + ds_idx * 10007)
        order = rng.permutation(len(episodes))
        episodes = [episodes[int(i)] for i in order]
        if max_episodes_per_dataset is not None:
            episodes = episodes[: int(max_episodes_per_dataset)]
        elif max_samples_per_dataset is not None and frames_per_episode > 0:
            est_eps = math.ceil(
                int(max_samples_per_dataset) / max(1, frames_per_episode)
            )
            episodes = episodes[
                : min(len(episodes), max(est_eps + 25, int(est_eps * 1.25)))
            ]

        for ep_idx, ep_dir in enumerate(episodes):
            split = (
                "val"
                if _episode_is_val(ds_tag, ep_dir.name, val_ratio, seed)
                else "train"
            )
            tasks.append(
                {
                    "episode_dir": str(ep_dir),
                    "output_dir": str(out_root),
                    "dataset_idx": ds_idx,
                    "dataset_tag": ds_tag,
                    "episode_idx": ep_idx,
                    "task_mode": mode,
                    "split": split,
                    "grid_origin": list(grid.origin),
                    "voxel_size": grid.voxel_size,
                    "grid_dims": list(grid.dims),
                    "hw": list(target_hw),
                    "wrist_parallax_dt": int(wrist_parallax_dt),
                    "frames_per_episode": int(frames_per_episode),
                    "sample_stride": int(sample_stride),
                    "include_hold_steps": bool(include_hold_steps),
                    "min_surface_voxels": int(min_surface_voxels),
                    "jitter_deg": float(jitter_deg),
                    "jitter_cm": float(jitter_cm),
                    "samples_per_subdir": int(samples_per_subdir),
                    "seed": int(seed),
                }
            )

    if not tasks:
        raise FileNotFoundError(
            f"No valid episodes (geometry_gt.npz + episode.parquet) found under {dataset_dirs}"
        )

    eff_workers = max(1, min(int(num_workers), len(tasks)))
    results: list[dict[str, Any]] = []
    if eff_workers == 1:
        results = [_export_stageb_episode(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_workers) as pool:
            for done_idx, res in enumerate(
                pool.imap_unordered(_export_stageb_episode, tasks, chunksize=4), start=1
            ):
                results.append(res)
                if done_idx % 200 == 0 or done_idx == len(tasks):
                    elapsed = time.monotonic() - t0
                    print(
                        f"[export-stageb] episodes={done_idx}/{len(tasks)} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    records_by_ds: dict[int, list[dict[str, Any]]] = {}
    skipped_eps = 0
    for res in results:
        if res.get("skipped"):
            skipped_eps += 1
            continue
        records_by_ds.setdefault(int(res["dataset_idx"]), []).extend(res["records"])

    new_train: list[dict[str, Any]] = []
    new_val: list[dict[str, Any]] = []
    per_source_counts: dict[str, dict[str, int]] = {}
    for ds_idx in sorted(records_by_ds):
        recs = sorted(records_by_ds[ds_idx], key=lambda r: r["file"])
        if max_samples_per_dataset is not None and len(recs) > int(
            max_samples_per_dataset
        ):
            keep = recs[: int(max_samples_per_dataset)]
            for drop in recs[int(max_samples_per_dataset) :]:
                (out_root / drop["file"]).unlink(missing_ok=True)
            recs = keep
        for rec in recs:
            src = str(rec["source"])
            per_source_counts.setdefault(src, {"train": 0, "val": 0})
            if rec["split"] == "val":
                new_val.append(rec)
                per_source_counts[src]["val"] += 1
            else:
                new_train.append(rec)
                per_source_counts[src]["train"] += 1

    if merge_with_stageb_dir is not None:
        base_name = merge_with_stageb_dir.expanduser().resolve().name
        per_source_counts[base_name] = {
            "train": len(base_train),
            "val": len(base_val),
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "grid_origin": list(grid.origin),
        "voxel_size": float(grid.voxel_size),
        "grid_dims": list(grid.dims),
        "orig_hw": list(target_hw),
        "num_views": 3,
        "wrist_parallax_dt": int(wrist_parallax_dt),
        "train": base_train + new_train,
        "val": base_val + new_val,
        "shift15_pairs": shift15_pairs,
        "merged_from": (
            str(merge_with_stageb_dir.expanduser().resolve())
            if merge_with_stageb_dir is not None
            else None
        ),
        "sources": per_source_counts,
        "episodes_skipped": skipped_eps,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    _atomic_write_text(
        out_root / "manifest.json", json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``predict-stagec`` and ``export-stageb`` subcommands."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: predict-stagec
    p_pred = subparsers.add_parser(
        "predict-stagec",
        help="Run Stage B GeoExpert offline inference to build Stage C Phase 2 shards.",
    )
    p_pred.add_argument("--dataset-dirs", type=Path, nargs="+", required=True)
    p_pred.add_argument("--output-dir", type=Path, required=True)
    p_pred.add_argument("--geo-expert-ckpt", type=Path, required=True)
    p_pred.add_argument("--task-modes", type=str, nargs="*", default=None)
    p_pred.add_argument("--dinov2-model-path", type=str, default=None)
    p_pred.add_argument("--hw", type=int, nargs=2, default=list(DEFAULT_HW))
    p_pred.add_argument(
        "--wrist-parallax-dt", type=int, default=DEFAULT_WRIST_PARALLAX_DT
    )
    p_pred.add_argument("--max-points", type=int, default=2048)
    p_pred.add_argument("--depth-tol-voxels", type=float, default=1.0)
    p_pred.add_argument(
        "--pick-lift-goal-m", type=float, default=DEFAULT_PICK_LIFT_GOAL_M
    )
    p_pred.add_argument("--action-horizon", type=int, default=8)
    p_pred.add_argument("--sample-stride", type=int, default=1)
    p_pred.add_argument("--include-hold-steps", action="store_true")
    p_pred.add_argument("--min-active-points", type=int, default=0)
    p_pred.add_argument(
        "--max-gripper-width-m", type=float, default=DEFAULT_MAX_GRIPPER_WIDTH_M
    )
    p_pred.add_argument("--max-episodes-per-dataset", type=int, default=None)
    p_pred.add_argument("--samples-per-subdir", type=int, default=1000)
    p_pred.add_argument("--shard-index", type=int, default=0)
    p_pred.add_argument("--num-shards", type=int, default=1)
    p_pred.add_argument("--batch-size", type=int, default=16)
    p_pred.add_argument("--device", type=str, default="cuda:0")
    p_pred.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_pred.add_argument("--num-io-workers", type=int, default=4)
    p_pred.add_argument("--skip-existing", action="store_true")
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.add_argument("--v2-interface", action="store_true")
    p_pred.add_argument("--num-rays", type=int, default=DEFAULT_NUM_RAYS)

    # Subcommand 2: export-stageb
    p_exp = subparsers.add_parser(
        "export-stageb",
        help="Export multi-task vla_sim_datagen frames to Stage B GeoExpertDataset format.",
    )
    p_exp.add_argument("--dataset-dirs", type=Path, nargs="+", required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--task-modes", type=str, nargs="*", default=None)
    p_exp.add_argument("--grid-preset", choices=("fine", "coarse"), default="fine")
    p_exp.add_argument("--hw", type=int, nargs=2, default=list(DEFAULT_HW))
    p_exp.add_argument(
        "--wrist-parallax-dt", type=int, default=DEFAULT_WRIST_PARALLAX_DT
    )
    p_exp.add_argument("--frames-per-episode", type=int, default=4)
    p_exp.add_argument("--sample-stride", type=int, default=8)
    p_exp.add_argument("--include-hold-steps", action="store_true")
    p_exp.add_argument("--min-surface-voxels", type=int, default=120)
    p_exp.add_argument("--val-ratio", type=float, default=0.05)
    p_exp.add_argument("--jitter-deg", type=float, default=2.0)
    p_exp.add_argument("--jitter-cm", type=float, default=2.0)
    p_exp.add_argument("--max-episodes-per-dataset", type=int, default=None)
    p_exp.add_argument("--max-samples-per-dataset", type=int, default=None)
    p_exp.add_argument("--samples-per-subdir", type=int, default=1000)
    p_exp.add_argument("--merge-with-stageb-dir", type=Path, default=None)
    p_exp.add_argument("--num-workers", type=int, default=16)
    p_exp.add_argument("--seed", type=int, default=42)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``predict-stagec`` and ``export-stageb``."""
    args = parse_args(argv)
    if args.command == "predict-stagec":
        manifest = predict_stagec_shards(
            dataset_dirs=list(args.dataset_dirs),
            output_dir=args.output_dir,
            geo_expert_ckpt=args.geo_expert_ckpt,
            task_modes=args.task_modes,
            dinov2_model_path=args.dinov2_model_path,
            hw=(int(args.hw[0]), int(args.hw[1])),
            wrist_parallax_dt=args.wrist_parallax_dt,
            max_points=args.max_points,
            depth_tol_voxels=args.depth_tol_voxels,
            pick_lift_goal_m=args.pick_lift_goal_m,
            action_horizon=args.action_horizon,
            sample_stride=args.sample_stride,
            include_hold_steps=args.include_hold_steps,
            min_active_points=args.min_active_points,
            max_gripper_width_m=args.max_gripper_width_m,
            max_episodes_per_dataset=args.max_episodes_per_dataset,
            samples_per_subdir=args.samples_per_subdir,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            batch_size=args.batch_size,
            device_str=args.device,
            precision=args.precision,
            num_io_workers=args.num_io_workers,
            skip_existing=args.skip_existing,
            seed=args.seed,
            v2_interface=args.v2_interface,
            num_rays=args.num_rays,
        )
        print(
            f"[predict-stagec] DONE: episodes={manifest['total_episodes_converted']} "
            f"(skipped={manifest['total_episodes_skipped']}) "
            f"samples={manifest['total_samples']} "
            f"modes={manifest['contact_mode_counts']} "
            f"elapsed={manifest['elapsed_s']}s",
            flush=True,
        )
        return 0

    manifest = export_stageb_dataset(
        dataset_dirs=list(args.dataset_dirs),
        output_dir=args.output_dir,
        task_modes=args.task_modes,
        grid_preset=args.grid_preset,
        hw=(int(args.hw[0]), int(args.hw[1])),
        wrist_parallax_dt=args.wrist_parallax_dt,
        frames_per_episode=args.frames_per_episode,
        sample_stride=args.sample_stride,
        include_hold_steps=args.include_hold_steps,
        min_surface_voxels=args.min_surface_voxels,
        val_ratio=args.val_ratio,
        jitter_deg=args.jitter_deg,
        jitter_cm=args.jitter_cm,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        max_samples_per_dataset=args.max_samples_per_dataset,
        samples_per_subdir=args.samples_per_subdir,
        merge_with_stageb_dir=args.merge_with_stageb_dir,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(
        f"[export-stageb] DONE: train={len(manifest['train'])} "
        f"val={len(manifest['val'])} shift15={len(manifest['shift15_pairs'])} "
        f"skipped_eps={manifest['episodes_skipped']} elapsed={manifest['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
