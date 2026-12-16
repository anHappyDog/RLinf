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

"""Multi-process ``geometry_gt.npz`` + ``episode.parquet`` -> ``GeoActionShardDataset`` builder.

Converts multi-primitive ``vla_sim_datagen`` datasets (PnP, stacking, drawer, push, rim, pick)
into strictly causal, pure-3D EE-local ``(occ_grid, points, valid_mask, state, actions)`` ``.npz``
shards consumed directly by ``examples/sft/train_geo_action.py --oracle-data-dir <output_dir>``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.data.datasets.openpi_official.action_space import (  # noqa: E402
    EE_LOCAL_REPRESENTATION,
    encode_actions,
)
from rlinf.models.embodiment.geo_action import (  # noqa: E402
    CONTACT_APPROACH,
    CONTACT_GRASP_CARRY,
    CONTACT_PUSH_PRESS,
    CONTACT_RELEASE,
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    POINT_FEATURE_DIM,
    V2_STATE_DIM,
    compute_surface_goal_flow,
    extract_calibrated_ray_tokens,
)
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    SEM_ACTIVE,
    SEM_BACKGROUND,
    SEM_DEST,
    VoxelGrid,
    get_normal_codebook,
)

SEG_TARGET: int = 1
SEG_DEST: int = 2
POS_QUANTUM_M: float = 0.002
DEFAULT_MAX_GRIPPER_WIDTH_M: float = 0.0868
DEFAULT_PICK_LIFT_GOAL_M: float = 0.14
DEFAULT_NUM_RAYS: int = 32

TASK_MODE_ALIASES: dict[str, str] = {
    "pick": "pick_d16",
    "pick_d16": "pick_d16",
    "pick_single": "pick_d16",
    "pnp": "pnp_general",
    "pnp_general": "pnp_general",
    "stack": "stacking_blocks",
    "stacking": "stacking_blocks",
    "stacking_blocks": "stacking_blocks",
    "drawer": "drawer_open_close",
    "drawer_open_close": "drawer_open_close",
    "drawer_open": "drawer_open",
    "open_drawer": "drawer_open",
    "drawer_close": "drawer_close",
    "close_drawer": "drawer_close",
    "push": "push_to_target",
    "push_press": "push_to_target",
    "push_to_target": "push_to_target",
    "rim": "rim_grasp_pick",
    "rim_grasp": "rim_grasp_pick",
    "rim_grasp_pick": "rim_grasp_pick",
}
_PUSH_TASK_INTENTS = frozenset({"push_to_target", "drawer_close"})
_UPRIGHT_TASK_MODES = frozenset({"rim_grasp_pick"})
_REQUIRED_POSE_KEYS = ("ee_pose_base", "target_pose_base", "dest_pose_base")
_CAM_SUFFIXES = ("depth_mm", "seg", "cam2base_cv", "intrinsics")

_WORKER_VOX_EE: np.ndarray | None = None
_WORKER_CODEBOOK: np.ndarray | None = None


def quat_wxyz_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a 3x3 float64 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n2 = w * w + x * x + y * y + z * z
    if n2 <= 1e-12:
        raise ValueError(f"Near-zero quaternion norm: {quat_wxyz!r}")
    s = 2.0 / n2
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    xx, xy, xz = x * x * s, x * y * s, x * z * s
    yy, yz, zz = y * y * s, y * z * s, z * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def pose7_to_se3(pose7: np.ndarray) -> np.ndarray:
    """Convert ``[px, py, pz, qw, qx, qy, qz]`` into a 4x4 SE(3) matrix."""
    arr = np.asarray(pose7, dtype=np.float64).reshape(7)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_wxyz_to_mat(arr[3:7])
    mat[:3, 3] = arr[0:3]
    return mat


def se3_inv(mat: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid SE(3) transform."""
    arr = np.asarray(mat, dtype=np.float64)
    rot_t = arr[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ arr[:3, 3])
    return inv


def _normalize_rows(
    vecs: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    valid = norms[..., 0] > eps
    out = np.zeros_like(vecs, dtype=np.float64)
    out[valid] = vecs[valid] / norms[valid]
    return out, valid


def _morton_3d_np(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Compute canonical 3D Z-order (Morton) keys for non-negative integer coordinates."""

    def _part1by2(n: np.ndarray) -> np.ndarray:
        x = np.asarray(n, dtype=np.int64) & 0x3FF
        x = (x | (x << 16)) & 0x30000FF
        x = (x | (x << 8)) & 0x300F00F
        x = (x | (x << 4)) & 0x30C30C3
        x = (x | (x << 2)) & 0x9249249
        return x

    return _part1by2(ix) | (_part1by2(iy) << 1) | (_part1by2(iz) << 2)


def _stratified_morton_pick_np(
    cell_ijk: np.ndarray, sem_labels: np.ndarray, max_points: int
) -> np.ndarray:
    """Select up to ``max_points`` indices with canonical 3D Morton stratification."""
    m = int(cell_ijk.shape[0])
    if m == 0:
        return np.zeros((0,), dtype=np.int64)
    shifted = cell_ijk - cell_ijk.min(axis=0, keepdims=True)
    clamped = np.clip(shifted, 0, 1023)
    morton = _morton_3d_np(clamped[:, 0], clamped[:, 1], clamped[:, 2])
    if m <= max_points:
        return np.argsort(morton, kind="mergesort")

    act_idx = np.nonzero(sem_labels == SEM_ACTIVE)[0]
    dst_idx = np.nonzero(sem_labels == SEM_DEST)[0]
    oth_idx = np.nonzero((sem_labels != SEM_ACTIVE) & (sem_labels != SEM_DEST))[0]

    def _uniform_stride(indices: np.ndarray, k: int) -> np.ndarray:
        if indices.size == 0 or k <= 0:
            return np.zeros((0,), dtype=np.int64)
        sorted_idx = indices[np.argsort(morton[indices], kind="mergesort")]
        if sorted_idx.size <= k:
            return sorted_idx
        pos = np.round(np.linspace(0, sorted_idx.size - 1, k)).astype(np.int64)
        return sorted_idx[pos]

    k_act = min(int(act_idx.size), max_points // 2)
    k_dst = min(int(dst_idx.size), max_points // 4)
    k_oth = min(int(oth_idx.size), max_points - k_act - k_dst)
    rem = max_points - (k_act + k_dst + k_oth)
    if rem > 0 and act_idx.size > k_act:
        take = min(rem, int(act_idx.size) - k_act)
        k_act += take
        rem -= take
    if rem > 0 and dst_idx.size > k_dst:
        take = min(rem, int(dst_idx.size) - k_dst)
        k_dst += take
        rem -= take
    if rem > 0 and oth_idx.size > k_oth:
        k_oth += min(rem, int(oth_idx.size) - k_oth)

    chosen = np.concatenate(
        (
            _uniform_stride(act_idx, k_act),
            _uniform_stride(dst_idx, k_dst),
            _uniform_stride(oth_idx, k_oth),
        ),
        axis=0,
    )
    return chosen[np.argsort(morton[chosen], kind="mergesort")]


def _precompute_voxel_centers(grid: VoxelGrid) -> np.ndarray:
    nx, ny, nz = grid.dims
    origin = np.asarray(grid.origin, dtype=np.float64)
    vs = float(grid.voxel_size)
    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)


def canonicalize_task_mode(mode: str) -> str:
    """Canonicalize an explicit task mode or preset name to a canonical primitive identifier."""
    key = mode.strip().lower()
    if key not in TASK_MODE_ALIASES:
        supported = ", ".join(sorted(TASK_MODE_ALIASES))
        raise ValueError(
            f"Unsupported task mode {mode!r}; expected one of: {supported}"
        )
    return TASK_MODE_ALIASES[key]


def infer_task_mode(dataset_dir: Path, explicit_mode: str | None = None) -> str:
    """Resolve canonical task mode from explicit flag, ``COLLECTION_CONFIG.json``, or dir name."""
    if explicit_mode:
        return canonicalize_task_mode(explicit_mode)
    hint_tokens: list[str] = []
    cfg_path = dataset_dir / "COLLECTION_CONFIG.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            preset = str(cfg.get("preset_name", "")).strip().lower()
            if preset:
                if preset in TASK_MODE_ALIASES:
                    return TASK_MODE_ALIASES[preset]
                hint_tokens.append(preset)
        except (OSError, ValueError):
            pass
    hint_tokens.append(dataset_dir.name.lower())
    joined = " ".join(hint_tokens)
    for key, canonical in (
        ("close_drawer", "drawer_close"),
        ("drawer_close", "drawer_close"),
        ("open_drawer", "drawer_open"),
        ("drawer_open", "drawer_open"),
        ("push", "push_to_target"),
        ("drawer", "drawer_open_close"),
        ("stack", "stacking_blocks"),
        ("rim", "rim_grasp_pick"),
        ("pnp", "pnp_general"),
        ("pick", "pick_d16"),
    ):
        if key in joined:
            return canonical
    return "pnp_general"


def load_dataset_episode_prompts(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    """Load causal episode-level ``task``/``prompt``/``primitive`` metadata from dataset JSONLs."""
    root = dataset_dir.expanduser().resolve()
    jsonl_files = [
        p
        for name in ("train.jsonl", "val.jsonl", "test.jsonl")
        if (p := root / name).is_file()
    ]
    if not jsonl_files and (root / "shards").is_dir():
        jsonl_files = sorted((root / "shards").glob("*.jsonl"))

    meta_by_ep: dict[str, dict[str, Any]] = {}
    for jpath in jsonl_files:
        try:
            with jpath.open("r", encoding="utf-8") as handle:
                for line in handle:
                    raw = line.strip()
                    if not raw:
                        continue
                    rec = json.loads(raw)
                    data_file = rec.get("data_file")
                    if not isinstance(data_file, str) or not data_file:
                        continue
                    ep_name = Path(data_file).parent.name
                    if ep_name in meta_by_ep:
                        continue
                    entry: dict[str, Any] = {}
                    for k in (
                        "task",
                        "prompt",
                        "primitive",
                        "task_type",
                        "contact_mode",
                    ):
                        if k in rec and rec[k] is not None:
                            entry[k] = rec[k]
                    if entry:
                        meta_by_ep[ep_name] = entry
        except (OSError, ValueError):
            continue
    return meta_by_ep


def resolve_causal_task_intent(
    task_mode: str,
    episode_meta: dict[str, Any] | None = None,
) -> tuple[str, int | None]:
    """Resolve causal episode task intent and optional explicit ``contact_mode`` from ``t=0`` meta."""
    canonical = canonicalize_task_mode(task_mode)
    meta = episode_meta or {}

    explicit_cm: int | None = None
    raw_cm = meta.get("contact_mode")
    if isinstance(raw_cm, (int, float)) and not isinstance(raw_cm, bool):
        cm_int = int(raw_cm)
        if 0 <= cm_int <= 3:
            explicit_cm = cm_int

    for key in ("primitive", "task_type"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip().lower() in TASK_MODE_ALIASES:
            resolved = TASK_MODE_ALIASES[val.strip().lower()]
            if resolved != "drawer_open_close":
                return resolved, explicit_cm

    if canonical == "drawer_open_close":
        prompt_text = " ".join(
            str(meta.get(k, "")) for k in ("prompt", "task") if meta.get(k)
        ).lower()
        if any(tok in prompt_text for tok in ("close", "push", "shut")):
            return "drawer_close", explicit_cm
        if any(tok in prompt_text for tok in ("open", "pull")):
            return "drawer_open", explicit_cm
        return "drawer_open", explicit_cm

    return canonical, explicit_cm


def compute_causal_goal_pose(
    tgt_pose7_t: np.ndarray,
    tgt_pose7_0: np.ndarray,
    dest_pose7_t: np.ndarray,
    *,
    pick_lift_goal_m: float = DEFAULT_PICK_LIFT_GOAL_M,
) -> np.ndarray:
    """Compute strictly causal task-level ``obj_pose_goal_base`` [4, 4] without future peeking.

    - When ``dest_pose_base[t]`` is finite (PnP, stacking, drawer open/close, push_to_target),
      uses ``dest_pose_base[t, :3]`` translation while preserving current object orientation
      ``R_obj(t)`` so active surface points receive pure translational task-goal displacement
      without spurious receptacle-frame spin.
    - When ``dest_pose_base[t]`` is NaN (pick_single, rim_grasp_pick), constructs a causal
      lift target at ``z_goal = target_pose_base[0, 2] + pick_lift_goal_m``.
    """
    t_obj_0 = pose7_to_se3(tgt_pose7_t)
    t_obj_g = t_obj_0.copy()
    if np.isfinite(dest_pose7_t[:3]).all():
        t_obj_g[:3, 3] = np.asarray(dest_pose7_t[:3], dtype=np.float64)
    else:
        t_obj_g[2, 3] = float(tgt_pose7_0[2]) + float(pick_lift_goal_m)
    return t_obj_g


def derive_causal_contact_modes(
    grip_width_m: np.ndarray,
    ee_pos_base: np.ndarray,
    target_pos_base: np.ndarray,
    dest_pos_base: np.ndarray,
    *,
    task_intent: str,
    explicit_contact_mode: int | None = None,
) -> np.ndarray:
    """Derive strictly causal per-step ``contact_mode`` using ONLY ``t=0`` intent and ``<= t`` obs.

    Never reads ``actions_raw`` or any frame ``t' > t``.
    """
    t_len = int(target_pos_base.shape[0])
    modes = np.full((t_len,), CONTACT_APPROACH, dtype=np.int32)
    if t_len == 0:
        return modes
    if explicit_contact_mode is not None:
        modes.fill(int(explicit_contact_mode))
        return modes
    if task_intent in _PUSH_TASK_INTENTS:
        modes.fill(CONTACT_PUSH_PRESS)
        return modes

    widths = np.asarray(grip_width_m, dtype=np.float64)
    ee_pos = np.asarray(ee_pos_base, dtype=np.float64)
    tgt_pos = np.asarray(target_pos_base, dtype=np.float64)
    dst_pos = np.asarray(dest_pos_base, dtype=np.float64)

    w0 = float(widths[0])
    grasp_thresh = min(0.068, w0 - 0.008)
    has_grasped = False
    released = False
    min_grasp_width = float("inf")

    for t in range(t_len):
        w = float(widths[t])
        ee_tgt_dist = float(np.linalg.norm(ee_pos[t] - tgt_pos[t]))
        has_dest = bool(np.isfinite(dst_pos[t]).all())
        tgt_dest_dist = (
            float(np.linalg.norm(tgt_pos[t] - dst_pos[t])) if has_dest else float("inf")
        )
        tgt_moved = float(np.linalg.norm(tgt_pos[t] - tgt_pos[0]))

        if not has_grasped and not released:
            if w < grasp_thresh or (ee_tgt_dist < 0.06 and w < 0.065):
                has_grasped = True
                min_grasp_width = w
        elif has_grasped and not released:
            if w < min_grasp_width:
                min_grasp_width = w
            opened_after_grasp = w > (min_grasp_width + 0.006)
            reached_place = has_dest and (tgt_dest_dist < 0.12 or tgt_moved > 0.03)
            if opened_after_grasp and reached_place:
                released = True
            elif not has_dest and w > (grasp_thresh + 0.008):
                has_grasped = False
                min_grasp_width = float("inf")

        if released:
            modes[t] = CONTACT_RELEASE
        elif has_grasped:
            modes[t] = CONTACT_GRASP_CARRY
        else:
            modes[t] = CONTACT_APPROACH

    return modes


def build_v2_causal_state(
    t: int,
    t_ee: np.ndarray,
    ee_pos_base: np.ndarray,
    grip_width_m: np.ndarray,
    state_masks_raw: np.ndarray,
    actions_raw: np.ndarray,
    *,
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
    upright_lock: float = 0.0,
    has_dest: bool = False,
    is_push: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal 15-dim continuous proprioception history (``<= t`` only).

    Layout (zero simulator privileged state):
      - ``[0:3]``: ``g_ee = -t_ee[:3, :3][2, :]``
      - ``[3:6]``: ``grip_hist = [w_{max(0,t-2)}, w_{max(0,t-1)}, w_t]`` in ``[0, 1]``
      - ``[6]``: ``last_grip_cmd`` = clipped ``actions_raw[t-1, -1]`` if ``t > 0`` else ``1 - grip_hist[2]``
      - ``[7:10]``: ``ee_delta_pos_ee = R_ee^T (p_ee[t] - p_ee[max(0, t-2)])`` clipped to ``[-0.15, 0.15]``
      - ``[10]``: ``grip_vel = grip_hist[2] - grip_hist[1]``
      - ``[11]``: ``ee_speed = ||ee_delta_pos_ee||``
      - ``[12]``: ``upright_lock`` (``0.0`` or ``1.0``)
      - ``[13]``: ``has_dest`` (``1.0`` if finite ``dest_pose_base`` else ``0.0``)
      - ``[14]``: ``is_push`` (``1.0`` if push/non-prehensile task intent else ``0.0``)
    """
    state = np.zeros((V2_STATE_DIM,), dtype=np.float32)
    state_mask = np.zeros((V2_STATE_DIM,), dtype=np.float32)

    rot_ee = np.asarray(t_ee[:3, :3], dtype=np.float64)
    state[0:3] = (-rot_ee[2, :]).astype(np.float32)
    state_mask[0:3] = 1.0

    max_w = float(max_gripper_width_m)
    hist_indices = (max(0, t - 2), max(0, t - 1), t)
    grip_hist = np.zeros((3,), dtype=np.float64)
    grip_valids = [False, False, False]
    for i, idx in enumerate(hist_indices):
        valid = bool(state_masks_raw[idx, -1] > 0.5 and np.isfinite(grip_width_m[idx]))
        grip_valids[i] = valid
        if valid:
            grip_hist[i] = float(np.clip(grip_width_m[idx] / max_w, 0.0, 1.0))
            state[3 + i] = np.float32(grip_hist[i])
            state_mask[3 + i] = 1.0

    if t > 0:
        prev_cmd = float(actions_raw[t - 1, -1])
        if np.isfinite(prev_cmd):
            state[6] = np.float32(np.clip(prev_cmd, 0.0, 1.0))
            state_mask[6] = 1.0
    elif grip_valids[2]:
        state[6] = np.float32(np.clip(1.0 - grip_hist[2], 0.0, 1.0))
        state_mask[6] = 1.0

    t_prev2 = max(0, t - 2)
    p_cur = np.asarray(ee_pos_base[t], dtype=np.float64)
    p_prev = np.asarray(ee_pos_base[t_prev2], dtype=np.float64)
    if np.isfinite(p_cur).all() and np.isfinite(p_prev).all():
        ee_delta = np.clip(rot_ee.T @ (p_cur - p_prev), -0.15, 0.15)
        state[7:10] = ee_delta.astype(np.float32)
        state_mask[7:10] = 1.0
        state[11] = np.float32(np.linalg.norm(ee_delta))
        state_mask[11] = 1.0

    if grip_valids[2] and grip_valids[1]:
        state[10] = np.float32(grip_hist[2] - grip_hist[1])
        state_mask[10] = 1.0

    state[12] = np.float32(1.0 if float(upright_lock) > 0.5 else 0.0)
    state[13] = np.float32(1.0 if has_dest else 0.0)
    state[14] = np.float32(1.0 if is_push else 0.0)
    state_mask[12:15] = 1.0
    return state, state_mask


def build_visible_occ_and_points(
    depths_m: np.ndarray,
    segs: np.ndarray,
    intrinsics: np.ndarray,
    ee2cam: np.ndarray,
    grid: VoxelGrid,
    *,
    max_points: int = 2048,
    pos_quantum_m: float = POS_QUANTUM_M,
    min_depth_m: float = 0.02,
    max_depth_m: float = 2.5,
    max_neighbor_jump_m: float = 0.015,
    max_target_radius_m: float = 1.0,
    clip_to_grid: bool = False,
    vox_ee: np.ndarray | None = None,
    normal_codebook: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build visible-only EE-local ``occ_grid`` and canonical quantized ``(points, valid_mask)``.

    ``occ_grid`` matches ``collect_3d_expert_data.build_zbuffer_voxel_labels`` ray-carving and
    surface-hit semantics. ``points`` returns ``[max_points, 12]`` with channels ``[0:3]`` 2 mm
    quantized ``p_ee``, ``[3:6]`` 162-dir quantized outward ``n_ee``, ``[6]`` ``unc=0``,
    ``[7]`` ``active``, and ``[8:12]`` zero-initialized for causal goal flow and contact mode.
    """
    depths = np.asarray(depths_m, dtype=np.float64)
    seg_arr = np.asarray(segs, dtype=np.uint8)
    intr = np.asarray(intrinsics, dtype=np.float64)
    t_ec_all = np.asarray(ee2cam, dtype=np.float64)
    n_views, h, w = depths.shape
    nx, ny, nz = grid.dims
    origin = np.asarray(grid.origin, dtype=np.float64)
    bmax = np.asarray(grid.bounds_max, dtype=np.float64)
    vs = float(grid.voxel_size)
    half_diag = 0.5 * math.sqrt(3.0) * vs

    vox_centers = vox_ee if vox_ee is not None else _precompute_voxel_centers(grid)
    codebook = (
        normal_codebook
        if normal_codebook is not None
        else get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)
    )

    any_free = np.zeros((nx * ny * nz,), dtype=bool)
    occ = np.full((nx, ny, nz), OCC_UNKNOWN, dtype=np.uint8)
    us_grid, vs_grid = np.meshgrid(
        np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    )

    cand_pts: list[np.ndarray] = []
    cand_nrm: list[np.ndarray] = []
    cand_vdir: list[np.ndarray] = []
    cand_seg: list[np.ndarray] = []
    occ_flat_hits: list[np.ndarray] = []

    for v in range(n_views):
        d_map = depths[v]
        s_map = seg_arr[v]
        fx, fy, cx, cy = (float(x) for x in intr[v])
        rot = t_ec_all[v, :3, :3]
        trans = t_ec_all[v, :3, 3]
        cam_pos_ee = -(rot.T @ trans)

        # 1) Projective ray carving strictly in front of first depth hit.
        vox_cam = vox_centers @ rot.T + trans[None, :]
        z_v = vox_cam[:, 2]
        front = z_v > min_depth_m
        if np.any(front):
            idx_f = np.nonzero(front)[0]
            u_f = np.floor(fx * vox_cam[idx_f, 0] / z_v[idx_f] + cx).astype(np.int64)
            v_f = np.floor(fy * vox_cam[idx_f, 1] / z_v[idx_f] + cy).astype(np.int64)
            in_img = (u_f >= 0) & (u_f < w) & (v_f >= 0) & (v_f < h)
            if np.any(in_img):
                idx_i = idx_f[in_img]
                d_meas = d_map[v_f[in_img], u_f[in_img]]
                d_ok = (
                    np.isfinite(d_meas)
                    & (d_meas > min_depth_m)
                    & (d_meas < max_depth_m)
                )
                free_m = d_ok & (z_v[idx_i] < (d_meas - half_diag))
                if np.any(free_m):
                    any_free[idx_i[free_m]] = True

        # 2) Backproject visible z-buffer pixels into EE frame + depth-patch outward normals.
        valid = np.isfinite(d_map) & (d_map > min_depth_m) & (d_map < max_depth_m)
        if not np.any(valid):
            continue
        z_safe = np.where(valid, d_map, 0.0)
        pts_cam = np.stack(
            (
                (us_grid + 0.5 - cx) * z_safe / fx,
                (vs_grid + 0.5 - cy) * z_safe / fy,
                z_safe,
            ),
            axis=-1,
        )
        pts_ee = (pts_cam - trans[None, None, :]) @ rot

        nrm_ee = np.zeros((h, w, 3), dtype=np.float64)
        if h >= 3 and w >= 3:
            dc = d_map[1:-1, 1:-1]
            ok = (
                valid[1:-1, 1:-1]
                & valid[1:-1, :-2]
                & valid[1:-1, 2:]
                & valid[:-2, 1:-1]
                & valid[2:, 1:-1]
                & (np.abs(d_map[1:-1, :-2] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[1:-1, 2:] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[:-2, 1:-1] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[2:, 1:-1] - dc) < max_neighbor_jump_m)
            )
            du = pts_ee[1:-1, 2:] - pts_ee[1:-1, :-2]
            dv = pts_ee[2:, 1:-1] - pts_ee[:-2, 1:-1]
            n_unit, n_ok = _normalize_rows(np.cross(du, dv).reshape(-1, 3))
            n_unit = n_unit.reshape(h - 2, w - 2, 3)
            ok = ok & n_ok.reshape(h - 2, w - 2)
            vdir_mid = cam_pos_ee[None, None, :] - pts_ee[1:-1, 1:-1]
            flip = np.sum(n_unit * vdir_mid, axis=-1, keepdims=True) < 0.0
            n_unit = np.where(flip, -n_unit, n_unit)
            nrm_ee[1:-1, 1:-1] = np.where(ok[..., None], n_unit, 0.0)

        py, px = np.nonzero(valid)
        p_flat = pts_ee[py, px]
        n_flat = nrm_ee[py, px]
        s_flat = s_map[py, px]

        # Mark visible surface hits inside the voxel grid (exact match to build_zbuffer_voxel_labels).
        ijk = np.floor((p_flat - origin[None, :]) / vs).astype(np.int64)
        in_grid = (
            (ijk[:, 0] >= 0)
            & (ijk[:, 0] < nx)
            & (ijk[:, 1] >= 0)
            & (ijk[:, 1] < ny)
            & (ijk[:, 2] >= 0)
            & (ijk[:, 2] < nz)
        )
        if np.any(in_grid):
            ig = ijk[in_grid]
            occ_flat_hits.append(ig[:, 0] * (ny * nz) + ig[:, 1] * nz + ig[:, 2])

        # Keep active/dest visible surfaces within max_target_radius_m, plus local grid context.
        is_key = (s_flat == SEG_TARGET) | (s_flat == SEG_DEST)
        in_rad = np.sum(p_flat * p_flat, axis=-1) <= (max_target_radius_m**2)
        in_box = (
            (p_flat[:, 0] >= origin[0])
            & (p_flat[:, 0] <= bmax[0])
            & (p_flat[:, 1] >= origin[1])
            & (p_flat[:, 1] <= bmax[1])
            & (p_flat[:, 2] >= origin[2])
            & (p_flat[:, 2] <= bmax[2])
        )
        keep = in_box if clip_to_grid else ((is_key & in_rad) | in_box)
        if np.any(keep):
            pk = p_flat[keep]
            vk, _ = _normalize_rows(cam_pos_ee[None, :] - pk)
            cand_pts.append(pk)
            cand_nrm.append(n_flat[keep])
            cand_vdir.append(vk)
            cand_seg.append(s_flat[keep])

    occ.ravel()[any_free] = OCC_FREE
    if occ_flat_hits:
        occ.ravel()[np.concatenate(occ_flat_hits, axis=0)] = OCC_SURFACE

    points = np.zeros((max_points, POINT_FEATURE_DIM), dtype=np.float32)
    valid_mask = np.zeros((max_points,), dtype=bool)
    if not cand_pts:
        return occ, points, valid_mask

    p_all = np.concatenate(cand_pts, axis=0)
    n_all = np.concatenate(cand_nrm, axis=0)
    v_all = np.concatenate(cand_vdir, axis=0)
    s_all = np.concatenate(cand_seg, axis=0)

    # Deduplicate onto canonical 2 mm EE-local voxel grid.
    q_m = float(pos_quantum_m)
    cell_ijk = np.rint(p_all / q_m).astype(np.int64)
    offset = 1024
    shifted = np.clip(cell_ijk + offset, 0, 2047)
    keys = (shifted[:, 0] << 22) | (shifted[:, 1] << 11) | shifted[:, 2]
    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    m = int(first_idx.shape[0])
    uniq_ijk = cell_ijk[first_idx]

    n_sum = np.zeros((m, 3), dtype=np.float64)
    v_sum = np.zeros((m, 3), dtype=np.float64)
    act_votes = np.zeros((m,), dtype=np.int32)
    dst_votes = np.zeros((m,), dtype=np.int32)
    oth_votes = np.zeros((m,), dtype=np.int32)

    np.add.at(n_sum, inv, n_all)
    np.add.at(v_sum, inv, v_all)
    np.add.at(act_votes, inv, (s_all == SEG_TARGET).astype(np.int32))
    np.add.at(dst_votes, inv, (s_all == SEG_DEST).astype(np.int32))
    np.add.at(
        oth_votes, inv, ((s_all != SEG_TARGET) & (s_all != SEG_DEST)).astype(np.int32)
    )

    sem_cell = np.full((m,), SEM_BACKGROUND, dtype=np.uint8)
    is_act = (act_votes > 0) & (act_votes >= dst_votes) & (act_votes >= oth_votes)
    is_dst = (~is_act) & (dst_votes > 0) & (dst_votes >= oth_votes)
    sem_cell[is_act] = SEM_ACTIVE
    sem_cell[is_dst] = SEM_DEST

    pick = _stratified_morton_pick_np(uniq_ijk, sem_cell, max_points)
    k = int(pick.shape[0])
    if k == 0:
        return occ, points, valid_mask

    sel_ijk = uniq_ijk[pick]
    p_q = (sel_ijk.astype(np.float64) * q_m).astype(np.float32)

    v_unit, v_ok = _normalize_rows(v_sum[pick])
    n_unit, n_ok = _normalize_rows(n_sum[pick])
    flip = np.sum(n_unit * v_unit, axis=-1, keepdims=True) < 0.0
    n_unit = np.where(flip, -n_unit, n_unit)
    n_dir = np.where(n_ok[:, None], n_unit, np.where(v_ok[:, None], v_unit, 0.0))
    cb_idx = np.argmax(n_dir @ codebook.T, axis=-1)
    n_q = codebook[cb_idx].astype(np.float32)

    points[:k, 0:3] = p_q
    points[:k, 3:6] = n_q
    points[:k, 6] = 0.0
    points[:k, 7] = (sem_cell[pick] == SEM_ACTIVE).astype(np.float32)
    valid_mask[:k] = True
    return occ, points, valid_mask


def discover_episode_dirs(dataset_dir: Path) -> list[Path]:
    """Find sorted episode directories containing ``geometry_gt.npz`` and ``episode.parquet``."""
    root = dataset_dir.expanduser().resolve()
    if (root / "geometry_gt.npz").is_file() and (root / "episode.parquet").is_file():
        return [root]
    ep_parent = root / "episodes" if (root / "episodes").is_dir() else root
    episodes: list[Path] = []
    for child in sorted(ep_parent.iterdir()):
        if not child.is_dir():
            continue
        if (child / "geometry_gt.npz").is_file() and (
            child / "episode.parquet"
        ).is_file():
            episodes.append(child)
    return episodes


def _deterministic_seed(
    base_seed: int, dataset_idx: int, episode_name: str, step_idx: int
) -> int:
    digest = hashlib.blake2b(
        f"{base_seed}:{dataset_idx}:{episode_name}:{step_idx}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _atomic_save_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_intrinsics(arr: np.ndarray, t: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a[t] if a.ndim == 2 else a


def _camera_keys_valid(geo_files: set[str], geo: Any, cam: str, t_len: int) -> bool:
    for suffix in _CAM_SUFFIXES:
        if f"{cam}_{suffix}" not in geo_files:
            return False
    depth = geo[f"{cam}_depth_mm"]
    seg = geo[f"{cam}_seg"]
    c2b = geo[f"{cam}_cam2base_cv"]
    intr = geo[f"{cam}_intrinsics"]
    if depth.ndim != 3 or seg.ndim != 3 or depth.shape != seg.shape:
        return False
    if int(depth.shape[0]) != t_len:
        return False
    if c2b.shape != (t_len, 4, 4):
        return False
    if intr.shape not in ((4,), (t_len, 4)):
        return False
    return True


def _encode_action_chunk(
    states_raw: np.ndarray,
    state_masks_raw: np.ndarray,
    actions_raw: np.ndarray,
    t: int,
    action_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode an ``action_horizon`` chunk at frame ``t`` into ``ee_local_delta_pose6d``.

    Supports two validated input schemas:
      - Canonical 8D joint-target ``episode.parquet`` (``[q0..q6, grip_cmd]``) with 8D state,
        encoded via ``encode_actions(..., 'ee_local_delta_pose6d')``.
      - Pre-encoded physical 10D ``ee_local_delta_pose6d`` chunks
        (``[dx, dy, dz, rot6d, grip_closedness]``), passed through with tail/NaN masking.
    """
    t_len = int(actions_raw.shape[0])
    act_width = int(actions_raw.shape[-1])
    src_idx = t + np.arange(action_horizon, dtype=np.int64)
    valid = src_idx < t_len
    selected = np.minimum(src_idx, t_len - 1)
    chunk_raw = actions_raw[selected]

    if act_width == 10:
        step_ok = valid & np.isfinite(chunk_raw).all(axis=-1)
        clean = np.where(step_ok[:, None], chunk_raw, 0.0).astype(np.float32)
        return clean, step_ok.astype(np.float32)

    if act_width != 8 or int(states_raw.shape[-1]) != 8:
        raise ValueError(
            f"Unsupported action/state widths: action={act_width}, state={states_raw.shape[-1]} "
            "(expected 8D joint-target or pre-encoded 10D ee_local_delta_pose6d)"
        )

    chunk_mask = valid[:, None] & np.isfinite(chunk_raw)
    state_t = states_raw[t]
    state_mask_t = state_masks_raw[t].astype(bool) & np.isfinite(state_t)
    actions_10, ee_mask_10 = encode_actions(
        state_t,
        chunk_raw,
        chunk_mask,
        state_mask_t,
        EE_LOCAL_REPRESENTATION,
    )
    step_ok = ee_mask_10.all(axis=-1)
    clean = np.where(step_ok[:, None], actions_10, 0.0).astype(np.float32)
    return clean, step_ok.astype(np.float32)


def _load_episode_meta(
    episode_dir: Path, jsonl_meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(jsonl_meta) if jsonl_meta else {}
    meta_path = episode_dir / "meta.json"
    if meta_path.is_file():
        try:
            ep_json = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(ep_json, dict):
                merged.update(ep_json)
        except (OSError, ValueError):
            pass
    return merged


def convert_episode(
    episode_dir: Path,
    *,
    output_dir: Path,
    dataset_tag: str,
    dataset_idx: int,
    episode_idx: int,
    task_mode: str,
    grid: VoxelGrid,
    max_points: int = 2048,
    pick_lift_goal_m: float = DEFAULT_PICK_LIFT_GOAL_M,
    action_horizon: int = 8,
    sample_stride: int = 1,
    include_hold_steps: bool = False,
    min_active_points: int = 0,
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
    samples_per_subdir: int = 1000,
    base_seed: int = 42,
    v2_interface: bool = False,
    num_rays: int = DEFAULT_NUM_RAYS,
    episode_meta: dict[str, Any] | None = None,
    vox_ee: np.ndarray | None = None,
    normal_codebook: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert one episode into strictly causal ``GeoActionShardDataset`` ``.npz`` files."""
    ep_name = episode_dir.name
    geo_path = episode_dir / "geometry_gt.npz"
    pq_path = episode_dir / "episode.parquet"

    def _skip(reason: str) -> dict[str, Any]:
        return {
            "episode": ep_name,
            "dataset_idx": dataset_idx,
            "skipped": True,
            "reason": reason,
            "samples": 0,
        }

    try:
        import pyarrow.parquet as pq

        table = pq.read_table(pq_path)
    except Exception as exc:  # noqa: BLE001
        return _skip(f"parquet_read_error: {exc}")

    cols = set(table.column_names)
    if "action" not in cols or "observation.state" not in cols:
        return _skip("missing_action_or_state_column")

    states_raw = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    actions_raw = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    if states_raw.ndim != 2 or actions_raw.ndim != 2 or states_raw.shape[0] < 1:
        return _skip("invalid_state_or_action_shape")
    if actions_raw.shape[-1] not in (8, 10) or (
        actions_raw.shape[-1] == 8 and states_raw.shape[-1] != 8
    ):
        return _skip(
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

    try:
        geo = np.load(geo_path)
    except Exception as exc:  # noqa: BLE001
        return _skip(f"geometry_gt_read_error: {exc}")

    with geo:
        geo_files = set(geo.files)
        missing_poses = [k for k in _REQUIRED_POSE_KEYS if k not in geo_files]
        if missing_poses:
            return _skip(f"missing_pose_keys: {missing_poses}")

        ee_pose7 = np.asarray(geo["ee_pose_base"], dtype=np.float64)
        tgt_pose7 = np.asarray(geo["target_pose_base"], dtype=np.float64)
        dest_pose7 = np.asarray(geo["dest_pose_base"], dtype=np.float64)
        t_len = int(ee_pose7.shape[0])
        if (
            ee_pose7.shape != (t_len, 7)
            or tgt_pose7.shape != (t_len, 7)
            or dest_pose7.shape != (t_len, 7)
            or t_len != int(states_raw.shape[0])
            or t_len != int(actions_raw.shape[0])
        ):
            return _skip(
                f"pose_or_length_mismatch: ee={ee_pose7.shape}, tgt={tgt_pose7.shape}, "
                f"dest={dest_pose7.shape}, state={states_raw.shape}, action={actions_raw.shape}"
            )

        if not _camera_keys_valid(geo_files, geo, "wrist", t_len):
            return _skip("invalid_or_missing_wrist_camera_arrays")
        ext_choices = [
            cam
            for cam in ("primary", "auxiliary")
            if _camera_keys_valid(geo_files, geo, cam, t_len)
        ]
        if not ext_choices:
            return _skip("invalid_or_missing_external_camera_arrays")

        cam_arrays: dict[str, dict[str, np.ndarray]] = {}
        for cam in (*ext_choices, "wrist"):
            cam_arrays[cam] = {
                "depth_mm": geo[f"{cam}_depth_mm"],
                "seg": geo[f"{cam}_seg"],
                "cam2base_cv": np.asarray(geo[f"{cam}_cam2base_cv"], dtype=np.float64),
                "intrinsics": np.asarray(geo[f"{cam}_intrinsics"], dtype=np.float64),
            }

    if not np.isfinite(tgt_pose7[0]).all():
        return _skip("non_finite_initial_target_pose")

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
    occ_origin = np.asarray(grid.origin, dtype=np.float64)
    occ_voxel_size = np.float64(grid.voxel_size)

    est_per_ep = max(1, t_len // max(1, int(sample_stride)))
    bucket_div = max(1, int(samples_per_subdir) // est_per_ep)
    bucket_id = int(episode_idx) // max(1, bucket_div)
    sample_dir = output_dir / "samples" / dataset_tag / f"shard_{bucket_id:04d}"

    mode_counts: Counter[int] = Counter()
    ext_counts: Counter[str] = Counter()
    active_counts: list[int] = []
    n_written = 0

    for t in range(0, t_len, max(1, int(sample_stride))):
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

        actions_10, action_mask = _encode_action_chunk(
            states_raw, state_masks_raw, actions_raw, t, action_horizon
        )
        if not bool(action_mask.any()):
            continue

        # Step-local deterministic RNG so skipping/mutating other steps never shifts view choice.
        step_rng = np.random.default_rng(
            _deterministic_seed(base_seed, dataset_idx, ep_name, t)
        )
        ext_cam = ext_choices[int(step_rng.integers(0, len(ext_choices)))]
        t_ee = pose7_to_se3(ee_pose7[t])
        t_obj_0 = pose7_to_se3(tgt_pose7[t])
        t_obj_g = compute_causal_goal_pose(
            tgt_pose7[t],
            tgt_pose7[0],
            dest_pose7[t],
            pick_lift_goal_m=pick_lift_goal_m,
        )

        views = (ext_cam, "wrist")
        depths_m = np.stack(
            [cam_arrays[c]["depth_mm"][t].astype(np.float64) * 1e-3 for c in views],
            axis=0,
        )
        segs = np.stack([cam_arrays[c]["seg"][t] for c in views], axis=0)
        intr = np.stack(
            [_load_intrinsics(cam_arrays[c]["intrinsics"], t) for c in views], axis=0
        )
        ee2cam = np.stack(
            [se3_inv(cam_arrays[c]["cam2base_cv"][t]) @ t_ee for c in views], axis=0
        )

        occ_grid, points, valid_mask = build_visible_occ_and_points(
            depths_m,
            segs,
            intr,
            ee2cam,
            grid,
            max_points=max_points,
            clip_to_grid=v2_interface,
            vox_ee=vox_ee,
            normal_codebook=normal_codebook,
        )
        n_active = int(np.sum(valid_mask & (points[:, 7] > 0.5)))
        ray_tokens: np.ndarray | None = None
        ray_valid: np.ndarray | None = None
        if v2_interface:
            ray_tokens, ray_valid = extract_calibrated_ray_tokens(
                segs == SEG_TARGET,
                intr,
                ee2cam,
                num_rays=num_rays,
                is_wrist_flags=(False, True),
                dest_masks=(segs == SEG_DEST),
            )
            if n_active < int(min_active_points) and int(ray_valid.sum()) < 2:
                continue
        elif n_active < int(min_active_points):
            continue

        act_valid = points[:, 7] * valid_mask.astype(np.float32)
        points[:, 8:11] = compute_surface_goal_flow(
            points[:, 0:3],
            t_ee,
            t_obj_0,
            t_obj_g,
            active_mask=act_valid,
        )
        c_mode = int(contact_modes[t])
        if v2_interface:
            points[:, 6] = 0.0
            points[:, 11] = 0.0
        else:
            points[:, 11] = np.where(act_valid > 0.5, float(c_mode), 0.0).astype(
                np.float32
            )
        points[~valid_mask] = 0.0

        if v2_interface:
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

        out_path = sample_dir / f"{ep_name}_t{t:04d}.npz"
        payload: dict[str, np.ndarray] = {
            "points": points,
            "valid_mask": valid_mask,
            "occ_grid": occ_grid,
            "occ_origin": occ_origin,
            "occ_voxel_size_m": occ_voxel_size,
            "state": state,
            "state_mask": state_mask,
            "actions": actions_10,
            "action_mask": action_mask,
            "ee_pose_base": t_ee.astype(np.float32),
            "obj_pose_t_base": t_obj_0.astype(np.float32),
            "obj_pose_goal_base": t_obj_g.astype(np.float32),
        }
        if v2_interface and ray_tokens is not None and ray_valid is not None:
            payload["ray_tokens"] = ray_tokens
            payload["ray_valid"] = ray_valid
        _atomic_save_npz(out_path, payload)
        n_written += 1
        mode_counts[c_mode] += 1
        ext_counts[ext_cam] += 1
        active_counts.append(n_active)

    return {
        "episode": ep_name,
        "dataset_idx": dataset_idx,
        "skipped": False,
        "samples": n_written,
        "mode_counts": dict(mode_counts),
        "ext_counts": dict(ext_counts),
        "active_sum": int(sum(active_counts)),
        "active_min": int(min(active_counts)) if active_counts else 0,
        "active_max": int(max(active_counts)) if active_counts else 0,
        "zero_active": int(sum(1 for x in active_counts if x == 0)),
    }


def _init_worker(
    grid_origin: tuple[float, float, float],
    grid_voxel_size: float,
    grid_dims: tuple[int, int, int],
) -> None:
    global _WORKER_VOX_EE, _WORKER_CODEBOOK
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    grid = VoxelGrid(origin=grid_origin, voxel_size=grid_voxel_size, dims=grid_dims)
    _WORKER_VOX_EE = _precompute_voxel_centers(grid)
    _WORKER_CODEBOOK = (
        get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)
    )


def _worker_run(task: dict[str, Any]) -> dict[str, Any]:
    grid = VoxelGrid(
        origin=tuple(task["grid_origin"]),
        voxel_size=float(task["grid_voxel_size"]),
        dims=tuple(task["grid_dims"]),
    )
    return convert_episode(
        Path(task["episode_dir"]),
        output_dir=Path(task["output_dir"]),
        dataset_tag=str(task["dataset_tag"]),
        dataset_idx=int(task["dataset_idx"]),
        episode_idx=int(task["episode_idx"]),
        task_mode=str(task["task_mode"]),
        grid=grid,
        max_points=int(task["max_points"]),
        pick_lift_goal_m=float(task["pick_lift_goal_m"]),
        action_horizon=int(task["action_horizon"]),
        sample_stride=int(task["sample_stride"]),
        include_hold_steps=bool(task["include_hold_steps"]),
        min_active_points=int(task["min_active_points"]),
        max_gripper_width_m=float(task["max_gripper_width_m"]),
        samples_per_subdir=int(task["samples_per_subdir"]),
        base_seed=int(task["base_seed"]),
        v2_interface=bool(task["v2_interface"]),
        num_rays=int(task["num_rays"]),
        episode_meta=task.get("episode_meta"),
        vox_ee=_WORKER_VOX_EE,
        normal_codebook=_WORKER_CODEBOOK,
    )


def _resolve_task_modes(
    dataset_dirs: list[Path], explicit_modes: list[str] | None
) -> list[str]:
    if not explicit_modes:
        return [infer_task_mode(d) for d in dataset_dirs]
    if len(explicit_modes) == 1:
        return [canonicalize_task_mode(explicit_modes[0])] * len(dataset_dirs)
    if len(explicit_modes) != len(dataset_dirs):
        raise ValueError(
            f"--task-modes length ({len(explicit_modes)}) must be 1 or match "
            f"--dataset-dirs length ({len(dataset_dirs)})"
        )
    return [canonicalize_task_mode(m) for m in explicit_modes]


def build_shards(
    dataset_dirs: list[Path],
    output_dir: Path,
    *,
    task_modes: list[str] | None = None,
    grid_preset: str = "fine",
    max_points: int = 2048,
    pick_lift_goal_m: float = DEFAULT_PICK_LIFT_GOAL_M,
    action_horizon: int = 8,
    sample_stride: int = 1,
    include_hold_steps: bool = False,
    min_active_points: int = 0,
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
    max_episodes_per_dataset: int | None = None,
    samples_per_subdir: int = 1000,
    num_workers: int = 48,
    seed: int = 42,
    v2_interface: bool = False,
    num_rays: int = DEFAULT_NUM_RAYS,
) -> dict[str, Any]:
    """Build strictly causal ``GeoActionShardDataset`` shards and ``manifest.json``."""
    t0 = time.monotonic()
    out_root = output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    grid = VoxelGrid.fine_grasp() if grid_preset == "fine" else VoxelGrid.coarse_reach()
    resolved_modes = _resolve_task_modes(dataset_dirs, task_modes)

    tasks: list[dict[str, Any]] = []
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
            tasks.append(
                {
                    "episode_dir": str(ep_dir),
                    "output_dir": str(out_root),
                    "dataset_tag": ds_tag,
                    "dataset_idx": ds_idx,
                    "episode_idx": ep_idx,
                    "task_mode": mode,
                    "grid_origin": grid.origin,
                    "grid_voxel_size": grid.voxel_size,
                    "grid_dims": grid.dims,
                    "max_points": max_points,
                    "pick_lift_goal_m": pick_lift_goal_m,
                    "action_horizon": action_horizon,
                    "sample_stride": sample_stride,
                    "include_hold_steps": include_hold_steps,
                    "min_active_points": min_active_points,
                    "max_gripper_width_m": max_gripper_width_m,
                    "samples_per_subdir": samples_per_subdir,
                    "base_seed": seed,
                    "v2_interface": bool(v2_interface),
                    "num_rays": int(num_rays),
                    "episode_meta": ep_prompts.get(ep_dir.name),
                }
            )

    if not tasks:
        raise FileNotFoundError(
            f"No valid episodes (geometry_gt.npz + episode.parquet) found under {dataset_dirs}"
        )

    results: list[dict[str, Any]] = []
    eff_workers = max(1, min(int(num_workers), len(tasks)))
    if eff_workers == 1:
        vox_ee = _precompute_voxel_centers(grid)
        codebook = get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)
        for task in tasks:
            results.append(
                convert_episode(
                    Path(task["episode_dir"]),
                    output_dir=Path(task["output_dir"]),
                    dataset_tag=str(task["dataset_tag"]),
                    dataset_idx=int(task["dataset_idx"]),
                    episode_idx=int(task["episode_idx"]),
                    task_mode=str(task["task_mode"]),
                    grid=grid,
                    max_points=int(task["max_points"]),
                    pick_lift_goal_m=float(task["pick_lift_goal_m"]),
                    action_horizon=int(task["action_horizon"]),
                    sample_stride=int(task["sample_stride"]),
                    include_hold_steps=bool(task["include_hold_steps"]),
                    min_active_points=int(task["min_active_points"]),
                    max_gripper_width_m=float(task["max_gripper_width_m"]),
                    samples_per_subdir=int(task["samples_per_subdir"]),
                    base_seed=int(task["base_seed"]),
                    v2_interface=bool(task["v2_interface"]),
                    num_rays=int(task["num_rays"]),
                    episode_meta=task.get("episode_meta"),
                    vox_ee=vox_ee,
                    normal_codebook=codebook,
                )
            )
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=eff_workers,
            initializer=_init_worker,
            initargs=(grid.origin, grid.voxel_size, grid.dims),
        ) as pool:
            for done_idx, res in enumerate(
                pool.imap_unordered(_worker_run, tasks, chunksize=4), start=1
            ):
                results.append(res)
                if done_idx % 500 == 0 or done_idx == len(tasks):
                    elapsed = time.monotonic() - t0
                    print(
                        f"[build_geo_action_shards] episodes={done_idx}/{len(tasks)} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    total_samples = 0
    total_converted = 0
    total_skipped = 0
    mode_totals: Counter[int] = Counter()
    ext_totals: Counter[str] = Counter()
    active_sum = 0
    active_min: int | None = None
    active_max = 0
    zero_active = 0

    for res in results:
        ds_rec = ds_meta[int(res.get("dataset_idx", 0))]
        if res.get("skipped"):
            ds_rec["episodes_skipped"] += 1
            total_skipped += 1
            continue
        ds_rec["episodes_converted"] += 1
        n_samp = int(res["samples"])
        ds_rec["samples_written"] += n_samp
        total_converted += 1
        total_samples += n_samp
        for k, v in res.get("mode_counts", {}).items():
            mode_totals[int(k)] += int(v)
        for k, v in res.get("ext_counts", {}).items():
            ext_totals[str(k)] += int(v)
        if n_samp > 0:
            active_sum += int(res["active_sum"])
            ep_min = int(res["active_min"])
            active_min = ep_min if active_min is None else min(active_min, ep_min)
            active_max = max(active_max, int(res["active_max"]))
            zero_active += int(res["zero_active"])

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "causal_goal_source": "dest_pose_base_or_initial_z_lift",
        "grid_preset": grid_preset,
        "grid_origin": list(grid.origin),
        "grid_voxel_size_m": float(grid.voxel_size),
        "grid_dims": list(grid.dims),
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
            "mean": round(active_sum / max(total_samples, 1), 2),
            "min": int(active_min) if active_min is not None else 0,
            "max": int(active_max),
            "zero_active_samples": int(zero_active),
        },
        "datasets": ds_meta,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    manifest_path = out_root / "manifest.json"
    tmp_manifest = manifest_path.with_name(f".manifest.json.tmp.{os.getpid()}")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for strictly causal multi-primitive GeoAction shard conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-modes", type=str, nargs="*", default=None)
    parser.add_argument("--grid-preset", choices=("fine", "coarse"), default="fine")
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument(
        "--pick-lift-goal-m", type=float, default=DEFAULT_PICK_LIFT_GOAL_M
    )
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--include-hold-steps", action="store_true")
    parser.add_argument("--min-active-points", type=int, default=0)
    parser.add_argument(
        "--max-gripper-width-m", type=float, default=DEFAULT_MAX_GRIPPER_WIDTH_M
    )
    parser.add_argument("--max-episodes-per-dataset", type=int, default=None)
    parser.add_argument("--samples-per-subdir", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--v2-interface", action="store_true")
    parser.add_argument("--num-rays", type=int, default=DEFAULT_NUM_RAYS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building ``GeoActionShardDataset`` shards."""
    args = parse_args(argv)
    manifest = build_shards(
        dataset_dirs=list(args.dataset_dirs),
        output_dir=args.output_dir,
        task_modes=args.task_modes,
        grid_preset=args.grid_preset,
        max_points=args.max_points,
        pick_lift_goal_m=args.pick_lift_goal_m,
        action_horizon=args.action_horizon,
        sample_stride=args.sample_stride,
        include_hold_steps=args.include_hold_steps,
        min_active_points=args.min_active_points,
        max_gripper_width_m=args.max_gripper_width_m,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        samples_per_subdir=args.samples_per_subdir,
        num_workers=args.num_workers,
        seed=args.seed,
        v2_interface=args.v2_interface,
        num_rays=args.num_rays,
    )
    print(
        f"[build_geo_action_shards] DONE: episodes={manifest['total_episodes_converted']} "
        f"(skipped={manifest['total_episodes_skipped']}) "
        f"samples={manifest['total_samples']} "
        f"modes={manifest['contact_mode_counts']} "
        f"elapsed={manifest['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
