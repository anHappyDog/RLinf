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

"""Unit tests for strictly causal ``examples/sft/build_geo_action_shards.py``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from examples.sft.build_geo_action_shards import (
    DEFAULT_MAX_GRIPPER_WIDTH_M,
    DEFAULT_PICK_LIFT_GOAL_M,
    POS_QUANTUM_M,
    build_shards,
    build_v2_causal_state,
    build_visible_occ_and_points,
    canonicalize_task_mode,
    compute_causal_goal_pose,
    derive_causal_contact_modes,
    infer_task_mode,
    pose7_to_se3,
    resolve_causal_task_intent,
    se3_inv,
)
from examples.sft.build_geo_action_shards import (
    main as build_shards_main,
)
from examples.sft.collect_3d_expert_data import build_zbuffer_voxel_labels
from examples.sft.train_geo_action import (
    GeoActionShardDataset,
    TaskBalancedSampler,
    augment_3d_sample,
)
from examples.sft.train_geo_action import main as train_geo_action_main
from rlinf.data.datasets.openpi_official.action_space import (
    EE_LOCAL_REPRESENTATION,
    encode_actions,
    fr3_fk,
)
from rlinf.models.embodiment.geo_action import (
    CONTACT_APPROACH,
    CONTACT_GRASP_CARRY,
    CONTACT_PUSH_PRESS,
    CONTACT_RELEASE,
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    POINT_FEATURE_DIM,
    RAY_FEATURE_DIM,
    V2_STATE_DIM,
    GeoActionConfig,
    GeoActionPolicy,
    compute_surface_goal_flow,
)
from rlinf.models.embodiment.geo_expert import VoxelGrid, get_normal_codebook


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array(
            [
                0.25 * s,
                (r[2, 1] - r[1, 2]) / s,
                (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s,
            ]
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array(
            [
                (r[2, 1] - r[1, 2]) / s,
                0.25 * s,
                (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s,
            ]
        )
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array(
            [
                (r[0, 2] - r[2, 0]) / s,
                (r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                (r[1, 2] + r[2, 1]) / s,
            ]
        )
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array(
            [
                (r[1, 0] - r[0, 1]) / s,
                (r[0, 2] + r[2, 0]) / s,
                (r[1, 2] + r[2, 1]) / s,
                0.25 * s,
            ]
        )
    return q / np.linalg.norm(q)


def _look_at_cv(cam_pos: np.ndarray, look_at: np.ndarray) -> np.ndarray:
    z_ax = look_at - cam_pos
    z_ax = z_ax / np.linalg.norm(z_ax)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_ax, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.column_stack((x_ax, y_ax, z_ax))
    mat[:3, 3] = cam_pos
    return mat


def _render_analytic_view(
    cam2base: np.ndarray,
    intr: np.ndarray,
    hw: tuple[int, int],
    *,
    table_z: float,
    target_center: np.ndarray,
    target_half: float,
    dest_center: np.ndarray | None,
    dest_half: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast an analytic table + target cube (+ optional dest cube) into depth_mm & seg."""
    h, w = hw
    fx, fy, cx, cy = (float(v) for v in intr)
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs_cam = np.stack(
        ((us + 0.5 - cx) / fx, (vs + 0.5 - cy) / fy, np.ones_like(us)), axis=-1
    )
    rot = cam2base[:3, :3]
    origin = cam2base[:3, 3]
    dirs_base = dirs_cam @ rot.T

    depth_z = np.full((h, w), np.inf, dtype=np.float64)
    seg = np.zeros((h, w), dtype=np.uint8)

    denom = dirs_base[..., 2]
    hit_plane = np.abs(denom) > 1e-6
    t_plane = np.where(
        hit_plane, (table_z - origin[2]) / np.where(hit_plane, denom, 1.0), -1.0
    )
    ok_plane = hit_plane & (t_plane > 0.05) & (t_plane < 3.0)
    depth_z = np.where(ok_plane, t_plane, depth_z)

    def _ray_aabb(center: np.ndarray, half: float, label: int) -> None:
        nonlocal depth_z, seg
        bmin = center - half
        bmax = center + half
        inv_d = np.where(
            np.abs(dirs_base) > 1e-8,
            1.0 / np.where(np.abs(dirs_base) > 1e-8, dirs_base, 1.0),
            1e9,
        )
        t0 = (bmin - origin) * inv_d
        t1 = (bmax - origin) * inv_d
        t_enter = np.maximum.reduce(np.minimum(t0, t1), axis=-1)
        t_exit = np.minimum.reduce(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < depth_z)
        depth_z = np.where(hit, t_enter, depth_z)
        seg = np.where(hit, np.uint8(label), seg)

    if dest_center is not None:
        _ray_aabb(dest_center, dest_half, 2)
    _ray_aabb(target_center, target_half, 1)

    valid = np.isfinite(depth_z) & (depth_z > 0.02) & (depth_z < 5.0)
    depth_mm = (
        np.where(valid, np.round(depth_z * 1000.0), 0.0)
        .clip(0, 65535)
        .astype(np.uint16)
    )
    return depth_mm, seg


def _fsl(arr: np.ndarray) -> pa.FixedSizeListArray:
    c = np.ascontiguousarray(arr, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(c.reshape(-1)), c.shape[1])


def _write_mock_episode(
    dataset_dir: Path,
    episode_name: str,
    *,
    num_steps: int = 24,
    num_hold_steps: int = 4,
    hw: tuple[int, int] = (48, 64),
    preset_name: str = "pnp_general",
    has_dest: bool = True,
    pre_encoded_10d: bool = False,
    meta_json: dict[str, object] | None = None,
) -> Path:
    """Synthesize one complete ``vla_sim_datagen`` episode (``geometry_gt.npz`` + ``episode.parquet``)."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = dataset_dir / "COLLECTION_CONFIG.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({"preset_name": preset_name}), encoding="utf-8")

    ep_dir = dataset_dir / "episodes" / episode_name
    ep_dir.mkdir(parents=True, exist_ok=True)
    if meta_json is not None:
        (ep_dir / "meta.json").write_text(json.dumps(meta_json), encoding="utf-8")
    h, w = hw

    q_base = np.array([0.0, -0.35, 0.0, -2.35, 0.0, 2.00, 0.785], dtype=np.float64)
    states_8 = np.zeros((num_steps, 8), dtype=np.float32)
    actions_8 = np.zeros((num_steps, 8), dtype=np.float32)
    holds = np.zeros((num_steps,), dtype=bool)
    if num_hold_steps > 0:
        holds[num_steps - num_hold_steps :] = True

    ee_pose7 = np.zeros((num_steps, 7), dtype=np.float32)
    tgt_pose7 = np.zeros((num_steps, 7), dtype=np.float32)
    dst_pose7 = np.full((num_steps, 7), np.nan, dtype=np.float32)

    p_ee0, _ = fr3_fk(q_base)
    table_z = float(p_ee0[2]) - 0.14
    dest_pos = (
        np.array([p_ee0[0] + 0.05, p_ee0[1] - 0.06, table_z + 0.025], dtype=np.float64)
        if has_dest
        else None
    )

    for t in range(num_steps):
        frac = float(t) / float(max(num_steps - 1, 1))
        q_t = q_base + np.array(
            [
                0.08 * frac,
                0.05 * math.sin(frac * math.pi),
                0.0,
                -0.04 * frac,
                0.0,
                0.03 * frac,
                0.1 * frac,
            ]
        )
        q_cmd = q_t + np.array([0.005, 0.002, 0.0, -0.002, 0.0, 0.002, 0.004])
        if t < 6:
            grip_cmd = 0.0
            grip_w = 0.086
        elif t < 16:
            grip_cmd = 1.0
            grip_w = 0.045
        else:
            grip_cmd = 0.0
            grip_w = 0.085

        states_8[t, :7] = q_t.astype(np.float32)
        states_8[t, 7] = grip_w
        actions_8[t, :7] = q_cmd.astype(np.float32)
        actions_8[t, 7] = grip_cmd

        p_ee, r_ee = fr3_fk(q_t)
        ee_pose7[t, :3] = p_ee.astype(np.float32)
        ee_pose7[t, 3:7] = _mat_to_quat_wxyz(r_ee).astype(np.float32)

        carry_frac = float(np.clip((t - 6) / 10.0, 0.0, 1.0))
        if dest_pos is not None:
            tgt_pos = np.array(
                [
                    p_ee0[0] + (dest_pos[0] - p_ee0[0]) * carry_frac,
                    p_ee0[1] + (dest_pos[1] - p_ee0[1]) * carry_frac,
                    table_z + 0.025 + 0.05 * math.sin(carry_frac * math.pi),
                ],
                dtype=np.float64,
            )
            dst_pose7[t, :3] = dest_pos.astype(np.float32)
            # Non-identity receptacle yaw to verify causal goal preserves target orientation.
            dst_pose7[t, 3:7] = _mat_to_quat_wxyz(_rot_z(0.9)).astype(np.float32)
        else:
            tgt_pos = np.array(
                [
                    p_ee0[0],
                    p_ee0[1],
                    table_z + 0.025 + 0.10 * carry_frac,
                ],
                dtype=np.float64,
            )
        tgt_rot = _rot_z(0.4 * carry_frac)
        tgt_pose7[t, :3] = tgt_pos.astype(np.float32)
        tgt_pose7[t, 3:7] = _mat_to_quat_wxyz(tgt_rot).astype(np.float32)

    intr = np.array([62.0, 62.0, 0.5 * w, 0.5 * h], dtype=np.float32)
    p_depth = np.zeros((num_steps, h, w), dtype=np.uint16)
    a_depth = np.zeros((num_steps, h, w), dtype=np.uint16)
    w_depth = np.zeros((num_steps, h, w), dtype=np.uint16)
    p_seg = np.zeros((num_steps, h, w), dtype=np.uint8)
    a_seg = np.zeros((num_steps, h, w), dtype=np.uint8)
    w_seg = np.zeros((num_steps, h, w), dtype=np.uint8)
    p_c2b = np.zeros((num_steps, 4, 4), dtype=np.float32)
    a_c2b = np.zeros((num_steps, 4, 4), dtype=np.float32)
    w_c2b = np.zeros((num_steps, 4, 4), dtype=np.float32)

    cam_p_pos = p_ee0 + np.array([0.38, 0.25, 0.22])
    cam_a_pos = p_ee0 + np.array([0.38, -0.25, 0.22])
    look_center = np.array([p_ee0[0], p_ee0[1], table_z + 0.03])
    c2b_p_fixed = _look_at_cv(cam_p_pos, look_center)
    c2b_a_fixed = _look_at_cv(cam_a_pos, look_center)

    for t in range(num_steps):
        t_ee = pose7_to_se3(ee_pose7[t])
        w_pos = t_ee[:3, 3] + t_ee[:3, :3] @ np.array([0.0, -0.05, -0.06])
        c2b_w = _look_at_cv(w_pos, tgt_pose7[t, :3].astype(np.float64))

        p_c2b[t] = c2b_p_fixed.astype(np.float32)
        a_c2b[t] = c2b_a_fixed.astype(np.float32)
        w_c2b[t] = c2b_w.astype(np.float32)

        for d_arr, s_arr, c2b in (
            (p_depth, p_seg, c2b_p_fixed),
            (a_depth, a_seg, c2b_a_fixed),
            (w_depth, w_seg, c2b_w),
        ):
            d_t, s_t = _render_analytic_view(
                c2b,
                intr,
                hw,
                table_z=table_z,
                target_center=tgt_pose7[t, :3].astype(np.float64),
                target_half=0.025,
                dest_center=dest_pos,
                dest_half=0.022,
            )
            d_arr[t] = d_t
            s_arr[t] = s_t

    np.savez_compressed(
        ep_dir / "geometry_gt.npz",
        primary_depth_mm=p_depth,
        auxiliary_depth_mm=a_depth,
        wrist_depth_mm=w_depth,
        primary_seg=p_seg,
        auxiliary_seg=a_seg,
        wrist_seg=w_seg,
        primary_cam2base_cv=p_c2b,
        auxiliary_cam2base_cv=a_c2b,
        wrist_cam2base_cv=w_c2b,
        primary_intrinsics=intr,
        auxiliary_intrinsics=intr,
        wrist_intrinsics=intr,
        ee_pose_base=ee_pose7,
        target_pose_base=tgt_pose7,
        dest_pose_base=dst_pose7,
    )

    if pre_encoded_10d:
        actions_out = np.zeros((num_steps, 10), dtype=np.float32)
        actions_out[:, 0:3] = 0.01
        actions_out[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        actions_out[:, 9] = actions_8[:, 7]
    else:
        actions_out = actions_8

    table = pa.table(
        {
            "action": _fsl(actions_out),
            "observation.state": _fsl(states_8),
            "observation.state_mask": _fsl(np.ones_like(states_8)),
            "source.timestamp": pa.array(
                np.arange(num_steps, dtype=np.float64) * 0.066
            ),
            "source.post_policy_hold": pa.array(holds, type=pa.bool_()),
        }
    )
    pq.write_table(table, ep_dir / "episode.parquet")
    return ep_dir


def test_occ_grid_matches_collect_3d_expert_zbuffer(tmp_path: Path) -> None:
    """Builder ``occ_grid`` matches ``build_zbuffer_voxel_labels['occ_gt']`` bit-for-bit."""
    ep_dir = _write_mock_episode(
        tmp_path / "ds", "ep_000", num_steps=10, num_hold_steps=0
    )
    grid = VoxelGrid.fine_grasp()
    with np.load(ep_dir / "geometry_gt.npz") as g:
        t = 3
        t_ee = pose7_to_se3(g["ee_pose_base"][t])
        depths_m = np.stack(
            [
                g["primary_depth_mm"][t].astype(np.float64) * 1e-3,
                g["wrist_depth_mm"][t].astype(np.float64) * 1e-3,
            ],
            axis=0,
        )
        segs = np.stack([g["primary_seg"][t], g["wrist_seg"][t]], axis=0)
        intr = np.stack([g["primary_intrinsics"], g["wrist_intrinsics"]], axis=0)
        ee2cam = np.stack(
            [
                se3_inv(g["primary_cam2base_cv"][t]) @ t_ee,
                se3_inv(g["wrist_cam2base_cv"][t]) @ t_ee,
            ],
            axis=0,
        )

    occ, pts, valid = build_visible_occ_and_points(
        depths_m, segs, intr, ee2cam, grid, max_points=512
    )
    ref = build_zbuffer_voxel_labels(depths_m, intr, ee2cam, grid)["occ_gt"]
    assert np.array_equal(occ, ref)
    assert int((occ == OCC_FREE).sum()) > 0
    assert int((occ == OCC_SURFACE).sum()) > 0
    assert int((occ == OCC_UNKNOWN).sum()) > 0
    assert int(valid.sum()) > 0
    assert int((pts[valid, 7] > 0.5).sum()) > 0

    p_valid = pts[valid, 0:3]
    assert np.allclose(
        p_valid, np.round(p_valid / POS_QUANTUM_M) * POS_QUANTUM_M, atol=1e-6
    )
    codebook = get_normal_codebook(torch.device("cpu")).numpy()
    n_valid = pts[valid, 3:6]
    assert np.allclose(np.linalg.norm(n_valid, axis=-1), 1.0, atol=1e-5)
    assert np.allclose((n_valid @ codebook.T).max(axis=-1), 1.0, atol=1e-5)
    assert np.all(pts[valid, 6] == 0.0)


@pytest.mark.parametrize(
    ("task_mode", "has_dest"),
    [("pnp_general", True), ("rim_grasp_pick", False)],
)
def test_strict_causality_invariance(
    tmp_path: Path, task_mode: str, has_dest: bool
) -> None:
    """Mutating ALL future frames ``t' > t`` and ALL actions ``[t:]`` leaves ``t`` obs bit-identical."""
    t_probe = 8
    ds_orig = tmp_path / f"orig_{task_mode}"
    ds_mut = tmp_path / f"mut_{task_mode}"
    _write_mock_episode(
        ds_orig,
        "ep_causal",
        num_steps=20,
        num_hold_steps=0,
        preset_name=task_mode,
        has_dest=has_dest,
    )
    ep_mut = _write_mock_episode(
        ds_mut,
        "ep_causal",
        num_steps=20,
        num_hold_steps=0,
        preset_name=task_mode,
        has_dest=has_dest,
    )

    # Aggressively mutate ALL future geometry frames t' > t_probe and ALL actions[t_probe:].
    rng = np.random.default_rng(999)
    with np.load(ep_mut / "geometry_gt.npz") as g:
        mut_geo = {k: np.array(g[k], copy=True) for k in g.files}
    for k in ("ee_pose_base", "target_pose_base"):
        mut_geo[k][t_probe + 1 :, :3] += rng.uniform(
            -0.5, 0.5, size=mut_geo[k][t_probe + 1 :, :3].shape
        ).astype(np.float32)
    if has_dest:
        mut_geo["dest_pose_base"][t_probe + 1 :, :3] += 0.42
    for cam in ("primary", "auxiliary", "wrist"):
        mut_geo[f"{cam}_depth_mm"][t_probe + 1 :] = 0
        mut_geo[f"{cam}_seg"][t_probe + 1 :] = 0
    np.savez_compressed(ep_mut / "geometry_gt.npz", **mut_geo)

    tbl = pq.read_table(ep_mut / "episode.parquet")
    s_mut = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    a_mut = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    # Flip EVERY action from t_probe onward (including t_probe itself!) and future state > t_probe.
    a_mut[t_probe:, :7] += 0.35
    a_mut[t_probe:, 7] = 1.0 - a_mut[t_probe:, 7]
    s_mut[t_probe + 1 :, 7] = 0.001
    pq.write_table(
        pa.table(
            {
                "action": _fsl(a_mut),
                "observation.state": _fsl(s_mut),
                "observation.state_mask": _fsl(np.ones_like(s_mut)),
                "source.timestamp": tbl["source.timestamp"],
                "source.post_policy_hold": tbl["source.post_policy_hold"],
            }
        ),
        ep_mut / "episode.parquet",
    )

    out_orig = tmp_path / f"out_orig_{task_mode}"
    out_mut = tmp_path / f"out_mut_{task_mode}"
    build_shards(
        [ds_orig], out_orig, task_modes=[task_mode], max_points=512, num_workers=1
    )
    build_shards(
        [ds_mut], out_mut, task_modes=[task_mode], max_points=512, num_workers=1
    )

    f_orig = next(out_orig.rglob(f"ep_causal_t{t_probe:04d}.npz"))
    f_mut = next(out_mut.rglob(f"ep_causal_t{t_probe:04d}.npz"))
    with np.load(f_orig) as z0, np.load(f_mut) as z1:
        for key in (
            "points",
            "valid_mask",
            "occ_grid",
            "state",
            "state_mask",
            "ee_pose_base",
            "obj_pose_t_base",
            "obj_pose_goal_base",
        ):
            assert np.array_equal(z0[key], z1[key]), (
                f"Causality violation on {key} for {task_mode}!"
            )
        # Verify the actions really differed (so the mutation was active).
        assert not np.allclose(z0["actions"], z1["actions"])


def test_end_to_end_build_load_and_train_step(tmp_path: Path) -> None:
    """Build shards with canonical presets, keep partial tails, load & step ``GeoActionPolicy``."""
    ds_pnp = tmp_path / "D19-pnp-mock"
    ds_rim = tmp_path / "D23-rim-mock"
    _write_mock_episode(
        ds_pnp,
        "pnp_ep_000",
        num_steps=20,
        num_hold_steps=0,
        preset_name="pnp_general",
        has_dest=True,
    )
    _write_mock_episode(
        ds_rim,
        "rim_ep_000",
        num_steps=20,
        num_hold_steps=0,
        preset_name="rim_grasp_pick",
        has_dest=False,
    )

    out_dir = tmp_path / "geo_action_shards"
    rc = build_shards_main(
        [
            "--dataset-dirs",
            str(ds_pnp),
            str(ds_rim),
            "--output-dir",
            str(out_dir),
            "--task-modes",
            "pnp_general",
            "rim_grasp_pick",
            "--grid-preset",
            "fine",
            "--max-points",
            "512",
            "--pick-lift-goal-m",
            "0.14",
            "--sample-stride",
            "1",
            "--num-workers",
            "2",
            "--seed",
            "123",
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_episodes_converted"] == 2
    assert manifest["total_episodes_skipped"] == 0
    # All 20 steps per episode kept (including partial trailing chunks t=13..19!).
    assert manifest["total_samples"] == 40
    assert manifest["grid_dims"] == [64, 64, 64]
    assert manifest["grid_voxel_size_m"] == pytest.approx(0.005)
    assert manifest["active_points_stats"]["zero_active_samples"] == 0
    assert manifest["contact_mode_counts"][str(CONTACT_APPROACH)] > 0
    assert manifest["contact_mode_counts"][str(CONTACT_GRASP_CARRY)] > 0
    assert manifest["contact_mode_counts"][str(CONTACT_RELEASE)] > 0

    # Verify trailing frame t=19 has partial action_mask [1, 0, 0, 0, 0, 0, 0, 0].
    tail_path = next(out_dir.rglob("pnp_ep_000_t0019.npz"))
    with np.load(tail_path) as z_tail:
        assert np.array_equal(
            z_tail["action_mask"], np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        )

    dataset = GeoActionShardDataset(out_dir, max_points=512, occ_voxel_size_m=0.005)
    assert len(dataset) == manifest["total_samples"]

    recomp_ds = GeoActionShardDataset(
        out_dir, max_points=512, recompute_goal_flow=True, occ_voxel_size_m=0.005
    )
    upright_values: set[float] = set()
    for idx in (0, 8, 18, 20, 28, 38):
        item = dataset[idx]
        item_re = recomp_ds[idx]
        pts = item["points"]
        valid = item["valid_mask"]
        assert pts.shape == (512, POINT_FEATURE_DIM)
        assert valid.shape == (512,)
        assert item["occ_grid"].shape == (64, 64, 64)
        assert item["occ_grid"].dtype == torch.uint8
        assert item["state"].shape == (5,)
        assert item["state_mask"].shape == (5,)
        assert item["actions"].shape == (8, 10)
        assert item["action_mask"].shape == (8,)
        for tensor in item.values():
            assert torch.isfinite(tensor).all()

        act_mask = valid & (pts[:, 7] > 0.5)
        assert int(act_mask.sum()) > 0
        assert torch.allclose(pts[:, 8:11], item_re["points"][:, 8:11], atol=1e-5)
        assert torch.allclose(
            pts[~act_mask, 8:11], torch.zeros_like(pts[~act_mask, 8:11])
        )
        upright_values.add(float(item["state"][4].item()))
        assert float(item["state"][:3].norm()) == pytest.approx(1.0, abs=1e-4)
        assert 0.0 <= float(item["state"][3]) <= 1.0

    assert upright_values == {0.0, 1.0}

    # Verify pure-translational causal goal_delta_p_ee on PnP (dest) and Rim (z_0 + 0.14).
    pnp_t0_path = next(out_dir.rglob("pnp_ep_000_t0000.npz"))
    with (
        np.load(pnp_t0_path) as z0,
        np.load(ds_pnp / "episodes/pnp_ep_000/geometry_gt.npz") as g_pnp,
    ):
        tbl = pq.read_table(ds_pnp / "episodes/pnp_ep_000/episode.parquet")
        s_raw = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
        a_raw = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)
        expected_act, _ = encode_actions(
            s_raw[0],
            a_raw[:8],
            np.ones((8, 8), dtype=bool),
            np.ones((8,), dtype=bool),
            EE_LOCAL_REPRESENTATION,
        )
        assert np.allclose(z0["actions"], expected_act, atol=1e-5)
        # Goal preserves target orientation (no receptacle spin) and uses dest translation.
        assert np.allclose(
            z0["obj_pose_goal_base"][:3, :3], z0["obj_pose_t_base"][:3, :3], atol=1e-5
        )
        assert np.allclose(
            z0["obj_pose_goal_base"][:3, 3], g_pnp["dest_pose_base"][0, :3], atol=1e-5
        )
        direct_flow = compute_surface_goal_flow(
            z0["points"][:, 0:3],
            z0["ee_pose_base"],
            z0["obj_pose_t_base"],
            z0["obj_pose_goal_base"],
            active_mask=z0["points"][:, 7] * z0["valid_mask"].astype(np.float32),
        )
        assert np.allclose(z0["points"][:, 8:11], direct_flow, atol=1e-5)
        expected_grip = np.clip(s_raw[0, 7] / DEFAULT_MAX_GRIPPER_WIDTH_M, 0.0, 1.0)
        assert float(z0["state"][3]) == pytest.approx(expected_grip, abs=1e-5)

    rim_t8_path = next(out_dir.rglob("rim_ep_000_t0008.npz"))
    with (
        np.load(rim_t8_path) as zr,
        np.load(ds_rim / "episodes/rim_ep_000/geometry_gt.npz") as g_rim,
    ):
        expected_goal = compute_causal_goal_pose(
            g_rim["target_pose_base"][8],
            g_rim["target_pose_base"][0],
            g_rim["dest_pose_base"][8],
            pick_lift_goal_m=DEFAULT_PICK_LIFT_GOAL_M,
        )
        assert np.allclose(zr["obj_pose_goal_base"], expected_goal, atol=1e-5)
        assert float(zr["obj_pose_goal_base"][2, 3]) == pytest.approx(
            float(g_rim["target_pose_base"][0, 2]) + DEFAULT_PICK_LIFT_GOAL_M, abs=1e-5
        )

    # Run 1 full forward + backward step through GeoActionPolicy (including a tail chunk).
    torch.manual_seed(0)
    cfg = GeoActionConfig(
        dim=64,
        heads=4,
        mlp_ratio=2.0,
        num_anchors=16,
        knn_k=8,
        point_layers=2,
        scene_fusion_layers=1,
        dec_layers=2,
        grid_out_size=(2, 2, 2),
        num_t_samples=2,
    )
    policy = GeoActionPolicy(cfg)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    loss, metrics = policy.compute_loss(
        batch["points"],
        batch["valid_mask"],
        batch["occ_grid"],
        batch["state"],
        batch["actions"],
        state_mask=batch["state_mask"],
        action_mask=batch["action_mask"],
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    grad_norms = [
        float(p.grad.norm()) for p in policy.parameters() if p.grad is not None
    ]
    assert grad_norms and all(math.isfinite(g) for g in grad_norms)


def test_causal_contact_modes_and_canonical_task_intents(tmp_path: Path) -> None:
    """Canonical task presets, causal drawer open/close disambiguation, and adaptive pre-open."""
    # 1) Canonical preset & alias mapping.
    assert canonicalize_task_mode("pick_d16") == "pick_d16"
    assert canonicalize_task_mode("pick") == "pick_d16"
    assert canonicalize_task_mode("pnp_general") == "pnp_general"
    assert canonicalize_task_mode("stacking_blocks") == "stacking_blocks"
    assert canonicalize_task_mode("drawer_open_close") == "drawer_open_close"
    assert canonicalize_task_mode("push_to_target") == "push_to_target"
    assert canonicalize_task_mode("rim_grasp_pick") == "rim_grasp_pick"
    with pytest.raises(ValueError, match="Unsupported task mode"):
        canonicalize_task_mode("unknown_primitive")

    # 2) Causal drawer_open_close separation from prompt / meta.json (no future actions!).
    assert resolve_causal_task_intent(
        "drawer_open_close", {"task": "Open the drawer."}
    ) == (
        "drawer_open",
        None,
    )
    assert resolve_causal_task_intent(
        "drawer_open_close", {"task": "Push the drawer closed."}
    ) == ("drawer_close", None)
    assert resolve_causal_task_intent(
        "drawer_open_close", {"primitive": "drawer_close", "contact_mode": 2}
    ) == ("drawer_close", 2)

    # 3) Adaptive pre-open (w0=0.060) causal 0 -> 1 -> 3 transitions without action inputs.
    t_len = 20
    ee_pos = np.zeros((t_len, 3), dtype=np.float64)
    ee_pos[:6, 2] = np.linspace(0.20, 0.08, 6)
    tgt_pos = np.zeros((t_len, 3), dtype=np.float64)
    tgt_pos[6:14, 0] = np.linspace(0.0, 0.10, 8)
    tgt_pos[14:, 0] = 0.10
    dst_pos = np.tile(np.array([[0.10, 0.0, 0.0]], dtype=np.float64), (t_len, 1))
    widths_preopen = np.array([0.060] * 6 + [0.042] * 8 + [0.058] * 6)
    modes = derive_causal_contact_modes(
        widths_preopen, ee_pos, tgt_pos, dst_pos, task_intent="pnp_general"
    )
    assert np.all(modes[:6] == CONTACT_APPROACH)
    assert np.all(modes[6:14] == CONTACT_GRASP_CARRY)
    assert np.all(modes[14:] == CONTACT_RELEASE)

    # 4) Push & drawer_close emit CONTACT_PUSH_PRESS purely from causal task intent.
    for intent in ("push_to_target", "drawer_close"):
        m_push = derive_causal_contact_modes(
            widths_preopen, ee_pos, tgt_pos, dst_pos, task_intent=intent
        )
        assert np.all(m_push == CONTACT_PUSH_PRESS)

    # 5) End-to-end drawer dataset using train.jsonl prompt disambiguation.
    ds_drawer = tmp_path / "D21-drawer"
    ep_open = _write_mock_episode(
        ds_drawer,
        "drw_open",
        num_steps=12,
        num_hold_steps=0,
        preset_name="drawer_open_close",
    )
    ep_close = _write_mock_episode(
        ds_drawer,
        "drw_close",
        num_steps=12,
        num_hold_steps=0,
        preset_name="drawer_open_close",
    )
    (ds_drawer / "train.jsonl").write_text(
        json.dumps(
            {
                "data_file": str(ep_open / "episode.parquet"),
                "task": "Pull open the drawer.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "data_file": str(ep_close / "episode.parquet"),
                "task": "Close the drawer.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert infer_task_mode(ds_drawer) == "drawer_open_close"
    out_drw = tmp_path / "out_drw"
    manifest = build_shards([ds_drawer], out_drw, max_points=256, num_workers=1)
    assert manifest["contact_mode_counts"][str(CONTACT_PUSH_PRESS)] == 12
    assert manifest["contact_mode_counts"][str(CONTACT_APPROACH)] > 0
    assert manifest["contact_mode_counts"][str(CONTACT_GRASP_CARRY)] > 0


def test_validation_missing_keys_and_10d_passthrough(tmp_path: Path) -> None:
    """Malformed episodes skip cleanly per-dataset; pre-encoded 10D actions pass through."""
    ds0 = tmp_path / "ds0_10d"
    ds1 = tmp_path / "ds1_malformed"
    _write_mock_episode(
        ds0, "ep_10d", num_steps=10, num_hold_steps=0, pre_encoded_10d=True
    )
    bad_missing = _write_mock_episode(
        ds1, "ep_missing_dest", num_steps=10, num_hold_steps=0
    )
    with np.load(bad_missing / "geometry_gt.npz") as g:
        no_dest = {k: g[k] for k in g.files if k != "dest_pose_base"}
    np.savez_compressed(bad_missing / "geometry_gt.npz", **no_dest)

    bad_wrist = _write_mock_episode(
        ds1, "ep_missing_wrist_seg", num_steps=10, num_hold_steps=0
    )
    with np.load(bad_wrist / "geometry_gt.npz") as g:
        no_wseg = {k: g[k] for k in g.files if k != "wrist_seg"}
    np.savez_compressed(bad_wrist / "geometry_gt.npz", **no_wseg)

    out_dir = tmp_path / "out_val"
    manifest = build_shards(
        [ds0, ds1],
        out_dir,
        task_modes=["pnp_general", "stacking_blocks"],
        max_points=256,
        num_workers=1,
    )
    assert manifest["datasets"][0]["episodes_converted"] == 1
    assert manifest["datasets"][0]["episodes_skipped"] == 0
    assert manifest["datasets"][1]["episodes_converted"] == 0
    assert manifest["datasets"][1]["episodes_skipped"] == 2

    # Check 10D passthrough + partial tail masking at t=9.
    with np.load(next(out_dir.rglob("ep_10d_t0009.npz"))) as z9:
        assert z9["actions"].shape == (8, 10)
        assert np.array_equal(
            z9["action_mask"], np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        )
        assert np.allclose(z9["actions"][0, :3], 0.01, atol=1e-6)
        assert np.allclose(z9["actions"][1:], 0.0)

    with pytest.raises(ValueError, match="--task-modes"):
        build_shards([ds0, ds1], tmp_path / "out2", task_modes=["pnp", "stack", "rim"])

    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No valid episodes"):
        build_shards([empty_dir], tmp_path / "out3", num_workers=1)


def test_v2_interface_fields_grid_clip_and_strict_causality(tmp_path: Path) -> None:
    """v2 shards emit 15-dim causal state, Plücker rays, grid-clipped points, and zero unc/cm."""
    t_probe = 8
    ds_pnp = tmp_path / "ds_v2_pnp"
    ds_pnp_mut = tmp_path / "ds_v2_pnp_mut"
    ds_push = tmp_path / "ds_v2_push"
    _write_mock_episode(
        ds_pnp,
        "ep_v2",
        num_steps=20,
        num_hold_steps=0,
        preset_name="pnp_general",
        has_dest=True,
    )
    ep_mut = _write_mock_episode(
        ds_pnp_mut,
        "ep_v2",
        num_steps=20,
        num_hold_steps=0,
        preset_name="pnp_general",
        has_dest=True,
    )
    _write_mock_episode(
        ds_push,
        "ep_push",
        num_steps=12,
        num_hold_steps=0,
        preset_name="push_to_target",
        has_dest=True,
    )

    # Mutate ALL future frames t' > t_probe and ALL actions[t_probe:] (including t_probe!).
    with np.load(ep_mut / "geometry_gt.npz") as g:
        mut_geo = {k: np.array(g[k], copy=True) for k in g.files}
    mut_geo["ee_pose_base"][t_probe + 1 :, :3] += 0.35
    mut_geo["target_pose_base"][t_probe + 1 :, :3] -= 0.25
    mut_geo["dest_pose_base"][t_probe + 1 :, :3] += 0.40
    for cam in ("primary", "auxiliary", "wrist"):
        mut_geo[f"{cam}_depth_mm"][t_probe + 1 :] = 0
        mut_geo[f"{cam}_seg"][t_probe + 1 :] = 0
    np.savez_compressed(ep_mut / "geometry_gt.npz", **mut_geo)

    tbl = pq.read_table(ep_mut / "episode.parquet")
    s_mut = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    a_mut = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    a_mut[t_probe:, :7] += 0.30
    a_mut[t_probe:, 7] = 1.0 - a_mut[t_probe:, 7]
    s_mut[t_probe + 1 :, 7] = 0.002
    pq.write_table(
        pa.table(
            {
                "action": _fsl(a_mut),
                "observation.state": _fsl(s_mut),
                "observation.state_mask": _fsl(np.ones_like(s_mut)),
                "source.timestamp": tbl["source.timestamp"],
                "source.post_policy_hold": tbl["source.post_policy_hold"],
            }
        ),
        ep_mut / "episode.parquet",
    )

    out_v2 = tmp_path / "out_v2"
    out_v2_mut = tmp_path / "out_v2_mut"
    rc = build_shards_main(
        [
            "--dataset-dirs",
            str(ds_pnp),
            str(ds_push),
            "--output-dir",
            str(out_v2),
            "--max-points",
            "512",
            "--num-workers",
            "1",
            "--v2-interface",
            "--num-rays",
            "24",
            "--seed",
            "77",
        ]
    )
    assert rc == 0
    build_shards(
        [ds_pnp_mut],
        out_v2_mut,
        max_points=512,
        num_workers=1,
        v2_interface=True,
        num_rays=24,
        seed=77,
    )

    manifest = json.loads((out_v2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["v2_interface"] is True
    assert manifest["num_rays"] == 24
    assert manifest["state_dim"] == V2_STATE_DIM

    grid = VoxelGrid.fine_grasp()
    bmin = np.asarray(grid.bounds_min, dtype=np.float32) - 1e-5
    bmax = np.asarray(grid.bounds_max, dtype=np.float32) + 1e-5

    f_orig = next(out_v2.rglob(f"ep_v2_t{t_probe:04d}.npz"))
    f_mut = next(out_v2_mut.rglob(f"ep_v2_t{t_probe:04d}.npz"))
    with np.load(f_orig) as z0, np.load(f_mut) as z1:
        for key in (
            "points",
            "valid_mask",
            "occ_grid",
            "ray_tokens",
            "ray_valid",
            "state",
            "state_mask",
        ):
            assert np.array_equal(z0[key], z1[key]), f"v2 causality leak on {key}!"
        assert z0["state"].shape == (V2_STATE_DIM,)
        assert z0["state_mask"].shape == (V2_STATE_DIM,)
        assert np.all(z0["state_mask"] == 1.0)
        assert z0["ray_tokens"].shape == (24, RAY_FEATURE_DIM)
        assert z0["ray_valid"].shape == (24,)
        assert int(z0["ray_valid"].sum()) >= 2
        # Zero unc (ch 6) and contact_mode (ch 11) in v2.
        assert np.all(z0["points"][:, 6] == 0.0)
        assert np.all(z0["points"][:, 11] == 0.0)
        # All valid points strictly inside the 5mm fine_grasp grid box.
        vpts = z0["points"][z0["valid_mask"], 0:3]
        assert vpts.shape[0] > 0
        assert np.all(vpts >= bmin) and np.all(vpts <= bmax)

    # Verify exact 15-dim causal state values against raw parquet + geometry_gt at t=0 and t=8.
    with np.load(ds_pnp / "episodes/ep_v2/geometry_gt.npz") as g:
        ee_p7 = np.asarray(g["ee_pose_base"], dtype=np.float64)
    tbl_orig = pq.read_table(ds_pnp / "episodes/ep_v2/episode.parquet")
    s_raw = np.asarray(tbl_orig["observation.state"].to_pylist(), dtype=np.float64)
    a_raw = np.asarray(tbl_orig["action"].to_pylist(), dtype=np.float64)
    sm_raw = np.asarray(
        tbl_orig["observation.state_mask"].to_pylist(), dtype=np.float64
    )

    for step_t in (0, t_probe):
        expected_s, expected_sm = build_v2_causal_state(
            step_t,
            pose7_to_se3(ee_p7[step_t]),
            ee_p7[:, :3],
            s_raw[:, -1],
            sm_raw,
            a_raw,
            has_dest=True,
            is_push=False,
        )
        with np.load(next(out_v2.rglob(f"ep_v2_t{step_t:04d}.npz"))) as zt:
            assert np.allclose(zt["state"], expected_s, atol=1e-6)
            assert np.allclose(zt["state_mask"], expected_sm, atol=1e-6)
            assert float(zt["state"][12]) == 0.0  # upright_lock
            assert float(zt["state"][13]) == 1.0  # has_dest
            assert float(zt["state"][14]) == 0.0  # is_push
            if step_t == 0:
                assert float(zt["state"][6]) == pytest.approx(
                    1.0 - float(zt["state"][5]), abs=1e-6
                )
                assert np.allclose(zt["state"][7:10], 0.0)
                assert float(zt["state"][11]) == 0.0
            else:
                assert float(zt["state"][6]) == pytest.approx(
                    float(np.clip(a_raw[step_t - 1, -1], 0.0, 1.0)), abs=1e-6
                )

    with np.load(next(out_v2.rglob("ep_push_t0004.npz"))) as zp:
        assert float(zp["state"][14]) == 1.0  # is_push

    # End-to-end train_geo_action CLI run on v2 shards (auto-infers state_dim=15 + task_balanced).
    ckpt_out = tmp_path / "train_v2_out"
    train_geo_action_main(
        [
            "--output-dir",
            str(ckpt_out),
            "--oracle-data-dir",
            str(out_v2),
            "--dim",
            "64",
            "--heads",
            "4",
            "--num-anchors",
            "16",
            "--knn-k",
            "8",
            "--point-layers",
            "1",
            "--scene-fusion-layers",
            "1",
            "--dec-layers",
            "1",
            "--max-points",
            "128",
            "--num-rays",
            "24",
            "--num-t-samples",
            "2",
            "--ablate-zero-unc",
            "--task-balanced",
            "--empty-fine-box-prob",
            "0.5",
            "--single-view-ray-drop-prob",
            "0.5",
            "--max-steps",
            "2",
            "--global-batch-size",
            "4",
            "--micro-batch-size",
            "4",
            "--num-workers",
            "0",
            "--precision",
            "fp32",
            "--save-at-steps",
            "2",
        ]
    )
    saved_cfg = json.loads(
        (ckpt_out / "global_step_2/actor/config.json").read_text(encoding="utf-8")
    )
    assert saved_cfg["state_dim"] == V2_STATE_DIM
    assert saved_cfg["num_rays"] == 24
    assert saved_cfg["ablate_zero_unc"] is True


def test_v2_far_field_ray_only_frame_retention(tmp_path: Path) -> None:
    """Far-field target outside 5 mm fine grid has 0 active points yet is kept via >= 2 rays."""
    ds_far = tmp_path / "ds_far_field"
    ep_dir = _write_mock_episode(
        ds_far, "ep_far", num_steps=4, num_hold_steps=0, preset_name="pnp_general"
    )
    # Re-render geometry_gt with the target placed 0.45 m away (outside 5 mm fine_grasp box).
    with np.load(ep_dir / "geometry_gt.npz") as g:
        geo = {k: np.array(g[k], copy=True) for k in g.files}
    hw = tuple(int(v) for v in geo["primary_depth_mm"].shape[1:])
    intr = geo["primary_intrinsics"]
    for t in range(4):
        p_ee = geo["ee_pose_base"][t, :3].astype(np.float64)
        far_tgt = p_ee + np.array([0.45, 0.0, -0.05], dtype=np.float64)
        geo["target_pose_base"][t, :3] = far_tgt.astype(np.float32)
        c2b_ext = _look_at_cv(p_ee + np.array([0.20, 0.35, 0.25]), far_tgt)
        c2b_w = _look_at_cv(p_ee + np.array([0.0, -0.04, -0.05]), far_tgt)
        for cam, mat in (
            ("primary", c2b_ext),
            ("auxiliary", c2b_ext),
            ("wrist", c2b_w),
        ):
            d_t, s_t = _render_analytic_view(
                mat,
                intr,
                hw,
                table_z=float(p_ee[2]) - 0.14,
                target_center=far_tgt,
                target_half=0.04,
                dest_center=None,
                dest_half=0.02,
            )
            geo[f"{cam}_cam2base_cv"][t] = mat.astype(np.float32)
            geo[f"{cam}_depth_mm"][t] = d_t
            geo[f"{cam}_seg"][t] = s_t
    np.savez_compressed(ep_dir / "geometry_gt.npz", **geo)

    out_v2 = tmp_path / "out_far_v2"
    manifest = build_shards(
        [ds_far],
        out_v2,
        max_points=256,
        min_active_points=10,
        num_workers=1,
        v2_interface=True,
        num_rays=16,
    )
    assert manifest["total_samples"] == 4
    assert manifest["active_points_stats"]["zero_active_samples"] == 4
    grid = VoxelGrid.fine_grasp()
    bmin = np.asarray(grid.bounds_min, dtype=np.float32) - 1e-5
    bmax = np.asarray(grid.bounds_max, dtype=np.float32) + 1e-5
    for npz_path in sorted(out_v2.rglob("*.npz")):
        with np.load(npz_path) as z:
            n_act = int(np.sum(z["valid_mask"] & (z["points"][:, 7] > 0.5)))
            assert n_act == 0
            assert int(z["ray_valid"].sum()) >= 2
            if bool(z["valid_mask"].any()):
                vpts = z["points"][z["valid_mask"], 0:3]
                assert np.all(vpts >= bmin) and np.all(vpts <= bmax)


def test_task_balanced_sampler_and_empty_fine_box_plucker_aug() -> None:
    """TaskBalancedSampler balances DDP ranks; augment_3d_sample rigidly transforms Plücker rays."""
    groups = {"ds00_pnp": list(range(0, 40)), "ds01_rim": list(range(40, 45))}

    # Single-rank and 4-rank DDP exact 50/50 task balance + disjoint rank partitioning.
    for world in (1, 4):
        per_rank_lists = []
        for r in range(world):
            samp = TaskBalancedSampler(groups, num_replicas=world, rank=r, seed=13)
            samp.set_epoch(0)
            idxs = list(samp)
            assert len(idxs) == len(samp)
            per_rank_lists.append(idxs)
        combined = [idx for sub in per_rank_lists for idx in sub]
        n_pnp = sum(1 for i in combined if i < 40)
        n_rim = sum(1 for i in combined if i >= 40)
        assert n_pnp == n_rim
        assert len({len(sub) for sub in per_rank_lists}) == 1
        # Epoch 1 changes ordering deterministically.
        s0 = TaskBalancedSampler(groups, num_replicas=world, rank=0, seed=13)
        s0.set_epoch(1)
        assert list(s0) != per_rank_lists[0]

    # Plücker incidence invariance under exact shared rigid (rot, trans) transform:
    # A point p on ray (d, m = c x d) must satisfy p' x d' == m' after augmentation.
    origin = np.array([-0.16, -0.16, -0.04], dtype=np.float64)
    cam_c = np.array([0.30, -0.20, 0.25], dtype=np.float64)
    ray_d = np.array([-0.6, 0.4, -0.2], dtype=np.float64)
    ray_d /= np.linalg.norm(ray_d)
    ray_m = np.cross(cam_c, ray_d)
    p_on_ray = cam_c + 0.42 * ray_d

    pts = np.zeros((16, POINT_FEATURE_DIM), dtype=np.float32)
    pts[0, 0:3] = p_on_ray.astype(np.float32)
    pts[0, 3:6] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    pts[0, 7] = 1.0
    valid = np.zeros((16,), dtype=bool)
    valid[0] = True
    occ = np.full((8, 8, 8), OCC_FREE, dtype=np.uint8)

    rays = np.zeros((4, RAY_FEATURE_DIM), dtype=np.float32)
    rays[0, 0:3] = ray_d.astype(np.float32)
    rays[0, 3:6] = ray_m.astype(np.float32)
    rays[0, 6] = 0.0  # external
    rays[0, 7] = 1.0
    rays[1, 0:3] = ray_d.astype(np.float32)
    rays[1, 3:6] = ray_m.astype(np.float32)
    rays[1, 6] = 1.0  # wrist
    rays[1, 7] = 1.0
    rvalid = np.array([True, True, False, False], dtype=bool)

    pts_aug, val_aug, _, rays_aug, rval_aug = augment_3d_sample(
        pts,
        valid,
        occ,
        rng=np.random.default_rng(101),
        extrinsic_rot_deg=5.0,
        extrinsic_trans_m=0.03,
        occ_origin=origin,
        occ_voxel_size_m=0.04,
        ray_tokens=rays,
        ray_valid=rvalid,
    )
    assert np.array_equal(val_aug, valid)
    assert np.array_equal(rval_aug, rvalid)
    p_new = pts_aug[0, 0:3].astype(np.float64)
    d_new = rays_aug[0, 0:3].astype(np.float64)
    m_new = rays_aug[0, 3:6].astype(np.float64)
    assert np.linalg.norm(d_new) == pytest.approx(1.0, abs=1e-5)
    assert abs(float(np.dot(d_new, m_new))) < 1e-5
    assert np.allclose(np.cross(p_new, d_new), m_new, atol=1e-5)
    assert np.all(rays_aug[~rval_aug] == 0.0)

    # Empty-fine-box must NOT trigger when active centroid is close (< 0.14 m).
    pts_close = pts.copy()
    pts_close[0, 0:3] = np.array([0.02, 0.01, 0.05], dtype=np.float32)
    _, val_close, occ_close, _, rval_close = augment_3d_sample(
        pts_close,
        valid,
        occ,
        rng=np.random.default_rng(202),
        ray_tokens=rays,
        ray_valid=rvalid,
        empty_fine_box_prob=1.0,
        single_view_ray_drop_prob=1.0,
    )
    assert bool(val_close[0])
    assert int(np.sum(occ_close == OCC_FREE)) > 0
    assert np.array_equal(rval_close, rvalid)

    # Empty-fine-box + single-view ray drop triggers when active centroid >= 0.14 m.
    pts_far = pts.copy()
    pts_far[0, 0:3] = np.array([0.0, 0.0, 0.22], dtype=np.float32)
    pts_empty, val_empty, occ_empty, rays_empty, rval_empty = augment_3d_sample(
        pts_far,
        valid,
        occ,
        rng=np.random.default_rng(303),
        ray_tokens=rays,
        ray_valid=rvalid,
        empty_fine_box_prob=1.0,
        single_view_ray_drop_prob=1.0,
    )
    assert not bool(val_empty.any())
    assert np.all(pts_empty == 0.0)
    assert np.all(occ_empty == OCC_UNKNOWN)
    # External ray kept, wrist ray dropped & zeroed.
    assert bool(rval_empty[0]) and not bool(rval_empty[1])
    assert np.all(rays_empty[1] == 0.0)
