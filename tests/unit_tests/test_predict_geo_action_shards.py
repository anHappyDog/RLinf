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

"""Unit tests for ``examples/sft/predict_geo_action_shards.py``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from examples.sft.build_geo_action_shards import (
    POS_QUANTUM_M,
    build_v2_causal_state,
    pose7_to_se3,
    se3_inv,
)
from examples.sft.predict_geo_action_shards import (
    _merge_stagec_shard_manifests,
    _prepare_stagec_episode,
    decode_mp4_frames,
    export_stageb_dataset,
    load_geo_expert,
    main,
    predict_stagec_shards,
    scale_intrinsics,
)
from examples.sft.train_3d_expert import (
    GeoExpertDataset,
    compute_geo_expert_loss,
    save_checkpoint,
)
from examples.sft.train_geo_action import GeoActionShardDataset
from rlinf.data.datasets.openpi_official.action_space import fr3_fk
from rlinf.models.embodiment.geo_action import (
    POINT_FEATURE_DIM,
    RAY_FEATURE_DIM,
    V2_STATE_DIM,
    GeoActionConfig,
    GeoActionPolicy,
    compute_surface_goal_flow,
)
from rlinf.models.embodiment.geo_expert import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
    get_normal_codebook,
)

_TINY_DINOV2_CFG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2,
    "patch_size": 14,
    "image_size": 56,
}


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


def _write_rgb_mp4(path: Path, frames_rgb: np.ndarray, fps: float = 15.0) -> None:
    t, h, w, c = frames_rgb.shape
    assert c == 3
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    try:
        for i in range(t):
            vw.write(cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2BGR))
    finally:
        vw.release()


def _fsl(arr: np.ndarray) -> pa.FixedSizeListArray:
    c = np.ascontiguousarray(arr, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(c.reshape(-1)), c.shape[1])


def _write_mock_datagen_episode(
    dataset_dir: Path,
    episode_name: str,
    *,
    num_steps: int = 16,
    num_hold_steps: int = 2,
    geo_hw: tuple[int, int] = (48, 64),
    rgb_hw: tuple[int, int] = (72, 96),
    preset_name: str = "pnp_general",
    has_dest: bool = True,
    seed: int = 0,
    mutate_after_step: int | None = None,
) -> Path:
    """Create a complete mock ``vla_sim_datagen`` episode with MP4s, geometry_gt, and parquet."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = dataset_dir / "COLLECTION_CONFIG.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({"preset_name": preset_name}), encoding="utf-8")

    ep_dir = dataset_dir / "episodes" / episode_name
    ep_dir.mkdir(parents=True, exist_ok=True)
    gh, gw = geo_hw
    rh, rw = rgb_hw
    rng = np.random.default_rng(seed)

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
    table_z = float(p_ee0[2]) - 0.12
    dest_pos = (
        np.array([p_ee0[0] + 0.05, p_ee0[1] - 0.05, table_z + 0.025], dtype=np.float64)
        if has_dest
        else None
    )

    for t in range(num_steps):
        frac = float(t) / float(max(num_steps - 1, 1))
        q_t = q_base + np.array(
            [0.06 * frac, 0.04 * frac, 0.0, -0.04 * frac, 0.0, 0.03 * frac, 0.0],
            dtype=np.float64,
        )
        if mutate_after_step is not None and t > mutate_after_step:
            q_t = q_t + np.array([0.12, -0.08, 0.05, 0.06, -0.04, 0.05, 0.1])
        p_ee, r_ee = fr3_fk(q_t)
        grip_w = 0.080 if t < num_steps // 2 else 0.040
        if mutate_after_step is not None and t > mutate_after_step:
            grip_w = 0.015
        states_8[t, :7] = q_t.astype(np.float32)
        states_8[t, 7] = np.float32(grip_w)
        actions_8[t, :7] = (q_t + 0.005).astype(np.float32)
        actions_8[t, 7] = np.float32(grip_w)

        ee_pose7[t, :3] = p_ee.astype(np.float32)
        ee_pose7[t, 3:7] = _mat_to_quat_wxyz(r_ee).astype(np.float32)

        tgt_pos = np.array(
            [p_ee0[0] + 0.01, p_ee0[1] + 0.01, table_z + 0.030], dtype=np.float64
        )
        if mutate_after_step is not None and t > mutate_after_step:
            tgt_pos = tgt_pos + np.array([0.09, -0.07, 0.04])
        tgt_pose7[t, :3] = tgt_pos.astype(np.float32)
        tgt_pose7[t, 3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        if dest_pos is not None:
            dp = dest_pos.copy()
            if mutate_after_step is not None and t > mutate_after_step:
                dp = dp + np.array([-0.08, 0.06, 0.02])
            dst_pose7[t, :3] = dp.astype(np.float32)
            dst_pose7[t, 3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    table = pa.table(
        {
            "observation.state": _fsl(states_8),
            "observation.state_mask": _fsl(np.ones_like(states_8)),
            "action": _fsl(actions_8),
            "source.post_policy_hold": pa.array(holds),
        }
    )
    pq.write_table(table, ep_dir / "episode.parquet")

    intr_geo = np.array([gw * 0.9, gh * 1.2, gw * 0.5, gh * 0.5], dtype=np.float32)
    cam_pos_ext = {
        "primary": p_ee0 + np.array([0.32, 0.20, 0.14], dtype=np.float64),
        "auxiliary": p_ee0 + np.array([-0.28, 0.24, 0.16], dtype=np.float64),
    }

    geo_payload: dict[str, np.ndarray] = {
        "ee_pose_base": ee_pose7,
        "target_pose_base": tgt_pose7,
        "dest_pose_base": dst_pose7,
    }
    for cam in ("primary", "auxiliary", "wrist"):
        depths = np.zeros((num_steps, gh, gw), dtype=np.uint16)
        segs = np.zeros((num_steps, gh, gw), dtype=np.uint8)
        c2b = np.zeros((num_steps, 4, 4), dtype=np.float32)
        rgb_frames = np.zeros((num_steps, rh, rw, 3), dtype=np.uint8)
        for t in range(num_steps):
            tgt_c = tgt_pose7[t, :3].astype(np.float64)
            dst_c = dst_pose7[t, :3].astype(np.float64) if has_dest else None
            if cam == "wrist":
                w_pos = ee_pose7[t, :3].astype(np.float64) + np.array(
                    [0.02, -0.04, 0.03]
                )
                mat = _look_at_cv(w_pos, tgt_c)
            else:
                mat = _look_at_cv(cam_pos_ext[cam], tgt_c)
            c2b[t] = mat.astype(np.float32)
            d_mm, seg = _render_analytic_view(
                mat,
                intr_geo,
                geo_hw,
                table_z=table_z,
                target_center=tgt_c,
                target_half=0.032,
                dest_center=dst_c,
                dest_half=0.025,
            )
            depths[t] = d_mm
            segs[t] = seg
            # Deterministic synthetic RGB texture encoding step index + seg regions.
            base_col = int((30 + t * 11 + (70 if cam == "wrist" else 0)) % 220)
            frame = np.full((rh, rw, 3), base_col, dtype=np.uint8)
            seg_up = cv2.resize(seg, (rw, rh), interpolation=cv2.INTER_NEAREST)
            frame[seg_up == 1] = np.array([220, 40, 40], dtype=np.uint8)
            frame[seg_up == 2] = np.array([40, 200, 60], dtype=np.uint8)
            if mutate_after_step is not None and t > mutate_after_step:
                frame = rng.integers(0, 255, size=(rh, rw, 3), dtype=np.uint8)
            rgb_frames[t] = frame

        geo_payload[f"{cam}_depth_mm"] = depths
        geo_payload[f"{cam}_seg"] = segs
        geo_payload[f"{cam}_cam2base_cv"] = c2b
        geo_payload[f"{cam}_intrinsics"] = intr_geo
        _write_rgb_mp4(ep_dir / f"{cam}_rgb.mp4", rgb_frames)

    np.savez_compressed(ep_dir / "geometry_gt.npz", **geo_payload)
    return ep_dir


def _build_tiny_geo_expert_ckpt(
    ckpt_root: Path,
    *,
    grid_dims: tuple[int, int, int] = (16, 16, 16),
    voxel_size: float = 0.02,
) -> Path:
    """Create a deterministic tiny ``GeoExpert`` checkpoint that predicts visible surfaces."""
    torch.manual_seed(123)
    cfg = GeoExpertConfig(
        grid_origin=(-0.16, -0.16, -0.04),
        voxel_size=voxel_size,
        grid_dims=grid_dims,
        lateral_channels=(16, 32, 64),
        unet_channels=(16, 32, 64, 128),
        dinov2_config=_TINY_DINOV2_CFG,
        freeze_dinov2=True,
    )
    model = GeoExpert(cfg, load_pretrained=False)
    # Bias occ_head so class OCC_SURFACE (1) wins cleanly on non-trivial voxels.
    with torch.no_grad():
        model.unet.occ_head.weight.mul_(0.05)
        model.unet.occ_head.bias.copy_(torch.tensor([-2.0, 2.5, -1.5]))
    return save_checkpoint(ckpt_root, step=100, model=model, cfg=cfg)


def test_scale_intrinsics_and_mp4_decode(tmp_path: Path) -> None:
    """Intrinsics scaling is linear in (W, H) and sequential MP4 decode returns exact frames."""
    intr = np.array([100.0, 120.0, 32.0, 24.0], dtype=np.float32)
    scaled = scale_intrinsics(intr, (48, 64), (180, 320))
    assert np.allclose(scaled, [500.0, 450.0, 160.0, 90.0], atol=1e-5)
    assert np.allclose(scale_intrinsics(intr, (48, 64), (48, 64)), intr)

    frames = np.stack(
        [np.full((48, 64, 3), i * 35, dtype=np.uint8) for i in range(6)], axis=0
    )
    mp4 = tmp_path / "test_rgb.mp4"
    _write_rgb_mp4(mp4, frames)
    decoded = decode_mp4_frames(mp4, {0, 3, 5}, target_hw=(24, 32))
    assert set(decoded) == {0, 3, 5}
    for idx, img in decoded.items():
        assert img.shape == (24, 32, 3)
        assert img.dtype == np.uint8
        assert abs(float(img.mean()) - float(idx * 35)) < 8.0


def test_predict_stagec_real_geo_expert_and_dataset_roundtrip(tmp_path: Path) -> None:
    """``predict-stagec`` runs real GeoExpert, shards cleanly, and loads in GeoActionShardDataset."""
    ds_dir = tmp_path / "D19-pnp-mock"
    for ep_i in range(2):
        _write_mock_datagen_episode(
            ds_dir,
            f"ep_{ep_i:04d}",
            num_steps=12,
            num_hold_steps=2,
            geo_hw=(48, 64),
            rgb_hw=(72, 96),
            preset_name="pnp_general",
            has_dest=True,
            seed=10 + ep_i,
        )

    ckpt_dir = _build_tiny_geo_expert_ckpt(tmp_path / "stageb_ckpt")
    model_loaded, cfg_loaded = load_geo_expert(ckpt_dir, torch.device("cpu"))
    assert cfg_loaded.grid_dims == (16, 16, 16)
    assert not any(p.requires_grad for p in model_loaded.parameters())

    # Multi-shard run (2 shards -> auto-merged manifest.json, zero collisions).
    out_dir = tmp_path / "stagec_pred_shards"
    for shard_idx in (0, 1):
        rc = main(
            [
                "predict-stagec",
                "--dataset-dirs",
                str(ds_dir),
                "--output-dir",
                str(out_dir),
                "--geo-expert-ckpt",
                str(ckpt_dir),
                "--hw",
                "56",
                "56",
                "--wrist-parallax-dt",
                "3",
                "--sample-stride",
                "3",
                "--max-points",
                "256",
                "--batch-size",
                "4",
                "--shard-index",
                str(shard_idx),
                "--num-shards",
                "2",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--num-io-workers",
                "2" if shard_idx == 0 else "0",
            ]
        )
        assert rc == 0

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_type"] == "geo_expert_predicted"
    assert manifest["num_shards"] == 2
    assert manifest["total_episodes_converted"] == 2
    assert manifest["total_episodes_skipped"] == 0
    assert manifest["total_samples"] == 8  # 2 episodes * ceil((12-2)/3)=4 steps
    assert manifest["active_points_stats"]["sum"] > 0
    assert manifest["surface_voxels_stats"]["sum"] > 0

    npz_files = sorted(out_dir.rglob("*.npz"))
    assert len(npz_files) == 8

    codebook = get_normal_codebook(torch.device("cpu")).numpy()
    allowed_unc = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)

    for path in npz_files:
        with np.load(path) as d:
            occ = d["occ_grid"]
            pts = d["points"]
            vmask = d["valid_mask"]
            assert occ.shape == (16, 16, 16) and occ.dtype == np.uint8
            assert set(np.unique(occ)).issubset({OCC_FREE, OCC_SURFACE, OCC_UNKNOWN})
            assert pts.shape == (256, POINT_FEATURE_DIM) and pts.dtype == np.float32
            assert vmask.shape == (256,) and vmask.dtype == np.bool_
            assert bool(vmask.any())
            assert d["state"].shape == (5,) and d["actions"].shape == (8, 10)
            assert d["action_mask"].shape == (8,)

            vpts = pts[vmask]
            # 2 mm position quantization.
            q_err = np.abs(
                vpts[:, 0:3] / POS_QUANTUM_M - np.round(vpts[:, 0:3] / POS_QUANTUM_M)
            )
            assert float(q_err.max()) < 1e-4
            # 162-dir unit spherical codebook normals.
            n_norms = np.linalg.norm(vpts[:, 3:6], axis=-1)
            assert np.allclose(n_norms, 1.0, atol=1e-4)
            dots = (vpts[:, 3:6] @ codebook.T).max(axis=-1)
            assert float(dots.min()) > 0.9999
            # 4-bin calibrated uncertainty.
            u_dist = np.abs(vpts[:, 6:7] - allowed_unc[None, :]).min(axis=-1)
            assert float(u_dist.max()) < 1e-5
            # Active flags & causal goal flow parity.
            assert set(np.unique(vpts[:, 7])).issubset({0.0, 1.0})
            act_valid = pts[:, 7] * vmask.astype(np.float32)
            expected_flow = compute_surface_goal_flow(
                pts[:, 0:3],
                d["ee_pose_base"],
                d["obj_pose_t_base"],
                d["obj_pose_goal_base"],
                active_mask=act_valid,
            )
            assert np.allclose(pts[:, 8:11], expected_flow, atol=1e-5)
            # Invalid points strictly zeroed.
            if not bool(vmask.all()):
                assert np.all(pts[~vmask] == 0.0)

    # Drop-in load in GeoActionShardDataset + real GeoActionPolicy forward/loss.
    ds = GeoActionShardDataset(
        out_dir,
        pred_data_dir=out_dir,
        pred_mix_ratio=1.0,
        max_points=256,
        seed=7,
    )
    assert len(ds) == 8
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert batch["points"].shape == (2, 256, POINT_FEATURE_DIM)
    assert batch["occ_grid"].shape == (2, 16, 16, 16)

    policy = GeoActionPolicy(
        GeoActionConfig(
            dim=64,
            heads=4,
            num_anchors=16,
            knn_k=8,
            point_layers=1,
            scene_fusion_layers=1,
            dec_layers=1,
            num_t_samples=2,
        )
    )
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


def test_predict_stagec_strict_causality_invariance(tmp_path: Path) -> None:
    """Mutating future RGB/poses/depth/seg at ``t' > t_probe`` never changes step ``<= t_probe``."""
    t_probe = 4
    ds_clean = tmp_path / "ds_clean"
    ds_mut = tmp_path / "ds_mutated"
    _write_mock_datagen_episode(
        ds_clean,
        "ep_causal",
        num_steps=14,
        num_hold_steps=0,
        geo_hw=(48, 64),
        rgb_hw=(48, 64),
        seed=55,
        mutate_after_step=None,
    )
    _write_mock_datagen_episode(
        ds_mut,
        "ep_causal",
        num_steps=14,
        num_hold_steps=0,
        geo_hw=(48, 64),
        rgb_hw=(48, 64),
        seed=55,
        mutate_after_step=t_probe,
    )

    ckpt_dir = _build_tiny_geo_expert_ckpt(tmp_path / "ckpt_causal")
    out_clean = tmp_path / "out_clean"
    out_mut = tmp_path / "out_mut"
    for src, dst in ((ds_clean, out_clean), (ds_mut, out_mut)):
        predict_stagec_shards(
            [src],
            dst,
            ckpt_dir,
            hw=(56, 56),
            wrist_parallax_dt=3,
            sample_stride=2,
            max_points=256,
            batch_size=4,
            device_str="cpu",
            precision="fp32",
            num_io_workers=0,
            seed=42,
        )

    causal_keys = (
        "occ_grid",
        "points",
        "valid_mask",
        "state",
        "state_mask",
        "ee_pose_base",
        "obj_pose_t_base",
        "obj_pose_goal_base",
    )
    for step in (0, 2, t_probe):
        f_clean = next(out_clean.rglob(f"*_t{step:04d}.npz"))
        f_mut = next(out_mut.rglob(f"*_t{step:04d}.npz"))
        with np.load(f_clean) as a, np.load(f_mut) as b:
            for k in causal_keys:
                assert np.array_equal(a[k], b[k]), (
                    f"Future mutation leaked into key {k!r} at t={step}"
                )


def _create_mock_existing_stageb_dir(
    base_dir: Path, grid: VoxelGrid, hw: tuple[int, int]
) -> None:
    """Create a minimal Stage B dataset directory matching ``collect_3d_expert_data.py``."""
    samples_dir = base_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    h, w = hw
    nx, ny, nz = grid.dims

    def _save_one(name: str) -> str:
        occ = np.full((nx, ny, nz), OCC_UNKNOWN, dtype=np.uint8)
        occ[:, :, : nz // 2] = OCC_FREE
        occ[nx // 2, ny // 2, nz // 2] = OCC_SURFACE
        flat = np.array(
            [(nx // 2) * (ny * nz) + (ny // 2) * nz + (nz // 2)], dtype=np.int32
        )
        np.savez_compressed(
            samples_dir / name,
            rgb=np.full((3, h, w, 3), 120, dtype=np.uint8),
            intrinsics=np.tile(
                np.array([w * 0.9, h * 1.2, w * 0.5, h * 0.5], dtype=np.float32),
                (3, 1),
            ),
            ee2cam=np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy(),
            ee2cam_jittered=np.broadcast_to(
                np.eye(4, dtype=np.float32), (3, 4, 4)
            ).copy(),
            occ_gt=occ,
            surface_flat_idx=flat,
            surface_subcell=np.zeros((1, 3), dtype=np.float16),
            surface_normal=np.array([[0.0, 0.0, -1.0]], dtype=np.float16),
            table_z_m=np.float32(0.0),
        )
        return f"samples/{name}"

    train_f = _save_one("train_000000.npz")
    val_f = _save_one("val_000000.npz")
    dz0_f = _save_one("shift15_0000_dz0.npz")
    dz15_f = _save_one("shift15_0000_dz15.npz")
    manifest = {
        "schema_version": 1,
        "grid_origin": list(grid.origin),
        "voxel_size": grid.voxel_size,
        "grid_dims": list(grid.dims),
        "orig_hw": [h, w],
        "num_views": 3,
        "train": [{"file": train_f, "split": "train", "n_surface": 1}],
        "val": [{"file": val_f, "split": "val", "n_surface": 1}],
        "shift15_pairs": [{"pair_id": "pair_0000", "dz0": dz0_f, "dz15": dz15_f}],
    }
    (base_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_export_stageb_and_merge_with_existing_manifest(tmp_path: Path) -> None:
    """``export-stageb`` exports valid Stage B ``.npz`` files and merges without copying."""
    ds_pnp = tmp_path / "D19-pnp"
    ds_rim = tmp_path / "D24-rim-bowl"
    for i in range(2):
        _write_mock_datagen_episode(
            ds_pnp,
            f"pnp_{i:04d}",
            num_steps=12,
            num_hold_steps=2,
            geo_hw=(48, 64),
            rgb_hw=(72, 96),
            preset_name="pnp_general",
            has_dest=True,
            seed=100 + i,
        )
        _write_mock_datagen_episode(
            ds_rim,
            f"rim_{i:04d}",
            num_steps=12,
            num_hold_steps=2,
            geo_hw=(48, 64),
            rgb_hw=(72, 96),
            preset_name="rim_grasp_pick",
            has_dest=False,
            seed=200 + i,
        )

    grid = VoxelGrid.fine_grasp()
    hw = (56, 56)
    base_stageb = tmp_path / "existing_24k_stageb"
    _create_mock_existing_stageb_dir(base_stageb, grid, hw)

    out_dir = tmp_path / "merged_stageb"
    rc = main(
        [
            "export-stageb",
            "--dataset-dirs",
            str(ds_pnp),
            str(ds_rim),
            "--output-dir",
            str(out_dir),
            "--grid-preset",
            "fine",
            "--hw",
            str(hw[0]),
            str(hw[1]),
            "--wrist-parallax-dt",
            "3",
            "--frames-per-episode",
            "2",
            "--min-surface-voxels",
            "10",
            "--val-ratio",
            "0.25",
            "--merge-with-stageb-dir",
            str(base_stageb),
            "--num-workers",
            "1",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["grid_dims"] == [64, 64, 64]
    assert manifest["orig_hw"] == list(hw)
    assert manifest["num_views"] == 3
    assert len(manifest["shift15_pairs"]) == 1
    assert Path(manifest["shift15_pairs"][0]["dz0"]).is_file()
    assert Path(manifest["shift15_pairs"][0]["dz15"]).is_file()

    # Existing 24k samples referenced by absolute path (not copied into out_dir).
    all_entries = manifest["train"] + manifest["val"]
    base_refs = [e for e in all_entries if str(base_stageb) in e["file"]]
    new_refs = [e for e in all_entries if not Path(e["file"]).is_absolute()]
    assert len(base_refs) == 2
    assert len(new_refs) >= 4
    assert not (out_dir / "samples" / "train_000000.npz").exists()

    # Every entry loads cleanly through train_3d_expert.GeoExpertDataset.
    train_ds = GeoExpertDataset(
        out_dir,
        manifest["train"],
        grid.dims,
        augment=False,
        extrinsic_jitter_deg=0.0,
        extrinsic_jitter_cm=0.0,
    )
    val_ds = GeoExpertDataset(
        out_dir,
        manifest["val"],
        grid.dims,
        augment=False,
        extrinsic_jitter_deg=0.0,
        extrinsic_jitter_cm=0.0,
    )
    assert len(train_ds) >= 2 and len(val_ds) >= 1

    for ds_obj in (train_ds, val_ds):
        for idx in range(len(ds_obj)):
            sample = ds_obj[idx]
            assert sample["rgb"].shape == (3, 3, hw[0], hw[1])
            assert sample["rgb"].dtype == torch.float32
            assert (
                0.0 <= float(sample["rgb"].min()) <= float(sample["rgb"].max()) <= 1.0
            )
            assert sample["intrinsics"].shape == (3, 4)
            assert sample["ee2cam"].shape == (3, 4, 4)
            occ = sample["occ_gt"]
            sub = sample["subcell_gt"]
            nrm = sample["normal_gt"]
            assert occ.shape == (64, 64, 64) and occ.dtype == torch.int64
            assert sub.shape == (3, 64, 64, 64) and sub.dtype == torch.float32
            assert nrm.shape == (3, 64, 64, 64) and nrm.dtype == torch.float32

            surf_mask = occ == OCC_SURFACE
            assert bool(surf_mask.any())
            # Subcell offsets bounded in [-0.5, 0.5] and zero outside surface.
            assert float(sub.abs().max()) <= 0.5 + 1e-3
            assert float(sub[:, ~surf_mask].abs().max()) == 0.0
            # Valid surface normals are unit length; non-surface normals are zero.
            assert float(nrm[:, ~surf_mask].abs().max()) == 0.0
            n_surf = nrm[:, surf_mask].norm(dim=0)
            valid_n = n_surf > 0.5
            assert bool(valid_n.any())
            assert torch.allclose(
                n_surf[valid_n], torch.ones_like(n_surf[valid_n]), atol=2e-2
            )

    # Verify compatibility with train_3d_expert.compute_geo_expert_loss.
    batch = next(iter(DataLoader(train_ds, batch_size=2, shuffle=False)))
    fake_preds = {
        "occ_logits": torch.randn(2, 3, 64, 64, 64, requires_grad=True),
        "subcell_offset": torch.zeros(2, 3, 64, 64, 64, requires_grad=True),
        "normal_ee": torch.randn(2, 3, 64, 64, 64, requires_grad=True),
    }
    loss, metrics = compute_geo_expert_loss(
        fake_preds,
        batch["occ_gt"],
        batch["subcell_gt"],
        batch["normal_gt"],
        occ_weights=torch.tensor([1.0, 8.0, 1.0]),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())

    # Verify exact 3-view wrist parallax geometry ee2cam[1] == se3_inv(wrist_c2b[t_prev]) @ t_ee(t).
    ep0_dir = ds_pnp / "episodes" / "pnp_0000"
    with np.load(ep0_dir / "geometry_gt.npz") as geo:
        ee_p7 = np.asarray(geo["ee_pose_base"], dtype=np.float64)
        w_c2b = np.asarray(geo["wrist_cam2base_cv"], dtype=np.float64)

    # Check both exported Stage B .npz samples and predict-stagec prepared step items.
    dt = 3
    pnp_exported = [e for e in new_refs if "pnp_0000_t" in e["file"]]
    assert pnp_exported
    for rec in pnp_exported:
        t_step = int(Path(rec["file"]).stem.rsplit("_t", 1)[1])
        t_prev = max(0, t_step - dt)
        expected_ee2w_prev = (
            se3_inv(w_c2b[t_prev]) @ pose7_to_se3(ee_p7[t_step])
        ).astype(np.float32)
        expected_ee2w_cur = (
            se3_inv(w_c2b[t_step]) @ pose7_to_se3(ee_p7[t_step])
        ).astype(np.float32)
        with np.load(out_dir / rec["file"]) as npz:
            assert np.allclose(npz["ee2cam"][1], expected_ee2w_prev, atol=1e-5)
            assert np.allclose(npz["ee2cam"][2], expected_ee2w_cur, atol=1e-5)

    stagec_items, skip_reason = _prepare_stagec_episode(
        ep0_dir,
        output_dir=tmp_path / "unused_stagec",
        dataset_tag="ds00_pnp_general",
        dataset_idx=0,
        episode_idx=0,
        task_mode="pnp_general",
        target_hw=hw,
        wrist_parallax_dt=dt,
        pick_lift_goal_m=0.14,
        action_horizon=8,
        sample_stride=3,
        include_hold_steps=False,
        max_gripper_width_m=0.0868,
        samples_per_subdir=1000,
        base_seed=42,
        episode_meta=None,
        skip_existing=False,
    )
    assert skip_reason is None and len(stagec_items) > 0
    for item in stagec_items:
        t_step = int(item.out_path.stem.rsplit("_t", 1)[1])
        t_prev = max(0, t_step - dt)
        expected_ee2w_prev = (
            se3_inv(w_c2b[t_prev]) @ pose7_to_se3(ee_p7[t_step])
        ).astype(np.float32)
        assert np.allclose(item.ee2cam[1], expected_ee2w_prev, atol=1e-5)

    # Mismatched grid/resolution/num_views with --merge-with-stageb-dir must fail fast.
    with pytest.raises(ValueError, match="Resolution mismatch"):
        export_stageb_dataset(
            [ds_pnp],
            tmp_path / "bad_hw",
            hw=(64, 64),
            merge_with_stageb_dir=base_stageb,
            num_workers=1,
        )
    with pytest.raises(ValueError, match="Grid mismatch"):
        export_stageb_dataset(
            [ds_pnp],
            tmp_path / "bad_grid",
            grid_preset="coarse",
            hw=hw,
            merge_with_stageb_dir=base_stageb,
            num_workers=1,
        )

    bad_views_dir = tmp_path / "bad_views_stageb"
    _create_mock_existing_stageb_dir(bad_views_dir, grid, hw)
    m_bad = json.loads((bad_views_dir / "manifest.json").read_text(encoding="utf-8"))
    m_bad["num_views"] = 2
    (bad_views_dir / "manifest.json").write_text(json.dumps(m_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="View-count mismatch"):
        export_stageb_dataset(
            [ds_pnp],
            tmp_path / "bad_views_out",
            hw=hw,
            merge_with_stageb_dir=bad_views_dir,
            num_workers=1,
        )


def test_merge_stagec_shard_manifests_rejects_mismatched_metadata(
    tmp_path: Path,
) -> None:
    """Shard manifest merge must fail fast when shards come from mismatched runs."""
    base_part = {
        "geo_expert_ckpt": "/ckpt/step_100",
        "grid_dims": [16, 16, 16],
        "orig_hw": [56, 56],
        "sample_stride": 2,
        "seed": 42,
        "total_episodes_converted": 1,
        "total_episodes_skipped": 0,
        "total_samples": 0,
        "datasets": [],
        "elapsed_s": 1.0,
    }
    (tmp_path / "manifest_shard_00_of_02.json").write_text(
        json.dumps(base_part), encoding="utf-8"
    )
    (tmp_path / "manifest_shard_01_of_02.json").write_text(
        json.dumps({**base_part, "seed": 99}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Shard manifest mismatch on 'seed'"):
        _merge_stagec_shard_manifests(tmp_path, 2)


def test_predict_stagec_v2_interface_parity_and_far_field_retention(
    tmp_path: Path,
) -> None:
    """``predict-stagec --v2-interface`` emits 15-dim causal state, rays, zero unc/cm, and keeps ray-only far-field frames."""
    t_probe = 4
    ds_clean = tmp_path / "ds_v2_clean"
    ds_mut = tmp_path / "ds_v2_mut"
    ep_clean = _write_mock_datagen_episode(
        ds_clean,
        "ep_v2",
        num_steps=12,
        num_hold_steps=0,
        geo_hw=(48, 64),
        rgb_hw=(48, 64),
        preset_name="pnp_general",
        has_dest=True,
        seed=61,
        mutate_after_step=None,
    )
    _write_mock_datagen_episode(
        ds_mut,
        "ep_v2",
        num_steps=12,
        num_hold_steps=0,
        geo_hw=(48, 64),
        rgb_hw=(48, 64),
        preset_name="pnp_general",
        has_dest=True,
        seed=61,
        mutate_after_step=t_probe,
    )

    ckpt_dir = _build_tiny_geo_expert_ckpt(tmp_path / "ckpt_v2")
    out_clean = tmp_path / "out_v2_clean"
    out_mut = tmp_path / "out_v2_mut"

    rc = main(
        [
            "predict-stagec",
            "--dataset-dirs",
            str(ds_clean),
            "--output-dir",
            str(out_clean),
            "--geo-expert-ckpt",
            str(ckpt_dir),
            "--hw",
            "56",
            "56",
            "--wrist-parallax-dt",
            "3",
            "--sample-stride",
            "2",
            "--max-points",
            "256",
            "--min-active-points",
            "999999",  # Forces ray-only retention path (int(ray_valid.sum()) >= 2)!
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--num-io-workers",
            "0",
            "--v2-interface",
            "--num-rays",
            "24",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    predict_stagec_shards(
        [ds_mut],
        out_mut,
        ckpt_dir,
        hw=(56, 56),
        wrist_parallax_dt=3,
        sample_stride=2,
        max_points=256,
        min_active_points=999999,
        batch_size=4,
        device_str="cpu",
        precision="fp32",
        num_io_workers=0,
        seed=42,
        v2_interface=True,
        num_rays=24,
    )

    manifest = json.loads((out_clean / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["v2_interface"] is True
    assert manifest["num_rays"] == 24
    assert manifest["state_dim"] == V2_STATE_DIM
    assert manifest["total_samples"] == 6

    # Check exact parity with build_v2_causal_state, zeroed unc/cm, ray shapes, and causality.
    with np.load(ep_clean / "geometry_gt.npz") as geo:
        ee_p7 = np.asarray(geo["ee_pose_base"], dtype=np.float64)
    tbl = pq.read_table(ep_clean / "episode.parquet")
    s_raw = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
    sm_raw = np.asarray(tbl["observation.state_mask"].to_pylist(), dtype=np.float64)
    a_raw = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)

    for step in (0, 2, t_probe):
        f0 = next(out_clean.rglob(f"*_t{step:04d}.npz"))
        f1 = next(out_mut.rglob(f"*_t{step:04d}.npz"))
        with np.load(f0) as z0, np.load(f1) as z1:
            for k in (
                "occ_grid",
                "points",
                "valid_mask",
                "ray_tokens",
                "ray_valid",
                "state",
                "state_mask",
            ):
                assert np.array_equal(z0[k], z1[k]), f"v2 pred leak on {k} at t={step}"
            assert z0["ray_tokens"].shape == (24, RAY_FEATURE_DIM)
            assert z0["ray_valid"].shape == (24,)
            assert int(z0["ray_valid"].sum()) >= 2
            assert np.all(z0["points"][:, 6] == 0.0)
            assert np.all(z0["points"][:, 11] == 0.0)
            exp_s, exp_sm = build_v2_causal_state(
                step,
                pose7_to_se3(ee_p7[step]),
                ee_p7[:, :3],
                s_raw[:, -1],
                sm_raw,
                a_raw,
                has_dest=True,
                is_push=False,
            )
            assert np.allclose(z0["state"], exp_s, atol=1e-6)
            assert np.allclose(z0["state_mask"], exp_sm, atol=1e-6)

    # Roundtrip in GeoActionShardDataset + GeoActionPolicy with v2 rays and 15-dim state.
    ds = GeoActionShardDataset(
        out_clean,
        pred_data_dir=out_clean,
        pred_mix_ratio=1.0,
        max_points=256,
        num_rays=24,
        task_balanced=True,
        empty_fine_box_prob=0.5,
        single_view_ray_drop_prob=0.5,
        seed=7,
    )
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert batch["state"].shape == (2, V2_STATE_DIM)
    assert batch["ray_tokens"].shape == (2, 24, RAY_FEATURE_DIM)
    assert batch["ray_valid"].shape == (2, 24)
    policy = GeoActionPolicy(
        GeoActionConfig(
            dim=64,
            heads=4,
            num_anchors=16,
            knn_k=8,
            point_layers=1,
            scene_fusion_layers=1,
            dec_layers=1,
            num_rays=24,
            state_dim=V2_STATE_DIM,
            num_t_samples=2,
        )
    )
    loss, metrics = policy.compute_loss(
        batch["points"],
        batch["valid_mask"],
        batch["occ_grid"],
        batch["state"],
        batch["actions"],
        state_mask=batch["state_mask"],
        action_mask=batch["action_mask"],
        ray_tokens=batch["ray_tokens"],
        ray_valid=batch["ray_valid"],
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
