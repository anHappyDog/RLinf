# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for multi-view 3D geometry frontend probe."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.geometry_3d_probe import (
    align_sim3_from_camera_poses,
    compute_surface_metrics,
    plane_sweep_cost_volume_torch,
    summarize_probe_records,
    unproject_depth_to_base,
)


def _make_pose(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = pos
    return mat


def test_align_sim3_exact_recovery_2view_and_3view() -> None:
    """Sim(3) camera-pose alignment recovers exact scale/R/t for both S=2 and S=3 views."""
    r0 = Rotation.from_euler("xyz", [170.0, 10.0, -25.0], degrees=True).as_matrix()
    r1 = Rotation.from_euler("xyz", [175.0, -5.0, 15.0], degrees=True).as_matrix()
    r2 = Rotation.from_euler("xyz", [115.0, 20.0, 140.0], degrees=True).as_matrix()
    gt_3 = np.stack(
        [
            _make_pose(r0, np.array([0.45, -0.03, 0.38])),
            _make_pose(r1, np.array([0.45, 0.035, 0.38])),
            _make_pose(r2, np.array([-0.12, 0.35, 0.59])),
        ],
        axis=0,
    )

    true_scale = 2.75
    true_r = Rotation.from_euler("zyx", [62.0, -37.0, 118.0], degrees=True).as_matrix()
    true_t = np.array([1.25, -0.80, 0.42])

    # Invert p_base = true_scale * (true_r @ p_pred) + true_t to synthesize pred_c2w.
    pred_3 = np.zeros_like(gt_3)
    for i in range(3):
        pred_3[i, :3, :3] = true_r.T @ gt_3[i, :3, :3]
        pred_3[i, :3, 3] = (true_r.T @ (gt_3[i, :3, 3] - true_t)) / true_scale
        pred_3[i, 3, 3] = 1.0

    for subset in (slice(0, 2), slice(0, 3)):
        res = align_sim3_from_camera_poses(pred_3[subset], gt_3[subset])
        assert res["direction_ok"] is True
        assert res["scale"] == pytest.approx(true_scale, rel=1e-9, abs=1e-9)
        assert np.allclose(res["r_align"], true_r, atol=1e-9)
        assert np.allclose(res["t_align"], true_t, atol=1e-9)
        assert res["rot_err_deg"] < 1e-6
        assert res["center_err_cm"] < 1e-6
        assert res["baseline_cosine"] == pytest.approx(1.0, abs=1e-9)


def test_align_sim3_detects_flipped_baseline_and_invalid_inputs() -> None:
    """Flipped baseline direction sets direction_ok=False; invalid inputs raise."""
    r = np.eye(3)
    gt = np.stack(
        [
            _make_pose(r, np.array([0.0, 0.0, 0.0])),
            _make_pose(r, np.array([0.0, 0.065, 0.0])),
        ]
    )
    flipped_pred = np.stack(
        [
            _make_pose(r, np.array([0.0, 0.0, 0.0])),
            _make_pose(r, np.array([0.0, -0.10, 0.0])),
        ]
    )
    res = align_sim3_from_camera_poses(flipped_pred, gt)
    assert res["direction_ok"] is False
    assert res["baseline_cosine"] == pytest.approx(-1.0, abs=1e-9)
    assert res["scale"] == pytest.approx(0.65, rel=1e-6)

    with pytest.raises(ValueError, match=">= 2 views"):
        align_sim3_from_camera_poses(gt[:1], gt[:1])
    same_pos = np.stack([_make_pose(r, np.zeros(3)), _make_pose(r, np.zeros(3))])
    with pytest.raises(ValueError, match="zero baseline"):
        align_sim3_from_camera_poses(gt, same_pos)


def _render_synthetic_plane_features(
    plane_z_world: float,
    cam2base_cv: np.ndarray,
    intrinsics: np.ndarray,
    feat_hw: tuple[int, int],
    orig_hw: tuple[int, int],
) -> torch.Tensor:
    """Analytically render spatially unique 16D features of a horizontal plane z = plane_z_world."""
    hf, wf = feat_hw
    h_o, w_o = orig_hw
    sx, sy = wf / float(w_o), hf / float(h_o)
    ys_1d = np.arange(hf, dtype=np.float64) + 0.5
    xs_1d = np.arange(wf, dtype=np.float64) + 0.5
    ys, xs = np.meshgrid(ys_1d, xs_1d, indexing="ij")
    freqs = np.array([11.0, 17.0, 23.0, 31.0], dtype=np.float64)

    feats = []
    for s in range(cam2base_cv.shape[0]):
        fx, fy, cx, cy = intrinsics[s]
        rx = (xs - cx * sx) / (fx * sx)
        ry = (ys - cy * sy) / (fy * sy)
        rz = np.ones_like(rx)
        rays_c = np.stack([rx, ry, rz], axis=-1)  # (Hf, Wf, 3)
        c2b = cam2base_cv[s]
        dirs_b = rays_c @ c2b[:3, :3].T
        orig_b = c2b[:3, 3]
        t_hit = (plane_z_world - orig_b[2]) / np.where(
            np.abs(dirs_b[..., 2]) > 1e-6, dirs_b[..., 2], 1e-6
        )
        p_hit = orig_b[None, None, :] + t_hit[..., None] * dirs_b
        # Unique deterministic 16D Fourier descriptor per world (x, y).
        chans = []
        for f in freqs:
            chans.extend(
                [
                    np.sin(f * p_hit[..., 0]),
                    np.cos(f * p_hit[..., 0]),
                    np.sin(f * p_hit[..., 1]),
                    np.cos(f * p_hit[..., 1]),
                ]
            )
        fmap = np.stack(chans, axis=0)
        fmap /= np.linalg.norm(fmap, axis=0, keepdims=True) + 1e-9
        feats.append(fmap)
    return torch.from_numpy(np.stack(feats, axis=0)).float()


def test_plane_sweep_triangulation_and_elevation_tracking() -> None:
    """Plane-sweep cost volume recovers true depth and tracks +15 cm elevation shift."""
    orig_hw = (180, 320)
    feat_hw = (45, 80)
    intr = np.tile(np.array([[300.0, 300.0, 160.0, 90.0]], dtype=np.float64), (3, 1))
    # Top-down wrist cameras at z=0.45 m separated by 6.5 cm + angled external camera.
    r_down = np.diag([1.0, -1.0, -1.0])
    r_ext = Rotation.from_euler("xyz", [-135.0, 0.0, 0.0], degrees=True).as_matrix()
    c2b = np.stack(
        [
            _make_pose(r_ext, np.array([0.0, -0.45, 0.45])),
            _make_pose(r_down, np.array([0.0, -0.0325, 0.45])),
            _make_pose(r_down, np.array([0.0, 0.0325, 0.45])),
        ],
        axis=0,
    )

    pred_z_means = []
    for z_plane in (0.02, 0.17):  # exact +15.0 cm elevation shift
        feats = _render_synthetic_plane_features(z_plane, c2b, intr, feat_hw, orig_hw)
        depth_map, sim_map = plane_sweep_cost_volume_torch(
            feats,
            intr,
            c2b,
            ref_idx=1,
            src_indices=[0, 2],
            orig_hw=orig_hw,
            depth_min_m=0.10,
            depth_max_m=0.80,
            num_planes=71,
            cv_hw=(45, 80),
        )
        pts_b = unproject_depth_to_base(depth_map, intr[1], c2b[1])
        # Evaluate central patch directly under wrist camera.
        cy, cx = 90, 160
        patch_z = pts_b[cy - 15 : cy + 15, cx - 15 : cx + 15, 2]
        assert np.median(sim_map[cy - 15 : cy + 15, cx - 15 : cx + 15]) > 0.95
        assert float(np.median(patch_z)) == pytest.approx(z_plane, abs=0.005)
        pred_z_means.append(float(np.mean(patch_z)))

    assert (pred_z_means[1] - pred_z_means[0]) * 100.0 == pytest.approx(15.0, abs=0.5)


def test_surface_metrics_and_summary_aggregation() -> None:
    """Surface metrics handle NaNs/infs honestly and summarize elevation + flip consistency."""
    intr = np.array([300.0, 300.0, 8.0, 8.0], dtype=np.float64)
    c2b = np.eye(4, dtype=np.float64)
    gt_d = np.full((16, 16), 0.50, dtype=np.float64)
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:8, 4:8] = True  # 16 target pixels
    gt_pts = unproject_depth_to_base(gt_d, intr, c2b)

    # Shift predicted Z by +1.5 cm, and set 4 of 16 pixels to NaN.
    pred_pts = gt_pts.copy()
    pred_pts[..., 2] += 0.015
    pred_pts[4, 4:8, :] = np.nan

    m = compute_surface_metrics(pred_pts, gt_d, mask, intr, c2b)
    assert json.dumps(m, allow_nan=False)
    assert m["n_gt_pixels"] == 16
    assert m["n_finite_pixels"] == 12
    assert m["valid_pixel_ratio"] == pytest.approx(0.75)
    assert m["surface_p90_cm"] is None
    assert m["within_1cm_rate"] == pytest.approx(0.0)
    assert m["within_2cm_rate"] == pytest.approx(0.75)
    assert m["centroid_err_cm"] == pytest.approx(1.5, abs=0.05)

    # Verify summarize_probe_records elevation tracking and 180-deg flip consistency.
    recs = [
        {
            "method": "demo",
            "condition": "ms3_single_cube_dz0",
            "case_id": "c0",
            "pair_key": "c0",
            "latency_ms": 10.0,
            "metrics": {
                **m,
                "gt_centroid_base": [0.5, 0.0, 0.02],
                "pred_centroid_base": [0.5, 0.0, 0.03],
            },
        },
        {
            "method": "demo",
            "condition": "ms3_single_cube_dz15",
            "case_id": "c0",
            "pair_key": "c0",
            "latency_ms": 12.0,
            "metrics": {
                **m,
                "gt_centroid_base": [0.5, 0.0, 0.17],
                "pred_centroid_base": [0.5, 0.0, 0.175],
            },
        },
        {
            "method": "demo",
            "condition": "libero_spatial_d18_aligned",
            "case_id": "s0",
            "pair_key": "s0",
            "latency_ms": 11.0,
            "metrics": {
                **m,
                "gt_centroid_base": [0.6, 0.1, 0.02],
                "pred_centroid_base": [0.6, 0.1, 0.02],
            },
        },
        {
            "method": "demo",
            "condition": "libero_spatial_native",
            "case_id": "s0",
            "pair_key": "s0",
            "latency_ms": 11.0,
            "metrics": {
                **m,
                "gt_centroid_base": [0.6, 0.1, 0.02],
                "pred_centroid_base": [0.6, 0.12, 0.02],
            },
        },
    ]
    summary = summarize_probe_records(recs)["methods"]["demo"]
    assert summary["elevation_tracking_p15cm"]["mean_pred_dz_cm"] == pytest.approx(14.5)
    assert summary["elevation_tracking_p15cm"]["tracking_err_cm"] == pytest.approx(0.5)
    assert summary["flip_180_consistency"]["libero_spatial"][
        "mean_flip_consistency_cm"
    ] == pytest.approx(2.0)
