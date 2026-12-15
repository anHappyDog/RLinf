# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Stage A zero-training DINOv2-CV -> (G, S) closed-loop grasp baseline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluations.cross_sim.dinov2_surface_closed_loop import (
    CalibratedRgbFrame,
    CvFilterConfig,
    check_lr_depth_consistency,
    compute_hover_pose_from_masks,
    filter_and_build_cv_views,
    mask_centroid_ray_base,
    summarize_stage_a_records,
    triangulate_two_rays,
)
from evaluations.cross_sim.geometry_3d_probe import plane_sweep_cost_volume_torch
from evaluations.cross_sim.surface_oracle_probe import (
    OCC_UNKNOWN,
    build_visible_surface_grid,
    plan_local_contact_grasp,
)


def _look_at_cam2base_cv(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV cam2base 4x4 matrix (+X right, +Y down, +Z forward)."""
    z_ax = target - eye
    z_ax = z_ax / np.linalg.norm(z_ax)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_ax, up_hint))) > 0.99:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up_hint)
    x_ax = x_ax / np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, 0] = x_ax
    c2b[:3, 1] = y_ax
    c2b[:3, 2] = z_ax
    c2b[:3, 3] = eye
    return c2b


def _project_point_mask(
    pt_base: np.ndarray,
    intr: tuple[float, float, float, float],
    c2b: np.ndarray,
    hw: tuple[int, int] = (90, 160),
    radius_px: int = 5,
) -> np.ndarray:
    """Render a small circular 2D mask around the projection of ``pt_base``."""
    h, w = hw
    p_c = (pt_base - c2b[:3, 3]) @ c2b[:3, :3]
    fx, fy, cx, cy = intr
    u = fx * p_c[0] / p_c[2] + cx
    v = fy * p_c[1] / p_c[2] + cy
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return ((xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2) <= float(radius_px**2)


def test_triangulate_two_rays_exact_and_rejects_degenerate() -> None:
    """Exact 3D intersection recovery and rejection of parallel/behind-camera rays."""
    p_true = np.array([0.55, -0.08, 0.14], dtype=np.float64)
    o0 = np.array([1.15, 0.30, 0.50], dtype=np.float64)
    o1 = np.array([0.55, -0.08, 0.42], dtype=np.float64)
    d0 = (p_true - o0) / np.linalg.norm(p_true - o0)
    d1 = (p_true - o1) / np.linalg.norm(p_true - o1)

    p_est = triangulate_two_rays(o0, d0, o1, d1)
    assert p_est is not None
    assert np.allclose(p_est, p_true, atol=1e-9)

    # Parallel rays -> None.
    assert triangulate_two_rays(o0, d0, o1, d0) is None
    # Behind camera -> None.
    assert triangulate_two_rays(o0, -d0, o1, d1) is None


def test_compute_hover_pose_tracks_elevation_and_handles_empty_wrist() -> None:
    """2-view triangulation tracks +15 cm shift; 1-view ext ray fallback handles unseen wrist."""
    hw = (180, 320)
    intr = (240.0, 240.0, 160.0, 90.0)
    c2b_ext_a = _look_at_cam2base_cv(
        np.array([1.15, 0.25, 0.50]), np.array([0.55, 0.0, 0.05])
    )
    c2b_ext_b = _look_at_cam2base_cv(
        np.array([-0.10, -0.25, 0.55]), np.array([0.55, 0.0, 0.05])
    )
    c2b_wri = _look_at_cam2base_cv(
        np.array([0.50, 0.05, 0.42]), np.array([0.58, 0.0, 0.05])
    )
    cur_r = np.diag([1.0, -1.0, -1.0])
    rgb = np.zeros((*hw, 3), dtype=np.uint8)
    rmask = np.zeros(hw, dtype=bool)

    p_low = np.array([0.58, 0.02, 0.02])
    p_hi = np.array([0.58, 0.02, 0.17])

    res_low = compute_hover_pose_from_masks(
        CalibratedRgbFrame(
            rgb,
            _project_point_mask(p_low, intr, c2b_ext_a, hw, 8),
            rmask,
            intr,
            c2b_ext_a,
        ),
        CalibratedRgbFrame(
            rgb, _project_point_mask(p_low, intr, c2b_wri, hw, 8), rmask, intr, c2b_wri
        ),
        cur_ee_rot_base=cur_r,
    )
    res_hi = compute_hover_pose_from_masks(
        CalibratedRgbFrame(
            rgb,
            _project_point_mask(p_hi, intr, c2b_ext_a, hw, 8),
            rmask,
            intr,
            c2b_ext_a,
        ),
        CalibratedRgbFrame(
            rgb, _project_point_mask(p_hi, intr, c2b_wri, hw, 8), rmask, intr, c2b_wri
        ),
        cur_ee_rot_base=cur_r,
    )
    assert res_low is not None and res_hi is not None
    assert res_low[2]["hover_source"] == "two_ray_triangulation"
    assert res_hi[2]["hover_source"] == "two_ray_triangulation"
    # Elevation +15 cm must raise est_target_base[2] by ~15 cm and raise hover Z.
    dz_est = res_hi[2]["est_target_base"][2] - res_low[2]["est_target_base"][2]
    assert dz_est == pytest.approx(0.15, abs=0.01)
    assert res_hi[0][2] > res_low[0][2] + 0.05

    # Empty wrist mask -> ext-ray fallback works consistently from opposite 180-deg cameras.
    empty_m = np.zeros(hw, dtype=bool)
    p_mid = np.array([0.58, 0.02, 0.06])
    res_ext_a = compute_hover_pose_from_masks(
        CalibratedRgbFrame(
            rgb,
            _project_point_mask(p_mid, intr, c2b_ext_a, hw, 8),
            rmask,
            intr,
            c2b_ext_a,
        ),
        CalibratedRgbFrame(rgb, empty_m, rmask, intr, c2b_wri),
        cur_ee_rot_base=cur_r,
        z_nom_base=0.06,
    )
    res_ext_b = compute_hover_pose_from_masks(
        CalibratedRgbFrame(
            rgb,
            _project_point_mask(p_mid, intr, c2b_ext_b, hw, 8),
            rmask,
            intr,
            c2b_ext_b,
        ),
        CalibratedRgbFrame(rgb, empty_m, rmask, intr, c2b_wri),
        cur_ee_rot_base=cur_r,
        z_nom_base=0.06,
    )
    assert res_ext_a is not None and res_ext_b is not None
    assert res_ext_a[2]["hover_source"] == "ext_ray_plane"
    assert np.allclose(res_ext_a[0], res_ext_b[0], atol=0.01)
    assert mask_centroid_ray_base(empty_m, intr, c2b_ext_a) is None


def test_lr_consistency_and_filter_rejects_outliers_and_marks_halo_unknown() -> None:
    """L/R consistency drops flying pixels; patch halo becomes UNKNOWN (not FREE/SURFACE)."""
    hw = (90, 160)
    intr = (180.0, 180.0, 80.0, 45.0)
    c2b_0 = _look_at_cam2base_cv(
        np.array([0.55, -0.03, 0.40]), np.array([0.55, -0.03, 0.0])
    )
    c2b_1 = _look_at_cam2base_cv(
        np.array([0.55, 0.03, 0.40]), np.array([0.55, 0.03, 0.0])
    )
    # Plane at z_base = 0.04 -> depth = 0.36 m in both top-down views.
    d0 = np.full(hw, 0.36, dtype=np.float32)
    d1 = np.full(hw, 0.36, dtype=np.float32)
    # Inject a flying outlier block in view 0 only.
    d0[10:20, 10:20] = 0.15

    cons = check_lr_depth_consistency(d0, intr, c2b_0, d1, intr, c2b_1, max_diff_m=0.02)
    assert not np.any(cons[10:20, 10:20])
    assert float(cons[30:60, 50:110].mean()) > 0.95

    rgb = np.zeros((*hw, 3), dtype=np.uint8)
    tmask = np.zeros(hw, dtype=bool)
    tmask[35:55, 65:95] = True
    rmask = np.zeros(hw, dtype=bool)
    sim0 = np.full(hw, 0.75, dtype=np.float32)
    sim1 = np.full(hw, 0.75, dtype=np.float32)
    # Inject low-sim region and a 6x6 consistent target MAD outlier (survives 5x5 median).
    sim0[70:85, 120:150] = 0.20
    d0[36:42, 66:72] = 0.22
    # Project [36:42, 66:72] at d=0.22 from view 0 into view 1 so L/R consistency passes.
    d1[25:55, 50:115] = np.where(d1[25:55, 50:115] > 0, d1[25:55, 50:115], 0.36)
    p0_out = np.array(
        [[(69.0 - 80.0) * 0.22 / 180.0, (39.0 - 45.0) * 0.22 / 180.0, 0.22]]
    )
    p0_b = p0_out @ c2b_0[:3, :3].T + c2b_0[:3, 3]
    p1_c = (p0_b - c2b_1[:3, 3]) @ c2b_1[:3, :3]
    u1_c = int(round(180.0 * p1_c[0, 0] / p1_c[0, 2] + 80.0))
    v1_c = int(round(180.0 * p1_c[0, 1] / p1_c[0, 2] + 45.0))
    d1[max(0, v1_c - 6) : v1_c + 6, max(0, u1_c - 6) : u1_c + 6] = 0.22

    f0 = CalibratedRgbFrame(rgb, tmask, rmask, intr, c2b_0)
    f1 = CalibratedRgbFrame(rgb, tmask, rmask, intr, c2b_1)
    views, diag = filter_and_build_cv_views(
        d0, sim0, f0, d1, sim1, f1, cfg=CvFilterConfig(patch_halo_px=5)
    )
    assert len(views) == 2
    assert np.all(np.isnan(views[0].depth_m[70:85, 120:150]))
    assert diag["wrist_0"]["target_mad_dropped"] >= 4
    assert np.all(np.isnan(views[0].depth_m[37:41, 67:71]))
    # Pixels 2 px outside target_mask must be in ignore_mask (UNKNOWN), not FREE/SURFACE.
    assert bool(views[0].ignore_mask[33, 75]) is True
    assert bool(views[0].ignore_mask[45, 75]) is False


def _render_synthetic_box_features(
    *,
    c2b_list: np.ndarray,
    intr_list: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    table_z: float,
    feat_hw: tuple[int, int],
    orig_hw: tuple[int, int],
) -> tuple[torch.Tensor, list[np.ndarray]]:
    """Render spatially unique 16D features and target masks for a 3D box on a table."""
    h_o, w_o = orig_hw
    hf, wf = feat_hw
    feats = []
    masks = []
    for s in range(len(c2b_list)):
        c2b = c2b_list[s]
        fx, fy, cx, cy = intr_list[s]

        def _trace(h_r: int, w_r: int) -> tuple[np.ndarray, np.ndarray]:
            sx, sy = w_r / float(w_o), h_r / float(h_o)
            us, vs = np.meshgrid(
                np.arange(w_r, dtype=np.float64) + 0.5,
                np.arange(h_r, dtype=np.float64) + 0.5,
            )
            dirs_c = np.stack(
                [
                    (us - cx * sx) / (fx * sx),
                    (vs - cy * sy) / (fy * sy),
                    np.ones_like(us),
                ],
                axis=-1,
            ).reshape(-1, 3)
            dirs_b = dirs_c @ c2b[:3, :3].T
            orig = np.broadcast_to(c2b[:3, 3][None, :], dirs_b.shape)

            # Ray-AABB hit for target box.
            inv_d = np.where(
                np.abs(dirs_b) > 1e-12,
                1.0 / np.where(np.abs(dirs_b) > 1e-12, dirs_b, 1.0),
                np.inf,
            )
            t0 = (box_min[None, :] - orig) * inv_d
            t1 = (box_max[None, :] - orig) * inv_d
            tmin = np.minimum(t0, t1).max(axis=-1)
            tmax = np.maximum(t0, t1).min(axis=-1)
            hit_box = (tmax >= np.maximum(tmin, 1e-4)) & np.isfinite(tmin)
            t_box = np.where(hit_box, np.maximum(tmin, 1e-4), np.inf)

            # Ray-plane hit for table z = table_z.
            t_tab = np.where(
                dirs_b[:, 2] < -1e-6, (table_z - orig[:, 2]) / dirs_b[:, 2], np.inf
            )
            is_box = t_box < t_tab
            t_hit = np.where(is_box, t_box, t_tab)
            pts = orig + t_hit[:, None] * dirs_b
            return pts.reshape(h_r, w_r, 3), is_box.reshape(h_r, w_r)

        pts_f, _ = _trace(hf, wf)
        # Smooth multi-frequency 3D spatial encoding (16D unit vector unique per 3D point).
        freqs = [18.0, 31.0, 47.0, 71.0]
        chans = []
        for f in freqs:
            chans.extend(
                [
                    np.sin(f * pts_f[..., 0]),
                    np.cos(f * pts_f[..., 1]),
                    np.sin(f * pts_f[..., 2] + 0.7 * f * pts_f[..., 0]),
                    np.cos(f * pts_f[..., 2] - 0.5 * f * pts_f[..., 1]),
                ]
            )
        f_arr = np.stack(chans, axis=0).astype(np.float32)
        f_t = torch.from_numpy(f_arr)
        f_t = f_t / f_t.norm(dim=0, keepdim=True).clamp_min(1e-6)
        feats.append(f_t)
        _, m_full = _trace(h_o, w_o)
        masks.append(m_full)

    return torch.stack(feats, dim=0), masks


def test_end_to_end_3view_cv_to_surface_grid_and_grasp_without_gt_depth() -> None:
    """Synthetic 3-view CV -> filter -> 5 mm (G, S) -> collision-free grasp (zero GT depth)."""
    orig_hw = (90, 160)
    feat_hw = (45, 80)
    box_min = np.array([0.53, -0.025, 0.00], dtype=np.float64)
    box_max = np.array([0.57, 0.025, 0.06], dtype=np.float64)
    box_center = 0.5 * (box_min + box_max)

    c2b_ext = _look_at_cam2base_cv(np.array([0.95, 0.25, 0.42]), box_center)
    c2b_w0 = _look_at_cam2base_cv(
        np.array([0.55, -0.03, 0.36]), np.array([0.55, -0.03, 0.0])
    )
    c2b_w1 = _look_at_cam2base_cv(
        np.array([0.55, 0.03, 0.36]), np.array([0.55, 0.03, 0.0])
    )
    c2b = np.stack([c2b_ext, c2b_w0, c2b_w1], axis=0)
    intr = np.tile(np.array([[180.0, 180.0, 80.0, 45.0]]), (3, 1))

    feats, masks = _render_synthetic_box_features(
        c2b_list=c2b,
        intr_list=intr,
        box_min=box_min,
        box_max=box_max,
        table_z=0.0,
        feat_hw=feat_hw,
        orig_hw=orig_hw,
    )
    dw0, sw0 = plane_sweep_cost_volume_torch(
        feats,
        intr,
        c2b,
        ref_idx=1,
        src_indices=[0, 2],
        orig_hw=orig_hw,
        depth_min_m=0.15,
        depth_max_m=0.60,
        num_planes=96,
        cv_hw=feat_hw,
    )
    dw1, sw1 = plane_sweep_cost_volume_torch(
        feats,
        intr,
        c2b,
        ref_idx=2,
        src_indices=[0, 1],
        orig_hw=orig_hw,
        depth_min_m=0.15,
        depth_max_m=0.60,
        num_planes=96,
        cv_hw=feat_hw,
    )

    rgb = np.zeros((*orig_hw, 3), dtype=np.uint8)
    rmask = np.zeros(orig_hw, dtype=bool)
    f0 = CalibratedRgbFrame(rgb, masks[1], rmask, tuple(intr[1]), c2b[1])
    f1 = CalibratedRgbFrame(rgb, masks[2], rmask, tuple(intr[2]), c2b[2])
    views, _ = filter_and_build_cv_views(
        dw0, sw0, f0, dw1, sw1, f1, cfg=CvFilterConfig(patch_halo_px=4)
    )
    grid, s_tgt, _ = build_visible_surface_grid(views, voxel_size_m=0.005)
    assert np.any(grid.occ == OCC_UNKNOWN)
    outcome = plan_local_contact_grasp(grid, s_tgt)
    assert outcome.best is not None
    assert outcome.n_feasible > 0
    xy_err = float(np.linalg.norm(outcome.best.tcp_pos_base[:2] - box_center[:2]))
    assert xy_err < 0.02


def test_summarize_stage_a_records_aggregates_cv_and_closed_loop_metrics() -> None:
    """Summary combines Experiment 1 closed-loop fields with Stage A CV diagnostics."""
    records = [
        {
            "meta": {
                "plan": {
                    "abstain": False,
                    "feasible_at_t0": True,
                    "used_wrist_reobs": True,
                    "selected_kind": "antipodal",
                    "finger_unknown_frac": 0.12,
                    "wrist_baseline_cm": 6.02,
                    "cv_latency_ms": 118.5,
                    "n_target_surfels": 420,
                    "n_obs_surfels": 1200,
                    "n_feasible": 80,
                    "n_collision_rejected": 240,
                    "pred_vs_body_err_cm": 1.8,
                    "pred_vs_body_dz_cm": 0.6,
                    "filter": {
                        "wrist_0": {"target_valid_frac": 0.85, "lr_keep_frac_all": 0.62}
                    },
                }
            },
            "metrics": {
                "strict_success": True,
                "failure_bucket": "success",
                "failure_detail": "success",
            },
        },
        {
            "meta": {
                "plan": {
                    "abstain": True,
                    "abstain_reason": "abstain_no_feasible_contact",
                    "feasible_at_t0": False,
                    "used_wrist_reobs": True,
                    "wrist_baseline_cm": 5.98,
                    "cv_latency_ms": 121.5,
                    "n_target_surfels": 180,
                    "n_obs_surfels": 1400,
                    "n_feasible": 0,
                    "n_collision_rejected": 300,
                    "pred_vs_body_err_cm": 3.4,
                    "pred_vs_body_dz_cm": 2.2,
                    "filter": {
                        "wrist_0": {"target_valid_frac": 0.45, "lr_keep_frac_all": 0.40}
                    },
                }
            },
            "metrics": {
                "strict_success": False,
                "failure_bucket": "approach_miss",
                "failure_detail": "approach_miss",
            },
        },
    ]
    s = summarize_stage_a_records(records)
    assert s["trials"] == 2
    assert s["strict_success"] == 1
    assert s["abstain_count"] == 1
    assert s["mean_wrist_baseline_cm"] == pytest.approx(6.0, abs=1e-3)
    assert s["mean_cv_latency_ms"] == pytest.approx(120.0, abs=1e-3)
    assert s["mean_pred_vs_body_err_cm"] == pytest.approx(2.6, abs=1e-3)
    assert s["mean_w0_tgt_valid_frac"] == pytest.approx(0.65, abs=1e-3)
