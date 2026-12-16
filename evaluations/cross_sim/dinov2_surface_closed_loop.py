# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stage A: Zero-training calibrated DINOv2-Base 3-view Cost Volume -> (G, S) closed-loop grasp."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import (
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    stress_test,
)
from evaluations.cross_sim import (
    geometry_3d_probe as g3d,
)
from evaluations.cross_sim import (
    surface_oracle_probe as sop,
)


@dataclass(frozen=True)
class CalibratedRgbFrame:
    """Single calibrated RGB + mask frame (zero GT depth) in robot-base coordinates."""

    rgb: np.ndarray
    target_mask: np.ndarray
    robot_mask: np.ndarray
    intrinsics: tuple[float, float, float, float]
    cam2base_cv: np.ndarray


@dataclass(frozen=True)
class CvFilterConfig:
    """Zero-training geometric outlier filtering parameters for DINOv2 cost-volume depth."""

    min_cos_sim: float = 0.45
    min_target_sim_fallback: float = 0.30
    lr_max_diff_m: float = 0.025
    edge_jump_m: float = 0.025
    target_mad_scale: float = 2.5
    target_mad_min_band_m: float = 0.055
    patch_halo_px: int = 7
    min_depth_m: float = 0.08
    max_depth_m: float = 1.35
    num_planes: int = 128
    cv_hw: tuple[int, int] = (90, 160)


def mask_centroid_ray_base(
    target_mask: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    cam2base_cv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return robot-base camera ray ``(origin, unit_dir)`` through the 2D mask centroid."""
    ys, xs = np.nonzero(np.asarray(target_mask, dtype=bool))
    if len(xs) == 0:
        return None
    u_c = float(np.median(xs)) + 0.5
    v_c = float(np.median(ys)) + 0.5
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    ray_c = np.array([(u_c - cx) / fx, (v_c - cy) / fy, 1.0], dtype=np.float64)
    c2b = np.asarray(cam2base_cv, dtype=np.float64)
    dir_b = c2b[:3, :3] @ ray_c
    norm = float(np.linalg.norm(dir_b))
    if norm < 1e-9:
        return None
    return c2b[:3, 3].copy(), dir_b / norm


def triangulate_two_rays(
    orig0: np.ndarray,
    dir0: np.ndarray,
    orig1: np.ndarray,
    dir1: np.ndarray,
    *,
    min_ray_dist_m: float = 0.05,
    max_ray_dist_m: float = 2.5,
) -> np.ndarray | None:
    """Closed-form midpoint of closest approach for two calibrated 3D camera rays."""
    o0 = np.asarray(orig0, dtype=np.float64)
    o1 = np.asarray(orig1, dtype=np.float64)
    d0 = np.asarray(dir0, dtype=np.float64)
    d1 = np.asarray(dir1, dtype=np.float64)
    d0 = d0 / max(float(np.linalg.norm(d0)), 1e-12)
    d1 = d1 / max(float(np.linalg.norm(d1)), 1e-12)
    b = float(np.dot(d0, d1))
    denom = 1.0 - b * b
    if denom < 1e-3:
        return None
    w0 = o0 - o1
    d = float(np.dot(d0, w0))
    e = float(np.dot(d1, w0))
    t0 = (b * e - d) / denom
    t1 = (e - b * d) / denom
    if not (
        min_ray_dist_m < t0 < max_ray_dist_m and min_ray_dist_m < t1 < max_ray_dist_m
    ):
        return None
    p0 = o0 + t0 * d0
    p1 = o1 + t1 * d1
    if float(np.linalg.norm(p0 - p1)) > 0.25:
        return None
    return 0.5 * (p0 + p1)


def compute_hover_pose_from_masks(
    ext_frame: CalibratedRgbFrame,
    wri_frame: CalibratedRgbFrame | None,
    *,
    cur_ee_rot_base: np.ndarray,
    z_nom_base: float = 0.06,
    hover_clearance_m: float = 0.21,
    min_hover_z_base: float = 0.26,
    max_hover_z_base: float = 0.47,
    lateral_pre_offset_y_m: float = -0.03,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Compute a safe top-down wrist hover pose using ONLY calibrated RGB masks (no GT depth)."""
    ext_ray = mask_centroid_ray_base(
        ext_frame.target_mask, ext_frame.intrinsics, ext_frame.cam2base_cv
    )
    if ext_ray is None:
        return None

    o_e, d_e = ext_ray
    est_p: np.ndarray | None = None
    source = "ext_ray_plane"

    if wri_frame is not None and int(wri_frame.target_mask.sum()) >= 40:
        wri_ray = mask_centroid_ray_base(
            wri_frame.target_mask, wri_frame.intrinsics, wri_frame.cam2base_cv
        )
        if wri_ray is not None:
            p_tri = triangulate_two_rays(o_e, d_e, wri_ray[0], wri_ray[1])
            if (
                p_tri is not None
                and 0.15 <= p_tri[0] <= 0.95
                and -0.50 <= p_tri[1] <= 0.50
                and -0.15 <= p_tri[2] <= 0.35
            ):
                est_p = p_tri
                source = "two_ray_triangulation"

    if est_p is None:
        if abs(float(d_e[2])) < 1e-4:
            return None
        t_hit = (float(z_nom_base) - float(o_e[2])) / float(d_e[2])
        if t_hit <= 0.05:
            return None
        est_p = o_e + t_hit * d_e

    hx = float(np.clip(est_p[0] - 0.025, 0.34, 0.78))
    hy = float(np.clip(est_p[1] + lateral_pre_offset_y_m, -0.34, 0.32))
    hz = float(
        np.clip(
            float(est_p[2]) + hover_clearance_m,
            min_hover_z_base,
            max_hover_z_base,
        )
    )
    hover_p = np.array([hx, hy, hz], dtype=np.float64)
    hover_r = sop._build_ee_rot(
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        ref_rot=cur_ee_rot_base,
    )
    if hover_r is None:
        return None
    info = {
        "hover_source": source,
        "est_target_base": [round(float(v), 4) for v in est_p],
        "hover_pos_base": [round(float(v), 4) for v in hover_p],
    }
    return hover_p, hover_r, info


def check_lr_depth_consistency(
    depth_a: np.ndarray,
    intr_a: tuple[float, float, float, float],
    c2b_a: np.ndarray,
    depth_b: np.ndarray,
    intr_b: tuple[float, float, float, float],
    c2b_b: np.ndarray,
    *,
    max_diff_m: float = 0.025,
    min_depth_m: float = 0.05,
) -> np.ndarray:
    """Geometric left-right depth consistency mask between two calibrated camera views."""
    da = np.asarray(depth_a, dtype=np.float64)
    db = np.asarray(depth_b, dtype=np.float64)
    h, w = da.shape
    hb, wb = db.shape
    pts_base = g3d.unproject_depth_to_base(da, np.asarray(intr_a), c2b_a)
    c2b_b_arr = np.asarray(c2b_b, dtype=np.float64)
    r_b2b = c2b_b_arr[:3, :3].T
    t_b2b = -r_b2b @ c2b_b_arr[:3, 3]
    pts_b = pts_base @ r_b2b.T + t_b2b
    z_b = pts_b[..., 2]
    fx_b, fy_b, cx_b, cy_b = (float(v) for v in intr_b)
    z_safe = np.maximum(z_b, 1e-6)
    u_b = np.floor(fx_b * pts_b[..., 0] / z_safe + cx_b).astype(np.int64)
    v_b = np.floor(fy_b * pts_b[..., 1] / z_safe + cy_b).astype(np.int64)

    in_fov = (
        np.isfinite(da)
        & (da > min_depth_m)
        & (z_b > min_depth_m)
        & (u_b >= 0)
        & (u_b < wb)
        & (v_b >= 0)
        & (v_b < hb)
    )
    consistent = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(in_fov)
    if len(ys) == 0:
        return consistent
    db_samp = db[v_b[ys, xs], u_b[ys, xs]]
    ok = np.isfinite(db_samp) & (np.abs(z_b[ys, xs] - db_samp) <= float(max_diff_m))
    consistent[ys[ok], xs[ok]] = True
    return consistent


def _filter_single_cv_depth(
    depth_m: np.ndarray,
    sim_map: np.ndarray,
    lr_ok: np.ndarray,
    frame: CalibratedRgbFrame,
    cfg: CvFilterConfig,
) -> tuple[sop.CameraObservation, dict[str, Any]]:
    """Filter low-correlation, L/R-inconsistent, edge-jump, and MAD outliers for one view."""
    d_raw = np.asarray(depth_m, dtype=np.float64)
    sim = np.asarray(sim_map, dtype=np.float64)
    tmask = np.asarray(frame.target_mask, dtype=bool)
    rmask = np.asarray(frame.robot_mask, dtype=bool)

    finite = (
        np.isfinite(d_raw)
        & (d_raw >= cfg.min_depth_m)
        & (d_raw <= cfg.max_depth_m)
        & (~rmask)
    )

    # Edge-jump outlier rejection on valid depths using a 5x5 local median filter.
    d_fill = np.where(finite, d_raw, 0.0)
    d_med5 = median_filter(d_fill, size=5)
    edge_ok = finite & (np.abs(d_raw - d_med5) <= cfg.edge_jump_m)

    keep = edge_ok & lr_ok & (sim >= cfg.min_cos_sim)
    used_low_sim_fallback = False
    if int(np.sum(keep & tmask)) < 30 and int(np.sum(tmask)) >= 30:
        # Relax similarity floor on target pixels only when strict threshold starves the target.
        t_relaxed = edge_ok & tmask & (sim >= cfg.min_target_sim_fallback)
        t_lr_relaxed = edge_ok & tmask & lr_ok & (sim >= cfg.min_target_sim_fallback)
        if int(np.sum(t_lr_relaxed)) >= 30:
            keep = keep | t_lr_relaxed
        else:
            keep = keep | t_relaxed
        used_low_sim_fallback = True

    d_clean = np.where(keep, d_raw, np.nan)

    # Robust MAD depth clip on target pixels to eliminate flying foreground/background bleed.
    t_vals = d_clean[tmask & np.isfinite(d_clean)]
    mad_dropped = 0
    if len(t_vals) >= 10:
        d_med = float(np.median(t_vals))
        mad = 1.4826 * float(np.median(np.abs(t_vals - d_med)))
        band = max(cfg.target_mad_min_band_m, cfg.target_mad_scale * mad)
        t_bad = tmask & np.isfinite(d_clean) & (np.abs(d_clean - d_med) > band)
        mad_dropped = int(np.sum(t_bad))
        d_clean[t_bad] = np.nan

    # Mark the half-patch (DINOv2 14x14 -> 7px) silhouette boundary strip as UNKNOWN (not FREE).
    ignore_mask = rmask.copy()
    if cfg.patch_halo_px > 0 and np.any(tmask):
        halo = binary_dilation(tmask, iterations=int(cfg.patch_halo_px)) & (~tmask)
        ignore_mask = ignore_mask | halo

    t_valid_after = tmask & np.isfinite(d_clean)
    n_t_raw = int(np.sum(tmask))
    n_t_valid = int(np.sum(t_valid_after))
    t_sim_med = float(np.nanmedian(sim[tmask])) if n_t_raw > 0 else float("nan")

    obs = sop.CameraObservation(
        depth_m=d_clean,
        target_mask=tmask,
        ignore_mask=ignore_mask,
        intrinsics=frame.intrinsics,
        cam2base_cv=frame.cam2base_cv,
    )
    diag = {
        "n_target_px_raw": n_t_raw,
        "n_target_px_valid": n_t_valid,
        "target_valid_frac": round(n_t_valid / max(n_t_raw, 1), 4),
        "lr_keep_frac_all": round(
            float(np.sum(lr_ok & finite)) / max(int(np.sum(finite)), 1), 4
        ),
        "valid_frac_all": round(
            float(np.sum(np.isfinite(d_clean))) / max(int(np.sum(finite)), 1), 4
        ),
        "target_median_cos_sim": round(t_sim_med, 4)
        if math.isfinite(t_sim_med)
        else None,
        "target_mad_dropped": mad_dropped,
        "used_low_sim_fallback": used_low_sim_fallback,
    }
    return obs, diag


def filter_and_build_cv_views(
    depth_w0: np.ndarray,
    sim_w0: np.ndarray,
    frame_w0: CalibratedRgbFrame,
    depth_w1: np.ndarray,
    sim_w1: np.ndarray,
    frame_w1: CalibratedRgbFrame,
    *,
    cfg: CvFilterConfig = CvFilterConfig(),
) -> tuple[list[sop.CameraObservation], dict[str, Any]]:
    """Apply multi-view geometric consistency & outlier filtering to build ``(G, S)`` views."""
    lr_w0 = check_lr_depth_consistency(
        depth_w0,
        frame_w0.intrinsics,
        frame_w0.cam2base_cv,
        depth_w1,
        frame_w1.intrinsics,
        frame_w1.cam2base_cv,
        max_diff_m=cfg.lr_max_diff_m,
        min_depth_m=cfg.min_depth_m,
    )
    lr_w1 = check_lr_depth_consistency(
        depth_w1,
        frame_w1.intrinsics,
        frame_w1.cam2base_cv,
        depth_w0,
        frame_w0.intrinsics,
        frame_w0.cam2base_cv,
        max_diff_m=cfg.lr_max_diff_m,
        min_depth_m=cfg.min_depth_m,
    )
    obs0, diag0 = _filter_single_cv_depth(depth_w0, sim_w0, lr_w0, frame_w0, cfg)
    obs1, diag1 = _filter_single_cv_depth(depth_w1, sim_w1, lr_w1, frame_w1, cfg)
    return [obs0, obs1], {"wrist_0": diag0, "wrist_1": diag1}


class Dinov2CostVolumeEstimator:
    """Zero-training frozen DINOv2-Base 3-view calibrated consensus Cost Volume."""

    def __init__(
        self,
        model_dir: Path = g3d.DEFAULT_DINOV2_DIR,
        *,
        device: str | None = None,
        dino_hw: tuple[int, int] = (364, 644),
    ) -> None:
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dino_hw = (int(dino_hw[0]), int(dino_hw[1]))
        self.feat_hw = (self.dino_hw[0] // 14, self.dino_hw[1] // 14)
        self.model = Dinov2Model.from_pretrained(str(model_dir)).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1
        )
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1
        )

    def _extract_feats(self, rgb_3: np.ndarray) -> Any:
        import torch.nn.functional as F

        torch = self.torch
        x = (
            torch.from_numpy(np.ascontiguousarray(rgb_3))
            .permute(0, 3, 1, 2)
            .to(self.device)
            .float()
            / 255.0
        )
        x = F.interpolate(
            x, size=self.dino_hw, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        use_amp = self.device.type == "cuda"
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp),
        ):
            tok = self.model(pixel_values=x).last_hidden_state[:, 1:, :]
        hf, wf = self.feat_hw
        feat = tok.float().transpose(1, 2).reshape(rgb_3.shape[0], -1, hf, wf)
        return F.normalize(feat, dim=1)

    def predict_wrist_depths(
        self,
        ext_frame: CalibratedRgbFrame,
        w0_frame: CalibratedRgbFrame,
        w1_frame: CalibratedRgbFrame,
        *,
        cfg: CvFilterConfig = CvFilterConfig(),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Predict 3-view consensus metric depths & cosine similarities for wrist_0 and wrist_1."""
        rgb_3 = np.stack([ext_frame.rgb, w0_frame.rgb, w1_frame.rgb], axis=0)
        intr_3 = np.asarray(
            [ext_frame.intrinsics, w0_frame.intrinsics, w1_frame.intrinsics],
            dtype=np.float64,
        )
        c2b_3 = np.stack(
            [ext_frame.cam2base_cv, w0_frame.cam2base_cv, w1_frame.cam2base_cv], axis=0
        )
        orig_hw = (int(w0_frame.rgb.shape[0]), int(w0_frame.rgb.shape[1]))

        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = self._extract_feats(rgb_3)
        dw0, sw0 = g3d.plane_sweep_cost_volume_torch(
            feats,
            intr_3,
            c2b_3,
            ref_idx=1,
            src_indices=[0, 2],
            orig_hw=orig_hw,
            depth_min_m=cfg.min_depth_m,
            depth_max_m=cfg.max_depth_m,
            num_planes=cfg.num_planes,
            cv_hw=cfg.cv_hw,
            parabolic_refine=True,
        )
        dw1, sw1 = g3d.plane_sweep_cost_volume_torch(
            feats,
            intr_3,
            c2b_3,
            ref_idx=2,
            src_indices=[0, 1],
            orig_hw=orig_hw,
            depth_min_m=cfg.min_depth_m,
            depth_max_m=cfg.max_depth_m,
            num_planes=cfg.num_planes,
            cv_hw=cfg.cv_hw,
            parabolic_refine=True,
        )
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return dw0, sw0, dw1, sw1, float(latency_ms)


def _capture_libero_rgb_frame(
    env: Any,
    camera_name: str,
    target_gids: set[int],
    robot_gids: set[int],
    *,
    rotate_wrist_180: bool,
    width: int = 640,
    height: int = 360,
) -> CalibratedRgbFrame:
    """Capture calibrated LIBERO RGB + visible geom masks (NO depth)."""
    import mujoco

    sim = env.env.sim
    cam_info = libero_env._get_libero_camera_info(
        env, width, height, rotate_wrist_180=rotate_wrist_180
    )
    key_map = {
        "agentview": "base_0_rgb",
        "robot0_eye_in_hand": "left_wrist_0_rgb",
    }
    rgb = np.ascontiguousarray(
        sim.render(width=width, height=height, camera_name=camera_name, depth=False)[
            ::-1
        ]
    )
    seg = np.ascontiguousarray(
        sim.render(
            width=width, height=height, camera_name=camera_name, segmentation=True
        )[::-1]
    )
    is_geom = seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    target_mask = is_geom & np.isin(seg[:, :, 1], list(target_gids))
    robot_mask = (~is_geom) | np.isin(seg[:, :, 1], list(robot_gids))

    if camera_name == "robot0_eye_in_hand" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        target_mask = np.ascontiguousarray(target_mask[::-1, ::-1])
        robot_mask = np.ascontiguousarray(robot_mask[::-1, ::-1])

    entry = cam_info[key_map[camera_name]]
    return CalibratedRgbFrame(
        rgb=rgb,
        target_mask=target_mask,
        robot_mask=robot_mask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def _capture_maniskill_rgb_frame(
    env: Any,
    obs: dict[str, Any],
    camera_name: str,
    target_seg_id: int,
    robot_seg_ids: set[int],
    rp_w: np.ndarray,
    rr_w: np.ndarray,
    *,
    rotate_wrist_180: bool,
) -> CalibratedRgbFrame:
    """Capture calibrated ManiSkill3 RGB + actor segmentation masks (NO depth)."""
    key_map = {
        "base_camera": "base_0_rgb",
        "hand_camera": "left_wrist_0_rgb",
    }
    sensor = env.unwrapped._sensors[camera_name]
    sensor.capture()
    out = sensor.get_obs(rgb=True, depth=False, segmentation=True, position=False)
    rgb = np.ascontiguousarray(out["rgb"][0].detach().cpu().numpy())
    seg = out["segmentation"][0, :, :, 0].detach().cpu().numpy()
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    cam_info = maniskill_env._get_ms_camera_info(
        obs, rp_w, rr_w, w, h, rotate_wrist_180=rotate_wrist_180
    )
    target_mask = seg == int(target_seg_id)
    robot_mask = np.isin(seg, list(robot_seg_ids))

    if camera_name == "hand_camera" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        target_mask = np.ascontiguousarray(target_mask[::-1, ::-1])
        robot_mask = np.ascontiguousarray(robot_mask[::-1, ::-1])

    entry = cam_info[key_map[camera_name]]
    return CalibratedRgbFrame(
        rgb=rgb,
        target_mask=target_mask,
        robot_mask=robot_mask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def _acquire_and_plan_3view(
    *,
    estimator: Dinov2CostVolumeEstimator,
    capture_ext_fn: Any,
    capture_wrist_fn: Any,
    move_ee_base_fn: Any,
    get_ee_pose_base_fn: Any,
    geom: sop.GripperGeometry,
    voxel_size_m: float,
    lateral_shift_m: float,
    cfg: CvFilterConfig,
) -> tuple[sop.PlanOutcome, dict[str, Any]]:
    """GT-free active 3-view capture ([ext, wrist_0, wrist_1]) -> DINOv2-CV -> (G, S) plan."""
    ext_t0: CalibratedRgbFrame = capture_ext_fn()
    wri_t0: CalibratedRgbFrame = capture_wrist_fn()
    _, r0_b = get_ee_pose_base_fn()

    ext_px_t0 = int(ext_t0.target_mask.sum())
    wri_px_t0 = int(wri_t0.target_mask.sum())
    diag: dict[str, Any] = {
        "ext_target_px_t0": ext_px_t0,
        "wrist_target_px_t0": wri_px_t0,
        "used_wrist_reobs": True,
        "used_high_z_fallback": False,
        "feasible_at_t0": False,
    }

    hover_res = compute_hover_pose_from_masks(
        ext_t0,
        wri_t0,
        cur_ee_rot_base=r0_b,
        z_nom_base=0.06,
        lateral_pre_offset_y_m=-0.5 * lateral_shift_m,
    )
    if hover_res is None:
        empty = sop.PlanOutcome(
            best=None,
            abstain_reason="abstain_no_feasible_contact:no_ext_target_mask",
            n_target_surfels=0,
            n_obs_surfels=0,
            n_antipodal_raw=0,
            n_thin_rim_raw=0,
            n_collision_rejected=0,
            n_feasible=0,
        )
        return empty, diag

    hover0_p, hover0_r, h_info = hover_res
    diag.update(h_info)
    move_ee_base_fn(hover0_p, hover0_r, 0.0, 55, 0.018)

    ext_f: CalibratedRgbFrame = capture_ext_fn()
    w0_f: CalibratedRgbFrame = capture_wrist_fn()
    if int(w0_f.target_mask.sum()) < 30:
        # Elevated-target fallback along the same calibrated ext ray (still zero GT depth).
        alt_res = compute_hover_pose_from_masks(
            ext_t0,
            None,
            cur_ee_rot_base=r0_b,
            z_nom_base=0.20,
            hover_clearance_m=0.25,
            min_hover_z_base=0.43,
            max_hover_z_base=0.48,
            lateral_pre_offset_y_m=-0.5 * lateral_shift_m,
        )
        if alt_res is not None:
            diag["used_high_z_fallback"] = True
            hover0_p, hover0_r, alt_info = alt_res
            diag.update(alt_info)
            move_ee_base_fn(hover0_p, hover0_r, 0.0, 45, 0.018)
            ext_f = capture_ext_fn()
            w0_f = capture_wrist_fn()

    # Execute real lateral wrist parallax pre-move (default 6 cm) for wrist_1.
    cur_p_b, _ = get_ee_pose_base_fn()
    shift_sign = -1.0 if cur_p_b[1] > 0.25 else 1.0
    hover1_p = cur_p_b + np.array([0.0, shift_sign * lateral_shift_m, 0.0])
    move_ee_base_fn(hover1_p, hover0_r, 0.0, 40, 0.004)
    w1_f: CalibratedRgbFrame = capture_wrist_fn()

    baseline_m = float(
        np.linalg.norm(w1_f.cam2base_cv[:3, 3] - w0_f.cam2base_cv[:3, 3])
    )
    diag["wrist_baseline_cm"] = round(baseline_m * 100.0, 2)
    diag["wrist_0_target_px"] = int(w0_f.target_mask.sum())
    diag["wrist_1_target_px"] = int(w1_f.target_mask.sum())
    diag["ext_target_px"] = int(ext_f.target_mask.sum())

    if min(diag["wrist_0_target_px"], diag["wrist_1_target_px"]) < 20:
        empty = sop.PlanOutcome(
            best=None,
            abstain_reason="abstain_no_feasible_contact:wrist_target_not_visible",
            n_target_surfels=0,
            n_obs_surfels=0,
            n_antipodal_raw=0,
            n_thin_rim_raw=0,
            n_collision_rejected=0,
            n_feasible=0,
        )
        return empty, diag

    dw0, sw0, dw1, sw1, cv_ms = estimator.predict_wrist_depths(
        ext_f, w0_f, w1_f, cfg=cfg
    )
    cv_views, filter_diag = filter_and_build_cv_views(
        dw0, sw0, w0_f, dw1, sw1, w1_f, cfg=cfg
    )
    diag["cv_latency_ms"] = round(cv_ms, 2)
    diag["filter"] = filter_diag

    grid, s_tgt, _ = sop.build_visible_surface_grid(cv_views, voxel_size_m=voxel_size_m)
    if len(s_tgt.points) > 0:
        diag["pred_target_centroid_base"] = [
            round(float(v), 4) for v in np.median(s_tgt.points, axis=0)
        ]
        diag["pred_target_z_p95_base"] = round(
            float(np.percentile(s_tgt.points[:, 2], 95)), 4
        )
    outcome = sop.plan_local_contact_grasp(
        grid, s_tgt, cur_ee_rot_base=hover0_r, geom=geom
    )
    diag["feasible_at_t0"] = outcome.best is not None
    return outcome, diag


def run_libero_dinov2_episode(
    case: dict[str, Any],
    *,
    estimator: Dinov2CostVolumeEstimator,
    camera_view: libero_env.LiberoCameraView = "native",
    robot_uid: libero_robotiq_gripper.LiberoRobotUid = libero_robotiq_gripper.LIBERO_ROBOTIQ_UID,
    voxel_size_m: float = 0.005,
    lateral_shift_m: float = 0.06,
    cfg: CvFilterConfig = CvFilterConfig(),
    max_steps: int = 460,
) -> tuple[contract.EpisodeMetrics, dict[str, Any]]:
    """Run one LIBERO closed-loop grasp episode using ONLY calibrated RGB + DINOv2-CV."""
    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    geom = sop.GripperGeometry(
        max_open_width_m=libero_env._max_open_width_for_libero(robot_uid) - 0.001
    )
    cont_grip = robot_uid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    max_open_w = libero_env._max_open_width_for_libero(robot_uid)
    rot180 = libero_env._wrist_rotate_180_for_libero(camera_view)
    target_name = case["target_object"]
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    plan_diag: dict[str, Any] = {}

    try:
        b = benchmark.get_benchmark_dict()[case["suite"]]()
        init_states = b.get_task_init_states(int(case["task_id"]))
        bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
        env = libero_env._make_libero_env(
            bddl_abs, robot_uid=robot_uid, camera_heights=360, camera_widths=640
        )
        obs = libero_env._reset_libero_episode(
            env,
            seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
            init_state=init_states[int(case["init_idx"])],
            robot_uid=robot_uid,
            camera_view=camera_view,
            settle_steps=10,
        )

        sim = env.env.sim
        base_bid = sim.model.body_name2id("robot0_base")
        base_pos_w = sim.data.body_xpos[base_bid].astype(np.float64).copy()
        base_rot_w = (
            sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64).copy()
        )

        distractor_names = case.get(
            "distractor_objects",
            [
                n
                for n in case["all_objects"]
                if n != target_name and "basket" not in n and "plate" not in n
            ],
        )
        left_gids, right_gids = libero_env._resolve_gripper_finger_geom_ids(env)
        target_gids = libero_env._resolve_object_geom_ids(env, target_name)
        robot_gids = sop._resolve_libero_robot_geom_ids(env)
        init_t_pos_w = libero_env._get_libero_body_pos(env, target_name)
        init_t_base = base_rot_w.T @ (init_t_pos_w - base_pos_w)
        init_d_z = {
            n: float(libero_env._get_libero_body_pos(env, n)[2])
            for n in distractor_names
        }
        tracker = contract.LiftHoldTracker(
            initial_target_z=float(init_t_pos_w[2]),
            initial_distractor_z=init_d_z,
            control_freq_hz=20.0,
        )

        step = 0

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p = obs["robot0_eef_pos"].astype(np.float64)
                cur_r = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                nxt_p, nxt_r = sop._interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = libero_env._osc_pose_feedback_action(
                    cur_p,
                    cur_r,
                    nxt_p,
                    nxt_r,
                    grip_closed,
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
                step += 1
                p_now = obs["robot0_eef_pos"].astype(np.float64)
                t_now = libero_env._get_libero_body_pos(env, target_name)
                d_now = {
                    n: libero_env._get_libero_body_pos(env, n) for n in distractor_names
                }
                in_c = libero_env._check_libero_gripper_contact(
                    env, left_gids, right_gids, target_gids
                )
                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=in_c,
                ):
                    return True
                if pos_tol > 0.0 and float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                    r_now = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    ang = float(
                        np.linalg.norm(
                            Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                        )
                    )
                    if ang < np.deg2rad(15.0):
                        return False
            return False

        def _get_ee_pose_base() -> tuple[np.ndarray, np.ndarray]:
            p_w = obs["robot0_eef_pos"].astype(np.float64)
            r_w = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
            return base_rot_w.T @ (p_w - base_pos_w), base_rot_w.T @ r_w

        def _move_ee_base(
            p_b: np.ndarray, r_b: np.ndarray, grip: float, max_n: int, tol: float
        ) -> bool:
            return _step_to(
                base_pos_w + base_rot_w @ p_b, base_rot_w @ r_b, grip, max_n, tol
            )

        outcome, diag = _acquire_and_plan_3view(
            estimator=estimator,
            capture_ext_fn=lambda: _capture_libero_rgb_frame(
                env, "agentview", target_gids, robot_gids, rotate_wrist_180=rot180
            ),
            capture_wrist_fn=lambda: _capture_libero_rgb_frame(
                env,
                "robot0_eye_in_hand",
                target_gids,
                robot_gids,
                rotate_wrist_180=rot180,
            ),
            move_ee_base_fn=_move_ee_base,
            get_ee_pose_base_fn=_get_ee_pose_base,
            geom=geom,
            voxel_size_m=voxel_size_m,
            lateral_shift_m=lateral_shift_m,
            cfg=cfg,
        )

        # Post-hoc diagnostic only (never passed to perception/planner): target body center.
        diag["gt_target_body_base"] = [round(float(v), 4) for v in init_t_base]
        if "pred_target_centroid_base" in diag:
            pred_c = np.asarray(diag["pred_target_centroid_base"], dtype=np.float64)
            diag["pred_vs_body_err_cm"] = round(
                float(np.linalg.norm(pred_c - init_t_base) * 100.0), 2
            )
            diag["pred_vs_body_dz_cm"] = round(
                float((pred_c[2] - init_t_base[2]) * 100.0), 2
            )

        plan_diag = {
            **diag,
            "voxel_size_m": voxel_size_m,
            "abstain": outcome.best is None,
            "abstain_reason": outcome.abstain_reason,
            "n_target_surfels": outcome.n_target_surfels,
            "n_obs_surfels": outcome.n_obs_surfels,
            "n_antipodal_raw": outcome.n_antipodal_raw,
            "n_thin_rim_raw": outcome.n_thin_rim_raw,
            "n_collision_rejected": outcome.n_collision_rejected,
            "n_feasible": outcome.n_feasible,
        }

        if outcome.best is not None:
            cand = outcome.best
            plan_diag.update(
                {
                    "selected_kind": cand.kind,
                    "selected_score": round(cand.score, 4),
                    "grasp_width_mm": round(cand.grasp_width_m * 1000.0, 2),
                    "open_width_mm": round(cand.open_width_m * 1000.0, 2),
                    "finger_unknown_frac": round(cand.finger_unknown_frac, 4),
                    "palm_unknown_frac": round(cand.palm_unknown_frac, 4),
                    "pocket_target_voxels": cand.pocket_target_voxels,
                    "tcp_pos_base": [round(float(v), 4) for v in cand.tcp_pos_base],
                }
            )
            g_pos_w = base_pos_w + base_rot_w @ cand.tcp_pos_base
            g_rot_w = base_rot_w @ cand.tcp_rot_base
            approach_w = g_rot_w[:, 2]
            pre_pos_w = g_pos_w - 0.095 * approach_w
            open_closedness = float(
                np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
            )
            cur_p_w = obs["robot0_eef_pos"].astype(np.float64)
            safe_z = max(float(pre_pos_w[2]), float(cur_p_w[2]) - 0.02)
            mid_pre = np.array([pre_pos_w[0], pre_pos_w[1], safe_z], dtype=np.float64)
            if not _step_to(mid_pre, g_rot_w, open_closedness, max_n=70, pos_tol=0.018):
                if not _step_to(
                    pre_pos_w, g_rot_w, open_closedness, max_n=50, pos_tol=0.015
                ):
                    if not _step_to(
                        g_pos_w, g_rot_w, open_closedness, max_n=70, pos_tol=0.012
                    ):
                        _step_to(g_pos_w, g_rot_w, 1.0, max_n=24, pos_tol=0.0)
                        lift_w = g_pos_w + np.array([0.0, 0.0, 0.18], dtype=np.float64)
                        _step_to(
                            lift_w,
                            g_rot_w,
                            1.0,
                            max_n=max(40, max_steps - step),
                            pos_tol=0.0,
                        )
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "target_object": target_name,
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "plan": plan_diag,
    }
    return metrics, meta


def run_maniskill_dinov2_episode(
    case: dict[str, Any],
    *,
    estimator: Dinov2CostVolumeEstimator,
    camera_view: maniskill_env.CameraView = "native",
    robot_uid: maniskill_env.RobotUid = "fr3_robotiq_2f85_wristcam",
    target_dz_cm: float = 0.0,
    voxel_size_m: float = 0.005,
    lateral_shift_m: float = 0.06,
    cfg: CvFilterConfig = CvFilterConfig(),
    max_steps: int = 380,
) -> tuple[contract.EpisodeMetrics, dict[str, Any]]:
    """Run one ManiSkill3 closed-loop grasp episode using ONLY calibrated RGB + DINOv2-CV."""
    geom = sop.GripperGeometry(max_open_width_m=0.085)
    max_open_w = 0.086
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    plan_diag: dict[str, Any] = {}

    try:
        env = maniskill_env._make_single_episode_env(
            case, camera_view=camera_view, robot_uid=robot_uid
        )
        if target_dz_cm != 0.0:
            stress_test.apply_maniskill_elevation(
                env, seed=int(case["seed"]), target_dz_cm=float(target_dz_cm)
            )
        else:
            env.reset(seed=int(case["seed"]))
        obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)
        rot180 = maniskill_env._wrist_rotate_180_for_env(env)

        target_actor = env.unwrapped.obj_actors[int(case["target_idx"])]
        target_seg_id = int(target_actor.per_scene_id[0].item())
        robot_seg_ids = {
            int(link.per_scene_id[0].item()) for link in env.unwrapped.agent.robot.links
        }
        init_t_pos_w = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
        _, _, _, _, rp_w, rr_w = maniskill_env._get_ms_state(env)
        init_t_base = rr_w.T @ (init_t_pos_w - rp_w)
        distractors = {
            f"obj_{j}": env.unwrapped.obj_actors[j]
            for j in range(len(env.unwrapped.obj_actors))
            if j != int(case["target_idx"])
        }
        init_d_z = {k: float(a.pose.p[0, 2].item()) for k, a in distractors.items()}
        tracker = contract.LiftHoldTracker(
            initial_target_z=float(init_t_pos_w[2]),
            initial_distractor_z=init_d_z,
            control_freq_hz=15.0,
        )

        step = 0

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p, cur_r, _, _, rp_now, rr_now = maniskill_env._get_ms_state(env)
                nxt_p, nxt_r = sop._interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = maniskill_env._world_pose_to_ms_action(
                    nxt_p, nxt_r, grip_closed, rp_now, rr_now
                )
                obs, _, _, _, _ = env.step(act)
                step += 1
                p_now, r_now, _, _, _, _ = maniskill_env._get_ms_state(env)
                t_now = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
                d_now = {
                    kd: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                    for kd, a in distractors.items()
                }
                in_c = maniskill_env._check_ms_finger_contact(env, target_actor)
                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=in_c,
                ):
                    return True
                if pos_tol > 0.0 and float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                    ang = float(
                        np.linalg.norm(
                            Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                        )
                    )
                    if ang < np.deg2rad(8.0):
                        return False
            return False

        def _get_ee_pose_base() -> tuple[np.ndarray, np.ndarray]:
            p_w, r_w, _, _, _, _ = maniskill_env._get_ms_state(env)
            return rr_w.T @ (p_w - rp_w), rr_w.T @ r_w

        def _move_ee_base(
            p_b: np.ndarray, r_b: np.ndarray, grip: float, max_n: int, tol: float
        ) -> bool:
            return _step_to(rp_w + rr_w @ p_b, rr_w @ r_b, grip, max_n, tol)

        outcome, diag = _acquire_and_plan_3view(
            estimator=estimator,
            capture_ext_fn=lambda: _capture_maniskill_rgb_frame(
                env,
                obs,
                "base_camera",
                target_seg_id,
                robot_seg_ids,
                rp_w,
                rr_w,
                rotate_wrist_180=rot180,
            ),
            capture_wrist_fn=lambda: _capture_maniskill_rgb_frame(
                env,
                obs,
                "hand_camera",
                target_seg_id,
                robot_seg_ids,
                rp_w,
                rr_w,
                rotate_wrist_180=rot180,
            ),
            move_ee_base_fn=_move_ee_base,
            get_ee_pose_base_fn=_get_ee_pose_base,
            geom=geom,
            voxel_size_m=voxel_size_m,
            lateral_shift_m=lateral_shift_m,
            cfg=cfg,
        )

        diag["gt_target_body_base"] = [round(float(v), 4) for v in init_t_base]
        if "pred_target_centroid_base" in diag:
            pred_c = np.asarray(diag["pred_target_centroid_base"], dtype=np.float64)
            diag["pred_vs_body_err_cm"] = round(
                float(np.linalg.norm(pred_c - init_t_base) * 100.0), 2
            )
            diag["pred_vs_body_dz_cm"] = round(
                float((pred_c[2] - init_t_base[2]) * 100.0), 2
            )

        plan_diag = {
            **diag,
            "voxel_size_m": voxel_size_m,
            "target_dz_cm": float(target_dz_cm),
            "abstain": outcome.best is None,
            "abstain_reason": outcome.abstain_reason,
            "n_target_surfels": outcome.n_target_surfels,
            "n_obs_surfels": outcome.n_obs_surfels,
            "n_antipodal_raw": outcome.n_antipodal_raw,
            "n_thin_rim_raw": outcome.n_thin_rim_raw,
            "n_collision_rejected": outcome.n_collision_rejected,
            "n_feasible": outcome.n_feasible,
        }

        if outcome.best is not None:
            cand = outcome.best
            plan_diag.update(
                {
                    "selected_kind": cand.kind,
                    "selected_score": round(cand.score, 4),
                    "grasp_width_mm": round(cand.grasp_width_m * 1000.0, 2),
                    "open_width_mm": round(cand.open_width_m * 1000.0, 2),
                    "finger_unknown_frac": round(cand.finger_unknown_frac, 4),
                    "palm_unknown_frac": round(cand.palm_unknown_frac, 4),
                    "pocket_target_voxels": cand.pocket_target_voxels,
                    "tcp_pos_base": [round(float(v), 4) for v in cand.tcp_pos_base],
                }
            )
            g_pos_w = rp_w + rr_w @ cand.tcp_pos_base
            g_rot_w = rr_w @ cand.tcp_rot_base
            approach_w = g_rot_w[:, 2]
            pre_pos_w = g_pos_w - 0.095 * approach_w
            open_closedness = float(
                np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
            )
            cur_p_w, _, _, _, _, _ = maniskill_env._get_ms_state(env)
            safe_z = max(float(pre_pos_w[2]), float(cur_p_w[2]) - 0.02)
            mid_pre = np.array([pre_pos_w[0], pre_pos_w[1], safe_z], dtype=np.float64)
            if not _step_to(mid_pre, g_rot_w, open_closedness, max_n=55, pos_tol=0.018):
                if not _step_to(
                    pre_pos_w, g_rot_w, open_closedness, max_n=40, pos_tol=0.015
                ):
                    if not _step_to(
                        g_pos_w, g_rot_w, open_closedness, max_n=55, pos_tol=0.012
                    ):
                        _step_to(g_pos_w, g_rot_w, 1.0, max_n=18, pos_tol=0.0)
                        lift_w = g_pos_w + np.array([0.0, 0.0, 0.17], dtype=np.float64)
                        _step_to(
                            lift_w,
                            g_rot_w,
                            1.0,
                            max_n=max(35, max_steps - step),
                            pos_tol=0.0,
                        )
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=15.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "target_object": case["objects"][int(case["target_idx"])]["name"],
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "target_dz_cm": float(target_dz_cm),
        "plan": plan_diag,
    }
    return metrics, meta


def summarize_stage_a_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize closed-loop outcomes plus DINOv2-CV geometry/filtering diagnostics."""
    base = sop.summarize_probe_records(records)
    if not records:
        return base

    def _mean_opt(vals: list[float | None]) -> float | None:
        fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return round(float(np.mean(fin)), 3) if fin else None

    plans = [r["meta"]["plan"] for r in records]
    base["mean_wrist_baseline_cm"] = _mean_opt(
        [p.get("wrist_baseline_cm") for p in plans]
    )
    base["mean_cv_latency_ms"] = _mean_opt([p.get("cv_latency_ms") for p in plans])
    base["mean_target_surfels"] = _mean_opt([p.get("n_target_surfels") for p in plans])
    base["mean_obs_surfels"] = _mean_opt([p.get("n_obs_surfels") for p in plans])
    base["mean_feasible_candidates"] = _mean_opt([p.get("n_feasible") for p in plans])
    base["mean_collision_rejected"] = _mean_opt(
        [p.get("n_collision_rejected") for p in plans]
    )
    base["mean_pred_vs_body_err_cm"] = _mean_opt(
        [p.get("pred_vs_body_err_cm") for p in plans]
    )
    base["mean_pred_vs_body_dz_cm"] = _mean_opt(
        [p.get("pred_vs_body_dz_cm") for p in plans]
    )
    base["mean_w0_tgt_valid_frac"] = _mean_opt(
        [p.get("filter", {}).get("wrist_0", {}).get("target_valid_frac") for p in plans]
    )
    base["mean_w0_lr_keep_frac"] = _mean_opt(
        [p.get("filter", {}).get("wrist_0", {}).get("lr_keep_frac_all") for p in plans]
    )
    return base


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run_condition(
    *,
    env_name: Literal["libero", "maniskill3"],
    panel_path: Path,
    suite: str,
    limit: int,
    camera_view: str,
    voxel_size_m: float,
    target_dz_cm: float,
    out_json: Path,
    model_dir: Path = g3d.DEFAULT_DINOV2_DIR,
    robot_uid: str | None = None,
    lateral_shift_m: float = 0.06,
    cfg: CvFilterConfig = CvFilterConfig(),
) -> dict[str, Any]:
    """Run one Stage A DINOv2-CV closed-loop condition and write JSON report."""
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    sha = contract.verify_panel_digest(panel, expected_env=env_name)
    cases = [c for c in panel["cases"] if c["suite"] == suite][:limit]
    estimator = Dinov2CostVolumeEstimator(model_dir=model_dir)
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        t_ep = time.perf_counter()
        if env_name == "libero":
            r_uid = robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            m, meta = run_libero_dinov2_episode(
                case,
                estimator=estimator,
                camera_view=camera_view,  # type: ignore[arg-type]
                robot_uid=r_uid,  # type: ignore[arg-type]
                voxel_size_m=voxel_size_m,
                lateral_shift_m=lateral_shift_m,
                cfg=cfg,
            )
        else:
            r_uid = robot_uid or "fr3_robotiq_2f85_wristcam"
            m, meta = run_maniskill_dinov2_episode(
                case,
                estimator=estimator,
                camera_view=camera_view,  # type: ignore[arg-type]
                robot_uid=r_uid,  # type: ignore[arg-type]
                target_dz_cm=target_dz_cm,
                voxel_size_m=voxel_size_m,
                lateral_shift_m=lateral_shift_m,
                cfg=cfg,
            )
        dt_s = time.perf_counter() - t_ep
        records.append({"meta": meta, "metrics": dataclasses.asdict(m)})
        p_info = meta["plan"]
        print(
            f"[{idx + 1:02d}/{len(cases):02d}] {case['case_id']} "
            f"({meta['target_object']}): ok={m.strict_success} "
            f"bucket={'abstain' if p_info.get('abstain') else m.failure_bucket} "
            f"kind={p_info.get('selected_kind')} feas={p_info.get('n_feasible')} "
            f"base={p_info.get('wrist_baseline_cm')}cm "
            f"dz={p_info.get('pred_vs_body_dz_cm')}cm "
            f"lift={m.max_target_lift_m:.3f}m ({dt_s:.1f}s)",
            flush=True,
        )

    rep = {
        "method": "dinov2_cv_3view_zero_train",
        "env": env_name,
        "panel_path": str(panel_path),
        "panel_sha256": sha,
        "suite": suite,
        "camera_view": camera_view,
        "voxel_size_m": float(voxel_size_m),
        "target_dz_cm": float(target_dz_cm),
        "lateral_shift_m": float(lateral_shift_m),
        "model_dir": str(model_dir),
        "filter_config": dataclasses.asdict(cfg),
        "robot_uid": robot_uid
        or (
            libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            if env_name == "libero"
            else "fr3_robotiq_2f85_wristcam"
        ),
        "summary": summarize_stage_a_records(records),
        "cases": records,
    }
    _save_json(out_json, rep)
    return rep


def main() -> int:
    """CLI entrypoint for Stage A DINOv2-Base 3-view CV closed-loop evaluation."""
    ap = argparse.ArgumentParser(
        description="Stage A: Zero-training DINOv2-Base 3-view CV -> (G, S) closed-loop grasp"
    )
    ap.add_argument("--env", choices=("libero", "maniskill3"), required=True)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--suite", type=str, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument(
        "--camera-view", choices=("native", "d18_aligned"), default="native"
    )
    ap.add_argument("--voxel-size-m", type=float, default=0.005)
    ap.add_argument("--target-dz-cm", type=float, default=0.0)
    ap.add_argument("--lateral-shift-m", type=float, default=0.06)
    ap.add_argument("--min-cos-sim", type=float, default=0.45)
    ap.add_argument("--lr-max-diff-m", type=float, default=0.025)
    ap.add_argument("--patch-halo-px", type=int, default=7)
    ap.add_argument("--model-dir", type=Path, default=g3d.DEFAULT_DINOV2_DIR)
    ap.add_argument("--robot-uid", type=str, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    panel_path = args.panel or (
        g3d.DEFAULT_LIBERO_PANEL if args.env == "libero" else g3d.DEFAULT_MS3_PANEL
    )
    cfg = CvFilterConfig(
        min_cos_sim=float(args.min_cos_sim),
        lr_max_diff_m=float(args.lr_max_diff_m),
        patch_halo_px=int(args.patch_halo_px),
    )
    rep = run_condition(
        env_name=args.env,
        panel_path=panel_path,
        suite=args.suite,
        limit=args.limit,
        camera_view=args.camera_view,
        voxel_size_m=args.voxel_size_m,
        target_dz_cm=args.target_dz_cm,
        out_json=args.out_json,
        model_dir=args.model_dir,
        robot_uid=args.robot_uid,
        lateral_shift_m=args.lateral_shift_m,
        cfg=cfg,
    )
    print(json.dumps(rep["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
