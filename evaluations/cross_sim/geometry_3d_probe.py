# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Multi-view 3D geometry frontend probe (VGGT-1B vs DINOv2 Cost Volume vs MoGe-2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_LIBERO_PANEL = Path(
    "/mnt/public/daibo/pickup/eval_panels/cross_sim_libero_pick100.json"
)
DEFAULT_MS3_PANEL = Path(
    "/mnt/public/daibo/pickup/eval_panels/cross_sim_maniskill3_pick120.json"
)
DEFAULT_VGGT_DIR = Path("/mnt/public/daibo/models/VGGT-1B")
DEFAULT_DINOV2_DIR = Path("/mnt/public/daibo/models/dinov2-base")
DEFAULT_MOGE2_PATH = Path("/mnt/public/daibo/models/MoGe-2-vitl-normal/model.pt")
DEFAULT_OUT_DIR = Path(
    "/mnt/public/daibo/pickup/evaluations/exp3_3d_expert_probe_20261215"
)

CONDITIONS: tuple[str, ...] = (
    "libero_spatial_d18_aligned",
    "libero_spatial_native",
    "libero_object_d18_aligned",
    "libero_object_native",
    "ms3_single_cube_dz0",
    "ms3_single_cube_dz15",
    "ms3_multi_object_daily",
)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def unproject_depth_to_base(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    cam2base_cv: np.ndarray,
) -> np.ndarray:
    """Backproject OpenCV depth map ``(H, W)`` into robot-base 3D points ``(H, W, 3)``."""
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    u = np.arange(w, dtype=np.float64)[None, :] + 0.5
    v = np.arange(h, dtype=np.float64)[:, None] + 0.5
    p_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    c2b = np.asarray(cam2base_cv, dtype=np.float64)
    return p_cam @ c2b[:3, :3].T + c2b[:3, 3]


def align_sim3_from_camera_poses(
    pred_c2w: np.ndarray,
    gt_c2b: np.ndarray,
) -> dict[str, Any]:
    """Align predicted camera poses to known robot-base poses via Sim(3) without GT depth.

    Solves ``p_base = scale * (R_align @ p_pred) + t_align`` using ONLY camera
    orientations and inter-camera baselines (works cleanly for ``S >= 2`` views).
    """
    pred = np.asarray(pred_c2w, dtype=np.float64)
    gt = np.asarray(gt_c2b, dtype=np.float64)
    if pred.ndim != 3 or pred.shape[1:] != (4, 4) or gt.shape != pred.shape:
        raise ValueError(
            f"Expected matching (S, 4, 4) poses, got {pred.shape}, {gt.shape}"
        )
    if pred.shape[0] < 2:
        raise ValueError(f"Sim(3) alignment requires >= 2 views, got {pred.shape[0]}")

    r_pred = pred[:, :3, :3]
    c_pred = pred[:, :3, 3]
    r_gt = gt[:, :3, :3]
    c_gt = gt[:, :3, 3]

    # Wahba / Procrustes optimal SO(3) rotation: maximize sum_s tr(R_align @ R_pred[s] @ R_gt[s].T).
    cov = np.einsum("sak,sbk->ab", r_gt, r_pred)  # sum_s R_gt[s] @ R_pred[s].T
    u_mat, _, vt_mat = np.linalg.svd(cov)
    sign = 1.0 if np.linalg.det(u_mat @ vt_mat) >= 0.0 else -1.0
    r_align = u_mat @ np.diag([1.0, 1.0, sign]) @ vt_mat

    q_rot = (r_align @ c_pred.T).T
    q_bar = q_rot.mean(axis=0)
    c_bar = c_gt.mean(axis=0)
    dq = q_rot - q_bar
    dc = c_gt - c_bar

    denom = float(np.sum(dq * dq))
    numer = float(np.sum(dc * dq))
    norm_gt = float(np.sqrt(np.sum(dc * dc)))
    norm_pr = float(np.sqrt(denom))
    if norm_gt < 1e-9:
        raise ValueError("Known GT camera centers have zero baseline")
    baseline_cos = numer / max(norm_gt * norm_pr, 1e-12)
    s_norm = norm_gt / max(norm_pr, 1e-12)
    direction_ok = numer > 1e-9 and norm_pr > 1e-9
    scale = (numer / denom) if direction_ok else s_norm
    t_align = c_bar - scale * q_bar

    # Alignment diagnostics on known camera extrinsics.
    rot_errs = []
    for i in range(pred.shape[0]):
        r_diff = r_gt[i] @ (r_align @ r_pred[i]).T
        tr = float(np.clip((np.trace(r_diff) - 1.0) * 0.5, -1.0, 1.0))
        rot_errs.append(float(np.rad2deg(np.arccos(tr))))
    aligned_c = scale * q_rot + t_align
    center_err_cm = float(
        np.sqrt(np.mean(np.sum((aligned_c - c_gt) ** 2, axis=-1))) * 100.0
    )
    return {
        "scale": float(scale),
        "r_align": r_align,
        "t_align": t_align,
        "rot_err_deg": float(np.mean(rot_errs)),
        "center_err_cm": center_err_cm,
        "baseline_cosine": float(baseline_cos),
        "direction_ok": bool(direction_ok),
    }


def compute_surface_metrics(
    pred_points_base: np.ndarray,
    gt_depth_m: np.ndarray,
    target_mask: np.ndarray,
    intrinsics: np.ndarray,
    cam2base_cv: np.ndarray,
) -> dict[str, Any]:
    """Compute exact target-surface 3D metrics strictly on GT visible target pixels."""
    gt_pts = unproject_depth_to_base(gt_depth_m, intrinsics, cam2base_cv)
    valid_gt = (
        np.asarray(target_mask, dtype=bool)
        & np.isfinite(gt_depth_m)
        & (gt_depth_m > 0.05)
    )
    n_gt = int(valid_gt.sum())
    if n_gt == 0:
        raise ValueError("Zero valid GT target surface pixels in evaluated view")

    gt_sel = gt_pts[valid_gt]
    pred_sel = np.asarray(pred_points_base, dtype=np.float64)[valid_gt]
    finite = np.all(np.isfinite(pred_sel), axis=-1)
    n_fin = int(finite.sum())

    errs_cm = np.full((n_gt,), np.inf, dtype=np.float64)
    if n_fin > 0:
        errs_cm[finite] = (
            np.linalg.norm(pred_sel[finite] - gt_sel[finite], axis=-1) * 100.0
        )

    gt_centroid = gt_sel.mean(axis=0)
    if n_fin > 0:
        pred_centroid = pred_sel[finite].mean(axis=0)
        centroid_err_cm = float(np.linalg.norm(pred_centroid - gt_centroid) * 100.0)
        pred_centroid_list: list[float] | None = [float(x) for x in pred_centroid]
    else:
        centroid_err_cm = float("nan")
        pred_centroid_list = None

    def _clean_float(val: float) -> float | None:
        return float(val) if math.isfinite(val) else None

    fin_errs = errs_cm[finite]
    p50_val = (
        float(np.quantile(errs_cm, 0.5, method="higher")) if n_fin > 0 else float("nan")
    )
    p90_val = (
        float(np.quantile(errs_cm, 0.9, method="higher")) if n_fin > 0 else float("nan")
    )
    fin_p50_val = float(np.median(fin_errs)) if n_fin > 0 else float("nan")
    return {
        "n_gt_pixels": n_gt,
        "n_finite_pixels": n_fin,
        "valid_pixel_ratio": round(n_fin / n_gt, 5),
        "surface_p50_cm": _clean_float(p50_val),
        "surface_p90_cm": _clean_float(p90_val),
        "surface_finite_p50_cm": _clean_float(fin_p50_val),
        "within_1cm_rate": float(np.mean(errs_cm <= 1.0)),
        "within_2cm_rate": float(np.mean(errs_cm <= 2.0)),
        "within_3cm_rate": float(np.mean(errs_cm <= 3.0)),
        "centroid_err_cm": _clean_float(centroid_err_cm),
        "gt_centroid_base": [float(x) for x in gt_centroid],
        "pred_centroid_base": pred_centroid_list,
    }


def plane_sweep_cost_volume_torch(
    feats: Any,
    intrinsics: np.ndarray,
    cam2base_cv: np.ndarray,
    ref_idx: int,
    src_indices: list[int],
    *,
    orig_hw: tuple[int, int],
    depth_min_m: float = 0.08,
    depth_max_m: float = 1.35,
    num_planes: int = 128,
    cv_hw: tuple[int, int] = (90, 160),
    parabolic_refine: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense multi-view metric plane-sweep cosine cost volume in PyTorch.

    Args:
        feats: L2-normalized dense feature maps ``(S, C, Hf, Wf)`` on GPU/CPU.
        intrinsics: ``(S, 4)`` array of ``[fx, fy, cx, cy]`` at ``orig_hw``.
        cam2base_cv: ``(S, 4, 4)`` OpenCV camera-to-base extrinsics.
        ref_idx: Index of reference camera view.
        src_indices: Companion source camera view indices.
        orig_hw: Original ``(H, W)`` corresponding to ``intrinsics``.
        depth_min_m: Nearest metric plane (meters).
        depth_max_m: Farthest metric plane (meters).
        num_planes: Number of uniform metric depth hypotheses.
        cv_hw: Spatial resolution ``(H_cv, W_cv)`` of the dense cost volume.
        parabolic_refine: Whether to apply 3-bin sub-pixel parabolic peak refinement.

    Returns:
        ``(depth_hw, max_sim_hw)`` numpy arrays at ``orig_hw``.
    """
    import torch
    import torch.nn.functional as F

    device = feats.device
    h_orig, w_orig = int(orig_hw[0]), int(orig_hw[1])
    h_cv, w_cv = int(cv_hw[0]), int(cv_hw[1])
    sx = w_cv / float(w_orig)
    sy = h_cv / float(h_orig)

    # Upsample normalized reference features to cost-volume grid and re-normalize.
    ref_feat = F.interpolate(
        feats[ref_idx : ref_idx + 1].float(),
        size=(h_cv, w_cv),
        mode="bilinear",
        align_corners=False,
    )
    ref_feat = F.normalize(ref_feat, dim=1)  # (1, C, H_cv, W_cv)

    depths = torch.linspace(
        float(depth_min_m), float(depth_max_m), int(num_planes), device=device
    )
    dz = float(depths[1] - depths[0]) if num_planes > 1 else 0.0

    fx_r, fy_r, cx_r, cy_r = (float(v) for v in intrinsics[ref_idx])
    fx_rs, fy_rs = fx_r * sx, fy_r * sy
    cx_rs, cy_rs = cx_r * sx, cy_r * sy

    ys = torch.arange(h_cv, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(w_cv, device=device, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    # Unit-z rays in reference camera frame: (3, H_cv * W_cv)
    rays = torch.stack(
        [(gx - cx_rs) / fx_rs, (gy - cy_rs) / fy_rs, torch.ones_like(gx)], dim=0
    ).reshape(3, -1)

    t_ref = torch.as_tensor(cam2base_cv[ref_idx], device=device, dtype=torch.float32)
    r_ref = t_ref[:3, :3]
    c_ref = t_ref[:3, 3:4]

    # Reference rays in robot base frame: p_base(d) = c_ref + d * (r_ref @ rays)
    ray_dirs_base = r_ref @ rays  # (3, HW)

    sim_sum = torch.zeros((num_planes, h_cv, w_cv), device=device, dtype=torch.float32)
    vis_cnt = torch.zeros((num_planes, h_cv, w_cv), device=device, dtype=torch.float32)

    ref_flat = ref_feat[0]  # (C, H_cv, W_cv)
    for j in src_indices:
        src_feat = F.normalize(feats[j : j + 1].float(), dim=1)  # (1, C, Hf, Wf)
        t_src = torch.as_tensor(cam2base_cv[j], device=device, dtype=torch.float32)
        r_b2s = t_src[:3, :3].T
        t_b2s = -r_b2s @ t_src[:3, 3:4]

        # Transform ray origin and direction into source camera frame.
        orig_s = r_b2s @ c_ref + t_b2s  # (3, 1)
        dir_s = r_b2s @ ray_dirs_base  # (3, HW)

        # (D, 3, HW)
        pts_s = orig_s[None, :, :] + depths[:, None, None] * dir_s[None, :, :]
        z_s = pts_s[:, 2, :]
        valid_z = z_s > 0.05
        z_safe = z_s.clamp_min(1e-6)

        fx_j, fy_j, cx_j, cy_j = (float(v) for v in intrinsics[j])
        u_s = fx_j * (pts_s[:, 0, :] / z_safe) + cx_j
        v_s = fy_j * (pts_s[:, 1, :] / z_safe) + cy_j

        in_fov = (
            valid_z
            & (u_s >= 0.0)
            & (u_s <= float(w_orig))
            & (v_s >= 0.0)
            & (v_s <= float(h_orig))
        ).reshape(num_planes, h_cv, w_cv)

        # Exact align_corners=False normalized grid coords for original pixel centers.
        gx_norm = (2.0 * u_s / float(w_orig) - 1.0).reshape(num_planes, h_cv, w_cv)
        gy_norm = (2.0 * v_s / float(h_orig) - 1.0).reshape(num_planes, h_cv, w_cv)
        grid = torch.stack([gx_norm, gy_norm], dim=-1)  # (D, H_cv, W_cv, 2)

        # Sample source features across all D depth planes in one batched GPU call.
        src_exp = src_feat.expand(num_planes, -1, -1, -1)
        sampled = F.grid_sample(
            src_exp, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampled = F.normalize(sampled, dim=1, eps=1e-6)
        sim_j = (sampled * ref_flat.unsqueeze(0)).sum(dim=1)  # (D, H_cv, W_cv)
        sim_sum = sim_sum + torch.where(in_fov, sim_j, torch.zeros_like(sim_j))
        vis_cnt = vis_cnt + in_fov.float()

    # Divide by total source count so out-of-FOV hypotheses (contributing 0.0)
    # cannot beat full multi-view consensus via a smaller denominator.
    cost_vol = torch.where(
        vis_cnt > 0.0, sim_sum / float(max(len(src_indices), 1)), -2.0
    )
    max_sim, arg_idx = cost_vol.max(dim=0)  # (H_cv, W_cv)
    depth_cv = depths[arg_idx]

    if parabolic_refine and num_planes >= 3:
        idx_c = arg_idx.clamp(1, num_planes - 2)
        c_prev = torch.gather(cost_vol, 0, (idx_c - 1).unsqueeze(0)).squeeze(0)
        c_mid = torch.gather(cost_vol, 0, idx_c.unsqueeze(0)).squeeze(0)
        c_next = torch.gather(cost_vol, 0, (idx_c + 1).unsqueeze(0)).squeeze(0)
        denom_p = c_prev - 2.0 * c_mid + c_next
        interior = (arg_idx >= 1) & (arg_idx <= num_planes - 2) & (denom_p < -1e-6)
        delta = torch.where(
            interior,
            (0.5 * (c_prev - c_next) / denom_p.clamp_max(-1e-6)).clamp(-0.5, 0.5),
            torch.zeros_like(c_mid),
        )
        depth_cv = depth_cv + delta * dz

    # Mark pixels with zero valid source overlap as NaN.
    has_any = vis_cnt.max(dim=0).values > 0.0
    depth_cv = torch.where(has_any, depth_cv, torch.tensor(float("nan"), device=device))

    # Nearest upsampling preserves sharp foreground/background depth boundaries.
    depth_full = F.interpolate(
        depth_cv[None, None], size=(h_orig, w_orig), mode="nearest"
    )[0, 0]
    sim_full = F.interpolate(
        max_sim[None, None], size=(h_orig, w_orig), mode="nearest"
    )[0, 0]
    return (
        depth_full.detach().cpu().numpy().astype(np.float32),
        sim_full.detach().cpu().numpy().astype(np.float32),
    )


def _capture_libero_condition(
    cases: list[dict[str, Any]],
    *,
    condition: str,
    camera_view: str,
    pack_dir: Path,
) -> list[dict[str, Any]]:
    """Capture calibrated 3-view LIBERO scenes with GT depth and target masks."""
    from evaluations.cross_sim import libero_env

    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import get_real_depth_map

    rot180 = libero_env._wrist_rotate_180_for_libero(camera_view)
    neutral_rot = np.diag([1.0, -1.0, -1.0])
    entries: list[dict[str, Any]] = []

    for c in cases:
        suite = c["suite"]
        tid = int(c["task_id"])
        i_idx = int(c["init_idx"])
        b = benchmark.get_benchmark_dict()[suite]()
        inits = b.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), c["bddl_rel"])
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=360,
            camera_widths=640,
            camera_depths=True,
            camera_segmentations="geom",
        )
        try:
            obs = libero_env._reset_libero_episode(
                env,
                seed=tid * 100 + i_idx,
                init_state=inits[i_idx],
                camera_view=camera_view,
                settle_steps=10,
            )
            t_name = c["target_object"]
            gids = libero_env._resolve_object_geom_ids(env, t_name)
            t_pos = libero_env._get_libero_body_pos(env, t_name)
            t_top_z = libero_env._get_object_top_z(env, gids)

            # Hover safely above target and sweep laterally by 6.5 cm.
            z_hover = max(float(t_pos[2]) + 0.26, float(t_top_z) + 0.21)
            goal0 = np.array([t_pos[0] - 0.03, t_pos[1] - 0.0325, z_hover])
            for _ in range(35):
                cp = obs["robot0_eef_pos"].astype(np.float64)
                cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                act = libero_env._osc_pose_feedback_action(
                    cp, cr, goal0, neutral_rot, 0.0
                )
                obs, _, _, _ = env.step(act)

            cam0 = libero_env._get_libero_camera_info(
                env, 640, 360, rotate_wrist_180=rot180
            )
            ext_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
            ext_d = get_real_depth_map(
                env.env.sim, obs["agentview_depth"][::-1, :, 0]
            ).astype(np.float32)
            ext_m = np.isin(obs["agentview_segmentation_geom"][::-1, :, 0], list(gids))

            w0_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            w0_d = get_real_depth_map(
                env.env.sim, obs["robot0_eye_in_hand_depth"][::-1, :, 0]
            ).astype(np.float32)
            w0_m = np.isin(
                obs["robot0_eye_in_hand_segmentation_geom"][::-1, :, 0], list(gids)
            )
            if rot180:
                w0_rgb = np.ascontiguousarray(w0_rgb[::-1, ::-1])
                w0_d = np.ascontiguousarray(w0_d[::-1, ::-1])
                w0_m = np.ascontiguousarray(w0_m[::-1, ::-1])

            goal1 = goal0 + np.array([0.0, 0.065, 0.0])
            for _ in range(25):
                cp = obs["robot0_eef_pos"].astype(np.float64)
                cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                act = libero_env._osc_pose_feedback_action(
                    cp, cr, goal1, neutral_rot, 0.0
                )
                obs, _, _, _ = env.step(act)

            cam1 = libero_env._get_libero_camera_info(
                env, 640, 360, rotate_wrist_180=rot180
            )
            w1_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            w1_d = get_real_depth_map(
                env.env.sim, obs["robot0_eye_in_hand_depth"][::-1, :, 0]
            ).astype(np.float32)
            w1_m = np.isin(
                obs["robot0_eye_in_hand_segmentation_geom"][::-1, :, 0], list(gids)
            )
            if rot180:
                w1_rgb = np.ascontiguousarray(w1_rgb[::-1, ::-1])
                w1_d = np.ascontiguousarray(w1_d[::-1, ::-1])
                w1_m = np.ascontiguousarray(w1_m[::-1, ::-1])

            sim = env.env.sim
            bid = sim.model.body_name2id("robot0_base")
            bp = sim.data.body_xpos[bid].astype(np.float64)
            br = sim.data.body_xmat[bid].reshape(3, 3).astype(np.float64)
            t_base = br.T @ (libero_env._get_libero_body_pos(env, t_name) - bp)

            c2b = np.stack(
                [
                    np.asarray(cam0["base_0_rgb"]["cam2base_cv"], dtype=np.float64),
                    np.asarray(
                        cam0["left_wrist_0_rgb"]["cam2base_cv"], dtype=np.float64
                    ),
                    np.asarray(
                        cam1["left_wrist_0_rgb"]["cam2base_cv"], dtype=np.float64
                    ),
                ],
                axis=0,
            )
            intr = np.stack(
                [
                    np.asarray(cam0["base_0_rgb"]["intrinsics"], dtype=np.float64),
                    np.asarray(
                        cam0["left_wrist_0_rgb"]["intrinsics"], dtype=np.float64
                    ),
                    np.asarray(
                        cam1["left_wrist_0_rgb"]["intrinsics"], dtype=np.float64
                    ),
                ],
                axis=0,
            )
            baseline_m = float(np.linalg.norm(c2b[2, :3, 3] - c2b[1, :3, 3]))
            px_counts = [int(ext_m.sum()), int(w0_m.sum()), int(w1_m.sum())]
            if min(px_counts) < 30:
                raise RuntimeError(
                    f"Target visibility too low for {condition}/{c['case_id']}: {px_counts}"
                )

            npz_name = f"{condition}__{c['case_id']}.npz"
            np.savez_compressed(
                pack_dir / npz_name,
                rgb=np.stack([ext_rgb, w0_rgb, w1_rgb], axis=0),
                depth_m=np.stack([ext_d, w0_d, w1_d], axis=0),
                target_mask=np.stack([ext_m, w0_m, w1_m], axis=0),
                cam2base_cv=c2b,
                intrinsics=intr,
                target_pos_base=t_base,
                wrist_baseline_m=np.float64(baseline_m),
            )
            entries.append(
                {
                    "condition": condition,
                    "case_id": c["case_id"],
                    "pair_key": c["case_id"],
                    "target_object": t_name,
                    "npz_file": npz_name,
                    "mask_pixels": px_counts,
                    "wrist_baseline_cm": round(baseline_m * 100.0, 2),
                    "target_pos_base": [round(float(x), 4) for x in t_base],
                }
            )
            print(
                f"[capture] {condition} {c['case_id']} px={px_counts} "
                f"baseline={baseline_m * 100:.2f}cm",
                flush=True,
            )
        finally:
            env.close()
    return entries


def _capture_ms3_condition(
    cases: list[dict[str, Any]],
    *,
    condition: str,
    target_dz_cm: float,
    pack_dir: Path,
) -> list[dict[str, Any]]:
    """Capture calibrated 3-view ManiSkill3 scenes with identical wrist Z across dz."""
    from mani_skill.envs.sapien_env import BaseEnv

    from evaluations.cross_sim import maniskill_env, stress_test

    neutral_rot = np.diag([1.0, -1.0, -1.0])
    entries: list[dict[str, Any]] = []
    orig_init = BaseEnv.__init__

    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs["obs_mode"] = "rgb+depth+segmentation"
        return orig_init(self, *args, **kwargs)

    for c in cases:
        BaseEnv.__init__ = _patched_init
        try:
            env = maniskill_env._make_single_episode_env(c, camera_view="native")
        finally:
            BaseEnv.__init__ = orig_init
        try:
            if target_dz_cm != 0.0:
                stress_test.apply_maniskill_elevation(
                    env, seed=int(c["seed"]), target_dz_cm=target_dz_cm
                )
            else:
                env.reset(seed=int(c["seed"]))
            obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)
            rot180 = maniskill_env._wrist_rotate_180_for_env(env)
            ta = env.unwrapped.obj_actors[int(c["target_idx"])]
            tid = int(ta.per_scene_id[0].item())
            tw = ta.pose.p[0].detach().cpu().numpy().astype(np.float64)
            _, _, _, _, rp, rr = maniskill_env._get_ms_state(env)

            # Fixed world Z = 0.38 m across dz=0 and dz=+15 cm prevents wrist-pose Z leakage.
            goal0 = np.array([tw[0] - 0.03, tw[1] - 0.0325, 0.38])
            for _ in range(28):
                act = maniskill_env._world_pose_to_ms_action(
                    goal0, neutral_rot, 0.0, rp, rr
                )
                obs, _, _, _, _ = env.step(act)

            cam0 = maniskill_env._get_ms_camera_info(
                obs, rp, rr, 640, 360, rotate_wrist_180=rot180
            )
            sd_e = obs["sensor_data"]["base_camera"]
            ext_rgb = np.ascontiguousarray(sd_e["rgb"][0].detach().cpu().numpy())
            ext_d = (
                sd_e["depth"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
                / 1000.0
            )
            ext_m = sd_e["segmentation"][0, ..., 0].detach().cpu().numpy() == tid

            sd_w0 = obs["sensor_data"]["hand_camera"]
            w0_rgb = np.ascontiguousarray(sd_w0["rgb"][0].detach().cpu().numpy())
            w0_d = (
                sd_w0["depth"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
                / 1000.0
            )
            w0_m = sd_w0["segmentation"][0, ..., 0].detach().cpu().numpy() == tid
            if rot180:
                w0_rgb = np.ascontiguousarray(w0_rgb[::-1, ::-1])
                w0_d = np.ascontiguousarray(w0_d[::-1, ::-1])
                w0_m = np.ascontiguousarray(w0_m[::-1, ::-1])

            goal1 = goal0 + np.array([0.0, 0.065, 0.0])
            for _ in range(22):
                act = maniskill_env._world_pose_to_ms_action(
                    goal1, neutral_rot, 0.0, rp, rr
                )
                obs, _, _, _, _ = env.step(act)

            cam1 = maniskill_env._get_ms_camera_info(
                obs, rp, rr, 640, 360, rotate_wrist_180=rot180
            )
            sd_w1 = obs["sensor_data"]["hand_camera"]
            w1_rgb = np.ascontiguousarray(sd_w1["rgb"][0].detach().cpu().numpy())
            w1_d = (
                sd_w1["depth"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
                / 1000.0
            )
            w1_m = sd_w1["segmentation"][0, ..., 0].detach().cpu().numpy() == tid
            if rot180:
                w1_rgb = np.ascontiguousarray(w1_rgb[::-1, ::-1])
                w1_d = np.ascontiguousarray(w1_d[::-1, ::-1])
                w1_m = np.ascontiguousarray(w1_m[::-1, ::-1])

            tw_now = ta.pose.p[0].detach().cpu().numpy().astype(np.float64)
            t_base = rr.T @ (tw_now - rp)
            c2b = np.stack(
                [
                    np.asarray(cam0["base_0_rgb"]["cam2base_cv"], dtype=np.float64),
                    np.asarray(
                        cam0["left_wrist_0_rgb"]["cam2base_cv"], dtype=np.float64
                    ),
                    np.asarray(
                        cam1["left_wrist_0_rgb"]["cam2base_cv"], dtype=np.float64
                    ),
                ],
                axis=0,
            )
            intr = np.stack(
                [
                    np.asarray(cam0["base_0_rgb"]["intrinsics"], dtype=np.float64),
                    np.asarray(
                        cam0["left_wrist_0_rgb"]["intrinsics"], dtype=np.float64
                    ),
                    np.asarray(
                        cam1["left_wrist_0_rgb"]["intrinsics"], dtype=np.float64
                    ),
                ],
                axis=0,
            )
            baseline_m = float(np.linalg.norm(c2b[2, :3, 3] - c2b[1, :3, 3]))
            px_counts = [int(ext_m.sum()), int(w0_m.sum()), int(w1_m.sum())]
            if min(px_counts) < 30:
                raise RuntimeError(
                    f"Target visibility too low for {condition}/{c['case_id']}: {px_counts}"
                )

            npz_name = f"{condition}__{c['case_id']}.npz"
            np.savez_compressed(
                pack_dir / npz_name,
                rgb=np.stack([ext_rgb, w0_rgb, w1_rgb], axis=0),
                depth_m=np.stack([ext_d, w0_d, w1_d], axis=0),
                target_mask=np.stack([ext_m, w0_m, w1_m], axis=0),
                cam2base_cv=c2b,
                intrinsics=intr,
                target_pos_base=t_base,
                wrist_baseline_m=np.float64(baseline_m),
            )
            entries.append(
                {
                    "condition": condition,
                    "case_id": c["case_id"],
                    "pair_key": c["case_id"],
                    "target_object": c["objects"][int(c["target_idx"])]["name"],
                    "npz_file": npz_name,
                    "mask_pixels": px_counts,
                    "wrist_baseline_cm": round(baseline_m * 100.0, 2),
                    "target_pos_base": [round(float(x), 4) for x in t_base],
                }
            )
            print(
                f"[capture] {condition} {c['case_id']} px={px_counts} "
                f"baseline={baseline_m * 100:.2f}cm z={t_base[2]:.4f}",
                flush=True,
            )
        finally:
            env.close()
    return entries


def cmd_capture_pack(args: argparse.Namespace) -> dict[str, Any]:
    """Capture all 7 conditions into a shared multi-view ``.npz`` probe pack."""
    pack_dir = Path(args.pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    n_cases = int(args.n_cases)

    lb_panel = json.loads(Path(args.libero_panel).read_text(encoding="utf-8"))
    ms_panel = json.loads(Path(args.ms3_panel).read_text(encoding="utf-8"))
    lb_spatial = [
        c
        for c in lb_panel["cases"]
        if c["suite"] == "libero_spatial" and int(c["init_idx"]) == 0
    ][:n_cases]
    lb_object = [
        c
        for c in lb_panel["cases"]
        if c["suite"] == "libero_object" and int(c["init_idx"]) == 0
    ][:n_cases]
    ms_cube = [c for c in ms_panel["cases"] if c["suite"] == "single_cube"][:n_cases]
    ms_daily = [c for c in ms_panel["cases"] if c["suite"] == "multi_object_daily"][
        :n_cases
    ]

    entries: list[dict[str, Any]] = []
    entries.extend(
        _capture_libero_condition(
            lb_spatial,
            condition="libero_spatial_d18_aligned",
            camera_view="d18_aligned",
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_libero_condition(
            lb_spatial,
            condition="libero_spatial_native",
            camera_view="native",
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_libero_condition(
            lb_object,
            condition="libero_object_d18_aligned",
            camera_view="d18_aligned",
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_libero_condition(
            lb_object,
            condition="libero_object_native",
            camera_view="native",
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_ms3_condition(
            ms_cube,
            condition="ms3_single_cube_dz0",
            target_dz_cm=0.0,
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_ms3_condition(
            ms_cube,
            condition="ms3_single_cube_dz15",
            target_dz_cm=15.0,
            pack_dir=pack_dir,
        )
    )
    entries.extend(
        _capture_ms3_condition(
            ms_daily,
            condition="ms3_multi_object_daily",
            target_dz_cm=0.0,
            pack_dir=pack_dir,
        )
    )

    index = {
        "schema_version": 1,
        "num_scenes": len(entries),
        "n_cases_per_condition": n_cases,
        "conditions": list(CONDITIONS),
        "views": ["ext", "wrist_0", "wrist_1"],
        "scenes": entries,
    }
    _save_json(pack_dir / "index.json", index)
    return index


def _load_pack_entries(pack_dir: Path) -> list[dict[str, Any]]:
    idx = json.loads((pack_dir / "index.json").read_text(encoding="utf-8"))
    return list(idx["scenes"])


def cmd_eval_vggt(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate VGGT-1B (3-view and wrist-pair, depth head & pointmap head) with Sim(3)."""
    import torch
    import torch.nn.functional as F
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import closed_form_inverse_se3
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    pack_dir = Path(args.pack_dir)
    entries = _load_pack_entries(pack_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VGGT.from_pretrained(str(args.model_dir)).to(device).eval()

    target_w = 518
    records: list[dict[str, Any]] = []

    def _preprocess(rgb_s: np.ndarray) -> torch.Tensor:
        h, w = int(rgb_s.shape[1]), int(rgb_s.shape[2])
        new_h = int(round(h * (target_w / float(w)) / 14.0) * 14)
        t = torch.from_numpy(rgb_s).permute(0, 3, 1, 2).float() / 255.0
        t = F.interpolate(
            t,
            size=(new_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        return t.unsqueeze(0).to(device)

    # Warmup GPU kernels on first scene.
    warm_data = np.load(pack_dir / entries[0]["npz_file"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = model(_preprocess(warm_data["rgb"]))
        _ = model(_preprocess(warm_data["rgb"][1:3]))
    if device.type == "cuda":
        torch.cuda.synchronize()

    for entry in entries:
        data = np.load(pack_dir / entry["npz_file"])
        rgb = data["rgb"]
        depth_gt = data["depth_m"]
        mask_gt = data["target_mask"]
        c2b_gt = data["cam2base_cv"]
        intr_gt = data["intrinsics"]
        h_orig, w_orig = int(rgb.shape[1]), int(rgb.shape[2])

        for mode_name, view_ids in (
            ("vggt_3view", [0, 1, 2]),
            ("vggt_wrist_pair", [1, 2]),
        ):
            inp = _preprocess(rgb[view_ids])
            h_v, w_v = int(inp.shape[-2]), int(inp.shape[-1])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                preds = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            extri_w2c, _ = pose_encoding_to_extri_intri(
                preds["pose_enc"], (h_v, w_v), build_intrinsics=False
            )
            c2w_pred = closed_form_inverse_se3(extri_w2c[0].float().cpu().numpy())
            align = align_sim3_from_camera_poses(c2w_pred, c2b_gt[view_ids])
            scale = align["scale"]
            r_al = align["r_align"]
            t_al = align["t_align"]

            depth_pred = preds["depth"][0, ..., 0].float()  # (S, H_v, W_v)
            pts_pred = preds["world_points"][0].float()  # (S, H_v, W_v, 3)

            eval_slots = (
                [("ext", 0), ("wrist_0", 1)]
                if mode_name == "vggt_3view"
                else [("wrist_0", 0)]
            )
            for view_name, local_i in eval_slots:
                global_v = view_ids[local_i]
                # Head 1: VGGT depth scaled by camera-baseline Sim(3) scale, unprojected via known cam.
                d_up = (
                    F.interpolate(
                        depth_pred[local_i : local_i + 1, None],
                        size=(h_orig, w_orig),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    * scale
                )
                pts_from_depth = unproject_depth_to_base(
                    d_up, intr_gt[global_v], c2b_gt[global_v]
                )
                m_depth = compute_surface_metrics(
                    pts_from_depth,
                    depth_gt[global_v],
                    mask_gt[global_v],
                    intr_gt[global_v],
                    c2b_gt[global_v],
                )
                records.append(
                    {
                        "method": f"{mode_name}_depth_{view_name}",
                        "condition": entry["condition"],
                        "case_id": entry["case_id"],
                        "pair_key": entry["pair_key"],
                        "view": view_name,
                        "latency_ms": round(latency_ms, 2),
                        "pose_align": {
                            "scale": round(scale, 5),
                            "rot_err_deg": round(align["rot_err_deg"], 3),
                            "center_err_cm": round(align["center_err_cm"], 3),
                            "baseline_cosine": round(align["baseline_cosine"], 4),
                            "direction_ok": align["direction_ok"],
                        },
                        "metrics": m_depth,
                    }
                )

                # Head 2: VGGT pointmap directly transformed via camera-pose Sim(3).
                p_v = pts_pred[local_i].cpu().numpy().astype(np.float64)
                p_b = scale * (p_v @ r_al.T) + t_al
                p_b_up = (
                    F.interpolate(
                        torch.from_numpy(p_b).permute(2, 0, 1).unsqueeze(0).float(),
                        size=(h_orig, w_orig),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                    .permute(1, 2, 0)
                    .numpy()
                )
                m_pts = compute_surface_metrics(
                    p_b_up,
                    depth_gt[global_v],
                    mask_gt[global_v],
                    intr_gt[global_v],
                    c2b_gt[global_v],
                )
                records.append(
                    {
                        "method": f"{mode_name}_pointmap_{view_name}",
                        "condition": entry["condition"],
                        "case_id": entry["case_id"],
                        "pair_key": entry["pair_key"],
                        "view": view_name,
                        "latency_ms": round(latency_ms, 2),
                        "pose_align": {
                            "scale": round(scale, 5),
                            "rot_err_deg": round(align["rot_err_deg"], 3),
                            "center_err_cm": round(align["center_err_cm"], 3),
                            "baseline_cosine": round(align["baseline_cosine"], 4),
                            "direction_ok": align["direction_ok"],
                        },
                        "metrics": m_pts,
                    }
                )

    out = {"family": "vggt_1b", "model_dir": str(args.model_dir), "records": records}
    _save_json(Path(args.out_json), out)
    print(f"[eval-vggt] saved {len(records)} records -> {args.out_json}", flush=True)
    return out


def cmd_eval_dinov2_cv(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate zero-shot frozen DINOv2-Base dense multi-view plane-sweep cost volume."""
    import torch
    import torch.nn.functional as F
    from transformers import Dinov2Model

    pack_dir = Path(args.pack_dir)
    entries = _load_pack_entries(pack_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Dinov2Model.from_pretrained(str(args.model_dir)).to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    dino_hw = (364, 644)  # 26 x 46 patches, 16:9 aspect ratio preserved
    hf, wf = dino_hw[0] // 14, dino_hw[1] // 14

    def _extract_feats(rgb_s: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb_s).permute(0, 3, 1, 2).to(device).float() / 255.0
        x = F.interpolate(
            x, size=dino_hw, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
        x = (x - mean) / std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS
        feat = tok.float().transpose(1, 2).reshape(rgb_s.shape[0], -1, hf, wf)
        return F.normalize(feat, dim=1)

    # Warmup.
    warm_data = np.load(pack_dir / entries[0]["npz_file"])
    _ = _extract_feats(warm_data["rgb"])
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict[str, Any]] = []
    for entry in entries:
        data = np.load(pack_dir / entry["npz_file"])
        rgb = data["rgb"]
        depth_gt = data["depth_m"]
        mask_gt = data["target_mask"]
        c2b_gt = data["cam2base_cv"]
        intr_gt = data["intrinsics"]
        orig_hw = (int(rgb.shape[1]), int(rgb.shape[2]))

        # 1) 3-view feature extraction + cost volume for wrist_0 and ext.
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats_3 = _extract_feats(rgb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_feat3 = (time.perf_counter() - t0) * 1000.0

        t_w = time.perf_counter()
        depth_3_wri, sim_3_wri = plane_sweep_cost_volume_torch(
            feats_3, intr_gt, c2b_gt, ref_idx=1, src_indices=[0, 2], orig_hw=orig_hw
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_3_wri = lat_feat3 + (time.perf_counter() - t_w) * 1000.0

        t_e = time.perf_counter()
        depth_3_ext, sim_3_ext = plane_sweep_cost_volume_torch(
            feats_3, intr_gt, c2b_gt, ref_idx=0, src_indices=[1, 2], orig_hw=orig_hw
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_3_ext = lat_feat3 + (time.perf_counter() - t_e) * 1000.0

        # 2) Wrist-pair (2-view) feature extraction + stereo cost volume.
        t2 = time.perf_counter()
        feats_2 = _extract_feats(rgb[1:3])
        depth_2_wri, sim_2_wri = plane_sweep_cost_volume_torch(
            feats_2,
            intr_gt[1:3],
            c2b_gt[1:3],
            ref_idx=0,
            src_indices=[1],
            orig_hw=orig_hw,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_2_wri = (time.perf_counter() - t2) * 1000.0

        for method_name, view_idx, view_name, d_pred, sim_map, lat_ms in (
            (
                "dinov2_cv_3view_wrist_0",
                1,
                "wrist_0",
                depth_3_wri,
                sim_3_wri,
                lat_3_wri,
            ),
            ("dinov2_cv_3view_ext", 0, "ext", depth_3_ext, sim_3_ext, lat_3_ext),
            (
                "dinov2_cv_wrist_pair_wrist_0",
                1,
                "wrist_0",
                depth_2_wri,
                sim_2_wri,
                lat_2_wri,
            ),
        ):
            pts_b = unproject_depth_to_base(d_pred, intr_gt[view_idx], c2b_gt[view_idx])
            m = compute_surface_metrics(
                pts_b,
                depth_gt[view_idx],
                mask_gt[view_idx],
                intr_gt[view_idx],
                c2b_gt[view_idx],
            )
            tgt_sim_raw = float(np.nanmedian(sim_map[mask_gt[view_idx]]))
            tgt_sim = round(tgt_sim_raw, 4) if math.isfinite(tgt_sim_raw) else None
            records.append(
                {
                    "method": method_name,
                    "condition": entry["condition"],
                    "case_id": entry["case_id"],
                    "pair_key": entry["pair_key"],
                    "view": view_name,
                    "latency_ms": round(lat_ms, 2),
                    "target_median_cos_sim": tgt_sim,
                    "metrics": m,
                }
            )

    out = {"family": "dinov2_cv", "model_dir": str(args.model_dir), "records": records}
    _save_json(Path(args.out_json), out)
    print(
        f"[eval-dinov2-cv] saved {len(records)} records -> {args.out_json}", flush=True
    )
    return out


def cmd_eval_moge2(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate baseline monocular MoGe-2 (native metric scale_head + known fov_x)."""
    import torch

    third_party = Path(__file__).resolve().parents[3] / "third_party"
    for sub in ("MoGe", "utils3d"):
        p = str(third_party / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from moge.model.v2 import MoGeModel

    pack_dir = Path(args.pack_dir)
    entries = _load_pack_entries(pack_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained(str(args.model_path)).to(device).eval()
    if not hasattr(model, "scale_head"):
        raise RuntimeError("Loaded MoGe-2 checkpoint is missing metric scale_head")

    def _fov_x_deg(intr: np.ndarray, width: int) -> float:
        return float(
            math.degrees(2.0 * math.atan(float(width) / (2.0 * float(intr[0]))))
        )

    # Warmup.
    warm_data = np.load(pack_dir / entries[0]["npz_file"])
    w_img = (
        torch.from_numpy(warm_data["rgb"][0]).permute(2, 0, 1).to(device).float()
        / 255.0
    )
    _ = model.infer(
        w_img,
        fov_x=_fov_x_deg(warm_data["intrinsics"][0], w_img.shape[-1]),
        use_fp16=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict[str, Any]] = []
    for entry in entries:
        data = np.load(pack_dir / entry["npz_file"])
        rgb = data["rgb"]
        depth_gt = data["depth_m"]
        mask_gt = data["target_mask"]
        c2b_gt = data["cam2base_cv"]
        intr_gt = data["intrinsics"]
        w_orig = int(rgb.shape[2])

        for view_idx, view_name in ((0, "ext"), (1, "wrist_0")):
            img_t = (
                torch.from_numpy(rgb[view_idx]).permute(2, 0, 1).to(device).float()
                / 255.0
            )
            fov_x = _fov_x_deg(intr_gt[view_idx], w_orig)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model.infer(img_t, fov_x=fov_x, use_fp16=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0

            d_pred = res["depth"].detach().cpu().numpy().astype(np.float64)
            pts_b = unproject_depth_to_base(d_pred, intr_gt[view_idx], c2b_gt[view_idx])
            m = compute_surface_metrics(
                pts_b,
                depth_gt[view_idx],
                mask_gt[view_idx],
                intr_gt[view_idx],
                c2b_gt[view_idx],
            )
            records.append(
                {
                    "method": f"moge2_mono_{view_name}",
                    "condition": entry["condition"],
                    "case_id": entry["case_id"],
                    "pair_key": entry["pair_key"],
                    "view": view_name,
                    "latency_ms": round(lat_ms, 2),
                    "fov_x_deg": round(fov_x, 2),
                    "metrics": m,
                }
            )

    out = {
        "family": "moge2_mono",
        "model_path": str(args.model_path),
        "records": records,
    }
    _save_json(Path(args.out_json), out)
    print(f"[eval-moge2] saved {len(records)} records -> {args.out_json}", flush=True)
    return out


def summarize_probe_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-method × per-condition surface metrics, elevation tracking, and flip consistency."""
    methods = sorted({r["method"] for r in records})
    by_method: dict[str, Any] = {}

    def _safe_mean(vals: list[float]) -> float | None:
        fin = [v for v in vals if v is not None and math.isfinite(v)]
        return round(float(np.mean(fin)), 3) if fin else None

    def _safe_median(vals: list[float]) -> float | None:
        fin = [v for v in vals if v is not None and math.isfinite(v)]
        return round(float(np.median(fin)), 3) if fin else None

    for meth in methods:
        m_recs = [r for r in records if r["method"] == meth]
        conds: dict[str, Any] = {}
        for cond in CONDITIONS:
            sub = [r for r in m_recs if r["condition"] == cond]
            if not sub:
                continue
            row: dict[str, Any] = {
                "n_scenes": len(sub),
                "surface_p50_cm_median": _safe_median(
                    [r["metrics"]["surface_p50_cm"] for r in sub]
                ),
                "surface_p50_cm_mean": _safe_mean(
                    [r["metrics"]["surface_p50_cm"] for r in sub]
                ),
                "surface_p90_cm_mean": _safe_mean(
                    [r["metrics"]["surface_p90_cm"] for r in sub]
                ),
                "within_1cm_rate": _safe_mean(
                    [r["metrics"]["within_1cm_rate"] for r in sub]
                ),
                "within_2cm_rate": _safe_mean(
                    [r["metrics"]["within_2cm_rate"] for r in sub]
                ),
                "within_3cm_rate": _safe_mean(
                    [r["metrics"]["within_3cm_rate"] for r in sub]
                ),
                "centroid_err_cm_mean": _safe_mean(
                    [r["metrics"]["centroid_err_cm"] for r in sub]
                ),
                "centroid_err_cm_median": _safe_median(
                    [r["metrics"]["centroid_err_cm"] for r in sub]
                ),
                "valid_pixel_ratio": _safe_mean(
                    [r["metrics"]["valid_pixel_ratio"] for r in sub]
                ),
                "latency_ms_mean": _safe_mean([r["latency_ms"] for r in sub]),
            }
            if "pose_align" in sub[0]:
                row["pose_rot_err_deg_mean"] = _safe_mean(
                    [r["pose_align"]["rot_err_deg"] for r in sub]
                )
                row["pose_center_err_cm_mean"] = _safe_mean(
                    [r["pose_align"]["center_err_cm"] for r in sub]
                )
                row["pose_direction_ok_rate"] = _safe_mean(
                    [1.0 if r["pose_align"]["direction_ok"] else 0.0 for r in sub]
                )
            conds[cond] = row

        # +15 cm elevation tracking on matched ms3_single_cube pairs.
        dz0_map = {
            r["pair_key"]: r["metrics"]
            for r in m_recs
            if r["condition"] == "ms3_single_cube_dz0"
        }
        dz15_map = {
            r["pair_key"]: r["metrics"]
            for r in m_recs
            if r["condition"] == "ms3_single_cube_dz15"
        }
        dz_keys = sorted(set(dz0_map) & set(dz15_map))
        pred_dz, gt_dz = [], []
        for k in dz_keys:
            p0, p15 = (
                dz0_map[k]["pred_centroid_base"],
                dz15_map[k]["pred_centroid_base"],
            )
            g0, g15 = dz0_map[k]["gt_centroid_base"], dz15_map[k]["gt_centroid_base"]
            if p0 is not None and p15 is not None:
                pred_dz.append((p15[2] - p0[2]) * 100.0)
            gt_dz.append((g15[2] - g0[2]) * 100.0)
        elev = {
            "n_pairs": len(dz_keys),
            "mean_pred_dz_cm": _safe_mean(pred_dz),
            "std_pred_dz_cm": round(float(np.std(pred_dz)), 3) if pred_dz else None,
            "mean_gt_dz_cm": _safe_mean(gt_dz),
            "tracking_err_cm": round(
                abs(float(np.mean(pred_dz)) - float(np.mean(gt_dz))), 3
            )
            if pred_dz and gt_dz
            else None,
        }

        # 180-deg flip consistency on matched LIBERO pairs.
        flips: dict[str, Any] = {}
        for suite_key, c_d18, c_nat in (
            ("libero_spatial", "libero_spatial_d18_aligned", "libero_spatial_native"),
            ("libero_object", "libero_object_d18_aligned", "libero_object_native"),
        ):
            m_d18 = {
                r["pair_key"]: r["metrics"] for r in m_recs if r["condition"] == c_d18
            }
            m_nat = {
                r["pair_key"]: r["metrics"] for r in m_recs if r["condition"] == c_nat
            }
            keys = sorted(set(m_d18) & set(m_nat))
            pred_shift, gt_shift = [], []
            for k in keys:
                p_a, p_b = (
                    m_d18[k]["pred_centroid_base"],
                    m_nat[k]["pred_centroid_base"],
                )
                g_a, g_b = m_d18[k]["gt_centroid_base"], m_nat[k]["gt_centroid_base"]
                if p_a is not None and p_b is not None:
                    pred_shift.append(
                        float(np.linalg.norm(np.array(p_b) - np.array(p_a)) * 100.0)
                    )
                gt_shift.append(
                    float(np.linalg.norm(np.array(g_b) - np.array(g_a)) * 100.0)
                )
            flips[suite_key] = {
                "n_pairs": len(keys),
                "mean_flip_consistency_cm": _safe_mean(pred_shift),
                "median_flip_consistency_cm": _safe_median(pred_shift),
                "mean_gt_visible_surface_shift_cm": _safe_mean(gt_shift),
            }

        by_method[meth] = {
            "latency_ms_overall_mean": _safe_mean([r["latency_ms"] for r in m_recs]),
            "conditions": conds,
            "elevation_tracking_p15cm": elev,
            "flip_180_consistency": flips,
        }

    return {"methods": by_method}


def cmd_summarize(args: argparse.Namespace) -> dict[str, Any]:
    """Merge method result JSONs and emit unified probe summary JSON."""
    all_records: list[dict[str, Any]] = []
    sources: list[str] = []
    for p_str in args.inputs:
        p = Path(p_str)
        doc = json.loads(p.read_text(encoding="utf-8"))
        all_records.extend(doc["records"])
        sources.append(str(p))
    summary = {
        "sources": sources,
        "total_records": len(all_records),
        **summarize_probe_records(all_records),
    }
    _save_json(Path(args.out_json), summary)
    print(f"[summarize] wrote {len(summary['methods'])} methods -> {args.out_json}")
    return summary


def main() -> int:
    """CLI entrypoint for multi-view 3D geometry probe."""
    ap = argparse.ArgumentParser(description="Multi-view 3D geometry frontend probe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture-pack")
    p_cap.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_DIR / "probe_pack")
    p_cap.add_argument("--libero-panel", type=Path, default=DEFAULT_LIBERO_PANEL)
    p_cap.add_argument("--ms3-panel", type=Path, default=DEFAULT_MS3_PANEL)
    p_cap.add_argument("--n-cases", type=int, default=10)
    p_cap.set_defaults(fn=cmd_capture_pack)

    p_vg = sub.add_parser("eval-vggt")
    p_vg.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_DIR / "probe_pack")
    p_vg.add_argument("--model-dir", type=Path, default=DEFAULT_VGGT_DIR)
    p_vg.add_argument(
        "--out-json", type=Path, default=DEFAULT_OUT_DIR / "results_vggt.json"
    )
    p_vg.set_defaults(fn=cmd_eval_vggt)

    p_dn = sub.add_parser("eval-dinov2-cv")
    p_dn.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_DIR / "probe_pack")
    p_dn.add_argument("--model-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    p_dn.add_argument(
        "--out-json", type=Path, default=DEFAULT_OUT_DIR / "results_dinov2_cv.json"
    )
    p_dn.set_defaults(fn=cmd_eval_dinov2_cv)

    p_mg = sub.add_parser("eval-moge2")
    p_mg.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_DIR / "probe_pack")
    p_mg.add_argument("--model-path", type=Path, default=DEFAULT_MOGE2_PATH)
    p_mg.add_argument(
        "--out-json", type=Path, default=DEFAULT_OUT_DIR / "results_moge2.json"
    )
    p_mg.set_defaults(fn=cmd_eval_moge2)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--inputs", nargs="+", required=True)
    p_sum.add_argument(
        "--out-json", type=Path, default=DEFAULT_OUT_DIR / "summary_report.json"
    )
    p_sum.set_defaults(fn=cmd_summarize)

    ns = ap.parse_args()
    ns.fn(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
