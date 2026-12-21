#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Zero-shot cross-engine SAPIEN PhysX 5 closed-loop & Module 2A evaluator for Stage 2."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from mani_skill.utils.structs.types import SimConfig
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import maniskill_env as ms  # noqa: E402
from examples.sft.train_stage2 import (  # noqa: E402
    _rot_z_quat_wxyz,
    _rot_z_vec,
    ee_yaw_from_quat_wxyz,
)
from rlinf.models.embodiment.dynamics3d.data import (  # noqa: E402
    Stage1Dataset,
    collate_stage1,
    prepare_gpu_batch,
)
from rlinf.models.embodiment.dynamics3d.fk import (  # noqa: E402
    ROBOTIQ_PAD_TIP_OFFSET_M,
    ROBOTIQ_TCP_Z_M,
    ee_local_delta_pose6d_to_boundary,
    online_tracked_fk,
    rot6d_to_rotmat_torch,
)
from rlinf.models.embodiment.dynamics3d.model import (  # noqa: E402
    Stage1Config,
    Stage1Dynamics,
)
from rlinf.models.embodiment.dynamics3d.ops import (  # noqa: E402
    apply_depth_degradation,
    build_coarse_grid,
    compute_depth_normals,
    morton3d_voxelize,
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.schema import (  # noqa: E402
    DEPTH_SCALE_M,
    DT_S,
    EE_MODE_PARALLEL_JAW,
    IMG_H,
    IMG_W,
    SEG_AGENT,
    SEG_STATIC,
    ee_surface_from_pose,
    quat_wxyz_to_rotmat_torch,
)
from rlinf.models.embodiment.dynamics3d.stage2 import (  # noqa: E402
    ExecutionAdapter,
    Stage2ActionPolicy,
    Stage2Config,
    soft_patch_weights,
)

ROBOT_UID = "fr3_robotiq_2f85_wristcam"
MAX_GRIP_OPEN_M = 0.086
_TCP_TO_EE_ROT = np.diag([1.0, -1.0, -1.0])


def _rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot).as_quat()
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return -wxyz if wxyz[0] < 0.0 else wxyz


def _aperture_to_robotiq_closedness(width_m: float) -> tuple[float, float]:
    """Invert Robotiq 2F-85 4-bar linkage ``width_m -> (closedness in [0,1], z_pad_in_tcp)``."""
    w_tgt = float(np.clip(width_m, 0.0, MAX_GRIP_OPEN_M))
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        th = 0.85 * mid
        w_m = 2.0 * (0.0054058 + 0.0376 * math.cos(th) - 0.043 * math.sin(th))
        if w_m > w_tgt:
            lo = mid
        else:
            hi = mid
    g = 0.5 * (lo + hi)
    th = 0.85 * g
    z_pad = (0.087324 + 0.0376 * math.sin(th) + 0.043 * math.cos(th)) - ROBOTIQ_TCP_Z_M
    return g, z_pad


def _boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def eval_adapter_zero_shot_sapien(
    adapter: ExecutionAdapter,
    sapien_dir: Path,
    cfg1: Stage1Config,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Module 2A boundary prediction error (mm) zero-shot on SAPIEN PhysX 5."""
    ds = Stage1Dataset(
        sapien_dir,
        "val_sapien_physx5",
        hist_len=adapter.hist_len,
        horizon=cfg1.horizon,
        training=False,
    )
    e_cmd, e_trk, e_2a = [], [], []
    with torch.inference_mode():
        for i in range(0, len(ds), 32):
            idxs = range(i, min(i + 32, len(ds)))
            items = [ds[j] for j in idxs]
            raw = collate_stage1(items)
            if not bool((raw["cond_mode"] == 2).any()):
                continue
            quats = []
            for j in idxs:
                ep_i = int(np.searchsorted(ds._ep_offsets, j, side="right")) - 1
                loc = int(j - ds._ep_offsets[ep_i])
                t_i = (adapter.hist_len - 1) + loc
                quats.append(ds._cache.get(ds.ep_paths[ep_i])["ee_pose_obs"][t_i, 3:7])
            ee_yaw = ee_yaw_from_quat_wxyz(
                torch.from_numpy(np.stack(quats, axis=0).astype(np.float32)).to(device)
            )
            gb = prepare_gpu_batch(
                raw,
                device,
                degradation_mode="clean",
                training=False,
                num_queries=64,
                fine_voxel_size=cfg1.fine_voxel_size,
                max_fine_voxels=cfg1.max_fine_voxels,
                fine_core_half=cfg1.fine_core_half,
                coarse_grid_size=cfg1.coarse_grid_size,
                coarse_half=cfg1.coarse_half,
                rng_seed=i,
                frame_yaw_override=ee_yaw,
            )
            m = gb["cond_mode"] == 2
            b_cmd = gb["ee_pts_cmd_future"][m].float()
            gt = gb["ee_pts_obs_future"][m].float()
            eh, ch = gb["ee_pts_hist"][m].float(), gb["ee_pts_cmd_hist"][m].float()
            p_tr = online_tracked_fk(eh, ch, b_cmd)
            p_2a = adapter(eh, ch, b_cmd, gb["voxel_pos"][m], gb["voxel_valid"][m])
            e_cmd.append((b_cmd - gt).norm(dim=-1).mean(dim=(1, 2)))
            e_trk.append((p_tr - gt).norm(dim=-1).mean(dim=(1, 2)))
            e_2a.append((p_2a - gt).norm(dim=-1).mean(dim=(1, 2)))
    return {
        "cmd_direct_mm": round(float(torch.cat(e_cmd).mean().item() * 1000.0), 2),
        "tracked_fk_mm": round(float(torch.cat(e_trk).mean().item() * 1000.0), 2),
        "adapter_2a_mm": round(float(torch.cat(e_2a).mean().item() * 1000.0), 2),
    }


def _capture_binary_depth(
    sensor: Any, robot_segs: set[int], max_depth_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Capture depth + STRICT binary agent mask ONLY (zero object seg_id >= 2)."""
    sensor.capture()
    out = sensor.get_obs(rgb=False, depth=True, segmentation=True, position=False)
    dm = out["depth"][0, :, :, 0].detach().cpu().numpy().astype(np.float32) * 1e-3
    raw_seg = out["segmentation"][0, :, :, 0].detach().cpu().numpy()
    pm = sensor.get_params()
    c2w_gl = pm["cam2world_gl"][0].detach().cpu().numpy().astype(np.float64)
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, :3] = c2w_gl[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    cam_k = pm["intrinsic_cv"][0].detach().cpu().numpy().astype(np.float32).copy()
    cam_k[0, 2] -= 0.5
    cam_k[1, 2] -= 0.5
    valid = (dm > 0.05) & (dm < max_depth_m) & np.isfinite(dm)
    d_u16 = np.round(np.where(valid, dm, 0.0) / DEPTH_SCALE_M).astype(np.uint16)
    seg = np.full(raw_seg.shape, SEG_STATIC, dtype=np.uint8)
    if robot_segs:
        seg[np.isin(raw_seg, list(robot_segs))] = SEG_AGENT
    return d_u16, seg, cam_k, c2w_cv.astype(np.float32)


def _live_ee_state(
    env: Any,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    eu = env.unwrapped
    _, ro, _, gw, _, _ = ms._get_ms_state(env)
    r_ee = ro @ _TCP_TO_EE_ROT
    qo_ee = _rot_to_quat_wxyz(r_ee)
    gw_m = float(np.clip(gw, 0.0, MAX_GRIP_OPEN_M))
    p_l = eu.agent.finger1_link.pose.p[0].detach().cpu().numpy().astype(np.float64)
    p_r = eu.agent.finger2_link.pose.p[0].detach().cpu().numpy().astype(np.float64)
    tip_p = 0.5 * (p_l + p_r) + ro[:, 2] * ROBOTIQ_PAD_TIP_OFFSET_M
    pts, nrm, rad = ee_surface_from_pose(
        tip_p, qo_ee, gw_m, ee_mode=EE_MODE_PARALLEL_JAW
    )
    return tip_p, r_ee, gw_m, pts, nrm, rad


def _build_live_batch(
    hist_frames: list[dict[str, np.ndarray]],
    anchor_w: np.ndarray,
    goal_disp_w: np.ndarray,
    cfg1: Stage1Config,
    stage1: Stage1Dynamics | None,
    device: torch.device,
    deg: str,
    num_queries: int,
    seed: int,
    *,
    anchor_focus: bool = False,
) -> dict[str, torch.Tensor]:
    """Build live 4-frame GPU batch using exact Stage 1 preprocessing (binary mask ONLY)."""
    gen = torch.Generator(device=device).manual_seed(seed & 0x7FFFFFFF)
    depth_m = (
        torch.from_numpy(np.stack([f["depth"] for f in hist_frames], axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        * DEPTH_SCALE_M
    )
    seg = (
        torch.from_numpy(np.stack([f["seg"] for f in hist_frames], axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=torch.long)
    )
    cam_k = torch.from_numpy(hist_frames[-1]["cam_k"]).unsqueeze(0).to(device)
    c2w = (
        torch.from_numpy(np.stack([f["c2w"] for f in hist_frames], axis=0))
        .unsqueeze(0)
        .to(device)
    )
    l_len = depth_m.shape[1]
    pts_w, vd = unproject_depth_batch(
        apply_depth_degradation(depth_m, deg, generator=gen), cam_k, c2w
    )
    nrm_w = compute_depth_normals(pts_w, vd)
    sv = vd & (seg != SEG_AGENT)

    ee_h = (
        torch.from_numpy(np.stack([f["ee_pts"] for f in hist_frames], axis=0))
        .unsqueeze(0)
        .to(device)
    )
    ee_ch = (
        torch.from_numpy(
            np.stack([f.get("ee_pts_cmd", f["ee_pts"]) for f in hist_frames], axis=0)
        )
        .unsqueeze(0)
        .to(device)
    )
    cur_p = hist_frames[-1]["ee_pose"]
    pose_w = torch.from_numpy(cur_p.copy()).unsqueeze(0).to(device)
    ee_yaw = ee_yaw_from_quat_wxyz(pose_w[:, 3:7])

    ctr = ee_h[:, -1].mean(dim=1)
    orig = torch.stack((ctr[:, 0], ctr[:, 1], torch.zeros_like(ctr[:, 2])), dim=-1)
    p_sub = _rot_z_vec(
        pts_w[:, :, :, ::2, ::2] - orig[:, None, None, None, None, :], -ee_yaw
    ).reshape(1, -1, 3)
    n_sub = _rot_z_vec(nrm_w[:, :, :, ::2, ::2], -ee_yaw).reshape(1, -1, 3)
    v_sub = sv[:, :, :, ::2, ::2].reshape(1, -1)
    f_idx = (
        torch.arange(l_len, device=device)
        .repeat_interleave(p_sub.shape[1] // l_len)
        .unsqueeze(0)
    )
    vp, vf, vv = morton3d_voxelize(
        p_sub,
        n_sub,
        v_sub,
        f_idx,
        z_center=ctr[:, 2].clamp(-0.50, 0.80),
        hist_len=l_len,
        voxel_size=cfg1.fine_voxel_size,
        max_voxels=cfg1.max_fine_voxels,
        core_half=cfg1.fine_core_half,
    )
    cg = build_coarse_grid(
        p_sub,
        v_sub,
        f_idx,
        hist_len=l_len,
        grid_size=cfg1.coarse_grid_size,
        half=cfg1.coarse_half,
    )

    # Pure geometric query sampling (zero seg_id >= 2, 100% unique).
    pc, nc, vc = (
        pts_w[:, -1].reshape(1, -1, 3),
        nrm_w[:, -1].reshape(1, -1, 3),
        sv[:, -1].reshape(1, -1),
    )
    d_ee = (pc - ctr[:, None, :]).norm(dim=-1)
    if anchor_focus:
        # 50% near anchor_w (<=0.08m, z>8mm preferred) + 25% near EE (<=0.20m) + 25% global.
        anc_t = torch.from_numpy(anchor_w.astype(np.float32)).to(device).view(1, 1, 3)
        d_obj = (pc - anc_t).norm(dim=-1)
        n_obj = num_queries // 2
        n_glob = max(1, num_queries // 4)
        n_near = num_queries - n_obj - n_glob
        u_o = torch.rand(vc.shape, device=device, generator=gen)
        obj_hi = vc & (d_obj <= 0.08) & (pc[..., 2] > 0.008)
        obj_lo = vc & (d_obj <= 0.12)
        os_s = torch.where(
            obj_hi,
            u_o + 3.0,
            torch.where(obj_lo, u_o + 2.0, torch.where(vc, u_o + 1.0, u_o - 10.0)),
        )
        o_idx = os_s.topk(n_obj, dim=1).indices
        u_n = torch.rand(vc.shape, device=device, generator=gen)
        ns = torch.where(
            vc & (d_ee <= 0.20),
            u_n + 2.0,
            torch.where(vc, 1.0 - d_ee.clamp_max(2.0) * 0.25 + 0.1 * u_n, u_n - 10.0),
        )
        ns.scatter_(1, o_idx, -100.0)
        n_idx = ns.topk(n_near, dim=1).indices
        u_g = torch.rand(vc.shape, device=device, generator=gen)
        gs = torch.where(vc, u_g + 1.0, u_g - 10.0)
        gs.scatter_(1, o_idx, -100.0)
        gs.scatter_(1, n_idx, -100.0)
        qi = torch.cat((o_idx, n_idx, gs.topk(n_glob, dim=1).indices), dim=1)
    else:
        near_c = vc & (d_ee <= 0.20)
        n_glob = max(1, num_queries // 4)
        n_near = num_queries - n_glob
        u_n = torch.rand(vc.shape, device=device, generator=gen)
        ns = torch.where(
            near_c,
            u_n + 2.0,
            torch.where(vc, 1.0 - d_ee.clamp_max(2.0) * 0.25 + 0.1 * u_n, u_n - 10.0),
        )
        n_idx = ns.topk(n_near, dim=1).indices
        u_g = torch.rand(vc.shape, device=device, generator=gen)
        gs = torch.where(vc, u_g + 1.0, u_g - 10.0)
        gs.scatter_(1, n_idx, -100.0)
        qi = torch.cat((n_idx, gs.topk(n_glob, dim=1).indices), dim=1)
    q3 = qi.unsqueeze(-1).expand(-1, -1, 3)

    pose_loc = torch.cat(
        (
            _rot_z_vec(pose_w[:, :3] - orig, -ee_yaw),
            _rot_z_quat_wxyz(pose_w[:, 3:7], -ee_yaw),
        ),
        dim=-1,
    )
    ee_h_loc = _rot_z_vec(ee_h - orig[:, None, None, :], -ee_yaw)
    ee_ch_loc = _rot_z_vec(ee_ch - orig[:, None, None, :], -ee_yaw)
    ee_n0 = _rot_z_vec(
        torch.from_numpy(hist_frames[-1]["ee_nrm"]).unsqueeze(0).to(device), -ee_yaw
    )
    ee_r0 = torch.from_numpy(hist_frames[-1]["ee_rad"]).unsqueeze(0).to(device)
    ee_v0 = torch.ones(ee_r0.shape, device=device, dtype=torch.bool)

    hor = goal_disp_w.shape[0]
    g_mask = torch.zeros((1, hor), device=device, dtype=torch.float32)
    g_mask[0, -1] = 1.0

    batch: dict[str, torch.Tensor] = {
        "voxel_pos": vp,
        "voxel_feat": vf,
        "voxel_valid": vv,
        "coarse_grid": cg,
        "query_pts": _rot_z_vec(pc.gather(1, q3) - orig[:, None, :], -ee_yaw),
        "query_normals": _rot_z_vec(nc.gather(1, q3), -ee_yaw),
        "query_valid": vc.gather(1, qi),
        "ee_pose_cur_loc": pose_loc,
        "grip_cur": torch.tensor(
            [[hist_frames[-1]["grip"]]], device=device, dtype=torch.float32
        ),
        "ee_pts_obs_hist": ee_h_loc,
        "ee_pts_cmd_hist": ee_ch_loc,
        "ee_pts_obs": ee_h_loc[:, -1],
        "ee_normals_obs": ee_n0,
        "ee_radii_obs": ee_r0,
        "ee_valid_obs": ee_v0,
        "anchor_loc": _rot_z_vec(
            torch.from_numpy(anchor_w.astype(np.float32)).unsqueeze(0).to(device)
            - orig,
            -ee_yaw,
        ),
        "goal_disp": _rot_z_vec(
            torch.from_numpy(goal_disp_w.astype(np.float32)).unsqueeze(0).to(device),
            -ee_yaw,
        ),
        "goal_mask": g_mask,
        "dt_s": torch.tensor([DT_S], device=device, dtype=torch.float32),
    }
    if stage1 is not None:
        with torch.amp.autocast(
            device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            sm = stage1.encode_scene(batch)
            hq = stage1.decoder.encode_base_queries(
                sm,
                batch["query_pts"],
                batch["query_normals"],
                batch["query_valid"],
                batch["ee_pts_obs"],
                ee_n0,
                ee_r0,
                ee_v0,
            )
        batch["h_q"] = hq
        batch["global_latent"] = sm["global_latent"]
    return batch


def _estimate_obj_from_depth(
    frame: dict[str, np.ndarray],
    prev_obj_w: np.ndarray,
    deg: str,
    device: torch.device,
    seed: int,
    *,
    radius_m: float = 0.065,
    min_z_m: float = 0.008,
) -> np.ndarray:
    """Zero-Oracle 3D foreground centroid tracker from live degraded depth (binary mask only)."""
    gen = torch.Generator(device=device).manual_seed((seed + 17) & 0x7FFFFFFF)
    depth_m = (
        torch.from_numpy(frame["depth"])
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        * DEPTH_SCALE_M
    )
    seg = (
        torch.from_numpy(frame["seg"])
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device=device, dtype=torch.long)
    )
    cam_k = torch.from_numpy(frame["cam_k"]).unsqueeze(0).to(device)
    c2w = torch.from_numpy(frame["c2w"]).unsqueeze(0).unsqueeze(0).to(device)
    pts_w, vd = unproject_depth_batch(
        apply_depth_degradation(depth_m, deg, generator=gen), cam_k, c2w
    )
    pts = pts_w.reshape(-1, 3)
    mask = (vd & (seg != SEG_AGENT)).reshape(-1) & (pts[:, 2] > float(min_z_m))
    prev_t = torch.from_numpy(prev_obj_w.astype(np.float32)).to(device)
    near = mask & ((pts - prev_t[None, :]).norm(dim=-1) <= float(radius_m))
    if int(near.sum().item()) >= 8:
        return pts[near].mean(dim=0).detach().cpu().numpy().astype(np.float64)
    return prev_obj_w


@torch.inference_mode()
def select_best_candidate_stage1(
    policy: Stage2ActionPolicy,
    batch: dict[str, torch.Tensor],
    stage1: Stage1Dynamics | None,
    adapter: ExecutionAdapter | None,
    *,
    rerank_k: int,
    generator: torch.Generator,
    rerank_mode: str = "stage1",
    actuator_mode: str = "adapter_2a",
    is_subgoal: bool = False,
    scramble_hq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sample K natural CFM candidates from policy and select via Stage 1 or null control."""
    valid_rerank = ("stage1", "random", "permute_scores", "scramble_hq")
    if rerank_mode not in valid_rerank:
        raise ValueError(
            f"Unsupported rerank_mode={rerank_mode!r}; expected {valid_rerank}"
        )
    dev = batch["anchor_loc"].device
    k_n = int(rerank_k)
    with torch.amp.autocast(
        dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
    ):
        a_cands = policy.sample(
            batch, nfe=8, num_samples=k_n, generator=generator
        ).float()  # [K, H, 10]

    end_pos = a_cands[:, :, :3].sum(dim=1)  # [K, 3]
    cand_std_mm = float(end_pos.std(dim=0, correction=0).norm().item() * 1000.0)
    qp = batch["query_pts"].float()
    qv = batch["query_valid"].bool()
    anc = batch["anchor_loc"].float()
    n_obj_q = float(
        (
            qv[0]
            & (qp[0, :, 2] > policy.config.patch_min_z_m)
            & ((qp[0] - anc[0]).norm(dim=-1) <= policy.config.goal_anchor_radius_m)
        )
        .sum()
        .item()
    )
    if rerank_mode == "random":
        # True RNG-matched K-sample null control (always picks candidate 0).
        return a_cands[0].cpu(), {
            "cand_std_mm": cand_std_mm,
            "chosen_diff_mm": 0.0,
            "score_spread_mm": 0.0,
            "n_obj_q": n_obj_q,
        }
    if stage1 is None:
        raise ValueError(f"rerank_mode={rerank_mode!r} requires loaded Stage 1")

    b_k = {
        key: val.expand(k_n, *([-1] * (val.ndim - 1)))
        for key, val in batch.items()
        if isinstance(val, torch.Tensor)
    }
    pose_c = b_k["ee_pose_cur_loc"].float()
    b_fk, b_nrm, b_rad = ee_local_delta_pose6d_to_boundary(
        pose_c[:, :3],
        quat_wxyz_to_rotmat_torch(pose_c[:, 3:7]),
        b_k["grip_cur"].float().squeeze(-1),
        a_cands,
        ee_mode=policy.config.ee_mode,
        grip_mode="width",
        max_open=policy.config.grip_scale_m,
    )
    if actuator_mode == "adapter_2a":
        if adapter is None:
            raise ValueError("actuator_mode='adapter_2a' requires a loaded adapter")
        b_exec = adapter(
            b_k["ee_pts_obs_hist"],
            b_k["ee_pts_cmd_hist"],
            b_fk,
            b_k["voxel_pos"],
            b_k["voxel_valid"],
        )
    elif actuator_mode == "tracked_fk":
        b_exec = online_tracked_fk(
            batch["ee_pts_obs_hist"].float(),
            batch["ee_pts_cmd_hist"].float(),
            b_fk.unsqueeze(0),
        )[0]
    elif actuator_mode == "fk_diff":
        b_exec = b_fk
    else:
        raise ValueError(
            f"Unsupported actuator_mode={actuator_mode!r}; expected ('adapter_2a', 'tracked_fk', 'fk_diff')"
        )
    b_val = torch.ones(b_rad.shape, device=dev, dtype=torch.bool)
    if rerank_mode == "scramble_hq":
        if scramble_hq is None:
            raise ValueError("rerank_mode='scramble_hq' requires scramble_hq")
        hq_src = scramble_hq.to(device=dev, dtype=batch["h_q"].dtype)
    else:
        hq_src = batch["h_q"]
    with torch.amp.autocast(
        dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
    ):
        pred_disp = stage1.decoder.readout_horizon(
            hq_src.expand(k_n, -1, -1),
            b_k["query_pts"],
            b_k["query_valid"],
            b_k["ee_pts_obs"],
            b_k["ee_normals_obs"],
            b_k["ee_radii_obs"],
            b_k["ee_valid_obs"],
            b_exec,
            b_nrm,
            b_rad,
            b_val,
            b_k["dt_s"],
        ).float()  # [K, Q, H, 3]

    wq = soft_patch_weights(
        qp,
        qv,
        anc,
        radius_m=policy.config.goal_anchor_radius_m,
        min_z_m=policy.config.patch_min_z_m,
    )
    p_end = torch.einsum("q,kqd->kd", wq[0], pred_disp[:, :, -1])  # [K, 3]
    g_end = batch["goal_disp"][0, -1].float()  # [3]
    g_mag = g_end.norm().clamp_min(1e-4)
    u_g = g_end / g_mag
    proj = (p_end * u_g[None]).sum(dim=-1)
    perp = (p_end - proj[:, None] * u_g[None]).norm(dim=-1)
    # No hard overshoot sign-inversion on intermediate subgoals; gentle brake near final goal.
    if is_subgoal:
        r_goal = proj.clamp_max(g_mag * 1.5) - 1.2 * perp
    else:
        r_goal = (
            proj.clamp_max(g_mag) - 1.2 * perp - 0.5 * (proj - g_mag).clamp_min(0.0)
        )
    r_feas = -2.0 * F.relu(policy.config.table_z_floor_m - b_exec[..., 2]).mean(
        dim=(1, 2)
    )
    scores = r_goal + r_feas
    if rerank_mode == "permute_scores":
        best_i = int(
            torch.randint(0, k_n, (1,), device=dev, generator=generator).item()
        )
    else:
        best_i = int(scores.argmax().item())

    chosen_diff_mm = float((end_pos[best_i] - end_pos[0]).norm().item() * 1000.0)
    score_spread_mm = float((scores.max() - scores.min()).item() * 1000.0)
    return a_cands[best_i].cpu(), {
        "cand_std_mm": cand_std_mm,
        "chosen_diff_mm": chosen_diff_mm,
        "score_spread_mm": score_spread_mm,
        "n_obj_q": n_obj_q,
    }


def eval_closed_loop_task(
    policy: Stage2ActionPolicy,
    stage1: Stage1Dynamics | None,
    cfg1: Stage1Config,
    *,
    task: str,
    n_episodes: int,
    deg: str,
    device: torch.device,
    adapter: ExecutionAdapter | None = None,
    rerank_k: int = 1,
    rerank_mode: str = "stage1",
    actuator_mode: str = "adapter_2a",
    exec_steps: int = 4,
    max_cycles: int = 16,
    seed_offset: int = 5000,
) -> dict[str, Any]:
    """Run zero-shot closed-loop SAPIEN PhysX 5 evaluation (PushCube-v1 or StackCube-v1 lift)."""
    ms._ensure_robot_registered(ROBOT_UID)
    from mani_skill.utils import sapien_utils

    base_pose = sapien_utils.look_at(eye=[0.30, 0.30, 0.42], target=[0.0, 0.0, 0.05])
    sensor_cfg = {
        "base_camera": {
            "width": IMG_W,
            "height": IMG_H,
            "pose": base_pose,
            "fov": math.radians(45.0),
        },
        "hand_camera": {"width": IMG_W, "height": IMG_H},
    }
    env = gym.make(
        task,
        obs_mode="depth+segmentation",
        control_mode="pd_ee_pose",
        reward_mode="none",
        sim_backend="cpu",
        robot_uids=ROBOT_UID,
        sensor_configs=sensor_cfg,
        sim_config=SimConfig(sim_freq=120, control_freq=15),
        num_envs=1,
        max_episode_steps=200,
    )
    eu = env.unwrapped
    qi = (
        torch.from_numpy(ms._reset_qpos_for_robot(ROBOT_UID)).unsqueeze(0).to(eu.device)
    )
    robot_segs = {int(lk.per_scene_id[0].item()) for lk in eu.agent.robot.links}
    base_cam, hand_cam = eu._sensors["base_camera"], eu._sensors["hand_camera"]

    succs, lifts, progs_mm, final_dists_mm, max_lifts_mm = [], [], [], [], []
    diag_acc: dict[str, list[float]] = {
        "cand_std_mm": [],
        "chosen_diff_mm": [],
        "score_spread_mm": [],
        "n_obj_q": [],
    }
    hor = policy.config.horizon
    use_rerank = int(rerank_k) > 1
    n_q_live = 192 if use_rerank else 64
    need_s1_rerank = use_rerank and rerank_mode != "random"
    scramble_hq_cur: torch.Tensor | None = None

    try:
        if use_rerank and rerank_mode == "scramble_hq":
            if stage1 is None:
                raise ValueError("scramble_hq requires loaded Stage 1 model")
            # Capture a real live SAPIEN scene from a disjoint seed for exact-norm mismatched h_q.
            env.reset(seed=seed_offset + 777)
            eu.agent.reset(qi)
            ms.settle_maniskill_env(env, settle_steps=10)
            eu.scene.update_render()
            d0, s0, k0, c0 = _capture_binary_depth(base_cam, robot_segs, 2.50)
            d1, s1, k1, c1 = _capture_binary_depth(hand_cam, robot_segs, 1.20)
            tp, ree, gwm, ep, en, er = _live_ee_state(env)
            f_scr = {
                "depth": np.stack((d0, d1), axis=0),
                "seg": np.stack((s0, s1), axis=0),
                "cam_k": np.stack((k0, k1), axis=0),
                "c2w": np.stack((c0, c1), axis=0),
                "ee_pts": ep,
                "ee_pts_cmd": ep,
                "ee_nrm": en,
                "ee_rad": er,
                "ee_pose": np.array([*tp, *_rot_to_quat_wxyz(ree)], dtype=np.float32),
                "grip": np.float32(gwm),
            }
            with torch.inference_mode():
                b_scr = _build_live_batch(
                    [f_scr] * cfg1.hist_len,
                    np.zeros(3, dtype=np.float64),
                    np.zeros((hor, 3), dtype=np.float32),
                    cfg1,
                    stage1,
                    device,
                    deg,
                    n_q_live,
                    seed_offset + 777,
                )
                scramble_hq_cur = b_scr["h_q"].detach().clone()

        for epi in range(n_episodes):
            ep_seed = seed_offset + epi
            env.reset(seed=ep_seed)
            eu.agent.reset(qi)
            ms.settle_maniskill_env(env, settle_steps=10)
            actor = eu.obj if task == "PushCube-v1" else eu.cubeA
            p0 = actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
            if task == "PushCube-v1":
                tgt_w = (
                    eu.goal_region.pose.p[0].detach().cpu().numpy().astype(np.float64)
                )
                tgt_w[2] = p0[2]
                d_xy = tgt_w[:2] - p0[:2]
                u_xy = d_xy / max(float(np.linalg.norm(d_xy)), 1e-6)
                stage_p = np.array(
                    [p0[0] - u_xy[0] * 0.065, p0[1] - u_xy[1] * 0.065, 0.045]
                )
                init_grip = 1.0
            else:
                tgt_b = eu.cubeB.pose.p[0].detach().cpu().numpy().astype(np.float64)
                tgt_w = np.array([tgt_b[0], tgt_b[1], 0.095], dtype=np.float64)
                # Above top face of 40 mm cube (tip bottom ~40.1 mm, no pre-straddling cheat).
                stage_p = np.array([p0[0], p0[1], 0.045], dtype=np.float64)
                init_grip = 0.0

            # Approach to canonical staging neighborhood (6-9 cm from object, matching eval protocol).
            om = getattr(eu, "_obs_mode", "depth+segmentation")
            eu._obs_mode = "none"
            pc, rc_0, _, _, rpw, rrw = ms._get_ms_state(env)
            for s in range(12):
                p_st = pc + (stage_p - pc) * ((s + 1) / 12.0)
                env.step(ms._world_pose_to_ms_action(p_st, rc_0, init_grip, rpw, rrw))
            for _ in range(3):
                env.step(
                    ms._world_pose_to_ms_action(stage_p, rc_0, init_grip, rpw, rrw)
                )
            eu._obs_mode = om
            eu.scene.update_render()

            def _capture_frame(
                ee_cmd_pts: np.ndarray | None = None,
            ) -> dict[str, np.ndarray]:
                d0, s0, k0, c0 = _capture_binary_depth(base_cam, robot_segs, 2.50)
                d1, s1, k1, c1 = _capture_binary_depth(hand_cam, robot_segs, 1.20)
                tip_p, r_ee, gw_m, ee_pts, ee_n, ee_r = _live_ee_state(env)
                qo = _rot_to_quat_wxyz(r_ee)
                return {
                    "depth": np.stack((d0, d1), axis=0),
                    "seg": np.stack((s0, s1), axis=0),
                    "cam_k": np.stack((k0, k1), axis=0),
                    "c2w": np.stack((c0, c1), axis=0),
                    "ee_pts": ee_pts,
                    "ee_pts_cmd": ee_cmd_pts if ee_cmd_pts is not None else ee_pts,
                    "ee_nrm": ee_n,
                    "ee_rad": ee_r,
                    "ee_pose": np.array([*tip_p, *qo], dtype=np.float32),
                    "grip": np.float32(gw_m),
                }

            f0 = _capture_frame()
            hist: deque[dict[str, np.ndarray]] = deque(
                [f0] * cfg1.hist_len, maxlen=cfg1.hist_len
            )
            init_dist = float(
                np.linalg.norm(
                    (tgt_w - p0)[:2] if task == "PushCube-v1" else (tgt_w - p0)
                )
            )
            max_lift = 0.0
            with torch.inference_mode():
                est_obj = _estimate_obj_from_depth(
                    f0, p0.copy(), deg, device, ep_seed * 100
                )
            gen_act = torch.Generator(device=device).manual_seed(ep_seed * 31)

            ep_first_hq: torch.Tensor | None = None
            for cyc in range(max_cycles):
                if task == "PushCube-v1":
                    rem = tgt_w - est_obj
                    rem[2] = 0.0
                else:
                    rem = (
                        np.array([0.0, 0.0, 0.09], dtype=np.float64)
                        if est_obj[2] < 0.075
                        else (tgt_w - est_obj)
                    )
                rmag = float(np.linalg.norm(rem))
                step_goal = rem * min(1.0, 0.10 / max(rmag, 1e-6))
                g_disp = np.zeros((hor, 3), dtype=np.float32)
                g_disp[-1] = step_goal.astype(np.float32)

                with torch.inference_mode():
                    batch = _build_live_batch(
                        list(hist),
                        est_obj,
                        g_disp,
                        cfg1,
                        stage1
                        if (need_s1_rerank or policy.config.arm != "B0")
                        else None,
                        device,
                        deg,
                        n_q_live,
                        ep_seed * 100 + cyc,
                        anchor_focus=use_rerank,
                    )
                    if use_rerank:
                        if need_s1_rerank and ep_first_hq is None:
                            ep_first_hq = batch["h_q"].detach().clone()
                        a_chunk, d_info = select_best_candidate_stage1(
                            policy,
                            batch,
                            stage1 if need_s1_rerank else None,
                            adapter,
                            rerank_k=rerank_k,
                            generator=gen_act,
                            rerank_mode=rerank_mode,
                            actuator_mode=actuator_mode,
                            is_subgoal=(rmag > 0.105),
                            scramble_hq=scramble_hq_cur
                            if rerank_mode == "scramble_hq"
                            else None,
                        )
                        for dk, dv in d_info.items():
                            diag_acc[dk].append(dv)
                    else:
                        with torch.amp.autocast(
                            device.type,
                            dtype=torch.bfloat16,
                            enabled=(device.type == "cuda"),
                        ):
                            a_chunk = (
                                policy.sample(batch, nfe=8, generator=gen_act)[0]
                                .float()
                                .cpu()
                            )

                tip_p, r_ee, _, _, _, _ = _live_ee_state(env)
                p_cur_t = torch.from_numpy(tip_p.astype(np.float32))
                r_cur_t = torch.from_numpy(r_ee.astype(np.float32))
                for k in range(min(exec_steps, hor)):
                    p_cur_t = p_cur_t + r_cur_t @ a_chunk[k, :3]
                    r_cur_t = r_cur_t @ rot6d_to_rotmat_torch(a_chunk[k, 3:9])
                    g_w_cmd = float(np.clip(a_chunk[k, 9].item(), 0.0, MAX_GRIP_OPEN_M))
                    g_c, z_pad = _aperture_to_robotiq_closedness(g_w_cmd)
                    r_tcp = r_cur_t.numpy().astype(np.float64) @ _TCP_TO_EE_ROT
                    p_tcp = p_cur_t.numpy().astype(np.float64) - r_tcp[:, 2] * (
                        z_pad + ROBOTIQ_PAD_TIP_OFFSET_M
                    )
                    p_tcp[2] = max(p_tcp[2], 0.018)
                    # Log exact clamped EE boundary sent to the controller.
                    p_ee_clamped = p_tcp + r_tcp[:, 2] * (
                        z_pad + ROBOTIQ_PAD_TIP_OFFSET_M
                    )
                    ee_cmd_k, _, _ = ee_surface_from_pose(
                        p_ee_clamped,
                        _rot_to_quat_wxyz(r_cur_t.numpy().astype(np.float64)),
                        g_w_cmd,
                        ee_mode=EE_MODE_PARALLEL_JAW,
                    )
                    env.step(ms._world_pose_to_ms_action(p_tcp, r_tcp, g_c, rpw, rrw))
                    eu.scene.update_render()
                    hist.append(_capture_frame(ee_cmd_pts=ee_cmd_k.astype(np.float32)))

                # Ground-truth metric tracking only (never fed to policy); update depth tracker post-step.
                gt_obj = actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
                max_lift = max(max_lift, float(gt_obj[2] - p0[2]))
                with torch.inference_mode():
                    est_obj = _estimate_obj_from_depth(
                        hist[-1], est_obj, deg, device, ep_seed * 100 + cyc + 1
                    )
                if (
                    task == "PushCube-v1"
                    and float(np.linalg.norm(est_obj[:2] - tgt_w[:2])) < 0.055
                ):
                    break
                if (
                    task != "PushCube-v1"
                    and est_obj[2] > 0.065
                    and float(np.linalg.norm(est_obj[:2] - tgt_w[:2])) < 0.060
                ):
                    break

            fin_obj = actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
            fin_dist = float(
                np.linalg.norm(
                    (fin_obj - tgt_w)[:2]
                    if task == "PushCube-v1"
                    else (fin_obj - tgt_w)
                )
            )
            prog = float((init_dist - fin_dist) * 1000.0)
            lift_ok = float(max_lift >= 0.035)
            succ = (
                float(fin_dist < 0.060)
                if task == "PushCube-v1"
                else float(max_lift >= 0.035 and fin_dist < 0.080)
            )
            succs.append(succ)
            lifts.append(lift_ok)
            progs_mm.append(prog)
            final_dists_mm.append(fin_dist * 1000.0)
            max_lifts_mm.append(max_lift * 1000.0)
            if use_rerank and rerank_mode == "scramble_hq" and ep_first_hq is not None:
                scramble_hq_cur = ep_first_hq
    finally:
        env.close()

    res_out: dict[str, Any] = {
        "task": task,
        "degradation": deg,
        "n_episodes": n_episodes,
        "seed_offset": seed_offset,
        "rerank_k": int(rerank_k),
        "rerank_mode": rerank_mode,
        "actuator_mode": actuator_mode,
        "success_rate": round(float(np.mean(succs)), 4),
        "success_ci95": _boot_ci(succs),
        "lift_rate": round(float(np.mean(lifts)), 4),
        "lift_ci95": _boot_ci(lifts),
        "mean_progress_mm": round(float(np.mean(progs_mm)), 2),
        "mean_final_dist_mm": round(float(np.mean(final_dists_mm)), 2),
        "mean_max_lift_mm": round(float(np.mean(max_lifts_mm)), 2),
        "ep_success": [int(x) for x in succs],
        "ep_lift": [int(x) for x in lifts],
        "ep_final_dist_mm": [round(float(x), 1) for x in final_dists_mm],
    }
    if use_rerank and diag_acc["cand_std_mm"]:
        res_out["rerank_diag"] = {
            k: round(float(np.mean(v)), 2) for k, v in diag_acc.items()
        }
    return res_out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Zero-shot SAPIEN PhysX 5 closed-loop Stage 2 evaluator."
    )
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--policy-ckpt", type=Path, default=None)
    ap.add_argument("--adapter-ckpt", type=Path, default=None)
    ap.add_argument("--sapien-eval-dir", type=Path, default=None)
    ap.add_argument("--tasks", type=str, default="PushCube-v1,StackCube-v1")
    ap.add_argument("--degradation-mode", type=str, default="clean")
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=5000)
    ap.add_argument("--rerank-k", type=int, default=1)
    ap.add_argument(
        "--rerank-mode",
        choices=("stage1", "random", "permute_scores", "scramble_hq"),
        default="stage1",
    )
    ap.add_argument(
        "--actuator-mode",
        choices=("adapter_2a", "tracked_fk", "fk_diff"),
        default="adapter_2a",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck1 = torch.load(args.stage1_ckpt.resolve(), map_location="cpu", weights_only=False)
    cfg1 = Stage1Config.from_dict(ck1["config"])
    out: dict[str, Any] = {
        "stage1_ckpt": str(args.stage1_ckpt),
        "policy_ckpt": str(args.policy_ckpt) if args.policy_ckpt else None,
        "adapter_ckpt": str(args.adapter_ckpt) if args.adapter_ckpt else None,
        "rerank_k": int(args.rerank_k),
        "rerank_mode": args.rerank_mode,
        "actuator_mode": args.actuator_mode,
        "degradation_mode": args.degradation_mode,
    }
    t0 = time.perf_counter()

    ad: ExecutionAdapter | None = None
    if args.adapter_ckpt is not None:
        a_ck = torch.load(
            args.adapter_ckpt.resolve(), map_location="cpu", weights_only=False
        )
        ad = ExecutionAdapter(hist_len=a_ck["hist_len"], dim=a_ck["dim"]).to(dev).eval()
        ad.load_state_dict(a_ck["state_dict"], strict=True)
        if args.sapien_eval_dir is not None:
            out["adapter_2a_sapien_zero_shot"] = eval_adapter_zero_shot_sapien(
                ad, args.sapien_eval_dir, cfg1, dev
            )
            print(
                f"[eval_stage2_cl] 2A zero-shot SAPIEN: {out['adapter_2a_sapien_zero_shot']}",
                flush=True,
            )

    if args.policy_ckpt is not None:
        ck2 = torch.load(
            args.policy_ckpt.resolve(), map_location="cpu", weights_only=False
        )
        cfg2 = Stage2Config.from_dict(ck2["config"])
        policy = Stage2ActionPolicy(cfg2).to(dev).eval()
        policy.load_state_dict(ck2["ema_state_dict"], strict=True)
        stage1 = None
        if cfg2.arm != "B0" or (
            int(args.rerank_k) > 1 and args.rerank_mode != "random"
        ):
            stage1 = Stage1Dynamics(cfg1).to(dev).eval()
            stage1.load_state_dict(
                ck1.get("ema_state_dict") or ck1["model"], strict=True
            )
        out["arm"] = cfg2.arm
        out["arch"] = cfg2.arch
        out["tasks"] = {}
        for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            res = eval_closed_loop_task(
                policy,
                stage1,
                cfg1,
                task=task,
                n_episodes=args.n_episodes,
                deg=args.degradation_mode,
                device=dev,
                adapter=ad,
                rerank_k=args.rerank_k,
                rerank_mode=args.rerank_mode,
                actuator_mode=args.actuator_mode,
                seed_offset=args.seed_offset,
            )
            out["tasks"][task] = res
            print(
                f"[eval_stage2_cl] {cfg2.arm}/{cfg2.arch} {task} ({args.degradation_mode}): {res}",
                flush=True,
            )

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
