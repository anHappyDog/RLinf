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

"""10-invariant 'Last-Batch Bug Firewall' unit test suite for Stage 1 V3."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rlinf.models.embodiment.dynamics3d.v2 import dataset_v2
from rlinf.models.embodiment.dynamics3d.v2.dataset_v2 import (
    Stage1V2Dataset,
    _build_m1_voxel_and_coarse,
    _compute_scene_origin_gpu,
    _rotate_z,
    collate_stage1_v2,
    prepare_gpu_batch,
    strip_supervision_keys,
)
from rlinf.models.embodiment.dynamics3d.v2.gpu_ops import (
    morton3d_sort_voxels,
    projective_voxel_visibility_gpu,
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (
    MotionSlotHead,
    Stage1V2Config,
    Stage1V2Dynamics,
    sample_correlated_noise,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import (
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    DEPTH_SCALE_M,
    NUM_EE_PTS,
    SEG_IGNORE,
    SEG_OBJ_START,
    SEG_STATIC,
)


def _device() -> torch.device:
    """Use GPU 1 when multi-GPU is visible so foreign GPU 0 workloads stay untouched."""
    if torch.cuda.is_available():
        return torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    return torch.device("cpu")


def _small_cfg(**overrides: Any) -> Stage1V2Config:
    defaults: dict[str, Any] = {
        "encoder_type": "m1_sparse_voxel",
        "objective": "det",
        "dim": 96,
        "heads": 4,
        "enc_layers": 2,
        "dec_layers": 2,
        "boundary_layers": 1,
        "mlp_ratio": 2.0,
        "horizon": 4,
        "hist_len": 4,
        "window_size": 16,
        "max_fine_voxels": 64,
        "coarse_grid_size": 16,
        "coarse_base_channels": 16,
        "coarse_out_dim": 24,
        "num_motion_slots": 4,
        "cmd_dropout_prob": 0.0,
        "gt_boundary_mix_prob": 0.0,
    }
    defaults.update(overrides)
    return Stage1V2Config(**defaults)


def _lookat_c2w(eye: list[float], target: list[float]) -> np.ndarray:
    pos = np.asarray(eye, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos
    return mat


def _make_cam_k(h: int, w: int, fx: float = 160.0) -> np.ndarray:
    return np.array(
        [[fx, 0.0, 0.5 * (w - 1)], [0.0, fx, 0.5 * (h - 1)], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _render_analytic_scene(
    h: int,
    w: int,
    cam_k: np.ndarray,
    c2w_v: np.ndarray,
    *,
    boxes: list[tuple[float, float, float, float, float, int]],
    table_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render exact analytic tabletop + flat-topped boxes across ``V`` cameras."""
    n_v = c2w_v.shape[0]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dirs_c = np.stack(
        [
            (u - cam_k[0, 2]) / cam_k[0, 0],
            (v - cam_k[1, 2]) / cam_k[1, 1],
            np.ones_like(u),
        ],
        axis=-1,
    )
    depth = np.zeros((n_v, h, w), dtype=np.uint16)
    seg = np.full((n_v, h, w), SEG_STATIC, dtype=np.uint8)
    for vi in range(n_v):
        rot = c2w_v[vi, :3, :3]
        orig = c2w_v[vi, :3, 3]
        dirs_w = dirs_c @ rot.T
        dz = np.where(dirs_w[..., 2] < -1e-4, dirs_w[..., 2], -1e-4)
        t_tbl = (table_z - orig[2]) / dz
        z_img = np.where(
            (dirs_w[..., 2] < -1e-4) & (t_tbl > 0.08) & (t_tbl < 2.2), t_tbl, 0.0
        )
        seg_v = np.full((h, w), SEG_STATIC, dtype=np.uint8)
        for cx, cy, hx, hy, top_z, seg_val in boxes:
            t_top = (top_z - orig[2]) / dz
            p_top = orig[None, None, :] + dirs_w * t_top[..., None]
            hit = (
                (dirs_w[..., 2] < -1e-4)
                & (t_top > 0.08)
                & (t_top < 2.2)
                & (np.abs(p_top[..., 0] - cx) <= hx)
                & (np.abs(p_top[..., 1] - cy) <= hy)
                & ((z_img == 0.0) | (t_top < z_img))
            )
            z_img = np.where(hit, t_top, z_img)
            seg_v = np.where(hit, seg_val, seg_v)
        depth[vi] = np.clip(np.round(z_img / DEPTH_SCALE_M), 0, 65535).astype(np.uint16)
        seg[vi] = seg_v
    return depth, seg


def _make_raw_sample(
    *,
    n_v: int = 3,
    win_l: int = 4,
    hor: int = 4,
    h: int = 72,
    w: int = 96,
    cond_mode: int = COND_INTERVENTIONAL,
    is_real_obs: bool = False,
    dt_s: float = 0.066,
    world_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    boxes: list[tuple[float, float, float, float, float, int]] | None = None,
) -> dict[str, Any]:
    """Construct a single Stage1V2Dataset-compatible raw window dict."""
    sx, sy, sz = world_shift
    target = [0.45 + sx, 0.0 + sy, 0.03 + sz]
    eyes = [
        [0.95 + sx, 0.00 + sy, 0.50 + sz],
        [0.45 + sx, 0.52 + sy, 0.48 + sz],
        [0.45 + sx, -0.52 + sy, 0.48 + sz],
    ][:n_v]
    cam_k = _make_cam_k(h, w, fx=150.0)
    c2w_v = np.stack([_lookat_c2w(e, target) for e in eyes], axis=0)
    if boxes is None:
        boxes = [(0.45 + sx, 0.0 + sy, 0.04, 0.04, 0.06 + sz, SEG_OBJ_START)]
    d_v, s_v = _render_analytic_scene(h, w, cam_k, c2w_v, boxes=boxes, table_z=sz)

    depth_hist = np.broadcast_to(d_v[None], (win_l, n_v, h, w)).copy()
    seg_hist = np.broadcast_to(s_v[None], (win_l, n_v, h, w)).copy()
    cam_k_v = np.broadcast_to(cam_k[None], (n_v, 3, 3)).copy()
    c2w_hist = np.broadcast_to(c2w_v[None], (win_l, n_v, 4, 4)).copy()

    body_t = np.array(
        [[0.45 + sx, 0.0 + sy, 0.03 + sz, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    body_prev = body_t.copy()
    body_prev[0, 0] -= 0.01
    body_fut = np.broadcast_to(body_t[None], (hor, 1, 7)).copy()
    for hi in range(hor):
        body_fut[hi, 0, 0] += 0.015 * (hi + 1)

    offs = np.linspace(-0.02, 0.02, NUM_EE_PTS, dtype=np.float32)
    ee_base = np.stack(
        [
            np.full(NUM_EE_PTS, 0.45 + sx, dtype=np.float32) + offs,
            np.full(NUM_EE_PTS, 0.00 + sy, dtype=np.float32),
            np.full(NUM_EE_PTS, 0.08 + sz, dtype=np.float32),
        ],
        axis=-1,
    )
    ee_shift_h = np.linspace(-0.03, 0.0, win_l, dtype=np.float32)[:, None, None]
    ee_pts_hist = ee_base[None] + ee_shift_h
    ee_pts_cmd_hist = ee_pts_hist + 0.002
    ee_shift_f = np.linspace(0.01, 0.04, hor, dtype=np.float32)[:, None, None]
    ee_pts_cmd_fut = ee_pts_hist[-1:] + ee_shift_f
    ee_pts_obs_fut = ee_pts_cmd_fut - 0.003 * (ee_shift_f / 0.04)
    ee_nrm_h = np.zeros((win_l, NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm_h[..., 2] = -1.0
    ee_nrm_f = np.zeros((hor, NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm_f[..., 2] = -1.0
    ee_val_flag = cond_mode != COND_PASSIVE
    ee_val_h = np.full((win_l, NUM_EE_PTS), ee_val_flag, dtype=bool)
    ee_val_f = np.full((hor, NUM_EE_PTS), ee_val_flag, dtype=bool)

    return {
        "depth_hist": depth_hist,
        "seg_hist": seg_hist,
        "cam_K": cam_k_v,
        "cam2world_hist": c2w_hist,
        "body_poses_t": body_t,
        "body_poses_prev": body_prev,
        "body_poses_fut": body_fut,
        "has_prev": np.bool_(True),
        "ee_pts_hist": ee_pts_hist,
        "ee_normals_hist": ee_nrm_h,
        "ee_radii_hist": np.full((win_l, NUM_EE_PTS), 0.008, dtype=np.float32),
        "ee_valid_hist": ee_val_h,
        "ee_pts_cmd_hist": ee_pts_cmd_hist,
        "ee_pts_cmd_future": ee_pts_cmd_fut,
        "ee_normals_cmd_future": ee_nrm_f,
        "ee_radii_cmd_future": np.full((hor, NUM_EE_PTS), 0.008, dtype=np.float32),
        "ee_valid_cmd_future": ee_val_f,
        "ee_pts_obs_future": ee_pts_obs_fut,
        "ee_normals_obs_future": ee_nrm_f,
        "ee_radii_obs_future": np.full((hor, NUM_EE_PTS), 0.008, dtype=np.float32),
        "ee_valid_obs_future": ee_val_f,
        "cond_mode": np.int64(cond_mode),
        "episode_id": np.int64(0),
        "timestep": np.int64(4),
        "hidden_locked": np.bool_(False),
        "contact_flag": np.bool_(True),
        "t_contact": np.float32(3.0),
        "interaction_type": np.int64(1),
        "submode": "push",
        "pair_id": np.int64(-1),
        "pair_kind": "",
        "pair_arm": np.int64(-1),
        "dt_s": np.float32(dt_s),
        "is_real_obs": np.bool_(is_real_obs),
    }


def _make_model_batch(
    bsz: int = 2,
    *,
    device: torch.device,
    cond_modes: list[int] | None = None,
    n_query: int = 24,
    horizon: int = 4,
    hist_len: int = 4,
    max_voxels: int = 64,
    coarse_grid_size: int = 16,
    fine_in_dim: int | None = None,
    dt_s: float = 0.066,
    seed: int = 42,
) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    f_dim = (
        Stage1V2Config(hist_len=hist_len).fine_in_dim
        if fine_in_dim is None
        else int(fine_in_dim)
    )
    vox_c = (
        torch.rand((bsz, max_voxels, 3), device=device, generator=gen) - 0.5
    ) * 0.36
    vox_f = torch.randn((bsz, max_voxels, f_dim), device=device, generator=gen) * 0.1
    vox_v = torch.ones((bsz, max_voxels), device=device, dtype=torch.bool)
    vox_v[:, -4:] = False
    coarse = torch.rand(
        (bsz, hist_len + 4, coarse_grid_size, coarse_grid_size, coarse_grid_size),
        device=device,
        generator=gen,
    )

    q_pts = (torch.rand((bsz, n_query, 3), device=device, generator=gen) - 0.5) * 0.30
    q_nrm = torch.randn((bsz, n_query, 3), device=device, generator=gen)
    q_nrm = q_nrm / q_nrm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    q_val = torch.ones((bsz, n_query), device=device, dtype=torch.bool)
    obj_id = torch.zeros((bsz, n_query), device=device, dtype=torch.long)
    obj_id[:, : n_query // 2] = 1
    steps = torch.arange(1, horizon + 1, device=device, dtype=torch.float32).view(
        1, 1, horizon, 1
    )
    disp = torch.zeros((bsz, n_query, horizon, 3), device=device)
    disp[:, : n_query // 2] = 0.012 * steps
    q_fut = q_pts[:, :, None, :] + disp
    q_vis_fut = torch.ones((bsz, n_query, horizon), device=device, dtype=torch.bool)

    ee_base = (
        torch.rand((bsz, 1, NUM_EE_PTS, 3), device=device, generator=gen) - 0.5
    ) * 0.06
    ee_shift_h = torch.linspace(-0.03, 0.0, hist_len, device=device).view(
        1, hist_len, 1, 1
    )
    ee_pts_hist = ee_base + ee_shift_h
    ee_pts_cmd_hist = ee_pts_hist + 0.002
    ee_nrm_h = torch.randn((bsz, hist_len, NUM_EE_PTS, 3), device=device, generator=gen)
    ee_nrm_h = ee_nrm_h / ee_nrm_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ee_rad_h = torch.full((bsz, hist_len, NUM_EE_PTS), 0.008, device=device)
    ee_val_h = torch.ones((bsz, hist_len, NUM_EE_PTS), device=device, dtype=torch.bool)

    ee_shift_f = torch.linspace(0.01, 0.04, horizon, device=device).view(
        1, horizon, 1, 1
    )
    ee_pts_cmd_fut = ee_pts_hist[:, -1:] + ee_shift_f
    ee_pts_obs_fut = ee_pts_cmd_fut - 0.005 * (ee_shift_f / 0.04)
    ee_nrm_f = ee_nrm_h[:, -1:].expand(bsz, horizon, NUM_EE_PTS, 3).clone()
    ee_rad_f = ee_rad_h[:, -1:].expand(bsz, horizon, NUM_EE_PTS).clone()
    ee_val_f = torch.ones((bsz, horizon, NUM_EE_PTS), device=device, dtype=torch.bool)

    if cond_modes is None:
        cond_modes = [COND_INTERVENTIONAL] * bsz
    return {
        "voxel_centers": vox_c,
        "voxel_feats": vox_f,
        "voxel_valid": vox_v,
        "coarse_grid": coarse,
        "query_pts": q_pts,
        "query_normals": q_nrm,
        "query_valid": q_val,
        "query_pts_future": q_fut,
        "query_valid_future": q_vis_fut,
        "query_vis_future": q_vis_fut,
        "query_obj_id": obj_id,
        "query_link_id": obj_id.clone(),
        "ee_pts_hist": ee_pts_hist,
        "ee_pts_cmd_hist": ee_pts_cmd_hist,
        "ee_normals_hist": ee_nrm_h,
        "ee_radii_hist": ee_rad_h,
        "ee_valid_hist": ee_val_h,
        "ee_pts_cmd_future": ee_pts_cmd_fut,
        "ee_normals_cmd_future": ee_nrm_f,
        "ee_radii_cmd_future": ee_rad_f,
        "ee_valid_cmd_future": ee_val_f,
        "ee_pts_obs_future": ee_pts_obs_fut,
        "ee_normals_obs_future": ee_nrm_f,
        "ee_radii_obs_future": ee_rad_f,
        "ee_valid_obs_future": ee_val_f,
        "cond_mode": torch.tensor(cond_modes, device=device, dtype=torch.long),
        "dt_s": torch.full((bsz,), dt_s, device=device, dtype=torch.float32),
        "is_real_obs": torch.zeros((bsz,), device=device, dtype=torch.bool),
    }


def _call_build_m1(
    pts_l: torch.Tensor,
    nrm_l: torch.Tensor,
    valid: torch.Tensor,
    depth_t: torch.Tensor,
    cam_k: torch.Tensor,
    cam2world_t: torch.Tensor,
    origin_w: torch.Tensor,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Call ``_build_m1_voxel_and_coarse`` with identity frame rotation across V2/V3 sigs."""
    bsz, dev = pts_l.shape[0], pts_l.device
    params = list(inspect.signature(_build_m1_voxel_and_coarse).parameters)
    rot_arg_name = params[7]
    if rot_arg_name == "rot_w2l":
        rot_arg = (
            torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, 3, 3)
        )
    else:
        rot_arg = torch.zeros((bsz,), device=dev, dtype=torch.float32)
    return _build_m1_voxel_and_coarse(
        pts_l, nrm_l, valid, depth_t, cam_k, cam2world_t, origin_w, rot_arg, **kwargs
    )


def _local_to_world(pts_l: torch.Tensor, gb: dict[str, Any]) -> torch.Tensor:
    origin_w = gb["frame_origin_w"]
    if "frame_rot_w2l" in gb:
        rot_w = torch.einsum("bqi,bij->bqj", pts_l.float(), gb["frame_rot_w2l"].float())
    else:
        rot_w = _rotate_z(pts_l.float(), -gb["frame_yaw"].float())
    return rot_w + origin_w[:, None, :].float()


def _max_cross_group_pearson_r(
    eps: torch.Tensor, group_a: slice, group_b: slice
) -> float:
    """Compute max absolute Pearson correlation across all (a, b, d) pairs at h=0 and h=-1."""
    max_r = 0.0
    for h_idx in (0, -1):
        xa = eps[:, group_a, h_idx, :].float()  # [N, Na, 3]
        xb = eps[:, group_b, h_idx, :].float()  # [N, Nb, 3]
        xa = xa - xa.mean(dim=0, keepdim=True)
        xb = xb - xb.mean(dim=0, keepdim=True)
        xa = xa / xa.std(dim=0, keepdim=True).clamp_min(1e-6)
        xb = xb / xb.std(dim=0, keepdim=True).clamp_min(1e-6)
        corr = torch.einsum("nad,nbd->abd", xa, xb) / float(eps.shape[0])
        max_r = max(max_r, float(corr.abs().max().item()))
    return max_r


# ---------------------------------------------------------------------------
# Invariant 1: Zero mode & saturation-witness leakage into QueryDynamicsDecoder
# ---------------------------------------------------------------------------
def test_decoder_zero_mode_and_sat_leakage() -> None:
    """Identical scene + B_future([t..t+H]) must yield exact 0.0 diff under mode/sat changes."""
    dev = _device()
    for objective in ("det", "cfm"):
        cfg = _small_cfg(objective=objective, oracle_mode="gt_future_boundary")
        model = Stage1V2Dynamics(cfg).to(dev).eval()
        batch_int = _make_model_batch(
            bsz=2, device=dev, cond_modes=[COND_INTERVENTIONAL, COND_INTERVENTIONAL]
        )
        batch_obs = dict(batch_int)
        batch_obs["cond_mode"] = torch.full_like(
            batch_int["cond_mode"], COND_OBSERVATIONAL
        )

        gen = torch.Generator(device=dev).manual_seed(7)
        x_t = (
            torch.randn((2, 24, cfg.horizon, 3), device=dev, generator=gen)
            if objective == "cfm"
            else None
        )
        t_cfm = torch.tensor([0.25, 0.70], device=dev) if objective == "cfm" else None

        with torch.no_grad():
            scene_mem = model.encode_scene(batch_int)
            out_int = model(batch_int, scene_mem=scene_mem, x_t=x_t, t_cfm=t_cfm)
            out_obs = model(batch_obs, scene_mem=scene_mem, x_t=x_t, t_cfm=t_cfm)
            assert torch.equal(out_int["pred_disp"], out_obs["pred_disp"]), (
                f"Decoder leaked cond_mode (INT vs OBS) for objective={objective}"
            )

            # Inject huge OOD saturation_witness (0 vs +100 vs -100) and flipped eff_mode.
            base_bnd = model.boundary_dynamics(
                scene_mem, batch_int, apply_cmd_dropout=False
            )
            orig_bd_fwd = model.boundary_dynamics.forward

            def _run_with_override(mode_val: int, sat_val: float) -> torch.Tensor:
                override = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in base_bnd.items()
                }
                override["eff_mode"] = torch.full_like(base_bnd["eff_mode"], mode_val)
                override["saturation_witness"] = torch.full_like(
                    base_bnd["saturation_witness"], sat_val
                )
                model.boundary_dynamics.forward = lambda *a, **kw: override  # type: ignore[method-assign]
                try:
                    return model(batch_int, scene_mem=scene_mem, x_t=x_t, t_cfm=t_cfm)[
                        "pred_disp"
                    ]
                finally:
                    model.boundary_dynamics.forward = orig_bd_fwd  # type: ignore[method-assign]

            y_ref = _run_with_override(COND_INTERVENTIONAL, 0.0)
            y_obs = _run_with_override(COND_OBSERVATIONAL, 0.0)
            y_pos = _run_with_override(COND_INTERVENTIONAL, 100.0)
            y_neg = _run_with_override(COND_INTERVENTIONAL, -100.0)
            assert torch.equal(y_ref, y_obs)
            assert torch.equal(y_ref, y_pos)
            assert torch.equal(y_ref, y_neg)

            # Non-degeneracy guard: changing B_future must genuinely move decoder outputs.
            batch_shift = dict(batch_int)
            batch_shift["ee_pts_obs_future"] = batch_int["ee_pts_obs_future"] + 0.08
            y_shift = model(batch_shift, scene_mem=scene_mem, x_t=x_t, t_cfm=t_cfm)[
                "pred_disp"
            ]
            assert float((y_shift - out_int["pred_disp"]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# Invariant 2: Zero static-tabletop x1 leakage in CFM noise x_0
# ---------------------------------------------------------------------------
def test_cfm_zero_static_table_x1_leakage() -> None:
    """CFM noise x_0 on static tabletop (z=0) must be uncorrelated (|r|<0.15) with moving objects."""
    dev = _device()
    # 16 static tabletop points (z=0) on a ring r in [0.10, 0.22] + 16 elevated object points.
    angles = torch.linspace(0.0, 2.0 * torch.pi, 17, device=dev)[:-1]
    rad = torch.where(torch.arange(16, device=dev) % 2 == 0, 0.14, 0.20)
    tbl_pts = torch.stack(
        [rad * torch.cos(angles), rad * torch.sin(angles), torch.zeros_like(rad)],
        dim=-1,
    )
    gen_pts = torch.Generator(device=dev).manual_seed(13)
    obj_pts = torch.cat(
        [
            (torch.rand((16, 2), device=dev, generator=gen_pts) - 0.5) * 0.06,
            0.05 + 0.06 * torch.rand((16, 1), device=dev, generator=gen_pts),
        ],
        dim=-1,
    )
    q_pts = torch.cat([tbl_pts, obj_pts], dim=0).unsqueeze(0)  # [1, 32, 3]
    q_val = torch.ones((1, 32), device=dev, dtype=torch.bool)

    # A) Direct check on sample_correlated_noise with default Stage1V2Config(objective="cfm").
    cfg_default = Stage1V2Config(objective="cfm")
    n_draws = 2048
    gen_noise = torch.Generator(device=dev).manual_seed(101)
    noise_kwargs: dict[str, Any] = {"generator": gen_noise}
    if "alpha" in inspect.signature(sample_correlated_noise).parameters and hasattr(
        cfg_default, "cfm_noise_alpha"
    ):
        noise_kwargs["alpha"] = cfg_default.cfm_noise_alpha
    eps = sample_correlated_noise(
        q_pts.expand(n_draws, -1, -1), q_val.expand(n_draws, -1), 4, **noise_kwargs
    )
    assert 0.85 < float(eps.std().item()) < 1.15
    max_r_direct = _max_cross_group_pearson_r(eps, slice(0, 16), slice(16, 32))
    assert max_r_direct < 0.15, (
        f"Static tabletop vs moving object x_0 correlation |r|={max_r_direct:.3f} >= 0.15"
    )

    # B) End-to-end check capturing actual (x_t, t_cfm) inside Stage1V2Dynamics.compute_loss.
    cfg_small = _small_cfg(objective="cfm")
    model = Stage1V2Dynamics(cfg_small).to(dev).train()
    captured_x0: list[torch.Tensor] = []

    def _capture_hook(
        _mod: torch.nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        xt = kwargs.get("x_t")
        tc = kwargs.get("t_cfm")
        if xt is not None and tc is not None:
            keep = (1.0 - tc.float()) > 0.05
            if keep.any():
                x0 = xt[keep].float() / (1.0 - tc[keep].float()).view(-1, 1, 1, 1)
                captured_x0.append(x0.detach())

    handle = model.decoder.register_forward_pre_hook(_capture_hook, with_kwargs=True)
    try:
        batch = _make_model_batch(bsz=64, device=dev, n_query=32, seed=55)
        batch["query_pts"] = q_pts.expand(64, -1, -1).clone()
        batch["query_valid"] = q_val.expand(64, -1).clone()
        # Zero GT displacement so x_t = (1 - t) * x_0 directly exposes exact training x_0.
        batch["query_pts_future"] = (
            batch["query_pts"][:, :, None, :].expand(-1, -1, 4, -1).clone()
        )
        gen_tr = torch.Generator(device=dev).manual_seed(202)
        with torch.no_grad():
            for _ in range(16):
                model.compute_loss(batch, generator=gen_tr)
    finally:
        handle.remove()

    assert captured_x0, "Failed to capture x_t/t_cfm from compute_loss"
    x0_all = torch.cat(captured_x0, dim=0)
    assert x0_all.shape[0] >= 512
    max_r_loss = _max_cross_group_pearson_r(x0_all, slice(0, 16), slice(16, 32))
    assert max_r_loss < 0.15, (
        f"compute_loss x_0 static-vs-object correlation |r|={max_r_loss:.3f} >= 0.15"
    )


# ---------------------------------------------------------------------------
# Invariant 3: Active-view visibility & coarse cnt invariance + mixed-V collate
# ---------------------------------------------------------------------------
def test_active_view_visibility_and_coarse_cnt_invariance() -> None:
    """Zero-padded views 1,2 match native V=1 (<1e-5); collate_stage1_v2 handles V={1,2,3}."""
    dev = _device()
    h, w = 64, 80
    cam_k = torch.from_numpy(_make_cam_k(h, w, fx=180.0)).to(dev)
    c2w = torch.from_numpy(_lookat_c2w([0.9, 0.0, 0.5], [0.45, 0.0, 0.0])).to(dev)
    d_np, _ = _render_analytic_scene(
        h,
        w,
        cam_k.cpu().numpy(),
        c2w.cpu().numpy()[None],
        boxes=[(0.45, 0.0, 0.04, 0.04, 0.06, 2)],
    )
    d_v1 = torch.from_numpy(d_np).to(dev).unsqueeze(0).expand(2, 1, h, w).contiguous()
    k_v1 = cam_k.view(1, 1, 3, 3).expand(2, 1, 3, 3).contiguous()
    c2w_v1 = c2w.view(1, 1, 4, 4).expand(2, 1, 4, 4).contiguous()

    # 3-view tensor with views 1 & 2 completely zeroed.
    d_v3 = torch.zeros((2, 3, h, w), device=dev, dtype=torch.uint16)
    d_v3[:, 0] = d_v1[:, 0]
    k_v3 = torch.eye(3, device=dev).view(1, 1, 3, 3).expand(2, 3, 3, 3).clone()
    k_v3[:, 0] = k_v1[:, 0]
    c2w_v3 = torch.eye(4, device=dev).view(1, 1, 4, 4).expand(2, 3, 4, 4).clone()
    c2w_v3[:, 0] = c2w_v1[:, 0]

    # A) projective_voxel_visibility_gpu invariance.
    gen = torch.Generator(device=dev).manual_seed(19)
    vox_w = torch.tensor([0.45, 0.0, 0.05], device=dev) + (
        torch.rand((2, 64, 3), device=dev, generator=gen) - 0.5
    ) * torch.tensor([0.5, 0.5, 0.4], device=dev)
    f1, s1, u1 = projective_voxel_visibility_gpu(
        vox_w, d_v1, k_v1, c2w_v1, margin_m=0.015
    )
    f3, s3, u3 = projective_voxel_visibility_gpu(
        vox_w, d_v3, k_v3, c2w_v3, margin_m=0.015
    )
    assert torch.allclose(f1 + s1 + u1, torch.ones_like(f1), atol=1e-6)
    assert torch.allclose(f3 + s3 + u3, torch.ones_like(f3), atol=1e-6)
    assert float((f3 - f1).abs().max().item()) < 1e-5
    assert float((s3 - s1).abs().max().item()) < 1e-5
    assert float((u3 - u1).abs().max().item()) < 1e-5

    # B) _build_m1_voxel_and_coarse cnt + visibility invariance.
    xyz_v1, nrm_v1, val_v1 = unproject_depth_batch(d_v1, k_v1, c2w_v1)
    origin_w = torch.tensor([[0.45, 0.0, 0.0], [0.45, 0.0, 0.0]], device=dev)
    win_l = 4
    pts1 = (
        (xyz_v1 - origin_w[:, None, None, None, :])
        .reshape(2, 1, -1, 3)
        .expand(-1, win_l, -1, -1)
    )
    nrm1 = nrm_v1.reshape(2, 1, -1, 3).expand(-1, win_l, -1, -1)
    val1 = val_v1.reshape(2, 1, -1).expand(-1, win_l, -1)

    pad_n = 2 * pts1.shape[2]
    pts3 = torch.cat([pts1, torch.zeros((2, win_l, pad_n, 3), device=dev)], dim=2)
    nrm3 = torch.cat([nrm1, torch.zeros((2, win_l, pad_n, 3), device=dev)], dim=2)
    val3 = torch.cat(
        [val1, torch.zeros((2, win_l, pad_n), device=dev, dtype=torch.bool)], dim=2
    )

    m1_v1 = _call_build_m1(
        pts1,
        nrm1,
        val1,
        d_v1,
        k_v1,
        c2w_v1,
        origin_w,
        max_fine_voxels=512,
        coarse_grid_size=16,
    )
    m1_v3 = _call_build_m1(
        pts3,
        nrm3,
        val3,
        d_v3,
        k_v3,
        c2w_v3,
        origin_w,
        max_fine_voxels=512,
        coarse_grid_size=16,
    )
    # Coarse cnt channel (last channel) and visibility channels (L:L+3) must match < 1e-5.
    assert (
        float(
            (m1_v3["coarse_grid"][:, -1] - m1_v1["coarse_grid"][:, -1])
            .abs()
            .max()
            .item()
        )
        < 1e-5
    )
    assert (
        float(
            (
                m1_v3["coarse_grid"][:, win_l : win_l + 3]
                - m1_v1["coarse_grid"][:, win_l : win_l + 3]
            )
            .abs()
            .max()
            .item()
        )
        < 1e-5
    )
    assert (
        float((m1_v3["voxel_feats"] - m1_v1["voxel_feats"]).abs().max().item()) < 1e-5
    )

    # C) collate_stage1_v2 seamlessly collates a mixed V=1, V=2, V=3 batch.
    samples = [_make_raw_sample(n_v=nv, h=48, w=64) for nv in (1, 2, 3)]
    batch = collate_stage1_v2(samples)
    assert batch["depth_hist"].shape == (3, 4, 3, 48, 64)
    assert batch["seg_hist"].shape == (3, 4, 3, 48, 64)
    assert batch["cam_K"].shape == (3, 3, 3, 3)
    assert batch["cam2world_hist"].shape == (3, 4, 3, 4, 4)
    assert (batch["depth_hist"][0, :, 1:] == 0).all()
    assert (batch["depth_hist"][1, :, 2:] == 0).all()
    assert torch.equal(
        batch["depth_hist"][0, :, :1], torch.from_numpy(samples[0]["depth_hist"])
    )
    assert torch.equal(
        batch["depth_hist"][1, :, :2], torch.from_numpy(samples[1]["depth_hist"])
    )
    assert torch.equal(
        batch["depth_hist"][2, :, :3], torch.from_numpy(samples[2]["depth_hist"])
    )

    gb = prepare_gpu_batch(
        batch,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        training=False,
        num_queries=32,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=7,
    )
    assert torch.isfinite(gb["voxel_feats"]).all()
    assert torch.isfinite(gb["coarse_grid"]).all()


# ---------------------------------------------------------------------------
# Invariant 4: Morton object-priority voxel survival under 20k noisy tabletop
# ---------------------------------------------------------------------------
def test_morton_object_priority_under_20k_noisy_tabletop() -> None:
    """20,000 noisy 4-layer tabletop voxels + 200 elevated object voxels -> >=95% object survival."""
    dev = _device()
    vox_sz = 0.005
    core_half = 0.20

    # 4 tabletop layers strictly in z in [-0.01, +0.01]: k in {38, 39, 40, 41}.
    ix = torch.arange(2, 77, device=dev)  # 75
    iy = torch.arange(5, 75, device=dev)  # 70
    iz_tbl = torch.tensor([38, 39, 40, 41], device=dev)  # 4 -> 21,000 voxels
    gx, gy, gz = torch.meshgrid(ix, iy, iz_tbl, indexing="ij")
    tbl_ijk = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)[:20_000]
    tbl_pts = (tbl_ijk.float() + 0.5) * vox_sz - core_half
    assert float(tbl_pts[:, 2].min()) >= -0.01 and float(tbl_pts[:, 2].max()) <= 0.01

    # 200 distinct elevated object voxels strictly in z in [0.02, 0.08]: 5 x 5 x 8 = 200.
    ox = torch.arange(37, 42, device=dev)  # 5
    oy = torch.arange(37, 42, device=dev)  # 5
    oz = torch.arange(45, 53, device=dev)  # 8 -> centers 0.0275..0.0625 m
    ogx, ogy, ogz = torch.meshgrid(ox, oy, oz, indexing="ij")
    obj_ijk = torch.stack([ogx, ogy, ogz], dim=-1).reshape(-1, 3)
    obj_pts = (obj_ijk.float() + 0.5) * vox_sz - core_half
    assert obj_pts.shape[0] == 200
    assert float(obj_pts[:, 2].min()) >= 0.02 and float(obj_pts[:, 2].max()) <= 0.08

    # Shuffle combined points and batch B=2.
    all_pts_1 = torch.cat([tbl_pts, obj_pts], dim=0)
    gen = torch.Generator(device=dev).manual_seed(31)
    perm = torch.randperm(all_pts_1.shape[0], device=dev, generator=gen)
    pts_b = all_pts_1[perm].unsqueeze(0).expand(2, -1, -1).contiguous()
    valid_b = torch.ones(pts_b.shape[:2], device=dev, dtype=torch.bool)

    # A) Direct morton3d_sort_voxels with priority_mask.
    out_m = morton3d_sort_voxels(
        pts_b,
        valid_b,
        voxel_size=vox_sz,
        max_voxels=2048,
        core_half=core_half,
        priority_mask=(pts_b[..., 2] > 0.015),
    )
    for b in range(2):
        vv = out_m["voxel_valid"][b]
        vc = out_m["voxel_centers"][b][vv]
        codes = out_m["morton_code"][b][vv]
        assert vc.shape[0] == 2048
        assert (codes[1:] > codes[:-1]).all(), (
            "Morton Z-order must remain strictly ascending"
        )
        surv_obj = int((vc[:, 2] >= 0.019).sum().item())
        assert surv_obj / 200.0 >= 0.95, (
            f"Direct Morton object survival {surv_obj}/200 < 95%"
        )

    # B) End-to-end _build_m1_voxel_and_coarse (must auto-prioritize elevated object voxels!).
    nrm_b = torch.zeros((2, 1, pts_b.shape[1], 3), device=dev)
    nrm_b[..., 2] = 1.0
    d_dummy = torch.full((2, 1, 16, 16), 10000, device=dev, dtype=torch.uint16)
    k_dummy = (
        torch.from_numpy(_make_cam_k(16, 16, fx=50.0))
        .to(dev)
        .view(1, 1, 3, 3)
        .expand(2, 1, 3, 3)
    )
    c2w_dummy = torch.eye(4, device=dev).view(1, 1, 4, 4).expand(2, 1, 4, 4)
    origin_w = torch.zeros((2, 3), device=dev)
    out_b = _call_build_m1(
        pts_b.unsqueeze(1),
        nrm_b,
        valid_b.unsqueeze(1),
        d_dummy,
        k_dummy,
        c2w_dummy,
        origin_w,
        fine_voxel_size=vox_sz,
        max_fine_voxels=2048,
        fine_core_half=core_half,
        coarse_grid_size=16,
    )
    vc_b = out_b["voxel_centers"][0][out_b["voxel_valid"][0]]
    surv_b = int((vc_b[:, 2] >= 0.019).sum().item())
    assert surv_b / 200.0 >= 0.95, (
        f"_build_m1_voxel_and_coarse object survival {surv_b}/200 < 95%"
    )


# ---------------------------------------------------------------------------
# Invariant 5: Train queries come from degraded obs (not clean); eval keeps parity
# ---------------------------------------------------------------------------
def test_train_queries_from_degraded_obs_not_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """training=True queries never fall in dropped/occluded pixels & carry degraded coords."""
    dev = _device()
    raw = collate_stage1_v2([_make_raw_sample(n_v=3, h=72, w=96) for _ in range(4)])

    # A) Spy on real apply_window_degradation_gpu during training=True, mode="d435".
    captured: dict[str, torch.Tensor] = {}
    orig_deg = dataset_v2.apply_window_degradation_gpu

    def _spy_deg(
        *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_deg, x_deg, v_deg = orig_deg(*args, **kwargs)
        captured["depth_deg"] = d_deg
        captured["xyz_deg"] = x_deg
        captured["val_deg"] = v_deg
        return d_deg, x_deg, v_deg

    monkeypatch.setattr(dataset_v2, "apply_window_degradation_gpu", _spy_deg)
    gb_tr = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="d435",
        augment_yaw=False,
        training=True,
        num_queries=128,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=42,
    )
    val_t_deg = captured["val_deg"][:, -1]
    xyz_t_deg = captured["xyz_deg"][:, -1]
    assert (~val_t_deg).any(), "d435 must drop/occlude pixels"

    q_obs_w = _local_to_world(gb_tr["query_pts"], gb_tr)
    q_val = gb_tr["query_valid"]
    assert q_val.any()
    all_plane_errs: list[torch.Tensor] = []
    for b in range(4):
        qv_b = q_val[b]
        if not qv_b.any():
            continue
        qb = q_obs_w[b][qv_b]  # [M, 3]
        surv_pts = xyz_t_deg[b][val_t_deg[b]]  # [S, 3]
        assert surv_pts.shape[0] > 0
        min_dist = torch.cdist(qb, surv_pts).amin(dim=1)
        assert float(min_dist.max().item()) < 5e-4, (
            f"Found training query not matching any surviving degraded pixel "
            f"(max_dist={float(min_dist.max().item()) * 1000:.2f} mm)"
        )
        # Clean surface lies strictly at z=0.0 or z=0.06 (<0.2 mm quant); D435 adds >1.5 mm noise.
        err_planes = torch.minimum(qb[:, 2].abs(), (qb[:, 2] - 0.06).abs())
        all_plane_errs.append(err_planes)
    plane_err = torch.cat(all_plane_errs, dim=0)
    assert float(plane_err.max().item()) > 1.5e-3, (
        "Training query_pts appear clean rather than carrying D435 degraded coordinates"
    )

    # B) Deterministic forced view drop (views 1,2 zeroed) + 3D occlusion hole + +50 mm Z shift.
    forced_cap: dict[str, torch.Tensor] = {}

    def _forced_drop_and_hole(
        depth_0p1mm: torch.Tensor,
        xyz_w: torch.Tensor,
        valid: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_out = valid.clone()
        v_out[:, :, 1:] = False  # Drop views 1 and 2
        in_hole = (xyz_w[..., 0] >= 0.40) & (xyz_w[..., 0] <= 0.50)
        v_out &= ~in_hole
        x_out = xyz_w.clone()
        x_out[..., 2] = x_out[..., 2] + 0.050  # +50 mm degraded depth shift
        x_out = torch.where(v_out.unsqueeze(-1), x_out, 0.0)
        d_out = torch.where(v_out, depth_0p1mm.to(torch.int32), 0).to(torch.uint16)
        forced_cap["xyz_deg"] = x_out
        forced_cap["val_deg"] = v_out
        return d_out, x_out, v_out

    monkeypatch.setattr(
        dataset_v2, "apply_window_degradation_gpu", _forced_drop_and_hole
    )
    gb_hole = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="d435",
        augment_yaw=False,
        training=True,
        num_queries=128,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=42,
    )
    q_hole_w_all = _local_to_world(gb_hole["query_pts"], gb_hole)
    q_hole_w = q_hole_w_all[gb_hole["query_valid"]]
    assert q_hole_w.shape[0] > 0
    in_hole_q = (q_hole_w[:, 0] >= 0.40) & (q_hole_w[:, 0] <= 0.50)
    assert not in_hole_q.any(), "Training queries fell inside occluded 3D hole!"
    # Surviving queries must match degraded surviving pixels & carry the +50 mm degraded shift.
    for b in range(4):
        qv_b = gb_hole["query_valid"][b]
        if not qv_b.any():
            continue
        surv_b = forced_cap["xyz_deg"][b, -1][forced_cap["val_deg"][b, -1]]
        assert (
            float(torch.cdist(q_hole_w_all[b][qv_b], surv_b).amin(dim=1).max().item())
            < 5e-4
        )
    assert float(q_hole_w[:, 2].median().item()) > 0.035

    # C) training=False retains exact clean query parity between clean and d435 eval.
    monkeypatch.setattr(dataset_v2, "apply_window_degradation_gpu", orig_deg)
    gb_ev_clean = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        augment_yaw=False,
        training=False,
        num_queries=64,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=77,
    )
    gb_ev_d435 = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="d435",
        augment_yaw=False,
        training=False,
        num_queries=64,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=77,
    )
    assert torch.equal(gb_ev_clean["query_valid"], gb_ev_d435["query_valid"])
    assert torch.allclose(
        gb_ev_clean["query_pts_world"], gb_ev_d435["query_pts_world"], atol=1e-5
    )


# ---------------------------------------------------------------------------
# Invariant 6: Arbitrary world Z (+0.80 m) & XY (+0.60, -0.40 m) origin invariance
# ---------------------------------------------------------------------------
def test_arbitrary_world_z_origin_invariance() -> None:
    """Shifting world by (+0.60, -0.40, +0.80) m preserves local frame (<3 mm) & 100% fine core."""
    dev = _device()
    shift = (0.60, -0.40, 0.80)
    delta = torch.tensor(shift, device=dev, dtype=torch.float32)

    # Batch item 0: active agent (INTERVENTIONAL); item 1: no agent (PASSIVE fallback).
    raw_0 = collate_stage1_v2(
        [
            _make_raw_sample(
                n_v=3, cond_mode=COND_INTERVENTIONAL, world_shift=(0.0, 0.0, 0.0)
            ),
            _make_raw_sample(
                n_v=3, cond_mode=COND_PASSIVE, world_shift=(0.0, 0.0, 0.0)
            ),
        ]
    )
    raw_s = collate_stage1_v2(
        [
            _make_raw_sample(n_v=3, cond_mode=COND_INTERVENTIONAL, world_shift=shift),
            _make_raw_sample(n_v=3, cond_mode=COND_PASSIVE, world_shift=shift),
        ]
    )

    # Depth in camera frame is invariant; cam2world, ee_pts, body_poses shift rigidly.
    xyz_0, _, val_0 = unproject_depth_batch(
        raw_0["depth_hist"][:, -1].to(dev),
        raw_0["cam_K"].to(dev),
        raw_0["cam2world_hist"][:, -1].to(dev),
    )
    xyz_s, _, val_s = unproject_depth_batch(
        raw_s["depth_hist"][:, -1].to(dev),
        raw_s["cam_K"].to(dev),
        raw_s["cam2world_hist"][:, -1].to(dev),
    )
    ee_0 = raw_0["ee_pts_hist"][:, -1].to(dev)
    ee_s = raw_s["ee_pts_hist"][:, -1].to(dev)
    ee_v = raw_0["ee_valid_hist"][:, -1].to(dev)
    obj_mask_s = val_s & (raw_s["seg_hist"][:, -1].to(dev) >= SEG_OBJ_START)
    assert obj_mask_s.any()

    for origin_mode in ("agent_anchored", "scene_median"):
        orig_0 = _compute_scene_origin_gpu(
            xyz_0,
            val_0,
            origin_mode=origin_mode,
            workspace_anchor=(0.45, 0.0, 0.0),
            ee_pts_t=ee_0,
            ee_valid_t=ee_v,
        )
        orig_s = _compute_scene_origin_gpu(
            xyz_s,
            val_s,
            origin_mode=origin_mode,
            workspace_anchor=(0.45, 0.0, 0.0),
            ee_pts_t=ee_s,
            ee_valid_t=ee_v,
        )
        orig_err_m = float((orig_s - orig_0 - delta[None, :]).abs().max().item())
        assert orig_err_m < 0.003, (
            f"origin_mode={origin_mode}: origin shift error {orig_err_m * 1000:.2f} mm >= 3 mm"
        )
        # 100% of active object points in shifted scene must lie inside +-0.20 m fine core.
        local_s = xyz_s - orig_s[:, None, None, None, :]
        local_0 = xyz_0 - orig_0[:, None, None, None, :]
        obj_linf = float(local_s[obj_mask_s].abs().amax(dim=-1).max().item())
        assert obj_linf < 0.20, (
            f"origin_mode={origin_mode}: shifted object max |coord|={obj_linf:.3f} m >= 0.20 m"
        )
        # Local coordinates match unshifted scene within < 3 mm.
        both_val = val_0 & val_s
        local_diff_m = float((local_s[both_val] - local_0[both_val]).abs().max().item())
        assert local_diff_m < 0.003, (
            f"origin_mode={origin_mode}: local coord mismatch {local_diff_m * 1000:.2f} mm >= 3 mm"
        )

    # Full prepare_gpu_batch end-to-end verification.
    gb_0 = prepare_gpu_batch(
        raw_0,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        augment_yaw=False,
        training=False,
        origin_mode="agent_anchored",
        num_queries=64,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=42,
    )
    gb_s = prepare_gpu_batch(
        raw_s,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        augment_yaw=False,
        training=False,
        origin_mode="agent_anchored",
        num_queries=64,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=42,
    )
    q_err = float((gb_s["query_pts"] - gb_0["query_pts"]).abs().max().item())
    assert q_err < 0.003, (
        f"prepare_gpu_batch local query shift error {q_err * 1000:.2f} mm >= 3 mm"
    )


# ---------------------------------------------------------------------------
# Invariant 7: BoundaryDynamics physics anchor (INT cmd / OBS CV) & target RoPE
# ---------------------------------------------------------------------------
def test_boundary_dynamics_physics_anchor_and_target_rope() -> None:
    """Zero-init BoundaryDynamics tracks INT cmd (even 3x fast) and OBS CV to <1e-5, zero NaN."""
    dev = _device()
    cfg = _small_cfg(objective="det", cmd_dropout_prob=0.0)
    model = Stage1V2Dynamics(cfg).to(dev).eval()
    batch = _make_model_batch(
        bsz=3,
        device=dev,
        cond_modes=[COND_INTERVENTIONAL, COND_OBSERVATIONAL, COND_PASSIVE],
    )

    # Sample 0 (INT): 3x fast displacement up to ~0.48 m across H=4.
    h_idx = torch.arange(1, cfg.horizon + 1, device=dev, dtype=torch.float32).view(
        cfg.horizon, 1, 1
    )
    fast_step = torch.tensor([0.10, -0.06, 0.04], device=dev).view(1, 1, 3)
    pts_cur_0 = batch["ee_pts_hist"][0, -1]
    batch["ee_pts_cmd_future"][0] = pts_cur_0[None] + h_idx * fast_step

    # Sample 1 (OBS): smooth constant-velocity trajectory across history.
    v_ee = torch.tensor([0.025, -0.015, 0.012], device=dev).view(1, 1, 3)
    p0_1 = batch["ee_pts_hist"][1, 0].clone()
    l_idx = torch.arange(cfg.hist_len, device=dev, dtype=torch.float32).view(
        cfg.hist_len, 1, 1
    )
    batch["ee_pts_hist"][1] = p0_1[None] + l_idx * v_ee
    batch["ee_valid_hist"][1] = True
    pts_cur_1 = batch["ee_pts_hist"][1, -1]
    cv_target_1 = pts_cur_1[None] + h_idx * v_ee

    with torch.no_grad():
        scene_mem = model.encode_scene(batch)
        bnd_out = model.predict_boundary(scene_mem, batch, apply_cmd_dropout=False)

    ee_pred = bnd_out["ee_pts_pred_future"]
    assert torch.isfinite(ee_pred).all()
    assert torch.isfinite(bnd_out["saturation_witness"]).all()

    # INT tracks 3x fast ee_pts_cmd_future to < 1e-5.
    int_err = float((ee_pred[0] - batch["ee_pts_cmd_future"][0]).abs().max().item())
    assert int_err < 1e-5, f"Zero-init INT boundary err={int_err:.2e} >= 1e-5"

    # OBS tracks constant-velocity extrapolation pts_cur + (h+1)*v_ee to < 1e-5 and beats static.
    obs_err = float((ee_pred[1] - cv_target_1).abs().max().item())
    static_err = float(
        (pts_cur_1[None].expand_as(cv_target_1) - cv_target_1).abs().max().item()
    )
    assert obs_err < 1e-5, f"Zero-init OBS CV boundary err={obs_err:.2e} >= 1e-5"
    assert obs_err < static_err and static_err > 0.05

    # PASSIVE stays strictly zero.
    assert (ee_pred[2] == 0.0).all()

    # Edge case: missing previous OBS frame (ee_valid_hist[:, -2] = False) -> zero NaN.
    batch_edge = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
    }
    batch_edge["ee_valid_hist"][1, :-1] = False
    with torch.no_grad():
        bnd_edge = model.predict_boundary(
            scene_mem, batch_edge, apply_cmd_dropout=False
        )
    assert torch.isfinite(bnd_edge["ee_pts_pred_future"]).all()

    # Verify finite backward gradients through zero-init residual BoundaryDynamics.
    model.train()
    losses, _ = model.compute_loss(batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    for name, p in model.boundary_dynamics.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), (
                f"Non-finite grad in boundary_dynamics.{name}"
            )


# ---------------------------------------------------------------------------
# Invariant 8: Real-obs zero forearm supervision & zero BoundaryDynamics grad
# ---------------------------------------------------------------------------
def test_real_obs_zero_forearm_supervision_and_zero_boundary_grad() -> None:
    """is_real_obs=True drops SEG_IGNORE & z>2cm SEG_STATIC from query_sup_mask & zeroes bnd grad."""
    dev = _device()
    boxes = [
        # Tracked moving object (SEG_OBJ_START = 2) at center.
        (0.45, 0.00, 0.035, 0.035, 0.055, SEG_OBJ_START),
        # Unmasked forearm patch 1 labeled SEG_IGNORE (255) at z = 0.08 m.
        (0.56, 0.10, 0.045, 0.045, 0.080, SEG_IGNORE),
        # Unmasked forearm patch 2 mistakenly labeled SEG_STATIC (0) above table at z = 0.08 m.
        (0.56, -0.10, 0.045, 0.045, 0.080, SEG_STATIC),
    ]
    raw = collate_stage1_v2(
        [
            _make_raw_sample(
                n_v=2,
                h=72,
                w=96,
                cond_mode=COND_OBSERVATIONAL,
                is_real_obs=True,
                boxes=boxes,
            )
            for _ in range(2)
        ]
    )
    assert (raw["seg_hist"][:, -1] == SEG_IGNORE).sum().item() > 100

    gb = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        augment_yaw=False,
        training=True,
        num_queries=192,
        max_fine_voxels=256,
        coarse_grid_size=16,
        rng_seed=42,
    )
    assert "query_sup_mask" in gb, "V3 prepare_gpu_batch must emit 'query_sup_mask'"
    assert gb["is_real_obs"].all()

    sup_q = gb["query_sup_mask"].bool()
    if sup_q.ndim == 3:
        sup_q = sup_q.any(dim=-1)
    qw = gb["query_pts_world"]
    ql = gb["query_pts"]
    q_obj = gb["query_obj_id"]

    # 1) 0% of SEG_IGNORE forearm pixels get query_sup_mask=True.
    in_ignore_patch = (qw[..., 0] > 0.51) & (qw[..., 1] > 0.05) & (qw[..., 2] > 0.03)
    assert not (in_ignore_patch & sup_q).any(), (
        "SEG_IGNORE pixel leaked into query_sup_mask!"
    )

    # 2) 0% of above-table SEG_STATIC (obj_id == 0, z_local > 0.02 m) get query_sup_mask=True.
    above_table_static = (q_obj == 0) & (ql[..., 2] > 0.02)
    assert not (above_table_static & sup_q).any(), (
        "Above-table SEG_STATIC pixel (z > 0.02 m) leaked into query_sup_mask!"
    )

    # Positive control: tracked object & tabletop still receive supervision.
    assert ((q_obj >= 1) & sup_q).any(), "Tracked object queries must remain supervised"
    assert ((q_obj == 0) & (ql[..., 2] <= 0.015) & sup_q).any(), (
        "Tabletop queries must remain supervised"
    )

    # 3) Model compute_loss: loss_boundary == exact 0.0 & zero BoundaryDynamics gradient.
    cfg = _small_cfg(objective="det", max_fine_voxels=256, coarse_grid_size=16)
    model = Stage1V2Dynamics(cfg).to(dev).train()
    g1 = torch.Generator(device=dev).manual_seed(1234)
    losses, _ = model.compute_loss(gb, generator=g1)
    assert float(losses["loss_boundary"].item()) == 0.0, (
        f"Expected exact 0.0 loss_boundary on is_real_obs=True, got {losses['loss_boundary'].item()}"
    )
    assert float(losses["loss_flow"].item()) > 0.0
    assert torch.isfinite(losses["loss"])

    # Corrupting future GT on unsupervised (~query_sup_mask) queries must not alter loss_flow.
    if (~sup_q).any():
        gb_corrupt = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in gb.items()
        }
        gb_corrupt["query_pts_future"][~sup_q] = 1e4
        g2 = torch.Generator(device=dev).manual_seed(1234)
        losses_corrupt, _ = model.compute_loss(gb_corrupt, generator=g2)
        assert torch.equal(losses["loss_flow"], losses_corrupt["loss_flow"])

    model.zero_grad(set_to_none=True)
    losses["loss"].backward()
    for name, p in model.boundary_dynamics.named_parameters():
        if p.grad is not None:
            assert float(p.grad.abs().max().item()) == 0.0, (
                f"Non-zero grad in boundary_dynamics.{name} on is_real_obs=True"
            )
    dec_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.decoder.parameters()
        if p.grad is not None
    )
    assert dec_grad > 0.0

    # Negative control: setting is_real_obs=False restores loss_boundary > 0 & boundary grad.
    gb_sim = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in gb.items()
    }
    gb_sim["is_real_obs"] = torch.zeros_like(gb["is_real_obs"])
    model.zero_grad(set_to_none=True)
    losses_sim, _ = model.compute_loss(gb_sim)
    assert float(losses_sim["loss_boundary"].item()) > 0.0
    losses_sim["loss"].backward()
    bnd_grad_sim = sum(
        float(p.grad.abs().sum().item())
        for p in model.boundary_dynamics.parameters()
        if p.grad is not None
    )
    assert bnd_grad_sim > 0.0


# ---------------------------------------------------------------------------
# Invariant 9: dt_s loaded from NPZ, propagated through pipeline, & conditioned
# ---------------------------------------------------------------------------
def test_dt_s_loaded_and_conditioned(tmp_path: Path) -> None:
    """dt_s loads from NPZ through strip_supervision_keys and changes model outputs (>1e-4)."""
    dev = _device()

    # A) Disk NPZ -> Stage1V2Dataset -> collate -> prepare_gpu_batch -> strip_supervision_keys.
    ep_paths: list[str] = []
    t_len, h, w = 10, 32, 40
    cam_k = _make_cam_k(h, w, fx=80.0)[None]
    c2w_1 = _lookat_c2w([0.9, 0.0, 0.5], [0.45, 0.0, 0.0])[None]
    d_1, s_1 = _render_analytic_scene(
        h, w, cam_k[0], c2w_1, boxes=[(0.45, 0.0, 0.04, 0.04, 0.06, SEG_OBJ_START)]
    )
    for idx, dt_val in enumerate((0.033, 0.100)):
        rel = f"ep_{idx:03d}.npz"
        ep_paths.append(rel)
        body = np.zeros((t_len, 1, 7), dtype=np.float32)
        body[:, 0, :3] = [0.45, 0.0, 0.03]
        body[:, 0, 3] = 1.0
        ee_p = np.broadcast_to(
            np.array([0.45, 0.0, 0.08], dtype=np.float32), (t_len, NUM_EE_PTS, 3)
        ).copy()
        ee_n = np.zeros((t_len, NUM_EE_PTS, 3), dtype=np.float32)
        ee_n[..., 2] = -1.0
        np.savez(
            tmp_path / rel,
            depth_0p1mm=np.broadcast_to(d_1[None], (t_len, 1, h, w)).copy(),
            seg_id=np.broadcast_to(s_1[None], (t_len, 1, h, w)).copy(),
            cam_K=cam_k.copy(),
            cam2world=np.broadcast_to(c2w_1[None], (t_len, 1, 4, 4)).copy(),
            body_poses=body,
            ee_pts_obs=ee_p,
            ee_normals_obs=ee_n,
            ee_radii_obs=np.full((t_len, NUM_EE_PTS), 0.008, dtype=np.float32),
            ee_valid_obs=np.ones((t_len, NUM_EE_PTS), dtype=bool),
            ee_pts_cmd=ee_p,
            ee_normals_cmd=ee_n,
            ee_radii_cmd=np.full((t_len, NUM_EE_PTS), 0.008, dtype=np.float32),
            ee_valid_cmd=np.ones((t_len, NUM_EE_PTS), dtype=bool),
            contact_ee=np.ones((t_len,), dtype=bool),
            cond_mode=np.int64(COND_INTERVENTIONAL),
            dt_s=np.float32(dt_val),
        )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"splits": {"train": ep_paths}, "episode_len": t_len}),
        encoding="utf-8",
    )
    ds = Stage1V2Dataset(tmp_path, split="train", hist_len=4, horizon=4)
    w0 = ds.ep_window_indices[0][0]
    w1 = ds.ep_window_indices[1][0]
    raw = collate_stage1_v2([ds[w0], ds[w1]])
    gb = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m1_sparse_voxel",
        degradation_mode="clean",
        training=False,
        num_queries=32,
        max_fine_voxels=64,
        coarse_grid_size=16,
        rng_seed=0,
    )
    inf_b = strip_supervision_keys(gb, oracle_mode="cmd_only")
    assert "dt_s" in inf_b, "dt_s must survive strip_supervision_keys"
    assert torch.allclose(inf_b["dt_s"].cpu(), torch.tensor([0.033, 0.100]), atol=1e-6)

    # B) Changing dt_s (0.033 vs 0.066 vs 0.100 s) genuinely changes model outputs (> 1e-4).
    for objective in ("det", "cfm"):
        cfg = _small_cfg(objective=objective, oracle_mode="gt_future_boundary")
        model = Stage1V2Dynamics(cfg).to(dev).eval()
        base = _make_model_batch(bsz=2, device=dev)
        gen = torch.Generator(device=dev).manual_seed(91)
        x_t = (
            torch.randn((2, 24, cfg.horizon, 3), device=dev, generator=gen)
            if objective == "cfm"
            else None
        )
        t_cfm = torch.tensor([0.3, 0.6], device=dev) if objective == "cfm" else None

        preds: dict[float, torch.Tensor] = {}
        with torch.no_grad():
            scene_mem = model.encode_scene(base)
            for dt_val in (0.033, 0.066, 0.100):
                b_dt = dict(base)
                b_dt["dt_s"] = torch.full((2,), dt_val, device=dev, dtype=torch.float32)
                preds[dt_val] = model(b_dt, scene_mem=scene_mem, x_t=x_t, t_cfm=t_cfm)[
                    "pred_disp"
                ]
        for d1_v, d2_v in ((0.033, 0.066), (0.066, 0.100), (0.033, 0.100)):
            diff = float((preds[d1_v] - preds[d2_v]).abs().max().item())
            assert diff > 1e-4, (
                f"objective={objective}: dt_s {d1_v} vs {d2_v} produced tiny diff={diff:.2e}"
            )


# ---------------------------------------------------------------------------
# Invariant 10: MotionSlotHead per-point residual strictly bounded by cap
# ---------------------------------------------------------------------------
def test_motion_slot_residual_bounded() -> None:
    """MotionSlotHead slot_residual obeys abs <= slot_residual_cap_m + 1e-6 under huge h_q."""
    dev = _device()
    default_cfg = Stage1V2Config(use_motion_slots=True)
    assert hasattr(default_cfg, "slot_residual_cap_m")
    assert default_cfg.slot_residual_cap_m > 0.0

    for cap_m in (default_cfg.slot_residual_cap_m, 0.008):
        cfg = _small_cfg(use_motion_slots=True, slot_residual_cap_m=cap_m)
        head = MotionSlotHead(cfg).to(dev).eval()
        gen = torch.Generator(device=dev).manual_seed(73)
        q_pts = (torch.rand((2, 32, 3), device=dev, generator=gen) - 0.5) * 0.30
        q_val = torch.ones((2, 32), device=dev, dtype=torch.bool)
        q_val[:, -4:] = False

        for scale in (1e3, 1e4):
            h_q = torch.randn((2, 32, cfg.dim), device=dev, generator=gen) * scale
            with torch.no_grad():
                out = head(h_q, q_pts, q_val)
            res = out["slot_residual"]
            assert torch.isfinite(res).all()
            max_abs = float(res.abs().max().item())
            assert max_abs <= cap_m + 1e-6, (
                f"slot_residual max={max_abs:.6f} exceeded cap={cap_m:.6f} under scale={scale}"
            )
            assert (out["pred_m"][~q_val] == 0.0).all()
