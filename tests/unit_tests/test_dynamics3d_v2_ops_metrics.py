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

"""Unit tests for Stage 1 V2 GPU geometric ops and anti-cheat metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from rlinf.models.embodiment.dynamics3d.v2.gpu_ops import (
    apply_window_degradation_gpu,
    morton3d_sort_voxels,
    projective_voxel_visibility_gpu,
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.v2.metrics_v2 import (
    SplitMetricsTrackerV2,
    apply_matched_rigid_ee_perturbation,
    audit_hidden_locked_v2,
    compute_auroc,
    compute_baselines_v2,
    compute_counterfactual_metrics_v2,
    compute_energy_score_mm,
    compute_intralink_strain_and_pose,
    compute_min_ade_k_mm,
    compute_physical_vs_observability_metrics_v2,
    kabsch_se3,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import (
    ART_SLIDE_DRAWER,
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    DEPTH_SCALE_M,
    INTERACTION_ARTICULATED,
    INTERACTION_PUSH_TOPPLE,
    SEG_AGENT,
    SEG_OBJ_START,
    SEG_STATIC,
)

_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_cam_k(h: int, w: int, fx: float = 220.0, fy: float = 220.0) -> torch.Tensor:
    return torch.tensor(
        [[fx, 0.0, 0.5 * (w - 1)], [0.0, fy, 0.5 * (h - 1)], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


def _lookat_c2w(cam_pos: list[float], target: list[float]) -> torch.Tensor:
    """Build OpenCV cam2world (+X right, +Y down, +Z forward) 4x4 transform."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos
    return torch.from_numpy(mat)


def _render_plane_depth(
    h: int,
    w: int,
    cam_k: torch.Tensor,
    c2w: torch.Tensor,
    plane_z: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytically intersect camera rays with horizontal plane ``z_w = plane_z``."""
    u = torch.arange(w, dtype=torch.float32).view(1, w).expand(h, w)
    v = torch.arange(h, dtype=torch.float32).view(h, 1).expand(h, w)
    rays_c = torch.stack(
        [
            (u - cam_k[0, 2]) / cam_k[0, 0],
            (v - cam_k[1, 2]) / cam_k[1, 1],
            torch.ones_like(u),
        ],
        dim=-1,
    )
    rot, pos = c2w[:3, :3], c2w[:3, 3]
    rays_w = rays_c @ rot.T
    t_hit = (plane_z - pos[2]) / rays_w[..., 2].clamp(max=-1e-5)
    pts_w = pos.view(1, 1, 3) + t_hit.unsqueeze(-1) * rays_w
    z_cam = t_hit.clamp(0.0, 6.5)
    depth_u16 = (
        (z_cam / DEPTH_SCALE_M).round().clamp(0.0, 65535.0).to(dtype=torch.uint16)
    )
    return depth_u16, pts_w


def test_unproject_depth_roundtrip_normals_and_seg_invariance() -> None:
    h, w = 64, 80
    cam_k = _make_cam_k(h, w).to(_DEV)
    c2w = _lookat_c2w([0.6, -0.3, 0.7], [0.0, 0.0, 0.0]).to(_DEV)
    d_u16, gt_pts = _render_plane_depth(h, w, cam_k.cpu(), c2w.cpu(), plane_z=0.05)

    depth = d_u16.to(_DEV).view(1, 1, h, w).expand(2, 2, h, w).clone()
    k_b = cam_k.view(1, 1, 3, 3).expand(2, 2, 3, 3).contiguous()
    c2w_b = c2w.view(1, 1, 4, 4).expand(2, 2, 4, 4).contiguous()

    # Inject agent mask and a depth step discontinuity.
    seg_a = torch.full((2, 2, h, w), SEG_STATIC, device=_DEV, dtype=torch.int16)
    seg_a[:, :, 10:18, 12:20] = SEG_AGENT
    depth[:, :, 40:50, 50:60] = (depth[:, :, 40:50, 50:60].to(torch.int32) + 1500).to(
        torch.uint16
    )  # +15 cm jump

    xyz_a, nrm_a, val_a = unproject_depth_batch(depth, k_b, c2w_b, seg_a)

    # Anti-cheat: changing seg_id among {0, 2, 3, 9} must produce bit-exact identical output.
    seg_b = seg_a.clone()
    seg_b[:, :, 20:35, 20:40] = SEG_OBJ_START
    seg_b[:, :, 35:45, 20:40] = SEG_OBJ_START + 5
    xyz_b, nrm_b, val_b = unproject_depth_batch(depth, k_b, c2w_b, seg_b)
    assert torch.equal(xyz_a, xyz_b)
    assert torch.equal(nrm_a, nrm_b)
    assert torch.equal(val_a, val_b)

    # Agent pixels and border pixels strictly invalid.
    assert not val_a[:, :, 10:18, 12:20].any()
    assert not val_a[:, :, 0, :].any() and not val_a[:, :, -1, :].any()
    # Jump boundary pixels strictly excluded.
    assert not val_a[0, 0, 40, 50]

    # Clean interior region round-trip accuracy < 0.2 mm and outward normal == +Z.
    clean = val_a[0, 0].clone()
    clean[38:52, 48:62] = False
    assert clean.sum() > 1000
    err_mm = (xyz_a[0, 0][clean] - gt_pts.to(_DEV)[clean]).norm(dim=-1) * 1000.0
    assert float(err_mm.max().item()) < 0.2
    gt_nrm = torch.tensor([0.0, 0.0, 1.0], device=_DEV)
    cos = (nrm_a[0, 0][clean] * gt_nrm).sum(dim=-1)
    assert float(cos.min().item()) > 0.9999


def test_world_space_occlusion_consistent_under_moving_wrist_cam() -> None:
    bsz, win_l, n_v, h, w = 2, 4, 1, 64, 80
    cam_k = _make_cam_k(h, w, fx=180.0, fy=180.0)
    depths, c2ws, gt_ws = [], [], []
    # Move wrist camera smoothly across L=4 frames looking at the same static tabletop patch.
    for li in range(win_l):
        ang = -0.35 + 0.25 * li
        cpos = [0.22 * math.cos(ang), 0.22 * math.sin(ang), 0.42 + 0.03 * li]
        c2w = _lookat_c2w(cpos, [0.0, 0.0, 0.0])
        d_u16, pts_w = _render_plane_depth(h, w, cam_k, c2w, plane_z=0.0)
        depths.append(d_u16)
        c2ws.append(c2w)
        gt_ws.append(pts_w)

    depth_b = (
        torch.stack(depths, dim=0)
        .view(1, win_l, n_v, h, w)
        .expand(bsz, -1, -1, -1, -1)
        .contiguous()
        .to(_DEV)
    )
    c2w_b = (
        torch.stack(c2ws, dim=0)
        .view(1, win_l, n_v, 4, 4)
        .expand(bsz, -1, -1, -1, -1)
        .contiguous()
        .to(_DEV)
    )
    k_b = cam_k.view(1, 1, 1, 3, 3).expand(bsz, win_l, n_v, 3, 3).contiguous().to(_DEV)
    xyz_w, _, val = unproject_depth_batch(depth_b, k_b, c2w_b, None)
    agent_pos = (
        torch.tensor([0.0, 0.0, 0.06], device=_DEV).view(1, 1, 3).expand(bsz, win_l, 3)
    )

    d_deg, xyz_deg, val_deg = apply_window_degradation_gpu(
        depth_b, xyz_w, val, k_b, c2w_b, agent_pos, mode="world_only", rng_seed=123
    )
    # Deterministic check
    _, _, val_deg2 = apply_window_degradation_gpu(
        depth_b, xyz_w, val, k_b, c2w_b, agent_pos, mode="world_only", rng_seed=123
    )
    assert torch.equal(val_deg, val_deg2)
    # Occlusion must remove a non-trivial subset of valid pixels
    assert float(val_deg.float().mean()) < float(val.float().mean())
    assert (d_deg.to(torch.int32)[~val_deg] == 0).all()
    assert (xyz_deg[~val_deg] == 0.0).all()

    # Cross-frame 3D consistency: reproject frame 0 points into moving frames l=1..L-1.
    for b in range(bsz):
        p0 = xyz_w[b, 0, 0]  # [H, W, 3]
        v0_orig = val[b, 0, 0]
        v0_deg = val_deg[b, 0, 0]
        for li in range(1, win_l):
            rot = c2w_b[b, li, 0, :3, :3]
            tr = c2w_b[b, li, 0, :3, 3]
            p_cam = (p0 - tr) @ rot
            z_c = p_cam[..., 2].clamp_min(1e-4)
            u_l = torch.round(
                p_cam[..., 0] * k_b[b, li, 0, 0, 0] / z_c + k_b[b, li, 0, 0, 2]
            ).long()
            v_l = torch.round(
                p_cam[..., 1] * k_b[b, li, 0, 1, 1] / z_c + k_b[b, li, 0, 1, 2]
            ).long()
            in_b = v0_orig & (u_l >= 2) & (u_l < w - 2) & (v_l >= 2) & (v_l < h - 2)
            # Only test pairs whose world coords match within 0.5 mm (excluding exact box boundary quantization)
            p_match = xyz_w[b, li, 0, v_l.clamp(0, h - 1), u_l.clamp(0, w - 1)]
            vl_orig = val[b, li, 0, v_l.clamp(0, h - 1), u_l.clamp(0, w - 1)]
            vl_deg = val_deg[b, li, 0, v_l.clamp(0, h - 1), u_l.clamp(0, w - 1)]
            close = in_b & vl_orig & ((p_match - p0).norm(dim=-1) < 5e-4)
            assert int(close.sum().item()) > 100
            agree = float((v0_deg[close] == vl_deg[close]).float().mean().item())
            assert agree > 0.99, (
                f"3D occlusion inconsistency across moving wrist cam: agree={agree:.4f}"
            )


def test_sensor_degradation_z2_noise_and_view_dropout() -> None:
    bsz, win_l, n_v, h, w = 8, 3, 3, 60, 80
    cam_k = (
        _make_cam_k(h, w)
        .view(1, 1, 1, 3, 3)
        .expand(bsz, win_l, n_v, 3, 3)
        .contiguous()
        .to(_DEV)
    )
    c2w = (
        torch.eye(4, device=_DEV)
        .view(1, 1, 1, 4, 4)
        .expand(bsz, win_l, n_v, 4, 4)
        .contiguous()
    )
    # Constant depth 1.0 m everywhere in view 0..2, plus test at 0.5 m.
    d1 = torch.full((bsz, win_l, n_v, h, w), 10000, device=_DEV, dtype=torch.uint16)
    xyz1, _, val1 = unproject_depth_batch(d1, cam_k, c2w, None)
    d1_out, _, v1_out = apply_window_degradation_gpu(
        d1, xyz1, val1, cam_k, c2w, None, mode="d435", rng_seed=7
    )
    # Every batch item keeps at least 1 active view.
    for b in range(bsz):
        active_views = int((v1_out[b].sum(dim=(0, 2, 3)) > 0).sum().item())
        assert 1 <= active_views <= n_v

    # Verify z^2 noise scaling at z=0.5 m vs z=1.0 m (subtracting per-view bias mean).
    def _residual_std_m(z_m: float) -> float:
        d = torch.full(
            (16, 1, 1, 60, 80),
            int(round(z_m / DEPTH_SCALE_M)),
            device=_DEV,
            dtype=torch.uint16,
        )
        k = (
            _make_cam_k(60, 80)
            .view(1, 1, 1, 3, 3)
            .expand(16, 1, 1, 3, 3)
            .contiguous()
            .to(_DEV)
        )
        c = (
            torch.eye(4, device=_DEV)
            .view(1, 1, 1, 4, 4)
            .expand(16, 1, 1, 4, 4)
            .contiguous()
        )
        x, _, v = unproject_depth_batch(d, k, c, None)
        do, _, vo = apply_window_degradation_gpu(
            d, x, v, k, c, None, mode="sensor_only", rng_seed=99, sync_jitter=False
        )
        zm = do.to(torch.float32) * DEPTH_SCALE_M
        stds = [
            float(zm[b, 0, 0][vo[b, 0, 0]].std().item())
            for b in range(16)
            if vo[b, 0, 0].sum() > 50
        ]
        return float(np.mean(stds))

    std_05 = _residual_std_m(0.5)
    std_10 = _residual_std_m(1.0)
    assert 0.0028 < std_10 < 0.0038  # ~3.3 mm @ 1 m
    assert 3.4 < (std_10 / max(std_05, 1e-6)) < 4.6  # z^2 scaling -> 4x


def test_projective_voxel_visibility_gpu() -> None:
    h, w = 64, 80
    cam_k = _make_cam_k(h, w, fx=200.0, fy=200.0).to(_DEV)
    c2w = torch.eye(4, device=_DEV)
    # 1) Active-view normalization: an entirely zeroed view 2 is inactive -> matches native V=2.
    d_drop = torch.zeros((1, 3, h, w), device=_DEV, dtype=torch.uint16)
    d_drop[:, :2] = 10000  # 1.0 m in views 0, 1; view 2 completely inactive (0)
    k_b = cam_k.view(1, 1, 3, 3).expand(1, 3, 3, 3).contiguous()
    c2w_b = c2w.view(1, 1, 4, 4).expand(1, 3, 4, 4).contiguous()

    voxels = torch.tensor(
        [
            [
                [0.0, 0.0, 0.50],  # FREE in active views 0,1
                [0.0, 0.0, 1.005],  # SURFACE in active views 0,1
                [0.0, 0.0, 1.50],  # BEHIND surface -> (0, 0, 1)
                [5.0, 0.0, 1.00],  # Outside FOV -> (0, 0, 1)
                [0.0, 0.0, -0.30],  # Behind camera -> (0, 0, 1)
            ]
        ],
        device=_DEV,
    )
    free_f, surf_f, unk_f = projective_voxel_visibility_gpu(
        voxels, d_drop, k_b, c2w_b, margin_m=0.015
    )
    assert torch.allclose(free_f + surf_f + unk_f, torch.ones_like(free_f), atol=1e-6)
    assert torch.allclose(
        free_f[0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=_DEV), atol=1e-5
    )
    assert torch.allclose(
        surf_f[0], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], device=_DEV), atol=1e-5
    )
    assert torch.allclose(
        unk_f[0], torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], device=_DEV), atol=1e-5
    )
    # Dropping views 1 & 2 in V=3 matches native V=1 to < 1e-6.
    d_v1_pad = torch.zeros((1, 3, h, w), device=_DEV, dtype=torch.uint16)
    d_v1_pad[:, 0] = 10000
    f_pad, s_pad, u_pad = projective_voxel_visibility_gpu(
        voxels, d_v1_pad, k_b, c2w_b, margin_m=0.015
    )
    f_nat, s_nat, u_nat = projective_voxel_visibility_gpu(
        voxels, d_v1_pad[:, :1], k_b[:, :1], c2w_b[:, :1], margin_m=0.015
    )
    assert torch.allclose(f_pad, f_nat, atol=1e-6)
    assert torch.allclose(s_pad, s_nat, atol=1e-6)
    assert torch.allclose(u_pad, u_nat, atol=1e-6)

    # 2) Partial hole in an ACTIVE view 2 -> (2/3, 0, 1/3) and (0, 2/3, 1/3).
    d_part = d_drop.clone()
    d_part[:, 2, :10, :10] = 10000  # View 2 active on corner, hole at center
    fp, sp, up = projective_voxel_visibility_gpu(
        voxels, d_part, k_b, c2w_b, margin_m=0.015
    )
    assert torch.allclose(fp + sp + up, torch.ones_like(fp), atol=1e-6)
    assert torch.allclose(
        fp[0], torch.tensor([2 / 3, 0.0, 0.0, 0.0, 0.0], device=_DEV), atol=1e-5
    )
    assert torch.allclose(
        sp[0], torch.tensor([0.0, 2 / 3, 0.0, 0.0, 0.0], device=_DEV), atol=1e-5
    )
    assert torch.allclose(
        up[0], torch.tensor([1 / 3, 1 / 3, 1.0, 1.0, 1.0], device=_DEV), atol=1e-5
    )


def test_degradation_moving_cam_no_sync_ghost_and_real_obs_skip_d435() -> None:
    """Moving cameras skip sync_jitter; is_real_obs skips synthetic D435 sensor noise."""
    bsz, win_l, n_v, h, w = 4, 4, 2, 48, 64
    z_levels = torch.tensor([0.60, 0.80, 1.00, 1.20], device=_DEV)
    d = (
        (z_levels / DEPTH_SCALE_M)
        .round()
        .to(torch.uint16)
        .view(1, win_l, 1, 1, 1)
        .expand(bsz, win_l, n_v, h, w)
        .contiguous()
    )
    k = _make_cam_k(h, w).view(1, 1, 1, 3, 3).expand(bsz, win_l, n_v, 3, 3).to(_DEV)
    # View 0 moves across L; view 1 stays static.
    c2w = (
        torch.eye(4, device=_DEV)
        .view(1, 1, 1, 4, 4)
        .expand(bsz, win_l, n_v, 4, 4)
        .clone()
    )
    for li in range(win_l):
        c2w[:, li, 0, 0, 3] = 0.05 * li
    xyz, _, val = unproject_depth_batch(d, k, c2w, None)

    d_jit, _, v_jit = apply_window_degradation_gpu(
        d,
        xyz,
        val,
        k,
        c2w,
        None,
        mode="sensor_only",
        rng_seed=19,
        sync_jitter=True,
        drop_views=False,
    )
    z_jit = d_jit.to(torch.float32) * DEPTH_SCALE_M
    # Moving view 0 must NEVER shift frame index (median stays within 2 cm of own frame).
    for b in range(bsz):
        for li in range(win_l):
            m = v_jit[b, li, 0]
            assert m.any()
            assert (
                abs(
                    float(z_jit[b, li, 0][m].median().item())
                    - float(z_levels[li].item())
                )
                < 0.02
            )

    # is_real_obs=[True, False, True, False]: real samples retain exact original depth values
    # on surviving pixels (no synthetic ripple/z^2/quantization) while sim gets 1 mm D435 noise.
    is_real = torch.tensor([True, False, True, False], device=_DEV)
    d_mix, _, v_mix = apply_window_degradation_gpu(
        d,
        xyz,
        val,
        k,
        c2w,
        None,
        mode="d435",
        rng_seed=23,
        sync_jitter=False,
        drop_views=False,
        is_real_obs=is_real,
    )
    d_mix_i32 = d_mix.to(torch.int32)
    d_i32 = d.to(torch.int32)
    for b in (0, 2):
        surv = v_mix[b]
        assert surv.any()
        assert torch.equal(d_mix_i32[b][surv], d_i32[b][surv])
    for b in (1, 3):
        surv = v_mix[b]
        assert surv.any()
        # 1 mm quantization -> every surviving sim pixel is a multiple of 10 * 0.1 mm.
        assert ((d_mix_i32[b][surv] % 10) == 0).all()
        assert not torch.equal(d_mix_i32[b][surv], d_i32[b][surv])


def test_morton3d_sort_voxels_subvoxel_offset_and_overflow() -> None:
    torch.manual_seed(0)
    # Batch 0: 3 known points in 2 cells + 1 out-of-core point; Batch 1: empty (all invalid).
    pts = torch.tensor(
        [
            [
                [0.001, 0.002, 0.003],
                [0.004, 0.001, 0.002],  # same 5 mm voxel as pt 0
                [-0.102, 0.051, -0.023],
                [0.500, 0.000, 0.000],  # outside core_half=0.20
            ],
            [[0.0, 0.0, 0.0]] * 4,
        ],
        device=_DEV,
    )
    valid = torch.tensor(
        [[True, True, True, True], [False, False, False, False]], device=_DEV
    )
    feats = torch.tensor(
        [[[1.0, 0.0], [3.0, 2.0], [5.0, 6.0], [9.0, 9.0]], [[0.0, 0.0]] * 4],
        device=_DEV,
    )
    out = morton3d_sort_voxels(
        pts, valid, voxel_size=0.005, max_voxels=16, core_half=0.20, feats=feats
    )

    assert int(out["voxel_valid"][0].sum().item()) == 2
    assert int(out["voxel_valid"][1].sum().item()) == 0
    assert out["voxel_valid"][0, :2].all() and not out["voxel_valid"][0, 2:].any()
    # Strictly increasing Morton order across valid voxels
    assert int(out["morton_code"][0, 0].item()) < int(out["morton_code"][0, 1].item())
    # Exact subvoxel offset recovery
    rec = out["voxel_centers"][0, :2] + out["subvoxel_offset"][0, :2]
    assert torch.allclose(rec, out["voxel_pts"][0, :2], atol=1e-6)
    assert float(out["subvoxel_offset"][0, :2].abs().max().item()) <= 0.0025 + 1e-6
    # Check pooled mean of the 2-point voxel
    idx_2pt = int(torch.argmax(out["voxel_counts"][0, :2]).item())
    assert torch.allclose(
        out["voxel_pts"][0, idx_2pt],
        torch.tensor([0.0025, 0.0015, 0.0025], device=_DEV),
        atol=1e-6,
    )
    assert torch.allclose(
        out["voxel_feats"][0, idx_2pt], torch.tensor([2.0, 1.0], device=_DEV), atol=1e-6
    )

    # Overflow path: > max_voxels unique voxels keeps exact max_voxels distinct Morton-sorted voxels.
    dense_pts = (torch.rand((2, 4096, 3), device=_DEV) - 0.5) * 0.38
    dense_val = torch.ones((2, 4096), device=_DEV, dtype=torch.bool)
    ov = morton3d_sort_voxels(
        dense_pts, dense_val, voxel_size=0.005, max_voxels=128, core_half=0.20
    )
    assert ov["voxel_valid"].all()
    assert (ov["morton_code"][:, 1:] > ov["morton_code"][:, :-1]).all()
    assert float(ov["subvoxel_offset"].abs().max().item()) <= 0.0025 + 1e-6


def test_intralink_strain_ignores_cross_joint_motion_and_kabsch_origin_invariant() -> (
    None
):
    # Articulated cabinet: link_id=1 (drawer) translates +10 cm; link_id=2 (base) stays still.
    # Both belong to the SAME obj_id=1, separated strictly by link_id!
    pts_l1 = torch.tensor(
        [[0.50, 0.10, 0.10], [0.54, 0.10, 0.10], [0.50, 0.14, 0.10], [0.50, 0.10, 0.14]]
    )
    pts_l2 = torch.tensor(
        [[0.60, 0.10, 0.10], [0.64, 0.10, 0.10], [0.60, 0.14, 0.10], [0.60, 0.10, 0.14]]
    )
    q_pos = torch.cat([pts_l1, pts_l2], dim=0).unsqueeze(0)  # [1, 8, 3]
    link_id = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
    mask = torch.ones((1, 8, 2), dtype=torch.bool)

    # Drawer slides +10 cm cleanly; cabinet stays fixed -> exact rigid per link, 10 cm cross-joint motion!
    disp = torch.zeros((1, 8, 2, 3))
    disp[0, :4, 0, 0] = 0.05
    disp[0, :4, 1, 0] = 0.10
    res_rigid = compute_intralink_strain_and_pose(q_pos, disp, disp, link_id, mask)
    assert res_rigid["intralink_strain_pct"] is not None
    assert (
        res_rigid["intralink_strain_pct"] < 1e-4
    )  # ZERO strain despite 10 cm cross-joint motion!
    assert res_rigid["kabsch_trans_mm"] < 1e-4
    assert res_rigid["kabsch_rot_deg"] < 1e-3

    # Stretch link 1 by +10% along all axes -> strain should be ~10%.
    disp_stretch = disp.clone()
    ctr1 = pts_l1.mean(dim=0)
    disp_stretch[0, :4, 1] += 0.10 * (pts_l1 - ctr1)
    res_str = compute_intralink_strain_and_pose(
        q_pos, disp_stretch, disp, link_id, mask
    )
    assert (
        2.45 < float(res_str["intralink_strain_pct"]) < 2.55
    )  # 1 of 4 (link, h) groups stretched 10%

    # Pure 15-deg rotation about link 1 centroid (far from world origin!): trans error must stay 0 mm!
    ang = math.radians(15.0)
    rz = torch.tensor(
        [
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    pred_rot = torch.zeros((1, 4, 1, 3))
    pred_rot[0, :, 0] = (pts_l1 - ctr1) @ rz.T + ctr1 - pts_l1
    res_rot = compute_intralink_strain_and_pose(
        pts_l1.unsqueeze(0),
        pred_rot,
        torch.zeros_like(pred_rot),
        torch.ones((1, 4), dtype=torch.long),
        torch.ones((1, 4, 1), dtype=torch.bool),
    )
    assert float(res_rot["kabsch_trans_mm"]) < 1e-3
    assert abs(float(res_rot["kabsch_rot_deg"]) - 15.0) < 0.05


def test_counterfactual_e_cf_oracle_and_matched_rigid_perturbation() -> None:
    torch.manual_seed(0)
    bsz, hor, n_p = 6, 4, 32
    ee_a = torch.randn((bsz, hor, n_p, 3)) * 0.04 + torch.tensor([0.4, 0.0, 0.1])
    # Rigid shift for twin B
    shift = torch.tensor([0.04, -0.03, 0.02]).view(1, 1, 1, 3) * torch.arange(
        1, hor + 1
    ).view(1, hor, 1, 1)
    ee_b = ee_a + shift
    ee_pert = apply_matched_rigid_ee_perturbation(ee_a, ee_b, seed=7)

    # 1) Exact Frobenius norm match: ||ee_pert - ee_a||_F == ||ee_b - ee_a||_F
    norm_ab = (ee_b - ee_a).reshape(bsz, -1).norm(dim=-1)
    norm_ap = (ee_pert - ee_a).reshape(bsz, -1).norm(dim=-1)
    assert torch.allclose(norm_ap, norm_ab, rtol=1e-4, atol=1e-5)

    # 2) Exact intra-gripper rigidity (0% pairwise edge deformation across all 32 EE points!)
    for b in range(bsz):
        for h in range(hor):
            d0 = torch.cdist(
                ee_a[b, h], ee_a[b, h], compute_mode="donot_use_mm_for_euclid_dist"
            )
            dp = torch.cdist(
                ee_pert[b, h],
                ee_pert[b, h],
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            assert float((dp - d0).abs().max().item()) < 1e-5

    # 3) E_cf exact zero on oracle, exact gt_cf_effect on action-blind predictor, valid CIs.
    gt_a = torch.randn((bsz, 16, hor, 3)) * 0.02
    gt_b = gt_a + 0.05
    mask = torch.ones((bsz, 16, hor), dtype=torch.bool)
    pids = np.array([0, 0, 1, 1, 2, 2])
    cf_oracle = compute_counterfactual_metrics_v2(
        gt_a, gt_b, gt_a, gt_b, mask, pred_noise=gt_a + 0.01, pair_ids=pids
    )
    assert cf_oracle["e_cf_mm"] == pytest.approx(0.0, abs=1e-6)
    assert cf_oracle["e_cf_ci95"] == [
        pytest.approx(0.0, abs=1e-6),
        pytest.approx(0.0, abs=1e-6),
    ]
    assert cf_oracle["n_clusters"] == 3

    cf_blind = compute_counterfactual_metrics_v2(
        gt_a, gt_a, gt_a, gt_b, mask, pair_ids=pids
    )
    assert cf_blind["e_cf_mm"] == pytest.approx(cf_blind["gt_cf_effect_mm"], rel=1e-4)
    assert cf_blind["e_cf_ci95"][0] <= cf_blind["e_cf_mm"] <= cf_blind["e_cf_ci95"][1]


def test_hidden_locked_audit_constant_precontact_and_post_excitation() -> None:
    assert compute_auroc(
        np.array([1, 0, 1, 0]), np.array([5.0, 5.0, 5.0, 5.0])
    ) == pytest.approx(0.50)

    # 4 articulated drawer episodes (2 locked, 2 unlocked), t=0..7, contact at t=3.
    # Plus 2 non-articulated push_topple episodes that must be strictly filtered out!
    rows_locked, rows_score, rows_ts, rows_cf, rows_ep, rows_it, rows_sub = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for ep, is_locked in ((0, True), (1, True), (2, False), (3, False)):
        for t in range(8):
            rows_locked.append(is_locked)
            # Constant score before contact (t < 3); clear separation for t >= 5 (t_contact + 2)
            sc = 1.0 if t < 3 else (0.5 if is_locked else 15.0)
            rows_score.append(sc)
            rows_ts.append(t)
            rows_cf.append(t >= 3)
            rows_ep.append(ep)
            rows_it.append(INTERACTION_ARTICULATED)
            rows_sub.append(ART_SLIDE_DRAWER)
    # Contaminating non-articulated episodes with huge pre-contact motion score (would fake leakage if unfiltered!)
    for ep in (10, 11):
        for t in range(8):
            rows_locked.append(False)
            rows_score.append(50.0)
            rows_ts.append(t)
            rows_cf.append(False)
            rows_ep.append(ep)
            rows_it.append(INTERACTION_PUSH_TOPPLE)
            rows_sub.append("push_single")

    res = audit_hidden_locked_v2(
        np.array(rows_locked),
        np.array(rows_score),
        np.array(rows_ts),
        contact_flag=np.array(rows_cf),
        episode_id=np.array(rows_ep),
        interaction_type=np.array(rows_it),
        submode=np.array(rows_sub),
    )
    assert res["n_articulated_frames"] == 32
    assert res["pre_contact_auroc"] == pytest.approx(0.50, abs=1e-6)
    assert res["pre_contact_ok"] is True
    assert res["post_excitation_auroc"] == pytest.approx(1.0, abs=1e-6)
    assert res["post_excitation_ok"] is True
    assert res["status"] == "OK"

    # Leaky pre-contact predictor triggers LEAKAGE_WARNING.
    leaky = np.where(~np.array(rows_locked), 10.0, 0.0)
    res_leak = audit_hidden_locked_v2(
        np.array(rows_locked),
        leaky,
        np.array(rows_ts),
        contact_flag=np.array(rows_cf),
        episode_id=np.array(rows_ep),
        interaction_type=np.array(rows_it),
        submode=np.array(rows_sub),
    )
    assert res_leak["pre_contact_auroc"] == pytest.approx(1.0)
    assert res_leak["status"] == "LEAKAGE_WARNING"


def test_orthogonal_physical_vs_observability_and_tracker_v2() -> None:
    # Deep solid points that are 100% camera-UNKNOWN must still score as physical SOLID!
    gt_sdf = torch.tensor([[-0.015, -0.012, 0.020, 0.018]])
    pred_sdf = torch.tensor([[-0.014, -0.011, 0.019, 0.017]])
    gt_obs = torch.tensor(
        [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
    )
    pred_obs = torch.tensor(
        [[[0.05, 0.05, 0.90], [0.1, 0.8, 0.1], [0.9, 0.05, 0.05], [0.05, 0.05, 0.90]]]
    )
    po = compute_physical_vs_observability_metrics_v2(
        {"sdf": pred_sdf}, {"sdf": gt_sdf}, pred_obs, gt_obs
    )
    assert po["physical"]["solid_iou"] == pytest.approx(1.0)
    assert po["physical"]["pr_gt5mm"] == pytest.approx(0.0)
    assert po["physical"]["sdf_mae_unobserved_mm"] == pytest.approx(1.0, abs=1e-4)
    assert po["observability"]["obs_unknown_auroc"] == pytest.approx(1.0)

    # Baselines + SplitMetricsTrackerV2 split enforcement & NSS_epe / minADE_K.
    ang = math.radians(10.0)
    rz = torch.tensor(
        [
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    p_prev = torch.tensor(
        [[0.10, 0.0, 0.0], [0.14, 0.0, 0.0], [0.10, 0.04, 0.0], [0.0, 0.0, 0.0]]
    )
    p_curr = p_prev.clone()
    p_curr[:3] = p_prev[:3] @ rz.T
    p_f1 = p_curr.clone()
    p_f1[:3] = p_curr[:3] @ rz.T
    p_f2 = p_f1.clone()
    p_f2[:3] = p_f1[:3] @ rz.T

    batch = {
        "cond_mode": torch.tensor([COND_PASSIVE]),
        "query_pts": p_curr.unsqueeze(0),
        "query_pts_future": torch.stack([p_f1, p_f2], dim=1).unsqueeze(0),
        "query_prev_delta": (p_curr - p_prev).unsqueeze(0),
        "query_prev_valid": torch.ones((1, 4), dtype=torch.bool),
        "query_obj_id": torch.tensor([[1, 1, 1, 0]]),
        "query_link_id": torch.tensor([[1, 1, 1, 0]]),
        "query_vis_future": torch.tensor(
            [[[True, True], [True, True], [False, False], [True, True]]]
        ),
        "query_valid_future": torch.ones((1, 4, 2), dtype=torch.bool),
        "hidden_locked": torch.tensor([False]),
        "ee_pts_obs": torch.zeros((1, 4, 3)),
        "ee_pts_cmd_future": torch.ones((1, 2, 4, 3)) * 0.2,
    }
    bases = compute_baselines_v2(batch, batch["query_pts"])
    gt_disp = batch["query_pts_future"] - batch["query_pts"][:, :, None, :]
    # B_rigid extrapolates pure rotation exactly, beating B1 Const-Vel; B_agent strictly 0 in PASSIVE!
    assert (
        float((bases["b_rigid"][0, :3] - gt_disp[0, :3]).norm(dim=-1).max().item())
        < 1e-5
    )
    assert (
        float((bases["b1_const_vel"][0, :3] - gt_disp[0, :3]).norm(dim=-1).max().item())
        > 1e-3
    )
    assert torch.equal(bases["b_agent"], torch.zeros_like(bases["b_agent"]))

    tracker = SplitMetricsTrackerV2("passive")
    # Mixing interventional batch into passive tracker must raise ValueError!
    bad = dict(batch, cond_mode=torch.tensor([COND_INTERVENTIONAL]))
    with pytest.raises(ValueError, match="Mixed cond_mode"):
        tracker.update(bad, {"pred_disp_world": gt_disp.unsqueeze(1)})
    # Passing pred_disp_local (without pred_disp_world) must be rejected.
    with pytest.raises(KeyError, match="pred_disp_world"):
        tracker.update(batch, {"pred_disp_local": gt_disp.unsqueeze(1)})
    # Passing non-simplex gt_obs must raise ValueError instead of silently softmaxing.
    with pytest.raises(ValueError, match="simplex"):
        compute_physical_vs_observability_metrics_v2(
            {"sdf": pred_sdf},
            {"sdf": gt_sdf},
            pred_obs,
            torch.tensor([[[2.0, -1.0, 0.5]] * 4]),
        )
    # Logits for pred_obs are still converted via softmax cleanly.
    po_logits = compute_physical_vs_observability_metrics_v2(
        {"sdf": pred_sdf},
        {"sdf": gt_sdf},
        torch.tensor(
            [
                [
                    [-3.0, -3.0, 3.0],
                    [-3.0, 3.0, -3.0],
                    [3.0, -3.0, -3.0],
                    [-3.0, -3.0, 3.0],
                ]
            ]
        ),
        gt_obs,
    )
    assert po_logits["observability"]["obs_unknown_f1"] == pytest.approx(1.0)

    # Feed 8 stochastic samples where sample 0 is oracle and others have small noise.
    samples = gt_disp.unsqueeze(1).repeat(1, 8, 1, 1, 1)
    samples[:, 1:] += 0.002
    tracker.update(batch, {"pred_disp_world": samples})
    s = tracker.summarize()
    dm = s["strata"]["dynamic_mover"]
    assert dm["minade_5_mm"] == pytest.approx(0.0, abs=1e-5)
    assert dm["minade_8_mm"] == pytest.approx(0.0, abs=1e-5)
    assert dm["energy_score_mm"] is not None
    assert s["dynamic_mover_energy_score_mm"] == pytest.approx(dm["energy_score_mm"])
    assert dm["nss_epe"] == pytest.approx(
        1.0 - dm["mean_epe_mm"] / dm["b1_const_vel_mm"], rel=1e-5
    )
    assert s["strata"]["static_env"]["count"] == 2
    assert s["strata"]["occluded"]["count"] == 2
    assert s["by_lock_mode"]["unlocked"]["dynamic_mover"]["count"] == dm["count"]
    assert s["by_lock_mode"]["locked"]["dynamic_mover"]["count"] == 0

    # Verify B_agent activates in OBSERVATIONAL & INTERVENTIONAL modes.
    for cm, key in (
        (COND_OBSERVATIONAL, "ee_pts_obs_future"),
        (COND_INTERVENTIONAL, "ee_pts_cmd_future"),
    ):
        b_m = dict(batch, cond_mode=torch.tensor([cm]))
        b_m["ee_pts_obs"] = torch.tensor(
            [
                [
                    [0.11, 0.0, 0.0],
                    [0.12, 0.01, 0.0],
                    [0.11, 0.02, 0.01],
                    [0.10, 0.0, 0.01],
                ]
            ]
        )
        b_m[key] = b_m["ee_pts_obs"].unsqueeze(1).repeat(1, 2, 1, 1) + 0.03
        bm = compute_baselines_v2(b_m, b_m["query_pts"])
        assert float(bm["b_agent"][0, :3].norm(dim=-1).mean().item()) > 0.02


def test_degradation_depth_holes_no_phantoms_and_independent_bleed_rng() -> None:
    """Regression (1): depth==0 holes must not create 24 cm phantoms; u_bleed != u_drop."""
    bsz, win_l, n_v, h, w = 4, 2, 2, 64, 80
    cam_k = (
        _make_cam_k(h, w)
        .view(1, 1, 1, 3, 3)
        .expand(bsz, win_l, n_v, 3, 3)
        .contiguous()
        .to(_DEV)
    )
    c2w = (
        torch.eye(4, device=_DEV)
        .view(1, 1, 1, 4, 4)
        .expand(bsz, win_l, n_v, 4, 4)
        .contiguous()
    )
    # Flat 1.0 m surface with large interior depth==0 holes.
    depth = torch.full((bsz, win_l, n_v, h, w), 10000, device=_DEV, dtype=torch.uint16)
    depth[..., 18:46, 24:56] = 0
    xyz, _, val = unproject_depth_batch(depth, cam_k, c2w, None)

    for mode in ("sensor_only", "d435"):
        d_out, _, v_out = apply_window_degradation_gpu(
            depth, xyz, val, cam_k, c2w, None, mode=mode, rng_seed=17, sync_jitter=False
        )
        z_out = d_out.to(dtype=torch.float32) * DEPTH_SCALE_M
        assert v_out.any()
        # Zero-depth hole pixels must stay invalid and zero.
        assert not v_out[..., 18:46, 24:56].any()
        assert (d_out.to(torch.int32)[..., 18:46, 24:56] == 0).all()
        # Surviving pixels right next to the hole must stay near 1.0 m (no 24 cm phantom!).
        max_dev_mm = float(((z_out[v_out] - 1.0).abs().max().item()) * 1000.0)
        assert max_dev_mm < 30.0, (
            f"mode={mode} depth-hole phantom dev={max_dev_mm:.1f} mm"
        )

    # Even if caller passes all-True valid mask, depth==0 holes must not resurrect as 0.02 m.
    d_hole, _, v_hole = apply_window_degradation_gpu(
        depth,
        xyz,
        torch.ones_like(val),
        cam_k,
        c2w,
        None,
        mode="sensor_only",
        rng_seed=19,
        sync_jitter=False,
    )
    assert not v_hole[..., 18:46, 24:56].any()
    assert (d_hole.to(torch.int32)[..., 18:46, 24:56] == 0).all()

    # Decoupled u_bleed vs u_drop: surviving edge pixels on a real step span bleed_a < 0.35.
    step_d = torch.full((16, 1, 1, 64, 80), 10000, device=_DEV, dtype=torch.uint16)
    step_d[..., :40] = 6000  # 0.60 m vs 1.00 m vertical step at col 40
    k_s = _make_cam_k(64, 80).view(1, 1, 1, 3, 3).expand(16, 1, 1, 3, 3).to(_DEV)
    c_s = torch.eye(4, device=_DEV).view(1, 1, 1, 4, 4).expand(16, 1, 1, 4, 4)
    x_s = torch.zeros((16, 1, 1, 64, 80, 3), device=_DEV)
    v_s = torch.ones((16, 1, 1, 64, 80), device=_DEV, dtype=torch.bool)
    d_st, _, v_st = apply_window_degradation_gpu(
        step_d,
        x_s,
        v_s,
        k_s,
        c_s,
        None,
        mode="sensor_only",
        rng_seed=31,
        sync_jitter=False,
    )
    z_st = d_st.to(torch.float32) * DEPTH_SCALE_M
    # At col 40 (k_dil=5), z_blur = (2*0.6 + 3*1.0)/5 = 0.84 -> full delta = 0.16 m.
    # Coupled u_edge forced bleed_a >= 0.35 (shift >= 56 mm); decoupled spans bleed_a in [0.20, 0.70].
    base_right = z_st[:, 0, 0, 10:54, 55:68].median(dim=-1).values.median(dim=-1).values
    col40 = z_st[:, 0, 0, 10:54, 40]
    col40_v = v_st[:, 0, 0, 10:54, 40]
    shifts = (base_right[:, None] - col40)[col40_v]
    assert shifts.numel() > 200
    low_alpha_frac = float((shifts < 0.048).float().mean().item())
    assert low_alpha_frac > 0.10, (
        f"Surviving edge pixels truncated at high bleed alpha: frac={low_alpha_frac:.3f}"
    )


def test_morton3d_and_world_occlusion_nan_inf_in_invalid_slots() -> None:
    """Regression (2): NaN/Inf in valid=False must never poison last voxel or anchor."""
    pts_clean = torch.tensor(
        [
            [
                [0.001, 0.002, 0.003],
                [0.004, 0.001, 0.002],
                [-0.080, 0.040, -0.020],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ],
        device=_DEV,
    )
    feats_clean = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]],
        device=_DEV,
    )
    valid = torch.tensor([[True, True, True, False, False, False]], device=_DEV)

    pts_bad = pts_clean.clone()
    pts_bad[0, 3] = float("nan")
    pts_bad[0, 4] = float("inf")
    pts_bad[0, 5] = float("-inf")
    feats_bad = feats_clean.clone()
    feats_bad[0, 3] = float("nan")
    feats_bad[0, 4] = float("inf")
    feats_bad[0, 5] = float("-inf")

    ref = morton3d_sort_voxels(
        pts_clean, valid, voxel_size=0.005, max_voxels=8, feats=feats_clean
    )
    got = morton3d_sort_voxels(
        pts_bad, valid, voxel_size=0.005, max_voxels=8, feats=feats_bad
    )
    for key in ("voxel_pts", "voxel_centers", "subvoxel_offset", "voxel_feats"):
        assert torch.isfinite(got[key]).all()
        assert torch.equal(got[key], ref[key])

    # Overflow path with NaN/Inf in invalid slots.
    torch.manual_seed(5)
    dense_clean = (torch.rand((2, 1024, 3), device=_DEV) - 0.5) * 0.36
    dense_val = torch.ones((2, 1024), device=_DEV, dtype=torch.bool)
    dense_val[:, -100:] = False
    dense_clean[~dense_val] = 0.0
    dense_bad = dense_clean.clone()
    dense_bad[:, -100:-50] = float("nan")
    dense_bad[:, -50:] = float("inf")
    ov_ref = morton3d_sort_voxels(dense_clean, dense_val, max_voxels=64)
    ov_got = morton3d_sort_voxels(dense_bad, dense_val, max_voxels=64)
    assert torch.isfinite(ov_got["voxel_pts"]).all()
    assert torch.equal(ov_got["voxel_pts"], ov_ref["voxel_pts"])

    # World occlusion with agent_pos=None and NaN/Inf in invalid xyz_w pixels.
    h, w = 32, 40
    cam_k = _make_cam_k(h, w).view(1, 1, 1, 3, 3).expand(2, 2, 1, 3, 3).to(_DEV)
    c2w = torch.eye(4, device=_DEV).view(1, 1, 1, 4, 4).expand(2, 2, 1, 4, 4)
    d = torch.full((2, 2, 1, h, w), 8000, device=_DEV, dtype=torch.uint16)
    xyz_c, _, val_c = unproject_depth_batch(d, cam_k, c2w, None)
    xyz_nan = xyz_c.clone()
    xyz_nan[~val_c] = float("nan")
    _, x_ref, v_ref = apply_window_degradation_gpu(
        d, xyz_c, val_c, cam_k, c2w, None, mode="world_only", rng_seed=42
    )
    _, x_nan, v_nan = apply_window_degradation_gpu(
        d, xyz_nan, val_c, cam_k, c2w, None, mode="world_only", rng_seed=42
    )
    assert torch.isfinite(x_nan).all()
    assert torch.equal(v_nan, v_ref)
    assert torch.equal(x_nan, x_ref)


def test_sync_jitter_bounds() -> None:
    """Regression (3): sync_jitter stays strictly within +-1 frame."""
    bsz, win_l, n_v, h, w = 16, 5, 3, 32, 40
    z_levels = torch.tensor([0.50, 0.65, 0.80, 0.95, 1.10], device=_DEV)
    d = (
        (z_levels / DEPTH_SCALE_M)
        .round()
        .to(torch.uint16)
        .view(1, win_l, 1, 1, 1)
        .expand(bsz, win_l, n_v, h, w)
        .contiguous()
    )
    k = _make_cam_k(h, w).view(1, 1, 1, 3, 3).expand(bsz, win_l, n_v, 3, 3).to(_DEV)
    c2w = torch.eye(4, device=_DEV).view(1, 1, 1, 4, 4).expand(bsz, win_l, n_v, 4, 4)
    xyz, _, val = unproject_depth_batch(d, k, c2w, None)

    d_nojit, _, v_nojit = apply_window_degradation_gpu(
        d, xyz, val, k, c2w, None, mode="sensor_only", rng_seed=11, sync_jitter=False
    )
    z_nojit = d_nojit.to(torch.float32) * DEPTH_SCALE_M
    for b in range(bsz):
        for li in range(win_l):
            for vi in range(n_v):
                m = v_nojit[b, li, vi]
                if m.any():
                    med = float(z_nojit[b, li, vi][m].median().item())
                    assert abs(med - float(z_levels[li].item())) < 0.02

    d_jit, _, v_jit = apply_window_degradation_gpu(
        d, xyz, val, k, c2w, None, mode="sensor_only", rng_seed=11, sync_jitter=True
    )
    z_jit = d_jit.to(torch.float32) * DEPTH_SCALE_M
    shifted_streams = 0
    for b in range(bsz):
        for vi in range(n_v):
            stream_shifted = False
            for li in range(win_l):
                m = v_jit[b, li, vi]
                if not m.any():
                    continue
                med = float(z_jit[b, li, vi][m].median().item())
                nearest_l = int(torch.argmin((z_levels - med).abs()).item())
                assert abs(nearest_l - li) <= 1, (
                    f"sync_jitter out of bounds: li={li}, nearest_l={nearest_l}"
                )
                assert abs(med - float(z_levels[nearest_l].item())) < 0.02
                if nearest_l != li:
                    stream_shifted = True
            if stream_shifted:
                shifted_streams += 1
    assert shifted_streams > 0


def test_energy_score_propriety_and_min_ade_joint_anti_cheat() -> None:
    """Regression (4): Energy Score strict propriety & joint scene-level minADE anti-cheat."""
    # Exact point-mass oracle -> ES == 0, spread == 0.
    gt0 = torch.tensor([[[[0.02, -0.01, 0.03]]]])
    m0 = torch.ones((1, 1, 1), dtype=torch.bool)
    es0, sp0 = compute_energy_score_mm(gt0.unsqueeze(1).repeat(1, 8, 1, 1, 1), gt0, m0)
    assert es0 == pytest.approx(0.0, abs=1e-6)
    assert sp0 == pytest.approx(0.0, abs=1e-6)

    # Bimodal true distribution Y in {-20 mm, +20 mm} along X: true Q minimizes expected ES!
    gen = torch.Generator().manual_seed(0)
    bsz, n_m = 1024, 32
    d_m = 0.020
    y_sign = torch.where(torch.rand((bsz, 1, 1), generator=gen) < 0.5, -1.0, 1.0)
    target = torch.zeros((bsz, 1, 1, 3))
    target[..., 0] = y_sign * d_m
    mask = torch.ones((bsz, 1, 1), dtype=torch.bool)

    s_sign = torch.where(torch.rand((bsz, n_m, 1, 1), generator=gen) < 0.5, -1.0, 1.0)
    s_true = torch.zeros((bsz, n_m, 1, 1, 3))
    s_true[..., 0] = s_sign * d_m
    s_mean = torch.zeros_like(s_true)  # collapsed to mean 0
    s_wide = s_true * 2.0  # over-dispersed
    s_shift = s_true.clone()
    s_shift[..., 0] += 0.015  # shifted

    es_true, _ = compute_energy_score_mm(s_true, target, mask)
    es_mean, _ = compute_energy_score_mm(s_mean, target, mask)
    es_wide, _ = compute_energy_score_mm(s_wide, target, mask)
    es_shift, _ = compute_energy_score_mm(s_shift, target, mask)
    assert 9.0 < es_true < 11.0  # analytic E[ES(Q, Q)] = 0.5 * 20 mm = 10 mm
    assert es_true < es_mean - 5.0
    assert es_true < es_wide - 5.0
    assert es_true < es_shift - 2.0

    # NaN at masked-out entries must not poison compute_energy_score_mm or compute_min_ade_k_mm.
    s_nan = s_true[:2].repeat(1, 1, 2, 1, 1)
    t_nan = target[:2].repeat(1, 2, 1, 1)
    s_nan[:, :, 1] = float("nan")
    m_nan = torch.tensor([[[True], [False]], [[True], [False]]])
    es_ok, sp_ok = compute_energy_score_mm(s_nan, t_nan, m_nan)
    assert math.isfinite(es_ok) and math.isfinite(sp_ok)
    ma_nan = compute_min_ade_k_mm(s_nan, t_nan, m_nan, ks=(4,))
    assert ma_nan["minade_4_mm"] is not None and math.isfinite(ma_nan["minade_4_mm"])

    # Joint-min anti-cheat: two queries move +20 mm together; rollouts 0 & 1 each get only 1 right.
    gt_j = torch.tensor([[[[0.02, 0.0, 0.0]], [[0.02, 0.0, 0.0]]]])  # [1, Q=2, H=1, 3]
    roll0 = torch.tensor([[[[0.02, 0.0, 0.0]], [[-0.02, 0.0, 0.0]]]])
    roll1 = torch.tensor([[[[-0.02, 0.0, 0.0]], [[0.02, 0.0, 0.0]]]])
    roll2 = gt_j.clone()
    samples_j = torch.stack([roll0, roll1, roll2], dim=1)  # [1, K=3, Q=2, H=1, 3]
    mask_j = torch.ones((1, 2, 1), dtype=torch.bool)
    ma_j = compute_min_ade_k_mm(samples_j, gt_j, mask_j, ks=(2, 5))
    # First 2 rollouts each have 20 mm scene ADE (per-query cheating would wrongly report 0 mm!).
    assert ma_j["minade_2_mm"] == pytest.approx(20.0, abs=1e-5)
    assert ma_j["minade_5_mm"] is None  # K=5 > K_avail=3
    assert ma_j["minade_all_mm"] == pytest.approx(0.0, abs=1e-5)


def test_baselines_invalid_ee_v3_oracle_audit_tracker_invariance_and_kabsch() -> None:
    """Regression (5): missing/invalid EE, V=3 oracle F1, audit None, tracker invariance, Kabsch."""
    # 5a) compute_baselines_v2 missing/invalid future EE -> 0 mm (never 519 mm origin teleport!).
    q_pos = torch.tensor([[[0.30, 0.30, 0.30], [0.32, 0.30, 0.30], [0.30, 0.32, 0.30]]])
    ee_obs = torch.tensor(
        [
            [
                [0.31, 0.30, 0.30],
                [0.32, 0.31, 0.30],
                [0.31, 0.32, 0.31],
                [0.30, 0.30, 0.31],
            ]
        ]
    )
    base_b = {
        "cond_mode": torch.tensor([COND_OBSERVATIONAL]),
        "query_pts": q_pos,
        "query_pts_future": q_pos[:, :, None, :].repeat(1, 1, 2, 1),
        "query_obj_id": torch.tensor([[1, 1, 1]]),
        "query_link_id": torch.tensor([[1, 1, 1]]),
        "ee_pts_obs": ee_obs,
    }
    # Missing ee_pts_obs_future in OBSERVATIONAL -> 0 mm, NOT 519.6 mm!
    b_miss_obs = compute_baselines_v2(base_b, q_pos)
    assert float(b_miss_obs["b_agent"].abs().max().item()) < 1e-6
    # Missing ee_pts_cmd_future in INTERVENTIONAL -> 0 mm!
    b_miss_int = compute_baselines_v2(
        dict(base_b, cond_mode=torch.tensor([COND_INTERVENTIONAL])), q_pos
    )
    assert float(b_miss_int["b_agent"].abs().max().item()) < 1e-6
    # DexYCB-style invalid horizon with -1.0 sentinel at h=1, valid +30 mm shift at h=0.
    ee_fut = torch.stack([ee_obs + 0.03, torch.full_like(ee_obs, -1.0)], dim=1)
    for fv_shape in (
        torch.tensor([[True, False]]),  # [B, H]
        torch.tensor([[[True] * 4, [False] * 4]]),  # [B, H, P]
    ):
        b_dex = compute_baselines_v2(
            dict(base_b, ee_pts_obs_future=ee_fut, ee_valid_obs_future=fv_shape), q_pos
        )
        assert torch.allclose(
            b_dex["b_agent"][0, :, 0],
            torch.full((3, 3), 0.03),
            atol=1e-5,
        )
        assert float(b_dex["b_agent"][0, :, 1].abs().max().item()) < 1e-6

    # 5b) obs_unknown_f1 == 1.0 for exact oracle on V=3 (including unknown = 1/3, 2/3!).
    h, w = 32, 40
    cam_k = _make_cam_k(h, w, fx=150.0, fy=150.0).to(_DEV)
    c2w = torch.eye(4, device=_DEV)
    d3 = torch.zeros((1, 3, h, w), device=_DEV, dtype=torch.uint16)
    d3[:, 0] = 10000  # view 0 valid at 1.0 m
    d3[:, 1, :, :20] = 10000  # view 1 valid on left half only
    # view 2 all holes -> left voxels unk=1/3, right voxels unk=2/3, behind-surface unk=1.0
    vox = torch.tensor(
        [[[-0.08, 0.0, 0.5], [0.08, 0.0, 0.5], [0.0, 0.0, 1.5], [-0.08, 0.0, 1.0]]],
        device=_DEV,
    )
    obs_v3 = torch.stack(
        projective_voxel_visibility_gpu(
            vox,
            d3,
            cam_k.view(1, 1, 3, 3).expand(1, 3, 3, 3).contiguous(),
            c2w.view(1, 1, 4, 4).expand(1, 3, 4, 4).contiguous(),
        ),
        dim=-1,
    )
    sdf_v3 = torch.tensor([[-0.01, 0.01, -0.02, 0.0]], device=_DEV)
    po_v3 = compute_physical_vs_observability_metrics_v2(
        {"sdf": sdf_v3}, {"sdf": sdf_v3}, obs_v3, obs_v3
    )
    assert po_v3["observability"]["obs_unknown_f1"] == pytest.approx(1.0)
    assert po_v3["observability"]["obs_unknown_auroc"] == pytest.approx(1.0)
    assert po_v3["observability"]["obs_l1_err"] == pytest.approx(0.0, abs=1e-6)

    # 5c) audit_hidden_locked_v2: post_ok=None or pre_ok=None -> INSUFFICIENT_DATA (never OK!).
    res_no_post = audit_hidden_locked_v2(
        np.array([True, True, False, False]),
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0, 1, 0, 1]),
        t_contact=np.array([5, 5, 5, 5]),
    )
    assert res_no_post["pre_contact_ok"] is True
    assert res_no_post["post_excitation_ok"] is None
    assert res_no_post["status"] == "INSUFFICIENT_DATA"

    res_no_pre = audit_hidden_locked_v2(
        np.array([True, False]),
        np.array([0.5, 12.0]),
        np.array([7, 7]),
        t_contact=np.array([5, 5]),
    )
    assert res_no_pre["pre_contact_ok"] is None
    assert res_no_pre["post_excitation_ok"] is True
    assert res_no_pre["status"] == "INSUFFICIENT_DATA"

    # 5d) SplitMetricsTrackerV2: valid_fut masking + episode_id/t_contact + COND_OBSERVATIONAL t+H<t_contact.
    obs_tracker = SplitMetricsTrackerV2("observational")
    q4 = torch.tensor(
        [[0.10, 0.0, 0.0], [0.14, 0.0, 0.0], [0.10, 0.04, 0.0], [0.0, 0.0, 0.0]]
    )
    for ep_i, locked in ((0, True), (1, False)):
        for t in range(8):
            # H=2, t_contact=5:
            # - t=0,1,2 (t+H < 5): constant 1 mm on valid h=0, huge 999 mm garbage on invalid h=1!
            # - t=3,4 (t < 5 <= t+H): realized future stall visible in ee_pts_obs_future!
            # - t=7 (t >= t_contact+2): clear post-excitation separation.
            pred_d = torch.zeros((1, 1, 4, 2, 3))
            if t <= 2:
                pred_d[0, 0, :3, 0, 0] = 0.001
                # Huge leaky score ONLY on invalid future horizon h=1 (must be masked by valid_fut!).
                pred_d[0, 0, :3, 1, 0] = 0.001 if locked else 0.500
                vfut = torch.tensor([[[True, False]] * 4])
            elif t in (3, 4):
                pred_d[0, 0, :3, :, 0] = 0.001 if locked else 0.040
                vfut = torch.ones((1, 4, 2), dtype=torch.bool)
            else:
                pred_d[0, 0, :3, :, 0] = 0.001 if locked else 0.050
                vfut = torch.ones((1, 4, 2), dtype=torch.bool)
            b_item = {
                "cond_mode": torch.tensor([COND_OBSERVATIONAL]),
                "query_pts": q4.unsqueeze(0),
                "query_pts_future": q4.unsqueeze(0).unsqueeze(2).repeat(1, 1, 2, 1),
                "query_obj_id": torch.tensor([[1, 1, 1, 0]]),
                "query_link_id": torch.tensor([[1, 1, 1, 0]]),
                "query_vis_future": vfut,
                "query_valid_future": vfut,
                "hidden_locked": torch.tensor([locked]),
                "timestep": torch.tensor([t]),
                "episode_id": [f"ep_{ep_i}"],
                "t_contact": torch.tensor([5]),
                "interaction_type": torch.tensor([INTERACTION_ARTICULATED]),
                "submode": [ART_SLIDE_DRAWER],
            }
            obs_tracker.update(b_item, {"pred_disp_world": pred_d})
    obs_sum = obs_tracker.summarize()["hidden_locked_audit"]
    assert obs_sum["pre_contact_count"] == 6  # t=0,1,2 across 2 episodes (t+2 < 5)
    assert obs_sum["pre_contact_auroc"] == pytest.approx(0.50, abs=1e-6)
    assert obs_sum["post_excitation_auroc"] == pytest.approx(1.0, abs=1e-6)
    assert obs_sum["status"] == "OK"

    # 5e) SplitMetricsTrackerV2 batch-size invariance across ALL metrics (bsz=7 vs [1,2,1,3] vs [1]*7).
    torch.manual_seed(123)
    n_items, n_q, hor, n_m, n_p = 7, 8, 3, 4, 12
    q_all = torch.randn((n_items, n_q, 3)) * 0.05 + torch.tensor([0.2, 0.0, 0.1])
    gt_d = torch.randn((n_items, n_q, hor, 3)) * 0.02
    gt_d[:, 6:] = 0.0  # static_env queries
    pred_s = gt_d[:, None] + torch.randn((n_items, n_m, n_q, hor, 3)) * 0.008
    q_obj = torch.tensor([[1, 1, 1, 2, 2, 2, 0, 0]] * n_items)
    q_vis = torch.rand((n_items, n_q, hor)) > 0.25
    q_val_f = torch.rand((n_items, n_q, hor)) > 0.15
    q_val_f[:, :3, 0] = True
    # Vary valid counts heavily per item to expose any unweighted batch averaging!
    q_val_f[0, 3:] = False
    q_val_f[1, 4:] = False
    gt_sdf_all = torch.randn((n_items, n_p)) * 0.02
    pred_sdf_all = gt_sdf_all + torch.randn((n_items, n_p)) * 0.006
    gt_nrm_all = torch.nn.functional.normalize(torch.randn((n_items, n_p, 3)), dim=-1)
    pred_nrm_all = torch.nn.functional.normalize(
        gt_nrm_all + 0.15 * torch.randn((n_items, n_p, 3)), dim=-1
    )
    gt_obs_all = torch.softmax(torch.randn((n_items, n_p, 3)), dim=-1)
    gt_obs_all[:, 0] = torch.tensor([0.0, 0.0, 1.0])
    pred_obs_all = torch.softmax(torch.randn((n_items, n_p, 3)), dim=-1)
    phys_vm = torch.ones((n_items, n_p), dtype=torch.bool)
    phys_vm[0, 3:] = False  # unbalanced physical valid counts across items

    full_batch = {
        "cond_mode": torch.full((n_items,), COND_PASSIVE, dtype=torch.long),
        "query_pts": q_all,
        "query_pts_future": q_all[:, :, None, :] + gt_d,
        "query_prev_delta": torch.randn((n_items, n_q, 3)) * 0.01,
        "query_prev_valid": torch.ones((n_items, n_q), dtype=torch.bool),
        "query_obj_id": q_obj,
        "query_link_id": q_obj,
        "query_vis_future": q_vis,
        "query_valid_future": q_val_f,
        "hidden_locked": torch.tensor([True, False, True, False, True, False, True]),
        "timestep": torch.tensor([0, 1, 2, 6, 7, 7, 1]),
        "t_contact": torch.tensor([4, 4, 4, 4, 4, 4, 4]),
        "interaction_type": torch.full((n_items,), INTERACTION_ARTICULATED),
        "submode": [ART_SLIDE_DRAWER] * n_items,
        "gt_physical": {"sdf": gt_sdf_all, "normals": gt_nrm_all},
        "gt_observability": gt_obs_all,
        "physical_valid_mask": phys_vm,
    }
    full_pred = {
        "pred_disp_world": pred_s,
        "physical": {"sdf": pred_sdf_all, "normals": pred_nrm_all},
        "observability": pred_obs_all,
    }

    def _slice_dict(d: dict, sl: slice) -> dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = _slice_dict(v, sl)
            else:
                out[k] = v[sl]
        return out

    def _run_chunks(sizes: list[int]) -> dict:
        tr = SplitMetricsTrackerV2("passive")
        pos = 0
        for sz in sizes:
            sl = slice(pos, pos + sz)
            tr.update(_slice_dict(full_batch, sl), _slice_dict(full_pred, sl))
            pos += sz
        return tr.summarize()

    def _assert_nested_close(a: object, b: object, path: str = "") -> None:
        if isinstance(a, dict):
            assert set(a.keys()) == set(b.keys()), f"keys mismatch at {path}"
            for k in a:
                _assert_nested_close(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert len(a) == len(b), f"len mismatch at {path}"
            for i, (x, y) in enumerate(zip(a, b)):
                _assert_nested_close(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=1e-4, abs=1e-4), (
                f"mismatch at {path}: {a} vs {b}"
            )
        else:
            assert a == b, f"mismatch at {path}: {a} vs {b}"

    sum_all = _run_chunks([7])
    sum_mix = _run_chunks([1, 2, 1, 3])
    sum_one = _run_chunks([1] * 7)
    _assert_nested_close(sum_all, sum_mix)
    _assert_nested_close(sum_all, sum_one)

    # 5f) kabsch_se3 edge cases: 180-deg rotation and improper reflection -> det(R) == +1.
    src_3d = torch.tensor(
        [
            [0.10, 0.20, 0.05],
            [0.25, 0.18, 0.09],
            [0.12, 0.35, 0.07],
            [0.15, 0.22, 0.21],
        ],
        dtype=torch.float32,
    )
    r_180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
    t_180 = torch.tensor([0.3, -0.2, 0.1])
    dst_180 = src_3d @ r_180.T + t_180
    r_est, t_est = kabsch_se3(src_3d, dst_180)
    assert float(torch.linalg.det(r_est).item()) == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(r_est @ r_est.T, torch.eye(3), atol=1e-5)
    assert torch.allclose(src_3d @ r_est.T + t_est, dst_180, atol=1e-5)
    pose_180 = compute_intralink_strain_and_pose(
        src_3d.unsqueeze(0),
        (dst_180 - src_3d).view(1, 4, 1, 3),
        torch.zeros((1, 4, 1, 3)),
        torch.ones((1, 4), dtype=torch.long),
        torch.ones((1, 4, 1), dtype=torch.bool),
    )
    assert float(pose_180["kabsch_rot_deg"]) == pytest.approx(180.0, abs=1e-2)

    refl = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    dst_refl = src_3d @ refl.T + torch.tensor([0.05, 0.0, 0.0])
    r_ref_est, _ = kabsch_se3(src_3d, dst_refl)
    assert float(torch.linalg.det(r_ref_est).item()) == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(r_ref_est @ r_ref_est.T, torch.eye(3), atol=1e-5)

    # 5g) apply_matched_rigid_ee_perturbation with ee_valid mask & horizon-scaled rotation.
    torch.manual_seed(9)
    ee_a = torch.randn((3, 4, 16, 3)) * 0.04 + torch.tensor([0.3, 0.0, 0.1])
    ee_b = ee_a + 0.025 * torch.arange(1, 5).view(1, 4, 1, 1)
    ee_v = torch.ones((3, 4, 16), dtype=torch.bool)
    ee_v[:, :, -4:] = False
    ee_a[~ee_v] = -1.0
    ee_b[~ee_v] = -1.0
    ee_p = apply_matched_rigid_ee_perturbation(ee_a, ee_b, ee_valid=ee_v, seed=3)
    # Invalid slots strictly untouched (-1.0)
    assert torch.equal(ee_p[~ee_v], ee_a[~ee_v])
    # Exact Frobenius norm match on valid slots
    n_ab = torch.where(ee_v.unsqueeze(-1), ee_b - ee_a, 0.0).reshape(3, -1).norm(dim=-1)
    n_ap = torch.where(ee_v.unsqueeze(-1), ee_p - ee_a, 0.0).reshape(3, -1).norm(dim=-1)
    assert torch.allclose(n_ap, n_ab, rtol=1e-4, atol=1e-5)
    # Rotation angle scales linearly across horizons h=1..4
    rots = []
    for h_i in range(4):
        r_h, _ = kabsch_se3(ee_a[0, h_i, :12], ee_p[0, h_i, :12])
        ang_h = math.acos(max(-1.0, min(1.0, 0.5 * (float(r_h.trace().item()) - 1.0))))
        rots.append(ang_h)
    assert rots[3] > 1e-3
    for h_i in range(4):
        assert rots[h_i] == pytest.approx(rots[3] * (h_i + 1) / 4.0, rel=1e-3, abs=1e-4)
