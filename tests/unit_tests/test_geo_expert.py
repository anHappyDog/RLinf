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

"""Unit tests for EE-local 3D Geometry Expert, cost volume, firewall, and z-buffer labels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.sft.collect_3d_expert_data import (
    apply_extrinsic_jitter,
    build_zbuffer_voxel_labels,
)
from examples.sft.train_3d_expert import _strip_key, compute_geo_expert_loss
from rlinf.models.embodiment.geo_expert import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    SEM_ACTIVE,
    SEM_BACKGROUND,
    SEM_DEST,
    SEM_UNKNOWN,
    GeoExpert,
    GeoExpertConfig,
    UNet3D,
    VoxelGrid,
    build_multiview_cost_volume,
    export_discrete_interface,
    get_normal_codebook,
    lift_visible_masks_to_surface,
)

_TINY_DINOV2_CFG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2,
    "patch_size": 14,
    "image_size": 56,
}


def _make_lookat_ee2cam(
    cam_pos_ee: list[float], target_ee: list[float]
) -> torch.Tensor:
    """Build OpenCV ``ee2cam`` transform looking from ``cam_pos_ee`` at ``target_ee``."""
    cam = np.asarray(cam_pos_ee, dtype=np.float64)
    tgt = np.asarray(target_ee, dtype=np.float64)
    z_ax = tgt - cam
    z_ax /= np.linalg.norm(z_ax)
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(z_ax, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot_c2e = np.column_stack([x_ax, y_ax, z_ax])
    t_ec = np.eye(4, dtype=np.float32)
    t_ec[:3, :3] = rot_c2e.T.astype(np.float32)
    t_ec[:3, 3] = (-(rot_c2e.T @ cam)).astype(np.float32)
    return torch.from_numpy(t_ec)


def _project_point(
    pt_ee: torch.Tensor, intr: torch.Tensor, ee2cam: torch.Tensor
) -> tuple[float, float, float]:
    p_c = ee2cam[:3, :3] @ pt_ee + ee2cam[:3, 3]
    z = float(p_c[2].item())
    u = float((intr[0] * p_c[0] / z + intr[2]).item())
    v = float((intr[1] * p_c[1] / z + intr[3]).item())
    return u, v, z


def test_projection_equivariance_180_flip_and_15cm_shift() -> None:
    """Cost volume is invariant to 180-deg camera flip and equivariant to +15 cm object shift."""
    h, w = 64, 64
    h4, w4 = h // 4, w // 4
    grid = VoxelGrid(origin=(-0.10, -0.10, 0.02), voxel_size=0.01, dims=(20, 20, 24))
    intr = torch.tensor(
        [[60.0, 60.0, 32.0, 32.0], [60.0, 60.0, 32.0, 32.0]], dtype=torch.float32
    ).unsqueeze(0)
    ec0 = _make_lookat_ee2cam([-0.15, 0.0, -0.20], [0.0, 0.0, 0.14])
    ec1 = _make_lookat_ee2cam([0.15, 0.0, -0.20], [0.0, 0.0, 0.14])
    ee2cam = torch.stack((ec0, ec1), dim=0).unsqueeze(0)

    torch.manual_seed(7)
    desc = torch.randn(1, 2, 32, h4, w4)
    vol_orig = build_multiview_cost_volume(
        desc, intr, ee2cam, orig_hw=(h, w), grid=grid, desc_groups=8
    )

    # 1) 180-degree camera roll flip (rotate image 180 deg + R_z(180) on ee2cam + flip cx,cy).
    desc_flip = torch.flip(desc, dims=[-2, -1])
    rz180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    ee2cam_flip = torch.einsum("ij,bvjk->bvik", rz180, ee2cam)
    intr_flip = intr.clone()
    intr_flip[..., 2] = w - intr[..., 2]
    intr_flip[..., 3] = h - intr[..., 3]
    vol_flip = build_multiview_cost_volume(
        desc_flip, intr_flip, ee2cam_flip, orig_hw=(h, w), grid=grid, desc_groups=8
    )
    assert torch.allclose(vol_orig, vol_flip, atol=1e-4, rtol=1e-4)

    # 2) View-permutation invariance (zero camera_id bias).
    vol_perm = build_multiview_cost_volume(
        desc[:, [1, 0]],
        intr[:, [1, 0]],
        ee2cam[:, [1, 0]],
        orig_hw=(h, w),
        grid=grid,
        desc_groups=8,
    )
    assert torch.allclose(vol_orig, vol_perm, atol=1e-5, rtol=1e-5)

    # 3) +15 cm rigid shift of world+cameras+EE keeps ee2cam identical; +15 cm object-only shift
    # in EE-local Z shifts the matched 3D consensus peak by exact +15 voxels (0.15m / 0.01m).
    grid_shift = VoxelGrid(
        origin=(-0.08, -0.08, 0.02), voxel_size=0.01, dims=(16, 16, 24)
    )
    ec_a = _make_lookat_ee2cam([-0.25, 0.0, 0.14], [0.0, 0.0, 0.14])
    ec_b = _make_lookat_ee2cam([0.25, 0.0, 0.14], [0.0, 0.0, 0.14])
    ec_pair = torch.stack((ec_a, ec_b), dim=0).unsqueeze(0)
    intr_pair = torch.tensor(
        [[90.0, 90.0, 32.0, 32.0], [90.0, 90.0, 32.0, 32.0]], dtype=torch.float32
    ).unsqueeze(0)

    def _peak_for_point(p_ee: torch.Tensor) -> tuple[int, int, int]:
        d_feat = torch.zeros(1, 2, 32, h4, w4)
        # Background has orthogonal features across views; target point shares identical feature.
        d_feat[:, 0, 0::4] = 1.0
        d_feat[:, 1, 1::4] = 1.0
        for vi in range(2):
            u, v_px, _ = _project_point(p_ee, intr_pair[0, vi], ec_pair[0, vi])
            ix_f = int(np.clip(round(u / 4.0 - 0.5), 0, w4 - 1))
            iy_f = int(np.clip(round(v_px / 4.0 - 0.5), 0, h4 - 1))
            d_feat[:, vi, :, iy_f, ix_f] = 0.0
            d_feat[:, vi, 2::4, iy_f, ix_f] = 1.0
        vol = build_multiview_cost_volume(
            d_feat, intr_pair, ec_pair, orig_hw=(h, w), grid=grid_shift, desc_groups=8
        )
        score = vol[0, :8].mean(dim=0)
        flat_max = int(score.argmax().item())
        nx, ny, nz = grid_shift.dims
        return (flat_max // (ny * nz), (flat_max // nz) % ny, flat_max % nz)

    p0 = torch.tensor([0.005, 0.005, 0.055], dtype=torch.float32)  # iz = 3
    p15 = p0 + torch.tensor([0.0, 0.0, 0.15], dtype=torch.float32)  # iz = 18 (+15 cm)
    idx0 = _peak_for_point(p0)
    idx15 = _peak_for_point(p15)
    assert abs((idx15[2] - idx0[2]) - 15) <= 1


def test_total_pair_consensus_no_out_of_fov_spike() -> None:
    """Out-of-FOV pairs contribute 0.0 under total-pair normalization (no partial-FOV spike)."""
    h, w = 64, 64
    h4, w4 = 16, 16
    grid = VoxelGrid(origin=(-0.10, -0.10, 0.10), voxel_size=0.05, dims=(4, 4, 4))
    intr = torch.tensor(
        [
            [80.0, 80.0, 32.0, 32.0],
            [80.0, 80.0, 32.0, 32.0],
            [80.0, 80.0, 32.0, 32.0],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    # Views 0 and 1 see the full grid; view 2 is shifted so only the right half (x > 0) is in FOV.
    ec0 = _make_lookat_ee2cam([0.0, 0.0, -0.35], [0.0, 0.0, 0.20])
    ec1 = _make_lookat_ee2cam([0.12, 0.0, -0.35], [0.0, 0.0, 0.20])
    ec2 = _make_lookat_ee2cam([0.28, 0.0, -0.15], [0.22, 0.0, 0.20])
    ee2cam = torch.stack((ec0, ec1, ec2), dim=0).unsqueeze(0)

    # Constant unit feature across views: sim_ij = 1.0 on every valid pair, 0.0 if out-of-FOV.
    desc = torch.zeros(1, 3, 32, h4, w4)
    desc[:, :, 0::4] = 1.0
    vol = build_multiview_cost_volume(
        desc, intr, ee2cam, orig_hw=(h, w), grid=grid, desc_groups=8
    )
    assert vol.shape == (1, 11, 4, 4, 4)

    sim_mean = vol[0, 0]
    valid_frac = vol[0, 8]
    multi_valid = vol[0, 9]
    baseline = vol[0, 10]

    # Voxels seen by exactly 2 views (1 of 3 pairs valid) must have sim = 1/3, NOT 1.0.
    two_view = (valid_frac > 0.6) & (valid_frac < 0.7)
    three_view = valid_frac > 0.99
    assert bool(two_view.any()) and bool(three_view.any())
    assert torch.allclose(
        sim_mean[two_view], torch.full_like(sim_mean[two_view], 1.0 / 3.0), atol=1e-4
    )
    assert torch.allclose(
        sim_mean[three_view], torch.ones_like(sim_mean[three_view]), atol=1e-4
    )
    assert torch.all(multi_valid[two_view] == 1.0)
    assert torch.all(baseline[three_view] > 0.0)


def test_unet3d_and_geo_expert_shapes_grads_and_param_counts() -> None:
    """Verify ~30M trainable / ~86M frozen param budget, fine/coarse grids, and clean gradients."""
    # 1) Full-size default param count check against real DINOv2-Base config on disk.
    dino_cfg_path = Path("/mnt/public/daibo/models/dinov2-base/config.json")
    if dino_cfg_path.is_file():
        dino_cfg = json.loads(dino_cfg_path.read_text(encoding="utf-8"))
        full_cfg = GeoExpertConfig.fine_grasp(
            dinov2_config=dino_cfg, freeze_dinov2=True
        )
        full_model = GeoExpert(full_cfg, load_pretrained=False)
        n_train = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
        n_frozen = sum(
            p.numel() for p in full_model.parameters() if not p.requires_grad
        )
        assert 25_000_000 <= n_train <= 35_000_000, (
            f"Unexpected trainable params: {n_train}"
        )
        assert 80_000_000 <= n_frozen <= 95_000_000, (
            f"Unexpected frozen params: {n_frozen}"
        )
        del full_model

    # 2) Forward + backward on fine-like (16x16x16) and coarse-like (16x16x8) grids on CPU.
    cfg = GeoExpertConfig(
        grid_origin=(-0.16, -0.16, -0.04),
        voxel_size=0.02,
        grid_dims=(16, 16, 16),
        lateral_channels=(16, 32, 64),
        unet_channels=(16, 32, 64, 128),
        dinov2_config=_TINY_DINOV2_CFG,
        freeze_dinov2=True,
    )
    model = GeoExpert(cfg, load_pretrained=False)
    rgb = torch.rand(1, 3, 3, 56, 56)
    intr = torch.tensor([[[60.0, 60.0, 28.0, 28.0]] * 3], dtype=torch.float32)
    ee2cam = torch.stack(
        [
            _make_lookat_ee2cam([0.0, -0.25, -0.10], [0.0, 0.0, 0.12]),
            _make_lookat_ee2cam([-0.04, 0.0, -0.10], [0.0, 0.0, 0.12]),
            _make_lookat_ee2cam([0.04, 0.0, -0.10], [0.0, 0.0, 0.12]),
        ],
        dim=0,
    ).unsqueeze(0)

    out = model(rgb, intr, ee2cam, return_cost_volume=True)
    assert out["cost_volume"].shape == (1, 11, 16, 16, 16)
    assert out["occ_logits"].shape == (1, 3, 16, 16, 16)
    assert out["subcell_offset"].shape == (1, 3, 16, 16, 16)
    assert out["normal_ee"].shape == (1, 3, 16, 16, 16)
    assert float(out["subcell_offset"].abs().max().item()) <= 0.5 + 1e-6
    norms = out["normal_ee"].norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    occ_gt = torch.randint(0, 3, (1, 16, 16, 16))
    sub_gt = torch.empty(1, 3, 16, 16, 16).uniform_(-0.5, 0.5)
    nrm_gt = torch.nn.functional.normalize(torch.randn(1, 3, 16, 16, 16), dim=1)
    loss, _ = compute_geo_expert_loss(
        out, occ_gt, sub_gt, nrm_gt, occ_weights=torch.tensor([1.0, 8.0, 1.0])
    )
    loss.backward()

    for p in model.encoder.dinov2.parameters():
        assert p.grad is None
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.encoder.stem.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.unet.parameters()
    )

    # 3) Empty-surface DDP unused-param safety + nested prefix stripping.
    model.zero_grad(set_to_none=True)
    out_empty = model(rgb, intr, ee2cam)
    occ_empty = torch.full((1, 16, 16, 16), OCC_FREE, dtype=torch.long)
    loss_empty, _ = compute_geo_expert_loss(
        out_empty,
        occ_empty,
        sub_gt,
        nrm_gt,
        occ_weights=torch.tensor([1.0, 8.0, 1.0]),
    )
    loss_empty.backward()
    for head in (model.unet.subcell_head, model.unet.normal_head):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in head.parameters()
        )
    assert _strip_key("module._orig_mod.unet.occ_head.weight") == "unet.occ_head.weight"
    assert _strip_key("_orig_mod.module.unet.occ_head.weight") == "unet.occ_head.weight"

    # 4) Coarse-ratio non-cubic grid (16x16x8, mirrors 64x64x48).
    coarse_grid = VoxelGrid(
        origin=(-0.32, -0.32, -0.12), voxel_size=0.04, dims=(16, 16, 8)
    )
    out_c = model(rgb, intr, ee2cam, grid=coarse_grid)
    assert out_c["occ_logits"].shape == (1, 3, 16, 16, 8)
    assert UNet3D(in_channels=11, channels=(8, 16, 32, 64))(
        torch.zeros(1, 11, 16, 16, 8)
    )["occ_logits"].shape == (1, 3, 16, 16, 8)


def test_visible_surface_mask_voting_no_backside_bleed() -> None:
    """VLM masks vote strictly onto first-hit visible surface voxels with zero cone bleed."""
    grid = VoxelGrid(origin=(-0.08, -0.08, 0.04), voxel_size=0.01, dims=(16, 16, 16))
    occ = torch.full((1, 16, 16, 16), OCC_FREE, dtype=torch.uint8)
    # Place a front wall at iz=4 (z=0.085) and an occluded back wall at iz=10 (z=0.145),
    # with UNKNOWN interior between them (iz=5..9).
    occ[0, 5:11, 5:11, 4] = OCC_SURFACE
    occ[0, 5:11, 5:11, 5:10] = OCC_UNKNOWN
    occ[0, 5:11, 5:11, 10] = OCC_SURFACE

    h, w = 64, 64
    intr = torch.tensor(
        [[80.0, 80.0, 32.0, 32.0], [80.0, 80.0, 32.0, 32.0]], dtype=torch.float32
    ).unsqueeze(0)
    ec0 = _make_lookat_ee2cam([0.0, 0.0, -0.25], [0.0, 0.0, 0.10])
    ec1 = _make_lookat_ee2cam([0.05, 0.0, -0.25], [0.0, 0.0, 0.10])
    ee2cam = torch.stack((ec0, ec1), dim=0).unsqueeze(0)

    # Full-image active mask on both views: ONLY front surface should become SEM_ACTIVE.
    active = torch.ones((1, 2, h, w), dtype=torch.bool)
    res = lift_visible_masks_to_surface(occ, active, intr, ee2cam, grid=grid)
    sem = res["semantic_label"][0]

    assert bool((sem[6:10, 6:10, 4] == SEM_ACTIVE).all())
    assert bool((sem[6:10, 6:10, 10] == SEM_UNKNOWN).all()), (
        "Backside wall must NOT receive votes!"
    )
    assert bool((sem[:, :, 0:4] == SEM_UNKNOWN).all()), (
        "Free space must NEVER be lifted!"
    )
    assert bool((sem[:, :, 5:10] == SEM_UNKNOWN).all()), (
        "Unknown interior must NEVER be lifted!"
    )

    # Conflict check: view 0 votes active, view 1 votes dest -> must resolve to SEM_UNKNOWN.
    act_c = torch.zeros((1, 2, h, w), dtype=torch.bool)
    dst_c = torch.zeros((1, 2, h, w), dtype=torch.bool)
    act_c[0, 0] = True
    dst_c[0, 1] = True
    res_c = lift_visible_masks_to_surface(
        occ, act_c, intr, ee2cam, grid=grid, dest_mask=dst_c
    )
    assert bool((res_c["semantic_label"][0, 6:10, 6:10, 4] == SEM_UNKNOWN).all())

    # Background agreement check: both views vote neither active nor dest -> SEM_BACKGROUND.
    res_bg = lift_visible_masks_to_surface(
        occ, torch.zeros_like(active), intr, ee2cam, grid=grid
    )
    assert bool((res_bg["semantic_label"][0, 6:10, 6:10, 4] == SEM_BACKGROUND).all())


def test_discrete_firewall_quantization_and_gradient_cut() -> None:
    """Firewall exports uint8 G + quantized [B, N, 12] S with 162-dir normals and hard detach."""
    grid = VoxelGrid(origin=(-0.08, -0.08, 0.04), voxel_size=0.01, dims=(16, 16, 16))
    logits = torch.zeros((1, 3, 16, 16, 16), requires_grad=True)
    with torch.no_grad():
        logits[:, OCC_FREE] = 2.0
        logits[:, OCC_SURFACE, 4:12, 4:12, 6] = 6.0
    subcell = torch.empty((1, 3, 16, 16, 16)).uniform_(-0.4, 0.4).requires_grad_(True)
    normals = torch.randn((1, 3, 16, 16, 16), requires_grad=True)

    sem = torch.full((1, 16, 16, 16), SEM_BACKGROUND, dtype=torch.uint8)
    sem[0, 5:8, 5:8, 6] = SEM_ACTIVE
    sem[0, 9:11, 9:11, 6] = SEM_DEST

    fw = export_discrete_interface(
        logits, subcell, normals, grid=grid, semantic_label=sem, num_surfels=32
    )
    g_out = fw["occ_grid"]
    s_out = fw["surfels"]
    m_out = fw["surfel_mask"]

    assert g_out.dtype == torch.uint8 and g_out.shape == (1, 16, 16, 16)
    assert s_out.dtype == torch.float32 and s_out.shape == (1, 32, 12)
    assert m_out.dtype == torch.bool and m_out.shape == (1, 32)
    assert (
        not g_out.requires_grad and not s_out.requires_grad and not m_out.requires_grad
    )

    valid = s_out[0, m_out[0]]
    assert valid.shape[0] == 32
    # 2 mm position & goal_delta quantization check.
    p_steps = valid[:, 0:3] / 0.002
    assert torch.allclose(p_steps, torch.round(p_steps), atol=1e-4)
    d_steps = valid[:, 8:11] / 0.002
    assert torch.allclose(d_steps, torch.round(d_steps), atol=1e-4)

    # 162-dir spherical codebook check.
    cb = get_normal_codebook(valid.device)
    assert cb.shape == (162, 3)
    max_dot = (valid[:, 3:6] @ cb.T).max(dim=-1).values
    assert torch.allclose(max_dot, torch.ones_like(max_dot), atol=1e-5)

    # 4-bin calibrated uncertainty check & active stratification check.
    u_bins = torch.round(valid[:, 6] * 3.0) / 3.0
    assert torch.allclose(valid[:, 6], u_bins, atol=1e-5)
    assert (
        int((valid[:, 7] == 1.0).sum().item()) == 9
    )  # all 3x3 active surfels preserved


def test_visible_only_zbuffer_label_generation() -> None:
    """Z-buffer labeler marks front=FREE, hit=SURFACE+outward normal, behind=UNKNOWN (no CAD)."""
    grid = VoxelGrid(origin=(-0.08, -0.08, 0.04), voxel_size=0.01, dims=(16, 16, 16))
    h, w = 64, 64
    intr = np.array([[80.0, 80.0, 32.0, 32.0]], dtype=np.float32)
    # Camera at EE origin looking along +Z_ee -> ee2cam = Identity.
    ee2cam = np.eye(4, dtype=np.float32)[None, :, :]
    # Flat opaque plane at z = 0.103 m (falls inside voxel iz=6 whose center is 0.105 m -> subcell=-0.2).
    depth = np.full((1, h, w), 0.103, dtype=np.float32)

    labels = build_zbuffer_voxel_labels(depth, intr, ee2cam, grid)
    occ = labels["occ_gt"]
    assert occ.shape == (16, 16, 16)

    # Strictly in front of z=0.103 m (iz=0..4, z_center <= 0.085) -> FREE.
    assert bool((occ[6:10, 6:10, 0:5] == OCC_FREE).all())
    # Voxel slice iz=6 (z in [0.10, 0.11]) -> SURFACE.
    assert bool((occ[6:10, 6:10, 6] == OCC_SURFACE).all())
    # Strictly behind z=0.103 m (iz=7..15) -> UNKNOWN (ZERO backside supervision!).
    assert bool((occ[6:10, 6:10, 7:] == OCC_UNKNOWN).all())

    # Subcell offset & outward normal pointing toward camera (-Z_ee).
    flat_idx = labels["surface_flat_idx"]
    sub = labels["surface_subcell"].astype(np.float32)
    nrm = labels["surface_normal"].astype(np.float32)
    assert flat_idx.size > 0
    assert np.all(sub >= -0.501) and np.all(sub <= 0.501)
    assert abs(float(np.median(sub[:, 2])) - (-0.2)) < 0.05
    # Outward normal must face camera at (0,0,0), i.e., n_z ~ -1.0.
    assert float(np.median(nrm[:, 2])) < -0.99

    # Boundary discontinuity check: 1-pixel thin ridge with >15 mm jump has ZERO normal (not fake ray).
    depth_disc = np.full((1, h, w), 0.145, dtype=np.float32)
    depth_disc[0, 32, 32] = (
        0.085  # isolated 1-px thin ridge at iz=4 (jump = 6 cm > 1.5 cm)
    )
    labels_disc = build_zbuffer_voxel_labels(depth_disc, intr, ee2cam, grid)
    occ_disc = labels_disc["occ_gt"]
    ridge_ijk = np.argwhere(occ_disc[:, :, 4] == OCC_SURFACE)
    assert len(ridge_ijk) > 0
    ridge_flat = ridge_ijk[:, 0] * (16 * 16) + ridge_ijk[:, 1] * 16 + 4
    disc_idx = labels_disc["surface_flat_idx"]
    disc_nrm = labels_disc["surface_normal"].astype(np.float32)
    ridge_mask = np.isin(disc_idx, ridge_flat)
    assert bool(ridge_mask.any())
    assert float(np.linalg.norm(disc_nrm[ridge_mask], axis=-1).max()) < 1e-6

    # Calibration jitter stays within requested bounds.
    rng = np.random.default_rng(123)
    jit = apply_extrinsic_jitter(ee2cam, rng, max_rot_deg=2.0, max_trans_cm=2.0)
    r_err_deg = math.degrees(
        math.acos(np.clip((np.trace(jit[0, :3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    )
    t_err_cm = float(np.linalg.norm(jit[0, :3, 3]) * 100.0)
    assert r_err_deg <= 2.0 + 1e-4
    assert t_err_cm <= math.sqrt(3.0) * 2.0 + 1e-4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
