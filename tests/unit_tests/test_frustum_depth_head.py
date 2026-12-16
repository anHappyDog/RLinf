# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for strictly-firewalled FrustumDepthHead."""

from __future__ import annotations

import math

import pytest
import torch

from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
    FrustumDepthConfig,
    FrustumDepthHead,
    build_frustum_cost_volume,
    compute_cam_fd_normals,
    compute_frustum_loss,
    compute_ref_affinity_3x3,
)


def _make_synthetic_rig(
    batch: int = 2,
    num_views: int = 3,
    feat_c: int = 16,
    feat_hw: tuple[int, int] = (8, 12),
    orig_hw: tuple[int, int] = (176, 312),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    feats = torch.randn(batch, num_views, feat_c, *feat_hw, generator=g)
    intr = (
        torch.tensor(
            [260.0, 260.0, orig_hw[1] / 2.0, orig_hw[0] / 2.0], dtype=torch.float32
        )
        .view(1, 1, 4)
        .expand(batch, num_views, 4)
        .clone()
    )
    c2b = (
        torch.eye(4, dtype=torch.float32)
        .view(1, 1, 4, 4)
        .repeat(batch, num_views, 1, 1)
    )
    c2b[:, 1, 0, 3] = 0.08
    c2b[:, 2, 1, 3] = 0.06
    c2b[:, :, 2, 3] = 0.5
    return feats, intr, c2b


def test_se3_and_world_z_invariance() -> None:
    """Rigid world SE(3) shift (+1.5,-0.8,+0.15 m) & 180-deg yaw leaves outputs identical."""
    torch.manual_seed(0)
    feats, intr, c2b = _make_synthetic_rig()
    head = FrustumDepthHead(
        FrustumDepthConfig(
            num_planes=16, volume_channels=16, head_channels=16, num_3d_blocks=2
        )
    ).eval()

    vol_a, ld_a, ov_a = build_frustum_cost_volume(
        feats,
        intr,
        c2b,
        ref_idx=0,
        src_indices=(1, 2),
        orig_hw=(176, 312),
        depth_range=(0.1, 1.5),
        num_planes=16,
    )
    out_a = head(vol_a, ld_a)

    theta = math.pi
    rot_z = torch.tensor(
        [
            [math.cos(theta), -math.sin(theta), 0.0, 1.5],
            [math.sin(theta), math.cos(theta), 0.0, -0.8],
            [0.0, 0.0, 1.0, 0.15],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    c2b_b = torch.matmul(rot_z.view(1, 1, 4, 4), c2b)
    vol_b, ld_b, ov_b = build_frustum_cost_volume(
        feats,
        intr,
        c2b_b,
        ref_idx=0,
        src_indices=(1, 2),
        orig_hw=(176, 312),
        depth_range=(0.1, 1.5),
        num_planes=16,
    )
    out_b = head(vol_b, ld_b)

    assert torch.equal(ov_a, ov_b)
    assert (vol_a - vol_b).abs().max().item() < 1e-5
    assert (out_a["depth_m"] - out_b["depth_m"]).abs().max().item() < 1e-5
    assert (out_a["normal_cam"] - out_b["normal_cam"]).abs().max().item() < 1e-5
    assert (out_a["confidence"] - out_b["confidence"]).abs().max().item() < 1e-5


def test_outputs_bounds_and_loss_gradients() -> None:
    """Output shapes, metric bounds, unit normals (n_z<0), and finite gradients."""
    torch.manual_seed(1)
    feats, intr, c2b = _make_synthetic_rig()
    d_min, d_max = 0.08, 1.2
    vol, ld, _ = build_frustum_cost_volume(
        feats,
        intr,
        c2b,
        ref_idx=0,
        src_indices=(1, 2),
        orig_hw=(176, 312),
        depth_range=(d_min, d_max),
        num_planes=16,
    )
    head = FrustumDepthHead(
        FrustumDepthConfig(
            num_planes=16, volume_channels=16, head_channels=16, num_3d_blocks=2
        )
    )
    out = head(vol, ld)
    depth_m, normal_cam, conf = out["depth_m"], out["normal_cam"], out["confidence"]

    assert depth_m.shape == (2, 1, 8, 12)
    assert normal_cam.shape == (2, 3, 8, 12)
    assert conf.shape == (2, 1, 8, 12)
    assert depth_m.min().item() >= d_min - 1e-5
    assert depth_m.max().item() <= d_max + 1e-5
    assert (normal_cam.norm(dim=1) - 1.0).abs().max().item() < 1e-5
    assert (normal_cam[:, 2] < 0.0).all()
    assert conf.min().item() >= 0.0 and conf.max().item() <= 1.0

    gt_d = torch.full((2, 1, 8, 12), 0.55)
    gt_v = torch.ones((2, 1, 8, 12), dtype=torch.bool)
    gt_n, gt_nv = compute_cam_fd_normals(gt_d, intr[:, 0], orig_hw=(176, 312))
    losses = compute_frustum_loss(
        out, gt_d, gt_v, gt_normal_cam=gt_n, gt_normal_valid=gt_nv
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in head.parameters()
    )


def test_non_overlap_pixels_supervised_to_zero_confidence() -> None:
    """Pixels with zero multi-view overlap must receive confidence target 0.0."""
    torch.manual_seed(2)
    head = FrustumDepthHead(
        FrustumDepthConfig(
            num_planes=8, volume_channels=8, head_channels=8, num_3d_blocks=1
        )
    )
    vol = torch.zeros(1, 4, 8, 6, 8)
    ld = torch.linspace(math.log(0.1), math.log(1.0), 8).view(1, 8)
    vol[:, 2] = ld.view(1, 8, 1, 1)
    # Left half has overlap=0; right half has overlap=1.
    vol[:, 1, :, :, 4:] = 1.0
    out = head(vol, ld)
    assert not out["overlap_mask"][:, :, :, :4].any()
    assert out["overlap_mask"][:, :, :, 4:].all()

    # Exact depth everywhere, yet left half (non-overlap) must push conf_logits downward.
    gt_d = out["depth_m"].detach().clone()
    gt_v = torch.ones_like(gt_d, dtype=torch.bool)
    out["conf_logits"].retain_grad()
    losses = compute_frustum_loss(out, gt_d, gt_v)
    losses["loss"].backward()
    grad_non_ov = out["conf_logits"].grad[:, :, :, :4]
    grad_ov = out["conf_logits"].grad[:, :, :, 4:]
    assert (grad_non_ov > 0.0).all(), (
        "Non-overlap logits should receive positive grad (pushing conf -> 0)"
    )
    assert (grad_ov < 0.0).all(), (
        "Accurate overlap logits should receive negative grad (pushing conf -> 1)"
    )


def test_config_roundtrip_and_invalid() -> None:
    """Config serializes cleanly and rejects invalid dimensions."""
    cfg = FrustumDepthConfig(num_planes=32, volume_channels=24, head_channels=32)
    assert FrustumDepthConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Invalid"):
        FrustumDepthConfig(num_planes=1)


def test_local_residual_depth_shift_equivariance() -> None:
    """Shifting a peaked volume along depth shifts predicted log-depth equivariantly."""
    torch.manual_seed(3)
    d_n, shift = 32, 4
    head = FrustumDepthHead(
        FrustumDepthConfig(
            num_planes=d_n,
            volume_channels=8,
            head_channels=8,
            num_3d_blocks=2,
            local_residual=True,
            local_window_radius=3,
        )
    ).eval()
    # Non-zero random weights in prob_head to test trained-state equivariance too.
    with torch.no_grad():
        head.prob_head.weight.normal_(0.0, 0.2)
    ld = torch.linspace(math.log(0.1), math.log(1.6), d_n).view(1, d_n)
    step_ld = float((ld[0, 1] - ld[0, 0]).item())
    idx = torch.arange(d_n, dtype=torch.float32).view(1, d_n, 1, 1)
    vol_a = torch.zeros(1, 4, d_n, 6, 8)
    vol_a[:, 0] = torch.exp(-0.5 * ((idx - 12.0) / 1.5) ** 2)
    vol_a[:, 1] = 1.0
    vol_a[:, 2] = ld.view(1, d_n, 1, 1)
    vol_a[:, 3] = 0.5
    vol_b = vol_a.clone()
    vol_b[:, 0] = torch.exp(-0.5 * ((idx - (12.0 + shift)) / 1.5) ** 2)

    out_a, out_b = head(vol_a, ld), head(vol_b, ld)
    diff = (
        torch.log(out_b["depth_m"]) - torch.log(out_a["depth_m"]) - shift * step_ld
    ).abs()
    assert diff.max().item() < 1e-4

    # Verify gradients flow through both local depth and full-prob auxiliary loss,
    # even when masked-out gt_depth_m pixels contain NaN/inf.
    head.train()
    out_t = head(vol_a, ld)
    gt_d = torch.full_like(out_t["depth_m"], 0.35)
    gt_v = torch.ones_like(out_t["depth_m"], dtype=torch.bool)
    gt_d[:, :, 0, 0] = float("nan")
    gt_v[:, :, 0, 0] = False
    losses = compute_frustum_loss(out_t, gt_d, gt_v, log_d=ld)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert head.prob_head.weight.grad is not None
    assert torch.isfinite(head.prob_head.weight.grad).all()
    assert head.prob_head.weight.grad.abs().sum() > 0
    assert torch.isfinite(head.corr_scale.grad).all()


def test_depth_only_3d_spatial_isolation_and_dino_hw_validation() -> None:
    """``depth_only_3d`` prevents spatial tabletop bleed and validates ``dino_hw``."""
    cfg = FrustumDepthConfig(
        num_planes=32,
        volume_channels=8,
        head_channels=8,
        num_3d_blocks=2,
        depth_only_3d=True,
        dino_hw=(504, 896),
    )
    assert FrustumDepthConfig.from_dict(cfg.to_dict()) == cfg
    for bad_hw in ((360, 644), (0, 644), (-14, 644), (True, 644)):
        with pytest.raises(ValueError, match="dino_hw"):
            FrustumDepthConfig(dino_hw=bad_hw)  # type: ignore[arg-type]

    torch.manual_seed(9)
    head = FrustumDepthHead(cfg).eval()
    with torch.no_grad():
        head.prob_head.weight.normal_(0.0, 0.2)
    d_n, shift = 32, 4
    ld = torch.linspace(math.log(0.1), math.log(1.6), d_n).view(1, d_n)
    step_ld = float((ld[0, 1] - ld[0, 0]).item())
    idx = torch.arange(d_n, dtype=torch.float32).view(1, d_n, 1, 1)
    # Realistic non-saturated correlation profile in [0, 0.9] peaking at plane 12.
    vol_a = torch.zeros(1, 4, d_n, 6, 8)
    vol_a[:, 0] = 0.9 * torch.exp(-0.5 * ((idx - 12.0) / 2.0) ** 2)
    vol_a[:, 1] = 1.0
    vol_a[:, 2] = ld.view(1, d_n, 1, 1)
    vol_a[:, 3] = 0.5
    # Replace EVERY pixel EXCEPT center (3, 4) with a deep tabletop peak at plane 25.
    vol_b = vol_a.clone()
    mask = torch.ones((6, 8), dtype=torch.bool)
    mask[3, 4] = False
    deep_pk = (0.9 * torch.exp(-0.5 * ((idx - 25.0) / 2.0) ** 2)).expand(1, d_n, 6, 8)
    vol_b[:, 0, :, mask] = deep_pk[:, :, mask]
    out_a, out_b = head(vol_a, ld), head(vol_b, ld)
    assert (
        out_a["probs"][0, :, 3, 4] - out_b["probs"][0, :, 3, 4]
    ).abs().max().item() < 1e-6
    assert (
        out_a["depth_m"][0, 0, 3, 4] - out_b["depth_m"][0, 0, 3, 4]
    ).abs().item() < 1e-6

    # Also verify exact depth shift equivariance for depth_only_3d=True.
    vol_s = vol_a.clone()
    vol_s[:, 0] = 0.9 * torch.exp(-0.5 * ((idx - (12.0 + shift)) / 2.0) ** 2)
    out_s = head(vol_s, ld)
    diff = (
        torch.log(out_s["depth_m"]) - torch.log(out_a["depth_m"]) - shift * step_ld
    ).abs()
    assert diff.max().item() < 1e-4


def test_affinity_bilateral_aggregation_support_edges_and_validation() -> None:
    """Bilateral 3x3 affinity preserves support mask, rejects bad args, and isolates edges."""
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="Invalid"):
            FrustumDepthConfig(affinity_agg_passes=bad)  # type: ignore[arg-type]

    cfg = FrustumDepthConfig(
        num_planes=24,
        volume_channels=8,
        head_channels=8,
        num_3d_blocks=2,
        depth_only_3d=True,
        affinity_agg_passes=2,
    )
    assert FrustumDepthConfig.from_dict(cfg.to_dict()) == cfg

    torch.manual_seed(11)
    head = FrustumDepthHead(cfg)
    d_n, h, w = 24, 6, 8
    ld = torch.linspace(math.log(0.1), math.log(1.6), d_n).view(1, d_n)
    idx = torch.arange(d_n, dtype=torch.float32).view(1, d_n, 1, 1)
    vol = torch.zeros(1, 4, d_n, h, w)
    vol[:, 0] = 0.8 * torch.exp(-0.5 * ((idx - 10.0) / 1.5) ** 2)
    vol[:, 1] = 1.0
    vol[:, 2] = ld.view(1, d_n, 1, 1)
    vol[:, 3] = 0.5
    # Left half unsupported (non-overlap) must stay non-overlap and never contaminate right,
    # even when unsupported voxels hold non-zero garbage correlation values.
    vol[:, 1, :, :, :4] = 0.0
    vol[:, 0, :, :, :4] = 0.0
    vol_dirty_unsup = vol.clone()
    vol_dirty_unsup[:, 0, :, :, :4] = 9.0

    with pytest.raises(ValueError, match="ref_affinity"):
        head(vol, ld)
    with pytest.raises(ValueError, match="Expected ref_affinity"):
        head(vol, ld, ref_affinity=torch.zeros(1, 4, h, w))

    # Feature map where pixel (3, 5) is orthogonal to surrounding tabletop features.
    feat = torch.zeros(1, 4, h, w)
    feat[:, 0] = 1.0
    feat[:, 0, 3, 5] = 0.0
    feat[:, 1, 3, 5] = 1.0
    ref_aff = compute_ref_affinity_3x3(feat)
    assert ref_aff.shape == (1, 9, h, w)
    # Center pixel (3, 5) has similarity 1.0 with itself and 0.0 with all 8 neighbors.
    assert float(ref_aff[0, 4, 3, 5]) == pytest.approx(1.0, abs=1e-5)
    assert float(ref_aff[0, 0, 3, 5]) == pytest.approx(0.0, abs=1e-5)

    # Corrupt surrounding pixels on right half to deep plane 20; isolated (3, 5) stays near 10.
    vol_edge = vol.clone()
    deep = 0.8 * torch.exp(-0.5 * ((idx - 20.0) / 1.5) ** 2)
    vol_edge[:, 0, :, :, 4:] = deep.expand(1, d_n, h, 4)
    vol_edge[:, 0, :, 3, 5] = vol[:, 0, :, 3, 5]

    head.eval()
    out_clean = head(vol, ld, ref_affinity=ref_aff)
    out_dirty = head(vol_dirty_unsup, ld, ref_affinity=ref_aff)
    assert (
        out_dirty["depth_m"][:, :, :, 4:] - out_clean["depth_m"][:, :, :, 4:]
    ).abs().max().item() < 1e-6
    out_edge = head(vol_edge, ld, ref_affinity=ref_aff)
    assert not out_edge["overlap_mask"][:, :, :, :4].any()
    assert out_edge["overlap_mask"][:, :, :, 4:].all()
    assert (
        abs(float(out_edge["depth_m"][0, 0, 3, 5] - out_clean["depth_m"][0, 0, 3, 5]))
        < 0.015
    )

    # Verify finite gradients through affinity_beta.
    head.train()
    out_t = head(vol_edge, ld, ref_affinity=ref_aff)
    gt_d = torch.full_like(out_t["depth_m"], 0.45)
    gt_v = torch.ones_like(out_t["depth_m"], dtype=torch.bool)
    losses = compute_frustum_loss(out_t, gt_d, gt_v, log_d=ld)
    losses["loss"].backward()
    assert head.affinity_beta.grad is not None
    assert torch.isfinite(head.affinity_beta.grad).all()
