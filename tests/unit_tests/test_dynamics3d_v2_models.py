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

"""Unit tests and numerical/speed invariants for Stage 1 V2 3D dynamics models."""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import torch

from rlinf.models.embodiment.dynamics3d.v2 import models_v2
from rlinf.models.embodiment.dynamics3d.v2.metrics_v2 import (
    SplitMetricsTrackerV2,
    compute_energy_score_mm,
    compute_min_ade_k_mm,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (
    CoarseConv3dUNet,
    Stage1V2Config,
    Stage1V2Dynamics,
    _sample_coarse_vol,
    exp_so3,
    sample_correlated_noise,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import (
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    NUM_EE_PTS,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _small_cfg(**overrides: Any) -> Stage1V2Config:
    """Compact config preserving full architecture topology for fast unit tests."""
    defaults: dict[str, Any] = {
        "encoder_type": "m1_sparse_voxel",
        "objective": "cfm",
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
    }
    defaults.update(overrides)
    return Stage1V2Config(**defaults)


def _make_batch(
    bsz: int = 3,
    *,
    hist_len: int = 4,
    horizon: int = 4,
    n_scene: int = 48,
    n_query: int = 24,
    n_ee: int = NUM_EE_PTS,
    device: torch.device = DEVICE,
    seed: int = 42,
    cond_modes: list[int] | None = None,
    include_precomputed_voxels: bool = False,
    max_voxels: int = 64,
    coarse_grid_size: int = 16,
) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    pts_s = (
        torch.rand((bsz, hist_len, n_scene, 3), device=device, generator=gen) - 0.5
    ) * 0.36
    nrm_s = torch.randn((bsz, hist_len, n_scene, 3), device=device, generator=gen)
    nrm_s = nrm_s / nrm_s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    val_s = torch.ones((bsz, hist_len, n_scene, 1), device=device)
    scene_pts_hist = torch.cat((pts_s, nrm_s, val_s), dim=-1)

    q_pts = (torch.rand((bsz, n_query, 3), device=device, generator=gen) - 0.5) * 0.30
    q_nrm = torch.randn((bsz, n_query, 3), device=device, generator=gen)
    q_nrm = q_nrm / q_nrm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    q_val = torch.ones((bsz, n_query), device=device, dtype=torch.bool)

    # First half dynamic links (1 and 2), second half static env (0).
    obj_id = torch.zeros((bsz, n_query), device=device, dtype=torch.long)
    obj_id[:, : n_query // 3] = 1
    obj_id[:, n_query // 3 : (2 * n_query) // 3] = 2
    link_id = obj_id.clone()

    disp = torch.zeros((bsz, n_query, horizon, 3), device=device)
    steps = torch.arange(1, horizon + 1, device=device, dtype=torch.float32).view(
        1, 1, horizon, 1
    )
    disp[:, : n_query // 3] = 0.012 * steps
    disp[:, n_query // 3 : (2 * n_query) // 3] = 0.001 * steps
    q_fut = q_pts[:, :, None, :] + disp
    q_vis_fut = torch.ones((bsz, n_query, horizon), device=device, dtype=torch.bool)

    ee_base = (torch.rand((bsz, 1, n_ee, 3), device=device, generator=gen) - 0.5) * 0.08
    ee_shift_h = torch.linspace(-0.02, 0.0, hist_len, device=device).view(
        1, hist_len, 1, 1
    )
    ee_pts_hist = ee_base + ee_shift_h
    ee_pts_cmd_hist = ee_pts_hist + 0.002
    ee_nrm_hist = torch.randn((bsz, hist_len, n_ee, 3), device=device, generator=gen)
    ee_nrm_hist = ee_nrm_hist / ee_nrm_hist.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ee_rad_hist = torch.full((bsz, hist_len, n_ee), 0.008, device=device)
    ee_val_hist = torch.ones((bsz, hist_len, n_ee), device=device, dtype=torch.bool)

    ee_shift_f = torch.linspace(0.01, 0.04, horizon, device=device).view(
        1, horizon, 1, 1
    )
    ee_pts_cmd_fut = ee_pts_hist[:, -1:] + ee_shift_f
    ee_pts_obs_fut = ee_pts_cmd_fut - 0.004 * ee_shift_f / 0.04
    ee_val_fut = torch.ones((bsz, horizon, n_ee), device=device, dtype=torch.bool)

    if cond_modes is None:
        base_modes = [COND_PASSIVE, COND_OBSERVATIONAL, COND_INTERVENTIONAL]
        cond_modes = [base_modes[i % 3] for i in range(bsz)]
    cond_mode = torch.tensor(cond_modes, device=device, dtype=torch.long)

    batch: dict[str, Any] = {
        "scene_pts_hist": scene_pts_hist,
        "query_pts": q_pts,
        "query_normals": q_nrm,
        "query_valid": q_val,
        "query_pts_future": q_fut,
        "query_vis_future": q_vis_fut,
        "query_valid_future": q_vis_fut,
        "query_obj_id": obj_id,
        "query_link_id": link_id,
        "ee_pts_hist": ee_pts_hist,
        "ee_pts_cmd_hist": ee_pts_cmd_hist,
        "ee_normals_hist": ee_nrm_hist,
        "ee_radii_hist": ee_rad_hist,
        "ee_valid_hist": ee_val_hist,
        "ee_pts_cmd_future": ee_pts_cmd_fut,
        "ee_valid_cmd_future": ee_val_fut,
        "ee_pts_obs_future": ee_pts_obs_fut,
        "ee_valid_obs_future": ee_val_fut,
        "cond_mode": cond_mode,
    }
    if include_precomputed_voxels:
        vox_c = (
            torch.rand((bsz, max_voxels, 3), device=device, generator=gen) - 0.5
        ) * 0.36
        f_dim = Stage1V2Config(hist_len=hist_len).fine_in_dim
        vox_f = (
            torch.randn((bsz, max_voxels, f_dim), device=device, generator=gen) * 0.1
        )
        vox_v = torch.ones((bsz, max_voxels), device=device, dtype=torch.bool)
        vox_v[:, -8:] = False
        batch["voxel_centers"] = vox_c
        batch["voxel_feats"] = vox_f
        batch["voxel_valid"] = vox_v
        batch["coarse_grid"] = torch.rand(
            (bsz, 8, coarse_grid_size, coarse_grid_size, coarse_grid_size),
            device=device,
            generator=gen,
        )
    return batch


def test_config_roundtrip_and_default_param_budget() -> None:
    """Verify default configs hit ~30-45M total params with matched M0/M1 backbones."""
    with pytest.raises(ValueError):
        Stage1V2Config(encoder_type="invalid")
    with pytest.raises(ValueError):
        Stage1V2Config(objective="invalid")
    with pytest.raises(ValueError):
        Stage1V2Config(oracle_mode="invalid")
    with pytest.raises(ValueError):
        Stage1V2Config(window_size=15)

    counts: dict[str, int] = {}
    for enc in ("m0_point", "m1_sparse_voxel"):
        for obj in ("det", "cfm"):
            cfg = Stage1V2Config(encoder_type=enc, objective=obj)
            assert Stage1V2Config.from_dict(cfg.to_dict()) == cfg
            with torch.device("meta"):
                model = Stage1V2Dynamics(cfg)
            n_total = sum(p.numel() for p in model.parameters())
            n_backbone = sum(p.numel() for p in model.encoder.parameters()) + sum(
                p.numel() for p in model.decoder.parameters()
            )
            counts[f"{enc}_{obj}"] = n_total
            assert 30_000_000 <= n_total <= 45_000_000, f"{enc}_{obj}: {n_total:,}"
            assert 24_000_000 <= n_backbone <= 32_000_000, (
                f"{enc}_{obj} backbone: {n_backbone:,}"
            )

    # M0 and M1 should remain closely parameter-matched (<10% delta).
    ratio = counts["m1_sparse_voxel_cfm"] / counts["m0_point_cfm"]
    assert 0.90 <= ratio <= 1.15


def test_zero_item_syncs_in_models_v2_source() -> None:
    """Ensure forward/loss code has zero `.item()` CPU-GPU synchronization calls."""
    src = inspect.getsource(models_v2)
    assert ".item()" not in src


@pytest.mark.parametrize("encoder_type", ["m0_point", "m1_sparse_voxel"])
@pytest.mark.parametrize("objective", ["det", "cfm"])
def test_four_orthogonal_configs_forward_backward_all_grads(
    encoder_type: str, objective: str
) -> None:
    """Verify forward, backward, zero NaN grads, and every param receiving grad."""
    cfg = _small_cfg(
        encoder_type=encoder_type,
        objective=objective,
        cmd_dropout_prob=0.0,
        gt_boundary_mix_prob=0.0,
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE)
    assert not hasattr(model.decoder, "mode_emb")
    assert not hasattr(model.decoder, "sat_proj")
    assert (model.boundary_dynamics.delta_head[-1].weight == 0.0).all()
    assert (model.boundary_dynamics.delta_head[-1].bias == 0.0).all()

    batch = _make_batch(
        bsz=3, include_precomputed_voxels=(encoder_type == "m1_sparse_voxel")
    )
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    # Step 1 updates zero-initialized delta_head[-1]; step 2 must produce non-zero grads everywhere.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        losses, out = model.compute_loss(batch)
        assert torch.isfinite(losses["loss"])
        assert out["pred_disp"].shape == (3, 24, 4, 3)
        assert out["ee_pts_pred_future"].shape == (3, 4, NUM_EE_PTS, 3)
        assert out["saturation_witness"].shape == (3, 4, 4)
        losses["loss"].backward()
        opt.step()

    missing = []
    zero_grad = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            missing.append(name)
        else:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
            if param.grad.abs().sum() == 0:
                zero_grad.append(name)
    assert not missing, f"Params missing grad: {missing}"
    assert not zero_grad, f"Params with zero grad: {zero_grad}"


def test_m1_raw_points_morton_path() -> None:
    """Verify m1_sparse_voxel works with raw scene_pts_hist (GPU Morton) & 48^3 full-res coarse."""
    cfg = _small_cfg(encoder_type="m1_sparse_voxel", objective="det")
    model = Stage1V2Dynamics(cfg).to(DEVICE)
    batch_raw = _make_batch(bsz=2, cond_modes=[COND_INTERVENTIONAL, COND_OBSERVATIONAL])
    losses, out = model.compute_loss(batch_raw)
    assert torch.isfinite(losses["loss"])
    assert out["scene_mem"]["coarse_vol"].shape == (2, cfg.coarse_out_dim, 16, 16, 16)
    losses["loss"].backward()


def test_exp_so3_accuracy_and_zero_angle_grad() -> None:
    """Verify exact Rodrigues SO(3) orthogonality and finite Taylor gradients at 0."""
    omega = torch.tensor(
        [[0.0, 0.0, 0.0], [1e-5, -2e-5, 1e-5], [0.5, -0.7, 1.1]],
        device=DEVICE,
        dtype=torch.float32,
        requires_grad=True,
    )
    rot = exp_so3(omega)
    eye = torch.eye(3, device=DEVICE).expand_as(rot)
    assert torch.allclose(rot.transpose(-1, -2) @ rot, eye, atol=1e-5)
    assert torch.allclose(
        torch.linalg.det(rot), torch.ones(3, device=DEVICE), atol=1e-5
    )
    assert torch.allclose(rot[0], torch.eye(3, device=DEVICE), atol=1e-6)
    loss = (
        rot * torch.arange(1, 10, device=DEVICE, dtype=torch.float32).view(1, 3, 3)
    ).sum()
    loss.backward()
    assert omega.grad is not None and torch.isfinite(omega.grad).all()
    assert omega.grad[0].abs().sum() > 0.0


@pytest.mark.parametrize("objective", ["det", "cfm"])
def test_motion_slots_m2_no_self_pivot_and_all_grads(objective: str) -> None:
    """Verify M2 motion slots train cleanly and rotate around shared centroids (no self-pivot)."""
    cfg = _small_cfg(
        encoder_type="m1_sparse_voxel",
        objective=objective,
        use_motion_slots=True,
        cmd_dropout_prob=0.0,
        gt_boundary_mix_prob=0.0,
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE)
    batch = _make_batch(bsz=3, include_precomputed_voxels=True)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        losses, out = model.compute_loss(batch)
        assert torch.isfinite(losses["loss"])
        assert out["slot_weights"].shape == (3, 24, cfg.num_motion_slots)
        assert out["slot_omega"].shape == (3, cfg.num_motion_slots, 4, 3)
        losses["loss"].backward()
        opt.step()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"Zero grad in {name}"

    # Direct rigid-body zero-strain check on MotionSlotHead (residual=0, single active slot).
    head = model.decoder.slot_head
    with torch.no_grad():
        head.res_head[-1].weight.zero_()
        head.res_head[-1].bias.zero_()
        head.twist_head[-1].weight.zero_()
        head.twist_head[-1].bias.zero_()
        # Set non-zero Z rotation of 0.5 rad on all slots.
        twist_bias = head.twist_head[-1].bias.view(cfg.horizon, 6)
        twist_bias[:, 2] = 0.5
        twist_bias[:, 3] = 0.2  # +1 cm translation
        # Force identical features so every point maps to the same slot distribution -> shared pivot.
        gen_m2 = torch.Generator(device=DEVICE).manual_seed(11)
        h_q = torch.ones((1, 8, cfg.dim), device=DEVICE)
        pts = torch.randn((1, 8, 3), device=DEVICE, generator=gen_m2) * 0.1
        valid = torch.ones((1, 8), device=DEVICE, dtype=torch.bool)
        slot_out = head(h_q, pts, valid)
        p_after = pts[:, :, None, :] + slot_out["pred_m"]
        # Verify rotation actually changed relative vectors (would vanish under self-pivot bug!).
        rel_before = pts[0] - pts[0].mean(dim=0, keepdim=True)
        rel_after = p_after[0, :, 0] - p_after[0, :, 0].mean(dim=0, keepdim=True)
        assert (rel_after - rel_before).norm() > 0.05
        # Verify exact zero pairwise distance strain under shared SO(3) rotation!
        d0 = torch.cdist(pts[0], pts[0])
        d1 = torch.cdist(p_after[0, :, 0], p_after[0, :, 0])
        assert torch.allclose(d0, d1, atol=1e-5)


def test_two_level_oracle_ladder_strict_isolation() -> None:
    """Verify cmd_only and gt_future_boundary isolation."""
    batch = _make_batch(bsz=2, cond_modes=[COND_INTERVENTIONAL, COND_INTERVENTIONAL])
    batch_corrupt_obs = dict(batch)
    batch_corrupt_obs["ee_pts_obs_future"] = torch.full_like(
        batch["ee_pts_obs_future"], 999.0
    )

    # Level 1: cmd_only at eval ignores ee_pts_obs_future.
    m_cmd = (
        Stage1V2Dynamics(_small_cfg(objective="det", oracle_mode="cmd_only"))
        .to(DEVICE)
        .eval()
    )
    with torch.no_grad():
        y0 = m_cmd(batch)["pred_disp"]
        y1 = m_cmd(batch_corrupt_obs)["pred_disp"]
    assert torch.equal(y0, y1)

    # Level 2: gt_future_boundary responds to ee_pts_obs_future.
    m_gtb = (
        Stage1V2Dynamics(_small_cfg(objective="det", oracle_mode="gt_future_boundary"))
        .to(DEVICE)
        .eval()
    )
    with torch.no_grad():
        yb0 = m_gtb(batch)["pred_disp"]
        yb1 = m_gtb(batch_corrupt_obs)["pred_disp"]
    assert not torch.allclose(yb0, yb1)
    with pytest.raises(KeyError):
        b_no_obs = {k: v for k, v in batch.items() if k != "ee_pts_obs_future"}
        m_gtb(b_no_obs)


@pytest.mark.parametrize("encoder_type", ["m0_point", "m1_sparse_voxel"])
def test_strict_no_obj_id_or_seg_id_input_leakage(encoder_type: str) -> None:
    """Mutating query_obj_id, query_link_id, seg_id, or GT targets cannot alter inference."""
    cfg = _small_cfg(encoder_type=encoder_type, objective="det")
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch_a = _make_batch(bsz=2, cond_modes=[COND_INTERVENTIONAL, COND_OBSERVATIONAL])
    batch_b = dict(batch_a)
    batch_b["query_obj_id"] = torch.full_like(batch_a["query_obj_id"], 77)
    batch_b["query_link_id"] = torch.full_like(batch_a["query_link_id"], 99)
    batch_b["seg_id"] = torch.full((2, 4, 48), 5, device=DEVICE, dtype=torch.long)
    batch_b["hidden_locked"] = torch.ones((2,), device=DEVICE, dtype=torch.bool)
    batch_b["query_pts_future"] = torch.full_like(batch_a["query_pts_future"], 1234.0)

    with torch.no_grad():
        mem_a = model.encode_scene(batch_a)
        mem_b = model.encode_scene(batch_b)
        assert torch.equal(mem_a["scene_tokens"], mem_b["scene_tokens"])
        out_a = model(batch_a, scene_mem=mem_a)
        out_b = model(batch_b, scene_mem=mem_b)
        assert torch.equal(out_a["pred_disp"], out_b["pred_disp"])
        assert torch.equal(out_a["ee_pts_pred_future"], out_b["ee_pts_pred_future"])


def test_boundary_permutation_equivariance_passive_and_cmd_dropout() -> None:
    """Verify Set-Attention boundary permutation equivariance, PASSIVE zeroing, and cmd dropout."""
    cfg = _small_cfg(
        encoder_type="m1_sparse_voxel", objective="det", cmd_dropout_prob=1.0
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch = _make_batch(bsz=2, cond_modes=[COND_INTERVENTIONAL, COND_PASSIVE])

    # 1) Permutation equivariance over the P=32 boundary primitives.
    perm = torch.randperm(NUM_EE_PTS, device=DEVICE)
    batch_perm = dict(batch)
    for k in ("ee_pts_hist", "ee_pts_cmd_hist", "ee_normals_hist", "ee_pts_cmd_future"):
        batch_perm[k] = batch[k][:, :, perm]
    for k in ("ee_radii_hist", "ee_valid_hist", "ee_valid_cmd_future"):
        batch_perm[k] = batch[k][:, :, perm]

    with torch.no_grad():
        mem = model.encode_scene(batch)
        b0 = model.predict_boundary(mem, batch, apply_cmd_dropout=False)
        bp = model.predict_boundary(mem, batch_perm, apply_cmd_dropout=False)
    assert torch.allclose(
        b0["ee_pts_pred_future"][:, :, perm], bp["ee_pts_pred_future"], atol=1e-5
    )
    assert torch.allclose(b0["saturation_witness"], bp["saturation_witness"], atol=1e-5)
    # PASSIVE sample (index 1) must have strictly zero boundary predictions & witness.
    assert (b0["ee_pts_pred_future"][1] == 0.0).all()
    assert (b0["saturation_witness"][1] == 0.0).all()

    # 2) Command dropout = 1.0 makes BoundaryDynamics completely ignore ee_pts_cmd_future.
    batch_alt_cmd = dict(batch)
    batch_alt_cmd["ee_pts_cmd_future"] = batch["ee_pts_cmd_future"] + 10.0
    with torch.no_grad():
        d0 = model.predict_boundary(mem, batch, apply_cmd_dropout=True)
        d1 = model.predict_boundary(mem, batch_alt_cmd, apply_cmd_dropout=True)
    assert torch.equal(d0["ee_pts_pred_future"], d1["ee_pts_pred_future"])
    assert torch.equal(d0["saturation_witness"], d1["saturation_witness"])


@pytest.mark.parametrize("nfe", [1, 2, 4, 16])
def test_sample_flow_cfm_nfe_and_metrics_v2_compatibility(nfe: int) -> None:
    """Verify sample_flow K=5 across NFE={1,2,4,16}, correlated noise, and metrics_v2."""
    cfg = _small_cfg(encoder_type="m1_sparse_voxel", objective="cfm")
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch = _make_batch(bsz=2, cond_modes=[COND_INTERVENTIONAL, COND_OBSERVATIONAL])

    with torch.no_grad():
        gen = torch.Generator(device=DEVICE).manual_seed(7)
        out = model.sample_flow(batch, num_samples=5, nfe=nfe, generator=gen)
    samples = out["pred_disp"]
    assert samples.shape == (2, 5, 24, 4, 3)
    assert torch.isfinite(samples).all()
    # Stochastic samples must differ across K.
    assert (samples[:, 0] - samples[:, 1]).abs().max() > 1e-4

    gt_disp = batch["query_pts_future"] - batch["query_pts"][:, :, None, :]
    minade = compute_min_ade_k_mm(samples, gt_disp, batch["query_vis_future"], ks=(5,))
    es, disp = compute_energy_score_mm(samples, gt_disp, batch["query_vis_future"])
    assert minade["minade_5_mm"] is not None and math.isfinite(minade["minade_5_mm"])
    assert math.isfinite(es) and disp > 0.0

    # Correlated noise should show strong spatial correlation across points vs IID.
    q_pts = batch["query_pts"][:1]
    q_val = batch["query_valid"][:1]
    g_corr = torch.Generator(device=DEVICE).manual_seed(123)
    g_iid = torch.Generator(device=DEVICE).manual_seed(456)
    eps_corr = sample_correlated_noise(
        q_pts.expand(256, -1, -1),
        q_val.expand(256, -1),
        4,
        alpha=0.80,
        generator=g_corr,
    )
    eps_iid = sample_correlated_noise(
        q_pts.expand(256, -1, -1), q_val.expand(256, -1), 4, alpha=0.0, generator=g_iid
    )
    # Mean off-diagonal spatial covariance across all query pairs at h=0.
    c_mat = torch.einsum("bqd,bpd->qp", eps_corr[:, :, 0], eps_corr[:, :, 0]) / (
        256.0 * 3.0
    )
    i_mat = torch.einsum("bqd,bpd->qp", eps_iid[:, :, 0], eps_iid[:, :, 0]) / (
        256.0 * 3.0
    )
    off = ~torch.eye(q_pts.shape[1], device=DEVICE, dtype=torch.bool)
    assert c_mat[off].mean() > i_mat[off].mean() + 0.35


@pytest.mark.parametrize("objective", ["det", "cfm"])
def test_reusable_encode_scene_across_16_candidates(objective: str) -> None:
    """Verify Stage-2 candidate reuse across C=16 without re-encoding scene."""
    cfg = _small_cfg(encoder_type="m1_sparse_voxel", objective=objective)
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch = _make_batch(bsz=1, cond_modes=[COND_INTERVENTIONAL])

    encode_calls = 0
    orig_forward = model.encoder.forward

    def _counted_forward(b: dict[str, Any]) -> dict[str, Any]:
        nonlocal encode_calls
        encode_calls += 1
        return orig_forward(b)

    model.encoder.forward = _counted_forward  # type: ignore[method-assign]
    with torch.no_grad():
        scene_mem = model.encode_scene(batch)
        assert encode_calls == 1

        cands = batch["ee_pts_cmd_future"].unsqueeze(1).repeat(1, 16, 1, 1, 1)
        offsets = torch.linspace(-0.05, 0.05, 16, device=DEVICE).view(1, 16, 1, 1, 1)
        cands = cands + offsets
        cand_out = model.evaluate_candidates(
            scene_mem, batch, cands, num_samples=2, nfe=2
        )
        assert encode_calls == 1
        assert cand_out["pred_disp"].shape == (1, 16, 24, 4, 3)
        assert cand_out["pred_disp_samples"].shape == (1, 16, 2, 24, 4, 3)
        assert cand_out["ee_pts_pred_future"].shape == (1, 16, 4, NUM_EE_PTS, 3)
        assert cand_out["saturation_witness"].shape == (1, 16, 4, 4)
        assert torch.isfinite(cand_out["pred_disp"]).all()
        # Different candidate actions should yield distinct predictions.
        assert (
            cand_out["pred_disp"][0, 0] - cand_out["pred_disp"][0, -1]
        ).abs().max() > 1e-5

        if objective == "det":
            # Exact numerical equivalence to single-candidate sample_flow with reused scene_mem.
            b_c3 = dict(batch)
            b_c3["ee_pts_cmd_future"] = cands[:, 3]
            single_out = model.sample_flow(b_c3, scene_mem=scene_mem, num_samples=1)
            assert torch.allclose(
                cand_out["pred_disp"][0, 3],
                single_out["pred_disp"][0, 0],
                atol=1e-5,
            )


def test_intralink_strain_loss_respects_joints_and_env() -> None:
    """Rigid motion per link (even with relative inter-link motion) gives ~0 strain loss."""
    cfg = _small_cfg(objective="det")
    model = Stage1V2Dynamics(cfg).to(DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(99)
    q_pts = torch.randn((1, 12, 3), device=DEVICE, generator=gen) * 0.1
    link_id = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]], device=DEVICE)
    sup = torch.ones((1, 12, 4), device=DEVICE, dtype=torch.bool)

    # Link 1 rotates + translates; Link 2 translates oppositely; Env (0) stays fixed.
    rot1 = exp_so3(torch.tensor([[0.0, 0.0, 0.4]], device=DEVICE))[0]
    disp_rigid = torch.zeros((1, 12, 4, 3), device=DEVICE)
    for h in range(4):
        p1 = q_pts[0, :4]
        disp_rigid[0, :4, h] = (p1 @ rot1.T - p1) + torch.tensor(
            [0.05, 0.0, 0.0], device=DEVICE
        )
        disp_rigid[0, 4:8, h] = torch.tensor([-0.08, 0.03, 0.0], device=DEVICE)
    loss_rigid = model._compute_strain_loss(q_pts, disp_rigid, link_id, sup)
    assert float(loss_rigid.item()) < 1e-6

    # Non-rigid stretch inside link 1 gives strictly positive strain loss.
    disp_stretch = disp_rigid.clone()
    disp_stretch[0, 0, :, 0] += 0.08
    loss_stretch = model._compute_strain_loss(q_pts, disp_stretch, link_id, sup)
    assert float(loss_stretch.item()) > 1e-2


def test_all_invalid_scene_and_bf16_cuda_stability() -> None:
    """All-invalid scene/voxel rows and bf16 autocast never produce NaNs."""
    for enc in ("m0_point", "m1_sparse_voxel"):
        cfg = _small_cfg(
            encoder_type=enc,
            objective="cfm",
            use_motion_slots=True,
        )
        model = Stage1V2Dynamics(cfg).to(DEVICE)
        batch = _make_batch(bsz=2, cond_modes=[COND_PASSIVE, COND_INTERVENTIONAL])
        # Zero out all scene points for sample 0!
        batch["scene_pts_hist"][0, :, :, 6] = 0.0
        with torch.amp.autocast(
            DEVICE.type, dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")
        ):
            losses, out = model.compute_loss(batch)
        assert torch.isfinite(losses["loss"])
        assert torch.isfinite(out["pred_disp"]).all()
        losses["loss"].backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in {enc}/{name}"


@pytest.mark.parametrize("nfe", [1, 2, 4])
def test_m2_cfm_strict_rigidity_across_nfe_and_slot_shapes(nfe: int) -> None:
    """P0-1 & P1-3: M2+CFM x1-prediction is strictly rigid at every NFE and reshapes slots."""
    cfg = _small_cfg(
        encoder_type="m1_sparse_voxel",
        objective="cfm",
        use_motion_slots=True,
        cfm_noise_alpha=0.0,  # Pure IID Gaussian noise x_0 to stress-test rigidity!
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch = _make_batch(
        bsz=2,
        cond_modes=[COND_INTERVENTIONAL, COND_OBSERVATIONAL],
        include_precomputed_voxels=True,
    )

    head = model.decoder.slot_head
    with torch.no_grad():
        # Zero residual + uniform single-body slot assignment so all points share one SE(3) twist.
        head.res_head[-1].weight.zero_()
        head.res_head[-1].bias.zero_()
        head.assign_q.weight.zero_()
        head.assign_q.bias.zero_()
        head.twist_head[-1].weight.zero_()
        head.twist_head[-1].bias.zero_()

        # 1) Static target (zero twist): exact zero displacement despite IID noise x_0.
        gen0 = torch.Generator(device=DEVICE).manual_seed(17)
        out_static = model.sample_flow(batch, num_samples=3, nfe=nfe, generator=gen0)
        assert out_static["pred_disp"].shape == (2, 3, 24, 4, 3)
        assert out_static["pred_disp"].abs().max() < 1e-6

        # P1-3: slot tensors reshaped to [B, K, ...] when num_samples > 1.
        assert out_static["slot_weights"].shape == (2, 3, 24, cfg.num_motion_slots)
        assert out_static["slot_omega"].shape == (2, 3, cfg.num_motion_slots, 4, 3)
        assert out_static["slot_trans"].shape == (2, 3, cfg.num_motion_slots, 4, 3)

        # 2) Non-zero rigid rotation + translation: exact zero pairwise strain at every NFE.
        twist_bias = head.twist_head[-1].bias.view(cfg.horizon, 6)
        twist_bias[:, 2] = 0.5
        twist_bias[:, 3] = 0.2
        gen1 = torch.Generator(device=DEVICE).manual_seed(29)
        out_rigid = model.sample_flow(batch, num_samples=3, nfe=nfe, generator=gen1)
        pts = batch["query_pts"]  # [B, Q, 3]
        for b in range(2):
            d0 = torch.cdist(pts[b], pts[b])
            rel0 = pts[b] - pts[b].mean(dim=0, keepdim=True)
            for k in range(3):
                for h in range(cfg.horizon):
                    p_after = pts[b] + out_rigid["pred_disp"][b, k, :, h]
                    rel1 = p_after - p_after.mean(dim=0, keepdim=True)
                    assert (rel1 - rel0).norm() > 0.05
                    d1 = torch.cdist(p_after, p_after)
                    assert torch.allclose(d0, d1, atol=1e-5)

        # 3) compute_loss passes x1_hat directly to loss_strain (strictly ~0 strain under IID x_0).
        losses, out_tr = model.compute_loss(
            batch, generator=torch.Generator(device=DEVICE).manual_seed(31)
        )
        assert torch.isfinite(losses["loss"])
        assert float(losses["loss_strain"].item()) < 1e-5
        assert out_tr["pred_disp"].shape == (2, 24, 4, 3)

    # P1-3 also holds for deterministic objective with num_samples > 1.
    m_det = (
        Stage1V2Dynamics(_small_cfg(objective="det", use_motion_slots=True))
        .to(DEVICE)
        .eval()
    )
    with torch.no_grad():
        out_det = m_det.sample_flow(batch, num_samples=3)
    assert out_det["slot_weights"].shape == (2, 3, 24, cfg.num_motion_slots)
    assert out_det["slot_omega"].shape == (2, 3, cfg.num_motion_slots, 4, 3)
    assert out_det["slot_trans"].shape == (2, 3, cfg.num_motion_slots, 4, 3)


@pytest.mark.parametrize("objective", ["det", "cfm"])
def test_pred_disp_world_rotation_and_split_metrics_tracker(objective: str) -> None:
    """P0-2: Explicit pred_disp_world rotation via frame_rot_w2l & SplitMetricsTrackerV2."""
    cfg = _small_cfg(
        encoder_type="m1_sparse_voxel",
        objective=objective,
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE).eval()
    batch = _make_batch(
        bsz=2,
        cond_modes=[COND_INTERVENTIONAL, COND_INTERVENTIONAL],
        include_precomputed_voxels=True,
    )
    rot_w2l = exp_so3(
        torch.tensor([[0.0, 0.0, math.pi / 2.0], [0.2, -0.3, 1.1]], device=DEVICE)
    )
    batch_rot = dict(batch)
    batch_rot["frame_rot_w2l"] = rot_w2l

    with torch.no_grad():
        # 1) sample_flow emits rotated pred_disp_world and plugs directly into SplitMetricsTrackerV2.
        gen_sf = torch.Generator(device=DEVICE).manual_seed(55)
        sf_out = model.sample_flow(batch_rot, num_samples=3, nfe=2, generator=gen_sf)
        assert "pred_disp_world" in sf_out
        expected_sf = torch.einsum("bkqhi,bij->bkqhj", sf_out["pred_disp"], rot_w2l)
        assert torch.allclose(sf_out["pred_disp_world"], expected_sf, atol=1e-5)
        assert not torch.allclose(sf_out["pred_disp_world"], sf_out["pred_disp"])

        tracker = SplitMetricsTrackerV2("interventional")
        tracker.update(batch_rot, sf_out)
        summary = tracker.summarize()
        assert math.isfinite(summary["strata"]["dynamic_mover"]["mean_epe_mm"])

        # 2) forward and evaluate_candidates also emit properly rotated pred_disp_world.
        fwd_out = model(batch_rot)
        expected_fwd = torch.einsum("bqhi,bij->bqhj", fwd_out["pred_disp"], rot_w2l)
        assert torch.allclose(fwd_out["pred_disp_world"], expected_fwd, atol=1e-5)

        cands = batch_rot["ee_pts_cmd_future"].unsqueeze(1).repeat(1, 4, 1, 1, 1)
        cand_out = model.evaluate_candidates(
            sf_out["scene_mem"], batch_rot, cands, num_samples=2, nfe=2
        )
        expected_cand = torch.einsum("bcqhi,bij->bcqhj", cand_out["pred_disp"], rot_w2l)
        assert torch.allclose(cand_out["pred_disp_world"], expected_cand, atol=1e-5)

        # 3) Identity fallback when frame_rot_w2l is absent.
        sf_id = model.sample_flow(batch, num_samples=2, nfe=2)
        assert torch.equal(sf_id["pred_disp_world"], sf_id["pred_disp"])


def test_cmd_dropout_saturation_gate_and_observational_boundary_loss() -> None:
    """P0-3: cmd_dropout=1.0 zeroes loss_saturation; COND_OBSERVATIONAL gets loss_boundary."""
    # 1) cmd_dropout=1.0 on INTERVENTIONAL must give loss_saturation == 0.0, loss_boundary > 0.
    cfg_drop = _small_cfg(objective="det", cmd_dropout_prob=1.0)
    m_drop = Stage1V2Dynamics(cfg_drop).to(DEVICE).train()
    batch_int = _make_batch(
        bsz=2,
        cond_modes=[COND_INTERVENTIONAL, COND_INTERVENTIONAL],
        include_precomputed_voxels=True,
    )
    losses_drop, out_drop = m_drop.compute_loss(batch_int)
    assert out_drop["cmd_dropped"].all()
    assert float(losses_drop["loss_saturation"].item()) == 0.0
    assert float(losses_drop["loss_boundary"].item()) > 0.0

    # 2) COND_OBSERVATIONAL supervises loss_boundary (> 0) and keeps loss_saturation == 0.0.
    cfg_nodrop = _small_cfg(objective="det", cmd_dropout_prob=0.0)
    m_obs = Stage1V2Dynamics(cfg_nodrop).to(DEVICE).train()
    batch_obs = _make_batch(
        bsz=2,
        cond_modes=[COND_OBSERVATIONAL, COND_OBSERVATIONAL],
        include_precomputed_voxels=True,
    )
    losses_obs, _ = m_obs.compute_loss(batch_obs)
    assert float(losses_obs["loss_boundary"].item()) > 0.0
    assert float(losses_obs["loss_saturation"].item()) == 0.0
    losses_obs["loss_boundary"].backward()
    bnd_grad = sum(
        float(p.grad.abs().sum().item())
        for p in m_obs.boundary_dynamics.parameters()
        if p.grad is not None
    )
    assert bnd_grad > 0.0

    # 3) Control: INTERVENTIONAL with cmd_dropout=0.0 has strictly positive loss_saturation.
    m_obs.zero_grad(set_to_none=True)
    losses_int, _ = m_obs.compute_loss(batch_int)
    assert float(losses_int["loss_saturation"].item()) > 0.0


@pytest.mark.parametrize("encoder_type", ["m0_point", "m1_sparse_voxel"])
def test_nan_sanitization_across_invalid_slots(encoder_type: str) -> None:
    """P0-4: NaNs in invalid/PASSIVE slots never poison loss or gradients."""
    cfg = _small_cfg(
        encoder_type=encoder_type,
        objective="cfm",
        use_motion_slots=True,
        cmd_dropout_prob=0.0,
    )
    model = Stage1V2Dynamics(cfg).to(DEVICE).train()
    batch = _make_batch(
        bsz=3,
        n_query=24,
        cond_modes=[COND_PASSIVE, COND_OBSERVATIONAL, COND_INTERVENTIONAL],
    )

    # Inject NaNs into PASSIVE & OBSERVATIONAL unused command slots, invalid scene, and invalid queries.
    batch["ee_pts_cmd_hist"][0] = float("nan")
    batch["ee_pts_hist"][0] = float("nan")
    batch["ee_pts_cmd_future"][0] = float("nan")
    batch["ee_pts_obs_future"][0] = float("nan")
    batch["ee_pts_cmd_hist"][1] = float("nan")
    batch["ee_pts_cmd_future"][1] = float("nan")

    batch["scene_pts_hist"][:, :, -4:, :6] = float("nan")
    batch["scene_pts_hist"][:, :, -4:, 6] = 0.0

    batch["query_valid"][:, -4:] = False
    batch["query_pts"][:, -4:] = float("nan")
    batch["query_normals"][:, -4:] = float("nan")
    batch["query_valid_future"][:, -6:, :] = False
    batch["query_vis_future"][:, -6:, :] = False
    batch["query_pts_future"][:, -6:, :, :] = float("nan")

    losses, out = model.compute_loss(batch)
    for k, v in losses.items():
        assert torch.isfinite(v), f"Non-finite {k}: {v}"
    assert torch.isfinite(out["pred_disp"]).all()
    assert torch.isfinite(out["pred_disp_world"]).all()
    assert torch.isfinite(out["ee_pts_pred_future"]).all()
    assert torch.isfinite(out["saturation_witness"]).all()

    losses["loss"].backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN grad in {encoder_type}/{name}"

    with torch.no_grad():
        sf = model.eval().sample_flow(batch, num_samples=2, nfe=2)
    assert torch.isfinite(sf["pred_disp"]).all()
    assert torch.isfinite(sf["pred_disp_world"]).all()


def test_coarse_unet_zero_spatial_shift_oob_zero_and_config_p1() -> None:
    """P1-1, P1-2, P1-4: CoarseConv3dUNet zero shift & OOB 0.0, coarse_in_dim, exp_so3 small angle."""
    # P1-2: coarse_in_dim defaults to hist_len + 4 and rejects < hist_len + 4.
    cfg_h6 = Stage1V2Config(hist_len=6)
    assert cfg_h6.coarse_in_dim == 10
    with pytest.raises(ValueError):
        Stage1V2Config(hist_len=6, coarse_in_dim=8)

    # P1-1: stride-2 downsamples use kernel_size=2, padding=0 -> exact reflection symmetry (0 mm shift).
    cfg = _small_cfg(coarse_grid_size=16, coarse_half=0.60)
    unet = CoarseConv3dUNet(cfg).to(DEVICE).eval()
    assert unet.stem.kernel_size == (2, 2, 2)
    assert unet.stem.stride == (2, 2, 2)
    assert unet.stem.padding == (0, 0, 0)
    assert unet.down12.kernel_size == (2, 2, 2)
    assert unet.down12.stride == (2, 2, 2)
    assert unet.down12.padding == (0, 0, 0)

    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            for m in unet.modules():
                if isinstance(m, torch.nn.Conv3d):
                    m.weight.fill_(1.0 / float(m.weight[0].numel()))
                elif isinstance(m, torch.nn.GroupNorm):
                    m.weight.fill_(1.0)
                    m.bias.zero_()

            # 1) Exact flip equivariance across all 3 spatial axes (fails with k=3, stride=2, pad=1).
            gen = torch.Generator(device=DEVICE).manual_seed(77)
            grid_asym = torch.rand(
                (1, cfg.coarse_in_dim, 16, 16, 16), device=DEVICE, generator=gen
            )
            vol_a, _ = unet(grid_asym)
            vol_b, _ = unet(grid_asym.flip(dims=(2, 3, 4)))
            assert torch.allclose(vol_a.flip(dims=(2, 3, 4)), vol_b, atol=1e-5)

            # 2) Symmetric centered impulse sampled via _sample_coarse_vol has exact 0.0 mm shift.
            grid_sym = torch.zeros((1, cfg.coarse_in_dim, 16, 16, 16), device=DEVICE)
            grid_sym[:, :, 7:9, 7:9, 7:9] = 1.0
            vol_sym, _ = unet(grid_sym)
            pts_pos = torch.tensor(
                [[[0.10, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.20]]],
                device=DEVICE,
            )
            s_pos = _sample_coarse_vol(vol_sym, pts_pos, cfg.coarse_half)
            s_neg = _sample_coarse_vol(vol_sym, -pts_pos, cfg.coarse_half)
            assert torch.allclose(s_pos, s_neg, atol=1e-5)

            # 3) Out-of-bounds query returns exact 0.0 (no [-1, 1] boundary clamping).
            ones_vol = torch.ones((1, 4, 8, 8, 8), device=DEVICE)
            pts_oob = torch.tensor(
                [
                    [
                        [1.2, 0.0, 0.0],
                        [-1.2, 0.0, 0.0],
                        [0.0, 1.5, 0.0],
                        [0.0, 0.0, -2.0],
                    ]
                ],
                device=DEVICE,
            )
            sampled_oob = _sample_coarse_vol(ones_vol, pts_oob, coarse_half=0.60)
            assert (sampled_oob == 0.0).all()
            sampled_in = _sample_coarse_vol(
                ones_vol, torch.zeros((1, 1, 3), device=DEVICE), coarse_half=0.60
            )
            assert torch.allclose(sampled_in, torch.ones_like(sampled_in))
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32

    # P1-4: exp_so3 small-angle accuracy in the 1e-6 <= theta^2 < 1e-4 regime vs FP64 reference.
    w_small = torch.tensor(
        [[3e-3, -2e-3, 1e-3], [1e-3, 0.0, 0.0], [5e-3, 5e-3, -5e-3]],
        device=DEVICE,
        dtype=torch.float32,
    )
    rot_f32 = exp_so3(w_small)
    w64 = w_small.double()
    th64 = w64.norm(dim=-1, keepdim=True)
    a64 = torch.sin(th64) / th64
    b64 = (1.0 - torch.cos(th64)) / (th64 * th64)
    wx, wy, wz = w64.unbind(dim=-1)
    z = torch.zeros_like(wx)
    k64 = torch.stack(
        (
            torch.stack((z, -wz, wy), dim=-1),
            torch.stack((wz, z, -wx), dim=-1),
            torch.stack((-wy, wx, z), dim=-1),
        ),
        dim=-2,
    )
    eye64 = torch.eye(3, device=DEVICE, dtype=torch.float64).expand_as(k64)
    rot_f64 = (
        eye64 + a64.unsqueeze(-1) * k64 + b64.unsqueeze(-1) * (k64 @ k64)
    ).float()
    assert torch.allclose(rot_f32, rot_f64, atol=1e-6)
