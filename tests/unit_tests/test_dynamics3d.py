# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for the single canonical Stage 1 3D dynamics + FK codebase."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rlinf.models.embodiment.dynamics3d.data import (
    PairedCFDataset,
    Stage1Dataset,
    collate_stage1,
    prepare_gpu_batch,
    strip_supervision_keys,
)
from rlinf.models.embodiment.dynamics3d.fk import (
    GoalConstraint,
    ee_local_delta_pose6d_to_boundary,
    ee_surface_from_pose_torch,
    online_tracked_fk,
    robotiq_2f85_aperture_torch,
    score_candidates_3d,
)
from rlinf.models.embodiment.dynamics3d.model import Stage1Config, Stage1Dynamics
from rlinf.models.embodiment.dynamics3d.ops import (
    apply_depth_degradation,
    upsample_trilinear_2x,
)
from rlinf.models.embodiment.dynamics3d.schema import (
    SEG_AGENT,
    SEG_IGNORE,
    ee_surface_from_pose,
)


def _tiny_cfg() -> Stage1Config:
    return Stage1Config(
        dim=48,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        readout_layers=2,
        window_size=16,
        max_fine_voxels=64,
        coarse_grid_size=8,
        coarse_base_channels=8,
        coarse_out_dim=16,
        horizon=8,
    )


def _synth_batch(bsz: int = 2, hor: int = 8, nq: int = 16, dev: str = "cpu") -> dict:
    g = torch.Generator(device=dev).manual_seed(0)
    b0 = torch.randn((bsz, 32, 3), device=dev, generator=g) * 0.05
    bf = (
        b0[:, None].expand(bsz, hor, 32, 3)
        + torch.randn((bsz, hor, 32, 3), device=dev, generator=g) * 0.02
    )
    n0 = F.normalize(torch.randn((bsz, 32, 3), device=dev, generator=g), dim=-1)
    nf = F.normalize(torch.randn((bsz, hor, 32, 3), device=dev, generator=g), dim=-1)
    qp = torch.randn((bsz, nq, 3), device=dev, generator=g) * 0.1
    return {
        "voxel_pos": torch.randn((bsz, 64, 3), device=dev, generator=g) * 0.15,
        "voxel_feat": torch.randn((bsz, 64, 11), device=dev, generator=g),
        "voxel_valid": torch.ones((bsz, 64), device=dev, dtype=torch.bool),
        "coarse_grid": torch.rand((bsz, 5, 8, 8, 8), device=dev, generator=g),
        "query_pts": qp,
        "query_normals": F.normalize(
            torch.randn((bsz, nq, 3), device=dev, generator=g), dim=-1
        ),
        "query_valid": torch.ones((bsz, nq), device=dev, dtype=torch.bool),
        "query_pts_future": qp[:, :, None, :]
        + torch.randn((bsz, nq, hor, 3), device=dev, generator=g) * 0.02,
        "query_valid_future": torch.ones((bsz, nq, hor), device=dev, dtype=torch.bool),
        "query_obj_id": torch.ones((bsz, nq), device=dev, dtype=torch.long),
        "query_link_id": torch.ones((bsz, nq), device=dev, dtype=torch.long),
        "ee_pts_obs": b0,
        "ee_normals_obs": n0,
        "ee_radii_obs": torch.full((bsz, 32), 0.01, device=dev),
        "ee_valid_obs": torch.ones((bsz, 32), device=dev, dtype=torch.bool),
        "ee_pts_obs_future": bf,
        "ee_normals_obs_future": nf,
        "ee_radii_obs_future": torch.full((bsz, hor, 32), 0.01, device=dev),
        "ee_valid_obs_future": torch.ones((bsz, hor, 32), device=dev, dtype=torch.bool),
        "dt_s": torch.full((bsz,), 0.066, device=dev),
    }


def test_atomic_free_trilinear_2x_exact_parity() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16, 12, 12, 12, requires_grad=True)
    y_ref = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
    y_fast = upsample_trilinear_2x(x)
    assert (y_fast - y_ref).abs().max().item() < 1e-6
    g_ref = torch.autograd.grad(y_ref.pow(2).sum(), x, retain_graph=True)[0]
    g_fast = torch.autograd.grad(y_fast.pow(2).sum(), x)[0]
    torch.testing.assert_close(g_fast, g_ref, atol=2e-5, rtol=1e-5)


def test_variable_horizon_and_strict_causality() -> None:
    model = Stage1Dynamics(_tiny_cfg()).eval()
    for hor in (1, 4, 8, 12):
        b = _synth_batch(bsz=2, hor=hor)
        out = model(b, apply_bnd_noise=False)
        assert out["pred_disp"].shape == (2, 16, hor, 3)

    # Strict causality: corrupting B_{h..H-1} must change pred_disp[:, :, :h] by EXACTLY 0.0.
    b = _synth_batch(bsz=2, hor=8)
    with torch.no_grad():
        base = model(b, apply_bnd_noise=False)["pred_disp"]
        for cut in (1, 3, 6):
            b_pert = dict(b)
            bf = b["ee_pts_obs_future"].clone()
            bf[:, cut:] += 5.0
            b_pert["ee_pts_obs_future"] = bf
            pert = model(b_pert, apply_bnd_noise=False)["pred_disp"]
            assert (pert[:, :, :cut] - base[:, :, :cut]).abs().max().item() == 0.0
            assert (pert[:, :, cut:] - base[:, :, cut:]).abs().max().item() > 1e-5


def test_coherent_se3_noise_preserves_contact_spacing() -> None:
    model = Stage1Dynamics(_tiny_cfg()).train()
    p_np, n_np, _ = ee_surface_from_pose(
        np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), 0.04
    )
    p = torch.from_numpy(p_np)[None, None].expand(4, 8, 32, 3).clone()
    n = torch.from_numpy(n_np)[None, None].expand(4, 8, 32, 3).clone()
    v = torch.ones((4, 8, 32), dtype=torch.bool)
    p_jit, _ = model.perturb_boundary(
        p, n, v, generator=torch.Generator().manual_seed(7)
    )
    # Inter-finger spacing preserved to < 1.5 mm while centroid actually moves!
    sep0 = (p[:, :, 8:20].mean(dim=2) - p[:, :, 20:32].mean(dim=2)).norm(dim=-1)
    sep1 = (p_jit[:, :, 8:20].mean(dim=2) - p_jit[:, :, 20:32].mean(dim=2)).norm(dim=-1)
    assert (sep1 - sep0).abs().max().item() < 0.0015
    assert (p_jit.mean(dim=2) - p.mean(dim=2)).norm(dim=-1).mean().item() > 0.0005


def test_loss_and_paired_cf_gradients_and_candidates() -> None:
    model = Stage1Dynamics(_tiny_cfg()).train()
    ba = _synth_batch(bsz=2, hor=6)
    bb = _synth_batch(bsz=2, hor=6)
    bb["query_pts"], bb["query_valid"], bb["query_obj_id"] = (
        ba["query_pts"],
        ba["query_valid"],
        ba["query_obj_id"],
    )
    losses, _ = model.compute_loss(ba)
    cf = model.compute_paired_cf_loss(ba, bb)
    (losses["loss"] + cf["loss"]).backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.decoder.parameters()
    )

    model.eval()
    with torch.no_grad():
        sm = model.encode_scene(ba)
        c_p = ba["ee_pts_obs_future"][:, None].expand(2, 4, 6, 32, 3)
        c_n = ba["ee_normals_obs_future"][:, None].expand(2, 4, 6, 32, 3)
        c_r = ba["ee_radii_obs_future"][:, None].expand(2, 4, 6, 32)
        c_v = ba["ee_valid_obs_future"][:, None].expand(2, 4, 6, 32)
        cand = model.evaluate_candidates(sm, ba, c_p, c_n, c_r, c_v)
        assert cand["pred_disp"].shape == (2, 4, 16, 6, 3)


def test_fk_parity_online_tracked_fk_and_goal_energy() -> None:
    pos = np.array([0.4, -0.1, 0.25], dtype=np.float64)
    q = np.array([0.9238795, 0.0, 0.3826834, 0.0], dtype=np.float64)
    p_ref, n_ref, r_ref = ee_surface_from_pose(pos, q, 0.052)
    rot_t = torch.from_numpy(
        np.array(
            [
                [0.7071068, 0.0, 0.7071068],
                [0.0, 1.0, 0.0],
                [-0.7071068, 0.0, 0.7071068],
            ],
            dtype=np.float32,
        )
    )
    p_t, n_t, r_t = ee_surface_from_pose_torch(
        torch.from_numpy(pos.astype(np.float32)), rot_t, 0.052
    )
    assert (p_t.numpy() - p_ref).max() < 1e-5
    assert (n_t.numpy() - n_ref).max() < 1e-5
    assert (r_t.numpy() - r_ref).max() < 1e-5

    ap, zp = robotiq_2f85_aperture_torch(torch.tensor(0.5))
    assert (
        abs(
            float(ap)
            - 2.0 * (0.0054058 + 0.0376 * np.cos(0.425) - 0.043 * np.sin(0.425))
        )
        < 1e-5
    )
    assert np.isfinite(float(zp))

    # Differentiable variable-horizon FK rollout (H=8, batched + unbatched).
    act = torch.zeros((2, 8, 10), requires_grad=True)
    pts, _, _ = ee_local_delta_pose6d_to_boundary(
        torch.zeros(2, 3), torch.eye(3).expand(2, 3, 3), torch.full((2,), 0.04), act
    )
    assert pts.shape == (2, 8, 32, 3)
    pts.sum().backward()
    assert act.grad is not None and torch.isfinite(act.grad).all()
    pts_u, _, _ = ee_local_delta_pose6d_to_boundary(
        torch.zeros(3), torch.eye(3), 0.04, torch.zeros((8, 10))
    )
    assert pts_u.shape == (8, 32, 3)

    # OnlineTrackedFK reduces lag on synthetic 1st-order lagged trajectory.
    hist_cmd = (
        torch.linspace(0.0, 0.09, 4)[None, :, None, None].expand(1, 4, 32, 3).clone()
    )
    hist_obs = hist_cmd * 0.5
    fut_cmd = (
        torch.linspace(0.12, 0.24, 6)[None, :, None, None].expand(1, 6, 32, 3).clone()
    )
    tr = online_tracked_fk(hist_obs, hist_cmd, fut_cmd)
    assert tr.shape == (1, 6, 32, 3)
    assert (tr - fut_cmd).abs().mean().item() > 0.01

    # GoalConstraint scoring works for arbitrary H without obj_id.
    g = GoalConstraint(
        kind="move_to_target",
        anchor_world=torch.zeros(3),
        target_pos_world=torch.tensor([0.1, 0.0, 0.0]),
    )
    q0 = torch.zeros((1, 8, 3))
    qv = torch.ones((1, 8), dtype=torch.bool)
    disp = torch.zeros((1, 3, 8, 6, 3))
    disp[:, 1, :, -1, 0] = 0.09
    bf = torch.zeros((1, 3, 6, 32, 3))
    sc = score_candidates_3d(q0, qv, disp, bf, g)
    assert int(sc["best_idx"].item()) == 1


def test_morton3d_voxelize_radial_priority_keeps_contact_object() -> None:
    from rlinf.models.embodiment.dynamics3d.ops import morton3d_voxelize

    # Dense flat table saturating (-x,-y) Morton corner (>3000 unique 5mm cells) + small +x/+y cube near EE.
    xs = torch.linspace(-0.195, 0.195, 65)
    ys = torch.linspace(-0.195, 0.195, 65)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    table = torch.stack(
        (gx.reshape(-1), gy.reshape(-1), torch.zeros(gx.numel())), dim=-1
    )
    # 20 object surface points in +x/+y quadrant at z=0.03m, distance ~0.07m from EE center (0,0,0.04).
    ox = torch.linspace(0.04, 0.08, 5)
    oy = torch.linspace(0.04, 0.07, 4)
    oxg, oyg = torch.meshgrid(ox, oy, indexing="ij")
    obj = torch.stack(
        (oxg.reshape(-1), oyg.reshape(-1), torch.full((20,), 0.03)), dim=-1
    )
    pts = torch.cat((table, obj), dim=0).unsqueeze(0)
    nrms = torch.zeros_like(pts)
    nrms[..., 2] = 1.0
    valid = torch.ones((1, pts.shape[1]), dtype=torch.bool)
    fidx = torch.zeros((1, pts.shape[1]), dtype=torch.long)

    vp, vf, vv = morton3d_voxelize(
        pts, nrms, valid, fidx, z_center=torch.tensor([0.04]), max_voxels=1024
    )
    assert int(vv.sum().item()) == 1024
    kept = vp[0][vv[0]]
    # Every single +x/+y object point (radius <= 107mm) is retained (old Morton corner kept 0%).
    dmin = torch.cdist(obj, kept).amin(dim=-1)
    assert float((dmin < 0.010).float().mean().item()) == 1.0
    # Output is strictly deterministic across repeated calls.
    vp2, vf2, vv2 = morton3d_voxelize(
        pts, nrms, valid, fidx, z_center=torch.tensor([0.04]), max_voxels=1024
    )
    torch.testing.assert_close(vp, vp2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(vf, vf2, atol=0.0, rtol=0.0)
    assert torch.equal(vv, vv2)


@pytest.mark.parametrize(
    "ds_name,split",
    [
        ("stage1_v3_mujoco_25k", "train"),
        ("stage1_v3_dexycb_train_mv_clean", "train"),
        ("stage1_v3_sapien_eval", "val_sapien_physx5"),
    ],
)
def test_real_disk_dataset_and_anti_cheat(ds_name: str, split: str) -> None:
    root = Path("/mnt/public/daibo/pickup/datasets") / ds_name
    if not (root / "manifest.json").is_file():
        pytest.skip(f"Missing {root}")
    ds = Stage1Dataset(
        root,
        split,
        hist_len=4,
        horizon=8,
        stride_choices=(1, 2),
        training=True,
        max_episodes=2,
    )
    raw = collate_stage1([ds[0], ds[min(1, len(ds) - 1)]])
    gb = prepare_gpu_batch(
        raw,
        torch.device("cpu"),
        degradation_mode="train_mix",
        training=True,
        num_queries=32,
    )
    assert gb["query_pts_future"].shape == (2, 32, 8, 3)
    assert gb["ee_valid_obs_future"].shape == (2, 8, 32)
    clean = strip_supervision_keys(gb, keep_gt_boundary=False)
    for forbidden in (
        "query_pts_future",
        "query_prev_delta_world",
        "query_obj_id",
        "is_real_obs",
        "ee_pts_obs_future",
    ):
        assert forbidden not in clean


def _raw_synth_batch(bsz: int = 2, z_off: float = 0.10, is_real: bool = False) -> dict:
    h, w, l_len, hor = 32, 48, 4, 4
    depth = torch.full((bsz, l_len, 3, h, w), 10000, dtype=torch.int32)  # 1.0 m
    depth[:, :, 1:] = 0  # padded single view
    seg = torch.zeros((bsz, l_len, 3, h, w), dtype=torch.int64)
    seg[:, :, 0, 2:10, 2:10] = SEG_AGENT
    seg[:, :, 0, 10:20, 10:20] = 2
    seg[:, :, 0, 10:20, 20:30] = 3
    seg[:, :, 0, 20:30, 30:45] = SEG_IGNORE
    cam_k = torch.eye(3).view(1, 1, 3, 3).repeat(bsz, 3, 1, 1)
    cam_k[:, 0, 0, 0] = cam_k[:, 0, 1, 1] = 120.0
    cam_k[:, 0, 0, 2], cam_k[:, 0, 1, 2] = w / 2.0, h / 2.0
    c2w = torch.eye(4).view(1, 1, 1, 4, 4).repeat(bsz, l_len, 3, 1, 1)
    c2w[:, :, 0, 2, 3] = z_off - 1.0  # puts depth=1.0m at world z = z_off
    bp = torch.zeros((bsz, 3, 7))
    bp[..., 3] = 1.0
    ee = torch.zeros((bsz, l_len, 32, 3))
    ee[..., 2] = z_off
    eef = torch.zeros((bsz, hor, 32, 3))
    eef[..., 2] = z_off
    een = torch.zeros((bsz, l_len, 32, 3))
    een[..., 2] = 1.0
    eenf = torch.zeros((bsz, hor, 32, 3))
    eenf[..., 2] = 1.0
    return {
        "depth_0p1mm": depth,
        "seg_id": seg,
        "cam_K": cam_k,
        "cam2world": c2w,
        "body_poses_t": bp,
        "body_poses_prev": bp,
        "body_poses_fut": bp[:, None].repeat(1, hor, 1, 1),
        "body_valid": torch.ones((bsz, 3), dtype=torch.bool),
        "ee_pts_hist": ee,
        "ee_normals_hist": een,
        "ee_radii_hist": torch.full((bsz, l_len, 32), 0.01),
        "ee_valid_hist": torch.ones((bsz, l_len, 32), dtype=torch.bool),
        "ee_pts_cmd_hist": ee,
        "ee_pts_obs_future": eef,
        "ee_normals_obs_future": eenf,
        "ee_radii_obs_future": torch.full((bsz, hor, 32), 0.01),
        "ee_valid_obs_future": torch.ones((bsz, hor, 32), dtype=torch.bool),
        "ee_pts_cmd_future": eef,
        "ee_normals_cmd_future": eenf,
        "ee_radii_cmd_future": torch.full((bsz, hor, 32), 0.01),
        "ee_valid_cmd_future": torch.ones((bsz, hor, 32), dtype=torch.bool),
        "cond_mode": torch.full((bsz,), 2, dtype=torch.long),
        "dt_s": torch.full((bsz,), 0.066),
        "is_real_obs": torch.full((bsz,), is_real, dtype=torch.bool),
        "hidden_locked": torch.zeros((bsz,), dtype=torch.bool),
        "submode": ["synth"] * bsz,
    }


def test_zero_seg_id_ge2_leak_firewall() -> None:
    """Bit-exact firewall: mutating/zeroing seg_id in [2, 254] changes ALL model inputs by 0.0."""
    raw_orig = _raw_synth_batch(bsz=2)
    raw_zero = {**raw_orig, "seg_id": raw_orig["seg_id"].clone()}
    m_obj = (raw_zero["seg_id"] >= 2) & (raw_zero["seg_id"] != SEG_IGNORE)
    raw_zero["seg_id"][m_obj] = 0
    raw_rand = {**raw_orig, "seg_id": raw_orig["seg_id"].clone()}
    raw_rand["seg_id"][m_obj] = 42

    gb0 = prepare_gpu_batch(
        raw_orig, torch.device("cpu"), training=False, num_queries=64, rng_seed=7
    )
    gb1 = prepare_gpu_batch(
        raw_zero, torch.device("cpu"), training=False, num_queries=64, rng_seed=7
    )
    gb2 = prepare_gpu_batch(
        raw_rand, torch.device("cpu"), training=False, num_queries=64, rng_seed=7
    )
    for key in (
        "voxel_pos",
        "voxel_feat",
        "voxel_valid",
        "coarse_grid",
        "query_pts",
        "query_normals",
        "query_valid",
    ):
        assert torch.equal(gb0[key], gb1[key]), f"Leak in {key} vs zeroed seg>=2"
        assert torch.equal(gb0[key], gb2[key]), f"Leak in {key} vs mutated seg>=2"
    # Verify near + global query sampling draws 100% unique pixels (zero overlap).
    for bi in range(2):
        uniq = torch.unique(gb0["query_pts"][bi], dim=0)
        assert uniq.shape[0] == 64


def test_seg_ignore_excluded_and_negative_z_preserved() -> None:
    raw = _raw_synth_batch(bsz=1, z_off=-0.16)
    # Mark every non-IGNORE pixel invalid so only SEG_IGNORE pixels remain valid in depth.
    raw_ign = {**raw, "seg_id": torch.full_like(raw["seg_id"], SEG_IGNORE)}
    gb_ign = prepare_gpu_batch(
        raw_ign, torch.device("cpu"), training=False, num_queries=32, rng_seed=1
    )
    assert int(gb_ign["voxel_valid"].sum().item()) == 0
    assert int(gb_ign["query_valid"].sum().item()) == 0

    gb_neg = prepare_gpu_batch(
        raw, torch.device("cpu"), training=False, num_queries=32, rng_seed=1
    )
    assert int(gb_neg["voxel_valid"].sum().item()) > 0
    v_z = gb_neg["voxel_pos"][gb_neg["voxel_valid"]][:, 2]
    assert float(v_z.min().item()) < -0.10


def test_real_obs_skips_synthetic_d435_and_single_view_never_dropped() -> None:
    d = torch.zeros((8, 4, 3, 30, 40), dtype=torch.float32)
    d[:, :, 0] = 1.0  # single populated view + 2 zero-padded views
    is_real = torch.tensor([True, True, True, True, False, False, False, False])
    out = apply_depth_degradation(
        d,
        "train_mix",
        generator=torch.Generator().manual_seed(123),
        skip_sensor_noise=is_real,
    )
    # Real observations never receive synthetic D435 noise/holes.
    assert torch.equal(out[:4], d[:4])
    # Single-view padded sim samples never drop their only populated view (view 0).
    assert (out[4:, :, 0] > 0.05).any(dim=(1, 2, 3)).all()
    # Multi-view (0, 2, 3 populated views) and d435 mode never drop all populated views.
    d_mv = torch.zeros((6, 4, 3, 60, 80), dtype=torch.float32)
    d_mv[1:3, :, :2] = 1.0  # 2 views
    d_mv[3:, :, :3] = 1.0  # 3 views
    out_mv = apply_depth_degradation(
        d_mv, "train_mix", generator=torch.Generator().manual_seed(9)
    )
    assert torch.equal(out_mv[0], d_mv[0])
    assert (out_mv[1:] > 0.05).any(dim=(1, 2, 3, 4)).all()
    out_d435 = apply_depth_degradation(
        d_mv[3:], "d435", generator=torch.Generator().manual_seed(9)
    )
    assert (out_d435 > 0.05).any(dim=(1, 3, 4)).all()


def test_paired_cf_filters_hidden_physics_and_exact_ep_windows() -> None:
    cf_root = Path("/mnt/public/daibo/pickup/datasets/stage1_v31_mujoco_cf_4k")
    if (cf_root / "manifest.json").is_file():
        ds_tr = PairedCFDataset(cf_root, "train", training=True)
        ds_all = PairedCFDataset(cf_root, "train", training=False, action_only=False)
        assert len(ds_tr) == 1400
        assert len(ds_all) == 2000
    dex_root = Path("/mnt/public/daibo/pickup/datasets/stage1_v3_dexycb_train_mv_clean")
    if (dex_root / "manifest.json").is_file():
        ds_dex = Stage1Dataset(dex_root, "train", hist_len=4, horizon=8, training=False)
        expected = int(np.maximum(0, ds_dex.ep_t_lens - (3 + 8 + 1) + 1).sum())
        assert len(ds_dex) == expected
        assert int(ds_dex.ep_t_lens.min()) < int(ds_dex.ep_t_lens.max())


def test_multi_source_sampler_disjoint_ddp_ranks() -> None:
    from rlinf.models.embodiment.dynamics3d.data import MultiSourceSampler

    s0 = list(
        MultiSourceSampler(
            1000, 200, batch_size=8, real_ratio=0.25, rank=0, world_size=4, seed=42
        )
    )
    s1 = list(
        MultiSourceSampler(
            1000, 200, batch_size=8, real_ratio=0.25, rank=1, world_size=4, seed=42
        )
    )
    assert {i for i in s0 if i < 1000}.isdisjoint({i for i in s1 if i < 1000})


def test_real_disk_paired_cf_dataset() -> None:
    root = Path("/mnt/public/daibo/pickup/datasets/stage1_v31_mujoco_cf_4k")
    if not (root / "manifest.json").is_file():
        pytest.skip(f"Missing {root}")
    ds = PairedCFDataset(
        root,
        "train",
        hist_len=4,
        horizon=8,
        stride_choices=(1,),
        training=True,
        max_pairs=4,
    )
    raw = collate_stage1([ds[0], ds[1]])
    gb = prepare_gpu_batch(
        raw,
        torch.device("cpu"),
        degradation_mode="clean",
        training=True,
        num_queries=32,
    )
    assert "branch_b" in gb and gb["branch_b"]["query_pts_future"].shape == (
        2,
        32,
        8,
        3,
    )
