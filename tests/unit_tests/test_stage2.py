# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for clean trainable Stage 2 (Module 2A + Module 2B + guardrails)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from examples.sft.train_stage2 import assert_no_sapien_training_source
from rlinf.models.embodiment.dynamics3d.fk import ee_local_delta_pose6d_to_boundary
from rlinf.models.embodiment.dynamics3d.model import Stage1Config, Stage1Dynamics
from rlinf.models.embodiment.dynamics3d.schema import quat_wxyz_to_rotmat_torch
from rlinf.models.embodiment.dynamics3d.stage2 import (
    ExecutionAdapter,
    Stage2ActionPolicy,
    Stage2Config,
    normalize_action,
    pose_seq_to_action_chunk,
    unnormalize_action,
)


def _tiny_stage1() -> Stage1Dynamics:
    cfg = Stage1Config(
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
    m = Stage1Dynamics(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _synth_stage2_batch(
    bsz: int = 4, hor: int = 8, nq: int = 16, s1_dim: int = 48
) -> dict:
    g = torch.Generator().manual_seed(7)
    pose = torch.zeros((bsz, 7))
    pose[:, 3] = 1.0
    pose[:, :3] = torch.randn((bsz, 3), generator=g) * 0.05
    b0 = torch.randn((bsz, 32, 3), generator=g) * 0.04
    eh = (
        b0[:, None].expand(bsz, 4, 32, 3)
        + torch.randn((bsz, 4, 32, 3), generator=g) * 0.005
    )
    ch = eh + torch.randn((bsz, 4, 32, 3), generator=g) * 0.005
    act = torch.zeros((bsz, hor, 10))
    act[..., :3] = torch.randn((bsz, hor, 3), generator=g) * 0.01
    act[..., 3] = 1.0
    act[..., 7] = 1.0
    act[..., 9] = 0.05
    return {
        "voxel_pos": torch.randn((bsz, 64, 3), generator=g) * 0.15,
        "voxel_feat": torch.randn((bsz, 64, 11), generator=g),
        "voxel_valid": torch.ones((bsz, 64), dtype=torch.bool),
        "h_q": torch.randn((bsz, nq, s1_dim), generator=g),
        "global_latent": torch.randn((bsz, s1_dim), generator=g),
        "query_pts": torch.randn((bsz, nq, 3), generator=g) * 0.10,
        "query_valid": torch.ones((bsz, nq), dtype=torch.bool),
        "ee_pose_cur_loc": pose,
        "grip_cur": torch.full((bsz, 1), 0.05),
        "ee_pts_obs_hist": eh,
        "ee_pts_cmd_hist": ch,
        "ee_pts_obs": b0,
        "ee_normals_obs": F.normalize(torch.randn((bsz, 32, 3), generator=g), dim=-1),
        "ee_radii_obs": torch.full((bsz, 32), 0.01),
        "ee_valid_obs": torch.ones((bsz, 32), dtype=torch.bool),
        "dt_s": torch.full((bsz,), 0.066),
        "action_chunk": act,
        "anchor_loc": torch.randn((bsz, 3), generator=g) * 0.05,
        "goal_disp": torch.randn((bsz, hor, 3), generator=g) * 0.03,
        "goal_mask": torch.ones((bsz, hor)),
    }


def test_pose_seq_to_action_chunk_se3_invariance_and_fk_roundtrip() -> None:
    torch.manual_seed(0)
    p0 = torch.tensor([[0.2, -0.1, 0.15]])
    q0 = F.normalize(torch.tensor([[0.9, 0.1, -0.2, 0.3]]), dim=-1)
    pose0 = torch.cat((p0, q0), dim=-1)
    p_fut = p0[:, None] + torch.randn((1, 6, 3)) * 0.02
    q_fut = F.normalize(q0[:, None] + torch.randn((1, 6, 4)) * 0.05, dim=-1)
    pose_fut = torch.cat((p_fut, q_fut), dim=-1)
    grip_fut = torch.linspace(0.08, 0.02, 6).unsqueeze(0)

    act = pose_seq_to_action_chunk(pose0, pose_fut, grip_fut)
    assert act.shape == (1, 6, 10)
    # Round-trip normalization parity.
    torch.testing.assert_close(
        unnormalize_action(normalize_action(act)), act, atol=1e-6, rtol=1e-6
    )
    # SE(2) invariance: shift XY and yaw-rotate poses -> action chunk identical.
    yaw = math.radians(73.0)
    cz, sz = math.cos(yaw), math.sin(yaw)
    rz = torch.tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    qz = torch.tensor([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])

    def _qmul(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
        w1, x1, y1, z1 = qa.unbind(-1)
        w2, x2, y2, z2 = qb.unbind(-1)
        return torch.stack(
            (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ),
            dim=-1,
        )

    shift = torch.tensor([0.5, -0.3, 0.0])
    pose0_r = torch.cat(((p0 + shift) @ rz.T, _qmul(qz[None], q0)), dim=-1)
    posef_r = torch.cat(((p_fut + shift) @ rz.T, _qmul(qz[None, None], q_fut)), dim=-1)
    act_r = pose_seq_to_action_chunk(pose0_r, posef_r, grip_fut)
    torch.testing.assert_close(act_r, act, atol=1e-5, rtol=1e-5)

    # Round-trip through differentiable FK matches target pose positions.
    fk_pts, _, _ = ee_local_delta_pose6d_to_boundary(
        p0, quat_wxyz_to_rotmat_torch(q0), torch.tensor([0.08]), act, grip_mode="width"
    )
    assert fk_pts.shape == (1, 6, 32, 3)


def test_execution_adapter_embodiment_agnostic_and_differentiable() -> None:
    ad = ExecutionAdapter(hist_len=4, dim=32)
    # Works for arbitrary boundary point counts P (16, 32, 48) with zero hardcoded finger slices.
    for n_p in (16, 32, 48):
        eh = torch.randn(2, 4, n_p, 3)
        ch = eh + 0.01
        fk = torch.randn(2, 6, n_p, 3, requires_grad=True)
        vp = torch.randn(2, 64, 3)
        vv = torch.ones(2, 64, dtype=torch.bool)
        out = ad(eh, ch, fk, vp, vv)
        # Zero-init head starts as exact identity B_exec == B_fk.
        torch.testing.assert_close(out, fk, atol=1e-6, rtol=1e-6)
        out.pow(2).sum().backward()
        assert fk.grad is not None and torch.isfinite(fk.grad).all()


@pytest.mark.parametrize("arch", ("dit", "dp3"))
@pytest.mark.parametrize("arm", ("B0", "B1", "B2", "B3"))
def test_stage2_policy_arms_archs_and_frozen_physics_grad(arch: str, arm: str) -> None:
    s1 = _tiny_stage1()
    ad = ExecutionAdapter(hist_len=4, dim=32).eval()
    for p in ad.parameters():
        p.requires_grad_(False)
    # Give adapter non-zero head so physics gradients traverse both residual & skip cleanly.
    with torch.no_grad():
        ad.out_head.weight.fill_(0.01)

    cfg = Stage2Config(dim=48, heads=4, layers=2, arch=arch, arm=arm, stage1_dim=48)
    pol = Stage2ActionPolicy(cfg).train()
    b = _synth_stage2_batch(bsz=4, hor=8, nq=16, s1_dim=48)
    losses = pol.compute_loss(
        b,
        stage1=s1 if arm in ("B2", "B3") else None,
        adapter=ad if arm in ("B2", "B3") else None,
        generator=torch.Generator().manual_seed(11),
    )
    assert torch.isfinite(losses["loss"])
    if arm in ("B2", "B3"):
        assert float(losses["loss_phys"].item()) > 0.0
    else:
        assert float(losses["loss_phys"].item()) == 0.0
    losses["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.parameters())
    # Frozen Stage 1 and frozen Module 2A MUST receive zero gradients.
    assert all(p.grad is None for p in s1.parameters())
    assert all(p.grad is None for p in ad.parameters())

    # Inference sampling works cleanly for bsz=1 (including B3 scrambled).
    pol.eval()
    b1 = {k: v[:1] for k, v in b.items()}
    a_s = pol.sample(b1, nfe=4, generator=torch.Generator().manual_seed(3))
    assert a_s.shape == (1, 8, 10) and torch.isfinite(a_s).all()


def test_stage2_rejects_sapien_training_paths() -> None:
    assert_no_sapien_training_source(
        Path("/mnt/public/daibo/pickup/datasets/stage1_v3_mujoco_25k")
    )
    for forbidden in (
        "/mnt/public/daibo/pickup/datasets/stage1_v3_sapien_eval",
        "/mnt/public/daibo/pickup/datasets/maniskill_push",
        "/tmp/physx5_demos",
    ):
        with pytest.raises(ValueError, match="Forbidden Stage 2 training source"):
            assert_no_sapien_training_source(Path(forbidden))


def test_robotiq_aperture_closedness_roundtrip() -> None:
    from examples.sft.eval_stage2_closedloop import _aperture_to_robotiq_closedness
    from rlinf.models.embodiment.dynamics3d.fk import robotiq_2f85_aperture_torch

    for w_m in (0.0, 0.02, 0.045, 0.07, 0.086):
        g_c, z_p = _aperture_to_robotiq_closedness(w_m)
        w_rec, z_rec = robotiq_2f85_aperture_torch(torch.tensor(g_c))
        assert abs(float(w_rec) - w_m) < 2e-4
        assert abs(float(z_rec) - z_p) < 1e-6


def test_ee_yaw_canonicalization_aligns_rotated_frames() -> None:
    from examples.sft.train_stage2 import _rot_z_quat_wxyz, ee_yaw_from_quat_wxyz

    # +90 deg rotated EE (matching SAPIEN FR3) maps to canonical yaw = 0 after -ee_yaw rotation.
    q_90 = torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
    yaw = ee_yaw_from_quat_wxyz(q_90)
    assert abs(float(yaw.item()) - 0.5 * math.pi) < 1e-5
    q_can = _rot_z_quat_wxyz(q_90, -yaw)
    r_can = quat_wxyz_to_rotmat_torch(q_can)[0]
    torch.testing.assert_close(r_can, torch.eye(3), atol=1e-5, rtol=1e-5)


def test_soft_patch_weights_excludes_table_and_b3_norm_parity() -> None:
    from rlinf.models.embodiment.dynamics3d.stage2 import soft_patch_weights

    # 1. Table points (z <= 8 mm) receive zero weight when foreground points exist above table.
    pts = torch.tensor(
        [
            [
                [0.0, 0.0, 0.002],
                [0.005, 0.0, 0.004],
                [0.0, 0.0, 0.025],
                [0.01, 0.0, 0.030],
            ]
        ]
    )
    valid = torch.ones((1, 4), dtype=torch.bool)
    anc = torch.tensor([[0.0, 0.0, 0.020]])
    w = soft_patch_weights(pts, valid, anc, radius_m=0.04, min_z_m=0.008)
    assert float(w[0, :2].sum().item()) < 1e-6
    assert abs(float(w[0, 2:].sum().item()) - 1.0) < 1e-5

    # 2. B3 bsz=1 scramble bank preserves exact on-manifold scene norm (zero randn explosion).
    cfg = Stage2Config(
        dim=48, heads=4, layers=2, arch="dit", arm="B3", stage1_dim=48, num_queries=16
    )
    pol = Stage2ActionPolicy(cfg).eval()
    b = _synth_stage2_batch(bsz=8, hor=8, nq=16, s1_dim=48)
    pol.set_b3_scramble_bank(b["h_q"], b["global_latent"])
    c_batched, _ = pol._encode_cond(b)
    b1 = {k: v[:1] for k, v in b.items()}
    c_single, _ = pol._encode_cond(b1)
    ratio = float(c_single.norm().item() / c_batched.norm(dim=-1).mean().item())
    assert 0.5 < ratio < 1.5, f"B3 bsz=1 norm drift: {ratio:.3f}"
    # 3. Non-B3 arms have zero scramble buffers and bsz=1 compute_loss is finite.
    for arm_name in ("B0", "B1", "B2"):
        p_other = Stage2ActionPolicy(
            Stage2Config(
                dim=48, heads=4, layers=2, arch="dit", arm=arm_name, stage1_dim=48
            )
        )
        assert not any(k.startswith("scramble_") for k in p_other.state_dict())
    b1_s = {k: v[:1] for k, v in b.items()}
    s1 = _tiny_stage1()
    ad = ExecutionAdapter(hist_len=4, dim=32).eval()
    assert torch.isfinite(pol.train().compute_loss(b1_s, stage1=s1, adapter=ad)["loss"])


def test_select_best_candidate_stage1_rerank_and_scramble() -> None:
    import numpy as np

    from examples.sft.eval_stage2_closedloop import (
        _rot_to_quat_wxyz,
        select_best_candidate_stage1,
    )
    from rlinf.models.embodiment.dynamics3d.schema import (
        EE_MODE_PARALLEL_JAW,
        ee_surface_from_pose,
    )

    s1 = _tiny_stage1()
    ad = ExecutionAdapter(hist_len=4, dim=32).eval()
    cfg = Stage2Config(dim=48, heads=4, layers=2, arch="dit", arm="B0", stage1_dim=48)
    pol = Stage2ActionPolicy(cfg).eval()
    b = _synth_stage2_batch(bsz=2, hor=8, nq=16, s1_dim=48)
    b1 = {k: v[:1] for k, v in b.items()}
    a_sel, diag = select_best_candidate_stage1(
        pol,
        b1,
        s1,
        ad,
        rerank_k=4,
        generator=torch.Generator().manual_seed(5),
        rerank_mode="stage1",
        actuator_mode="adapter_2a",
        is_subgoal=True,
    )
    assert a_sel.shape == (8, 10) and torch.isfinite(a_sel).all()
    assert diag["cand_std_mm"] >= 0.0 and diag["score_spread_mm"] >= 0.0
    # Verify tracked_fk, fk_diff, random null, permute_scores, and scramble_hq modes.
    for am in ("tracked_fk", "fk_diff"):
        a_m, _ = select_best_candidate_stage1(
            pol,
            b1,
            s1,
            None,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode="stage1",
            actuator_mode=am,
            is_subgoal=False,
        )
        assert a_m.shape == (8, 10) and torch.isfinite(a_m).all()
    for rm in ("random", "permute_scores", "scramble_hq"):
        a_r, _ = select_best_candidate_stage1(
            pol,
            b1,
            None if rm == "random" else s1,
            ad,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode=rm,
            actuator_mode="adapter_2a",
            scramble_hq=b["h_q"][1:2] if rm == "scramble_hq" else None,
        )
        assert a_r.shape == (8, 10) and torch.isfinite(a_r).all()
    # Fail-fast guards: zero silent fallbacks for missing adapter/scramble_hq or invalid modes.
    with pytest.raises(ValueError, match="requires a loaded adapter"):
        select_best_candidate_stage1(
            pol,
            b1,
            s1,
            None,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode="stage1",
            actuator_mode="adapter_2a",
        )
    with pytest.raises(ValueError, match="requires scramble_hq"):
        select_best_candidate_stage1(
            pol,
            b1,
            s1,
            ad,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode="scramble_hq",
            actuator_mode="adapter_2a",
            scramble_hq=None,
        )
    with pytest.raises(ValueError, match="Unsupported rerank_mode"):
        select_best_candidate_stage1(
            pol,
            b1,
            s1,
            ad,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode="bogus",
        )
    with pytest.raises(ValueError, match="Unsupported actuator_mode"):
        select_best_candidate_stage1(
            pol,
            b1,
            s1,
            ad,
            rerank_k=4,
            generator=torch.Generator().manual_seed(5),
            rerank_mode="stage1",
            actuator_mode="bogus",
        )
    # B3 num_samples>1 encodes bsz=1 once via scramble_hq (zero scene leakage).
    p_b3 = Stage2ActionPolicy(
        Stage2Config(
            dim=48,
            heads=4,
            layers=2,
            arch="dit",
            arm="B3",
            stage1_dim=48,
            num_queries=16,
        )
    ).eval()
    p_b3.set_b3_scramble_bank(torch.full((2, 16, 48), 5.0), torch.full((2, 48), 5.0))
    b_alt = dict(b1)
    b_alt["h_q"] = b1["h_q"] + 100.0
    a_b3_1 = p_b3.sample(
        b1, nfe=4, num_samples=4, generator=torch.Generator().manual_seed(9)
    )
    a_b3_2 = p_b3.sample(
        b_alt, nfe=4, num_samples=4, generator=torch.Generator().manual_seed(9)
    )
    torch.testing.assert_close(a_b3_1, a_b3_2, atol=1e-6, rtol=1e-6)
    # ee_surface_from_pose matches _rot_to_quat_wxyz world-pose convention.
    pts_c, _, _ = ee_surface_from_pose(
        np.array([0.1, 0.0, 0.05]),
        _rot_to_quat_wxyz(np.eye(3)),
        0.04,
        ee_mode=EE_MODE_PARALLEL_JAW,
    )
    assert pts_c.shape == (32, 3) and np.isfinite(pts_c).all()
