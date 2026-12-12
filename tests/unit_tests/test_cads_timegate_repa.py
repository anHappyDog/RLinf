# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CADS-V, VLM flow-time gradient gate (TimeGate), and REPA-H12."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.flash_attention import (
    prepare_packed_prefix_attention,
)
from rlinf.models.embodiment.openpi.vl_consistency import (
    build_prefix_kv_grad_scale,
    build_prefix_v_cads_gamma,
    build_vl_consistency_config,
    compute_external_repa_loss,
)


def _tiny_gemma() -> gemma.Module:
    cfg_p = gemma.Config(
        width=16,
        depth=2,
        mlp_dim=32,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
    )
    cfg_s = gemma.Config(
        width=12,
        depth=2,
        mlp_dim=24,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
    )
    return gemma.Module(
        [cfg_p, cfg_s],
        embed_dtype="float32",
        adarms=[False, False],
        use_gradient_checkpointing=False,
    )


def _dense_attn_inputs(
    batch: int, prefix_len: int, suffix_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    total = prefix_len + suffix_len
    positions = torch.arange(total).unsqueeze(0).expand(batch, -1)
    mask = torch.zeros((batch, total, total), dtype=torch.bool)
    mask[:, :prefix_len, :prefix_len] = True
    mask[:, prefix_len:, :] = True
    return positions, mask


def test_config_validation_cads_timegate_repa() -> None:
    cfg = build_vl_consistency_config(
        OmegaConf.create(
            {
                "cads_v_max_gamma": 0.15,
                "cads_tau": 0.3,
                "vlm_time_gate_floor": 0.15,
                "vlm_time_gate_power": 2.0,
                "repa_layer": 12,
                "repa_weight": 0.2,
            }
        ),
        default_base_ckpt_path="/tmp/base",
    )
    assert cfg.cads_enabled and cfg.time_gate_enabled and cfg.repa_enabled
    assert cfg.enabled
    assert cfg.base_v_anchor_ckpt_path == "/tmp/base"

    with pytest.raises(ValueError, match="cads_v_max_gamma"):
        build_vl_consistency_config(OmegaConf.create({"cads_v_max_gamma": 1.0}))
    with pytest.raises(ValueError, match="vlm_time_gate_floor"):
        build_vl_consistency_config(OmegaConf.create({"vlm_time_gate_floor": 1.2}))
    with pytest.raises(ValueError, match="repa_layer"):
        build_vl_consistency_config(OmegaConf.create({"repa_weight": 0.2}))
    with pytest.raises(ValueError, match="must match"):
        build_vl_consistency_config(
            OmegaConf.create(
                {
                    "geom_anchor_weight": 0.05,
                    "geom_anchor_layer": 10,
                    "repa_weight": 0.2,
                    "repa_layer": 12,
                }
            )
        )


def test_time_gate_exact_forward_and_per_sample_gradient_direction() -> None:
    torch.manual_seed(0)
    mod = _tiny_gemma()
    mod.train()
    batch, prefix_len, suffix_len = 2, 6, 3
    p_tok = torch.randn(batch, prefix_len, 16)
    s_tok = torch.randn(batch, suffix_len, 12)
    positions, mask = _dense_attn_inputs(batch, prefix_len, suffix_len)
    target_w = torch.randn(batch, suffix_len, 12)

    # Reference ungated forward & per-sample gradients.
    def _run(sample_idx: int | None, gate: torch.Tensor | None):
        mod.zero_grad(set_to_none=True)
        out, _ = mod(
            [p_tok, s_tok],
            positions=positions,
            mask=mask,
            return_prefix=False,
            prefix_kv_grad_scale=gate,
        )
        assert out[1] is not None
        if sample_idx is None:
            loss = (out[1] * target_w).sum()
        else:
            loss = (out[1][sample_idx] * target_w[sample_idx]).sum()
        loss.backward()
        vlm_g = mod.layers[0].attn.v_proj[0].weight.grad.detach().clone()
        ae_g = mod.layers[0].attn.q_proj[1].weight.grad.detach().clone()
        return out[1].detach().clone(), vlm_g, ae_g

    out_ref, vlm_ref_all, ae_ref_all = _run(None, None)
    _, vlm_ref_0, _ = _run(0, None)
    _, vlm_ref_1, _ = _run(1, None)

    time = torch.tensor([0.0, 1.0])
    gate, mean_g = build_prefix_kv_grad_scale(
        time, prefix_length=prefix_len, floor=0.15, power=2.0
    )
    assert torch.isclose(mean_g, torch.tensor(0.575), atol=1e-6)

    out_gated, vlm_gated, ae_gated = _run(None, gate)
    # Forward output and Action Expert gradients must be unchanged.
    assert torch.allclose(out_gated, out_ref, atol=1e-6)
    assert torch.allclose(ae_gated, ae_ref_all, atol=1e-6)
    # VLM gradient must equal 0.15 * grad(sample 0) + 1.0 * grad(sample 1) and
    # genuinely rotate the batch gradient direction (not a uniform scalar).
    expected_vlm = 0.15 * vlm_ref_0 + 1.0 * vlm_ref_1
    assert torch.allclose(vlm_gated, expected_vlm, atol=1e-6, rtol=1e-5)
    cos_dir = torch.nn.functional.cosine_similarity(
        vlm_gated.reshape(1, -1), vlm_ref_all.reshape(1, -1)
    ).item()
    assert cos_dir < 0.95, f"Expected rotated gradient direction, got cos={cos_dir}"


def test_cads_v_restricts_to_external_high_t_and_preserves_prefix_hidden() -> None:
    torch.manual_seed(1)
    mod = _tiny_gemma()
    mod.train()
    batch, prefix_len, suffix_len = 2, 8, 3
    # Tokens [0:4] external, [4:6] wrist, [6:8] prompt/state.
    image_slices = {
        "base_0_rgb": slice(0, 4),
        "left_wrist_0_rgb": slice(4, 6),
    }
    p_tok = torch.randn(batch, prefix_len, 16)
    s_tok = torch.randn(batch, suffix_len, 12)
    positions, mask = _dense_attn_inputs(batch, prefix_len, suffix_len)

    # Sample 0 has t=0.2 <= tau=0.3 (gamma=0), sample 1 has t=1.0 (gamma=0.2).
    time = torch.tensor([0.2, 1.0])
    gamma, mean_gamma = build_prefix_v_cads_gamma(
        time,
        image_slices,
        prefix_length=prefix_len,
        max_gamma=0.2,
        tau=0.3,
    )
    assert gamma is not None
    assert torch.isclose(mean_gamma, torch.tensor(0.1), atol=1e-6)
    assert (gamma[0] == 0.0).all()
    assert torch.allclose(gamma[1, 0:4], torch.full((4, 1, 1), 0.2))
    assert (gamma[1, 4:] == 0.0).all()

    out_clean, _, h_clean = mod(
        [p_tok, s_tok],
        positions=positions,
        mask=mask,
        return_prefix=False,
        return_prefix_hidden_layer=0,
    )
    out_noisy, _, h_noisy = mod(
        [p_tok, s_tok],
        positions=positions,
        mask=mask,
        return_prefix=False,
        return_prefix_hidden_layer=0,
        prefix_v_cads_gamma=gamma,
    )
    # Prefix self-attention hidden state must be bit-for-bit identical (no leak).
    assert torch.equal(h_clean, h_noisy)
    # Sample 0 (t <= tau) suffix output must be identical; sample 1 must differ.
    assert torch.allclose(out_noisy[1][0], out_clean[1][0], atol=1e-6)
    assert not torch.allclose(out_noisy[1][1], out_clean[1][1], atol=1e-4)


def test_repa_linear_projector_identity_and_rotation_invariance() -> None:
    torch.manual_seed(2)
    batch, prefix_len, dim = 2, 10, 16
    image_slices = {
        "base_0_rgb": slice(0, 4),
        "left_wrist_0_rgb": slice(4, 8),
    }
    image_masks = {
        "base_0_rgb": torch.tensor([True, True]),
        "left_wrist_0_rgb": torch.tensor([True, True]),
    }
    base_h = torch.randn(batch, prefix_len, dim)
    proj = torch.nn.Linear(dim, dim, bias=False)
    torch.nn.init.eye_(proj.weight)

    # Exact parity at initialization when student == base.
    loss0, metrics0 = compute_external_repa_loss(
        base_h.clone().requires_grad_(True),
        base_h,
        proj,
        image_slices,
        image_masks,
        batch_size=batch,
    )
    assert loss0.item() < 1e-6
    assert metrics0["vl/repa_views"].item() == 2.0

    # Orthogonal rotation invariance when projector aligns rotated basis.
    q, _ = torch.linalg.qr(torch.randn(dim, dim))
    student_rot = (base_h @ q).requires_grad_(True)
    with torch.no_grad():
        proj.weight.copy_(q)  # pred = (base @ Q) @ Q^T = base
    loss_rot, _ = compute_external_repa_loss(
        student_rot,
        base_h,
        proj,
        image_slices,
        image_masks,
        batch_size=batch,
    )
    assert loss_rot.item() < 1e-5
    loss_rot.backward()
    assert student_rot.grad is not None and proj.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed FA")
def test_packed_allow_full_valid_and_cuda_timegate() -> None:
    device = torch.device("cuda")
    prefix_mask = torch.ones((2, 6), dtype=torch.bool, device=device)
    assert prepare_packed_prefix_attention(prefix_mask, suffix_len=3) is None
    meta = prepare_packed_prefix_attention(
        prefix_mask, suffix_len=3, allow_full_valid=True
    )
    assert meta is not None
    assert meta.flat_valid_indices.numel() == 12
    gate, _ = build_prefix_kv_grad_scale(
        torch.tensor([0.2, 0.8], device=device),
        prefix_length=6,
        floor=0.15,
        power=2.0,
        packed_meta=meta,
    )
    assert gate.shape == (1, 12, 1, 1)
