# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for deep-layer V_pre consistency, pretrained VL anchor, and SN-ConSFT."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.modules import gemma, model
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.vl_consistency import (
    VLConsistencyConfig,
    apply_appearance_aug,
    apply_generic_appearance_aug,
    apply_rtx_appearance_aug,
    build_vl_consistency_config,
    compute_prefix_base_direction_loss,
    compute_prefix_v_consistency_loss,
    compute_time_weighted_velocity_consistency_loss,
)


def _tiny_gemma_configs(depth: int = 4) -> list[gemma.Config]:
    return [
        gemma.Config(
            width=32,
            depth=depth,
            mlp_dim=64,
            num_heads=4,
            num_kv_heads=1,
            head_dim=8,
        ),
        gemma.Config(
            width=16,
            depth=depth,
            mlp_dim=32,
            num_heads=4,
            num_kv_heads=1,
            head_dim=8,
        ),
    ]


class _TinyImg(torch.nn.Module):
    def __init__(self, width: int, num_patches: int = 4):
        super().__init__()
        self.proj = torch.nn.Linear(3, width)
        self.num_patches = num_patches

    def forward(self, imgs: torch.Tensor):
        # imgs: (N, H, W, 3) -> average pool into num_patches tokens
        pooled = (
            imgs.mean(dim=(1, 2), keepdim=False)
            .unsqueeze(1)
            .expand(-1, self.num_patches, -1)
        )
        return self.proj(pooled), {}


def _make_tiny_pi0(
    *,
    depth: int = 4,
    consft_tau: float = 0.0,
    consft_self_norm: bool = False,
    vl_cfg: VLConsistencyConfig | None = None,
) -> Pi0:
    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    cfg = Pi0Config(
        dtype="float32",
        attention_backend="eager",
        action_dim=6,
        action_horizon=3,
        max_token_len=8,
        pi05=True,
        discrete_state_input=True,
        consft_tau=consft_tau,
        consft_self_norm=consft_self_norm,
    )
    policy.action_dim = cfg.action_dim
    policy.action_horizon = cfg.action_horizon
    policy.max_token_len = cfg.max_token_len
    policy.image_keys = ("base_0_rgb", "left_wrist_0_rgb")
    policy.pi05 = True
    policy.pcd = False
    policy.embed_dtype = torch.float32
    policy._config = cfg

    gemma_cfgs = _tiny_gemma_configs(depth=depth)
    policy.llm = gemma.Module(
        configs=gemma_cfgs,
        embed_dtype="float32",
        adarms=[False, True],
        use_gradient_checkpointing=False,
    )
    policy.img = _TinyImg(width=gemma_cfgs[0].width, num_patches=4)
    ae_w = gemma_cfgs[1].width
    policy.action_in_proj = torch.nn.Linear(cfg.action_dim, ae_w)
    policy.time_mlp_in = torch.nn.Linear(ae_w, ae_w)
    policy.time_mlp_out = torch.nn.Linear(ae_w, ae_w)
    policy.action_out_proj = torch.nn.Linear(ae_w, cfg.action_dim)
    policy._init_rlinf_runtime(
        num_steps=4,
        action_env_dim=4,
        action_chunk=3,
        config_name="",
        state_indices=None,
        rlt_cfg=None,
        ae_lowrank_cfg=None,
        car_drop_cfg=None,
        vl_consistency_cfg=vl_cfg,
    )
    return policy


def _make_tiny_batch(batch_size: int = 2, h: int = 16, w: int = 16) -> dict:
    torch.manual_seed(42)
    obs = model.Observation(
        images={
            "base_0_rgb": torch.rand(batch_size, h, w, 3) * 2.0 - 1.0,
            "left_wrist_0_rgb": torch.rand(batch_size, h, w, 3) * 2.0 - 1.0,
        },
        image_masks={
            "base_0_rgb": torch.ones(batch_size, dtype=torch.bool),
            "left_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool),
        },
        state=torch.zeros(batch_size, 6),
        tokenized_prompt=torch.randint(1, 50, (batch_size, 8), dtype=torch.long),
        tokenized_prompt_mask=torch.tensor(
            [[True, True, True, True, True, False, False, False]] * batch_size
        ),
    )
    actions = torch.randn(batch_size, 3, 6)
    return {"observation": obs, "actions": actions}


def test_build_vl_consistency_config_defaults_and_validation():
    default_cfg = build_vl_consistency_config(OmegaConf.create({}))
    assert not default_cfg.enabled
    assert not default_cfg.aug_enabled
    assert not default_cfg.base_anchor_enabled
    assert not default_cfg.needs_prefix_kv
    assert default_cfg.target_layers(18) == {12, 13, 14, 15, 16, 17}

    p1 = build_vl_consistency_config(
        OmegaConf.create({"base_v_anchor_weight": 0.5, "base_k_anchor_weight": 0.25}),
        default_base_ckpt_path="/models/pi05_base",
    )
    assert p1.base_anchor_enabled and p1.needs_prefix_kv and not p1.aug_enabled
    assert p1.base_v_anchor_ckpt_path == "/models/pi05_base"

    with pytest.raises(ValueError, match="vl_align_start_layer"):
        build_vl_consistency_config(
            OmegaConf.create({"vl_align_start_layer": 15, "vl_align_end_layer": 12})
        )
    with pytest.raises(ValueError, match="aug_v_weight"):
        build_vl_consistency_config(OmegaConf.create({"aug_v_weight": -0.1}))
    with pytest.raises(ValueError, match="aug_v_weight"):
        build_vl_consistency_config(OmegaConf.create({"aug_v_weight": True}))
    with pytest.raises(ValueError, match="aug_strength"):
        build_vl_consistency_config(
            OmegaConf.create({"aug_v_weight": 0.25, "aug_strength": 0.0})
        )
    with pytest.raises(ValueError, match="aug_act_low_t_cutoff"):
        build_vl_consistency_config(OmegaConf.create({"aug_act_low_t_cutoff": 0.0}))
    with pytest.raises(ValueError, match="aug_act_low_t_boost"):
        build_vl_consistency_config(OmegaConf.create({"aug_act_low_t_boost": 0.5}))
    with pytest.raises(ValueError, match="consft_self_norm"):
        Pi0Config(consft_self_norm="yes")  # type: ignore[arg-type]


def test_consft_self_norm_preserves_unit_mean_weight_and_stop_grad():
    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    cfg = Pi0Config(consft_tau=0.5, consft_self_norm=True)
    policy._config = cfg
    policy.config = SimpleNamespace(
        consft_tau=cfg.consft_tau, consft_self_norm=cfg.consft_self_norm
    )
    policy.action_chunk = None
    policy.action_env_dim = None
    policy._last_consft_metrics = None

    sample_l = torch.tensor(
        [0.2, 1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True
    )
    per_elem = sample_l[:, None, None].expand(4, 2, 3)
    loss = policy._reduce_sft_loss(per_elem, False, None, train=True)
    loss.backward()

    raw_w = torch.exp(-sample_l.detach() / 0.5)
    norm_w = raw_w / raw_w.mean()
    expected = (norm_w * sample_l.detach()).mean()
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sample_l.grad, norm_w / 4.0, rtol=1e-12, atol=1e-12)
    assert policy._last_consft_metrics is not None
    torch.testing.assert_close(
        policy._last_consft_metrics["consft_mean_weight"], raw_w.mean()
    )


def test_apply_rtx_appearance_aug_range_shape_and_determinism():
    imgs = {
        "base_0_rgb": torch.rand(3, 32, 32, 3) * 2.0 - 1.0,
        "left_wrist_0_rgb": torch.rand(3, 32, 32, 3) * 2.0 - 1.0,
    }
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    out1 = apply_rtx_appearance_aug(imgs, strength=1.0, rng=g1)
    out2 = apply_rtx_appearance_aug(imgs, strength=1.0, rng=g2)

    for k in imgs:
        assert out1[k].shape == imgs[k].shape
        assert out1[k].dtype == imgs[k].dtype
        assert float(out1[k].min()) >= -1.0 - 1e-6
        assert float(out1[k].max()) <= 1.0 + 1e-6
        torch.testing.assert_close(out1[k], out2[k], rtol=0.0, atol=0.0)
        assert not torch.allclose(out1[k], imgs[k])


def test_gemma_return_prefix_kv_matches_kv_cache_and_grad_checkpointing():
    torch.manual_seed(0)
    mod = gemma.Module(
        configs=_tiny_gemma_configs(depth=4),
        embed_dtype="float32",
        adarms=[False, True],
        use_gradient_checkpointing=False,
    )
    B, P, S = 2, 6, 3
    p_tok = torch.randn(B, P, 32, requires_grad=True)
    s_tok = torch.randn(B, S, 16, requires_grad=True)
    cond = torch.randn(B, 16)
    pos = torch.arange(P + S).unsqueeze(0).expand(B, -1)
    mask = torch.ones(B, P + S, P + S, dtype=torch.bool)

    out_ref, kv_ref = mod(
        [p_tok, s_tok],
        positions=pos,
        mask=mask,
        adarms_cond=[None, cond],
        return_prefix=False,
    )
    out_kv, _, prefix_kv = mod(
        [p_tok, s_tok],
        positions=pos,
        mask=mask,
        adarms_cond=[None, cond],
        return_prefix=False,
        return_prefix_kv_layers={2, 3},
    )
    torch.testing.assert_close(out_kv[1], out_ref[1], rtol=0.0, atol=0.0)
    assert set(prefix_kv.keys()) == {2, 3}
    for lyr in (2, 3):
        torch.testing.assert_close(prefix_kv[lyr][0], kv_ref[lyr][0][:, :P])
        torch.testing.assert_close(prefix_kv[lyr][1], kv_ref[lyr][1][:, :P])

    # Also verify gradient checkpointing returns identical K/V and supports backward.
    mod.gradient_checkpointing = True
    mod.train()
    out_gc, _, prefix_kv_gc = mod(
        [p_tok, s_tok],
        positions=pos,
        mask=mask,
        adarms_cond=[None, cond],
        return_prefix=False,
        return_prefix_kv_layers={2, 3},
    )
    torch.testing.assert_close(out_gc[1], out_ref[1])
    for lyr in (2, 3):
        torch.testing.assert_close(prefix_kv_gc[lyr][1], kv_ref[lyr][1][:, :P])
    loss = out_gc[1].square().mean() + prefix_kv_gc[3][1].square().mean()
    loss.backward()
    assert p_tok.grad is not None and torch.isfinite(p_tok.grad).all()


def test_prefix_v_and_velocity_loss_formulas_and_stop_grad():
    vc = torch.tensor([[[[1.0, 0.0]], [[0.0, 2.0]]]], requires_grad=True)
    va = torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]]]], requires_grad=True)
    loss, metrics = compute_prefix_v_consistency_loss(
        {12: (vc, vc)}, {12: (va, va)}, {12}, rel_mse_weight=0.5, eps=1e-8
    )
    # Token 0: cos=0 -> 1-cos=1.0, rel_mse = (1+1)/1 = 2.0 -> elem = 2.0
    # Token 1: cos=1 -> 1-cos=0.0, rel_mse = 1/4 = 0.25 -> elem = 0.125
    expected = torch.tensor((2.0 + 0.125) / 2.0)
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
    loss.backward()
    assert vc.grad is None  # stop_grad on clean view!
    assert va.grad is not None and va.grad.abs().sum() > 0

    # Base direction loss: pure cosine (invariant to amplitude scaling!).
    v_base = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
    v_scaled = (v_base * 7.5).clone().requires_grad_(True)
    base_loss, base_metrics = compute_prefix_base_direction_loss(
        {12: (v_scaled, v_scaled)},
        {12: (v_base, v_base)},
        {12},
        v_weight=0.5,
        k_weight=0.25,
    )
    torch.testing.assert_close(base_loss, torch.tensor(0.0), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(
        base_metrics["vl/v_base_cos"], torch.tensor(1.0), atol=1e-6, rtol=0.0
    )

    # Time-weighted velocity consistency loss: verify boost & stop_grad on v_clean.
    v_cl = torch.zeros(2, 3, 4, requires_grad=True)
    v_au = (
        torch.tensor([1.0, 2.0])
        .view(2, 1, 1)
        .expand(2, 3, 4)
        .clone()
        .requires_grad_(True)
    )
    t = torch.tensor([0.3, 0.9])
    act_loss = compute_time_weighted_velocity_consistency_loss(
        v_au, v_cl, t, low_t_cutoff=0.7, low_t_boost=2.0
    )
    # raw_w = [2, 1], norm_w = [4/3, 2/3], sample_losses = [1, 4] -> mean = (4/3 + 8/3)/2 = 2.0
    torch.testing.assert_close(act_loss, torch.tensor(2.0), rtol=1e-6, atol=1e-6)
    act_loss.backward()
    assert v_cl.grad is None
    assert v_au.grad is not None


@pytest.mark.parametrize("mode", ["P1", "P2", "P3"])
def test_pi0_sft_forward_p1_p2_p3_end_to_end_and_teacher_isolation(
    mode: str, monkeypatch
):
    monkeypatch.setattr(model, "IMAGE_RESOLUTION", (16, 16))
    if mode == "P1":
        vl_cfg = VLConsistencyConfig(
            vl_align_start_layer=2,
            vl_align_end_layer=3,
            base_v_anchor_weight=0.5,
            base_k_anchor_weight=0.25,
        )
    elif mode == "P2":
        vl_cfg = VLConsistencyConfig(
            vl_align_start_layer=2,
            vl_align_end_layer=3,
            aug_v_weight=0.25,
            aug_act_weight=0.5,
            aug_fm_weight=0.5,
            aug_strength=1.0,
        )
    else:
        vl_cfg = VLConsistencyConfig(
            vl_align_start_layer=2,
            vl_align_end_layer=3,
            aug_v_weight=0.25,
            aug_act_weight=0.5,
            aug_fm_weight=0.5,
            aug_strength=1.0,
            base_v_anchor_weight=0.5,
            base_k_anchor_weight=0.25,
        )

    policy = _make_tiny_pi0(
        depth=4, consft_tau=0.5, consft_self_norm=True, vl_cfg=vl_cfg
    )
    param_names_before = set(policy.state_dict().keys())

    if vl_cfg.base_anchor_enabled:
        teacher = _make_tiny_pi0(depth=4)
        teacher.load_state_dict(policy.state_dict())
        teacher.requires_grad_(False).eval()
        policy._vl_teacher_box["model"] = teacher

    # Teacher MUST NOT appear in student's state_dict or named_parameters!
    assert set(policy.state_dict().keys()) == param_names_before
    assert not any("teacher" in n for n, _ in policy.named_parameters())

    batch = _make_tiny_batch(batch_size=2, h=16, w=16)
    noise = torch.randn(2, 3, 6)
    time = torch.tensor([0.35, 0.85])
    out = policy.sft_forward(
        data=batch,
        use_action_chunk_loss=True,
        train=True,
        noise=noise,
        time=time,
        return_loss_statistics=True,
    )
    assert isinstance(out, dict)
    assert torch.isfinite(out["loss"])
    assert "vl/clean_fm_loss" in out
    if vl_cfg.aug_enabled:
        assert "vl/v_aug_loss" in out and "vl/v_aug_cos" in out
        assert "vl/act_aug_loss" in out and "vl/fm_aug_loss" in out
    if vl_cfg.base_anchor_enabled:
        assert "vl/v_base_loss" in out and "vl/v_base_cos" in out
        assert "vl/k_base_cos" in out

    out["loss"].backward()
    assert policy.img.proj.weight.grad is not None
    assert policy.action_out_proj.weight.grad is not None
    if vl_cfg.base_anchor_enabled:
        assert all(p.grad is None for p in policy._vl_teacher_box["model"].parameters())

    # Eval mode (train=False) disables VL consistency cleanly.
    with torch.no_grad():
        eval_out = policy.sft_forward(
            data=batch,
            use_action_chunk_loss=True,
            train=False,
            noise=noise,
            time=time,
            return_loss_statistics=True,
        )
    assert "vl/v_aug_loss" not in eval_out and "vl/v_base_loss" not in eval_out


def test_guards_rlt_kv_cache_and_masked_camera_skip():
    # 1. Masked-out camera is untouched by apply_rtx_appearance_aug.
    imgs = {
        "base_0_rgb": torch.rand(2, 16, 16, 3) * 2.0 - 1.0,
        "right_wrist_0_rgb": torch.zeros(2, 16, 16, 3),
    }
    masks = {
        "base_0_rgb": torch.ones(2, dtype=torch.bool),
        "right_wrist_0_rgb": torch.zeros(2, dtype=torch.bool),
    }
    out = apply_rtx_appearance_aug(imgs, strength=1.0, image_masks=masks)
    torch.testing.assert_close(out["right_wrist_0_rgb"], imgs["right_wrist_0_rgb"])

    # 2. use_rlt=True with vl_consistency enabled raises NotImplementedError.
    policy = _make_tiny_pi0(
        depth=4,
        vl_cfg=VLConsistencyConfig(
            vl_align_start_layer=2, vl_align_end_layer=3, aug_v_weight=0.25
        ),
    )
    policy.rlt_cfg = SimpleNamespace(use_rlt=True)
    with pytest.raises(NotImplementedError, match="RLT"):
        policy.sft_forward(data=_make_tiny_batch(), train=True)

    # 3. Unpacked Attention.forward rejects return_prefix_kv alongside kv_cache.
    attn = gemma.Attention(_tiny_gemma_configs(depth=1))
    x0 = torch.randn(1, 4, 32)
    dummy_kv = (torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    with pytest.raises(ValueError, match="kv_cache"):
        attn(
            [x0, None],
            positions=torch.arange(4).unsqueeze(0),
            attn_mask=torch.ones(1, 1, 4, 6, dtype=torch.bool),
            kv_cache=dummy_kv,
            return_prefix_kv=True,
        )


def test_centered_prefix_v_consistency_blocks_constant_mode_collapse_and_std_shrink():
    """Centered V_pre consistency must be invariant to constant-vector inflation and penalize std collapse."""
    torch.manual_seed(0)
    vc = torch.randn(2, 6, 1, 8)
    va_base = vc + 0.5 * torch.randn(2, 6, 1, 8)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)

    # 1. Adding a huge constant offset +100.0 cheats uncentered loss, but centered loss is strictly invariant.
    c = torch.full((1, 1, 1, 8), 100.0)
    uncent_plain, _ = compute_prefix_v_consistency_loss(
        {12: (vc, vc)}, {12: (va_base, va_base)}, {12}, prefix_mask=mask
    )
    uncent_shift, _ = compute_prefix_v_consistency_loss(
        {12: (vc + c, vc + c)}, {12: (va_base + c, va_base + c)}, {12}, prefix_mask=mask
    )
    assert uncent_shift.item() < 0.05 * uncent_plain.item()

    cent_plain, m_plain = compute_prefix_v_consistency_loss(
        {12: (vc, vc)},
        {12: (va_base, va_base)},
        {12},
        centered=True,
        var_weight=0.25,
        prefix_mask=mask,
    )
    cent_shift, m_shift = compute_prefix_v_consistency_loss(
        {12: (vc + c, vc + c)},
        {12: (va_base + c, va_base + c)},
        {12},
        centered=True,
        var_weight=0.25,
        prefix_mask=mask,
    )
    torch.testing.assert_close(cent_shift, cent_plain, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        m_shift["vl/v_aug_std_ratio"],
        m_plain["vl/v_aug_std_ratio"],
        rtol=1e-4,
        atol=1e-4,
    )

    # 2. Variance hinge penalizes std collapse (va = 0.5 * vc) and is zero when std matches.
    va_shrunk = (0.5 * vc).clone().requires_grad_(True)
    loss_shrunk, m_shrunk = compute_prefix_v_consistency_loss(
        {12: (vc, vc)},
        {12: (va_shrunk, va_shrunk)},
        {12},
        rel_mse_weight=0.0,
        centered=True,
        var_weight=1.0,
        prefix_mask=mask,
    )
    # cos=1 (loss 0), std_ratio=0.5 -> var_hinge = 0.5
    torch.testing.assert_close(loss_shrunk, torch.tensor(0.5), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        m_shrunk["vl/v_aug_std_ratio"], torch.tensor(0.5), rtol=1e-4, atol=1e-4
    )
    loss_shrunk.backward()
    assert va_shrunk.grad is not None and torch.isfinite(va_shrunk.grad).all()

    # 3. Config parsing validates aug_v_centered & aug_v_var_weight.
    cfg = build_vl_consistency_config(
        OmegaConf.create(
            {
                "aug_v_weight": 0.1,
                "aug_v_centered": True,
                "aug_v_var_weight": 0.3,
            }
        )
    )
    assert cfg.aug_v_centered is True
    assert cfg.aug_v_var_weight == pytest.approx(0.3)
    with pytest.raises(ValueError, match="aug_v_centered"):
        build_vl_consistency_config(OmegaConf.create({"aug_v_centered": "yes"}))

    # 4. Packed (1, N_valid, K, D) matches unpacked (B, T, K, D) with boolean mask.
    vc_packed = vc[mask].unsqueeze(0)
    va_packed = va_base[mask].unsqueeze(0)
    cent_packed, _ = compute_prefix_v_consistency_loss(
        {12: (vc_packed, vc_packed)},
        {12: (va_packed, va_packed)},
        {12},
        centered=True,
        var_weight=0.25,
        prefix_mask=None,
    )
    torch.testing.assert_close(cent_packed, cent_plain, rtol=1e-5, atol=1e-5)

    # 5. Zero-variance channel and all-False mask must yield strictly finite gradients.
    va_const_ch = va_base.clone()
    va_const_ch[..., 0] = 3.14
    va_const_ch.requires_grad_(True)
    loss_const, _ = compute_prefix_v_consistency_loss(
        {12: (vc, vc)},
        {12: (va_const_ch, va_const_ch)},
        {12},
        centered=True,
        var_weight=0.25,
        prefix_mask=mask,
    )
    loss_const.backward()
    assert va_const_ch.grad is not None and torch.isfinite(va_const_ch.grad).all()
    assert torch.all(va_const_ch.grad[~mask] == 0.0)

    va_all_masked = va_base.clone().requires_grad_(True)
    loss_empty, _ = compute_prefix_v_consistency_loss(
        {12: (vc, vc)},
        {12: (va_all_masked, va_all_masked)},
        {12},
        centered=True,
        var_weight=0.25,
        prefix_mask=torch.zeros_like(mask),
    )
    loss_empty.backward()
    assert va_all_masked.grad is not None and torch.isfinite(va_all_masked.grad).all()


def test_generic_appearance_aug_and_config_validation():
    imgs = {
        "base_0_rgb": torch.rand(3, 32, 32, 3) * 2.0 - 1.0,
        "left_wrist_0_rgb": torch.rand(3, 32, 32, 3) * 2.0 - 1.0,
    }
    masks = {
        "base_0_rgb": torch.ones(3, dtype=torch.bool),
        "left_wrist_0_rgb": torch.zeros(3, dtype=torch.bool),
    }
    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    out1 = apply_appearance_aug(
        imgs, mode="generic", strength=1.0, rng=g1, image_masks=masks
    )
    out2 = apply_generic_appearance_aug(imgs, strength=1.0, rng=g2, image_masks=masks)

    torch.testing.assert_close(
        out1["base_0_rgb"], out2["base_0_rgb"], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        out1["left_wrist_0_rgb"], imgs["left_wrist_0_rgb"], rtol=0.0, atol=0.0
    )
    assert float(out1["base_0_rgb"].min()) >= -1.0 - 1e-6
    assert float(out1["base_0_rgb"].max()) <= 1.0 + 1e-6
    assert not torch.allclose(out1["base_0_rgb"], imgs["base_0_rgb"])

    # Strength=0.0 identity and non-fp32 dtype preservation.
    bf16_imgs = {"base_0_rgb": imgs["base_0_rgb"].to(torch.bfloat16)}
    out_bf16 = apply_generic_appearance_aug(
        bf16_imgs, strength=1.0, rng=torch.Generator().manual_seed(9)
    )
    assert out_bf16["base_0_rgb"].dtype == torch.bfloat16
    out_zero = apply_generic_appearance_aug(bf16_imgs, strength=0.0)
    torch.testing.assert_close(
        out_zero["base_0_rgb"], bf16_imgs["base_0_rgb"], rtol=0.0, atol=0.0
    )

    with pytest.raises(ValueError, match="aug_mode"):
        apply_appearance_aug(imgs, mode="unknown")
    with pytest.raises(ValueError, match="aug_mode"):
        build_vl_consistency_config(OmegaConf.create({"aug_mode": "invalid"}))
    with pytest.raises(ValueError, match="aug_act_time_mode"):
        build_vl_consistency_config(OmegaConf.create({"aug_act_time_mode": "bad"}))
    with pytest.raises(ValueError, match="aug_act_ode_sigma"):
        build_vl_consistency_config(OmegaConf.create({"aug_act_ode_sigma": 0.0}))


def test_ode_kernel_and_confidence_gated_velocity_consistency():
    v_clean = torch.zeros(2, 3, 4)
    v_aug = torch.stack([torch.ones(3, 4), torch.full((3, 4), 2.0)], dim=0)
    v_aug.requires_grad_(True)
    # Sample losses are [1.0, 4.0] at t=[0.1, 0.9]
    time = torch.tensor([0.1, 0.9], dtype=torch.float32)
    sigma = 0.4

    loss_uniform = compute_time_weighted_velocity_consistency_loss(
        v_aug, v_clean, time, time_mode="uniform"
    )
    torch.testing.assert_close(loss_uniform, torch.tensor(2.5), rtol=1e-5, atol=1e-5)

    loss_ode = compute_time_weighted_velocity_consistency_loss(
        v_aug, v_clean, time, time_mode="ode_kernel", ode_sigma=sigma
    )
    raw_ode = torch.tensor(
        [sigma**2 / (sigma**2 + 0.1**2), sigma**2 / (sigma**2 + 0.9**2)]
    )
    w_ode = raw_ode / raw_ode.mean()
    expected_ode = (w_ode * torch.tensor([1.0, 4.0])).mean()
    torch.testing.assert_close(loss_ode, expected_ode, rtol=1e-5, atol=1e-5)
    # Low-t sample (loss=1) gets higher weight than high-t sample (loss=4), so loss < uniform.
    assert float(loss_ode) < float(loss_uniform)

    loss_rev = compute_time_weighted_velocity_consistency_loss(
        v_aug, v_clean, time, time_mode="high_t_rev", ode_sigma=sigma
    )
    assert float(loss_rev) > float(loss_uniform)

    # Confidence gating strictly detaches clean_sample_losses and downweights high-loss sample.
    clean_l = torch.tensor([0.0, 1.0], dtype=torch.float32, requires_grad=True)
    loss_conf = compute_time_weighted_velocity_consistency_loss(
        v_aug,
        v_clean,
        time,
        time_mode="ode_kernel",
        ode_sigma=sigma,
        clean_sample_losses=clean_l,
        conf_tau=0.5,
    )
    w_conf = torch.exp(-clean_l.detach() / 0.5)
    expected_conf = (w_ode * w_conf * torch.tensor([1.0, 4.0])).mean()
    torch.testing.assert_close(loss_conf, expected_conf, rtol=1e-5, atol=1e-5)
    loss_conf.backward()
    assert clean_l.grad is None
    assert v_aug.grad is not None and torch.isfinite(v_aug.grad).all()

    with pytest.raises(ValueError, match="clean_sample_losses"):
        compute_time_weighted_velocity_consistency_loss(
            v_aug.detach(), v_clean, time, time_mode="ode_kernel", conf_tau=0.5
        )
    with pytest.raises(ValueError, match="ode_sigma"):
        compute_time_weighted_velocity_consistency_loss(
            v_aug.detach(), v_clean, time, time_mode="ode_kernel", ode_sigma=0.0
        )
    with pytest.raises(ValueError, match="time_mode"):
        compute_time_weighted_velocity_consistency_loss(
            v_aug.detach(), v_clean, time, time_mode="invalid"
        )
    with pytest.raises(ValueError, match="conf_tau"):
        compute_time_weighted_velocity_consistency_loss(
            v_aug.detach(), v_clean, time, time_mode="uniform", conf_tau=-0.1
        )
    with pytest.raises(ValueError, match="clean_sample_losses shape"):
        compute_time_weighted_velocity_consistency_loss(
            v_aug.detach(),
            v_clean,
            time,
            time_mode="uniform",
            clean_sample_losses=torch.zeros(2, 1),
            conf_tau=0.5,
        )


def test_unified_generic_ode_policy_forward_backward():
    torch.manual_seed(0)
    vl_cfg = build_vl_consistency_config(
        OmegaConf.create(
            {
                "aug_act_weight": 1.0,
                "aug_act_time_mode": "ode_kernel",
                "aug_act_ode_sigma": 0.4,
                "aug_act_conf_tau": 0.5,
                "aug_mode": "generic",
                "aug_strength": 1.0,
            }
        )
    )
    pol = _make_tiny_pi0(vl_cfg=vl_cfg)
    pol.train()
    batch = _make_tiny_batch(batch_size=2)
    loss = pol.sft_forward(batch, train=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert pol._last_vl_consistency_metrics is not None
    assert "vl/act_aug_loss" in pol._last_vl_consistency_metrics
    assert "vl/act_aug_conf_mean_weight" in pol._last_vl_consistency_metrics
    cw = float(pol._last_vl_consistency_metrics["vl/act_aug_conf_mean_weight"])
    assert 0.0 < cw <= 1.0


def test_appearance_aug_partial_sample_mask_preserves_masked_elements():
    """Partial per-sample masks preserve inactive samples without touching active ones."""
    imgs = {
        "base_0_rgb": torch.rand(3, 16, 16, 3) * 2.0 - 1.0,
        "base_1_rgb": torch.rand(3, 16, 16, 3) * 2.0 - 1.0,
    }
    masks = {
        "base_0_rgb": torch.tensor([True, True, True]),
        "base_1_rgb": torch.tensor([True, False, True]),
    }
    for mode in ("rtx_optical", "generic"):
        out = apply_appearance_aug(
            imgs,
            mode=mode,
            strength=1.0,
            rng=torch.Generator().manual_seed(17),
            image_masks=masks,
        )
        torch.testing.assert_close(
            out["base_1_rgb"][1], imgs["base_1_rgb"][1], rtol=0.0, atol=0.0
        )
        assert not torch.allclose(out["base_1_rgb"][0], imgs["base_1_rgb"][0])
        assert not torch.allclose(out["base_1_rgb"][2], imgs["base_1_rgb"][2])


def test_aug_max_t_config_validation_and_subset_execution(monkeypatch):
    """aug_max_t runs aug forward only on t <= aug_max_t and handles n_aug=0 safely."""
    monkeypatch.setattr(model, "IMAGE_RESOLUTION", (16, 16))
    cfg_none = build_vl_consistency_config(OmegaConf.create({}))
    assert cfg_none.aug_max_t is None

    cfg_sub = build_vl_consistency_config(
        OmegaConf.create(
            {
                "vl_align_start_layer": 2,
                "vl_align_end_layer": 3,
                "aug_v_weight": 0.2,
                "aug_v_centered": True,
                "aug_act_weight": 1.0,
                "aug_act_time_mode": "ode_kernel",
                "aug_act_conf_tau": 0.5,
                "aug_fm_weight": 0.25,
                "aug_max_t": 0.6303,
            }
        )
    )
    assert cfg_sub.aug_max_t == pytest.approx(0.6303)

    for bad in (True, False, 0.0, -0.2, 1.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="aug_max_t"):
            build_vl_consistency_config(OmegaConf.create({"aug_max_t": bad}))

    pol = _make_tiny_pi0(depth=4, vl_cfg=cfg_sub)
    pol.train()

    seen_fwd_batches: list[int] = []
    orig_embed = pol.embed_prefix_with_layout

    def _spy_embed(obs):
        seen_fwd_batches.append(int(obs.state.shape[0]))
        return orig_embed(obs)

    pol.embed_prefix_with_layout = _spy_embed  # type: ignore[method-assign]

    batch = _make_tiny_batch(batch_size=4, h=16, w=16)
    noise = torch.randn(4, 3, 6)

    # Half active: t=[0.2, 0.5, 0.8, 0.9] -> fwd batch = 4 clean + 2 aug = 6.
    out_half = pol.sft_forward(
        batch,
        use_action_chunk_loss=True,
        train=True,
        noise=noise,
        time=torch.tensor([0.2, 0.5, 0.8, 0.9]),
        return_loss_statistics=True,
    )
    assert seen_fwd_batches[-1] == 6
    assert out_half["vl/aug_active_frac"].item() == pytest.approx(0.5)
    assert torch.isfinite(out_half["loss"])
    out_half["loss"].backward()
    assert pol.img.proj.weight.grad is not None
    assert torch.isfinite(pol.img.proj.weight.grad).all()

    # Zero active: all t > aug_max_t -> fwd batch = 4 clean only, same metric keys!
    pol.zero_grad(set_to_none=True)
    out_zero = pol.sft_forward(
        batch,
        use_action_chunk_loss=True,
        train=True,
        noise=noise,
        time=torch.tensor([0.7, 0.8, 0.9, 0.95]),
        return_loss_statistics=True,
    )
    assert seen_fwd_batches[-1] == 4
    assert out_zero["vl/aug_active_frac"].item() == pytest.approx(0.0)
    assert set(out_zero.keys()) == set(out_half.keys())
    assert out_zero["vl/act_aug_loss"].item() == pytest.approx(0.0)
    assert out_zero["vl/v_aug_loss"].item() == pytest.approx(0.0)
    assert torch.isfinite(out_zero["loss"])
    out_zero["loss"].backward()
    assert pol.img.proj.weight.grad is not None
    assert torch.isfinite(pol.img.proj.weight.grad).all()
