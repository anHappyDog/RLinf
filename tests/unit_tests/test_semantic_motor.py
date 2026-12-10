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

"""Unit tests for block-lower-triangular semantic-motor prefix decoupling."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from examples.sft.validate_sft_contract import validate_train_config
from rlinf.models.embodiment.openpi.car_drop import CARDropConfig
from rlinf.models.embodiment.openpi.checkpoint import (
    infer_semantic_motor_config,
    load_full_weights,
    load_full_weights_state_dict,
    peek_has_motor_lora,
)
from rlinf.models.embodiment.openpi.modules.model import Observation
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
from rlinf.models.embodiment.openpi.pi0 import Pi0, PrefixTokenLayout
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.semantic_motor import (
    SemanticMotorConfig,
    build_semantic_motor_config,
    partition_prefix_tokens,
    split_semantic_motor_masks,
)
from rlinf.models.embodiment.openpi.vl_consistency import VLConsistencyConfig


def _make_dummy_pi0(
    *,
    semantic_motor_cfg: SemanticMotorConfig | None = None,
    car_drop_cfg: CARDropConfig | None = None,
    vl_consistency_cfg: VLConsistencyConfig | None = None,
    dtype: str = "float32",
    attention_backend: str = "eager",
) -> Pi0:
    set_torch_compile(False)
    cfg = Pi0Config(
        pi05=True,
        action_dim=8,
        action_horizon=4,
        max_token_len=12,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype=dtype,
        attention_backend=attention_backend,
    )
    model = Pi0(
        cfg,
        num_steps=3,
        car_drop_cfg=car_drop_cfg,
        vl_consistency_cfg=vl_consistency_cfg,
        semantic_motor_cfg=semantic_motor_cfg,
    )
    # Replace SigLIP with a tiny stub so CPU/GPU unit tests run in milliseconds.
    width = model.llm.configs[0].width

    class _TinyImg(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, width, bias=False)

        def forward(self, x: torch.Tensor):
            b = x.shape[0]
            # OpenPI images are NHWC (B, H, W, 3); pool to 4 patches per view.
            pooled = x.to(dtype=self.proj.weight.dtype).mean(dim=(1, 2))
            toks = self.proj(pooled)[:, None, :].expand(b, 4, width).contiguous()
            return toks, None

    model.img = _TinyImg()
    # Pretrained Pi0.5 has non-zero adaRMS gates; dummy init zeros them out.
    for mod in model.modules():
        if hasattr(mod, "ada_modulation"):
            torch.nn.init.normal_(mod.ada_modulation.weight, std=0.05)
            torch.nn.init.normal_(mod.ada_modulation.bias, std=0.05)
    if dtype == "bfloat16":
        model.to_bfloat16_for_selected_params("bfloat16")
    return model


def _make_obs(
    batch_size: int = 2,
    device: torch.device | str = "cpu",
    state_token_id: int = 3040,
) -> Observation:
    prompt = torch.tensor(
        [
            [10, 11, 12, state_token_id, 21, 22, 23, 0, 0, 0, 0, 0],
            [10, 14, state_token_id, 31, 32, 0, 0, 0, 0, 0, 0, 0],
        ][:batch_size],
        dtype=torch.long,
        device=device,
    )
    prompt_mask = prompt != 0
    return Observation(
        images={
            "base_0_rgb": torch.randn(batch_size, 16, 16, 3, device=device),
            "left_wrist_0_rgb": torch.randn(batch_size, 16, 16, 3, device=device),
            "right_wrist_0_rgb": torch.zeros(batch_size, 16, 16, 3, device=device),
        },
        image_masks={
            "base_0_rgb": torch.ones(batch_size, dtype=torch.bool, device=device),
            "left_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool, device=device),
            "right_wrist_0_rgb": torch.zeros(
                batch_size, dtype=torch.bool, device=device
            ),
        },
        state=torch.randn(batch_size, 8, device=device),
        tokenized_prompt=prompt,
        tokenized_prompt_mask=prompt_mask,
    )


def test_split_and_partition_preserves_exact_positions_and_disjoint_union() -> None:
    layout = PrefixTokenLayout(
        image_slices={
            "base_0_rgb": slice(0, 4),
            "left_wrist_0_rgb": slice(4, 8),
            "base_1_rgb": slice(8, 12),
        },
        wrist_slices=(slice(4, 8),),
        ext_slices=(slice(0, 4), slice(8, 12)),
        lang_slice=slice(12, 20),
        prefix_len=20,
    )
    prompt = torch.tensor(
        [
            [5, 6, 3040, 7, 8, 0, 0, 0],
            [5, 6, 9, 10, 0, 0, 0, 0],  # No state token -> all lang in S
        ],
        dtype=torch.long,
    )
    prefix_mask = torch.zeros((2, 20), dtype=torch.bool)
    prefix_mask[:, 0:8] = True  # base_0 + wrist valid, base_1 invalid
    prefix_mask[:, 12:20] = prompt != 0

    s_mask, m_mask, wrist_mask = split_semantic_motor_masks(
        prefix_mask, layout, prompt, state_token_id=3040
    )
    assert torch.equal(s_mask | m_mask, prefix_mask)
    assert not bool((s_mask & m_mask).any())
    assert int(s_mask[0].sum()) == 4 + 2  # 4 ext + 2 task tokens
    assert int(m_mask[0].sum()) == 4 + 3  # 4 wrist + 3 state tokens
    assert int(s_mask[1].sum()) == 4 + 4  # 4 ext + all 4 lang tokens
    assert int(m_mask[1].sum()) == 4  # 4 wrist only

    tokens = torch.randn(2, 20, 16)
    part = partition_prefix_tokens(tokens, prefix_mask, layout, prompt, 3040)
    # Sample 0 original valid positions: 0..3 (ext), 4..7 (wrist), 8..9 (task), 10..12 (state)
    assert part.s_positions[0, :6].tolist() == [0, 1, 2, 3, 8, 9]
    assert part.m_positions[0, :7].tolist() == [4, 5, 6, 7, 10, 11, 12]
    assert int(part.m_wrist_mask[0].sum()) == 4
    assert torch.equal(part.m_wrist_mask[0, :4], torch.ones(4, dtype=torch.bool))
    assert not bool(part.m_wrist_mask[0, 4:].any())


def test_two_stage_matches_dense_block_lower_triangular_reference() -> None:
    torch.manual_seed(0)
    sm_cfg = SemanticMotorConfig(
        enabled=True, lora_rank=4, lora_alpha=4.0, state_token_id=3040
    )
    model = _make_dummy_pi0(semantic_motor_cfg=sm_cfg)
    model.eval()
    obs = _make_obs(batch_size=2, state_token_id=3040)
    actions = torch.randn(2, 4, 8)
    noise = torch.randn(2, 4, 8)
    time = torch.tensor([0.3, 0.8], dtype=torch.float32)

    with torch.no_grad():
        loss_two_stage = model.compute_loss(
            obs, actions, train=False, noise=noise, time=time
        )

        # Reference: single-stage full-prefix + suffix pass with explicit 4D BLT mask.
        # At zero-B init, motor_lora is identically 0, so 1-stage BLT must match 2-stage!
        from rlinf.models.embodiment.openpi.modules import model as openpi_model

        obs_p = openpi_model._observation_to_dtype(
            openpi_model.preprocess_observation(
                obs, train=False, image_keys=model.image_keys
            ),
            model.embed_dtype,
        )
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(obs_p)
        s_mask, m_mask, _ = split_semantic_motor_masks(
            prefix_mask, layout, obs_p.tokenized_prompt, 3040
        )
        x_t = time[:, None, None] * noise + (1.0 - time[:, None, None]) * actions
        suffix_tokens, adarms_cond = model.embed_suffix(obs_p, x_t, time)
        attn = model.prepare_attention(prefix_mask, suffix_len=suffix_tokens.shape[1])
        assert attn.mask is not None
        blt_mask = attn.mask.clone()
        p_len = prefix_mask.shape[1]
        # Block S -> M edges in the dense mask.
        s_to_m = s_mask[:, :, None] & m_mask[:, None, :]
        blt_mask[:, :p_len, :p_len] = blt_mask[:, :p_len, :p_len] & (~s_to_m)

        (_, suffix_out), _ = model.llm(
            [prefix_tokens, suffix_tokens],
            positions=attn.positions,
            mask=blt_mask,
            adarms_cond=[None, adarms_cond],
            return_prefix=False,
            use_motor_lora=False,
        )
        v_ref = model.velocity_from_suffix(suffix_out[:, -model.action_horizon :])
        loss_ref = torch.square(v_ref - (noise - actions))

    max_diff = float((loss_two_stage - loss_ref).abs().max().item())
    assert max_diff < 1e-5, f"2-stage vs 1-stage BLT mismatch: {max_diff}"


def test_algebraic_zero_drift_and_zero_grad_on_frozen_vlm() -> None:
    torch.manual_seed(42)
    sm_cfg = SemanticMotorConfig(
        enabled=True, lora_rank=4, lora_alpha=4.0, state_token_id=3040
    )
    car_cfg = CARDropConfig(
        flow_time_wrist_drop_mode="high_t", flow_time_wrist_drop_tau=0.6303
    )
    model = _make_dummy_pi0(semantic_motor_cfg=sm_cfg, car_drop_cfg=car_cfg)
    model.freeze_vlm()
    model.llm.gradient_checkpointing = True
    model.train()

    obs = _make_obs(batch_size=2, state_token_id=3040)
    actions = torch.randn(2, 4, 8)
    time = torch.tensor([0.2, 0.85], dtype=torch.float32)

    # Record initial S representations & KV cache.
    model.eval()
    with torch.no_grad():
        s_out_0, s_mask_0, kv_0 = model.build_prefix_cache(obs)
        s_len = int(
            split_semantic_motor_masks(
                *model.embed_prefix_with_layout(obs)[1:], obs.tokenized_prompt, 3040
            )[0]
            .sum(dim=1)
            .max()
            .item()
        )
        h_s_0 = s_out_0[:, :s_len].clone()
        k_s_0 = kv_0[-1][0][:, :s_len].clone()
        v_s_0 = kv_0[-1][1][:, :s_len].clone()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = [p for p in model.parameters() if not p.requires_grad]
    assert len(trainable) > 0 and len(frozen) > 0
    optim = torch.optim.AdamW(trainable, lr=1e-2)

    for _ in range(3):
        optim.zero_grad(set_to_none=True)
        loss = model.sft_forward(
            {"observation": obs, "actions": actions},
            train=True,
            time=time,
        )
        loss.backward()
        for p in frozen:
            assert p.grad is None, "Frozen VLM parameter received gradient!"
        lora_grads = [
            p.grad.abs().max().item()
            for n, p in model.named_parameters()
            if ".motor_lora." in n and p.grad is not None
        ]
        assert lora_grads and max(lora_grads) > 0.0
        optim.step()

    model.eval()
    with torch.no_grad():
        s_out_3, _, kv_3 = model.build_prefix_cache(obs)
        assert float((s_out_3[:, :s_len] - h_s_0).abs().max().item()) == 0.0
        assert float((kv_3[-1][0][:, :s_len] - k_s_0).abs().max().item()) == 0.0
        assert float((kv_3[-1][1][:, :s_len] - v_s_0).abs().max().item()) == 0.0
        # Motor stream M must have adapted away from step 0!
        assert float((s_out_3[:, s_len:] - s_out_0[:, s_len:]).abs().max().item()) > 0.0


def test_sample_actions_and_checkpoint_autodetect(tmp_path: Path) -> None:
    torch.manual_seed(7)
    sm_cfg = SemanticMotorConfig(
        enabled=True, lora_rank=4, lora_alpha=8.0, state_token_id=3040
    )
    model = _make_dummy_pi0(semantic_motor_cfg=sm_cfg)
    model.eval()
    obs = _make_obs(batch_size=2, state_token_id=3040)
    noise = torch.randn(2, 4, 8)

    with torch.no_grad():
        act_none = model.sample_actions(
            obs, num_steps=3, noise=noise, wrist_route=("none", 0.6303)
        )
        act_high_t = model.sample_actions(
            obs, num_steps=3, noise=noise, wrist_route=("high_t", 0.6303)
        )
    assert act_none.shape == (2, 4, 8) and torch.isfinite(act_none).all()
    assert act_high_t.shape == (2, 4, 8) and torch.isfinite(act_high_t).all()

    ckpt_path = tmp_path / "full_weights.pt"
    torch.save(model.state_dict(), ckpt_path)
    assert peek_has_motor_lora(ckpt_path) is True
    sd = load_full_weights_state_dict(ckpt_path)
    inferred = infer_semantic_motor_config(sd)
    assert inferred == sm_cfg

    reloaded = _make_dummy_pi0(semantic_motor_cfg=inferred)
    load_full_weights(
        reloaded,
        ckpt_path,
        expect_rlt=False,
        expect_semantic_motor=True,
        state_dict=sd,
    )
    reloaded.eval()
    with torch.no_grad():
        act_reloaded = reloaded.sample_actions(
            obs, num_steps=3, noise=noise, wrist_route=("high_t", 0.6303)
        )
    assert float((act_reloaded - act_high_t).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FA2 test")
def test_cuda_flash_attention_matches_eager() -> None:
    torch.manual_seed(11)
    sm_cfg = SemanticMotorConfig(
        enabled=True, lora_rank=4, lora_alpha=4.0, state_token_id=3040
    )
    car_cfg = CARDropConfig(
        flow_time_wrist_drop_mode="high_t", flow_time_wrist_drop_tau=0.6303
    )
    m_eager = _make_dummy_pi0(
        semantic_motor_cfg=sm_cfg,
        car_drop_cfg=car_cfg,
        dtype="bfloat16",
        attention_backend="eager",
    ).cuda()
    m_fa2 = _make_dummy_pi0(
        semantic_motor_cfg=sm_cfg,
        car_drop_cfg=car_cfg,
        dtype="bfloat16",
        attention_backend="flash_attention_2",
    ).cuda()
    m_fa2.load_state_dict(m_eager.state_dict())

    obs = _make_obs(batch_size=2, device="cuda", state_token_id=3040)
    actions = torch.randn(2, 4, 8, device="cuda")
    noise = torch.randn(2, 4, 8, device="cuda")
    time = torch.tensor([0.25, 0.85], dtype=torch.float32, device="cuda")

    m_eager.train()
    m_fa2.train()
    with torch.no_grad():
        l_eager = m_eager.compute_loss(
            obs,
            actions,
            train=True,
            rng=torch.Generator(device="cuda").manual_seed(123),
            noise=noise,
            time=time,
        )
        l_fa2 = m_fa2.compute_loss(
            obs,
            actions,
            train=True,
            rng=torch.Generator(device="cuda").manual_seed(123),
            noise=noise,
            time=time,
        )
    assert float((l_eager - l_fa2).abs().max().item()) < 2e-2

    m_eager.eval()
    m_fa2.eval()
    with torch.no_grad():
        a_eager = m_eager.sample_actions(
            obs, num_steps=3, noise=noise, wrist_route=("high_t", 0.6303)
        )
        a_fa2 = m_fa2.sample_actions(
            obs, num_steps=3, noise=noise, wrist_route=("high_t", 0.6303)
        )
    assert float((a_eager - a_fa2).abs().max().item()) < 2e-2


def test_negative_config_and_contract_validation() -> None:
    with pytest.raises(ValueError, match="lora_rank"):
        SemanticMotorConfig(enabled=True, lora_rank=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        SemanticMotorConfig(enabled=True, lora_rank=8, lora_alpha=0.0)
    with pytest.raises(ValueError, match="state_token_id"):
        SemanticMotorConfig(enabled=True, lora_rank=8, state_token_id=-1)
    with pytest.raises(ValueError, match="semantic_motor_enabled"):
        build_semantic_motor_config(OmegaConf.create({"semantic_motor_enabled": "yes"}))

    # Unsupported combination with vl_consistency raises NotImplementedError.
    bad_model = _make_dummy_pi0(
        semantic_motor_cfg=SemanticMotorConfig(enabled=True, lora_rank=4),
        vl_consistency_cfg=VLConsistencyConfig(aug_act_weight=1.0),
    )
    with pytest.raises(NotImplementedError):
        bad_model.sft_forward(
            {"observation": _make_obs(2), "actions": torch.randn(2, 4, 8)}, train=True
        )

    base_cfg = OmegaConf.create(
        {
            "cluster": {"component_placement": {"actor": "0-7"}},
            "runner": {"max_steps": 100, "save_interval": 100},
            "actor": {
                "global_batch_size": 32,
                "micro_batch_size": 4,
                "optim": {"lr": 1e-5, "min_lr": 1e-6, "lr_warmup_steps": 10},
                "fsdp_config": {
                    "strategy": "fsdp",
                    "sharding_strategy": "hybrid_shard",
                    "hybrid_shard_size": 8,
                    "save_dcp_checkpoint": False,
                    "ignore_frozen_submodules": True,
                },
                "model": {
                    "openpi": {
                        "semantic_motor_enabled": True,
                        "semantic_motor_lora_rank": 32,
                        "semantic_motor_lora_alpha": 32.0,
                        "semantic_motor_state_token_id": 3040,
                    }
                },
            },
        }
    )
    errs, report = validate_train_config(base_cfg)
    assert errs == [], f"Unexpected errors: {errs}"
    assert report.has_frozen_params is True
    assert report.semantic_motor_enabled is True

    bad_cfg = OmegaConf.merge(
        base_cfg,
        {"actor": {"model": {"openpi": {"semantic_motor_lora_rank": 0}}}},
    )
    bad_errs, _ = validate_train_config(bad_cfg)
    assert any("semantic_motor_lora_rank" in e for e in bad_errs)

    for bad_override, needle in (
        (
            {"actor": {"model": {"openpi": {"semantic_motor_lora_alpha": -1.0}}}},
            "lora_alpha",
        ),
        (
            {"actor": {"model": {"openpi": {"semantic_motor_state_token_id": -5}}}},
            "state_token_id",
        ),
        (
            {"actor": {"model": {"openpi": {"semantic_motor_enabled": "yes"}}}},
            "semantic_motor_enabled",
        ),
        ({"actor": {"model": {"pi05": False}}}, "pi05"),
        ({"actor": {"model": {"openpi": {"use_rlt": True}}}}, "use_rlt"),
        ({"actor": {"model": {"openpi": {"aug_act_weight": 0.5}}}}, "aug_act_weight"),
    ):
        errs_i, _ = validate_train_config(OmegaConf.merge(base_cfg, bad_override))
        assert any(needle in e for e in errs_i), (
            f"Expected {needle} error, got {errs_i}"
        )

    null_cfg = OmegaConf.merge(
        base_cfg,
        {
            "actor": {
                "fsdp_config": {"ignore_frozen_submodules": False},
                "model": {"openpi": {"semantic_motor_enabled": None}},
            }
        },
    )
    null_errs, null_rep = validate_train_config(null_cfg)
    assert null_errs == [] and null_rep.semantic_motor_enabled is False


def test_edge_cases_empty_streams_pi05_guard_and_checkpoint_mismatch(
    tmp_path: Path,
) -> None:
    # pi05=False fails fast.
    with pytest.raises(ValueError, match="pi05=True"):
        Pi0(
            Pi0Config(
                pi05=False,
                action_dim=8,
                action_horizon=4,
                max_token_len=12,
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                dtype="float32",
                attention_backend="eager",
            ),
            semantic_motor_cfg=SemanticMotorConfig(enabled=True, lora_rank=4),
        )

    sm_cfg = SemanticMotorConfig(
        enabled=True, lora_rank=4, lora_alpha=4.0, state_token_id=3040
    )
    # Empty S (no ext camera, prompt starts with state_token_id) and empty M (no wrist, no state token).
    model = _make_dummy_pi0(
        semantic_motor_cfg=sm_cfg,
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode="high_t",
            flow_time_wrist_drop_tau=0.5,
            flow_time_wrist_drop_scope="prefix",
        ),
    )
    model.train()
    actions = torch.randn(2, 4, 8)
    obs_std = _make_obs(2, state_token_id=3040)
    _ = model.compute_loss(obs_std, actions, train=True, time=torch.tensor([0.2, 0.8]))
    assert model._last_wrist_drop_metrics is not None
    assert "wrist_drop_frac" in model._last_wrist_drop_metrics

    model.eval()
    obs_empty_s = _make_obs(2, state_token_id=3040)
    obs_empty_s.image_masks["base_0_rgb"].zero_()
    obs_empty_s.tokenized_prompt[:, 0] = 3040
    obs_empty_m = _make_obs(2, state_token_id=3040)
    obs_empty_m.image_masks["left_wrist_0_rgb"].zero_()
    obs_empty_m.tokenized_prompt.fill_(15)
    with torch.no_grad():
        for edge_obs in (obs_empty_s, obs_empty_m):
            loss_e = model.compute_loss(edge_obs, actions, train=False)
            act_e = model.sample_actions(edge_obs, num_steps=2)
            assert torch.isfinite(loss_e).all() and torch.isfinite(act_e).all()

    # Checkpoint mismatch & unexpected .motor_lora. guards.
    sm_ckpt = tmp_path / "sm.pt"
    torch.save(model.state_dict(), sm_ckpt)
    sd_sm = load_full_weights_state_dict(sm_ckpt)

    plain_model = _make_dummy_pi0(semantic_motor_cfg=SemanticMotorConfig(enabled=False))
    with pytest.raises(RuntimeError, match="semantic-motor adapter weights"):
        load_full_weights(
            plain_model,
            sm_ckpt,
            expect_rlt=False,
            expect_semantic_motor=False,
            state_dict=sd_sm,
        )

    wrong_alpha_model = _make_dummy_pi0(
        semantic_motor_cfg=SemanticMotorConfig(
            enabled=True, lora_rank=4, lora_alpha=16.0, state_token_id=3040
        )
    )
    with pytest.raises(ValueError, match="does not match model config"):
        load_full_weights(
            wrong_alpha_model,
            sm_ckpt,
            expect_rlt=False,
            expect_semantic_motor=True,
            state_dict=sd_sm,
        )

    # Initializing SM from a plain non-SM full_weights.pt leaves motor_lora at zero-B init.
    plain_ckpt = tmp_path / "plain.pt"
    torch.save(plain_model.state_dict(), plain_ckpt)
    assert peek_has_motor_lora(plain_ckpt) is False
    fresh_sm = _make_dummy_pi0(semantic_motor_cfg=sm_cfg)
    load_full_weights(
        fresh_sm, plain_ckpt, expect_rlt=False, expect_semantic_motor=False
    )
    assert float(fresh_sm.llm.layers[0].motor_lora.q_b.weight.abs().max().item()) == 0.0
