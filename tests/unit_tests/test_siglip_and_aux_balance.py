# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for compiled SigLIP Encoder1DBlock and rank-balanced aux view sampling."""

from __future__ import annotations

import pytest
import torch

from rlinf.data.datasets.openpi_official.qtarget import EpochIndexedQtargetSampler
from rlinf.models.embodiment.openpi.modules import siglip
from rlinf.models.embodiment.openpi.modules.utils import (
    set_torch_compile,
    torch_compile_enabled,
)


class _DummyDataset:
    def __init__(self, num_episodes: int = 32, aux_prob: float | None = 0.6):
        self.episodes = [
            {
                "schema_id": "molmobot",
                "source_group_id": "g0",
                "anchor_indices": list(range(10)),
            }
            for _ in range(num_episodes)
        ]
        self.auxiliary_view_keep_prob = aux_prob
        self.schemas = {"molmobot": {"weight": 1.0}}
        self.sampling_unit = "episode"
        self.manifest_fingerprint = "test_fp"
        self.requires_contract = False

    def __len__(self) -> int:
        return len(self.episodes) * 10


def test_siglip_compiled_block_matches_eager_forward_and_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev = torch_compile_enabled()
    try:
        torch.manual_seed(0)
        block = siglip.Encoder1DBlock(dim=64, num_heads=4, mlp_dim=128, dropout=0.0).to(
            device
        )
        x = torch.randn(4, 16, 64, device=device, requires_grad=True)

        set_torch_compile(False)
        out_eager = block(x)
        loss_eager = out_eager.pow(2).mean()
        loss_eager.backward()
        grads_eager = {
            k: v.grad.detach().clone()
            for k, v in block.named_parameters()
            if v.grad is not None
        }
        x_grad_eager = x.grad.detach().clone()

        block.zero_grad(set_to_none=True)
        x.grad = None
        set_torch_compile(True)
        out_comp = block(x)
        loss_comp = out_comp.pow(2).mean()
        loss_comp.backward()

        assert torch.allclose(out_comp, out_eager, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x.grad, x_grad_eager, atol=1e-5, rtol=1e-5)
        for name, param in block.named_parameters():
            assert param.grad is not None
            assert torch.allclose(param.grad, grads_eager[name], atol=1e-5, rtol=1e-5)
    finally:
        set_torch_compile(prev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 test")
def test_siglip_compiled_block_mixed_norm_fp32_attn_bf16() -> None:
    prev = torch_compile_enabled()
    try:
        set_torch_compile(True)
        device = torch.device("cuda")
        block = siglip.Encoder1DBlock(dim=64, num_heads=4, mlp_dim=128, dropout=0.0).to(
            device
        )
        block.attn.to(torch.bfloat16)
        block.mlp.to(torch.bfloat16)
        # Norms stay fp32 (mirrors selective OpenPI mixed precision)
        x = torch.randn(
            6, 16, 64, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        out = block(x)
        assert out.dtype == torch.bfloat16
        out.sum().backward()
        assert x.grad is not None
    finally:
        set_torch_compile(prev)


def test_epoch_indexed_qtarget_sampler_rank_balanced_and_resumable() -> None:
    ds = _DummyDataset(num_episodes=64, aux_prob=0.6)
    world_size = 8
    batch_size = 16
    samplers = [
        EpochIndexedQtargetSampler(
            ds,
            batch_size=batch_size,
            world_size=world_size,
            rank=r,
            seed=42,
            shuffle=True,
            samples_per_epoch=world_size * batch_size * 50,
        )
        for r in range(world_size)
    ]
    streams = [list(s) for s in samplers]
    # Every rank must have identical kept auxiliary count on every single step.
    total_kept = 0
    total_items = 0
    for step in range(50):
        step_counts = []
        step_patterns = []
        for r in range(world_size):
            chunk = streams[r][step * batch_size : (step + 1) * batch_size]
            assert all(len(item) == 4 for item in chunk)
            flags = [item[3] for item in chunk]
            step_counts.append(sum(flags))
            step_patterns.append(tuple(flags))
        assert len(set(step_counts)) == 1, (
            f"Rank imbalance at step {step}: {step_counts}"
        )
        assert step_counts[0] in (9, 10)
        # Different ranks must shuffle which slots keep aux views independently.
        assert len(set(step_patterns)) > 1
        total_kept += step_counts[0]
        total_items += batch_size

    mean_rate = total_kept / total_items
    assert abs(mean_rate - 0.6) < 0.05, f"Unexpected marginal keep rate: {mean_rate}"

    # Verify exact mid-epoch resumability via state_dict / load_state_dict.
    s_ref = EpochIndexedQtargetSampler(
        ds,
        batch_size=batch_size,
        world_size=world_size,
        rank=3,
        seed=42,
        shuffle=True,
        samples_per_epoch=world_size * batch_size * 10,
    )
    full = list(s_ref)
    s_part = EpochIndexedQtargetSampler(
        ds,
        batch_size=batch_size,
        world_size=world_size,
        rank=3,
        seed=42,
        shuffle=True,
        samples_per_epoch=world_size * batch_size * 10,
    )
    it = iter(s_part)
    head = [next(it) for _ in range(37)]
    state = s_part.state_dict()
    s_resumed = EpochIndexedQtargetSampler(
        ds,
        batch_size=batch_size,
        world_size=world_size,
        rank=3,
        seed=42,
        shuffle=True,
        samples_per_epoch=world_size * batch_size * 10,
    )
    s_resumed.load_state_dict(state)
    tail = list(s_resumed)
    assert head + tail == full
