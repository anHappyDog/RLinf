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

"""Block-lower-triangular semantic-motor prefix decoupling for Pi0.5.

Partitions prefix tokens into a frozen semantic stream ``S`` (external visual
observations and task instruction tokens) and an adaptable motor stream ``M``
(wrist visual observations and proprioceptive state tokens). ``S`` attends only
to ``S`` through the frozen pretrained VLM weights (zero semantic drift), while
``M`` attends to ``[S, M]`` through the frozen VLM plus zero-initialized
low-rank adapters ``MotorLayerLoRA``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.openpi.modules.flash_attention import (
    FlashAttentionMetadata,
    _Block,
    _cu_seqlens,
)

if TYPE_CHECKING:
    from rlinf.models.embodiment.openpi.pi0 import PrefixTokenLayout

DEFAULT_STATE_TOKEN_ID = 3040


@dataclasses.dataclass(frozen=True)
class SemanticMotorConfig:
    """Configuration for block-lower-triangular semantic-motor prefix decoupling."""

    enabled: bool = False
    lora_rank: int = 32
    lora_alpha: float = 32.0
    state_token_id: int = DEFAULT_STATE_TOKEN_ID

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"Expected bool for enabled, got {self.enabled!r}")
        if not self.enabled:
            return
        if (
            isinstance(self.lora_rank, bool)
            or not isinstance(self.lora_rank, int)
            or self.lora_rank <= 0
        ):
            raise ValueError(f"Expected int lora_rank > 0, got {self.lora_rank!r}")
        if (
            isinstance(self.lora_alpha, bool)
            or not isinstance(self.lora_alpha, (int, float))
            or not math.isfinite(self.lora_alpha)
            or self.lora_alpha <= 0.0
        ):
            raise ValueError(f"Expected finite lora_alpha > 0, got {self.lora_alpha!r}")
        if (
            isinstance(self.state_token_id, bool)
            or not isinstance(self.state_token_id, int)
            or self.state_token_id < 0
        ):
            raise ValueError(
                f"Expected int state_token_id >= 0, got {self.state_token_id!r}"
            )


def build_semantic_motor_config(model_cfg: Any) -> SemanticMotorConfig:
    """Read and validate semantic-motor options from ``actor.model.openpi``."""
    from omegaconf import OmegaConf

    raw_enabled = OmegaConf.select(model_cfg, "semantic_motor_enabled", default=False)
    if raw_enabled is None:
        enabled = False
    elif isinstance(raw_enabled, bool):
        enabled = raw_enabled
    else:
        raise ValueError(
            f"Expected bool for semantic_motor_enabled, got {raw_enabled!r}"
        )
    if not enabled:
        return SemanticMotorConfig(enabled=False)

    raw_rank = OmegaConf.select(model_cfg, "semantic_motor_lora_rank", default=32)
    if isinstance(raw_rank, bool) or not isinstance(raw_rank, int):
        raise ValueError(f"Expected int for semantic_motor_lora_rank, got {raw_rank!r}")
    raw_alpha = OmegaConf.select(
        model_cfg, "semantic_motor_lora_alpha", default=float(raw_rank)
    )
    if isinstance(raw_alpha, bool) or raw_alpha is None:
        raise ValueError(
            f"Expected float for semantic_motor_lora_alpha, got {raw_alpha!r}"
        )
    raw_tok = OmegaConf.select(
        model_cfg, "semantic_motor_state_token_id", default=DEFAULT_STATE_TOKEN_ID
    )
    if isinstance(raw_tok, bool) or not isinstance(raw_tok, int):
        raise ValueError(
            f"Expected int for semantic_motor_state_token_id, got {raw_tok!r}"
        )
    return SemanticMotorConfig(
        enabled=True,
        lora_rank=int(raw_rank),
        lora_alpha=float(raw_alpha),
        state_token_id=int(raw_tok),
    )


class MotorLayerLoRA(nn.Module):
    """Zero-initialized low-rank adapter applied solely to motor prefix tokens."""

    def __init__(
        self,
        width: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)

        self.q_a = nn.Linear(width, rank, bias=False)
        self.q_b = nn.Linear(rank, q_dim, bias=False)
        self.k_a = nn.Linear(width, rank, bias=False)
        self.k_b = nn.Linear(rank, kv_dim, bias=False)
        self.v_a = nn.Linear(width, rank, bias=False)
        self.v_b = nn.Linear(rank, kv_dim, bias=False)
        self.o_a = nn.Linear(q_dim, rank, bias=False)
        self.o_b = nn.Linear(rank, width, bias=False)
        self.mlp_a = nn.Linear(width, rank, bias=False)
        self.mlp_b = nn.Linear(rank, width, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for down in (self.q_a, self.k_a, self.v_a, self.o_a, self.mlp_a):
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5.0))
        for up in (self.q_b, self.k_b, self.v_b, self.o_b, self.mlp_b):
            nn.init.zeros_(up.weight)

    def project_qkv(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute low-rank Q/K/V deltas for motor prefix tokens."""
        x_in = x.to(dtype=self.q_a.weight.dtype)
        dq = (self.q_b(self.q_a(x_in)) * self.scale).to(dtype=x.dtype)
        dk = (self.k_b(self.k_a(x_in)) * self.scale).to(dtype=x.dtype)
        dv = (self.v_b(self.v_a(x_in)) * self.scale).to(dtype=x.dtype)
        return dq, dk, dv

    def project_o(self, x: torch.Tensor) -> torch.Tensor:
        """Compute low-rank attention-output delta for motor prefix tokens."""
        x_in = x.to(dtype=self.o_a.weight.dtype)
        return (self.o_b(self.o_a(x_in)) * self.scale).to(dtype=x.dtype)

    def project_mlp(self, x: torch.Tensor) -> torch.Tensor:
        """Compute nonlinear low-rank FFN delta for motor prefix tokens."""
        x_in = x.to(dtype=self.mlp_a.weight.dtype)
        hidden = F.gelu(self.mlp_a(x_in), approximate="tanh")
        return (self.mlp_b(hidden) * self.scale).to(dtype=x.dtype)


@dataclasses.dataclass(frozen=True)
class PartitionedPrefix:
    """Compact padded tensors and original RoPE positions for ``S`` and ``M``."""

    s_tokens: torch.Tensor
    s_mask: torch.Tensor
    s_positions: torch.Tensor
    m_tokens: torch.Tensor
    m_mask: torch.Tensor
    m_positions: torch.Tensor
    m_wrist_mask: torch.Tensor


def split_semantic_motor_masks(
    prefix_mask: torch.Tensor,
    layout: PrefixTokenLayout,
    tokenized_prompt: torch.Tensor | None,
    state_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition valid prefix positions into disjoint ``(s_mask, m_mask, wrist_mask)``.

    ``S`` receives external camera tokens and task-instruction tokens strictly
    before the first valid ``state_token_id`` in the prompt. ``M`` receives
    wrist camera tokens, state/action prompt tokens from ``state_token_id``
    onward, and any remaining non-semantic prefix tokens.
    """
    valid = prefix_mask.bool()
    s_mask = torch.zeros_like(valid)
    wrist_mask = torch.zeros_like(valid)

    for sl in layout.ext_slices:
        s_mask[:, sl] = valid[:, sl]
    for sl in layout.wrist_slices:
        wrist_mask[:, sl] = valid[:, sl]

    if layout.lang_slice is not None:
        lang_valid = valid[:, layout.lang_slice]
        if tokenized_prompt is not None:
            is_state = (tokenized_prompt == int(state_token_id)) & lang_valid
            # True from the first valid state token onward; stays False if absent.
            in_state_or_after = is_state.int().cumsum(dim=1) > 0
            s_mask[:, layout.lang_slice] = lang_valid & (~in_state_or_after)
        else:
            s_mask[:, layout.lang_slice] = lang_valid

    m_mask = valid & (~s_mask)
    return s_mask, m_mask, wrist_mask


def _gather_stream(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    mask: torch.Tensor,
    extra_flag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch, _, width = tokens.shape
    max_len = int(mask.sum(dim=1).max().item()) if batch > 0 else 0
    if max_len == 0:
        empty_flag = mask.new_zeros((batch, 0)) if extra_flag is not None else None
        return (
            tokens.new_zeros((batch, 0, width)),
            mask.new_zeros((batch, 0)),
            positions.new_zeros((batch, 0)),
            empty_flag,
        )

    col_pos = mask.int().cumsum(dim=1) - 1
    b_idx, src_idx = mask.nonzero(as_tuple=True)
    dst_idx = col_pos[b_idx, src_idx]

    out_tokens = tokens.new_zeros((batch, max_len, width))
    out_tokens[b_idx, dst_idx] = tokens[b_idx, src_idx]
    out_positions = positions.new_zeros((batch, max_len))
    out_positions[b_idx, dst_idx] = positions[b_idx, src_idx]
    out_mask = mask.new_zeros((batch, max_len))
    out_mask[b_idx, dst_idx] = True

    out_flag: torch.Tensor | None = None
    if extra_flag is not None:
        out_flag = mask.new_zeros((batch, max_len))
        out_flag[b_idx, dst_idx] = extra_flag[b_idx, src_idx]
    return out_tokens, out_mask, out_positions, out_flag


def partition_prefix_tokens(
    prefix_tokens: torch.Tensor,
    prefix_mask: torch.Tensor,
    layout: PrefixTokenLayout,
    tokenized_prompt: torch.Tensor | None,
    state_token_id: int,
) -> PartitionedPrefix:
    """Gather ``S`` and ``M`` streams while preserving exact original RoPE positions."""
    valid = prefix_mask.bool()
    positions = valid.int().cumsum(dim=-1) - 1
    s_mask_full, m_mask_full, wrist_mask_full = split_semantic_motor_masks(
        valid, layout, tokenized_prompt, state_token_id
    )
    s_tokens, s_mask, s_positions, _ = _gather_stream(
        prefix_tokens, positions, s_mask_full
    )
    m_tokens, m_mask, m_positions, m_wrist_mask = _gather_stream(
        prefix_tokens, positions, m_mask_full, extra_flag=wrist_mask_full
    )
    assert m_wrist_mask is not None
    return PartitionedPrefix(
        s_tokens=s_tokens,
        s_mask=s_mask,
        s_positions=s_positions,
        m_tokens=m_tokens,
        m_mask=m_mask,
        m_positions=m_positions,
        m_wrist_mask=m_wrist_mask,
    )


def build_stage2_attention(
    s_mask: torch.Tensor,
    m_mask: torch.Tensor,
    *,
    suffix_len: int = 0,
    m_suffix_mask: torch.Tensor | None = None,
    backend: str = "eager",
) -> tuple[torch.Tensor | None, FlashAttentionMetadata | None]:
    """Build dense or FlashAttention metadata for Stage-2 ``[M, suffix]`` over ``[S, M, suffix]``.

    ``M`` queries attend to valid ``[S, M]`` keys; ``suffix`` queries attend to
    valid ``[S, m_suffix_mask, suffix]`` keys.
    """
    batch, s_len = s_mask.shape
    m_len = m_mask.shape[1]
    query_len = m_len + suffix_len
    key_len = s_len + m_len + suffix_len
    if query_len == 0 or key_len == 0:
        raise ValueError("Stage-2 attention requires non-empty queries and keys")

    eff_m_suffix = m_mask if m_suffix_mask is None else m_suffix_mask.bool()
    if eff_m_suffix.shape != m_mask.shape:
        raise ValueError(
            f"m_suffix_mask shape {tuple(eff_m_suffix.shape)} != m_mask {tuple(m_mask.shape)}"
        )

    suffix_ones = m_mask.new_ones((batch, suffix_len))
    if backend == "eager":
        mask = m_mask.new_zeros((batch, query_len, key_len))
        if m_len > 0:
            m_keys = torch.cat(
                (s_mask, m_mask, m_mask.new_zeros((batch, suffix_len))), dim=1
            )
            mask[:, :m_len, :] = m_mask[:, :, None] & m_keys[:, None, :]
        if suffix_len > 0:
            s_keys = torch.cat((s_mask, eff_m_suffix, suffix_ones), dim=1)
            mask[:, m_len:, :] = s_keys[:, None, :].expand(batch, suffix_len, key_len)
        return mask, None

    s_cu = _cu_seqlens(s_mask)
    m_cu = _cu_seqlens(m_mask)
    blocks: list[_Block] = []
    if m_len > 0:
        m_rows, m_cols = m_mask.nonzero(as_tuple=True)
        m_q_idx = m_rows * query_len + m_cols
        m_valid_keys = torch.cat(
            (s_mask, m_mask, m_mask.new_zeros((batch, suffix_len))), dim=1
        )
        m_k_idx = m_valid_keys.flatten().nonzero(as_tuple=True)[0]
        blocks.append(
            _Block(
                query_indices=m_q_idx,
                key_indices=m_k_idx,
                query_cu_seqlens=m_cu,
                key_cu_seqlens=s_cu + m_cu,
                max_query_length=m_len,
                max_key_length=s_len + m_len,
            )
        )
    if suffix_len > 0:
        suf_q_idx = (
            torch.arange(batch, device=m_mask.device)[:, None] * query_len
            + m_len
            + torch.arange(suffix_len, device=m_mask.device)
        ).flatten()
        suf_valid_keys = torch.cat((s_mask, eff_m_suffix, suffix_ones), dim=1)
        suf_k_idx = suf_valid_keys.flatten().nonzero(as_tuple=True)[0]
        suf_cu = (
            torch.arange(batch + 1, dtype=torch.int32, device=m_mask.device)
            * suffix_len
        )
        blocks.append(
            _Block(
                query_indices=suf_q_idx,
                key_indices=suf_k_idx,
                query_cu_seqlens=suf_cu,
                key_cu_seqlens=s_cu + _cu_seqlens(eff_m_suffix) + suf_cu,
                max_query_length=suffix_len,
                max_key_length=key_len,
            )
        )

    valid_queries = torch.cat((m_mask, suffix_ones), dim=1)
    q_count = sum(b.query_indices.numel() for b in blocks)
    meta = FlashAttentionMetadata(
        tuple(blocks),
        valid_queries,
        q_count != valid_queries.numel(),
        len(blocks) == 1 and q_count == valid_queries.numel(),
        backend,
    )
    return None, meta
