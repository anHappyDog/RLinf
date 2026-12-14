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

"""Gemma backbone for PyTorch, aligned with JAX models/gemma.py.

Supports:
- Multiple experts sharing self-attention but with independent FFN
- RMSNorm (regular and adaptive/adaRMS)
- GQA (Grouped Query Attention) with RoPE
- KV caching for efficient inference
- LoRA for attention and FFN layers
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ..semantic_motor import MotorLayerLoRA
from . import lora
from .flash_attention import (
    FlashAttentionMetadata,
    PackedPrefixAttentionMetadata,
    flash_attention,
    flash_attention_packed,
)
from .lora import FeedForward as LoRAFeedForward
from .utils import (
    _str_to_dtype,
    gelu_glu,
    sdpa_attention_enabled,
    torch_compile_enabled,
)

PALIGEMMA_VOCAB_SIZE = 257_152


@dataclasses.dataclass
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    lora_configs: dict[str, lora.LoRAConfig] = dataclasses.field(default_factory=dict)


Variant = Literal["dummy", "gemma_300m", "gemma_300m_lora", "gemma_2b", "gemma_2b_lora"]


def get_config(variant: Variant) -> Config:
    """Returns config for specified gemma variant."""
    if variant == "dummy":
        return Config(
            width=64,
            depth=4,
            mlp_dim=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=16,
        )
    if variant == "gemma_300m":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b_lora":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=16, alpha=16.0),
                "ffn": lora.LoRAConfig(rank=16, alpha=16.0),
            },
        )
    if variant == "gemma_2b_lora_32":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=32, alpha=32.0),
                "ffn": lora.LoRAConfig(rank=32, alpha=32.0),
            },
        )
    if variant == "gemma_300m_lora":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=32, alpha=32.0),
                "ffn": lora.LoRAConfig(rank=32, alpha=32.0),
            },
        )
    raise ValueError(f"Unknown variant: {variant}")


def _rmsnorm_eager(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x_float = x.float()
    var = torch.mean(x_float * x_float, dim=-1, keepdim=True)
    normed = x_float * torch.rsqrt(var + 1e-6)
    return (normed * (1.0 + scale.float())).to(x.dtype)


_rmsnorm_compiled = torch.compile(_rmsnorm_eager, dynamic=True)


def _rmsnorm(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    fn = _rmsnorm_compiled if torch_compile_enabled() else _rmsnorm_eager
    return fn(x, scale)


def _adaptive_rmsnorm_eager(
    x: torch.Tensor, modulation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = x.dtype
    x_float = x.float()
    var = torch.mean(x_float * x_float, dim=-1, keepdim=True)
    normed = x_float * torch.rsqrt(var + 1e-6)
    scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
    if x.dim() == 3:
        scale = scale.unsqueeze(-2)
        shift = shift.unsqueeze(-2)
        gate = gate.unsqueeze(-2)
    normed = normed * (1.0 + scale.float()) + shift.float()
    return normed.to(dtype), gate.to(dtype)


_adaptive_rmsnorm_compiled = torch.compile(_adaptive_rmsnorm_eager, dynamic=True)


def _adaptive_rmsnorm(
    x: torch.Tensor, modulation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    fn = (
        _adaptive_rmsnorm_compiled
        if torch_compile_enabled()
        else _adaptive_rmsnorm_eager
    )
    return fn(x, modulation)


class RMSNorm(nn.Module):
    """RMSNorm with optional adaptive mode (adaRMS)."""

    def __init__(
        self,
        dim: int,
        adaptive: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.adaptive = adaptive
        if not self.adaptive:
            self.scale = nn.Parameter(torch.zeros(dim))
        else:
            self.ada_modulation = nn.Linear(dim, dim * 3)
            nn.init.zeros_(self.ada_modulation.weight)
            nn.init.zeros_(self.ada_modulation.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: input tensor of shape (..., dim)
            cond: optional conditioning for adaptive RMSNorm, shape (..., dim)

        Returns:
            (normalized_output, gate) where gate is None for regular RMSNorm
        """
        if not self.adaptive:
            return _rmsnorm(x, self.scale), None

        # adaptive RMSNorm
        target_dtype = self.ada_modulation.weight.dtype
        modulation = self.ada_modulation(cond.to(target_dtype))  # (..., 3*dim)
        return _adaptive_rmsnorm(x, modulation)


class Embedder(nn.Module):
    """Embedder module."""

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embedding.weight)

    def forward(self, x: torch.Tensor, *, decode: bool = False) -> torch.Tensor:
        if decode:
            return self.decode(x)
        return self.encode(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = x * math.sqrt(self.embed_dim)
        return x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        return F.linear(x.to(dtype=weight.dtype), weight)


def _apply_suffix_prefix_kv_mods(
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    *,
    prefix_kv_grad_scale: torch.Tensor | None,
    prefix_v_cads_gamma: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply VLM->AE flow-time gradient gate and/or CADS-V noise on suffix KV read."""
    k_s = k_p
    v_s = v_p
    if prefix_kv_grad_scale is not None:
        g = prefix_kv_grad_scale.to(device=k_s.device, dtype=k_s.dtype)
        k_s = k_s.detach() + g * (k_s - k_s.detach())
        v_s = v_s.detach() + g * (v_s - v_s.detach())
    if prefix_v_cads_gamma is not None:
        gamma = prefix_v_cads_gamma.to(device=v_s.device, dtype=torch.float32)
        rms = (
            v_s.detach()
            .float()
            .pow(2)
            .mean(dim=-1, keepdim=True)
            .sqrt()
            .clamp_min(1e-6)
        )
        scale_sig = torch.sqrt((1.0 - gamma).clamp_min(0.0)).to(v_s.dtype)
        scale_noi = (torch.sqrt(gamma.clamp_min(0.0)) * rms).to(v_s.dtype)
        v_s = scale_sig * v_s + scale_noi * torch.randn_like(v_s)
    return k_s, v_s


class Attention(nn.Module):
    """Multi-expert Grouped Query Attention with RoPE and LoRA."""

    def __init__(
        self,
        configs: Sequence[Config],
        pytorch_numerics: bool = False,
    ):
        super().__init__()
        self.expert_configs = configs
        self.pytorch_numerics = pytorch_numerics
        self.num_heads = configs[0].num_heads
        self.num_kv_heads = configs[0].num_kv_heads
        self.head_dim = configs[0].head_dim
        self.num_query_groups = self.num_heads // self.num_kv_heads

        # Q projections per expert
        self.q_proj = nn.ModuleList()
        self.k_proj = nn.ModuleList()
        self.v_proj = nn.ModuleList()
        self.o_proj = nn.ModuleList()

        for config in configs:
            lora_cfg = config.lora_configs.get("attn")
            # TODO: add lora attn support
            if lora_cfg is not None:
                raise NotImplementedError
            if config.num_kv_heads == config.num_heads:
                # Combined QKV projection
                self.q_proj.append(
                    nn.Linear(
                        config.width, 3 * config.num_heads * config.head_dim, bias=False
                    )
                )
                self.k_proj.append(None)  # handled by q_proj
                self.v_proj.append(None)
            else:
                self.q_proj.append(
                    nn.Linear(
                        config.width, config.num_heads * config.head_dim, bias=False
                    )
                )
                self.k_proj.append(
                    nn.Linear(
                        config.width, config.num_kv_heads * config.head_dim, bias=False
                    )
                )
                self.v_proj.append(
                    nn.Linear(
                        config.width, config.num_kv_heads * config.head_dim, bias=False
                    )
                )

            self.o_proj.append(
                nn.Linear(config.num_heads * config.head_dim, config.width, bias=False)
            )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for i, config in enumerate(self.expert_configs):
            # Q projection
            nn.init.normal_(self.q_proj[i].weight, std=1.0 / math.sqrt(config.width))
            if self.k_proj[i] is not None:
                nn.init.normal_(
                    self.k_proj[i].weight, std=1.0 / math.sqrt(config.width)
                )
                nn.init.normal_(
                    self.v_proj[i].weight, std=1.0 / math.sqrt(config.width)
                )
            # O projection
            nn.init.normal_(
                self.o_proj[i].weight,
                std=1.0 / math.sqrt(config.num_heads * config.head_dim),
            )

    def _project_qkv(
        self,
        i: int,
        x: torch.Tensor,
        motor_lora: MotorLayerLoRA | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.k_proj[i] is None:
            qkv = self.q_proj[i](x)
            qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
        else:
            q = self.q_proj[i](x).reshape(B, T, self.num_heads, self.head_dim)
            k = self.k_proj[i](x).reshape(B, T, self.num_kv_heads, self.head_dim)
            v = self.v_proj[i](x).reshape(B, T, self.num_kv_heads, self.head_dim)
        if i == 0 and motor_lora is not None:
            dq, dk, dv = motor_lora.project_qkv(x)
            q = q + dq.reshape(B, T, self.num_heads, self.head_dim)
            k = k + dk.reshape(B, T, self.num_kv_heads, self.head_dim)
            v = v + dv.reshape(B, T, self.num_kv_heads, self.head_dim)
        return q, k, v

    def forward(
        self,
        xs: list[torch.Tensor | None],
        positions: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        flash_attention_metadata: FlashAttentionMetadata | None = None,
        packed_prefix_metadata: PackedPrefixAttentionMetadata | None = None,
        return_prefix_attn_len: int | None = None,
        return_prefix_kv: bool = False,
        return_kv_cache: bool = True,
        rope_cos_sin: tuple[tuple[torch.Tensor, torch.Tensor] | None, ...]
        | None = None,
        motor_lora: MotorLayerLoRA | None = None,
        prefix_kv_grad_scale: torch.Tensor | None = None,
        prefix_v_cads_gamma: torch.Tensor | None = None,
    ) -> (
        tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor] | None]
        | tuple[
            list[torch.Tensor | None],
            tuple[torch.Tensor, torch.Tensor] | None,
            torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        ]
    ):
        """Multi-expert attention forward.

        Concatenates all expert inputs along the sequence dimension (like JAX),
        computes unified self-attention, then splits outputs back per expert.

        Args:
            xs: list of inputs, one per expert (or None)
            positions: (B, T) positional indices covering full concatenated sequence
            attn_mask: Dense ``(B, 1, T, S)`` visibility mask for eager attention.
            flash_attention_metadata: Packed sequence layout for fused attention.
            packed_prefix_metadata: Packed valid-token prefix layout for Pi0.5 FA.
            kv_cache: optional (k, v) cache tuple
            return_prefix_attn_len: If set, compute differentiable fp32 softmax
                probabilities and return ``probs[:, :, :, :return_prefix_attn_len]``
                as a third tuple element.

        Returns:
            ``(outputs, new_kv_cache)`` when ``return_prefix_attn_len is None``,
            otherwise ``(outputs, new_kv_cache, prefix_attn_probs)``.
        """
        rope = _apply_rope_pytorch if self.pytorch_numerics else _apply_rope

        if return_prefix_attn_len is not None and return_prefix_kv:
            raise ValueError(
                "return_prefix_attn_len and return_prefix_kv are mutually exclusive"
            )

        if packed_prefix_metadata is not None:
            if kv_cache is not None or return_prefix_attn_len is not None:
                raise ValueError(
                    "packed_prefix_metadata does not support kv_cache or return_prefix_attn_len"
                )
            if len(xs) != 2 or xs[0] is None:
                raise ValueError(
                    "packed_prefix_metadata requires 2 experts with non-None prefix xs[0]"
                )
            q_p, k_p, v_p = self._project_qkv(0, xs[0])
            q_scale = self.head_dim**-0.5
            if (
                rope_cos_sin is not None
                and not self.pytorch_numerics
                and rope_cos_sin[0] is not None
            ):
                p_cos, p_sin = rope_cos_sin[0]
                q_p_scaled = _apply_rope_with_cos_sin(q_p, p_cos, p_sin, scale=q_scale)
                k_p = _apply_rope_with_cos_sin(k_p, p_cos, p_sin)
            else:
                q_p = rope(q_p, positions=packed_prefix_metadata.prefix_positions)
                k_p = rope(k_p, positions=packed_prefix_metadata.prefix_positions)
                q_p_scaled = q_p * q_scale

            if xs[1] is not None:
                if packed_prefix_metadata.suffix_positions is None:
                    raise ValueError(
                        "packed_prefix_metadata.suffix_positions is required when suffix tokens are provided"
                    )
                q_s, k_s, v_s = self._project_qkv(1, xs[1])
                if (
                    rope_cos_sin is not None
                    and not self.pytorch_numerics
                    and len(rope_cos_sin) > 1
                    and rope_cos_sin[1] is not None
                ):
                    s_cos, s_sin = rope_cos_sin[1]
                    q_s_scaled = _apply_rope_with_cos_sin(
                        q_s, s_cos, s_sin, scale=q_scale
                    )
                    k_s = _apply_rope_with_cos_sin(k_s, s_cos, s_sin)
                else:
                    q_s = rope(q_s, positions=packed_prefix_metadata.suffix_positions)
                    k_s = rope(k_s, positions=packed_prefix_metadata.suffix_positions)
                    q_s_scaled = q_s * q_scale
            else:
                q_s_scaled = k_s = v_s = None

            k_p_s: torch.Tensor | None = None
            v_p_s: torch.Tensor | None = None
            if xs[1] is not None and (
                prefix_kv_grad_scale is not None or prefix_v_cads_gamma is not None
            ):
                k_p_s, v_p_s = _apply_suffix_prefix_kv_mods(
                    k_p,
                    v_p,
                    prefix_kv_grad_scale=prefix_kv_grad_scale,
                    prefix_v_cads_gamma=prefix_v_cads_gamma,
                )

            enc_p, enc_s = flash_attention_packed(
                q_p_scaled,
                k_p,
                v_p,
                q_s_scaled,
                k_s,
                v_s,
                packed_prefix_metadata,
                k_prefix_suffix=k_p_s,
                v_prefix_suffix=v_p_s,
            )
            out_p = self.o_proj[0](enc_p.reshape(1, enc_p.shape[1], -1))
            if enc_s is not None:
                out_s = self.o_proj[1](
                    enc_s.reshape(enc_s.shape[0], enc_s.shape[1], -1)
                )
                if return_prefix_kv:
                    return [out_p, out_s], None, (k_p, v_p)
                return [out_p, out_s], None

            if return_prefix_kv:
                return [out_p, None], None, (k_p, v_p)
            if not return_kv_cache:
                return [out_p, None], None

            batch_size = packed_prefix_metadata.batch_size
            prefix_len = packed_prefix_metadata.prefix_length
            kv_heads = k_p.shape[2]
            head_dim = k_p.shape[3]
            full_k = (
                k_p.new_zeros((batch_size * prefix_len, kv_heads, head_dim))
                .index_copy(
                    0, packed_prefix_metadata.flat_valid_indices, k_p.squeeze(0)
                )
                .reshape(batch_size, prefix_len, kv_heads, head_dim)
            )
            full_v = (
                v_p.new_zeros((batch_size * prefix_len, kv_heads, head_dim))
                .index_copy(
                    0, packed_prefix_metadata.flat_valid_indices, v_p.squeeze(0)
                )
                .reshape(batch_size, prefix_len, kv_heads, head_dim)
            )
            return [out_p, None], (full_k, full_v)

        dtype = next(x.dtype for x in xs if x is not None)

        q_parts, k_parts, v_parts = [], [], []
        for i, x in enumerate(xs):
            if x is None:
                q_parts.append(None)
                k_parts.append(None)
                v_parts.append(None)
                continue

            q, k, v = self._project_qkv(i, x, motor_lora=motor_lora)
            q_parts.append(q)
            k_parts.append(k)
            v_parts.append(v)

        # Concatenate along sequence dimension (dim=1) — matching JAX jnp.concatenate(axis=1)
        q = torch.cat([q for q in q_parts if q is not None], dim=1)
        k = torch.cat([k for k in k_parts if k is not None], dim=1)
        v = torch.cat([v for v in v_parts if v is not None], dim=1)

        # Apply RoPE
        if (
            rope_cos_sin is not None
            and not self.pytorch_numerics
            and rope_cos_sin[0] is not None
        ):
            d_cos, d_sin = rope_cos_sin[0]
            q = _apply_rope_with_cos_sin(q, d_cos, d_sin)
            k = _apply_rope_with_cos_sin(k, d_cos, d_sin)
        else:
            assert positions is not None
            q = rope(q, positions=positions)
            k = rope(k, positions=positions)

        # KV cache: concatenate along sequence dim
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = torch.cat([cache_k, k], dim=1)
            v = torch.cat([cache_v, v], dim=1)

        new_kv_cache = (k, v)

        if attn_mask is not None and attn_mask.dim() == 4:
            attn_mask = attn_mask[:, 0:1, :, :]

        K = self.num_kv_heads
        G = self.num_heads // K
        prefix_attn_probs: torch.Tensor | None = None

        has_suffix_kv_mod = (
            (prefix_kv_grad_scale is not None or prefix_v_cads_gamma is not None)
            and len(xs) == 2
            and xs[0] is not None
            and xs[1] is not None
            and kv_cache is None
        )
        if has_suffix_kv_mod:
            if (
                flash_attention_metadata is not None
                or return_prefix_attn_len is not None
            ):
                raise ValueError(
                    "Dense prefix_kv_grad_scale/prefix_v_cads_gamma requires eager/SDPA "
                    "or packed_prefix_metadata"
                )
            assert attn_mask is not None
            prefix_len = xs[0].shape[1]
            k_p_s, v_p_s = _apply_suffix_prefix_kv_mods(
                k[:, :prefix_len],
                v[:, :prefix_len],
                prefix_kv_grad_scale=prefix_kv_grad_scale,
                prefix_v_cads_gamma=prefix_v_cads_gamma,
            )
            k_for_s = torch.cat([k_p_s, k[:, prefix_len:]], dim=1)
            v_for_s = torch.cat([v_p_s, v[:, prefix_len:]], dim=1)
            q_p_h = q[:, :prefix_len].transpose(1, 2).float() * (self.head_dim**-0.5)
            k_p_h = (
                k[:, :prefix_len].transpose(1, 2).repeat_interleave(G, dim=1).float()
            )
            v_p_h = v[:, :prefix_len].transpose(1, 2).repeat_interleave(G, dim=1)
            mask_p = attn_mask[:, :, :prefix_len, :prefix_len].bool()
            logits_p = torch.matmul(q_p_h, k_p_h.transpose(-1, -2)).masked_fill(
                ~mask_p, -2.3819763e38
            )
            enc_p = (
                torch.matmul(F.softmax(logits_p, dim=-1).to(dtype), v_p_h.to(dtype))
                .transpose(1, 2)
                .contiguous()
            )
            q_s_h = q[:, prefix_len:].transpose(1, 2).float() * (self.head_dim**-0.5)
            k_s_h = k_for_s.transpose(1, 2).repeat_interleave(G, dim=1).float()
            v_s_h = v_for_s.transpose(1, 2).repeat_interleave(G, dim=1)
            mask_s = attn_mask[:, :, prefix_len:, :].bool()
            logits_s = torch.matmul(q_s_h, k_s_h.transpose(-1, -2)).masked_fill(
                ~mask_s, -2.3819763e38
            )
            enc_s = (
                torch.matmul(F.softmax(logits_s, dim=-1).to(dtype), v_s_h.to(dtype))
                .transpose(1, 2)
                .contiguous()
            )
            encoded = torch.cat([enc_p, enc_s], dim=1)
        elif return_prefix_attn_len is not None:
            if attn_mask is None:
                raise ValueError(
                    "return_prefix_attn_len requires a dense attn_mask "
                    "(use force_eager=True when preparing attention)."
                )
            q_h = q.transpose(1, 2).float() * (self.head_dim**-0.5)
            k_h = k.transpose(1, 2).repeat_interleave(G, dim=1).float()
            v_h = v.transpose(1, 2).repeat_interleave(G, dim=1)
            logits = torch.matmul(q_h, k_h.transpose(-1, -2))
            masked_logits = logits.masked_fill(~attn_mask.bool(), -2.3819763e38)
            probs_fp32 = F.softmax(masked_logits, dim=-1)
            encoded = (
                torch.matmul(probs_fp32.to(dtype), v_h.to(dtype))
                .transpose(1, 2)
                .contiguous()
            )
            prefix_attn_probs = probs_fp32[:, :, :, :return_prefix_attn_len]
        elif flash_attention_metadata is not None:
            q_s = q * (self.head_dim**-0.5)
            encoded = flash_attention(q_s, k, v, flash_attention_metadata)
        elif self.pytorch_numerics:
            query = q.transpose(1, 2)
            key = k.transpose(1, 2).repeat_interleave(self.num_query_groups, dim=1)
            value = v.transpose(1, 2).repeat_interleave(self.num_query_groups, dim=1)
            logits = torch.matmul(query, key.transpose(-1, -2)) * self.head_dim**-0.5
            additive_mask = torch.where(attn_mask, 0.0, -2.3819763e38)
            probs = F.softmax(logits + additive_mask, dim=-1, dtype=torch.float32).to(
                dtype
            )
            encoded = torch.matmul(probs, value).transpose(1, 2).contiguous()
        elif sdpa_attention_enabled():
            # Fused SDPA in (B, heads, T, H) layout with keys/values repeated per
            # query group. Selected per accelerator via Worker.accelerator_type so
            # rollout and training use the same attention backend.
            q_r = q.transpose(1, 2) * (self.head_dim**-0.5)
            k_r = k.transpose(1, 2).repeat_interleave(G, dim=1)
            v_r = v.transpose(1, 2).repeat_interleave(G, dim=1)
            keep = attn_mask.bool()
            has_keys = keep.any(dim=-1, keepdim=True)
            # The eager finite-mask path produces uniform attention for a
            # fully masked query. Zero its query and allow all keys to retain
            # that behavior, including zero query/key gradients for the row.
            q_r = q_r.masked_fill(~has_keys, 0)
            keep = keep | ~has_keys
            encoded = F.scaled_dot_product_attention(
                q_r, k_r, v_r, attn_mask=keep, scale=1.0
            )
            encoded = encoded.transpose(1, 2).reshape(
                q.shape[0], q.shape[1], K * G, self.head_dim
            )
        else:
            q_s = q * (self.head_dim**-0.5)
            q_r = q_s.reshape(q.shape[0], q.shape[1], K, G, self.head_dim)
            k_r = k.reshape(k.shape[0], k.shape[1], K, self.head_dim)
            v_r = v.reshape(v.shape[0], v.shape[1], K, self.head_dim)
            logits = torch.einsum("BTKGH,BSKH->BKGTS", q_r.float(), k_r.float())
            big_neg = -2.3819763e38
            mask_for_logits = attn_mask[:, :, None, :, :].expand_as(logits).bool()
            masked_logits = torch.where(
                mask_for_logits,
                logits,
                torch.tensor(big_neg, dtype=logits.dtype, device=logits.device),
            )
            probs = F.softmax(masked_logits, dim=-1).to(dtype)
            encoded = torch.einsum("BKGTS,BSKH->BTKGH", probs, v_r.to(dtype))
        encoded = encoded.reshape(
            encoded.shape[0], encoded.shape[1], self.num_heads, self.head_dim
        )
        # encoded: (B, T_total, num_heads, head_dim)

        # Split back to per-expert outputs
        outputs = []
        start = 0
        for i, x in enumerate(xs):
            if x is not None:
                end = start + x.shape[1]
                expert_in = encoded[:, start:end].reshape(x.shape[0], x.shape[1], -1)
                expert_out = self.o_proj[i](expert_in)
                if i == 0 and motor_lora is not None:
                    expert_out = expert_out + motor_lora.project_o(expert_in)
                outputs.append(expert_out)
                start = end
            else:
                outputs.append(None)

        if prefix_attn_probs is not None:
            return outputs, new_kv_cache, prefix_attn_probs
        if return_prefix_kv:
            if kv_cache is not None:
                raise ValueError("return_prefix_kv does not support kv_cache")
            if xs[0] is None:
                raise ValueError(
                    "return_prefix_kv requires non-None prefix tokens xs[0]"
                )
            prefix_len = xs[0].shape[1]
            return outputs, new_kv_cache, (k[:, :prefix_len], v[:, :prefix_len])
        return outputs, new_kv_cache


class FeedForward(nn.Module):
    """Feed forward module."""

    def __init__(self, features: int, hidden_dim: int, pytorch_numerics: bool = False):
        super().__init__()
        self.pytorch_numerics = pytorch_numerics
        self.features = features
        self.hidden_dim = hidden_dim
        self.w_gating = nn.Parameter(torch.empty(2, features, hidden_dim))
        self.w_linear = nn.Parameter(torch.empty(hidden_dim, features))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.w_gating[0], std=1.0 / math.sqrt(self.features))
        nn.init.normal_(self.w_gating[1], std=1.0 / math.sqrt(self.features))
        nn.init.normal_(self.w_linear, std=1.0 / math.sqrt(self.hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.pytorch_numerics:
            gate = F.linear(x, self.w_gating[0].T.contiguous().to(dtype))
            value = F.linear(x, self.w_gating[1].T.contiguous().to(dtype))
            return F.linear(
                F.gelu(gate, approximate="tanh") * value,
                self.w_linear.T.contiguous().to(dtype),
            )
        ff_gate = torch.matmul(x, self.w_gating[0].to(dtype))
        ff1 = torch.matmul(x, self.w_gating[1].to(dtype))
        activations = gelu_glu(ff_gate, ff1)
        outputs = torch.matmul(activations, self.w_linear.to(dtype))
        return outputs


class Block(nn.Module):
    """Transformer block with multi-expert attention and FFN."""

    def __init__(
        self,
        configs: Sequence[Config],
        pytorch_numerics: bool = False,
        adarms: Sequence[bool] | bool = False,
        dropout: float = 0.0,
        motor_lora_cfg: tuple[int, float] | None = None,
    ):
        super().__init__()
        self.configs = configs
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if isinstance(adarms, bool):
            adarms = [adarms] * len(configs)
        self.adarms = list(adarms)

        self.attn = Attention(configs, pytorch_numerics=pytorch_numerics)
        self.pre_attention_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=adarms[i]) for i, c in enumerate(configs)]
        )
        self.pre_ffw_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=adarms[i]) for i, c in enumerate(configs)]
        )

        # FFN: use LoRA version if lora config is present, else standard
        self.mlps = nn.ModuleList()
        for config in configs:
            lora_cfg = config.lora_configs.get("ffn")
            if lora_cfg is not None:
                if pytorch_numerics:
                    raise ValueError(
                        "OpenPI PyTorch numerics currently requires a non-LoRA model"
                    )
                self.mlps.append(
                    LoRAFeedForward(config.width, config.mlp_dim, lora_cfg)
                )
            else:
                self.mlps.append(
                    FeedForward(
                        config.width, config.mlp_dim, pytorch_numerics=pytorch_numerics
                    )
                )

        if motor_lora_cfg is not None:
            rank, alpha = motor_lora_cfg
            c0 = configs[0]
            self.motor_lora: MotorLayerLoRA | None = MotorLayerLoRA(
                width=c0.width,
                num_heads=c0.num_heads,
                num_kv_heads=c0.num_kv_heads,
                head_dim=c0.head_dim,
                rank=rank,
                alpha=alpha,
            )
        else:
            self.motor_lora = None

    def forward(
        self,
        xs: list[torch.Tensor | None],
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        positions: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        adarms_cond: list[torch.Tensor | None],
        skip_prefix_ffn: bool = False,
        prefix_requires_grad: bool = True,
        flash_attention_metadata: FlashAttentionMetadata | None = None,
        return_prefix_attn_len: int | None = None,
        skip_all_ffn: bool = False,
        packed_prefix_metadata: PackedPrefixAttentionMetadata | None = None,
        return_prefix_kv: bool = False,
        rope_cos_sin: tuple[tuple[torch.Tensor, torch.Tensor] | None, ...]
        | None = None,
        use_motor_lora: bool = False,
        return_kv_cache: bool = True,
        prefix_kv_grad_scale: torch.Tensor | None = None,
        prefix_v_cads_gamma: torch.Tensor | None = None,
    ) -> (
        tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor] | None]
        | tuple[
            list[torch.Tensor | None],
            tuple[torch.Tensor, torch.Tensor] | None,
            torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        ]
    ):
        """Forward pass.

        Args:
            xs: per-expert inputs
            kv_cache: optional KV cache
            positions: (B, T) position indices
            attn_mask: attention mask
            adarms_cond: per-expert adaptive RMS norm conditioning (None = regular)
            skip_prefix_ffn: Skip expert-0 outputs after attention.
            prefix_requires_grad: Track gradients through the expert-0 FFN.
            return_prefix_attn_len: If set, return differentiable prefix attention
                probabilities as a third tuple element.
            skip_all_ffn: Skip FFN for all experts after attention.
            packed_prefix_metadata: Optional packed valid-token prefix layout.

        Returns:
            ``(outputs, new_kv_cache)`` or ``(outputs, new_kv_cache, prefix_attn)``.
        """
        # Pre-attention norm
        pre_attn = []
        gates = []
        for i, x in enumerate(xs):
            if x is not None:
                x_norm, gate = self.pre_attention_norms[i](x, adarms_cond[i])
                pre_attn.append(x_norm)
                gates.append(gate)
            else:
                pre_attn.append(None)
                gates.append(None)

        # Attention
        active_motor_lora = self.motor_lora if use_motor_lora else None
        prefix_attn: torch.Tensor | None = None
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if return_prefix_attn_len is not None:
            post_attn, kv_cache, prefix_attn = self.attn(
                pre_attn,
                positions,
                attn_mask,
                kv_cache,
                flash_attention_metadata=flash_attention_metadata,
                packed_prefix_metadata=packed_prefix_metadata,
                return_prefix_attn_len=return_prefix_attn_len,
                rope_cos_sin=rope_cos_sin,
                motor_lora=active_motor_lora,
            )
        elif return_prefix_kv:
            post_attn, kv_cache, prefix_kv = self.attn(
                pre_attn,
                positions,
                attn_mask,
                kv_cache,
                flash_attention_metadata=flash_attention_metadata,
                packed_prefix_metadata=packed_prefix_metadata,
                return_prefix_kv=True,
                rope_cos_sin=rope_cos_sin,
                motor_lora=active_motor_lora,
                prefix_kv_grad_scale=prefix_kv_grad_scale,
                prefix_v_cads_gamma=prefix_v_cads_gamma,
            )
        else:
            post_attn, kv_cache = self.attn(
                pre_attn,
                positions,
                attn_mask,
                kv_cache,
                flash_attention_metadata=flash_attention_metadata,
                packed_prefix_metadata=packed_prefix_metadata,
                return_kv_cache=return_kv_cache,
                rope_cos_sin=rope_cos_sin,
                motor_lora=active_motor_lora,
                prefix_kv_grad_scale=prefix_kv_grad_scale,
                prefix_v_cads_gamma=prefix_v_cads_gamma,
            )

        if skip_all_ffn:
            if prefix_attn is not None:
                return xs, kv_cache, prefix_attn
            if prefix_kv is not None:
                return xs, kv_cache, prefix_kv
            return xs, kv_cache

        post_attn = [self.dropout(p) if p is not None else None for p in post_attn]

        # Gated residual for attention
        xs = [
            _gated_residual(x, y, gate)
            for x, y, gate in zip(xs, post_attn, gates, strict=True)
        ]

        # Pre-FFN norm
        out = []
        gates = []
        if skip_prefix_ffn:
            xs[0] = None
        elif not prefix_requires_grad and xs[0] is not None:
            xs[0] = xs[0].detach()

        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                with torch.set_grad_enabled(
                    torch.is_grad_enabled() and (i != 0 or prefix_requires_grad)
                ):
                    x_norm, gate = self.pre_ffw_norms[i](x, adarms_cond[i])
                    x_ffn = self.mlps[i](x_norm)
                    if i == 0 and active_motor_lora is not None:
                        x_ffn = x_ffn + active_motor_lora.project_mlp(x_norm)
                out.append(x_ffn)
                gates.append(gate)
            else:
                out.append(None)
                gates.append(None)

        # Dropout and gated residual for FFN
        out = [self.dropout(o) if o is not None else None for o in out]
        xs = [
            _gated_residual(x, y, gate)
            for x, y, gate in zip(xs, out, gates, strict=True)
        ]

        if prefix_attn is not None:
            return xs, kv_cache, prefix_attn
        if prefix_kv is not None:
            return xs, kv_cache, prefix_kv
        return xs, kv_cache


class Module(nn.Module):
    """Gemma transformer with multi-expert support."""

    def __init__(
        self,
        configs: Sequence[Config],
        pytorch_numerics: bool = False,
        embed_dtype: str = "bfloat16",
        adarms: Sequence[bool] | bool = False,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = True,
        motor_lora_cfg: tuple[int, float] | None = None,
    ):
        super().__init__()
        self.configs = configs
        self.pytorch_numerics = pytorch_numerics
        self.embed_dtype = _str_to_dtype(embed_dtype)
        if isinstance(adarms, bool):
            adarms = [adarms] * len(configs)
        self.adarms = list(adarms)

        self.embedder = Embedder(
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            embed_dim=configs[0].width,
        )

        self.layers = nn.ModuleList(
            [
                Block(
                    configs,
                    adarms=self.adarms,
                    pytorch_numerics=pytorch_numerics,
                    dropout=dropout,
                    motor_lora_cfg=motor_lora_cfg,
                )
                for _ in range(configs[0].depth)
            ]
        )

        self.final_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=self.adarms[i]) for i, c in enumerate(configs)]
        )

        self.gradient_checkpointing = use_gradient_checkpointing
        # Whether the activation checkpoint uses reentrant autograd. Configurable
        # via Pi0.gradient_checkpointing_enable(gradient_checkpointing_kwargs=...).
        self.gradient_checkpointing_use_reentrant = False

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed token indices."""
        return self.embedder(tokens).to(self.embed_dtype)

    def forward(
        self,
        embedded: Sequence[torch.Tensor | None],
        positions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        adarms_cond: Sequence[torch.Tensor | None] | None = None,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_prefix: bool = True,
        prefix_requires_grad: bool = True,
        flash_attention_metadata: FlashAttentionMetadata | None = None,
        packed_prefix_metadata: PackedPrefixAttentionMetadata | None = None,
        return_prefix_attn_layers: set[int] | None = None,
        return_prefix_attn_only: bool = False,
        return_prefix_kv_layers: set[int] | None = None,
        return_prefix_hidden_layer: int | None = None,
        stop_after_layer: int | None = None,
        use_motor_lora: bool = False,
        prefix_kv_grad_scale: torch.Tensor | None = None,
        prefix_v_cads_gamma: torch.Tensor | None = None,
    ) -> (
        tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]
        | tuple[
            list[torch.Tensor | None],
            tuple[torch.Tensor, torch.Tensor],
            dict[int, torch.Tensor]
            | dict[int, tuple[torch.Tensor, torch.Tensor]]
            | torch.Tensor
            | None,
        ]
        | tuple[
            list[torch.Tensor | None],
            tuple[torch.Tensor, torch.Tensor],
            dict[int, tuple[torch.Tensor, torch.Tensor]],
            torch.Tensor | None,
        ]
    ):
        """Full transformer forward pass.

        Args:
            embedded: list of embedded tokens, one per expert (or None)
            positions: (B, T) position indices (required unless packed_prefix_metadata is set)
            mask: Dense ``(B, T, S)`` visibility mask for eager attention.
            flash_attention_metadata: Packed sequence layout shared across layers.
            packed_prefix_metadata: Packed valid-token prefix layout shared across layers.
            adarms_cond: per-expert adaptive conditioning (or None)
            kv_cache: optional KV cache for inference
            return_prefix: Compute expert-0 outputs through the final FFN and norm.
            prefix_requires_grad: Track gradients through the final prefix outputs.
            return_prefix_attn_layers: Optional set of layer indices whose
                differentiable prefix attention probabilities ``(B, H, Q, K_prefix)``
                are returned as a third tuple element.
            return_prefix_attn_only: When True alongside ``return_prefix_attn_layers``,
                stop after the highest requested layer and skip its FFN and final
                norms so every executed module stays in the backward graph.

        Returns:
            ``(outputs, new_kv_cache)`` when ``return_prefix_attn_layers is None``,
            otherwise ``(outputs, new_kv_cache, prefix_attn_maps)``.
        """
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)
        if return_prefix_attn_layers is not None and (
            return_prefix_kv_layers is not None
            or return_prefix_hidden_layer is not None
        ):
            raise ValueError(
                "return_prefix_attn_layers is mutually exclusive with "
                "return_prefix_kv_layers and return_prefix_hidden_layer"
            )
        if return_prefix_hidden_layer is not None and not (
            0 <= return_prefix_hidden_layer < len(self.layers)
        ):
            raise ValueError(
                f"Expected 0 <= return_prefix_hidden_layer < {len(self.layers)}, "
                f"got {return_prefix_hidden_layer}"
            )
        if stop_after_layer is not None and not (
            0 <= stop_after_layer < len(self.layers)
        ):
            raise ValueError(
                f"Expected 0 <= stop_after_layer < {len(self.layers)}, "
                f"got {stop_after_layer}"
            )
        if (
            return_prefix_hidden_layer is not None
            and stop_after_layer is not None
            and return_prefix_hidden_layer > stop_after_layer
        ):
            raise ValueError(
                f"return_prefix_hidden_layer={return_prefix_hidden_layer} exceeds "
                f"stop_after_layer={stop_after_layer}"
            )

        if (
            sum(
                x is not None
                for x in (mask, flash_attention_metadata, packed_prefix_metadata)
            )
            != 1
        ):
            raise ValueError(
                "Provide exactly one of visibility mask, FlashAttention metadata, "
                "or packed prefix metadata"
            )
        if mask is not None:
            mask = mask.unsqueeze(1)

        xs = list(embedded)

        if packed_prefix_metadata is None:
            if positions is None:
                raise ValueError(
                    "positions is required when packed_prefix_metadata is None"
                )
        else:
            if use_motor_lora:
                raise ValueError(
                    "packed_prefix_metadata does not support use_motor_lora"
                )
            if kv_cache is not None:
                raise ValueError("packed_prefix_metadata does not support kv_cache")
            if return_prefix:
                raise ValueError("packed_prefix_metadata requires return_prefix=False")
            if return_prefix_attn_layers is not None:
                raise ValueError(
                    "packed_prefix_metadata does not support return_prefix_attn_layers"
                )
            if len(xs) != 2:
                raise ValueError(
                    f"packed_prefix_metadata requires 2 experts, got {len(xs)}"
                )
            if self.adarms[0] or adarms_cond[0] is not None:
                raise ValueError(
                    "packed_prefix_metadata requires non-adaptive expert 0 "
                    "(adarms[0]=False and adarms_cond[0]=None)"
                )
            if xs[0] is None or xs[0].ndim != 3 or xs[0].shape[0] != 1:
                raise ValueError(
                    "packed_prefix_metadata requires xs[0] with shape (1, N_valid, D)"
                )

        # Cast all embedded tokens to embed_dtype, matching JAX:
        #   embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)
        xs = [e.to(self.embed_dtype) if e is not None else None for e in xs]

        # KV cache: per-layer cache for inference. During training, no cache is used.
        # In JAX's nn.scan, each layer gets its own element from the cache list.
        # We replicate this with per-layer caches.
        if kv_cache is None:
            layer_kv_caches = [None] * len(self.layers)
        else:
            layer_kv_caches = (
                list(kv_cache)
                if isinstance(kv_cache, list | tuple)
                else [kv_cache] * len(self.layers)
            )

        prefix_attn_maps: dict[int, torch.Tensor] | None = (
            {} if return_prefix_attn_layers is not None else None
        )
        prefix_kv_maps: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
            {} if return_prefix_kv_layers is not None else None
        )
        prefix_hidden: torch.Tensor | None = None
        max_layer_idx = (
            max(return_prefix_attn_layers)
            if (return_prefix_attn_only and return_prefix_attn_layers)
            else len(self.layers) - 1
        )
        if stop_after_layer is not None:
            max_layer_idx = min(max_layer_idx, int(stop_after_layer))

        # Precompute RoPE (cos, sin) once per forward instead of recomputing per layer.
        rope_cos_sin: tuple[tuple[torch.Tensor, torch.Tensor] | None, ...] | None = None
        if not self.pytorch_numerics:
            head_dim = self.configs[0].head_dim
            if packed_prefix_metadata is not None:
                p_cs = _compute_rope_cos_sin(
                    packed_prefix_metadata.prefix_positions, head_dim
                )
                s_cs = (
                    _compute_rope_cos_sin(
                        packed_prefix_metadata.suffix_positions, head_dim
                    )
                    if (
                        xs[1] is not None
                        and packed_prefix_metadata.suffix_positions is not None
                    )
                    else None
                )
                rope_cos_sin = (p_cs, s_cs)
            elif positions is not None:
                rope_cos_sin = (_compute_rope_cos_sin(positions, head_dim),)

        new_layer_kv_caches = []
        for i, layer in enumerate(self.layers):
            if i > max_layer_idx:
                break
            layer_kv = layer_kv_caches[i] if i < len(layer_kv_caches) else None
            skip_prefix_ffn = (
                not return_prefix
                and i == len(self.layers) - 1
                and return_prefix_hidden_layer != i
            )
            layer_prefix_grad = prefix_requires_grad or i != len(self.layers) - 1
            want_attn = (
                return_prefix_attn_layers is not None and i in return_prefix_attn_layers
            )
            want_kv = (
                return_prefix_kv_layers is not None and i in return_prefix_kv_layers
            )
            attn_prefix_len: int | None = None
            if want_attn:
                if layer_kv is not None:
                    attn_prefix_len = int(layer_kv[0].shape[1])
                elif xs[0] is not None:
                    attn_prefix_len = int(xs[0].shape[1])
                else:
                    raise ValueError(
                        f"Cannot determine prefix_len for layer {i} without kv_cache or prefix tokens."
                    )
            skip_all_ffn = return_prefix_attn_only and i == max_layer_idx

            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                layer_out = torch.utils.checkpoint.checkpoint(
                    layer,
                    xs,
                    layer_kv,
                    positions,
                    mask,
                    adarms_cond,
                    skip_prefix_ffn,
                    layer_prefix_grad,
                    flash_attention_metadata,
                    attn_prefix_len,
                    skip_all_ffn,
                    packed_prefix_metadata,
                    want_kv,
                    rope_cos_sin,
                    use_motor_lora,
                    stop_after_layer is None,
                    prefix_kv_grad_scale,
                    prefix_v_cads_gamma,
                    use_reentrant=self.gradient_checkpointing_use_reentrant,
                )
            elif (
                attn_prefix_len is not None
                or skip_all_ffn
                or want_kv
                or stop_after_layer is not None
                or prefix_kv_grad_scale is not None
                or prefix_v_cads_gamma is not None
            ):
                layer_out = layer(
                    xs,
                    layer_kv,
                    positions,
                    mask,
                    adarms_cond,
                    skip_prefix_ffn,
                    layer_prefix_grad,
                    flash_attention_metadata,
                    attn_prefix_len,
                    skip_all_ffn,
                    packed_prefix_metadata,
                    want_kv,
                    rope_cos_sin,
                    use_motor_lora,
                    stop_after_layer is None,
                    prefix_kv_grad_scale,
                    prefix_v_cads_gamma,
                )
            else:
                layer_out = layer(
                    xs,
                    layer_kv,
                    positions,
                    mask,
                    adarms_cond,
                    skip_prefix_ffn,
                    layer_prefix_grad,
                    flash_attention_metadata,
                    None,
                    False,
                    packed_prefix_metadata,
                    False,
                    rope_cos_sin,
                    use_motor_lora,
                )
            if attn_prefix_len is not None:
                xs, new_kv, prefix_attn = layer_out
                assert prefix_attn_maps is not None
                prefix_attn_maps[i] = prefix_attn
            elif want_kv:
                xs, new_kv, prefix_kv = layer_out
                assert prefix_kv_maps is not None
                prefix_kv_maps[i] = prefix_kv
            else:
                xs, new_kv = layer_out
            if (
                return_prefix_hidden_layer is not None
                and i == return_prefix_hidden_layer
            ):
                prefix_hidden = xs[0]
            new_layer_kv_caches.append(new_kv)

        # Return the list of per-layer KV caches
        kv_cache = tuple(new_layer_kv_caches)

        if return_prefix_attn_only and prefix_attn_maps is not None:
            return [None] * len(self.configs), kv_cache, prefix_attn_maps

        if stop_after_layer is not None:
            empty_out: list[torch.Tensor | None] = [None] * len(self.configs)
            if prefix_kv_maps is not None and return_prefix_hidden_layer is not None:
                return empty_out, kv_cache, prefix_kv_maps, prefix_hidden
            if prefix_kv_maps is not None:
                return empty_out, kv_cache, prefix_kv_maps
            if return_prefix_hidden_layer is not None:
                return empty_out, kv_cache, prefix_hidden
            return empty_out, kv_cache

        # Final norm
        outputs = []
        for i in range(len(self.configs)):
            if xs[i] is not None and i < len(self.final_norms):
                with torch.set_grad_enabled(
                    torch.is_grad_enabled() and (i != 0 or prefix_requires_grad)
                ):
                    out, _ = self.final_norms[i](xs[i], adarms_cond[i])
                outputs.append(out)
            else:
                outputs.append(None)

        if prefix_attn_maps is not None:
            return outputs, kv_cache, prefix_attn_maps
        if prefix_kv_maps is not None and return_prefix_hidden_layer is not None:
            return outputs, kv_cache, prefix_kv_maps, prefix_hidden
        if prefix_kv_maps is not None:
            return outputs, kv_cache, prefix_kv_maps
        if return_prefix_hidden_layer is not None:
            return outputs, kv_cache, prefix_hidden
        return outputs, kv_cache


def _apply_rope_pytorch(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Match Transformers Gemma's rounded sine/cosine and rotary products."""
    dim = x.shape[-1]
    inv_freq = 1.0 / (
        max_wavelength ** (torch.arange(0, dim, 2, device=x.device).float() / dim)
    )
    # OpenPI casts the rotary frequency buffer with the backbone, then upcasts it.
    inv_freq = inv_freq.to(x.dtype).float()
    freq = (
        inv_freq[None, :, None].expand(x.shape[0], -1, 1)
        @ positions[:, None, :].float()
    ).transpose(1, 2)
    angles = torch.cat((freq, freq), dim=-1)[:, :, None, :]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _compute_rope_cos_sin(
    positions: torch.Tensor, head_dim: int, max_wavelength: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fp32 ``(cos, sin)`` tables once per forward pass for reuse across layers."""
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=positions.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]  # (B, T, 1, head_dim//2)
    return torch.cos(radians), torch.sin(radians)


def _apply_rope_cs_eager(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    res = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return res.to(x.dtype)


def _apply_rope_cs_scaled_eager(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale: float
) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    res = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return res.to(x.dtype) * scale


_apply_rope_cs_compiled = torch.compile(_apply_rope_cs_eager, dynamic=True)
_apply_rope_cs_scaled_compiled = torch.compile(
    _apply_rope_cs_scaled_eager, dynamic=True
)


def _apply_rope_with_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    if scale is None:
        fn = (
            _apply_rope_cs_compiled if torch_compile_enabled() else _apply_rope_cs_eager
        )
        return fn(x, cos, sin)
    fn_s = (
        _apply_rope_cs_scaled_compiled
        if torch_compile_enabled()
        else _apply_rope_cs_scaled_eager
    )
    return fn_s(x, cos, sin, scale)


def _apply_rope_eager(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Apply RoPE to input tensor."""
    cos, sin = _compute_rope_cos_sin(
        positions, x.shape[-1], max_wavelength=max_wavelength
    )
    return _apply_rope_cs_eager(x, cos, sin)


_apply_rope_compiled = torch.compile(_apply_rope_eager, dynamic=True)


def _apply_rope(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    fn = _apply_rope_compiled if torch_compile_enabled() else _apply_rope_eager
    return fn(x, positions=positions, max_wavelength=max_wavelength)


def _fused_gated_residual_eager(x, y, gate):
    """Fuse the gated residual ``x + y * gate`` into a single kernel."""
    return x + y * gate


_fused_gated_residual_compiled = torch.compile(
    _fused_gated_residual_eager, dynamic=True
)


def _fused_gated_residual(x, y, gate):
    fn = (
        _fused_gated_residual_compiled
        if torch_compile_enabled()
        else _fused_gated_residual_eager
    )
    return fn(x, y, gate)


def _gated_residual(x, y, gate):
    if x is None:
        return None
    if gate is None:
        return x + y
    return _fused_gated_residual(x, y, gate)
