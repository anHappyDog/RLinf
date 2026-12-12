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

"""FlashAttention packing for Pi0.5 prefix/suffix attention."""

from __future__ import annotations

import dataclasses

import torch

from rlinf.utils.flash_attention import flash_attention_varlen


@dataclasses.dataclass(frozen=True)
class _Block:
    query_indices: torch.Tensor
    key_indices: torch.Tensor
    query_cu_seqlens: torch.Tensor
    key_cu_seqlens: torch.Tensor
    max_query_length: int
    max_key_length: int


@dataclasses.dataclass(frozen=True)
class FlashAttentionMetadata:
    """Per-forward packing shared by all Gemma layers."""

    blocks: tuple[_Block, ...]
    valid_queries: torch.Tensor
    has_invalid_queries: bool
    # One block covers every query in its original order.
    full_query: bool
    backend: str = "flash_attention_2"


def _cu_seqlens(valid: torch.Tensor) -> torch.Tensor:
    counts = valid.sum(dim=-1, dtype=torch.int32)
    return torch.cat([counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)])


def prepare_flash_attention(
    prefix_mask: torch.Tensor,
    suffix_length: int,
    *,
    cached: bool = False,
    backend: str = "flash_attention_2",
    suffix_prefix_mask: torch.Tensor | None = None,
) -> FlashAttentionMetadata:
    """Pack Pi0.5 attention directly from token validity and suffix length.

    Args:
        prefix_mask: Boolean prefix token validity with shape ``[batch, prefix]``.
        suffix_length: Number of suffix tokens, all of which are valid.
        cached: Query only the suffix against a previously computed prefix cache.
        backend: Explicit FlashAttention-2 or FlashAttention-3 implementation.
        suffix_prefix_mask: Optional boolean ``[batch, prefix]`` mask restricting
            which prefix keys suffix queries may attend to while keeping prefix
            self-attention intact.

    Returns:
        Packing indices and cumulative lengths reused across layers.
    """
    if prefix_mask.dtype != torch.bool or prefix_mask.ndim != 2:
        raise ValueError("FlashAttention expects a boolean [batch, prefix] mask")
    if suffix_prefix_mask is not None and (
        suffix_prefix_mask.dtype != torch.bool
        or suffix_prefix_mask.shape != prefix_mask.shape
    ):
        raise ValueError(
            "suffix_prefix_mask must be a boolean tensor matching prefix_mask shape "
            f"{tuple(prefix_mask.shape)}, got {suffix_prefix_mask.dtype} "
            f"{tuple(suffix_prefix_mask.shape)}"
        )
    batch, prefix_length = prefix_mask.shape
    key_length = prefix_length + suffix_length
    if suffix_length < 0 or key_length == 0 or (cached and suffix_length == 0):
        raise ValueError("FlashAttention requires nonempty query and key sequences")

    suffix_mask = prefix_mask.new_ones((batch, suffix_length))
    valid_keys = torch.cat([prefix_mask, suffix_mask], dim=1)
    prefix_cu_seqlens = _cu_seqlens(prefix_mask)
    suffix_cu_seqlens = (
        torch.arange(batch + 1, dtype=torch.int32, device=prefix_mask.device)
        * suffix_length
    )
    blocks = []
    if not cached and prefix_length:
        rows, columns = prefix_mask.nonzero(as_tuple=True)
        prefix_indices = rows * key_length + columns
        blocks.append(
            _Block(
                query_indices=prefix_indices,
                key_indices=prefix_indices,
                query_cu_seqlens=prefix_cu_seqlens,
                key_cu_seqlens=prefix_cu_seqlens,
                max_query_length=prefix_length,
                max_key_length=prefix_length,
            )
        )
    if suffix_length:
        if cached:
            suffix_indices = torch.arange(
                batch * suffix_length, device=prefix_mask.device
            )
        else:
            suffix_indices = (
                torch.arange(batch, device=prefix_mask.device)[:, None] * key_length
                + prefix_length
                + torch.arange(suffix_length, device=prefix_mask.device)
            ).flatten()
        if suffix_prefix_mask is None:
            suffix_valid_keys = valid_keys
            suffix_prefix_cu_seqlens = prefix_cu_seqlens
        else:
            suffix_valid_keys = torch.cat([suffix_prefix_mask, suffix_mask], dim=1)
            suffix_prefix_cu_seqlens = _cu_seqlens(suffix_prefix_mask)
        blocks.append(
            _Block(
                query_indices=suffix_indices,
                key_indices=suffix_valid_keys.flatten().nonzero(as_tuple=True)[0],
                query_cu_seqlens=suffix_cu_seqlens,
                key_cu_seqlens=suffix_prefix_cu_seqlens + suffix_cu_seqlens,
                max_query_length=suffix_length,
                max_key_length=key_length,
            )
        )
    valid_queries = suffix_mask if cached else valid_keys
    query_count = sum(block.query_indices.numel() for block in blocks)
    return FlashAttentionMetadata(
        tuple(blocks),
        valid_queries,
        query_count != valid_queries.numel(),
        len(blocks) == 1 and query_count == valid_queries.numel(),
        backend,
    )


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: FlashAttentionMetadata,
) -> torch.Tensor:
    """Attend with pre-scaled queries while preserving masked-query semantics.

    Q/K/V use ``[batch, tokens, heads, head_dim]`` layout. Queries have already
    been scaled in their original dtype, matching the eager reference.
    """
    if query.device.type != "cuda" or query.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("FlashAttention requires CUDA FP16 or BF16 Q/K/V tensors")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("FlashAttention requires matching Q/K/V dtypes")

    batch, query_length, heads, head_dim = query.shape
    key_length, kv_heads = key.shape[1:3]
    flat_query = query.reshape(-1, heads, head_dim)
    flat_key = key.reshape(-1, kv_heads, head_dim)
    flat_value = value.reshape(-1, kv_heads, head_dim)
    output = None if metadata.full_query else torch.zeros_like(flat_query)
    if not any(block.query_indices.numel() for block in metadata.blocks):
        # Eager still materializes zero Q/K gradients for a fully masked batch.
        output = flat_query * 0 + flat_key.sum(dtype=torch.float32).to(query.dtype) * 0
    for block in metadata.blocks:
        if block.query_indices.numel() == 0:
            continue
        packed = flash_attention_varlen(
            flat_query if metadata.full_query else flat_query[block.query_indices],
            flat_key[block.key_indices],
            flat_value[block.key_indices],
            block.query_cu_seqlens,
            block.key_cu_seqlens,
            block.max_query_length,
            block.max_key_length,
            backend=metadata.backend,
            softmax_scale=1.0,
        )
        if metadata.full_query:
            return packed.reshape(batch, query_length, heads, head_dim)
        output.index_copy_(0, block.query_indices, packed)
    output = output.reshape(batch, query_length, heads, head_dim)
    if not metadata.has_invalid_queries:
        return output

    # Finite masked logits in eager attention produce uniform values, not zeros.
    weights = value.new_full((batch, key_length), 1.0 / key_length)
    uniform = torch.einsum("bs,bskd->bkd", weights, value)
    uniform = uniform.repeat_interleave(heads // kv_heads, dim=1)
    return torch.where(
        metadata.valid_queries[:, :, None, None], output, uniform[:, None]
    )


@dataclasses.dataclass(frozen=True)
class PackedPrefixAttentionMetadata:
    """Per-forward metadata for packed valid-token prefix execution."""

    batch_size: int
    prefix_length: int
    suffix_length: int
    flat_valid_indices: torch.Tensor
    prefix_positions: torch.Tensor
    suffix_positions: torch.Tensor | None
    prefix_cu_seqlens: torch.Tensor
    max_prefix_length: int
    suffix_cu_seqlens: torch.Tensor | None
    joint_cu_seqlens: torch.Tensor | None
    joint_kv_gather_indices: torch.Tensor | None
    max_joint_length: int
    backend: str = "flash_attention_2"


def prepare_packed_prefix_attention(
    prefix_mask: torch.Tensor,
    suffix_len: int,
    *,
    backend: str = "flash_attention_2",
    suffix_prefix_mask: torch.Tensor | None = None,
    allow_full_valid: bool = False,
) -> PackedPrefixAttentionMetadata | None:
    """Build packed valid-token prefix metadata for Pi0.5 FlashAttention.

    Returns ``None`` when all prefix tokens are valid or none are valid so the
    caller can fall back to the dense attention path without extra work.
    """
    if prefix_mask.dtype != torch.bool or prefix_mask.ndim != 2:
        raise ValueError(
            "Packed prefix attention expects a boolean [batch, prefix] mask"
        )
    batch, prefix_length = prefix_mask.shape
    if batch <= 0 or prefix_length <= 0 or suffix_len < 0:
        raise ValueError(
            "Packed prefix attention requires positive batch/prefix lengths and "
            f"non-negative suffix_len; got batch={batch}, prefix={prefix_length}, "
            f"suffix_len={suffix_len}"
        )
    if suffix_prefix_mask is not None and (
        suffix_prefix_mask.dtype != torch.bool
        or suffix_prefix_mask.shape != prefix_mask.shape
    ):
        raise ValueError(
            "suffix_prefix_mask must be a boolean tensor matching prefix_mask shape "
            f"{tuple(prefix_mask.shape)}, got {suffix_prefix_mask.dtype} "
            f"{tuple(suffix_prefix_mask.shape)}"
        )

    device = prefix_mask.device
    flat_valid_indices = (
        prefix_mask.reshape(-1)
        .nonzero(as_tuple=False)
        .squeeze(-1)
        .to(dtype=torch.int64)
    )
    prefix_counts = prefix_mask.sum(dim=1, dtype=torch.int64)
    max_prefix_tensor = prefix_counts.max()
    zero_i64 = torch.zeros((), dtype=torch.int64, device=device)

    if suffix_len > 0:
        vis_counts = (
            suffix_prefix_mask.sum(dim=1, dtype=torch.int64)
            if suffix_prefix_mask is not None
            else prefix_counts
        )
        joint_lens = vis_counts + suffix_len
        max_joint_tensor = joint_lens.max()
    else:
        vis_counts = None
        joint_lens = None
        max_joint_tensor = zero_i64

    bad_subset_tensor = (
        (suffix_prefix_mask & ~prefix_mask).any().to(dtype=torch.int64)
        if suffix_prefix_mask is not None
        else zero_i64
    )

    max_prefix_length, max_joint_length, bad_subset = torch.stack(
        [max_prefix_tensor, max_joint_tensor, bad_subset_tensor]
    ).tolist()
    if bad_subset:
        raise ValueError(
            "suffix_prefix_mask cannot enable tokens disabled in prefix_mask"
        )

    n_valid = int(flat_valid_indices.numel())
    if n_valid == 0 or (not allow_full_valid and n_valid == batch * prefix_length):
        return None

    suffix_mask = prefix_mask.new_ones((batch, suffix_len))
    valid = torch.cat([prefix_mask, suffix_mask], dim=-1)
    positions = valid.int().cumsum(dim=-1) - 1
    prefix_positions = (
        positions[:, :prefix_length].reshape(-1)[flat_valid_indices].unsqueeze(0)
    )
    suffix_positions = positions[:, prefix_length:] if suffix_len > 0 else None

    prefix_cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    prefix_cu_seqlens[1:] = prefix_counts.cumsum(0).to(dtype=torch.int32)

    if suffix_len == 0:
        return PackedPrefixAttentionMetadata(
            batch_size=batch,
            prefix_length=prefix_length,
            suffix_length=0,
            flat_valid_indices=flat_valid_indices,
            prefix_positions=prefix_positions,
            suffix_positions=None,
            prefix_cu_seqlens=prefix_cu_seqlens,
            max_prefix_length=int(max_prefix_length),
            suffix_cu_seqlens=None,
            joint_cu_seqlens=None,
            joint_kv_gather_indices=None,
            max_joint_length=0,
            backend=backend,
        )

    assert vis_counts is not None and joint_lens is not None
    p_rows = flat_valid_indices // prefix_length
    if suffix_prefix_mask is None:
        vis_p_idx = torch.arange(n_valid, device=device, dtype=torch.int64)
        vis_p_rows = p_rows
    else:
        keep_mask = suffix_prefix_mask.reshape(-1)[flat_valid_indices]
        vis_p_idx = keep_mask.nonzero(as_tuple=False).squeeze(-1).to(dtype=torch.int64)
        vis_p_rows = p_rows[vis_p_idx]

    vis_cu = torch.zeros(batch + 1, dtype=torch.int64, device=device)
    vis_cu[1:] = vis_counts.cumsum(0)

    joint_cu64 = torch.zeros(batch + 1, dtype=torch.int64, device=device)
    joint_cu64[1:] = joint_lens.cumsum(0)
    joint_cu_seqlens = joint_cu64.to(dtype=torch.int32)
    suffix_cu_seqlens = (
        torch.arange(batch + 1, dtype=torch.int32, device=device) * suffix_len
    )

    n_vis = int(vis_p_idx.numel())
    joint_kv_gather_indices = torch.empty(
        n_vis + batch * suffix_len, dtype=torch.int64, device=device
    )
    if n_vis > 0:
        local_p = (
            torch.arange(n_vis, device=device, dtype=torch.int64) - vis_cu[vis_p_rows]
        )
        p_dst = joint_cu64[vis_p_rows] + local_p
        joint_kv_gather_indices[p_dst] = vis_p_idx

    s_dst = (
        joint_cu64[:batch, None]
        + vis_counts[:, None]
        + torch.arange(suffix_len, device=device, dtype=torch.int64)[None, :]
    ).reshape(-1)
    joint_kv_gather_indices[s_dst] = n_valid + torch.arange(
        batch * suffix_len, device=device, dtype=torch.int64
    )

    return PackedPrefixAttentionMetadata(
        batch_size=batch,
        prefix_length=prefix_length,
        suffix_length=suffix_len,
        flat_valid_indices=flat_valid_indices,
        prefix_positions=prefix_positions,
        suffix_positions=suffix_positions,
        prefix_cu_seqlens=prefix_cu_seqlens,
        max_prefix_length=int(max_prefix_length),
        suffix_cu_seqlens=suffix_cu_seqlens,
        joint_cu_seqlens=joint_cu_seqlens,
        joint_kv_gather_indices=joint_kv_gather_indices,
        max_joint_length=int(max_joint_length),
        backend=backend,
    )


def flash_attention_packed(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_suffix: torch.Tensor | None,
    k_suffix: torch.Tensor | None,
    v_suffix: torch.Tensor | None,
    metadata: PackedPrefixAttentionMetadata,
    *,
    k_prefix_suffix: torch.Tensor | None = None,
    v_prefix_suffix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run varlen FlashAttention on packed prefix and optional dense suffix Q/K/V.

    Prefix tensors have shape ``[1, N_valid, heads, head_dim]`` and optional
    suffix tensors have shape ``[B, S, heads, head_dim]``. Queries are already
    pre-scaled in their original dtype.
    """
    if q_prefix.device.type != "cuda" or q_prefix.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError(
            "flash_attention_packed requires CUDA FP16 or BF16 prefix Q/K/V tensors"
        )
    if (
        k_prefix.device != q_prefix.device
        or v_prefix.device != q_prefix.device
        or k_prefix.dtype != q_prefix.dtype
        or v_prefix.dtype != q_prefix.dtype
    ):
        raise ValueError(
            "flash_attention_packed requires matching device and dtype across prefix Q/K/V"
        )
    if (
        q_prefix.ndim != 4
        or q_prefix.shape[0] != 1
        or q_prefix.shape[1] != metadata.flat_valid_indices.numel()
        or k_prefix.shape[:2] != q_prefix.shape[:2]
        or v_prefix.shape != k_prefix.shape
    ):
        raise ValueError(
            "flash_attention_packed prefix Q/K/V shapes do not match metadata"
        )
    if not ((q_suffix is None) == (k_suffix is None) == (v_suffix is None)):
        raise ValueError(
            "q_suffix, k_suffix, and v_suffix must either all be provided or all be None"
        )

    q_p = q_prefix.squeeze(0)
    k_p = k_prefix.squeeze(0)
    v_p = v_prefix.squeeze(0)
    enc_p = flash_attention_varlen(
        q_p,
        k_p,
        v_p,
        metadata.prefix_cu_seqlens,
        metadata.prefix_cu_seqlens,
        metadata.max_prefix_length,
        metadata.max_prefix_length,
        backend=metadata.backend,
        softmax_scale=1.0,
    ).unsqueeze(0)

    if q_suffix is None:
        return enc_p, None

    assert k_suffix is not None and v_suffix is not None
    if (
        metadata.suffix_length <= 0
        or metadata.suffix_cu_seqlens is None
        or metadata.joint_cu_seqlens is None
        or metadata.joint_kv_gather_indices is None
    ):
        raise ValueError(
            "flash_attention_packed received suffix tensors but metadata has no suffix layout"
        )
    if (
        q_suffix.device != q_prefix.device
        or k_suffix.device != q_prefix.device
        or v_suffix.device != q_prefix.device
        or q_suffix.dtype != q_prefix.dtype
        or k_suffix.dtype != q_prefix.dtype
        or v_suffix.dtype != q_prefix.dtype
    ):
        raise ValueError(
            "flash_attention_packed requires suffix Q/K/V on the same CUDA device and dtype as prefix"
        )
    if (
        q_suffix.ndim != 4
        or q_suffix.shape[0] != metadata.batch_size
        or q_suffix.shape[1] != metadata.suffix_length
        or k_suffix.shape[:2] != q_suffix.shape[:2]
        or v_suffix.shape != k_suffix.shape
    ):
        raise ValueError(
            "flash_attention_packed suffix Q/K/V shapes do not match metadata"
        )

    batch, suffix_len, heads, head_dim = q_suffix.shape
    kv_heads = k_suffix.shape[2]
    q_s = q_suffix.reshape(batch * suffix_len, heads, head_dim)
    k_s = k_suffix.reshape(batch * suffix_len, kv_heads, head_dim)
    v_s = v_suffix.reshape(batch * suffix_len, kv_heads, head_dim)
    k_p_s = k_prefix_suffix.squeeze(0) if k_prefix_suffix is not None else k_p
    v_p_s = v_prefix_suffix.squeeze(0) if v_prefix_suffix is not None else v_p
    joint_k = torch.cat([k_p_s, k_s], dim=0)[metadata.joint_kv_gather_indices]
    joint_v = torch.cat([v_p_s, v_s], dim=0)[metadata.joint_kv_gather_indices]
    enc_s = flash_attention_varlen(
        q_s,
        joint_k,
        joint_v,
        metadata.suffix_cu_seqlens,
        metadata.joint_cu_seqlens,
        suffix_len,
        metadata.max_joint_length,
        backend=metadata.backend,
        softmax_scale=1.0,
    ).reshape(batch, suffix_len, heads, head_dim)
    return enc_p, enc_s
