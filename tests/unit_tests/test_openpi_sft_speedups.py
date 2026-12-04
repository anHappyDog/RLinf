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

"""Unit tests for Pi0.5 SFT speedups (Opt 1 packed prefix, Opt 2 compile, Opt 4b H2D)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlinf.models.embodiment.openpi.modules import gemma, model
from rlinf.models.embodiment.openpi.modules.flash_attention import (
    flash_attention_packed,
    prepare_flash_attention,
    prepare_packed_prefix_attention,
)
from rlinf.models.embodiment.openpi.modules.utils import (
    gelu_glu,
    set_torch_compile,
    torch_compile_enabled,
)
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config


def _has_cuda_fa2() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return True


requires_cuda_fa2 = pytest.mark.skipif(
    not _has_cuda_fa2(), reason="Requires CUDA and flash_attn"
)


def _make_dual_gemma(
    *,
    dtype: torch.dtype,
    num_heads: int = 8,
    num_kv_heads: int = 1,
    depth: int = 3,
    width_prefix: int = 64,
    width_suffix: int = 32,
    head_dim: int = 16,
    adarms: tuple[bool, bool] = (False, True),
    use_gradient_checkpointing: bool = False,
    seed: int = 42,
    device: str | torch.device = "cuda",
) -> gemma.Module:
    torch.manual_seed(seed)
    embed_dtype_str = {
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float32: "float32",
    }[dtype]
    cfg_prefix = gemma.Config(
        width=width_prefix,
        depth=depth,
        mlp_dim=width_prefix * 2,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cfg_suffix = gemma.Config(
        width=width_suffix,
        depth=depth,
        mlp_dim=width_suffix * 2,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    mod = gemma.Module(
        configs=[cfg_prefix, cfg_suffix],
        embed_dtype=embed_dtype_str,
        adarms=list(adarms),
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    # Give RMSNorm non-trivial scales and adaRMS non-zero weights so every path is exercised.
    with torch.no_grad():
        for name, param in mod.named_parameters():
            if "scale" in name:
                param.uniform_(-0.2, 0.2)
            elif "ada_modulation.weight" in name:
                param.normal_(std=0.05)
            elif "ada_modulation.bias" in name:
                param.uniform_(-0.1, 0.1)
    mod = mod.to(device=device, dtype=dtype)
    # Keep RMSNorm parameters in fp32 to mirror real Pi0.5 FSDP/mixed-precision setup.
    for sub in mod.modules():
        if isinstance(sub, gemma.RMSNorm) and not sub.adaptive:
            sub.scale.data = sub.scale.data.float()
    return mod


def _dense_positions(prefix_mask: torch.Tensor, suffix_len: int) -> torch.Tensor:
    suffix_mask = prefix_mask.new_ones((prefix_mask.shape[0], suffix_len))
    valid = torch.cat([prefix_mask, suffix_mask], dim=-1)
    return valid.int().cumsum(dim=-1) - 1


def _assert_grads_close(
    mod_packed: torch.nn.Module,
    mod_dense: torch.nn.Module,
    *,
    atol: float,
    rtol: float,
) -> float:
    max_diff = 0.0
    for (name_p, p_p), (name_d, p_d) in zip(
        mod_packed.named_parameters(), mod_dense.named_parameters(), strict=True
    ):
        assert name_p == name_d
        if p_d.grad is None and p_p.grad is None:
            continue
        if p_d.grad is None:
            assert p_p.grad is not None
            assert torch.equal(p_p.grad, torch.zeros_like(p_p.grad)), (
                f"Unexpected non-zero grad on {name_p}"
            )
            continue
        if p_p.grad is None:
            # On the final layer with return_prefix=False, dense torch.cat([q_p, q_s])
            # materializes an exact all-zero grad on q_proj.0 whereas packed omits it.
            assert torch.equal(p_d.grad, torch.zeros_like(p_d.grad)), (
                f"Missing non-zero grad on {name_p}: dense max={p_d.grad.abs().max().item():.3e}"
            )
            continue
        diff = (p_p.grad.float() - p_d.grad.float()).abs().max().item()
        max_diff = max(max_diff, diff)
        torch.testing.assert_close(
            p_p.grad.float(),
            p_d.grad.float(),
            atol=atol,
            rtol=rtol,
            msg=f"Gradient mismatch on {name_p} (max_diff={diff:.3e})",
        )
    return max_diff


# ---------------------------------------------------------------------------
# Opt 1: Packed Prefix Attention & Gemma Integration Tests
# ---------------------------------------------------------------------------


@requires_cuda_fa2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "scenario",
    [
        "standard",
        "wrist_drop",
        "empty_prefix_sample",
        "n_vis_zero",
        "combined_qkv",
        "grad_checkpoint",
    ],
)
def test_packed_prefix_joint_forward_and_backward_equivalence(
    dtype: torch.dtype, scenario: str
):
    """Packed vs dense FA2 equivalence on M0/M2 joint path across all edge cases."""
    prev_compile = torch_compile_enabled()
    set_torch_compile(False)
    try:
        num_heads = 4
        num_kv_heads = 4 if scenario == "combined_qkv" else 1
        use_gc = scenario == "grad_checkpoint"
        mod_dense = _make_dual_gemma(
            dtype=dtype,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            use_gradient_checkpointing=use_gc,
            seed=101,
        )
        mod_packed = copy.deepcopy(mod_dense)
        mod_dense.train()
        mod_packed.train()

        B, P, S = 4, 24, 6
        gen = torch.Generator(device="cuda").manual_seed(7)
        prefix_dense = torch.randn(B, P, 64, device="cuda", dtype=dtype, generator=gen)
        suffix_tokens = torch.randn(B, S, 32, device="cuda", dtype=dtype, generator=gen)
        adarms_cond = torch.randn(B, 32, device="cuda", dtype=dtype, generator=gen)
        grad_out = torch.randn(B, S, 32, device="cuda", dtype=dtype, generator=gen)

        prefix_mask = torch.zeros(B, P, dtype=torch.bool, device="cuda")
        prefix_mask[0, :18] = True
        prefix_mask[1, :10] = True
        prefix_mask[2, 4:20] = True
        prefix_mask[3, :15] = True

        suffix_prefix_mask: torch.Tensor | None = None
        if scenario == "wrist_drop":
            suffix_prefix_mask = prefix_mask.clone()
            suffix_prefix_mask[0, 6:12] = False
            suffix_prefix_mask[2, 4:10] = False
        elif scenario == "empty_prefix_sample":
            prefix_mask[1, :] = False  # Zero valid prefix tokens for sample 1
            suffix_prefix_mask = prefix_mask.clone()
            suffix_prefix_mask[3, :5] = False
        elif scenario == "n_vis_zero":
            suffix_prefix_mask = torch.zeros_like(prefix_mask)

        # Put large garbage values at masked prefix positions to prove zero leakage.
        prefix_dense_dirty = prefix_dense.clone()
        prefix_dense_dirty[~prefix_mask] = 1e2

        # Dense FA2 reference
        dense_in_p = prefix_dense_dirty.clone().requires_grad_(True)
        dense_in_s = suffix_tokens.clone().requires_grad_(True)
        dense_cond = adarms_cond.clone().requires_grad_(True)
        positions = _dense_positions(prefix_mask, S)
        fa_meta = prepare_flash_attention(
            prefix_mask,
            S,
            backend="flash_attention_2",
            suffix_prefix_mask=suffix_prefix_mask,
        )
        dense_outs, _ = mod_dense(
            [dense_in_p, dense_in_s],
            positions=positions,
            mask=None,
            adarms_cond=[None, dense_cond],
            flash_attention_metadata=fa_meta,
            return_prefix=False,
        )
        assert dense_outs[0] is None
        dense_suffix_out = dense_outs[1]
        assert dense_suffix_out is not None
        (dense_suffix_out * grad_out).sum().backward()

        # Packed FA2 path
        packed_meta = prepare_packed_prefix_attention(
            prefix_mask,
            S,
            backend="flash_attention_2",
            suffix_prefix_mask=suffix_prefix_mask,
        )
        assert packed_meta is not None
        assert packed_meta.prefix_cu_seqlens.dtype == torch.int32
        assert packed_meta.suffix_cu_seqlens is not None
        assert packed_meta.suffix_cu_seqlens.dtype == torch.int32
        assert packed_meta.joint_cu_seqlens is not None
        assert packed_meta.joint_cu_seqlens.dtype == torch.int32
        assert packed_meta.flat_valid_indices.dtype == torch.int64
        assert packed_meta.joint_kv_gather_indices is not None
        assert packed_meta.joint_kv_gather_indices.dtype == torch.int64

        packed_in_p_full = prefix_dense_dirty.clone().requires_grad_(True)
        packed_in_p = packed_in_p_full.reshape(-1, 64)[
            packed_meta.flat_valid_indices
        ].unsqueeze(0)
        packed_in_s = suffix_tokens.clone().requires_grad_(True)
        packed_cond = adarms_cond.clone().requires_grad_(True)
        packed_outs, packed_kv = mod_packed(
            [packed_in_p, packed_in_s],
            adarms_cond=[None, packed_cond],
            packed_prefix_metadata=packed_meta,
            return_prefix=False,
        )
        assert packed_outs[0] is None
        assert all(kv is None for kv in packed_kv)
        packed_suffix_out = packed_outs[1]
        assert packed_suffix_out is not None
        (packed_suffix_out * grad_out).sum().backward()

        fwd_atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        fwd_rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        grad_atol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        grad_rtol = 5e-2 if dtype == torch.bfloat16 else 1e-2

        torch.testing.assert_close(
            packed_suffix_out.float(),
            dense_suffix_out.float(),
            atol=fwd_atol,
            rtol=fwd_rtol,
        )
        torch.testing.assert_close(
            packed_in_s.grad.float(),
            dense_in_s.grad.float(),
            atol=grad_atol,
            rtol=grad_rtol,
        )
        torch.testing.assert_close(
            packed_cond.grad.float(),
            dense_cond.grad.float(),
            atol=grad_atol,
            rtol=grad_rtol,
        )
        # Prefix input grad must match at valid positions and be zero at masked positions.
        torch.testing.assert_close(
            packed_in_p_full.grad[prefix_mask].float(),
            dense_in_p.grad[prefix_mask].float(),
            atol=grad_atol,
            rtol=grad_rtol,
        )
        assert torch.equal(
            packed_in_p_full.grad[~prefix_mask],
            torch.zeros_like(packed_in_p_full.grad[~prefix_mask]),
        )
        _assert_grads_close(mod_packed, mod_dense, atol=grad_atol, rtol=grad_rtol)
    finally:
        set_torch_compile(prev_compile)


@requires_cuda_fa2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_wrist_drop", [False, True])
def test_packed_prefix_frozen_kv_cache_and_suffix_equivalence(
    dtype: torch.dtype, use_wrist_drop: bool
):
    """M1 frozen-prefix kv_cache scatter + downstream cached suffix equivalence."""
    prev_compile = torch_compile_enabled()
    set_torch_compile(False)
    try:
        mod_dense = _make_dual_gemma(dtype=dtype, num_heads=4, num_kv_heads=1, seed=202)
        mod_packed = copy.deepcopy(mod_dense)
        mod_dense.train()
        mod_packed.train()

        B, P, S = 3, 20, 5
        gen = torch.Generator(device="cuda").manual_seed(11)
        prefix_tokens = torch.randn(B, P, 64, device="cuda", dtype=dtype, generator=gen)
        suffix_tokens = torch.randn(B, S, 32, device="cuda", dtype=dtype, generator=gen)
        adarms_cond = torch.randn(B, 32, device="cuda", dtype=dtype, generator=gen)
        grad_out = torch.randn(B, S, 32, device="cuda", dtype=dtype, generator=gen)

        prefix_mask = torch.zeros(B, P, dtype=torch.bool, device="cuda")
        prefix_mask[0, :14] = True
        prefix_mask[1, :] = False  # empty-prefix sample in M1 too
        prefix_mask[2, 3:19] = True

        suffix_prefix_mask = None
        if use_wrist_drop:
            suffix_prefix_mask = prefix_mask.clone()
            suffix_prefix_mask[0, 2:8] = False
            suffix_prefix_mask[2, 10:15] = False

        # Step 1: Frozen prefix forward (no_grad) producing per-layer kv_cache
        with torch.no_grad():
            pos_prefix = _dense_positions(prefix_mask, 0)
            fa_prefix = prepare_flash_attention(
                prefix_mask, 0, backend="flash_attention_2"
            )
            _, kv_dense = mod_dense(
                [prefix_tokens, None],
                positions=pos_prefix,
                mask=None,
                flash_attention_metadata=fa_prefix,
                return_prefix=False,
            )

            packed_meta = prepare_packed_prefix_attention(
                prefix_mask, 0, backend="flash_attention_2"
            )
            assert packed_meta is not None
            assert packed_meta.suffix_cu_seqlens is None
            assert packed_meta.joint_cu_seqlens is None
            assert packed_meta.joint_kv_gather_indices is None
            assert packed_meta.max_joint_length == 0
            packed_prefix = prefix_tokens.reshape(-1, 64)[
                packed_meta.flat_valid_indices
            ].unsqueeze(0)
            _, kv_packed = mod_packed(
                [packed_prefix, None],
                packed_prefix_metadata=packed_meta,
                return_prefix=False,
            )

        kv_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        assert len(kv_packed) == len(kv_dense)
        for layer_idx, ((kp, vp), (kd, vd)) in enumerate(
            zip(kv_packed, kv_dense, strict=True)
        ):
            assert kp.shape == kd.shape
            assert vp.shape == vd.shape
            torch.testing.assert_close(
                kp[prefix_mask].float(),
                kd[prefix_mask].float(),
                atol=kv_tol,
                rtol=kv_tol,
                msg=f"K cache mismatch at layer {layer_idx}",
            )
            torch.testing.assert_close(
                vp[prefix_mask].float(),
                vd[prefix_mask].float(),
                atol=kv_tol,
                rtol=kv_tol,
                msg=f"V cache mismatch at layer {layer_idx}",
            )
            assert torch.equal(kp[~prefix_mask], torch.zeros_like(kp[~prefix_mask]))
            assert torch.equal(vp[~prefix_mask], torch.zeros_like(vp[~prefix_mask]))

        # Step 2: Downstream cached suffix forward & backward (simulating run_suffix)
        suffix_pos = _dense_positions(prefix_mask, S)[:, P:]
        fa_suffix = prepare_flash_attention(
            prefix_mask,
            S,
            cached=True,
            backend="flash_attention_2",
            suffix_prefix_mask=suffix_prefix_mask,
        )

        s_dense = suffix_tokens.clone().requires_grad_(True)
        c_dense = adarms_cond.clone().requires_grad_(True)
        out_dense = mod_dense(
            [None, s_dense],
            positions=suffix_pos,
            mask=None,
            kv_cache=kv_dense,
            adarms_cond=[None, c_dense],
            flash_attention_metadata=fa_suffix,
        )[0][1]
        (out_dense * grad_out).sum().backward()

        s_packed = suffix_tokens.clone().requires_grad_(True)
        c_packed = adarms_cond.clone().requires_grad_(True)
        out_packed = mod_packed(
            [None, s_packed],
            positions=suffix_pos,
            mask=None,
            kv_cache=kv_packed,
            adarms_cond=[None, c_packed],
            flash_attention_metadata=fa_suffix,
        )[0][1]
        (out_packed * grad_out).sum().backward()

        fwd_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        grad_tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(
            out_packed.float(), out_dense.float(), atol=fwd_tol, rtol=fwd_tol
        )
        torch.testing.assert_close(
            s_packed.grad.float(), s_dense.grad.float(), atol=grad_tol, rtol=grad_tol
        )
        torch.testing.assert_close(
            c_packed.grad.float(), c_dense.grad.float(), atol=grad_tol, rtol=grad_tol
        )
        _assert_grads_close(mod_packed, mod_dense, atol=grad_tol, rtol=grad_tol)
    finally:
        set_torch_compile(prev_compile)


def test_packed_prefix_fallbacks_and_validation_guards():
    """Verify fallback returns None and invalid inputs raise ValueError."""
    # N_valid == B * P -> None
    all_valid = torch.ones(2, 8, dtype=torch.bool)
    assert prepare_packed_prefix_attention(all_valid, 4) is None

    # N_valid == 0 -> None
    all_invalid = torch.zeros(2, 8, dtype=torch.bool)
    assert prepare_packed_prefix_attention(all_invalid, 4) is None

    # Invalid suffix_prefix_mask (enables disabled prefix token) raises even if suffix_len == 0
    prefix_mask = torch.tensor([[True, False, True], [False, True, False]])
    bad_suffix_prefix = torch.tensor([[True, True, True], [False, True, False]])
    with pytest.raises(ValueError, match="suffix_prefix_mask"):
        prepare_packed_prefix_attention(
            prefix_mask, 0, suffix_prefix_mask=bad_suffix_prefix
        )
    with pytest.raises(ValueError, match="suffix_prefix_mask"):
        prepare_packed_prefix_attention(
            prefix_mask, 3, suffix_prefix_mask=bad_suffix_prefix
        )
    # Also raises when prefix_mask is all False and suffix_prefix_mask enables a token
    with pytest.raises(ValueError, match="suffix_prefix_mask"):
        prepare_packed_prefix_attention(
            torch.zeros(2, 3, dtype=torch.bool),
            0,
            suffix_prefix_mask=bad_suffix_prefix,
        )

    # Module.forward guards
    cfg = gemma.Config(
        width=16, depth=1, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8
    )
    mod_ok = gemma.Module([cfg, cfg], embed_dtype="float32", adarms=[False, True])
    mod_bad_adarms = gemma.Module(
        [cfg, cfg], embed_dtype="float32", adarms=[True, True]
    )
    packed_meta = prepare_packed_prefix_attention(prefix_mask, 2)
    assert packed_meta is not None
    x_p = torch.randn(1, 3, 16)
    x_s = torch.randn(2, 2, 16)
    dense_mask = torch.ones(2, 5, 5, dtype=torch.bool)
    pos = torch.zeros(2, 5, dtype=torch.long)

    # 3-way mutual exclusion: none provided or multiple provided
    with pytest.raises(ValueError, match="Provide exactly one"):
        mod_ok([x_p, x_s], positions=pos, mask=None)
    with pytest.raises(ValueError, match="Provide exactly one"):
        mod_ok(
            [x_p, x_s],
            positions=pos,
            mask=dense_mask,
            packed_prefix_metadata=packed_meta,
            return_prefix=False,
        )

    # Missing positions when unpacked
    with pytest.raises(ValueError, match="positions is required"):
        mod_ok([torch.randn(2, 3, 16), x_s], positions=None, mask=dense_mask)

    # adarms[0] == True rejected
    with pytest.raises(ValueError, match="non-adaptive expert 0"):
        mod_bad_adarms(
            [x_p, x_s],
            adarms_cond=[None, torch.randn(2, 16)],
            packed_prefix_metadata=packed_meta,
            return_prefix=False,
        )

    # return_prefix=True rejected
    with pytest.raises(ValueError, match="return_prefix=False"):
        mod_ok(
            [x_p, x_s],
            adarms_cond=[None, torch.randn(2, 16)],
            packed_prefix_metadata=packed_meta,
            return_prefix=True,
        )

    # flash_attention_packed rejects CPU / fp32 inputs
    q_cpu = torch.randn(1, 3, 2, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA FP16 or BF16"):
        flash_attention_packed(q_cpu, q_cpu, q_cpu, None, None, None, packed_meta)


@requires_cuda_fa2
def test_pi0_maybe_prepare_packed_prefix_guards_and_compute_loss_equivalence():
    """Verify Pi0._maybe_prepare_packed_prefix guards and end-to-end compute_loss parity."""
    prev_compile = torch_compile_enabled()
    set_torch_compile(False)
    try:
        # Build lightweight stub Pi0 with real dual-expert dummy Gemma
        def _make_tiny_pi0(attention_backend: str, *, frozen_prefix: bool) -> Pi0:
            policy = Pi0.__new__(Pi0)
            torch.nn.Module.__init__(policy)
            cfg = Pi0Config(
                pi05=True,
                dtype="bfloat16",
                action_dim=8,
                action_horizon=4,
                max_token_len=12,
                attention_backend=attention_backend,
            )
            policy._config = cfg
            policy.pi05 = True
            policy.pcd = False
            policy.embed_dtype = torch.bfloat16
            policy.action_dim = 8
            policy.action_horizon = 4
            policy.max_token_len = 12
            policy.image_keys = ("base_0_rgb",)
            policy.car_drop_cfg = SimpleNamespace(wrist_token_drop_prob=0.0)
            policy.llm = _make_dual_gemma(
                dtype=torch.bfloat16,
                num_heads=4,
                num_kv_heads=1,
                depth=2,
                width_prefix=64,
                width_suffix=32,
                head_dim=16,
                seed=303,
            )
            policy.img = torch.nn.Linear(3, 64).to(device="cuda", dtype=torch.bfloat16)
            policy.action_in_proj = torch.nn.Linear(8, 32).to("cuda")
            policy.time_mlp_in = torch.nn.Linear(32, 32).to("cuda")
            policy.time_mlp_out = torch.nn.Linear(32, 32).to("cuda")
            policy.action_out_proj = torch.nn.Linear(32, 8).to("cuda")
            policy._is_prefix_frozen = lambda: frozen_prefix  # type: ignore[method-assign]
            return policy

        p_packed = _make_tiny_pi0("flash_attention_2", frozen_prefix=False)
        p_dense = copy.deepcopy(p_packed)
        # Force dense FA2 path on p_dense by disabling packed helper.
        p_dense._maybe_prepare_packed_prefix = lambda *a, **kw: (None, None)  # type: ignore[method-assign]

        # Guard checks on _maybe_prepare_packed_prefix
        mask = torch.tensor(
            [[True, True, False, False], [True, False, False, False]],
            device="cuda",
        )
        toks = torch.randn(2, 4, 64, device="cuda", dtype=torch.bfloat16)
        packed_tok, packed_meta = p_packed._maybe_prepare_packed_prefix(toks, mask)
        assert packed_tok is not None and packed_meta is not None
        assert packed_tok.shape == (1, 3, 64)

        # Eager mode -> falls back to (None, None)
        p_eager = _make_tiny_pi0("eager", frozen_prefix=False)
        assert p_eager._maybe_prepare_packed_prefix(toks, mask) == (None, None)
        # CPU tensor -> falls back to (None, None)
        assert p_packed._maybe_prepare_packed_prefix(toks.cpu(), mask.cpu()) == (
            None,
            None,
        )
        # Non-pi05 -> falls back to (None, None)
        p_packed.pi05 = False
        assert p_packed._maybe_prepare_packed_prefix(toks, mask) == (None, None)
        p_packed.pi05 = True

        # End-to-end compute_loss parity (joint + M1 frozen-prefix)
        for frozen in (False, True):
            p_p = _make_tiny_pi0("flash_attention_2", frozen_prefix=frozen)
            p_d = copy.deepcopy(p_p)
            p_d._maybe_prepare_packed_prefix = lambda *a, **kw: (None, None)  # type: ignore[method-assign]

            B, P_len = 2, 16
            gen = torch.Generator(device="cuda").manual_seed(99)
            fixed_prefix = torch.randn(
                B, P_len, 64, device="cuda", dtype=torch.bfloat16, generator=gen
            )
            fixed_mask = torch.zeros(B, P_len, dtype=torch.bool, device="cuda")
            fixed_mask[0, :11] = True
            fixed_mask[1, 2:10] = True

            from rlinf.models.embodiment.openpi.pi0 import PrefixTokenLayout

            layout = PrefixTokenLayout(
                image_slices={"base_0_rgb": slice(0, 8)},
                wrist_slices=(),
                ext_slices=(slice(0, 8),),
                lang_slice=slice(8, 16),
                prefix_len=P_len,
            )

            # Use a learnable projection on fixed_prefix to exercise prefix gradients too.
            p_p.embed_prefix_with_layout = lambda obs, fp=fixed_prefix: (  # type: ignore[method-assign]
                fp + p_p.img.bias[None, None, :],
                fixed_mask,
                layout,
            )
            p_d.embed_prefix_with_layout = lambda obs, fp=fixed_prefix: (  # type: ignore[method-assign]
                fp + p_d.img.bias[None, None, :],
                fixed_mask,
                layout,
            )

            obs = model.Observation(
                images={"base_0_rgb": torch.zeros(B, 224, 224, 3, device="cuda")},
                image_masks={"base_0_rgb": torch.ones(B, dtype=torch.bool, device="cuda")},
                state=torch.zeros(B, 8, device="cuda"),
            )
            actions = torch.randn(B, 4, 8, device="cuda", generator=gen)
            noise = torch.randn(B, 4, 8, device="cuda", generator=gen)
            time = torch.tensor([0.3, 0.7], device="cuda")

            loss_p = p_p.compute_loss(obs, actions, train=False, noise=noise, time=time)
            loss_d = p_d.compute_loss(obs, actions, train=False, noise=noise, time=time)
            torch.testing.assert_close(loss_p, loss_d, atol=2e-2, rtol=2e-2)

            loss_p.mean().backward()
            loss_d.mean().backward()
            _assert_grads_close(p_p, p_d, atol=5e-2, rtol=5e-2)
    finally:
        set_torch_compile(prev_compile)


# ---------------------------------------------------------------------------
# Opt 2: Compiled RMSNorm Parity & Zero Recompiles Across Variable N_valid
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_compiled_vs_eager_parity(dtype: torch.dtype):
    """Compiled RMSNorm matches eager forward and backward in fp32 and bf16."""
    prev_compile = torch_compile_enabled()
    try:
        torch.manual_seed(0)
        norm = gemma.RMSNorm(128, adaptive=False).cuda()
        with torch.no_grad():
            # Include scale near -1.0 (as found in real Pi0.5 weights) to verify fp32 precision.
            norm.scale.copy_(torch.linspace(-1.0001, 2.5, 128, device="cuda"))

        x_base = torch.randn(1, 317, 128, device="cuda", dtype=dtype)
        grad_out = torch.randn_like(x_base)

        set_torch_compile(False)
        x_eager = x_base.clone().requires_grad_(True)
        norm.zero_grad(set_to_none=True)
        y_eager, gate_eager = norm(x_eager)
        assert gate_eager is None
        (y_eager * grad_out).sum().backward()
        scale_grad_eager = norm.scale.grad.clone()

        set_torch_compile(True)
        x_comp = x_base.clone().requires_grad_(True)
        norm.zero_grad(set_to_none=True)
        y_comp, gate_comp = norm(x_comp)
        assert gate_comp is None
        (y_comp * grad_out).sum().backward()
        scale_grad_comp = norm.scale.grad.clone()

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(y_comp, y_eager, atol=tol, rtol=tol)
        torch.testing.assert_close(x_comp.grad, x_eager.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(scale_grad_comp, scale_grad_eager, atol=1e-4, rtol=1e-4)
    finally:
        set_torch_compile(prev_compile)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_compiled_microkernels_zero_recompiles_across_variable_n_valid():
    """20 consecutive calls with distinct N_valid incur 0 Dynamo recompiles after warmup."""
    prev_compile = torch_compile_enabled()
    try:
        torch._dynamo.reset()
        set_torch_compile(True)

        norm = gemma.RMSNorm(64, adaptive=False).cuda()
        # Warmup with 2 distinct N_valid values so dynamic symbolic shape is established.
        n_valids_warmup = [512, 640]
        n_valids_steady = [480 + i * 17 for i in range(20)]

        def _run_step(n_valid: int) -> None:
            x = torch.randn(1, n_valid, 64, device="cuda", dtype=torch.bfloat16)
            y, _ = norm(x)
            g = torch.randn_like(y)
            _ = gelu_glu(y, g)
            q = torch.randn(1, n_valid, 4, 16, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(n_valid, device="cuda", dtype=torch.int32).unsqueeze(0)
            _ = gemma._apply_rope(q, positions=pos)
            gate = torch.randn_like(y)
            _ = gemma._fused_gated_residual(x, y, gate)

        for n in n_valids_warmup:
            _run_step(n)

        graphs_after_warmup = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        for n in n_valids_steady:
            _run_step(n)
        graphs_after_20 = torch._dynamo.utils.counters["stats"]["unique_graphs"]

        assert graphs_after_20 == graphs_after_warmup, (
            f"Expected 0 recompiles across 20 variable N_valid steps, "
            f"got unique_graphs {graphs_after_warmup} -> {graphs_after_20}"
        )
    finally:
        set_torch_compile(prev_compile)


# ---------------------------------------------------------------------------
# Opt 4b: GPU-side uint8->float32 Normalization & Non-Mutation of Caller Dict
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_observation_to_device_gpu_uint8_bit_exact_and_no_dict_mutation():
    """GPU uint8 normalization is bit-exact with CPU from_dict and never mutates input."""
    torch.manual_seed(123)
    img_torch_u8 = torch.randint(0, 256, (2, 16, 16, 3), dtype=torch.uint8)
    # Non-contiguous numpy uint8 (flipped along width) to test ascontiguousarray path.
    img_np_u8 = np.random.default_rng(7).integers(
        0, 256, size=(2, 16, 16, 3), dtype=np.uint8
    )[:, :, ::-1, :]
    img_f32 = torch.randn(2, 16, 16, 3, dtype=torch.float32)

    raw_images = {
        "base_0_rgb": img_torch_u8,
        "left_wrist_0_rgb": img_np_u8,
        "right_wrist_0_rgb": img_f32,
    }
    raw_dict = {
        "image": raw_images,
        "image_mask": {
            "base_0_rgb": torch.ones(2, dtype=torch.bool),
            "left_wrist_0_rgb": torch.ones(2, dtype=torch.bool),
            "right_wrist_0_rgb": torch.zeros(2, dtype=torch.bool),
        },
        "state": torch.randn(2, 8, dtype=torch.float32),
        "tokenized_prompt": torch.randint(0, 100, (2, 12), dtype=torch.long),
        "tokenized_prompt_mask": torch.ones(2, 12, dtype=torch.bool),
    }

    # Reference CPU conversion (must also NOT mutate raw_images!)
    obs_cpu = model.Observation.from_dict(raw_dict)
    assert raw_images["base_0_rgb"] is img_torch_u8
    assert raw_images["base_0_rgb"].dtype == torch.uint8
    assert raw_images["left_wrist_0_rgb"] is img_np_u8
    assert raw_images["left_wrist_0_rgb"].dtype == np.uint8

    # convert_uint8=False leaves uint8 untouched and still copies the dict
    obs_raw = model.Observation.from_observation_like(raw_dict, convert_uint8=False)
    assert obs_raw.images is not raw_images
    assert obs_raw.images["base_0_rgb"].dtype == torch.uint8
    assert isinstance(obs_raw.images["left_wrist_0_rgb"], np.ndarray)
    assert obs_raw.images["left_wrist_0_rgb"].dtype == np.uint8

    # Pi0._observation_to_device converts on GPU bit-exactly
    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    policy.action_dim = 8
    policy._device_anchor = torch.nn.Parameter(torch.zeros(1, device="cuda"))

    obs_gpu = policy._observation_to_device(raw_dict)
    # Input dict still completely untouched
    assert raw_images["base_0_rgb"] is img_torch_u8
    assert raw_images["base_0_rgb"].dtype == torch.uint8
    assert raw_images["left_wrist_0_rgb"] is img_np_u8
    assert raw_images["left_wrist_0_rgb"].dtype == np.uint8

    for key in raw_images:
        gpu_img = obs_gpu.images[key]
        assert gpu_img.device.type == "cuda"
        assert gpu_img.dtype == torch.float32
        if key == "right_wrist_0_rgb":
            assert torch.equal(gpu_img.cpu(), obs_cpu.images[key])
        else:
            # CUDA scalar division multiplies by float32(1/255), matching CPU
            # division within 1 fp32 ULP (1.19e-7).
            torch.testing.assert_close(
                gpu_img.cpu(), obs_cpu.images[key], atol=2e-7, rtol=0.0
            )

    assert obs_gpu.state.device.type == "cuda"
    assert torch.equal(obs_gpu.state.cpu(), raw_dict["state"])
    assert obs_gpu.tokenized_prompt.device.type == "cuda"
    assert torch.equal(obs_gpu.tokenized_prompt.cpu(), raw_dict["tokenized_prompt"])

    # _actions_to_device moves with non_blocking=True and float32 cast
    acts_bf16 = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    acts_gpu = policy._actions_to_device(acts_bf16)
    assert acts_gpu.device.type == "cuda"
    assert acts_gpu.dtype == torch.float32
    assert torch.equal(acts_gpu.cpu(), acts_bf16.float())


@pytest.mark.parametrize("backend", ["eager", "flash_attention_2"])
def test_build_prefix_cache_compact_equivalence(backend: str):
    """Dropping all-False prefix columns in build_prefix_cache(compact=True) is suffix-equivalent."""
    if backend == "flash_attention_2" and not (
        torch.cuda.is_available() and _FA2_AVAILABLE
    ):
        pytest.skip("Requires CUDA + flash_attn")
    device = torch.device("cuda" if backend == "flash_attention_2" else "cpu")
    dtype = torch.bfloat16 if backend == "flash_attention_2" else torch.float32

    torch.manual_seed(42)
    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    cfg = Pi0Config(
        pi05=True,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
        action_dim=8,
        action_horizon=4,
        max_token_len=12,
        attention_backend=backend,
    )
    policy._config = cfg
    policy.pi05 = True
    policy.pcd = False
    policy.embed_dtype = dtype
    policy.action_dim = 8
    policy.action_horizon = 4
    policy.max_token_len = 12
    policy.image_keys = ("base_0_rgb",)
    policy.llm = _make_dual_gemma(
        dtype=dtype,
        num_heads=4,
        num_kv_heads=1,
        depth=2,
        width_prefix=64,
        width_suffix=32,
        head_dim=16,
        seed=42,
        device=device,
    )
    policy.action_in_proj = torch.nn.Linear(8, 32).to(device=device)
    policy.time_mlp_in = torch.nn.Linear(32, 32).to(device=device)
    policy.time_mlp_out = torch.nn.Linear(32, 32).to(device=device)
    policy.action_out_proj = torch.nn.Linear(32, 8).to(device=device)
    policy.eval()

    B, P_len = 2, 24
    fixed_prefix = torch.randn(B, P_len, 64, device=device, dtype=dtype)
    # Columns 8..15 (unused camera) and 20..23 (trailing prompt padding) are False for all B
    fixed_mask = torch.zeros(B, P_len, dtype=torch.bool, device=device)
    fixed_mask[0, :8] = True
    fixed_mask[0, 16:19] = True
    fixed_mask[1, :8] = True
    fixed_mask[1, 16:20] = True

    policy.embed_prefix = lambda obs: (fixed_prefix, fixed_mask)  # type: ignore[method-assign]
    obs = model.Observation(
        images={"base_0_rgb": torch.zeros(B, 224, 224, 3, device=device)},
        image_masks={"base_0_rgb": torch.ones(B, dtype=torch.bool, device=device)},
        state=torch.zeros(B, 8, device=device),
    )
    noise = torch.randn(B, 4, 8, device=device, dtype=torch.float32)
    t_tensor = torch.full((B,), 0.6, device=device, dtype=torch.float32)

    with torch.no_grad():
        _, m_full, kv_full = policy.build_prefix_cache(obs, compact=False)
        _, m_cmp, kv_cmp = policy.build_prefix_cache(obs, compact=True)
        assert m_full.shape == (B, 24)
        assert m_cmp.shape == (B, 12)
        s_full = policy.run_suffix(obs, noise, t_tensor, kv_full, m_full)
        s_cmp = policy.run_suffix(obs, noise, t_tensor, kv_cmp, m_cmp)
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(s_cmp, s_full, atol=tol, rtol=tol)

