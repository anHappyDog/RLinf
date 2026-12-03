"""Unit tests for eval_d09_and_cka.py polarity merge policies and modality-CF CLI."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

_SFT_DIR = Path(__file__).resolve().parents[2] / "examples/sft"
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

import eval_d09_and_cka as edc


def _synthetic_pi05_667_keys() -> list[str]:
    """Generate the exact 667-key Pi0.5 parameter naming layout."""
    keys: list[str] = [
        "img.stem.weight",
        "img.stem.bias",
        "img.pos_embedding",
        "img.encoder.norm.weight",
        "img.encoder.norm.bias",
        "img.head.weight",
        "img.head.bias",
    ]
    for i in range(27):
        for suffix in (
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.in_proj_weight",
            "attn.in_proj_bias",
            "attn.out_proj.weight",
            "attn.out_proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ):
            keys.append(f"img.encoder.layers.{i}.{suffix}")
    keys.append("llm.embedder.embedding.weight")
    keys.append("llm.final_norms.0.scale")
    keys.append("llm.final_norms.1.ada_modulation.weight")
    keys.append("llm.final_norms.1.ada_modulation.bias")
    for layer in range(18):
        for suffix in (
            "attn.q_proj.0.weight",
            "attn.k_proj.0.weight",
            "attn.v_proj.0.weight",
            "attn.o_proj.0.weight",
            "pre_attention_norms.0.scale",
            "pre_ffw_norms.0.scale",
            "mlps.0.w_gating",
            "mlps.0.w_linear",
        ):
            keys.append(f"llm.layers.{layer}.{suffix}")
        for suffix in (
            "attn.q_proj.1.weight",
            "attn.k_proj.1.weight",
            "attn.v_proj.1.weight",
            "attn.o_proj.1.weight",
            "pre_attention_norms.1.ada_modulation.weight",
            "pre_attention_norms.1.ada_modulation.bias",
            "pre_ffw_norms.1.ada_modulation.weight",
            "pre_ffw_norms.1.ada_modulation.bias",
            "mlps.1.w_gating",
            "mlps.1.w_linear",
        ):
            keys.append(f"llm.layers.{layer}.{suffix}")
    for head in ("action_in_proj", "time_mlp_in", "time_mlp_out", "action_out_proj"):
        keys.append(f"{head}.weight")
        keys.append(f"{head}.bias")
    assert len(keys) == 667
    return keys


def test_compute_vlm_merge_alpha_exact_667_key_counts_and_polarity():
    keys = _synthetic_pi05_667_keys()
    ae_keys = [k for k in keys if not edc.is_vlm_key(k)]
    assert len(ae_keys) == 190

    # 1. RETAIN LM-only: exact 146 LM keys, 0 SigLIP, 0 AE
    lm_alphas = {k: edc.compute_vlm_merge_alpha(k, "lm_alpha:0.6") for k in keys}
    lm_mod = [k for k, a in lm_alphas.items() if a is not None]
    assert len(lm_mod) == 146
    assert all(a == pytest.approx(0.6) for a in lm_alphas.values() if a is not None)
    assert all(lm_alphas[k] is None for k in ae_keys)
    assert all(lm_alphas[k] is None for k in keys if k.startswith("img."))

    # 2. Inverted-polarity HardReset L10..17: 8*8 + final_norms.0 = 65 keys, 0 AE
    hr_alphas = {k: edc.compute_vlm_merge_alpha(k, "hardreset_l10_17") for k in keys}
    hr_mod = [k for k, a in hr_alphas.items() if a is not None]
    assert len(hr_mod) == 65
    assert all(hr_alphas[k] == 0.0 for k in hr_mod)
    assert all(hr_alphas[k] is None for k in ae_keys)
    assert hr_alphas["llm.layers.0.attn.q_proj.1.weight"] is None
    assert hr_alphas["llm.layers.10.attn.q_proj.0.weight"] == 0.0
    assert hr_alphas["llm.layers.9.attn.q_proj.0.weight"] is None

    # 3. Forward-polarity L0..9 + SigLIP + embedder: 331 + 1 + 10*8 = 412 keys, 0 AE
    fw_alphas = {k: edc.compute_vlm_merge_alpha(k, "forward_l0_9") for k in keys}
    fw_mod = [k for k, a in fw_alphas.items() if a is not None]
    assert len(fw_mod) == 412
    assert all(fw_alphas[k] == 0.0 for k in fw_mod)
    assert all(fw_alphas[k] is None for k in ae_keys)
    assert fw_alphas["llm.layers.0.attn.q_proj.1.weight"] is None
    assert fw_alphas["llm.layers.9.attn.q_proj.0.weight"] == 0.0
    assert fw_alphas["llm.layers.10.attn.q_proj.0.weight"] is None
    assert fw_alphas["llm.final_norms.0.scale"] is None

    # 4. SigLIP-only base: exact 331 keys
    sig_alphas = {k: edc.compute_vlm_merge_alpha(k, "siglip_only_base") for k in keys}
    assert sum(a is not None for a in sig_alphas.values()) == 331
    assert all(sig_alphas[k] is None for k in ae_keys)

    # 5. Forward LiNeS ramp (0.1 -> 0.9): all 477 VLM+SigLIP keys, 0 AE
    ramp_alphas = {k: edc.compute_vlm_merge_alpha(k, "lines_ramp:0.1:0.9") for k in keys}
    assert sum(a is not None for a in ramp_alphas.values()) == 477
    assert all(ramp_alphas[k] is None for k in ae_keys)
    assert ramp_alphas["img.stem.weight"] == 0.0
    assert ramp_alphas["llm.embedder.embedding.weight"] == pytest.approx(0.1)
    assert ramp_alphas["llm.layers.0.attn.q_proj.0.weight"] == pytest.approx(0.1)
    assert ramp_alphas["llm.layers.17.attn.q_proj.0.weight"] == pytest.approx(0.9)
    assert ramp_alphas["llm.final_norms.0.scale"] == pytest.approx(0.9)


def test_parse_ckpt_spec_and_modality_cf_cli():
    s_raw = edc.parse_ckpt_spec("R1=/tmp/r1")
    assert s_raw.has_inline_merge is False and s_raw.merge_mode is None

    s_lm = edc.parse_ckpt_spec("R1_lm=/tmp/r1@lm_alpha=0.6")
    assert s_lm.has_inline_merge is True
    assert s_lm.lm_merge_alpha == pytest.approx(0.6)
    assert s_lm.merge_mode == "lm_alpha:0.6"

    s_lines = edc.parse_ckpt_spec("R1_lines=/tmp/r1@merge=lines_ramp:0.1:0.9")
    assert s_lines.has_inline_merge is True
    assert s_lines.lm_merge_alpha is None
    assert s_lines.merge_mode == "lines_ramp:0.1:0.9"

    with pytest.raises(ValueError, match="Unknown @merge mode"):
        edc.parse_ckpt_spec("bad=/tmp/r1@merge=bogus_mode")

    with pytest.raises(ValueError, match="must be in"):
        edc.parse_ckpt_spec("bad=/tmp/r1@lm_alpha=1.5")

    args = edc.build_parser().parse_args(
        ["--ckpts", "R1=/tmp/r1", "--output-dir", "/tmp/out", "--run-cka", "--run-modality-cf"]
    )
    assert args.run_cka is True
    assert args.run_modality_cf is True
