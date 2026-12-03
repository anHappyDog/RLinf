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

"""Action Expert low-rank proximal SVD projection configuration and helpers."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch


@dataclasses.dataclass(frozen=True)
class AELowRankConfig:
    """Opt-in Action Expert low-rank proximal projection settings for SFT."""

    ae_lowrank_every: int = 0
    ae_lowrank_rank: int = 16
    ae_lowrank_base_ckpt: str = ""
    ae_prox_shrink: float = 0.995
    ae_lowrank_start_layer: int = 0
    ae_lowrank_mlp_only: bool = False

    @property
    def enabled(self) -> bool:
        return self.ae_lowrank_every > 0


def build_ae_lowrank_config(model_cfg: Any) -> AELowRankConfig:
    """Read and validate AE low-rank proximal options from ``actor.model.openpi``."""
    from omegaconf import OmegaConf

    every = int(OmegaConf.select(model_cfg, "ae_lowrank_every", default=0))
    rank = int(OmegaConf.select(model_cfg, "ae_lowrank_rank", default=16))
    base_ckpt_val = OmegaConf.select(model_cfg, "ae_lowrank_base_ckpt", default="")
    base_ckpt = "" if base_ckpt_val is None else str(base_ckpt_val)
    shrink = float(OmegaConf.select(model_cfg, "ae_prox_shrink", default=0.995))
    start_layer = int(OmegaConf.select(model_cfg, "ae_lowrank_start_layer", default=0))
    mlp_only = bool(OmegaConf.select(model_cfg, "ae_lowrank_mlp_only", default=False))

    if every < 0:
        raise ValueError(f"Expected ae_lowrank_every >= 0, got {every}")
    if rank < 1:
        raise ValueError(f"Expected ae_lowrank_rank >= 1, got {rank}")
    if not (0.0 < shrink <= 1.0):
        raise ValueError(f"Expected ae_prox_shrink in (0, 1], got {shrink}")
    if start_layer < 0:
        raise ValueError(f"Expected ae_lowrank_start_layer >= 0, got {start_layer}")
    if every > 0 and not base_ckpt:
        raise ValueError("ae_lowrank_every > 0 requires openpi.ae_lowrank_base_ckpt")

    return AELowRankConfig(
        ae_lowrank_every=every,
        ae_lowrank_rank=rank,
        ae_lowrank_base_ckpt=base_ckpt,
        ae_prox_shrink=shrink,
        ae_lowrank_start_layer=start_layer,
        ae_lowrank_mlp_only=mlp_only,
    )


def project_ae_lowrank_prox_2d(
    w_cur: torch.Tensor,
    w_base: torch.Tensor,
    w_init: torch.Tensor,
    *,
    rank: int,
    shrink: float,
) -> torch.Tensor:
    """Apply proximal contraction toward ``w_init`` and exact rank-r SVD relative to ``w_base``.

    Computes the exact top-r singular subspace via symmetric Gram eigendecomposition
    on the smaller dimension in fp64 (immune to TF32 and condition-number squaring),
    matching ``torch.linalg.svd`` to fp32 ULP accuracy while avoiding rectangular SVD.
    """
    w_cand = w_init + shrink * (w_cur - w_init)
    dw = w_cand - w_base
    m, n = dw.shape
    k = min(int(rank), m, n)
    if k <= 0:
        return w_base.clone()
    if k >= min(m, n):
        return w_cand
    scale = dw.abs().max()
    if scale == 0:
        return w_base.clone()
    scale_f64 = scale.to(torch.float64)
    dw_s = (dw / scale).to(torch.float64)
    if m <= n:
        gram = dw_s @ dw_s.T
        _, eigvecs = torch.linalg.eigh(gram)
        u_k = eigvecs[:, -k:]
        dw_proj = (u_k @ (u_k.T @ dw_s)) * scale_f64
    else:
        gram = dw_s.T @ dw_s
        _, eigvecs = torch.linalg.eigh(gram)
        v_k = eigvecs[:, -k:]
        dw_proj = ((dw_s @ v_k) @ v_k.T) * scale_f64
    return w_base + dw_proj.to(dtype=dw.dtype)


def _ae_safetensors_needed_keys(
    all_keys: list[str], start_layer: int, num_layers: int
) -> list[str]:
    """Select only Action Expert layer keys for ``[start_layer, num_layers)``."""
    official_prefixes = tuple(
        f"paligemma_with_expert.gemma_expert.model.layers.{i}."
        for i in range(start_layer, num_layers)
    )
    official_suffixes = (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    )
    native_substrings = tuple(
        f"llm.layers.{i}." for i in range(start_layer, num_layers)
    )
    native_suffixes = (
        ".attn.q_proj.1.weight",
        ".attn.k_proj.1.weight",
        ".attn.v_proj.1.weight",
        ".attn.o_proj.1.weight",
        ".mlps.1.w_gating",
        ".mlps.1.w_linear",
    )
    selected: list[str] = []
    for key in all_keys:
        if key.startswith(official_prefixes) and key.endswith(official_suffixes):
            selected.append(key)
        elif any(sub in key for sub in native_substrings) and key.endswith(
            native_suffixes
        ):
            selected.append(key)
    return selected


def load_ae_base_weights(
    base_ckpt: str | Path, num_layers: int, *, start_layer: int = 0
) -> dict[int, dict[str, torch.Tensor]]:
    """Load base checkpoint Action Expert 2D projection weights onto CPU in fp32.

    Only layers in ``[start_layer, num_layers)`` are read and retained.
    """
    import safetensors
    import safetensors.torch

    from rlinf.models.embodiment.openpi.checkpoint import (
        _convert_official_openpi_keys,
        _normalize_state_dict,
    )
    from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict

    start_layer = max(0, int(start_layer))
    if start_layer >= num_layers:
        return {}

    base_spec = Path(base_ckpt).expanduser()
    if base_spec.is_dir():
        if (base_spec / "model.safetensors").is_file():
            base_file = base_spec / "model.safetensors"
        elif (base_spec / "actor/model_state_dict/full_weights.pt").is_file():
            base_file = base_spec / "actor/model_state_dict/full_weights.pt"
        else:
            raise FileNotFoundError(
                f"No model.safetensors or full_weights.pt under {base_spec}"
            )
    else:
        base_file = base_spec
    if not base_file.is_file():
        raise FileNotFoundError(f"Missing ae_lowrank_base_ckpt file: {base_file}")

    if base_file.suffix == ".safetensors":
        with safetensors.safe_open(str(base_file), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            needed = _ae_safetensors_needed_keys(all_keys, start_layer, num_layers)
            keys_to_load = needed if needed else all_keys
            raw_base = {k: f.get_tensor(k) for k in keys_to_load}
    else:
        raw_base = as_state_dict(
            torch.load(str(base_file), map_location="cpu", weights_only=False)
        )
    sd_base = _convert_official_openpi_keys(
        _normalize_state_dict(raw_base), str(base_file)
    )

    w_base: dict[int, dict[str, torch.Tensor]] = {}
    for layer_idx in range(start_layer, num_layers):
        key_map = {
            "q_proj": f"llm.layers.{layer_idx}.attn.q_proj.1.weight",
            "k_proj": f"llm.layers.{layer_idx}.attn.k_proj.1.weight",
            "v_proj": f"llm.layers.{layer_idx}.attn.v_proj.1.weight",
            "o_proj": f"llm.layers.{layer_idx}.attn.o_proj.1.weight",
            "w_gating": f"llm.layers.{layer_idx}.mlps.1.w_gating",
            "w_linear": f"llm.layers.{layer_idx}.mlps.1.w_linear",
        }
        layer_dict: dict[str, torch.Tensor] = {}
        for short_k, full_k in key_map.items():
            if full_k not in sd_base:
                raise KeyError(f"Base ckpt {base_file} missing AE key {full_k!r}")
            layer_dict[short_k] = sd_base[full_k].detach().float().clone().cpu()
        w_base[layer_idx] = layer_dict
    return w_base
