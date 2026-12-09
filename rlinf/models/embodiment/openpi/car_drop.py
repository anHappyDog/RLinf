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

"""WristDrop and Cross-Attention Routing (CAR) anchor configuration and helpers."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch


@dataclasses.dataclass(frozen=True)
class CARDropConfig:
    """Opt-in WristDrop and Cross-Attention Routing (CAR) anchor settings."""

    wrist_token_drop_prob: float = 0.0
    flow_time_wrist_drop_mode: str = "none"
    flow_time_wrist_drop_tau: float = 0.6303
    flow_time_wrist_drop_scope: str = "ae_only"
    car_anchor_cache_path: str = ""
    car_weight: float = 0.0
    car_tok_weight: float = 0.0
    car_start_layer: int = 10
    car_every: int = 4
    car_batch_size: int = 8

    @property
    def wrist_drop_enabled(self) -> bool:
        return (
            self.wrist_token_drop_prob > 0.0 or self.flow_time_wrist_drop_mode != "none"
        )

    @property
    def car_enabled(self) -> bool:
        return self.car_weight > 0.0


def build_car_drop_config(model_cfg: Any) -> CARDropConfig:
    """Read and validate WristDrop / CAR options from ``actor.model.openpi``."""
    from omegaconf import OmegaConf

    drop_prob = float(OmegaConf.select(model_cfg, "wrist_token_drop_prob", default=0.0))
    raw_mode = OmegaConf.select(model_cfg, "flow_time_wrist_drop_mode", default="none")
    if raw_mode is None:
        flow_time_mode = "none"
    elif isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
        raise ValueError(
            "Expected flow_time_wrist_drop_mode in ('none', 'high_t', 'low_t', 'ode_complementary'), "
            f"got {raw_mode!r}"
        )
    else:
        flow_time_mode = raw_mode.strip().lower()
    if flow_time_mode not in ("none", "high_t", "low_t", "ode_complementary"):
        raise ValueError(
            "Expected flow_time_wrist_drop_mode in ('none', 'high_t', 'low_t', 'ode_complementary'), "
            f"got {raw_mode!r}"
        )

    raw_tau = OmegaConf.select(model_cfg, "flow_time_wrist_drop_tau", default=0.6303)
    if isinstance(raw_tau, bool) or raw_tau is None:
        raise ValueError(
            f"Expected finite numeric flow_time_wrist_drop_tau, got {raw_tau!r}"
        )
    try:
        flow_time_tau = float(raw_tau)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected finite numeric flow_time_wrist_drop_tau, got {raw_tau!r}"
        ) from exc
    if not math.isfinite(flow_time_tau):
        raise ValueError(f"Expected finite flow_time_wrist_drop_tau, got {raw_tau!r}")

    raw_scope = OmegaConf.select(
        model_cfg, "flow_time_wrist_drop_scope", default="ae_only"
    )
    if raw_scope is None:
        flow_time_scope = "ae_only"
    elif isinstance(raw_scope, bool) or not isinstance(raw_scope, str):
        raise ValueError(
            "Expected flow_time_wrist_drop_scope in ('ae_only', 'prefix'), "
            f"got {raw_scope!r}"
        )
    else:
        flow_time_scope = raw_scope.strip().lower()
    if flow_time_scope not in ("ae_only", "prefix"):
        raise ValueError(
            "Expected flow_time_wrist_drop_scope in ('ae_only', 'prefix'), "
            f"got {raw_scope!r}"
        )

    cache_val = OmegaConf.select(model_cfg, "car_anchor_cache_path", default="")
    cache_path = "" if cache_val is None else str(cache_val)
    car_weight = float(OmegaConf.select(model_cfg, "car_weight", default=0.0))
    car_tok_weight = float(OmegaConf.select(model_cfg, "car_tok_weight", default=0.0))
    car_start_layer = int(OmegaConf.select(model_cfg, "car_start_layer", default=10))
    car_every = int(OmegaConf.select(model_cfg, "car_every", default=4))
    car_batch_size = int(OmegaConf.select(model_cfg, "car_batch_size", default=8))

    if not (0.0 <= drop_prob < 1.0):
        raise ValueError(f"Expected wrist_token_drop_prob in [0, 1), got {drop_prob}")
    if flow_time_mode != "none":
        if not (0.0 < flow_time_tau < 1.0):
            raise ValueError(
                "Expected flow_time_wrist_drop_tau in (0, 1) when "
                f"flow_time_wrist_drop_mode={flow_time_mode!r}, got {flow_time_tau}"
            )
        if drop_prob != 0.0:
            raise ValueError(
                "wrist_token_drop_prob and flow_time_wrist_drop_mode are mutually "
                f"exclusive; got wrist_token_drop_prob={drop_prob} and "
                f"flow_time_wrist_drop_mode={flow_time_mode!r}"
            )
    if car_weight < 0.0:
        raise ValueError(f"Expected car_weight >= 0, got {car_weight}")
    if car_tok_weight < 0.0:
        raise ValueError(f"Expected car_tok_weight >= 0, got {car_tok_weight}")
    if car_start_layer < 0:
        raise ValueError(f"Expected car_start_layer >= 0, got {car_start_layer}")
    if car_every < 1:
        raise ValueError(f"Expected car_every >= 1, got {car_every}")
    if car_batch_size < 1:
        raise ValueError(f"Expected car_batch_size >= 1, got {car_batch_size}")
    if car_weight > 0.0 and not cache_path:
        raise ValueError("car_weight > 0 requires openpi.car_anchor_cache_path")

    return CARDropConfig(
        wrist_token_drop_prob=drop_prob,
        flow_time_wrist_drop_mode=flow_time_mode,
        flow_time_wrist_drop_tau=flow_time_tau,
        flow_time_wrist_drop_scope=flow_time_scope,
        car_anchor_cache_path=cache_path,
        car_weight=car_weight,
        car_tok_weight=car_tok_weight,
        car_start_layer=car_start_layer,
        car_every=car_every,
        car_batch_size=car_batch_size,
    )


def extract_prefix_routing_distributions(
    attn_probs: torch.Tensor,
    ext_mask: torch.Tensor,
    wrist_mask: torch.Tensor,
    lang_mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract prefix-normalized 3-way modality probs and lang+ext token probs.

    Args:
        attn_probs: Attention probabilities ``(B, H, Q, K)`` with ``K >= K_prefix``.
        ext_mask: Boolean ``(B, K_prefix)`` mask of valid external-camera tokens.
        wrist_mask: Boolean ``(B, K_prefix)`` mask of valid wrist-camera tokens.
        lang_mask: Boolean ``(B, K_prefix)`` mask of valid language tokens.
        eps: Numerical stability floor for division.

    Returns:
        ``(mod_probs, lang_ext_tok_probs)`` where ``mod_probs`` has shape ``(B, 3)``
        in ``[ext, wrist, lang]`` order and ``lang_ext_tok_probs`` has shape
        ``(B, K_prefix)`` normalized over ``ext | lang`` tokens.
    """
    if attn_probs.ndim != 4:
        raise ValueError(
            f"Expected 4D attn_probs (B, H, Q, K), got shape {tuple(attn_probs.shape)}"
        )
    prefix_len = ext_mask.shape[-1]
    if attn_probs.shape[-1] < prefix_len:
        raise ValueError(
            f"Expected attn_probs key length >= {prefix_len}, got {attn_probs.shape[-1]}"
        )

    probs = attn_probs[..., :prefix_len].float()
    ext_m = ext_mask.to(device=probs.device, dtype=torch.bool)
    wrist_m = wrist_mask.to(device=probs.device, dtype=torch.bool)
    lang_m = lang_mask.to(device=probs.device, dtype=torch.bool)
    valid_prefix = ext_m | wrist_m | lang_m

    # Renormalize each (batch, head, query) distribution over valid prefix tokens.
    probs = probs * valid_prefix[:, None, None, :].to(probs.dtype)
    denom = probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    prefix_probs = probs / denom

    # Average across heads H and action queries Q -> (B, K_prefix).
    token_dist = prefix_probs.mean(dim=(1, 2))

    p_ext = (token_dist * ext_m.to(token_dist.dtype)).sum(dim=-1)
    p_wrist = (token_dist * wrist_m.to(token_dist.dtype)).sum(dim=-1)
    p_lang = (token_dist * lang_m.to(token_dist.dtype)).sum(dim=-1)
    mod_probs = torch.stack((p_ext, p_wrist, p_lang), dim=-1)
    mod_probs = mod_probs / mod_probs.sum(dim=-1, keepdim=True).clamp_min(eps)

    lang_ext_m = (ext_m | lang_m).to(token_dist.dtype)
    lang_ext_tok = token_dist * lang_ext_m
    lang_ext_tok = lang_ext_tok / lang_ext_tok.sum(dim=-1, keepdim=True).clamp_min(eps)
    return mod_probs, lang_ext_tok


def compute_modality_routing_kl(
    attn_probs: torch.Tensor,
    ext_mask: torch.Tensor,
    wrist_mask: torch.Tensor,
    lang_mask: torch.Tensor,
    ref_mod_probs: torch.Tensor,
    *,
    ref_tok_probs: torch.Tensor | None = None,
    tok_weight: float = 0.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute modality routing KL ``D_KL(P_ref || P_cur)`` and optional token KL.

    Args:
        attn_probs: Attention probabilities ``(B, H, Q, K)`` with ``K >= K_prefix``.
        ext_mask: Boolean ``(B, K_prefix)`` external-camera token mask.
        wrist_mask: Boolean ``(B, K_prefix)`` wrist-camera token mask.
        lang_mask: Boolean ``(B, K_prefix)`` language token mask.
        ref_mod_probs: Reference modality distribution ``(B, 3)`` in ``[ext, wrist, lang]``.
        ref_tok_probs: Optional reference ``lang+ext`` token distribution ``(B, K_prefix)``.
        tok_weight: Non-negative weight on the ``lang+ext`` token KL term.
        eps: Numerical floor for safe normalization and logarithms.

    Returns:
        ``(loss, metrics_dict)`` where ``metrics_dict`` holds detached mean
        ``ext_share``, ``wrist_share``, and ``lang_share``.
    """
    cur_mod, cur_tok = extract_prefix_routing_distributions(
        attn_probs, ext_mask, wrist_mask, lang_mask, eps=eps
    )
    ref_mod = ref_mod_probs.to(device=cur_mod.device, dtype=torch.float32)
    ref_mod = ref_mod / ref_mod.sum(dim=-1, keepdim=True).clamp_min(eps)

    kl_mod = (
        ref_mod * (ref_mod.clamp_min(eps).log() - cur_mod.clamp_min(eps).log())
    ).sum(dim=-1)
    loss = kl_mod.mean()

    if tok_weight > 0.0 and ref_tok_probs is not None:
        lang_ext_m = (
            ext_mask.to(device=cur_tok.device, dtype=torch.bool)
            | lang_mask.to(device=cur_tok.device, dtype=torch.bool)
        ).to(cur_tok.dtype)
        ref_tok = ref_tok_probs.to(device=cur_tok.device, dtype=torch.float32)
        ref_tok = ref_tok * lang_ext_m
        ref_tok = ref_tok / ref_tok.sum(dim=-1, keepdim=True).clamp_min(eps)
        kl_tok = (
            ref_tok * (ref_tok.clamp_min(eps).log() - cur_tok.clamp_min(eps).log())
        ).sum(dim=-1)
        loss = loss + float(tok_weight) * kl_tok.mean()

    metrics = {
        "ext_share": cur_mod[:, 0].mean().detach(),
        "wrist_share": cur_mod[:, 1].mean().detach(),
        "lang_share": cur_mod[:, 2].mean().detach(),
    }
    return loss, metrics
