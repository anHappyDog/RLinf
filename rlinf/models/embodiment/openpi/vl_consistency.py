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

"""Deep-layer V_pre consistency and pretrained VL channel anchoring for Pi0/Pi0.5.

Implements two complementary, zero-inference-overhead training regularizers
targeted at the causal late-layer prefix Value bottleneck (default L12..17):

1. Cross-appearance consistency (P2): pairs each preprocessed batch with a
   geometrically-aligned appearance-perturbed view (multi-scale random conv mix,
   2D smooth illumination/contact shadow, and global exposure/gamma/contrast
   shift), aligning deep prefix Value vectors ``V_pre`` across all valid prefix
   tokens (external, wrist, and language+state) plus Action Expert flow velocity.
2. Pretrained VL direction anchor (P1): anchors clean-view deep prefix ``V_pre``
   (and optionally ``K_pre``) directions via pure cosine similarity to a frozen
   reference checkpoint without constraining token norms/amplitudes.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class VLConsistencyConfig:
    """Opt-in deep prefix KV consistency & pretrained direction anchor config."""

    vl_align_start_layer: int = 12
    vl_align_end_layer: int = 17
    aug_v_weight: float = 0.0
    aug_v_rel_mse_weight: float = 0.5
    aug_v_centered: bool = False
    aug_v_var_weight: float = 0.25
    aug_act_weight: float = 0.0
    aug_act_time_mode: str = "step"
    aug_act_ode_sigma: float = 0.4
    aug_act_low_t_cutoff: float = 0.7
    aug_act_low_t_boost: float = 2.0
    aug_act_conf_tau: float = 0.0
    aug_fm_weight: float = 0.0
    aug_mode: str = "rtx_optical"
    aug_strength: float = 1.0
    aug_max_t: float | None = None
    base_v_anchor_weight: float = 0.0
    base_k_anchor_weight: float = 0.0
    base_v_anchor_ckpt_path: str = ""
    geom_anchor_layer: int = -1
    geom_anchor_weight: float = 0.0
    geom_anchor_pool_grid: int = 4
    repa_layer: int = -1
    repa_weight: float = 0.0
    cads_v_max_gamma: float = 0.0
    cads_tau: float = 0.3
    vlm_time_gate_floor: float = 1.0
    vlm_time_gate_power: float = 2.0

    @property
    def aug_enabled(self) -> bool:
        return (
            self.aug_v_weight > 0.0
            or self.aug_act_weight > 0.0
            or self.aug_fm_weight > 0.0
        )

    @property
    def base_anchor_enabled(self) -> bool:
        return self.base_v_anchor_weight > 0.0 or self.base_k_anchor_weight > 0.0

    @property
    def geom_anchor_enabled(self) -> bool:
        return self.geom_anchor_weight > 0.0

    @property
    def repa_enabled(self) -> bool:
        return self.repa_weight > 0.0

    @property
    def cads_enabled(self) -> bool:
        return self.cads_v_max_gamma > 0.0

    @property
    def time_gate_enabled(self) -> bool:
        return self.vlm_time_gate_floor < 1.0

    @property
    def enabled(self) -> bool:
        return (
            self.aug_enabled
            or self.base_anchor_enabled
            or self.geom_anchor_enabled
            or self.repa_enabled
            or self.cads_enabled
            or self.time_gate_enabled
        )

    @property
    def needs_prefix_kv(self) -> bool:
        return self.aug_v_weight > 0.0 or self.base_anchor_enabled

    def target_layers(self, num_layers: int) -> set[int]:
        if not (0 <= self.vl_align_start_layer <= self.vl_align_end_layer < num_layers):
            raise ValueError(
                "Expected 0 <= vl_align_start_layer <= vl_align_end_layer < "
                f"{num_layers}, got [{self.vl_align_start_layer}, {self.vl_align_end_layer}]"
            )
        return set(range(self.vl_align_start_layer, self.vl_align_end_layer + 1))


def _parse_nonneg_float(cfg: Any, name: str, default: float) -> float:
    from omegaconf import OmegaConf

    raw = OmegaConf.select(cfg, name, default=default)
    if raw is None:
        return float(default)
    if isinstance(raw, bool):
        raise ValueError(f"Expected finite non-negative float for {name}, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Expected finite non-negative float for {name}, got {raw!r}")
    return val


def _parse_int(cfg: Any, name: str, default: int) -> int:
    from omegaconf import OmegaConf

    raw = OmegaConf.select(cfg, name, default=default)
    if raw is None:
        return int(default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Expected int for {name}, got {raw!r}")
    return int(raw)


def build_vl_consistency_config(
    model_cfg: Any, *, default_base_ckpt_path: str = ""
) -> VLConsistencyConfig:
    """Read and validate VL consistency options from ``actor.model.openpi``."""
    from omegaconf import OmegaConf

    start_layer = _parse_int(model_cfg, "vl_align_start_layer", 12)
    end_layer = _parse_int(model_cfg, "vl_align_end_layer", 17)
    if start_layer < 0 or end_layer < start_layer:
        raise ValueError(
            "Expected 0 <= vl_align_start_layer <= vl_align_end_layer, "
            f"got [{start_layer}, {end_layer}]"
        )

    aug_v_weight = _parse_nonneg_float(model_cfg, "aug_v_weight", 0.0)
    aug_v_rel_mse_weight = _parse_nonneg_float(model_cfg, "aug_v_rel_mse_weight", 0.5)
    raw_centered = OmegaConf.select(model_cfg, "aug_v_centered", default=False)
    if raw_centered is None:
        aug_v_centered = False
    elif isinstance(raw_centered, bool):
        aug_v_centered = raw_centered
    else:
        raise ValueError(f"Expected bool for aug_v_centered, got {raw_centered!r}")
    aug_v_var_weight = _parse_nonneg_float(model_cfg, "aug_v_var_weight", 0.25)
    aug_act_weight = _parse_nonneg_float(model_cfg, "aug_act_weight", 0.0)
    raw_time_mode = OmegaConf.select(model_cfg, "aug_act_time_mode", default="step")
    if raw_time_mode is None:
        aug_act_time_mode = "step"
    elif isinstance(raw_time_mode, bool) or not isinstance(raw_time_mode, str):
        raise ValueError(
            "Expected aug_act_time_mode in ('step', 'uniform', 'ode_kernel', 'high_t_rev'), "
            f"got {raw_time_mode!r}"
        )
    else:
        aug_act_time_mode = raw_time_mode.strip().lower()
    if aug_act_time_mode not in ("step", "uniform", "ode_kernel", "high_t_rev"):
        raise ValueError(
            "Expected aug_act_time_mode in ('step', 'uniform', 'ode_kernel', 'high_t_rev'), "
            f"got {raw_time_mode!r}"
        )
    aug_act_ode_sigma = _parse_nonneg_float(model_cfg, "aug_act_ode_sigma", 0.4)
    if aug_act_ode_sigma <= 0.0:
        raise ValueError(f"Expected aug_act_ode_sigma > 0, got {aug_act_ode_sigma}")
    aug_act_low_t_cutoff = _parse_nonneg_float(model_cfg, "aug_act_low_t_cutoff", 0.7)
    aug_act_low_t_boost = _parse_nonneg_float(model_cfg, "aug_act_low_t_boost", 2.0)
    aug_act_conf_tau = _parse_nonneg_float(model_cfg, "aug_act_conf_tau", 0.0)
    aug_fm_weight = _parse_nonneg_float(model_cfg, "aug_fm_weight", 0.0)
    raw_aug_mode = OmegaConf.select(model_cfg, "aug_mode", default="rtx_optical")
    if raw_aug_mode is None:
        aug_mode = "rtx_optical"
    elif isinstance(raw_aug_mode, bool) or not isinstance(raw_aug_mode, str):
        raise ValueError(
            f"Expected aug_mode in ('rtx_optical', 'generic'), got {raw_aug_mode!r}"
        )
    else:
        aug_mode = raw_aug_mode.strip().lower()
    if aug_mode not in ("rtx_optical", "generic"):
        raise ValueError(
            f"Expected aug_mode in ('rtx_optical', 'generic'), got {raw_aug_mode!r}"
        )
    aug_strength = _parse_nonneg_float(model_cfg, "aug_strength", 1.0)
    raw_aug_max_t = OmegaConf.select(model_cfg, "aug_max_t", default=None)
    if raw_aug_max_t is None:
        aug_max_t: float | None = None
    elif isinstance(raw_aug_max_t, bool):
        raise ValueError(f"Expected aug_max_t in (0, 1] or None, got {raw_aug_max_t!r}")
    else:
        aug_max_t = float(raw_aug_max_t)
        if not math.isfinite(aug_max_t) or not (0.0 < aug_max_t <= 1.0):
            raise ValueError(
                f"Expected aug_max_t in (0, 1] or None, got {raw_aug_max_t!r}"
            )
    base_v_anchor_weight = _parse_nonneg_float(model_cfg, "base_v_anchor_weight", 0.0)
    base_k_anchor_weight = _parse_nonneg_float(model_cfg, "base_k_anchor_weight", 0.0)
    geom_anchor_layer = _parse_int(model_cfg, "geom_anchor_layer", -1)
    geom_anchor_weight = _parse_nonneg_float(model_cfg, "geom_anchor_weight", 0.0)
    geom_anchor_pool_grid = _parse_int(model_cfg, "geom_anchor_pool_grid", 4)
    if geom_anchor_weight > 0.0:
        if geom_anchor_layer < 0:
            raise ValueError(
                "Expected geom_anchor_layer >= 0 when geom_anchor_weight > 0, "
                f"got {geom_anchor_layer}"
            )
        if geom_anchor_pool_grid < 2:
            raise ValueError(
                f"Expected geom_anchor_pool_grid >= 2, got {geom_anchor_pool_grid}"
            )

    repa_layer = _parse_int(model_cfg, "repa_layer", -1)
    repa_weight = _parse_nonneg_float(model_cfg, "repa_weight", 0.0)
    if repa_weight > 0.0 and repa_layer < 0:
        raise ValueError(
            f"Expected repa_layer >= 0 when repa_weight > 0, got {repa_layer}"
        )
    if (
        geom_anchor_weight > 0.0
        and repa_weight > 0.0
        and geom_anchor_layer != repa_layer
    ):
        raise ValueError(
            "geom_anchor_layer and repa_layer must match when both are enabled, "
            f"got {geom_anchor_layer} vs {repa_layer}"
        )

    cads_v_max_gamma = _parse_nonneg_float(model_cfg, "cads_v_max_gamma", 0.0)
    cads_tau = _parse_nonneg_float(model_cfg, "cads_tau", 0.3)
    if cads_v_max_gamma >= 1.0:
        raise ValueError(f"Expected cads_v_max_gamma in [0, 1), got {cads_v_max_gamma}")
    if cads_tau >= 1.0:
        raise ValueError(f"Expected cads_tau in [0, 1), got {cads_tau}")

    vlm_time_gate_floor = _parse_nonneg_float(model_cfg, "vlm_time_gate_floor", 1.0)
    vlm_time_gate_power = _parse_nonneg_float(model_cfg, "vlm_time_gate_power", 2.0)
    if vlm_time_gate_floor > 1.0:
        raise ValueError(
            f"Expected vlm_time_gate_floor in [0, 1], got {vlm_time_gate_floor}"
        )
    if vlm_time_gate_power <= 0.0:
        raise ValueError(f"Expected vlm_time_gate_power > 0, got {vlm_time_gate_power}")

    if not (0.0 < aug_act_low_t_cutoff <= 1.0):
        raise ValueError(
            f"Expected aug_act_low_t_cutoff in (0, 1], got {aug_act_low_t_cutoff}"
        )
    if aug_act_low_t_boost < 1.0:
        raise ValueError(
            f"Expected aug_act_low_t_boost >= 1.0, got {aug_act_low_t_boost}"
        )
    if (aug_v_weight > 0.0 or aug_act_weight > 0.0 or aug_fm_weight > 0.0) and (
        aug_strength <= 0.0
    ):
        raise ValueError(
            f"Expected aug_strength > 0 when aug consistency is enabled, got {aug_strength}"
        )

    raw_ckpt = OmegaConf.select(model_cfg, "base_v_anchor_ckpt_path", default="")
    ckpt_path = "" if raw_ckpt is None else str(raw_ckpt).strip()
    if not ckpt_path and (
        base_v_anchor_weight > 0.0
        or base_k_anchor_weight > 0.0
        or geom_anchor_weight > 0.0
        or repa_weight > 0.0
    ):
        ckpt_path = str(default_base_ckpt_path).strip()

    return VLConsistencyConfig(
        vl_align_start_layer=start_layer,
        vl_align_end_layer=end_layer,
        aug_v_weight=aug_v_weight,
        aug_v_rel_mse_weight=aug_v_rel_mse_weight,
        aug_v_centered=aug_v_centered,
        aug_v_var_weight=aug_v_var_weight,
        aug_act_weight=aug_act_weight,
        aug_act_time_mode=aug_act_time_mode,
        aug_act_ode_sigma=aug_act_ode_sigma,
        aug_act_low_t_cutoff=aug_act_low_t_cutoff,
        aug_act_low_t_boost=aug_act_low_t_boost,
        aug_act_conf_tau=aug_act_conf_tau,
        aug_fm_weight=aug_fm_weight,
        aug_mode=aug_mode,
        aug_strength=aug_strength,
        aug_max_t=aug_max_t,
        base_v_anchor_weight=base_v_anchor_weight,
        base_k_anchor_weight=base_k_anchor_weight,
        base_v_anchor_ckpt_path=ckpt_path,
        geom_anchor_layer=geom_anchor_layer,
        geom_anchor_weight=geom_anchor_weight,
        geom_anchor_pool_grid=geom_anchor_pool_grid,
        repa_layer=repa_layer,
        repa_weight=repa_weight,
        cads_v_max_gamma=cads_v_max_gamma,
        cads_tau=cads_tau,
        vlm_time_gate_floor=vlm_time_gate_floor,
        vlm_time_gate_power=vlm_time_gate_power,
    )


def _rand_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    *,
    device: torch.device,
    rng: torch.Generator | None,
) -> torch.Tensor:
    rng_device = rng.device if rng is not None else device
    u = torch.rand(shape, generator=rng, device=rng_device, dtype=torch.float32)
    return u.to(device=device) * (high - low) + low


def _rand_normal(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    rng: torch.Generator | None,
) -> torch.Tensor:
    rng_device = rng.device if rng is not None else device
    z = torch.randn(shape, generator=rng, device=rng_device, dtype=torch.float32)
    return z.to(device=device)


_UNIT_GRID_CACHE: dict[
    tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]
] = {}


def _get_unit_grid(
    h: int, w: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, h, w)
    cached = _UNIT_GRID_CACHE.get(key)
    if cached is None:
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(
            1, 1, h, 1
        )
        xx = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(
            1, 1, 1, w
        )
        cached = (yy, xx)
        if len(_UNIT_GRID_CACHE) < 32:
            _UNIT_GRID_CACHE[key] = cached
    return cached


def _rtx_appearance_aug_tensor(
    imgs: torch.Tensor,
    *,
    strength: float,
    rng: torch.Generator | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    s = float(strength)
    orig_dtype = imgs.dtype
    device = imgs.device
    n, h, w, c = imgs.shape
    x = (imgs.float() * 0.5 + 0.5).clamp_(0.0, 1.0).permute(0, 3, 1, 2).contiguous()

    # 1. Per-sample 3x3 random conv mix with per-channel stat matching.
    weight = _rand_normal((n * c, c, 3, 3), device=device, rng=rng) / math.sqrt(
        float(c * 9)
    )
    y = F.conv2d(
        x.reshape(1, n * c, h, w),
        weight,
        padding=1,
        groups=n,
    ).reshape(n, c, h, w)
    x_mean = x.mean(dim=(-2, -1), keepdim=True)
    x_std = x.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min_(1e-4)
    y_mean = y.mean(dim=(-2, -1), keepdim=True)
    y_std = y.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min_(1e-4)
    y.sub_(y_mean).div_(y_std).mul_(x_std).add_(x_mean)
    alpha = _rand_uniform(
        (n, 1, 1, 1),
        min(0.12 * s, 0.55),
        min(0.45 * s, 0.70),
        device=device,
        rng=rng,
    )
    x.mul_(1.0 - alpha).add_(y.mul_(alpha)).clamp_(0.0, 1.0)

    # 2. 2D smooth spatial illumination gain/bias + center-ROI soft blob.
    coarse = torch.cat(
        (
            1.0
            + _rand_uniform((n, 1, 4, 4), -0.35 * s, 0.35 * s, device=device, rng=rng),
            _rand_uniform((n, 1, 4, 4), -0.09 * s, 0.09 * s, device=device, rng=rng),
        ),
        dim=1,
    )
    maps = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
    gain_map = maps[:, 0:1]
    bias_map = maps[:, 1:2]
    yy, xx = _get_unit_grid(h, w, device)
    cy = _rand_uniform((n, 1, 1, 1), 0.25, 0.75, device=device, rng=rng)
    cx = _rand_uniform((n, 1, 1, 1), 0.25, 0.75, device=device, rng=rng)
    ry = _rand_uniform((n, 1, 1, 1), 0.14, 0.36, device=device, rng=rng)
    rx = _rand_uniform((n, 1, 1, 1), 0.14, 0.36, device=device, rng=rng)
    blob_amp = _rand_uniform((n, 1, 1, 1), -0.38 * s, 0.25 * s, device=device, rng=rng)
    blob = blob_amp * torch.exp(
        -0.5 * (((yy - cy) / ry).square() + ((xx - cx) / rx).square())
    )
    shade_gain = (gain_map + blob).clamp_(0.35, 1.75)
    x.mul_(shade_gain).add_(bias_map).clamp_(0.0, 1.0)

    # 3. Optical MTF / anti-aliasing softening (preserves pixel alignment).
    blur = F.avg_pool2d(
        F.avg_pool2d(x, kernel_size=3, stride=1, padding=1),
        kernel_size=3,
        stride=1,
        padding=1,
    )
    blur_alpha = _rand_uniform(
        (n, 1, 1, 1),
        0.0,
        min(0.85 * s, 0.90),
        device=device,
        rng=rng,
    )
    x.mul_(1.0 - blur_alpha).add_(blur.mul_(blur_alpha))

    # 4. Global gamma, ambient GI black-level lift, soft filmic rolloff, contrast, saturation.
    log_gamma = _rand_uniform((n, 1, 1, 1), -0.45 * s, 0.30 * s, device=device, rng=rng)
    x.clamp_min_(1e-5).pow_(torch.exp(log_gamma))
    black_lift = _rand_uniform(
        (n, 1, 1, 1), 0.0, min(0.24 * s, 0.30), device=device, rng=rng
    )
    x.mul_(1.0 - black_lift).add_(black_lift)
    exposure = _rand_uniform(
        (n, 1, 1, 1),
        max(0.65, 1.0 - 0.20 * s),
        1.0 + 0.45 * s,
        device=device,
        rng=rng,
    )
    # Soft-knee highlight rolloff prevents unnatural hard highlight clipping.
    x.mul_(exposure)
    knee = 0.80
    over = (x - knee).clamp_min_(0.0)
    x = torch.where(
        x > knee,
        knee + (1.0 - knee) * torch.tanh(over / (1.0 - knee)),
        x,
    ).clamp_(0.0, 1.0)
    contrast = _rand_uniform(
        (n, 1, 1, 1),
        max(0.45, 1.0 - 0.35 * s),
        1.0 + 0.20 * s,
        device=device,
        rng=rng,
    )
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    c_mean = gray.mean(dim=(-2, -1), keepdim=True)
    x.mul_(contrast).add_(c_mean * (1.0 - contrast)).clamp_(0.0, 1.0)
    sat = _rand_uniform(
        (n, 1, 1, 1),
        max(0.30, 1.0 - 0.35 * s),
        1.0 + 0.20 * s,
        device=device,
        rng=rng,
    )
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x.mul_(sat).add_(gray * (1.0 - sat)).clamp_(0.0, 1.0)

    aug = (x.permute(0, 2, 3, 1) * 2.0 - 1.0).to(dtype=orig_dtype)
    if valid_mask is not None:
        aug = torch.where(valid_mask, aug, imgs)
    return aug


def _generic_appearance_aug_tensor(
    imgs: torch.Tensor,
    *,
    strength: float,
    rng: torch.Generator | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    s = float(strength)
    orig_dtype = imgs.dtype
    device = imgs.device
    n, h, w, c = imgs.shape
    x = (imgs.float() * 0.5 + 0.5).clamp_(0.0, 1.0).permute(0, 3, 1, 2).contiguous()

    # 1. Per-sample 3x3 RandConv mix with per-channel stat matching.
    weight = _rand_normal((n * c, c, 3, 3), device=device, rng=rng) / math.sqrt(
        float(c * 9)
    )
    y = F.conv2d(x.reshape(1, n * c, h, w), weight, padding=1, groups=n).reshape(
        n, c, h, w
    )
    x_mean = x.mean(dim=(-2, -1), keepdim=True)
    x_std = x.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min_(1e-4)
    y_mean = y.mean(dim=(-2, -1), keepdim=True)
    y_std = y.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min_(1e-4)
    y.sub_(y_mean).div_(y_std).mul_(x_std).add_(x_mean)
    alpha = _rand_uniform(
        (n, 1, 1, 1), 0.0, min(0.45 * s, 0.65), device=device, rng=rng
    )
    x.mul_(1.0 - alpha).add_(y.mul_(alpha)).clamp_(0.0, 1.0)

    # 2. Symmetric isotropic 3x3 smoothing mix.
    blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    blur_alpha = _rand_uniform(
        (n, 1, 1, 1), 0.0, min(0.50 * s, 0.75), device=device, rng=rng
    )
    x.mul_(1.0 - blur_alpha).add_(blur.mul_(blur_alpha))

    # 3. Symmetric global photometric jitter (gamma, gain, contrast, saturation).
    log_gamma = _rand_uniform((n, 1, 1, 1), -0.35 * s, 0.35 * s, device=device, rng=rng)
    x.clamp_min_(1e-5).pow_(torch.exp(log_gamma))
    gain = _rand_uniform(
        (n, 1, 1, 1),
        max(0.5, 1.0 - 0.30 * s),
        1.0 + 0.30 * s,
        device=device,
        rng=rng,
    )
    x.mul_(gain).clamp_(0.0, 1.0)
    contrast = _rand_uniform(
        (n, 1, 1, 1),
        max(0.5, 1.0 - 0.30 * s),
        1.0 + 0.30 * s,
        device=device,
        rng=rng,
    )
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    c_mean = gray.mean(dim=(-2, -1), keepdim=True)
    x.mul_(contrast).add_(c_mean * (1.0 - contrast)).clamp_(0.0, 1.0)
    sat = _rand_uniform(
        (n, 1, 1, 1),
        max(0.5, 1.0 - 0.30 * s),
        1.0 + 0.30 * s,
        device=device,
        rng=rng,
    )
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x.mul_(sat).add_(gray * (1.0 - sat)).clamp_(0.0, 1.0)

    aug = (x.permute(0, 2, 3, 1) * 2.0 - 1.0).to(dtype=orig_dtype)
    if valid_mask is not None:
        aug = torch.where(valid_mask, aug, imgs)
    return aug


def _apply_batched_camera_aug(
    images: dict[str, torch.Tensor],
    *,
    aug_fn: Any,
    strength: float,
    rng: torch.Generator | None,
    image_masks: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    if not images:
        return {}
    if strength <= 0.0:
        return {k: v.clone() for k, v in images.items()}

    keys = list(images.keys())
    imgs = [images[k] for k in keys]
    for key, img in zip(keys, imgs, strict=True):
        if img.ndim != 4 or img.shape[-1] != 3:
            raise ValueError(
                f"Expected image {key!r} with shape (B, H, W, 3), got {tuple(img.shape)}"
            )

    first = imgs[0]
    if len(imgs) > 1 and all(
        img.shape == first.shape
        and img.dtype == first.dtype
        and img.device == first.device
        for img in imgs[1:]
    ):
        num_cams = len(imgs)
        batch_size = first.shape[0]
        flat_imgs = torch.stack(imgs, dim=0).reshape(
            num_cams * batch_size, *first.shape[1:]
        )
        valid_mask: torch.Tensor | None = None
        if image_masks is not None and any(k in image_masks for k in keys):
            valid_mask = torch.stack(
                [
                    image_masks[k].to(device=first.device, dtype=torch.bool)
                    if k in image_masks
                    else torch.ones(
                        (batch_size,), dtype=torch.bool, device=first.device
                    )
                    for k in keys
                ],
                dim=0,
            ).reshape(num_cams * batch_size, 1, 1, 1)
        aug_flat = aug_fn(
            flat_imgs, strength=strength, rng=rng, valid_mask=valid_mask
        ).view(num_cams, batch_size, *first.shape[1:])
        return {k: aug_flat[i] for i, k in enumerate(keys)}

    out: dict[str, torch.Tensor] = {}
    for key, img in zip(keys, imgs, strict=True):
        valid_mask = (
            image_masks[key]
            .to(device=img.device, dtype=torch.bool)
            .view(img.shape[0], 1, 1, 1)
            if (image_masks is not None and key in image_masks)
            else None
        )
        out[key] = aug_fn(img, strength=strength, rng=rng, valid_mask=valid_mask)
    return out


@torch.no_grad()
def apply_rtx_appearance_aug(
    images: dict[str, torch.Tensor],
    *,
    strength: float = 1.0,
    rng: torch.Generator | None = None,
    image_masks: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply geometry-preserving RTX-subspace appearance perturbations.

    Each camera image tensor ``(B, H, W, C)`` in ``[-1, 1]`` is transformed
    independently per batch element and per camera without changing pixel
    coordinates, preserving exact patch correspondence with the clean view:
      1. Multi-scale per-sample 3x3 random conv texture/reflectance mixing;
      2. 2D smooth illumination field + center-ROI elliptical shadow/specular blob;
      3. Pixel-aligned optical MTF softening (double 3x3 box-Gaussian mix);
      4. Global gamma, ambient black-level lift, soft-knee exposure rolloff,
         contrast, and saturation shift.
    """
    return _apply_batched_camera_aug(
        images,
        aug_fn=_rtx_appearance_aug_tensor,
        strength=strength,
        rng=rng,
        image_masks=image_masks,
    )


@torch.no_grad()
def apply_generic_appearance_aug(
    images: dict[str, torch.Tensor],
    *,
    strength: float = 1.0,
    rng: torch.Generator | None = None,
    image_masks: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply symmetric, domain-agnostic pixel-aligned appearance perturbations.

    Uses only three universal, zero-renderer-prior transformations per camera:
      1. Stat-matched 3x3 random convolution (RandConv) texture blend;
      2. Isotropic 3x3 smoothing mix;
      3. Symmetric gamma, exposure, contrast, and saturation jitter.
    """
    return _apply_batched_camera_aug(
        images,
        aug_fn=_generic_appearance_aug_tensor,
        strength=strength,
        rng=rng,
        image_masks=image_masks,
    )


@torch.no_grad()
def apply_appearance_aug(
    images: dict[str, torch.Tensor],
    *,
    mode: str = "rtx_optical",
    strength: float = 1.0,
    rng: torch.Generator | None = None,
    image_masks: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Dispatch pixel-aligned appearance perturbation by configured mode."""
    if mode == "rtx_optical":
        return apply_rtx_appearance_aug(
            images, strength=strength, rng=rng, image_masks=image_masks
        )
    if mode == "generic":
        return apply_generic_appearance_aug(
            images, strength=strength, rng=rng, image_masks=image_masks
        )
    raise ValueError(f"Expected aug_mode in ('rtx_optical', 'generic'), got {mode!r}")


def _masked_token_mean(
    values: torch.Tensor, prefix_mask: torch.Tensor | None
) -> torch.Tensor:
    """Average ``(B, T, K)`` or packed ``(1, N_valid, K)`` over valid tokens."""
    if prefix_mask is None:
        return values.mean()
    mask = prefix_mask.to(device=values.device, dtype=values.dtype).unsqueeze(-1)
    denom = (mask.sum() * values.shape[-1]).clamp_min(1.0)
    return (values * mask).sum() / denom


def _center_valid_tokens(
    values: torch.Tensor,
    prefix_mask: torch.Tensor | None,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract valid-token mean per KV head and return (centered, rms_std)."""
    eps_sq = eps * eps
    if prefix_mask is None:
        mean = values.mean(dim=(0, 1), keepdim=True)
        centered = values - mean
        var = centered.square().mean(dim=(0, 1))
        return centered, (var + eps_sq).sqrt()
    mask = prefix_mask.to(device=values.device, dtype=values.dtype)[..., None, None]
    denom = mask.sum(dim=(0, 1), keepdim=True).clamp_min(1.0)
    mean = (values * mask).sum(dim=(0, 1), keepdim=True) / denom
    centered = (values - mean) * mask
    var = (
        (centered.square().sum(dim=(0, 1), keepdim=True) / denom).squeeze(0).squeeze(0)
    )
    return centered, (var + eps_sq).sqrt()


def compute_prefix_v_consistency_loss(
    clean_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    aug_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layers: set[int],
    *,
    rel_mse_weight: float = 0.5,
    centered: bool = False,
    var_weight: float = 0.25,
    prefix_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Align augmented-view prefix ``V_pre`` to stop-grad clean-view ``V_pre``.

    When ``centered=True``, subtracts the valid-token mean per KV head before
    computing cosine/relative-MSE alignment and adds a variance-preservation
    hinge so the encoder cannot cheat the loss via constant-mode inflation.
    """
    layer_losses = []
    layer_cos = []
    layer_rel_mse = []
    layer_std_ratio = []
    for lyr in sorted(layers):
        v_clean = clean_kv_map[lyr][1].detach().float()
        v_aug = aug_kv_map[lyr][1].float()
        if v_clean.shape != v_aug.shape:
            raise ValueError(
                f"Layer {lyr} V_pre shape mismatch: clean={tuple(v_clean.shape)} "
                f"vs aug={tuple(v_aug.shape)}"
            )
        if centered:
            vc_eval, std_clean = _center_valid_tokens(v_clean, prefix_mask, eps=eps)
            va_eval, std_aug = _center_valid_tokens(v_aug, prefix_mask, eps=eps)
            std_ratio = std_aug / std_clean.detach().clamp_min(eps)
            var_hinge = F.relu(1.0 - std_ratio).mean()
            layer_std_ratio.append(std_ratio.mean().detach())
        else:
            vc_eval = v_clean
            va_eval = v_aug
            var_hinge = None
        cos = F.cosine_similarity(va_eval, vc_eval, dim=-1, eps=eps)
        cos_dist = 1.0 - cos
        rel_mse = (va_eval - vc_eval).square().sum(dim=-1) / (
            vc_eval.square().sum(dim=-1).clamp_min(eps)
        )
        elem = cos_dist + float(rel_mse_weight) * rel_mse
        lyr_loss = _masked_token_mean(elem, prefix_mask)
        if var_hinge is not None and var_weight > 0.0:
            lyr_loss = lyr_loss + float(var_weight) * var_hinge
        layer_losses.append(lyr_loss)
        layer_cos.append(_masked_token_mean(cos.detach(), prefix_mask))
        layer_rel_mse.append(_masked_token_mean(rel_mse.detach(), prefix_mask))

    loss = torch.stack(layer_losses).mean()
    metrics = {
        "vl/v_aug_loss": loss.detach(),
        "vl/v_aug_cos": torch.stack(layer_cos).mean().detach(),
        "vl/v_aug_rel_mse": torch.stack(layer_rel_mse).mean().detach(),
    }
    if layer_std_ratio:
        metrics["vl/v_aug_std_ratio"] = torch.stack(layer_std_ratio).mean().detach()
    return loss, metrics


def compute_prefix_base_direction_loss(
    clean_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    base_kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layers: set[int],
    *,
    v_weight: float,
    k_weight: float = 0.0,
    prefix_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pure cosine direction anchor against frozen pretrained prefix K/V."""
    v_losses, v_cos_list = [], []
    k_losses, k_cos_list = [], []
    for lyr in sorted(layers):
        k_clean, v_clean = clean_kv_map[lyr]
        k_base, v_base = base_kv_map[lyr]
        if v_weight > 0.0:
            vc = v_clean.float()
            vb = v_base.detach().float()
            cos_v = F.cosine_similarity(vc, vb, dim=-1, eps=eps)
            v_losses.append(_masked_token_mean(1.0 - cos_v, prefix_mask))
            v_cos_list.append(_masked_token_mean(cos_v.detach(), prefix_mask))
        if k_weight > 0.0:
            kc = k_clean.float()
            kb = k_base.detach().float()
            cos_k = F.cosine_similarity(kc, kb, dim=-1, eps=eps)
            k_losses.append(_masked_token_mean(1.0 - cos_k, prefix_mask))
            k_cos_list.append(_masked_token_mean(cos_k.detach(), prefix_mask))

    total = torch.zeros((), device=next(iter(clean_kv_map.values()))[1].device)
    metrics: dict[str, torch.Tensor] = {}
    if v_losses:
        v_loss = torch.stack(v_losses).mean()
        total = total + float(v_weight) * v_loss
        metrics["vl/v_base_loss"] = v_loss.detach()
        metrics["vl/v_base_cos"] = torch.stack(v_cos_list).mean().detach()
    if k_losses:
        k_loss = torch.stack(k_losses).mean()
        total = total + float(k_weight) * k_loss
        metrics["vl/k_base_loss"] = k_loss.detach()
        metrics["vl/k_base_cos"] = torch.stack(k_cos_list).mean().detach()
    return total, metrics


def reduce_per_sample_action_loss(
    per_elem: torch.Tensor,
    *,
    use_action_chunk_loss: bool = False,
    action_chunk: int | None = None,
    action_env_dim: int | None = None,
    action_loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average per-element action loss ``(B, H, D)`` into per-sample ``(B,)``."""
    mask = action_loss_mask
    if mask is not None:
        mask = torch.as_tensor(mask, device=per_elem.device, dtype=torch.bool)
    if use_action_chunk_loss:
        horizon = action_chunk if action_chunk is not None else per_elem.shape[1]
        env_dim = action_env_dim if action_env_dim is not None else per_elem.shape[-1]
        per_elem = per_elem[:, :horizon, :env_dim]
        if mask is not None:
            mask = mask[:, :horizon, :env_dim]
    if mask is not None:
        valid_counts = mask.sum(dim=(1, 2)).clamp_min(1)
        return per_elem.masked_fill(~mask, 0.0).sum(dim=(1, 2)) / valid_counts
    return per_elem.mean(dim=(1, 2))


def compute_time_weighted_velocity_consistency_loss(
    v_aug: torch.Tensor,
    v_clean: torch.Tensor,
    time: torch.Tensor,
    *,
    time_mode: str = "step",
    ode_sigma: float = 0.4,
    low_t_cutoff: float = 0.7,
    low_t_boost: float = 2.0,
    clean_sample_losses: torch.Tensor | None = None,
    conf_tau: float = 0.0,
    use_action_chunk_loss: bool = False,
    action_chunk: int | None = None,
    action_env_dim: int | None = None,
    action_loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stop-grad Action Expert velocity consistency with flow-time and confidence weighting."""
    per_elem = torch.square(v_aug.float() - v_clean.detach().float())
    sample_losses = reduce_per_sample_action_loss(
        per_elem,
        use_action_chunk_loss=use_action_chunk_loss,
        action_chunk=action_chunk,
        action_env_dim=action_env_dim,
        action_loss_mask=action_loss_mask,
    )

    t = time.to(device=sample_losses.device, dtype=torch.float32)
    if time_mode == "step":
        raw_w = torch.where(
            t <= float(low_t_cutoff),
            torch.full_like(t, float(low_t_boost)),
            torch.ones_like(t),
        )
    elif time_mode == "uniform":
        raw_w = torch.ones_like(t)
    elif time_mode == "ode_kernel":
        if not math.isfinite(ode_sigma) or ode_sigma <= 0.0:
            raise ValueError(f"Expected finite ode_sigma > 0, got {ode_sigma!r}")
        sig_sq = float(ode_sigma) ** 2
        raw_w = sig_sq / (sig_sq + t.square())
    elif time_mode == "high_t_rev":
        if not math.isfinite(ode_sigma) or ode_sigma <= 0.0:
            raise ValueError(f"Expected finite ode_sigma > 0, got {ode_sigma!r}")
        sig_sq = float(ode_sigma) ** 2
        raw_w = t.square() / (sig_sq + t.square())
    else:
        raise ValueError(
            "Expected time_mode in ('step', 'uniform', 'ode_kernel', 'high_t_rev'), "
            f"got {time_mode!r}"
        )
    w_t = raw_w / raw_w.mean().clamp_min(1e-6)
    if not math.isfinite(conf_tau) or conf_tau < 0.0:
        raise ValueError(f"Expected finite conf_tau >= 0, got {conf_tau!r}")
    if conf_tau > 0.0:
        if clean_sample_losses is None:
            raise ValueError("conf_tau > 0 requires clean_sample_losses")
        c_loss = clean_sample_losses.detach().to(
            device=sample_losses.device, dtype=torch.float32
        )
        if c_loss.shape != sample_losses.shape:
            raise ValueError(
                f"Expected clean_sample_losses shape {tuple(sample_losses.shape)}, "
                f"got {tuple(c_loss.shape)}"
            )
        w_conf = torch.exp(-c_loss / float(conf_tau))
        w_t = w_t * w_conf
    return (w_t * sample_losses).mean()


def _unpack_clean_prefix_hidden(
    hidden: torch.Tensor,
    *,
    packed_meta: Any | None,
    batch_size: int,
) -> torch.Tensor:
    """Return dense ``(batch_size, prefix_length, D)`` clean prefix hidden states."""
    if packed_meta is None:
        return hidden[:batch_size]
    prefix_len = int(packed_meta.prefix_length)
    if packed_meta.prefix_cu_seqlens.shape[0] == batch_size + 1:
        clean_flat_idx = packed_meta.flat_valid_indices
        clean_tok = hidden[0]
    else:
        n_clean = int(packed_meta.prefix_cu_seqlens[batch_size].item())
        clean_flat_idx = packed_meta.flat_valid_indices[:n_clean]
        clean_tok = hidden[0, :n_clean]
    dense = clean_tok.new_zeros((batch_size * prefix_len, clean_tok.shape[-1]))
    dense.index_copy_(0, clean_flat_idx, clean_tok)
    return dense.view(batch_size, prefix_len, clean_tok.shape[-1])


def compute_external_gram_geometry_loss(
    student_h: torch.Tensor,
    base_h: torch.Tensor,
    image_slices: dict[str, slice],
    image_masks: dict[str, torch.Tensor],
    *,
    batch_size: int,
    student_packed_meta: Any | None = None,
    base_packed_meta: Any | None = None,
    pool_grid: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Coordinate-free external-view patch Gram geometry anchor.

    Zero host sync when ``student_packed_meta`` contains only clean rows
    (``aug_enabled=False``). Pools each present external camera's patch tokens
    to ``pool_grid x pool_grid``, centers across the pooled spatial tokens,
    row-normalizes in FP32, and matches off-diagonal entries of ``G = H @ H.T``
    against the frozen base teacher.
    """
    stu_dense = _unpack_clean_prefix_hidden(
        student_h, packed_meta=student_packed_meta, batch_size=batch_size
    )
    base_dense = _unpack_clean_prefix_hidden(
        base_h.detach(), packed_meta=base_packed_meta, batch_size=batch_size
    )
    ext_keys = [
        k for k in image_slices if "wrist" not in k.lower() and k in image_masks
    ]
    if not ext_keys:
        zero = student_h.sum(dtype=torch.float32) * 0.0
        return zero, {
            "vl/geom_h_loss": zero.detach(),
            "vl/geom_h_views": torch.zeros(
                (), device=stu_dense.device, dtype=torch.float32
            ),
        }

    p_tok = pool_grid * pool_grid
    offdiag = ~torch.eye(p_tok, dtype=torch.bool, device=stu_dense.device)
    weighted_sum = student_h.sum(dtype=torch.float32) * 0.0
    total_views = torch.zeros((), device=stu_dense.device, dtype=torch.float32)

    for key in ext_keys:
        valid_f = image_masks[key][:batch_size].to(
            device=stu_dense.device, dtype=torch.float32
        )
        sl = image_slices[key]
        hs = stu_dense[:, sl, :].float()
        hb = base_dense[:, sl, :].float()
        bsz, n_patches, dim = hs.shape
        g_in = math.isqrt(n_patches)
        if g_in * g_in != n_patches:
            raise ValueError(
                f"Expected square patch count for {key!r}, got {n_patches}"
            )
        hs_pool = (
            F.adaptive_avg_pool2d(
                hs.view(bsz, g_in, g_in, dim).permute(0, 3, 1, 2),
                (pool_grid, pool_grid),
            )
            .flatten(2)
            .transpose(1, 2)
        )
        hb_pool = (
            F.adaptive_avg_pool2d(
                hb.view(bsz, g_in, g_in, dim).permute(0, 3, 1, 2),
                (pool_grid, pool_grid),
            )
            .flatten(2)
            .transpose(1, 2)
        )
        hs_c = hs_pool - hs_pool.mean(dim=1, keepdim=True)
        hb_c = hb_pool - hb_pool.mean(dim=1, keepdim=True)
        hs_n = F.normalize(hs_c, p=2, dim=-1, eps=eps)
        hb_n = F.normalize(hb_c, p=2, dim=-1, eps=eps)
        gs = torch.bmm(hs_n, hs_n.transpose(1, 2))
        gb = torch.bmm(hb_n, hb_n.transpose(1, 2))
        per_sample_mse = (gs - gb).square()[:, offdiag].mean(dim=-1)
        weighted_sum = weighted_sum + (per_sample_mse * valid_f).sum()
        total_views = total_views + valid_f.sum()

    loss = weighted_sum / total_views.clamp_min(1.0)
    return loss, {
        "vl/geom_h_loss": loss.detach(),
        "vl/geom_h_views": total_views.detach(),
    }


def compute_external_repa_loss(
    student_h: torch.Tensor,
    base_h: torch.Tensor,
    repa_proj: torch.nn.Module,
    image_slices: dict[str, slice],
    image_masks: dict[str, torch.Tensor],
    *,
    batch_size: int,
    student_packed_meta: Any | None = None,
    base_packed_meta: Any | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Non-rigid REPA token-wise cosine alignment on external visual tokens.

    Projects student middle-layer hidden states through a trainable linear map
    ``repa_proj`` so the VLM may rotate representations for the action interface
    while preserving linear decodability of pretrained base visual features.
    """
    stu_dense = _unpack_clean_prefix_hidden(
        student_h, packed_meta=student_packed_meta, batch_size=batch_size
    )
    base_dense = _unpack_clean_prefix_hidden(
        base_h.detach(), packed_meta=base_packed_meta, batch_size=batch_size
    )
    ext_keys = [
        k for k in image_slices if "wrist" not in k.lower() and k in image_masks
    ]
    if not ext_keys:
        zero = student_h.sum(dtype=torch.float32) * 0.0
        return zero, {
            "vl/repa_loss": zero.detach(),
            "vl/repa_views": torch.zeros(
                (), device=stu_dense.device, dtype=torch.float32
            ),
        }

    proj_dtype = next(repa_proj.parameters()).dtype
    weighted_sum = student_h.sum(dtype=torch.float32) * 0.0
    total_views = torch.zeros((), device=stu_dense.device, dtype=torch.float32)

    for key in ext_keys:
        valid_f = image_masks[key][:batch_size].to(
            device=stu_dense.device, dtype=torch.float32
        )
        sl = image_slices[key]
        hs = stu_dense[:, sl, :].to(dtype=proj_dtype)
        hb = base_dense[:, sl, :].float()
        pred = repa_proj(hs).float()
        pred_n = F.normalize(pred, p=2, dim=-1, eps=eps)
        base_n = F.normalize(hb, p=2, dim=-1, eps=eps)
        per_sample_loss = (1.0 - (pred_n * base_n).sum(dim=-1)).mean(dim=-1)
        weighted_sum = weighted_sum + (per_sample_loss * valid_f).sum()
        total_views = total_views + valid_f.sum()

    loss = weighted_sum / total_views.clamp_min(1.0)
    return loss, {
        "vl/repa_loss": loss.detach(),
        "vl/repa_views": total_views.detach(),
    }


def build_prefix_kv_grad_scale(
    time: torch.Tensor,
    *,
    prefix_length: int,
    floor: float,
    power: float,
    packed_meta: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token VLM->AE flow-time gradient gate ``g(t) = floor + (1-floor)*t^p``.

    Returns ``(token_gate, mean_gate)`` shaped ``(1, N_valid, 1, 1)`` for packed
    attention or ``(B, prefix_length, 1, 1)`` for dense attention.
    """
    t = time.detach().float().clamp(0.0, 1.0)
    g_sample = float(floor) + (1.0 - float(floor)) * t.pow(float(power))
    if packed_meta is not None:
        rows = packed_meta.flat_valid_indices // int(packed_meta.prefix_length)
        token_gate = g_sample[rows].view(1, -1, 1, 1)
    else:
        token_gate = g_sample.view(-1, 1, 1, 1).expand(-1, int(prefix_length), 1, 1)
    return token_gate, g_sample.mean().detach()


def build_prefix_v_cads_gamma(
    time: torch.Tensor,
    image_slices: dict[str, slice],
    *,
    prefix_length: int,
    max_gamma: float,
    tau: float,
    packed_meta: Any | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Build per-token CADS-V annealing schedule restricted to external visual tokens.

    Returns ``(token_gamma, mean_gamma)`` where non-external tokens (wrist,
    language, state) have exact ``gamma = 0.0``.
    """
    device = time.device
    t = time.detach().float().clamp(0.0, 1.0)
    gamma_sample = float(max_gamma) * ((t - float(tau)) / (1.0 - float(tau))).clamp(
        0.0, 1.0
    )
    ext_slices = [sl for key, sl in image_slices.items() if "wrist" not in key.lower()]
    if not ext_slices:
        return None, torch.zeros((), device=device, dtype=torch.float32)
    ext_token_mask = torch.zeros(
        (int(prefix_length),), dtype=torch.float32, device=device
    )
    for sl in ext_slices:
        ext_token_mask[sl] = 1.0

    dense_gamma = gamma_sample[:, None] * ext_token_mask[None, :]
    if packed_meta is not None:
        token_gamma = dense_gamma.reshape(-1)[packed_meta.flat_valid_indices].view(
            1, -1, 1, 1
        )
    else:
        token_gamma = dense_gamma.unsqueeze(-1).unsqueeze(-1)
    return token_gamma, gamma_sample.mean().detach()
