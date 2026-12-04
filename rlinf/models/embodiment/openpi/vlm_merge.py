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

"""Canonical 667-key Pi0.5 VLM weight-merging rules and in-place checkpoint merge."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CkptSpec:
    """Parsed checkpoint specification with optional inline VLM merge mode."""

    name: str
    path: Path
    lm_merge_alpha: float | None = None
    merge_mode: str | None = None

    @property
    def has_inline_merge(self) -> bool:
        return self.lm_merge_alpha is not None or self.merge_mode is not None


def is_vlm_key(k: str) -> bool:
    """Return True if ``k`` belongs to the PaliGemma VLM/SigLIP tower (never Action Expert)."""
    if k.startswith("img."):
        return True
    if k == "llm.embedder.embedding.weight":
        return True
    if k == "llm.final_norms.0.scale":
        return True
    if k.startswith("llm.layers."):
        parts = k.split(".", 3)
        if len(parts) < 4:
            return False
        rest = parts[3]
        return (
            (".0." in ("." + rest))
            or rest.endswith(".0.scale")
            or rest.endswith(".0.weight")
            or rest.startswith("mlps.0.")
        )
    return False


def compute_vlm_merge_alpha(
    pname: str, merge_mode: str, num_layers: int = 18
) -> float | None:
    """Return interpolation alpha in [0, 1] (0=base, 1=ft) for a parameter, or None if untouched.

    Supported merge_mode strings:
      - ``lm_alpha:<float>``: RETAIN LM-only merge (146 VLM LM keys; SigLIP & AE untouched)
      - ``hardreset_l10_17``: Inverted-polarity reset (VLM L10..17 + final_norms.0 = base; SigLIP + L0..9 + AE untouched)
      - ``forward_l0_9``: Forward-polarity reset (SigLIP + embedder + VLM L0..9 = base; L10..17 + AE untouched)
      - ``siglip_only_base``: Revert only SigLIP ``img.*`` to base (331 keys)
      - ``lines_ramp:<a0>:<a1>`` (or ``lines_ramp`` defaulting to 0.1:0.9): SigLIP=base, embedder=a0,
        VLM L0..L17 linearly ramped a0 -> a1, final_norms.0=a1; AE untouched
    """
    if merge_mode.startswith("lm_alpha:"):
        alpha = float(merge_mode.split(":", 1)[1])
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"lm_alpha must be in [0, 1], got {alpha}")
        if is_vlm_key(pname) and not pname.startswith("img."):
            return alpha
        return None

    if merge_mode == "siglip_only_base":
        return 0.0 if pname.startswith("img.") else None

    layer_idx: int | None = None
    is_vlm_layer = False
    if pname.startswith("llm.layers."):
        parts = pname.split(".", 3)
        if len(parts) == 4 and parts[2].isdigit():
            layer_idx = int(parts[2])
            rest = parts[3]
            is_vlm_layer = (
                (".0." in ("." + rest))
                or rest.endswith(".0.scale")
                or rest.endswith(".0.weight")
                or rest.startswith("mlps.0.")
            )

    if merge_mode == "hardreset_l10_17":
        if pname == "llm.final_norms.0.scale":
            return 0.0
        if is_vlm_layer and layer_idx is not None and layer_idx >= 10:
            return 0.0
        return None

    if merge_mode == "forward_l0_9":
        if pname.startswith("img.") or pname == "llm.embedder.embedding.weight":
            return 0.0
        if is_vlm_layer and layer_idx is not None and layer_idx <= 9:
            return 0.0
        return None

    if merge_mode == "lines_ramp" or merge_mode.startswith("lines_ramp:"):
        if merge_mode == "lines_ramp":
            a0, a1 = 0.1, 0.9
        else:
            parts = merge_mode.split(":")
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid lines_ramp spec (expected lines_ramp:<a0>:<a1>): {merge_mode!r}"
                )
            a0, a1 = float(parts[1]), float(parts[2])
        if not (0.0 <= a0 <= 1.0 and 0.0 <= a1 <= 1.0):
            raise ValueError(
                f"lines_ramp bounds must be in [0, 1], got ({a0}, {a1})"
            )
        if pname.startswith("img."):
            return 0.0
        if pname == "llm.embedder.embedding.weight":
            return a0
        if pname == "llm.final_norms.0.scale":
            return a1
        if is_vlm_layer and layer_idx is not None:
            denom = max(num_layers - 1, 1)
            return a0 + (a1 - a0) * (layer_idx / denom)
        return None

    raise ValueError(f"Unknown @merge mode: {merge_mode!r}")


def _parse_path_and_merge(raw: str) -> tuple[Path, float | None, str | None]:
    lm_alpha: float | None = None
    merge_mode: str | None = None
    if "@lm_alpha=" in raw and "@merge=" in raw:
        raise ValueError(
            f"Cannot combine both @lm_alpha= and @merge= in checkpoint spec: {raw!r}"
        )
    if "@lm_alpha=" in raw:
        path_str, alpha_str = raw.split("@lm_alpha=", 1)
        lm_alpha = float(alpha_str)
        merge_mode = f"lm_alpha:{lm_alpha}"
        compute_vlm_merge_alpha("llm.embedder.embedding.weight", merge_mode)
    elif "@merge=" in raw:
        path_str, mode_str = raw.split("@merge=", 1)
        merge_mode = mode_str.strip()
        compute_vlm_merge_alpha("llm.embedder.embedding.weight", merge_mode)
    else:
        path_str = raw
    path_clean = path_str.strip()
    if not path_clean:
        raise ValueError(f"Empty checkpoint path in {raw!r}")
    return Path(path_clean), lm_alpha, merge_mode


def parse_model_spec(raw: str) -> tuple[Path, str | None]:
    """Parse ``path``, ``path@lm_alpha=<float>``, or ``path@merge=<mode>``."""
    path, _, merge_mode = _parse_path_and_merge(raw)
    return path, merge_mode


def parse_ckpt_spec(raw: str) -> CkptSpec:
    """Parse ``name=path``, ``name=path@lm_alpha=0.6``, or ``name=path@merge=<mode>``."""
    if "=" not in raw:
        raise ValueError(
            f"Invalid --ckpts entry (expected name=path[@lm_alpha=<float>|@merge=<mode>]): {raw!r}"
        )
    name, rest = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty checkpoint name in {raw!r}")
    path, lm_alpha, merge_mode = _parse_path_and_merge(rest)
    return CkptSpec(
        name=name,
        path=path,
        lm_merge_alpha=lm_alpha,
        merge_mode=merge_mode,
    )


def _is_bare_pi0_safetensors(keys: list[str]) -> bool:
    """Return True only if every key is already in converted bare Pi0 layout."""
    from rlinf.models.embodiment.openpi.checkpoint import (
        _FSDP_WRAPPER_PREFIXES,
        _OLD_OPENPI_PREFIX,
        _OLD_WRAPPER_MODEL_PREFIX,
    )

    if not keys:
        return False
    for key in keys:
        if key.startswith(_OLD_OPENPI_PREFIX):
            return False
        if key.startswith(_OLD_WRAPPER_MODEL_PREFIX):
            return False
        if any(key.startswith(prefix) for prefix in _FSDP_WRAPPER_PREFIXES):
            return False
    return True


def load_normalized_base_state_dict(
    base_ckpt: str | Path,
    needed_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Load and normalize a base checkpoint (single/sharded safetensors or full_weights.pt).

    Reuses ``rlinf.models.embodiment.openpi.checkpoint`` conversion chain so legacy
    ``paligemma_with_expert.*`` weights (including sharded indexes) are converted
    identically to ``get_model()``. Uses selective ``safe_open`` only when a single
    safetensors file is verified to already use bare converted keys containing all
    ``needed_keys``.
    """
    import torch

    from rlinf.models.embodiment.openpi.checkpoint import (
        _convert_official_openpi_keys,
        _load_safetensors_state_dict,
        _normalize_state_dict,
        resolve_full_weights,
        resolve_model_safetensors,
    )
    from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict

    ckpt_path = Path(base_ckpt).expanduser()
    safetensors_path = resolve_model_safetensors(ckpt_path)
    full_weights_path = resolve_full_weights(ckpt_path)

    if safetensors_path is not None:
        if (
            needed_keys is not None
            and not safetensors_path.name.endswith(".safetensors.index.json")
        ):
            import safetensors

            with safetensors.safe_open(
                str(safetensors_path), framework="pt", device="cpu"
            ) as handle:
                header_keys = list(handle.keys())
                if _is_bare_pi0_safetensors(header_keys) and needed_keys.issubset(
                    header_keys
                ):
                    return {k: handle.get_tensor(k) for k in needed_keys}

        raw_sd = _load_safetensors_state_dict(safetensors_path)
        state_dict = _convert_official_openpi_keys(
            _normalize_state_dict(raw_sd),
            str(safetensors_path),
        )
        del raw_sd
    elif full_weights_path is not None:
        loaded = torch.load(
            str(full_weights_path), map_location="cpu", weights_only=False
        )
        raw_sd = as_state_dict(loaded)
        state_dict = _convert_official_openpi_keys(
            _normalize_state_dict(raw_sd),
            str(full_weights_path),
        )
        del loaded, raw_sd
    else:
        raise FileNotFoundError(
            f"No model.safetensors, model.safetensors.index.json, or full_weights.pt found under {ckpt_path}"
        )

    if needed_keys is not None:
        state_dict = {k: v for k, v in state_dict.items() if k in needed_keys}
    return state_dict


def apply_vlm_merge_from_state_dict(
    model: Any,
    base_sd: dict[str, Any],
    merge_mode: str,
    *,
    num_layers: int = 18,
) -> dict[str, int]:
    """Merge ``base_sd`` into ``model`` parameters in-place while preserving mixed param dtypes."""
    import torch

    modified_keys = 0
    ae_modified_keys = 0
    with torch.no_grad():
        for pname, param in model.named_parameters():
            alpha = compute_vlm_merge_alpha(pname, merge_mode, num_layers=num_layers)
            if alpha is None:
                continue
            if not is_vlm_key(pname):
                ae_modified_keys += 1
                raise RuntimeError(
                    f"Refusing to modify non-VLM / Action Expert parameter {pname!r} under merge_mode={merge_mode!r}"
                )
            if pname not in base_sd:
                raise KeyError(
                    f"Base checkpoint is missing VLM parameter {pname!r} required by merge_mode={merge_mode!r}"
                )
            base_tensor = base_sd[pname]
            if tuple(base_tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for parameter {pname!r}: model={tuple(param.shape)} vs base={tuple(base_tensor.shape)}"
                )
            vb = base_tensor.to(device=param.device, dtype=torch.float32)
            vf = param.data.float()
            merged = ((1.0 - alpha) * vb + alpha * vf).to(param.dtype)
            param.data.copy_(merged)
            modified_keys += 1

    if modified_keys <= 0:
        raise RuntimeError(
            f"VLM merge_mode={merge_mode!r} matched 0 parameters on {type(model).__name__}"
        )
    if ae_modified_keys != 0:
        raise RuntimeError(
            f"VLM merge_mode={merge_mode!r} unexpectedly modified {ae_modified_keys} Action Expert keys"
        )
    return {
        "modified_keys": modified_keys,
        "ae_modified_keys": ae_modified_keys,
    }


def apply_vlm_merge_inplace(
    model: Any,
    base_ckpt: str | Path,
    merge_mode: str,
    *,
    num_layers: int = 18,
) -> dict[str, int]:
    """Load ``base_ckpt`` on CPU, apply in-place VLM merge to ``model``, and release CPU tensors."""
    needed_keys = {
        pname
        for pname, _ in model.named_parameters()
        if compute_vlm_merge_alpha(pname, merge_mode, num_layers=num_layers) is not None
    }
    if not needed_keys:
        raise RuntimeError(
            f"VLM merge_mode={merge_mode!r} matched 0 parameters on {type(model).__name__}"
        )
    base_sd: dict[str, Any] | None = None
    try:
        base_sd = load_normalized_base_state_dict(base_ckpt, needed_keys=needed_keys)
        return apply_vlm_merge_from_state_dict(
            model, base_sd, merge_mode, num_layers=num_layers
        )
    finally:
        if base_sd is not None:
            base_sd.clear()
        del base_sd
        gc.collect()
