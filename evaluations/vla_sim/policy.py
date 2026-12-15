# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native CanonicalQtargetPi0 inference wrapper (Option (a), zero FK dependency, inline @merge)."""

from __future__ import annotations

import json
import math
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


def normalize_flow_time_wrist_route(
    route: tuple[str, float] | list[Any],
) -> tuple[str, float]:
    """Validate and normalize a ``(mode, tau)`` flow-time wrist routing specification."""
    if not isinstance(route, (tuple, list)) or len(route) != 2:
        raise ValueError(
            f"Expected flow_time_wrist_route=(mode, tau) 2-tuple, got {route!r}"
        )
    raw_mode, raw_tau = route
    if isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
        raise ValueError(
            "Expected flow_time_wrist_route mode in ('none', 'high_t', 'low_t'), "
            f"got {raw_mode!r}"
        )
    mode = raw_mode.strip().lower()
    if mode not in ("none", "high_t", "low_t"):
        raise ValueError(
            "Expected flow_time_wrist_route mode in ('none', 'high_t', 'low_t'), "
            f"got {raw_mode!r}"
        )
    if isinstance(raw_tau, bool) or raw_tau is None:
        raise ValueError(
            f"Expected finite numeric flow_time_wrist_route tau, got {raw_tau!r}"
        )
    try:
        tau = float(raw_tau)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected finite numeric flow_time_wrist_route tau, got {raw_tau!r}"
        ) from exc
    if not math.isfinite(tau):
        raise ValueError(f"Expected finite flow_time_wrist_route tau, got {raw_tau!r}")
    if mode != "none" and not (0.0 < tau < 1.0):
        raise ValueError(
            "Expected flow_time_wrist_route tau in (0, 1) when "
            f"mode={mode!r}, got {tau}"
        )
    return mode, tau


def resolve_source_schema(schemas: dict[str, Any]) -> str:
    """Resolve source schema dynamically from ``canonical_qtarget.json`` schemas dict."""
    if not schemas:
        raise ValueError("canonical_qtarget.json normalization.schemas is empty")
    if len(schemas) == 1:
        return next(iter(schemas.keys()))
    if "molmobot" in schemas:
        return "molmobot"
    return next(iter(schemas.keys()))


def load_policy_metadata(
    model_path: str | Path,
    ref_assets_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Load ``canonical_qtarget.json`` metadata dynamically for a checkpoint.

    Returns ``(assets, meta_dict, is_base_fallback)``.
    """
    from rlinf.models.embodiment.openpi.qtarget import load_qtarget_assets

    ckpt_path = Path(model_path).expanduser()
    assets = load_qtarget_assets(ckpt_path, None)
    is_base_fallback = False
    if assets is None:
        if ref_assets_path is None:
            raise FileNotFoundError(
                f"No canonical_qtarget.json found under {ckpt_path}; pass --ref-assets for base checkpoints."
            )
        ref_path = Path(ref_assets_path).expanduser()
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing --ref-assets file: {ref_path}")
        assets = json.loads(ref_path.read_text())
        is_base_fallback = True

    norm = assets["normalization"]
    schemas = norm["schemas"]
    source_schema = resolve_source_schema(schemas)
    action_horizon = int(norm["action_horizon"])
    action_dim = int(norm["action_dim"])
    action_representation = str(
        norm.get("model_adapter", {}).get("action_representation", "absolute")
    )
    image_crop_mode = str(assets.get("image_crop_mode") or "default")

    meta = {
        "action_horizon": action_horizon,
        "action_dim": action_dim,
        "action_representation": action_representation,
        "crop_mode": image_crop_mode,
        "source_schema": source_schema,
        "image_keys": list(
            assets.get("image_keys") or ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
        ),
    }
    return assets, meta, is_base_fallback


def derive_noise_seed(eval_seed: int, case_id: str, generation: int) -> int:
    """Process-stable deterministic ODE noise seed independent of ``PYTHONHASHSEED`` and slot order."""
    case_crc = zlib.crc32(str(case_id).encode("utf-8")) & 0xFFFFFFFF
    return int(
        np.random.SeedSequence(
            [int(eval_seed), case_crc, int(generation)]
        ).generate_state(1)[0]
    )


def prepare_qtarget_obs_dict(
    raw_obs: dict[str, Any],
    *,
    crop_mode: str,
    source_schema: str,
    target_size: int = 224,
) -> dict[str, Any]:
    """Preprocess raw uint8 camera frames into a ``QtargetInputTransform`` observation dict.

    Preserves ``image_mask[slot] == True`` for every slot present in ``raw_obs['raw_images']``
    (including zeroed blacked-out cameras) while leaving absent slots (e.g. ``base_1_rgb`` in
    2-cam mode) for ``QtargetInputTransform`` to zero-pad with ``image_mask[slot] == False``.
    """
    from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image

    processed_images: dict[str, np.ndarray] = {}
    for slot, rgb_uint8 in raw_obs["raw_images"].items():
        processed_images[slot] = preprocess_molmo_image(
            rgb_uint8, slot=slot, crop_mode=crop_mode, target_size=target_size
        )
    return {
        "state": np.asarray(raw_obs["state"], dtype=np.float32),
        "state_mask": np.asarray(raw_obs["state_mask"], dtype=bool),
        "image": processed_images,
        "prompt": str(raw_obs["prompt"]),
        "source_schema": source_schema,
    }


def sample_batch_noise(
    case_ids: list[str],
    generations: list[int],
    *,
    eval_seed: int,
    action_horizon: int,
    model_action_dim: int,
    device: Any,
) -> Any:
    """Sample deterministic per-(case_id, generation) initial diffusion noise tensor ``(B, H, D_model)``."""
    import torch

    draws = []
    for case_id, gen in zip(case_ids, generations, strict=True):
        seed = derive_noise_seed(eval_seed, case_id, gen)
        generator = torch.Generator(device=device).manual_seed(seed)
        draws.append(
            torch.randn(
                (int(action_horizon), int(model_action_dim)),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        )
    return torch.stack(draws, dim=0)


class VlaSimPolicy:
    """Single-load ``CanonicalQtargetPi0`` runner using Option (a) direct unnormalization."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | Any = "cuda:0",
        exec_chunk: int = 8,
        num_steps: int | None = 10,
        attention_backend: str = "flash_attention_2",
        merge_mode: str | None = None,
        base_ckpt: str | Path | None = None,
        ref_assets_path: str | Path | None = None,
        precision: str = "bf16",
        torch_compile: bool = False,
        flow_time_wrist_route: tuple[str, float] = ("none", 0.6303),
    ) -> None:
        import torch
        from omegaconf import OmegaConf
        from openpi.models.pi0_config import Pi0Config as OpenPiModelConfig

        from rlinf.data.datasets.openpi_official.qtarget import QtargetInputTransform
        from rlinf.models.embodiment.openpi import get_model
        from rlinf.models.embodiment.openpi.vlm_merge import apply_vlm_merge_inplace

        self.model_path = Path(model_path).expanduser()
        self.device = torch.device(device)
        self.num_steps = 10 if num_steps is None else int(num_steps)
        self.attention_backend = str(attention_backend)
        self.merge_mode = merge_mode
        self.base_ckpt = Path(base_ckpt).expanduser() if base_ckpt is not None else None
        self.torch_compile = bool(torch_compile)
        self.flow_time_wrist_route = normalize_flow_time_wrist_route(
            flow_time_wrist_route
        )

        self.assets, meta, is_base_fallback = load_policy_metadata(
            self.model_path, ref_assets_path=ref_assets_path
        )
        self.action_horizon = int(meta["action_horizon"])
        self.action_dim = int(meta["action_dim"])
        self.action_representation = str(meta["action_representation"])
        self.crop_mode = str(meta["crop_mode"])
        self.source_schema = str(meta["source_schema"])
        self.exec_chunk = int(exec_chunk)
        if not (1 <= self.exec_chunk <= self.action_horizon):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= action_horizon ({self.action_horizon}), got {self.exec_chunk}"
            )

        self.action_stats = self.assets["normalization"]["schemas"][self.source_schema][
            "action"
        ]

        cfg = OmegaConf.create(
            {
                "model_path": str(self.model_path),
                "precision": precision,
                "pi05": True,
                "action_dim": self.action_dim,
                "num_action_chunks": self.exec_chunk,
                "num_steps": self.num_steps,
                "openpi": {
                    "task": "sft" if is_base_fallback else "eval",
                    "config_name": "molmobot_pickup",
                    "action_horizon": self.action_horizon,
                    "action_chunk": self.exec_chunk,
                    "model_action_dim": 32,
                    "paligemma_variant": "gemma_2b",
                    "action_expert_variant": "gemma_300m",
                    "use_wrist_image": True,
                    "discrete_state_input": True,
                    "max_token_len": 200,
                    "attention_backend": self.attention_backend,
                    "torch_compile": self.torch_compile,
                },
            }
        )

        # Load model and move to target GPU BEFORE CPU base-checkpoint loading & in-place merge.
        self.model = get_model(cfg).to(self.device).eval()
        self.model.inference_wrist_route = self.flow_time_wrist_route
        if is_base_fallback:
            self.model.image_keys = tuple(meta["image_keys"])

        self.modified_keys = 0
        self.ae_modified_keys = 0
        if self.merge_mode is not None:
            if self.base_ckpt is None:
                raise ValueError(
                    f"merge_mode={self.merge_mode!r} requires --base-ckpt to be specified"
                )
            merge_stats = apply_vlm_merge_inplace(
                self.model, self.base_ckpt, self.merge_mode
            )
            self.modified_keys = int(merge_stats["modified_keys"])
            self.ae_modified_keys = int(merge_stats["ae_modified_keys"])

        transform_cfg = SimpleNamespace(
            model=OpenPiModelConfig(
                pi05=self.model.pi05,
                action_dim=self.model.action_dim,
                action_horizon=self.model.action_horizon,
                max_token_len=self.model.max_token_len,
                discrete_state_input=self.model._config.discrete_state_input,
            )
        )
        self._input_transform = QtargetInputTransform(transform_cfg, self.assets)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return model metadata dict for the evaluation JSON report."""
        return {
            "path": str(self.model_path),
            "merge_mode": self.merge_mode,
            "base_ckpt": str(self.base_ckpt) if self.base_ckpt is not None else None,
            "modified_keys": self.modified_keys,
            "ae_modified_keys": self.ae_modified_keys,
            "crop_mode": self.crop_mode,
            "action_representation": self.action_representation,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "num_steps": self.num_steps,
            "source_schema": self.source_schema,
            "flow_time_wrist_route": {
                "mode": self.flow_time_wrist_route[0],
                "tau": self.flow_time_wrist_route[1],
            },
        }

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        """Predict unnormalized physical action chunks ``(B, H, action_dim)`` without FK."""
        import torch
        from torch.utils._pytree import tree_map

        from rlinf.data.datasets.openpi.control_schema import unnormalize

        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)

        inputs = [
            self._input_transform(
                prepare_qtarget_obs_dict(
                    obs, crop_mode=self.crop_mode, source_schema=self.source_schema
                )
            )
            for obs in raw_obs_list
        ]
        batch = tree_map(
            lambda *vals: torch.as_tensor(np.stack(vals), device=self.device),
            *inputs,
        )
        noise = sample_batch_noise(
            case_ids,
            generations,
            eval_seed=eval_seed,
            action_horizon=self.action_horizon,
            model_action_dim=self.model.action_dim,
            device=self.device,
        )
        sampler = self.assets.get("sampler_contract") or {}
        physical_action_dim = (
            sampler["physical_action_dim"]
            if sampler.get("name") == "known_zero_linear_fm_padding"
            else None
        )
        with torch.no_grad():
            obs_dev = self.model._observation_to_device(batch)
            raw_actions = self.model.sample_actions(
                obs_dev,
                noise=noise,
                num_steps=self.num_steps,
                physical_action_dim=physical_action_dim,
            )
        norm_actions = raw_actions[..., : self.action_dim].detach().cpu().numpy()
        return unnormalize(norm_actions, self.action_stats).astype(np.float32)


def load_vla_sim_policy(
    model_path: str | Path,
    *,
    device: str | Any = "cuda:0",
    exec_chunk: int = 8,
    num_steps: int | None = None,
    attention_backend: str = "flash_attention_2",
    merge_mode: str | None = None,
    base_ckpt: str | Path | None = None,
    ref_assets_path: str | Path | None = None,
    backbone_model_path: str | Path | None = None,
    precision: str = "bf16",
    torch_compile: bool = False,
    flow_time_wrist_route: tuple[str, float] = ("none", 0.6303),
) -> Any:
    """Dispatch to remote bridge, GR00T-N1.7, Geo-DiT, or Pi0.5 ``VlaSimPolicy``."""
    from evaluations.vla_sim.policy_bridge import (
        RemoteVlaSimPolicy,
        is_remote_policy_endpoint,
    )

    if is_remote_policy_endpoint(model_path):
        return RemoteVlaSimPolicy(str(model_path), exec_chunk=exec_chunk)

    from evaluations.vla_sim.geo_dit_policy import (
        GeoDitVlaSimPolicy,
        is_geo_dit_checkpoint,
    )

    if is_geo_dit_checkpoint(model_path):
        return GeoDitVlaSimPolicy(
            model_path,
            device=device,
            exec_chunk=exec_chunk,
            num_steps=num_steps,
            ref_assets_path=ref_assets_path,
            backbone_model_path=backbone_model_path,
            precision=precision,
            merge_mode=merge_mode,
            base_ckpt=base_ckpt,
            attention_backend=attention_backend,
            torch_compile=torch_compile,
            flow_time_wrist_route=flow_time_wrist_route,
        )

    from evaluations.vla_sim.gr00t_policy import (
        Gr00tVlaSimPolicy,
        is_gr00t_checkpoint,
    )

    if is_gr00t_checkpoint(model_path):
        return Gr00tVlaSimPolicy(
            model_path,
            device=device,
            exec_chunk=exec_chunk,
            num_steps=num_steps,
            ref_assets_path=ref_assets_path,
            backbone_model_path=backbone_model_path,
            precision=precision,
            merge_mode=merge_mode,
            base_ckpt=base_ckpt,
            attention_backend=attention_backend,
            torch_compile=torch_compile,
            flow_time_wrist_route=flow_time_wrist_route,
        )

    return VlaSimPolicy(
        model_path,
        device=device,
        exec_chunk=exec_chunk,
        num_steps=10 if num_steps is None else int(num_steps),
        attention_backend=attention_backend,
        merge_mode=merge_mode,
        base_ckpt=base_ckpt,
        ref_assets_path=ref_assets_path,
        precision=precision,
        torch_compile=torch_compile,
        flow_time_wrist_route=flow_time_wrist_route,
    )
