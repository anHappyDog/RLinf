# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unified ``VlaSimPolicy``-compatible inference wrapper for GR00T-N1.7 checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from evaluations.vla_sim.policy import (
    load_policy_metadata,
    normalize_flow_time_wrist_route,
    sample_batch_noise,
)
from rlinf.data.datasets.gr00t.sft import (
    DEFAULT_GR00T_IMAGE_SIZE,
    view_embodiment_for_slots,
)
from rlinf.data.datasets.openpi.control_schema import normalize, unnormalize
from rlinf.data.datasets.openpi_official.image import (
    PI05_IMAGE_KEYS,
    preprocess_molmo_image,
)
from rlinf.data.datasets.openpi_official.qtarget import QtargetOutputTransform

_GR00T_CONTRACT_CANDIDATES = (
    "actor/upstream_assets/gr00t_sft_contract.json",
    "upstream_assets/gr00t_sft_contract.json",
    "actor/gr00t_sft_contract.json",
    "gr00t_sft_contract.json",
)


def find_gr00t_contract(model_path: str | Path) -> Path | None:
    """Locate ``gr00t_sft_contract.json`` inside a GR00T SFT checkpoint."""
    root = Path(model_path).expanduser()
    for rel in _GR00T_CONTRACT_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


def is_gr00t_checkpoint(model_path: str | Path) -> bool:
    """Return True when ``model_path`` points to a GR00T-N1.7 checkpoint directory."""
    root = Path(model_path).expanduser()
    if not root.exists():
        return False
    if find_gr00t_contract(root) is not None:
        return True
    for cfg_path in (root / "config.json", root / "actor" / "config.json"):
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if cfg.get("model_type") == "Gr00tN1d7" or "Gr00tN1d7" in (
                cfg.get("architectures") or ()
            ):
                return True
    return False


def resolve_backbone_model_path(
    model_path: Path, backbone_model_path: str | Path | None = None
) -> str | None:
    """Resolve a local Qwen3-VL / Cosmos-Reason2 backbone config directory."""
    if backbone_model_path is not None:
        resolved = Path(backbone_model_path).expanduser()
        if not resolved.is_dir():
            raise FileNotFoundError(
                f"GR00T backbone_model_path does not exist: {resolved}"
            )
        return str(resolved)
    env_path = os.environ.get("RLINF_GR00T_BACKBONE_MODEL_PATH")
    if env_path:
        resolved = Path(env_path).expanduser()
        if resolved.is_dir():
            return str(resolved)
    for cfg_path in (model_path / "config.json", model_path / "actor" / "config.json"):
        if not cfg_path.is_file():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model_name = str(cfg.get("model_name") or "").strip()
        if not model_name:
            continue
        direct = Path(model_name)
        if direct.is_dir():
            return str(direct)
        leaf = model_name.rsplit("/", 1)[-1]
        for parent in (model_path.parent, model_path.parent.parent):
            sibling = parent / leaf
            if sibling.is_dir():
                return str(sibling)
    return None


class Gr00tVlaSimPolicy:
    """Single-load GR00T-N1.7 runner sharing ``VlaSimPolicy``'s exact inference contract."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | Any = "cuda:0",
        exec_chunk: int = 8,
        num_steps: int | None = None,
        ref_assets_path: str | Path | None = None,
        backbone_model_path: str | Path | None = None,
        precision: str = "bf16",
        merge_mode: str | None = None,
        base_ckpt: str | Path | None = None,
        attention_backend: str = "flash_attention_2",
        torch_compile: bool = False,
        flow_time_wrist_route: tuple[str, float] = ("none", 0.6303),
    ) -> None:
        del base_ckpt, attention_backend, torch_compile
        import torch
        from omegaconf import OmegaConf

        from rlinf.models.embodiment.gr00t.gr00t_n1d7 import get_model

        if merge_mode is not None:
            raise ValueError(
                f"Gr00tVlaSimPolicy does not support Pi0.5 VLM merge_mode={merge_mode!r}"
            )
        wrist_route = normalize_flow_time_wrist_route(flow_time_wrist_route)
        if wrist_route[0] != "none":
            raise ValueError(
                f"Gr00tVlaSimPolicy does not support flow_time_wrist_route={wrist_route!r}"
            )

        self.model_path = Path(model_path).expanduser()
        self.device = torch.device(device)
        self.precision = str(precision)
        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if self.precision not in dtype_map:
            raise ValueError(f"Unsupported GR00T inference precision: {precision!r}")
        self.torch_dtype = dtype_map[self.precision]

        self.assets, meta, self._is_base_fallback = load_policy_metadata(
            self.model_path, ref_assets_path=ref_assets_path
        )
        contract_path = find_gr00t_contract(self.model_path)
        self.gr00t_contract = (
            json.loads(contract_path.read_text(encoding="utf-8"))
            if contract_path is not None
            else {}
        )
        self.action_horizon = int(meta["action_horizon"])
        self.action_dim = int(meta["action_dim"])
        self.action_representation = str(meta["action_representation"])
        self.crop_mode = str(
            self.gr00t_contract.get("image_crop_mode") or meta["crop_mode"]
        )
        self.image_target_size = int(
            self.gr00t_contract.get("image_target_size", DEFAULT_GR00T_IMAGE_SIZE)
        )
        self.disable_processor_aug = bool(
            self.gr00t_contract.get("disable_processor_aug", True)
        )
        self.source_schema = str(meta["source_schema"])
        self.exec_chunk = int(exec_chunk)
        if not (1 <= self.exec_chunk <= self.action_horizon):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= action_horizon ({self.action_horizon}), "
                f"got {self.exec_chunk}"
            )
        self.num_steps = 4 if num_steps is None else int(num_steps)
        if self.num_steps <= 0:
            raise ValueError(f"Expected positive num_steps, got {self.num_steps}")

        schema_stats = self.assets["normalization"]["schemas"][self.source_schema]
        self.state_stats = schema_stats["state"]
        self.action_stats = schema_stats["action"]
        self._output_transform = QtargetOutputTransform(self.assets)

        resolved_backbone = resolve_backbone_model_path(
            self.model_path, backbone_model_path
        )
        self.backbone_model_path = resolved_backbone

        cfg = OmegaConf.create(
            {
                "model_type": "gr00t_n1d7",
                "model_path": str(self.model_path),
                "backbone_model_path": resolved_backbone,
                "precision": self.precision,
                "trust_remote_code": True,
                "is_lora": False,
                "training_mode": "eval",
                "init_backbone_from_config": resolved_backbone is not None,
                "action_dim": self.action_dim,
                "num_action_chunks": self.action_horizon,
                "denoising_steps": self.num_steps,
                "num_steps": self.num_steps,
                "embodiment_tag": "new_embodiment",
                "obs_converter_type": "libero",
                "add_value_head": False,
                "sft": {
                    "image_target_size": self.image_target_size,
                    "disable_processor_aug": self.disable_processor_aug,
                },
                "rl_head_config": {
                    "add_value_head": False,
                    "disable_dropout": False,
                },
            }
        )
        self.model = get_model(cfg, torch_dtype=self.torch_dtype).to(self.device)
        self.model.compute_dtype = self.torch_dtype
        self.model.eval()
        self._processor = self.model._modality_transform
        self._processor.eval()

    @property
    def metadata(self) -> dict[str, Any]:
        """Return model metadata dict for evaluation JSON reports."""
        return {
            "path": str(self.model_path),
            "model_type": "gr00t_n1d7",
            "backbone_model_path": self.backbone_model_path,
            "crop_mode": self.crop_mode,
            "image_target_size": self.image_target_size,
            "disable_processor_aug": self.disable_processor_aug,
            "action_representation": self.action_representation,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "source_schema": self.source_schema,
            "num_steps": self.num_steps,
            "precision": self.precision,
        }

    def _prepare_batch_inputs(
        self, raw_obs_list: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], list[np.ndarray]]:
        from gr00t.data.types import VLAStepData

        processed_items: list[dict[str, Any]] = []
        norm_states: list[np.ndarray] = []
        for raw_obs in raw_obs_list:
            state = np.asarray(raw_obs["state"], dtype=np.float32)
            state_mask = np.asarray(raw_obs["state_mask"], dtype=bool)
            norm_state = np.where(
                state_mask, normalize(state, self.state_stats), 0.0
            ).astype(np.float32)
            norm_states.append(norm_state)

            raw_images = raw_obs["raw_images"]
            images: dict[str, list[np.ndarray]] = {}
            for slot in PI05_IMAGE_KEYS:
                if slot in raw_images:
                    images[slot] = [
                        preprocess_molmo_image(
                            raw_images[slot],
                            slot=slot,
                            crop_mode=self.crop_mode,
                            target_size=self.image_target_size,
                        )
                    ]
            tag = view_embodiment_for_slots(images.keys())
            content = VLAStepData(
                images=images,
                states={
                    "joints": norm_state[None, :7],
                    "gripper": norm_state[None, 7:],
                },
                actions=None,
                text=str(raw_obs["prompt"]),
                embodiment=tag,
            )
            processed = self._processor([{"content": content}])
            valid_state = processed["state"].new_zeros(processed["state"].shape)
            valid_state[:, :8] = valid_state.new_tensor(state_mask)
            processed["state_mask"] = valid_state
            processed["state"] = processed["state"] * valid_state
            processed_items.append(processed)

        collated = self._processor.collator(processed_items)
        return collated["inputs"], norm_states

    def _predict_normalized_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        batch_inputs, norm_states = self._prepare_batch_inputs(raw_obs_list)
        noise = sample_batch_noise(
            case_ids,
            generations,
            eval_seed=eval_seed,
            action_horizon=int(self.model.action_head.action_horizon),
            model_action_dim=int(self.model.action_head.model_action_dim),
            device=self.device,
        )
        raw_actions = self.model.sample_canonical_actions(
            batch_inputs,
            noise=noise,
            num_steps=self.num_steps,
        )
        norm_actions = (
            raw_actions[:, : self.action_horizon, : self.action_dim]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return norm_actions, norm_states

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        """Predict unnormalized physical action chunks ``(B, H, action_dim)`` without FK."""
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        norm_actions, _ = self._predict_normalized_batch(
            raw_obs_list, case_ids, generations, eval_seed=eval_seed
        )
        return unnormalize(norm_actions, self.action_stats).astype(np.float32)

    def predict_base_delta_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        """Predict base-frame physical actions via ``QtargetOutputTransform``."""
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        norm_actions, norm_states = self._predict_normalized_batch(
            raw_obs_list, case_ids, generations, eval_seed=eval_seed
        )
        decoded = [
            self._output_transform(
                {
                    "actions": act,
                    "state": st,
                    "source_schema": self.source_schema,
                }
            )["actions"]
            for act, st in zip(norm_actions, norm_states, strict=True)
        ]
        return np.stack(decoded, axis=0).astype(np.float32)
