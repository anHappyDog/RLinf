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

"""GR00T-N1.7 SFT dataset and processor contract over canonical qtarget data."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.data.datasets.openpi.mixture import MixtureSampler
from rlinf.data.datasets.openpi_official.image import PI05_IMAGE_KEYS
from rlinf.data.datasets.openpi_official.qtarget import (
    CanonicalQtargetDataset,
    EpochIndexedQtargetSampler,
    _resolve_prompt_for_camera,
    normalize_qtarget_sample,
    qtarget_assets,
)

GR00T_PROJECTOR_INDEX = 10
DEFAULT_GR00T_IMAGE_SIZE = 256


class ViewEmbodiment(Enum):
    """Bitmask-indexed view subsets sharing one GR00T projector slot."""

    EXTERNAL = "canonical_views_1"
    WRIST = "canonical_views_2"
    EXTERNAL_WRIST = "canonical_views_3"
    SECOND_EXTERNAL = "canonical_views_4"
    TWO_EXTERNAL = "canonical_views_5"
    WRIST_SECOND_EXTERNAL = "canonical_views_6"
    ALL = "canonical_views_7"


def view_embodiment_for_slots(present_slots: Iterable[str]) -> ViewEmbodiment:
    """Map present canonical camera slots to their shared-projector embodiment tag."""
    slot_set = set(present_slots)
    bits = sum(1 << bit for bit, slot in enumerate(PI05_IMAGE_KEYS) if slot in slot_set)
    if bits == 0:
        raise ValueError(
            f"Expected at least one canonical camera slot from {PI05_IMAGE_KEYS}, got {sorted(slot_set)}"
        )
    return ViewEmbodiment(f"canonical_views_{bits}")


def action_modality_layout(action_dim: int) -> tuple[tuple[str, int], ...]:
    """Return GR00T action modality key widths matching ``action_dim``."""
    dim = int(action_dim)
    if dim < 2:
        raise ValueError(f"Expected action_dim >= 2 (arm + gripper), got {dim}")
    arm_key = "joints" if dim == 8 else "arm"
    return ((arm_key, dim - 1), ("gripper", 1))


def split_action_for_gr00t(
    actions: np.ndarray, action_dim: int
) -> dict[str, np.ndarray]:
    """Split a canonical ``(..., action_dim)`` action array into GR00T modality keys."""
    layout = action_modality_layout(action_dim)
    result: dict[str, np.ndarray] = {}
    offset = 0
    for key, width in layout:
        result[key] = actions[..., offset : offset + width]
        offset += width
    return result


def resolve_gr00t_config_roots(checkpoint_path: str | Path) -> tuple[Path, Path]:
    """Return ``(model_config_root, processor_config_root)`` for a GR00T checkpoint."""
    root = Path(checkpoint_path).expanduser()
    model_root = None
    for candidate in (root, root / "actor"):
        if (candidate / "config.json").is_file():
            model_root = candidate
            break
    if model_root is None:
        raise FileNotFoundError(
            f"No GR00T config.json found under {root} or {root / 'actor'}"
        )

    processor_root = None
    for candidate in (
        model_root / "processor",
        model_root,
        root / "processor",
        root,
    ):
        if (candidate / "processor_config.json").is_file():
            processor_root = candidate
            break
    if processor_root is None:
        raise FileNotFoundError(
            f"No GR00T processor_config.json found under {root} or {model_root}"
        )
    return model_root, processor_root


def canonical_processor_kwargs(
    checkpoint_path: str | Path,
    backbone_model_path: str | Path | None = None,
    *,
    action_dim: int = 10,
    action_horizon: int = 8,
    image_target_size: int = DEFAULT_GR00T_IMAGE_SIZE,
    disable_processor_aug: bool = True,
) -> dict[str, Any]:
    """Build identity numeric processor kwargs aligned with canonical qtarget data."""
    model_root, processor_root = resolve_gr00t_config_roots(checkpoint_path)
    kwargs = json.loads(
        (processor_root / "processor_config.json").read_text(encoding="utf-8")
    )["processor_kwargs"]
    model_config = json.loads((model_root / "config.json").read_text(encoding="utf-8"))
    for model_key, processor_key in (
        ("max_state_dim", "max_state_dim"),
        ("max_action_dim", "max_action_dim"),
        ("action_horizon", "max_action_horizon"),
    ):
        if model_key in model_config:
            kwargs[processor_key] = model_config[model_key]

    action_dim = int(action_dim)
    action_horizon = int(action_horizon)
    image_target_size = int(image_target_size)
    if (
        kwargs["max_state_dim"] < 8
        or kwargs["max_action_dim"] < action_dim
        or kwargs["max_action_horizon"] < action_horizon
    ):
        raise ValueError(
            f"GR00T capacity (state={kwargs['max_state_dim']}, action={kwargs['max_action_dim']}, "
            f"horizon={kwargs['max_action_horizon']}) cannot hold canonical "
            f"(state=8, action={action_dim}, horizon={action_horizon})"
        )

    state_layout = (("joints", 7), ("gripper", 1))
    act_layout = action_modality_layout(action_dim)
    act_keys = [key for key, _ in act_layout]
    act_configs = [
        {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"} for _ in act_layout
    ]

    modalities: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    embodiment_ids: dict[str, int] = {}
    layouts: list[tuple[str, tuple[str, ...]]] = [
        ("new_embodiment", PI05_IMAGE_KEYS[:2])
    ]
    layouts.extend(
        (
            tag.value,
            tuple(
                slot
                for bit, slot in enumerate(PI05_IMAGE_KEYS)
                if int(tag.value.rsplit("_", 1)[1]) & (1 << bit)
            ),
        )
        for tag in ViewEmbodiment
    )
    for tag, views in layouts:
        modalities[tag] = {
            "video": {"delta_indices": [0], "modality_keys": list(views)},
            "state": {
                "delta_indices": [0],
                "modality_keys": [key for key, _ in state_layout],
            },
            "action": {
                "delta_indices": list(range(action_horizon)),
                "modality_keys": act_keys,
                "action_configs": act_configs,
            },
            "language": {"delta_indices": [0], "modality_keys": ["task"]},
        }
        statistics[tag] = {
            "state": {
                key: {
                    "min": [-1.0] * width,
                    "max": [1.0] * width,
                    "q01": [-1.0] * width,
                    "q99": [1.0] * width,
                    "mean": [0.0] * width,
                    "std": [1.0] * width,
                }
                for key, width in state_layout
            },
            "action": {
                key: {
                    "min": [-1.0] * width,
                    "max": [1.0] * width,
                    "q01": [-1.0] * width,
                    "q99": [1.0] * width,
                    "mean": [0.0] * width,
                    "std": [1.0] * width,
                }
                for key, width in act_layout
            },
        }
        embodiment_ids[tag] = GR00T_PROJECTOR_INDEX

    kwargs.update(
        modality_configs=modalities,
        statistics=statistics,
        embodiment_id_mapping=embodiment_ids,
        use_percentiles=False,
        use_mean_std=False,
        use_relative_action=False,
        clip_outliers=False,
        apply_sincos_state_encoding=False,
        formalize_language=False,
        exclude_state=False,
        state_dropout_prob=0.0,
    )
    if disable_processor_aug:
        kwargs.update(
            color_jitter_params=None,
            crop_fraction=1.0,
            random_rotation_angle=0,
            shortest_image_edge=image_target_size,
            image_target_size=[image_target_size, image_target_size],
            image_crop_size=[image_target_size, image_target_size],
        )
    if backbone_model_path is not None:
        kwargs["model_name"] = str(Path(backbone_model_path).expanduser())
        kwargs["transformers_loading_kwargs"] = {"local_files_only": True}
    return kwargs


def build_gr00t_sft_contract(
    *,
    action_dim: int,
    action_horizon: int,
    action_representation: str,
    target_hz: float | str,
    image_crop_mode: str,
    image_target_size: int = DEFAULT_GR00T_IMAGE_SIZE,
    disable_processor_aug: bool = True,
    backbone_model_name: str | None = None,
) -> dict[str, Any]:
    """Construct the checkpoint contract persisted to ``gr00t_sft_contract.json``."""
    return {
        "version": 2,
        "name": "canonical_qtarget_gr00t_n1d7",
        "model_type": "gr00t_n1d7",
        "physical_state_dim": 8,
        "physical_action_dim": int(action_dim),
        "physical_action_horizon": int(action_horizon),
        "action_representation": str(action_representation),
        "action_modality_keys": [key for key, _ in action_modality_layout(action_dim)],
        "target_hz": target_hz,
        "numeric_transform": "source-routed canonical normalization before GR00T processing",
        "processor_numeric_transform": "identity; no relative conversion or clipping",
        "projector_index": GR00T_PROJECTOR_INDEX,
        "image_slots": list(PI05_IMAGE_KEYS),
        "image_crop_mode": str(image_crop_mode),
        "image_target_size": int(image_target_size),
        "disable_processor_aug": bool(disable_processor_aug),
        "missing_images": "omit absent views; all view layouts share projector10",
        "action_loss_mask": "physical validity only; structural padding is not supervised",
        **({"backbone_model_name": backbone_model_name} if backbone_model_name else {}),
    }


class Gr00tQtargetDataset(CanonicalQtargetDataset):
    """Consume canonical qtarget data with full augmentation parity for GR00T-N1.7."""

    def __init__(
        self,
        manifest_dir: str | Path,
        *,
        processor_kwargs: dict[str, Any],
        image_target_size: int = DEFAULT_GR00T_IMAGE_SIZE,
        disable_processor_aug: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(manifest_dir, image_target_size=image_target_size, **kwargs)
        self.processor_kwargs = processor_kwargs
        self.disable_processor_aug = bool(disable_processor_aug)
        self._processor = None

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_processor"] = None
        return state

    def _get_processor(self):
        if self._processor is None:
            from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
                Gr00tN1d7Processor,
            )

            self._processor = Gr00tN1d7Processor(**self.processor_kwargs)
            if self.split != "train":
                self._processor.eval()
        return self._processor

    def __getitem__(
        self,
        index: int
        | tuple[int, int]
        | tuple[int, None, int]
        | tuple[int, None, int, bool],
    ) -> dict[str, Any]:
        from gr00t.data.types import VLAStepData

        rng = None
        epoch = 0
        keep_auxiliary: bool | None = None
        if isinstance(index, tuple):
            if len(index) == 4:
                index, _, epoch, keep_aux_flag = index
                keep_auxiliary = bool(keep_aux_flag)
            elif len(index) == 3:
                index, _, epoch = index
            else:
                index, global_position = index
                rng = np.random.default_rng(global_position)
        sample_rng = (
            rng
            if rng is not None
            else np.random.default_rng(
                int.from_bytes(
                    hashlib.blake2b(
                        f"{self.auxiliary_view_seed}:aug:{epoch}:{index}".encode(),
                        digest_size=8,
                    ).digest(),
                    "big",
                )
            )
        )

        row, frame, state, state_mask, actions, action_mask, _, _ = self.raw_item(index)
        state, actions, action_mask = normalize_qtarget_sample(
            state,
            state_mask,
            actions,
            action_mask,
            self.schemas[row["schema_id"]],
            self.model_adapter,
        )
        # Apply qpos perturbation after ee_local encoding uses exact physical state.
        state = self._apply_train_state_perturbation(state, sample_rng)
        include_aux = (
            keep_auxiliary
            if keep_auxiliary is not None
            else self._keep_auxiliary_view(row["catalog_id"], epoch)
        )
        images, camera_features, _ = self.read_images(
            row,
            frame,
            rng=rng,
            include_auxiliary=include_aux,
            swap_external_slots=self._swap_external_slots(row["catalog_id"], epoch),
            aug_rng=sample_rng,
        )
        prompt = _resolve_prompt_for_camera(row, camera_features)
        tag = view_embodiment_for_slots(images.keys())
        content = VLAStepData(
            images={slot: [images[slot]] for slot in PI05_IMAGE_KEYS if slot in images},
            states={"joints": state[None, :7], "gripper": state[None, 7:]},
            actions=split_action_for_gr00t(actions, self.action_width),
            text=prompt,
            embodiment=tag,
        )
        processor = self._get_processor()
        processed = processor([{"content": content}])
        valid = torch.zeros_like(processed["action_mask"])
        valid[: self.action_horizon, : self.action_width] = torch.as_tensor(
            action_mask, dtype=valid.dtype
        )
        processed["action_mask"] *= valid
        processed["action"] *= valid
        valid_state = torch.zeros_like(processed["state"])
        valid_state[:, :8] = torch.as_tensor(state_mask, dtype=valid_state.dtype)
        processed["state_mask"] = valid_state
        processed["state"] *= valid_state
        return {
            "processed": processed,
            "sample_schema": row["schema_id"],
            "sample_group": row["source_group_id"],
            "sample_camera_features": {
                slot: camera_features.get(slot, "") for slot in PI05_IMAGE_KEYS
            },
        }

    def collate(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """Tokenize images/text once per batch and retain source accounting."""
        batch = self._get_processor().collator(
            [sample["processed"] for sample in samples]
        )
        return {
            "inputs": batch["inputs"],
            "sample_schema": [sample["sample_schema"] for sample in samples],
            "sample_group": [sample["sample_group"] for sample in samples],
        }


def build_gr00t_sft_dataloader(
    cfg: Any, world_size: int, rank: int, data_paths: Any, eval_dataset: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Build the resumable canonical qtarget dataloader with GR00T collation."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    if isinstance(data_paths, Sequence) and not isinstance(data_paths, str):
        if len(data_paths) != 1:
            raise ValueError("Canonical GR00T requires one prepared mixture root")
        data_paths = data_paths[0]
    physical = cfg.actor.get("physical_micro_batch_size")
    batch_size = int(
        cfg.actor.get("eval_batch_size", cfg.actor.micro_batch_size)
        if eval_dataset
        else physical
        if physical is not None
        else cfg.actor.micro_batch_size
    )
    if batch_size < 1 or (not eval_dataset and cfg.actor.micro_batch_size % batch_size):
        raise ValueError(
            "Physical microbatch must positively divide the logical microbatch"
        )
    settings = cfg.data.official
    if settings.recipe != "canonical_qtarget" or settings.sampling != "weighted":
        raise ValueError(
            "Canonical GR00T requires the existing weighted canonical_qtarget mixture"
        )

    assets = qtarget_assets(data_paths)
    norm = assets["normalization"]
    action_horizon = int(
        cfg.actor.model.get("num_action_chunks", norm["action_horizon"])
    )
    action_dim = int(cfg.actor.model.get("action_dim", norm["action_dim"]))
    if action_horizon != int(norm["action_horizon"]) or action_dim != int(
        norm["action_dim"]
    ):
        raise ValueError(
            f"GR00T model config (H={action_horizon}, D={action_dim}) does not match "
            f"dataset normalization.json (H={norm['action_horizon']}, D={norm['action_dim']})"
        )

    sft_cfg = cfg.actor.model.get("sft") or {}
    image_target_size = int(sft_cfg.get("image_target_size", DEFAULT_GR00T_IMAGE_SIZE))
    disable_processor_aug = bool(sft_cfg.get("disable_processor_aug", True))

    auxiliary_view_keep_prob = settings.get("auxiliary_view_keep_prob")
    external_slot_swap_prob = (
        0.0 if eval_dataset else float(settings.get("external_slot_swap_prob", 0.0))
    )
    wrist_geom_aug = (
        False if eval_dataset else bool(settings.get("wrist_geom_aug", False))
    )
    wrist_geom_aug_scale = (
        1.0 if eval_dataset else float(settings.get("wrist_geom_aug_scale", 1.0))
    )
    image_crop_mode = str(settings.get("image_crop_mode", "default"))
    sim2real_photometric_aug = (
        False if eval_dataset else bool(settings.get("sim2real_photometric_aug", False))
    )
    external_bg_aug = (
        False if eval_dataset else bool(settings.get("external_bg_aug", False))
    )
    state_qpos_dropout_prob = (
        0.0 if eval_dataset else float(settings.get("state_qpos_dropout_prob", 0.0))
    )
    state_qpos_noise_std = (
        0.0 if eval_dataset else float(settings.get("state_qpos_noise_std", 0.0))
    )
    epoch_indexed_qtarget = bool(
        auxiliary_view_keep_prob is not None
        or external_slot_swap_prob > 0.0
        or wrist_geom_aug
        or sim2real_photometric_aug
        or external_bg_aug
        or state_qpos_dropout_prob > 0.0
        or state_qpos_noise_std > 0.0
    )

    processor_kwargs = canonical_processor_kwargs(
        cfg.actor.model.model_path,
        cfg.actor.model.get("backbone_model_path"),
        action_dim=action_dim,
        action_horizon=action_horizon,
        image_target_size=image_target_size,
        disable_processor_aug=disable_processor_aug,
    )
    dataset = Gr00tQtargetDataset(
        data_paths,
        model_path=cfg.actor.model.model_path,
        processor_kwargs=processor_kwargs,
        action_horizon=action_horizon,
        split="val" if eval_dataset else "train",
        max_samples=int(cfg.data.eval_max_samples) if eval_dataset else None,
        sample_multiple=world_size * batch_size if eval_dataset else 1,
        cache_files=int(settings.cache_files),
        video_cache_files=settings.get("video_cache_files"),
        numeric_cache_dir=settings.get("numeric_cache_dir"),
        auxiliary_view_keep_prob=(
            0.0
            if eval_dataset and auxiliary_view_keep_prob is not None
            else auxiliary_view_keep_prob
        ),
        auxiliary_view_seed=int(cfg.actor.seed),
        external_slot_swap_prob=external_slot_swap_prob,
        wrist_geom_aug=wrist_geom_aug,
        wrist_geom_aug_scale=wrist_geom_aug_scale,
        image_crop_mode=image_crop_mode,
        image_target_size=image_target_size,
        disable_processor_aug=disable_processor_aug,
        sim2real_photometric_aug=sim2real_photometric_aug,
        external_bg_aug=external_bg_aug,
        state_qpos_dropout_prob=state_qpos_dropout_prob,
        state_qpos_noise_std=state_qpos_noise_std,
    )
    sampler_type = (
        EpochIndexedQtargetSampler
        if epoch_indexed_qtarget and not eval_dataset
        else MixtureSampler
    )
    sampler = sampler_type(
        dataset,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        seed=int(cfg.actor.seed),
        shuffle=not eval_dataset,
        samples_per_epoch=int(cfg.data.samples_per_epoch),
    )
    workers = int(cfg.data.num_workers)
    loader = StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=dataset.collate,
        generator=torch.Generator().manual_seed(int(cfg.actor.seed) + rank),
        num_workers=workers,
        prefetch_factor=int(cfg.data.get("prefetch_factor", 2)) if workers else None,
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=workers > 0,
        pin_memory=True,
        drop_last=False,
    )
    target_hz = (
        dataset.time_grid["target_hz"]
        if dataset.time_grid is not None
        else norm["target_recipe"].get("target_hz", "source_native")
    )
    contract = build_gr00t_sft_contract(
        action_dim=dataset.action_width,
        action_horizon=dataset.action_horizon,
        action_representation=dataset.model_adapter.get(
            "action_representation", "absolute"
        ),
        target_hz=target_hz,
        image_crop_mode=image_crop_mode,
        image_target_size=image_target_size,
        disable_processor_aug=disable_processor_aug,
    )
    return loader, {
        "num_samples": len(dataset),
        "available_samples": dataset.available_samples,
        "schemas": list(dataset.schemas),
        "sampling_unit": dataset.sampling_unit,
        "manifest_fingerprint": dataset.manifest_fingerprint,
        "action_horizon": dataset.action_horizon,
        "action_dim": dataset.action_width,
        "target_hz": target_hz,
        "samples_per_rank": len(sampler),
        "global_sample_budget": len(sampler) * world_size,
        "gr00t_contract": contract,
    }
