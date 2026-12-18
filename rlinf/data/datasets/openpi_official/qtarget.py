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

"""Canonical command targets at each source's original frame rate."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.data.datasets.openpi.control_schema import normalize, unnormalize
from rlinf.data.datasets.openpi.mixture import (
    MixtureSampler,
    MixtureSftDataset,
    NumericEpisodeCache,
)

from .action_space import (
    EE_LOCAL_REPRESENTATION,
    EE_REPRESENTATIONS,
    action_dimension,
    ee_local_to_base_delta,
    encode_actions,
)
from .image import PI05_IMAGE_KEYS, camera_feature, camera_role

SLOTS = PI05_IMAGE_KEYS
OFFICIAL_FULL32_LOSS_CONTRACT = {
    "name": "official_full32",
    "version": 1,
    "physical_action_dim": 8,
    "supervised_action_dim": 32,
    "padding_clean_value": 0.0,
    "padding_time_mask": "any_valid_physical_target",
    "loss_reduction": "full_action_mean",
}
OFFICIAL_FULL32_SAMPLER_CONTRACT = {
    "name": "official_full_action_fm",
    "version": 1,
    "action_dim": 32,
}


class EpochIndexedQtargetSampler(MixtureSampler):
    """Send sampler epoch and rank-balanced auxiliary-view flags to dataset workers."""

    def _aux_keep_flags(
        self, batch_idx: int, batch_len: int, prob: float
    ) -> list[bool]:
        expected = prob * batch_len
        k_lo = int(math.floor(expected))
        frac = expected - k_lo
        seed_u32 = int(self.seed) & 0xFFFFFFFF
        step_rng = np.random.default_rng([seed_u32, self.epoch, batch_idx, 0x5A17_A0C3])
        k = k_lo + (1 if step_rng.random() < frac else 0)
        flags = [True] * k + [False] * (batch_len - k)
        rank_rng = np.random.default_rng(
            [seed_u32, self.epoch, batch_idx, self.rank, 0x5A17_B1D4]
        )
        rank_rng.shuffle(flags)
        return flags

    def __iter__(self):
        prob = getattr(self.dataset, "auxiliary_view_keep_prob", None)
        balance = (
            prob is not None and 0.0 < float(prob) < 1.0 and int(self.batch_size) > 1
        )
        if not balance:
            for index in super().__iter__():
                yield index, None, self.epoch
            return

        bsz = int(self.batch_size)
        total_len = len(self)
        cached_batch = -1
        cached_flags: list[bool] = []
        for index in super().__iter__():
            pos = self.position - 1
            batch_idx = pos // bsz
            slot = pos % bsz
            if batch_idx != cached_batch:
                batch_len = min(bsz, total_len - batch_idx * bsz)
                cached_flags = self._aux_keep_flags(batch_idx, batch_len, float(prob))
                cached_batch = batch_idx
            yield index, None, self.epoch, cached_flags[slot]


def pad_qtarget_actions(actions, loss_mask, model_action_dim, loss_contract=None):
    """Pad physical targets and supervise structural zeros only at valid times."""
    padding = model_action_dim - actions.shape[-1]
    time_valid = loss_mask.any(axis=-1)
    actions = np.pad(actions, ((0, 0), (0, padding)))
    loss_mask = np.pad(loss_mask, ((0, 0), (0, padding)))
    if loss_contract is not None:
        if loss_contract != OFFICIAL_FULL32_LOSS_CONTRACT or model_action_dim != 32:
            raise ValueError(
                "Expected the official_full32 loss contract and action_dim32"
            )
        if padding != 24:
            raise ValueError("Official full32 requires eight physical targets")
        loss_mask[:, -padding:] = time_valid[:, None]
    return actions, loss_mask


RECIPE = {
    "name": "canonical_qtarget",
    "state_layout": "qpos_width8",
    "network_input_mask": False,
    "closed_loop_environment_adapter": False,
    "target_hz": "source_native",
    "offsets": "consecutive source frames, k=0..H-1",
    "selection": "original command at each source frame",
    "tail": "repeat final command with loss masked beyond episode end",
    "state_mask": "zero after normalization; no model mask channel",
    "prompt": "original task only",
}


def _resolve_prompt_for_camera(
    row: dict[str, Any], camera_features: dict[str, str]
) -> str:
    """Select camera-aligned prompt for ``base_0_rgb`` when per-camera prompts exist."""
    task_by_camera = row.get("task_by_camera")
    if not isinstance(task_by_camera, dict) or not task_by_camera:
        task_by_camera = {
            role: row[key]
            for role, key in (
                ("primary", "task_primary"),
                ("auxiliary", "task_auxiliary"),
            )
            if isinstance(row.get(key), str) and row.get(key).strip()
        }
        if not task_by_camera:
            return row["task"]
    base_feature = camera_features.get("base_0_rgb", "")
    if base_feature:
        direct = task_by_camera.get(base_feature)
        if isinstance(direct, str) and direct.strip():
            return direct
        external_features = [
            camera_feature(video)
            for video in (row.get("videos") or {}).values()
            if camera_role(video) == "external"
        ]
        for role_name, feat in zip(("primary", "auxiliary"), external_features):
            if feat == base_feature:
                prompt = task_by_camera.get(role_name)
                if isinstance(prompt, str) and prompt.strip():
                    return prompt
                return row["task"]
    return row["task"]


def _apply_model_transform(
    model_transform: Any, observation: dict, *, discrete_state_input: bool
) -> dict:
    """Clip normalized state to [-1, 1] before discrete binning without corrupting continuous state."""
    if not discrete_state_input or "state" not in observation:
        return model_transform(observation)
    continuous_state = np.asarray(observation["state"])
    clipped = dict(observation)
    clipped["state"] = np.clip(continuous_state, -1.0, 1.0)
    transformed = model_transform(clipped)
    pad_dim = transformed["state"].shape[-1]
    if continuous_state.shape[-1] < pad_dim:
        pad_width = [(0, 0)] * (continuous_state.ndim - 1) + [
            (0, pad_dim - continuous_state.shape[-1])
        ]
        transformed["state"] = np.pad(continuous_state, pad_width, constant_values=0.0)
    else:
        transformed["state"] = continuous_state
    return transformed


def normalize_qtarget_sample(
    state: np.ndarray,
    state_mask: np.ndarray,
    actions: np.ndarray,
    action_mask: np.ndarray,
    stats: dict,
    adapter: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode physical targets before normalization, preserving validity masks."""
    actions, action_mask = encode_actions(
        state,
        actions,
        action_mask,
        state_mask,
        adapter.get("action_representation", "absolute"),
        common_arm_mask=adapter.get("common_arm_mask", False),
    )
    state = np.where(state_mask, normalize(state, stats["state"]), 0).astype(np.float32)
    actions = np.where(action_mask, normalize(actions, stats["action"]), 0).astype(
        np.float32
    )
    return state, actions, action_mask


class CanonicalQtargetDataset(MixtureSftDataset):
    """Consume prepared command/state8 rows; state masks gate normalization.

    The checkpoint has no state-mask input channel. Missing measured dimensions
    are zero in normalized space; the mask remains sample metadata for auditing.
    Robot and gripper identity select source statistics, never text prefixes.
    """

    def __init__(
        self,
        manifest_dir: str | Path,
        *,
        model_path: str | Path,
        input_model: Any = None,
        camera_index_dir: str | Path | None = None,
        target_cue_path: str | Path | None = None,
        target_cue_mode: str | None = "region",
        target_cue_jitter_std: float | None = None,
        target_cue_max_jitter: float | None = None,
        target_aux_labels_path: str | Path | None = None,
        tcp_path_mask_path: str | Path | None = None,
        zero_loss_schemas: list[str] | None = None,
        zero_loss_groups_path: str | Path | None = None,
        auxiliary_view_keep_prob: float | None = None,
        auxiliary_view_seed: int = 0,
        external_slot_swap_prob: float = 0.0,
        wrist_geom_aug: bool = False,
        wrist_geom_aug_scale: float = 1.0,
        image_crop_mode: str = "default",
        image_target_size: int = 224,
        sim2real_photometric_aug: bool = False,
        external_bg_aug: bool = False,
        state_qpos_dropout_prob: float = 0.0,
        state_qpos_noise_std: float = 0.0,
        **kwargs: Any,
    ) -> None:
        assets = qtarget_assets(manifest_dir)
        adapter = assets["normalization"].get("model_adapter", {})
        width = action_dimension(adapter.get("action_representation", "absolute"))
        super().__init__(manifest_dir, action_dim=width, **kwargs)
        self.model_path = Path(model_path)
        self.input_model = input_model
        self.assets = assets
        self.model_adapter = adapter
        if auxiliary_view_keep_prob is not None and not (
            0 <= auxiliary_view_keep_prob <= 1
        ):
            raise ValueError("Expected auxiliary_view_keep_prob in [0, 1]")
        if not (0.0 <= external_slot_swap_prob <= 1.0):
            raise ValueError("Expected external_slot_swap_prob in [0, 1]")
        if not (0.0 <= state_qpos_dropout_prob <= 1.0):
            raise ValueError("Expected state_qpos_dropout_prob in [0, 1]")
        if state_qpos_noise_std < 0.0:
            raise ValueError("Expected state_qpos_noise_std >= 0")
        if wrist_geom_aug_scale < 0.0:
            raise ValueError("Expected wrist_geom_aug_scale >= 0")
        from .image import VALID_IMAGE_CROP_MODES

        if image_crop_mode not in VALID_IMAGE_CROP_MODES:
            raise ValueError(
                f"Expected image_crop_mode in {VALID_IMAGE_CROP_MODES}, got {image_crop_mode!r}"
            )
        self.auxiliary_view_keep_prob = auxiliary_view_keep_prob
        self.auxiliary_view_seed = auxiliary_view_seed
        self.external_slot_swap_prob = float(external_slot_swap_prob)
        self.wrist_geom_aug = bool(wrist_geom_aug)
        self.wrist_geom_aug_scale = float(wrist_geom_aug_scale)
        self.image_crop_mode = str(image_crop_mode)
        self.image_target_size = int(image_target_size)
        if self.image_target_size <= 0:
            raise ValueError(
                f"Expected positive image_target_size, got {self.image_target_size}"
            )
        self.sim2real_photometric_aug = bool(sim2real_photometric_aug)
        self.external_bg_aug = bool(external_bg_aug)
        self.state_qpos_dropout_prob = float(state_qpos_dropout_prob)
        self.state_qpos_noise_std = float(state_qpos_noise_std)
        if auxiliary_view_keep_prob is not None:
            self.manifest_fingerprint += (
                f":auxiliary_view={auxiliary_view_keep_prob}:{auxiliary_view_seed}"
            )
        if (
            self.external_slot_swap_prob
            or self.wrist_geom_aug
            or self.sim2real_photometric_aug
            or self.external_bg_aug
            or self.state_qpos_dropout_prob
            or self.state_qpos_noise_std
        ):
            self.manifest_fingerprint += (
                f":sim2real=swap={self.external_slot_swap_prob}"
                f":wrist={self.wrist_geom_aug}:photo={self.sim2real_photometric_aug}"
                f":bg={self.external_bg_aug}:drop={self.state_qpos_dropout_prob}"
                f":noise={self.state_qpos_noise_std}"
            )
            if self.wrist_geom_aug_scale != 1.0:
                self.manifest_fingerprint += f":wrist_scale={self.wrist_geom_aug_scale}"
        if self.image_crop_mode != "default":
            self.manifest_fingerprint += f":crop={self.image_crop_mode}"
        if self.image_target_size != 224:
            self.manifest_fingerprint += f":img_size={self.image_target_size}"
        self.action_width = width
        self.time_grid = self.assets["normalization"].get("time_grid")
        self.camera_index_dir = (
            Path(camera_index_dir)
            if camera_index_dir is not None
            else self.root / "camera_index"
        )
        self._camera_indexes = {}
        self.target_cue_path = Path(target_cue_path) if target_cue_path else None
        effective_cue_mode = (
            "region" if target_cue_mode is None else str(target_cue_mode)
        )
        if effective_cue_mode not in {"region", "heatmap", "point_dot"} or (
            effective_cue_mode in {"heatmap", "point_dot"}
            and self.target_cue_path is None
        ):
            raise ValueError(
                "Expected target_cue_mode=region, or heatmap/point_dot with target_cue_path"
            )
        self.target_cue_mode = effective_cue_mode
        from .target_cue import (
            DEFAULT_POINT_DOT_JITTER_STD,
            DEFAULT_POINT_DOT_MAX_JITTER,
        )

        self.target_cue_jitter_std = (
            DEFAULT_POINT_DOT_JITTER_STD
            if target_cue_jitter_std is None
            else float(target_cue_jitter_std)
        )
        self.target_cue_max_jitter = (
            DEFAULT_POINT_DOT_MAX_JITTER
            if target_cue_max_jitter is None
            else float(target_cue_max_jitter)
        )
        if self.target_cue_jitter_std < 0.0 or self.target_cue_max_jitter < 0.0:
            raise ValueError(
                "Expected non-negative target_cue_jitter_std and target_cue_max_jitter"
            )
        if self.target_cue_mode == "point_dot" and self.target_cue_path is not None:
            with self.target_cue_path.open("rb") as stream:
                cue_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.manifest_fingerprint += (
                f":target_cue=point_dot:{cue_digest}"
                f":jitter={self.target_cue_jitter_std}:{self.target_cue_max_jitter}"
            )
        self.target_aux_labels_path = (
            Path(target_aux_labels_path) if target_aux_labels_path is not None else None
        )
        self._target_aux_labels = None
        self.tcp_path_mask_path = (
            Path(tcp_path_mask_path) if tcp_path_mask_path is not None else None
        )
        if self.tcp_path_mask_path is not None:
            with self.tcp_path_mask_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.manifest_fingerprint += ":tcp_path_mask=" + digest
        self._tcp_path_masks = None
        self.zero_loss_schemas = frozenset(zero_loss_schemas or ())
        if self.zero_loss_schemas:
            unknown = self.zero_loss_schemas - self.schemas.keys()
            if unknown:
                raise ValueError(
                    f"Unknown canonical qtarget loss schemas: {sorted(unknown)}"
                )
            self.manifest_fingerprint += ":zero_loss=" + ",".join(
                sorted(self.zero_loss_schemas)
            )
        self.zero_loss_groups = frozenset()
        if zero_loss_groups_path is not None:
            groups_path = Path(zero_loss_groups_path)
            groups_data = groups_path.read_bytes()
            groups = json.loads(groups_data)
            if not isinstance(groups, list) or not all(
                isinstance(group, str) and group for group in groups
            ):
                raise ValueError(f"Expected a list of group IDs in {groups_path}")
            self.zero_loss_groups = frozenset(groups)
            self.manifest_fingerprint += (
                ":zero_loss_groups=" + hashlib.sha256(groups_data).hexdigest()
            )
        self._target_cues = None
        self._model_transform = None
        self.incomplete_chunk_dropped = 0

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state["_model_transform"] = None
        state["_camera_indexes"] = {}
        state["_target_cues"] = None
        state["_target_aux_labels"] = None
        state["_tcp_path_masks"] = None
        return state

    def raw_item(self, index: int) -> tuple:
        """Read consecutive source commands and measured-state validity."""
        episode = int(np.searchsorted(self.ends, index, side="right"))
        row = self.episodes[episode]
        offset = index - (int(self.ends[episode - 1]) if episode else 0)
        frame = int(row["anchor_indices"][offset])
        if self._cache is None:
            self._cache = NumericEpisodeCache(
                self.cache_files, numeric_cache_dir=self.numeric_cache_dir
            )
        columns = ["action", "observation.state", "observation.state_mask"]
        if row.get("action_mask_feature"):
            columns.append(row["action_mask_feature"])
        if row.get("timestamp_feature"):
            columns.append(row["timestamp_feature"])
        if row.get("supervision_mask_feature"):
            columns.append(row["supervision_mask_feature"])
        arrays = self._cache.read_columns(row, columns)
        clock = (
            arrays[row["timestamp_feature"]].reshape(-1).astype(np.float64)
            if row.get("timestamp_feature")
            else np.arange(row["frames"]) / row["fps"]
        )
        if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError(
                f"Expected strictly increasing finite timestamps: {row['catalog_id']}"
            )
        dimension_mask = (
            arrays[row["action_mask_feature"]]
            if row.get("action_mask_feature")
            else None
        )
        supervision_mask = (
            arrays[row["supervision_mask_feature"]]
            if row.get("supervision_mask_feature")
            else None
        )
        if self.time_grid is not None:
            from .time_grid import resample_qtarget_actions

            actions, action_mask, target_times = resample_qtarget_actions(
                arrays["action"],
                clock,
                frame,
                source_fps=row["fps"],
                action_horizon=self.action_horizon,
                target_hz=self.time_grid["target_hz"],
                core_range=row["core_range"],
                supervision_mask=supervision_mask,
                dimension_mask=dimension_mask,
            )
        else:
            source_indices = frame + np.arange(self.action_horizon)
            valid = source_indices < row["frames"]
            selected = np.minimum(source_indices, row["frames"] - 1)
            target_times = clock[selected]
            actions = arrays["action"][selected].astype(np.float32)
            lo, hi = row["core_range"]
            valid &= (selected >= lo) & (selected < hi)
            if supervision_mask is not None:
                valid &= supervision_mask.reshape(-1)[selected].astype(bool)
            action_mask = valid[:, None] & np.isfinite(actions)
            if dimension_mask is not None:
                if dimension_mask.shape != arrays["action"].shape:
                    raise ValueError(
                        "Expected action_mask to match canonical action8 shape"
                    )
                action_mask &= dimension_mask[selected].astype(bool)
        state = arrays["observation.state"][frame].astype(np.float32)
        state_mask = arrays["observation.state_mask"][frame].astype(bool) & np.isfinite(
            state
        )
        if actions.shape[-1] != 8 or state.shape != (8,) or state_mask.shape != (8,):
            raise ValueError("Canonical qtarget requires action8/state8/state_mask8")
        return row, frame, state, state_mask, actions, action_mask, clock, target_times

    def numeric_item(self, index: int) -> tuple:
        row, frame, state, state_mask, actions, action_mask, _, _ = self.raw_item(index)
        stats = self.schemas[row["schema_id"]]
        state, actions, action_mask = normalize_qtarget_sample(
            state, state_mask, actions, action_mask, stats, self.model_adapter
        )
        return row, frame, state, actions, action_mask

    def _keep_auxiliary_view(self, catalog_id: str, epoch: int) -> bool:
        probability = self.auxiliary_view_keep_prob
        if probability is None or probability == 1:
            return True
        if probability == 0:
            return False
        key = f"{self.auxiliary_view_seed}:{epoch}:{catalog_id}".encode()
        value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return value < probability * 2**64

    def _swap_external_slots(self, catalog_id: str, epoch: int) -> bool:
        probability = self.external_slot_swap_prob
        if probability <= 0.0:
            return False
        if probability >= 1.0:
            return True
        key = f"{self.auxiliary_view_seed}:swap:{epoch}:{catalog_id}".encode()
        value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return value < probability * 2**64

    def _apply_train_state_perturbation(
        self, state: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        if self.split != "train" or (
            self.state_qpos_dropout_prob <= 0.0 and self.state_qpos_noise_std <= 0.0
        ):
            return state
        out = state.copy()
        if (
            self.state_qpos_dropout_prob > 0.0
            and rng.random() < self.state_qpos_dropout_prob
        ):
            out[:7] = 0.0
        elif self.state_qpos_noise_std > 0.0:
            out[:7] = np.clip(
                out[:7]
                + rng.normal(0.0, self.state_qpos_noise_std, size=7).astype(np.float32),
                -1.0,
                1.0,
            )
        return out

    def __getitem__(
        self,
        index: int
        | tuple[int, int]
        | tuple[int, None, int]
        | tuple[int, None, int, bool],
    ) -> dict:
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
        row, frame, state, state_mask, actions, loss_mask, clock, target_times = (
            self.raw_item(index)
        )
        stats = self.schemas[row["schema_id"]]
        state, actions, loss_mask = normalize_qtarget_sample(
            state, state_mask, actions, loss_mask, stats, self.model_adapter
        )
        # Apply qpos perturbation only after ee_local encoding uses exact physical state.
        state = self._apply_train_state_perturbation(state, sample_rng)
        include_aux = (
            keep_auxiliary
            if keep_auxiliary is not None
            else self._keep_auxiliary_view(row["catalog_id"], epoch)
        )
        images, camera_features, heatmap = self.read_images(
            row,
            frame,
            rng=sample_rng,
            include_auxiliary=include_aux,
            swap_external_slots=self._swap_external_slots(row["catalog_id"], epoch),
            aug_rng=sample_rng,
            epoch=epoch,
        )
        observation = {
            "state": state,
            "image": {
                slot: images.get(
                    slot,
                    np.zeros(
                        (self.image_target_size, self.image_target_size, 3),
                        dtype=np.uint8,
                    ),
                )
                for slot in SLOTS
            },
            "image_mask": {slot: slot in images for slot in SLOTS},
            "prompt": _resolve_prompt_for_camera(row, camera_features),
        }
        if self.target_cue_path is not None:
            from rlinf.data.datasets.openpi_official.target_cue import TARGET_PROMPT

            observation["prompt"] = TARGET_PROMPT
        if self._model_transform is None:
            from openpi import transforms
            from openpi.training.config import ModelTransformFactory

            from rlinf.models.embodiment.openpi_official.config import load_train_config

            model = self.input_model
            if model is None:
                model = load_train_config(str(self.model_path)).model
            if (
                model.action_dim < self.action_width
                or model.action_horizon != self.action_horizon
            ):
                raise ValueError(
                    "Canonical data requires sufficient model action_dim and matching horizon"
                )
            self._model_transform = transforms.compose(
                ModelTransformFactory()(model).inputs
            )
            self._model_action_dim = model.action_dim
            self._discrete_state_input = bool(
                getattr(model, "discrete_state_input", False)
            )
        actions, loss_mask = pad_qtarget_actions(
            actions, loss_mask, self._model_action_dim, self.assets.get("loss_contract")
        )
        observation = _apply_model_transform(
            self._model_transform,
            observation,
            discrete_state_input=self._discrete_state_input,
        )
        if heatmap is not None:
            observation["target_heatmap"] = heatmap
        sample = {
            "observation": observation,
            "actions": actions,
            "action_loss_mask": loss_mask,
            "state_mask": state_mask,
            "target_timestamps": target_times,
            "sample_schema": row["schema_id"],
            "sample_group": row["source_group_id"],
            "sample_camera_features": {
                slot: camera_features.get(slot, "") for slot in SLOTS
            },
        }
        if self.zero_loss_schemas or self.zero_loss_groups:
            sample["sample_loss_weight"] = np.float32(
                row["schema_id"] not in self.zero_loss_schemas
                and row["source_group_id"] not in self.zero_loss_groups
            )
        if self.target_aux_labels_path is not None:
            if self._target_aux_labels is None:
                with np.load(self.target_aux_labels_path) as archive:
                    self._target_aux_labels = dict(archive.items())
            sample["target_aux_label"] = self._target_aux_labels[row["catalog_id"]][
                frame
            ]
        if self.tcp_path_mask_path is not None:
            if self._tcp_path_masks is None:
                with np.load(self.tcp_path_mask_path, allow_pickle=False) as archive:
                    self._tcp_path_masks = dict(archive.items())
            sample["tcp_path_mask"] = self._tcp_path_masks[row["catalog_id"]][
                frame
            ] & loss_mask[:, :7].all(axis=-1)
        return sample

    def read_images(
        self,
        row: dict,
        frame: int,
        *,
        rng: np.random.Generator | None = None,
        include_auxiliary: bool = True,
        swap_external_slots: bool = False,
        aug_rng: np.random.Generator | None = None,
        epoch: int = 0,
    ) -> tuple[dict, dict, np.ndarray | None]:
        """Read role-routed views and the aligned cue at the observation timestamp."""
        from rlinf.data.datasets.video import VideoFrameCache

        from .camera_index import MolmoCameraIndex
        from .image import (
            augment_sim2real_image,
            camera_feature,
            camera_role,
            preprocess_molmo_image,
            select_camera_slots,
        )

        videos = list(row["videos"].values())
        if row["catalog_id"].split(":", 1)[0] in {"molmobot", "molmobot_val"}:
            reference = next(
                video for video in videos if camera_role(video) == "external"
            )
            source = Path(reference["path"]).parents[3]
            if source.name not in self._camera_indexes:
                self._camera_indexes[source.name] = MolmoCameraIndex(
                    self.camera_index_dir / source.name
                )
            camera = 0
            if self.split == "train":
                camera = int(np.random.randint(3) if rng is None else rng.integers(3))
            episode = int(row["catalog_id"].rsplit(":", 1)[1])
            external = self._camera_indexes[source.name].video(source, episode, camera)
            videos = [external] + [
                video for video in videos if camera_role(video) == "wrist"
            ]
        selected = select_camera_slots(videos, randomize=self.split == "train", rng=rng)
        if (
            swap_external_slots
            and "base_0_rgb" in selected
            and "base_1_rgb" in selected
        ):
            selected["base_0_rgb"], selected["base_1_rgb"] = (
                selected["base_1_rgb"],
                selected["base_0_rgb"],
            )
        if self._video_cache is None:
            self._video_cache = VideoFrameCache(self.video_cache_files)
        video_feature = row.get("video_timestamp_feature")
        if video_feature:
            if self._cache is None:
                self._cache = NumericEpisodeCache(
                    self.cache_files, numeric_cache_dir=self.numeric_cache_dir
                )
            video_clock = self._cache.read_columns(row, [video_feature])[
                video_feature
            ].reshape(-1)
            video_offset = float(video_clock[frame] - video_clock[0])
        else:
            video_offset = frame / row["fps"]
        images, features = {}, {}
        heatmap = None
        has_image_aug = self.split == "train" and (
            self.wrist_geom_aug or self.sim2real_photometric_aug or self.external_bg_aug
        )
        effective_aug_rng = aug_rng if aug_rng is not None else np.random.default_rng()
        for slot, video in selected.items():
            if slot == "base_1_rgb" and not include_auxiliary:
                continue
            pixels = self._video_cache.read(
                video["path"],
                video["from_timestamp"] + video_offset,
                tolerance_s=0.5 / row["fps"] + 1e-5,
            )
            feature = camera_feature(video)
            if self.target_cue_path is not None and slot == "base_0_rgb":
                cam_name = feature.rsplit(".", 1)[-1]
                if self.target_cue_mode == "point_dot":
                    from rlinf.data.datasets.openpi_official.target_cue import (
                        draw_t0_point_dot,
                        episode_point_dot_rng,
                        jitter_t0_point,
                        load_t0_point_cue_table,
                        lookup_t0_point,
                    )

                    if self._target_cues is None:
                        self._target_cues = load_t0_point_cue_table(
                            self.target_cue_path
                        )
                    point_xy = lookup_t0_point(
                        self._target_cues, row["catalog_id"], cam_name
                    )
                    if point_xy is not None:
                        if self.split == "train" and self.target_cue_jitter_std > 0.0:
                            pt_rng = episode_point_dot_rng(
                                seed=self.auxiliary_view_seed,
                                epoch=epoch,
                                catalog_id=row["catalog_id"],
                                camera_name=cam_name,
                            )
                            point_xy = jitter_t0_point(
                                point_xy,
                                rng=pt_rng,
                                jitter_std=self.target_cue_jitter_std,
                                max_jitter=self.target_cue_max_jitter,
                            )
                        pixels = draw_t0_point_dot(pixels, point_xy)
                else:
                    from rlinf.data.datasets.openpi_official.target_cue import (
                        target_heatmap,
                        target_region,
                    )

                    if self._target_cues is None:
                        with np.load(self.target_cue_path) as archive:
                            self._target_cues = dict(archive.items())
                    key = f"{row['catalog_id']}/{cam_name}"
                    count = int(self._target_cues[f"{key}/num_points"][frame])
                    points = self._target_cues[f"{key}/points"][frame, :count]
                    if self.target_cue_mode == "heatmap":
                        heatmap = target_heatmap(pixels.shape, points)
                    else:
                        pixels = target_region(pixels, points)
            if has_image_aug:

                def apply_aug(crop: np.ndarray, *, _slot: str = slot) -> np.ndarray:
                    return augment_sim2real_image(
                        crop,
                        slot=_slot,
                        rng=effective_aug_rng,
                        wrist_geom_aug=self.wrist_geom_aug,
                        wrist_geom_aug_scale=self.wrist_geom_aug_scale,
                        photometric_aug=self.sim2real_photometric_aug,
                        external_bg_aug=self.external_bg_aug,
                    )

                images[slot] = preprocess_molmo_image(
                    pixels,
                    post_crop_fn=apply_aug,
                    slot=slot,
                    crop_mode=self.image_crop_mode,
                    target_size=self.image_target_size,
                )
            else:
                images[slot] = preprocess_molmo_image(
                    pixels,
                    slot=slot,
                    crop_mode=self.image_crop_mode,
                    target_size=self.image_target_size,
                )
            features[slot] = feature
        return images, features, heatmap


def qtarget_assets(manifest_dir: str | Path) -> dict:
    """Read source-routed train-only statistics for native-frame command chunks."""
    root = Path(manifest_dir)
    metadata = json.loads((root / "normalization.json").read_text())
    from .time_grid import PHYSICAL_TIME_GRID, physical_qtarget_recipe

    representation = metadata.get("model_adapter", {}).get(
        "action_representation", "absolute"
    )
    if metadata["target_recipe"] == physical_qtarget_recipe(RECIPE):
        if (
            metadata.get("time_grid") != PHYSICAL_TIME_GRID
            or metadata.get("action_horizon") != PHYSICAL_TIME_GRID["action_horizon"]
            or metadata.get("statistics_revision") != "physical_time_grid_v1"
            or metadata.get("statistics_representation") != representation
        ):
            raise ValueError("Physical qtargets require matching time-grid statistics")
    elif metadata["target_recipe"] != RECIPE or metadata.get("time_grid") is not None:
        raise ValueError("Expected a canonical native or physical qtarget recipe")
    width = action_dimension(representation)
    if metadata.get("action_dim", 8) != width:
        raise ValueError(
            "Canonical statistics width does not match action representation"
        )
    if representation in EE_REPRESENTATIONS and any(
        stats["robot_identity"]["robot_type"] != "franka_fr3"
        or stats["robot_identity"]["gripper_type"] != "robotiq_2f85"
        for stats in metadata["schemas"].values()
    ):
        raise ValueError(
            "EE pose targets require native FR3/Robotiq grasp-site geometry"
        )
    loss_contract = metadata.get("loss_contract")
    if loss_contract is not None:
        if (
            loss_contract != OFFICIAL_FULL32_LOSS_CONTRACT
            or representation != "absolute"
        ):
            raise ValueError(
                "Official full32 requires absolute action8 and matching loss contract"
            )
        adapter = metadata["model_adapter"]
        if adapter.get("loss_reduction") != "full_action_mean" or adapter.get(
            "common_arm_mask", False
        ):
            raise ValueError(
                "Official full32 requires full_action_mean without grouped physical masking"
            )
    sampler_contract = (
        dict(OFFICIAL_FULL32_SAMPLER_CONTRACT)
        if loss_contract is not None
        else {
            "name": "known_zero_linear_fm_padding",
            "version": 1,
            "physical_action_dim": width,
            "padding_clean_value": 0.0,
            "padding_path": "time_times_initial_noise",
        }
    )
    return {
        "version": 1,
        "recipe": metadata["target_recipe"],
        "normalization": metadata,
        "image_keys": list(SLOTS),
        **({"loss_contract": dict(loss_contract)} if loss_contract is not None else {}),
        "sampler_contract": sampler_contract,
    }


def save_qtarget_assets(
    manifest_dir: str | Path,
    output_assets_dir: str | Path,
    *,
    image_crop_mode: str = "default",
) -> None:
    """Export canonical units, source routes and statistics with the model."""
    root = Path(output_assets_dir)
    root.mkdir(parents=True, exist_ok=True)
    assets = qtarget_assets(manifest_dir)
    if image_crop_mode != "default":
        assets["image_crop_mode"] = image_crop_mode
    (root / "canonical_qtarget.json").write_text(json.dumps(assets, indent=2) + "\n")


class QtargetInputTransform:
    """Normalize canonical physical state using an explicit source-schema route."""

    def __init__(self, train_config: Any, assets: dict) -> None:
        from openpi import transforms
        from openpi.training.config import ModelTransformFactory

        if (
            train_config.model.action_dim
            < action_dimension(
                assets["normalization"]
                .get("model_adapter", {})
                .get("action_representation", "absolute")
            )
            or train_config.model.action_horizon
            != assets["normalization"]["action_horizon"]
        ):
            raise ValueError(
                "Canonical data requires sufficient model action_dim and matching horizon"
            )
        self.schemas = assets["normalization"]["schemas"]
        self.model_adapter = assets["normalization"].get("model_adapter", {})
        self.image_keys = tuple(assets.get("image_keys", ()))
        self.model_transform = transforms.compose(
            ModelTransformFactory()(train_config.model).inputs
        )
        self.discrete_state_input = bool(
            getattr(train_config.model, "discrete_state_input", False)
        )

    def __call__(self, observation: dict) -> dict:
        observation = dict(observation)
        if self.image_keys == SLOTS:
            images = dict(observation["image"])
            masks = dict(observation.get("image_mask", {}))
            if "base_1_rgb" not in images and "right_wrist_0_rgb" in images:
                images["base_1_rgb"] = images.pop("right_wrist_0_rgb")
                masks["base_1_rgb"] = masks.pop("right_wrist_0_rgb", True)
            observation["image"] = {
                slot: images.get(slot, np.zeros((224, 224, 3), dtype=np.uint8))
                for slot in SLOTS
            }
            observation["image_mask"] = {
                slot: masks.get(slot, slot in images) for slot in SLOTS
            }
        schema = observation.pop("source_schema")
        stats = self.schemas[schema]
        mask = np.asarray(observation.pop("state_mask"), dtype=bool)
        if "actions" in observation:
            observation["state"], observation["actions"], _ = normalize_qtarget_sample(
                np.asarray(observation["state"]),
                mask,
                np.asarray(observation["actions"]),
                np.isfinite(observation["actions"]),
                stats,
                self.model_adapter,
            )
        else:
            observation["state"] = np.where(
                mask, normalize(observation["state"], stats["state"]), 0
            ).astype(np.float32)
        return _apply_model_transform(
            self.model_transform,
            observation,
            discrete_state_input=self.discrete_state_input,
        )


class QtargetOutputTransform:
    """Decode canonical targets; native robot command conversion is external.

    The gripper output remains closedness in [0, 1] units. This transform does
    not produce MolmoBot actuator commands or recover native gripper state.
    """

    def __init__(self, assets: dict) -> None:
        self.schemas = assets["normalization"]["schemas"]
        self.model_adapter = assets["normalization"].get("model_adapter", {})
        self.action_width = action_dimension(
            self.model_adapter.get("action_representation", "absolute")
        )

    def __call__(self, output: dict) -> dict:
        output = dict(output)
        schema = output.pop("source_schema")
        output["actions"] = unnormalize(
            output["actions"][..., : self.action_width], self.schemas[schema]["action"]
        )
        representation = self.model_adapter.get("action_representation", "absolute")
        if representation == "joint_delta":
            state = unnormalize(output["state"][..., :8], self.schemas[schema]["state"])
            output["actions"][..., :7] += state[..., None, :7]
        elif representation == EE_LOCAL_REPRESENTATION:
            state = unnormalize(output["state"][..., :8], self.schemas[schema]["state"])
            output["actions"] = ee_local_to_base_delta(state, output["actions"])
        return output
