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

"""Unit tests for camera-aligned spatial prompts in CanonicalQtargetDataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.data.datasets.openpi.manifest_index import (
    ManifestIndex,
    build_manifest_indexes,
)
from rlinf.data.datasets.openpi_official.qtarget import (
    RECIPE,
    CanonicalQtargetDataset,
    _resolve_prompt_for_camera,
)


def _sample_videos() -> dict[str, dict[str, Any]]:
    return {
        "base_0_rgb": {
            "path": "/tmp/primary.mp4",
            "from_timestamp": 0.0,
            "role": "external",
            "feature": "observation.images.exterior",
        },
        "left_wrist_0_rgb": {
            "path": "/tmp/wrist.mp4",
            "from_timestamp": 0.0,
            "role": "wrist",
            "feature": "observation.images.wrist",
        },
        "base_1_rgb": {
            "path": "/tmp/auxiliary.mp4",
            "from_timestamp": 0.0,
            "role": "external",
            "feature": "observation.images.auxiliary_exterior",
        },
    }


def _write_minimal_manifest(root: Path, rows: list[dict[str, Any]]) -> None:
    stats = {
        "count": [10] * 8,
        "mean": [0.0] * 8,
        "std": [1.0] * 8,
        "q01": [-1.0] * 8,
        "q99": [1.0] * 8,
        "transform": "quantile",
    }
    norm = {
        "version": 2,
        "target_recipe": dict(RECIPE),
        "sampling_unit": "episode",
        "action_horizon": 4,
        "action_dim": 8,
        "model_adapter": {"action_representation": "absolute"},
        "schemas": {
            "demo": {
                "weight": 1.0,
                "robot_identity": {
                    "robot_type": "franka_fr3",
                    "gripper_type": "robotiq_2f85",
                },
                "state": stats,
                "action": stats,
            }
        },
    }
    files = {
        "train.jsonl": "".join(json.dumps(r) + "\n" for r in rows),
        "val.jsonl": "",
        "test.jsonl": "",
        "normalization.json": json.dumps(norm) + "\n",
    }
    digests = {}
    for name, text in files.items():
        path = root / name
        path.write_text(text, encoding="utf-8")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "contract.json").write_text(
        json.dumps({"version": 2, "files": digests}), encoding="utf-8"
    )
    build_manifest_indexes(root)


class _StubNumericCache:
    def read_columns(self, row: dict[str, Any], columns: list[str]) -> dict[str, Any]:
        frames = int(row["frames"])
        return {
            "action": np.zeros((frames, 8), dtype=np.float32),
            "observation.state": np.zeros((frames, 8), dtype=np.float32),
            "observation.state_mask": np.ones((frames, 8), dtype=np.float32),
        }


class _StubVideoCache:
    def read(self, path: str, timestamp_s: float, *, tolerance_s: float) -> np.ndarray:
        val = 10 if "primary" in path else (200 if "auxiliary" in path else 100)
        return np.full((352, 624, 3), val, dtype=np.uint8)


def _make_dataset(
    manifest_dir: Path,
    *,
    external_slot_swap_prob: float,
    auxiliary_view_keep_prob: float | None = None,
) -> CanonicalQtargetDataset:
    ds = CanonicalQtargetDataset(
        manifest_dir,
        model_path=manifest_dir,
        split="train",
        action_horizon=4,
        external_slot_swap_prob=external_slot_swap_prob,
        auxiliary_view_keep_prob=auxiliary_view_keep_prob,
    )
    ds._cache = _StubNumericCache()
    ds._video_cache = _StubVideoCache()
    ds._model_transform = lambda obs: dict(obs)
    ds._model_action_dim = 8
    ds._discrete_state_input = False
    return ds


def test_resolve_prompt_for_camera_modes_and_fallbacks() -> None:
    row = {
        "task": "Pick up the red cube",
        "videos": _sample_videos(),
        "task_by_camera": {
            "primary": "Pick up the red cube to the left of the blue block",
            "auxiliary": "Pick up the red cube in front of the blue block",
        },
    }
    assert (
        _resolve_prompt_for_camera(row, {"base_0_rgb": "observation.images.exterior"})
        == "Pick up the red cube to the left of the blue block"
    )
    assert (
        _resolve_prompt_for_camera(
            row, {"base_0_rgb": "observation.images.auxiliary_exterior"}
        )
        == "Pick up the red cube in front of the blue block"
    )

    # Missing auxiliary key falls back to row["task"] rather than wrong primary prompt.
    partial_row = {
        **row,
        "task_by_camera": {"primary": "Pick up the red cube to the left of the cone"},
    }
    assert (
        _resolve_prompt_for_camera(
            partial_row, {"base_0_rgb": "observation.images.auxiliary_exterior"}
        )
        == "Pick up the red cube"
    )

    # Legacy row without task_by_camera preserves row["task"].
    legacy_row = {"task": "Pick up the green cylinder", "videos": _sample_videos()}
    assert (
        _resolve_prompt_for_camera(
            legacy_row, {"base_0_rgb": "observation.images.auxiliary_exterior"}
        )
        == "Pick up the green cylinder"
    )

    # Direct feature key and task_primary/task_auxiliary support.
    feat_row = {
        "task": "fallback",
        "videos": _sample_videos(),
        "task_by_camera": {
            "observation.images.auxiliary_exterior": "Pick up the leftmost block"
        },
    }
    assert (
        _resolve_prompt_for_camera(
            feat_row, {"base_0_rgb": "observation.images.auxiliary_exterior"}
        )
        == "Pick up the leftmost block"
    )
    flat_row = {
        "task": "fallback",
        "videos": _sample_videos(),
        "task_primary": "primary flat",
        "task_auxiliary": "auxiliary flat",
    }
    assert (
        _resolve_prompt_for_camera(
            flat_row, {"base_0_rgb": "observation.images.auxiliary_exterior"}
        )
        == "auxiliary flat"
    )


def test_qtarget_dataset_prompt_tracks_external_slot_swap_and_aux_drop(
    tmp_path: Path,
) -> None:
    p_prompt = "Pick up the block to the left of the blue cone"
    a_prompt = "Pick up the block behind the blue cone"
    rows = [
        {
            "catalog_id": "ep:0",
            "source_group_id": "g:0",
            "schema_id": "demo",
            "data_file": "/tmp/ep0.parquet",
            "frames": 6,
            "core_range": [0, 6],
            "anchor_indices": [0, 1],
            "fps": 15.0,
            "videos": _sample_videos(),
            "task": p_prompt,
            "task_by_camera": {"primary": p_prompt, "auxiliary": a_prompt},
        },
        {
            "catalog_id": "ep:1",
            "source_group_id": "g:1",
            "schema_id": "demo",
            "data_file": "/tmp/ep1.parquet",
            "frames": 6,
            "core_range": [0, 6],
            "anchor_indices": [0],
            "fps": 15.0,
            "videos": _sample_videos(),
            "task": "Pick up the yellow cylinder",
        },
    ]
    _write_minimal_manifest(tmp_path, rows)

    # ManifestIndex preserves task_by_camera and leaves legacy rows untouched.
    mi = ManifestIndex(tmp_path / "train.index")
    assert mi[0]["task_by_camera"] == {"primary": p_prompt, "auxiliary": a_prompt}
    assert "task_by_camera" not in mi[1]

    # No swap: base_0_rgb gets primary camera and primary spatial prompt.
    ds_no_swap = _make_dataset(tmp_path, external_slot_swap_prob=0.0)
    sample_no_swap = ds_no_swap[0]
    assert (
        sample_no_swap["sample_camera_features"]["base_0_rgb"]
        == "observation.images.exterior"
    )
    assert sample_no_swap["observation"]["prompt"] == p_prompt

    # Swap with both views: base_0_rgb gets auxiliary camera and auxiliary prompt.
    ds_swap = _make_dataset(tmp_path, external_slot_swap_prob=1.0)
    sample_swap = ds_swap[0]
    assert (
        sample_swap["sample_camera_features"]["base_0_rgb"]
        == "observation.images.auxiliary_exterior"
    )
    assert sample_swap["observation"]["prompt"] == a_prompt

    # Swap + aux dropout: base_1_rgb (original primary) is dropped, base_0_rgb holds auxiliary.
    ds_swap_drop = _make_dataset(
        tmp_path, external_slot_swap_prob=1.0, auxiliary_view_keep_prob=0.0
    )
    sample_swap_drop = ds_swap_drop[0]
    assert sample_swap_drop["observation"]["image_mask"]["base_0_rgb"] is True
    assert sample_swap_drop["observation"]["image_mask"]["base_1_rgb"] is False
    assert (
        sample_swap_drop["sample_camera_features"]["base_0_rgb"]
        == "observation.images.auxiliary_exterior"
    )
    assert sample_swap_drop["observation"]["prompt"] == a_prompt

    # Legacy row without task_by_camera stays on row["task"] even under swap.
    sample_legacy = ds_swap[2]
    assert sample_legacy["observation"]["prompt"] == "Pick up the yellow cylinder"


def test_qtarget_passes_sample_rng_and_uses_image_target_size_placeholder(
    tmp_path: Path,
) -> None:
    """CanonicalQtargetDataset forwards sample_rng to read_images and sizes missing placeholders to image_target_size."""
    rows = [
        {
            "catalog_id": "ep:0",
            "source_group_id": "g:0",
            "schema_id": "demo",
            "data_file": "/tmp/ep0.parquet",
            "frames": 6,
            "core_range": [0, 6],
            "anchor_indices": [0],
            "fps": 15.0,
            "videos": _sample_videos(),
            "task": "Pick up the red cube",
        }
    ]
    _write_minimal_manifest(tmp_path, rows)

    ds = CanonicalQtargetDataset(
        tmp_path,
        model_path=tmp_path,
        split="train",
        action_horizon=4,
        auxiliary_view_keep_prob=0.0,
        image_target_size=256,
    )
    ds._cache = _StubNumericCache()
    ds._video_cache = _StubVideoCache()
    ds._model_transform = lambda obs: dict(obs)
    ds._model_action_dim = 8
    ds._discrete_state_input = False

    seen_rngs: list[Any] = []
    orig_read_images = ds.read_images

    def _spy_read_images(*args: Any, **kwargs: Any):
        seen_rngs.append(kwargs.get("rng"))
        return orig_read_images(*args, **kwargs)

    ds.read_images = _spy_read_images  # type: ignore[method-assign]
    sample = ds[(0, None, 0)]
    assert len(seen_rngs) == 1
    assert isinstance(seen_rngs[0], np.random.Generator)
    assert sample["observation"]["image_mask"]["base_1_rgb"] is False
    assert sample["observation"]["image"]["base_1_rgb"].shape == (256, 256, 3)
    assert sample["observation"]["image"]["base_0_rgb"].shape == (256, 256, 3)
