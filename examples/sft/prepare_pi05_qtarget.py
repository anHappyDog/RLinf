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

"""Prepare Pi0.5 statistics without changing canonical data or source manifests."""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from rlinf.data.datasets.openpi.manifest_index import ManifestIndex
from rlinf.data.datasets.openpi_official.action_space import (
    EE_REPRESENTATIONS,
    action_dimension,
    encode_actions,
)
from rlinf.data.datasets.openpi_official.qtarget import (
    OFFICIAL_FULL32_LOSS_CONTRACT,
    RECIPE,
    CanonicalQtargetDataset,
)
from rlinf.data.datasets.openpi_official.time_grid import (
    PHYSICAL_TIME_GRID,
    physical_qtarget_recipe,
)
from rlinf.utils.logging import get_logger


def _quantile_stats(values: np.ndarray, mask: np.ndarray) -> dict:
    counts, low, high, means, stds = [], [], [], [], []
    for column in range(values.shape[-1]):
        valid = values[..., column][mask[..., column]]
        counts.append(int(valid.size))
        quantiles = np.quantile(valid, [0.01, 0.99]) if valid.size else (0.0, 0.0)
        low.append(float(quantiles[0]))
        high.append(float(quantiles[1]))
        means.append(float(valid.mean()) if valid.size else 0.0)
        stds.append(float(valid.std()) if valid.size else 1.0)
    return {
        "count": counts,
        "mean": means,
        "std": stds,
        "q01": low,
        "q99": high,
        "transform": "quantile",
    }


def prepare(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    stats_samples: int = 4096,
    target_hz: float | None = None,
    action_representation: str = "joint_delta",
    statistics_anchors: str | Path | None = None,
    common_arm_mask: bool = False,
    loss_mode: str = "physical_masked",
) -> dict:
    """Reuse read-only split indexes and estimate train-only state/action quantiles.

    Arm targets use the requested representation; gripper targets remain absolute
    closedness. Source parquet files are untouched.
    """
    if loss_mode not in ("physical_masked", "official_full32"):
        raise ValueError("Expected physical_masked or official_full32 loss mode")
    if loss_mode == "official_full32" and (
        action_representation != "absolute" or common_arm_mask
    ):
        raise ValueError("Official full32 requires absolute actions without common_arm_mask")
    if stats_samples <= 0:
        raise ValueError("Expected a positive statistics sample count")
    if action_representation not in ("absolute", "joint_delta", *EE_REPRESENTATIONS):
        raise ValueError(
            "Preparation requires absolute, joint_delta, ee_delta_pose6d or ee_local_delta_pose6d"
        )
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir)
    normalization = json.loads((source_dir / "normalization.json").read_text())
    if normalization["target_recipe"] not in (RECIPE, physical_qtarget_recipe(RECIPE)):
        raise ValueError("Expected a canonical native or physical qtarget recipe")
    if target_hz is not None and (
        target_hz != 16.0 or normalization["action_horizon"] != 16
    ):
        raise ValueError("Physical qtargets require H16 at 16Hz over one second")
    source_contract_path = source_dir / "contract.json"
    source_contract = json.loads(source_contract_path.read_text())
    source_fingerprint = hashlib.sha256(source_contract_path.read_bytes()).hexdigest()
    selected_anchors = (
        json.loads(Path(statistics_anchors).read_text())
        if statistics_anchors is not None
        else {"version": 1, "source_contract_sha256": source_fingerprint, "anchors": {}}
    )
    if selected_anchors["source_contract_sha256"] != source_fingerprint:
        raise ValueError("Statistics anchor IDs belong to a different source contract")
    indexes = {
        split: ManifestIndex(source_dir / f"{split}.index")
        for split in ("train", "val", "test")
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset = CanonicalQtargetDataset(
        source_dir,
        model_path=".",
        action_horizon=normalization["action_horizon"],
    )
    if target_hz is not None:
        # Statistics must use the same physical targets as the output dataset.
        dataset.time_grid = dict(PHYSICAL_TIME_GRID)
        normalization["time_grid"] = dict(PHYSICAL_TIME_GRID)
        normalization["target_recipe"] = physical_qtarget_recipe(RECIPE)
    candidates = {}
    for episode, row in enumerate(dataset.episodes):
        start = int(dataset.ends[episode - 1]) if episode else 0
        count = int(dataset.ends[episode]) - start
        candidates.setdefault(row["schema_id"], []).append((start, count))

    for schema, stats in normalization["schemas"].items():
        schema_started = time.monotonic()
        clips = candidates[schema]
        ends = np.cumsum([count for _, count in clips])
        if statistics_anchors is None:
            local_selected = np.unique(
                np.linspace(
                    0, ends[-1] - 1, min(stats_samples, ends[-1]), dtype=np.int64
                )
            )
            selected = []
            for local_index in local_selected:
                episode = int(np.searchsorted(ends, local_index, side="right"))
                offset = int(local_index) - (int(ends[episode - 1]) if episode else 0)
                selected.append(clips[episode][0] + offset)
            selected_anchors["anchors"][schema] = selected
        else:
            selected = selected_anchors["anchors"][schema]
        if not selected:
            raise ValueError(f"Expected training statistics anchors for {schema}")
        states, state_masks, actions, action_masks = [], [], [], []
        for index in selected:
            row, _, state, state_mask, action, action_mask, _, _ = dataset.raw_item(
                index
            )
            if row["schema_id"] != schema:
                raise ValueError(
                    f"Statistics anchor {index} does not belong to {schema}"
                )
            action, action_mask = encode_actions(
                state,
                action,
                action_mask,
                state_mask,
                action_representation,
                common_arm_mask=common_arm_mask,
            )
            states.append(state)
            state_masks.append(state_mask)
            actions.append(action)
            action_masks.append(action_mask)
        stats["state"] = _quantile_stats(np.stack(states), np.stack(state_masks))
        stats["action"] = _quantile_stats(
            np.concatenate(actions), np.concatenate(action_masks)
        )
        stats["stats_anchors"] = len(selected)
        get_logger().info(
            "Prepared Pi0.5 quantiles: %s, %d anchors, %.1fs",
            schema,
            len(selected),
            time.monotonic() - schema_started,
        )

    width = action_dimension(action_representation)
    normalization["action_dim"] = width
    normalization["model_adapter"] = {
        "action_representation": action_representation,
    }
    normalization.pop("loss_contract", None)
    if loss_mode == "official_full32":
        normalization["loss_contract"] = dict(OFFICIAL_FULL32_LOSS_CONTRACT)
        normalization["model_adapter"]["loss_reduction"] = "full_action_mean"
    if common_arm_mask:
        normalization["model_adapter"].update(
            common_arm_mask=True,
            loss_reduction="arm_gripper_7_1",
            arm_action_dim=width - 1,
            gripper_index=width - 1,
        )
    if normalization.get("time_grid") is not None:
        normalization["statistics_revision"] = "physical_time_grid_v1"
        normalization["statistics_representation"] = action_representation
    normalization["stats_budget_per_schema"] = stats_samples
    normalization["source_contract_sha256"] = source_fingerprint
    anchors_path = output_dir / "statistics_anchors.json"
    anchors_path.write_text(json.dumps(selected_anchors, indent=2) + "\n")
    normalization["statistics_anchors_sha256"] = hashlib.sha256(
        anchors_path.read_bytes()
    ).hexdigest()
    normalization_path = output_dir / "normalization.json"
    normalization_path.write_text(json.dumps(normalization, indent=2) + "\n")
    contract = {**source_contract, "files": dict(source_contract["files"])}
    contract["files"]["normalization.json"] = hashlib.sha256(
        normalization_path.read_bytes()
    ).hexdigest()
    contract["files"]["statistics_anchors.json"] = normalization[
        "statistics_anchors_sha256"
    ]
    for name in contract["files"]:
        if name not in ("normalization.json", "statistics_anchors.json"):
            (output_dir / name).symlink_to(source_dir / name)
    contract_path = output_dir / "contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n")
    fingerprint = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    files = {
        name: [path.stat().st_size, path.stat().st_mtime_ns]
        for name in contract["files"]
        for path in [output_dir / name]
    }
    for split, index in indexes.items():
        directory = output_dir / f"{split}.index"
        directory.mkdir()
        for path in index.directory.iterdir():
            if path.name != "metadata.json":
                (directory / path.name).symlink_to(path)
        metadata = {
            **index.metadata,
            "files": files,
            "manifest_fingerprint": fingerprint,
        }
        (directory / "metadata.json").write_text(json.dumps(metadata) + "\n")
    return normalization


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-samples-per-schema", type=int, default=4096)
    parser.add_argument("--target-hz", type=float, choices=[16.0])
    parser.add_argument(
        "--action-representation",
        choices=["absolute", "joint_delta", *EE_REPRESENTATIONS],
        default="joint_delta",
    )
    parser.add_argument("--statistics-anchors", type=Path)
    parser.add_argument("--common-arm-mask", action="store_true")
    parser.add_argument(
        "--loss-mode", choices=["physical_masked", "official_full32"], default="physical_masked"
    )
    args = parser.parse_args()
    prepare(
        args.source_dir,
        args.output,
        stats_samples=args.stats_samples_per_schema,
        target_hz=args.target_hz,
        action_representation=args.action_representation,
        statistics_anchors=args.statistics_anchors,
        common_arm_mask=args.common_arm_mask,
        loss_mode=args.loss_mode,
    )
