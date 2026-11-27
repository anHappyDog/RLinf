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

"""Prepare compact numeric Parquet files for existing mixture manifests."""

import argparse
import json
from pathlib import Path

from rlinf.data.datasets.openpi.manifest_index import ManifestIndex
from rlinf.data.datasets.openpi_official.qtarget import RECIPE
from rlinf.data.datasets.openpi_official.time_grid import physical_qtarget_recipe
from rlinf.data.datasets.parquet import prepare_numeric_cache
from rlinf.utils.logging import get_logger


def collect_numeric_files(manifest_dirs: list[str | Path]) -> dict[str, list[str]]:
    """Collect the numeric columns consumed by native and trajectory mixtures."""
    files: dict[str, set[str]] = {}
    resolved_paths: dict[str, str] = {}
    for directory in manifest_dirs:
        root = Path(directory)
        metadata = json.loads((root / "normalization.json").read_text())
        target_recipe = metadata.get("target_recipe")
        canonical = (
            target_recipe is not None
            and target_recipe["name"]
            in (RECIPE["name"], physical_qtarget_recipe(RECIPE)["name"])
        )
        for split in ("train", "val", "test"):
            index_dir = root / f"{split}.index"
            if index_dir.is_dir():
                index = ManifestIndex(index_dir)
                rows_path = index.directory / "rows.jsonl"
            else:
                rows_path = root / f"{split}.jsonl"
            with rows_path.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    recipe = row.get("target_recipe")
                    columns = {"observation.state"}
                    if recipe is None:
                        columns.add("action")
                    if canonical:
                        columns.add("observation.state_mask")
                    for field in (
                        "timestamp_feature",
                        "video_timestamp_feature",
                        "action_mask_feature",
                        "supervision_mask_feature",
                    ):
                        if row.get(field):
                            columns.add(row[field])
                    if recipe is not None:
                        columns.add(recipe["timestamp_feature"])
                        for field in ("gripper_target", "gripper_state"):
                            if recipe.get(field) is not None:
                                columns.add(recipe[field]["feature"])
                    source_path = row["data_file"]
                    if source_path not in resolved_paths:
                        resolved_paths[source_path] = str(Path(source_path).resolve())
                    source = resolved_paths[source_path]
                    files.setdefault(source, set()).update(columns)
    return {path: sorted(columns) for path, columns in files.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--row-group-size", type=int, default=4096)
    args = parser.parse_args()
    files = collect_numeric_files(args.manifest_dir)
    prepare_numeric_cache(files, args.output, row_group_size=args.row_group_size)
    get_logger().info(
        "Prepared numeric cache for %d source files in %s", len(files), args.output
    )
