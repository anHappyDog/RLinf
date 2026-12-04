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

"""Bounded row-group reads for numeric episodes packed into Parquet files."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def prepare_numeric_cache(
    files: Mapping[str | Path, Sequence[str]],
    output_dir: str | Path,
    *,
    row_group_size: int = 4096,
) -> dict:
    """Write selected columns with bounded row groups and unchanged row positions.

    The output becomes readable only when every source has been copied and
    ``metadata.json`` is published. Original sources must remain immutable.

    Args:
        files: Source Parquet paths and the top-level columns to retain.
        output_dir: New directory for the sidecars and their source metadata.
        row_group_size: Maximum number of rows in each sidecar row group.

    Returns:
        The published source-to-sidecar metadata.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if row_group_size < 1:
        raise ValueError("Expected a positive numeric cache row-group size")
    sources: dict[str, set[str]] = {}
    for path, columns in files.items():
        if not columns:
            raise ValueError(f"Expected numeric columns for {path}")
        sources.setdefault(str(Path(path).resolve()), set()).update(columns)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {"version": 1, "row_group_size": row_group_size, "files": {}}
    for source, selected in sorted(sources.items()):
        source_path = Path(source)
        before = source_path.stat()
        columns = sorted(selected)
        filename = hashlib.sha256(source.encode()).hexdigest() + ".parquet"
        destination = output_dir / filename
        pending = destination.with_suffix(".tmp")
        with pq.ParquetFile(source_path) as reader:
            schema = pa.schema(
                [reader.schema_arrow.field(name) for name in columns],
                metadata=reader.schema_arrow.metadata,
            )
            with pq.ParquetWriter(pending, schema) as writer:
                for batch in reader.iter_batches(
                    batch_size=row_group_size, columns=columns, use_threads=False
                ):
                    writer.write_batch(batch, row_group_size=row_group_size)
        after = source_path.stat()
        if (after.st_size, after.st_mtime_ns) != (
            before.st_size,
            before.st_mtime_ns,
        ):
            raise ValueError(
                f"Numeric cache source changed during preparation: {source}"
            )
        pending.replace(destination)
        cached_stat = destination.stat()
        metadata["files"][source] = {
            "path": filename,
            "source_size": after.st_size,
            "source_mtime_ns": after.st_mtime_ns,
            "cache_size": cached_stat.st_size,
            "cache_mtime_ns": cached_stat.st_mtime_ns,
            "columns": columns,
        }
    pending_metadata = output_dir / "metadata.tmp"
    pending_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    pending_metadata.replace(output_dir / "metadata.json")
    return metadata


class ParquetEpisodeCache:
    """Cache selected numeric row groups and metadata without retaining file handles."""

    def __init__(
        self, max_files: int = 4, *, numeric_cache_dir: str | Path | None = None
    ) -> None:
        self.max_files = max_files
        self.numeric_cache_dir = (
            Path(numeric_cache_dir) if numeric_cache_dir is not None else None
        )
        self._numeric_sources = (
            json.loads((self.numeric_cache_dir / "metadata.json").read_text())["files"]
            if self.numeric_cache_dir is not None
            else None
        )
        self._metadata: OrderedDict[str, tuple[Any, np.ndarray]] = OrderedDict()
        self._groups: OrderedDict[tuple, dict[str, np.ndarray]] = OrderedDict()

    def read_columns(self, row: dict, columns: list[str]) -> dict[str, np.ndarray]:
        """Read an episode interval, decoding only intersecting row groups.

        ``row`` supplies ``data_file``, ``row_offset`` and ``frames``. Both caches
        contain at most ``max_files`` entries. Returned arrays retain the stored
        numeric dtypes and trailing list dimensions.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        source_path = Path(row["data_file"])
        path = str(source_path)
        if self._numeric_sources is not None:
            source = str(source_path.resolve())
            if source not in self._numeric_sources:
                raise ValueError(f"Numeric cache has no prepared source: {source}")
            entry = self._numeric_sources[source]
            stat = source_path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (
                entry["source_size"],
                entry["source_mtime_ns"],
            ):
                raise ValueError(f"Numeric cache source changed: {source}")
            missing = set(columns) - set(entry["columns"])
            if missing:
                raise ValueError(
                    f"Numeric cache is missing columns {sorted(missing)} for {source}"
                )
            path = str(self.numeric_cache_dir / entry["path"])
            cached_stat = Path(path).stat()
            if (cached_stat.st_size, cached_stat.st_mtime_ns) != (
                entry["cache_size"],
                entry["cache_mtime_ns"],
            ):
                import os
                import socket

                current_metadata = self.numeric_cache_dir / "metadata.json"
                current_entry = json.loads(current_metadata.read_text())["files"][
                    source
                ]
                raise ValueError(
                    f"Prepared numeric cache changed: {path}; "
                    f"actual={(cached_stat.st_size, cached_stat.st_mtime_ns)}; "
                    f"expected={(entry['cache_size'], entry['cache_mtime_ns'])}; "
                    f"current_expected={(current_entry['cache_size'], current_entry['cache_mtime_ns'])}; "
                    f"metadata_sha256={hashlib.sha256(current_metadata.read_bytes()).hexdigest()}; "
                    f"module={__file__}; numeric_cache_dir={self.numeric_cache_dir}; "
                    f"expected_types={(type(entry['cache_size']).__name__, type(entry['cache_mtime_ns']).__name__)}; "
                    f"pid={os.getpid()}; host={socket.gethostname()}"
                )
        if path not in self._metadata:
            metadata = pq.read_metadata(path)
            ends = np.cumsum(
                [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
            )
            self._metadata[path] = metadata, ends
            if len(self._metadata) > self.max_files:
                self._metadata.popitem(last=False)
        self._metadata.move_to_end(path)
        metadata, ends = self._metadata[path]
        start, stop = row["row_offset"], row["row_offset"] + row["frames"]
        if not 0 <= start < stop <= metadata.num_rows:
            raise ValueError(
                f"Expected a nonempty episode within {metadata.num_rows} rows; "
                f"found [{start}, {stop}) in {path}"
            )
        first = int(np.searchsorted(ends, start, side="right"))
        last = int(np.searchsorted(ends, stop - 1, side="right"))
        parts = {name: [] for name in columns}
        parquet = None
        try:
            for group in range(first, last + 1):
                key = path, group
                if key not in self._groups:
                    self._groups[key] = {}
                    if len(self._groups) > self.max_files:
                        self._groups.popitem(last=False)
                missing = [name for name in columns if name not in self._groups[key]]
                if missing:
                    if parquet is None:
                        parquet = pq.ParquetFile(path, metadata=metadata)
                    table = parquet.read_row_group(
                        group, columns=missing, use_threads=False
                    )
                    for name in missing:
                        array = table[name].combine_chunks()
                        if pa.types.is_fixed_size_list(array.type) or pa.types.is_list(
                            array.type
                        ):
                            self._groups[key][name] = (
                                array.flatten()
                                .to_numpy(zero_copy_only=False)
                                .reshape(len(array), -1)
                            )
                        else:
                            self._groups[key][name] = array.to_numpy(
                                zero_copy_only=False
                            )
                self._groups.move_to_end(key)
                offset = int(ends[group - 1]) if group else 0
                lo = max(start - offset, 0)
                hi = min(stop, int(ends[group])) - offset
                for name in columns:
                    parts[name].append(self._groups[key][name][lo:hi])
        finally:
            if parquet is not None:
                parquet.close()
        return {
            name: values[0] if len(values) == 1 else np.concatenate(values, axis=0)
            for name, values in parts.items()
        }
