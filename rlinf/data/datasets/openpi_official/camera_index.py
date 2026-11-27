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

"""Read-only Molmo camera offsets from the source episode metadata."""

import json
from pathlib import Path

import numpy as np

MOLMO_EXTERNAL_FEATURES = (
    "observation.images.randomized_gopro_analogue_1",
    "observation.images.randomized_zed2_analogue_1",
    "observation.images.randomized_zed2_analogue_2",
)
_VIDEO_DTYPE = np.dtype([("chunk", "<i4"), ("file", "<i4"), ("timestamp", "<f8")])


def prepare_molmo_camera_index(source_root: str | Path, output_dir: str | Path) -> dict:
    """Build one compact mmap index before workers start; source files are unchanged."""
    import pyarrow.parquet as pq

    source = Path(source_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    info = json.loads((source / "meta/info.json").read_text())
    for feature in MOLMO_EXTERNAL_FEATURES:
        if info["features"].get(feature, {}).get("dtype") != "video":
            raise ValueError(f"Missing Molmo random external video feature: {feature}")
    count = int(info["total_episodes"])
    pending = output / ".videos.pending.npy"
    records = np.lib.format.open_memmap(
        pending, mode="w+", dtype=_VIDEO_DTYPE, shape=(count, 3)
    )
    seen = np.zeros(count, dtype=bool)
    columns = ["episode_index"] + [
        f"videos/{feature}/{field}"
        for feature in MOLMO_EXTERNAL_FEATURES
        for field in ("chunk_index", "file_index", "from_timestamp")
    ]
    for path in sorted((source / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path, columns=columns)
        episodes = table["episode_index"].to_numpy().astype(np.int64)
        if (
            (episodes < 0).any()
            or (episodes >= count).any()
            or len(np.unique(episodes)) != len(episodes)
            or seen[episodes].any()
        ):
            raise ValueError(f"Expected unique in-range episode metadata: {path}")
        seen[episodes] = True
        for camera, feature in enumerate(MOLMO_EXTERNAL_FEATURES):
            for target, field in (
                ("chunk", "chunk_index"),
                ("file", "file_index"),
                ("timestamp", "from_timestamp"),
            ):
                records[target][episodes, camera] = table[
                    f"videos/{feature}/{field}"
                ].to_numpy()
    if (
        not seen.all()
        or (records["chunk"] < 0).any()
        or (records["file"] < 0).any()
        or not np.isfinite(records["timestamp"]).all()
        or (records["timestamp"] < 0).any()
    ):
        raise ValueError("Expected complete finite Molmo camera metadata")
    records.flush()
    del records
    pending.replace(output / "videos.npy")
    metadata = {
        "version": 1,
        "dataset": source.name,
        "episodes": count,
        "features": list(MOLMO_EXTERNAL_FEATURES),
        "video_path": info["video_path"],
    }
    pending_metadata = output / ".metadata.pending.json"
    pending_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    pending_metadata.replace(output / "metadata.json")
    return metadata


class MolmoCameraIndex:
    """Resolve each view's own file and clock without scanning parquet in workers."""

    def __init__(self, path: str | Path) -> None:
        root = Path(path)
        self.metadata = json.loads((root / "metadata.json").read_text())
        if self.metadata["features"] != list(MOLMO_EXTERNAL_FEATURES):
            raise ValueError("Expected the three native Molmo random external cameras")
        self.records = np.load(root / "videos.npy", mmap_mode="r")
        if self.records.shape != (self.metadata["episodes"], 3):
            raise ValueError("Molmo camera index shape differs from metadata")

    def video(self, source_root: Path, episode: int, camera: int) -> dict:
        """Return the exact source video reference for one camera and episode."""
        if source_root.name != self.metadata["dataset"]:
            raise ValueError("Molmo camera index belongs to a different dataset")
        record = self.records[episode, camera]
        feature = self.metadata["features"][camera]
        return {
            "path": str(
                source_root
                / self.metadata["video_path"].format(
                    video_key=feature,
                    chunk_index=int(record["chunk"]),
                    file_index=int(record["file"]),
                )
            ),
            "from_timestamp": float(record["timestamp"]),
            "feature": feature,
            "role": "external",
        }
