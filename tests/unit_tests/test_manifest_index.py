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

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rlinf.data.datasets.openpi.manifest_index import (
    ManifestIndex,
    build_manifest_indexes,
)


def _make_manifest(root: Path) -> Path:
    row = {
        "schema_id": "demo",
        "source_group_id": "g0",
        "fps": 15.0,
        "anchor_indices": [0, 1],
    }
    files = {
        "train.jsonl": json.dumps(row) + "\n",
        "val.jsonl": "",
        "test.jsonl": "",
    }
    digests = {}
    for name, text in files.items():
        path = root / name
        path.write_text(text)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "contract.json").write_text(json.dumps({"files": digests}))
    build_manifest_indexes(root)
    return root / "train.index"


def test_manifest_index_loads_clean(tmp_path: Path) -> None:
    index_dir = _make_manifest(tmp_path)
    mi = ManifestIndex(index_dir)
    assert len(mi) == 1
    assert mi[0]["anchor_indices"].tolist() == [0, 1]


def test_manifest_index_recovers_from_stale_stat_via_fstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = _make_manifest(tmp_path)
    target = tmp_path / "train.jsonl"
    real_stat = Path.stat

    def stale_stat(self: Path, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == target:
            return SimpleNamespace(
                st_size=st.st_size, st_mtime_ns=st.st_mtime_ns - 2_000_000_000
            )
        return st

    monkeypatch.setattr(Path, "stat", stale_stat)
    mi = ManifestIndex(index_dir)
    assert len(mi) == 1


def test_manifest_index_rejects_modified_manifest(tmp_path: Path) -> None:
    index_dir = _make_manifest(tmp_path)
    target = tmp_path / "train.jsonl"
    target.write_text(target.read_text() + " ")
    with pytest.raises(ValueError, match="Prepared manifest changed: train.jsonl"):
        ManifestIndex(index_dir)
