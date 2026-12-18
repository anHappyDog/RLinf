#!/usr/bin/env python3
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

"""Build compact static t=0 1-point cue archive (d18_t0_point_cue.npz) for Pi0.5 SFT."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.data.datasets.openpi_official.image import camera_feature  # noqa: E402
from rlinf.data.datasets.openpi_official.target_cue import (  # noqa: E402
    load_t0_point_cue_table,
    save_t0_point_cue_table,
)

LOGGER = logging.getLogger("build_d18_t0_point_cue")
DEFAULT_PRIMARY_CAMERA = "exterior"
DEFAULT_AUX_CAMERA = "auxiliary_exterior"


def _default_pickup_root() -> Path:
    parents = Path(__file__).resolve().parents
    return parents[3] if len(parents) > 3 else Path.cwd()


def _is_valid_bbox_xyxy(raw: Any) -> bool:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 4:
        return False
    arr = np.asarray(raw, dtype=np.float64)
    return bool(
        np.all(np.isfinite(arr))
        and arr[0] >= 0.0
        and arr[1] >= 0.0
        and arr[2] <= 1.0
        and arr[3] <= 1.0
        and arr[2] > arr[0]
        and arr[3] > arr[1]
    )


def _load_camera_names_by_episode(
    dataset_dir: Path | None,
) -> dict[str, tuple[str, str | None]]:
    """Read exact ``qtarget.py`` camera short names per ``catalog_id`` from manifests."""
    if dataset_dir is None:
        return {}
    mapping: dict[str, tuple[str, str | None]] = {}
    for split_file in ("train.jsonl", "val.jsonl", "test.jsonl"):
        path = dataset_dir / split_file
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row["catalog_id"])
            if cid in mapping:
                continue
            videos = row.get("videos") or {}
            base0 = videos.get("base_0_rgb")
            base1 = videos.get("base_1_rgb")
            p_name = (
                camera_feature(base0).rsplit(".", 1)[-1]
                if isinstance(base0, dict)
                else DEFAULT_PRIMARY_CAMERA
            )
            a_name = (
                camera_feature(base1).rsplit(".", 1)[-1]
                if isinstance(base1, dict)
                else None
            )
            mapping[cid] = (p_name, a_name)
    return mapping


def build_from_bbox_records(
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    dataset_dir: Path | None = None,
    primary_camera: str = DEFAULT_PRIMARY_CAMERA,
    aux_camera: str = DEFAULT_AUX_CAMERA,
) -> dict[str, Any]:
    """Convert episode bbox metadata rows into static t=0 point cue ``.npz``."""
    cam_map = _load_camera_names_by_episode(dataset_dir)
    keys: list[str] = []
    points_xy: list[list[float]] = []
    valid_flags: list[bool] = []
    bboxes: list[list[float]] = []
    seen_cams: set[str] = set()

    for rec in records:
        cid = str(rec["catalog_id"])
        p_cam, a_cam = cam_map.get(cid, (primary_camera, aux_camera))
        entries: list[tuple[str, Any, bool]] = [
            (
                p_cam,
                rec.get("bbox_primary_xyxy"),
                bool(rec.get("valid_bbox_primary", rec.get("valid_bbox", True))),
            )
        ]
        if a_cam is not None and "bbox_aux_xyxy" in rec:
            entries.append(
                (
                    a_cam,
                    rec.get("bbox_aux_xyxy"),
                    bool(rec.get("valid_bbox_aux", rec.get("valid_bbox", True))),
                )
            )
        for cam_name, raw_box, flag in entries:
            seen_cams.add(cam_name)
            keys.append(f"{cid}/{cam_name}")
            ok = bool(flag and _is_valid_bbox_xyxy(raw_box))
            if ok:
                x1, y1, x2, y2 = (float(v) for v in raw_box)
                points_xy.append([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
                bboxes.append([x1, y1, x2, y2])
                valid_flags.append(True)
            else:
                points_xy.append([float("nan"), float("nan")])
                bboxes.append([0.0, 0.0, 0.0, 0.0])
                valid_flags.append(False)

    pts_arr = (
        np.asarray(points_xy, dtype=np.float32)
        if points_xy
        else np.zeros((0, 2), dtype=np.float32)
    )
    val_arr = np.asarray(valid_flags, dtype=np.bool_)
    box_arr = (
        np.asarray(bboxes, dtype=np.float32)
        if bboxes
        else np.zeros((0, 4), dtype=np.float32)
    )
    saved = save_t0_point_cue_table(
        out_path, keys=keys, points_xy=pts_arr, valid=val_arr, bbox_xyxy=box_arr
    )
    valid_count = int(val_arr.sum())
    return {
        "out_path": str(saved.resolve()),
        "total_episodes": len(records),
        "total_entries": len(keys),
        "valid_entries": valid_count,
        "invalid_entries": len(keys) - valid_count,
        "camera_names": sorted(seen_cams),
    }


def build_from_legacy_cue_npz(source_npz: Path, out_path: Path) -> dict[str, Any]:
    """Convert an existing per-frame target cue ``.npz`` into a static t=0 point cue archive."""
    table = load_t0_point_cue_table(source_npz)
    keys = sorted(table.keys())
    points_xy = np.full((len(keys), 2), np.nan, dtype=np.float32)
    valid = np.zeros((len(keys),), dtype=np.bool_)
    cams: set[str] = set()
    for idx, key in enumerate(keys):
        if "/" in key:
            cams.add(key.rsplit("/", 1)[-1])
        pt = table[key]
        if pt is not None:
            points_xy[idx] = [pt[0], pt[1]]
            valid[idx] = True
    saved = save_t0_point_cue_table(
        out_path, keys=keys, points_xy=points_xy, valid=valid
    )
    valid_count = int(valid.sum())
    return {
        "out_path": str(saved.resolve()),
        "total_entries": len(keys),
        "valid_entries": valid_count,
        "invalid_entries": len(keys) - valid_count,
        "camera_names": sorted(cams),
    }


def _read_jsonl(path: Path, limit_episodes: int | None) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[:limit_episodes] if limit_episodes is not None else rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building ``d18_t0_point_cue.npz``."""
    pickup = _default_pickup_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output .npz path (e.g. <dataset_dir>/d18_t0_point_cue.npz).",
    )
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Canonical D18 dataset directory containing train.jsonl & COLLECTION_CONFIG.json.",
    )
    ap.add_argument(
        "--bbox-cache",
        type=Path,
        default=None,
        help="Optional existing episode_meta.jsonl or episode_index.jsonl from extract_d18_moge2_cache.py.",
    )
    ap.add_argument(
        "--source-cue-npz",
        type=Path,
        default=None,
        help="Optional existing legacy target_cue.npz to freeze at t=0.",
    )
    ap.add_argument(
        "--datagen-root",
        type=Path,
        default=pickup / "data-generation" / "datapipeline20261202",
        help="Path to vla_sim_datagen root used when replaying --dataset-dir directly.",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-episodes", type=int, default=None)
    ap.add_argument("--primary-camera", type=str, default=DEFAULT_PRIMARY_CAMERA)
    ap.add_argument("--aux-camera", type=str, default=DEFAULT_AUX_CAMERA)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    if args.source_cue_npz is not None:
        summary = build_from_legacy_cue_npz(args.source_cue_npz, args.out)
    elif args.bbox_cache is not None:
        records = _read_jsonl(args.bbox_cache, args.limit_episodes)
        summary = build_from_bbox_records(
            records,
            args.out,
            dataset_dir=args.dataset_dir,
            primary_camera=args.primary_camera,
            aux_camera=args.aux_camera,
        )
    elif args.dataset_dir is not None:
        from examples.sft.extract_d18_moge2_cache import _replay_dataset_episodes

        records = _replay_dataset_episodes(
            args.dataset_dir,
            datagen_root=args.datagen_root,
            workers=args.workers,
            limit_episodes=args.limit_episodes,
        )
        summary = build_from_bbox_records(
            records,
            args.out,
            dataset_dir=args.dataset_dir,
            primary_camera=args.primary_camera,
            aux_camera=args.aux_camera,
        )
    else:
        raise ValueError(
            "Provide at least one source: --bbox-cache, --source-cue-npz, or --dataset-dir."
        )
    LOGGER.info("Built t=0 point cue archive: %s", json.dumps(summary))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
