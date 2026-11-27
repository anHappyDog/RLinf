# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Extract split-by-house native numeric supervision from cached MolmoBot Pick."""

import argparse
import hashlib
import json
import logging
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

LOGGER = logging.getLogger(__name__)
MIN_FRAMES = 8
MAX_PER_HOUSE = 16
EXCLUDED_HOUSES = {390, 2307}


def decode_row(value: np.ndarray) -> dict:
    """Decode zero-padded native JSON action/observation bytes."""
    return json.loads(value.tobytes().rstrip(b"\0"))


def episode(group: h5py.Group) -> tuple | None:
    """Return aligned frames and measured TCP at the last successful close entry."""
    scene = json.loads(group["obs_scene"][()])
    success = group["success"][:].reshape(-1)
    if scene["task_type"] != "pick" or scene["policy_dt_ms"] != 66.0:
        return None
    if len(success) < MIN_FRAMES + 2 or not success[-1]:
        return None
    phase = group["obs/extra/policy_phase"][:].reshape(-1)
    code = scene["policy_phases"]["gripper-close"]
    n = len(success) - 2
    # Success may turn false during a failed attempt. Use the final success streak.
    failures = np.flatnonzero(~success)
    stable_success = int(failures[-1]) + 1 if len(failures) else 0
    close_entry = np.flatnonzero((phase == code) & np.r_[True, phase[1:] != phase[:-1]])
    close_entry = close_entry[(close_entry < stable_success) & (close_entry < n)]
    if not len(close_entry):
        return None
    grasp_index = int(close_entry[-1])

    commands = group["actions/commanded_action"][:]
    if len(commands) != len(success) or decode_row(commands[0]) != {}:
        return None
    action = np.asarray(
        [d["arm"] + d["gripper"] for d in map(decode_row, commands[1:-1])],
        dtype=np.float32,
    )
    state = np.asarray(
        [d["arm"] + d["gripper"] for d in map(decode_row, group["obs/agent/qpos"][:n])],
        dtype=np.float32,
    )
    tcp_base = group["obs/extra/tcp_pose"][:n].astype(np.float32)
    if action.shape != (n, 8) or state.shape != (n, 9) or tcp_base.shape != (n, 7):
        return None
    if not all(np.isfinite(arr).all() for arr in (action, state, tcp_base)):
        return None
    if not np.all((action[:, 7] >= 0) & (action[:, 7] <= 255)):
        return None
    if not np.allclose(np.linalg.norm(tcp_base[:, 3:], axis=1), 1, atol=0.001):
        return None
    action[:, 7] /= 255.0
    return state, tcp_base, action, grasp_index, scene["task_description"]


def package(directory: Path) -> list[tuple]:
    """Read a bounded number of distinct episodes per cached house."""
    results = []
    for house_dir in sorted(directory.glob("house_*")):
        house = int(house_dir.name.removeprefix("house_"))
        if house in EXCLUDED_HOUSES:
            continue
        for path in sorted(house_dir.glob("trajectories_batch_*.h5")):
            try:
                with h5py.File(path, "r") as source:
                    for index in np.flatnonzero(source["valid_traj_mask"][:]):
                        key = f"traj_{index}"
                        sample = episode(source[key])
                        if sample is not None:
                            results.append((house, path, key, sample))
                        if len(results) == MAX_PER_HOUSE:
                            return results
            except (KeyError, OSError, ValueError, TypeError) as error:
                LOGGER.warning(
                    "Skipping unreadable package member %s (%s)", path, error
                )
    return results


def house_split(house: int) -> str:
    """Keep every episode derived from the same house in one split."""
    digest = hashlib.sha256(f"molmo-small-20261121:{house}".encode()).digest()
    return "val" if digest[0] < 32 else "train"


def write_split(output: Path, rows: list[tuple]) -> dict:
    """Store contiguous float32 observations/commands and episode boundaries."""
    qpos, tcp, actions, indices, tasks = zip(*(row[3] for row in rows), strict=True)
    offsets = np.r_[0, np.cumsum([len(x) for x in qpos])].astype(np.int64)
    temporary = output.with_suffix(".partial.npz")
    np.savez(
        temporary,
        qpos9=np.concatenate(qpos),
        tcp_base=np.concatenate(tcp),
        actions=np.concatenate(actions),
        offsets=offsets,
        grasp_index=np.asarray(indices, dtype=np.int64),
    )
    temporary.replace(output)
    return {
        "episodes": len(rows),
        "houses": len({row[0] for row in rows}),
        "frames": int(offsets[-1]),
        "source": [
            {
                "house": house,
                "h5": str(path),
                "source_id": f"{path.parent.name}/{path.stem}/{key}",
                "task": task,
                "frames": len(sample[0]),
                "grasp_index": int(sample[3]),
            }
            for (house, path, key, sample), task in zip(rows, tasks, strict=True)
        ],
    }


def main() -> None:
    """Select source-valid terminal successes and publish an aligned native dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=3600)
    parser.add_argument("--val", type=int, default=496)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    packages = sorted(
        path
        for path in args.cache.iterdir()
        if len(path.name) == 64 and not path.suffix
    )
    random.Random(21).shuffle(packages)
    limits = {"train": args.train, "val": args.val}
    rows = {name: [] for name in limits}
    seen = set()
    per_house: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i in range(0, len(packages), args.workers * 2):
            for samples in executor.map(package, packages[i : i + args.workers * 2]):
                for item in samples:
                    house, path, key, _ = item
                    split = house_split(house)
                    lineage = (house, path.name, key)
                    if (
                        lineage in seen
                        or len(rows[split]) >= limits[split]
                        or per_house[house] >= MAX_PER_HOUSE
                    ):
                        continue
                    seen.add(lineage)
                    per_house[house] += 1
                    rows[split].append(item)
            LOGGER.info(
                "Checked %d packages, %s",
                i + args.workers * 2,
                {s: len(v) for s, v in rows.items()},
            )
            if all(len(rows[name]) == limit for name, limit in limits.items()):
                break
    if any(len(rows[name]) != limit for name, limit in limits.items()):
        raise ValueError(
            f"Could not fill requested dataset: { {s: len(v) for s, v in rows.items()} }"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_root": str(args.cache),
        "excluded_house_ids": sorted(EXCLUDED_HOUSES),
        "max_episodes_per_house": MAX_PER_HOUSE,
        "native_period_seconds": 0.066,
        "alignment": "observation[i] -> commanded_action[i+1], drop initial dummy and final done command",
        "qpos9": "FR3 arm radians x7 + Robotiq driver radians x2",
        "tcp_base": "measured TCP xyz in meters and quaternion wxyz in robot base frame",
        "action": "absolute arm target radians x7 and gripper closedness [0,1]",
        "grasp_index": "episode-local observation index at last gripper-close phase entry before final continuous success",
        "splits": {
            name: write_split(args.output / f"{name}.npz", values)
            for name, values in rows.items()
        },
    }
    temporary = args.output / "METADATA.partial.json"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(args.output / "METADATA.json")
    LOGGER.info("Prepared %d trajectories across %d houses", len(seen), len(per_house))


if __name__ == "__main__":
    main()
