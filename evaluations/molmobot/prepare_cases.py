# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Prepare verified MolmoBot evaluation cases from frozen source assets."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from omegaconf import OmegaConf

from rlinf.envs.sim.molmobot.manifest import (
    calibrated_camera,
    verify_camera_calibration,
)


def read_json(path: Path) -> dict:
    """Read a case, evaluation configuration, or calibration record."""
    return json.loads(path.read_bytes())


def write_json(path: Path, data: dict) -> None:
    """Publish generated configuration to the run directory."""
    path.write_text(json.dumps(data, indent=2) + "\n")


def relocate_case(case: dict, source: Path) -> None:
    """Resolve RLinf artifact paths before moving a case manifest."""
    for key in ("scene_path", "model_path"):
        case[key] = str((source / case[key]).resolve())
    case["robot"]["robot_dir"] = str((source / case["robot"]["robot_dir"]).resolve())
    reset = case["reset"]
    for key in ("state_path", "controllers_path", "last_command_path", "rng_path"):
        reset[key] = str((source / reset[key]).resolve())
    reset["files_sha256"] = {
        str((source / name).resolve()): digest
        for name, digest in reset["files_sha256"].items()
    }


def prepare(args: argparse.Namespace) -> None:
    """Generate a run config and attach authoritative calibration to each case."""
    source = args.source_config.resolve()
    source_config = read_json(source)
    output = args.run_dir.resolve()
    camera_names = {"primary": args.primary_camera, "wrist": "wrist_camera_zed_mini"}
    evaluation = source_config["evaluation"]
    if evaluation["profile"] != "canonical" or evaluation.get("component_mode"):
        raise ValueError("Pickup evaluation requires a canonical native OpenPi checkpoint")
    seeds = evaluation["seeds"]
    case_seeds = evaluation.get("case_seeds") or {}
    source_cluster = source_config["cluster"]
    placement = args.placement or source_cluster["component_placement"]["rollout"]
    checkpoint = args.checkpoint or source.parent / evaluation["checkpoint_path"]
    geometry = source.parent / evaluation["gripper_geometry_path"]
    episode_steps = evaluation["max_native_steps"]
    destinations = {}
    for value in evaluation["case_manifests"]:
        path = (source.parent / value).resolve()
        case = read_json(path)
        case_id, house = case["case_id"], str(case["house_id"])
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case_id)
            or not house.isdecimal()
        ):
            raise ValueError(f"Invalid case or house identifier in {path}")
        if case_id in destinations:
            raise ValueError(f"Duplicate case: {case_id}")
        calibration = (
            args.frozen_root / f"house_{house}" / "FROZEN_CONFIG_METADATA.json"
        ).resolve()
        relocate_case(case, path.parent)
        pose_path = calibration.with_name("INITIAL_STATE.npz")
        case["camera"].update(calibrated_camera(calibration, pose_path, camera_names))
        case["camera_calibration"] = {
            "path": str(calibration),
            "sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
            "pose_sha256": hashlib.sha256(pose_path.read_bytes()).hexdigest(),
            "cameras": camera_names,
        }
        destinations[case_id] = case

    if not destinations:
        raise ValueError("No case manifests were selected")
    output.mkdir(parents=True)
    (output / "cases").mkdir()
    manifests = []
    for case_id, case in destinations.items():
        path = output / "cases" / f"{case_id}.json"
        write_json(path, case)
        manifests.append(str(path))
    overrides = {
        "cluster": {
            "num_nodes": source_cluster["num_nodes"],
            "component_placement": {"env": placement, "rollout": placement},
        },
        "runner": {"logger": {"log_path": str(output / "output")}},
        "env": {
            "eval": {
                "case_manifests": manifests,
                "seeds": seeds,
                "case_seeds": case_seeds,
                "total_num_envs": sum(
                    len(case_seeds.get(case_id, seeds)) for case_id in destinations
                ),
                "max_episode_steps": episode_steps,
                "max_steps_per_rollout_epoch": ((episode_steps + 14) // 15) * 15,
                "strict_lift_m": evaluation["strict_lift_m"],
                "strict_hold_s": evaluation["strict_hold_s"],
            },
        },
        "rollout": {
            "model": {
                "model_path": str(checkpoint.resolve()),
                "num_steps": evaluation["num_steps"],
                "openpi": {"gripper_geometry_path": str(geometry.resolve())},
            },
        },
    }
    template = OmegaConf.load(Path(__file__).with_name("molmobot_eval.yaml"))
    config = OmegaConf.to_container(OmegaConf.merge(template, overrides), resolve=False)
    write_json(output / "config.yaml", config)
    verify(output)


def verify(run_dir: Path) -> None:
    """Match the saved projection to its frozen source before evaluation."""
    run_dir = run_dir.resolve()
    config = read_json(run_dir / "config.yaml")
    if Path(config["runner"]["logger"]["log_path"]).resolve() != run_dir / "output":
        raise ValueError("Evaluation results must be written to RUN_DIR/output")
    manifests = config["env"]["eval"]["case_manifests"]
    if not manifests or len(set(manifests)) != len(manifests):
        raise ValueError("Expected a nonempty list of distinct case manifests")
    for value in manifests:
        path = Path(value).resolve()
        if path.parent != run_dir / "cases":
            raise ValueError(
                f"Expected a prepared case in {run_dir / 'cases'}, got {path}"
            )
        case = read_json(path)
        verify_camera_calibration(path, case)


def main() -> None:
    """Prepare or verify a MolmoBot run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--source-config", type=Path, required=True)
    create.add_argument("--frozen-root", type=Path, required=True)
    create.add_argument("--primary-camera", required=True)
    create.add_argument("--placement")
    create.add_argument("--checkpoint", type=Path)
    create.add_argument("run_dir", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        verify(args.run_dir)


if __name__ == "__main__":
    main()
