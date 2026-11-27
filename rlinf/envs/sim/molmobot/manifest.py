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

"""Portable native-case manifests and migration of frozen evaluation fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def resolve_path(root: Path, value: str) -> Path:
    """Resolve an artifact path relative to its case manifest."""
    return (root / value).resolve()


def file_digest(path: Path) -> str:
    """Compute a file SHA256 without loading the complete file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(values: dict[str, np.ndarray]) -> str:
    """Hash the names, dtypes, shapes and values of a numeric reset component."""
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def calibrated_camera(
    path: Path, pose_path: Path, camera_names: dict[str, str]
) -> dict:
    """Get vertical angles and the primary pose from the frozen source camera."""
    config = json.loads(path.read_bytes())["state"]["__dict__"]["camera_config"]
    cameras = (
        item["state"]["__dict__"] for item in config["state"]["__dict__"]["cameras"]
    )
    angles = {camera["name"]: camera["fov"] for camera in cameras}
    with np.load(pose_path) as data:
        pose = data[f"camera__{camera_names['primary']}__cam2world_gl"].copy()
    pose[:3, :3] *= (1, -1, -1)
    return {
        **{f"{slot}_fovy": float(angles[name]) for slot, name in camera_names.items()},
        "primary_cam2world_gl": pose.tolist(),
    }


def verify_camera_calibration(path: Path, case: dict) -> None:
    """Check a prepared manifest against its frozen camera source."""
    witness = case["camera_calibration"]
    calibration = Path(witness["path"])
    if hashlib.sha256(calibration.read_bytes()).hexdigest() != witness["sha256"]:
        raise ValueError(f"Frozen calibration changed: {calibration}")
    pose_path = calibration.with_name("INITIAL_STATE.npz")
    if hashlib.sha256(pose_path.read_bytes()).hexdigest() != witness["pose_sha256"]:
        raise ValueError(f"Frozen camera pose changed: {pose_path}")
    expected = calibrated_camera(calibration, pose_path, witness["cameras"])
    camera = case["camera"]
    if any(camera[key] != value for key, value in expected.items()):
        raise ValueError(f"{path}: camera differs from frozen calibration")


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a native pickup fixture and verify its small reset artifacts.

    The episode checks the loaded model's numeric identity, avoiding a second
    full binary-model read in every environment subprocess.
    """
    path = Path(path).resolve()
    case = json.loads(path.read_text())
    if case["version"] != 1:
        raise ValueError(
            f"Expected MolmoBot manifest version1, found {case['version']}"
        )
    reset = case["reset"]
    model_path = resolve_path(path.parent, case["model_path"])
    for value, expected in reset["files_sha256"].items():
        artifact = resolve_path(path.parent, value)
        if artifact != model_path and file_digest(artifact) != expected:
            raise ValueError(f"Frozen reset artifact SHA256 differs: {artifact}")
    with np.load(resolve_path(path.parent, reset["state_path"])) as state:
        integration_hash = hashlib.sha256(state["integration"].tobytes()).hexdigest()
    components = {
        "model_numeric_sha256": reset["model_numeric_sha256"],
        "integration_sha256": integration_hash,
        "controllers_sha256": file_digest(
            resolve_path(path.parent, reset["controllers_path"])
        ),
        "robot_last_command_sha256": file_digest(
            resolve_path(path.parent, reset["last_command_path"])
        ),
        "python_numpy_rng_sha256": file_digest(
            resolve_path(path.parent, reset["rng_path"])
        ),
    }
    identity = hashlib.sha256(
        json.dumps(components, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if identity != reset["initial_state_sha256"]:
        raise ValueError(
            "Frozen reset components differ from the declared initial-state identity"
        )
    return case


def _without_types(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_types(item) for key, item in value.items() if key != "_type"
        }
    if isinstance(value, list):
        return [_without_types(item) for item in value]
    return value


def build_case_manifest(
    plan_path: str | Path,
    camera_contract_path: str | Path,
    output_path: str | Path,
    *,
    case_index: int = 0,
    robot_dir: str | Path | None = None,
    scene_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert an existing frozen PLAN and camera contract into one portable case.

    This migration reads trusted local evaluation artifacts; it does not execute
    legacy helper modules or construct a planner.
    """
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    camera = json.loads(Path(camera_contract_path).read_text())
    spec = plan["closed_loop_cases"][case_index]
    episode_path = resolve_path(plan_path.parent, spec["episode_json"])
    episode = json.loads(episode_path.read_text())
    if not episode["evaluation_eligible"]:
        raise ValueError("The selected frozen episode is not evaluation eligible")
    for name, expected in spec["files_sha256"].items():
        artifact = resolve_path(plan_path.parent, name)
        if file_digest(artifact) != expected:
            raise ValueError(f"Legacy frozen artifact SHA256 differs: {artifact}")
    source_path = Path(camera["external_camera"]["source_metadata_path"])
    if file_digest(source_path) != camera["external_camera"]["source_metadata_sha256"]:
        raise ValueError("Frozen source camera metadata SHA256 differs")
    source = json.loads(source_path.read_text())["config"]
    reset_path = resolve_path(episode_path.parent, episode["reset_manifest"])
    saved = json.loads(reset_path.read_text())
    if saved["initial_state_sha256"] != spec["initial_state_sha256"]:
        raise ValueError("Legacy PLAN and complete reset identity differ")
    native_assets = (
        resolve_path(plan_path.parent, plan["geometry_helper"]).parent.parent / "assets"
    )
    if robot_dir is None:
        robot_dir = native_assets / "robots/franka_droid"
    if scene_path is None:
        scene_path = native_assets / "scenes" / (episode["scene_id"] + ".xml")
    output_path = Path(output_path).resolve()

    def relative(path: str | Path) -> str:
        return os.path.relpath(Path(path).resolve(), output_path.parent)

    robot = _without_types(source["robot_config"])
    for key in ("robot_cls", "robot_factory", "robot_view_factory"):
        robot.pop(key, None)
    robot.update(robot_dir=relative(robot_dir), init_qpos_noise_range=None)
    robot["action_noise_config"]["enabled"] = False
    task = _without_types(source["task_config"])
    for key in ("task_cls", "referral_expressions_priority"):
        task.pop(key, None)
    declared = episode["declared_case"]
    target = declared["target_body_name"]
    task.update(
        pickup_obj_name=target,
        pickup_obj_start_pose=declared["target_start_pose_xyz_wxyz"],
        pickup_obj_goal_pose=declared["target_goal_pose_xyz_wxyz"],
        referral_expressions={"pickup_obj_name": declared["referral_expression"]},
        tracked_object_names=[],
        use_sensors=True,
    )
    task["object_poses"][target] = declared["target_start_pose_xyz_wxyz"]
    artifacts = {
        "state_path": resolve_path(episode_path.parent, episode["reset_state_file"]),
        "controllers_path": reset_path.parent / "controllers.json",
        "last_command_path": reset_path.parent / "robot_last_command.json",
        "rng_path": reset_path.parent / "rng.pkl",
    }
    model_path = resolve_path(episode_path.parent, episode["reset_model_file"])
    wrist_fovy = next(
        value["fov"]
        for value in source["camera_config"]["cameras"]
        if value["name"] == "wrist_camera_zed_mini"
    )
    manifest = {
        "version": 1,
        "case_id": episode["episode_id"],
        "house_id": episode["house_id"],
        "task_description": episode["task"],
        "split": episode["assigned_split"],
        "scene_path": relative(scene_path),
        "model_path": relative(model_path),
        "robot": robot,
        "task": task,
        "simulation": {
            "policy_dt_ms": plan["resources"]["native_dt_s"] * 1000,
            "ctrl_dt_ms": 2,
            "sim_dt_ms": 2,
        },
        "reset": {
            **{key: relative(value) for key, value in artifacts.items()},
            "initial_state_sha256": saved["initial_state_sha256"],
            "model_numeric_sha256": saved["identity_components"][
                "model_numeric_sha256"
            ],
            "files_sha256": {
                **{relative(value): file_digest(value) for value in artifacts.values()},
                relative(model_path): episode["reset_model_sha256"],
            },
        },
        "camera": {
            "width": camera["viewport_wh"][0],
            "height": camera["viewport_wh"][1],
            "primary_name": "native_primary",
            "wrist_name": "native_wrist",
            "primary_fovy": camera["native_fovy_degrees"],
            "wrist_fovy": wrist_fovy,
            "primary_cam2world_gl": camera[
                "source_cam2world_gl_after_native_basis_conversion"
            ],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n")
    load_manifest(output_path)
    return manifest


def main() -> None:
    """Migrate an existing frozen evaluation case without copying its large assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--camera-contract", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--robot-dir")
    parser.add_argument("--scene")
    args = parser.parse_args()
    build_case_manifest(
        args.plan,
        args.camera_contract,
        args.output,
        case_index=args.case_index,
        robot_dir=args.robot_dir,
        scene_path=args.scene,
    )


if __name__ == "__main__":
    main()
