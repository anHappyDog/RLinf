# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Capture stationary FR3 states and aligned wrist RGB-D for hand-eye calibration."""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from rlinf.utils.logging import get_logger


def read_fr3_state(probe: Path, robot_ip: str, urdf: Path) -> dict[str, Any]:
    """Read one FCI snapshot through the existing read-only executable."""
    result = subprocess.run(
        [str(probe), robot_ip, str(urdf)],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode:
        raise RuntimeError(
            f"FCI snapshot from {robot_ip} failed: {result.stderr.strip()}"
        )
    return json.loads(result.stdout)


def is_novel_pose(pose: np.ndarray, accepted_poses: list[np.ndarray]) -> bool:
    """Keep translations of at least 35 mm or rotations of at least 8 degrees."""
    for previous in accepted_poses:
        rotation = previous[:3, :3].T @ pose[:3, :3]
        radians = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
        distance = np.linalg.norm(previous[:3, 3] - pose[:3, 3])
        if distance < 0.035 and radians < np.deg2rad(8):
            return False
    return True


def capture(args: argparse.Namespace) -> None:
    """Save one pair per steady pose while the operator manually moves the FR3."""
    import pyrealsense2 as rs

    logger = get_logger()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob("frame_*.npz")):
        raise FileExistsError(f"Capture frames already exist in {args.output}")
    urdf = args.output / "robot.urdf"
    if not args.state_probe.is_file():
        raise FileNotFoundError(f"Read-only FCI probe missing: {args.state_probe}")
    read_fr3_state(args.state_probe, args.robot_ip, urdf)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        align = rs.align(rs.stream.color)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        for _ in range(20):
            pipeline.wait_for_frames(3000)
        logger.info(
            "Capture ready. Keep the scene fixed. Move the arm by hand, tilt around "
            "both wrist axes, then stop for about one second at each pose."
        )
        deadline = time.monotonic() + args.timeout
        still_since = None
        stationary_q = None
        accepted_poses = []
        while time.monotonic() < deadline and len(accepted_poses) < args.samples:
            state = read_fr3_state(args.state_probe, args.robot_ip, urdf)
            now = time.monotonic()
            joints = np.asarray(state["q"])
            if np.max(np.abs(state["dq"])) > 0.015:
                still_since = None
                continue
            if still_since is None or np.max(np.abs(joints - stationary_q)) > 0.004:
                still_since, stationary_q = now, joints
            # Keep the camera stream current while checking FCI dwell.
            frames = pipeline.wait_for_frames(3000)
            pose = np.asarray(state["O_T_EE"]).reshape(4, 4, order="F")
            if now - still_since < 0.65 or not is_novel_pose(pose, accepted_poses):
                time.sleep(0.10)
                continue

            aligned = align.process(frames)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color or not depth:
                continue
            depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * scale
            if np.count_nonzero(depth_m) < 0.15 * depth_m.size:
                logger.info("Too little depth. Show the tabletop and fixed objects.")
                time.sleep(0.35)
                continue
            after = read_fr3_state(args.state_probe, args.robot_ip, urdf)
            if (
                np.max(np.abs(np.asarray(after["q"]) - joints)) > 0.004
                or np.max(np.abs(after["dq"])) > 0.015
            ):
                still_since = None
                continue
            intr = color.profile.as_video_stream_profile().intrinsics
            path = args.output / f"frame_{len(accepted_poses):03d}.npz"
            np.savez_compressed(
                path,
                rgb=np.asanyarray(color.get_data()),
                depth_m=depth_m,
                intrinsics=np.array([intr.fx, intr.fy, intr.ppx, intr.ppy]),
                base_T_control=pose,
                q=joints,
            )
            accepted_poses.append(pose)
            logger.info("Saved %d/%d %s", len(accepted_poses), args.samples, path.name)
        if len(accepted_poses) < args.samples:
            raise TimeoutError(
                f"Saved {len(accepted_poses)}/{args.samples} poses before timeout "
                f"in {args.output}"
            )
    finally:
        pipeline.stop()


def main() -> None:
    """Parse the destination and physical camera and robot identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--robot-ip", default="172.16.0.3")
    parser.add_argument("--serial", default="233622072915")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--state-probe",
        type=Path,
        default=Path.home() / "daibo/runtime/read_arm_state",
    )
    args = parser.parse_args()
    if args.samples < 2 or args.timeout <= 0:
        parser.error("Expected at least two samples and a positive timeout")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    capture(args)


if __name__ == "__main__":
    main()
