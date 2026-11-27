# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Estimate a wrist camera's hand-eye transform from stationary RGB-D frames."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def scene_features(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract RGB features with usable depth below the wrist assembly."""
    rgb, depth = frame["rgb"], frame["depth_m"]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = np.uint8(np.isfinite(depth) & (depth > 0.15) & (depth < 1.5)) * 255
    mask[: gray.shape[0] // 3] = 0
    keypoints, descriptors = cv2.ORB_create(nfeatures=2500).detectAndCompute(gray, mask)
    if descriptors is None:
        return np.empty((0, 3)), np.empty((0, 32), dtype=np.uint8)
    uv = np.array([keypoint.pt for keypoint in keypoints])
    u, v = np.rint(uv).astype(int).T
    z = depth[v, u]
    fx, fy, cx, cy = frame["intrinsics"]
    xyz = np.column_stack(((uv[:, 0] - cx) * z / fx, (uv[:, 1] - cy) * z / fy, z))
    valid = mask[v, u] != 0
    return xyz[valid], descriptors[valid]


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a proper rigid transform from source to destination 3D points."""
    src_center = src.mean(axis=-2)
    dst_center = dst.mean(axis=-2)
    src_local = src - src_center[..., None, :]
    dst_local = dst - dst_center[..., None, :]
    u, _, vt = np.linalg.svd(np.swapaxes(src_local, -1, -2) @ dst_local)
    sign = np.linalg.det(u @ vt)
    u[..., :, -1] *= sign[..., None]
    rotation = np.swapaxes(u @ vt, -1, -2)
    translation = dst_center - (rotation @ src_center[..., None])[..., 0]
    return rotation, translation


def camera_motion(left: tuple, right: tuple) -> tuple[np.ndarray, int, float] | None:
    """Fit camera left-to-right motion using depth-backed ORB correspondences."""
    left_xyz, left_desc = left
    right_xyz, right_desc = right
    if min(len(left_desc), len(right_desc)) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(
        left_desc, right_desc
    )
    good = [match for match in matches if match.distance <= 54]
    if len(good) < 20:
        return None
    src = left_xyz[[match.queryIdx for match in good]]
    dst = right_xyz[[match.trainIdx for match in good]]
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(src), size=(512, 3))
    rot, trans = rigid_fit(src[picks], dst[picks])
    projected = src @ np.swapaxes(rot, -1, -2) + trans[:, None, :]
    inliers = np.linalg.norm(projected - dst, axis=-1) < 0.012
    best = inliers[np.argmax(inliers.sum(axis=1))]
    count = int(best.sum())
    if count < 20 or count < 0.25 * len(src):
        return None
    if np.linalg.svd(src[best] - src[best].mean(axis=0), compute_uv=False)[1] < 0.03:
        return None
    rot, trans = rigid_fit(src[best], dst[best])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rot, trans
    residual = np.linalg.norm(src[best] @ rot.T + trans - dst[best], axis=-1)
    return transform, count, float(np.median(residual))


def motion_residual(
    hand: np.ndarray, camera: np.ndarray, extrinsic: np.ndarray
) -> np.ndarray:
    """Return the rotation and translation discrepancies in AX = XB."""
    left, right = hand @ extrinsic, extrinsic @ camera
    rotation = Rotation.from_matrix(
        np.swapaxes(right[:, :3, :3], 1, 2) @ left[:, :3, :3]
    ).as_rotvec()
    translation = left[:, :3, 3] - right[:, :3, 3]
    return np.concatenate((rotation, translation), axis=1)


def solve_extrinsic(hand: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """Solve hand-eye calibration and refine rotation and translation together."""
    a_rot = Rotation.from_matrix(hand[:, :3, :3]).as_rotvec()
    b_rot = Rotation.from_matrix(camera[:, :3, :3]).as_rotvec()
    rotation = Rotation.align_vectors(a_rot, b_rot)[0]
    matrix = (hand[:, :3, :3] - np.eye(3)).reshape(-1, 3)
    if np.linalg.svd(matrix, compute_uv=False)[-1] < 0.12:
        raise ValueError("Need wrist rotations about more than one axis")
    target = (rotation.apply(camera[:, :3, 3]) - hand[:, :3, 3]).reshape(-1)
    translation = np.linalg.lstsq(matrix, target, rcond=None)[0]

    def transform(params: np.ndarray) -> np.ndarray:
        value = np.eye(4)
        value[:3, :3] = Rotation.from_rotvec(params[:3]).as_matrix()
        value[:3, 3] = params[3:]
        return value

    def loss(params: np.ndarray) -> np.ndarray:
        residual = motion_residual(hand, camera, transform(params))
        residual[:, :3] /= 0.035
        residual[:, 3:] /= 0.009
        return residual.ravel()

    result = least_squares(
        loss, np.r_[rotation.as_rotvec(), translation], loss="soft_l1", max_nfev=200
    )
    return transform(result.x)


def main() -> None:
    """Estimate the transform and report residuals on held-out robot poses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    args = parser.parse_args()
    paths = sorted(args.capture_dir.glob("frame_*.npz"))
    if len(paths) < 8:
        raise SystemExit("Need at least eight stationary RGB-D poses")
    poses, features = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            poses.append(frame["base_T_control"])
            features.append(scene_features(frame))
    held_out = set(range(3, len(paths), 4))
    train, validation, evidence = [], [], []
    for i, j in combinations(range(len(paths)), 2):
        hand = np.linalg.solve(poses[j], poses[i])
        angle = Rotation.from_matrix(hand[:3, :3]).magnitude()
        if angle < np.deg2rad(4) and np.linalg.norm(hand[:3, 3]) < 0.025:
            continue
        match = camera_motion(features[i], features[j])
        if match is None:
            continue
        camera, count, error = match
        camera_angle = Rotation.from_matrix(camera[:3, :3]).magnitude()
        if abs(camera_angle - angle) > np.deg2rad(5):
            continue
        hold = i in held_out or j in held_out
        (validation if hold else train).append((hand, camera))
        evidence.append(
            {"pair": [i, j], "held_out": hold, "inliers": count, "depth_fit_m": error}
        )
    if len(train) < 6 or len(validation) < 3:
        raise SystemExit(
            f"Too few reliable RGB-D motion pairs: {len(train)} fit, "
            f"{len(validation)} held out. Keep textured static objects in view while tilting."
        )
    train_hand, train_camera = (np.stack(items) for items in zip(*train, strict=True))
    valid_hand, valid_camera = (
        np.stack(items) for items in zip(*validation, strict=True)
    )
    extrinsic = solve_extrinsic(train_hand, train_camera)
    errors = motion_residual(valid_hand, valid_camera, extrinsic)
    angle_deg = np.degrees(np.linalg.norm(errors[:, :3], axis=1))
    translation_mm = 1000 * np.linalg.norm(errors[:, 3:], axis=1)
    result = {
        "control_T_camera_opencv": extrinsic.tolist(),
        "poses": [path.name for path in paths],
        "pairs": evidence,
        "held_out_rotation_deg": np.round(angle_deg, 3).tolist(),
        "held_out_translation_mm": np.round(translation_mm, 3).tolist(),
    }
    output = args.capture_dir / "extrinsic_candidate.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{len(train)} fit, {len(validation)} held-out motions. "
        f"Held-out median error: {np.median(angle_deg):.2f} deg, "
        f"{np.median(translation_mm):.1f} mm. Candidate: {output}"
    )


if __name__ == "__main__":
    main()
