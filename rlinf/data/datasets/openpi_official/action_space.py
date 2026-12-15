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

"""FR3 command coordinates relative to the measured chunk anchor."""

import numpy as np

EE_REPRESENTATION = "ee_delta_pose6d"
EE_LOCAL_REPRESENTATION = "ee_local_delta_pose6d"
EE_REPRESENTATIONS = (EE_REPRESENTATION, EE_LOCAL_REPRESENTATION)
FK_FRAME = "fr3_link0 -> gripper/grasp_site"


def action_dimension(representation: str) -> int:
    """Return the unpadded action width of a canonical representation."""
    if representation in ("absolute", "joint_delta"):
        return 8
    if representation in EE_REPRESENTATIONS:
        return 10
    raise ValueError(f"Unsupported canonical action representation: {representation}")


def fr3_link7_and_ee_fk(
    joints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(link7_pos, link7_rot, ee_pos, ee_rot)`` in the native ``fr3_link0`` frame."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.shape[-1] != 7 or not np.isfinite(joints).all():
        raise ValueError(f"Expected finite seven FR3 joints, found {joints.shape}")
    offsets = np.array(
        [
            [0, 0, 0.333],
            [0, 0, 0],
            [0, -0.316, 0],
            [0.0825, 0, 0],
            [-0.0825, 0.384, 0],
            [0, 0, 0],
            [0.088, 0, 0],
        ],
        dtype=np.float64,
    )
    angles = (0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2)
    rotation = np.broadcast_to(np.eye(3), joints.shape[:-1] + (3, 3)).copy()
    position = np.zeros(joints.shape[:-1] + (3,), dtype=np.float64)
    for index, angle in enumerate(angles):
        position += np.einsum("...ij,j->...i", rotation, offsets[index])
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = rotation @ np.array(
            [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
        )
        cosine, sine = np.cos(joints[..., index]), np.sin(joints[..., index])
        moving = np.zeros(joints.shape[:-1] + (3, 3), dtype=np.float64)
        moving[..., 0, 0] = moving[..., 1, 1] = cosine
        moving[..., 0, 1], moving[..., 1, 0] = -sine, sine
        moving[..., 2, 2] = 1
        rotation = rotation @ moving
    link7_pos = position
    link7_rot = rotation
    # The attachment and grasp-site Z rotations cancel in the native XML.
    ee_pos = link7_pos + link7_rot[..., :, 2] * (0.107 + 0.155)
    return link7_pos, link7_rot, ee_pos, link7_rot.copy()


def fr3_fk(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return grasp-site position and rotation in the native fr3_link0 frame."""
    _, _, ee_pos, ee_rot = fr3_link7_and_ee_fk(joints)
    return ee_pos, ee_rot


def rotation_to_6d(rotation: np.ndarray) -> np.ndarray:
    """Concatenate the first two rotation columns, preserving column order."""
    rotation = np.asarray(rotation)
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices, found {rotation.shape}")
    return np.concatenate((rotation[..., :, 0], rotation[..., :, 1]), axis=-1)


def rotation_from_6d(values: np.ndarray) -> np.ndarray:
    """Project two independent columns to SO(3), rejecting degenerate inputs."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected finite rotation6D values with final width six")
    first, second = values[..., :3], values[..., 3:]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= 1e-8):
        raise ValueError("Degenerate rotation6D first column")
    first = first / first_norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= 1e-8):
        raise ValueError("Degenerate rotation6D parallel columns")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def encode_actions(
    state: np.ndarray,
    actions: np.ndarray,
    action_mask: np.ndarray,
    state_mask: np.ndarray,
    representation: str,
    *,
    common_arm_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode physical action8 using one measured state8 for the whole chunk."""
    state, actions = np.asarray(state), np.asarray(actions)
    state_mask = np.asarray(state_mask, dtype=bool)
    mask = np.asarray(action_mask, dtype=bool).copy()
    if state.shape != (8,) or actions.shape[-1] != 8 or mask.shape != actions.shape:
        raise ValueError("Expected one canonical state8 and matching action8/mask8")
    if state_mask.shape != state.shape:
        raise ValueError("Expected state_mask8 matching the measured anchor")
    mask &= np.isfinite(actions)
    state_mask = state_mask & np.isfinite(state)
    if common_arm_mask:
        valid = mask.all(axis=-1) & state_mask[:7].all()
        mask = np.broadcast_to(valid[..., None], mask.shape).copy()
    result = actions.copy()
    if representation == "absolute":
        return result, mask
    if representation == "joint_delta":
        result[..., :7] -= state[:7]
        mask[..., :7] &= state_mask[:7]
        return result, mask
    if representation not in EE_REPRESENTATIONS:
        action_dimension(representation)
    valid = mask[..., :7].all(axis=-1) & state_mask[:7].all()
    anchor = np.where(state_mask[:7], state[:7], 0)
    targets = np.where(valid[..., None], actions[..., :7], anchor)
    anchor_position, anchor_rotation = fr3_fk(anchor)
    target_position, target_rotation = fr3_fk(targets)
    if representation == EE_LOCAL_REPRESENTATION:
        delta_position = (target_position - anchor_position) @ anchor_rotation
        delta_rotation = anchor_rotation.T @ target_rotation
    else:
        delta_position = target_position - anchor_position
        delta_rotation = target_rotation @ anchor_rotation.T
    result = np.concatenate(
        (
            delta_position,
            rotation_to_6d(delta_rotation),
            actions[..., 7:8],
        ),
        axis=-1,
    )
    ee_mask = np.concatenate(
        (np.broadcast_to(valid[..., None], valid.shape + (9,)), mask[..., 7:8]),
        axis=-1,
    )
    return result.astype(np.float32), ee_mask


def ee_local_to_base_delta(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Convert EE-local delta pose10 actions into base-frame ``ee_delta_pose6d``."""
    state, actions = np.asarray(state), np.asarray(actions)
    if state.shape[-1] != 8 or actions.shape[-1] != 10:
        raise ValueError("Expected measured state8 and physical EE action10")
    if not np.isfinite(state[..., :7]).all() or not np.isfinite(actions).all():
        raise ValueError("Expected finite measured joints and EE commands")
    _, anchor_rotation = fr3_fk(state[..., :7])
    if state.ndim == actions.ndim - 1:
        anchor_rotation = anchor_rotation[..., None, :, :]
    elif state.ndim != actions.ndim:
        raise ValueError(
            "Expected state rank to match actions or broadcast over its horizon axis"
        )
    delta_position = np.einsum("...ij,...j->...i", anchor_rotation, actions[..., :3])
    delta_rotation = (
        anchor_rotation
        @ rotation_from_6d(actions[..., 3:9])
        @ np.swapaxes(anchor_rotation, -1, -2)
    )
    return np.concatenate(
        (delta_position, rotation_to_6d(delta_rotation), actions[..., 9:10]), axis=-1
    ).astype(np.float32)


def decode_ee_pose(
    state: np.ndarray, actions: np.ndarray, representation: str = EE_REPRESENTATION
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover base-frame target poses and closedness; no IK or clipping."""
    state, actions = np.asarray(state), np.asarray(actions)
    if state.shape != (8,) or actions.shape[-1] != 10:
        raise ValueError("Expected measured state8 and physical EE action10")
    if not np.isfinite(state[:7]).all() or not np.isfinite(actions).all():
        raise ValueError("Expected finite measured joints and EE commands")
    anchor_position, anchor_rotation = fr3_fk(state[:7])
    if representation == EE_LOCAL_REPRESENTATION:
        position = anchor_position + np.einsum(
            "...ij,...j->...i", anchor_rotation, actions[..., :3]
        )
        rotation = anchor_rotation @ rotation_from_6d(actions[..., 3:9])
    elif representation == EE_REPRESENTATION:
        position = actions[..., :3] + anchor_position
        rotation = rotation_from_6d(actions[..., 3:9]) @ anchor_rotation
    else:
        raise ValueError(f"Unsupported EE pose representation: {representation}")
    return position, rotation, actions[..., 9]
