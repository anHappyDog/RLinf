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

"""Image geometry used by the published MolmoBot policy."""

import numpy as np
from PIL import Image


# Crop primitive from allenai/MolmoBot, commit 33c0ca77bf6062a23d60ffd4a6859334c4a46d30,
# molmobot_pi0/eval/utils.py. Keep its integer rounding and PIL interpolation.
def preprocess_molmo_image(image: np.ndarray) -> np.ndarray:
    """Apply the official 360x640 center crop and 224x224 letterboxing."""
    from openpi_client.image_tools import resize_with_pad

    return resize_with_pad(_resize_with_crop(image, 360, 640), 224, 224)


def _resize_with_crop(images: np.ndarray, height: int, width: int) -> np.ndarray:
    original_shape = images.shape
    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack(
        [
            _resize_with_crop_pil(Image.fromarray(im), height, width, Image.BILINEAR)
            for im in images
        ]
    )
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_crop_pil(
    image: Image.Image, height: int, width: int, method: int
) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image
    scale_factor = max(height / cur_height, width / cur_width)
    scaled_h = int(cur_height * scale_factor)
    scaled_w = int(cur_width * scale_factor)
    resized = image.resize((scaled_w, scaled_h), resample=method)
    left = (scaled_w - width) // 2
    top = (scaled_h - height) // 2
    cropped = resized.crop((left, top, left + width, top + height))
    assert cropped.size == (width, height)
    return cropped


PI05_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
_CAMERA_ROLES = {
    "exterior": "external",
    "exterior_1_left": "external",
    "exterior_2_left": "external",
    "exterior_camera": "external",
    "camera_left": "external",
    "camera_right": "external",
    "camera_top": "external",
    "left": "external",
    "right": "external",
    "top": "external",
    "agent": "external",
    "head": "external",
    "wrist": "wrist",
    "wrist_left": "wrist",
    "wrist_camera": "wrist",
    "hand": "wrist",
}


def camera_feature(video: dict) -> str:
    """Read the recorded source feature, including legacy LeRobot video references."""
    from pathlib import Path

    return video.get("feature", Path(video["path"]).parent.parent.name)


def camera_role(video: dict) -> str:
    """Route physical camera roles independently of the old compatibility slot."""
    feature = camera_feature(video)
    role = video.get("role")
    if role is None:
        name = feature.rsplit(".", 1)[-1]
        role = "external" if name.startswith("randomized_") else _CAMERA_ROLES.get(name)
    if role not in {"external", "wrist"}:
        raise ValueError(f"Expected an explicit external/wrist camera role: {feature}")
    return role


def select_camera_slots(
    videos: list[dict], *, randomize: bool, rng: np.random.Generator | None = None
) -> dict[str, dict]:
    """Keep up to two external views and the single physical wrist camera."""
    external = [video for video in videos if camera_role(video) == "external"]
    wrists = [video for video in videos if camera_role(video) == "wrist"]
    if len(wrists) > 1:
        raise ValueError("Single-arm qtarget data supports at most one wrist camera")
    if len(external) > 2:
        choose = np.random.choice if rng is None else rng.choice
        selected = choose(len(external), 2, replace=False) if randomize else (0, 1)
        external = [external[int(index)] for index in selected]
    result = dict(zip((PI05_IMAGE_KEYS[0], PI05_IMAGE_KEYS[2]), external))
    if wrists:
        result[PI05_IMAGE_KEYS[1]] = wrists[0]
    return result


def preprocess_pi05_observation(observation, *, train: bool = True) -> tuple:
    """Use semantic external keys without changing the three-image tensor interface."""
    from openpi.models_pytorch.preprocessing_pytorch import (
        IMAGE_KEYS,
        preprocess_observation_pytorch,
    )

    keys = PI05_IMAGE_KEYS if "base_1_rgb" in observation.images else IMAGE_KEYS
    observation = preprocess_observation_pytorch(
        observation, train=train, image_keys=keys
    )
    return (
        list(observation.images.values()),
        list(observation.image_masks.values()),
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
        observation.state,
    )
