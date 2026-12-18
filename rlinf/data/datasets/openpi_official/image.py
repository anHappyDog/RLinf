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

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter

_UINT8_UNIT = np.arange(256, dtype=np.float32)[:, None] / 255.0


def augment_sim2real_image(
    image: np.ndarray,
    *,
    slot: str,
    rng: np.random.Generator,
    wrist_geom_aug: bool = False,
    wrist_geom_aug_scale: float = 1.0,
    photometric_aug: bool = False,
    external_bg_aug: bool = False,
) -> np.ndarray:
    """Apply training-only Sim-to-Real shortcut-breaking augmentations at crop scale."""
    out = image
    h, w = out.shape[:2]

    if external_bg_aug and slot != "left_wrist_0_rgb" and rng.random() < 0.7:
        void = (out <= 1).all(axis=-1)
        void_frac = float(void.mean())
        if 0.02 <= void_frac <= 0.85:
            c0 = rng.uniform(55.0, 175.0, size=3)
            c1 = np.clip(c0 + rng.uniform(-35.0, 35.0, size=3), 35.0, 210.0)
            gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
            gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            wx = float(rng.uniform(0.0, 1.0))
            t = wx * gx + (1.0 - wx) * gy
            bg = ((1.0 - t) * c0 + t * c1).astype(np.float32)
            for _ in range(int(rng.integers(2, 6))):
                tone = rng.uniform(35.0, 200.0, size=3).astype(np.float32)
                if rng.random() < 0.5:
                    y0 = int(rng.integers(0, h))
                    y1 = min(h, y0 + int(rng.integers(4, max(8, h // 8))))
                    bg[y0:y1, :, :] = 0.55 * bg[y0:y1, :, :] + 0.45 * tone
                else:
                    x0 = int(rng.integers(0, w))
                    x1 = min(w, x0 + int(rng.integers(6, max(10, w // 8))))
                    bg[:, x0:x1, :] = 0.55 * bg[:, x0:x1, :] + 0.45 * tone
            out = np.where(void[..., None], np.clip(bg, 0, 255).astype(np.uint8), out)

    if wrist_geom_aug and slot == "left_wrist_0_rgb":
        s = float(wrist_geom_aug_scale)
        if s < 0.0:
            raise ValueError("Expected wrist_geom_aug_scale >= 0")
        pad_y, pad_x = h // 4, w // 4
        padded = np.pad(out, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
        ph, pw = padded.shape[:2]
        cx, cy = pw * 0.5, ph * 0.5
        scale = float(rng.uniform(1.0 - 0.18 * s, 1.0 + 0.15 * s))
        theta = float(np.deg2rad(rng.uniform(-12.0 * s, 12.0 * s)))
        dx = float(rng.uniform(-0.20 * s, 0.20 * s) * w)
        dy = float(rng.uniform(-0.15 * s, 0.15 * s) * h)
        inv_s = 1.0 / scale
        cos_a = inv_s * float(np.cos(theta))
        sin_a = inv_s * float(np.sin(theta))
        a, b = cos_a, sin_a
        c = cx - a * (cx + dx) - b * (cy + dy)
        d, e = -sin_a, cos_a
        f = cy - d * (cx + dx) - e * (cy + dy)
        warped = Image.fromarray(padded).transform(
            (pw, ph),
            Image.Transform.AFFINE,
            (a, b, c, d, e, f),
            resample=Image.Resampling.BILINEAR,
        )
        out = np.asarray(warped)[pad_y : pad_y + h, pad_x : pad_x + w]

    if photometric_aug:
        gains = rng.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
        gamma = float(rng.uniform(0.75, 1.30))
        offset = float(rng.uniform(-15.0, 15.0))
        lut_f = (
            np.power(np.clip(_UINT8_UNIT * gains.reshape(1, 3), 0.0, 1.0), gamma)
            * 255.0
            + offset
        )
        if rng.random() < 0.5:
            sigma = float(rng.uniform(2.0, 8.0))
            arr = np.empty(out.shape, dtype=np.float32)
            for ch in range(3):
                np.take(lut_f[:, ch], out[..., ch], out=arr[..., ch])
            arr += rng.standard_normal(out.shape, dtype=np.float32) * np.float32(sigma)
            out = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        else:
            lut_u8 = np.clip(lut_f, 0.0, 255.0).astype(np.uint8)
            out = np.asarray(Image.fromarray(out).point(lut_u8.T.ravel().tolist()))
        if rng.random() < 0.25:
            radius = float(rng.uniform(0.4, 1.1))
            out = np.asarray(
                Image.fromarray(out).filter(ImageFilter.GaussianBlur(radius=radius))
            )

    return out


VALID_IMAGE_CROP_MODES = ("default", "ext11_wrist43", "all43", "all11")


def crop_dimensions_for_slot(
    slot: str | None, crop_mode: str = "default"
) -> tuple[int, int]:
    """Return pre-letterbox center-crop (height, width) for a camera slot."""
    if crop_mode not in VALID_IMAGE_CROP_MODES:
        raise ValueError(
            f"Expected image_crop_mode in {VALID_IMAGE_CROP_MODES}, got {crop_mode!r}"
        )
    if crop_mode == "default":
        return (360, 640)
    if crop_mode == "ext11_wrist43":
        return (360, 480) if slot == "left_wrist_0_rgb" else (360, 360)
    if crop_mode == "all43":
        return (360, 480)
    return (360, 360)


def _resize_with_pad_pil(
    image: Image.Image, height: int, width: int, method: int
) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)
    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    assert zero_image.size == (width, height)
    return zero_image


def _resize_with_pad(
    images: np.ndarray, height: int, width: int, method: int = Image.BILINEAR
) -> np.ndarray:
    """PIL fallback matching ``openpi_client.image_tools.resize_with_pad``."""
    try:
        from openpi_client.image_tools import resize_with_pad

        return resize_with_pad(images, height, width, method=method)
    except ModuleNotFoundError:
        pass
    if images.shape[-3:-1] == (height, width):
        return images
    original_shape = images.shape
    flat = images.reshape(-1, *original_shape[-3:])
    resized = np.stack(
        [
            _resize_with_pad_pil(Image.fromarray(im), height, width, method)
            for im in flat
        ]
    )
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


# Crop primitive from allenai/MolmoBot, commit 33c0ca77bf6062a23d60ffd4a6859334c4a46d30,
# molmobot_pi0/eval/utils.py. Keep its integer rounding and PIL interpolation.
def preprocess_molmo_image(
    image: np.ndarray,
    *,
    post_crop_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    slot: str | None = None,
    crop_mode: str = "default",
    target_size: int = 224,
) -> np.ndarray:
    """Apply center crop (360x640 default or configured aspect) and square letterboxing."""
    crop_h, crop_w = crop_dimensions_for_slot(slot, crop_mode)
    target = int(target_size)
    if image.ndim == 3:
        cropped_pil = _resize_with_crop_pil(
            Image.fromarray(image), crop_h, crop_w, Image.BILINEAR
        )
        if post_crop_fn is None:
            return np.asarray(
                _resize_with_pad_pil(cropped_pil, target, target, Image.BILINEAR)
            )
        cropped_arr = post_crop_fn(np.asarray(cropped_pil))
        if cropped_arr.shape[:2] == (target, target):
            return cropped_arr
        return np.asarray(
            _resize_with_pad_pil(
                Image.fromarray(cropped_arr), target, target, Image.BILINEAR
            )
        )
    if post_crop_fn is None:
        original_shape = image.shape
        flat = image.reshape(-1, *original_shape[-3:])
        resized = np.stack(
            [
                np.asarray(
                    _resize_with_pad_pil(
                        _resize_with_crop_pil(
                            Image.fromarray(im), crop_h, crop_w, Image.BILINEAR
                        ),
                        target,
                        target,
                        Image.BILINEAR,
                    )
                )
                for im in flat
            ]
        )
        return resized.reshape(*original_shape[:-3], *resized.shape[-3:])
    cropped = _resize_with_crop(image, crop_h, crop_w)
    cropped = post_crop_fn(cropped)
    return _resize_with_pad(cropped, target, target)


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
    scaled_h = max(height, int(cur_height * scale_factor))
    scaled_w = max(width, int(cur_width * scale_factor))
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
