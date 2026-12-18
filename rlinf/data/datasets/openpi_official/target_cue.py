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

"""Keep visible target geometry in calibrated image coordinates."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TARGET_PROMPT = "Pick up the indicated object."
POINT_DOT_OUTER_RADIUS_224 = 7.0
POINT_DOT_INNER_RADIUS_224 = 5.0
POINT_DOT_RING_RGB = (255, 255, 255)
POINT_DOT_FILL_RGB = (255, 0, 128)
DEFAULT_POINT_DOT_JITTER_STD = 0.012
DEFAULT_POINT_DOT_MAX_JITTER = 0.03


def points_from_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a visible silhouette to at most ten normalized image points."""
    y, x = np.nonzero(mask)
    indices = np.linspace(0, len(x) - 1, min(len(x), 10), dtype=np.intp)
    return np.column_stack((x[indices], y[indices])) / mask.shape[::-1]


def target_heatmap(image_shape: tuple[int, ...], points_xy: np.ndarray) -> np.ndarray:
    """Rasterize a target cue in the same cropped and padded frame as RGB."""
    from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image

    if not len(points_xy):
        return np.zeros((224, 224), dtype=np.uint8)
    height, width = image_shape[:2]
    x, y = points_xy.mean(axis=0) * (width, height)
    radius = max(1, round(width / 32))
    heatmap = Image.new("L", (width, height))
    ImageDraw.Draw(heatmap).ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill=255
    )
    heatmap = heatmap.filter(ImageFilter.GaussianBlur(radius / 2))
    return preprocess_molmo_image(np.asarray(heatmap.convert("RGB")))[:, :, 0]


def target_region(image: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """Retain a margin around visible target points in the original RGB frame."""
    region = np.full_like(image, 127)
    if not len(points_xy):
        return region
    height, width = image.shape[:2]
    size = np.array((width, height))
    points = np.clip(np.rint(points_xy * size).astype(np.intp), 0, size - 1)
    low, high = points.min(axis=0), points.max(axis=0) + 1
    margin = max(4, round(0.025 * min(height, width)))
    x0, y0 = np.maximum(low - margin, 0)
    x1, y1 = np.minimum(high + margin, size)
    region[y0:y1, x0:x1] = image[y0:y1, x0:x1]
    return region


def draw_t0_point_dot(
    image: np.ndarray,
    point_xy: tuple[float, float] | np.ndarray | None,
    *,
    outer_radius_224: float = POINT_DOT_OUTER_RADIUS_224,
    inner_radius_224: float = POINT_DOT_INNER_RADIUS_224,
    ring_rgb: tuple[int, int, int] = POINT_DOT_RING_RGB,
    fill_rgb: tuple[int, int, int] = POINT_DOT_FILL_RGB,
) -> np.ndarray:
    """Draw a resolution-invariant static t=0 point marker in normalized [0, 1] coords.

    Radii scale by ``max(H, W) / 224.0`` so that letterboxing to 224x224 produces an
    identical visual marker across arbitrary training and evaluation camera resolutions.
    """
    out = np.array(image, dtype=np.uint8, copy=True)
    if point_xy is None:
        return out
    if out.ndim != 3 or out.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {out.shape}")
    pt = np.asarray(point_xy, dtype=np.float64).reshape(-1)
    if pt.size != 2 or not np.all(np.isfinite(pt)):
        raise ValueError(f"Expected finite 2D normalized point_xy, got {point_xy!r}")
    height, width = int(out.shape[0]), int(out.shape[1])
    u = float(np.clip(pt[0], 0.0, 1.0))
    v = float(np.clip(pt[1], 0.0, 1.0))
    cx = u * width
    cy = v * height
    scale = max(height, width) / 224.0
    r_outer = max(1.0, float(outer_radius_224) * scale)
    r_inner = max(0.0, min(r_outer, float(inner_radius_224) * scale))

    x0 = max(0, int(np.floor(cx - r_outer - 1.0)))
    x1 = min(width, int(np.ceil(cx + r_outer + 1.0)))
    y0 = max(0, int(np.floor(cy - r_outer - 1.0)))
    y1 = min(height, int(np.ceil(cy + r_outer + 1.0)))
    if x1 <= x0 or y1 <= y0:
        return out

    xs = np.arange(x0, x1, dtype=np.float32) + 0.5
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5
    dist2 = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2
    patch = out[y0:y1, x0:x1]
    patch[dist2 <= r_outer * r_outer] = np.asarray(ring_rgb, dtype=np.uint8)
    if r_inner > 0.0:
        patch[dist2 <= r_inner * r_inner] = np.asarray(fill_rgb, dtype=np.uint8)
    return out


def episode_point_dot_rng(
    *, seed: int, epoch: int, catalog_id: str, camera_name: str
) -> np.random.Generator:
    """Return an episode-level RNG so all frames t=0..T share the exact same t=0 jitter."""
    key = f"{int(seed)}:point_dot:{int(epoch)}:{catalog_id}:{camera_name}".encode()
    digest = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return np.random.default_rng(digest)


def jitter_t0_point(
    point_xy: tuple[float, float] | np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    jitter_std: float = DEFAULT_POINT_DOT_JITTER_STD,
    max_jitter: float = DEFAULT_POINT_DOT_MAX_JITTER,
) -> tuple[float, float]:
    """Apply bounded Gaussian jitter in normalized [0, 1] image coordinates."""
    if jitter_std < 0.0 or max_jitter < 0.0:
        raise ValueError(
            f"Expected non-negative jitter_std and max_jitter, got {jitter_std}, {max_jitter}"
        )
    pt = np.asarray(point_xy, dtype=np.float64).reshape(-1)
    if pt.size != 2 or not np.all(np.isfinite(pt)):
        raise ValueError(f"Expected finite 2D normalized point_xy, got {point_xy!r}")
    u, v = float(pt[0]), float(pt[1])
    if rng is not None and jitter_std > 0.0 and max_jitter > 0.0:
        delta = np.clip(
            rng.normal(0.0, float(jitter_std), size=2),
            -float(max_jitter),
            float(max_jitter),
        )
        u += float(delta[0])
        v += float(delta[1])
    return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))


def save_t0_point_cue_table(
    out_path: str | Path,
    *,
    keys: list[str],
    points_xy: np.ndarray,
    valid: np.ndarray,
    bbox_xyxy: np.ndarray | None = None,
) -> Path:
    """Atomically write compact static t=0 point cue lookup arrays to ``.npz``."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points_xy, dtype=np.float32)
    val = np.asarray(valid, dtype=np.bool_)
    if (
        pts.ndim != 2
        or pts.shape[1] != 2
        or len(keys) != len(pts)
        or len(val) != len(pts)
    ):
        raise ValueError(
            f"Shape mismatch saving t=0 point cue table: keys={len(keys)}, "
            f"points_xy={pts.shape}, valid={val.shape}"
        )
    payload: dict[str, np.ndarray] = {
        "format_version": np.array(1, dtype=np.int32),
        "keys": np.asarray(keys, dtype=np.str_),
        "points_xy": pts,
        "valid": val,
    }
    if bbox_xyxy is not None:
        boxes = np.asarray(bbox_xyxy, dtype=np.float32)
        if boxes.shape != (len(keys), 4):
            raise ValueError(
                f"Expected bbox_xyxy shape {(len(keys), 4)}, got {boxes.shape}"
            )
        payload["bbox_xyxy"] = boxes
    tmp_path = target.with_name(f"{target.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp_path, **payload)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return target


def load_t0_point_cue_table(path: str | Path) -> dict[str, tuple[float, float] | None]:
    """Load static t=0 normalized points keyed by ``<catalog_id>/<camera_name>``.

    Supports both the compact table format (``keys``, ``points_xy``, ``valid``) and
    legacy per-frame cue archives (``<key>/points`` + ``<key>/num_points``, taking t=0 only).
    """
    table: dict[str, tuple[float, float] | None] = {}
    with np.load(Path(path), allow_pickle=False) as archive:
        names = set(archive.files)
        if "keys" in names and "points_xy" in names:
            keys = archive["keys"]
            pts = np.asarray(archive["points_xy"], dtype=np.float32)
            valid = (
                np.asarray(archive["valid"], dtype=np.bool_)
                if "valid" in names
                else np.ones(len(keys), dtype=np.bool_)
            )
            for idx, raw_key in enumerate(keys):
                key = str(raw_key)
                uv = pts[idx]
                if bool(valid[idx]) and np.all(np.isfinite(uv)):
                    table[key] = (
                        float(np.clip(uv[0], 0.0, 1.0)),
                        float(np.clip(uv[1], 0.0, 1.0)),
                    )
                else:
                    table[key] = None
            return table

        # Legacy per-frame archive fallback: strictly read frame 0 only (zero leakage).
        for name in archive.files:
            if not name.endswith("/points"):
                continue
            key = name[: -len("/points")]
            pts_arr = np.asarray(archive[name], dtype=np.float64)
            num_key = f"{key}/num_points"
            count = (
                int(archive[num_key][0]) if num_key in names else int(pts_arr.shape[1])
            )
            if pts_arr.shape[0] > 0 and count > 0:
                uv = pts_arr[0, :count].mean(axis=0)
                if np.all(np.isfinite(uv)):
                    table[key] = (
                        float(np.clip(uv[0], 0.0, 1.0)),
                        float(np.clip(uv[1], 0.0, 1.0)),
                    )
                    continue
            table[key] = None
    return table


def lookup_t0_point(
    table: dict[str, tuple[float, float] | None],
    catalog_id: str,
    camera_name: str,
) -> tuple[float, float] | None:
    """Resolve static t=0 normalized point for ``(catalog_id, camera_name)``."""
    key = f"{catalog_id}/{camera_name}"
    if key in table:
        return table[key]
    raise KeyError(f"Missing t=0 point cue entry for {key!r}")
