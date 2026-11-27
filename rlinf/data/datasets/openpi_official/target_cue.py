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

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TARGET_PROMPT = "Pick up the indicated object."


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
