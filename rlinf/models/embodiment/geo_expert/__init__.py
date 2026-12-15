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

"""EE-local 3D Geometry Expert package."""

from .cost_volume import (
    LateralFeatureEncoder,
    VoxelGrid,
    build_dinov2_backbone,
    build_multiview_cost_volume,
)
from .model import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    SEM_ACTIVE,
    SEM_BACKGROUND,
    SEM_DEST,
    SEM_UNKNOWN,
    GeoExpert,
    GeoExpertConfig,
    export_discrete_interface,
    get_normal_codebook,
    lift_visible_masks_to_surface,
)
from .unet3d import UNet3D

__all__ = [
    "GeoExpert",
    "GeoExpertConfig",
    "LateralFeatureEncoder",
    "OCC_FREE",
    "OCC_SURFACE",
    "OCC_UNKNOWN",
    "SEM_ACTIVE",
    "SEM_BACKGROUND",
    "SEM_DEST",
    "SEM_UNKNOWN",
    "UNet3D",
    "VoxelGrid",
    "build_dinov2_backbone",
    "build_multiview_cost_volume",
    "export_discrete_interface",
    "get_normal_codebook",
    "lift_visible_masks_to_surface",
]
