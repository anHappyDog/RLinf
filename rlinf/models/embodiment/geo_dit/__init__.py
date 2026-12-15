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

"""Geo-DiT cerebellum model and shared geometry utilities."""

from .geometry import (
    apply_ext_bg_geometry_dropout,
    build_ee_grav_grip_state,
    build_ee_rot6d_grip_state,
    build_ext_plucker_channels,
    build_ext_target_channels,
    compose_cam2ee_cv,
    compose_wrist_cam2base_cv,
    compute_ee_plucker_rays,
    compute_lighting_invariant_edge,
    compute_rel_depth_and_normal,
    compute_robot_frame_rays,
    dequantize_geo_i8,
    normalize_ext_rgb_to_geo,
    quantize_geo_i8,
    render_target_mask_channels,
    transform_ext_geo_to_ee_plucker,
    transform_ext_geo_to_robot_frame,
    transform_wri_geo_to_ee_plucker,
)
from .model import GeoDitConfig, GeoDitPolicy

__all__ = [
    "GeoDitConfig",
    "GeoDitPolicy",
    "apply_ext_bg_geometry_dropout",
    "build_ee_grav_grip_state",
    "build_ee_rot6d_grip_state",
    "build_ext_plucker_channels",
    "build_ext_target_channels",
    "compose_cam2ee_cv",
    "compose_wrist_cam2base_cv",
    "compute_ee_plucker_rays",
    "compute_lighting_invariant_edge",
    "compute_rel_depth_and_normal",
    "compute_robot_frame_rays",
    "dequantize_geo_i8",
    "normalize_ext_rgb_to_geo",
    "quantize_geo_i8",
    "render_target_mask_channels",
    "transform_ext_geo_to_ee_plucker",
    "transform_ext_geo_to_robot_frame",
    "transform_wri_geo_to_ee_plucker",
]
