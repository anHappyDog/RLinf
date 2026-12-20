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

"""Stage 1 V2 raw-physics MuJoCo scene builders, 6-DoF planners, and schema."""

from __future__ import annotations

import importlib
from typing import Any

from .raw_schema import (
    ART_HINGE_DOOR,
    ART_HINGE_LID,
    ART_SLIDE_DRAWER,
    ART_TRANSVERSE_SLIDE,
    ARTICULATED_SUBTYPES,
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    DEPTH_SCALE_M,
    DT_S,
    EE_MODE_HAND_PROXY,
    EE_MODE_PARALLEL_JAW,
    EE_MODE_POKER,
    EE_MODES,
    EPISODE_LEN,
    IMG_H,
    IMG_W,
    INTERACTION_ARTICULATED,
    INTERACTION_GRASP_LIFT_SLIP,
    INTERACTION_NAMES,
    INTERACTION_PASSIVE_FREE,
    INTERACTION_PUSH_TOPPLE,
    INTERACTION_STACK_JAM,
    NUM_EE_PTS,
    NUM_VIEWS,
    RAW_SCHEMA_VERSION,
    SEG_AGENT,
    SEG_IGNORE,
    SEG_OBJ_START,
    SEG_STATIC,
    SIM_TIMESTEP_S,
    SUBSTEPS_PER_FRAME,
    ee_surface_from_pose,
    euler_zyx_to_quat_wxyz,
    obj_id_to_seg_id,
    quat_wxyz_to_rotmat,
)

# Lazily loaded MuJoCo modules so importing v2.gpu_ops / v2.metrics_v2 never imports mujoco.
_LAZY_EXPORTS: dict[str, str] = {
    "ArticulatedAnchor": ".mujoco_scenes",
    "BodyAssetRecord": ".mujoco_scenes",
    "GripperConfig": ".mujoco_scenes",
    "ParsedAsset": ".mujoco_scenes",
    "SceneLayout": ".mujoco_scenes",
    "build_scene_xml": ".mujoco_scenes",
    "embed_d13_asset": ".mujoco_scenes",
    "extract_body_state": ".mujoco_scenes",
    "extract_camera_params": ".mujoco_scenes",
    "parse_d13_asset": ".mujoco_scenes",
    "seg_map_from_mujoco": ".mujoco_scenes",
    "ContactStats": ".mujoco_planners",
    "SettleResult": ".mujoco_planners",
    "TrajectoryPlan": ".mujoco_planners",
    "apply_initial_ee_pose": ".mujoco_planners",
    "body_world_aabb": ".mujoco_planners",
    "build_counterfactual_pair": ".mujoco_planners",
    "plan_trajectory": ".mujoco_planners",
    "rollout_trajectory": ".mujoco_planners",
    "settle_scene_objects": ".mujoco_planners",
    "step_interval_with_contacts": ".mujoco_planners",
    "verify_initial_settle": ".mujoco_planners",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ARTICULATED_SUBTYPES",
    "ART_HINGE_DOOR",
    "ART_HINGE_LID",
    "ART_SLIDE_DRAWER",
    "ART_TRANSVERSE_SLIDE",
    "COND_INTERVENTIONAL",
    "COND_OBSERVATIONAL",
    "COND_PASSIVE",
    "DEPTH_SCALE_M",
    "DT_S",
    "EE_MODES",
    "EE_MODE_HAND_PROXY",
    "EE_MODE_PARALLEL_JAW",
    "EE_MODE_POKER",
    "EPISODE_LEN",
    "IMG_H",
    "IMG_W",
    "INTERACTION_ARTICULATED",
    "INTERACTION_GRASP_LIFT_SLIP",
    "INTERACTION_NAMES",
    "INTERACTION_PASSIVE_FREE",
    "INTERACTION_PUSH_TOPPLE",
    "INTERACTION_STACK_JAM",
    "NUM_EE_PTS",
    "NUM_VIEWS",
    "RAW_SCHEMA_VERSION",
    "SEG_AGENT",
    "SEG_IGNORE",
    "SEG_OBJ_START",
    "SEG_STATIC",
    "SIM_TIMESTEP_S",
    "SUBSTEPS_PER_FRAME",
    "ArticulatedAnchor",
    "BodyAssetRecord",
    "ContactStats",
    "GripperConfig",
    "ParsedAsset",
    "SceneLayout",
    "SettleResult",
    "TrajectoryPlan",
    "apply_initial_ee_pose",
    "body_world_aabb",
    "build_counterfactual_pair",
    "build_scene_xml",
    "ee_surface_from_pose",
    "embed_d13_asset",
    "euler_zyx_to_quat_wxyz",
    "extract_body_state",
    "extract_camera_params",
    "obj_id_to_seg_id",
    "parse_d13_asset",
    "plan_trajectory",
    "quat_wxyz_to_rotmat",
    "rollout_trajectory",
    "seg_map_from_mujoco",
    "settle_scene_objects",
    "step_interval_with_contacts",
    "verify_initial_settle",
]
