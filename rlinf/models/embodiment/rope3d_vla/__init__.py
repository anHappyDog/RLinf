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

"""Camera-native 3D-Lifted Multi-View VLA with Visual Firewall and RoPE3DActionDiT."""

from .dataset import (
    SEG_DEST,
    SEG_TARGET,
    RoPE3DShardDataset,
    TaskBalancedSampler,
    VlmHeadProfile,
    build_frustum_depth_cache,
    build_shard_cache,
    build_t0_anchor_pool,
    build_vlm_s_cache,
    build_vlm_text_cache,
    compute_ee_local_action_chunk,
    extract_vlm_s_for_views,
    extract_vlm_text_embeddings,
    load_vlm_head_profile,
    parse_entity_token_roles,
    reproject_s_rel_from_keyframe,
    reproject_s_rel_multiview,
    score_vlm_grounding_heads,
)
from .model import (
    PRIMITIVE_NAME_TO_ID,
    DiTBlock,
    RoPE3D,
    RoPE3DActionDiT,
    RoPE3DVlaConfig,
    TextOrderBlock,
    VisualFirewallFusion,
    canonicalize_se2z,
    compute_fd_normals_base,
    compute_observer_axes_base,
    lift_multiview_depth_to_tokens,
    resolve_primitive_id,
)

__all__ = [
    "PRIMITIVE_NAME_TO_ID",
    "DiTBlock",
    "RoPE3D",
    "RoPE3DActionDiT",
    "RoPE3DShardDataset",
    "RoPE3DVlaConfig",
    "SEG_DEST",
    "SEG_TARGET",
    "TaskBalancedSampler",
    "TextOrderBlock",
    "VisualFirewallFusion",
    "VlmHeadProfile",
    "build_frustum_depth_cache",
    "build_shard_cache",
    "build_t0_anchor_pool",
    "build_vlm_s_cache",
    "build_vlm_text_cache",
    "canonicalize_se2z",
    "compute_ee_local_action_chunk",
    "compute_fd_normals_base",
    "compute_observer_axes_base",
    "extract_vlm_s_for_views",
    "extract_vlm_text_embeddings",
    "lift_multiview_depth_to_tokens",
    "load_vlm_head_profile",
    "parse_entity_token_roles",
    "reproject_s_rel_from_keyframe",
    "reproject_s_rel_multiview",
    "resolve_primitive_id",
    "score_vlm_grounding_heads",
]
