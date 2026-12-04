# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic 4-suite benchmark panel generator, scene reconstructor, and wrist FOV probe."""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from vla_sim_datagen.backends import get_backend
from vla_sim_datagen.backends.base import SimWorld
from vla_sim_datagen.config import PipelineConfig, get_preset
from vla_sim_datagen.embodiments import get_embodiment
from vla_sim_datagen.geometry import (
    cam2world_gl_to_cv,
    focal_scale_for_fovy,
    fovy_from_intrinsics,
    project_points_cv,
    quat_to_mat,
    sha256_bytes,
)
from vla_sim_datagen.randomizers import build_default_randomization_pipeline
from vla_sim_datagen.scene.builder import BuiltScene, PlacedObjectSpec, SceneBuilder
from vla_sim_datagen.scene.catalog import (
    BLOCK_COLOR_PALETTE,
    MeshObjectLoader,
    ObjectAsset,
    ProceduralBlockGenerator,
    TextureLibrary,
)
from vla_sim_datagen.tasks import get_task
from vla_sim_datagen.tasks.base import (
    ManipulationTask,
    TaskLayout,
    make_object_placement,
    object_world_corners,
    sample_non_overlapping_xy,
)

from evaluations.vla_sim.rollout import EvalTelemetryRecorder

PANEL_SCHEMA_VERSION = "vla_sim_panel_v1"
MASTER_SEED = 20269901
SEED_DOMAIN_TAG = 0xE7A1
RESERVED_TRAIN_SEEDS: frozenset[int] = frozenset(
    {20261202, 20261302, 20261303, 20261402, 20261403}
)

SUITE_ORDER: tuple[str, ...] = ("pick_id", "pick_ood", "pnp", "stacking")
SUITE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(SUITE_ORDER)}
SUITE_PRESET: dict[str, str] = {
    "pick_id": "pick_d16",
    "pick_ood": "pick_d16",
    "pnp": "pnp_general",
    "stacking": "stacking_blocks",
}
SUITE_MAX_STEPS: dict[str, int] = {
    "pick_id": 160,
    "pick_ood": 160,
    "pnp": 320,
    "stacking": 360,
}
DEFAULT_SUITE_COUNTS: dict[str, int] = {
    "pick_id": 60,
    "pick_ood": 60,
    "pnp": 60,
    "stacking": 40,
}

OOD_COLOR_RGB: dict[str, tuple[float, float, float]] = {
    "teal": (0.08, 0.58, 0.56),
    "magenta": (0.82, 0.16, 0.68),
    "olive": (0.48, 0.54, 0.16),
    "gold": (0.86, 0.68, 0.18),
}
OOD_COLOR_ORDER: tuple[str, ...] = ("teal", "magenta", "olive", "gold")
OOD_PROCEDURAL_TEXTURES: tuple[str, ...] = (
    "subtle_checker",
    "woven_mat",
    "speckle_stone",
)
OOD_TABLE_TINTS: tuple[tuple[float, float, float], ...] = (
    (0.68, 0.78, 0.86),
    (0.84, 0.74, 0.80),
    (0.76, 0.82, 0.66),
    (0.86, 0.78, 0.64),
)
RECEPTACLE_TYPES: tuple[str, ...] = ("box", "tray", "bowl", "plate", "mat")
MAX_ATTEMPTS_OOD_EVAL_MESH = 60
WRIST_FOV_MARGIN_PX = 10.0

_RESERVED_SEED_CACHE: dict[int, frozenset[int]] = {}


def derive_episode_seed(
    master_seed: int, suite_idx: int, case_idx: int, attempt_idx: int
) -> int:
    """Derive a deterministic uint32 episode seed using 5-tuple domain separation."""
    return int(
        np.random.SeedSequence(
            [
                int(master_seed),
                SEED_DOMAIN_TAG,
                int(suite_idx),
                int(case_idx),
                int(attempt_idx),
            ]
        ).generate_state(1)[0]
    )


def reserved_train_seed_set(max_attempts_per_seed: int = 30000) -> frozenset[int]:
    """Build the set of training episode seeds derived by ``collector.py`` for reserved master seeds."""
    n = int(max_attempts_per_seed)
    cached = _RESERVED_SEED_CACHE.get(n)
    if cached is not None:
        return cached
    seeds: set[int] = set(RESERVED_TRAIN_SEEDS)
    for base_seed in sorted(RESERVED_TRAIN_SEEDS):
        for attempt in range(n):
            seeds.add(
                int(
                    np.random.SeedSequence([base_seed, 0, 0, attempt]).generate_state(1)[0]
                )
            )
    frozen = frozenset(seeds)
    _RESERVED_SEED_CACHE[n] = frozen
    return frozen


def assert_panel_seed_isolation(
    cases: list[dict[str, Any]],
    *,
    max_attempts_per_train_seed: int = 30000,
) -> None:
    """Assert every panel case has a unique (episode_seed, target_object_index) and zero train overlap."""
    seen_case_keys: set[tuple[int, int]] = set()
    seen_unpaired_or_pair_seeds: dict[int, str | None] = {}
    for case in cases:
        seed = int(case["episode_seed"])
        overrides = case.get("eval_overrides") or {}
        t_idx = int(overrides.get("target_object_index", 0))
        pair_id = (case.get("tags") or {}).get("pair_id")

        key = (seed, t_idx)
        if key in seen_case_keys:
            raise AssertionError(
                f"Duplicate (episode_seed, target_object_index)={key} at case {case['case_id']}"
            )
        seen_case_keys.add(key)

        if seed in seen_unpaired_or_pair_seeds:
            prev_pair = seen_unpaired_or_pair_seeds[seed]
            if pair_id is None or prev_pair != pair_id:
                raise AssertionError(
                    f"Duplicate episode_seed={seed} across distinct scenes ({prev_pair!r} vs {pair_id!r})"
                )
        else:
            seen_unpaired_or_pair_seeds[seed] = pair_id

    if max_attempts_per_train_seed > 0:
        reserved = reserved_train_seed_set(max_attempts_per_train_seed)
        panel_seeds = set(seen_unpaired_or_pair_seeds.keys())
        overlap = panel_seeds & reserved
        if overlap:
            raise AssertionError(
                f"Panel episode seeds collide with reserved training seeds: {sorted(overlap)[:8]}"
            )


def compute_ext11_wrist43_crop_bounds(
    render_size: tuple[int, int] = (624, 352),
) -> tuple[float, float, float, float]:
    """Compute exact ``(u_min, u_max, v_min, v_max)`` in render pixels for ``ext11_wrist43`` wrist crop.

    Matches ``preprocess_molmo_image(..., slot='left_wrist_0_rgb', crop_mode='ext11_wrist43')``,
    which resizes to cover ``(height=360, width=480)`` with integer truncation and center-crops.
    For ``render_size=(624, 352)`` this yields ``u in [77.2665, 546.7335], v in [0.0, 352.0]``.
    """
    cur_w, cur_h = int(render_size[0]), int(render_size[1])
    crop_h, crop_w = 360, 480
    scale_factor = max(crop_h / cur_h, crop_w / cur_w)
    scaled_h = max(crop_h, int(cur_h * scale_factor))
    scaled_w = max(crop_w, int(cur_w * scale_factor))
    left = (scaled_w - crop_w) // 2
    top = (scaled_h - crop_h) // 2
    u_min = left * (cur_w / float(scaled_w))
    u_max = (left + crop_w) * (cur_w / float(scaled_w))
    v_min = top * (cur_h / float(scaled_h))
    v_max = (top + crop_h) * (cur_h / float(scaled_h))
    return float(u_min), float(u_max), float(v_min), float(v_max)


WRIST43_CROP_U_MIN, WRIST43_CROP_U_MAX, WRIST43_CROP_V_MIN, WRIST43_CROP_V_MAX = (
    compute_ext11_wrist43_crop_bounds((624, 352))
)


def classify_receptacle_wrist_fov(
    pts_uv: np.ndarray,
    pts_z: np.ndarray,
    *,
    render_size: tuple[int, int] = (624, 352),
    margin_px: float = WRIST_FOV_MARGIN_PX,
) -> dict[str, Any]:
    """Classify 9 projected receptacle points (center + 8 OBB corners) into ``wrist_fov_in`` / ``wrist_fov_out`` / ``ambiguous``."""
    uv = np.asarray(pts_uv, dtype=np.float64)
    z = np.asarray(pts_z, dtype=np.float64)
    if uv.shape != (9, 2) or z.shape != (9,):
        raise ValueError(f"Expected 9 projected points (center + 8 corners), got uv={uv.shape}, z={z.shape}")

    u_min, u_max, v_min, v_max = compute_ext11_wrist43_crop_bounds(render_size)
    m = float(margin_px)

    # Out-of-FOV: ALL 9 points are behind camera (z <= 0.03) OR outside crop box by >= margin_px.
    pt_outside_with_margin = (
        (z <= 0.03)
        | (uv[:, 0] < u_min - m)
        | (uv[:, 0] > u_max + m)
        | (uv[:, 1] < v_min - m)
        | (uv[:, 1] > v_max + m)
    )
    all_out = bool(np.all(pt_outside_with_margin))

    # In-FOV: receptacle center (index 0) has z > 0.03 AND sits inside crop box by >= margin_px.
    cu, cv, cz = float(uv[0, 0]), float(uv[0, 1]), float(z[0])
    center_margin_px = min(cu - u_min, u_max - cu, cv - v_min, v_max - cv)
    center_in = bool(
        cz > 0.03
        and (u_min + m) <= cu <= (u_max - m)
        and (v_min + m) <= cv <= (v_max - m)
    )

    if all_out:
        label = "wrist_fov_out"
        in_fov: bool | None = False
        # Compute minimum distance outside the crop box among in-front points.
        front_idx = np.where(z > 0.03)[0]
        if front_idx.size == 0:
            effective_margin_px = float("inf")
        else:
            out_dists = np.maximum.reduce(
                [
                    u_min - uv[front_idx, 0],
                    uv[front_idx, 0] - u_max,
                    v_min - uv[front_idx, 1],
                    uv[front_idx, 1] - v_max,
                ]
            )
            effective_margin_px = float(np.min(out_dists))
    elif center_in:
        label = "wrist_fov_in"
        in_fov = True
        effective_margin_px = float(center_margin_px)
    else:
        label = "ambiguous"
        in_fov = None
        effective_margin_px = float(center_margin_px)

    return {
        "label": label,
        "receptacle_in_wrist_fov_at_transit": in_fov,
        "center_uv_px": [round(cu, 2), round(cv, 2)],
        "center_z_m": round(cz, 4),
        "margin_px": None if not np.isfinite(effective_margin_px) else round(effective_margin_px, 2),
        "crop_bounds_px": [round(u_min, 2), round(u_max, 2), round(v_min, 2), round(v_max, 2)],
    }


def evaluate_receptacle_wrist_fov(
    world: SimWorld,
    scene: BuiltScene,
    layout: TaskLayout,
    cfg: PipelineConfig,
    wrist_fovy_scale: float,
    *,
    margin_px: float = WRIST_FOV_MARGIN_PX,
) -> dict[str, Any]:
    """Project live receptacle center + 8 OBB corners into the live wrist camera frame."""
    assert layout.receptacle is not None
    rec_spec = layout.receptacle
    cam_pos, cam_rot_gl = world.get_camera_world_pose(scene.wrist_cam_name)
    cam2world_gl = np.eye(4, dtype=np.float64)
    cam2world_gl[:3, :3] = cam_rot_gl
    cam2world_gl[:3, 3] = cam_pos
    cam2world_cv = cam2world_gl_to_cv(cam2world_gl)

    rec_pos, rec_rot = world.get_body_pose(rec_spec.name)
    local_corners = rec_spec.receptacle.bounding_corners_local()
    corners_world = local_corners @ rec_rot.T + rec_pos
    center_world = corners_world.mean(axis=0, keepdims=True)
    pts9_world = np.vstack((center_world, corners_world))

    calib_w, calib_h = int(cfg.embodiment.calib_image_size[0]), int(cfg.embodiment.calib_image_size[1])
    render_w, render_h = int(cfg.embodiment.render_size[0]), int(cfg.embodiment.render_size[1])
    fx0, fy0, cx0, cy0 = [float(v) for v in cfg.embodiment.wrist_cam_intrinsics]
    base_fovy = fovy_from_intrinsics(calib_h, fy0)
    f_scale = focal_scale_for_fovy(base_fovy, float(wrist_fovy_scale))
    intr_calib = (fx0 * f_scale, fy0 * f_scale, cx0, cy0)

    uv_calib, z = project_points_cv(pts9_world, cam2world_cv, intr_calib)
    uv_render = np.column_stack(
        (uv_calib[:, 0] * (render_w / float(calib_w)), uv_calib[:, 1] * (render_h / float(calib_h)))
    )
    return classify_receptacle_wrist_fov(
        uv_render, z, render_size=(render_w, render_h), margin_px=margin_px
    )


class TransitFovProbeRecorder(EvalTelemetryRecorder):
    """Render-free recorder that captures live receptacle wrist-FOV visibility at ``transit[0]``."""

    def __init__(
        self,
        world: SimWorld,
        scene: BuiltScene,
        layout: TaskLayout,
        cfg: PipelineConfig,
        wrist_fovy_scale: float,
        *,
        margin_px: float = WRIST_FOV_MARGIN_PX,
        sim_t0: float = 0.0,
    ) -> None:
        super().__init__(world, scene, layout, render_size=cfg.embodiment.render_size, sim_t0=sim_t0)
        self._cfg = cfg
        self._wrist_fovy_scale = float(wrist_fovy_scale)
        self._margin_px = float(margin_px)
        self.captured = False
        self.transit_step_idx: int | None = None
        self.fov_info: dict[str, Any] | None = None

    def step_and_record(
        self,
        cmd: Any,
        phase_name: str,
        *,
        is_hold: bool = False,
    ) -> None:
        if not self.captured and phase_name == "transit" and self.layout.receptacle is not None:
            self.transit_step_idx = len(self.time)
            self.fov_info = evaluate_receptacle_wrist_fov(
                self.world,
                self.scene,
                self.layout,
                self._cfg,
                self._wrist_fovy_scale,
                margin_px=self._margin_px,
            )
            self.captured = True
        super().step_and_record(cmd, phase_name, is_hold=is_hold)


def receptacle_type_from_id(receptacle_id: str) -> str:
    """Map ``receptacle_id`` (e.g. ``blue_bin``, ``white_coaster``) to one of 5 canonical types."""
    rid = receptacle_id.lower()
    if rid.endswith(("_box", "_bin")):
        return "box"
    if rid.endswith("_tray"):
        return "tray"
    if rid.endswith("_bowl"):
        return "bowl"
    if rid.endswith("_plate"):
        return "plate"
    if rid.endswith(("_mat", "_coaster")):
        return "mat"
    return "other"


def _yaw_from_quat_wxyz(quat_wxyz: np.ndarray) -> float:
    rot = quat_to_mat(np.asarray(quat_wxyz, dtype=np.float64))
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def _recompute_critical_corners(layout: TaskLayout) -> list[np.ndarray]:
    corners = [object_world_corners(obj) for obj in layout.objects]
    if layout.receptacle is not None:
        rec_spec = layout.receptacle
        rec_rot = quat_to_mat(np.asarray(rec_spec.quat_wxyz, dtype=np.float64))
        rec_corners = rec_spec.receptacle.bounding_corners_local() @ rec_rot.T + rec_spec.pos
        corners.append(rec_corners)
    return corners


def _ensure_no_overlapping_override(
    layout: TaskLayout,
    idx: int,
    new_asset: ObjectAsset,
    surface: Any,
    cfg: PipelineConfig,
    rng: np.random.Generator,
) -> PlacedObjectSpec:
    old = layout.objects[idx]
    yaw = _yaw_from_quat_wxyz(old.quat_wxyz)
    xy = np.asarray(old.pos[:2], dtype=np.float64)
    new_rad = max(0.025, new_asset.footprint_radius_m)

    occupied: list[tuple[np.ndarray, float]] = []
    if layout.receptacle is not None:
        occupied.append(
            (np.asarray(layout.receptacle.pos[:2], dtype=np.float64), layout.receptacle.receptacle.outer_radius_m)
        )
    for j, other in enumerate(layout.objects):
        if j == idx:
            continue
        occupied.append((np.asarray(other.pos[:2], dtype=np.float64), max(0.025, other.asset.footprint_radius_m)))

    min_sep = float(cfg.workspace.min_object_separation_m)
    overlaps = any(float(np.linalg.norm(xy - o_xy)) < (new_rad + o_rad + min_sep * 0.5) for o_xy, o_rad in occupied)
    if overlaps:
        cand = sample_non_overlapping_xy(
            rng,
            cfg.workspace.workspace_xy_min,
            cfg.workspace.workspace_xy_max,
            new_rad,
            occupied,
            min_sep,
        )
        if cand is not None:
            xy = cand

    return make_object_placement(
        old.name,
        new_asset,
        xy,
        yaw,
        surface,
        is_target=old.is_target,
        is_base=old.is_base,
    )


def _apply_layout_overrides(
    layout: TaskLayout,
    eval_overrides: dict[str, Any],
    *,
    cfg: PipelineConfig,
    surface: Any,
    rng: np.random.Generator,
) -> TaskLayout:
    """Apply deterministic object/asset/target overrides to ``layout`` prior to visual/camera sampling."""
    if not eval_overrides:
        return layout

    old_target_desc = layout.objects[0].asset.description if layout.objects else ""
    overridden_indices: set[int] = set()

    target_eval_asset_id = eval_overrides.get("target_eval_asset_id")
    if target_eval_asset_id is not None:
        eval_loader = MeshObjectLoader(
            cfg.task.assets_json_path,
            cfg.embodiment.max_graspable_width_m,
            split="eval",
        )
        matched = [a for a in eval_loader.assets if a.asset_id == str(target_eval_asset_id)]
        if not matched:
            raise KeyError(
                f"Eval asset {target_eval_asset_id!r} not found in split='eval' catalog "
                f"(path={cfg.task.assets_json_path!r}, available={[a.asset_id for a in eval_loader.assets]})"
            )
        eval_asset = matched[0]
        layout.objects[0] = _ensure_no_overlapping_override(
            layout, 0, eval_asset, surface, cfg, rng
        )
        overridden_indices.add(0)

    ood_block_specs = eval_overrides.get("ood_block_specs")
    if ood_block_specs:
        block_gen = ProceduralBlockGenerator(cfg.embodiment.max_graspable_width_m)
        for spec in ood_block_specs:
            idx = int(spec["index"])
            if idx < 0 or idx >= len(layout.objects):
                raise IndexError(
                    f"ood_block_specs index={idx} out of range for {len(layout.objects)} objects"
                )
            rgb_raw = spec.get("rgb")
            rgb_override = (
                (float(rgb_raw[0]), float(rgb_raw[1]), float(rgb_raw[2]))
                if rgb_raw is not None
                else None
            )
            dims_raw = spec["dimensions_m"]
            new_blk = block_gen.make_block(
                color=str(spec["color"]),
                shape=str(spec["shape"]),
                dimensions_m=(float(dims_raw[0]), float(dims_raw[1]), float(dims_raw[2])),
                rng=rng,
                include_size_in_desc=bool(spec.get("include_size_in_desc", False)),
                asset_id_suffix=str(spec.get("asset_id_suffix", "")),
                base_rgb_override=rgb_override,
            )
            layout.objects[idx] = _ensure_no_overlapping_override(
                layout, idx, new_blk, surface, cfg, rng
            )
            overridden_indices.add(idx)

    if overridden_indices:
        protected_descs = {
            layout.objects[i].asset.description.casefold() for i in overridden_indices
        }
        if layout.receptacle is not None:
            protected_descs.add(layout.receptacle.receptacle.description.casefold())
        # Filter out any non-overridden distractor colliding in description with overridden assets.
        filtered: list[PlacedObjectSpec] = []
        for idx, obj in enumerate(layout.objects):
            if idx in overridden_indices or obj.is_target or obj.is_base:
                filtered.append(obj)
            elif obj.asset.description.casefold() not in protected_descs:
                filtered.append(obj)
        layout.objects = filtered

        if layout.task_type == "pick":
            layout.prompt = f"Pick up the {layout.objects[0].asset.description}"
        elif layout.task_type == "pnp":
            new_desc = layout.objects[0].asset.description
            if old_target_desc and old_target_desc in layout.prompt:
                layout.prompt = layout.prompt.replace(old_target_desc, new_desc, 1)
            elif layout.receptacle is not None:
                rec = layout.receptacle.receptacle
                layout.prompt = f"Pick up the {new_desc} and place it {rec.preposition} the {rec.description}."
        elif layout.task_type == "stacking" and len(layout.objects) >= 2:
            top_spec, base_spec = layout.objects[0], layout.objects[1]
            verb = "Stack" if layout.prompt.startswith("Stack") else "Put"
            layout.prompt = (
                f"{verb} the {top_spec.asset.description} on top of the {base_spec.asset.description}."
            )
            layout.midair_dest_xy = base_spec.pos[:2].copy()
            layout.midair_dest_top_z = float(base_spec.pos[2] + base_spec.asset.half_extents[2])
            layout.extra_metadata["top_dims_cm"] = (top_spec.asset.half_extents * 200.0).tolist()
            layout.extra_metadata["base_dims_cm"] = (base_spec.asset.half_extents * 200.0).tolist()

        layout.critical_corners_world = _recompute_critical_corners(layout)

    target_obj_idx = int(eval_overrides.get("target_object_index", 0))
    if target_obj_idx != 0:
        if target_obj_idx < 0 or target_obj_idx >= len(layout.objects):
            raise IndexError(
                f"target_object_index={target_obj_idx} out of range for {len(layout.objects)} objects"
            )
        for idx, obj in enumerate(layout.objects):
            obj.is_target = idx == target_obj_idx
        target = layout.objects[target_obj_idx]
        layout.target_name = target.name
        layout.prompt = f"Pick up the {target.asset.description}"

    return layout


def _apply_blueprint_overrides(blueprint: Any, eval_overrides: dict[str, Any]) -> None:
    """Apply post-``build_blueprint`` visual overrides (OOD procedural texture & lighting)."""
    if not eval_overrides:
        return

    ood_texture = eval_overrides.get("ood_texture")
    if ood_texture:
        proc_kind = ood_texture.get("procedural_kind", "subtle_checker")
        table_tint = ood_texture.get("table_tint")
        pad_tint = ood_texture.get("pad_tint")
        if blueprint.table is not None:
            new_rgba = (
                (float(table_tint[0]), float(table_tint[1]), float(table_tint[2]), 1.0)
                if table_tint is not None
                else blueprint.table.rgba
            )
            blueprint.table = dataclasses.replace(
                blueprint.table,
                rgba=new_rgba,
                texture_id=f"proc_{proc_kind}" if proc_kind else None,
                texture_path=None,
                texture_procedural_kind=proc_kind,
            )
        if blueprint.pad is not None:
            tint = pad_tint if pad_tint is not None else table_tint
            new_pad_rgba = (
                (float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
                if tint is not None
                else blueprint.pad.rgba
            )
            blueprint.pad = dataclasses.replace(
                blueprint.pad,
                rgba=new_pad_rgba,
                texture_id=f"proc_{proc_kind}" if proc_kind else None,
                texture_path=None,
                texture_procedural_kind=proc_kind,
            )

    ood_lighting = eval_overrides.get("ood_lighting")
    if ood_lighting and blueprint.lights:
        lt = blueprint.lights[0]
        diff_arr = np.asarray(lt.diffuse, dtype=np.float64)
        diff_mean = max(float(diff_arr.mean()), 1e-6)
        diff_scale = float(ood_lighting["diffuse_scale"])
        new_diffuse = tuple(float(v) for v in (diff_arr / diff_mean) * diff_scale)

        if "ambient_scale" in ood_lighting:
            amb_arr = np.asarray(lt.ambient, dtype=np.float64)
            amb_mean = max(float(amb_arr.mean()), 1e-6)
            amb_scale = float(ood_lighting["ambient_scale"])
            new_ambient = tuple(float(v) for v in (amb_arr / amb_mean) * amb_scale)
        else:
            new_ambient = lt.ambient

        cast_shadow = bool(ood_lighting.get("cast_shadow", lt.cast_shadow))
        blueprint.lights[0] = dataclasses.replace(
            lt,
            diffuse=new_diffuse,
            ambient=new_ambient,
            cast_shadow=cast_shadow,
        )


def _apply_cfg_overrides(
    cfg: PipelineConfig,
    eval_overrides: dict[str, Any],
    *,
    asset_overrides: dict[str, Any] | None = None,
    egl: bool = True,
) -> None:
    cfg.runtime.egl = bool(egl)
    if asset_overrides:
        if asset_overrides.get("assets_json_path") is not None:
            cfg.task.assets_json_path = str(asset_overrides["assets_json_path"])
        if asset_overrides.get("textures_dir_path") is not None:
            cfg.task.textures_dir_path = str(asset_overrides["textures_dir_path"])
        if asset_overrides.get("embodiment_asset_path") is not None:
            cfg.embodiment.asset_path = str(asset_overrides["embodiment_asset_path"])
        if asset_overrides.get("gripper_lut_path") is not None:
            cfg.embodiment.gripper_lut_path = str(asset_overrides["gripper_lut_path"])

    cam_roll = eval_overrides.get("camera_roll_deg")
    if cam_roll:
        if "primary" in cam_roll:
            lo, hi = cam_roll["primary"]
            cfg.randomization.primary_roll_deg = (float(lo), float(hi))
        if "aux" in cam_roll:
            lo, hi = cam_roll["aux"]
            cfg.randomization.aux_roll_deg = (float(lo), float(hi))

    if "tier_weights" in eval_overrides and eval_overrides["tier_weights"] is not None:
        tw = eval_overrides["tier_weights"]
        cfg.randomization.tier_weights = (float(tw[0]), float(tw[1]), float(tw[2]))

    if (
        "num_distractors_range" in eval_overrides
        and eval_overrides["num_distractors_range"] is not None
    ):
        lo_d, hi_d = eval_overrides["num_distractors_range"]
        cfg.task.num_distractors_range = (int(lo_d), int(hi_d))


@contextmanager
def reconstruct_case_world(
    case: dict[str, Any],
    *,
    asset_overrides: dict[str, Any] | None = None,
    egl: bool = True,
    verify: bool = True,
) -> Iterator[dict[str, Any]]:
    """Deterministically reconstruct ``(world, scene, layout, task, cfg, init_meta, rand_pipeline, rng)`` for a panel case."""
    preset_name = str(case["preset_name"])
    emb_name = case.get("embodiment")
    cfg = get_preset(preset_name) if emb_name is None else get_preset(preset_name, embodiment=str(emb_name))
    eval_overrides = dict(case.get("eval_overrides") or {})
    _apply_cfg_overrides(cfg, eval_overrides, asset_overrides=asset_overrides, egl=egl)

    backend = get_backend(cfg.runtime.backend_name)
    embodiment = get_embodiment(cfg.embodiment)
    task = get_task(cfg)
    tex_lib = TextureLibrary(cfg.task.textures_dir_path, cfg.randomization.texture_size)
    builder = SceneBuilder(cfg)

    rng = np.random.default_rng(int(case["episode_seed"]))
    rand_pipeline = build_default_randomization_pipeline(cfg, tex_lib)

    surf_params = rand_pipeline.sample_phase(["surface"], rng, {})["surface"]
    surface_rand = rand_pipeline.get("surface")
    assert surface_rand is not None

    layout = task.sample_layout(rng, embodiment, surface_rand)
    layout = _apply_layout_overrides(
        layout, eval_overrides, cfg=cfg, surface=surface_rand, rng=rng
    )

    ws = cfg.workspace
    ws_cx = 0.5 * (float(ws.workspace_xy_min[0]) + float(ws.workspace_xy_max[0]))
    ws_cy = 0.5 * (float(ws.workspace_xy_min[1]) + float(ws.workspace_xy_max[1]))
    table_z_center = surface_rand.support_surface_z(ws_cx, ws_cy)
    context: dict[str, Any] = {
        "table_z_offset_m": surf_params["table_z_offset_m"],
        "table_z_center": table_z_center,
        "critical_corners_world": layout.critical_corners_world,
        "workspace_center_world": [ws_cx, ws_cy, table_z_center + 0.03],
        "sightline_points": embodiment.default_sightline_points(),
        "supports_midair_recovery": layout.supports_midair_recovery,
        "target_entity": layout.target_name,
        "midair_dest_xy": layout.midair_dest_xy,
        "midair_dest_top_z": layout.midair_dest_top_z,
    }
    rand_pipeline.sample_phase(
        ["visual", "camera", "dynamics", "initial_state"], rng, context
    )

    blueprint, scene = builder.build_blueprint(
        embodiment, layout.objects, layout.receptacle, rand_pipeline, rng
    )
    _apply_blueprint_overrides(blueprint, eval_overrides)

    with backend.build_world(blueprint, embodiment, egl=cfg.runtime.egl) as world:
        ood_texture = eval_overrides.get("ood_texture") or {}
        if ood_texture.get("table_tint") is not None:
            t_rgb = ood_texture["table_tint"]
            world.set_material_appearance(
                "table", rgba=(float(t_rgb[0]), float(t_rgb[1]), float(t_rgb[2]), 1.0)
            )

        anchor_list = []
        target_anchor = None
        for obj in layout.objects:
            pos, _ = world.get_body_pose(obj.name)
            item = (pos, float(pos[2] + obj.asset.half_extents[2]))
            anchor_list.append(item)
            if obj.name == layout.target_name:
                target_anchor = item
        context["built_scene"] = scene
        context["anchor_objects"] = anchor_list
        if target_anchor is not None:
            context["target_anchor"] = target_anchor

        init_meta = rand_pipeline.apply_initial_state(
            world, embodiment, context, rng
        ).get("initial_state", {})
        if init_meta.get("midair_place_recovery"):
            layout.extra_metadata["midair_place_recovery"] = True

        qpos_sha = world.state_digests()["qpos_sha256"]
        if verify:
            expected_prompt = case.get("prompt")
            if expected_prompt is not None and layout.prompt != expected_prompt:
                raise RuntimeError(
                    f"Prompt mismatch reconstructing {case.get('case_id')}: "
                    f"expected {expected_prompt!r}, got {layout.prompt!r}"
                )
            expected_sha = case.get("initial_qpos_sha256")
            if expected_sha is not None and qpos_sha != expected_sha:
                raise RuntimeError(
                    f"initial_qpos_sha256 mismatch reconstructing {case.get('case_id')}: "
                    f"expected {expected_sha}, got {qpos_sha}"
                )

        yield {
            "world": world,
            "scene": scene,
            "layout": layout,
            "task": task,
            "cfg": cfg,
            "blueprint": blueprint,
            "init_meta": init_meta,
            "rand_pipeline": rand_pipeline,
            "rng": rng,
            "initial_qpos_sha256": qpos_sha,
        }


def _run_oracle_candidate(
    case_stub: dict[str, Any],
    *,
    asset_overrides: dict[str, Any] | None = None,
    probe_transit_fov: bool = False,
) -> dict[str, Any]:
    """Reconstruct candidate world, run render-free scripted expert, and return verification outcome."""
    with reconstruct_case_world(
        case_stub, asset_overrides=asset_overrides, egl=False, verify=False
    ) as ctx:
        world = ctx["world"]
        scene = ctx["scene"]
        layout = ctx["layout"]
        task: ManipulationTask = ctx["task"]
        cfg: PipelineConfig = ctx["cfg"]
        init_meta = ctx["init_meta"]
        rand_pipeline = ctx["rand_pipeline"]
        rng = ctx["rng"]
        qpos_sha = ctx["initial_qpos_sha256"]

        dyn_params = rand_pipeline.get_params("dynamics") or {}
        cam_params = rand_pipeline.get_params("camera") or {}
        expert = task.create_expert(world, scene, layout, dyn_params, init_meta, rng)

        if probe_transit_fov:
            rec: EvalTelemetryRecorder = TransitFovProbeRecorder(
                world,
                scene,
                layout,
                cfg,
                wrist_fovy_scale=float(cam_params.get("wrist_fovy_scale", 1.0)),
                margin_px=WRIST_FOV_MARGIN_PX,
                sim_t0=0.0,
            )
        else:
            rec = EvalTelemetryRecorder(
                world, scene, layout, render_size=cfg.embodiment.render_size, sim_t0=0.0
            )

        try:
            expert_ok, expert_reason = expert.execute(rec)
        except Exception as exc:
            expert_ok, expert_reason = False, f"Expert exception: {exc}"

        if not rec.time:
            emb = scene.embodiment
            cmd = emb.make_command(
                emb.get_arm_qpos(world),
                emb.width_to_closedness_norm(emb.get_gripper_width(world)),
            )
            rec.step_and_record(cmd, "abort", is_hold=False)

        verdict = task.verify(world, scene, layout, rec, expert_ok, expert_reason)
        fov_info = rec.fov_info if isinstance(rec, TransitFovProbeRecorder) else None
        target_obj = next(o for o in layout.objects if o.name == layout.target_name)
        base_obj = (
            next((o for o in layout.objects if o.name == layout.base_name), None)
            if layout.base_name
            else None
        )
        rec_id = (
            layout.receptacle.receptacle.receptacle_id
            if layout.receptacle is not None
            else None
        )
        return {
            "strict_success": bool(verdict.strict_success),
            "verdict_reason": verdict.reason,
            "prompt": layout.prompt,
            "initial_qpos_sha256": qpos_sha,
            "pose_regime": str(init_meta.get("pose_regime", "unknown")),
            "num_objects": len(layout.objects),
            "target_asset_id": target_obj.asset.asset_id,
            "target_description": target_obj.asset.description,
            "target_color": target_obj.asset.color,
            "target_max_dim_cm": round(float(np.max(target_obj.asset.half_extents) * 200.0), 2),
            "base_color": base_obj.asset.color if base_obj is not None else None,
            "base_max_dim_cm": (
                round(float(np.max(base_obj.asset.half_extents) * 200.0), 2)
                if base_obj is not None
                else None
            ),
            "object_descriptions": [o.asset.description for o in layout.objects],
            "receptacle_id": rec_id,
            "receptacle_type": receptacle_type_from_id(rec_id) if rec_id else None,
            "oracle_steps": len(rec.time),
            "fov_info": fov_info,
            "embodiment": cfg.embodiment.name,
        }


def _proportional_quotas(total: int, weights: tuple[float, ...]) -> list[int]:
    """Split ``total`` deterministically across buckets according to ``weights``."""
    raw = [total * w for w in weights]
    counts = [int(np.floor(x)) for x in raw]
    rem = total - sum(counts)
    fracs = sorted(range(len(weights)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in range(rem):
        counts[fracs[i]] += 1
    return counts


def _make_ood_procedural_pick_overrides(slot_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    color = OOD_COLOR_ORDER[slot_idx % len(OOD_COLOR_ORDER)]
    rgb = OOD_COLOR_RGB[color]
    extreme_dims_pool: tuple[tuple[str, tuple[float, float, float]], ...] = (
        ("cuboid", (0.046, 0.036, 0.013)),  # flat thin slab
        ("cube", (0.016, 0.016, 0.016)),  # tiny cube
        ("cuboid", (0.017, 0.054, 0.017)),  # slender bar
        ("cylinder", (0.020, 0.020, 0.015)),  # small squat cylinder
    )
    shape, dims = extreme_dims_pool[(slot_idx // len(OOD_COLOR_ORDER)) % len(extreme_dims_pool)]
    is_harsh = (slot_idx % 2) == 1
    if is_harsh:
        diff_scale = round(1.42 + 0.08 * ((slot_idx // 2) % 4), 3)
        amb_scale = 0.28
        lighting = {
            "mode": "harsh",
            "diffuse_scale": diff_scale,
            "ambient_scale": amb_scale,
            "cast_shadow": True,
        }
    else:
        diff_scale = round(0.32 + 0.04 * ((slot_idx // 2) % 4), 3)
        amb_scale = 0.10
        lighting = {
            "mode": "dim",
            "diffuse_scale": diff_scale,
            "ambient_scale": amb_scale,
            "cast_shadow": False,
        }
    tex_kind = OOD_PROCEDURAL_TEXTURES[slot_idx % len(OOD_PROCEDURAL_TEXTURES)]
    tint = OOD_TABLE_TINTS[slot_idx % len(OOD_TABLE_TINTS)]
    overrides = {
        "camera_roll_deg": {"primary": [-5.0, 5.0], "aux": [-5.0, 5.0]},
        "num_distractors_range": [2, 3],
        "ood_block_specs": [
            {
                "index": 0,
                "color": color,
                "rgb": list(rgb),
                "shape": shape,
                "dimensions_m": list(dims),
                "include_size_in_desc": False,
                "asset_id_suffix": "_ood",
            }
        ],
        "ood_texture": {
            "prefer_real": False,
            "procedural_kind": tex_kind,
            "table_tint": list(tint),
        },
        "ood_lighting": lighting,
    }
    tags = {
        "sub_bucket": "ood_procedural_visual",
        "ood_color": color,
        "ood_shape": shape,
        "lighting_mode": lighting["mode"],
        "texture_kind": tex_kind,
    }
    return overrides, tags


def _generate_pick_id_suite(
    count: int,
    *,
    master_seed: int,
    embodiment: str | None,
    asset_overrides: dict[str, Any] | None,
    reserved_seeds: frozenset[int],
    stats: dict[str, Any],
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    suite_idx = SUITE_INDEX["pick_id"]
    regimes = ("home_exact", "high_continuous", "above_object_continuous")
    quotas = dict(zip(regimes, _proportional_quotas(count, (0.20, 0.60, 0.20)), strict=True))
    filled: dict[str, list[dict[str, Any]]] = {r: [] for r in regimes}
    overrides = {"camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]}}

    attempt = 0
    max_attempts = max(200, count * 20)
    while sum(len(v) for v in filled.values()) < count and attempt < max_attempts:
        seed = derive_episode_seed(master_seed, suite_idx, 0, attempt)
        attempt += 1
        if seed in reserved_seeds:
            continue
        stub = {
            "case_id": f"pick_id_cand_{attempt}",
            "suite": "pick_id",
            "preset_name": SUITE_PRESET["pick_id"],
            "embodiment": embodiment,
            "episode_seed": seed,
            "eval_overrides": overrides,
        }
        res = _run_oracle_candidate(stub, asset_overrides=asset_overrides)
        regime = res["pose_regime"]
        if not res["strict_success"] or regime not in quotas:
            continue
        if len(filled[regime]) >= quotas[regime]:
            continue
        filled[regime].append(
            {
                "suite": "pick_id",
                "preset_name": SUITE_PRESET["pick_id"],
                "embodiment": res["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["pick_id"],
                "prompt": res["prompt"],
                "initial_qpos_sha256": res["initial_qpos_sha256"],
                "eval_overrides": overrides,
                "tags": {
                    "pose_regime": regime,
                    "target_asset_id": res["target_asset_id"],
                    "target_description": res["target_description"],
                    "num_distractors": max(0, res["num_objects"] - 1),
                    "oracle_steps": res["oracle_steps"],
                },
            }
        )

    cases: list[dict[str, Any]] = []
    for r in regimes:
        cases.extend(filled[r])
    if len(cases) < count:
        filled_counts = {k: len(v) for k, v in filled.items()}
        raise RuntimeError(
            f"pick_id generated only {len(cases)}/{count} cases after {attempt} attempts "
            f"(filled={filled_counts})"
        )
    for idx, case in enumerate(cases):
        case["case_id"] = f"pick_id_{idx:03d}"
    stats["pick_id"] = {
        "target": count,
        "generated": len(cases),
        "attempts": attempt,
        "by_pose_regime": {r: len(filled[r]) for r in regimes},
    }
    return cases


def _generate_pick_ood_suite(
    count: int,
    *,
    master_seed: int,
    embodiment: str | None,
    asset_overrides: dict[str, Any] | None,
    reserved_seeds: frozenset[int],
    stats: dict[str, Any],
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    suite_idx = SUITE_INDEX["pick_ood"]
    cfg_probe = get_preset(SUITE_PRESET["pick_ood"]) if embodiment is None else get_preset(SUITE_PRESET["pick_ood"], embodiment=embodiment)
    _apply_cfg_overrides(cfg_probe, {}, asset_overrides=asset_overrides, egl=False)
    eval_loader = MeshObjectLoader(
        cfg_probe.task.assets_json_path,
        cfg_probe.embodiment.max_graspable_width_m,
        split="eval",
    )
    eval_assets = eval_loader.assets

    # Default 60 split: 24 ood_eval_mesh + 16 ood_procedural_visual + 20 target_switch (10 pairs).
    if count == 60:
        n_eval_mesh, n_proc_vis, n_switch_pairs = 24, 16, 10
    else:
        n_switch_pairs = max(1, round(count * (20 / 60.0) / 2)) if count >= 2 else 0
        rem = max(0, count - 2 * n_switch_pairs)
        n_eval_mesh = min(rem, round(rem * 0.6)) if eval_assets else 0
        n_proc_vis = rem - n_eval_mesh

    if not eval_assets:
        n_proc_vis += n_eval_mesh
        n_eval_mesh = 0

    cases: list[dict[str, Any]] = []
    reallocations: list[dict[str, Any]] = []
    total_attempts = 0
    used_seeds: set[int] = set()

    # (a) ood_eval_mesh: round-robin across graspable eval assets, 60-attempt retry budget per slot.
    for slot_idx in range(n_eval_mesh):
        primary_asset = eval_assets[slot_idx % len(eval_assets)]
        candidate_assets = [primary_asset] + [
            a for a in eval_assets if a.asset_id != primary_asset.asset_id
        ]
        found_case: dict[str, Any] | None = None
        for asset_try_idx, asset in enumerate(candidate_assets):
            overrides = {
                "camera_roll_deg": {"primary": [-5.0, 5.0], "aux": [-5.0, 5.0]},
                "num_distractors_range": [2, 3],
                "target_eval_asset_id": asset.asset_id,
            }
            for att in range(MAX_ATTEMPTS_OOD_EVAL_MESH):
                total_attempts += 1
                seed = derive_episode_seed(
                    master_seed, suite_idx, 100 + slot_idx, asset_try_idx * MAX_ATTEMPTS_OOD_EVAL_MESH + att
                )
                if seed in reserved_seeds or seed in used_seeds:
                    continue
                stub = {
                    "case_id": f"pick_ood_mesh_{slot_idx}",
                    "suite": "pick_ood",
                    "preset_name": SUITE_PRESET["pick_ood"],
                    "embodiment": embodiment,
                    "episode_seed": seed,
                    "eval_overrides": overrides,
                }
                res = _run_oracle_candidate(stub, asset_overrides=asset_overrides)
                if not res["strict_success"]:
                    continue
                used_seeds.add(seed)
                if asset.asset_id != primary_asset.asset_id:
                    reallocations.append(
                        {
                            "slot_idx": slot_idx,
                            "requested_asset_id": primary_asset.asset_id,
                            "assigned_asset_id": asset.asset_id,
                            "reason": f"Failed {MAX_ATTEMPTS_OOD_EVAL_MESH} attempts for {primary_asset.asset_id}",
                        }
                    )
                found_case = {
                    "suite": "pick_ood",
                    "preset_name": SUITE_PRESET["pick_ood"],
                    "embodiment": res["embodiment"],
                    "episode_seed": seed,
                    "max_steps": SUITE_MAX_STEPS["pick_ood"],
                    "prompt": res["prompt"],
                    "initial_qpos_sha256": res["initial_qpos_sha256"],
                    "eval_overrides": overrides,
                    "tags": {
                        "sub_bucket": "ood_eval_mesh",
                        "pose_regime": res["pose_regime"],
                        "target_asset_id": asset.asset_id,
                        "target_description": res["target_description"],
                        "num_distractors": max(0, res["num_objects"] - 1),
                        "oracle_steps": res["oracle_steps"],
                    },
                }
                break
            if found_case is not None:
                break
        if found_case is None:
            raise RuntimeError(f"pick_ood ood_eval_mesh slot {slot_idx} failed across all eval assets")
        cases.append(found_case)

    # (b) ood_procedural_visual
    for slot_idx in range(n_proc_vis):
        overrides, extra_tags = _make_ood_procedural_pick_overrides(slot_idx)
        found_case = None
        for att in range(80):
            total_attempts += 1
            seed = derive_episode_seed(master_seed, suite_idx, 200 + slot_idx, att)
            if seed in reserved_seeds or seed in used_seeds:
                continue
            stub = {
                "case_id": f"pick_ood_proc_{slot_idx}",
                "suite": "pick_ood",
                "preset_name": SUITE_PRESET["pick_ood"],
                "embodiment": embodiment,
                "episode_seed": seed,
                "eval_overrides": overrides,
            }
            res = _run_oracle_candidate(stub, asset_overrides=asset_overrides)
            if not res["strict_success"]:
                continue
            used_seeds.add(seed)
            found_case = {
                "suite": "pick_ood",
                "preset_name": SUITE_PRESET["pick_ood"],
                "embodiment": res["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["pick_ood"],
                "prompt": res["prompt"],
                "initial_qpos_sha256": res["initial_qpos_sha256"],
                "eval_overrides": overrides,
                "tags": {
                    **extra_tags,
                    "pose_regime": res["pose_regime"],
                    "target_asset_id": res["target_asset_id"],
                    "target_description": res["target_description"],
                    "num_distractors": max(0, res["num_objects"] - 1),
                    "oracle_steps": res["oracle_steps"],
                },
            }
            break
        if found_case is None:
            raise RuntimeError(f"pick_ood ood_procedural_visual slot {slot_idx} failed after 80 attempts")
        cases.append(found_case)

    # (c) target_switch pairs: identical physical scene, tier_weights=(0.25, 0.75, 0.0), both targets oracle-verified.
    for pair_idx in range(n_switch_pairs):
        pair_id = f"pick_ood_pair_{pair_idx:02d}"
        base_overrides = {
            "camera_roll_deg": {"primary": [-5.0, 5.0], "aux": [-5.0, 5.0]},
            "tier_weights": [0.25, 0.75, 0.0],
            "num_distractors_range": [2, 3],
        }
        found_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        for att in range(120):
            total_attempts += 1
            seed = derive_episode_seed(master_seed, suite_idx, 300 + pair_idx, att)
            if seed in reserved_seeds or seed in used_seeds:
                continue
            ov_a = {**base_overrides, "target_object_index": 0}
            ov_b = {**base_overrides, "target_object_index": 1}
            res_a = _run_oracle_candidate(
                {
                    "case_id": f"{pair_id}_a",
                    "suite": "pick_ood",
                    "preset_name": SUITE_PRESET["pick_ood"],
                    "embodiment": embodiment,
                    "episode_seed": seed,
                    "eval_overrides": ov_a,
                },
                asset_overrides=asset_overrides,
            )
            if (
                not res_a["strict_success"]
                or res_a["num_objects"] < 2
                or res_a["pose_regime"] == "above_object_continuous"
            ):
                continue
            descs = res_a["object_descriptions"]
            if descs[0].casefold() == descs[1].casefold():
                continue

            res_b = _run_oracle_candidate(
                {
                    "case_id": f"{pair_id}_b",
                    "suite": "pick_ood",
                    "preset_name": SUITE_PRESET["pick_ood"],
                    "embodiment": embodiment,
                    "episode_seed": seed,
                    "eval_overrides": ov_b,
                },
                asset_overrides=asset_overrides,
            )
            if not res_b["strict_success"]:
                continue
            if res_a["initial_qpos_sha256"] != res_b["initial_qpos_sha256"]:
                continue
            if res_a["prompt"] == res_b["prompt"]:
                continue

            used_seeds.add(seed)
            case_a = {
                "suite": "pick_ood",
                "preset_name": SUITE_PRESET["pick_ood"],
                "embodiment": res_a["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["pick_ood"],
                "prompt": res_a["prompt"],
                "initial_qpos_sha256": res_a["initial_qpos_sha256"],
                "eval_overrides": ov_a,
                "tags": {
                    "sub_bucket": "target_switch",
                    "pair_id": pair_id,
                    "pair_role": "a",
                    "target_object_index": 0,
                    "pose_regime": res_a["pose_regime"],
                    "target_asset_id": res_a["target_asset_id"],
                    "target_description": res_a["target_description"],
                    "partner_description": res_b["target_description"],
                    "num_distractors": max(0, res_a["num_objects"] - 1),
                    "oracle_steps": res_a["oracle_steps"],
                },
            }
            case_b = {
                "suite": "pick_ood",
                "preset_name": SUITE_PRESET["pick_ood"],
                "embodiment": res_b["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["pick_ood"],
                "prompt": res_b["prompt"],
                "initial_qpos_sha256": res_b["initial_qpos_sha256"],
                "eval_overrides": ov_b,
                "tags": {
                    "sub_bucket": "target_switch",
                    "pair_id": pair_id,
                    "pair_role": "b",
                    "target_object_index": 1,
                    "pose_regime": res_b["pose_regime"],
                    "target_asset_id": res_b["target_asset_id"],
                    "target_description": res_b["target_description"],
                    "partner_description": res_a["target_description"],
                    "num_distractors": max(0, res_b["num_objects"] - 1),
                    "oracle_steps": res_b["oracle_steps"],
                },
            }
            found_pair = (case_a, case_b)
            break
        if found_pair is None:
            raise RuntimeError(f"pick_ood target_switch pair {pair_idx} failed after 120 attempts")
        cases.extend(found_pair)

    for idx, case in enumerate(cases):
        case["case_id"] = f"pick_ood_{idx:03d}"

    stats["pick_ood"] = {
        "target": count,
        "generated": len(cases),
        "attempts": total_attempts,
        "by_sub_bucket": dict(Counter(c["tags"]["sub_bucket"] for c in cases)),
        "by_target_asset": dict(
            Counter(
                c["tags"]["target_asset_id"]
                for c in cases
                if c["tags"]["sub_bucket"] == "ood_eval_mesh"
            )
        ),
        "ood_eval_mesh_reallocations": reallocations,
    }
    return cases


def _make_pnp_ood_overrides(
    attempt_idx: int, eval_assets: list[ObjectAsset]
) -> dict[str, Any]:
    tex_kind = OOD_PROCEDURAL_TEXTURES[attempt_idx % len(OOD_PROCEDURAL_TEXTURES)]
    tint = OOD_TABLE_TINTS[attempt_idx % len(OOD_TABLE_TINTS)]
    is_harsh = (attempt_idx % 2) == 1
    lighting = (
        {"mode": "harsh", "diffuse_scale": 1.52, "ambient_scale": 0.28, "cast_shadow": True}
        if is_harsh
        else {"mode": "dim", "diffuse_scale": 0.38, "ambient_scale": 0.11, "cast_shadow": False}
    )
    overrides: dict[str, Any] = {
        "camera_roll_deg": {"primary": [-5.0, 5.0], "aux": [-5.0, 5.0]},
        "ood_texture": {
            "prefer_real": False,
            "procedural_kind": tex_kind,
            "table_tint": list(tint),
        },
        "ood_lighting": lighting,
    }
    small_eval_assets = [
        a for a in eval_assets if float(2.0 * max(a.half_extents[0], a.half_extents[1])) <= 0.075
    ]
    if small_eval_assets and (attempt_idx % 2 == 0):
        asset = small_eval_assets[(attempt_idx // 2) % len(small_eval_assets)]
        overrides["target_eval_asset_id"] = asset.asset_id
    else:
        color = OOD_COLOR_ORDER[attempt_idx % len(OOD_COLOR_ORDER)]
        rgb = OOD_COLOR_RGB[color]
        overrides["ood_block_specs"] = [
            {
                "index": 0,
                "color": color,
                "rgb": list(rgb),
                "shape": "cube" if (attempt_idx % 3 != 0) else "cuboid",
                "dimensions_m": [0.032, 0.032, 0.032]
                if (attempt_idx % 3 != 0)
                else [0.026, 0.044, 0.022],
                "include_size_in_desc": False,
                "asset_id_suffix": "_pnp_ood",
            }
        ]
    return overrides


def _generate_pnp_suite(
    count: int,
    *,
    master_seed: int,
    embodiment: str | None,
    asset_overrides: dict[str, Any] | None,
    reserved_seeds: frozenset[int],
    stats: dict[str, Any],
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    suite_idx = SUITE_INDEX["pnp"]
    cfg_probe = get_preset(SUITE_PRESET["pnp"]) if embodiment is None else get_preset(SUITE_PRESET["pnp"], embodiment=embodiment)
    _apply_cfg_overrides(cfg_probe, {}, asset_overrides=asset_overrides, egl=False)
    eval_assets = MeshObjectLoader(
        cfg_probe.task.assets_json_path,
        cfg_probe.embodiment.max_graspable_width_m,
        split="eval",
    ).assets

    n_in = count // 2
    n_out = count - n_in
    fov_targets = {"wrist_fov_in": n_in, "wrist_fov_out": n_out}
    # Within each FOV stratum: 2/3 ID, 1/3 OOD; across 5 receptacle types: equal quotas when count==60 (6 each per FOV).
    split_targets: dict[tuple[str, str], int] = {}
    rec_targets: dict[tuple[str, str], int] = {}
    for fov_lbl, f_tot in fov_targets.items():
        n_id = round(f_tot * (2.0 / 3.0)) if f_tot >= 2 else f_tot
        n_ood = f_tot - n_id
        split_targets[(fov_lbl, "id")] = n_id
        split_targets[(fov_lbl, "ood")] = n_ood
        per_rec = _proportional_quotas(f_tot, tuple([1.0 / len(RECEPTACLE_TYPES)] * len(RECEPTACLE_TYPES)))
        for rtype, rq in zip(RECEPTACLE_TYPES, per_rec, strict=True):
            rec_targets[(fov_lbl, rtype)] = rq

    split_filled: Counter[tuple[str, str]] = Counter()
    rec_filled: Counter[tuple[str, str]] = Counter()
    cases: list[dict[str, Any]] = []
    used_seeds: set[int] = set()
    ambiguous_rejected = 0

    id_overrides = {"camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]}}

    # Phase A: Fill ID cases first, then OOD cases (each strictly respecting FOV & receptacle quotas).
    total_attempts = 0
    for split_name in ("id", "ood"):
        need_total = split_targets[("wrist_fov_in", split_name)] + split_targets[("wrist_fov_out", split_name)]
        if need_total <= 0:
            continue
        split_att = 0
        max_split_attempts = max(400, need_total * 45)
        relax_rec_after = int(max_split_attempts * 0.70)
        while (
            split_filled[("wrist_fov_in", split_name)] + split_filled[("wrist_fov_out", split_name)]
            < need_total
            and split_att < max_split_attempts
        ):
            seed = derive_episode_seed(
                master_seed, suite_idx, 0 if split_name == "id" else 1, split_att
            )
            split_att += 1
            total_attempts += 1
            if seed in reserved_seeds or seed in used_seeds:
                continue

            overrides = (
                id_overrides
                if split_name == "id"
                else _make_pnp_ood_overrides(split_att, eval_assets)
            )
            stub = {
                "case_id": f"pnp_{split_name}_{split_att}",
                "suite": "pnp",
                "preset_name": SUITE_PRESET["pnp"],
                "embodiment": embodiment,
                "episode_seed": seed,
                "eval_overrides": overrides,
            }
            res = _run_oracle_candidate(
                stub, asset_overrides=asset_overrides, probe_transit_fov=True
            )
            if not res["strict_success"]:
                continue
            fov = res["fov_info"]
            if fov is None or fov["label"] not in ("wrist_fov_in", "wrist_fov_out"):
                ambiguous_rejected += 1
                continue
            fov_lbl = str(fov["label"])
            if split_filled[(fov_lbl, split_name)] >= split_targets[(fov_lbl, split_name)]:
                continue
            rtype = str(res["receptacle_type"] or "other")
            if split_att <= relax_rec_after and rtype in RECEPTACLE_TYPES:
                if rec_filled[(fov_lbl, rtype)] >= rec_targets[(fov_lbl, rtype)]:
                    continue

            used_seeds.add(seed)
            split_filled[(fov_lbl, split_name)] += 1
            rec_filled[(fov_lbl, rtype)] += 1
            cases.append(
                {
                    "suite": "pnp",
                    "preset_name": SUITE_PRESET["pnp"],
                    "embodiment": res["embodiment"],
                    "episode_seed": seed,
                    "max_steps": SUITE_MAX_STEPS["pnp"],
                    "prompt": res["prompt"],
                    "initial_qpos_sha256": res["initial_qpos_sha256"],
                    "eval_overrides": overrides,
                    "tags": {
                        "split": split_name,
                        "fov_stratum": fov_lbl,
                        "receptacle_in_wrist_fov_at_transit": bool(
                            fov["receptacle_in_wrist_fov_at_transit"]
                        ),
                        "transit_fov_margin_px": fov["margin_px"],
                        "transit_center_uv_px": fov["center_uv_px"],
                        "receptacle_type": rtype,
                        "receptacle_id": res["receptacle_id"],
                        "pose_regime": res["pose_regime"],
                        "target_asset_id": res["target_asset_id"],
                        "target_description": res["target_description"],
                        "num_distractors": max(0, res["num_objects"] - 1),
                        "oracle_steps": res["oracle_steps"],
                    },
                }
            )

    if len(cases) < count:
        raise RuntimeError(
            f"pnp generated only {len(cases)}/{count} cases after {total_attempts} attempts "
            f"(split_filled={dict(split_filled)}, ambiguous_rejected={ambiguous_rejected})"
        )
    # Deterministic order: wrist_fov_out first, then wrist_fov_in, then split id -> ood
    cases.sort(
        key=lambda c: (
            0 if c["tags"]["fov_stratum"] == "wrist_fov_out" else 1,
            0 if c["tags"]["split"] == "id" else 1,
            c["tags"]["receptacle_type"],
            c["episode_seed"],
        )
    )
    for idx, case in enumerate(cases):
        case["case_id"] = f"pnp_{idx:03d}"

    stats["pnp"] = {
        "target": count,
        "generated": len(cases),
        "attempts": total_attempts,
        "ambiguous_fov_rejected": ambiguous_rejected,
        "by_fov_stratum": dict(Counter(c["tags"]["fov_stratum"] for c in cases)),
        "by_split": dict(Counter(c["tags"]["split"] for c in cases)),
        "by_receptacle_type": dict(Counter(c["tags"]["receptacle_type"] for c in cases)),
    }
    return cases


def _make_stacking_precision_overrides(slot_idx: int) -> dict[str, Any]:
    palette_names = list(BLOCK_COLOR_PALETTE.keys())
    top_color = palette_names[(slot_idx * 2) % len(palette_names)]
    base_color = palette_names[(slot_idx * 2 + 3) % len(palette_names)]
    base_sizes = (0.032, 0.034, 0.030, 0.035)
    top_sizes = (0.022, 0.024, 0.020, 0.025)
    bw = base_sizes[slot_idx % len(base_sizes)]
    tw = top_sizes[slot_idx % len(top_sizes)]
    return {
        "camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]},
        "ood_block_specs": [
            {
                "index": 0,
                "color": top_color,
                "rgb": list(BLOCK_COLOR_PALETTE[top_color]),
                "shape": "cube",
                "dimensions_m": [tw, tw, tw],
                "include_size_in_desc": False,
                "asset_id_suffix": "_prec_top",
            },
            {
                "index": 1,
                "color": base_color,
                "rgb": list(BLOCK_COLOR_PALETTE[base_color]),
                "shape": "cube",
                "dimensions_m": [bw, bw, bw],
                "include_size_in_desc": False,
                "asset_id_suffix": "_prec_base",
            },
        ],
    }


def _make_stacking_ood_visual_overrides(slot_idx: int) -> dict[str, Any]:
    top_color = OOD_COLOR_ORDER[slot_idx % len(OOD_COLOR_ORDER)]
    base_color = OOD_COLOR_ORDER[(slot_idx + 1) % len(OOD_COLOR_ORDER)]
    tex_kind = OOD_PROCEDURAL_TEXTURES[slot_idx % len(OOD_PROCEDURAL_TEXTURES)]
    tint = OOD_TABLE_TINTS[slot_idx % len(OOD_TABLE_TINTS)]
    is_harsh = (slot_idx % 2) == 0
    lighting = (
        {"mode": "harsh", "diffuse_scale": 1.58, "ambient_scale": 0.26, "cast_shadow": True}
        if is_harsh
        else {"mode": "dim", "diffuse_scale": 0.36, "ambient_scale": 0.10, "cast_shadow": False}
    )
    return {
        "camera_roll_deg": {"primary": [-5.0, 5.0], "aux": [-5.0, 5.0]},
        "num_distractors_range": [2, 3],
        "ood_block_specs": [
            {
                "index": 0,
                "color": top_color,
                "rgb": list(OOD_COLOR_RGB[top_color]),
                "shape": "cube",
                "dimensions_m": [0.032, 0.032, 0.032],
                "include_size_in_desc": False,
                "asset_id_suffix": "_ood_top",
            },
            {
                "index": 1,
                "color": base_color,
                "rgb": list(OOD_COLOR_RGB[base_color]),
                "shape": "cube",
                "dimensions_m": [0.048, 0.048, 0.044],
                "include_size_in_desc": False,
                "asset_id_suffix": "_ood_base",
            },
        ],
        "ood_texture": {
            "prefer_real": False,
            "procedural_kind": tex_kind,
            "table_tint": list(tint),
        },
        "ood_lighting": lighting,
    }


def _generate_stacking_suite(
    count: int,
    *,
    master_seed: int,
    embodiment: str | None,
    asset_overrides: dict[str, Any] | None,
    reserved_seeds: frozenset[int],
    stats: dict[str, Any],
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    suite_idx = SUITE_INDEX["stacking"]
    if count == 40:
        n_id_same, n_id_cross, n_prec, n_vis = 4, 20, 8, 8
    else:
        n_id, n_prec, n_vis = _proportional_quotas(count, (0.60, 0.20, 0.20))
        n_id_same = max(1, round(n_id * (4.0 / 24.0))) if n_id >= 4 else 0
        n_id_cross = n_id - n_id_same

    cases: list[dict[str, Any]] = []
    used_seeds: set[int] = set()
    total_attempts = 0

    # 1. ID cases (same-color size disambiguation + cross-color)
    id_overrides = {"camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]}}
    id_same_cases: list[dict[str, Any]] = []
    id_cross_cases: list[dict[str, Any]] = []
    att = 0
    max_id_att = max(250, (n_id_same + n_id_cross) * 25)
    while (len(id_same_cases) < n_id_same or len(id_cross_cases) < n_id_cross) and att < max_id_att:
        seed = derive_episode_seed(master_seed, suite_idx, 0, att)
        att += 1
        total_attempts += 1
        if seed in reserved_seeds or seed in used_seeds:
            continue
        res = _run_oracle_candidate(
            {
                "case_id": f"stack_id_{att}",
                "suite": "stacking",
                "preset_name": SUITE_PRESET["stacking"],
                "embodiment": embodiment,
                "episode_seed": seed,
                "eval_overrides": id_overrides,
            },
            asset_overrides=asset_overrides,
        )
        if not res["strict_success"]:
            continue
        same_color = bool(res["target_color"] == res["base_color"])
        if same_color and len(id_same_cases) >= n_id_same:
            continue
        if (not same_color) and len(id_cross_cases) >= n_id_cross:
            continue
        used_seeds.add(seed)
        entry = {
            "suite": "stacking",
            "preset_name": SUITE_PRESET["stacking"],
            "embodiment": res["embodiment"],
            "episode_seed": seed,
            "max_steps": SUITE_MAX_STEPS["stacking"],
            "prompt": res["prompt"],
            "initial_qpos_sha256": res["initial_qpos_sha256"],
            "eval_overrides": id_overrides,
            "tags": {
                "split": "id",
                "same_color_disambig": same_color,
                "top_max_dim_cm": res["target_max_dim_cm"],
                "base_max_dim_cm": res["base_max_dim_cm"],
                "pose_regime": res["pose_regime"],
                "num_distractors": max(0, res["num_objects"] - 2),
                "oracle_steps": res["oracle_steps"],
            },
        }
        if same_color:
            id_same_cases.append(entry)
        else:
            id_cross_cases.append(entry)

    cases.extend(id_same_cases)
    cases.extend(id_cross_cases)

    # 2. ood_precision (top <= 2.5cm, base <= 3.5cm)
    for slot_idx in range(n_prec):
        overrides = _make_stacking_precision_overrides(slot_idx)
        found = None
        for p_att in range(80):
            total_attempts += 1
            seed = derive_episode_seed(master_seed, suite_idx, 100 + slot_idx, p_att)
            if seed in reserved_seeds or seed in used_seeds:
                continue
            res = _run_oracle_candidate(
                {
                    "case_id": f"stack_prec_{slot_idx}",
                    "suite": "stacking",
                    "preset_name": SUITE_PRESET["stacking"],
                    "embodiment": embodiment,
                    "episode_seed": seed,
                    "eval_overrides": overrides,
                },
                asset_overrides=asset_overrides,
            )
            if not res["strict_success"]:
                continue
            used_seeds.add(seed)
            found = {
                "suite": "stacking",
                "preset_name": SUITE_PRESET["stacking"],
                "embodiment": res["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["stacking"],
                "prompt": res["prompt"],
                "initial_qpos_sha256": res["initial_qpos_sha256"],
                "eval_overrides": overrides,
                "tags": {
                    "split": "ood_precision",
                    "same_color_disambig": False,
                    "top_max_dim_cm": res["target_max_dim_cm"],
                    "base_max_dim_cm": res["base_max_dim_cm"],
                    "pose_regime": res["pose_regime"],
                    "num_distractors": max(0, res["num_objects"] - 2),
                    "oracle_steps": res["oracle_steps"],
                },
            }
            break
        if found is None:
            raise RuntimeError(f"stacking ood_precision slot {slot_idx} failed after 80 attempts")
        cases.append(found)

    # 3. ood_visual (OOD colors + high distractors + OOD lighting/texture + roll)
    for slot_idx in range(n_vis):
        overrides = _make_stacking_ood_visual_overrides(slot_idx)
        found = None
        for v_att in range(80):
            total_attempts += 1
            seed = derive_episode_seed(master_seed, suite_idx, 200 + slot_idx, v_att)
            if seed in reserved_seeds or seed in used_seeds:
                continue
            res = _run_oracle_candidate(
                {
                    "case_id": f"stack_vis_{slot_idx}",
                    "suite": "stacking",
                    "preset_name": SUITE_PRESET["stacking"],
                    "embodiment": embodiment,
                    "episode_seed": seed,
                    "eval_overrides": overrides,
                },
                asset_overrides=asset_overrides,
            )
            if not res["strict_success"]:
                continue
            used_seeds.add(seed)
            found = {
                "suite": "stacking",
                "preset_name": SUITE_PRESET["stacking"],
                "embodiment": res["embodiment"],
                "episode_seed": seed,
                "max_steps": SUITE_MAX_STEPS["stacking"],
                "prompt": res["prompt"],
                "initial_qpos_sha256": res["initial_qpos_sha256"],
                "eval_overrides": overrides,
                "tags": {
                    "split": "ood_visual",
                    "same_color_disambig": False,
                    "top_max_dim_cm": res["target_max_dim_cm"],
                    "base_max_dim_cm": res["base_max_dim_cm"],
                    "lighting_mode": overrides["ood_lighting"]["mode"],
                    "texture_kind": overrides["ood_texture"]["procedural_kind"],
                    "pose_regime": res["pose_regime"],
                    "num_distractors": max(0, res["num_objects"] - 2),
                    "oracle_steps": res["oracle_steps"],
                },
            }
            break
        if found is None:
            raise RuntimeError(f"stacking ood_visual slot {slot_idx} failed after 80 attempts")
        cases.append(found)

    if len(cases) < count:
        raise RuntimeError(f"stacking generated only {len(cases)}/{count} cases after {total_attempts} attempts")

    for idx, case in enumerate(cases):
        case["case_id"] = f"stacking_{idx:03d}"

    stats["stacking"] = {
        "target": count,
        "generated": len(cases),
        "attempts": total_attempts,
        "by_split": dict(Counter(c["tags"]["split"] for c in cases)),
        "id_same_color": len(id_same_cases),
    }
    return cases


def generate_panel(
    *,
    master_seed: int = MASTER_SEED,
    suites: tuple[str, ...] | list[str] = SUITE_ORDER,
    suite_counts: dict[str, int] | None = None,
    embodiment: str | None = None,
    asset_overrides: dict[str, Any] | None = None,
    max_attempts_per_train_seed: int = 30000,
    include_timestamp: bool = True,
) -> dict[str, Any]:
    """Generate a deterministic, oracle-verified multi-suite benchmark panel dictionary."""
    counts = dict(DEFAULT_SUITE_COUNTS)
    if suite_counts is not None:
        counts.update({str(k): int(v) for k, v in suite_counts.items()})

    selected_suites = [s for s in SUITE_ORDER if s in suites]
    unknown = [s for s in suites if s not in SUITE_INDEX]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}; expected subset of {SUITE_ORDER}")

    reserved = (
        reserved_train_seed_set(max_attempts_per_train_seed)
        if max_attempts_per_train_seed > 0
        else frozenset()
    )
    gen_stats: dict[str, Any] = {}
    all_cases: list[dict[str, Any]] = []

    generators = {
        "pick_id": _generate_pick_id_suite,
        "pick_ood": _generate_pick_ood_suite,
        "pnp": _generate_pnp_suite,
        "stacking": _generate_stacking_suite,
    }
    for suite in selected_suites:
        suite_cases = generators[suite](
            counts[suite],
            master_seed=master_seed,
            embodiment=embodiment,
            asset_overrides=asset_overrides,
            reserved_seeds=reserved,
            stats=gen_stats,
        )
        all_cases.extend(suite_cases)

    assert_panel_seed_isolation(
        all_cases, max_attempts_per_train_seed=max_attempts_per_train_seed
    )

    payload: dict[str, Any] = {
        "schema_version": PANEL_SCHEMA_VERSION,
        "master_seed": int(master_seed),
        "suites": selected_suites,
        "suite_counts": {s: sum(1 for c in all_cases if c["suite"] == s) for s in selected_suites},
        "total_cases": len(all_cases),
        "reserved_train_seeds": sorted(RESERVED_TRAIN_SEEDS),
        "generation_stats": gen_stats,
        "cases": all_cases,
    }
    if include_timestamp:
        payload["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return payload


def save_panel(panel: dict[str, Any], output_path: str | Path) -> str:
    """Atomically write ``panel`` JSON and return its SHA-256 hex digest."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(panel, indent=2, sort_keys=False, allow_nan=False) + "\n").encode("utf-8")
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(target)
    return sha256_bytes(raw)


def load_panel(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load a frozen panel JSON file and return ``(panel_dict, panel_sha256)``."""
    raw = Path(path).read_bytes()
    return json.loads(raw.decode("utf-8")), sha256_bytes(raw)
