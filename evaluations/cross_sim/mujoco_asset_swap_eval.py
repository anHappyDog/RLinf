#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Single-variable MuJoCo asset-swap causal intervention evaluator (P1-7).

Keeps the exact ``vla_sim_datagen`` MuJoCo simulator (physics, FR3 + Robotiq
2F-85, cameras, lighting, table, IK controller, and lift-success criterion)
fixed while swapping only the target object to an unseen external MJCF asset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import contract  # noqa: E402
from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev  # noqa: E402
from evaluations.cross_sim import eval_three_module_closed_loop as e3m  # noqa: E402

_LAT_KEYS = ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
_TASK_SUITES = ("pick_d16", "rim_grasp_pick")
_GROUNDING_CHOICES = (
    "anchor_point",
    "oracle_role",
    "live_vlm_s",
    "shuffled_s",
    "t0_static_mask",
    "dynamic_mask",
    "anchor_4pt",
)
_ANCHOR_CHOICES = (
    "oracle_t0",
    "vllm_point",
    "none",
    "t0_static_mask",
    "per_step_mask",
    "dynamic_mask",
)
_CORNER_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
    dtype=np.float64,
)


def normalize_grounding_args(
    grounding_mode: str, anchor_source: str | None
) -> tuple[str, str]:
    """Map CLI grounding aliases to canonical ``RoPE3DClosedLoopAgent`` flags."""
    src = "per_step_mask" if anchor_source == "dynamic_mask" else anchor_source
    if grounding_mode == "dynamic_mask":
        if src not in (None, "per_step_mask"):
            raise ValueError(
                f"--grounding-mode dynamic_mask conflicts with --anchor-source {anchor_source!r}"
            )
        return "anchor_point", "per_step_mask"
    if grounding_mode == "t0_static_mask":
        if src not in (None, "t0_static_mask"):
            raise ValueError(
                f"--grounding-mode t0_static_mask conflicts with --anchor-source {anchor_source!r}"
            )
        return "anchor_point", "t0_static_mask"
    if grounding_mode == "anchor_4pt":
        return "anchor_point", src or "oracle_t0"
    return grounding_mode, src or "oracle_t0"


def _resolve_asset_file(raw_file: str, base_dir: Path, sub_dir: str | None) -> Path:
    p = Path(raw_file)
    if p.is_absolute():
        return p.resolve()
    if sub_dir:
        cand = (base_dir / sub_dir / p).resolve()
        if cand.is_file():
            return cand
    return (base_dir / p).resolve()


def _select_target_body(worldbody: ET.Element, body_name: str | None) -> ET.Element:
    if body_name is not None:
        found = worldbody.find(f".//body[@name='{body_name}']")
        if found is None:
            raise ValueError(f"Body {body_name!r} not found in MJCF <worldbody>")
        return found
    named_obj = worldbody.find(".//body[@name='object']")
    if named_obj is not None:
        return named_obj
    bodies = [b for b in worldbody.iter("body") if b.find("geom") is not None]
    for b in bodies:
        if b.get("name"):
            return b
    if not bodies:
        raise ValueError("MJCF <worldbody> contains no <body> with <geom> elements")
    bodies[0].set("name", "object")
    return bodies[0]


def _geom_world_points(model: mj.MjModel, data: mj.MjData, gid: int) -> np.ndarray:
    gtype = int(model.geom_type[gid])
    gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    grot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
        return verts @ grot.T + gpos
    sz = np.asarray(model.geom_size[gid], dtype=np.float64)
    if gtype == int(mj.mjtGeom.mjGEOM_BOX):
        ext = sz
    elif gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
        ext = np.array([sz[0], sz[0], sz[0]], dtype=np.float64)
    elif gtype == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        ext = sz
    elif gtype == int(mj.mjtGeom.mjGEOM_CYLINDER):
        ext = np.array([sz[0], sz[0], sz[1]], dtype=np.float64)
    elif gtype == int(mj.mjtGeom.mjGEOM_CAPSULE):
        ext = np.array([sz[0], sz[0], sz[1] + sz[0]], dtype=np.float64)
    else:
        r = float(model.geom_rbound[gid])
        ext = np.array([r, r, r], dtype=np.float64)
    return (_CORNER_SIGNS * ext) @ grot.T + gpos


def _descendant_body_ids(model: mj.MjModel, root_bid: int) -> set[int]:
    ids = {root_bid}
    for bid in range(1, int(model.nbody)):
        cur = bid
        while cur > 0:
            if cur == root_bid:
                ids.add(bid)
                break
            cur = int(model.body_parentid[cur])
    return ids


def normalize_and_measure_mjcf(
    asset_xml: Path,
    work_dir: Path,
    *,
    description: str | None = None,
    body_name: str | None = None,
) -> dict[str, Any]:
    """Normalize an external MJCF XML and measure exact local-frame bounds.

    Rewrites relative mesh/texture paths to absolute paths, zeroes the root
    object body offset, hides collision-only geoms into MuJoCo group 3 when
    visual-only geoms exist, and computes exact local bounding boxes from the
    compiled ``MjModel``.
    """
    src_xml = Path(asset_xml).expanduser().resolve()
    if not src_xml.is_file():
        raise FileNotFoundError(f"External MJCF asset XML not found: {src_xml}")
    base_dir = src_xml.parent
    tree = ET.parse(src_xml)
    root = tree.getroot()

    comp = root.find("compiler")
    asset_dir = comp.get("assetdir") if comp is not None else None
    mesh_dir = (comp.get("meshdir") if comp is not None else None) or asset_dir
    tex_dir = (comp.get("texturedir") if comp is not None else None) or asset_dir
    if comp is not None:
        for attr in ("assetdir", "meshdir", "texturedir"):
            comp.attrib.pop(attr, None)

    for asset_el in root.findall("asset"):
        for tag, sub in (
            ("mesh", mesh_dir),
            ("texture", tex_dir),
            ("skin", asset_dir),
            ("hfield", asset_dir),
        ):
            for el in asset_el.findall(tag):
                raw_f = el.get("file")
                if not raw_f:
                    continue
                resolved = _resolve_asset_file(raw_f, base_dir, sub)
                if not resolved.is_file():
                    raise FileNotFoundError(
                        f"Referenced MJCF {tag} file not found: {resolved} (from {src_xml})"
                    )
                el.set("file", str(resolved))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF XML has no <worldbody>: {src_xml}")
    obj_body = _select_target_body(worldbody, body_name)
    resolved_body_name = str(obj_body.get("name") or "object")
    obj_body.set("name", resolved_body_name)
    obj_body.set("pos", "0 0 0")

    geoms = list(obj_body.iter("geom"))
    if not geoms:
        raise ValueError(
            f"Body {resolved_body_name!r} in {src_xml} has no <geom> elements"
        )
    has_vis = any(
        g.get("contype") == "0" and g.get("conaffinity") == "0" for g in geoms
    )
    for g in geoms:
        is_vis = g.get("contype") == "0" and g.get("conaffinity") == "0"
        if has_vis and not is_vis:
            g.set("group", "3")
            g.set("rgba", "0 0 0 0")
            if g.get("conaffinity") != "0":
                g.set("conaffinity", "15")

    work_dir.mkdir(parents=True, exist_ok=True)
    norm_xml = work_dir / f"{src_xml.stem}_normalized.xml"
    tree.write(norm_xml, encoding="utf-8")

    model = mj.MjSpec.from_file(str(norm_xml)).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    root_bid = int(model.body(resolved_body_name).id)
    body_ids = _descendant_body_ids(model, root_bid)
    bpos = np.asarray(data.xpos[root_bid], dtype=np.float64)
    brot = np.asarray(data.xmat[root_bid], dtype=np.float64).reshape(3, 3)

    col_min, col_max = np.full(3, np.inf), np.full(3, -np.inf)
    vis_min, vis_max = np.full(3, np.inf), np.full(3, -np.inf)
    n_vis, n_col = 0, 0
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) not in body_ids:
            continue
        pts_local = (_geom_world_points(model, data, gid) - bpos) @ brot
        is_vis = (
            int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0
        )
        if is_vis:
            n_vis += 1
            vis_min = np.minimum(vis_min, pts_local.min(axis=0))
            vis_max = np.maximum(vis_max, pts_local.max(axis=0))
        else:
            n_col += 1
            col_min = np.minimum(col_min, pts_local.min(axis=0))
            col_max = np.maximum(col_max, pts_local.max(axis=0))

    if n_col == 0 and n_vis == 0:
        raise ValueError(f"Compiled body {resolved_body_name!r} has 0 geoms")
    bmin = np.minimum(
        col_min if n_col > 0 else vis_min, vis_min if n_vis > 0 else col_min
    )
    bmax = np.maximum(
        col_max if n_col > 0 else vis_max, vis_max if n_vis > 0 else col_max
    )
    span = bmax - bmin
    zmin_m = float(col_min[2]) if n_col > 0 else float(vis_min[2])
    total_mass = float(sum(model.body_mass[b] for b in body_ids))
    desc = (description or src_xml.stem.replace("_", " ")).strip()
    corners_xy = np.array(
        [[x, y] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1])],
        dtype=np.float64,
    )
    footprint_r = float(np.max(np.linalg.norm(corners_xy, axis=1)))
    return {
        "source_xml": str(src_xml),
        "normalized_xml": str(norm_xml),
        "asset_id": src_xml.stem,
        "asset_body": resolved_body_name,
        "description": desc,
        "mass_kg": round(total_mass, 5),
        "n_visual_geoms": n_vis,
        "n_collision_geoms": n_col,
        "zmin_m": round(zmin_m, 6),
        "bound_min_xyz_m": [round(float(v), 5) for v in bmin],
        "bound_max_xyz_m": [round(float(v), 5) for v in bmax],
        "span_xyz_m": [round(float(v), 5) for v in span],
        "footprint_radius_m": round(footprint_r, 5),
    }


def prepare_swapped_mjcf_asset(
    asset_xml: Path,
    work_dir: Path,
    *,
    description: str | None = None,
    body_name: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a ``vla_sim_datagen`` ``ObjectAsset`` and metadata from an MJCF XML."""
    e3m._ensure_vla_sim_datagen_importable()
    from vla_sim_datagen.scene.catalog import ObjectAsset, size_adjective

    meta = normalize_and_measure_mjcf(
        asset_xml, work_dir, description=description, body_name=body_name
    )
    bmin = np.asarray(meta["bound_min_xyz_m"], dtype=np.float64)
    bmax = np.asarray(meta["bound_max_xyz_m"], dtype=np.float64)
    span = bmax - bmin
    asset = ObjectAsset(
        asset_id=str(meta["asset_id"]),
        description=str(meta["description"]),
        color="custom",
        shape="mesh",
        category="swapped_asset",
        half_extents=0.5 * span,
        rgba=(0.5, 0.5, 0.5, 1.0),
        xml_path=str(meta["normalized_xml"]),
        asset_body=str(meta["asset_body"]),
        placement_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        bound_min_xyz=bmin,
        bound_max_xyz=bmax,
        zmin_m=float(meta["zmin_m"]),
        size_label=size_adjective(float(np.max(span))),
        is_procedural=False,
    )
    return asset, meta


def _extract_yaw_from_placement(obj: Any, surface: Any) -> float:
    from vla_sim_datagen.geometry import quat_to_mat

    table_rot = np.asarray(surface.params["table_rotation"], dtype=np.float64)
    pl_rot = quat_to_mat(np.asarray(obj.asset.placement_quat_wxyz, dtype=np.float64))
    r_plane = (
        table_rot.T
        @ quat_to_mat(np.asarray(obj.quat_wxyz, dtype=np.float64))
        @ pl_rot.T
    )
    return float(np.arctan2(r_plane[1, 0], r_plane[0, 0]))


def swap_target_in_layout(
    layout: Any,
    swapped_asset: Any,
    surface: Any,
    dp_cfg: Any,
    *,
    ep_seed: int,
    include_distractors: bool,
) -> bool:
    """Replace ``layout.objects[0]`` with ``swapped_asset`` without consuming episode RNG."""
    from vla_sim_datagen.tasks.base import (
        make_object_placement,
        object_world_corners,
        sample_non_overlapping_xy,
    )

    orig_target = layout.objects[0]
    target_yaw = _extract_yaw_from_placement(orig_target, surface)
    target_xy = np.asarray(orig_target.pos[:2], dtype=np.float64).copy()
    swap_rad = max(0.025, float(swapped_asset.footprint_radius_m))
    resampled_xy = False
    if not surface.is_footprint_flat(target_xy, swap_rad):
        aux_rng = np.random.default_rng(int(ep_seed) + 1_000_003)
        ws = dp_cfg.workspace
        cand = sample_non_overlapping_xy(
            aux_rng,
            ws.workspace_xy_min,
            ws.workspace_xy_max,
            swap_rad,
            [],
            ws.min_object_separation_m,
            max_tries=400,
            surface=surface,
        )
        if cand is not None:
            target_xy = cand
            resampled_xy = True

    swapped_target = make_object_placement(
        orig_target.name,
        swapped_asset,
        target_xy,
        target_yaw,
        surface,
        is_target=True,
    )
    kept: list[Any] = [swapped_target]
    if include_distractors:
        min_sep = float(dp_cfg.workspace.min_object_separation_m)
        for dist in layout.objects[1:]:
            d_rad = max(0.025, float(dist.asset.footprint_radius_m))
            if (
                float(np.linalg.norm(np.asarray(dist.pos[:2]) - target_xy))
                >= swap_rad + d_rad + min_sep
            ):
                kept.append(dist)

    layout.objects = kept
    layout.target_name = swapped_target.name
    layout.prompt = (
        f"Pick up the {swapped_asset.description} by its rim."
        if dp_cfg.task.task_type == "rim_grasp_pick"
        else f"Pick up the {swapped_asset.description}."
    )
    layout.critical_corners_world = [object_world_corners(obj) for obj in kept]
    return resampled_xy


def run_asset_swap_episode(
    agent: Any,
    swapped_asset: Any,
    ep_idx: int,
) -> dict[str, Any]:
    """Run one MuJoCo closed-loop rollout with the swapped external MJCF target."""
    e3m._ensure_vla_sim_datagen_importable()
    from vla_sim_datagen.backends import get_backend
    from vla_sim_datagen.config import get_preset
    from vla_sim_datagen.embodiments import get_embodiment
    from vla_sim_datagen.geometry import cam2world_gl_to_cv
    from vla_sim_datagen.randomizers import build_default_randomization_pipeline
    from vla_sim_datagen.scene.builder import SceneBuilder
    from vla_sim_datagen.scene.catalog import TextureLibrary
    from vla_sim_datagen.tasks import TrajectoryRecorder, get_task

    from evaluations.vla_sim.rollout import (
        EE_LOCAL_REPRESENTATION,
        classify_failure_bucket,
        compute_ee_controller_target,
        decode_action_chunk_world,
    )

    t0 = time.perf_counter()
    args = agent.args
    ep_seed = int(args.seed) + int(ep_idx)
    dp_cfg = get_preset(
        str(args.task_suite), embodiment=args.robot_uid or "fr3_robotiq2f85"
    )
    if float(args.target_dz_cm) != 0.0:
        dz = float(args.target_dz_cm) / 100.0
        dp_cfg.randomization.table_z_offset_range_m = (dz, dz)
    max_steps = int(args.max_steps) or int(dp_cfg.task.max_policy_steps)
    rw, rh = (
        int(dp_cfg.embodiment.render_size[0]),
        int(dp_cfg.embodiment.render_size[1]),
    )
    emb = get_embodiment(dp_cfg.embodiment)
    backend = get_backend(dp_cfg.runtime.backend_name)
    task = get_task(dp_cfg)
    tlib = getattr(task, "_tex_lib", None) or TextureLibrary(
        dp_cfg.task.textures_dir_path, dp_cfg.randomization.texture_size
    )

    rng = np.random.default_rng(ep_seed)
    rp = build_default_randomization_pipeline(dp_cfg, tlib)
    sp = rp.sample_phase(["surface"], rng, {})["surface"]
    sr = rp.get("surface")
    layout = task.sample_layout(rng, emb, sr)
    resampled_xy = swap_target_in_layout(
        layout,
        swapped_asset,
        sr,
        dp_cfg,
        ep_seed=ep_seed,
        include_distractors=bool(args.include_distractors),
    )

    ws = dp_cfg.workspace
    cx = 0.5 * (ws.workspace_xy_min[0] + ws.workspace_xy_max[0])
    cy = 0.5 * (ws.workspace_xy_min[1] + ws.workspace_xy_max[1])
    tz = sr.support_surface_z(cx, cy)
    ctx: dict[str, Any] = {
        "table_z_offset_m": sp["table_z_offset_m"],
        "table_z_center": tz,
        "wall_aabbs": sp.get("wall_aabbs", []),
        "robot_base_pose": emb.base_pose_matrix(),
        "critical_corners_world": layout.critical_corners_world,
        "workspace_center_world": [cx, cy, tz + 0.03],
        "sightline_points": emb.default_sightline_points(),
        "supports_midair_recovery": False,
        "target_entity": layout.target_name,
        "midair_dest_xy": None,
        "midair_dest_top_z": None,
    }
    rp.sample_phase(["visual", "camera", "dynamics", "initial_state"], rng, ctx)
    bp, scene = SceneBuilder(dp_cfg).build_blueprint(
        emb, layout.objects, layout.receptacle, rp, rng, cabinet=layout.cabinet
    )
    use_egl = bool(dp_cfg.runtime.egl) and os.environ.get("MUJOCO_GL") != "osmesa"
    with backend.build_world(bp, emb, egl=use_egl) as world:
        anchors = [
            (
                world.get_body_pose(o.name)[0],
                float(
                    world.get_body_pose(o.name)[0][2]
                    + max(
                        float(o.asset.half_extents[2]),
                        float(o.asset.bound_max_xyz[2]),
                    )
                ),
            )
            for o in layout.objects
        ]
        ctx.update({"built_scene": scene, "anchor_objects": anchors})
        rp.apply_initial_state(world, emb, ctx, rng)

        # Hold initial arm pose to let the swapped asset settle stably on the table.
        p_pre, _ = world.get_body_pose(layout.target_name)
        q_hold = emb.get_arm_qpos(world)
        cl_hold = emb.width_to_closedness_norm(emb.get_gripper_width(world))
        cmd_hold = emb.make_command(q_hold, cl_hold)
        for _ in range(max(0, int(args.settle_steps))):
            emb.apply_control(world, cmd_hold)
            world.step(emb.substeps_per_control)
        p_set, r_set = world.get_body_pose(layout.target_name)
        v_lin, _ = world.get_body_velocity(layout.target_name)
        table_n = np.asarray(sr.params["table_normal"], dtype=np.float64)
        tilt_deg = float(
            np.degrees(np.arccos(np.clip(float(r_set[:, 2] @ table_n), -1.0, 1.0)))
        )
        surf_z = float(sr.support_surface_z(float(p_set[0]), float(p_set[1])))
        settle_dz_mm = float((p_set[2] - p_pre[2]) * 1000.0)
        settle_dxy_mm = float(np.linalg.norm(p_set[:2] - p_pre[:2]) * 1000.0)
        settle_speed = float(np.linalg.norm(v_lin))
        bad_qacc = int(world.bad_qacc_count())
        is_finite = bool(world.is_state_finite())
        settle_stable = bool(
            is_finite
            and abs(settle_dz_mm) <= 15.0
            and settle_dxy_mm <= 15.0
            and settle_speed < 0.05
            and tilt_deg < 15.0
        )

        rec = TrajectoryRecorder(
            world, scene, layout, render_size=(rw, rh), sim_t0=0.0, defer_rendering=True
        )
        b2w = np.asarray(emb.base_pose_matrix(), dtype=np.float64)
        w2b, cls_ent = e3m.se3_inv(b2w), rec._geometry_class_entities()
        t0_mask_px: dict[str, int | None] = {"ext": None, "wrist": None}

        def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
            cams = (scene.primary_cam_name, scene.wrist_cam_name)
            rgbs = [world.render_rgb(c, rw, rh) for c in cams]
            dmms, segs = world.render_geometry_multi(cams, rw, rh, cls_ent)
            if t0_mask_px["ext"] is None:
                t0_mask_px["ext"] = int((segs[0] == 1).sum())
                t0_mask_px["wrist"] = int((segs[1] == 1).sum())
            fs = []
            for i, c in enumerate(cams):
                pos, rgl = world.get_camera_world_pose(c)
                c2b = w2b @ cam2world_gl_to_cv(e3m._make_se3(rgl, pos))
                intr = tuple(float(v) for v in world.get_camera_intrinsics(c, rw, rh))
                fs.append(
                    e3m.MultiModalFrame(
                        rgbs[i],
                        dmms[i].astype(np.float64) * 1e-3,
                        segs[i] == 1,
                        segs[i] == 2,
                        segs[i] == 3,
                        intr,
                        c2b,
                    )
                )
            return fs[0], fs[1]

        def _ee() -> tuple[np.ndarray, np.ndarray]:
            ee = emb.get_ee_pose(world)
            m = w2b @ e3m._make_se3(ee.rot, ee.pos)
            return m[:3, 3], m[:3, :3]

        def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
            ea, qa = emb.get_ee_pose(world), emb.get_arm_qpos(world)
            dec = decode_action_chunk_world(
                raw,
                action_representation=EE_LOCAL_REPRESENTATION,
                anchor_ee_pos=ea.pos,
                anchor_ee_rot=ea.rot,
                anchor_qpos=qa,
                base_pose_matrix=b2w,
                expected_horizon=int(raw.shape[0]),
                expected_action_dim=10,
                arm_dof=emb.arm_dof,
            )
            ran = 0
            for k in range(max(1, min(int(eh), int(raw.shape[0])))):
                qc, _, _ = compute_ee_controller_target(
                    emb,
                    world,
                    dec.target_positions[k],
                    dec.target_rotations[k],
                    controller="ik",
                )
                rec.step_and_record(
                    emb.make_command(
                        qc, float(np.clip(dec.gripper_closedness[k], 0.0, 1.0))
                    ),
                    "rope3d_vla",
                    is_hold=False,
                )
                ran += 1
            return ran, False

        lats = ev._rollout_loop(
            agent,
            str(layout.prompt),
            max_steps,
            0.0868,
            _cap,
            _ee,
            lambda: float(emb.get_gripper_width(world)),
            _exec,
            ep_seed,
        )
        verdict = task.verify(world, scene, layout, rec, True, "")
        wl = bool(any(rec.post_wrong_object_lift))
        rb = classify_failure_bucket(
            strict_success=verdict.strict_success,
            failure_mode=verdict.status,
            task_type=dp_cfg.task.task_type,
            approach_5cm=bool(rec.min_tcp_target_distance_m <= 0.05),
            correct_target_contact_ever=rec.correct_target_contact_ever,
            wrong_object_lift=wl,
            wrong_object_contact_ever=bool(rec.wrong_grasp_objects),
        )
        return {
            "case_id": f"swap_{args.task_suite}_{swapped_asset.asset_id}_{ep_idx:03d}_s{ep_seed}",
            "episode_idx": int(ep_idx),
            "seed": ep_seed,
            "prompt": str(layout.prompt),
            "n_distractors": len(layout.objects) - 1,
            "resampled_flat_xy": resampled_xy,
            "success": bool(verdict.strict_success),
            "failure_bucket": ev._map_bucket(
                rb,
                bool(verdict.strict_success),
                wl,
                bool(rec.correct_target_contact_ever),
            ),
            "raw_bucket": rb,
            "verdict_reason": str(verdict.reason),
            "verdict_metrics": dict(verdict.metrics),
            "stability": {
                "surface_z_m": round(surf_z, 5),
                "resting_z_m": round(float(p_set[2]), 5),
                "settle_dz_mm": round(settle_dz_mm, 3),
                "settle_dxy_mm": round(settle_dxy_mm, 3),
                "post_settle_speed_mps": round(settle_speed, 5),
                "tilt_deg_from_table": round(tilt_deg, 3),
                "bad_qacc_count": bad_qacc,
                "state_finite": is_finite,
                "settle_stable": settle_stable,
                "t0_ext_target_mask_px": t0_mask_px["ext"],
                "t0_wrist_target_mask_px": t0_mask_px["wrist"],
            },
            "steps": len(rec.time),
            "wall_s": round(time.perf_counter() - t0, 2),
            "latency": {k: ev._lat_stats(v) for k, v in lats.items()},
        }


def summarize_report(
    args: argparse.Namespace,
    asset_meta: dict[str, Any],
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble strict JSON summary including Wilson CI and settle stability stats."""
    n = len(episodes)
    n_ok = sum(1 for e in episodes if e["success"])
    ci = contract.wilson_ci(n_ok, n)
    all_lat = {
        k: [
            e["latency"][k]["mean_ms"]
            for e in episodes
            if e["latency"][k]["mean_ms"] is not None
        ]
        for k in _LAT_KEYS
    }
    stabs = [e["stability"] for e in episodes]
    ext_px = [int(s["t0_ext_target_mask_px"] or 0) for s in stabs]
    wri_px = [int(s["t0_wrist_target_mask_px"] or 0) for s in stabs]
    return {
        "env": "mujoco_asset_swap",
        "task_suite": str(args.task_suite),
        "asset_xml": str(args.asset_xml),
        "asset_metadata": asset_meta,
        "include_distractors": bool(args.include_distractors),
        "settle_steps": int(args.settle_steps),
        "grounding_mode": str(args.grounding_mode),
        "anchor_source": (
            str(args.anchor_source) if args.grounding_mode == "anchor_point" else None
        ),
        "depth_source": str(args.depth_source),
        "prev_delta_mode": str(args.prev_delta_mode),
        "anchor_noise_mm": float(args.anchor_noise_mm),
        "seed": int(args.seed),
        "n_episodes": n,
        "success_count": n_ok,
        "strict_success_rate": round(n_ok / max(n, 1), 4),
        "success_rate_pct": round(100.0 * n_ok / max(n, 1), 2),
        "wilson_ci95": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
        "failure_breakdown": dict(Counter(e["failure_bucket"] for e in episodes)),
        "stability_summary": {
            "all_stable": all(bool(s["settle_stable"]) for s in stabs),
            "max_abs_settle_dz_mm": round(
                max((abs(float(s["settle_dz_mm"])) for s in stabs), default=0.0), 3
            ),
            "max_post_settle_speed_mps": round(
                max((float(s["post_settle_speed_mps"]) for s in stabs), default=0.0), 5
            ),
            "max_tilt_deg_from_table": round(
                max((float(s["tilt_deg_from_table"]) for s in stabs), default=0.0), 3
            ),
            "min_t0_ext_target_mask_px": min(ext_px, default=0),
            "min_t0_wrist_target_mask_px": min(wri_px, default=0),
        },
        "latency_ms": {k: ev._lat_stats(v) for k, v in all_lat.items()},
        "episodes": episodes,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for MuJoCo asset-swap causal intervention evaluation."""
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.add_argument
    a("--ckpt", type=Path, required=True)
    a("--asset-xml", type=Path, required=True)
    a("--out-json", type=Path, required=True)
    a("--task-suite", choices=_TASK_SUITES, default="pick_d16")
    a("--asset-description", type=str, default=None)
    a("--asset-body", type=str, default=None)
    a(
        "--include-distractors",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    a("--settle-steps", type=int, default=15)
    a("--robot-uid", default=None)
    a("--target-dz-cm", type=float, default=0.0)
    a("--grounding-mode", choices=_GROUNDING_CHOICES, default="anchor_point")
    a("--anchor-source", choices=_ANCHOR_CHOICES, default=None)
    a("--anchor-noise-mm", type=float, default=0.0)
    a("--vlm-url", type=str, default=None)
    a("--vlm-model", type=str, default="Qwen3.8-27B")
    a("--shuffle-source", choices=("oracle_role", "live_vlm_s"), default="oracle_role")
    a("--vlm-model-path", type=Path, default=None)
    a("--text-embed-vlm-path", type=Path, default=None)
    a("--vlm-head-profile", type=Path, default=None)
    a("--echo-prefill", action="store_true")
    a("--vlm-refresh-every", type=int, default=4)
    a("--warp-cached-vlm-s", action="store_true")
    a("--depth-source", choices=("gt", "frustum_head"), default="gt")
    a("--mask-non-overlap", action="store_true")
    a("--drop-ext", action="store_true")
    a("--local-radius-m", type=float, default=0.0)
    a("--prev-delta-mode", choices=("measured", "zero", "pred"), default="measured")
    a("--depth-ckpt", type=Path, default=None)
    a("--dinov2-model-path", type=Path, default=None)
    a("--exec-horizon", type=int, default=4)
    a("--ode-steps", type=int, default=10)
    a("--max-text-tokens", type=int, default=32)
    a("--max-steps", type=int, default=0)
    a("--limit", type=int, default=20)
    a("--seed", type=int, default=42)
    a("--precision", choices=("bf16", "fp32"), default="bf16")
    a("--device", default=None)
    ap.set_defaults(
        env="mujoco_dp",
        camera_view="d18_aligned",
        libero_eval_mode="pick",
        panel_path=None,
        counterfactual_swap=False,
    )
    args = ap.parse_args(argv)
    args.grounding_mode, args.anchor_source = normalize_grounding_args(
        str(args.grounding_mode), args.anchor_source
    )
    return args


def main(argv: list[str] | None = None) -> None:
    """Run closed-loop MuJoCo asset-swap evaluation and write strict JSON report."""
    args = parse_args(argv)
    for attr in (
        "ckpt",
        "asset_xml",
        "out_json",
        "depth_ckpt",
        "dinov2_model_path",
        "vlm_model_path",
        "text_embed_vlm_path",
        "vlm_head_profile",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(args, attr, Path(val).expanduser().resolve())

    agent = ev.RoPE3DClosedLoopAgent(args)
    with tempfile.TemporaryDirectory(prefix="mujoco_asset_swap_") as tmp_dir:
        swapped_asset, asset_meta = prepare_swapped_mjcf_asset(
            args.asset_xml,
            Path(tmp_dir),
            description=args.asset_description,
            body_name=args.asset_body,
        )
        episodes = [
            run_asset_swap_episode(agent, swapped_asset, ep_idx)
            for ep_idx in range(int(args.limit))
        ]
    report = summarize_report(args, asset_meta, episodes)
    e3m.save_strict_json(args.out_json, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
