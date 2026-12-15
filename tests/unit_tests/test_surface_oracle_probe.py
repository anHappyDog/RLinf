# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for visible-only (G, S) ray-carving and local contact-pair planner."""

from __future__ import annotations

import numpy as np

from evaluations.cross_sim.surface_oracle_probe import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    CameraObservation,
    GripperGeometry,
    build_visible_surface_grid,
    check_swept_collision,
    plan_local_contact_grasp,
)


def _look_at_cam2base_cv(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV cam2base 4x4 matrix (+X right, +Y down, +Z forward)."""
    z_ax = target - eye
    z_ax = z_ax / np.linalg.norm(z_ax)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_ax, up_hint))) > 0.99:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up_hint)
    x_ax = x_ax / np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, 0] = x_ax
    c2b[:3, 1] = y_ax
    c2b[:3, 2] = z_ax
    c2b[:3, 3] = eye
    return c2b


def _ray_box_intersect(
    origins: np.ndarray, dirs: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
) -> np.ndarray:
    """Vectorized ray-AABB first positive hit distance (inf on miss)."""
    inv_d = np.where(
        np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf
    )
    t0 = (bmin[None, :] - origins) * inv_d
    t1 = (bmax[None, :] - origins) * inv_d
    tmin = np.minimum(t0, t1).max(axis=-1)
    tmax = np.maximum(t0, t1).min(axis=-1)
    hit = (tmax >= np.maximum(tmin, 1e-4)) & np.isfinite(tmin)
    return np.where(hit, np.maximum(tmin, 1e-4), np.inf)


def _render_synthetic_boxes(
    *,
    eye: np.ndarray,
    target: np.ndarray,
    target_boxes: list[tuple[np.ndarray, np.ndarray]],
    obs_boxes: list[tuple[np.ndarray, np.ndarray]],
    w: int = 128,
    h: int = 96,
    f: float = 140.0,
    ignore_box: tuple[np.ndarray, np.ndarray] | None = None,
) -> CameraObservation:
    """Ray-cast exact visible-only depth & mask for AABB scene (zero backside leakage)."""
    c2b = _look_at_cam2base_cv(eye, target)
    cx, cy = 0.5 * w, 0.5 * h
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (us + 0.5 - cx) / f
    dy = (vs + 0.5 - cy) / f
    dirs_c = np.stack([dx, dy, np.ones_like(dx)], axis=-1).reshape(-1, 3)
    dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)
    dirs_b = dirs_c @ c2b[:3, :3].T
    origins = np.broadcast_to(eye[None, :], dirs_b.shape)

    best_t = np.full((len(dirs_b),), np.inf, dtype=np.float64)
    label = np.zeros(
        (len(dirs_b),), dtype=np.int32
    )  # 0=none, 1=target, 2=obs, 3=ignore

    for bmin, bmax in target_boxes:
        t = _ray_box_intersect(origins, dirs_b, bmin, bmax)
        upd = t < best_t
        best_t = np.where(upd, t, best_t)
        label = np.where(upd, 1, label)

    for bmin, bmax in obs_boxes:
        t = _ray_box_intersect(origins, dirs_b, bmin, bmax)
        upd = t < best_t
        best_t = np.where(upd, t, best_t)
        label = np.where(upd, 2, label)

    if ignore_box is not None:
        t = _ray_box_intersect(origins, dirs_b, ignore_box[0], ignore_box[1])
        upd = t < best_t
        best_t = np.where(upd, t, best_t)
        label = np.where(upd, 3, label)

    # Convert ray distance t to OpenCV z-depth (z_c = t * dirs_c[:, 2]).
    depth_z = np.where(np.isfinite(best_t), best_t * dirs_c[:, 2], 0.0).reshape(h, w)
    label_2d = label.reshape(h, w)
    return CameraObservation(
        depth_m=depth_z,
        target_mask=label_2d == 1,
        ignore_mask=label_2d == 3,
        intrinsics=(f, f, cx, cy),
        cam2base_cv=c2b,
    )


def _render_synthetic_hollow_bowl(
    *,
    eye: np.ndarray,
    target: np.ndarray,
    center_xy: tuple[float, float],
    r_inner: float = 0.050,
    r_outer: float = 0.059,
    height_m: float = 0.050,
    table_z: float = 0.0,
    w: int = 160,
    h: int = 120,
    f: float = 190.0,
) -> CameraObservation:
    """Ray-march exact visible depth for a hollow cylindrical bowl on a table."""
    c2b = _look_at_cam2base_cv(eye, target)
    cx, cy = 0.5 * w, 0.5 * h
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (us + 0.5 - cx) / f
    dy = (vs + 0.5 - cy) / f
    dirs_c = np.stack([dx, dy, np.ones_like(dx)], axis=-1).reshape(-1, 3)
    dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)
    dirs_b = dirs_c @ c2b[:3, :3].T

    # March finely along rays in [0.15, 1.0] m to find exact first visible surface hit.
    ts = np.linspace(0.15, 0.95, 400, dtype=np.float64)
    best_t = np.full((len(dirs_b),), np.inf, dtype=np.float64)
    label = np.zeros((len(dirs_b),), dtype=np.int32)
    bx, by = center_xy

    # Vectorized chunked march over rays.
    active = np.ones((len(dirs_b),), dtype=bool)
    for t_val in ts:
        idx = np.nonzero(active)[0]
        if len(idx) == 0:
            break
        pts = eye[None, :] + t_val * dirs_b[idx]
        r_xy = np.hypot(pts[:, 0] - bx, pts[:, 1] - by)
        z = pts[:, 2]
        in_wall = (
            (r_xy >= r_inner)
            & (r_xy <= r_outer)
            & (z >= table_z)
            & (z <= table_z + height_m)
        )
        in_floor = (r_xy <= r_outer) & (z >= table_z) & (z <= table_z + 0.008)
        hit_bowl = in_wall | in_floor
        hit_table = (~hit_bowl) & (z <= table_z)
        hit_any = hit_bowl | hit_table
        if np.any(hit_any):
            hi_idx = idx[hit_any]
            best_t[hi_idx] = t_val
            label[hi_idx] = np.where(hit_bowl[hit_any], 1, 2)
            active[hi_idx] = False

    depth_z = np.where(np.isfinite(best_t), best_t * dirs_c[:, 2], 0.0).reshape(h, w)
    label_2d = label.reshape(h, w)
    return CameraObservation(
        depth_m=depth_z,
        target_mask=label_2d == 1,
        ignore_mask=np.zeros((h, w), dtype=bool),
        intrinsics=(f, f, cx, cy),
        cam2base_cv=c2b,
    )


def _vox_state_at(grid, pt: np.ndarray) -> int:
    ijk = np.floor((pt - grid.origin) / grid.voxel_size_m).astype(np.int64)
    return int(grid.occ[ijk[0], ijk[1], ijk[2]])


def test_ray_carving_free_surface_unknown_and_no_backside_leakage() -> None:
    """Verify before-hit=FREE, at-hit=SURFACE, behind-hit=UNKNOWN with zero backside leakage."""
    wall_min = np.array([0.485, -0.04, 0.00])
    wall_max = np.array([0.525, 0.04, 0.08])
    table_min = np.array([0.20, -0.30, -0.02])
    table_max = np.array([0.80, 0.30, 0.00])

    # Single camera strictly on -X side looking at +X front face (x=0.485).
    v1 = _render_synthetic_boxes(
        eye=np.array([0.15, 0.0, 0.05]),
        target=np.array([0.505, 0.0, 0.04]),
        target_boxes=[(wall_min, wall_max)],
        obs_boxes=[(table_min, table_max)],
    )
    grid, s_tgt, _ = build_visible_surface_grid([v1], voxel_size_m=0.01)

    # Strictly in front of front face (x=0.42) -> FREE.
    assert _vox_state_at(grid, np.array([0.42, 0.0, 0.04])) == OCC_FREE
    # On visible front face (x=0.485) -> SURFACE.
    assert _vox_state_at(grid, np.array([0.485, 0.0, 0.04])) == OCC_SURFACE
    # Strictly behind the wall (x=0.565) -> UNKNOWN (no backside CAD leakage!).
    assert _vox_state_at(grid, np.array([0.565, 0.0, 0.04])) == OCC_UNKNOWN
    # No target surfel may appear on the occluded backside (x > 0.495).
    assert len(s_tgt.points) > 10
    assert float(s_tgt.points[:, 0].max()) < 0.495

    # Adding a second view from +X looking back carves x=0.565 FREE while preserving front SURFACE.
    v2 = _render_synthetic_boxes(
        eye=np.array([0.85, 0.0, 0.05]),
        target=np.array([0.505, 0.0, 0.04]),
        target_boxes=[(wall_min, wall_max)],
        obs_boxes=[(table_min, table_max)],
    )
    grid2, _, _ = build_visible_surface_grid([v1, v2], voxel_size_m=0.01)
    assert _vox_state_at(grid2, np.array([0.485, 0.0, 0.04])) == OCC_SURFACE
    assert _vox_state_at(grid2, np.array([0.565, 0.0, 0.04])) == OCC_FREE


def test_ignore_mask_does_not_mark_surface_or_carve_behind_robot() -> None:
    """Robot ignore_mask pixels must leave occluded space UNKNOWN and add zero obstacles."""
    cube_min = np.array([0.48, -0.02, 0.00])
    cube_max = np.array([0.52, 0.02, 0.04])
    robot_min = np.array([0.36, -0.015, 0.03])
    robot_max = np.array([0.40, 0.015, 0.12])
    table_min = np.array([0.20, -0.30, -0.02])
    table_max = np.array([0.80, 0.30, 0.00])

    v1 = _render_synthetic_boxes(
        eye=np.array([0.20, 0.0, 0.06]),
        target=np.array([0.50, 0.0, 0.02]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max)],
        ignore_box=(robot_min, robot_max),
    )
    grid, _, _ = build_visible_surface_grid([v1], voxel_size_m=0.01)
    # Voxel at robot body itself must NOT be marked as obstacle surface.
    ijk = np.floor(
        (np.array([0.38, 0.0, 0.06]) - grid.origin) / grid.voxel_size_m
    ).astype(np.int64)
    assert not bool(grid.obs_surface[ijk[0], ijk[1], ijk[2]])
    # Space behind robot occluder along camera ray stays UNKNOWN.
    assert _vox_state_at(grid, np.array([0.46, 0.0, 0.06])) == OCC_UNKNOWN


def test_antipodal_grasp_on_synthetic_cube() -> None:
    """Two-view 4 cm cube yields a valid antipodal grasp above the table."""
    cube_min = np.array([0.48, -0.02, 0.00])
    cube_max = np.array([0.52, 0.02, 0.04])
    table_min = np.array([0.20, -0.30, -0.02])
    table_max = np.array([0.80, 0.30, 0.00])

    v1 = _render_synthetic_boxes(
        eye=np.array([0.22, -0.22, 0.24]),
        target=np.array([0.50, 0.0, 0.02]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max)],
    )
    v2 = _render_synthetic_boxes(
        eye=np.array([0.78, 0.22, 0.24]),
        target=np.array([0.50, 0.0, 0.02]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max)],
    )
    grid, s_tgt, _ = build_visible_surface_grid([v1, v2], voxel_size_m=0.005)
    outcome = plan_local_contact_grasp(grid, s_tgt)
    assert outcome.best is not None
    assert outcome.n_antipodal_raw > 0
    assert outcome.best.kind == "antipodal"
    # Grasp TCP lands near cube center and cleanly above table.
    assert np.linalg.norm(outcome.best.tcp_pos_base[:2] - np.array([0.50, 0.0])) < 0.015
    assert 0.008 <= outcome.best.tcp_pos_base[2] <= 0.045
    assert 0.025 <= outcome.best.grasp_width_m <= 0.060


def test_thin_rim_grasp_on_wide_hollow_bowl() -> None:
    """Wide 11.8 cm hollow bowl (>8.5 cm jaw limit) succeeds via thin-rim straddle pinch."""
    center = (0.50, 0.0)
    v1 = _render_synthetic_hollow_bowl(
        eye=np.array([0.22, 0.12, 0.34]),
        target=np.array([0.50, 0.0, 0.025]),
        center_xy=center,
    )
    v2 = _render_synthetic_hollow_bowl(
        eye=np.array([0.50, -0.04, 0.26]),
        target=np.array([0.50, 0.0, 0.025]),
        center_xy=center,
    )
    grid, s_tgt, _ = build_visible_surface_grid([v1, v2], voxel_size_m=0.005)
    outcome = plan_local_contact_grasp(grid, s_tgt)
    assert outcome.best is not None
    # TCP MUST straddle the rim wall (radius ~0.0545 m), NOT the empty center of the bowl!
    r_tcp = float(
        np.hypot(
            outcome.best.tcp_pos_base[0] - center[0],
            outcome.best.tcp_pos_base[1] - center[1],
        )
    )
    assert 0.038 <= r_tcp <= 0.068, (
        f"Expected TCP on bowl rim (~0.055 m), got r={r_tcp:.4f}"
    )
    # Closing axis y_ee must be roughly radial (straddling inner & outer faces of the rim).
    radial = np.array(
        [
            outcome.best.tcp_pos_base[0] - center[0],
            outcome.best.tcp_pos_base[1] - center[1],
        ]
    )
    radial /= np.linalg.norm(radial)
    y_ee_xy = outcome.best.tcp_rot_base[:2, 1]
    y_ee_xy /= max(1e-9, float(np.linalg.norm(y_ee_xy)))
    assert abs(float(np.dot(radial, y_ee_xy))) > 0.70


def test_swept_volume_collision_rejects_boxed_in_target_and_palm_blocker() -> None:
    """Swept-volume check rejects obstacles blocking fingers and obstacles blocking the palm."""
    cube_min = np.array([0.48, -0.02, 0.00])
    cube_max = np.array([0.52, 0.02, 0.04])
    table_min = np.array([0.20, -0.30, -0.02])
    table_max = np.array([0.80, 0.30, 0.00])
    # Four tight obstacle walls surrounding the cube with only 4 mm gap (no finger can enter).
    walls = [
        (np.array([0.44, -0.06, 0.00]), np.array([0.476, 0.06, 0.06])),
        (np.array([0.524, -0.06, 0.00]), np.array([0.56, 0.06, 0.06])),
        (np.array([0.476, -0.06, 0.00]), np.array([0.524, -0.024, 0.06])),
        (np.array([0.476, 0.024, 0.00]), np.array([0.524, 0.06, 0.06])),
    ]
    v1 = _render_synthetic_boxes(
        eye=np.array([0.35, -0.18, 0.30]),
        target=np.array([0.50, 0.0, 0.02]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max), *walls],
    )
    v2 = _render_synthetic_boxes(
        eye=np.array([0.65, 0.18, 0.30]),
        target=np.array([0.50, 0.0, 0.02]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max), *walls],
    )
    grid, s_tgt, _ = build_visible_surface_grid([v1, v2], voxel_size_m=0.005)
    outcome = plan_local_contact_grasp(grid, s_tgt)
    assert outcome.best is None
    assert outcome.abstain_reason is not None
    assert outcome.abstain_reason.startswith("abstain_no_feasible_contact")

    # Direct palm collision check: obstacle shelf directly above TCP (z=0.11 m) must fail.
    shelf = (np.array([0.44, -0.06, 0.10]), np.array([0.56, 0.06, 0.14]))
    v_shelf = _render_synthetic_boxes(
        eye=np.array([0.22, -0.22, 0.18]),
        target=np.array([0.50, 0.0, 0.04]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max), shelf],
    )
    grid_s, _, _ = build_visible_surface_grid([v_shelf], voxel_size_m=0.005)
    rot_down = np.diag([1.0, -1.0, -1.0])
    ok, reason, _, _, _ = check_swept_collision(
        grid_s,
        np.array([0.50, 0.0, 0.025]),
        rot_down,
        open_width_m=0.065,
        geom=GripperGeometry(),
    )
    assert not ok
    assert reason in ("palm_collision", "finger_obs_collision")


def test_silhouette_depth_mask_mismatch_flying_pixels_filtered() -> None:
    """1-px depth/seg silhouette mismatch (obs label carrying foreground depth) is filtered."""
    cube_min = np.array([0.48, -0.02, 0.00])
    cube_max = np.array([0.52, 0.02, 0.06])
    table_min = np.array([0.20, -0.30, -0.02])
    table_max = np.array([0.80, 0.30, 0.00])
    v = _render_synthetic_boxes(
        eye=np.array([0.20, 0.0, 0.12]),
        target=np.array([0.50, 0.0, 0.03]),
        target_boxes=[(cube_min, cube_max)],
        obs_boxes=[(table_min, table_max)],
    )
    # Inject a 1-px silhouette mismatch: flip one foreground cube boundary pixel to obs label
    # while keeping the foreground cube depth (~0.28 m vs background ~0.50 m).
    ys, xs = np.nonzero(v.target_mask)
    edge_idx = int(np.argmin(xs))
    ey, ex = int(ys[edge_idx]), int(xs[edge_idx])
    corrupted_mask = v.target_mask.copy()
    corrupted_mask[ey, ex] = False
    v_bad = CameraObservation(
        depth_m=v.depth_m,
        target_mask=corrupted_mask,
        ignore_mask=v.ignore_mask,
        intrinsics=v.intrinsics,
        cam2base_cv=v.cam2base_cv,
    )
    _, _, s_obs = build_visible_surface_grid([v_bad], voxel_size_m=0.005)
    # No phantom obstacle surfel should float above table height (z > 0.015 m).
    if len(s_obs.points) > 0:
        assert float(s_obs.points[:, 2].max()) < 0.015
