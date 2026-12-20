# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 V2 asset geometry, 64^3 fp16 SDF, balanced sampling, and MANO capsule."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np
import pytest
import trimesh

from rlinf.models.embodiment.dynamics3d.v2.asset_geometry import (
    MANO_CAPSULE_RADII,
    MANO_MIDPOINT_PAIRS,
    AssetGeometry,
    camera_observability,
    mano_joints_to_boundary32,
    physical_solid_mask,
    sample_balanced_surface_points,
    scene_sdf_and_grad,
    validate_mano_joints,
)
from rlinf.models.embodiment.dynamics3d.v2.mujoco_scenes import (
    build_scene_xml,
    embed_d13_asset,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import (
    ART_SLIDE_DRAWER,
    INTERACTION_ARTICULATED,
    quat_wxyz_to_rotmat,
)


@pytest.mark.parametrize(
    ("kind", "size"),
    [
        ("box", (0.04, 0.05, 0.03)),
        ("cylinder", (0.035, 0.06)),
        ("sphere", (0.045,)),
    ],
)
def test_analytic_primitives_sdf_grad_and_surface(
    kind: str, size: tuple[float, ...]
) -> None:
    rng = np.random.default_rng(123)
    geom = AssetGeometry.from_primitive(kind, size)  # type: ignore[arg-type]
    assert geom.is_watertight is True

    pts, nrms = geom.sample_surface_local(512, rng)
    sdf_s, grad_s = geom.sdf_and_grad_local(pts)
    assert np.max(np.abs(sdf_s)) < 1e-5
    assert np.allclose(np.linalg.norm(nrms, axis=-1), 1.0, atol=1e-5)
    assert np.mean(np.sum(nrms * grad_s, axis=-1) > 0.99) > 0.98

    q = rng.uniform(-0.08, 0.08, size=(128, 3))
    sdf_l, grad_l = geom.sdf_and_grad_local(q)
    eps = 1e-5
    fd = np.zeros_like(grad_l)
    for ax in range(3):
        dq = np.zeros_like(q)
        dq[:, ax] = eps
        fd[:, ax] = (
            geom.sdf_and_grad_local(q + dq)[0] - geom.sdf_and_grad_local(q - dq)[0]
        ) / (2.0 * eps)
    smooth = np.abs(np.linalg.norm(fd, axis=-1) - 1.0) < 0.02
    assert smooth.sum() > 80
    assert np.max(np.abs(grad_l[smooth] - fd[smooth])) < 1e-3

    pos = np.array([0.25, -0.15, 0.12], dtype=np.float64)
    q_wxyz = np.array([0.8, 0.2, -0.4, 0.35], dtype=np.float64)
    q_wxyz /= np.linalg.norm(q_wxyz)
    rot = quat_wxyz_to_rotmat(q_wxyz)
    sdf_w, grad_w = geom.sdf_and_grad_world(q @ rot.T + pos[None, :], pos, rot)
    assert np.allclose(sdf_w, sdf_l, atol=1e-6)
    assert np.allclose(grad_w, grad_l @ rot.T, atol=1e-6)


def test_mesh_64cube_fp16_sdf_accuracy_speed_and_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    box_gt = AssetGeometry.from_primitive("box", (0.04, 0.05, 0.03))
    mesh = trimesh.creation.box(extents=[0.08, 0.10, 0.06])
    obj_path = tmp_path / "unit_box.obj"
    mesh.export(obj_path)
    cache_dir = tmp_path / "sdf_cache"

    g1 = AssetGeometry.from_mesh(obj_path, res=64, pad=0.04, cache_dir=cache_dir)
    assert g1.sdf_grid is not None
    assert g1.sdf_grid.shape == (64, 64, 64)
    assert g1.sdf_grid.dtype == np.float16
    assert g1.is_watertight is True
    assert g1.bmin is not None and g1.bmax is not None
    assert np.allclose(g1.bmax - g1.bmin, g1.bmax[0] - g1.bmin[0])
    assert list(cache_dir.glob("sdf_*.npz"))

    g2 = AssetGeometry.from_mesh(obj_path, res=64, pad=0.04, cache_dir=cache_dir)
    assert g2.sdf_grid is not None
    assert np.array_equal(g1.sdf_grid, g2.sdf_grid)

    # Cache key normalizes numpy array / int scales identically without ValueError.
    g_arr = AssetGeometry.from_mesh(
        obj_path,
        scale=np.array([1.0, 1.0, 1.0]),
        res=48,
        pad=0.04,
        cache_dir=cache_dir,
    )
    g_tup = AssetGeometry.from_mesh(
        obj_path, scale=(1, 1, 1), res=48, pad=0.04, cache_dir=cache_dir
    )
    assert g_arr.sdf_grid is not None and g_tup.sdf_grid is not None
    assert np.array_equal(g_arr.sdf_grid, g_tup.sdf_grid)

    q = rng.uniform(-0.07, 0.07, size=(2000, 3))
    t0 = time.perf_counter()
    pred, _ = g1.sdf_and_grad_local(q)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gt, _ = box_gt.sdf_and_grad_local(q)
    err = np.abs(pred - gt)
    assert err.mean() < 0.0006
    assert np.mean((pred <= 0.0) == (gt <= 0.0)) > 0.985
    assert elapsed_ms < 25.0

    far = np.array([[0.3, 0.0, 0.0], [0.0, -0.4, 0.2]], dtype=np.float64)
    far_sdf, far_g = g1.sdf_and_grad_local(far)
    assert np.all(far_sdf > 0.15)
    assert np.allclose(np.linalg.norm(far_g, axis=-1), 1.0, atol=1e-5)


def test_double_sided_mesh_and_negative_scale_xml(tmp_path: Path) -> None:
    base = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    dbl_faces = np.vstack([base.faces, base.faces[:, ::-1]])
    dbl = trimesh.Trimesh(vertices=base.vertices, faces=dbl_faces, process=False)
    obj_path = tmp_path / "item_visual.obj"
    dbl.export(obj_path)
    xml_path = tmp_path / "item.xml"
    xml_path.write_text(
        '<mujoco><asset><mesh name="m" file="item_visual.obj" scale="-1 1 1"/></asset>'
        '<worldbody><body><geom name="item_visual" type="mesh" mesh="m"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    geom = AssetGeometry.from_mujoco_xml(xml_path, res=48, pad=0.03)
    assert geom.is_watertight is False
    assert geom.sdf_grid is not None and geom.sdf_grid.shape == (48, 48, 48)
    pts = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]], dtype=np.float64)
    sdf, _ = geom.sdf_and_grad_local(pts)
    assert sdf[0] < -0.04
    assert sdf[1] > 0.025


def test_decoupled_physical_occupancy_and_camera_observability() -> None:
    geoms = [AssetGeometry.from_primitive("box", (0.04, 0.04, 0.04))]
    poses = np.array([[0.0, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    # Camera at z=1.0 looking straight down (-Z world == +Z cam).
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.diag([1.0, -1.0, -1.0])
    c2w[:3, 3] = np.array([0.0, 0.0, 1.0])
    cam_k = np.array([[200.0, 0.0, 40.0], [0.0, 200.0, 30.0], [0.0, 0.0, 1.0]])
    # Observed depth at center sees top face of box at z=0.08 -> depth = 0.92 m.
    dm = np.full((1, 60, 80), 0.92, dtype=np.float32)

    pts = np.array(
        [
            [0.0, 0.0, 0.50],  # free & ray_free (z_cam=0.50 < 0.92)
            [0.0, 0.0, 0.08],  # on surface (sdf=0 -> solid & surface_hit)
            [0.0, 0.0, 0.04],  # interior solid & occluded (behind top face!)
            [0.0, 0.0, 0.01],  # interior solid & occluded
        ],
        dtype=np.float64,
    )
    sdf, nrm = scene_sdf_and_grad(pts, geoms, poses, static_plane_z=0.0)
    solid = physical_solid_mask(sdf)
    obs = camera_observability(pts, dm, cam_k[None], c2w[None], surface_tol_m=0.012)

    assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-5)
    assert np.array_equal(solid, sdf <= 0.0)
    assert solid.tolist() == [False, True, True, True]
    assert obs["ray_free"].tolist() == [True, False, False, False]
    assert obs["surface_hit"].tolist() == [False, True, False, False]
    # Interior points are BOTH physically solid AND camera-occluded (never conflated!).
    assert obs["occluded"].tolist() == [False, False, True, True]
    assert bool(solid[2] and obs["occluded"][2])


def test_balanced_multi_object_surface_sampling_no_collapse() -> None:
    rng = np.random.default_rng(5)
    objs = [
        AssetGeometry.from_primitive("box", (0.20, 0.20, 0.20)),
        AssetGeometry.from_primitive("box", (0.02, 0.02, 0.02)),
        AssetGeometry.from_primitive("sphere", (0.02,)),
    ]
    table = AssetGeometry.from_primitive("box", (0.30, 0.30, 0.01))
    table_pose = np.array([0.0, 0.0, -0.01, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    res = sample_balanced_surface_points(
        objs,
        n_total=128,
        rng=rng,
        static_geometries=[(table, table_pose)],
        static_quota=32,
    )
    oid = res["obj_id"]
    assert res["local_pts"].shape == (128, 3)
    assert res["local_normals"].shape == (128, 3)
    assert int((oid == 0).sum()) == 32
    for k in (1, 2, 3):
        assert int((oid == k).sum()) >= 16
    assert np.allclose(np.linalg.norm(res["local_normals"], axis=-1), 1.0, atol=1e-5)


def test_open_non_watertight_mesh_behavior() -> None:
    box = trimesh.creation.box(extents=[0.10, 0.10, 0.10])
    # Drop top (+Z) faces to form an open 5-sided container shell.
    keep_faces = box.face_normals[:, 2] < 0.5
    open_box = trimesh.Trimesh(
        vertices=box.vertices.copy(), faces=box.faces[keep_faces].copy(), process=True
    )
    assert open_box.is_watertight is False

    geom = AssetGeometry.from_mesh(open_box, res=48, pad=0.04)
    assert geom.is_watertight is False
    assert geom.sdf_grid is not None
    assert geom.sdf_grid.dtype == np.float16
    assert np.all(np.isfinite(geom.sdf_grid))

    # Open cavity center & exterior stay positive (not falsely flooded solid); shell is ~0.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],  # open cavity center (dist=0.05 to walls/floor)
            [0.0, 0.0, -0.05],  # on bottom wall
            [0.05, 0.0, 0.0],  # on +X side wall
            [0.0, 0.0, 0.09],  # outside above open top
        ],
        dtype=np.float64,
    )
    sdf, grad = geom.sdf_and_grad_local(pts)
    assert np.all(np.isfinite(sdf)) and np.all(np.isfinite(grad))
    assert np.allclose(np.linalg.norm(grad, axis=-1), 1.0, atol=1e-5)
    assert sdf[0] > 0.03
    assert abs(sdf[1]) < 0.005
    assert abs(sdf[2]) < 0.005
    assert sdf[3] > 0.03


def test_from_mujoco_body_exact_parity_and_xml_collision_options(
    tmp_path: Path,
) -> None:
    # 1. Centered single primitive fast path -> analytic geometry.
    xml_prim = (
        '<mujoco><worldbody><body name="b_prim" pos="0.2 0.1 0.05">'
        '<geom name="g_prim" type="cylinder" size="0.025 0.06"/>'
        "</body></worldbody></mujoco>"
    )
    m_p = mujoco.MjModel.from_xml_string(xml_prim)
    g_p = AssetGeometry.from_mujoco_body(m_p, "b_prim")
    assert g_p.kind == "cylinder"
    assert g_p.size is not None and np.allclose(g_p.size, [0.025, 0.06])

    # 2. Multi-geom l_block (2 touching boxes): interior touching seam at x=0.014 stays solid!
    xml_l = (
        '<mujoco><worldbody><body name="lb" pos="0.4 0 0.025">'
        '<geom name="g0" type="box" pos="-0.012 0 0" size="0.026 0.014 0.022"/>'
        '<geom name="g1" type="box" pos="0.028 0.014 0" size="0.014 0.028 0.022"/>'
        "</body></worldbody></mujoco>"
    )
    m_l = mujoco.MjModel.from_xml_string(xml_l)
    g_l = AssetGeometry.from_mujoco_body(
        m_l, "lb", res=64, pad=0.04, cache_dir=tmp_path
    )
    q_l = np.array(
        [
            [0.014, 0.0, 0.0],  # internal touching seam -> deep inside (~-0.014)
            [-0.012, 0.0, 0.0],  # g0 center
            [0.028, 0.014, 0.0],  # g1 center
            [-0.012, 0.030, 0.0],  # exterior notch (~+0.016)
        ],
        dtype=np.float64,
    )
    sdf_l, _ = g_l.sdf_and_grad_local(q_l)
    assert sdf_l[0] < -0.011
    assert sdf_l[1] < -0.011
    assert sdf_l[2] < -0.011
    assert sdf_l[3] > 0.013

    # 3. Multi-geom articulated drawer (drw_body + drw_hdl) in compiled MuJoCo scene.
    rng = np.random.default_rng(42)
    xml_art, layout = build_scene_xml(
        INTERACTION_ARTICULATED,
        rng,
        articulated_subtype=ART_SLIDE_DRAWER,
        hidden_locked=False,
    )
    m_art = mujoco.MjModel.from_xml_string(xml_art)
    d_art = mujoco.MjData(m_art)
    mujoco.mj_forward(m_art, d_art)
    drw_bid = mujoco.mj_name2id(m_art, mujoco.mjtObj.mjOBJ_BODY, layout.primary_body)
    g_drw = AssetGeometry.from_mujoco_body(m_art, drw_bid, res=64, pad=0.04)
    for gname in ("drw_body", "drw_hdl"):
        gid = mujoco.mj_name2id(m_art, mujoco.mjtObj.mjOBJ_GEOM, gname)
        s_center, _ = g_drw.sdf_and_grad_local(m_art.geom_pos[gid][None, :])
        assert s_center[0] < -0.005

    # 4. Asymmetric D13-style XML (scale="-1 1 1", visual + 2 colliders) with embed_d13_asset s_mult.
    c0 = trimesh.creation.box(extents=[0.06, 0.04, 0.04])
    c0.apply_translation([0.03, 0.0, 0.0])  # +X heavy (asymmetric for chirality test!)
    c1 = trimesh.creation.box(extents=[0.04, 0.08, 0.04])
    c1.apply_translation([0.08, 0.02, 0.0])
    c0.export(tmp_path / "obj_collider0.obj")
    c1.export(tmp_path / "obj_collider1.obj")
    c0.export(tmp_path / "obj_visual.obj")
    d13_xml = tmp_path / "asym.xml"
    d13_xml.write_text(
        '<mujoco><compiler angle="radian"/><default><default class="__VISUAL_MJT__">'
        '<geom contype="0" conaffinity="0"/></default></default><asset>'
        '<mesh name="v" file="obj_visual.obj" scale="-1 1 1"/>'
        '<mesh name="c0" file="obj_collider0.obj" scale="-1 1 1"/>'
        '<mesh name="c1" file="obj_collider1.obj" scale="-1 1 1"/>'
        '</asset><worldbody><body name="asym">'
        '<geom name="asym_visual" class="__VISUAL_MJT__" type="mesh" mesh="v"/>'
        '<geom name="asym_col0" type="mesh" mesh="c0"/>'
        '<geom name="asym_col1" type="mesh" mesh="c1"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    ax, bx, _, ext = embed_d13_asset(
        d13_xml,
        "obj0",
        (0.4, 0.0),
        0.0,
        mass=0.2,
        friction="0.8 0.005 0.0001",
        solref=0.01,
        max_width=0.05,
    )
    # median dim before scaling is 0.08 (Y extent [-0.02, +0.06]) -> s_mult = 0.05 / 0.08 = 0.625.
    s_mult = 0.05 / 0.08
    m_d13 = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{ax}</asset><worldbody>{bx}</worldbody></mujoco>"
    )
    bid = mujoco.mj_name2id(m_d13, mujoco.mjtObj.mjOBJ_BODY, "obj0")
    g_body = AssetGeometry.from_mujoco_body(m_d13, bid, res=64, pad=0.04)
    g_xml_col = AssetGeometry.from_mujoco_xml(
        d13_xml,
        res=64,
        pad=0.04,
        geom_role="collision",
        abs_scale=True,
        scale_mult=s_mult,
    )
    g_xml_neg = AssetGeometry.from_mujoco_xml(
        d13_xml,
        res=64,
        pad=0.04,
        geom_role="collision",
        abs_scale=False,
        scale_mult=s_mult,
    )
    # Check exact parity between compiled MuJoCo body and from_mujoco_xml(collision, abs_scale, s_mult).
    probe = rng.uniform([-0.06, -0.04, -0.04], [0.09, 0.06, 0.04], size=(500, 3))
    s_body, _ = g_body.sdf_and_grad_local(probe)
    s_col, _ = g_xml_col.sdf_and_grad_local(probe)
    assert np.mean(np.abs(s_body - s_col)) < 0.001
    # Chirality check: +X point inside compiled obj0 is solid in g_body/g_xml_col, outside in g_xml_neg!
    p_pos_x = np.array([[0.05 * s_mult, 0.0, 0.0]], dtype=np.float64)
    assert g_body.sdf_and_grad_local(p_pos_x)[0][0] < -0.005
    assert g_xml_col.sdf_and_grad_local(p_pos_x)[0][0] < -0.005
    assert g_xml_neg.sdf_and_grad_local(p_pos_x)[0][0] > 0.02
    assert np.allclose(ext, [0.10 * s_mult, 0.08 * s_mult, 0.04 * s_mult], atol=1e-4)


def test_mano_capsule_boundary32_and_strict_filtering() -> None:
    # Build a genuine right hand in camera frame (thumb on +X, pinky on -X, palm facing +Z).
    j_cam = np.zeros((21, 3), dtype=np.float32)
    j_cam[0] = [0.0, 0.0, 0.75]
    xs = [0.04, 0.02, 0.0, -0.02, -0.04]
    for f, fx in enumerate(xs):
        for seg in range(4):
            idx = 1 + f * 4 + seg
            j_cam[idx] = [fx, 0.05 + 0.025 * seg, 0.75 + 0.008 * seg]

    assert validate_mano_joints(j_cam) is True
    pts_a, nrm_a, rad_a, ok_a = mano_joints_to_boundary32(j_cam, handedness="right")
    pts_b, nrm_b, rad_b, ok_b = mano_joints_to_boundary32(j_cam, handedness="right")
    pts_auto, nrm_auto, _, ok_auto = mano_joints_to_boundary32(j_cam, handedness=None)
    assert ok_a and ok_b and ok_auto
    assert pts_a.shape == (32, 3) and pts_a.dtype == np.float32
    assert nrm_a.shape == (32, 3) and nrm_a.dtype == np.float32
    assert rad_a.shape == (32,) and rad_a.dtype == np.float32
    assert np.array_equal(pts_a, pts_b) and np.array_equal(nrm_a, nrm_b)
    assert np.allclose(pts_a, pts_auto, atol=1e-6)
    assert np.allclose(nrm_a, nrm_auto, atol=1e-6)
    assert np.allclose(rad_a, MANO_CAPSULE_RADII)
    assert np.allclose(np.linalg.norm(nrm_a, axis=-1), 1.0, atol=1e-5)

    # Assert palmar normals align with finger curl direction for BOTH right and mirrored left hands.
    curl_r = np.mean(j_cam[[4, 8, 12, 16, 20]], axis=0) - np.mean(
        j_cam[[5, 9, 13, 17]], axis=0
    )
    palm_and_f = [0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert np.all(nrm_a[palm_and_f] @ curl_r > 0.0)

    j_left = j_cam.copy()
    j_left[:, 0] *= -1.0
    pts_l, nrm_l, rad_l, ok_l = mano_joints_to_boundary32(j_left, handedness="left")
    pts_la, nrm_la, _, ok_la = mano_joints_to_boundary32(j_left, handedness=None)
    assert ok_l and ok_la
    assert np.allclose(pts_l, pts_la, atol=1e-6)
    assert np.allclose(nrm_l, nrm_la, atol=1e-6)
    assert np.array_equal(rad_l, rad_a)
    curl_l = np.mean(j_left[[4, 8, 12, 16, 20]], axis=0) - np.mean(
        j_left[[5, 9, 13, 17]], axis=0
    )
    assert np.all(nrm_l[palm_and_f] @ curl_l > 0.0)
    # Exact mirror equivariance across X between right and left hands.
    assert np.allclose(pts_l[:, 0], -pts_a[:, 0], atol=1e-5)
    assert np.allclose(pts_l[:, 1:], pts_a[:, 1:], atol=1e-5)
    assert np.allclose(nrm_l[:, 0], -nrm_a[:, 0], atol=1e-5)
    assert np.allclose(nrm_l[:, 1:], nrm_a[:, 1:], atol=1e-5)

    # Capsule offset equals radii * normals relative to skeleton centerline.
    centers = np.concatenate(
        [
            j_cam,
            np.stack([0.5 * (j_cam[a] + j_cam[b]) for a, b in MANO_MIDPOINT_PAIRS]),
        ],
        axis=0,
    )
    assert np.allclose(pts_a - centers, rad_a[:, None] * nrm_a, atol=1e-5)

    # Rigid SE(3) equivariance check.
    t4 = np.eye(4, dtype=np.float64)
    t4[:3, :3] = quat_wxyz_to_rotmat(np.array([0.0, 1.0, 0.0, 0.0]))
    t4[:3, 3] = np.array([0.2, -0.3, 1.0])
    pts_w, nrm_w, rad_w, ok_w = mano_joints_to_boundary32(
        j_cam, transform=t4, handedness="right"
    )
    assert ok_w
    assert np.allclose(pts_w, pts_a @ t4[:3, :3].T + t4[:3, 3], atol=1e-5)
    assert np.allclose(nrm_w, nrm_a @ t4[:3, :3].T, atol=1e-5)
    assert np.array_equal(rad_w, rad_a)

    # Strict missing-frame validator rejects -1.0, low-z <= 0.05, and NaN.
    bad_all_neg1 = np.full((21, 3), -1.0, dtype=np.float32)
    bad_one_neg1 = j_cam.copy()
    bad_one_neg1[7] = -1.0
    bad_low_z = j_cam.copy()
    bad_low_z[3, 2] = 0.05
    bad_nan = j_cam.copy()
    bad_nan[0, 1] = np.nan
    for bad in (bad_all_neg1, bad_one_neg1, bad_low_z, bad_nan):
        assert validate_mano_joints(bad) is False
        out_p, out_n, out_r, ok = mano_joints_to_boundary32(bad)
        assert ok is False
        assert np.all(out_p == 0.0) and np.all(out_n == 0.0) and np.all(out_r == 0.0)

    with pytest.raises(ValueError):
        validate_mano_joints(np.zeros((20, 3), dtype=np.float32))


def test_mano_thumb_opposition_and_curled_finger_normals() -> None:
    # Construct a grasping right hand: thumb opposes index across X/Z; fingers 1-4 curl >90 deg.
    j_r = np.zeros((21, 3), dtype=np.float32)
    j_r[0] = [0.0, 0.0, 0.70]
    # Thumb positioned on +X, raised toward +Z and angling across toward index (-X).
    j_r[1] = [0.030, 0.025, 0.715]
    j_r[2] = [0.048, 0.050, 0.735]
    j_r[3] = [0.045, 0.072, 0.758]
    j_r[4] = [0.035, 0.088, 0.772]
    # Fingers 1-4 (index..pinky) curled >115 deg back toward wrist/palm.
    for f, fx in enumerate((0.020, 0.0, -0.020, -0.040), start=1):
        b = 1 + f * 4
        j_r[b + 0] = [fx, 0.070, 0.700]  # MCP
        j_r[b + 1] = [fx, 0.092, 0.720]  # PIP
        j_r[b + 2] = [fx, 0.085, 0.748]  # DIP (curled >90 deg!)
        j_r[b + 3] = [fx, 0.062, 0.762]  # TIP (pointing back toward wrist!)

    for side, j_h in (
        ("right", j_r),
        ("left", j_r * np.array([-1.0, 1.0, 1.0], dtype=np.float32)),
    ):
        pts, nrm, _, ok = mano_joints_to_boundary32(j_h, handedness=side)  # type: ignore[arg-type]
        assert ok
        centers = np.concatenate(
            [
                j_h,
                np.stack([0.5 * (j_h[a] + j_h[b]) for a, b in MANO_MIDPOINT_PAIRS]),
            ],
            axis=0,
        )
        # Thumb joints/midpoint (2, 3, 4, 26) must point toward opposing index target, NOT dorsal!
        idx_target = 0.5 * (j_h[5] + j_h[8])
        for k in (2, 3, 4, 26):
            to_idx = idx_target - centers[k]
            assert float(np.dot(nrm[k], to_idx)) > 0.0
            # Boundary point must be closer to opposing index target than skeleton centerline.
            assert float(np.linalg.norm(pts[k] - idx_target)) < float(
                np.linalg.norm(centers[k] - idx_target)
            )
        # Deeply curled (>90 deg) distal segments must still face inward toward palm (never nail!).
        palm_ctr = np.mean(j_h[[0, 5, 9, 13, 17]], axis=0)
        for k in (8, 12, 16, 20, 27, 28, 29, 30):
            to_palm = palm_ctr - centers[k]
            assert float(np.dot(nrm[k], to_palm)) > 0.0
