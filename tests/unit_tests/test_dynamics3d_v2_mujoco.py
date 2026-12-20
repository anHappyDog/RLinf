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

"""Unit tests for Stage 1 V2 MuJoCo scenes, 6-DoF planners, D13 meshes, and V=3 EGL."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from rlinf.models.embodiment.dynamics3d.v2 import (  # noqa: E402
    ART_HINGE_DOOR,
    ART_HINGE_LID,
    ARTICULATED_SUBTYPES,
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    COND_PASSIVE,
    DEPTH_SCALE_M,
    DT_S,
    EE_MODE_HAND_PROXY,
    EE_MODE_PARALLEL_JAW,
    EE_MODE_POKER,
    EPISODE_LEN,
    IMG_H,
    IMG_W,
    INTERACTION_ARTICULATED,
    INTERACTION_GRASP_LIFT_SLIP,
    INTERACTION_PASSIVE_FREE,
    INTERACTION_PUSH_TOPPLE,
    INTERACTION_STACK_JAM,
    RAW_SCHEMA_VERSION,
    SEG_AGENT,
    SEG_OBJ_START,
    SEG_STATIC,
    SIM_TIMESTEP_S,
    SUBSTEPS_PER_FRAME,
    BodyAssetRecord,
    apply_initial_ee_pose,
    body_world_aabb,
    build_counterfactual_pair,
    build_scene_xml,
    ee_surface_from_pose,
    embed_d13_asset,
    euler_zyx_to_quat_wxyz,
    extract_body_state,
    extract_camera_params,
    obj_id_to_seg_id,
    parse_d13_asset,
    plan_trajectory,
    quat_wxyz_to_rotmat,
    rollout_trajectory,
    seg_map_from_mujoco,
    settle_scene_objects,
    verify_initial_settle,
)
from rlinf.models.embodiment.dynamics3d.v2.gpu_ops import (  # noqa: E402
    unproject_depth_batch,
)
from rlinf.models.embodiment.dynamics3d.v2.mujoco_scenes import (  # noqa: E402
    _build_primitive_body,
)

D13_OBJECTS_DIR = Path("/mnt/public/daibo/pickup/assets/d13_sim2real_v2/objects")


def _discover_d13_daily_xmls(limit: int = 10) -> list[Path]:
    if not D13_OBJECTS_DIR.is_dir():
        return []
    xmls = sorted(p for p in D13_OBJECTS_DIR.glob("*/*.xml") if p.name != "object.xml")
    return xmls[:limit]


def test_raw_schema_constants_and_6dof_ee_primitives() -> None:
    assert RAW_SCHEMA_VERSION == "dynamics3d_raw_v2"
    assert DT_S == pytest.approx(0.066)
    assert SIM_TIMESTEP_S == pytest.approx(0.001)
    assert SUBSTEPS_PER_FRAME == 66
    assert EPISODE_LEN == 24
    assert (IMG_H, IMG_W) == (180, 320)
    assert DEPTH_SCALE_M == pytest.approx(1e-4)
    assert (COND_PASSIVE, COND_OBSERVATIONAL, COND_INTERVENTIONAL) == (0, 1, 2)
    assert (SEG_STATIC, SEG_AGENT, SEG_OBJ_START) == (0, 1, 2)
    assert obj_id_to_seg_id(1) == SEG_OBJ_START
    assert obj_id_to_seg_id(3) == 4

    # Verify euler_zyx_to_quat_wxyz matches MuJoCo 6-DoF ee_base orientation exactly.
    rng = np.random.default_rng(11)
    xml, _ = build_scene_xml(
        INTERACTION_PUSH_TOPPLE, rng, ee_mode_override=EE_MODE_PARALLEL_JAW
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    assert float(m.opt.timestep) == pytest.approx(0.001)
    ee_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee_base")

    for rz, ry, rx in (
        (0.45, 0.72, -0.35),
        (math.pi, 0.5 * math.pi, 0.0),
        (-1.1, 0.25, 0.85),
    ):
        for jn, v in zip(
            ("ee_x", "ee_y", "ee_z", "ee_rz", "ee_ry", "ee_rx"),
            (0.45, 0.02, 0.16, rz, ry, rx),
        ):
            d.qpos[
                m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]
            ] = v
        mujoco.mj_forward(m, d)
        q_pred = euler_zyx_to_quat_wxyz(rz, ry, rx)
        assert abs(float(np.dot(q_pred, d.xquat[ee_bid]))) == pytest.approx(
            1.0, abs=1e-6
        )

    # Verify unified (pts, normals, radii) for single and batched poses across all 3 EE modes.
    for mode in (EE_MODE_PARALLEL_JAW, EE_MODE_POKER, EE_MODE_HAND_PROXY):
        pos = np.array([0.45, -0.02, 0.12], dtype=np.float64)
        q = euler_zyx_to_quat_wxyz(0.8, 1.1, -0.4)
        pts, nrm, rad = ee_surface_from_pose(
            pos, q, 0.05, finger_len=0.064, palm_half_z=0.014, ee_mode=mode
        )
        assert pts.shape == (32, 3) and pts.dtype == np.float32
        assert nrm.shape == (32, 3) and nrm.dtype == np.float32
        assert rad.shape == (32,) and rad.dtype == np.float32
        assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-5)
        assert float(rad.min()) >= 0.005

        pts_b, nrm_b, rad_b = ee_surface_from_pose(
            np.broadcast_to(pos, (5, 3)),
            np.broadcast_to(q, (5, 4)),
            np.linspace(0.0, 0.06, 5),
            ee_mode=mode,
        )
        assert (
            pts_b.shape == (5, 32, 3)
            and nrm_b.shape == (5, 32, 3)
            and rad_b.shape == (5, 32)
        )

    # Verify EE_MODE_POKER flat tip points lie at z=0 with outward normal (0, 0, -1).
    p_tip, n_tip, _ = ee_surface_from_pose(
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
        0.0,
        ee_mode=EE_MODE_POKER,
    )
    assert np.allclose(p_tip[29:, 2], 0.0, atol=1e-6)
    assert np.allclose(n_tip[29:], np.array([[0.0, 0.0, -1.0]] * 3), atol=1e-6)

    # Negative tests: unknown ee_mode / subtype / primitive kind / pair_kind raise ValueError.
    with pytest.raises(ValueError, match="Unknown ee_mode"):
        ee_surface_from_pose(
            np.zeros(3), np.array([1, 0, 0, 0]), 0.0, ee_mode="suction"
        )
    with pytest.raises(ValueError, match="Unknown ee_mode"):
        build_scene_xml(INTERACTION_PUSH_TOPPLE, rng, ee_mode_override="suction")
    with pytest.raises(ValueError, match="Unknown articulated subtype"):
        build_scene_xml(INTERACTION_ARTICULATED, rng, articulated_subtype="sliding_lid")
    with pytest.raises(ValueError, match="Unknown primitive kind"):
        _build_primitive_body(
            "invalid_prim",
            "obj0",
            (0.45, 0.0),
            0.0,
            rng,
            mass=0.2,
            friction="0.7 0.005 0.001",
            solref=0.01,
        )
    with pytest.raises(ValueError, match="Unknown pair_kind"):
        build_counterfactual_pair("unknown_pair", seed=1)


def test_lazy_v2_init_does_not_import_mujoco() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; "
        "import rlinf.models.embodiment.dynamics3d.v2.raw_schema; "
        "import rlinf.models.embodiment.dynamics3d.v2.gpu_ops; "
        "import rlinf.models.embodiment.dynamics3d.v2.metrics_v2; "
        "assert 'mujoco' not in sys.modules, 'mujoco eagerly imported!'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_body_asset_provenance_and_vertex_mesh_scale(tmp_path: Path) -> None:
    # 1. Verify vertex_mesh scale is applied in parse_d13_asset & embed_d13_asset.
    vmesh_xml = tmp_path / "scaled_tetra.xml"
    vmesh_xml.write_text(
        '<mujoco model="t"><asset>'
        '<mesh name="m" scale="-2.0 0.5 3.0" '
        'vertex="0 0 -0.01  0.02 0 -0.01  0 0.02 -0.01  0 0 0.01"/>'
        "</asset><worldbody><body>"
        '<geom name="g" type="mesh" mesh="m"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    parsed = parse_d13_asset(str(vmesh_xml))
    assert parsed.kind == "vertex_mesh"
    assert np.allclose(parsed.bbox_min, [0.0, 0.0, -0.03], atol=1e-6)
    assert np.allclose(parsed.bbox_max, [0.04, 0.01, 0.03], atol=1e-6)

    ax, bx, _, ext = embed_d13_asset(
        vmesh_xml,
        "obj0",
        (0.45, 0.0),
        0.0,
        mass=0.2,
        friction="0.75 0.005 0.001",
        solref=0.01,
    )
    assert 'scale="2 0.5 3"' in ax
    assert 'priority="1"' in bx
    assert np.allclose(ext, [0.04, 0.01, 0.06], atol=1e-6)

    # 2. Verify BodyAssetRecord across d13_xml, primitive, compound (l_block/hollow_box), and articulated.
    rng = np.random.default_rng(401)
    _, lay_v = build_scene_xml(
        INTERACTION_PUSH_TOPPLE,
        rng,
        d13_xml_paths=[vmesh_xml],
        submode="center_push",
        d13_prob=1.0,
    )
    assert len(lay_v.body_assets) == len(lay_v.obj_bodies) >= 1
    rec0 = lay_v.body_assets[0]
    assert isinstance(rec0, BodyAssetRecord)
    assert rec0.body_name == "obj0" and rec0.obj_id == 1
    assert rec0.source_kind == "d13_xml"
    assert rec0.xml_path == str(vmesh_xml.resolve())
    assert rec0.abs_scale is True and rec0.scale_mult == pytest.approx(1.0)

    _, lay_s = build_scene_xml(
        INTERACTION_STACK_JAM, np.random.default_rng(402), submode="stack_center_place"
    )
    assert [r.body_name for r in lay_s.body_assets] == ["obj0", "obj1"]
    assert [r.obj_id for r in lay_s.body_assets] == [1, 2]
    assert all(
        r.source_kind == "primitive" and len(r.prim_geoms) == 1
        for r in lay_s.body_assets
    )

    # Find both l_block (2-geom) and hollow_box (5-geom) compound scenes deterministically.
    compound_sizes: set[int] = set()
    for sd in range(80):
        _, lay_p = build_scene_xml(
            INTERACTION_PASSIVE_FREE, np.random.default_rng(450 + sd), d13_prob=0.0
        )
        for rec in lay_p.body_assets:
            if rec.source_kind == "compound":
                assert len(rec.prim_geoms) in (2, 5)
                compound_sizes.add(len(rec.prim_geoms))
    assert {2, 5}.issubset(compound_sizes), (
        f"Expected both 2-geom l_block and 5-geom hollow_box, got {compound_sizes}"
    )

    _, lay_a = build_scene_xml(
        INTERACTION_ARTICULATED,
        np.random.default_rng(403),
        articulated_subtype=ART_HINGE_LID,
        hidden_locked=False,
    )
    assert len(lay_a.body_assets) == 1
    assert lay_a.body_assets[0].source_kind == "articulated"
    assert len(lay_a.body_assets[0].prim_geoms) == 2


def test_friction_priority_governs_contacts_and_handles() -> None:
    # P0.2: Verify object friction_scale directly governs table-object AND finger-object d.contact.friction.
    for f_scale in (0.18, 1.6):
        rng = np.random.default_rng(510)
        xml, lay = build_scene_xml(
            INTERACTION_GRASP_LIFT_SLIP,
            rng,
            submode="clean_lift",
            friction_scale=f_scale,
            mass_scale=1.0,
            ee_mode_override=EE_MODE_PARALLEL_JAW,
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        expected_mu = round(0.75 * f_scale, 3)

        # Check table-object contact friction.
        tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        obj0_gids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in lay.obj_geoms
            if g.startswith("obj0_")
        }
        ee_gids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in lay.ee_geoms
        }
        tbl_mus = [
            float(d.contact[i].friction[0])
            for i in range(d.ncon)
            if {int(d.contact[i].geom1), int(d.contact[i].geom2)} & obj0_gids
            and tbl_gid in (int(d.contact[i].geom1), int(d.contact[i].geom2))
        ]
        assert tbl_mus, "Expected settled table-object contact"
        assert all(mu == pytest.approx(expected_mu, abs=1e-4) for mu in tbl_mus)

        # Step through grasp closure and verify finger-object contact friction equals expected_mu.
        plan = plan_trajectory(m, d, lay, np.random.default_rng(511))
        apply_initial_ee_pose(m, d, plan, lay)
        finger_mus: list[float] = []
        for t in range(1, 12):
            d.ctrl[:3], d.ctrl[3:6] = plan.xyz[t], plan.euler_zyx[t]
            d.ctrl[6] = d.ctrl[7] = 0.5 * float(plan.grip_w[t])
            for _ in range(SUBSTEPS_PER_FRAME):
                mujoco.mj_step(m, d)
                for ci in range(d.ncon):
                    g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
                    if (g1 in ee_gids and g2 in obj0_gids) or (
                        g2 in ee_gids and g1 in obj0_gids
                    ):
                        finger_mus.append(float(d.contact[ci].friction[0]))
        assert finger_mus, "Expected finger-object contact during grasp"
        assert all(mu == pytest.approx(expected_mu, abs=1e-4) for mu in finger_mus)

    # Verify articulated handle keeps priority=2 and friction=1.6 even when scene friction_scale is low.
    rng_a = np.random.default_rng(520)
    xml_a, lay_a = build_scene_xml(
        INTERACTION_ARTICULATED,
        rng_a,
        articulated_subtype=ART_HINGE_DOOR,
        hidden_locked=False,
        friction_scale=0.3,
    )
    ma = mujoco.MjModel.from_xml_string(xml_a)
    hdl_gid = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_GEOM, lay_a.obj_geoms[-1])
    assert int(ma.geom_priority[hdl_gid]) == 2
    assert float(ma.geom_friction[hdl_gid, 0]) == pytest.approx(1.6, abs=1e-5)


def test_d13_daily_mesh_loading_zero_rgb_and_25_stress_seeds() -> None:
    daily = _discover_d13_daily_xmls(limit=25)
    if len(daily) < 10:
        pytest.skip(
            f"D13 objects directory unavailable or incomplete at {D13_OBJECTS_DIR}"
        )

    for i, xml_path in enumerate(daily[:10]):
        rng = np.random.default_rng(5100 + i)
        xml, lay = build_scene_xml(
            INTERACTION_PUSH_TOPPLE,
            rng,
            d13_xml_paths=[xml_path],
            submode="center_push",
            d13_prob=1.0,
        )
        assert "<texture" not in xml and "<material" not in xml
        assert str(xml_path.parent.resolve()) in xml
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        sr = settle_scene_objects(m, d, lay)
        assert sr.ok, f"D13 mesh {xml_path.name} failed settle gate: {sr}"
        assert sr.min_contact_dist_m >= -0.0005
        assert sr.max_drift_m < 0.0005
        assert sr.max_lin_vel_mps < 0.005

    # P1 stress test: 25/25 D13 stress seeds across tilted drops, multi-object, walls, and grasp.
    all_daily = _discover_d13_daily_xmls(limit=120)
    for s in range(25):
        rng = np.random.default_rng(6000 + s)
        case = s % 5
        if case == 0:
            xml, lay = build_scene_xml(
                INTERACTION_PASSIVE_FREE,
                rng,
                d13_xml_paths=all_daily,
                passive_drop=True,
                d13_prob=1.0,
            )
        elif case == 1:
            xml, lay = build_scene_xml(
                INTERACTION_PASSIVE_FREE,
                rng,
                d13_xml_paths=all_daily,
                passive_drop=False,
                d13_prob=1.0,
            )
        elif case == 2:
            xml, lay = build_scene_xml(
                INTERACTION_PUSH_TOPPLE,
                rng,
                d13_xml_paths=all_daily,
                submode="push_into_wall",
                d13_prob=1.0,
            )
        elif case == 3:
            xml, lay = build_scene_xml(
                INTERACTION_PUSH_TOPPLE,
                rng,
                d13_xml_paths=all_daily,
                submode="push_a_into_b",
                d13_prob=1.0,
            )
        else:
            xml, lay = build_scene_xml(
                INTERACTION_GRASP_LIFT_SLIP,
                rng,
                d13_xml_paths=all_daily,
                submode="clean_lift",
                d13_prob=1.0,
            )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        sr = settle_scene_objects(m, d, lay)
        assert sr.ok, f"D13 stress seed={6000 + s} (case={case}) failed settle: {sr}"

    # Also verify inline vertex-mesh (cone) and primitive box (cube) D13 object.xml variants.
    for glob_pat in ("cone_*/object.xml", "cube_*/object.xml"):
        matches = sorted(D13_OBJECTS_DIR.glob(glob_pat))
        if matches:
            rng = np.random.default_rng(5200)
            xml, lay = build_scene_xml(
                INTERACTION_PUSH_TOPPLE,
                rng,
                d13_xml_paths=[matches[0]],
                submode="center_push",
                d13_prob=1.0,
            )
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            assert settle_scene_objects(m, d, lay).ok


@pytest.mark.parametrize("subtype", ARTICULATED_SUBTYPES)
def test_articulated_all_four_families_locked_vs_unlocked(subtype: str) -> None:
    for s in range(2):
        (ma, da, la, pa), (mb, db, lb, pb) = build_counterfactual_pair(
            "locked_vs_unlocked", seed=1200 + s * 31, articulated_subtype=subtype
        )
        assert np.array_equal(da.qpos, db.qpos), "t=0 qpos must be bit-identical"
        bids_a = [
            mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_BODY, b) for b in la.obj_bodies
        ]
        bids_b = [
            mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_BODY, b) for b in lb.obj_bodies
        ]
        assert verify_initial_settle(ma, da, bids_a).ok
        assert verify_initial_settle(mb, db, bids_b).ok

        ha = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_GEOM, la.obj_geoms[-1])
        hb = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_GEOM, lb.obj_geoms[-1])
        h_loc_a = ma.geom_pos[ha].copy()
        h_loc_b = mb.geom_pos[hb].copy()

        out_u = rollout_trajectory(ma, da, pa, la)
        out_l = rollout_trajectory(mb, db, pb, lb)

        # P0.4: Pre-contact diff (t=0..3) < 0.05 mm on BOTH art_qpos AND handle world position!
        q_pre_diff = float(
            np.max(np.abs(out_u["art_qpos"][:4] - out_l["art_qpos"][:4]))
        )
        assert q_pre_diff < 5e-5, (
            f"{subtype} pre-contact art_qpos diff {q_pre_diff:.6f} >= 5e-5"
        )
        rot_u = quat_wxyz_to_rotmat(out_u["body_poses"][:4, 0, 3:])
        rot_l = quat_wxyz_to_rotmat(out_l["body_poses"][:4, 0, 3:])
        hdl_u_pre = out_u["body_poses"][:4, 0, :3] + np.einsum(
            "tij,j->ti", rot_u, h_loc_a
        )
        hdl_l_pre = out_l["body_poses"][:4, 0, :3] + np.einsum(
            "tij,j->ti", rot_l, h_loc_b
        )
        hdl_pre_diff = float(np.max(np.linalg.norm(hdl_u_pre - hdl_l_pre, axis=-1)))
        assert hdl_pre_diff < 5e-5, (
            f"{subtype} pre-contact handle diff {hdl_pre_diff * 1000:.4f} mm >= 0.05 mm"
        )

        # Handle displacement and joint travel checks.
        hdl_u = float(np.linalg.norm(da.geom_xpos[ha] - la.articulated.handle_pos))
        hdl_l = float(np.linalg.norm(db.geom_xpos[hb] - lb.articulated.handle_pos))
        q_u = float(np.max(np.abs(out_u["art_qpos"] - out_u["art_qpos"][0])))

        assert hdl_l < 0.002, (
            f"{subtype} locked handle moved {hdl_l * 1000:.2f} mm >= 2 mm"
        )
        if subtype == ART_HINGE_LID:
            assert math.degrees(q_u) >= 40.0, (
                f"{subtype} unlocked opened only {math.degrees(q_u):.1f} deg"
            )
            assert hdl_u >= 0.040, (
                f"{subtype} unlocked handle moved only {hdl_u * 1000:.1f} mm"
            )
        elif subtype == ART_HINGE_DOOR:
            assert math.degrees(q_u) >= 25.0, (
                f"{subtype} unlocked opened only {math.degrees(q_u):.1f} deg"
            )
            assert hdl_u >= 0.030, (
                f"{subtype} unlocked handle moved only {hdl_u * 1000:.1f} mm"
            )
        else:
            assert q_u >= 0.040, f"{subtype} unlocked slid only {q_u * 1000:.1f} mm"
            assert hdl_u >= 0.040

        # Verify independent link & geom_to_body_id mapping.
        st = extract_body_state(ma, da, la)
        assert st["body_poses"].shape == (len(la.obj_bodies), 7)
        assert st["geom_to_body_id"].shape == (ma.ngeom,)
        assert int(st["geom_to_seg_id"][ha]) == SEG_OBJ_START
        cab_gid = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_GEOM, la.static_geoms[1])
        assert int(st["geom_to_seg_id"][cab_gid]) == SEG_STATIC
        assert int(st["geom_to_tracked_idx"][cab_gid]) == -1


def test_grasp_clean_lift_side_lift_true_slip_and_observed_grip_w() -> None:
    daily = _discover_d13_daily_xmls(limit=6)
    # 1. Top-down clean_lift (parallel_jaw + hand_proxy) lifts >= 40 mm & records ee_grip_w.
    for mode in (EE_MODE_PARALLEL_JAW, EE_MODE_HAND_PROXY):
        rng = np.random.default_rng(2102 if mode == EE_MODE_PARALLEL_JAW else 2104)
        xml, lay = build_scene_xml(
            INTERACTION_GRASP_LIFT_SLIP,
            rng,
            d13_xml_paths=daily,
            submode="clean_lift",
            friction_scale=1.3,
            mass_scale=0.8,
            ee_mode_override=mode,
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        plan = plan_trajectory(m, d, lay, rng)
        out = rollout_trajectory(m, d, plan, lay)
        z = out["body_poses"][:, 0, 2]
        assert float(z.max() - z[0]) >= 0.040
        assert float(z[-1] - z[0]) >= 0.040

        # P0.6: Observed ee_grip_w & ee_finger_qpos accuracy.
        gw = out["ee_grip_w"]
        fq = out["ee_finger_qpos"]
        assert gw.shape == (EPISODE_LEN,) and gw.dtype == np.float32
        assert fq.shape == (EPISODE_LEN, 2) and fq.dtype == np.float32
        assert np.allclose(gw, fq[:, 0] + fq[:, 1], atol=1e-6)
        assert float(gw[0]) == pytest.approx(float(plan.grip_w[0]), abs=1e-5)
        # During closed grasp, fingers physically rest on object (> 15 mm wide).
        assert float(gw[14]) > 0.015 and float(gw[14]) < float(plan.grip_w[0])

    # 2. 6-DoF horizontal side grasp lifts >= 40 mm.
    rng = np.random.default_rng(2200)
    xml, lay = build_scene_xml(
        INTERACTION_GRASP_LIFT_SLIP,
        rng,
        submode="side_clean_lift",
        friction_scale=1.2,
        mass_scale=0.8,
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    assert settle_scene_objects(m, d, lay).ok
    out = rollout_trajectory(m, d, plan_trajectory(m, d, lay, rng), lay)
    z = out["body_poses"][:, 0, 2]
    assert float(z[-1] - z[0]) >= 0.040

    # 3. true_slip_drop actually lifts 30+ mm FIRST and then drops back down.
    rng = np.random.default_rng(2300)
    xml, lay = build_scene_xml(
        INTERACTION_GRASP_LIFT_SLIP,
        rng,
        submode="true_slip_drop",
        friction_scale=0.55,
        mass_scale=1.3,
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    assert settle_scene_objects(m, d, lay).ok
    out = rollout_trajectory(m, d, plan_trajectory(m, d, lay, rng), lay)
    z = out["body_poses"][:, 0, 2]
    assert float(z.max() - z[0]) >= 0.030, (
        f"true_slip_drop peak lift was {(z.max() - z[0]) * 1000:.1f} mm"
    )
    assert float(z.max() - z[-1]) >= 0.025, (
        f"true_slip_drop did not drop back (end_dz={(z[-1] - z[0]) * 1000:.1f} mm)"
    )


def test_passive_push_stack_and_clean_counterfactual_twins() -> None:
    # P1: passive_static has contact_obj_env == False and zero impulse & ee_grip_w == 0.
    rng_s = np.random.default_rng(3000)
    xml_s, lay_s = build_scene_xml(INTERACTION_PASSIVE_FREE, rng_s, passive_drop=False)
    ms, ds = mujoco.MjModel.from_xml_string(xml_s), None
    ds = mujoco.MjData(ms)
    assert settle_scene_objects(ms, ds, lay_s).ok
    out_s = rollout_trajectory(ms, ds, plan_trajectory(ms, ds, lay_s, rng_s), lay_s)
    assert all(
        not c.contact_obj_env and c.obj_env_impulse_sum_ns == 0.0
        for c in out_s["contacts"]
    )
    assert all(c.contact_impulse_sum_ns == 0.0 for c in out_s["contacts"])
    assert np.all(out_s["ee_grip_w"] == 0.0) and np.all(out_s["ee_finger_qpos"] == 0.0)

    # Passive drop falls and records active obj-env impact impulse.
    rng = np.random.default_rng(3001)
    xml, lay = build_scene_xml(INTERACTION_PASSIVE_FREE, rng, passive_drop=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    assert settle_scene_objects(m, d, lay).ok
    out = rollout_trajectory(m, d, plan_trajectory(m, d, lay, rng), lay)
    assert (
        float(
            np.linalg.norm(out["body_poses"][-1, 0, :3] - out["body_poses"][0, 0, :3])
        )
        >= 0.030
    )
    assert any(
        c.contact_obj_env
        and c.obj_env_impulse_sum_ns > 0.0
        and c.contact_impulse_sum_ns > 0.0
        for c in out["contacts"]
    )

    # Push null_hover maintains clearance (zero EE contact & zero impulse), poker pushes cleanly.
    for sub, mode, expect_contact in (
        ("null_hover", EE_MODE_PARALLEL_JAW, False),
        ("center_push", EE_MODE_POKER, True),
        ("high_com_topple", EE_MODE_PARALLEL_JAW, True),
        ("push_a_into_b", EE_MODE_PARALLEL_JAW, True),
    ):
        rng = np.random.default_rng(3100)
        xml, lay = build_scene_xml(
            INTERACTION_PUSH_TOPPLE, rng, submode=sub, ee_mode_override=mode
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        out = rollout_trajectory(m, d, plan_trajectory(m, d, lay, rng), lay)
        if mode == EE_MODE_POKER:
            assert np.all(out["ee_grip_w"] == 0.0) and np.all(
                out["ee_finger_qpos"] == 0.0
            )
        has_ee = any(c.contact_ee for c in out["contacts"])
        assert has_ee is expect_contact
        if not expect_contact:
            assert all(
                c.contact_onset_substep == -1
                and c.ee_impulse_sum_ns == 0.0
                and c.contact_impulse_sum_ns == 0.0
                for c in out["contacts"]
            )
        else:
            assert any(
                c.contact_onset_substep >= 0
                and c.ee_impulse_sum_ns > 0.0
                and c.contact_impulse_sum_ns > 0.0
                for c in out["contacts"]
            )

    # Stack stable center vs eccentric topple + wall_channel_jam.
    z_ends = {}
    for sub in ("stack_center_place", "stack_eccentric_topple", "wall_channel_jam"):
        rng = np.random.default_rng(3200)
        xml, lay = build_scene_xml(
            INTERACTION_STACK_JAM,
            rng,
            submode=sub,
            friction_scale=1.1,
            mass_scale=0.9,
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        out = rollout_trajectory(m, d, plan_trajectory(m, d, lay, rng), lay)
        z_ends[sub] = float(out["body_poses"][-1, 0, 2]) - lay.table_z
    assert z_ends["stack_center_place"] >= 0.055
    assert z_ends["stack_eccentric_topple"] <= 0.035

    # P0.5: All 5 clean counterfactual twins (exact bit-identical t=0, no double-confounding).
    for kind in (
        "left_vs_right",
        "push_vs_hover",
        "locked_vs_unlocked",
        "grasp_hold_vs_release",
        "lift_vs_slip",
    ):
        (ma, da, la, pa), (mb, db, lb, pb) = build_counterfactual_pair(kind, seed=7100)
        assert np.array_equal(da.qpos, db.qpos), f"{kind} t=0 qpos not bit-identical"
        oa = rollout_trajectory(ma, da, pa, la)
        ob = rollout_trajectory(mb, db, pb, lb)

        if kind == "grasp_hold_vs_release":
            assert la.mass_scale == lb.mass_scale
            assert la.friction_scale == lb.friction_scale
            assert np.array_equal(pa.xyz, pb.xyz)
            assert np.array_equal(pa.euler_zyx, pb.euler_zyx)
            diff_idx = np.flatnonzero(pb.grip_w > pa.grip_w)
            assert diff_idx.size > 0
            t_div = int(diff_idx[0])
            assert 10 <= t_div <= 18
            assert np.array_equal(pa.grip_w[:t_div], pb.grip_w[:t_div])
            assert np.all(pb.grip_w[t_div:] > pa.grip_w[t_div:])
            za, zb = oa["body_poses"][:, 0, 2], ob["body_poses"][:, 0, 2]
            assert float(za[-1] - za[0]) >= 0.040
            assert float(zb.max() - zb[-1]) >= 0.025
        elif kind == "lift_vs_slip":
            assert np.array_equal(pa.xyz, pb.xyz)
            assert np.array_equal(pa.euler_zyx, pb.euler_zyx)
            assert np.array_equal(pa.grip_w, pb.grip_w)
            assert la.friction_scale != lb.friction_scale
            assert la.mass_scale != lb.mass_scale
            za, zb = oa["body_poses"][:, 0, 2], ob["body_poses"][:, 0, 2]
            assert float(za[-1] - za[0]) >= 0.060, (
                f"lift_vs_slip arm A lifted only {(za[-1] - za[0]) * 1000:.1f} mm"
            )
            assert float(zb[-1] - zb[0]) <= 0.015, (
                f"lift_vs_slip arm B failed to slip (end_dz={(zb[-1] - zb[0]) * 1000:.1f} mm)"
            )
        else:
            div = float(
                np.linalg.norm(
                    oa["body_poses"][-1, 0, :3] - ob["body_poses"][-1, 0, :3]
                )
            )
            assert div >= 0.025, (
                f"{kind} counterfactual divergence too small: {div * 1000:.1f} mm"
            )


def test_wrist_camera_above_table_across_20_rollouts() -> None:
    # P0.3: Wrist camera stays well above the table (z > 0.03 m) across 20 articulated + side-grasp rollouts.
    min_wrist_z = float("inf")
    for i in range(20):
        rng = np.random.default_rng(9000 + i)
        if i < 16:
            xml, lay = build_scene_xml(
                INTERACTION_ARTICULATED,
                rng,
                articulated_subtype=ARTICULATED_SUBTYPES[i % 4],
                hidden_locked=False,
            )
        else:
            xml, lay = build_scene_xml(
                INTERACTION_GRASP_LIFT_SLIP, rng, submode="side_clean_lift"
            )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        plan = plan_trajectory(m, d, lay, rng)
        w_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        apply_initial_ee_pose(m, d, plan, lay)
        for t in range(plan.xyz.shape[0]):
            if t > 0:
                d.ctrl[:3], d.ctrl[3:6] = plan.xyz[t], plan.euler_zyx[t]
                if not lay.gripper.poker_mode:
                    d.ctrl[6] = d.ctrl[7] = 0.5 * float(plan.grip_w[t])
                for _ in range(SUBSTEPS_PER_FRAME):
                    mujoco.mj_step(m, d)
            min_wrist_z = min(min_wrist_z, float(d.cam_xpos[w_cid, 2]))
    assert min_wrist_z > 0.03, (
        f"Wrist camera dropped to z={min_wrist_z:.4f} m <= 0.03 m"
    )


def test_v3_egl_depth_camera_params_roundtrip_and_seg_map() -> None:
    # 1. Active scene: ext0, ext1 (world-fixed) + wrist (rigidly attached to ee_base).
    rng = np.random.default_rng(8100)
    xml, lay = build_scene_xml(
        INTERACTION_ARTICULATED,
        rng,
        articulated_subtype=ART_HINGE_DOOR,
        hidden_locked=False,
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    settle_scene_objects(m, d, lay)
    plan = plan_trajectory(m, d, lay, rng)
    mujoco.mj_forward(m, d)

    ee_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee_base")
    w_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    assert lay.camera_names == ("ext0", "ext1", "wrist")
    assert int(m.cam_bodyid[w_cid]) == ee_bid, (
        "wrist camera must be a rigid child of ee_base"
    )
    for ext_name in ("ext0", "ext1"):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, ext_name)
        assert int(m.cam_bodyid[cid]) == 0, f"{ext_name} must be world-fixed"

    # Verify wrist camera moves rigidly in ee_base local frame across arbitrary 6-DoF motion.
    c_pos_a = d.cam_xpos[w_cid].copy()
    local_a = d.xmat[ee_bid].reshape(3, 3).T @ (c_pos_a - d.xpos[ee_bid])
    rollout_trajectory(m, d, plan, lay)
    c_pos_b = d.cam_xpos[w_cid].copy()
    local_b = d.xmat[ee_bid].reshape(3, 3).T @ (c_pos_b - d.xpos[ee_bid])
    assert float(np.linalg.norm(c_pos_b - c_pos_a)) > 0.05
    assert np.allclose(local_a, local_b, atol=1e-6)

    # P1: Verify extract_camera_params + gpu_ops.unproject_depth_batch round-trip & seg_map_from_mujoco.
    st = extract_body_state(m, d, lay)
    cam_k, cam2world = extract_camera_params(m, d, lay.camera_names, h=IMG_H, w=IMG_W)
    assert cam_k.shape == (3, 3, 3) and cam_k.dtype == np.float32
    assert cam2world.shape == (3, 4, 4) and cam2world.dtype == np.float32

    renderer = mujoco.Renderer(m, height=IMG_H, width=IMG_W)
    depths_u16 = np.zeros((3, IMG_H, IMG_W), dtype=np.uint16)
    segs_u8 = np.zeros((3, IMG_H, IMG_W), dtype=np.uint8)
    tbl_masks = np.zeros((3, IMG_H, IMG_W), dtype=bool)
    tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    for vi, cname in enumerate(lay.camera_names):
        renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=cname)
        depth = renderer.render()
        assert depth.shape == (IMG_H, IMG_W)
        valid = np.isfinite(depth) & (depth > 0.02) & (depth < 4.0)
        assert float(valid.mean()) > 0.25, f"Camera {cname} valid depth ratio too low"
        depths_u16[vi] = np.round(np.where(valid, depth, 0.0) / DEPTH_SCALE_M).astype(
            np.uint16
        )

        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera=cname)
        raw_seg = renderer.render()
        segs_u8[vi] = seg_map_from_mujoco(raw_seg, st["geom_to_seg_id"])
        tbl_masks[vi] = (raw_seg[..., 0] == tbl_gid) & (
            raw_seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        )
        # Sky pixels (raw_seg[..., 0] < 0) must map strictly to SEG_STATIC (0).
        sky = raw_seg[..., 0] < 0
        if np.any(sky):
            assert np.all(segs_u8[vi][sky] == SEG_STATIC)
    renderer.close()

    # Explicitly test seg_map_from_mujoco(-1) on both 2D and 3D inputs.
    lut_test = np.array([SEG_STATIC, SEG_OBJ_START, SEG_AGENT], dtype=np.int32)
    raw_2d = np.array([[-1, 0, 1, 2, 99]], dtype=np.int32)
    mapped_2d = seg_map_from_mujoco(raw_2d, lut_test)
    assert mapped_2d.tolist() == [
        [SEG_STATIC, SEG_STATIC, SEG_OBJ_START, SEG_AGENT, SEG_STATIC]
    ]

    # Round-trip unproject_depth_batch on ext0/ext1: table pixels must land on lay.table_z with normal +Z!
    xyz_w, nrm_w, val_m = unproject_depth_batch(
        torch.from_numpy(depths_u16[:2]),
        torch.from_numpy(cam_k[:2]),
        torch.from_numpy(cam2world[:2]),
        seg_id=torch.from_numpy(segs_u8[:2]),
    )
    tbl_val = val_m.numpy() & tbl_masks[:2]
    assert int(tbl_val.sum()) > 500, "Expected >= 500 valid unprojected table pixels"
    table_z = xyz_w.numpy()[tbl_val, 2] - lay.table_z
    table_nz = nrm_w.numpy()[tbl_val, 2]
    assert float(np.median(np.abs(table_z))) < 0.001, (
        f"Unprojected table median |z - table_z|={np.median(np.abs(table_z)) * 1000:.3f} mm >= 1 mm"
    )
    assert float(np.percentile(np.abs(table_z), 99)) < 0.002
    assert float(np.median(table_nz)) > 0.995, (
        f"Unprojected table median normal z={np.median(table_nz):.4f} <= 0.995"
    )

    # 2. Passive scene: ext0, ext1, ext2 all world-fixed and valid in EGL depth.
    rng_p = np.random.default_rng(8200)
    xml_p, lay_p = build_scene_xml(INTERACTION_PASSIVE_FREE, rng_p, passive_drop=False)
    mp = mujoco.MjModel.from_xml_string(xml_p)
    dp = mujoco.MjData(mp)
    mujoco.mj_forward(mp, dp)
    assert lay_p.camera_names == ("ext0", "ext1", "ext2")
    rp = mujoco.Renderer(mp, height=IMG_H, width=IMG_W)
    rp.enable_depth_rendering()
    for cname in lay_p.camera_names:
        assert (
            int(mp.cam_bodyid[mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_CAMERA, cname)])
            == 0
        )
        rp.update_scene(dp, camera=cname)
        depth = rp.render()
        assert depth.shape == (IMG_H, IMG_W)
        valid = np.isfinite(depth) & (depth > 0.02) & (depth < 4.0)
        assert float(valid.mean()) > 0.25
    rp.close()


def test_v3_wide_physics_clutter_large_objects_primitives_and_camera_rig() -> None:
    masses, obj_mus, tbl_mus, drs, f_frs, f_mus, tbl_zs = [], [], [], [], [], [], []
    ext_fovys, wrist_fovys, wrist_ys = [], [], []
    n_objs_list, max_exts = [], []
    arm_occ_flags = []

    for i in range(60):
        rng = np.random.default_rng(12000 + i)
        itype = (
            INTERACTION_PASSIVE_FREE,
            INTERACTION_PUSH_TOPPLE,
            INTERACTION_GRASP_LIFT_SLIP,
        )[i % 3]
        xml, lay = build_scene_xml(itype, rng, d13_prob=0.0)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok

        masses.append(lay.mass_scale)
        obj_mus.append(0.75 * lay.friction_scale)
        tbl_mus.append(lay.table_friction)
        drs.append(lay.solref_dampratio)
        tbl_zs.append(lay.table_z)
        n_objs_list.append(len(lay.obj_bodies))

        tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        assert float(m.geom_friction[tbl_gid, 0]) == pytest.approx(
            lay.table_friction, abs=1e-3
        )
        if lay.gripper.enabled:
            f_frs.append(lay.gripper.finger_forcerange)
            f_mus.append(lay.gripper.finger_friction)
            arm_occ_flags.append(lay.gripper.arm_occlusion)
            wrist_ys.append(lay.gripper.wrist_pos[1])
            w_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
            wrist_fovys.append(float(m.cam_fovy[w_cid]))
        for cname in lay.camera_names:
            if cname.startswith("ext"):
                cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cname)
                ext_fovys.append(float(m.cam_fovy[cid]))
        for bname in lay.obj_bodies:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            bmin, bmax = body_world_aabb(m, d, bid)
            max_exts.append(float(np.max(bmax - bmin)))

    # Wide physics randomization bounds.
    assert min(masses) < 0.45 and max(masses) > 2.2
    assert min(obj_mus) < 0.30 and max(obj_mus) > 1.35
    assert min(tbl_mus) < 0.40 and max(tbl_mus) > 1.15
    assert min(drs) < 0.72 and max(drs) > 1.08
    assert min(f_frs) < 25.0 and max(f_frs) > 65.0
    assert min(f_mus) < 0.85 and max(f_mus) > 1.70
    assert min(tbl_zs) < -0.012 and max(tbl_zs) > 0.012

    # 3-4 object clutter & large objects (> 15 cm).
    assert any(n >= 3 for n in n_objs_list), f"No 3-4 object clutter in {n_objs_list}"
    assert max(max_exts) >= 0.16, f"No large object >15cm: max={max(max_exts):.3f}m"
    assert sum(e >= 0.14 for e in max_exts) >= 8

    # Camera rig randomization (ext fovy 40..68, wrist fovy 42..66, bilateral side mounts).
    assert min(ext_fovys) < 44.0 and max(ext_fovys) > 63.0
    assert min(wrist_fovys) < 47.0 and max(wrist_fovys) > 61.0
    assert min(wrist_ys) < -0.06 and max(wrist_ys) > 0.06
    assert any(arm_occ_flags) and not all(arm_occ_flags)

    # New primitives (sphere, rolling_cylinder, hollow_box) build & settle cleanly.
    for pkind in ("sphere", "rolling_cylinder", "hollow_box"):
        rng_p = np.random.default_rng(12900)
        bx, _, _, _, src_k, pgeoms = _build_primitive_body(
            pkind,
            "obj0",
            (0.45, 0.0),
            0.3,
            rng_p,
            mass=0.25,
            friction="0.7 0.005 0.002",
            solref=0.01,
        )
        assert (
            (src_k == "compound" and len(pgeoms) == 5)
            if pkind == "hollow_box"
            else (src_k == "primitive" and len(pgeoms) == 1)
        )
        xml_p = (
            '<mujoco><compiler angle="radian"/>'
            '<option timestep="0.001" integrator="implicitfast" cone="elliptic"/>'
            '<worldbody><geom name="table_top" type="box" pos="0.45 0 -0.05" size="0.7 0.7 0.05"/>'
            f"{bx}</worldbody></mujoco>"
        )
        m_p = mujoco.MjModel.from_xml_string(xml_p)
        d_p = mujoco.MjData(m_p)
        for _ in range(400):
            mujoco.mj_step(m_p, d_p)
            d_p.qvel[:] *= 0.96
        d_p.qvel[:] = 0.0
        mujoco.mj_forward(m_p, d_p)
        bid = mujoco.mj_name2id(m_p, mujoco.mjtObj.mjOBJ_BODY, "obj0")
        assert verify_initial_settle(m_p, d_p, [bid]).ok


def test_v3_planner_6dof_roll_oblique_pitch_timings_and_new_primitives() -> None:
    # 1. Verify non-zero ee_rx and continuous oblique ee_ry across push & grasp rollouts.
    rx_deg: list[float] = []
    ry_deg: list[float] = []
    for i in range(30):
        rng = np.random.default_rng(13000 + i)
        itype = INTERACTION_PUSH_TOPPLE if i % 2 == 0 else INTERACTION_GRASP_LIFT_SLIP
        xml, lay = build_scene_xml(itype, rng, d13_prob=0.0)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        assert settle_scene_objects(m, d, lay).ok
        plan = plan_trajectory(m, d, lay, rng)
        rx_deg.extend(np.rad2deg(plan.euler_zyx[:, 2]).tolist())
        ry_deg.extend(np.rad2deg(plan.euler_zyx[:, 1]).tolist())
    assert min(rx_deg) < -20.0 and max(rx_deg) > 20.0
    assert min(ry_deg) < -15.0 and max(ry_deg) > 60.0
    assert any(15.0 < y < 55.0 for y in ry_deg)

    # 2. Verify grasp_hold_vs_release covers randomized release frames [10..18] & lift heights [0.05..0.22].
    t_divs: set[int] = set()
    lift_hs: list[float] = []
    for s in range(16):
        (ma, da, la, pa), (mb, db, lb, pb) = build_counterfactual_pair(
            "grasp_hold_vs_release", seed=13200 + s
        )
        t_div = int(np.flatnonzero(pb.grip_w > pa.grip_w)[0])
        assert 10 <= t_div <= 18
        t_divs.add(t_div)
        lift_hs.append(float(pa.xyz[:, 2].max() - pa.xyz[:, 2].min()))
    assert len(t_divs) >= 5, f"Release frames not sufficiently varied: {sorted(t_divs)}"
    assert min(lift_hs) < 0.08 and max(lift_hs) > 0.16

    # 3. Verify new primitives: pull_drag, place_set_down, fast_lift_transport.
    rng_pull = np.random.default_rng(13400)
    xml_p, lay_p = build_scene_xml(
        INTERACTION_PUSH_TOPPLE,
        rng_pull,
        submode="pull_drag",
        friction_scale=1.0,
        mass_scale=0.8,
        d13_prob=0.0,
    )
    mp = mujoco.MjModel.from_xml_string(xml_p)
    dp = mujoco.MjData(mp)
    assert settle_scene_objects(mp, dp, lay_p).ok
    out_p = rollout_trajectory(mp, dp, plan_trajectory(mp, dp, lay_p, rng_pull), lay_p)
    pull_disp = float(
        np.linalg.norm(
            out_p["body_poses"][:, 0, :3] - out_p["body_poses"][0, 0, :3], axis=-1
        ).max()
    )
    assert pull_disp >= 0.030, f"pull_drag moved only {pull_disp * 1000:.1f} mm"

    rng_pl = np.random.default_rng(13401)
    xml_pl, lay_pl = build_scene_xml(
        INTERACTION_GRASP_LIFT_SLIP,
        rng_pl,
        submode="place_set_down",
        friction_scale=1.3,
        mass_scale=0.8,
        d13_prob=0.0,
        ee_mode_override=EE_MODE_PARALLEL_JAW,
    )
    mpl = mujoco.MjModel.from_xml_string(xml_pl)
    dpl = mujoco.MjData(mpl)
    assert settle_scene_objects(mpl, dpl, lay_pl).ok
    out_pl = rollout_trajectory(
        mpl, dpl, plan_trajectory(mpl, dpl, lay_pl, rng_pl), lay_pl
    )
    z_pl = out_pl["body_poses"][:, 0, 2]
    xy_pl = float(
        np.linalg.norm(out_pl["body_poses"][-1, 0, :2] - out_pl["body_poses"][0, 0, :2])
    )
    assert float(z_pl.max() - z_pl[0]) >= 0.040
    assert abs(float(z_pl[-1] - z_pl[0])) < 0.015
    assert xy_pl >= 0.050

    rng_ft = np.random.default_rng(13402)
    xml_ft, lay_ft = build_scene_xml(
        INTERACTION_GRASP_LIFT_SLIP,
        rng_ft,
        submode="fast_lift_transport",
        friction_scale=1.3,
        mass_scale=0.8,
        d13_prob=0.0,
    )
    mft = mujoco.MjModel.from_xml_string(xml_ft)
    dft = mujoco.MjData(mft)
    assert settle_scene_objects(mft, dft, lay_ft).ok
    plan_ft = plan_trajectory(mft, dft, lay_ft, rng_ft)
    peak_step_m = float(np.linalg.norm(np.diff(plan_ft.xyz, axis=0), axis=-1).max())
    assert peak_step_m >= 0.025, (
        f"fast_lift_transport peak step {peak_step_m * 1000:.1f}mm"
    )
    out_ft = rollout_trajectory(mft, dft, plan_ft, lay_ft)
    z_ft = out_ft["body_poses"][:, 0, 2]
    assert float(z_ft.max() - z_ft[0]) >= 0.100


def test_v3_virtual_arm_occlusion_seg_agent_egl() -> None:
    # Find an active scene with arm_occlusion enabled and verify headless EGL SEG_AGENT rendering.
    lay = None
    xml = ""
    for sd in range(40):
        rng = np.random.default_rng(14000 + sd)
        xml_c, lay_c = build_scene_xml(
            INTERACTION_GRASP_LIFT_SLIP, rng, submode="clean_lift", d13_prob=0.0
        )
        if lay_c.gripper.arm_occlusion:
            xml, lay = xml_c, lay_c
            break
    assert lay is not None and lay.gripper.arm_occlusion
    assert "ee_arm_link1" in lay.ee_geoms and "ee_arm_link2" in lay.ee_geoms

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    assert settle_scene_objects(m, d, lay).ok
    plan = plan_trajectory(m, d, lay, np.random.default_rng(14100))
    apply_initial_ee_pose(m, d, plan, lay)
    st = extract_body_state(m, d, lay)

    arm_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
        for gn in ("ee_arm_link1", "ee_arm_link2")
    }
    for gid in arm_gids:
        assert int(m.geom_contype[gid]) == 0 and int(m.geom_conaffinity[gid]) == 0
        assert int(st["geom_to_seg_id"][gid]) == SEG_AGENT

    renderer = mujoco.Renderer(m, height=IMG_H, width=IMG_W)
    ext_arm_px = 0
    try:
        for cname in ("ext0", "ext1"):
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d, camera=cname)
            raw_seg = renderer.render()
            seg_u8 = seg_map_from_mujoco(raw_seg, st["geom_to_seg_id"])
            is_arm = np.isin(raw_seg[..., 0], list(arm_gids)) & (
                raw_seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            )
            ext_arm_px += int(is_arm.sum())
            if np.any(is_arm):
                assert np.all(seg_u8[is_arm] == SEG_AGENT)

        # Wrist camera must NOT be blocked by the virtual arm links.
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera="wrist")
        raw_w = renderer.render()
        wrist_arm_px = int(
            (
                np.isin(raw_w[..., 0], list(arm_gids))
                & (raw_w[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            ).sum()
        )
        assert wrist_arm_px == 0, (
            f"Virtual arm blocked wrist camera ({wrist_arm_px} px)"
        )
    finally:
        renderer.close()
    assert ext_arm_px > 100, (
        f"Expected virtual arm occlusion pixels in ext views, got {ext_arm_px}"
    )


def test_sapien_robotiq_4bar_kinematics_formula() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "collect_sapien_stage1_eval_v2",
        Path(__file__).resolve().parents[2]
        / "examples/sft/collect_sapien_stage1_eval_v2.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gw_open, z_open = mod._robotiq_pad_yz_in_tcp(0.0)
    gw_mid, z_mid = mod._robotiq_pad_yz_in_tcp(0.5)
    gw_closed, z_closed = mod._robotiq_pad_yz_in_tcp(1.0)
    assert gw_open == pytest.approx(0.08601, abs=1e-4)
    assert z_open == pytest.approx(-0.01388, abs=1e-4)
    assert gw_mid == pytest.approx(0.04386, abs=2e-4)
    assert z_mid == pytest.approx(-0.00220, abs=1e-4)
    assert gw_closed == pytest.approx(0.0, abs=1e-6)
    assert z_closed == pytest.approx(-0.00025, abs=1e-4)
