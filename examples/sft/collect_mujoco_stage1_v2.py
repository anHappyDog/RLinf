#!/usr/bin/env python3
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

"""Multi-worker / sharded MuJoCo V2 raw-physics collector for Stage 1 dynamics."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2.mujoco_planners import (  # noqa: E402
    ContactStats,
    TrajectoryPlan,
    apply_initial_ee_pose,
    build_counterfactual_pair,
    plan_trajectory,
    settle_scene_objects,
    step_interval_with_contacts,
    verify_initial_settle,
)
from rlinf.models.embodiment.dynamics3d.v2.mujoco_scenes import (  # noqa: E402
    SceneLayout,
    build_scene_xml,
    extract_body_state,
    extract_camera_params,
    seg_map_from_mujoco,
)

DEFAULT_D13_JSON = Path(
    "/mnt/public/daibo/pickup/assets/d13_sim2real_v2/ASSETS_D13.json"
)
DEFAULT_OUTPUT_DIR = Path("/mnt/public/daibo/pickup/datasets/stage1_v2_mujoco")

_MIN_DEPTH_M: float = 0.05
_MAX_DEPTH_M: float = 2.50
_MAX_SETTLE_RETRIES: int = 8

_ACTIVE_INTERACTIONS: tuple[int, ...] = (
    rs.INTERACTION_PUSH_TOPPLE,
    rs.INTERACTION_GRASP_LIFT_SLIP,
    rs.INTERACTION_ARTICULATED,
    rs.INTERACTION_STACK_JAM,
)

_SUBTYPES_BY_INTERACTION: dict[int, tuple[str, ...]] = {
    rs.INTERACTION_PASSIVE_FREE: ("passive_static", "passive_drop"),
    rs.INTERACTION_PUSH_TOPPLE: (
        "center_push",
        "ecc_left",
        "ecc_right",
        "high_com_topple",
        "push_a_into_b",
        "push_into_wall",
        "null_hover",
        "pull_drag",
    ),
    rs.INTERACTION_GRASP_LIFT_SLIP: (
        "clean_lift",
        "side_clean_lift",
        "true_slip_drop",
        "air_release",
        "knock_neighbor",
        "place_set_down",
        "fast_lift_transport",
    ),
    rs.INTERACTION_ARTICULATED: rs.ARTICULATED_SUBTYPES,
    rs.INTERACTION_STACK_JAM: (
        "stack_center_place",
        "stack_eccentric_topple",
        "wall_channel_jam",
    ),
}

SUBTYPE_TO_FAMILY_ID: dict[str, int] = {
    "passive_static": 0,
    "passive_drop": 1,
    "center_push": 10,
    "ecc_left": 11,
    "ecc_right": 12,
    "high_com_topple": 13,
    "push_a_into_b": 14,
    "push_into_wall": 15,
    "null_hover": 16,
    "pull_drag": 17,
    "clean_lift": 20,
    "side_clean_lift": 21,
    "true_slip_drop": 22,
    "air_release": 23,
    "knock_neighbor": 24,
    "place_set_down": 25,
    "fast_lift_transport": 26,
    rs.ART_SLIDE_DRAWER: 30,
    rs.ART_HINGE_DOOR: 31,
    rs.ART_HINGE_LID: 32,
    rs.ART_TRANSVERSE_SLIDE: 33,
    "stack_center_place": 40,
    "stack_eccentric_topple": 41,
    "wall_channel_jam": 42,
}

PAIR_KINDS: tuple[str, ...] = (
    "left_vs_right",
    "push_vs_hover",
    "locked_vs_unlocked",
    "grasp_hold_vs_release",
    "lift_vs_slip",
)

_WORKER_CTX: dict[str, Any] = {}


def _canonical_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Ensure unit quaternion ``(w, x, y, z)`` has canonical hemisphere ``w >= 0``."""
    q = np.asarray(quat, dtype=np.float64).copy()
    norm = float(np.linalg.norm(q))
    if norm > 1e-12:
        q /= norm
    if q[0] < 0.0:
        q = -q
    if q[0] == 0.0:
        q[0] = 0.0
    return q.astype(np.float32)


def _parse_gpu_ids(raw: str) -> list[int]:
    """Resolve physical GPU IDs from ``--gpu-ids``, ``CUDA_VISIBLE_DEVICES``, or EGL env."""
    src = raw.strip()
    if not src:
        src = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not src:
        src = os.environ.get(
            "MUJOCO_EGL_DEVICE_ID", os.environ.get("EGL_DEVICE_ID", "")
        ).strip()
    if not src or src == "-1":
        return []
    ids: list[int] = []
    for tok in src.split(","):
        s = tok.strip()
        if s:
            ids.append(int(s))
    return ids


def _load_d13_asset_split(
    d13_json: Path,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Load D13 ``category == 'other'`` meshes and deterministically split 80 train / 27 OOD."""
    raw = json.loads(d13_json.read_text(encoding="utf-8"))
    assets = raw["assets"] if isinstance(raw, dict) else raw
    others = sorted(
        (a for a in assets if a.get("category") == "other"),
        key=lambda a: str(a["id"]),
    )
    if len(others) < 2:
        raise ValueError(
            f"Expected >= 2 category=='other' assets in {d13_json}, got {len(others)}"
        )
    missing = [str(a["xml_path"]) for a in others if not Path(a["xml_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} D13 XML files (first: {missing[0]})"
        )
    n_train = (
        80
        if len(others) == 107
        else max(1, min(len(others) - 1, round(len(others) * 80 / 107)))
    )
    train_items = others[:n_train]
    ood_items = others[n_train:]
    train_ids = [str(a["id"]) for a in train_items]
    ood_ids = [str(a["id"]) for a in ood_items]
    if not set(train_ids).isdisjoint(set(ood_ids)):
        raise RuntimeError("Asset leakage detected between train and OOD D13 splits")
    return (
        [str(Path(a["xml_path"]).resolve()) for a in train_items],
        [str(Path(a["xml_path"]).resolve()) for a in ood_items],
        train_ids,
        ood_ids,
    )


def _plan_split_tasks(split: str, count: int, seed_offset: int) -> list[dict[str, Any]]:
    """Build deterministic balanced single-episode tasks (15% passive, 35% obs, 50% int)."""
    if count <= 0:
        return []
    n_passive = max(1, round(0.15 * count)) if count >= 4 else (1 if count >= 1 else 0)
    n_active = count - n_passive
    n_obs = min(n_active, round(0.35 * count))
    n_int = n_active - n_obs

    # Build active (interaction_type, cond_mode) list balanced across the 4 active families.
    active_slots: list[tuple[int, int]] = []
    obs_rem, int_rem = n_obs, n_int
    for k in range(n_active):
        itype = _ACTIVE_INTERACTIONS[k % len(_ACTIVE_INTERACTIONS)]
        # Exact ratio allocation across interleaved active episodes.
        want_int = ((k + 1) * n_int) // max(n_active, 1) > (k * n_int) // max(
            n_active, 1
        )
        if want_int and int_rem > 0:
            cmode = rs.COND_INTERVENTIONAL
            int_rem -= 1
        elif obs_rem > 0:
            cmode = rs.COND_OBSERVATIONAL
            obs_rem -= 1
        else:
            cmode = rs.COND_INTERVENTIONAL
            int_rem -= 1
        active_slots.append((itype, cmode))

    # Interleave passive episodes evenly across the split so shards see uniform mixes.
    ordered: list[tuple[int, int]] = []
    p_idx, a_idx = 0, 0
    for idx in range(count):
        want_p = ((idx + 1) * n_passive) // count > (idx * n_passive) // count
        if want_p and p_idx < n_passive:
            ordered.append((rs.INTERACTION_PASSIVE_FREE, rs.COND_PASSIVE))
            p_idx += 1
        else:
            ordered.append(active_slots[a_idx])
            a_idx += 1

    fam_rank: Counter[int] = Counter()
    tasks: list[dict[str, Any]] = []
    for idx, (itype, cmode) in enumerate(ordered):
        rk = fam_rank[itype]
        fam_rank[itype] += 1
        subs = _SUBTYPES_BY_INTERACTION[itype]
        subtype = subs[rk % len(subs)]
        tasks.append(
            {
                "kind": "single",
                "split": split,
                "idx": idx,
                "interaction_type": int(itype),
                "subtype": subtype,
                "cond_mode": int(cmode),
                "passive_drop": bool(
                    itype == rs.INTERACTION_PASSIVE_FREE and subtype == "passive_drop"
                ),
                "hidden_locked": (
                    bool((rk // len(subs)) % 2 == 1)
                    if itype == rs.INTERACTION_ARTICULATED
                    else False
                ),
                "seed": int(seed_offset + idx * 101),
            }
        )
    return tasks


def _build_task_schedule(
    num_train: int, num_ood: int, num_paired: int, seed: int
) -> list[dict[str, Any]]:
    """Build deterministic global schedule with disjoint 100M-spaced split seed bands."""
    tasks: list[dict[str, Any]] = []
    tasks.extend(_plan_split_tasks("train", num_train, seed))
    tasks.extend(_plan_split_tasks("val_ood_geom", num_ood, seed + 100_000_000))
    lock_rank = 0
    for pid in range(num_paired):
        pkind = PAIR_KINDS[pid % len(PAIR_KINDS)]
        art_sub: str | None = None
        if pkind == "locked_vs_unlocked":
            art_sub = rs.ARTICULATED_SUBTYPES[lock_rank % len(rs.ARTICULATED_SUBTYPES)]
            lock_rank += 1
        tasks.append(
            {
                "kind": "paired",
                "split": "val_paired_intervention",
                "pair_id": int(pid),
                "pair_kind": pkind,
                "articulated_subtype": art_sub,
                "seed": int(seed + 200_000_000 + pid * 131),
            }
        )
    return tasks


def _render_views(
    renderer: mujoco.Renderer,
    d: mujoco.MjData,
    cam_names: tuple[str, str, str],
    geom_to_seg_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Render V=3 depth (uint16 0.1 mm) and segmentation (uint8) views."""
    depth_u16 = np.zeros((rs.NUM_VIEWS, rs.IMG_H, rs.IMG_W), dtype=np.uint16)
    seg_u8 = np.zeros((rs.NUM_VIEWS, rs.IMG_H, rs.IMG_W), dtype=np.uint8)
    for vi, cname in enumerate(cam_names):
        renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=cname)
        depth = renderer.render()
        valid = np.isfinite(depth) & (depth > _MIN_DEPTH_M) & (depth < _MAX_DEPTH_M)
        depth_u16[vi] = np.round(np.where(valid, depth, 0.0) / rs.DEPTH_SCALE_M).astype(
            np.uint16
        )

        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera=cname)
        raw_seg = renderer.render()
        seg_u8[vi] = seg_map_from_mujoco(raw_seg, geom_to_seg_id)
    return depth_u16, seg_u8


def _rollout_and_render(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    layout: SceneLayout,
    plan: TrajectoryPlan,
    *,
    cond_mode: int,
    lag_steps: int,
    pair_id: int,
    pair_kind: str,
    pair_arm: int,
    t_len: int = rs.EPISODE_LEN,
) -> dict[str, np.ndarray]:
    """Execute trajectory identically to ``rollout_trajectory`` while rendering V=3 depth+seg."""
    apply_initial_ee_pose(m, d, plan, layout)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_camlight(m, d)
    mujoco.mj_comVel(m, d)

    ee_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.ee_geoms
    }
    obj_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.obj_geoms
    }
    env_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.static_geoms
    }
    tbl_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    table_gids = {int(tbl_id)} if tbl_id >= 0 else set()

    ee_bid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee_base")
        if layout.gripper.enabled
        else -1
    )
    art_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, layout.articulated.joint_name)
        if layout.articulated is not None
        else -1
    )
    has_fingers = layout.gripper.enabled and (not layout.gripper.poker_mode)
    fl_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")
        if has_fingers
        else -1
    )
    fr_jid = (
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_r")
        if has_fingers
        else -1
    )

    b0 = extract_body_state(m, d, layout)
    body_ids = b0["body_ids"]
    geom_to_seg_id = b0["geom_to_seg_id"]
    n_obj = len(body_ids)
    n_jnt = 1 if art_jid >= 0 else 0
    is_int = (cond_mode == rs.COND_INTERVENTIONAL) and layout.gripper.enabled

    depth_0p1mm = np.zeros((t_len, rs.NUM_VIEWS, rs.IMG_H, rs.IMG_W), dtype=np.uint16)
    seg_id = np.zeros((t_len, rs.NUM_VIEWS, rs.IMG_H, rs.IMG_W), dtype=np.uint8)
    cam_k = np.zeros((rs.NUM_VIEWS, 3, 3), dtype=np.float32)
    cam2world = np.zeros((t_len, rs.NUM_VIEWS, 4, 4), dtype=np.float32)

    body_poses = np.zeros((t_len, n_obj, 7), dtype=np.float32)
    body_vel = np.zeros((t_len, n_obj, 6), dtype=np.float32)
    joint_qpos = np.zeros((t_len, n_jnt), dtype=np.float32)

    ee_pose_obs = np.zeros((t_len, 7), dtype=np.float32)
    ee_pose_cmd = np.zeros((t_len, 7), dtype=np.float32)
    grip_obs = np.zeros(t_len, dtype=np.float32)
    grip_cmd = np.zeros(t_len, dtype=np.float32)
    ee_pts_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_normals_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_radii_obs = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    ee_valid_obs = np.full(t_len, layout.gripper.enabled, dtype=bool)
    ee_pts_cmd = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_normals_cmd = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_radii_cmd = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    ee_valid_cmd = np.full(t_len, is_int, dtype=bool)

    contact_ee = np.zeros(t_len, dtype=bool)
    contact_obj_env = np.zeros(t_len, dtype=bool)
    contact_onset_substep = np.full(t_len, -1, dtype=np.int32)
    contact_duration_s = np.zeros(t_len, dtype=np.float32)
    contact_impulse_sum_ns = np.zeros(t_len, dtype=np.float32)
    ee_impulse_sum_ns = np.zeros(t_len, dtype=np.float32)
    obj_env_impulse_sum_ns = np.zeros(t_len, dtype=np.float32)
    max_penetration_m = np.zeros(t_len, dtype=np.float32)

    vel6 = np.zeros(6, dtype=np.float64)
    renderer = mujoco.Renderer(m, height=rs.IMG_H, width=rs.IMG_W)
    try:
        for t in range(t_len):
            if t == 0:
                cs = ContactStats(False, False, -1, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                if layout.gripper.enabled:
                    ti = max(0, t - lag_steps)
                    d.ctrl[:3] = plan.xyz[ti]
                    d.ctrl[3:6] = plan.euler_zyx[ti]
                    if not layout.gripper.poker_mode:
                        d.ctrl[6] = d.ctrl[7] = 0.5 * float(plan.grip_w[ti])
                cs = step_interval_with_contacts(
                    m,
                    d,
                    rs.SUBSTEPS_PER_FRAME,
                    ee_gids,
                    obj_gids,
                    env_gids,
                    table_gids=table_gids,
                )
                # Sync derived kinematics, cameras, and cvel without altering physics state.
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_camlight(m, d)
                mujoco.mj_comVel(m, d)

            contact_ee[t] = cs.contact_ee
            contact_obj_env[t] = cs.contact_obj_env
            contact_onset_substep[t] = cs.contact_onset_substep
            contact_duration_s[t] = cs.contact_duration_s
            contact_impulse_sum_ns[t] = cs.contact_impulse_sum_ns
            ee_impulse_sum_ns[t] = cs.ee_impulse_sum_ns
            obj_env_impulse_sum_ns[t] = cs.obj_env_impulse_sum_ns
            max_penetration_m[t] = cs.max_penetration_m

            st = extract_body_state(m, d, layout)
            poses_t = st["body_poses"].copy()
            for k, bid in enumerate(body_ids):
                poses_t[k, 3:7] = _canonical_quat_wxyz(poses_t[k, 3:7])
                mujoco.mj_objectVelocity(
                    m, d, mujoco.mjtObj.mjOBJ_BODY, int(bid), vel6, 0
                )
                body_vel[t, k, :3] = vel6[3:6].astype(np.float32)
                body_vel[t, k, 3:6] = vel6[:3].astype(np.float32)
            body_poses[t] = poses_t
            if art_jid >= 0:
                joint_qpos[t, 0] = float(d.qpos[m.jnt_qposadr[art_jid]])

            ck_t, c2w_t = extract_camera_params(
                m, d, layout.camera_names, h=rs.IMG_H, w=rs.IMG_W
            )
            if t == 0:
                cam_k[:] = ck_t
            cam2world[t] = c2w_t
            depth_0p1mm[t], seg_id[t] = _render_views(
                renderer, d, layout.camera_names, geom_to_seg_id
            )

            if layout.gripper.enabled and ee_bid >= 0:
                pos_o = d.xpos[ee_bid].astype(np.float32)
                quat_o = _canonical_quat_wxyz(d.xquat[ee_bid])
                if fl_jid >= 0 and fr_jid >= 0:
                    gw_o = max(
                        0.0,
                        float(d.qpos[m.jnt_qposadr[fl_jid]])
                        + float(d.qpos[m.jnt_qposadr[fr_jid]]),
                    )
                else:
                    gw_o = 0.0
                ee_pose_obs[t, :3] = pos_o
                ee_pose_obs[t, 3:7] = quat_o
                grip_obs[t] = np.float32(gw_o)
                (
                    ee_pts_obs[t],
                    ee_normals_obs[t],
                    ee_radii_obs[t],
                ) = rs.ee_surface_from_pose(
                    pos_o,
                    quat_o,
                    gw_o,
                    finger_len=layout.gripper.finger_len,
                    palm_half_z=layout.gripper.palm_half_z,
                    ee_mode=layout.gripper.ee_mode,
                )

                if is_int:
                    pos_c = plan.xyz[t].astype(np.float32)
                    quat_c = _canonical_quat_wxyz(plan.quat_wxyz[t])
                    gw_c = (
                        0.0
                        if layout.gripper.poker_mode
                        else max(0.0, float(plan.grip_w[t]))
                    )
                    ee_pose_cmd[t, :3] = pos_c
                    ee_pose_cmd[t, 3:7] = quat_c
                    grip_cmd[t] = np.float32(gw_c)
                    (
                        ee_pts_cmd[t],
                        ee_normals_cmd[t],
                        ee_radii_cmd[t],
                    ) = rs.ee_surface_from_pose(
                        pos_c,
                        quat_c,
                        gw_c,
                        finger_len=layout.gripper.finger_len,
                        palm_half_z=layout.gripper.palm_half_z,
                        ee_mode=layout.gripper.ee_mode,
                    )
    finally:
        renderer.close()

    body_asset_refs = [
        Path(r.xml_path).parent.name
        if r.source_kind == "d13_xml" and r.xml_path is not None
        else f"{r.source_kind}:{layout.submode}:{r.body_name}"
        for r in layout.body_assets
    ]
    body_assets_json = json.dumps([asdict(r) for r in layout.body_assets])
    solref_obj = float(layout.solref_obj_timeconst)
    phys_params = np.array(
        [layout.mass_scale, layout.friction_scale, solref_obj], dtype=np.float32
    )
    if is_int:
        kpx, kpy, kpz = layout.gripper.kp_xyz
        theta_act = np.array(
            [
                kpx,
                kpy,
                kpz,
                float(lag_steps),
                0.0,
                0.0,
                float(layout.gripper.forcerange),
            ],
            dtype=np.float32,
        )
    else:
        theta_act = np.zeros(7, dtype=np.float32)

    fam_id = SUBTYPE_TO_FAMILY_ID.get(layout.submode, int(layout.interaction_type) * 10)
    return {
        "depth_0p1mm": depth_0p1mm,
        "seg_id": seg_id,
        "cam_K": cam_k,
        "cam2world": cam2world,
        "ee_pose_obs": ee_pose_obs,
        "ee_pose_cmd": ee_pose_cmd,
        "grip_obs": grip_obs,
        "grip_cmd": grip_cmd,
        "ee_pts_obs": ee_pts_obs,
        "ee_pts_cmd": ee_pts_cmd,
        "ee_normals_obs": ee_normals_obs,
        "ee_normals_cmd": ee_normals_cmd,
        "ee_radii_obs": ee_radii_obs,
        "ee_radii_cmd": ee_radii_cmd,
        "ee_valid_obs": ee_valid_obs,
        "ee_valid_cmd": ee_valid_cmd,
        "body_poses": body_poses,
        "body_vel": body_vel,
        "body_asset_refs": np.asarray(body_asset_refs, dtype=str),
        "joint_qpos": joint_qpos,
        "contact_ee": contact_ee,
        "contact_obj_env": contact_obj_env,
        "contact_onset_substep": contact_onset_substep,
        "contact_duration_s": contact_duration_s,
        "contact_impulse_sum_ns": contact_impulse_sum_ns,
        "ee_impulse_sum_ns": ee_impulse_sum_ns,
        "obj_env_impulse_sum_ns": obj_env_impulse_sum_ns,
        "max_penetration_m": max_penetration_m,
        "cond_mode": np.array(cond_mode, dtype=np.uint8),
        "interaction_type": np.array(layout.interaction_type, dtype=np.int32),
        "family_id": np.array(fam_id, dtype=np.int32),
        "subtype": np.array(layout.submode),
        "ee_mode": np.array(
            layout.gripper.ee_mode if layout.gripper.enabled else "none"
        ),
        "pair_id": np.array(pair_id, dtype=np.int32),
        "pair_kind": np.array(pair_kind),
        "pair_arm": np.array(pair_arm, dtype=np.int32),
        "hidden_locked": np.array(layout.hidden_locked, dtype=bool),
        "phys_params": phys_params,
        "theta_act": theta_act,
        "has_theta_act": np.array(is_int, dtype=bool),
        "body_assets_json": np.array(body_assets_json),
        "dt_s": np.array(rs.DT_S, dtype=np.float32),
    }


def _episode_record(
    ep: dict[str, np.ndarray],
    rel: str,
    split: str,
    nbytes: int,
    settle_retries: int,
) -> dict[str, Any]:
    nan_count = sum(
        int(np.isnan(v).sum())
        for v in ep.values()
        if np.issubdtype(v.dtype, np.floating)
    )
    return {
        "path": rel,
        "split": split,
        "bytes": int(nbytes),
        "num_frames": int(ep["depth_0p1mm"].shape[0]),
        "cond_mode": int(ep["cond_mode"]),
        "interaction_type": int(ep["interaction_type"]),
        "family_id": int(ep["family_id"]),
        "subtype": str(ep["subtype"]),
        "ee_mode": str(ep["ee_mode"]),
        "pair_id": int(ep["pair_id"]),
        "pair_kind": str(ep["pair_kind"]),
        "pair_arm": int(ep["pair_arm"]),
        "hidden_locked": bool(ep["hidden_locked"]),
        "contact_ee_frames": int(ep["contact_ee"].sum()),
        "contact_obj_env_frames": int(ep["contact_obj_env"].sum()),
        "settle_retry_count": int(settle_retries),
        "nan_count": int(nan_count),
    }


def _collect_single(task: dict[str, Any]) -> list[dict[str, Any]]:
    split = str(task["split"])
    d13_xmls = (
        _WORKER_CTX["train_xmls"] if split == "train" else _WORKER_CTX["ood_xmls"]
    )
    base_seed = int(task["seed"])
    itype = int(task["interaction_type"])
    subtype = str(task["subtype"])
    cmode = int(task["cond_mode"])
    out_dir = Path(_WORKER_CTX["out_dir"])

    last_reason = "unknown"
    for attempt in range(_MAX_SETTLE_RETRIES):
        s = base_seed + attempt * 9973
        rng_scene = np.random.default_rng(s)
        kw: dict[str, Any] = {}
        if itype == rs.INTERACTION_PASSIVE_FREE:
            kw["passive_drop"] = bool(task["passive_drop"])
        elif itype == rs.INTERACTION_ARTICULATED:
            kw["articulated_subtype"] = subtype
            kw["hidden_locked"] = bool(task["hidden_locked"])
        else:
            kw["submode"] = subtype

        xml, layout = build_scene_xml(itype, rng_scene, d13_xml_paths=d13_xmls, **kw)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        sr_pre = settle_scene_objects(m, d, layout)
        if not sr_pre.ok:
            last_reason = f"pre_settle:{sr_pre.reason}"
            continue

        rng_plan = np.random.default_rng(s + 1009)
        plan = plan_trajectory(m, d, layout, rng_plan, t_len=rs.EPISODE_LEN)
        apply_initial_ee_pose(m, d, plan, layout)
        bids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in layout.obj_bodies
        ]
        sr_post = verify_initial_settle(m, d, bids, passive_drop=layout.passive_drop)
        if not sr_post.ok:
            last_reason = f"post_ee_settle:{sr_post.reason}"
            continue

        lag_steps = (
            int(np.random.default_rng(s + 3001).integers(0, 3))
            if layout.gripper.enabled
            else 0
        )
        ep = _rollout_and_render(
            m,
            d,
            layout,
            plan,
            cond_mode=cmode,
            lag_steps=lag_steps,
            pair_id=-1,
            pair_kind="",
            pair_arm=-1,
        )
        idx = int(task["idx"])
        rel = f"{split}/b{idx // 100:03d}/ep_{idx:05d}.npz"
        op = out_dir / rel
        op.parent.mkdir(parents=True, exist_ok=True)
        np.savez(op, **ep)
        return [_episode_record(ep, rel, split, op.stat().st_size, attempt)]

    raise RuntimeError(
        f"Failed settle gate after {_MAX_SETTLE_RETRIES} retries for "
        f"split={split} idx={task['idx']} subtype={subtype}: {last_reason}"
    )


def _collect_paired(task: dict[str, Any]) -> list[dict[str, Any]]:
    split = str(task["split"])
    d13_xmls = _WORKER_CTX["ood_xmls"]
    base_seed = int(task["seed"])
    pair_id = int(task["pair_id"])
    pair_kind = str(task["pair_kind"])
    art_sub = task.get("articulated_subtype")
    out_dir = Path(_WORKER_CTX["out_dir"])

    last_err = "unknown"
    for attempt in range(_MAX_SETTLE_RETRIES):
        s = base_seed + attempt * 9973
        try:
            arm_a, arm_b = build_counterfactual_pair(
                pair_kind,
                seed=s,
                d13_xml_paths=d13_xmls,
                t_len=rs.EPISODE_LEN,
                articulated_subtype=art_sub,
            )
        except RuntimeError as exc:
            last_err = str(exc)
            continue

        # Share identical lag across twin arms so pre-contact physics are bit-identical.
        lag_steps = int(np.random.default_rng(s + 3001).integers(0, 2))
        recs: list[dict[str, Any]] = []
        for arm_idx, (m, d, layout, plan) in enumerate((arm_a, arm_b)):
            ep = _rollout_and_render(
                m,
                d,
                layout,
                plan,
                cond_mode=rs.COND_INTERVENTIONAL,
                lag_steps=lag_steps,
                pair_id=pair_id,
                pair_kind=pair_kind,
                pair_arm=arm_idx,
            )
            rel = f"{split}/b{pair_id // 50:03d}/pair_{pair_id:04d}_arm{arm_idx}.npz"
            op = out_dir / rel
            op.parent.mkdir(parents=True, exist_ok=True)
            np.savez(op, **ep)
            recs.append(
                _episode_record(
                    ep, rel, split, op.stat().st_size, attempt if arm_idx == 0 else 0
                )
            )
        return recs

    raise RuntimeError(
        f"Failed counterfactual settle after {_MAX_SETTLE_RETRIES} retries for "
        f"pair_id={pair_id} kind={pair_kind}: {last_err}"
    )


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    if task["kind"] == "single":
        return _collect_single(task)
    return _collect_paired(task)


def _init_worker(ctx: dict[str, Any], gpu_queue: Any) -> None:
    global _WORKER_CTX
    _WORKER_CTX = ctx
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"
    if gpu_queue is not None:
        gid = gpu_queue.get()
        if gid is not None:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gid)
            os.environ["EGL_DEVICE_ID"] = str(gid)


def _summarize_records(
    recs: list[dict[str, Any]], elapsed_s: float
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    splits_map: dict[str, list[str]] = {
        "train": [],
        "val_ood_geom": [],
        "val_paired_intervention": [],
    }
    for r in recs:
        splits_map.setdefault(r["split"], []).append(r["path"])
    for k in splits_map:
        splits_map[k].sort()

    by_cond = Counter(r["cond_mode"] for r in recs)
    by_itype = Counter(rs.INTERACTION_NAMES[r["interaction_type"]] for r in recs)
    by_pair = Counter(r["pair_kind"] for r in recs if r["pair_kind"])
    stats = {
        "elapsed_s": round(elapsed_s, 2),
        "episodes": len(recs),
        "splits_count": {k: len(v) for k, v in splits_map.items()},
        "cond_mode_counts": {str(k): int(v) for k, v in sorted(by_cond.items())},
        "interaction_counts": dict(sorted(by_itype.items())),
        "pair_kind_episode_counts": dict(sorted(by_pair.items())),
        "total_bytes": int(sum(r["bytes"] for r in recs)),
        "nan_count": int(sum(r["nan_count"] for r in recs)),
        "settle_retry_count": int(sum(r["settle_retry_count"] for r in recs)),
        "settle_retry_max": max((r["settle_retry_count"] for r in recs), default=0),
    }
    return splits_map, stats


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_final_manifest_and_contract(
    out_dir: Path,
    recs: list[dict[str, Any]],
    *,
    d13_json: Path,
    train_ids: list[str],
    ood_ids: list[str],
    seed: int,
    elapsed_s: float,
) -> dict[str, Any]:
    recs_sorted = sorted(recs, key=lambda r: (r["split"], r["path"]))
    splits_map, stats = _summarize_records(recs_sorted, elapsed_s)
    manifest = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "dt_s": rs.DT_S,
        "depth_scale_m": rs.DEPTH_SCALE_M,
        "img_hw": [rs.IMG_H, rs.IMG_W],
        "episode_len": rs.EPISODE_LEN,
        "num_views": rs.NUM_VIEWS,
        "seed": int(seed),
        "d13_asset_split": {
            "d13_json": str(d13_json.resolve()),
            "train_count": len(train_ids),
            "ood_count": len(ood_ids),
            "train_asset_ids": train_ids,
            "ood_asset_ids": ood_ids,
        },
        "splits": splits_map,
        "episodes": recs_sorted,
        "stats": stats,
    }
    contract = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "engine": "mujoco_v2_egl",
        "storage_format": "uncompressed_npz",
        "zero_rgb": True,
        "depth_clip_m": [_MIN_DEPTH_M, _MAX_DEPTH_M],
        "seg_id_contract": {
            "static": rs.SEG_STATIC,
            "agent": rs.SEG_AGENT,
            "objects_start": rs.SEG_OBJ_START,
            "inference_allowed_seg_values": [rs.SEG_AGENT],
        },
        "theta_act_fields": [
            "kp_x",
            "kp_y",
            "kp_z",
            "lag",
            "clip_xy",
            "clip_z",
            "forcerange",
        ],
        "phys_params_fields": ["mass_scale", "friction_scale", "solref"],
        "asset_leakage_policy": "train uses 80 sorted D13 other assets; val_ood_geom & val_paired_intervention use 27 disjoint OOD assets",
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    _write_json_atomic(out_dir / "DATASET_CONTRACT.json", contract)
    return stats


def _merge_shards(
    out_dir: Path,
    num_shards_arg: int,
    *,
    d13_json: Path,
    train_ids: list[str],
    ood_ids: list[str],
    seed: int,
) -> None:
    shards_dir = out_dir / "shards"
    if not shards_dir.is_dir():
        raise FileNotFoundError(f"Shard directory not found: {shards_dir}")
    pat = re.compile(r"^manifest_shard_(\d+)_of_(\d+)\.json$")
    found: dict[int, tuple[int, Path]] = {}
    for p in sorted(shards_dir.iterdir()):
        m = pat.match(p.name)
        if m:
            found[int(m.group(1))] = (int(m.group(2)), p)
    if not found:
        raise FileNotFoundError(f"No shard manifests found in {shards_dir}")

    totals = {v[0] for v in found.values()}
    if len(totals) != 1:
        raise RuntimeError(f"Inconsistent num_shards in {shards_dir}: {sorted(totals)}")
    inferred_total = next(iter(totals))
    num_shards = num_shards_arg if num_shards_arg > 1 else inferred_total
    if num_shards != inferred_total:
        raise RuntimeError(
            f"--num-shards={num_shards} does not match shard files total={inferred_total}"
        )
    missing = [i for i in range(num_shards) if i not in found]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)}/{num_shards} shard manifests: {missing}"
        )

    all_recs: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    total_elapsed = 0.0
    for s_idx in range(num_shards):
        sm = json.loads(found[s_idx][1].read_text(encoding="utf-8"))
        total_elapsed = max(total_elapsed, float(sm["stats"]["elapsed_s"]))
        for rec in sm["episodes"]:
            if rec["path"] in seen_paths:
                raise RuntimeError(
                    f"Duplicate episode path across shards: {rec['path']}"
                )
            seen_paths.add(rec["path"])
            all_recs.append(rec)

    recs_sorted = sorted(all_recs, key=lambda r: (r["split"], r["path"]))
    stats = _write_final_manifest_and_contract(
        out_dir,
        recs_sorted,
        d13_json=d13_json,
        train_ids=train_ids,
        ood_ids=ood_ids,
        seed=seed,
        elapsed_s=total_elapsed,
    )
    print(json.dumps(stats, indent=2))


def main(argv: list[str] | None = None) -> None:
    """Collect MuJoCo V2 raw-physics episodes with multi-GPU EGL workers and sharding."""
    ap = argparse.ArgumentParser(
        description="Multi-worker/sharded MuJoCo V2 raw-physics collector."
    )
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--d13-json", type=Path, default=DEFAULT_D13_JSON)
    ap.add_argument("--num-train", type=int, default=1000)
    ap.add_argument("--num-ood", type=int, default=128)
    ap.add_argument("--num-paired", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--gpu-ids", type=str, default="")
    args = ap.parse_args(argv)

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(
            f"Invalid shard args: shard_idx={args.shard_idx}, num_shards={args.num_shards}"
        )

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    train_xmls, ood_xmls, train_ids, ood_ids = _load_d13_asset_split(args.d13_json)

    if args.merge_shards:
        _merge_shards(
            out_dir,
            args.num_shards,
            d13_json=args.d13_json,
            train_ids=train_ids,
            ood_ids=ood_ids,
            seed=args.seed,
        )
        return

    all_tasks = _build_task_schedule(
        args.num_train, args.num_ood, args.num_paired, args.seed
    )
    shard_tasks = all_tasks[args.shard_idx :: args.num_shards]
    ctx_payload = {
        "out_dir": str(out_dir),
        "train_xmls": train_xmls,
        "ood_xmls": ood_xmls,
    }

    t0 = time.perf_counter()
    recs: list[dict[str, Any]] = []
    if args.workers <= 1 or len(shard_tasks) <= 1:
        if gpu_ids:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_ids[0])
            os.environ["EGL_DEVICE_ID"] = str(gpu_ids[0])
        _init_worker(ctx_payload, None)
        for task in shard_tasks:
            recs.extend(_run_task(task))
    else:
        n_w = min(int(args.workers), len(shard_tasks))
        mp_ctx = mp.get_context("spawn")
        gpu_q = mp_ctx.Queue()
        for wi in range(n_w):
            gpu_q.put(gpu_ids[wi % len(gpu_ids)] if gpu_ids else None)
        with mp_ctx.Pool(n_w, _init_worker, (ctx_payload, gpu_q)) as pool:
            for batch_recs in pool.imap_unordered(_run_task, shard_tasks, chunksize=1):
                recs.extend(batch_recs)

    elapsed_s = time.perf_counter() - t0
    recs.sort(key=lambda r: (r["split"], r["path"]))

    if args.num_shards > 1:
        splits_map, stats = _summarize_records(recs, elapsed_s)
        shard_manifest = {
            "schema_version": rs.RAW_SCHEMA_VERSION,
            "shard_idx": int(args.shard_idx),
            "num_shards": int(args.num_shards),
            "splits": splits_map,
            "episodes": recs,
            "stats": stats,
        }
        shard_path = (
            out_dir
            / "shards"
            / f"manifest_shard_{args.shard_idx:03d}_of_{args.num_shards:03d}.json"
        )
        _write_json_atomic(shard_path, shard_manifest)
        print(json.dumps(stats, indent=2))
    else:
        stats = _write_final_manifest_and_contract(
            out_dir,
            recs,
            d13_json=args.d13_json,
            train_ids=train_ids,
            ood_ids=ood_ids,
            seed=args.seed,
            elapsed_s=elapsed_s,
        )
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
