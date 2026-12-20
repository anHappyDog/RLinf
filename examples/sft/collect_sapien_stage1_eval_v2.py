#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Collect SAPIEN PhysX 5 PushCube-v1 & StackCube-v1 in unified ``dynamics3d_raw_v2`` format."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
from mani_skill.utils.structs.types import SimConfig
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import maniskill_env as ms  # noqa: E402
from rlinf.models.embodiment.dynamics3d.v2 import raw_schema as rs  # noqa: E402

ROBOT_UID = "fr3_robotiq_2f85_wristcam"
CUBE_HALF_M = 0.020
MAX_GRIP_OPEN_M = 0.086
_MIN_DEPTH_M = 0.05
_MAX_DEPTH_M = 2.50
# Offset along SAPIEN TCP +Z from pad center to physical distal Robotiq finger-pad tip.
_PAD_TIP_OFFSET_M = 0.01875
# Rotate SAPIEN TCP (+Z down, palm at -Z) by R_x(pi) to raw_schema EE frame (+Z toward palm).
_TCP_TO_EE_ROT = np.diag([1.0, -1.0, -1.0])


def _rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot).as_quat()
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return -wxyz if wxyz[0] < 0.0 else wxyz


def _capture_camera(
    sensor: Any,
    actor_seg_map: dict[int, int],
    robot_segs: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sensor.capture()
    out = sensor.get_obs(rgb=False, depth=True, segmentation=True, position=False)
    dm = out["depth"][0, :, :, 0].detach().cpu().numpy().astype(np.float32) * 1e-3
    raw_seg = out["segmentation"][0, :, :, 0].detach().cpu().numpy()
    pm = sensor.get_params()
    c2w_gl = pm["cam2world_gl"][0].detach().cpu().numpy().astype(np.float64)
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, :3] = c2w_gl[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    cam_k = pm["intrinsic_cv"][0].detach().cpu().numpy().astype(np.float32).copy()
    cam_k[0, 2] -= 0.5
    cam_k[1, 2] -= 0.5

    valid_d = (dm > _MIN_DEPTH_M) & (dm < _MAX_DEPTH_M) & np.isfinite(dm)
    depth_0p1mm = np.round(np.where(valid_d, dm, 0.0) / rs.DEPTH_SCALE_M).astype(
        np.uint16
    )
    seg = np.full(raw_seg.shape, rs.SEG_STATIC, dtype=np.uint8)
    if robot_segs:
        seg[np.isin(raw_seg, list(robot_segs))] = rs.SEG_AGENT
    for raw_id, canon_id in actor_seg_map.items():
        seg[raw_seg == raw_id] = np.uint8(canon_id)
    return depth_0p1mm, seg, cam_k, c2w_cv.astype(np.float32)


def _plan(
    task: str,
    mode: str,
    p0: np.ndarray,
    p1: np.ndarray | None,
    t_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, yaw, grip = np.zeros((t_len, 3)), np.zeros(t_len), np.zeros(t_len)
    if task == "PushCube-v1":
        sd = float(rng.choice([-1.0, 1.0]))
        oy = 0.011 * float(rng.choice([-1.0, 1.0])) if mode == "push_eccentric" else 0.0
        pre = np.array([p0[0] - sd * 0.055, p0[1] + oy, 0.025])
        hi = pre + np.array([0.0, 0.0, 0.055])
        end = (
            pre.copy()
            if mode == "null_hover"
            else np.array([p0[0] + sd * 0.11, p0[1] + oy, 0.025])
        )
        grip[:] = 1.0
        for t in range(t_len):
            xyz[t] = (
                hi + (pre - hi) * (t / 4.0)
                if t <= 4
                else pre + (end - pre) * ((t - 4) / max(t_len - 5, 1))
            )
        return xyz, yaw, grip

    assert p1 is not None
    if mode == "push_knock":
        d = (p1[:2] - p0[:2]) / max(float(np.linalg.norm(p1[:2] - p0[:2])), 1e-6)
        pre = np.array([p0[0], p0[1], 0.080])
        s_p = np.array([p0[0] - d[0] * 0.06, p0[1] - d[1] * 0.06, 0.024])
        e_p = np.array([p1[0], p1[1], 0.024])
        grip[:] = 1.0
        for t in range(t_len):
            xyz[t] = (
                pre + (s_p - pre) * (t / 4.0)
                if t <= 4
                else s_p + (e_p - s_p) * ((t - 4) / max(t_len - 5, 1))
            )
        return xyz, yaw, grip

    hi = np.array([p0[0], p0[1], 0.085])
    gr = np.array([p0[0], p0[1], 0.022])
    lf = np.array([p0[0], p0[1], 0.125])
    dst = np.array([p1[0], p1[1], 0.125 if mode == "grasp_stack" else 0.045])
    gv = 0.45 if mode == "slip_drop" else 1.0
    for t in range(t_len):
        if t <= 4:
            xyz[t], grip[t] = hi + (gr - hi) * (t / 4.0), 0.0
        elif t <= 7:
            xyz[t], grip[t] = gr, gv
        elif t <= 13:
            xyz[t], grip[t] = gr + (lf - gr) * ((t - 7) / 6.0), gv
        elif t <= 19:
            xyz[t], grip[t] = lf + (dst - lf) * ((t - 13) / 6.0), gv
        else:
            xyz[t] = dst + np.array(
                [0.0, 0.0, -0.055 if mode == "grasp_stack" else 0.0]
            )
            grip[t] = 0.0 if mode == "grasp_stack" else gv
    return xyz, yaw, grip


def _run_episode(
    env: Any,
    eid: str,
    epi: int,
    t_len: int,
    qi: torch.Tensor,
    robot_segs: set[int],
    glinks: list[Any],
    rng: np.random.Generator,
    seed: int,
) -> dict[str, np.ndarray]:
    eu = env.unwrapped
    env.reset(seed=seed)
    eu.agent.reset(qi)
    ms.settle_maniskill_env(env, settle_steps=10)
    actors = [eu.obj] if eid == "PushCube-v1" else [eu.cubeA, eu.cubeB]
    actor_seg_map = {
        int(a.per_scene_id[0].item()): rs.obj_id_to_seg_id(i + 1)
        for i, a in enumerate(actors)
    }
    p0 = actors[0].pose.p[0].detach().cpu().numpy().astype(np.float64)
    p1 = (
        actors[1].pose.p[0].detach().cpu().numpy().astype(np.float64)
        if len(actors) > 1
        else None
    )
    modes = (
        ("push_center", "push_eccentric", "null_hover")
        if eid == "PushCube-v1"
        else ("grasp_stack", "slip_drop", "push_knock")
    )
    mode_name = modes[epi % 3]
    cmode = rs.COND_INTERVENTIONAL if epi % 2 == 0 else rs.COND_OBSERVATIONAL
    is_int = cmode == rs.COND_INTERVENTIONAL

    kpb = float(rng.uniform(220.0, 620.0))
    kpx, kpy, kpz = (float(kpb * rng.uniform(0.65, 1.35)) for _ in range(3))
    lag = int(rng.choice([0, 1, 2]))
    cxy, cz = float(rng.uniform(0.010, 0.022)), float(rng.uniform(0.014, 0.028))
    c_xyz, c_yaw, c_grp = _plan(eid, mode_name, p0, p1, t_len, rng)

    # Warmup to t=0 pose with obs_mode="none", aligned to FR3 reset orientation rc_0.
    om = getattr(eu, "_obs_mode", "depth+segmentation")
    eu._obs_mode = "none"
    pc, rc_0, _, _, rpw, rrw = ms._get_ms_state(env)
    for s in range(14):
        p_step = pc + (c_xyz[0] - pc) * ((s + 1) / 14.0)
        env.step(ms._world_pose_to_ms_action(p_step, rc_0, float(c_grp[0]), rpw, rrw))
    for _ in range(4):
        env.step(ms._world_pose_to_ms_action(c_xyz[0], rc_0, float(c_grp[0]), rpw, rrw))
    eu._obs_mode = om
    # Bug 1 fix: force render scene sync BEFORE capturing t=0 sensors.
    eu.scene.update_render()

    n_obj = len(actors)
    depth_0p1mm = np.zeros((t_len, 2, rs.IMG_H, rs.IMG_W), dtype=np.uint16)
    seg_id = np.zeros((t_len, 2, rs.IMG_H, rs.IMG_W), dtype=np.uint8)
    cam_k = np.zeros((2, 3, 3), dtype=np.float32)
    cam2world = np.zeros((t_len, 2, 4, 4), dtype=np.float32)
    body_poses = np.zeros((t_len, n_obj, 7), dtype=np.float32)
    body_vel = np.zeros((t_len, n_obj, 6), dtype=np.float32)
    ee_pose_obs = np.zeros((t_len, 7), dtype=np.float32)
    ee_pose_cmd = np.zeros((t_len, 7), dtype=np.float32)
    grip_obs = np.zeros(t_len, dtype=np.float32)
    grip_cmd = np.zeros(t_len, dtype=np.float32)
    ee_pts_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm_obs = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_rad_obs = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    ee_pts_cmd = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_nrm_cmd = np.zeros((t_len, rs.NUM_EE_PTS, 3), dtype=np.float32)
    ee_rad_cmd = np.zeros((t_len, rs.NUM_EE_PTS), dtype=np.float32)
    contact_ee = np.zeros(t_len, dtype=bool)
    contact_obj = np.zeros(t_len, dtype=bool)

    # Bug 2 fix: keep command base rotation aligned with FR3 reset orientation rc_0.
    ctrl_p, rd = c_xyz[0].copy(), rc_0.copy()
    for t in range(t_len):
        if t > 0:
            ti = max(0, t - lag)
            dl = (c_xyz[ti] - ctrl_p) * np.clip(
                np.array([kpx, kpy, kpz]) / 650.0, 0.35, 1.0
            )
            if (nxy := float(np.linalg.norm(dl[:2]))) > cxy:
                dl[:2] *= cxy / nxy
            dl[2] = float(np.clip(dl[2], -cz, cz))
            ctrl_p = ctrl_p + dl
            rot_step = Rotation.from_euler("z", float(c_yaw[ti])).as_matrix() @ rd
            env.step(
                ms._world_pose_to_ms_action(
                    ctrl_p, rot_step, float(c_grp[ti]), rpw, rrw
                )
            )
            eu.scene.update_render()

        po, ro, _, gw, _, _ = ms._get_ms_state(env)
        qo_ee = _rot_to_quat_wxyz(ro @ _TCP_TO_EE_ROT)
        gw_m = float(np.clip(gw, 0.0, MAX_GRIP_OPEN_M))
        ee_pose_obs[t] = np.array([*po, *qo_ee], dtype=np.float32)
        grip_obs[t] = np.float32(gw_m)
        ee_pts_obs[t], ee_nrm_obs[t], ee_rad_obs[t] = rs.ee_surface_from_pose(
            po + ro[:, 2] * _PAD_TIP_OFFSET_M,
            qo_ee,
            gw_m,
            ee_mode=rs.EE_MODE_PARALLEL_JAW,
        )
        if is_int:
            rot_cmd = Rotation.from_euler("z", float(c_yaw[t])).as_matrix() @ rd
            qc_ee = _rot_to_quat_wxyz(rot_cmd @ _TCP_TO_EE_ROT)
            gw_cmd = float(MAX_GRIP_OPEN_M * (1.0 - np.clip(c_grp[t], 0.0, 1.0)))
            ee_pose_cmd[t] = np.array([*c_xyz[t], *qc_ee], dtype=np.float32)
            grip_cmd[t] = np.float32(gw_cmd)
            ee_pts_cmd[t], ee_nrm_cmd[t], ee_rad_cmd[t] = rs.ee_surface_from_pose(
                c_xyz[t] + rot_cmd[:, 2] * _PAD_TIP_OFFSET_M,
                qc_ee,
                gw_cmd,
                ee_mode=rs.EE_MODE_PARALLEL_JAW,
            )

        for oid, act in enumerate(actors):
            ap = act.pose.p[0].detach().cpu().numpy().astype(np.float32)
            aq = act.pose.q[0].detach().cpu().numpy().astype(np.float32)
            if aq[0] < 0.0:
                aq = -aq
            lv = act.linear_velocity[0].detach().cpu().numpy().astype(np.float32)
            av = act.angular_velocity[0].detach().cpu().numpy().astype(np.float32)
            body_poses[t, oid] = np.concatenate([ap, aq])
            body_vel[t, oid] = np.concatenate([lv, av])

        for v_i, cname in enumerate(("base_camera", "hand_camera")):
            d16, s8, ck, c2w = _capture_camera(
                eu._sensors[cname], actor_seg_map, robot_segs
            )
            depth_0p1mm[t, v_i] = d16
            seg_id[t, v_i] = s8
            cam_k[v_i] = ck
            cam2world[t, v_i] = c2w

        contact_ee[t] = any(
            float(
                torch.linalg.norm(eu.scene.get_pairwise_contact_forces(lk, a), dim=1)[
                    0
                ].item()
            )
            > 0.05
            for lk in glinks
            for a in actors
        )
        if n_obj == 2:
            contact_obj[t] = (
                float(
                    torch.linalg.norm(
                        eu.scene.get_pairwise_contact_forces(actors[0], actors[1]),
                        dim=1,
                    )[0].item()
                )
                > 0.05
            )

    return {
        "depth_0p1mm": depth_0p1mm,
        "seg_id": seg_id,
        "cam_K": cam_k,
        "cam2world": cam2world,
        "body_poses": body_poses,
        "body_vel": body_vel,
        "body_asset_refs": np.asarray(["cube_0p04"] * n_obj, dtype=str),
        "body_half_extents": np.full((n_obj, 3), CUBE_HALF_M, dtype=np.float32),
        "ee_pose_obs": ee_pose_obs,
        "ee_pose_cmd": ee_pose_cmd,
        "grip_obs": grip_obs,
        "grip_cmd": grip_cmd,
        "ee_pts_obs": ee_pts_obs,
        "ee_normals_obs": ee_nrm_obs,
        "ee_radii_obs": ee_rad_obs,
        "ee_valid_obs": np.ones(t_len, dtype=bool),
        "ee_pts_cmd": ee_pts_cmd,
        "ee_normals_cmd": ee_nrm_cmd,
        "ee_radii_cmd": ee_rad_cmd,
        "ee_valid_cmd": np.full(t_len, is_int, dtype=bool),
        "contact_ee": contact_ee,
        "contact_obj_env": contact_obj,
        "theta_act": (
            np.array([kpx, kpy, kpz, float(lag), cxy, cz], dtype=np.float32)
            if is_int
            else np.zeros(6, dtype=np.float32)
        ),
        "has_theta_act": np.array(is_int, dtype=bool),
        "cond_mode": np.array(cmode, dtype=np.uint8),
        "dt_s": np.array(1.0 / 15.0, dtype=np.float32),
        "task_name": np.array(eid),
        "mode_name": np.array(mode_name),
    }


def _count_wrist_underground_t0(ep: dict[str, np.ndarray]) -> int:
    dm = ep["depth_0p1mm"][0, 1].astype(np.float64) * rs.DEPTH_SCALE_M
    seg = ep["seg_id"][0, 1]
    k, c2w = ep["cam_K"][1].astype(np.float64), ep["cam2world"][0, 1].astype(np.float64)
    h, w = dm.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    val = (dm > _MIN_DEPTH_M) & (seg != rs.SEG_AGENT)
    if not np.any(val):
        return 0
    pc = np.stack(
        [(u - k[0, 2]) * dm / k[0, 0], (v - k[1, 2]) * dm / k[1, 1], dm],
        axis=-1,
    )
    pw = pc[val] @ c2w[:3, :3].T + c2w[:3, 3]
    return int((pw[:, 2] < -0.01).sum())


def main(argv: list[str] | None = None) -> None:
    """Collect SAPIEN PhysX 5 raw-physics episodes into uncompressed ``dynamics3d_raw_v2`` NPZs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-per-task", type=int, default=60)
    ap.add_argument("--episode-len", type=int, default=rs.EPISODE_LEN)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/mnt/public/daibo/pickup/datasets/sapien_physx5_stage1_eval_v2"),
    )
    args = ap.parse_args(argv)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ms._ensure_robot_registered(ROBOT_UID)

    rng, t0, recs = np.random.default_rng(args.seed), time.perf_counter(), []
    scfg = {
        "base_camera": {"width": rs.IMG_W, "height": rs.IMG_H},
        "hand_camera": {"width": rs.IMG_W, "height": rs.IMG_H},
    }
    for ti, eid in enumerate(("PushCube-v1", "StackCube-v1")):
        env = gym.make(
            eid,
            obs_mode="depth+segmentation",
            control_mode="pd_ee_pose",
            robot_uids=ROBOT_UID,
            reward_mode="none",
            max_episode_steps=None,
            sim_backend="cpu",
            sensor_configs=scfg,
            sim_config=SimConfig(control_freq=15, sim_freq=120),
        )
        eu = env.unwrapped
        qi = torch.tensor(
            ms._reset_qpos_for_robot(ROBOT_UID), dtype=torch.float32, device=eu.device
        )[None]
        robot_segs = {int(lk.per_scene_id[0].item()) for lk in eu.agent.robot.links}
        glinks = [
            lk
            for lk in eu.agent.robot.links
            if any(k in lk.name for k in ("finger", "pad", "knuckle", "robotiq"))
        ]
        try:
            for epi in range(args.num_per_task):
                ep = _run_episode(
                    env,
                    eid,
                    epi,
                    args.episode_len,
                    qi,
                    robot_segs,
                    glinks,
                    rng,
                    args.seed + ti * 1000 + epi,
                )
                rel = f"val_sapien_physx5/ep_{len(recs):04d}.npz"
                op = out / rel
                op.parent.mkdir(parents=True, exist_ok=True)
                np.savez(op, **ep)
                is_int = bool(ep["ee_valid_cmd"][0])
                t0_ee_mm = (
                    float(
                        np.linalg.norm(
                            ep["ee_pts_obs"][0] - ep["ee_pts_cmd"][0], axis=-1
                        ).mean()
                        * 1000.0
                    )
                    if is_int
                    else None
                )
                t0_pos_mm = (
                    float(
                        np.linalg.norm(
                            ep["ee_pose_obs"][0, :3] - ep["ee_pose_cmd"][0, :3]
                        )
                        * 1000.0
                    )
                    if is_int
                    else None
                )
                recs.append(
                    {
                        "path": rel,
                        "task": eid,
                        "mode": str(ep["mode_name"]),
                        "cond_mode": int(ep["cond_mode"]),
                        "num_frames": int(args.episode_len),
                        "bytes": int(op.stat().st_size),
                        "nan_count": sum(
                            int(np.isnan(v).sum())
                            for v in ep.values()
                            if np.issubdtype(v.dtype, np.floating)
                        ),
                        "wrist_underground_t0": _count_wrist_underground_t0(ep),
                        "t0_ee_pts_err_mm": round(t0_ee_mm, 3)
                        if t0_ee_mm is not None
                        else None,
                        "t0_ee_pos_err_mm": round(t0_pos_mm, 3)
                        if t0_pos_mm is not None
                        else None,
                        "contact_ee_frames": int(ep["contact_ee"].sum()),
                    }
                )
        finally:
            env.close()

    ee_errs = [r["t0_ee_pts_err_mm"] for r in recs if r["t0_ee_pts_err_mm"] is not None]
    pos_errs = [
        r["t0_ee_pos_err_mm"] for r in recs if r["t0_ee_pos_err_mm"] is not None
    ]
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "episodes": len(recs),
        "total_bytes": sum(r["bytes"] for r in recs),
        "nan_count": sum(r["nan_count"] for r in recs),
        "wrist_underground_t0_total": sum(r["wrist_underground_t0"] for r in recs),
        "t0_ee_pts_err_mm_max": max(ee_errs) if ee_errs else None,
        "t0_ee_pos_err_mm_max": max(pos_errs) if pos_errs else None,
        "contact_ee_frame_ratio": round(
            sum(r["contact_ee_frames"] for r in recs)
            / max(len(recs) * args.episode_len, 1),
            4,
        ),
    }
    manifest = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "dt_s": round(1.0 / 15.0, 4),
        "depth_scale_m": rs.DEPTH_SCALE_M,
        "img_hw": [rs.IMG_H, rs.IMG_W],
        "episode_len": args.episode_len,
        "splits": {"val_sapien_physx5": [r["path"] for r in recs]},
        "episodes": recs,
        "stats": stats,
    }
    contract = {
        "schema_version": rs.RAW_SCHEMA_VERSION,
        "engine": "sapien_physx5",
        "storage_format": "uncompressed_npz",
        "zero_rgb": True,
        "tasks": ["PushCube-v1", "StackCube-v1"],
        "depth_clip_m": [_MIN_DEPTH_M, _MAX_DEPTH_M],
        "seg_id_contract": {
            "static": rs.SEG_STATIC,
            "agent": rs.SEG_AGENT,
            "objects_start": rs.SEG_OBJ_START,
            "inference_allowed_seg_values": [rs.SEG_AGENT],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "DATASET_CONTRACT.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
