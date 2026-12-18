# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO (robosuite/MuJoCo) zero-shot Pick-up evaluation suite."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluations.cross_sim.contract import (
    EpisodeMetrics,
    LiftHoldTracker,
    StateMode,
    check_state_bounds,
    compute_panel_sha256,
    decode_d18_ee_local_for_panda,
    encode_panda_targets_to_d18_ee_local,
    make_policy_obs,
    panda_rot_to_d18_rot,
    rotate_camera_info_180,
)
from evaluations.cross_sim.libero_robotiq_gripper import (
    LIBERO_PANDA_UID,
    LIBERO_ROBOTIQ_UID,
    LIBERO_SUPPORTED_ROBOT_UIDS,
    PANDA_MAX_OPEN_WIDTH_M,
    ROBOTIQ_MAX_OPEN_WIDTH_M,
    LiberoRobotUid,
    apply_d18_aligned_cameras,
    apply_libero_init_state,
    get_libero_gripper_width_m,
    register_libero_robotiq_gripper,
    resolve_libero_pad_geom_ids,
)

LIBERO_REPO_ROOT = Path("/opt/envs/LIBERO")
OSC_POS_MAX = 0.05
OSC_ROT_MAX = 0.50
CONTACT_FORCE_THRESHOLD_N = 0.05
LIBERO_CAMERA_OBS_NAMES: tuple[str, ...] = (
    "agentview_image",
    "robot0_eye_in_hand_image",
)
LiberoCameraView = Literal["native", "d18_aligned"]


def _set_camera_rendering(env: Any, enabled: bool) -> None:
    """Enable or disable LIBERO camera observables without resetting the env."""
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    observables = getattr(rob, "_observables", None)
    if observables is None:
        return
    for name in LIBERO_CAMERA_OBS_NAMES:
        if name in observables:
            observables[name]._enabled = enabled


def _wrist_rotate_180_for_libero(camera_view: LiberoCameraView) -> bool:
    """Native LIBERO eye-in-hand needs 180-deg flip; D18-aligned wrist cam is natively upright."""
    if camera_view == "native":
        return True
    if camera_view == "d18_aligned":
        return False
    raise ValueError(f"Unsupported LIBERO camera_view: {camera_view!r}")


def _max_open_width_for_libero(robot_uid: LiberoRobotUid) -> float:
    if robot_uid == LIBERO_ROBOTIQ_UID:
        return ROBOTIQ_MAX_OPEN_WIDTH_M
    if robot_uid == LIBERO_PANDA_UID:
        return PANDA_MAX_OPEN_WIDTH_M
    raise ValueError(f"Unsupported LIBERO robot_uid: {robot_uid!r}")


def _make_libero_env(
    bddl_abs: str,
    *,
    robot_uid: LiberoRobotUid = LIBERO_PANDA_UID,
    camera_heights: int = 360,
    camera_widths: int = 640,
    hard_reset: bool = True,
) -> Any:
    """Construct an ``OffScreenRenderEnv`` for ``robot_uid`` and verify its OSC contract."""
    if robot_uid not in LIBERO_SUPPORTED_ROBOT_UIDS:
        raise ValueError(
            f"Unsupported LIBERO robot_uid={robot_uid!r}; "
            f"expected one of {LIBERO_SUPPORTED_ROBOT_UIDS}"
        )
    _ensure_libero_importable()
    from libero.libero.envs import OffScreenRenderEnv

    gripper_type = (
        register_libero_robotiq_gripper()
        if robot_uid == LIBERO_ROBOTIQ_UID
        else "default"
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_abs,
        gripper_types=gripper_type,
        camera_heights=camera_heights,
        camera_widths=camera_widths,
        hard_reset=hard_reset,
    )
    try:
        _assert_libero_runtime_contract(env)
    except Exception:
        env.close()
        raise
    return env


def _reset_libero_episode(
    env: Any,
    *,
    seed: int,
    init_state: np.ndarray,
    robot_uid: LiberoRobotUid = LIBERO_PANDA_UID,
    camera_view: LiberoCameraView = "native",
    settle_steps: int = 10,
    skip_intermediate_renders: bool = False,
) -> dict[str, Any]:
    """Seed, reset, align cameras (if requested), apply init state, and settle."""
    if camera_view not in ("native", "d18_aligned"):
        raise ValueError(f"Unsupported LIBERO camera_view: {camera_view!r}")
    n_settle = max(0, int(settle_steps))
    skip_during_reset = bool(skip_intermediate_renders and n_settle > 0)
    try:
        _set_camera_rendering(env, not skip_during_reset)
        env.seed(int(seed))
        env.reset()
        # Re-apply after hard_reset=True (which recreates _observables) and ensure
        # cameras are enabled whenever a prior episode exited with them disabled.
        _set_camera_rendering(env, not skip_during_reset)
        if camera_view == "d18_aligned":
            apply_d18_aligned_cameras(env)
        obs = apply_libero_init_state(env, init_state, robot_uid=robot_uid)

        for s_i in range(n_settle):
            if skip_during_reset and s_i == n_settle - 1:
                _set_camera_rendering(env, True)
            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        assert obs is not None
        return obs
    finally:
        _set_camera_rendering(env, True)


def _ensure_libero_importable() -> None:
    if str(LIBERO_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(LIBERO_REPO_ROOT))


def libero_language_to_pickup_prompt(language: str) -> str:
    """Convert LIBERO pick-and-place sentence into canonical D18 Pick-up prompt."""
    clean = language.strip()
    if not clean:
        raise ValueError("Empty LIBERO task language")
    m = re.match(r"(?i)^pick up (.+?)(?:\s+and\s+place\b.*)?\.?$", clean)
    if not m:
        raise ValueError(f"Unsupported non-pickup LIBERO task language: {clean!r}")
    phrase = m.group(1).strip().rstrip(".")
    return f"Pick up {phrase}."


def build_libero_panel(
    out_path: Path,
    *,
    suites: tuple[str, ...] = ("libero_object", "libero_spatial"),
    n_init_per_task: int = 5,
) -> dict[str, Any]:
    """Build deterministic frozen 100-episode LIBERO Pick-up panel JSON."""
    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    cases: list[dict[str, Any]] = []
    for suite_name in suites:
        b = benchmark.get_benchmark_dict()[suite_name]()
        for task_id in range(b.n_tasks):
            task = b.get_task(task_id)
            bddl_rel = os.path.join(task.problem_folder, task.bddl_file)
            bddl_abs = os.path.join(get_libero_path("bddl_files"), bddl_rel)
            env = ControlEnv(
                bddl_file_name=bddl_abs,
                use_camera_obs=False,
                has_renderer=False,
                has_offscreen_renderer=False,
            )
            try:
                goal_state = env.env.parsed_problem.get("goal_state", [])
                if not goal_state or len(goal_state[0]) < 2:
                    raise ValueError(
                        f"Missing goal_state for {suite_name} task {task_id}"
                    )
                target_obj = str(goal_state[0][1])
                all_objs = sorted(env.env.objects_dict.keys())
                if target_obj not in all_objs:
                    raise ValueError(
                        f"Target {target_obj!r} not in objects_dict {all_objs}"
                    )
                movable_distractors = [
                    n
                    for n in all_objs
                    if n != target_obj and "basket" not in n and "plate" not in n
                ]
            finally:
                env.close()

            pickup_prompt = libero_language_to_pickup_prompt(task.language)
            for init_idx in range(n_init_per_task):
                cases.append(
                    {
                        "case_id": f"{suite_name}_t{task_id:02d}_i{init_idx:02d}",
                        "suite": suite_name,
                        "task_id": task_id,
                        "init_idx": init_idx,
                        "bddl_rel": bddl_rel,
                        "orig_language": task.language,
                        "prompt": pickup_prompt,
                        "target_object": target_obj,
                        "distractor_objects": movable_distractors,
                        "all_objects": all_objs,
                    }
                )

    panel = {
        "schema_version": 2,
        "env": "libero",
        "suites": list(suites),
        "n_init_per_task": n_init_per_task,
        "control_freq_hz": 20,
        "replan_steps": 10,
        "replan_dt_s": 0.50,
        "episode_budget_s": 20.0,
        "render_wh": [640, 360],
        "num_cases": len(cases),
        "cases": cases,
    }
    panel["panel_sha256"] = compute_panel_sha256(panel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(panel, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return panel


def _assert_libero_runtime_contract(env) -> dict[str, Any]:
    """Assert robosuite image convention and OSC_POSE controller parameters."""
    import robosuite

    if robosuite.macros.IMAGE_CONVENTION != "opengl":
        raise RuntimeError(
            f"Expected robosuite IMAGE_CONVENTION='opengl', got {robosuite.macros.IMAGE_CONVENTION!r}"
        )
    ctrl = env.env.robots[0].controller
    if type(ctrl).__name__ != "OperationalSpaceController":
        raise RuntimeError(
            f"Expected OperationalSpaceController, got {type(ctrl).__name__!r}"
        )
    if int(env.env.control_freq) != 20:
        raise RuntimeError(
            f"Expected LIBERO control_freq=20, got {env.env.control_freq}"
        )
    if not bool(getattr(ctrl, "use_delta", False)):
        raise RuntimeError("Expected LIBERO OSC_POSE use_delta=True")
    expected_out = np.array([OSC_POS_MAX] * 3 + [OSC_ROT_MAX] * 3, dtype=np.float64)
    if not np.allclose(ctrl.output_max, expected_out, atol=1e-6):
        raise RuntimeError(f"Unexpected OSC output_max={ctrl.output_max}")
    if not np.allclose(ctrl.output_min, -expected_out, atol=1e-6):
        raise RuntimeError(f"Unexpected OSC output_min={ctrl.output_min}")
    if not np.allclose(ctrl.input_max, np.ones(6), atol=1e-6):
        raise RuntimeError(f"Unexpected OSC input_max={ctrl.input_max}")
    if not np.allclose(ctrl.input_min, -np.ones(6), atol=1e-6):
        raise RuntimeError(f"Unexpected OSC input_min={ctrl.input_min}")
    return {
        "image_convention": robosuite.macros.IMAGE_CONVENTION,
        "controller": type(ctrl).__name__,
        "control_freq": int(env.env.control_freq),
        "use_delta": True,
        "output_max": [float(x) for x in ctrl.output_max],
    }


def _get_libero_ee_pose_base(
    env: Any,
    p_cur: np.ndarray,
    r_cur: np.ndarray,
) -> dict[str, list[Any]]:
    """Return D18-convention grasp-site pose ``(pos, rot)`` in ``robot0_base`` frame."""
    sim = env.env.sim
    base_bid = sim.model.body_name2id("robot0_base")
    base_pos = sim.data.body_xpos[base_bid].astype(np.float64)
    base_rot = sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64)
    ee_pos_base = base_rot.T @ (np.asarray(p_cur, dtype=np.float64) - base_pos)
    ee_rot_base = panda_rot_to_d18_rot(base_rot.T @ np.asarray(r_cur, dtype=np.float64))
    return {
        "pos": ee_pos_base.tolist(),
        "rot": ee_rot_base.tolist(),
    }


def _get_libero_camera_info(
    env: Any,
    width: int,
    height: int,
    *,
    wrist_width: int | None = None,
    wrist_height: int | None = None,
    rotate_wrist_180: bool = True,
) -> dict[str, dict[str, Any]]:
    """Extract robot-base OpenCV extrinsics and intrinsics for LIBERO cameras."""
    sim = env.env.sim
    base_bid = sim.model.body_name2id("robot0_base")
    base_pos = sim.data.body_xpos[base_bid].astype(np.float64)
    base_rot = sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64)

    world_to_base = np.eye(4, dtype=np.float64)
    world_to_base[:3, :3] = base_rot.T
    world_to_base[:3, 3] = -base_rot.T @ base_pos

    def _build_entry(cam_name: str, w: int, h: int) -> dict[str, Any]:
        cam_id = sim.model.camera_name2id(cam_name)
        cam_pos_w = sim.data.cam_xpos[cam_id].astype(np.float64)
        cam_rot_mj = sim.data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
        cam_rot_cv = cam_rot_mj @ np.diag([1.0, -1.0, -1.0])

        cam2world_cv = np.eye(4, dtype=np.float64)
        cam2world_cv[:3, :3] = cam_rot_cv
        cam2world_cv[:3, 3] = cam_pos_w
        cam2base_cv = world_to_base @ cam2world_cv

        fovy_deg = float(sim.model.cam_fovy[cam_id])
        fy = 0.5 * h / float(np.tan(np.deg2rad(fovy_deg) * 0.5))
        return {
            "cam2base_cv": cam2base_cv.tolist(),
            "intrinsics": [float(fy), float(fy), 0.5 * w, 0.5 * h],
            "image_size": [int(w), int(h)],
        }

    w, h = int(width), int(height)
    w_w = int(w if wrist_width is None else wrist_width)
    w_h = int(h if wrist_height is None else wrist_height)
    wri_entry = _build_entry("robot0_eye_in_hand", w_w, w_h)
    if rotate_wrist_180:
        wri_entry = rotate_camera_info_180(wri_entry)
    return {
        "base_0_rgb": _build_entry("agentview", w, h),
        "left_wrist_0_rgb": wri_entry,
    }


def _get_libero_body_pos(env, obj_name: str) -> np.ndarray:
    sim = env.env.sim
    bid = sim.model.body_name2id(f"{obj_name}_main")
    return sim.data.body_xpos[bid].astype(np.float64).copy()


def _resolve_object_geom_ids(env, obj_name: str) -> set[int]:
    """Resolve exact MuJoCo geom IDs belonging to ``{obj_name}_main`` and its descendants."""
    sim = env.env.sim
    root_bid = sim.model.body_name2id(f"{obj_name}_main")
    body_ids = {root_bid}
    for bid in range(sim.model.nbody):
        cur = bid
        while cur > 0:
            if cur == root_bid:
                body_ids.add(bid)
                break
            cur = int(sim.model.body_parentid[cur])
    geom_ids = {
        gid
        for gid in range(sim.model.ngeom)
        if int(sim.model.geom_bodyid[gid]) in body_ids
    }
    if not geom_ids:
        raise RuntimeError(f"Resolved 0 geoms for LIBERO object {obj_name!r}")
    return geom_ids


def _resolve_gripper_finger_geom_ids(env) -> tuple[set[int], set[int]]:
    """Resolve exact MuJoCo geom IDs for left and right gripper fingers."""
    sim = env.env.sim
    ig = env.env.robots[0].gripper.important_geoms
    left_names = set(ig.get("left_finger", [])) | set(ig.get("left_fingerpad", []))
    right_names = set(ig.get("right_finger", [])) | set(ig.get("right_fingerpad", []))
    left_ids = {int(sim.model.geom_name2id(n)) for n in left_names}
    right_ids = {int(sim.model.geom_name2id(n)) for n in right_names}
    if not left_ids or not right_ids:
        raise RuntimeError("Failed to resolve LIBERO left/right finger geom IDs")
    return left_ids, right_ids


def _check_libero_gripper_contact(
    env,
    left_geom_ids: set[int],
    right_geom_ids: set[int],
    target_geom_ids: set[int],
) -> bool:
    """Verify real MuJoCo bilateral finger resultant force (> 0.05 N on both fingers)."""
    import mujoco

    sim = env.env.sim
    ncon = int(sim.data.ncon)
    if ncon <= 0 or not left_geom_ids or not right_geom_ids or not target_geom_ids:
        return False

    contact = sim.data.contact
    g1 = np.asarray(contact.geom1[:ncon], dtype=np.int64)
    g2 = np.asarray(contact.geom2[:ncon], dtype=np.int64)
    t_arr = np.fromiter(target_geom_ids, dtype=np.int64, count=len(target_geom_ids))
    l_arr = np.fromiter(left_geom_ids, dtype=np.int64, count=len(left_geom_ids))
    r_arr = np.fromiter(right_geom_ids, dtype=np.int64, count=len(right_geom_ids))

    g1_t = np.isin(g1, t_arr)
    g2_t = np.isin(g2, t_arr)
    hit_l = (np.isin(g1, l_arr) & g2_t) | (np.isin(g2, l_arr) & g1_t)
    hit_r = (np.isin(g1, r_arr) & g2_t) | (np.isin(g2, r_arr) & g1_t)
    if not (bool(hit_l.any()) and bool(hit_r.any())):
        return False

    m_raw = sim.model._model
    d_raw = sim.data._data
    f_buf = np.zeros(6, dtype=np.float64)
    l_vec = np.zeros(3, dtype=np.float64)
    r_vec = np.zeros(3, dtype=np.float64)
    for idx in np.flatnonzero(hit_l | hit_r):
        i = int(idx)
        con = contact[i]
        mujoco.mj_contactForce(m_raw, d_raw, i, f_buf)
        rot_c2w = np.asarray(con.frame, dtype=np.float64).reshape(3, 3).T
        f_world = rot_c2w @ f_buf[:3]
        g1_i = int(g1[i])
        if hit_l[i]:
            sign = 1.0 if g1_i in left_geom_ids else -1.0
            l_vec += sign * f_world
        if hit_r[i]:
            sign = 1.0 if g1_i in right_geom_ids else -1.0
            r_vec += sign * f_world
    return (float(np.linalg.norm(l_vec)) > CONTACT_FORCE_THRESHOLD_N) and (
        float(np.linalg.norm(r_vec)) > CONTACT_FORCE_THRESHOLD_N
    )


def _get_object_top_z(env, target_geom_ids: set[int]) -> float:
    """Estimate upper surface z of target object from its resolved MuJoCo geoms."""
    sim = env.env.sim
    top_z = -1e9
    for gid in target_geom_ids:
        z_c = float(sim.data.geom_xpos[gid, 2])
        # Use bounding sphere radius for conservative top estimate
        r_b = float(sim.model.geom_rbound[gid])
        top_z = max(top_z, z_c + min(r_b, float(np.max(sim.model.geom_size[gid]))))
    return top_z


def _osc_pose_feedback_action(
    cur_pos: np.ndarray,
    cur_rot: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_rot: np.ndarray,
    grip_closedness: float,
    *,
    continuous_gripper: bool = False,
) -> np.ndarray:
    """Compute normalized 7D LIBERO OSC_POSE feedback command to track target pose."""
    e_pos = tgt_pos - cur_pos
    r_err = tgt_rot @ cur_rot.T
    e_rot = Rotation.from_matrix(r_err).as_rotvec()
    u_pos = np.clip(e_pos / OSC_POS_MAX, -1.0, 1.0)
    u_rot = np.clip(e_rot / OSC_ROT_MAX, -1.0, 1.0)
    # Gripper cmd polarity: -1.0 = open, +1.0 = closed.
    if continuous_gripper:
        u_grip = float(2.0 * np.clip(float(grip_closedness), 0.0, 1.0) - 1.0)
    else:
        u_grip = 1.0 if float(grip_closedness) >= 0.5 else -1.0
    return np.concatenate([u_pos, u_rot, [u_grip]]).astype(np.float64)


def _resample_chunk_for_20hz(
    anchor_pos: np.ndarray,
    anchor_rot: np.ndarray,
    anchor_grip_closedness: float,
    target_positions: np.ndarray,
    target_rotations: np.ndarray,
    gripper_closedness: np.ndarray,
    *,
    src_dt_s: float = 33.0 / 500.0,
    dst_dt_s: float = 1.0 / 20.0,
    n_out: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample 15.15 Hz H=8 chunk onto 20 Hz replan horizon (n_out=10 steps = 0.50 s)."""
    h = len(target_positions)
    t_in = np.arange(h + 1, dtype=np.float64) * src_dt_s
    t_out = np.clip(np.arange(1, n_out + 1, dtype=np.float64) * dst_dt_s, 0.0, t_in[-1])
    pos_in = np.concatenate([anchor_pos[None, :], target_positions], axis=0)
    rot_in = np.concatenate([anchor_rot[None, :, :], target_rotations], axis=0)
    grip_in = np.concatenate(
        [[float(anchor_grip_closedness)], gripper_closedness], axis=0
    )

    pos_out = np.stack(
        [np.interp(t_out, t_in, pos_in[:, d]) for d in range(3)], axis=-1
    )
    slerp = Slerp(t_in, Rotation.from_matrix(rot_in))
    rot_out = slerp(t_out).as_matrix()
    grip_out = np.interp(t_out, t_in, grip_in)
    return pos_out, rot_out, grip_out


def run_libero_tracking_gate(
    sample_case: dict[str, Any],
    *,
    robot_uid: LiberoRobotUid = LIBERO_PANDA_UID,
    camera_view: LiberoCameraView = "native",
) -> dict[str, Any]:
    """Deterministic injected-action tracking gate (no VLM) verifying frames & OSC_POSE."""
    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    b = benchmark.get_benchmark_dict()[sample_case["suite"]]()
    init_states = b.get_task_init_states(int(sample_case["task_id"]))
    bddl_abs = os.path.join(get_libero_path("bddl_files"), sample_case["bddl_rel"])
    env = _make_libero_env(
        bddl_abs, robot_uid=robot_uid, camera_heights=360, camera_widths=640
    )
    try:
        ctrl_info = _assert_libero_runtime_contract(env)
        obs = _reset_libero_episode(
            env,
            seed=int(sample_case["task_id"]) * 100 + int(sample_case["init_idx"]),
            init_state=init_states[int(sample_case["init_idx"])],
            robot_uid=robot_uid,
            camera_view=camera_view,
            settle_steps=10,
        )
        pad_gids = resolve_libero_pad_geom_ids(env)
        max_open_w = _max_open_width_for_libero(robot_uid)
        cont_grip = robot_uid == LIBERO_ROBOTIQ_UID

        probes = [
            ("d18_+x_40mm", np.array([0.04, 0.0, 0.0]), "z", 0.0, 0.0),
            ("d18_-x_40mm", np.array([-0.04, 0.0, 0.0]), "z", 0.0, 0.0),
            ("d18_+y_40mm", np.array([0.0, 0.04, 0.0]), "z", 0.0, 0.0),
            ("d18_-y_40mm", np.array([0.0, -0.04, 0.0]), "z", 0.0, 0.0),
            ("d18_+z_down_40mm", np.array([0.0, 0.0, 0.04]), "z", 0.0, 0.0),
            ("d18_-z_up_40mm", np.array([0.0, 0.0, -0.04]), "z", 0.0, 0.0),
            ("d18_pitch_x_+12deg", np.zeros(3), "x", np.deg2rad(12.0), 0.0),
            ("d18_pitch_x_-12deg", np.zeros(3), "x", np.deg2rad(-12.0), 0.0),
            ("d18_yaw_+20deg", np.zeros(3), "z", np.deg2rad(20.0), 0.0),
            ("grip_close", np.zeros(3), "z", 0.0, 1.0),
            ("grip_open", np.zeros(3), "z", 0.0, 0.0),
        ]
        results: list[dict[str, Any]] = []
        all_ok = True
        c_mat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        for name, dp_d18, rot_axis, rot_rad, grip in probes:
            p0 = obs["robot0_eef_pos"].astype(np.float64)
            r0 = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
            q0 = obs["robot0_joint_pos"].astype(np.float64)
            gw0 = get_libero_gripper_width_m(
                env, obs, robot_uid=robot_uid, pad_geom_ids=pad_gids
            )
            cur_closedness = float(np.clip(1.0 - gw0 / max_open_w, 0.0, 1.0))
            r_wd0 = r0 @ c_mat
            exp_p = p0 + r_wd0 @ dp_d18
            dr_full = Rotation.from_euler(rot_axis, rot_rad).as_matrix()
            exp_r = r_wd0 @ dr_full @ c_mat.T

            raw = np.zeros((8, 10), dtype=np.float32)
            for k in range(8):
                frac = (k + 1) / 8.0
                raw[k, 0:3] = dp_d18 * frac
                dr = Rotation.from_euler(rot_axis, rot_rad * frac).as_matrix()
                raw[k, 3:9] = np.concatenate([dr[:, 0], dr[:, 1]])
                raw[k, 9] = grip
            dec = decode_d18_ee_local_for_panda(
                raw, anchor_panda_pos=p0, anchor_panda_rot=r0, anchor_qpos=q0
            )
            assert dec.target_positions is not None and dec.target_rotations is not None
            pos_10, rot_10, grip_10 = _resample_chunk_for_20hz(
                p0,
                r0,
                cur_closedness,
                dec.target_positions,
                dec.target_rotations,
                dec.gripper_closedness,
            )
            for k in range(10):
                cp = obs["robot0_eef_pos"].astype(np.float64)
                cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                act = _osc_pose_feedback_action(
                    cp,
                    cr,
                    pos_10[k],
                    rot_10[k],
                    float(grip_10[k]),
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
            replan_err_mm = float(
                np.linalg.norm(obs["robot0_eef_pos"].astype(np.float64) - exp_p)
                * 1000.0
            )
            for _ in range(6):
                cp = obs["robot0_eef_pos"].astype(np.float64)
                cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                act = _osc_pose_feedback_action(
                    cp,
                    cr,
                    exp_p,
                    exp_r,
                    float(grip_10[-1]),
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
            p1 = obs["robot0_eef_pos"].astype(np.float64)
            r1 = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
            gw1 = get_libero_gripper_width_m(
                env, obs, robot_uid=robot_uid, pad_geom_ids=pad_gids
            )
            pos_err_mm = float(np.linalg.norm(p1 - exp_p) * 1000.0)
            rot_err_deg = float(
                np.rad2deg(
                    np.linalg.norm(Rotation.from_matrix(exp_r @ r1.T).as_rotvec())
                )
            )
            if name == "grip_close":
                ok = gw1 < 0.020
            elif name == "grip_open":
                ok = gw1 > 0.068
            else:
                ok = pos_err_mm < 10.0 and rot_err_deg < 5.0
            all_ok = all_ok and ok
            results.append(
                {
                    "probe": name,
                    "replan_err_mm": round(replan_err_mm, 2),
                    "pos_err_mm": round(pos_err_mm, 2),
                    "rot_err_deg": round(rot_err_deg, 2),
                    "grip_width_mm": round(gw1 * 1000.0, 2),
                    "passed": ok,
                }
            )
        return {
            "passed": all_ok,
            "robot_uid": robot_uid,
            "camera_view": camera_view,
            "controller": ctrl_info,
            "probes": results,
        }
    finally:
        env.close()


def _oracle_chunk_libero(
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    target_pos: np.ndarray,
    target_top_z: float,
    phase: list[str],
    in_contact: bool,
    *,
    is_bowl: bool = False,
) -> np.ndarray:
    """Geometry-aware top-down Pick-up oracle emitting D18 ``ee_local_delta_pose6d`` (8, 10)."""
    neutral_rot = np.diag([1.0, -1.0, -1.0])
    grasp_xy = target_pos[:2].copy()
    if is_bowl:
        # Neutral Panda finger closing axis is +/- y_world; offsetting +0.052 m along y_world
        # straddles inside & outside the ~5.6 cm radius bowl rim wall cleanly.
        grasp_xy[1] += 0.052
        z_grasp = float(max(target_pos[2] + 0.015, target_top_z - 0.028))
    else:
        # Grasp tall bottles (salad dressing, ketchup ~14.7 cm) ~3.2 cm below cap to avoid palm hit.
        z_grasp = float(max(target_pos[2] + 0.010, target_top_z - 0.032))

    xy_err = float(np.linalg.norm(tcp_pos[:2] - grasp_xy))
    if phase[0] == "approach":
        goal = np.array(
            [grasp_xy[0], grasp_xy[1], max(target_top_z + 0.08, target_pos[2] + 0.11)]
        )
        grip = 0.0
        if xy_err < 0.018 and tcp_pos[2] < goal[2] + 0.03:
            phase[0] = "descend"
    elif phase[0] == "descend":
        goal = np.array([grasp_xy[0], grasp_xy[1], z_grasp])
        grip = 0.0
        if xy_err < 0.018 and abs(tcp_pos[2] - z_grasp) < 0.020:
            phase[0] = "close"
    elif phase[0] == "close":
        goal = np.array([grasp_xy[0], grasp_xy[1], z_grasp])
        grip = 1.0
        phase[0] = "close_hold" if not in_contact else "lift"
    elif phase[0] == "close_hold":
        goal = np.array([grasp_xy[0], grasp_xy[1], z_grasp])
        grip = 1.0
        phase[0] = "lift"
    else:
        goal = np.array([grasp_xy[0], grasp_xy[1], target_pos[2] + 0.18])
        grip = 1.0

    pts = []
    cur = tcp_pos.copy()
    for _ in range(8):
        rem = goal - cur
        d = float(np.linalg.norm(rem))
        cur = cur + rem * (0.025 / d) if d > 0.025 else goal.copy()
        pts.append(cur.copy())
    rots = np.repeat(neutral_rot[None, :, :], 8, axis=0)
    grips = np.full((8,), grip, dtype=np.float64)
    return encode_panda_targets_to_d18_ee_local(
        np.stack(pts, axis=0),
        rots,
        grips,
        anchor_panda_pos=tcp_pos,
        anchor_panda_rot=tcp_rot,
    )


def run_libero_episode(
    case: dict[str, Any],
    *,
    policy: Any | None = None,
    oracle: bool = False,
    state_mode: StateMode = "real_qpos",
    camera_view: LiberoCameraView = "native",
    robot_uid: LiberoRobotUid = LIBERO_PANDA_UID,
    max_steps: int = 400,
    eval_seed: int = 0,
    capture_frames: bool = False,
    skip_intermediate_renders: bool = True,
) -> tuple[EpisodeMetrics, dict[str, Any], list[np.ndarray]]:
    """Run one frozen LIBERO Pick-up episode (20 s @ 20 Hz = 400 steps)."""
    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    env = None
    frames: list[np.ndarray] = []
    bounds_info: dict[str, Any] = {"in_bounds": False, "oob_dims": [], "state8": []}
    tracker: LiftHoldTracker | None = None
    err_msg: str | None = None
    target_name = case["target_object"]
    rotate_wrist = _wrist_rotate_180_for_libero(camera_view)
    max_open_w = _max_open_width_for_libero(robot_uid)
    cont_grip = robot_uid == LIBERO_ROBOTIQ_UID
    try:
        b = benchmark.get_benchmark_dict()[case["suite"]]()
        init_states = b.get_task_init_states(int(case["task_id"]))
        bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
        env = _make_libero_env(
            bddl_abs, robot_uid=robot_uid, camera_heights=360, camera_widths=640
        )
        obs = _reset_libero_episode(
            env,
            seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
            init_state=init_states[int(case["init_idx"])],
            robot_uid=robot_uid,
            camera_view=camera_view,
            settle_steps=10,
            skip_intermediate_renders=skip_intermediate_renders,
        )
        pad_gids = resolve_libero_pad_geom_ids(env)

        q0 = obs["robot0_joint_pos"].astype(np.float64)
        gw0 = get_libero_gripper_width_m(
            env, obs, robot_uid=robot_uid, pad_geom_ids=pad_gids
        )
        bounds_info = check_state_bounds(np.append(q0, gw0))

        distractor_names = case.get(
            "distractor_objects",
            [
                n
                for n in case["all_objects"]
                if n != target_name and "basket" not in n and "plate" not in n
            ],
        )
        left_gids, right_gids = _resolve_gripper_finger_geom_ids(env)
        target_gids = _resolve_object_geom_ids(env, target_name)
        init_t_z = float(_get_libero_body_pos(env, target_name)[2])
        init_d_z = {n: float(_get_libero_body_pos(env, n)[2]) for n in distractor_names}

        tracker = LiftHoldTracker(
            initial_target_z=init_t_z,
            initial_distractor_z=init_d_z,
            control_freq_hz=20.0,
        )
        oracle_phase = ["approach"]
        is_bowl = "bowl" in target_name.lower()
        step = 0
        gen_idx = 0
        last_contact = False

        while step < max_steps:
            p_cur = obs["robot0_eef_pos"].astype(np.float64)
            r_cur = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
            q_cur = obs["robot0_joint_pos"].astype(np.float64)
            gw_cur = get_libero_gripper_width_m(
                env, obs, robot_uid=robot_uid, pad_geom_ids=pad_gids
            )
            # robosuite IMAGE_CONVENTION="opengl" returns bottom-up images (vertical flip only).
            ext_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
            wri_rgb_true = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])

            if oracle:
                t_pos = _get_libero_body_pos(env, target_name)
                t_top_z = _get_object_top_z(env, target_gids)
                raw_chunk = _oracle_chunk_libero(
                    p_cur,
                    r_cur,
                    t_pos,
                    t_top_z,
                    oracle_phase,
                    last_contact,
                    is_bowl=is_bowl,
                )
            else:
                assert policy is not None
                camera_info = _get_libero_camera_info(
                    env,
                    int(ext_rgb.shape[1]),
                    int(ext_rgb.shape[0]),
                    wrist_width=int(wri_rgb_true.shape[1]),
                    wrist_height=int(wri_rgb_true.shape[0]),
                    rotate_wrist_180=rotate_wrist,
                )
                p_obs = make_policy_obs(
                    ext_rgb,
                    wri_rgb_true,
                    prompt=case["prompt"],
                    joint_qpos7=q_cur,
                    gripper_width_m=gw_cur,
                    state_mode=state_mode,
                    rotate_wrist_180=rotate_wrist,
                    camera_info=camera_info,
                    ee_pose_base=_get_libero_ee_pose_base(env, p_cur, r_cur),
                )
                raw_chunk = policy.predict_batch(
                    [p_obs], [case["case_id"]], [gen_idx], eval_seed=eval_seed
                )[0]
            gen_idx += 1

            decoded = decode_d18_ee_local_for_panda(
                raw_chunk,
                anchor_panda_pos=p_cur,
                anchor_panda_rot=r_cur,
                anchor_qpos=q_cur,
                expected_horizon=8,
            )
            assert (
                decoded.target_positions is not None
                and decoded.target_rotations is not None
            )
            cur_closedness = float(np.clip(1.0 - gw_cur / max_open_w, 0.0, 1.0))
            pos_10, rot_10, grip_10 = _resample_chunk_for_20hz(
                p_cur,
                r_cur,
                cur_closedness,
                decoded.target_positions,
                decoded.target_rotations,
                decoded.gripper_closedness,
                n_out=10,
            )
            rem_steps = min(10, max_steps - step)
            for k in range(rem_steps):
                if skip_intermediate_renders:
                    need_render = (k == rem_steps - 1) or (
                        capture_frames and ((step + 1) % 2 == 0)
                    )
                    _set_camera_rendering(env, need_render)
                cur_p = obs["robot0_eef_pos"].astype(np.float64)
                cur_r = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                act = _osc_pose_feedback_action(
                    cur_p,
                    cur_r,
                    pos_10[k],
                    rot_10[k],
                    float(grip_10[k]),
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
                step += 1

                p_now = obs["robot0_eef_pos"].astype(np.float64)
                t_now = _get_libero_body_pos(env, target_name)
                d_now = {n: _get_libero_body_pos(env, n) for n in distractor_names}
                last_contact = _check_libero_gripper_contact(
                    env, left_gids, right_gids, target_gids
                )
                if capture_frames and (step % 2 == 0):
                    e_f = obs["agentview_image"][::-1]
                    w_f = (
                        obs["robot0_eye_in_hand_image"][:, ::-1]
                        if rotate_wrist
                        else obs["robot0_eye_in_hand_image"][::-1]
                    )
                    frames.append(np.concatenate([e_f, w_f], axis=1))

                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=last_contact,
                ):
                    break
            if tracker.strict_success:
                break
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            _set_camera_rendering(env, True)
            env.close()

    if tracker is None:
        tracker = LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "prompt": case["prompt"],
        "target_object": target_name,
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "state_bounds": bounds_info,
    }
    return metrics, meta, frames
