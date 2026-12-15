# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Vectorized 2-wave pipelined SubprocVecEnv runner for high-throughput cross-sim evaluation."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    LiftHoldTracker,
    StateMode,
    check_state_bounds,
    decode_d18_ee_local_for_panda,
    make_policy_obs,
)
from evaluations.cross_sim.libero_env import (
    LiberoCameraView,
    _check_libero_gripper_contact,
    _ensure_libero_importable,
    _get_libero_body_pos,
    _get_libero_camera_info,
    _get_libero_ee_pose_base,
    _make_libero_env,
    _max_open_width_for_libero,
    _osc_pose_feedback_action,
    _resample_chunk_for_20hz,
    _reset_libero_episode,
    _resolve_gripper_finger_geom_ids,
    _resolve_object_geom_ids,
    _wrist_rotate_180_for_libero,
)
from evaluations.cross_sim.libero_robotiq_gripper import (
    LIBERO_PANDA_UID,
    LIBERO_ROBOTIQ_UID,
    LiberoRobotUid,
    get_libero_gripper_width_m,
    resolve_libero_pad_geom_ids,
)
from evaluations.cross_sim.maniskill_env import (
    DEFAULT_ROBOT_UID,
    CameraView,
    RobotUid,
    _check_ms_finger_contact,
    _get_ms_camera_info,
    _get_ms_ee_pose_base,
    _get_ms_state,
    _make_single_episode_env,
    _world_pose_to_ms_action,
    _wrist_rotate_180_for_env,
)


def _step_ms_case_in_worker(
    conn: Any,
    case: dict[str, Any],
    *,
    camera_view: CameraView,
    robot_uid: RobotUid,
    state_mode: StateMode,
    max_steps: int,
    capture_frames: bool,
) -> tuple[dict[str, Any], list[np.ndarray]] | None:
    """Run one ManiSkill3 episode inside a persistent worker, skipping intermediate renders."""
    env = None
    frames: list[np.ndarray] = []
    bounds_info: dict[str, Any] = {"in_bounds": False, "oob_dims": [], "state8": []}
    tracker: LiftHoldTracker | None = None
    err_msg: str | None = None
    try:
        env = _make_single_episode_env(
            case, camera_view=camera_view, robot_uid=robot_uid
        )
        rotate_wrist = _wrist_rotate_180_for_env(env)
        env.reset(seed=int(case["seed"]))
        p0, r0, _, _, rp_w, rr_w = _get_ms_state(env)
        hold_act = _world_pose_to_ms_action(p0, r0, 0.0, rp_w, rr_w)
        # Skip Vulkan rendering on settle steps 0..8; render only on final settle step 9.
        obs = None
        for s_i in range(10):
            env.unwrapped._obs_mode = "rgb" if s_i == 9 else "none"
            obs, _, _, _, _ = env.step(hold_act)

        _, _, q0, gw0, _, _ = _get_ms_state(env)
        bounds_info = check_state_bounds(np.append(q0, gw0))
        target_actor = env.unwrapped.obj_actors[int(case["target_idx"])]
        init_t_z = float(target_actor.pose.p[0, 2].item())
        distractors = {
            f"obj_{j}": env.unwrapped.obj_actors[j]
            for j in range(len(env.unwrapped.obj_actors))
            if j != int(case["target_idx"])
        }
        init_d_z = {k: float(a.pose.p[0, 2].item()) for k, a in distractors.items()}
        tracker = LiftHoldTracker(
            initial_target_z=init_t_z,
            initial_distractor_z=init_d_z,
            control_freq_hz=15.0,
        )

        step = 0
        gen_idx = 0
        while step < max_steps:
            p_cur, r_cur, q_cur, gw_cur, rp_w, rr_w = _get_ms_state(env)
            ext_rgb = obs["sensor_data"]["base_camera"]["rgb"][0].detach().cpu().numpy()
            wri_rgb = obs["sensor_data"]["hand_camera"]["rgb"][0].detach().cpu().numpy()
            cam_info = _get_ms_camera_info(
                obs,
                rp_w,
                rr_w,
                int(ext_rgb.shape[1]),
                int(ext_rgb.shape[0]),
                wrist_width=int(wri_rgb.shape[1]),
                wrist_height=int(wri_rgb.shape[0]),
                rotate_wrist_180=rotate_wrist,
            )
            p_obs = make_policy_obs(
                ext_rgb,
                wri_rgb,
                prompt=case["prompt"],
                joint_qpos7=q_cur,
                gripper_width_m=gw_cur,
                state_mode=state_mode,
                rotate_wrist_180=rotate_wrist,
                camera_info=cam_info,
                ee_pose_base=_get_ms_ee_pose_base(p_cur, r_cur, rp_w, rr_w),
            )
            conn.send(
                {
                    "status": "obs",
                    "obs": p_obs,
                    "case_id": case["case_id"],
                    "gen": gen_idx,
                }
            )
            msg = conn.recv()
            if msg["cmd"] == "shutdown":
                return None
            raw_chunk = msg["action_chunk"]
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
            rem_steps = min(8, max_steps - step)
            for k in range(rem_steps):
                need_rgb = (k == rem_steps - 1) or (
                    capture_frames and ((step + 1) % 2 == 0)
                )
                env.unwrapped._obs_mode = "rgb" if need_rgb else "none"
                act = _world_pose_to_ms_action(
                    decoded.target_positions[k],
                    decoded.target_rotations[k],
                    float(decoded.gripper_closedness[k]),
                    rp_w,
                    rr_w,
                )
                obs, _, _, _, _ = env.step(act)
                step += 1

                p_now, _, _, _, _, _ = _get_ms_state(env)
                t_now = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
                d_now = {
                    k_d: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                    for k_d, a in distractors.items()
                }
                in_contact = _check_ms_finger_contact(env, target_actor)
                if capture_frames and (step % 2 == 0):
                    e_f = (
                        obs["sensor_data"]["base_camera"]["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    w_f = (
                        obs["sensor_data"]["hand_camera"]["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    if rotate_wrist:
                        w_f = w_f[::-1, ::-1]
                    frames.append(np.concatenate([e_f, w_f], axis=1))
                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=in_contact,
                ):
                    break
            if tracker.strict_success:
                break
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=15.0
        )
    rec = {
        "meta": {
            "case_id": case["case_id"],
            "suite": case["suite"],
            "prompt": case["prompt"],
            "camera_view": camera_view,
            "robot_uid": robot_uid,
            "state_bounds": bounds_info,
        },
        "metrics": dataclasses.asdict(tracker.finalize(sim_or_policy_error=err_msg)),
    }
    return rec, frames


def _maniskill_worker_main(
    conn: Any,
    camera_view: CameraView,
    robot_uid: RobotUid,
    state_mode: StateMode,
    max_steps: int,
) -> None:
    try:
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                return
            if cmd == "start_case":
                out = _step_ms_case_in_worker(
                    conn,
                    msg["case"],
                    camera_view=camera_view,
                    robot_uid=robot_uid,
                    state_mode=state_mode,
                    max_steps=max_steps,
                    capture_frames=bool(msg["capture_frames"]),
                )
                if out is None:
                    return
                rec, frames = out
                conn.send({"status": "done", "record": rec, "frames": frames})
    finally:
        conn.close()


def _libero_worker_main(
    conn: Any,
    camera_view: LiberoCameraView,
    robot_uid: LiberoRobotUid,
    state_mode: StateMode,
    max_steps: int,
) -> None:
    """Persistent LIBERO worker that reuses OffScreenRenderEnv per BDDL & skips intermediate renders."""
    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    from rlinf.envs.sim.libero.venv import _set_camera_rendering

    rotate_wrist = _wrist_rotate_180_for_libero(camera_view)
    max_open_w = _max_open_width_for_libero(robot_uid)
    cont_grip = robot_uid == LIBERO_ROBOTIQ_UID

    bench_cache: dict[str, Any] = {}
    cached_bddl: str | None = None
    cached_env: Any = None
    cached_fingers: tuple[set[int], set[int]] | None = None
    cached_pads: tuple[int, int] | None = None

    try:
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                return
            if cmd != "start_case":
                continue

            case = msg["case"]
            capture_frames = bool(msg["capture_frames"])
            frames: list[np.ndarray] = []
            bounds_info: dict[str, Any] = {
                "in_bounds": False,
                "oob_dims": [],
                "state8": [],
            }
            tracker: LiftHoldTracker | None = None
            err_msg: str | None = None
            target_name = case["target_object"]
            try:
                suite = case["suite"]
                if suite not in bench_cache:
                    bench_cache[suite] = benchmark.get_benchmark_dict()[suite]()
                b = bench_cache[suite]
                init_states = b.get_task_init_states(int(case["task_id"]))
                bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
                if cached_bddl != bddl_abs or cached_env is None:
                    if cached_env is not None:
                        cached_env.close()
                    cached_env = _make_libero_env(
                        bddl_abs,
                        robot_uid=robot_uid,
                        camera_heights=360,
                        camera_widths=640,
                    )
                    cached_fingers = _resolve_gripper_finger_geom_ids(cached_env)
                    cached_pads = resolve_libero_pad_geom_ids(cached_env)
                    cached_bddl = bddl_abs
                env = cached_env
                assert cached_fingers is not None and cached_pads is not None
                left_gids, right_gids = cached_fingers
                pad_gids = cached_pads

                obs = _reset_libero_episode(
                    env,
                    seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
                    init_state=init_states[int(case["init_idx"])],
                    robot_uid=robot_uid,
                    camera_view=camera_view,
                    settle_steps=10,
                    skip_intermediate_renders=True,
                )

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
                target_gids = _resolve_object_geom_ids(env, target_name)
                init_t_z = float(_get_libero_body_pos(env, target_name)[2])
                init_d_z = {
                    n: float(_get_libero_body_pos(env, n)[2]) for n in distractor_names
                }
                tracker = LiftHoldTracker(
                    initial_target_z=init_t_z,
                    initial_distractor_z=init_d_z,
                    control_freq_hz=20.0,
                )

                step = 0
                gen_idx = 0
                while step < max_steps:
                    p_cur = obs["robot0_eef_pos"].astype(np.float64)
                    r_cur = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    q_cur = obs["robot0_joint_pos"].astype(np.float64)
                    gw_cur = get_libero_gripper_width_m(
                        env, obs, robot_uid=robot_uid, pad_geom_ids=pad_gids
                    )
                    ext_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                    wri_rgb_true = np.ascontiguousarray(
                        obs["robot0_eye_in_hand_image"][::-1]
                    )
                    cam_info = _get_libero_camera_info(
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
                        camera_info=cam_info,
                        ee_pose_base=_get_libero_ee_pose_base(env, p_cur, r_cur),
                    )
                    conn.send(
                        {
                            "status": "obs",
                            "obs": p_obs,
                            "case_id": case["case_id"],
                            "gen": gen_idx,
                        }
                    )
                    reply = conn.recv()
                    if reply["cmd"] == "shutdown":
                        return
                    raw_chunk = reply["action_chunk"]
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
                        need_rgb = (k == rem_steps - 1) or (
                            capture_frames and ((step + 1) % 2 == 0)
                        )
                        _set_camera_rendering(env, need_rgb)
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
                        d_now = {
                            n: _get_libero_body_pos(env, n) for n in distractor_names
                        }
                        in_contact = _check_libero_gripper_contact(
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
                            target_in_contact=in_contact,
                        ):
                            break
                    if tracker.strict_success:
                        break
            except Exception as exc:
                err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
                if cached_env is not None:
                    try:
                        cached_env.close()
                    except Exception:
                        pass
                    cached_env = None
                    cached_bddl = None
                    cached_fingers = None
                    cached_pads = None

            if tracker is None:
                tracker = LiftHoldTracker(
                    initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
                )
            rec = {
                "meta": {
                    "case_id": case["case_id"],
                    "suite": case["suite"],
                    "prompt": case["prompt"],
                    "target_object": target_name,
                    "camera_view": camera_view,
                    "robot_uid": robot_uid,
                    "state_bounds": bounds_info,
                },
                "metrics": dataclasses.asdict(
                    tracker.finalize(sim_or_policy_error=err_msg)
                ),
            }
            conn.send({"status": "done", "record": rec, "frames": frames})
    finally:
        if cached_env is not None:
            try:
                cached_env.close()
            except Exception:
                pass
        conn.close()


def run_vectorized_eval(
    *,
    env_name: Literal["maniskill3", "libero"],
    cases: list[dict[str, Any]],
    policy: Any,
    state_mode: StateMode,
    camera_view: CameraView,
    robot_uid: RobotUid | LiberoRobotUid | None = None,
    eval_seed: int,
    num_envs: int,
    pipeline_waves: int,
    max_videos: int,
    on_case_done: Any,
) -> list[dict[str, Any]]:
    """Run ``cases`` across parallel ``spawn`` env workers with 2-wave GPU/CPU pipelining."""
    if not cases:
        return []

    n_slots = min(max(1, num_envs), len(cases))
    effective_waves = 2 if (pipeline_waves >= 2 and n_slots >= 2) else 1
    if effective_waves == 2:
        half = n_slots // 2
        wave_slots = [list(range(0, half)), list(range(half, n_slots))]
    else:
        wave_slots = [list(range(n_slots))]

    # Per-slot queues: sort LIBERO cases by bddl_rel and assign contiguous balanced slices
    # so EVERY worker is utilized AND reuses its cached OffScreenRenderEnv across inits.
    ordered_cases = (
        sorted(cases, key=lambda c: (str(c["bddl_rel"]), int(c["init_idx"])))
        if env_name == "libero"
        else list(cases)
    )
    slot_queues: list[list[dict[str, Any]]] = []
    q_base, q_rem = divmod(len(ordered_cases), n_slots)
    cur = 0
    for s_idx in range(n_slots):
        sz = q_base + (1 if s_idx < q_rem else 0)
        slot_queues.append(ordered_cases[cur : cur + sz])
        cur += sz

    # Mark first max_videos cases for frame capture so video capture doesn't slow down the rest.
    video_ids = {c["case_id"] for c in cases[:max_videos]}

    ctx = mp.get_context("spawn")
    conns: list[Any] = []
    procs: list[Any] = []
    eff_robot_uid: RobotUid | LiberoRobotUid = (
        (DEFAULT_ROBOT_UID if env_name == "maniskill3" else LIBERO_PANDA_UID)
        if robot_uid is None
        else robot_uid
    )
    max_steps = 300 if env_name == "maniskill3" else 400
    for _ in range(n_slots):
        parent_c, child_c = ctx.Pipe()
        if env_name == "maniskill3":
            proc = ctx.Process(
                target=_maniskill_worker_main,
                args=(child_c, camera_view, eff_robot_uid, state_mode, max_steps),
                daemon=True,
            )
        else:
            proc = ctx.Process(
                target=_libero_worker_main,
                args=(child_c, camera_view, eff_robot_uid, state_mode, max_steps),
                daemon=True,
            )
        proc.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(proc)

    completed: list[dict[str, Any]] = []
    wave_active: list[set[int]] = [set() for _ in wave_slots]

    def _dispatch(slot: int, w_idx: int) -> None:
        if slot_queues[slot]:
            case = slot_queues[slot].pop(0)
            conns[slot].send(
                {
                    "cmd": "start_case",
                    "case": case,
                    "capture_frames": case["case_id"] in video_ids,
                }
            )
            wave_active[w_idx].add(slot)

    def _collect_wave(
        w_idx: int,
    ) -> tuple[list[int], list[dict[str, Any]], list[str], list[int]]:
        obs_slots: list[int] = []
        obs_list: list[dict[str, Any]] = []
        case_ids: list[str] = []
        generations: list[int] = []
        for slot in sorted(wave_active[w_idx]):
            reply = conns[slot].recv()
            if reply["status"] == "obs":
                obs_slots.append(slot)
                obs_list.append(reply["obs"])
                case_ids.append(str(reply["case_id"]))
                generations.append(int(reply["gen"]))
            elif reply["status"] == "done":
                rec = reply["record"]
                completed.append(rec)
                on_case_done(rec, reply["frames"], len(completed), len(cases))
                wave_active[w_idx].remove(slot)
                _dispatch(slot, w_idx)
        return obs_slots, obs_list, case_ids, generations

    try:
        for w_idx, slots in enumerate(wave_slots):
            for slot in slots:
                _dispatch(slot, w_idx)

        if effective_waves == 1:
            while wave_active[0]:
                o_slots, o_list, c_ids, gens = _collect_wave(0)
                if o_slots:
                    chunks = policy.predict_batch(
                        o_list, c_ids, gens, eval_seed=eval_seed
                    )
                    for i, slot in enumerate(o_slots):
                        conns[slot].send(
                            {"cmd": "step_chunk", "action_chunk": chunks[i]}
                        )
        else:
            with ThreadPoolExecutor(max_workers=1) as pipe_exec:
                pending: tuple[int, Future[Any]] | None = None
                if wave_active[0]:
                    pending = (0, pipe_exec.submit(_collect_wave, 0))
                elif wave_active[1]:
                    pending = (1, pipe_exec.submit(_collect_wave, 1))
                while pending is not None:
                    w, fut = pending
                    pending = None
                    o_slots, o_list, c_ids, gens = fut.result()
                    other = 1 - w
                    if o_slots:
                        if wave_active[other]:
                            pending = (other, pipe_exec.submit(_collect_wave, other))
                        chunks = policy.predict_batch(
                            o_list, c_ids, gens, eval_seed=eval_seed
                        )
                        for i, slot in enumerate(o_slots):
                            conns[slot].send(
                                {"cmd": "step_chunk", "action_chunk": chunks[i]}
                            )
                        if pending is None and wave_active[w]:
                            pending = (w, pipe_exec.submit(_collect_wave, w))
                    else:
                        if wave_active[other]:
                            pending = (other, pipe_exec.submit(_collect_wave, other))
                        elif wave_active[w]:
                            pending = (w, pipe_exec.submit(_collect_wave, w))
    finally:
        for conn in conns:
            try:
                conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        deadline = time.monotonic() + 10.0
        for p in procs:
            p.join(timeout=max(0.05, deadline - time.monotonic()))
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)

    # Restore deterministic panel order regardless of worker completion order.
    order = {c["case_id"]: i for i, c in enumerate(cases)}
    completed.sort(key=lambda r: order[r["meta"]["case_id"]])
    return completed
