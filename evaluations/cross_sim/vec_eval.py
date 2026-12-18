# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Vectorized 2-wave pipelined SubprocVecEnv runner for high-throughput cross-sim evaluation."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import connection as mp_connection
from pathlib import Path
from typing import Any, Literal

import imageio.v2 as imageio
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
            try:
                env.close()
            except Exception:
                pass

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


def _save_video_in_worker(
    frames: list[np.ndarray],
    video_out_dir: str | Path | None,
    rec: dict[str, Any],
    video_fps: float,
) -> str | None:
    """Encode captured frames directly inside the worker process to avoid Pipe pickling."""
    if not frames or video_out_dir is None:
        return None
    m = rec["metrics"]
    cid = rec["meta"]["case_id"]
    fname = (
        f"ok_{cid}.mp4"
        if m["strict_success"]
        else f"fail_{m['failure_bucket']}_{cid}.mp4"
    )
    out_path = Path(video_out_dir) / fname
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_path), frames, fps=float(video_fps))
        return str(out_path)
    except Exception as exc:
        print(f"[warn] worker video save failed for {cid}: {exc}", flush=True)
        return None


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
                video_out_dir = msg.get("video_out_dir")
                video_fps = float(msg.get("video_fps") or 7.5)
                video_path = _save_video_in_worker(
                    frames, video_out_dir, rec, video_fps
                )
                conn.send(
                    {
                        "status": "done",
                        "record": rec,
                        "frames": [] if video_out_dir is not None else frames,
                        "video_path": video_path,
                    }
                )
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

    from evaluations.cross_sim.libero_env import _set_camera_rendering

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
                        hard_reset=False,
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
            video_out_dir = msg.get("video_out_dir")
            video_fps = float(msg.get("video_fps") or 10.0)
            video_path = _save_video_in_worker(frames, video_out_dir, rec, video_fps)
            conn.send(
                {
                    "status": "done",
                    "record": rec,
                    "frames": [] if video_out_dir is not None else frames,
                    "video_path": video_path,
                }
            )
    finally:
        if cached_env is not None:
            try:
                cached_env.close()
            except Exception:
                pass
        conn.close()


class _WorkStealingQueue:
    """Thread-safe dynamic work-stealing queue with BDDL affinity for LIBERO."""

    def __init__(
        self,
        cases: list[dict[str, Any]],
        *,
        group_key: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._group_key = group_key
        self._slot_affinity: dict[int, str] = {}
        self._fifo: deque[dict[str, Any]] = deque()
        self._groups: dict[str, deque[dict[str, Any]]] = {}
        if group_key is None:
            self._fifo = deque(cases)
        else:
            sorted_cases = sorted(
                cases,
                key=lambda c: (str(c[group_key]), int(c.get("init_idx", 0))),
            )
            for c in sorted_cases:
                k = str(c[group_key])
                self._groups.setdefault(k, deque()).append(c)

    def remaining_count(self) -> int:
        with self._lock:
            if self._group_key is None:
                return len(self._fifo)
            return sum(len(q) for q in self._groups.values())

    def pop_for_slot(self, slot: int) -> dict[str, Any] | None:
        with self._lock:
            if self._group_key is None:
                return self._fifo.popleft() if self._fifo else None
            # 1. Keep affinity to the slot's current BDDL group (zero env reload).
            cur = self._slot_affinity.get(slot)
            if cur is not None:
                q = self._groups.get(cur)
                if q:
                    return q.popleft()
                self._groups.pop(cur, None)
                self._slot_affinity.pop(slot, None)

            non_empty = {k: q for k, q in self._groups.items() if q}
            self._groups = non_empty
            if not non_empty:
                return None

            # 2. Prefer an unowned BDDL group (largest remaining first).
            owned = set(self._slot_affinity.values())
            unowned = [k for k in non_empty if k not in owned]
            if unowned:
                chosen = max(unowned, key=lambda k: (len(non_empty[k]), k))
            else:
                # 3. Tail work-stealing: steal from the largest remaining group.
                chosen = max(non_empty, key=lambda k: (len(non_empty[k]), k))
            self._slot_affinity[slot] = chosen
            return non_empty[chosen].popleft()


def _make_worker_error_record(
    case: dict[str, Any],
    *,
    env_name: Literal["maniskill3", "libero"],
    camera_view: CameraView,
    robot_uid: RobotUid | LiberoRobotUid,
    err_msg: str,
) -> dict[str, Any]:
    tracker = LiftHoldTracker(
        initial_target_z=0.0,
        initial_distractor_z={},
        control_freq_hz=20.0 if env_name == "libero" else 15.0,
    )
    meta: dict[str, Any] = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "prompt": case["prompt"],
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "state_bounds": {"in_bounds": False, "oob_dims": [], "state8": []},
    }
    if env_name == "libero" and "target_object" in case:
        meta["target_object"] = case["target_object"]
    return {
        "meta": meta,
        "metrics": dataclasses.asdict(tracker.finalize(sim_or_policy_error=err_msg)),
    }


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
    worker_timeout_s: float = 300.0,
    video_out_dir: Path | None = None,
    video_fps: float | None = None,
    worker_target: Any = None,
) -> list[dict[str, Any]]:
    """Run ``cases`` across parallel ``spawn`` env workers with 2-wave GPU/CPU pipelining."""
    if not cases:
        return []
    if worker_timeout_s <= 0.0:
        raise ValueError(f"Expected positive worker_timeout_s, got {worker_timeout_s}")

    n_slots = min(max(1, num_envs), len(cases))
    effective_waves = 2 if (pipeline_waves >= 2 and n_slots >= 2) else 1
    if effective_waves == 2:
        half = n_slots // 2
        wave_slots = [list(range(0, half)), list(range(half, n_slots))]
    else:
        wave_slots = [list(range(n_slots))]

    work_queue = _WorkStealingQueue(
        cases, group_key="bddl_rel" if env_name == "libero" else None
    )

    ctx = mp.get_context("spawn")
    conns: list[Any] = []
    procs: list[Any] = []
    eff_robot_uid: RobotUid | LiberoRobotUid = (
        (DEFAULT_ROBOT_UID if env_name == "maniskill3" else LIBERO_PANDA_UID)
        if robot_uid is None
        else robot_uid
    )
    max_steps = 300 if env_name == "maniskill3" else 400
    eff_video_fps = (
        float(video_fps)
        if video_fps is not None
        else (7.5 if env_name == "maniskill3" else 10.0)
    )
    target_fn = (
        worker_target
        if worker_target is not None
        else (
            _maniskill_worker_main if env_name == "maniskill3" else _libero_worker_main
        )
    )
    for _ in range(n_slots):
        parent_c, child_c = ctx.Pipe()
        proc = ctx.Process(
            target=target_fn,
            args=(child_c, camera_view, eff_robot_uid, state_mode, max_steps),
            daemon=True,
        )
        proc.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(proc)

    completed: list[dict[str, Any]] = []
    wave_active: list[set[int]] = [set() for _ in wave_slots]
    slot_case: dict[int, dict[str, Any]] = {}
    dead_slots: set[int] = set()
    vid_ok_quota = max_videos // 2
    vid_fail_quota = max_videos - vid_ok_quota
    vid_ok_saved = 0
    vid_fail_saved = 0

    def _want_video() -> bool:
        return max_videos > 0 and (
            vid_ok_saved < vid_ok_quota or vid_fail_saved < vid_fail_quota
        )

    def _reconcile_worker_video(rec: dict[str, Any], video_path: str | None) -> None:
        nonlocal vid_ok_saved, vid_fail_saved
        if not video_path:
            return
        ok = bool(rec["metrics"]["strict_success"])
        if ok and vid_ok_saved < vid_ok_quota:
            vid_ok_saved += 1
            return
        if (not ok) and vid_fail_saved < vid_fail_quota:
            vid_fail_saved += 1
            return
        try:
            Path(video_path).unlink(missing_ok=True)
        except Exception:
            pass

    state_lock = threading.Lock()
    shutting_down = threading.Event()

    def _kill_slot(slot: int, w_idx: int, reason: str) -> None:
        if shutting_down.is_set():
            return
        with state_lock:
            if shutting_down.is_set() or slot in dead_slots:
                return
            dead_slots.add(slot)
            wave_active[w_idx].discard(slot)
            active_case = slot_case.pop(slot, None)
            try:
                conns[slot].close()
            except Exception:
                pass
            if procs[slot].is_alive():
                try:
                    procs[slot].terminate()
                    procs[slot].join(timeout=2.0)
                except Exception:
                    pass
            if active_case is not None:
                rec = _make_worker_error_record(
                    active_case,
                    env_name=env_name,
                    camera_view=camera_view,
                    robot_uid=eff_robot_uid,
                    err_msg=reason,
                )
                completed.append(rec)
                on_case_done(rec, [], len(completed), len(cases))

    def _dispatch(slot: int, w_idx: int) -> None:
        if shutting_down.is_set():
            return
        with state_lock:
            if shutting_down.is_set() or slot in dead_slots:
                return
            case = work_queue.pop_for_slot(slot)
            if case is None:
                return
            slot_case[slot] = case
            want_vid = _want_video()
        try:
            conns[slot].send(
                {
                    "cmd": "start_case",
                    "case": case,
                    "capture_frames": want_vid,
                    "video_out_dir": (
                        str(video_out_dir) if video_out_dir is not None else None
                    ),
                    "video_fps": eff_video_fps,
                }
            )
            with state_lock:
                if not shutting_down.is_set() and slot not in dead_slots:
                    wave_active[w_idx].add(slot)
        except Exception as exc:
            _kill_slot(slot, w_idx, f"worker_send_error:{type(exc).__name__}:{exc}")

    def _collect_wave(
        w_idx: int,
    ) -> tuple[list[int], list[dict[str, Any]], list[str], list[int]]:
        obs_by_slot: dict[int, tuple[dict[str, Any], str, int]] = {}
        with state_lock:
            pending_slots = set(wave_active[w_idx])
        deadline = time.monotonic() + float(worker_timeout_s)

        while pending_slots and not shutting_down.is_set():
            conn_to_slot = {conns[s]: s for s in pending_slots if not conns[s].closed}
            for s in list(pending_slots):
                if conns[s].closed:
                    pending_slots.discard(s)
                    _kill_slot(s, w_idx, f"worker_crash:exitcode={procs[s].exitcode}")
            if not pending_slots or shutting_down.is_set():
                break
            rem_timeout = deadline - time.monotonic()
            if rem_timeout <= 0.0:
                ready = []
            else:
                # Poll in bounded slices so dead workers without pipe EOF are caught promptly.
                slice_t = min(rem_timeout, 1.0)
                try:
                    ready = mp_connection.wait(
                        list(conn_to_slot.keys()), timeout=slice_t
                    )
                except OSError:
                    if shutting_down.is_set():
                        break
                    ready = []
                    for s in list(pending_slots):
                        if not procs[s].is_alive() or conns[s].closed:
                            pending_slots.discard(s)
                            _kill_slot(
                                s,
                                w_idx,
                                f"worker_crash:exitcode={procs[s].exitcode}",
                            )
                    continue

            if shutting_down.is_set():
                break

            if not ready:
                # Check for any silently exited worker before declaring timeout.
                exited_any = False
                for s in list(pending_slots):
                    if shutting_down.is_set():
                        break
                    try:
                        has_data = not conns[s].closed and conns[s].poll(0.0)
                    except OSError:
                        has_data = False
                    if not procs[s].is_alive() and not has_data:
                        pending_slots.discard(s)
                        _kill_slot(
                            s,
                            w_idx,
                            f"worker_crash:exitcode={procs[s].exitcode}",
                        )
                        exited_any = True
                if exited_any or shutting_down.is_set():
                    continue
                if time.monotonic() >= deadline:
                    for s in sorted(pending_slots):
                        _kill_slot(
                            s,
                            w_idx,
                            f"worker_timeout:no_reply_after_{worker_timeout_s:.1f}s",
                        )
                    pending_slots.clear()
                continue

            for conn in ready:
                if shutting_down.is_set():
                    break
                slot = conn_to_slot[conn]
                pending_slots.discard(slot)
                try:
                    reply = conn.recv()
                except (EOFError, OSError) as exc:
                    _kill_slot(
                        slot,
                        w_idx,
                        f"worker_crash:{type(exc).__name__}:exitcode={procs[slot].exitcode}",
                    )
                    continue

                status = reply.get("status")
                if status == "obs":
                    obs_by_slot[slot] = (
                        reply["obs"],
                        str(reply["case_id"]),
                        int(reply["gen"]),
                    )
                elif status == "done":
                    rec = reply["record"]
                    with state_lock:
                        if shutting_down.is_set():
                            break
                        slot_case.pop(slot, None)
                        _reconcile_worker_video(rec, reply.get("video_path"))
                        completed.append(rec)
                        on_case_done(
                            rec, reply.get("frames", []), len(completed), len(cases)
                        )
                        wave_active[w_idx].discard(slot)
                    _dispatch(slot, w_idx)
                else:
                    _kill_slot(slot, w_idx, f"worker_protocol_error:{status!r}")

        if shutting_down.is_set():
            return [], [], [], []

        with state_lock:
            all_dead = len(dead_slots) == n_slots
        if all_dead and work_queue.remaining_count() > 0:
            raise RuntimeError(
                f"All {n_slots} worker processes failed/timed out with "
                f"{work_queue.remaining_count()} cases still queued"
            )

        ordered_slots = sorted(obs_by_slot.keys())
        return (
            ordered_slots,
            [obs_by_slot[s][0] for s in ordered_slots],
            [obs_by_slot[s][1] for s in ordered_slots],
            [obs_by_slot[s][2] for s in ordered_slots],
        )

    def _wave_has_active(w_idx: int) -> bool:
        with state_lock:
            return bool(wave_active[w_idx])

    pipe_exec: ThreadPoolExecutor | None = None
    aborting = True
    try:
        for w_idx, slots in enumerate(wave_slots):
            for slot in slots:
                _dispatch(slot, w_idx)

        if effective_waves == 1:
            while _wave_has_active(0):
                o_slots, o_list, c_ids, gens = _collect_wave(0)
                if o_slots:
                    chunks = policy.predict_batch(
                        o_list, c_ids, gens, eval_seed=eval_seed
                    )
                    for i, slot in enumerate(o_slots):
                        try:
                            conns[slot].send(
                                {"cmd": "step_chunk", "action_chunk": chunks[i]}
                            )
                        except Exception as exc:
                            _kill_slot(
                                slot,
                                0,
                                f"worker_send_error:{type(exc).__name__}:{exc}",
                            )
        else:
            pipe_exec = ThreadPoolExecutor(max_workers=1)
            pending: tuple[int, Future[Any]] | None = None
            if _wave_has_active(0):
                pending = (0, pipe_exec.submit(_collect_wave, 0))
            elif _wave_has_active(1):
                pending = (1, pipe_exec.submit(_collect_wave, 1))
            while pending is not None:
                w, fut = pending
                pending = None
                o_slots, o_list, c_ids, gens = fut.result()
                other = 1 - w
                if o_slots:
                    if _wave_has_active(other):
                        pending = (other, pipe_exec.submit(_collect_wave, other))
                    chunks = policy.predict_batch(
                        o_list, c_ids, gens, eval_seed=eval_seed
                    )
                    for i, slot in enumerate(o_slots):
                        try:
                            conns[slot].send(
                                {"cmd": "step_chunk", "action_chunk": chunks[i]}
                            )
                        except Exception as exc:
                            _kill_slot(
                                slot,
                                w,
                                f"worker_send_error:{type(exc).__name__}:{exc}",
                            )
                    if pending is None and _wave_has_active(w):
                        pending = (w, pipe_exec.submit(_collect_wave, w))
                else:
                    if _wave_has_active(other):
                        pending = (other, pipe_exec.submit(_collect_wave, other))
                    elif _wave_has_active(w):
                        pending = (w, pipe_exec.submit(_collect_wave, w))

        with state_lock:
            all_dead = len(dead_slots) == n_slots
        if all_dead and work_queue.remaining_count() > 0:
            raise RuntimeError(
                f"All {n_slots} worker processes failed/timed out with "
                f"{work_queue.remaining_count()} cases still queued"
            )
        aborting = False
    finally:
        # Signal shutdown BEFORE closing pipes/terminating procs so any in-flight
        # _collect_wave thread exits cleanly without firing late callbacks or errors.
        shutting_down.set()
        for conn in conns:
            try:
                conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        join_budget = 0.5 if aborting else 10.0
        deadline = time.monotonic() + join_budget
        for p in procs:
            p.join(timeout=max(0.05, deadline - time.monotonic()))
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        if pipe_exec is not None:
            pipe_exec.shutdown(wait=True, cancel_futures=True)

    # Restore deterministic panel order regardless of worker completion order.
    order = {c["case_id"]: i for i, c in enumerate(cases)}
    completed.sort(key=lambda r: order[r["meta"]["case_id"]])
    return completed
