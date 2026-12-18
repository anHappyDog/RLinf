#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop evaluator for held-out non-pick cross-simulator suites."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import contract  # noqa: E402
from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev  # noqa: E402
from evaluations.cross_sim import eval_three_module_closed_loop as e3m  # noqa: E402
from evaluations.cross_sim import libero_env as le  # noqa: E402
from evaluations.cross_sim import libero_robotiq_gripper as lrg  # noqa: E402
from evaluations.cross_sim import maniskill_env as ms  # noqa: E402
from evaluations.cross_sim import scripted_point_baseline as spb  # noqa: E402
from rlinf.models.embodiment.rope3d_vla import resolve_primitive_id  # noqa: E402

DEFAULT_LIBERO_GOAL_TASK_IDS: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9)
DEFAULT_MS3_ROBOT_UID = "fr3_robotiq_2f85_wristcam"
_LAT_KEYS = ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
_SUITES = ("ms3_stack_cube", "ms3_push_cube", "libero_goal")
_GMODES = ("anchor_point", "oracle_role", "live_vlm_s", "shuffled_s")
_ASRCS = ("oracle_t0", "vllm_point", "none", "t0_static_mask", "per_step_mask")
MS3_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "ms3_stack_cube": {
        "env_id": "StackCube-v1",
        "primitive": "stack",
        "prompt": "Stack the red cube onto the green cube.",
        "target_attr": "cubeA",
        "dest_attr": "cubeB",
        "default_max_steps": 460,
    },
    "ms3_push_cube": {
        "env_id": "PushCube-v1",
        "primitive": "push",
        "prompt": "Push the blue cube to the red and white target.",
        "target_attr": "obj",
        "dest_attr": "goal_region",
        "default_max_steps": 380,
    },
}


def parse_task_ids(raw: str) -> list[int]:
    """Parse comma-separated unique integer LIBERO task IDs."""
    ids = list(dict.fromkeys(int(t.strip()) for t in str(raw).split(",") if t.strip()))
    if not ids:
        raise ValueError(f"Expected at least one task ID, got {raw!r}")
    return ids


def build_maniskill_sensor_configs(camera_view: str) -> dict[str, dict[str, Any]]:
    """Build ManiSkill3 sensor configs for ``native`` or ``d18_aligned``."""
    base: dict[str, Any] = {"width": 640, "height": 360}
    if camera_view == "d18_aligned":
        from mani_skill.utils import sapien_utils

        eye = list(ms.D18_ALIGNED_CAM_EYE)
        tgt = list(ms.D18_ALIGNED_CAM_TARGET)
        base["pose"] = sapien_utils.look_at(eye=eye, target=tgt)
        base["fov"] = ms.D18_ALIGNED_CAM_FOVY_RAD
    elif camera_view != "native":
        raise ValueError(f"Unsupported ManiSkill camera_view: {camera_view!r}")
    return {"base_camera": base, "hand_camera": {"width": 640, "height": 360}}


def classify_libero_goal_primitive(
    task_name: str, goal_state: list[Any], language: str = ""
) -> str:
    """Route a LIBERO-Goal task to ``open``, ``push``, or ``place``."""
    ln = str(task_name).strip().lower()
    ll = str(language).strip().lower()
    pred = str(goal_state[0][0]).strip().lower() if goal_state and goal_state[0] else ""
    if pred == "open" or ln.startswith("open_"):
        return "open"
    return "push" if ("push" in ln or "push" in ll) else "place"


def resolve_libero_drawer_handle_geoms(
    sim: Any,
    *,
    body_name: str = "wooden_cabinet_1_cabinet_middle",
    preferred_geom: str = "wooden_cabinet_1_g28",
) -> set[int]:
    """Resolve the middle-drawer handle geom ID on ``body_name`` with fallback."""
    m = sim.model
    bid = int(m.body_name2id(body_name))
    try:
        gid = int(m.geom_name2id(preferred_geom))
        if int(m.geom_bodyid[gid]) == bid:
            return {gid}
    except ValueError:
        pass
    geoms = [g for g in range(int(m.ngeom)) if int(m.geom_bodyid[g]) == bid]
    if not geoms:
        raise RuntimeError(f"Resolved 0 geoms on LIBERO body {body_name!r}")
    pool = [g for g in geoms if int(m.geom_group[g]) == 1] or geoms
    return {int(min(pool, key=lambda g: float(m.geom_rbound[g])))}


def resolve_libero_goal_anchors(
    env: Any, primitive: str, base_pos: np.ndarray, base_rot: np.ndarray
) -> tuple[set[int], set[int] | None, np.ndarray | None]:
    """Resolve ``(target_gids, dest_gids, dest_pos_base)`` for a LIBERO-Goal task."""
    if primitive == "open":
        return resolve_libero_drawer_handle_geoms(env.env.sim), None, None
    gs = env.env.parsed_problem.get("goal_state", [])
    if not gs or len(gs[0]) < 3:
        raise ValueError(f"Expected 3-tuple goal_state for {primitive!r}, got {gs!r}")
    tgids = le._resolve_object_geom_ids(env, str(gs[0][1]))
    dname = str(gs[0][2])
    if dname in env.env.objects_dict:
        return tgids, le._resolve_object_geom_ids(env, dname), None
    if dname in env.env.object_states_dict:
        raw_p = env.env.object_states_dict[dname].get_geom_state()["pos"]
        p_w = np.asarray(raw_p, dtype=np.float64).reshape(3)
        return tgids, None, base_rot.T @ (p_w - base_pos)
    raise RuntimeError(f"Unresolved LIBERO-Goal destination {dname!r}")


class HeldOutRoPE3DAgent(ev.RoPE3DClosedLoopAgent):
    """``RoPE3DClosedLoopAgent`` with per-episode primitive and 3D site dest."""

    _active_primitive: str | None = None
    _active_dest_pos_base: np.ndarray | None = None

    def set_episode_context(self, primitive: str, dest_pos_base=None) -> None:
        """Bind active primitive label and optional base-frame 3D site destination."""
        self._active_primitive = str(primitive)
        self._active_dest_pos_base = (
            None
            if dest_pos_base is None
            else np.asarray(dest_pos_base, dtype=np.float32).reshape(3).copy()
        )

    def _infer_primitive_id(self, prompt: str) -> int:
        if self._active_primitive is not None:
            return resolve_primitive_id(self._active_primitive, prompt=prompt)
        return super()._infer_primitive_id(prompt)

    def _resolve_episode_anchors(self, ext_f, wrist_f, depths, prompt, need_dest, rng):
        ap, av, pools, v_ms, vlm_errs = super()._resolve_episode_anchors(
            ext_f, wrist_f, depths, prompt, need_dest, rng
        )
        dst = self._active_dest_pos_base
        if not need_dest or dst is None:
            return ap, av, pools, v_ms, vlm_errs
        src = str(self.args.anchor_source)
        kpr = int(self.model.config.points_per_role)
        nr = int(self.model.config.num_anchors)
        if src == "oracle_t0" and nr >= 2 and not bool(av[kpr : 2 * kpr].any()):
            pts = np.repeat(dst[None, :], kpr, axis=0)
            n_mm = float(getattr(self.args, "anchor_noise_mm", 0.0))
            if n_mm > 0.0:
                pts = pts + rng.normal(0.0, n_mm / 1000.0, pts.shape).astype(np.float32)
            ap[kpr : 2 * kpr] = torch.from_numpy(pts).to(self.dev)
            av[kpr : 2 * kpr] = True
        elif src == "t0_static_mask" and len(pools) > 1 and pools[1] is None:
            pools[1] = torch.from_numpy(dst[None, :]).to(self.dev)
        return ap, av, pools, v_ms, vlm_errs


class HeldOutScriptedAgent(spb.ScriptedPointAgent):
    """``ScriptedPointAgent`` with per-episode primitive routing and 3D site dest."""

    _active_dest_pos_base: np.ndarray | None = None

    def set_episode_context(self, primitive: str, dest_pos_base=None) -> None:
        """Route scripted skill from ``primitive`` and bind optional 3D site dest."""
        self.args.env = "heldout"
        self.args.task_suite = str(primitive)
        self._active_dest_pos_base = (
            None
            if dest_pos_base is None
            else np.asarray(dest_pos_base, dtype=np.float64).reshape(3).copy()
        )

    def _resolve_t0_anchors(self, ext_f, wrist_f, depths, prompt, need_dest, rng):
        a0, a1, v_ms = super()._resolve_t0_anchors(
            ext_f, wrist_f, depths, prompt, need_dest, rng
        )
        dst = self._active_dest_pos_base
        if need_dest and a1 is None and dst is not None:
            if str(self.args.anchor_source) == "oracle_t0":
                a1 = dst.copy()
                if (n_mm := float(self.args.anchor_noise_mm)) > 0.0:
                    a1 = a1 + rng.normal(0.0, n_mm / 1000.0, size=(3,))
        return a0, a1, v_ms


def _finalize(meta: dict[str, Any], ok: bool, steps: int, t0: float, err, lats) -> dict:
    bk = "error" if err else ("success" if ok else "timeout")
    rec = {
        **meta,
        "success": ok,
        "failure_bucket": bk,
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 2),
        "error": err,
        "latency": {k: ev._lat_stats(v) for k, v in lats.items()},
    }
    print(
        f"[{meta['case_id']} {meta['primitive']}] ok={ok} steps={steps} "
        f"wall={rec['wall_s']}s err={err}",
        flush=True,
    )
    return rec


def _run_ms3_episodes(
    agent, suite: str, n_eps: int, args: argparse.Namespace
) -> list[dict[str, Any]]:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.structs.types import SimConfig

    sp = MS3_SUITE_SPECS[suite]
    ruid = args.robot_uid or DEFAULT_MS3_ROBOT_UID
    max_gw = 0.080 if ("panda" in ruid and "robotiq" not in ruid) else 0.086
    msteps = int(args.max_steps or sp["default_max_steps"])
    need_d = args.depth_source == "gt"
    cm = e3m._capture_maniskill_multimodal
    episodes: list[dict[str, Any]] = []
    if n_eps <= 0:
        return episodes

    ms._ensure_robot_registered(ruid)
    scfg = build_maniskill_sensor_configs(args.camera_view)
    env = gym.make(
        sp["env_id"],
        obs_mode="rgb+depth+segmentation",
        control_mode="pd_ee_pose",
        robot_uids=ruid,
        reward_mode="none",
        render_mode="rgb_array",
        max_episode_steps=None,
        sim_backend="cpu",
        sensor_configs=scfg,
        sim_config=SimConfig(control_freq=15, sim_freq=120),
    )
    try:
        ms._assert_ms_controller_contract(env)
        eu = env.unwrapped
        q_init = torch.tensor(
            ms._reset_qpos_for_robot(ruid), dtype=torch.float32, device=eu.device
        )[None]
        rot180 = ms._wrist_rotate_180_for_env(env)
        for ep_idx in range(n_eps):
            seed = int(args.seed) + ep_idx
            t0, ok, steps, err = time.perf_counter(), False, 0, None
            lats: dict[str, list[float]] = {k: [] for k in _LAT_KEYS}
            try:
                env.reset(seed=seed)
                eu.agent.reset(q_init)
                obs = ms.settle_maniskill_env(env, settle_steps=10)
                tseg = int(getattr(eu, sp["target_attr"]).per_scene_id[0].item())
                dseg = int(getattr(eu, sp["dest_attr"]).per_scene_id[0].item())
                rsegs = {int(lk.per_scene_id[0].item()) for lk in eu.agent.robot.links}
                _, _, _, _, rpw, rrw = ms._get_ms_state(env)
                agent.set_episode_context(sp["primitive"], dest_pos_base=None)
                ckw = {
                    "rotate_wrist_180": rot180,
                    "need_depth": need_d,
                    "dest_seg_id": dseg,
                }

                def _cap():
                    a = cm(env, obs, "base_camera", tseg, rsegs, rpw, rrw, **ckw)
                    b = cm(env, obs, "hand_camera", tseg, rsegs, rpw, rrw, **ckw)
                    return a, b

                def _ee():
                    st = ms._get_ms_state(env)
                    return rrw.T @ (st[0] - rpw), contract.panda_rot_to_d18_rot(
                        rrw.T @ st[1]
                    )

                def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                    nonlocal obs, ok, steps
                    cp, cr, qc, _, rpn, rrn = ms._get_ms_state(env)
                    h = int(raw.shape[0])
                    dec = contract.decode_d18_ee_local_for_panda(
                        raw,
                        anchor_panda_pos=cp,
                        anchor_panda_rot=cr,
                        anchor_qpos=qc,
                        expected_horizon=h,
                    )
                    ps, rs, gs = (
                        dec.target_positions,
                        dec.target_rotations,
                        dec.gripper_closedness,
                    )
                    assert ps is not None and rs is not None
                    he = max(1, min(eh, h))
                    for k in range(he):
                        act = ms._world_pose_to_ms_action(
                            ps[k], rs[k], float(gs[k]), rpn, rrn
                        )
                        obs, _, _, _, _ = env.step(act)
                        steps += 1
                        if bool(eu.evaluate()["success"].item()):
                            ok = True
                            return k + 1, True
                    return he, False

                gw_fn = lambda: float(ms._get_ms_state(env)[3])  # noqa: E731
                lats = ev._rollout_loop(
                    agent, sp["prompt"], msteps, max_gw, _cap, _ee, gw_fn, _exec, seed
                )
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}:{exc}"
            meta = {
                "case_id": f"{suite}_{ep_idx:03d}_s{seed}",
                "suite": suite,
                "task_id": sp["env_id"],
                "task_name": sp["env_id"],
                "primitive": sp["primitive"],
                "prompt": sp["prompt"],
            }
            episodes.append(_finalize(meta, ok, steps, t0, err, lats))
    finally:
        env.close()
        gc.collect()
    return episodes


def _run_libero_goal_episodes(agent, task_ids: list[int], args) -> list[dict[str, Any]]:
    le._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    ruid = args.robot_uid or lrg.LIBERO_ROBOTIQ_UID
    rot180 = le._wrist_rotate_180_for_libero(args.camera_view)
    max_gw = le._max_open_width_for_libero(ruid)
    cont_g = ruid == lrg.LIBERO_ROBOTIQ_UID
    need_d = args.depth_source == "gt"
    msteps = int(args.max_steps or 460)
    b = benchmark.get_benchmark_dict()["libero_goal"]()
    episodes: list[dict[str, Any]] = []
    cl = e3m._capture_libero_multimodal
    for tid in task_ids:
        if args.limit is not None and len(episodes) >= args.limit:
            break
        task = b.get_task(tid)
        inits = b.get_task_init_states(tid)
        bddl = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        prompt = str(task.language).strip()
        prompt = f"{prompt}." if prompt and not prompt.endswith(".") else prompt
        env = le._make_libero_env(
            bddl, robot_uid=ruid, camera_heights=360, camera_widths=640
        )
        try:
            gs = env.env.parsed_problem.get("goal_state", [])
            prim = classify_libero_goal_primitive(task.name, gs, task.language)
            pads = lrg.resolve_libero_pad_geom_ids(env)
            rob_g = e3m.sop._resolve_libero_robot_geom_ids(env)
            for idx in range(min(int(args.inits_per_task), len(inits))):
                if args.limit is not None and len(episodes) >= args.limit:
                    break
                t0, ok, steps, err = time.perf_counter(), False, 0, None
                lats: dict[str, list[float]] = {k: [] for k in _LAT_KEYS}
                sd = int(args.seed) + tid * 100 + idx
                try:
                    obs = le._reset_libero_episode(
                        env,
                        seed=sd,
                        init_state=inits[idx],
                        robot_uid=ruid,
                        camera_view=args.camera_view,
                        settle_steps=10,
                    )
                    sim = env.env.sim
                    bid = sim.model.body_name2id("robot0_base")
                    bp = sim.data.body_xpos[bid].astype(np.float64).copy()
                    br = sim.data.body_xmat[bid].reshape(3, 3).astype(np.float64).copy()
                    tgids, dgids, dest_base = resolve_libero_goal_anchors(
                        env, prim, bp, br
                    )
                    agent.set_episode_context(prim, dest_pos_base=dest_base)
                    ckw = {
                        "rotate_wrist_180": rot180,
                        "need_depth": need_d,
                        "dest_gids": dgids,
                    }

                    def _cap():
                        return cl(env, "agentview", tgids, rob_g, **ckw), cl(
                            env, "robot0_eye_in_hand", tgids, rob_g, **ckw
                        )

                    def _ee():
                        p = br.T @ (obs["robot0_eef_pos"].astype(np.float64) - bp)
                        r = (
                            br.T
                            @ Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                        )
                        return p, contract.panda_rot_to_d18_rot(r)

                    def _gw() -> float:
                        return float(
                            lrg.get_libero_gripper_width_m(
                                env, obs, robot_uid=ruid, pad_geom_ids=pads
                            )
                        )

                    def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                        nonlocal obs, ok, steps
                        cp = obs["robot0_eef_pos"].astype(np.float64)
                        cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                        qc = obs["robot0_joint_pos"].astype(np.float64)
                        h = int(raw.shape[0])
                        dec = contract.decode_d18_ee_local_for_panda(
                            raw,
                            anchor_panda_pos=cp,
                            anchor_panda_rot=cr,
                            anchor_qpos=qc,
                            expected_horizon=h,
                        )
                        ps, rs, gs_a = (
                            dec.target_positions,
                            dec.target_rotations,
                            dec.gripper_closedness,
                        )
                        assert ps is not None and rs is not None
                        hs = max(1, min(eh, h))
                        n20 = max(1, int(round(hs * 20.0 / 15.0)))
                        gc0 = float(np.clip(1.0 - _gw() / max_gw, 0.0, 1.0))
                        p20, r20, g20 = le._resample_chunk_for_20hz(
                            cp, cr, gc0, ps[:hs], rs[:hs], gs_a[:hs], n_out=n20
                        )
                        for k in range(n20):
                            ep = obs["robot0_eef_pos"].astype(np.float64)
                            er = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                            act = le._osc_pose_feedback_action(
                                ep,
                                er,
                                p20[k],
                                r20[k],
                                float(g20[k]),
                                continuous_gripper=cont_g,
                            )
                            obs, _, _, _ = env.step(act)
                            steps += 1
                            if bool(env.check_success()):
                                ok = True
                                return k + 1, True
                        return n20, False

                    lats = ev._rollout_loop(
                        agent, prompt, msteps, max_gw, _cap, _ee, _gw, _exec, sd
                    )
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}:{exc}"
                meta = {
                    "case_id": f"libero_goal_t{tid:02d}_i{idx:02d}",
                    "suite": "libero_goal",
                    "task_id": tid,
                    "task_name": str(task.name),
                    "primitive": prim,
                    "prompt": prompt,
                }
                episodes.append(_finalize(meta, ok, steps, t0, err, lats))
        finally:
            env.close()
    return episodes


def _group_stats(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n, ok = len(eps), sum(1 for e in eps if e["success"])
    ci = contract.wilson_ci(ok, n)
    return {
        "n_episodes": n,
        "success_count": ok,
        "strict_success_rate": round(ok / max(n, 1), 4),
        "success_rate_pct": round(100.0 * ok / max(n, 1), 2),
        "wilson_ci95": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
    }


def summarize_report(
    args: argparse.Namespace, episodes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build strict JSON summary with per-primitive and per-task breakdowns."""
    by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_p[str(ep["primitive"])].append(ep)
        by_t[str(ep["task_name"])].append(ep)
    lat = {
        k: [
            e["latency"][k]["mean_ms"]
            for e in episodes
            if e["latency"][k]["mean_ms"] is not None
        ]
        for k in _LAT_KEYS
    }
    uid = args.robot_uid or (
        lrg.LIBERO_ROBOTIQ_UID if args.suite == "libero_goal" else DEFAULT_MS3_ROBOT_UID
    )
    return {
        "suite": args.suite,
        "baseline_mode": args.baseline_mode,
        "camera_view": args.camera_view,
        "robot_uid": uid,
        "grounding_mode": args.grounding_mode
        if args.baseline_mode == "policy"
        else None,
        "anchor_source": args.anchor_source,
        "depth_source": args.depth_source,
        **_group_stats(episodes),
        "by_primitive": {p: _group_stats(v) for p, v in sorted(by_p.items())},
        "by_task": {
            t: {"primitive": v[0]["primitive"], **_group_stats(v)}
            for t, v in sorted(by_t.items())
        },
        "failure_breakdown": dict(Counter(e["failure_bucket"] for e in episodes)),
        "latency_ms": {k: ev._lat_stats(v) for k, v in lat.items()},
        "episodes": episodes,
    }


def build_agent(args: argparse.Namespace) -> HeldOutRoPE3DAgent | HeldOutScriptedAgent:
    """Instantiate the selected closed-loop policy or scripted baseline agent."""
    if args.baseline_mode == "vlm_point_scripted":
        return HeldOutScriptedAgent(args)
    if args.ckpt is None:
        raise ValueError("--ckpt is required for --baseline-mode policy")
    return HeldOutRoPE3DAgent(args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for held-out non-pick cross-simulator evaluation."""
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.add_argument
    a("--suite", choices=_SUITES, required=True)
    a("--baseline-mode", choices=("policy", "vlm_point_scripted"), default="policy")
    a("--camera-view", choices=("native", "d18_aligned"), default="d18_aligned")
    a("--grounding-mode", choices=_GMODES, default="anchor_point")
    a("--anchor-source", choices=_ASRCS, default="oracle_t0")
    a("--depth-source", choices=("gt", "frustum_head"), default="gt")
    a("--prev-delta-mode", choices=("measured", "zero", "pred"), default="measured")
    a("--precision", choices=("bf16", "fp32"), default="bf16")
    a("--out-json", type=Path, required=True)
    a("--robot-uid", default=None)
    a("--ckpt", type=Path, default=None)
    a("--anchor-noise-mm", type=float, default=0.0)
    a("--vlm-url", type=str, default=None)
    a("--vlm-model", type=str, default="Qwen3.8-27B")
    a("--depth-ckpt", type=Path, default=None)
    a("--dinov2-model-path", type=Path, default=None)
    a("--local-radius-m", type=float, default=0.0)
    a("--exec-horizon", type=int, default=4)
    a("--ode-steps", type=int, default=10)
    a("--max-steps", type=int, default=0)
    a("--task-ids", type=str, default=",".join(map(str, DEFAULT_LIBERO_GOAL_TASK_IDS)))
    a("--inits-per-task", type=int, default=5)
    a("--limit", type=int, default=None)
    a("--seed", type=int, default=42)
    a("--device", default=None)
    a("--mask-non-overlap", action="store_true")
    a("--drop-ext", action="store_true")
    ap.set_defaults(
        vlm_model_path=None,
        text_embed_vlm_path=None,
        vlm_head_profile=None,
        shuffle_source="oracle_role",
        echo_prefill=False,
        vlm_refresh_every=4,
        warp_cached_vlm_s=False,
        max_text_tokens=32,
        max_step_m=0.025,
        libero_eval_mode="e2e",
        counterfactual_swap=False,
    )
    args = ap.parse_args(argv)
    args.env = "libero" if args.suite == "libero_goal" else "maniskill3"
    args.task_suite = args.suite
    return args


def main(argv: list[str] | None = None) -> None:
    """Run held-out non-pick cross-simulator evaluation and write JSON report."""
    args = parse_args(argv)
    for attr in ("ckpt", "out_json", "depth_ckpt", "dinov2_model_path"):
        if (val := getattr(args, attr, None)) is not None:
            setattr(args, attr, Path(val).expanduser().resolve())
    agent = build_agent(args)
    if args.suite == "libero_goal":
        episodes = _run_libero_goal_episodes(agent, parse_task_ids(args.task_ids), args)
    else:
        n_eps = 20 if args.limit is None else int(args.limit)
        episodes = _run_ms3_episodes(agent, args.suite, n_eps, args)
    report = summarize_report(args, episodes)
    e3m.save_strict_json(args.out_json, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
