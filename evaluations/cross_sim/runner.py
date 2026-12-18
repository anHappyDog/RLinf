# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unified CLI for building panels, running preflight gates, and evaluating cross-sim suites."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    EE_LOCAL_REPRESENTATION,
    StateMode,
    decode_d18_ee_local_for_panda,
    make_policy_obs,
    verify_panel_digest,
    wilson_ci,
)
from evaluations.cross_sim.libero_env import (
    LiberoCameraView,
    _ensure_libero_importable,
    _get_libero_body_pos,
    _get_libero_camera_info,
    _get_libero_ee_pose_base,
    _make_libero_env,
    _reset_libero_episode,
    _resolve_object_geom_ids,
    _wrist_rotate_180_for_libero,
    build_libero_panel,
    run_libero_episode,
    run_libero_tracking_gate,
)
from evaluations.cross_sim.libero_robotiq_gripper import (
    LIBERO_PANDA_UID,
    LIBERO_SUPPORTED_ROBOT_UIDS,
    LiberoRobotUid,
    get_libero_gripper_width_m,
    resolve_libero_pad_geom_ids,
)
from evaluations.cross_sim.maniskill_env import (
    DEFAULT_ROBOT_UID,
    SUPPORTED_ROBOT_UIDS,
    CameraView,
    RobotUid,
    _get_ms_camera_info,
    _get_ms_ee_pose_base,
    _get_ms_state,
    _make_single_episode_env,
    _wrist_rotate_180_for_env,
    build_maniskill_panel,
    run_maniskill_episode,
    run_maniskill_tracking_gate,
    settle_maniskill_env,
)
from evaluations.cross_sim.vec_eval import run_vectorized_eval
from evaluations.cross_sim.vlm_point_query import query_native_point_vllm
from evaluations.vla_sim.policy import (
    load_vla_sim_policy,
    prepare_qtarget_obs_dict,
)
from rlinf.data.datasets.openpi_official.target_cue import (
    TARGET_PROMPT,
    draw_t0_point_dot,
)

T0PointDotSource = Literal["none", "oracle_t0", "vllm_point"]
DEFAULT_VLM_MODEL = "Qwen3.8-27B"
_MANISKILL_ROBOT_BASE_WORLD = np.array([-0.615, 0.0, 0.0], dtype=np.float64)


def normalize_vlm_chat_url(vlm_url: str) -> str:
    """Normalize a vLLM base URL into an OpenAI-compatible ``/v1/chat/completions`` URL."""
    base = vlm_url.strip().rstrip("/")
    if not base:
        raise ValueError(
            "Expected non-empty --vlm-url when --t0-point-dot-source=vllm_point"
        )
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def project_base_point_to_norm_xy(
    point_base: np.ndarray,
    cam_entry: dict[str, Any],
) -> tuple[float, float] | None:
    """Project a 3D point in robot-base frame to normalized ``[0, 1]`` OpenCV image coords."""
    cam2base = np.asarray(cam_entry["cam2base_cv"], dtype=np.float64)
    p_cam = cam2base[:3, :3].T @ (
        np.asarray(point_base, dtype=np.float64).reshape(3) - cam2base[:3, 3]
    )
    z = float(p_cam[2])
    if not np.isfinite(z) or z <= 1e-4:
        return None
    fx, fy, cx, cy = (float(v) for v in cam_entry["intrinsics"])
    w, h = float(cam_entry["image_size"][0]), float(cam_entry["image_size"][1])
    if w <= 0.0 or h <= 0.0:
        return None
    u = (fx * float(p_cam[0]) / z + cx) / w
    v = (fy * float(p_cam[1]) / z + cy) / h
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))


def select_counterfactual_distractor(
    target_name: str, distractor_names: list[str]
) -> str | None:
    """Choose the counterfactual swap distractor, preferring same-category objects (e.g. bowls)."""
    candidates = [str(n) for n in distractor_names if str(n) != str(target_name)]
    if not candidates:
        return None
    stem = re.sub(r"_\d+$", "", str(target_name).lower())
    for name in candidates:
        if re.sub(r"_\d+$", "", name.lower()) == stem:
            return name
    if "bowl" in str(target_name).lower():
        for name in candidates:
            if "bowl" in name.lower():
                return name
    return candidates[0]


def _libero_object_center_world(env: Any, obj_name: str) -> np.ndarray:
    """Compute world-frame visual AABB center across ``obj_name`` MuJoCo geoms."""
    gids = sorted(_resolve_object_geom_ids(env, obj_name))
    if not gids:
        return _get_libero_body_pos(env, obj_name)
    pts = env.env.sim.data.geom_xpos[gids].astype(np.float64)
    return 0.5 * (pts.min(axis=0) + pts.max(axis=0))


def _compute_libero_t0_points(
    cases: list[dict[str, Any]],
    *,
    robot_uid: LiberoRobotUid,
    camera_view: LiberoCameraView,
) -> dict[str, dict[str, Any]]:
    """Precompute exact t=0 normalized 2D target & distractor projections for LIBERO cases."""
    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    bench_cache: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        grouped.setdefault(str(case["bddl_rel"]), []).append(case)

    rotate_wrist = _wrist_rotate_180_for_libero(camera_view)
    out: dict[str, dict[str, Any]] = {}
    for bddl_rel, group in grouped.items():
        bddl_abs = os.path.join(get_libero_path("bddl_files"), bddl_rel)
        env = _make_libero_env(
            bddl_abs, robot_uid=robot_uid, camera_heights=64, camera_widths=64
        )
        try:
            for case in group:
                suite = str(case["suite"])
                if suite not in bench_cache:
                    bench_cache[suite] = benchmark.get_benchmark_dict()[suite]()
                init_states = bench_cache[suite].get_task_init_states(
                    int(case["task_id"])
                )
                _reset_libero_episode(
                    env,
                    seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
                    init_state=init_states[int(case["init_idx"])],
                    robot_uid=robot_uid,
                    camera_view=camera_view,
                    settle_steps=10,
                    skip_intermediate_renders=True,
                )
                sim = env.env.sim
                base_bid = sim.model.body_name2id("robot0_base")
                base_pos = sim.data.body_xpos[base_bid].astype(np.float64)
                base_rot = sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64)
                cam_entry = _get_libero_camera_info(
                    env, 640, 360, rotate_wrist_180=rotate_wrist
                )["base_0_rgb"]
                target_name = str(case["target_object"])
                distractor_names = list(
                    case.get(
                        "distractor_objects",
                        [
                            n
                            for n in case.get("all_objects", [])
                            if n != target_name
                            and "basket" not in n
                            and "plate" not in n
                        ],
                    )
                )
                swap_name = select_counterfactual_distractor(
                    target_name, distractor_names
                )
                t_base = base_rot.T @ (
                    _libero_object_center_world(env, target_name) - base_pos
                )
                t_xy = project_base_point_to_norm_xy(t_base, cam_entry)
                d_xy = None
                if swap_name is not None:
                    d_base = base_rot.T @ (
                        _libero_object_center_world(env, swap_name) - base_pos
                    )
                    d_xy = project_base_point_to_norm_xy(d_base, cam_entry)
                out[str(case["case_id"])] = {
                    "target_xy": t_xy,
                    "distractor_xy": d_xy,
                    "distractor_name": swap_name,
                }
        finally:
            env.close()
    return out


def _maniskill_case_t0_points(
    case: dict[str, Any], cam_entry: dict[str, Any]
) -> dict[str, Any]:
    """Project ManiSkill3 case t=0 target & distractor centers through ``cam_entry``."""
    objs = list(case.get("objects") or [])
    if not objs:
        return {"target_xy": None, "distractor_xy": None, "distractor_name": None}

    def _obj_world(spec: dict[str, Any]) -> np.ndarray:
        xy = spec["xy"]
        if spec.get("kind") == "cube":
            z = float(spec["half_size"]) + 0.002
        else:
            z = max(0.015, float(spec.get("half_height", 0.02)) + 0.005)
        return np.array([float(xy[0]), float(xy[1]), z], dtype=np.float64)

    t_idx = int(case.get("target_idx", 0))
    t_xy = project_base_point_to_norm_xy(
        _obj_world(objs[t_idx]) - _MANISKILL_ROBOT_BASE_WORLD, cam_entry
    )
    d_xy = None
    d_name = None
    for idx, spec in enumerate(objs):
        if idx != t_idx:
            d_name = str(spec.get("name", f"obj_{idx}"))
            d_xy = project_base_point_to_norm_xy(
                _obj_world(spec) - _MANISKILL_ROBOT_BASE_WORLD, cam_entry
            )
            break
    return {"target_xy": t_xy, "distractor_xy": d_xy, "distractor_name": d_name}


class PointDotPolicyWrapper:
    """Wrap a policy to render a static t=0 1-point dot onto ``base_0_rgb`` & override prompt."""

    def __init__(
        self,
        policy: Any,
        *,
        source: Literal["oracle_t0", "vllm_point"],
        env_name: Literal["maniskill3", "libero"],
        cases_by_id: dict[str, dict[str, Any]] | None = None,
        oracle_points: dict[str, dict[str, Any]] | None = None,
        vlm_url: str | None = None,
        vlm_model: str = DEFAULT_VLM_MODEL,
        counterfactual_swap: bool = False,
        query_fn: Callable[..., Any] | None = None,
    ) -> None:
        if source not in ("oracle_t0", "vllm_point"):
            raise ValueError(f"Unsupported t0 point-dot source: {source!r}")
        if source == "vllm_point" and query_fn is None and not vlm_url:
            raise ValueError(
                "--vlm-url is required when --t0-point-dot-source=vllm_point"
            )
        self._policy = policy
        self.source = source
        self.env_name = env_name
        self._cases_by_id = cases_by_id or {}
        self._oracle_points = oracle_points or {}
        self.vlm_model = str(vlm_model)
        self.vlm_chat_url = normalize_vlm_chat_url(vlm_url) if vlm_url else None
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self.vlm_chat_url is not None
            else None
        )
        self._query_fn = query_fn or query_native_point_vllm
        self.counterfactual_swap = bool(counterfactual_swap)
        self._cached_points: dict[str, tuple[float, float] | None] = {}
        self.case_trace: dict[str, dict[str, Any]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    @property
    def metadata(self) -> dict[str, Any]:
        base = dict(getattr(self._policy, "metadata", {}))
        base["t0_point_dot"] = {
            "source": self.source,
            "vlm_model": self.vlm_model if self.source == "vllm_point" else None,
            "vlm_chat_url": self.vlm_chat_url,
            "counterfactual_swap": self.counterfactual_swap,
            "prompt_override": TARGET_PROMPT,
        }
        return base

    def _resolve_oracle_entry(
        self, case_id: str, obs: dict[str, Any]
    ) -> dict[str, Any]:
        if case_id in self._oracle_points:
            return self._oracle_points[case_id]
        if self.env_name == "maniskill3":
            case = self._cases_by_id.get(case_id)
            cam_entry = (obs.get("camera_info") or {}).get("base_0_rgb")
            if case is not None and cam_entry is not None:
                return _maniskill_case_t0_points(case, cam_entry)
        return {"target_xy": None, "distractor_xy": None, "distractor_name": None}

    def _resolve_case_point(
        self, case_id: str, obs: dict[str, Any], generation: int
    ) -> tuple[float, float] | None:
        if generation == 0:
            self._cached_points.pop(case_id, None)
        if case_id in self._cached_points:
            return self._cached_points[case_id]

        oracle_entry = self._resolve_oracle_entry(case_id, obs)
        target_xy = oracle_entry.get("target_xy")
        distractor_xy = oracle_entry.get("distractor_xy")
        distractor_name = oracle_entry.get("distractor_name")
        vlm_ms: float | None = None
        vlm_err: str | None = None
        swapped = False

        if self.source == "oracle_t0":
            if self.counterfactual_swap and distractor_xy is not None:
                point_xy = distractor_xy
                swapped = True
            else:
                point_xy = target_xy
        else:
            if self.counterfactual_swap and distractor_xy is not None:
                point_xy = distractor_xy
                swapped = True
            else:
                ext_rgb = obs["raw_images"]["base_0_rgb"]
                prompt = str(obs.get("prompt", ""))
                if self.counterfactual_swap:
                    prompt = f"Identify a distractor object that is NOT the target of: {prompt}"
                    swapped = True
                pt_1000, dt_ms, err, _ = self._query_fn(
                    self._opener,
                    self.vlm_chat_url,
                    self.vlm_model,
                    ext_rgb,
                    prompt,
                    role="target",
                )
                vlm_ms = round(float(dt_ms), 2)
                vlm_err = err
                point_xy = (
                    (
                        float(np.clip(pt_1000[0] / 1000.0, 0.0, 1.0)),
                        float(np.clip(pt_1000[1] / 1000.0, 0.0, 1.0)),
                    )
                    if pt_1000 is not None
                    else None
                )

        self._cached_points[case_id] = point_xy
        prev_queries = int(self.case_trace.get(case_id, {}).get("query_count", 0))
        self.case_trace[case_id] = {
            "source": self.source,
            "counterfactual_swap": self.counterfactual_swap,
            "swapped": swapped,
            "point_xy_norm": [round(point_xy[0], 5), round(point_xy[1], 5)]
            if point_xy is not None
            else None,
            "target_xy_norm": [round(target_xy[0], 5), round(target_xy[1], 5)]
            if target_xy is not None
            else None,
            "distractor_xy_norm": [
                round(distractor_xy[0], 5),
                round(distractor_xy[1], 5),
            ]
            if distractor_xy is not None
            else None,
            "distractor_name": distractor_name,
            "vlm_latency_ms": vlm_ms,
            "vlm_error": vlm_err,
            "prompt_override": TARGET_PROMPT,
            "query_count": prev_queries + 1,
        }
        return point_xy

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        """Render the cached static t=0 dot onto ``base_0_rgb``, override prompt, and infer."""
        mod_obs_list: list[dict[str, Any]] = []
        for obs, cid, gen in zip(raw_obs_list, case_ids, generations, strict=True):
            point_xy = self._resolve_case_point(str(cid), obs, int(gen))
            new_imgs = dict(obs["raw_images"])
            new_imgs["base_0_rgb"] = draw_t0_point_dot(new_imgs["base_0_rgb"], point_xy)
            mod_obs = dict(obs)
            mod_obs["raw_images"] = new_imgs
            mod_obs["prompt"] = TARGET_PROMPT
            mod_obs_list.append(mod_obs)
        return self._policy.predict_batch(
            mod_obs_list, case_ids, generations, eval_seed=eval_seed
        )


def _assert_policy_contract(policy: Any) -> None:
    """Ensure checkpoint action representation matches ``decode_d18_ee_local_for_panda``."""
    if policy.action_representation != EE_LOCAL_REPRESENTATION:
        raise ValueError(
            f"Cross-sim adapter requires {EE_LOCAL_REPRESENTATION!r}, "
            f"got {policy.action_representation!r}"
        )
    if policy.action_horizon != 8 or policy.action_dim != 10:
        raise ValueError(
            f"Expected (H=8, D=10) action chunk, got ({policy.action_horizon}, {policy.action_dim})"
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strict JSON via temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _build_run_tag(
    *,
    label: str,
    env_name: Literal["maniskill3", "libero"],
    robot_uid: RobotUid | LiberoRobotUid,
    camera_view: CameraView,
    state_mode: StateMode,
    eval_seed: int = 0,
    limit: int | None = None,
    t0_point_dot_source: str = "none",
    counterfactual_swap: bool = False,
) -> str:
    """Build collision-free output tag encoding non-default robot, cue, seed, and slice limit."""
    default_uid = DEFAULT_ROBOT_UID if env_name == "maniskill3" else LIBERO_PANDA_UID
    robot_suffix = f"_{robot_uid}" if robot_uid != default_uid else ""
    dot_suffix = (
        f"_dot_{t0_point_dot_source}" + ("_cfswap" if counterfactual_swap else "")
        if t0_point_dot_source != "none"
        else ""
    )
    seed_suffix = f"_seed{int(eval_seed)}" if int(eval_seed) != 0 else ""
    limit_suffix = f"_n{int(limit)}" if limit is not None else ""
    return (
        f"{label}_{env_name}{robot_suffix}_{camera_view}_{state_mode}"
        f"{dot_suffix}{seed_suffix}{limit_suffix}"
    )


def _resolve_pipeline_waves(pipeline_waves: int | None, num_envs: int) -> int:
    """Default to 2-wave pipelining when ``num_envs >= 2`` unless explicitly overridden."""
    if pipeline_waves is not None:
        return int(pipeline_waves)
    return 2 if int(num_envs) >= 2 else 1


def _save_video(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=fps)


def _summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {
                "trials": 0,
                "strict_success": 0,
                "strict_success_rate": None,
                "wilson_95_ci": None,
                "approach_5cm_rate": None,
                "failure_buckets": {},
                "failure_details": {},
            }
        ok = sum(1 for r in sub if r["metrics"]["strict_success"])
        app = sum(1 for r in sub if r["metrics"]["approach_5cm"])
        ci = wilson_ci(ok, n)
        buckets = dict(Counter(r["metrics"]["failure_bucket"] for r in sub))
        details = dict(Counter(r["metrics"]["failure_detail"] for r in sub))
        return {
            "trials": n,
            "strict_success": ok,
            "strict_success_rate": round(ok / n, 5),
            "wilson_95_ci": [round(ci[0], 4), round(ci[1], 4)]
            if ci is not None
            else None,
            "approach_5cm_rate": round(app / n, 5),
            "failure_buckets": buckets,
            "failure_details": details,
        }

    suites = sorted({r["meta"]["suite"] for r in records})
    return {
        "overall": _agg(records),
        "per_suite": {
            s: _agg([r for r in records if r["meta"]["suite"] == s]) for s in suites
        },
    }


def _slice_cases(
    cases: list[dict[str, Any]], limit: int | None
) -> list[dict[str, Any]]:
    if limit is None:
        return cases
    if limit <= 0:
        raise ValueError(f"Expected positive --limit, got {limit}")
    return cases[:limit]


def _resolve_robot_uid(
    env_name: Literal["maniskill3", "libero"],
    robot_uid: str | None,
) -> RobotUid | LiberoRobotUid:
    """Resolve and validate ``robot_uid`` against the target simulator's supported UIDs."""
    if env_name == "maniskill3":
        eff = DEFAULT_ROBOT_UID if robot_uid is None else robot_uid
        if eff not in SUPPORTED_ROBOT_UIDS:
            raise ValueError(
                f"Unsupported ManiSkill robot_uid={eff!r}; expected one of {SUPPORTED_ROBOT_UIDS}"
            )
        return eff  # type: ignore[return-value]
    eff = LIBERO_PANDA_UID if robot_uid is None else robot_uid
    if eff not in LIBERO_SUPPORTED_ROBOT_UIDS:
        raise ValueError(
            f"Unsupported LIBERO robot_uid={eff!r}; expected one of {LIBERO_SUPPORTED_ROBOT_UIDS}"
        )
    return eff  # type: ignore[return-value]


def run_preflight(
    *,
    ms_panel_path: Path,
    lib_panel_path: Path,
    model_path: Path | str,
    ref_assets: Path | None,
    out_dir: Path,
    backbone_model_path: Path | None = None,
    robot_uid: RobotUid = DEFAULT_ROBOT_UID,
    libero_robot_uid: LiberoRobotUid = LIBERO_PANDA_UID,
    libero_camera_view: LiberoCameraView = "native",
    oracle_limit: int | None = None,
) -> dict[str, Any]:
    """Execute Preflight Gates 0 (injected tracking), 1 (visual), 2 (diagnostic), and 3 (Oracle)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ms_panel = json.loads(ms_panel_path.read_text(encoding="utf-8"))
    lib_panel = json.loads(lib_panel_path.read_text(encoding="utf-8"))
    ms_sha = verify_panel_digest(ms_panel, expected_env="maniskill3")
    lib_sha = verify_panel_digest(lib_panel, expected_env="libero")

    # Run ALL LIBERO phases (robosuite EGL) BEFORE ManiSkill3 (SAPIEN Vulkan) so SAPIEN
    # teardown never invalidates robosuite's process-global EGL_DISPLAY on GPU 0.
    gate0_lib = run_libero_tracking_gate(
        lib_panel["cases"][0],
        robot_uid=libero_robot_uid,
        camera_view=libero_camera_view,
    )

    policy = load_vla_sim_policy(
        model_path=model_path,
        attention_backend="flash_attention_2",
        ref_assets_path=ref_assets,
        backbone_model_path=backbone_model_path,
        precision="bf16",
    )
    _assert_policy_contract(policy)

    gate1_dir = out_dir / "gate1_model_inputs"
    gate1_dir.mkdir(parents=True, exist_ok=True)
    import os

    _ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    # ---------- GATE 1 (LIBERO): Export 224x224 model-seen images AFTER settling ----------
    lib_case0 = lib_panel["cases"][0]
    lb = benchmark.get_benchmark_dict()[lib_case0["suite"]]()
    lib_bddl0 = os.path.join(get_libero_path("bddl_files"), lib_case0["bddl_rel"])
    lenv = _make_libero_env(
        lib_bddl0, robot_uid=libero_robot_uid, camera_heights=360, camera_widths=640
    )
    try:
        l_pads = resolve_libero_pad_geom_ids(lenv)
        for lcam in ("native", "d18_aligned"):
            lobs = _reset_libero_episode(
                lenv,
                seed=0,
                init_state=lb.get_task_init_states(int(lib_case0["task_id"]))[0],
                robot_uid=libero_robot_uid,
                camera_view=lcam,
                settle_steps=10,
            )
            lext = np.ascontiguousarray(lobs["agentview_image"][::-1])
            lwri = np.ascontiguousarray(lobs["robot0_eye_in_hand_image"][::-1])
            lq = lobs["robot0_joint_pos"].astype(np.float64)
            lgw = get_libero_gripper_width_m(
                lenv, lobs, robot_uid=libero_robot_uid, pad_geom_ids=l_pads
            )
            lp_obs = make_policy_obs(
                lext,
                lwri,
                prompt=lib_case0["prompt"],
                joint_qpos7=lq,
                gripper_width_m=lgw,
                rotate_wrist_180=_wrist_rotate_180_for_libero(lcam),
            )
            lprep = prepare_qtarget_obs_dict(
                lp_obs, crop_mode=policy.crop_mode, source_schema=policy.source_schema
            )
            lprefix = "lib_seen" if lcam == "native" else "lib_d18cam_seen"
            Image.fromarray(lprep["image"]["base_0_rgb"]).save(
                gate1_dir / f"{lprefix}_ext_224.png"
            )
            Image.fromarray(lprep["image"]["left_wrist_0_rgb"]).save(
                gate1_dir / f"{lprefix}_wri_224.png"
            )
    finally:
        lenv.close()

    # ---------- GATE 2 (LIBERO diagnostic) ----------
    lib_sign_checks: list[dict[str, Any]] = []
    seen_tasks: set[int] = set()
    lib_rotate_wrist = _wrist_rotate_180_for_libero(libero_camera_view)
    for lc in lib_panel["cases"]:
        if lc["suite"] != "libero_object" or lc["task_id"] in seen_tasks:
            continue
        seen_tasks.add(lc["task_id"])
        lb_t = benchmark.get_benchmark_dict()[lc["suite"]]()
        lenv_s = _make_libero_env(
            os.path.join(get_libero_path("bddl_files"), lc["bddl_rel"]),
            robot_uid=libero_robot_uid,
            camera_heights=360,
            camera_widths=640,
        )
        try:
            lobs_s = _reset_libero_episode(
                lenv_s,
                seed=int(lc["task_id"]) * 100,
                init_state=lb_t.get_task_init_states(int(lc["task_id"]))[0],
                robot_uid=libero_robot_uid,
                camera_view=libero_camera_view,
                settle_steps=10,
            )
            p_l = lobs_s["robot0_eef_pos"].astype(np.float64)
            r_l = Rotation.from_quat(lobs_s["robot0_eef_quat"]).as_matrix()
            q_l = lobs_s["robot0_joint_pos"].astype(np.float64)
            gw_l = get_libero_gripper_width_m(
                lenv_s,
                lobs_s,
                robot_uid=libero_robot_uid,
                pad_geom_ids=resolve_libero_pad_geom_ids(lenv_s),
            )
            t_l = _get_libero_body_pos(lenv_s, lc["target_object"])
            lext_s = np.ascontiguousarray(lobs_s["agentview_image"][::-1])
            lwri_s = np.ascontiguousarray(lobs_s["robot0_eye_in_hand_image"][::-1])
            lpo = make_policy_obs(
                lext_s,
                lwri_s,
                prompt=lc["prompt"],
                joint_qpos7=q_l,
                gripper_width_m=gw_l,
                rotate_wrist_180=lib_rotate_wrist,
                camera_info=_get_libero_camera_info(
                    lenv_s,
                    int(lext_s.shape[1]),
                    int(lext_s.shape[0]),
                    wrist_width=int(lwri_s.shape[1]),
                    wrist_height=int(lwri_s.shape[0]),
                    rotate_wrist_180=lib_rotate_wrist,
                ),
                ee_pose_base=_get_libero_ee_pose_base(lenv_s, p_l, r_l),
            )
            lraw = policy.predict_batch(
                [lpo], ["lib_diag_fixed_noise"], [0], eval_seed=0
            )[0]
            ldec = decode_d18_ee_local_for_panda(
                lraw, anchor_panda_pos=p_l, anchor_panda_rot=r_l, anchor_qpos=q_l
            )
            assert ldec.target_positions is not None
            dp_pred = ldec.target_positions[-1] - p_l
            dp_true = t_l - p_l
            cos_xy = float(
                np.dot(dp_pred[:2], dp_true[:2])
                / (np.linalg.norm(dp_pred[:2]) * np.linalg.norm(dp_true[:2]) + 1e-8)
            )
            lib_sign_checks.append(
                {
                    "case_id": lc["case_id"],
                    "prompt": lc["prompt"],
                    "dp_true_mm": [round(float(x * 1000), 1) for x in dp_true],
                    "dp_pred_mm": [round(float(x * 1000), 1) for x in dp_pred],
                    "cos_xy": round(cos_xy, 4),
                    "moves_down": bool(dp_pred[2] < 0.0),
                }
            )
        finally:
            lenv_s.close()
        if len(seen_tasks) >= 4:
            break

    # ---------- GATE 3 (LIBERO Oracle) BEFORE SAPIEN starts ----------
    lib_cases = _slice_cases(lib_panel["cases"], oracle_limit)
    lib_oracle_recs = []
    for c in lib_cases:
        m, meta, _ = run_libero_episode(
            c,
            oracle=True,
            robot_uid=libero_robot_uid,
            camera_view=libero_camera_view,
        )
        lib_oracle_recs.append({"meta": meta, "metrics": dataclasses.asdict(m)})

    # ---------- NOW ManiSkill3 (SAPIEN Vulkan): Gate 0, Gate 1 (native+d18), Gate 2 ----------
    gate0_ms = run_maniskill_tracking_gate(ms_panel["cases"][0], robot_uid=robot_uid)
    gate0_passed = bool(gate0_ms["passed"] and gate0_lib["passed"])

    ms_case0 = ms_panel["cases"][0]
    for cam_view in ("native", "d18_aligned"):
        ms_env = _make_single_episode_env(
            ms_case0, camera_view=cam_view, robot_uid=robot_uid
        )
        try:
            ms_env.reset(seed=int(ms_case0["seed"]))
            obs = settle_maniskill_env(ms_env, settle_steps=10)
            _, _, q0, gw0, _, _ = _get_ms_state(ms_env)
            ext = obs["sensor_data"]["base_camera"]["rgb"][0].detach().cpu().numpy()
            wri = obs["sensor_data"]["hand_camera"]["rgb"][0].detach().cpu().numpy()
            p_obs = make_policy_obs(
                ext,
                wri,
                prompt=ms_case0["prompt"],
                joint_qpos7=q0,
                gripper_width_m=gw0,
                rotate_wrist_180=_wrist_rotate_180_for_env(ms_env),
            )
            prep = prepare_qtarget_obs_dict(
                p_obs, crop_mode=policy.crop_mode, source_schema=policy.source_schema
            )
            prefix = "ms_seen" if cam_view == "native" else "ms_d18cam_seen"
            Image.fromarray(prep["image"]["base_0_rgb"]).save(
                gate1_dir / f"{prefix}_ext_224.png"
            )
            Image.fromarray(prep["image"]["left_wrist_0_rgb"]).save(
                gate1_dir / f"{prefix}_wri_224.png"
            )
        finally:
            ms_env.close()

    sign_checks: list[dict[str, Any]] = []
    for dname, xy in (
        ("front_+x", [0.10, 0.0]),
        ("back_-x", [-0.10, 0.0]),
        ("left_+y", [0.0, 0.12]),
        ("right_-y", [0.0, -0.12]),
    ):
        probe_case = json.loads(json.dumps(ms_case0))
        probe_case["objects"][0]["xy"] = xy
        env_s = _make_single_episode_env(probe_case, robot_uid=robot_uid)
        try:
            env_s.reset(seed=0)
            obs_s = settle_maniskill_env(env_s, settle_steps=10)
            p_s, r_s, q_s, gw_s, rp_s, rr_s = _get_ms_state(env_s)
            t_s = (
                env_s.unwrapped.obj_actors[0]
                .pose.p[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            ext_s = obs_s["sensor_data"]["base_camera"]["rgb"][0].detach().cpu().numpy()
            wri_s = obs_s["sensor_data"]["hand_camera"]["rgb"][0].detach().cpu().numpy()
            rotate_wrist_s = _wrist_rotate_180_for_env(env_s)
            po = make_policy_obs(
                ext_s,
                wri_s,
                prompt=probe_case["prompt"],
                joint_qpos7=q_s,
                gripper_width_m=gw_s,
                rotate_wrist_180=rotate_wrist_s,
                camera_info=_get_ms_camera_info(
                    obs_s,
                    rp_s,
                    rr_s,
                    int(ext_s.shape[1]),
                    int(ext_s.shape[0]),
                    wrist_width=int(wri_s.shape[1]),
                    wrist_height=int(wri_s.shape[0]),
                    rotate_wrist_180=rotate_wrist_s,
                ),
                ee_pose_base=_get_ms_ee_pose_base(p_s, r_s, rp_s, rr_s),
            )
            # Fixed case_id across probes keeps FM initial noise identical across placements.
            raw = policy.predict_batch([po], ["ms_diag_fixed_noise"], [0], eval_seed=0)[
                0
            ]
            dec = decode_d18_ee_local_for_panda(
                raw, anchor_panda_pos=p_s, anchor_panda_rot=r_s, anchor_qpos=q_s
            )
            assert dec.target_positions is not None
            dp_pred = dec.target_positions[-1] - p_s
            dp_true = t_s - p_s
            cos_xy = float(
                np.dot(dp_pred[:2], dp_true[:2])
                / (np.linalg.norm(dp_pred[:2]) * np.linalg.norm(dp_true[:2]) + 1e-8)
            )
            sign_checks.append(
                {
                    "dir": dname,
                    "dp_true_mm": [round(float(x * 1000), 1) for x in dp_true],
                    "dp_pred_mm": [round(float(x * 1000), 1) for x in dp_pred],
                    "cos_xy": round(cos_xy, 4),
                    "moves_down": bool(dp_pred[2] < 0.0),
                }
            )
        finally:
            env_s.close()

    # Free VLM GPU memory before ManiSkill3 Gate 3 (pure physics/rendering Oracle)
    import torch

    policy_meta = policy.metadata
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ms_cases = _slice_cases(ms_panel["cases"], oracle_limit)
    ms_oracle_recs = []
    for c in ms_cases:
        m, meta, _ = run_maniskill_episode(c, oracle=True, robot_uid=robot_uid)
        ms_oracle_recs.append({"meta": meta, "metrics": dataclasses.asdict(m)})

    report = {
        "ms_panel_sha256": ms_sha,
        "lib_panel_sha256": lib_sha,
        "robot_uid": robot_uid,
        "libero_robot_uid": libero_robot_uid,
        "libero_camera_view": libero_camera_view,
        "policy_metadata": policy_meta,
        "gate0_tracking_passed": gate0_passed,
        "gate0_maniskill_tracking": gate0_ms,
        "gate0_libero_tracking": gate0_lib,
        "gate1_dir": str(gate1_dir),
        "gate2_ms_diagnostic": sign_checks,
        "gate2_libero_diagnostic": lib_sign_checks,
        "gate3_maniskill_oracle": _summarize_results(ms_oracle_recs),
        "gate3_libero_oracle": _summarize_results(lib_oracle_recs),
        "ms_oracle_records": ms_oracle_recs,
        "lib_oracle_records": lib_oracle_recs,
    }
    _atomic_write_json(out_dir / "PREFLIGHT_REPORT.json", report)
    return report


def run_eval(
    *,
    env_name: Literal["maniskill3", "libero"],
    panel_path: Path,
    label: str,
    model_path: Path | str,
    ref_assets: Path | None,
    out_dir: Path,
    backbone_model_path: Path | None = None,
    state_mode: StateMode = "real_qpos",
    camera_view: CameraView = "native",
    robot_uid: str | None = None,
    eval_seed: int = 0,
    max_videos: int = 10,
    num_envs: int | None = None,
    pipeline_waves: int | None = None,
    limit: int | None = None,
    t0_point_dot_source: T0PointDotSource = "none",
    vlm_url: str | None = None,
    vlm_model: str = DEFAULT_VLM_MODEL,
    counterfactual_swap: bool = False,
) -> Path:
    """Evaluate one checkpoint on a frozen ManiSkill3 or LIBERO panel."""
    if t0_point_dot_source not in ("none", "oracle_t0", "vllm_point"):
        raise ValueError(f"Unsupported --t0-point-dot-source: {t0_point_dot_source!r}")
    if counterfactual_swap and t0_point_dot_source == "none":
        raise ValueError(
            "--counterfactual-swap requires --t0-point-dot-source in ('oracle_t0', 'vllm_point')"
        )
    if t0_point_dot_source == "vllm_point" and not vlm_url:
        raise ValueError("--vlm-url is required when --t0-point-dot-source=vllm_point")
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    panel_sha = verify_panel_digest(panel, expected_env=env_name)
    cases = _slice_cases(panel["cases"], limit)
    eff_robot_uid = _resolve_robot_uid(env_name, robot_uid)
    eff_num_envs = (
        num_envs if num_envs is not None else (16 if env_name == "maniskill3" else 20)
    )
    if eff_num_envs <= 0:
        raise ValueError(f"Expected positive --num-envs, got {eff_num_envs}")
    eff_pipeline_waves = _resolve_pipeline_waves(pipeline_waves, eff_num_envs)

    t0 = time.monotonic()
    policy = load_vla_sim_policy(
        model_path=model_path,
        attention_backend="flash_attention_2",
        ref_assets_path=ref_assets,
        backbone_model_path=backbone_model_path,
        precision="bf16",
    )
    _assert_policy_contract(policy)
    dot_wrapper: PointDotPolicyWrapper | None = None
    if t0_point_dot_source != "none":
        oracle_points: dict[str, dict[str, Any]] | None = None
        if env_name == "libero" and (
            t0_point_dot_source == "oracle_t0" or counterfactual_swap
        ):
            oracle_points = _compute_libero_t0_points(
                cases,
                robot_uid=eff_robot_uid,  # type: ignore[arg-type]
                camera_view=camera_view,
            )
        dot_wrapper = PointDotPolicyWrapper(
            policy,
            source=t0_point_dot_source,
            env_name=env_name,
            cases_by_id={str(c["case_id"]): c for c in cases},
            oracle_points=oracle_points,
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            counterfactual_swap=counterfactual_swap,
        )
        policy = dot_wrapper
    eff_cam = camera_view
    run_tag = _build_run_tag(
        label=label,
        env_name=env_name,
        robot_uid=eff_robot_uid,
        camera_view=eff_cam,
        state_mode=state_mode,
        eval_seed=eval_seed,
        limit=limit,
        t0_point_dot_source=t0_point_dot_source,
        counterfactual_swap=counterfactual_swap,
    )
    vid_dir = out_dir / "videos" / run_tag
    vid_fps = 7.5 if env_name == "maniskill3" else 10.0
    vid_ok = 0
    vid_fail = 0
    ok_counter = 0

    def _on_case_done(
        rec: dict[str, Any], frames: list[np.ndarray], done_cnt: int, total_cnt: int
    ) -> None:
        nonlocal vid_ok, vid_fail, ok_counter
        m = rec["metrics"]
        cid = rec["meta"]["case_id"]
        if m["strict_success"]:
            ok_counter += 1
        if frames:
            try:
                if m["strict_success"] and vid_ok < max_videos // 2:
                    _save_video(frames, vid_dir / f"ok_{cid}.mp4", fps=vid_fps)
                    vid_ok += 1
                elif (not m["strict_success"]) and vid_fail < (
                    max_videos - max_videos // 2
                ):
                    _save_video(
                        frames,
                        vid_dir / f"fail_{m['failure_bucket']}_{cid}.mp4",
                        fps=vid_fps,
                    )
                    vid_fail += 1
            except Exception as exc:
                print(f"[warn] video save failed for {cid}: {exc}", flush=True)
        if done_cnt % 10 == 0 or done_cnt == total_cnt:
            dt = time.monotonic() - t0
            print(
                f"[{env_name}:{label}:{eff_cam}:{state_mode}] {done_cnt}/{total_cnt} "
                f"ok={ok_counter} ({100.0 * ok_counter / done_cnt:.1f}%) "
                f"elapsed={dt:.1f}s ({done_cnt / max(dt, 1e-3) * 60.0:.1f} ep/min)",
                flush=True,
            )

    if eff_num_envs == 1:
        records: list[dict[str, Any]] = []
        for idx, c in enumerate(cases):
            want_vid = (vid_ok < max_videos // 2) or (
                vid_fail < max_videos - max_videos // 2
            )
            if env_name == "maniskill3":
                m, meta, frames = run_maniskill_episode(
                    c,
                    policy=policy,
                    state_mode=state_mode,
                    camera_view=camera_view,
                    robot_uid=eff_robot_uid,  # type: ignore[arg-type]
                    eval_seed=eval_seed,
                    capture_frames=want_vid,
                )
            else:
                m, meta, frames = run_libero_episode(
                    c,
                    policy=policy,
                    state_mode=state_mode,
                    camera_view=camera_view,
                    robot_uid=eff_robot_uid,  # type: ignore[arg-type]
                    eval_seed=eval_seed,
                    capture_frames=want_vid,
                )
            rec = {"meta": meta, "metrics": dataclasses.asdict(m)}
            records.append(rec)
            _on_case_done(rec, frames, idx + 1, len(cases))
    else:
        records = run_vectorized_eval(
            env_name=env_name,
            cases=cases,
            policy=policy,
            state_mode=state_mode,
            camera_view=camera_view,
            robot_uid=eff_robot_uid,
            eval_seed=eval_seed,
            num_envs=eff_num_envs,
            pipeline_waves=eff_pipeline_waves,
            max_videos=max_videos,
            on_case_done=_on_case_done,
            video_out_dir=vid_dir,
            video_fps=vid_fps,
        )

    if dot_wrapper is not None:
        for rec in records:
            cid = str(rec["meta"]["case_id"])
            if cid in dot_wrapper.case_trace:
                rec["meta"]["t0_point_dot"] = dot_wrapper.case_trace[cid]

    summary = _summarize_results(records)
    out_json = out_dir / f"{run_tag}.json"
    _atomic_write_json(
        out_json,
        {
            "env": env_name,
            "label": label,
            "model_path": str(model_path),
            "policy_metadata": policy.metadata,
            "ref_assets": str(ref_assets) if ref_assets is not None else None,
            "panel_path": str(panel_path),
            "panel_sha256": panel_sha,
            "state_mode": state_mode,
            "camera_view": eff_cam,
            "robot_uid": eff_robot_uid,
            "eval_seed": eval_seed,
            "t0_point_dot_source": t0_point_dot_source,
            "vlm_url": vlm_url,
            "vlm_model": vlm_model if t0_point_dot_source == "vllm_point" else None,
            "counterfactual_swap": counterfactual_swap,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "summary": summary,
            "cases": records,
        },
    )
    print(
        f"[{env_name}:{label}] DONE -> {out_json} | overall={summary['overall']}",
        flush=True,
    )
    return out_json


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Cross-simulator zero-shot Pick-up evaluator"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bp = sub.add_parser("build-panels")
    p_bp.add_argument("--out-dir", type=Path, required=True)
    p_bp.add_argument("--seed", type=int, default=20261211)

    p_pf = sub.add_parser("preflight")
    p_pf.add_argument("--ms-panel", type=Path, required=True)
    p_pf.add_argument("--lib-panel", type=Path, required=True)
    p_pf.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local checkpoint path or bridge endpoint (http://<host>:<port> or unix:///path).",
    )
    p_pf.add_argument("--ref-assets", type=Path, default=None)
    p_pf.add_argument("--backbone-model-path", type=Path, default=None)
    p_pf.add_argument("--out-dir", type=Path, required=True)
    p_pf.add_argument(
        "--robot-uid",
        choices=SUPPORTED_ROBOT_UIDS,
        default=DEFAULT_ROBOT_UID,
    )
    p_pf.add_argument(
        "--libero-robot-uid",
        choices=LIBERO_SUPPORTED_ROBOT_UIDS,
        default=LIBERO_PANDA_UID,
    )
    p_pf.add_argument(
        "--libero-camera-view",
        choices=("native", "d18_aligned"),
        default="native",
    )
    p_pf.add_argument("--oracle-limit", type=int, default=None)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--env", choices=("maniskill3", "libero"), required=True)
    p_ev.add_argument("--panel", type=Path, required=True)
    p_ev.add_argument("--label", required=True)
    p_ev.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local checkpoint path or bridge endpoint (http://<host>:<port> or unix:///path).",
    )
    p_ev.add_argument("--ref-assets", type=Path, default=None)
    p_ev.add_argument("--backbone-model-path", type=Path, default=None)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument(
        "--state-mode",
        choices=("real_qpos", "mask_arm_qpos", "mask_all_state"),
        default="real_qpos",
    )
    p_ev.add_argument(
        "--camera-view",
        choices=("native", "d18_aligned"),
        default="native",
    )
    p_ev.add_argument(
        "--robot-uid",
        choices=(*SUPPORTED_ROBOT_UIDS, *LIBERO_SUPPORTED_ROBOT_UIDS),
        default=None,
    )
    p_ev.add_argument("--eval-seed", type=int, default=0)
    p_ev.add_argument("--max-videos", type=int, default=10)
    p_ev.add_argument("--num-envs", type=int, default=None)
    p_ev.add_argument("--pipeline-waves", type=int, default=None)
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument(
        "--t0-point-dot-source",
        choices=("none", "oracle_t0", "vllm_point"),
        default="none",
        help="Static t=0 1-point visual anchor rendered onto base_0_rgb (default: none).",
    )
    p_ev.add_argument(
        "--vlm-url",
        type=str,
        default=None,
        help="OpenAI-compatible vLLM base URL for --t0-point-dot-source=vllm_point.",
    )
    p_ev.add_argument(
        "--vlm-model",
        type=str,
        default=DEFAULT_VLM_MODEL,
        help="Served VLM model name for --t0-point-dot-source=vllm_point.",
    )
    p_ev.add_argument(
        "--counterfactual-swap",
        action="store_true",
        help="Keep RGB & prompt identical, moving only the single t=0 dot to a distractor object.",
    )

    args = ap.parse_args()
    if args.cmd == "build-panels":
        p1 = build_maniskill_panel(
            args.out_dir / "cross_sim_maniskill3_pick120.json", seed=args.seed
        )
        p2 = build_libero_panel(args.out_dir / "cross_sim_libero_pick100.json")
        print(
            f"Built ManiSkill panel: {p1['num_cases']} cases, sha256={p1['panel_sha256'][:12]}"
        )
        print(
            f"Built LIBERO panel:    {p2['num_cases']} cases, sha256={p2['panel_sha256'][:12]}"
        )
        return 0
    if args.cmd == "preflight":
        rep = run_preflight(
            ms_panel_path=args.ms_panel,
            lib_panel_path=args.lib_panel,
            model_path=args.model,
            ref_assets=args.ref_assets,
            out_dir=args.out_dir,
            backbone_model_path=args.backbone_model_path,
            robot_uid=args.robot_uid,
            libero_robot_uid=args.libero_robot_uid,
            libero_camera_view=args.libero_camera_view,
            oracle_limit=args.oracle_limit,
        )
        print("Gate 0 tracking passed:", rep["gate0_tracking_passed"])
        print("Gate 2 MS diagnostic:", json.dumps(rep["gate2_ms_diagnostic"], indent=2))
        print(
            "Gate 2 LIB diagnostic:",
            json.dumps(rep["gate2_libero_diagnostic"], indent=2),
        )
        print(
            "Gate 3 MS Oracle:",
            json.dumps(rep["gate3_maniskill_oracle"]["overall"], indent=2),
        )
        print(
            "Gate 3 LIB Oracle:",
            json.dumps(rep["gate3_libero_oracle"]["overall"], indent=2),
        )
        return 0 if rep["gate0_tracking_passed"] else 2
    if args.cmd == "eval":
        run_eval(
            env_name=args.env,
            panel_path=args.panel,
            label=args.label,
            model_path=args.model,
            ref_assets=args.ref_assets,
            out_dir=args.out_dir,
            backbone_model_path=args.backbone_model_path,
            state_mode=args.state_mode,
            camera_view=args.camera_view,
            robot_uid=args.robot_uid,
            eval_seed=args.eval_seed,
            max_videos=args.max_videos,
            num_envs=args.num_envs,
            pipeline_waves=args.pipeline_waves,
            limit=args.limit,
            t0_point_dot_source=args.t0_point_dot_source,
            vlm_url=args.vlm_url,
            vlm_model=args.vlm_model,
            counterfactual_swap=args.counterfactual_swap,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
