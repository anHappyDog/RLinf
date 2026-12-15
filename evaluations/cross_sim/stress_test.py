# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Reality stress tests (SE(3) calib, elevation, wrist FOV) and LIBERO chain audit."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from evaluations.cross_sim import (
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    runner,
)


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 5) if den else None


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", "utf-8")


def perturb_cam2base_se3(
    cam2base_cv: Any, rot_deg: float, trans_cm: float, seed: int
) -> np.ndarray:
    """Apply deterministic SE(3) rotation around optical center and translation."""
    mat = np.array(cam2base_cv, dtype=np.float64, copy=True)
    if (
        mat.shape != (4, 4)
        or not (math.isfinite(rot_deg) and math.isfinite(trans_cm))
        or rot_deg < 0.0
        or trans_cm < 0.0
    ):
        raise ValueError(f"Invalid SE(3) args: {mat.shape}, {rot_deg}, {trans_cm}")
    if rot_deg == 0.0 and trans_cm == 0.0:
        return mat
    rng = np.random.default_rng(int(seed))
    v = rng.normal(size=(2, 3))
    while np.any(np.linalg.norm(v, axis=1) <= 1e-8):
        v = rng.normal(size=(2, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if rot_deg > 0.0:
        mat[:3, :3] = (
            mat[:3, :3] @ Rotation.from_rotvec(v[0] * np.deg2rad(rot_deg)).as_matrix()
        )
    if trans_cm > 0.0:
        mat[:3, 3] += v[1] * (float(trans_cm) / 100.0)
    return mat


class CalibPerturbPolicyWrapper:
    """Policy wrapper injecting a constant per-episode SE(3) calibration bias."""

    def __init__(
        self,
        policy: Any,
        rot_deg: float = 0.0,
        trans_cm: float = 0.0,
        seed: int = 0,
        slot: str = "base_0_rgb",
    ) -> None:
        if rot_deg < 0.0 or trans_cm < 0.0:
            raise ValueError(f"Negative calib bias: {rot_deg}, {trans_cm}")
        self._policy, self.rot_deg = policy, float(rot_deg)
        self.trans_cm, self.seed, self.slot = float(trans_cm), int(seed), str(slot)

    def predict_batch(
        self,
        obs_list: list[dict[str, Any]],
        case_ids: list[str],
        gens: list[int],
        eval_seed: int = 0,
    ) -> np.ndarray:
        """Apply constant per-episode SE(3) bias and delegate to wrapped policy."""
        if self.rot_deg == 0.0 and self.trans_cm == 0.0:
            return self._policy.predict_batch(
                obs_list, case_ids, gens, eval_seed=eval_seed
            )
        out = []
        for obs, cid in zip(obs_list, case_ids, strict=True):
            ci = obs.get("camera_info")
            if not isinstance(ci, dict) or self.slot not in ci:
                raise ValueError(f"Missing camera_info[{self.slot!r}] for {cid!r}")
            h = hashlib.blake2b(f"{self.seed}:{cid}".encode(), digest_size=8).digest()
            m = perturb_cam2base_se3(
                ci[self.slot]["cam2base_cv"],
                self.rot_deg,
                self.trans_cm,
                int.from_bytes(h, "little"),
            )
            slot_v = {**ci[self.slot], "cam2base_cv": m.tolist()}
            out.append({**obs, "camera_info": {**ci, self.slot: slot_v}})
        return self._policy.predict_batch(out, case_ids, gens, eval_seed=eval_seed)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)


def project_base_point_to_camera(
    point_base: np.ndarray, cam_entry: dict[str, Any], min_depth_m: float = 0.02
) -> tuple[float, float, float, bool]:
    """Project robot-base 3D point into OpenCV pixels ``(u, v, z_cam, in_fov)``."""
    c2b = np.asarray(cam_entry["cam2base_cv"], dtype=np.float64)
    pc = c2b[:3, :3].T @ (np.asarray(point_base, dtype=np.float64) - c2b[:3, 3])
    z = float(pc[2])
    if z <= 1e-9:
        return (math.nan, math.nan, z, False)
    fx, fy, cx, cy = (float(x) for x in cam_entry["intrinsics"])
    w, h = float(cam_entry["image_size"][0]), float(cam_entry["image_size"][1])
    u, v = fx * float(pc[0]) / z + cx, fy * float(pc[1]) / z + cy
    return (u, v, z, (z > min_depth_m) and (0.0 <= u < w) and (0.0 <= v < h))


class WristAcquisitionPolicyWrapper:
    """Wrapper tracking per-episode wrist FOV entry and min EE-to-target distance."""

    def __init__(
        self,
        policy: Any,
        target_pos_base_fn: Callable[[str], np.ndarray],
        min_depth_m: float = 0.02,
    ) -> None:
        self._policy, self._tgt_fn = policy, target_pos_base_fn
        self.min_depth_m, self.stats = float(min_depth_m), {}

    def predict_batch(
        self,
        obs_list: list[dict[str, Any]],
        case_ids: list[str],
        gens: list[int],
        eval_seed: int = 0,
    ) -> np.ndarray:
        """Record wrist observability on each policy step before delegating."""
        for obs, cid, gen in zip(obs_list, case_ids, gens, strict=True):
            rec = self.stats.setdefault(
                cid,
                {
                    "wrist_acquired": False,
                    "first_wrist_gen": None,
                    "min_ee_to_target_m": None,
                },
            )
            tgt = np.asarray(self._tgt_fn(cid), dtype=np.float64)
            ee = obs.get("ee_pose_base")
            if isinstance(ee, dict) and ee.get("pos") is not None:
                d = round(float(np.linalg.norm(np.asarray(ee["pos"], float) - tgt)), 4)
                if rec["min_ee_to_target_m"] is None or d < rec["min_ee_to_target_m"]:
                    rec["min_ee_to_target_m"] = d
            wc = (obs.get("camera_info") or {}).get("left_wrist_0_rgb")
            if (
                wc
                and not rec["wrist_acquired"]
                and project_base_point_to_camera(tgt, wc, self.min_depth_m)[3]
            ):
                rec["wrist_acquired"], rec["first_wrist_gen"] = True, int(gen)
        return self._policy.predict_batch(obs_list, case_ids, gens, eval_seed=eval_seed)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)


def summarize_stress_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate strict success, wrist acquisition, post-wrist success, and buckets."""
    n = len(records)
    ok = sum(r["metrics"]["strict_success"] for r in records)
    acq = [r for r in records if r["wrist"]["wrist_acquired"]]
    acq_ok = sum(r["metrics"]["strict_success"] for r in acq)
    pre = sum(
        not r["metrics"]["strict_success"] and not r["wrist"]["wrist_acquired"]
        for r in records
    )
    ci = contract.wilson_ci(ok, n)
    return {
        "trials": n,
        "strict_success": ok,
        "strict_success_rate": _rate(ok, n),
        "wilson_95_ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
        "wrist_acquired_count": len(acq),
        "wrist_acquisition_rate": _rate(len(acq), n),
        "post_wrist_strict_success_rate": _rate(acq_ok, len(acq)),
        "pre_wrist_fail_count": pre,
        "failure_buckets": dict(
            Counter(r["metrics"]["failure_bucket"] for r in records)
        ),
    }


def apply_maniskill_elevation(env: Any, *, seed: int, target_dz_cm: float) -> Any:
    """Reset ManiSkill3 with static pedestal (dz > 0) or lowered table (dz < 0)."""
    import sapien
    from mani_skill.utils.building import actors

    if getattr(env, "_rlinf_elevation_applied", False):
        raise RuntimeError(
            "apply_maniskill_elevation is single-use per env instance; create a fresh env"
        )
    dz = float(target_dz_cm) / 100.0
    if dz > 0.0:
        actors.build_box(
            env.unwrapped.scene,
            [0.28, 0.32, dz / 2.0],
            [0.55, 0.55, 0.55, 1.0],
            "elevation_pedestal",
            body_type="static",
            initial_pose=sapien.Pose(p=[0.0, 0.0, dz / 2.0]),
        )
    out = env.reset(seed=int(seed))
    if dz != 0.0:
        objs = list(env.unwrapped.obj_actors) + (
            [env.unwrapped.table_scene.table] if dz < 0.0 else []
        )
        for a in objs:
            p, q = (
                a.pose.p[0].detach().cpu().numpy(),
                a.pose.q[0].detach().cpu().numpy(),
            )
            a.set_pose(sapien.Pose(p=[float(p[0]), float(p[1]), float(p[2]) + dz], q=q))
    env._rlinf_elevation_applied = True
    return out


class _ElevatedEnvProxy:
    def __init__(self, env: Any, dz_cm: float) -> None:
        self._env, self._dz_cm = env, float(dz_cm)

    def reset(self, *, seed: int | None = None, **kw: Any) -> Any:
        if self._dz_cm == 0.0:
            return self._env.reset(seed=seed, **kw)
        return apply_maniskill_elevation(
            self._env, seed=seed or 0, target_dz_cm=self._dz_cm
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def run_stress_ms3(**kw: Any) -> dict[str, Any]:
    """Run ManiSkill3 calibration/elevation stress suite with wrist FOV tracking."""
    from evaluations.vla_sim.policy import load_vla_sim_policy

    panel = json.loads(Path(kw["panel"]).read_text("utf-8"))
    sha = contract.verify_panel_digest(panel, expected_env="maniskill3")
    suite, dz_cm = kw.get("suite", "all"), float(kw.get("target_dz_cm", 0.0))
    cases = [c for c in panel["cases"] if suite in ("all", c["suite"])][
        : kw.get("limit")
    ]
    act: dict[str, Any] = {}

    def _tgt(_cid: str) -> np.ndarray:
        _, _, _, _, rp, rr = maniskill_env._get_ms_state(act["env"])
        tw = (
            act["env"]
            .unwrapped.obj_actors[act["t_idx"]]
            .pose.p[0]
            .detach()
            .cpu()
            .numpy()
        )
        return rr.T @ (tw.astype(np.float64) - rp)

    ww = None
    if not kw.get("oracle", False):
        if not kw.get("model"):
            raise ValueError("--model is required unless --oracle is set")
        base = load_vla_sim_policy(
            model_path=kw["model"],
            ref_assets_path=kw.get("ref_assets"),
            backbone_model_path=kw.get("backbone_model_path"),
            precision="bf16",
        )
        runner._assert_policy_contract(base)
        cal = CalibPerturbPolicyWrapper(
            base,
            kw.get("calib_rot_deg", 0.0),
            kw.get("calib_trans_cm", 0.0),
            kw.get("calib_seed", 0),
        )
        ww = WristAcquisitionPolicyWrapper(cal, _tgt)

    orig, recs = maniskill_env._make_single_episode_env, []

    def _fac(case: dict[str, Any], **fkw: Any) -> Any:
        env = orig(case, **fkw)
        act["env"], act["t_idx"] = env, int(case["target_idx"])
        return _ElevatedEnvProxy(env, dz_cm)

    maniskill_env._make_single_episode_env = _fac
    try:
        for c in cases:
            m, meta, _ = maniskill_env.run_maniskill_episode(
                c,
                policy=ww,
                oracle=bool(kw.get("oracle", False)),
                state_mode=kw.get("state_mode", "real_qpos"),
                camera_view=kw.get("camera_view", "native"),
                robot_uid=kw.get("robot_uid", maniskill_env.DEFAULT_ROBOT_UID),
                max_steps=int(kw.get("max_steps", 300)),
                eval_seed=int(kw.get("eval_seed", 0)),
            )
            w = (ww.stats.get(c["case_id"]) if ww else None) or {
                "wrist_acquired": False,
                "first_wrist_gen": None,
                "min_ee_to_target_m": None,
            }
            md = m.min_tcp_target_dist_m
            if md is not None and (
                w["min_ee_to_target_m"] is None or md < w["min_ee_to_target_m"]
            ):
                w["min_ee_to_target_m"] = md
            recs.append(
                {
                    "meta": {**meta, "target_dz_cm": dz_cm},
                    "metrics": dataclasses.asdict(m),
                    "wrist": w,
                }
            )
    finally:
        maniskill_env._make_single_episode_env = orig

    rep = {
        "env": "maniskill3",
        "panel_path": str(kw["panel"]),
        "panel_sha256": sha,
        "suite": suite,
        "camera_view": kw.get("camera_view", "native"),
        "calib_rot_deg": kw.get("calib_rot_deg", 0.0),
        "calib_trans_cm": kw.get("calib_trans_cm", 0.0),
        "calib_seed": kw.get("calib_seed", 0),
        "target_dz_cm": dz_cm,
        "summary": summarize_stress_records(recs),
        "cases": recs,
    }
    _save_json(Path(kw["out_json"]), rep)
    return rep


def score_brain_grounding(
    bbox_norm: tuple[float, float, float, float] | None,
    obj_uv_norm: dict[str, tuple[float, float]],
    target_object: str,
    image_wh: tuple[int, int] = (1, 1),
) -> dict[str, Any]:
    """Score Brain normalized bbox against all projected 2D object centers."""
    t_uv = obj_uv_norm.get(target_object)
    box_out, near, contains = None, None, False
    w_s, h_s = float(image_wh[0]), float(image_wh[1])
    if bbox_norm is not None and obj_uv_norm:
        x1, y1, x2, y2 = (float(v) for v in bbox_norm)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        near = min(
            obj_uv_norm,
            key=lambda k: math.hypot(
                (obj_uv_norm[k][0] - cx) * w_s, (obj_uv_norm[k][1] - cy) * h_s
            ),
        )
        contains = bool(t_uv and x1 <= t_uv[0] <= x2 and y1 <= t_uv[1] <= y2)
        box_out = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
    return {
        "bbox_norm": box_out,
        "nearest_object": near,
        "brain_nearest_is_target": near == target_object,
        "brain_box_contains_target": contains,
        "target_uv_norm": [round(t_uv[0], 4), round(t_uv[1], 4)] if t_uv else None,
    }


def summarize_libero_chain(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-suite Brain grounding rates cross-tabulated with lift outcomes."""

    def _cnt(sub: list[dict[str, Any]]) -> dict[str, int]:
        ms = [r["eval_metrics"] for r in sub if r.get("eval_metrics")]
        return {
            "trials": len(sub),
            "eval_matched": len(ms),
            "strict_success": sum(bool(m.get("strict_success")) for m in ms),
            "wrong_object_lifted": sum(
                bool(m.get("wrong_object_lift"))
                or m.get("failure_detail") == "wrong_object_lifted"
                for m in ms
            ),
            "approached_distractor": sum(
                m.get("failure_bucket") == "wrong_target"
                and not (
                    bool(m.get("wrong_object_lift"))
                    or m.get("failure_detail") == "wrong_object_lifted"
                )
                for m in ms
            ),
            "grasp_slip": sum(m.get("failure_bucket") == "grasp_slip" for m in ms),
            "approach_miss": sum(
                m.get("failure_bucket") == "approach_miss" for m in ms
            ),
            "sim_or_policy_error": sum(
                m.get("failure_bucket") == "sim_or_policy_error" for m in ms
            ),
        }

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not (n := len(sub)):
            return {"trials": 0}
        n_ok = [r for r in sub if r["grounding"]["brain_nearest_is_target"]]
        c_ok = [r for r in sub if r["grounding"]["brain_box_contains_target"]]
        res: dict[str, Any] = {
            "trials": n,
            "brain_valid_rate": _rate(
                sum(r["grounding"]["bbox_norm"] is not None for r in sub), n
            ),
            "brain_nearest_is_target_rate": _rate(len(n_ok), n),
            "brain_box_contains_target_rate": _rate(len(c_ok), n),
            "crosstab_by_nearest_target": {
                "target_nearest": _cnt(n_ok),
                "other_or_missing": _cnt(
                    [r for r in sub if not r["grounding"]["brain_nearest_is_target"]]
                ),
            },
            "crosstab_by_box_contains": {
                "contains_target": _cnt(c_ok),
                "misses_target": _cnt(
                    [r for r in sub if not r["grounding"]["brain_box_contains_target"]]
                ),
            },
        }
        if o_recs := [r for r in sub if r.get("oracle_metrics") is not None]:
            per_obj = {}
            for obj in sorted({r["target_object"] for r in o_recs}):
                osub = [r for r in o_recs if r["target_object"] == obj]
                ook = sum(r["oracle_metrics"]["strict_success"] for r in osub)
                per_obj[obj] = {
                    "trials": len(osub),
                    "strict_success": ook,
                    "strict_success_rate": _rate(ook, len(osub)),
                }
            res["oracle_strict_success_rate"] = _rate(
                sum(r["oracle_metrics"]["strict_success"] for r in o_recs), len(o_recs)
            )
            res["oracle_per_object"] = per_obj
        return res

    suites = sorted({r["suite"] for r in records})
    return {
        "overall": _agg(records),
        "per_suite": {s: _agg([r for r in records if r["suite"] == s]) for s in suites},
    }


def run_audit_libero_chain(**kw: Any) -> dict[str, Any]:
    """Audit LIBERO grounding-to-lift chain across panel frames and optional oracle."""
    from evaluations.vla_sim.geo_dit_policy import BrainBboxClient

    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    panel = json.loads(Path(kw["panel"]).read_text("utf-8"))
    sha = contract.verify_panel_digest(panel, expected_env="libero")
    cases = panel["cases"][: kw.get("limit")]
    cv, r_uid = (
        kw.get("camera_view", "native"),
        kw.get("robot_uid", libero_robotiq_gripper.LIBERO_PANDA_UID),
    )
    ev_p, bx_p = kw.get("eval_json"), kw.get("bbox_json")
    ev_map: dict[str, Any] = {}
    if ev_p:
        ev_doc = json.loads(Path(ev_p).read_text("utf-8"))
        for k, expected in (
            ("env", "libero"),
            ("panel_sha256", sha),
            ("camera_view", cv),
            ("robot_uid", r_uid),
        ):
            actual = ev_doc.get(k)
            if actual is not None and actual != expected:
                raise ValueError(
                    f"--eval-json {k} mismatch: got {actual!r}, expected {expected!r}"
                )
        ev_map = {r["meta"]["case_id"]: r["metrics"] for r in ev_doc.get("cases", [])}
    pre_bx = json.loads(Path(bx_p).read_text("utf-8")) if bx_p else {}
    b_url = str(kw.get("brain_url", ""))
    brain = (
        BrainBboxClient(b_url, model=str(kw.get("brain_model", "qwen3-vl-4b")))
        if b_url
        else None
    )
    grp_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for c in cases:
        grp_map.setdefault((c["suite"], int(c["task_id"])), []).append(c)

    recs: list[dict[str, Any]] = []
    for (suite, tid), grp in grp_map.items():
        inits = benchmark.get_benchmark_dict()[suite]().get_task_init_states(tid)
        env = libero_env._make_libero_env(
            os.path.join(get_libero_path("bddl_files"), grp[0]["bddl_rel"]),
            robot_uid=r_uid,
        )
        imgs, prompts, cids, uvms, whs = [], [], [], [], []
        try:
            for c in grp:
                obs = libero_env._reset_libero_episode(
                    env,
                    seed=tid * 100 + int(c["init_idx"]),
                    init_state=inits[int(c["init_idx"])],
                    robot_uid=r_uid,
                    camera_view=cv,
                )
                sim = env.env.sim
                bid = sim.model.body_name2id("robot0_base")
                ext = np.ascontiguousarray(obs["agentview_image"][::-1])
                h_i, w_i = int(ext.shape[0]), int(ext.shape[1])
                cam = libero_env._get_libero_camera_info(env, w_i, h_i)["base_0_rgb"]
                bp, br = (
                    sim.data.body_xpos[bid].astype(float),
                    sim.data.body_xmat[bid].reshape(3, 3).astype(float),
                )
                uvm = {}
                for name in c["all_objects"]:
                    u, v, z_c, _ = project_base_point_to_camera(
                        br.T @ (libero_env._get_libero_body_pos(env, name) - bp), cam
                    )
                    if z_c > 0.02 and math.isfinite(u) and math.isfinite(v):
                        uvm[name] = (u / float(w_i), v / float(h_i))
                imgs.append(ext)
                prompts.append(c["prompt"])
                cids.append(c["case_id"])
                uvms.append(uvm)
                whs.append((w_i, h_i))
        finally:
            env.close()
        boxes = (
            brain.resolve_batch(imgs, prompts, cids, [0] * len(cids))
            if brain
            else [tuple(pre_bx[k]) if pre_bx.get(k) else None for k in cids]
        )
        for c, box, uvm, wh in zip(grp, boxes, uvms, whs, strict=True):
            om = (
                dataclasses.asdict(
                    libero_env.run_libero_episode(
                        c, oracle=True, camera_view=cv, robot_uid=r_uid
                    )[0]
                )
                if kw.get("run_oracle")
                else None
            )
            recs.append(
                {
                    "case_id": c["case_id"],
                    "suite": c["suite"],
                    "target_object": c["target_object"],
                    "prompt": c["prompt"],
                    "grounding": score_brain_grounding(
                        box, uvm, c["target_object"], image_wh=wh
                    ),
                    "eval_metrics": ev_map.get(c["case_id"]),
                    "oracle_metrics": om,
                }
            )

    rep = {
        "env": "libero",
        "panel_path": str(kw["panel"]),
        "panel_sha256": sha,
        "eval_json": str(ev_p) if ev_p else None,
        "camera_view": cv,
        "robot_uid": r_uid,
        "summary": summarize_libero_chain(recs),
        "cases": recs,
    }
    _save_json(Path(kw["out_json"]), rep)
    return rep


def main() -> int:
    """CLI entrypoint for ``stress-ms3`` and ``audit-libero-chain``."""
    ap = argparse.ArgumentParser(description="Cross-sim stress & LIBERO chain audit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ms, p_lb = sub.add_parser("stress-ms3"), sub.add_parser("audit-libero-chain")
    p_ms.set_defaults(fn=run_stress_ms3)
    p_lb.set_defaults(fn=run_audit_libero_chain)
    for p in (p_ms, p_lb):
        p.add_argument("--panel", type=Path, required=True)
        p.add_argument("--out-json", type=Path, required=True)
        p.add_argument(
            "--camera-view", choices=("native", "d18_aligned"), default="native"
        )
        p.add_argument("--limit", type=int, default=None)
    for f, t, d in (
        ("--model", str, None),
        ("--ref-assets", Path, None),
        ("--backbone-model-path", Path, None),
        ("--calib-rot-deg", float, 0.0),
        ("--calib-trans-cm", float, 0.0),
        ("--calib-seed", int, 0),
        ("--target-dz-cm", float, 0.0),
        ("--eval-seed", int, 0),
        ("--max-steps", int, 300),
    ):
        p_ms.add_argument(f, type=t, default=d)
    p_ms.add_argument("--oracle", action="store_true")
    p_ms.add_argument(
        "--suite", choices=("all", "single_cube", "multi_object_daily"), default="all"
    )
    p_ms.add_argument(
        "--state-mode",
        choices=("real_qpos", "mask_arm_qpos", "mask_all_state"),
        default="real_qpos",
    )
    p_ms.add_argument(
        "--robot-uid",
        choices=maniskill_env.SUPPORTED_ROBOT_UIDS,
        default=maniskill_env.DEFAULT_ROBOT_UID,
    )
    for f, t, d in (
        ("--eval-json", Path, None),
        ("--bbox-json", Path, None),
        ("--brain-url", str, os.environ.get("RLINF_BRAIN_VLLM_URL", "")),
        ("--brain-model", str, os.environ.get("RLINF_BRAIN_MODEL", "qwen3-vl-4b")),
    ):
        p_lb.add_argument(f, type=t, default=d)
    p_lb.add_argument(
        "--robot-uid",
        choices=libero_robotiq_gripper.LIBERO_SUPPORTED_ROBOT_UIDS,
        default=libero_robotiq_gripper.LIBERO_PANDA_UID,
    )
    p_lb.add_argument("--run-oracle", action="store_true")
    ns = vars(ap.parse_args())
    ns.pop("cmd")
    ns.pop("fn")(**ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
