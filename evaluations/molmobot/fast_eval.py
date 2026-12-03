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

"""Unified high-throughput multi-GPU batched evaluator for MolmoBot, D13-hard, and Push."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path("/mnt/public/daibo")
PICKUP = BASE / "pickup"


def _resolve_repo_root() -> Path:
    env_repo = os.environ.get("RLINF_REPO")
    if env_repo:
        return Path(env_repo).resolve()
    local_root = Path(__file__).resolve().parents[2]
    if (local_root / "rlinf").is_dir():
        return local_root
    return (PICKUP / "rlinf").resolve()


REPO = _resolve_repo_root()
RT = BASE / "runtime/franka_sft_official_20261106"
NATIVE = BASE / "results/franka_matched_contract_sft_20261107/nxb_eval_runtime"
SMOKE = BASE / "results/pickup_standard_eval_smoke_20261123T172922"
PRIOR = BASE / "results/pickup_reset_approach_loop_20261122"
FA2 = BASE / "experiments/pi05_action_space_20261115/fa2_candidate/packages"
DEFAULT_GEOMETRY = (
    BASE / "robot-data-pipeline/workflows/qtarget/molmo_gripper_geometry.npz"
)
FALLBACK_GEOMETRY = PICKUP / "data-generation/fixed-scene/molmo_gripper_geometry.npz"

PUSH_MIN_DISP_M = 0.07
PUSH_MAX_ZONE_DIST_M = 0.055
PUSH_MAX_SURFACE_DZ_M = 0.025
PUSH_AXES_ORDER = ("unseen_asset", "unseen_zone", "height_pad", "unseen_cam")


def _configure_runtime_env() -> None:
    """Populate PYTHONPATH and offline caches before importing MolmoSpaces/OpenPI/Torch."""
    extra_paths = [
        str(PICKUP / "data-generation/push-to-target"),
        str(PICKUP / "data-generation/fixed-scene"),
        str(BASE / "results/pickup864_wrist_geometry_20261124/wrist_alignment/runtime"),
        str(
            PICKUP
            / "data-generation/paired-native-sources/pickup_matched_native_pilot_20261123"
        ),
        str(
            PICKUP
            / "data-generation/paired-native-sources/pickup_matched_native_scale_20261123/conversion/teacher"
        ),
        str(BASE / "robot-data-pipeline/workflows/qtarget"),
        str(REPO),
        str(REPO / "dependency_overlay"),
        str(PICKUP / "data-generation/molmospaces"),
        str(PRIOR / "dual_reset/sim_overlay"),
        str(BASE / "results/molmobot_rlinf_e2e_20261115/overlay"),
        str(NATIVE / "overlay"),
        str(FA2),
        str(RT / "overlay"),
        str(RT / "sources/MolmoBot"),
        str(RT / "sources/openpi/src"),
        str(RT / "sources/openpi/packages/openpi-client/src"),
        str(RT / "sources/lerobot"),
    ]
    for path in reversed(extra_paths):
        if path not in sys.path:
            sys.path.insert(0, path)

    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "0")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OPENPI_DATA_HOME", str(RT / "openpi_cache"))
    os.environ.setdefault("HF_HOME", str(RT / "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NLTK_DATA", str(NATIVE / "nltk_data"))
    os.environ.setdefault("MLSPACES_ASSETS_DIR", str(SMOKE / "franka_assets"))
    os.environ.setdefault(
        "MLSPACES_DOWNLOAD_EXTRACT_ALL_SCENES_OBJECTS_GRASPS", "False"
    )
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def parse_gpus(raw: str) -> list[int]:
    gpus = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not gpus or any(g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError(f"Expected distinct nonnegative GPU IDs, got {raw!r}")
    return gpus


def wait_for_free_gpus(gpu_ids: list[int], idle_memory_mib: int) -> None:
    """Block cleanly until every assigned physical GPU is below the memory threshold."""
    while True:
        usage = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={','.join(map(str, gpu_ids))}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        used = [int(x.strip()) for x in usage if x.strip()]
        if len(used) != len(gpu_ids):
            raise RuntimeError(
                f"Expected {len(gpu_ids)} nvidia-smi readings for {gpu_ids}, got {used}"
            )
        if all(mib <= idle_memory_mib for mib in used):
            return
        print(
            f"[fast_eval] Waiting for GPUs {gpu_ids} <= {idle_memory_mib} MiB (current={used})",
            flush=True,
        )
        time.sleep(30)


def _resolve_geometry(geometry: Path | None) -> Path:
    if geometry is not None:
        return geometry.resolve(strict=True)
    if DEFAULT_GEOMETRY.is_file():
        return DEFAULT_GEOMETRY.resolve()
    return FALLBACK_GEOMETRY.resolve(strict=True)


def _trace_metrics(trace_path: Path) -> tuple[float, int | None, int]:
    """Compute exact minimum TCP-target distance and first contact tick from native trace."""
    min_dist = math.inf
    first_contact: int | None = None
    count = 0
    with trace_path.open("r") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["step"] != count - 1:
                raise ValueError(f"Nonconsecutive native trace step at {trace_path}")
            tcp = [axis[3] for axis in row["tcp_world"][:3]]
            target = [axis[3] for axis in row["object_pose"][:3]]
            min_dist = min(min_dist, math.dist(tcp, target))
            if first_contact is None and row["robot_contact"]:
                first_contact = int(row["step"])
    return min_dist, first_contact, count


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _resolve_push_axes_order(keys: Any) -> list[str]:
    key_list = list(keys)
    ordered = [ax for ax in PUSH_AXES_ORDER if ax in key_list]
    ordered.extend(ax for ax in key_list if ax not in PUSH_AXES_ORDER)
    return ordered


def _load_policy(
    model_dir: Path,
    geometry_path: Path,
    num_steps: int,
    attention_backend: str,
) -> tuple[Any, dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load CanonicalQtargetPi0 once on cuda:0 and return (model, qtarget_assets, geometry)."""
    import torch
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi import get_model
    from rlinf.models.embodiment.openpi.qtarget import load_qtarget_assets

    ckpt = model_dir.resolve()
    assets = load_qtarget_assets(ckpt, None)
    if assets is None:
        raise FileNotFoundError(f"Missing canonical_qtarget.json under {ckpt}")
    norm = assets["normalization"]
    action_horizon = int(norm["action_horizon"])
    action_dim = int(norm["action_dim"])
    representation = norm.get("model_adapter", {}).get(
        "action_representation", "absolute"
    )
    time_grid = norm.get("time_grid")
    if time_grid is not None:
        action_chunk = 15 if action_horizon == 16 else action_horizon
    else:
        action_chunk = action_horizon

    cfg = OmegaConf.create(
        {
            "model_path": str(ckpt),
            "precision": "bf16",
            "pi05": True,
            "num_steps": int(num_steps),
            "num_action_chunks": action_chunk,
            "action_dim": action_dim,
            "openpi": {
                "task": "eval",
                "config_name": "molmobot_pickup",
                "action_horizon": action_horizon,
                "action_chunk": action_chunk,
                "action_env_dim": action_dim,
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "max_token_len": 200,
                "discrete_state_input": True,
                "attention_backend": attention_backend,
                "torch_compile": False,
                "use_wrist_image": True,
                "gripper_geometry_path": str(geometry_path.resolve()),
            },
        }
    )
    model = get_model(cfg).to(torch.device("cuda:0")).eval()
    with np.load(geometry_path, allow_pickle=False) as table:
        geometry = (
            table["angle"].copy(),
            table["left_inner_x"].copy(),
            table["right_inner_x"].copy(),
        )
    meta = {
        "assets": assets,
        "action_horizon": action_horizon,
        "action_dim": action_dim,
        "model_action_dim": int(model.action_dim),
        "representation": representation,
        "crop_mode": str(assets.get("image_crop_mode", "default")),
    }
    return model, meta, geometry


def _gripper_width(
    angles: np.ndarray, geometry: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> float:
    grid, left, right = geometry
    return float(
        np.maximum(
            np.interp(angles[1], grid, right) - np.interp(angles[0], grid, left),
            0.0,
        )
    )


def _deterministic_push_case_seed(case_id: str) -> int:
    return zlib.crc32(case_id.encode("utf-8")) & 0x7FFFFFFF


def _env_child_main(
    conn: Any,
    slot_idx: int,
    gpu_id: int,
    mode: str,
    max_steps: int,
    cams: int,
    ee_controller: str,
    preview_dir: str | None,
) -> None:
    """Persistent MuJoCo + EGL subprocess handling resets and steps for one env slot."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    _configure_runtime_env()

    if mode == "molmobot":
        from rlinf.envs.sim.molmobot.episode import MolmoBotEpisode
    else:
        from collect_fr3_multiscene_variant import VariantAlignedEpisode

    ep = None
    temp_trace_dir = tempfile.TemporaryDirectory(prefix=f"fast_eval_trace_s{slot_idx}_")
    state: dict[str, Any] = {}

    def _build_obs_payload(obs: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "primary_image": obs["primary_image"],
            "wrist_image": obs["wrist_image"],
            "qpos_arm7": np.asarray(obs["qpos_arm7"], dtype=np.float32),
            "qpos_gripper2": np.asarray(obs["qpos_gripper2"], dtype=np.float32),
            "task": obs["task"],
        }
        if mode == "push" or (mode == "d13_hard" and cams == 3):
            payload["aux_image"] = ep.render_auxiliary_image()
        return payload

    def _finalize_record(
        info: dict[str, Any],
        *,
        policy_action_failure: Any = None,
        qacc_bad: bool = False,
    ) -> dict[str, Any]:
        task = state["task"]
        row = task["row"]
        elapsed = time.perf_counter() - state["t0"]
        gens = state["gens"]

        if mode == "molmobot":
            trial_path_str = task.get("trial_output_path")
            trace_path_str = task.get("trace_path")
            min_dist = None
            first_contact = None
            if trace_path_str is not None:
                tp = Path(trace_path_str)
                min_dist, first_contact, trace_len = _trace_metrics(tp)
                if trace_len != int(info["step"]) + 1:
                    raise RuntimeError(
                        f"Trace length mismatch for {row['id']}: trace={trace_len}, step={info['step']}"
                    )
            trial_record = {
                **info,
                "env_id": slot_idx,
                "manifest_path": str(Path(row["manifest_path"]).resolve()),
                "seed": int(task["seed"]),
                "status": "complete",
                "model_generations": gens,
            }
            if trial_path_str is not None:
                _atomic_write_json(Path(trial_path_str), trial_record)
            return {
                **trial_record,
                "group": task["group"],
                **({"_panel_idx": task["panel_idx"]} if "panel_idx" in task else {}),
                "minimum_tcp_target_distance_m": min_dist,
                "first_target_contact_tick": first_contact,
                "wall_s": round(elapsed, 2),
                "gpu_id": gpu_id,
            }

        if mode == "d13_hard":
            tp = Path(state["trace_path"])
            min_dist, first_contact, trace_len = _trace_metrics(tp)
            if trace_len != int(info["step"]) + 1:
                raise RuntimeError(
                    f"Trace length mismatch for {row['id']}: trace={trace_len}, step={info['step']}"
                )
            if tp.exists():
                tp.unlink()
            return {
                **info,
                "id": row["id"],
                "group": task["group"],
                "asset_id": row["asset_id"],
                "category": row["category"],
                "workcell": row.get("workcell"),
                "table_z_offset_m": row.get("table_z_offset_m"),
                "has_pad": bool(row.get("support_pad")),
                "num_distractors": len(row.get("distractors", [])),
                "minimum_tcp_target_distance_m": float(min_dist),
                "first_target_contact_tick": first_contact,
                "approach_10cm": bool(min_dist <= 0.10),
                "correct_target_contact": bool(first_contact is not None),
                "lift_5cm": bool(info["max_lift_m"] >= 0.05),
                "strict_success": bool(info["strict_success"]),
                "policy_action_failure": bool(info.get("policy_action_failure")),
                "simulation_failure": bool(info.get("simulation_failure")),
                "model_generations": gens,
                "wall_s": round(elapsed, 2),
                "gpu_id": gpu_id,
            }

        # Push-to-Target finalization
        if state["preview_frames"] is not None:
            pri_end, wri_end = ep._render_images()
            aux_end = ep.render_auxiliary_image()
            state["preview_frames"].append((ep._step, pri_end, wri_end, aux_end))

        obj_start_pos = state["obj_start_pos"]
        zone_xy = state["zone_xy"]
        obj_final_pos = ep._target.position.copy()
        disp_xy = float(np.linalg.norm(obj_final_pos[:2] - obj_start_pos[:2]))
        final_zone_dist = float(np.linalg.norm(obj_final_pos[:2] - zone_xy))
        surface_dz = abs(float(obj_final_pos[2] - obj_start_pos[2]))
        on_surface = surface_dz <= PUSH_MAX_SURFACE_DZ_M

        wrong_obj_moved = []
        for dn, p0 in state["dist_start"].items():
            dobj = ep._env.object_managers[0].get_object_by_name(dn)
            if float(np.linalg.norm(dobj.position[:2] - p0[:2])) > 0.05:
                wrong_obj_moved.append(dn)

        zones_meta = row.get("zones", [])
        wrong_zone_dist = None
        entered_wrong_zone = False
        if len(zones_meta) > 1:
            z1_xy = np.asarray(zones_meta[1]["center_xy"], dtype=np.float64)
            wrong_zone_dist = float(np.linalg.norm(obj_final_pos[:2] - z1_xy))
            entered_wrong_zone = bool(
                wrong_zone_dist <= PUSH_MAX_ZONE_DIST_M and disp_xy >= PUSH_MIN_DISP_M
            )

        ever_in_zone = state["ever_in_zone"]
        success = bool(
            policy_action_failure is None
            and not qacc_bad
            and disp_xy >= PUSH_MIN_DISP_M
            and final_zone_dist <= PUSH_MAX_ZONE_DIST_M
            and on_surface
            and not wrong_obj_moved
        )
        if success:
            failure_mode = "success"
        elif policy_action_failure is not None:
            kind = policy_action_failure.get("kind", "unknown")
            failure_mode = f"policy_action_failure:{kind}"
        elif qacc_bad:
            failure_mode = "mujoco_badqacc"
        elif not on_surface:
            failure_mode = "fell_off_surface"
        elif wrong_obj_moved:
            failure_mode = "distractor_moved"
        elif entered_wrong_zone:
            failure_mode = "wrong_zone"
        elif ever_in_zone:
            failure_mode = "left_zone_after_reaching"
        elif disp_xy < PUSH_MIN_DISP_M:
            failure_mode = "no_push_motion" if disp_xy < 0.02 else "insufficient_disp"
        else:
            failure_mode = "missed_zone"

        preview_npz_path = None
        if state["preview_frames"]:
            frames = state["preview_frames"]
            n_f = len(frames)
            picks = [0, n_f // 2, n_f - 1]
            preview_npz = Path(preview_dir) / f"{row['id']}.npz"
            np.savez_compressed(
                preview_npz,
                step_nums=np.asarray([frames[i][0] for i in picks], dtype=np.int32),
                primary=np.stack([frames[i][1] for i in picks]),
                wrist=np.stack([frames[i][2] for i in picks]),
                aux=np.stack([frames[i][3] for i in picks]),
            )
            preview_npz_path = str(preview_npz)

        return {
            "id": row["id"],
            "eval_axis": row["eval_axis"],
            "workcell": row["workcell"],
            "task_description": row["task_description"],
            "zone_color": row["zone_color"],
            "n_zones": len(zones_meta),
            "n_distractors": len(state["dist_start"]),
            "on_pad": bool(row.get("on_pad", False)),
            "success": success,
            "failure_mode": failure_mode,
            "ever_in_zone": bool(ever_in_zone),
            "disp_xy_m": disp_xy,
            "max_disp_xy_m": state["max_disp_xy"],
            "final_zone_dist_m": final_zone_dist,
            "min_zone_dist_m": state["min_zone_dist"],
            "wrong_zone_dist_m": wrong_zone_dist,
            "surface_dz_m": surface_dz,
            "on_surface": bool(on_surface),
            "wrong_object_moved": wrong_obj_moved,
            "init_tcp_obj_dist_m": state["init_tcp_obj_dist"],
            "min_tcp_obj_dist_m": state["min_tcp_obj_dist"],
            "tcp_travel_m": state["tcp_travel_m"],
            "executed_steps": int(ep._step),
            "chunks_executed": gens,
            "qacc_bad": qacc_bad,
            "policy_action_failure": policy_action_failure,
            "first_action_stats": state["first_action_stats"],
            "elapsed_seconds": elapsed,
            "gpu_id": gpu_id,
            **({"_preview_npz": preview_npz_path} if preview_npz_path else {}),
        }

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break

            if cmd == "reset":
                task = payload
                row = task["row"]
                seed = int(task["seed"])
                wrist_view = task.get("wrist_view")
                t0 = time.perf_counter()

                if mode == "molmobot":
                    if ep is None:
                        ep = MolmoBotEpisode(
                            row["manifest_path"],
                            gpu_id,
                            max_native_steps=max_steps,
                            ee_controller=ee_controller,
                            wrist_view=wrist_view,
                        )
                    elif ep._wrist_view != wrist_view:
                        ep.close()
                        ep = MolmoBotEpisode(
                            row["manifest_path"],
                            gpu_id,
                            max_native_steps=max_steps,
                            ee_controller=ee_controller,
                            wrist_view=wrist_view,
                        )
                    options: dict[str, Any] = {
                        "case_manifest_path": row["manifest_path"]
                    }
                    if task.get("trace_path") is not None:
                        options["trace_path"] = task["trace_path"]
                    obs, info = ep.reset(seed=seed, options=options)
                    state = {"task": task, "t0": t0, "gens": 0}
                else:
                    if ep is not None:
                        ep.close()
                        ep = None
                    ep = VariantAlignedEpisode(
                        row["manifest_path"],
                        egl_device_id=gpu_id,
                        max_native_steps=max_steps,
                        camera_perturbation=row.get("camera_perturbation"),
                        visual_randomization=row.get("visual_randomization"),
                        table_z_delta=row.get("table_z_delta_m"),
                        support_pad=row.get("support_pad"),
                        texture_binding=row.get("texture_binding"),
                    )
                    ep.ee_controller = ee_controller
                    if mode == "d13_hard":
                        trace_path = Path(temp_trace_dir.name) / f"{row['id']}.jsonl"
                        if trace_path.exists():
                            trace_path.unlink()
                        obs, info = ep.reset(
                            seed=seed, options={"trace_path": str(trace_path)}
                        )
                        state = {
                            "task": task,
                            "t0": t0,
                            "gens": 0,
                            "trace_path": str(trace_path),
                        }
                    else:
                        obs, info = ep.reset(seed=0)
                        qacc_warn = ep._data.warning[
                            ep._mujoco.mjtWarning.mjWARN_BADQACC
                        ]
                        obj_start_pos = ep._target.position.copy()
                        zone_xy = np.asarray(row["target_zone_xy"], dtype=np.float64)
                        dist_names = [
                            d["object_name"] for d in row.get("distractors", [])
                        ]
                        dist_start = {
                            dn: ep._env.object_managers[0]
                            .get_object_by_name(dn)
                            .position.copy()
                            for dn in dist_names
                        }
                        prev_tcp = (
                            ep._view.get_move_group("arm")
                            .leaf_frame_to_world[:3, 3]
                            .copy()
                        )
                        init_tcp_obj = float(np.linalg.norm(prev_tcp - obj_start_pos))
                        state = {
                            "task": task,
                            "t0": t0,
                            "gens": 0,
                            "qacc_warn": qacc_warn,
                            "init_badqacc": int(qacc_warn.number),
                            "obj_start_pos": obj_start_pos,
                            "zone_xy": zone_xy,
                            "dist_start": dist_start,
                            "prev_tcp": prev_tcp,
                            "init_tcp_obj_dist": init_tcp_obj,
                            "min_tcp_obj_dist": init_tcp_obj,
                            "tcp_travel_m": 0.0,
                            "min_zone_dist": float(
                                np.linalg.norm(obj_start_pos[:2] - zone_xy)
                            ),
                            "max_disp_xy": 0.0,
                            "ever_in_zone": False,
                            "first_action_stats": None,
                            "preview_frames": [] if preview_dir is not None else None,
                        }

                obs_payload = _build_obs_payload(obs)
                if mode == "push" and state["preview_frames"] is not None:
                    state["preview_frames"].append(
                        (
                            ep._step,
                            obs_payload["primary_image"],
                            obs_payload["wrist_image"],
                            obs_payload["aux_image"],
                        )
                    )
                conn.send(("reset_ok", {"obs": obs_payload, "info": info}))

            elif cmd == "step":
                action_chunk, invalid_failure = payload
                if invalid_failure is not None:
                    record = _finalize_record({}, policy_action_failure=invalid_failure)
                    conn.send(("done", record))
                    continue

                if mode == "push" and state["first_action_stats"] is None:
                    state["first_action_stats"] = {
                        "pos_norm_max": float(
                            np.max(np.linalg.norm(action_chunk[:, :3], axis=-1))
                        ),
                        "gripper_min": float(np.min(action_chunk[:, 9])),
                        "gripper_max": float(np.max(action_chunk[:, 9])),
                    }

                obs, _, terminated, truncated, info = ep.step(action_chunk)
                state["gens"] += 1

                if mode == "push":
                    tcp_now = (
                        ep._view.get_move_group("arm").leaf_frame_to_world[:3, 3].copy()
                    )
                    state["tcp_travel_m"] += float(
                        np.linalg.norm(tcp_now - state["prev_tcp"])
                    )
                    state["prev_tcp"] = tcp_now

                    obj_now = ep._target.position.copy()
                    obj_start_pos = state["obj_start_pos"]
                    zone_xy = state["zone_xy"]
                    state["min_tcp_obj_dist"] = min(
                        state["min_tcp_obj_dist"],
                        float(np.linalg.norm(tcp_now - obj_now)),
                    )
                    disp_now = float(np.linalg.norm(obj_now[:2] - obj_start_pos[:2]))
                    zdist_now = float(np.linalg.norm(obj_now[:2] - zone_xy))
                    surf_dz_now = abs(float(obj_now[2] - obj_start_pos[2]))
                    state["max_disp_xy"] = max(state["max_disp_xy"], disp_now)
                    state["min_zone_dist"] = min(state["min_zone_dist"], zdist_now)
                    if (
                        disp_now >= PUSH_MIN_DISP_M
                        and zdist_now <= PUSH_MAX_ZONE_DIST_M
                        and surf_dz_now <= PUSH_MAX_SURFACE_DZ_M
                    ):
                        state["ever_in_zone"] = True

                    qacc_bad = bool(
                        int(state["qacc_warn"].number) > state["init_badqacc"]
                        or not np.isfinite(ep._data.qacc).all()
                    )
                    p_fail = info.get("policy_action_failure")
                    if (
                        qacc_bad
                        or p_fail is not None
                        or terminated
                        or truncated
                        or ep._step >= max_steps
                    ):
                        record = _finalize_record(
                            info, policy_action_failure=p_fail, qacc_bad=qacc_bad
                        )
                        conn.send(("done", record))
                        continue
                else:
                    if terminated or truncated:
                        record = _finalize_record(info)
                        conn.send(("done", record))
                        continue

                obs_payload = _build_obs_payload(obs)
                if mode == "push" and state["preview_frames"] is not None:
                    state["preview_frames"].append(
                        (
                            ep._step,
                            obs_payload["primary_image"],
                            obs_payload["wrist_image"],
                            obs_payload["aux_image"],
                        )
                    )
                conn.send(("step_ok", {"obs": obs_payload, "info": info}))
            else:
                raise ValueError(f"Unknown child command: {cmd!r}")
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        if ep is not None:
            try:
                ep.close()
            except Exception:
                pass
        temp_trace_dir.cleanup()
        conn.close()


def _gpu_worker_main(
    gpu_id: int,
    tasks: list[dict[str, Any]],
    mode: str,
    model_dir: str,
    geometry_path: str,
    envs_per_gpu: int,
    cams: int,
    max_steps: int,
    num_steps: int,
    ee_controller: str,
    attention_backend: str,
    preview_dir: str | None,
) -> list[dict[str, Any]]:
    """Run one persistent policy instance on gpu_id driving up to B parallel env workers."""
    if not tasks:
        return []
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    _configure_runtime_env()

    import torch

    from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image

    t_load0 = time.perf_counter()
    model, meta, geometry = _load_policy(
        Path(model_dir), Path(geometry_path), num_steps, attention_backend
    )
    crop_mode = meta["crop_mode"]
    action_horizon = meta["action_horizon"]
    action_dim = meta["action_dim"]
    model_action_dim = meta["model_action_dim"]
    load_s = time.perf_counter() - t_load0
    print(
        f"[gpu={gpu_id}] Policy loaded in {load_s:.1f}s (mode={mode}, "
        f"attn={attention_backend}, cases={len(tasks)}, slots={min(envs_per_gpu, len(tasks))})",
        flush=True,
    )

    noise_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _cached_molmobot_noise(seeds: list[int], gens: list[int]) -> torch.Tensor:
        out = []
        for s, g in zip(seeds, gens, strict=True):
            key = (s, g)
            cached = noise_cache.get(key)
            if cached is None:
                # Populate seed's contiguous generation prefix once so dynamic slot rewinds never recompute.
                prev_g = -1
                gen_obj = torch.Generator(device=model.device).manual_seed(s)
                for step_i in range(g + 1):
                    existing = noise_cache.get((s, step_i))
                    if existing is None:
                        while prev_g < step_i:
                            draw = torch.randn(
                                (model.action_horizon, model.action_dim),
                                generator=gen_obj,
                                device=model.device,
                                dtype=torch.float32,
                            )
                            prev_g += 1
                            noise_cache[(s, prev_g)] = draw
                cached = noise_cache[key]
            out.append(cached)
        return torch.stack(out)

    num_slots = min(envs_per_gpu, len(tasks))
    ctx = mp.get_context("spawn")
    parent_conns: list[Any] = []
    procs: list[Any] = []
    results: list[dict[str, Any]] = []
    pending = deque(tasks)

    try:
        for slot_idx in range(num_slots):
            parent_c, child_c = ctx.Pipe()
            proc = ctx.Process(
                target=_env_child_main,
                args=(
                    child_c,
                    slot_idx,
                    gpu_id,
                    mode,
                    max_steps,
                    cams,
                    ee_controller,
                    preview_dir,
                ),
            )
            proc.start()
            child_c.close()
            parent_conns.append(parent_c)
            procs.append(proc)

        slot_active: list[dict[str, Any] | None] = [None] * num_slots

        # Launch initial parallel batch of resets across all slots.
        init_slots = []
        for slot_idx in range(num_slots):
            if not pending:
                break
            task = pending.popleft()
            parent_conns[slot_idx].send(("reset", task))
            init_slots.append((slot_idx, task))

        for slot_idx, task in init_slots:
            tag, msg = parent_conns[slot_idx].recv()
            if tag == "error":
                raise RuntimeError(
                    f"Env child slot {slot_idx} failed on gpu {gpu_id}:\n{msg}"
                )
            if tag != "reset_ok":
                raise RuntimeError(f"Unexpected response on reset: {tag}")
            push_rng = None
            if mode == "push":
                case_seed = _deterministic_push_case_seed(task["row"]["id"])
                push_rng = np.random.default_rng(
                    np.random.SeedSequence([int(task["seed"]), case_seed])
                )
            slot_active[slot_idx] = {
                "task": task,
                "obs": msg["obs"],
                "gen": 0,
                "push_rng": push_rng,
            }

        while any(s is not None for s in slot_active):
            active_indices = [idx for idx, s in enumerate(slot_active) if s is not None]
            if mode == "molmobot":
                batch_obs = {
                    "main_images": torch.from_numpy(
                        np.stack(
                            [
                                slot_active[i]["obs"]["primary_image"]
                                for i in active_indices
                            ]
                        )
                    ),
                    "wrist_images": torch.from_numpy(
                        np.stack(
                            [
                                slot_active[i]["obs"]["wrist_image"]
                                for i in active_indices
                            ]
                        )
                    ).unsqueeze(1),
                    "states": torch.from_numpy(
                        np.stack(
                            [
                                np.concatenate(
                                    (
                                        slot_active[i]["obs"]["qpos_arm7"],
                                        slot_active[i]["obs"]["qpos_gripper2"],
                                    )
                                )
                                for i in active_indices
                            ]
                        )
                    ),
                    "task_descriptions": [
                        slot_active[i]["obs"]["task"] for i in active_indices
                    ],
                    "policy_seed": torch.tensor(
                        [int(slot_active[i]["task"]["seed"]) for i in active_indices],
                        dtype=torch.int64,
                    ),
                    "policy_generation": torch.tensor(
                        [int(slot_active[i]["gen"]) for i in active_indices],
                        dtype=torch.int64,
                    ),
                }
                noise = _cached_molmobot_noise(
                    [int(slot_active[i]["task"]["seed"]) for i in active_indices],
                    [int(slot_active[i]["gen"]) for i in active_indices],
                )
                with torch.inference_mode():
                    actions, _ = model.predict_action_batch(batch_obs, noise=noise)
                actions_np = np.asarray(actions, dtype=np.float64)
            else:
                obs_dicts = []
                for idx in active_indices:
                    obs = slot_active[idx]["obs"]
                    state8 = np.r_[
                        obs["qpos_arm7"],
                        np.float32(_gripper_width(obs["qpos_gripper2"], geometry)),
                    ].astype(np.float32)
                    images = {
                        "base_0_rgb": preprocess_molmo_image(
                            obs["primary_image"], slot="base_0_rgb", crop_mode=crop_mode
                        ),
                        "left_wrist_0_rgb": preprocess_molmo_image(
                            obs["wrist_image"],
                            slot="left_wrist_0_rgb",
                            crop_mode=crop_mode,
                        ),
                    }
                    if "aux_image" in obs:
                        images["base_1_rgb"] = preprocess_molmo_image(
                            obs["aux_image"], slot="base_1_rgb", crop_mode=crop_mode
                        )
                    d: dict[str, Any] = {
                        "state": state8,
                        "state_mask": np.ones(8, dtype=bool),
                        "image": images,
                        "prompt": obs["task"],
                        "source_schema": "molmobot",
                    }
                    if mode == "push":
                        d["image_mask"] = dict.fromkeys(images, True)
                    obs_dicts.append(d)

                if mode == "d13_hard":
                    noise_t = _cached_molmobot_noise(
                        [int(slot_active[i]["task"]["seed"]) for i in active_indices],
                        [int(slot_active[i]["gen"]) for i in active_indices],
                    )
                else:
                    noise_np = np.stack(
                        [
                            slot_active[i]["push_rng"]
                            .standard_normal((action_horizon, model_action_dim))
                            .astype(np.float32)
                            for i in active_indices
                        ]
                    )
                    noise_t = torch.from_numpy(noise_np).to(
                        device=model.device, dtype=torch.float32
                    )

                with torch.inference_mode():
                    actions, _ = model.predict_action_batch(obs_dicts, noise=noise_t)
                actions_np = np.asarray(
                    actions, dtype=np.float32 if mode == "push" else np.float64
                )

            # Dispatch all physics/render steps before blocking on recv() so workers run in parallel.
            for batch_i, slot_idx in enumerate(active_indices):
                chunk = actions_np[batch_i]
                invalid_failure = None
                if mode == "push":
                    if (
                        chunk.shape != (action_horizon, action_dim)
                        or not np.isfinite(chunk).all()
                    ):
                        invalid_failure = {
                            "kind": "invalid_policy_output",
                            "shape": list(chunk.shape),
                            "finite": bool(np.isfinite(chunk).all()),
                        }
                parent_conns[slot_idx].send(("step", (chunk, invalid_failure)))

            reset_slots: list[tuple[int, dict[str, Any]]] = []
            for slot_idx in active_indices:
                tag, msg = parent_conns[slot_idx].recv()
                if tag == "error":
                    raise RuntimeError(
                        f"Env child slot {slot_idx} failed on gpu {gpu_id}:\n{msg}"
                    )
                if tag == "step_ok":
                    slot_active[slot_idx]["obs"] = msg["obs"]
                    slot_active[slot_idx]["gen"] += 1
                elif tag == "done":
                    results.append(msg)
                    slot_active[slot_idx] = None
                    _log_case_done(mode, gpu_id, len(results), len(tasks), msg)
                    if pending:
                        next_task = pending.popleft()
                        parent_conns[slot_idx].send(("reset", next_task))
                        reset_slots.append((slot_idx, next_task))
                else:
                    raise RuntimeError(f"Unexpected response on step: {tag}")

            for slot_idx, next_task in reset_slots:
                tag, msg = parent_conns[slot_idx].recv()
                if tag == "error":
                    raise RuntimeError(
                        f"Env child slot {slot_idx} failed on reset (gpu {gpu_id}):\n{msg}"
                    )
                if tag != "reset_ok":
                    raise RuntimeError(f"Unexpected response on reset: {tag}")
                push_rng = None
                if mode == "push":
                    case_seed = _deterministic_push_case_seed(next_task["row"]["id"])
                    push_rng = np.random.default_rng(
                        np.random.SeedSequence([int(next_task["seed"]), case_seed])
                    )
                slot_active[slot_idx] = {
                    "task": next_task,
                    "obs": msg["obs"],
                    "gen": 0,
                    "push_rng": push_rng,
                }
    finally:
        for conn in parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def _log_case_done(
    mode: str, gpu_id: int, done_idx: int, total: int, rec: dict[str, Any]
) -> None:
    if mode == "molmobot":
        print(
            f"[gpu={gpu_id} {done_idx}/{total}] {rec['case_id']} ({rec['group']}) "
            f"strict={rec['strict_success']} lift={rec['max_lift_m']:.3f}m "
            f"steps={rec['step']} ({rec['wall_s']:.1f}s)",
            flush=True,
        )
    elif mode == "d13_hard":
        print(
            f"[gpu={gpu_id} {done_idx}/{total}] {rec['id']} ({rec['group']}) "
            f"strict={rec['strict_success']} lift5={rec['lift_5cm']} "
            f"contact={rec['correct_target_contact']} app10={rec['approach_10cm']} "
            f"max_lift={rec['max_lift_m']:.3f}m steps={rec['step']} ({rec['wall_s']:.1f}s)",
            flush=True,
        )
    else:
        print(
            f"[gpu={gpu_id} {done_idx}/{total}] {rec['id']} ok={rec['success']} "
            f"mode={rec['failure_mode']} disp={rec['disp_xy_m']:.3f}m "
            f"zdist={rec['final_zone_dist_m']:.3f}m steps={rec['executed_steps']} "
            f"({rec['elapsed_seconds']:.1f}s)",
            flush=True,
        )


def _aggregate_d13_hard_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"trials": 0}
    metrics: dict[str, Any] = {
        "trials": n,
        "approach_10cm": sum(bool(r["approach_10cm"]) for r in rows),
        "correct_target_contact": sum(bool(r["correct_target_contact"]) for r in rows),
        "lift_5cm": sum(bool(r["lift_5cm"]) for r in rows),
        "strict_success": sum(bool(r["strict_success"]) for r in rows),
        "terminal_official": sum(bool(r["terminal_official"]) for r in rows),
        "policy_action_failure": sum(bool(r["policy_action_failure"]) for r in rows),
        "simulation_failure": sum(bool(r["simulation_failure"]) for r in rows),
    }
    for key in (
        "approach_10cm",
        "correct_target_contact",
        "lift_5cm",
        "strict_success",
    ):
        metrics[f"{key}_rate"] = round(metrics[key] / n, 4)
    return metrics


def _aggregate_molmobot_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "trials": len(rows),
        "approach_10cm": sum(
            r["minimum_tcp_target_distance_m"] is not None
            and r["minimum_tcp_target_distance_m"] <= 0.10
            for r in rows
        ),
        "correct_target_contact": sum(
            r["first_target_contact_tick"] is not None for r in rows
        ),
        "lift_5cm": sum(r["max_lift_m"] >= 0.05 for r in rows),
        "strict_success": sum(bool(r["strict_success"]) for r in rows),
        "terminal_official": sum(bool(r["terminal_official"]) for r in rows),
        "policy_action_failure": sum(
            bool(r.get("policy_action_failure")) for r in rows
        ),
        "simulation_failure": sum(bool(r.get("simulation_failure")) for r in rows),
        "rows": rows,
    }


def _aggregate_push(
    results: list[dict[str, Any]],
    *,
    checkpoint: Path,
    panel_path: Path,
    ee_controller: str,
    max_steps: int,
    num_steps: int,
    elapsed_s: float,
) -> dict[str, Any]:
    total = len(results)
    succ = sum(1 for r in results if r["success"])
    ever_succ = sum(1 for r in results if r["ever_in_zone"])
    by_axis: dict[str, Any] = {}
    for axis in _resolve_push_axes_order(
        dict.fromkeys(r["eval_axis"] for r in results)
    ):
        sub = [r for r in results if r["eval_axis"] == axis]
        if not sub:
            continue
        ax_succ = sum(1 for r in sub if r["success"])
        ax_ever = sum(1 for r in sub if r["ever_in_zone"])
        by_axis[axis] = {
            "total": len(sub),
            "succeeded": ax_succ,
            "success_rate": ax_succ / len(sub),
            "ever_in_zone": ax_ever,
            "ever_in_zone_rate": ax_ever / len(sub),
            "mean_disp_xy_m": float(np.mean([r["disp_xy_m"] for r in sub])),
            "mean_final_zone_dist_m": float(
                np.mean([r["final_zone_dist_m"] for r in sub])
            ),
            "mean_min_zone_dist_m": float(np.mean([r["min_zone_dist_m"] for r in sub])),
            "mean_tcp_travel_m": float(np.mean([r["tcp_travel_m"] for r in sub])),
            "failure_modes": dict(
                Counter(r["failure_mode"] for r in sub if not r["success"])
            ),
        }

    failure_counts = dict(
        Counter(r["failure_mode"] for r in results if not r["success"])
    )
    clean_rows = [{k: v for k, v in r.items() if k != "_preview_npz"} for r in results]
    return {
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(checkpoint.resolve()),
        "panel": str(panel_path.resolve()),
        "ee_controller": ee_controller,
        "max_steps": max_steps,
        "ode_steps": num_steps,
        "total_cases": total,
        "succeeded": succ,
        "overall_success_rate": succ / max(1, total),
        "ever_in_zone": ever_succ,
        "ever_in_zone_rate": ever_succ / max(1, total),
        "mean_disp_xy_m": float(np.mean([r["disp_xy_m"] for r in results]))
        if results
        else 0.0,
        "mean_final_zone_dist_m": (
            float(np.mean([r["final_zone_dist_m"] for r in results]))
            if results
            else 0.0
        ),
        "mean_tcp_travel_m": float(np.mean([r["tcp_travel_m"] for r in results]))
        if results
        else 0.0,
        "elapsed_seconds": elapsed_s,
        "axes": by_axis,
        "failure_modes": failure_counts,
        "cases": clean_rows,
    }


def _gpu_worker_entry(
    shard_out: str,
    gpu_id: int,
    tasks: list[dict[str, Any]],
    mode: str,
    model_dir: str,
    geometry_path: str,
    envs_per_gpu: int,
    cams: int,
    max_steps: int,
    num_steps: int,
    ee_controller: str,
    attention_backend: str,
    preview_dir: str | None,
) -> None:
    """Non-daemon GPU worker entry point writing completed records to shard_out."""
    results = _gpu_worker_main(
        gpu_id,
        tasks,
        mode,
        model_dir,
        geometry_path,
        envs_per_gpu,
        cams,
        max_steps,
        num_steps,
        ee_controller,
        attention_backend,
        preview_dir,
    )
    _atomic_write_json(Path(shard_out), results)


def _dispatch_gpu_workers(
    tasks: list[dict[str, Any]],
    *,
    mode: str,
    model_dir: Path,
    geometry_path: Path,
    gpus: list[int],
    envs_per_gpu: int,
    cams: int,
    max_steps: int,
    num_steps: int,
    ee_controller: str,
    attention_backend: str,
    preview_dir: str | None = None,
    idle_memory_mib: int | None = None,
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    for idx, task in enumerate(tasks):
        task["_task_idx"] = idx
    active_gpus = gpus[: len(tasks)]
    if idle_memory_mib is not None:
        wait_for_free_gpus(active_gpus, idle_memory_mib)

    ctx = mp.get_context("spawn")
    all_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fast_eval_shards_") as shard_dir:
        procs: list[tuple[int, Any, Path]] = []
        try:
            for g_idx, gpu_id in enumerate(active_gpus):
                shard_out = Path(shard_dir) / f"gpu_{gpu_id}.json"
                proc = ctx.Process(
                    target=_gpu_worker_entry,
                    args=(
                        str(shard_out),
                        gpu_id,
                        tasks[g_idx :: len(active_gpus)],
                        mode,
                        str(model_dir.resolve()),
                        str(geometry_path.resolve()),
                        envs_per_gpu,
                        cams,
                        max_steps,
                        num_steps,
                        ee_controller,
                        attention_backend,
                        preview_dir,
                    ),
                    daemon=False,
                )
                proc.start()
                procs.append((gpu_id, proc, shard_out))

            failed: list[tuple[int, int | None]] = []
            remaining = list(procs)
            while remaining:
                still_running = []
                for gpu_id, proc, _ in remaining:
                    proc.join(timeout=0.5)
                    if proc.is_alive():
                        still_running.append((gpu_id, proc, _))
                    elif proc.exitcode != 0:
                        failed.append((gpu_id, proc.exitcode))
                if failed:
                    raise RuntimeError(f"GPU evaluation worker(s) failed: {failed}")
                remaining = still_running

            for _, _, shard_out in procs:
                all_results.extend(json.loads(shard_out.read_text()))
        finally:
            for _, proc, _ in procs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2)
    return all_results


def run_molmobot_groups(
    *,
    checkpoint: Path,
    pending_groups: list[dict[str, Any]],
    gpus: list[int],
    envs_per_gpu: int = 8,
    geometry: Path | None = None,
    ee_controller: str = "cartesian",
    trace: bool = True,
    max_steps: int = 500,
    num_steps: int = 10,
    seed: int = 0,
    idle_memory_mib: int | None = None,
    attention_backend: str = "flash_attention_2",
) -> dict[str, dict[str, Any]]:
    """Evaluate one or more MolmoBot groups in one policy load per GPU.

    Each entry in ``pending_groups`` is a dict with keys:
      ``name``, ``cases`` (mapping case_id -> (manifest_path, digest)),
      ``wrist_view``, and optional ``attempt_dir``.
    """
    geometry_path = _resolve_geometry(geometry)
    tasks: list[dict[str, Any]] = []
    group_maps: dict[str, dict[str, int]] = {}
    seed_file = f"seed_{seed:010d}"

    for g_idx, item in enumerate(pending_groups):
        g_name = item["name"]
        attempt_dir: Path | None = item.get("attempt_dir")
        wrist_view = item.get("wrist_view")
        order_map: dict[str, int] = {}
        for c_idx, (case_id, (manifest, _digest)) in enumerate(item["cases"].items()):
            order_map[case_id] = c_idx
            row = {"id": case_id, "manifest_path": str(manifest)}
            trial_out = None
            trace_out = None
            if attempt_dir is not None:
                trial_out = str(attempt_dir / "trials" / case_id / f"{seed_file}.json")
                if trace:
                    trace_out = str(
                        attempt_dir / "traces" / case_id / f"{seed_file}.jsonl"
                    )
            elif trace:
                raise ValueError(
                    "trace=True requires attempt_dir when storing MolmoBot traces"
                )
            tasks.append(
                {
                    "group": g_name,
                    "group_key": (g_idx, g_name),
                    "row": row,
                    "seed": seed,
                    "wrist_view": wrist_view,
                    "trial_output_path": trial_out,
                    "trace_path": trace_out,
                }
            )
        group_maps[g_name] = order_map

    # If no attempt_dir was given and trace was disabled, keep a tempdir trace when standalone wants metrics.
    if not tasks:
        return {}

    raw_results = _dispatch_gpu_workers(
        tasks,
        mode="molmobot",
        model_dir=checkpoint,
        geometry_path=geometry_path,
        gpus=gpus,
        envs_per_gpu=envs_per_gpu,
        cams=2,
        max_steps=max_steps,
        num_steps=num_steps,
        ee_controller=ee_controller,
        attention_backend=attention_backend,
        idle_memory_mib=idle_memory_mib,
    )

    by_group: dict[str, list[dict[str, Any]]] = {
        item["name"]: [] for item in pending_groups
    }
    for rec in raw_results:
        by_group[rec["group"]].append(rec)

    summaries: dict[str, dict[str, Any]] = {}
    for item in pending_groups:
        g_name = item["name"]
        order_map = group_maps[g_name]
        rows = sorted(by_group[g_name], key=lambda r: order_map[r["case_id"]])
        summaries[g_name] = _aggregate_molmobot_group(rows)
    return summaries


def _select_rows_limited(
    groups_dict: dict[str, list[dict[str, Any]]], limit: int | None
) -> list[dict[str, Any]]:
    all_rows = [
        {**r, "group": g_name} for g_name, g_rows in groups_dict.items() for r in g_rows
    ]
    if limit is None:
        return all_rows
    selected: list[dict[str, Any]] = []
    group_names = list(groups_dict.keys())
    idx = 0
    while len(selected) < min(limit, len(all_rows)):
        added = False
        for g_name in group_names:
            g_rows = groups_dict[g_name]
            if idx < len(g_rows):
                selected.append({**g_rows[idx], "group": g_name})
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        idx += 1
    return selected


def _run_standalone_cli(args: argparse.Namespace) -> None:
    _configure_runtime_env()
    gpus = parse_gpus(args.gpus)
    geometry_path = _resolve_geometry(args.geometry)
    t_start = time.perf_counter()

    if args.mode == "molmobot":
        if len(args.panel) != len(args.output):
            raise ValueError(
                "--panel and --output must be given the same number of times"
            )
        panels_loaded: list[tuple[Path, Path, dict[str, list[dict[str, Any]]]]] = []
        tasks: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="fast_molmobot_traces_") as trace_tmp:
            trace_root = Path(trace_tmp)
            for p_idx, (panel_path, out_path) in enumerate(
                zip(args.panel, args.output, strict=True)
            ):
                raw_groups = json.loads(panel_path.resolve().read_text())
                if "groups" in raw_groups and isinstance(raw_groups["groups"], dict):
                    raw_groups = raw_groups["groups"]
                panels_loaded.append(
                    (panel_path.resolve(), out_path.resolve(), raw_groups)
                )
                rows = _select_rows_limited(raw_groups, args.limit)
                for r in rows:
                    case_id = r.get("id") or r.get("case_id")
                    if case_id is None:
                        raise ValueError(f"Missing id/case_id in {panel_path}")
                    tasks.append(
                        {
                            "panel_idx": p_idx,
                            "group": r["group"],
                            "row": {**r, "id": case_id},
                            "seed": args.seed,
                            "wrist_view": None,
                            "trial_output_path": None,
                            "trace_path": str(
                                trace_root / f"p{p_idx}" / f"{case_id}.jsonl"
                            ),
                        }
                    )

            raw_results = _dispatch_gpu_workers(
                tasks,
                mode="molmobot",
                model_dir=args.model,
                geometry_path=geometry_path,
                gpus=gpus,
                envs_per_gpu=args.envs_per_gpu,
                cams=2,
                max_steps=args.max_steps,
                num_steps=args.num_steps,
                ee_controller=args.ee_controller,
                attention_backend=args.attention_backend,
                idle_memory_mib=args.idle_memory_mib,
            )

        # Split back per panel & group preserving input order.
        per_panel: list[dict[str, list[dict[str, Any]]]] = [
            {g: [] for g in raw_groups} for _, _, raw_groups in panels_loaded
        ]
        for rec in raw_results:
            p_idx = int(rec.pop("_panel_idx"))
            per_panel[p_idx][rec["group"]].append(rec)

        elapsed = round(time.perf_counter() - t_start, 2)
        for p_idx, (panel_path, out_path, raw_groups) in enumerate(panels_loaded):
            group_summaries: dict[str, Any] = {}
            all_panel_rows: list[dict[str, Any]] = []
            for g_name, g_rows_spec in raw_groups.items():
                case_order = {
                    (r.get("id") or r.get("case_id")): i
                    for i, r in enumerate(g_rows_spec)
                }
                g_rows = sorted(
                    per_panel[p_idx][g_name], key=lambda r: case_order[r["case_id"]]
                )
                if not g_rows:
                    continue
                summary = _aggregate_molmobot_group(g_rows)
                # Compute paired targets when pair_id is present.
                pairs: dict[str, list[str]] = {}
                for r in g_rows_spec:
                    if r.get("pair_id"):
                        pairs.setdefault(r["pair_id"], []).append(
                            r.get("id") or r.get("case_id")
                        )
                if pairs:
                    succ_map = {r["case_id"]: r["strict_success"] for r in g_rows}
                    complete_pairs = [
                        ids
                        for ids in pairs.values()
                        if all(cid in succ_map for cid in ids)
                    ]
                    if complete_pairs:
                        summary["target_pairs"] = len(complete_pairs)
                        summary["both_targets_strict_success"] = sum(
                            all(succ_map[cid] for cid in ids) for ids in complete_pairs
                        )
                group_summaries[g_name] = summary
                all_panel_rows.extend(g_rows)

            totals = _aggregate_molmobot_group(all_panel_rows)
            totals.pop("rows", None)
            payload = {
                "model": str(args.model.resolve()),
                "panel": str(panel_path),
                "mode": "molmobot",
                "ee_controller": args.ee_controller,
                "attention_backend": args.attention_backend,
                "gpus": gpus,
                "envs_per_gpu": args.envs_per_gpu,
                "max_steps": args.max_steps,
                "wall_seconds": elapsed,
                "totals": totals,
                "groups": group_summaries,
            }
            _atomic_write_json(out_path, payload)
            print(
                f"\n[fast_eval:molmobot] COMPLETE ({elapsed}s) -> {out_path}\n"
                f"Totals: {json.dumps(totals)}",
                flush=True,
            )
        return

    if len(args.panel) != 1 or len(args.output) != 1:
        raise ValueError(
            f"--mode {args.mode} expects exactly one --panel and one --output"
        )
    panel_path = args.panel[0].resolve()
    out_path = args.output[0].resolve()

    if args.mode == "d13_hard":
        panel = json.loads(panel_path.read_text())
        groups_dict: dict[str, list[dict[str, Any]]] = panel["groups"]
        rows = _select_rows_limited(groups_dict, args.limit)
        tasks = [
            {"group": r["group"], "row": r, "seed": int(r.get("seed", args.seed))}
            for r in rows
        ]
        all_results = _dispatch_gpu_workers(
            tasks,
            mode="d13_hard",
            model_dir=args.model,
            geometry_path=geometry_path,
            gpus=gpus,
            envs_per_gpu=args.envs_per_gpu,
            cams=args.cams,
            max_steps=args.max_steps,
            num_steps=args.num_steps,
            ee_controller=args.ee_controller,
            attention_backend=args.attention_backend,
            idle_memory_mib=args.idle_memory_mib,
        )
        order = {r["id"]: idx for idx, r in enumerate(rows)}
        all_results.sort(key=lambda r: order[r["id"]])
        by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in groups_dict}
        for rec in all_results:
            by_group[rec["group"]].append(rec)
        elapsed = round(time.perf_counter() - t_start, 2)
        summary = {
            "model": str(args.model.resolve()),
            "panel": str(panel_path),
            "cams": args.cams,
            "gpus": gpus,
            "envs_per_gpu": args.envs_per_gpu,
            "ee_controller": args.ee_controller,
            "attention_backend": args.attention_backend,
            "max_steps": args.max_steps,
            "limit": args.limit,
            "wall_seconds": elapsed,
            "totals": _aggregate_d13_hard_metrics(all_results),
            "groups": {
                g: _aggregate_d13_hard_metrics(g_rows)
                for g, g_rows in by_group.items()
                if g_rows
            },
            "rows": all_results,
        }
        _atomic_write_json(out_path, summary)
        print(
            f"\n[fast_eval:d13_hard] COMPLETE ({elapsed}s) -> {out_path}\n"
            f"Totals: {json.dumps(summary['totals'])}\n"
            f"Groups: {json.dumps(summary['groups'], indent=2)}",
            flush=True,
        )
        return

    # mode == "push"
    panel_data = json.loads(panel_path.read_text())
    axes = panel_data["axes"]
    axes_order = _resolve_push_axes_order(axes.keys())
    rows = [r for ax in axes_order for r in axes.get(ax, [])]
    if args.limit is not None:
        rows = rows[: args.limit]
    tasks = [{"row": r, "seed": args.seed} for r in rows]

    with tempfile.TemporaryDirectory(
        prefix="fast_push_preview_", dir="/tmp"
    ) as tmp_dir:
        preview_dir = (
            str(Path(tmp_dir) / "previews") if args.save_preview is not None else None
        )
        if preview_dir is not None:
            Path(preview_dir).mkdir(parents=True, exist_ok=True)
        all_results = _dispatch_gpu_workers(
            tasks,
            mode="push",
            model_dir=args.model,
            geometry_path=geometry_path,
            gpus=gpus,
            envs_per_gpu=args.envs_per_gpu,
            cams=3,
            max_steps=args.max_steps,
            num_steps=args.num_steps,
            ee_controller=args.ee_controller,
            attention_backend=args.attention_backend,
            preview_dir=preview_dir,
            idle_memory_mib=args.idle_memory_mib,
        )
        order = {r["id"]: idx for idx, r in enumerate(rows)}
        all_results.sort(key=lambda r: order[r["id"]])
        if args.save_preview is not None:
            from eval_push_panel import render_preview_grid

            render_preview_grid(all_results, args.save_preview.resolve())
        elapsed = time.monotonic() - t_start
        summary = _aggregate_push(
            all_results,
            checkpoint=args.model,
            panel_path=panel_path,
            ee_controller=args.ee_controller,
            max_steps=args.max_steps,
            num_steps=args.num_steps,
            elapsed_s=elapsed,
        )
        _atomic_write_json(out_path, summary)
        print(
            f"\n[fast_eval:push] COMPLETE ({elapsed:.1f}s) -> {out_path}\n"
            f"Overall: {summary['succeeded']}/{summary['total_cases']} "
            f"({summary['overall_success_rate'] * 100:.1f}%) | "
            f"ever_in_zone={summary['ever_in_zone']}/{summary['total_cases']} | "
            f"Failure modes: {summary['failure_modes']}",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("molmobot", "d13_hard", "push"),
        required=True,
        help="Evaluation benchmark mode",
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Checkpoint directory"
    )
    parser.add_argument(
        "--panel",
        type=Path,
        action="append",
        required=True,
        help="Panel JSON path (repeatable in molmobot mode to share one model load)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        action="append",
        required=True,
        help="Output JSON path (matches --panel order)",
    )
    parser.add_argument("--gpus", type=str, default="0,1,2,3")
    parser.add_argument("--envs-per-gpu", type=int, default=8)
    parser.add_argument("--cams", type=int, choices=(2, 3), default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument(
        "--ee-controller", choices=("cartesian", "chunk_ik"), default="cartesian"
    )
    parser.add_argument(
        "--attention-backend",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
    )
    parser.add_argument("--geometry", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-preview", type=Path, default=None)
    parser.add_argument("--idle-memory-mib", type=int, default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cams is None:
        args.cams = 2 if args.mode == "molmobot" else 3
    if args.max_steps is None:
        args.max_steps = 260 if args.mode == "push" else 500
    _run_standalone_cli(args)


if __name__ == "__main__":
    main()
