#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU closed-loop VLA simulation evaluator and panel generator CLI."""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import numpy as np

_RLINF_ROOT = Path(__file__).resolve().parents[2]
if str(_RLINF_ROOT) not in sys.path:
    sys.path.insert(0, str(_RLINF_ROOT))

from evaluations.vla_sim import SCHEMA_VERSION  # noqa: E402
from evaluations.vla_sim.panel import (  # noqa: E402
    DEFAULT_SUITE_COUNTS,
    MASTER_SEED,
    SUITE_ORDER,
    generate_panel,
    load_panel,
    save_panel,
)
from evaluations.vla_sim.rollout import DEFAULT_MAX_JOINT_DELTA_RAD  # noqa: E402


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def parse_gpu_list(raw: str) -> list[str]:
    gpus = [g.strip() for g in str(raw).split(",") if g.strip()]
    if not gpus:
        raise ValueError(f"Empty --gpus specification: {raw!r}")
    return gpus


def _raise_system_exit(signum: int, _frame: Any) -> None:
    """Convert SIGTERM into SystemExit so worker finally blocks always execute."""
    raise SystemExit(128 + int(signum))


def _resolve_isaac_render_size(width: int, height: int) -> tuple[int, int] | None:
    """Validate and resolve optional custom RTX render resolution (both 0 or both > 0)."""
    w, h = int(width), int(height)
    if w < 0 or h < 0:
        raise ValueError(
            f"--isaac-render-width and --isaac-render-height must be >= 0, got ({w}, {h})"
        )
    if (w == 0) != (h == 0):
        raise ValueError(
            "--isaac-render-width and --isaac-render-height must both be 0 or both be > 0, "
            f"got ({w}, {h})"
        )
    return (w, h) if w > 0 else None


def _resolve_pipeline_waves(
    pipeline_waves: int,
    *,
    renderer: str,
    n_envs: int,
) -> int:
    """Resolve effective rollout pipeline wave count (1 or 2) from CLI knob and env count."""
    waves = int(pipeline_waves)
    if waves not in (0, 1, 2):
        raise ValueError(f"Invalid --pipeline-waves {waves!r}; expected 0, 1, or 2")
    if waves == 0:
        resolved = 2 if (renderer == "isaac_rtx" and int(n_envs) >= 4) else 1
    else:
        resolved = waves
    if int(n_envs) < 2:
        resolved = 1
    return resolved


def partition_remote_gpus(
    local_gpus: list[str] | tuple[str, ...],
    remote_gpus: list[str] | tuple[str, ...],
) -> list[tuple[str, ...]]:
    """Partition remote GPUs into strictly disjoint contiguous slices across local GPUs."""
    loc = [str(g).strip() for g in local_gpus if str(g).strip()]
    if not loc:
        raise ValueError("local_gpus must be non-empty")
    raw_rem = [str(g).strip() for g in remote_gpus if str(g).strip()]
    if not raw_rem:
        raise ValueError(
            "--isaac-remote-gpus must be non-empty when remote rendering is enabled"
        )
    rem: list[str] = []
    for g in raw_rem:
        try:
            gi = int(g)
        except ValueError as exc:
            raise ValueError(
                f"Non-integer GPU ID in --isaac-remote-gpus: {g!r}"
            ) from exc
        if gi < 0:
            raise ValueError(f"Negative GPU ID in --isaac-remote-gpus: {g!r}")
        rem.append(str(gi))
    if len(set(rem)) != len(rem):
        raise ValueError(f"Duplicate GPU IDs in --isaac-remote-gpus: {raw_rem!r}")
    if len(rem) < len(loc):
        raise ValueError(
            f"--isaac-remote-gpus ({len(rem)} GPUs: {rem}) must provide at least one "
            f"remote GPU per local GPU ({len(loc)} local GPUs: {loc})"
        )
    n_loc = len(loc)
    base, extra = divmod(len(rem), n_loc)
    slices: list[tuple[str, ...]] = []
    offset = 0
    for idx in range(n_loc):
        size = base + (1 if idx >= n_loc - extra else 0)
        slices.append(tuple(rem[offset : offset + size]))
        offset += size
    return slices


def _git_repo_provenance(repo_dir: Path | None) -> dict[str, Any]:
    if repo_dir is None or not repo_dir.exists():
        return {"sha": None, "dirty": None}
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return {"sha": sha, "dirty": bool(status.strip())}
    except Exception:
        return {"sha": None, "dirty": None}


def collect_git_provenance() -> dict[str, dict[str, Any]]:
    """Collect ``{sha, dirty}`` provenance for both ``rlinf`` and ``vla_sim_datagen``."""
    datagen_root: Path | None = None
    try:
        import vla_sim_datagen

        datagen_root = Path(vla_sim_datagen.__file__).resolve().parents[1]
    except Exception:
        datagen_root = None
    return {
        "rlinf": _git_repo_provenance(_RLINF_ROOT),
        "vla_sim_datagen": _git_repo_provenance(datagen_root),
    }


def _resize_rgb_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    """Proportionally resize an HxWx3 uint8 RGB frame to ``target_h`` pixels tall."""
    cur_h, cur_w = int(img.shape[0]), int(img.shape[1])
    if cur_h == int(target_h):
        return img
    new_w = max(1, int(round(cur_w * (float(target_h) / float(cur_h)))))
    try:
        from PIL import Image

        return np.asarray(
            Image.fromarray(img).resize((new_w, int(target_h)), Image.BILINEAR),
            dtype=np.uint8,
        )
    except Exception:
        import cv2

        return cv2.resize(img, (new_w, int(target_h)), interpolation=cv2.INTER_LINEAR)


def _write_diagnostic_video(
    frames: list[dict[str, np.ndarray]], out_path: Path, fps: int = 4
) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slot_order = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
    stitched: list[np.ndarray] = []
    for frame_dict in frames:
        imgs = [frame_dict[s] for s in slot_order if s in frame_dict]
        if imgs:
            max_h = max(int(im.shape[0]) for im in imgs)
            if any(int(im.shape[0]) != max_h for im in imgs):
                imgs = [_resize_rgb_to_height(im, max_h) for im in imgs]
            stitched.append(np.concatenate(imgs, axis=1))
    if not stitched:
        return
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(out_path), stitched, fps=fps)
        return
    except Exception:
        pass
    try:
        import cv2

        h, w = stitched[0].shape[:2]
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
        )
        for rgb in stitched:
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
    except Exception:
        pass


def _expected_camera_slots(cams: int) -> tuple[str, ...]:
    if int(cams) == 3:
        return ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
    return ("base_0_rgb", "left_wrist_0_rgb")


def _resolve_rtx_camera_slots(isaac_rtx_cameras: str, cams: int) -> tuple[str, ...]:
    """Return camera slots rendered by Isaac RTX for a given ``--isaac-rtx-cameras`` mode."""
    expected = _expected_camera_slots(cams)
    mode = str(isaac_rtx_cameras)
    if mode == "all":
        return expected
    if mode == "base":
        return tuple(s for s in expected if s in ("base_0_rgb", "base_1_rgb"))
    if mode == "wrist":
        return ("left_wrist_0_rgb",)
    raise ValueError(
        f"Unknown isaac_rtx_cameras {isaac_rtx_cameras!r}; expected 'all', 'base', or 'wrist'"
    )


def _apply_rtx_rendered_batch(
    obs_slots: list[int],
    obs_list: list[dict[str, Any]],
    case_ids: list[str],
    rendered_batch: list[dict[str, np.ndarray]],
    *,
    cams: int,
    render_size: tuple[int, int],
    blackout_external: bool,
    blackout_wrist: bool,
    save_video: bool,
    slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]],
) -> None:
    """Merge RTX renders into ``obs['raw_images']``, recording un-blacked video frames first."""
    render_w, render_h = int(render_size[0]), int(render_size[1])
    expected_slots = _expected_camera_slots(cams)
    for slot, obs, case_id, rendered in zip(
        obs_slots, obs_list, case_ids, rendered_batch, strict=True
    ):
        existing_raw: dict[str, np.ndarray] = dict(obs.get("raw_images") or {})
        existing_video: dict[str, np.ndarray] = obs.pop("video_images", None) or {}

        if save_video:
            entry = slot_video_frames.get(slot)
            if entry is None or entry[0] != case_id:
                entry = (case_id, [])
                slot_video_frames[slot] = entry
            frame_dict: dict[str, np.ndarray] = {}
            for cam_slot in expected_slots:
                if cam_slot in rendered:
                    frame_dict[cam_slot] = rendered[cam_slot]
                elif cam_slot in existing_video:
                    frame_dict[cam_slot] = existing_video[cam_slot]
                elif cam_slot in existing_raw:
                    frame_dict[cam_slot] = existing_raw[cam_slot]
            if frame_dict:
                entry[1].append(frame_dict)

        raw_images: dict[str, np.ndarray] = {}
        for cam_slot in expected_slots:
            is_ext = cam_slot in ("base_0_rgb", "base_1_rgb")
            is_blacked = (blackout_external and is_ext) or (
                blackout_wrist and cam_slot == "left_wrist_0_rgb"
            )
            if is_blacked:
                raw_images[cam_slot] = np.zeros((render_h, render_w, 3), dtype=np.uint8)
            elif cam_slot in rendered:
                raw_images[cam_slot] = rendered[cam_slot]
            elif cam_slot in existing_raw:
                raw_images[cam_slot] = existing_raw[cam_slot]
            else:
                raise RuntimeError(
                    f"RTX renderer missing non-blacked camera {cam_slot!r} for case {case_id}"
                )
        obs["raw_images"] = raw_images


def _pop_and_submit_slot_video(
    slot: int,
    slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]],
    *,
    video_dir: Path | None,
    video_executor: ThreadPoolExecutor | None,
    video_futures: list[Any],
) -> None:
    """Pop completed episode frames for ``slot`` before slot reuse and submit async MP4 write."""
    entry = slot_video_frames.pop(slot, None)
    if entry is None or video_dir is None or video_executor is None:
        return
    vid_case_id, vid_frames = entry
    if vid_frames:
        video_futures.append(
            video_executor.submit(
                _write_diagnostic_video,
                vid_frames,
                video_dir / f"{vid_case_id}.mp4",
            )
        )


def _env_child_main(
    conn: Any,
    phys_gpu_id: str,
    worker_cfg: dict[str, Any],
) -> None:
    """Isolated environment subprocess executing ``EpisodeSession`` on one physical GPU."""
    renderer = str(worker_cfg.get("renderer", "mujoco"))
    use_isaac_rtx = renderer == "isaac_rtx"
    isaac_rtx_cameras = str(worker_cfg.get("isaac_rtx_cameras", "all") or "all")
    needs_mujoco_egl = (not use_isaac_rtx) or (isaac_rtx_cameras != "all")
    if needs_mujoco_egl:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["EGL_DEVICE_ID"] = str(phys_gpu_id)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu_id)
    else:
        for env_key in (
            "MUJOCO_GL",
            "PYOPENGL_PLATFORM",
            "EGL_DEVICE_ID",
            "MUJOCO_EGL_DEVICE_ID",
        ):
            os.environ.pop(env_key, None)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from evaluations.vla_sim.panel import reconstruct_case_world
    from evaluations.vla_sim.rollout import EpisodeSession

    asset_overrides = worker_cfg.get("asset_overrides")
    isaac_asset_cache_dir = worker_cfg.get("isaac_asset_cache_dir")

    try:
        while True:
            msg = conn.recv()
            if msg is None or msg.get("cmd") == "shutdown":
                break
            if msg.get("cmd") != "start_case":
                raise RuntimeError(
                    f"Unexpected command in env child: {msg.get('cmd')!r}"
                )

            case = msg["case"]
            eval_seed = int(msg["eval_seed"])
            session_cfg = msg.get("session_cfg")
            eff_cfg = (
                {**worker_cfg, **session_cfg}
                if isinstance(session_cfg, dict) and session_cfg
                else worker_cfg
            )
            case_video_dir = (
                Path(eff_cfg["video_dir"]) if eff_cfg.get("video_dir") else None
            )
            raw_rtx_size = eff_cfg.get("isaac_render_size")
            rtx_render_size = (
                (int(raw_rtx_size[0]), int(raw_rtx_size[1]))
                if raw_rtx_size is not None
                else None
            )
            try:
                with reconstruct_case_world(
                    case,
                    asset_overrides=asset_overrides,
                    egl=needs_mujoco_egl,
                    verify=True,
                ) as ctx:
                    rtx_camera_slots = (
                        _resolve_rtx_camera_slots(
                            isaac_rtx_cameras, int(eff_cfg["cams"])
                        )
                        if use_isaac_rtx
                        else None
                    )
                    session = EpisodeSession(
                        world=ctx["world"],
                        scene=ctx["scene"],
                        layout=ctx["layout"],
                        task=ctx["task"],
                        cfg=ctx["cfg"],
                        action_representation=eff_cfg["action_representation"],
                        action_horizon=int(eff_cfg["action_horizon"]),
                        action_dim=int(eff_cfg["action_dim"]),
                        max_steps=int(case["max_steps"]),
                        exec_chunk=int(eff_cfg["exec_chunk"]),
                        controller=eff_cfg["controller"],
                        max_joint_delta_rad=float(eff_cfg["max_joint_delta_rad"]),
                        cams=int(eff_cfg["cams"]),
                        blackout_external=bool(eff_cfg["blackout_external"]),
                        blackout_wrist=bool(eff_cfg["blackout_wrist"]),
                        save_video=bool(eff_cfg["save_video"]) and not use_isaac_rtx,
                        render_observations=not use_isaac_rtx,
                        asset_cache_dir=isaac_asset_cache_dir
                        if use_isaac_rtx
                        else None,
                        scene_id=f"{case['case_id']}__{eval_seed}",
                        capture_real_for_video=bool(eff_cfg["save_video"]),
                        rtx_camera_slots=rtx_camera_slots,
                        rtx_render_size=rtx_render_size if use_isaac_rtx else None,
                    )
                    obs = session.get_observation()
                    gen = 0
                    conn.send(
                        {
                            "status": "obs",
                            "case_id": case["case_id"],
                            "gen": gen,
                            "obs": obs,
                        }
                    )

                    while True:
                        step_msg = conn.recv()
                        if step_msg is None or step_msg.get("cmd") == "shutdown":
                            return
                        raw_chunk = step_msg["action_chunk"]
                        next_obs, done, res = session.step_chunk(raw_chunk)
                        gen += 1
                        if done:
                            assert res is not None
                            if (
                                not use_isaac_rtx
                                and case_video_dir is not None
                                and res.video_frames
                            ):
                                _write_diagnostic_video(
                                    res.video_frames,
                                    case_video_dir / f"{case['case_id']}.mp4",
                                )
                            case_record = {
                                "case_id": case["case_id"],
                                "suite": case["suite"],
                                "prompt_exact": case["prompt"],
                                "episode_seed": int(case["episode_seed"]),
                                "eval_seed": eval_seed,
                                "strict_success": bool(res.strict_success),
                                "failure_mode": str(res.failure_mode),
                                "steps": int(res.steps),
                                "chunks": int(res.chunks),
                                "ik_fallback_steps": int(res.ik_fallback_steps),
                                "wall_s": float(res.wall_s),
                                "gpu_id": str(phys_gpu_id),
                                "tags": dict(case.get("tags") or {}),
                                "verdict_metrics": dict(res.verdict_metrics),
                                "telemetry": dict(res.telemetry),
                            }
                            conn.send({"status": "done", "result": case_record})
                            break
                        conn.send(
                            {
                                "status": "obs",
                                "case_id": case["case_id"],
                                "gen": gen,
                                "obs": next_obs,
                            }
                        )
            except Exception as exc:
                conn.send(
                    {
                        "status": "error",
                        "case_id": case.get("case_id"),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        conn.close()


def _configure_gpu_worker_env(
    phys_gpu_id: str,
    cfg: dict[str, Any],
) -> tuple[str, bool, str, bool, str]:
    """Configure CUDA, cache directories, and EGL environment variables for a GPU worker."""
    renderer = str(cfg.get("renderer", "mujoco"))
    use_isaac_rtx = renderer == "isaac_rtx"
    isaac_rtx_cameras = str(cfg.get("isaac_rtx_cameras", "all") or "all")
    needs_mujoco_egl = (not use_isaac_rtx) or (isaac_rtx_cameras != "all")
    isaac_cache_dir = str(cfg.get("isaac_cache_dir") or "")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu_id)
    if isaac_cache_dir:
        torch_cache_root = Path(isaac_cache_dir) / "torch_cache" / f"gpu{phys_gpu_id}"
        for env_key, sub in (
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("TRITON_CACHE_DIR", "triton"),
            ("TMPDIR", "tmp"),
        ):
            sub_dir = torch_cache_root / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            os.environ[env_key] = str(sub_dir)

    if needs_mujoco_egl:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["EGL_DEVICE_ID"] = str(phys_gpu_id)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu_id)
    else:
        for env_key in (
            "MUJOCO_GL",
            "PYOPENGL_PLATFORM",
            "EGL_DEVICE_ID",
            "MUJOCO_EGL_DEVICE_ID",
        ):
            os.environ.pop(env_key, None)

    return renderer, use_isaac_rtx, isaac_rtx_cameras, needs_mujoco_egl, isaac_cache_dir


def _load_worker_policy(model_cfg: dict[str, Any]) -> Any:
    """Load one policy (Pi0.5, GR00T-N1.7, or remote bridge) on ``cuda:0``."""
    from evaluations.vla_sim.policy import load_vla_sim_policy

    flow_time_wrist_route_mode = str(
        model_cfg.get("flow_time_wrist_route", "none") or "none"
    )
    flow_time_wrist_tau = float(model_cfg.get("flow_time_wrist_tau", 0.6303))
    raw_num_steps = model_cfg.get("num_steps")
    policy_kwargs: dict[str, Any] = {
        "device": "cuda:0",
        "exec_chunk": int(model_cfg["exec_chunk"]),
        "num_steps": int(raw_num_steps) if raw_num_steps is not None else None,
        "attention_backend": str(model_cfg["attention_backend"]),
        "merge_mode": model_cfg["merge_mode"],
        "base_ckpt": model_cfg["base_ckpt"],
        "ref_assets_path": model_cfg["ref_assets_path"],
        "backbone_model_path": model_cfg.get("backbone_model_path"),
        "torch_compile": bool(model_cfg.get("torch_compile", False)),
        "flow_time_wrist_route": (
            flow_time_wrist_route_mode,
            flow_time_wrist_tau,
        ),
    }
    return load_vla_sim_policy(model_cfg["model_path"], **policy_kwargs)


def _spawn_env_children(
    phys_gpu_id: str,
    n_envs: int,
    worker_cfg: dict[str, Any],
    *,
    needs_mujoco_egl: bool,
) -> tuple[list[Any], list[Any]]:
    """Spawn ``n_envs`` isolated simulator subprocesses and return ``(procs, conns)``."""
    procs: list[Any] = []
    conns: list[Any] = []
    ctx = mp.get_context("spawn")
    for _ in range(int(n_envs)):
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        if needs_mujoco_egl:
            os.environ["EGL_DEVICE_ID"] = str(phys_gpu_id)
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu_id)
        p = ctx.Process(
            target=_env_child_main,
            args=(child_conn, phys_gpu_id, worker_cfg),
        )
        p.start()
        child_conn.close()
        procs.append(p)
        conns.append(parent_conn)
    return procs, conns


def _create_rtx_pool(
    phys_gpu_id: str,
    cfg: dict[str, Any],
    *,
    n_envs: int,
    default_render_size: tuple[int, int],
    isaac_asset_cache_dir: str | None,
) -> Any:
    """Instantiate an ``IsaacRtxRendererPool`` for local UDS or remote TCP rendering."""
    from evaluations.vla_sim.renderers.isaac_rtx_client import IsaacRtxRendererPool

    remote_gpus = tuple(
        str(g).strip() for g in (cfg.get("isaac_remote_gpus") or ()) if str(g).strip()
    )
    raw_render_workers = int(cfg.get("isaac_render_workers", 1))
    if remote_gpus:
        render_workers = max(1, raw_render_workers)
        total_workers = len(remote_gpus) * render_workers
    else:
        render_workers = max(1, min(raw_render_workers, int(n_envs)))
        total_workers = render_workers

    raw_slots = int(cfg.get("isaac_slots_per_worker", 0))
    slots_per_worker = (
        max(1, (int(n_envs) + total_workers - 1) // total_workers)
        if raw_slots <= 0
        else raw_slots
    )
    effective_waves = _resolve_pipeline_waves(
        int(cfg.get("pipeline_waves", 0)),
        renderer="isaac_rtx",
        n_envs=int(n_envs),
    )
    return IsaacRtxRendererPool(
        phys_gpu_id=phys_gpu_id,
        isaac_python=str(cfg["isaac_python"]),
        cache_dir=str(cfg.get("isaac_cache_dir") or ""),
        workcell_usd=str(cfg["isaac_workcell_usd"]),
        robot_usd_dir=str(cfg["isaac_robot_usd_dir"]),
        render_size=default_render_size,
        render_workers=render_workers,
        slots_per_worker=slots_per_worker,
        aa_mode=str(cfg.get("isaac_aa_mode", "auto")),
        envs_per_gpu=int(n_envs),
        remote_ssh=str(cfg.get("isaac_remote_ssh", "") or ""),
        remote_ssh_port=int(cfg.get("isaac_remote_ssh_port", 22)),
        remote_host=str(cfg.get("isaac_remote_host", "") or ""),
        remote_gpus=remote_gpus,
        remote_port_base=int(cfg.get("isaac_remote_port_base", 29200)),
        remote_ssh_tunnel=bool(cfg.get("isaac_remote_ssh_tunnel", False)),
        asset_cache_dir=isaac_asset_cache_dir,
        pipeline_waves=effective_waves,
    )


def _teardown_worker_resources(
    *,
    conns: list[Any],
    procs: list[Any],
    rtx_pool: Any,
    video_executor: ThreadPoolExecutor | None,
    video_futures: list[Any],
) -> None:
    """Cleanly shut down env children, RTX renderer pool, and video writer executor."""
    for conn in conns:
        try:
            conn.send({"cmd": "shutdown"})
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
    if rtx_pool is not None:
        try:
            rtx_pool.close()
        except Exception:
            pass
    join_deadline = time.monotonic() + 10.0
    for p in procs:
        remaining = max(0.05, join_deadline - time.monotonic())
        p.join(timeout=remaining)
    for p in procs:
        if p.is_alive():
            p.terminate()
    term_deadline = time.monotonic() + 5.0
    for p in procs:
        if p.is_alive():
            remaining = max(0.05, term_deadline - time.monotonic())
            p.join(timeout=remaining)
    if video_executor is not None:
        for fut in video_futures:
            try:
                fut.result()
            except Exception:
                pass
        video_executor.shutdown(wait=True)


def _run_worker_cases(
    *,
    cases: list[dict[str, Any]],
    policy: Any,
    conns: list[Any],
    phys_gpu_id: str,
    model_cfg: dict[str, Any],
    rtx_pool: Any,
    default_render_size: tuple[int, int],
    video_dir_path: Path | None,
    video_executor: ThreadPoolExecutor | None,
    video_futures: list[Any],
    slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]],
    session_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run all ``cases`` through warm env children with optional 2-wave async RTX/policy overlap."""
    if not cases:
        return []

    renderer = str(model_cfg.get("renderer", "mujoco"))
    use_isaac_rtx = renderer == "isaac_rtx"
    save_video = bool(model_cfg.get("save_video", False))
    cams = int(model_cfg["cams"])
    blackout_external = bool(model_cfg["blackout_external"])
    blackout_wrist = bool(model_cfg["blackout_wrist"])
    eval_seed = int(model_cfg["eval_seed"])

    # Longest-horizon-first local queue for balanced batched inference.
    pending = sorted(cases, key=lambda c: (-int(c["max_steps"]), str(c["case_id"])))
    n_slots = min(len(conns), len(pending))
    effective_waves = _resolve_pipeline_waves(
        int(model_cfg.get("pipeline_waves", 0)),
        renderer=renderer,
        n_envs=n_slots,
    )
    if effective_waves == 2:
        half = n_slots // 2
        wave_slots: list[list[int]] = [list(range(0, half)), list(range(half, n_slots))]
    else:
        wave_slots = [list(range(n_slots))]

    wave_active: list[set[int]] = [set() for _ in wave_slots]
    next_idx = 0
    completed: list[dict[str, Any]] = []

    def _dispatch(slot: int, wave_idx: int) -> None:
        nonlocal next_idx
        if next_idx < len(pending):
            case = pending[next_idx]
            next_idx += 1
            start_msg: dict[str, Any] = {
                "cmd": "start_case",
                "case": case,
                "eval_seed": eval_seed,
            }
            if session_cfg is not None:
                start_msg["session_cfg"] = session_cfg
            conns[slot].send(start_msg)
            wave_active[wave_idx].add(slot)

    def _collect_and_render_wave(
        wave_idx: int,
    ) -> tuple[list[int], list[dict[str, Any]], list[str], list[int]]:
        obs_slots: list[int] = []
        obs_list: list[dict[str, Any]] = []
        case_ids: list[str] = []
        generations: list[int] = []

        for slot in sorted(wave_active[wave_idx]):
            reply = conns[slot].recv()
            status = reply.get("status")
            if status == "obs":
                obs_slots.append(slot)
                obs_list.append(reply["obs"])
                case_ids.append(str(reply["case_id"]))
                generations.append(int(reply["gen"]))
            elif status == "done":
                if use_isaac_rtx and save_video:
                    _pop_and_submit_slot_video(
                        slot,
                        slot_video_frames,
                        video_dir=video_dir_path,
                        video_executor=video_executor,
                        video_futures=video_futures,
                    )
                completed.append(reply["result"])
                wave_active[wave_idx].remove(slot)
                _dispatch(slot, wave_idx)
            elif status == "error":
                raise RuntimeError(
                    f"Env worker on GPU {phys_gpu_id} failed on case {reply.get('case_id')}: {reply.get('error')}"
                )
            else:
                raise RuntimeError(f"Unexpected env reply status: {status!r}")

        if obs_slots and use_isaac_rtx:
            assert rtx_pool is not None
            requests: list[dict[str, Any]] = []
            batch_render_size = default_render_size
            for slot, obs in zip(obs_slots, obs_list, strict=True):
                rs = obs.pop("render_state")
                fs = rs["frame_state"]
                if "render_size" in fs:
                    batch_render_size = (
                        int(fs["render_size"][0]),
                        int(fs["render_size"][1]),
                    )
                else:
                    cams_meta = fs.get("cameras") or {}
                    if cams_meta:
                        first_cam = next(iter(cams_meta.values()))
                        if "width" in first_cam and "height" in first_cam:
                            batch_render_size = (
                                int(first_cam["width"]),
                                int(first_cam["height"]),
                            )
                req = dict(fs)
                req["slot_idx"] = slot
                req["slot_id"] = slot
                manifest = rs.get("scene_manifest")
                if manifest is not None:
                    req["scene_manifest"] = manifest
                requests.append(req)
            needs_rtx_rpc = any(
                req.get("scene_manifest") is not None
                or req.get("cameras") is None
                or len(req["cameras"]) > 0
                for req in requests
            )
            rendered_batch = (
                rtx_pool.render_batch(requests)
                if needs_rtx_rpc
                else [{} for _ in requests]
            )
            _apply_rtx_rendered_batch(
                obs_slots,
                obs_list,
                case_ids,
                rendered_batch,
                cams=cams,
                render_size=batch_render_size,
                blackout_external=blackout_external,
                blackout_wrist=blackout_wrist,
                save_video=save_video,
                slot_video_frames=slot_video_frames,
            )

        return obs_slots, obs_list, case_ids, generations

    for w_idx, slots in enumerate(wave_slots):
        for slot in slots:
            _dispatch(slot, w_idx)

    if effective_waves == 1:
        while wave_active[0]:
            obs_slots, obs_list, case_ids, generations = _collect_and_render_wave(0)
            if obs_slots:
                chunks = policy.predict_batch(
                    obs_list, case_ids, generations, eval_seed=eval_seed
                )
                for idx, slot in enumerate(obs_slots):
                    conns[slot].send({"cmd": "step_chunk", "action_chunk": chunks[idx]})
        return completed

    pipeline_executor = ThreadPoolExecutor(max_workers=1)
    try:
        pending_fut: tuple[int, Future[Any]] | None = None
        if wave_active[0]:
            pending_fut = (0, pipeline_executor.submit(_collect_and_render_wave, 0))
        elif wave_active[1]:
            pending_fut = (1, pipeline_executor.submit(_collect_and_render_wave, 1))

        while pending_fut is not None:
            w, fut = pending_fut
            pending_fut = None
            obs_slots, obs_list, case_ids, generations = fut.result()
            other = 1 - w

            if obs_slots:
                if wave_active[other]:
                    pending_fut = (
                        other,
                        pipeline_executor.submit(_collect_and_render_wave, other),
                    )
                chunks = policy.predict_batch(
                    obs_list, case_ids, generations, eval_seed=eval_seed
                )
                for idx, slot in enumerate(obs_slots):
                    conns[slot].send({"cmd": "step_chunk", "action_chunk": chunks[idx]})
                if pending_fut is None and wave_active[w]:
                    pending_fut = (
                        w,
                        pipeline_executor.submit(_collect_and_render_wave, w),
                    )
            else:
                if wave_active[other]:
                    pending_fut = (
                        other,
                        pipeline_executor.submit(_collect_and_render_wave, other),
                    )
                elif wave_active[w]:
                    pending_fut = (
                        w,
                        pipeline_executor.submit(_collect_and_render_wave, w),
                    )
    finally:
        pipeline_executor.shutdown(wait=True)

    return completed


def _gpu_worker_main(
    result_q: Any,
    phys_gpu_id: str,
    model_cfg: dict[str, Any],
    cases: list[dict[str, Any]],
) -> None:
    """Dedicated GPU worker: loads model -> applies @merge -> spawns env children -> runs batched loop."""
    signal.signal(signal.SIGTERM, _raise_system_exit)
    (
        renderer,
        use_isaac_rtx,
        isaac_rtx_cameras,
        needs_mujoco_egl,
        isaac_cache_dir,
    ) = _configure_gpu_worker_env(phys_gpu_id, model_cfg)

    import torch

    policy: Any = None
    rtx_pool: Any = None
    rtx_boot_executor: ThreadPoolExecutor | None = None
    rtx_boot_future: Future[Any] | None = None
    video_executor: ThreadPoolExecutor | None = None
    video_futures: list[Any] = []
    procs: list[Any] = []
    conns: list[Any] = []
    try:
        n_envs = max(1, min(int(model_cfg["envs_per_gpu"]), max(len(cases), 1)))
        isaac_asset_cache_dir = (
            str(Path(isaac_cache_dir) / "asset_cache")
            if use_isaac_rtx and isaac_cache_dir
            else None
        )
        raw_rtx_size = model_cfg.get("isaac_render_size")
        default_render_size = (
            (int(raw_rtx_size[0]), int(raw_rtx_size[1]))
            if raw_rtx_size is not None
            else (624, 352)
        )
        is_remote_rtx = use_isaac_rtx and bool(model_cfg.get("isaac_remote_gpus"))
        if is_remote_rtx and cases:
            # Overlap remote SSH Isaac RTX startup with local policy loading.
            rtx_boot_executor = ThreadPoolExecutor(max_workers=1)
            rtx_boot_future = rtx_boot_executor.submit(
                _create_rtx_pool,
                phys_gpu_id,
                model_cfg,
                n_envs=n_envs,
                default_render_size=default_render_size,
                isaac_asset_cache_dir=isaac_asset_cache_dir,
            )

        # 1. Load model to GPU and perform CPU base load + in-place @merge BEFORE spawning env children.
        policy = _load_worker_policy(model_cfg)
        policy_meta = policy.metadata

        if not cases:
            result_q.put(
                {
                    "gpu_id": phys_gpu_id,
                    "policy_meta": policy_meta,
                    "cases": [],
                }
            )
            return

        # 2. Spawn parallel env child processes on the same physical GPU.
        worker_cfg = {
            "renderer": renderer,
            "isaac_rtx_cameras": isaac_rtx_cameras,
            "action_representation": policy.action_representation,
            "action_horizon": policy.action_horizon,
            "action_dim": policy.action_dim,
            "exec_chunk": int(model_cfg["exec_chunk"]),
            "controller": str(model_cfg["controller"]),
            "max_joint_delta_rad": float(model_cfg["max_joint_delta_rad"]),
            "cams": int(model_cfg["cams"]),
            "blackout_external": bool(model_cfg["blackout_external"]),
            "blackout_wrist": bool(model_cfg["blackout_wrist"]),
            "save_video": bool(model_cfg["save_video"]),
            "video_dir": model_cfg.get("video_dir"),
            "asset_overrides": model_cfg.get("asset_overrides"),
            "isaac_asset_cache_dir": isaac_asset_cache_dir,
            "isaac_render_size": raw_rtx_size,
        }
        procs, conns = _spawn_env_children(
            phys_gpu_id, n_envs, worker_cfg, needs_mujoco_egl=needs_mujoco_egl
        )

        save_video = bool(model_cfg["save_video"])
        video_dir_path = (
            Path(model_cfg["video_dir"]) if model_cfg.get("video_dir") else None
        )
        slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]] = {}
        if use_isaac_rtx:
            if rtx_boot_future is not None:
                rtx_pool = rtx_boot_future.result()
                rtx_boot_future = None
            else:
                rtx_pool = _create_rtx_pool(
                    phys_gpu_id,
                    model_cfg,
                    n_envs=n_envs,
                    default_render_size=default_render_size,
                    isaac_asset_cache_dir=isaac_asset_cache_dir,
                )
            if save_video and video_dir_path is not None:
                video_executor = ThreadPoolExecutor(max_workers=1)

        completed = _run_worker_cases(
            cases=cases,
            policy=policy,
            conns=conns,
            phys_gpu_id=phys_gpu_id,
            model_cfg=model_cfg,
            rtx_pool=rtx_pool,
            default_render_size=default_render_size,
            video_dir_path=video_dir_path,
            video_executor=video_executor,
            video_futures=video_futures,
            slot_video_frames=slot_video_frames,
            session_cfg=None,
        )

        for fut in video_futures:
            fut.result()

        result_q.put(
            {
                "gpu_id": phys_gpu_id,
                "policy_meta": policy_meta,
                "cases": completed,
            }
        )
    except Exception as exc:
        result_q.put(
            {
                "gpu_id": phys_gpu_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    finally:
        if rtx_boot_future is not None and rtx_pool is None:
            try:
                rtx_pool = rtx_boot_future.result()
            except Exception:
                rtx_pool = None
        if rtx_boot_executor is not None:
            rtx_boot_executor.shutdown(wait=True)
        _teardown_worker_resources(
            conns=conns,
            procs=procs,
            rtx_pool=rtx_pool,
            video_executor=video_executor,
            video_futures=video_futures,
        )
        if policy is not None:
            del policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _policy_compile_signature(
    policy: Any, job_model_cfg: dict[str, Any]
) -> tuple[Any, ...]:
    """Return a signature identifying whether torch.compile caches can be reused."""
    return (
        f"{type(policy).__module__}.{type(policy).__qualname__}",
        getattr(policy, "action_representation", None),
        int(getattr(policy, "action_horizon", 0)),
        int(getattr(policy, "action_dim", 0)),
        str(job_model_cfg.get("attention_backend", "")),
        bool(job_model_cfg.get("torch_compile", False)),
    )


def _reset_dynamo_if_available(torch_mod: Any) -> None:
    dynamo = getattr(torch_mod, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "reset"):
        dynamo.reset()


def _persistent_gpu_worker_main(
    job_q: Any,
    result_q: Any,
    phys_gpu_id: str,
    base_cfg: dict[str, Any],
) -> None:
    """Persistent GPU worker reusing warm env children & Isaac RTX pool across checkpoints."""
    signal.signal(signal.SIGTERM, _raise_system_exit)
    (
        renderer,
        use_isaac_rtx,
        isaac_rtx_cameras,
        needs_mujoco_egl,
        isaac_cache_dir,
    ) = _configure_gpu_worker_env(phys_gpu_id, base_cfg)

    import torch

    policy: Any = None
    rtx_pool: Any = None
    rtx_boot_executor: ThreadPoolExecutor | None = None
    rtx_boot_future: Future[Any] | None = None
    video_executor: ThreadPoolExecutor | None = None
    video_futures: list[Any] = []
    procs: list[Any] = []
    conns: list[Any] = []
    current_job_id: Any = None
    prev_compile_sig: tuple[Any, ...] | None = None
    any_torch_compiled = False
    try:
        n_envs = max(1, int(base_cfg["envs_per_gpu"]))
        isaac_asset_cache_dir = (
            str(Path(isaac_cache_dir) / "asset_cache")
            if use_isaac_rtx and isaac_cache_dir
            else None
        )
        raw_rtx_size = base_cfg.get("isaac_render_size")
        default_render_size = (
            (int(raw_rtx_size[0]), int(raw_rtx_size[1]))
            if raw_rtx_size is not None
            else (624, 352)
        )
        worker_cfg = {
            "renderer": renderer,
            "isaac_rtx_cameras": isaac_rtx_cameras,
            "action_representation": "absolute",
            "action_horizon": int(base_cfg["exec_chunk"]),
            "action_dim": 8,
            "exec_chunk": int(base_cfg["exec_chunk"]),
            "controller": str(base_cfg["controller"]),
            "max_joint_delta_rad": float(base_cfg["max_joint_delta_rad"]),
            "cams": int(base_cfg["cams"]),
            "blackout_external": bool(base_cfg["blackout_external"]),
            "blackout_wrist": bool(base_cfg["blackout_wrist"]),
            "save_video": bool(base_cfg.get("save_video", False)),
            "video_dir": None,
            "asset_overrides": base_cfg.get("asset_overrides"),
            "isaac_asset_cache_dir": isaac_asset_cache_dir,
            "isaac_render_size": raw_rtx_size,
        }
        procs, conns = _spawn_env_children(
            phys_gpu_id, n_envs, worker_cfg, needs_mujoco_egl=needs_mujoco_egl
        )

        is_remote_rtx = use_isaac_rtx and bool(base_cfg.get("isaac_remote_gpus"))
        if use_isaac_rtx:
            if is_remote_rtx:
                # Overlap remote SSH RTX pool startup with first checkpoint policy load.
                rtx_boot_executor = ThreadPoolExecutor(max_workers=1)
                rtx_boot_future = rtx_boot_executor.submit(
                    _create_rtx_pool,
                    phys_gpu_id,
                    base_cfg,
                    n_envs=n_envs,
                    default_render_size=default_render_size,
                    isaac_asset_cache_dir=isaac_asset_cache_dir,
                )
            else:
                rtx_pool = _create_rtx_pool(
                    phys_gpu_id,
                    base_cfg,
                    n_envs=n_envs,
                    default_render_size=default_render_size,
                    isaac_asset_cache_dir=isaac_asset_cache_dir,
                )

        slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]] = {}

        while True:
            job = job_q.get()
            if job is None:
                break
            current_job_id = job.get("job_id")
            job_model_cfg = dict(base_cfg)
            job_model_cfg.update(job["model_cfg"])
            job_cases = job["cases"]
            video_futures = []
            per_instance_compile = False
            try:
                policy = _load_worker_policy(job_model_cfg)
                policy_meta = policy.metadata

                job_compiled = bool(job_model_cfg.get("torch_compile", False))
                compile_sig = _policy_compile_signature(policy, job_model_cfg)
                per_instance_compile = bool(
                    getattr(policy, "per_instance_compile", False)
                    or type(policy).__name__ == "GeoDitVlaSimPolicy"
                )
                if (
                    prev_compile_sig is not None
                    and any_torch_compiled
                    and compile_sig != prev_compile_sig
                ):
                    _reset_dynamo_if_available(torch)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                prev_compile_sig = compile_sig
                if job_compiled or per_instance_compile:
                    any_torch_compiled = True

                if rtx_boot_future is not None and rtx_pool is None:
                    rtx_pool = rtx_boot_future.result()
                    rtx_boot_future = None
                    if rtx_boot_executor is not None:
                        rtx_boot_executor.shutdown(wait=True)
                        rtx_boot_executor = None

                if not job_cases:
                    completed: list[dict[str, Any]] = []
                else:
                    save_video = bool(job_model_cfg.get("save_video", False))
                    video_dir_path = (
                        Path(job_model_cfg["video_dir"])
                        if job_model_cfg.get("video_dir")
                        else None
                    )
                    if (
                        use_isaac_rtx
                        and save_video
                        and video_dir_path is not None
                        and video_executor is None
                    ):
                        video_executor = ThreadPoolExecutor(max_workers=1)
                    session_cfg = {
                        "action_representation": policy.action_representation,
                        "action_horizon": int(policy.action_horizon),
                        "action_dim": int(policy.action_dim),
                        "video_dir": job_model_cfg.get("video_dir"),
                        "blackout_external": bool(job_model_cfg["blackout_external"]),
                        "blackout_wrist": bool(job_model_cfg["blackout_wrist"]),
                        "save_video": save_video,
                    }
                    completed = _run_worker_cases(
                        cases=job_cases,
                        policy=policy,
                        conns=conns,
                        phys_gpu_id=phys_gpu_id,
                        model_cfg=job_model_cfg,
                        rtx_pool=rtx_pool,
                        default_render_size=default_render_size,
                        video_dir_path=video_dir_path,
                        video_executor=video_executor,
                        video_futures=video_futures,
                        slot_video_frames=slot_video_frames,
                        session_cfg=session_cfg,
                    )
                    for fut in video_futures:
                        fut.result()

                result_q.put(
                    {
                        "gpu_id": phys_gpu_id,
                        "job_id": current_job_id,
                        "policy_meta": policy_meta,
                        "cases": completed,
                    }
                )
            finally:
                for fut in video_futures:
                    try:
                        fut.result()
                    except Exception:
                        pass
                video_futures.clear()
                slot_video_frames.clear()
                if policy is not None:
                    del policy
                    policy = None
                if per_instance_compile:
                    _reset_dynamo_if_available(torch)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    except Exception as exc:
        result_q.put(
            {
                "gpu_id": phys_gpu_id,
                "job_id": current_job_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    finally:
        if rtx_boot_future is not None and rtx_pool is None:
            try:
                rtx_pool = rtx_boot_future.result()
            except Exception:
                rtx_pool = None
        if rtx_boot_executor is not None:
            rtx_boot_executor.shutdown(wait=True)
        _teardown_worker_resources(
            conns=conns,
            procs=procs,
            rtx_pool=rtx_pool,
            video_executor=video_executor,
            video_futures=video_futures,
        )
        if policy is not None:
            del policy
        if any_torch_compiled:
            _reset_dynamo_if_available(torch)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _rate(num: int, den: int) -> float:
    return round(float(num) / float(den), 5) if den > 0 else 0.0


def _bucket_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    succ = sum(1 for r in records if r["strict_success"])
    return {
        "trials": n,
        "strict_success": succ,
        "strict_success_rate": _rate(succ, n),
    }


def _aggregate_suite(suite: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    succ = sum(1 for r in records if r["strict_success"])
    approach_10 = sum(
        1 for r in records if (r.get("telemetry") or {}).get("approach_10cm")
    )
    approach_5 = sum(
        1 for r in records if (r.get("telemetry") or {}).get("approach_5cm")
    )
    contact = sum(
        1
        for r in records
        if (r.get("telemetry") or {}).get("correct_target_contact_ever")
    )
    wrong_lift = sum(
        1 for r in records if (r.get("telemetry") or {}).get("wrong_object_lift")
    )
    pol_fail = sum(
        1
        for r in records
        if str(r["failure_mode"]).startswith("policy_action_failure:")
    )
    sim_fail = sum(
        1 for r in records if str(r["failure_mode"]).startswith("simulation_failure:")
    )

    by_regime_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_counter: Counter[str] = Counter()
    bucket_counter: Counter[str] = Counter()
    for r in records:
        regime = str((r.get("tags") or {}).get("pose_regime", "unknown"))
        by_regime_groups[regime].append(r)
        if not r["strict_success"]:
            fail_counter[str(r["failure_mode"])] += 1
        bucket = (r.get("telemetry") or {}).get("failure_bucket")
        if bucket is not None:
            bucket_counter[str(bucket)] += 1

    out: dict[str, Any] = {
        "trials": n,
        "strict_success": succ,
        "strict_success_rate": _rate(succ, n),
        "approach_10cm_rate": _rate(approach_10, n),
        "approach_5cm_rate": _rate(approach_5, n),
        "correct_target_contact_rate": _rate(contact, n),
        "wrong_object_lift_rate": _rate(wrong_lift, n),
        "policy_action_failure": pol_fail,
        "simulation_failure": sim_fail,
        "mean_steps": round(float(np.mean([r["steps"] for r in records])), 2)
        if n
        else 0.0,
        "mean_ik_fallback_steps": round(
            float(np.mean([r["ik_fallback_steps"] for r in records])), 2
        )
        if n
        else 0.0,
        "by_pose_regime": {
            k: _bucket_summary(v) for k, v in sorted(by_regime_groups.items())
        },
        "failure_breakdown": dict(sorted(fail_counter.items())),
        "failure_bucket_breakdown": dict(sorted(bucket_counter.items())),
    }

    if suite == "pick_ood":
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            tags = r.get("tags") or {}
            sub = str(tags.get("sub_bucket", "unknown"))
            by_sub[sub].append(r)
            if sub == "ood_eval_mesh":
                aid = str(tags.get("target_asset_id", "unknown"))
                by_asset[aid].append(r)
            if sub == "target_switch" and tags.get("pair_id"):
                pairs[str(tags["pair_id"])].append(r)

        both_ok = 0
        one_ok = 0
        zero_ok = 0
        pair_cases_total = 0
        pair_wrong_picked = 0
        for p_recs in pairs.values():
            s_cnt = sum(1 for r in p_recs if r["strict_success"])
            if len(p_recs) == 2:
                if s_cnt == 2:
                    both_ok += 1
                elif s_cnt == 1:
                    one_ok += 1
                else:
                    zero_ok += 1
            for r in p_recs:
                pair_cases_total += 1
                if r["telemetry"].get("wrong_object_lift"):
                    pair_wrong_picked += 1

        total_pairs = sum(1 for p_recs in pairs.values() if len(p_recs) == 2)
        out["by_sub_bucket"] = {
            k: _bucket_summary(v) for k, v in sorted(by_sub.items())
        }
        out["by_target_asset"] = {
            k: _bucket_summary(v) for k, v in sorted(by_asset.items())
        }
        out["target_switch_pairs"] = {
            "total_pairs": total_pairs,
            "both_targets_strict_success": both_ok,
            "both_targets_rate": _rate(both_ok, total_pairs),
            "one_target_only": one_ok,
            "zero_targets": zero_ok,
            "wrong_object_picked_rate": _rate(pair_wrong_picked, pair_cases_total),
        }

    elif suite == "pnp":
        by_fov: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_rec: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            tags = r.get("tags") or {}
            by_fov[str(tags.get("fov_stratum", "unknown"))].append(r)
            by_rec[str(tags.get("receptacle_type", "unknown"))].append(r)
            by_split[str(tags.get("split", "unknown"))].append(r)
        out["fov_stratified"] = {
            "wrist_fov_in": _bucket_summary(by_fov.get("wrist_fov_in", [])),
            "wrist_fov_out": _bucket_summary(by_fov.get("wrist_fov_out", [])),
        }
        out["by_receptacle_type"] = {
            k: _bucket_summary(v) for k, v in sorted(by_rec.items())
        }
        out["by_split"] = {
            "id": _bucket_summary(by_split.get("id", [])),
            "ood": _bucket_summary(by_split.get("ood", [])),
        }

    elif suite == "stacking":
        by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
        xy_offsets: list[float] = []
        drifts: list[float] = []
        for r in records:
            tags = r.get("tags") or {}
            by_split[str(tags.get("split", "unknown"))].append(r)
            vm = r.get("verdict_metrics") or {}
            if "xy_offset_m" in vm and vm["xy_offset_m"] is not None:
                xy_offsets.append(float(vm["xy_offset_m"]))
            if "settle_drift_m" in vm and vm["settle_drift_m"] is not None:
                drifts.append(float(vm["settle_drift_m"]))
        out["by_split"] = {
            "id": _bucket_summary(by_split.get("id", [])),
            "ood_precision": _bucket_summary(by_split.get("ood_precision", [])),
            "ood_visual": _bucket_summary(by_split.get("ood_visual", [])),
        }
        out["mean_xy_offset_m"] = (
            round(float(np.mean(xy_offsets)), 5) if xy_offsets else None
        )
        out["mean_settle_drift_m"] = (
            round(float(np.mean(drifts)), 5) if drifts else None
        )

    return out


def build_eval_report(
    *,
    model_name: str,
    policy_meta: dict[str, Any],
    panel_path: Path,
    panel_sha256: str,
    panel_data: dict[str, Any],
    selected_suites: list[str],
    eval_config: dict[str, Any],
    case_results: list[dict[str, Any]],
    wall_seconds: float,
    git_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical ``vla_sim_eval_v1`` JSON report."""
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in case_results:
        by_suite[str(rec["suite"])].append(rec)

    per_suite: dict[str, Any] = {}
    suite_rates: list[float] = []
    for suite in selected_suites:
        recs = by_suite.get(suite, [])
        if recs:
            agg = _aggregate_suite(suite, recs)
            per_suite[suite] = agg
            suite_rates.append(float(agg["strict_success_rate"]))

    total_trials = len(case_results)
    total_succ = sum(1 for r in case_results if r["strict_success"])
    total_approach_5 = sum(
        1 for r in case_results if (r.get("telemetry") or {}).get("approach_5cm")
    )
    total_wrong = sum(
        1 for r in case_results if (r.get("telemetry") or {}).get("wrong_object_lift")
    )
    total_pol_fail = sum(
        1
        for r in case_results
        if str(r["failure_mode"]).startswith("policy_action_failure:")
    )
    total_sim_fail = sum(
        1
        for r in case_results
        if str(r["failure_mode"]).startswith("simulation_failure:")
    )
    overall_fail_breakdown = Counter(
        str(r["failure_mode"]) for r in case_results if not r["strict_success"]
    )
    overall_bucket_breakdown = Counter(
        str(bucket)
        for r in case_results
        if (bucket := (r.get("telemetry") or {}).get("failure_bucket")) is not None
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluated_at": now_utc(),
        "git_provenance": git_provenance
        if git_provenance is not None
        else collect_git_provenance(),
        "model": {"name": model_name, **policy_meta},
        "panel": {
            "path": str(panel_path),
            "panel_sha256": panel_sha256,
            "master_seed": panel_data.get("master_seed"),
            "suites": selected_suites,
        },
        "config": eval_config,
        "wall_seconds": round(float(wall_seconds), 2),
        "overall": {
            "trials": total_trials,
            "strict_success": total_succ,
            "strict_success_rate": _rate(total_succ, total_trials),
            "macro_suite_success_rate": round(float(np.mean(suite_rates)), 5)
            if suite_rates
            else 0.0,
            "approach_5cm_rate": _rate(total_approach_5, total_trials),
            "wrong_object_lift": total_wrong,
            "policy_action_failure": total_pol_fail,
            "simulation_failure": total_sim_fail,
            "failure_breakdown": dict(sorted(overall_fail_breakdown.items())),
            "failure_bucket_breakdown": dict(sorted(overall_bucket_breakdown.items())),
        },
        "per_suite": per_suite,
        "cases": case_results,
    }
    return report


def _filter_panel_cases(
    panel_data: dict[str, Any],
    *,
    suites: list[str] | None,
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    all_cases = list(panel_data["cases"])
    available_suites = [
        s for s in SUITE_ORDER if any(c["suite"] == s for c in all_cases)
    ]
    if suites:
        unknown = [s for s in suites if s not in SUITE_ORDER]
        if unknown:
            raise ValueError(
                f"Unknown --suites entries: {unknown}; expected subset of {SUITE_ORDER}"
            )
        selected_suites = [s for s in SUITE_ORDER if s in suites]
        filtered = [c for c in all_cases if c["suite"] in selected_suites]
    else:
        selected_suites = available_suites
        filtered = all_cases

    if limit is not None and limit > 0:
        # Balanced per-suite slice when limit < total so smoke tests cover every selected suite.
        by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in filtered:
            by_s[str(c["suite"])].append(c)
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < limit:
            added = False
            for s in selected_suites:
                if idx < len(by_s[s]) and len(picked) < limit:
                    picked.append(by_s[s][idx])
                    added = True
            if not added:
                break
            idx += 1
        # Preserve panel ordering
        picked_ids = {c["case_id"] for c in picked}
        filtered = [c for c in filtered if c["case_id"] in picked_ids]

    return filtered, selected_suites


def _resolve_run_settings(
    args: argparse.Namespace,
    gpus: list[str],
) -> dict[str, Any]:
    """Validate and resolve shared runtime knobs before spawning any GPU workers."""
    from evaluations.vla_sim.policy import normalize_flow_time_wrist_route

    asset_overrides: dict[str, Any] = {}
    if getattr(args, "assets_json", None):
        asset_overrides["assets_json_path"] = str(args.assets_json)
    if getattr(args, "textures_dir", None):
        asset_overrides["textures_dir_path"] = str(args.textures_dir)
    if getattr(args, "embodiment_asset", None):
        asset_overrides["embodiment_asset_path"] = str(args.embodiment_asset)
    if getattr(args, "gripper_lut", None):
        asset_overrides["gripper_lut_path"] = str(args.gripper_lut)

    renderer = str(getattr(args, "renderer", "mujoco") or "mujoco")
    isaac_rtx_cameras = str(getattr(args, "isaac_rtx_cameras", "all") or "all")
    if isaac_rtx_cameras not in ("all", "base", "wrist"):
        raise ValueError(
            f"Invalid --isaac-rtx-cameras {isaac_rtx_cameras!r}; expected 'all', 'base', or 'wrist'"
        )
    isaac_python = str(getattr(args, "isaac_python", "") or "")
    isaac_cache_dir = str(getattr(args, "isaac_cache_dir", "") or "")
    isaac_workcell_usd = str(getattr(args, "isaac_workcell_usd", "") or "")
    isaac_robot_usd_dir = str(getattr(args, "isaac_robot_usd_dir", "") or "")
    isaac_render_workers = int(getattr(args, "isaac_render_workers", 1))
    isaac_slots_per_worker = int(getattr(args, "isaac_slots_per_worker", 0))
    isaac_aa_mode = str(getattr(args, "isaac_aa_mode", "auto") or "auto")
    isaac_render_size = _resolve_isaac_render_size(
        int(getattr(args, "isaac_render_width", 0) or 0),
        int(getattr(args, "isaac_render_height", 0) or 0),
    )
    torch_compile = bool(getattr(args, "torch_compile", False))

    raw_route = str(getattr(args, "flow_time_wrist_route", "none") or "none")
    raw_tau = getattr(args, "flow_time_wrist_tau", 0.6303)
    flow_time_wrist_route, flow_time_wrist_tau = normalize_flow_time_wrist_route(
        (raw_route, raw_tau)
    )

    pipeline_waves_arg = int(getattr(args, "pipeline_waves", 0) or 0)
    envs_per_gpu = int(getattr(args, "envs_per_gpu", 8))
    resolved_pipeline_waves = _resolve_pipeline_waves(
        pipeline_waves_arg,
        renderer=renderer,
        n_envs=envs_per_gpu,
    )

    remote_ssh = str(getattr(args, "isaac_remote_ssh", "") or "").strip()
    remote_ssh_port = int(getattr(args, "isaac_remote_ssh_port", 22) or 22)
    remote_host = str(getattr(args, "isaac_remote_host", "") or "").strip()
    raw_remote_gpus = str(getattr(args, "isaac_remote_gpus", "") or "").strip()
    remote_port_base = int(getattr(args, "isaac_remote_port_base", 29200) or 29200)
    remote_ssh_tunnel = bool(getattr(args, "isaac_remote_ssh_tunnel", False))
    remote_gpus_list = (
        [g.strip() for g in raw_remote_gpus.split(",") if g.strip()]
        if raw_remote_gpus
        else []
    )
    remote_gpu_map: dict[str, tuple[str, ...]] = {}

    if renderer == "isaac_rtx":
        missing = [
            name
            for name, val in (
                ("--isaac-python", isaac_python),
                ("--isaac-cache-dir", isaac_cache_dir),
                ("--isaac-workcell-usd", isaac_workcell_usd),
                ("--isaac-robot-usd-dir", isaac_robot_usd_dir),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                f"--renderer isaac_rtx requires non-empty {', '.join(missing)}"
            )
        any_remote = bool(remote_ssh or remote_host or remote_gpus_list)
        if any_remote:
            missing_remote = [
                name
                for name, val in (
                    ("--isaac-remote-ssh", remote_ssh),
                    ("--isaac-remote-host", remote_host),
                    ("--isaac-remote-gpus", remote_gpus_list),
                )
                if not val
            ]
            if missing_remote:
                raise ValueError(
                    f"Remote Isaac RTX mode requires non-empty {', '.join(missing_remote)}"
                )
            if remote_ssh_port <= 0:
                raise ValueError(
                    f"--isaac-remote-ssh-port must be > 0, got {remote_ssh_port}"
                )
            if remote_port_base <= 0:
                raise ValueError(
                    f"--isaac-remote-port-base must be > 0, got {remote_port_base}"
                )
            slices = partition_remote_gpus(gpus, remote_gpus_list)
            remote_gpu_map = dict(zip(gpus, slices, strict=True))

    return {
        "asset_overrides": asset_overrides or None,
        "renderer": renderer,
        "isaac_rtx_cameras": isaac_rtx_cameras,
        "isaac_python": isaac_python,
        "isaac_cache_dir": isaac_cache_dir,
        "isaac_workcell_usd": isaac_workcell_usd,
        "isaac_robot_usd_dir": isaac_robot_usd_dir,
        "isaac_render_workers": isaac_render_workers,
        "isaac_slots_per_worker": isaac_slots_per_worker,
        "isaac_aa_mode": isaac_aa_mode,
        "isaac_render_size": isaac_render_size,
        "torch_compile": torch_compile,
        "flow_time_wrist_route": flow_time_wrist_route,
        "flow_time_wrist_tau": flow_time_wrist_tau,
        "pipeline_waves_arg": pipeline_waves_arg,
        "resolved_pipeline_waves": resolved_pipeline_waves,
        "isaac_remote_ssh": remote_ssh,
        "isaac_remote_ssh_port": remote_ssh_port,
        "isaac_remote_host": remote_host,
        "isaac_remote_gpus": tuple(remote_gpus_list),
        "isaac_remote_port_base": remote_port_base,
        "isaac_remote_ssh_tunnel": remote_ssh_tunnel,
        "remote_gpu_map": remote_gpu_map,
    }


def _build_eval_config(
    *,
    args: argparse.Namespace,
    settings: dict[str, Any],
    active_gpus: list[str],
    persistent_workers: bool,
) -> dict[str, Any]:
    eval_config: dict[str, Any] = {
        "renderer": settings["renderer"],
        "isaac_rtx_cameras": settings["isaac_rtx_cameras"],
        "cams": int(args.cams),
        "blackout_external": bool(args.blackout_external),
        "blackout_wrist": bool(args.blackout_wrist),
        "controller": str(args.controller),
        "max_joint_delta_rad": float(args.max_joint_delta_rad),
        "exec_chunk": int(args.exec_chunk),
        "num_steps": int(args.num_steps) if args.num_steps is not None else None,
        "attention_backend": str(args.attention_backend),
        "torch_compile": settings["torch_compile"],
        "flow_time_wrist_route": settings["flow_time_wrist_route"],
        "flow_time_wrist_tau": settings["flow_time_wrist_tau"],
        "seed": int(args.seed),
        "gpus": list(active_gpus),
        "envs_per_gpu": int(args.envs_per_gpu),
        "pipeline_waves": settings["resolved_pipeline_waves"],
        "persistent_workers": bool(persistent_workers),
    }
    if settings["renderer"] == "isaac_rtx":
        isaac_rtx_cfg: dict[str, Any] = {
            "cameras": settings["isaac_rtx_cameras"],
            "render_workers": settings["isaac_render_workers"],
            "slots_per_worker": settings["isaac_slots_per_worker"],
            "aa_mode": settings["isaac_aa_mode"],
            "workcell_usd": settings["isaac_workcell_usd"],
            "render_size": (
                list(settings["isaac_render_size"])
                if settings["isaac_render_size"] is not None
                else None
            ),
        }
        if settings["isaac_remote_gpus"]:
            remote_gpu_map = settings["remote_gpu_map"]
            isaac_rtx_cfg["remote"] = {
                "ssh": settings["isaac_remote_ssh"],
                "ssh_port": settings["isaac_remote_ssh_port"],
                "host": settings["isaac_remote_host"],
                "gpus": list(settings["isaac_remote_gpus"]),
                "port_base": settings["isaac_remote_port_base"],
                "ssh_tunnel": settings["isaac_remote_ssh_tunnel"],
                "gpu_partition": {
                    g: list(remote_gpu_map.get(g, ())) for g in active_gpus
                },
            }
        eval_config["isaac_rtx"] = isaac_rtx_cfg
    return eval_config


def _collect_worker_outputs(
    result_q: Any,
    gpu_procs: list[tuple[str, Any]],
) -> list[dict[str, Any]]:
    """Wait for one result message per worker process, failing fast on error or premature exit."""
    worker_outputs: list[dict[str, Any]] = []
    reported_gpus: set[str] = set()
    expected = len(gpu_procs)
    while len(worker_outputs) < expected:
        try:
            wout = result_q.get(timeout=5.0)
        except Empty:
            # Drain any message that landed right before checking exit status.
            drained = False
            while True:
                try:
                    wout = result_q.get_nowait()
                except Empty:
                    break
                if "error" in wout:
                    raise RuntimeError(
                        f"GPU {wout.get('gpu_id')} worker error: {wout['error']}"
                    )
                worker_outputs.append(wout)
                reported_gpus.add(str(wout.get("gpu_id")))
                drained = True
            if drained:
                continue
            for gpu_id, p in gpu_procs:
                if gpu_id not in reported_gpus and not p.is_alive():
                    raise RuntimeError(
                        f"GPU {gpu_id} worker exited prematurely with exitcode={p.exitcode} "
                        "before reporting results"
                    )
            continue
        if "error" in wout:
            raise RuntimeError(
                f"GPU {wout.get('gpu_id')} worker error: {wout['error']}"
            )
        worker_outputs.append(wout)
        reported_gpus.add(str(wout.get("gpu_id")))
    return worker_outputs


def _make_worker_model_cfg(
    *,
    model_path: Path | str,
    merge_mode: str | None,
    base_ckpt: Path | None,
    args: argparse.Namespace,
    settings: dict[str, Any],
    video_dir: str | None,
    assigned_remote_gpus: tuple[str, ...] = (),
) -> dict[str, Any]:
    raw_backbone = getattr(args, "backbone_model_path", None)
    return {
        "model_path": str(model_path),
        "merge_mode": merge_mode,
        "base_ckpt": str(base_ckpt) if base_ckpt is not None else None,
        "ref_assets_path": str(args.ref_assets)
        if args.ref_assets is not None
        else None,
        "backbone_model_path": str(raw_backbone) if raw_backbone is not None else None,
        "exec_chunk": int(args.exec_chunk),
        "num_steps": int(args.num_steps) if args.num_steps is not None else None,
        "attention_backend": str(args.attention_backend),
        "controller": str(args.controller),
        "max_joint_delta_rad": float(args.max_joint_delta_rad),
        "cams": int(args.cams),
        "blackout_external": bool(args.blackout_external),
        "blackout_wrist": bool(args.blackout_wrist),
        "envs_per_gpu": int(args.envs_per_gpu),
        "eval_seed": int(args.seed),
        "save_video": bool(args.save_video),
        "video_dir": video_dir,
        "asset_overrides": settings["asset_overrides"],
        "renderer": settings["renderer"],
        "isaac_rtx_cameras": settings["isaac_rtx_cameras"],
        "isaac_python": settings["isaac_python"],
        "isaac_cache_dir": settings["isaac_cache_dir"],
        "isaac_workcell_usd": settings["isaac_workcell_usd"],
        "isaac_robot_usd_dir": settings["isaac_robot_usd_dir"],
        "isaac_render_workers": settings["isaac_render_workers"],
        "isaac_slots_per_worker": settings["isaac_slots_per_worker"],
        "isaac_aa_mode": settings["isaac_aa_mode"],
        "isaac_render_size": settings["isaac_render_size"],
        "torch_compile": settings["torch_compile"],
        "flow_time_wrist_route": settings["flow_time_wrist_route"],
        "flow_time_wrist_tau": settings["flow_time_wrist_tau"],
        "pipeline_waves": settings["pipeline_waves_arg"],
        "isaac_remote_ssh": settings["isaac_remote_ssh"],
        "isaac_remote_ssh_port": settings["isaac_remote_ssh_port"],
        "isaac_remote_host": settings["isaac_remote_host"],
        "isaac_remote_gpus": assigned_remote_gpus,
        "isaac_remote_port_base": settings["isaac_remote_port_base"],
        "isaac_remote_ssh_tunnel": settings["isaac_remote_ssh_tunnel"],
    }


def _finalize_model_report(
    *,
    model_name: str,
    worker_outputs: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    panel_path: Path,
    panel_data: dict[str, Any],
    panel_sha256: str,
    selected_suites: list[str],
    eval_config: dict[str, Any],
    wall_s: float,
    output_path: Path,
) -> dict[str, Any]:
    policy_meta: dict[str, Any] | None = None
    by_case_id: dict[str, dict[str, Any]] = {}
    for wout in worker_outputs:
        if "error" in wout:
            raise RuntimeError(
                f"GPU {wout.get('gpu_id')} worker error: {wout['error']}"
            )
        if policy_meta is None:
            policy_meta = wout["policy_meta"]
        for rec in wout["cases"]:
            by_case_id[str(rec["case_id"])] = rec

    assert policy_meta is not None
    ordered_results = [by_case_id[str(c["case_id"])] for c in cases]
    report = build_eval_report(
        model_name=model_name,
        policy_meta=policy_meta,
        panel_path=panel_path,
        panel_sha256=panel_sha256,
        panel_data=panel_data,
        selected_suites=selected_suites,
        eval_config=eval_config,
        case_results=ordered_results,
        wall_seconds=wall_s,
    )
    atomic_write_json(output_path, report)
    ov = report["overall"]
    print(
        f"[{now_utc()}] [vla_sim] {model_name}: "
        f"strict={ov['strict_success']}/{ov['trials']} ({ov['strict_success_rate'] * 100:.1f}%) "
        f"macro={ov['macro_suite_success_rate'] * 100:.1f}% "
        f"wrong_lift={ov['wrong_object_lift']} pol_fail={ov['policy_action_failure']} "
        f"sim_fail={ov['simulation_failure']} ({wall_s:.1f}s) -> {output_path}",
        flush=True,
    )
    return report


def evaluate_single_model(
    *,
    model_name: str,
    model_path: Path | str,
    merge_mode: str | None,
    base_ckpt: Path | None,
    panel_path: Path,
    panel_data: dict[str, Any],
    panel_sha256: str,
    cases: list[dict[str, Any]],
    selected_suites: list[str],
    gpus: list[str],
    args: argparse.Namespace,
    output_path: Path,
) -> dict[str, Any]:
    """Evaluate one model across one or more physical GPUs and write JSON report."""
    t0 = time.monotonic()
    settings = _resolve_run_settings(args, gpus)

    # Sort descending by max_steps for round-robin sharding across GPUs (prevents long-tail stragglers).
    sorted_cases = sorted(
        cases, key=lambda c: (-int(c["max_steps"]), str(c["case_id"]))
    )
    shards: list[list[dict[str, Any]]] = [[] for _ in gpus]
    for idx, case in enumerate(sorted_cases):
        shards[idx % len(gpus)].append(case)

    active_pairs = [
        (gpu, shard) for gpu, shard in zip(gpus, shards, strict=True) if shard
    ]
    if not active_pairs:
        active_pairs = [(gpus[0], [])]

    video_dir = (
        str(output_path.parent / f"{output_path.stem}_videos")
        if args.save_video
        else None
    )

    ctx = mp.get_context("spawn")
    result_q: Any = ctx.Queue()
    gpu_procs: list[tuple[str, Any]] = []
    worker_outputs: list[dict[str, Any]] = []
    remote_gpu_map = settings["remote_gpu_map"]
    try:
        for gpu_id, shard in active_pairs:
            gpu_model_cfg = _make_worker_model_cfg(
                model_path=model_path,
                merge_mode=merge_mode,
                base_ckpt=base_ckpt,
                args=args,
                settings=settings,
                video_dir=video_dir,
                assigned_remote_gpus=remote_gpu_map.get(gpu_id, ()),
            )
            p = ctx.Process(
                target=_gpu_worker_main,
                args=(result_q, gpu_id, gpu_model_cfg, shard),
            )
            p.start()
            gpu_procs.append((gpu_id, p))

        worker_outputs = _collect_worker_outputs(result_q, gpu_procs)

        for gpu_id, p in gpu_procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(
                    f"GPU {gpu_id} worker exited with non-zero code {p.exitcode}"
                )
    finally:
        for _, p in gpu_procs:
            if p.is_alive():
                p.terminate()
        join_deadline = time.monotonic() + 40.0
        for _, p in gpu_procs:
            if p.is_alive():
                remaining = max(0.1, join_deadline - time.monotonic())
                p.join(timeout=remaining)
            if p.is_alive():
                p.kill()
                p.join(timeout=5.0)

    wall_s = time.monotonic() - t0
    eval_config = _build_eval_config(
        args=args,
        settings=settings,
        active_gpus=[g for g, _ in active_pairs],
        persistent_workers=False,
    )
    return _finalize_model_report(
        model_name=model_name,
        worker_outputs=worker_outputs,
        cases=cases,
        panel_path=panel_path,
        panel_data=panel_data,
        panel_sha256=panel_sha256,
        selected_suites=selected_suites,
        eval_config=eval_config,
        wall_s=wall_s,
        output_path=output_path,
    )


def evaluate_models_persistent(
    *,
    specs: list[Any],
    base_ckpt: Path | None,
    panel_path: Path,
    panel_data: dict[str, Any],
    panel_sha256: str,
    cases: list[dict[str, Any]],
    selected_suites: list[str],
    gpus: list[str],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Evaluate multiple checkpoints sequentially over one warm persistent GPU worker pool."""
    if not specs:
        return {}
    settings = _resolve_run_settings(args, gpus)

    sorted_cases = sorted(
        cases, key=lambda c: (-int(c["max_steps"]), str(c["case_id"]))
    )
    shards: list[list[dict[str, Any]]] = [[] for _ in gpus]
    for idx, case in enumerate(sorted_cases):
        shards[idx % len(gpus)].append(case)

    active_pairs = [
        (gpu, shard) for gpu, shard in zip(gpus, shards, strict=True) if shard
    ]
    if not active_pairs:
        active_pairs = [(gpus[0], [])]
    active_gpus = [g for g, _ in active_pairs]

    ctx = mp.get_context("spawn")
    result_q: Any = ctx.Queue()
    job_queues: list[Any] = []
    gpu_procs: list[tuple[str, Any]] = []
    remote_gpu_map = settings["remote_gpu_map"]
    reports: dict[str, dict[str, Any]] = {}

    eval_config = _build_eval_config(
        args=args,
        settings=settings,
        active_gpus=active_gpus,
        persistent_workers=True,
    )

    try:
        for gpu_id, shard in active_pairs:
            worker_envs = max(1, min(int(args.envs_per_gpu), max(len(shard), 1)))
            base_cfg = _make_worker_model_cfg(
                model_path=specs[0].path,
                merge_mode=specs[0].merge_mode,
                base_ckpt=base_ckpt,
                args=args,
                settings=settings,
                video_dir=None,
                assigned_remote_gpus=remote_gpu_map.get(gpu_id, ()),
            )
            base_cfg["envs_per_gpu"] = worker_envs
            job_q = ctx.Queue()
            p = ctx.Process(
                target=_persistent_gpu_worker_main,
                args=(job_q, result_q, gpu_id, base_cfg),
            )
            p.start()
            job_queues.append(job_q)
            gpu_procs.append((gpu_id, p))

        for spec in specs:
            t0 = time.monotonic()
            out_json = out_dir / f"{spec.name}.json"
            video_dir = (
                str(out_json.parent / f"{out_json.stem}_videos")
                if args.save_video
                else None
            )
            for (gpu_id, shard), job_q in zip(active_pairs, job_queues, strict=True):
                job_model_cfg = _make_worker_model_cfg(
                    model_path=spec.path,
                    merge_mode=spec.merge_mode,
                    base_ckpt=base_ckpt,
                    args=args,
                    settings=settings,
                    video_dir=video_dir,
                    assigned_remote_gpus=remote_gpu_map.get(gpu_id, ()),
                )
                job_q.put(
                    {
                        "job_id": spec.name,
                        "model_cfg": job_model_cfg,
                        "cases": shard,
                    }
                )

            worker_outputs = _collect_worker_outputs(result_q, gpu_procs)
            wall_s = time.monotonic() - t0
            reports[spec.name] = _finalize_model_report(
                model_name=spec.name,
                worker_outputs=worker_outputs,
                cases=cases,
                panel_path=panel_path,
                panel_data=panel_data,
                panel_sha256=panel_sha256,
                selected_suites=selected_suites,
                eval_config=eval_config,
                wall_s=wall_s,
                output_path=out_json,
            )

        for job_q in job_queues:
            job_q.put(None)
        for gpu_id, p in gpu_procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(
                    f"GPU {gpu_id} persistent worker exited with non-zero code {p.exitcode}"
                )
    finally:
        for _, p in gpu_procs:
            if p.is_alive():
                p.terminate()
        join_deadline = time.monotonic() + 40.0
        for _, p in gpu_procs:
            if p.is_alive():
                remaining = max(0.1, join_deadline - time.monotonic())
                p.join(timeout=remaining)
            if p.is_alive():
                p.kill()
                p.join(timeout=5.0)

    return reports


def _parse_suite_counts_arg(raw: str | None) -> dict[str, int] | None:
    if not raw:
        return None
    counts: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        counts[k.strip()] = int(v.strip())
    return counts


def _cmd_generate_panel(args: argparse.Namespace) -> int:
    suites = (
        [s.strip() for s in args.suites.split(",") if s.strip()]
        if args.suites
        else list(SUITE_ORDER)
    )
    suite_counts = _parse_suite_counts_arg(args.counts)
    asset_overrides: dict[str, Any] = {}
    if args.assets_json:
        asset_overrides["assets_json_path"] = str(args.assets_json)
    if args.textures_dir:
        asset_overrides["textures_dir_path"] = str(args.textures_dir)
    if args.embodiment_asset:
        asset_overrides["embodiment_asset_path"] = str(args.embodiment_asset)
    if args.gripper_lut:
        asset_overrides["gripper_lut_path"] = str(args.gripper_lut)

    t0 = time.monotonic()
    panel = generate_panel(
        master_seed=int(args.master_seed),
        suites=suites,
        suite_counts=suite_counts,
        embodiment=args.embodiment,
        asset_overrides=asset_overrides or None,
        max_attempts_per_train_seed=int(args.train_seed_check_attempts),
    )
    panel_sha = save_panel(panel, args.output)
    elapsed = time.monotonic() - t0
    print(
        f"[{now_utc()}] [generate-panel] Wrote {panel['total_cases']} cases "
        f"({panel['suite_counts']}) sha256={panel_sha[:12]} in {elapsed:.1f}s -> {args.output}",
        flush=True,
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from rlinf.models.embodiment.openpi.vlm_merge import (
        parse_ckpt_spec,
        parse_model_spec,
    )

    if bool(args.model) == bool(args.ckpts):
        raise ValueError("Specify exactly one of --model or --ckpts")
    if args.panel is None or not Path(args.panel).is_file():
        raise FileNotFoundError(f"Evaluation panel not found: {args.panel}")

    panel_path = Path(args.panel).expanduser().resolve()
    panel_data, panel_sha = load_panel(panel_path)
    suites = (
        [s.strip() for s in args.suites.split(",") if s.strip()]
        if args.suites
        else None
    )
    cases, selected_suites = _filter_panel_cases(
        panel_data, suites=suites, limit=args.limit
    )
    gpus = parse_gpu_list(args.gpus)

    if args.model:
        from evaluations.vla_sim.policy_bridge import is_remote_policy_endpoint

        if is_remote_policy_endpoint(args.model):
            model_path: Path | str = str(args.model).strip()
            merge_mode = None
            default_stem = "remote_policy"
        else:
            model_path, merge_mode = parse_model_spec(args.model)
            default_stem = model_path.name
        if args.output is not None:
            out_path = Path(args.output)
        elif args.output_dir is not None:
            out_path = Path(args.output_dir) / f"{args.model_name or default_stem}.json"
        else:
            raise ValueError("--model requires --output or --output-dir")
        model_name = args.model_name or (
            f"{default_stem}@{merge_mode}" if merge_mode else default_stem
        )
        evaluate_single_model(
            model_name=model_name,
            model_path=model_path,
            merge_mode=merge_mode,
            base_ckpt=args.base_ckpt,
            panel_path=panel_path,
            panel_data=panel_data,
            panel_sha256=panel_sha,
            cases=cases,
            selected_suites=selected_suites,
            gpus=gpus,
            args=args,
            output_path=out_path,
        )
        return 0

    # Multi-model parallel mode: --ckpts Name1=path1 Name2=path2@merge=...
    if args.output_dir is None:
        raise ValueError("--ckpts requires --output-dir")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [parse_ckpt_spec(raw) for raw in args.ckpts]
    seen_names: set[str] = set()
    dups: list[str] = []
    for spec in specs:
        if spec.name in seen_names:
            dups.append(spec.name)
        seen_names.add(spec.name)
    if dups:
        raise ValueError(f"Duplicate checkpoint names in --ckpts: {sorted(set(dups))}")

    reports: dict[str, dict[str, Any]] = {}
    pending_specs: list[Any] = []
    for spec in specs:
        out_json = out_dir / f"{spec.name}.json"
        if args.skip_existing and out_json.is_file() and out_json.stat().st_size > 0:
            print(
                f"[{now_utc()}] [vla_sim] Skipping {spec.name} (existing {out_json})",
                flush=True,
            )
            reports[spec.name] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            pending_specs.append(spec)

    if pending_specs:
        renderer = str(getattr(args, "renderer", "mujoco") or "mujoco")
        persistent_flag = getattr(args, "persistent_workers", None)
        if persistent_flag is None:
            use_persistent = renderer == "isaac_rtx" and len(pending_specs) > 1
        else:
            use_persistent = bool(persistent_flag)

        if use_persistent:
            persistent_reports = evaluate_models_persistent(
                specs=pending_specs,
                base_ckpt=args.base_ckpt,
                panel_path=panel_path,
                panel_data=panel_data,
                panel_sha256=panel_sha,
                cases=cases,
                selected_suites=selected_suites,
                gpus=gpus,
                args=args,
                out_dir=out_dir,
            )
            reports.update(persistent_reports)
        else:
            settings = _resolve_run_settings(args, gpus)
            remote_gpu_map = settings["remote_gpu_map"]
            gpu_queue: Queue[str] = Queue()
            for g in gpus:
                gpu_queue.put(g)

            def _run_spec(spec: Any) -> tuple[str, dict[str, Any]]:
                out_json = out_dir / f"{spec.name}.json"
                gpu = gpu_queue.get()
                try:
                    spec_args = args
                    if remote_gpu_map:
                        spec_args = argparse.Namespace(**vars(args))
                        spec_args.isaac_remote_gpus = ",".join(remote_gpu_map[gpu])
                    rep = evaluate_single_model(
                        model_name=spec.name,
                        model_path=spec.path,
                        merge_mode=spec.merge_mode,
                        base_ckpt=args.base_ckpt,
                        panel_path=panel_path,
                        panel_data=panel_data,
                        panel_sha256=panel_sha,
                        cases=cases,
                        selected_suites=selected_suites,
                        gpus=[gpu],
                        args=spec_args,
                        output_path=out_json,
                    )
                    return spec.name, rep
                finally:
                    gpu_queue.put(gpu)

            pool = ThreadPoolExecutor(
                max_workers=max(1, min(len(gpus), len(pending_specs)))
            )
            try:
                futs = [pool.submit(_run_spec, spec) for spec in pending_specs]
                for fut in futs:
                    name, rep = fut.result()
                    reports[name] = rep
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "evaluated_at": now_utc(),
        "panel_path": str(panel_path),
        "panel_sha256": panel_sha,
        "models": {
            spec.name: {
                "overall": reports[spec.name]["overall"],
                "per_suite_rates": {
                    s: reports[spec.name]["per_suite"][s]["strict_success_rate"]
                    for s in reports[spec.name]["per_suite"]
                },
                "wall_seconds": reports[spec.name]["wall_seconds"],
                "report_path": str(out_dir / f"{spec.name}.json"),
            }
            for spec in specs
        },
    }
    atomic_write_json(out_dir / "SUMMARY.json", summary)
    print(
        f"[{now_utc()}] [vla_sim] ALL_MODELS_DONE -> {out_dir / 'SUMMARY.json'}",
        flush=True,
    )
    return 0


def _add_asset_override_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--assets-json", type=Path, default=None, help="Override VLA_SIM_ASSETS_JSON."
    )
    p.add_argument(
        "--textures-dir", type=Path, default=None, help="Override VLA_SIM_TEXTURES_DIR."
    )
    p.add_argument(
        "--embodiment-asset",
        type=Path,
        default=None,
        help="Override embodiment model asset path.",
    )
    p.add_argument(
        "--gripper-lut",
        type=Path,
        default=None,
        help="Override gripper linkage LUT npz path.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Native simulator- and embodiment-agnostic closed-loop VLA evaluation CLI."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # Subcommand 1: generate-panel
    p_gen = sub.add_parser(
        "generate-panel",
        help="Generate deterministic oracle-verified benchmark panel JSON.",
    )
    p_gen.add_argument(
        "--output", type=Path, required=True, help="Output PANEL_V1.json path."
    )
    p_gen.add_argument(
        "--master-seed",
        type=int,
        default=MASTER_SEED,
        help=f"Master seed (default: {MASTER_SEED}).",
    )
    p_gen.add_argument(
        "--suites",
        default=",".join(SUITE_ORDER),
        help=f"Comma-separated suites (default: {','.join(SUITE_ORDER)}).",
    )
    p_gen.add_argument(
        "--counts",
        default=None,
        help=f"Optional comma-separated suite=count overrides (defaults: {DEFAULT_SUITE_COUNTS}).",
    )
    p_gen.add_argument(
        "--embodiment",
        default=None,
        help="Embodiment name (defaults to preset default).",
    )
    p_gen.add_argument(
        "--train-seed-check-attempts",
        type=int,
        default=30000,
        help="Training attempt horizon checked per reserved seed for collision isolation.",
    )
    _add_asset_override_args(p_gen)

    # Subcommand 2: run
    p_run = sub.add_parser(
        "run", help="Run closed-loop evaluation on one model or parallel --ckpts."
    )
    p_run.add_argument(
        "--model",
        default=None,
        help="Single checkpoint path with optional @lm_alpha=<float> or @merge=<mode> suffix.",
    )
    p_run.add_argument(
        "--model-name", default=None, help="Optional display name for --model report."
    )
    p_run.add_argument(
        "--ckpts",
        nargs="+",
        default=None,
        help="One or more name=path[@lm_alpha=<float>|@merge=<mode>] specs for 1-model/GPU parallel eval.",
    )
    p_run.add_argument(
        "--base-ckpt",
        type=Path,
        default=None,
        help="Base checkpoint for inline @merge.",
    )
    p_run.add_argument(
        "--ref-assets",
        type=Path,
        default=None,
        help="Fallback canonical_qtarget.json for base ckpts.",
    )
    p_run.add_argument(
        "--backbone-model-path",
        type=Path,
        default=None,
        help="Optional local backbone config/tokenizer directory for GR00T-N1.7 checkpoints.",
    )
    p_run.add_argument(
        "--panel", type=Path, required=True, help="Frozen benchmark panel JSON."
    )
    p_run.add_argument(
        "--suites",
        default=None,
        help="Optional comma-separated suite subset to evaluate.",
    )
    p_run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional balanced total case cap for smoke runs.",
    )
    p_run.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path (for --model).",
    )
    p_run.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (required for --ckpts).",
    )
    p_run.add_argument(
        "--cams",
        type=int,
        choices=(2, 3),
        default=2,
        help="Number of cameras (2 or 3).",
    )
    p_run.add_argument(
        "--blackout-external",
        action="store_true",
        help="Zero external camera RGB pixels (keep mask=True).",
    )
    p_run.add_argument(
        "--blackout-wrist",
        action="store_true",
        help="Zero wrist camera RGB pixels (keep mask=True).",
    )
    p_run.add_argument(
        "--controller",
        choices=("ik", "cartesian"),
        default="ik",
        help="EE tracking controller.",
    )
    p_run.add_argument(
        "--exec-chunk",
        type=int,
        default=8,
        help="Open-loop steps executed per predicted chunk.",
    )
    p_run.add_argument(
        "--max-joint-delta-rad",
        type=float,
        default=DEFAULT_MAX_JOINT_DELTA_RAD,
        help="Per-step L_inf joint step cap in radians.",
    )
    p_run.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Flow-matching denoising steps (defaults to 10 for Pi0.5, 4 for GR00T-N1.7).",
    )
    p_run.add_argument(
        "--attention-backend",
        default="flash_attention_2",
        help="OpenPI attention backend.",
    )
    p_run.add_argument(
        "--torch-compile",
        action="store_true",
        default=False,
        help="Enable torch.compile on the OpenPI denoising model.",
    )
    p_run.add_argument(
        "--flow-time-wrist-route",
        choices=("none", "high_t", "low_t"),
        default="none",
        help="Optional flow-time wrist routing mode for VlaSimPolicy inference.",
    )
    p_run.add_argument(
        "--flow-time-wrist-tau",
        type=float,
        default=0.6303,
        help="Flow-time threshold tau for --flow-time-wrist-route.",
    )
    p_run.add_argument(
        "--renderer",
        choices=("mujoco", "isaac_rtx"),
        default="mujoco",
        help="Visual rendering backend (physics always runs in MuJoCo).",
    )
    p_run.add_argument(
        "--isaac-rtx-cameras",
        choices=("all", "base", "wrist"),
        default="all",
        help=(
            "Which camera slots Isaac Sim RTX renders when --renderer=isaac_rtx "
            "('all'=all slots, 'base'=external slots via RTX + wrist via EGL, "
            "'wrist'=wrist slot via RTX + external slots via EGL)."
        ),
    )
    p_run.add_argument(
        "--isaac-python",
        default=os.environ.get("VLA_SIM_ISAAC_PYTHON", ""),
        help="Python binary for Isaac Sim RTX render worker subprocesses.",
    )
    p_run.add_argument(
        "--isaac-cache-dir",
        default=os.environ.get("VLA_SIM_ISAAC_CACHE_DIR", ""),
        help="Writable cache root for Isaac Sim RTX workers, asset cache, and torch caches.",
    )
    p_run.add_argument(
        "--isaac-workcell-usd",
        default=os.environ.get("VLA_SIM_ISAAC_WORKCELL_USD", ""),
        help="Workcell USD scene path for Isaac Sim RTX rendering.",
    )
    p_run.add_argument(
        "--isaac-robot-usd-dir",
        default=os.environ.get("VLA_SIM_ISAAC_ROBOT_USD_DIR", ""),
        help="Robot USD asset root directory for Isaac Sim RTX rendering.",
    )
    p_run.add_argument(
        "--isaac-render-workers",
        type=int,
        default=1,
        help="Number of parallel Isaac Sim RTX renderer subprocesses per GPU (default 1 avoids same-GPU Kit/Vulkan contention).",
    )
    p_run.add_argument(
        "--isaac-slots-per-worker",
        type=int,
        default=0,
        help="Spatially separated workcell slots per RTX worker (0 = auto ceil(envs_per_gpu / render_workers)).",
    )
    p_run.add_argument(
        "--isaac-aa-mode",
        choices=("auto", "dlaa", "fxaa"),
        default="auto",
        help="Anti-aliasing mode for Isaac Sim RTX renderer.",
    )
    p_run.add_argument(
        "--isaac-render-width",
        type=int,
        default=0,
        help="Optional custom Isaac RTX render width in pixels (0 = use embodiment default; pair with --isaac-render-height).",
    )
    p_run.add_argument(
        "--isaac-render-height",
        type=int,
        default=0,
        help="Optional custom Isaac RTX render height in pixels (0 = use embodiment default; pair with --isaac-render-width).",
    )
    p_run.add_argument(
        "--pipeline-waves",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Rollout async pipeline waves (0=auto: 2 for isaac_rtx with envs_per_gpu>=4 else 1; 1=serial; 2=2-wave overlap).",
    )
    p_run.add_argument(
        "--persistent-workers",
        action="store_true",
        default=None,
        help=(
            "Reuse warm GPU workers, env children, and Isaac RTX renderers across --ckpts "
            "(default: auto-enabled for isaac_rtx when >1 pending checkpoint)."
        ),
    )
    p_run.add_argument(
        "--no-persistent-workers",
        action="store_false",
        dest="persistent_workers",
        default=argparse.SUPPRESS,
        help="Disable persistent multi-checkpoint worker reuse for --ckpts.",
    )
    p_run.add_argument(
        "--isaac-remote-ssh",
        default="",
        help="Optional SSH destination (e.g. 'user@host') for launching remote Isaac Sim RTX workers.",
    )
    p_run.add_argument(
        "--isaac-remote-ssh-port",
        type=int,
        default=22,
        help="SSH port for --isaac-remote-ssh (default: 22).",
    )
    p_run.add_argument(
        "--isaac-remote-host",
        default="",
        help="Direct LAN IP or hostname for TCP connections to remote Isaac Sim RTX workers.",
    )
    p_run.add_argument(
        "--isaac-remote-gpus",
        default="",
        help="Comma-separated physical GPU IDs on the remote render host (disjointly partitioned across local --gpus).",
    )
    p_run.add_argument(
        "--isaac-remote-port-base",
        type=int,
        default=29200,
        help="Base TCP port on the remote render host (default: 29200).",
    )
    p_run.add_argument(
        "--isaac-remote-ssh-tunnel",
        action="store_true",
        help="Forward remote TCP ports over SSH (-L) for cross-cluster hosts without LAN or shared FS.",
    )
    p_run.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Evaluation RNG seed for deterministic ODE noise.",
    )
    p_run.add_argument(
        "--gpus", default="0", help="Comma-separated physical GPU IDs (e.g. '0,1,2,3')."
    )
    p_run.add_argument(
        "--envs-per-gpu",
        type=int,
        default=8,
        help="Parallel simulator workers per GPU.",
    )
    p_run.add_argument(
        "--save-video", action="store_true", help="Save diagnostic MP4 rollouts."
    )
    p_run.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip already-completed --ckpts JSON reports.",
    )
    _add_asset_override_args(p_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow calling `eval.py --model ...` directly without writing `run` explicitly.
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["run", *raw_argv]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.subcommand == "generate-panel":
        return _cmd_generate_panel(args)
    if args.subcommand == "run":
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _raise_system_exit)
        try:
            return _cmd_run(args)
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
    raise ValueError(f"Unknown subcommand: {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
