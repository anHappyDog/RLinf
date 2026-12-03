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

"""Reusable declarative SFT queue runner driven by a QUEUE_MANIFEST.json file.

Handles upfront Hydra compose dry-run validation, optional surgical VLM/AE reset
checkpoint construction with full tensor + canonical_qtarget.json SHA256 audits,
mandatory zero-bypass preflight checks, training execution via run_vla_sft.sh,
and atomic manifest state updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

_SFT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SFT_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

from surgical_reset_ckpt import (  # noqa: E402
    _is_ae_2d_proj_key,
    _is_reset_ae_key,
    _is_reset_vlm_key,
    _load_converted_sd,
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[run_sft_queue {_now_utc()}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _update_manifest(
    manifest_path: Path,
    event: str,
    *,
    job_id: str = "",
    job_state: str = "",
    note: str = "",
) -> None:
    data = json.loads(manifest_path.read_text())
    now = _now_utc()
    data["queue_pid"] = os.getpid()
    data["updated_at"] = now
    if event == "queue_start":
        data["status"] = "running"
        data["started_at"] = now
        data.pop("error", None)
    elif event == "queue_done":
        data["status"] = "completed"
        data["finished_at"] = now
    elif event == "queue_failed":
        data["status"] = "failed"
        data["failed_at"] = now
        if note:
            data["error"] = note
    elif event == "job_update" and job_id:
        if job_state == "running":
            data["current_job"] = job_id
        for job in data["jobs"]:
            if job["id"] == job_id:
                job["status"] = job_state
                if job_state == "running":
                    job["started_at"] = now
                elif job_state in ("completed", "skipped", "failed"):
                    job["finished_at"] = now
                if note:
                    job["note"] = note
                break
    _write_json_atomic(manifest_path, data)


def build_runtime_env(manifest: dict[str, Any]) -> dict[str, str]:
    """Build deterministic runtime environment for Ray + OpenPI SFT jobs."""
    base_dir = Path(manifest.get("base_dir", "/mnt/public/daibo"))
    runtime = Path(
        manifest.get(
            "runtime_root",
            str(base_dir / "runtime/franka_sft_official_20261106"),
        )
    )
    env = os.environ.copy()
    env["PATH"] = f"{runtime / 'venv/bin'}:{env.get('PATH', '')}"
    py_paths = [
        str(_REPO_ROOT),
        str(base_dir / "experiments/pi05_action_space_20261115/fa2_candidate/packages"),
        str(runtime / "overlay"),
        str(runtime / "sources/MolmoBot"),
        str(runtime / "sources/openpi/src"),
        str(runtime / "sources/openpi/packages/openpi-client/src"),
        str(runtime / "sources/lerobot"),
    ]
    env["PYTHONPATH"] = ":".join(py_paths)
    env["LD_LIBRARY_PATH"] = f"{runtime / 'driver_lib'}:/usr/local/cuda/lib64"
    env["OPENPI_DATA_HOME"] = str(runtime / "openpi_cache")
    env["HF_HOME"] = str(runtime / "hf_cache")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["NCCL_SOCKET_IFNAME"] = manifest.get("nccl_socket_ifname", "eth0")
    env["RLINF_PLATFORM"] = manifest.get("platform", "nvidia")
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["RAY_ADDRESS"] = manifest.get("ray_address", "10.204.14.42:49229")
    env["WANDB_MODE"] = manifest.get("wandb_mode", "disabled")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _job_overrides(
    manifest: dict[str, Any], job: dict[str, Any], job_dir: Path
) -> list[str]:
    return [
        f"runner.logger.log_path={job_dir}",
        f"runner.logger.experiment_name={job['experiment_name']}",
        f"actor.model.model_path={job['model_path']}",
        *manifest.get("common_overrides", []),
        *job.get("overrides", []),
    ]


def validate_hydra_compose(
    config_name: str, overrides: list[str]
) -> dict[str, Any]:
    """Compose Hydra config in-memory to verify every override key and value."""
    config_dir = str(_SFT_DIR / "config")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base="1.1"):
        cfg = compose(config_name=config_name, overrides=overrides)
    return {
        "dataset": OmegaConf.select(cfg, "data.train_data_paths"),
        "samples_per_epoch": OmegaConf.select(cfg, "data.samples_per_epoch"),
        "wrist_geom_aug": OmegaConf.select(cfg, "data.official.wrist_geom_aug"),
        "lr": OmegaConf.select(cfg, "actor.optim.lr"),
        "max_steps": OmegaConf.select(cfg, "runner.max_steps"),
        "save_interval": OmegaConf.select(cfg, "runner.save_interval"),
        "save_at_steps": OmegaConf.select(cfg, "runner.save_at_steps"),
        "ignore_frozen": OmegaConf.select(
            cfg, "actor.fsdp_config.ignore_frozen_submodules"
        ),
        "fused_adamw": OmegaConf.select(cfg, "actor.optim.fused_adamw"),
    }


def audit_surgical_reset_ckpt(
    *,
    out_ckpt: Path,
    stage1_ckpt: Path,
    base_ckpt: Path,
    dataset_dir: Path,
    vlm_keep_end: int,
    ae_svd_rank: int,
    ae_reset_start_layer: int,
    ae_svd_start_layer: int = 10,
    expected_total_tensors: int = 667,
) -> dict[str, Any]:
    """Verify full tensor parity and native canonical_qtarget.json SHA256."""
    _, sd_out = _load_converted_sd(out_ckpt)
    _, sd_s1 = _load_converted_sd(stage1_ckpt)
    _, sd_base = _load_converted_sd(base_ckpt)

    if len(sd_out) != expected_total_tensors:
        raise AssertionError(
            f"Expected {expected_total_tensors} tensors in {out_ckpt}, found {len(sd_out)}"
        )
    if set(sd_out) != set(sd_s1) or set(sd_out) != set(sd_base):
        raise AssertionError("Key set mismatch across out_ckpt, stage1_ckpt, base_ckpt")

    layer_indices = [
        int(k.split(".")[2]) for k in sd_out if k.startswith("llm.layers.")
    ]
    num_vlm_layers = (max(layer_indices) + 1) if layer_indices else 18

    reset_vlm = 0
    reset_ae = 0
    ae_svd_proj = 0
    kept_s1 = 0
    for k in sorted(sd_out.keys()):
        if _is_reset_vlm_key(k, vlm_keep_end, num_vlm_layers=num_vlm_layers):
            if not torch.equal(sd_out[k], sd_base[k].to(sd_out[k].dtype)):
                raise AssertionError(f"Reset VLM tensor mismatch vs base: {k}")
            reset_vlm += 1
        elif _is_reset_ae_key(k, ae_reset_start_layer, num_layers=num_vlm_layers):
            if not torch.equal(sd_out[k], sd_base[k].to(sd_out[k].dtype)):
                raise AssertionError(f"Reset AE tensor mismatch vs base: {k}")
            reset_ae += 1
        elif ae_svd_rank > 0 and _is_ae_2d_proj_key(k, ae_svd_start_layer):
            ae_svd_proj += 1
        else:
            if not torch.equal(sd_out[k], sd_s1[k].to(sd_out[k].dtype)):
                raise AssertionError(f"Retained Stage-1 tensor mismatch: {k}")
            kept_s1 += 1

    out_qt = out_ckpt / "actor/upstream_assets/canonical_qtarget.json"
    s1_qt = stage1_ckpt / "actor/upstream_assets/canonical_qtarget.json"
    if not out_qt.is_file() or not s1_qt.is_file():
        raise FileNotFoundError(
            f"Missing canonical_qtarget.json in {out_qt} or {s1_qt}"
        )
    out_sha = _sha256_file(out_qt)
    s1_sha = _sha256_file(s1_qt)
    if out_sha != s1_sha:
        raise AssertionError(
            f"canonical_qtarget.json SHA256 mismatch: out={out_sha} != stage1={s1_sha}"
        )

    out_qt_data = json.loads(out_qt.read_text())
    ds_norm = json.loads((dataset_dir / "normalization.json").read_text())
    qt_norm = out_qt_data.get("normalization", {})
    if qt_norm.get("statistics_anchors_sha256") != ds_norm.get(
        "statistics_anchors_sha256"
    ):
        raise AssertionError(
            "Init canonical_qtarget.json statistics_anchors_sha256 does NOT match "
            f"target dataset {dataset_dir}: {qt_norm.get('statistics_anchors_sha256')} "
            f"!= {ds_norm.get('statistics_anchors_sha256')}"
        )
    if qt_norm.get("source_contract_sha256") != ds_norm.get(
        "source_contract_sha256"
    ):
        raise AssertionError(
            "Init canonical_qtarget.json source_contract_sha256 does NOT match "
            f"target dataset {dataset_dir}: {qt_norm.get('source_contract_sha256')} "
            f"!= {ds_norm.get('source_contract_sha256')}"
        )

    summary = {
        "total_tensors": len(sd_out),
        "reset_vlm_tensors": reset_vlm,
        "reset_ae_tensors": reset_ae,
        "ae_svd_proj_tensors": ae_svd_proj,
        "kept_stage1_tensors": kept_s1,
        "canonical_qtarget_sha256": out_sha,
        "statistics_anchors_sha256": qt_norm.get("statistics_anchors_sha256"),
    }
    _log(
        f"SURGICAL RESET AUDIT PASSED ({len(sd_out)}/{expected_total_tensors} tensors): "
        f"reset_vlm={reset_vlm}, reset_ae={reset_ae}, ae_svd_proj={ae_svd_proj}, "
        f"kept_stage1={kept_s1}, canonical_qtarget_sha256={out_sha[:16]}"
    )
    return summary


def run_preflight(
    *,
    python_bin: str,
    config_name: str,
    dataset: Path,
    model_path: Path,
    base_ckpt: Path,
    stage1_ckpt: Path | None,
    overrides: list[str],
    env: dict[str, str],
) -> None:
    """Invoke preflight_sft_check.py with zero bypass flags."""
    cmd = [
        python_bin,
        str(_SFT_DIR / "preflight_sft_check.py"),
        "--config",
        str(_SFT_DIR / "config" / f"{config_name}.yaml"),
        "--dataset",
        str(dataset),
        "--model-path",
        str(model_path),
        "--base-ckpt",
        str(base_ckpt),
    ]
    if stage1_ckpt is not None:
        cmd.extend(["--stage1-ckpt", str(stage1_ckpt)])
    for ov in overrides:
        cmd.extend(["--override", ov])
    subprocess.run(cmd, env=env, check=True)


def run_queue(manifest_path: Path, *, dry_run: bool = False) -> None:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    queue_root = Path(manifest["queue_root"])
    base_ckpt = Path(manifest["base_ckpt"])
    env = build_runtime_env(manifest)
    for p in reversed(env.get("PYTHONPATH", "").split(os.pathsep)):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    runtime_root = Path(
        manifest.get(
            "runtime_root",
            str(
                Path(manifest.get("base_dir", "/mnt/public/daibo"))
                / "runtime/franka_sft_official_20261106"
            ),
        )
    )
    python_bin = str(runtime_root / "venv/bin/python")

    # Stage 0: Upfront Hydra compose validation for every job in the manifest
    _log(f"Validating Hydra compose for {len(manifest['jobs'])} job(s) in {manifest_path}")
    for job in manifest["jobs"]:
        job_dir = queue_root / "runs" / f"{job['id']}_{job['experiment_name']}"
        overrides = _job_overrides(manifest, job, job_dir)
        resolved = validate_hydra_compose(job["config_name"], overrides)
        manifest_max_steps = int(job["max_steps"])
        resolved_max_steps = resolved.get("max_steps")
        if resolved_max_steps is None or int(resolved_max_steps) != manifest_max_steps:
            raise ValueError(
                f"Job [{job['id']} {job['experiment_name']}] manifest max_steps="
                f"{manifest_max_steps} != Hydra-resolved runner.max_steps={resolved_max_steps}"
            )
        _log(f"  Hydra compose OK [{job['id']} {job['experiment_name']}]: {resolved}")

    if dry_run:
        for job in manifest["jobs"]:
            model_path = Path(job["model_path"])
            if not model_path.exists():
                _log(
                    f"  Dry-run preflight deferred [{job['id']}]: "
                    f"model_path {model_path} will be generated during queue execution"
                )
                continue
            job_dir = queue_root / "runs" / f"{job['id']}_{job['experiment_name']}"
            overrides = _job_overrides(manifest, job, job_dir)
            s1 = Path(job["stage1_ckpt"]) if job.get("stage1_ckpt") else None
            _log(f"  Running dry-run preflight for [{job['id']} {job['experiment_name']}]...")
            run_preflight(
                python_bin=python_bin,
                config_name=job["config_name"],
                dataset=Path(job["dataset"]),
                model_path=model_path,
                base_ckpt=base_ckpt,
                stage1_ckpt=s1,
                overrides=overrides,
                env=env,
            )
        _log("DRY_RUN_VALIDATION_PASSED")
        return

    queue_root.mkdir(parents=True, exist_ok=True)
    (queue_root / "queue.pid").write_text(f"{os.getpid()}\n")
    _update_manifest(manifest_path, "queue_start")
    _log(
        f"Starting SFT queue {manifest.get('queue_name', queue_root.name)} "
        f"(PID={os.getpid()}, RAY_ADDRESS={env['RAY_ADDRESS']})"
    )

    active_job_id: str | None = None
    try:
        for job in manifest["jobs"]:
            job_id = job["id"]
            active_job_id = job_id
            exp_name = job["experiment_name"]
            max_steps = int(job["max_steps"])
            dataset_path = Path(job["dataset"])
            model_path = Path(job["model_path"])
            stage1_ckpt = Path(job["stage1_ckpt"]) if job.get("stage1_ckpt") else None
            job_dir = queue_root / "runs" / f"{job_id}_{exp_name}"
            final_marker = (
                job_dir
                / exp_name
                / "checkpoints"
                / f"global_step_{max_steps}"
                / "CHECKPOINT_COMPLETE.json"
            )

            if final_marker.is_file():
                _log(f"SKIP {job_id} ({exp_name}): final marker exists at {final_marker}")
                _update_manifest(
                    manifest_path,
                    "job_update",
                    job_id=job_id,
                    job_state="skipped",
                    note="already_completed",
                )
                active_job_id = None
                continue

            # Optional surgical reset build + 667/667 tensor & canonical_qtarget audit
            reset_spec = job.get("surgical_reset")
            if reset_spec is not None:
                src_ckpt = Path(reset_spec["stage1_ckpt"])
                out_ckpt = Path(reset_spec["output"])
                ae_svd_start_layer = int(reset_spec.get("ae_svd_start_layer", 10))
                if not (src_ckpt / "CHECKPOINT_COMPLETE.json").is_file():
                    raise FileNotFoundError(
                        f"Missing Stage-1 CHECKPOINT_COMPLETE.json at {src_ckpt}"
                    )
                if not (out_ckpt / "actor/model_state_dict/full_weights.pt").is_file():
                    _log(
                        f"Building surgical reset init for {job_id} from {src_ckpt} -> {out_ckpt}"
                    )
                    reset_cmd = [
                        python_bin,
                        str(_SFT_DIR / "surgical_reset_ckpt.py"),
                        "--stage1-ckpt",
                        str(src_ckpt),
                        "--base-ckpt",
                        str(base_ckpt),
                        "--output",
                        str(out_ckpt),
                        "--vlm-keep-end",
                        str(reset_spec.get("vlm_keep_end", 9)),
                        "--ae-svd-rank",
                        str(reset_spec.get("ae_svd_rank", 0)),
                        "--ae-reset-start-layer",
                        str(reset_spec.get("ae_reset_start_layer", -1)),
                    ]
                    if (
                        "ae_svd_start_layer" in reset_spec
                        and reset_spec["ae_svd_start_layer"] is not None
                    ):
                        reset_cmd.extend(
                            ["--ae-svd-start-layer", str(ae_svd_start_layer)]
                        )
                    subprocess.run(reset_cmd, env=env, check=True)
                audit_surgical_reset_ckpt(
                    out_ckpt=out_ckpt,
                    stage1_ckpt=src_ckpt,
                    base_ckpt=base_ckpt,
                    dataset_dir=dataset_path,
                    vlm_keep_end=int(reset_spec.get("vlm_keep_end", 9)),
                    ae_svd_rank=int(reset_spec.get("ae_svd_rank", 0)),
                    ae_reset_start_layer=int(reset_spec.get("ae_reset_start_layer", -1)),
                    ae_svd_start_layer=ae_svd_start_layer,
                    expected_total_tensors=int(
                        reset_spec.get("expected_total_tensors", 667)
                    ),
                )

            job_dir.mkdir(parents=True, exist_ok=True)
            overrides = _job_overrides(manifest, job, job_dir)
            _log(f"=== PREFLIGHT {job_id} ({exp_name}) ===")
            run_preflight(
                python_bin=python_bin,
                config_name=job["config_name"],
                dataset=dataset_path,
                model_path=model_path,
                base_ckpt=base_ckpt,
                stage1_ckpt=stage1_ckpt,
                overrides=overrides,
                env=env,
            )

            _log(f"=== LAUNCH {job_id} ({exp_name}) max_steps={max_steps} ===")
            _update_manifest(
                manifest_path, "job_update", job_id=job_id, job_state="running"
            )
            job_env = env.copy()
            job_env["RLINF_LOG_DIR"] = str(job_dir)
            subprocess.run(
                [
                    "bash",
                    "examples/sft/run_vla_sft.sh",
                    job["config_name"],
                    *overrides,
                ],
                cwd=str(_REPO_ROOT),
                env=job_env,
                check=True,
            )

            if not final_marker.is_file():
                raise RuntimeError(
                    f"{job_id} exited 0 but missing final checkpoint marker {final_marker}"
                )

            _log(f"=== COMPLETED {job_id} ({exp_name}) ===")
            _update_manifest(
                manifest_path,
                "job_update",
                job_id=job_id,
                job_state="completed",
                note=f"verified_{final_marker}",
            )
            active_job_id = None

        _update_manifest(manifest_path, "queue_done")
        _log("ALL QUEUE JOBS COMPLETED CLEANLY!")
    except Exception as exc:
        _log(f"ERROR: queue aborted: {exc}")
        if active_job_id is not None:
            _update_manifest(
                manifest_path,
                "job_update",
                job_id=active_job_id,
                job_state="failed",
                note=str(exc),
            )
        _update_manifest(manifest_path, "queue_failed", note=str(exc))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a declarative SFT training queue from QUEUE_MANIFEST.json."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to declarative QUEUE_MANIFEST.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate Hydra compose for all jobs and run preflight for existing init ckpts without launching.",
    )
    args = parser.parse_args()
    run_queue(args.manifest, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
