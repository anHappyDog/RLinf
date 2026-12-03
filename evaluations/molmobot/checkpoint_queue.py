# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Queue completed native-H8 checkpoints through standard MolmoBot evaluation."""

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import subprocess
import time
from pathlib import Path

from rlinf.data.datasets.openpi_official.action_space import EE_REPRESENTATIONS

LOG = logging.getLogger(__name__)
EVALUATIONS = Path(__file__).resolve().parents[1]
ACTION_HORIZON = 8
NATIVE_STEPS = 500
ROLLOUT_STEPS = math.ceil(NATIVE_STEPS / ACTION_HORIZON) * ACTION_HORIZON
SEED = 0
SEED_FILE = f"seed_{SEED:010d}"
GROUP_COUNTS = {"unseen_position": 72, "unseen_asset": 56, "unseen_both": 24}


def absolute_path(value: str) -> Path:
    """Require shared paths in the frozen run inputs."""
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Expected a shared absolute path, found {path}")
    return path


def read_json(path: Path) -> dict:
    """Read an atomically published JSON record."""
    return json.loads(path.read_bytes())


def write_json(path: Path, value: dict) -> None:
    """Publish queue results only after all referenced records are complete."""
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_groups(
    path: Path, group_counts: dict[str, int] | None = None
) -> tuple[dict, dict]:
    """Verify the complete frozen panel before assigning cases to rollout slots."""
    expected = GROUP_COUNTS if group_counts is None else group_counts
    groups = read_json(path)
    if not expected or any(count <= 0 for count in expected.values()):
        raise ValueError(f"Expected positive group counts in {path}, found {expected}")
    if {name: len(rows) for name, rows in groups.items()} != expected:
        raise ValueError(f"Expected frozen held-out group sizes {expected} in {path}")
    seen = set()
    planned = {}
    paired = {}
    for name in expected:
        planned[name] = {}
        pairs = {}
        for row in groups[name]:
            manifest = absolute_path(row["manifest_path"]).resolve(strict=True)
            case = read_json(manifest)
            case_id = case["case_id"]
            if case_id != row["id"] or case_id in seen:
                raise ValueError(f"Duplicate or inconsistent case ID at {manifest}")
            seen.add(case_id)
            planned[name][case_id] = (manifest, case["reset"]["initial_state_sha256"])
            if row.get("pair_id"):
                pairs.setdefault(row["pair_id"], []).append(case_id)
        if pairs:
            for ids in pairs.values():
                if len(ids) != 2:
                    raise ValueError(f"Expected two members per pair in {name}: {ids}")
                if len({planned[name][case_id][1] for case_id in ids}) != 1:
                    raise ValueError(f"Paired initial states differ in {name}: {ids}")
            paired[name] = pairs
    return planned, paired


def wait_checkpoint(directory: Path, step: int, train_exit: Path | None) -> Path:
    """Wait for the trainer's checkpoint commit and consolidated actor weights."""
    marker = directory / "CHECKPOINT_COMPLETE.json"
    LOG.info("Waiting for checkpoint %s", directory)
    while not marker.is_file():
        if train_exit is not None and train_exit.is_file():
            raise RuntimeError(f"Training ended before checkpoint {step}: {train_exit}")
        time.sleep(15)
    receipt = read_json(marker)
    actor = absolute_path(receipt["actor_path"]).resolve(strict=True)
    weights = actor / "model_state_dict/full_weights.pt"
    if receipt["global_step"] != step or actor != (directory / "actor").resolve():
        raise ValueError(f"Unexpected step or actor path in {marker}")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError(f"Completed checkpoint has no consolidated actor: {weights}")
    normalization = read_json(actor / "upstream_assets/canonical_qtarget.json")[
        "normalization"
    ]
    if (
        normalization["action_horizon"] != ACTION_HORIZON
        or normalization["action_dim"] != 10
        or normalization["model_adapter"]["action_representation"]
        not in EE_REPRESENTATIONS
        or normalization.get("time_grid") is not None
    ):
        raise ValueError(f"Expected embedded native H8/D10 EE normalization in {actor}")
    return marker


def wait_gpus(device_ids: list[int], idle_memory_mib: int) -> None:
    """Wait for the assigned GPUs to be available before starting each rollout."""
    while True:
        usage = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={','.join(map(str, device_ids))}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        if len(usage) != len(device_ids):
            raise RuntimeError(
                f"Expected GPU IDs {device_ids}, received {len(usage)} memory readings"
            )
        if all(int(megabytes) <= idle_memory_mib for megabytes in usage):
            return
        LOG.info("Waiting for evaluation GPUs, used MiB %s", usage)
        time.sleep(30)


def eval_command(
    checkpoint: Path,
    cases: dict,
    placement: str,
    slots: int,
    geometry: Path,
    ee_controller: str,
    wrist_view: dict | None = None,
) -> list[str]:
    """Build overrides for the repository's standard embodied evaluation launcher."""
    paths = json.dumps([str(path) for path, _ in cases.values()], separators=(",", ":"))
    command = [
        "bash",
        str(EVALUATIONS / "run_eval.sh"),
        "molmobot",
        "molmobot_eval",
        f"cluster.component_placement.env={placement}",
        f"cluster.component_placement.rollout={placement}",
        f"env.eval.total_num_envs={slots}",
        f"env.eval.rollout_epoch={len(cases) // slots}",
        f"env.eval.case_manifests={paths}",
        f"env.eval.seeds=[{SEED}]",
        f"env.eval.max_episode_steps={NATIVE_STEPS}",
        f"env.eval.max_steps_per_rollout_epoch={ROLLOUT_STEPS}",
        "++env.eval.trace=true",
        f"++env.eval.ee_controller={ee_controller}",
        f"rollout.model.model_path={checkpoint}",
        f"rollout.model.num_action_chunks={ACTION_HORIZON}",
        f"rollout.model.openpi.action_horizon={ACTION_HORIZON}",
        f"rollout.model.openpi.gripper_geometry_path={geometry}",
    ]
    if wrist_view is not None:
        fields = ",".join(
            f"{key}:{json.dumps(value, separators=(',', ':'))}"
            for key, value in wrist_view.items()
        )
        command.append("++env.eval.wrist_view={" + fields + "}")
    return command


def summarize_attempt(root: Path, cases: dict) -> dict:
    """Require one complete seed-zero trial and contiguous trace per frozen case."""
    trials = root / "trials"
    files = list(trials.glob("*/*.json"))
    if len(files) != len(cases) or {p.parent.name for p in files} != cases.keys():
        raise ValueError(
            f"Expected {len(cases)} unique completed trials under {trials}"
        )
    rows = []
    for case_id, (manifest, digest) in cases.items():
        result = read_json(trials / case_id / f"{SEED_FILE}.json")
        if (
            result["case_id"] != case_id
            or result["seed"] != SEED
            or result["status"] != "complete"
            or result["manifest_path"] != str(manifest)
            or result["initial_state_sha256"] != digest
            or (
                result["step"] != NATIVE_STEPS
                and not (
                    result.get("policy_action_failure")
                    or result.get("simulation_failure")
                )
            )
        ):
            raise ValueError(f"Trial identity or termination mismatch in {case_id}")
        distance = math.inf
        first_contact = None
        count = 0
        with (root / "traces" / case_id / f"{SEED_FILE}.jsonl").open() as trace:
            for count, line in enumerate(trace, 1):
                row = json.loads(line)
                if row["step"] != count - 1:
                    raise ValueError(f"Nonconsecutive native trace in {case_id}")
                tcp = [axis[3] for axis in row["tcp_world"][:3]]
                target = [axis[3] for axis in row["object_pose"][:3]]
                distance = min(distance, math.dist(tcp, target))
                if first_contact is None and row["robot_contact"]:
                    first_contact = row["step"]
        if count != result["step"] + 1:
            raise ValueError(f"Incomplete native trace in {case_id}")
        rows.append(
            {
                **result,
                "minimum_tcp_target_distance_m": distance,
                "first_target_contact_tick": first_contact,
            }
        )
    return {
        "trials": len(rows),
        "approach_10cm": sum(
            row["minimum_tcp_target_distance_m"] <= 0.10 for row in rows
        ),
        "correct_target_contact": sum(
            row["first_target_contact_tick"] is not None for row in rows
        ),
        "lift_5cm": sum(row["max_lift_m"] >= 0.05 for row in rows),
        "strict_success": sum(row["strict_success"] for row in rows),
        "terminal_official": sum(row["terminal_official"] for row in rows),
        "policy_action_failure": sum(
            bool(row.get("policy_action_failure")) for row in rows
        ),
        "simulation_failure": sum(bool(row.get("simulation_failure")) for row in rows),
        "rows": rows,
    }


def evaluate_group(
    checkpoint: Path,
    root: Path,
    cases: dict,
    args: argparse.Namespace,
    lock_fd: int,
    wrist_view: dict | None,
) -> dict:
    """Use the frozen group once, reusing all trial records on a clean restart."""
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "GROUP_COMPLETE.json"
    if receipt.is_file():
        return read_json(receipt)
    for attempt in sorted(root.glob("attempt_*")):
        try:
            result = summarize_attempt(attempt, cases)
        except (OSError, ValueError):
            continue
        write_json(receipt, result)
        return result

    attempt = root / f"attempt_{time.time_ns()}"
    attempt.mkdir()
    gpus = max(count for count in range(1, args.gpus + 1) if len(cases) % count == 0)
    slots = max(
        slots
        for slots in range(gpus, gpus * args.max_envs_per_gpu + 1, gpus)
        if len(cases) % slots == 0
    )
    device_ids = args.gpu_ids[:gpus]
    placement = json.dumps(",".join(map(str, device_ids)))
    command = eval_command(
        checkpoint,
        cases,
        placement,
        slots,
        args.geometry,
        args.ee_controller,
        wrist_view,
    )
    write_json(attempt / "COMMAND.json", {"argv": command})
    wait_gpus(device_ids, args.idle_memory_mib)
    environment = {**os.environ, "RLINF_LOG_DIR": str(attempt), "RAY_ADDRESS": "local"}
    LOG.info(
        "Evaluating %s on %s, %d cases using %d simultaneous slots",
        checkpoint.name,
        root.name,
        len(cases),
        slots,
    )
    with (attempt / "launcher.log").open("w") as stream:
        subprocess.run(
            command,
            cwd=attempt,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            pass_fds=(lock_fd,),
            check=True,
        )
    result = summarize_attempt(attempt, cases)
    write_json(receipt, result)
    return result


def evaluate_checkpoint_fast(
    checkpoint: Path,
    output: Path,
    groups: dict[str, dict],
    views: dict[str, dict | None],
    args: argparse.Namespace,
) -> dict[str, dict]:
    """Evaluate all incomplete groups of one checkpoint with a single policy load per GPU."""
    import sys

    molmobot_dir = str(Path(__file__).resolve().parent)
    if molmobot_dir not in sys.path:
        sys.path.insert(0, molmobot_dir)
    from fast_eval import run_molmobot_groups

    results: dict[str, dict] = {}
    pending_groups: list[dict] = []
    attempts: dict[str, tuple[Path, dict, Path]] = {}

    for name, cases in groups.items():
        root = output / name
        root.mkdir(parents=True, exist_ok=True)
        receipt = root / "GROUP_COMPLETE.json"
        if receipt.is_file():
            results[name] = read_json(receipt)
            continue
        reused = None
        for attempt in sorted(root.glob("attempt_*")):
            try:
                reused = summarize_attempt(attempt, cases)
                break
            except (OSError, ValueError):
                continue
        if reused is not None:
            write_json(receipt, reused)
            results[name] = reused
            continue

        attempt = root / f"attempt_{time.time_ns()}"
        attempt.mkdir()
        write_json(
            attempt / "COMMAND.json",
            {
                "backend": "fast",
                "gpus": args.gpu_ids,
                "envs_per_gpu": args.envs_per_gpu,
                "ee_controller": args.ee_controller,
                "attention_backend": args.attention_backend,
            },
        )
        pending_groups.append(
            {
                "name": name,
                "cases": cases,
                "wrist_view": views[name],
                "attempt_dir": attempt,
            }
        )
        attempts[name] = (attempt, cases, receipt)

    if pending_groups:
        LOG.info(
            "Evaluating %s via fast backend across %d pending groups (%d cases) on GPUs %s",
            checkpoint.name,
            len(pending_groups),
            sum(len(g["cases"]) for g in pending_groups),
            args.gpu_ids,
        )
        run_molmobot_groups(
            checkpoint=checkpoint,
            pending_groups=pending_groups,
            gpus=args.gpu_ids,
            envs_per_gpu=args.envs_per_gpu,
            geometry=args.geometry,
            ee_controller=args.ee_controller,
            trace=True,
            max_steps=NATIVE_STEPS,
            seed=SEED,
            idle_memory_mib=args.idle_memory_mib,
            attention_backend=args.attention_backend,
        )
        for name, (attempt, cases, receipt) in attempts.items():
            result = summarize_attempt(attempt, cases)
            write_json(receipt, result)
            results[name] = result

    return results


def main() -> None:
    """Run the checkpoint queue with the activated, validated evaluation environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument(
        "--gpu-ids",
        type=int,
        nargs="+",
        help="Physical NVIDIA GPU IDs for RLinf placement",
    )
    parser.add_argument("--idle-memory-mib", type=int, default=500)
    parser.add_argument("--max-envs-per-gpu", type=int, default=7)
    parser.add_argument(
        "--backend",
        choices=("ray", "fast"),
        default="ray",
        help="Execution backend: 'ray' (legacy per-group subprocess) or 'fast' (single-load batched)",
    )
    parser.add_argument(
        "--envs-per-gpu",
        type=int,
        default=8,
        help="Concurrent MuJoCo+EGL environment slots per GPU when --backend fast is used",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
        help="Attention backend used when --backend fast is selected",
    )
    parser.add_argument(
        "--ee-controller", choices=("chunk_ik", "cartesian"), default="chunk_ik"
    )
    parser.add_argument("--wrist-view", type=Path)
    parser.add_argument("--wrist-probe", type=Path)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path(
            "/mnt/public/daibo/robot-data-pipeline/workflows/qtarget/molmo_gripper_geometry.npz"
        ),
    )
    args = parser.parse_args()
    if args.gpu_ids is None:
        args.gpu_ids = list(range(args.gpus))
    elif (
        len(args.gpu_ids) != args.gpus
        or min(args.gpu_ids) < 0
        or len(set(args.gpu_ids)) != args.gpus
    ):
        parser.error("--gpu-ids requires --gpus distinct nonnegative device IDs")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.geometry = args.geometry.resolve(strict=True)
    wrist_view_path = args.wrist_view
    wrist_view = read_json(wrist_view_path) if wrist_view_path is not None else None
    if args.wrist_probe is not None and wrist_view is None:
        parser.error("--wrist-probe requires --wrist-view")
    run = args.run.resolve(strict=True)
    root = run / "checkpoint_eval"
    root.mkdir(exist_ok=True)
    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule_path = run / "TRAIN_SCHEDULE.json"
        LOG.info("Waiting for %s", schedule_path)
        while not schedule_path.is_file():
            time.sleep(15)
        schedule = read_json(schedule_path)
        steps = schedule["checkpoint_steps"]
        if (
            not steps
            or any(type(step) is not int or step < 1 for step in steps)
            or len(steps) != len(set(steps))
        ):
            raise ValueError(
                f"Expected unique positive checkpoint steps in {schedule_path}"
            )
        checkpoint_root = absolute_path(schedule["checkpoint_root"])
        panel = absolute_path(schedule["groups_file"])
        groups, paired = load_groups(panel, schedule.get("group_counts"))
        views = dict.fromkeys(groups, wrist_view)
        queue = {
            "schedule_sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
            "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
        }
        if args.ee_controller != "chunk_ik":
            queue["ee_controller"] = args.ee_controller
        if wrist_view_path is not None:
            queue["wrist_view_sha256"] = hashlib.sha256(
                wrist_view_path.read_bytes()
            ).hexdigest()
        if args.wrist_probe is not None:
            frozen_cases = {
                key: value for group in groups.values() for key, value in group.items()
            }
            probe = {}
            for row in read_json(args.wrist_probe):
                case_id = row["baseline"]["case_id"]
                manifest, digest = frozen_cases[case_id]
                if (
                    case_id in probe
                    or absolute_path(row["manifest"]).resolve() != manifest
                ):
                    raise ValueError(f"Inconsistent wrist probe case: {case_id}")
                probe[case_id] = manifest, digest
            if not probe:
                raise ValueError(f"Empty wrist probe: {args.wrist_probe}")
            groups["calibrated_roll90_probe"] = probe
            views["calibrated_roll90_probe"] = {**wrist_view, "gripper_roll_deg": 90}
            queue["wrist_probe_sha256"] = hashlib.sha256(
                args.wrist_probe.read_bytes()
            ).hexdigest()
        if (root / "QUEUE_INPUT.json").is_file() and read_json(
            root / "QUEUE_INPUT.json"
        ) != queue:
            raise ValueError(f"Existing queue schedule or panel differs: {root}")
        write_json(root / "QUEUE_INPUT.json", queue)
        train_exit = (
            absolute_path(schedule["train_exit_file"])
            if schedule.get("train_exit_file")
            else None
        )
        checkpoints = [
            (step, checkpoint_root / f"global_step_{step}", f"global_step_{step}")
            for step in steps
        ]
        if baseline := schedule.get("evaluation_baseline"):
            checkpoint = absolute_path(baseline)
            step = read_json(checkpoint / "CHECKPOINT_COMPLETE.json")["global_step"]
            checkpoints.insert(0, (step, checkpoint, "baseline"))
        for step, checkpoint, output_name in checkpoints:
            marker = wait_checkpoint(checkpoint, step, train_exit)
            output = root / output_name
            if args.backend == "fast":
                results = evaluate_checkpoint_fast(
                    checkpoint, output, groups, views, args
                )
            else:
                results = {
                    name: evaluate_group(
                        checkpoint,
                        output / name,
                        cases,
                        args,
                        lock.fileno(),
                        views[name],
                    )
                    for name, cases in groups.items()
                }
            for name, pairs in paired.items():
                success = {
                    row["case_id"]: row["strict_success"]
                    for row in results[name]["rows"]
                }
                results[name]["target_pairs"] = len(pairs)
                results[name]["both_targets_strict_success"] = sum(
                    all(success[case_id] for case_id in pair) for pair in pairs.values()
                )
            write_json(
                output / "CHECKPOINT_EVAL_COMPLETE.json",
                {
                    "global_step": step,
                    "source_checkpoint_marker": str(marker),
                    "groups": {
                        name: {
                            key: value for key, value in result.items() if key != "rows"
                        }
                        for name, result in results.items()
                    },
                },
            )
            LOG.info(
                "Checkpoint %d finished all %d frozen trials",
                step,
                sum(len(cases) for cases in groups.values()),
            )
        write_json(root / "QUEUE_COMPLETE.json", {**queue, "checkpoint_steps": steps})


if __name__ == "__main__":
    main()
