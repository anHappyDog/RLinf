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

"""Unified closed-loop evaluator for contact-active 3D policies."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.contact_active import common  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run closed-loop evaluation for a ContactActivePolicy checkpoint."
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--task",
        choices=("peg", "drawer_mujoco", "drawer_libero"),
        required=True,
    )
    p.add_argument("--num-episodes", type=int, default=30)
    p.add_argument("--seed-start", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-q-guided", action="store_true")
    p.add_argument("--n-random", type=int, default=0)
    p.add_argument("--noise-std", type=float, default=0.25)
    p.add_argument("--kp", type=float, default=150.0)
    p.add_argument("--yaw-perturb-deg", type=float, default=0.0)
    p.add_argument("--offset-min-mm", type=float, default=4.0)
    p.add_argument("--offset-max-mm", type=float, default=4.0)
    p.add_argument("--dz-max-mm", type=float, default=0.0)
    p.add_argument("--randomize-physics", action="store_true")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _print_summary(payload: dict[str, Any]) -> None:
    rows: list[tuple[str, str]] = [
        ("checkpoint", str(payload["checkpoint"])),
        ("task", str(payload["task"])),
        ("mode", "q_guided" if payload["use_q_guided"] else "actor_only"),
        ("episodes", f"{payload['num_episodes']} (seed_start={payload['seed_start']})"),
        ("randomize_physics", str(payload["randomize_physics"])),
        ("success_rate", f"{payload['success_rate']:.4f}"),
        ("mean_steps", f"{payload['mean_steps']:.2f}"),
        ("mean_return", f"{payload['mean_return']:.4f}"),
    ]
    if payload["task"] == "peg":
        rows.extend(
            [
                ("offset_range_mm", str(payload["offset_range_mm"])),
                ("dz_max_mm", f"{payload['dz_max_mm']:.2f}"),
                (
                    "sign_sr (+ / -)",
                    f"{payload['sign_pos_sr']:.4f} / {payload['sign_neg_sr']:.4f}",
                ),
                ("initial_probe_rate", f"{payload['initial_probe_rate']:.4f}"),
                (
                    "post_block_recovery",
                    f"{payload['post_block_recovery_rate']:.4f} "
                    f"({payload['blocked_successes']}/{payload['blocked_episodes']})",
                ),
            ]
        )
    else:
        if payload["task"] == "drawer_libero":
            rows.extend(
                [
                    ("kp", f"{payload['kp']:.1f}"),
                    ("yaw_perturb_deg", f"{payload['yaw_perturb_deg']:.1f}"),
                ]
            )
        rows.extend(
            [
                ("mean_pull_mm", f"{payload['mean_pull_mm']:.2f}"),
                (
                    "regrasp_recovery",
                    f"{payload['regrasp_recovery_rate']:.4f} "
                    f"({payload['missed_or_slip_successes']}/"
                    f"{payload['missed_or_slip_episodes']})",
                ),
                ("lateral_steer_rate", f"{payload['lateral_steer_rate']:.4f}"),
            ]
        )
    rows.append(("elapsed_sec", f"{payload['elapsed_sec']:.2f}"))

    width = max(len(k) for k, _ in rows) + 2
    border = "-" * (width + 42)
    print(border)
    for k, v in rows:
        print(f"{k:<{width}}: {v}")
    print(border)


def main() -> None:
    args = _parse_args()
    common.set_seed(args.seed)
    device = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    policy, ckpt_meta = common.load_checkpoint(args.checkpoint, device)
    expected_dim = common.action_dim_for_task(args.task)
    if policy.cfg.action_dim != expected_dim:
        raise ValueError(
            f"Checkpoint action_dim={policy.cfg.action_dim} does not match "
            f"task={args.task!r} (expected {expected_dim})"
        )

    seeds = list(range(args.seed_start, args.seed_start + args.num_episodes))
    gen = (
        torch.Generator(device=device).manual_seed(args.seed)
        if args.n_random > 0
        else None
    )
    env = common.make_env(
        args.task,
        randomize_physics=args.randomize_physics,
        kp=args.kp,
        yaw_perturb_deg=args.yaw_perturb_deg,
    )
    t0 = time.time()
    try:
        result = common.evaluate_policy(
            env,
            args.task,
            policy,
            device,
            seeds=seeds,
            use_q_guided=args.use_q_guided,
            n_random=args.n_random,
            noise_std=args.noise_std,
            hidden_offset_range_mm=(args.offset_min_mm, args.offset_max_mm),
            dz_offset_range_mm=(0.0, args.dz_max_mm),
            sign_mode="alternate",
            randomize_physics=args.randomize_physics,
            generator=gen,
        )
    finally:
        env.close()

    elapsed = round(time.time() - t0, 2)
    payload: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "task": args.task,
        "seed": args.seed,
        "use_q_guided": bool(args.use_q_guided),
        "n_random": args.n_random,
        "noise_std": args.noise_std,
        "num_episodes": args.num_episodes,
        "seed_start": args.seed_start,
        "kp": args.kp,
        "yaw_perturb_deg": args.yaw_perturb_deg,
        "offset_range_mm": [args.offset_min_mm, args.offset_max_mm],
        "dz_max_mm": args.dz_max_mm,
        "randomize_physics": bool(args.randomize_physics),
        "elapsed_sec": elapsed,
        "ckpt_meta": _json_safe(ckpt_meta),
        **result,
    }
    _print_summary(payload)
    if args.out_json is not None:
        common.write_json(args.out_json, payload)


if __name__ == "__main__":
    main()
