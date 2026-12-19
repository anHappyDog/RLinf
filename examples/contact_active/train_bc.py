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

"""Behavior cloning trainer for B1 (no history, no DR) and B2 (history + DR)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from examples.contact_active.common import (
    action_dim_for_task,
    encode_obs,
    evaluate_policy,
    make_env,
    reset_env,
    save_checkpoint,
    set_seed,
    stack_obs,
    write_json,
)
from rlinf.models.embodiment.contact_active_3d import (
    ContactActiveConfig,
    ContactActivePolicy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train B1/B2 BC contact-active policy")
    parser.add_argument(
        "--task", type=str, required=True, choices=["peg", "drawer_mujoco"]
    )
    parser.add_argument("--method", type=str, required=True, choices=["b1", "b2"])
    parser.add_argument("--budget-steps", type=int, default=6000)
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def collect_expert_dataset(
    env: Any,
    task: str,
    budget_steps: int,
    seed: int,
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray], dict[str, Any]]:
    """Collect successful expert trajectories under a strict env-step budget."""
    kept_obs: list[dict[str, np.ndarray]] = []
    kept_act: list[np.ndarray] = []
    env_steps_used = 0
    episodes_total = 0
    episodes_succeeded = 0
    ep_lengths: list[int] = []

    while env_steps_used < budget_steps:
        ep_seed = 10000 + seed * 100000 + episodes_total
        obs, _ = reset_env(env, task, ep_seed)
        ep_obs: list[dict[str, np.ndarray]] = []
        ep_act: list[np.ndarray] = []
        ep_steps = 0
        succeeded = False

        while env_steps_used < budget_steps:
            action = np.asarray(env.expert_action(), dtype=np.float32)
            ep_obs.append({k: v.copy() for k, v in obs.items()})
            ep_act.append(action.copy())
            obs, _, terminated, truncated, info = env.step(action)
            env_steps_used += 1
            ep_steps += 1
            if terminated or truncated:
                succeeded = bool(info.get("success", False))
                break

        episodes_total += 1
        ep_lengths.append(ep_steps)
        if succeeded:
            episodes_succeeded += 1
            kept_obs.extend(ep_obs)
            kept_act.extend(ep_act)

    if not kept_obs:
        raise RuntimeError(
            f"Expert collected 0 successful transitions within budget_steps={budget_steps}"
        )

    stats = {
        "task": task,
        "seed": seed,
        "budget_steps": budget_steps,
        "env_steps_used": env_steps_used,
        "episodes_total": episodes_total,
        "episodes_succeeded": episodes_succeeded,
        "expert_success_rate": float(episodes_succeeded / max(1, episodes_total)),
        "kept_transitions": len(kept_obs),
        "mean_episode_steps": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
    }
    return kept_obs, kept_act, stats


def train_bc(
    policy: ContactActivePolicy,
    obs_tensors: dict[str, torch.Tensor],
    act_tensor: torch.Tensor,
    *,
    train_steps: int,
    batch_size: int,
    lr: float,
    nll_weight: float = 0.05,
) -> list[dict[str, float]]:
    """Train actor mean (MSE) and diagonal Gaussian NLL on expert transitions."""
    policy.train()
    n_samples = int(act_tensor.shape[0])
    device = act_tensor.device
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_steps), eta_min=lr * 0.1
    )

    history: list[dict[str, float]] = []
    for step in range(1, train_steps + 1):
        idx = torch.randint(0, n_samples, (batch_size,), device=device)
        batch = {k: v[idx] for k, v in obs_tensors.items()}
        target_act = act_tensor[idx]

        z = encode_obs(policy, batch)
        mean = policy.actor_mean(z)
        mse_loss = F.mse_loss(mean, target_act)
        nll_loss = -policy.dist(z).log_prob(target_act).sum(dim=-1).mean()
        loss = mse_loss + nll_weight * nll_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 500 == 0 or step == train_steps:
            std_mean = float(
                policy.actor_log_std.detach()
                .clamp(policy.cfg.log_std_min, policy.cfg.log_std_max)
                .exp()
                .mean()
                .item()
            )
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 6),
                "mse_loss": round(float(mse_loss.item()), 6),
                "nll_loss": round(float(nll_loss.item()), 6),
                "std_mean": round(std_mean, 4),
            }
            history.append(rec)
            print(
                f"[BC step {step:5d}/{train_steps}] "
                f"loss={rec['loss']:.5f} mse={rec['mse_loss']:.5f} "
                f"nll={rec['nll_loss']:.4f} std={rec['std_mean']:.4f}",
                flush=True,
            )
    return history


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    set_seed(args.seed)
    device = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    use_history = args.method == "b2"
    randomize_physics = args.method == "b2"
    env = make_env(args.task, randomize_physics=randomize_physics)
    try:
        kept_obs, kept_act, expert_stats = collect_expert_dataset(
            env, args.task, args.budget_steps, args.seed
        )
        expert_stats["method"] = args.method
        expert_stats["use_history"] = use_history
        expert_stats["randomize_physics"] = randomize_physics
        write_json(args.out_dir / "expert_stats.json", expert_stats)
        print(
            f"[BC {args.method}] collected {expert_stats['kept_transitions']} "
            f"transitions ({expert_stats['episodes_succeeded']}/"
            f"{expert_stats['episodes_total']} succ, "
            f"steps={expert_stats['env_steps_used']}/{args.budget_steps})",
            flush=True,
        )

        cfg = ContactActiveConfig(
            action_dim=action_dim_for_task(args.task),
            use_history=use_history,
        )
        policy = ContactActivePolicy(cfg).to(device)
        obs_tensors = stack_obs(kept_obs, device)
        act_tensor = torch.from_numpy(np.stack(kept_act, axis=0)).to(
            device=device, dtype=torch.float32
        )

        train_history = train_bc(
            policy,
            obs_tensors,
            act_tensor,
            train_steps=args.train_steps,
            batch_size=args.batch_size,
            lr=args.lr,
        )

        eval_seeds = list(range(1000, 1000 + args.eval_episodes))
        eval_res = evaluate_policy(
            env,
            args.task,
            policy,
            device,
            seeds=eval_seeds,
            use_q_guided=False,
            randomize_physics=False,
        )
    finally:
        env.close()

    wall_s = round(time.monotonic() - t0, 2)
    meta = {
        "task": args.task,
        "method": args.method,
        "seed": args.seed,
        "budget_steps": args.budget_steps,
        "env_steps_used": expert_stats["env_steps_used"],
        "train_steps": args.train_steps,
        "eval_success_rate": eval_res["success_rate"],
        "wall_time_s": wall_s,
    }
    save_checkpoint(args.out_dir / "checkpoint.pt", policy, meta)
    metrics = {
        "config": {
            "task": args.task,
            "method": args.method,
            "use_history": use_history,
            "randomize_physics": randomize_physics,
            "budget_steps": args.budget_steps,
            "train_steps": args.train_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "eval_episodes": args.eval_episodes,
        },
        "expert_stats": expert_stats,
        "train_history": train_history,
        "eval": eval_res,
        "wall_time_s": wall_s,
    }
    write_json(args.out_dir / "metrics.json", metrics)
    sign_str = (
        f" (+/-)={eval_res['sign_pos_sr']:.2f}/{eval_res['sign_neg_sr']:.2f}"
        if args.task == "peg"
        else ""
    )
    print(
        f"[BC {args.method}] done in {wall_s:.1f}s | "
        f"eval_sr={eval_res['success_rate']:.3f}{sign_str} "
        f"mean_ret={eval_res['mean_return']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
