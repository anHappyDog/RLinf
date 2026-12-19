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

"""On-policy continuous PPO trainer (B4) for contact-active 3D policies."""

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
    append_jsonl,
    encode_obs,
    evaluate_policy,
    load_checkpoint,
    make_env,
    obs_to_batch,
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
    parser = argparse.ArgumentParser(description="Train B4 PPO contact-active policy")
    parser.add_argument(
        "--task", type=str, required=True, choices=["peg", "drawer_mujoco"]
    )
    parser.add_argument("--budget-steps", type=int, default=10000)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--ppo-epochs", type=int, default=6)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    trunc_next_vals: np.ndarray,
    last_val: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and returns distinguishing termination vs truncation."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        if terminated[t]:
            gae = float(rewards[t] - values[t])
        elif truncated[t]:
            gae = float(rewards[t] + gamma * trunc_next_vals[t] - values[t])
        else:
            next_v = last_val if t == n - 1 else float(values[t + 1])
            delta = float(rewards[t]) + gamma * next_v - float(values[t])
            gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
    return advantages, advantages + values


def _ppo_update(
    policy: ContactActivePolicy,
    optimizer: torch.optim.Optimizer,
    rollout: dict[str, Any],
    adv_np: np.ndarray,
    ret_np: np.ndarray,
    *,
    device: torch.device,
    ppo_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    ent_coef: float,
) -> dict[str, float]:
    """Run clipped PPO surrogate, value, and entropy updates on one rollout."""
    policy.train()
    obs_t = stack_obs(rollout["obs"], device)
    act_t = torch.from_numpy(rollout["act"]).to(device=device, dtype=torch.float32)
    old_lp = torch.from_numpy(rollout["logp"]).to(device=device, dtype=torch.float32)
    adv_t = torch.from_numpy(adv_np).to(device=device, dtype=torch.float32)
    ret_t = torch.from_numpy(ret_np).to(device=device, dtype=torch.float32)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / adv_t.std().clamp_min(1e-8)

    n = act_t.shape[0]
    mb = max(1, min(minibatch_size, n))
    pg_losses, v_losses, entropies = [], [], []

    for _ in range(ppo_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, mb):
            idx = perm[start : start + mb]
            z = encode_obs(policy, {k: v[idx] for k, v in obs_t.items()})
            new_lp, entropy, new_val = policy.evaluate_actions(z, act_t[idx])

            ratio = torch.exp((new_lp - old_lp[idx]).clamp(-20.0, 20.0))
            surr1 = ratio * adv_t[idx]
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
            pg_loss = -torch.minimum(surr1, surr2).mean()
            v_loss = 0.5 * F.mse_loss(new_val, ret_t[idx])
            ent_mean = entropy.mean()
            loss = pg_loss + 0.5 * v_loss - ent_coef * ent_mean

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
            optimizer.step()

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            entropies.append(float(ent_mean.item()))

    return {
        "pg_loss": round(float(np.mean(pg_losses)), 5),
        "v_loss": round(float(np.mean(v_losses)), 5),
        "entropy": round(float(np.mean(entropies)), 4),
    }


def _init_policy(
    task: str, init_ckpt: Path | None, device: torch.device
) -> ContactActivePolicy:
    act_dim = action_dim_for_task(task)
    if init_ckpt is not None:
        policy, _ = load_checkpoint(init_ckpt, device)
        if policy.cfg.action_dim != act_dim:
            raise ValueError(
                f"init_ckpt action_dim={policy.cfg.action_dim} != task {act_dim}"
            )
        if not policy.cfg.use_history:
            raise ValueError("B4 PPO requires a policy with use_history=True")
        return policy
    return ContactActivePolicy(
        ContactActiveConfig(action_dim=act_dim, use_history=True)
    ).to(device)


@torch.no_grad()
def _collect_rollout(
    env: Any,
    policy: ContactActivePolicy,
    state: dict[str, Any],
    *,
    task: str,
    seed: int,
    n_collect: int,
    device: torch.device,
) -> dict[str, Any]:
    """Collect ``n_collect`` on-policy environment steps while updating ``state``."""
    policy.eval()
    act_dim = action_dim_for_task(task)
    obs_buf: list[dict[str, np.ndarray]] = []
    act_buf = np.zeros((n_collect, act_dim), dtype=np.float32)
    logp_buf = np.zeros(n_collect, dtype=np.float32)
    rew_buf = np.zeros(n_collect, dtype=np.float32)
    val_buf = np.zeros(n_collect, dtype=np.float32)
    term_buf = np.zeros(n_collect, dtype=bool)
    trunc_buf = np.zeros(n_collect, dtype=bool)
    trunc_v = np.zeros(n_collect, dtype=np.float32)

    for t in range(n_collect):
        if state["need_reset"]:
            ep_seed = 20000 + seed * 100000 + state["ep_idx"]
            state["obs"], _ = reset_env(env, task, ep_seed)
            state["ep_ret"] = 0.0
            state["need_reset"] = False

        obs = state["obs"]
        z = encode_obs(policy, obs_to_batch(obs, device))
        dist = policy.dist(z)
        raw_t = dist.sample()
        logp_t = dist.log_prob(raw_t).sum(dim=-1)
        val_t = policy.value(z)
        raw_np = raw_t[0].cpu().numpy().astype(np.float32)
        exec_np = np.clip(raw_np, -1.0, 1.0).astype(np.float32)

        next_obs, reward, terminated, truncated, info = env.step(exec_np)
        state["env_steps"] += 1
        state["ep_ret"] += float(reward)

        obs_buf.append({k: v.copy() for k, v in obs.items()})
        act_buf[t] = raw_np
        logp_buf[t] = float(logp_t.item())
        rew_buf[t] = float(reward)
        val_buf[t] = float(val_t.item())
        term_buf[t] = bool(terminated)
        trunc_buf[t] = bool(truncated)

        if truncated and not terminated:
            nv = policy.value(encode_obs(policy, obs_to_batch(next_obs, device)))
            trunc_v[t] = float(nv.item())

        if terminated or truncated:
            state["ep_returns"].append(state["ep_ret"])
            state["ep_successes"].append(bool(info.get("success", False)))
            state["ep_idx"] += 1
            state["need_reset"] = True
        else:
            state["obs"] = next_obs

    last_val = 0.0
    if not state["need_reset"]:
        lv = policy.value(encode_obs(policy, obs_to_batch(state["obs"], device)))
        last_val = float(lv.item())

    return {
        "obs": obs_buf,
        "act": act_buf,
        "logp": logp_buf,
        "rew": rew_buf,
        "val": val_buf,
        "term": term_buf,
        "trunc": trunc_buf,
        "trunc_v": trunc_v,
        "last_val": last_val,
    }


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    set_seed(args.seed)
    device = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = args.out_dir / "curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    policy = _init_policy(args.task, args.init_ckpt, device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    env = make_env(args.task, randomize_physics=True)

    milestones = [
        (frac, max(1, int(round(args.budget_steps * frac))))
        for frac in (0.25, 0.50, 0.75, 1.0)
    ]
    next_ms_idx = 0
    eval_seeds = list(range(1000, 1000 + args.eval_episodes))
    state: dict[str, Any] = {
        "env_steps": 0,
        "ep_idx": 0,
        "ep_ret": 0.0,
        "ep_returns": [],
        "ep_successes": [],
        "obs": {},
        "need_reset": True,
    }
    curve: list[dict[str, Any]] = []
    best_key: tuple[float, float] = (-1.0, -1e9)
    last_eval: dict[str, Any] = {}

    try:
        while state["env_steps"] < args.budget_steps:
            n_collect = min(args.rollout_steps, args.budget_steps - state["env_steps"])
            rollout = _collect_rollout(
                env,
                policy,
                state,
                task=args.task,
                seed=args.seed,
                n_collect=n_collect,
                device=device,
            )
            adv_np, ret_np = _compute_gae(
                rollout["rew"],
                rollout["val"],
                rollout["term"],
                rollout["trunc"],
                rollout["trunc_v"],
                rollout["last_val"],
                args.gamma,
                args.gae_lambda,
            )
            upd = _ppo_update(
                policy,
                optimizer,
                rollout,
                adv_np,
                ret_np,
                device=device,
                ppo_epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                clip_eps=args.clip_eps,
                ent_coef=args.ent_coef,
            )

            recent = state["ep_successes"][-20:]
            train_sr = float(np.mean(recent)) if recent else 0.0
            train_ret = float(np.mean(state["ep_returns"][-20:])) if recent else 0.0
            steps_now = state["env_steps"]
            print(
                f"[PPO steps={steps_now:5d}/{args.budget_steps}] "
                f"train_sr20={train_sr:.3f} train_ret20={train_ret:.3f} "
                f"pg={upd['pg_loss']:.4f} vf={upd['v_loss']:.4f} "
                f"ent={upd['entropy']:.3f}",
                flush=True,
            )

            reached: list[float] = []
            while (
                next_ms_idx < len(milestones)
                and steps_now >= milestones[next_ms_idx][1]
            ):
                reached.append(milestones[next_ms_idx][0])
                next_ms_idx += 1

            if reached:
                last_eval = evaluate_policy(
                    env,
                    args.task,
                    policy,
                    device,
                    seeds=eval_seeds,
                    use_q_guided=False,
                    randomize_physics=False,
                )
                state["need_reset"] = True
                eval_compact = {k: v for k, v in last_eval.items() if k != "episodes"}
                for frac in reached:
                    row = {
                        "milestone_frac": frac,
                        "env_steps_used": steps_now,
                        "train_sr20": round(train_sr, 4),
                        "train_ret20": round(train_ret, 4),
                        "update": upd,
                        "eval": eval_compact,
                    }
                    append_jsonl(curve_path, row)
                    curve.append(row)

                cand_key = (last_eval["success_rate"], last_eval["mean_return"])
                if cand_key > best_key:
                    best_key = cand_key
                    save_checkpoint(
                        args.out_dir / "best_checkpoint.pt",
                        policy,
                        {
                            "task": args.task,
                            "method": "b4_ppo",
                            "seed": args.seed,
                            "env_steps_used": steps_now,
                            "eval_success_rate": last_eval["success_rate"],
                            "eval_mean_return": last_eval["mean_return"],
                        },
                    )
                sign_str = (
                    f" (+/-)={last_eval['sign_pos_sr']:.2f}/{last_eval['sign_neg_sr']:.2f}"
                    if args.task == "peg"
                    else ""
                )
                print(
                    f"[PPO eval @{steps_now}] sr={last_eval['success_rate']:.3f}"
                    f"{sign_str} mean_ret={last_eval['mean_return']:.3f} "
                    f"best_sr={best_key[0]:.3f}",
                    flush=True,
                )
    finally:
        env.close()

    wall_s = round(time.monotonic() - t0, 2)
    cfg_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    cfg_dict["method"] = "b4_ppo"
    save_checkpoint(
        args.out_dir / "checkpoint.pt",
        policy,
        {
            "task": args.task,
            "method": "b4_ppo",
            "seed": args.seed,
            "budget_steps": args.budget_steps,
            "env_steps_used": state["env_steps"],
            "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
            "eval_success_rate": last_eval.get("success_rate", 0.0),
            "best_eval_success_rate": best_key[0],
            "wall_time_s": wall_s,
        },
    )
    write_json(
        args.out_dir / "metrics.json",
        {
            "config": cfg_dict,
            "env_steps_used": state["env_steps"],
            "train_episodes": state["ep_idx"],
            "best_eval_success_rate": best_key[0],
            "curve": curve,
            "final_eval": last_eval,
            "wall_time_s": wall_s,
        },
    )
    print(
        f"[PPO] done in {wall_s:.1f}s | steps={state['env_steps']}/{args.budget_steps} "
        f"best_sr={best_key[0]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
