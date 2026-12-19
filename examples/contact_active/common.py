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

"""Shared environment, tensor, checkpoint, and evaluation utilities."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.models.embodiment.contact_active_3d import (
    ContactActiveConfig,
    ContactActivePolicy,
)

TASK_ACTION_DIMS: dict[str, int] = {
    "peg": 3,
    "drawer_mujoco": 4,
    "drawer_libero": 4,
}
_OBS_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("pts_ee", torch.float32),
    ("pts_valid", torch.bool),
    ("hist_feat", torch.float32),
    ("hist_valid", torch.bool),
    ("proprio", torch.float32),
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def action_dim_for_task(task: str) -> int:
    """Return continuous EE-local action dimensionality for ``task``."""
    if task not in TASK_ACTION_DIMS:
        raise ValueError(
            f"Unsupported task={task!r}; expected one of {sorted(TASK_ACTION_DIMS)}"
        )
    return TASK_ACTION_DIMS[task]


def make_env(
    task: str,
    *,
    randomize_physics: bool = False,
    kp: float = 150.0,
    yaw_perturb_deg: float = 0.0,
    img_wh: tuple[int, int] = (256, 144),
) -> Any:
    """Lazily construct the requested contact-active environment adapter."""
    if task == "peg":
        from evaluations.contact_active.peg_env import PegInsertionContactEnv

        return PegInsertionContactEnv(
            img_wh=img_wh, randomize_physics=randomize_physics
        )
    if task == "drawer_mujoco":
        from evaluations.contact_active.drawer_env import MuJoCoDrawerContactEnv

        return MuJoCoDrawerContactEnv(
            img_wh=img_wh, randomize_physics=randomize_physics
        )
    if task == "drawer_libero":
        from evaluations.contact_active.drawer_env import LiberoDrawerContactEnv

        return LiberoDrawerContactEnv(
            kp=kp, yaw_perturb_deg=yaw_perturb_deg, img_wh=img_wh
        )
    raise ValueError(
        f"Unsupported task={task!r}; expected one of {sorted(TASK_ACTION_DIMS)}"
    )


def reset_env(
    env: Any,
    task: str,
    seed: int,
    *,
    hidden_offset_range_mm: tuple[float, float] = (3.5, 5.5),
    dz_offset_range_mm: tuple[float, float] = (0.0, 0.0),
    randomize_physics: bool | None = None,
    sign_mode: str = "random",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Reset any contact-active adapter with task-appropriate kwargs."""
    if task == "peg":
        peg_sign_mode = "alt" if sign_mode == "alternate" else sign_mode
        return env.reset(
            seed=int(seed),
            hidden_offset_range_mm=hidden_offset_range_mm,
            sign_mode=peg_sign_mode,
            dz_offset_range_mm=dz_offset_range_mm,
            randomize_physics=randomize_physics,
        )
    if task == "drawer_mujoco":
        return env.reset(seed=int(seed), randomize_physics=randomize_physics)
    if task == "drawer_libero":
        return env.reset(init_idx=int(seed), seed=int(seed))
    raise ValueError(
        f"Unsupported task={task!r}; expected one of {sorted(TASK_ACTION_DIMS)}"
    )


def obs_to_batch(
    obs: dict[str, np.ndarray], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Convert a single unprivileged obs dict to `[1, ...]` tensors."""
    dev = torch.device(device)
    return {
        k: torch.as_tensor(obs[k], dtype=dt, device=dev).unsqueeze(0)
        for k, dt in _OBS_DTYPES
    }


def stack_obs(
    obs_list: list[dict[str, np.ndarray]], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Stack a non-empty list of obs dicts into `[B, ...]` tensors."""
    if not obs_list:
        raise ValueError("obs_list must be non-empty")
    dev = torch.device(device)
    return {
        k: torch.from_numpy(np.stack([o[k] for o in obs_list], axis=0)).to(
            device=dev, dtype=dt
        )
        for k, dt in _OBS_DTYPES
    }


def encode_obs(
    policy: ContactActivePolicy, batch: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Encode a batched observation dictionary with ``policy.encode``."""
    return policy.encode(
        batch["pts_ee"],
        batch["pts_valid"],
        batch["hist_feat"],
        batch["hist_valid"],
        batch["proprio"],
    )


def save_checkpoint(
    path: str | Path, policy: ContactActivePolicy, meta: dict[str, Any]
) -> None:
    """Atomically save policy config, CPU weights, and metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    payload = {
        "cfg": asdict(policy.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "meta": dict(meta),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(
    path: str | Path, device: torch.device | str
) -> tuple[ContactActivePolicy, dict[str, Any]]:
    """Load a saved ``ContactActivePolicy`` checkpoint and its metadata."""
    dev = torch.device(device)
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    policy = ContactActivePolicy(ContactActiveConfig(**payload["cfg"])).to(dev)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("meta", {}))


def write_json(path: str | Path, data: Any) -> None:
    """Write formatted JSON atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    os.replace(tmp_path, out_path)


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=False) + "\n")


def _extract_pull_mm(info: dict[str, Any]) -> float:
    if "pull_dist_mm" in info:
        return float(info["pull_dist_mm"])
    if "slide_delta_mm" in info:
        return float(info["slide_delta_mm"])
    if "pull_dist_m" in info:
        return 1000.0 * float(info["pull_dist_m"])
    return 1000.0 * float(info.get("slide_delta_m", 0.0))


def _summarize_episodes(
    task: str, episodes: list[dict[str, Any]], use_q_guided: bool
) -> dict[str, Any]:
    n_eps = len(episodes)
    summary: dict[str, Any] = {
        "task": task,
        "num_episodes": n_eps,
        "use_q_guided": bool(use_q_guided),
        "success_rate": float(sum(e["success"] for e in episodes) / n_eps),
        "mean_steps": float(sum(e["steps"] for e in episodes) / n_eps),
        "mean_return": float(sum(e["return"] for e in episodes) / n_eps),
    }
    if task == "peg":
        blocked = [e for e in episodes if e["blocked"]]
        blocked_succ = sum(e["success"] for e in blocked)
        pos_eps = [e for e in episodes if e["seed"] % 2 == 0]
        neg_eps = [e for e in episodes if e["seed"] % 2 == 1]
        summary["sign_pos_sr"] = (
            float(sum(e["success"] for e in pos_eps) / len(pos_eps)) if pos_eps else 0.0
        )
        summary["sign_neg_sr"] = (
            float(sum(e["success"] for e in neg_eps) / len(neg_eps)) if neg_eps else 0.0
        )
        summary["initial_probe_rate"] = float(
            sum(e["initial_probe"] for e in episodes) / n_eps
        )
        summary["blocked_episodes"] = len(blocked)
        summary["blocked_successes"] = blocked_succ
        summary["post_block_recovery_rate"] = (
            float(blocked_succ / len(blocked)) if blocked else 0.0
        )
    else:
        miss_eps = [e for e in episodes if e["missed_or_slip"]]
        miss_succ = sum(e["success"] for e in miss_eps)
        summary["mean_pull_mm"] = float(sum(e["pull_mm"] for e in episodes) / n_eps)
        summary["missed_or_slip_episodes"] = len(miss_eps)
        summary["missed_or_slip_successes"] = miss_succ
        summary["regrasp_recovery_rate"] = (
            float(miss_succ / len(miss_eps)) if miss_eps else 0.0
        )
        summary["lateral_steer_rate"] = float(
            sum(e["lateral_steer"] for e in episodes) / n_eps
        )
    summary["episodes"] = episodes
    return summary


def _rollout_eval_episode(
    env: Any,
    task: str,
    policy: ContactActivePolicy,
    dev: torch.device,
    obs: dict[str, np.ndarray],
    seed: int,
    *,
    use_q_guided: bool,
    cands: torch.Tensor | None,
    n_random: int,
    noise_std: float,
    generator: torch.Generator | None,
) -> dict[str, Any]:
    ep_return, steps, success = 0.0, 0, False
    initial_probe, max_e_axial_mm = False, 0.0
    ever_contact, missed_or_slip, lateral_steer, last_pull_mm = (
        False,
        False,
        False,
        0.0,
    )

    while True:
        batch = obs_to_batch(obs, dev)
        if use_q_guided:
            q_kwargs: dict[str, Any] = {
                "candidate_actions": cands,
                "n_random": n_random,
                "noise_std": noise_std,
            }
            if generator is not None:
                q_kwargs["generator"] = generator
            act_t = policy.select_action_q_guided(batch, **q_kwargs)
        else:
            act_t, _ = policy.sample_action(
                encode_obs(policy, batch), deterministic=True
            )
        act_np = act_t[0].detach().cpu().numpy().astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(act_np)
        ep_return += float(reward)
        success = bool(info.get("success", False))

        if task == "peg":
            if (
                steps in (0, 1)
                and math.hypot(float(act_np[1]), float(act_np[2])) > 0.25
            ):
                initial_probe = True
            max_e_axial_mm = max(max_e_axial_mm, float(info.get("e_axial_mm", 0.0)))
        else:
            last_pull_mm = _extract_pull_mm(info)
            bilateral = bool(info.get("bilateral_handle_contact", False))
            is_pull = float(act_np[2]) < -0.15 and float(act_np[3]) > 0.0
            if is_pull and max(abs(float(act_np[0])), abs(float(act_np[1]))) > 0.25:
                lateral_steer = True
            closing_miss = (
                float(act_np[3]) > 0.2
                and not bilateral
                and (is_pull or float(info.get("grip_width_mm", 85.0)) < 25.0)
            )
            if closing_miss or (ever_contact and not bilateral and not success):
                missed_or_slip = True
            if bilateral:
                ever_contact = True

        steps += 1
        if terminated or truncated:
            break

    ep_rec: dict[str, Any] = {
        "seed": int(seed),
        "success": success,
        "steps": steps,
        "return": round(ep_return, 4),
    }
    if task == "peg":
        ep_rec.update(
            {
                "initial_probe": initial_probe,
                "blocked": max_e_axial_mm > 2.5,
                "max_e_axial_mm": round(max_e_axial_mm, 3),
            }
        )
    else:
        ep_rec.update(
            {
                "pull_mm": round(last_pull_mm, 2),
                "missed_or_slip": missed_or_slip,
                "lateral_steer": lateral_steer,
            }
        )
    return ep_rec


@torch.no_grad()
def evaluate_policy(
    env: Any,
    task: str,
    policy: ContactActivePolicy,
    device: torch.device | str,
    *,
    seeds: list[int],
    use_q_guided: bool = False,
    n_random: int = 0,
    noise_std: float = 0.25,
    hidden_offset_range_mm: tuple[float, float] = (4.0, 4.0),
    dz_offset_range_mm: tuple[float, float] = (0.0, 0.0),
    sign_mode: str = "alternate",
    randomize_physics: bool | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Run deterministic closed-loop evaluation and active-probe diagnostics."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    dev = torch.device(device)
    was_training = policy.training
    policy.eval()
    cands = (
        torch.as_tensor(env.candidate_branch_actions(), dtype=torch.float32, device=dev)
        if use_q_guided
        else None
    )

    episodes: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            obs, _ = reset_env(
                env,
                task,
                int(seed),
                hidden_offset_range_mm=hidden_offset_range_mm,
                dz_offset_range_mm=dz_offset_range_mm,
                randomize_physics=randomize_physics,
                sign_mode=sign_mode,
            )
            episodes.append(
                _rollout_eval_episode(
                    env,
                    task,
                    policy,
                    dev,
                    obs,
                    int(seed),
                    use_q_guided=use_q_guided,
                    cands=cands,
                    n_random=n_random,
                    noise_std=noise_std,
                    generator=generator,
                )
            )
    finally:
        if was_training:
            policy.train()

    return _summarize_episodes(task, episodes, use_q_guided)


@torch.no_grad()
def evaluate_both_modes(
    env: Any,
    task: str,
    policy: ContactActivePolicy,
    device: torch.device | str,
    seeds: list[int],
    *,
    randomize_physics: bool | None = False,
    n_random: int = 0,
    noise_std: float = 0.25,
    hidden_offset_range_mm: tuple[float, float] = (4.0, 4.0),
    dz_offset_range_mm: tuple[float, float] = (0.0, 0.0),
    sign_mode: str = "alternate",
    generator: torch.Generator | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate actor-only and Q-guided modes from identical cloned seed states."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    dev = torch.device(device)
    was_training = policy.training
    policy.eval()
    cands = torch.as_tensor(
        env.candidate_branch_actions(), dtype=torch.float32, device=dev
    )

    actor_eps: list[dict[str, Any]] = []
    q_eps: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            obs_init, _ = reset_env(
                env,
                task,
                int(seed),
                hidden_offset_range_mm=hidden_offset_range_mm,
                dz_offset_range_mm=dz_offset_range_mm,
                randomize_physics=randomize_physics,
                sign_mode=sign_mode,
            )
            snap = env.clone_state()
            actor_eps.append(
                _rollout_eval_episode(
                    env,
                    task,
                    policy,
                    dev,
                    obs_init,
                    int(seed),
                    use_q_guided=False,
                    cands=None,
                    n_random=0,
                    noise_std=noise_std,
                    generator=None,
                )
            )
            obs_q = env.restore_state(snap)
            q_eps.append(
                _rollout_eval_episode(
                    env,
                    task,
                    policy,
                    dev,
                    obs_q,
                    int(seed),
                    use_q_guided=True,
                    cands=cands,
                    n_random=n_random,
                    noise_std=noise_std,
                    generator=generator,
                )
            )
    finally:
        if was_training:
            policy.train()

    return (
        _summarize_episodes(task, actor_eps, False),
        _summarize_episodes(task, q_eps, True),
    )
