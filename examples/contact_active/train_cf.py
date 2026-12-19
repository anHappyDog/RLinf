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

"""Stage-2 Iterative State-Cloning Counterfactual Branching (`SC-CBQ`) trainer."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.contact_active import common  # noqa: E402
from rlinf.models.embodiment.contact_active_3d import (  # noqa: E402
    ContactActiveConfig,
    ContactActivePolicy,
)


@dataclass
class CFGroup:
    """Single-state transition group with 1..K counterfactual branches."""

    obs: dict[str, np.ndarray]
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: list[dict[str, np.ndarray]]
    terminated: np.ndarray
    gammas: np.ndarray
    mc_return: float | None = None


def _obs_residual_mm(obs: dict[str, np.ndarray]) -> float:
    hv = obs["hist_valid"]
    if not np.any(hv):
        return 0.0
    last_idx = int(np.nonzero(hv)[0][-1])
    return float(np.linalg.norm(obs["hist_feat"][last_idx, 6:9]) * 1000.0)


def _obs_last_rho(obs: dict[str, np.ndarray]) -> float:
    hv = obs["hist_valid"]
    if not np.any(hv):
        return 1.0
    last_idx = int(np.nonzero(hv)[0][-1])
    return float(obs["hist_feat"][last_idx, 12])


def _is_blocked(obs: dict[str, np.ndarray]) -> bool:
    return _obs_residual_mm(obs) > 2.0 and _obs_last_rho(obs) < 0.45


def _finalize_ep_mc(
    ep_trace: list[tuple[CFGroup | None, float, float]],
) -> None:
    g_ret = 0.0
    for grp, rew, gam in reversed(ep_trace):
        g_ret = rew + gam * g_ret
        if grp is not None:
            grp.mc_return = g_ret
    ep_trace.clear()


def _boltzmann_sample(scores: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    logits = (scores - float(np.max(scores))) / max(float(temp), 1e-6)
    probs = np.exp(np.clip(logits, -30.0, 0.0))
    return int(rng.choice(len(scores), p=probs / float(np.sum(probs))))


class CFTrainer:
    """Iterative state-cloning counterfactual branching trainer (SC-CBQ)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        common.set_seed(args.seed)
        self.rng = np.random.default_rng(args.seed)
        self.device = torch.device(
            args.device
            if (args.device != "cuda" or torch.cuda.is_available())
            else "cpu"
        )
        self.act_dim = common.action_dim_for_task(args.task)
        self.policy = self._init_policy()
        self.target = copy.deepcopy(self.policy).to(self.device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.critic_params = [
            p
            for n, p in self.policy.named_parameters()
            if not n.startswith(("actor_head.", "actor_log_std", "value_head."))
        ]
        self.actor_params = [
            p
            for n, p in self.policy.named_parameters()
            if n.startswith(("actor_head.", "actor_log_std"))
        ]
        self.critic_opt = torch.optim.AdamW(
            self.critic_params, lr=args.lr, weight_decay=1e-4
        )
        self.actor_opt = torch.optim.AdamW(
            self.actor_params, lr=args.lr, weight_decay=1e-4
        )

        self.cf_groups: list[CFGroup] = []
        self.rollout_groups: list[CFGroup] = []
        self.num_branched = 0
        self.base_cands = np.zeros((0, self.act_dim), dtype=np.float32)
        self.base_cands_t = torch.zeros((0, self.act_dim), device=self.device)
        self.k_branches = 1

    def _init_policy(self) -> ContactActivePolicy:
        if self.args.init_ckpt is not None:
            policy, _ = common.load_checkpoint(self.args.init_ckpt, self.device)
            if not policy.cfg.use_history or policy.cfg.action_dim != self.act_dim:
                raise ValueError(
                    f"init_ckpt mismatch: use_history={policy.cfg.use_history}, "
                    f"action_dim={policy.cfg.action_dim} (expected True, {self.act_dim})"
                )
            return policy
        return ContactActivePolicy(
            ContactActiveConfig(action_dim=self.act_dim, use_history=True)
        ).to(self.device)

    @torch.no_grad()
    def _estimate_next_v(
        self, net: ContactActivePolicy, next_obs: list[dict[str, np.ndarray]]
    ) -> torch.Tensor:
        z_n = common.encode_obs(net, common.stack_obs(next_obs, self.device))
        a_act = net.actor_mean(z_n).unsqueeze(1)
        cands = self.base_cands_t.unsqueeze(0).expand(z_n.shape[0], -1, -1)
        q1, q2 = net.q_values(z_n, torch.cat([a_act, cands], dim=1))
        q_min = torch.minimum(q1, q2)
        if self.args.backup_mode == "actor":
            return q_min[:, 0]
        if self.args.backup_mode == "soft":
            beta = 0.35
            return (torch.softmax(q_min / beta, dim=-1) * q_min).sum(dim=-1)
        return q_min.max(dim=-1).values

    @torch.no_grad()
    def _branch_actions(self, obs: dict[str, np.ndarray], round_idx: int) -> np.ndarray:
        batch = common.obs_to_batch(obs, self.device)
        if round_idx >= 1 and self.rng.random() < 0.5:
            a0 = self.policy.select_action_q_guided(
                batch, candidate_actions=self.base_cands_t, n_random=0
            )[0]
        else:
            a0 = self.policy.actor_mean(common.encode_obs(self.policy, batch))[0]
        acts = np.vstack([a0.cpu().numpy()[None, :], self.base_cands]).astype(
            np.float32
        )
        if round_idx < 3:
            acts[0] += self.rng.normal(0.0, 0.08, size=self.act_dim).astype(np.float32)
            idx = int(self.rng.integers(1, len(acts)))
            acts[idx] += self.rng.normal(0.0, 0.08, size=self.act_dim).astype(
                np.float32
            )
        return np.clip(acts, -1.0, 1.0).astype(np.float32)

    def _pick_branch(
        self,
        round_idx: int,
        ep_step: int,
        rewards: np.ndarray,
        terminated: np.ndarray,
        gammas: np.ndarray,
        ep_ends: np.ndarray,
        next_obs: list[dict[str, np.ndarray]],
    ) -> int:
        k_n = len(rewards)
        if round_idx <= 1 and ep_step == 0:
            blocked = [
                k for k in range(k_n) if (not ep_ends[k]) and _is_blocked(next_obs[k])
            ]
            if blocked and self.rng.random() < 0.40:
                return int(self.rng.choice(blocked))
        if round_idx == 0:
            if ep_step <= 1 and self.rng.random() < 0.15:
                return int(self.rng.integers(0, k_n))
            return _boltzmann_sample(rewards, 0.20, self.rng)
        if ep_step <= 1 and self.rng.random() < 0.10:
            return int(self.rng.integers(0, k_n))
        v_n = self._estimate_next_v(self.policy, next_obs).cpu().numpy()
        scores = rewards + gammas * (1.0 - terminated.astype(np.float32)) * v_n
        return _boltzmann_sample(scores, 0.15, self.rng)

    @torch.no_grad()
    def _lookahead_action(
        self, obs: dict[str, np.ndarray], round_idx: int
    ) -> np.ndarray:
        if round_idx < 2 or self.rng.random() < 0.5:
            return self.base_cands[0].copy()
        batch = common.obs_to_batch(obs, self.device)
        return (
            self.policy.select_action_q_guided(
                batch, candidate_actions=self.base_cands_t, n_random=0
            )[0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def _sample_batch(self) -> list[CFGroup]:
        bsz = self.args.batch_size
        n_cf, n_ro = len(self.cf_groups), len(self.rollout_groups)
        if n_cf > 0 and n_ro > 0:
            k_cf = bsz // 2
            k_ro = bsz - k_cf
            idx_cf = self.rng.choice(n_cf, size=k_cf, replace=n_cf < k_cf)
            idx_ro = self.rng.choice(n_ro, size=k_ro, replace=n_ro < k_ro)
            return [self.cf_groups[int(i)] for i in idx_cf] + [
                self.rollout_groups[int(i)] for i in idx_ro
            ]
        pool = self.cf_groups if n_cf > 0 else self.rollout_groups
        idx = self.rng.choice(len(pool), size=bsz, replace=len(pool) < bsz)
        return [pool[int(i)] for i in idx]

    def _update_step(self) -> dict[str, float]:
        batch = self._sample_batch()
        bsz, k_max = len(batch), self.k_branches
        obs_b = common.stack_obs([g.obs for g in batch], self.device)

        acts_np = np.zeros((bsz, k_max, self.act_dim), dtype=np.float32)
        rews_np = np.zeros((bsz, k_max), dtype=np.float32)
        term_np = np.ones((bsz, k_max), dtype=bool)
        gam_np = np.full((bsz, k_max), self.args.gamma, dtype=np.float32)
        valid_np = np.zeros((bsz, k_max), dtype=bool)
        flat_obs: list[dict[str, np.ndarray]] = []
        flat_b: list[int] = []
        flat_k: list[int] = []
        for b, g in enumerate(batch):
            kn = len(g.next_obs)
            acts_np[b, :kn], rews_np[b, :kn], term_np[b, :kn], gam_np[b, :kn] = (
                g.actions,
                g.rewards,
                g.terminated,
                g.gammas,
            )
            valid_np[b, :kn] = True
            for k in range(kn):
                if not g.terminated[k]:
                    flat_obs.append(g.next_obs[k])
                    flat_b.append(b)
                    flat_k.append(k)

        actions_k = torch.from_numpy(acts_np).to(self.device)
        rewards_k = torch.from_numpy(rews_np).to(self.device)
        term_k = torch.from_numpy(term_np).to(self.device)
        gam_k = torch.from_numpy(gam_np).to(self.device)
        valid_k = torch.from_numpy(valid_np).to(self.device)

        with torch.no_grad():
            next_v = torch.zeros((bsz, k_max), dtype=torch.float32, device=self.device)
            if flat_obs:
                next_v[
                    torch.tensor(flat_b, dtype=torch.long, device=self.device),
                    torch.tensor(flat_k, dtype=torch.long, device=self.device),
                ] = self._estimate_next_v(self.target, flat_obs)
            targets_k = (rewards_k + gam_k * (~term_k).float() * next_v).clamp(
                -5.0, 15.0
            )
            if self.args.mc_blend > 0.0:
                mc_w = float(self.args.mc_blend)
                for b, g in enumerate(batch):
                    if len(g.next_obs) == 1 and g.mc_return is not None:
                        mc_val = float(np.clip(g.mc_return, -5.0, 15.0))
                        targets_k[b, 0] = (1.0 - mc_w) * targets_k[b, 0] + mc_w * mc_val

        z = common.encode_obs(self.policy, obs_b)
        cf_loss = self.policy.compute_counterfactual_loss(
            z, actions_k, targets_k, valid_k, contrast_weight=self.args.contrast_weight
        )
        self.critic_opt.zero_grad(set_to_none=True)
        cf_loss["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.critic_params, 1.0)
        self.critic_opt.step()

        with torch.no_grad():
            z_det = common.encode_obs(self.policy, obs_b)
        vf = valid_k.float()
        v_cnt = vf.sum(-1, keepdim=True).clamp_min(1.0)
        y_mean = (targets_k * vf).sum(-1, keepdim=True) / v_cnt
        y_var = (((targets_k - y_mean).pow(2)) * vf).sum(-1, keepdim=True) / v_cnt
        y_std = y_var.sqrt().clamp_min(0.05)
        adv = ((targets_k - y_mean) / (y_std * self.args.awr_temp)).masked_fill(
            ~valid_k, -1e9
        )
        w = torch.softmax(adv, dim=-1) * vf
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)

        act_mean = self.policy.actor_mean(z_det)
        mse_k = (act_mean.unsqueeze(1) - actions_k).pow(2).mean(dim=-1)
        multi = (valid_k.sum(dim=-1) >= 2).float()
        awr_loss = ((w * mse_k).sum(dim=-1) * multi).sum() / multi.sum().clamp_min(1.0)

        self.actor_opt.zero_grad(set_to_none=True)
        awr_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, 1.0)
        self.actor_opt.step()

        with torch.no_grad():
            for p, tp in zip(
                self.policy.parameters(), self.target.parameters(), strict=True
            ):
                tp.data.lerp_(p.data, self.args.tau)

        return {
            "td_loss": float(cf_loss["td_loss"].item()),
            "contrast_loss": float(cf_loss["contrast_loss"].item()),
            "awr_loss": float(awr_loss.item()),
            "q_max_loss": 0.0,
            "q_mean": float(cf_loss["q_mean"].item()),
        }

    def run(self) -> None:
        args = self.args
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        curve_path = out_dir / "curve.jsonl"
        if curve_path.exists():
            curve_path.unlink()

        milestones = sorted(
            {max(1, int(round(args.budget_steps * f))) for f in (0.25, 0.50, 0.75, 1.0)}
        )
        if milestones[-1] != args.budget_steps:
            milestones.append(args.budget_steps)
        eval_seeds = list(range(1000, 1000 + args.eval_episodes))

        env = common.make_env(args.task, randomize_physics=True)
        curve_rows: list[dict[str, Any]] = []
        best_key, best_ms = (-1.0, -1e9), {}
        last_actor, last_q = {}, {}
        t0 = time.time()
        try:
            self.base_cands = env.candidate_branch_actions().astype(np.float32)
            self.k_branches = len(self.base_cands) + 1
            self.base_cands_t = torch.as_tensor(
                self.base_cands, dtype=torch.float32, device=self.device
            )
            env_steps, round_idx, ms_idx, ep_idx, ep_fin = 0, 0, 0, 0, 0
            ep_done, ep_step, ep_branches = True, 0, 0
            ep_trace: list[tuple[CFGroup | None, float, float]] = []
            obs: dict[str, np.ndarray] = {}

            while env_steps < args.budget_steps:
                next_ms = milestones[ms_idx]
                round_tgt = min(
                    env_steps + args.round_steps, next_ms, args.budget_steps
                )
                self.policy.eval()

                while env_steps < round_tgt:
                    if ep_done:
                        ep_trace.clear()
                        obs, _ = common.reset_env(
                            env,
                            args.task,
                            30000 + args.seed * 100000 + ep_idx,
                            randomize_physics=True,
                        )
                        ep_idx, ep_step, ep_branches, ep_done = (
                            ep_idx + 1,
                            0,
                            0,
                            False,
                        )

                    rem = round_tgt - env_steps
                    under_cap = (
                        args.max_branches_per_ep <= 0
                        or ep_branches < args.max_branches_per_ep
                    )
                    want_branch = under_cap and (
                        ep_step == 0
                        or _is_blocked(obs)
                        or self.rng.random() < args.branch_prob
                    )
                    if rem >= self.k_branches and want_branch:
                        snap = env.clone_state()
                        acts_k = self._branch_actions(obs, round_idx)
                        use_lookahead = args.branch_horizon >= 2 and _is_blocked(obs)
                        post_snaps: list[dict[str, Any] | None] = [
                            None
                        ] * self.k_branches
                        step2_groups: list[CFGroup | None] = [None] * self.k_branches
                        step1_rews = np.zeros(self.k_branches, dtype=np.float32)
                        n_obs_k = []
                        rews_k = np.zeros(self.k_branches, dtype=np.float32)
                        term_k = np.zeros(self.k_branches, dtype=bool)
                        gam_k = np.full(self.k_branches, args.gamma, dtype=np.float32)
                        ep_ends_k = np.zeros(self.k_branches, dtype=bool)
                        steps_k = np.ones(self.k_branches, dtype=np.int32)
                        for k in range(self.k_branches):
                            env.restore_state(snap)
                            no, rw, tm, tr, _ = env.step(acts_k[k])
                            env_steps += 1
                            dk = bool(tm or tr)
                            step1_rews[k] = float(rw)
                            rem_after = round_tgt - env_steps
                            need_for_rest = self.k_branches - 1 - k
                            if (
                                use_lookahead
                                and (not dk)
                                and float(rw) <= 0.0
                                and rem_after > need_for_rest
                            ):
                                u2 = self._lookahead_action(no, round_idx)
                                no2, rw2, tm2, tr2, _ = env.step(u2)
                                env_steps += 1
                                dk2 = bool(tm2 or tr2)
                                t2 = dk2 if args.done_on_trunc else bool(tm2)
                                step2_groups[k] = CFGroup(
                                    no,
                                    u2[None, :],
                                    np.array([float(rw2)], dtype=np.float32),
                                    [no2],
                                    np.array([t2], dtype=bool),
                                    np.array([args.gamma], dtype=np.float32),
                                )
                                n_obs_k.append(no2)
                                rews_k[k] = float(rw) + args.gamma * float(rw2)
                                term_k[k] = t2
                                gam_k[k] = args.gamma * args.gamma
                                ep_ends_k[k] = dk2
                                steps_k[k] = 2
                                if not dk2:
                                    post_snaps[k] = env.clone_state()
                            else:
                                n_obs_k.append(no)
                                rews_k[k] = float(rw)
                                term_k[k] = dk if args.done_on_trunc else bool(tm)
                                ep_ends_k[k] = dk
                                if not dk:
                                    post_snaps[k] = env.clone_state()
                        self.cf_groups.append(
                            CFGroup(obs, acts_k, rews_k, n_obs_k, term_k, gam_k)
                        )
                        self.num_branched += 1
                        ep_branches += 1
                        ks = self._pick_branch(
                            round_idx,
                            ep_step,
                            rews_k,
                            term_k,
                            gam_k,
                            ep_ends_k,
                            n_obs_k,
                        )
                        if step2_groups[ks] is not None:
                            s2g = step2_groups[ks]
                            self.rollout_groups.append(s2g)
                            ep_trace.append((None, float(step1_rews[ks]), args.gamma))
                            ep_trace.append((s2g, float(s2g.rewards[0]), args.gamma))
                        else:
                            ep_trace.append((None, float(rews_k[ks]), float(gam_k[ks])))
                        if ep_ends_k[ks]:
                            _finalize_ep_mc(ep_trace)
                            ep_done, ep_fin = True, ep_fin + 1
                        else:
                            assert post_snaps[ks] is not None
                            obs = env.restore_state(post_snaps[ks])
                            ep_step += int(steps_k[ks])
                    else:
                        noise = 0.12 - 0.08 * (
                            env_steps / float(max(1, args.budget_steps))
                        )
                        with torch.no_grad():
                            batch = common.obs_to_batch(obs, self.device)
                            if round_idx >= 1:
                                a_m = (
                                    self.policy.select_action_q_guided(
                                        batch,
                                        candidate_actions=self.base_cands_t,
                                        n_random=0,
                                    )[0]
                                    .cpu()
                                    .numpy()
                                )
                            elif self.rng.random() < 0.7:
                                a_m = self.base_cands[0]
                            else:
                                a_m = self.base_cands[
                                    int(self.rng.integers(0, len(self.base_cands)))
                                ]
                        act = np.clip(
                            a_m + self.rng.normal(0.0, noise, size=self.act_dim),
                            -1.0,
                            1.0,
                        ).astype(np.float32)
                        no, rw, tm, tr, _ = env.step(act)
                        env_steps += 1
                        dk = bool(tm or tr)
                        t_flag = dk if args.done_on_trunc else bool(tm)
                        ro_grp = CFGroup(
                            obs,
                            act[None, :],
                            np.array([float(rw)], dtype=np.float32),
                            [no],
                            np.array([t_flag], dtype=bool),
                            np.array([args.gamma], dtype=np.float32),
                        )
                        self.rollout_groups.append(ro_grp)
                        ep_trace.append((ro_grp, float(rw), args.gamma))
                        if dk:
                            _finalize_ep_mc(ep_trace)
                            ep_done, ep_fin = True, ep_fin + 1
                        else:
                            obs, ep_step = no, ep_step + 1

                self.policy.train()
                acc = dict.fromkeys(
                    ("td_loss", "contrast_loss", "awr_loss", "q_max_loss", "q_mean"),
                    0.0,
                )
                if self.cf_groups or self.rollout_groups:
                    for _ in range(args.grad_steps_per_round):
                        for k, v in self._update_step().items():
                            acc[k] += v
                    acc = {
                        k: round(v / max(1, args.grad_steps_per_round), 5)
                        for k, v in acc.items()
                    }
                round_idx += 1

                if env_steps >= next_ms:
                    last_actor = common.evaluate_policy(
                        env,
                        args.task,
                        self.policy,
                        self.device,
                        seeds=eval_seeds,
                        use_q_guided=False,
                        randomize_physics=False,
                    )
                    last_q = common.evaluate_policy(
                        env,
                        args.task,
                        self.policy,
                        self.device,
                        seeds=eval_seeds,
                        use_q_guided=True,
                        randomize_physics=False,
                    )
                    ep_done = True
                    row = {
                        "env_steps": env_steps,
                        "budget_frac": round(env_steps / float(args.budget_steps), 4),
                        "round": round_idx,
                        "episodes_finished": ep_fin,
                        "buffer_groups": len(self.cf_groups) + len(self.rollout_groups),
                        "branch_groups": self.num_branched,
                        "train_stats": acc,
                        "eval_actor": {
                            k: v for k, v in last_actor.items() if k != "episodes"
                        },
                        "eval_q_guided": {
                            k: v for k, v in last_q.items() if k != "episodes"
                        },
                        "elapsed_sec": round(time.time() - t0, 2),
                    }
                    common.append_jsonl(curve_path, row)
                    curve_rows.append(row)
                    meta = {
                        "method": "sc_cbq",
                        "task": args.task,
                        "seed": args.seed,
                        "env_steps": env_steps,
                        "budget_steps": args.budget_steps,
                        "eval_actor_sr": last_actor["success_rate"],
                        "eval_q_sr": last_q["success_rate"],
                    }
                    common.save_checkpoint(out_dir / "checkpoint.pt", self.policy, meta)
                    key = (
                        max(last_actor["success_rate"], last_q["success_rate"]),
                        float(last_q["mean_return"]),
                    )
                    if key >= best_key:
                        best_key, best_ms = key, row
                        common.save_checkpoint(
                            out_dir / "best_checkpoint.pt", self.policy, meta
                        )
                    print(
                        f"[SC-CBQ {args.task}] steps={env_steps}/{args.budget_steps} "
                        f"actor_sr={last_actor['success_rate']:.3f} q_sr={last_q['success_rate']:.3f} "
                        f"td={acc['td_loss']:.4f} ctr={acc['contrast_loss']:.4f} awr={acc['awr_loss']:.4f}",
                        flush=True,
                    )
                    ms_idx += 1

            common.write_json(
                out_dir / "metrics.json",
                {
                    "method": "sc_cbq",
                    "task": args.task,
                    "seed": args.seed,
                    "budget_steps": args.budget_steps,
                    "env_steps_used": env_steps,
                    "rounds": round_idx,
                    "buffer_groups": len(self.cf_groups) + len(self.rollout_groups),
                    "branch_groups": self.num_branched,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "args": {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in vars(args).items()
                    },
                    "best_milestone": best_ms,
                    "final_eval_actor": last_actor,
                    "final_eval_q_guided": last_q,
                    "curve": curve_rows,
                },
            )
        finally:
            env.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SC-CBQ counterfactual policy.")
    p.add_argument("--task", choices=("peg", "drawer_mujoco"), default="peg")
    p.add_argument("--budget-steps", type=int, default=10000)
    p.add_argument("--round-steps", type=int, default=1000)
    p.add_argument("--grad-steps-per-round", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--contrast-weight", type=float, default=2.0)
    p.add_argument("--awr-temp", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--branch-prob", type=float, default=0.5)
    p.add_argument("--max-branches-per-ep", type=int, default=0)
    p.add_argument("--branch-horizon", type=int, default=1)
    p.add_argument("--backup-mode", choices=("max", "soft", "actor"), default="max")
    p.add_argument("--done-on-trunc", action="store_true")
    p.add_argument("--mc-blend", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    CFTrainer(_parse_args()).run()


if __name__ == "__main__":
    main()
