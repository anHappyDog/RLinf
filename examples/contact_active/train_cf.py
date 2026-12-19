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
import contextlib
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.contact_active import common  # noqa: E402
from examples.contact_active.replay import TensorReplayBuffer  # noqa: E402
from rlinf.models.embodiment.contact_active_3d import (  # noqa: E402
    ContactActiveConfig,
    ContactActivePolicy,
)


def _finalize_ep_mc(
    replay: TensorReplayBuffer,
    ep_trace: list[tuple[int | None, float, float]],
    init_g: float = 0.0,
) -> None:
    g_ret = float(init_g)
    for ro_idx, rew, gam in reversed(ep_trace):
        g_ret = rew + gam * g_ret
        if ro_idx is not None:
            replay.set_rollout_mc(ro_idx, g_ret)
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
        self.use_bf16 = (
            bool(args.bf16)
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.pts_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.torch_rng = torch.Generator(device=self.device).manual_seed(args.seed)

        self.act_dim = common.action_dim_for_task(args.task)
        self.policy = self._init_policy()
        self.target = copy.deepcopy(self.policy).to(self.device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self._policy_params = list(self.policy.parameters())
        self._target_params = list(self.target.parameters())

        self.critic_params = [
            p
            for n, p in self.policy.named_parameters()
            if not n.startswith(("actor_head.", "actor_log_std", "value_head."))
        ]
        self.actor_params = [
            p for n, p in self.policy.named_parameters() if n.startswith("actor_head.")
        ]
        use_fused = self.device.type == "cuda"
        self.critic_opt = torch.optim.AdamW(
            self.critic_params, lr=args.lr, weight_decay=1e-4, fused=use_fused
        )
        self.actor_opt = torch.optim.AdamW(
            self.actor_params, lr=args.lr, weight_decay=1e-4, fused=use_fused
        )

        self.replay: TensorReplayBuffer | None = None
        self.num_branched = 0
        self.base_cands = np.zeros((0, self.act_dim), dtype=np.float32)
        self.base_cands_t = torch.zeros((0, self.act_dim), device=self.device)
        self.k_branches = 1

    def _autocast(self) -> Any:
        if self.use_bf16:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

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

    def _init_replay(self, base_cands: np.ndarray) -> None:
        self.base_cands = np.asarray(base_cands, dtype=np.float32)
        self.k_branches = len(self.base_cands) + 1
        self.base_cands_t = torch.as_tensor(
            self.base_cands, dtype=torch.float32, device=self.device
        )
        max_obs = max(40960, int(self.args.budget_steps * 2 + 2048))
        self.replay = TensorReplayBuffer(
            k_branches=self.k_branches,
            action_dim=self.act_dim,
            device=self.device,
            gamma=self.args.gamma,
            max_obs=max_obs,
        )

    @torch.no_grad()
    def _estimate_next_v_batch(
        self, net: ContactActivePolicy, obs_batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        with self._autocast():
            z_n = common.encode_obs(net, obs_batch)
        z_n = z_n.float()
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
    def _estimate_next_v_ids(
        self, net: ContactActivePolicy, obs_ids: list[int] | torch.Tensor
    ) -> torch.Tensor:
        assert self.replay is not None
        ids_t = (
            obs_ids
            if isinstance(obs_ids, torch.Tensor)
            else torch.as_tensor(obs_ids, dtype=torch.long, device=self.device)
        )
        obs_b = self.replay.gather_obs(ids_t, pts_dtype=self.pts_dtype)
        return self._estimate_next_v_batch(net, obs_b)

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
        blocked_k: np.ndarray,
        next_obs_ids: list[int],
    ) -> int:
        k_n = len(rewards)
        if ep_step == 0:
            blocked = [k for k in range(k_n) if (not ep_ends[k]) and blocked_k[k]]
            if self.rng.random() < self.args.policy_follow_prob:
                if (
                    round_idx <= 1
                    and (ep_ends[0] or not blocked_k[0])
                    and blocked
                    and self.rng.random() < 0.40
                ):
                    return int(self.rng.choice(blocked))
                return 0
            if round_idx <= 1 and blocked and self.rng.random() < 0.40:
                return int(self.rng.choice(blocked))

        if round_idx == 0:
            if ep_step <= 1 and self.rng.random() < 0.15:
                return int(self.rng.integers(0, k_n))
            return _boltzmann_sample(rewards, 0.20, self.rng)
        if ep_step <= 1 and self.rng.random() < 0.10:
            return int(self.rng.integers(0, k_n))
        v_n = self._estimate_next_v_ids(self.policy, next_obs_ids).cpu().numpy()
        scores = rewards + gammas * (1.0 - terminated.astype(np.float32)) * v_n
        return _boltzmann_sample(scores, 0.15, self.rng)

    @torch.no_grad()
    def _lookahead_action(
        self, env: Any, obs: dict[str, np.ndarray], round_idx: int
    ) -> np.ndarray:
        if round_idx == 0 or (round_idx == 1 and self.rng.random() < 0.5):
            return np.asarray(env.lookahead_action(), dtype=np.float32)
        batch = common.obs_to_batch(obs, self.device)
        return (
            self.policy.select_action_q_guided(
                batch, candidate_actions=self.base_cands_t, n_random=0
            )[0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def _update_step(self) -> dict[str, torch.Tensor]:
        assert self.replay is not None
        bsz, k_max = self.args.batch_size, self.k_branches
        k_cf, k_ro = self.replay.split_counts(bsz)
        batch = self.replay.sample_batch(bsz, self.torch_rng, pts_dtype=self.pts_dtype)

        actions_k = batch["actions"]
        rewards_k = batch["rewards"]
        term_k = batch["terminated"]
        gam_k = batch["gammas"]
        valid_k = batch["valid"]
        next_obs_ids = batch["next_obs_ids"]

        with torch.no_grad():
            next_v = torch.zeros((bsz, k_max), dtype=torch.float32, device=self.device)
            if k_cf > 0 and k_ro > 0:
                flat_ids = torch.cat(
                    [next_obs_ids[:k_cf].reshape(-1), next_obs_ids[k_cf:, 0]], dim=0
                )
                v_flat = self._estimate_next_v_ids(self.target, flat_ids)
                next_v[:k_cf] = v_flat[: k_cf * k_max].view(k_cf, k_max)
                next_v[k_cf:, 0] = v_flat[k_cf * k_max :]
            elif k_cf > 0:
                v_flat = self._estimate_next_v_ids(
                    self.target, next_obs_ids.reshape(-1)
                )
                next_v = v_flat.view(bsz, k_max)
            else:
                next_v[:, 0] = self._estimate_next_v_ids(
                    self.target, next_obs_ids[:, 0]
                )

            targets_k = (rewards_k + gam_k * (~term_k).float() * next_v).clamp(
                -5.0, 15.0
            )
            if self.args.mc_blend > 0.0:
                mc_w = float(self.args.mc_blend)
                mc_val = batch["mc_return"].clamp(-5.0, 15.0)
                targets_k[:, 0] = torch.where(
                    batch["has_mc"],
                    (1.0 - mc_w) * targets_k[:, 0] + mc_w * mc_val,
                    targets_k[:, 0],
                )

        with self._autocast():
            z = common.encode_obs(self.policy, batch)
        z_f = z.float()
        cf_loss = self.policy.compute_counterfactual_loss(
            z_f,
            actions_k,
            targets_k,
            valid_k,
            contrast_weight=self.args.contrast_weight,
        )
        self.critic_opt.zero_grad(set_to_none=True)
        cf_loss["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.critic_params, 1.0)
        self.critic_opt.step()

        z_det = z_f.detach()
        vf = valid_k.float()
        v_cnt = vf.sum(-1, keepdim=True).clamp_min(1.0)
        y_mean = (targets_k * vf).sum(-1, keepdim=True) / v_cnt
        y_max = targets_k.masked_fill(~valid_k, -1e9).max(dim=-1, keepdim=True).values
        y_var = (((targets_k - y_mean).pow(2)) * vf).sum(-1, keepdim=True) / v_cnt
        y_std = y_var.sqrt().clamp_min(0.10)
        adv_cf = ((targets_k - y_mean) / (y_std * self.args.awr_temp)).masked_fill(
            ~valid_k, -1e9
        )
        w_cf = torch.softmax(adv_cf, dim=-1) * vf
        w_cf = w_cf / w_cf.sum(-1, keepdim=True).clamp_min(1e-8)

        act_mean = self.policy.actor_mean(z_det)
        mse_k = (act_mean.unsqueeze(1) - actions_k).pow(2).mean(dim=-1)

        n_valid = valid_k.sum(dim=-1)
        cf_mask = (
            (n_valid >= 2) & ((y_max.squeeze(-1) - y_mean.squeeze(-1)) > 0.02)
        ).float()
        cf_awr = (w_cf * mse_k).sum(dim=-1) * cf_mask

        with torch.no_grad():
            qa1, qa2 = self.policy.q_values(z_det, act_mean.detach())
            v_actor_det = torch.minimum(qa1, qa2)
        adv_ro = targets_k[:, 0] - v_actor_det
        ro_mask = ((n_valid == 1) & (adv_ro > 0.05)).float()
        w_ro = torch.sigmoid(adv_ro / 0.25) * ro_mask
        ro_awr = w_ro * mse_k[:, 0]

        denom_awr = (cf_mask.sum() + w_ro.sum()).clamp_min(1.0)
        awr_loss = (cf_awr.sum() + ro_awr.sum()) / denom_awr

        self.actor_opt.zero_grad(set_to_none=True)
        awr_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, 1.0)
        self.actor_opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(
                self._target_params, self._policy_params, self.args.tau
            )

        return {
            "td_loss": cf_loss["td_loss"].detach(),
            "contrast_loss": cf_loss["contrast_loss"].detach(),
            "awr_loss": awr_loss.detach(),
            "q_mean": cf_loss["q_mean"].detach(),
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
        best_actor_key, best_q_key = (-1.0, -1e9), (-1.0, -1e9)
        last_actor, last_q = {}, {}
        t0 = time.time()
        try:
            self._init_replay(env.candidate_branch_actions())
            assert self.replay is not None

            env_steps, round_idx, ms_idx, ep_idx, ep_fin = 0, 0, 0, 0, 0
            ep_done, ep_step, ep_branches = True, 0, 0
            ep_trace: list[tuple[int | None, float, float]] = []
            obs: dict[str, np.ndarray] = {}
            cur_obs_id = -1

            while env_steps < args.budget_steps:
                next_ms = milestones[ms_idx]
                round_tgt = min(
                    env_steps + args.round_steps, next_ms, args.budget_steps
                )
                self.policy.eval()
                t_roll0 = time.monotonic()

                while env_steps < round_tgt:
                    if ep_done:
                        ep_trace.clear()
                        obs, _ = common.reset_env(
                            env,
                            args.task,
                            30000 + args.seed * 100000 + ep_idx,
                            randomize_physics=True,
                        )
                        cur_obs_id = self.replay.add_obs(obs)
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
                    cur_blocked = bool(env.is_blocked(obs))
                    want_branch = under_cap and (
                        ep_step == 0
                        or cur_blocked
                        or self.rng.random() < args.branch_prob
                    )
                    if rem >= self.k_branches and want_branch:
                        snap = env.clone_state()
                        acts_k = self._branch_actions(obs, round_idx)
                        use_lookahead = args.branch_horizon >= 2 and cur_blocked
                        post_snaps: list[dict[str, Any] | None] = [
                            None
                        ] * self.k_branches
                        step2_ro_ids: list[int | None] = [None] * self.k_branches
                        step2_rews = np.zeros(self.k_branches, dtype=np.float32)
                        step1_rews = np.zeros(self.k_branches, dtype=np.float32)
                        n_obs_ids: list[int] = []
                        rews_k = np.zeros(self.k_branches, dtype=np.float32)
                        term_k = np.zeros(self.k_branches, dtype=bool)
                        gam_k = np.full(self.k_branches, args.gamma, dtype=np.float32)
                        ep_ends_k = np.zeros(self.k_branches, dtype=bool)
                        blocked_k = np.zeros(self.k_branches, dtype=bool)
                        steps_k = np.ones(self.k_branches, dtype=np.int32)
                        for k in range(self.k_branches):
                            env.restore_state(snap)
                            no, rw, tm, tr, info = env.step(acts_k[k])
                            env_steps += 1
                            dk = bool(tm or tr)
                            step1_rews[k] = float(rw)
                            rem_after = round_tgt - env_steps
                            need_for_rest = self.k_branches - 1 - k
                            if (
                                use_lookahead
                                and (not dk)
                                and (not bool(info.get("made_progress", False)))
                                and rem_after > need_for_rest
                            ):
                                no_id = self.replay.add_obs(no)
                                u2 = self._lookahead_action(env, no, round_idx)
                                no2, rw2, tm2, tr2, _ = env.step(u2)
                                env_steps += 1
                                dk2 = bool(tm2 or tr2)
                                t2 = dk2 if args.done_on_trunc else bool(tm2)
                                no2_id = self.replay.add_obs(no2)
                                step2_ro_ids[k] = self.replay.add_rollout_group(
                                    no_id, u2, float(rw2), no2_id, t2, args.gamma
                                )
                                step2_rews[k] = float(rw2)
                                n_obs_ids.append(no2_id)
                                rews_k[k] = float(rw) + args.gamma * float(rw2)
                                term_k[k] = t2
                                gam_k[k] = args.gamma * args.gamma
                                ep_ends_k[k] = dk2
                                blocked_k[k] = (not dk2) and bool(env.is_blocked(no2))
                                steps_k[k] = 2
                                if not dk2:
                                    post_snaps[k] = env.clone_state()
                            else:
                                no_id = self.replay.add_obs(no)
                                n_obs_ids.append(no_id)
                                rews_k[k] = float(rw)
                                term_k[k] = dk if args.done_on_trunc else bool(tm)
                                ep_ends_k[k] = dk
                                blocked_k[k] = (not dk) and bool(env.is_blocked(no))
                                if not dk:
                                    post_snaps[k] = env.clone_state()

                        self.replay.add_cf_group(
                            cur_obs_id, acts_k, rews_k, n_obs_ids, term_k, gam_k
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
                            blocked_k,
                            n_obs_ids,
                        )
                        if step2_ro_ids[ks] is not None:
                            ep_trace.append((None, float(step1_rews[ks]), args.gamma))
                            ep_trace.append(
                                (step2_ro_ids[ks], float(step2_rews[ks]), args.gamma)
                            )
                        else:
                            ep_trace.append((None, float(rews_k[ks]), float(gam_k[ks])))
                        if ep_ends_k[ks]:
                            boot_v = 0.0
                            if (
                                (not args.done_on_trunc)
                                and (not term_k[ks])
                                and args.mc_blend > 0.0
                            ):
                                boot_v = float(
                                    self._estimate_next_v_ids(
                                        self.target, [n_obs_ids[ks]]
                                    )
                                    .clamp(-5.0, 15.0)
                                    .item()
                                )
                            _finalize_ep_mc(self.replay, ep_trace, init_g=boot_v)
                            ep_done, ep_fin = True, ep_fin + 1
                        else:
                            assert post_snaps[ks] is not None
                            obs = env.restore_state(post_snaps[ks])
                            cur_obs_id = n_obs_ids[ks]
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
                                a_m = np.asarray(
                                    env.lookahead_action(), dtype=np.float32
                                )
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
                        no_id = self.replay.add_obs(no)
                        ro_idx = self.replay.add_rollout_group(
                            cur_obs_id, act, float(rw), no_id, t_flag, args.gamma
                        )
                        ep_trace.append((ro_idx, float(rw), args.gamma))
                        if dk:
                            boot_v = 0.0
                            if (
                                (not args.done_on_trunc)
                                and tr
                                and (not tm)
                                and args.mc_blend > 0.0
                            ):
                                boot_v = float(
                                    self._estimate_next_v_ids(self.target, [no_id])
                                    .clamp(-5.0, 15.0)
                                    .item()
                                )
                            _finalize_ep_mc(self.replay, ep_trace, init_g=boot_v)
                            ep_done, ep_fin = True, ep_fin + 1
                        else:
                            obs, cur_obs_id, ep_step = no, no_id, ep_step + 1

                roll_s = time.monotonic() - t_roll0
                self.policy.train()
                t_upd0 = time.monotonic()
                acc = dict.fromkeys(
                    ("td_loss", "contrast_loss", "awr_loss", "q_max_loss", "q_mean"),
                    0.0,
                )
                if len(self.replay) > 0 and args.grad_steps_per_round > 0:
                    acc_t = {
                        k: torch.zeros((), device=self.device, dtype=torch.float32)
                        for k in ("td_loss", "contrast_loss", "awr_loss", "q_mean")
                    }
                    for _ in range(args.grad_steps_per_round):
                        stats = self._update_step()
                        for k in acc_t:
                            acc_t[k].add_(stats[k])
                    denom = float(args.grad_steps_per_round)
                    for k, v in acc_t.items():
                        acc[k] = round(float((v / denom).item()), 5)
                upd_s = time.monotonic() - t_upd0
                round_idx += 1

                print(
                    f"[SC-CBQ round={round_idx:02d} steps={env_steps}/{args.budget_steps} "
                    f"eps={ep_fin} cf={self.replay.num_cf} ro={self.replay.num_rollout} "
                    f"roll_s={roll_s:.1f} upd_s={upd_s:.1f} "
                    f"q_mean={acc['q_mean']:.3f} td={acc['td_loss']:.4f} "
                    f"ctr={acc['contrast_loss']:.4f} awr={acc['awr_loss']:.4f}]",
                    flush=True,
                )

                if env_steps >= next_ms:
                    last_actor, last_q = common.evaluate_both_modes(
                        env,
                        args.task,
                        self.policy,
                        self.device,
                        eval_seeds,
                        randomize_physics=False,
                    )
                    ep_done = True
                    row = {
                        "env_steps": env_steps,
                        "budget_frac": round(env_steps / float(args.budget_steps), 4),
                        "round": round_idx,
                        "episodes_finished": ep_fin,
                        "buffer_groups": len(self.replay),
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
                        "eval_actor_mean_return": last_actor["mean_return"],
                        "eval_q_sr": last_q["success_rate"],
                        "eval_q_mean_return": last_q["mean_return"],
                    }
                    common.save_checkpoint(out_dir / "checkpoint.pt", self.policy, meta)

                    actor_key = (
                        float(last_actor["success_rate"]),
                        float(last_actor["mean_return"]),
                    )
                    q_key = (
                        float(last_q["success_rate"]),
                        float(last_q["mean_return"]),
                    )
                    if actor_key >= best_actor_key:
                        best_actor_key = actor_key
                        common.save_checkpoint(
                            out_dir / "best_actor_checkpoint.pt", self.policy, meta
                        )
                    if q_key >= best_q_key:
                        best_q_key = q_key
                        common.save_checkpoint(
                            out_dir / "best_q_checkpoint.pt", self.policy, meta
                        )
                    overall_key = max(actor_key, q_key)
                    if overall_key >= best_key:
                        best_key, best_ms = overall_key, row
                        best_meta = {
                            **meta,
                            "best_mode": "actor" if actor_key >= q_key else "q_guided",
                        }
                        common.save_checkpoint(
                            out_dir / "best_checkpoint.pt", self.policy, best_meta
                        )

                    sign_str = ""
                    if args.task == "peg":
                        sign_str = (
                            f" actor(+/-)={last_actor['sign_pos_sr']:.2f}/"
                            f"{last_actor['sign_neg_sr']:.2f}"
                            f" q(+/-)={last_q['sign_pos_sr']:.2f}/"
                            f"{last_q['sign_neg_sr']:.2f}"
                        )
                    print(
                        f"[SC-CBQ {args.task}] steps={env_steps}/{args.budget_steps} "
                        f"actor_sr={last_actor['success_rate']:.3f} "
                        f"q_sr={last_q['success_rate']:.3f}{sign_str} "
                        f"td={acc['td_loss']:.4f} ctr={acc['contrast_loss']:.4f} "
                        f"awr={acc['awr_loss']:.4f}",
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
                    "buffer_groups": len(self.replay) if self.replay is not None else 0,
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
    p.add_argument("--policy-follow-prob", type=float, default=0.55)
    p.add_argument("--max-branches-per-ep", type=int, default=0)
    p.add_argument("--branch-horizon", type=int, default=1)
    p.add_argument("--backup-mode", choices=("max", "soft", "actor"), default="max")
    p.add_argument("--done-on-trunc", action="store_true")
    p.add_argument("--mc-blend", type=float, default=0.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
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
