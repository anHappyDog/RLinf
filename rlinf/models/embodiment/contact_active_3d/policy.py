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

"""Unified 3D foveated + contact-history actor, value, and counterfactual Q policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Normal

from .history import HIST_FEAT_DIM


@dataclass
class ContactActiveConfig:
    """Architecture and distribution hyperparameters for ContactActivePolicy."""

    point_dim: int = 8
    hist_dim: int = HIST_FEAT_DIM
    hist_len: int = 6
    proprio_dim: int = 4
    action_dim: int = 3
    hidden_dim: int = 192
    num_heads: int = 4
    num_layers: int = 3
    num_geom_queries: int = 4
    use_history: bool = True
    log_std_min: float = -4.0
    log_std_max: float = 0.5


def _block(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(_block(in_dim, hidden_dim), nn.Linear(hidden_dim, out_dim))


def _safe_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = mask.to(dtype=torch.bool)
    has_any = valid.any(dim=-1)
    safe = valid.clone()
    safe[:, 0] = safe[:, 0] | (~has_any)
    return valid, has_any, safe


class ContactActivePolicy(nn.Module):
    """Unified backbone supporting BC, history-conditioned BC, PPO, and counterfactual Q."""

    def __init__(self, cfg: ContactActiveConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else ContactActiveConfig()
        d, q, act_dim = (
            self.cfg.hidden_dim,
            self.cfg.num_geom_queries,
            self.cfg.action_dim,
        )

        # 3D geometry encoder: PointMLP + learned-query masked cross-attention.
        self.point_mlp = nn.Sequential(_block(self.cfg.point_dim, d), _block(d, d))
        self.geom_queries = nn.Parameter(torch.randn(1, q, d) * 0.02)
        self.geom_q_norm = nn.LayerNorm(d)
        self.geom_kv_norm = nn.LayerNorm(d)
        self.geom_attn = nn.MultiheadAttention(d, self.cfg.num_heads, batch_first=True)
        self.geom_ffn = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d)
        )
        self.geom_out = nn.Sequential(nn.Linear(q * d, d), nn.LayerNorm(d))

        # Interaction history encoder (unused when cfg.use_history is False).
        if self.cfg.use_history:
            self.hist_in = _block(self.cfg.hist_dim, d)
            self.hist_pos_emb = nn.Parameter(
                torch.randn(1, self.cfg.hist_len, d) * 0.02
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=self.cfg.num_heads,
                dim_feedforward=d * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.hist_encoder = nn.TransformerEncoder(
                enc_layer, num_layers=self.cfg.num_layers, enable_nested_tensor=False
            )
            self.hist_pool_score = nn.Linear(d, 1)
            self.hist_out_norm = nn.LayerNorm(d)

        # Proprioception encoder and cross-modal fusion.
        self.proprio_mlp = _block(self.cfg.proprio_dim, d)
        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * d),
            nn.Linear(3 * d, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Policy, state-value, and twin counterfactual Q heads.
        self.actor_head = _mlp(d, d, act_dim)
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), -1.0))
        self.value_head = _mlp(d, d, 1)
        self.q1_head = _mlp(d + act_dim, d, 1)
        self.q2_head = _mlp(d + act_dim, d, 1)

    def _encode_geom(
        self, pts_ee: torch.Tensor, pts_valid: torch.Tensor
    ) -> torch.Tensor:
        valid, has_pts, safe_valid = _safe_mask(pts_valid)
        v_f = valid.unsqueeze(-1).to(pts_ee.dtype)
        kv = self.geom_kv_norm(self.point_mlp(pts_ee * v_f) * v_f)
        queries = self.geom_queries.expand(pts_ee.shape[0], -1, -1)
        attn_out, _ = self.geom_attn(
            self.geom_q_norm(queries),
            kv,
            kv,
            key_padding_mask=~safe_valid,
            need_weights=False,
        )
        tokens = queries + attn_out
        tokens = tokens + self.geom_ffn(tokens)
        z_geom = self.geom_out(tokens.reshape(pts_ee.shape[0], -1))
        return z_geom * has_pts.unsqueeze(-1).to(z_geom.dtype)

    def _encode_hist(
        self, hist_feat: torch.Tensor | None, hist_valid: torch.Tensor | None
    ) -> torch.Tensor:
        if hist_feat is None or hist_valid is None:
            raise ValueError(
                "hist_feat and hist_valid are required when use_history=True"
            )
        valid, has_hist, safe_valid = _safe_mask(hist_valid)
        v_f = valid.unsqueeze(-1).to(hist_feat.dtype)
        h = (
            self.hist_in(hist_feat * v_f)
            + self.hist_pos_emb[:, : hist_feat.shape[1], :]
        )
        h = self.hist_encoder(h, src_key_padding_mask=~safe_valid)
        scores = self.hist_pool_score(h).squeeze(-1).masked_fill(~safe_valid, -1e9)
        z_hist = self.hist_out_norm(
            (h * torch.softmax(scores, dim=-1).unsqueeze(-1)).sum(dim=1)
        )
        return z_hist * has_hist.unsqueeze(-1).to(z_hist.dtype)

    def encode(
        self,
        pts_ee: torch.Tensor,
        pts_valid: torch.Tensor,
        hist_feat: torch.Tensor | None,
        hist_valid: torch.Tensor | None,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse EE-local 3D geometry, optional interaction history, and proprioception."""
        z_geom = self._encode_geom(pts_ee, pts_valid)
        if self.cfg.use_history:
            z_hist = self._encode_hist(hist_feat, hist_valid)
        else:
            z_hist = torch.zeros_like(z_geom)
        z_prop = self.proprio_mlp(proprio)
        return self.fusion(torch.cat([z_geom, z_hist, z_prop], dim=-1))

    def actor_mean(self, z: torch.Tensor) -> torch.Tensor:
        """Compute tanh-bounded action mean in `[-1, 1]`."""
        return torch.tanh(self.actor_head(z))

    def dist(self, z: torch.Tensor) -> Normal:
        """Construct diagonal Gaussian action distribution from latent state `z`."""
        mean = self.actor_mean(z)
        log_std = self.actor_log_std.clamp(self.cfg.log_std_min, self.cfg.log_std_max)
        return Normal(mean, log_std.exp().expand_as(mean))

    def sample_action(
        self, z: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (or take mean) bounded action and return `(action, log_prob)`."""
        distribution = self.dist(z)
        raw = distribution.mean if deterministic else distribution.rsample()
        action = raw.clamp(-1.0, 1.0)
        log_prob = distribution.log_prob(action).sum(dim=-1)
        return action, log_prob

    def value(self, z: torch.Tensor) -> torch.Tensor:
        """Predict scalar state value `[B]`."""
        return self.value_head(z).squeeze(-1)

    def evaluate_actions(
        self, z: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate `(log_prob, entropy, value)` for PPO and BC updates."""
        distribution = self.dist(z)
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy, self.value(z)

    def q_values(
        self, z: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate twin Q-values for `[B, A]` or `[B, K, A]` action tensors."""
        if action.ndim == 2:
            za = torch.cat([z, action], dim=-1)
        elif action.ndim == 3:
            z_exp = z.unsqueeze(1).expand(-1, action.shape[1], -1)
            za = torch.cat([z_exp, action], dim=-1)
        else:
            raise ValueError(f"Expected action with 2 or 3 dims, got {action.ndim}")
        return self.q1_head(za).squeeze(-1), self.q2_head(za).squeeze(-1)

    def compute_counterfactual_loss(
        self,
        z: torch.Tensor,
        actions_k: torch.Tensor,
        targets_k: torch.Tensor,
        branch_valid_k: torch.Tensor,
        *,
        contrast_weight: float = 2.0,
    ) -> dict[str, torch.Tensor]:
        """Compute anchor TD MSE plus pairwise counterfactual contrast loss."""
        q1, q2 = self.q_values(z, actions_k)
        valid = branch_valid_k.to(dtype=q1.dtype)
        td_elem = 0.5 * ((q1 - targets_k).pow(2) + (q2 - targets_k).pow(2)) * valid
        group_cnt = valid.sum(dim=1)
        group_valid = (group_cnt > 0.0).to(dtype=q1.dtype)
        group_td = td_elem.sum(dim=1) / group_cnt.clamp_min(1.0)
        td_loss = (group_td * group_valid).sum() / group_valid.sum().clamp_min(1.0)

        k = actions_k.shape[1]
        dq1 = q1.unsqueeze(2) - q1.unsqueeze(1)
        dq2 = q2.unsqueeze(2) - q2.unsqueeze(1)
        dy = targets_k.unsqueeze(2) - targets_k.unsqueeze(1)
        upper = torch.triu(
            torch.ones((k, k), device=z.device, dtype=q1.dtype), diagonal=1
        ).unsqueeze(0)
        pair_mask = valid.unsqueeze(2) * valid.unsqueeze(1) * upper
        denom_pair = pair_mask.sum().clamp_min(1.0)
        contrast_loss = (
            0.5
            * (((dq1 - dy).pow(2) + (dq2 - dy).pow(2)) * pair_mask).sum()
            / denom_pair
        )

        loss = td_loss + contrast_weight * contrast_loss
        q_mean = (0.5 * (q1 + q2) * valid).sum() / valid.sum().clamp_min(1.0)
        return {
            "loss": loss,
            "td_loss": td_loss,
            "contrast_loss": contrast_loss,
            "q_mean": q_mean,
        }

    @torch.no_grad()
    def select_action_q_guided(
        self,
        obs_tensors: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        candidate_actions: torch.Tensor | None = None,
        n_random: int = 32,
        noise_std: float = 0.25,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select test-time action maximizing `min(Q1, Q2)` over candidate proposals."""
        if isinstance(obs_tensors, dict):
            z = self.encode(
                obs_tensors["pts_ee"],
                obs_tensors["pts_valid"],
                obs_tensors.get("hist_feat"),
                obs_tensors.get("hist_valid"),
                obs_tensors["proprio"],
            )
        else:
            pts_ee, pts_valid, hist_feat, hist_valid, proprio = obs_tensors
            z = self.encode(pts_ee, pts_valid, hist_feat, hist_valid, proprio)

        mean_action = self.actor_mean(z)
        if candidate_actions is None and n_random <= 0:
            return mean_action

        bsz, act_dim = mean_action.shape
        proposals = [mean_action.unsqueeze(1)]

        if candidate_actions is not None:
            cand = candidate_actions.to(device=z.device, dtype=z.dtype)
            if cand.ndim == 2:
                cand = cand.unsqueeze(0).expand(bsz, -1, -1)
            proposals.append(cand.clamp(-1.0, 1.0))

        if n_random > 0:
            n_dir = 2 * act_dim if n_random >= 2 * act_dim else 0
            if n_dir > 0:
                eye = torch.eye(act_dim, device=z.device, dtype=z.dtype) * noise_std
                dirs = torch.cat([eye, -eye], dim=0).unsqueeze(0)
                proposals.append((mean_action.unsqueeze(1) + dirs).clamp(-1.0, 1.0))
            n_gauss = n_random - n_dir
            if n_gauss > 0:
                noise = (
                    torch.randn(
                        (bsz, n_gauss, act_dim),
                        device=z.device,
                        dtype=z.dtype,
                        generator=generator,
                    )
                    * noise_std
                )
                proposals.append((mean_action.unsqueeze(1) + noise).clamp(-1.0, 1.0))

        all_candidates = torch.cat(proposals, dim=1)
        q1, q2 = self.q_values(z, all_candidates)
        best_idx = torch.minimum(q1, q2).argmax(dim=-1)
        batch_idx = torch.arange(bsz, device=z.device)
        return all_candidates[batch_idx, best_idx]
