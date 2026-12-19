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

"""Pre-allocated contiguous tensor replay buffer for SC-CBQ training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

_OBS_SPECS: tuple[tuple[str, torch.dtype, Any], ...] = (
    ("pts_ee", torch.float16, np.float16),
    ("pts_valid", torch.bool, bool),
    ("hist_feat", torch.float32, np.float32),
    ("hist_valid", torch.bool, bool),
    ("proprio", torch.float32, np.float32),
)
_RO_FIELDS = ("actions", "rewards", "terminated", "gammas")


def _t(val: Any, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    return torch.as_tensor(val, dtype=dtype, device=dev)


def _grow(
    table: dict[str, torch.Tensor], cap: int, fills: dict[str, Any]
) -> dict[str, torch.Tensor]:
    def _one(k: str, b: torch.Tensor) -> torch.Tensor:
        g = torch.full(
            (cap, *b.shape[1:]), fills.get(k, 0), dtype=b.dtype, device=b.device
        )
        g[: b.shape[0]].copy_(b)
        return g

    return {k: _one(k, b) for k, b in table.items()}


class TensorReplayBuffer:
    """Contiguous device-resident replay store for CF (K>1) and rollout (K=1) groups."""

    def __init__(
        self,
        *,
        k_branches: int,
        action_dim: int,
        device: torch.device | str,
        gamma: float = 0.98,
        max_obs: int = 40960,
        max_cf: int = 16384,
        max_ro: int = 32768,
    ) -> None:
        self.k_branches, self.action_dim = int(k_branches), int(action_dim)
        self.device, self.gamma = torch.device(device), float(gamma)
        self._fills: dict[str, Any] = {"terminated": True, "gammas": self.gamma}
        dev, a, g = self.device, self.action_dim, self.gamma

        self._max_obs, self.num_obs = int(max_obs), 0
        self._obs: dict[str, torch.Tensor] | None = None
        self._max_cf, self.num_cf = int(max_cf), 0
        self._cf = self._alloc_cf(self._max_cf)
        self._max_ro, self.num_rollout = int(max_ro), 0
        mr = self._max_ro
        self._ro: dict[str, torch.Tensor] = {
            "obs_id": torch.zeros(mr, dtype=torch.long, device=dev),
            "next_obs_id": torch.zeros(mr, dtype=torch.long, device=dev),
            "actions": torch.zeros((mr, a), dtype=torch.float32, device=dev),
            "rewards": torch.zeros(mr, dtype=torch.float32, device=dev),
            "terminated": torch.ones(mr, dtype=torch.bool, device=dev),
            "gammas": torch.full((mr,), g, dtype=torch.float32, device=dev),
            "mc_return": torch.zeros(mr, dtype=torch.float32, device=dev),
            "has_mc": torch.zeros(mr, dtype=torch.bool, device=dev),
        }

    def _alloc_cf(self, cap: int, *, with_mc: bool = False) -> dict[str, torch.Tensor]:
        dev, k, a, g = self.device, self.k_branches, self.action_dim, self.gamma
        tbl = {
            "obs_id": torch.zeros(cap, dtype=torch.long, device=dev),
            "next_obs_ids": torch.zeros((cap, k), dtype=torch.long, device=dev),
            "actions": torch.zeros((cap, k, a), dtype=torch.float32, device=dev),
            "rewards": torch.zeros((cap, k), dtype=torch.float32, device=dev),
            "terminated": torch.ones((cap, k), dtype=torch.bool, device=dev),
            "gammas": torch.full((cap, k), g, dtype=torch.float32, device=dev),
            "valid": torch.zeros((cap, k), dtype=torch.bool, device=dev),
        }
        if with_mc:
            tbl["mc_return"] = torch.zeros(cap, dtype=torch.float32, device=dev)
            tbl["has_mc"] = torch.zeros(cap, dtype=torch.bool, device=dev)
        return tbl

    def __len__(self) -> int:
        return self.num_cf + self.num_rollout

    def add_obs(self, obs: dict[str, np.ndarray]) -> int:
        """Store one observation in the contiguous pool and return its integer ID."""
        if self._obs is None:
            self._obs = {
                n: torch.empty(
                    (self._max_obs, *obs[n].shape), dtype=dt, device=self.device
                )
                for n, dt, _ in _OBS_SPECS
            }
        if self.num_obs >= self._max_obs:
            self._max_obs = max(self._max_obs * 2, self._max_obs + 4096)
            self._obs = _grow(self._obs, self._max_obs, {})
        idx = self.num_obs
        for n, _, np_dt in _OBS_SPECS:
            src = torch.from_numpy(np.ascontiguousarray(obs[n], dtype=np_dt))
            self._obs[n][idx].copy_(src, non_blocking=True)
        self.num_obs += 1
        return idx

    def gather_obs(
        self, obs_ids: torch.Tensor, *, pts_dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        """Gather a contiguous batch of observations by integer IDs on device."""
        assert self._obs is not None
        out = {k: v.index_select(0, obs_ids) for k, v in self._obs.items()}
        out["pts_ee"] = out["pts_ee"].to(dtype=pts_dtype)
        return out

    def add_cf_group(
        self,
        obs_id: int,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs_ids: Sequence[int] | np.ndarray,
        terminated: np.ndarray,
        gammas: np.ndarray,
    ) -> int:
        """Append a multi-branch counterfactual group and return its table index."""
        if self.num_cf >= self._max_cf:
            self._max_cf = max(self._max_cf * 2, self._max_cf + 2048)
            self._cf = _grow(self._cf, self._max_cf, self._fills)
        kn = len(next_obs_ids)
        if kn == 0 or kn > self.k_branches:
            raise ValueError(f"Expected 1..{self.k_branches} branches, got {kn}")
        idx, dev = self.num_cf, self.device
        cf = self._cf
        cf["obs_id"][idx] = int(obs_id)
        cf["next_obs_ids"][idx, :kn] = _t(next_obs_ids, torch.long, dev)
        cf["actions"][idx, :kn] = _t(actions, torch.float32, dev)
        cf["rewards"][idx, :kn] = _t(rewards, torch.float32, dev)
        cf["terminated"][idx, :kn] = _t(terminated, torch.bool, dev)
        cf["gammas"][idx, :kn] = _t(gammas, torch.float32, dev)
        cf["valid"][idx, :kn] = True
        if kn < self.k_branches:
            cf["next_obs_ids"][idx, kn:] = 0
            cf["terminated"][idx, kn:] = True
            cf["valid"][idx, kn:] = False
        self.num_cf += 1
        return idx

    def add_rollout_group(
        self,
        obs_id: int,
        action: np.ndarray,
        reward: float,
        next_obs_id: int,
        terminated: bool,
        gamma: float,
        mc_return: float | None = None,
    ) -> int:
        """Append a single-branch rollout transition and return its table index."""
        if self.num_rollout >= self._max_ro:
            self._max_ro = max(self._max_ro * 2, self._max_ro + 4096)
            self._ro = _grow(self._ro, self._max_ro, self._fills)
        idx = self.num_rollout
        ro = self._ro
        ro["obs_id"][idx], ro["next_obs_id"][idx] = int(obs_id), int(next_obs_id)
        ro["actions"][idx] = _t(action, torch.float32, self.device).reshape(
            self.action_dim
        )
        ro["rewards"][idx], ro["terminated"][idx] = float(reward), bool(terminated)
        ro["gammas"][idx] = float(gamma)
        ro["mc_return"][idx] = 0.0 if mc_return is None else float(mc_return)
        ro["has_mc"][idx] = mc_return is not None
        self.num_rollout += 1
        return idx

    def set_rollout_mc(self, idx: int, val: float) -> None:
        """Attach a finalized Monte-Carlo return to rollout group ``idx``."""
        self._ro["mc_return"][idx] = float(val)
        self._ro["has_mc"][idx] = True

    def split_counts(self, batch_size: int) -> tuple[int, int]:
        """Return `(k_cf, k_ro)` counts for a 50/50 CF/rollout batch split."""
        if self.num_cf > 0 and self.num_rollout > 0:
            k_cf = batch_size // 2
            return k_cf, batch_size - k_cf
        if self.num_cf > 0:
            return batch_size, 0
        if self.num_rollout > 0:
            return 0, batch_size
        raise RuntimeError("Cannot sample from an empty TensorReplayBuffer")

    def _sample_idx(
        self, size: int, count: int, rng: np.random.Generator | torch.Generator | None
    ) -> torch.Tensor:
        if isinstance(rng, torch.Generator):
            return torch.randint(0, size, (count,), generator=rng, device=self.device)
        if isinstance(rng, np.random.Generator):
            return torch.from_numpy(
                rng.integers(0, size, size=count, dtype=np.int64)
            ).to(self.device)
        return torch.randint(0, size, (count,), device=self.device)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | torch.Generator | None = None,
        *,
        pts_dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Vectorized 50/50 CF/rollout batch sampling with zero per-sample loops."""
        k_cf, k_ro = self.split_counts(batch_size)
        out = self._alloc_cf(batch_size, with_mc=True)

        if k_cf > 0:
            ic = self._sample_idx(self.num_cf, k_cf, rng)
            for key, buf in self._cf.items():
                out[key][:k_cf] = buf.index_select(0, ic)

        if k_ro > 0:
            ir = self._sample_idx(self.num_rollout, k_ro, rng)
            for key in ("obs_id", "mc_return", "has_mc"):
                out[key][k_cf:] = self._ro[key].index_select(0, ir)
            out["next_obs_ids"][k_cf:, 0] = self._ro["next_obs_id"].index_select(0, ir)
            for key in _RO_FIELDS:
                out[key][k_cf:, 0] = self._ro[key].index_select(0, ir)
            out["valid"][k_cf:, 0] = True

        out.update(self.gather_obs(out["obs_id"], pts_dtype=pts_dtype))
        return out
