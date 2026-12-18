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

"""EE-local interaction history buffer with within-episode bias cancellation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

HIST_FEAT_DIM = 20


@dataclass(frozen=True)
class ContactStep:
    """Single base-frame closed-loop contact interaction record."""

    u_cmd_base: np.ndarray
    dx_real_base: np.ndarray
    dp_surf_rel_base: np.ndarray
    surf_valid: bool
    grip_cmd: float
    grip_width_norm: float


class ContactHistoryBuffer:
    """Fixed-length FIFO buffer storing base-frame interaction history.

    Projects stored steps into the current EE frame and computes within-episode
    differential tracking-error (`e_ee_diff`) and compliance-ratio (`rho_diff`)
    features that cancel constant common-mode stiffness bias.
    """

    def __init__(self, max_len: int = 6) -> None:
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        self.max_len = int(max_len)
        self._steps: deque[ContactStep] = deque(maxlen=self.max_len)

    def __len__(self) -> int:
        return len(self._steps)

    def reset(self) -> None:
        """Clear all stored interaction records."""
        self._steps.clear()

    def append(
        self,
        u_cmd_base: np.ndarray,
        dx_real_base: np.ndarray,
        dp_surf_rel_base: np.ndarray | None = None,
        surf_valid: bool = False,
        grip_cmd: float = 0.0,
        grip_width_norm: float = 0.0,
    ) -> None:
        """Append one base-frame interaction step."""
        u_vec = np.asarray(u_cmd_base, dtype=np.float64).reshape(3).copy()
        dx_vec = np.asarray(dx_real_base, dtype=np.float64).reshape(3).copy()
        if dp_surf_rel_base is None:
            dp_vec = np.zeros(3, dtype=np.float64)
        else:
            dp_vec = np.asarray(dp_surf_rel_base, dtype=np.float64).reshape(3).copy()

        self._steps.append(
            ContactStep(
                u_cmd_base=u_vec,
                dx_real_base=dx_vec,
                dp_surf_rel_base=dp_vec,
                surf_valid=bool(surf_valid),
                grip_cmd=float(grip_cmd),
                grip_width_norm=float(grip_width_norm),
            )
        )

    def clone(self) -> ContactHistoryBuffer:
        """Return an independent deep copy for counterfactual state branching."""
        copied = ContactHistoryBuffer(max_len=self.max_len)
        for step in self._steps:
            copied._steps.append(
                ContactStep(
                    u_cmd_base=step.u_cmd_base.copy(),
                    dx_real_base=step.dx_real_base.copy(),
                    dp_surf_rel_base=step.dp_surf_rel_base.copy(),
                    surf_valid=step.surf_valid,
                    grip_cmd=step.grip_cmd,
                    grip_width_norm=step.grip_width_norm,
                )
            )
        return copied

    def to_ee_features(self, r_ee_curr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project buffered steps into `r_ee_curr` and return `[L, 20]` features.

        Feature layout per step (20 dims):
            `u_ee(3), dx_ee(3), e_ee(3), e_ee_diff(3), rho(1), rho_diff(1),
            dp_surf_rel_ee(3), surf_valid(1), grip_cmd(1), grip_width_norm(1)`.
        """
        r_curr = np.asarray(r_ee_curr, dtype=np.float64).reshape(3, 3)
        feats = np.zeros((self.max_len, HIST_FEAT_DIM), dtype=np.float32)
        valid = np.zeros(self.max_len, dtype=bool)
        n = len(self._steps)
        if n == 0:
            return feats, valid

        u_base = np.stack([s.u_cmd_base for s in self._steps], axis=0)
        dx_base = np.stack([s.dx_real_base for s in self._steps], axis=0)
        dp_base = np.stack([s.dp_surf_rel_base for s in self._steps], axis=0)
        surf_v = np.array([s.surf_valid for s in self._steps], dtype=bool)
        grip_c = np.array([s.grip_cmd for s in self._steps], dtype=np.float64)
        grip_w = np.array([s.grip_width_norm for s in self._steps], dtype=np.float64)

        u_ee = u_base @ r_curr
        dx_ee = dx_base @ r_curr
        e_ee = u_ee - dx_ee
        u_norm_sq = np.sum(u_ee * u_ee, axis=-1)
        rho = np.sum(dx_ee * u_ee, axis=-1) / (u_norm_sq + 1e-6)
        dp_ee = np.where(surf_v[:, None], dp_base @ r_curr, 0.0)

        if n >= 2:
            e_ee_diff = e_ee - np.mean(e_ee, axis=0, keepdims=True)
            rho_diff = rho - np.mean(rho, axis=0, keepdims=True)
        else:
            e_ee_diff = np.zeros_like(e_ee)
            rho_diff = np.zeros_like(rho)

        feats[:n, 0:3] = u_ee
        feats[:n, 3:6] = dx_ee
        feats[:n, 6:9] = e_ee
        feats[:n, 9:12] = e_ee_diff
        feats[:n, 12] = rho
        feats[:n, 13] = rho_diff
        feats[:n, 14:17] = dp_ee
        feats[:n, 17] = surf_v.astype(np.float32)
        feats[:n, 18] = grip_c
        feats[:n, 19] = grip_w
        valid[:n] = True
        return feats, valid
