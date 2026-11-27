# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exchange arm and gripper commands between two frozen pickup policies."""

import json
from pathlib import Path

import numpy as np
import torch

from rlinf.models.embodiment.molmobot_eval.f2_policy import F2Policy
from rlinf.models.embodiment.molmobot_eval.policy import MolmoBotEvalPolicy


class ComponentSwapPolicy:
    """Run both native policies on the same state with independent noise streams."""

    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        gripper_geometry_path: str | None,
        num_steps: int,
        mode: str,
        teacher_checkpoint_path: str,
        output_dir: Path,
    ) -> None:
        if mode not in {"teacher_arm", "teacher_grip", "teacher_both"}:
            raise ValueError(f"Unknown component swap mode: {mode}")
        before_loading = torch.get_float32_matmul_precision()
        self.student = MolmoBotEvalPolicy(
            checkpoint_path, "canonical", device, gripper_geometry_path, num_steps
        )
        self.teacher = F2Policy(
            teacher_checkpoint_path, "official_f2", device, num_steps=num_steps
        )
        self.device = device
        self.mode = mode
        self.output_dir = output_dir
        self.noise_shape = self.student.noise_shape
        self._teacher_rng: dict[tuple[str, int], torch.Generator] = {}
        self._component_rows: dict[tuple[str, int], list[dict]] = {}
        self._metadata = {
            "profile": "mixed_policy_component_swap",
            "component_mode": mode,
            "student": self.student.metadata,
            "teacher": self.teacher.metadata,
            "execute_horizon": 8,
            "float32_matmul_precision_before_loading": before_loading,
            "float32_matmul_precision_after_loading": torch.get_float32_matmul_precision(),
        }

    @property
    def metadata(self) -> dict:
        """Return both checkpoint identities and the executed component mode."""
        return self._metadata.copy()

    def warmup(self, batch_size: int) -> None:
        """Leave the original precision and RNG protocol in force from the first batch."""

    @torch.inference_mode()
    def predict(self, observations: list[dict], noise: torch.Tensor) -> np.ndarray:
        """Return eight selected native commands and retain component evidence."""
        teacher_noise = []
        keys = [(obs["case_id"], obs["trial_seed"]) for obs in observations]
        for key in keys:
            if key not in self._teacher_rng:
                self._teacher_rng[key] = torch.Generator(
                    device=self.device
                ).manual_seed(key[1])
                self._component_rows[key] = []
            teacher_noise.append(
                torch.randn(
                    self.teacher.noise_shape,
                    generator=self._teacher_rng[key],
                    device=self.device,
                    dtype=torch.float32,
                )
            )

        student = self.student.predict(observations, noise)[:, :8]
        teacher = self.teacher.predict(observations, torch.stack(teacher_noise))
        actions = (student if self.mode == "teacher_grip" else teacher).copy()
        if self.mode == "teacher_arm":
            actions[..., 7] = student[..., 7]
        elif self.mode == "teacher_grip":
            actions[..., 7] = teacher[..., 7]
        for key, obs, student_chunk, teacher_chunk, executed in zip(
            keys, observations, student, teacher, actions, strict=True
        ):
            self._component_rows[key].append(
                {
                    "native_step": obs["native_step"],
                    "student_first8": student_chunk.tolist(),
                    "teacher_first8": teacher_chunk.tolist(),
                    "executed_first8": executed.tolist(),
                }
            )
        return actions

    def finish_trial(self, case_id: str, seed: int) -> None:
        """Save one completed trial's component commands and release its state."""
        key = (case_id, seed)
        rows = self._component_rows.pop(key)
        del self._teacher_rng[key]
        path = self.output_dir / "components" / case_id / f"seed_{seed:02d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
