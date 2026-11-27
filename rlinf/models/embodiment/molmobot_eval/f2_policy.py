# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batched official MolmoBot F=2 inference for the frozen-scene comparison."""

import hashlib
from pathlib import Path

import numpy as np
import torch


class F2Policy:
    """Use checkpoint preprocessing and native two-frame, eight-action protocol."""

    def __init__(
        self, checkpoint_path, profile, device, gripper_geometry_path=None, num_steps=10
    ):
        from olmo.models.molmobot.inference_wrapper import (
            SynthManipMolmoInferenceWrapper,
        )

        self.device = torch.device(device)
        self.num_steps = num_steps
        self.agent = SynthManipMolmoInferenceWrapper(
            checkpoint_path=str(checkpoint_path),
            device=str(self.device),
            num_flow_steps=num_steps,
            compile_model=False,
        )
        cfg = self.agent.model_config
        if (
            cfg.n_obs_steps,
            cfg.obs_step_delta,
            cfg.action_horizon,
            cfg.action_dim,
        ) != (2, 8, 16, 8):
            raise ValueError(
                "Expected official F=2, history delta8, H16, D8 checkpoint"
            )
        if (
            self.agent.state_preprocessor is None
            or self.agent.action_postprocessor is None
        ):
            raise ValueError(
                "Official F=2 requires checkpoint state/action normalization"
            )
        self.noise_shape = (16, 8)
        config_path = Path(checkpoint_path) / "config.yaml"
        self._metadata = {
            "profile": "official_molmobot_f2",
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "checkpoint_config_sha256": hashlib.sha256(
                config_path.read_bytes()
            ).hexdigest(),
            "noise_shape": list(self.noise_shape),
            "physical_action_dim": 8,
            "action_representation": "absolute",
            "num_steps": num_steps,
            "native_dt_seconds": 0.066,
            "model_target_dt_seconds": 0.066,
            "execute_horizon": 8,
            "history_delta_native_steps": 8,
            "initial_history": "only available frames; no padding",
            "image_order": [
                "history_external",
                "current_external",
                "history_wrist",
                "current_wrist",
            ],
            "state": "current measured arm7 plus first raw gripper driver angle",
            "states_mode": cfg.states_mode,
            "normalization_repo_id": self.agent.norm_repo_id,
            "gripper": "native output >128 closes, otherwise opens",
            "arm_execution": "per native tick, scale measured-state delta uniformly to max0.2rad",
            "parameter_storage": "BF16, official wrapper",
            "precision": "official BF16 autocast; FP32 FM trajectory and Euler updates",
            "source_file": str(Path(__file__).resolve()),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }

    @property
    def metadata(self):
        return self._metadata.copy()

    def warmup(self, batch_size):
        # The first real batch performs initialization; no synthetic GPU work.
        return None

    def _example(self, obs):
        images = []
        for current_key, history_key in (
            ("primary_image", "history_primary_image"),
            ("wrist_image", "history_wrist_image"),
        ):
            history = obs.get(history_key)
            if history is not None:
                images.append(history)
            images.append(obs[current_key])
        state = np.r_[obs["qpos_arm7"], obs["qpos_gripper2"][:1]].astype(np.float32)
        state = self.agent.state_preprocessor.normalize_state(
            state.reshape(1, -1), self.agent.norm_repo_id
        )
        return self.agent.preprocessor(
            {"style": "demo", "question": obs["task"], "image": images, "state": state}
        )

    @torch.inference_mode()
    def predict(self, observations, noise):
        from olmo.torch_util import move_to_device

        expected = (len(observations), *self.noise_shape)
        if tuple(noise.shape) != expected or noise.dtype != torch.float32:
            raise ValueError(
                f"Expected float32 episode noise {expected}, got {noise.shape}"
            )
        batch = self.agent.collator([self._example(obs) for obs in observations])
        batch = move_to_device(batch, self.device)
        keys = (
            "input_ids",
            "attention_mask",
            "position_ids",
            "response_mask",
            "images",
            "image_masks",
            "token_pooling",
            "low_res_token_pooling",
        )
        inputs = {key: batch[key] for key in keys if batch.get(key) is not None}
        model = self.agent.model
        # Same operations as official generate_actions, accepting the caller's
        # per-episode noise so batching and slot completion cannot change RNG.
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            encoder_mask = model._get_encoder_attention_mask(
                inputs["input_ids"], inputs.get("attention_mask")
            )
            _, layer_states = model._run_backbone(
                collect_layer_hidden_states=True, output_hidden_states=False, **inputs
            )
            layer_states = model._select_layer_states(layer_states)
            states = model.adapt_state_based_on_mode(batch["states"])
            trajectory = noise.clone()
            dt = 1.0 / self.num_steps
            for index in range(self.num_steps):
                time = torch.full(
                    (len(observations),), index / self.num_steps, device=self.device
                )
                velocity = model.action_expert(
                    trajectory,
                    time,
                    layer_states,
                    encoder_attention_mask=encoder_mask,
                    state_embeddings=states,
                    states_mode=model.config.states_mode,
                )
                trajectory = trajectory + dt * velocity
        actions = self.agent.action_postprocessor.unnormalize_action(
            trajectory.float().cpu().numpy(), self.agent.norm_repo_id
        )
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(
                f"Expected finite unnormalized actions {expected}, got {actions.shape}"
            )
        result = np.asarray(actions[:, :8], dtype=np.float32).copy()
        result[..., 7] = (result[..., 7] > 128).astype(np.float32)
        return result
