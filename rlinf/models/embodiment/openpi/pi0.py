# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi0 model for PyTorch, aligned with JAX models/pi0.py.

Flow-matching VLA: assembles Gemma / SigLIP / action expert and exposes the
RLinf SFT ``forward(ForwardType.SFT, data=...)`` entry point. Task
subclasses (eval / RL / DAgger / DSRL) inherit this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.ae_lowrank import (
    AELowRankConfig,
    load_ae_base_weights,
    project_ae_lowrank_prox_2d,
)
from rlinf.models.embodiment.openpi.car_drop import (
    CARDropConfig,
    compute_modality_routing_kl,
)
from rlinf.models.embodiment.openpi.modules import gemma, model, pointnet, siglip
from rlinf.models.embodiment.openpi.modules.flash_attention import (
    FlashAttentionMetadata,
    PackedPrefixAttentionMetadata,
    prepare_flash_attention,
    prepare_packed_prefix_attention,
)
from rlinf.models.embodiment.openpi.modules.utils import _str_to_dtype
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.rlt_config import OpenPiPytorchRLTConfig
from rlinf.models.embodiment.openpi.semantic_motor import (
    SemanticMotorConfig,
    build_stage2_attention,
    partition_prefix_tokens,
)
from rlinf.models.embodiment.openpi.vl_consistency import (
    VLConsistencyConfig,
    apply_appearance_aug,
    build_prefix_kv_grad_scale,
    build_prefix_v_cads_gamma,
    compute_external_gram_geometry_loss,
    compute_external_repa_loss,
    compute_prefix_base_direction_loss,
    compute_prefix_v_consistency_loss,
    compute_time_weighted_velocity_consistency_loss,
    reduce_per_sample_action_loss,
)


def _read_full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if hasattr(tensor, "full_tensor"):
        return tensor.full_tensor()
    return tensor


def _write_full_tensor(param: nn.Parameter, new_full: torch.Tensor) -> None:
    target_dtype = param.dtype
    if hasattr(param.data, "full_tensor") and hasattr(param.data, "device_mesh"):
        from torch.distributed.tensor import distribute_tensor

        dt = distribute_tensor(
            new_full.to(dtype=target_dtype, device=param.device),
            param.data.device_mesh,
            param.data.placements,
        )
        param.data.to_local().copy_(dt.to_local())
    else:
        param.data.copy_(new_full.to(dtype=target_dtype, device=param.device))


@dataclass(frozen=True)
class AttentionInputs:
    """Visibility and positions prepared by the policy for its transformer."""

    mask: torch.Tensor | None
    positions: torch.Tensor
    flash_attention_metadata: FlashAttentionMetadata | None = None


@dataclass(frozen=True)
class PrefixTokenLayout:
    """Exact token slices for each prefix modality emitted by ``embed_prefix``."""

    image_slices: dict[str, slice]
    wrist_slices: tuple[slice, ...]
    ext_slices: tuple[slice, ...]
    lang_slice: slice | None
    prefix_len: int

    def apply_wrist_drop(
        self, prefix_mask: torch.Tensor, drop_wrist: torch.Tensor
    ) -> torch.Tensor:
        """Mask wrist prefix key columns for samples where ``drop_wrist`` is True."""
        if not self.wrist_slices:
            return prefix_mask
        dropped = prefix_mask.clone()
        keep_wrist = ~drop_wrist.to(device=prefix_mask.device, dtype=torch.bool)[
            :, None
        ]
        for sl in self.wrist_slices:
            dropped[:, sl] = dropped[:, sl] & keep_wrist
        return dropped

    def modality_masks(
        self, prefix_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(ext_mask, wrist_mask, lang_mask)`` intersected with ``prefix_mask``."""
        mask_bool = prefix_mask.bool()
        ext_mask = torch.zeros_like(mask_bool)
        wrist_mask = torch.zeros_like(mask_bool)
        lang_mask = torch.zeros_like(mask_bool)
        for sl in self.ext_slices:
            ext_mask[:, sl] = mask_bool[:, sl]
        for sl in self.wrist_slices:
            wrist_mask[:, sl] = mask_bool[:, sl]
        if self.lang_slice is not None:
            lang_mask[:, self.lang_slice] = mask_bool[:, self.lang_slice]
        return ext_mask, wrist_mask, lang_mask


def make_attn_mask(
    input_mask: torch.Tensor, mask_ar: torch.Tensor, *, query_start: int = 0
) -> torch.Tensor:
    """Create attention mask from input mask and autoregressive mask.

    Tokens can attend to valid input tokens which have a cumulative mask_ar
    smaller or equal to theirs.

    Args:
        input_mask: bool[B, N] - true if token is valid
        mask_ar: bool[N] - true where next token starts a new autoregressive block
        query_start: First query token; earlier tokens remain available as keys.
    """
    mask_ar = mask_ar.expand(input_mask.shape[0], -1)
    cumsum = torch.cumsum(mask_ar.int(), dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, query_start:, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, query_start:, None]
    return torch.logical_and(attn_mask, valid_mask)


def posemb_sincos(
    pos: torch.Tensor,
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Sine-cosine positional embedding for scalar positions.

    Args:
        pos: (B,) float positions
        embedding_dim: output dimension (must be even)

    Returns:
        (B, embedding_dim) positional embedding
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = torch.linspace(
        0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32
    )
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = torch.einsum("i,j->ij", pos.float(), 1.0 / period * 2 * torch.pi)
    # Match JAX which keeps posemb in float32. However, PT Linear does not support
    # mixed float32/bf16 matmul, so cast back to the model's embed_dtype.
    # The caller should upcast to float32 if needed for high-precision ops.
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(
        pos.dtype
    )


class Pi0(model.BaseModel):
    """Pi0 flow-matching model: network assembly plus RLinf SFT forward."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_env_dim: int | None = None,
        action_chunk: int | None = None,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        rlt_cfg: OpenPiPytorchRLTConfig | None = None,
        ae_lowrank_cfg: AELowRankConfig | None = None,
        car_drop_cfg: CARDropConfig | None = None,
        vl_consistency_cfg: VLConsistencyConfig | None = None,
        semantic_motor_cfg: SemanticMotorConfig | None = None,
    ):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.image_keys = model.IMAGE_KEYS
        self.pi05 = config.pi05
        self.pcd = config.pcd
        self.embed_dtype = _str_to_dtype(config.dtype)
        self._config = config
        self.semantic_motor_cfg = semantic_motor_cfg or SemanticMotorConfig()
        if self.semantic_motor_cfg.enabled and not config.pi05:
            raise ValueError(
                "semantic_motor_enabled=True requires pi05=True "
                "(Pi0.5 bidirectional action suffix)."
            )

        paligemma_config = gemma.get_config(config.paligemma_variant)
        action_expert_config = gemma.get_config(config.action_expert_variant)

        # Gemma LLM with dual experts
        # Expert 0 (PaliGemma) uses regular RMSNorm; Expert 1 (Action Expert) may use adaRMS
        adarms = [False, config.pi05]
        motor_lora_cfg = (
            (self.semantic_motor_cfg.lora_rank, self.semantic_motor_cfg.lora_alpha)
            if self.semantic_motor_cfg.enabled
            else None
        )
        self.llm = gemma.Module(
            configs=[paligemma_config, action_expert_config],
            embed_dtype=config.dtype,
            adarms=adarms,
            use_gradient_checkpointing=False,
            motor_lora_cfg=motor_lora_cfg,
        )
        if self.semantic_motor_cfg.enabled:
            self.register_buffer(
                "semantic_motor_state_token_id",
                torch.tensor(self.semantic_motor_cfg.state_token_id, dtype=torch.int64),
            )
            self.register_buffer(
                "semantic_motor_lora_alpha",
                torch.tensor(self.semantic_motor_cfg.lora_alpha, dtype=torch.float32),
            )

        # SigLIP vision encoder
        self.img = siglip.SigLIPViT(
            variant="So400m/14",
            pool_type="none",
            num_classes=paligemma_config.width,
            use_gradient_checkpointing=False,
            dtype_mm=config.dtype,
        )

        action_expert_width = action_expert_config.width
        self.action_dim = config.action_dim

        self.action_in_proj = nn.Linear(config.action_dim, action_expert_width)

        if config.pi05:
            self.time_mlp_in = nn.Linear(action_expert_width, action_expert_width)
            self.time_mlp_out = nn.Linear(action_expert_width, action_expert_width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_width)
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_width, action_expert_width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_width, action_expert_width
            )

        self.action_out_proj = nn.Linear(action_expert_width, config.action_dim)

        # Optional trainable linear projector for middle-layer REPA alignment (SFT-only).
        if vl_consistency_cfg is not None and vl_consistency_cfg.repa_enabled:
            self.repa_proj: nn.Linear | None = nn.Linear(
                paligemma_config.width, paligemma_config.width, bias=False
            )
            nn.init.eye_(self.repa_proj.weight)
        else:
            self.repa_proj = None

        # Optional PointNet
        if config.pcd:
            pointnet_config = pointnet.get_config(config.pointnet_variant)
            self.pointnet = pointnet.UncoloredPointNet(
                n_coordinates=pointnet_config.n_coordinates,
                output_dim=pointnet_config.output_dim,
                hidden_dim=pointnet_config.hidden_dim,
                hidden_depth=pointnet_config.hidden_depth,
            )

        self._init_weights()
        self._init_rlinf_runtime(
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name,
            state_indices=state_indices,
            rlt_cfg=rlt_cfg,
            ae_lowrank_cfg=ae_lowrank_cfg,
            car_drop_cfg=car_drop_cfg,
            vl_consistency_cfg=vl_consistency_cfg,
        )
        # PI0Pytorch.__init__ sets this globally so fp32 action/value heads
        # use TF32. OpenPI RL keeps this even though it un-compiles sample_actions.
        torch.set_float32_matmul_precision("high")

    def _init_weights(self):
        """Initialize projection weights."""
        nn.init.normal_(self.action_in_proj.weight, std=0.02)
        nn.init.zeros_(self.action_in_proj.bias)
        nn.init.normal_(self.action_out_proj.weight, std=0.02)
        nn.init.zeros_(self.action_out_proj.bias)

        if self.pi05:
            nn.init.normal_(self.time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_in.bias)
            nn.init.normal_(self.time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_out.bias)
        else:
            nn.init.normal_(self.state_proj.weight, std=0.02)
            nn.init.zeros_(self.state_proj.bias)
            nn.init.normal_(self.action_time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_in.bias)
            nn.init.normal_(self.action_time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_out.bias)

    def embed_prefix_with_layout(
        self, obs: model.Observation
    ) -> tuple[torch.Tensor, torch.Tensor, PrefixTokenLayout]:
        """Embed the prefix and return exact per-modality token slices.

        Returns:
            tokens: (B, S, emb_dim) embedded tokens
            input_mask: (B, S) mask of valid tokens
            layout: exact token slices for each image camera and language prompt
        """
        tokens = []
        input_mask = []
        image_slices: dict[str, slice] = {}
        offset = 0

        # Embed images through SigLIP in IMAGE_KEYS order (not dict iteration
        # order). Official OpenPI preprocess rebuilds cameras this way, then
        # concatenates ``list(observation.images.values())``.
        image_names = [name for name in model.IMAGE_KEYS if name in obs.images]
        image_names.extend(name for name in obs.images if name not in model.IMAGE_KEYS)
        if image_names:
            imgs = [obs.images[name] for name in image_names]
            first_shape = imgs[0].shape
            first_dtype = imgs[0].dtype
            if all(
                img.shape == first_shape and img.dtype == first_dtype
                for img in imgs[1:]
            ):
                num_views = len(imgs)
                batch_size = first_shape[0]
                flat_imgs = torch.stack(imgs, dim=1).reshape(
                    batch_size * num_views, *first_shape[1:]
                )
                stacked_masks = torch.stack(
                    [obs.image_masks[name].bool() for name in image_names], dim=1
                )
                valid_flat = stacked_masks.reshape(-1)
                valid_indices = valid_flat.nonzero(as_tuple=False).squeeze(-1)
                if valid_indices.numel() == flat_imgs.shape[0]:
                    all_tokens, _ = self.img(flat_imgs)
                elif valid_indices.numel() == 0:
                    # Keep one forward through self.img so FSDP/DDP collectives
                    # stay aligned across ranks even if a microbatch has no valid views.
                    dummy_tokens, _ = self.img(flat_imgs[:1])
                    all_tokens = dummy_tokens.new_zeros(
                        (
                            flat_imgs.shape[0],
                            dummy_tokens.shape[1],
                            dummy_tokens.shape[2],
                        )
                    )
                    if torch.is_grad_enabled() and dummy_tokens.requires_grad:
                        all_tokens = all_tokens + dummy_tokens.sum() * 0.0
                else:
                    valid_tokens, _ = self.img(flat_imgs[valid_indices])
                    all_tokens = valid_tokens.new_zeros(
                        (
                            flat_imgs.shape[0],
                            valid_tokens.shape[1],
                            valid_tokens.shape[2],
                        )
                    ).index_copy(0, valid_indices, valid_tokens)
                num_patches, emb_dim = all_tokens.shape[1], all_tokens.shape[2]
                image_tokens = all_tokens.reshape(
                    batch_size, num_views * num_patches, emb_dim
                )
                image_mask = (
                    stacked_masks.unsqueeze(-1)
                    .expand(batch_size, num_views, num_patches)
                    .reshape(batch_size, num_views * num_patches)
                )
                tokens.append(image_tokens)
                input_mask.append(image_mask)
                for name in image_names:
                    image_slices[name] = slice(offset, offset + num_patches)
                    offset += num_patches
            else:
                for name in image_names:
                    image_tokens, _ = self.img(obs.images[name])
                    n_tok = int(image_tokens.shape[1])
                    tokens.append(image_tokens)
                    input_mask.append(
                        einops.repeat(obs.image_masks[name], "b -> b s", s=n_tok)
                    )
                    image_slices[name] = slice(offset, offset + n_tok)
                    offset += n_tok

        # Add language tokens
        lang_slice: slice | None = None
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.llm.embed(obs.tokenized_prompt)
            n_lang = int(tokenized_inputs.shape[1])
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            lang_slice = slice(offset, offset + n_lang)
            offset += n_lang

        # Add point cloud tokens
        if self.pcd and obs.pcd_xyz is not None:
            # pcd_xyz: (B, 16, 2025, 3)
            # PointNet expects (B, num_points, 3)
            B = obs.pcd_xyz.shape[0]
            pcd_flat = obs.pcd_xyz.reshape(B, -1, 3)  # (B, 16*2025, 3)
            pcd_tokens = self.pointnet(pcd_flat)  # (B, 16, 2048)
            # Reshape to match expected dimensions
            if pcd_tokens.dim() == 2:
                pcd_tokens = pcd_tokens.unsqueeze(1)  # (B, 1, 2048)

            tokens.append(pcd_tokens)
            input_mask.append(
                torch.ones(
                    pcd_tokens.shape[:2], dtype=torch.bool, device=pcd_tokens.device
                )
            )
            offset += int(pcd_tokens.shape[1])

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)
        wrist_slices = tuple(
            sl for name, sl in image_slices.items() if "wrist" in name.lower()
        )
        ext_slices = tuple(
            sl for name, sl in image_slices.items() if "wrist" not in name.lower()
        )
        layout = PrefixTokenLayout(
            image_slices=image_slices,
            wrist_slices=wrist_slices,
            ext_slices=ext_slices,
            lang_slice=lang_slice,
            prefix_len=offset,
        )
        return tokens, input_mask, layout

    def embed_prefix(self, obs: model.Observation) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed the prefix (images + language + optional point cloud).

        Returns:
            tokens: (B, S, emb_dim) embedded tokens
            input_mask: (B, S) mask of valid tokens
        """
        tokens, input_mask, _ = self.embed_prefix_with_layout(obs)
        return tokens, input_mask

    def embed_suffix(
        self,
        obs: model.Observation,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embed the suffix (state + noisy actions + time embedding).

        Args:
            obs: observation
            noisy_actions: (B, action_horizon, action_dim)
            timestep: (B,) float timestep values

        Returns:
            tokens: (B, S, emb_dim)
            adarms_cond: (B, emb_dim) or None
        """
        tokens = []

        if not self.pi05:
            # Official PI0Pytorch: upcast state only when state_proj is fp32.
            state = obs.state
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)
            state_token = self.state_proj(state)[:, None, :]
            tokens.append(state_token)

        # Embed actions
        action_tokens = self.action_in_proj(noisy_actions)

        # Time embedding
        time_emb = posemb_sincos(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
        )

        if self.pi05:
            # Time MLP for adaRMS conditioning
            time_emb = self.time_mlp_in(time_emb)
            time_emb = F.silu(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = F.silu(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # Mix timestep + action through MLP
            time_tokens = einops.repeat(
                time_emb, "b emb -> b s emb", s=self.action_horizon
            )
            action_time_tokens = torch.cat([action_tokens, time_tokens], dim=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = F.silu(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None

        tokens.append(action_expert_tokens)
        tokens = torch.cat(tokens, dim=1)
        return tokens, adarms_cond

    def _semantic_motor_enabled(self) -> bool:
        sm_cfg = getattr(self, "semantic_motor_cfg", None)
        return bool(sm_cfg is not None and sm_cfg.enabled)

    def _collect_prefix_params(self) -> tuple[nn.Parameter, ...]:
        """Collect all prefix-path parameters; returns ``()`` if any required group is empty."""
        collected: list[nn.Parameter] = []
        img_params = list(self.img.parameters())
        if not img_params:
            return ()
        collected.extend(img_params)
        if self.pcd and hasattr(self, "pointnet"):
            pcd_params = list(self.pointnet.parameters())
            if not pcd_params:
                return ()
            collected.extend(pcd_params)
        emb_params = list(self.llm.embedder.parameters())
        if not emb_params:
            return ()
        collected.extend(emb_params)
        for layer in self.llm.layers:
            blk = getattr(layer, "module", layer)
            for sub in (
                blk.pre_attention_norms[0],
                blk.pre_ffw_norms[0],
                blk.mlps[0],
            ):
                params = list(sub.parameters())
                if not params:
                    return ()
                collected.extend(params)
            attn = blk.attn
            for proj_list in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                proj = proj_list[0]
                if proj is not None:
                    params = list(proj.parameters())
                    if not params:
                        return ()
                    collected.extend(params)
        return tuple(collected)

    def _is_prefix_frozen(self) -> bool:
        """Return True when every parameter on the prefix path has requires_grad=False."""
        if self._semantic_motor_enabled():
            return False
        struct_key = (
            id(self.img),
            id(self.llm.embedder),
            len(self.llm.layers),
            id(self.llm.layers[0]) if self.llm.layers else 0,
            id(self.pointnet) if (self.pcd and hasattr(self, "pointnet")) else 0,
        )
        cached = getattr(self, "_prefix_params_cache", None)
        if cached is None or cached[0] != struct_key:
            params = self._collect_prefix_params()
            self._prefix_params_cache = (struct_key, params)
        else:
            params = cached[1]
        return bool(params) and not any(p.requires_grad for p in params)

    @staticmethod
    def _sample_flow_time(
        batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        alpha = torch.tensor(1.5, device=device, dtype=torch.float32)
        beta = torch.tensor(1.0, device=device, dtype=torch.float32)
        return (
            torch.distributions.Beta(alpha, beta).sample((batch_size,)).to(dtype=dtype)
            * 0.999
            + 0.001
        )

    def _get_wrist_drop_scope(self) -> str:
        raw_scope = getattr(self.car_drop_cfg, "flow_time_wrist_drop_scope", "ae_only")
        if raw_scope is None:
            return "ae_only"
        if isinstance(raw_scope, bool) or not isinstance(raw_scope, str):
            raise ValueError(
                "Expected flow_time_wrist_drop_scope in ('ae_only', 'prefix'), "
                f"got {raw_scope!r}"
            )
        scope = raw_scope.strip().lower()
        if scope not in ("ae_only", "prefix"):
            raise ValueError(
                "Expected flow_time_wrist_drop_scope in ('ae_only', 'prefix'), "
                f"got {raw_scope!r}"
            )
        return scope

    def _compute_wrist_drop_decision(
        self,
        batch_size: int,
        device: torch.device,
        has_ext: torch.Tensor,
        *,
        train: bool,
        rng: torch.Generator | None = None,
        drop_wrist: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute per-sample boolean wrist drop mask and record metrics."""
        self._last_wrist_drop_metrics = None
        if drop_wrist is not None:
            drop_mask = torch.as_tensor(drop_wrist, device=device, dtype=torch.bool)
            if drop_mask.shape != (batch_size,):
                raise ValueError(
                    f"Expected drop_wrist shape ({batch_size},), got {tuple(drop_mask.shape)}"
                )
            return drop_mask

        raw_mode = getattr(self.car_drop_cfg, "flow_time_wrist_drop_mode", "none")
        if isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
            raise ValueError(
                "Expected flow_time_wrist_drop_mode in ('none', 'high_t', 'low_t', 'ode_complementary'), "
                f"got {raw_mode!r}"
            )
        mode = raw_mode.strip().lower()
        if mode not in ("none", "high_t", "low_t", "ode_complementary"):
            raise ValueError(
                "Expected flow_time_wrist_drop_mode in ('none', 'high_t', 'low_t', 'ode_complementary'), "
                f"got {raw_mode!r}"
            )

        prob = float(getattr(self.car_drop_cfg, "wrist_token_drop_prob", 0.0))
        if not (self.training and train):
            return None

        if mode in ("high_t", "low_t", "ode_complementary"):
            if time is None:
                raise ValueError(
                    f"flow_time_wrist_drop_mode={mode!r} requires a non-None time tensor"
                )
            t_f32 = time.to(device=device, dtype=torch.float32)
            if t_f32.shape != (batch_size,):
                raise ValueError(
                    f"Expected time shape ({batch_size},), got {tuple(t_f32.shape)}"
                )
            tau = float(getattr(self.car_drop_cfg, "flow_time_wrist_drop_tau", 0.6303))
            if mode == "ode_complementary":
                sig_sq = tau * tau
                drop_prob_t = t_f32.square() / (sig_sq + t_f32.square())
                if rng is not None:
                    rand_vals = torch.rand(
                        (batch_size,), device=rng.device, generator=rng
                    ).to(device=device)
                else:
                    rand_vals = torch.rand((batch_size,), device=device)
                drop_mask = rand_vals < drop_prob_t
            else:
                drop_mask = (t_f32 >= tau) if mode == "high_t" else (t_f32 < tau)
        elif prob > 0.0:
            if rng is not None:
                rand_vals = torch.rand(
                    (batch_size,), device=rng.device, generator=rng
                ).to(device=device)
            else:
                rand_vals = torch.rand((batch_size,), device=device)
            drop_mask = rand_vals < prob
        else:
            return None

        drop_mask = drop_mask & has_ext
        drop_f = drop_mask.to(dtype=torch.float32)
        metrics: dict[str, torch.Tensor] = {"wrist_drop_frac": drop_f.mean().detach()}
        if time is not None:
            t_metric = time.to(device=device, dtype=torch.float32)
            if t_metric.shape != (batch_size,):
                raise ValueError(
                    f"Expected time shape ({batch_size},), got {tuple(t_metric.shape)}"
                )
            metrics["wrist_drop_t_mean"] = (
                (t_metric * drop_f).sum() / drop_f.sum().clamp_min(1.0)
            ).detach()
        self._last_wrist_drop_metrics = metrics
        return drop_mask

    def _maybe_apply_prefix_wrist_drop(
        self,
        obs: model.Observation,
        *,
        train: bool,
        rng: torch.Generator | None = None,
        drop_wrist: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[model.Observation, bool]:
        """Apply prefix-level wrist drop to ``obs.image_masks`` when scope=='prefix'."""
        if self._get_wrist_drop_scope() != "prefix":
            return obs, False
        wrist_keys = [k for k in obs.images if "wrist" in k.lower()]
        if not wrist_keys:
            self._last_wrist_drop_metrics = None
            return obs, True
        ref_mask = obs.image_masks[wrist_keys[0]]
        batch_size = int(ref_mask.shape[0])
        device = ref_mask.device
        ext_keys = [
            k for k in obs.images if "wrist" not in k.lower() and k in obs.image_masks
        ]
        if ext_keys:
            has_ext = torch.stack(
                [
                    obs.image_masks[k].to(device=device, dtype=torch.bool)
                    for k in ext_keys
                ],
                dim=0,
            ).any(dim=0)
        else:
            has_ext = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        drop_mask = self._compute_wrist_drop_decision(
            batch_size,
            device,
            has_ext,
            train=train,
            rng=rng,
            drop_wrist=drop_wrist,
            time=time,
        )
        if drop_mask is None:
            return obs, True
        keep_wrist = ~drop_mask
        new_masks = {
            k: (
                m.to(device=device, dtype=torch.bool) & keep_wrist
                if "wrist" in k.lower()
                else m
            )
            for k, m in obs.image_masks.items()
        }
        return dataclass_replace(obs, image_masks=new_masks), True

    def _resolve_wrist_drop_mask(
        self,
        prefix_mask: torch.Tensor,
        prefix_layout: PrefixTokenLayout,
        *,
        train: bool,
        rng: torch.Generator | None = None,
        drop_wrist: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Build AE-only prefix key mask with dropped wrist tokens, or None if inactive."""
        self._last_wrist_drop_metrics = None
        if not prefix_layout.wrist_slices:
            return None
        B = prefix_mask.shape[0]
        if prefix_layout.ext_slices:
            has_ext = torch.cat(
                [prefix_mask[:, sl] for sl in prefix_layout.ext_slices], dim=1
            ).any(dim=1)
        else:
            has_ext = torch.zeros((B,), dtype=torch.bool, device=prefix_mask.device)
        drop_mask = self._compute_wrist_drop_decision(
            B,
            prefix_mask.device,
            has_ext,
            train=train,
            rng=rng,
            drop_wrist=drop_wrist,
            time=time,
        )
        if drop_mask is None:
            return None
        return prefix_layout.apply_wrist_drop(prefix_mask, drop_mask)

    def _maybe_prepare_packed_prefix(
        self,
        prefix_tokens: torch.Tensor,
        prefix_mask: torch.Tensor,
        *,
        suffix_len: int = 0,
        suffix_prefix_mask: torch.Tensor | None = None,
        allow_full_valid: bool = False,
    ) -> tuple[torch.Tensor | None, PackedPrefixAttentionMetadata | None]:
        """Pack valid prefix tokens for Pi0.5 FlashAttention when eligible."""
        if (
            not self.pi05
            or self._config.attention_backend == "eager"
            or not prefix_tokens.is_cuda
            or self.llm.embed_dtype not in (torch.float16, torch.bfloat16)
        ):
            return None, None
        packed_meta = prepare_packed_prefix_attention(
            prefix_mask,
            suffix_len,
            backend=self._config.attention_backend,
            suffix_prefix_mask=suffix_prefix_mask,
            allow_full_valid=allow_full_valid,
        )
        if packed_meta is None:
            return None, None
        packed_prefix = prefix_tokens.reshape(-1, prefix_tokens.shape[-1])[
            packed_meta.flat_valid_indices
        ].unsqueeze(0)
        return packed_prefix, packed_meta

    def _stage1_semantic_attention(
        self, s_mask: torch.Tensor
    ) -> tuple[torch.Tensor | None, FlashAttentionMetadata | None]:
        if self._config.attention_backend != "eager":
            return None, prepare_flash_attention(
                s_mask,
                0,
                cached=False,
                backend=self._config.attention_backend,
            )
        return s_mask[:, :, None] & s_mask[:, None, :], None

    def _compute_semantic_motor_velocity(
        self,
        observation: model.Observation,
        x_t: torch.Tensor,
        time: torch.Tensor,
        *,
        train: bool,
        prefix_wrist_dropped: bool,
        rng: torch.Generator | None = None,
        drop_wrist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Two-stage block-lower-triangular forward for semantic-motor decoupling."""
        with torch.no_grad():
            prefix_tokens, prefix_mask, prefix_layout = self.embed_prefix_with_layout(
                observation
            )
            part = partition_prefix_tokens(
                prefix_tokens,
                prefix_mask,
                prefix_layout,
                observation.tokenized_prompt,
                self.semantic_motor_cfg.state_token_id,
            )
            if part.s_mask.shape[1] > 0:
                s_mask_attn, s_fa_meta = self._stage1_semantic_attention(part.s_mask)
                _, s_kv_cache = self.llm(
                    [part.s_tokens, None],
                    positions=part.s_positions,
                    mask=s_mask_attn,
                    flash_attention_metadata=s_fa_meta,
                    return_prefix=False,
                    use_motor_lora=False,
                )
            else:
                s_kv_cache = None

        m_suffix_mask: torch.Tensor | None = None
        if not prefix_wrist_dropped:
            if part.m_wrist_mask.shape[1] > 0:
                batch_size = prefix_mask.shape[0]
                if prefix_layout.ext_slices:
                    has_ext = torch.cat(
                        [prefix_mask[:, sl] for sl in prefix_layout.ext_slices], dim=1
                    ).any(dim=1)
                else:
                    has_ext = torch.zeros(
                        (batch_size,), dtype=torch.bool, device=prefix_mask.device
                    )
                drop_mask = self._compute_wrist_drop_decision(
                    batch_size,
                    prefix_mask.device,
                    has_ext,
                    train=train,
                    rng=rng,
                    drop_wrist=drop_wrist,
                    time=time,
                )
                if drop_mask is not None:
                    m_suffix_mask = part.m_mask & ~(
                        part.m_wrist_mask & drop_mask[:, None]
                    )
            else:
                self._last_wrist_drop_metrics = None

        suffix_tokens, adarms_cond = self.embed_suffix(observation, x_t, time)
        prefix_counts = prefix_mask.bool().sum(dim=-1, keepdim=True)
        suffix_positions = (
            prefix_counts
            + torch.arange(suffix_tokens.shape[1], device=prefix_mask.device)[None, :]
        )
        has_m = part.m_mask.shape[1] > 0
        stage2_positions = (
            torch.cat((part.m_positions, suffix_positions), dim=1)
            if has_m
            else suffix_positions
        )
        stage2_mask, stage2_fa_meta = build_stage2_attention(
            part.s_mask,
            part.m_mask,
            suffix_len=suffix_tokens.shape[1],
            m_suffix_mask=m_suffix_mask,
            backend=self._config.attention_backend,
        )
        (_, suffix_out), _ = self.llm(
            [part.m_tokens if has_m else None, suffix_tokens],
            positions=stage2_positions,
            mask=stage2_mask,
            flash_attention_metadata=stage2_fa_meta,
            kv_cache=s_kv_cache,
            adarms_cond=[None, adarms_cond],
            return_prefix=False,
            use_motor_lora=True,
        )
        return self.velocity_from_suffix(suffix_out[:, -self.action_horizon :])

    def compute_loss(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        drop_wrist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute flow matching loss.

        Returns:
            loss: (B, action_horizon, action_dim) per-element MSE
        """
        B = actions.shape[0]
        device = actions.device

        # Preprocess first (requires float32 for image ops), then cast the
        # observation to embed_dtype for Gemma / SigLIP. Keep actions in
        # fp32 like the RL sampler: action / time projections stay fp32.
        observation = model.preprocess_observation(
            observation, train=train, image_keys=self.image_keys, rng=rng
        )

        observation = model._observation_to_dtype(observation, self.embed_dtype)
        actions = actions.to(dtype=torch.float32)
        dtype = actions.dtype

        # Sample noise and time (or use provided values for reproducibility)
        if noise is None:
            noise = torch.randn(
                actions.shape, device=device, dtype=dtype, generator=rng
            )
        else:
            noise = noise.to(dtype=dtype)
        if time is None:
            time = self._sample_flow_time(B, device, dtype)
        else:
            time = time.to(dtype=dtype)
        time_expanded = time[:, None, None]

        # Flow matching interpolation
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        observation, prefix_wrist_dropped = self._maybe_apply_prefix_wrist_drop(
            observation,
            train=train,
            rng=rng,
            drop_wrist=drop_wrist,
            time=time,
        )

        if self._semantic_motor_enabled():
            v_t = self._compute_semantic_motor_velocity(
                observation,
                x_t,
                time,
                train=train,
                prefix_wrist_dropped=prefix_wrist_dropped,
                rng=rng,
                drop_wrist=drop_wrist,
            )
        elif self._is_prefix_frozen():
            with torch.no_grad():
                prefix_tokens, prefix_mask, prefix_layout = (
                    self.embed_prefix_with_layout(observation)
                )
                packed_prefix, packed_meta = self._maybe_prepare_packed_prefix(
                    prefix_tokens, prefix_mask
                )
                if packed_meta is not None:
                    _, kv_cache = self.llm(
                        [packed_prefix, None],
                        packed_prefix_metadata=packed_meta,
                        return_prefix=False,
                    )
                else:
                    prefix_attention = self.prepare_attention(prefix_mask)
                    _, kv_cache = self.llm(
                        [prefix_tokens, None],
                        positions=prefix_attention.positions,
                        mask=prefix_attention.mask,
                        flash_attention_metadata=prefix_attention.flash_attention_metadata,
                        return_prefix=False,
                    )
            suffix_prefix_mask = (
                None
                if prefix_wrist_dropped
                else self._resolve_wrist_drop_mask(
                    prefix_mask,
                    prefix_layout,
                    train=train,
                    rng=rng,
                    drop_wrist=drop_wrist,
                    time=time,
                )
            )
            suffix_out_act = self.run_suffix(
                observation,
                x_t,
                time,
                kv_cache,
                prefix_mask,
                suffix_prefix_mask=suffix_prefix_mask,
            )
            v_t = self.velocity_from_suffix(suffix_out_act)
        else:
            # One forward pass for prefix + suffix
            prefix_tokens, prefix_mask, prefix_layout = self.embed_prefix_with_layout(
                observation
            )
            suffix_prefix_mask = (
                None
                if prefix_wrist_dropped
                else self._resolve_wrist_drop_mask(
                    prefix_mask,
                    prefix_layout,
                    train=train,
                    rng=rng,
                    drop_wrist=drop_wrist,
                    time=time,
                )
            )
            suffix_tokens, adarms_cond = self.embed_suffix(observation, x_t, time)
            packed_prefix, packed_meta = self._maybe_prepare_packed_prefix(
                prefix_tokens,
                prefix_mask,
                suffix_len=suffix_tokens.shape[1],
                suffix_prefix_mask=suffix_prefix_mask,
            )
            if packed_meta is not None:
                _, suffix_out = self.llm(
                    [packed_prefix, suffix_tokens],
                    packed_prefix_metadata=packed_meta,
                    adarms_cond=[None, adarms_cond],
                    return_prefix=False,
                )[0]
            else:
                attention = self.prepare_attention(
                    prefix_mask,
                    suffix_len=suffix_tokens.shape[1],
                    suffix_prefix_mask=suffix_prefix_mask,
                )

                _, suffix_out = self.llm(
                    [prefix_tokens, suffix_tokens],
                    positions=attention.positions,
                    mask=attention.mask,
                    flash_attention_metadata=attention.flash_attention_metadata,
                    adarms_cond=[None, adarms_cond],
                    return_prefix=False,
                )[0]

            v_t = self.velocity_from_suffix(suffix_out[:, -self.action_horizon :])

        return torch.square(v_t - u_t)

    def build_prefix_cache(
        self,
        observation: model.Observation,
        *,
        compact: bool = False,
        return_wrist_drop_mask: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, tuple]
        | tuple[torch.Tensor, torch.Tensor, tuple, torch.Tensor]
    ):
        """Embed prefix tokens and run one LLM pass to build the KV cache.

        The caller is responsible for preprocessing the observation (image
        resize/pad, mask defaults) — this method only consumes the prepared
        observation so it can be shared between the eval Euler sampler and the
        RL train-time forward where the observation has already been built.

        When ``compact=True``, prefix columns that are masked out across every
        batch element (e.g., unused camera slots and trailing prompt padding)
        are dropped before the PaliGemma pass. Because masked positions neither
        increment RoPE positions nor participate in attention, the resulting
        KV cache and subsequent suffix outputs are mathematically identical.

        When ``return_wrist_drop_mask=True``, also computes and returns a
        fourth element ``wrist_dropped_mask`` (with wrist prefix keys masked
        for every sample that has at least one valid external-camera token,
        compacted with the exact same column mask when ``compact=True``).

        Returns:
            prefix_out:  (B, prefix_len, paligemma_width) paligemma-side hidden states.
            prefix_mask: (B, prefix_len) bool mask of valid prefix positions.
            kv_cache:    per-layer KV cache to feed into subsequent suffix passes.
            wrist_dropped_mask: (B, prefix_len) bool mask, only when
                ``return_wrist_drop_mask=True``.
        """
        if self._semantic_motor_enabled():
            prefix_tokens, prefix_mask, prefix_layout = self.embed_prefix_with_layout(
                observation
            )
            part = partition_prefix_tokens(
                prefix_tokens,
                prefix_mask,
                prefix_layout,
                observation.tokenized_prompt,
                self.semantic_motor_cfg.state_token_id,
            )
            if part.s_mask.shape[1] > 0:
                s_mask_attn, s_fa_meta = self._stage1_semantic_attention(part.s_mask)
                s_outputs, s_kv_cache = self.llm(
                    [part.s_tokens, None],
                    positions=part.s_positions,
                    mask=s_mask_attn,
                    flash_attention_metadata=s_fa_meta,
                    return_prefix=True,
                    use_motor_lora=False,
                )
                s_out = s_outputs[0]
            else:
                s_out = part.s_tokens.to(dtype=self.llm.embed_dtype)
                s_kv_cache = None

            if part.m_mask.shape[1] > 0:
                m_mask_attn, m_fa_meta = build_stage2_attention(
                    part.s_mask,
                    part.m_mask,
                    suffix_len=0,
                    backend=self._config.attention_backend,
                )
                m_outputs, kv_cache = self.llm(
                    [part.m_tokens, None],
                    positions=part.m_positions,
                    mask=m_mask_attn,
                    flash_attention_metadata=m_fa_meta,
                    kv_cache=s_kv_cache,
                    return_prefix=True,
                    use_motor_lora=True,
                )
                m_out = m_outputs[0]
            else:
                m_out = part.m_tokens.to(dtype=self.llm.embed_dtype)
                kv_cache = s_kv_cache

            prefix_out = torch.cat((s_out, m_out), dim=1)
            cat_prefix_mask = torch.cat((part.s_mask, part.m_mask), dim=1)
            if return_wrist_drop_mask:
                batch_size = prefix_mask.shape[0]
                if prefix_layout.ext_slices:
                    has_ext = torch.cat(
                        [prefix_mask[:, sl] for sl in prefix_layout.ext_slices], dim=1
                    ).any(dim=1)
                else:
                    has_ext = torch.zeros(
                        (batch_size,), dtype=torch.bool, device=prefix_mask.device
                    )
                m_wrist_dropped = part.m_mask & ~(part.m_wrist_mask & has_ext[:, None])
                wrist_dropped_mask = torch.cat((part.s_mask, m_wrist_dropped), dim=1)
                return prefix_out, cat_prefix_mask, kv_cache, wrist_dropped_mask
            return prefix_out, cat_prefix_mask, kv_cache

        if return_wrist_drop_mask:
            prefix_tokens, prefix_mask, prefix_layout = self.embed_prefix_with_layout(
                observation
            )
            B = prefix_mask.shape[0]
            if prefix_layout.ext_slices:
                has_ext = torch.cat(
                    [prefix_mask[:, sl] for sl in prefix_layout.ext_slices], dim=1
                ).any(dim=1)
            else:
                has_ext = torch.zeros((B,), dtype=torch.bool, device=prefix_mask.device)
            wrist_dropped_mask: torch.Tensor | None = prefix_layout.apply_wrist_drop(
                prefix_mask, has_ext
            )
        else:
            prefix_tokens, prefix_mask = self.embed_prefix(observation)
            wrist_dropped_mask = None

        if compact and prefix_mask.shape[1] > 0:
            keep_cols = prefix_mask.any(dim=0)
            if bool(keep_cols.any()) and not bool(keep_cols.all()):
                prefix_tokens = prefix_tokens[:, keep_cols, :]
                prefix_mask = prefix_mask[:, keep_cols]
                if wrist_dropped_mask is not None:
                    wrist_dropped_mask = wrist_dropped_mask[:, keep_cols]
        attention = self.prepare_attention(prefix_mask)
        outputs, kv_cache = self.llm(
            [prefix_tokens, None],
            positions=attention.positions,
            mask=attention.mask,
            flash_attention_metadata=attention.flash_attention_metadata,
        )
        if return_wrist_drop_mask:
            assert wrist_dropped_mask is not None
            return outputs[0], prefix_mask, kv_cache, wrist_dropped_mask
        return outputs[0], prefix_mask, kv_cache

    def prepare_attention(
        self,
        prefix_mask: torch.Tensor,
        *,
        suffix_len: int = 0,
        cached: bool = False,
        suffix_prefix_mask: torch.Tensor | None = None,
        prefix_ar_mask: torch.Tensor | None = None,
        force_eager: bool = False,
    ) -> AttentionInputs:
        """Define prefix/suffix visibility once for eager and fused attention.

        When ``suffix_prefix_mask`` is provided, RoPE ``positions`` and prefix
        self-attention still use the original ``prefix_mask`` so suffix RoPE
        indices never shift, while suffix-to-prefix attention only attends to
        prefix keys where ``suffix_prefix_mask`` is True.

        When ``prefix_ar_mask`` is provided (shape ``(B, prefix_len)`` bool),
        prefix tokens with ``False`` attend bidirectionally and tokens with
        ``True`` start new causal autoregressive blocks, forcing dense eager/SDPA
        attention.
        """
        suffix_mask = prefix_mask.new_ones((prefix_mask.shape[0], suffix_len))
        valid = torch.cat([prefix_mask, suffix_mask], dim=-1)
        # Always compute RoPE positions from the original un-dropped prefix_mask.
        positions = valid.int().cumsum(dim=-1) - 1
        mask = None
        metadata = None
        use_eager = force_eager or (prefix_ar_mask is not None)
        if self._config.attention_backend != "eager" and not use_eager:
            metadata = prepare_flash_attention(
                prefix_mask,
                suffix_len,
                cached=cached,
                backend=self._config.attention_backend,
                suffix_prefix_mask=suffix_prefix_mask,
            )
        else:
            if prefix_ar_mask is not None:
                prefix_ar = prefix_ar_mask.to(
                    device=prefix_mask.device, dtype=torch.bool
                )
                if prefix_ar.shape != prefix_mask.shape:
                    raise ValueError(
                        "prefix_ar_mask must match prefix_mask shape "
                        f"{tuple(prefix_mask.shape)}; got {tuple(prefix_ar.shape)}."
                    )
                if suffix_len:
                    suffix_ar = prefix_mask.new_zeros(
                        (prefix_mask.shape[0], suffix_len), dtype=torch.bool
                    )
                    suffix_ar[:, : (1 if self.pi05 else 2)] = True
                    ar_mask = torch.cat([prefix_ar, suffix_ar], dim=-1)
                else:
                    ar_mask = prefix_ar
            else:
                ar_mask = prefix_mask.new_zeros(valid.shape[-1], dtype=torch.bool)
                if suffix_len:
                    start = prefix_mask.shape[-1]
                    ar_mask[start : start + (1 if self.pi05 else 2)] = True
            if cached and suffix_prefix_mask is not None:
                valid_for_mask = torch.cat([suffix_prefix_mask, suffix_mask], dim=-1)
                mask = make_attn_mask(
                    valid_for_mask, ar_mask, query_start=prefix_mask.shape[-1]
                )
            else:
                mask = make_attn_mask(
                    valid, ar_mask, query_start=prefix_mask.shape[-1] if cached else 0
                )
                if not cached and suffix_prefix_mask is not None and suffix_len > 0:
                    prefix_len = prefix_mask.shape[-1]
                    mask[:, prefix_len:, :prefix_len] = (
                        mask[:, prefix_len:, :prefix_len]
                        & suffix_prefix_mask[:, None, :]
                    )
        if cached:
            positions = positions[:, prefix_mask.shape[-1] :]
        return AttentionInputs(mask, positions, metadata)

    def prepare_suffix_attention(
        self, prefix_mask: torch.Tensor, action_length: int
    ) -> AttentionInputs:
        """Prepare attention once for all denoising steps of a prefix cache."""
        return self.prepare_attention(
            prefix_mask, suffix_len=action_length + int(not self.pi05), cached=True
        )

    def run_suffix(
        self,
        observation: model.Observation,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
        *,
        attention: AttentionInputs | None = None,
        suffix_prefix_mask: torch.Tensor | None = None,
        return_prefix_attn_layers: set[int] | None = None,
        return_prefix_attn_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor | None, dict[int, torch.Tensor]]:
        """One suffix forward pass (action expert) given the prefix KV cache.

        Returns the action-expert hidden states sliced to the last
        ``action_horizon`` positions: (B, action_horizon, action_expert_width),
        or ``(hidden_states_or_none, prefix_attn_maps)`` when
        ``return_prefix_attn_layers`` is provided.
        """
        suffix_tokens, adarms_cond = self.embed_suffix(observation, x_t, t_tensor)
        if attention is None:
            attention = self.prepare_attention(
                prefix_mask,
                suffix_len=suffix_tokens.shape[1],
                cached=True,
                suffix_prefix_mask=suffix_prefix_mask,
                force_eager=return_prefix_attn_layers is not None,
            )
        if return_prefix_attn_layers is not None:
            outputs, _, prefix_attn_maps = self.llm(
                [None, suffix_tokens],
                positions=attention.positions,
                mask=attention.mask,
                flash_attention_metadata=attention.flash_attention_metadata,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
                return_prefix_attn_layers=return_prefix_attn_layers,
                return_prefix_attn_only=return_prefix_attn_only,
            )
            if return_prefix_attn_only:
                return None, prefix_attn_maps
            return (
                outputs[1][:, -self.action_horizon :].to(dtype=torch.float32),
                prefix_attn_maps,
            )

        outputs, _ = self.llm(
            [None, suffix_tokens],
            positions=attention.positions,
            mask=attention.mask,
            flash_attention_metadata=attention.flash_attention_metadata,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        # Official PI0Pytorch casts suffix hidden states to fp32 before
        # ``action_out_proj`` / the value head.
        return outputs[1][:, -self.action_horizon :].to(dtype=torch.float32)

    def velocity_from_suffix(self, suffix_out_act: torch.Tensor) -> torch.Tensor:
        """Project action-expert hidden states to a velocity prediction v_t."""
        return self.action_out_proj(suffix_out_act.to(dtype=torch.float32))

    def to_bfloat16_for_selected_params(self, precision: str = "bfloat16") -> None:
        """OpenPI ``PaliGemmaWithExpertModel.to_bfloat16_for_selected_params``.

        OpenPI calls ``self.to(dtype)`` on ``paligemma_with_expert`` only
        (SigLIP + PaliGemma Gemma + action-expert Gemma), then restores a
        subset of those weights to fp32. Action / value heads live outside
        that module and must not be converted — so this uses ``llm`` +
        ``img``, never ``self.to()``.
        """
        if precision not in ("bfloat16", "float32"):
            raise ValueError(f"Invalid precision: {precision}")
        fp32_names = (
            "img.stem.weight",
            "img.stem.bias",
            "img.pos_embedding",
            "pre_attention_norms",
            "pre_ffw_norms",
            "final_norms",
        )
        # Cast each parameter once so FP32 checkpoint values are never rounded
        # through BF16 before restoring their storage dtype.
        for name, param in self.named_parameters():
            if not name.startswith(("llm.", "img.")):
                continue
            keep_fp32 = precision == "float32" or any(
                selector in name for selector in fp32_names
            )
            dtype = torch.float32 if keep_fp32 else torch.bfloat16
            param.data = param.data.to(dtype=dtype)

    def sample_actions(
        self,
        observation: model.Observation,
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        physical_action_dim: int | None = None,
        wrist_route: tuple[str, float] | None = None,
    ) -> torch.Tensor:
        """Sample actions using Euler ODE solver.

        Args:
            observation: input observation
            num_steps: number of ODE solver steps
            noise: optional initial noise of shape (B, action_horizon, action_dim)
            rng: random generator
            physical_action_dim: optional physical action dim for zero-padded FM
            wrist_route: optional ``(mode, tau)`` flow-time wrist routing spec
                (defaults to ``self.inference_wrist_route``).

        Returns:
            actions: (B, action_horizon, action_dim)
        """
        route_spec = (
            wrist_route
            if wrist_route is not None
            else getattr(self, "inference_wrist_route", ("none", 0.6303))
        )
        if not isinstance(route_spec, (tuple, list)) or len(route_spec) != 2:
            raise ValueError(
                f"Expected wrist_route=(mode, tau) 2-tuple, got {route_spec!r}"
            )
        raw_route_mode, raw_route_tau = route_spec
        if isinstance(raw_route_mode, bool) or not isinstance(raw_route_mode, str):
            raise ValueError(
                "Expected wrist_route mode in ('none', 'high_t', 'low_t'), "
                f"got {raw_route_mode!r}"
            )
        route_mode = raw_route_mode.strip().lower()
        if route_mode not in ("none", "high_t", "low_t"):
            raise ValueError(
                "Expected wrist_route mode in ('none', 'high_t', 'low_t'), "
                f"got {raw_route_mode!r}"
            )
        if isinstance(raw_route_tau, bool) or raw_route_tau is None:
            raise ValueError(
                f"Expected finite numeric wrist_route tau, got {raw_route_tau!r}"
            )
        try:
            route_tau = float(raw_route_tau)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Expected finite numeric wrist_route tau, got {raw_route_tau!r}"
            ) from exc
        if not math.isfinite(route_tau):
            raise ValueError(f"Expected finite wrist_route tau, got {raw_route_tau!r}")
        if route_mode != "none" and not (0.0 < route_tau < 1.0):
            raise ValueError(
                "Expected wrist_route tau in (0, 1) when "
                f"mode={route_mode!r}, got {route_tau}"
            )

        observation = model.preprocess_observation(
            observation, train=False, image_keys=self.image_keys
        )

        dt = -1.0 / num_steps
        B = observation.state.shape[0]
        device = observation.state.device

        if noise is None:
            noise = torch.randn(
                B, self.action_horizon, self.action_dim, device=device, generator=rng
            )

        if route_mode == "none":
            _, prefix_mask, kv_cache = self.build_prefix_cache(
                observation, compact=True
            )
            attention_full = self.prepare_suffix_attention(prefix_mask, noise.shape[1])
            attention_no_wrist = None
        else:
            _, prefix_mask, kv_cache, wrist_dropped_mask = self.build_prefix_cache(
                observation, compact=True, return_wrist_drop_mask=True
            )
            attention_full = self.prepare_suffix_attention(prefix_mask, noise.shape[1])
            attention_no_wrist = self.prepare_attention(
                prefix_mask,
                suffix_len=noise.shape[1] + int(not self.pi05),
                cached=True,
                suffix_prefix_mask=wrist_dropped_mask,
            )

        padding_noise = (
            None if physical_action_dim is None else noise[..., physical_action_dim:]
        )
        x_t = noise
        t = 1.0

        # Euler integration
        while t >= -dt / 2:
            t_tensor = torch.full((B,), t, device=device, dtype=torch.float32)
            if attention_no_wrist is not None and (
                (route_mode == "high_t" and t >= route_tau)
                or (route_mode == "low_t" and t < route_tau)
            ):
                step_attention = attention_no_wrist
            else:
                step_attention = attention_full
            suffix_out_act = self.run_suffix(
                observation,
                x_t,
                t_tensor,
                kv_cache,
                prefix_mask,
                attention=step_attention,
            )
            v_t = self.velocity_from_suffix(suffix_out_act)
            x_t = x_t + dt * v_t
            t = t + dt
            if padding_noise is not None:
                x_t = torch.cat(
                    (x_t[..., :physical_action_dim], max(t, 0.0) * padding_noise),
                    dim=-1,
                )

        return x_t

    def _init_rlinf_runtime(
        self,
        *,
        num_steps: int,
        action_env_dim: int | None,
        action_chunk: int | None,
        config_name: str,
        state_indices: Sequence[int] | None,
        rlt_cfg: OpenPiPytorchRLTConfig | None,
        ae_lowrank_cfg: AELowRankConfig | None = None,
        car_drop_cfg: CARDropConfig | None = None,
        vl_consistency_cfg: VLConsistencyConfig | None = None,
    ) -> None:
        """Attach RLinf SFT knobs (num_steps, optional RLT) without a wrapper."""
        self.num_steps = num_steps
        self.action_env_dim = (
            action_env_dim if action_env_dim is not None else self.action_dim
        )
        self.action_chunk = action_chunk
        self.config_name = config_name
        self.state_indices = list(state_indices) if state_indices else None
        # Workers (NFT, FSDP wrap) read ``model.config.num_steps``.
        self.config = SimpleNamespace(
            num_steps=num_steps,
            action_chunk=action_chunk,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            action_env_dim=self.action_env_dim,
            config_name=config_name,
            consft_tau=self._config.consft_tau,
            consft_self_norm=self._config.consft_self_norm,
            vlm_ce_weight=self._config.vlm_ce_weight,
        )
        self._last_consft_metrics: dict[str, torch.Tensor] | None = None
        self._last_wrist_drop_metrics: dict[str, torch.Tensor] | None = None
        self._last_vl_consistency_metrics: dict[str, torch.Tensor] | None = None
        self.inference_wrist_route: tuple[str, float] = ("none", 0.6303)
        self.ae_lowrank_cfg = ae_lowrank_cfg or AELowRankConfig()
        self._ae_refs: dict[str, Any] = {}
        self.car_drop_cfg = car_drop_cfg or CARDropConfig()
        self._car_cache: dict[str, Any] | None = None
        self.vl_consistency_cfg = vl_consistency_cfg or VLConsistencyConfig()
        # Keep frozen teacher out of nn.Module._modules so FSDP/optimizer/state_dict ignore it.
        self._vl_teacher_box: dict[str, Any] = {}
        self.rlt_cfg = rlt_cfg or OpenPiPytorchRLTConfig()
        if self.rlt_cfg.use_rlt:
            from rlinf.models.embodiment.modules.rlt_token_transformer import (
                RLTTokenTransformer,
            )

            self.rlt_module = RLTTokenTransformer(
                input_dim=self.rlt_cfg.rlt_input_dim,
                embed_dim=self.rlt_cfg.rlt_embed_dim,
                prefix_seq_len=self.rlt_cfg.rlt_prefix_seq_len,
                num_layers=self.rlt_cfg.rlt_num_layers,
                num_heads=self.rlt_cfg.rlt_num_heads,
                mlp_ratio=self.rlt_cfg.rlt_mlp_ratio,
            ).to(dtype=next(self.parameters()).dtype)
        self._mark_fsdp_wrap_names()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def _no_split_modules(self) -> list[str] | None:
        # FSDP1 FlatParameter requires uniform dtype per wrap unit, even with
        # use_orig_params=True. Dual-expert Block also mixes frozen/trainable
        # params; validate_fsdp_cfg forces use_orig_params=True for this model.
        # Mirror OpenPI: wrap GemmaRMSNorm / vision embeddings separately so
        # fp32 islands are not flattened with bf16.
        #   RMSNorm / Embedder     -- OpenPI GemmaRMSNorm
        #   Block                  -- leftover attn+mlp is bf16 after RMSNorm
        #   Encoder1DBlock         -- SigLIP layer, all bf16
        #   Encoder                -- leftover post_layernorm is bf16
        #   SigLIPViT              -- leftover pos_embedding is fp32 after
        #                            stem / head wrap
        names = [
            "Block",
            "Encoder1DBlock",
            "Encoder",
            "RMSNorm",
            "Embedder",
            "SigLIPViT",
        ]
        if self.rlt_cfg.use_rlt:
            names.append("RLTSelfAttentionLayer")
        return names

    @property
    def _no_split_names(self) -> list[str] | None:
        return [
            "action_in_proj",
            "action_out_proj",
            "state_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            "time_mlp_in",
            "time_mlp_out",
            "stem",  # fp32 patch embedding (OpenPI SiglipVisionEmbeddings)
            "head",  # bf16 multi-modal projector
        ]

    def _mark_fsdp_wrap_names(self) -> None:
        """Mark modules so RLinf's FSDP lambda policy can find leaf projects."""
        for name, module in self.named_modules():
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

    def _require_rlt(self) -> None:
        if not self.rlt_cfg.use_rlt or not hasattr(self, "rlt_module"):
            raise ValueError("RLT operation requires actor.model.openpi.use_rlt=True.")

    def _select_rlt_prefix_embeddings(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
        lang_tokens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rlt_cfg.rlt_image_only and lang_tokens is not None:
            num_image_tokens = prefix_output.shape[1] - lang_tokens.shape[1]
            prefix_output = prefix_output[:, :num_image_tokens]
            prefix_mask = prefix_mask[:, :num_image_tokens]
        return prefix_output, prefix_mask

    def _rlt_forward(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._require_rlt()
        rlt_param = next(self.rlt_module.parameters())
        prefix_output = prefix_output.to(device=rlt_param.device, dtype=rlt_param.dtype)
        rlt_mask = prefix_mask if self.rlt_cfg.rlt_use_mask else None
        return self.rlt_module(prefix_output, rlt_mask)

    def _encode_rlt_flat(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        self._require_rlt()
        rlt_param = next(self.rlt_module.parameters())
        prefix_output = prefix_output.to(device=rlt_param.device, dtype=rlt_param.dtype)
        rlt_mask = prefix_mask if self.rlt_cfg.rlt_use_mask else None
        return self.rlt_module.encode_flat(prefix_output, rlt_mask)

    @staticmethod
    def _unpack_sft_batch(data: Any) -> tuple[Any, Any]:
        if isinstance(data, (tuple, list)):
            if len(data) != 2:
                raise ValueError(
                    "SFT batch tuple must be (observation, actions); "
                    f"got length {len(data)}."
                )
            observation, actions = data
        elif isinstance(data, dict):
            if "observation" not in data or "actions" not in data:
                raise ValueError(
                    "SFT batch dict must contain 'observation' and 'actions'; "
                    f"got keys {sorted(data)}."
                )
            observation, actions = data["observation"], data["actions"]
        else:
            raise TypeError(f"Unsupported SFT batch type: {type(data)!r}.")
        if observation is None or actions is None:
            raise ValueError("SFT batch is missing observation or actions.")
        return observation, actions

    def _observation_to_device(self, observation: Any) -> model.Observation:
        observation = model.Observation.from_observation_like(
            observation, convert_uint8=False
        )
        device = self.device

        def _move(x):
            return x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x

        def _move_image(v):
            if isinstance(v, np.ndarray) and v.dtype == np.uint8:
                v = torch.from_numpy(np.ascontiguousarray(v))
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=True)
                if v.dtype == torch.uint8:
                    v = v.to(torch.float32) / 255.0 * 2.0 - 1.0
            return v

        return model.Observation(
            images={k: _move_image(v) for k, v in observation.images.items()},
            image_masks={k: _move(v) for k, v in observation.image_masks.items()},
            state=_move(observation.state),
            tokenized_prompt=_move(observation.tokenized_prompt),
            tokenized_prompt_mask=_move(observation.tokenized_prompt_mask),
            token_ar_mask=_move(observation.token_ar_mask),
            token_loss_mask=_move(observation.token_loss_mask),
            pcd_xyz=_move(observation.pcd_xyz),
        )

    def _actions_to_device(self, actions: Any) -> torch.Tensor:
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions)
        if actions.dim() != 3:
            raise ValueError(
                "SFT actions must have shape [B, action_horizon, D]; "
                f"got {tuple(actions.shape)}."
            )
        if actions.shape[-1] == self.action_dim:
            return actions.to(
                device=self.device, dtype=torch.float32, non_blocking=True
            )
        raise ValueError(
            "SFT actions must arrive normalized + padded to the model action "
            f"dim {self.action_dim}; got last dim {actions.shape[-1]}."
        )

    def _get_consft_tau(self) -> float:
        runtime_cfg = getattr(self, "config", None)
        if runtime_cfg is not None and hasattr(runtime_cfg, "consft_tau"):
            return float(runtime_cfg.consft_tau)
        cfg = getattr(self, "_config", None)
        if cfg is not None and hasattr(cfg, "consft_tau"):
            return float(cfg.consft_tau)
        return 0.0

    def _get_consft_self_norm(self) -> bool:
        runtime_cfg = getattr(self, "config", None)
        if runtime_cfg is not None and hasattr(runtime_cfg, "consft_self_norm"):
            return bool(runtime_cfg.consft_self_norm)
        cfg = getattr(self, "_config", None)
        if cfg is not None and hasattr(cfg, "consft_self_norm"):
            return bool(cfg.consft_self_norm)
        return False

    def _get_vlm_ce_weight(self) -> float:
        runtime_cfg = getattr(self, "config", None)
        if runtime_cfg is not None and hasattr(runtime_cfg, "vlm_ce_weight"):
            return float(runtime_cfg.vlm_ce_weight)
        cfg = getattr(self, "_config", None)
        if cfg is not None and hasattr(cfg, "vlm_ce_weight"):
            return float(cfg.vlm_ce_weight)
        return 0.0

    def compute_vlm_ce_loss(
        self, vlm_ce_data: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute PaliGemma prefix-LM autoregressive CE loss on VQA/referring data.

        Images and prompt tokens attend bidirectionally (``ar_mask=False``);
        answer tokens attend causally (``ar_mask=True``). Image preprocessing
        runs with ``train=False`` so letterbox ``<loc>`` bounding-box tokens
        remain geometrically aligned. Only supervised shifted answer hidden
        states are decoded via FSDP-safe ``self.llm.embedder(x, decode=True)``.
        """
        if self.training and torch.is_grad_enabled() and self._is_prefix_frozen():
            raise ValueError("VLM CE co-training requires an unfrozen VLM prefix.")
        raw_obs = (
            vlm_ce_data["observation"]
            if isinstance(vlm_ce_data, dict) and "observation" in vlm_ce_data
            else vlm_ce_data
        )
        vlm_obs = self._observation_to_device(raw_obs)
        if not vlm_obs.images:
            raise ValueError("VLM CE batch requires at least one image.")
        if (
            vlm_obs.tokenized_prompt is None
            or vlm_obs.tokenized_prompt_mask is None
            or vlm_obs.token_ar_mask is None
            or vlm_obs.token_loss_mask is None
        ):
            raise ValueError(
                "VLM CE batch requires tokenized_prompt, tokenized_prompt_mask, "
                "token_ar_mask, and token_loss_mask."
            )

        vlm_image_keys = tuple(vlm_obs.images.keys())
        vlm_obs = model.preprocess_observation(
            vlm_obs, train=False, image_keys=vlm_image_keys
        )
        vlm_obs = model._observation_to_dtype(vlm_obs, self.embed_dtype)

        prefix_tokens, prefix_mask, layout = self.embed_prefix_with_layout(vlm_obs)
        if layout.lang_slice is None:
            raise ValueError("VLM CE batch has no language tokens after embedding.")

        token_ar = vlm_obs.token_ar_mask.to(device=prefix_mask.device, dtype=torch.bool)
        token_valid = vlm_obs.tokenized_prompt_mask.to(
            device=prefix_mask.device, dtype=torch.bool
        )
        token_loss = vlm_obs.token_loss_mask.to(
            device=prefix_mask.device, dtype=torch.bool
        )
        expected_lang_shape = tuple(vlm_obs.tokenized_prompt.shape)
        if (
            tuple(token_ar.shape) != expected_lang_shape
            or tuple(token_loss.shape) != expected_lang_shape
        ):
            raise ValueError(
                "token_ar_mask and token_loss_mask must match tokenized_prompt "
                f"shape {expected_lang_shape}; got ar={tuple(token_ar.shape)}, "
                f"loss={tuple(token_loss.shape)}."
            )

        full_ar_mask = torch.zeros_like(prefix_mask, dtype=torch.bool)
        full_ar_mask[:, layout.lang_slice] = token_ar

        attention = self.prepare_attention(
            prefix_mask,
            prefix_ar_mask=full_ar_mask,
            force_eager=True,
        )
        (prefix_out, _), _ = self.llm(
            [prefix_tokens, None],
            positions=attention.positions,
            mask=attention.mask,
            flash_attention_metadata=attention.flash_attention_metadata,
            return_prefix=True,
            prefix_requires_grad=True,
        )
        assert prefix_out is not None

        lang_out = prefix_out[:, layout.lang_slice, :]
        lang_loss_mask = token_loss & token_valid
        if bool(lang_loss_mask[:, 0].any()):
            raise ValueError(
                "token_loss_mask[:, 0] must be False (prompt BOS cannot be a shifted target)."
            )
        shift_loss_mask = lang_loss_mask[:, 1:]
        pred_hidden = lang_out[:, :-1, :][shift_loss_mask]
        target_ids = vlm_obs.tokenized_prompt[:, 1:].to(dtype=torch.long)[
            shift_loss_mask
        ]
        if pred_hidden.shape[0] == 0:
            raise ValueError(
                "VLM CE batch has 0 supervised answer tokens (shift_loss_mask is all False)."
            )

        logits = self.llm.embedder(pred_hidden, decode=True)
        ce_loss = F.cross_entropy(logits.float(), target_ids, reduction="mean")
        with torch.no_grad():
            acc = (logits.detach().argmax(dim=-1) == target_ids).float().mean()
            n_tokens = torch.tensor(
                float(pred_hidden.shape[0]),
                device=ce_loss.device,
                dtype=torch.float32,
            )
        return ce_loss, {
            "vlm_ce_loss": ce_loss.detach(),
            "vlm_ce_acc": acc,
            "vlm_ce_tokens": n_tokens,
        }

    def _reduce_sft_loss(
        self,
        per_element_loss: torch.Tensor,
        use_action_chunk_loss: bool,
        action_loss_mask: torch.Tensor | None = None,
        *,
        train: bool = True,
        record_metrics: bool = True,
        sample_loss_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce flow-matching MSE, giving masked samples equal weight.

        ``per_element_loss`` is ``[B, action_horizon, action_dim]``. DAgger
        matches the old OpenPI wrapper by dropping padded action dims and
        unexecuted horizon steps before the mean. An optional mask selects
        supervised elements within each sample. When ``train=True`` and
        ``consft_tau > 0.0``, applies ConSFT (arXiv:2605.08879) sample
        reweighting ``mean_i(stop_grad(exp(-L_i / tau)) * L_i)``, optionally
        self-normalized to unit batch-mean weight when ``consft_self_norm=True``.
        """
        device = per_element_loss.device
        raw_mask_cpu: torch.Tensor | None = None
        if action_loss_mask is not None:
            if isinstance(action_loss_mask, torch.Tensor):
                if tuple(action_loss_mask.shape) != tuple(per_element_loss.shape):
                    raise ValueError(
                        "action_loss_mask must match per-element SFT loss shape "
                        f"{tuple(per_element_loss.shape)}; "
                        f"got {tuple(action_loss_mask.shape)}."
                    )
                if action_loss_mask.device.type == "cpu":
                    raw_mask_cpu = action_loss_mask.to(dtype=torch.bool)
                else:
                    action_loss_mask = action_loss_mask.to(
                        device=device, dtype=torch.bool
                    )
            else:
                raw_mask_cpu = torch.as_tensor(action_loss_mask, dtype=torch.bool)
                if tuple(raw_mask_cpu.shape) != tuple(per_element_loss.shape):
                    raise ValueError(
                        "action_loss_mask must match per-element SFT loss shape "
                        f"{tuple(per_element_loss.shape)}; "
                        f"got {tuple(raw_mask_cpu.shape)}."
                    )

        if use_action_chunk_loss:
            horizon = (
                self.action_chunk
                if self.action_chunk is not None
                else per_element_loss.shape[1]
            )
            env_dim = (
                self.action_env_dim
                if self.action_env_dim is not None
                else per_element_loss.shape[-1]
            )
            per_element_loss = per_element_loss[:, :horizon, :env_dim]
            if raw_mask_cpu is not None:
                raw_mask_cpu = raw_mask_cpu[:, :horizon, :env_dim]
            elif action_loss_mask is not None:
                action_loss_mask = action_loss_mask[:, :horizon, :env_dim]

        consft_tau = self._get_consft_tau() if train else 0.0
        if raw_mask_cpu is not None:
            # Validate on CPU before H2D transfer to avoid a GPU->CPU stream sync.
            valid_counts_cpu = raw_mask_cpu.sum(dim=(1, 2))
            if bool((valid_counts_cpu == 0).any()):
                raise ValueError(
                    "action_loss_mask must retain at least one supervised "
                    "element in every SFT sample."
                )
            mask_dev = raw_mask_cpu.to(device=device, non_blocking=True)
            valid_counts = valid_counts_cpu.to(device=device, non_blocking=True)
            sample_losses = (
                per_element_loss.masked_fill(~mask_dev, 0.0).sum(dim=(1, 2))
                / valid_counts
            )
        elif action_loss_mask is not None:
            valid_counts = action_loss_mask.sum(dim=(1, 2))
            if torch.any(valid_counts == 0):
                raise ValueError(
                    "action_loss_mask must retain at least one supervised "
                    "element in every SFT sample."
                )
            sample_losses = (
                per_element_loss.masked_fill(~action_loss_mask, 0.0).sum(dim=(1, 2))
                / valid_counts
            )
        elif consft_tau > 0.0 or sample_loss_weight is not None:
            sample_losses = per_element_loss.mean(dim=(1, 2))
        else:
            if record_metrics:
                self._last_consft_metrics = None
            return per_element_loss.mean()

        sw: torch.Tensor | None = None
        if sample_loss_weight is not None:
            sw = torch.as_tensor(
                sample_loss_weight, device=device, dtype=sample_losses.dtype
            ).reshape(-1)
            if sw.shape != (per_element_loss.shape[0],):
                raise ValueError(
                    "sample_loss_weight must match batch size "
                    f"{per_element_loss.shape[0]}; got shape {tuple(sw.shape)}."
                )

        if consft_tau > 0.0:
            raw_weights = torch.exp(-sample_losses.detach() / consft_tau)
            if self._get_consft_self_norm():
                weights = raw_weights / raw_weights.mean().clamp_min(1e-6)
            else:
                weights = raw_weights
            if record_metrics:
                self._last_consft_metrics = {
                    "consft_mean_weight": raw_weights.mean(),
                    "raw_fm_loss": sample_losses.detach().mean(),
                }
            if sw is not None:
                weights = weights * sw
            return (weights * sample_losses).mean()

        if record_metrics:
            self._last_consft_metrics = None
        if sw is not None:
            return (sw * sample_losses).mean()
        return sample_losses.mean()

    def _get_vl_teacher(self, device: torch.device) -> Pi0:
        """Lazily load and cache a frozen reference Pi0 teacher off nn.Module."""
        cached = self._vl_teacher_box.get("model")
        if cached is not None:
            if cached.device != device:
                cached.to(device=device)
            return cached

        ckpt_str = self.vl_consistency_cfg.base_v_anchor_ckpt_path
        if not ckpt_str:
            raise ValueError(
                "Pretrained VL anchor requires openpi.base_v_anchor_ckpt_path "
                "(or a valid actor.model.model_path)."
            )
        from rlinf.models.embodiment.openpi import _apply_openpi_param_dtypes
        from rlinf.models.embodiment.openpi.checkpoint import (
            load_base_safetensors,
            load_full_weights,
            resolve_full_weights,
            resolve_model_safetensors,
        )

        ckpt_path = Path(ckpt_str).expanduser()
        full_weights_path = resolve_full_weights(ckpt_path)
        safetensors_path = resolve_model_safetensors(ckpt_path)
        if full_weights_path is None and safetensors_path is None:
            raise FileNotFoundError(f"VL teacher checkpoint not found at {ckpt_path}")

        teacher_cfg = Pi0Config(
            dtype=self._config.dtype,
            attention_backend=self._config.attention_backend,
            paligemma_variant=self._config.paligemma_variant,
            action_expert_variant=self._config.action_expert_variant,
            pointnet_variant=self._config.pointnet_variant,
            action_dim=self.action_dim,
            action_horizon=self.action_horizon,
            max_token_len=self.max_token_len,
            pi05=self.pi05,
            discrete_state_input=self._config.discrete_state_input,
            pcd=self.pcd,
        )
        teacher = Pi0(
            teacher_cfg,
            num_steps=self.num_steps,
            action_env_dim=self.action_env_dim,
            action_chunk=self.action_chunk,
        )
        teacher.image_keys = self.image_keys
        _apply_openpi_param_dtypes(teacher, self.embed_dtype)
        if full_weights_path is not None:
            load_full_weights(teacher, full_weights_path, expect_rlt=False)
        else:
            assert safetensors_path is not None
            load_base_safetensors(teacher, safetensors_path)
        cfg = self.vl_consistency_cfg
        if (
            cfg.geom_anchor_enabled or cfg.repa_enabled
        ) and not cfg.base_anchor_enabled:
            target_hidden_layer = (
                cfg.geom_anchor_layer if cfg.geom_anchor_enabled else cfg.repa_layer
            )
            keep_layers = target_hidden_layer + 1
            if not (1 <= keep_layers <= len(teacher.llm.layers)):
                raise ValueError(
                    f"Expected 0 <= target_hidden_layer < {len(teacher.llm.layers)}, "
                    f"got {target_hidden_layer}"
                )
            teacher.llm.layers = nn.ModuleList(list(teacher.llm.layers[:keep_layers]))
            teacher.llm.final_norms = nn.ModuleList()
            for attr in (
                "action_in_proj",
                "action_out_proj",
                "state_proj",
                "action_time_mlp_in",
                "action_time_mlp_out",
                "time_mlp_in",
                "time_mlp_out",
            ):
                if hasattr(teacher, attr):
                    setattr(teacher, attr, None)
        # Frozen VL teacher only runs prefix expert-0; drop dead expert-1 weights (~777 MB).
        for blk in teacher.llm.layers:
            if len(blk.pre_attention_norms) > 1:
                blk.pre_attention_norms[1] = None
            if len(blk.pre_ffw_norms) > 1:
                blk.pre_ffw_norms[1] = None
            if len(blk.mlps) > 1:
                blk.mlps[1] = None
            for proj_list in (
                blk.attn.q_proj,
                blk.attn.k_proj,
                blk.attn.v_proj,
                blk.attn.o_proj,
            ):
                if len(proj_list) > 1:
                    proj_list[1] = None
        teacher.requires_grad_(False)
        teacher.eval()
        teacher.to(device=device)
        self._vl_teacher_box["model"] = teacher
        return teacher

    @staticmethod
    def _slice_observation(
        obs: model.Observation, indices: torch.Tensor
    ) -> model.Observation:
        def _sel(x):
            return None if x is None else x[indices]

        return model.Observation(
            images={k: v[indices] for k, v in obs.images.items()},
            image_masks={k: v[indices] for k, v in obs.image_masks.items()},
            state=obs.state[indices],
            tokenized_prompt=_sel(obs.tokenized_prompt),
            tokenized_prompt_mask=_sel(obs.tokenized_prompt_mask),
            token_ar_mask=_sel(obs.token_ar_mask),
            token_loss_mask=_sel(obs.token_loss_mask),
            pcd_xyz=_sel(obs.pcd_xyz),
        )

    @staticmethod
    def _concat_observations(
        obs_a: model.Observation, obs_b: model.Observation
    ) -> model.Observation:
        def _cat(a, b):
            if a is None or b is None:
                return None
            return torch.cat((a, b), dim=0)

        return model.Observation(
            images={
                k: torch.cat((obs_a.images[k], obs_b.images[k]), dim=0)
                for k in obs_a.images
            },
            image_masks={
                k: torch.cat((obs_a.image_masks[k], obs_b.image_masks[k]), dim=0)
                for k in obs_a.image_masks
            },
            state=torch.cat((obs_a.state, obs_b.state), dim=0),
            tokenized_prompt=_cat(obs_a.tokenized_prompt, obs_b.tokenized_prompt),
            tokenized_prompt_mask=_cat(
                obs_a.tokenized_prompt_mask, obs_b.tokenized_prompt_mask
            ),
            token_ar_mask=_cat(obs_a.token_ar_mask, obs_b.token_ar_mask),
            token_loss_mask=_cat(obs_a.token_loss_mask, obs_b.token_loss_mask),
            pcd_xyz=_cat(obs_a.pcd_xyz, obs_b.pcd_xyz),
        )

    @staticmethod
    def _split_prefix_kv_halves(
        kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
        *,
        batch_size: int,
        packed: bool,
    ) -> tuple[
        dict[int, tuple[torch.Tensor, torch.Tensor]],
        dict[int, tuple[torch.Tensor, torch.Tensor]],
    ]:
        clean_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        aug_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for lyr, (k_t, v_t) in kv_map.items():
            if packed:
                n_half = k_t.shape[1] // 2
                clean_map[lyr] = (k_t[:, :n_half], v_t[:, :n_half])
                aug_map[lyr] = (k_t[:, n_half:], v_t[:, n_half:])
            else:
                clean_map[lyr] = (k_t[:batch_size], v_t[:batch_size])
                aug_map[lyr] = (k_t[batch_size:], v_t[batch_size:])
        return clean_map, aug_map

    def _compute_vl_consistency_sft(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        use_action_chunk_loss: bool,
        action_loss_mask: torch.Tensor | None,
        train: bool,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        drop_wrist: torch.Tensor | None = None,
        sample_loss_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute SFT loss with deep-layer V_pre consistency and/or base anchor.

        When ``cfg.aug_enabled`` is True, clean and appearance-perturbed views are
        concatenated along the batch dimension into a single ``2B`` forward pass
        through ``img`` and ``llm`` so every FSDP2 module executes once per step
        (safe under ``gradient_checkpointing=True`` and halves FSDP collectives).
        """
        cfg = self.vl_consistency_cfg
        if self._is_prefix_frozen() and (
            cfg.needs_prefix_kv or cfg.geom_anchor_enabled or cfg.repa_enabled
        ):
            raise ValueError(
                "VL consistency prefix KV/geometry/REPA alignment requires an unfrozen VLM prefix"
            )

        batch_size = actions.shape[0]
        device = actions.device
        clean_obs = model.preprocess_observation(
            observation, train=train, image_keys=self.image_keys, rng=rng
        )
        clean_obs = model._observation_to_dtype(clean_obs, self.embed_dtype)
        actions = actions.to(dtype=torch.float32)

        if noise is None:
            noise = torch.randn(
                actions.shape, device=device, dtype=torch.float32, generator=rng
            )
        else:
            noise = noise.to(dtype=torch.float32)
        if time is None:
            time = self._sample_flow_time(batch_size, device, torch.float32)
        else:
            time = time.to(dtype=torch.float32)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1.0 - time_expanded) * actions
        u_t = noise - actions

        clean_obs, prefix_wrist_dropped = self._maybe_apply_prefix_wrist_drop(
            clean_obs,
            train=train,
            rng=rng,
            drop_wrist=drop_wrist,
            time=time,
        )

        suffix_tokens, adarms_cond = self.embed_suffix(clean_obs, x_t, time)
        kv_layers = (
            cfg.target_layers(len(self.llm.layers)) if cfg.needs_prefix_kv else None
        )
        geom_layer = (
            cfg.geom_anchor_layer
            if cfg.geom_anchor_enabled
            else (cfg.repa_layer if cfg.repa_enabled else None)
        )
        if geom_layer is not None and not (0 <= geom_layer < len(self.llm.layers)):
            raise ValueError(
                f"Expected 0 <= hidden_align_layer < {len(self.llm.layers)}, "
                f"got {geom_layer}"
            )

        aug_active: torch.Tensor | None = None
        aug_indices: torch.Tensor | None = None
        n_aug = 0
        if cfg.aug_enabled:
            if cfg.aug_max_t is not None:
                aug_active = time <= float(cfg.aug_max_t)
                aug_indices = aug_active.nonzero(as_tuple=False).squeeze(-1)
                n_aug = int(aug_indices.numel())
            else:
                n_aug = batch_size

        if cfg.aug_enabled and n_aug > 0:
            src_obs = (
                clean_obs
                if aug_indices is None
                else self._slice_observation(clean_obs, aug_indices)
            )
            aug_images = apply_appearance_aug(
                src_obs.images,
                mode=cfg.aug_mode,
                strength=cfg.aug_strength,
                rng=rng,
                image_masks=src_obs.image_masks,
            )
            aug_obs = dataclass_replace(src_obs, images=aug_images)
            fwd_obs = self._concat_observations(clean_obs, aug_obs)
            aug_suffix = (
                suffix_tokens if aug_indices is None else suffix_tokens[aug_indices]
            )
            fwd_suffix = torch.cat((suffix_tokens, aug_suffix), dim=0)
            if adarms_cond is not None:
                aug_adarms = (
                    adarms_cond if aug_indices is None else adarms_cond[aug_indices]
                )
                fwd_adarms = torch.cat((adarms_cond, aug_adarms), dim=0)
            else:
                fwd_adarms = None
            fwd_time = torch.cat(
                (time, time if aug_indices is None else time[aug_indices]), dim=0
            )
        else:
            fwd_obs = clean_obs
            fwd_suffix = suffix_tokens
            fwd_adarms = adarms_cond
            fwd_time = time

        prefix_tokens, prefix_mask_fwd, prefix_layout = self.embed_prefix_with_layout(
            fwd_obs
        )
        prefix_mask_clean = prefix_mask_fwd[:batch_size]
        suffix_prefix_mask = (
            None
            if prefix_wrist_dropped
            else self._resolve_wrist_drop_mask(
                prefix_mask_clean,
                prefix_layout,
                train=train,
                rng=rng,
                drop_wrist=drop_wrist,
                time=time,
            )
        )
        if cfg.aug_enabled and n_aug > 0 and suffix_prefix_mask is not None:
            aug_spm = (
                suffix_prefix_mask
                if aug_indices is None
                else suffix_prefix_mask[aug_indices]
            )
            fwd_suffix_prefix_mask = torch.cat((suffix_prefix_mask, aug_spm), dim=0)
        else:
            fwd_suffix_prefix_mask = suffix_prefix_mask

        allow_full_valid_pack = bool(
            train and (cfg.time_gate_enabled or cfg.cads_enabled)
        )
        packed_prefix, packed_meta = self._maybe_prepare_packed_prefix(
            prefix_tokens,
            prefix_mask_fwd,
            suffix_len=fwd_suffix.shape[1],
            suffix_prefix_mask=fwd_suffix_prefix_mask,
            allow_full_valid=allow_full_valid_pack,
        )
        prefix_kv_grad_scale: torch.Tensor | None = None
        time_gate_mean: torch.Tensor | None = None
        if train and cfg.time_gate_enabled:
            prefix_kv_grad_scale, time_gate_mean = build_prefix_kv_grad_scale(
                fwd_time,
                prefix_length=prefix_tokens.shape[1],
                floor=cfg.vlm_time_gate_floor,
                power=cfg.vlm_time_gate_power,
                packed_meta=packed_meta,
            )
        prefix_v_cads_gamma: torch.Tensor | None = None
        cads_gamma_mean: torch.Tensor | None = None
        if train and cfg.cads_enabled:
            prefix_v_cads_gamma, cads_gamma_mean = build_prefix_v_cads_gamma(
                fwd_time,
                prefix_layout.image_slices,
                prefix_length=prefix_tokens.shape[1],
                max_gamma=cfg.cads_v_max_gamma,
                tau=cfg.cads_tau,
                packed_meta=packed_meta,
            )
        if packed_meta is not None:
            llm_out = self.llm(
                [packed_prefix, fwd_suffix],
                packed_prefix_metadata=packed_meta,
                adarms_cond=[None, fwd_adarms],
                return_prefix=False,
                return_prefix_kv_layers=kv_layers,
                return_prefix_hidden_layer=geom_layer,
                prefix_kv_grad_scale=prefix_kv_grad_scale,
                prefix_v_cads_gamma=prefix_v_cads_gamma,
            )
        else:
            force_eager_mod = (
                prefix_kv_grad_scale is not None or prefix_v_cads_gamma is not None
            )
            attn = self.prepare_attention(
                prefix_mask_fwd,
                suffix_len=fwd_suffix.shape[1],
                suffix_prefix_mask=fwd_suffix_prefix_mask,
                force_eager=force_eager_mod,
            )
            llm_out = self.llm(
                [prefix_tokens, fwd_suffix],
                positions=attn.positions,
                mask=attn.mask,
                flash_attention_metadata=attn.flash_attention_metadata,
                adarms_cond=[None, fwd_adarms],
                return_prefix=False,
                return_prefix_kv_layers=kv_layers,
                return_prefix_hidden_layer=geom_layer,
                prefix_kv_grad_scale=prefix_kv_grad_scale,
                prefix_v_cads_gamma=prefix_v_cads_gamma,
            )

        student_geom_h: torch.Tensor | None = None
        if kv_layers is not None and geom_layer is not None:
            (_, suffix_out_all), _, all_kv_map, student_geom_h = llm_out
        elif kv_layers is not None:
            (_, suffix_out_all), _, all_kv_map = llm_out
        elif geom_layer is not None:
            (_, suffix_out_all), _, student_geom_h = llm_out
            all_kv_map = None
        else:
            (_, suffix_out_all), _ = llm_out
            all_kv_map = None

        v_all = self.velocity_from_suffix(suffix_out_all[:, -self.action_horizon :])
        if cfg.aug_enabled and n_aug > 0:
            v_clean, v_aug = v_all[:batch_size], v_all[batch_size:]
            if all_kv_map is not None:
                if aug_indices is None:
                    clean_kv_map, aug_kv_map = self._split_prefix_kv_halves(
                        all_kv_map,
                        batch_size=batch_size,
                        packed=packed_meta is not None,
                    )
                    clean_kv_for_aug = clean_kv_map
                elif packed_meta is not None:
                    assert aug_active is not None
                    n_clean_toks = int(packed_meta.prefix_cu_seqlens[batch_size].item())
                    clean_kv_map = {
                        lyr: (k_t[:, :n_clean_toks], v_t[:, :n_clean_toks])
                        for lyr, (k_t, v_t) in all_kv_map.items()
                    }
                    aug_kv_map = {
                        lyr: (k_t[:, n_clean_toks:], v_t[:, n_clean_toks:])
                        for lyr, (k_t, v_t) in all_kv_map.items()
                    }
                    clean_p_rows = (
                        packed_meta.flat_valid_indices[:n_clean_toks]
                        // packed_meta.prefix_length
                    )
                    clean_active_tok_mask = aug_active[clean_p_rows]
                    clean_kv_for_aug = {
                        lyr: (
                            k_t[:, clean_active_tok_mask],
                            v_t[:, clean_active_tok_mask],
                        )
                        for lyr, (k_t, v_t) in clean_kv_map.items()
                    }
                else:
                    clean_kv_map = {
                        lyr: (k_t[:batch_size], v_t[:batch_size])
                        for lyr, (k_t, v_t) in all_kv_map.items()
                    }
                    aug_kv_map = {
                        lyr: (k_t[batch_size:], v_t[batch_size:])
                        for lyr, (k_t, v_t) in all_kv_map.items()
                    }
                    clean_kv_for_aug = {
                        lyr: (k_t[aug_indices], v_t[aug_indices])
                        for lyr, (k_t, v_t) in clean_kv_map.items()
                    }
            else:
                clean_kv_map, aug_kv_map, clean_kv_for_aug = None, None, None
        else:
            v_clean, v_aug = v_all, None
            clean_kv_map, aug_kv_map, clean_kv_for_aug = all_kv_map, None, None

        per_elem_clean = torch.square(v_clean - u_t)
        total_loss = self._reduce_sft_loss(
            per_elem_clean,
            use_action_chunk_loss,
            action_loss_mask,
            train=train,
            record_metrics=True,
            sample_loss_weight=sample_loss_weight,
        )
        vl_metrics: dict[str, torch.Tensor] = {
            "vl/clean_fm_loss": total_loss.detach(),
        }
        if time_gate_mean is not None:
            vl_metrics["vl/time_gate_mean"] = time_gate_mean
        if cads_gamma_mean is not None:
            vl_metrics["vl/cads_gamma_mean"] = cads_gamma_mean
        kv_mask = None if packed_meta is not None else prefix_mask_clean

        if cfg.base_anchor_enabled or cfg.geom_anchor_enabled or cfg.repa_enabled:
            teacher = self._get_vl_teacher(device)
            t_kv_layers = kv_layers if cfg.base_anchor_enabled else None
            t_stop_layer = (
                geom_layer
                if (
                    (cfg.geom_anchor_enabled or cfg.repa_enabled)
                    and not cfg.base_anchor_enabled
                )
                else None
            )
            with torch.no_grad():
                t_prefix, t_mask, _ = teacher.embed_prefix_with_layout(clean_obs)
                t_packed_meta = None
                if packed_meta is not None:
                    if n_aug == 0:
                        t_packed = t_prefix.reshape(-1, t_prefix.shape[-1])[
                            packed_meta.flat_valid_indices
                        ].unsqueeze(0)
                        t_packed_meta = packed_meta
                    else:
                        t_packed, t_packed_meta = teacher._maybe_prepare_packed_prefix(
                            t_prefix, t_mask, allow_full_valid=allow_full_valid_pack
                        )
                    assert t_packed is not None and t_packed_meta is not None
                    t_out = teacher.llm(
                        [t_packed, None],
                        packed_prefix_metadata=t_packed_meta,
                        return_prefix=False,
                        return_prefix_kv_layers=t_kv_layers,
                        return_prefix_hidden_layer=geom_layer,
                        stop_after_layer=t_stop_layer,
                    )
                else:
                    t_attn = teacher.prepare_attention(t_mask)
                    t_out = teacher.llm(
                        [t_prefix, None],
                        positions=t_attn.positions,
                        mask=t_attn.mask,
                        flash_attention_metadata=t_attn.flash_attention_metadata,
                        return_prefix=False,
                        return_prefix_kv_layers=t_kv_layers,
                        return_prefix_hidden_layer=geom_layer,
                        stop_after_layer=t_stop_layer,
                    )
            base_kv_map = None
            base_geom_h: torch.Tensor | None = None
            if t_kv_layers is not None and geom_layer is not None:
                _, _, base_kv_map, base_geom_h = t_out
            elif t_kv_layers is not None:
                _, _, base_kv_map = t_out
            elif geom_layer is not None:
                _, _, base_geom_h = t_out
            if cfg.base_anchor_enabled:
                assert clean_kv_map is not None and kv_layers is not None
                assert base_kv_map is not None
                base_loss, base_metrics = compute_prefix_base_direction_loss(
                    clean_kv_map,
                    base_kv_map,
                    kv_layers,
                    v_weight=cfg.base_v_anchor_weight,
                    k_weight=cfg.base_k_anchor_weight,
                    prefix_mask=kv_mask,
                )
                total_loss = total_loss + base_loss
                vl_metrics.update(base_metrics)
            if cfg.geom_anchor_enabled:
                assert student_geom_h is not None and base_geom_h is not None
                geom_loss, geom_metrics = compute_external_gram_geometry_loss(
                    student_geom_h,
                    base_geom_h,
                    prefix_layout.image_slices,
                    clean_obs.image_masks,
                    batch_size=batch_size,
                    student_packed_meta=packed_meta,
                    base_packed_meta=t_packed_meta,
                    pool_grid=cfg.geom_anchor_pool_grid,
                )
                total_loss = total_loss + float(cfg.geom_anchor_weight) * geom_loss
                vl_metrics.update(geom_metrics)
            if cfg.repa_enabled:
                assert (
                    student_geom_h is not None
                    and base_geom_h is not None
                    and self.repa_proj is not None
                )
                repa_loss, repa_metrics = compute_external_repa_loss(
                    student_geom_h,
                    base_geom_h,
                    self.repa_proj,
                    prefix_layout.image_slices,
                    clean_obs.image_masks,
                    batch_size=batch_size,
                    student_packed_meta=packed_meta,
                    base_packed_meta=t_packed_meta,
                )
                total_loss = total_loss + float(cfg.repa_weight) * repa_loss
                vl_metrics.update(repa_metrics)

        if cfg.aug_enabled:
            if aug_active is not None:
                vl_metrics["vl/aug_active_frac"] = aug_active.float().mean().detach()
            if n_aug > 0:
                assert v_aug is not None
                v_clean_sub = v_clean if aug_indices is None else v_clean[aug_indices]
                time_sub = time if aug_indices is None else time[aug_indices]
                u_t_sub = u_t if aug_indices is None else u_t[aug_indices]
                per_elem_clean_sub = (
                    per_elem_clean
                    if aug_indices is None
                    else per_elem_clean[aug_indices]
                )
                action_loss_mask_sub = (
                    action_loss_mask
                    if (aug_indices is None or action_loss_mask is None)
                    else torch.as_tensor(action_loss_mask, device=device)[aug_indices]
                )
                kv_mask_aug = (
                    None
                    if packed_meta is not None
                    else (
                        prefix_mask_clean
                        if aug_indices is None
                        else prefix_mask_clean[aug_indices]
                    )
                )
                if cfg.aug_v_weight > 0.0:
                    assert (
                        clean_kv_for_aug is not None
                        and aug_kv_map is not None
                        and kv_layers is not None
                    )
                    v_aug_loss, v_aug_metrics = compute_prefix_v_consistency_loss(
                        clean_kv_for_aug,
                        aug_kv_map,
                        kv_layers,
                        rel_mse_weight=cfg.aug_v_rel_mse_weight,
                        centered=cfg.aug_v_centered,
                        var_weight=cfg.aug_v_var_weight,
                        prefix_mask=kv_mask_aug,
                    )
                    total_loss = total_loss + float(cfg.aug_v_weight) * v_aug_loss
                    vl_metrics.update(v_aug_metrics)
                if cfg.aug_act_weight > 0.0:
                    clean_sample_losses = None
                    if cfg.aug_act_conf_tau > 0.0:
                        clean_sample_losses = reduce_per_sample_action_loss(
                            per_elem_clean_sub.detach().float(),
                            use_action_chunk_loss=use_action_chunk_loss,
                            action_chunk=self.action_chunk,
                            action_env_dim=self.action_env_dim,
                            action_loss_mask=action_loss_mask_sub,
                        )
                        vl_metrics["vl/act_aug_conf_mean_weight"] = (
                            torch.exp(
                                -clean_sample_losses / float(cfg.aug_act_conf_tau)
                            )
                            .mean()
                            .detach()
                        )
                    act_aug_loss = compute_time_weighted_velocity_consistency_loss(
                        v_aug,
                        v_clean_sub,
                        time_sub,
                        time_mode=cfg.aug_act_time_mode,
                        ode_sigma=cfg.aug_act_ode_sigma,
                        low_t_cutoff=cfg.aug_act_low_t_cutoff,
                        low_t_boost=cfg.aug_act_low_t_boost,
                        clean_sample_losses=clean_sample_losses,
                        conf_tau=cfg.aug_act_conf_tau,
                        use_action_chunk_loss=use_action_chunk_loss,
                        action_chunk=self.action_chunk,
                        action_env_dim=self.action_env_dim,
                        action_loss_mask=action_loss_mask_sub,
                    )
                    total_loss = total_loss + float(cfg.aug_act_weight) * act_aug_loss
                    vl_metrics["vl/act_aug_loss"] = act_aug_loss.detach()
                if cfg.aug_fm_weight > 0.0:
                    per_elem_aug = torch.square(v_aug - u_t_sub)
                    sample_weight_sub = (
                        sample_loss_weight
                        if (aug_indices is None or sample_loss_weight is None)
                        else torch.as_tensor(sample_loss_weight, device=device)[
                            aug_indices
                        ]
                    )
                    aug_fm_loss = self._reduce_sft_loss(
                        per_elem_aug,
                        use_action_chunk_loss,
                        action_loss_mask_sub,
                        train=train,
                        record_metrics=False,
                        sample_loss_weight=sample_weight_sub,
                    )
                    total_loss = total_loss + float(cfg.aug_fm_weight) * aug_fm_loss
                    vl_metrics["vl/fm_aug_loss"] = aug_fm_loss.detach()
            else:
                zero = torch.zeros((), device=device, dtype=torch.float32)
                if cfg.aug_v_weight > 0.0:
                    vl_metrics["vl/v_aug_loss"] = zero
                    vl_metrics["vl/v_aug_cos"] = zero
                    vl_metrics["vl/v_aug_rel_mse"] = zero
                    if cfg.aug_v_centered:
                        vl_metrics["vl/v_aug_std_ratio"] = zero
                if cfg.aug_act_weight > 0.0:
                    if cfg.aug_act_conf_tau > 0.0:
                        vl_metrics["vl/act_aug_conf_mean_weight"] = zero
                    vl_metrics["vl/act_aug_loss"] = zero
                if cfg.aug_fm_weight > 0.0:
                    vl_metrics["vl/fm_aug_loss"] = zero

        self._last_vl_consistency_metrics = vl_metrics
        return total_loss, per_elem_clean

    def _sft_forward_with_rlt_prefix(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VLA loss while retaining the prefix hidden states for RLT."""
        batch_size = actions.shape[0]
        device = actions.device

        observation = model.preprocess_observation(observation, train=train)
        observation = model._observation_to_dtype(observation, self.embed_dtype)
        actions = actions.to(dtype=torch.float32)
        dtype = actions.dtype

        noise = torch.randn(actions.shape, device=device, dtype=dtype)
        time = (
            torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
            .sample((batch_size,))
            .to(device=device, dtype=dtype)
        )
        time = time * 0.999 + 0.001
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask = self.embed_prefix(observation)
        suffix_tokens, adarms_cond = self.embed_suffix(observation, x_t, time)
        attention = self.prepare_attention(
            prefix_mask, suffix_len=suffix_tokens.shape[1]
        )

        prefix_out, suffix_out = self.llm(
            [prefix_tokens, suffix_tokens],
            positions=attention.positions,
            mask=attention.mask,
            flash_attention_metadata=attention.flash_attention_metadata,
            adarms_cond=[None, adarms_cond],
            prefix_requires_grad=False,
        )[0]
        v_t = self.velocity_from_suffix(suffix_out[:, -self.action_horizon :])
        loss = torch.square(v_t - u_t)
        prefix_out, prefix_mask = self._select_rlt_prefix_embeddings(
            prefix_out.detach(), prefix_mask, observation.tokenized_prompt
        )
        return loss, prefix_out, prefix_mask

    def sft_forward(
        self,
        data: Any = None,
        use_action_chunk_loss: bool = False,
        train: bool = True,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        return_loss_statistics: bool = False,
        loss_statistic_slices: tuple[slice, ...] = (slice(None),),
        car_only: bool = False,
        car_step: int = 0,
        vlm_ce_data: Any = None,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor] | tuple[torch.Tensor, dict[str, float]]:
        """Flow-matching SFT loss. Shared by SFT, DAgger, and PPO co-train."""
        del kwargs
        if car_only:
            return self.compute_car_loss(step=int(car_step), device=self.device)
        observation, actions = self._unpack_sft_batch(data)
        action_loss_mask = (
            data.get("action_loss_mask") if isinstance(data, dict) else None
        )
        sample_loss_weight = (
            data.get("sample_loss_weight") if isinstance(data, dict) else None
        )
        observation = self._observation_to_device(observation)
        actions = self._actions_to_device(actions)
        vlm_ce_weight = self._get_vlm_ce_weight()
        if not self.rlt_cfg.use_rlt:
            sample_kwargs = {}
            if noise is not None:
                sample_kwargs["noise"] = noise
            if time is not None:
                sample_kwargs["time"] = time
            vl_cfg = getattr(self, "vl_consistency_cfg", None)
            if train and vl_cfg is not None and vl_cfg.enabled:
                if self._semantic_motor_enabled():
                    raise NotImplementedError(
                        "VL consistency is not yet supported together with "
                        "semantic_motor_enabled=True."
                    )
                loss, per_element_loss = self._compute_vl_consistency_sft(
                    observation,
                    actions,
                    use_action_chunk_loss=use_action_chunk_loss,
                    action_loss_mask=action_loss_mask,
                    train=train,
                    sample_loss_weight=sample_loss_weight,
                    **sample_kwargs,
                )
            else:
                self._last_vl_consistency_metrics = None
                per_element_loss = self.compute_loss(
                    observation, actions, train=train, **sample_kwargs
                )
                loss = self._reduce_sft_loss(
                    per_element_loss,
                    use_action_chunk_loss,
                    action_loss_mask,
                    train=train,
                    sample_loss_weight=sample_loss_weight,
                )
            vlm_ce_metrics: dict[str, torch.Tensor] | None = None
            if train and vlm_ce_data is not None and vlm_ce_weight > 0.0:
                if self._semantic_motor_enabled():
                    raise NotImplementedError(
                        "VLM CE co-training is not supported together with "
                        "semantic_motor_enabled=True."
                    )
                fm_loss_detached = loss.detach()
                vlm_ce_loss, vlm_ce_metrics = self.compute_vlm_ce_loss(vlm_ce_data)
                weighted_ce = vlm_ce_weight * vlm_ce_loss
                loss = loss + weighted_ce
                vlm_ce_metrics["vlm_ce_weighted_loss"] = weighted_ce.detach()
                vlm_ce_metrics["fm_loss"] = fm_loss_detached
            if not return_loss_statistics:
                if vlm_ce_metrics is not None:
                    return {"loss": loss, **vlm_ce_metrics}
                return loss
            with torch.no_grad():
                values = per_element_loss.detach().double()
                mask = (
                    torch.ones_like(values, dtype=torch.bool)
                    if action_loss_mask is None
                    else action_loss_mask.to(device=values.device, dtype=torch.bool)
                )
                if use_action_chunk_loss:
                    horizon = self.action_chunk or values.shape[1]
                    dimensions = self.action_env_dim or values.shape[-1]
                    values = values[:, :horizon, :dimensions]
                    mask = mask[:, :horizon, :dimensions]
                statistics = []
                for component in loss_statistic_slices:
                    weights = mask[..., component]
                    counts = weights.sum(dim=(-2, -1))
                    sums = (
                        values[..., component]
                        .masked_fill(~weights, 0)
                        .sum(dim=(-2, -1))
                    )
                    statistics.append(
                        torch.stack(
                            (sums / counts.clamp_min(1), counts > 0, counts), dim=-1
                        )
                    )
            output = {
                "loss": loss,
                "loss_statistics": torch.stack(statistics, dim=1),
            }
            if getattr(self, "_last_consft_metrics", None):
                output.update(self._last_consft_metrics)
            if getattr(self, "_last_wrist_drop_metrics", None):
                output.update(self._last_wrist_drop_metrics)
            if getattr(self, "_last_vl_consistency_metrics", None):
                output.update(self._last_vl_consistency_metrics)
            if vlm_ce_metrics is not None:
                output.update(vlm_ce_metrics)
            return output

        vl_cfg = getattr(self, "vl_consistency_cfg", None)
        if self._semantic_motor_enabled():
            raise NotImplementedError(
                "semantic_motor_enabled=True is not supported together with RLT (use_rlt=True)."
            )
        if train and vlm_ce_data is not None and vlm_ce_weight > 0.0:
            raise NotImplementedError(
                "VLM CE co-training is not supported together with RLT (use_rlt=True)."
            )
        if train and vl_cfg is not None and vl_cfg.enabled:
            raise NotImplementedError(
                "VL consistency is not supported together with RLT (use_rlt=True)."
            )
        per_element_loss, prefix_output, prefix_mask = (
            self._sft_forward_with_rlt_prefix(observation, actions, train=train)
        )
        vla_loss = self._reduce_sft_loss(
            per_element_loss,
            use_action_chunk_loss,
            action_loss_mask,
            train=train,
            sample_loss_weight=sample_loss_weight,
        )
        rlt_loss, _ = self._rlt_forward(prefix_output, prefix_mask)
        output = {
            "loss": rlt_loss + self.rlt_cfg.rlt_alpha * vla_loss,
            "vla_loss": vla_loss,
            "rlt_loss": rlt_loss,
        }
        if getattr(self, "_last_consft_metrics", None):
            output.update(self._last_consft_metrics)
        return output

    def freeze_vlm(self, freeze_action_expert: bool = False) -> int:
        """Freeze PaliGemma (vision + LLM expert-0). Optionally freeze expert-1.

        OpenPI also puts the frozen paligemma trunk in ``eval()``.
        """
        self.img.eval()
        frozen = 0
        for p in self.img.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += 1
        llm = self.llm
        for p in llm.embedder.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += 1
        expert_ids = (0, 1) if freeze_action_expert else (0,)
        for block in llm.layers:
            for expert_id in expert_ids:
                for sub in (
                    block.pre_attention_norms[expert_id],
                    block.pre_ffw_norms[expert_id],
                    block.mlps[expert_id],
                ):
                    for p in sub.parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen += 1
                attn = block.attn
                for proj_list in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                    proj = proj_list[expert_id]
                    if proj is None:
                        continue
                    for p in proj.parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen += 1
        for expert_id in expert_ids:
            if llm.final_norms[expert_id] is not None:
                for p in llm.final_norms[expert_id].parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
        if freeze_action_expert:
            for name in (
                "action_in_proj",
                "action_out_proj",
                "state_proj",
                "action_time_mlp_in",
                "action_time_mlp_out",
                "time_mlp_in",
                "time_mlp_out",
            ):
                module = getattr(self, name, None)
                if module is None:
                    continue
                for p in module.parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
        self._prefix_params_cache = None
        return frozen

    def freeze_vlm_layers(
        self,
        layer_indices: Sequence[int],
        *,
        freeze_embedder: bool = False,
        freeze_final_norm: bool = False,
    ) -> int:
        """Freeze selected PaliGemma (expert-0) LLM layers while leaving expert-1 trainable."""
        llm = self.llm
        num_layers = len(llm.layers)
        frozen = 0
        if freeze_embedder:
            for p in llm.embedder.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += 1
        seen_layers: set[int] = set()
        for raw_idx in layer_indices:
            layer_idx = int(raw_idx)
            if not (0 <= layer_idx < num_layers):
                raise ValueError(
                    f"VLM layer index {layer_idx} out of range [0, {num_layers})."
                )
            if layer_idx in seen_layers:
                continue
            seen_layers.add(layer_idx)
            block = llm.layers[layer_idx]
            for sub in (
                block.pre_attention_norms[0],
                block.pre_ffw_norms[0],
                block.mlps[0],
            ):
                for p in sub.parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
            attn = block.attn
            for proj_list in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                proj = proj_list[0]
                if proj is None:
                    continue
                for p in proj.parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
        if freeze_final_norm and llm.final_norms[0] is not None:
            for p in llm.final_norms[0].parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += 1
        self._prefix_params_cache = None
        return frozen

    def has_ae_lowrank_init(self) -> bool:
        return self._ae_refs.get("w_init") is not None

    def _get_ae_base_weights(self) -> dict[int, dict[str, torch.Tensor]]:
        cached = self._ae_refs.get("w_base")
        if cached is not None:
            return cached
        start_layer = int(self.ae_lowrank_cfg.ae_lowrank_start_layer)
        w_base = load_ae_base_weights(
            self.ae_lowrank_cfg.ae_lowrank_base_ckpt,
            len(self.llm.layers),
            start_layer=start_layer,
        )
        self._ae_refs["w_base"] = w_base
        return w_base

    @staticmethod
    def _ensure_root_fsdp_initialized(root_fsdp: nn.Module | None) -> None:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        if isinstance(root_fsdp, FSDP) and getattr(root_fsdp, "_is_root", None) is None:
            # Initialize root FSDP before summoning any child FSDP layer so
            # PyTorch marks child layers `_is_root=False` instead of `True`.
            with FSDP.summon_full_params(root_fsdp, writeback=False, recurse=False):
                pass

    @staticmethod
    def _ae_layer_params(
        blk: nn.Module, *, mlp_only: bool = False
    ) -> tuple[tuple[str, nn.Parameter], ...]:
        if mlp_only:
            return (
                ("w_linear", blk.mlps[1].w_linear),
                ("w_gating", blk.mlps[1].w_gating),
            )
        return (
            ("q_proj", blk.attn.q_proj[1].weight),
            ("k_proj", blk.attn.k_proj[1].weight),
            ("v_proj", blk.attn.v_proj[1].weight),
            ("o_proj", blk.attn.o_proj[1].weight),
            ("w_linear", blk.mlps[1].w_linear),
            ("w_gating", blk.mlps[1].w_gating),
        )

    @torch.no_grad()
    def snapshot_ae_lowrank_init(
        self,
        device: torch.device | None = None,
        root_fsdp: nn.Module | None = None,
    ) -> None:
        """Snapshot initial Action Expert 2D weights onto CPU for proximal contraction."""
        del device
        from contextlib import nullcontext

        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        self._ensure_root_fsdp_initialized(root_fsdp)
        start_layer = int(self.ae_lowrank_cfg.ae_lowrank_start_layer)
        w_base = self._get_ae_base_weights()
        w_init: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx, layer in enumerate(self.llm.layers):
            if layer_idx < start_layer:
                continue
            is_fsdp = isinstance(layer, FSDP)
            ctx = (
                FSDP.summon_full_params(layer, writeback=False, recurse=False)
                if is_fsdp
                else nullcontext()
            )
            with ctx:
                blk = layer.module if is_fsdp else layer
                layer_init: dict[str, torch.Tensor] = {}
                for k, p in self._ae_layer_params(blk):
                    full_t = _read_full_tensor(p.data).detach().float().clone().cpu()
                    if full_t.shape != w_base[layer_idx][k].shape:
                        raise ValueError(
                            f"Shape mismatch at L{layer_idx}.{k}: "
                            f"model={tuple(full_t.shape)} vs base={tuple(w_base[layer_idx][k].shape)}"
                        )
                    layer_init[k] = full_t
                w_init[layer_idx] = layer_init
        self._ae_refs["w_init"] = w_init

    @torch.no_grad()
    def apply_ae_lowrank(
        self,
        device: torch.device | int | str,
        step: int = 0,
        root_fsdp: nn.Module | None = None,
    ) -> dict[str, float]:
        """Apply proximal contraction + sharded Gram-eigh rank-r projection to AE 2D weights.

        When ``torch.distributed`` is initialized with ``world_size > 1``, projected
        layers are sharded across ranks ``0..min(world_size, num_proj_layers)-1``,
        computed in parallel, and globally broadcast so every rank across all FSDP
        replica groups receives bit-identical weights.
        """
        del step
        import time as _time
        from contextlib import nullcontext

        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        if int(self.ae_lowrank_cfg.ae_lowrank_every) <= 0:
            return {}

        if isinstance(device, int):
            dev_type = self.device.type if self.device.type != "cpu" else "cuda"
            device = torch.device(dev_type, device)
        else:
            device = torch.device(device)

        self._ensure_root_fsdp_initialized(root_fsdp)
        w_base = self._get_ae_base_weights()
        if self._ae_refs.get("w_init") is None:
            self.snapshot_ae_lowrank_init(device, root_fsdp=root_fsdp)
        w_init = self._ae_refs["w_init"]

        rank = int(self.ae_lowrank_cfg.ae_lowrank_rank)
        shrink = float(self.ae_lowrank_cfg.ae_prox_shrink)
        start_layer = int(self.ae_lowrank_cfg.ae_lowrank_start_layer)
        mlp_only = bool(self.ae_lowrank_cfg.ae_lowrank_mlp_only)
        proj_2d_keys = (
            ("w_linear",)
            if mlp_only
            else ("q_proj", "k_proj", "v_proj", "o_proj", "w_linear")
        )
        proj_layer_indices = list(range(start_layer, len(self.llm.layers)))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = _time.perf_counter()

        if not proj_layer_indices:
            return {
                "ae_proj/wall_s": 0.0,
                "ae_proj/layers": 0.0,
            }

        is_dist = (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        dist_rank = torch.distributed.get_rank() if is_dist else 0
        world_size = torch.distributed.get_world_size() if is_dist else 1

        # Phase 1: gather full tensors for each rank's owned layers.
        owned_inputs: dict[int, dict[str, torch.Tensor]] = {}
        for idx, layer_idx in enumerate(proj_layer_indices):
            owner = idx % world_size
            layer = self.llm.layers[layer_idx]
            is_fsdp = isinstance(layer, FSDP)
            ctx = (
                FSDP.summon_full_params(layer, writeback=False, recurse=False)
                if is_fsdp
                else nullcontext()
            )
            with ctx:
                blk = layer.module if is_fsdp else layer
                params = self._ae_layer_params(blk, mlp_only=mlp_only)
                # DTensor full_tensor() is collective; evaluate on all ranks when present.
                has_dtensor = any(hasattr(p.data, "full_tensor") for _, p in params)
                if has_dtensor or dist_rank == owner:
                    layer_tensors: dict[str, torch.Tensor] = {}
                    for key, param in params:
                        full_t = _read_full_tensor(param.data)
                        if dist_rank == owner:
                            layer_tensors[key] = full_t.to(
                                device=device, dtype=torch.float32
                            )
                    if dist_rank == owner:
                        owned_inputs[layer_idx] = layer_tensors

        # Phase 2: compute Gram-eigh projections in parallel on owner ranks (zero .item() syncs).
        owned_outputs: dict[int, dict[str, torch.Tensor]] = {}
        # [sum_rb_l0_9, cnt_l0_9, sum_rb_l10_17, cnt_l10_17, sum_ri_l10_17, cnt_ri_l10_17]
        stats = torch.zeros(6, device=device, dtype=torch.float64)
        for layer_idx, layer_inputs in owned_inputs.items():
            wb_dict = w_base[layer_idx]
            wi_dict = w_init[layer_idx]
            out_dict: dict[str, torch.Tensor] = {}
            for key in proj_2d_keys:
                w_cur = layer_inputs[key]
                wb = wb_dict[key].to(device=device, dtype=torch.float32)
                wi = wi_dict[key].to(device=device, dtype=torch.float32)
                w_new = project_ae_lowrank_prox_2d(
                    w_cur, wb, wi, rank=rank, shrink=shrink
                )
                out_dict[key] = w_new
                rb = (w_new - wb).norm().to(torch.float64) / (
                    wb.norm().to(torch.float64) + 1e-12
                )
                if layer_idx < 10:
                    stats[0] += rb
                    stats[1] += 1.0
                else:
                    ri = (w_new - wi).norm().to(torch.float64) / (
                        wi.norm().to(torch.float64) + 1e-12
                    )
                    stats[2] += rb
                    stats[3] += 1.0
                    stats[4] += ri
                    stats[5] += 1.0

            w_gate_cur = layer_inputs["w_gating"]
            wb_gate = wb_dict["w_gating"].to(device=device, dtype=torch.float32)
            wi_gate = wi_dict["w_gating"].to(device=device, dtype=torch.float32)
            updated_slices = []
            for s_idx in range(w_gate_cur.shape[0]):
                w_new_s = project_ae_lowrank_prox_2d(
                    w_gate_cur[s_idx],
                    wb_gate[s_idx],
                    wi_gate[s_idx],
                    rank=rank,
                    shrink=shrink,
                )
                updated_slices.append(w_new_s)
                rb = (w_new_s - wb_gate[s_idx]).norm().to(torch.float64) / (
                    wb_gate[s_idx].norm().to(torch.float64) + 1e-12
                )
                if layer_idx < 10:
                    stats[0] += rb
                    stats[1] += 1.0
                else:
                    ri = (w_new_s - wi_gate[s_idx]).norm().to(torch.float64) / (
                        wi_gate[s_idx].norm().to(torch.float64) + 1e-12
                    )
                    stats[2] += rb
                    stats[3] += 1.0
                    stats[4] += ri
                    stats[5] += 1.0
            out_dict["w_gating"] = torch.stack(updated_slices, dim=0)
            owned_outputs[layer_idx] = out_dict

        # Phase 3: globally broadcast each projected weight in param.dtype and write back.
        for idx, layer_idx in enumerate(proj_layer_indices):
            owner = idx % world_size
            layer = self.llm.layers[layer_idx]
            is_fsdp = isinstance(layer, FSDP)
            ctx = (
                FSDP.summon_full_params(layer, writeback=True, recurse=False)
                if is_fsdp
                else nullcontext()
            )
            wb_dict = w_base[layer_idx]
            with ctx:
                blk = layer.module if is_fsdp else layer
                for key, param in self._ae_layer_params(blk, mlp_only=mlp_only):
                    target_dtype = param.dtype
                    if dist_rank == owner:
                        buf = (
                            owned_outputs[layer_idx][key]
                            .to(device=device, dtype=target_dtype)
                            .contiguous()
                        )
                    else:
                        buf = torch.empty(
                            wb_dict[key].shape, device=device, dtype=target_dtype
                        )
                    if is_dist:
                        torch.distributed.broadcast(buf, src=owner)
                    _write_full_tensor(param, buf)

        # Phase 4: single reduction + host transfer for metrics.
        if is_dist:
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
        sum_rb0, cnt0, sum_rb10, cnt10, sum_ri10, cnt_ri10 = stats.cpu().tolist()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = _time.perf_counter() - t0
        result: dict[str, float] = {
            "ae_proj/wall_s": float(wall_s),
            "ae_proj/layers": float(len(proj_layer_indices)),
        }
        if cnt0 > 0:
            result["ae_proj/rel_drift_base_l0_9"] = float(sum_rb0 / cnt0)
        if cnt10 > 0:
            result["ae_proj/rel_drift_base_l10_17"] = float(sum_rb10 / cnt10)
        if cnt_ri10 > 0:
            result["ae_proj/rel_drift_init_l10_17"] = float(sum_ri10 / cnt_ri10)
        return result

    def _load_car_anchor_cache(self) -> dict[str, Any]:
        """Lazily load and validate the offline CAR anchor cache onto CPU once."""
        if self._car_cache is not None:
            return self._car_cache
        cache_path = self.car_drop_cfg.car_anchor_cache_path
        if not cache_path:
            raise ValueError("CAR requires openpi.car_anchor_cache_path to be set")
        raw = torch.load(cache_path, map_location="cpu", weights_only=False)
        required_keys = (
            "kv_cache",
            "prefix_mask",
            "ext_mask",
            "wrist_mask",
            "lang_mask",
            "x_t",
            "time",
            "ref_mod_probs",
        )
        missing = [k for k in required_keys if k not in raw]
        if missing:
            raise KeyError(f"CAR anchor cache {cache_path} missing keys: {missing}")
        num_layers = len(self.llm.layers)
        if len(raw["kv_cache"]) != num_layers:
            raise ValueError(
                f"CAR anchor cache has {len(raw['kv_cache'])} layers, expected {num_layers}"
            )
        start_layer = int(self.car_drop_cfg.car_start_layer)
        if not (0 <= start_layer < num_layers):
            raise ValueError(
                f"car_start_layer={start_layer} out of range [0, {num_layers})"
            )
        ref_mod = {
            int(k): v.detach().float().cpu() for k, v in raw["ref_mod_probs"].items()
        }
        for layer_idx in range(start_layer, num_layers):
            if layer_idx not in ref_mod:
                raise KeyError(
                    f"CAR anchor cache {cache_path} missing ref_mod_probs for layer {layer_idx}"
                )
        ref_tok = None
        if raw.get("ref_tok_probs") is not None:
            ref_tok = {
                int(k): v.detach().float().cpu()
                for k, v in raw["ref_tok_probs"].items()
            }
        if self.car_drop_cfg.car_tok_weight > 0.0:
            if ref_tok is None or any(
                layer_idx not in ref_tok for layer_idx in range(start_layer, num_layers)
            ):
                raise KeyError(
                    f"car_tok_weight={self.car_drop_cfg.car_tok_weight} requires "
                    f"ref_tok_probs for layers {start_layer}..{num_layers - 1}"
                )
        cache = {
            "kv_cache": tuple(
                (k.detach().cpu(), v.detach().cpu()) for k, v in raw["kv_cache"]
            ),
            "prefix_mask": raw["prefix_mask"].detach().bool().cpu(),
            "ext_mask": raw["ext_mask"].detach().bool().cpu(),
            "wrist_mask": raw["wrist_mask"].detach().bool().cpu(),
            "lang_mask": raw["lang_mask"].detach().bool().cpu(),
            "x_t": raw["x_t"].detach().float().cpu(),
            "time": raw["time"].detach().float().cpu(),
            "state": (
                raw["state"].detach().float().cpu()
                if raw.get("state") is not None
                else None
            ),
            "ref_mod_probs": ref_mod,
            "ref_tok_probs": ref_tok,
        }
        self._car_cache = cache
        return cache

    def compute_car_loss(
        self,
        step: int,
        device: torch.device | int | str | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute differentiable late-layer Cross-Attention Routing (CAR) KL loss.

        Runs an AE-only suffix forward pass on a deterministic minibatch of
        offline-cached frozen-VLM KV states from unlabeled anchor frames, then
        penalizes modality routing KL divergence ``D_KL(P_ref || P_cur)`` across
        layers ``car_start_layer..num_layers - 1``.
        """
        if device is None:
            target_device = self.device
        elif isinstance(device, int):
            dev_type = self.device.type if self.device.type != "cpu" else "cuda"
            target_device = torch.device(dev_type, device)
        else:
            target_device = torch.device(device)

        cache = self._load_car_anchor_cache()
        num_frames = int(cache["prefix_mask"].shape[0])
        if num_frames <= 0:
            raise ValueError("CAR anchor cache contains 0 frames")

        batch_size = min(int(self.car_drop_cfg.car_batch_size), num_frames)
        step_idx = int(step) // max(1, int(self.car_drop_cfg.car_every))
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        start = ((step_idx + rank) * batch_size) % num_frames
        idx = torch.tensor(
            [(start + i) % num_frames for i in range(batch_size)], dtype=torch.long
        )

        kv_cache_mb = tuple(
            (
                k[idx].to(device=target_device, dtype=self.embed_dtype),
                v[idx].to(device=target_device, dtype=self.embed_dtype),
            )
            for k, v in cache["kv_cache"]
        )
        prefix_mask_mb = cache["prefix_mask"][idx].to(
            device=target_device, dtype=torch.bool
        )
        ext_mask_mb = cache["ext_mask"][idx].to(device=target_device, dtype=torch.bool)
        wrist_mask_mb = cache["wrist_mask"][idx].to(
            device=target_device, dtype=torch.bool
        )
        lang_mask_mb = cache["lang_mask"][idx].to(
            device=target_device, dtype=torch.bool
        )
        x_t_mb = cache["x_t"][idx].to(device=target_device, dtype=torch.float32)
        time_mb = cache["time"][idx].to(device=target_device, dtype=torch.float32)
        if cache["state"] is not None:
            state_mb = cache["state"][idx].to(device=target_device, dtype=torch.float32)
        else:
            state_mb = torch.zeros(
                (batch_size, self.action_dim),
                device=target_device,
                dtype=torch.float32,
            )
        stub_obs = model.Observation(images={}, image_masks={}, state=state_mb)

        start_layer = int(self.car_drop_cfg.car_start_layer)
        target_layers = set(range(start_layer, len(self.llm.layers)))
        _, prefix_attn_maps = self.run_suffix(
            stub_obs,
            x_t_mb,
            time_mb,
            kv_cache_mb,
            prefix_mask_mb,
            return_prefix_attn_layers=target_layers,
            return_prefix_attn_only=True,
        )

        layer_losses: list[torch.Tensor] = []
        ext_shares: list[torch.Tensor] = []
        wrist_shares: list[torch.Tensor] = []
        lang_shares: list[torch.Tensor] = []
        tok_weight = float(self.car_drop_cfg.car_tok_weight)
        ref_tok_map = cache["ref_tok_probs"] if tok_weight > 0.0 else None

        for layer_idx in sorted(target_layers):
            ref_mod_l = cache["ref_mod_probs"][layer_idx][idx].to(
                device=target_device, dtype=torch.float32
            )
            ref_tok_l = (
                ref_tok_map[layer_idx][idx].to(
                    device=target_device, dtype=torch.float32
                )
                if ref_tok_map is not None
                else None
            )
            layer_kl, layer_metrics = compute_modality_routing_kl(
                prefix_attn_maps[layer_idx],
                ext_mask_mb,
                wrist_mask_mb,
                lang_mask_mb,
                ref_mod_l,
                ref_tok_probs=ref_tok_l,
                tok_weight=tok_weight,
            )
            layer_losses.append(layer_kl)
            ext_shares.append(layer_metrics["ext_share"])
            wrist_shares.append(layer_metrics["wrist_share"])
            lang_shares.append(layer_metrics["lang_share"])

        mean_kl = torch.stack(layer_losses).mean()
        weighted_loss = float(self.car_drop_cfg.car_weight) * mean_kl
        stats = (
            torch.stack(
                (
                    mean_kl.detach(),
                    weighted_loss.detach(),
                    torch.stack(wrist_shares).mean(),
                    torch.stack(ext_shares).mean(),
                    torch.stack(lang_shares).mean(),
                )
            )
            .float()
            .cpu()
            .tolist()
        )
        car_metrics = {
            "car_loss": float(stats[0]),
            "car_weighted_loss": float(stats[1]),
            "car_wrist_share": float(stats[2]),
            "car_ext_share": float(stats[3]),
            "car_lang_share": float(stats[4]),
        }
        return weighted_loss, car_metrics

    def forward(self, forward_type: ForwardType = ForwardType.SFT, **kwargs):
        if forward_type != ForwardType.SFT:
            raise NotImplementedError(
                f"{type(self).__name__} only supports ForwardType.SFT; "
                f"got forward_type={forward_type!r}."
            )
        return self.sft_forward(**kwargs)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None, **kwargs
    ):
        """Enable gradient checkpointing for memory efficiency.

        Args:
            gradient_checkpointing_kwargs: Optional kwargs forwarded to the activation
                checkpoint. Currently honors ``use_reentrant`` (default ``False``), so
                the FSDP ``gradient_checkpointing_use_reentrant`` setting is respected.
        """
        kwargs = gradient_checkpointing_kwargs or {}
        use_reentrant = kwargs.get("use_reentrant", False)
        self.llm.gradient_checkpointing = True
        self.llm.gradient_checkpointing_use_reentrant = use_reentrant
        self.img.encoder.gradient_checkpointing = True
        self.img.encoder.gradient_checkpointing_use_reentrant = use_reentrant

    def gradient_checkpointing_disable(self, **kwargs):
        """Disable gradient checkpointing (used by the eval / no-recompute path)."""
        self.llm.gradient_checkpointing = False
        self.img.encoder.gradient_checkpointing = False
