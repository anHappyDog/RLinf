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

from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.utils.logging import get_logger

_FULL_WEIGHTS_CANDIDATES = (
    "actor/model_state_dict/full_weights.pt",
    "model_state_dict/full_weights.pt",
    "full_weights.pt",
)
_FSDP_WRAPPER_PREFIXES = (
    "_fsdp_wrapped_module.",
    "_orig_mod.",
    "module.",
)


def resolve_gr00t_full_weights(model_path: Path) -> Path | None:
    """Resolve an RLinf FSDP ``full_weights.pt`` file under a GR00T checkpoint."""
    if model_path.is_file() and model_path.name == "full_weights.pt":
        return model_path
    for rel in _FULL_WEIGHTS_CANDIDATES:
        candidate = model_path / rel
        if candidate.is_file():
            return candidate
    return None


def _strip_fsdp_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        clean_key = key
        changed = True
        while changed:
            changed = False
            for prefix in _FSDP_WRAPPER_PREFIXES:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
                    changed = True
        cleaned[clean_key] = value
    return cleaned


def _load_full_weights_state_dict(weights_path: Path) -> dict[str, torch.Tensor]:
    try:
        raw = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected state_dict mapping in {weights_path}, got {type(raw).__name__}"
        )
    return _strip_fsdp_prefixes(raw)


def get_model(cfg: DictConfig, torch_dtype=torch.bfloat16):
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from transformers import AutoConfig, AutoModel

    AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
    AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)

    logger = get_logger()
    logger.info(
        "Successfully registered custom architecture Gr00tN1d7, authentication passed!"
    )

    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EmbodimentTag",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EmbodimentTag",
    )
    Patcher.apply()

    from gr00t.data.embodiment_tags import EmbodimentTag

    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        GR00T_N1_7_ForRLActionPrediction,
    )
    from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

    embodiment_tag_by_cfg = {
        "libero_sim": EmbodimentTag.LIBERO_SIM,  # N1.7 specific change
        "libero_panda": EmbodimentTag.LIBERO_PANDA,
        "libero_franka": EmbodimentTag.LIBERO_FRANKA,
        "isaaclab_franka": EmbodimentTag.ISAACLAB_FRANKA,
        "maniskill_widowx": EmbodimentTag.MANISKILL_WIDOWX,
        "robocasa_panda_omron": EmbodimentTag.ROBOCASA_PANDA_OMRON,
        "gr1": EmbodimentTag.GR1,
        "behavior_r1_pro": EmbodimentTag.BEHAVIOR_R1_PRO,
        "new_embodiment": EmbodimentTag.NEW_EMBODIMENT,
        "so101": EmbodimentTag.NEW_EMBODIMENT,
        "so100": EmbodimentTag.NEW_EMBODIMENT,
    }
    emb_tag = embodiment_tag_by_cfg.get(cfg.embodiment_tag)
    if emb_tag is None:
        raise ValueError(
            f"Invalid or unsupported embodiment tag: {cfg.embodiment_tag}. "
            f"Supported tags are: {list(embodiment_tag_by_cfg.keys())}."
        )

    model_path = Path(cfg.model_path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    full_weights_path = resolve_gr00t_full_weights(model_path)
    config_root = (
        model_path / "actor"
        if (model_path / "actor" / "config.json").is_file()
        else model_path
    )
    config = Gr00tN1d7Config.from_pretrained(str(config_root))

    training_mode = cfg.get("training_mode", "rl")
    if training_mode not in {"rl", "sft", "eval"}:
        raise ValueError(
            f"Expected GR00T training_mode 'rl', 'sft', or 'eval', got {training_mode!r}"
        )
    init_backbone_from_config = bool(cfg.get("init_backbone_from_config", False))
    if init_backbone_from_config and training_mode == "rl":
        raise ValueError("Config-only GR00T backbone initialization is SFT/eval-only")
    if training_mode in {"sft", "eval"}:
        if cfg.rl_head_config.add_value_head:
            raise ValueError(
                "GR00T SFT/eval requires rl_head_config.add_value_head=False"
            )
    if training_mode == "sft":
        sft_cfg = cfg.sft
        for name in (
            "tune_llm",
            "tune_visual",
            "tune_projector",
            "tune_diffusion_model",
            "tune_vlln",
        ):
            setattr(config, name, bool(sft_cfg[name]))
        config.state_dropout_prob = float(sft_cfg.get("state_dropout_prob", 0.0))

    _action_dim = cfg.get("action_dim")
    if _action_dim is not None:
        config.action_dim = int(_action_dim)

    backbone_model_path = OmegaConf.select(cfg, "backbone_model_path", default=None)
    processor_options: dict[str, Any] = {}
    if training_mode in {"sft", "eval"}:
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
            Gr00tN1d7Processor,
        )

        from rlinf.data.datasets.gr00t.sft import (
            DEFAULT_GR00T_IMAGE_SIZE,
            canonical_processor_kwargs,
        )

        sft_cfg = OmegaConf.select(cfg, "sft", default=None) or {}
        image_target_size = int(
            sft_cfg.get("image_target_size", DEFAULT_GR00T_IMAGE_SIZE)
        )
        disable_processor_aug = bool(sft_cfg.get("disable_processor_aug", True))
        processor = Gr00tN1d7Processor(
            **canonical_processor_kwargs(
                model_path,
                backbone_model_path,
                action_dim=int(cfg.action_dim),
                action_horizon=int(cfg.num_action_chunks),
                image_target_size=image_target_size,
                disable_processor_aug=disable_processor_aug,
            )
        )
        if training_mode == "eval":
            processor.eval()
        processor_options = {
            "modality_config": processor.modality_configs,
            "modality_transform": processor,
        }

    if full_weights_path is not None:
        logger.info(
            "Loading GR00T-N1.7 from RLinf FSDP full_weights checkpoint: %s",
            full_weights_path,
        )
        model = GR00T_N1_7_ForRLActionPrediction(
            config=config,
            local_model_path=str(config_root),
            backbone_model_path=backbone_model_path,
            embodiment_tag=emb_tag,
            denoising_steps=cfg.denoising_steps,
            output_action_chunks=cfg.num_action_chunks,
            obs_converter_type=cfg.obs_converter_type,
            rl_head_config=cfg.rl_head_config,
            init_backbone_from_config=True,
            **processor_options,
        )
        state_dict = _load_full_weights_state_dict(full_weights_path)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"Incomplete GR00T FSDP checkpoint restore from {full_weights_path}: "
                f"missing={missing[:8]} (total={len(missing)}), "
                f"unexpected={unexpected[:8]} (total={len(unexpected)})"
            )
        model.checkpoint_loading_info = {
            "source": str(full_weights_path),
            "missing_keys": [],
            "unexpected_keys": [],
            "loaded_tensors": len(state_dict),
        }
    else:
        loaded = GR00T_N1_7_ForRLActionPrediction.from_pretrained(
            config=config,
            local_model_path=str(config_root),
            pretrained_model_name_or_path=str(config_root),
            backbone_model_path=backbone_model_path,
            torch_dtype=torch_dtype,
            embodiment_tag=emb_tag,
            denoising_steps=cfg.denoising_steps,
            output_action_chunks=cfg.num_action_chunks,
            obs_converter_type=cfg.obs_converter_type,
            rl_head_config=cfg.rl_head_config,
            init_backbone_from_config=init_backbone_from_config,
            output_loading_info=init_backbone_from_config,
            **processor_options,
        )
        if init_backbone_from_config:
            model, loading_info = loaded
            if (
                loading_info["missing_keys"]
                or loading_info["mismatched_keys"]
                or loading_info["error_msgs"]
            ):
                raise ValueError(
                    f"Incomplete GR00T SFT checkpoint restore: {loading_info}"
                )
            model.checkpoint_loading_info = loading_info
            logger.info("GR00T SFT whole-checkpoint loading info: %s", loading_info)
        else:
            model = loaded

    model.to(torch_dtype)
    if cfg.rl_head_config.add_value_head and hasattr(model.action_head, "value_head"):
        model.action_head.value_head._init_weights()

    if cfg.rl_head_config.disable_dropout:
        replace_dropout_with_identity(model)

    return model
