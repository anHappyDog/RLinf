#!/usr/bin/env python3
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

"""Build an offline CAR anchor cache from unlabeled real/OOD probe frames.

Computes frozen-VLM KV states using ``--reset-ckpt`` (matching Stage-2 frozen
VLM features) and reference late-layer cross-attention routing distributions
``ref_mod_probs`` / ``ref_tok_probs`` using ``--base-ckpt`` with zero action
labels required.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.utils._pytree import tree_map

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.data.datasets.openpi_official.image import (  # noqa: E402
    preprocess_molmo_image,
)
from rlinf.data.datasets.openpi_official.qtarget import (  # noqa: E402
    QtargetInputTransform,
)
from rlinf.models.embodiment.openpi import get_model  # noqa: E402
from rlinf.models.embodiment.openpi.car_drop import (  # noqa: E402
    extract_prefix_routing_distributions,
)
from rlinf.models.embodiment.openpi.modules import (  # noqa: E402
    model as openpi_model_mod,
)
from rlinf.models.embodiment.openpi.qtarget import load_qtarget_assets  # noqa: E402

DEFAULT_JOINT_RESET_QPOS = [0.0, -0.7, 0.0, -2.35619, 0.0, 1.57079, 0.0]
DEFAULT_OPEN_WIDTH_M = 0.084
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _read_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing probe image: {path}")
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _load_probe_entries(
    *,
    probe_manifest: Path | None,
    probe_frames_dir: Path | None,
    default_prompt: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Load unlabeled probe frames from PROBE_V2_FRAMES.json or a frame directory."""
    manifest_path = probe_manifest
    if manifest_path is None and probe_frames_dir is not None:
        candidate = probe_frames_dir / "PROBE_V2_FRAMES.json"
        if candidate.is_file():
            manifest_path = candidate

    if manifest_path is not None:
        manifest_path = manifest_path.expanduser().resolve()
        probe_data = json.loads(manifest_path.read_text())
        probe_root = manifest_path.parent
        defaults = probe_data.get("robot_state_defaults", {})
        entries: list[dict[str, Any]] = []
        for entry in probe_data["frames"]:
            raw_images = {
                slot: _read_rgb(probe_root / rel_path)
                for slot, rel_path in entry["images"].items()
            }
            entries.append(
                {
                    "id": str(entry.get("id", f"frame_{len(entries):04d}")),
                    "prompt": str(entry["prompt"]),
                    "qpos_width_m": float(
                        entry.get(
                            "qpos_width_m",
                            defaults.get("default_open_width_m", DEFAULT_OPEN_WIDTH_M),
                        )
                    ),
                    "raw_images": raw_images,
                }
            )
        return entries, defaults, str(manifest_path)

    if probe_frames_dir is None:
        raise ValueError("Provide either --probe-manifest or --probe-frames-dir")

    root = probe_frames_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Probe frames directory not found: {root}")
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    search_dirs = subdirs if subdirs else [root]
    entries = []
    for frame_dir in search_dirs:
        raw_images: dict[str, np.ndarray] = {}
        for slot in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb", "base_1_rgb"):
            for ext in IMAGE_EXTS:
                img_path = frame_dir / f"{slot}{ext}"
                if img_path.is_file():
                    raw_images[slot] = _read_rgb(img_path)
                    break
        if "base_0_rgb" not in raw_images:
            continue
        prompt_file = frame_dir / "prompt.txt"
        prompt = (
            prompt_file.read_text().strip()
            if prompt_file.is_file()
            else default_prompt
        )
        entries.append(
            {
                "id": frame_dir.name,
                "prompt": prompt,
                "qpos_width_m": DEFAULT_OPEN_WIDTH_M,
                "raw_images": raw_images,
            }
        )
    if not entries:
        raise ValueError(
            f"No probe frames found under {root} (expected PROBE_V2_FRAMES.json or "
            "subdirectories containing base_0_rgb.{png,jpg})."
        )
    return entries, {}, str(root)


def _build_state_inputs(
    state_mode: str, reset_qpos: list[float], open_width_m: float
) -> tuple[np.ndarray, np.ndarray]:
    if state_mode == "zero_state":
        return (
            np.array([0.0] * 7 + [open_width_m], dtype=np.float32),
            np.array([False] * 7 + [True], dtype=bool),
        )
    if state_mode == "reset_qpos":
        return (
            np.array([*reset_qpos, open_width_m], dtype=np.float32),
            np.ones(8, dtype=bool),
        )
    raise ValueError(f"Unsupported state_mode: {state_mode!r}")


def _load_pi05_model(
    model_dir: Path,
    *,
    assets: dict[str, Any],
    device: torch.device,
    is_base: bool,
) -> Any:
    norm = assets["normalization"]
    action_horizon = int(norm["action_horizon"])
    action_dim = int(norm["action_dim"])
    cfg = OmegaConf.create(
        {
            "model_path": str(model_dir),
            "precision": "bf16",
            "pi05": True,
            "action_dim": action_dim,
            "num_action_chunks": action_horizon,
            "num_steps": 10,
            "openpi": {
                "task": "sft" if is_base else "eval",
                "config_name": "molmobot_pickup",
                "action_horizon": action_horizon,
                "action_chunk": action_horizon,
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "use_wrist_image": True,
                "discrete_state_input": True,
                "max_token_len": 200,
                "attention_backend": "eager",
                "torch_compile": False,
            },
        }
    )
    model = get_model(cfg).to(device).eval()
    if is_base and assets.get("image_keys"):
        model.image_keys = tuple(assets["image_keys"])
    return model


def _build_input_transform(model: Any, assets: dict[str, Any]) -> QtargetInputTransform:
    from openpi.models.pi0_config import Pi0Config as OpenPiModelConfig

    transform_cfg = SimpleNamespace(
        model=OpenPiModelConfig(
            pi05=model.pi05,
            action_dim=model.action_dim,
            action_horizon=model.action_horizon,
            max_token_len=model.max_token_len,
            discrete_state_input=model._config.discrete_state_input,
        )
    )
    return QtargetInputTransform(transform_cfg, assets)


def _collate_observations(
    transformed_samples: list[dict[str, Any]], device: torch.device
) -> dict[str, Any]:
    return tree_map(
        lambda *vals: torch.as_tensor(np.stack(vals), device=device),
        *transformed_samples,
    )


@torch.no_grad()
def _extract_prefix_kv_and_masks(
    model: Any,
    transformed_samples: list[dict[str, Any]],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run VLM prefix forward in batches and return CPU bf16 KV cache + masks."""
    num_layers = len(model.llm.layers)
    kv_k_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    kv_v_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    prefix_masks: list[torch.Tensor] = []
    ext_masks: list[torch.Tensor] = []
    wrist_masks: list[torch.Tensor] = []
    lang_masks: list[torch.Tensor] = []
    states: list[torch.Tensor] = []

    for start in range(0, len(transformed_samples), batch_size):
        batch_dict = _collate_observations(
            transformed_samples[start : start + batch_size], device
        )
        obs = model._observation_to_device(batch_dict)
        obs = openpi_model_mod.preprocess_observation(
            obs, train=False, image_keys=model.image_keys
        )
        obs = openpi_model_mod._observation_to_dtype(obs, model.embed_dtype)
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(obs)
        prefix_attention = model.prepare_attention(prefix_mask)
        _, kv_cache = model.llm(
            [prefix_tokens, None],
            positions=prefix_attention.positions,
            mask=prefix_attention.mask,
            flash_attention_metadata=prefix_attention.flash_attention_metadata,
            return_prefix=False,
        )
        ext_m, wrist_m, lang_m = layout.modality_masks(prefix_mask)
        for layer_idx, (k_t, v_t) in enumerate(kv_cache):
            kv_k_chunks[layer_idx].append(k_t.detach().to(torch.bfloat16).cpu())
            kv_v_chunks[layer_idx].append(v_t.detach().to(torch.bfloat16).cpu())
        prefix_masks.append(prefix_mask.detach().bool().cpu())
        ext_masks.append(ext_m.detach().bool().cpu())
        wrist_masks.append(wrist_m.detach().bool().cpu())
        lang_masks.append(lang_m.detach().bool().cpu())
        states.append(obs.state.detach().float().cpu())

    return {
        "kv_cache": tuple(
            (torch.cat(kv_k_chunks[i], dim=0), torch.cat(kv_v_chunks[i], dim=0))
            for i in range(num_layers)
        ),
        "prefix_mask": torch.cat(prefix_masks, dim=0),
        "ext_mask": torch.cat(ext_masks, dim=0),
        "wrist_mask": torch.cat(wrist_masks, dim=0),
        "lang_mask": torch.cat(lang_masks, dim=0),
        "state": torch.cat(states, dim=0),
    }


@torch.no_grad()
def _extract_reference_routing(
    base_model: Any,
    *,
    kv_cache_cpu: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    prefix_mask_cpu: torch.Tensor,
    ext_mask_cpu: torch.Tensor,
    wrist_mask_cpu: torch.Tensor,
    lang_mask_cpu: torch.Tensor,
    state_cpu: torch.Tensor,
    x_t_cpu: torch.Tensor,
    time_cpu: torch.Tensor,
    car_start_layer: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run base AE suffix forward to record reference routing probs for L_start..end."""
    num_layers = len(base_model.llm.layers)
    target_layers = set(range(car_start_layer, num_layers))
    mod_chunks: dict[int, list[torch.Tensor]] = {L: [] for L in target_layers}
    tok_chunks: dict[int, list[torch.Tensor]] = {L: [] for L in target_layers}

    num_frames = int(prefix_mask_cpu.shape[0])
    for start in range(0, num_frames, batch_size):
        end = min(start + batch_size, num_frames)
        kv_mb = tuple(
            (
                k[start:end].to(device=device, dtype=base_model.embed_dtype),
                v[start:end].to(device=device, dtype=base_model.embed_dtype),
            )
            for k, v in kv_cache_cpu
        )
        pm_mb = prefix_mask_cpu[start:end].to(device=device, dtype=torch.bool)
        ext_mb = ext_mask_cpu[start:end].to(device=device, dtype=torch.bool)
        wrist_mb = wrist_mask_cpu[start:end].to(device=device, dtype=torch.bool)
        lang_mb = lang_mask_cpu[start:end].to(device=device, dtype=torch.bool)
        x_t_mb = x_t_cpu[start:end].to(device=device, dtype=torch.float32)
        t_mb = time_cpu[start:end].to(device=device, dtype=torch.float32)
        st_mb = state_cpu[start:end].to(device=device, dtype=torch.float32)
        stub_obs = openpi_model_mod.Observation(images={}, image_masks={}, state=st_mb)

        _, prefix_attn_maps = base_model.run_suffix(
            stub_obs,
            x_t_mb,
            t_mb,
            kv_mb,
            pm_mb,
            return_prefix_attn_layers=target_layers,
            return_prefix_attn_only=True,
        )
        for L in sorted(target_layers):
            mod_p, tok_p = extract_prefix_routing_distributions(
                prefix_attn_maps[L], ext_mb, wrist_mb, lang_mb
            )
            mod_chunks[L].append(mod_p.detach().float().cpu())
            tok_chunks[L].append(tok_p.detach().float().cpu())

    ref_mod_probs = {L: torch.cat(mod_chunks[L], dim=0) for L in sorted(target_layers)}
    ref_tok_probs = {L: torch.cat(tok_chunks[L], dim=0) for L in sorted(target_layers)}
    return ref_mod_probs, ref_tok_probs


def build_car_anchor_cache(
    *,
    reset_ckpt: Path,
    base_ckpt: Path,
    probe_manifest: Path | None,
    probe_frames_dir: Path | None,
    output_path: Path,
    car_start_layer: int = 10,
    batch_size: int = 8,
    seed: int = 42,
    device_str: str = "cuda:0",
    crop_mode_override: str | None = None,
    state_mode: str = "zero_state",
    ref_kv_source: str = "base",
    default_prompt: str = "Pick up the object.",
) -> dict[str, Any]:
    """Build and atomically save a CAR anchor cache ``.pt`` file."""
    t0 = time.monotonic()
    device = torch.device(
        device_str
        if (device_str == "cpu" or torch.cuda.is_available())
        else "cpu"
    )
    reset_ckpt = reset_ckpt.expanduser().resolve()
    base_ckpt = base_ckpt.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    assets = load_qtarget_assets(reset_ckpt, None)
    if assets is None:
        raise FileNotFoundError(
            f"Expected canonical_qtarget.json under {reset_ckpt} "
            "(assets/, upstream_assets/, or actor/upstream_assets/)"
        )
    crop_mode = str(
        crop_mode_override or assets.get("image_crop_mode") or "ext11_wrist43"
    )
    entries, defaults, probe_source = _load_probe_entries(
        probe_manifest=probe_manifest,
        probe_frames_dir=probe_frames_dir,
        default_prompt=default_prompt,
    )
    reset_qpos = list(defaults.get("joint_reset_qpos", DEFAULT_JOINT_RESET_QPOS))

    # 1. Load reset checkpoint and extract frozen-VLM KV cache for Stage-2.
    reset_model = _load_pi05_model(
        reset_ckpt, assets=assets, device=device, is_base=False
    )
    input_transform = _build_input_transform(reset_model, assets)
    transformed: list[dict[str, Any]] = []
    for entry in entries:
        st, st_mask = _build_state_inputs(
            state_mode, reset_qpos, float(entry["qpos_width_m"])
        )
        preprocessed = {
            slot: preprocess_molmo_image(rgb, slot=slot, crop_mode=crop_mode)
            for slot, rgb in entry["raw_images"].items()
        }
        transformed.append(
            input_transform(
                {
                    "state": st,
                    "state_mask": st_mask,
                    "image": preprocessed,
                    "prompt": entry["prompt"],
                    "source_schema": "molmobot",
                }
            )
        )

    reset_pack = _extract_prefix_kv_and_masks(
        reset_model, transformed, batch_size=batch_size, device=device
    )
    num_frames = int(reset_pack["prefix_mask"].shape[0])
    num_layers = len(reset_model.llm.layers)
    action_horizon = int(reset_model.action_horizon)
    action_dim = int(reset_model.action_dim)
    image_keys = tuple(reset_model.image_keys)
    pi05 = bool(reset_model.pi05)

    if not (0 <= car_start_layer < num_layers):
        raise ValueError(
            f"car_start_layer={car_start_layer} out of range [0, {num_layers})"
        )

    del reset_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Deterministic noise at t=1.0 (exact flow-matching marginal N(0, I), zero action labels).
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_t = torch.randn((num_frames, action_horizon, action_dim), generator=gen, dtype=torch.float32)
    time_vec = torch.ones((num_frames,), dtype=torch.float32)

    # 2. Load base checkpoint and extract reference routing distributions L_start..end.
    base_model = _load_pi05_model(
        base_ckpt, assets=assets, device=device, is_base=True
    )
    if ref_kv_source == "base":
        base_pack = _extract_prefix_kv_and_masks(
            base_model, transformed, batch_size=batch_size, device=device
        )
        ref_kv_cpu = base_pack["kv_cache"]
    elif ref_kv_source == "reset":
        ref_kv_cpu = reset_pack["kv_cache"]
    else:
        raise ValueError(f"Unsupported ref_kv_source={ref_kv_source!r}")

    ref_mod_probs, ref_tok_probs = _extract_reference_routing(
        base_model,
        kv_cache_cpu=ref_kv_cpu,
        prefix_mask_cpu=reset_pack["prefix_mask"],
        ext_mask_cpu=reset_pack["ext_mask"],
        wrist_mask_cpu=reset_pack["wrist_mask"],
        lang_mask_cpu=reset_pack["lang_mask"],
        state_cpu=reset_pack["state"],
        x_t_cpu=x_t,
        time_cpu=time_vec,
        car_start_layer=car_start_layer,
        batch_size=batch_size,
        device=device,
    )

    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_shares = {
        f"L{L}": {
            "ext": round(float(ref_mod_probs[L][:, 0].mean().item()), 4),
            "wrist": round(float(ref_mod_probs[L][:, 1].mean().item()), 4),
            "lang": round(float(ref_mod_probs[L][:, 2].mean().item()), 4),
        }
        for L in sorted(ref_mod_probs)
    }

    payload = {
        "kv_cache": reset_pack["kv_cache"],
        "prefix_mask": reset_pack["prefix_mask"],
        "ext_mask": reset_pack["ext_mask"],
        "wrist_mask": reset_pack["wrist_mask"],
        "lang_mask": reset_pack["lang_mask"],
        "state": reset_pack["state"],
        "x_t": x_t,
        "time": time_vec,
        "ref_mod_probs": ref_mod_probs,
        "ref_tok_probs": ref_tok_probs,
        "metadata": {
            "reset_ckpt": str(reset_ckpt),
            "base_ckpt": str(base_ckpt),
            "probe_source": probe_source,
            "ref_kv_source": ref_kv_source,
            "state_mode": state_mode,
            "image_crop_mode": crop_mode,
            "image_keys": list(image_keys),
            "car_start_layer": int(car_start_layer),
            "num_layers": num_layers,
            "num_frames": num_frames,
            "prefix_len": int(reset_pack["prefix_mask"].shape[1]),
            "action_horizon": action_horizon,
            "action_dim": action_dim,
            "pi05": pi05,
            "seed": int(seed),
            "frame_ids": [e["id"] for e in entries],
            "mean_ref_shares": mean_shares,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{time.time_ns()}")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)

    elapsed = time.monotonic() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    avg_ext = float(np.mean([v["ext"] for v in mean_shares.values()]))
    avg_wrist = float(np.mean([v["wrist"] for v in mean_shares.values()]))
    avg_lang = float(np.mean([v["lang"] for v in mean_shares.values()]))
    print(
        f"Saved CAR anchor cache to {output_path} ({size_mb:.1f} MB) in {elapsed:.1f}s | "
        f"frames={num_frames} prefix_len={payload['metadata']['prefix_len']} "
        f"layers=L{car_start_layer}..L{num_layers - 1} ref_kv={ref_kv_source} | "
        f"mean_ref_share(ext={avg_ext:.3f}, wrist={avg_wrist:.3f}, lang={avg_lang:.3f})",
        flush=True,
    )
    return payload["metadata"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build offline CAR anchor cache from unlabeled probe frames."
    )
    parser.add_argument("--reset-ckpt", type=Path, required=True)
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--probe-manifest", type=Path, default=None)
    parser.add_argument("--probe-frames-dir", type=Path, default=None)
    parser.add_argument("--car-start-layer", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--crop-mode", type=str, default=None)
    parser.add_argument(
        "--state-mode", choices=("zero_state", "reset_qpos"), default="zero_state"
    )
    parser.add_argument(
        "--ref-kv-source", choices=("base", "reset"), default="base"
    )
    parser.add_argument(
        "--default-prompt", type=str, default="Pick up the object."
    )
    args = parser.parse_args()

    build_car_anchor_cache(
        reset_ckpt=args.reset_ckpt,
        base_ckpt=args.base_ckpt,
        probe_manifest=args.probe_manifest,
        probe_frames_dir=args.probe_frames_dir,
        output_path=args.output,
        car_start_layer=args.car_start_layer,
        batch_size=args.batch_size,
        seed=args.seed,
        device_str=args.device,
        crop_mode_override=args.crop_mode,
        state_mode=args.state_mode,
        ref_kv_source=args.ref_kv_source,
        default_prompt=args.default_prompt,
    )


if __name__ == "__main__":
    main()
