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

"""Build a surgical VLM-reset + optional SVD low-rank Action Expert init checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import safetensors.torch
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_weights_file(ckpt: Path) -> Path:
    if ckpt.is_file():
        return ckpt
    for rel in ("model.safetensors", "actor/model_state_dict/full_weights.pt"):
        candidate = ckpt / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No model.safetensors or full_weights.pt found under {ckpt}"
    )


def _load_converted_sd(
    ckpt: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from rlinf.models.embodiment.openpi.checkpoint import (
        _convert_official_openpi_keys,
        _normalize_state_dict,
    )
    from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict

    weights_file = _resolve_weights_file(ckpt)
    if weights_file.suffix == ".safetensors":
        raw = safetensors.torch.load_file(str(weights_file), device="cpu")
    else:
        raw = as_state_dict(
            torch.load(str(weights_file), map_location="cpu", weights_only=False)
        )
    converted = _convert_official_openpi_keys(
        _normalize_state_dict(raw), str(weights_file)
    )
    return raw, converted


def _is_reset_vlm_key(key: str, vlm_keep_end: int, num_vlm_layers: int = 18) -> bool:
    if key == "llm.final_norms.0.scale":
        return vlm_keep_end < num_vlm_layers - 1
    if key.startswith("llm.layers."):
        layer_idx = int(key.split(".")[2])
        rest = key.split(".", 3)[3]
        is_vlm = (
            (".0." in rest) or rest.endswith(".0.scale") or rest.endswith(".0.weight")
        )
        if is_vlm and layer_idx > vlm_keep_end:
            return True
    return False


def _is_reset_ae_key(key: str, ae_reset_start_layer: int, num_layers: int = 18) -> bool:
    if ae_reset_start_layer < 0:
        return False
    if key.startswith("llm.final_norms.1."):
        return ae_reset_start_layer < num_layers
    if not key.startswith("llm.layers."):
        return False
    layer_idx = int(key.split(".")[2])
    if layer_idx < ae_reset_start_layer:
        return False
    rest = key.split(".", 3)[3]
    return (".1." in rest) or rest.endswith(".1.scale") or rest.endswith(".1.weight")


def _is_ae_2d_proj_key(key: str, ae_svd_start_layer: int = 10) -> bool:
    if not key.startswith("llm.layers."):
        return False
    layer_idx = int(key.split(".")[2])
    if layer_idx < ae_svd_start_layer:
        return False
    return (
        key.endswith(".attn.q_proj.1.weight")
        or key.endswith(".attn.k_proj.1.weight")
        or key.endswith(".attn.v_proj.1.weight")
        or key.endswith(".attn.o_proj.1.weight")
        or key.endswith(".mlps.1.w_gating")
        or key.endswith(".mlps.1.w_linear")
    )


def _svd_project_2d(
    w_ft: torch.Tensor, w_base: torch.Tensor, rank: int
) -> torch.Tensor:
    dw = w_ft.float() - w_base.float()
    k = min(int(rank), min(dw.shape))
    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    dw_proj = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :]
    return w_base.float() + dw_proj


def build_surgical_reset_checkpoint(
    *,
    stage1_ckpt: Path,
    base_ckpt: Path,
    output_dir: Path,
    vlm_keep_end: int = 9,
    ae_svd_rank: int = 0,
    ae_svd_start_layer: int = 10,
    ae_reset_start_layer: int = -1,
) -> dict[str, int]:
    """Combine Stage-1 L0..vlm_keep_end VLM, Base L(vlm_keep_end+1)..end VLM, and optional AE reset/SVD."""
    t0 = time.monotonic()
    ref_raw, sd_ft = _load_converted_sd(stage1_ckpt)
    _, sd_base = _load_converted_sd(base_ckpt)

    if set(sd_ft.keys()) != set(sd_base.keys()):
        raise AssertionError(
            f"Key mismatch: ft-base={set(sd_ft) - set(sd_base)}, "
            f"base-ft={set(sd_base) - set(sd_ft)}"
        )
    if set(sd_ft.keys()) != set(ref_raw.keys()):
        raise AssertionError(
            "Normalized keys differ from raw Stage-1 full_weights.pt keys"
        )

    layer_indices = [int(k.split(".")[2]) for k in sd_ft if k.startswith("llm.layers.")]
    num_vlm_layers = (max(layer_indices) + 1) if layer_indices else 18

    sd_out: dict[str, torch.Tensor] = {}
    reset_vlm_keys = 0
    reset_ae_keys = 0
    ae_proj_keys = 0
    max_ae_rank = 0

    for k in sorted(sd_ft.keys()):
        if _is_reset_vlm_key(k, vlm_keep_end, num_vlm_layers=num_vlm_layers):
            sd_out[k] = sd_base[k].to(ref_raw[k].dtype).clone()
            reset_vlm_keys += 1
        elif _is_reset_ae_key(k, ae_reset_start_layer, num_layers=num_vlm_layers):
            sd_out[k] = sd_base[k].to(ref_raw[k].dtype).clone()
            reset_ae_keys += 1
        elif ae_svd_rank > 0 and _is_ae_2d_proj_key(k, ae_svd_start_layer):
            w_ft = sd_ft[k]
            w_b = sd_base[k]
            if w_ft.ndim == 3 and k.endswith(".mlps.1.w_gating"):
                slices = [
                    _svd_project_2d(w_ft[s], w_b[s], ae_svd_rank)
                    for s in range(w_ft.shape[0])
                ]
                w_proj = torch.stack(slices, dim=0)
                for s in range(w_ft.shape[0]):
                    svals = torch.linalg.svdvals(w_proj[s].float() - w_b[s].float())
                    eff = int(
                        (svals > 1e-4 * max(float(svals.max().item()), 1e-12))
                        .sum()
                        .item()
                    )
                    max_ae_rank = max(max_ae_rank, eff)
            else:
                w_proj = _svd_project_2d(w_ft, w_b, ae_svd_rank)
                svals = torch.linalg.svdvals(w_proj.float() - w_b.float())
                eff = int(
                    (svals > 1e-4 * max(float(svals.max().item()), 1e-12)).sum().item()
                )
                max_ae_rank = max(max_ae_rank, eff)
            sd_out[k] = w_proj.to(ref_raw[k].dtype).clone()
            ae_proj_keys += 1
        else:
            sd_out[k] = sd_ft[k].to(ref_raw[k].dtype).clone()

    if ae_svd_rank > 0 and max_ae_rank > ae_svd_rank:
        raise AssertionError(
            f"Projected AE rank {max_ae_rank} exceeds requested ae_svd_rank={ae_svd_rank}"
        )

    tmp_dir = output_dir.parent / f".{output_dir.name}.tmp.{int(time.time_ns())}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    msd_dir = tmp_dir / "actor/model_state_dict"
    assets_dir = tmp_dir / "actor/upstream_assets"
    msd_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    stage1_complete = stage1_ckpt / "CHECKPOINT_COMPLETE.json"
    stage1_meta = (
        json.loads(stage1_complete.read_text()) if stage1_complete.is_file() else {}
    )
    complete_meta = {
        "global_step": stage1_meta.get("global_step", 0),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "actor_path": str((output_dir / "actor").resolve()),
        "source_stage1_ckpt": str(stage1_ckpt.resolve()),
        "source_base_ckpt": str(base_ckpt.resolve()),
        "vlm_keep_end": vlm_keep_end,
        "ae_svd_rank": ae_svd_rank,
        "ae_svd_start_layer": ae_svd_start_layer,
        "ae_reset_start_layer": ae_reset_start_layer,
    }
    (tmp_dir / "CHECKPOINT_COMPLETE.json").write_text(
        json.dumps(complete_meta, indent=2) + "\n"
    )
    for fname in ("canonical_qtarget.json", "train_config.pkl"):
        src_f = stage1_ckpt / "actor/upstream_assets" / fname
        if src_f.is_file():
            shutil.copy2(src_f, assets_dir / fname)

    torch.save(sd_out, msd_dir / "full_weights.pt")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp_dir.replace(output_dir)

    print(
        f"Built surgical reset ckpt at {output_dir} in {time.monotonic() - t0:.1f}s "
        f"(total_keys={len(sd_out)}, reset_vlm_keys={reset_vlm_keys}, "
        f"reset_ae_keys={reset_ae_keys}, ae_proj_keys={ae_proj_keys}, "
        f"ae_svd_start_layer={ae_svd_start_layer}, max_ae_rank={max_ae_rank})",
        flush=True,
    )
    return {
        "total_keys": len(sd_out),
        "reset_vlm_keys": reset_vlm_keys,
        "reset_ae_keys": reset_ae_keys,
        "ae_proj_keys": ae_proj_keys,
        "max_ae_rank": max_ae_rank,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build surgical VLM-reset + optional SVD low-rank AE checkpoint."
    )
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vlm-keep-end", type=int, default=9)
    parser.add_argument("--ae-svd-rank", type=int, default=0)
    parser.add_argument("--ae-svd-start-layer", type=int, default=10)
    parser.add_argument("--ae-reset-start-layer", type=int, default=-1)
    args = parser.parse_args()

    build_surgical_reset_checkpoint(
        stage1_ckpt=args.stage1_ckpt,
        base_ckpt=args.base_ckpt,
        output_dir=args.output,
        vlm_keep_end=args.vlm_keep_end,
        ae_svd_rank=args.ae_svd_rank,
        ae_svd_start_layer=args.ae_svd_start_layer,
        ae_reset_start_layer=args.ae_reset_start_layer,
    )


if __name__ == "__main__":
    main()
