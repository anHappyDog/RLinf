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

"""High-MFU Stage 1 V2 DDP trainer with torch.compile and health checks."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.v2.dataset_v2 import (  # noqa: E402
    EpisodeWindowSampler,
    Stage1V2Dataset,
    collate_stage1_v2,
    prepare_gpu_batch,
    resolve_degradation_mode,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (  # noqa: E402
    ENCODER_TYPES,
    OBJECTIVES,
    ORACLE_MODES,
    Stage1V2Config,
    Stage1V2Dynamics,
)

_LOSS_KEYS: tuple[str, ...] = (
    "loss",
    "loss_flow",
    "loss_boundary",
    "loss_saturation",
    "loss_strain",
)


class _TrainLossModule(nn.Module):
    """Thin wrapper routing ``compute_loss`` through ``forward`` for DDP + compile."""

    def __init__(self, core: Stage1V2Dynamics) -> None:
        super().__init__()
        self.core = core

    def forward(
        self, batch: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return self.core.compute_loss(batch)


def _init_distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clean_state_dict(model: Stage1V2Dynamics) -> dict[str, torch.Tensor]:
    """Extract unwrapped CPU state_dict with any ``_orig_mod.`` / ``module.`` / ``core.`` stripped."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        name = k
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod.", "core."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    changed = True
        cleaned[name] = v.detach().cpu()
    return cleaned


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_ckpt_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="High-MFU Stage 1 V2 DDP trainer.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--encoder", choices=ENCODER_TYPES, default="m1_sparse_voxel")
    ap.add_argument("--objective", choices=OBJECTIVES, default="cfm")
    ap.add_argument("--use-motion-slots", action="store_true")
    ap.add_argument("--oracle-mode", choices=ORACLE_MODES, default="cmd_only")
    ap.add_argument("--degradation-mode", type=str, default="train_mix")
    ap.add_argument(
        "--origin-mode",
        choices=("agent_anchored", "scene_median", "workspace"),
        default="agent_anchored",
    )
    ap.add_argument("--workspace-anchor", type=float, nargs=3, default=(0.45, 0.0, 0.0))
    ap.add_argument("--no-augment-yaw", action="store_true")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--hist-len", type=int, default=4)
    ap.add_argument("--num-queries", type=int, default=128)
    ap.add_argument("--num-scene-pts", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--cache-episodes", type=int, default=128)
    ap.add_argument("--block-episodes", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", type=str, default="default")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run Stage 1 V2 training."""
    args = _parse_args(argv)
    rank, world_size, local_rank, device = _init_distributed()
    is_main = rank == 0
    out_dir = args.out_dir.resolve()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        _seed_everything(args.seed + rank * 1009)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats(device)

        cfg = Stage1V2Config(
            encoder_type=args.encoder,
            objective=args.objective,
            use_motion_slots=args.use_motion_slots,
            oracle_mode=args.oracle_mode,
            dim=args.dim,
            heads=args.heads,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            horizon=args.horizon,
            hist_len=args.hist_len,
        )

        resolved_deg = resolve_degradation_mode(args.degradation_mode)
        dataset = Stage1V2Dataset(
            args.data_dir,
            split=args.split,
            hist_len=cfg.hist_len,
            horizon=cfg.horizon,
            max_episodes=args.max_episodes if args.max_episodes > 0 else None,
            cache_episodes=args.cache_episodes,
            need_future_depth=False,
        )
        sampler = EpisodeWindowSampler(
            dataset,
            block_episodes=min(args.block_episodes, max(1, args.cache_episodes // 2)),
            shuffle=True,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
        )
        eff_bs = min(args.batch_size, max(1, len(sampler)))
        drop_last = len(sampler) >= eff_bs
        loader_kwargs: dict[str, Any] = {
            "batch_size": eff_bs,
            "sampler": sampler,
            "num_workers": args.num_workers,
            "collate_fn": collate_stage1_v2,
            "pin_memory": device.type == "cuda",
            "drop_last": drop_last,
        }
        if args.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(dataset, **loader_kwargs)

        raw_model = Stage1V2Dynamics(cfg).to(device)
        train_mod: nn.Module = _TrainLossModule(raw_model)
        if world_size > 1:
            train_mod = DDP(
                train_mod,
                device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        if args.compile:
            train_mod = torch.compile(train_mod, mode=args.compile_mode)

        use_fused_opt = device.type == "cuda"
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=use_fused_opt,
        )
        n_params = sum(p.numel() for p in raw_model.parameters())
        ws_anchor = (
            float(args.workspace_anchor[0]),
            float(args.workspace_anchor[1]),
            float(args.workspace_anchor[2]),
        )
        augment_yaw = not args.no_augment_yaw
        if is_main:
            print(
                f"[train_stage1_v2] world={world_size} device={device} "
                f"params={n_params / 1e6:.2f}M windows={len(dataset)} "
                f"enc={cfg.encoder_type} obj={cfg.objective} "
                f"slots={cfg.use_motion_slots} oracle={cfg.oracle_mode} "
                f"bs={eff_bs} compile={args.compile}",
                flush=True,
            )

        epoch = 0
        sampler.set_epoch(epoch)
        loader_iter = iter(loader)

        def _next_raw_batch() -> dict[str, Any]:
            nonlocal epoch, loader_iter
            try:
                return next(loader_iter)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                loader_iter = iter(loader)
                return next(loader_iter)

        def _sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        # Zero per-step .item() sync accumulators on GPU.
        acc_losses = {
            k: torch.zeros((), device=device, dtype=torch.float32) for k in _LOSS_KEYS
        }
        acc_grad = torch.zeros((), device=device, dtype=torch.float32)
        acc_steps = 0

        win_data_s = 0.0
        win_prep_s = 0.0
        win_t0 = time.perf_counter()
        train_t0 = win_t0
        deg_mix_counts: dict[str, int] = {}

        history: list[dict[str, Any]] = []
        milestones: dict[str, dict[str, Any]] = {}
        raw_model.train()

        for step in range(1, args.steps + 1):
            lr_now = _cosine_lr(
                step,
                args.steps,
                args.lr,
                min(args.warmup_steps, max(args.steps // 5, 1)),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            t_s0 = time.perf_counter()
            raw_batch = _next_raw_batch()
            t_d1 = time.perf_counter()
            win_data_s += t_d1 - t_s0

            step_rng_seed = (args.seed + rank * 1_000_003 + step * 97) & 0x7FFFFFFF
            gpu_batch = prepare_gpu_batch(
                raw_batch,
                device,
                encoder_type=cfg.encoder_type,
                degradation_mode=resolved_deg,
                augment_yaw=augment_yaw,
                training=True,
                oracle_mode=cfg.oracle_mode,
                origin_mode=args.origin_mode,
                workspace_anchor=ws_anchor,
                num_queries=args.num_queries,
                num_scene_pts=args.num_scene_pts,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                rng_seed=step_rng_seed,
            )
            eff_deg = str(gpu_batch.get("effective_degradation_mode", resolved_deg))
            deg_mix_counts[eff_deg] = deg_mix_counts.get(eff_deg, 0) + 1
            t_p1 = time.perf_counter()
            win_prep_s += t_p1 - t_d1

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                losses, _ = train_mod(gpu_batch)
                loss = losses["loss"]

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), args.grad_clip
            )
            optimizer.step()

            with torch.no_grad():
                for k in _LOSS_KEYS:
                    acc_losses[k] += losses[k].detach().float()
                acc_grad += grad_norm.detach().float()
                acc_steps += 1

            need_log = step in (1, 50, 500, args.steps) or (
                args.log_every > 0 and step % args.log_every == 0
            )
            if need_log:
                _sync()
                win_elapsed = max(time.perf_counter() - win_t0, 1e-6)
                inv_n = 1.0 / float(max(acc_steps, 1))
                vals = {k: float((acc_losses[k] * inv_n).item()) for k in _LOSS_KEYS}
                gn_val = float((acc_grad * inv_n).item())
                if not math.isfinite(vals["loss"]):
                    raise RuntimeError(
                        f"Non-finite loss detected at step {step}: {vals} grad_norm={gn_val}"
                    )
                s_per_it = win_elapsed / float(max(acc_steps, 1))
                data_wait_pct = 100.0 * win_data_s / win_elapsed
                prep_pct = 100.0 * win_prep_s / win_elapsed
                samples_per_s = (eff_bs * world_size) / max(s_per_it, 1e-6)
                peak_hbm_gb = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "step": step,
                    "lr": lr_now,
                    **{k: round(v, 5) for k, v in vals.items()},
                    "grad_norm": round(gn_val, 4),
                    "s_per_it": round(s_per_it, 4),
                    "samples_per_s": round(samples_per_s, 2),
                    "data_wait_pct": round(data_wait_pct, 2),
                    "gpu_prep_pct": round(prep_pct, 2),
                    "peak_hbm_gb": round(peak_hbm_gb, 3),
                }
                history.append(row)
                if step in (50, 500):
                    milestones[f"step_{step}"] = row
                if is_main:
                    print(
                        f"[step {step:6d}/{args.steps}] "
                        f"loss={vals['loss']:.4f} flow={vals['loss_flow']:.4f} "
                        f"bnd={vals['loss_boundary']:.4f} str={vals['loss_strain']:.4f} "
                        f"gn={gn_val:.2f} lr={lr_now:.2e} {s_per_it:.3f}s/it "
                        f"({samples_per_s:.1f} samp/s, io={data_wait_pct:.1f}%, "
                        f"hbm={peak_hbm_gb:.2f}GB)",
                        flush=True,
                    )
                for k in _LOSS_KEYS:
                    acc_losses[k].zero_()
                acc_grad.zero_()
                acc_steps = 0
                win_data_s = 0.0
                win_prep_s = 0.0
                win_t0 = time.perf_counter()

            if (
                args.save_every > 0
                and step % args.save_every == 0
                and step < args.steps
                and is_main
            ):
                _save_ckpt_atomic(
                    out_dir / f"ckpt_step{step:06d}.pt",
                    {
                        "schema_version": "stage1_v2_ckpt",
                        "step": step,
                        "config": cfg.to_dict(),
                        "model": _clean_state_dict(raw_model),
                        "train_meta": {
                            "origin_mode": args.origin_mode,
                            "workspace_anchor": list(ws_anchor),
                            "num_queries": args.num_queries,
                            "num_scene_pts": args.num_scene_pts,
                            "degradation_mode": args.degradation_mode,
                        },
                    },
                )

        _sync()
        total_elapsed_s = time.perf_counter() - train_t0
        peak_hbm_gb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
            if device.type == "cuda"
            else 0.0
        )

        if is_main:
            ckpt_path = out_dir / "ckpt_final.pt"
            _save_ckpt_atomic(
                ckpt_path,
                {
                    "schema_version": "stage1_v2_ckpt",
                    "step": args.steps,
                    "config": cfg.to_dict(),
                    "model": _clean_state_dict(raw_model),
                    "train_meta": {
                        "origin_mode": args.origin_mode,
                        "workspace_anchor": list(ws_anchor),
                        "num_queries": args.num_queries,
                        "num_scene_pts": args.num_scene_pts,
                        "degradation_mode": args.degradation_mode,
                    },
                },
            )
            summary = {
                "schema_version": "stage1_v2_train_summary",
                "data_dir": str(args.data_dir.resolve()),
                "split": args.split,
                "num_episodes": len(dataset.ep_paths),
                "num_windows": len(dataset),
                "world_size": world_size,
                "batch_size_per_rank": eff_bs,
                "global_batch_size": eff_bs * world_size,
                "steps": args.steps,
                "params": n_params,
                "config": cfg.to_dict(),
                "degradation_mode": resolved_deg,
                "degradation_mix_counts": deg_mix_counts,
                "origin_mode": args.origin_mode,
                "workspace_anchor": list(ws_anchor),
                "augment_yaw": augment_yaw,
                "compiled": bool(args.compile),
                "elapsed_s": round(total_elapsed_s, 2),
                "peak_hbm_gb": round(peak_hbm_gb, 3),
                "milestones": milestones,
                "final": history[-1] if history else {},
                "history": history,
                "ckpt_path": str(ckpt_path),
            }
            _write_json_atomic(out_dir / "train_summary.json", summary)
            print(f"[train_stage1_v2] saved {ckpt_path}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
