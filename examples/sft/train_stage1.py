#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Clean high-MFU DDP + torch.compile trainer for pure Stage 1 3D dynamics."""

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
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.data import (  # noqa: E402
    MultiSourceSampler,
    PairedCFDataset,
    Stage1Dataset,
    collate_stage1,
    prepare_gpu_batch,
)
from rlinf.models.embodiment.dynamics3d.model import (  # noqa: E402
    Stage1Config,
    Stage1Dynamics,
)

_METRIC_KEYS = (
    "loss",
    "loss_flow",
    "loss_strain",
    "loss_cf",
    "loss_flow_sim",
    "loss_flow_real",
    "cf_amp_ratio",
    "real_frac",
)


class _TrainStep(nn.Module):
    """Single compiled DDP forward combining standard flow/strain + optional paired CF."""

    def __init__(self, core: Stage1Dynamics) -> None:
        super().__init__()
        self.core = core

    def forward(
        self, batch: dict[str, Any], cf_batch: dict[str, Any] | None = None
    ) -> dict[str, torch.Tensor]:
        losses, _ = self.core.compute_loss(batch)
        zero = torch.zeros_like(losses["loss"])
        if cf_batch is not None:
            cf_out = self.core.compute_paired_cf_loss(cf_batch, cf_batch["branch_b"])
            losses["loss"] = losses["loss"] + cf_out["loss"]
            losses["loss_cf"] = cf_out["loss_cf"].detach()
            losses["cf_amp_ratio"] = cf_out["cf_amp_ratio"].detach()
        else:
            losses["loss_cf"] = zero
            losses["cf_amp_ratio"] = zero
        return losses


def _strip_prefix(k: str) -> str:
    k = k.replace("._orig_mod.", ".")
    changed = True
    while changed:
        changed = False
        for p in ("module.", "_orig_mod.", "core."):
            if k.startswith(p):
                k = k[len(p) :]
                changed = True
    return k


def _clean_sd(model: Stage1Dynamics) -> dict[str, torch.Tensor]:
    return {
        _strip_prefix(k): v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
    }


def _update_ema(
    ema: dict[str, torch.Tensor], model: Stage1Dynamics, decay: float, step: int
) -> None:
    eff = min(decay, (1.0 + step) / (10.0 + step))
    one_m = 1.0 - eff
    with torch.no_grad():
        for k, v in model.state_dict().items():
            ev = ema[_strip_prefix(k)]
            if ev.is_floating_point():
                ev.lerp_(v.detach().to(ev.dtype), one_m)
            else:
                ev.copy_(v.detach())


def _mod_grad_norm(mod: nn.Module) -> torch.Tensor:
    sq = [
        p.grad.detach().float().pow(2).sum()
        for p in mod.parameters()
        if p.grad is not None
    ]
    if sq:
        return torch.stack(sq).sum().sqrt()
    dev = next(mod.parameters()).device
    return torch.zeros((), device=dev)


def _cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    prog = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    return base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean Stage 1 3D dynamics DDP trainer.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--real-data-dir", type=Path, default=None)
    ap.add_argument("--real-split", type=str, default="train")
    ap.add_argument("--real-mix-ratio", type=float, default=0.0)
    ap.add_argument("--cf-data-dir", type=Path, default=None)
    ap.add_argument("--cf-split", type=str, default="train")
    ap.add_argument("--cf-batch-size", type=int, default=8)
    ap.add_argument("--cf-loss-weight", type=float, default=1.0)
    ap.add_argument("--strain-loss-weight", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--stride-choices", type=str, default="1,2")
    ap.add_argument("--degradation-mode", type=str, default="train_mix")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--readout-layers", type=int, default=2)
    ap.add_argument("--num-queries", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=56)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    device = (
        torch.device(f"cuda:{lrank}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(lrank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    random.seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)
    torch.manual_seed(args.seed + rank * 1009)

    out_dir = args.out_dir.resolve()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        cfg = Stage1Config(
            dim=args.dim,
            heads=args.heads,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            readout_layers=args.readout_layers,
            horizon=args.horizon,
            strain_loss_weight=args.strain_loss_weight,
            cf_loss_weight=args.cf_loss_weight,
        )
        strides = tuple(int(x) for x in args.stride_choices.split(",") if x.strip())
        sim_ds = Stage1Dataset(
            args.data_dir,
            args.split,
            hist_len=cfg.hist_len,
            horizon=cfg.horizon,
            stride_choices=strides,
            training=True,
        )
        if args.real_data_dir is not None and args.real_mix_ratio > 0.0:
            real_ds = Stage1Dataset(
                args.real_data_dir,
                args.real_split,
                hist_len=cfg.hist_len,
                horizon=cfg.horizon,
                stride_choices=strides,
                training=True,
                is_real_override=True,
            )
            train_ds: Any = ConcatDataset([sim_ds, real_ds])
            sampler = MultiSourceSampler(
                len(sim_ds),
                len(real_ds),
                batch_size=args.batch_size,
                real_ratio=args.real_mix_ratio,
                rank=rank,
                world_size=world,
                seed=args.seed,
            )
        else:
            train_ds = sim_ds
            sampler = MultiSourceSampler(
                len(sim_ds),
                0,
                batch_size=args.batch_size,
                real_ratio=0.0,
                rank=rank,
                world_size=world,
                seed=args.seed,
            )

        dl_kw: dict[str, Any] = {
            "batch_size": args.batch_size,
            "sampler": sampler,
            "num_workers": args.num_workers,
            "collate_fn": collate_stage1,
            "pin_memory": device.type == "cuda",
            "drop_last": True,
        }
        if args.num_workers > 0:
            dl_kw["persistent_workers"], dl_kw["prefetch_factor"] = True, 2
        loader = DataLoader(train_ds, **dl_kw)

        cf_loader = None
        cf_sampler = None
        if args.cf_data_dir is not None and args.cf_batch_size > 0:
            cf_ds = PairedCFDataset(
                args.cf_data_dir,
                args.cf_split,
                hist_len=cfg.hist_len,
                horizon=cfg.horizon,
                stride_choices=strides,
                training=True,
            )
            cf_sampler = DistributedSampler(
                cf_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed + 77
            )
            cf_kw: dict[str, Any] = {
                "batch_size": args.cf_batch_size,
                "sampler": cf_sampler,
                "num_workers": min(2, args.num_workers),
                "collate_fn": collate_stage1,
                "pin_memory": device.type == "cuda",
                "drop_last": True,
            }
            if cf_kw["num_workers"] > 0:
                cf_kw["persistent_workers"], cf_kw["prefetch_factor"] = True, 2
            cf_loader = DataLoader(cf_ds, **cf_kw)

        raw_model = Stage1Dynamics(cfg).to(device)
        if args.init_ckpt is not None:
            ck0 = torch.load(
                args.init_ckpt.resolve(), map_location="cpu", weights_only=False
            )
            sd0 = ck0.get("ema_state_dict") or ck0["model"]
            raw_model.load_state_dict(
                {_strip_prefix(k): v for k, v in sd0.items()}, strict=True
            )
            if rank == 0:
                print(f"[train_stage1] warm-started from {args.init_ckpt}", flush=True)
        ema_state = (
            {
                _strip_prefix(k): v.detach().clone()
                for k, v in raw_model.state_dict().items()
            }
            if args.ema_decay > 0
            else None
        )
        if args.compile:
            raw_model.encoder = torch.compile(raw_model.encoder, mode="default")  # type: ignore[assignment]
        step_mod: nn.Module = _TrainStep(raw_model)
        if world > 1:
            step_mod = DDP(
                step_mod,
                device_ids=[lrank] if device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )

        opt = torch.optim.AdamW(
            raw_model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=(device.type == "cuda"),
        )
        n_params = sum(p.numel() for p in raw_model.parameters())
        if rank == 0:
            print(
                f"[train_stage1] world={world} params={n_params / 1e6:.2f}M H={cfg.horizon} bs={args.batch_size} cf_bs={args.cf_batch_size if cf_loader else 0} real={args.real_mix_ratio:.2f} compile={args.compile}",
                flush=True,
            )

        ep, cf_ep = 0, 0
        sampler.set_epoch(0)
        it = iter(loader)
        cf_it = iter(cf_loader) if cf_loader is not None else None

        acc = {k: torch.zeros((), device=device) for k in _METRIC_KEYS}
        acc_gn = torch.zeros((), device=device)
        acc_ge = torch.zeros((), device=device)
        acc_gd = torch.zeros((), device=device)
        acc_n = 0
        t_win = t_start = time.perf_counter()
        history: list[dict[str, Any]] = []
        raw_model.train()

        def _save(tag: str, step_i: int) -> None:
            if rank != 0:
                return
            payload: dict[str, Any] = {
                "step": step_i,
                "config": cfg.to_dict(),
                "model": _clean_sd(raw_model),
            }
            if ema_state is not None:
                payload["ema_state_dict"] = {
                    k: v.detach().cpu().contiguous() for k, v in ema_state.items()
                }
            p = out_dir / f"{tag}.pt"
            tmp = out_dir / f".{tag}.{os.getpid()}.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, p)

        for step in range(1, args.steps + 1):
            lr_now = _cosine_lr(
                step,
                args.steps,
                args.lr,
                min(args.warmup_steps, max(args.steps // 5, 1)),
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            try:
                raw_b = next(it)
            except StopIteration:
                ep += 1
                sampler.set_epoch(ep)
                it = iter(loader)
                raw_b = next(it)

            seed_i = (args.seed + rank * 1_000_003 + step * 97) & 0x7FFFFFFF
            gpu_b = prepare_gpu_batch(
                raw_b,
                device,
                degradation_mode=args.degradation_mode,
                training=True,
                num_queries=args.num_queries,
                rng_seed=seed_i,
            )
            cf_gpu = None
            if cf_it is not None and cf_loader is not None:
                try:
                    raw_cf = next(cf_it)
                except StopIteration:
                    cf_ep += 1
                    assert cf_sampler is not None
                    cf_sampler.set_epoch(cf_ep)
                    cf_it = iter(cf_loader)
                    raw_cf = next(cf_it)
                cf_gpu = prepare_gpu_batch(
                    raw_cf,
                    device,
                    degradation_mode=args.degradation_mode,
                    training=True,
                    num_queries=args.num_queries,
                    rng_seed=seed_i + 13,
                )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                losses = step_mod(gpu_b, cf_gpu)
            losses["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            ge, gd = (
                _mod_grad_norm(raw_model.encoder),
                _mod_grad_norm(raw_model.decoder),
            )
            opt.step()
            if ema_state is not None:
                _update_ema(ema_state, raw_model, args.ema_decay, step)

            with torch.no_grad():
                for k in _METRIC_KEYS:
                    acc[k] += losses[k].detach().float()
                acc_gn += gn.detach().float()
                acc_ge += ge.detach().float()
                acc_gd += gd.detach().float()
                acc_n += 1

            if step in (1, 50, 500, args.steps) or (
                args.log_every > 0 and step % args.log_every == 0
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                el = max(time.perf_counter() - t_win, 1e-6)
                vals = {k: float((acc[k] / acc_n).item()) for k in _METRIC_KEYS}
                gn_v, ge_v, gd_v = (
                    float((acc_gn / acc_n).item()),
                    float((acc_ge / acc_n).item()),
                    float((acc_gd / acc_n).item()),
                )
                if not math.isfinite(vals["loss"]):
                    raise RuntimeError(f"Non-finite loss at step {step}: {vals}")
                ms_it = 1000.0 * el / acc_n
                sps = (args.batch_size * world) / (el / acc_n)
                hbm = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "step": step,
                    "lr": lr_now,
                    **{k: round(v, 5) for k, v in vals.items()},
                    "gn": round(gn_v, 3),
                    "gn_enc": round(ge_v, 3),
                    "gn_dec": round(gd_v, 3),
                    "ms_it": round(ms_it, 1),
                    "sps": round(sps, 1),
                    "hbm_gb": round(hbm, 2),
                }
                history.append(row)
                if rank == 0:
                    print(
                        f"[step {step:5d}/{args.steps}] loss={vals['loss']:.4f} flow={vals['loss_flow']:.4f} (sim={vals['loss_flow_sim']:.4f} real={vals['loss_flow_real']:.4f}) cf={vals['loss_cf']:.4f} (amp={vals['cf_amp_ratio']:.2f}) str={vals['loss_strain']:.4f} gn={gn_v:.2f} (enc={ge_v:.2f} dec={gd_v:.2f}) {ms_it:.1f}ms/it ({sps:.0f} sps, {hbm:.1f}GB)",
                        flush=True,
                    )
                for k in _METRIC_KEYS:
                    acc[k].zero_()
                acc_gn.zero_()
                acc_ge.zero_()
                acc_gd.zero_()
                acc_n = 0
                t_win = time.perf_counter()
            if (
                args.save_every > 0
                and step % args.save_every == 0
                and step < args.steps
            ):
                _save(f"ckpt_step{step:06d}", step)

        _save("ckpt_final", args.steps)
        if rank == 0:
            summary = {
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "params": n_params,
                "config": cfg.to_dict(),
                "final": history[-1] if history else {},
                "history": history,
            }
            (out_dir / "train_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(
                f"[train_stage1] done in {summary['elapsed_s']}s -> {out_dir / 'ckpt_final.pt'}",
                flush=True,
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
