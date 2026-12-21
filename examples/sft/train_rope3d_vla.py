#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""DDP BF16 trainer and shard/VLM-scalar cache CLI for ``RoPE3DActionDiT``."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.rope3d_vla import (  # noqa: E402
    RoPE3DActionDiT,
    RoPE3DShardDataset,
    RoPE3DVlaConfig,
    TaskBalancedSampler,
    VlmHeadProfile,
    build_frustum_depth_cache,
    build_shard_cache,
    build_vlm_s_cache,
    build_vlm_text_cache,
    load_vlm_head_profile,
)
from rlinf.models.embodiment.rope3d_vla.dataset import (  # noqa: E402
    build_t0_anchor_pool,
)
from rlinf.models.embodiment.rope3d_vla.dp3_baseline import (  # noqa: E402
    DP3ActionPolicy,
    DP3Config,
)

_OBS_KEYS = (
    "p_scene",
    "n_scene",
    "log_rho",
    "conf",
    "scene_valid",
    "s_rel",
    "t_txt",
    "text_valid_mask",
    "p_ee",
    "r_ee",
    "grip",
    "prev_delta",
    "obs_axes",
)
_ANCHOR_OBS_KEYS = (
    "p_scene",
    "n_scene",
    "log_rho",
    "conf",
    "scene_valid",
    "anchor_pos",
    "anchor_valid",
    "primitive_id",
    "p_ee",
    "r_ee",
    "grip",
    "prev_delta",
    "obs_axes",
)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    raw = model
    while isinstance(raw, DDP) or hasattr(raw, "_orig_mod"):
        raw = raw.module if isinstance(raw, DDP) else raw._orig_mod
    return raw


class WeightEma:
    """Exponential moving average of model weights with warmup."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        raw = _unwrap(model)
        self.shadow = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        self._float_keys = [k for k, v in self.shadow.items() if v.is_floating_point()]
        self._other_keys = [
            k for k, v in self.shadow.items() if not v.is_floating_point()
        ]

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        """Update shadow weights at ``step``."""
        d = min(self.decay, float(1 + step) / float(10 + step))
        sd = _unwrap(model).state_dict()
        if self._float_keys:
            dsts = [self.shadow[k] for k in self._float_keys]
            srcs = [
                sd[k].detach()
                if sd[k].device == dst.device and sd[k].dtype == dst.dtype
                else sd[k].detach().to(device=dst.device, dtype=dst.dtype)
                for k, dst in zip(self._float_keys, dsts, strict=True)
            ]
            torch._foreach_lerp_(dsts, srcs, 1.0 - d)
        for k in self._other_keys:
            dst = self.shadow[k]
            dst.copy_(sd[k].detach().to(device=dst.device, dtype=dst.dtype))

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        """Return CPU copy of EMA state dict."""
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    cfg: RoPE3DVlaConfig | DP3Config,
    grounding_mode: str,
    ema: WeightEma | None = None,
    head_profile: VlmHeadProfile | None = None,
) -> Path:
    """Save checkpoint with atomic ``CHECKPOINT_COMPLETE.json``."""
    step_dir = output_dir / f"global_step_{step}"
    actor_dir = step_dir / "actor"
    w_dir = actor_dir / "model_state_dict"
    w_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(actor_dir / "config.json", json.dumps(cfg.to_dict(), indent=2) + "\n")
    if head_profile is not None:
        _atomic_write(
            actor_dir / "vlm_head_profile.json",
            json.dumps(head_profile.to_dict(), indent=2) + "\n",
        )
    w_path = w_dir / "full_weights.pt"
    tmp_w = w_path.with_name(f".full_weights.tmp.{os.getpid()}.pt")
    sd_to_save = (
        ema.cpu_state_dict()
        if ema is not None
        else {k: v.detach().cpu() for k, v in _unwrap(model).state_dict().items()}
    )
    torch.save(sd_to_save, tmp_w)
    os.replace(tmp_w, w_path)
    marker = {
        "global_step": int(step),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "actor_path": str(actor_dir.resolve()),
        "model_type": cfg.to_dict()["model_type"],
        "grounding_mode": grounding_mode,
        "ema_decay": float(ema.decay) if ema is not None else 0.0,
    }
    _atomic_write(step_dir / "CHECKPOINT_COMPLETE.json", json.dumps(marker) + "\n")
    return step_dir


def _lr_at(step: int, max_steps: int, warmup: int, lr: float, min_lr: float) -> float:
    if warmup > 0 and step < warmup:
        return lr * float(step + 1) / float(warmup)
    prog = min(1.0, float(step - warmup) / float(max(1, max_steps - warmup)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _init_ddp() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            dist.init_process_group(backend="nccl")
            return rank, world, torch.device(f"cuda:{local}")
        dist.init_process_group(backend="gloo")
        return rank, world, torch.device("cpu")
    return 0, 1, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def resolve_train_head_profile(
    grounding_mode: str,
    s_rel_root: Path,
    cli_profile_path: Path | None,
) -> VlmHeadProfile | None:
    """Resolve and cross-check cache vs CLI ``VlmHeadProfile`` contract."""
    cli_prof = (
        load_vlm_head_profile(cli_profile_path)
        if cli_profile_path is not None
        else None
    )
    if grounding_mode != "live_vlm_s":
        return cli_prof
    cache_p = s_rel_root / "vlm_head_profile.json"
    cache_prof = load_vlm_head_profile(cache_p) if cache_p.is_file() else None
    if cli_prof is not None and cache_prof is not None and cli_prof != cache_prof:
        raise ValueError(
            f"CLI --vlm-head-profile disagrees with cache {cache_p}: "
            f"{cli_prof} != {cache_prof}"
        )
    return cli_prof or cache_prof


def resolve_train_echo_prefill(
    grounding_mode: str, s_rel_root: Path, cli_echo_prefill: bool
) -> bool:
    """Resolve and cross-check cache vs CLI ``echo_prefill`` contract."""
    if grounding_mode != "live_vlm_s":
        return bool(cli_echo_prefill)
    meta_p = s_rel_root / "s_rel_meta.json"
    cache_echo = (
        bool(json.loads(meta_p.read_text(encoding="utf-8")).get("echo_prefill", False))
        if meta_p.is_file()
        else False
    )
    if cli_echo_prefill and not cache_echo:
        raise ValueError(
            f"CLI --echo-prefill=True disagrees with cache {s_rel_root} (echo_prefill=False)"
        )
    return cache_echo


def train(args: argparse.Namespace) -> None:
    """Run DDP BF16 training with step-50 and step-500 health logging."""
    rank, world, dev = _init_ddp()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed + rank)
    if args.grounding_mode == "anchor_point":
        if rank == 0:
            build_t0_anchor_pool(
                args.shard_dir, depth_cache_subdir=args.depth_cache_subdir
            )
        if world > 1:
            dist.barrier()
    ds = RoPE3DShardDataset(
        args.shard_dir,
        grounding_mode=args.grounding_mode,
        oracle_noise_std=args.oracle_noise_std,
        anchor_mode=args.anchor_mode,
        points_per_role=args.points_per_role,
        anchor_noise_std_m=args.anchor_noise_std_m,
        depth_noise_std_m=args.depth_noise_std_m,
        conf_drop_prob=args.conf_drop_prob,
        ext_drop_prob=args.ext_drop_prob,
        text_drop_prob=args.text_drop_prob,
        entity_rand_prob=args.entity_rand_prob,
        s_rel_subdir=args.s_rel_subdir,
        depth_cache_subdir=args.depth_cache_subdir,
        text_cache_file=args.text_cache_file or "text_cache.pt",
    )
    head_profile = resolve_train_head_profile(
        args.grounding_mode, ds.s_rel_root, args.vlm_head_profile
    )
    echo_prefill = resolve_train_echo_prefill(
        args.grounding_mode, ds.s_rel_root, bool(args.echo_prefill)
    )
    is_anchor = args.grounding_mode == "anchor_point"
    use_dense_mask = is_anchor and args.anchor_mode in (
        "t0_static_mask",
        "per_step_mask",
    )
    scales = (
        tuple(float(v) for v in args.spatial_decay_scales_m.split(",") if v.strip())
        if args.spatial_decay_scales_m
        else ()
    )
    cfg: RoPE3DVlaConfig | DP3Config
    if args.arch == "dp3":
        if not is_anchor:
            raise ValueError("--arch dp3 requires --grounding-mode anchor_point")
        cfg = DP3Config(
            action_horizon=int(ds.manifest["action_horizon"]),
            num_t_samples=args.num_t_samples,
            points_per_role=int(args.points_per_role),
            use_log_rho=not bool(args.no_log_rho),
            use_dense_mask=use_dense_mask,
            local_radius_m=float(args.local_radius_m),
            bounded_geom=bool(args.bounded_geom),
        )
        model: torch.nn.Module = DP3ActionPolicy(cfg).to(dev)
    else:
        cfg = RoPE3DVlaConfig(
            dim=args.dim,
            depth=args.depth,
            heads=args.heads,
            text_dim=int(ds.text_dim),
            action_horizon=int(ds.manifest["action_horizon"]),
            num_t_samples=args.num_t_samples,
            max_text_tokens=int(ds.manifest.get("max_text_tokens", 32)),
            use_rope3d=not bool(args.no_rope3d),
            use_obs_axes=not bool(args.no_obs_axes),
            use_prev_delta=not bool(args.no_prev_delta),
            use_log_rho=not bool(args.no_log_rho),
            use_dense_mask=use_dense_mask,
            points_per_role=int(args.points_per_role),
            local_radius_m=float(args.local_radius_m),
            spatial_decay_mode=str(args.spatial_decay_mode),
            spatial_decay_scales_m=scales,
            dual_center_decay=bool(args.dual_center_decay),
            bounded_geom=bool(args.bounded_geom),
            num_registers=int(args.num_registers),
            use_text_pos=bool(args.use_text_pos),
            text_ctx_drop_prob=float(args.text_ctx_drop_prob),
            tie_text_proj=bool(args.tie_text_proj),
            use_text_rope1d=bool(args.use_text_rope1d),
            token_salience_mode=str(args.token_salience_mode),
            text_repr_mode=str(ds.text_repr_mode),
            text_layer_frac=float(ds.text_layer_frac),
            echo_prefill=echo_prefill,
            conditioning_mode="anchor_point" if is_anchor else "visual_firewall",
        )
        model = RoPE3DActionDiT(cfg).to(dev)
    if args.resume_ckpt:
        raw_sd = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        sd = raw_sd.get("model", raw_sd) if isinstance(raw_sd, dict) else raw_sd
        clean_sd = {}
        for k, v in sd.items():
            ck = k
            while True:
                if ck.startswith("_orig_mod."):
                    ck = ck[len("_orig_mod.") :]
                elif ck.startswith("module."):
                    ck = ck[len("module.") :]
                else:
                    break
            clean_sd[ck] = v
        model.load_state_dict(clean_sd, strict=True)
    if args.torch_compile:
        model = torch.compile(model)
    if world > 1:
        model = DDP(
            model,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            static_graph=True,
            gradient_as_bucket_view=True,
        )

    sampler = TaskBalancedSampler(
        ds.group_indices, num_replicas=world, rank=rank, seed=args.seed
    )
    dl_kwargs: dict[str, Any] = {}
    if args.num_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=True,
        **dl_kwargs,
    )
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader is empty (sampler_len={len(sampler)}, "
            f"batch_size={args.batch_size}, drop_last=True)"
        )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    ema = WeightEma(model, args.ema_decay) if rank == 0 and args.ema_decay > 0 else None
    out_dir = Path(args.output_dir).expanduser().resolve()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        np_m = sum(p.numel() for p in _unwrap(model).parameters()) / 1e6
        print(
            f"[RoPE3D-VLA] params={np_m:.2f}M samples={len(ds)} "
            f"groups={ds.manifest['group_counts']} mode={args.grounding_mode}",
            flush=True,
        )

    use_amp = dev.type == "cuda" and args.precision == "bf16"
    step, epoch, win_steps, t_win = 0, 0, 0, time.perf_counter()
    metrics_log = out_dir / "train_metrics.jsonl"
    model.train()
    while step < args.max_steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            if step >= args.max_steps:
                break
            lr = _lr_at(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            obs_keys = (
                (*_ANCHOR_OBS_KEYS, "dense_mask")
                if use_dense_mask
                else (_ANCHOR_OBS_KEYS if is_anchor else _OBS_KEYS)
            )
            obs = {k: batch[k].to(dev, non_blocking=True) for k in obs_keys}
            acts = batch["actions"].to(dev, non_blocking=True)
            amask = batch["action_mask"].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, m = model(obs, actions=acts, action_mask=amask)
            loss.backward()
            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            step += 1
            win_steps += 1
            if ema is not None:
                ema.update(model, step)
            is_h = step in (50, 500)
            if rank == 0 and (
                is_h
                or step == 1
                or step % args.log_every == 0
                or step == args.max_steps
            ):
                s_it = max(time.perf_counter() - t_win, 1e-6) / max(win_steps, 1)
                hbm = (
                    torch.cuda.max_memory_allocated(dev) / 1e9
                    if dev.type == "cuda"
                    else 0.0
                )
                rec: dict[str, Any] = {
                    "step": step,
                    "epoch": epoch,
                    "lr": round(lr, 7),
                    "train/loss": round(float(m["loss"]), 5),
                    "pos3": round(float(m["pos3"]), 5),
                    "rot6": round(float(m["rot6"]), 5),
                    "grip1": round(float(m["grip1"]), 5),
                    "grad_norm": round(float(gn_t), 4),
                    "s/it": round(s_it, 4),
                    "peak_hbm_gb": round(hbm, 2),
                }
                tag = f" [HEALTH step={step}]" if is_h else ""
                print(
                    f"step={step:05d}{tag} loss={rec['train/loss']:.4f} "
                    f"pos3={rec['pos3']:.4f} rot6={rec['rot6']:.4f} "
                    f"grip1={rec['grip1']:.4f} gn={rec['grad_norm']:.2f} "
                    f"s/it={rec['s/it']:.3f} hbm={rec['peak_hbm_gb']:.1f}G",
                    flush=True,
                )
                with metrics_log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                t_win, win_steps = time.perf_counter(), 0
            if rank == 0 and (step % args.save_every == 0 or step == args.max_steps):
                ckpt = save_checkpoint(
                    out_dir,
                    step,
                    model,
                    cfg,
                    args.grounding_mode,
                    ema=ema,
                    head_profile=head_profile,
                )
                print(f"[RoPE3D-VLA] saved checkpoint -> {ckpt}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for cache building and DDP training."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-shard-cache", action="store_true")
    ap.add_argument("--build-vlm-s-cache", action="store_true")
    ap.add_argument("--build-vlm-text-cache", action="store_true")
    ap.add_argument("--build-frustum-depth-cache", action="store_true")
    ap.add_argument("--dataset-dirs", nargs="+", default=[])
    ap.add_argument("--task-groups", nargs="+", default=None)
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--vlm-model-path", type=Path, default=None)
    ap.add_argument("--vlm-head-profile", type=Path, default=None)
    ap.add_argument("--s-rel-subdir", type=str, default=None)
    ap.add_argument("--text-cache-file", type=str, default=None)
    ap.add_argument(
        "--text-repr-mode", choices=("embed", "echo_hidden"), default="echo_hidden"
    )
    ap.add_argument("--text-layer-frac", type=float, default=0.75)
    ap.add_argument("--echo-prefill", action="store_true")
    ap.add_argument(
        "--token-salience-mode",
        choices=("none", "log_gate", "w_only"),
        default="none",
    )
    ap.add_argument("--depth-cache-subdir", type=str, default=None)
    ap.add_argument("--depth-ckpt", type=Path, default=None)
    ap.add_argument("--dinov2-model-path", type=Path, default=None)
    ap.add_argument("--mask-non-overlap", action="store_true")
    ap.add_argument(
        "--grounding-mode",
        choices=("oracle_role", "live_vlm_s", "anchor_point"),
        default="oracle_role",
    )
    ap.add_argument(
        "--anchor-mode",
        choices=("t0_static", "per_step", "none", "t0_static_mask", "per_step_mask"),
        default="t0_static",
    )
    ap.add_argument("--points-per-role", type=int, default=1)
    ap.add_argument("--anchor-noise-std-m", type=float, default=0.012)
    ap.add_argument("--local-radius-m", type=float, default=0.0)
    ap.add_argument(
        "--spatial-decay-mode",
        choices=("none", "gaussian", "linear", "plateau"),
        default="none",
    )
    ap.add_argument("--spatial-decay-scales-m", type=str, default="")
    ap.add_argument("--dual-center-decay", action="store_true")
    ap.add_argument("--bounded-geom", action="store_true")
    ap.add_argument("--num-registers", type=int, default=0)
    ap.add_argument("--no-prev-delta", action="store_true")
    ap.add_argument("--no-log-rho", action="store_true")
    ap.add_argument("--sample-stride", type=int, default=2)
    ap.add_argument("--keyframe-stride", type=int, default=1)
    ap.add_argument("--warp-wrist-3d", action="store_true")
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--action-horizon", type=int, default=8)
    ap.add_argument("--max-text-tokens", type=int, default=32)
    ap.add_argument("--arch", choices=("rope3d_dit", "dp3"), default="rope3d_dit")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--num-t-samples", type=int, default=4)
    ap.add_argument("--no-rope3d", action="store_true")
    ap.add_argument("--no-obs-axes", action="store_true")
    ap.add_argument("--use-text-pos", action="store_true")
    ap.add_argument("--text-ctx-drop-prob", type=float, default=0.0)
    ap.add_argument("--tie-text-proj", action="store_true")
    ap.add_argument("--use-text-rope1d", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--oracle-noise-std", type=float, default=0.25)
    ap.add_argument("--depth-noise-std-m", type=float, default=0.0)
    ap.add_argument("--conf-drop-prob", type=float, default=0.0)
    ap.add_argument("--ext-drop-prob", type=float, default=0.0)
    ap.add_argument("--text-drop-prob", type=float, default=0.0)
    ap.add_argument("--entity-rand-prob", type=float, default=0.0)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--torch-compile", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for shard building, VLM scalar caching, or DDP training."""
    args = parse_args(argv)
    if args.build_shard_cache:
        if not args.dataset_dirs:
            raise ValueError("--dataset-dirs is required with --build-shard-cache")
        out = build_shard_cache(
            args.dataset_dirs,
            args.shard_dir,
            task_groups=args.task_groups,
            vlm_model_path=args.vlm_model_path,
            sample_stride=args.sample_stride,
            action_horizon=args.action_horizon,
            max_text_tokens=args.max_text_tokens,
            shard_size=args.shard_size,
            num_workers=args.num_workers,
        )
        print(f"[RoPE3D-VLA] built shard cache -> {out}", flush=True)
        return
    if args.build_vlm_s_cache:
        if args.vlm_model_path is None:
            raise ValueError("--vlm-model-path is required with --build-vlm-s-cache")
        rk, ws = (
            int(os.environ.get("RANK", "0")),
            int(os.environ.get("WORLD_SIZE", "1")),
        )
        dev = (
            f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
            if torch.cuda.is_available()
            else "cpu"
        )
        hp = (
            load_vlm_head_profile(args.vlm_head_profile)
            if args.vlm_head_profile is not None
            else None
        )
        build_vlm_s_cache(
            args.shard_dir,
            args.vlm_model_path,
            keyframe_stride=args.keyframe_stride,
            rank=rk,
            world_size=ws,
            device=dev,
            head_profile=hp,
            s_rel_subdir=args.s_rel_subdir,
            warp_wrist_3d=bool(args.warp_wrist_3d),
            echo_prefill=bool(args.echo_prefill),
        )
        print(f"[RoPE3D-VLA] rank {rk}/{ws} finished VLM scalar cache", flush=True)
        return
    if args.build_vlm_text_cache:
        if args.vlm_model_path is None:
            raise ValueError("--vlm-model-path is required with --build-vlm-text-cache")
        dev = (
            f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
            if torch.cuda.is_available()
            else "cpu"
        )
        tc_file = args.text_cache_file or f"text_cache_{args.text_repr_mode}.pt"
        out_tc = build_vlm_text_cache(
            args.shard_dir,
            args.vlm_model_path,
            text_cache_file=tc_file,
            text_repr_mode=args.text_repr_mode,
            text_layer_frac=float(args.text_layer_frac),
            device=dev,
            batch_size=args.batch_size,
        )
        print(f"[RoPE3D-VLA] built VLM text cache -> {out_tc}", flush=True)
        return
    if args.build_frustum_depth_cache:
        if (
            args.depth_ckpt is None
            or args.dinov2_model_path is None
            or not args.depth_cache_subdir
        ):
            raise ValueError(
                "--depth-ckpt, --dinov2-model-path, and --depth-cache-subdir "
                "are required with --build-frustum-depth-cache"
            )
        rk, ws = (
            int(os.environ.get("RANK", "0")),
            int(os.environ.get("WORLD_SIZE", "1")),
        )
        dev = (
            f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
            if torch.cuda.is_available()
            else "cpu"
        )
        build_frustum_depth_cache(
            args.shard_dir,
            args.depth_ckpt,
            args.dinov2_model_path,
            depth_cache_subdir=args.depth_cache_subdir,
            mask_non_overlap=bool(args.mask_non_overlap),
            batch_size=args.batch_size,
            rank=rk,
            world_size=ws,
            device=dev,
        )
        print(f"[RoPE3D-VLA] rank {rk}/{ws} finished Frustum depth cache", flush=True)
        return
    if args.output_dir is None:
        raise ValueError("--output-dir is required for training")
    train(args)


if __name__ == "__main__":
    main()
