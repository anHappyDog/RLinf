#!/usr/bin/env python3
"""Maintainable CLI for parallel D09 closed-loop 200-case evaluation and token-level Linear CKA + counterfactual 3D shift diagnostics.

Replaces the ad-hoc eval_44332 and retain_ivanilla evaluation scripts with a single parameterized CLI:
  - --run-d09: Launches 1 model per GPU in parallel via evaluations/molmobot/run_fast_eval.sh.
  - --run-cka: Computes rotation-invariant token-level Linear CKA (L00..L17, ext0/wrist/lang Value vectors vs pi05_base)
               and 4-seed counterfactual 3D shift magnitudes & directional alignment (multi_pink_cube, cup_and_soda_can,
               ep2_foam_overdepth_trap), preserving the exact verified phase0_cka_and_fair_control.py math.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

DEFAULT_BASE_DIR = Path("/mnt/public/daibo")
DEFAULT_RUNTIME = DEFAULT_BASE_DIR / "runtime/franka_sft_official_20261106"
DEFAULT_VENV_PYTHON = DEFAULT_RUNTIME / "venv/bin/python"
DEFAULT_FA2_DIR = DEFAULT_BASE_DIR / "experiments/pi05_action_space_20261115/fa2_candidate/packages"
DEFAULT_D09_PANEL = DEFAULT_BASE_DIR / "results/pickup_fr3_multiscene_4000_20261125/EVAL_PANEL.json"
DEFAULT_BASE_CKPT = DEFAULT_BASE_DIR / "models/pi05_base_official_h16"
DEFAULT_I_EP1_CKPT = (
    DEFAULT_BASE_DIR / "pickup/exports/pi05_fr3_pickup_I_ep1_20261129/checkpoint"
)
DEFAULT_PROBE_JSON = DEFAULT_BASE_DIR / "pickup/evaluations/real_frame_probe_v2/PROBE_V2_FRAMES.json"
DEFAULT_REF_ASSETS = DEFAULT_I_EP1_CKPT / "actor/upstream_assets/canonical_qtarget.json"
CANDIDATE_RLINF_REPOS = (
    Path(__file__).resolve().parents[2],
    DEFAULT_BASE_DIR / "pickup/rlinf",
)
CF_TARGET_GROUPS = ("multi_pink_cube", "cup_and_soda_can", "ep2_foam_overdepth_trap")
QTARGET_ASSET_SUBDIRS = ("actor/upstream_assets", "assets", "upstream_assets")


def build_cf_prompt(group: str, orig_prompt: str) -> str:
    """Return a guaranteed-different counterfactual prompt for a probe frame."""
    orig_norm = orig_prompt.strip().lower()
    if group == "cup_and_soda_can":
        cf = (
            "Pick up the cup."
            if orig_norm == "pick up the soda can."
            else "Pick up the soda can."
        )
    else:
        cf = "Pick up the green cube."
    if cf.strip().lower() == orig_norm:
        raise ValueError(
            f"Counterfactual prompt matches original prompt for group={group!r}: {orig_prompt!r}"
        )
    return cf


@dataclass(frozen=True)
class CkptSpec:
    name: str
    path: Path
    lm_merge_alpha: float | None = None
    merge_mode: str | None = None

    @property
    def has_inline_merge(self) -> bool:
        return self.lm_merge_alpha is not None or self.merge_mode is not None


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def compute_vlm_merge_alpha(pname: str, merge_mode: str, num_layers: int = 18) -> float | None:
    """Return interpolation alpha in [0, 1] (0=base, 1=ft) for a parameter, or None if untouched.

    Supported merge_mode strings:
      - 'lm_alpha:<float>': RETAIN LM-only merge (146 VLM LM keys; SigLIP & AE untouched)
      - 'hardreset_l10_17': Inverted-polarity reset (VLM L10..17 + final_norms.0 = base; SigLIP + L0..9 + AE untouched)
      - 'forward_l0_9': Forward-polarity reset (SigLIP + embedder + VLM L0..9 = base; L10..17 + AE untouched)
      - 'siglip_only_base': Revert only SigLIP img.* to base (331 keys)
      - 'lines_ramp:<a0>:<a1>' (or 'lines_ramp' defaulting to 0.1:0.9): SigLIP=base, embedder=a0,
        VLM L0..L17 linearly ramped a0 -> a1, final_norms.0=a1; AE untouched
    """
    if merge_mode.startswith("lm_alpha:"):
        alpha = float(merge_mode.split(":", 1)[1])
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"lm_alpha must be in [0, 1], got {alpha}")
        if is_vlm_key(pname) and not pname.startswith("img."):
            return alpha
        return None

    if merge_mode == "siglip_only_base":
        return 0.0 if pname.startswith("img.") else None

    layer_idx: int | None = None
    is_vlm_layer = False
    if pname.startswith("llm.layers."):
        parts = pname.split(".", 3)
        if len(parts) == 4 and parts[2].isdigit():
            layer_idx = int(parts[2])
            rest = parts[3]
            is_vlm_layer = (
                (".0." in ("." + rest))
                or rest.endswith(".0.scale")
                or rest.endswith(".0.weight")
                or rest.startswith("mlps.0.")
            )

    if merge_mode == "hardreset_l10_17":
        if pname == "llm.final_norms.0.scale":
            return 0.0
        if is_vlm_layer and layer_idx is not None and layer_idx >= 10:
            return 0.0
        return None

    if merge_mode == "forward_l0_9":
        if pname.startswith("img.") or pname == "llm.embedder.embedding.weight":
            return 0.0
        if is_vlm_layer and layer_idx is not None and layer_idx <= 9:
            return 0.0
        return None

    if merge_mode == "lines_ramp" or merge_mode.startswith("lines_ramp:"):
        if merge_mode == "lines_ramp":
            a0, a1 = 0.1, 0.9
        else:
            parts = merge_mode.split(":")
            if len(parts) != 3:
                raise ValueError(f"Invalid lines_ramp spec (expected lines_ramp:<a0>:<a1>): {merge_mode!r}")
            a0, a1 = float(parts[1]), float(parts[2])
        if not (0.0 <= a0 <= 1.0 and 0.0 <= a1 <= 1.0):
            raise ValueError(f"lines_ramp bounds must be in [0, 1], got ({a0}, {a1})")
        if pname.startswith("img."):
            return 0.0
        if pname == "llm.embedder.embedding.weight":
            return a0
        if pname == "llm.final_norms.0.scale":
            return a1
        if is_vlm_layer and layer_idx is not None:
            denom = max(num_layers - 1, 1)
            return a0 + (a1 - a0) * (layer_idx / denom)
        return None

    raise ValueError(f"Unknown @merge mode: {merge_mode!r}")


def parse_ckpt_spec(raw: str) -> CkptSpec:
    """Parse 'name=path', 'name=path@lm_alpha=0.6', or 'name=path@merge=<mode>'."""
    if "=" not in raw:
        raise ValueError(f"Invalid --ckpts entry (expected name=path[@lm_alpha=<float>|@merge=<mode>]): {raw!r}")
    name, rest = raw.split("=", 1)
    lm_alpha: float | None = None
    merge_mode: str | None = None
    if "@lm_alpha=" in rest:
        path_str, alpha_str = rest.split("@lm_alpha=", 1)
        lm_alpha = float(alpha_str)
        merge_mode = f"lm_alpha:{lm_alpha}"
        compute_vlm_merge_alpha("llm.embedder.embedding.weight", merge_mode)
    elif "@merge=" in rest:
        path_str, mode_str = rest.split("@merge=", 1)
        merge_mode = mode_str.strip()
        # Validate merge mode syntax upfront
        compute_vlm_merge_alpha("llm.embedder.embedding.weight", merge_mode)
    else:
        path_str = rest
    name = name.strip()
    path = Path(path_str.strip())
    if not name:
        raise ValueError(f"Empty checkpoint name in {raw!r}")
    return CkptSpec(name=name, path=path, lm_merge_alpha=lm_alpha, merge_mode=merge_mode)


def parse_gpu_list(raw: str) -> list[str]:
    gpus = [g.strip() for g in raw.split(",") if g.strip()]
    if not gpus:
        raise ValueError(f"Empty --gpus specification: {raw!r}")
    return gpus


def detect_rlinf_repo(explicit_repo: Path | None) -> Path:
    if explicit_repo is not None:
        return explicit_repo
    for cand in CANDIDATE_RLINF_REPOS:
        if (cand / "evaluations/molmobot/run_fast_eval.sh").is_file():
            return cand
    for cand in CANDIDATE_RLINF_REPOS:
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parents[2]


def is_vlm_key(k: str) -> bool:
    if k.startswith("img."):
        return True
    if k == "llm.embedder.embedding.weight":
        return True
    if k == "llm.final_norms.0.scale":
        return True
    if k.startswith("llm.layers."):
        rest = k.split(".", 3)[3]
        return (
            (".0." in ("." + rest))
            or rest.endswith(".0.scale")
            or rest.endswith(".0.weight")
            or rest.startswith("mlps.0.")
        )
    return False


# ---------------------------------------------------------------------------
# D09 Closed-Loop Evaluation (1 model per GPU in parallel via run_fast_eval.sh)
# ---------------------------------------------------------------------------


def _run_single_d09(
    spec: CkptSpec,
    gpu: str,
    *,
    output_dir: Path,
    rlinf_repo: Path,
    run_fast_eval: Path,
    panel: Path,
    mode: str,
    envs_per_gpu: int,
    ee_controller: str,
    idle_memory_mib: int,
    skip_existing: bool,
) -> tuple[str, int, float]:
    out_json = output_dir / f"d09_{spec.name}.json"
    out_log = output_dir / f"d09_{spec.name}.log"
    if skip_existing and out_json.is_file() and out_json.stat().st_size > 0:
        print(f"[{now_utc()}] [d09] Skipping {spec.name} (existing {out_json})", flush=True)
        return spec.name, 0, 0.0

    cache_dir = Path(f"/tmp/fast_eval_cache_{os.getpid()}_gpu{gpu}")
    (cache_dir / "warp_cache").mkdir(parents=True, exist_ok=True)
    (cache_dir / "matplotlib_cache").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["FAST_EVAL_CACHE_DIR"] = str(cache_dir)
    env["WARP_CACHE_PATH"] = str(cache_dir / "warp_cache")
    env["MPLCONFIGDIR"] = str(cache_dir / "matplotlib_cache")
    env["RLINF_REPO"] = str(rlinf_repo)

    cmd = [
        "bash",
        str(run_fast_eval),
        "--mode",
        mode,
        "--model",
        str(spec.path),
        "--panel",
        str(panel),
        "--output",
        str(out_json),
        "--gpus",
        str(gpu),
        "--envs-per-gpu",
        str(envs_per_gpu),
        "--ee-controller",
        ee_controller,
        "--idle-memory-mib",
        str(idle_memory_mib),
    ]
    t0 = time.monotonic()
    print(f"[{now_utc()}] [d09] Launching {spec.name} on GPU {gpu} -> {out_json}", flush=True)
    with out_log.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - t0
    print(
        f"[{now_utc()}] [d09] Finished {spec.name} on GPU {gpu} (rc={proc.returncode}, {elapsed:.1f}s)",
        flush=True,
    )
    return spec.name, proc.returncode, elapsed


def run_d09_parallel(
    specs: list[CkptSpec],
    gpus: list[str],
    args: argparse.Namespace,
    rlinf_repo: Path,
) -> dict[str, int]:
    run_fast_eval = args.run_fast_eval or (rlinf_repo / "evaluations/molmobot/run_fast_eval.sh")
    if not run_fast_eval.is_file():
        raise FileNotFoundError(f"run_fast_eval.sh not found: {run_fast_eval}")
    if not args.panel.is_file():
        raise FileNotFoundError(f"D09 eval panel not found: {args.panel}")

    # Filter out in-place merged specs (D09 fast_eval requires a materialized checkpoint directory)
    d09_specs = [s for s in specs if not s.has_inline_merge]
    skipped_inline = [s.name for s in specs if s.has_inline_merge]
    if skipped_inline:
        print(
            f"[{now_utc()}] [d09] Skipping in-place @lm_alpha/@merge specs for D09 (materialize first): {skipped_inline}",
            flush=True,
        )

    gpu_queue: Queue[str] = Queue()
    for g in gpus:
        gpu_queue.put(g)

    def _worker(spec: CkptSpec) -> tuple[str, int, float]:
        gpu = gpu_queue.get()
        try:
            return _run_single_d09(
                spec,
                gpu,
                output_dir=args.output_dir,
                rlinf_repo=rlinf_repo,
                run_fast_eval=run_fast_eval,
                panel=args.panel,
                mode=args.mode,
                envs_per_gpu=args.envs_per_gpu,
                ee_controller=args.ee_controller,
                idle_memory_mib=args.idle_memory_mib,
                skip_existing=args.skip_existing,
            )
        finally:
            gpu_queue.put(gpu)

    rc_map: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(len(gpus), len(d09_specs)))) as pool:
        futs = [pool.submit(_worker, spec) for spec in d09_specs]
        for fut in futs:
            name, rc, _ = fut.result()
            rc_map[name] = rc
    return rc_map


# ---------------------------------------------------------------------------
# Token-level Linear CKA (L00..L17) + Counterfactual 3D Shifts
# ---------------------------------------------------------------------------


def _setup_cka_runtime_env(rlinf_repo: Path) -> None:
    extra_paths = [
        str(rlinf_repo),
        str(DEFAULT_FA2_DIR),
        str(DEFAULT_RUNTIME / "overlay"),
        str(DEFAULT_RUNTIME / "sources/MolmoBot"),
        str(DEFAULT_RUNTIME / "sources/openpi/src"),
        str(DEFAULT_RUNTIME / "sources/openpi/packages/openpi-client/src"),
        str(DEFAULT_RUNTIME / "sources/lerobot"),
    ]
    for p in reversed(extra_paths):
        if Path(p).exists() and p not in sys.path:
            sys.path.insert(0, p)

    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", str(DEFAULT_RUNTIME / "openpi_cache"))
    os.environ.setdefault("HF_HOME", str(DEFAULT_RUNTIME / "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("MPLBACKEND", "Agg")


def _resolve_ref_assets_path(explicit: Path | None, ckpts: list[CkptSpec]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Missing --ref-assets file: {explicit}")
        return explicit
    if DEFAULT_REF_ASSETS.is_file():
        return DEFAULT_REF_ASSETS
    for spec in ckpts:
        for subdir in QTARGET_ASSET_SUBDIRS:
            cand = spec.path / subdir / "canonical_qtarget.json"
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Cannot resolve canonical_qtarget.json for pi05_base; pass --ref-assets explicitly (checked {DEFAULT_REF_ASSETS})."
    )


def run_cka_in_process(args: argparse.Namespace, specs: list[CkptSpec], rlinf_repo: Path) -> Path:
    """Execute exact verified rotation-invariant Linear CKA (L00..L17) + counterfactual 3D shifts on cuda:0."""
    _setup_cka_runtime_env(rlinf_repo)

    import cv2
    import numpy as np
    from omegaconf import OmegaConf
    import safetensors.torch
    import torch
    from torch.utils._pytree import tree_map

    from openpi.models.pi0_config import Pi0Config as OpenPiModelConfig
    from rlinf.data.datasets.openpi.control_schema import unnormalize
    from rlinf.data.datasets.openpi_official.action_space import EE_LOCAL_REPRESENTATION
    from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image
    from rlinf.data.datasets.openpi_official.qtarget import QtargetInputTransform
    from rlinf.models.embodiment.openpi import get_model
    from rlinf.models.embodiment.openpi.checkpoint import (
        _convert_official_openpi_keys,
        _normalize_state_dict,
    )
    from rlinf.models.embodiment.openpi.modules import model as openpi_model
    from rlinf.models.embodiment.openpi.qtarget import load_qtarget_assets
    from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict

    def _load_normalized_sd(ckpt_dir: Path) -> dict[str, torch.Tensor]:
        st_path = ckpt_dir / "model.safetensors"
        pt_path = ckpt_dir / "actor/model_state_dict/full_weights.pt"
        if st_path.is_file():
            raw = safetensors.torch.load_file(str(st_path), device="cpu")
            return _convert_official_openpi_keys(_normalize_state_dict(raw), str(st_path))
        if pt_path.is_file():
            raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
            ref = as_state_dict(raw)
            return _convert_official_openpi_keys(_normalize_state_dict(ref), str(pt_path))
        raise FileNotFoundError(f"No model weights found under {ckpt_dir}")

    ref_assets_path = _resolve_ref_assets_path(args.ref_assets, specs)

    def _load_model_once(model_dir: Path, device: torch.device) -> tuple[Any, Any, dict[str, Any], bool]:
        assets = load_qtarget_assets(model_dir, None)
        is_base = assets is None
        if is_base:
            assets = json.loads(ref_assets_path.read_text())

        norm = assets["normalization"]
        rep = norm.get("model_adapter", {}).get("action_representation")
        if rep != EE_LOCAL_REPRESENTATION:
            raise ValueError(f"Expected {EE_LOCAL_REPRESENTATION} at {model_dir}, got {rep}")

        cfg = OmegaConf.create(
            {
                "model_path": str(model_dir),
                "precision": "bf16",
                "pi05": True,
                "action_dim": 10,
                "num_action_chunks": 8,
                "num_steps": args.num_steps,
                "openpi": {
                    "task": "sft" if is_base else "eval",
                    "config_name": "molmobot_pickup",
                    "action_horizon": 8,
                    "action_chunk": 8,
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
        if is_base:
            model.image_keys = tuple(assets["image_keys"])

        transform_cfg = SimpleNamespace(
            model=OpenPiModelConfig(
                pi05=model.pi05,
                action_dim=model.action_dim,
                action_horizon=model.action_horizon,
                max_token_len=model.max_token_len,
                discrete_state_input=model._config.discrete_state_input,
            )
        )
        input_transform = QtargetInputTransform(transform_cfg, assets)
        return model, input_transform, assets, is_base

    def _load_real_raw_frames(probe_json: Path) -> list[dict[str, Any]]:
        probe_data = json.loads(probe_json.read_text())
        probe_root = probe_json.parent
        frames: list[dict[str, Any]] = []
        for entry in probe_data["frames"]:
            raw_images = {}
            for slot, rel_path in entry["images"].items():
                img_path = probe_root / rel_path
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Failed to read probe image: {img_path}")
                raw_images[slot] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append({**entry, "raw_images": raw_images})
        return frames

    def _make_transformed(
        input_transform: Any, raw_frames: list[dict[str, Any]], crop_mode: str
    ) -> list[dict[str, Any]]:
        out = []
        for f in raw_frames:
            imgs = {s: preprocess_molmo_image(rgb, slot=s, crop_mode=crop_mode) for s, rgb in f["raw_images"].items()}
            width = float(f.get("qpos_width_m", 0.084))
            out.append(
                input_transform(
                    {
                        "state": np.array([0.0] * 7 + [width], dtype=np.float32),
                        "state_mask": np.array([False] * 7 + [True], dtype=bool),
                        "image": imgs,
                        "prompt": f["prompt"],
                        "source_schema": "molmobot",
                    }
                )
            )
        return out

    @torch.no_grad()
    def _extract_prefix_kv(
        model: Any,
        transformed: list[dict[str, Any]],
        device: torch.device,
        retain_indices: list[int] | None = None,
    ) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor] | None,
    ]:
        k_acc: list[list[torch.Tensor]] = [[] for _ in range(18)]
        v_acc: list[list[torch.Tensor]] = [[] for _ in range(18)]
        masks: list[torch.Tensor] = []
        raw_k_acc: list[list[torch.Tensor]] | None = [[] for _ in range(18)] if retain_indices is not None else None
        raw_v_acc: list[list[torch.Tensor]] | None = [[] for _ in range(18)] if retain_indices is not None else None
        raw_masks: list[torch.Tensor] | None = [] if retain_indices is not None else None
        retain_pos = {idx: pos for pos, idx in enumerate(retain_indices)} if retain_indices is not None else {}

        for start in range(0, len(transformed), args.kv_batch_size):
            end = min(start + args.kv_batch_size, len(transformed))
            batch = tree_map(lambda *vals: torch.as_tensor(np.stack(vals), device=device), *transformed[start:end])
            obs = model._observation_to_device(batch)
            obs_pre = openpi_model.preprocess_observation(obs, train=False, image_keys=model.image_keys)
            _, prefix_mask, kv_cache = model.build_prefix_cache(obs_pre)
            mask_cpu = prefix_mask.bool().cpu()
            masks.append(mask_cpu)
            local_sel = [i - start for i in range(start, end) if i in retain_pos] if retain_indices is not None else []
            if raw_masks is not None and local_sel:
                raw_masks.append(mask_cpu[local_sel])
            for layer_idx in range(18):
                ck, cv = kv_cache[layer_idx]
                bsz, seq = ck.shape[0], ck.shape[1]
                k_acc[layer_idx].append(ck.reshape(bsz, seq, -1).float().cpu())
                v_acc[layer_idx].append(cv.reshape(bsz, seq, -1).float().cpu())
                if raw_k_acc is not None and raw_v_acc is not None and local_sel:
                    raw_k_acc[layer_idx].append(ck[local_sel].detach().cpu())
                    raw_v_acc[layer_idx].append(cv[local_sel].detach().cpu())
        full_mask = torch.cat(masks, dim=0)
        full_kv = [(torch.cat(k_acc[i], dim=0), torch.cat(v_acc[i], dim=0)) for i in range(18)]
        retained_prefix = None
        if retain_indices is not None and raw_k_acc is not None and raw_v_acc is not None and raw_masks is not None:
            raw_kv = [(torch.cat(raw_k_acc[i], dim=0), torch.cat(raw_v_acc[i], dim=0)) for i in range(18)]
            raw_mask = torch.cat(raw_masks, dim=0)
            retained_prefix = (raw_kv, raw_mask)
        return full_kv, full_mask, retained_prefix

    def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
        """Exact rotation- & isotropic-scale-invariant Linear CKA via D x D Gram trick."""
        xc = x - x.mean(dim=0, keepdim=True)
        yc = y - y.mean(dim=0, keepdim=True)
        xty = xc.T @ yc
        xtx = xc.T @ xc
        yty = yc.T @ yc
        num = float((xty * xty).sum().item())
        den = float(torch.sqrt((xtx * xtx).sum() * (yty * yty).sum()).item())
        return num / max(den, 1e-12)

    def _compute_layer_cka(
        base_kv: list[tuple[torch.Tensor, torch.Tensor]],
        cur_kv: list[tuple[torch.Tensor, torch.Tensor]],
        prefix_mask: torch.Tensor,
    ) -> dict[str, Any]:
        """Token-level Linear CKA of Value vectors vs pi05_base across L00..L17 for ext0, wrist, valid lang."""
        prefix_len = prefix_mask.shape[1]
        lang_mask = prefix_mask[:, 768:prefix_len]
        per_layer: dict[str, Any] = {}
        for layer_idx in range(18):
            _, bv = base_kv[layer_idx]
            _, cv = cur_kv[layer_idx]
            row: dict[str, float] = {}
            for mod, sl, m_opt in (
                ("ext0", slice(0, 256), None),
                ("wrist", slice(256, 512), None),
                ("lang", slice(768, prefix_len), lang_mask),
            ):
                bx = bv[:, sl]
                cx = cv[:, sl]
                if m_opt is not None:
                    bx = bx[m_opt]
                    cx = cx[m_opt]
                else:
                    bx = bx.reshape(-1, bx.shape[-1])
                    cx = cx.reshape(-1, cx.shape[-1])
                row[f"{mod}_V_cka"] = round(_linear_cka(bx, cx), 5)
            per_layer[f"L{layer_idx:02d}"] = row

        group_avg = {}
        for gname, l_range in (
            ("L0_5", range(0, 6)),
            ("L6_9", range(6, 10)),
            ("L10_15", range(10, 16)),
            ("L16_17", range(16, 18)),
        ):
            group_avg[gname] = {
                k: round(float(np.mean([per_layer[f"L{layer_idx:02d}"][k] for layer_idx in l_range])), 5)
                for k in per_layer["L00"]
            }
        return {"group_avg": group_avg, "per_layer": per_layer}

    @torch.no_grad()
    def _predict_actions(
        model: Any,
        assets: dict[str, Any],
        transformed: list[dict[str, Any]],
        device: torch.device,
        precomputed_prefix: tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        action_stats = assets["normalization"]["schemas"]["molmobot"]["action"]
        sampler = assets.get("sampler_contract") or {}
        phys_dim = (
            int(sampler["physical_action_dim"])
            if sampler.get("name") == "known_zero_linear_fm_padding"
            else None
        )
        all_v, all_a, all_p = [], [], []
        for start in range(0, len(transformed), args.cf_batch_size):
            end = min(start + args.cf_batch_size, len(transformed))
            b_len = end - start
            batch = tree_map(lambda *vals: torch.as_tensor(np.stack(vals), device=device), *transformed[start:end])
            obs = model._observation_to_device(batch)
            obs_pre = openpi_model.preprocess_observation(obs, train=False, image_keys=model.image_keys)
            if precomputed_prefix is not None:
                pre_kv, pre_mask = precomputed_prefix
                prefix_mask = pre_mask[start:end].to(device=device)
                kv_cache = tuple(
                    (k[start:end].to(device=device), v[start:end].to(device=device))
                    for k, v in pre_kv
                )
            else:
                _, prefix_mask, kv_cache = model.build_prefix_cache(obs_pre)
            attention = model.prepare_suffix_attention(prefix_mask, model.action_horizon)

            sv, sa, sp = [], [], []
            for seed in range(args.num_seeds):
                gen = torch.Generator(device=device).manual_seed(seed)
                x_t = (
                    torch.randn(
                        (1, model.action_horizon, model.action_dim),
                        generator=gen,
                        device=device,
                        dtype=torch.float32,
                    )
                    .expand(b_len, -1, -1)
                    .contiguous()
                )
                padding_noise = None if phys_dim is None else x_t[..., phys_dim:]
                dt = -1.0 / args.num_steps
                t = 1.0
                first_v = None
                while t >= -dt / 2:
                    t_tensor = torch.full((b_len,), t, device=device, dtype=torch.float32)
                    suffix_out = model.run_suffix(obs_pre, x_t, t_tensor, kv_cache, prefix_mask, attention=attention)
                    v_t = model.velocity_from_suffix(suffix_out)
                    if first_v is None:
                        first_v = v_t[..., :10].detach().cpu().numpy()
                    x_t = x_t + dt * v_t
                    t = t + dt
                    if padding_noise is not None:
                        x_t = torch.cat((x_t[..., :phys_dim], max(t, 0.0) * padding_noise), dim=-1)
                norm_pred = x_t[..., :10].detach().cpu().numpy()
                sv.append(first_v)
                sa.append(norm_pred)
                sp.append(unnormalize(norm_pred, action_stats))
            all_v.append(np.stack(sv, axis=1))
            all_a.append(np.stack(sa, axis=1))
            all_p.append(np.stack(sp, axis=1))
        return np.concatenate(all_v, axis=0), np.concatenate(all_a, axis=0), np.concatenate(all_p, axis=0)

    def _cf_shift_vectors(
        model: Any,
        input_transform: Any,
        assets: dict[str, Any],
        raw_frames: list[dict[str, Any]],
        crop_mode: str,
        device: torch.device,
        orig_transformed_sub: list[dict[str, Any]] | None = None,
        orig_prefix: tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Return mean 3D shift vector (N_grp, 3) in mm (orig - cf_scene) over paired seeds for each target group."""
        sub = [f for f in raw_frames if f["group"] in CF_TARGET_GROUPS]
        orig_prompts = [f["prompt"] for f in sub]
        cf_prompts = [build_cf_prompt(f["group"], f["prompt"]) for f in sub]

        def _transform_prompts(prompts: list[str]) -> list[dict[str, Any]]:
            return [
                input_transform(
                    {
                        "state": np.array([0.0] * 7 + [float(f.get("qpos_width_m", 0.084))], dtype=np.float32),
                        "state_mask": np.array([False] * 7 + [True], dtype=bool),
                        "image": {
                            s: preprocess_molmo_image(rgb, slot=s, crop_mode=crop_mode)
                            for s, rgb in f["raw_images"].items()
                        },
                        "prompt": p,
                        "source_schema": "molmobot",
                    }
                )
                for f, p in zip(sub, prompts, strict=True)
            ]

        trans_orig_sub = orig_transformed_sub if orig_transformed_sub is not None else _transform_prompts(orig_prompts)
        _, _, p_phys_orig = _predict_actions(
            model, assets, trans_orig_sub, device, precomputed_prefix=orig_prefix
        )
        p_orig = p_phys_orig[:, :, -1, :3] * 1000.0

        trans_cf_sub = _transform_prompts(cf_prompts)
        _, _, p_phys_cf = _predict_actions(model, assets, trans_cf_sub, device)
        p_cf = p_phys_cf[:, :, -1, :3] * 1000.0
        diff_seed_mean = (p_orig - p_cf).mean(axis=1)
        diff_norm_mean = np.linalg.norm(p_orig - p_cf, axis=-1).mean(axis=1)

        out_vecs: dict[str, np.ndarray] = {}
        out_norms: dict[str, float] = {}
        for g in CF_TARGET_GROUPS:
            idx = [i for i, f in enumerate(sub) if f["group"] == g]
            out_vecs[g] = diff_seed_mean[idx]
            out_norms[g] = round(float(diff_norm_mean[idx].mean()), 3)
        return out_vecs, out_norms

    def _apply_merge_inplace(model: Any, base_sd: dict[str, torch.Tensor], merge_mode: str) -> int:
        n_mod = 0
        with torch.no_grad():
            for pname, param in model.named_parameters():
                alpha = compute_vlm_merge_alpha(pname, merge_mode)
                if alpha is not None:
                    vb = base_sd[pname].to(device=param.device, dtype=torch.float32)
                    vf = param.data.float()
                    param.data.copy_(((1.0 - alpha) * vb + alpha * vf).to(param.dtype))
                    n_mod += 1
        return n_mod

    def _modality_cf_sensitivity(
        model: Any,
        input_transform: Any,
        assets: dict[str, Any],
        raw_frames: list[dict[str, Any]],
        crop_mode: str,
        device: torch.device,
        orig_transformed_all: list[dict[str, Any]],
        orig_all_prefix: tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor],
    ) -> dict[str, Any]:
        """Measure causal action sensitivity (mm & gripper delta) to ext0 blackout, wrist blackout, and arm state shift."""
        _, _, p_phys_orig = _predict_actions(
            model, assets, orig_transformed_all, device, precomputed_prefix=orig_all_prefix
        )
        p_orig = p_phys_orig[:, :, -1, :3] * 1000.0
        g_orig = p_phys_orig[:, :, -1, 9]

        def _build_mod_transformed(kind: str) -> list[dict[str, Any]]:
            out = []
            for f in raw_frames:
                imgs = {}
                for s, rgb in f["raw_images"].items():
                    if (kind == "ext0_blackout" and s == "base_0_rgb") or (
                        kind == "wrist_blackout" and s == "left_wrist_0_rgb"
                    ):
                        rgb_use = np.zeros_like(rgb)
                    else:
                        rgb_use = rgb
                    imgs[s] = preprocess_molmo_image(rgb_use, slot=s, crop_mode=crop_mode)
                width = float(f.get("qpos_width_m", 0.084))
                if kind == "state_shift":
                    st = np.array([0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, width], dtype=np.float32)
                    sm = np.array([True] * 8, dtype=bool)
                else:
                    st = np.array([0.0] * 7 + [width], dtype=np.float32)
                    sm = np.array([False] * 7 + [True], dtype=bool)
                out.append(
                    input_transform(
                        {
                            "state": st,
                            "state_mask": sm,
                            "image": imgs,
                            "prompt": f["prompt"],
                            "source_schema": "molmobot",
                        }
                    )
                )
            return out

        groups = sorted({f["group"] for f in raw_frames})
        out_metrics: dict[str, Any] = {"overall": {}, "per_group": {g: {} for g in groups}}
        for kind in ("ext0_blackout", "wrist_blackout", "state_shift"):
            trans_mod = _build_mod_transformed(kind)
            _, _, p_phys_mod = _predict_actions(model, assets, trans_mod, device)
            p_mod = p_phys_mod[:, :, -1, :3] * 1000.0
            g_mod = p_phys_mod[:, :, -1, 9]
            pos_mm = np.linalg.norm(p_orig - p_mod, axis=-1).mean(axis=1)
            grip_d = np.abs(g_orig - g_mod).mean(axis=1)
            out_metrics["overall"][f"{kind}_mm"] = round(float(pos_mm.mean()), 3)
            out_metrics["overall"][f"{kind}_grip"] = round(float(grip_d.mean()), 4)
            for g in groups:
                idx = [i for i, f in enumerate(raw_frames) if f["group"] == g]
                out_metrics["per_group"][g][f"{kind}_mm"] = round(float(pos_mm[idx].mean()), 3)
                out_metrics["per_group"][g][f"{kind}_grip"] = round(float(grip_d[idx].mean()), 4)
        ext_mm = out_metrics["overall"]["ext0_blackout_mm"]
        wr_mm = out_metrics["overall"]["wrist_blackout_mm"]
        out_metrics["overall"]["ext_to_wrist_ratio"] = round(ext_mm / max(wr_mm, 1e-6), 4)
        return out_metrics

    # Build ordered evaluation list: pi05_base first, then optional dir-ref ckpts, then user --ckpts (deduplicated)
    eval_specs: list[CkptSpec] = []
    seen_names: set[str] = set()

    def _add_spec(spec: CkptSpec) -> None:
        if spec.name not in seen_names:
            seen_names.add(spec.name)
            eval_specs.append(spec)

    _add_spec(CkptSpec(name="pi05_base", path=args.base_ckpt))
    dir_ref_names: list[str] = ["pi05_base"]
    if args.dir_ref_ckpts:
        for raw_ref in args.dir_ref_ckpts:
            rspec = parse_ckpt_spec(raw_ref)
            if rspec.path.exists():
                _add_spec(rspec)
                if rspec.name not in dir_ref_names:
                    dir_ref_names.append(rspec.name)
            else:
                print(f"[{now_utc()}] [cka] Optional dir-ref {rspec.name} not found at {rspec.path}; skipping.", flush=True)
    for spec in specs:
        _add_spec(spec)

    device = torch.device("cuda:0")
    raw_frames = _load_real_raw_frames(args.probe_json)
    need_base_sd = any(s.has_inline_merge for s in eval_specs)
    base_sd_cpu = _load_normalized_sd(args.base_ckpt) if need_base_sd else None

    base_kv = None
    shift_vecs_by_model: dict[str, dict[str, np.ndarray]] = {}
    results: dict[str, Any] = {
        "created_at": now_utc(),
        "base_ckpt": str(args.base_ckpt),
        "probe_json": str(args.probe_json),
        "num_seeds": args.num_seeds,
        "num_steps": args.num_steps,
        "run_modality_cf": bool(args.run_modality_cf),
        "models": {},
    }

    for spec in eval_specs:
        t0 = time.monotonic()
        model, input_transform, assets, _ = _load_model_once(spec.path, device=device)
        if spec.merge_mode is not None:
            assert base_sd_cpu is not None
            n_mod = _apply_merge_inplace(model, base_sd_cpu, spec.merge_mode)
            print(f"[cka] Applied in-place merge {spec.merge_mode} ({n_mod} params) on {spec.name}", flush=True)

        crop_mode = str(assets.get("image_crop_mode") or "ext11_wrist43")
        trans_orig = _make_transformed(input_transform, raw_frames, crop_mode)
        cf_indices = [i for i, f in enumerate(raw_frames) if f["group"] in CF_TARGET_GROUPS]
        retain_idx = list(range(len(raw_frames))) if args.run_modality_cf else cf_indices
        cur_kv, cur_mask, orig_retained_prefix = _extract_prefix_kv(
            model, trans_orig, device, retain_indices=retain_idx
        )
        if spec.name == "pi05_base":
            base_kv = cur_kv
            cka = None
        else:
            assert base_kv is not None
            cka = _compute_layer_cka(base_kv, cur_kv, cur_mask)

        assert orig_retained_prefix is not None
        if args.run_modality_cf:
            all_kv, all_mask = orig_retained_prefix
            orig_cf_prefix = (
                [(k[cf_indices], v[cf_indices]) for k, v in all_kv],
                all_mask[cf_indices],
            )
        else:
            orig_cf_prefix = orig_retained_prefix

        vecs, norms = _cf_shift_vectors(
            model,
            input_transform,
            assets,
            raw_frames,
            crop_mode,
            device,
            orig_transformed_sub=[trans_orig[i] for i in cf_indices],
            orig_prefix=orig_cf_prefix,
        )
        shift_vecs_by_model[spec.name] = vecs

        mod_cf = None
        if args.run_modality_cf:
            mod_cf = _modality_cf_sensitivity(
                model,
                input_transform,
                assets,
                raw_frames,
                crop_mode,
                device,
                orig_transformed_all=trans_orig,
                orig_all_prefix=orig_retained_prefix,
            )

        entry = {
            "checkpoint": str(spec.path),
            "lm_merge_alpha": spec.lm_merge_alpha,
            "merge_mode": spec.merge_mode,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "cka_vs_base": cka,
            "cf_pos_mm": norms,
        }
        if mod_cf is not None:
            entry["modality_cf"] = mod_cf
        results["models"][spec.name] = entry
        l13 = cka["per_layer"]["L13"] if cka else {"ext0_V_cka": 1.0, "wrist_V_cka": 1.0, "lang_V_cka": 1.0}
        l16_17 = cka["group_avg"]["L16_17"] if cka else {"ext0_V_cka": 1.0, "wrist_V_cka": 1.0, "lang_V_cka": 1.0}
        mod_str = ""
        if mod_cf is not None:
            ov = mod_cf["overall"]
            mod_str = f" | modCF(ext={ov['ext0_blackout_mm']:.1f},wr={ov['wrist_blackout_mm']:.1f},st={ov['state_shift_mm']:.1f}mm,e/w={ov['ext_to_wrist_ratio']:.2f})"
        print(
            "[cka] {:26s} ({:4.1f}s) | L13(e={:.3f},w={:.3f},l={:.3f}) L16_17(e={:.3f},l={:.3f}) | mm(multi={:.1f},cup={:.1f},trap={:.1f}){}".format(
                spec.name,
                entry["elapsed_s"],
                l13["ext0_V_cka"],
                l13["wrist_V_cka"],
                l13["lang_V_cka"],
                l16_17["ext0_V_cka"],
                l16_17["lang_V_cka"],
                norms["multi_pink_cube"],
                norms["cup_and_soda_can"],
                norms["ep2_foam_overdepth_trap"],
                mod_str,
            ),
            flush=True,
        )
        del model, cur_kv, orig_retained_prefix, orig_cf_prefix
        gc.collect()
        torch.cuda.empty_cache()

    for ref_name in dir_ref_names:
        if ref_name not in shift_vecs_by_model:
            continue
        ref_vecs = shift_vecs_by_model[ref_name]
        for mname, vecs in shift_vecs_by_model.items():
            align = {}
            for g in CF_TARGET_GROUPS:
                v_ref = ref_vecs[g]
                v_cur = vecs[g]
                ref_n = np.linalg.norm(v_ref, axis=-1, keepdims=True) + 1e-8
                cur_n = np.linalg.norm(v_cur, axis=-1, keepdims=True) + 1e-8
                cos_vals = (v_cur * v_ref).sum(axis=-1) / (cur_n[:, 0] * ref_n[:, 0])
                proj_mm = (v_cur * (v_ref / ref_n)).sum(axis=-1)
                align[g] = {
                    "dir_cos": round(float(cos_vals.mean()), 4),
                    "signed_proj_mm": round(float(proj_mm.mean()), 3),
                }
            results["models"][mname][f"dir_align_vs_{ref_name}"] = align

    out_json = args.cka_output or (args.output_dir / "cka_summary.json")
    atomic_write_json(out_json, results)
    print(f"[{now_utc()}] [cka] ALL_DONE -> {out_json}", flush=True)
    return out_json


def _launch_cka_subprocess(args: argparse.Namespace, cka_gpu: str, rlinf_repo: Path) -> int:
    py_exec = str(args.python) if args.python else (str(DEFAULT_VENV_PYTHON) if DEFAULT_VENV_PYTHON.is_file() else sys.executable)
    cka_log = args.output_dir / "cka.log"
    cka_out = args.cka_output or (args.output_dir / "cka_summary.json")

    cmd = [
        py_exec,
        "-u",
        str(Path(__file__).resolve()),
        "--_cka-worker",
        "--ckpts",
        *args.ckpts,
        "--output-dir",
        str(args.output_dir),
        "--gpus",
        cka_gpu,
        "--run-cka",
        "--rlinf-repo",
        str(rlinf_repo),
        "--base-ckpt",
        str(args.base_ckpt),
        "--probe-json",
        str(args.probe_json),
        "--cka-output",
        str(cka_out),
        "--num-seeds",
        str(args.num_seeds),
        "--num-steps",
        str(args.num_steps),
        "--kv-batch-size",
        str(args.kv_batch_size),
        "--cf-batch-size",
        str(args.cf_batch_size),
    ]
    if args.ref_assets is not None:
        cmd += ["--ref-assets", str(args.ref_assets)]
    if args.dir_ref_ckpts is not None:
        cmd += ["--dir-ref-ckpts", *args.dir_ref_ckpts]
    if args.run_modality_cf:
        cmd += ["--run-modality-cf"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cka_gpu)

    t0 = time.monotonic()
    print(f"[{now_utc()}] [cka] Launching CKA worker on GPU {cka_gpu} -> {cka_out} (log={cka_log})", flush=True)
    with cka_log.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    print(
        f"[{now_utc()}] [cka] Finished CKA worker on GPU {cka_gpu} (rc={proc.returncode}, {time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run parallel D09 closed-loop 200-case evaluation (1 model/GPU) and/or token-level Linear CKA (L00..L17) + counterfactual 3D shifts.",
    )
    p.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="One or more checkpoints as name=path (optional @lm_alpha=<float> or @merge=<mode> suffix for in-place CKA/CF control).",
    )
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for D09 JSON/logs and CKA summary/log.")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g. '0,1,2' or '0,1,2,3').")
    p.add_argument("--run-d09", action="store_true", help="Run D09 closed-loop evaluation via run_fast_eval.sh (1 model/GPU).")
    p.add_argument("--run-cka", action="store_true", help="Run Linear CKA (L00..L17) + counterfactual 3D shift diagnostics.")
    p.add_argument(
        "--run-modality-cf",
        action="store_true",
        help="Inside --run-cka, also measure causal action sensitivity (mm & gripper delta) to ext0 blackout, wrist blackout, and arm state shift.",
    )
    p.add_argument(
        "--cka-gpu",
        default=None,
        help="Dedicated GPU ID for CKA (if omitted and --run-d09 is set, uses a spare GPU from --gpus if available, else runs on gpus[0] after D09).",
    )
    p.add_argument("--python", type=Path, default=None, help="Python executable for CKA subprocess (defaults to runtime venv python).")
    p.add_argument("--rlinf-repo", type=Path, default=None, help="RLinf repo containing evaluations/molmobot/run_fast_eval.sh.")
    p.add_argument("--run-fast-eval", type=Path, default=None, help="Explicit path to run_fast_eval.sh.")
    p.add_argument("--panel", type=Path, default=DEFAULT_D09_PANEL, help="D09 evaluation panel JSON.")
    p.add_argument("--mode", default="molmobot")
    p.add_argument("--envs-per-gpu", type=int, default=8)
    p.add_argument("--ee-controller", default="cartesian")
    p.add_argument("--idle-memory-mib", type=int, default=500)
    p.add_argument("--skip-existing", action="store_true", help="Skip D09 models whose d09_<name>.json already exists.")

    # CKA & counterfactual options
    p.add_argument("--base-ckpt", type=Path, default=DEFAULT_BASE_CKPT, help="pi05_base checkpoint for CKA reference.")
    p.add_argument(
        "--dir-ref-ckpts",
        nargs="*",
        default=[f"I_ep1={DEFAULT_I_EP1_CKPT}"],
        help="Optional name=path reference checkpoints for counterfactual directional alignment (pass empty --dir-ref-ckpts to disable).",
    )
    p.add_argument("--probe-json", type=Path, default=DEFAULT_PROBE_JSON, help="Real FR3 PROBE_V2_FRAMES.json path.")
    p.add_argument("--ref-assets", type=Path, default=None, help="Fallback canonical_qtarget.json for pi05_base.")
    p.add_argument("--cka-output", type=Path, default=None, help="Output JSON path for CKA results (default: <output-dir>/cka_summary.json).")
    p.add_argument("--num-seeds", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--kv-batch-size", type=int, default=21)
    p.add_argument("--cf-batch-size", type=int, default=22)
    p.add_argument("--_cka-worker", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.run_d09 and not args.run_cka:
        parser.error("Specify at least one of --run-d09 or --run-cka.")

    specs = [parse_ckpt_spec(raw) for raw in args.ckpts]
    gpus = parse_gpu_list(args.gpus)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rlinf_repo = detect_rlinf_repo(args.rlinf_repo)

    if args._cka_worker:
        run_cka_in_process(args, specs, rlinf_repo)
        return 0

    failures: list[str] = []
    if args.run_d09 and args.run_cka:
        d09_count = sum(1 for s in specs if not s.has_inline_merge)
        if args.cka_gpu is not None:
            cka_gpu = str(args.cka_gpu).strip()
            d09_gpus = [g for g in gpus if g != cka_gpu] or gpus
            run_cka_concurrent = cka_gpu not in d09_gpus
        elif len(gpus) > d09_count and d09_count > 0:
            cka_gpu = gpus[-1]
            d09_gpus = gpus[:-1]
            run_cka_concurrent = True
        else:
            cka_gpu = gpus[0]
            d09_gpus = gpus
            run_cka_concurrent = False

        if run_cka_concurrent:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_d09: Future[dict[str, int]] = pool.submit(run_d09_parallel, specs, d09_gpus, args, rlinf_repo)
                fut_cka: Future[int] = pool.submit(_launch_cka_subprocess, args, cka_gpu, rlinf_repo)
                d09_rcs = fut_d09.result()
                cka_rc = fut_cka.result()
        else:
            d09_rcs = run_d09_parallel(specs, d09_gpus, args, rlinf_repo)
            cka_rc = _launch_cka_subprocess(args, cka_gpu, rlinf_repo)

        failures.extend(f"d09:{name}(rc={rc})" for name, rc in d09_rcs.items() if rc != 0)
        if cka_rc != 0:
            failures.append(f"cka(rc={cka_rc})")
    elif args.run_d09:
        d09_rcs = run_d09_parallel(specs, gpus, args, rlinf_repo)
        failures.extend(f"d09:{name}(rc={rc})" for name, rc in d09_rcs.items() if rc != 0)
    else:
        cka_gpu = str(args.cka_gpu).strip() if args.cka_gpu is not None else gpus[0]
        cka_rc = _launch_cka_subprocess(args, cka_gpu, rlinf_repo)
        if cka_rc != 0:
            failures.append(f"cka(rc={cka_rc})")

    if failures:
        print(f"[{now_utc()}] FAILED: {', '.join(failures)}", flush=True)
        return 1
    print(f"[{now_utc()}] ALL_EVALS_DONE -> {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
