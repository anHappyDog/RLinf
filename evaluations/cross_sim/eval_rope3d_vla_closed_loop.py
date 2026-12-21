#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop evaluator for ``RoPE3DActionDiT`` across MuJoCo, ManiSkill3, and LIBERO."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import inspect
import json
import multiprocessing as mp
import os
import sys
import threading
import time
import types
import urllib.request
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import connection as mp_connection
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _prepare_standalone_imports() -> None:
    if importlib.util.find_spec("ray") is not None:
        return
    pkgs = (
        "rlinf",
        "rlinf.models",
        "rlinf.models.embodiment",
        "rlinf.data",
        "rlinf.data.datasets",
        "rlinf.data.datasets.openpi_official",
    )
    for pkg in pkgs:
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(_REPO_ROOT / Path(*pkg.split(".")))]  # type: ignore[attr-defined]
            sys.modules[pkg] = mod


_prepare_standalone_imports()

from evaluations.cross_sim import (  # noqa: E402
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    robodojo_env,
    robolab_env,
    stress_test,
)
from evaluations.cross_sim import eval_three_module_closed_loop as e3m  # noqa: E402
from evaluations.cross_sim import geometry_3d_probe as g3d  # noqa: E402
from evaluations.cross_sim import vlm_point_query as vpq  # noqa: E402
from rlinf.data.datasets.openpi_official.action_space import (  # noqa: E402
    rotation_from_6d,
    rotation_to_6d,
)
from rlinf.models.embodiment.rope3d_vla import (  # noqa: E402
    PRIMITIVE_NAME_TO_ID,
    SEG_DEST,
    SEG_TARGET,
    RoPE3DActionDiT,
    RoPE3DVlaConfig,
    VlmHeadProfile,
    compute_observer_axes_base,
    extract_vlm_s_for_views,
    extract_vlm_text_embeddings,
    lift_multiview_depth_to_tokens,
    load_vlm_head_profile,
    reproject_s_rel_multiview,
    resolve_primitive_id,
)
from rlinf.models.embodiment.rope3d_vla.dp3_baseline import (  # noqa: E402
    DP3ActionPolicy,
    DP3Config,
)

TRAIN_CONTROL_HZ = 500.0 / 33.0
TRAIN_STEP_DT_S = 33.0 / 500.0
_LIBERO_CAM_OBS_NAMES = ("agentview_image", "robot0_eye_in_hand_image")


def derive_ode_noise(
    eval_seed: int,
    case_id: str,
    chunk_idx: int,
    horizon: int,
    action_dim: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Deterministic initial ODE noise ``(H, D)`` invariant to episode order and batch size."""
    case_crc = zlib.crc32(str(case_id).encode("utf-8")) & 0xFFFFFFFF
    seed = int(
        np.random.SeedSequence(
            [int(eval_seed), case_crc, int(chunk_idx)]
        ).generate_state(1)[0]
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        (int(horizon), int(action_dim)),
        generator=gen,
        dtype=torch.float32,
    ).to(device)


def _derive_episode_rng(
    eval_seed: int, case_id: str, ep_seed: int
) -> np.random.Generator:
    """Derive per-episode noise RNG folding ``eval_seed`` without altering scene layout seed."""
    case_crc = zlib.crc32(str(case_id).encode("utf-8")) & 0xFFFFFFFF
    return np.random.default_rng(
        np.random.SeedSequence([int(eval_seed), case_crc, int(ep_seed)])
    )


def _set_libero_camera_rendering(env: Any, enabled: bool) -> None:
    """Toggle robosuite camera observables on/off without importing Ray-dependent venv."""
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    observables = getattr(rob, "_observables", None)
    if observables is None:
        return
    for name in _LIBERO_CAM_OBS_NAMES:
        if name in observables:
            observables[name]._enabled = enabled


def _lat_stats(xs: list[float]) -> dict[str, float | None]:
    if not xs:
        return {"mean_ms": None, "p50_ms": None, "p95_ms": None}
    a = np.asarray(xs, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
    }


def _map_bucket(raw: str, ok: bool, wrong_lift: bool, contact: bool) -> str:
    if ok:
        return "success"
    low = raw.lower()
    if "error" in low:
        return "error"
    if wrong_lift or "wrong" in low:
        return "wrong_target"
    if any(k in low for k in ("place", "drop", "stack", "dest")):
        return "place_fail"
    if "approach" in low:
        return "approach_miss"
    if any(k in low for k in ("grasp", "slip", "lift")):
        return "grasp_fail"
    if "timeout" in low:
        return "timeout"
    return "grasp_fail" if contact else "approach_miss"


def _upsample_frustum_outputs(
    depth_m: torch.Tensor,
    normal_cam: torch.Tensor,
    confidence: torch.Tensor,
    overlap_mask: torch.Tensor,
    hw: tuple[int, int],
    *,
    mask_non_overlap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-item wrapper around ``upsample_frustum_outputs``."""
    from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
        upsample_frustum_outputs,
    )

    dm, nc, cf = upsample_frustum_outputs(
        depth_m,
        normal_cam,
        confidence,
        overlap_mask,
        hw,
        mask_non_overlap=mask_non_overlap,
    )
    return dm[0], nc[0], cf[0]


class DepthAdapter:
    """Adapter supporting ``gt`` simulator depth or Track 1 ``FrustumDepthHead``."""

    def __init__(
        self,
        source: str,
        ckpt_path: Path | None,
        dev: torch.device,
        dinov2_path: Path | None = None,
        mask_non_overlap: bool = False,
        profile_latency: bool = False,
    ) -> None:
        self.source, self.dev, self.model, self.dino = source, dev, None, None
        self.mask_non_overlap = bool(mask_non_overlap)
        self.profile_latency = bool(profile_latency)
        self._mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self._sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        if source == "frustum_head":
            if ckpt_path is None:
                raise ValueError(
                    "--depth-ckpt required for --depth-source frustum_head"
                )
            from transformers import AutoModel

            from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
                FrustumDepthConfig,
                FrustumDepthHead,
            )

            root = ckpt_path.parent if ckpt_path.is_file() else ckpt_path
            if (root / "actor").is_dir():
                root = root / "actor"
            cfg_p = root / "config.json"
            cfg = (
                FrustumDepthConfig.from_dict(json.loads(cfg_p.read_text("utf-8")))
                if cfg_p.is_file()
                else FrustumDepthConfig()
            )
            w_p = ckpt_path if ckpt_path.is_file() else (root / "model.pt")
            if not w_p.is_file():
                w_p = root / "model_state_dict" / "full_weights.pt"
            self.model = FrustumDepthHead(cfg).to(dev).eval()
            sd = torch.load(w_p, map_location="cpu", weights_only=True)
            self.model.load_state_dict({e3m._strip_key(k): v for k, v in sd.items()})
            self.dino = (
                AutoModel.from_pretrained(str(dinov2_path or g3d.DEFAULT_DINOV2_DIR))
                .to(dev)
                .eval()
            )

    @torch.inference_mode()
    def predict(
        self,
        frames: list[e3m.MultiModalFrame],
        *,
        return_tensors: bool = False,
    ) -> tuple[list[Any], list[Any | None], list[Any | None], float]:
        """Return ``(depths_m, normals_base, confs, latency_ms)`` (on-device when ``return_tensors=True``)."""
        t0, n = time.perf_counter(), len(frames)
        if self.source == "gt":
            ds = [np.asarray(f.depth_m, dtype=np.float32) for f in frames]
            return ds, [None] * n, [None] * n, (time.perf_counter() - t0) * 1e3
        from torch.nn import functional as F

        from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
            build_frustum_cost_volume,
            compute_ref_affinity_3x3,
        )

        rgbs = np.stack([f.rgb for f in frames])
        ho, wo = int(rgbs.shape[1]), int(rgbs.shape[2])
        dh, dw = self.model.config.dino_hw
        gh, gw = dh // 14, dw // 14
        x = torch.from_numpy(rgbs).permute(0, 3, 1, 2).to(self.dev).float() / 255.0
        x = F.interpolate(x, (dh, dw), mode="bicubic", antialias=True).clamp(0, 1)
        with torch.amp.autocast(
            self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"
        ):
            tok = self.dino(pixel_values=(x - self._mu) / self._sd).last_hidden_state[
                :, 1:
            ]
        feats = F.normalize(
            tok.float().transpose(1, 2).reshape(1, n, -1, gh, gw), dim=2
        )
        intrs = torch.tensor(
            [f.intrinsics for f in frames], device=self.dev, dtype=torch.float32
        )[None]
        c2bs = torch.tensor(
            np.stack([f.cam2base_cv for f in frames]),
            device=self.dev,
            dtype=torch.float32,
        )[None]
        ds_out: list[Any] = []
        ns_out: list[Any] = []
        cs_out: list[Any] = []
        for vi in range(n):
            srcs = [j for j in range(n) if j != vi]
            dr = (0.08, 1.5) if vi == 0 else (0.25, 2.5)
            vol, ld, _ = build_frustum_cost_volume(
                feats,
                intrs,
                c2bs,
                ref_idx=vi,
                src_indices=srcs,
                orig_hw=(ho, wo),
                depth_range=dr,
                num_planes=self.model.config.num_planes,
            )
            ref_aff = (
                compute_ref_affinity_3x3(feats[:, vi])
                if self.model.config.affinity_agg_passes > 0
                else None
            )
            pred = self.model(vol, ld, ref_affinity=ref_aff)
            dm, nc, cf = _upsample_frustum_outputs(
                pred["depth_m"],
                pred["normal_cam"],
                pred["confidence"],
                pred["overlap_mask"],
                (ho, wo),
                mask_non_overlap=self.mask_non_overlap,
            )
            nb = (
                F.normalize(nc, dim=0, eps=1e-6).permute(1, 2, 0)
                @ c2bs[0, vi, :3, :3].T
            )
            if return_tensors:
                ds_out.append(dm)
                ns_out.append(nb)
                cs_out.append(cf)
            else:
                ds_out.append(dm.cpu().numpy())
                ns_out.append(nb.cpu().numpy())
                cs_out.append(cf.cpu().numpy())
        if self.profile_latency and self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        return ds_out, ns_out, cs_out, (time.perf_counter() - t0) * 1e3


def _resolve_ckpt_root_and_cfg(
    ckpt_path: Path,
) -> tuple[Path, Path, RoPE3DVlaConfig | DP3Config]:
    ckpt = Path(ckpt_path).expanduser().resolve()
    if ckpt.name == "full_weights.pt":
        root = ckpt.parent.parent
    else:
        root = ckpt / "actor" if (ckpt / "actor").is_dir() else ckpt
    cfg_dict = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg: RoPE3DVlaConfig | DP3Config
    if cfg_dict.get("model_type") == "DP3ActionPolicy":
        cfg = DP3Config.from_dict(cfg_dict)
    else:
        cfg = RoPE3DVlaConfig.from_dict(cfg_dict)
    w_p = ckpt if ckpt.is_file() else (root / "model_state_dict" / "full_weights.pt")
    return root, w_p, cfg


def _validate_eval_contract(
    cfg: RoPE3DVlaConfig | DP3Config, args: argparse.Namespace
) -> None:
    """Fail fast on incompatible checkpoint, environment, and grounding arguments."""
    is_anchor = cfg.conditioning_mode == "anchor_point"
    if is_anchor != (args.grounding_mode == "anchor_point"):
        raise ValueError(
            f"Checkpoint conditioning_mode={cfg.conditioning_mode!r} disagrees with "
            f"--grounding-mode {args.grounding_mode!r}"
        )
    if is_anchor:
        src_m = str(args.anchor_source)
        if cfg.use_dense_mask and src_m not in (
            "t0_static_mask",
            "per_step_mask",
            "none",
        ):
            raise ValueError(
                f"Checkpoint use_dense_mask=True disagrees with --anchor-source {src_m!r}"
            )
        if (not cfg.use_dense_mask) and src_m in ("t0_static_mask", "per_step_mask"):
            raise ValueError(
                f"Checkpoint use_dense_mask=False disagrees with --anchor-source {src_m!r}"
            )
        if args.env in ("robolab", "robodojo") and src_m not in ("vllm_point", "none"):
            raise ValueError(
                f"--env {args.env!r} has no GT segmentation masks; "
                "use --anchor-source vllm_point or none"
            )
        if src_m == "vllm_point" and not getattr(args, "vlm_url", None):
            raise ValueError(
                "--vlm-url is required for anchor_point with --anchor-source vllm_point"
            )
    else:
        if args.env in ("robolab", "robodojo") and (
            args.grounding_mode == "oracle_role"
            or (
                args.grounding_mode == "shuffled_s"
                and getattr(args, "shuffle_source", "oracle_role") == "oracle_role"
            )
        ):
            raise ValueError(
                f"--env {args.env!r} has no GT segmentation masks; oracle_role is unsupported"
            )
        txt_vlm = getattr(args, "text_embed_vlm_path", None) or getattr(
            args, "vlm_model_path", None
        )
        if cfg.text_dim > 256 and txt_vlm is None:
            raise ValueError(
                f"Checkpoint text_dim={cfg.text_dim} requires --vlm-model-path "
                "or --text-embed-vlm-path to avoid silent random hash text embeddings"
            )
        need_vlm = args.grounding_mode == "live_vlm_s" or (
            args.grounding_mode == "shuffled_s"
            and getattr(args, "shuffle_source", "oracle_role") == "live_vlm_s"
        )
        if need_vlm and getattr(args, "vlm_model_path", None) is None:
            raise ValueError("--vlm-model-path is required for live_vlm_s")
    if bool(getattr(args, "counterfactual_swap", False)):
        if not (args.env == "libero" and args.libero_eval_mode == "pick"):
            raise ValueError(
                "--counterfactual-swap is only supported for --env libero --libero-eval-mode pick"
            )
        if is_anchor and str(args.anchor_source) == "vllm_point":
            raise ValueError(
                "--counterfactual-swap is incompatible with --anchor-source vllm_point"
            )
        if args.grounding_mode == "live_vlm_s" or (
            args.grounding_mode == "shuffled_s"
            and getattr(args, "shuffle_source", "oracle_role") == "live_vlm_s"
        ):
            raise ValueError(
                "--counterfactual-swap is incompatible with live_vlm_s grounding"
            )
    if int(getattr(args, "num_envs", 1)) <= 0:
        raise ValueError(
            f"Expected positive --num-envs, got {getattr(args, 'num_envs', 1)}"
        )


class RoPE3DClosedLoopAgent:
    """Policy, grounding, and depth runner for closed-loop evaluation."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dev = torch.device(
            args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.use_amp = self.dev.type == "cuda" and args.precision == "bf16"
        self.profile_latency = bool(getattr(args, "profile_latency", False))
        root, w_p, cfg = _resolve_ckpt_root_and_cfg(Path(args.ckpt))
        self.is_anchor_model = cfg.conditioning_mode == "anchor_point"
        _validate_eval_contract(cfg, args)
        self.model: RoPE3DActionDiT | DP3ActionPolicy = (
            DP3ActionPolicy(cfg).to(self.dev).eval()
            if isinstance(cfg, DP3Config)
            else RoPE3DActionDiT(cfg).to(self.dev).eval()
        )
        sd = torch.load(w_p, map_location="cpu", weights_only=True)
        self.model.load_state_dict(
            {e3m._strip_key(k): v for k, v in sd.items()}, strict=True
        )
        self._vllm_opener: urllib.request.OpenerDirector | None = None
        self._vllm_chat_url: str | None = None
        self._vllm_pool: ThreadPoolExecutor | None = None
        if self.is_anchor_model and args.anchor_source == "vllm_point":
            self._vllm_opener = vpq.build_vllm_opener()
            self._vllm_chat_url = f"{str(args.vlm_url).rstrip('/')}/v1/chat/completions"
            self._vllm_pool = ThreadPoolExecutor(max_workers=2)
        self.depth = DepthAdapter(
            args.depth_source,
            args.depth_ckpt,
            self.dev,
            args.dinov2_model_path,
            mask_non_overlap=bool(getattr(args, "mask_non_overlap", False)),
            profile_latency=self.profile_latency,
        )
        self.vlm_model: Any = None
        self.vlm_proc: Any = None
        prof_path = args.vlm_head_profile or (
            root / "vlm_head_profile.json"
            if (root / "vlm_head_profile.json").is_file()
            else None
        )
        self.head_profile: VlmHeadProfile | None = (
            load_vlm_head_profile(prof_path) if prof_path is not None else None
        )
        need_vlm = args.grounding_mode == "live_vlm_s" or (
            args.grounding_mode == "shuffled_s" and args.shuffle_source == "live_vlm_s"
        )
        if need_vlm:
            import transformers
            from transformers import AutoConfig, AutoProcessor

            mp_p = str(args.vlm_model_path.expanduser().resolve())
            mtype = AutoConfig.from_pretrained(mp_p).model_type
            cls_name = (
                "Qwen2_5_VLForConditionalGeneration"
                if mtype == "qwen2_5_vl"
                else "Qwen3VLForConditionalGeneration"
            )
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                raise ImportError(
                    f"{cls_name} unavailable in transformers=={transformers.__version__}"
                )
            self.vlm_model = cls.from_pretrained(
                mp_p,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                device_map=str(self.dev),
            ).eval()
            self.vlm_proc = AutoProcessor.from_pretrained(mp_p)
        self._text_cache: dict[str, dict[str, Any]] = {}
        self._text_tok: Any = None
        self._text_ew: torch.Tensor | None = None
        self._text_vlm_model: Any = None
        self._text_vlm_proc: Any = None

    def close(self) -> None:
        if self._vllm_pool is not None:
            self._vllm_pool.shutdown(wait=False, cancel_futures=True)
            self._vllm_pool = None

    def needs_gt_seg(self, chunk_idx: int) -> bool:
        """Return whether GT segmentation masks are required at ``chunk_idx``."""
        if self.is_anchor_model:
            src_m = str(self.args.anchor_source)
            if src_m in ("vllm_point", "none"):
                return False
            if src_m in ("oracle_t0", "t0_static_mask"):
                return int(chunk_idx) == 0
            return True
        if self.args.grounding_mode == "live_vlm_s" or (
            self.args.grounding_mode == "shuffled_s"
            and getattr(self.args, "shuffle_source", "oracle_role") == "live_vlm_s"
        ):
            return False
        return True

    def _ensure_text_backend(self) -> None:
        txt_vlm = (
            getattr(self.args, "text_embed_vlm_path", None) or self.args.vlm_model_path
        )
        if txt_vlm is None:
            return
        mode = self.model.config.text_repr_mode
        if mode == "embed":
            if self._text_tok is None or self._text_ew is None:
                from transformers import AutoTokenizer

                from rlinf.models.embodiment.rope3d_vla.dataset import (
                    _load_embed_weight,
                )

                mp_ = Path(txt_vlm).expanduser().resolve()
                self._text_tok = AutoTokenizer.from_pretrained(str(mp_), use_fast=True)
                self._text_ew = _load_embed_weight(mp_)
        elif mode == "echo_hidden":
            reuse_vlm = (
                self.vlm_model is not None
                and self.vlm_proc is not None
                and getattr(self.args, "text_embed_vlm_path", None) is None
            )
            if reuse_vlm:
                self._text_vlm_model = self.vlm_model
                self._text_vlm_proc = self.vlm_proc
            elif self._text_vlm_model is None or self._text_vlm_proc is None:
                from rlinf.models.embodiment.rope3d_vla.dataset import (
                    _load_vlm_model_and_processor,
                )

                self._text_vlm_model, self._text_vlm_proc, _ = (
                    _load_vlm_model_and_processor(
                        txt_vlm, str(self.dev), attn_implementation="sdpa"
                    )
                )

    def precompute_texts(self, prompts: Sequence[str]) -> None:
        """Batch-extract and cache text embeddings for all unique uncached prompts."""
        if self.is_anchor_model:
            return
        missing = list(dict.fromkeys(p for p in prompts if p not in self._text_cache))
        if not missing:
            return
        txt_vlm = (
            getattr(self.args, "text_embed_vlm_path", None) or self.args.vlm_model_path
        )
        self._ensure_text_backend()
        mode = self.model.config.text_repr_mode
        max_tok = int(self.args.max_text_tokens)
        if mode == "embed" and self._text_ew is not None:
            from rlinf.models.embodiment.rope3d_vla.dataset import (
                parse_entity_token_roles,
            )

            tdim = int(self._text_ew.shape[1])
            for p in missing:
                it = parse_entity_token_roles(p, self._text_tok, max_tokens=max_tok)
                emb = torch.zeros((max_tok, tdim), dtype=torch.float16)
                val = torch.zeros((max_tok,), dtype=torch.bool)
                n = int(it["num_tokens"])
                if n > 0:
                    val[:n] = True
                    emb[:n] = self._text_ew[
                        torch.tensor(it["input_ids"][:n], dtype=torch.long)
                    ].to(torch.float16)
                self._text_cache[p] = {
                    "t_txt": emb.float().to(self.dev),
                    "valid": val.to(self.dev),
                    "parsed": it,
                }
            return

        tc = extract_vlm_text_embeddings(
            missing,
            vlm_model_path=txt_vlm,
            max_tokens=max_tok,
            fallback_dim=self.model.config.text_dim,
            text_repr_mode=mode,
            text_layer_frac=self.model.config.text_layer_frac,
            device=str(self.dev),
            vlm_model=self._text_vlm_model if mode == "echo_hidden" else None,
            vlm_processor=self._text_vlm_proc if mode == "echo_hidden" else None,
        )
        for i, p in enumerate(missing):
            self._text_cache[p] = {
                "t_txt": tc["embeds"][i].float().to(self.dev),
                "valid": tc["valid_mask"][i].to(self.dev),
                "parsed": tc["parsed"][i],
            }

    def _get_text(self, prompt: str) -> dict[str, Any]:
        if prompt not in self._text_cache:
            self.precompute_texts([prompt])
        return self._text_cache[prompt]

    @staticmethod
    def _extract_mask_3d_points(
        dm: np.ndarray,
        fr: e3m.MultiModalFrame,
        mask: np.ndarray,
        max_pts: int = 64,
    ) -> np.ndarray | None:
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return None
        if ys.size > max_pts * 4:
            idx = np.linspace(0, ys.size - 1, max_pts * 4).round().astype(np.int64)
            ys, xs = ys[idx], xs[idx]
        d = np.asarray(dm, dtype=np.float32)
        h, w = int(d.shape[0]), int(d.shape[1])
        offsets = np.arange(-2, 3, dtype=np.int64)
        oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
        oy_f = oy.ravel()[None, :]
        ox_f = ox.ravel()[None, :]
        ry = ys[:, None] + oy_f
        rx = xs[:, None] + ox_f
        in_b = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
        patch = d[np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)]
        ok = in_b & np.isfinite(patch) & (patch > 0.05) & (patch < 3.0)
        has_r2 = ok.any(axis=1)

        z_vals = np.full(ys.shape[0], np.nan, dtype=np.float32)
        if np.any(has_r2):
            masked = np.where(ok[has_r2], patch[has_r2], np.nan)
            z_vals[has_r2] = np.nanmedian(masked, axis=1).astype(np.float32)

        fx, fy, cx, cy = (float(v) for v in fr.intrinsics)
        rot = np.asarray(fr.cam2base_cv[:3, :3], dtype=np.float32)
        trans = np.asarray(fr.cam2base_cv[:3, 3], dtype=np.float32)

        pts_list: list[np.ndarray] = []
        valid_mask = np.isfinite(z_vals)
        if np.any(valid_mask):
            u = xs[valid_mask].astype(np.float32) + 0.5
            v = ys[valid_mask].astype(np.float32) + 0.5
            zv = z_vals[valid_mask]
            p_cam = np.stack([(u - cx) * zv / fx, (v - cy) * zv / fy, zv], axis=-1)
            pts_list.append(p_cam @ rot.T + trans[None, :])

        # Fallback for sparse pixels with no valid depth within radius 2.
        miss_idx = np.nonzero(~valid_mask)[0]
        if miss_idx.size > 0:
            fb_pts = []
            for mi in miss_idx:
                p3 = vpq.unproject_pixel_to_base(
                    d,
                    fr.intrinsics,
                    fr.cam2base_cv,
                    float(xs[mi]) + 0.5,
                    float(ys[mi]) + 0.5,
                )
                if p3 is not None:
                    fb_pts.append(p3)
            if fb_pts:
                pts_list.append(np.asarray(fb_pts, dtype=np.float32))

        if not pts_list:
            return None
        arr = pts_list[0] if len(pts_list) == 1 else np.concatenate(pts_list, axis=0)
        if arr.shape[0] <= max_pts:
            return arr
        idx = np.linspace(0, arr.shape[0] - 1, max_pts).round().astype(np.int64)
        return arr[idx]

    @staticmethod
    def _fps_select(pts: np.ndarray, k: int) -> np.ndarray:
        n = int(pts.shape[0])
        mean = pts.mean(axis=0, keepdims=True)
        sel = [int(np.argmin(np.sum((pts - mean) ** 2, axis=-1)))]
        min_d = np.linalg.norm(pts - pts[sel[0]], axis=-1)
        for _ in range(1, k):
            if len(sel) < n:
                nxt = int(np.argmax(min_d))
                sel.append(nxt)
                min_d = np.minimum(min_d, np.linalg.norm(pts - pts[nxt], axis=-1))
            else:
                sel.append(sel[-1])
        return pts[sel]

    @staticmethod
    def _depth_to_numpy(d: Any) -> np.ndarray:
        if isinstance(d, torch.Tensor):
            return d.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.asarray(d, dtype=np.float32)

    def _resolve_episode_anchors(
        self,
        ext_f: e3m.MultiModalFrame,
        wrist_f: e3m.MultiModalFrame,
        depths: list[Any],
        prompt: str,
        need_dest: bool,
        rng: np.random.Generator,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor | None],
        float,
        list[str],
    ]:
        """Resolve static t=0 3D surface anchor points (source, optional dest) in base frame."""
        v_ms = 0.0
        vlm_errors: list[str] = []
        kpr = int(self.model.config.points_per_role)
        nr = int(self.model.config.num_anchors)
        ka = nr * kpr
        pos = np.zeros((ka, 3), dtype=np.float32)
        val = np.zeros((ka,), dtype=bool)
        t0_pools: list[torch.Tensor | None] = [None] * nr
        src_mode = str(self.args.anchor_source)
        if src_mode in ("none", "per_step_mask"):
            return (
                torch.from_numpy(pos).to(self.dev),
                torch.from_numpy(val).to(self.dev),
                t0_pools,
                v_ms,
                vlm_errors,
            )
        depths_np = [self._depth_to_numpy(d) for d in depths]
        if src_mode == "t0_static_mask":
            for slot, attr in ((0, "target_mask"), (1, "dest_mask")):
                if slot == 1 and not need_dest:
                    continue
                for dm, fr in ((depths_np[1], ext_f), (depths_np[0], wrist_f)):
                    pts = self._extract_mask_3d_points(
                        dm, fr, np.asarray(getattr(fr, attr), dtype=bool), max_pts=64
                    )
                    if pts is not None:
                        t0_pools[slot] = torch.from_numpy(pts).to(self.dev)
                        break
            return (
                torch.from_numpy(pos).to(self.dev),
                torch.from_numpy(val).to(self.dev),
                t0_pools,
                v_ms,
                vlm_errors,
            )
        if src_mode == "vllm_point":
            assert self._vllm_opener is not None and self._vllm_chat_url is not None
            h, w = int(ext_f.rgb.shape[0]), int(ext_f.rgb.shape[1])
            t_v0 = time.perf_counter()
            data_url = vpq._rgb_to_data_url(ext_f.rgb)
            if need_dest:
                pool = self._vllm_pool
                if pool is not None:
                    fut_s = pool.submit(
                        vpq.query_native_point_vllm,
                        self._vllm_opener,
                        self._vllm_chat_url,
                        str(self.args.vlm_model),
                        ext_f.rgb,
                        prompt,
                        role="target",
                        data_url=data_url,
                    )
                    fut_d = pool.submit(
                        vpq.query_native_point_vllm,
                        self._vllm_opener,
                        self._vllm_chat_url,
                        str(self.args.vlm_model),
                        ext_f.rgb,
                        prompt,
                        role="dest",
                        data_url=data_url,
                    )
                    pt_s, _, err_s, _ = fut_s.result()
                    pt_d, _, err_d, _ = fut_d.result()
                else:
                    with ThreadPoolExecutor(max_workers=2) as tmp_pool:
                        fut_s = tmp_pool.submit(
                            vpq.query_native_point_vllm,
                            self._vllm_opener,
                            self._vllm_chat_url,
                            str(self.args.vlm_model),
                            ext_f.rgb,
                            prompt,
                            role="target",
                            data_url=data_url,
                        )
                        fut_d = tmp_pool.submit(
                            vpq.query_native_point_vllm,
                            self._vllm_opener,
                            self._vllm_chat_url,
                            str(self.args.vlm_model),
                            ext_f.rgb,
                            prompt,
                            role="dest",
                            data_url=data_url,
                        )
                        pt_s, _, err_s, _ = fut_s.result()
                        pt_d, _, err_d, _ = fut_d.result()
                v_ms = (time.perf_counter() - t_v0) * 1e3
            else:
                pt_s, dt_s, err_s, _ = vpq.query_native_point_vllm(
                    self._vllm_opener,
                    self._vllm_chat_url,
                    str(self.args.vlm_model),
                    ext_f.rgb,
                    prompt,
                    role="target",
                    data_url=data_url,
                )
                pt_d, err_d = None, None
                v_ms = dt_s

            if err_s is not None:
                vlm_errors.append(f"target:{err_s}")
                print(f"[warn] vllm_point target query error: {err_s}", flush=True)
            if pt_s is not None:
                p3 = vpq.unproject_pixel_to_base(
                    depths_np[1],
                    ext_f.intrinsics,
                    ext_f.cam2base_cv,
                    pt_s[0] / 1000.0 * w,
                    pt_s[1] / 1000.0 * h,
                )
                if p3 is not None:
                    pos[:kpr], val[:kpr] = p3, True
                else:
                    vlm_errors.append("target:invalid_depth_at_point")
            if need_dest:
                if err_d is not None:
                    vlm_errors.append(f"dest:{err_d}")
                    print(f"[warn] vllm_point dest query error: {err_d}", flush=True)
                if pt_d is not None:
                    p3d = vpq.unproject_pixel_to_base(
                        depths_np[1],
                        ext_f.intrinsics,
                        ext_f.cam2base_cv,
                        pt_d[0] / 1000.0 * w,
                        pt_d[1] / 1000.0 * h,
                    )
                    if p3d is not None:
                        pos[kpr : 2 * kpr], val[kpr : 2 * kpr] = p3d, True
                    else:
                        vlm_errors.append("dest:invalid_depth_at_point")
        else:
            # oracle_t0: K visible interior surface pixels from t=0 GT mask (zero subsequent masks).
            for slot, attr in ((0, "target_mask"), (1, "dest_mask")):
                if slot == 1 and not need_dest:
                    continue
                s0, s1 = slot * kpr, (slot + 1) * kpr
                for dm, fr in ((depths_np[1], ext_f), (depths_np[0], wrist_f)):
                    m = np.asarray(getattr(fr, attr), dtype=bool)
                    if kpr == 1:
                        ys, xs = np.nonzero(m)
                        if ys.size == 0:
                            continue
                        cu, cv = float(xs.mean()), float(ys.mean())
                        bi = int(np.argmin((xs - cu) ** 2 + (ys - cv) ** 2))
                        p3 = vpq.unproject_pixel_to_base(
                            dm,
                            fr.intrinsics,
                            fr.cam2base_cv,
                            float(xs[bi]) + 0.5,
                            float(ys[bi]) + 0.5,
                        )
                        if p3 is not None:
                            pos[s0], val[s0] = p3, True
                            break
                    else:
                        pts = self._extract_mask_3d_points(dm, fr, m, max_pts=64)
                        if pts is not None:
                            pos[s0:s1] = self._fps_select(pts, kpr)
                            val[s0:s1] = True
                            break
        noise_mm = float(getattr(self.args, "anchor_noise_mm", 0.0))
        if noise_mm > 0.0 and bool(val.any()):
            sigma_m = noise_mm / 1000.0
            pos[val] += rng.normal(0.0, sigma_m, size=pos[val].shape).astype(np.float32)
        return (
            torch.from_numpy(pos).to(self.dev),
            torch.from_numpy(val).to(self.dev),
            t0_pools,
            v_ms,
            vlm_errors,
        )

    def _infer_primitive_id(self, prompt: str) -> int:
        if self.args.env == "libero":
            return resolve_primitive_id(
                "place" if self.args.libero_eval_mode == "e2e" else "pick",
                prompt=prompt,
            )
        if self.args.env == "robolab":
            return resolve_primitive_id(
                robolab_env.infer_robolab_task_intent(
                    str(self.args.task_suite), prompt
                ),
                prompt=prompt,
            )
        if self.args.env == "robodojo":
            return resolve_primitive_id(
                robodojo_env.infer_robodojo_task_intent(str(self.args.task_suite)),
                prompt=prompt,
            )
        return resolve_primitive_id(str(self.args.task_suite), prompt=prompt)

    def _prepare_single_obs(
        self,
        wrist_f: e3m.MultiModalFrame,
        ext_f: e3m.MultiModalFrame,
        prompt: str,
        ee_p: np.ndarray,
        ee_r: np.ndarray,
        grip_norm: float,
        prev_delta: np.ndarray,
        chunk_idx: int,
        cached_s: dict[str, Any] | list[torch.Tensor] | None,
        rng: np.random.Generator,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None, float, float]:
        """Build single-item model observation dict ``(obs, s_state, depth_ms, vlm_ms)``."""
        depths, norms, confs, d_ms = self.depth.predict(
            [wrist_f, ext_f], return_tensors=True
        )
        if self.is_anchor_model:
            s_state = cached_s if isinstance(cached_s, dict) else None
            v_ms = 0.0
            prim_id = self._infer_primitive_id(prompt)
            need_dest = prim_id in (
                PRIMITIVE_NAME_TO_ID["place"],
                PRIMITIVE_NAME_TO_ID["stack"],
                PRIMITIVE_NAME_TO_ID["push"],
            )
            if s_state is None or "anchor_pos" not in s_state:
                anc_pos, anc_val, t0_pools, v_ms, vlm_errs = (
                    self._resolve_episode_anchors(
                        ext_f, wrist_f, depths, prompt, need_dest, rng
                    )
                )
                s_state = {
                    "anchor_pos": anc_pos,
                    "anchor_valid": anc_val,
                    "t0_pools": t0_pools,
                    "vlm_errors": vlm_errs,
                }
            need_seg = (
                bool(self.model.config.use_dense_mask)
                and str(self.args.anchor_source) == "per_step_mask"
            )
            seg_maps = (
                [
                    np.where(
                        f.target_mask,
                        SEG_TARGET,
                        np.where(f.dest_mask, SEG_DEST, 0),
                    ).astype(np.uint8)
                    for f in (wrist_f, ext_f)
                ]
                if need_seg
                else None
            )
            toks = lift_multiview_depth_to_tokens(
                depths,
                [wrist_f.cam2base_cv, ext_f.cam2base_cv],
                [wrist_f.intrinsics, ext_f.intrinsics],
                grid_sizes=((32, 32), (16, 16)),
                normals_base=norms,
                confidences=confs,
                seg_maps=seg_maps,
                device=self.dev,
            )
            obs_ax = compute_observer_axes_base(
                torch.as_tensor(ext_f.cam2base_cv, dtype=torch.float32, device=self.dev)
            )
            p_scene_t = toks["p_scene"][None].to(self.dev)
            conf_t = toks["conf"][None].to(self.dev)
            sv_t = toks["scene_valid"][None].to(self.dev)
            if getattr(self.args, "drop_ext", False):
                sv_t = sv_t.clone()
                conf_t = conf_t.clone()
                sv_t[:, 1024:] = False
                conf_t[:, 1024:] = 0.0
            local_r = float(getattr(self.args, "local_radius_m", 0.0))
            if local_r > 0.0:
                p_ee_t = torch.as_tensor(
                    ee_p, dtype=torch.float32, device=self.dev
                ).view(1, 1, 3)
                keep = (p_scene_t - p_ee_t).norm(dim=-1) <= local_r
                anc_p = s_state["anchor_pos"]
                anc_v = s_state["anchor_valid"]
                for k in range(int(anc_p.shape[0])):
                    if bool(anc_v[k]):
                        keep = keep | (
                            (p_scene_t - anc_p[k].view(1, 1, 3)).norm(dim=-1) <= local_r
                        )
                sv_t = sv_t & keep
                conf_t = torch.where(keep[..., None], conf_t, 0.0)
            obs: dict[str, torch.Tensor] = {
                "p_scene": p_scene_t,
                "n_scene": toks["n_scene"][None].to(self.dev),
                "log_rho": toks["log_rho"][None].to(self.dev),
                "conf": conf_t,
                "scene_valid": sv_t,
                "anchor_pos": s_state["anchor_pos"][None],
                "anchor_valid": s_state["anchor_valid"][None],
                "primitive_id": torch.tensor(
                    [prim_id], dtype=torch.long, device=self.dev
                ),
                "p_ee": torch.as_tensor(
                    ee_p, dtype=torch.float32, device=self.dev
                ).view(1, 1, 3),
                "r_ee": torch.as_tensor(
                    ee_r, dtype=torch.float32, device=self.dev
                ).view(1, 1, 3, 3),
                "grip": torch.tensor(
                    [[[float(grip_norm)]]], dtype=torch.float32, device=self.dev
                ),
                "prev_delta": torch.as_tensor(
                    prev_delta, dtype=torch.float32, device=self.dev
                ).view(1, 1, 9),
                "obs_axes": obs_ax.view(1, 1, 6),
            }
            if bool(self.model.config.use_dense_mask):
                n_tok = int(p_scene_t.shape[1])
                dm_t = torch.zeros(
                    (1, n_tok, int(self.model.config.num_anchors)),
                    dtype=torch.float32,
                    device=self.dev,
                )
                if str(self.args.anchor_source) == "per_step_mask":
                    seg_t = toks["seg_ids"].to(self.dev)
                    dm_t[0, :, 0] = ((seg_t == SEG_TARGET) & sv_t[0]).float()
                    dm_t[0, :, 1] = ((seg_t == SEG_DEST) & sv_t[0]).float()
                else:
                    for ch, pool_t in enumerate(s_state.get("t0_pools", [])):
                        if pool_t is not None and pool_t.shape[0] > 0:
                            d_min = torch.cdist(p_scene_t[0], pool_t).amin(dim=-1)
                            dm_t[0, :, ch] = ((d_min <= 0.025) & sv_t[0]).float()
                obs["dense_mask"] = dm_t
            return obs, s_state, d_ms, v_ms

        txt = self._get_text(prompt)
        v_ms, use_vlm = 0.0, self.vlm_model is not None
        s_state = {"s_maps": cached_s} if isinstance(cached_s, list) else cached_s
        s_maps = s_state["s_maps"] if s_state is not None else None
        refreshed = False
        if use_vlm and (
            s_maps is None or chunk_idx % max(1, self.args.vlm_refresh_every) == 0
        ):
            t0 = time.perf_counter()
            use_echo = bool(
                getattr(self.args, "echo_prefill", False)
                or self.model.config.echo_prefill
            )
            s_maps = extract_vlm_s_for_views(
                self.vlm_model,
                self.vlm_proc,
                [wrist_f.rgb, ext_f.rgb],
                prompt,
                max_tokens=self.args.max_text_tokens,
                head_profile=self.head_profile,
                echo_prefill=use_echo,
            )
            if self.profile_latency and self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            v_ms = (time.perf_counter() - t0) * 1e3
            s_state = {
                "s_maps": s_maps,
                "keyframes": [
                    (
                        s_maps[0],
                        np.asarray(wrist_f.cam2base_cv, dtype=np.float32),
                        np.asarray(wrist_f.intrinsics, dtype=np.float32),
                        (int(wrist_f.rgb.shape[0]), int(wrist_f.rgb.shape[1])),
                    ),
                    (
                        s_maps[1],
                        np.asarray(ext_f.cam2base_cv, dtype=np.float32),
                        np.asarray(ext_f.intrinsics, dtype=np.float32),
                        (int(ext_f.rgb.shape[0]), int(ext_f.rgb.shape[1])),
                    ),
                ],
            }
            refreshed = True
        segs = (
            None
            if use_vlm
            else [
                np.where(
                    f.target_mask, SEG_TARGET, np.where(f.dest_mask, SEG_DEST, 0)
                ).astype(np.uint8)
                for f in (wrist_f, ext_f)
            ]
        )
        toks = lift_multiview_depth_to_tokens(
            depths,
            [wrist_f.cam2base_cv, ext_f.cam2base_cv],
            [wrist_f.intrinsics, ext_f.intrinsics],
            grid_sizes=((32, 32), (16, 16)),
            normals_base=norms,
            confidences=confs,
            s_rel_maps=s_maps,
            seg_maps=segs,
            device=self.dev,
        )
        if use_vlm:
            s_rel = toks["s_rel"].to(self.dev)
            if (
                not refreshed
                and bool(getattr(self.args, "warp_cached_vlm_s", False))
                and s_state is not None
                and "keyframes" in s_state
            ):
                nw = 32 * 32
                rw_w = reproject_s_rel_multiview(
                    toks["p_scene"][:nw].to(self.dev),
                    s_state["keyframes"],
                )
                sv_w = toks["scene_valid"][:nw].to(self.dev)
                rw_w = torch.where(sv_w[:, None], rw_w, torch.full_like(rw_w, -2.0))
                s_rel = torch.cat((rw_w, s_rel[nw:]), dim=0)
        else:
            seg, pi = toks["seg_ids"], txt["parsed"]
            s_rel = torch.full(
                (seg.shape[0], self.args.max_text_tokens), -2.0, device=self.dev
            )
            tr = torch.nonzero(seg == SEG_TARGET, as_tuple=False).squeeze(-1)
            if tr.numel() > 0 and pi["target_indices"]:
                s_rel[
                    tr[:, None],
                    torch.tensor(pi["target_indices"], device=self.dev)[None, :],
                ] = 4.0
            dr = torch.nonzero(seg == SEG_DEST, as_tuple=False).squeeze(-1)
            if dr.numel() > 0 and pi["dest_indices"]:
                s_rel[
                    dr[:, None],
                    torch.tensor(pi["dest_indices"], device=self.dev)[None, :],
                ] = 4.0
        if self.args.grounding_mode == "shuffled_s":
            s_rel = s_rel[
                torch.from_numpy(rng.permutation(s_rel.shape[0])).to(self.dev)
            ]
        obs_ax = compute_observer_axes_base(
            torch.as_tensor(ext_f.cam2base_cv, dtype=torch.float32, device=self.dev)
        )
        conf_t = toks["conf"][None].to(self.dev)
        sv_t = toks["scene_valid"][None].to(self.dev)
        if getattr(self.args, "drop_ext", False):
            # Default wrist grid is 32x32=1024 tokens; mask external view tokens cleanly.
            sv_t = sv_t.clone()
            conf_t = conf_t.clone()
            sv_t[:, 1024:] = False
            conf_t[:, 1024:] = 0.0
        obs = {
            "p_scene": toks["p_scene"][None].to(self.dev),
            "n_scene": toks["n_scene"][None].to(self.dev),
            "log_rho": toks["log_rho"][None].to(self.dev),
            "conf": conf_t,
            "scene_valid": sv_t,
            "s_rel": s_rel[None],
            "t_txt": txt["t_txt"][None],
            "text_valid_mask": txt["valid"][None],
            "p_ee": torch.as_tensor(ee_p, dtype=torch.float32, device=self.dev).view(
                1, 1, 3
            ),
            "r_ee": torch.as_tensor(ee_r, dtype=torch.float32, device=self.dev).view(
                1, 1, 3, 3
            ),
            "grip": torch.tensor(
                [[[float(grip_norm)]]], dtype=torch.float32, device=self.dev
            ),
            "prev_delta": torch.as_tensor(
                prev_delta, dtype=torch.float32, device=self.dev
            ).view(1, 1, 9),
            "obs_axes": obs_ax.view(1, 1, 6),
        }
        return obs, s_state, d_ms, v_ms

    @torch.inference_mode()
    def predict_batch(
        self,
        items: list[dict[str, Any]],
    ) -> tuple[np.ndarray, list[dict[str, Any] | None], list[dict[str, float]]]:
        """Predict 10D action chunks for a batch of active episodes with deterministic ODE noise."""
        if not items:
            c = self.model.config
            return (
                np.zeros((0, c.action_horizon, c.action_dim), dtype=np.float32),
                [],
                [],
            )
        obs_list: list[dict[str, torch.Tensor]] = []
        s_states: list[dict[str, Any] | None] = []
        d_ms_list: list[float] = []
        v_ms_list: list[float] = []
        noises: list[torch.Tensor] = []
        c = self.model.config
        default_seed = int(getattr(self.args, "seed", 0))
        for it in items:
            obs_i, s_i, d_ms, v_ms = self._prepare_single_obs(
                it["wrist_f"],
                it["ext_f"],
                it["prompt"],
                it["ee_p"],
                it["ee_r"],
                float(it["grip_norm"]),
                it["prev_delta"],
                int(it["chunk_idx"]),
                it.get("cached_s"),
                it["rng"],
            )
            obs_list.append(obs_i)
            s_states.append(s_i)
            d_ms_list.append(d_ms)
            v_ms_list.append(v_ms)
            noises.append(
                derive_ode_noise(
                    int(it.get("eval_seed", default_seed)),
                    str(it.get("case_id", "ep")),
                    int(it["chunk_idx"]),
                    c.action_horizon,
                    c.action_dim,
                    self.dev,
                )
            )
        tp0 = time.perf_counter()
        batched_obs = {
            k: torch.cat([o[k] for o in obs_list], dim=0) for k in obs_list[0]
        }
        noise_b = torch.stack(noises, dim=0)
        with torch.amp.autocast(
            self.dev.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            chunks = (
                self.model.sample_actions(
                    batched_obs,
                    num_steps=self.args.ode_steps,
                    noise=noise_b,
                )
                .float()
                .cpu()
                .numpy()
            )
        if self.profile_latency and self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        p_ms_per_item = (time.perf_counter() - tp0) * 1e3 / max(1, len(items))
        lat_list = [
            {
                "depth_ms": d_ms_list[i],
                "vlm_ms": v_ms_list[i],
                "policy_ms": p_ms_per_item,
                "total_ms": d_ms_list[i] + v_ms_list[i] + p_ms_per_item,
            }
            for i in range(len(items))
        ]
        return chunks, s_states, lat_list

    @torch.inference_mode()
    def predict_chunk(
        self,
        wrist_f: e3m.MultiModalFrame,
        ext_f: e3m.MultiModalFrame,
        prompt: str,
        ee_p: np.ndarray,
        ee_r: np.ndarray,
        grip_norm: float,
        prev_delta: np.ndarray,
        chunk_idx: int,
        cached_s: dict[str, Any] | list[torch.Tensor] | None,
        rng: np.random.Generator,
        *,
        case_id: str = "ep",
        eval_seed: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, float]]:
        """Predict one 10D action chunk and return ``(chunk, cached_s, latencies)``."""
        chunks, s_states, lat_list = self.predict_batch(
            [
                {
                    "wrist_f": wrist_f,
                    "ext_f": ext_f,
                    "prompt": prompt,
                    "ee_p": ee_p,
                    "ee_r": ee_r,
                    "grip_norm": grip_norm,
                    "prev_delta": prev_delta,
                    "chunk_idx": chunk_idx,
                    "cached_s": cached_s,
                    "rng": rng,
                    "case_id": case_id,
                    "eval_seed": (
                        int(getattr(self.args, "seed", 0))
                        if eval_seed is None
                        else int(eval_seed)
                    ),
                }
            ]
        )
        return chunks[0], s_states[0], lat_list[0]


def _compute_prev_delta_from_chunk(
    last_chunk: np.ndarray, exec_horizon: int
) -> np.ndarray:
    """Reconstruct last 1-step backward delta in endpoint EE frame from predicted chunk."""
    hi = max(0, min(exec_horizon, int(last_chunk.shape[0])) - 1)
    p_cur = np.asarray(last_chunk[hi, :3], dtype=np.float64)
    r_cur = rotation_from_6d(np.asarray(last_chunk[hi, 3:9], dtype=np.float64))
    if hi > 0:
        p_prev = np.asarray(last_chunk[hi - 1, :3], dtype=np.float64)
        r_prev = rotation_from_6d(np.asarray(last_chunk[hi - 1, 3:9], dtype=np.float64))
    else:
        p_prev = np.zeros(3, dtype=np.float64)
        r_prev = np.eye(3, dtype=np.float64)
    return np.concatenate(
        (r_cur.T @ (p_cur - p_prev), rotation_to_6d(r_cur.T @ r_prev))
    ).astype(np.float32)


def _compute_measured_prev_delta(
    cur_p: np.ndarray,
    cur_r: np.ndarray,
    prev_p: np.ndarray,
    prev_r: np.ndarray,
    step_div: float | int,
    *,
    step_dt_s: float | None = None,
) -> np.ndarray:
    """Normalize multi-step measured EE displacement to 1-step backward delta at training rate."""
    if step_dt_s is not None:
        div = max(1e-6, float(step_div) * (float(step_dt_s) / TRAIN_STEP_DT_S))
    else:
        div = float(max(1, step_div))
    dp_1 = (cur_p - prev_p) / div
    dr_1 = Rotation.from_rotvec(
        Rotation.from_matrix(cur_r.T @ prev_r).as_rotvec() / div
    ).as_matrix()
    return np.concatenate((cur_r.T @ dp_1, rotation_to_6d(dr_1))).astype(np.float32)


def _capture_with_seg_flag(
    capture_fn: Callable[..., tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]],
    need_seg: bool,
) -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
    if len(inspect.signature(capture_fn).parameters) >= 1:
        return capture_fn(need_seg)
    return capture_fn()


def _rollout_loop(
    agent: RoPE3DClosedLoopAgent,
    prompt: str,
    max_steps: int,
    max_gw: float,
    capture_fn: Callable[..., tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]],
    ee_fn: Callable[[], tuple[np.ndarray, np.ndarray]],
    gw_fn: Callable[[], float],
    exec_fn: Callable[[np.ndarray, int], tuple[int, bool]],
    seed: int,
    on_chunk: Callable[[dict[str, Any] | None], None] | None = None,
    *,
    case_id: str = "ep",
    step_dt_s: float | None = None,
    ep_meta: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    lats: dict[str, list[float]] = {
        k: [] for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    eval_seed = int(getattr(agent.args, "seed", 0))
    rng = _derive_episode_rng(eval_seed, case_id, int(seed))
    prev_p, prev_r = ee_fn()
    prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
    prev_mode = getattr(agent.args, "prev_delta_mode", "measured")
    last_chunk: np.ndarray | None = None
    cached_s: dict[str, Any] | None = None
    step, ci, last_ran = 0, 0, 1
    while step < max_steps:
        need_seg = agent.needs_gt_seg(ci)
        ext_f, wri_f = _capture_with_seg_flag(capture_fn, need_seg)
        cur_p, cur_r = ee_fn()
        if ci > 0:
            if prev_mode == "zero":
                prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
            elif prev_mode == "pred" and last_chunk is not None:
                prev_d = _compute_prev_delta_from_chunk(
                    last_chunk, agent.args.exec_horizon
                )
            else:
                prev_d = _compute_measured_prev_delta(
                    cur_p, cur_r, prev_p, prev_r, last_ran, step_dt_s=step_dt_s
                )
        prev_p, prev_r = cur_p.copy(), cur_r.copy()
        gn = float(np.clip(gw_fn() / max(max_gw, 1e-6), 0.0, 1.0))
        chunk, cached_s, lc = agent.predict_chunk(
            wri_f,
            ext_f,
            prompt,
            cur_p,
            cur_r,
            gn,
            prev_d,
            ci,
            cached_s,
            rng,
            case_id=case_id,
            eval_seed=eval_seed,
        )
        if (
            ep_meta is not None
            and isinstance(cached_s, dict)
            and "vlm_errors" in cached_s
        ):
            ep_meta["vlm_errors"] = list(cached_s["vlm_errors"])
        if on_chunk is not None:
            on_chunk(cached_s)
        last_chunk = chunk
        for k, v in lc.items():
            lats[k].append(v)
        ran, done = exec_fn(chunk, agent.args.exec_horizon)
        last_ran = max(1, ran)
        step, ci = step + last_ran, ci + 1
        if done:
            break
    return lats


def _make_error_episode(
    case_id: str,
    prompt: str,
    exc: BaseException,
) -> dict[str, Any]:
    empty_lats = {
        k: _lat_stats([]) for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    return {
        "case_id": case_id,
        "prompt": prompt,
        "success": False,
        "failure_bucket": "error",
        "raw_bucket": "error",
        "error": f"{type(exc).__name__}:{exc}",
        "vlm_error_count": 0,
        "vlm_errors": [],
        "latency": empty_lats,
    }


def _attach_vlm_meta(rec: dict[str, Any], ep_meta: dict[str, Any]) -> dict[str, Any]:
    errs = list(ep_meta.get("vlm_errors") or [])
    rec["vlm_error_count"] = len(errs)
    if errs:
        rec["vlm_errors"] = errs
    return rec


def _run_mujoco_dp(agent: RoPE3DClosedLoopAgent, ep_idx: int) -> dict[str, Any]:
    ep_seed = agent.args.seed + ep_idx
    case_id = f"dp_{agent.args.task_suite}_{ep_idx:03d}_s{ep_seed}"
    prompt_str = str(agent.args.task_suite)
    try:
        e3m._ensure_vla_sim_datagen_importable()
        from vla_sim_datagen.backends import get_backend
        from vla_sim_datagen.config import get_preset
        from vla_sim_datagen.embodiments import get_embodiment
        from vla_sim_datagen.geometry import cam2world_gl_to_cv
        from vla_sim_datagen.randomizers import build_default_randomization_pipeline
        from vla_sim_datagen.scene.builder import SceneBuilder
        from vla_sim_datagen.scene.catalog import TextureLibrary
        from vla_sim_datagen.tasks import TrajectoryRecorder, get_task

        from evaluations.vla_sim.rollout import (
            EE_LOCAL_REPRESENTATION,
            classify_failure_bucket,
            compute_ee_controller_target,
            decode_action_chunk_world,
        )

        dp_cfg = get_preset(
            agent.args.task_suite, embodiment=agent.args.robot_uid or "fr3_robotiq2f85"
        )
        if agent.args.target_dz_cm != 0.0:
            dz = agent.args.target_dz_cm / 100.0
            dp_cfg.randomization.table_z_offset_range_m = (dz, dz)
        max_steps = agent.args.max_steps or int(dp_cfg.task.max_policy_steps)
        rw, rh = (
            int(dp_cfg.embodiment.render_size[0]),
            int(dp_cfg.embodiment.render_size[1]),
        )
        emb, backend, task = (
            get_embodiment(dp_cfg.embodiment),
            get_backend(dp_cfg.runtime.backend_name),
            get_task(dp_cfg),
        )
        tlib = getattr(task, "_tex_lib", None) or TextureLibrary(
            dp_cfg.task.textures_dir_path, dp_cfg.randomization.texture_size
        )
        rng = np.random.default_rng(ep_seed)
        rp = build_default_randomization_pipeline(dp_cfg, tlib)
        sp = rp.sample_phase(["surface"], rng, {})["surface"]
        sr = rp.get("surface")
        layout = task.sample_layout(rng, emb, sr)
        prompt_str = str(layout.prompt)
        ws = dp_cfg.workspace
        cx, cy = (
            0.5 * (ws.workspace_xy_min[0] + ws.workspace_xy_max[0]),
            0.5 * (ws.workspace_xy_min[1] + ws.workspace_xy_max[1]),
        )
        tz = sr.support_surface_z(cx, cy)
        ctx = {
            "table_z_offset_m": sp["table_z_offset_m"],
            "table_z_center": tz,
            "wall_aabbs": sp.get("wall_aabbs", []),
            "robot_base_pose": emb.base_pose_matrix(),
            "critical_corners_world": layout.critical_corners_world,
            "workspace_center_world": [cx, cy, tz + 0.03],
            "sightline_points": emb.default_sightline_points(),
            "supports_midair_recovery": layout.supports_midair_recovery,
            "target_entity": layout.target_name,
            "midair_dest_xy": layout.midair_dest_xy,
            "midair_dest_top_z": layout.midair_dest_top_z,
        }
        rp.sample_phase(["visual", "camera", "dynamics", "initial_state"], rng, ctx)
        bp, scene = SceneBuilder(dp_cfg).build_blueprint(
            emb, layout.objects, layout.receptacle, rp, rng, cabinet=layout.cabinet
        )
        use_egl = bool(dp_cfg.runtime.egl) and os.environ.get("MUJOCO_GL") != "osmesa"
        need_d = agent.args.depth_source == "gt"
        with backend.build_world(bp, emb, egl=use_egl) as world:
            anchors = [
                (
                    world.get_body_pose(o.name)[0],
                    float(world.get_body_pose(o.name)[0][2] + o.asset.half_extents[2]),
                )
                for o in layout.objects
            ]
            ctx.update({"built_scene": scene, "anchor_objects": anchors})
            rp.apply_initial_state(world, emb, ctx, rng)
            rec = TrajectoryRecorder(
                world,
                scene,
                layout,
                render_size=(rw, rh),
                sim_t0=0.0,
                defer_rendering=True,
            )
            b2w = np.asarray(emb.base_pose_matrix(), dtype=np.float64)
            w2b, cls_ent = e3m.se3_inv(b2w), rec._geometry_class_entities()
            step = 0

            def _cap(
                need_seg: bool = True,
            ) -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                world.forward()
                cams = (scene.primary_cam_name, scene.wrist_cam_name)
                if hasattr(world, "render_rgb_multi"):
                    rgbs = world.render_rgb_multi(cams, rw, rh)
                else:
                    rgbs = [world.render_rgb(c, rw, rh) for c in cams]
                if need_d or need_seg:
                    dmms, segs = world.render_geometry_multi(cams, rw, rh, cls_ent)
                else:
                    dmms, segs = None, None
                zmask = np.zeros((rh, rw), dtype=bool)
                fs = []
                for i, c in enumerate(cams):
                    pos, rgl = world.get_camera_world_pose(c)
                    c2b = w2b @ cam2world_gl_to_cv(e3m._make_se3(rgl, pos))
                    intr = tuple(
                        float(v) for v in world.get_camera_intrinsics(c, rw, rh)
                    )
                    dm_i = (
                        dmms[i].astype(np.float64) * 1e-3
                        if (dmms is not None and need_d)
                        else None
                    )
                    fs.append(
                        e3m.MultiModalFrame(
                            rgbs[i],
                            dm_i,
                            segs[i] == 1 if (segs is not None and need_seg) else zmask,
                            segs[i] == 2 if (segs is not None and need_seg) else zmask,
                            segs[i] == 3 if (segs is not None and need_seg) else zmask,
                            intr,
                            c2b,
                        )
                    )
                return fs[0], fs[1]

            def _ee() -> tuple[np.ndarray, np.ndarray]:
                ee = emb.get_ee_pose(world)
                m = w2b @ e3m._make_se3(ee.rot, ee.pos)
                return m[:3, 3], m[:3, :3]

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal step
                rem = max_steps - step
                if rem <= 0:
                    return 0, True
                ea, qa = emb.get_ee_pose(world), emb.get_arm_qpos(world)
                dec = decode_action_chunk_world(
                    raw,
                    action_representation=EE_LOCAL_REPRESENTATION,
                    anchor_ee_pos=ea.pos,
                    anchor_ee_rot=ea.rot,
                    anchor_qpos=qa,
                    base_pose_matrix=b2w,
                    expected_horizon=int(raw.shape[0]),
                    expected_action_dim=10,
                    arm_dof=emb.arm_dof,
                )
                ran = 0
                n_run = min(max(1, min(eh, int(raw.shape[0]))), rem)
                for k in range(n_run):
                    qc, _, _ = compute_ee_controller_target(
                        emb,
                        world,
                        dec.target_positions[k],
                        dec.target_rotations[k],
                        controller="ik",
                    )
                    rec.step_and_record(
                        emb.make_command(
                            qc, float(np.clip(dec.gripper_closedness[k], 0.0, 1.0))
                        ),
                        "rope3d_vla",
                        is_hold=False,
                    )
                    step += 1
                    ran += 1
                return ran, step >= max_steps

            ep_meta: dict[str, Any] = {}
            lats = _rollout_loop(
                agent,
                prompt_str,
                max_steps,
                0.0868,
                _cap,
                _ee,
                lambda: float(emb.get_gripper_width(world)),
                _exec,
                ep_seed,
                case_id=case_id,
                ep_meta=ep_meta,
            )
            if dp_cfg.task.task_type == "stacking":
                settle_n = max(2, int(getattr(dp_cfg.task, "stack_settle_steps", 8)))
                q_hold = emb.get_arm_qpos(world)
                cl_hold = emb.width_to_closedness_norm(emb.get_gripper_width(world))
                cmd_hold = emb.make_command(q_hold, cl_hold)
                for _ in range(settle_n):
                    rec.step_and_record(cmd_hold, "settle_verify", is_hold=True)
            verdict = task.verify(world, scene, layout, rec, True, "")
            wl = bool(any(rec.post_wrong_object_lift))
            rb = classify_failure_bucket(
                strict_success=verdict.strict_success,
                failure_mode=verdict.status,
                task_type=dp_cfg.task.task_type,
                approach_5cm=bool(rec.min_tcp_target_distance_m <= 0.05),
                correct_target_contact_ever=rec.correct_target_contact_ever,
                wrong_object_lift=wl,
                wrong_object_contact_ever=bool(rec.wrong_grasp_objects),
            )
            return _attach_vlm_meta(
                {
                    "case_id": case_id,
                    "prompt": prompt_str,
                    "success": bool(verdict.strict_success),
                    "failure_bucket": _map_bucket(
                        rb,
                        bool(verdict.strict_success),
                        wl,
                        bool(rec.correct_target_contact_ever),
                    ),
                    "raw_bucket": rb,
                    "latency": {k: _lat_stats(v) for k, v in lats.items()},
                },
                ep_meta,
            )
    except Exception as exc:  # noqa: BLE001
        return _make_error_episode(case_id, prompt_str, exc)


def _capture_libero_frame(
    env: Any,
    camera_name: str,
    target_gids: set[int],
    robot_gids: set[int],
    *,
    rotate_wrist_180: bool,
    need_depth: bool,
    need_seg: bool,
    width: int = 640,
    height: int = 360,
    dest_gids: set[int] | None = None,
) -> e3m.MultiModalFrame:
    if need_seg:
        return e3m._capture_libero_multimodal(
            env,
            camera_name,
            target_gids,
            robot_gids,
            rotate_wrist_180=rotate_wrist_180,
            need_depth=need_depth,
            width=width,
            height=height,
            dest_gids=dest_gids,
        )
    from robosuite.utils.camera_utils import get_real_depth_map

    sim = env.env.sim
    cam_info = libero_env._get_libero_camera_info(
        env, width, height, rotate_wrist_180=rotate_wrist_180
    )
    key_map = {"agentview": "base_0_rgb", "robot0_eye_in_hand": "left_wrist_0_rgb"}
    if need_depth:
        rgb_raw, raw_d = sim.render(
            width=width, height=height, camera_name=camera_name, depth=True
        )
        rgb = np.ascontiguousarray(rgb_raw[::-1])
        depth_m: np.ndarray | None = np.ascontiguousarray(
            get_real_depth_map(sim, raw_d)[::-1], dtype=np.float64
        )
    else:
        rgb = np.ascontiguousarray(
            sim.render(
                width=width, height=height, camera_name=camera_name, depth=False
            )[::-1]
        )
        depth_m = None
    if camera_name == "robot0_eye_in_hand" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[::-1, ::-1])
    zmask = np.zeros((int(rgb.shape[0]), int(rgb.shape[1])), dtype=bool)
    entry = cam_info[key_map[camera_name]]
    return e3m.MultiModalFrame(
        rgb=rgb,
        depth_m=depth_m,
        target_mask=zmask,
        dest_mask=zmask,
        robot_mask=zmask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def _capture_ms_frame(
    env: Any,
    obs: dict[str, Any],
    camera_name: str,
    target_seg_id: int,
    robot_seg_ids: set[int],
    rp_w: np.ndarray,
    rr_w: np.ndarray,
    *,
    rotate_wrist_180: bool,
    need_depth: bool,
    need_seg: bool,
    dest_seg_id: int | None = None,
) -> e3m.MultiModalFrame:
    if need_seg:
        return e3m._capture_maniskill_multimodal(
            env,
            obs,
            camera_name,
            target_seg_id,
            robot_seg_ids,
            rp_w,
            rr_w,
            rotate_wrist_180=rotate_wrist_180,
            need_depth=need_depth,
            dest_seg_id=dest_seg_id,
        )
    key_map = {"base_camera": "base_0_rgb", "hand_camera": "left_wrist_0_rgb"}
    sensor = env.unwrapped._sensors[camera_name]
    sensor.capture()
    out = sensor.get_obs(rgb=True, depth=need_depth, segmentation=False, position=False)
    rgb = np.ascontiguousarray(out["rgb"][0].detach().cpu().numpy())
    depth_m: np.ndarray | None = (
        out["depth"][0, :, :, 0].detach().cpu().numpy().astype(np.float64) / 1000.0
        if need_depth
        else None
    )
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    cam_info = maniskill_env._get_ms_camera_info(
        obs, rp_w, rr_w, w, h, rotate_wrist_180=rotate_wrist_180
    )
    if camera_name == "hand_camera" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[::-1, ::-1])
    zmask = np.zeros((h, w), dtype=bool)
    entry = cam_info[key_map[camera_name]]
    return e3m.MultiModalFrame(
        rgb=rgb,
        depth_m=depth_m,
        target_mask=zmask,
        dest_mask=zmask,
        robot_mask=zmask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def _settle_ms_fast(env: Any, settle_steps: int = 10) -> dict[str, Any]:
    """Settle ManiSkill3 while skipping Vulkan renders on intermediate settle steps."""
    p0, r0, _, _, rp_w, rr_w = maniskill_env._get_ms_state(env)
    hold_act = maniskill_env._world_pose_to_ms_action(p0, r0, 0.0, rp_w, rr_w)
    saved_mode = env.unwrapped._obs_mode
    obs: dict[str, Any] | None = None
    try:
        for s_i in range(settle_steps):
            env.unwrapped._obs_mode = saved_mode if s_i == settle_steps - 1 else "none"
            obs, _, _, _, _ = env.step(hold_act)
    finally:
        env.unwrapped._obs_mode = saved_mode
    assert obs is not None
    return obs


def _make_stack_cube_env(camera_view: str, robot_uid: str) -> Any:
    """Create a CPU-backend ``StackCube-v1`` env honoring ``--camera-view``."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.structs.types import SimConfig

    maniskill_env._ensure_robot_registered(robot_uid)  # type: ignore[arg-type]
    base_cam_cfg: dict[str, Any] = {"width": 640, "height": 360}
    if camera_view == "d18_aligned":
        cam_pose = sapien_utils.look_at(
            eye=list(maniskill_env.D18_ALIGNED_CAM_EYE),
            target=list(maniskill_env.D18_ALIGNED_CAM_TARGET),
        )
        base_cam_cfg["pose"] = cam_pose.raw_pose[0].tolist()
        base_cam_cfg["fov"] = float(maniskill_env.D18_ALIGNED_CAM_FOVY_RAD)
    elif camera_view != "native":
        raise ValueError(f"Unsupported ManiSkill camera_view: {camera_view!r}")
    return gym.make(
        "StackCube-v1",
        obs_mode="rgb",
        control_mode="pd_ee_pose",
        robot_uids=robot_uid,
        reward_mode="none",
        render_mode="rgb_array",
        max_episode_steps=None,
        sim_backend="cpu",
        sensor_configs={
            "base_camera": base_cam_cfg,
            "hand_camera": {"width": 640, "height": 360},
        },
        sim_config=SimConfig(control_freq=15, sim_freq=120),
    )


def _run_ms3_or_libero(
    agent: RoPE3DClosedLoopAgent,
    case: dict[str, Any],
    *,
    reused_env: Any = None,
    bench_cache: dict[str, Any] | None = None,
    cached_libero_ids: tuple[set[int], set[int], tuple[int, int], set[int]]
    | None = None,
) -> dict[str, Any]:
    need_d, env, e2e_ok = agent.args.depth_source == "gt", reused_env, False
    owns_env = reused_env is None
    case_id = str(case["case_id"])
    prompt = str(case.get("prompt") or "")
    ep_meta: dict[str, Any] = {}
    try:
        if agent.args.env == "libero":
            libero_env._ensure_libero_importable()
            from libero.libero import benchmark, get_libero_path

            ruid = agent.args.robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            rot180, max_gw = (
                libero_env._wrist_rotate_180_for_libero(agent.args.camera_view),
                libero_env._max_open_width_for_libero(ruid),
            )
            cont_g = ruid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            suite = str(case["suite"])
            if bench_cache is not None:
                if suite not in bench_cache:
                    bench_cache[suite] = benchmark.get_benchmark_dict()[suite]()
                b = bench_cache[suite]
            else:
                b = benchmark.get_benchmark_dict()[suite]()
            if env is None:
                env = libero_env._make_libero_env(
                    os.path.join(get_libero_path("bddl_files"), case["bddl_rel"]),
                    robot_uid=ruid,
                    camera_heights=360,
                    camera_widths=640,
                )
            sd_ep = int(case["task_id"]) * 100 + int(case["init_idx"])
            obs = libero_env._reset_libero_episode(
                env,
                seed=sd_ep,
                init_state=b.get_task_init_states(int(case["task_id"]))[
                    int(case["init_idx"])
                ],
                robot_uid=ruid,
                camera_view=agent.args.camera_view,
                settle_steps=10,
                skip_intermediate_renders=True,
            )
            sim = env.env.sim
            bid = sim.model.body_name2id("robot0_base")
            bp, br = (
                sim.data.body_xpos[bid].astype(np.float64).copy(),
                sim.data.body_xmat[bid].reshape(3, 3).astype(np.float64).copy(),
            )
            tname = case["target_object"]
            e2e_mode = agent.args.libero_eval_mode == "e2e"
            if e2e_mode:
                prompt = str(b.get_task(int(case["task_id"])).language).strip()
                if prompt and not prompt.endswith("."):
                    prompt = f"{prompt}."
                d_obj = next(
                    (
                        o
                        for o in case["all_objects"]
                        if o != tname and ("basket" in o or "plate" in o)
                    ),
                    None,
                )
                dgids = (
                    libero_env._resolve_object_geom_ids(env, d_obj)
                    if d_obj is not None
                    else None
                )
            else:
                prompt = str(case.get("prompt") or f"Pick up {case['target_object']}.")
                dgids = None
            if cached_libero_ids is not None:
                lg, rg, pads, rob_g = cached_libero_ids
            else:
                lg, rg = libero_env._resolve_gripper_finger_geom_ids(env)
                pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
                rob_g = e3m.sop._resolve_libero_robot_geom_ids(env)
            tgids = libero_env._resolve_object_geom_ids(env, tname)
            dnames = case.get(
                "distractor_objects",
                [
                    n
                    for n in case["all_objects"]
                    if n != tname and "basket" not in n and "plate" not in n
                ],
            )
            if bool(getattr(agent.args, "counterfactual_swap", False)) and dnames:
                swap_obj = next((n for n in dnames if "bowl" in n), dnames[0])
                dnames = [n for n in dnames if n != swap_obj] + [tname]
                tname = swap_obj
                tgids = libero_env._resolve_object_geom_ids(env, tname)
            tracker = contract.LiftHoldTracker(
                initial_target_z=float(libero_env._get_libero_body_pos(env, tname)[2]),
                initial_distractor_z={
                    n: float(libero_env._get_libero_body_pos(env, n)[2]) for n in dnames
                },
                control_freq_hz=20.0,
            )
            e2e_ok = False
            max_steps = int(agent.args.max_steps or 460)
            step = 0

            def _cap(
                need_seg: bool = True,
            ) -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                return (
                    _capture_libero_frame(
                        env,
                        "agentview",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_gids=dgids,
                    ),
                    _capture_libero_frame(
                        env,
                        "robot0_eye_in_hand",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_gids=dgids,
                    ),
                )

            def _ee() -> tuple[np.ndarray, np.ndarray]:
                return br.T @ (
                    obs["robot0_eef_pos"].astype(np.float64) - bp
                ), contract.panda_rot_to_d18_rot(
                    br.T @ Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                )

            def _gw() -> float:
                return float(
                    libero_robotiq_gripper.get_libero_gripper_width_m(
                        env, obs, robot_uid=ruid, pad_geom_ids=pads
                    )
                )

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal obs, e2e_ok, step
                rem = max_steps - step
                if rem <= 0:
                    return 0, True
                cp, cr, qc = (
                    obs["robot0_eef_pos"].astype(np.float64),
                    Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix(),
                    obs["robot0_joint_pos"].astype(np.float64),
                )
                dec = contract.decode_d18_ee_local_for_panda(
                    raw,
                    anchor_panda_pos=cp,
                    anchor_panda_rot=cr,
                    anchor_qpos=qc,
                    expected_horizon=int(raw.shape[0]),
                )
                hs = max(1, min(eh, int(raw.shape[0])))
                n20_full = max(1, int(round(hs * 20.0 / 15.0)))
                p20, r20, g20 = libero_env._resample_chunk_for_20hz(
                    cp,
                    cr,
                    float(np.clip(1.0 - _gw() / max_gw, 0, 1)),
                    dec.target_positions[:hs],
                    dec.target_rotations[:hs],
                    dec.gripper_closedness[:hs],
                    n_out=n20_full,
                )
                n20 = min(n20_full, rem)
                try:
                    for k in range(n20):
                        _set_libero_camera_rendering(env, k == n20 - 1)
                        act = libero_env._osc_pose_feedback_action(
                            obs["robot0_eef_pos"].astype(np.float64),
                            Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix(),
                            p20[k],
                            r20[k],
                            float(g20[k]),
                            continuous_gripper=cont_g,
                        )
                        obs, _, _, _ = env.step(act)
                        step += 1
                        picked = tracker.update(
                            tcp_pos=obs["robot0_eef_pos"].astype(np.float64),
                            target_pos=libero_env._get_libero_body_pos(env, tname),
                            distractor_positions={
                                n: libero_env._get_libero_body_pos(env, n)
                                for n in dnames
                            },
                            target_in_contact=libero_env._check_libero_gripper_contact(
                                env, lg, rg, tgids
                            ),
                        )
                        if e2e_mode:
                            if bool(env.check_success()):
                                e2e_ok = True
                                return k + 1, True
                        elif picked:
                            return k + 1, True
                finally:
                    _set_libero_camera_rendering(env, True)
                return n20, step >= max_steps

            lats = _rollout_loop(
                agent,
                prompt,
                max_steps,
                max_gw,
                _cap,
                _ee,
                _gw,
                _exec,
                sd_ep,
                case_id=case_id,
                step_dt_s=1.0 / 20.0,
                ep_meta=ep_meta,
            )
        else:
            ruid = agent.args.robot_uid or "fr3_robotiq_2f85_wristcam"
            max_gw = 0.080 if ("panda" in ruid and "robotiq" not in ruid) else 0.086
            is_stack = agent.args.task_suite == "stack_cube"
            if is_stack:
                if env is None:
                    env = _make_stack_cube_env(agent.args.camera_view, ruid)
                env.reset(seed=int(case["seed"]))
                q_init = torch.tensor(
                    maniskill_env._reset_qpos_for_robot(ruid),
                    dtype=torch.float32,
                    device=env.unwrapped.device,
                ).unsqueeze(0)
                env.unwrapped.agent.reset(q_init)
                obs = _settle_ms_fast(env, settle_steps=10)
                rot180 = maniskill_env._wrist_rotate_180_for_env(env)
                ta = env.unwrapped.cubeA
                tb = env.unwrapped.cubeB
                tseg = int(ta.per_scene_id[0].item())
                dseg: int | None = int(tb.per_scene_id[0].item())
                rsegs = {
                    int(lk.per_scene_id[0].item())
                    for lk in env.unwrapped.agent.robot.links
                }
                _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                dists = {"cubeB": tb}
                prompt = "Stack the red cube onto the green cube."
            else:
                if env is None:
                    env = maniskill_env._make_single_episode_env(
                        case, camera_view=agent.args.camera_view, robot_uid=ruid
                    )
                if agent.args.target_dz_cm != 0.0:
                    stress_test.apply_maniskill_elevation(
                        env,
                        seed=int(case["seed"]),
                        target_dz_cm=float(agent.args.target_dz_cm),
                    )
                else:
                    env.reset(seed=int(case["seed"]))
                obs = _settle_ms_fast(env, settle_steps=10)
                rot180 = maniskill_env._wrist_rotate_180_for_env(env)
                ta = env.unwrapped.obj_actors[int(case["target_idx"])]
                tseg, dseg = int(ta.per_scene_id[0].item()), None
                rsegs = {
                    int(lk.per_scene_id[0].item())
                    for lk in env.unwrapped.agent.robot.links
                }
                _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                dists = {
                    f"obj_{j}": env.unwrapped.obj_actors[j]
                    for j in range(len(env.unwrapped.obj_actors))
                    if j != int(case["target_idx"])
                }
                prompt = str(
                    case.get("prompt")
                    or f"Pick up the {case['objects'][int(case['target_idx'])]['name']}."
                )
            tracker = contract.LiftHoldTracker(
                initial_target_z=float(ta.pose.p[0, 2].item()),
                initial_distractor_z={
                    k: float(a.pose.p[0, 2].item()) for k, a in dists.items()
                },
                control_freq_hz=15.0,
            )
            max_steps = int(agent.args.max_steps or (460 if is_stack else 380))
            step = 0

            def _cap(
                need_seg: bool = True,
            ) -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                return (
                    _capture_ms_frame(
                        env,
                        obs,
                        "base_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_seg_id=dseg,
                    ),
                    _capture_ms_frame(
                        env,
                        obs,
                        "hand_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_seg_id=dseg,
                    ),
                )

            def _ee() -> tuple[np.ndarray, np.ndarray]:
                st = maniskill_env._get_ms_state(env)
                return rrw.T @ (st[0] - rpw), contract.panda_rot_to_d18_rot(
                    rrw.T @ st[1]
                )

            def _gw() -> float:
                return float(maniskill_env._get_ms_state(env)[3])

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal obs, e2e_ok, step
                rem = max_steps - step
                if rem <= 0:
                    return 0, True
                cp, cr, qc, _, rpn, rrn = maniskill_env._get_ms_state(env)
                dec = contract.decode_d18_ee_local_for_panda(
                    raw,
                    anchor_panda_pos=cp,
                    anchor_panda_rot=cr,
                    anchor_qpos=qc,
                    expected_horizon=int(raw.shape[0]),
                )
                he = min(max(1, min(eh, int(raw.shape[0]))), rem)
                saved_mode = env.unwrapped._obs_mode
                try:
                    for k in range(he):
                        env.unwrapped._obs_mode = saved_mode if k == he - 1 else "none"
                        obs, _, _, _, _ = env.step(
                            maniskill_env._world_pose_to_ms_action(
                                dec.target_positions[k],
                                dec.target_rotations[k],
                                float(dec.gripper_closedness[k]),
                                rpn,
                                rrn,
                            )
                        )
                        step += 1
                        pnow = maniskill_env._get_ms_state(env)[0]
                        picked = tracker.update(
                            tcp_pos=pnow,
                            target_pos=ta.pose.p[0]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64),
                            distractor_positions={
                                kd: a.pose.p[0]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                                for kd, a in dists.items()
                            },
                            target_in_contact=maniskill_env._check_ms_finger_contact(
                                env, ta
                            ),
                        )
                        if is_stack:
                            ev_m = env.unwrapped.evaluate()
                            if bool(ev_m["success"].item()):
                                e2e_ok = True
                                return k + 1, True
                        elif picked:
                            return k + 1, True
                finally:
                    env.unwrapped._obs_mode = saved_mode
                return he, step >= max_steps

            lats = _rollout_loop(
                agent,
                prompt,
                max_steps,
                max_gw,
                _cap,
                _ee,
                _gw,
                _exec,
                int(case["seed"]),
                case_id=case_id,
                ep_meta=ep_meta,
            )
        m = dataclasses.asdict(tracker.finalize())
        is_e2e_ep = (
            agent.args.env == "libero" and agent.args.libero_eval_mode == "e2e"
        ) or (agent.args.env == "maniskill3" and agent.args.task_suite == "stack_cube")
        ok_ep = bool(e2e_ok) if is_e2e_ep else bool(m["strict_success"])
        raw_bk = (
            "success"
            if ok_ep
            else (
                "place_fail"
                if (is_e2e_ep and bool(m["strict_success"]))
                else str(m["failure_bucket"])
            )
        )
        return _attach_vlm_meta(
            {
                "case_id": case_id,
                "prompt": prompt,
                "success": ok_ep,
                "failure_bucket": _map_bucket(
                    raw_bk,
                    ok_ep,
                    bool(m.get("wrong_object_lift")),
                    bool(m.get("ever_target_contact")),
                ),
                "raw_bucket": raw_bk,
                "latency": {k: _lat_stats(v) for k, v in lats.items()},
            },
            ep_meta,
        )
    except Exception as exc:  # noqa: BLE001
        return _make_error_episode(case_id, prompt, exc)
    finally:
        if owns_env and env is not None:
            try:
                env.close()
            except Exception:
                pass


def _run_libero_cases(
    agent: RoPE3DClosedLoopAgent,
    cases: list[dict[str, Any]],
    *,
    on_episode_done: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run LIBERO cases grouped by ``bddl_rel`` reusing ``OffScreenRenderEnv`` per task."""
    if not cases:
        return []
    libero_env._ensure_libero_importable()
    from libero.libero import get_libero_path

    ruid = agent.args.robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    by_bddl: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_bddl.setdefault(str(c["bddl_rel"]), []).append(c)

    bench_cache: dict[str, Any] = {}
    completed: list[dict[str, Any]] = []
    for bddl_rel, group in by_bddl.items():
        env = None
        try:
            bddl_abs = os.path.join(get_libero_path("bddl_files"), bddl_rel)
            env = libero_env._make_libero_env(
                bddl_abs,
                robot_uid=ruid,
                camera_heights=360,
                camera_widths=640,
                hard_reset=False,
            )
            lg, rg = libero_env._resolve_gripper_finger_geom_ids(env)
            pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
            rob_g = e3m.sop._resolve_libero_robot_geom_ids(env)
            cached_ids = (lg, rg, pads, rob_g)
            for c in group:
                if env is None:
                    env = libero_env._make_libero_env(
                        bddl_abs,
                        robot_uid=ruid,
                        camera_heights=360,
                        camera_widths=640,
                        hard_reset=False,
                    )
                    lg, rg = libero_env._resolve_gripper_finger_geom_ids(env)
                    pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
                    rob_g = e3m.sop._resolve_libero_robot_geom_ids(env)
                    cached_ids = (lg, rg, pads, rob_g)
                rec = _run_ms3_or_libero(
                    agent,
                    c,
                    reused_env=env,
                    bench_cache=bench_cache,
                    cached_libero_ids=cached_ids,
                )
                completed.append(rec)
                if on_episode_done is not None:
                    on_episode_done(completed)
                if rec.get("failure_bucket") == "error":
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = None
        except Exception as exc:  # noqa: BLE001
            seen = {r["case_id"] for r in completed}
            for c in group:
                cid = str(c["case_id"])
                if cid not in seen:
                    completed.append(
                        _make_error_episode(cid, str(c.get("prompt") or ""), exc)
                    )
                    if on_episode_done is not None:
                        on_episode_done(completed)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    order = {str(c["case_id"]): i for i, c in enumerate(cases)}
    completed.sort(key=lambda r: order[str(r["case_id"])])
    return completed


def _run_ms3_cases(
    agent: RoPE3DClosedLoopAgent,
    cases: list[dict[str, Any]],
    *,
    is_stack: bool,
    on_episode_done: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ManiSkill3 cases sequentially, reusing a single ``StackCube-v1`` env when stacking."""
    if not cases:
        return []
    completed: list[dict[str, Any]] = []
    if not is_stack:
        for c in cases:
            completed.append(_run_ms3_or_libero(agent, c))
            if on_episode_done is not None:
                on_episode_done(completed)
        return completed

    ruid = agent.args.robot_uid or "fr3_robotiq_2f85_wristcam"
    env = None
    try:
        env = _make_stack_cube_env(agent.args.camera_view, ruid)
        for c in cases:
            completed.append(_run_ms3_or_libero(agent, c, reused_env=env))
            if on_episode_done is not None:
                on_episode_done(completed)
    except Exception as exc:  # noqa: BLE001
        seen = {r["case_id"] for r in completed}
        for c in cases:
            cid = str(c["case_id"])
            if cid not in seen:
                completed.append(
                    _make_error_episode(
                        cid, "Stack the red cube onto the green cube.", exc
                    )
                )
                if on_episode_done is not None:
                    on_episode_done(completed)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return completed


def _rope3d_libero_worker(conn: Any, cfg: dict[str, Any]) -> None:
    """Persistent LIBERO worker for batched RoPE3D multi-env evaluation."""
    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    ruid = cfg["robot_uid"]
    cam_view = cfg["camera_view"]
    rot180 = libero_env._wrist_rotate_180_for_libero(cam_view)
    max_gw = libero_env._max_open_width_for_libero(ruid)
    cont_g = ruid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    need_d = bool(cfg["need_depth"])
    seg_mode = str(cfg["seg_mode"])  # "never" | "t0" | "always"
    e2e_mode = bool(cfg["e2e_mode"])
    cf_swap = bool(cfg["counterfactual_swap"])
    exec_horizon = int(cfg["exec_horizon"])
    prev_mode = str(cfg["prev_delta_mode"])
    max_steps = int(cfg["max_steps"])

    bench_cache: dict[str, Any] = {}
    cached_bddl: str | None = None
    cached_env: Any = None
    cached_ids: tuple[set[int], set[int], tuple[int, int], set[int]] | None = None
    try:
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                return
            if cmd != "start_case":
                continue
            case = msg["case"]
            cid = str(case["case_id"])
            prompt = str(case.get("prompt") or "")
            e2e_ok = False
            try:
                suite = str(case["suite"])
                if suite not in bench_cache:
                    bench_cache[suite] = benchmark.get_benchmark_dict()[suite]()
                b = bench_cache[suite]
                bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
                if cached_bddl != bddl_abs or cached_env is None:
                    if cached_env is not None:
                        try:
                            cached_env.close()
                        except Exception:
                            pass
                    cached_env = libero_env._make_libero_env(
                        bddl_abs,
                        robot_uid=ruid,
                        camera_heights=360,
                        camera_widths=640,
                        hard_reset=False,
                    )
                    lg, rg = libero_env._resolve_gripper_finger_geom_ids(cached_env)
                    pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(
                        cached_env
                    )
                    rob_g = e3m.sop._resolve_libero_robot_geom_ids(cached_env)
                    cached_ids = (lg, rg, pads, rob_g)
                    cached_bddl = bddl_abs
                env = cached_env
                assert cached_ids is not None
                lg, rg, pads, rob_g = cached_ids
                sd_ep = int(case["task_id"]) * 100 + int(case["init_idx"])
                obs = libero_env._reset_libero_episode(
                    env,
                    seed=sd_ep,
                    init_state=b.get_task_init_states(int(case["task_id"]))[
                        int(case["init_idx"])
                    ],
                    robot_uid=ruid,
                    camera_view=cam_view,
                    settle_steps=10,
                    skip_intermediate_renders=True,
                )
                sim = env.env.sim
                bid = sim.model.body_name2id("robot0_base")
                bp = sim.data.body_xpos[bid].astype(np.float64).copy()
                br = sim.data.body_xmat[bid].reshape(3, 3).astype(np.float64).copy()
                tname = case["target_object"]
                if e2e_mode:
                    prompt = str(b.get_task(int(case["task_id"])).language).strip()
                    if prompt and not prompt.endswith("."):
                        prompt = f"{prompt}."
                    d_obj = next(
                        (
                            o
                            for o in case["all_objects"]
                            if o != tname and ("basket" in o or "plate" in o)
                        ),
                        None,
                    )
                    dgids = (
                        libero_env._resolve_object_geom_ids(env, d_obj)
                        if d_obj is not None
                        else None
                    )
                else:
                    prompt = str(
                        case.get("prompt") or f"Pick up {case['target_object']}."
                    )
                    dgids = None
                tgids = libero_env._resolve_object_geom_ids(env, tname)
                dnames = case.get(
                    "distractor_objects",
                    [
                        n
                        for n in case["all_objects"]
                        if n != tname and "basket" not in n and "plate" not in n
                    ],
                )
                if cf_swap and dnames:
                    swap_obj = next((n for n in dnames if "bowl" in n), dnames[0])
                    dnames = [n for n in dnames if n != swap_obj] + [tname]
                    tname = swap_obj
                    tgids = libero_env._resolve_object_geom_ids(env, tname)
                tracker = contract.LiftHoldTracker(
                    initial_target_z=float(
                        libero_env._get_libero_body_pos(env, tname)[2]
                    ),
                    initial_distractor_z={
                        n: float(libero_env._get_libero_body_pos(env, n)[2])
                        for n in dnames
                    },
                    control_freq_hz=20.0,
                )
                prev_p = br.T @ (obs["robot0_eef_pos"].astype(np.float64) - bp)
                prev_r = contract.panda_rot_to_d18_rot(
                    br.T @ Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                )
                prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
                last_chunk: np.ndarray | None = None
                step, ci, last_ran = 0, 0, 1
                while step < max_steps:
                    need_seg = (seg_mode == "always") or (seg_mode == "t0" and ci == 0)
                    ext_f = _capture_libero_frame(
                        env,
                        "agentview",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_gids=dgids,
                    )
                    wri_f = _capture_libero_frame(
                        env,
                        "robot0_eye_in_hand",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_gids=dgids,
                    )
                    cur_p = br.T @ (obs["robot0_eef_pos"].astype(np.float64) - bp)
                    cur_r = contract.panda_rot_to_d18_rot(
                        br.T @ Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    )
                    if ci > 0:
                        if prev_mode == "zero":
                            prev_d = np.array(
                                [0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32
                            )
                        elif prev_mode == "pred" and last_chunk is not None:
                            prev_d = _compute_prev_delta_from_chunk(
                                last_chunk, exec_horizon
                            )
                        else:
                            prev_d = _compute_measured_prev_delta(
                                cur_p,
                                cur_r,
                                prev_p,
                                prev_r,
                                last_ran,
                                step_dt_s=1.0 / 20.0,
                            )
                    prev_p, prev_r = cur_p.copy(), cur_r.copy()
                    gw = float(
                        libero_robotiq_gripper.get_libero_gripper_width_m(
                            env, obs, robot_uid=ruid, pad_geom_ids=pads
                        )
                    )
                    gn = float(np.clip(gw / max(max_gw, 1e-6), 0.0, 1.0))
                    conn.send(
                        {
                            "status": "obs",
                            "case_id": cid,
                            "ep_seed": sd_ep,
                            "prompt": prompt,
                            "ext_f": ext_f,
                            "wrist_f": wri_f,
                            "ee_p": cur_p,
                            "ee_r": cur_r,
                            "grip_norm": gn,
                            "prev_delta": prev_d,
                            "chunk_idx": ci,
                        }
                    )
                    reply = conn.recv()
                    if reply.get("cmd") == "shutdown":
                        return
                    raw = reply["action_chunk"]
                    last_chunk = raw
                    cp = obs["robot0_eef_pos"].astype(np.float64)
                    cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    qc = obs["robot0_joint_pos"].astype(np.float64)
                    dec = contract.decode_d18_ee_local_for_panda(
                        raw,
                        anchor_panda_pos=cp,
                        anchor_panda_rot=cr,
                        anchor_qpos=qc,
                        expected_horizon=int(raw.shape[0]),
                    )
                    hs = max(1, min(exec_horizon, int(raw.shape[0])))
                    n20_full = max(1, int(round(hs * 20.0 / 15.0)))
                    p20, r20, g20 = libero_env._resample_chunk_for_20hz(
                        cp,
                        cr,
                        float(np.clip(1.0 - gw / max_gw, 0, 1)),
                        dec.target_positions[:hs],
                        dec.target_rotations[:hs],
                        dec.gripper_closedness[:hs],
                        n_out=n20_full,
                    )
                    n20 = min(n20_full, max_steps - step)
                    done = False
                    ran = 0
                    try:
                        for k in range(n20):
                            _set_libero_camera_rendering(env, k == n20 - 1)
                            act = libero_env._osc_pose_feedback_action(
                                obs["robot0_eef_pos"].astype(np.float64),
                                Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix(),
                                p20[k],
                                r20[k],
                                float(g20[k]),
                                continuous_gripper=cont_g,
                            )
                            obs, _, _, _ = env.step(act)
                            step += 1
                            ran += 1
                            picked = tracker.update(
                                tcp_pos=obs["robot0_eef_pos"].astype(np.float64),
                                target_pos=libero_env._get_libero_body_pos(env, tname),
                                distractor_positions={
                                    n: libero_env._get_libero_body_pos(env, n)
                                    for n in dnames
                                },
                                target_in_contact=libero_env._check_libero_gripper_contact(
                                    env, lg, rg, tgids
                                ),
                            )
                            if e2e_mode:
                                if bool(env.check_success()):
                                    e2e_ok = True
                                    done = True
                                    break
                            elif picked:
                                done = True
                                break
                    finally:
                        _set_libero_camera_rendering(env, True)
                    last_ran = max(1, ran)
                    ci += 1
                    if done:
                        break
                m = dataclasses.asdict(tracker.finalize())
                ok_ep = bool(e2e_ok) if e2e_mode else bool(m["strict_success"])
                raw_bk = (
                    "success"
                    if ok_ep
                    else (
                        "place_fail"
                        if (e2e_mode and bool(m["strict_success"]))
                        else str(m["failure_bucket"])
                    )
                )
                rec = {
                    "case_id": cid,
                    "prompt": prompt,
                    "success": ok_ep,
                    "failure_bucket": _map_bucket(
                        raw_bk,
                        ok_ep,
                        bool(m.get("wrong_object_lift")),
                        bool(m.get("ever_target_contact")),
                    ),
                    "raw_bucket": raw_bk,
                }
            except Exception as exc:  # noqa: BLE001
                rec = _make_error_episode(cid, prompt, exc)
                if cached_env is not None:
                    try:
                        cached_env.close()
                    except Exception:
                        pass
                    cached_env = None
                    cached_bddl = None
                    cached_ids = None
            conn.send({"status": "done", "record": rec})
    finally:
        if cached_env is not None:
            try:
                cached_env.close()
            except Exception:
                pass
        conn.close()


def _rope3d_ms3_worker(conn: Any, cfg: dict[str, Any]) -> None:
    """Persistent ManiSkill3 worker for batched RoPE3D multi-env evaluation."""
    ruid = cfg["robot_uid"]
    cam_view = cfg["camera_view"]
    is_stack = bool(cfg["is_stack"])
    target_dz_cm = float(cfg["target_dz_cm"])
    need_d = bool(cfg["need_depth"])
    seg_mode = str(cfg["seg_mode"])
    exec_horizon = int(cfg["exec_horizon"])
    prev_mode = str(cfg["prev_delta_mode"])
    max_steps = int(cfg["max_steps"])
    max_gw = 0.080 if ("panda" in ruid and "robotiq" not in ruid) else 0.086

    cached_stack_env: Any = None
    try:
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                return
            if cmd != "start_case":
                continue
            case = msg["case"]
            cid = str(case["case_id"])
            prompt = str(case.get("prompt") or "")
            env: Any = None
            e2e_ok = False
            try:
                if is_stack:
                    if cached_stack_env is None:
                        cached_stack_env = _make_stack_cube_env(cam_view, ruid)
                    env = cached_stack_env
                    env.reset(seed=int(case["seed"]))
                    q_init = torch.tensor(
                        maniskill_env._reset_qpos_for_robot(ruid),
                        dtype=torch.float32,
                        device=env.unwrapped.device,
                    ).unsqueeze(0)
                    env.unwrapped.agent.reset(q_init)
                    obs = _settle_ms_fast(env, settle_steps=10)
                    rot180 = maniskill_env._wrist_rotate_180_for_env(env)
                    ta = env.unwrapped.cubeA
                    tb = env.unwrapped.cubeB
                    tseg = int(ta.per_scene_id[0].item())
                    dseg: int | None = int(tb.per_scene_id[0].item())
                    rsegs = {
                        int(lk.per_scene_id[0].item())
                        for lk in env.unwrapped.agent.robot.links
                    }
                    _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                    dists = {"cubeB": tb}
                    prompt = "Stack the red cube onto the green cube."
                else:
                    env = maniskill_env._make_single_episode_env(
                        case, camera_view=cam_view, robot_uid=ruid
                    )
                    if target_dz_cm != 0.0:
                        stress_test.apply_maniskill_elevation(
                            env,
                            seed=int(case["seed"]),
                            target_dz_cm=target_dz_cm,
                        )
                    else:
                        env.reset(seed=int(case["seed"]))
                    obs = _settle_ms_fast(env, settle_steps=10)
                    rot180 = maniskill_env._wrist_rotate_180_for_env(env)
                    ta = env.unwrapped.obj_actors[int(case["target_idx"])]
                    tseg, dseg = int(ta.per_scene_id[0].item()), None
                    rsegs = {
                        int(lk.per_scene_id[0].item())
                        for lk in env.unwrapped.agent.robot.links
                    }
                    _, _, _, _, rpw, rrw = maniskill_env._get_ms_state(env)
                    dists = {
                        f"obj_{j}": env.unwrapped.obj_actors[j]
                        for j in range(len(env.unwrapped.obj_actors))
                        if j != int(case["target_idx"])
                    }
                    prompt = str(
                        case.get("prompt")
                        or f"Pick up the {case['objects'][int(case['target_idx'])]['name']}."
                    )
                tracker = contract.LiftHoldTracker(
                    initial_target_z=float(ta.pose.p[0, 2].item()),
                    initial_distractor_z={
                        k: float(a.pose.p[0, 2].item()) for k, a in dists.items()
                    },
                    control_freq_hz=15.0,
                )
                st0 = maniskill_env._get_ms_state(env)
                prev_p = rrw.T @ (st0[0] - rpw)
                prev_r = contract.panda_rot_to_d18_rot(rrw.T @ st0[1])
                prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
                last_chunk: np.ndarray | None = None
                step, ci, last_ran = 0, 0, 1
                while step < max_steps:
                    need_seg = (seg_mode == "always") or (seg_mode == "t0" and ci == 0)
                    ext_f = _capture_ms_frame(
                        env,
                        obs,
                        "base_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_seg_id=dseg,
                    )
                    wri_f = _capture_ms_frame(
                        env,
                        obs,
                        "hand_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        need_seg=need_seg,
                        dest_seg_id=dseg,
                    )
                    st = maniskill_env._get_ms_state(env)
                    cur_p = rrw.T @ (st[0] - rpw)
                    cur_r = contract.panda_rot_to_d18_rot(rrw.T @ st[1])
                    if ci > 0:
                        if prev_mode == "zero":
                            prev_d = np.array(
                                [0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32
                            )
                        elif prev_mode == "pred" and last_chunk is not None:
                            prev_d = _compute_prev_delta_from_chunk(
                                last_chunk, exec_horizon
                            )
                        else:
                            prev_d = _compute_measured_prev_delta(
                                cur_p, cur_r, prev_p, prev_r, last_ran
                            )
                    prev_p, prev_r = cur_p.copy(), cur_r.copy()
                    gn = float(np.clip(float(st[3]) / max(max_gw, 1e-6), 0.0, 1.0))
                    conn.send(
                        {
                            "status": "obs",
                            "case_id": cid,
                            "ep_seed": int(case["seed"]),
                            "prompt": prompt,
                            "ext_f": ext_f,
                            "wrist_f": wri_f,
                            "ee_p": cur_p,
                            "ee_r": cur_r,
                            "grip_norm": gn,
                            "prev_delta": prev_d,
                            "chunk_idx": ci,
                        }
                    )
                    reply = conn.recv()
                    if reply.get("cmd") == "shutdown":
                        return
                    raw = reply["action_chunk"]
                    last_chunk = raw
                    cp, cr, qc, _, rpn, rrn = maniskill_env._get_ms_state(env)
                    dec = contract.decode_d18_ee_local_for_panda(
                        raw,
                        anchor_panda_pos=cp,
                        anchor_panda_rot=cr,
                        anchor_qpos=qc,
                        expected_horizon=int(raw.shape[0]),
                    )
                    he = min(
                        max(1, min(exec_horizon, int(raw.shape[0]))), max_steps - step
                    )
                    saved_mode = env.unwrapped._obs_mode
                    done = False
                    ran = 0
                    try:
                        for k in range(he):
                            env.unwrapped._obs_mode = (
                                saved_mode if k == he - 1 else "none"
                            )
                            obs, _, _, _, _ = env.step(
                                maniskill_env._world_pose_to_ms_action(
                                    dec.target_positions[k],
                                    dec.target_rotations[k],
                                    float(dec.gripper_closedness[k]),
                                    rpn,
                                    rrn,
                                )
                            )
                            step += 1
                            ran += 1
                            pnow = maniskill_env._get_ms_tcp_pos(env)
                            picked = tracker.update(
                                tcp_pos=pnow,
                                target_pos=ta.pose.p[0]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float64),
                                distractor_positions={
                                    kd: a.pose.p[0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(np.float64)
                                    for kd, a in dists.items()
                                },
                                target_in_contact=maniskill_env._check_ms_finger_contact(
                                    env, ta
                                ),
                            )
                            if is_stack:
                                ev_m = env.unwrapped.evaluate()
                                if bool(ev_m["success"].item()):
                                    e2e_ok = True
                                    done = True
                                    break
                            elif picked:
                                done = True
                                break
                    finally:
                        env.unwrapped._obs_mode = saved_mode
                    last_ran = max(1, ran)
                    ci += 1
                    if done:
                        break
                m = dataclasses.asdict(tracker.finalize())
                ok_ep = bool(e2e_ok) if is_stack else bool(m["strict_success"])
                raw_bk = (
                    "success"
                    if ok_ep
                    else (
                        "place_fail"
                        if (is_stack and bool(m["strict_success"]))
                        else str(m["failure_bucket"])
                    )
                )
                rec = {
                    "case_id": cid,
                    "prompt": prompt,
                    "success": ok_ep,
                    "failure_bucket": _map_bucket(
                        raw_bk,
                        ok_ep,
                        bool(m.get("wrong_object_lift")),
                        bool(m.get("ever_target_contact")),
                    ),
                    "raw_bucket": raw_bk,
                }
            except Exception as exc:  # noqa: BLE001
                rec = _make_error_episode(cid, prompt, exc)
                if is_stack and cached_stack_env is not None:
                    try:
                        cached_stack_env.close()
                    except Exception:
                        pass
                    cached_stack_env = None
            finally:
                if (not is_stack) and env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
            conn.send({"status": "done", "record": rec})
    finally:
        if cached_stack_env is not None:
            try:
                cached_stack_env.close()
            except Exception:
                pass
        conn.close()


def _run_rope3d_vectorized_panel(
    agent: RoPE3DClosedLoopAgent,
    cases: list[dict[str, Any]],
    *,
    is_stack: bool = False,
    worker_timeout_s: float = 300.0,
    on_episode_done: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run LIBERO or ManiSkill3 panel across parallel workers with batched GPU inference."""
    if not cases:
        return []
    from evaluations.cross_sim.vec_eval import _WorkStealingQueue

    env_name = str(agent.args.env)
    n_slots = min(max(1, int(agent.args.num_envs)), len(cases))
    effective_waves = 2 if n_slots >= 2 else 1
    if effective_waves == 2:
        half = n_slots // 2
        wave_slots = [list(range(0, half)), list(range(half, n_slots))]
    else:
        wave_slots = [list(range(n_slots))]

    work_queue = _WorkStealingQueue(
        cases, group_key="bddl_rel" if env_name == "libero" else None
    )
    seg_t0 = agent.needs_gt_seg(0)
    seg_t1 = agent.needs_gt_seg(1)
    seg_mode = "always" if seg_t1 else ("t0" if seg_t0 else "never")
    if env_name == "libero":
        w_cfg = {
            "robot_uid": agent.args.robot_uid
            or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID,
            "camera_view": agent.args.camera_view,
            "need_depth": agent.args.depth_source == "gt",
            "seg_mode": seg_mode,
            "e2e_mode": agent.args.libero_eval_mode == "e2e",
            "counterfactual_swap": bool(
                getattr(agent.args, "counterfactual_swap", False)
            ),
            "exec_horizon": int(agent.args.exec_horizon),
            "prev_delta_mode": str(agent.args.prev_delta_mode),
            "max_steps": int(agent.args.max_steps or 460),
        }
        target_fn = _rope3d_libero_worker
    else:
        w_cfg = {
            "robot_uid": agent.args.robot_uid or "fr3_robotiq_2f85_wristcam",
            "camera_view": agent.args.camera_view,
            "is_stack": is_stack,
            "target_dz_cm": float(agent.args.target_dz_cm),
            "need_depth": agent.args.depth_source == "gt",
            "seg_mode": seg_mode,
            "exec_horizon": int(agent.args.exec_horizon),
            "prev_delta_mode": str(agent.args.prev_delta_mode),
            "max_steps": int(agent.args.max_steps or (460 if is_stack else 380)),
        }
        target_fn = _rope3d_ms3_worker

    ctx = mp.get_context("spawn")
    conns: list[Any] = []
    procs: list[Any] = []
    for _ in range(n_slots):
        parent_c, child_c = ctx.Pipe()
        proc = ctx.Process(target=target_fn, args=(child_c, w_cfg), daemon=True)
        proc.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(proc)

    eval_seed = int(agent.args.seed)
    completed: list[dict[str, Any]] = []
    wave_active: list[set[int]] = [set() for _ in wave_slots]
    slot_case: dict[int, dict[str, Any]] = {}
    slot_state: dict[int, dict[str, Any]] = {}
    dead_slots: set[int] = set()

    state_lock = threading.Lock()
    shutting_down = threading.Event()

    def _kill_slot(slot: int, w_idx: int, reason: str) -> None:
        if shutting_down.is_set():
            return
        with state_lock:
            if shutting_down.is_set() or slot in dead_slots:
                return
            dead_slots.add(slot)
            wave_active[w_idx].discard(slot)
            active_c = slot_case.pop(slot, None)
            slot_state.pop(slot, None)
            try:
                conns[slot].close()
            except Exception:
                pass
            if procs[slot].is_alive():
                try:
                    procs[slot].terminate()
                    procs[slot].join(timeout=2.0)
                except Exception:
                    pass
            if active_c is not None:
                completed.append(
                    _make_error_episode(
                        str(active_c["case_id"]),
                        str(active_c.get("prompt") or ""),
                        RuntimeError(reason),
                    )
                )
                if on_episode_done is not None:
                    on_episode_done(completed)

    def _dispatch(slot: int, w_idx: int) -> None:
        if shutting_down.is_set():
            return
        with state_lock:
            if shutting_down.is_set() or slot in dead_slots:
                return
            case = work_queue.pop_for_slot(slot)
            if case is None:
                return
            slot_case[slot] = case
            slot_state[slot] = {
                "cached_s": None,
                "rng": None,
                "lats": {
                    k: [] for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
                },
                "vlm_errors": [],
            }
        try:
            conns[slot].send({"cmd": "start_case", "case": case})
            with state_lock:
                if not shutting_down.is_set() and slot not in dead_slots:
                    wave_active[w_idx].add(slot)
        except Exception as exc:
            _kill_slot(slot, w_idx, f"worker_send_error:{type(exc).__name__}:{exc}")

    def _collect_wave(w_idx: int) -> tuple[list[int], list[dict[str, Any]]]:
        obs_by_slot: dict[int, dict[str, Any]] = {}
        with state_lock:
            pending_slots = set(wave_active[w_idx])
        deadline = time.monotonic() + float(worker_timeout_s)
        while pending_slots and not shutting_down.is_set():
            conn_to_slot = {conns[s]: s for s in pending_slots if not conns[s].closed}
            for s in list(pending_slots):
                if conns[s].closed:
                    pending_slots.discard(s)
                    _kill_slot(s, w_idx, f"worker_crash:exitcode={procs[s].exitcode}")
            if not pending_slots or shutting_down.is_set():
                break
            rem_t = deadline - time.monotonic()
            if rem_t <= 0.0:
                ready = []
            else:
                try:
                    ready = mp_connection.wait(
                        list(conn_to_slot.keys()), timeout=min(rem_t, 1.0)
                    )
                except OSError:
                    if shutting_down.is_set():
                        break
                    ready = []
                    for s in list(pending_slots):
                        if not procs[s].is_alive() or conns[s].closed:
                            pending_slots.discard(s)
                            _kill_slot(
                                s, w_idx, f"worker_crash:exitcode={procs[s].exitcode}"
                            )
                    continue
            if shutting_down.is_set():
                break
            if not ready:
                exited = False
                for s in list(pending_slots):
                    if shutting_down.is_set():
                        break
                    try:
                        has_data = not conns[s].closed and conns[s].poll(0.0)
                    except OSError:
                        has_data = False
                    if not procs[s].is_alive() and not has_data:
                        pending_slots.discard(s)
                        _kill_slot(
                            s, w_idx, f"worker_crash:exitcode={procs[s].exitcode}"
                        )
                        exited = True
                if exited or shutting_down.is_set():
                    continue
                if time.monotonic() >= deadline:
                    for s in sorted(pending_slots):
                        _kill_slot(
                            s,
                            w_idx,
                            f"worker_timeout:no_reply_after_{worker_timeout_s:.1f}s",
                        )
                    pending_slots.clear()
                continue
            for conn in ready:
                if shutting_down.is_set():
                    break
                slot = conn_to_slot[conn]
                pending_slots.discard(slot)
                try:
                    reply = conn.recv()
                except (EOFError, OSError) as exc:
                    _kill_slot(
                        slot,
                        w_idx,
                        f"worker_crash:{type(exc).__name__}:exitcode={procs[slot].exitcode}",
                    )
                    continue
                status = reply.get("status")
                if status == "obs":
                    with state_lock:
                        st = slot_state.get(slot)
                    if st is None:
                        continue
                    if st["rng"] is None:
                        st["rng"] = _derive_episode_rng(
                            eval_seed, str(reply["case_id"]), int(reply["ep_seed"])
                        )
                    obs_by_slot[slot] = {
                        "wrist_f": reply["wrist_f"],
                        "ext_f": reply["ext_f"],
                        "prompt": str(reply["prompt"]),
                        "ee_p": reply["ee_p"],
                        "ee_r": reply["ee_r"],
                        "grip_norm": float(reply["grip_norm"]),
                        "prev_delta": reply["prev_delta"],
                        "chunk_idx": int(reply["chunk_idx"]),
                        "cached_s": st["cached_s"],
                        "rng": st["rng"],
                        "case_id": str(reply["case_id"]),
                        "eval_seed": eval_seed,
                    }
                elif status == "done":
                    rec = reply["record"]
                    with state_lock:
                        if shutting_down.is_set():
                            break
                        st = slot_state.pop(slot, None)
                        slot_case.pop(slot, None)
                        if st is not None and "latency" not in rec:
                            rec["latency"] = {
                                k: _lat_stats(v) for k, v in st["lats"].items()
                            }
                            _attach_vlm_meta(rec, {"vlm_errors": st["vlm_errors"]})
                        completed.append(rec)
                        if on_episode_done is not None:
                            on_episode_done(completed)
                        wave_active[w_idx].discard(slot)
                    _dispatch(slot, w_idx)
                else:
                    _kill_slot(slot, w_idx, f"worker_protocol_error:{status!r}")
        if shutting_down.is_set():
            return [], []
        with state_lock:
            all_dead = len(dead_slots) == n_slots
        if all_dead and work_queue.remaining_count() > 0:
            raise RuntimeError(
                f"All {n_slots} worker processes failed with {work_queue.remaining_count()} cases remaining"
            )
        ordered = sorted(obs_by_slot.keys())
        return ordered, [obs_by_slot[s] for s in ordered]

    def _wave_has_active(w_idx: int) -> bool:
        with state_lock:
            return bool(wave_active[w_idx])

    pipe_exec: ThreadPoolExecutor | None = None
    aborting = True
    try:
        for w_idx, slots in enumerate(wave_slots):
            for slot in slots:
                _dispatch(slot, w_idx)

        def _infer_and_send(
            w_idx: int, o_slots: list[int], items: list[dict[str, Any]]
        ) -> None:
            chunks, s_states, lat_list = agent.predict_batch(items)
            for i, slot in enumerate(o_slots):
                with state_lock:
                    st = slot_state.get(slot)
                    if st is not None:
                        st["cached_s"] = s_states[i]
                        if (
                            isinstance(s_states[i], dict)
                            and "vlm_errors" in s_states[i]
                        ):
                            st["vlm_errors"] = list(s_states[i]["vlm_errors"])
                        for k, v in lat_list[i].items():
                            st["lats"][k].append(v)
                try:
                    conns[slot].send({"cmd": "step_chunk", "action_chunk": chunks[i]})
                except Exception as exc:
                    _kill_slot(
                        slot, w_idx, f"worker_send_error:{type(exc).__name__}:{exc}"
                    )

        if effective_waves == 1:
            while _wave_has_active(0):
                o_slots, items = _collect_wave(0)
                if o_slots:
                    _infer_and_send(0, o_slots, items)
        else:
            pipe_exec = ThreadPoolExecutor(max_workers=1)
            pending: tuple[int, Future[Any]] | None = None
            if _wave_has_active(0):
                pending = (0, pipe_exec.submit(_collect_wave, 0))
            elif _wave_has_active(1):
                pending = (1, pipe_exec.submit(_collect_wave, 1))
            while pending is not None:
                w, fut = pending
                pending = None
                o_slots, items = fut.result()
                other = 1 - w
                if o_slots:
                    if _wave_has_active(other):
                        pending = (other, pipe_exec.submit(_collect_wave, other))
                    _infer_and_send(w, o_slots, items)
                    if pending is None and _wave_has_active(w):
                        pending = (w, pipe_exec.submit(_collect_wave, w))
                else:
                    if _wave_has_active(other):
                        pending = (other, pipe_exec.submit(_collect_wave, other))
                    elif _wave_has_active(w):
                        pending = (w, pipe_exec.submit(_collect_wave, w))

        with state_lock:
            all_dead = len(dead_slots) == n_slots
        if all_dead and work_queue.remaining_count() > 0:
            raise RuntimeError(
                f"All {n_slots} worker processes failed with {work_queue.remaining_count()} cases remaining"
            )
        aborting = False
    finally:
        shutting_down.set()
        for conn in conns:
            try:
                conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        join_budget = 0.5 if aborting else 10.0
        deadline = time.monotonic() + join_budget
        for p in procs:
            p.join(timeout=max(0.05, deadline - time.monotonic()))
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        if pipe_exec is not None:
            pipe_exec.shutdown(wait=True, cancel_futures=True)

    order = {str(c["case_id"]): i for i, c in enumerate(cases)}
    completed.sort(key=lambda r: order[str(r["case_id"])])
    return completed


def _frame_from_view_dict(view: dict[str, Any]) -> e3m.MultiModalFrame:
    rgb = np.asarray(view["rgb"], dtype=np.uint8)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    zmask = np.zeros((h, w), dtype=bool)
    dm = view.get("depth_m")
    return e3m.MultiModalFrame(
        rgb=rgb,
        depth_m=np.asarray(dm, dtype=np.float64) if dm is not None else None,
        target_mask=zmask,
        dest_mask=zmask,
        robot_mask=zmask,
        intrinsics=tuple(float(v) for v in view["intrinsics"]),
        cam2base_cv=np.asarray(view["cam2base_cv"], dtype=np.float64),
    )


def _run_robolab(
    agent: RoPE3DClosedLoopAgent,
    session: robolab_env.RoboLabSession,
    *,
    on_episode_done: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    need_d = agent.args.depth_source == "gt"
    for ep_idx in range(int(agent.args.limit)):
        t0 = time.perf_counter()
        ep_seed = int(agent.args.seed) + ep_idx
        case_id = f"robolab_{agent.args.task_suite}_{ep_idx:03d}"
        prompt = str(agent.args.task_suite)
        ep_meta: dict[str, Any] = {}
        try:
            obs = session.reset_episode(ep_seed)
            prompt = str(session.prompt)
            max_steps = int(agent.args.max_steps or min(session.max_episode_steps, 260))
            step = 0

            def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                ext_d, wri_d = session.capture_views(obs, need_depth=need_d)
                return _frame_from_view_dict(ext_d), _frame_from_view_dict(wri_d)

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal obs, step
                cur_p, cur_r = session.get_d18_tcp_pose_base()
                dec = contract.decode_d18_ee_local_chunk(
                    raw,
                    anchor_d18_pos=cur_p,
                    anchor_d18_rot=cur_r,
                    expected_horizon=int(raw.shape[0]),
                )
                assert (
                    dec.target_positions is not None
                    and dec.target_rotations is not None
                )
                rem = max_steps - step
                if rem <= 0:
                    return 0, True
                hs = max(1, min(int(eh), int(raw.shape[0]), rem))
                ran = 0
                for k in range(hs):
                    act = robolab_env.d18_tcp_to_robolab_abs_ik_action(
                        dec.target_positions[k],
                        dec.target_rotations[k],
                        float(dec.gripper_closedness[k]),
                    )
                    obs, done = session.step_action(act, render=(k == hs - 1))
                    step += 1
                    ran += 1
                    if done:
                        return ran, True
                return ran, False

            lats = _rollout_loop(
                agent,
                prompt,
                max_steps,
                robolab_env.ROBOLAB_MAX_OPEN_WIDTH_M,
                _cap,
                session.get_d18_tcp_pose_base,
                session.get_gripper_width_m,
                _exec,
                ep_seed,
                case_id=case_id,
                ep_meta=ep_meta,
            )
            verdict = session.get_episode_verdict()
            ok_ep = bool(verdict.get("success") is True)
            sub_s = verdict.get("subtask_score")
            raw_bk = (
                "success"
                if ok_ep
                else (
                    "grasp_fail"
                    if (sub_s is not None and float(sub_s) > 0.0)
                    else "approach_miss"
                )
            )
            rec = _attach_vlm_meta(
                {
                    "case_id": case_id,
                    "prompt": prompt,
                    "success": ok_ep,
                    "failure_bucket": raw_bk,
                    "raw_bucket": raw_bk,
                    "subtask_score": sub_s,
                    "subtask_completed": verdict.get("subtask_completed"),
                    "steps": step,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "latency": {k: _lat_stats(v) for k, v in lats.items()},
                },
                ep_meta,
            )
            print(
                f"[RoboLab {ep_idx + 1:02d}/{agent.args.limit:02d}] ok={ok_ep} "
                f"sub={sub_s} steps={step} wall={rec['wall_s']}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            rec = _make_error_episode(case_id, prompt, exc)
            rec["wall_s"] = round(time.perf_counter() - t0, 2)
            print(
                f"[RoboLab {ep_idx + 1:02d}/{agent.args.limit:02d}] ERROR={rec['error']}",
                flush=True,
            )
        episodes.append(rec)
        if on_episode_done is not None:
            on_episode_done(episodes)
    return episodes


def _run_robodojo(
    agent: RoPE3DClosedLoopAgent,
    session: robodojo_env.RoboDojoFR3Session,
    *,
    on_episode_done: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    need_d = agent.args.depth_source == "gt"
    for ep_idx in range(int(agent.args.limit)):
        t0 = time.perf_counter()
        ep_seed = int(agent.args.seed) + ep_idx
        case_id = f"robodojo_{agent.args.task_suite}_{ep_idx:03d}"
        err_msg: str | None = None
        verdict: dict[str, Any] = {}
        lats: dict[str, list[float]] = {
            k: [] for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
        }
        prompt = str(agent.args.task_suite)
        step = 0
        anchor_base: np.ndarray | None = None
        vlm_anchor_dist_cm: float | None = None
        min_tcp_to_obj_cm: float | None = None
        min_tcp_to_anchor_cm: float | None = None
        max_obj_lift_cm: float | None = None
        ik_errs_cm: list[float] = []
        max_grip_cmd = 0.0
        target_inst: str | None = None
        ep_meta: dict[str, Any] = {}
        try:
            session.reset_episode(ep_seed)
            prompt = str(session.prompt)
            max_steps = int(agent.args.max_steps or session.max_episode_steps)
            t0_tel = session.get_target_telemetry()
            target_inst = t0_tel.get("target_inst")
            t0_obj_center = t0_tel.get("obj_center_base")

            def _on_chunk(cs: dict[str, Any] | None) -> None:
                nonlocal anchor_base, vlm_anchor_dist_cm
                if anchor_base is not None or not isinstance(cs, dict):
                    return
                ap = cs.get("anchor_pos")
                av = cs.get("anchor_valid")
                if ap is None or av is None:
                    return
                ap_np = ap.detach().cpu().numpy() if hasattr(ap, "detach") else ap
                av_np = av.detach().cpu().numpy() if hasattr(av, "detach") else av
                ap_arr = np.asarray(ap_np, dtype=np.float64).reshape(-1, 3)
                av_arr = np.asarray(av_np, dtype=bool).reshape(-1)
                if av_arr.size > 0 and bool(av_arr[0]):
                    anchor_base = ap_arr[0].copy()
                    if t0_obj_center is not None:
                        vlm_anchor_dist_cm = float(
                            np.linalg.norm(anchor_base - t0_obj_center) * 100.0
                        )

            def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                ext_d, wri_d = session.capture_views(need_depth=need_d)
                return _frame_from_view_dict(ext_d), _frame_from_view_dict(wri_d)

            def _exec(raw: np.ndarray, eh: int) -> tuple[int, bool]:
                nonlocal step, verdict, min_tcp_to_obj_cm, min_tcp_to_anchor_cm
                nonlocal max_obj_lift_cm, max_grip_cmd
                cur_p, cur_r = session.get_d18_ee_pose_base()
                dec = contract.decode_d18_ee_local_chunk(
                    raw,
                    anchor_d18_pos=cur_p,
                    anchor_d18_rot=cur_r,
                    expected_horizon=int(raw.shape[0]),
                )
                assert (
                    dec.target_positions is not None
                    and dec.target_rotations is not None
                )
                hs = max(1, min(int(eh), int(raw.shape[0])))
                ran = 0
                for k in range(hs):
                    if step >= max_steps:
                        return ran, True
                    g_k = float(dec.gripper_closedness[k])
                    max_grip_cmd = max(max_grip_cmd, g_k)
                    done, info = session.step_d18_tcp(
                        dec.target_positions[k],
                        dec.target_rotations[k],
                        g_k,
                    )
                    p_act, _ = session.get_d18_ee_pose_base()
                    ik_errs_cm.append(
                        float(np.linalg.norm(p_act - dec.target_positions[k]) * 100.0)
                    )
                    if anchor_base is not None:
                        d_anc = float(np.linalg.norm(p_act - anchor_base) * 100.0)
                        min_tcp_to_anchor_cm = (
                            d_anc
                            if min_tcp_to_anchor_cm is None
                            else min(min_tcp_to_anchor_cm, d_anc)
                        )
                    tel = session.get_target_telemetry()
                    obj_c = tel.get("obj_center_base")
                    if obj_c is not None:
                        d_obj = float(np.linalg.norm(p_act - obj_c) * 100.0)
                        min_tcp_to_obj_cm = (
                            d_obj
                            if min_tcp_to_obj_cm is None
                            else min(min_tcp_to_obj_cm, d_obj)
                        )
                    lift_cm = tel.get("obj_lift_cm")
                    if lift_cm is not None:
                        max_obj_lift_cm = (
                            float(lift_cm)
                            if max_obj_lift_cm is None
                            else max(max_obj_lift_cm, float(lift_cm))
                        )
                    verdict = info
                    step += 1
                    ran += 1
                    if done:
                        return ran, True
                return ran, False

            lats = _rollout_loop(
                agent,
                prompt,
                max_steps,
                robodojo_env.ROBODOJO_MAX_OPEN_WIDTH_M,
                _cap,
                session.get_d18_ee_pose_base,
                session.get_gripper_width_m,
                _exec,
                ep_seed,
                on_chunk=_on_chunk,
                case_id=case_id,
                ep_meta=ep_meta,
            )
            _, verdict = session.check_success(final=True)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}:{exc}"

        ok_ep = bool(err_msg is None and verdict.get("strict_success") is True)
        obj_goal = bool(verdict.get("object_goal_satisfied", False))
        if err_msg is not None:
            raw_bk = "sim_error"
        elif ok_ep:
            raw_bk = "success"
        elif vlm_anchor_dist_cm is not None and vlm_anchor_dist_cm > 10.0:
            raw_bk = "vlm_miss"
        elif max_obj_lift_cm is not None and max_obj_lift_cm >= 2.0:
            raw_bk = "grasp_slip"
        elif min_tcp_to_obj_cm is not None and min_tcp_to_obj_cm > 8.0:
            raw_bk = "approach_miss"
        elif (
            vlm_anchor_dist_cm is None
            and max_obj_lift_cm is None
            and min_tcp_to_obj_cm is None
        ):
            raw_bk = "grasp_fail" if obj_goal else "approach_miss"
        else:
            raw_bk = "grasp_fail"
        rec = _attach_vlm_meta(
            {
                "case_id": case_id,
                "prompt": prompt,
                "target_inst": target_inst,
                "success": ok_ep,
                "object_goal_satisfied": obj_goal,
                "process_score": verdict.get("process_score"),
                "failure_bucket": raw_bk,
                "raw_bucket": raw_bk,
                "vlm_anchor_to_gt_obj_dist_cm": (
                    round(vlm_anchor_dist_cm, 2)
                    if vlm_anchor_dist_cm is not None
                    else None
                ),
                "min_tcp_to_gt_obj_dist_cm": (
                    round(min_tcp_to_obj_cm, 2)
                    if min_tcp_to_obj_cm is not None
                    else None
                ),
                "min_tcp_to_anchor_dist_cm": (
                    round(min_tcp_to_anchor_cm, 2)
                    if min_tcp_to_anchor_cm is not None
                    else None
                ),
                "max_obj_lift_cm": (
                    round(max_obj_lift_cm, 2) if max_obj_lift_cm is not None else None
                ),
                "mean_ik_pos_err_cm": (
                    round(float(np.mean(ik_errs_cm)), 2) if ik_errs_cm else None
                ),
                "max_ik_pos_err_cm": (
                    round(float(np.max(ik_errs_cm)), 2) if ik_errs_cm else None
                ),
                "max_grip_cmd": round(max_grip_cmd, 3),
                "error": err_msg,
                "steps": step,
                "wall_s": round(time.perf_counter() - t0, 2),
                "latency": {k: _lat_stats(v) for k, v in lats.items()},
            },
            ep_meta,
        )
        print(
            f"[RoboDojo {ep_idx + 1:02d}/{agent.args.limit:02d}] ok={ok_ep} "
            f"bk={raw_bk} anc={rec['vlm_anchor_to_gt_obj_dist_cm']}cm "
            f"min_d={rec['min_tcp_to_gt_obj_dist_cm']}cm "
            f"lift={rec['max_obj_lift_cm']}cm ik={rec['mean_ik_pos_err_cm']}cm "
            f"steps={step} wall={rec['wall_s']}s err={err_msg}",
            flush=True,
        )
        episodes.append(rec)
        if on_episode_done is not None:
            on_episode_done(episodes)
    return episodes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for closed-loop evaluation."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--env",
        choices=(
            "mujoco_dp",
            "maniskill",
            "maniskill3",
            "libero",
            "robolab",
            "robodojo",
        ),
        required=True,
    )
    ap.add_argument("--task-suite", default="all")
    ap.add_argument(
        "--camera-view", choices=("native", "d18_aligned"), default="d18_aligned"
    )
    ap.add_argument("--libero-eval-mode", choices=("pick", "e2e"), default="pick")
    ap.add_argument("--robot-uid", default=None)
    ap.add_argument("--target-dz-cm", type=float, default=0.0)
    ap.add_argument("--panel-path", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument(
        "--grounding-mode",
        choices=("oracle_role", "live_vlm_s", "shuffled_s", "anchor_point"),
        default="oracle_role",
    )
    ap.add_argument(
        "--anchor-source",
        choices=("oracle_t0", "vllm_point", "none", "t0_static_mask", "per_step_mask"),
        default="oracle_t0",
    )
    ap.add_argument("--anchor-noise-mm", type=float, default=0.0)
    ap.add_argument("--counterfactual-swap", action="store_true")
    ap.add_argument("--vlm-url", type=str, default=None)
    ap.add_argument("--vlm-model", type=str, default="Qwen3.8-27B")
    ap.add_argument(
        "--shuffle-source", choices=("oracle_role", "live_vlm_s"), default="oracle_role"
    )
    ap.add_argument("--vlm-model-path", type=Path, default=None)
    ap.add_argument("--text-embed-vlm-path", type=Path, default=None)
    ap.add_argument("--vlm-head-profile", type=Path, default=None)
    ap.add_argument("--echo-prefill", action="store_true")
    ap.add_argument("--vlm-refresh-every", type=int, default=4)
    ap.add_argument("--warp-cached-vlm-s", action="store_true")
    ap.add_argument("--depth-source", choices=("gt", "frustum_head"), default="gt")
    ap.add_argument("--mask-non-overlap", action="store_true")
    ap.add_argument("--drop-ext", action="store_true")
    ap.add_argument("--local-radius-m", type=float, default=0.0)
    ap.add_argument(
        "--prev-delta-mode",
        choices=("measured", "zero", "pred"),
        default="measured",
    )
    ap.add_argument("--depth-ckpt", type=Path, default=None)
    ap.add_argument("--dinov2-model-path", type=Path, default=None)
    ap.add_argument("--exec-horizon", type=int, default=4)
    ap.add_argument("--ode-steps", type=int, default=10)
    ap.add_argument("--max-text-tokens", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--profile-latency", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    return ap.parse_args(argv)


def _write_eval_report(
    args: argparse.Namespace,
    episodes: list[dict[str, Any]],
    *,
    quiet: bool = False,
) -> dict[str, Any]:
    """Assemble and atomically write the closed-loop evaluation report JSON."""
    n_ok = sum(1 for e in episodes if e["success"])
    all_lat = {
        k: [
            e["latency"][k]["mean_ms"]
            for e in episodes
            if e["latency"][k]["mean_ms"] is not None
        ]
        for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    report = {
        "env": args.env,
        "task_suite": args.task_suite,
        "grounding_mode": args.grounding_mode,
        "anchor_source": (
            args.anchor_source if args.grounding_mode == "anchor_point" else None
        ),
        "depth_source": args.depth_source,
        "mask_non_overlap": bool(args.mask_non_overlap),
        "warp_cached_vlm_s": bool(args.warp_cached_vlm_s),
        "drop_ext": bool(args.drop_ext),
        "local_radius_m": float(args.local_radius_m),
        "prev_delta_mode": str(args.prev_delta_mode),
        "anchor_noise_mm": float(args.anchor_noise_mm),
        "counterfactual_swap": bool(args.counterfactual_swap),
        "seed": int(args.seed),
        "num_envs": int(getattr(args, "num_envs", 1)),
        "n_episodes": len(episodes),
        "success_count": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(len(episodes), 1), 2),
        "failure_breakdown": dict(Counter(e["failure_bucket"] for e in episodes)),
        "vlm_error_episodes": sum(
            1 for e in episodes if int(e.get("vlm_error_count", 0)) > 0
        ),
        "latency_ms": {k: _lat_stats(v) for k, v in all_lat.items()},
        "episodes": episodes,
    }
    e3m.save_strict_json(args.out_json, report)
    if not quiet:
        print(
            json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2)
        )
    return report


def main(argv: list[str] | None = None) -> None:
    """Run closed-loop evaluation and write strict JSON summary."""
    args = parse_args(argv)
    if args.env == "maniskill":
        args.env = "maniskill3"
    # Resolve all CLI paths before Isaac Sim sessions (RoboLab chdirs into third_party/robolab).
    for attr in (
        "ckpt",
        "out_json",
        "panel_path",
        "depth_ckpt",
        "dinov2_model_path",
        "vlm_model_path",
        "text_embed_vlm_path",
        "vlm_head_profile",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(args, attr, Path(val).expanduser().resolve())

    # Fail fast on contract violations BEFORE booting Isaac Sim or loading weights.
    _, _, pre_cfg = _resolve_ckpt_root_and_cfg(args.ckpt)
    _validate_eval_contract(pre_cfg, args)

    def _save_progress(eps: list[dict[str, Any]]) -> None:
        _write_eval_report(args, eps, quiet=True)

    episodes: list[dict[str, Any]] = []
    if args.env == "robolab":
        with robolab_env.RoboLabSession(
            args.task_suite,
            seed=args.seed,
            enable_depth=(args.depth_source == "gt"),
            rendering_mode="performance",
        ) as session:
            agent = RoPE3DClosedLoopAgent(args)
            try:
                episodes = _run_robolab(agent, session, on_episode_done=_save_progress)
                _write_eval_report(args, episodes)
            finally:
                agent.close()
        return
    if args.env == "robodojo":
        with robodojo_env.RoboDojoFR3Session(
            args.task_suite,
            seed=args.seed,
            enable_depth=(args.depth_source == "gt"),
            target_hw=(
                None if args.depth_source == "gt" else robodojo_env.ROBODOJO_TARGET_HW
            ),
            rendering_mode="performance",
        ) as session:
            agent = RoPE3DClosedLoopAgent(args)
            try:
                episodes = _run_robodojo(agent, session, on_episode_done=_save_progress)
                _write_eval_report(args, episodes)
            finally:
                agent.close()
        return
    agent = RoPE3DClosedLoopAgent(args)
    try:
        if args.env == "mujoco_dp":
            for i in range(args.limit):
                episodes.append(_run_mujoco_dp(agent, i))
                _save_progress(episodes)
        elif args.env == "maniskill3" and args.task_suite == "stack_cube":
            cases = [
                {"case_id": f"ms3_stack_cube_{i:03d}", "seed": int(args.seed) + i}
                for i in range(args.limit)
            ]
            if int(args.num_envs) > 1:
                episodes = _run_rope3d_vectorized_panel(
                    agent, cases, is_stack=True, on_episode_done=_save_progress
                )
            else:
                episodes = _run_ms3_cases(
                    agent, cases, is_stack=True, on_episode_done=_save_progress
                )
        else:
            pp = args.panel_path or (
                g3d.DEFAULT_LIBERO_PANEL
                if args.env == "libero"
                else g3d.DEFAULT_MS3_PANEL
            )
            panel = json.loads(pp.read_text(encoding="utf-8"))
            cases = [
                c
                for c in panel["cases"]
                if args.task_suite == "all" or c["suite"] == args.task_suite
            ][: args.limit]
            prompts = [str(c.get("prompt") or "") for c in cases if c.get("prompt")]
            if prompts:
                agent.precompute_texts(prompts)
            if int(args.num_envs) > 1:
                episodes = _run_rope3d_vectorized_panel(
                    agent, cases, is_stack=False, on_episode_done=_save_progress
                )
            elif args.env == "libero":
                episodes = _run_libero_cases(
                    agent, cases, on_episode_done=_save_progress
                )
            else:
                episodes = _run_ms3_cases(
                    agent, cases, is_stack=False, on_episode_done=_save_progress
                )
        _write_eval_report(args, episodes)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
