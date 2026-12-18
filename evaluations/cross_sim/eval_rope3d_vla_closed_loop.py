#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop evaluator for ``RoPE3DActionDiT`` across MuJoCo, ManiSkill3, and LIBERO."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
import time
import types
import urllib.request
from collections import Counter
from collections.abc import Callable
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
    if any(k in low for k in ("grasp", "slip", "lift")) or (
        not contact and "timeout" not in low
    ):
        return "grasp_fail"
    return "timeout"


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
    ) -> None:
        self.source, self.dev, self.model, self.dino = source, dev, None, None
        self.mask_non_overlap = bool(mask_non_overlap)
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
        self, frames: list[e3m.MultiModalFrame]
    ) -> tuple[
        list[np.ndarray], list[np.ndarray | None], list[np.ndarray | None], float
    ]:
        """Return ``(depths_m, normals_base, confs, latency_ms)``."""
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
        ds_out, ns_out, cs_out = [], [], []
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
            ds_out.append(dm.cpu().numpy())
            ns_out.append(nb.cpu().numpy())
            cs_out.append(cf.cpu().numpy())
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        return ds_out, ns_out, cs_out, (time.perf_counter() - t0) * 1e3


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
    elif args.env in ("robolab", "robodojo") and (
        args.grounding_mode == "oracle_role"
        or (
            args.grounding_mode == "shuffled_s"
            and getattr(args, "shuffle_source", "oracle_role") == "oracle_role"
        )
    ):
        raise ValueError(
            f"--env {args.env!r} has no GT segmentation masks; oracle_role is unsupported"
        )
    if bool(getattr(args, "counterfactual_swap", False)) and not (
        args.env == "libero" and args.libero_eval_mode == "pick"
    ):
        raise ValueError(
            "--counterfactual-swap is only supported for --env libero --libero-eval-mode pick"
        )


class RoPE3DClosedLoopAgent:
    """Policy, grounding, and depth runner for closed-loop evaluation."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dev = torch.device(
            args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.use_amp = self.dev.type == "cuda" and args.precision == "bf16"
        ckpt = Path(args.ckpt).expanduser().resolve()
        if ckpt.name == "full_weights.pt":
            root = ckpt.parent.parent
        else:
            root = ckpt / "actor" if (ckpt / "actor").is_dir() else ckpt
        cfg_dict = json.loads((root / "config.json").read_text(encoding="utf-8"))
        w_p = (
            ckpt if ckpt.is_file() else (root / "model_state_dict" / "full_weights.pt")
        )
        cfg: RoPE3DVlaConfig | DP3Config
        if cfg_dict.get("model_type") == "DP3ActionPolicy":
            cfg = DP3Config.from_dict(cfg_dict)
            self.model: RoPE3DActionDiT | DP3ActionPolicy = (
                DP3ActionPolicy(cfg).to(self.dev).eval()
            )
        else:
            cfg = RoPE3DVlaConfig.from_dict(cfg_dict)
            self.model = RoPE3DActionDiT(cfg).to(self.dev).eval()
        sd = torch.load(w_p, map_location="cpu", weights_only=True)
        self.model.load_state_dict(
            {e3m._strip_key(k): v for k, v in sd.items()}, strict=True
        )
        self.is_anchor_model = cfg.conditioning_mode == "anchor_point"
        _validate_eval_contract(cfg, args)
        txt_vlm = getattr(args, "text_embed_vlm_path", None) or args.vlm_model_path
        if (not self.is_anchor_model) and cfg.text_dim > 256 and txt_vlm is None:
            raise ValueError(
                f"Checkpoint text_dim={cfg.text_dim} requires --vlm-model-path "
                "or --text-embed-vlm-path to avoid silent random hash text embeddings"
            )
        self._vllm_opener: urllib.request.OpenerDirector | None = None
        self._vllm_chat_url: str | None = None
        if self.is_anchor_model and args.anchor_source == "vllm_point":
            if not args.vlm_url:
                raise ValueError(
                    "--vlm-url is required for anchor_point with --anchor-source vllm_point"
                )
            self._vllm_opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({})
            )
            self._vllm_chat_url = f"{str(args.vlm_url).rstrip('/')}/v1/chat/completions"
        self.depth = DepthAdapter(
            args.depth_source,
            args.depth_ckpt,
            self.dev,
            args.dinov2_model_path,
            mask_non_overlap=bool(getattr(args, "mask_non_overlap", False)),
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
            if args.vlm_model_path is None:
                raise ValueError("--vlm-model-path is required for live_vlm_s")
            import transformers
            from transformers import AutoConfig, AutoProcessor

            mp = str(args.vlm_model_path.expanduser().resolve())
            mtype = AutoConfig.from_pretrained(mp).model_type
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
                mp,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                device_map=str(self.dev),
            ).eval()
            self.vlm_proc = AutoProcessor.from_pretrained(mp)
        self._text_cache: dict[str, dict[str, Any]] = {}

    def _get_text(self, prompt: str) -> dict[str, Any]:
        if prompt not in self._text_cache:
            txt_vlm = (
                getattr(self.args, "text_embed_vlm_path", None)
                or self.args.vlm_model_path
            )
            reuse_vlm = (
                self.vlm_model is not None
                and self.vlm_proc is not None
                and getattr(self.args, "text_embed_vlm_path", None) is None
            )
            tc = extract_vlm_text_embeddings(
                [prompt],
                vlm_model_path=txt_vlm,
                max_tokens=self.args.max_text_tokens,
                fallback_dim=self.model.config.text_dim,
                text_repr_mode=self.model.config.text_repr_mode,
                text_layer_frac=self.model.config.text_layer_frac,
                device=str(self.dev),
                vlm_model=self.vlm_model if reuse_vlm else None,
                vlm_processor=self.vlm_proc if reuse_vlm else None,
            )
            self._text_cache[prompt] = {
                "t_txt": tc["embeds"][0].float().to(self.dev),
                "valid": tc["valid_mask"][0].to(self.dev),
                "parsed": tc["parsed"][0],
            }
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
        pts = []
        for y, x in zip(ys, xs):
            p3 = vpq.unproject_pixel_to_base(
                dm, fr.intrinsics, fr.cam2base_cv, float(x) + 0.5, float(y) + 0.5
            )
            if p3 is not None:
                pts.append(p3)
        if not pts:
            return None
        arr = np.asarray(pts, dtype=np.float32)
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

    def _resolve_episode_anchors(
        self,
        ext_f: e3m.MultiModalFrame,
        wrist_f: e3m.MultiModalFrame,
        depths: list[np.ndarray],
        prompt: str,
        need_dest: bool,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None], float]:
        """Resolve static t=0 3D surface anchor points (source, optional dest) in base frame."""
        v_ms = 0.0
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
            )
        if src_mode == "t0_static_mask":
            for slot, attr in ((0, "target_mask"), (1, "dest_mask")):
                if slot == 1 and not need_dest:
                    continue
                for dm, fr in ((depths[1], ext_f), (depths[0], wrist_f)):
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
            )
        if src_mode == "vllm_point":
            assert self._vllm_opener is not None and self._vllm_chat_url is not None
            h, w = int(ext_f.rgb.shape[0]), int(ext_f.rgb.shape[1])
            pt_s, dt_s, _, _ = vpq.query_native_point_vllm(
                self._vllm_opener,
                self._vllm_chat_url,
                str(self.args.vlm_model),
                ext_f.rgb,
                prompt,
                role="target",
            )
            v_ms += dt_s
            if pt_s is not None:
                p3 = vpq.unproject_pixel_to_base(
                    depths[1],
                    ext_f.intrinsics,
                    ext_f.cam2base_cv,
                    pt_s[0] / 1000.0 * w,
                    pt_s[1] / 1000.0 * h,
                )
                if p3 is not None:
                    pos[:kpr], val[:kpr] = p3, True
            if need_dest:
                pt_d, dt_d, _, _ = vpq.query_native_point_vllm(
                    self._vllm_opener,
                    self._vllm_chat_url,
                    str(self.args.vlm_model),
                    ext_f.rgb,
                    prompt,
                    role="dest",
                )
                v_ms += dt_d
                if pt_d is not None:
                    p3d = vpq.unproject_pixel_to_base(
                        depths[1],
                        ext_f.intrinsics,
                        ext_f.cam2base_cv,
                        pt_d[0] / 1000.0 * w,
                        pt_d[1] / 1000.0 * h,
                    )
                    if p3d is not None:
                        pos[kpr : 2 * kpr], val[kpr : 2 * kpr] = p3d, True
        else:
            # oracle_t0: K visible interior surface pixels from t=0 GT mask (zero subsequent masks).
            for slot, attr in ((0, "target_mask"), (1, "dest_mask")):
                if slot == 1 and not need_dest:
                    continue
                s0, s1 = slot * kpr, (slot + 1) * kpr
                for dm, fr in ((depths[1], ext_f), (depths[0], wrist_f)):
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
    ) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, float]]:
        """Predict one 10D action chunk and return ``(chunk, cached_s, latencies)``."""
        depths, norms, confs, d_ms = self.depth.predict([wrist_f, ext_f])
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
                anc_pos, anc_val, t0_pools, v_ms = self._resolve_episode_anchors(
                    ext_f, wrist_f, depths, prompt, need_dest, rng
                )
                s_state = {
                    "anchor_pos": anc_pos,
                    "anchor_valid": anc_val,
                    "t0_pools": t0_pools,
                }
            tp0 = time.perf_counter()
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
            obs = {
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
            with torch.amp.autocast(
                self.dev.type, dtype=torch.bfloat16, enabled=self.use_amp
            ):
                chunk = (
                    self.model.sample_actions(obs, num_steps=self.args.ode_steps)[0]
                    .float()
                    .cpu()
                    .numpy()
                )
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            p_ms = (time.perf_counter() - tp0) * 1e3
            return (
                chunk,
                s_state,
                {
                    "depth_ms": d_ms,
                    "vlm_ms": v_ms,
                    "policy_ms": p_ms,
                    "total_ms": d_ms + v_ms + p_ms,
                },
            )

        txt = self._get_text(prompt)
        v_ms, use_vlm = 0.0, self.vlm_model is not None
        s_state: dict[str, Any] | None = (
            {"s_maps": cached_s} if isinstance(cached_s, list) else cached_s
        )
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
            if self.dev.type == "cuda":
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
        tp0 = time.perf_counter()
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
        with torch.amp.autocast(
            self.dev.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            chunk = (
                self.model.sample_actions(obs, num_steps=self.args.ode_steps)[0]
                .float()
                .cpu()
                .numpy()
            )
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        p_ms = (time.perf_counter() - tp0) * 1e3
        return (
            chunk,
            s_state,
            {
                "depth_ms": d_ms,
                "vlm_ms": v_ms,
                "policy_ms": p_ms,
                "total_ms": d_ms + v_ms + p_ms,
            },
        )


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
    step_div: int,
) -> np.ndarray:
    """Normalize multi-step measured EE displacement to 1-step backward delta in current EE frame."""
    div = float(max(1, step_div))
    dp_1 = (cur_p - prev_p) / div
    dr_1 = Rotation.from_rotvec(
        Rotation.from_matrix(cur_r.T @ prev_r).as_rotvec() / div
    ).as_matrix()
    return np.concatenate((cur_r.T @ dp_1, rotation_to_6d(dr_1))).astype(np.float32)


def _rollout_loop(
    agent: RoPE3DClosedLoopAgent,
    prompt: str,
    max_steps: int,
    max_gw: float,
    capture_fn: Callable[[], tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]],
    ee_fn: Callable[[], tuple[np.ndarray, np.ndarray]],
    gw_fn: Callable[[], float],
    exec_fn: Callable[[np.ndarray, int], tuple[int, bool]],
    seed: int,
    on_chunk: Callable[[dict[str, Any] | None], None] | None = None,
) -> dict[str, list[float]]:
    lats: dict[str, list[float]] = {
        k: [] for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    rng, (prev_p, prev_r) = np.random.default_rng(seed), ee_fn()
    prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
    prev_mode = getattr(agent.args, "prev_delta_mode", "measured")
    last_chunk: np.ndarray | None = None
    cached_s: dict[str, Any] | None = None
    step, ci, last_ran = 0, 0, 1
    while step < max_steps:
        ext_f, wri_f = capture_fn()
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
                    cur_p, cur_r, prev_p, prev_r, last_ran
                )
        prev_p, prev_r = cur_p.copy(), cur_r.copy()
        gn = float(np.clip(gw_fn() / max(max_gw, 1e-6), 0.0, 1.0))
        chunk, cached_s, lc = agent.predict_chunk(
            wri_f, ext_f, prompt, cur_p, cur_r, gn, prev_d, ci, cached_s, rng
        )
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


def _run_mujoco_dp(agent: RoPE3DClosedLoopAgent, ep_idx: int) -> dict[str, Any]:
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

    ep_seed = agent.args.seed + ep_idx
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
            world, scene, layout, render_size=(rw, rh), sim_t0=0.0, defer_rendering=True
        )
        b2w = np.asarray(emb.base_pose_matrix(), dtype=np.float64)
        w2b, cls_ent = e3m.se3_inv(b2w), rec._geometry_class_entities()

        def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
            cams = (scene.primary_cam_name, scene.wrist_cam_name)
            rgbs = [world.render_rgb(c, rw, rh) for c in cams]
            dmms, segs = world.render_geometry_multi(cams, rw, rh, cls_ent)
            fs = []
            for i, c in enumerate(cams):
                pos, rgl = world.get_camera_world_pose(c)
                c2b = w2b @ cam2world_gl_to_cv(e3m._make_se3(rgl, pos))
                intr = tuple(float(v) for v in world.get_camera_intrinsics(c, rw, rh))
                fs.append(
                    e3m.MultiModalFrame(
                        rgbs[i],
                        dmms[i].astype(np.float64) * 1e-3,
                        segs[i] == 1,
                        segs[i] == 2,
                        segs[i] == 3,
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
            for k in range(max(1, min(eh, int(raw.shape[0])))):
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
                ran += 1
            return ran, False

        lats = _rollout_loop(
            agent,
            str(layout.prompt),
            max_steps,
            0.0868,
            _cap,
            _ee,
            lambda: float(emb.get_gripper_width(world)),
            _exec,
            ep_seed,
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
        return {
            "case_id": f"dp_{agent.args.task_suite}_{ep_idx:03d}_s{ep_seed}",
            "prompt": str(layout.prompt),
            "success": bool(verdict.strict_success),
            "failure_bucket": _map_bucket(
                rb,
                bool(verdict.strict_success),
                wl,
                bool(rec.correct_target_contact_ever),
            ),
            "raw_bucket": rb,
            "latency": {k: _lat_stats(v) for k, v in lats.items()},
        }


def _run_ms3_or_libero(
    agent: RoPE3DClosedLoopAgent, case: dict[str, Any]
) -> dict[str, Any]:
    need_d, env, e2e_ok = agent.args.depth_source == "gt", None, False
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
            b = benchmark.get_benchmark_dict()[case["suite"]]()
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
            lg, rg = libero_env._resolve_gripper_finger_geom_ids(env)
            pads = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
            tgids, rob_g = (
                libero_env._resolve_object_geom_ids(env, tname),
                e3m.sop._resolve_libero_robot_geom_ids(env),
            )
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

            def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                return (
                    e3m._capture_libero_multimodal(
                        env,
                        "agentview",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        dest_gids=dgids,
                    ),
                    e3m._capture_libero_multimodal(
                        env,
                        "robot0_eye_in_hand",
                        tgids,
                        rob_g,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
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
                nonlocal obs, e2e_ok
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
                n20 = max(1, int(round(hs * 20.0 / 15.0)))
                p20, r20, g20 = libero_env._resample_chunk_for_20hz(
                    cp,
                    cr,
                    float(np.clip(1.0 - _gw() / max_gw, 0, 1)),
                    dec.target_positions[:hs],
                    dec.target_rotations[:hs],
                    dec.gripper_closedness[:hs],
                    n_out=n20,
                )
                for k in range(n20):
                    act = libero_env._osc_pose_feedback_action(
                        obs["robot0_eef_pos"].astype(np.float64),
                        Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix(),
                        p20[k],
                        r20[k],
                        float(g20[k]),
                        continuous_gripper=cont_g,
                    )
                    obs, _, _, _ = env.step(act)
                    picked = tracker.update(
                        tcp_pos=obs["robot0_eef_pos"].astype(np.float64),
                        target_pos=libero_env._get_libero_body_pos(env, tname),
                        distractor_positions={
                            n: libero_env._get_libero_body_pos(env, n) for n in dnames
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
                return n20, False

            lats = _rollout_loop(
                agent,
                prompt,
                agent.args.max_steps or 460,
                max_gw,
                _cap,
                _ee,
                _gw,
                _exec,
                sd_ep,
            )
        else:
            ruid = agent.args.robot_uid or "fr3_robotiq_2f85_wristcam"
            max_gw = 0.080 if ("panda" in ruid and "robotiq" not in ruid) else 0.086
            is_stack = agent.args.task_suite == "stack_cube"
            if is_stack:
                import gymnasium as gym
                import mani_skill.envs  # noqa: F401
                from mani_skill.utils.structs.types import SimConfig

                maniskill_env._ensure_robot_registered(ruid)
                env = gym.make(
                    "StackCube-v1",
                    obs_mode="rgb+depth+segmentation",
                    control_mode="pd_ee_pose",
                    robot_uids=ruid,
                    reward_mode="none",
                    render_mode="rgb_array",
                    max_episode_steps=None,
                    sensor_configs={
                        "base_camera": {"width": 640, "height": 360},
                        "hand_camera": {"width": 640, "height": 360},
                    },
                    sim_config=SimConfig(control_freq=15, sim_freq=120),
                )
                env.reset(seed=int(case["seed"]))
                q_init = torch.tensor(
                    maniskill_env._reset_qpos_for_robot(ruid),
                    dtype=torch.float32,
                    device=env.unwrapped.device,
                ).unsqueeze(0)
                env.unwrapped.agent.reset(q_init)
                obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)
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
                obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)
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

            def _cap() -> tuple[e3m.MultiModalFrame, e3m.MultiModalFrame]:
                return (
                    e3m._capture_maniskill_multimodal(
                        env,
                        obs,
                        "base_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
                        dest_seg_id=dseg,
                    ),
                    e3m._capture_maniskill_multimodal(
                        env,
                        obs,
                        "hand_camera",
                        tseg,
                        rsegs,
                        rpw,
                        rrw,
                        rotate_wrist_180=rot180,
                        need_depth=need_d,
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
                nonlocal obs, e2e_ok
                cp, cr, qc, _, rpn, rrn = maniskill_env._get_ms_state(env)
                dec = contract.decode_d18_ee_local_for_panda(
                    raw,
                    anchor_panda_pos=cp,
                    anchor_panda_rot=cr,
                    anchor_qpos=qc,
                    expected_horizon=int(raw.shape[0]),
                )
                he = max(1, min(eh, int(raw.shape[0])))
                for k in range(he):
                    obs, _, _, _, _ = env.step(
                        maniskill_env._world_pose_to_ms_action(
                            dec.target_positions[k],
                            dec.target_rotations[k],
                            float(dec.gripper_closedness[k]),
                            rpn,
                            rrn,
                        )
                    )
                    pnow = maniskill_env._get_ms_state(env)[0]
                    picked = tracker.update(
                        tcp_pos=pnow,
                        target_pos=ta.pose.p[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64),
                        distractor_positions={
                            kd: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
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
                return he, False

            lats = _rollout_loop(
                agent,
                prompt,
                agent.args.max_steps or (460 if is_stack else 380),
                max_gw,
                _cap,
                _ee,
                _gw,
                _exec,
                int(case["seed"]),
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
        return {
            "case_id": str(case["case_id"]),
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
        }
    finally:
        if env is not None:
            env.close()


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
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    need_d = agent.args.depth_source == "gt"
    for ep_idx in range(int(agent.args.limit)):
        t0 = time.perf_counter()
        ep_seed = int(agent.args.seed) + ep_idx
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
            assert dec.target_positions is not None and dec.target_rotations is not None
            hs = max(1, min(int(eh), int(raw.shape[0])))
            ran = 0
            for k in range(hs):
                if step >= max_steps:
                    return ran, True
                act = robolab_env.d18_tcp_to_robolab_abs_ik_action(
                    dec.target_positions[k],
                    dec.target_rotations[k],
                    float(dec.gripper_closedness[k]),
                )
                obs, done = session.step_action(act)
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
        rec = {
            "case_id": f"robolab_{agent.args.task_suite}_{ep_idx:03d}",
            "prompt": prompt,
            "success": ok_ep,
            "failure_bucket": raw_bk,
            "raw_bucket": raw_bk,
            "subtask_score": sub_s,
            "subtask_completed": verdict.get("subtask_completed"),
            "steps": step,
            "wall_s": round(time.perf_counter() - t0, 2),
            "latency": {k: _lat_stats(v) for k, v in lats.items()},
        }
        print(
            f"[RoboLab {ep_idx + 1:02d}/{agent.args.limit:02d}] ok={ok_ep} "
            f"sub={sub_s} steps={step} wall={rec['wall_s']}s",
            flush=True,
        )
        episodes.append(rec)
    return episodes


def _run_robodojo(
    agent: RoPE3DClosedLoopAgent,
    session: robodojo_env.RoboDojoFR3Session,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    need_d = agent.args.depth_source == "gt"
    for ep_idx in range(int(agent.args.limit)):
        t0 = time.perf_counter()
        ep_seed = int(agent.args.seed) + ep_idx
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
            )
            _, verdict = session.check_success()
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
        rec = {
            "case_id": f"robodojo_{agent.args.task_suite}_{ep_idx:03d}",
            "prompt": prompt,
            "target_inst": target_inst,
            "success": ok_ep,
            "object_goal_satisfied": obj_goal,
            "process_score": verdict.get("process_score"),
            "failure_bucket": raw_bk,
            "raw_bucket": raw_bk,
            "vlm_anchor_to_gt_obj_dist_cm": (
                round(vlm_anchor_dist_cm, 2) if vlm_anchor_dist_cm is not None else None
            ),
            "min_tcp_to_gt_obj_dist_cm": (
                round(min_tcp_to_obj_cm, 2) if min_tcp_to_obj_cm is not None else None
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
        }
        print(
            f"[RoboDojo {ep_idx + 1:02d}/{agent.args.limit:02d}] ok={ok_ep} "
            f"bk={raw_bk} anc={rec['vlm_anchor_to_gt_obj_dist_cm']}cm "
            f"min_d={rec['min_tcp_to_gt_obj_dist_cm']}cm "
            f"lift={rec['max_obj_lift_cm']}cm ik={rec['mean_ik_pos_err_cm']}cm "
            f"steps={step} wall={rec['wall_s']}s err={err_msg}",
            flush=True,
        )
        episodes.append(rec)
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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    return ap.parse_args(argv)


def _write_eval_report(
    args: argparse.Namespace, episodes: list[dict[str, Any]]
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
        "n_episodes": len(episodes),
        "success_count": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(len(episodes), 1), 2),
        "failure_breakdown": dict(Counter(e["failure_bucket"] for e in episodes)),
        "latency_ms": {k: _lat_stats(v) for k, v in all_lat.items()},
        "episodes": episodes,
    }
    e3m.save_strict_json(args.out_json, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))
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
    episodes: list[dict[str, Any]] = []
    if args.env == "robolab":
        with robolab_env.RoboLabSession(
            args.task_suite,
            seed=args.seed,
            enable_depth=(args.depth_source == "gt"),
            rendering_mode="performance",
        ) as session:
            agent = RoPE3DClosedLoopAgent(args)
            episodes = _run_robolab(agent, session)
            _write_eval_report(args, episodes)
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
            episodes = _run_robodojo(agent, session)
            _write_eval_report(args, episodes)
        return
    agent = RoPE3DClosedLoopAgent(args)
    if args.env == "mujoco_dp":
        episodes = [_run_mujoco_dp(agent, i) for i in range(args.limit)]
    elif args.env == "maniskill3" and args.task_suite == "stack_cube":
        cases = [
            {"case_id": f"ms3_stack_cube_{i:03d}", "seed": int(args.seed) + i}
            for i in range(args.limit)
        ]
        episodes = [_run_ms3_or_libero(agent, c) for c in cases]
    else:
        pp = args.panel_path or (
            g3d.DEFAULT_LIBERO_PANEL if args.env == "libero" else g3d.DEFAULT_MS3_PANEL
        )
        panel = json.loads(pp.read_text(encoding="utf-8"))
        cases = [
            c
            for c in panel["cases"]
            if args.task_suite == "all" or c["suite"] == args.task_suite
        ][: args.limit]
        episodes = [_run_ms3_or_libero(agent, c) for c in cases]
    _write_eval_report(args, episodes)


if __name__ == "__main__":
    main()
