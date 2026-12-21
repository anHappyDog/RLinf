# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unified ``VlaSimPolicy``-compatible inference wrapper for Geo-DiT checkpoints."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from evaluations.vla_sim.policy import (
    load_policy_metadata,
    normalize_flow_time_wrist_route,
    sample_batch_noise,
)
from rlinf.data.datasets.openpi.control_schema import normalize, unnormalize
from rlinf.data.datasets.openpi_official.qtarget import QtargetOutputTransform
from rlinf.utils.logging import get_logger

_LOGGER = get_logger()
_CONFIG_CANDIDATES = ("actor/config.json", "config.json")
_DEFAULT_MOGE2_PATH = ""
_DEFAULT_MOGE2_INPUT_HW = (252, 448)
_DEFAULT_MOGE2_NUM_TOKENS = 768
_UINT8_MAX = float(np.iinfo(np.uint8).max)
_GEO_DIT_TYPES = frozenset({"geo_dit", "geodit", "geo_dit_policy", "geoditpolicy"})
_NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_BOX_RE = re.compile(
    rf"\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]"
)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_hw_env(name: str, default: tuple[int, int]) -> tuple[int, int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    parts = [p.strip() for p in raw.replace("x", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected {name}='H,W', got {raw!r}")
    return (int(parts[0]), int(parts[1]))


def is_geo_dit_checkpoint(model_path: str | Path) -> bool:
    """Return True when ``model_path`` points to a Geo-DiT checkpoint directory."""
    root = Path(model_path).expanduser()
    if not root.exists():
        return False
    for rel in _CONFIG_CANDIDATES:
        cfg_path = root / rel
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        model_type = str(cfg.get("model_type") or "").strip().lower()
        archs = {str(a).strip().lower() for a in (cfg.get("architectures") or ())}
        if model_type in _GEO_DIT_TYPES or bool(archs & _GEO_DIT_TYPES):
            return True
    return False


def _normalize_box(
    coords: list[Any] | tuple[Any, ...], image_hw: tuple[int, int] | None = None
) -> tuple[float, float, float, float] | None:
    if len(coords) != 4 or any(isinstance(v, bool) for v in coords):
        return None
    try:
        vals = [float(v) for v in coords]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals) or min(vals) < 0.0:
        return None
    x1, y1, x2, y2 = vals
    max_v = max(vals)
    if max_v > 1000.0:
        if image_hw is None or image_hw[0] <= 0 or image_hw[1] <= 0:
            return None
        h, w = float(image_hw[0]), float(image_hw[1])
        x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
    elif max_v > 1.0:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    x1, y1 = min(1.0, max(0.0, x1)), min(1.0, max(0.0, y1))
    x2, y2 = min(1.0, max(0.0, x2)), min(1.0, max(0.0, y2))
    return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None


def _extract_box(obj: Any) -> list[Any] | None:
    if isinstance(obj, dict):
        for key in ("bbox_2d", "bbox", "box_2d"):
            val = obj.get(key)
            if isinstance(val, (list, tuple)) and len(val) == 4:
                return list(val)
        for val in obj.values():
            if (found := _extract_box(val)) is not None:
                return found
    elif isinstance(obj, list):
        if len(obj) == 4 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj
        ):
            return obj
        for item in obj:
            if (found := _extract_box(item)) is not None:
                return found
    return None


def parse_bbox_xyxy(
    text: str, image_hw: tuple[int, int] | None = None
) -> tuple[float, float, float, float] | None:
    """Parse a VLM grounding response into normalized ``[0, 1]`` ``(x1, y1, x2, y2)``."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = _THINK_RE.sub("", text).strip()
    for block in (cleaned, *re.findall(r"\{[^{}]*\}", cleaned)):
        try:
            obj = json.loads(block)
        except Exception:
            continue
        if (raw := _extract_box(obj)) is not None:
            if (box := _normalize_box(raw, image_hw=image_hw)) is not None:
                return box
    match = _BOX_RE.search(cleaned)
    return _normalize_box(list(match.groups()), image_hw=image_hw) if match else None


class BrainBboxClient:
    """Concurrent OpenAI-compatible vLLM bbox client with per-case caching."""

    def __init__(
        self,
        url: str,
        *,
        model: str = "qwen3-vl-4b",
        refresh_every: int = 0,
        timeout_s: float = 15.0,
        max_workers: int = 8,
    ) -> None:
        cleaned = url.strip()
        if cleaned and not cleaned.endswith("/chat/completions"):
            base = cleaned.rstrip("/")
            cleaned = base + (
                "/chat/completions" if base.endswith("/v1") else "/v1/chat/completions"
            )
        self.url = cleaned
        self.model = str(model)
        self.refresh_every = max(0, int(refresh_every))
        self.timeout_s = float(timeout_s)
        self.max_workers = max(1, int(max_workers))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._cache: dict[str, tuple[float, float, float, float] | None] = {}

    def should_query(self, case_id: str, generation: int) -> bool:
        """Return True when ``(case_id, generation)`` requires a fresh Brain query."""
        if case_id not in self._cache or generation == 0:
            return True
        return self.refresh_every > 0 and (generation % self.refresh_every == 0)

    def _query_one(
        self, rgb_hwc: np.ndarray, prompt: str
    ) -> tuple[float, float, float, float] | None:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb_hwc, dtype=np.uint8)).save(
            buf, format="JPEG", quality=90
        )
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        prompt_text = (
            f'Locate the target object for: "{prompt}". '
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]} in 0-1000.'
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "\n".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict)
                )
            return parse_bbox_xyxy(str(content), image_hw=rgb_hwc.shape[:2])
        except Exception as exc:
            _LOGGER.warning("Brain bbox query failed (%s): %s", self.url, exc)
            return None

    def resolve_batch(
        self,
        ext_rgbs: list[np.ndarray],
        prompts: list[str],
        case_ids: list[str],
        generations: list[int],
    ) -> list[tuple[float, float, float, float] | None]:
        """Resolve normalized bboxes for a batch, querying vLLM concurrently on misses."""
        if not self.url:
            return [None] * len(case_ids)
        pending = [
            i
            for i, (cid, gen) in enumerate(zip(case_ids, generations, strict=True))
            if self.should_query(cid, int(gen))
        ]
        if len(pending) == 1:
            i = pending[0]
            self._cache[case_ids[i]] = self._query_one(ext_rgbs[i], prompts[i])
        elif len(pending) > 1:
            with ThreadPoolExecutor(
                max_workers=min(len(pending), self.max_workers)
            ) as pool:
                futs = [
                    (i, pool.submit(self._query_one, ext_rgbs[i], prompts[i]))
                    for i in pending
                ]
                for i, fut in futs:
                    self._cache[case_ids[i]] = fut.result()
        return [self._cache.get(cid) for cid in case_ids]


def apply_geo_diagnostics(
    ext_geo: Any,
    wri_geo: Any,
    *,
    flatten_3d: bool = False,
    zero_mask: bool = False,
) -> tuple[Any, Any]:
    """Apply causal ablations to ``ext_geo`` (6/8/9/11/12ch) and ``wri_geo`` (4/5/10ch).

    Channel layouts:
    - MoGe ``ext_geo`` (6/9/12ch): ``[normal(0:3), rel_depth(3), depth_diff(4),
      target_mask(5), optional ray_base(6:9), optional d_perp(9:12)]``.
    - ``plucker_only`` (8ch): ``[ray_ee(0:3), d_perp_ee(3:6), target_mask(6:8)]``.
    - ``plucker_rgb`` (11ch): ``[rgb_norm(0:3), ray_ee(3:6), d_perp_ee(6:9),
      target_mask(9:11)]``.
    - ``wri_geo`` (4/5/10ch): ``[normal(0:3), rel_depth(3),
      optional edge(4) | optional ray_base(4:7) + d_perp(7:10)]``.
    """
    if not flatten_3d and not zero_mask:
        return ext_geo, wri_geo
    ext_out = (
        ext_geo.clone() if hasattr(ext_geo, "clone") else np.array(ext_geo, copy=True)
    )
    wri_out = (
        wri_geo.clone() if hasattr(wri_geo, "clone") else np.array(wri_geo, copy=True)
    )
    ext_ch = int(ext_out.shape[-3])
    if flatten_3d:
        if ext_ch == 8:
            ext_out[..., 0:6, :, :] = 0.0
        elif ext_ch == 11:
            ext_out[..., 3:9, :, :] = 0.0
        else:
            ext_out[..., 0:5, :, :] = 0.0
            if ext_ch > 6:
                ext_out[..., 6:, :, :] = 0.0
        wri_out[..., 0:4, :, :] = 0.0
        if wri_out.shape[-3] >= 10:
            wri_out[..., 4:, :, :] = 0.0
    if zero_mask:
        if ext_ch in (8, 11):
            ext_out[..., -2:, :, :] = 0.0
        else:
            ext_out[..., 4:6, :, :] = 0.0
    return ext_out, wri_out


def _require_camera_info(
    obs: dict[str, Any], slot: str, case_id: str, context: str
) -> dict[str, Any]:
    cam_info = (obs.get("camera_info") or {}).get(slot)
    if not isinstance(cam_info, dict) or any(
        cam_info.get(k) is None for k in ("cam2base_cv", "intrinsics", "image_size")
    ):
        raise ValueError(
            f"GeoDitPolicy with {context} requires obs['camera_info'][{slot!r}] "
            "containing 'cam2base_cv', 'intrinsics', and 'image_size' "
            f"(case_id={case_id!r})"
        )
    return cam_info


def _require_ee_pose_base(
    obs: dict[str, Any], case_id: str, context: str
) -> dict[str, Any]:
    ee_pose = obs.get("ee_pose_base")
    if not isinstance(ee_pose, dict) or any(
        ee_pose.get(k) is None for k in ("pos", "rot")
    ):
        raise ValueError(
            f"GeoDitPolicy with {context} requires obs['ee_pose_base'] containing "
            f"'pos' and 'rot' (case_id={case_id!r})"
        )
    return ee_pose


def _resize_rgb_batch(
    rgb_list: list[np.ndarray], out_hw: tuple[int, int], device: Any
) -> Any:
    import torch
    import torch.nn.functional as F

    if len({img.shape for img in rgb_list}) == 1:
        arr = np.stack(rgb_list, axis=0).astype(np.float32) / _UINT8_MAX
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
        if tuple(tensor.shape[-2:]) != out_hw:
            tensor = F.interpolate(
                tensor,
                size=out_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)
        return tensor
    items = []
    for img in rgb_list:
        t = (
            torch.from_numpy(img.astype(np.float32) / _UINT8_MAX)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
        )
        if tuple(t.shape[-2:]) != out_hw:
            t = F.interpolate(
                t, size=out_hw, mode="bilinear", align_corners=False, antialias=True
            ).clamp(0.0, 1.0)
        items.append(t)
    return torch.cat(items, dim=0)


class _MoGe2Runner:
    """Fixed-shape compiled MoGe-2 wrapper that skips unused ``scale_head``."""

    def __init__(
        self,
        model: Any,
        *,
        device: Any,
        num_tokens: int = _DEFAULT_MOGE2_NUM_TOKENS,
        compile_enabled: bool = True,
        pad_batch: int = 0,
        recover_fn: Any = None,
    ) -> None:
        import torch

        if hasattr(model, "scale_head"):
            del model.scale_head
        self.model = model.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = torch.device(device)
        self.num_tokens = int(num_tokens)
        self.pad_batch = max(0, int(pad_batch))
        self.compiled = bool(compile_enabled and self.device.type == "cuda")
        self._recover_fn = recover_fn

        def _forward_core(
            img: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            use_fp16 = self.device.type == "cuda" and self.model.dtype != torch.float16
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=use_fp16
            ):
                out = self.model.forward(img, num_tokens=self.num_tokens)
            return out["points"].float(), out["normal"].float(), out["mask"].float()

        self._forward_fn = (
            torch.compile(_forward_core, mode="reduce-overhead")
            if self.compiled
            else _forward_core
        )

    def _run_fixed_chunk(self, chunk: Any) -> tuple[Any, Any, Any]:
        import torch

        b = int(chunk.shape[0])
        pad_b = self.pad_batch
        if b < pad_b:
            pad = chunk[-1:].expand(pad_b - b, -1, -1, -1)
            inp = torch.cat((chunk, pad), dim=0)
        else:
            inp = chunk
        if self.compiled:
            torch.compiler.cudagraph_mark_step_begin()
        pts, norm, mask = self._forward_fn(inp)
        return pts[:b].clone(), norm[:b].clone(), mask[:b].clone()

    def infer(
        self,
        image: Any,
        *,
        num_tokens: int | None = None,
        use_fp16: bool = True,
    ) -> dict[str, Any]:
        """Run fixed-shape compiled forward (no ``scale_head``) + focal-shift depth recovery."""
        del num_tokens, use_fp16
        import torch

        if self._recover_fn is None:
            from moge.utils.geometry_torch import recover_focal_shift

            self._recover_fn = recover_focal_shift

        img = image.to(device=self.device, dtype=self.model.dtype)
        b = int(img.shape[0])
        if self.pad_batch == 0:
            self.pad_batch = b
        step = self.pad_batch
        with torch.no_grad():
            if b <= step:
                pts, norm, mask = self._run_fixed_chunk(img)
            else:
                parts = [
                    self._run_fixed_chunk(img[s : s + step]) for s in range(0, b, step)
                ]
                pts = torch.cat([p[0] for p in parts], dim=0)
                norm = torch.cat([p[1] for p in parts], dim=0)
                mask = torch.cat([p[2] for p in parts], dim=0)
            mask_bin = mask > 0.5
            _, shift = self._recover_fn(pts, mask_bin)
            depth = pts[..., 2] + shift[:, None, None]
            mask_bin = mask_bin & (depth > 0.0)
            depth = torch.where(mask_bin, depth, torch.inf)
            norm = torch.where(mask_bin[..., None], norm, torch.zeros_like(norm))
        return {"depth": depth, "normal": norm, "mask": mask_bin}


def _load_moge2_model(
    model_path: str | Path,
    device: Any,
    *,
    num_tokens: int = _DEFAULT_MOGE2_NUM_TOKENS,
    compile_enabled: bool = True,
    pad_batch: int = 0,
) -> _MoGe2Runner:
    if not str(model_path).strip():
        raise ValueError(
            "RLINF_MOGE2_MODEL_PATH must be set to the MoGe-2 checkpoint path."
        )
    third_party = Path(
        os.environ.get("RLINF_THIRD_PARTY_DIR")
        or (Path(__file__).resolve().parents[3] / "third_party")
    )
    for sub in ("MoGe", "utils3d"):
        p = str(third_party / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from moge.model.v2 import MoGeModel

    return _MoGe2Runner(
        MoGeModel.from_pretrained(str(model_path)),
        device=device,
        num_tokens=num_tokens,
        compile_enabled=compile_enabled,
        pad_batch=pad_batch,
    )


class GeoDitVlaSimPolicy:
    """Single-load Geo-DiT runner sharing ``VlaSimPolicy``'s exact inference contract."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | Any = "cuda:0",
        exec_chunk: int = 8,
        num_steps: int | None = None,
        ref_assets_path: str | Path | None = None,
        backbone_model_path: str | Path | None = None,
        precision: str = "bf16",
        merge_mode: str | None = None,
        base_ckpt: str | Path | None = None,
        attention_backend: str = "flash_attention_2",
        torch_compile: bool = False,
        flow_time_wrist_route: tuple[str, float] = ("none", 0.6303),
    ) -> None:
        del backbone_model_path, base_ckpt, attention_backend, torch_compile
        import torch

        from rlinf.models.embodiment.geo_dit import GeoDitPolicy

        if merge_mode is not None:
            raise ValueError(
                f"GeoDitVlaSimPolicy does not support merge_mode={merge_mode!r}"
            )
        wrist_route = normalize_flow_time_wrist_route(flow_time_wrist_route)
        if wrist_route[0] != "none":
            raise ValueError(
                f"GeoDitVlaSimPolicy does not support flow_time_wrist_route={wrist_route!r}"
            )

        self.model_path = Path(model_path).expanduser()
        self.device = torch.device(device)
        self.precision = str(precision)
        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if self.precision not in dtype_map:
            raise ValueError(f"Unsupported Geo-DiT inference precision: {precision!r}")
        self.torch_dtype = dtype_map[self.precision]

        self.assets, meta, self._is_base_fallback = load_policy_metadata(
            self.model_path, ref_assets_path=ref_assets_path
        )
        self.action_horizon = int(meta["action_horizon"])
        self.action_dim = int(meta["action_dim"])
        self.action_representation = str(meta["action_representation"])
        self.crop_mode = str(meta["crop_mode"])
        self.source_schema = str(meta["source_schema"])
        self.exec_chunk = int(exec_chunk)
        if not (1 <= self.exec_chunk <= self.action_horizon):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= action_horizon ({self.action_horizon}), "
                f"got {self.exec_chunk}"
            )
        self.num_steps = 10 if num_steps is None else int(num_steps)
        if self.num_steps <= 0:
            raise ValueError(f"Expected positive num_steps, got {self.num_steps}")

        schema_stats = self.assets["normalization"]["schemas"][self.source_schema]
        self.state_stats = schema_stats["state"]
        self.action_stats = schema_stats["action"]
        self._output_transform = QtargetOutputTransform(self.assets)

        self.model = GeoDitPolicy.from_checkpoint(
            self.model_path, device=self.device
        ).eval()
        self.geo_hw = self.model.config.geo_hw
        self.use_robot_frame = bool(
            getattr(self.model.config, "use_robot_frame", False)
        )
        self.use_ee_plucker = bool(getattr(self.model.config, "use_ee_plucker", False))
        self.plucker_frame = str(getattr(self.model.config, "plucker_frame", "base"))
        if self.plucker_frame not in ("base", "ee_local"):
            raise ValueError(
                f"Unsupported GeoDit plucker_frame={self.plucker_frame!r}; "
                "expected 'base' or 'ee_local'"
            )
        self.ext_mode = str(getattr(self.model.config, "ext_mode", "plucker_moge"))
        if self.ext_mode not in ("plucker_moge", "plucker_only", "plucker_rgb"):
            raise ValueError(
                f"Unsupported GeoDit ext_mode={self.ext_mode!r}; "
                "expected 'plucker_moge', 'plucker_only', or 'plucker_rgb'"
            )
        self.state_representation = str(
            getattr(self.model.config, "state_representation", "qpos8")
        )
        if self.state_representation not in ("qpos8", "ee_rot6d_grip", "ee_grav_grip"):
            raise ValueError(
                f"Unsupported GeoDit state_representation={self.state_representation!r}; "
                "expected 'qpos8', 'ee_rot6d_grip', or 'ee_grav_grip'"
            )
        self.use_wrist_edge = (not self.use_ee_plucker) and (
            self.model.config.wri_channels == 5
        )
        self.use_rgb = bool(self.model.config.use_rgb)
        self.rgb_hw = tuple(int(v) for v in self.model.config.rgb_hw)

        self.moge2_model_path = (
            os.environ.get("RLINF_MOGE2_MODEL_PATH") or _DEFAULT_MOGE2_PATH
        )
        self.moge2_input_hw = _parse_hw_env(
            "RLINF_MOGE2_INPUT_HW", _DEFAULT_MOGE2_INPUT_HW
        )
        self.moge2_num_tokens = int(
            os.environ.get("RLINF_MOGE2_NUM_TOKENS", str(_DEFAULT_MOGE2_NUM_TOKENS))
        )
        self.moge2_compile = _env_flag("RLINF_MOGE2_COMPILE", default=True)
        self.moge2_pad_batch = int(os.environ.get("RLINF_MOGE2_PAD_BATCH", "0"))
        self.moge2 = _load_moge2_model(
            self.moge2_model_path,
            self.device,
            num_tokens=self.moge2_num_tokens,
            compile_enabled=self.moge2_compile,
            pad_batch=self.moge2_pad_batch,
        )
        self.brain = BrainBboxClient(
            os.environ.get("RLINF_BRAIN_VLLM_URL", ""),
            model=os.environ.get("RLINF_BRAIN_MODEL", "qwen3-vl-4b"),
            refresh_every=int(os.environ.get("RLINF_BRAIN_REFRESH_EVERY", "0")),
            timeout_s=float(os.environ.get("RLINF_BRAIN_TIMEOUT_S", "15.0")),
        )
        self.diag_flatten_3d = _env_flag("RLINF_GEODIT_DIAG_FLATTEN_3D")
        self.diag_zero_mask = _env_flag("RLINF_GEODIT_DIAG_ZERO_MASK")
        self.diag_zero_rgb = _env_flag("RLINF_GEODIT_DIAG_ZERO_RGB")

    @property
    def metadata(self) -> dict[str, Any]:
        """Return model metadata dict for evaluation JSON reports."""
        return {
            "path": str(self.model_path),
            "model_type": "GeoDitPolicy",
            "crop_mode": self.crop_mode,
            "geo_hw": list(self.geo_hw),
            "use_robot_frame": self.use_robot_frame,
            "use_ee_plucker": self.use_ee_plucker,
            "plucker_frame": self.plucker_frame,
            "ext_mode": self.ext_mode,
            "state_representation": self.state_representation,
            "use_wrist_edge": self.use_wrist_edge,
            "use_rgb": self.use_rgb,
            "rgb_hw": list(self.rgb_hw),
            "action_representation": self.action_representation,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "source_schema": self.source_schema,
            "num_steps": self.num_steps,
            "precision": self.precision,
            "moge2_model_path": str(self.moge2_model_path),
            "moge2_input_hw": list(self.moge2_input_hw),
            "moge2_num_tokens": self.moge2_num_tokens,
            "moge2_compile": self.moge2_compile,
            "moge2_pad_batch": self.moge2_pad_batch,
            "brain_vllm_url": self.brain.url or None,
            "brain_model": self.brain.model,
            "brain_refresh_every": self.brain.refresh_every,
            "diag_flatten_3d": self.diag_flatten_3d,
            "diag_zero_mask": self.diag_zero_mask,
            "diag_zero_rgb": self.diag_zero_rgb,
        }

    def _encode_moge2_base(self, rgb_list: list[np.ndarray]) -> tuple[Any, Any]:
        from rlinf.models.embodiment.geo_dit import compute_rel_depth_and_normal

        tensor = _resize_rgb_batch(rgb_list, self.moge2_input_hw, self.device)
        out = self.moge2.infer(
            tensor,
            num_tokens=self.moge2_num_tokens,
            use_fp16=(self.device.type == "cuda"),
        )
        return compute_rel_depth_and_normal(
            out["depth"].unsqueeze(1),
            out["normal"],
            out["mask"].unsqueeze(1),
            self.geo_hw,
        )

    def _predict_normalized_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        eval_seed: int = 0,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        import torch

        from rlinf.models.embodiment.geo_dit import (
            build_ext_target_channels,
            compute_lighting_invariant_edge,
            transform_ext_geo_to_robot_frame,
        )

        ext_rgbs = [
            np.asarray(obs["raw_images"]["base_0_rgb"], dtype=np.uint8)
            for obs in raw_obs_list
        ]
        wri_rgbs = [
            np.asarray(
                obs["raw_images"].get(
                    "left_wrist_0_rgb", np.zeros((*self.geo_hw, 3), dtype=np.uint8)
                ),
                dtype=np.uint8,
            )
            for obs in raw_obs_list
        ]
        bboxes = self.brain.resolve_batch(
            ext_rgbs,
            [str(obs["prompt"]) for obs in raw_obs_list],
            case_ids,
            generations,
        )
        need_ext_moge = (not self.use_ee_plucker) or (self.ext_mode == "plucker_moge")
        ext_norm: Any = None
        ext_depth: Any = None
        if need_ext_moge:
            ext_norm, ext_depth = self._encode_moge2_base(ext_rgbs)
        wri_norm, wri_depth = self._encode_moge2_base(wri_rgbs)
        if self.use_ee_plucker:
            from rlinf.models.embodiment.geo_dit import (
                build_ext_plucker_channels,
                compose_cam2ee_cv,
                transform_ext_geo_to_ee_plucker,
                transform_wri_geo_to_ee_plucker,
            )

            ext_items, wri_items = [], []
            for i, (obs, bbox) in enumerate(zip(raw_obs_list, bboxes, strict=True)):
                ext_cam = _require_camera_info(
                    obs, "base_0_rgb", case_ids[i], "use_ee_plucker=True"
                )
                wri_cam = _require_camera_info(
                    obs, "left_wrist_0_rgb", case_ids[i], "use_ee_plucker=True"
                )
                ee_pose = _require_ee_pose_base(obs, case_ids[i], "use_ee_plucker=True")
                if self.plucker_frame == "ee_local":
                    ext_cam_mat = compose_cam2ee_cv(
                        ext_cam["cam2base_cv"], ee_pose["pos"], ee_pose["rot"]
                    )
                    wri_cam_mat = compose_cam2ee_cv(
                        wri_cam["cam2base_cv"], ee_pose["pos"], ee_pose["rot"]
                    )
                    ee_origin = np.zeros(3, dtype=np.float64)
                else:
                    ext_cam_mat = ext_cam["cam2base_cv"]
                    wri_cam_mat = wri_cam["cam2base_cv"]
                    ee_origin = ee_pose["pos"]
                if self.ext_mode == "plucker_moge":
                    ext_items.append(
                        transform_ext_geo_to_ee_plucker(
                            ext_norm[i],
                            ext_depth[i],
                            bbox,
                            cam2base_cv=ext_cam_mat,
                            intrinsics=ext_cam["intrinsics"],
                            calib_size=ext_cam["image_size"],
                            ee_pos_base=ee_origin,
                            augment=False,
                        )
                    )
                else:
                    ext_items.append(
                        build_ext_plucker_channels(
                            bbox,
                            self.geo_hw,
                            cam2base_cv=ext_cam_mat,
                            intrinsics=ext_cam["intrinsics"],
                            calib_size=ext_cam["image_size"],
                            ee_pos_base=ee_origin,
                            ext_rgb=(
                                ext_rgbs[i] if self.ext_mode == "plucker_rgb" else None
                            ),
                            augment=False,
                            device=self.device,
                        )
                    )
                wri_items.append(
                    transform_wri_geo_to_ee_plucker(
                        wri_norm[i],
                        wri_depth[i],
                        cam2base_cv=wri_cam_mat,
                        intrinsics=wri_cam["intrinsics"],
                        calib_size=wri_cam["image_size"],
                        ee_pos_base=ee_origin,
                    )
                )
            ext_geo = torch.stack(ext_items, dim=0)
            wri_geo = torch.stack(wri_items, dim=0)
        elif self.use_robot_frame:
            ext_items = []
            for i, (obs, bbox) in enumerate(zip(raw_obs_list, bboxes, strict=True)):
                cam_info = _require_camera_info(
                    obs, "base_0_rgb", case_ids[i], "use_robot_frame=True"
                )
                ext_items.append(
                    transform_ext_geo_to_robot_frame(
                        ext_norm[i],
                        ext_depth[i],
                        bbox,
                        cam2base_cv=cam_info["cam2base_cv"],
                        intrinsics=cam_info["intrinsics"],
                        calib_size=cam_info["image_size"],
                        augment=False,
                    )
                )
            ext_geo = torch.stack(ext_items, dim=0)
            wri_geo = torch.cat((wri_norm, wri_depth), dim=1)
        else:
            ext_geo = torch.stack(
                [
                    build_ext_target_channels(
                        ext_norm[i], ext_depth[i], bbox, augment=False
                    )
                    for i, bbox in enumerate(bboxes)
                ],
                dim=0,
            )
            wri_geo = torch.cat((wri_norm, wri_depth), dim=1)
        if self.use_wrist_edge:
            edges = torch.stack(
                [
                    compute_lighting_invariant_edge(rgb, self.geo_hw).to(self.device)
                    for rgb in wri_rgbs
                ],
                dim=0,
            )
            wri_geo = torch.cat((wri_geo, edges), dim=1)
        ext_geo, wri_geo = apply_geo_diagnostics(
            ext_geo,
            wri_geo,
            flatten_3d=self.diag_flatten_3d,
            zero_mask=self.diag_zero_mask,
        )

        ext_rgb_t = (
            _resize_rgb_batch(ext_rgbs, self.rgb_hw, self.device)
            if (self.use_rgb and not self.diag_zero_rgb)
            else None
        )
        wri_rgb_t = (
            _resize_rgb_batch(wri_rgbs, self.rgb_hw, self.device)
            if (self.use_rgb and not self.diag_zero_rgb)
            else None
        )

        norm_qpos_states, model_states, state_masks = [], [], []
        build_ee_state = None
        ee_rot_mask_len = 0
        if self.state_representation == "ee_rot6d_grip":
            from rlinf.models.embodiment.geo_dit import build_ee_rot6d_grip_state

            build_ee_state = build_ee_rot6d_grip_state
            ee_rot_mask_len = 6
        elif self.state_representation == "ee_grav_grip":
            from rlinf.models.embodiment.geo_dit import build_ee_grav_grip_state

            build_ee_state = build_ee_grav_grip_state
            ee_rot_mask_len = 3
        for i, obs in enumerate(raw_obs_list):
            state = np.asarray(obs["state"], dtype=np.float32)
            raw_mask = np.asarray(obs["state_mask"], dtype=bool)
            norm_qpos = np.where(
                raw_mask, normalize(state, self.state_stats), 0.0
            ).astype(np.float32)
            norm_qpos_states.append(norm_qpos)
            if build_ee_state is not None:
                ee_pose = _require_ee_pose_base(
                    obs,
                    case_ids[i],
                    f"state_representation={self.state_representation!r}",
                )
                grip_valid = bool(raw_mask[7])
                grip_norm = float(norm_qpos[7]) if grip_valid else 0.0
                model_states.append(
                    np.asarray(
                        build_ee_state(ee_pose["rot"], grip_norm), dtype=np.float32
                    )
                )
                state_masks.append(
                    np.array([True] * ee_rot_mask_len + [grip_valid], dtype=bool)
                )
            else:
                model_states.append(norm_qpos)
                state_masks.append(raw_mask)

        noise = sample_batch_noise(
            case_ids,
            generations,
            eval_seed=eval_seed,
            action_horizon=int(self.model.config.action_horizon),
            model_action_dim=int(self.model.config.action_dim),
            device=self.device,
        )
        use_amp = self.device.type == "cuda" and self.torch_dtype != torch.float32
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type, dtype=self.torch_dtype, enabled=use_amp
            ),
        ):
            raw_actions = self.model.sample_actions(
                ext_geo,
                wri_geo,
                torch.as_tensor(np.stack(model_states), device=self.device),
                torch.as_tensor(np.stack(state_masks), device=self.device),
                ext_rgb=ext_rgb_t,
                wri_rgb=wri_rgb_t,
                num_steps=self.num_steps,
                noise=noise,
            )
        norm_actions = (
            raw_actions[:, : self.action_horizon, : self.action_dim]
            .detach()
            .cpu()
            .float()
            .numpy()
            .astype(np.float32)
        )
        return norm_actions, norm_qpos_states

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        eval_seed: int = 0,
    ) -> np.ndarray:
        """Predict unnormalized physical action chunks ``(B, H, action_dim)``."""
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        norm_actions, _ = self._predict_normalized_batch(
            raw_obs_list, case_ids, generations, eval_seed=eval_seed
        )
        return unnormalize(norm_actions, self.action_stats).astype(np.float32)

    def predict_base_delta_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        eval_seed: int = 0,
    ) -> np.ndarray:
        """Predict base-frame physical actions via ``QtargetOutputTransform``."""
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        norm_actions, norm_states = self._predict_normalized_batch(
            raw_obs_list, case_ids, generations, eval_seed=eval_seed
        )
        decoded = [
            self._output_transform(
                {"actions": act, "state": st, "source_schema": self.source_schema}
            )["actions"]
            for act, st in zip(norm_actions, norm_states, strict=True)
        ]
        return np.stack(decoded, axis=0).astype(np.float32)
