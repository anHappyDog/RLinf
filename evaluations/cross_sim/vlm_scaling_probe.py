# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5/3.8 VLM scaling & multi-view grounding probe on the 70-scene pack."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROTOCOLS: tuple[str, ...] = ("ext_only", "wrist_closeup", "dual_view")
DEFAULT_PROBE_PACK = Path(
    "/mnt/public/daibo/pickup/evaluations/exp3_3d_expert_probe_20261215/probe_pack"
)
DEFAULT_PANEL_JSONS: tuple[Path, ...] = (
    Path("/mnt/public/daibo/pickup/eval_panels/cross_sim_libero_pick100.json"),
    Path("/mnt/public/daibo/pickup/eval_panels/cross_sim_maniskill3_pick120.json"),
)
DEFAULT_VLLM_BIN = "/opt/venv/docs/bin/vllm"

_NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_BOX_RE = re.compile(
    rf"\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]"
)
_GRASP_PT_RE = re.compile(
    rf'"(?:grasp_point|point_2d|point|center)"\s*:\s*\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]'
)
_VISIBLE_FALSE_RE = re.compile(r'"visible"\s*:\s*false\b', flags=re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)
_VLLM_LOAD_RE = re.compile(r"Model loading took\s+([0-9.]+)\s*GiB", flags=re.IGNORECASE)
_BOX_KEYS = ("bbox_2d", "bbox", "box_2d", "box")
_POINT_KEYS = ("grasp_point", "point_2d", "point", "center")


@dataclass(frozen=True)
class ParsedGrounding:
    """Normalized grounding prediction extracted from a VLM response."""

    valid: bool
    visible: bool
    abstained: bool
    bbox: tuple[float, float, float, float] | None
    grasp_point: tuple[float, float] | None
    point: tuple[float, float] | None


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _clamp01(val: float) -> float:
    return min(1.0, max(0.0, val))


def _normalize_box(
    coords: list[Any] | tuple[Any, ...],
    image_hw: tuple[int, int] | None = None,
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
    x1, y1 = _clamp01(x1), _clamp01(y1)
    x2, y2 = _clamp01(x2), _clamp01(y2)
    return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None


def _normalize_point(
    coords: list[Any] | tuple[Any, ...],
    image_hw: tuple[int, int] | None = None,
) -> tuple[float, float] | None:
    if len(coords) != 2 or any(isinstance(v, bool) for v in coords):
        return None
    try:
        u, v = float(coords[0]), float(coords[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(u) and math.isfinite(v)) or min(u, v) < 0.0:
        return None
    max_v = max(u, v)
    if max_v > 1000.0:
        if image_hw is None or image_hw[0] <= 0 or image_hw[1] <= 0:
            return None
        h, w = float(image_hw[0]), float(image_hw[1])
        u, v = u / w, v / h
    elif max_v > 1.0:
        u, v = u / 1000.0, v / 1000.0
    return (_clamp01(u), _clamp01(v))


def _coerce_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return None


def _find_key(obj: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(obj, dict):
        for key in keys:
            if key in obj:
                return obj[key]
        for val in obj.values():
            if (found := _find_key(val, keys)) is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            if (found := _find_key(item, keys)) is not None:
                return found
    return None


def _box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def parse_grounding_response(
    text: str,
    *,
    image_hw: tuple[int, int] | None = None,
    allow_abstain: bool = False,
) -> ParsedGrounding:
    """Parse VLM grounding JSON/text into normalized ``[0, 1]`` bbox and point."""
    invalid = ParsedGrounding(False, False, False, None, None, None)
    if not isinstance(text, str) or not text.strip():
        return invalid
    cleaned = _THINK_RE.sub("", text).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()

    candidates = [cleaned, *re.findall(r"\{[^{}]*\}", cleaned)]
    for block in candidates:
        try:
            obj = json.loads(block)
        except Exception:
            continue
        if isinstance(obj, list) and len(obj) == 4:
            box = _normalize_box(obj, image_hw=image_hw)
            if box is not None:
                return ParsedGrounding(True, True, False, box, None, _box_center(box))
            continue
        if not isinstance(obj, (dict, list)):
            continue

        vis_raw = _find_key(obj, ("visible",))
        vis = _coerce_bool(vis_raw)
        abstain_raw = _coerce_bool(_find_key(obj, ("abstain",)))
        if allow_abstain and (vis is False or abstain_raw is True):
            return ParsedGrounding(True, False, True, None, None, None)

        raw_box = _find_key(obj, _BOX_KEYS)
        raw_pt = _find_key(obj, _POINT_KEYS)
        box = (
            _normalize_box(raw_box, image_hw=image_hw)
            if isinstance(raw_box, (list, tuple))
            else None
        )
        grasp_pt = (
            _normalize_point(raw_pt, image_hw=image_hw)
            if isinstance(raw_pt, (list, tuple))
            else None
        )
        if box is not None or grasp_pt is not None:
            point = grasp_pt if grasp_pt is not None else _box_center(box)  # type: ignore[arg-type]
            return ParsedGrounding(True, True, False, box, grasp_pt, point)

    if allow_abstain and _VISIBLE_FALSE_RE.search(cleaned):
        return ParsedGrounding(True, False, True, None, None, None)

    match = _BOX_RE.search(cleaned)
    pt_match = _GRASP_PT_RE.search(cleaned)
    box = (
        _normalize_box(list(match.groups()), image_hw=image_hw)
        if match is not None
        else None
    )
    grasp_pt = (
        _normalize_point(list(pt_match.groups()), image_hw=image_hw)
        if pt_match is not None
        else None
    )
    if box is not None or grasp_pt is not None:
        point = grasp_pt if grasp_pt is not None else _box_center(box)  # type: ignore[arg-type]
        return ParsedGrounding(True, True, False, box, grasp_pt, point)
    return invalid


def box_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two normalized ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-12 else 0.0


def score_prediction_against_mask(
    mask: np.ndarray,
    parsed: ParsedGrounding,
) -> dict[str, Any]:
    """Score a normalized grounding prediction against a ``(H, W)`` GT bool mask."""
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got {mask_bool.shape}")
    h, w = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)
    gt_pixels = int(ys.size)

    gt_bbox: tuple[float, float, float, float] | None = None
    gt_centroid: tuple[float, float] | None = None
    if gt_pixels > 0:
        gt_bbox = (
            float(xs.min()) / w,
            float(ys.min()) / h,
            float(xs.max() + 1) / w,
            float(ys.max() + 1) / h,
        )
        gt_centroid = (
            float(xs.mean() + 0.5) / w,
            float(ys.mean() + 0.5) / h,
        )

    def _on_mask(pt: tuple[float, float] | None) -> bool:
        if pt is None or gt_pixels == 0 or parsed.abstained:
            return False
        px = min(w - 1, max(0, int(math.floor(pt[0] * w))))
        py = min(h - 1, max(0, int(math.floor(pt[1] * h))))
        return bool(mask_bool[py, px])

    center_hit = _on_mask(parsed.point)
    bbox_center_hit = _on_mask(
        _box_center(parsed.bbox) if parsed.bbox is not None else None
    )
    contains_centroid = False
    iou = 0.0
    if (
        parsed.bbox is not None
        and not parsed.abstained
        and gt_bbox is not None
        and gt_centroid is not None
    ):
        x1, y1, x2, y2 = parsed.bbox
        cx, cy = gt_centroid
        contains_centroid = bool(x1 <= cx <= x2 and y1 <= cy <= y2)
        iou = box_iou_xyxy(parsed.bbox, gt_bbox)

    center_err_px: float | None = None
    if parsed.point is not None and not parsed.abstained and gt_centroid is not None:
        du = (parsed.point[0] - gt_centroid[0]) * w
        dv = (parsed.point[1] - gt_centroid[1]) * h
        center_err_px = float(math.hypot(du, dv))

    return {
        "valid_parse": bool(parsed.valid),
        "abstained": bool(parsed.abstained),
        "has_explicit_grasp_point": bool(parsed.grasp_point is not None),
        "center_on_target_mask": bool(center_hit),
        "bbox_center_on_target_mask": bool(bbox_center_hit),
        "box_contains_target_centroid": bool(contains_centroid),
        "box_iou_with_gt_bbox": float(iou),
        "center_err_px": center_err_px,
        "gt_mask_pixels": gt_pixels,
        "gt_bbox": list(gt_bbox) if gt_bbox is not None else None,
        "gt_centroid": list(gt_centroid) if gt_centroid is not None else None,
        "pred_bbox": list(parsed.bbox) if parsed.bbox is not None else None,
        "pred_grasp_point": (
            list(parsed.grasp_point) if parsed.grasp_point is not None else None
        ),
        "pred_point": list(parsed.point) if parsed.point is not None else None,
    }


def _encode_jpeg_data_url(rgb_hwc: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb_hwc, dtype=np.uint8)).save(
        buf, format="JPEG", quality=quality
    )
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_protocol_request(
    protocol: str,
    rgb_views: np.ndarray,
    prompt: str,
    model_name: str,
    *,
    target_role: str = "target",
) -> tuple[dict[str, Any], int, bool]:
    """Build vLLM chat payload, target view index, and allow_abstain flag."""
    if target_role == "target":
        subject = "target object"
    elif target_role == "dest":
        subject = (
            "destination (placement receptacle, base object, or goal region where "
            "the item should be placed, stacked, or pushed — NOT the object being "
            "picked up or moved)"
        )
    else:
        raise ValueError(
            f"Unknown target_role {target_role!r}; expected 'target' or 'dest'"
        )

    if protocol == "ext_only":
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_jpeg_data_url(rgb_views[0])},
            },
            {
                "type": "text",
                "text": (
                    f'Locate the {subject} for: "{prompt}". '
                    'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]} in 0-1000.'
                ),
            },
        ]
        max_tokens, view_idx, allow_abstain = 64, 0, False
    elif protocol == "wrist_closeup":
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_jpeg_data_url(rgb_views[1])},
            },
            {
                "type": "text",
                "text": (
                    "Close-up wrist camera view. "
                    f'Locate the {subject} for: "{prompt}". '
                    "If visible, output ONLY JSON: "
                    '{"visible": true, "bbox_2d": [x1, y1, x2, y2], "grasp_point": [x, y]} '
                    "in 0-1000. If not visible or occluded, output ONLY JSON: "
                    '{"visible": false, "bbox_2d": null, "grasp_point": null}.'
                ),
            },
        ]
        max_tokens, view_idx, allow_abstain = 128, 1, True
    elif protocol == "dual_view":
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_jpeg_data_url(rgb_views[0])},
            },
            {
                "type": "image_url",
                "image_url": {"url": _encode_jpeg_data_url(rgb_views[1])},
            },
            {
                "type": "text",
                "text": (
                    "Image 1: external camera. Image 2: close-up wrist camera. "
                    f'Locate the {subject} in Image 2 for: "{prompt}". '
                    "No explanation. Output ONLY JSON for Image 2: "
                    '{"visible": true, "bbox_2d": [x1, y1, x2, y2], "grasp_point": [x, y]} '
                    'in 0-1000, or {"visible": false, "bbox_2d": null, "grasp_point": null} '
                    "if not visible in Image 2."
                ),
            },
        ]
        max_tokens, view_idx, allow_abstain = 128, 1, True
    else:
        raise ValueError(f"Unknown protocol {protocol!r}; expected one of {PROTOCOLS}")

    messages: list[dict[str, Any]] = []
    if protocol == "dual_view":
        messages.append(
            {
                "role": "system",
                "content": "Output ONLY valid JSON with no explanation or analysis.",
            }
        )
    messages.append({"role": "user", "content": content})
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    return payload, view_idx, allow_abstain


def _chat_completions_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return cleaned + (
        "/chat/completions" if cleaned.endswith("/v1") else "/v1/chat/completions"
    )


def _models_url(url: str) -> str:
    chat = _chat_completions_url(url)
    return chat.rsplit("/chat/completions", 1)[0] + "/models"


def load_prompt_map(panel_paths: list[Path]) -> dict[str, str]:
    """Load ``case_id -> prompt`` from one or more cross-sim panel JSON files."""
    mapping: dict[str, str] = {}
    for path in panel_paths:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for case in data.get("cases", []):
            cid = case.get("case_id")
            prompt = case.get("prompt")
            if cid and prompt:
                mapping[str(cid)] = str(prompt)
    return mapping


def query_gpu_mem_gb(gpu_index: int | None) -> float | None:
    """Return current GPU memory used in GiB via ``nvidia-smi``, or ``None``."""
    if gpu_index is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={int(gpu_index)}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        ).strip()
        return round(float(out.splitlines()[0].strip()) / 1024.0, 3)
    except Exception:
        return None


def compute_model_weights_gb(model_path: Path | None) -> float | None:
    """Compute exact total ``.safetensors`` weight size in GiB for ``model_path``."""
    if model_path is None or not model_path.is_dir():
        return None
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        return None
    total_bytes = sum(p.stat().st_size for p in shards)
    return round(total_bytes / (1024.0**3), 3)


def parse_vllm_loaded_gib(log_path: Path | None) -> float | None:
    """Extract ``Model loading took X GiB`` from a vLLM server log if present."""
    if log_path is None or not log_path.is_file():
        return None
    matches = _VLLM_LOAD_RE.findall(
        log_path.read_text(encoding="utf-8", errors="ignore")
    )
    return round(float(matches[-1]), 3) if matches else None


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-scene grounding metrics into summary statistics."""
    n = len(records)
    if n == 0:
        return {"n_scenes": 0}
    valid = [bool(r["valid_parse"]) for r in records]
    abstained = [bool(r["abstained"]) for r in records]
    answered = [r for r in records if r["valid_parse"] and not r["abstained"]]
    center_hits = [bool(r["center_on_target_mask"]) for r in records]
    bbox_center_hits = [bool(r["bbox_center_on_target_mask"]) for r in records]
    centroid_hits = [bool(r["box_contains_target_centroid"]) for r in records]
    ious = [float(r["box_iou_with_gt_bbox"]) for r in records]
    latencies = [float(r["latency_ms"]) for r in records]
    errs = [
        float(r["center_err_px"]) for r in records if r.get("center_err_px") is not None
    ]
    transport_errors = sum(bool(r.get("error")) for r in records)

    return {
        "n_scenes": n,
        "error_count": transport_errors,
        "error_rate": round(transport_errors / n, 4),
        "valid_parse_rate": round(sum(valid) / n, 4),
        "abstain_rate": round(sum(abstained) / n, 4),
        "explicit_grasp_point_rate": round(
            sum(bool(r["has_explicit_grasp_point"]) for r in records) / n, 4
        ),
        "center_on_target_mask_rate": round(sum(center_hits) / n, 4),
        "center_on_target_mask_rate_answered": (
            round(
                sum(bool(r["center_on_target_mask"]) for r in answered) / len(answered),
                4,
            )
            if answered
            else None
        ),
        "bbox_center_on_target_mask_rate": round(sum(bbox_center_hits) / n, 4),
        "box_contains_target_centroid_rate": round(sum(centroid_hits) / n, 4),
        "box_iou_with_gt_bbox": round(float(np.mean(ious)), 4),
        "center_err_px_median": round(float(np.median(errs)), 2) if errs else None,
        "latency_ms_mean": round(float(np.mean(latencies)), 2),
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
    }


def _post_chat(
    opener: urllib.request.OpenerDirector,
    chat_url: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[str, float, str | None]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        if content is None:
            content = ""
        elif isinstance(content, list):
            content = "\n".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict)
            )
        return str(content), dt_ms, None
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return "", dt_ms, str(exc)


def run_probe(
    *,
    probe_pack: Path,
    panel_jsons: list[Path],
    model_name: str,
    vllm_url: str,
    out_json: Path,
    protocols: tuple[str, ...] = PROTOCOLS,
    gpu_index: int | None = None,
    model_path: Path | None = None,
    vllm_log: Path | None = None,
    concurrency: int = 1,
    timeout_s: float = 30.0,
    warmup: int = 2,
    limit: int = 0,
    gpu_memory_utilization: float | None = None,
) -> dict[str, Any]:
    """Run all grounding protocols over ``probe_pack`` against a live vLLM endpoint."""
    index = json.loads((probe_pack / "index.json").read_text(encoding="utf-8"))
    prompt_map = load_prompt_map(panel_jsons)
    scenes = list(index["scenes"])
    if limit > 0:
        scenes = scenes[:limit]

    loaded_scenes: list[dict[str, Any]] = []
    for entry in scenes:
        npz_path = probe_pack / entry["npz_file"]
        with np.load(npz_path, allow_pickle=True) as data:
            rgb = np.asarray(data["rgb"], dtype=np.uint8)
            target_mask = np.asarray(data["target_mask"], dtype=bool)
            npz_prompt = str(data["prompt"].item()) if "prompt" in data else None
        prompt = (
            entry.get("prompt") or npz_prompt or prompt_map.get(str(entry["case_id"]))
        )
        if not prompt:
            raise KeyError(
                f"Missing prompt for scene {entry['case_id']!r}; pass --panel-json."
            )
        loaded_scenes.append(
            {
                "condition": str(entry["condition"]),
                "case_id": str(entry["case_id"]),
                "target_object": str(entry.get("target_object", "")),
                "prompt": str(prompt),
                "rgb": rgb,
                "target_mask": target_mask,
            }
        )

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    chat_url = _chat_completions_url(vllm_url)

    peak_mem_gb = query_gpu_mem_gb(gpu_index)

    def _sample_mem() -> None:
        nonlocal peak_mem_gb
        cur = query_gpu_mem_gb(gpu_index)
        if cur is not None:
            peak_mem_gb = cur if peak_mem_gb is None else max(peak_mem_gb, cur)

    if warmup > 0 and loaded_scenes:
        for wi in range(min(warmup, len(protocols))):
            payload, _, _ = build_protocol_request(
                protocols[wi],
                loaded_scenes[0]["rgb"],
                loaded_scenes[0]["prompt"],
                model_name,
            )
            _post_chat(opener, chat_url, payload, timeout_s)
        _sample_mem()

    results_by_protocol: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()

    for proto in protocols:

        def _eval_scene(scene: dict[str, Any]) -> dict[str, Any]:
            payload, view_idx, allow_abstain = build_protocol_request(
                proto, scene["rgb"], scene["prompt"], model_name
            )
            raw_text, latency_ms, err = _post_chat(opener, chat_url, payload, timeout_s)
            mask = scene["target_mask"][view_idx]
            parsed = parse_grounding_response(
                raw_text,
                image_hw=mask.shape,
                allow_abstain=allow_abstain,
            )
            scored = score_prediction_against_mask(mask, parsed)
            return {
                "condition": scene["condition"],
                "case_id": scene["case_id"],
                "target_object": scene["target_object"],
                "prompt": scene["prompt"],
                "view_idx": view_idx,
                "latency_ms": round(latency_ms, 2),
                "raw_response": raw_text,
                "error": err,
                **scored,
            }

        if concurrency <= 1:
            records = []
            for idx_s, scene in enumerate(loaded_scenes):
                records.append(_eval_scene(scene))
                if idx_s % 20 == 19:
                    _sample_mem()
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                records = list(pool.map(_eval_scene, loaded_scenes))
            _sample_mem()

        by_cond: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_cond.setdefault(rec["condition"], []).append(rec)

        overall_agg = aggregate_records(records)
        if overall_agg.get("error_count", 0) > 0:
            print(
                f"[vlm_scaling_probe] WARNING {model_name}/{proto}: "
                f"{overall_agg['error_count']}/{len(records)} transport errors",
                flush=True,
            )
        results_by_protocol[proto] = {
            "overall": overall_agg,
            "by_condition": {
                cond: aggregate_records(recs) for cond, recs in by_cond.items()
            },
            "records": records,
        }

    _sample_mem()
    wall_s = round(time.perf_counter() - t_all, 2)
    weights_gb = parse_vllm_loaded_gib(vllm_log) or compute_model_weights_gb(model_path)

    payload_out: dict[str, Any] = {
        "schema_version": 1,
        "model_name": model_name,
        "model_path": str(model_path) if model_path is not None else None,
        "vllm_url": vllm_url,
        "probe_pack": str(probe_pack),
        "num_scenes": len(loaded_scenes),
        "concurrency": int(concurrency),
        "gpu_index": gpu_index,
        "gpu_memory_utilization": gpu_memory_utilization,
        "model_weights_gb": weights_gb,
        "peak_gpu_mem_gb": peak_mem_gb,
        "wall_time_s": wall_s,
        "protocols": results_by_protocol,
    }
    _save_json(out_json, payload_out)
    return payload_out


def _wait_for_vllm(
    vllm_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float,
) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    models_endpoint = _models_url(vllm_url)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM process exited prematurely with code {proc.returncode}"
            )
        try:
            with opener.open(models_endpoint, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s")


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait(timeout=10.0)


def serve_and_run(args: argparse.Namespace) -> dict[str, Any]:
    """Launch a transient BF16 vLLM server, run the probe, and always clean up."""
    model_path = Path(args.model_path).expanduser().resolve()
    out_json = Path(args.out_json).expanduser().resolve()
    vllm_log = (
        Path(args.vllm_log).expanduser().resolve()
        if args.vllm_log
        else out_json.with_suffix(".vllm.log")
    )
    vllm_log.parent.mkdir(parents=True, exist_ok=True)
    vllm_url = f"http://127.0.0.1:{int(args.port)}/v1"

    cmd = [
        str(args.vllm_bin),
        "serve",
        str(model_path),
        "--served-model-name",
        str(args.model_name),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(args.port)),
        "--dtype",
        str(args.dtype),
        "--max-model-len",
        str(int(args.max_model_len)),
        "--gpu-memory-utilization",
        str(float(args.gpu_memory_utilization)),
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
        "--limit-mm-per-prompt",
        json.dumps({"image": 2}),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu_index))

    with vllm_log.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_for_vllm(vllm_url, proc, timeout_s=float(args.startup_timeout_s))
            return run_probe(
                probe_pack=Path(args.probe_pack),
                panel_jsons=[Path(p) for p in args.panel_json],
                model_name=str(args.model_name),
                vllm_url=vllm_url,
                out_json=out_json,
                protocols=tuple(args.protocols),
                gpu_index=int(args.gpu_index),
                model_path=model_path,
                vllm_log=vllm_log,
                concurrency=int(args.concurrency),
                timeout_s=float(args.timeout_s),
                warmup=int(args.warmup),
                limit=int(args.limit),
                gpu_memory_utilization=float(args.gpu_memory_utilization),
            )
        finally:
            _terminate_process_group(proc)


def format_summary_markdown(results: list[dict[str, Any]]) -> str:
    """Render a concise Markdown scaling & multi-view comparison table."""
    n_scenes_hdr = results[0].get("num_scenes", 0) if results else 0
    lines = [
        "# Experiment 3: Qwen3.5 Series Scaling & Multi-View Grounding Ablation",
        "",
        f"## Overall Scaling Table ({n_scenes_hdr} Scenes)",
        "",
        "| Model | Protocol | Parse% | Err% | Abstain% | MaskHit% | AnsHit% | BoxCtr% | Centroid% | IoU | p50 ms | p95 ms | Weights GiB | Peak HBM GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        model = res["model_name"]
        w_gb = (
            f"{res['model_weights_gb']:.2f}"
            if res.get("model_weights_gb") is not None
            else "-"
        )
        hbm_gb = (
            f"{res['peak_gpu_mem_gb']:.2f}"
            if res.get("peak_gpu_mem_gb") is not None
            else "-"
        )
        for proto in PROTOCOLS:
            pdata = res.get("protocols", {}).get(proto)
            if not pdata:
                continue
            ov = pdata["overall"]
            ans_hit = (
                f"{ov['center_on_target_mask_rate_answered'] * 100:.1f}"
                if ov.get("center_on_target_mask_rate_answered") is not None
                else "-"
            )
            err_pct = ov.get("error_rate", 0.0) * 100.0
            lines.append(
                f"| {model} | `{proto}` | "
                f"{ov['valid_parse_rate'] * 100:.1f} | "
                f"{err_pct:.1f} | "
                f"{ov['abstain_rate'] * 100:.1f} | "
                f"{ov['center_on_target_mask_rate'] * 100:.1f} | "
                f"{ans_hit} | "
                f"{ov['bbox_center_on_target_mask_rate'] * 100:.1f} | "
                f"{ov['box_contains_target_centroid_rate'] * 100:.1f} | "
                f"{ov['box_iou_with_gt_bbox']:.3f} | "
                f"{ov['latency_ms_p50']:.1f} | "
                f"{ov['latency_ms_p95']:.1f} | "
                f"{w_gb} | {hbm_gb} |"
            )

    conds: list[str] = []
    for res in results:
        for pdata in res.get("protocols", {}).values():
            for cond in pdata.get("by_condition", {}):
                if cond not in conds:
                    conds.append(cond)

    if conds:
        lines.extend(
            [
                "",
                "## Per-Condition Center-on-Target-Mask Rate (%)",
                "",
                "| Model | Protocol | " + " | ".join(conds) + " |",
                "|---|---|" + "|".join(["---:"] * len(conds)) + "|",
            ]
        )
        for res in results:
            model = res["model_name"]
            for proto in PROTOCOLS:
                pdata = res.get("protocols", {}).get(proto)
                if not pdata:
                    continue
                bc = pdata.get("by_condition", {})
                vals = [
                    f"{bc[c]['center_on_target_mask_rate'] * 100:.0f}"
                    if c in bc
                    else "-"
                    for c in conds
                ]
                lines.append(f"| {model} | `{proto}` | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def summarize_command(args: argparse.Namespace) -> None:
    """Combine multiple per-model result JSONs into a summary JSON and Markdown."""
    loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    md = format_summary_markdown(loaded)
    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        compact = [
            {
                "model_name": r["model_name"],
                "num_scenes": r["num_scenes"],
                "model_weights_gb": r.get("model_weights_gb"),
                "peak_gpu_mem_gb": r.get("peak_gpu_mem_gb"),
                "gpu_memory_utilization": r.get("gpu_memory_utilization"),
                "wall_time_s": r.get("wall_time_s"),
                "protocols": {
                    proto: {
                        "overall": pdata["overall"],
                        "by_condition": pdata["by_condition"],
                    }
                    for proto, pdata in r.get("protocols", {}).items()
                },
            }
            for r in loaded
        ]
        _save_json(Path(args.out_json), {"schema_version": 1, "models": compact})
    print(md)


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--probe-pack", type=str, default=str(DEFAULT_PROBE_PACK))
    parser.add_argument(
        "--panel-json",
        action="append",
        default=None,
        help="Panel JSON providing case_id->prompt (repeatable).",
    )
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument(
        "--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS)
    )
    parser.add_argument("--gpu-index", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser with ``run``, ``serve-and-run``, and ``summarize``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Evaluate an already-running vLLM server.")
    _add_common_run_args(p_run)
    p_run.add_argument("--vllm-url", type=str, required=True)
    p_run.add_argument("--vllm-log", type=str, default=None)
    p_run.add_argument("--gpu-memory-utilization", type=float, default=None)

    p_srv = sub.add_parser(
        "serve-and-run",
        help="Start transient vLLM BF16 server, evaluate all protocols, and clean up.",
    )
    _add_common_run_args(p_srv)
    p_srv.add_argument("--vllm-bin", type=str, default=DEFAULT_VLLM_BIN)
    p_srv.add_argument("--port", type=int, required=True)
    p_srv.add_argument("--dtype", type=str, default="bfloat16")
    p_srv.add_argument("--max-model-len", type=int, default=4096)
    p_srv.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    p_srv.add_argument("--startup-timeout-s", type=float, default=300.0)
    p_srv.add_argument("--vllm-log", type=str, default=None)

    p_sum = sub.add_parser("summarize", help="Summarize multiple result JSON files.")
    p_sum.add_argument("--inputs", nargs="+", required=True)
    p_sum.add_argument("--out-md", type=str, default=None)
    p_sum.add_argument("--out-json", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    if args.command in ("run", "serve-and-run") and not args.panel_json:
        args.panel_json = [str(p) for p in DEFAULT_PANEL_JSONS]
    if args.command == "run":
        res = run_probe(
            probe_pack=Path(args.probe_pack),
            panel_jsons=[Path(p) for p in args.panel_json],
            model_name=str(args.model_name),
            vllm_url=str(args.vllm_url),
            out_json=Path(args.out_json),
            protocols=tuple(args.protocols),
            gpu_index=args.gpu_index,
            model_path=Path(args.model_path) if args.model_path else None,
            vllm_log=Path(args.vllm_log) if args.vllm_log else None,
            concurrency=int(args.concurrency),
            timeout_s=float(args.timeout_s),
            warmup=int(args.warmup),
            limit=int(args.limit),
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        print(format_summary_markdown([res]))
        return 0
    if args.command == "serve-and-run":
        if args.model_path is None or args.gpu_index is None:
            raise ValueError("serve-and-run requires both --model-path and --gpu-index")
        res = serve_and_run(args)
        print(format_summary_markdown([res]))
        return 0
    if args.command == "summarize":
        summarize_command(args)
        return 0
    raise ValueError(f"Unsupported command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
