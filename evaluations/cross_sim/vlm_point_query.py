# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Clean-RGB native VLM single-point query and single-point 3D depth unprojection."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
import urllib.request
from typing import Any

import numpy as np
from PIL import Image


def parse_point_0_1000(raw_text: str) -> tuple[float, float] | None:
    """Parse normalized ``[0, 1000]`` 2D coordinates from a VLM response string."""
    cleaned = re.sub(r'"[a-zA-Z_]*2d"', '"pt"', raw_text.strip(), flags=re.IGNORECASE)
    m_xy = re.search(
        r'"?x"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*[,;\s]+(?:"?y"?\s*[:=]\s*)?([0-9]+(?:\.[0-9]+)?)',
        cleaned,
        re.IGNORECASE,
    )
    if m_xy:
        return _clamp_0_1000(float(m_xy.group(1)), float(m_xy.group(2)))
    m_pair = re.search(
        r'[\[\(]\s*"?([0-9]+(?:\.[0-9]+)?)"?\s*,\s*"?([0-9]+(?:\.[0-9]+)?)"?\s*[\]\)]',
        cleaned,
    )
    if m_pair:
        return _clamp_0_1000(float(m_pair.group(1)), float(m_pair.group(2)))
    m_box = re.search(
        r"[\[\(]\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,"
        r"\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*[\]\)]",
        cleaned,
    )
    if m_box:
        x1, y1, x2, y2 = (float(m_box.group(i)) for i in range(1, 5))
        return _clamp_0_1000(0.5 * (x1 + x2), 0.5 * (y1 + y2))
    return None


def _clamp_0_1000(x: float, y: float) -> tuple[float, float]:
    if x <= 1.0 and y <= 1.0:
        x, y = x * 1000.0, y * 1000.0
    return max(0.0, min(1000.0, x)), max(0.0, min(1000.0, y))


def _rgb_to_data_url(rgb: np.ndarray) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def query_native_point_vllm(
    opener: urllib.request.OpenerDirector,
    chat_url: str,
    model_name: str,
    rgb: np.ndarray,
    instruction: str,
    *,
    role: str = "target",
    timeout_s: float = 30.0,
) -> tuple[tuple[float, float] | None, float, str | None, str]:
    """Query an OpenAI-compatible VLM server for a single clean-RGB ``[0, 1000]`` point."""
    t0 = time.perf_counter()
    if role == "dest":
        role_line = (
            "Locate the exact center of the destination / placement surface "
            "where the object should be placed in this image."
        )
    else:
        role_line = (
            "Locate the exact center of the target object to manipulate in this image."
        )
    prompt_text = (
        f"Instruction: {instruction}\n"
        f"{role_line}\n"
        "Output ONLY a JSON object with integer coordinates in [0, 1000] where "
        '(0, 0) is top-left and (1000, 1000) is bottom-right, e.g. {"x": 420, "y": 310}.'
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _rgb_to_data_url(rgb)}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
        "max_tokens": 40,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=float(timeout_s)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw = (body["choices"][0]["message"].get("content") or "").strip()
        pt = parse_point_0_1000(raw)
        err = None if pt is not None else f"unparseable_point:{raw[:80]}"
    except Exception as exc:
        raw, pt, err = "", None, f"{type(exc).__name__}:{exc}"
    return pt, (time.perf_counter() - t0) * 1000.0, err, raw


def unproject_pixel_to_base(
    depth_m: np.ndarray,
    intr: np.ndarray | tuple[float, float, float, float],
    cam2base: np.ndarray,
    u_px: float,
    v_px: float,
    *,
    patch_radius: int = 2,
) -> np.ndarray | None:
    """Unproject continuous OpenCV pixel ``(u_px, v_px)`` in ``[0, W] x [0, H]`` to base 3D."""
    h, w = int(depth_m.shape[0]), int(depth_m.shape[1])
    u_c = float(np.clip(u_px, 0.0, float(w)))
    v_c = float(np.clip(v_px, 0.0, float(h)))
    iu = int(np.clip(math.floor(u_c), 0, w - 1))
    iv = int(np.clip(math.floor(v_c), 0, h - 1))
    d = np.asarray(depth_m, dtype=np.float32)
    z_val: float | None = None
    for rad in (patch_radius, patch_radius + 3, patch_radius + 6):
        y0, y1 = max(0, iv - rad), min(h, iv + rad + 1)
        x0, x1 = max(0, iu - rad), min(w, iu + rad + 1)
        sub = d[y0:y1, x0:x1]
        ok = np.isfinite(sub) & (sub > 0.05) & (sub < 3.0)
        if np.any(ok):
            z_val = float(np.median(sub[ok]))
            break
    if z_val is None:
        return None
    fx, fy, cx, cy = (float(v) for v in intr)
    p_cam = np.array(
        [(u_c - cx) * z_val / fx, (v_c - cy) * z_val / fy, z_val], dtype=np.float32
    )
    rot = np.asarray(cam2base[:3, :3], dtype=np.float32)
    trans = np.asarray(cam2base[:3, 3], dtype=np.float32)
    return rot @ p_cam + trans
