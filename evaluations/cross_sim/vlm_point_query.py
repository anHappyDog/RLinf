# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Clean-RGB native VLM single-point query and single-point 3D depth unprojection."""

from __future__ import annotations

import base64
import http.client
import io
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

_X_KEY_RE = re.compile(
    r'(?:"x"|\'x\'|(?<![a-zA-Z0-9_])x(?![a-zA-Z0-9_]))\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)"?',
    re.IGNORECASE,
)
_Y_KEY_RE = re.compile(
    r'(?:"y"|\'y\'|(?<![a-zA-Z0-9_])y(?![a-zA-Z0-9_]))\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)"?',
    re.IGNORECASE,
)
_X_IMPLICIT_PAIR_RE = re.compile(
    r'(?:"x"|\'x\'|(?<![a-zA-Z0-9_])x(?![a-zA-Z0-9_]))\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)"?'
    r'\s*[,;\s]+"?([0-9]+(?:\.[0-9]+)?)"?',
    re.IGNORECASE,
)
_ZERO_DECIMAL_RE = re.compile(r"^0\.[0-9]+$")


def _as_num_pair(
    vx: Any, vy: Any
) -> tuple[float, float, str | None, str | None] | None:
    if isinstance(vx, bool) or isinstance(vy, bool):
        return None
    try:
        fx, fy = float(vx), float(vy)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    rx = vx if isinstance(vx, str) else (repr(vx) if isinstance(vx, float) else None)
    ry = vy if isinstance(vy, str) else (repr(vy) if isinstance(vy, float) else None)
    return fx, fy, rx, ry


def _iter_json_dicts(text: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return [parsed]
    except (json.JSONDecodeError, ValueError):
        pass
    out: list[dict[str, Any]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            esc = False
            for j in range(i, n):
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(text[i : j + 1])
                        except (json.JSONDecodeError, ValueError):
                            parsed = None
                        if isinstance(parsed, dict):
                            out.append(parsed)
                            i = j
                        break
        i += 1
    return out


def _extract_json_point(obj: Any) -> tuple[float, float] | None:
    if isinstance(obj, dict):
        lower_map = {str(k).strip().lower(): v for k, v in obj.items()}
        if "x" in lower_map and "y" in lower_map:
            parsed = _as_num_pair(lower_map["x"], lower_map["y"])
            if parsed is not None:
                fx, fy, rx, ry = parsed
                return _clamp_0_1000(fx, fy, raw_x=rx, raw_y=ry)
        for key in ("pt", "point", "point_2d", "center"):
            val = lower_map.get(key)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                parsed = _as_num_pair(val[0], val[1])
                if parsed is not None:
                    fx, fy, rx, ry = parsed
                    return _clamp_0_1000(fx, fy, raw_x=rx, raw_y=ry)
        for val in obj.values():
            if isinstance(val, (dict, list, tuple)):
                nested = _extract_json_point(val)
                if nested is not None:
                    return nested
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                nested = _extract_json_point(item)
                if nested is not None:
                    return nested
    return None


def _parse_json_point(text: str) -> tuple[float, float] | None:
    for obj in _iter_json_dicts(text):
        pt = _extract_json_point(obj)
        if pt is not None:
            return pt
    return None


def parse_point_0_1000(raw_text: str) -> tuple[float, float] | None:
    """Parse normalized ``[0, 1000]`` 2D coordinates from a VLM response string."""
    cleaned = re.sub(r'"[a-zA-Z_]*2d"', '"pt"', raw_text.strip(), flags=re.IGNORECASE)
    json_pt = _parse_json_point(cleaned)
    if json_pt is not None:
        return json_pt
    mx = _X_KEY_RE.search(cleaned)
    my = _Y_KEY_RE.search(cleaned)
    if mx and my:
        return _clamp_0_1000(
            float(mx.group(1)),
            float(my.group(1)),
            raw_x=mx.group(1),
            raw_y=my.group(1),
        )
    m_xy_imp = _X_IMPLICIT_PAIR_RE.search(cleaned)
    if m_xy_imp:
        return _clamp_0_1000(
            float(m_xy_imp.group(1)),
            float(m_xy_imp.group(2)),
            raw_x=m_xy_imp.group(1),
            raw_y=m_xy_imp.group(2),
        )
    m_pair = re.search(
        r'[\[\(]\s*"?([0-9]+(?:\.[0-9]+)?)"?\s*,\s*"?([0-9]+(?:\.[0-9]+)?)"?\s*[\]\)]',
        cleaned,
    )
    if m_pair:
        return _clamp_0_1000(
            float(m_pair.group(1)),
            float(m_pair.group(2)),
            raw_x=m_pair.group(1),
            raw_y=m_pair.group(2),
        )
    m_box = re.search(
        r"[\[\(]\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,"
        r"\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*[\]\)]",
        cleaned,
    )
    if m_box:
        x1, y1, x2, y2 = (float(m_box.group(i)) for i in range(1, 5))
        raw_vals = [m_box.group(i) for i in range(1, 5)]
        all_unit = all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2))
        has_frac = any(v % 1.0 != 0.0 for v in (x1, y1, x2, y2)) or any(
            _ZERO_DECIMAL_RE.match(s) is not None for s in raw_vals
        )
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if all_unit and has_frac:
            return max(0.0, min(1000.0, cx * 1000.0)), max(
                0.0, min(1000.0, cy * 1000.0)
            )
        return max(0.0, min(1000.0, cx)), max(0.0, min(1000.0, cy))
    return None


def _clamp_0_1000(
    x: float,
    y: float,
    *,
    raw_x: str | None = None,
    raw_y: str | None = None,
) -> tuple[float, float]:
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        has_frac = (x % 1.0 != 0.0) or (y % 1.0 != 0.0)
        has_zero_dec = any(
            s is not None and _ZERO_DECIMAL_RE.match(s.strip()) is not None
            for s in (raw_x, raw_y)
        )
        if has_frac or has_zero_dec:
            x, y = x * 1000.0, y * 1000.0
    return max(0.0, min(1000.0, x)), max(0.0, min(1000.0, y))


def _rgb_to_data_url(rgb: np.ndarray) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class _KeepAliveResponse:
    """Thin context-manager wrapper preserving a pooled HTTPConnection across requests."""

    def __init__(
        self,
        body: bytes,
        status: int,
        reason: str,
        headers: http.client.HTTPMessage,
        url: str,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.code = status
        self.reason = reason
        self.msg = reason
        self.headers = headers
        self.url = url

    def read(self, amt: int | None = None) -> bytes:
        return self._buf.read() if amt is None else self._buf.read(amt)

    def getcode(self) -> int:
        return self.status

    def info(self) -> http.client.HTTPMessage:
        return self.headers

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> _KeepAliveResponse:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class _KeepAliveHTTPHandler(urllib.request.HTTPHandler):
    """Thread-local persistent HTTP/1.1 keep-alive handler for local vLLM servers."""

    def __init__(self) -> None:
        super().__init__()
        self._tls = threading.local()

    def _get_conn(self, host: str, timeout: float) -> http.client.HTTPConnection:
        pool: dict[str, http.client.HTTPConnection] = getattr(self._tls, "pool", None)
        if pool is None:
            pool = {}
            self._tls.pool = pool
        conn = pool.get(host)
        if conn is None:
            conn = http.client.HTTPConnection(host, timeout=timeout)
            pool[host] = conn
        else:
            conn.timeout = timeout
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
        return conn

    def _drop_conn(self, host: str) -> None:
        pool: dict[str, http.client.HTTPConnection] | None = getattr(
            self._tls, "pool", None
        )
        if pool is not None:
            conn = pool.pop(host, None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def http_open(self, req: urllib.request.Request) -> Any:
        parsed = urllib.parse.urlsplit(req.full_url)
        host = parsed.netloc
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        timeout = float(getattr(req, "timeout", 30.0) or 30.0)
        headers = dict(req.header_items())
        headers.setdefault("Connection", "keep-alive")
        data = req.data
        method = req.get_method()

        for attempt in range(2):
            conn = self._get_conn(host, timeout)
            try:
                conn.request(method, path, body=data, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                status, reason, msg = resp.status, resp.reason, resp.msg
                if resp.will_close:
                    self._drop_conn(host)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        req.full_url, status, reason, msg, io.BytesIO(body)
                    )
                return _KeepAliveResponse(body, status, reason, msg, req.full_url)
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                BrokenPipeError,
                ConnectionResetError,
            ):
                self._drop_conn(host)
                if attempt == 1:
                    raise
            except Exception:
                self._drop_conn(host)
                raise
        raise RuntimeError("Unreachable keep-alive retry state")


def build_vllm_opener() -> urllib.request.OpenerDirector:
    """Build a proxy-bypassing ``OpenerDirector`` with persistent HTTP/1.1 keep-alive."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _KeepAliveHTTPHandler(),
    )


def query_native_point_vllm(
    opener: urllib.request.OpenerDirector,
    chat_url: str,
    model_name: str,
    rgb: np.ndarray,
    instruction: str,
    *,
    role: str = "target",
    timeout_s: float = 30.0,
    data_url: str | None = None,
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
    img_url = data_url if data_url is not None else _rgb_to_data_url(rgb)
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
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
        headers={"Content-Type": "application/json", "Connection": "keep-alive"},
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
