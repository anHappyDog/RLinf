# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight local HTTP / Unix-socket bridge for cross-venv VLA policy inference."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import socketserver
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

_HEADER_STRUCT = struct.Struct(">I")


def is_remote_policy_endpoint(target: str | Path) -> bool:
    """Return True when ``target`` is a local HTTP or Unix-socket bridge endpoint."""
    raw = str(target).strip()
    return raw.startswith(("http://", "unix://"))


def encode_predict_request(
    raw_obs_list: list[dict[str, Any]],
    case_ids: list[str],
    generations: list[int],
    *,
    eval_seed: int,
) -> bytes:
    """Serialize batched raw observations into a compact lossless binary payload."""
    obs_headers: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for obs in raw_obs_list:
        state = np.ascontiguousarray(obs["state"], dtype=np.float32)
        state_mask = np.ascontiguousarray(obs["state_mask"], dtype=np.bool_)
        state_bytes = state.tobytes()
        mask_bytes = state_mask.tobytes()
        chunks.append(state_bytes)
        chunks.append(mask_bytes)

        images_meta: dict[str, dict[str, Any]] = {}
        for slot, img in obs["raw_images"].items():
            arr = np.ascontiguousarray(img, dtype=np.uint8)
            raw = arr.tobytes()
            images_meta[str(slot)] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "nbytes": len(raw),
            }
            chunks.append(raw)

        obs_header: dict[str, Any] = {
            "prompt": str(obs["prompt"]),
            "state": {
                "shape": list(state.shape),
                "dtype": str(state.dtype),
                "nbytes": len(state_bytes),
            },
            "state_mask": {
                "shape": list(state_mask.shape),
                "dtype": str(state_mask.dtype),
                "nbytes": len(mask_bytes),
            },
            "raw_images": images_meta,
        }
        if "camera_info" in obs and obs["camera_info"] is not None:
            obs_header["camera_info"] = obs["camera_info"]
        if "ee_pose_base" in obs and obs["ee_pose_base"] is not None:
            obs_header["ee_pose_base"] = obs["ee_pose_base"]
        if "intermediate_proprio" in obs and obs["intermediate_proprio"] is not None:
            obs_header["intermediate_proprio"] = obs["intermediate_proprio"]
        obs_headers.append(obs_header)

    header = {
        "case_ids": [str(c) for c in case_ids],
        "generations": [int(g) for g in generations],
        "eval_seed": int(eval_seed),
        "observations": obs_headers,
    }
    header_bytes = json.dumps(header).encode("utf-8")
    return b"".join([_HEADER_STRUCT.pack(len(header_bytes)), header_bytes, *chunks])


def decode_predict_request(
    payload: bytes,
) -> tuple[list[dict[str, Any]], list[str], list[int], int]:
    """Decode a binary prediction payload back into ``predict_batch`` arguments."""
    if len(payload) < _HEADER_STRUCT.size:
        raise ValueError("Truncated policy bridge request header")
    (header_len,) = _HEADER_STRUCT.unpack_from(payload, 0)
    offset = _HEADER_STRUCT.size
    header = json.loads(payload[offset : offset + header_len].decode("utf-8"))
    offset += header_len
    view = memoryview(payload)

    raw_obs_list: list[dict[str, Any]] = []
    for item in header["observations"]:
        s_meta = item["state"]
        state = (
            np.frombuffer(
                view[offset : offset + s_meta["nbytes"]],
                dtype=np.dtype(s_meta["dtype"]),
            )
            .reshape(s_meta["shape"])
            .copy()
        )
        offset += s_meta["nbytes"]

        m_meta = item["state_mask"]
        state_mask = (
            np.frombuffer(
                view[offset : offset + m_meta["nbytes"]],
                dtype=np.dtype(m_meta["dtype"]),
            )
            .reshape(m_meta["shape"])
            .copy()
        )
        offset += m_meta["nbytes"]

        raw_images: dict[str, np.ndarray] = {}
        for slot, i_meta in item["raw_images"].items():
            img = (
                np.frombuffer(
                    view[offset : offset + i_meta["nbytes"]],
                    dtype=np.dtype(i_meta["dtype"]),
                )
                .reshape(i_meta["shape"])
                .copy()
            )
            offset += i_meta["nbytes"]
            raw_images[slot] = img

        decoded_obs: dict[str, Any] = {
            "prompt": item["prompt"],
            "state": state,
            "state_mask": state_mask,
            "raw_images": raw_images,
        }
        if "camera_info" in item and item["camera_info"] is not None:
            decoded_obs["camera_info"] = item["camera_info"]
        if "ee_pose_base" in item and item["ee_pose_base"] is not None:
            decoded_obs["ee_pose_base"] = item["ee_pose_base"]
        if "intermediate_proprio" in item and item["intermediate_proprio"] is not None:
            decoded_obs["intermediate_proprio"] = item["intermediate_proprio"]
        raw_obs_list.append(decoded_obs)

    return (
        raw_obs_list,
        [str(c) for c in header["case_ids"]],
        [int(g) for g in header["generations"]],
        int(header["eval_seed"]),
    )


def encode_array_response(array: np.ndarray) -> bytes:
    """Serialize a float32 action chunk ndarray into a lossless binary response."""
    arr = np.ascontiguousarray(array, dtype=np.float32)
    raw = arr.tobytes()
    header = json.dumps({"shape": list(arr.shape), "dtype": str(arr.dtype)}).encode(
        "utf-8"
    )
    return _HEADER_STRUCT.pack(len(header)) + header + raw


def decode_array_response(payload: bytes) -> np.ndarray:
    """Decode a binary action chunk response into a writable float32 ndarray."""
    if len(payload) < _HEADER_STRUCT.size:
        raise ValueError("Truncated policy bridge response header")
    (header_len,) = _HEADER_STRUCT.unpack_from(payload, 0)
    offset = _HEADER_STRUCT.size
    header = json.loads(payload[offset : offset + header_len].decode("utf-8"))
    offset += header_len
    return (
        np.frombuffer(payload[offset:], dtype=np.dtype(header["dtype"]))
        .reshape(header["shape"])
        .copy()
    )


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 client speaking over a local AF_UNIX domain socket."""

    def __init__(self, socket_path: str, timeout: float = 120.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class _ThreadingUnixHTTPServer(
    socketserver.ThreadingMixIn, socketserver.UnixStreamServer
):
    daemon_threads = True
    allow_reuse_address = True


def _build_handler(policy: Any, infer_lock: threading.Lock):
    class _PolicyBridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_bytes(200, "application/json", b'{"status":"ok"}\n')
                return
            if self.path == "/metadata":
                meta = {
                    "action_horizon": int(policy.action_horizon),
                    "action_dim": int(policy.action_dim),
                    "action_representation": str(policy.action_representation),
                    "crop_mode": str(policy.crop_mode),
                    "source_schema": str(policy.source_schema),
                    "exec_chunk": int(policy.exec_chunk),
                    "metadata": dict(policy.metadata),
                }
                self._send_bytes(
                    200,
                    "application/json",
                    json.dumps(meta).encode("utf-8"),
                )
                return
            self._send_bytes(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            if self.path != "/predict_batch":
                self._send_bytes(404, "text/plain", b"not found")
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0:
                    raise ValueError(f"Expected Content-Length > 0, got {content_len}")
                payload = self.rfile.read(content_len)
                if len(payload) != content_len:
                    raise ValueError(
                        f"Incomplete request body: expected {content_len}B, got {len(payload)}B"
                    )
                raw_obs_list, case_ids, generations, eval_seed = decode_predict_request(
                    payload
                )
                with infer_lock:
                    actions = policy.predict_batch(
                        raw_obs_list, case_ids, generations, eval_seed=eval_seed
                    )
                self._send_bytes(
                    200,
                    "application/octet-stream",
                    encode_array_response(actions),
                )
            except Exception as exc:
                err = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(
                    "utf-8"
                )
                self._send_bytes(500, "application/json", err)

    return _PolicyBridgeHandler


def start_policy_bridge_server(
    policy: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    unix_socket: str | Path | None = None,
) -> tuple[socketserver.BaseServer, threading.Thread, str]:
    """Start a background local HTTP or Unix-socket policy server."""
    infer_lock = threading.Lock()
    handler = _build_handler(policy, infer_lock)
    if unix_socket is not None:
        sock_path = Path(unix_socket).expanduser()
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink()
        server: socketserver.BaseServer = _ThreadingUnixHTTPServer(
            str(sock_path), handler
        )
        endpoint = f"unix://{sock_path}"
    else:
        server = ThreadingHTTPServer((host, int(port)), handler)
        bound_host, bound_port = server.server_address[:2]
        endpoint = f"http://{bound_host}:{bound_port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, endpoint


def stop_policy_bridge_server(
    server: socketserver.BaseServer,
    thread: threading.Thread,
    *,
    unix_socket: str | Path | None = None,
) -> None:
    """Gracefully shut down a running policy bridge server and remove any UDS file."""
    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)
    if unix_socket is not None:
        Path(unix_socket).expanduser().unlink(missing_ok=True)


class RemoteVlaSimPolicy:
    """Zero-ML-dependency client matching ``VlaSimPolicy`` over local HTTP or UDS."""

    def __init__(
        self,
        endpoint: str,
        *,
        exec_chunk: int | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.endpoint = str(endpoint).strip().rstrip("/")
        self.timeout_s = float(timeout_s)
        if self.endpoint.startswith("unix://"):
            self._transport = "unix"
            self._unix_path = self.endpoint[len("unix://") :]
            self._host = "localhost"
            self._port = 0
        elif self.endpoint.startswith("http://"):
            parsed = urlparse(self.endpoint)
            if not parsed.hostname or parsed.port is None:
                raise ValueError(
                    f"Expected http://<host>:<port> endpoint, got {endpoint!r}"
                )
            self._transport = "http"
            self._unix_path = ""
            self._host = parsed.hostname
            self._port = int(parsed.port)
        else:
            raise ValueError(
                f"Unsupported policy bridge endpoint {endpoint!r}; "
                "expected 'http://<host>:<port>' or 'unix:///path/to.sock'"
            )

        meta = self._request_json("GET", "/metadata")
        self.action_horizon = int(meta["action_horizon"])
        self.action_dim = int(meta["action_dim"])
        self.action_representation = str(meta["action_representation"])
        self.crop_mode = str(meta["crop_mode"])
        self.source_schema = str(meta["source_schema"])
        self.exec_chunk = (
            int(meta["exec_chunk"]) if exec_chunk is None else int(exec_chunk)
        )
        if not (1 <= self.exec_chunk <= self.action_horizon):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= action_horizon ({self.action_horizon}), "
                f"got {self.exec_chunk}"
            )
        self._remote_metadata = dict(meta.get("metadata") or {})

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._transport == "unix":
            return _UnixHTTPConnection(self._unix_path, timeout=self.timeout_s)
        return http.client.HTTPConnection(
            self._host, self._port, timeout=self.timeout_s
        )

    def _request_raw(self, method: str, path: str, body: bytes | None = None) -> bytes:
        conn = self._open_connection()
        try:
            headers = (
                {"Content-Type": "application/octet-stream"} if body is not None else {}
            )
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"Policy bridge {method} {path} failed (HTTP {resp.status}): "
                    f"{data.decode('utf-8', errors='replace')}"
                )
            return data
        finally:
            conn.close()

    def _request_json(self, method: str, path: str) -> dict[str, Any]:
        return json.loads(self._request_raw(method, path).decode("utf-8"))

    def health(self) -> dict[str, Any]:
        """Verify server liveness."""
        return self._request_json("GET", "/health")

    @property
    def metadata(self) -> dict[str, Any]:
        """Return server model metadata annotated with the bridge endpoint."""
        return {
            **self._remote_metadata,
            "bridge_endpoint": self.endpoint,
        }

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        """Invoke remote ``predict_batch`` and return ``(B, H, action_dim)`` float32."""
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        payload = encode_predict_request(
            raw_obs_list, case_ids, generations, eval_seed=eval_seed
        )
        raw_resp = self._request_raw("POST", "/predict_batch", body=payload)
        return decode_array_response(raw_resp)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for local single-checkpoint or 3-module serving."""
    parser = argparse.ArgumentParser(
        description="Local HTTP / Unix-socket VLA policy server for cross-venv evaluation."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Local single-checkpoint path (mutually exclusive with 3-module ckpts).",
    )
    parser.add_argument(
        "--geo-expert-ckpt",
        type=Path,
        default=None,
        help="Stage B GeoExpert checkpoint directory (3-module mode).",
    )
    parser.add_argument(
        "--geo-action-ckpt",
        type=Path,
        default=None,
        help="Stage C GeoAction checkpoint directory (3-module mode).",
    )
    parser.add_argument(
        "--dinov2-model-path",
        default=None,
        help="Optional local DINOv2 model path override for GeoExpert.",
    )
    parser.add_argument(
        "--vlm-source",
        choices=("vllm",),
        default="vllm",
        help="VLM grounding backend (3-module mode; strictly zero-GT vllm).",
    )
    parser.add_argument(
        "--vlm-url",
        default="",
        help="OpenAI-compatible vLLM base URL (e.g. http://127.0.0.1:18904/v1).",
    )
    parser.add_argument(
        "--vlm-model",
        default="",
        help="Served VLM model name for vLLM chat completions.",
    )
    parser.add_argument(
        "--vlm-protocol",
        choices=("ext_only", "wrist_abstain_ext", "dual_view"),
        default="dual_view",
        help="VLM grounding view protocol (default: dual_view).",
    )
    parser.add_argument(
        "--vlm-trigger",
        choices=("initial_only", "periodic", "event_uncertainty"),
        default="initial_only",
        help="VLM query trigger mode (default: initial_only).",
    )
    parser.add_argument("--vlm-refresh-every", type=int, default=4)
    parser.add_argument("--vlm-var-thresh", type=float, default=0.0004)
    parser.add_argument("--vlm-subgoal-thresh-m", type=float, default=0.02)
    parser.add_argument("--vlm-timeout-s", type=float, default=30.0)
    parser.add_argument("--vlm-max-workers", type=int, default=8)
    parser.add_argument("--uncertainty-samples", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=10)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--task-intent", default="auto")
    parser.add_argument("--extrinsic-jitter-deg", type=float, default=0.0)
    parser.add_argument("--extrinsic-jitter-cm", type=float, default=0.0)
    parser.add_argument(
        "--ref-assets",
        type=Path,
        default=None,
        help="Optional fallback canonical_qtarget.json for base checkpoints.",
    )
    parser.add_argument(
        "--backbone-model-path",
        type=Path,
        default=None,
        help="Optional local backbone config/tokenizer directory for GR00T-N1.7.",
    )
    parser.add_argument("--device", default="cuda:0", help="Inference torch device.")
    parser.add_argument(
        "--exec-chunk",
        type=int,
        default=None,
        help="Open-loop chunk size (defaults to 4 for 3-module, 8 for single model).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Denoising steps (defaults to 4 for GR00T-N1.7, 10 for Pi0.5 / 3-module).",
    )
    parser.add_argument("--precision", default="bf16", help="Inference precision.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host.")
    parser.add_argument("--port", type=int, default=18080, help="HTTP bind port.")
    parser.add_argument(
        "--unix-socket",
        type=Path,
        default=None,
        help="Serve over a Unix domain socket instead of TCP HTTP.",
    )
    return parser


def load_bridge_policy(args: argparse.Namespace) -> Any:
    """Instantiate either a single-checkpoint policy or ``ThreeModuleVlaSimPolicy``."""
    has_three_mod = args.geo_expert_ckpt is not None or args.geo_action_ckpt is not None
    if args.model is not None and has_three_mod:
        raise ValueError(
            "Specify either --model OR (--geo-expert-ckpt and --geo-action-ckpt), not both"
        )
    if has_three_mod:
        if args.geo_expert_ckpt is None or args.geo_action_ckpt is None:
            raise ValueError(
                "3-module serving requires both --geo-expert-ckpt and --geo-action-ckpt"
            )
        from evaluations.vla_sim.three_module_policy import ThreeModuleVlaSimPolicy

        exec_chunk = 4 if args.exec_chunk is None else int(args.exec_chunk)
        ode_steps = (
            int(args.num_steps) if args.num_steps is not None else int(args.ode_steps)
        )
        return ThreeModuleVlaSimPolicy(
            args.geo_expert_ckpt,
            args.geo_action_ckpt,
            device=args.device,
            precision=args.precision,
            exec_chunk=exec_chunk,
            ode_steps=ode_steps,
            max_points=args.max_points,
            dinov2_model_path=args.dinov2_model_path,
            vlm_source=args.vlm_source,
            vlm_url=args.vlm_url,
            vlm_model=args.vlm_model,
            vlm_protocol=args.vlm_protocol,
            vlm_trigger=args.vlm_trigger,
            vlm_refresh_every=args.vlm_refresh_every,
            vlm_var_thresh=args.vlm_var_thresh,
            vlm_subgoal_thresh_m=args.vlm_subgoal_thresh_m,
            vlm_timeout_s=args.vlm_timeout_s,
            vlm_max_workers=args.vlm_max_workers,
            uncertainty_samples=args.uncertainty_samples,
            task_intent=args.task_intent,
            extrinsic_jitter_deg=args.extrinsic_jitter_deg,
            extrinsic_jitter_cm=args.extrinsic_jitter_cm,
        )

    if args.model is None:
        raise ValueError(
            "Specify --model or both --geo-expert-ckpt and --geo-action-ckpt"
        )

    from evaluations.vla_sim.policy import load_vla_sim_policy

    return load_vla_sim_policy(
        args.model,
        device=args.device,
        exec_chunk=8 if args.exec_chunk is None else int(args.exec_chunk),
        num_steps=args.num_steps,
        ref_assets_path=args.ref_assets,
        backbone_model_path=args.backbone_model_path,
        precision=args.precision,
    )


def main(argv: list[str] | None = None) -> int:
    """Serve any local VLA or 3-Module Pure-3D policy over HTTP or Unix socket."""
    args = build_parser().parse_args(argv)
    policy = load_bridge_policy(args)
    server, thread, endpoint = start_policy_bridge_server(
        policy,
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
    )
    print(
        json.dumps(
            {
                "status": "ready",
                "endpoint": endpoint,
                "pid": os.getpid(),
                "metadata": policy.metadata,
            }
        ),
        flush=True,
    )

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
    finally:
        stop_policy_bridge_server(server, thread, unix_socket=args.unix_socket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
