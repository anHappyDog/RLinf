# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Multi-process & multi-slot Isaac Sim 4.5 RTX renderer client pool.

Runs inside the policy / GPU worker process (Python 3.11) and communicates with ``W``
isolated ``isaac_rtx_server.py`` subprocesses (Python 3.10) over Linux abstract Unix sockets.
"""

from __future__ import annotations

import math
import os
import shutil
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
    PROTOCOL_VERSION,
    build_abstract_socket_address,
    encode_cli_socket_address,
    recv_message,
    send_message,
    unpack_rgb_batch,
)

_RLINF_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SERVER_SCRIPT = Path(__file__).resolve().with_name("isaac_rtx_server.py")
_NVIDIA_VK_ICD = "/etc/vulkan/icd.d/nvidia_icd.json"
_LOG_TAIL_LINES = 80


def _read_log_tail(log_path: Path, max_lines: int = _LOG_TAIL_LINES) -> str:
    try:
        if not log_path.is_file():
            return "<no server log found>"
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return "<empty server log>"
        return "\n".join(lines[-max_lines:])
    except OSError as exc:
        return f"<failed to read server log: {exc}>"


def _resolve_gpu_foundation_deps(isaac_python: Path) -> list[str]:
    """Resolve omni.gpu_foundation-*/bin/deps relative to the Isaac venv python path."""
    # Do NOT call .resolve() on isaac_python because venv/bin/python is typically a
    # symlink to /usr/bin/python3.10 outside the venv tree.
    venv_root = Path(os.path.abspath(str(isaac_python))).parent.parent
    deps_dirs = sorted(
        str(p)
        for p in venv_root.glob(
            "lib/python*/site-packages/isaacsim/extscache/omni.gpu_foundation-*/bin/deps"
        )
        if p.is_dir()
    )
    return deps_dirs


def _sanitize_ld_library_path(existing: str, prepend_dirs: list[str]) -> str:
    kept: list[str] = []
    for entry in existing.split(":"):
        if not entry:
            continue
        low = entry.lower()
        if any(tok in low for tok in ("franka_sft", "driver_lib", "/venv/", "conda")):
            continue
        if entry not in kept:
            kept.append(entry)
    out: list[str] = []
    for entry in [*prepend_dirs, *kept]:
        if entry and entry not in out:
            out.append(entry)
    return ":".join(out)


def _seed_cache_subtree(src: Path, dst: Path) -> None:
    """Copy a read-only pre-warmed shader cache subtree into an isolated worker dir."""
    if dst.exists() or not src.is_dir():
        return
    try:
        if src.resolve() == dst.resolve():
            return
    except OSError:
        pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".{dst.name}.seed_tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst, ignore_errors=True)
    try:
        shutil.copytree(
            src,
            tmp_dst,
            symlinks=True,
            ignore=shutil.ignore_patterns("*.lock", "*.lck"),
        )
        os.replace(tmp_dst, dst)
    except Exception:
        shutil.rmtree(tmp_dst, ignore_errors=True)
        raise


def _prepare_worker_dir(cache_root: Path, worker_dir: Path) -> None:
    """Create isolated per-worker directories and copy pre-warmed shader seeds if available."""
    worker_dir.mkdir(parents=True, exist_ok=True)

    # Prefer explicit read-only shader_seed snapshot; fall back to gpu2 snapshot if present.
    seed_candidates = [cache_root / "shader_seed", cache_root / "gpu2"]
    for seed_root in seed_candidates:
        if not seed_root.is_dir():
            continue
        try:
            if seed_root.resolve() == worker_dir.resolve():
                continue
        except OSError:
            continue
        seed_cache = seed_root / "cache"
        seed_portable_cache = seed_root / "kit-portable" / "cache"
        if seed_cache.is_dir() or seed_portable_cache.is_dir():
            if seed_cache.is_dir():
                _seed_cache_subtree(seed_cache, worker_dir / "cache")
            if seed_portable_cache.is_dir():
                _seed_cache_subtree(seed_portable_cache, worker_dir / "kit-portable" / "cache")
            break

    for subdir in (
        worker_dir / "cache",
        worker_dir / "cache" / "omni",
        worker_dir / "cache" / "cuda",
        worker_dir / "cache" / "warp",
        worker_dir / "config",
        worker_dir / "data",
        worker_dir / "tmp",
        worker_dir / "runtime",
        worker_dir / "kit-portable",
    ):
        subdir.mkdir(parents=True, exist_ok=True)

    os.chmod(worker_dir / "runtime", 0o700)


def _build_worker_env(
    *,
    phys_gpu_id: str | int,
    isaac_python: Path,
    worker_dir: Path,
) -> dict[str, str]:
    """Construct a sanitized subprocess environment free of cp311 / franka_sft leakage."""
    env = os.environ.copy()
    for drop_key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "MUJOCO_GL",
        "PYOPENGL_PLATFORM",
        "EGL_DEVICE_ID",
    ):
        env.pop(drop_key, None)

    venv_bin = str(Path(os.path.abspath(str(isaac_python))).parent)
    old_path = env.get("PATH", "")
    env["PATH"] = f"{venv_bin}:{old_path}" if old_path else venv_bin
    env["PYTHONPATH"] = str(_RLINF_ROOT)

    deps_dirs = _resolve_gpu_foundation_deps(isaac_python)
    env["LD_LIBRARY_PATH"] = _sanitize_ld_library_path(
        env.get("LD_LIBRARY_PATH", ""),
        deps_dirs,
    )

    env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu_id)
    env["VK_ICD_FILENAMES"] = _NVIDIA_VK_ICD
    env["VK_DRIVER_FILES"] = _NVIDIA_VK_ICD
    env["DISPLAY"] = ""
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    env["HOME"] = str(worker_dir)
    env["TMPDIR"] = str(worker_dir / "tmp")
    env["XDG_CACHE_HOME"] = str(worker_dir / "cache")
    env["XDG_CONFIG_HOME"] = str(worker_dir / "config")
    env["XDG_DATA_HOME"] = str(worker_dir / "data")
    env["XDG_RUNTIME_DIR"] = str(worker_dir / "runtime")
    env["OMNI_CACHE_DIR"] = str(worker_dir / "cache" / "omni")
    env["CUDA_CACHE_PATH"] = str(worker_dir / "cache" / "cuda")
    env["WARP_CACHE_DIR"] = str(worker_dir / "cache" / "warp")
    return env


@dataclass
class _WorkerHandle:
    worker_idx: int
    socket_addr: str
    worker_dir: Path
    log_path: Path
    log_fh: TextIO
    proc: subprocess.Popen[Any]
    sock: socket.socket | None
    lock: threading.Lock


class IsaacRtxRendererPool:
    """Pool of ``W`` parallel Isaac Sim 4.5 RTX renderer processes on one physical GPU."""

    def __init__(
        self,
        *,
        phys_gpu_id: str | int,
        isaac_python: str | Path,
        cache_dir: str | Path,
        workcell_usd: str | Path,
        robot_usd_dir: str | Path,
        envs_per_gpu: int = 8,
        render_workers: int = 2,
        slots_per_worker: int = 0,
        render_size: tuple[int, int] = (624, 352),
        aa_mode: str = "auto",
        startup_timeout_s: float = 240.0,
        rpc_timeout_s: float = 90.0,
        server_script: str | Path | None = None,
    ) -> None:
        self.phys_gpu_id = str(phys_gpu_id)
        self.isaac_python = Path(isaac_python)
        self.cache_dir = Path(cache_dir)
        self.workcell_usd = Path(workcell_usd)
        self.robot_usd_dir = Path(robot_usd_dir)
        self.envs_per_gpu = max(1, int(envs_per_gpu))
        self.render_workers = max(1, int(render_workers))
        self.slots_per_worker = (
            max(1, math.ceil(self.envs_per_gpu / self.render_workers))
            if int(slots_per_worker) <= 0
            else int(slots_per_worker)
        )
        self.render_size = (int(render_size[0]), int(render_size[1]))

        aa_norm = str(aa_mode).lower()
        if aa_norm == "auto":
            self.aa_mode = (
                "dlaa"
                if (self.render_workers * self.slots_per_worker >= self.envs_per_gpu)
                else "fxaa"
            )
        elif aa_norm in ("dlaa", "fxaa", "none"):
            self.aa_mode = aa_norm
        else:
            raise ValueError(f"Unsupported aa_mode={aa_mode!r}")

        self.startup_timeout_s = float(startup_timeout_s)
        self.rpc_timeout_s = float(rpc_timeout_s)
        self.server_script = (
            Path(server_script) if server_script is not None else _DEFAULT_SERVER_SCRIPT
        )
        self.asset_cache_dir = self.cache_dir / "asset_cache"
        self.asset_cache_dir.mkdir(parents=True, exist_ok=True)

        self._workers: list[_WorkerHandle] = []
        self._executor = ThreadPoolExecutor(
            max_workers=self.render_workers,
            thread_name_prefix=f"isaac_rtx_g{self.phys_gpu_id}",
        )
        self._closed = False

        try:
            self._spawn_workers()
            self._wait_for_workers_ready()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> IsaacRtxRendererPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _spawn_workers(self) -> None:
        parent_pid = os.getpid()
        for w in range(self.render_workers):
            worker_dir = self.cache_dir / f"gpu{self.phys_gpu_id}" / f"w{w}"
            _prepare_worker_dir(self.cache_dir, worker_dir)
            socket_addr = build_abstract_socket_address(parent_pid, self.phys_gpu_id, w)
            env = _build_worker_env(
                phys_gpu_id=self.phys_gpu_id,
                isaac_python=self.isaac_python,
                worker_dir=worker_dir,
            )
            cmd = [
                str(self.isaac_python),
                str(self.server_script),
                "--socket-addr",
                encode_cli_socket_address(socket_addr),
                "--phys-gpu-id",
                self.phys_gpu_id,
                "--workcell-usd",
                str(self.workcell_usd),
                "--robot-usd-dir",
                str(self.robot_usd_dir),
                "--render-width",
                str(self.render_size[0]),
                "--render-height",
                str(self.render_size[1]),
                "--slots-per-worker",
                str(self.slots_per_worker),
                "--aa-mode",
                self.aa_mode,
                "--portable-root",
                str(worker_dir / "kit-portable"),
            ]
            log_path = worker_dir / "server.log"
            log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception:
                log_fh.close()
                raise
            self._workers.append(
                _WorkerHandle(
                    worker_idx=w,
                    socket_addr=socket_addr,
                    worker_dir=worker_dir,
                    log_path=log_path,
                    log_fh=log_fh,
                    proc=proc,
                    sock=None,
                    lock=threading.Lock(),
                )
            )

    def _connect_and_ping_worker(self, worker: _WorkerHandle) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            ret = worker.proc.poll()
            if ret is not None:
                worker.log_fh.flush()
                tail = _read_log_tail(worker.log_path)
                raise RuntimeError(
                    f"Isaac RTX server worker {worker.worker_idx} (gpu={self.phys_gpu_id}) "
                    f"exited early with code {ret}.\n"
                    f"Log ({worker.log_path}):\n{tail}"
                )
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                remaining = max(1.0, deadline - time.monotonic())
                sock.settimeout(min(10.0, remaining))
                sock.connect(worker.socket_addr)
                send_message(sock, {"op": "ping"})
                header, _ = recv_message(sock)
                if header.get("status") != "ok":
                    raise RuntimeError(f"Unexpected ping reply: {header!r}")
                proto_ver = int(header.get("protocol_version", PROTOCOL_VERSION))
                if proto_ver != PROTOCOL_VERSION:
                    raise RuntimeError(
                        f"Protocol mismatch: client={PROTOCOL_VERSION}, server={proto_ver}"
                    )
                sock.settimeout(self.rpc_timeout_s)
                worker.sock = sock
                return
            except (ConnectionRefusedError, FileNotFoundError, ConnectionError, TimeoutError, OSError) as exc:
                last_err = exc
                sock.close()
                time.sleep(0.15)
            except Exception:
                sock.close()
                raise

        worker.log_fh.flush()
        tail = _read_log_tail(worker.log_path)
        raise TimeoutError(
            f"Timed out after {self.startup_timeout_s:.1f}s waiting for Isaac RTX worker "
            f"{worker.worker_idx} (gpu={self.phys_gpu_id}, last_err={last_err!r}).\n"
            f"Log ({worker.log_path}):\n{tail}"
        )

    def _wait_for_workers_ready(self) -> None:
        futures = [
            self._executor.submit(self._connect_and_ping_worker, worker)
            for worker in self._workers
        ]
        errors: list[Exception] = []
        for fut in futures:
            try:
                fut.result()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def _worker_render_batch(
        self,
        worker: _WorkerHandle,
        wire_items: list[dict[str, Any]],
    ) -> list[dict[str, np.ndarray]]:
        with worker.lock:
            if worker.sock is None:
                raise RuntimeError(f"Worker {worker.worker_idx} socket is not connected")
            try:
                worker.sock.settimeout(self.rpc_timeout_s)
                send_message(worker.sock, {"op": "render_batch", "items": wire_items})
                header, payload = recv_message(worker.sock)
            except Exception as exc:
                sock = worker.sock
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                worker.sock = None
                worker.log_fh.flush()
                tail = _read_log_tail(worker.log_path)
                ret = worker.proc.poll()
                raise RuntimeError(
                    f"Isaac RTX render_batch RPC failed on worker {worker.worker_idx} "
                    f"(gpu={self.phys_gpu_id}, exit_code={ret}): {type(exc).__name__}: {exc}\n"
                    f"Log ({worker.log_path}):\n{tail}"
                ) from exc

            if header.get("status") != "ok":
                err_msg = header.get("error", "unknown server error")
                tb = header.get("traceback", "")
                raise RuntimeError(
                    f"Isaac RTX server error on worker {worker.worker_idx} "
                    f"(gpu={self.phys_gpu_id}): {err_msg}\n{tb}"
                )
            return unpack_rgb_batch(header["items_meta"], payload)

    def render_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, np.ndarray]]:
        """Fan out FramePoseState requests across workers and reassemble in exact input order."""
        if self._closed:
            raise RuntimeError("IsaacRtxRendererPool is already closed")
        if not requests:
            return []

        buckets: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for orig_idx, req in enumerate(requests):
            slot_idx = int(req.get("slot_id", req.get("slot_idx", orig_idx)))
            worker_w = slot_idx % self.render_workers
            local_slot = (slot_idx // self.render_workers) % self.slots_per_worker
            wire_req = dict(req)
            wire_req["local_slot"] = local_slot
            buckets.setdefault(worker_w, []).append((orig_idx, wire_req))

        outputs: list[dict[str, np.ndarray] | None] = [None] * len(requests)

        if len(buckets) == 1:
            ((worker_w, indexed_items),) = buckets.items()
            wire_items = [it for _, it in indexed_items]
            worker_frames = self._worker_render_batch(self._workers[worker_w], wire_items)
            for (orig_idx, _), frames in zip(indexed_items, worker_frames):
                outputs[orig_idx] = frames
        else:
            future_map = {}
            for worker_w, indexed_items in buckets.items():
                wire_items = [it for _, it in indexed_items]
                fut = self._executor.submit(
                    self._worker_render_batch,
                    self._workers[worker_w],
                    wire_items,
                )
                future_map[fut] = indexed_items
            for fut, indexed_items in future_map.items():
                worker_frames = fut.result()
                for (orig_idx, _), frames in zip(indexed_items, worker_frames):
                    outputs[orig_idx] = frames

        return [out if out is not None else {} for out in outputs]

    def close(self) -> None:
        """Gracefully shut down all Isaac Sim RTX worker processes and clean up resources."""
        if self._closed:
            return
        self._closed = True

        # 1. Request clean shutdown over each connected socket (guarding worker.lock).
        for worker in self._workers:
            acquired = worker.lock.acquire(timeout=2.0)
            try:
                sock = worker.sock
                if sock is not None:
                    if acquired:
                        try:
                            sock.settimeout(5.0)
                            send_message(sock, {"op": "shutdown"})
                            recv_message(sock)
                        except Exception:
                            pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                    worker.sock = None
            finally:
                if acquired:
                    worker.lock.release()

        # 2. Wait for clean exit, escalating terminate() -> kill() if needed.
        for worker in self._workers:
            proc = worker.proc
            try:
                if proc.poll() is None:
                    proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                except Exception:
                    pass
            except Exception:
                pass
            finally:
                try:
                    worker.log_fh.close()
                except OSError:
                    pass

        self._workers.clear()
        self._executor.shutdown(wait=True)
