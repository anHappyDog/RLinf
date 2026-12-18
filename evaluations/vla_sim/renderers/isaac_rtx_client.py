# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Multi-process & multi-slot Isaac Sim 4.5 RTX renderer client pool.

Runs inside the policy / GPU worker process (Python 3.11) and communicates with ``W``
isolated ``isaac_rtx_server.py`` subprocesses (Python 3.10) over Linux abstract Unix sockets
(local mode) or direct TCP sockets launched over SSH (remote mode).
"""

from __future__ import annotations

import math
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, TextIO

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
                _seed_cache_subtree(
                    seed_portable_cache, worker_dir / "kit-portable" / "cache"
                )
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
        "MUJOCO_EGL_DEVICE_ID",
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


def _build_remote_launch_script(
    *,
    cache_dir: Path,
    worker_dir: Path,
    isaac_python: Path,
    server_script: Path,
    remote_host: str,
    port: int,
    rgpu: str,
    workcell_usd: Path,
    robot_usd_dir: Path,
    render_size: tuple[int, int],
    slots_per_worker: int,
    aa_mode: str,
    rlinf_root: Path = _RLINF_ROOT,
) -> str:
    """Build a self-contained bash script executed on the remote render host."""
    q = shlex.quote
    lines = [
        "set -euo pipefail",
        f"WDIR={q(str(worker_dir))}",
        f"CACHE_ROOT={q(str(cache_dir))}",
        f"ISAAC_PY={q(str(isaac_python))}",
        'mkdir -p "$WDIR/home" "$WDIR/tmp" "$WDIR/cache" "$WDIR/config" "$WDIR/data" '
        '"$WDIR/xdg-runtime" "$WDIR/kit-portable"',
        'chmod 700 "$WDIR/xdg-runtime"',
        'SEED_ROOT=""',
        'for cand in "$CACHE_ROOT/shader_seed" "$CACHE_ROOT/gpu2"; do',
        '  if [ -d "$cand" ] && [ "$cand" != "$WDIR" ] && '
        '{ [ -d "$cand/cache" ] || [ -d "$cand/kit-portable/cache" ]; }; then',
        '    SEED_ROOT="$cand"',
        "    break",
        "  fi",
        "done",
        'if [ -n "$SEED_ROOT" ]; then',
        '  if [ -d "$SEED_ROOT/cache" ] && [ -z "$(ls -A "$WDIR/cache" 2>/dev/null || true)" ]; then',
        '    TMP_SEED="$WDIR/.cache.seed_tmp.$$"',
        '    rm -rf "$TMP_SEED"',
        '    if cp -a "$SEED_ROOT/cache" "$TMP_SEED" 2>/dev/null; then',
        r'      find "$TMP_SEED" \( -name "*.lock" -o -name "*.lck" \) -delete 2>/dev/null || true',
        '      rm -rf "$WDIR/cache"',
        '      mv "$TMP_SEED" "$WDIR/cache"',
        "    else",
        '      rm -rf "$TMP_SEED"',
        "    fi",
        "  fi",
        '  if [ -d "$SEED_ROOT/kit-portable/cache" ] && '
        '[ -z "$(ls -A "$WDIR/kit-portable/cache" 2>/dev/null || true)" ]; then',
        '    TMP_SEED="$WDIR/kit-portable/.cache.seed_tmp.$$"',
        '    rm -rf "$TMP_SEED"',
        '    if cp -a "$SEED_ROOT/kit-portable/cache" "$TMP_SEED" 2>/dev/null; then',
        r'      find "$TMP_SEED" \( -name "*.lock" -o -name "*.lck" \) -delete 2>/dev/null || true',
        '      rm -rf "$WDIR/kit-portable/cache"',
        '      mv "$TMP_SEED" "$WDIR/kit-portable/cache"',
        "    else",
        '      rm -rf "$TMP_SEED"',
        "    fi",
        "  fi",
        "fi",
        'mkdir -p "$WDIR/cache" "$WDIR/cache/omni" "$WDIR/cache/cuda" "$WDIR/cache/warp" '
        '"$WDIR/kit-portable/cache"',
        'VENV_BIN="$(dirname "$ISAAC_PY")"',
        'VENV_ROOT="$(dirname "$VENV_BIN")"',
        'DEPS=""',
        'for d in "$VENV_ROOT"/lib/python*/site-packages/isaacsim/extscache/omni.gpu_foundation-*/bin/deps; do',
        '  if [ -d "$d" ]; then',
        '    DEPS="${DEPS:+${DEPS}:}$d"',
        "  fi",
        "done",
        "unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV "
        "MUJOCO_GL PYOPENGL_PLATFORM EGL_DEVICE_ID MUJOCO_EGL_DEVICE_ID",
        'export PATH="$VENV_BIN${PATH:+:$PATH}"',
        f"export PYTHONPATH={q(str(rlinf_root))}",
        'if [ -d "$CACHE_ROOT/driver_lib" ]; then',
        '  DEPS="$CACHE_ROOT/driver_lib${DEPS:+:$DEPS}"',
        "fi",
        'if [ -n "$DEPS" ]; then',
        '  export LD_LIBRARY_PATH="$DEPS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
        "fi",
        f"export CUDA_VISIBLE_DEVICES={q(str(rgpu))}",
        f"export VK_ICD_FILENAMES={q(_NVIDIA_VK_ICD)}",
        f"export VK_DRIVER_FILES={q(_NVIDIA_VK_ICD)}",
        'export DISPLAY=""',
        "export OMNI_KIT_ACCEPT_EULA=YES",
        "export PYTHONDONTWRITEBYTECODE=1",
        'export HOME="$WDIR/home"',
        'export TMPDIR="$WDIR/tmp"',
        'export XDG_CACHE_HOME="$WDIR/cache"',
        'export XDG_CONFIG_HOME="$WDIR/config"',
        'export XDG_DATA_HOME="$WDIR/data"',
        'export XDG_RUNTIME_DIR="$WDIR/xdg-runtime"',
        'export OMNI_CACHE_DIR="$WDIR/cache/omni"',
        'export CUDA_CACHE_PATH="$WDIR/cache/cuda"',
        'export WARP_CACHE_DIR="$WDIR/cache/warp"',
        (
            f'exec "$ISAAC_PY" -u {q(str(server_script))} '
            f"--tcp-host {q(remote_host)} "
            f"--tcp-port {int(port)} "
            f"--phys-gpu-id {q(str(rgpu))} "
            f"--workcell-usd {q(str(workcell_usd))} "
            f"--robot-usd-dir {q(str(robot_usd_dir))} "
            f"--render-width {int(render_size[0])} "
            f"--render-height {int(render_size[1])} "
            f"--slots-per-worker {int(slots_per_worker)} "
            f"--aa-mode {q(str(aa_mode))} "
            '--portable-root "$WDIR/kit-portable" '
            "--exit-on-stdin-eof"
        ),
    ]
    return "\n".join(lines)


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
    tcp_host: str = ""
    tcp_port: int = 0
    remote_gpu: str = ""
    remote_pid: int | None = None
    remote_pgid: int | None = None


class IsaacRtxRendererPool:
    """Pool of ``W`` parallel Isaac Sim 4.5 RTX renderer processes (local UDS or remote TCP)."""

    def __init__(
        self,
        *,
        phys_gpu_id: str | int,
        isaac_python: str | Path,
        cache_dir: str | Path,
        workcell_usd: str | Path,
        robot_usd_dir: str | Path,
        envs_per_gpu: int = 8,
        render_workers: int = 1,
        slots_per_worker: int = 0,
        render_size: tuple[int, int] = (624, 352),
        aa_mode: str = "auto",
        startup_timeout_s: float = 240.0,
        rpc_timeout_s: float = 90.0,
        server_script: str | Path | None = None,
        remote_ssh: str = "",
        remote_ssh_port: int = 22,
        remote_host: str = "",
        remote_gpus: Sequence[str | int] = (),
        remote_port_base: int = 29200,
        remote_ssh_tunnel: bool = False,
        asset_cache_dir: str | Path | None = None,
        pipeline_waves: int = 1,
    ) -> None:
        self.phys_gpu_id = str(phys_gpu_id)
        self.isaac_python = Path(isaac_python)
        self.cache_dir = Path(cache_dir)
        self.workcell_usd = Path(workcell_usd)
        self.robot_usd_dir = Path(robot_usd_dir)
        self.envs_per_gpu = max(1, int(envs_per_gpu))
        self.pipeline_waves = 2 if int(pipeline_waves) == 2 else 1

        remote_ssh_norm = str(remote_ssh).strip()
        remote_host_norm = str(remote_host).strip()
        raw_remote_gpus = [str(g).strip() for g in remote_gpus]
        any_remote = (
            bool(remote_ssh_norm) or bool(remote_host_norm) or bool(raw_remote_gpus)
        )
        if any_remote:
            if not (remote_ssh_norm and remote_host_norm and raw_remote_gpus):
                raise ValueError(
                    "Remote Isaac RTX mode requires remote_ssh, remote_host, and remote_gpus "
                    "to all be non-empty "
                    f"(got remote_ssh={remote_ssh!r}, remote_host={remote_host!r}, "
                    f"remote_gpus={remote_gpus!r})"
                )
            norm_remote_gpus: list[str] = []
            seen_gpus: set[str] = set()
            for raw_g in raw_remote_gpus:
                if not raw_g:
                    raise ValueError(
                        f"remote_gpus contains empty GPU ID: {remote_gpus!r}"
                    )
                try:
                    gpu_int = int(raw_g)
                except ValueError as exc:
                    raise ValueError(
                        f"remote_gpus entries must be non-negative integer GPU IDs, got {raw_g!r}"
                    ) from exc
                if gpu_int < 0:
                    raise ValueError(
                        f"remote_gpus entries must be non-negative integer GPU IDs, got {raw_g!r}"
                    )
                canon = str(gpu_int)
                if canon in seen_gpus:
                    raise ValueError(
                        f"Duplicate GPU ID {canon!r} in remote_gpus={remote_gpus!r}"
                    )
                seen_gpus.add(canon)
                norm_remote_gpus.append(canon)

            ssh_port_int = int(remote_ssh_port)
            if not (1 <= ssh_port_int <= 65535):
                raise ValueError(
                    f"remote_ssh_port must be in [1, 65535], got {remote_ssh_port}"
                )

            workers_per_gpu = int(render_workers)
            if not (1 <= workers_per_gpu <= 16):
                raise ValueError(
                    f"Remote mode requires 1 <= render_workers (workers_per_gpu) <= 16, "
                    f"got {render_workers}"
                )

            port_base_int = int(remote_port_base)
            for rgpu in norm_remote_gpus:
                for local_w in range(workers_per_gpu):
                    port = port_base_int + int(rgpu) * 16 + local_w
                    if not (1 <= port <= 65535):
                        raise ValueError(
                            f"Computed remote TCP port {port} out of range [1, 65535] "
                            f"(remote_port_base={port_base_int}, rgpu={rgpu}, local_w={local_w})"
                        )

            self.is_remote = True
            self.remote_ssh = remote_ssh_norm
            self.remote_ssh_port = ssh_port_int
            self.remote_host = remote_host_norm
            self.remote_gpus = tuple(norm_remote_gpus)
            self.remote_port_base = port_base_int
            self.remote_ssh_tunnel = bool(remote_ssh_tunnel)
            self.workers_per_gpu = workers_per_gpu
            self.render_workers = len(self.remote_gpus) * self.workers_per_gpu
        else:
            self.is_remote = False
            self.remote_ssh = ""
            self.remote_ssh_port = int(remote_ssh_port)
            self.remote_host = ""
            self.remote_gpus = ()
            self.remote_port_base = int(remote_port_base)
            self.remote_ssh_tunnel = False
            self.workers_per_gpu = max(1, int(render_workers))
            self.render_workers = self.workers_per_gpu

        self.slots_per_worker = (
            max(1, math.ceil(self.envs_per_gpu / self.render_workers))
            if int(slots_per_worker) <= 0
            else int(slots_per_worker)
        )
        self.render_size = (int(render_size[0]), int(render_size[1]))

        aa_norm = str(aa_mode).lower()
        if aa_norm == "auto":
            # Default to FXAA (zero temporal history) rather than DLAA: Isaac Sim 4.5
            # DLAA maintains a multi-frame temporal ring across multi-camera Hydra slots
            # that causes 1-chunk stale/ghosted frames at n_renders=3, whereas FXAA is
            # single-frame fresh and faster.
            self.aa_mode = "fxaa"
        elif aa_norm in ("dlaa", "fxaa", "none"):
            self.aa_mode = aa_norm
        else:
            raise ValueError(f"Unsupported aa_mode={aa_mode!r}")

        self.startup_timeout_s = float(startup_timeout_s)
        self.rpc_timeout_s = float(rpc_timeout_s)
        self.server_script = (
            Path(server_script) if server_script is not None else _DEFAULT_SERVER_SCRIPT
        )
        self.asset_cache_dir = (
            Path(asset_cache_dir)
            if asset_cache_dir is not None
            else (self.cache_dir / "asset_cache")
        )
        self.asset_cache_dir.mkdir(parents=True, exist_ok=True)
        self._asset_probe_path: Path | None = None
        self._asset_probe_ephemeral: bool = False

        self._workers: list[_WorkerHandle] = []
        self._executor = ThreadPoolExecutor(
            max_workers=self.render_workers,
            thread_name_prefix=f"isaac_rtx_g{self.phys_gpu_id}",
        )
        self._closed = False

        try:
            if self.is_remote:
                if self.remote_ssh_tunnel:
                    synced_meshes = sorted(self.asset_cache_dir.glob("*.npz"))
                    if synced_meshes:
                        self._asset_probe_path = synced_meshes[0]
                        self._asset_probe_ephemeral = False
                else:
                    probe_path = (
                        self.asset_cache_dir
                        / f".rtx_asset_probe_{os.getpid()}_{id(self)}_{time.time_ns()}.tmp"
                    )
                    probe_path.write_text("ok\n", encoding="utf-8")
                    self._asset_probe_path = probe_path
                    self._asset_probe_ephemeral = True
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
        if self.is_remote:
            self._spawn_remote_workers()
            return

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
                "--exit-on-stdin-eof",
            ]
            log_path = worker_dir / "server.log"
            log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.PIPE,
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

    def _spawn_remote_workers(self) -> None:
        worker_idx = 0
        # Interleave across physical remote GPUs first so even partial/tail slot waves
        # spread across distinct GPUs under slot_idx % self.render_workers.
        for local_w in range(self.workers_per_gpu):
            for rgpu in self.remote_gpus:
                port = self.remote_port_base + int(rgpu) * 16 + local_w
                worker_dir = self.cache_dir / f"remote_gpu{rgpu}" / f"w{local_w}"
                worker_dir.mkdir(parents=True, exist_ok=True)
                remote_script = _build_remote_launch_script(
                    cache_dir=self.cache_dir,
                    worker_dir=worker_dir,
                    isaac_python=self.isaac_python,
                    server_script=self.server_script,
                    remote_host=self.remote_host,
                    port=port,
                    rgpu=rgpu,
                    workcell_usd=self.workcell_usd,
                    robot_usd_dir=self.robot_usd_dir,
                    render_size=self.render_size,
                    slots_per_worker=self.slots_per_worker,
                    aa_mode=self.aa_mode,
                )
                ssh_cmd = [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=15",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    *(
                        [
                            "-o",
                            "ExitOnForwardFailure=yes",
                            "-o",
                            "Compression=no",
                            "-L",
                            f"127.0.0.1:{port}:{self.remote_host}:{port}",
                        ]
                        if self.remote_ssh_tunnel
                        else []
                    ),
                    "-p",
                    str(self.remote_ssh_port),
                    "--",
                    self.remote_ssh,
                    f"setsid -w bash -c {shlex.quote(remote_script)}",
                ]
                log_path = worker_dir / "server.log"
                log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
                try:
                    proc = subprocess.Popen(
                        ssh_cmd,
                        stdin=subprocess.PIPE,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                    )
                except Exception:
                    log_fh.close()
                    raise
                self._workers.append(
                    _WorkerHandle(
                        worker_idx=worker_idx,
                        socket_addr="",
                        worker_dir=worker_dir,
                        log_path=log_path,
                        log_fh=log_fh,
                        proc=proc,
                        sock=None,
                        lock=threading.Lock(),
                        tcp_host="127.0.0.1"
                        if self.remote_ssh_tunnel
                        else self.remote_host,
                        tcp_port=port,
                        remote_gpu=rgpu,
                    )
                )
                worker_idx += 1

    def _connect_and_ping_worker(self, worker: _WorkerHandle) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: Exception | None = None
        use_tcp = worker.tcp_port > 0
        gpu_label = worker.remote_gpu if use_tcp else self.phys_gpu_id
        endpoint_desc = (
            f"tcp={worker.tcp_host}:{worker.tcp_port}, gpu={gpu_label}"
            if use_tcp
            else f"gpu={gpu_label}"
        )
        while time.monotonic() < deadline:
            ret = worker.proc.poll()
            if ret is not None:
                worker.log_fh.flush()
                tail = _read_log_tail(worker.log_path)
                raise RuntimeError(
                    f"Isaac RTX server worker {worker.worker_idx} ({endpoint_desc}) "
                    f"exited early with code {ret}.\n"
                    f"Log ({worker.log_path}):\n{tail}"
                )
            if use_tcp:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            else:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                remaining = max(1.0, deadline - time.monotonic())
                sock.settimeout(min(10.0, remaining))
                if use_tcp:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.connect((worker.tcp_host, worker.tcp_port))
                else:
                    sock.connect(worker.socket_addr)
                ping_req: dict[str, Any] = {"op": "ping"}
                if self._asset_probe_path is not None:
                    ping_req["asset_probe_path"] = str(self._asset_probe_path)
                send_message(sock, ping_req)
                header, _ = recv_message(sock)
                if header.get("status") != "ok":
                    raise RuntimeError(f"Unexpected ping reply: {header!r}")
                if header.get("pid") is not None:
                    worker.remote_pid = int(header["pid"])
                if header.get("pgid") is not None:
                    worker.remote_pgid = int(header["pgid"])
                elif worker.remote_pid is not None:
                    worker.remote_pgid = worker.remote_pid
                proto_ver = int(header.get("protocol_version", PROTOCOL_VERSION))
                if proto_ver != PROTOCOL_VERSION:
                    raise RuntimeError(
                        f"Protocol mismatch: client={PROTOCOL_VERSION}, server={proto_ver}"
                    )
                if self._asset_probe_path is not None and not header.get(
                    "probe_ok", False
                ):
                    raise RuntimeError(
                        f"Remote Isaac RTX worker {worker.worker_idx} ({endpoint_desc}) "
                        f"failed shared-storage probe for {self._asset_probe_path}; "
                        "verify asset_cache_dir is mounted and readable on the remote host."
                    )
                sock.settimeout(self.rpc_timeout_s)
                worker.sock = sock
                return
            except (
                ConnectionRefusedError,
                FileNotFoundError,
                ConnectionError,
                TimeoutError,
                OSError,
            ) as exc:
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
            f"{worker.worker_idx} ({endpoint_desc}, last_err={last_err!r}).\n"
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
                raise RuntimeError(
                    f"Worker {worker.worker_idx} socket is not connected"
                )
            gpu_label = worker.remote_gpu or self.phys_gpu_id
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
                    f"(gpu={gpu_label}, exit_code={ret}): {type(exc).__name__}: {exc}\n"
                    f"Log ({worker.log_path}):\n{tail}"
                ) from exc

            if header.get("status") != "ok":
                err_msg = header.get("error", "unknown server error")
                tb = header.get("traceback", "")
                raise RuntimeError(
                    f"Isaac RTX server error on worker {worker.worker_idx} "
                    f"(gpu={gpu_label}): {err_msg}\n{tb}"
                )
            return unpack_rgb_batch(header["items_meta"], payload)

    def _map_slot(self, slot_idx: int) -> tuple[int, int]:
        """Map global ``slot_idx`` to ``(worker_idx, local_slot)``.

        When 2-wave pipelining is active with an even ``workers_per_gpu >= 2``,
        map Wave 0 slots ``[0, half)`` onto workers ``[0, W/2)`` and Wave 1
        slots ``[half, envs_per_gpu)`` onto workers ``[W/2, W)`` so each worker
        only renders slots belonging to the active wave while every wave spans
        all remote GPUs.
        """
        if (
            self.pipeline_waves == 2
            and self.workers_per_gpu >= 2
            and self.workers_per_gpu % 2 == 0
            and self.envs_per_gpu >= 2
        ):
            half_envs = self.envs_per_gpu // 2
            half_workers = self.render_workers // 2
            if slot_idx < half_envs:
                worker_w = slot_idx % half_workers
                local_slot = (slot_idx // half_workers) % self.slots_per_worker
            else:
                rel = slot_idx - half_envs
                worker_w = half_workers + (rel % half_workers)
                local_slot = (rel // half_workers) % self.slots_per_worker
            return worker_w, local_slot
        worker_w = slot_idx % self.render_workers
        local_slot = (slot_idx // self.render_workers) % self.slots_per_worker
        return worker_w, local_slot

    def render_batch(
        self, requests: list[dict[str, Any]]
    ) -> list[dict[str, np.ndarray]]:
        """Fan out FramePoseState requests across workers and reassemble in exact input order."""
        if self._closed:
            raise RuntimeError("IsaacRtxRendererPool is already closed")
        if not requests:
            return []

        buckets: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for orig_idx, req in enumerate(requests):
            slot_idx = int(req.get("slot_id", req.get("slot_idx", orig_idx)))
            worker_w, local_slot = self._map_slot(slot_idx)
            wire_req = dict(req)
            wire_req["local_slot"] = local_slot
            buckets.setdefault(worker_w, []).append((orig_idx, wire_req))

        outputs: list[dict[str, np.ndarray] | None] = [None] * len(requests)

        if len(buckets) == 1:
            ((worker_w, indexed_items),) = buckets.items()
            wire_items = [it for _, it in indexed_items]
            worker_frames = self._worker_render_batch(
                self._workers[worker_w], wire_items
            )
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

    def _remote_kill_pgid(self, pgid: int, signal_cmd: str) -> None:
        if not self.remote_ssh or pgid <= 0:
            return
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-p",
            str(self.remote_ssh_port),
            "--",
            self.remote_ssh,
            signal_cmd,
        ]
        try:
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
        except Exception:
            pass

    def close(self) -> None:
        """Gracefully shut down all Isaac Sim RTX worker processes and clean up resources."""
        if self._closed:
            return
        self._closed = True

        # 1. Request clean shutdown over each connected socket (guarding worker.lock)
        #    and close the client socket.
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
                    else:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                    worker.sock = None
            finally:
                if acquired:
                    worker.lock.release()

        # 2. Close worker stdin pipes so --exit-on-stdin-eof triggers across all workers.
        for worker in self._workers:
            stdin = worker.proc.stdin
            if stdin is not None:
                try:
                    stdin.close()
                except OSError:
                    pass

        # 3. Wait for clean exit (shared 10s budget across parallel workers), escalating if needed.
        wait_deadline = time.monotonic() + 10.0
        for worker in self._workers:
            proc = worker.proc
            try:
                if proc.poll() is None:
                    remaining = max(0.1, wait_deadline - time.monotonic())
                    proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                if (
                    self.is_remote
                    and worker.remote_pgid is not None
                    and worker.remote_pgid > 0
                ):
                    pgid = int(worker.remote_pgid)
                    self._remote_kill_pgid(
                        pgid, f"kill -TERM -- -{pgid} 2>/dev/null || true"
                    )
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self._remote_kill_pgid(
                            pgid, f"kill -KILL -- -{pgid} 2>/dev/null || true"
                        )
                        try:
                            proc.wait(timeout=3.0)
                        except Exception:
                            pass
                if proc.poll() is None:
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
            else:
                # If remote SSH exited non-zero and we recorded a PGID, ensure no remote orphan survives.
                if (
                    self.is_remote
                    and proc.poll() not in (None, 0)
                    and worker.remote_pgid is not None
                    and worker.remote_pgid > 0
                ):
                    pgid = int(worker.remote_pgid)
                    self._remote_kill_pgid(
                        pgid,
                        f"kill -TERM -- -{pgid} 2>/dev/null && sleep 1 && "
                        f"kill -KILL -- -{pgid} 2>/dev/null || true",
                    )
            finally:
                try:
                    worker.log_fh.close()
                except OSError:
                    pass

        if self._asset_probe_path is not None:
            if self._asset_probe_ephemeral:
                try:
                    if self._asset_probe_path.exists():
                        self._asset_probe_path.unlink()
                except OSError:
                    pass
            self._asset_probe_path = None
            self._asset_probe_ephemeral = False

        self._workers.clear()
        self._executor.shutdown(wait=True)
