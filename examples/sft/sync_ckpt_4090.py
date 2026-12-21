#!/usr/bin/env python3
"""Maintainable CLI for bit-exact checkpoint delta packing, BJD/NXB -> 4090 NVMe transfer, assembly, and local RETAIN merge.

Subcommands:
  pack          Pack a checkpoint into a bit-exact lossless delta bundle (shuf_xor_zstd_u8 / sparse_rows / raw).
  assemble      Reconstruct a checkpoint from a delta bundle onto 4090 NVMe + /home symlink mirror with 667/667 SHA256 verification.
  build-retain  Build a local 146/667 LM-only RETAIN merge directly onto 4090 NVMe + /home symlink mirror (0 network transfer).
  transfer      Orchestrate pipelined pack + multi-stream BJD pull + multi-lane 4090 push + remote NVMe assembly (+ optional RETAIN).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_BASE_DIR = Path("/mnt/public/daibo")
DEFAULT_NXB_BASE_SAFETENSORS = (
    DEFAULT_BASE_DIR / "models/pi05_base_official_h16/model.safetensors"
)
DEFAULT_4090_BASE_SAFETENSORS = Path(
    "/home/infini/daibo/models/pi05_base_pytorch/model.safetensors"
)
DEFAULT_4090_NVME_ROOT = Path("/var/tmp/fr3_models_nvme")
DEFAULT_4090_HOME_MODELS_ROOT = Path("/home/infini/daibo/pickup/models")
DEFAULT_4090_EVAL_FR3 = Path("/home/infini/daibo/pickup/evaluations/eval_fr3.py")

DEFAULT_BJD_HOST = "root@117.74.66.77"
DEFAULT_BJD_PORTS = (40723, 44021, 43034)
DEFAULT_BJD_PYTHON = (
    "/mnt/public/daibo/runtime/franka_sft_official_20261106/venv/bin/python"
)
DEFAULT_NXB_PYTHON = (
    "/mnt/public/daibo/runtime/franka_sft_official_20261106/venv/bin/python"
)
DEFAULT_4090_PYTHON = "/home/infini/daibo/runtime/venv/bin/python"
DEFAULT_4090_SSH_HOST = "infini@127.0.0.1"
DEFAULT_4090_SSH_PORT = 2222
DEFAULT_4090_STAGE_ROOT = PurePosixPath("/var/tmp/.ckpt_4090_sync")
DEFAULT_BJD_STAGE_ROOT = PurePosixPath(
    "/mnt/public/daibo/pickup/models/.delta_sync_stage"
)
DEFAULT_LOCAL_WORK_DIR = Path("/mnt/public/daibo/pickup/models/.delta_sync_work")

SPARSE_MIN_NUMEL = 10_000_000
SPARSE_MAX_ROW_FRAC = 0.25
SHUF_MIN_BYTES = 65_536
PACK_FORMAT = "batch1_delta_v2"
SMALL_PACK_FILES = (
    "manifest.json",
    "CHECKPOINT_COMPLETE.json",
    "canonical_qtarget.json",
    "train_config.pkl",
    "DELTA_SHA256SUMS",
)
TRANSFER_BLOCK = 4 * 1024 * 1024
STATUS_LOCK = threading.Lock()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def atomic_publish_dir(tmp_dir: Path, out_dir: Path) -> None:
    if out_dir.exists():
        old_dir = out_dir.parent / f".{out_dir.name}.old.{os.getpid()}.{time.time_ns()}"
        os.replace(out_dir, old_dir)
        os.replace(tmp_dir, out_dir)
        shutil.rmtree(old_dir, ignore_errors=True)
    else:
        os.replace(tmp_dir, out_dir)


def _ensure_rlinf_on_syspath() -> None:
    candidates = [
        Path(__file__).resolve().parents[2],
        Path("/mnt/public/daibo/runtime/franka_sft_official_20261106/overlay"),
        Path("/mnt/public/daibo/pickup/rlinf"),
        Path("/home/infini/daibo/pickup/rlinf"),
        Path("/home/infini/daibo/code/openpi/src"),
        Path("/home/infini/daibo/code/openpi/packages/openpi-client/src"),
    ]
    for p in reversed(candidates):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _import_ml_deps() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    _ensure_rlinf_on_syspath()
    import numpy as np
    import safetensors.torch
    import torch

    try:
        import zstandard as zstd
    except ImportError:
        zstd = None

    from rlinf.models.embodiment.openpi.checkpoint import (
        _convert_official_openpi_keys,
        _normalize_state_dict,
    )
    from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict

    return (
        np,
        safetensors.torch,
        torch,
        zstd,
        _convert_official_openpi_keys,
        _normalize_state_dict,
        as_state_dict,
    )


def _dtype_map(torch: Any) -> dict[str, Any]:
    return {
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float16": torch.float16,
        "torch.int64": torch.int64,
        "torch.int32": torch.int32,
        "torch.bool": torch.bool,
        "torch.uint8": torch.uint8,
    }


def tensor_sha256(t: Any, torch: Any) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def load_base_sd(
    path: Path, st_torch: Any, convert_keys: Any, norm_sd: Any
) -> dict[str, Any]:
    raw = st_torch.load_file(str(path), device="cpu")
    sd = convert_keys(norm_sd(raw), str(path))
    del raw
    return sd


def load_pt_sd(
    path: Path, torch: Any, as_state_dict: Any, *, mmap: bool = False
) -> dict[str, Any]:
    if mmap:
        raw = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = as_state_dict(raw)
    if sd is not raw:
        del raw
    return sd


def is_lm_only_key(k: str) -> bool:
    """Exact 146-key LM-only predicate matching common_ae.is_vlm_key(k) and not k.startswith('img.')."""
    if k.startswith("img."):
        return False
    if k in ("llm.embedder.embedding.weight", "llm.final_norms.0.scale"):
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


def encode_tensor_lossless(
    t_tgt: Any,
    t_base_ref: Any | None,
    *,
    np: Any,
    torch: Any,
    zstd: Any,
) -> tuple[dict[str, object], int, int]:
    """Encode a tensor losslessly against t_base_ref using uint8 tensors (zero pickle bloat)."""
    t_cpu = t_tgt.detach().cpu().contiguous()
    raw_bytes = t_cpu.numel() * t_cpu.element_size()

    if t_base_ref is not None and t_base_ref.shape == t_cpu.shape:
        t_b = t_base_ref.detach().cpu().to(dtype=t_cpu.dtype).contiguous()

        if t_cpu.ndim == 2 and t_cpu.numel() >= SPARSE_MIN_NUMEL:
            row_diff = (t_cpu != t_b).any(dim=1)
            changed = int(row_diff.sum().item())
            if changed == 0:
                return {"enc": "base_identical"}, raw_bytes, 0
            if changed < t_cpu.shape[0] * SPARSE_MAX_ROW_FRAC:
                indices = (
                    torch.nonzero(row_diff, as_tuple=False)
                    .squeeze(1)
                    .to(dtype=torch.int32)
                    .contiguous()
                )
                rows = t_cpu.index_select(0, indices.to(dtype=torch.int64)).contiguous()
                enc_bytes = (
                    indices.numel() * indices.element_size()
                    + rows.numel() * rows.element_size()
                )
                return (
                    {
                        "enc": "sparse_rows",
                        "indices": indices,
                        "rows": rows,
                        "shape": list(t_cpu.shape),
                        "dtype": str(t_cpu.dtype),
                    },
                    raw_bytes,
                    enc_bytes,
                )

        elem_size = t_cpu.element_size()
        if raw_bytes >= SHUF_MIN_BYTES and elem_size > 1:
            tgt_u8 = t_cpu.view(torch.uint8).numpy().reshape(-1)
            base_u8 = t_b.view(torch.uint8).numpy().reshape(-1)
            xor_u8 = np.bitwise_xor(tgt_u8, base_u8)
            shuf = np.ascontiguousarray(xor_u8.reshape(-1, elem_size).T).tobytes()
            if zstd is not None:
                cctx = zstd.ZstdCompressor(level=3)
                comp = cctx.compress(shuf)
                enc_name = "shuf_xor_zstd_u8"
            else:
                comp = zlib.compress(shuf, level=1)
                enc_name = "shuf_xor_zlib_u8"
            if len(comp) < int(raw_bytes * 0.96):
                z_tensor = torch.from_numpy(np.frombuffer(comp, dtype=np.uint8).copy())
                return (
                    {
                        "enc": enc_name,
                        "z_u8": z_tensor,
                        "elem_size": elem_size,
                        "shape": list(t_cpu.shape),
                        "dtype": str(t_cpu.dtype),
                    },
                    raw_bytes,
                    len(comp),
                )

    return {"enc": "raw", "t": t_cpu.clone()}, raw_bytes, raw_bytes


def decode_tensor_lossless(
    entry: dict[str, object] | Any,
    t_base_ref: Any | None,
    target_dtype: Any,
    target_shape: list[int],
    *,
    np: Any,
    torch: Any,
    zstd: Any,
) -> Any:
    if isinstance(entry, torch.Tensor):
        return entry.detach().cpu().to(dtype=target_dtype).contiguous().clone()

    enc = str(entry["enc"])
    if enc == "raw":
        t = entry["t"]
        assert isinstance(t, torch.Tensor)
        return t.detach().cpu().to(dtype=target_dtype).contiguous().clone()

    if enc == "base_identical":
        assert t_base_ref is not None
        return t_base_ref.detach().cpu().to(dtype=target_dtype).contiguous().clone()

    if enc == "sparse_rows":
        assert t_base_ref is not None
        out = t_base_ref.detach().cpu().to(dtype=target_dtype).contiguous().clone()
        indices = entry["indices"]
        rows = entry["rows"]
        assert isinstance(indices, torch.Tensor) and isinstance(rows, torch.Tensor)
        out.index_copy_(0, indices.to(dtype=torch.int64), rows.to(dtype=target_dtype))
        return out

    if enc in ("shuf_xor_zstd_u8", "shuf_xor_zlib_u8", "shuf_xor_zlib"):
        assert t_base_ref is not None
        elem_size = int(entry["elem_size"])
        if enc == "shuf_xor_zstd_u8":
            if zstd is None:
                raise RuntimeError("zstandard is required to decode shuf_xor_zstd_u8")
            z_t = entry["z_u8"]
            assert isinstance(z_t, torch.Tensor)
            shuf_bytes = zstd.ZstdDecompressor().decompress(
                z_t.detach().cpu().contiguous().numpy().tobytes()
            )
        elif enc == "shuf_xor_zlib_u8":
            z_t = entry["z_u8"]
            assert isinstance(z_t, torch.Tensor)
            shuf_bytes = zlib.decompress(
                z_t.detach().cpu().contiguous().numpy().tobytes()
            )
        else:
            z = entry["z"]
            assert isinstance(z, (bytes, bytearray))
            shuf_bytes = zlib.decompress(z)

        shuf_u8 = np.frombuffer(shuf_bytes, dtype=np.uint8).reshape(elem_size, -1)
        xor_u8 = np.ascontiguousarray(shuf_u8.T).reshape(-1)
        t_b = t_base_ref.detach().cpu().to(dtype=target_dtype).contiguous()
        base_u8 = t_b.view(torch.uint8).numpy().reshape(-1)
        if xor_u8.size != base_u8.size:
            raise AssertionError(
                f"Decoded byte length {xor_u8.size} != base {base_u8.size}"
            )
        restored_u8 = np.bitwise_xor(xor_u8, base_u8)
        return (
            torch.from_numpy(restored_u8.copy())
            .view(target_dtype)
            .reshape(target_shape)
            .contiguous()
        )

    raise ValueError(f"Unsupported tensor encoding: {enc!r}")


def pack_already_verified(out_dir: Path) -> bool:
    sums = out_dir / "DELTA_SHA256SUMS"
    if not sums.is_file():
        return False
    res = subprocess.run(
        ["sha256sum", "-c", "DELTA_SHA256SUMS"],
        cwd=str(out_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return res.returncode == 0


def _is_valid_complete_payload(payload: object) -> bool:
    return isinstance(payload, dict) and (
        "actor_path" in payload or "global_step" in payload or "completed_at" in payload
    )


def pack_checkpoint(
    dest_name: str,
    ckpt_dir: Path,
    base_safetensors: Path,
    out_dir: Path,
    ref_vlm_pt: Path | None = None,
    workers: int = 16,
    require_complete: bool = False,
) -> None:
    cc_src = ckpt_dir / "CHECKPOINT_COMPLETE.json"
    if require_complete:
        if not cc_src.is_file():
            raise FileNotFoundError(
                f"Missing real CHECKPOINT_COMPLETE.json in {ckpt_dir} (--require-complete enforced)"
            )
        try:
            cc_payload = json.loads(cc_src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid CHECKPOINT_COMPLETE.json in {ckpt_dir}: {exc}"
            ) from exc
        if not _is_valid_complete_payload(cc_payload):
            raise ValueError(
                f"Malformed CHECKPOINT_COMPLETE.json in {ckpt_dir}: {cc_payload!r}"
            )

    if pack_already_verified(out_dir):
        print(f"[pack] Already verified: {out_dir}", flush=True)
        return

    np, st_torch, torch, zstd, convert_keys, norm_sd, as_state_dict = _import_ml_deps()
    t0 = time.monotonic()
    weights_path = ckpt_dir / "actor/model_state_dict/full_weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    print(
        f"[pack] Packing {dest_name} from {ckpt_dir} (ref={ref_vlm_pt}, zstd={zstd is not None})",
        flush=True,
    )

    sd_base = load_base_sd(base_safetensors, st_torch, convert_keys, norm_sd)
    sd_ref = (
        load_pt_sd(ref_vlm_pt, torch, as_state_dict) if ref_vlm_pt is not None else None
    )
    target_sd = load_pt_sd(weights_path, torch, as_state_dict)
    all_keys_order = list(target_sd.keys())

    if set(all_keys_order) != set(sd_base.keys()):
        raise AssertionError(
            f"Key mismatch between target ({len(all_keys_order)}) and base ({len(sd_base)}) for {ckpt_dir}"
        )

    def _work(
        k: str,
        *,
        _target_sd: dict[str, Any] = target_sd,
        _sd_base: dict[str, Any] = sd_base,
        _sd_ref: dict[str, Any] | None = sd_ref,
    ) -> tuple[str, dict[str, object], str, dict[str, object] | None, int, int]:
        t_tgt = _target_sd[k]
        t_b = _sd_base[k].to(dtype=t_tgt.dtype)
        meta = {
            "sha256": tensor_sha256(t_tgt, torch),
            "shape": list(t_tgt.shape),
            "dtype": str(t_tgt.dtype),
        }
        if t_tgt.shape == t_b.shape and torch.equal(t_tgt, t_b):
            return k, meta, "frozen_base", None, 0, 0
        if _sd_ref is not None and k in _sd_ref:
            t_r = _sd_ref[k].to(dtype=t_tgt.dtype)
            if t_tgt.shape == t_r.shape and torch.equal(t_tgt, t_r):
                return k, meta, "frozen_ref", None, 0, 0
        entry, raw_b, enc_b = encode_tensor_lossless(
            t_tgt, t_b, np=np, torch=torch, zstd=zstd
        )
        if entry.get("enc") == "base_identical":
            return k, meta, "frozen_base", None, 0, 0
        return k, meta, "delta", entry, raw_b, enc_b

    key_hashes: dict[str, dict[str, object]] = {}
    delta_sd: dict[str, dict[str, object]] = {}
    delta_keys: list[str] = []
    frozen_base_keys: list[str] = []
    frozen_ref_keys: list[str] = []
    enc_counts: dict[str, int] = {}
    total_raw = 0
    total_enc = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, meta, kind, entry, raw_b, enc_b in pool.map(_work, all_keys_order):
            key_hashes[k] = meta
            if kind == "frozen_base":
                frozen_base_keys.append(k)
            elif kind == "frozen_ref":
                frozen_ref_keys.append(k)
            else:
                assert entry is not None
                total_raw += raw_b
                total_enc += enc_b
                delta_sd[k] = entry
                delta_keys.append(k)
                enc = str(entry["enc"])
                enc_counts[enc] = enc_counts.get(enc, 0) + 1
    del _work

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}.{time.time_ns()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        delta_path = tmp_dir / "delta_weights.pt"
        torch.save(delta_sd, str(delta_path))

        cc_src = ckpt_dir / "CHECKPOINT_COMPLETE.json"
        if cc_src.is_file():
            shutil.copy2(cc_src, tmp_dir / "CHECKPOINT_COMPLETE.json")
        else:
            receipt = {"completed_at": now_utc(), "actor_path": str(ckpt_dir / "actor")}
            (tmp_dir / "CHECKPOINT_COMPLETE.json").write_text(
                json.dumps(receipt, indent=2) + "\n"
            )

        asset_hashes: dict[str, str] = {}
        for fname in ("canonical_qtarget.json", "train_config.pkl"):
            src = ckpt_dir / "actor/upstream_assets" / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing {src}")
            shutil.copy2(src, tmp_dir / fname)
            asset_hashes[fname] = file_sha256(src)

        source_weights_sha = file_sha256(weights_path)
        manifest = {
            "format": PACK_FORMAT,
            "packed_at": now_utc(),
            "dest_name": dest_name,
            "source_ckpt": str(ckpt_dir),
            "source_weights_bytes": weights_path.stat().st_size,
            "source_weights_file_sha256": source_weights_sha,
            "ref_vlm_pt": str(ref_vlm_pt) if ref_vlm_pt is not None else None,
            "total_keys": len(all_keys_order),
            "all_keys_order": all_keys_order,
            "delta_keys": delta_keys,
            "frozen_base_keys": frozen_base_keys,
            "frozen_ref_keys": frozen_ref_keys,
            "enc_counts": enc_counts,
            "raw_delta_bytes": total_raw,
            "encoded_payload_bytes": total_enc,
            "delta_weights_bytes": delta_path.stat().st_size,
            "asset_file_sha256": asset_hashes,
            "key_hashes": key_hashes,
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        pack_files = (
            "delta_weights.pt",
            "manifest.json",
            "CHECKPOINT_COMPLETE.json",
            "canonical_qtarget.json",
            "train_config.pkl",
        )
        sums = "".join(f"{file_sha256(tmp_dir / fn)}  {fn}\n" for fn in pack_files)
        (tmp_dir / "DELTA_SHA256SUMS").write_text(sums)
        atomic_publish_dir(tmp_dir, out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    print(
        f"[pack] Published {out_dir}: total={len(all_keys_order)}, delta={len(delta_keys)}, "
        f"frozen_ref={len(frozen_ref_keys)}, frozen_base={len(frozen_base_keys)}, "
        f"raw={total_raw / 1e9:.3f}GB -> file={manifest['delta_weights_bytes'] / 1e9:.3f}GB, "
        f"enc={enc_counts}, elapsed={time.monotonic() - t0:.2f}s",
        flush=True,
    )
    del sd_base, sd_ref, target_sd, delta_sd
    gc.collect()


def verify_eval_fr3_nvme(dest_name: str, eval_fr3_script: Path) -> str:
    res = subprocess.run(
        [sys.executable, str(eval_fr3_script), "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    matched = [ln.strip() for ln in res.stdout.splitlines() if f"({dest_name})" in ln]
    if not matched:
        raise AssertionError(
            f"Published model {dest_name} not visible in {eval_fr3_script} list"
        )
    if "[NVMe]" not in matched[0]:
        raise AssertionError(
            f"Published model {dest_name} missing [NVMe] tag: {matched[0]}"
        )
    print(f"[nvme] eval_fr3.py list confirmed: {matched[0]}", flush=True)
    return matched[0]


def assemble_to_nvme(
    pack_dir: Path,
    ref_vlm_pt: Path | None,
    base_safetensors: Path,
    nvme_root: Path,
    home_models_root: Path,
    eval_fr3_script: Path,
    workers: int = 8,
    skip_eval_fr3_check: bool = False,
) -> dict[str, object]:
    t0 = time.monotonic()
    subprocess.run(
        ["sha256sum", "-c", "DELTA_SHA256SUMS"], cwd=str(pack_dir), check=True
    )
    manifest = json.loads((pack_dir / "manifest.json").read_text())
    if manifest.get("format") != PACK_FORMAT:
        raise ValueError(
            f"Unexpected pack format: {manifest.get('format')!r} (expected {PACK_FORMAT!r})"
        )

    dest_name = str(manifest["dest_name"])
    nvme_dir = nvme_root / dest_name
    home_dir = home_models_root / dest_name

    if (
        nvme_dir.exists()
        and (nvme_dir / ".READY").is_file()
        and home_dir.exists()
        and (home_dir / "SHA256SUMS").is_file()
    ):
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(home_dir), check=True)
        payload = json.loads((nvme_dir / ".READY").read_text())
        if not skip_eval_fr3_check:
            payload["eval_fr3_line"] = verify_eval_fr3_nvme(dest_name, eval_fr3_script)
        print(
            f"[assemble] Already published & verified on NVMe: {dest_name}", flush=True
        )
        print(f"RESULT_JSON:{json.dumps(payload)}", flush=True)
        return payload

    np, st_torch, torch, zstd, convert_keys, norm_sd, as_state_dict = _import_ml_deps()
    dtype_map = _dtype_map(torch)

    t_load = time.monotonic()
    print(
        f"[assemble] Loading base={base_safetensors}, ref={ref_vlm_pt}, pack={pack_dir}",
        flush=True,
    )
    sd_base = load_base_sd(base_safetensors, st_torch, convert_keys, norm_sd)
    sd_ref = (
        load_pt_sd(ref_vlm_pt, torch, as_state_dict) if ref_vlm_pt is not None else None
    )
    delta_sd = torch.load(
        str(pack_dir / "delta_weights.pt"), map_location="cpu", weights_only=False
    )
    print(f"[assemble] Loaded inputs in {time.monotonic() - t_load:.2f}s", flush=True)

    all_keys_order: list[str] = manifest["all_keys_order"]
    frozen_ref_set = set(manifest["frozen_ref_keys"])
    key_hashes: dict[str, dict[str, object]] = manifest["key_hashes"]

    def _reconstruct(
        k: str,
        *,
        _delta_sd: dict[str, Any] = delta_sd,
        _sd_base: dict[str, Any] = sd_base,
        _sd_ref: dict[str, Any] | None = sd_ref,
    ) -> tuple[str, Any, str | None]:
        meta = key_hashes[k]
        target_dtype = dtype_map[str(meta["dtype"])]
        target_shape = list(meta["shape"])
        if k in _delta_sd:
            t_out = decode_tensor_lossless(
                _delta_sd[k],
                _sd_base.get(k),
                target_dtype,
                target_shape,
                np=np,
                torch=torch,
                zstd=zstd,
            )
        elif k in frozen_ref_set:
            if _sd_ref is None:
                raise RuntimeError(f"Key {k} requires --ref-vlm-pt")
            t_out = _sd_ref[k].to(dtype=target_dtype).contiguous().clone()
        else:
            t_out = _sd_base[k].to(dtype=target_dtype).contiguous().clone()

        got_hash = tensor_sha256(t_out, torch)
        ok = (
            list(t_out.shape) == target_shape
            and str(t_out.dtype) == str(meta["dtype"])
            and got_hash == meta["sha256"]
        )
        err = (
            None
            if ok
            else f"{k}: got=({list(t_out.shape)},{t_out.dtype},{got_hash[:12]}) "
            f"exp=({target_shape},{meta['dtype']},{str(meta['sha256'])[:12]})"
        )
        return k, t_out, err

    sd_out: dict[str, Any] = {}
    mismatches: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, t_out, err in pool.map(_reconstruct, all_keys_order):
            if err is not None:
                mismatches.append(err)
            sd_out[k] = t_out
    del _reconstruct

    if mismatches:
        raise AssertionError(
            f"Bit-exact verification FAILED for {dest_name} ({len(mismatches)}/{len(all_keys_order)}): "
            + "; ".join(mismatches[:10])
        )
    if len(sd_out) != int(manifest["total_keys"]):
        raise AssertionError(
            f"Key count mismatch: {len(sd_out)} != {manifest['total_keys']}"
        )

    print(
        f"[assemble] Verified {len(sd_out)}/{manifest['total_keys']} tensors BIT-EXACT for {dest_name} "
        f"(delta={len(delta_sd)}, frozen_ref={len(frozen_ref_set)}, frozen_base={len(manifest['frozen_base_keys'])})",
        flush=True,
    )

    del sd_base, sd_ref, delta_sd
    gc.collect()

    nvme_root.mkdir(parents=True, exist_ok=True)
    home_models_root.mkdir(parents=True, exist_ok=True)
    nvme_staging = nvme_root / f".{dest_name}.assembling.{os.getpid()}"
    home_staging = home_models_root / f".{dest_name}.linking.{os.getpid()}"
    for d in (nvme_staging, home_staging):
        if d.exists():
            shutil.rmtree(d)

    try:
        pt_nvme_staging = nvme_staging / "actor/model_state_dict/full_weights.pt"
        pt_nvme_staging.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd_out, str(pt_nvme_staging))
        del sd_out
        gc.collect()

        nvme_assets = nvme_staging / "actor/upstream_assets"
        nvme_assets.mkdir(parents=True, exist_ok=True)
        for fname in ("canonical_qtarget.json", "train_config.pkl"):
            shutil.copy2(pack_dir / fname, nvme_assets / fname)
            got_asset_sha = file_sha256(nvme_assets / fname)
            exp_asset_sha = manifest["asset_file_sha256"][fname]
            if got_asset_sha != exp_asset_sha:
                raise AssertionError(
                    f"{fname} SHA256 mismatch: got={got_asset_sha} exp={exp_asset_sha}"
                )

        pt_size = pt_nvme_staging.stat().st_size
        pt_file_sha = file_sha256(pt_nvme_staging)
        qtarget_sha = manifest["asset_file_sha256"]["canonical_qtarget.json"]
        tcfg_sha = manifest["asset_file_sha256"]["train_config.pkl"]

        sha_lines = [
            f"{pt_file_sha}  actor/model_state_dict/full_weights.pt\n",
            f"{qtarget_sha}  actor/upstream_assets/canonical_qtarget.json\n",
            f"{tcfg_sha}  actor/upstream_assets/train_config.pkl\n",
        ]
        (nvme_staging / "SHA256SUMS").write_text("".join(sha_lines))

        receipt = json.loads((pack_dir / "CHECKPOINT_COMPLETE.json").read_text())
        receipt["actor_path"] = str(nvme_dir / "actor")
        receipt["assembled_at"] = datetime.now(timezone.utc).isoformat()
        receipt["verified_all_keys_sha256"] = (
            f"{manifest['total_keys']}/{manifest['total_keys']}"
        )
        receipt["source_weights_file_sha256"] = manifest["source_weights_file_sha256"]
        receipt["assembled_weights_file_sha256"] = pt_file_sha
        receipt["file_sha256_exact_match"] = (
            pt_file_sha == manifest["source_weights_file_sha256"]
        )
        receipt["canonical_qtarget_sha256"] = qtarget_sha
        receipt["weights_bytes"] = pt_size
        (nvme_staging / "CHECKPOINT_COMPLETE.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )

        ready_payload: dict[str, object] = {
            "model_name": dest_name,
            "size": pt_size,
            "verified_all_keys_sha256": f"{manifest['total_keys']}/{manifest['total_keys']}",
            "source_weights_file_sha256": manifest["source_weights_file_sha256"],
            "assembled_weights_file_sha256": pt_file_sha,
            "file_sha256_exact_match": pt_file_sha
            == manifest["source_weights_file_sha256"],
            "canonical_qtarget_sha256": qtarget_sha,
            "assembled_at": receipt["assembled_at"],
        }
        (nvme_staging / ".READY").write_text(json.dumps(ready_payload, indent=2) + "\n")

        # full_weights.pt was already read back once via file_sha256() above; publish atomically
        # and verify the /home mirror symlink + small asset digests without 2x redundant 13.4 GB re-hashing.
        atomic_publish_dir(nvme_staging, nvme_dir)

        nvme_pt_final = nvme_dir / "actor/model_state_dict/full_weights.pt"
        home_msd = home_staging / "actor/model_state_dict"
        home_msd.mkdir(parents=True, exist_ok=True)
        home_pt_link = home_msd / "full_weights.pt"
        os.symlink(str(nvme_pt_final), str(home_pt_link))

        home_assets = home_staging / "actor/upstream_assets"
        home_assets.mkdir(parents=True, exist_ok=True)
        for fname in ("canonical_qtarget.json", "train_config.pkl"):
            shutil.copy2(
                nvme_dir / "actor/upstream_assets" / fname, home_assets / fname
            )
            got_home_sha = file_sha256(home_assets / fname)
            exp_asset_sha = manifest["asset_file_sha256"][fname]
            if got_home_sha != exp_asset_sha:
                raise AssertionError(
                    f"Home mirror {fname} SHA256 mismatch: got={got_home_sha} exp={exp_asset_sha}"
                )
        shutil.copy2(
            nvme_dir / "CHECKPOINT_COMPLETE.json",
            home_staging / "CHECKPOINT_COMPLETE.json",
        )
        shutil.copy2(nvme_dir / "SHA256SUMS", home_staging / "SHA256SUMS")

        if (
            home_pt_link.resolve() != nvme_pt_final.resolve()
            or home_pt_link.stat().st_size != pt_size
        ):
            raise AssertionError(
                f"Home symlink verification failed for {home_pt_link} -> {nvme_pt_final}"
            )
        atomic_publish_dir(home_staging, home_dir)
    except Exception:
        shutil.rmtree(nvme_staging, ignore_errors=True)
        shutil.rmtree(home_staging, ignore_errors=True)
        raise

    if not skip_eval_fr3_check:
        ready_payload["eval_fr3_line"] = verify_eval_fr3_nvme(
            dest_name, eval_fr3_script
        )

    print(
        f"[assemble] PUBLISHED_NVME {dest_name} ({pt_size / 1e9:.3f} GB, "
        f"tensors={manifest['total_keys']}/{manifest['total_keys']}, "
        f"file_sha_eq={ready_payload['file_sha256_exact_match']}) in {time.monotonic() - t0:.2f}s",
        flush=True,
    )
    print(f"RESULT_JSON:{json.dumps(ready_payload)}", flush=True)
    return ready_payload


def build_retain_nvme(
    dest_name: str,
    ft_name: str | None,
    ft_dir: Path | None,
    alpha: float,
    base_safetensors: Path,
    nvme_root: Path,
    home_models_root: Path,
    eval_fr3_script: Path,
    skip_eval_fr3_check: bool = False,
) -> dict[str, object]:
    """Build local 146/667 LM-only RETAIN merge directly onto NVMe + /home symlink mirror."""
    t0 = time.monotonic()
    nvme_dst = nvme_root / dest_name
    home_dst = home_models_root / dest_name

    if (
        nvme_dst.exists()
        and (nvme_dst / ".READY").is_file()
        and home_dst.exists()
        and (home_dst / "SHA256SUMS").is_file()
    ):
        payload = json.loads((nvme_dst / ".READY").read_text())
        existing_alpha = payload.get("alpha")
        if (
            existing_alpha is not None
            and abs(float(existing_alpha) - float(alpha)) <= 1e-9
        ):
            subprocess.run(
                ["sha256sum", "-c", "SHA256SUMS"], cwd=str(home_dst), check=True
            )
            if not skip_eval_fr3_check:
                payload["eval_fr3_line"] = verify_eval_fr3_nvme(
                    dest_name, eval_fr3_script
                )
            print(
                f"[build-retain] Already published & verified on NVMe: {dest_name} (alpha={alpha})",
                flush=True,
            )
            print(f"RESULT_JSON:{json.dumps(payload)}", flush=True)
            return payload
        print(
            f"[build-retain] Existing {dest_name} has alpha={existing_alpha} != requested alpha={alpha}; rebuilding.",
            flush=True,
        )

    if ft_dir is not None:
        ft_pt = ft_dir / "actor/model_state_dict/full_weights.pt"
        ft_assets_src = ft_dir / "actor/upstream_assets"
        ft_source_label = str(ft_dir)
    else:
        if not ft_name:
            raise ValueError("Either --ft-name or --ft-dir must be provided")
        ft_nvme = nvme_root / ft_name
        ft_home = home_models_root / ft_name
        ft_pt = (
            ft_nvme / "actor/model_state_dict/full_weights.pt"
            if (ft_nvme / ".READY").is_file()
            else ft_home / "actor/model_state_dict/full_weights.pt"
        )
        ft_assets_src = (
            ft_nvme / "actor/upstream_assets"
            if (ft_nvme / "actor/upstream_assets/canonical_qtarget.json").is_file()
            else ft_home / "actor/upstream_assets"
        )
        ft_source_label = str(ft_home)

    if not ft_pt.is_file():
        raise FileNotFoundError(f"Missing fine-tuned weights: {ft_pt}")
    if not (ft_assets_src / "canonical_qtarget.json").is_file():
        raise FileNotFoundError(f"Missing canonical_qtarget.json in {ft_assets_src}")
    if not (ft_assets_src / "train_config.pkl").is_file():
        raise FileNotFoundError(f"Missing train_config.pkl in {ft_assets_src}")

    _, st_torch, torch, _, convert_keys, norm_sd, as_state_dict = _import_ml_deps()

    print(f"[build-retain] Loading base safetensors: {base_safetensors}", flush=True)
    base_sd = load_base_sd(base_safetensors, st_torch, convert_keys, norm_sd)

    print(f"[build-retain] Loading fine-tuned weights: {ft_pt}", flush=True)
    ft_raw = load_pt_sd(ft_pt, torch, as_state_dict, mmap=True)
    ft_sd = convert_keys(norm_sd(ft_raw), str(ft_pt))

    if set(base_sd.keys()) != set(ft_sd.keys()):
        raise AssertionError(f"Key mismatch: base={len(base_sd)} ft={len(ft_sd)}")

    merged: dict[str, Any] = {}
    n_mod = 0
    for k, v_ft in ft_sd.items():
        if is_lm_only_key(k):
            n_mod += 1
            v_b = base_sd[k]
            merged[k] = ((1.0 - alpha) * v_b.float() + alpha * v_ft.float()).to(
                v_ft.dtype
            )
        else:
            merged[k] = v_ft.clone()

    if len(merged) != 667 or n_mod != 146:
        raise AssertionError(
            f"Expected 146/667 LM-only keys modified, got {n_mod}/{len(merged)}"
        )
    print(
        f"[build-retain] Merged {n_mod}/{len(merged)} LM keys (alpha={alpha}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    nvme_root.mkdir(parents=True, exist_ok=True)
    home_models_root.mkdir(parents=True, exist_ok=True)
    nvme_staging = nvme_root / f".{dest_name}.retain.{os.getpid()}"
    home_staging = home_models_root / f".{dest_name}.retain_link.{os.getpid()}"
    for d in (nvme_staging, home_staging):
        if d.exists():
            shutil.rmtree(d)

    try:
        nvme_w_dir = nvme_staging / "actor/model_state_dict"
        nvme_w_dir.mkdir(parents=True, exist_ok=True)
        final_staging_pt = nvme_w_dir / "full_weights.pt"
        t1 = time.monotonic()
        torch.save(merged, str(final_staging_pt))
        del merged, base_sd, ft_sd, ft_raw
        gc.collect()
        sz = final_staging_pt.stat().st_size
        print(
            f"[build-retain] Wrote {final_staging_pt} ({sz / 1e9:.2f} GB) in {time.monotonic() - t1:.1f}s",
            flush=True,
        )

        nvme_assets = nvme_staging / "actor/upstream_assets"
        shutil.copytree(ft_assets_src, nvme_assets)

        src_qtarget_sha = file_sha256(ft_assets_src / "canonical_qtarget.json")
        dst_qtarget_sha = file_sha256(nvme_assets / "canonical_qtarget.json")
        if src_qtarget_sha != dst_qtarget_sha:
            raise AssertionError(
                f"canonical_qtarget.json SHA256 mismatch: {dst_qtarget_sha} != {src_qtarget_sha}"
            )
        pt_sha = file_sha256(final_staging_pt)
        tcfg_sha = file_sha256(nvme_assets / "train_config.pkl")

        sha_lines = [
            f"{pt_sha}  actor/model_state_dict/full_weights.pt\n",
            f"{dst_qtarget_sha}  actor/upstream_assets/canonical_qtarget.json\n",
            f"{tcfg_sha}  actor/upstream_assets/train_config.pkl\n",
        ]
        (nvme_staging / "SHA256SUMS").write_text("".join(sha_lines))

        built_at = datetime.now(timezone.utc).isoformat()
        ready_payload: dict[str, object] = {
            "model_name": dest_name,
            "size": sz,
            "alpha": alpha,
            "n_mod": n_mod,
            "n_total": 667,
            "assembled_weights_file_sha256": pt_sha,
            "canonical_qtarget_sha256": dst_qtarget_sha,
            "built_at": built_at,
        }
        complete_receipt: dict[str, object] = {
            "completed_at": now_utc(),
            "built_at": built_at,
            "actor_path": str(nvme_dst / "actor"),
            "model_name": dest_name,
            "retain_group": "lm_only",
            "retain_alpha": alpha,
            "retain_ft_source": ft_source_label,
            "n_mod": n_mod,
            "verified_all_keys_sha256": "667/667",
            "assembled_weights_file_sha256": pt_sha,
            "canonical_qtarget_sha256": dst_qtarget_sha,
            "weights_bytes": sz,
        }
        (nvme_staging / "CHECKPOINT_COMPLETE.json").write_text(
            json.dumps(complete_receipt, indent=2) + "\n"
        )
        (nvme_staging / ".READY").write_text(json.dumps(ready_payload, indent=2) + "\n")

        # full_weights.pt was hashed once on disk via file_sha256() above; avoid 2x redundant 13.4 GB re-reads.
        atomic_publish_dir(nvme_staging, nvme_dst)

        nvme_pt_final = nvme_dst / "actor/model_state_dict/full_weights.pt"
        home_w_dir = home_staging / "actor/model_state_dict"
        home_w_dir.mkdir(parents=True, exist_ok=True)
        home_assets = home_staging / "actor/upstream_assets"
        shutil.copytree(ft_assets_src, home_assets)
        if file_sha256(home_assets / "canonical_qtarget.json") != dst_qtarget_sha:
            raise AssertionError("Home mirror canonical_qtarget.json SHA256 mismatch")
        if file_sha256(home_assets / "train_config.pkl") != tcfg_sha:
            raise AssertionError("Home mirror train_config.pkl SHA256 mismatch")
        home_pt_link = home_w_dir / "full_weights.pt"
        home_pt_link.symlink_to(nvme_pt_final)
        (home_staging / "SHA256SUMS").write_text("".join(sha_lines))
        shutil.copy2(
            nvme_dst / "CHECKPOINT_COMPLETE.json",
            home_staging / "CHECKPOINT_COMPLETE.json",
        )
        (home_staging / "RETAIN_META.json").write_text(
            json.dumps(
                {
                    "name": dest_name,
                    "base": str(base_safetensors),
                    "ft": ft_source_label,
                    "group": "lm_only",
                    "alpha": alpha,
                    "n_mod": n_mod,
                },
                indent=2,
            )
            + "\n"
        )
        if (
            home_pt_link.resolve() != nvme_pt_final.resolve()
            or home_pt_link.stat().st_size != sz
        ):
            raise AssertionError(
                f"Home symlink verification failed for {home_pt_link} -> {nvme_pt_final}"
            )
        atomic_publish_dir(home_staging, home_dst)
    except Exception:
        shutil.rmtree(nvme_staging, ignore_errors=True)
        shutil.rmtree(home_staging, ignore_errors=True)
        raise

    if not skip_eval_fr3_check:
        ready_payload["eval_fr3_line"] = verify_eval_fr3_nvme(
            dest_name, eval_fr3_script
        )

    print(
        f"[build-retain] PUBLISHED {home_dst} -> NVMe ({time.monotonic() - t0:.1f}s total)",
        flush=True,
    )
    print(f"RESULT_JSON:{json.dumps(ready_payload)}", flush=True)
    return ready_payload


# ---------------------------------------------------------------------------
# Transfer orchestrator (BJD/NXB -> 4090 NVMe)
# ---------------------------------------------------------------------------


class TransferOrchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.script_path = Path(__file__).resolve()
        self.work_dir: Path = args.work_dir
        self.packs_dir = self.work_dir / "packs"
        self.status_json: Path = args.status_json or (
            self.work_dir / "transfer_status.json"
        )
        self.bjd_host: str = args.bjd_host
        self.bjd_ports: tuple[int, ...] = tuple(
            int(p) for p in args.bjd_ports.split(",") if p.strip()
        )
        self.bjd_python: str = args.bjd_python
        self.nxb_python: str = args.nxb_python
        self.python_4090: str = args.python_4090
        self.bjd_stage_root = PurePosixPath(args.bjd_stage_dir)
        self.bjd_script_path = self.bjd_stage_root / "sync_ckpt_4090.py"
        self.remote_4090_stage_root = PurePosixPath(args.remote_4090_stage_dir)
        self.remote_4090_script = self.remote_4090_stage_root / "sync_ckpt_4090.py"
        self.ssh_4090_cmd = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            str(args.ssh_4090_port),
            args.ssh_4090_host,
        ]

    def write_status(self, state: dict[str, Any]) -> None:
        with STATUS_LOCK:
            state["updated_at"] = now_utc()
            self.status_json.parent.mkdir(parents=True, exist_ok=True)
            tmp = (
                self.status_json.parent / f".{self.status_json.name}.{os.getpid()}.tmp"
            )
            tmp.write_text(json.dumps(state, indent=2) + "\n")
            os.replace(tmp, self.status_json)

    def bjd_ssh(
        self,
        cmd_str: str,
        port: int | None = None,
        check: bool = True,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        use_port = self.bjd_ports[0] if port is None else port
        return subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-p",
                str(use_port),
                self.bjd_host,
                cmd_str,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=check,
            timeout=timeout,
        )

    def bjd_ssh_retry(
        self, cmd_str: str, retries: int = 5, timeout: int | None = None
    ) -> subprocess.CompletedProcess[str]:
        last_err: Exception | None = None
        for attempt in range(retries):
            port = self.bjd_ports[attempt % len(self.bjd_ports)]
            try:
                return self.bjd_ssh(cmd_str, port=port, check=True, timeout=timeout)
            except (subprocess.SubprocessError, OSError) as exc:
                last_err = exc
                if attempt + 1 < retries:
                    logging.warning(
                        "BJD ssh retry (%d/%d) on port %d: %s",
                        attempt + 1,
                        retries,
                        port,
                        exc,
                    )
                    time.sleep(2.0 * (attempt + 1))
        assert last_err is not None
        raise last_err

    def bjd_popen(
        self, cmd_str: str, port: int, **kwargs: Any
    ) -> subprocess.Popen[Any]:
        return subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-p",
                str(port),
                self.bjd_host,
                cmd_str,
            ],
            **kwargs,
        )

    def remote_4090(
        self, *args: object, check: bool = True, **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        return subprocess.run(
            [*self.ssh_4090_cmd, shlex.join(map(str, args))], check=check, **kwargs
        )

    def remote_4090_retry(
        self, *args: object, retries: int = 6, **kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                return self.remote_4090(*args, check=True, **kwargs)
            except (subprocess.SubprocessError, OSError) as exc:
                last_err = exc
                if attempt + 1 < retries:
                    logging.warning(
                        "4090 ssh retry (%d/%d): %s", attempt + 1, retries, exc
                    )
                    time.sleep(min(20.0, 2.0 * (attempt + 1)))
        assert last_err is not None
        raise last_err

    def send_bytes_4090(self, path: PurePosixPath, data: bytes) -> None:
        self.remote_4090_retry("sh", "-c", 'cat > "$1"', "sh", path, input=data)

    def sync_self(self, need_bjd: bool) -> None:
        script_bytes = self.script_path.read_bytes()
        script_sha = hashlib.sha256(script_bytes).hexdigest()

        if need_bjd:
            bjd_q = shlex.quote(str(self.bjd_script_path))
            bjd_cur = self.bjd_ssh_retry(
                f"if test -f {bjd_q}; then sha256sum {bjd_q} | awk '{{print $1}}'; else echo MISSING; fi",
            ).stdout.strip()
            if bjd_cur != script_sha:
                self.bjd_ssh_retry(f"mkdir -p {shlex.quote(str(self.bjd_stage_root))}")
                upload_cmd = f"cat > {bjd_q}.tmp && chmod +x {bjd_q}.tmp && mv -f {bjd_q}.tmp {bjd_q}"
                last_err: Exception | None = None
                for attempt in range(5):
                    port = self.bjd_ports[attempt % len(self.bjd_ports)]
                    try:
                        subprocess.run(
                            [
                                "ssh",
                                "-T",
                                "-o",
                                "BatchMode=yes",
                                "-o",
                                "ConnectTimeout=10",
                                "-o",
                                "ServerAliveInterval=15",
                                "-o",
                                "ServerAliveCountMax=3",
                                "-p",
                                str(port),
                                self.bjd_host,
                                upload_cmd,
                            ],
                            input=script_bytes,
                            check=True,
                        )
                        last_err = None
                        break
                    except (subprocess.SubprocessError, OSError) as exc:
                        last_err = exc
                        if attempt < 4:
                            logging.warning(
                                "BJD sync_self upload retry (%d/5) on port %d: %s",
                                attempt + 1,
                                port,
                                exc,
                            )
                            time.sleep(2.0 * (attempt + 1))
                if last_err is not None:
                    raise last_err
                self.bjd_ssh_retry(
                    f"{shlex.quote(self.bjd_python)} -m py_compile {bjd_q}"
                )
                logging.info("Synced sync_ckpt_4090.py to BJD (%s)", script_sha[:12])

        self.remote_4090_retry("mkdir", "-p", self.remote_4090_stage_root)
        cur_4090 = self.remote_4090(
            "sh",
            "-c",
            'test -f "$1" && sha256sum "$1" | awk \'{print $1}\'',
            "sh",
            self.remote_4090_script,
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if cur_4090 != script_sha:
            tmp = PurePosixPath(f"{self.remote_4090_script}.tmp")
            self.send_bytes_4090(tmp, script_bytes)
            self.remote_4090_retry(
                "sh",
                "-c",
                'chmod +x "$1" && mv -f "$1" "$2" && "$3" -m py_compile "$2"',
                "sh",
                tmp,
                self.remote_4090_script,
                self.python_4090,
            )
            logging.info("Synced sync_ckpt_4090.py to 4090 (%s)", script_sha[:12])

    def check_4090_nvme_space(self, min_free_gib: float) -> float:
        avail_kb = int(
            self.remote_4090_retry(
                "sh",
                "-c",
                'mkdir -p "$1" && df -Pk "$1" | awk \'NR==2{print $4}\'',
                "sh",
                self.remote_4090_stage_root,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        avail_gib = avail_kb / (1024 * 1024)
        logging.info(
            "4090 NVMe free space (%s): %.2f GiB (min required %.2f GiB)",
            self.remote_4090_stage_root,
            avail_gib,
            min_free_gib,
        )
        if avail_gib < min_free_gib:
            raise RuntimeError(
                f"Insufficient 4090 NVMe headroom: {avail_gib:.2f} GiB < {min_free_gib:.2f} GiB"
            )
        return avail_gib

    def check_4090_already_ready(self, name: str) -> dict[str, Any] | None:
        already = self.remote_4090(
            "sh",
            "-c",
            'test -f "/var/tmp/fr3_models_nvme/$1/.READY" && '
            'test -f "/home/infini/daibo/pickup/models/$1/SHA256SUMS" && '
            'cd "/home/infini/daibo/pickup/models/$1" && sha256sum -c SHA256SUMS',
            "sh",
            name,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if already.returncode != 0:
            return None
        ready_txt = self.remote_4090_retry(
            "cat",
            f"/var/tmp/fr3_models_nvme/{name}/.READY",
            capture_output=True,
            text=True,
        ).stdout
        return json.loads(ready_txt)

    def pull_slice_bjd(
        self,
        remote_file: PurePosixPath,
        part: Path,
        start: int,
        end: int,
        port: int,
        delay: float,
    ) -> None:
        if delay > 0:
            time.sleep(delay)
        expected = end - start
        for attempt in range(8):
            offset = part.stat().st_size if part.exists() else 0
            if offset == expected:
                return
            if offset > expected:
                part.unlink()
                offset = 0
            dd_cmd = shlex.join(
                [
                    "dd",
                    f"if={remote_file}",
                    "iflag=skip_bytes,count_bytes",
                    "bs=4M",
                    f"skip={start + offset}",
                    f"count={expected - offset}",
                    "status=none",
                ]
            )
            use_port = (
                port
                if attempt < 4
                else self.bjd_ports[(attempt + 1) % len(self.bjd_ports)]
            )
            proc = self.bjd_popen(
                dd_cmd, use_port, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stderr_chunks: list[bytes] = []

            def _drain_stderr(stream: Any) -> None:
                captured = 0
                try:
                    while chunk := stream.read(65536):
                        if captured < 65536:
                            stderr_chunks.append(chunk[: 65536 - captured])
                            captured += len(stderr_chunks[-1])
                finally:
                    stream.close()

            assert proc.stderr is not None
            err_thread = threading.Thread(
                target=_drain_stderr, args=(proc.stderr,), daemon=True
            )
            err_thread.start()
            try:
                assert proc.stdout is not None
                with part.open("ab") as out:
                    while chunk := proc.stdout.read(TRANSFER_BLOCK):
                        out.write(chunk)
            except OSError as exc:
                logging.warning(
                    "BJD slice %s retry (%d/8): %s", part.name, attempt + 1, exc
                )
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
            rc = proc.wait()
            err_thread.join(timeout=5.0)
            if rc == 0 and part.exists() and part.stat().st_size == expected:
                return
            stderr_msg = (
                b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            )
            if stderr_msg:
                logging.warning(
                    "BJD slice %s failed (rc=%d, port=%d, attempt=%d/8): %s",
                    part.name,
                    rc,
                    use_port,
                    attempt + 1,
                    stderr_msg[:500],
                )
            time.sleep(2.0)
        raise RuntimeError(f"Incomplete BJD slice {part}")

    def _check_complete_once(self, source: str, ckpt_dir: str) -> bool:
        """Return True iff real CHECKPOINT_COMPLETE.json (valid JSON) and full_weights.pt exist."""
        if source == "nxb":
            base = Path(ckpt_dir)
            marker = base / "CHECKPOINT_COMPLETE.json"
            weights = base / "actor/model_state_dict/full_weights.pt"
            if not (marker.is_file() and weights.is_file()):
                return False
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            return _is_valid_complete_payload(payload)
        if source == "bjd":
            marker = f"{ckpt_dir.rstrip('/')}/CHECKPOINT_COMPLETE.json"
            weights = f"{ckpt_dir.rstrip('/')}/actor/model_state_dict/full_weights.pt"
            probe = self.bjd_ssh_retry(
                f"if test -f {shlex.quote(marker)} && test -f {shlex.quote(weights)}; then "
                f"cat {shlex.quote(marker)}; else echo __MISSING__; fi",
                retries=3,
            ).stdout.strip()
            if not probe or probe == "__MISSING__":
                return False
            try:
                payload = json.loads(probe)
            except json.JSONDecodeError:
                return False
            return _is_valid_complete_payload(payload)
        raise ValueError(
            f"Unsupported model source {source!r} (expected 'nxb' or 'bjd')"
        )

    def wait_for_checkpoint_complete(self, spec: dict[str, Any]) -> None:
        name = str(spec["name"])
        source = str(spec.get("source", "nxb")).lower()
        ckpt_dir = str(spec["ckpt_dir"])
        poll_s = max(0.05, float(getattr(self.args, "poll_interval", 30.0)))
        timeout_s = float(getattr(self.args, "wait_timeout", 0.0))
        t0 = time.monotonic()
        logged_wait = False
        while True:
            try:
                ready = self._check_complete_once(source, ckpt_dir)
            except (subprocess.SubprocessError, OSError) as exc:
                logging.warning(
                    "[wait] Transient probe error for %s (%s:%s): %s",
                    name,
                    source,
                    ckpt_dir,
                    exc,
                )
                ready = False
            if ready:
                if logged_wait:
                    logging.info(
                        "[wait] CHECKPOINT_COMPLETE.json ready for %s after %.1fs",
                        name,
                        time.monotonic() - t0,
                    )
                return
            elapsed = time.monotonic() - t0
            if timeout_s > 0.0 and elapsed >= timeout_s:
                raise TimeoutError(
                    f"Timed out after {elapsed:.1f}s waiting for real CHECKPOINT_COMPLETE.json "
                    f"at {source}:{ckpt_dir} ({name})"
                )
            if not logged_wait:
                logging.info(
                    "[wait] Waiting for real CHECKPOINT_COMPLETE.json at %s:%s (poll=%.1fs, timeout=%s)...",
                    source,
                    ckpt_dir,
                    poll_s,
                    f"{timeout_s:.0f}s" if timeout_s > 0 else "none",
                )
                logged_wait = True
            time.sleep(poll_s)

    def prepare_pack_on_nxb(self, spec: dict[str, Any], pull_streams: int) -> Path:
        name = str(spec["name"])
        local_dir = self.packs_dir / name
        wait_complete = bool(getattr(self.args, "wait_complete", False))
        require_complete = wait_complete or bool(
            getattr(self.args, "require_complete", False)
        )
        if wait_complete:
            self.wait_for_checkpoint_complete(spec)
        elif require_complete and not self._check_complete_once(
            str(spec.get("source", "nxb")).lower(), str(spec["ckpt_dir"])
        ):
            raise FileNotFoundError(
                f"Missing real CHECKPOINT_COMPLETE.json at {spec.get('source', 'nxb')}:{spec['ckpt_dir']} (--require-complete enforced)"
            )

        if (local_dir / "DELTA_SHA256SUMS").is_file() and (
            local_dir / "delta_weights.pt"
        ).is_file():
            if pack_already_verified(local_dir):
                logging.info("[prepare] Local pack already verified: %s", name)
                return local_dir

        source = str(spec.get("source", "nxb")).lower()
        if source == "nxb":
            cmd = [
                self.nxb_python,
                str(self.script_path),
                "pack",
                "--dest-name",
                name,
                "--ckpt-dir",
                str(spec["ckpt_dir"]),
                "--out-dir",
                str(local_dir),
                "--workers",
                str(self.args.pack_workers),
            ]
            if require_complete:
                cmd.append("--require-complete")
            if spec.get("pack_ref_vlm_pt"):
                cmd += ["--ref-vlm-pt", str(spec["pack_ref_vlm_pt"])]
            logging.info("[prepare:nxb] Packing %s locally...", name)
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=True,
            )
            for ln in res.stdout.strip().splitlines():
                logging.info("[NXB-pack] %s", ln)
            return local_dir

        if source != "bjd":
            raise ValueError(
                f"Unsupported model source {source!r} for {name} (expected 'nxb' or 'bjd')"
            )

        remote_dir = self.bjd_stage_root / name
        bjd_cmd_parts = [
            self.bjd_python,
            str(self.bjd_script_path),
            "pack",
            "--dest-name",
            name,
            "--ckpt-dir",
            str(spec["ckpt_dir"]),
            "--out-dir",
            str(remote_dir),
            "--workers",
            str(self.args.pack_workers),
        ]
        if require_complete:
            bjd_cmd_parts.append("--require-complete")
        if spec.get("pack_ref_vlm_pt"):
            bjd_cmd_parts += ["--ref-vlm-pt", str(spec["pack_ref_vlm_pt"])]
        logging.info("[prepare:bjd] Packing %s on BJD CPU...", name)
        res = self.bjd_ssh_retry(shlex.join(bjd_cmd_parts), retries=3)
        for ln in res.stdout.strip().splitlines():
            logging.info("[BJD-pack] %s", ln)

        t0 = time.monotonic()
        local_dir.mkdir(parents=True, exist_ok=True)
        for fn in SMALL_PACK_FILES:
            for attempt in range(5):
                port = self.bjd_ports[attempt % len(self.bjd_ports)]
                try:
                    subprocess.run(
                        [
                            "scp",
                            "-q",
                            "-o",
                            "BatchMode=yes",
                            "-o",
                            "ConnectTimeout=10",
                            "-P",
                            str(port),
                            f"{self.bjd_host}:{remote_dir / fn}",
                            str(local_dir / fn),
                        ],
                        check=True,
                    )
                    break
                except subprocess.SubprocessError:
                    if attempt == 4:
                        raise
                    time.sleep(2.0)

        remote_weights = remote_dir / "delta_weights.pt"
        total_size = int(
            self.bjd_ssh_retry(
                f"stat -c '%s' {shlex.quote(str(remote_weights))}"
            ).stdout.strip()
        )
        eff_streams = min(
            pull_streams, max(1, (total_size + TRANSFER_BLOCK - 1) // TRANSFER_BLOCK)
        )
        tmp_dir = local_dir / ".parts"
        meta_file = tmp_dir / ".pull_meta.json"
        expected_meta = {"total_bytes": total_size, "streams": eff_streams}
        if tmp_dir.exists():
            reuse = meta_file.is_file() and meta_file.read_text().strip() == json.dumps(
                expected_meta
            )
            if not reuse:
                for p in tmp_dir.iterdir():
                    p.unlink(missing_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps(expected_meta) + "\n")

        chunk = (total_size + eff_streams - 1) // eff_streams
        ranges = [
            (i * chunk, min(total_size, (i + 1) * chunk))
            for i in range(eff_streams)
            if i * chunk < total_size
        ]
        parts = [tmp_dir / f"part_{idx:02d}" for idx in range(len(ranges))]
        logging.info(
            "[pull] Pulling %s (%.3f GB) across %d BJD streams...",
            name,
            total_size / 1e9,
            len(ranges),
        )
        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = [
                pool.submit(
                    self.pull_slice_bjd,
                    remote_weights,
                    parts[idx],
                    s,
                    e,
                    self.bjd_ports[idx % len(self.bjd_ports)],
                    0.15 * idx,
                )
                for idx, (s, e) in enumerate(ranges)
            ]
            for fut in futs:
                fut.result()

        out_pt = local_dir / "delta_weights.pt"
        tmp_pt = local_dir / ".delta_weights.pt.tmp"
        with tmp_pt.open("wb") as out:
            for p in parts:
                with p.open("rb") as inp:
                    while buf := inp.read(8 * 1024 * 1024):
                        out.write(buf)
        os.replace(tmp_pt, out_pt)
        for p in parts:
            p.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

        subprocess.run(
            ["sha256sum", "-c", "DELTA_SHA256SUMS"], cwd=str(local_dir), check=True
        )
        elapsed = max(time.monotonic() - t0, 1e-6)
        logging.info(
            "[pull] Verified %s on NXB in %.1fs (%.2f MB/s)",
            name,
            elapsed,
            total_size / 1e6 / elapsed,
        )
        if not getattr(self.args, "keep_stage_packs", False):
            self.bjd_ssh_retry(f"rm -rf {shlex.quote(str(remote_dir))}", retries=3)
            logging.info("[cleanup] Removed BJD staged pack %s", remote_dir)
        return local_dir

    def send_range_4090(
        self, lane: int, source: Path, part: PurePosixPath, offset: int, length: int
    ) -> None:
        time.sleep(lane * 0.2)
        for attempt in range(8):
            try:
                previous = int(
                    self.remote_4090(
                        "sh",
                        "-c",
                        'if test -f "$1"; then stat -c %s "$1"; else echo 0; fi',
                        "sh",
                        part,
                        capture_output=True,
                    ).stdout
                )
                if previous > length:
                    self.remote_4090("truncate", "-s", "0", part)
                    previous = 0
                if previous < length:
                    dd_cmd = [
                        "dd",
                        f"if={source}",
                        f"bs={TRANSFER_BLOCK}",
                        "iflag=skip_bytes,count_bytes",
                        f"skip={offset + previous}",
                        f"count={length - previous}",
                        "status=none",
                    ]
                    with subprocess.Popen(dd_cmd, stdout=subprocess.PIPE) as src_proc:
                        assert src_proc.stdout is not None
                        with src_proc.stdout:
                            self.remote_4090(
                                "sh",
                                "-c",
                                'cat >> "$1"',
                                "sh",
                                part,
                                stdin=src_proc.stdout,
                            )
                        if src_proc.wait() != 0:
                            raise OSError(f"Cannot read range {offset}+{length}")
                received = int(
                    self.remote_4090(
                        "stat", "-c", "%s", part, capture_output=True
                    ).stdout
                )
                if received != length:
                    raise OSError(f"Range at {offset} has {received}/{length}")
                return
            except (OSError, subprocess.SubprocessError) as err:
                if attempt == 7:
                    raise
                logging.warning(
                    "[push] Lane %d retry (%d/8): %s", lane, attempt + 1, err
                )
                time.sleep(min(20.0, 2.5 + lane * 0.3 + attempt * 1.5))

    def push_and_assemble(
        self, spec: dict[str, Any], local_dir: Path, lanes: int
    ) -> dict[str, Any]:
        name = str(spec["name"])
        t0 = time.monotonic()

        already_payload = self.check_4090_already_ready(name)
        if already_payload is not None:
            logging.info("[skip] Already verified on 4090 NVMe: %s", name)
            return already_payload

        dest = self.remote_4090_stage_root / name
        check = self.remote_4090(
            "sh",
            "-c",
            'test -d "$1" && test -f "$1/DELTA_SHA256SUMS" && cd "$1" && sha256sum -c DELTA_SHA256SUMS',
            "sh",
            dest,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if check.returncode != 0:
            weights_path = local_dir / "delta_weights.pt"
            size = weights_path.stat().st_size
            eff_lanes = min(
                lanes, max(1, (size + TRANSFER_BLOCK - 1) // TRANSFER_BLOCK)
            )
            staging = self.remote_4090_stage_root / f".{name}.incoming"
            meta_path = staging / ".transfer_meta.json"
            expected_meta = {"total_bytes": size, "lanes": eff_lanes}

            probe = self.remote_4090_retry(
                "sh",
                "-c",
                'if test -d "$1"; then if test -f "$2"; then cat "$2"; else echo MISSING; fi; fi',
                "sh",
                staging,
                meta_path,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if probe and probe != json.dumps(expected_meta):
                self.remote_4090_retry("rm", "-rf", staging)
            self.remote_4090_retry("mkdir", "-p", staging)
            self.send_bytes_4090(
                meta_path, (json.dumps(expected_meta) + "\n").encode("utf-8")
            )

            width = (size + eff_lanes - 1) // eff_lanes
            offsets = list(range(0, size, width))
            parts = [staging / f"part_{off}" for off in offsets]

            logging.info(
                "[push] Pushing %s delta_weights.pt (%.3f GB across %d lanes) -> 4090 NVMe staging",
                name,
                size / 1e9,
                len(parts),
            )
            with ThreadPoolExecutor(max_workers=len(parts)) as pool:
                futs = [
                    pool.submit(
                        self.send_range_4090,
                        lane,
                        weights_path,
                        part,
                        off,
                        min(width, size - off),
                    )
                    for lane, (part, off) in enumerate(zip(parts, offsets, strict=True))
                ]
                for fut in futs:
                    fut.result()

            for fn in SMALL_PACK_FILES:
                self.send_bytes_4090(staging / fn, (local_dir / fn).read_bytes())

            cat_parts = " ".join(shlex.quote(str(p)) for p in parts)
            self.remote_4090_retry(
                "sh",
                "-c",
                f"cat {cat_parts} > {shlex.quote(str(staging / 'delta_weights.pt.tmp'))} "
                f"&& mv -f {shlex.quote(str(staging / 'delta_weights.pt.tmp'))} {shlex.quote(str(staging / 'delta_weights.pt'))} "
                f"&& rm -f {cat_parts} {shlex.quote(str(meta_path))} "
                f"&& cd {shlex.quote(str(staging))} && sha256sum -c DELTA_SHA256SUMS "
                f"&& rm -rf {shlex.quote(str(dest))} && mv -T {shlex.quote(str(staging))} {shlex.quote(str(dest))}",
            )
            push_s = max(time.monotonic() - t0, 1e-6)
            logging.info(
                "[push] Verified delta pack %s on 4090 in %.1fs (%.2f MB/s)",
                name,
                push_s,
                size / 1e6 / push_s,
            )

        asm_args = [
            self.python_4090,
            str(self.remote_4090_script),
            "assemble",
            "--pack-dir",
            str(dest),
            "--workers",
            str(self.args.assemble_workers),
        ]
        if spec.get("remote_ref_vlm_pt"):
            asm_args += ["--ref-vlm-pt", str(spec["remote_ref_vlm_pt"])]
        logging.info("[assemble] Running NVMe assembly for %s on 4090...", name)
        res = self.remote_4090_retry(
            *asm_args, retries=3, capture_output=True, text=True
        )
        result_payload: dict[str, Any] = {}
        for ln in res.stdout.strip().splitlines():
            if ln.startswith("RESULT_JSON:"):
                result_payload = json.loads(ln[len("RESULT_JSON:") :])
            else:
                logging.info("[4090] %s", ln)

        if not self.args.keep_remote_pack:
            self.remote_4090_retry(
                "rm", "-rf", dest, self.remote_4090_stage_root / f".{name}.incoming"
            )
        if not getattr(self.args, "keep_stage_packs", False) and local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)
            logging.info("[cleanup] Removed local staged pack %s", local_dir)
        logging.info("MODEL_READY %s %s", name, json.dumps(result_payload))
        return result_payload

    def run_remote_retain(self, retain_spec: dict[str, Any]) -> dict[str, Any]:
        name = str(retain_spec["name"])
        ft_name = str(retain_spec["ft_name"])
        alpha = float(retain_spec.get("alpha", 0.6))
        cmd = [
            self.python_4090,
            str(self.remote_4090_script),
            "build-retain",
            "--name",
            name,
            "--ft-name",
            ft_name,
            "--alpha",
            str(alpha),
        ]
        logging.info(
            "[retain] Running local 4090 CPU RETAIN assembly for %s (ft=%s, alpha=%s)...",
            name,
            ft_name,
            alpha,
        )
        res = self.remote_4090_retry(*cmd, retries=3, capture_output=True, text=True)
        payload: dict[str, Any] = {}
        for ln in res.stdout.strip().splitlines():
            if ln.startswith("RESULT_JSON:"):
                payload = json.loads(ln[len("RESULT_JSON:") :])
            else:
                logging.info("[4090-retain] %s", ln)
        logging.info("MODEL_READY %s %s", name, json.dumps(payload))
        return payload


def _parse_inline_model_spec(raw: str) -> dict[str, Any]:
    """Parse 'name=source:ckpt_dir[|pack_ref=...][|remote_ref=...]'."""
    if "=" not in raw:
        raise ValueError(
            f"Invalid --model spec (expected name=source:ckpt_dir[|...]): {raw!r}"
        )
    name, rest = raw.split("=", 1)
    parts = rest.split("|")
    head = parts[0]
    if ":" not in head:
        raise ValueError(f"Invalid --model source:ckpt_dir in {raw!r}")
    source, ckpt_dir = head.split(":", 1)
    spec: dict[str, Any] = {
        "name": name.strip(),
        "source": source.strip().lower(),
        "ckpt_dir": ckpt_dir.strip(),
        "pack_ref_vlm_pt": None,
        "remote_ref_vlm_pt": None,
    }
    for kv in parts[1:]:
        if not kv.strip():
            continue
        if "=" not in kv:
            raise ValueError(f"Invalid key=value modifier {kv!r} in --model {raw!r}")
        k, v = kv.split("=", 1)
        k = k.strip()
        if k in ("pack_ref", "pack_ref_vlm_pt"):
            spec["pack_ref_vlm_pt"] = v.strip() or None
        elif k in ("remote_ref", "remote_ref_vlm_pt"):
            spec["remote_ref_vlm_pt"] = v.strip() or None
        else:
            raise ValueError(f"Unknown modifier {k!r} in --model {raw!r}")
    return spec


def _parse_inline_retain_spec(raw: str) -> dict[str, Any]:
    """Parse 'name=ft_name[:alpha]'."""
    if "=" not in raw:
        raise ValueError(
            f"Invalid --retain spec (expected name=ft_name[:alpha]): {raw!r}"
        )
    name, rest = raw.split("=", 1)
    if ":" in rest:
        ft_name, alpha_str = rest.rsplit(":", 1)
        alpha = float(alpha_str)
    else:
        ft_name, alpha = rest, 0.6
    return {"name": name.strip(), "ft_name": ft_name.strip(), "alpha": alpha}


def _load_transfer_specs(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    models: list[dict[str, Any]] = []
    retains: list[dict[str, Any]] = []
    if args.spec_json:
        data = json.loads(Path(args.spec_json).read_text())
        if isinstance(data, list):
            models.extend(data)
        elif isinstance(data, dict):
            models.extend(data.get("models", []))
            retains.extend(data.get("retains", []))
        else:
            raise ValueError(f"Unsupported JSON root in {args.spec_json}")
    for raw in args.model or []:
        models.append(_parse_inline_model_spec(raw))
    for raw in args.retain or []:
        retains.append(_parse_inline_retain_spec(raw))
    if not models and not retains:
        raise ValueError("Specify at least one --spec-json, --model, or --retain")
    return models, retains


def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(log_path), mode="a", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        root.addHandler(handler)


def cmd_transfer(args: argparse.Namespace) -> None:
    models, retains = _load_transfer_specs(args)
    log_path = args.log_file or (args.work_dir / "transfer.log")
    _setup_logging(log_path)

    orch = TransferOrchestrator(args)
    state: dict[str, Any] = {
        "started_at": now_utc(),
        "phase": "init",
        "models": {
            **{m["name"]: {"status": "pending"} for m in models},
            **{r["name"]: {"status": "pending"} for r in retains},
        },
    }
    orch.write_status(state)

    try:
        # Check 4090 .READY upfront so already-published models skip BJD/NXB packing & pulling.
        pending_models: list[dict[str, Any]] = []
        for spec in models:
            name = spec["name"]
            ready_payload = orch.check_4090_already_ready(name)
            if ready_payload is not None:
                logging.info(
                    "[skip] Already verified on 4090 NVMe (skipping pack/pull): %s",
                    name,
                )
                state["models"][name] = {"status": "ready", **ready_payload}
                orch.write_status(state)
            else:
                pending_models.append(spec)

        need_bjd = any(
            str(m.get("source", "nxb")).lower() == "bjd" for m in pending_models
        )
        if pending_models or retains:
            orch.sync_self(need_bjd=need_bjd)
            if args.min_nvme_free_gib > 0:
                orch.check_4090_nvme_space(args.min_nvme_free_gib)

        prep_futures: dict[str, Future[Path]] = {}
        with ThreadPoolExecutor(max_workers=1) as prep_pool:
            for spec in pending_models:
                prep_futures[spec["name"]] = prep_pool.submit(
                    orch.prepare_pack_on_nxb, spec, args.pull_streams
                )

            for spec in pending_models:
                name = spec["name"]
                state["phase"] = f"waiting_prepare:{name}"
                state["models"][name]["status"] = "preparing"
                orch.write_status(state)

                local_dir = prep_futures[name].result()
                state["phase"] = f"push_and_assemble:{name}"
                state["models"][name]["status"] = "pushing"
                orch.write_status(state)

                res = orch.push_and_assemble(spec, local_dir, lanes=args.push_lanes)
                state["models"][name] = {"status": "ready", **res}
                orch.write_status(state)

        for rspec in retains:
            name = rspec["name"]
            state["phase"] = f"build_retain:{name}"
            state["models"][name]["status"] = "building_local"
            orch.write_status(state)
            res = orch.run_remote_retain(rspec)
            state["models"][name] = {"status": "ready", **res}
            orch.write_status(state)

        state["phase"] = "done"
        orch.write_status(state)
        total = len(models) + len(retains)
        logging.info("ALL_MODELS_READY (%d/%d)", total, total)
    except Exception as exc:
        state["phase"] = "failed"
        state["error"] = str(exc)
        orch.write_status(state)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bit-exact lossless checkpoint delta packer, 4090 NVMe transfer orchestrator, assembler, and local RETAIN builder.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # pack
    p_pack = sub.add_parser(
        "pack",
        help="Pack a checkpoint into a verified lossless delta bundle (shuf_xor_zstd_u8).",
    )
    p_pack.add_argument(
        "--dest-name", required=True, help="Target checkpoint name on 4090."
    )
    p_pack.add_argument(
        "--ckpt-dir",
        type=Path,
        required=True,
        help="Source checkpoint directory containing actor/.",
    )
    p_pack.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the delta bundle.",
    )
    p_pack.add_argument(
        "--base-safetensors", type=Path, default=DEFAULT_NXB_BASE_SAFETENSORS
    )
    p_pack.add_argument(
        "--ref-vlm-pt",
        type=Path,
        default=None,
        help="Optional reference weights.pt to deduplicate frozen keys.",
    )
    p_pack.add_argument("--workers", type=int, default=16)
    p_pack.add_argument(
        "--require-complete",
        action="store_true",
        help="Require a real CHECKPOINT_COMPLETE.json inside --ckpt-dir (refuse synthetic fallback).",
    )

    # assemble
    p_asm = sub.add_parser(
        "assemble",
        help="Assemble a delta bundle onto 4090 NVMe + /home symlink mirror (667/667 SHA256 verified).",
    )
    p_asm.add_argument(
        "--pack-dir",
        type=Path,
        required=True,
        help="Delta bundle directory containing manifest.json & delta_weights.pt.",
    )
    p_asm.add_argument(
        "--ref-vlm-pt",
        type=Path,
        default=None,
        help="Reference weights.pt on 4090 if pack used frozen_ref keys.",
    )
    p_asm.add_argument(
        "--base-safetensors", type=Path, default=DEFAULT_4090_BASE_SAFETENSORS
    )
    p_asm.add_argument("--nvme-root", type=Path, default=DEFAULT_4090_NVME_ROOT)
    p_asm.add_argument(
        "--home-models-root", type=Path, default=DEFAULT_4090_HOME_MODELS_ROOT
    )
    p_asm.add_argument("--eval-fr3-script", type=Path, default=DEFAULT_4090_EVAL_FR3)
    p_asm.add_argument("--workers", type=int, default=8)
    p_asm.add_argument(
        "--skip-eval-fr3-check",
        action="store_true",
        help="Skip verifying [NVMe] entry via eval_fr3.py list.",
    )

    # build-retain
    p_ret = sub.add_parser(
        "build-retain",
        help="Build a local 146/667 LM-only RETAIN merge onto 4090 NVMe + /home mirror.",
    )
    p_ret.add_argument(
        "--name",
        required=True,
        help="Output model name (e.g. 20261203_D17_ep2_RETAIN_lm_a0.6).",
    )
    p_ret.add_argument(
        "--ft-name",
        default=None,
        help="Existing fine-tuned model name under NVMe/home models root.",
    )
    p_ret.add_argument(
        "--ft-dir",
        type=Path,
        default=None,
        help="Explicit fine-tuned checkpoint directory (overrides --ft-name).",
    )
    p_ret.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="Interpolation weight on fine-tuned LM parameters (default: 0.6).",
    )
    p_ret.add_argument(
        "--base-safetensors", type=Path, default=DEFAULT_4090_BASE_SAFETENSORS
    )
    p_ret.add_argument("--nvme-root", type=Path, default=DEFAULT_4090_NVME_ROOT)
    p_ret.add_argument(
        "--home-models-root", type=Path, default=DEFAULT_4090_HOME_MODELS_ROOT
    )
    p_ret.add_argument("--eval-fr3-script", type=Path, default=DEFAULT_4090_EVAL_FR3)
    p_ret.add_argument("--skip-eval-fr3-check", action="store_true")

    # transfer
    p_tr = sub.add_parser(
        "transfer",
        help="Pipelined BJD/NXB -> 4090 NVMe delta transfer, assembly, and optional local RETAIN build.",
    )
    p_tr.add_argument(
        "--spec-json",
        type=Path,
        default=None,
        help="JSON manifest with 'models' list (and optional 'retains' list).",
    )
    p_tr.add_argument(
        "--model",
        action="append",
        default=[],
        help="Repeatable inline spec: name=source:ckpt_dir[|pack_ref=...][|remote_ref=...] (source is 'bjd' or 'nxb').",
    )
    p_tr.add_argument(
        "--retain",
        action="append",
        default=[],
        help="Repeatable local 4090 RETAIN build after transfers: name=ft_name[:alpha].",
    )
    p_tr.add_argument("--work-dir", type=Path, default=DEFAULT_LOCAL_WORK_DIR)
    p_tr.add_argument("--status-json", type=Path, default=None)
    p_tr.add_argument("--log-file", type=Path, default=None)
    p_tr.add_argument("--bjd-host", default=DEFAULT_BJD_HOST)
    p_tr.add_argument(
        "--bjd-ports", default=",".join(str(x) for x in DEFAULT_BJD_PORTS)
    )
    p_tr.add_argument("--bjd-python", default=DEFAULT_BJD_PYTHON)
    p_tr.add_argument("--bjd-stage-dir", default=str(DEFAULT_BJD_STAGE_ROOT))
    p_tr.add_argument("--nxb-python", default=DEFAULT_NXB_PYTHON)
    p_tr.add_argument("--ssh-4090-host", default=DEFAULT_4090_SSH_HOST)
    p_tr.add_argument("--ssh-4090-port", type=int, default=DEFAULT_4090_SSH_PORT)
    p_tr.add_argument("--python-4090", default=DEFAULT_4090_PYTHON)
    p_tr.add_argument("--remote-4090-stage-dir", default=str(DEFAULT_4090_STAGE_ROOT))
    p_tr.add_argument("--pull-streams", type=int, default=9)
    p_tr.add_argument("--push-lanes", type=int, default=8)
    p_tr.add_argument("--pack-workers", type=int, default=16)
    p_tr.add_argument("--assemble-workers", type=int, default=8)
    p_tr.add_argument("--min-nvme-free-gib", type=float, default=20.0)
    p_tr.add_argument(
        "--keep-remote-pack",
        action="store_true",
        help="Do not delete staged delta pack on 4090 after verified assembly.",
    )
    p_tr.add_argument(
        "--keep-stage-packs",
        action="store_true",
        help="Do not delete BJD/NXB staged delta packs after verified pull/assembly.",
    )
    p_tr.add_argument(
        "--wait-complete",
        action="store_true",
        help="Poll for real CHECKPOINT_COMPLETE.json + full_weights.pt before packing each checkpoint (enforces --require-complete).",
    )
    p_tr.add_argument(
        "--require-complete",
        action="store_true",
        help="Require real CHECKPOINT_COMPLETE.json before packing (without polling).",
    )
    p_tr.add_argument(
        "--poll-interval",
        type=float,
        default=30.0,
        help="Polling interval in seconds when --wait-complete is enabled (default: 30).",
    )
    p_tr.add_argument(
        "--wait-timeout",
        type=float,
        default=0.0,
        help="Optional timeout in seconds for --wait-complete (0 = wait indefinitely).",
    )

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pack":
        pack_checkpoint(
            dest_name=args.dest_name,
            ckpt_dir=args.ckpt_dir,
            base_safetensors=args.base_safetensors,
            out_dir=args.out_dir,
            ref_vlm_pt=args.ref_vlm_pt,
            workers=args.workers,
            require_complete=args.require_complete,
        )
    elif args.command == "assemble":
        assemble_to_nvme(
            pack_dir=args.pack_dir,
            ref_vlm_pt=args.ref_vlm_pt,
            base_safetensors=args.base_safetensors,
            nvme_root=args.nvme_root,
            home_models_root=args.home_models_root,
            eval_fr3_script=args.eval_fr3_script,
            workers=args.workers,
            skip_eval_fr3_check=args.skip_eval_fr3_check,
        )
    elif args.command == "build-retain":
        build_retain_nvme(
            dest_name=args.name,
            ft_name=args.ft_name,
            ft_dir=args.ft_dir,
            alpha=args.alpha,
            base_safetensors=args.base_safetensors,
            nvme_root=args.nvme_root,
            home_models_root=args.home_models_root,
            eval_fr3_script=args.eval_fr3_script,
            skip_eval_fr3_check=args.skip_eval_fr3_check,
        )
    elif args.command == "transfer":
        cmd_transfer(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
