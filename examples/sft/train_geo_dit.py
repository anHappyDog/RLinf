#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch DDP SFT trainer for ``GeoDitPolicy`` (DINOv2-Base + 3D Geo + 8L/8L FM-DiT)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.data.datasets.openpi.mixture import NumericEpisodeCache  # noqa: E402
from rlinf.data.datasets.openpi_official.action_space import (  # noqa: E402
    fr3_link7_and_ee_fk,
)
from rlinf.data.datasets.openpi_official.qtarget import (  # noqa: E402
    normalize_qtarget_sample,
    qtarget_assets,
)
from rlinf.models.embodiment.geo_dit import (  # noqa: E402
    GeoDitConfig,
    GeoDitPolicy,
    apply_ext_bg_geometry_dropout,
    build_ee_grav_grip_state,
    build_ee_rot6d_grip_state,
    build_ext_plucker_channels,
    build_ext_target_channels,
    compose_cam2ee_cv,
    compose_wrist_cam2base_cv,
    compute_lighting_invariant_edge,
    dequantize_geo_i8,
    transform_ext_geo_to_ee_plucker,
    transform_ext_geo_to_robot_frame,
    transform_wri_geo_to_ee_plucker,
)
from rlinf.utils.logging import get_logger  # noqa: E402

LOGGER = get_logger()
_DEFAULT_VIEW_CHANNELS = {"primary": 4, "aux": 4, "wrist": 4}
_CAMERA_META_KEYS = (
    "primary_cam2base_cv",
    "aux_cam2base_cv",
    "primary_intrinsics",
    "aux_intrinsics",
    "calib_size",
)
_WRIST_CAMERA_META_KEYS = (
    "wrist_cam_pos_local",
    "wrist_cam_quat_local_wxyz",
    "wrist_intrinsics",
)
_STRIP_PREFIXES = ("_orig_mod.", "module.")
_DEFAULT_DINOV2_PATH = "/mnt/public/daibo/models/dinov2-base"
_LUMA_W = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32).reshape(3, 1, 1)


def _strip_key(key: str) -> str:
    clean = key
    for prefix in _STRIP_PREFIXES:
        while clean.startswith(prefix):
            clean = clean[len(prefix) :]
    return clean


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    raw = model
    while isinstance(raw, DDP) or hasattr(raw, "_orig_mod"):
        raw = raw.module if isinstance(raw, DDP) else raw._orig_mod
    return raw


def _clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    raw = _unwrap_model(model)
    return {_strip_key(k): v.detach().cpu() for k, v in raw.state_dict().items()}


class WeightEma:
    """Exponential moving average of model weights with standard step warmup."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"Expected ema_decay in (0, 1), got {decay}")
        self.decay = float(decay)
        raw = _unwrap_model(model)
        self.shadow: dict[str, torch.Tensor] = {
            _strip_key(k): v.detach().clone() for k, v in raw.state_dict().items()
        }

    def effective_decay(self, step: int) -> float:
        """Return warmed-up decay ``min(decay, (1 + step) / (10 + step))``."""
        return min(self.decay, float(1 + step) / float(10 + step))

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> float:
        """Update EMA shadow weights from ``model`` after optimizer step ``step``."""
        decay = self.effective_decay(step)
        one_minus_decay = 1.0 - decay
        raw = _unwrap_model(model)
        for key, value in raw.state_dict().items():
            clean = _strip_key(key)
            dst = self.shadow[clean]
            src = value.detach().to(device=dst.device, dtype=dst.dtype)
            if dst.is_floating_point():
                dst.lerp_(src, one_minus_decay)
            else:
                dst.copy_(src)
        return decay

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        """Return a clean CPU state_dict suitable for ``torch.save``."""
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_geo_dit_checkpoint(
    output_dir: str | Path,
    global_step: int,
    model: torch.nn.Module,
    model_cfg: GeoDitConfig,
    assets: dict[str, Any],
    *,
    ema: WeightEma | None = None,
) -> Path:
    """Save a Geo-DiT checkpoint matching the RLinf + ``load_policy_metadata`` contract."""
    step_dir = Path(output_dir) / f"global_step_{int(global_step)}"
    actor_dir = step_dir / "actor"
    weights_dir = actor_dir / "model_state_dict"
    upstream_dir = actor_dir / "upstream_assets"
    weights_dir.mkdir(parents=True, exist_ok=True)
    upstream_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_text(
        actor_dir / "config.json",
        json.dumps(model_cfg.to_dict(), indent=2) + "\n",
    )
    assets_text = json.dumps(assets, indent=2) + "\n"
    _atomic_write_text(actor_dir / "canonical_qtarget.json", assets_text)
    _atomic_write_text(upstream_dir / "canonical_qtarget.json", assets_text)

    weights_path = weights_dir / "full_weights.pt"
    tmp_weights = weights_path.with_name(f"full_weights.pt.tmp.{os.getpid()}")
    state_dict = ema.cpu_state_dict() if ema is not None else _clean_state_dict(model)
    torch.save(state_dict, tmp_weights)
    os.replace(tmp_weights, weights_path)

    marker = {
        "global_step": int(global_step),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "actor_path": str(actor_dir.resolve()),
        "model_type": "GeoDitPolicy",
        "ema_decay": float(ema.decay) if ema is not None else 0.0,
    }
    _atomic_write_text(
        step_dir / "CHECKPOINT_COMPLETE.json",
        json.dumps(marker) + "\n",
    )
    return step_dir


def augment_rgb_photometric(
    rgb_chw: np.ndarray,
    rng: np.random.Generator,
    *,
    gray_prob: float = 0.5,
) -> np.ndarray:
    """Apply strong photometric jitter to float32 ``[3, H, W]`` RGB in ``[0, 1]``.

    Breaks OpenGL color/lighting shortcuts via brightness, contrast, per-channel gain,
    saturation, gamma, and random grayscale (``p=0.5``). Never touches geometry tensors.
    """
    x = np.asarray(rgb_chw, dtype=np.float32)
    # Brightness + offset
    x = x * float(rng.uniform(0.55, 1.45)) + float(rng.uniform(-0.08, 0.08))
    # Contrast around per-image mean
    mean = float(x.mean())
    x = (x - mean) * float(rng.uniform(0.55, 1.45)) + mean
    # Per-channel color cast + saturation jitter
    ch_gain = rng.uniform(0.70, 1.30, size=(3, 1, 1)).astype(np.float32)
    x = x * ch_gain
    luma = (x * _LUMA_W).sum(axis=0, keepdims=True)
    sat = float(rng.uniform(0.30, 1.70))
    x = luma + (x - luma) * sat
    # Gamma jitter (linear vs sRGB / RTX tone-mapping invariance)
    x = np.clip(x, 1e-4, 1.0) ** float(rng.uniform(0.65, 1.55))
    # Random grayscale
    if gray_prob > 0.0 and float(rng.random()) < gray_prob:
        gray = (x * _LUMA_W).sum(axis=0, keepdims=True)
        x = np.repeat(gray, 3, axis=0)
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def build_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    dinov2_lr_scale: float = 0.1,
) -> list[dict[str, Any]]:
    """Split trainable params into DINOv2 (``0.1x`` LR) and DiT (``1.0x`` LR) groups."""
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {
        ("dit", True): [],
        ("dit", False): [],
        ("dinov2", True): [],
        ("dinov2", False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean = _strip_key(name)
        branch = "dinov2" if clean.startswith("dinov2.") else "dit"
        decay = param.ndim >= 2
        buckets[(branch, decay)].append(param)

    groups: list[dict[str, Any]] = []
    for (branch, decay), params in buckets.items():
        if not params:
            continue
        scale = float(dinov2_lr_scale) if branch == "dinov2" else 1.0
        groups.append(
            {
                "name": f"{branch}_{'decay' if decay else 'nodecay'}",
                "params": params,
                "lr": float(lr) * scale,
                "lr_scale": scale,
                "weight_decay": float(weight_decay) if decay else 0.0,
            }
        )
    return groups


def _rodrigues_rot(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


class GeoCacheDataset(Dataset):
    """Dataset joining sharded MoGe-2 int8 + RGB u8 memmaps with D18 qtarget parquets."""

    def __init__(
        self,
        cache_dir: str | Path,
        dataset_dir: str | Path,
        *,
        use_rgb: bool = True,
        use_robot_frame: bool = False,
        use_ee_plucker: bool = False,
        plucker_frame: str = "base",
        ext_mode: str = "plucker_moge",
        use_wrist_edge: bool = False,
        state_representation: str = "qpos8",
        ee_rot_noise_std: float = 0.02,
        ext_normal_drop_prob: float = 0.0,
        ext_bg_drop_prob: float = 0.0,
        aux_view_prob: float = 0.5,
        state_qpos_dropout_prob: float = 0.35,
        state_qpos_noise_std: float = 0.08,
        bbox_augment: bool = True,
        rgb_augment: bool = True,
        rgb_gray_prob: float = 0.5,
        cache_files: int = 8,
        seed: int = 0,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.use_rgb = bool(use_rgb)
        self.use_robot_frame = bool(use_robot_frame)
        self.use_ee_plucker = bool(use_ee_plucker)
        self.plucker_frame = str(plucker_frame)
        self.ext_mode = str(ext_mode)
        self.use_wrist_edge = bool(use_wrist_edge)
        self.state_representation = str(state_representation)
        self.ee_rot_noise_std = float(ee_rot_noise_std)
        self.ext_normal_drop_prob = float(ext_normal_drop_prob)
        self.ext_bg_drop_prob = float(ext_bg_drop_prob)
        if self.plucker_frame not in ("base", "ee_local"):
            raise ValueError(
                "Expected plucker_frame in ('base', 'ee_local'), "
                f"got {self.plucker_frame!r}"
            )
        if self.plucker_frame == "ee_local" and not self.use_ee_plucker:
            raise ValueError("plucker_frame='ee_local' requires use_ee_plucker=True")
        if self.ext_mode not in ("plucker_moge", "plucker_only", "plucker_rgb"):
            raise ValueError(
                "Expected ext_mode in ('plucker_moge', 'plucker_only', 'plucker_rgb'), "
                f"got {self.ext_mode!r}"
            )
        if self.ext_mode != "plucker_moge" and not self.use_ee_plucker:
            raise ValueError(f"ext_mode={self.ext_mode!r} requires use_ee_plucker=True")
        if self.ext_mode != "plucker_moge" and (
            self.ext_normal_drop_prob > 0.0 or self.ext_bg_drop_prob > 0.0
        ):
            raise ValueError(
                "ext_normal_drop_prob and ext_bg_drop_prob require "
                f"ext_mode='plucker_moge', got ext_mode={self.ext_mode!r} "
                f"(ext_normal_drop_prob={self.ext_normal_drop_prob}, "
                f"ext_bg_drop_prob={self.ext_bg_drop_prob})"
            )
        if self.use_ee_plucker and self.use_robot_frame:
            raise ValueError(
                "use_ee_plucker and use_robot_frame are mutually exclusive"
            )
        if self.use_ee_plucker and self.use_wrist_edge:
            raise ValueError("use_ee_plucker and use_wrist_edge are mutually exclusive")
        if self.state_representation not in ("qpos8", "ee_rot6d_grip", "ee_grav_grip"):
            raise ValueError(
                "Expected state_representation in ('qpos8', 'ee_rot6d_grip', 'ee_grav_grip'), "
                f"got {self.state_representation!r}"
            )
        if self.ee_rot_noise_std < 0.0:
            raise ValueError(
                f"Expected non-negative ee_rot_noise_std, got {self.ee_rot_noise_std}"
            )
        if not (0.0 <= self.ext_normal_drop_prob <= 1.0):
            raise ValueError(
                f"Expected ext_normal_drop_prob in [0, 1], got {self.ext_normal_drop_prob}"
            )
        if not (0.0 <= self.ext_bg_drop_prob <= 1.0):
            raise ValueError(
                f"Expected ext_bg_drop_prob in [0, 1], got {self.ext_bg_drop_prob}"
            )
        self.aux_view_prob = float(aux_view_prob)
        self.state_qpos_dropout_prob = float(state_qpos_dropout_prob)
        self.state_qpos_noise_std = float(state_qpos_noise_std)
        self.bbox_augment = bool(bbox_augment)
        self.rgb_augment = bool(rgb_augment)
        self.rgb_gray_prob = float(rgb_gray_prob)
        self.cache_files = int(cache_files)
        self.seed = int(seed)

        manifest = json.loads(
            (self.cache_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.geo_hw = (int(manifest["geo_hw"][0]), int(manifest["geo_hw"][1]))
        raw_rgb_hw = manifest.get("rgb_hw") or manifest["geo_hw"]
        self.cache_rgb_hw = (int(raw_rgb_hw[0]), int(raw_rgb_hw[1]))
        self.rgb_layout = str(manifest.get("rgb_layout") or "chw").lower()
        if self.rgb_layout not in ("chw", "hwc"):
            raise ValueError(f"Unsupported cache rgb_layout: {self.rgb_layout!r}")
        raw_ch = manifest.get("channels") or {}
        self.view_channels = {
            v: (
                len(raw_ch[v])
                if isinstance(raw_ch.get(v), list)
                else int(raw_ch.get(v, _DEFAULT_VIEW_CHANNELS[v]))
            )
            for v in _DEFAULT_VIEW_CHANNELS
        }
        self.shard_frames = {
            int(s["shard_id"]): int(s["total_frames"]) for s in manifest["shards"]
        }
        self.assets = qtarget_assets(self.dataset_dir)
        norm = self.assets["normalization"]
        if norm.get("time_grid") is not None:
            raise NotImplementedError(
                f"GeoCacheDataset does not support time_grid={norm['time_grid']!r}"
            )
        self.action_horizon = int(norm["action_horizon"])
        self.model_adapter = norm.get("model_adapter", {})
        self.schemas = norm["schemas"]

        train_rows: dict[str, dict[str, Any]] = {}
        for line in (
            (self.dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            if line.strip():
                row = json.loads(line)
                train_rows[row["catalog_id"]] = row

        need_cameras = self.use_robot_frame or self.use_ee_plucker
        req_cam_keys = (
            (*_CAMERA_META_KEYS, *_WRIST_CAMERA_META_KEYS)
            if self.use_ee_plucker
            else _CAMERA_META_KEYS
        )
        camera_rows: dict[str, dict[str, Any]] = {}
        cameras_path = self.cache_dir / "episode_cameras.jsonl"
        if need_cameras and cameras_path.is_file():
            for line in cameras_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cam_row = json.loads(line)
                    camera_rows[cam_row["catalog_id"]] = cam_row

        self.episodes: list[dict[str, Any]] = []
        ends: list[int] = []
        total = 0
        for line in (
            (self.cache_dir / "episode_index.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            if not line.strip():
                continue
            ep = json.loads(line)
            row = train_rows.get(ep["catalog_id"])
            if row is None:
                continue
            anchors = row.get("anchor_indices") or list(range(int(ep["frames"])))
            total += len(anchors)
            ep_entry: dict[str, Any] = {
                "shard_id": int(ep["shard_id"]),
                "shard_frame_offset": int(ep["shard_frame_offset"]),
                "frames": int(ep["frames"]),
                "bbox_primary_xyxy": ep.get("bbox_primary_xyxy"),
                "bbox_aux_xyxy": ep.get("bbox_aux_xyxy"),
                "valid_bbox": bool(ep.get("valid_bbox", True)),
                "valid_bbox_primary": bool(
                    ep.get("valid_bbox_primary", ep.get("valid_bbox", True))
                ),
                "valid_bbox_aux": bool(
                    ep.get("valid_bbox_aux", ep.get("valid_bbox", True))
                ),
                "row": row,
                "anchors": anchors,
            }
            if need_cameras:
                cid = ep["catalog_id"]
                cam_src = camera_rows.get(cid)
                if cam_src is None:
                    has_inline = all(ep.get(k) is not None for k in req_cam_keys)
                    if has_inline:
                        cam_src = ep
                    elif not cameras_path.is_file():
                        mode_flag = (
                            "use_ee_plucker=True"
                            if self.use_ee_plucker
                            else "use_robot_frame=True"
                        )
                        raise FileNotFoundError(
                            f"{mode_flag} requires {cameras_path} or inline "
                            f"camera fields in episode_index.jsonl (missing for {cid!r})"
                        )
                    else:
                        raise KeyError(
                            f"Missing camera metadata for catalog_id={cid!r} in {cameras_path}"
                        )
                missing = [k for k in req_cam_keys if cam_src.get(k) is None]
                if missing:
                    raise KeyError(
                        f"Incomplete camera metadata for catalog_id={cid!r}: missing {missing}"
                    )
                ep_entry["primary_cam2base_cv"] = np.asarray(
                    cam_src["primary_cam2base_cv"], dtype=np.float64
                )
                ep_entry["aux_cam2base_cv"] = np.asarray(
                    cam_src["aux_cam2base_cv"], dtype=np.float64
                )
                ep_entry["primary_intrinsics"] = tuple(
                    float(v) for v in cam_src["primary_intrinsics"]
                )
                ep_entry["aux_intrinsics"] = tuple(
                    float(v) for v in cam_src["aux_intrinsics"]
                )
                ep_entry["calib_size"] = (
                    int(cam_src["calib_size"][0]),
                    int(cam_src["calib_size"][1]),
                )
                if self.use_ee_plucker:
                    ep_entry["wrist_cam_pos_local"] = np.asarray(
                        cam_src["wrist_cam_pos_local"], dtype=np.float64
                    )
                    ep_entry["wrist_cam_quat_local_wxyz"] = np.asarray(
                        cam_src["wrist_cam_quat_local_wxyz"], dtype=np.float64
                    )
                    ep_entry["wrist_intrinsics"] = tuple(
                        float(v) for v in cam_src["wrist_intrinsics"]
                    )
            self.episodes.append(ep_entry)
            ends.append(total)
        if not self.episodes:
            raise RuntimeError(
                f"No overlapping episodes between {self.cache_dir} and {self.dataset_dir}"
            )
        self.ends = np.asarray(ends, dtype=np.int64)
        self._epoch = mp.Value("i", 0)
        self._numeric_cache: NumericEpisodeCache | None = None
        self._memmaps: dict[tuple[int, str], np.ndarray] = {}

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch.value = int(value)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_numeric_cache"] = None
        state["_memmaps"] = {}
        return state

    def __len__(self) -> int:
        return int(self.ends[-1])

    def _get_geo_memmap(self, shard_id: int, view: str) -> np.ndarray:
        key = (shard_id, f"geo:{view}")
        mm = self._memmaps.get(key)
        if mm is None:
            path = self.cache_dir / f"shard_{shard_id:03d}_{view}.i8"
            shape = (
                self.shard_frames[shard_id],
                self.view_channels[view],
                *self.geo_hw,
            )
            mm = np.memmap(path, dtype=np.int8, mode="r", shape=shape)
            self._memmaps[key] = mm
        return mm

    def _get_rgb_memmap(self, shard_id: int, view: str) -> np.ndarray:
        key = (shard_id, f"rgb:{view}")
        mm = self._memmaps.get(key)
        if mm is None:
            path = self.cache_dir / f"shard_{shard_id:03d}_{view}_rgb.u8"
            n = self.shard_frames[shard_id]
            shape = (
                (n, 3, *self.cache_rgb_hw)
                if self.rgb_layout == "chw"
                else (n, *self.cache_rgb_hw, 3)
            )
            mm = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
            self._memmaps[key] = mm
        return mm

    def _read_rgb_frame(
        self, shard_id: int, view: str, pos: int, rng: np.random.Generator
    ) -> torch.Tensor:
        raw = np.array(self._get_rgb_memmap(shard_id, view)[pos], copy=True)
        if self.rgb_layout == "hwc":
            raw = np.transpose(raw, (2, 0, 1))
        rgb = raw.astype(np.float32) / 255.0
        if self.rgb_augment:
            rgb = augment_rgb_photometric(rgb, rng, gray_prob=self.rgb_gray_prob)
        return torch.from_numpy(np.ascontiguousarray(rgb))

    def _read_qtarget(
        self, row: dict[str, Any], frame: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._numeric_cache is None:
            self._numeric_cache = NumericEpisodeCache(self.cache_files)
        cols = ["action", "observation.state", "observation.state_mask"]
        if row.get("action_mask_feature"):
            cols.append(row["action_mask_feature"])
        if row.get("supervision_mask_feature"):
            cols.append(row["supervision_mask_feature"])
        arrays = self._numeric_cache.read_columns(row, cols)

        frames = int(row["frames"])
        indices = frame + np.arange(self.action_horizon)
        valid = indices < frames
        selected = np.minimum(indices, frames - 1)
        actions = arrays["action"][selected].astype(np.float32)
        lo, hi = row["core_range"]
        valid &= (selected >= lo) & (selected < hi)
        if row.get("supervision_mask_feature"):
            valid &= (
                arrays[row["supervision_mask_feature"]]
                .reshape(-1)[selected]
                .astype(bool)
            )
        action_mask = valid[:, None] & np.isfinite(actions)
        if row.get("action_mask_feature"):
            action_mask &= arrays[row["action_mask_feature"]][selected].astype(bool)

        state_raw = arrays["observation.state"][frame].astype(np.float32)
        state_mask = arrays["observation.state_mask"][frame].astype(bool) & np.isfinite(
            state_raw
        )
        stats = self.schemas[row["schema_id"]]
        norm_state, norm_actions, ee_mask = normalize_qtarget_sample(
            state_raw, state_mask, actions, action_mask, stats, self.model_adapter
        )
        return norm_state, state_mask, norm_actions, ee_mask, state_raw

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ep_i = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[ep_i]
        offset = index - (int(self.ends[ep_i - 1]) if ep_i > 0 else 0)
        frame = int(ep["anchors"][offset])
        rng = np.random.default_rng([self.seed & 0xFFFFFFFF, self.epoch, index])

        norm_state, state_mask_raw, actions, action_mask, state_raw = (
            self._read_qtarget(ep["row"], frame)
        )
        fk_result: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if self.use_ee_plucker or self.state_representation in (
            "ee_rot6d_grip",
            "ee_grav_grip",
        ):
            q7 = np.where(state_mask_raw[:7], state_raw[:7], 0.0)
            fk_result = fr3_link7_and_ee_fk(q7)

        use_aux = float(rng.random()) < self.aux_view_prob
        ext_view = "aux" if use_aux else "primary"
        bbox_valid = ep["valid_bbox_aux"] if use_aux else ep["valid_bbox_primary"]
        bbox = (
            (ep["bbox_aux_xyxy"] if use_aux else ep["bbox_primary_xyxy"])
            if bbox_valid
            else None
        )
        shard_id = ep["shard_id"]
        shard_pos = ep["shard_frame_offset"] + frame

        if self.use_ee_plucker:
            assert fk_result is not None
            link7_pos, link7_rot, ee_pos, ee_rot = fk_result
            cam_mat = ep["aux_cam2base_cv"] if use_aux else ep["primary_cam2base_cv"]
            cam_intr = ep["aux_intrinsics"] if use_aux else ep["primary_intrinsics"]
            if self.plucker_frame == "ee_local":
                ext_cam_mat = compose_cam2ee_cv(cam_mat, ee_pos, ee_rot)
                ee_origin = np.zeros(3, dtype=np.float64)
            else:
                ext_cam_mat = cam_mat
                ee_origin = ee_pos
            if self.ext_mode == "plucker_moge":
                ext_raw = dequantize_geo_i8(
                    np.array(
                        self._get_geo_memmap(shard_id, ext_view)[shard_pos], copy=True
                    )
                )
                ext_geo = transform_ext_geo_to_ee_plucker(
                    ext_raw[:3],
                    ext_raw[3:4],
                    bbox,
                    cam2base_cv=ext_cam_mat,
                    intrinsics=cam_intr,
                    calib_size=ep["calib_size"],
                    ee_pos_base=ee_origin,
                    augment=self.bbox_augment,
                    rng=rng,
                )
            else:
                ext_rgb_u8: np.ndarray | None = None
                if self.ext_mode == "plucker_rgb":
                    ext_rgb_u8 = np.array(
                        self._get_rgb_memmap(shard_id, ext_view)[shard_pos], copy=True
                    )
                    if self.rgb_layout == "hwc":
                        ext_rgb_u8 = np.transpose(ext_rgb_u8, (2, 0, 1))
                ext_geo = build_ext_plucker_channels(
                    bbox,
                    self.geo_hw,
                    cam2base_cv=ext_cam_mat,
                    intrinsics=cam_intr,
                    calib_size=ep["calib_size"],
                    ee_pos_base=ee_origin,
                    ext_rgb=ext_rgb_u8,
                    augment=self.bbox_augment,
                    rng=rng,
                )
        elif self.use_robot_frame:
            ext_raw = dequantize_geo_i8(
                np.array(self._get_geo_memmap(shard_id, ext_view)[shard_pos], copy=True)
            )
            cam_mat = ep["aux_cam2base_cv"] if use_aux else ep["primary_cam2base_cv"]
            cam_intr = ep["aux_intrinsics"] if use_aux else ep["primary_intrinsics"]
            ext_geo = transform_ext_geo_to_robot_frame(
                ext_raw[:3],
                ext_raw[3:4],
                bbox,
                cam2base_cv=cam_mat,
                intrinsics=cam_intr,
                calib_size=ep["calib_size"],
                augment=self.bbox_augment,
                rng=rng,
            )
        else:
            ext_raw = dequantize_geo_i8(
                np.array(self._get_geo_memmap(shard_id, ext_view)[shard_pos], copy=True)
            )
            ext_geo = build_ext_target_channels(
                ext_raw[:3],
                ext_raw[3:4],
                bbox,
                augment=self.bbox_augment,
                rng=rng,
            )
        if self.ext_normal_drop_prob > 0.0 or self.ext_bg_drop_prob > 0.0:
            ext_geo = apply_ext_bg_geometry_dropout(
                ext_geo,
                normal_drop_prob=self.ext_normal_drop_prob,
                bg_drop_prob=self.ext_bg_drop_prob,
                rng=rng,
            )

        wri_raw = dequantize_geo_i8(
            np.array(self._get_geo_memmap(shard_id, "wrist")[shard_pos], copy=True)
        )
        if self.use_ee_plucker:
            assert fk_result is not None
            link7_pos, link7_rot, ee_pos, ee_rot = fk_result
            wri_cam2base_cv = compose_wrist_cam2base_cv(
                link7_pos,
                link7_rot,
                ep["wrist_cam_pos_local"],
                ep["wrist_cam_quat_local_wxyz"],
            )
            if self.plucker_frame == "ee_local":
                wri_cam_mat = compose_cam2ee_cv(wri_cam2base_cv, ee_pos, ee_rot)
                ee_origin = np.zeros(3, dtype=np.float64)
            else:
                wri_cam_mat = wri_cam2base_cv
                ee_origin = ee_pos
            wri_geo = transform_wri_geo_to_ee_plucker(
                wri_raw[:3],
                wri_raw[3:4],
                cam2base_cv=wri_cam_mat,
                intrinsics=ep["wrist_intrinsics"],
                calib_size=ep["calib_size"],
                ee_pos_base=ee_origin,
            )
        elif self.use_wrist_edge:
            if wri_raw.shape[0] == 5:
                wri_geo = wri_raw
            else:
                wri_u8 = np.array(
                    self._get_rgb_memmap(shard_id, "wrist")[shard_pos], copy=True
                )
                wri_hwc = (
                    np.transpose(wri_u8, (1, 2, 0))
                    if self.rgb_layout == "chw"
                    else wri_u8
                )
                edge = compute_lighting_invariant_edge(wri_hwc, self.geo_hw)
                wri_geo = torch.cat((wri_raw[:4], edge), dim=0)
        else:
            wri_geo = wri_raw[:4]

        if self.state_representation == "ee_rot6d_grip":
            assert fk_result is not None
            ee_rot = fk_result[3]
            if self.ee_rot_noise_std > 0.0:
                rotvec = rng.normal(0.0, self.ee_rot_noise_std, size=3)
                ee_rot = ee_rot @ _rodrigues_rot(rotvec)
            state = build_ee_rot6d_grip_state(ee_rot, float(norm_state[7]))
            state_mask = np.ones(7, dtype=bool)
            state_mask[:6] = bool(state_mask_raw[:7].all())
            state_mask[6] = bool(state_mask_raw[7])
        elif self.state_representation == "ee_grav_grip":
            assert fk_result is not None
            ee_rot = fk_result[3]
            if self.ee_rot_noise_std > 0.0:
                rotvec = rng.normal(0.0, self.ee_rot_noise_std, size=3)
                ee_rot = ee_rot @ _rodrigues_rot(rotvec)
            grip_valid = bool(state_mask_raw[7])
            grip_norm = float(norm_state[7]) if grip_valid else 0.0
            state = build_ee_grav_grip_state(ee_rot, grip_norm)
            state_mask = np.array([True, True, True, grip_valid], dtype=bool)
        else:
            state = norm_state.copy()
            state_mask = state_mask_raw.copy()
            if (
                self.state_qpos_dropout_prob > 0.0
                and float(rng.random()) < self.state_qpos_dropout_prob
            ):
                state[:7] = 0.0
                state_mask[:7] = False
            elif self.state_qpos_noise_std > 0.0:
                state[:7] = np.clip(
                    state[:7]
                    + rng.normal(0.0, self.state_qpos_noise_std, size=7).astype(
                        np.float32
                    ),
                    -1.0,
                    1.0,
                )

        sample: dict[str, torch.Tensor] = {
            "ext_geo": ext_geo,
            "wri_geo": wri_geo,
            "state": torch.from_numpy(state),
            "state_mask": torch.from_numpy(state_mask),
            "actions": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
        }
        if self.use_rgb:
            sample["ext_rgb"] = self._read_rgb_frame(shard_id, ext_view, shard_pos, rng)
            sample["wri_rgb"] = self._read_rgb_frame(shard_id, "wrist", shard_pos, rng)
        return sample


def cosine_warmup_lr(
    step: int, max_lr: float, min_lr: float, warmup_steps: int, total_steps: int
) -> float:
    """Compute linear-warmup + cosine-decay learning rate for 1-indexed ``step``."""
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * float(step) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _parse_save_steps(raw: str | None) -> set[int]:
    if not raw:
        return set()
    return {int(tok.strip()) for tok in raw.split(",") if tok.strip()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Geo-DiT v2 DDP SFT training."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=4250)
    ap.add_argument("--global-batch-size", type=int, default=512)
    ap.add_argument("--micro-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--dinov2-lr-scale", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--torch-compile", action="store_true")
    ap.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune"],
        default="default",
    )
    ap.add_argument("--use-rgb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rgb-hw", type=int, nargs=2, default=[126, 224])
    ap.add_argument("--dinov2-model-path", type=str, default=_DEFAULT_DINOV2_PATH)
    ap.add_argument("--freeze-dinov2", action="store_true")
    ap.add_argument("--rgb-drop-prob", type=float, default=0.30)
    ap.add_argument("--rgb-gray-prob", type=float, default=0.50)
    ap.add_argument("--no-rgb-aug", action="store_true")
    ap.add_argument("--use-robot-frame", action="store_true")
    ap.add_argument("--use-ee-plucker", action="store_true")
    ap.add_argument("--plucker-frame", choices=["base", "ee_local"], default="base")
    ap.add_argument(
        "--ext-mode",
        choices=["plucker_moge", "plucker_only", "plucker_rgb"],
        default="plucker_moge",
    )
    ap.add_argument("--use-wrist-edge", action="store_true")
    ap.add_argument("--use-qk-norm", action="store_true")
    ap.add_argument(
        "--state-representation",
        choices=["qpos8", "ee_rot6d_grip", "ee_grav_grip"],
        default="qpos8",
    )
    ap.add_argument("--ee-rot-noise-std", type=float, default=0.02)
    ap.add_argument("--ext-normal-drop-prob", type=float, default=0.0)
    ap.add_argument("--ext-bg-drop-prob", type=float, default=0.0)
    ap.add_argument("--aux-view-prob", type=float, default=0.5)
    ap.add_argument("--state-qpos-dropout-prob", type=float, default=0.35)
    ap.add_argument("--state-qpos-noise-std", type=float, default=0.08)
    ap.add_argument("--no-bbox-augment", action="store_true")
    ap.add_argument("--patch-size", type=int, default=12)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--enc-layers", type=int, default=8)
    ap.add_argument("--dec-layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--use-conv-stem", action="store_true")
    ap.add_argument("--use-time-view-bias", action="store_true")
    ap.add_argument("--num-t-samples", type=int, default=1)
    ap.add_argument(
        "--loss-balance", choices=["element", "subspace"], default="element"
    )
    ap.add_argument(
        "--time-sampling",
        choices=["logit_normal", "uniform", "uniform_stratified"],
        default="logit_normal",
    )
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--adam-beta2", type=float, default=0.95)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--save-at-steps", type=str, default="1063,2125,4250")
    ap.add_argument("--save-interval", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def _setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, local_rank, world_size, device


def main(argv: list[str] | None = None) -> None:
    """Run DDP SFT training for ``GeoDitPolicy`` v2."""
    args = parse_args(argv)
    rank, local_rank, world_size, device = _setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    step_batch = args.micro_batch_size * world_size
    if args.global_batch_size % step_batch != 0:
        raise ValueError(
            f"global_batch_size ({args.global_batch_size}) must be divisible by "
            f"micro_batch_size * world_size ({step_batch})"
        )
    grad_accum = args.global_batch_size // step_batch

    dataset = GeoCacheDataset(
        args.cache_dir,
        args.dataset_dir,
        use_rgb=args.use_rgb,
        use_robot_frame=args.use_robot_frame,
        use_ee_plucker=args.use_ee_plucker,
        plucker_frame=args.plucker_frame,
        ext_mode=args.ext_mode,
        use_wrist_edge=args.use_wrist_edge,
        state_representation=args.state_representation,
        ee_rot_noise_std=args.ee_rot_noise_std,
        ext_normal_drop_prob=args.ext_normal_drop_prob,
        ext_bg_drop_prob=args.ext_bg_drop_prob,
        aux_view_prob=args.aux_view_prob,
        state_qpos_dropout_prob=args.state_qpos_dropout_prob,
        state_qpos_noise_std=args.state_qpos_noise_std,
        bbox_augment=not args.no_bbox_augment,
        rgb_augment=not args.no_rgb_aug,
        rgb_gray_prob=args.rgb_gray_prob,
        seed=args.seed,
    )
    norm = dataset.assets["normalization"]
    if not (0.0 <= args.ema_decay < 1.0):
        raise ValueError(f"Expected ema_decay in [0, 1), got {args.ema_decay}")
    state_dim_map = {"qpos8": 8, "ee_rot6d_grip": 7, "ee_grav_grip": 4}
    ext_ch_map = {"plucker_moge": 12, "plucker_only": 8, "plucker_rgb": 11}
    model_cfg = GeoDitConfig(
        geo_hw=dataset.geo_hw,
        patch_size=args.patch_size,
        rgb_hw=(int(args.rgb_hw[0]), int(args.rgb_hw[1])),
        dim=args.dim,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        ext_channels=(
            ext_ch_map[args.ext_mode]
            if args.use_ee_plucker
            else (9 if args.use_robot_frame else 6)
        ),
        wri_channels=10 if args.use_ee_plucker else (5 if args.use_wrist_edge else 4),
        use_robot_frame=args.use_robot_frame,
        use_ee_plucker=args.use_ee_plucker,
        plucker_frame=args.plucker_frame,
        ext_mode=args.ext_mode,
        use_wrist_edge=args.use_wrist_edge,
        use_qk_norm=args.use_qk_norm,
        state_representation=args.state_representation,
        state_dim=state_dim_map[args.state_representation],
        use_rgb=args.use_rgb,
        dinov2_model_path=args.dinov2_model_path if args.use_rgb else None,
        freeze_dinov2=args.freeze_dinov2,
        rgb_drop_prob=args.rgb_drop_prob,
        action_horizon=int(norm["action_horizon"]),
        action_dim=int(norm["action_dim"]),
        time_sampling=args.time_sampling,
        use_conv_stem=args.use_conv_stem,
        use_time_view_bias=args.use_time_view_bias,
        num_t_samples=args.num_t_samples,
        loss_balance=args.loss_balance,
    )

    model: torch.nn.Module = GeoDitPolicy(model_cfg).to(device)
    if args.torch_compile:
        model = torch.compile(model, mode=args.compile_mode)
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DDP(model, **ddp_kwargs)

    ema: WeightEma | None = (
        WeightEma(model, args.ema_decay) if is_main and args.ema_decay > 0.0 else None
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "GeoDitPolicy ready: params=%.2fM (trainable=%.2fM), use_rgb=%s, "
            "ee_plucker=%s, plucker_frame=%s, ext_mode=%s, ext_normal_drop=%.2f, "
            "ext_bg_drop=%.2f, qk_norm=%s, state=%s, conv_stem=%s, view_bias=%s, "
            "num_t=%d, loss=%s, ema=%.4f, beta2=%.3f, world=%d, gbs=%d, mbs=%d, "
            "accum=%d, samples=%d",
            n_params / 1e6,
            n_trainable / 1e6,
            args.use_rgb,
            args.use_ee_plucker,
            args.plucker_frame,
            args.ext_mode,
            args.ext_normal_drop_prob,
            args.ext_bg_drop_prob,
            args.use_qk_norm,
            args.state_representation,
            args.use_conv_stem,
            args.use_time_view_bias,
            args.num_t_samples,
            args.loss_balance,
            args.ema_decay,
            args.adam_beta2,
            world_size,
            args.global_batch_size,
            args.micro_batch_size,
            grad_accum,
            len(dataset),
        )

    param_groups = build_optimizer_param_groups(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dinov2_lr_scale=args.dinov2_lr_scale,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, args.adam_beta2),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    sampler: DistributedSampler | None = (
        DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
        )
        if world_size > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    use_amp = device.type == "cuda" and args.precision == "bf16"
    save_steps = _parse_save_steps(args.save_at_steps) | {args.max_steps}
    metrics_path = args.output_dir / "train_metrics.jsonl"

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    dataset.epoch = epoch
    data_iter = iter(loader)
    step_t0 = time.monotonic()
    last_log_step = 0

    model.train()
    for step in range(1, args.max_steps + 1):
        base_lr = cosine_warmup_lr(
            step, args.lr, args.min_lr, args.warmup_steps, args.max_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = base_lr * float(group["lr_scale"])

        optimizer.zero_grad(set_to_none=True)
        accum_metrics = torch.zeros(4, device=device, dtype=torch.float64)

        for micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                dataset.epoch = epoch
                data_iter = iter(loader)
                batch = next(data_iter)

            ext_geo = batch["ext_geo"].to(device, non_blocking=True)
            wri_geo = batch["wri_geo"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            state_mask = batch["state_mask"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            action_mask = batch["action_mask"].to(device, non_blocking=True)
            ext_rgb = (
                batch["ext_rgb"].to(device, non_blocking=True)
                if "ext_rgb" in batch
                else None
            )
            wri_rgb = (
                batch["wri_rgb"].to(device, non_blocking=True)
                if "wri_rgb" in batch
                else None
            )

            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and micro < grad_accum - 1
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
                ):
                    loss, metrics = model(
                        ext_geo,
                        wri_geo,
                        state,
                        state_mask,
                        actions,
                        action_mask,
                        ext_rgb=ext_rgb,
                        wri_rgb=wri_rgb,
                    )
                (loss / float(grad_accum)).backward()

            accum_metrics[0] += metrics["loss"].double() / grad_accum
            accum_metrics[1] += metrics["position3"].double() / grad_accum
            accum_metrics[2] += metrics["rotation6"].double() / grad_accum
            accum_metrics[3] += metrics["gripper1"].double() / grad_accum

        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        all_finite = torch.isfinite(grad_norm_t).to(device=device, dtype=torch.int32)
        if world_size > 1:
            dist.all_reduce(all_finite, op=dist.ReduceOp.MIN)
        grad_norm = float(grad_norm_t)
        if bool(all_finite.item()):
            optimizer.step()
            if ema is not None:
                ema.update(model, step)
        else:
            optimizer.zero_grad(set_to_none=True)
            if is_main:
                LOGGER.warning(
                    "Skipping optimizer step %d due to non-finite grad_norm (rank0=%s)",
                    step,
                    grad_norm,
                )

        should_log = step in (1, 50, 500, args.max_steps) or (
            args.log_interval > 0 and step % args.log_interval == 0
        )
        if should_log:
            if world_size > 1:
                dist.all_reduce(accum_metrics, op=dist.ReduceOp.AVG)
            if is_main:
                dt = max(time.monotonic() - step_t0, 1e-6)
                steps_elapsed = max(step - last_log_step, 1)
                s_per_it = dt / float(steps_elapsed)
                last_log_step = step
                peak_hbm = (
                    torch.cuda.max_memory_allocated(device) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                record = {
                    "step": step,
                    "epoch": round(step * args.global_batch_size / len(dataset), 4),
                    "lr": base_lr,
                    "dinov2_lr": base_lr * args.dinov2_lr_scale
                    if args.use_rgb
                    else 0.0,
                    "loss": float(accum_metrics[0]),
                    "position3": float(accum_metrics[1]),
                    "rotation6": float(accum_metrics[2]),
                    "gripper1": float(accum_metrics[3]),
                    "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                    "s_per_it": s_per_it,
                    "peak_hbm_gb": peak_hbm,
                }
                LOGGER.info(
                    "step=%d/%d ep=%.3f lr=%.2e loss=%.5f pos3=%.5f rot6=%.5f grip1=%.5f gnorm=%.3f s/it=%.3f hbm=%.2fGB",
                    step,
                    args.max_steps,
                    record["epoch"],
                    base_lr,
                    record["loss"],
                    record["position3"],
                    record["rotation6"],
                    record["gripper1"],
                    grad_norm,
                    s_per_it,
                    peak_hbm,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                step_t0 = time.monotonic()

        should_save = step in save_steps or (
            args.save_interval > 0 and step % args.save_interval == 0
        )
        if should_save:
            if is_main:
                ckpt_dir = save_geo_dit_checkpoint(
                    args.output_dir, step, model, model_cfg, dataset.assets, ema=ema
                )
                LOGGER.info("Saved Geo-DiT checkpoint to %s", ckpt_dir)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
