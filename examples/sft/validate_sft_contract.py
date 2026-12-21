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

"""Unified Data-Config x Train-Config cross-validation for OpenPI/Pi0.5 SFT.

Enforces three non-bypassable validation layers before launching Ray workers:
  1. Data Contract Validation:
     - normalization.json SHA256 == contract.json["files"]["normalization.json"]
     - normalization.json["statistics_anchors_sha256"] == contract.json == sha256(statistics_anchors.json)
     - normalization.json["source_contract_sha256"] == sha256(resolve(train.jsonl).parent / "contract.json")
     - action_horizon, action_dim, action_representation consistency
     - Real CanonicalQtargetDataset batch outlier & finiteness audit
  2. Training Config Validation:
     - Optimizer LR/warmup/step invariants (lr > 0, 0 <= min_lr <= lr, 0 <= warmup < max_steps)
     - Schedule divisibility (save_interval % ae_lowrank_every == 0, save_at_steps divisibility)
     - Code wiring checks (save_dcp_checkpoint, ignore_frozen_submodules)
     - Batch size divisibility across active actor world size
     - ignore_frozen_submodules=true permitted only when frozen parameters exist
  3. Cross-Config Validation (Data Config x Train Config):
     - Auto-discovered COLLECTION_CONFIG.json 3D wrist/FOV randomization vs data.official.wrist_geom_aug
     - actor.model.openpi.qtarget_manifest_dir resolves to data.train_data_paths
     - actor.model.action_dim / num_action_chunks / action_horizon match dataset normalization.json
     - Checkpoint canonical_qtarget.json SHA256/normalization consistency & 667/667 tensor parity
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

_SFT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SFT_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.data.datasets.openpi_official.action_space import (  # noqa: E402
    action_dimension,
)
from rlinf.data.datasets.openpi_official.qtarget import (  # noqa: E402
    CanonicalQtargetDataset,
)
from rlinf.models.embodiment.openpi.checkpoint import (  # noqa: E402
    _convert_official_openpi_keys,
    _normalize_state_dict,
)
from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict  # noqa: E402

EXPECTED_PI05_TENSOR_COUNT = 667
DEFAULT_DRIVER_SAMPLE_EPISODES = 100
DEFAULT_CLI_SAMPLE_EPISODES = 100
DEFAULT_FRAMES_PER_EPISODE = 4
DEFAULT_MAX_STATE_GT3_RATE = 0.01
DEFAULT_MAX_ACTION_GT3_RATE = 0.02
WRIST_RPY_CONFLICT_DEG = 8.0
WRIST_FOVY_CONFLICT_FRAC = 0.08


class SftContractValidationError(ValueError):
    """Raised when one or more SFT contract validation layers fail."""

    def __init__(self, report: SftContractReport) -> None:
        self.report = report
        lines = [
            f"SFT contract validation failed with {len(report.errors)} error(s):",
            *(f"  - {err}" for err in report.errors),
        ]
        super().__init__("\n".join(lines))


@dataclass
class DataContractReport:
    dataset_dir: Path
    normalization_sha_match: bool = False
    statistics_anchors_sha_match: bool = False
    source_contract_sha_match: bool | None = None
    action_horizon: int | None = None
    action_dim: int | None = None
    action_representation: str | None = None
    sampled_episodes: int = 0
    sampled_chunks: int = 0
    state_gt3_max_pct: float | None = None
    state_gt3_per_dim_pct: list[float] = field(default_factory=list)
    action_gt3_max_pct: float | None = None
    action_gt3_per_dim_pct: list[float] = field(default_factory=list)
    action_min_per_dim: list[float] = field(default_factory=list)
    action_max_per_dim: list[float] = field(default_factory=list)


@dataclass
class TrainConfigReport:
    lr: float | None = None
    min_lr: float | None = None
    lr_warmup_steps: int | None = None
    max_steps: int | None = None
    save_interval: int | None = None
    save_at_steps: list[int] = field(default_factory=list)
    ae_lowrank_every: int = 0
    ae_lowrank_rank: int = 0
    ae_prox_shrink: float = 1.0
    ae_lowrank_start_layer: int = 0
    ae_lowrank_mlp_only: bool = False
    world_size: int | None = None
    micro_batch_size: int | None = None
    physical_micro_batch_size: int | None = None
    global_batch_size: int | None = None
    sharding_strategy: str = ""
    hybrid_shard_size: int | None = None
    save_dcp_checkpoint: bool = True
    ignore_frozen_submodules: bool = False
    has_frozen_params: bool = False
    vlm_freeze_start: int | None = None
    vlm_freeze_end: int | None = None
    semantic_motor_enabled: bool = False
    semantic_motor_lora_rank: int = 32
    torch_compile: bool = False
    vlm_ce_weight: float = 0.0
    vlm_ce_batch_size: int = 0
    vlm_ce_data_path: str | None = None


@dataclass
class CrossConfigReport:
    wrist_geom_aug: bool = False
    dataset_wrist_rpy_deg: float = 0.0
    dataset_fovy_dev: float = 0.0
    wrist_rand_source: str = "none_found"
    qtarget_manifest_matches_train_path: bool | None = None
    model_action_dim: int | None = None
    model_num_action_chunks: int | None = None
    openpi_action_horizon: int | None = None
    checkpoint_qtarget_sha256: str | None = None
    checkpoint_qtarget_matches_dataset: bool | None = None
    checkpoint_qtarget_matches_stage1: bool | None = None
    tensor_count: int | None = None
    vlm_l10_17_is_base: bool | None = None
    ae_l10_17_is_base: bool | None = None
    ae_l0_9_matches_stage1: bool | None = None
    vlm_l0_9_matches_stage1: bool | None = None


@dataclass
class SftContractReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: DataContractReport | None = None
    train: TrainConfigReport | None = None
    cross: CrossConfigReport | None = None
    config_label: str = ""
    model_path: Path | None = None

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def format_summary(self) -> str:
        lines = ["=== SFT CONTRACT VALIDATION SUMMARY ==="]
        if self.config_label:
            lines.append(f"  config           : {self.config_label}")
        if self.model_path is not None:
            lines.append(f"  model_path       : {self.model_path}")
        if self.data is not None:
            d = self.data
            if self.cross is not None:
                c = self.cross
                lines.append(
                    f"  dataset          : {d.dataset_dir} "
                    f"(3D wrist rpy=±{c.dataset_wrist_rpy_deg:.1f}deg, "
                    f"fovy=±{c.dataset_fovy_dev * 100:.0f}%, src={c.wrist_rand_source})"
                )
            else:
                lines.append(f"  dataset          : {d.dataset_dir}")
            lines.append(
                f"  data provenance  : norm_sha_ok={d.normalization_sha_match}, "
                f"anchors_sha_ok={d.statistics_anchors_sha_match}, "
                f"source_contract_ok={d.source_contract_sha_match}"
            )
            lines.append(
                f"  action schema    : repr={d.action_representation}, "
                f"H={d.action_horizon}, D={d.action_dim}"
            )
            if d.sampled_chunks > 0:
                lines.append(
                    f"  norm batch audit : eps={d.sampled_episodes}, chunks={d.sampled_chunks}"
                )
                lines.append(
                    f"    state  |s|>3   : max={d.state_gt3_max_pct:.3f}%, "
                    f"per_dim={d.state_gt3_per_dim_pct}"
                )
                lines.append(
                    f"    action |a|>3   : max={d.action_gt3_max_pct:.3f}%, "
                    f"per_dim={d.action_gt3_per_dim_pct}"
                )
                lines.append(
                    f"    action range   : min={d.action_min_per_dim}, "
                    f"max={d.action_max_per_dim}"
                )
        if self.train is not None:
            t = self.train
            lines.append(
                f"  optim / steps    : lr={t.lr}, min_lr={t.min_lr}, "
                f"warmup={t.lr_warmup_steps}, max_steps={t.max_steps}, "
                f"save_interval={t.save_interval}, save_at_steps={t.save_at_steps}"
            )
            lines.append(
                f"  batch / world    : world_size={t.world_size}, "
                f"mbs={t.micro_batch_size}, pmbs={t.physical_micro_batch_size}, "
                f"gbs={t.global_batch_size}"
            )
            lines.append(
                f"  fsdp / freeze    : sharding={t.sharding_strategy}, "
                f"hybrid_size={t.hybrid_shard_size}, save_dcp={t.save_dcp_checkpoint}, "
                f"ignore_frozen={t.ignore_frozen_submodules} "
                f"(has_frozen={t.has_frozen_params}), "
                f"vlm_freeze={t.vlm_freeze_start}..{t.vlm_freeze_end}, "
                f"semantic_motor={t.semantic_motor_enabled}(r={t.semantic_motor_lora_rank}), "
                f"torch_compile={t.torch_compile}"
            )
            lines.append(
                f"  AE lowrank       : every={t.ae_lowrank_every}, rank={t.ae_lowrank_rank}, "
                f"shrink={t.ae_prox_shrink}, start={t.ae_lowrank_start_layer}, "
                f"mlp_only={t.ae_lowrank_mlp_only}"
            )
            if t.vlm_ce_weight > 0.0:
                lines.append(
                    f"  VLM CE co-train  : weight={t.vlm_ce_weight}, "
                    f"batch_size={t.vlm_ce_batch_size}, data={t.vlm_ce_data_path}"
                )
        if self.cross is not None:
            c = self.cross
            lines.append(
                f"  cross config     : wrist_geom_aug={c.wrist_geom_aug}, "
                f"qtarget_dir_match={c.qtarget_manifest_matches_train_path}, "
                f"model(D={c.model_action_dim}, chunks={c.model_num_action_chunks}, "
                f"H={c.openpi_action_horizon})"
            )
            if c.checkpoint_qtarget_sha256 is not None or c.tensor_count is not None:
                lines.append(
                    f"  ckpt parity      : tensors={c.tensor_count}, "
                    f"qtarget_ds_match={c.checkpoint_qtarget_matches_dataset}, "
                    f"qtarget_s1_match={c.checkpoint_qtarget_matches_stage1}, "
                    f"VLM_L10_17==base={c.vlm_l10_17_is_base}, "
                    f"AE_L0_9==s1={c.ae_l0_9_matches_stage1}, "
                    f"AE_L10_17==base={c.ae_l10_17_is_base}"
                )
        for w in self.warnings:
            lines.append(f"WARN: {w}")
        return "\n".join(lines)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_select(cfg: DictConfig, key: str, default: Any = None) -> Any:
    try:
        val = OmegaConf.select(cfg, key, default=default)
    except Exception:
        return default
    return default if val is None else val


def _is_missing_value(cfg: DictConfig, key: str) -> bool:
    try:
        if OmegaConf.is_missing(cfg, key):
            return True
    except Exception:
        pass
    try:
        val = OmegaConf.select(cfg, key, throw_on_missing=True)
        return val is None
    except Exception:
        return True


def _as_path_or_none(val: Any) -> Path | None:
    if isinstance(val, Path):
        return val
    if isinstance(val, str) and val.strip():
        return Path(val)
    return None


def _resolve_weights_file(ckpt: Path) -> Path:
    if ckpt.is_file():
        return ckpt
    for rel in ("model.safetensors", "actor/model_state_dict/full_weights.pt"):
        cand = ckpt / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No model.safetensors or actor/model_state_dict/full_weights.pt under {ckpt}"
    )


def _load_converted_sd(ckpt: Path) -> dict[str, torch.Tensor]:
    weights_file = _resolve_weights_file(ckpt)
    if weights_file.suffix == ".safetensors":
        raw = safetensors.torch.load_file(str(weights_file), device="cpu")
    else:
        try:
            raw = as_state_dict(
                torch.load(
                    str(weights_file),
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
            )
        except Exception:
            raw = as_state_dict(
                torch.load(str(weights_file), map_location="cpu", weights_only=False)
            )
    return _convert_official_openpi_keys(_normalize_state_dict(raw), str(weights_file))


def _inspect_converted_key_count(ckpt: Path) -> int:
    """Count converted tensor keys without materializing full payloads in RAM."""
    weights_file = _resolve_weights_file(ckpt)
    if weights_file.suffix == ".safetensors":
        with safetensors.safe_open(
            str(weights_file), framework="pt", device="cpu"
        ) as handle:
            raw_keys = list(handle.keys())
        norm_keys = _normalize_state_dict(dict.fromkeys(raw_keys))
        if not any(k.startswith("paligemma_with_expert.") for k in norm_keys):
            return len(norm_keys)
        return len(_load_converted_sd(ckpt))

    try:
        raw = as_state_dict(
            torch.load(
                str(weights_file),
                map_location="meta",
                weights_only=True,
                mmap=True,
            )
        )
    except Exception:
        try:
            raw = as_state_dict(
                torch.load(
                    str(weights_file),
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
            )
        except Exception:
            return len(_load_converted_sd(ckpt))

    norm = _normalize_state_dict(raw)
    if not any(k.startswith("paligemma_with_expert.") for k in norm):
        return len(norm)
    return len(_load_converted_sd(ckpt))


def _find_checkpoint_qtarget_json(ckpt: Path) -> Path | None:
    if not ckpt.is_dir():
        return None
    for rel in (
        "actor/upstream_assets/canonical_qtarget.json",
        "upstream_assets/canonical_qtarget.json",
        "assets/canonical_qtarget.json",
    ):
        cand = ckpt / rel
        if cand.is_file():
            return cand
    return None


def _count_rank_spec(spec: str) -> int | None:
    spec = spec.strip()
    if not spec or spec.lower() == "all":
        return None
    total = 0
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            # resource_ranks:process_ranks -> process count is right-hand side
            _, token = token.split(":", 1)
            token = token.strip()
        if token.lower() == "all":
            return None
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                return 0
            total += hi - lo + 1
        else:
            int(token)
            total += 1
    return total


def parse_actor_world_size(cfg: DictConfig) -> int | None:
    """Derive actor process count from cluster.component_placement."""
    cp = _safe_select(cfg, "cluster.component_placement", default=None)
    if cp is None:
        return None
    container = (
        OmegaConf.to_container(cp, resolve=True) if OmegaConf.is_config(cp) else cp
    )
    if not isinstance(container, dict):
        return None

    actor_spec: Any = None
    for k, v in container.items():
        names = [part.strip() for part in str(k).split(",")]
        if "actor" in names:
            actor_spec = v
            break
    if actor_spec is None:
        return None
    if isinstance(actor_spec, dict):
        actor_spec = actor_spec.get("placement")
    if isinstance(actor_spec, int):
        return 1
    if isinstance(actor_spec, str):
        return _count_rank_spec(actor_spec)
    return None


def _extract_wrist_rand_from_meta(meta: dict[str, Any]) -> tuple[float, float] | None:
    rand = meta.get("randomization")
    if not isinstance(rand, dict):
        cfg_sub = meta.get("config")
        if isinstance(cfg_sub, dict):
            rand = cfg_sub.get("randomization")
    if not isinstance(rand, dict):
        return None
    if "wrist_rpy_deg" not in rand and "fovy_scale_range" not in rand:
        return None
    rpy = rand.get("wrist_rpy_deg")
    fovy = rand.get("fovy_scale_range")
    max_rpy = (
        max((abs(float(x)) for x in rpy), default=0.0)
        if isinstance(rpy, (list, tuple))
        else (abs(float(rpy)) if isinstance(rpy, (int, float)) else 0.0)
    )
    max_fovy = (
        max((abs(float(x) - 1.0) for x in fovy), default=0.0)
        if isinstance(fovy, (list, tuple))
        else 0.0
    )
    return max_rpy, max_fovy


def detect_dataset_wrist_randomization(dataset_dir: Path) -> tuple[float, float, str]:
    """Auto-discover 3D wrist/FOV randomization via train.jsonl -> source_npz -> COLLECTION_CONFIG.json."""
    checked: set[Path] = set()
    candidates: list[Path] = []

    # 1. Auto-discover COLLECTION_CONFIG.json from train.jsonl -> source_npz ancestor dirs
    train_jsonl = dataset_dir / "train.jsonl"
    if train_jsonl.is_file():
        try:
            with train_jsonl.open("r", encoding="utf-8") as f:
                for idx, raw_line in enumerate(f):
                    if idx >= 5:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    source_npz = row.get("source_npz")
                    if isinstance(source_npz, str) and source_npz:
                        cur = Path(source_npz).parent
                        for _ in range(5):
                            cand = cur / "COLLECTION_CONFIG.json"
                            if cand not in checked:
                                checked.add(cand)
                                candidates.append(cand)
                            if cur.parent == cur:
                                break
                            cur = cur.parent
                        break
        except Exception:
            pass

    # 2. Check dataset_dir and resolved upstream canonical directory for metadata JSONs
    search_dirs = [dataset_dir]
    if train_jsonl.exists():
        up_dir = train_jsonl.resolve().parent
        if up_dir != dataset_dir.resolve():
            search_dirs.append(up_dir)
    for base in search_dirs:
        for name in (
            "COLLECTION_CONFIG.json",
            "READY.json",
            "dataset_info.json",
            "summary.json",
            "pipeline_config.json",
        ):
            cand = base / name
            if cand not in checked:
                checked.add(cand)
                candidates.append(cand)

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            meta = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        extracted = _extract_wrist_rand_from_meta(meta)
        if extracted is not None:
            return extracted[0], extracted[1], str(cand)

    # 3. Fallback heuristic only when no metadata JSON exists on disk
    if (
        "D17" in dataset_dir.name
        or "clean-cont" in dataset_dir.name
        or "datapipeline" in dataset_dir.name
    ):
        return 12.0, 0.12, "name_heuristic"
    return 0.0, 0.0, "none_found"


def load_hydra_cfg(config_path: Path, overrides: list[str] | None = None) -> DictConfig:
    """Compose a Hydra YAML config with its full defaults hierarchy and overrides."""
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config YAML not found: {config_path}")

    # Pass overrides verbatim so Hydra struct mode rejects misspelled bare keys.
    hydra_overrides = [ov.strip() for ov in (overrides or []) if ov.strip()]

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base="1.1"):
        cfg = compose(config_name=config_path.stem, overrides=hydra_overrides)
    return cfg


# ---------------------------------------------------------------------------
# Layer 1: Data Contract Validation
# ---------------------------------------------------------------------------


def validate_data_contract(
    dataset_dir: Path,
    model_path: Path,
    *,
    sample_episodes: int = DEFAULT_DRIVER_SAMPLE_EPISODES,
    frames_per_episode: int = DEFAULT_FRAMES_PER_EPISODE,
    max_state_gt3_rate: float = DEFAULT_MAX_STATE_GT3_RATE,
    max_action_gt3_rate: float = DEFAULT_MAX_ACTION_GT3_RATE,
    numeric_cache_dir: Path | str | None = None,
) -> tuple[list[str], DataContractReport, dict[str, Any] | None]:
    """Verify dataset contract hashes, action schema consistency, and real batch stats."""
    errs: list[str] = []
    report = DataContractReport(dataset_dir=dataset_dir)

    if not dataset_dir.is_dir():
        errs.append(f"[Layer 1: Data] Dataset directory does not exist: {dataset_dir}")
        return errs, report, None

    norm_path = dataset_dir / "normalization.json"
    contract_path = dataset_dir / "contract.json"
    train_jsonl = dataset_dir / "train.jsonl"
    if not norm_path.is_file():
        errs.append(f"[Layer 1: Data] Missing normalization.json under {dataset_dir}")
    if not contract_path.is_file():
        errs.append(f"[Layer 1: Data] Missing contract.json under {dataset_dir}")
    if not train_jsonl.is_file():
        errs.append(f"[Layer 1: Data] Missing train.jsonl under {dataset_dir}")
    if errs:
        return errs, report, None

    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract_files = contract.get("files", {})

    # 1a. normalization.json SHA256 == contract.json["files"]["normalization.json"]
    norm_sha = _sha256_file(norm_path)
    expected_norm_sha = contract_files.get("normalization.json")
    report.normalization_sha_match = bool(
        expected_norm_sha and norm_sha == expected_norm_sha
    )
    if not report.normalization_sha_match:
        errs.append(
            f"[Layer 1: Data] normalization.json SHA256 mismatch vs contract.json: "
            f"file={norm_sha[:12]} != contract={str(expected_norm_sha)[:12]}."
        )

    # 1b. statistics_anchors_sha256 == contract.json == sha256(statistics_anchors.json)
    sa_norm = norm.get("statistics_anchors_sha256")
    sa_contract = contract_files.get("statistics_anchors.json")
    sa_file = dataset_dir / "statistics_anchors.json"
    sa_file_sha = _sha256_file(sa_file) if sa_file.is_file() else None
    report.statistics_anchors_sha_match = bool(
        sa_norm
        and sa_contract
        and sa_file_sha
        and sa_norm == sa_contract == sa_file_sha
    )
    if not report.statistics_anchors_sha_match:
        errs.append(
            "[Layer 1: Data] Foreign or corrupted normalization statistics_anchors_sha256: "
            f"norm={str(sa_norm)[:12]}, contract={str(sa_contract)[:12]}, "
            f"file={str(sa_file_sha)[:12]}."
        )

    # 1c. source_contract_sha256 == sha256(resolve(train.jsonl).parent / "contract.json")
    sc_norm = norm.get("source_contract_sha256")
    resolved_train_dir = train_jsonl.resolve().parent
    up_contract = resolved_train_dir / "contract.json"
    if resolved_train_dir != dataset_dir.resolve() and up_contract.is_file():
        up_sha = _sha256_file(up_contract)
        report.source_contract_sha_match = bool(sc_norm and sc_norm == up_sha)
        if not report.source_contract_sha_match:
            errs.append(
                "[Layer 1: Data] Foreign/transplanted normalization source_contract_sha256: "
                f"norm={str(sc_norm)[:12]} != upstream contract.json={up_sha[:12]} "
                f"({up_contract})."
            )
    elif sc_norm is None:
        report.source_contract_sha_match = False
        errs.append(
            "[Layer 1: Data] Missing source_contract_sha256 in normalization.json."
        )
    else:
        report.source_contract_sha_match = True

    # 1d. action_horizon, action_dim, action_representation consistency
    raw_horizon = norm.get("action_horizon")
    raw_dim = norm.get("action_dim")
    action_repr = (norm.get("model_adapter") or {}).get("action_representation")
    report.action_representation = str(action_repr) if action_repr is not None else None
    try:
        action_horizon = int(raw_horizon)
        if action_horizon <= 0:
            raise ValueError("non-positive")
        report.action_horizon = action_horizon
    except Exception:
        errs.append(
            f"[Layer 1: Data] Invalid action_horizon in normalization.json: {raw_horizon!r}"
        )
        return errs, report, norm

    try:
        action_dim = int(raw_dim)
        if action_dim <= 0:
            raise ValueError("non-positive")
        report.action_dim = action_dim
    except Exception:
        errs.append(
            f"[Layer 1: Data] Invalid action_dim in normalization.json: {raw_dim!r}"
        )
        return errs, report, norm

    if not action_repr:
        errs.append(
            "[Layer 1: Data] Missing model_adapter.action_representation in normalization.json."
        )
    else:
        try:
            expected_dim = action_dimension(str(action_repr))
            if action_dim != expected_dim:
                errs.append(
                    f"[Layer 1: Data] action_dim={action_dim} is inconsistent with "
                    f"action_representation={action_repr!r} (expected dim={expected_dim})."
                )
        except ValueError as exc:
            errs.append(f"[Layer 1: Data] {exc}")

    schemas = norm.get("schemas") or {}
    if not isinstance(schemas, dict) or not schemas:
        errs.append("[Layer 1: Data] normalization.json has empty or invalid schemas.")
    else:
        for schema_name, schema_val in schemas.items():
            act_stats = (schema_val or {}).get("action") or {}
            for stat_key in ("mean", "std", "q01", "q99"):
                vals = act_stats.get(stat_key)
                if isinstance(vals, list) and len(vals) != action_dim:
                    errs.append(
                        f"[Layer 1: Data] Schema {schema_name!r} action.{stat_key} has "
                        f"len={len(vals)} != action_dim={action_dim}."
                    )

    # 1e. Real CanonicalQtargetDataset batch outlier & finiteness audit
    try:
        ds_kwargs: dict[str, Any] = {
            "model_path": model_path,
            "split": "train",
            "action_horizon": action_horizon,
        }
        if numeric_cache_dir is not None:
            ds_kwargs["numeric_cache_dir"] = numeric_cache_dir
        ds = CanonicalQtargetDataset(dataset_dir, **ds_kwargs)
    except Exception as exc:
        errs.append(
            f"[Layer 1: Data] Failed to initialize CanonicalQtargetDataset({dataset_dir}): {exc}"
        )
        return errs, report, norm

    n_eps = len(ds.episodes)
    if n_eps == 0:
        errs.append(f"[Layer 1: Data] Dataset {dataset_dir} has 0 training episodes.")
        return errs, report, norm

    ep_ids = np.linspace(0, n_eps - 1, min(sample_episodes, n_eps), dtype=int)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    amasks: list[np.ndarray] = []
    for ep in ep_ids:
        lo = int(ds.ends[ep - 1]) if ep > 0 else 0
        hi = int(ds.ends[ep])
        if hi <= lo:
            continue
        idxs = np.linspace(lo, hi - 1, min(frames_per_episode, hi - lo), dtype=int)
        for idx in idxs:
            _, _, st, act, amask = ds.numeric_item(int(idx))
            states.append(st)
            actions.append(act)
            amasks.append(amask)

    if not states:
        errs.append(
            f"[Layer 1: Data] No valid training chunks sampled from {dataset_dir}."
        )
        return errs, report, norm

    s_arr = np.stack(states, axis=0)
    a_arr = np.stack(actions, axis=0)
    m_arr = np.stack(amasks, axis=0)

    if a_arr.shape[1] != action_horizon or a_arr.shape[-1] != action_dim:
        errs.append(
            f"[Layer 1: Data] Sampled action chunk shape {tuple(a_arr.shape[1:])} "
            f"does not match (action_horizon={action_horizon}, action_dim={action_dim})."
        )

    if not np.isfinite(s_arr).all():
        errs.append(
            "[Layer 1: Data] Non-finite values found in normalized training states."
        )
    if not np.isfinite(a_arr[m_arr]).all():
        errs.append(
            "[Layer 1: Data] Non-finite values found in normalized training actions."
        )

    s_gt3_per_dim = (np.abs(s_arr) > 3.0).mean(axis=0)
    a_gt3_per_dim = np.array(
        [
            float((np.abs(a_arr[:, :, d][m_arr[:, :, d]]) > 3.0).mean())
            if m_arr[:, :, d].any()
            else 0.0
            for d in range(a_arr.shape[-1])
        ],
        dtype=np.float64,
    )
    a_min_per_dim = np.array(
        [
            float(a_arr[:, :, d][m_arr[:, :, d]].min()) if m_arr[:, :, d].any() else 0.0
            for d in range(a_arr.shape[-1])
        ],
        dtype=np.float64,
    )
    a_max_per_dim = np.array(
        [
            float(a_arr[:, :, d][m_arr[:, :, d]].max()) if m_arr[:, :, d].any() else 0.0
            for d in range(a_arr.shape[-1])
        ],
        dtype=np.float64,
    )

    report.sampled_episodes = int(len(ep_ids))
    report.sampled_chunks = int(len(s_arr))
    report.state_gt3_max_pct = float(s_gt3_per_dim.max() * 100.0)
    report.state_gt3_per_dim_pct = [round(float(x * 100.0), 3) for x in s_gt3_per_dim]
    report.action_gt3_max_pct = float(a_gt3_per_dim.max() * 100.0)
    report.action_gt3_per_dim_pct = [round(float(x * 100.0), 3) for x in a_gt3_per_dim]
    report.action_min_per_dim = [round(float(x), 2) for x in a_min_per_dim]
    report.action_max_per_dim = [round(float(x), 2) for x in a_max_per_dim]

    bad_s = [
        (d, float(r)) for d, r in enumerate(s_gt3_per_dim) if r >= max_state_gt3_rate
    ]
    if bad_s:
        errs.append(
            f"[Layer 1: Data] Normalized state |s_norm| > 3.0 exceeds "
            f"{max_state_gt3_rate * 100:.1f}%: "
            + ", ".join(f"dim{d}={r * 100:.2f}%" for d, r in bad_s)
        )
    bad_a = [
        (d, float(r)) for d, r in enumerate(a_gt3_per_dim) if r >= max_action_gt3_rate
    ]
    if bad_a:
        errs.append(
            f"[Layer 1: Data] Normalized action |a_norm| > 3.0 exceeds "
            f"{max_action_gt3_rate * 100:.1f}%: "
            + ", ".join(
                f"dim{d}={r * 100:.2f}% (range=[{a_min_per_dim[d]:.2f}, {a_max_per_dim[d]:.2f}])"
                for d, r in bad_a
            )
        )
    return errs, report, norm


# ---------------------------------------------------------------------------
# Layer 2: Training Config Validation
# ---------------------------------------------------------------------------


def validate_train_config(
    cfg: DictConfig, *, repo_root: Path = _REPO_ROOT
) -> tuple[list[str], TrainConfigReport]:
    """Validate optimizer, schedule, batching, freezing, and FSDP code wiring."""
    errs: list[str] = []
    report = TrainConfigReport()

    # 2a. Optimizer LR, min_lr, warmup, max_steps
    raw_lr = _safe_select(cfg, "actor.optim.lr", default=None)
    raw_min_lr = _safe_select(cfg, "actor.optim.min_lr", default=None)
    raw_warmup = _safe_select(cfg, "actor.optim.lr_warmup_steps", default=0)
    raw_max_steps = _safe_select(cfg, "runner.max_steps", default=None)
    raw_total_steps = _safe_select(
        cfg, "actor.optim.total_training_steps", default=None
    )

    lr: float | None = None
    if raw_lr is None:
        errs.append("[Layer 2: Train] actor.optim.lr is missing.")
    else:
        lr = float(raw_lr)
        report.lr = lr
        if not math.isfinite(lr) or lr <= 0.0:
            errs.append(f"[Layer 2: Train] Expected actor.optim.lr > 0, got {lr}.")

    if raw_min_lr is not None:
        min_lr = float(raw_min_lr)
        report.min_lr = min_lr
        if not math.isfinite(min_lr) or min_lr < 0.0:
            errs.append(
                f"[Layer 2: Train] Expected actor.optim.min_lr >= 0, got {min_lr}."
            )
        if lr is not None and min_lr > lr:
            errs.append(
                f"[Layer 2: Train] Expected actor.optim.min_lr <= actor.optim.lr, "
                f"got min_lr={min_lr} > lr={lr}."
            )

    max_steps: int | None = None
    if raw_max_steps is None:
        errs.append("[Layer 2: Train] runner.max_steps is missing.")
    else:
        max_steps = int(raw_max_steps)
        report.max_steps = max_steps
        if max_steps <= 0:
            errs.append(
                f"[Layer 2: Train] Expected runner.max_steps > 0, got {max_steps}."
            )

    warmup = int(raw_warmup) if raw_warmup is not None else 0
    report.lr_warmup_steps = warmup
    if warmup < 0:
        errs.append(
            f"[Layer 2: Train] Expected actor.optim.lr_warmup_steps >= 0, got {warmup}."
        )
    if max_steps is not None and max_steps > 0 and warmup >= max_steps:
        errs.append(
            f"[Layer 2: Train] Expected lr_warmup_steps < max_steps, "
            f"got warmup={warmup} >= max_steps={max_steps}."
        )
    if raw_total_steps is not None:
        total_steps = int(raw_total_steps)
        if total_steps <= 0:
            errs.append(
                f"[Layer 2: Train] Expected actor.optim.total_training_steps > 0, "
                f"got {total_steps}."
            )
        elif warmup >= total_steps:
            errs.append(
                f"[Layer 2: Train] Expected lr_warmup_steps < total_training_steps, "
                f"got warmup={warmup} >= total_training_steps={total_steps}."
            )

    # 2b. save_interval / ae_lowrank_every divisibility
    save_interval = int(_safe_select(cfg, "runner.save_interval", default=0))
    raw_save_at = _safe_select(cfg, "runner.save_at_steps", default=None)
    save_at_steps = [int(s) for s in raw_save_at] if raw_save_at else []
    ae_every = int(_safe_select(cfg, "actor.model.openpi.ae_lowrank_every", default=0))
    ae_rank = int(_safe_select(cfg, "actor.model.openpi.ae_lowrank_rank", default=16))
    ae_shrink = float(
        _safe_select(cfg, "actor.model.openpi.ae_prox_shrink", default=0.995)
    )
    ae_start = int(
        _safe_select(cfg, "actor.model.openpi.ae_lowrank_start_layer", default=0)
    )
    ae_mlp_only = bool(
        _safe_select(cfg, "actor.model.openpi.ae_lowrank_mlp_only", default=False)
    )
    report.save_interval = save_interval
    report.save_at_steps = save_at_steps
    report.ae_lowrank_every = ae_every
    report.ae_lowrank_rank = ae_rank
    report.ae_prox_shrink = ae_shrink
    report.ae_lowrank_start_layer = ae_start
    report.ae_lowrank_mlp_only = ae_mlp_only

    if ae_every < 0:
        errs.append(f"[Layer 2: Train] Expected ae_lowrank_every >= 0, got {ae_every}.")
    if ae_every > 0 and save_interval > 0 and (save_interval % ae_every != 0):
        errs.append(
            f"[Layer 2: Train] Off-manifold saves: save_interval={save_interval} is NOT "
            f"divisible by ae_lowrank_every={ae_every} (remainder={save_interval % ae_every})."
        )
    if ae_every > 0 and save_at_steps:
        bad_steps = [s for s in save_at_steps if s > 0 and (s % ae_every != 0)]
        if bad_steps:
            errs.append(
                f"[Layer 2: Train] Off-manifold save_at_steps={bad_steps} not divisible by "
                f"ae_lowrank_every={ae_every}."
            )

    # 2c. save_dcp_checkpoint code wiring check
    save_dcp = bool(
        _safe_select(cfg, "actor.fsdp_config.save_dcp_checkpoint", default=True)
    )
    report.save_dcp_checkpoint = save_dcp
    if not save_dcp:
        base_py_path = repo_root / "rlinf/hybrid_engines/fsdp/strategy/base.py"
        if (
            not base_py_path.is_file()
            or "save_dcp_checkpoint" not in base_py_path.read_text(encoding="utf-8")
        ):
            errs.append(
                "[Layer 2: Train] Config sets save_dcp_checkpoint=false, "
                f"but {base_py_path} does not wire save_dcp_checkpoint."
            )

    # 2d. Batch size divisibility across active actor world size
    world_size = parse_actor_world_size(cfg)
    raw_mbs = _safe_select(cfg, "actor.micro_batch_size", default=None)
    raw_pmbs = _safe_select(cfg, "actor.physical_micro_batch_size", default=None)
    raw_gbs = _safe_select(cfg, "actor.global_batch_size", default=None)
    sharding = str(
        _safe_select(cfg, "actor.fsdp_config.sharding_strategy", default="hybrid_shard")
    )
    raw_hybrid = _safe_select(cfg, "actor.fsdp_config.hybrid_shard_size", default=None)
    report.world_size = world_size
    report.sharding_strategy = sharding
    report.hybrid_shard_size = int(raw_hybrid) if raw_hybrid is not None else None
    report.torch_compile = bool(
        _safe_select(cfg, "actor.model.openpi.torch_compile", default=False)
    )

    mbs = int(raw_mbs) if raw_mbs is not None else None
    pmbs = int(raw_pmbs) if raw_pmbs is not None else None
    gbs = int(raw_gbs) if raw_gbs is not None else None
    report.micro_batch_size = mbs
    report.physical_micro_batch_size = pmbs
    report.global_batch_size = gbs

    if mbs is None or mbs <= 0:
        errs.append(
            f"[Layer 2: Train] Expected actor.micro_batch_size > 0, got {raw_mbs!r}."
        )
    if gbs is None or gbs <= 0:
        errs.append(
            f"[Layer 2: Train] Expected actor.global_batch_size > 0, got {raw_gbs!r}."
        )
    if pmbs is not None:
        if pmbs <= 0:
            errs.append(
                f"[Layer 2: Train] Expected actor.physical_micro_batch_size > 0, got {pmbs}."
            )
        elif mbs is not None and mbs > 0 and (mbs % pmbs != 0):
            errs.append(
                f"[Layer 2: Train] micro_batch_size={mbs} is NOT divisible by "
                f"physical_micro_batch_size={pmbs}."
            )

    if world_size is not None:
        if world_size <= 0:
            errs.append(
                f"[Layer 2: Train] Parsed non-positive actor world_size={world_size}."
            )
        else:
            eff_mbs = pmbs if (pmbs is not None and pmbs > 0) else mbs
            if gbs is not None and gbs > 0 and mbs is not None and mbs > 0:
                if gbs % (mbs * world_size) != 0:
                    errs.append(
                        f"[Layer 2: Train] global_batch_size={gbs} is NOT divisible by "
                        f"micro_batch_size * world_size ({mbs} * {world_size} = {mbs * world_size})."
                    )
            if (
                gbs is not None
                and gbs > 0
                and eff_mbs is not None
                and eff_mbs > 0
                and gbs % (eff_mbs * world_size) != 0
            ):
                errs.append(
                    f"[Layer 2: Train] global_batch_size={gbs} is NOT divisible by "
                    f"effective micro_batch_size * world_size ({eff_mbs} * {world_size})."
                )
            if sharding in ("hybrid_shard", "hybrid_shard_zero2"):
                if report.hybrid_shard_size is None:
                    errs.append(
                        f"[Layer 2: Train] {sharding} requires "
                        "actor.fsdp_config.hybrid_shard_size to be set."
                    )
                elif (
                    report.hybrid_shard_size <= 0
                    or world_size % report.hybrid_shard_size != 0
                ):
                    errs.append(
                        f"[Layer 2: Train] world_size={world_size} is NOT divisible by "
                        f"hybrid_shard_size={report.hybrid_shard_size}."
                    )

    # 2e. Freeze flags & ignore_frozen_submodules check
    freeze_vision = bool(
        _safe_select(cfg, "actor.model.openpi.freeze_vision", default=False)
    )
    freeze_vision_head = bool(
        _safe_select(cfg, "actor.model.openpi.freeze_vision_head", default=False)
    )
    freeze_vlm_embedder = bool(
        _safe_select(cfg, "actor.model.openpi.freeze_vlm_embedder", default=False)
    )
    vlm_f0 = _safe_select(
        cfg, "actor.model.openpi.vlm_freeze_layer_start", default=None
    )
    vlm_f1 = _safe_select(cfg, "actor.model.openpi.vlm_freeze_layer_end", default=None)
    report.vlm_freeze_start = int(vlm_f0) if vlm_f0 is not None else None
    report.vlm_freeze_end = int(vlm_f1) if vlm_f1 is not None else None

    raw_sm_enabled = _safe_select(
        cfg, "actor.model.openpi.semantic_motor_enabled", default=False
    )
    if not isinstance(raw_sm_enabled, bool):
        errs.append(
            "[Layer 2: Train] Expected bool for "
            f"actor.model.openpi.semantic_motor_enabled, got {raw_sm_enabled!r}."
        )
        sm_enabled = False
    else:
        sm_enabled = raw_sm_enabled
    report.semantic_motor_enabled = sm_enabled
    if sm_enabled:
        raw_sm_rank = _safe_select(
            cfg, "actor.model.openpi.semantic_motor_lora_rank", default=32
        )
        if (
            isinstance(raw_sm_rank, bool)
            or not isinstance(raw_sm_rank, int)
            or raw_sm_rank <= 0
        ):
            errs.append(
                "[Layer 2: Train] Expected int > 0 for "
                f"actor.model.openpi.semantic_motor_lora_rank, got {raw_sm_rank!r}."
            )
        else:
            report.semantic_motor_lora_rank = int(raw_sm_rank)
        raw_sm_alpha = _safe_select(
            cfg, "actor.model.openpi.semantic_motor_lora_alpha", default=32.0
        )
        if (
            isinstance(raw_sm_alpha, bool)
            or not isinstance(raw_sm_alpha, (int, float))
            or not math.isfinite(float(raw_sm_alpha))
            or float(raw_sm_alpha) <= 0.0
        ):
            errs.append(
                "[Layer 2: Train] Expected finite float > 0 for "
                f"actor.model.openpi.semantic_motor_lora_alpha, got {raw_sm_alpha!r}."
            )
        raw_sm_tok = _safe_select(
            cfg, "actor.model.openpi.semantic_motor_state_token_id", default=3040
        )
        if (
            isinstance(raw_sm_tok, bool)
            or not isinstance(raw_sm_tok, int)
            or raw_sm_tok < 0
        ):
            errs.append(
                "[Layer 2: Train] Expected int >= 0 for "
                f"actor.model.openpi.semantic_motor_state_token_id, got {raw_sm_tok!r}."
            )
        if not bool(_safe_select(cfg, "actor.model.pi05", default=True)):
            errs.append(
                "[Layer 2: Train] semantic_motor_enabled=true requires actor.model.pi05=true."
            )
        if bool(_safe_select(cfg, "actor.model.openpi.use_rlt", default=False)):
            errs.append(
                "[Layer 2: Train] semantic_motor_enabled=true is incompatible with use_rlt=true."
            )
        for vl_key in (
            "aug_v_weight",
            "aug_act_weight",
            "aug_fm_weight",
            "base_v_anchor_weight",
            "base_k_anchor_weight",
        ):
            val = float(_safe_select(cfg, f"actor.model.openpi.{vl_key}", default=0.0))
            if val > 0.0:
                errs.append(
                    f"[Layer 2: Train] semantic_motor_enabled=true is incompatible with "
                    f"actor.model.openpi.{vl_key}={val} > 0."
                )

    if report.vlm_freeze_start is not None or report.vlm_freeze_end is not None:
        s0 = 0 if report.vlm_freeze_start is None else report.vlm_freeze_start
        s1 = 17 if report.vlm_freeze_end is None else report.vlm_freeze_end
        if not (0 <= s0 <= s1 < 18):
            errs.append(
                f"[Layer 2: Train] Invalid VLM freeze range [{s0}, {s1}]; "
                "expected 0 <= start <= end < 18."
            )

    model_type = str(_safe_select(cfg, "actor.model.model_type", default="openpi"))
    gr00t_has_frozen = False
    if model_type == "gr00t_n1d7":
        gr00t_sft = _safe_select(cfg, "actor.model.sft", default=None) or {}
        gr00t_has_frozen = any(
            not bool(gr00t_sft.get(name, True))
            for name in (
                "tune_llm",
                "tune_visual",
                "tune_projector",
                "tune_diffusion_model",
                "tune_vlln",
            )
        )

    has_frozen_params = any(
        (
            freeze_vision,
            freeze_vision_head,
            freeze_vlm_embedder,
            report.vlm_freeze_start is not None,
            report.vlm_freeze_end is not None,
            sm_enabled,
            gr00t_has_frozen,
        )
    )
    ignore_frozen = bool(
        _safe_select(cfg, "actor.fsdp_config.ignore_frozen_submodules", default=False)
    )
    report.has_frozen_params = has_frozen_params
    report.ignore_frozen_submodules = ignore_frozen

    if ignore_frozen and not has_frozen_params:
        errs.append(
            "[Layer 2: Train] actor.fsdp_config.ignore_frozen_submodules=true is set, "
            "but NO frozen parameters exist in the model configuration."
        )
    if ignore_frozen:
        fsdp_strategy = str(
            _safe_select(cfg, "actor.fsdp_config.strategy", default="fsdp")
        )
        if fsdp_strategy == "fsdp":
            fsdp_py_path = repo_root / "rlinf/hybrid_engines/fsdp/strategy/fsdp.py"
            if (
                not fsdp_py_path.is_file()
                or "ignore_frozen_submodules"
                not in fsdp_py_path.read_text(encoding="utf-8")
            ):
                errs.append(
                    "[Layer 2: Train] Config sets ignore_frozen_submodules=true, "
                    f"but {fsdp_py_path} does not wire ignore_frozen_submodules."
                )

    for scale_key in (
        "actor.model.openpi.vision_lr_scale",
        "actor.model.openpi.vlm_lr_scale",
    ):
        scale_val = _safe_select(cfg, scale_key, default=None)
        if scale_val is not None:
            sc = float(scale_val)
            if not (0.0 < sc <= 1.0):
                errs.append(
                    f"[Layer 2: Train] Expected {scale_key} in (0, 1], got {sc}."
                )

    # 2f. VLM prefix CE co-training contract checks
    raw_vlm_ce_weight = _safe_select(
        cfg, "actor.model.openpi.vlm_ce_weight", default=0.0
    )
    vlm_ce_weight = 0.0
    if (
        isinstance(raw_vlm_ce_weight, bool)
        or not isinstance(raw_vlm_ce_weight, (int, float))
        or not math.isfinite(float(raw_vlm_ce_weight))
        or float(raw_vlm_ce_weight) < 0.0
    ):
        errs.append(
            "[Layer 2: Train] Expected finite float >= 0.0 for "
            f"actor.model.openpi.vlm_ce_weight, got {raw_vlm_ce_weight!r}."
        )
    else:
        vlm_ce_weight = float(raw_vlm_ce_weight)
    report.vlm_ce_weight = vlm_ce_weight
    if vlm_ce_weight > 0.0:
        raw_vlm_ce_bs = _safe_select(
            cfg, "actor.model.openpi.vlm_ce_batch_size", default=2
        )
        if (
            isinstance(raw_vlm_ce_bs, bool)
            or not isinstance(raw_vlm_ce_bs, int)
            or raw_vlm_ce_bs <= 0
        ):
            errs.append(
                "[Layer 2: Train] Expected int > 0 for "
                f"actor.model.openpi.vlm_ce_batch_size, got {raw_vlm_ce_bs!r}."
            )
        else:
            report.vlm_ce_batch_size = int(raw_vlm_ce_bs)
        raw_vlm_ce_len = _safe_select(
            cfg, "actor.model.openpi.vlm_ce_max_token_len", default=128
        )
        if (
            isinstance(raw_vlm_ce_len, bool)
            or not isinstance(raw_vlm_ce_len, int)
            or raw_vlm_ce_len < 16
        ):
            errs.append(
                "[Layer 2: Train] Expected int >= 16 for "
                f"actor.model.openpi.vlm_ce_max_token_len, got {raw_vlm_ce_len!r}."
            )
        raw_vlm_ce_workers = _safe_select(
            cfg, "actor.model.openpi.vlm_ce_num_workers", default=2
        )
        if (
            isinstance(raw_vlm_ce_workers, bool)
            or not isinstance(raw_vlm_ce_workers, int)
            or raw_vlm_ce_workers < 0
        ):
            errs.append(
                "[Layer 2: Train] Expected int >= 0 for "
                f"actor.model.openpi.vlm_ce_num_workers, got {raw_vlm_ce_workers!r}."
            )
        raw_vlm_ce_path = _safe_select(
            cfg, "actor.model.openpi.vlm_ce_data_path", default=None
        )
        vlm_ce_path = _as_path_or_none(raw_vlm_ce_path)
        if vlm_ce_path is None:
            errs.append(
                "[Layer 2: Train] actor.model.openpi.vlm_ce_weight > 0 requires "
                "actor.model.openpi.vlm_ce_data_path to be set."
            )
        else:
            report.vlm_ce_data_path = str(vlm_ce_path)
            manifest_file = (
                vlm_ce_path if vlm_ce_path.is_file() else vlm_ce_path / "train.jsonl"
            )
            if not manifest_file.is_file():
                errs.append(
                    "[Layer 2: Train] actor.model.openpi.vlm_ce_data_path manifest not "
                    f"found: {manifest_file}."
                )
            elif manifest_file.stat().st_size == 0:
                errs.append(
                    "[Layer 2: Train] actor.model.openpi.vlm_ce_data_path manifest is "
                    f"empty: {manifest_file}."
                )
        freeze_vlm_flag = bool(
            _safe_select(cfg, "actor.model.openpi.freeze_vlm", default=False)
        )
        train_expert_only = bool(
            _safe_select(cfg, "actor.model.openpi.train_expert_only", default=False)
        )
        if any(
            (
                freeze_vlm_flag,
                train_expert_only,
                freeze_vlm_embedder,
                report.vlm_freeze_start is not None,
                report.vlm_freeze_end is not None,
                sm_enabled,
            )
        ):
            errs.append(
                "[Layer 2: Train] vlm_ce_weight > 0 is incompatible with freezing VLM "
                "(freeze_vlm / train_expert_only / freeze_vlm_embedder / "
                "vlm_freeze_layer_* / semantic_motor_enabled)."
            )
        if ignore_frozen:
            errs.append(
                "[Layer 2: Train] vlm_ce_weight > 0 is incompatible with "
                "actor.fsdp_config.ignore_frozen_submodules=true."
            )
        if bool(_safe_select(cfg, "actor.model.openpi.use_rlt", default=False)):
            errs.append(
                "[Layer 2: Train] vlm_ce_weight > 0 is incompatible with use_rlt=true."
            )

    return errs, report


# ---------------------------------------------------------------------------
# Layer 3: Cross-Config Validation (Data Config x Train Config)
# ---------------------------------------------------------------------------


def _is_vlm_layer_key(key: str, layer_idx: int) -> bool:
    prefix = f"llm.layers.{layer_idx}."
    if not key.startswith(prefix):
        return False
    rest = key[len(prefix) :]
    return (".0." in rest) or rest.endswith(".0.scale") or rest.endswith(".0.weight")


def _is_ae_layer_key(key: str, layer_idx: int) -> bool:
    prefix = f"llm.layers.{layer_idx}."
    if not key.startswith(prefix):
        return False
    rest = key[len(prefix) :]
    return (".1." in rest) or rest.endswith(".1.scale") or rest.endswith(".1.weight")


def _is_ae_2d_proj_key(key: str, min_layer: int = 10) -> bool:
    if not key.startswith("llm.layers."):
        return False
    layer_idx = int(key.split(".")[2])
    if layer_idx < min_layer:
        return False
    return (
        key.endswith(".attn.q_proj.1.weight")
        or key.endswith(".attn.k_proj.1.weight")
        or key.endswith(".attn.v_proj.1.weight")
        or key.endswith(".attn.o_proj.1.weight")
        or key.endswith(".mlps.1.w_gating")
        or key.endswith(".mlps.1.w_linear")
    )


def validate_cross_config(
    cfg: DictConfig,
    *,
    dataset_dir: Path,
    dataset_norm: dict[str, Any] | None,
    model_path: Path,
    base_ckpt: Path | None = None,
    stage1_ckpt: Path | None = None,
    expected_total_tensors: int = EXPECTED_PI05_TENSOR_COUNT,
) -> tuple[list[str], CrossConfigReport]:
    """Validate Data-Config x Train-Config consistency and checkpoint parity."""
    errs: list[str] = []
    report = CrossConfigReport()

    # 3a. 3D wrist/FOV randomization vs data.official.wrist_geom_aug (ZERO bypass flags)
    wrist_geom_aug = bool(
        _safe_select(cfg, "data.official.wrist_geom_aug", default=False)
    )
    ds_rpy, ds_fovy, rand_src = detect_dataset_wrist_randomization(dataset_dir)
    report.wrist_geom_aug = wrist_geom_aug
    report.dataset_wrist_rpy_deg = ds_rpy
    report.dataset_fovy_dev = ds_fovy
    report.wrist_rand_source = rand_src

    if wrist_geom_aug and (
        ds_rpy >= WRIST_RPY_CONFLICT_DEG or ds_fovy >= WRIST_FOVY_CONFLICT_FRAC
    ):
        errs.append(
            f"[Layer 3: Cross] Double wrist distortion forbidden: dataset {dataset_dir.name} "
            f"already has 3D wrist rand (rpy=±{ds_rpy:.1f}deg, fovy=±{ds_fovy * 100:.0f}%, "
            f"source={rand_src}), but data.official.wrist_geom_aug=true!"
        )

    # 3b. actor.model.openpi.qtarget_manifest_dir resolves to data.train_data_paths
    model_type = str(_safe_select(cfg, "actor.model.model_type", default="openpi"))
    is_gr00t_n1d7 = model_type == "gr00t_n1d7"
    raw_train_path = _safe_select(cfg, "data.train_data_paths", default=None)
    raw_qtarget_dir = _safe_select(
        cfg, "actor.model.openpi.qtarget_manifest_dir", default=None
    )
    train_path = _as_path_or_none(raw_train_path)
    qtarget_path = _as_path_or_none(raw_qtarget_dir)
    if train_path is not None:
        train_path_resolved = train_path.resolve()
        if train_path_resolved != dataset_dir.resolve():
            errs.append(
                f"[Layer 3: Cross] data.train_data_paths ({train_path_resolved}) "
                f"does not match validated dataset ({dataset_dir.resolve()})."
            )
    elif raw_train_path is not None:
        errs.append(
            f"[Layer 3: Cross] data.train_data_paths must be a single path string "
            f"for canonical_qtarget SFT, got {type(raw_train_path).__name__}."
        )
    if is_gr00t_n1d7:
        report.qtarget_manifest_matches_train_path = train_path is not None
        raw_backbone = _safe_select(
            cfg, "actor.model.backbone_model_path", default=None
        )
        backbone_path = _as_path_or_none(raw_backbone)
        init_from_cfg = bool(
            _safe_select(cfg, "actor.model.init_backbone_from_config", default=False)
        )
        if init_from_cfg and backbone_path is None:
            errs.append(
                "[Layer 3: Cross] actor.model.init_backbone_from_config=true requires "
                "actor.model.backbone_model_path to be set."
            )
        elif backbone_path is not None and not backbone_path.is_dir():
            errs.append(
                f"[Layer 3: Cross] actor.model.backbone_model_path does not exist: "
                f"{backbone_path}."
            )
        gr00t_sft = _safe_select(cfg, "actor.model.sft", default=None) or {}
        if not bool(gr00t_sft.get("disable_processor_aug", True)):
            errs.append(
                "[Layer 3: Cross] GR00T canonical_qtarget SFT requires "
                "actor.model.sft.disable_processor_aug=true to avoid double image augmentation."
            )
        proc_state_drop = float(gr00t_sft.get("state_dropout_prob", 0.0) or 0.0)
        qpos_drop = float(
            _safe_select(cfg, "data.official.state_qpos_dropout_prob", default=0.0)
            or 0.0
        )
        if proc_state_drop > 0.0 and qpos_drop > 0.0:
            errs.append(
                "[Layer 3: Cross] Double state dropout detected: "
                f"actor.model.sft.state_dropout_prob={proc_state_drop} and "
                f"data.official.state_qpos_dropout_prob={qpos_drop} cannot both be > 0."
            )
    elif qtarget_path is not None and train_path is not None:
        qt_resolved = qtarget_path.resolve()
        tp_resolved = train_path.resolve()
        report.qtarget_manifest_matches_train_path = qt_resolved == tp_resolved
        if not report.qtarget_manifest_matches_train_path:
            errs.append(
                f"[Layer 3: Cross] actor.model.openpi.qtarget_manifest_dir ({qt_resolved}) "
                f"does NOT resolve to data.train_data_paths ({tp_resolved})."
            )
    elif raw_qtarget_dir is None:
        report.qtarget_manifest_matches_train_path = False
        errs.append(
            "[Layer 3: Cross] actor.model.openpi.qtarget_manifest_dir is unset for canonical_qtarget SFT."
        )
    elif qtarget_path is None:
        report.qtarget_manifest_matches_train_path = False
        errs.append(
            f"[Layer 3: Cross] actor.model.openpi.qtarget_manifest_dir must be a single path string, "
            f"got {type(raw_qtarget_dir).__name__}."
        )

    # 3c. actor.model.action_dim / num_action_chunks / action_horizon match dataset normalization.json
    raw_model_dim = _safe_select(cfg, "actor.model.action_dim", default=None)
    raw_num_chunks = _safe_select(cfg, "actor.model.num_action_chunks", default=None)
    raw_openpi_h = _safe_select(cfg, "actor.model.openpi.action_horizon", default=None)
    raw_padded_dim = _safe_select(
        cfg, "actor.model.openpi.model_action_dim", default=None
    )

    report.model_action_dim = int(raw_model_dim) if raw_model_dim is not None else None
    report.model_num_action_chunks = (
        int(raw_num_chunks) if raw_num_chunks is not None else None
    )
    report.openpi_action_horizon = (
        int(raw_openpi_h) if raw_openpi_h is not None else None
    )

    if dataset_norm is not None:
        ds_dim = int(dataset_norm["action_dim"])
        ds_horizon = int(dataset_norm["action_horizon"])

        if report.model_action_dim is None or report.model_action_dim != ds_dim:
            errs.append(
                f"[Layer 3: Cross] actor.model.action_dim={report.model_action_dim} "
                f"!= dataset normalization.json action_dim={ds_dim}."
            )
        if (
            report.model_num_action_chunks is None
            or report.model_num_action_chunks != ds_horizon
        ):
            errs.append(
                f"[Layer 3: Cross] actor.model.num_action_chunks={report.model_num_action_chunks} "
                f"!= dataset normalization.json action_horizon={ds_horizon}."
            )
        if (
            report.openpi_action_horizon is not None
            and report.openpi_action_horizon != ds_horizon
        ):
            errs.append(
                f"[Layer 3: Cross] actor.model.openpi.action_horizon={report.openpi_action_horizon} "
                f"!= dataset normalization.json action_horizon={ds_horizon}."
            )
        if raw_padded_dim is not None and int(raw_padded_dim) < ds_dim:
            errs.append(
                f"[Layer 3: Cross] actor.model.openpi.model_action_dim={int(raw_padded_dim)} "
                f"< dataset action_dim={ds_dim}."
            )

    # 3d. Checkpoint canonical_qtarget.json consistency against dataset/normalization.json & stage1_ckpt
    if not model_path.exists():
        errs.append(
            f"[Layer 3: Cross] actor.model.model_path does not exist: {model_path}"
        )
        return errs, report

    init_qt = _find_checkpoint_qtarget_json(model_path)
    if init_qt is not None:
        init_qt_sha = _sha256_file(init_qt)
        report.checkpoint_qtarget_sha256 = init_qt_sha
        if dataset_norm is not None:
            init_qt_data = json.loads(init_qt.read_text(encoding="utf-8"))
            qt_norm = init_qt_data.get("normalization")
            norm_eq = qt_norm == dataset_norm
            sa_eq = isinstance(qt_norm, dict) and qt_norm.get(
                "statistics_anchors_sha256"
            ) == dataset_norm.get("statistics_anchors_sha256")
            sc_eq = isinstance(qt_norm, dict) and qt_norm.get(
                "source_contract_sha256"
            ) == dataset_norm.get("source_contract_sha256")
            report.checkpoint_qtarget_matches_dataset = bool(
                norm_eq and sa_eq and sc_eq
            )
            if not report.checkpoint_qtarget_matches_dataset:
                errs.append(
                    f"[Layer 3: Cross] Checkpoint canonical_qtarget.json ({init_qt}) does NOT "
                    f"match dataset normalization.json ({dataset_dir}): "
                    f"anchors_sha={str((qt_norm or {}).get('statistics_anchors_sha256'))[:12]} vs "
                    f"{str(dataset_norm.get('statistics_anchors_sha256'))[:12]}, "
                    f"source_contract_sha={str((qt_norm or {}).get('source_contract_sha256'))[:12]} vs "
                    f"{str(dataset_norm.get('source_contract_sha256'))[:12]}, "
                    f"exact_dict_eq={norm_eq}."
                )

    if stage1_ckpt is not None:
        if not stage1_ckpt.exists():
            errs.append(f"[Layer 3: Cross] stage1_ckpt does not exist: {stage1_ckpt}")
            return errs, report
        s1_qt = _find_checkpoint_qtarget_json(stage1_ckpt)
        if init_qt is None or s1_qt is None:
            report.checkpoint_qtarget_matches_stage1 = False
            errs.append(
                f"[Layer 3: Cross] Missing canonical_qtarget.json in model_path ({init_qt}) "
                f"or stage1_ckpt ({s1_qt})."
            )
        else:
            s1_qt_sha = _sha256_file(s1_qt)
            report.checkpoint_qtarget_matches_stage1 = (
                report.checkpoint_qtarget_sha256 == s1_qt_sha
            )
            if not report.checkpoint_qtarget_matches_stage1:
                errs.append(
                    f"[Layer 3: Cross] canonical_qtarget.json SHA256 mismatch between "
                    f"model_path ({str(report.checkpoint_qtarget_sha256)[:12]}) and "
                    f"stage1_ckpt ({s1_qt_sha[:12]})."
                )

    # 3e. 667/667 tensor parity & VLM/AE anchor verification
    ae_every = int(_safe_select(cfg, "actor.model.openpi.ae_lowrank_every", default=0))
    ae_shrink = float(
        _safe_select(cfg, "actor.model.openpi.ae_prox_shrink", default=0.995)
    )
    ae_base_raw = _safe_select(
        cfg, "actor.model.openpi.ae_lowrank_base_ckpt", default=None
    )
    effective_base_ckpt = base_ckpt or (Path(str(ae_base_raw)) if ae_base_raw else None)

    is_full_weights_ckpt = (
        model_path.is_dir()
        and (model_path / "actor/model_state_dict/full_weights.pt").is_file()
    )
    vlm_f0 = _safe_select(
        cfg, "actor.model.openpi.vlm_freeze_layer_start", default=None
    )
    vlm_f1 = _safe_select(cfg, "actor.model.openpi.vlm_freeze_layer_end", default=None)
    is_stage2_frozen = (
        vlm_f0 is not None
        and vlm_f1 is not None
        and int(vlm_f0) == 0
        and int(vlm_f1) == 17
    )
    should_audit_tensors = (not is_gr00t_n1d7) and (
        stage1_ckpt is not None
        or effective_base_ckpt is not None
        or (is_full_weights_ckpt and is_stage2_frozen)
    )

    if should_audit_tensors:
        if effective_base_ckpt is None and stage1_ckpt is None:
            n_keys = _inspect_converted_key_count(model_path)
            report.tensor_count = n_keys
            if n_keys != expected_total_tensors:
                errs.append(
                    f"[Layer 3: Cross] Expected {expected_total_tensors} tensors in {model_path}, "
                    f"found {n_keys}."
                )
        else:
            sd_init = _load_converted_sd(model_path)
            report.tensor_count = len(sd_init)
            if len(sd_init) != expected_total_tensors:
                errs.append(
                    f"[Layer 3: Cross] Expected {expected_total_tensors} tensors in {model_path}, "
                    f"found {len(sd_init)}."
                )

            model_resolved = model_path.resolve()
            sd_base: dict[str, torch.Tensor] | None = None
            if effective_base_ckpt is not None:
                if not effective_base_ckpt.exists():
                    errs.append(
                        f"[Layer 3: Cross] Base checkpoint does not exist: {effective_base_ckpt}"
                    )
                elif effective_base_ckpt.resolve() == model_resolved:
                    sd_base = sd_init
                else:
                    sd_base = _load_converted_sd(effective_base_ckpt)

            sd_s1: dict[str, torch.Tensor] | None = None
            if stage1_ckpt is not None:
                if stage1_ckpt.resolve() == model_resolved:
                    sd_s1 = sd_init
                elif (
                    effective_base_ckpt is not None
                    and stage1_ckpt.resolve() == effective_base_ckpt.resolve()
                ):
                    sd_s1 = sd_base
                else:
                    sd_s1 = _load_converted_sd(stage1_ckpt)

            if sd_base is not None and set(sd_init) != set(sd_base):
                errs.append(
                    f"[Layer 3: Cross] Tensor key set mismatch between model_path ({len(sd_init)}) "
                    f"and base_ckpt ({len(sd_base)})."
                )
            if sd_s1 is not None and set(sd_init) != set(sd_s1):
                errs.append(
                    f"[Layer 3: Cross] Tensor key set mismatch between model_path ({len(sd_init)}) "
                    f"and stage1_ckpt ({len(sd_s1)})."
                )

            if sd_base is not None and set(sd_init) == set(sd_base):
                vlm_l10_17_base = True
                ae_l10_17_base = True
                vlm_l0_9_s1 = True if sd_s1 is not None else None
                ae_l0_9_s1 = True if sd_s1 is not None else None
                unexplained_keys: list[str] = []

                for k in sorted(sd_init.keys()):
                    t_init = sd_init[k]
                    eq_base = torch.equal(t_init, sd_base[k].to(t_init.dtype))
                    eq_s1 = (
                        torch.equal(t_init, sd_s1[k].to(t_init.dtype))
                        if sd_s1 is not None and k in sd_s1
                        else None
                    )

                    if k == "llm.final_norms.0.scale":
                        if not eq_base:
                            vlm_l10_17_base = False
                    elif k.startswith("llm.layers."):
                        lidx = int(k.split(".")[2])
                        if lidx >= 10:
                            if _is_vlm_layer_key(k, lidx) and not eq_base:
                                vlm_l10_17_base = False
                            if _is_ae_layer_key(k, lidx) and not eq_base:
                                ae_l10_17_base = False
                        else:
                            if sd_s1 is not None:
                                if _is_vlm_layer_key(k, lidx) and not eq_s1:
                                    vlm_l0_9_s1 = False
                                if _is_ae_layer_key(k, lidx) and not eq_s1:
                                    ae_l0_9_s1 = False

                    if sd_s1 is not None and not eq_base and not eq_s1:
                        # Only AE L10-17 2D projection weights may differ from both base and Stage-1 (SVD-projected)
                        if not _is_ae_2d_proj_key(k, min_layer=10):
                            unexplained_keys.append(k)

                report.vlm_l10_17_is_base = vlm_l10_17_base
                report.ae_l10_17_is_base = ae_l10_17_base
                report.vlm_l0_9_matches_stage1 = vlm_l0_9_s1
                report.ae_l0_9_matches_stage1 = ae_l0_9_s1

                if sd_s1 is not None and ae_l0_9_s1 is False:
                    errs.append(
                        "[Layer 3: Cross] AE L0-9 tensors in model_path do NOT match stage1_ckpt!"
                    )
                if sd_s1 is not None and unexplained_keys:
                    errs.append(
                        f"[Layer 3: Cross] {len(unexplained_keys)}/667 non-AE-proj tensor(s) in "
                        f"model_path match neither base_ckpt nor stage1_ckpt: "
                        f"{unexplained_keys[:5]}"
                    )
                if (
                    vlm_l10_17_base
                    and ae_every > 0
                    and ae_shrink < 1.0
                    and not ae_l10_17_base
                ):
                    errs.append(
                        "[Layer 3: Cross] Anchor mismatch (non-bypassable): VLM L10-17 is reset "
                        f"to base, but AE L10-17 != base while ae_lowrank_every={ae_every} and "
                        f"ae_prox_shrink={ae_shrink} would pull AE L10-17 toward drifted Stage-1!"
                    )

    return errs, report


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def _is_canonical_qtarget_cfg(cfg: DictConfig) -> bool:
    data_type = _safe_select(cfg, "data.type", default="")
    recipe = _safe_select(cfg, "data.official.recipe", default="")
    if data_type == "official_mixture" and recipe == "canonical_qtarget":
        return True
    raw_ds = _safe_select(cfg, "data.train_data_paths", default=None)
    ds_dir = _as_path_or_none(raw_ds)
    if ds_dir is not None:
        try:
            if (ds_dir / "normalization.json").is_file() and (
                ds_dir / "contract.json"
            ).is_file():
                return True
        except OSError:
            return False
    return False


def validate_sft_contract(
    cfg: DictConfig,
    *,
    dataset_dir: Path | None = None,
    model_path: Path | None = None,
    base_ckpt: Path | None = None,
    stage1_ckpt: Path | None = None,
    config_label: str = "",
    sample_episodes: int = DEFAULT_DRIVER_SAMPLE_EPISODES,
    frames_per_episode: int = DEFAULT_FRAMES_PER_EPISODE,
    repo_root: Path = _REPO_ROOT,
) -> SftContractReport:
    """Run all applicable validation layers and return a structured SftContractReport."""
    report = SftContractReport(config_label=config_label)

    # Layer 2 always applies to every SFT config
    train_errs, train_report = validate_train_config(cfg, repo_root=repo_root)
    report.train = train_report
    report.errors.extend(train_errs)

    # Resolve dataset_dir & model_path for Layers 1 & 3
    cfg_dataset = _safe_select(cfg, "data.train_data_paths", default=None)
    cfg_model = _safe_select(cfg, "actor.model.model_path", default=None)
    eff_dataset = dataset_dir or _as_path_or_none(cfg_dataset)
    eff_model = model_path or _as_path_or_none(cfg_model)
    report.model_path = eff_model

    run_data_and_cross = dataset_dir is not None or _is_canonical_qtarget_cfg(cfg)
    if run_data_and_cross:
        if eff_dataset is None:
            if cfg_dataset is not None:
                report.errors.append(
                    f"[Layer 1: Data] data.train_data_paths must be a single dataset "
                    f"directory path for canonical_qtarget SFT, got {type(cfg_dataset).__name__}."
                )
            else:
                report.errors.append(
                    "[Layer 1: Data] data.train_data_paths is missing for canonical_qtarget SFT."
                )
            return report
        if eff_model is None:
            report.errors.append(
                "[Layer 3: Cross] actor.model.model_path is missing for canonical_qtarget SFT."
            )
            return report

        numeric_cache_dir = _as_path_or_none(
            _safe_select(cfg, "data.official.numeric_cache_dir", default=None)
        )
        data_errs, data_report, dataset_norm = validate_data_contract(
            eff_dataset,
            eff_model,
            sample_episodes=sample_episodes,
            frames_per_episode=frames_per_episode,
            numeric_cache_dir=numeric_cache_dir,
        )
        report.data = data_report
        report.errors.extend(data_errs)

        cross_errs, cross_report = validate_cross_config(
            cfg,
            dataset_dir=eff_dataset,
            dataset_norm=dataset_norm,
            model_path=eff_model,
            base_ckpt=base_ckpt,
            stage1_ckpt=stage1_ckpt,
        )
        report.cross = cross_report
        report.errors.extend(cross_errs)

    return report


def validate_resolved_cfg(
    cfg: DictConfig,
    *,
    sample_episodes: int = DEFAULT_DRIVER_SAMPLE_EPISODES,
    frames_per_episode: int = DEFAULT_FRAMES_PER_EPISODE,
) -> SftContractReport:
    """Driver hook invoked in train_vla_sft.py right after Hydra config resolution.

    Raises SftContractValidationError (before launching Ray workers) on any violation.
    """
    exp_name = str(
        _safe_select(cfg, "runner.logger.experiment_name", default="vla_sft")
    )
    report = validate_sft_contract(
        cfg,
        config_label=exp_name,
        sample_episodes=sample_episodes,
        frames_per_episode=frames_per_episode,
    )
    if not report.ok:
        raise SftContractValidationError(report)
    return report
