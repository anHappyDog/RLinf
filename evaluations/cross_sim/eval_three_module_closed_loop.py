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

"""Unified closed-loop evaluator for the 3-Module Decoupled 3D Architecture.

Supports composable ablations across:
  - Environments: ``libero``, ``maniskill3``, ``mujoco_dp`` (all 6 primitives), ``robolab`` (Isaac Sim 5.0), ``robodojo`` (Isaac Sim 5.1)
  - Geometry source: ``oracle`` | ``geo_expert`` (Stage B EE-local 3D Geometry Expert)
  - VLM grounder: ``oracle_mask`` | ``vllm`` (``ext_only`` / ``wrist_abstain_ext`` / ``dual_view``)
    with ``initial_only`` | ``periodic`` | ``event_uncertainty`` triggering
  - Action source: ``contact_planner`` (5 mm local contact-pair) | ``geo_action`` (Stage C Flow-Matching)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import types
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _prepare_standalone_rlinf_imports() -> None:
    """Allow pure-PyTorch ``geo_expert``/``geo_action`` imports in simulator venvs without Ray."""
    if importlib.util.find_spec("ray") is not None:
        return
    for pkg in (
        "rlinf",
        "rlinf.models",
        "rlinf.models.embodiment",
        "rlinf.data",
        "rlinf.data.datasets",
        "rlinf.data.datasets.openpi_official",
    ):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(_REPO_ROOT / Path(*pkg.split(".")))]  # type: ignore[attr-defined]
            sys.modules[pkg] = mod


_prepare_standalone_rlinf_imports()

from evaluations.cross_sim import (  # noqa: E402
    contract,
    libero_env,
    libero_robotiq_gripper,
    maniskill_env,
    robodojo_env,
    robolab_env,
    stress_test,
)
from evaluations.cross_sim import (  # noqa: E402
    dinov2_surface_closed_loop as d2cl,
)
from evaluations.cross_sim import (  # noqa: E402
    geometry_3d_probe as g3d,
)
from evaluations.cross_sim import (  # noqa: E402
    surface_oracle_probe as sop,
)
from evaluations.cross_sim import (  # noqa: E402
    vlm_scaling_probe as vsp,
)
from evaluations.cross_sim.spatial_memory import (  # noqa: E402
    BaseFrameVoxelMemory,
    SpatialKeyframe,
    SpatialKeyframeCache,
    SpatialMemoryMode,
    transverse_baseline_m,
)
from examples.sft.build_geo_action_shards import (  # noqa: E402
    DEFAULT_MAX_GRIPPER_WIDTH_M,
    DEFAULT_PICK_LIFT_GOAL_M,
    POS_QUANTUM_M,
    SEG_DEST,
    SEG_TARGET,
    build_visible_occ_and_points,
    canonicalize_task_mode,
    se3_inv,
)
from examples.sft.collect_3d_expert_data import apply_extrinsic_jitter  # noqa: E402
from rlinf.models.embodiment.geo_action import (  # noqa: E402
    CONTACT_APPROACH,
    CONTACT_GRASP_CARRY,
    CONTACT_PUSH_PRESS,
    CONTACT_RELEASE,
    V2_STATE_DIM,
    GeoActionPolicy,
    compute_surface_goal_flow,
    extract_calibrated_ray_tokens,
)
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    OCC_FREE as GEO_OCC_FREE,
)
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    OCC_SURFACE as GEO_OCC_SURFACE,
)
from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    SEM_ACTIVE,
    SEM_BACKGROUND,
    SEM_DEST,
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
    build_multiview_cost_volume,
    export_discrete_interface,
    get_normal_codebook,
    lift_visible_masks_to_surface,
)

EnvName = Literal["libero", "maniskill3", "mujoco_dp", "robolab", "robodojo"]
GeoSource = Literal["oracle", "geo_expert"]
VlmSource = Literal["oracle_mask", "vllm"]
VlmProtocol = Literal["ext_only", "wrist_abstain_ext", "dual_view"]
VlmTriggerMode = Literal["initial_only", "periodic", "event_uncertainty"]
ActionSource = Literal["contact_planner", "geo_action"]

MUJOCO_DP_SUITES: tuple[str, ...] = (
    "pick_d16",
    "pnp_general",
    "stacking_blocks",
    "drawer_open_close",
    "push_to_target",
    "rim_grasp_pick",
)
_STRIP_PREFIXES = ("_orig_mod.", "module.", "_fsdp_wrapped_module.")
_STEP_DIR_RE = re.compile(r"global_step_(\d+)$")
_PUSH_INTENTS = frozenset({"push_to_target", "drawer_close"})
_UPRIGHT_INTENTS = frozenset({"rim_grasp_pick"})
_DEST_INTENTS = frozenset(
    {
        "pnp_general",
        "stacking_blocks",
        "push_to_target",
        "drawer_open_close",
        "drawer_open",
        "drawer_close",
    }
)
_DEST_GROUNDING_INTENTS = _DEST_INTENTS - frozenset(
    {"drawer_open_close", "drawer_open", "drawer_close"}
)


def _strip_key(key: str) -> str:
    clean = key
    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_PREFIXES:
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                changed = True
    return clean


def _parse_ckpt_step(ckpt_path: Path) -> int | None:
    root = ckpt_path.parent if ckpt_path.is_file() else ckpt_path
    for cand in (
        root / "CHECKPOINT_COMPLETE.json",
        root.parent / "CHECKPOINT_COMPLETE.json",
    ):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if "global_step" in data and data["global_step"] is not None:
                    return int(data["global_step"])
            except (OSError, ValueError):
                pass
    for part in (root.name, root.parent.name):
        match = _STEP_DIR_RE.search(part)
        if match is not None:
            return int(match.group(1))
    return None


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats with None."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def save_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strictly finite JSON (``allow_nan=False``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_for_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def apply_deterministic_extrinsic_jitter(
    ee2cam: np.ndarray,
    *,
    rot_deg: float,
    trans_cm: float,
    seed: int,
    key: str,
) -> np.ndarray:
    """Apply deterministic SE(3) calibration jitter to ``ee2cam [V, 4, 4]``."""
    arr = np.asarray(ee2cam, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"Expected ee2cam [V, 4, 4], got {arr.shape}")
    if (
        rot_deg < 0.0
        or trans_cm < 0.0
        or not (math.isfinite(rot_deg) and math.isfinite(trans_cm))
    ):
        raise ValueError(
            f"Expected finite non-negative jitter, got rot_deg={rot_deg}, trans_cm={trans_cm}"
        )
    if rot_deg == 0.0 and trans_cm == 0.0:
        return arr.copy()
    digest = hashlib.blake2b(f"{int(seed)}:{key}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(
        int.from_bytes(digest, byteorder="little", signed=False)
    )
    return apply_extrinsic_jitter(
        arr, rng, max_rot_deg=float(rot_deg), max_trans_cm=float(trans_cm)
    )


def _make_se3(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rot, dtype=np.float64)
    mat[:3, 3] = np.asarray(pos, dtype=np.float64)
    return mat


def _resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Module 1: VLM Grounder & Event/Uncertainty Trigger Controller
# ---------------------------------------------------------------------------


def grounding_to_mask(
    parsed: vsp.ParsedGrounding,
    image_hw: tuple[int, int],
    *,
    robot_mask: np.ndarray | None = None,
    point_radius_frac: float = 0.03,
) -> np.ndarray:
    """Convert normalized ``ParsedGrounding`` into a ``(H, W)`` boolean target mask."""
    h, w = int(image_hw[0]), int(image_hw[1])
    mask = np.zeros((h, w), dtype=bool)
    if not parsed.valid or parsed.abstained or not parsed.visible:
        return mask

    if parsed.bbox is not None:
        x1, y1, x2, y2 = parsed.bbox
        ix1 = max(0, min(w - 1, int(math.floor(x1 * w))))
        iy1 = max(0, min(h - 1, int(math.floor(y1 * h))))
        ix2 = max(ix1 + 1, min(w, int(math.ceil(x2 * w))))
        iy2 = max(iy1 + 1, min(h, int(math.ceil(y2 * h))))
        mask[iy1:iy2, ix1:ix2] = True
    elif parsed.point is not None:
        cx = int(round(parsed.point[0] * (w - 1)))
        cy = int(round(parsed.point[1] * (h - 1)))
        rad = max(6, int(round(point_radius_frac * min(h, w))))
        yy, xx = np.ogrid[:h, :w]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad

    if robot_mask is not None:
        mask &= ~np.asarray(robot_mask, dtype=bool)
    return mask


@dataclass
class VlmQueryOutcome:
    """Result of one VLM grounding query across available RGB views."""

    active_masks: np.ndarray  # [V, H, W] bool
    masked_view_indices: tuple[int, ...]
    abstained: bool
    valid: bool
    vlm_calls: int
    abstain_count: int
    latency_ms: float
    protocol_used: str
    error: str | None = None


class VlmGrounder:
    """Module 1: OpenAI-compatible vLLM grounder reusing ``vlm_scaling_probe`` protocol/parser."""

    def __init__(
        self,
        *,
        source: VlmSource,
        vlm_url: str | None = None,
        vlm_model: str = "qwen3.5",
        protocol: VlmProtocol = "wrist_abstain_ext",
        timeout_s: float = 30.0,
    ) -> None:
        self.source: VlmSource = source
        self.vlm_url = vlm_url
        self.vlm_model = str(vlm_model)
        self.protocol: VlmProtocol = protocol
        self.timeout_s = float(timeout_s)
        self._opener: urllib.request.OpenerDirector | None = None
        self._chat_url: str | None = None
        if self.source == "vllm":
            if not vlm_url:
                raise ValueError("--vlm-url is required when --vlm-source vllm")
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            self._chat_url = vsp._chat_completions_url(vlm_url)

    def _query_once(
        self,
        proto: str,
        rgb_pair: np.ndarray,
        prompt: str,
        image_hw: tuple[int, int],
        *,
        target_role: str = "target",
    ) -> tuple[vsp.ParsedGrounding, int, float, str | None]:
        assert self._opener is not None and self._chat_url is not None
        payload, view_idx, allow_abstain = vsp.build_protocol_request(
            proto, rgb_pair, prompt, self.vlm_model, target_role=target_role
        )
        raw_text, dt_ms, err = vsp._post_chat(
            self._opener, self._chat_url, payload, self.timeout_s
        )
        parsed = vsp.parse_grounding_response(
            raw_text, image_hw=image_hw, allow_abstain=allow_abstain
        )
        return parsed, view_idx, float(dt_ms), err

    def query_dest(
        self,
        rgb_views: np.ndarray,
        prompt: str,
        *,
        robot_masks: np.ndarray | None = None,
        wrist_view_idx: int = 1,
    ) -> VlmQueryOutcome:
        """Ground static destination / placement region from the external RGB view."""
        n_views, h, w = (
            int(rgb_views.shape[0]),
            int(rgb_views.shape[1]),
            int(rgb_views.shape[2]),
        )
        out_masks = np.zeros((n_views, h, w), dtype=bool)
        if self.source == "oracle_mask":
            return VlmQueryOutcome(
                active_masks=out_masks,
                masked_view_indices=(),
                abstained=False,
                valid=False,
                vlm_calls=0,
                abstain_count=0,
                latency_ms=0.0,
                protocol_used="oracle_mask_dest_noop",
            )

        w_idx = min(wrist_view_idx, n_views - 1)
        rgb_pair = np.stack((rgb_views[0], rgb_views[w_idx]), axis=0)
        rob_ext = robot_masks[0] if robot_masks is not None else None
        parsed, _, dt_ms, err = self._query_once(
            "ext_only", rgb_pair, prompt, (h, w), target_role="dest"
        )
        out_masks[0] = grounding_to_mask(parsed, (h, w), robot_mask=rob_ext)
        has_mask = bool(np.any(out_masks[0]))
        return VlmQueryOutcome(
            active_masks=out_masks,
            masked_view_indices=(0,) if has_mask else (),
            abstained=bool(parsed.abstained),
            valid=bool(parsed.valid and has_mask),
            vlm_calls=1,
            abstain_count=0,
            latency_ms=float(dt_ms),
            protocol_used="dest_ext_only",
            error=err,
        )

    def query(
        self,
        rgb_views: np.ndarray,
        prompt: str,
        *,
        oracle_masks: np.ndarray | None = None,
        robot_masks: np.ndarray | None = None,
        wrist_view_idx: int = 1,
    ) -> VlmQueryOutcome:
        """Produce per-view boolean target masks and exact VLM call / abstain accounting."""
        n_views, h, w = (
            int(rgb_views.shape[0]),
            int(rgb_views.shape[1]),
            int(rgb_views.shape[2]),
        )
        if self.source == "oracle_mask":
            if oracle_masks is None:
                raise ValueError("oracle_masks required when vlm_source='oracle_mask'")
            masks = np.asarray(oracle_masks, dtype=bool)
            return VlmQueryOutcome(
                active_masks=masks,
                masked_view_indices=tuple(range(n_views)),
                abstained=False,
                valid=True,
                vlm_calls=0,
                abstain_count=0,
                latency_ms=0.0,
                protocol_used="oracle_mask",
            )

        out_masks = np.zeros((n_views, h, w), dtype=bool)
        w_idx = min(wrist_view_idx, n_views - 1)
        rgb_pair = np.stack((rgb_views[0], rgb_views[w_idx]), axis=0)
        rob_ext = robot_masks[0] if robot_masks is not None else None
        rob_wri = robot_masks[w_idx] if robot_masks is not None else None

        calls = 0
        abstains = 0
        lat_ms = 0.0

        if self.protocol == "ext_only":
            parsed, _, dt_ms, err = self._query_once(
                "ext_only", rgb_pair, prompt, (h, w)
            )
            calls += 1
            lat_ms += dt_ms
            out_masks[0] = grounding_to_mask(parsed, (h, w), robot_mask=rob_ext)
            return VlmQueryOutcome(
                active_masks=out_masks,
                masked_view_indices=(0,),
                abstained=bool(parsed.abstained),
                valid=bool(parsed.valid),
                vlm_calls=calls,
                abstain_count=abstains,
                latency_ms=lat_ms,
                protocol_used="ext_only",
                error=err,
            )

        if self.protocol == "wrist_abstain_ext":
            parsed_w, _, dt_w, err_w = self._query_once(
                "wrist_closeup", rgb_pair, prompt, (h, w)
            )
            calls += 1
            lat_ms += dt_w
            if parsed_w.valid and not parsed_w.abstained:
                out_masks[w_idx] = grounding_to_mask(
                    parsed_w, (h, w), robot_mask=rob_wri
                )
                return VlmQueryOutcome(
                    active_masks=out_masks,
                    masked_view_indices=(w_idx,),
                    abstained=False,
                    valid=True,
                    vlm_calls=calls,
                    abstain_count=abstains,
                    latency_ms=lat_ms,
                    protocol_used="wrist_closeup",
                    error=err_w,
                )
            if parsed_w.abstained:
                abstains += 1
            parsed_e, _, dt_e, err_e = self._query_once(
                "ext_only", rgb_pair, prompt, (h, w)
            )
            calls += 1
            lat_ms += dt_e
            out_masks[0] = grounding_to_mask(parsed_e, (h, w), robot_mask=rob_ext)
            return VlmQueryOutcome(
                active_masks=out_masks,
                masked_view_indices=(0,),
                abstained=bool(parsed_w.abstained and not parsed_e.valid),
                valid=bool(parsed_e.valid),
                vlm_calls=calls,
                abstain_count=abstains,
                latency_ms=lat_ms,
                protocol_used="wrist_abstain_ext->ext_fallback",
                error=err_e or err_w,
            )

        if self.protocol == "dual_view":
            parsed_d, _, dt_d, err_d = self._query_once(
                "dual_view", rgb_pair, prompt, (h, w)
            )
            calls += 1
            lat_ms += dt_d
            if parsed_d.valid and not parsed_d.abstained:
                out_masks[w_idx] = grounding_to_mask(
                    parsed_d, (h, w), robot_mask=rob_wri
                )
                return VlmQueryOutcome(
                    active_masks=out_masks,
                    masked_view_indices=(w_idx,),
                    abstained=False,
                    valid=True,
                    vlm_calls=calls,
                    abstain_count=abstains,
                    latency_ms=lat_ms,
                    protocol_used="dual_view",
                    error=err_d,
                )
            if parsed_d.abstained:
                abstains += 1
            parsed_e, _, dt_e, err_e = self._query_once(
                "ext_only", rgb_pair, prompt, (h, w)
            )
            calls += 1
            lat_ms += dt_e
            out_masks[0] = grounding_to_mask(parsed_e, (h, w), robot_mask=rob_ext)
            return VlmQueryOutcome(
                active_masks=out_masks,
                masked_view_indices=(0,),
                abstained=bool(parsed_d.abstained and not parsed_e.valid),
                valid=bool(parsed_e.valid),
                vlm_calls=calls,
                abstain_count=abstains,
                latency_ms=lat_ms,
                protocol_used="dual_view->ext_fallback",
                error=err_e or err_d,
            )

        raise ValueError(f"Unsupported VLM protocol: {self.protocol!r}")


class VlmTriggerController:
    """Episode-scoped VLM query trigger state machine and telemetry tracker."""

    def __init__(
        self,
        *,
        mode: VlmTriggerMode = "event_uncertainty",
        refresh_every: int = 4,
        var_thresh: float = 0.0004,
        subgoal_thresh_m: float = 0.02,
    ) -> None:
        if refresh_every <= 0:
            raise ValueError(f"Expected refresh_every > 0, got {refresh_every}")
        if var_thresh < 0.0 or subgoal_thresh_m < 0.0:
            raise ValueError("Thresholds must be non-negative")
        self.mode: VlmTriggerMode = mode
        self.refresh_every = int(refresh_every)
        self.var_thresh = float(var_thresh)
        self.subgoal_thresh_m = float(subgoal_thresh_m)

        self.vlm_calls: int = 0
        self.vlm_abstain_count: int = 0
        self.event_trigger_counts: Counter[str] = Counter()
        self.action_var_history: list[float] = []
        self._subgoal_triggered_while_near: bool = False

    def should_query(
        self,
        *,
        step_idx: int,
        n_active_surfels: int | None = None,
        last_abstained: bool = False,
        empty_grip_slip: bool = False,
        goal_delta_norm_m: float | None = None,
        action_var: float | None = None,
    ) -> tuple[bool, str | None]:
        """Return ``(trigger, reason)`` for the current step without mutating call counts."""
        if step_idx == 0:
            return True, "initial"

        if n_active_surfels is not None and int(n_active_surfels) == 0:
            return True, "zero_active_surfels"

        if self.mode == "initial_only":
            return False, None

        if self.mode == "periodic":
            if step_idx % self.refresh_every == 0:
                return True, "periodic"
            return False, None

        # event_uncertainty: hard events first, then soft action-variance knob.
        if last_abstained:
            return True, "abstain"
        if empty_grip_slip:
            return True, "empty_grip_slip"
        if goal_delta_norm_m is not None:
            is_near = float(goal_delta_norm_m) < self.subgoal_thresh_m
            if is_near and not self._subgoal_triggered_while_near:
                self._subgoal_triggered_while_near = True
                return True, "subgoal_reached"
            if not is_near:
                self._subgoal_triggered_while_near = False
        if action_var is not None and float(action_var) > self.var_thresh:
            return True, "action_variance"
        return False, None

    def record_query(self, reason: str, outcome: VlmQueryOutcome) -> None:
        self.event_trigger_counts[str(reason)] += 1
        self.vlm_calls += int(outcome.vlm_calls)
        self.vlm_abstain_count += int(outcome.abstain_count)

    def record_action_var(self, var_val: float) -> None:
        if math.isfinite(var_val):
            self.action_var_history.append(float(var_val))

    def summary(self) -> dict[str, Any]:
        mean_var = (
            round(float(np.mean(self.action_var_history)), 8)
            if self.action_var_history
            else None
        )
        return {
            "vlm_calls": int(self.vlm_calls),
            "vlm_abstain_count": int(self.vlm_abstain_count),
            "event_trigger_counts": dict(self.event_trigger_counts),
            "mean_action_var": mean_var,
        }


# ---------------------------------------------------------------------------
# Module 2: Stage B 3D Geometry Expert Runner & Firewall Converters
# ---------------------------------------------------------------------------


@dataclass
class GeoFirewallOutput:
    """Gradient-cut discrete ``(G, S)`` firewall bundle in EE-local coordinates."""

    occ_grid: np.ndarray  # [X, Y, Z] uint8 {0=free, 1=surface, 2=unknown}
    semantic_label: np.ndarray  # [X, Y, Z] uint8 {0=unk, 1=bg, 2=active, 3=dest}
    points: np.ndarray  # [N, 12] float32
    valid_mask: np.ndarray  # [N] bool
    grid: VoxelGrid
    latency_ms: float
    n_active_surfels: int
    n_dest_surfels: int
    # Optional cached raw logits/offsets on device for zero-cost VLM re-lifting on the same step
    _raw_preds: dict[str, torch.Tensor] | None = field(default=None, repr=False)


class GeoExpertRunner:
    """Loader and BF16 inference wrapper for Stage B ``GeoExpert`` checkpoints."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: str | torch.device | None = None,
        precision: Literal["bf16", "fp32"] = "bf16",
        dinov2_model_path: str | None = None,
    ) -> None:
        self.ckpt_path = Path(ckpt_path).expanduser().resolve()
        self.device = (
            device if isinstance(device, torch.device) else _resolve_device(device)
        )
        self.precision = precision
        self.use_amp = self.device.type == "cuda" and precision == "bf16"
        self.global_step = _parse_ckpt_step(self.ckpt_path)

        root = self.ckpt_path.parent if self.ckpt_path.is_file() else self.ckpt_path
        cfg_path = root / "config.json"
        weights_path = (
            self.ckpt_path if self.ckpt_path.is_file() else (root / "model.pt")
        )
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing GeoExpert config.json at {cfg_path}")
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing GeoExpert model.pt at {weights_path}")

        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = GeoExpertConfig.from_dict(cfg_dict)
        if cfg.dinov2_config is None and dinov2_model_path is not None:
            cfg.dinov2_model_path = str(dinov2_model_path)
        self.config = cfg
        self.grid = cfg.grid

        # Guard against CUDA-mismatched torchaudio in simulator venvs when transformers imports Dinov2Model.
        if importlib.util.find_spec("torchaudio") is not None:
            try:
                import torchaudio  # noqa: F401
            except RuntimeError:
                import transformers.utils
                import transformers.utils.import_utils as _tiu

                transformers.utils.is_torchaudio_available = lambda: False
                _tiu.is_torchaudio_available = lambda: False

        # Construct offline from saved dinov2_config when available; all weights come from model.pt.
        self.model = GeoExpert(cfg, load_pretrained=False)
        raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        cleaned = {_strip_key(k): v for k, v in raw_state.items()}
        self.model.load_state_dict(cleaned, strict=True)
        self.model.to(self.device).eval()

    def _prepare_rgb_tensor(self, rgb_views: np.ndarray) -> torch.Tensor:
        rgb_arr = np.asarray(rgb_views)
        if rgb_arr.ndim != 4:
            raise ValueError(
                f"Expected rgb_views [V, H, W, 3] or [V, 3, H, W], got {rgb_arr.shape}"
            )
        if rgb_arr.shape[-1] == 3:
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_arr)).permute(0, 3, 1, 2)
        else:
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_arr))
        rgb_t = rgb_t.unsqueeze(0).to(self.device, non_blocking=True)
        if rgb_t.dtype == torch.uint8:
            return rgb_t.float().div(255.0)
        return rgb_t.float()

    @torch.no_grad()
    def forward_volume(
        self,
        rgb_views: np.ndarray,
        intrinsics: np.ndarray,
        ee2cam: np.ndarray,
    ) -> tuple[dict[str, torch.Tensor], float]:
        """Run ``GeoExpert.forward`` on ``rgb [V,H,W,3]``, ``intr [V,4]``, ``ee2cam [V,4,4]``."""
        rgb_t = self._prepare_rgb_tensor(rgb_views)
        intr_t = (
            torch.from_numpy(np.ascontiguousarray(intrinsics, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        ec_t = (
            torch.from_numpy(np.ascontiguousarray(ee2cam, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            preds = self.model(rgb_t, intr_t, ec_t)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return preds, float(latency_ms)

    @torch.no_grad()
    def forward_volume_with_cache(
        self,
        rgb_live: np.ndarray,
        intr_live: np.ndarray,
        ee2cam_live: np.ndarray,
        cached_kfs: list[SpatialKeyframe],
        t_ee_d18: np.ndarray,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
        """Encode only live RGB frames, fuse cached wrist descriptors, and run 3D U-Net."""
        rgb_t = self._prepare_rgb_tensor(rgb_live)
        orig_hw = (int(rgb_t.shape[-2]), int(rgb_t.shape[-1]))
        intr_list = [np.asarray(intr_live, dtype=np.float32)]
        ec_list = [np.asarray(ee2cam_live, dtype=np.float32)]
        t_ee_f64 = np.asarray(t_ee_d18, dtype=np.float64).reshape(4, 4)
        for kf in cached_kfs:
            if kf.orig_hw != orig_hw:
                raise ValueError(
                    f"Cached keyframe orig_hw {kf.orig_hw} != live orig_hw {orig_hw}"
                )
            intr_list.append(np.asarray(kf.intrinsics, dtype=np.float32).reshape(1, 4))
            ec_k = (se3_inv(kf.cam2base_cv) @ t_ee_f64).astype(np.float32)
            ec_list.append(ec_k[None, :, :])

        intr_t = (
            torch.from_numpy(np.ascontiguousarray(np.concatenate(intr_list, axis=0)))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        ec_t = (
            torch.from_numpy(np.ascontiguousarray(np.concatenate(ec_list, axis=0)))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            desc_live = self.model.encoder(rgb_t)
            w_idx = 1 if desc_live.shape[1] > 1 else 0
            wrist_desc = desc_live[:, w_idx : w_idx + 1].detach()
            if cached_kfs:
                cached_descs = [
                    kf.descriptor.to(device=desc_live.device, dtype=desc_live.dtype)
                    for kf in cached_kfs
                ]
                descriptors = torch.cat([desc_live, *cached_descs], dim=1)
            else:
                descriptors = desc_live
            cost_vol = build_multiview_cost_volume(
                descriptors,
                intr_t,
                ec_t,
                orig_hw=orig_hw,
                grid=self.grid,
                desc_groups=self.config.desc_groups,
                min_depth_m=self.config.min_depth_m,
            )
            preds = self.model.unet(cost_vol)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return preds, wrist_desc, float(latency_ms)

    @torch.no_grad()
    def lift_and_export(
        self,
        preds: dict[str, torch.Tensor],
        intrinsics: np.ndarray,
        ee2cam: np.ndarray,
        active_masks: np.ndarray,
        *,
        dest_masks: np.ndarray | None = None,
        masked_view_indices: tuple[int, ...] | None = None,
        dest_masked_view_indices: tuple[int, ...] | None = None,
        num_surfels: int = 2048,
        pos_quantum_m: float = POS_QUANTUM_M,
        latency_ms: float = 0.0,
    ) -> GeoFirewallOutput:
        """Lift 2D masks onto first-hit predicted visible surface and export discrete ``(G, S)``."""
        occ_state = preds["occ_logits"].argmax(dim=1).to(torch.uint8)
        act_views = (
            list(masked_view_indices)
            if masked_view_indices is not None
            else list(range(int(active_masks.shape[0])))
        )
        dst_views: list[int] = (
            []
            if dest_masks is None
            else (
                list(dest_masked_view_indices)
                if dest_masked_view_indices is not None
                else act_views
            )
        )

        def _lift_subset(
            v_idx: list[int],
            act_arr: np.ndarray,
            dst_arr: np.ndarray | None,
        ) -> torch.Tensor:
            if not v_idx:
                return torch.zeros_like(occ_state)
            act_sel = np.ascontiguousarray(act_arr[v_idx], dtype=np.float32)
            intr_sel = np.ascontiguousarray(intrinsics[v_idx], dtype=np.float32)
            ec_sel = np.ascontiguousarray(ee2cam[v_idx], dtype=np.float32)
            act_t = torch.from_numpy(act_sel).unsqueeze(0).to(self.device)
            intr_t = torch.from_numpy(intr_sel).unsqueeze(0).to(self.device)
            ec_t = torch.from_numpy(ec_sel).unsqueeze(0).to(self.device)
            dst_t = None
            if dst_arr is not None:
                dst_sel = np.ascontiguousarray(dst_arr[v_idx], dtype=np.float32)
                dst_t = torch.from_numpy(dst_sel).unsqueeze(0).to(self.device)
            return lift_visible_masks_to_surface(
                occ_state,
                act_t,
                intr_t,
                ec_t,
                grid=self.grid,
                dest_mask=dst_t,
            )["semantic_label"]

        if dest_masks is None or dst_views == act_views:
            sem_label = _lift_subset(act_views, active_masks, dest_masks)
        else:
            # Lift active and dest on their own grounded views so unmasked views never outvote either.
            sem_act = _lift_subset(act_views, active_masks, None)
            sem_dst = _lift_subset(
                dst_views, np.zeros_like(dest_masks, dtype=bool), dest_masks
            )
            is_act = sem_act == SEM_ACTIVE
            is_dst = sem_dst == SEM_DEST
            conflict = is_act & is_dst
            sem_label = torch.zeros_like(occ_state)
            is_bg = (sem_act == SEM_BACKGROUND) | (sem_dst == SEM_BACKGROUND)
            sem_label[is_bg] = SEM_BACKGROUND
            sem_label[is_act & (~conflict)] = SEM_ACTIVE
            sem_label[is_dst & (~conflict)] = SEM_DEST

        fw = export_discrete_interface(
            preds["occ_logits"],
            preds["subcell_offset"],
            preds["normal_ee"],
            grid=self.grid,
            semantic_label=sem_label,
            num_surfels=int(num_surfels),
            pos_quantum_m=float(pos_quantum_m),
        )
        occ_np = fw["occ_grid"][0].cpu().numpy().astype(np.uint8, copy=False)
        sem_np = sem_label[0].cpu().numpy().astype(np.uint8, copy=False)
        pts_np = fw["surfels"][0].cpu().numpy().astype(np.float32, copy=False)
        val_np = fw["surfel_mask"][0].cpu().numpy().astype(bool, copy=False)
        n_act = int(np.sum(val_np & (pts_np[:, 7] > 0.5)))
        n_dst = int(np.sum((occ_np == GEO_OCC_SURFACE) & (sem_np == SEM_DEST)))
        return GeoFirewallOutput(
            occ_grid=occ_np,
            semantic_label=sem_np,
            points=pts_np,
            valid_mask=val_np,
            grid=self.grid,
            latency_ms=float(latency_ms),
            n_active_surfels=n_act,
            n_dest_surfels=n_dst,
            _raw_preds=preds,
        )

    @torch.no_grad()
    def predict_firewall(
        self,
        rgb_views: np.ndarray,
        intrinsics: np.ndarray,
        ee2cam: np.ndarray,
        active_masks: np.ndarray,
        *,
        dest_masks: np.ndarray | None = None,
        masked_view_indices: tuple[int, ...] | None = None,
        dest_masked_view_indices: tuple[int, ...] | None = None,
        num_surfels: int = 2048,
        pos_quantum_m: float = POS_QUANTUM_M,
    ) -> GeoFirewallOutput:
        """End-to-end calibrated multi-view RGB -> BF16 ``GeoExpert`` -> discrete ``(G, S)``."""
        preds, dt_ms = self.forward_volume(rgb_views, intrinsics, ee2cam)
        return self.lift_and_export(
            preds,
            intrinsics,
            ee2cam,
            active_masks,
            dest_masks=dest_masks,
            masked_view_indices=masked_view_indices,
            dest_masked_view_indices=dest_masked_view_indices,
            num_surfels=num_surfels,
            pos_quantum_m=pos_quantum_m,
            latency_ms=dt_ms,
        )


def geo_expert_firewall_to_planner_inputs(
    firewall: GeoFirewallOutput,
    ee_pos_base: np.ndarray,
    ee_rot_base: np.ndarray,
    *,
    voxel_size_m: float = 0.005,
    grid_half_extent_m: float = 0.16,
) -> tuple[sop.OccupancyGrid, sop.SurfaceCloud]:
    """Transform discrete EE-local ``GeoExpert`` firewall ``(G, S)`` into base-frame planner inputs."""
    ee_p = np.asarray(ee_pos_base, dtype=np.float64).reshape(3)
    ee_r = np.asarray(ee_rot_base, dtype=np.float64).reshape(3, 3)

    valid = firewall.valid_mask
    act_mask = valid & (firewall.points[:, 7] > 0.5)
    if not np.any(act_mask):
        empty = np.zeros((0, 3), dtype=np.float64)
        empty_grid = sop.OccupancyGrid(
            origin=np.zeros(3, dtype=np.float64),
            voxel_size_m=float(voxel_size_m),
            occ=np.zeros((1, 1, 1), dtype=np.uint8),
            target_surface=np.zeros((1, 1, 1), dtype=bool),
            obs_surface=np.zeros((1, 1, 1), dtype=bool),
        )
        return empty_grid, sop.SurfaceCloud(empty, empty.copy(), empty.copy())

    pts_ee = firewall.points[act_mask, 0:3].astype(np.float64)
    nrm_ee = firewall.points[act_mask, 3:6].astype(np.float64)
    t_pts_b = ee_p[None, :] + pts_ee @ ee_r.T
    t_nrm_b = nrm_ee @ ee_r.T
    n_norm = np.linalg.norm(t_nrm_b, axis=-1, keepdims=True)
    t_nrm_b = np.where(n_norm > 1e-8, t_nrm_b / np.maximum(n_norm, 1e-8), 0.0)
    vdir_b = ee_p[None, :] - t_pts_b
    v_norm = np.linalg.norm(vdir_b, axis=-1, keepdims=True)
    vdir_b = np.where(v_norm > 1e-8, vdir_b / np.maximum(v_norm, 1e-8), 0.0)
    target_cloud = sop.SurfaceCloud(points=t_pts_b, normals=t_nrm_b, view_dirs=vdir_b)

    # Build axis-aligned base-frame OccupancyGrid centered on predicted target surfels.
    t_min = t_pts_b.min(axis=0)
    t_max = t_pts_b.max(axis=0)
    center = 0.5 * (t_min + t_max)
    half_xy = max(
        float(grid_half_extent_m),
        0.5 * float(max(t_max[0] - t_min[0], t_max[1] - t_min[1])) + 0.11,
    )
    half_z_lo = max(0.08, 0.5 * float(t_max[2] - t_min[2]) + 0.06)
    half_z_hi = max(0.18, 0.5 * float(t_max[2] - t_min[2]) + 0.16)
    lo = np.array(
        [center[0] - half_xy, center[1] - half_xy, center[2] - half_z_lo],
        dtype=np.float64,
    )
    hi = np.array(
        [center[0] + half_xy, center[1] + half_xy, center[2] + half_z_hi],
        dtype=np.float64,
    )
    vs = float(voxel_size_m)
    origin = np.floor(lo / vs) * vs
    dims = np.maximum(np.ceil((hi - origin) / vs).astype(np.int64), 4)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vox_b = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)

    # Pull-resample EE-local discrete grid into base grid (zero discretization holes).
    vox_ee = (vox_b - ee_p[None, :]) @ ee_r
    ee_origin = np.asarray(firewall.grid.origin, dtype=np.float64)
    ee_vs = float(firewall.grid.voxel_size)
    enx, eny, enz = firewall.grid.dims
    ijk = np.floor((vox_ee - ee_origin[None, :]) / ee_vs).astype(np.int64)
    inb = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < enx)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < eny)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < enz)
    )

    occ_base = np.full((nx * ny * nz,), sop.OCC_UNKNOWN, dtype=np.uint8)
    tgt_base = np.zeros((nx * ny * nz,), dtype=bool)
    obs_base = np.zeros((nx * ny * nz,), dtype=bool)

    if np.any(inb):
        v = ijk[inb]
        src_occ = firewall.occ_grid[v[:, 0], v[:, 1], v[:, 2]]
        src_sem = firewall.semantic_label[v[:, 0], v[:, 1], v[:, 2]]
        # Remap geo_expert {0=FREE, 1=SURFACE, 2=UNKNOWN} -> sop {0=UNKNOWN, 1=FREE, 2=SURFACE}.
        mapped = np.full(src_occ.shape, sop.OCC_UNKNOWN, dtype=np.uint8)
        mapped[src_occ == GEO_OCC_FREE] = sop.OCC_FREE
        mapped[src_occ == GEO_OCC_SURFACE] = sop.OCC_SURFACE
        occ_base[inb] = mapped
        is_surf = src_occ == GEO_OCC_SURFACE
        is_tgt = is_surf & (src_sem == SEM_ACTIVE)
        tgt_base[inb] = is_tgt
        obs_base[inb] = is_surf & (~is_tgt)

    occ_grid_base = sop.OccupancyGrid(
        origin=origin,
        voxel_size_m=vs,
        occ=occ_base.reshape(nx, ny, nz),
        target_surface=tgt_base.reshape(nx, ny, nz),
        obs_surface=obs_base.reshape(nx, ny, nz),
    )
    return occ_grid_base, target_cloud


# ---------------------------------------------------------------------------
# Module 3: Stage C Pure-3D Action Expert Runner & Causal State/Goal Helpers
# ---------------------------------------------------------------------------


class OnlineCausalContactModeTracker:
    """Online strictly causal state machine matching ``build_geo_action_shards.derive_causal_contact_modes``."""

    def __init__(
        self,
        *,
        task_intent: str,
        explicit_contact_mode: int | None = None,
    ) -> None:
        self.task_intent = canonicalize_task_mode(task_intent)
        self.explicit_contact_mode = explicit_contact_mode
        self._w0: float | None = None
        self._grasp_thresh: float = 0.068
        self._tgt_pos_0: np.ndarray | None = None
        self.has_grasped: bool = False
        self.released: bool = False
        self._min_grasp_width: float = float("inf")
        self.last_mode: int = CONTACT_APPROACH

    def update(
        self,
        *,
        grip_width_m: float,
        ee_pos_base: np.ndarray,
        target_pos_base: np.ndarray | None,
        dest_pos_base: np.ndarray | None = None,
    ) -> tuple[int, bool]:
        """Return ``(contact_mode, empty_grip_slip)`` using ONLY ``<= t`` observations."""
        w = float(grip_width_m)
        ee_p = np.asarray(ee_pos_base, dtype=np.float64).reshape(3)
        tgt_p = (
            np.asarray(target_pos_base, dtype=np.float64).reshape(3)
            if target_pos_base is not None
            else None
        )
        if self._w0 is None:
            self._w0 = w
            self._grasp_thresh = min(0.068, self._w0 - 0.008)
        if self._tgt_pos_0 is None and tgt_p is not None:
            self._tgt_pos_0 = tgt_p.copy()

        if self.explicit_contact_mode is not None:
            self.last_mode = int(self.explicit_contact_mode)
            return self.last_mode, False
        if self.task_intent in _PUSH_INTENTS:
            self.last_mode = CONTACT_PUSH_PRESS
            return self.last_mode, False

        ee_tgt_dist = (
            float(np.linalg.norm(ee_p - tgt_p)) if tgt_p is not None else float("inf")
        )
        has_dest = dest_pos_base is not None and bool(
            np.isfinite(np.asarray(dest_pos_base, dtype=np.float64)).all()
        )
        tgt_dest_dist = (
            float(np.linalg.norm(tgt_p - np.asarray(dest_pos_base, dtype=np.float64)))
            if (has_dest and tgt_p is not None)
            else float("inf")
        )
        tgt_moved = (
            float(np.linalg.norm(tgt_p - self._tgt_pos_0))
            if (tgt_p is not None and self._tgt_pos_0 is not None)
            else 0.0
        )

        empty_grip_slip = False
        if not self.has_grasped and not self.released:
            if w < self._grasp_thresh or (ee_tgt_dist < 0.06 and w < 0.065):
                self.has_grasped = True
                self._min_grasp_width = w
        elif self.has_grasped and not self.released:
            if w < self._min_grasp_width:
                self._min_grasp_width = w
            opened_after_grasp = w > (self._min_grasp_width + 0.006)
            reached_place = has_dest and (tgt_dest_dist < 0.12 or tgt_moved > 0.03)
            if opened_after_grasp and reached_place:
                self.released = True
            elif not has_dest and w > (self._grasp_thresh + 0.008):
                self.has_grasped = False
                self._min_grasp_width = float("inf")
            # Detect empty-jaw closure slip (gripper fully closed < 6 mm while away from target).
            if w < 0.006 and ee_tgt_dist > 0.06:
                empty_grip_slip = True

        if self.released:
            mode = CONTACT_RELEASE
        elif self.has_grasped:
            mode = CONTACT_GRASP_CARRY
        else:
            mode = CONTACT_APPROACH
        self.last_mode = mode
        return mode, empty_grip_slip


def populate_causal_surfel_channels(
    points: np.ndarray,
    valid_mask: np.ndarray,
    *,
    t_ee_base: np.ndarray,
    target_pos_base: np.ndarray | None,
    goal_pos_base: np.ndarray | None,
    contact_mode: int,
    zero_unc: bool = False,
) -> tuple[np.ndarray, float | None]:
    """Populate causal ``goal_delta_p_ee`` (ch 8:11) & ``contact_mode`` (ch 11) matching shards."""
    pts = np.array(points, dtype=np.float32, copy=True)
    valid = np.asarray(valid_mask, dtype=bool)
    act_valid = pts[:, 7] * valid.astype(np.float32)
    if zero_unc:
        pts[:, 6] = 0.0

    if target_pos_base is None or goal_pos_base is None:
        pts[:, 8:11] = 0.0
        pts[:, 11] = np.where(act_valid > 0.5, float(int(contact_mode)), 0.0).astype(
            np.float32
        )
        pts[~valid] = 0.0
        return pts, None

    t_obj_0 = np.eye(4, dtype=np.float64)
    t_obj_0[:3, 3] = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
    t_obj_g = t_obj_0.copy()
    t_obj_g[:3, 3] = np.asarray(goal_pos_base, dtype=np.float64).reshape(3)

    flow = compute_surface_goal_flow(
        pts[:, 0:3],
        np.asarray(t_ee_base, dtype=np.float64),
        t_obj_0,
        t_obj_g,
        active_mask=act_valid,
    )
    pts[:, 8:11] = flow.astype(np.float32, copy=False)
    pts[:, 11] = np.where(act_valid > 0.5, float(int(contact_mode)), 0.0).astype(
        np.float32
    )
    pts[~valid] = 0.0
    goal_delta_norm = float(
        np.linalg.norm(
            np.asarray(goal_pos_base, dtype=np.float64)
            - np.asarray(target_pos_base, dtype=np.float64)
        )
    )
    return pts, goal_delta_norm


def build_geo_action_state(
    ee_rot_d18_base: np.ndarray,
    grip_width_m: float,
    *,
    task_intent: str,
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 5D ``state = [g_ee(3), grip_norm, upright_lock]`` matching shard builder."""
    g_ee = (-np.asarray(ee_rot_d18_base, dtype=np.float64)[2, :]).astype(np.float32)
    grip_valid = math.isfinite(float(grip_width_m)) and max_gripper_width_m > 0.0
    grip_norm = (
        float(np.clip(float(grip_width_m) / float(max_gripper_width_m), 0.0, 1.0))
        if grip_valid
        else 0.0
    )
    upright_lock = (
        1.0 if canonicalize_task_mode(task_intent) in _UPRIGHT_INTENTS else 0.0
    )
    state = np.array(
        [g_ee[0], g_ee[1], g_ee[2], grip_norm, upright_lock], dtype=np.float32
    )
    state_mask = np.array(
        [1.0, 1.0, 1.0, 1.0 if grip_valid else 0.0, 1.0], dtype=np.float32
    )
    return state, state_mask


class OnlineV2ProprioHistory:
    """Strictly causal 15D proprioception tracker matching ``build_v2_causal_state``."""

    def __init__(
        self,
        *,
        task_intent: str,
        max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
        has_dest: bool | None = None,
    ) -> None:
        self.task_intent = canonicalize_task_mode(task_intent)
        self.max_gripper_width_m = float(max_gripper_width_m)
        self._upright_lock = 1.0 if self.task_intent in _UPRIGHT_INTENTS else 0.0
        self._default_has_dest = (
            (self.task_intent in _DEST_INTENTS) if has_dest is None else bool(has_dest)
        )
        self._is_push = self.task_intent in _PUSH_INTENTS
        self._grip_hist: list[float] = []
        self._grip_valid_hist: list[bool] = []
        self._ee_pos_hist: list[np.ndarray] = []
        self.last_grip_cmd: float | None = None
        self._step_count: int = 0

    def record_grip_cmd(self, grip_cmd: float) -> None:
        """Record the previous executed step's gripper closedness command."""
        val = float(grip_cmd)
        if math.isfinite(val):
            self.last_grip_cmd = float(np.clip(val, 0.0, 1.0))
        else:
            self.last_grip_cmd = float("nan")

    def _push_obs(self, ee_pos_base: np.ndarray, grip_width_m: float) -> None:
        grip_valid = bool(
            math.isfinite(float(grip_width_m)) and self.max_gripper_width_m > 0.0
        )
        w_norm = (
            float(np.clip(float(grip_width_m) / self.max_gripper_width_m, 0.0, 1.0))
            if grip_valid
            else 0.0
        )
        ee_p = np.asarray(ee_pos_base, dtype=np.float64).reshape(3)

        if self._step_count == 0:
            self._grip_hist = [w_norm, w_norm, w_norm]
            self._grip_valid_hist = [grip_valid, grip_valid, grip_valid]
            self._ee_pos_hist = [ee_p.copy(), ee_p.copy(), ee_p.copy()]
            if self.last_grip_cmd is None and grip_valid:
                self.last_grip_cmd = float(np.clip(1.0 - w_norm, 0.0, 1.0))
        else:
            self._grip_hist = [self._grip_hist[1], self._grip_hist[2], w_norm]
            self._grip_valid_hist = [
                self._grip_valid_hist[1],
                self._grip_valid_hist[2],
                grip_valid,
            ]
            self._ee_pos_hist = [
                self._ee_pos_hist[1],
                self._ee_pos_hist[2],
                ee_p.copy(),
            ]
        self._step_count += 1

    def observe_intermediate_step(
        self,
        ee_pos_base: np.ndarray,
        grip_width_m: float,
        grip_cmd: float | None = None,
    ) -> None:
        """Advance rolling 15 Hz proprioception history for an intermediate chunk step."""
        self._push_obs(ee_pos_base, grip_width_m)
        if grip_cmd is not None:
            self.record_grip_cmd(grip_cmd)

    def update(
        self,
        ee_rot_d18_base: np.ndarray,
        ee_pos_base: np.ndarray,
        grip_width_m: float,
        *,
        has_dest: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update rolling history with current ``<= t`` obs and return ``(state[15], mask[15])``."""
        self._push_obs(ee_pos_base, grip_width_m)

        state = np.zeros((V2_STATE_DIM,), dtype=np.float32)
        state_mask = np.zeros((V2_STATE_DIM,), dtype=np.float32)

        rot_ee = np.asarray(ee_rot_d18_base, dtype=np.float64).reshape(3, 3)
        state[0:3] = (-rot_ee[2, :]).astype(np.float32)
        state_mask[0:3] = 1.0

        for i in range(3):
            if self._grip_valid_hist[i]:
                state[3 + i] = np.float32(self._grip_hist[i])
                state_mask[3 + i] = 1.0

        if self.last_grip_cmd is not None and math.isfinite(self.last_grip_cmd):
            state[6] = np.float32(np.clip(self.last_grip_cmd, 0.0, 1.0))
            state_mask[6] = 1.0

        p_cur = self._ee_pos_hist[2]
        p_prev = self._ee_pos_hist[0]
        if np.isfinite(p_cur).all() and np.isfinite(p_prev).all():
            ee_delta = np.clip(rot_ee.T @ (p_cur - p_prev), -0.15, 0.15)
            state[7:10] = ee_delta.astype(np.float32)
            state_mask[7:10] = 1.0
            state[11] = np.float32(np.linalg.norm(ee_delta))
            state_mask[11] = 1.0

        if self._grip_valid_hist[2] and self._grip_valid_hist[1]:
            state[10] = np.float32(self._grip_hist[2] - self._grip_hist[1])
            state_mask[10] = 1.0

        dest_flag = self._default_has_dest if has_dest is None else bool(has_dest)
        state[12] = np.float32(self._upright_lock)
        state[13] = np.float32(1.0 if dest_flag else 0.0)
        state[14] = np.float32(1.0 if self._is_push else 0.0)
        state_mask[12:15] = 1.0
        return state, state_mask


class GeoActionRunner:
    """Loader and multi-sample BF16 Flow-Matching runner for Stage C ``GeoActionPolicy``."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: str | torch.device | None = None,
        precision: Literal["bf16", "fp32"] = "bf16",
    ) -> None:
        self.ckpt_path = Path(ckpt_path).expanduser().resolve()
        self.device = (
            device if isinstance(device, torch.device) else _resolve_device(device)
        )
        self.precision = precision
        self.use_amp = self.device.type == "cuda" and precision == "bf16"
        self.global_step = _parse_ckpt_step(self.ckpt_path)

        # GeoActionPolicy.from_checkpoint loads actor/model_state_dict/full_weights.pt
        # (which train_geo_action.py already populates with EMA weights when ema_decay > 0).
        self.model = GeoActionPolicy.from_checkpoint(self.ckpt_path, device=self.device)
        # Prefer explicit ema_weights.pt if saved alongside full_weights.pt.
        for ema_cand in (
            self.ckpt_path / "actor/model_state_dict/ema_weights.pt",
            self.ckpt_path / "model_state_dict/ema_weights.pt",
            self.ckpt_path / "ema_weights.pt",
        ):
            if ema_cand.is_file():
                raw_ema = torch.load(ema_cand, map_location="cpu", weights_only=True)
                cleaned = {_strip_key(k): v for k, v in raw_ema.items()}
                self.model.load_state_dict(cleaned, strict=True)
                self.model.to(self.device)
                break
        self.model.eval()
        self.config = self.model.config
        self.num_rays = int(getattr(self.model.config, "num_rays", 0))
        self.state_dim = int(getattr(self.model.config, "state_dim", 5))

    @torch.no_grad()
    def predict_action_with_uncertainty(
        self,
        points: np.ndarray,
        valid_mask: np.ndarray,
        occ_grid: np.ndarray,
        state: np.ndarray,
        *,
        state_mask: np.ndarray | None = None,
        ray_tokens: np.ndarray | None = None,
        ray_valid: np.ndarray | None = None,
        num_samples: int = 4,
        ode_steps: int = 10,
        exec_horizon: int = 4,
        seed: int | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Encode 3D scene once, draw ``K`` Flow-Matching chunks, return ``(chunk0, pos_var, ms)``."""
        k = max(1, int(num_samples))
        pts_t = (
            torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        val_t = (
            torch.from_numpy(np.ascontiguousarray(valid_mask, dtype=bool))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        occ_t = (
            torch.from_numpy(np.ascontiguousarray(occ_grid, dtype=np.uint8))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        st_t = (
            torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )
        sm_t = (
            torch.from_numpy(np.ascontiguousarray(state_mask, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
            if state_mask is not None
            else None
        )
        rt_t = (
            torch.from_numpy(np.ascontiguousarray(ray_tokens, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
            if (self.num_rays > 0 and ray_tokens is not None)
            else None
        )
        rv_t = (
            torch.from_numpy(np.ascontiguousarray(ray_valid, dtype=bool))
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
            if (self.num_rays > 0 and ray_valid is not None)
            else None
        )

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed) & 0x7FFFFFFF)
        noise = torch.randn(
            (k, self.config.action_horizon, self.config.action_dim),
            generator=gen,
            dtype=torch.float32,
        ).to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            if self.num_rays > 0:
                mem, mem_valid = self.model.encode_scene(
                    pts_t, val_t, occ_t, ray_tokens=rt_t, ray_valid=rv_t
                )
            else:
                mem, mem_valid = self.model.encode_scene(pts_t, val_t, occ_t)
            mem_k = mem.expand(k, -1, -1)
            valid_k = mem_valid.expand(k, -1)
            st_k = st_t.expand(k, -1)
            sm_k = sm_t.expand(k, -1) if sm_t is not None else None

            x = noise.clone()
            dt = 1.0 / float(max(1, int(ode_steps)))
            for step in range(max(1, int(ode_steps))):
                t_vec = torch.full(
                    (k,), step * dt, device=self.device, dtype=torch.float32
                )
                v = self.model.decode_velocity(
                    x, t_vec, mem_k, st_k, state_mask=sm_k, mem_valid=valid_k
                ).float()
                x = x + dt * v
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        chunks_np = x.float().cpu().numpy()  # [K, H, 10]
        h_eff = max(1, min(int(exec_horizon), int(chunks_np.shape[1])))
        if k > 1:
            pos_var = float(np.var(chunks_np[:, :h_eff, 0:3], axis=0, ddof=0).mean())
        else:
            pos_var = 0.0
        return chunks_np[0], pos_var, float(latency_ms)


# ---------------------------------------------------------------------------
# Shared Multi-View Oracle / GeoExpert Observation Helpers
# ---------------------------------------------------------------------------


@dataclass
class MultiModalFrame:
    """Single calibrated camera view holding RGB, optional depth, and masks in robot-base frame."""

    rgb: np.ndarray  # [H, W, 3] uint8
    depth_m: np.ndarray | None  # [H, W] float64 (None when depth not captured)
    target_mask: np.ndarray  # [H, W] bool (oracle mask)
    dest_mask: np.ndarray  # [H, W] bool (oracle dest mask)
    robot_mask: np.ndarray  # [H, W] bool
    intrinsics: tuple[float, float, float, float]
    cam2base_cv: np.ndarray  # [4, 4] float64


def _camera_jitter_transform(
    *,
    rot_deg: float,
    trans_cm: float,
    seed: int,
    key: str,
) -> np.ndarray:
    """Return deterministic 4x4 left-multiplicative SE(3) calibration error for one camera."""
    eye = np.eye(4, dtype=np.float32)[None, :, :]
    return apply_deterministic_extrinsic_jitter(
        eye,
        rot_deg=rot_deg,
        trans_cm=trans_cm,
        seed=seed,
        key=key,
    )[0].astype(np.float64)


def _frames_to_arrays(
    frames: list[MultiModalFrame],
    t_ee_base: np.ndarray,
    *,
    jitter_deg: float,
    jitter_cm: float,
    seed: int,
    jitter_key: str,
    camera_keys: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ``MultiModalFrame`` list into calibrated arrays with shared per-camera jitter."""
    rgb = np.stack([f.rgb for f in frames], axis=0)
    intr = np.asarray([f.intrinsics for f in frames], dtype=np.float32)
    t_ee = np.asarray(t_ee_base, dtype=np.float64)
    ee2cam_raw = np.stack(
        [se3_inv(f.cam2base_cv) @ t_ee for f in frames], axis=0
    ).astype(np.float64)

    if jitter_deg == 0.0 and jitter_cm == 0.0:
        ee2cam = ee2cam_raw.astype(np.float32)
    else:
        keys = (
            camera_keys
            if camera_keys is not None
            else tuple(f"v{i}" for i in range(len(frames)))
        )
        if len(keys) != len(frames):
            raise ValueError(
                f"camera_keys length ({len(keys)}) != frames length ({len(frames)})"
            )
        delta_by_cam: dict[str, np.ndarray] = {}
        ee2cam_out = np.empty_like(ee2cam_raw)
        for idx, cam_k in enumerate(keys):
            if cam_k not in delta_by_cam:
                delta_by_cam[cam_k] = _camera_jitter_transform(
                    rot_deg=jitter_deg,
                    trans_cm=jitter_cm,
                    seed=seed,
                    key=f"{jitter_key}:{cam_k}",
                )
            d_se3 = delta_by_cam[cam_k]
            ee2cam_out[idx] = ee2cam_raw[idx].copy()
            ee2cam_out[idx, :3, :3] = d_se3[:3, :3] @ ee2cam_raw[idx, :3, :3]
            ee2cam_out[idx, :3, 3] = ee2cam_raw[idx, :3, 3] + d_se3[:3, 3]
        ee2cam = ee2cam_out.astype(np.float32)

    t_masks = np.stack([f.target_mask for f in frames], axis=0)
    d_masks = np.stack([f.dest_mask for f in frames], axis=0)
    r_masks = np.stack([f.robot_mask for f in frames], axis=0)
    return rgb, intr, ee2cam, t_masks, d_masks, r_masks


def _compute_hover_pose_any_view(
    ext_cal: d2cl.CalibratedRgbFrame,
    wri_cal: d2cl.CalibratedRgbFrame | None,
    *,
    cur_ee_rot_base: np.ndarray,
    z_nom_base: float = 0.06,
    hover_clearance_m: float = 0.21,
    min_hover_z_base: float = 0.26,
    max_hover_z_base: float = 0.47,
    lateral_pre_offset_y_m: float = -0.03,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Compute hover pose from external+wrist masks, or wrist-only mask if external mask is empty."""
    if np.any(ext_cal.target_mask):
        return d2cl.compute_hover_pose_from_masks(
            ext_cal,
            wri_cal,
            cur_ee_rot_base=cur_ee_rot_base,
            z_nom_base=z_nom_base,
            hover_clearance_m=hover_clearance_m,
            min_hover_z_base=min_hover_z_base,
            max_hover_z_base=max_hover_z_base,
            lateral_pre_offset_y_m=lateral_pre_offset_y_m,
        )
    if wri_cal is not None and np.any(wri_cal.target_mask):
        res = d2cl.compute_hover_pose_from_masks(
            wri_cal,
            None,
            cur_ee_rot_base=cur_ee_rot_base,
            z_nom_base=z_nom_base,
            hover_clearance_m=hover_clearance_m,
            min_hover_z_base=min_hover_z_base,
            max_hover_z_base=max_hover_z_base,
            lateral_pre_offset_y_m=lateral_pre_offset_y_m,
        )
        if res is not None:
            res[2]["hover_source"] = "wrist_ray_plane"
        return res
    return None


def _build_oracle_firewall_from_frames(
    frames: list[MultiModalFrame],
    *,
    ee2cam: np.ndarray,
    intrinsics: np.ndarray,
    active_masks: np.ndarray,
    dest_masks: np.ndarray | None,
    grid: VoxelGrid,
    max_points: int,
    codebook: np.ndarray,
    masked_view_indices: tuple[int, ...] | None = None,
    clip_to_grid: bool = False,
) -> GeoFirewallOutput:
    """Build exact visible-only EE-local ``(G, S)`` from simulator depth matching shard builder."""
    t0 = time.perf_counter()
    depths = np.stack(
        [
            np.where(f.robot_mask, np.nan, f.depth_m)
            if f.depth_m is not None
            else np.full(f.rgb.shape[:2], np.nan, dtype=np.float64)
            for f in frames
        ],
        axis=0,
    )
    segs = np.zeros(depths.shape, dtype=np.uint8)
    if dest_masks is not None:
        segs[dest_masks] = SEG_DEST
    segs[active_masks] = SEG_TARGET

    occ_grid, points, valid_mask = build_visible_occ_and_points(
        depths,
        segs,
        intrinsics.astype(np.float64),
        ee2cam.astype(np.float64),
        grid,
        max_points=int(max_points),
        clip_to_grid=bool(clip_to_grid),
        normal_codebook=codebook,
    )
    # Prevent unmasked views (all-False target mask) from outvoting VLM-masked views.
    if masked_view_indices is not None and 0 < len(masked_view_indices) < len(frames):
        sel = list(masked_view_indices)
        _, points, valid_mask = build_visible_occ_and_points(
            depths[sel],
            segs[sel],
            intrinsics[sel].astype(np.float64),
            ee2cam[sel].astype(np.float64),
            grid,
            max_points=int(max_points),
            clip_to_grid=bool(clip_to_grid),
            normal_codebook=codebook,
        )
    elif masked_view_indices is not None and len(masked_view_indices) == 0:
        points[:, 7] = 0.0

    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_act = int(np.sum(valid_mask & (points[:, 7] > 0.5)))
    sem_dummy = np.zeros_like(occ_grid)
    return GeoFirewallOutput(
        occ_grid=occ_grid,
        semantic_label=sem_dummy,
        points=points,
        valid_mask=valid_mask,
        grid=grid,
        latency_ms=float(dt_ms),
        n_active_surfels=n_act,
        n_dest_surfels=int(np.sum(dest_masks)) if dest_masks is not None else 0,
    )


def _estimate_target_and_goal_base(
    firewall: GeoFirewallOutput,
    *,
    t_ee_base: np.ndarray,
    fallback_target_base: np.ndarray | None,
    init_target_z_base: float | None,
    dest_pos_base: np.ndarray | None,
    pick_lift_goal_m: float = DEFAULT_PICK_LIFT_GOAL_M,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate current target center and causal task goal in robot-base frame."""
    act = firewall.valid_mask & (firewall.points[:, 7] > 0.5)
    if np.any(act):
        pts_ee = firewall.points[act, 0:3].astype(np.float64)
        pts_b = t_ee_base[:3, 3][None, :] + pts_ee @ t_ee_base[:3, :3].T
        tgt_b: np.ndarray | None = np.median(pts_b, axis=0)
    elif fallback_target_base is not None:
        tgt_b = np.asarray(fallback_target_base, dtype=np.float64).copy()
    else:
        tgt_b = None

    if tgt_b is None:
        return None, None

    if dest_pos_base is not None and bool(np.isfinite(dest_pos_base).all()):
        goal_b = np.asarray(dest_pos_base, dtype=np.float64).copy()
    else:
        z0 = (
            float(init_target_z_base)
            if init_target_z_base is not None
            else float(tgt_b[2])
        )
        goal_b = tgt_b.copy()
        goal_b[2] = z0 + float(pick_lift_goal_m)
    return tgt_b, goal_b


# ---------------------------------------------------------------------------
# Eval Configuration Bundle
# ---------------------------------------------------------------------------


VlmAblationMode = Literal[
    "none",
    "oracle_tight_box",
    "oracle_source_live_dest",
    "live_source_oracle_dest",
]


def _masks_to_tight_boxes(
    masks: np.ndarray, robot_masks: np.ndarray | None = None
) -> np.ndarray:
    """Convert per-view binary masks into exact tight axis-aligned 2D bbox masks."""
    src = np.asarray(masks, dtype=bool)
    out = np.zeros_like(src, dtype=bool)
    rm = np.asarray(robot_masks, dtype=bool) if robot_masks is not None else None
    for v in range(int(src.shape[0])):
        ys, xs = np.nonzero(src[v])
        if ys.size == 0:
            continue
        out[v, int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] = (
            True
        )
        if rm is not None and v < rm.shape[0]:
            out[v] &= ~rm[v]
    return out


@dataclass
class ThreeModuleEvalConfig:
    """Complete configuration for a 3-Module closed-loop evaluation run."""

    env: EnvName
    suite: str
    task_suite: str
    camera_view: Literal["native", "d18_aligned"] = "native"
    robot_uid: str | None = None
    panel_path: Path | None = None
    limit: int = 20
    seed: int = 42
    target_dz_cm: float = 0.0
    extrinsic_jitter_deg: float = 0.0
    extrinsic_jitter_cm: float = 0.0
    geo_source: GeoSource = "oracle"
    geo_expert_ckpt: Path | None = None
    dinov2_model_path: str | None = None
    spatial_memory: SpatialMemoryMode = "off"
    vlm_source: VlmSource = "oracle_mask"
    vlm_ablation: VlmAblationMode = "none"
    vlm_url: str | None = None
    vlm_model: str = "qwen3.5"
    vlm_protocol: VlmProtocol = "wrist_abstain_ext"
    vlm_trigger: VlmTriggerMode = "event_uncertainty"
    vlm_refresh_every: int = 4
    vlm_var_thresh: float = 0.0004
    vlm_subgoal_thresh_m: float = 0.02
    vlm_timeout_s: float = 30.0
    uncertainty_samples: int = 4
    action_source: ActionSource = "contact_planner"
    geo_action_ckpt: Path | None = None
    exec_horizon: int = 4
    ode_steps: int = 10
    max_points: int = 2048
    voxel_size_m: float = 0.005
    lateral_shift_m: float = 0.06
    max_steps: int = 0
    coarse_hover_on_empty: bool = False
    precision: Literal["bf16", "fp32"] = "bf16"
    device: str | None = None

    def __post_init__(self) -> None:
        if self.vlm_ablation == "none":
            return
        if self.env in ("robolab", "robodojo"):
            raise ValueError(
                f"vlm_ablation={self.vlm_ablation!r} is unsupported on zero-oracle env={self.env!r}"
            )
        if self.action_source != "geo_action":
            raise ValueError(
                f"vlm_ablation={self.vlm_ablation!r} requires action_source='geo_action', "
                f"got {self.action_source!r}"
            )
        if self.vlm_ablation == "oracle_tight_box":
            if self.vlm_source != "oracle_mask":
                raise ValueError(
                    "vlm_ablation='oracle_tight_box' requires vlm_source='oracle_mask'"
                )
        elif self.vlm_ablation in (
            "oracle_source_live_dest",
            "live_source_oracle_dest",
        ):
            if self.vlm_source != "vllm":
                raise ValueError(
                    f"vlm_ablation={self.vlm_ablation!r} requires vlm_source='vllm'"
                )


@dataclass
class ThreeModuleBundle:
    """Instantiated reusable modules shared across episodes in a run."""

    cfg: ThreeModuleEvalConfig
    vlm: VlmGrounder
    geo_expert: GeoExpertRunner | None
    geo_action: GeoActionRunner | None
    grid: VoxelGrid
    codebook: np.ndarray


def build_module_bundle(cfg: ThreeModuleEvalConfig) -> ThreeModuleBundle:
    """Instantiate VLM grounder, optional Stage B ``GeoExpert``, and optional Stage C ``GeoActionPolicy``."""
    vlm = VlmGrounder(
        source=cfg.vlm_source,
        vlm_url=cfg.vlm_url,
        vlm_model=cfg.vlm_model,
        protocol=cfg.vlm_protocol,
        timeout_s=cfg.vlm_timeout_s,
    )
    geo_expert: GeoExpertRunner | None = None
    if cfg.geo_source == "geo_expert":
        if cfg.geo_expert_ckpt is None:
            raise ValueError(
                "--geo-expert-ckpt is required when --geo-source geo_expert"
            )
        geo_expert = GeoExpertRunner(
            cfg.geo_expert_ckpt,
            device=cfg.device,
            precision=cfg.precision,
            dinov2_model_path=cfg.dinov2_model_path,
        )
    geo_action: GeoActionRunner | None = None
    if cfg.action_source == "geo_action":
        if cfg.geo_action_ckpt is None:
            raise ValueError(
                "--geo-action-ckpt is required when --action-source geo_action"
            )
        geo_action = GeoActionRunner(
            cfg.geo_action_ckpt,
            device=cfg.device,
            precision=cfg.precision,
        )
    grid = geo_expert.grid if geo_expert is not None else VoxelGrid.fine_grasp()
    codebook = get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)
    return ThreeModuleBundle(
        cfg=cfg,
        vlm=vlm,
        geo_expert=geo_expert,
        geo_action=geo_action,
        grid=grid,
        codebook=codebook,
    )


# ---------------------------------------------------------------------------
# Contact-Planner Acquisition & Planning (Oracle or GeoExpert + OracleMask/VLM)
# ---------------------------------------------------------------------------


def _acquire_and_plan_contact(
    *,
    bundle: ThreeModuleBundle,
    trigger: VlmTriggerController,
    prompt: str,
    case_id: str,
    capture_ext_fn: Any,
    capture_wrist_fn: Any,
    move_ee_base_fn: Any,
    get_ee_pose_base_fn: Any,
    geom: sop.GripperGeometry,
    latencies: dict[str, list[float]],
) -> tuple[sop.PlanOutcome, dict[str, Any]]:
    """Run Module 1 + Module 2 -> 5 mm local contact-pair planner."""
    cfg = bundle.cfg
    diag: dict[str, Any] = {
        "geo_source": cfg.geo_source,
        "vlm_source": cfg.vlm_source,
        "used_wrist_reobs": False,
    }

    if cfg.geo_source == "oracle":
        ext0: MultiModalFrame = capture_ext_fn(need_depth=True)
        wri0: MultiModalFrame = capture_wrist_fn(need_depth=True)
        p0_b, r0_b = get_ee_pose_base_fn()

        rgb0 = np.stack((ext0.rgb, wri0.rgb), axis=0)
        om0 = np.stack((ext0.target_mask, wri0.target_mask), axis=0)
        rm0 = np.stack((ext0.robot_mask, wri0.robot_mask), axis=0)
        vlm_res0 = bundle.vlm.query(rgb0, prompt, oracle_masks=om0, robot_masks=rm0)
        if cfg.vlm_source == "vllm":
            trigger.record_query("initial", vlm_res0)
            latencies["vlm_ms"].append(vlm_res0.latency_ms)

        # Build CameraObservation list with consistent per-camera extrinsic jitter.
        t_ee0 = _make_se3(r0_b, p0_b)
        _, _, ee2cam_j, _, _, _ = _frames_to_arrays(
            [ext0, wri0],
            t_ee0,
            jitter_deg=cfg.extrinsic_jitter_deg,
            jitter_cm=cfg.extrinsic_jitter_cm,
            seed=cfg.seed,
            jitter_key=f"{case_id}:ep",
            camera_keys=("ext", "wrist"),
        )

        def _make_cam_obs(
            frame: MultiModalFrame,
            tmask: np.ndarray,
            ec_mat: np.ndarray,
        ) -> sop.CameraObservation:
            c2b = t_ee0 @ se3_inv(ec_mat.astype(np.float64))
            assert frame.depth_m is not None
            return sop.CameraObservation(
                depth_m=frame.depth_m,
                target_mask=tmask,
                ignore_mask=frame.robot_mask,
                intrinsics=frame.intrinsics,
                cam2base_cv=c2b,
            )

        all_views_t0 = [
            _make_cam_obs(ext0, vlm_res0.active_masks[0], ee2cam_j[0]),
            _make_cam_obs(wri0, vlm_res0.active_masks[1], ee2cam_j[1]),
        ]
        # Under VLM masking, keep only views that received a mask so unmasked views
        # never misclassify the target object as an obstacle surface.
        views_t0 = (
            [all_views_t0[i] for i in vlm_res0.masked_view_indices]
            if cfg.vlm_source == "vllm" and vlm_res0.masked_view_indices
            else all_views_t0
        )
        t_geo0 = time.perf_counter()

        def _reobs_wrist(
            hover_p_b: np.ndarray, hover_r_b: np.ndarray
        ) -> sop.CameraObservation | None:
            if cfg.vlm_source == "vllm":
                should_re, re_reason = trigger.should_query(
                    step_idx=1,
                    n_active_surfels=0
                    if int(vlm_res0.active_masks.sum()) == 0
                    else None,
                    last_abstained=True,
                )
                if not should_re:
                    return None
            else:
                re_reason = None
            move_ee_base_fn(hover_p_b, hover_r_b, 0.0, 55, 0.020)
            w_re: MultiModalFrame = capture_wrist_fn(need_depth=True)
            e_re: MultiModalFrame = capture_ext_fn(need_depth=False)
            rgb_re = np.stack((e_re.rgb, w_re.rgb), axis=0)
            om_re = np.stack((e_re.target_mask, w_re.target_mask), axis=0)
            rm_re = np.stack((e_re.robot_mask, w_re.robot_mask), axis=0)
            vlm_re = bundle.vlm.query(
                rgb_re, prompt, oracle_masks=om_re, robot_masks=rm_re
            )
            if cfg.vlm_source == "vllm":
                trigger.record_query(re_reason or "abstain", vlm_re)
                latencies["vlm_ms"].append(vlm_re.latency_ms)
                if 1 not in vlm_re.masked_view_indices:
                    return None
            p_now, r_now = get_ee_pose_base_fn()
            t_ee_re = _make_se3(r_now, p_now)
            _, _, ec_re, _, _, _ = _frames_to_arrays(
                [w_re],
                t_ee_re,
                jitter_deg=cfg.extrinsic_jitter_deg,
                jitter_cm=cfg.extrinsic_jitter_cm,
                seed=cfg.seed,
                jitter_key=f"{case_id}:ep",
                camera_keys=("wrist",),
            )
            c2b_re = t_ee_re @ se3_inv(ec_re[0].astype(np.float64))
            assert w_re.depth_m is not None
            return sop.CameraObservation(
                depth_m=w_re.depth_m,
                target_mask=vlm_re.active_masks[1],
                ignore_mask=w_re.robot_mask,
                intrinsics=w_re.intrinsics,
                cam2base_cv=c2b_re,
            )

        outcome, p_diag = sop._plan_with_optional_wrist_reobs(
            views_t0,
            voxel_size_m=cfg.voxel_size_m,
            cur_ee_rot_base=r0_b,
            geom=geom,
            move_and_capture_wrist_fn=_reobs_wrist,
        )
        latencies["geo_ms"].append((time.perf_counter() - t_geo0) * 1000.0)
        diag.update(p_diag)
        return outcome, diag

    # Stage B GeoExpert path: active 3-view RGB capture [ext, wrist_0, wrist_1] (zero GT depth).
    assert bundle.geo_expert is not None
    ext_t0: MultiModalFrame = capture_ext_fn(need_depth=False)
    wri_t0: MultiModalFrame = capture_wrist_fn(need_depth=False)
    p0_b, r0_b = get_ee_pose_base_fn()

    rgb_t0 = np.stack((ext_t0.rgb, wri_t0.rgb), axis=0)
    om_t0 = np.stack((ext_t0.target_mask, wri_t0.target_mask), axis=0)
    rm_t0 = np.stack((ext_t0.robot_mask, wri_t0.robot_mask), axis=0)
    vlm_t0 = bundle.vlm.query(rgb_t0, prompt, oracle_masks=om_t0, robot_masks=rm_t0)
    if cfg.vlm_source == "vllm":
        trigger.record_query("initial", vlm_t0)
        latencies["vlm_ms"].append(vlm_t0.latency_ms)

    # Apply the exact same episode-consistent per-camera extrinsic jitter to hover estimation.
    t_ee_t0 = _make_se3(r0_b, p0_b)
    _, _, ec_t0_j, _, _, _ = _frames_to_arrays(
        [ext_t0, wri_t0],
        t_ee_t0,
        jitter_deg=cfg.extrinsic_jitter_deg,
        jitter_cm=cfg.extrinsic_jitter_cm,
        seed=cfg.seed,
        jitter_key=f"{case_id}:ep",
        camera_keys=("ext", "wrist"),
    )
    ext_cal = d2cl.CalibratedRgbFrame(
        rgb=ext_t0.rgb,
        target_mask=vlm_t0.active_masks[0],
        robot_mask=ext_t0.robot_mask,
        intrinsics=ext_t0.intrinsics,
        cam2base_cv=t_ee_t0 @ se3_inv(ec_t0_j[0].astype(np.float64)),
    )
    wri_cal = d2cl.CalibratedRgbFrame(
        rgb=wri_t0.rgb,
        target_mask=vlm_t0.active_masks[1],
        robot_mask=wri_t0.robot_mask,
        intrinsics=wri_t0.intrinsics,
        cam2base_cv=t_ee_t0 @ se3_inv(ec_t0_j[1].astype(np.float64)),
    )
    hover_res = _compute_hover_pose_any_view(
        ext_cal,
        wri_cal,
        cur_ee_rot_base=r0_b,
        z_nom_base=0.06,
        lateral_pre_offset_y_m=-0.5 * cfg.lateral_shift_m,
    )
    if hover_res is None:
        empty = sop.PlanOutcome(
            best=None,
            abstain_reason="abstain_no_feasible_contact:no_target_mask",
            n_target_surfels=0,
            n_obs_surfels=0,
            n_antipodal_raw=0,
            n_thin_rim_raw=0,
            n_collision_rejected=0,
            n_feasible=0,
        )
        return empty, diag

    hover0_p, hover0_r, h_info = hover_res
    diag.update(h_info)
    diag["used_high_z_fallback"] = False
    move_ee_base_fn(hover0_p, hover0_r, 0.0, 55, 0.018)
    ext_f: MultiModalFrame = capture_ext_fn(need_depth=False)
    w0_f: MultiModalFrame = capture_wrist_fn(need_depth=False)
    if cfg.vlm_source == "oracle_mask" and int(w0_f.target_mask.sum()) < 30:
        # Elevated-target fallback along the same calibrated ray (zero GT depth).
        alt_res = _compute_hover_pose_any_view(
            ext_cal,
            None,
            cur_ee_rot_base=r0_b,
            z_nom_base=0.20,
            hover_clearance_m=0.25,
            min_hover_z_base=0.43,
            max_hover_z_base=0.48,
            lateral_pre_offset_y_m=-0.5 * cfg.lateral_shift_m,
        )
        if alt_res is not None:
            diag["used_high_z_fallback"] = True
            hover0_p, hover0_r, alt_info = alt_res
            diag.update(alt_info)
            move_ee_base_fn(hover0_p, hover0_r, 0.0, 45, 0.018)
            ext_f = capture_ext_fn(need_depth=False)
            w0_f = capture_wrist_fn(need_depth=False)
    p_w0_b, r_w0_b = get_ee_pose_base_fn()

    # Lateral parallax move for wrist_1 (default 6 cm).
    shift_sign = -1.0 if p_w0_b[1] > 0.25 else 1.0
    hover1_p = p_w0_b + np.array([0.0, shift_sign * cfg.lateral_shift_m, 0.0])
    move_ee_base_fn(hover1_p, hover0_r, 0.0, 40, 0.004)
    w1_f: MultiModalFrame = capture_wrist_fn(need_depth=False)
    p_w1_b, _ = get_ee_pose_base_fn()
    diag["used_wrist_reobs"] = True
    diag["wrist_baseline_cm"] = round(
        float(np.linalg.norm(w1_f.cam2base_cv[:3, 3] - w0_f.cam2base_cv[:3, 3]))
        * 100.0,
        2,
    )

    frames3 = [ext_f, w0_f, w1_f]
    ee_anchor_p = 0.5 * (p_w0_b + p_w1_b)
    ee_anchor_r = r_w0_b
    t_ee_anchor = _make_se3(ee_anchor_r, ee_anchor_p)

    rgb3, intr3, ee2cam3, om3, dm3, rm3 = _frames_to_arrays(
        frames3,
        t_ee_anchor,
        jitter_deg=cfg.extrinsic_jitter_deg,
        jitter_cm=cfg.extrinsic_jitter_cm,
        seed=cfg.seed,
        jitter_key=f"{case_id}:ep",
        camera_keys=("ext", "wrist", "wrist"),
    )

    # Strictly honor VlmTriggerController and NEVER reuse a stale t=0 wrist mask after EE motion.
    if cfg.vlm_source == "vllm":
        has_static_ext_mask = 0 in vlm_t0.masked_view_indices and bool(
            np.any(vlm_t0.active_masks[0])
        )
        should_q, reason = trigger.should_query(
            step_idx=1,
            n_active_surfels=None if has_static_ext_mask else 0,
            last_abstained=vlm_t0.abstained,
        )
        if should_q:
            vlm_3 = bundle.vlm.query(
                rgb3, prompt, oracle_masks=om3, robot_masks=rm3, wrist_view_idx=1
            )
            trigger.record_query(reason or "zero_active_surfels", vlm_3)
            latencies["vlm_ms"].append(vlm_3.latency_ms)
            active_masks = vlm_3.active_masks
            masked_views = vlm_3.masked_view_indices
        elif has_static_ext_mask:
            active_masks = np.zeros_like(om3)
            active_masks[0] = vlm_t0.active_masks[0]
            masked_views = (0,)
        else:
            active_masks = np.zeros_like(om3)
            masked_views = ()
        dest_masks_3: np.ndarray | None = None
    else:
        active_masks = om3
        masked_views = (0, 1, 2)
        dest_masks_3 = dm3 if np.any(dm3) else None

    fw = bundle.geo_expert.predict_firewall(
        rgb3,
        intr3,
        ee2cam3,
        active_masks,
        dest_masks=dest_masks_3,
        masked_view_indices=masked_views,
        num_surfels=cfg.max_points,
    )
    latencies["geo_ms"].append(fw.latency_ms)
    diag["geo_latency_ms"] = round(fw.latency_ms, 2)
    diag["firewall_active_surfels"] = fw.n_active_surfels

    # Hard event recovery: 0 active surfels triggers VLM re-query + zero-cost volume re-lift.
    if fw.n_active_surfels == 0 and cfg.vlm_source == "vllm":
        trig_0, reason_0 = trigger.should_query(step_idx=2, n_active_surfels=0)
        if trig_0:
            vlm_rec = bundle.vlm.query(
                rgb3, prompt, oracle_masks=om3, robot_masks=rm3, wrist_view_idx=2
            )
            trigger.record_query(reason_0 or "zero_active_surfels", vlm_rec)
            latencies["vlm_ms"].append(vlm_rec.latency_ms)
            if fw._raw_preds is not None:
                fw = bundle.geo_expert.lift_and_export(
                    fw._raw_preds,
                    intr3,
                    ee2cam3,
                    vlm_rec.active_masks,
                    dest_masks=None,
                    masked_view_indices=vlm_rec.masked_view_indices,
                    num_surfels=cfg.max_points,
                    latency_ms=fw.latency_ms,
                )
                diag["firewall_active_surfels"] = fw.n_active_surfels

    t_act0 = time.perf_counter()
    occ_base, s_tgt = geo_expert_firewall_to_planner_inputs(
        fw, ee_anchor_p, ee_anchor_r, voxel_size_m=cfg.voxel_size_m
    )
    if len(s_tgt.points) > 0:
        diag["pred_target_centroid_base"] = [
            round(float(v), 4) for v in np.median(s_tgt.points, axis=0)
        ]
    outcome = sop.plan_local_contact_grasp(
        occ_base, s_tgt, cur_ee_rot_base=hover0_r, geom=geom
    )
    latencies["action_ms"].append((time.perf_counter() - t_act0) * 1000.0)
    diag["feasible_at_t0"] = outcome.best is not None
    return outcome, diag


# ---------------------------------------------------------------------------
# Generic Stage C GeoAction Closed-Loop Driver
# ---------------------------------------------------------------------------


def _run_geo_action_chunk_loop(
    *,
    bundle: ThreeModuleBundle,
    trigger: VlmTriggerController,
    prompt: str,
    case_id: str,
    task_intent: str,
    max_steps: int,
    max_gripper_width_m: float,
    capture_views_fn: Any,
    get_d18_ee_pose_base_fn: Any,
    get_gripper_width_fn: Any,
    get_fallback_target_base_fn: Any,
    get_dest_pos_base_fn: Any,
    execute_chunk_fn: Any,
    latencies: dict[str, list[float]],
    move_ee_base_fn: Any | None = None,
    get_panda_ee_pose_base_fn: Any | None = None,
    step_obs_buffer: list[tuple[np.ndarray, float, float | None]] | None = None,
) -> dict[str, Any]:
    """Run closed-loop Stage C ``GeoActionPolicy`` with composable Module 1 & Module 2."""
    assert bundle.geo_action is not None
    cfg = bundle.cfg
    use_oracle_gt = cfg.vlm_source == "oracle_mask"
    ablation = cfg.vlm_ablation
    use_oracle_source = use_oracle_gt or ablation == "oracle_source_live_dest"
    use_oracle_dest = use_oracle_gt or ablation == "live_source_oracle_dest"
    need_vlm_dest = (not use_oracle_dest) and (
        canonicalize_task_mode(task_intent) in _DEST_GROUNDING_INTENTS
    )
    geo_state_dim = int(getattr(bundle.geo_action, "state_dim", 5))
    geo_num_rays = int(getattr(bundle.geo_action, "num_rays", 0))
    use_v2_state = geo_state_dim == V2_STATE_DIM
    use_rays = geo_num_rays > 0
    v2_zero_channels = bool(use_v2_state or use_rays)
    mode_tracker = OnlineCausalContactModeTracker(task_intent=task_intent)
    v2_proprio = (
        OnlineV2ProprioHistory(
            task_intent=task_intent,
            max_gripper_width_m=max_gripper_width_m,
        )
        if use_v2_state
        else None
    )

    # Zero GT leakage under vllm: never read simulator target/dest poses; seed strictly from
    # first predicted active surfel cloud.
    init_tgt_z_base: float | None = None
    last_tgt_base: np.ndarray | None = None
    if use_oracle_source:
        init_tgt = np.asarray(get_fallback_target_base_fn(), dtype=np.float64)
        init_tgt_z_base = float(init_tgt[2])
        last_tgt_base = init_tgt.copy()

    cached_vlm: VlmQueryOutcome | None = None
    cached_dest_mask_ext: np.ndarray | None = None
    dest_queried_once = False
    prev_wrist_frame: MultiModalFrame | None = None
    use_spatial_mem = cfg.geo_source == "geo_expert" and cfg.spatial_memory != "off"
    kf_cache: SpatialKeyframeCache | None = (
        SpatialKeyframeCache() if use_spatial_mem else None
    )
    voxel_mem: BaseFrameVoxelMemory | None = (
        BaseFrameVoxelMemory()
        if (use_spatial_mem and cfg.spatial_memory == "base_occ")
        else None
    )
    kf_max_selected = 3 if cfg.spatial_memory == "multi_kf" else 1
    kf_baselines_cm: list[float] = []
    kf_counts: list[int] = []
    last_action_var: float | None = None
    last_goal_delta_norm: float | None = None
    last_n_active: int | None = None
    last_abstained = False
    last_empty_slip = False

    steps_done = 0
    chunks_run = 0
    active_counts: list[int] = []
    valid_ray_counts: list[int] = []
    mode_counts: Counter[int] = Counter()
    hover_attempted = False
    coarse_hover_used = False
    coarse_hover_source: str | None = None
    active_before_hover: int | None = None
    active_after_hover: int | None = None

    while steps_done < max_steps:
        need_depth = cfg.geo_source == "oracle"
        ext_f, wri_f = capture_views_fn(need_depth=need_depth)
        frames: list[MultiModalFrame] = [ext_f, wri_f]
        cam_keys: tuple[str, ...] = ("ext", "wrist")
        if not use_spatial_mem:
            if cfg.geo_source == "geo_expert" and prev_wrist_frame is not None:
                frames.append(prev_wrist_frame)
                cam_keys = ("ext", "wrist", "wrist")
            prev_wrist_frame = wri_f

        ee_p_b, ee_r_d18_b = get_d18_ee_pose_base_fn()
        t_ee_d18 = _make_se3(ee_r_d18_b, ee_p_b)
        rgb_arr, intr_arr, ee2cam_arr, om_arr, dm_arr, rm_arr = _frames_to_arrays(
            frames,
            t_ee_d18,
            jitter_deg=cfg.extrinsic_jitter_deg,
            jitter_cm=cfg.extrinsic_jitter_cm,
            seed=cfg.seed,
            jitter_key=f"{case_id}:ep",
            camera_keys=cam_keys,
        )

        # Module 1: VLM grounding query according to trigger policy & causal ablations.
        vlm_queried_this_step = False
        if use_oracle_source:
            active_masks = (
                _masks_to_tight_boxes(om_arr, rm_arr)
                if ablation == "oracle_tight_box"
                else om_arr
            )
            masked_views = tuple(range(len(frames)))
        else:
            should_q, q_reason = trigger.should_query(
                step_idx=chunks_run,
                n_active_surfels=last_n_active,
                last_abstained=last_abstained,
                empty_grip_slip=last_empty_slip,
                goal_delta_norm_m=last_goal_delta_norm,
                action_var=last_action_var,
            )
            if should_q or cached_vlm is None:
                cached_vlm = bundle.vlm.query(
                    rgb_arr,
                    prompt,
                    oracle_masks=None,
                    robot_masks=rm_arr,
                    wrist_view_idx=1,
                )
                trigger.record_query(q_reason or "initial", cached_vlm)
                latencies["vlm_ms"].append(cached_vlm.latency_ms)
                last_abstained = cached_vlm.abstained
                vlm_queried_this_step = True

            active_masks = np.zeros_like(om_arr)
            if vlm_queried_this_step:
                n_copy = min(active_masks.shape[0], cached_vlm.active_masks.shape[0])
                active_masks[:n_copy] = cached_vlm.active_masks[:n_copy]
                masked_views = tuple(
                    i
                    for i in cached_vlm.masked_view_indices
                    if i < active_masks.shape[0]
                )
            elif 0 in cached_vlm.masked_view_indices and bool(
                np.any(cached_vlm.active_masks[0])
            ):
                # Never project stale 2D wrist masks onto a moved wrist camera; reuse static ext only.
                active_masks[0] = cached_vlm.active_masks[0]
                masked_views = (0,)
            else:
                masked_views = ()

        if use_oracle_dest:
            dm_src = (
                _masks_to_tight_boxes(dm_arr, rm_arr)
                if ablation == "oracle_tight_box"
                else dm_arr
            )
            dest_masks_in: np.ndarray | None = dm_src if np.any(dm_src) else None
            dest_masked_views: tuple[int, ...] | None = (
                tuple(range(len(frames))) if dest_masks_in is not None else None
            )
        else:
            # Ground static external destination once at t=0 for multi-object destination tasks.
            if need_vlm_dest and not dest_queried_once:
                dest_res = bundle.vlm.query_dest(
                    rgb_arr,
                    prompt,
                    robot_masks=rm_arr,
                    wrist_view_idx=1,
                )
                trigger.record_query("dest_initial", dest_res)
                latencies["vlm_ms"].append(dest_res.latency_ms)
                dest_queried_once = True
                if dest_res.valid and bool(np.any(dest_res.active_masks[0])):
                    cached_dest_mask_ext = dest_res.active_masks[0].copy()

            if cached_dest_mask_ext is not None:
                dm_vlm = np.zeros_like(dm_arr, dtype=bool)
                dm_vlm[0] = cached_dest_mask_ext & (~rm_arr[0])
                if bool(np.any(dm_vlm[0])):
                    dest_masks_in = dm_vlm
                    dest_masked_views = (0,)
                else:
                    dest_masks_in = None
                    dest_masked_views = None
            else:
                dest_masks_in = None
                dest_masked_views = None

        # Module 2: Geometry -> discrete EE-local (G, S).
        grip_w_step: float | None = None
        if cfg.geo_source == "oracle":
            fw = _build_oracle_firewall_from_frames(
                frames,
                ee2cam=ee2cam_arr,
                intrinsics=intr_arr,
                active_masks=active_masks,
                dest_masks=dest_masks_in,
                grid=bundle.grid,
                max_points=cfg.max_points,
                codebook=bundle.codebook,
                masked_view_indices=masked_views,
                clip_to_grid=use_rays,
            )
        elif not use_spatial_mem:
            assert bundle.geo_expert is not None
            fw = bundle.geo_expert.predict_firewall(
                rgb_arr,
                intr_arr,
                ee2cam_arr,
                active_masks,
                dest_masks=dest_masks_in,
                masked_view_indices=masked_views,
                dest_masked_view_indices=dest_masked_views,
                num_surfels=cfg.max_points,
            )
        else:
            assert bundle.geo_expert is not None and kf_cache is not None
            grip_w_step = float(get_gripper_width_fn())
            grip_open_frac = (
                float(np.clip(grip_w_step / max_gripper_width_m, 0.0, 1.0))
                if (math.isfinite(grip_w_step) and max_gripper_width_m > 0.0)
                else 1.0
            )
            kf_cache.on_gripper_state(grip_open_frac)
            cur_wrist_c2b = t_ee_d18 @ se3_inv(ee2cam_arr[1].astype(np.float64))
            selected_kfs = kf_cache.select(
                cur_wrist_c2b, chunks_run, max_selected=kf_max_selected
            )
            kf_counts.append(len(selected_kfs))
            if selected_kfs:
                max_base_m = max(
                    transverse_baseline_m(cur_wrist_c2b, kf.cam2base_cv)
                    for kf in selected_kfs
                )
                kf_baselines_cm.append(max_base_m * 100.0)
            else:
                max_base_m = 0.0

            preds, wrist_desc, geo_dt_ms = bundle.geo_expert.forward_volume_with_cache(
                rgb_arr,
                intr_arr,
                ee2cam_arr,
                selected_kfs,
                t_ee_d18,
            )
            kf_cache.maybe_push(
                chunks_run,
                cur_wrist_c2b,
                intr_arr[1],
                (int(rgb_arr.shape[1]), int(rgb_arr.shape[2])),
                wrist_desc,
            )
            if voxel_mem is not None:
                base_qual = (
                    max_base_m / kf_cache.target_baseline_m if max_base_m > 0.0 else 0.3
                )
                preds = voxel_mem.update_and_readout(
                    preds,
                    t_ee_d18,
                    bundle.geo_expert.grid,
                    grip_open_frac=grip_open_frac,
                    baseline_quality=base_qual,
                )
            fw = bundle.geo_expert.lift_and_export(
                preds,
                intr_arr,
                ee2cam_arr,
                active_masks,
                dest_masks=dest_masks_in,
                masked_view_indices=masked_views,
                dest_masked_view_indices=dest_masked_views,
                num_surfels=cfg.max_points,
                latency_ms=geo_dt_ms,
            )
        latencies["geo_ms"].append(fw.latency_ms)

        # Immediate hard-event recovery on 0 active surfels if VLM was skipped this step.
        if (
            fw.n_active_surfels == 0
            and not use_oracle_source
            and cfg.vlm_source == "vllm"
            and not vlm_queried_this_step
        ):
            cached_vlm = bundle.vlm.query(
                rgb_arr,
                prompt,
                oracle_masks=None,
                robot_masks=rm_arr,
                wrist_view_idx=1,
            )
            trigger.record_query("zero_active_surfels", cached_vlm)
            latencies["vlm_ms"].append(cached_vlm.latency_ms)
            last_abstained = cached_vlm.abstained
            vlm_queried_this_step = True
            active_masks = cached_vlm.active_masks
            masked_views = cached_vlm.masked_view_indices
            if cfg.geo_source == "geo_expert" and fw._raw_preds is not None:
                assert bundle.geo_expert is not None
                fw = bundle.geo_expert.lift_and_export(
                    fw._raw_preds,
                    intr_arr,
                    ee2cam_arr,
                    active_masks,
                    dest_masks=dest_masks_in,
                    masked_view_indices=masked_views,
                    dest_masked_view_indices=dest_masked_views,
                    num_surfels=cfg.max_points,
                    latency_ms=fw.latency_ms,
                )
            elif cfg.geo_source == "oracle":
                fw = _build_oracle_firewall_from_frames(
                    frames,
                    ee2cam=ee2cam_arr,
                    intrinsics=intr_arr,
                    active_masks=active_masks,
                    dest_masks=dest_masks_in,
                    grid=bundle.grid,
                    max_points=cfg.max_points,
                    codebook=bundle.codebook,
                    masked_view_indices=masked_views,
                    clip_to_grid=use_rays,
                )

        last_n_active = fw.n_active_surfels
        if coarse_hover_used and active_after_hover is None:
            active_after_hover = fw.n_active_surfels

        # Optional zero-GT geometric coarse approach when target starts outside the 5 mm fine box.
        if (
            cfg.coarse_hover_on_empty
            and cfg.geo_source == "geo_expert"
            and chunks_run == 0
            and not hover_attempted
            and fw.n_active_surfels < 20
            and move_ee_base_fn is not None
            and get_panda_ee_pose_base_fn is not None
        ):
            hover_attempted = True
            active_before_hover = fw.n_active_surfels
            _, r_panda_b = get_panda_ee_pose_base_fn()
            ext_cal = d2cl.CalibratedRgbFrame(
                rgb=ext_f.rgb,
                target_mask=active_masks[0],
                robot_mask=ext_f.robot_mask,
                intrinsics=ext_f.intrinsics,
                cam2base_cv=t_ee_d18 @ se3_inv(ee2cam_arr[0].astype(np.float64)),
            )
            wri_cal = d2cl.CalibratedRgbFrame(
                rgb=wri_f.rgb,
                target_mask=active_masks[1],
                robot_mask=wri_f.robot_mask,
                intrinsics=wri_f.intrinsics,
                cam2base_cv=t_ee_d18 @ se3_inv(ee2cam_arr[1].astype(np.float64)),
            )
            hover_res = _compute_hover_pose_any_view(
                ext_cal,
                wri_cal,
                cur_ee_rot_base=r_panda_b,
                z_nom_base=0.06,
                lateral_pre_offset_y_m=0.0,
            )
            if hover_res is not None:
                hover_p, hover_r, h_info = hover_res
                coarse_hover_used = True
                coarse_hover_source = str(h_info.get("hover_source", "unknown"))
                if move_ee_base_fn(hover_p, hover_r, 0.0, 55, 0.018):
                    break
                continue

        active_counts.append(fw.n_active_surfels)

        dest_pos_b = get_dest_pos_base_fn() if use_oracle_dest else None
        tgt_b, goal_b = _estimate_target_and_goal_base(
            fw,
            t_ee_base=t_ee_d18,
            fallback_target_base=last_tgt_base,
            init_target_z_base=init_tgt_z_base,
            dest_pos_base=dest_pos_b,
        )
        if fw.n_active_surfels > 0 and tgt_b is not None:
            if init_tgt_z_base is None:
                init_tgt_z_base = float(tgt_b[2])
            last_tgt_base = tgt_b.copy()

        grip_w = (
            grip_w_step if grip_w_step is not None else float(get_gripper_width_fn())
        )
        c_mode, empty_slip = mode_tracker.update(
            grip_width_m=grip_w,
            ee_pos_base=ee_p_b,
            target_pos_base=tgt_b,
            dest_pos_base=dest_pos_b,
        )
        last_empty_slip = empty_slip
        mode_counts[c_mode] += 1

        pts_ready, goal_norm_m = populate_causal_surfel_channels(
            fw.points,
            fw.valid_mask,
            t_ee_base=t_ee_d18,
            target_pos_base=tgt_b,
            goal_pos_base=goal_b,
            contact_mode=0 if v2_zero_channels else c_mode,
            zero_unc=v2_zero_channels,
        )
        last_goal_delta_norm = goal_norm_m
        if v2_proprio is not None:
            has_dest_override = (dest_pos_b is not None) if use_oracle_dest else None
            state, state_mask = v2_proprio.update(
                ee_r_d18_b,
                ee_p_b,
                grip_w,
                has_dest=has_dest_override,
            )
        else:
            state, state_mask = build_geo_action_state(
                ee_r_d18_b,
                grip_w,
                task_intent=task_intent,
                max_gripper_width_m=max_gripper_width_m,
            )

        ray_tokens: np.ndarray | None = None
        ray_valid: np.ndarray | None = None
        if use_rays:
            ray_tokens, ray_valid = extract_calibrated_ray_tokens(
                active_masks[:2],
                intr_arr[:2],
                ee2cam_arr[:2],
                num_rays=geo_num_rays,
                is_wrist_flags=(False, True),
                dest_masks=dest_masks_in[:2] if dest_masks_in is not None else None,
            )
            valid_ray_counts.append(int(np.sum(ray_valid)))

        # Module 3: Pure-3D Flow-Matching Action Expert + multi-sample variance.
        k_samples = (
            cfg.uncertainty_samples
            if (cfg.vlm_trigger == "event_uncertainty" or cfg.uncertainty_samples > 1)
            else 1
        )
        ray_kwargs: dict[str, Any] = (
            {"ray_tokens": ray_tokens, "ray_valid": ray_valid} if use_rays else {}
        )
        raw_chunk, action_var, act_ms = (
            bundle.geo_action.predict_action_with_uncertainty(
                pts_ready,
                fw.valid_mask,
                fw.occ_grid,
                state,
                state_mask=state_mask,
                num_samples=k_samples,
                ode_steps=cfg.ode_steps,
                exec_horizon=cfg.exec_horizon,
                seed=cfg.seed + chunks_run * 997,
                **ray_kwargs,
            )
        )
        latencies["action_ms"].append(act_ms)
        trigger.record_action_var(action_var)
        last_action_var = action_var

        # Soft information-deficit knob: if variance spikes and VLM wasn't queried yet, refresh now.
        if (
            cfg.vlm_source == "vllm"
            and not use_oracle_source
            and cfg.vlm_trigger == "event_uncertainty"
            and action_var > cfg.vlm_var_thresh
            and not vlm_queried_this_step
        ):
            cached_vlm = bundle.vlm.query(
                rgb_arr,
                prompt,
                oracle_masks=None,
                robot_masks=rm_arr,
                wrist_view_idx=1,
            )
            trigger.record_query("action_variance", cached_vlm)
            latencies["vlm_ms"].append(cached_vlm.latency_ms)
            last_abstained = cached_vlm.abstained
            active_masks = cached_vlm.active_masks
            masked_views = cached_vlm.masked_view_indices
            if cfg.geo_source == "geo_expert" and fw._raw_preds is not None:
                assert bundle.geo_expert is not None
                fw = bundle.geo_expert.lift_and_export(
                    fw._raw_preds,
                    intr_arr,
                    ee2cam_arr,
                    active_masks,
                    dest_masks=dest_masks_in,
                    masked_view_indices=masked_views,
                    dest_masked_view_indices=dest_masked_views,
                    num_surfels=cfg.max_points,
                    latency_ms=fw.latency_ms,
                )
            elif cfg.geo_source == "oracle":
                fw = _build_oracle_firewall_from_frames(
                    frames,
                    ee2cam=ee2cam_arr,
                    intrinsics=intr_arr,
                    active_masks=active_masks,
                    dest_masks=dest_masks_in,
                    grid=bundle.grid,
                    max_points=cfg.max_points,
                    codebook=bundle.codebook,
                    masked_view_indices=masked_views,
                    clip_to_grid=use_rays,
                )
            last_n_active = fw.n_active_surfels
            active_counts[-1] = fw.n_active_surfels
            tgt_b, goal_b = _estimate_target_and_goal_base(
                fw,
                t_ee_base=t_ee_d18,
                fallback_target_base=last_tgt_base,
                init_target_z_base=init_tgt_z_base,
                dest_pos_base=dest_pos_b,
            )
            if fw.n_active_surfels > 0 and tgt_b is not None:
                if init_tgt_z_base is None:
                    init_tgt_z_base = float(tgt_b[2])
                last_tgt_base = tgt_b.copy()
            pts_ready, goal_norm_ref = populate_causal_surfel_channels(
                fw.points,
                fw.valid_mask,
                t_ee_base=t_ee_d18,
                target_pos_base=tgt_b,
                goal_pos_base=goal_b,
                contact_mode=0 if v2_zero_channels else c_mode,
                zero_unc=v2_zero_channels,
            )
            last_goal_delta_norm = goal_norm_ref
            if use_rays:
                ray_tokens, ray_valid = extract_calibrated_ray_tokens(
                    active_masks[:2],
                    intr_arr[:2],
                    ee2cam_arr[:2],
                    num_rays=geo_num_rays,
                    is_wrist_flags=(False, True),
                    dest_masks=dest_masks_in[:2] if dest_masks_in is not None else None,
                )
                valid_ray_counts[-1] = int(np.sum(ray_valid))
                ray_kwargs = {"ray_tokens": ray_tokens, "ray_valid": ray_valid}
            raw_chunk, action_var_ref, act_ms_ref = (
                bundle.geo_action.predict_action_with_uncertainty(
                    pts_ready,
                    fw.valid_mask,
                    fw.occ_grid,
                    state,
                    state_mask=state_mask,
                    num_samples=k_samples,
                    ode_steps=cfg.ode_steps,
                    exec_horizon=cfg.exec_horizon,
                    seed=cfg.seed + chunks_run * 997 + 1,
                    **ray_kwargs,
                )
            )
            latencies["action_ms"].append(act_ms_ref)
            trigger.record_action_var(action_var_ref)
            last_action_var = action_var_ref

        if step_obs_buffer is not None:
            step_obs_buffer.clear()
        executed, done = execute_chunk_fn(raw_chunk, cfg.exec_horizon)
        if v2_proprio is not None:
            if step_obs_buffer is not None:
                for p_mid, gw_mid, gcmd_mid in step_obs_buffer:
                    v2_proprio.observe_intermediate_step(
                        p_mid, gw_mid, grip_cmd=gcmd_mid
                    )
                step_obs_buffer.clear()
            if raw_chunk.size > 0 and executed > 0:
                last_idx = min(
                    max(1, int(cfg.exec_horizon)) - 1, int(raw_chunk.shape[0]) - 1
                )
                v2_proprio.record_grip_cmd(
                    float(np.clip(raw_chunk[last_idx, -1], 0.0, 1.0))
                )
        steps_done += int(executed)
        chunks_run += 1
        if done or executed <= 0:
            break

    return {
        "chunks_executed": chunks_run,
        "steps_executed": steps_done,
        "mean_active_surfels": round(float(np.mean(active_counts)), 2)
        if active_counts
        else 0.0,
        "min_active_surfels": int(min(active_counts)) if active_counts else 0,
        "mean_valid_rays": round(float(np.mean(valid_ray_counts)), 2)
        if valid_ray_counts
        else 0.0,
        "contact_mode_counts": {str(k): int(v) for k, v in mode_counts.items()},
        "coarse_hover_used": coarse_hover_used,
        "coarse_hover_source": coarse_hover_source,
        "active_surfels_before_hover": active_before_hover,
        "active_surfels_after_hover": active_after_hover,
        "spatial_memory": cfg.spatial_memory,
        "mean_kf_baseline_cm": round(float(np.mean(kf_baselines_cm)), 2)
        if kf_baselines_cm
        else None,
        "mean_kf_count": round(float(np.mean(kf_counts)), 2) if kf_counts else None,
    }


# ---------------------------------------------------------------------------
# Environment 1: LIBERO Closed-Loop Runner
# ---------------------------------------------------------------------------


def _capture_libero_multimodal(
    env: Any,
    camera_name: str,
    target_gids: set[int],
    robot_gids: set[int],
    *,
    rotate_wrist_180: bool,
    need_depth: bool,
    width: int = 640,
    height: int = 360,
    dest_gids: set[int] | None = None,
) -> MultiModalFrame:
    import mujoco
    from robosuite.utils.camera_utils import get_real_depth_map

    sim = env.env.sim
    cam_info = libero_env._get_libero_camera_info(
        env, width, height, rotate_wrist_180=rotate_wrist_180
    )
    key_map = {"agentview": "base_0_rgb", "robot0_eye_in_hand": "left_wrist_0_rgb"}
    if need_depth:
        rgb_raw, raw_d = sim.render(
            width=width, height=height, camera_name=camera_name, depth=True
        )
        rgb = np.ascontiguousarray(rgb_raw[::-1])
        depth_m: np.ndarray | None = np.ascontiguousarray(
            get_real_depth_map(sim, raw_d)[::-1], dtype=np.float64
        )
    else:
        rgb = np.ascontiguousarray(
            sim.render(
                width=width, height=height, camera_name=camera_name, depth=False
            )[::-1]
        )
        depth_m = None

    seg = np.ascontiguousarray(
        sim.render(
            width=width, height=height, camera_name=camera_name, segmentation=True
        )[::-1]
    )
    is_geom = seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    target_mask = is_geom & np.isin(seg[:, :, 1], list(target_gids))
    dest_mask = (
        is_geom & np.isin(seg[:, :, 1], list(dest_gids))
        if dest_gids
        else np.zeros_like(target_mask)
    )
    robot_mask = (~is_geom) | np.isin(seg[:, :, 1], list(robot_gids))
    if camera_name == "robot0_eye_in_hand" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        target_mask = np.ascontiguousarray(target_mask[::-1, ::-1])
        dest_mask = np.ascontiguousarray(dest_mask[::-1, ::-1])
        robot_mask = np.ascontiguousarray(robot_mask[::-1, ::-1])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[::-1, ::-1])

    entry = cam_info[key_map[camera_name]]
    return MultiModalFrame(
        rgb=rgb,
        depth_m=depth_m,
        target_mask=target_mask,
        dest_mask=dest_mask,
        robot_mask=robot_mask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def run_libero_episode(
    case: dict[str, Any],
    bundle: ThreeModuleBundle,
) -> dict[str, Any]:
    """Run one LIBERO closed-loop episode across all composable 3-module choices."""
    libero_env._ensure_libero_importable()
    from libero.libero import benchmark, get_libero_path

    cfg = bundle.cfg
    robot_uid: libero_robotiq_gripper.LiberoRobotUid = (  # type: ignore[assignment]
        cfg.robot_uid or libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    )
    camera_view: libero_env.LiberoCameraView = cfg.camera_view
    max_steps = int(cfg.max_steps) if cfg.max_steps > 0 else 460
    max_open_w = libero_env._max_open_width_for_libero(robot_uid)
    cont_grip = robot_uid == libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
    rot180 = libero_env._wrist_rotate_180_for_libero(camera_view)
    geom = sop.GripperGeometry(max_open_width_m=max_open_w - 0.001)
    target_name = case["target_object"]
    prompt = str(case.get("prompt") or f"Pick up {target_name}.")

    trigger = VlmTriggerController(
        mode=cfg.vlm_trigger,
        refresh_every=cfg.vlm_refresh_every,
        var_thresh=cfg.vlm_var_thresh,
        subgoal_thresh_m=cfg.vlm_subgoal_thresh_m,
    )
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}
    t_ep0 = time.perf_counter()
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    diag: dict[str, Any] = {}

    try:
        b = benchmark.get_benchmark_dict()[case["suite"]]()
        init_states = b.get_task_init_states(int(case["task_id"]))
        bddl_abs = os.path.join(get_libero_path("bddl_files"), case["bddl_rel"])
        env = libero_env._make_libero_env(
            bddl_abs, robot_uid=robot_uid, camera_heights=360, camera_widths=640
        )
        obs = libero_env._reset_libero_episode(
            env,
            seed=int(case["task_id"]) * 100 + int(case["init_idx"]),
            init_state=init_states[int(case["init_idx"])],
            robot_uid=robot_uid,
            camera_view=camera_view,
            settle_steps=10,
        )

        sim = env.env.sim
        base_bid = sim.model.body_name2id("robot0_base")
        base_pos_w = sim.data.body_xpos[base_bid].astype(np.float64).copy()
        base_rot_w = (
            sim.data.body_xmat[base_bid].reshape(3, 3).astype(np.float64).copy()
        )
        distractor_names = case.get(
            "distractor_objects",
            [
                n
                for n in case["all_objects"]
                if n != target_name and "basket" not in n and "plate" not in n
            ],
        )
        left_gids, right_gids = libero_env._resolve_gripper_finger_geom_ids(env)
        pad_geom_ids = libero_robotiq_gripper.resolve_libero_pad_geom_ids(env)
        target_gids = libero_env._resolve_object_geom_ids(env, target_name)
        robot_gids = sop._resolve_libero_robot_geom_ids(env)
        init_t_pos_w = libero_env._get_libero_body_pos(env, target_name)
        init_t_base = base_rot_w.T @ (init_t_pos_w - base_pos_w)
        init_d_z = {
            n: float(libero_env._get_libero_body_pos(env, n)[2])
            for n in distractor_names
        }
        tracker = contract.LiftHoldTracker(
            initial_target_z=float(init_t_pos_w[2]),
            initial_distractor_z=init_d_z,
            control_freq_hz=20.0,
        )

        step = 0

        def _update_tracker() -> bool:
            p_now = obs["robot0_eef_pos"].astype(np.float64)
            t_now = libero_env._get_libero_body_pos(env, target_name)
            d_now = {
                n: libero_env._get_libero_body_pos(env, n) for n in distractor_names
            }
            in_c = libero_env._check_libero_gripper_contact(
                env, left_gids, right_gids, target_gids
            )
            return tracker.update(
                tcp_pos=p_now,
                target_pos=t_now,
                distractor_positions=d_now,
                target_in_contact=in_c,
            )

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p = obs["robot0_eef_pos"].astype(np.float64)
                cur_r = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                nxt_p, nxt_r = sop._interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = libero_env._osc_pose_feedback_action(
                    cur_p,
                    cur_r,
                    nxt_p,
                    nxt_r,
                    grip_closed,
                    continuous_gripper=cont_grip,
                )
                obs, _, _, _ = env.step(act)
                step += 1
                if _update_tracker():
                    return True
                if pos_tol > 0.0:
                    p_now = obs["robot0_eef_pos"].astype(np.float64)
                    if float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                        r_now = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                        ang = float(
                            np.linalg.norm(
                                Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                            )
                        )
                        if ang < np.deg2rad(15.0):
                            return False
            return False

        def _get_ee_pose_base() -> tuple[np.ndarray, np.ndarray]:
            p_w = obs["robot0_eef_pos"].astype(np.float64)
            r_w = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
            return base_rot_w.T @ (p_w - base_pos_w), base_rot_w.T @ r_w

        def _capture_ext(need_depth: bool = False) -> MultiModalFrame:
            return _capture_libero_multimodal(
                env,
                "agentview",
                target_gids,
                robot_gids,
                rotate_wrist_180=rot180,
                need_depth=need_depth,
            )

        def _capture_wri(need_depth: bool = False) -> MultiModalFrame:
            return _capture_libero_multimodal(
                env,
                "robot0_eye_in_hand",
                target_gids,
                robot_gids,
                rotate_wrist_180=rot180,
                need_depth=need_depth,
            )

        if cfg.action_source == "contact_planner":
            outcome, p_diag = _acquire_and_plan_contact(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case["case_id"],
                capture_ext_fn=_capture_ext,
                capture_wrist_fn=_capture_wri,
                move_ee_base_fn=lambda p_b, r_b, g, n, tol: _step_to(
                    base_pos_w + base_rot_w @ p_b, base_rot_w @ r_b, g, n, tol
                ),
                get_ee_pose_base_fn=_get_ee_pose_base,
                geom=geom,
                latencies=latencies,
            )
            diag = {
                **p_diag,
                "abstain": outcome.best is None,
                "abstain_reason": outcome.abstain_reason,
                "n_target_surfels": outcome.n_target_surfels,
                "n_obs_surfels": outcome.n_obs_surfels,
                "n_feasible": outcome.n_feasible,
                "n_collision_rejected": outcome.n_collision_rejected,
            }
            if outcome.best is not None:
                cand = outcome.best
                diag["selected_kind"] = cand.kind
                diag["selected_score"] = round(cand.score, 4)
                g_pos_w = base_pos_w + base_rot_w @ cand.tcp_pos_base
                g_rot_w = base_rot_w @ cand.tcp_rot_base
                pre_pos_w = g_pos_w - 0.095 * g_rot_w[:, 2]
                open_closed = float(
                    np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
                )
                cur_p_w = obs["robot0_eef_pos"].astype(np.float64)
                mid_pre = np.array(
                    [
                        pre_pos_w[0],
                        pre_pos_w[1],
                        max(float(pre_pos_w[2]), float(cur_p_w[2]) - 0.02),
                    ],
                    dtype=np.float64,
                )
                if not _step_to(mid_pre, g_rot_w, open_closed, 70, 0.018):
                    if not _step_to(pre_pos_w, g_rot_w, open_closed, 50, 0.015):
                        if not _step_to(g_pos_w, g_rot_w, open_closed, 70, 0.012):
                            _step_to(g_pos_w, g_rot_w, 1.0, 24, 0.0)
                            lift_w = g_pos_w + np.array(
                                [0.0, 0.0, 0.18], dtype=np.float64
                            )
                            _step_to(
                                lift_w, g_rot_w, 1.0, max(40, max_steps - step), 0.0
                            )
        else:

            def _get_d18_ee() -> tuple[np.ndarray, np.ndarray]:
                p_b, r_p_b = _get_ee_pose_base()
                return p_b, contract.panda_rot_to_d18_rot(r_p_b)

            step_obs_buf: list[tuple[np.ndarray, float, float | None]] = []

            def _exec_libero_chunk(
                raw_chunk: np.ndarray, exec_h: int
            ) -> tuple[int, bool]:
                nonlocal obs, step
                p_cur = obs["robot0_eef_pos"].astype(np.float64)
                r_cur = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                q_cur = obs["robot0_joint_pos"].astype(np.float64)
                gw_cur = libero_robotiq_gripper.get_libero_gripper_width_m(
                    env, obs, robot_uid=robot_uid, pad_geom_ids=pad_geom_ids
                )
                decoded = contract.decode_d18_ee_local_for_panda(
                    raw_chunk,
                    anchor_panda_pos=p_cur,
                    anchor_panda_rot=r_cur,
                    anchor_qpos=q_cur,
                    expected_horizon=int(raw_chunk.shape[0]),
                )
                assert (
                    decoded.target_positions is not None
                    and decoded.target_rotations is not None
                )
                cur_closed = float(np.clip(1.0 - gw_cur / max_open_w, 0.0, 1.0))
                h_src = max(1, min(int(exec_h), int(raw_chunk.shape[0])))
                n_out = max(1, int(round(h_src * 20.0 / 15.0)))
                pos_20, rot_20, grip_20 = libero_env._resample_chunk_for_20hz(
                    p_cur,
                    r_cur,
                    cur_closed,
                    decoded.target_positions[:h_src],
                    decoded.target_rotations[:h_src],
                    decoded.gripper_closedness[:h_src],
                    n_out=n_out,
                )
                sample_ks = (
                    {
                        min(
                            n_out - 2,
                            max(0, int(round(j * n_out / h_src)) - 1),
                        )
                        for j in range(1, h_src)
                    }
                    if n_out > 1 and h_src > 1
                    else set()
                )
                ran = 0
                for k in range(n_out):
                    if step >= max_steps:
                        return ran, True
                    cp = obs["robot0_eef_pos"].astype(np.float64)
                    cr = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                    act = libero_env._osc_pose_feedback_action(
                        cp,
                        cr,
                        pos_20[k],
                        rot_20[k],
                        float(grip_20[k]),
                        continuous_gripper=cont_grip,
                    )
                    obs, _, _, _ = env.step(act)
                    step += 1
                    ran += 1
                    if k in sample_ks:
                        p_mid_b, _ = _get_ee_pose_base()
                        gw_mid = libero_robotiq_gripper.get_libero_gripper_width_m(
                            env, obs, robot_uid=robot_uid, pad_geom_ids=pad_geom_ids
                        )
                        step_obs_buf.append((p_mid_b, float(gw_mid), float(grip_20[k])))
                    if _update_tracker():
                        return ran, True
                return ran, False

            diag = _run_geo_action_chunk_loop(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case["case_id"],
                task_intent="pick_d16",
                max_steps=max_steps,
                max_gripper_width_m=max_open_w,
                capture_views_fn=lambda need_depth: (
                    _capture_ext(need_depth),
                    _capture_wri(need_depth),
                ),
                get_d18_ee_pose_base_fn=_get_d18_ee,
                get_gripper_width_fn=lambda: libero_robotiq_gripper.get_libero_gripper_width_m(
                    env, obs, robot_uid=robot_uid, pad_geom_ids=pad_geom_ids
                ),
                get_fallback_target_base_fn=lambda: init_t_base,
                get_dest_pos_base_fn=lambda: None,
                execute_chunk_fn=_exec_libero_chunk,
                latencies=latencies,
                move_ee_base_fn=lambda p_b, r_b, g, n, tol: _step_to(
                    base_pos_w + base_rot_w @ p_b, base_rot_w @ r_b, g, n, tol
                ),
                get_panda_ee_pose_base_fn=_get_ee_pose_base,
                step_obs_buffer=step_obs_buf,
            )
    except Exception as exc:  # noqa: BLE001
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=20.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    return _pack_episode_record(
        case_id=str(case["case_id"]),
        suite=str(case["suite"]),
        target_object=str(target_name),
        prompt=prompt,
        metrics=dataclasses.asdict(metrics),
        trigger=trigger,
        latencies=latencies,
        wall_s=time.perf_counter() - t_ep0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Environment 2: ManiSkill3 Closed-Loop Runner
# ---------------------------------------------------------------------------


def _capture_maniskill_multimodal(
    env: Any,
    obs: dict[str, Any],
    camera_name: str,
    target_seg_id: int,
    robot_seg_ids: set[int],
    rp_w: np.ndarray,
    rr_w: np.ndarray,
    *,
    rotate_wrist_180: bool,
    need_depth: bool,
    dest_seg_id: int | None = None,
) -> MultiModalFrame:
    key_map = {"base_camera": "base_0_rgb", "hand_camera": "left_wrist_0_rgb"}
    sensor = env.unwrapped._sensors[camera_name]
    sensor.capture()
    out = sensor.get_obs(rgb=True, depth=need_depth, segmentation=True, position=False)
    rgb = np.ascontiguousarray(out["rgb"][0].detach().cpu().numpy())
    seg = out["segmentation"][0, :, :, 0].detach().cpu().numpy()
    depth_m: np.ndarray | None = (
        out["depth"][0, :, :, 0].detach().cpu().numpy().astype(np.float64) / 1000.0
        if need_depth
        else None
    )
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    cam_info = maniskill_env._get_ms_camera_info(
        obs, rp_w, rr_w, w, h, rotate_wrist_180=rotate_wrist_180
    )
    target_mask = seg == int(target_seg_id)
    dest_mask = (
        (seg == int(dest_seg_id))
        if dest_seg_id is not None
        else np.zeros_like(target_mask)
    )
    if depth_m is not None:
        valid_d = depth_m > 0.02
        target_mask = target_mask & valid_d
        dest_mask = dest_mask & valid_d
    robot_mask = np.isin(seg, list(robot_seg_ids))

    if camera_name == "hand_camera" and rotate_wrist_180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        target_mask = np.ascontiguousarray(target_mask[::-1, ::-1])
        dest_mask = np.ascontiguousarray(dest_mask[::-1, ::-1])
        robot_mask = np.ascontiguousarray(robot_mask[::-1, ::-1])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[::-1, ::-1])

    entry = cam_info[key_map[camera_name]]
    return MultiModalFrame(
        rgb=rgb,
        depth_m=depth_m,
        target_mask=target_mask,
        dest_mask=dest_mask,
        robot_mask=robot_mask,
        intrinsics=tuple(float(x) for x in entry["intrinsics"]),
        cam2base_cv=np.asarray(entry["cam2base_cv"], dtype=np.float64),
    )


def run_maniskill_episode(
    case: dict[str, Any],
    bundle: ThreeModuleBundle,
) -> dict[str, Any]:
    """Run one ManiSkill3 closed-loop episode across all composable 3-module choices."""
    cfg = bundle.cfg
    robot_uid: maniskill_env.RobotUid = (  # type: ignore[assignment]
        cfg.robot_uid or "fr3_robotiq_2f85_wristcam"
    )
    camera_view: maniskill_env.CameraView = cfg.camera_view
    max_steps = int(cfg.max_steps) if cfg.max_steps > 0 else 380
    max_open_w = (
        0.080 if ("panda" in robot_uid and "robotiq" not in robot_uid) else 0.086
    )
    geom = sop.GripperGeometry(max_open_width_m=max_open_w - 0.001)
    target_name = str(case["objects"][int(case["target_idx"])]["name"])
    prompt = str(case.get("prompt") or f"Pick up the {target_name}.")

    trigger = VlmTriggerController(
        mode=cfg.vlm_trigger,
        refresh_every=cfg.vlm_refresh_every,
        var_thresh=cfg.vlm_var_thresh,
        subgoal_thresh_m=cfg.vlm_subgoal_thresh_m,
    )
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}
    t_ep0 = time.perf_counter()
    env = None
    tracker: contract.LiftHoldTracker | None = None
    err_msg: str | None = None
    diag: dict[str, Any] = {}

    try:
        env = maniskill_env._make_single_episode_env(
            case, camera_view=camera_view, robot_uid=robot_uid
        )
        if cfg.target_dz_cm != 0.0:
            stress_test.apply_maniskill_elevation(
                env, seed=int(case["seed"]), target_dz_cm=float(cfg.target_dz_cm)
            )
        else:
            env.reset(seed=int(case["seed"]))
        obs = maniskill_env.settle_maniskill_env(env, settle_steps=10)
        rot180 = maniskill_env._wrist_rotate_180_for_env(env)

        target_actor = env.unwrapped.obj_actors[int(case["target_idx"])]
        target_seg_id = int(target_actor.per_scene_id[0].item())
        robot_seg_ids = {
            int(link.per_scene_id[0].item()) for link in env.unwrapped.agent.robot.links
        }
        init_t_pos_w = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
        _, _, _, _, rp_w, rr_w = maniskill_env._get_ms_state(env)
        init_t_base = rr_w.T @ (init_t_pos_w - rp_w)
        distractors = {
            f"obj_{j}": env.unwrapped.obj_actors[j]
            for j in range(len(env.unwrapped.obj_actors))
            if j != int(case["target_idx"])
        }
        init_d_z = {k: float(a.pose.p[0, 2].item()) for k, a in distractors.items()}
        tracker = contract.LiftHoldTracker(
            initial_target_z=float(init_t_pos_w[2]),
            initial_distractor_z=init_d_z,
            control_freq_hz=15.0,
        )

        step = 0

        def _update_tracker() -> bool:
            p_now, _, _, _, _, _ = maniskill_env._get_ms_state(env)
            t_now = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
            d_now = {
                kd: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                for kd, a in distractors.items()
            }
            in_c = maniskill_env._check_ms_finger_contact(env, target_actor)
            return tracker.update(
                tcp_pos=p_now,
                target_pos=t_now,
                distractor_positions=d_now,
                target_in_contact=in_c,
            )

        def _step_to(
            goal_p_w: np.ndarray,
            goal_r_w: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            for _ in range(max_n):
                if step >= max_steps:
                    return False
                cur_p, cur_r, _, _, rp_now, rr_now = maniskill_env._get_ms_state(env)
                nxt_p, nxt_r = sop._interp_pose_step(cur_p, cur_r, goal_p_w, goal_r_w)
                act = maniskill_env._world_pose_to_ms_action(
                    nxt_p, nxt_r, grip_closed, rp_now, rr_now
                )
                obs, _, _, _, _ = env.step(act)
                step += 1
                if _update_tracker():
                    return True
                if pos_tol > 0.0:
                    p_now, r_now, _, _, _, _ = maniskill_env._get_ms_state(env)
                    if float(np.linalg.norm(p_now - goal_p_w)) < pos_tol:
                        ang = float(
                            np.linalg.norm(
                                Rotation.from_matrix(goal_r_w @ r_now.T).as_rotvec()
                            )
                        )
                        if ang < np.deg2rad(8.0):
                            return False
            return False

        def _get_ee_pose_base() -> tuple[np.ndarray, np.ndarray]:
            p_w, r_w, _, _, _, _ = maniskill_env._get_ms_state(env)
            return rr_w.T @ (p_w - rp_w), rr_w.T @ r_w

        def _capture_ext(need_depth: bool = False) -> MultiModalFrame:
            return _capture_maniskill_multimodal(
                env,
                obs,
                "base_camera",
                target_seg_id,
                robot_seg_ids,
                rp_w,
                rr_w,
                rotate_wrist_180=rot180,
                need_depth=need_depth,
            )

        def _capture_wri(need_depth: bool = False) -> MultiModalFrame:
            return _capture_maniskill_multimodal(
                env,
                obs,
                "hand_camera",
                target_seg_id,
                robot_seg_ids,
                rp_w,
                rr_w,
                rotate_wrist_180=rot180,
                need_depth=need_depth,
            )

        if cfg.action_source == "contact_planner":
            outcome, p_diag = _acquire_and_plan_contact(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case["case_id"],
                capture_ext_fn=_capture_ext,
                capture_wrist_fn=_capture_wri,
                move_ee_base_fn=lambda p_b, r_b, g, n, tol: _step_to(
                    rp_w + rr_w @ p_b, rr_w @ r_b, g, n, tol
                ),
                get_ee_pose_base_fn=_get_ee_pose_base,
                geom=geom,
                latencies=latencies,
            )
            diag = {
                **p_diag,
                "target_dz_cm": float(cfg.target_dz_cm),
                "abstain": outcome.best is None,
                "abstain_reason": outcome.abstain_reason,
                "n_target_surfels": outcome.n_target_surfels,
                "n_obs_surfels": outcome.n_obs_surfels,
                "n_feasible": outcome.n_feasible,
                "n_collision_rejected": outcome.n_collision_rejected,
            }
            if outcome.best is not None:
                cand = outcome.best
                diag["selected_kind"] = cand.kind
                diag["selected_score"] = round(cand.score, 4)
                g_pos_w = rp_w + rr_w @ cand.tcp_pos_base
                g_rot_w = rr_w @ cand.tcp_rot_base
                pre_pos_w = g_pos_w - 0.095 * g_rot_w[:, 2]
                open_closed = float(
                    np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
                )
                cur_p_w, _, _, _, _, _ = maniskill_env._get_ms_state(env)
                mid_pre = np.array(
                    [
                        pre_pos_w[0],
                        pre_pos_w[1],
                        max(float(pre_pos_w[2]), float(cur_p_w[2]) - 0.02),
                    ],
                    dtype=np.float64,
                )
                if not _step_to(mid_pre, g_rot_w, open_closed, 55, 0.018):
                    if not _step_to(pre_pos_w, g_rot_w, open_closed, 40, 0.015):
                        if not _step_to(g_pos_w, g_rot_w, open_closed, 55, 0.012):
                            _step_to(g_pos_w, g_rot_w, 1.0, 18, 0.0)
                            lift_w = g_pos_w + np.array(
                                [0.0, 0.0, 0.17], dtype=np.float64
                            )
                            _step_to(
                                lift_w, g_rot_w, 1.0, max(35, max_steps - step), 0.0
                            )
        else:

            def _get_d18_ee() -> tuple[np.ndarray, np.ndarray]:
                p_b, r_p_b = _get_ee_pose_base()
                return p_b, contract.panda_rot_to_d18_rot(r_p_b)

            step_obs_buf: list[tuple[np.ndarray, float, float | None]] = []

            def _exec_ms_chunk(raw_chunk: np.ndarray, exec_h: int) -> tuple[int, bool]:
                nonlocal obs, step
                cur_p, cur_r, q_cur, _, rp_now, rr_now = maniskill_env._get_ms_state(
                    env
                )
                decoded = contract.decode_d18_ee_local_for_panda(
                    raw_chunk,
                    anchor_panda_pos=cur_p,
                    anchor_panda_rot=cur_r,
                    anchor_qpos=q_cur,
                    expected_horizon=int(raw_chunk.shape[0]),
                )
                assert (
                    decoded.target_positions is not None
                    and decoded.target_rotations is not None
                )
                h_eff = max(1, min(int(exec_h), int(raw_chunk.shape[0])))
                ran = 0
                for k in range(h_eff):
                    if step >= max_steps:
                        return ran, True
                    g_cmd_k = float(decoded.gripper_closedness[k])
                    act = maniskill_env._world_pose_to_ms_action(
                        decoded.target_positions[k],
                        decoded.target_rotations[k],
                        g_cmd_k,
                        rp_now,
                        rr_now,
                    )
                    obs, _, _, _, _ = env.step(act)
                    step += 1
                    ran += 1
                    if k < h_eff - 1:
                        p_mid_b, _ = _get_ee_pose_base()
                        gw_mid = float(maniskill_env._get_ms_state(env)[3])
                        step_obs_buf.append((p_mid_b, gw_mid, g_cmd_k))
                    if _update_tracker():
                        return ran, True
                return ran, False

            diag = _run_geo_action_chunk_loop(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case["case_id"],
                task_intent="pick_d16",
                max_steps=max_steps,
                max_gripper_width_m=max_open_w,
                capture_views_fn=lambda need_depth: (
                    _capture_ext(need_depth),
                    _capture_wri(need_depth),
                ),
                get_d18_ee_pose_base_fn=_get_d18_ee,
                get_gripper_width_fn=lambda: float(maniskill_env._get_ms_state(env)[3]),
                get_fallback_target_base_fn=lambda: init_t_base,
                get_dest_pos_base_fn=lambda: None,
                execute_chunk_fn=_exec_ms_chunk,
                latencies=latencies,
                move_ee_base_fn=lambda p_b, r_b, g, n, tol: _step_to(
                    rp_w + rr_w @ p_b, rr_w @ r_b, g, n, tol
                ),
                get_panda_ee_pose_base_fn=_get_ee_pose_base,
                step_obs_buffer=step_obs_buf,
            )
    except Exception as exc:  # noqa: BLE001
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            env.close()

    if tracker is None:
        tracker = contract.LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=15.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    return _pack_episode_record(
        case_id=str(case["case_id"]),
        suite=str(case["suite"]),
        target_object=target_name,
        prompt=prompt,
        metrics=dataclasses.asdict(metrics),
        trigger=trigger,
        latencies=latencies,
        wall_s=time.perf_counter() - t_ep0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Environment 3: MuJoCo vla_sim_datagen (All 6 Primitives, Lazy Import Only)
# ---------------------------------------------------------------------------


def _ensure_vla_sim_datagen_importable() -> None:
    try:
        import vla_sim_datagen  # noqa: F401

        return
    except ImportError:
        dp_root = _REPO_ROOT.parent / "data-generation" / "datapipeline20261202"
        if dp_root.is_dir() and str(dp_root) not in sys.path:
            sys.path.insert(0, str(dp_root))
        import vla_sim_datagen  # noqa: F401


def run_mujoco_dp_episode(
    episode_idx: int,
    bundle: ThreeModuleBundle,
) -> dict[str, Any]:
    """Run one ``vla_sim_datagen`` episode across any of the 6 manipulation primitives."""
    _ensure_vla_sim_datagen_importable()
    from vla_sim_datagen.backends import get_backend
    from vla_sim_datagen.config import get_preset
    from vla_sim_datagen.embodiments import get_embodiment
    from vla_sim_datagen.geometry import cam2world_gl_to_cv
    from vla_sim_datagen.randomizers import build_default_randomization_pipeline
    from vla_sim_datagen.scene.builder import SceneBuilder
    from vla_sim_datagen.scene.catalog import TextureLibrary
    from vla_sim_datagen.tasks import TrajectoryRecorder, get_task

    from evaluations.vla_sim.rollout import (
        EE_LOCAL_REPRESENTATION,
        classify_failure_bucket,
        compute_ee_controller_target,
        decode_action_chunk_world,
    )

    cfg = bundle.cfg
    preset_name = cfg.task_suite
    if preset_name not in MUJOCO_DP_SUITES:
        raise ValueError(
            f"Unsupported mujoco_dp suite {preset_name!r}; expected one of {MUJOCO_DP_SUITES}"
        )

    ep_seed = int(cfg.seed) + int(episode_idx)
    case_id = f"dp_{preset_name}_{episode_idx:03d}_s{ep_seed}"
    trigger = VlmTriggerController(
        mode=cfg.vlm_trigger,
        refresh_every=cfg.vlm_refresh_every,
        var_thresh=cfg.vlm_var_thresh,
        subgoal_thresh_m=cfg.vlm_subgoal_thresh_m,
    )
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}
    t_ep0 = time.perf_counter()

    dp_cfg = get_preset(preset_name, embodiment=cfg.robot_uid or "fr3_robotiq2f85")
    if cfg.target_dz_cm != 0.0:
        dz_m = float(cfg.target_dz_cm) / 100.0
        dp_cfg.randomization.table_z_offset_range_m = (dz_m, dz_m)
    max_steps = (
        int(cfg.max_steps) if cfg.max_steps > 0 else int(dp_cfg.task.max_policy_steps)
    )
    render_w, render_h = (
        int(dp_cfg.embodiment.render_size[0]),
        int(dp_cfg.embodiment.render_size[1]),
    )
    geo_w, geo_h = render_w, render_h

    emb = get_embodiment(dp_cfg.embodiment)
    backend = get_backend(dp_cfg.runtime.backend_name)
    task = get_task(dp_cfg)
    tex_lib = getattr(task, "_tex_lib", None)
    if not isinstance(tex_lib, TextureLibrary):
        tex_lib = TextureLibrary(
            dp_cfg.task.textures_dir_path, dp_cfg.randomization.texture_size
        )
    builder = SceneBuilder(dp_cfg)

    rng = np.random.default_rng(ep_seed)
    rand_pipeline = build_default_randomization_pipeline(dp_cfg, tex_lib)
    surf_params = rand_pipeline.sample_phase(["surface"], rng, {})["surface"]
    surface_rand = rand_pipeline.get("surface")
    assert surface_rand is not None
    layout = task.sample_layout(rng, emb, surface_rand)

    ws = dp_cfg.workspace
    ws_cx = 0.5 * (float(ws.workspace_xy_min[0]) + float(ws.workspace_xy_max[0]))
    ws_cy = 0.5 * (float(ws.workspace_xy_min[1]) + float(ws.workspace_xy_max[1]))
    table_z_center = surface_rand.support_surface_z(ws_cx, ws_cy)
    context: dict[str, Any] = {
        "table_z_offset_m": surf_params["table_z_offset_m"],
        "table_z_center": table_z_center,
        "wall_aabbs": surf_params.get("wall_aabbs", []),
        "robot_base_pose": emb.base_pose_matrix(),
        "critical_corners_world": layout.critical_corners_world,
        "workspace_center_world": [ws_cx, ws_cy, table_z_center + 0.03],
        "sightline_points": emb.default_sightline_points(),
        "supports_midair_recovery": layout.supports_midair_recovery,
        "target_entity": layout.target_name,
        "midair_dest_xy": layout.midair_dest_xy,
        "midair_dest_top_z": layout.midair_dest_top_z,
    }
    rand_pipeline.sample_phase(
        ["visual", "camera", "dynamics", "initial_state"], rng, context
    )
    blueprint, scene = builder.build_blueprint(
        emb,
        layout.objects,
        layout.receptacle,
        rand_pipeline,
        rng,
        cabinet=layout.cabinet,
    )

    err_msg: str | None = None
    diag: dict[str, Any] = {"target_dz_cm": float(cfg.target_dz_cm)}
    metrics_dict: dict[str, Any] = {}
    prompt = str(layout.prompt)
    target_name = str(layout.target_name)
    # Resolve drawer open vs close intent causally from prompt.
    task_intent = preset_name
    if preset_name == "drawer_open_close":
        low_p = prompt.lower()
        task_intent = (
            "drawer_close"
            if any(tok in low_p for tok in ("close", "push", "shut"))
            else "drawer_open"
        )

    use_egl = bool(dp_cfg.runtime.egl) and os.environ.get("MUJOCO_GL") != "osmesa"
    try:
        with backend.build_world(blueprint, emb, egl=use_egl) as world:
            anchor_list = []
            target_anchor = None
            for obj in layout.objects:
                pos, _ = world.get_body_pose(obj.name)
                item = (pos, float(pos[2] + obj.asset.half_extents[2]))
                anchor_list.append(item)
                if obj.name == layout.target_name:
                    target_anchor = item
            if target_anchor is None and layout.target_name in scene.entities:
                t_pos, _ = world.get_body_pose(layout.target_name)
                top_z = float(t_pos[2] + 0.05)
                if layout.cabinet is not None:
                    cab_pos, _ = world.get_body_pose(layout.cabinet.name)
                    top_z = max(
                        top_z, float(cab_pos[2] + layout.cabinet.height_m + 0.03)
                    )
                target_anchor = (t_pos, top_z)
                anchor_list.append(target_anchor)
            context["built_scene"] = scene
            context["anchor_objects"] = anchor_list
            if target_anchor is not None:
                context["target_anchor"] = target_anchor
            rand_pipeline.apply_initial_state(world, emb, context, rng)

            rec = TrajectoryRecorder(
                world,
                scene,
                layout,
                render_size=(render_w, render_h),
                sim_t0=0.0,
                defer_rendering=True,
            )
            world2base = se3_inv(np.asarray(emb.base_pose_matrix(), dtype=np.float64))
            base2world = np.asarray(emb.base_pose_matrix(), dtype=np.float64)
            class_entities = rec._geometry_class_entities()

            def _cam2base(cam_name: str) -> np.ndarray:
                pos, rot_gl = world.get_camera_world_pose(cam_name)
                m_gl = _make_se3(rot_gl, pos)
                return world2base @ cam2world_gl_to_cv(m_gl)

            def _capture_dp_views(
                need_depth: bool,
            ) -> tuple[MultiModalFrame, MultiModalFrame]:
                cam_names = (scene.primary_cam_name, scene.wrist_cam_name)
                rgbs = [world.render_rgb(cn, render_w, render_h) for cn in cam_names]
                depths_mm, segs = world.render_geometry_multi(
                    cam_names, geo_w, geo_h, class_entities
                )
                frames_out: list[MultiModalFrame] = []
                for idx, cn in enumerate(cam_names):
                    intr = tuple(
                        float(v) for v in world.get_camera_intrinsics(cn, geo_w, geo_h)
                    )
                    seg = segs[idx]
                    d_m = (
                        depths_mm[idx].astype(np.float64) * 1e-3 if need_depth else None
                    )
                    frames_out.append(
                        MultiModalFrame(
                            rgb=rgbs[idx],
                            depth_m=d_m,
                            target_mask=(seg == 1),
                            dest_mask=(seg == 2),
                            robot_mask=(seg == 3),
                            intrinsics=intr,
                            cam2base_cv=_cam2base(cn),
                        )
                    )
                return frames_out[0], frames_out[1]

            def _get_ee_base() -> tuple[np.ndarray, np.ndarray]:
                ee = emb.get_ee_pose(world)
                m_b = world2base @ _make_se3(ee.rot, ee.pos)
                return m_b[:3, 3], m_b[:3, :3]

            def _get_target_base() -> np.ndarray:
                t_pos, _ = world.get_body_pose(layout.target_name)
                return (
                    world2base[:3, :3] @ np.asarray(t_pos, dtype=np.float64)
                    + world2base[:3, 3]
                )

            def _get_dest_base() -> np.ndarray | None:
                t_pos, t_rot = world.get_body_pose(layout.target_name)
                dest7 = rec._compute_dest_pose_base(t_pos, t_rot)
                if np.isfinite(dest7[:3]).all():
                    return dest7[:3].astype(np.float64)
                return None

            step = 0

            def _step_ee_world(
                goal_p_w: np.ndarray,
                goal_r_w: np.ndarray,
                closedness: float,
            ) -> None:
                nonlocal step
                q_cmd, _, _ = compute_ee_controller_target(
                    emb, world, goal_p_w, goal_r_w, controller="ik"
                )
                cmd = emb.make_command(q_cmd, float(np.clip(closedness, 0.0, 1.0)))
                rec.step_and_record(cmd, "three_module", is_hold=False)
                step += 1

            if cfg.action_source == "contact_planner":
                geom = sop.GripperGeometry(max_open_width_m=0.085)
                max_open_w = DEFAULT_MAX_GRIPPER_WIDTH_M

                def _step_to_dp(
                    p_b: np.ndarray,
                    r_b: np.ndarray,
                    grip: float,
                    max_n: int,
                    tol: float,
                ) -> bool:
                    # Convert contact-planner TCP rot (+z down, +-y close) to FR3 D18 EE rot.
                    r_d18_b = contract.panda_rot_to_d18_rot(r_b)
                    gp_w = base2world[:3, 3] + base2world[:3, :3] @ p_b
                    gr_w = base2world[:3, :3] @ r_d18_b
                    for _ in range(max_n):
                        if step >= max_steps:
                            return False
                        ee_cur = emb.get_ee_pose(world)
                        np_w, nr_w = sop._interp_pose_step(
                            ee_cur.pos, ee_cur.rot, gp_w, gr_w
                        )
                        _step_ee_world(np_w, nr_w, grip)
                        if tol > 0.0:
                            ee_now = emb.get_ee_pose(world)
                            if float(np.linalg.norm(ee_now.pos - gp_w)) < tol:
                                return False
                    return False

                outcome, p_diag = _acquire_and_plan_contact(
                    bundle=bundle,
                    trigger=trigger,
                    prompt=prompt,
                    case_id=case_id,
                    capture_ext_fn=lambda need_depth=False: _capture_dp_views(
                        need_depth
                    )[0],
                    capture_wrist_fn=lambda need_depth=False: _capture_dp_views(
                        need_depth
                    )[1],
                    move_ee_base_fn=_step_to_dp,
                    get_ee_pose_base_fn=lambda: (
                        _get_ee_base()[0],
                        contract.d18_rot_to_panda_rot(_get_ee_base()[1]),
                    ),
                    geom=geom,
                    latencies=latencies,
                )
                diag.update(
                    {
                        **p_diag,
                        "abstain": outcome.best is None,
                        "abstain_reason": outcome.abstain_reason,
                        "n_target_surfels": outcome.n_target_surfels,
                        "n_feasible": outcome.n_feasible,
                    }
                )
                if outcome.best is not None:
                    cand = outcome.best
                    diag["selected_kind"] = cand.kind
                    open_closed = float(
                        np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
                    )
                    pre_b = cand.tcp_pos_base - 0.095 * cand.tcp_rot_base[:, 2]
                    cur_p_b, _ = _get_ee_base()
                    mid_b = np.array(
                        [
                            pre_b[0],
                            pre_b[1],
                            max(float(pre_b[2]), float(cur_p_b[2]) - 0.02),
                        ],
                        dtype=np.float64,
                    )
                    _step_to_dp(mid_b, cand.tcp_rot_base, open_closed, 45, 0.018)
                    _step_to_dp(pre_b, cand.tcp_rot_base, open_closed, 35, 0.015)
                    _step_to_dp(
                        cand.tcp_pos_base, cand.tcp_rot_base, open_closed, 45, 0.012
                    )
                    _step_to_dp(cand.tcp_pos_base, cand.tcp_rot_base, 1.0, 16, 0.0)
                    lift_b = cand.tcp_pos_base + np.array(
                        [0.0, 0.0, 0.16], dtype=np.float64
                    )
                    _step_to_dp(
                        lift_b, cand.tcp_rot_base, 1.0, max(25, max_steps - step), 0.0
                    )
            else:
                step_obs_buf: list[tuple[np.ndarray, float, float | None]] = []

                def _exec_dp_chunk(
                    raw_chunk: np.ndarray, exec_h: int
                ) -> tuple[int, bool]:
                    ee_a = emb.get_ee_pose(world)
                    q_a = emb.get_arm_qpos(world)
                    decoded = decode_action_chunk_world(
                        raw_chunk,
                        action_representation=EE_LOCAL_REPRESENTATION,
                        anchor_ee_pos=ee_a.pos,
                        anchor_ee_rot=ee_a.rot,
                        anchor_qpos=q_a,
                        base_pose_matrix=base2world,
                        expected_horizon=int(raw_chunk.shape[0]),
                        expected_action_dim=10,
                        arm_dof=emb.arm_dof,
                    )
                    assert (
                        decoded.target_positions is not None
                        and decoded.target_rotations is not None
                    )
                    h_eff = max(1, min(int(exec_h), int(raw_chunk.shape[0])))
                    ran = 0
                    for k in range(h_eff):
                        if step >= max_steps:
                            return ran, True
                        g_cmd_k = float(decoded.gripper_closedness[k])
                        _step_ee_world(
                            decoded.target_positions[k],
                            decoded.target_rotations[k],
                            g_cmd_k,
                        )
                        ran += 1
                        if k < h_eff - 1:
                            p_mid_b, _ = _get_ee_base()
                            gw_mid = float(emb.get_gripper_width(world))
                            step_obs_buf.append((p_mid_b, gw_mid, g_cmd_k))
                    return ran, False

                diag.update(
                    _run_geo_action_chunk_loop(
                        bundle=bundle,
                        trigger=trigger,
                        prompt=prompt,
                        case_id=case_id,
                        task_intent=task_intent,
                        max_steps=max_steps,
                        max_gripper_width_m=DEFAULT_MAX_GRIPPER_WIDTH_M,
                        capture_views_fn=_capture_dp_views,
                        get_d18_ee_pose_base_fn=_get_ee_base,
                        get_gripper_width_fn=lambda: float(
                            emb.get_gripper_width(world)
                        ),
                        get_fallback_target_base_fn=_get_target_base,
                        get_dest_pos_base_fn=_get_dest_base,
                        execute_chunk_fn=_exec_dp_chunk,
                        latencies=latencies,
                        step_obs_buffer=step_obs_buf,
                    )
                )

            if not rec.time:
                q_cur = emb.get_arm_qpos(world)
                cl = emb.width_to_closedness_norm(emb.get_gripper_width(world))
                rec.step_and_record(emb.make_command(q_cur, cl), "noop", is_hold=False)
            if dp_cfg.task.task_type == "stacking":
                settle_n = max(2, int(getattr(dp_cfg.task, "stack_settle_steps", 8)))
                q_hold = emb.get_arm_qpos(world)
                cl_hold = emb.width_to_closedness_norm(emb.get_gripper_width(world))
                cmd_hold = emb.make_command(q_hold, cl_hold)
                for _ in range(settle_n):
                    rec.step_and_record(cmd_hold, "settle_verify", is_hold=True)
            verdict = task.verify(world, scene, layout, rec, True, "")
            approach_5cm = bool(rec.min_tcp_target_distance_m <= 0.05)
            wrong_lift = bool(any(rec.post_wrong_object_lift))
            bucket = classify_failure_bucket(
                strict_success=verdict.strict_success,
                failure_mode=verdict.status,
                task_type=dp_cfg.task.task_type,
                approach_5cm=approach_5cm,
                correct_target_contact_ever=rec.correct_target_contact_ever,
                wrong_object_lift=wrong_lift,
                wrong_object_contact_ever=bool(rec.wrong_grasp_objects),
            )
            metrics_dict = {
                "strict_success": bool(verdict.strict_success),
                "failure_bucket": bucket,
                "failure_detail": str(verdict.reason or verdict.status),
                "approach_5cm": approach_5cm,
                "min_tcp_target_dist_m": round(float(rec.min_tcp_target_distance_m), 4)
                if math.isfinite(rec.min_tcp_target_distance_m)
                else None,
                "max_target_lift_m": round(float(rec.max_lift_m), 4),
                "wrong_object_lift": wrong_lift,
                "ever_target_contact": bool(rec.correct_target_contact_ever),
                "steps_executed": int(len(rec.time)),
                "verdict_status": str(verdict.status),
                "verdict_metrics": verdict.metrics,
            }
    except Exception as exc:  # noqa: BLE001
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
        metrics_dict = {
            "strict_success": False,
            "failure_bucket": "sim_or_policy_error",
            "failure_detail": err_msg,
            "approach_5cm": False,
            "min_tcp_target_dist_m": None,
            "max_target_lift_m": 0.0,
            "wrong_object_lift": False,
            "ever_target_contact": False,
            "steps_executed": 0,
        }

    return _pack_episode_record(
        case_id=case_id,
        suite=preset_name,
        target_object=target_name,
        prompt=prompt,
        metrics=metrics_dict,
        trigger=trigger,
        latencies=latencies,
        wall_s=time.perf_counter() - t_ep0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Environment 4: RoboLab (Isaac Sim 5.0 / Isaac Lab 2.2 / DROID FR3 + 2F-85)
# ---------------------------------------------------------------------------


def run_robolab_episode(
    episode_idx: int,
    session: Any,
    bundle: ThreeModuleBundle,
) -> dict[str, Any]:
    """Run one zero-shot RoboLab episode reusing an active ``RoboLabSession``."""
    cfg = bundle.cfg
    if cfg.geo_source != "geo_expert":
        raise ValueError(
            "RoboLab RGB-only cameras require --geo-source geo_expert "
            f"(got {cfg.geo_source!r})"
        )
    if cfg.vlm_source != "vllm":
        raise ValueError(
            "RoboLab zero-oracle evaluation requires --vlm-source vllm "
            f"(got {cfg.vlm_source!r})"
        )

    ep_seed = int(cfg.seed) + int(episode_idx)
    case_id = f"robolab_{cfg.task_suite}_{episode_idx:03d}_s{ep_seed}"
    prompt = str(session.prompt)
    task_intent = robolab_env.infer_robolab_task_intent(cfg.task_suite, prompt)
    max_steps = (
        int(cfg.max_steps) if cfg.max_steps > 0 else int(session.max_episode_steps)
    )
    max_open_w = robolab_env.ROBOLAB_MAX_OPEN_WIDTH_M

    trigger = VlmTriggerController(
        mode=cfg.vlm_trigger,
        refresh_every=cfg.vlm_refresh_every,
        var_thresh=cfg.vlm_var_thresh,
        subgoal_thresh_m=cfg.vlm_subgoal_thresh_m,
    )
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}
    t_ep0 = time.perf_counter()
    err_msg: str | None = None
    diag: dict[str, Any] = {"task_intent": task_intent}
    verdict: dict[str, Any] = {}
    step = 0

    try:
        obs = session.reset_episode(ep_seed)
        diag["init_gripper_width_m"] = round(float(session.get_gripper_width_m()), 5)

        def _capture_robolab_views(
            need_depth: bool = False,
        ) -> tuple[MultiModalFrame, MultiModalFrame]:
            del need_depth
            (e_rgb, e_intr, e_c2b), (w_rgb, w_intr, w_c2b) = (
                session.capture_camera_views(obs)
            )
            e_zero = np.zeros(e_rgb.shape[:2], dtype=bool)
            w_zero = np.zeros(w_rgb.shape[:2], dtype=bool)
            ext_f = MultiModalFrame(
                rgb=e_rgb,
                depth_m=None,
                target_mask=e_zero,
                dest_mask=e_zero,
                robot_mask=e_zero,
                intrinsics=e_intr,
                cam2base_cv=e_c2b,
            )
            wri_f = MultiModalFrame(
                rgb=w_rgb,
                depth_m=None,
                target_mask=w_zero,
                dest_mask=w_zero,
                robot_mask=w_zero,
                intrinsics=w_intr,
                cam2base_cv=w_c2b,
            )
            return ext_f, wri_f

        def _get_panda_ee_base() -> tuple[np.ndarray, np.ndarray]:
            p_b, r_d18_b = session.get_d18_tcp_pose_base()
            return p_b, contract.d18_rot_to_panda_rot(r_d18_b)

        def _step_to_robolab(
            goal_p_b: np.ndarray,
            goal_r_panda_b: np.ndarray,
            grip_closed: float,
            max_n: int,
            pos_tol: float,
        ) -> bool:
            nonlocal obs, step
            goal_r_d18 = contract.panda_rot_to_d18_rot(goal_r_panda_b)
            for _ in range(max_n):
                if step >= max_steps:
                    return True
                cur_p, cur_r_d18 = session.get_d18_tcp_pose_base()
                nxt_p, nxt_r_d18 = sop._interp_pose_step(
                    cur_p, cur_r_d18, goal_p_b, goal_r_d18
                )
                act = robolab_env.d18_tcp_to_robolab_abs_ik_action(
                    nxt_p, nxt_r_d18, grip_closed
                )
                obs, done = session.step_action(act)
                step += 1
                if done:
                    return True
                if pos_tol > 0.0:
                    p_now, _ = session.get_d18_tcp_pose_base()
                    if float(np.linalg.norm(p_now - goal_p_b)) < pos_tol:
                        return False
            return False

        if cfg.action_source == "contact_planner":
            geom = sop.GripperGeometry(max_open_width_m=max_open_w - 0.001)
            outcome, p_diag = _acquire_and_plan_contact(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case_id,
                capture_ext_fn=lambda need_depth=False: _capture_robolab_views(
                    need_depth
                )[0],
                capture_wrist_fn=lambda need_depth=False: _capture_robolab_views(
                    need_depth
                )[1],
                move_ee_base_fn=_step_to_robolab,
                get_ee_pose_base_fn=_get_panda_ee_base,
                geom=geom,
                latencies=latencies,
            )
            diag.update(
                {
                    **p_diag,
                    "abstain": outcome.best is None,
                    "abstain_reason": outcome.abstain_reason,
                    "n_target_surfels": outcome.n_target_surfels,
                    "n_feasible": outcome.n_feasible,
                }
            )
            if outcome.best is not None:
                cand = outcome.best
                diag["selected_kind"] = cand.kind
                open_closed = float(
                    np.clip(1.0 - cand.open_width_m / max_open_w, 0.0, 0.75)
                )
                pre_b = cand.tcp_pos_base - 0.095 * cand.tcp_rot_base[:, 2]
                cur_p_b, _ = session.get_d18_tcp_pose_base()
                mid_b = np.array(
                    [
                        pre_b[0],
                        pre_b[1],
                        max(float(pre_b[2]), float(cur_p_b[2]) - 0.02),
                    ],
                    dtype=np.float64,
                )
                if not _step_to_robolab(
                    mid_b, cand.tcp_rot_base, open_closed, 45, 0.018
                ):
                    if not _step_to_robolab(
                        pre_b, cand.tcp_rot_base, open_closed, 35, 0.015
                    ):
                        if not _step_to_robolab(
                            cand.tcp_pos_base,
                            cand.tcp_rot_base,
                            open_closed,
                            45,
                            0.012,
                        ):
                            _step_to_robolab(
                                cand.tcp_pos_base, cand.tcp_rot_base, 1.0, 16, 0.0
                            )
                            lift_b = cand.tcp_pos_base + np.array(
                                [0.0, 0.0, 0.16], dtype=np.float64
                            )
                            _step_to_robolab(
                                lift_b,
                                cand.tcp_rot_base,
                                1.0,
                                max(25, max_steps - step),
                                0.0,
                            )
        else:
            step_obs_buf: list[tuple[np.ndarray, float, float | None]] = []

            def _exec_robolab_chunk(
                raw_chunk: np.ndarray, exec_h: int
            ) -> tuple[int, bool]:
                nonlocal obs, step
                cur_p_tcp, cur_r_d18 = session.get_d18_tcp_pose_base()
                decoded = contract.decode_d18_ee_local_chunk(
                    raw_chunk,
                    anchor_d18_pos=cur_p_tcp,
                    anchor_d18_rot=cur_r_d18,
                    expected_horizon=int(raw_chunk.shape[0]),
                )
                assert (
                    decoded.target_positions is not None
                    and decoded.target_rotations is not None
                )
                rem = max_steps - step
                if rem <= 0:
                    return 0, True
                h_eff = max(1, min(int(exec_h), int(raw_chunk.shape[0]), rem))
                ran = 0
                for k in range(h_eff):
                    g_cmd_k = float(decoded.gripper_closedness[k])
                    act = robolab_env.d18_tcp_to_robolab_abs_ik_action(
                        decoded.target_positions[k],
                        decoded.target_rotations[k],
                        g_cmd_k,
                    )
                    obs, done = session.step_action(act, render=(k == h_eff - 1))
                    step += 1
                    ran += 1
                    if k < h_eff - 1:
                        p_mid_b, _ = session.get_d18_tcp_pose_base()
                        gw_mid = float(session.get_gripper_width_m())
                        step_obs_buf.append((p_mid_b, gw_mid, g_cmd_k))
                    if done:
                        return ran, True
                return ran, False

            diag.update(
                _run_geo_action_chunk_loop(
                    bundle=bundle,
                    trigger=trigger,
                    prompt=prompt,
                    case_id=case_id,
                    task_intent=task_intent,
                    max_steps=max_steps,
                    max_gripper_width_m=max_open_w,
                    capture_views_fn=_capture_robolab_views,
                    get_d18_ee_pose_base_fn=session.get_d18_tcp_pose_base,
                    get_gripper_width_fn=lambda: float(session.get_gripper_width_m()),
                    get_fallback_target_base_fn=lambda: np.zeros(3, dtype=np.float64),
                    get_dest_pos_base_fn=lambda: None,
                    execute_chunk_fn=_exec_robolab_chunk,
                    latencies=latencies,
                    move_ee_base_fn=_step_to_robolab,
                    get_panda_ee_pose_base_fn=_get_panda_ee_base,
                    step_obs_buffer=step_obs_buf,
                )
            )
        verdict = session.get_episode_verdict()
    except Exception as exc:  # noqa: BLE001
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"

    strict_success = bool(err_msg is None and verdict.get("success") is True)
    sub_score = verdict.get("subtask_score")
    sub_completed = verdict.get("subtask_completed")
    sub_total = verdict.get("subtask_total")
    sub_info = verdict.get("subtask_info")
    diag.update(
        {
            "subtask_score": sub_score,
            "subtask_completed": sub_completed,
            "subtask_total": sub_total,
            "subtask_info": sub_info,
            "robolab_term_step": verdict.get("term_step"),
        }
    )

    if err_msg is not None:
        bucket = "sim_or_policy_error"
        detail = err_msg
    elif strict_success:
        bucket = "success"
        detail = "success"
    elif sub_score is not None and float(sub_score) > 0.0:
        bucket = "grasp_slip"
        detail = f"robolab_partial_subtask:{sub_info or sub_score}"
    else:
        bucket = "approach_miss"
        detail = f"robolab_incomplete:{sub_info}" if sub_info else "robolab_timeout"

    metrics_dict: dict[str, Any] = {
        "strict_success": strict_success,
        "failure_bucket": bucket,
        "failure_detail": detail,
        "subtask_score": sub_score,
        "subtask_completed": sub_completed,
        "subtask_total": sub_total,
        "steps_executed": int(step),
    }
    return _pack_episode_record(
        case_id=case_id,
        suite=cfg.task_suite,
        target_object=cfg.task_suite,
        prompt=prompt,
        metrics=metrics_dict,
        trigger=trigger,
        latencies=latencies,
        wall_s=time.perf_counter() - t_ep0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Environment 5: RoboDojo (Isaac Sim 5.1 / Single-Arm FR3 + Robotiq 2F-85)
# ---------------------------------------------------------------------------


def run_robodojo_episode(
    ep_idx: int,
    session: robodojo_env.RoboDojoFR3Session,
    bundle: ThreeModuleBundle,
) -> dict[str, Any]:
    """Run one zero-shot RoboDojo FR3+Robotiq 2F-85 closed-loop episode."""
    cfg = bundle.cfg
    if cfg.vlm_source != "vllm":
        raise ValueError(
            "RoboDojo closed-loop evaluation requires --vlm-source vllm "
            "(oracle target masks are not exported by RoboDojo)."
        )
    if cfg.geo_source != "geo_expert":
        raise ValueError(
            "RoboDojo closed-loop evaluation requires --geo-source geo_expert."
        )
    if cfg.action_source != "geo_action":
        raise ValueError(
            "RoboDojo closed-loop evaluation currently supports --action-source geo_action."
        )

    ep_seed = int(cfg.seed) + int(ep_idx)
    case_id = f"robodojo_{cfg.task_suite}_{ep_idx:03d}_s{ep_seed}"
    task_intent = robodojo_env.infer_robodojo_task_intent(cfg.task_suite)
    max_open_w = robodojo_env.ROBODOJO_MAX_OPEN_WIDTH_M
    trigger = VlmTriggerController(
        mode=cfg.vlm_trigger,
        refresh_every=cfg.vlm_refresh_every,
        var_thresh=cfg.vlm_var_thresh,
        subgoal_thresh_m=cfg.vlm_subgoal_thresh_m,
    )
    latencies: dict[str, list[float]] = {"geo_ms": [], "vlm_ms": [], "action_ms": []}
    t_ep0 = time.perf_counter()
    err_msg: str | None = None
    prompt = cfg.task_suite
    diag: dict[str, Any] = {"task_intent": task_intent}
    verdict: dict[str, Any] = {}
    step = 0

    try:
        reset_info = session.reset_episode(ep_seed)
        prompt = str(reset_info.get("prompt") or session.prompt or cfg.task_suite)
        max_steps = (
            int(cfg.max_steps)
            if cfg.max_steps > 0
            else int(getattr(session, "max_episode_steps", 200))
        )
        diag["init_gripper_width_m"] = round(float(session.get_gripper_width_m()), 5)

        def _capture_robodojo_views(
            need_depth: bool = False,
        ) -> tuple[MultiModalFrame, MultiModalFrame]:
            ext_d, wri_d = session.capture_views(need_depth=need_depth)
            e_zero = np.zeros(ext_d["rgb"].shape[:2], dtype=bool)
            w_zero = np.zeros(wri_d["rgb"].shape[:2], dtype=bool)
            return (
                MultiModalFrame(
                    rgb=ext_d["rgb"],
                    depth_m=ext_d.get("depth_m") if need_depth else None,
                    target_mask=e_zero,
                    dest_mask=e_zero,
                    robot_mask=e_zero,
                    intrinsics=ext_d["intrinsics"],
                    cam2base_cv=ext_d["cam2base_cv"],
                ),
                MultiModalFrame(
                    rgb=wri_d["rgb"],
                    depth_m=wri_d.get("depth_m") if need_depth else None,
                    target_mask=w_zero,
                    dest_mask=w_zero,
                    robot_mask=w_zero,
                    intrinsics=wri_d["intrinsics"],
                    cam2base_cv=wri_d["cam2base_cv"],
                ),
            )

        step_obs_buf: list[tuple[np.ndarray, float, float | None]] = []

        def _exec_robodojo_chunk(
            raw_chunk: np.ndarray, exec_h: int
        ) -> tuple[int, bool]:
            nonlocal step, verdict
            cur_p_tcp, cur_r_d18 = session.get_d18_ee_pose_base()
            decoded = contract.decode_d18_ee_local_chunk(
                raw_chunk,
                anchor_d18_pos=cur_p_tcp,
                anchor_d18_rot=cur_r_d18,
                expected_horizon=int(raw_chunk.shape[0]),
            )
            assert (
                decoded.target_positions is not None
                and decoded.target_rotations is not None
            )
            h_eff = max(1, min(int(exec_h), int(raw_chunk.shape[0])))
            ran = 0
            for k in range(h_eff):
                if step >= max_steps:
                    return ran, True
                g_cmd_k = float(decoded.gripper_closedness[k])
                done, info = session.step_d18_tcp(
                    decoded.target_positions[k],
                    decoded.target_rotations[k],
                    g_cmd_k,
                )
                verdict = info
                step += 1
                ran += 1
                if k < h_eff - 1:
                    p_mid_b, _ = session.get_d18_ee_pose_base()
                    gw_mid = float(session.get_gripper_width_m())
                    step_obs_buf.append((p_mid_b, gw_mid, g_cmd_k))
                if done:
                    return ran, True
            return ran, False

        diag.update(
            _run_geo_action_chunk_loop(
                bundle=bundle,
                trigger=trigger,
                prompt=prompt,
                case_id=case_id,
                task_intent=task_intent,
                max_steps=max_steps,
                max_gripper_width_m=max_open_w,
                capture_views_fn=_capture_robodojo_views,
                get_d18_ee_pose_base_fn=session.get_d18_ee_pose_base,
                get_gripper_width_fn=lambda: float(session.get_gripper_width_m()),
                get_fallback_target_base_fn=lambda: np.zeros(3, dtype=np.float64),
                get_dest_pos_base_fn=lambda: None,
                execute_chunk_fn=_exec_robodojo_chunk,
                latencies=latencies,
                step_obs_buffer=step_obs_buf,
            )
        )
        _, verdict = session.check_success(final=True)
    except Exception as exc:  # noqa: BLE001
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"

    strict_success = bool(err_msg is None and verdict.get("strict_success") is True)
    obj_goal = bool(verdict.get("object_goal_satisfied", False))
    proc_score = verdict.get("process_score")
    diag.update(
        {
            "object_goal_satisfied": obj_goal,
            "requires_homing": bool(verdict.get("requires_homing", False)),
            "process_score": proc_score,
            "pending_checks": verdict.get("pending_checks", []),
        }
    )

    if err_msg is not None:
        bucket = "sim_or_policy_error"
        detail = err_msg
    elif strict_success:
        bucket = "success"
        detail = "success"
    elif obj_goal:
        bucket = "grasp_slip"
        detail = "robodojo_goal_met_awaiting_homing"
    elif proc_score is not None and float(proc_score) > 0.0:
        bucket = "grasp_slip"
        detail = f"robodojo_partial:{proc_score}"
    else:
        bucket = "approach_miss"
        detail = "robodojo_incomplete"

    metrics_dict: dict[str, Any] = {
        "strict_success": strict_success,
        "failure_bucket": bucket,
        "failure_detail": detail,
        "object_goal_satisfied": obj_goal,
        "process_score": proc_score,
        "steps_executed": int(step),
    }
    return _pack_episode_record(
        case_id=case_id,
        suite=cfg.task_suite,
        target_object=cfg.task_suite,
        prompt=prompt,
        metrics=metrics_dict,
        trigger=trigger,
        latencies=latencies,
        wall_s=time.perf_counter() - t_ep0,
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Aggregation, Report Assembly & CLI
# ---------------------------------------------------------------------------


def _pack_episode_record(
    *,
    case_id: str,
    suite: str,
    target_object: str,
    prompt: str,
    metrics: dict[str, Any],
    trigger: VlmTriggerController,
    latencies: dict[str, list[float]],
    wall_s: float,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    def _mean_ms(vals: list[float]) -> float | None:
        return round(float(np.mean(vals)), 3) if vals else None

    return {
        "case_id": case_id,
        "suite": suite,
        "target_object": target_object,
        "prompt": prompt,
        "metrics": metrics,
        "latency_ms": {
            "geo_ms": _mean_ms(latencies["geo_ms"]),
            "vlm_ms": _mean_ms(latencies["vlm_ms"]),
            "action_ms": _mean_ms(latencies["action_ms"]),
            "geo_samples": [round(float(v), 2) for v in latencies["geo_ms"]],
            "vlm_samples": [round(float(v), 2) for v in latencies["vlm_ms"]],
            "action_samples": [round(float(v), 2) for v in latencies["action_ms"]],
            "wall_s": round(float(wall_s), 3),
        },
        "vlm": trigger.summary(),
        "diagnostics": diagnostics,
    }


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate success rate, failure breakdown, latency, and VLM trigger stats."""
    n = len(episodes)
    if n == 0:
        return {"trials": 0, "strict_success": 0, "strict_success_rate": None}

    ok = sum(bool(ep["metrics"]["strict_success"]) for ep in episodes)
    abstain = sum(bool(ep["diagnostics"].get("abstain", False)) for ep in episodes)
    buckets = Counter(
        "abstain_no_feasible_contact"
        if ep["diagnostics"].get("abstain", False)
        else str(ep["metrics"]["failure_bucket"])
        for ep in episodes
    )
    details = Counter(
        str(ep["diagnostics"].get("abstain_reason") or "abstain_no_feasible_contact")
        if ep["diagnostics"].get("abstain", False)
        else str(ep["metrics"]["failure_detail"])
        for ep in episodes
    )

    def _lat_stats(key: str) -> dict[str, float | None]:
        all_v = [
            float(x)
            for ep in episodes
            for x in ep["latency_ms"].get(f"{key}_samples", [])
            if math.isfinite(float(x))
        ]
        if not all_v:
            return {"mean": None, "p50": None, "p95": None}
        return {
            "mean": round(float(np.mean(all_v)), 2),
            "p50": round(float(np.percentile(all_v, 50)), 2),
            "p95": round(float(np.percentile(all_v, 95)), 2),
        }

    total_vlm_calls = sum(int(ep["vlm"]["vlm_calls"]) for ep in episodes)
    total_vlm_abstain = sum(int(ep["vlm"]["vlm_abstain_count"]) for ep in episodes)
    trig_totals: Counter[str] = Counter()
    var_vals: list[float] = []
    kf_base_vals: list[float] = []
    kf_cnt_vals: list[float] = []
    for ep in episodes:
        for k, v in ep["vlm"].get("event_trigger_counts", {}).items():
            trig_totals[str(k)] += int(v)
        mv = ep["vlm"].get("mean_action_var")
        if mv is not None and math.isfinite(float(mv)):
            var_vals.append(float(mv))
        ep_diag = ep.get("diagnostics", {})
        kb = ep_diag.get("mean_kf_baseline_cm")
        if kb is not None and math.isfinite(float(kb)):
            kf_base_vals.append(float(kb))
        kc = ep_diag.get("mean_kf_count")
        if kc is not None and math.isfinite(float(kc)):
            kf_cnt_vals.append(float(kc))

    ci = contract.wilson_ci(ok, n)
    return {
        "trials": n,
        "strict_success": ok,
        "strict_success_rate": round(ok / n, 4),
        "wilson_95_ci": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
        "abstain_count": abstain,
        "abstain_rate": round(abstain / n, 4),
        "failure_buckets": dict(buckets),
        "failure_details": dict(details),
        "latency_ms": {
            "geo_ms": _lat_stats("geo"),
            "vlm_ms": _lat_stats("vlm"),
            "action_ms": _lat_stats("action"),
        },
        "vlm_calls_total": total_vlm_calls,
        "vlm_calls_per_ep": round(total_vlm_calls / n, 3),
        "vlm_abstain_total": total_vlm_abstain,
        "vlm_abstain_per_ep": round(total_vlm_abstain / n, 3),
        "event_trigger_counts": dict(trig_totals),
        "mean_action_var": round(float(np.mean(var_vals)), 8) if var_vals else None,
        "mean_kf_baseline_cm": round(float(np.mean(kf_base_vals)), 2)
        if kf_base_vals
        else None,
        "mean_kf_count": round(float(np.mean(kf_cnt_vals)), 2) if kf_cnt_vals else None,
    }


def build_report(
    cfg: ThreeModuleEvalConfig,
    bundle: ThreeModuleBundle,
    episodes: list[dict[str, Any]],
    *,
    panel_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble final structured evaluation JSON report."""
    policy_metadata: dict[str, Any] = {
        "env": cfg.env,
        "suite": cfg.suite,
        "task_suite": cfg.task_suite,
        "camera_view": cfg.camera_view,
        "robot_uid": cfg.robot_uid
        or (
            libero_robotiq_gripper.LIBERO_ROBOTIQ_UID
            if cfg.env == "libero"
            else "fr3_robotiq_2f85_wristcam"
            if cfg.env == "maniskill3"
            else robolab_env.ROBOLAB_ROBOT_UID
            if cfg.env == "robolab"
            else robodojo_env.ROBODOJO_ROBOT_UID
            if cfg.env == "robodojo"
            else "fr3_robotiq2f85"
        ),
        "panel_path": str(cfg.panel_path) if cfg.panel_path is not None else None,
        "panel_sha256": panel_sha256,
        "geo_source": cfg.geo_source,
        "geo_expert_ckpt": str(cfg.geo_expert_ckpt) if cfg.geo_expert_ckpt else None,
        "geo_expert_step": bundle.geo_expert.global_step if bundle.geo_expert else None,
        "spatial_memory": cfg.spatial_memory,
        "vlm_source": cfg.vlm_source,
        "vlm_ablation": cfg.vlm_ablation,
        "vlm_url": cfg.vlm_url,
        "vlm_model": cfg.vlm_model if cfg.vlm_source == "vllm" else None,
        "vlm_protocol": cfg.vlm_protocol,
        "vlm_trigger": cfg.vlm_trigger,
        "vlm_refresh_every": int(cfg.vlm_refresh_every),
        "vlm_var_thresh": float(cfg.vlm_var_thresh),
        "vlm_subgoal_thresh_m": float(cfg.vlm_subgoal_thresh_m),
        "uncertainty_samples": int(cfg.uncertainty_samples),
        "action_source": cfg.action_source,
        "geo_action_ckpt": str(cfg.geo_action_ckpt) if cfg.geo_action_ckpt else None,
        "geo_action_step": bundle.geo_action.global_step if bundle.geo_action else None,
        "exec_horizon": int(cfg.exec_horizon),
        "ode_steps": int(cfg.ode_steps),
        "max_points": int(cfg.max_points),
        "voxel_size_m": float(cfg.voxel_size_m),
        "target_dz_cm": float(cfg.target_dz_cm),
        "extrinsic_jitter_deg": float(cfg.extrinsic_jitter_deg),
        "extrinsic_jitter_cm": float(cfg.extrinsic_jitter_cm),
        "coarse_hover_on_empty": bool(cfg.coarse_hover_on_empty),
        "precision": cfg.precision,
        "seed": int(cfg.seed),
    }
    return {
        "schema_version": 1,
        "policy_metadata": policy_metadata,
        "summary": summarize_episodes(episodes),
        "episodes": episodes,
    }


def _resolve_suite_and_camera_view(
    env: EnvName,
    suite: str,
    task_suite: str | None,
    camera_view: str | None,
) -> tuple[str, Literal["native", "d18_aligned"]]:
    """Allow ``--suite native|d18_aligned`` shorthand as well as explicit task suite names."""
    resolved_cam: Literal["native", "d18_aligned"] = "native"
    if camera_view is not None:
        if camera_view not in ("native", "d18_aligned"):
            raise ValueError(f"Unsupported --camera-view {camera_view!r}")
        resolved_cam = camera_view  # type: ignore[assignment]

    if env in ("libero", "maniskill3") and suite in ("native", "d18_aligned"):
        resolved_cam = suite  # type: ignore[assignment]
        resolved_task = task_suite or "all"
        return resolved_task, resolved_cam

    resolved_task = task_suite or suite
    return resolved_task, resolved_cam


def run_evaluation(cfg: ThreeModuleEvalConfig, out_json: Path) -> dict[str, Any]:
    """Execute full closed-loop evaluation and write strict finite JSON report."""
    out_json_abs = out_json.expanduser().resolve()
    if cfg.geo_expert_ckpt is not None:
        cfg.geo_expert_ckpt = cfg.geo_expert_ckpt.expanduser().resolve()
    if cfg.geo_action_ckpt is not None:
        cfg.geo_action_ckpt = cfg.geo_action_ckpt.expanduser().resolve()

    if cfg.env == "robolab":
        episodes: list[dict[str, Any]] = []
        with robolab_env.RoboLabSession(cfg.task_suite, seed=cfg.seed) as session:
            bundle = build_module_bundle(cfg)
            for idx in range(int(cfg.limit)):
                rec = run_robolab_episode(idx, session, bundle)
                episodes.append(rec)
                m = rec["metrics"]
                print(
                    f"[{idx + 1:02d}/{int(cfg.limit):02d}] {rec['case_id']} ({rec['target_object']}): "
                    f"ok={m['strict_success']} bucket={m['failure_bucket']} "
                    f"sub={m.get('subtask_score')} "
                    f"geo={rec['latency_ms']['geo_ms']}ms vlm={rec['vlm']['vlm_calls']} "
                    f"act={rec['latency_ms']['action_ms']}ms ({rec['latency_ms']['wall_s']}s)",
                    flush=True,
                )
            report = build_report(cfg, bundle, episodes, panel_sha256=None)
            save_strict_json(out_json_abs, report)
        return report

    if cfg.env == "robodojo":
        episodes = []
        with robodojo_env.RoboDojoFR3Session(
            cfg.task_suite, seed=cfg.seed, enable_depth=False
        ) as session:
            bundle = build_module_bundle(cfg)
            for idx in range(int(cfg.limit)):
                rec = run_robodojo_episode(idx, session, bundle)
                episodes.append(rec)
                m = rec["metrics"]
                print(
                    f"[{idx + 1:02d}/{int(cfg.limit):02d}] {rec['case_id']} ({rec['target_object']}): "
                    f"ok={m['strict_success']} bucket={m['failure_bucket']} "
                    f"goal={m.get('object_goal_satisfied')} "
                    f"geo={rec['latency_ms']['geo_ms']}ms vlm={rec['vlm']['vlm_calls']} "
                    f"act={rec['latency_ms']['action_ms']}ms ({rec['latency_ms']['wall_s']}s)",
                    flush=True,
                )
            report = build_report(cfg, bundle, episodes, panel_sha256=None)
            save_strict_json(out_json_abs, report)
        return report

    bundle = build_module_bundle(cfg)
    episodes = []
    panel_sha: str | None = None

    if cfg.env in ("libero", "maniskill3"):
        panel_path = cfg.panel_path or (
            g3d.DEFAULT_LIBERO_PANEL if cfg.env == "libero" else g3d.DEFAULT_MS3_PANEL
        )
        cfg.panel_path = panel_path
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
        panel_sha = contract.verify_panel_digest(panel, expected_env=cfg.env)
        if cfg.task_suite == "all":
            cases = list(panel["cases"])[: int(cfg.limit)]
        else:
            cases = [c for c in panel["cases"] if c["suite"] == cfg.task_suite][
                : int(cfg.limit)
            ]
        for idx, case in enumerate(cases):
            rec = (
                run_libero_episode(case, bundle)
                if cfg.env == "libero"
                else run_maniskill_episode(case, bundle)
            )
            episodes.append(rec)
            m = rec["metrics"]
            print(
                f"[{idx + 1:02d}/{len(cases):02d}] {rec['case_id']} ({rec['target_object']}): "
                f"ok={m['strict_success']} bucket={m['failure_bucket']} "
                f"geo={rec['latency_ms']['geo_ms']}ms vlm={rec['vlm']['vlm_calls']} "
                f"act={rec['latency_ms']['action_ms']}ms ({rec['latency_ms']['wall_s']}s)",
                flush=True,
            )
    else:
        for idx in range(int(cfg.limit)):
            rec = run_mujoco_dp_episode(idx, bundle)
            episodes.append(rec)
            m = rec["metrics"]
            print(
                f"[{idx + 1:02d}/{int(cfg.limit):02d}] {rec['case_id']} ({rec['target_object']}): "
                f"ok={m['strict_success']} bucket={m['failure_bucket']} "
                f"geo={rec['latency_ms']['geo_ms']}ms vlm={rec['vlm']['vlm_calls']} "
                f"act={rec['latency_ms']['action_ms']}ms ({rec['latency_ms']['wall_s']}s)",
                flush=True,
            )

    report = build_report(cfg, bundle, episodes, panel_sha256=panel_sha)
    save_strict_json(out_json_abs, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for 3-Module Decoupled 3D closed-loop evaluation."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--env",
        choices=("libero", "maniskill3", "mujoco_dp", "robolab", "robodojo"),
        required=True,
    )
    ap.add_argument(
        "--suite",
        type=str,
        required=True,
        help=(
            "libero: libero_spatial|libero_object|d18_aligned|native; "
            "maniskill3: single_cube|multi_object_daily|native|d18_aligned; "
            "mujoco_dp: pick_d16|pnp_general|stacking_blocks|drawer_open_close|push_to_target|rim_grasp_pick; "
            "robolab: RoboLab task class name (e.g., GrabABagelTask, PickOrangeObjectTask, BananaInBowlTask); "
            "robodojo: RoboDojo task name (e.g., general_pickup, stack_blocks, stack_bowls)"
        ),
    )
    ap.add_argument("--task-suite", type=str, default=None)
    ap.add_argument("--camera-view", choices=("native", "d18_aligned"), default=None)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--robot-uid", type=str, default=None)
    ap.add_argument("--target-dz-cm", type=float, default=0.0)
    ap.add_argument("--extrinsic-jitter-deg", type=float, default=0.0)
    ap.add_argument("--extrinsic-jitter-cm", type=float, default=0.0)

    ap.add_argument("--geo-source", choices=("oracle", "geo_expert"), default="oracle")
    ap.add_argument("--geo-expert-ckpt", type=Path, default=None)
    ap.add_argument("--dinov2-model-path", type=str, default=None)
    ap.add_argument(
        "--spatial-memory",
        choices=("off", "parallax_kf", "multi_kf", "base_occ"),
        default="off",
        help="Motion-time 3D spatial memory mode for GeoExpert closed-loop rollouts.",
    )

    ap.add_argument(
        "--vlm-source", choices=("oracle_mask", "vllm"), default="oracle_mask"
    )
    ap.add_argument(
        "--vlm-ablation",
        choices=(
            "none",
            "oracle_tight_box",
            "oracle_source_live_dest",
            "live_source_oracle_dest",
        ),
        default="none",
        help="Controlled causal-attribution overrides isolating 2D bbox bleed vs source/dest grounding.",
    )
    ap.add_argument("--vlm-url", type=str, default=None)
    ap.add_argument("--vlm-model", type=str, default="qwen3.5")
    ap.add_argument(
        "--vlm-protocol",
        choices=("ext_only", "wrist_abstain_ext", "dual_view"),
        default="wrist_abstain_ext",
    )
    ap.add_argument(
        "--vlm-trigger",
        choices=("initial_only", "periodic", "event_uncertainty"),
        default="event_uncertainty",
    )
    ap.add_argument("--vlm-refresh-every", type=int, default=4)
    ap.add_argument("--vlm-var-thresh", type=float, default=0.0004)
    ap.add_argument("--vlm-subgoal-thresh-m", type=float, default=0.02)
    ap.add_argument("--vlm-timeout-s", type=float, default=30.0)
    ap.add_argument("--uncertainty-samples", type=int, default=4)

    ap.add_argument(
        "--action-source",
        choices=("contact_planner", "geo_action"),
        default="contact_planner",
    )
    ap.add_argument("--geo-action-ckpt", type=Path, default=None)
    ap.add_argument("--exec-horizon", type=int, default=4)
    ap.add_argument("--ode-steps", type=int, default=10)
    ap.add_argument("--max-points", type=int, default=2048)
    ap.add_argument("--voxel-size-m", type=float, default=0.005)
    ap.add_argument("--lateral-shift-m", type=float, default=0.06)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--coarse-hover-on-empty",
        action="store_true",
        help="When geo_source='geo_expert' sees <20 active surfels at t=0, perform one zero-GT calibrated-ray coarse approach into the 5 mm fine box before handing off to GeoAction.",
    )
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the unified 3-Module Decoupled 3D closed-loop evaluator."""
    args = parse_args(argv)
    task_suite, cam_view = _resolve_suite_and_camera_view(
        args.env, args.suite, args.task_suite, args.camera_view
    )
    cfg = ThreeModuleEvalConfig(
        env=args.env,
        suite=args.suite,
        task_suite=task_suite,
        camera_view=cam_view,
        robot_uid=args.robot_uid,
        panel_path=args.panel,
        limit=int(args.limit),
        seed=int(args.seed),
        target_dz_cm=float(args.target_dz_cm),
        extrinsic_jitter_deg=float(args.extrinsic_jitter_deg),
        extrinsic_jitter_cm=float(args.extrinsic_jitter_cm),
        geo_source=args.geo_source,
        geo_expert_ckpt=args.geo_expert_ckpt,
        dinov2_model_path=args.dinov2_model_path,
        spatial_memory=args.spatial_memory,
        vlm_source=args.vlm_source,
        vlm_ablation=args.vlm_ablation,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        vlm_protocol=args.vlm_protocol,
        vlm_trigger=args.vlm_trigger,
        vlm_refresh_every=int(args.vlm_refresh_every),
        vlm_var_thresh=float(args.vlm_var_thresh),
        vlm_subgoal_thresh_m=float(args.vlm_subgoal_thresh_m),
        vlm_timeout_s=float(args.vlm_timeout_s),
        uncertainty_samples=int(args.uncertainty_samples),
        action_source=args.action_source,
        geo_action_ckpt=args.geo_action_ckpt,
        exec_horizon=int(args.exec_horizon),
        ode_steps=int(args.ode_steps),
        max_points=int(args.max_points),
        voxel_size_m=float(args.voxel_size_m),
        lateral_shift_m=float(args.lateral_shift_m),
        max_steps=int(args.max_steps),
        coarse_hover_on_empty=bool(args.coarse_hover_on_empty),
        precision=args.precision,
        device=args.device,
    )
    report = run_evaluation(cfg, args.out_json)
    print(
        json.dumps(_sanitize_for_json(report["summary"]), indent=2, allow_nan=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
