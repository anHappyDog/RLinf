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

"""Full anti-cheat Stage 1 V2 evaluator (2-level oracle, NFE curve, counterfactuals, audit)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.dynamics3d.v2.dataset_v2 import (  # noqa: E402
    Stage1V2Dataset,
    _load_episode_arrays,
    _rotate_z,
    collate_stage1_v2,
    prepare_gpu_batch,
    quat_wxyz_to_rotmat_torch,
    strip_supervision_keys,
)
from rlinf.models.embodiment.dynamics3d.v2.metrics_v2 import (  # noqa: E402
    EVAL_SPLITS_V2,
    SPLIT_TO_COND_MODE,
    SplitMetricsTrackerV2,
    apply_matched_rigid_ee_perturbation,
    compute_counterfactual_metrics_v2,
    kabsch_se3,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (  # noqa: E402
    ORACLE_MODES,
    Stage1V2Config,
    Stage1V2Dynamics,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import (  # noqa: E402
    COND_INTERVENTIONAL,
    COND_OBSERVATIONAL,
    NUM_EE_PTS,
)

_SLICE_KEYS: tuple[str, ...] = (
    "cond_mode",
    "query_pts",
    "query_pts_future",
    "query_obj_id",
    "query_link_id",
    "query_valid",
    "query_valid_future",
    "query_vis_future",
    "query_prev_delta",
    "query_prev_valid",
    "ee_pts_obs",
    "ee_valid_obs",
    "ee_pts_cmd_future",
    "ee_valid_cmd_future",
    "ee_pts_obs_future",
    "ee_valid_obs_future",
    "hidden_locked",
    "timestep",
    "contact_flag",
    "t_contact",
    "episode_id",
    "interaction_type",
    "submode",
)


@contextlib.contextmanager
def _oracle_eval_context(model: Stage1V2Dynamics, oracle_mode: str) -> Iterator[None]:
    """Temporarily set eval oracle mode on ``model.config``."""
    prev_oracle = model.config.oracle_mode
    model.config.oracle_mode = oracle_mode
    try:
        yield
    finally:
        model.config.oracle_mode = prev_oracle


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_model_from_ckpt(
    ckpt_path: Path, device: torch.device, *, use_ema: bool = True
) -> tuple[Stage1V2Dynamics, Stage1V2Config, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Stage1V2Config.from_dict(ckpt["config"])
    model = Stage1V2Dynamics(cfg)
    used_ema = bool(use_ema and ckpt.get("ema_state_dict"))
    raw_sd = (
        ckpt["ema_state_dict"]
        if used_ema
        else (ckpt["model"] if "model" in ckpt else ckpt)
    )
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        name = k
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod.", "core."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    changed = True
        cleaned[name] = v
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    train_meta = dict(ckpt.get("train_meta", {}))
    train_meta["used_ema"] = used_ema
    return model, cfg, train_meta


def _resolve_splits(data_dir: Path, splits_arg: str) -> list[str]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    avail: dict[str, list[str]] = manifest.get("splits", {})
    if splits_arg.strip().lower() == "auto":
        chosen = [s for s in sorted(avail) if s != "train" and avail[s]]
        if not chosen:
            chosen = [s for s in sorted(avail) if avail[s]]
        return chosen
    requested = [s.strip() for s in splits_arg.split(",") if s.strip()]
    for s in requested:
        if s not in avail:
            raise KeyError(
                f"Split {s!r} not in {data_dir / 'manifest.json'}; available={sorted(avail)}"
            )
    return requested


def _build_world_metrics_batch(gpu_batch: dict[str, Any]) -> dict[str, Any]:
    """Assemble world-coordinate batch dict expected by ``SplitMetricsTrackerV2``."""
    q_val_f = gpu_batch["query_valid_future"]
    q_vis_f = gpu_batch["query_vis_future"]
    q_sup = gpu_batch.get("query_sup_mask")
    if q_sup is not None:
        q_val_f = q_val_f & q_sup[:, :, None]
        q_vis_f = q_vis_f & q_sup[:, :, None]
    return {
        "cond_mode": gpu_batch["cond_mode"],
        "query_pts": gpu_batch["query_pts_world"],
        "query_pts_future": gpu_batch["query_pts_future_world"],
        "query_obj_id": gpu_batch["query_obj_id"],
        "query_link_id": gpu_batch["query_link_id"],
        "query_valid": gpu_batch["query_valid"],
        "query_valid_future": q_val_f,
        "query_vis_future": q_vis_f,
        "query_prev_delta": gpu_batch["query_prev_delta_world"],
        "query_prev_valid": gpu_batch["query_prev_valid"],
        "ee_pts_obs": gpu_batch["ee_pts_obs_world"],
        "ee_valid_obs": gpu_batch["ee_valid_obs"],
        "ee_pts_cmd_future": gpu_batch["ee_pts_cmd_future_world"],
        "ee_valid_cmd_future": gpu_batch["ee_valid_cmd_future"],
        "ee_pts_obs_future": gpu_batch["ee_pts_obs_future_world"],
        "ee_valid_obs_future": gpu_batch["ee_valid_obs_future_world"],
        "hidden_locked": gpu_batch["hidden_locked"],
        "timestep": gpu_batch["timestep"],
        "contact_flag": gpu_batch["contact_flag"],
        "t_contact": gpu_batch["t_contact"],
        "episode_id": gpu_batch["episode_id"],
        "interaction_type": gpu_batch["interaction_type"],
        "submode": gpu_batch["submode"],
    }


def _slice_batch(batch: dict[str, Any], idx: torch.Tensor) -> dict[str, Any]:
    idx_list = idx.detach().cpu().tolist()
    sub: dict[str, Any] = {}
    for k in _SLICE_KEYS:
        if k not in batch:
            continue
        v = batch[k]
        if isinstance(v, torch.Tensor):
            sub[k] = v[idx]
        elif isinstance(v, list):
            sub[k] = [v[i] for i in idx_list]
        else:
            sub[k] = v
    return sub


def _propagate_alt_future_gt(
    q_w: torch.Tensor,
    q_obj: torch.Tensor,
    q_val: torch.Tensor,
    body_poses_t: torch.Tensor,
    body_poses_fut_alt: torch.Tensor,
    body_valid: torch.Tensor,
) -> torch.Tensor:
    """Propagate identical material points ``q_w`` via alternative arm's ``SE(3)`` poses."""
    hor = body_poses_fut_alt.shape[1]
    m_max = body_poses_t.shape[1]
    b_idx = (q_obj - 1).clamp(0, max(m_max - 1, 0))
    is_dyn = (q_obj >= 1) & (q_obj <= m_max) & body_valid.gather(1, b_idx)

    b_idx7 = b_idx.unsqueeze(-1).expand(-1, -1, 7)
    pose_t = body_poses_t.gather(1, b_idx7)
    p_t, r_t = pose_t[..., :3], quat_wxyz_to_rotmat_torch(pose_t[..., 3:7])
    q_body = torch.einsum("bqij,bqi->bqj", r_t, q_w - p_t)

    b_idx_h7 = b_idx[:, None, :, None].expand(-1, hor, -1, 7)
    pose_f = body_poses_fut_alt.gather(2, b_idx_h7).transpose(1, 2)
    p_f, r_f = pose_f[..., :3], quat_wxyz_to_rotmat_torch(pose_f[..., 3:7])
    y_dyn = torch.einsum("bqhij,bqj->bqhi", r_f, q_body) + p_f
    y_all = torch.where(
        is_dyn[:, :, None, None], y_dyn, q_w[:, :, None, :].expand(-1, -1, hor, -1)
    )
    return torch.where(q_val[:, :, None, None], y_all, 0.0)


def _find_paired_episodes(
    data_dir: Path, split: str, max_episodes: int
) -> list[tuple[int, str, Path, Path]]:
    """Return list of ``(pair_id, pair_kind, arm0_path, arm1_path)`` for a paired split."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    rel_paths = list(manifest.get("splits", {}).get(split, []))
    if max_episodes > 0:
        rel_paths = rel_paths[:max_episodes]
    rec_by_path = {
        str(r["path"]): r for r in manifest.get("episodes", []) if "path" in r
    }
    by_pair: dict[int, dict[int, tuple[str, Path]]] = defaultdict(dict)
    for rel in rel_paths:
        rec = rec_by_path.get(rel)
        if rec is None:
            continue
        pid = int(rec.get("pair_id", -1))
        arm = int(rec.get("pair_arm", -1))
        if pid >= 0 and arm in (0, 1):
            by_pair[pid][arm] = (str(rec.get("pair_kind", "")), data_dir / rel)

    pairs: list[tuple[int, str, Path, Path]] = []
    for pid in sorted(by_pair):
        arms = by_pair[pid]
        if 0 in arms and 1 in arms:
            pairs.append((pid, arms[0][0], arms[0][1], arms[1][1]))
    return pairs


# Strictly action-varying twin kinds (hidden-physics locked/slip are audited separately).
_ACTION_CF_KINDS: frozenset[str] = frozenset(
    {"grasp_hold_vs_release", "push_vs_hover", "left_vs_right"}
)
_EE_HIST_IDENTICAL_TOL_M: float = 0.005


def _evaluate_paired_counterfactuals(
    model: Stage1V2Dynamics,
    cfg: Stage1V2Config,
    pairs: list[tuple[int, str, Path, Path]],
    device: torch.device,
    *,
    degradation_mode: str,
    oracle_mode: str,
    nfe: int,
    num_samples: int = 1,
    origin_mode: str,
    workspace_anchor: tuple[float, float, float],
    num_queries: int,
    num_scene_pts: int,
    batch_size: int,
    window_stride: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Run zero-teleport action counterfactuals & matched-norm rigid-noise evaluation.

    - Restricts ``overall`` strictly to action-varying pairs (``grasp_hold_vs_release``,
      ``push_vs_hover``, ``left_vs_right``); hidden-physics twins (``locked_vs_unlocked``,
      ``lift_vs_slip``) are excluded so ``gt_future_boundary`` never contaminates ``E_cf``.
    - Enforces strictly pre-divergence object history (``< 1 mm`` across ``[t-L+1..t]``)
      and non-trivial future object divergence (``> 5 mm``).
    - Separates ``do_future_only`` (identical ``ee_hist <= 5 mm``, swap future ``U_B`` only)
      from ``do_agent_traj`` (``ee_hist > 5 mm`` e.g. ``left_vs_right``, coherent swap of
      ``(ee_hist_B, ee_future_B)`` on shared ``scene_mem`` with zero EE teleport).
    """
    l_len, hor = cfg.hist_len, cfg.horizon
    win_records: list[dict[str, Any]] = []
    skipped_hidden_phys = 0
    for pid, pkind, path_a, path_b in pairs:
        if pkind not in _ACTION_CF_KINDS:
            skipped_hidden_phys += 1
            continue
        ep_a = _load_episode_arrays(path_a, need_depth_seg=True)
        ep_b = _load_episode_arrays(path_b, need_depth_seg=False)
        t_len = min(ep_a["body_poses"].shape[0], ep_b["body_poses"].shape[0])
        t_min = 0 if t_len < l_len + hor else l_len - 1
        t_max = t_len - hor - 1
        for t in range(t_min, t_max + 1, window_stride):
            if ep_a["body_poses"][t].shape != ep_b["body_poses"][t].shape:
                continue
            hist_idx = [max(0, t - (l_len - 1 - i)) for i in range(l_len)]
            fut_idx = [t + 1 + h for h in range(hor)]
            # 1) Strictly identical object pose (pos < 1 mm & rot < 1 deg) across history.
            bp_hist_diff = float(
                np.abs(
                    ep_a["body_poses"][hist_idx, :, :3]
                    - ep_b["body_poses"][hist_idx, :, :3]
                ).max()
            )
            if bp_hist_diff >= 1e-3:
                continue
            q_dot = np.abs(
                (
                    ep_a["body_poses"][hist_idx, :, 3:7]
                    * ep_b["body_poses"][hist_idx, :, 3:7]
                ).sum(axis=-1)
            ).clip(0.0, 1.0)
            if float(np.degrees(2.0 * np.arccos(q_dot)).max()) >= 1.0:
                continue
            # 2) Non-trivial future physical effect (> 5 mm) so dead pre-contact frames don't dilute E_cf.
            bp_fut_diff = float(
                np.linalg.norm(
                    ep_a["body_poses"][fut_idx, :, :3]
                    - ep_b["body_poses"][fut_idx, :, :3],
                    axis=-1,
                ).max()
            )
            if bp_fut_diff <= 0.005:
                continue
            # 3) Non-trivial future action/boundary divergence (>= 2 mm).
            use_obs_b = oracle_mode != "cmd_only"
            ee_key = "ee_pts_obs" if use_obs_b else "ee_pts_cmd"
            cmd_diff = float(
                np.linalg.norm(
                    ep_a[ee_key][fut_idx] - ep_b[ee_key][fut_idx], axis=-1
                ).max()
            )
            if cmd_diff < 0.002:
                continue

            ee_hist_diff = float(
                np.linalg.norm(
                    ep_a["ee_pts_obs"][hist_idx] - ep_b["ee_pts_obs"][hist_idx], axis=-1
                ).max()
            )
            protocol = (
                "do_future_only"
                if ee_hist_diff <= _EE_HIST_IDENTICAL_TOL_M
                else "do_agent_traj"
            )
            prev_t = max(0, t - 1)
            raw_a: dict[str, Any] = {
                "depth_hist": np.ascontiguousarray(ep_a["depth_0p1mm"][hist_idx]),
                "seg_hist": np.ascontiguousarray(ep_a["seg_id"][hist_idx]),
                "cam_K": np.ascontiguousarray(ep_a["cam_K"]),
                "cam2world_hist": np.ascontiguousarray(ep_a["cam2world"][hist_idx]),
                "body_poses_t": np.ascontiguousarray(ep_a["body_poses"][t]),
                "body_poses_prev": np.ascontiguousarray(ep_a["body_poses"][prev_t]),
                "body_poses_fut": np.ascontiguousarray(ep_a["body_poses"][fut_idx]),
                "has_prev": np.bool_(t > 0),
                "ee_pts_hist": np.ascontiguousarray(ep_a["ee_pts_obs"][hist_idx]),
                "ee_normals_hist": np.ascontiguousarray(
                    ep_a["ee_normals_obs"][hist_idx]
                ),
                "ee_radii_hist": np.ascontiguousarray(ep_a["ee_radii_obs"][hist_idx]),
                "ee_valid_hist": np.ascontiguousarray(ep_a["ee_valid_obs"][hist_idx]),
                "ee_pts_cmd_hist": np.ascontiguousarray(ep_a["ee_pts_cmd"][hist_idx]),
                "ee_pts_cmd_future": np.ascontiguousarray(ep_a["ee_pts_cmd"][fut_idx]),
                "ee_normals_cmd_future": np.ascontiguousarray(
                    ep_a["ee_normals_cmd"][fut_idx]
                ),
                "ee_radii_cmd_future": np.ascontiguousarray(
                    ep_a["ee_radii_cmd"][fut_idx]
                ),
                "ee_valid_cmd_future": np.ascontiguousarray(
                    ep_a["ee_valid_cmd"][fut_idx]
                ),
                "ee_pts_obs_future": np.ascontiguousarray(ep_a["ee_pts_obs"][fut_idx]),
                "ee_normals_obs_future": np.ascontiguousarray(
                    ep_a["ee_normals_obs"][fut_idx]
                ),
                "ee_radii_obs_future": np.ascontiguousarray(
                    ep_a["ee_radii_obs"][fut_idx]
                ),
                "ee_valid_obs_future": np.ascontiguousarray(
                    ep_a["ee_valid_obs"][fut_idx]
                ),
                "cond_mode": np.int64(ep_a["cond_mode"]),
                "dt_s": np.float32(ep_a["dt_s"]),
                "is_real_obs": np.bool_(ep_a["is_real_obs"]),
                "episode_id": np.int64(pid),
                "timestep": np.int64(t),
                "hidden_locked": np.bool_(ep_a["hidden_locked"]),
                "contact_flag": np.bool_(ep_a["contact_ee"][t]),
                "t_contact": np.float32(ep_a["t_contact"]),
                "interaction_type": np.int64(ep_a["interaction_type"]),
                "submode": ep_a["submode"],
                "pair_id": np.int64(pid),
                "pair_kind": pkind,
                "pair_arm": np.int64(0),
            }
            win_records.append(
                {
                    "raw_a": raw_a,
                    "body_poses_fut_b": np.ascontiguousarray(
                        ep_b["body_poses"][fut_idx]
                    ),
                    "ee_pts_hist_b": np.ascontiguousarray(ep_b["ee_pts_obs"][hist_idx]),
                    "ee_nrm_hist_b": np.ascontiguousarray(
                        ep_b["ee_normals_obs"][hist_idx]
                    ),
                    "ee_rad_hist_b": np.ascontiguousarray(
                        ep_b["ee_radii_obs"][hist_idx]
                    ),
                    "ee_val_hist_b": np.ascontiguousarray(
                        ep_b["ee_valid_obs"][hist_idx]
                    ),
                    "ee_pts_cmd_hist_b": np.ascontiguousarray(
                        ep_b["ee_pts_cmd"][hist_idx]
                    ),
                    "ee_pts_cmd_fut_b": np.ascontiguousarray(
                        ep_b["ee_pts_cmd"][fut_idx]
                    ),
                    "ee_nrm_cmd_fut_b": np.ascontiguousarray(
                        ep_b["ee_normals_cmd"][fut_idx]
                    ),
                    "ee_rad_cmd_fut_b": np.ascontiguousarray(
                        ep_b["ee_radii_cmd"][fut_idx]
                    ),
                    "ee_val_cmd_fut_b": np.ascontiguousarray(
                        ep_b["ee_valid_cmd"][fut_idx]
                    ),
                    "ee_pts_obs_fut_b": np.ascontiguousarray(
                        ep_b["ee_pts_obs"][fut_idx]
                    ),
                    "ee_nrm_obs_fut_b": np.ascontiguousarray(
                        ep_b["ee_normals_obs"][fut_idx]
                    ),
                    "ee_rad_obs_fut_b": np.ascontiguousarray(
                        ep_b["ee_radii_obs"][fut_idx]
                    ),
                    "ee_val_obs_fut_b": np.ascontiguousarray(
                        ep_b["ee_valid_obs"][fut_idx]
                    ),
                    "pair_id": pid,
                    "pair_kind": pkind,
                    "protocol": protocol,
                }
            )

    if not win_records:
        return {
            "num_windows": 0,
            "num_pairs": 0,
            "skipped_hidden_phys_pairs": skipped_hidden_phys,
        }

    pred_a_all, pred_b_all, pred_na_all, pred_nb_all = [], [], [], []
    pred_a_k1_all, pred_b_k1_all, pred_na_k1_all, pred_nb_k1_all = [], [], [], []
    gt_a_all, gt_b_all, mask_all = [], [], []
    pids_all: list[int] = []
    pkinds_all: list[str] = []
    protos_all: list[str] = []
    eff_k = 1 if cfg.objective == "det" else max(1, int(num_samples))

    with _oracle_eval_context(model, oracle_mode), torch.inference_mode():
        for start in range(0, len(win_records), batch_size):
            chunk = win_records[start : start + batch_size]
            raw_batch = collate_stage1_v2([r["raw_a"] for r in chunk])
            gpu_a = prepare_gpu_batch(
                raw_batch,
                device,
                encoder_type=cfg.encoder_type,
                degradation_mode=degradation_mode,
                augment_yaw=False,
                training=False,
                oracle_mode=oracle_mode,
                origin_mode=origin_mode,
                workspace_anchor=workspace_anchor,
                num_queries=num_queries,
                num_scene_pts=num_scene_pts,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                query_from_clean=True,
                rng_seed=seed + 7919 + start,
            )

            bsz = len(chunk)
            m_max = raw_batch["body_poses_t"].shape[1]
            bp_fut_b = np.zeros((bsz, hor, m_max, 7), dtype=np.float32)
            bp_fut_b[..., 3] = 1.0
            for i, r in enumerate(chunk):
                m = r["body_poses_fut_b"].shape[1]
                bp_fut_b[i, :, :m] = r["body_poses_fut_b"]

            q_w = gpu_a["query_pts_world"]
            gt_a_w = gpu_a["query_pts_future_world"] - q_w[:, :, None, :]
            y_b_w = _propagate_alt_future_gt(
                q_w,
                gpu_a["query_obj_id"],
                gpu_a["query_valid"],
                raw_batch["body_poses_t"].to(device=device, dtype=torch.float32),
                torch.from_numpy(bp_fut_b).to(device=device, dtype=torch.float32),
                raw_batch["body_valid"].to(device=device, dtype=torch.bool),
            )
            gt_b_w = y_b_w - q_w[:, :, None, :]

            origin_w = gpu_a["frame_origin_w"]
            yaw = gpu_a["frame_yaw"]
            model_a = strip_supervision_keys(gpu_a, oracle_mode)

            # Build arm B boundary override in arm A's local scene-anchored frame.
            def _to_local_ee(
                pts_key: str,
                nrm_key: str,
                rad_key: str,
                val_key: str,
                t_steps: int,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                p_w = torch.from_numpy(
                    np.stack([r[pts_key] for r in chunk], axis=0)
                ).to(device=device, dtype=torch.float32)
                n_w = torch.from_numpy(
                    np.stack([r[nrm_key] for r in chunk], axis=0)
                ).to(device=device, dtype=torch.float32)
                rd = torch.from_numpy(np.stack([r[rad_key] for r in chunk], axis=0)).to(
                    device=device, dtype=torch.float32
                )
                vl = torch.from_numpy(np.stack([r[val_key] for r in chunk], axis=0)).to(
                    device=device, dtype=torch.bool
                )
                if vl.ndim == 2:
                    vl = vl.unsqueeze(-1).expand(bsz, t_steps, NUM_EE_PTS)
                p_l = (
                    _rotate_z(p_w - origin_w[:, None, None, :], yaw)
                    * vl[..., None].float()
                )
                n_l = _rotate_z(n_w, yaw) * vl[..., None].float()
                return p_l, n_l, rd * vl.float(), vl

            cmd_b_p, cmd_b_n, cmd_b_r, cmd_b_v = _to_local_ee(
                "ee_pts_cmd_fut_b",
                "ee_nrm_cmd_fut_b",
                "ee_rad_cmd_fut_b",
                "ee_val_cmd_fut_b",
                hor,
            )
            model_b = dict(model_a)
            model_b["ee_pts_cmd_future"] = cmd_b_p
            model_b["ee_normals_cmd_future"] = cmd_b_n
            model_b["ee_radii_cmd_future"] = cmd_b_r
            model_b["ee_valid_cmd_future"] = cmd_b_v

            # For do_agent_traj windows (e.g. left_vs_right), coherently swap Arm B's
            # ee_hist as well so there is ZERO artificial 40 mm EE teleport at t -> t+1.
            swap_hist = torch.tensor(
                [r["protocol"] == "do_agent_traj" for r in chunk],
                device=device,
                dtype=torch.bool,
            )
            if swap_hist.any():
                hb_p, hb_n, hb_r, hb_v = _to_local_ee(
                    "ee_pts_hist_b",
                    "ee_nrm_hist_b",
                    "ee_rad_hist_b",
                    "ee_val_hist_b",
                    l_len,
                )
                cmd_hb_w = torch.from_numpy(
                    np.stack([r["ee_pts_cmd_hist_b"] for r in chunk], axis=0)
                ).to(device=device, dtype=torch.float32)
                cmd_hb_l = (
                    _rotate_z(cmd_hb_w - origin_w[:, None, None, :], yaw)
                    * hb_v[..., None].float()
                )
                m4 = swap_hist[:, None, None, None]
                m3 = swap_hist[:, None, None]
                model_b["ee_pts_hist"] = torch.where(m4, hb_p, model_a["ee_pts_hist"])
                model_b["ee_normals_hist"] = torch.where(
                    m4, hb_n, model_a["ee_normals_hist"]
                )
                model_b["ee_radii_hist"] = torch.where(
                    m3, hb_r, model_a["ee_radii_hist"]
                )
                model_b["ee_valid_hist"] = torch.where(
                    m3, hb_v, model_a["ee_valid_hist"]
                )
                model_b["ee_pts_cmd_hist"] = torch.where(
                    m4, cmd_hb_l, model_a["ee_pts_cmd_hist"]
                )
                model_b["ee_pts_obs"] = model_b["ee_pts_hist"][:, -1]
                model_b["ee_normals_obs"] = model_b["ee_normals_hist"][:, -1]
                model_b["ee_radii_obs"] = model_b["ee_radii_hist"][:, -1]
                model_b["ee_valid_obs"] = model_b["ee_valid_hist"][:, -1]

            def _fit_and_apply_rigid_seq(
                src_seq: torch.Tensor,
                dst_seq: torch.Tensor,
                nrm_seq: torch.Tensor,
                val_seq: torch.Tensor,
                extra_pts: torch.Tensor | None = None,
                extra_nrm: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                """Rotate normals (and optionally apply identical SE(3) to obs) per (b, t)."""
                b_n, t_n = src_seq.shape[:2]
                out_nrm = nrm_seq.clone()
                out_ep = extra_pts.clone() if extra_pts is not None else None
                out_en = extra_nrm.clone() if extra_nrm is not None else None
                for bi in range(b_n):
                    for ti in range(t_n):
                        vm = val_seq[bi, ti]
                        if int(vm.sum().item()) < 3:
                            continue
                        rot, tr = kabsch_se3(src_seq[bi, ti, vm], dst_seq[bi, ti, vm])
                        out_nrm[bi, ti] = nrm_seq[bi, ti] @ rot.transpose(0, 1)
                        if out_ep is not None:
                            out_ep[bi, ti] = (
                                extra_pts[bi, ti] @ rot.transpose(0, 1) + tr
                            )
                        if out_en is not None:
                            out_en[bi, ti] = extra_nrm[bi, ti] @ rot.transpose(0, 1)
                return out_nrm, out_ep, out_en

            if oracle_mode != "cmd_only":
                obs_b_p, obs_b_n, obs_b_r, obs_b_v = _to_local_ee(
                    "ee_pts_obs_fut_b",
                    "ee_nrm_obs_fut_b",
                    "ee_rad_obs_fut_b",
                    "ee_val_obs_fut_b",
                    hor,
                )
                model_b["ee_pts_obs_future"] = obs_b_p
                model_b["ee_normals_obs_future"] = obs_b_n
                model_b["ee_radii_obs_future"] = obs_b_r
                model_b["ee_valid_obs_future"] = obs_b_v

            # Construct bidirectional matched-norm coherent rigid noise for BOTH A and B:
            # - Under oracle_mode != "cmd_only", match ||obs_B - obs_A||_F (never oversized cmd_B!).
            # - On do_agent_traj, perturb (ee_hist, ee_future) coherently to avoid t->t+1 teleport.
            use_obs_norm = oracle_mode != "cmd_only"
            ref_fut_a = (
                model_a["ee_pts_obs_future"]
                if use_obs_norm
                else model_a["ee_pts_cmd_future"]
            )
            ref_fut_b = obs_b_p if use_obs_norm else cmd_b_p
            fut_v = (
                (model_a["ee_valid_obs_future"] & obs_b_v)
                if use_obs_norm
                else (model_a["ee_valid_cmd_future"] & cmd_b_v)
            )

            def _build_noise_batch(
                src_m: dict[str, Any],
                ref_src: torch.Tensor,
                ref_dst: torch.Tensor,
                dst_hist: torch.Tensor,
                dst_hist_val: torch.Tensor,
                noise_seed_i: int,
            ) -> dict[str, Any]:
                out_m = dict(src_m)
                nf_only = apply_matched_rigid_ee_perturbation(
                    ref_src, ref_dst, ee_valid=fut_v, seed=noise_seed_i
                )
                if swap_hist.any():
                    seq_s = torch.cat((src_m["ee_pts_hist"], ref_src), dim=1)
                    seq_d = torch.cat((dst_hist, ref_dst), dim=1)
                    seq_v = torch.cat(
                        (src_m["ee_valid_hist"] & dst_hist_val, fut_v), dim=1
                    )
                    seq_n = apply_matched_rigid_ee_perturbation(
                        seq_s, seq_d, ee_valid=seq_v, seed=noise_seed_i
                    )
                    m4 = swap_hist[:, None, None, None]
                    nh_p = torch.where(m4, seq_n[:, :l_len], src_m["ee_pts_hist"])
                    nf_p = torch.where(m4, seq_n[:, l_len:], nf_only)
                    nh_nrm, nc_h_p, _ = _fit_and_apply_rigid_seq(
                        src_m["ee_pts_hist"],
                        nh_p,
                        src_m["ee_normals_hist"],
                        src_m["ee_valid_hist"],
                        extra_pts=src_m["ee_pts_cmd_hist"],
                    )
                    out_m["ee_pts_hist"] = nh_p
                    out_m["ee_normals_hist"] = torch.where(
                        m4, nh_nrm, src_m["ee_normals_hist"]
                    )
                    assert nc_h_p is not None
                    out_m["ee_pts_cmd_hist"] = torch.where(
                        m4, nc_h_p, src_m["ee_pts_cmd_hist"]
                    )
                    out_m["ee_pts_obs"] = nh_p[:, -1]
                    out_m["ee_normals_obs"] = out_m["ee_normals_hist"][:, -1]
                else:
                    nf_p = nf_only

                if use_obs_norm:
                    no_nrm, nc_p, nc_nrm = _fit_and_apply_rigid_seq(
                        src_m["ee_pts_obs_future"],
                        nf_p,
                        src_m["ee_normals_obs_future"],
                        fut_v,
                        extra_pts=src_m["ee_pts_cmd_future"],
                        extra_nrm=src_m["ee_normals_cmd_future"],
                    )
                    assert nc_p is not None and nc_nrm is not None
                    out_m["ee_pts_obs_future"] = nf_p
                    out_m["ee_normals_obs_future"] = no_nrm
                    out_m["ee_pts_cmd_future"] = nc_p
                    out_m["ee_normals_cmd_future"] = nc_nrm
                else:
                    nc_nrm, _, _ = _fit_and_apply_rigid_seq(
                        src_m["ee_pts_cmd_future"],
                        nf_p,
                        src_m["ee_normals_cmd_future"],
                        fut_v,
                    )
                    out_m["ee_pts_cmd_future"] = nf_p
                    out_m["ee_normals_cmd_future"] = nc_nrm
                return out_m

            noise_seed = seed + 1337 + start
            model_n_a = _build_noise_batch(
                model_a,
                ref_fut_a,
                ref_fut_b,
                model_b["ee_pts_hist"],
                model_b["ee_valid_hist"],
                noise_seed,
            )
            model_n_b = _build_noise_batch(
                model_b,
                ref_fut_b,
                ref_fut_a,
                model_a["ee_pts_hist"],
                model_a["ee_valid_hist"],
                noise_seed + 17,
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                scene_mem = model.encode_scene(model_a)
                cf_seed = seed + 99991 + start
                ga = torch.Generator(device=device).manual_seed(cf_seed)
                gb = torch.Generator(device=device).manual_seed(cf_seed)
                gna = torch.Generator(device=device).manual_seed(cf_seed)
                gnb = torch.Generator(device=device).manual_seed(cf_seed)
                out_a = model.sample_flow(
                    model_a,
                    scene_mem=scene_mem,
                    num_samples=eff_k,
                    nfe=nfe,
                    generator=ga,
                )
                out_b = model.sample_flow(
                    model_b,
                    scene_mem=scene_mem,
                    num_samples=eff_k,
                    nfe=nfe,
                    generator=gb,
                )
                out_na = model.sample_flow(
                    model_n_a,
                    scene_mem=scene_mem,
                    num_samples=eff_k,
                    nfe=nfe,
                    generator=gna,
                )
                out_nb = model.sample_flow(
                    model_n_b,
                    scene_mem=scene_mem,
                    num_samples=eff_k,
                    nfe=nfe,
                    generator=gnb,
                )

            sa_w = out_a["pred_disp_world"].float().cpu()
            sb_w = out_b["pred_disp_world"].float().cpu()
            sna_w = out_na["pred_disp_world"].float().cpu()
            snb_w = out_nb["pred_disp_world"].float().cpu()
            dyn_m = (
                gpu_a["query_valid"][:, :, None]
                & (gpu_a["query_obj_id"][:, :, None] > 0)
                & gpu_a["query_valid_future"]
            ).cpu()

            pred_a_all.append(sa_w.mean(dim=1))
            pred_b_all.append(sb_w.mean(dim=1))
            pred_na_all.append(sna_w.mean(dim=1))
            pred_nb_all.append(snb_w.mean(dim=1))
            if eff_k > 1:
                pred_a_k1_all.append(sa_w[:, 0])
                pred_b_k1_all.append(sb_w[:, 0])
                pred_na_k1_all.append(sna_w[:, 0])
                pred_nb_k1_all.append(snb_w[:, 0])
            gt_a_all.append(gt_a_w.cpu())
            gt_b_all.append(gt_b_w.cpu())
            mask_all.append(dyn_m)
            pids_all.extend(int(r["pair_id"]) for r in chunk)
            pkinds_all.extend(str(r["pair_kind"]) for r in chunk)
            protos_all.extend(str(r["protocol"]) for r in chunk)

    pa_cat = torch.cat(pred_a_all, dim=0)
    pb_cat = torch.cat(pred_b_all, dim=0)
    pna_cat = torch.cat(pred_na_all, dim=0)
    pnb_cat = torch.cat(pred_nb_all, dim=0)
    ga_cat = torch.cat(gt_a_all, dim=0)
    gb_cat = torch.cat(gt_b_all, dim=0)
    m_cat = torch.cat(mask_all, dim=0)
    pids_np = np.asarray(pids_all, dtype=np.int64)

    def _subset_cf(
        sel_bool: np.ndarray,
        *,
        pa_t: torch.Tensor = pa_cat,
        pb_t: torch.Tensor = pb_cat,
        pna_t: torch.Tensor = pna_cat,
        pnb_t: torch.Tensor = pnb_cat,
        rigid_proxy: bool = False,
    ) -> dict[str, Any]:
        idx = torch.from_numpy(np.flatnonzero(sel_bool))
        res = compute_counterfactual_metrics_v2(
            pa_t[idx],
            pb_t[idx],
            ga_cat[idx],
            gb_cat[idx],
            m_cat[idx],
            pred_swap=pb_t[idx],
            pred_noise=pna_t[idx],
            pred_noise_b=pnb_t[idx],
            noise_is_rigid_proxy=rigid_proxy,
            pair_ids=pids_np[sel_bool],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        res["num_windows"] = int(idx.numel())
        return res

    all_sel = np.ones(len(pids_all), dtype=bool)
    overall = _subset_cf(all_sel)
    by_kind = {
        kind: _subset_cf(
            np.asarray([k == kind for k in pkinds_all], dtype=bool),
            rigid_proxy=(kind == "grasp_hold_vs_release"),
        )
        for kind in sorted(set(pkinds_all))
    }
    by_protocol = {
        proto: _subset_cf(np.asarray([p == proto for p in protos_all], dtype=bool))
        for proto in sorted(set(protos_all))
    }
    cf_out: dict[str, Any] = {
        "num_windows": int(pa_cat.shape[0]),
        "num_pairs": int(len(set(pids_all))),
        "cf_num_samples": eff_k,
        "skipped_hidden_phys_pairs": skipped_hidden_phys,
        "overall": overall,
        "by_protocol": by_protocol,
        "by_pair_kind": by_kind,
    }
    if eff_k > 1:
        cf_out["overall_k1"] = _subset_cf(
            all_sel,
            pa_t=torch.cat(pred_a_k1_all, dim=0),
            pb_t=torch.cat(pred_b_k1_all, dim=0),
            pna_t=torch.cat(pred_na_k1_all, dim=0),
            pnb_t=torch.cat(pred_nb_k1_all, dim=0),
        )
    return cf_out


def _evaluate_split_arm(
    model: Stage1V2Dynamics,
    cfg: Stage1V2Config,
    dataset: Stage1V2Dataset,
    device: torch.device,
    *,
    degradation_mode: str,
    oracle_mode: str,
    nfe: int,
    num_samples: int,
    origin_mode: str,
    workspace_anchor: tuple[float, float, float],
    num_queries: int,
    num_scene_pts: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one ``(split, degradation, oracle, nfe)`` configuration via ``SplitMetricsTrackerV2``."""
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_stage1_v2,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    minade_ks = tuple(sorted({5, 8, num_samples})) if num_samples >= 2 else (5, 8)
    trackers = {
        name: SplitMetricsTrackerV2(name, minade_ks=minade_ks)
        for name in EVAL_SPLITS_V2
    }
    mode_counts: dict[str, int] = dict.fromkeys(EVAL_SPLITS_V2, 0)

    total_windows = 0
    t_infer_s = 0.0
    act_true_sum, act_null_sum, act_cnt = 0.0, 0.0, 0.0
    with _oracle_eval_context(model, oracle_mode), torch.inference_mode():
        for b_idx, raw_batch in enumerate(loader):
            gpu_batch = prepare_gpu_batch(
                raw_batch,
                device,
                encoder_type=cfg.encoder_type,
                degradation_mode=degradation_mode,
                augment_yaw=False,
                training=False,
                oracle_mode=oracle_mode,
                origin_mode=origin_mode,
                workspace_anchor=workspace_anchor,
                num_queries=num_queries,
                num_scene_pts=num_scene_pts,
                fine_voxel_size=cfg.fine_voxel_size,
                max_fine_voxels=cfg.max_fine_voxels,
                fine_core_half=cfg.fine_core_half,
                coarse_grid_size=cfg.coarse_grid_size,
                coarse_half=cfg.coarse_half,
                query_from_clean=True,
                rng_seed=seed + b_idx * 97,
            )
            model_batch = strip_supervision_keys(gpu_batch, oracle_mode)
            eval_gen = torch.Generator(device=device).manual_seed(
                seed + 100_003 + b_idx * 131
            )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                scene_mem = model.encode_scene(model_batch)
                pred = model.sample_flow(
                    model_batch,
                    scene_mem=scene_mem,
                    num_samples=num_samples,
                    nfe=nfe,
                    generator=eval_gen,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_infer_s += time.perf_counter() - t0

            pred_world = pred["pred_disp_world"].float()
            world_batch = _build_world_metrics_batch(gpu_batch)
            modes = world_batch["cond_mode"].long().view(-1)
            total_windows += int(modes.numel())

            # Stage-2 alignment diagnostic: action_cond_gain = EPE(U_null) - EPE(U_true) on movers
            # (reuses scene_mem; quantifies genuine dY/dU reliance vs history-extrapolation shortcut).
            interv_mask = modes == COND_INTERVENTIONAL
            if interv_mask.any():
                null_batch = dict(model_batch)
                hor = cfg.horizon
                null_pts = model_batch["ee_pts_obs"][:, None].expand(-1, hor, -1, -1)
                null_nrm = model_batch["ee_normals_obs"][:, None].expand(
                    -1, hor, -1, -1
                )
                null_rad = model_batch["ee_radii_obs"][:, None].expand(-1, hor, -1)
                null_val = model_batch["ee_valid_obs"][:, None].expand(-1, hor, -1)
                null_batch["ee_pts_cmd_future"] = null_pts
                null_batch["ee_normals_cmd_future"] = null_nrm
                null_batch["ee_radii_cmd_future"] = null_rad
                null_batch["ee_valid_cmd_future"] = null_val
                if oracle_mode != "cmd_only" and "ee_pts_obs_future" in null_batch:
                    null_batch["ee_pts_obs_future"] = null_pts
                    null_batch["ee_normals_obs_future"] = null_nrm
                    null_batch["ee_radii_obs_future"] = null_rad
                    null_batch["ee_valid_obs_future"] = null_val
                null_gen = torch.Generator(device=device).manual_seed(
                    seed + 100_003 + b_idx * 131
                )
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    pred_null = model.sample_flow(
                        null_batch,
                        scene_mem=scene_mem,
                        num_samples=num_samples,
                        nfe=nfe,
                        generator=null_gen,
                    )
                gt_d = (
                    world_batch["query_pts_future"].float()
                    - world_batch["query_pts"].float()[:, :, None, :]
                )
                mv = (
                    interv_mask[:, None, None]
                    & world_batch["query_valid"][:, :, None]
                    & world_batch["query_vis_future"]
                    & (world_batch["query_obj_id"][:, :, None] > 0)
                    & (gt_d.norm(dim=-1) > 0.005)
                )
                if mv.any():
                    # Exact CRN (identical generator seed & num_samples) between true and null U.
                    e_t = (pred_world.mean(dim=1) - gt_d).norm(dim=-1) * 1000.0
                    e_n = (
                        pred_null["pred_disp_world"].float().mean(dim=1) - gt_d
                    ).norm(dim=-1) * 1000.0
                    act_true_sum += float(e_t[mv].sum().item())
                    act_null_sum += float(e_n[mv].sum().item())
                    act_cnt += float(mv.sum().item())

            for sname in EVAL_SPLITS_V2:
                idx = torch.nonzero(
                    modes == SPLIT_TO_COND_MODE[sname], as_tuple=False
                ).squeeze(-1)
                if idx.numel() == 0:
                    continue
                mode_counts[sname] += int(idx.numel())
                trackers[sname].update(
                    _slice_batch(world_batch, idx),
                    {"pred_disp_world": pred_world[idx]},
                )

    by_cond_mode: dict[str, Any] = {}
    lock_audits: dict[str, Any] = {}
    for sname in EVAL_SPLITS_V2:
        if mode_counts[sname] > 0:
            summ = trackers[sname].summarize(
                oracle_mode=oracle_mode, min_lock_episodes=10
            )
            summ["num_windows"] = mode_counts[sname]
            summ["b_agent_is_future_obs_oracle"] = bool(
                SPLIT_TO_COND_MODE[sname] == COND_OBSERVATIONAL
                and oracle_mode == "cmd_only"
            )
            if SPLIT_TO_COND_MODE[sname] == COND_INTERVENTIONAL and act_cnt > 0.0:
                epe_t_m = act_true_sum / act_cnt
                epe_n_m = act_null_sum / act_cnt
                summ["action_cond_gain_mm"] = epe_n_m - epe_t_m
                summ["action_null_epe_mm"] = epe_n_m
                summ["action_true_epe_mm"] = epe_t_m
            by_cond_mode[sname] = summ
            lock_audits[sname] = summ["hidden_locked_audit"]

    return {
        "degradation_mode": degradation_mode,
        "oracle_mode": oracle_mode,
        "nfe": nfe,
        "num_samples": num_samples,
        "num_windows": total_windows,
        "ms_per_window": round(1000.0 * t_infer_s / max(total_windows, 1), 3),
        "by_cond_mode": by_cond_mode,
        "hidden_locked_audits": lock_audits,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Anti-cheat Stage 1 V2 evaluator.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--splits", type=str, default="auto")
    ap.add_argument("--degradation-modes", type=str, default="clean,d435_holes")
    ap.add_argument("--oracle-modes", type=str, default="cmd_only,gt_future_boundary")
    ap.add_argument("--nfe-list", type=str, default="1,2,4")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--cache-episodes", type=int, default=128)
    ap.add_argument("--window-stride", type=int, default=1)
    ap.add_argument("--origin-mode", type=str, default="")
    ap.add_argument("--workspace-anchor", type=float, nargs=3, default=None)
    ap.add_argument("--num-queries", type=int, default=0)
    ap.add_argument("--num-scene-pts", type=int, default=0)
    ap.add_argument("--n-bootstrap", type=int, default=500)
    ap.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load ema_state_dict when present in checkpoint.",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Evaluate a Stage 1 V2 checkpoint across splits, degradations, oracles, and NFEs."""
    args = _parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model, cfg, train_meta = _load_model_from_ckpt(
        args.ckpt.resolve(), device, use_ema=args.use_ema
    )
    origin_mode = args.origin_mode or str(
        train_meta.get("origin_mode", "agent_anchored")
    )
    ws_raw = (
        args.workspace_anchor
        if args.workspace_anchor is not None
        else train_meta.get("workspace_anchor", (0.45, 0.0, 0.0))
    )
    ws_anchor = (float(ws_raw[0]), float(ws_raw[1]), float(ws_raw[2]))
    num_queries = (
        args.num_queries
        if args.num_queries > 0
        else int(train_meta.get("num_queries", 128))
    )
    num_scene_pts = (
        args.num_scene_pts
        if args.num_scene_pts > 0
        else int(train_meta.get("num_scene_pts", 1024))
    )

    data_dir = args.data_dir.resolve()
    splits = _resolve_splits(data_dir, args.splits)
    deg_modes = [m.strip() for m in args.degradation_modes.split(",") if m.strip()]
    oracle_modes = [m.strip() for m in args.oracle_modes.split(",") if m.strip()]
    for om in oracle_modes:
        if om not in ORACLE_MODES:
            raise ValueError(f"Unknown oracle mode {om!r}; expected {ORACLE_MODES}")
    nfe_list = (
        [1]
        if cfg.objective == "det"
        else [int(x.strip()) for x in args.nfe_list.split(",") if x.strip()]
    )

    t_all = time.perf_counter()
    results: dict[str, Any] = {}
    for split in splits:
        dataset = Stage1V2Dataset(
            data_dir,
            split=split,
            hist_len=cfg.hist_len,
            horizon=cfg.horizon,
            max_episodes=args.max_episodes if args.max_episodes > 0 else None,
            cache_episodes=args.cache_episodes,
            window_stride=args.window_stride,
            need_future_depth=True,
        )
        pairs = _find_paired_episodes(data_dir, split, args.max_episodes)
        split_res: dict[str, Any] = {
            "num_episodes": len(dataset.ep_paths),
            "num_windows": len(dataset),
            "num_detected_pairs": len(pairs),
            "runs": {},
        }
        for deg in deg_modes:
            for om in oracle_modes:
                for nfe in nfe_list:
                    key = f"{deg}__{om}__nfe{nfe}"
                    arm_out = _evaluate_split_arm(
                        model,
                        cfg,
                        dataset,
                        device,
                        degradation_mode=deg,
                        oracle_mode=om,
                        nfe=nfe,
                        num_samples=args.num_samples,
                        origin_mode=origin_mode,
                        workspace_anchor=ws_anchor,
                        num_queries=num_queries,
                        num_scene_pts=num_scene_pts,
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                        seed=args.seed,
                    )
                    if pairs:
                        arm_out["counterfactual"] = _evaluate_paired_counterfactuals(
                            model,
                            cfg,
                            pairs,
                            device,
                            degradation_mode=deg,
                            oracle_mode=om,
                            nfe=nfe,
                            num_samples=args.num_samples,
                            origin_mode=origin_mode,
                            workspace_anchor=ws_anchor,
                            num_queries=num_queries,
                            num_scene_pts=num_scene_pts,
                            batch_size=args.batch_size,
                            window_stride=args.window_stride,
                            n_bootstrap=args.n_bootstrap,
                            seed=args.seed,
                        )
                    split_res["runs"][key] = arm_out
                    print(
                        f"[eval_stage1_v2] split={split} key={key} "
                        f"windows={arm_out['num_windows']} "
                        f"ms/win={arm_out['ms_per_window']}",
                        flush=True,
                    )
        results[split] = split_res

    summary = {
        "schema_version": "stage1_v2_eval_summary",
        "ckpt": str(args.ckpt.resolve()),
        "data_dir": str(data_dir),
        "config": cfg.to_dict(),
        "eval_settings": {
            "splits": splits,
            "degradation_modes": deg_modes,
            "oracle_modes": oracle_modes,
            "nfe_list": nfe_list,
            "num_samples": args.num_samples,
            "max_episodes": args.max_episodes,
            "batch_size": args.batch_size,
            "window_stride": args.window_stride,
            "origin_mode": origin_mode,
            "workspace_anchor": list(ws_anchor),
            "num_queries": num_queries,
            "num_scene_pts": num_scene_pts,
            "used_ema": bool(train_meta.get("used_ema", False)),
            "seed": args.seed,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "results": results,
    }
    if args.out_json is not None:
        out_path = args.out_json.resolve()
    elif args.out_dir is not None:
        out_path = args.out_dir.resolve() / "eval_summary.json"
    else:
        out_path = args.ckpt.resolve().parent / "eval_summary.json"
    _write_json_atomic(out_path, summary)
    print(f"[eval_stage1_v2] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
