# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""``VlaSimPolicy``-compatible runner for the 3-Module Pure-3D pipeline."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evaluations.cross_sim.eval_three_module_closed_loop import (
    GeoActionRunner,
    GeoExpertRunner,
    MultiModalFrame,
    OnlineCausalContactModeTracker,
    OnlineV2ProprioHistory,
    VlmGrounder,
    VlmProtocol,
    VlmQueryOutcome,
    VlmTriggerController,
    VlmTriggerMode,
    _estimate_target_and_goal_base,
    _frames_to_arrays,
    _make_se3,
    build_geo_action_state,
    populate_causal_surfel_channels,
)
from evaluations.vla_sim.policy import derive_noise_seed
from examples.sft.build_geo_action_shards import (
    DEFAULT_MAX_GRIPPER_WIDTH_M,
    canonicalize_task_mode,
)
from rlinf.models.embodiment.geo_action import (
    V2_STATE_DIM,
    extract_calibrated_ray_tokens,
)

EE_LOCAL_REPRESENTATION = "ee_local_delta_pose6d"
_MAX_EPISODE_CACHE = 256


def infer_task_intent(prompt: str, explicit: str = "auto") -> str:
    """Resolve canonical task intent causally from explicit setting or prompt."""
    cleaned = str(explicit or "").strip().lower()
    if cleaned and cleaned != "auto":
        return canonicalize_task_mode(cleaned)
    low = str(prompt or "").strip().lower()
    if "drawer" in low:
        mode = (
            "drawer_close"
            if any(t in low for t in ("close", "push", "shut"))
            else "drawer_open"
        )
    elif any(t in low for t in ("push", "slide")):
        mode = "push"
    elif "stack" in low:
        mode = "stack"
    elif any(t in low for t in ("place", "put ", "drop ", "into ", "onto ")):
        mode = "pnp"
    elif "rim" in low:
        mode = "rim"
    else:
        mode = "pick"
    return canonicalize_task_mode(mode)


def _extract_frame(obs: dict[str, Any], slot: str, case_id: str) -> MultiModalFrame:
    """Build a zero-GT calibrated ``MultiModalFrame`` from a ``vla_sim`` obs."""
    raw_images = obs.get("raw_images")
    if not isinstance(raw_images, dict) or slot not in raw_images:
        raise ValueError(f"Missing obs['raw_images'][{slot!r}] for {case_id!r}")
    rgb = np.ascontiguousarray(raw_images[slot], dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H,W,3) RGB for {slot!r}, got {rgb.shape}")
    cam = (obs.get("camera_info") or {}).get(slot)
    if not isinstance(cam, dict) or any(
        cam.get(k) is None for k in ("cam2base_cv", "intrinsics", "image_size")
    ):
        raise ValueError(f"Missing obs['camera_info'][{slot!r}] keys for {case_id!r}")
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    cw, ch = float(cam["image_size"][0]), float(cam["image_size"][1])
    if cw <= 0.0 or ch <= 0.0:
        raise ValueError(f"Invalid image_size={cam['image_size']!r} for {slot!r}")
    fx, fy, cx, cy = (float(v) for v in cam["intrinsics"])
    sx, sy = float(w) / cw, float(h) / ch
    zeros = np.zeros((h, w), dtype=bool)
    return MultiModalFrame(
        rgb=rgb,
        depth_m=None,
        target_mask=zeros,
        dest_mask=zeros.copy(),
        robot_mask=zeros.copy(),
        intrinsics=(fx * sx, fy * sy, cx * sx, cy * sy),
        cam2base_cv=np.asarray(cam["cam2base_cv"], dtype=np.float64).reshape(4, 4),
    )


def _extract_ee_and_grip(
    obs: dict[str, Any], case_id: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract D18 EE pose in robot-base frame and measured gripper width (m)."""
    ee = obs.get("ee_pose_base")
    if not isinstance(ee, dict) or ee.get("pos") is None or ee.get("rot") is None:
        raise ValueError(f"Missing obs['ee_pose_base'] for {case_id!r}")
    state = np.asarray(obs.get("state"), dtype=np.float64).reshape(-1)
    if state.size == 0:
        raise ValueError(f"Missing or empty obs['state'] for {case_id!r}")
    grip_valid = True
    if obs.get("state_mask") is not None:
        mask = np.asarray(obs["state_mask"], dtype=bool).reshape(-1)
        if mask.size != state.size:
            raise ValueError(
                f"state_mask len ({mask.size}) != state len ({state.size})"
            )
        grip_valid = bool(mask[-1])
    return (
        np.asarray(ee["pos"], dtype=np.float64).reshape(3),
        np.asarray(ee["rot"], dtype=np.float64).reshape(3, 3),
        float(state[-1]) if grip_valid else float("nan"),
    )


@dataclass
class _EpisodeState:
    """Strictly causal per-episode state carried across chunk generations."""

    task_intent: str
    trigger: VlmTriggerController
    mode_tracker: OnlineCausalContactModeTracker
    v2_proprio: OnlineV2ProprioHistory | None
    cached_vlm: VlmQueryOutcome | None = None
    prev_wrist_frame: MultiModalFrame | None = None
    init_tgt_z_base: float | None = None
    last_tgt_base: np.ndarray | None = None
    last_action_var: float | None = None
    last_goal_delta_norm: float | None = None
    last_n_active: int | None = None
    last_abstained: bool = False
    last_empty_slip: bool = False
    last_ee_pos_base: np.ndarray | None = None
    last_grip_width_m: float | None = None
    last_chunk: np.ndarray | None = None
    last_generation: int = -1


def _advance_proprio(
    ep: _EpisodeState,
    ee_pos_b: np.ndarray,
    grip_w: float,
    exec_chunk: int,
    intermediate_proprio: Any = None,
) -> None:
    """Advance 15 Hz rolling proprioception across intermediate chunk steps."""
    if ep.v2_proprio is None or ep.last_chunk is None or ep.last_chunk.size == 0:
        return
    if intermediate_proprio:
        for p_mid, gw_mid, gcmd_mid in intermediate_proprio:
            ep.v2_proprio.observe_intermediate_step(
                np.asarray(p_mid, dtype=np.float64),
                float(gw_mid),
                grip_cmd=None if gcmd_mid is None else float(gcmd_mid),
            )
    elif (
        exec_chunk > 1
        and ep.last_ee_pos_base is not None
        and ep.last_grip_width_m is not None
    ):
        g_fin = bool(np.isfinite(ep.last_grip_width_m) and np.isfinite(grip_w))
        for k in range(1, exec_chunk):
            a = float(k) / float(exec_chunk)
            p_mid = (1.0 - a) * ep.last_ee_pos_base + a * ee_pos_b
            gw_mid = (
                ((1.0 - a) * ep.last_grip_width_m + a * grip_w)
                if g_fin
                else float("nan")
            )
            gcmd = float(
                np.clip(
                    ep.last_chunk[min(k - 1, ep.last_chunk.shape[0] - 1), -1], 0.0, 1.0
                )
            )
            ep.v2_proprio.observe_intermediate_step(p_mid, gw_mid, grip_cmd=gcmd)
    last_i = min(max(1, exec_chunk) - 1, int(ep.last_chunk.shape[0]) - 1)
    ep.v2_proprio.record_grip_cmd(float(np.clip(ep.last_chunk[last_i, -1], 0.0, 1.0)))


class ThreeModuleVlaSimPolicy:
    """Closed-loop ``VlaSimPolicy`` wrapper for Frozen VLM + GeoExpert + GeoAction."""

    def __init__(
        self,
        geo_expert_ckpt: str | Path | None = None,
        geo_action_ckpt: str | Path | None = None,
        *,
        device: str | Any = "cuda:0",
        precision: Literal["bf16", "fp32"] = "bf16",
        exec_chunk: int = 4,
        ode_steps: int = 10,
        max_points: int = 2048,
        dinov2_model_path: str | None = None,
        vlm_source: str = "vllm",
        vlm_url: str = "",
        vlm_model: str = "",
        vlm_protocol: VlmProtocol = "dual_view",
        vlm_trigger: VlmTriggerMode = "initial_only",
        vlm_refresh_every: int = 4,
        vlm_var_thresh: float = 0.0004,
        vlm_subgoal_thresh_m: float = 0.02,
        vlm_timeout_s: float = 30.0,
        vlm_max_workers: int = 8,
        uncertainty_samples: int = 4,
        task_intent: str = "auto",
        max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
        extrinsic_jitter_deg: float = 0.0,
        extrinsic_jitter_cm: float = 0.0,
        vlm: Any = None,
        geo_expert: Any = None,
        geo_action: Any = None,
    ) -> None:
        if str(vlm_source) != "vllm":
            raise ValueError(
                f"Zero-GT policy requires vlm_source='vllm', got {vlm_source!r}"
            )
        if precision not in ("bf16", "fp32"):
            raise ValueError(
                f"Expected precision in ('bf16', 'fp32'), got {precision!r}"
            )
        if int(ode_steps) <= 0 or int(max_points) <= 0 or int(uncertainty_samples) <= 0:
            raise ValueError(
                "ode_steps, max_points, and uncertainty_samples must be > 0"
            )

        self.precision: Literal["bf16", "fp32"] = precision
        self.ode_steps, self.max_points = int(ode_steps), int(max_points)
        self.vlm_source, self.vlm_url, self.vlm_model = (
            "vllm",
            str(vlm_url),
            str(vlm_model),
        )
        self.vlm_protocol: VlmProtocol = vlm_protocol
        self.vlm_trigger: VlmTriggerMode = vlm_trigger
        self.vlm_refresh_every = int(vlm_refresh_every)
        self.vlm_var_thresh = float(vlm_var_thresh)
        self.vlm_subgoal_thresh_m = float(vlm_subgoal_thresh_m)
        self.vlm_max_workers = max(1, int(vlm_max_workers))
        self.uncertainty_samples = int(uncertainty_samples)
        self.task_intent = str(task_intent)
        self.max_gripper_width_m = float(max_gripper_width_m)
        self.extrinsic_jitter_deg = float(extrinsic_jitter_deg)
        self.extrinsic_jitter_cm = float(extrinsic_jitter_cm)

        if vlm is None and (not self.vlm_url.strip() or not self.vlm_model.strip()):
            raise ValueError("vlm_url and vlm_model are required for vlm_source='vllm'")
        self.vlm = (
            vlm
            if vlm is not None
            else VlmGrounder(
                source="vllm",
                vlm_url=self.vlm_url,
                vlm_model=self.vlm_model,
                protocol=self.vlm_protocol,
                timeout_s=float(vlm_timeout_s),
            )
        )
        if geo_expert is None and geo_expert_ckpt is None:
            raise ValueError("geo_expert_ckpt is required")
        self.geo_expert = (
            geo_expert
            if geo_expert is not None
            else GeoExpertRunner(
                geo_expert_ckpt,
                device=device,
                precision=self.precision,
                dinov2_model_path=dinov2_model_path,
            )
        )
        if geo_action is None and geo_action_ckpt is None:
            raise ValueError("geo_action_ckpt is required")
        self.geo_action = (
            geo_action
            if geo_action is not None
            else GeoActionRunner(
                geo_action_ckpt, device=device, precision=self.precision
            )
        )

        self.action_horizon = int(self.geo_action.config.action_horizon)
        self.action_dim = int(self.geo_action.config.action_dim)
        self.action_representation = EE_LOCAL_REPRESENTATION
        self.crop_mode, self.source_schema = "none", "three_module_3d"
        self.exec_chunk = int(exec_chunk)
        if not (1 <= self.exec_chunk <= self.action_horizon):
            raise ValueError(
                f"Expected 1 <= exec_chunk <= {self.action_horizon}, got {self.exec_chunk}"
            )
        self.state_dim = int(
            getattr(self.geo_action, "state_dim", self.geo_action.config.state_dim)
        )
        self.num_rays = int(
            getattr(
                self.geo_action,
                "num_rays",
                getattr(self.geo_action.config, "num_rays", 0),
            )
        )
        self.use_v2_state = self.state_dim == V2_STATE_DIM
        self.use_rays = self.num_rays > 0
        self.v2_zero_channels = bool(self.use_v2_state or self.use_rays)
        self._episodes: OrderedDict[str, _EpisodeState] = OrderedDict()

    @property
    def metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata for ``vla_sim`` evaluation reports."""
        grid = getattr(self.geo_expert, "grid", None)
        return {
            "model_type": "ThreeModuleVlaSimPolicy",
            "geo_expert_ckpt": str(getattr(self.geo_expert, "ckpt_path", "")),
            "geo_expert_step": getattr(self.geo_expert, "global_step", None),
            "geo_action_ckpt": str(getattr(self.geo_action, "ckpt_path", "")),
            "geo_action_step": getattr(self.geo_action, "global_step", None),
            "vlm_source": self.vlm_source,
            "vlm_url": self.vlm_url or getattr(self.vlm, "vlm_url", None),
            "vlm_model": self.vlm_model or getattr(self.vlm, "vlm_model", None),
            "vlm_protocol": self.vlm_protocol,
            "vlm_trigger": self.vlm_trigger,
            "vlm_refresh_every": self.vlm_refresh_every,
            "vlm_var_thresh": self.vlm_var_thresh,
            "uncertainty_samples": self.uncertainty_samples,
            "action_representation": self.action_representation,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "exec_chunk": self.exec_chunk,
            "ode_steps": self.ode_steps,
            "max_points": self.max_points,
            "state_dim": self.state_dim,
            "num_rays": self.num_rays,
            "voxel_size_m": float(grid.voxel_size) if grid is not None else None,
            "grid_dims": list(grid.dims) if grid is not None else None,
            "precision": self.precision,
            "task_intent": self.task_intent,
        }

    def reset_episode(self, case_id: str | None = None) -> None:
        """Clear cached causal state for one ``case_id`` or all tracked episodes."""
        self._episodes.clear() if case_id is None else self._episodes.pop(
            str(case_id), None
        )

    def _get_or_reset_episode(
        self, case_id: str, gen: int, prompt: str
    ) -> _EpisodeState:
        ep = self._episodes.get(case_id)
        if ep is None or gen == 0 or gen <= ep.last_generation:
            intent = infer_task_intent(prompt, self.task_intent)
            ep = _EpisodeState(
                task_intent=intent,
                trigger=VlmTriggerController(
                    mode=self.vlm_trigger,
                    refresh_every=self.vlm_refresh_every,
                    var_thresh=self.vlm_var_thresh,
                    subgoal_thresh_m=self.vlm_subgoal_thresh_m,
                ),
                mode_tracker=OnlineCausalContactModeTracker(task_intent=intent),
                v2_proprio=(
                    OnlineV2ProprioHistory(
                        task_intent=intent, max_gripper_width_m=self.max_gripper_width_m
                    )
                    if self.use_v2_state
                    else None
                ),
            )
            self._episodes[case_id] = ep
        self._episodes.move_to_end(case_id)
        while len(self._episodes) > _MAX_EPISODE_CACHE:
            self._episodes.popitem(last=False)
        return ep

    @staticmethod
    def _has_ext_mask(cached: VlmQueryOutcome | None) -> bool:
        return bool(
            cached is not None
            and 0 in cached.masked_view_indices
            and np.any(cached.active_masks[0])
        )

    @staticmethod
    def _resolve_masks(
        cached: VlmQueryOutcome, n_views: int, hw: tuple[int, int], queried: bool
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        masks = np.zeros((n_views, hw[0], hw[1]), dtype=bool)
        if queried:
            n_copy = min(n_views, int(cached.active_masks.shape[0]))
            masks[:n_copy] = cached.active_masks[:n_copy]
            return masks, tuple(i for i in cached.masked_view_indices if i < n_views)
        if ThreeModuleVlaSimPolicy._has_ext_mask(cached):
            masks[0] = cached.active_masks[0]
            return masks, (0,)
        return masks, ()

    def _query_vlm_for_item(self, it: dict[str, Any], reason: str) -> VlmQueryOutcome:
        outcome = self.vlm.query(
            it["rgb"],
            it["prompt"],
            oracle_masks=None,
            robot_masks=None,
            wrist_view_idx=1,
        )
        it["ep"].cached_vlm = outcome
        it["ep"].trigger.record_query(reason, outcome)
        it["ep"].last_abstained = outcome.abstained
        return outcome

    def _predict_from_fw(
        self,
        ep: _EpisodeState,
        fw: Any,
        *,
        t_ee: np.ndarray,
        active_masks: np.ndarray,
        intr: np.ndarray,
        ee2cam: np.ndarray,
        state: np.ndarray,
        state_mask: np.ndarray,
        c_mode: int,
        seed: int,
    ) -> tuple[np.ndarray, float]:
        ep.last_n_active = fw.n_active_surfels
        tgt_b, goal_b = _estimate_target_and_goal_base(
            fw,
            t_ee_base=t_ee,
            fallback_target_base=ep.last_tgt_base,
            init_target_z_base=ep.init_tgt_z_base,
            dest_pos_base=None,
        )
        if fw.n_active_surfels > 0 and tgt_b is not None:
            ep.init_tgt_z_base = (
                float(tgt_b[2]) if ep.init_tgt_z_base is None else ep.init_tgt_z_base
            )
            ep.last_tgt_base = tgt_b.copy()
        pts, goal_norm = populate_causal_surfel_channels(
            fw.points,
            fw.valid_mask,
            t_ee_base=t_ee,
            target_pos_base=tgt_b,
            goal_pos_base=goal_b,
            contact_mode=0 if self.v2_zero_channels else c_mode,
            zero_unc=self.v2_zero_channels,
        )
        ep.last_goal_delta_norm = goal_norm
        ray_kw: dict[str, Any] = {}
        if self.use_rays:
            rt, rv = extract_calibrated_ray_tokens(
                active_masks[:2],
                intr[:2],
                ee2cam[:2],
                num_rays=self.num_rays,
                is_wrist_flags=(False, True),
                dest_masks=None,
            )
            ray_kw = {"ray_tokens": rt, "ray_valid": rv}
        k = (
            self.uncertainty_samples
            if (self.vlm_trigger == "event_uncertainty" or self.uncertainty_samples > 1)
            else 1
        )
        chunk, var, _ = self.geo_action.predict_action_with_uncertainty(
            pts,
            fw.valid_mask,
            fw.occ_grid,
            state,
            state_mask=state_mask,
            num_samples=k,
            ode_steps=self.ode_steps,
            exec_horizon=self.exec_chunk,
            seed=seed,
            **ray_kw,
        )
        ep.trigger.record_action_var(var)
        ep.last_action_var = var
        return chunk, var

    def _relift_with_vlm(
        self, it: dict[str, Any], fw: Any, reason: str
    ) -> tuple[Any, np.ndarray]:
        outcome = self._query_vlm_for_item(it, reason)
        rgb, intr, ee2cam = it["rgb"], it["intr"], it["ee2cam"]
        masks, views = self._resolve_masks(
            outcome, rgb.shape[0], (rgb.shape[1], rgb.shape[2]), True
        )
        if fw._raw_preds is not None:
            fw = self.geo_expert.lift_and_export(
                fw._raw_preds,
                intr,
                ee2cam,
                masks,
                dest_masks=None,
                masked_view_indices=views,
                num_surfels=self.max_points,
                latency_ms=fw.latency_ms,
            )
        return fw, masks

    def _infer_one(self, it: dict[str, Any], *, eval_seed: int) -> np.ndarray:
        ep, rgb, intr, ee2cam = it["ep"], it["rgb"], it["intr"], it["ee2cam"]
        t_ee, ee_p, ee_r, grip_w = it["t_ee"], it["ee_p"], it["ee_r"], it["grip_w"]
        queried = bool(it["vlm_queried"])
        assert ep.cached_vlm is not None
        masks, views = self._resolve_masks(
            ep.cached_vlm, rgb.shape[0], (rgb.shape[1], rgb.shape[2]), queried
        )
        fw = self.geo_expert.predict_firewall(
            rgb,
            intr,
            ee2cam,
            masks,
            dest_masks=None,
            masked_view_indices=views,
            num_surfels=self.max_points,
        )
        if fw.n_active_surfels == 0 and not queried:
            fw, masks = self._relift_with_vlm(it, fw, "zero_active_surfels")
            queried = True

        tgt_est, _ = _estimate_target_and_goal_base(
            fw,
            t_ee_base=t_ee,
            fallback_target_base=ep.last_tgt_base,
            init_target_z_base=ep.init_tgt_z_base,
            dest_pos_base=None,
        )
        c_mode, ep.last_empty_slip = ep.mode_tracker.update(
            grip_width_m=grip_w,
            ee_pos_base=ee_p,
            target_pos_base=tgt_est,
            dest_pos_base=None,
        )
        if ep.v2_proprio is not None:
            state, state_mask = ep.v2_proprio.update(ee_r, ee_p, grip_w)
        else:
            state, state_mask = build_geo_action_state(
                ee_r,
                grip_w,
                task_intent=ep.task_intent,
                max_gripper_width_m=self.max_gripper_width_m,
            )

        seed = derive_noise_seed(eval_seed, it["case_id"], it["gen"])
        chunk, var = self._predict_from_fw(
            ep,
            fw,
            t_ee=t_ee,
            active_masks=masks,
            intr=intr,
            ee2cam=ee2cam,
            state=state,
            state_mask=state_mask,
            c_mode=c_mode,
            seed=seed,
        )
        if (
            self.vlm_trigger == "event_uncertainty"
            and var > self.vlm_var_thresh
            and not queried
        ):
            fw, masks = self._relift_with_vlm(it, fw, "action_variance")
            chunk, _ = self._predict_from_fw(
                ep,
                fw,
                t_ee=t_ee,
                active_masks=masks,
                intr=intr,
                ee2cam=ee2cam,
                state=state,
                state_mask=state_mask,
                c_mode=c_mode,
                seed=seed + 1,
            )

        out = np.asarray(chunk, dtype=np.float32)
        ep.last_ee_pos_base, ep.last_grip_width_m = ee_p.copy(), grip_w
        ep.last_chunk, ep.last_generation = out.copy(), it["gen"]
        return out

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int = 0,
    ) -> np.ndarray:
        """Predict D18 EE-local action chunks ``(B, H, 10)`` float32 for a batch."""
        if not (len(raw_obs_list) == len(case_ids) == len(generations)):
            raise ValueError("raw_obs_list, case_ids, and generations must align")
        if not raw_obs_list:
            return np.empty((0, self.action_horizon, self.action_dim), dtype=np.float32)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError(f"Duplicate case_ids in predict_batch: {case_ids!r}")

        items, pending = [], []
        for idx, (obs, raw_cid, raw_gen) in enumerate(
            zip(raw_obs_list, case_ids, generations, strict=True)
        ):
            cid, gen, prompt = str(raw_cid), int(raw_gen), str(obs.get("prompt", ""))
            ep = self._get_or_reset_episode(cid, gen, prompt)
            ext_f, wri_f = (
                _extract_frame(obs, "base_0_rgb", cid),
                _extract_frame(obs, "left_wrist_0_rgb", cid),
            )
            if ext_f.rgb.shape != wri_f.rgb.shape:
                raise ValueError(
                    f"External RGB {ext_f.rgb.shape} != wrist RGB {wri_f.rgb.shape}"
                )
            ee_p, ee_r, grip_w = _extract_ee_and_grip(obs, cid)
            if gen > 0:
                _advance_proprio(
                    ep, ee_p, grip_w, self.exec_chunk, obs.get("intermediate_proprio")
                )

            frames = [ext_f, wri_f] + (
                [ep.prev_wrist_frame] if ep.prev_wrist_frame is not None else []
            )
            cam_keys = (
                ("ext", "wrist", "wrist") if len(frames) == 3 else ("ext", "wrist")
            )
            ep.prev_wrist_frame = wri_f

            t_ee = _make_se3(ee_r, ee_p)
            rgb, intr, ee2cam, _, _, _ = _frames_to_arrays(
                frames,
                t_ee,
                jitter_deg=self.extrinsic_jitter_deg,
                jitter_cm=self.extrinsic_jitter_cm,
                seed=int(eval_seed),
                jitter_key=f"{cid}:ep",
                camera_keys=cam_keys,
            )
            should_q, q_reason = ep.trigger.should_query(
                step_idx=gen,
                n_active_surfels=ep.last_n_active,
                last_abstained=ep.last_abstained,
                empty_grip_slip=ep.last_empty_slip,
                goal_delta_norm_m=ep.last_goal_delta_norm,
                action_var=ep.last_action_var,
            )
            need_vlm = bool(
                should_q
                or ep.cached_vlm is None
                or not self._has_ext_mask(ep.cached_vlm)
            )
            if need_vlm:
                pending.append(
                    (
                        idx,
                        q_reason
                        or (
                            "initial"
                            if ep.cached_vlm is None
                            else "zero_active_surfels"
                        ),
                    )
                )
            items.append(
                {
                    "ep": ep,
                    "case_id": cid,
                    "gen": gen,
                    "prompt": prompt,
                    "rgb": rgb,
                    "intr": intr,
                    "ee2cam": ee2cam,
                    "t_ee": t_ee,
                    "ee_p": ee_p,
                    "ee_r": ee_r,
                    "grip_w": grip_w,
                    "vlm_queried": need_vlm,
                }
            )

        if len(pending) == 1:
            self._query_vlm_for_item(items[pending[0][0]], pending[0][1])
        elif len(pending) > 1:
            with ThreadPoolExecutor(
                max_workers=min(len(pending), self.vlm_max_workers)
            ) as pool:
                futs = [
                    (
                        i,
                        r,
                        pool.submit(
                            self.vlm.query,
                            items[i]["rgb"],
                            items[i]["prompt"],
                            oracle_masks=None,
                            robot_masks=None,
                            wrist_view_idx=1,
                        ),
                    )
                    for i, r in pending
                ]
                for i, r, fut in futs:
                    out = fut.result()
                    items[i]["ep"].cached_vlm, items[i]["ep"].last_abstained = (
                        out,
                        out.abstained,
                    )
                    items[i]["ep"].trigger.record_query(r, out)

        return np.stack(
            [self._infer_one(it, eval_seed=eval_seed) for it in items], axis=0
        ).astype(np.float32)
