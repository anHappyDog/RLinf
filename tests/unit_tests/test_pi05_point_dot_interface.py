# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Pi0.5 static t=0 1-point visual anchor interface."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from evaluations.cross_sim.runner import (
    PointDotPolicyWrapper,
    normalize_vlm_chat_url,
    project_base_point_to_norm_xy,
    run_eval,
    select_counterfactual_distractor,
)
from evaluations.cross_sim.vlm_point_query import unproject_pixel_to_base
from evaluations.vla_sim.policy import prepare_qtarget_obs_dict
from examples.sft.build_d18_t0_point_cue import (
    build_from_bbox_records,
    build_from_legacy_cue_npz,
)
from examples.sft.validate_sft_contract import validate_train_config
from rlinf.data.datasets.openpi.manifest_index import build_manifest_indexes
from rlinf.data.datasets.openpi_official.image import preprocess_molmo_image
from rlinf.data.datasets.openpi_official.qtarget import RECIPE, CanonicalQtargetDataset
from rlinf.data.datasets.openpi_official.target_cue import (
    POINT_DOT_FILL_RGB,
    TARGET_PROMPT,
    draw_t0_point_dot,
    episode_point_dot_rng,
    jitter_t0_point,
    load_t0_point_cue_table,
)


def _sample_videos() -> dict[str, dict[str, Any]]:
    return {
        "base_0_rgb": {
            "path": "/tmp/primary.mp4",
            "from_timestamp": 0.0,
            "role": "external",
            "feature": "observation.images.exterior",
        },
        "left_wrist_0_rgb": {
            "path": "/tmp/wrist.mp4",
            "from_timestamp": 0.0,
            "role": "wrist",
            "feature": "observation.images.wrist",
        },
        "base_1_rgb": {
            "path": "/tmp/auxiliary.mp4",
            "from_timestamp": 0.0,
            "role": "external",
            "feature": "observation.images.auxiliary_exterior",
        },
    }


def _write_minimal_manifest(root: Path, rows: list[dict[str, Any]]) -> None:
    stats = {
        "count": [10] * 8,
        "mean": [0.0] * 8,
        "std": [1.0] * 8,
        "q01": [-1.0] * 8,
        "q99": [1.0] * 8,
        "transform": "quantile",
    }
    norm = {
        "version": 2,
        "target_recipe": dict(RECIPE),
        "sampling_unit": "episode",
        "action_horizon": 4,
        "action_dim": 8,
        "model_adapter": {"action_representation": "absolute"},
        "schemas": {
            "demo": {
                "weight": 1.0,
                "robot_identity": {
                    "robot_type": "franka_fr3",
                    "gripper_type": "robotiq_2f85",
                },
                "state": stats,
                "action": stats,
            }
        },
    }
    files = {
        "train.jsonl": "".join(json.dumps(r) + "\n" for r in rows),
        "val.jsonl": "".join(json.dumps(r) + "\n" for r in rows),
        "test.jsonl": "",
        "normalization.json": json.dumps(norm) + "\n",
    }
    digests = {}
    for name, text in files.items():
        path = root / name
        path.write_text(text, encoding="utf-8")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "contract.json").write_text(
        json.dumps({"version": 2, "files": digests}), encoding="utf-8"
    )
    build_manifest_indexes(root)


class _StubNumericCache:
    def read_columns(self, row: dict[str, Any], columns: list[str]) -> dict[str, Any]:
        del columns
        frames = int(row["frames"])
        return {
            "action": np.zeros((frames, 8), dtype=np.float32),
            "observation.state": np.zeros((frames, 8), dtype=np.float32),
            "observation.state_mask": np.ones((frames, 8), dtype=np.float32),
        }


class _StubVideoCache:
    def __init__(self, shape: tuple[int, int, int] = (360, 640, 3)) -> None:
        self.shape = shape

    def read(self, path: str, timestamp_s: float, *, tolerance_s: float) -> np.ndarray:
        del timestamp_s, tolerance_s
        val = 40 if "primary" in path else (180 if "auxiliary" in path else 100)
        return np.full(self.shape, val, dtype=np.uint8)


class _SpyPolicy:
    action_representation = "ee_local_delta_pose6d"
    action_horizon = 8
    action_dim = 10
    metadata = {"path": "stub"}

    def __init__(self) -> None:
        self.seen_obs: list[dict[str, Any]] = []

    def predict_batch(
        self,
        raw_obs_list: list[dict[str, Any]],
        case_ids: list[str],
        generations: list[int],
        *,
        eval_seed: int,
    ) -> np.ndarray:
        del case_ids, generations, eval_seed
        self.seen_obs.extend(raw_obs_list)
        return np.zeros((len(raw_obs_list), 8, 10), dtype=np.float32)


def _dot_centroid(img: np.ndarray) -> tuple[float, float]:
    mask = (img[..., 0] > 200) & (img[..., 1] < 80) & (img[..., 2] > 80)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0, "Expected visible magenta point dot pixels"
    return float(xs.mean()), float(ys.mean())


def test_draw_t0_point_dot_resolution_invariance() -> None:
    pt = (0.42, 0.58)
    centroids_224 = []
    areas_224 = []
    for h, w in ((360, 640), (720, 1280), (352, 624)):
        base = np.full((h, w, 3), 80, dtype=np.uint8)
        drawn = draw_t0_point_dot(base, pt)
        assert np.array_equal(base, np.full((h, w, 3), 80, dtype=np.uint8))
        cx, cy = _dot_centroid(drawn)
        assert abs(cx - pt[0] * w) < 1.0
        assert abs(cy - pt[1] * h) < 1.0
        resized = preprocess_molmo_image(drawn, slot="base_0_rgb", crop_mode="default")
        c224 = _dot_centroid(resized)
        centroids_224.append(c224)
        mask = (resized[..., 0] > 200) & (resized[..., 1] < 80) & (resized[..., 2] > 80)
        areas_224.append(int(mask.sum()))

    for c in centroids_224[1:]:
        assert abs(c[0] - centroids_224[0][0]) < 0.6
        assert abs(c[1] - centroids_224[0][1]) < 0.6
    assert max(areas_224) - min(areas_224) <= 8

    sq = draw_t0_point_dot(np.full((224, 224, 3), 60, dtype=np.uint8), (0.5, 0.5))
    assert tuple(sq[112, 112]) == POINT_DOT_FILL_RGB
    assert np.array_equal(draw_t0_point_dot(sq, None), sq)


def test_jitter_t0_point_bounds_and_determinism() -> None:
    rng = np.random.default_rng(123)
    for _ in range(300):
        u, v = jitter_t0_point((0.5, 0.5), rng=rng, jitter_std=0.02, max_jitter=0.03)
        assert abs(u - 0.5) <= 0.03 + 1e-12
        assert abs(v - 0.5) <= 0.03 + 1e-12
        cu, cv = jitter_t0_point(
            (0.005, 0.995), rng=rng, jitter_std=0.05, max_jitter=0.03
        )
        assert 0.0 <= cu <= 1.0 and 0.0 <= cv <= 1.0

    assert jitter_t0_point((0.3, 0.7), rng=None) == (0.3, 0.7)
    r1 = episode_point_dot_rng(
        seed=7, epoch=0, catalog_id="ep:0", camera_name="exterior"
    )
    r2 = episode_point_dot_rng(
        seed=7, epoch=0, catalog_id="ep:0", camera_name="exterior"
    )
    r3 = episode_point_dot_rng(
        seed=7, epoch=1, catalog_id="ep:0", camera_name="exterior"
    )
    assert jitter_t0_point((0.5, 0.5), rng=r1) == jitter_t0_point((0.5, 0.5), rng=r2)
    assert jitter_t0_point((0.5, 0.5), rng=r1) != jitter_t0_point((0.5, 0.5), rng=r3)


def test_qtarget_point_dot_static_episode_prompt_and_compat(tmp_path: Path) -> None:
    rows = [
        {
            "catalog_id": "ep:0",
            "source_group_id": "g:0",
            "schema_id": "demo",
            "data_file": "/tmp/ep0.parquet",
            "frames": 6,
            "core_range": [0, 6],
            "anchor_indices": [0, 1, 2, 3],
            "fps": 15.0,
            "videos": _sample_videos(),
            "task": "Pick up the red cube.",
        }
    ]
    _write_minimal_manifest(tmp_path, rows)
    cue_path = tmp_path / "d18_t0_point_cue.npz"
    summary = build_from_bbox_records(
        [
            {
                "catalog_id": "ep:0",
                "bbox_primary_xyxy": [0.20, 0.30, 0.40, 0.50],
                "bbox_aux_xyxy": [0.60, 0.50, 0.80, 0.70],
                "valid_bbox_primary": True,
                "valid_bbox_aux": True,
            }
        ],
        cue_path,
        dataset_dir=tmp_path,
    )
    assert summary["valid_entries"] == 2

    def _make_ds(**kwargs: Any) -> CanonicalQtargetDataset:
        ds = CanonicalQtargetDataset(
            tmp_path, model_path=tmp_path, action_horizon=4, **kwargs
        )
        ds._cache = _StubNumericCache()
        ds._video_cache = _StubVideoCache()
        ds._model_transform = lambda obs: dict(obs)
        ds._model_action_dim = 8
        ds._discrete_state_input = False
        return ds

    # Backward compatibility when target_cue_mode is default or None.
    ds_def = _make_ds(split="train")
    ds_none = _make_ds(split="train", target_cue_mode=None)
    assert ds_def.manifest_fingerprint == ds_none.manifest_fingerprint
    assert ds_def[0]["observation"]["prompt"] == "Pick up the red cube."
    assert ds_none[0]["observation"]["prompt"] == "Pick up the red cube."
    with pytest.raises(ValueError, match="point_dot"):
        _make_ds(split="train", target_cue_mode="point_dot")

    # Static t=0 dot identical across steps t=0..3 even with train jitter enabled.
    ds_dot = _make_ds(
        split="train",
        target_cue_path=cue_path,
        target_cue_mode="point_dot",
        target_cue_jitter_std=0.015,
        target_cue_max_jitter=0.03,
    )
    samples_ep0 = [ds_dot[(i, None, 0)] for i in range(4)]
    img0 = samples_ep0[0]["observation"]["image"]["base_0_rgb"]
    for s in samples_ep0:
        assert s["observation"]["prompt"] == TARGET_PROMPT
        assert "target_heatmap" not in s["observation"]
        assert np.array_equal(s["observation"]["image"]["base_0_rgb"], img0)
        assert np.all(s["observation"]["image"]["left_wrist_0_rgb"][:, :, 0] <= 100)
    assert not np.array_equal(
        ds_dot[(0, None, 1)]["observation"]["image"]["base_0_rgb"], img0
    )

    # Swap external slot selects auxiliary camera's t=0 point (0.7, 0.6).
    ds_swap = _make_ds(
        split="train",
        target_cue_path=cue_path,
        target_cue_mode="point_dot",
        target_cue_jitter_std=0.0,
        external_slot_swap_prob=1.0,
    )
    cx_swap, _ = _dot_centroid(ds_swap[0]["observation"]["image"]["base_0_rgb"])
    assert abs(cx_swap - 0.7 * 224.0) < 1.0

    # Val split applies zero jitter and matches eval rendering byte-for-byte.
    ds_val = _make_ds(
        split="val", target_cue_path=cue_path, target_cue_mode="point_dot"
    )
    val_img = ds_val[0]["observation"]["image"]["base_0_rgb"]
    raw_ext = np.full((360, 640, 3), 40, dtype=np.uint8)
    eval_prep = prepare_qtarget_obs_dict(
        {
            "raw_images": {
                "base_0_rgb": draw_t0_point_dot(raw_ext, (0.30, 0.40)),
                "left_wrist_0_rgb": np.full((360, 640, 3), 100, dtype=np.uint8),
            },
            "state": np.zeros((8,), dtype=np.float32),
            "state_mask": np.ones((8,), dtype=bool),
            "prompt": TARGET_PROMPT,
        },
        crop_mode="default",
        source_schema="demo",
    )
    assert np.array_equal(val_img, eval_prep["image"]["base_0_rgb"])


def test_legacy_cue_builder_freezes_t0_only(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.npz"
    pts = np.zeros((4, 2, 2), dtype=np.float32)
    pts[0] = [[0.20, 0.30], [0.20, 0.30]]
    pts[1:] = [[0.85, 0.90], [0.85, 0.90]]
    np.savez(
        legacy,
        **{
            "ep:0/exterior/points": pts,
            "ep:0/exterior/num_points": np.array([2, 2, 2, 2], dtype=np.int32),
        },
    )
    out = tmp_path / "frozen.npz"
    build_from_legacy_cue_npz(legacy, out)
    table = load_t0_point_cue_table(out)
    assert np.allclose(table["ep:0/exterior"], (0.20, 0.30), atol=1e-5)


def test_runner_wrapper_vllm_once_and_counterfactual_swap(tmp_path: Path) -> None:
    assert (
        normalize_vlm_chat_url("http://127.0.0.1:8000")
        == "http://127.0.0.1:8000/v1/chat/completions"
    )
    assert (
        select_counterfactual_distractor(
            "akita_black_bowl_1", ["ramekin_1", "akita_black_bowl_2", "cookies_1"]
        )
        == "akita_black_bowl_2"
    )

    # Projection is exact inverse of unproject_pixel_to_base.
    cam_entry = {
        "cam2base_cv": np.eye(4, dtype=np.float64).tolist(),
        "intrinsics": [500.0, 500.0, 320.0, 180.0],
        "image_size": [640, 360],
    }
    depth = np.full((360, 640), 1.2, dtype=np.float32)
    p3 = unproject_pixel_to_base(
        depth, cam_entry["intrinsics"], np.eye(4), 0.35 * 640, 0.62 * 360
    )
    assert p3 is not None
    uv = project_base_point_to_norm_xy(p3, cam_entry)
    assert uv is not None and np.allclose(uv, (0.35, 0.62), atol=1e-4)

    calls: list[str] = []

    def _fake_query(opener, url, model, rgb, prompt, *, role="target"):
        del opener, url, model, rgb, role
        calls.append(prompt)
        return (420.0, 580.0), 12.3, None, '{"x": 420, "y": 580}'

    spy = _SpyPolicy()
    wrapper = PointDotPolicyWrapper(
        spy,
        source="vllm_point",
        env_name="libero",
        vlm_url="http://127.0.0.1:8000",
        query_fn=_fake_query,
    )
    raw_ext = np.full((360, 640, 3), 50, dtype=np.uint8)
    raw_wri = np.full((360, 640, 3), 90, dtype=np.uint8)
    obs = {
        "raw_images": {"base_0_rgb": raw_ext, "left_wrist_0_rgb": raw_wri},
        "state": np.zeros((8,), dtype=np.float32),
        "state_mask": np.ones((8,), dtype=bool),
        "prompt": "Pick up the black bowl between the plate and the ramekin.",
    }
    for gen in (0, 1, 2):
        wrapper.predict_batch([obs], ["c0"], [gen], eval_seed=0)
    assert len(calls) == 1
    assert wrapper.case_trace["c0"]["query_count"] == 1
    assert np.array_equal(raw_ext, np.full((360, 640, 3), 50, dtype=np.uint8))
    for seen in spy.seen_obs:
        assert seen["prompt"] == TARGET_PROMPT
        assert np.array_equal(
            seen["raw_images"]["base_0_rgb"],
            spy.seen_obs[0]["raw_images"]["base_0_rgb"],
        )

    # Counterfactual swap: identical RGB, wrist, state & prompt; only dot moves to distractor.
    oracle_pts = {
        "c0": {
            "target_xy": (0.25, 0.45),
            "distractor_xy": (0.75, 0.55),
            "distractor_name": "akita_black_bowl_2",
        }
    }
    spy_tgt, spy_swp = _SpyPolicy(), _SpyPolicy()
    w_tgt = PointDotPolicyWrapper(
        spy_tgt, source="oracle_t0", env_name="libero", oracle_points=oracle_pts
    )
    w_swp = PointDotPolicyWrapper(
        spy_swp,
        source="oracle_t0",
        env_name="libero",
        oracle_points=oracle_pts,
        counterfactual_swap=True,
    )
    w_tgt.predict_batch([obs], ["c0"], [0], eval_seed=0)
    w_swp.predict_batch([obs], ["c0"], [0], eval_seed=0)
    o_t, o_s = spy_tgt.seen_obs[0], spy_swp.seen_obs[0]
    assert o_t["prompt"] == o_s["prompt"] == TARGET_PROMPT
    assert np.array_equal(
        o_t["raw_images"]["left_wrist_0_rgb"], o_s["raw_images"]["left_wrist_0_rgb"]
    )
    assert np.array_equal(o_t["state"], o_s["state"])
    ct = _dot_centroid(o_t["raw_images"]["base_0_rgb"])
    cs = _dot_centroid(o_s["raw_images"]["base_0_rgb"])
    assert abs(ct[0] - 0.25 * 640) < 1.0 and abs(cs[0] - 0.75 * 640) < 1.0
    assert w_swp.case_trace["c0"]["swapped"] is True

    with pytest.raises(ValueError, match="counterfactual-swap"):
        run_eval(
            env_name="libero",
            panel_path=tmp_path / "p.json",
            label="x",
            model_path="m",
            ref_assets=None,
            out_dir=tmp_path,
            t0_point_dot_source="none",
            counterfactual_swap=True,
        )


def test_validate_sft_contract_accepts_point_dot_fields() -> None:
    cfg = OmegaConf.create(
        {
            "cluster": {"component_placement": {"actor": "0-7"}},
            "runner": {"max_steps": 1000, "save_interval": 500},
            "data": {
                "official": {
                    "target_cue_path": "d18_t0_point_cue.npz",
                    "target_cue_mode": "point_dot",
                }
            },
            "actor": {
                "micro_batch_size": 16,
                "global_batch_size": 128,
                "optim": {"lr": 1e-5, "min_lr": 1e-6, "lr_warmup_steps": 50},
                "fsdp_config": {"sharding_strategy": "full_shard"},
                "model": {"openpi": {}},
            },
        }
    )
    errs, _ = validate_train_config(cfg)
    assert errs == []
