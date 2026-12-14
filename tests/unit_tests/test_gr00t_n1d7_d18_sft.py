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

"""Unit and GPU smoke tests for GR00T-N1.7 D18 SFT and cross-sim policy bridge."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SFT_DIR = REPO_ROOT / "examples" / "sft"
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))

HAS_GR00T = importlib.util.find_spec("gr00t") is not None
DEFAULT_GR00T_MODEL = Path(
    os.environ.get("TEST_GR00T_MODEL_PATH", "/mnt/public/daibo/models/GR00T-N1.7-3B")
)
DEFAULT_BACKBONE_MODEL = Path(
    os.environ.get(
        "TEST_GR00T_BACKBONE_PATH", "/mnt/public/daibo/models/Cosmos-Reason2-2B"
    )
)
DEFAULT_D18_REF_ASSETS = Path(
    os.environ.get(
        "TEST_D18_REF_ASSETS",
        "/mnt/public/daibo/pickup/models/d18_m0_vanilla_4ep/global_step_11334/actor/upstream_assets/canonical_qtarget.json",
    )
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_video(path: Path, *, num_frames: int = 12, fps: int = 15) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 640
        stream.height = 360
        stream.pix_fmt = "yuv420p"
        for idx in range(num_frames):
            rgb = np.full((360, 640, 3), fill_value=(idx * 17) % 250, dtype=np.uint8)
            rgb[:, :320, 0] = 200
            rgb[:180, :, 1] = 120
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def _make_synthetic_d18_dataset(
    root: Path, *, with_3d_wrist_rand: bool = False
) -> Path:
    """Create a minimal valid canonical_qtarget H8/D10 ee_local_delta_pose6d dataset."""
    from rlinf.data.datasets.openpi.manifest_index import build_manifest_indexes
    from rlinf.data.datasets.openpi_official.qtarget import RECIPE

    root.mkdir(parents=True, exist_ok=True)
    n_frames = 14
    fps = 15.15
    q0 = np.array([0.0, -0.2, 0.0, -2.5, 0.05, 2.3, -0.05, 0.06], dtype=np.float32)
    states = np.stack(
        [
            q0
            + np.array([0.005 * i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            for i in range(n_frames)
        ],
        axis=0,
    )
    actions = states.copy()
    actions[:, 7] = np.where(np.arange(n_frames) >= 7, 1.0, 0.0).astype(np.float32)
    state_masks = np.ones((n_frames, 8), dtype=bool)
    timestamps = (np.arange(n_frames, dtype=np.float64) / fps).astype(np.float64)

    parquet_path = root / "ep_0000.parquet"
    table = pa.table(
        {
            "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 8)),
            "observation.state": pa.array(
                states.tolist(), type=pa.list_(pa.float32(), 8)
            ),
            "observation.state_mask": pa.array(
                state_masks.tolist(), type=pa.list_(pa.bool_(), 8)
            ),
            "timestamp": pa.array(timestamps, type=pa.float64()),
        }
    )
    pq.write_table(table, parquet_path)

    ext0_path = root / "videos" / "exterior_1_left" / "ep_0000.mp4"
    ext1_path = root / "videos" / "exterior_2_left" / "ep_0000.mp4"
    wri_path = root / "videos" / "wrist_left" / "ep_0000.mp4"
    _write_synthetic_video(ext0_path, num_frames=n_frames, fps=15)
    _write_synthetic_video(ext1_path, num_frames=n_frames, fps=15)
    _write_synthetic_video(wri_path, num_frames=n_frames, fps=15)

    row = {
        "catalog_id": "synthetic:0",
        "schema_id": "molmobot",
        "source_group_id": "synthetic_group",
        "data_file": str(parquet_path),
        "row_offset": 0,
        "frames": n_frames,
        "fps": fps,
        "anchor_indices": [0, 1, 2, 3],
        "core_range": [0, n_frames],
        "task": "pick up the red block",
        "timestamp_feature": "timestamp",
        "videos": {
            "base_0_rgb": {
                "path": str(ext0_path),
                "from_timestamp": 0.0,
                "feature": "observation.images.exterior_1_left",
                "role": "external",
            },
            "left_wrist_0_rgb": {
                "path": str(wri_path),
                "from_timestamp": 0.0,
                "feature": "observation.images.wrist_left",
                "role": "wrist",
            },
            "base_1_rgb": {
                "path": str(ext1_path),
                "from_timestamp": 0.0,
                "feature": "observation.images.exterior_2_left",
                "role": "external",
            },
        },
    }
    train_jsonl = root / "train.jsonl"
    train_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (root / "val.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (root / "test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    anchors_file = root / "statistics_anchors.json"
    anchors_file.write_text(json.dumps({"synthetic:0": [0, 1, 2, 3]}) + "\n")
    anchors_sha = _sha256(anchors_file)

    norm = {
        "version": 2,
        "target_recipe": RECIPE,
        "sampling_unit": "episode",
        "action_horizon": 8,
        "action_dim": 10,
        "model_adapter": {"action_representation": "ee_local_delta_pose6d"},
        "stats_budget_per_schema": 4,
        "schemas": {
            "molmobot": {
                "weight": 1.0,
                "robot_identity": {
                    "robot_type": "franka_fr3",
                    "gripper_type": "robotiq_2f85",
                },
                "state": {
                    "mean": [0.0, -0.2, 0.0, -2.5, 0.05, 2.3, -0.05, 0.06],
                    "std": [0.2, 0.3, 0.2, 0.2, 0.2, 0.3, 0.7, 0.025],
                    "q01": [-0.36, -0.84, -0.50, -2.91, -0.38, 1.45, -1.83, 0.007],
                    "q99": [0.39, 0.35, 0.49, -1.89, 0.44, 2.91, 1.70, 0.087],
                    "transform": "quantile",
                },
                "action": {
                    "mean": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5],
                    "std": [0.03, 0.03, 0.05, 0.05, 0.14, 0.04, 0.14, 0.05, 0.04, 0.5],
                    "q01": [
                        -0.07,
                        -0.10,
                        -0.08,
                        0.72,
                        -0.57,
                        -0.13,
                        -0.55,
                        0.72,
                        -0.10,
                        0.0,
                    ],
                    "q99": [0.11, 0.11, 0.18, 1.0, 0.55, 0.12, 0.57, 1.0, 0.13, 1.0],
                    "transform": "quantile",
                },
            }
        },
        "source_contract_sha256": "0" * 64,
        "statistics_anchors_sha256": anchors_sha,
    }
    norm_path = root / "normalization.json"
    norm_path.write_text(json.dumps(norm, indent=2) + "\n", encoding="utf-8")

    contract = {
        "files": {
            "train.jsonl": _sha256(train_jsonl),
            "val.jsonl": _sha256(root / "val.jsonl"),
            "test.jsonl": _sha256(root / "test.jsonl"),
            "normalization.json": _sha256(norm_path),
            "statistics_anchors.json": anchors_sha,
        }
    }
    (root / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    build_manifest_indexes(root)

    if with_3d_wrist_rand:
        (root / "COLLECTION_CONFIG.json").write_text(
            json.dumps(
                {
                    "randomization": {
                        "wrist_rpy_deg": [-12.0, 12.0],
                        "fovy_scale_range": [0.88, 1.12],
                    }
                }
            )
            + "\n"
        )
    return root


def _make_dummy_gr00t_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "Gr00tN1d7",
                "architectures": ["Gr00tN1d7"],
                "action_horizon": 40,
                "max_state_dim": 132,
                "max_action_dim": 132,
                "model_name": "nvidia/Cosmos-Reason2-2B",
            }
        )
        + "\n"
    )
    (root / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Gr00tN1d7Processor",
                "processor_kwargs": {
                    "modality_configs": {},
                    "use_percentiles": True,
                    "use_mean_std": False,
                    "image_crop_size": [230, 230],
                    "image_target_size": [256, 256],
                    "shortest_image_edge": 256,
                    "crop_fraction": 0.95,
                    "color_jitter_params": {
                        "brightness": 0.3,
                        "contrast": 0.4,
                        "saturation": 0.5,
                        "hue": 0.08,
                    },
                    "random_rotation_angle": 0,
                    "max_state_dim": 132,
                    "max_action_dim": 132,
                    "max_action_horizon": 40,
                    "use_relative_action": True,
                    "use_albumentations": True,
                    "state_dropout_prob": 0.2,
                },
            }
        )
        + "\n"
    )
    return root


def test_preprocess_molmo_image_pil_fallback_and_256_size() -> None:
    from PIL import Image

    from rlinf.data.datasets.openpi_official.image import (
        _resize_with_pad_pil,
        preprocess_molmo_image,
    )

    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)

    out_224 = preprocess_molmo_image(raw, slot="base_0_rgb", crop_mode="ext11_wrist43")
    out_256 = preprocess_molmo_image(
        raw, slot="left_wrist_0_rgb", crop_mode="ext11_wrist43", target_size=256
    )
    assert out_224.shape == (224, 224, 3) and out_224.dtype == np.uint8
    assert out_256.shape == (256, 256, 3) and out_256.dtype == np.uint8

    # Verify PIL fallback matches openpi_client.image_tools when installed.
    pil_out = np.asarray(
        _resize_with_pad_pil(Image.fromarray(raw), 224, 224, Image.BILINEAR)
    )
    try:
        from openpi_client.image_tools import resize_with_pad

        ref_out = resize_with_pad(raw, 224, 224)
        np.testing.assert_array_equal(pil_out, ref_out)
    except ModuleNotFoundError:
        assert pil_out.shape == (224, 224, 3)


def test_canonical_processor_kwargs_d18_and_contract_validation(tmp_path: Path) -> None:
    from validate_sft_contract import load_hydra_cfg, validate_sft_contract

    from evaluations.vla_sim.gr00t_policy import is_gr00t_checkpoint
    from rlinf.data.datasets.gr00t.sft import (
        GR00T_PROJECTOR_INDEX,
        canonical_processor_kwargs,
    )

    dummy_model = _make_dummy_gr00t_dir(tmp_path / "gr00t_ckpt")
    dummy_backbone = tmp_path / "backbone"
    dummy_backbone.mkdir()
    assert is_gr00t_checkpoint(dummy_model)

    kwargs = canonical_processor_kwargs(
        dummy_model,
        dummy_backbone,
        action_dim=10,
        action_horizon=8,
        image_target_size=256,
        disable_processor_aug=True,
    )
    assert kwargs["max_state_dim"] == 132
    assert kwargs["max_action_dim"] == 132
    assert kwargs["max_action_horizon"] == 40
    assert kwargs["color_jitter_params"] is None
    assert kwargs["crop_fraction"] == 1.0
    assert kwargs["image_target_size"] == [256, 256]
    assert kwargs["use_percentiles"] is False
    assert kwargs["use_relative_action"] is False
    assert kwargs["state_dropout_prob"] == 0.0
    for tag in ("new_embodiment", "canonical_views_3", "canonical_views_7"):
        assert kwargs["embodiment_id_mapping"][tag] == GR00T_PROJECTOR_INDEX
        act_cfg = kwargs["modality_configs"][tag]["action"]
        assert act_cfg["delta_indices"] == list(range(8))
        assert act_cfg["modality_keys"] == ["arm", "gripper"]
        assert len(kwargs["statistics"][tag]["action"]["arm"]["mean"]) == 9
        assert len(kwargs["statistics"][tag]["action"]["gripper"]["mean"]) == 1

    ds_dir = _make_synthetic_d18_dataset(
        tmp_path / "d18_synth", with_3d_wrist_rand=True
    )
    cfg_path = REPO_ROOT / "examples/sft/config/franka_pickup_sft_gr00t_n1d7_d18.yaml"
    cfg = load_hydra_cfg(
        cfg_path,
        overrides=[
            f"data.train_data_paths={ds_dir}",
            "data.samples_per_epoch=384",
            f"actor.model.model_path={dummy_model}",
            f"actor.model.backbone_model_path={dummy_backbone}",
            f"runner.logger.log_path={tmp_path / 'logs'}",
        ],
    )
    report = validate_sft_contract(cfg, sample_episodes=1, frames_per_episode=2)
    assert report.ok, (
        f"Expected GR00T D18 config to pass contract validation: {report.errors}"
    )

    # Negative check: 2D wrist_geom_aug=true must still be rejected on 3D-randomized data.
    bad_cfg = load_hydra_cfg(
        cfg_path,
        overrides=[
            f"data.train_data_paths={ds_dir}",
            "data.samples_per_epoch=384",
            "data.official.wrist_geom_aug=true",
            f"actor.model.model_path={dummy_model}",
            f"actor.model.backbone_model_path={dummy_backbone}",
            f"runner.logger.log_path={tmp_path / 'logs'}",
        ],
    )
    bad_report = validate_sft_contract(bad_cfg, sample_episodes=1, frames_per_episode=2)
    assert not bad_report.ok
    assert any("Double wrist distortion forbidden" in err for err in bad_report.errors)


def test_policy_bridge_http_and_unix_roundtrip(tmp_path: Path) -> None:
    from evaluations.vla_sim.policy import load_vla_sim_policy
    from evaluations.vla_sim.policy_bridge import (
        RemoteVlaSimPolicy,
        start_policy_bridge_server,
        stop_policy_bridge_server,
    )

    class _StubPolicy:
        action_horizon = 8
        action_dim = 10
        action_representation = "ee_local_delta_pose6d"
        crop_mode = "ext11_wrist43"
        source_schema = "molmobot"
        exec_chunk = 8

        @property
        def metadata(self) -> dict:
            return {"model_type": "gr00t_n1d7", "path": "stub"}

        def predict_batch(self, raw_obs_list, case_ids, generations, *, eval_seed):
            out = np.zeros((len(raw_obs_list), 8, 10), dtype=np.float32)
            for idx, (obs, cid, gen) in enumerate(
                zip(raw_obs_list, case_ids, generations, strict=True)
            ):
                base_val = float(obs["raw_images"]["base_0_rgb"].mean()) / 255.0
                out[idx, :, 0] = base_val + 0.01 * (gen + eval_seed)
                out[idx, :, 1:9] = obs["state"][:8]
                out[idx, :, 9] = float(len(cid) % 2)
            return out

    stub = _StubPolicy()
    obs_list = [
        {
            "raw_images": {
                "base_0_rgb": np.full((360, 640, 3), 50 + 40 * i, dtype=np.uint8),
                "left_wrist_0_rgb": np.full((360, 640, 3), 80 + 20 * i, dtype=np.uint8),
            },
            "state": np.linspace(-0.2, 0.2, 8, dtype=np.float32) + 0.05 * i,
            "state_mask": np.ones((8,), dtype=bool),
            "prompt": f"pick object {i}",
        }
        for i in range(2)
    ]
    expected = stub.predict_batch(obs_list, ["c0", "c1"], [0, 2], eval_seed=42)

    # HTTP loopback
    http_srv, http_thr, http_ep = start_policy_bridge_server(
        stub, host="127.0.0.1", port=0
    )
    try:
        client = load_vla_sim_policy(http_ep)
        assert isinstance(client, RemoteVlaSimPolicy)
        assert client.health()["status"] == "ok"
        assert client.action_horizon == 8 and client.action_dim == 10
        assert client.crop_mode == "ext11_wrist43"
        got = client.predict_batch(obs_list, ["c0", "c1"], [0, 2], eval_seed=42)
        np.testing.assert_array_equal(got, expected)
    finally:
        stop_policy_bridge_server(http_srv, http_thr)

    # Unix domain socket
    sock_path = tmp_path / "gr00t_policy.sock"
    uds_srv, uds_thr, uds_ep = start_policy_bridge_server(stub, unix_socket=sock_path)
    try:
        client_uds = load_vla_sim_policy(uds_ep)
        assert isinstance(client_uds, RemoteVlaSimPolicy)
        got_uds = client_uds.predict_batch(obs_list, ["c0", "c1"], [0, 2], eval_seed=42)
        np.testing.assert_array_equal(got_uds, expected)
    finally:
        stop_policy_bridge_server(uds_srv, uds_thr, unix_socket=sock_path)


@pytest.mark.skipif(
    not (
        HAS_GR00T and DEFAULT_GR00T_MODEL.is_dir() and DEFAULT_BACKBONE_MODEL.is_dir()
    ),
    reason="Requires gr00t venv and local GR00T-N1.7-3B + Cosmos-Reason2-2B weights",
)
def test_gr00t_d18_dataset_collation(tmp_path: Path) -> None:
    from validate_sft_contract import load_hydra_cfg

    from rlinf.data.datasets.gr00t import build_gr00t_sft_dataloader

    ds_dir = _make_synthetic_d18_dataset(tmp_path / "d18_synth")
    cfg = load_hydra_cfg(
        REPO_ROOT / "examples/sft/config/franka_pickup_sft_gr00t_n1d7_d18.yaml",
        overrides=[
            f"data.train_data_paths={ds_dir}",
            "data.samples_per_epoch=4",
            "data.num_workers=0",
            "actor.micro_batch_size=2",
            "actor.global_batch_size=2",
            f"actor.model.model_path={DEFAULT_GR00T_MODEL}",
            f"actor.model.backbone_model_path={DEFAULT_BACKBONE_MODEL}",
            f"runner.logger.log_path={tmp_path / 'logs'}",
        ],
    )
    loader, info = build_gr00t_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=str(ds_dir)
    )
    assert info["action_horizon"] == 8
    assert info["action_dim"] == 10
    assert info["gr00t_contract"]["image_crop_mode"] == "ext11_wrist43"
    assert info["gr00t_contract"]["image_target_size"] == 256

    batch = next(iter(loader))
    inputs = batch["inputs"]
    assert inputs["action"].shape == (2, 40, 132)
    assert inputs["action_mask"].shape == (2, 40, 132)
    assert inputs["state"].shape == (2, 1, 132)
    assert inputs["action_mask"][:, :8, :10].sum().item() > 0
    assert inputs["action_mask"][:, 8:, :].sum().item() == 0
    assert inputs["action_mask"][:, :, 10:].sum().item() == 0
    assert inputs["action"][:, 8:, :].abs().max().item() == 0.0
    assert inputs["action"][:, :, 10:].abs().max().item() == 0.0
    assert inputs["state"][:, :, 8:].abs().max().item() == 0.0


@pytest.mark.skipif(
    not (
        HAS_GR00T
        and torch.cuda.is_available()
        and DEFAULT_GR00T_MODEL.is_dir()
        and DEFAULT_BACKBONE_MODEL.is_dir()
        and DEFAULT_D18_REF_ASSETS.is_file()
    ),
    reason="Requires CUDA GPU, gr00t venv, local GR00T-N1.7-3B weights, and D18 ref assets",
)
def test_gr00t_n1d7_gpu_sft_2step_and_policy_bridge_e2e(tmp_path: Path) -> None:
    from validate_sft_contract import load_hydra_cfg

    from evaluations.vla_sim.gr00t_policy import Gr00tVlaSimPolicy, is_gr00t_checkpoint
    from evaluations.vla_sim.policy import load_vla_sim_policy
    from evaluations.vla_sim.policy_bridge import (
        RemoteVlaSimPolicy,
        start_policy_bridge_server,
        stop_policy_bridge_server,
    )
    from rlinf.data.datasets.gr00t import (
        build_gr00t_sft_contract,
        build_gr00t_sft_dataloader,
    )
    from rlinf.data.datasets.openpi_official.qtarget import (
        QtargetOutputTransform,
        save_qtarget_assets,
    )
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import get_model

    ds_dir = _make_synthetic_d18_dataset(tmp_path / "d18_gpu_synth")
    cfg = load_hydra_cfg(
        REPO_ROOT / "examples/sft/config/franka_pickup_sft_gr00t_n1d7_d18.yaml",
        overrides=[
            f"data.train_data_paths={ds_dir}",
            "data.samples_per_epoch=4",
            "data.num_workers=0",
            "actor.micro_batch_size=2",
            "actor.global_batch_size=2",
            f"actor.model.model_path={DEFAULT_GR00T_MODEL}",
            f"actor.model.backbone_model_path={DEFAULT_BACKBONE_MODEL}",
            f"runner.logger.log_path={tmp_path / 'logs'}",
        ],
    )
    loader, _ = build_gr00t_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=str(ds_dir)
    )
    batches = [b for _, b in zip(range(2), loader, strict=False)]
    assert len(batches) == 2

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = get_model(cfg.actor.model, torch_dtype=torch.bfloat16).to("cuda:0")
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-5
    )

    slices = (slice(None), slice(0, 3), slice(3, 9), slice(9, 10))
    step_times: list[float] = []
    losses: list[float] = []
    for batch in batches:
        torch.cuda.synchronize()
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        out = model(
            forward_type=ForwardType.SFT,
            data=batch,
            return_loss_statistics=True,
            loss_statistic_slices=slices,
        )
        loss = out["loss"]
        assert torch.isfinite(loss).all()
        assert out["loss_statistics"].shape == (2, 4, 3)
        assert torch.isfinite(out["loss_statistics"]).all()
        loss.backward()
        backbone_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in model.backbone.parameters()
        )
        head_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in model.action_head.parameters()
        )
        assert backbone_grad and head_grad
        optimizer.step()
        torch.cuda.synchronize()
        step_times.append(time.monotonic() - t0)
        losses.append(float(loss.detach().cpu().item()))

    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    print(
        f"[GR00T-N1.7-3B GPU SFT smoke bs=2 bf16] losses={losses}, "
        f"step_times_s={[round(t, 3) for t in step_times]}, peak_hbm_gib={peak_gib:.2f}",
        flush=True,
    )

    # Save FSDP-style checkpoint contract and verify reload + inference + bridge.
    ckpt_root = tmp_path / "saved_ckpt"
    actor_dir = ckpt_root / "actor"
    (actor_dir / "model_state_dict").mkdir(parents=True)
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        actor_dir / "model_state_dict" / "full_weights.pt",
    )
    model.config.save_pretrained(actor_dir)
    model._modality_transform.save_pretrained(actor_dir / "processor")
    save_qtarget_assets(
        ds_dir, actor_dir / "upstream_assets", image_crop_mode="ext11_wrist43"
    )
    (actor_dir / "upstream_assets" / "gr00t_sft_contract.json").write_text(
        json.dumps(
            build_gr00t_sft_contract(
                action_dim=10,
                action_horizon=8,
                action_representation="ee_local_delta_pose6d",
                target_hz="source_native",
                image_crop_mode="ext11_wrist43",
                image_target_size=256,
                disable_processor_aug=True,
                backbone_model_name=str(model.config.model_name),
            ),
            indent=2,
        )
        + "\n"
    )

    del optimizer, model
    torch.cuda.empty_cache()

    assert is_gr00t_checkpoint(ckpt_root)
    policy = load_vla_sim_policy(
        ckpt_root,
        device="cuda:0",
        exec_chunk=8,
        num_steps=4,
        backbone_model_path=DEFAULT_BACKBONE_MODEL,
        precision="bf16",
    )
    assert isinstance(policy, Gr00tVlaSimPolicy)
    assert policy.action_horizon == 8 and policy.action_dim == 10
    assert policy.crop_mode == "ext11_wrist43"

    raw_obs_list = [
        {
            "raw_images": {
                "base_0_rgb": np.full((360, 640, 3), 120 + 10 * i, dtype=np.uint8),
                "left_wrist_0_rgb": np.full((360, 640, 3), 90 + 15 * i, dtype=np.uint8),
            },
            "state": np.array(
                [0.0, -0.2, 0.0, -2.5, 0.05, 2.3, -0.05, 0.06], dtype=np.float32
            ),
            "state_mask": np.ones((8,), dtype=bool),
            "prompt": "pick up the red block",
        }
        for i in range(2)
    ]

    pred_local = policy.predict_batch(
        raw_obs_list, ["case_0", "case_1"], [0, 0], eval_seed=0
    )
    pred_repeat = policy.predict_batch(
        raw_obs_list, ["case_0", "case_1"], [0, 0], eval_seed=0
    )
    assert pred_local.shape == (2, 8, 10)
    assert pred_local.dtype == np.float32
    assert np.isfinite(pred_local).all()
    np.testing.assert_allclose(pred_local, pred_repeat, atol=1e-5, rtol=1e-5)

    base_delta = policy.predict_base_delta_batch(
        raw_obs_list, ["case_0", "case_1"], [0, 0], eval_seed=0
    )
    assert base_delta.shape == (2, 8, 10)
    assert np.isfinite(base_delta).all()
    # Cross-check QtargetOutputTransform contract directly
    qout = QtargetOutputTransform(policy.assets)
    assert qout.action_width == 10

    # Verify HTTP and Unix-socket policy bridge produce bit-identical predictions.
    srv, thr, http_ep = start_policy_bridge_server(policy, host="127.0.0.1", port=0)
    try:
        remote = load_vla_sim_policy(http_ep)
        assert isinstance(remote, RemoteVlaSimPolicy)
        t_inf0 = time.monotonic()
        pred_http = remote.predict_batch(
            raw_obs_list, ["case_0", "case_1"], [0, 0], eval_seed=0
        )
        t_inf = time.monotonic() - t_inf0
        np.testing.assert_allclose(pred_http, pred_local, atol=1e-5, rtol=1e-5)
        print(
            f"[GR00T-N1.7-3B HTTP bridge inference bs=2] latency_ms={t_inf * 1000:.1f}",
            flush=True,
        )
    finally:
        stop_policy_bridge_server(srv, thr)

    sock_file = tmp_path / "gr00t_gpu.sock"
    srv_u, thr_u, uds_ep = start_policy_bridge_server(policy, unix_socket=sock_file)
    try:
        remote_u = load_vla_sim_policy(uds_ep)
        pred_uds = remote_u.predict_batch(
            raw_obs_list, ["case_0", "case_1"], [0, 0], eval_seed=0
        )
        np.testing.assert_allclose(pred_uds, pred_local, atol=1e-5, rtol=1e-5)
    finally:
        stop_policy_bridge_server(srv_u, thr_u, unix_socket=sock_file)
