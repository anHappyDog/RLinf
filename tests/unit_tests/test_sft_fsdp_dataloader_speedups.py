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

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.config import SupportedModel, validate_fsdp_cfg
from rlinf.data.datasets.parquet import ParquetEpisodeCache
from rlinf.data.datasets.video import VideoFrameCache
from rlinf.hybrid_engines.fsdp import ShardingStrategy
from rlinf.hybrid_engines.fsdp.utils import create_device_mesh, get_sharding_strategy
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_validate_sft_contract():
    module_name = "validate_sft_contract"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = REPO_ROOT / "examples" / "sft" / "validate_sft_contract.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_fsdp_cfg(
    *,
    strategy: str = "fsdp",
    sharding_strategy: str = "hybrid_shard_zero2",
    hybrid_shard_size=8,
    model_type: str | None = SupportedModel.OPENPI.value,
):
    cfg_dict = {
        "fsdp_config": {
            "strategy": strategy,
            "sharding_strategy": sharding_strategy,
            "hybrid_shard_size": hybrid_shard_size,
            "use_orig_params": True,
            "mixed_precision": {
                "param_dtype": "fp32",
                "reduce_dtype": "fp32",
                "buffer_dtype": "fp32",
            },
        }
    }
    if model_type is not None:
        cfg_dict["model"] = {"model_type": model_type}
    return OmegaConf.create(cfg_dict)


def _make_train_contract_cfg(*, sharding_strategy: str, hybrid_shard_size):
    return OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 3,
                "component_placement": {"actor": "0-23"},
            },
            "runner": {
                "max_steps": 100,
                "save_interval": 50,
            },
            "actor": {
                "global_batch_size": 384,
                "micro_batch_size": 16,
                "optim": {
                    "lr": 1.0e-5,
                    "min_lr": 1.0e-6,
                    "lr_warmup_steps": 10,
                    "total_training_steps": 100,
                },
                "model": {
                    "openpi": {
                        "torch_compile": True,
                        "ae_lowrank_every": 0,
                    }
                },
                "fsdp_config": {
                    "sharding_strategy": sharding_strategy,
                    "hybrid_shard_size": hybrid_shard_size,
                    "save_dcp_checkpoint": False,
                    "ignore_frozen_submodules": False,
                },
            },
        }
    )


def _write_tiny_mp4(path: Path, *, num_frames: int = 4, fps: int = 10) -> None:
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 32
        stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.full((32, 32, 3), fill_value=i * 40, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


# ---------------------------------------------------------------------------
# Opt 3: FSDP1 hybrid_shard_zero2
# ---------------------------------------------------------------------------


def test_get_sharding_strategy_hybrid_shard_zero2():
    assert (
        get_sharding_strategy("hybrid_shard_zero2")
        == ShardingStrategy._HYBRID_SHARD_ZERO2
    )
    assert get_sharding_strategy("hybrid_shard") == ShardingStrategy.HYBRID_SHARD
    assert get_sharding_strategy("full_shard") == ShardingStrategy.FULL_SHARD
    assert get_sharding_strategy("shard_grad_op") == ShardingStrategy.SHARD_GRAD_OP
    assert get_sharding_strategy("no_shard") == ShardingStrategy.NO_SHARD


def test_create_device_mesh_uses_2d_mesh_for_hybrid_shard_zero2(monkeypatch):
    import rlinf.hybrid_engines.fsdp.utils as fsdp_utils

    captured = {}
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        torch.distributed, "new_group", lambda ranks, timeout=None: tuple(ranks)
    )

    def fake_from_group(groups, device_type, *, mesh, mesh_dim_names):
        captured["groups"] = groups
        captured["mesh_shape"] = tuple(mesh.shape)
        captured["mesh_dim_names"] = mesh_dim_names
        return "fake_2d_mesh"

    monkeypatch.setattr(fsdp_utils.DeviceMesh, "from_group", staticmethod(fake_from_group))

    fsdp_cfg = OmegaConf.create(
        {
            "strategy": "fsdp",
            "sharding_strategy": "hybrid_shard_zero2",
            "hybrid_shard_size": 8,
        }
    )
    result = create_device_mesh(world_size=24, fsdp_config=fsdp_cfg)
    assert result == "fake_2d_mesh"
    assert captured["mesh_shape"] == (3, 8)
    assert captured["mesh_dim_names"] == ("ddp", "fsdp")
    assert len(captured["groups"]) == 2


def test_config_accepts_hybrid_shard_zero2_with_valid_shard_size():
    cfg = validate_fsdp_cfg(
        _make_fsdp_cfg(sharding_strategy="hybrid_shard_zero2", hybrid_shard_size=8)
    )
    assert cfg.fsdp_config.sharding_strategy == "hybrid_shard_zero2"
    assert cfg.fsdp_config.hybrid_shard_size == 8

    cfg_hyphen = validate_fsdp_cfg(
        _make_fsdp_cfg(sharding_strategy="hybrid-shard-zero2", hybrid_shard_size=8)
    )
    assert cfg_hyphen.fsdp_config.hybrid_shard_size == 8


@pytest.mark.parametrize("bad_size", [None, 0, 1, True])
@pytest.mark.parametrize(
    "sharding_strategy", ["hybrid_shard_zero2", "hybrid-shard-zero2", "hybrid_shard"]
)
def test_config_rejects_invalid_hybrid_shard_size(sharding_strategy, bad_size):
    with pytest.raises(ValueError, match="requires hybrid_shard_size >= 2"):
        validate_fsdp_cfg(
            _make_fsdp_cfg(
                sharding_strategy=sharding_strategy, hybrid_shard_size=bad_size
            )
        )


def test_config_rejects_fsdp2_hybrid_shard_zero2_for_openpi():
    with pytest.raises(AssertionError, match="hybrid_shard_zero2"):
        validate_fsdp_cfg(
            _make_fsdp_cfg(
                strategy="fsdp2",
                sharding_strategy="hybrid_shard_zero2",
                hybrid_shard_size=8,
            )
        )


def test_validate_sft_contract_hybrid_shard_zero2():
    mod = _load_validate_sft_contract()

    ok_cfg = _make_train_contract_cfg(
        sharding_strategy="hybrid_shard_zero2", hybrid_shard_size=8
    )
    errs, report = mod.validate_train_config(ok_cfg, repo_root=REPO_ROOT)
    assert errs == []
    assert report.sharding_strategy == "hybrid_shard_zero2"
    assert report.hybrid_shard_size == 8

    for sharding in ("hybrid_shard_zero2", "hybrid_shard"):
        none_cfg = _make_train_contract_cfg(
            sharding_strategy=sharding, hybrid_shard_size=None
        )
        errs_none, _ = mod.validate_train_config(none_cfg, repo_root=REPO_ROOT)
        assert any("hybrid_shard_size" in e for e in errs_none), (sharding, errs_none)

        zero_cfg = _make_train_contract_cfg(
            sharding_strategy=sharding, hybrid_shard_size=0
        )
        errs_zero, _ = mod.validate_train_config(zero_cfg, repo_root=REPO_ROOT)
        assert any("hybrid_shard_size" in e for e in errs_zero), (sharding, errs_zero)

        nondiv_cfg = _make_train_contract_cfg(
            sharding_strategy=sharding, hybrid_shard_size=5
        )
        errs_nondiv, _ = mod.validate_train_config(nondiv_cfg, repo_root=REPO_ROOT)
        assert any("NOT divisible" in e for e in errs_nondiv), (sharding, errs_nondiv)


# ---------------------------------------------------------------------------
# Opt 4a: DataLoader (PyAV single-threaded, PyArrow use_threads=False, YAML)
# ---------------------------------------------------------------------------


def test_video_frame_cache_sets_single_thread_count(tmp_path):
    mp4_path = tmp_path / "tiny.mp4"
    _write_tiny_mp4(mp4_path)

    cache = VideoFrameCache(max_files=2)
    try:
        frame = cache.read(str(mp4_path), timestamp=0.1, tolerance_s=0.2)
        assert frame.shape == (32, 32, 3)
        assert frame.dtype == np.uint8
        reader = cache._readers[str(mp4_path)]
        assert reader.streams.video[0].codec_context.thread_count == 1
    finally:
        cache.close()


def test_video_frame_cache_closes_reader_on_thread_count_error(monkeypatch):
    import av

    closed = []

    class BrokenCodecContext:
        @property
        def thread_count(self):
            return 0

        @thread_count.setter
        def thread_count(self, value):
            raise RuntimeError("codec_context failed")

    class FakeReader:
        def __init__(self):
            self.streams = SimpleNamespace(
                video=[SimpleNamespace(codec_context=BrokenCodecContext())]
            )

        def close(self):
            closed.append(True)

    monkeypatch.setattr(av, "open", lambda path, metadata_errors=None: FakeReader())

    cache = VideoFrameCache(max_files=2, max_io_retries=0)
    with pytest.raises(RuntimeError, match="codec_context failed"):
        cache.read("/fake/video.mp4", timestamp=0.0, tolerance_s=0.1)
    assert closed == [True]
    assert "/fake/video.mp4" not in cache._readers


def test_parquet_episode_cache_passes_use_threads_false(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_path = tmp_path / "episode.parquet"
    table = pa.table(
        {
            "action": pa.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "step": pa.array([0, 1, 2], type=pa.int64()),
        }
    )
    pq.write_table(table, parquet_path)

    recorded_kwargs = []
    orig_read_row_group = pq.ParquetFile.read_row_group

    def wrapped_read_row_group(self, i, columns=None, **kwargs):
        recorded_kwargs.append({"i": i, "columns": columns, **kwargs})
        return orig_read_row_group(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", wrapped_read_row_group)

    cache = ParquetEpisodeCache(max_files=2)
    result = cache.read_columns(
        {"data_file": str(parquet_path), "row_offset": 0, "frames": 3},
        ["action", "step"],
    )
    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0].get("use_threads") is False
    np.testing.assert_allclose(
        result["action"], np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    )
    np.testing.assert_array_equal(result["step"], np.array([0, 1, 2]))


def test_stage_yaml_configs_set_video_cache_files_2():
    for name in (
        "franka_pickup_sft_pi05_ee_stage1.yaml",
        "franka_pickup_sft_pi05_ee_stage2_hardreset_aefree.yaml",
    ):
        cfg = OmegaConf.load(REPO_ROOT / "examples" / "sft" / "config" / name)
        assert cfg.data.official.video_cache_files == 2


# ---------------------------------------------------------------------------
# Opt 5: FSDPVlaSftWorker.run_eval train=False dispatch
# ---------------------------------------------------------------------------


class _FakeOfficialDataset:
    schemas = ("franka",)

    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)


class _FakeOfficialLoader:
    def __init__(self, batches):
        self.dataset = _FakeOfficialDataset(batches)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)


def _make_worker_for_eval(cfg, model, eval_loader):
    worker = object.__new__(FSDPVlaSftWorker)
    worker.cfg = cfg
    worker._rank = 0
    worker.device = torch.device("cpu")
    worker.model = model
    worker.amp_context = contextlib.nullcontext()
    worker.worker_timer = contextlib.nullcontext
    worker.eval_data_loader = eval_loader
    return worker


def test_run_eval_passes_train_false_for_official_mixture_openpi(monkeypatch):
    seen_kwargs = []

    class OpenPiModel(torch.nn.Module):
        def forward(self, *, forward_type, data, **kwargs):
            seen_kwargs.append(kwargs)
            assert kwargs["train"] is False
            assert kwargs["return_loss_statistics"] is True
            assert not self.training
            batch_size = data["actions"].shape[0]
            stats = torch.ones((batch_size, 1, 3), dtype=torch.float64)
            return {"loss": torch.tensor(0.5), "loss_statistics": stats}

    cfg = OmegaConf.create(
        {
            "data": {"type": "official_mixture", "official": {}},
            "actor": {
                "seed": 0,
                "model": {"model_type": SupportedModel.OPENPI.value},
            },
        }
    )
    batches = [{"actions": torch.ones(2, 3), "sample_schema": ["franka", "franka"]}]
    worker = _make_worker_for_eval(cfg, OpenPiModel(), _FakeOfficialLoader(batches))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)

    metrics = worker.run_eval()
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["train"] is False
    assert "augmented_flow_loss" in metrics
    assert metrics["augmented_flow_loss"] == pytest.approx(0.5)


def test_run_eval_omits_train_for_official_mixture_openpi_official(monkeypatch):
    seen_kwargs = []

    class OfficialOpenPiModel(torch.nn.Module):
        def forward(
            self,
            *,
            forward_type,
            data,
            return_loss_statistics=False,
            loss_statistic_slices=None,
        ):
            # Signature intentionally rejects unexpected `train` kwarg,
            # matching OfficialOpenPiPolicy.forward.
            seen_kwargs.append(
                {
                    "return_loss_statistics": return_loss_statistics,
                    "loss_statistic_slices": loss_statistic_slices,
                }
            )
            assert return_loss_statistics is True
            assert not self.training
            batch_size = data["actions"].shape[0]
            stats = torch.ones((batch_size, 1, 3), dtype=torch.float64)
            return {"loss": torch.tensor(0.25), "loss_statistics": stats}

    cfg = OmegaConf.create(
        {
            "data": {"type": "official_mixture", "official": {}},
            "actor": {
                "seed": 0,
                "model": {"model_type": SupportedModel.OPENPI_OFFICIAL.value},
            },
        }
    )
    batches = [{"actions": torch.ones(2, 3), "sample_schema": ["franka", "franka"]}]
    worker = _make_worker_for_eval(
        cfg, OfficialOpenPiModel(), _FakeOfficialLoader(batches)
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)

    metrics = worker.run_eval()
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["return_loss_statistics"] is True
    assert "augmented_flow_loss" in metrics
    assert metrics["augmented_flow_loss"] == pytest.approx(0.25)


def test_run_eval_native_mixture_minimal_cfg_without_actor_model(monkeypatch):
    seen_kwargs = []

    class NativeModel(torch.nn.Module):
        def forward(self, *, forward_type, data, **kwargs):
            seen_kwargs.append(kwargs)
            assert kwargs == {"train": False}
            assert not self.training
            return torch.tensor(0.75)

    cfg = OmegaConf.create({"data": {"type": "mixture"}, "actor": {"seed": 0}})
    loader = torch.utils.data.DataLoader([{"actions": torch.ones(2, 3)}], batch_size=1)
    worker = _make_worker_for_eval(cfg, NativeModel(), loader)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)

    metrics = worker.run_eval()
    assert seen_kwargs == [{"train": False}]
    assert metrics == {"loss": pytest.approx(0.75)}
