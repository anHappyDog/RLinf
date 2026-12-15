# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Geo-DiT ``VlaSimPolicy`` evaluation adapter."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from evaluations.vla_sim import geo_dit_policy
from evaluations.vla_sim.geo_dit_policy import (
    BrainBboxClient,
    GeoDitVlaSimPolicy,
    _MoGe2Runner,
    apply_geo_diagnostics,
    is_geo_dit_checkpoint,
    parse_bbox_xyxy,
)
from rlinf.models.embodiment.geo_dit import GeoDitConfig, GeoDitPolicy


def _make_fake_vllm_server(
    responses: list[str],
) -> tuple[ThreadingHTTPServer, list[dict[str, Any]], str]:
    """Start a local OpenAI-compatible fake vLLM chat-completions server."""
    calls: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                idx = len(calls)
                calls.append(body)
            content = responses[min(idx, len(responses) - 1)]
            resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, calls, f"http://{host}:{port}/v1/chat/completions"


class _FakeRawMoGe2(nn.Module):
    """Minimal raw MoGe-2 module stub exercising ``_MoGe2Runner`` padding & scale_head drop."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.scale_head = nn.Linear(1, 1)
        self.seen_calls: list[tuple[tuple[int, ...], int]] = []

    @property
    def dtype(self) -> torch.dtype:
        return self.dummy.dtype

    def forward(self, image: torch.Tensor, num_tokens: int) -> dict[str, torch.Tensor]:
        self.seen_calls.append((tuple(image.shape), int(num_tokens)))
        b, _, h, w = image.shape
        ys = (
            torch.linspace(0.5, 1.5, h, device=image.device)
            .view(1, h, 1)
            .expand(b, h, w)
        )
        xs = (
            torch.linspace(0.1, 0.3, w, device=image.device)
            .view(1, 1, w)
            .expand(b, h, w)
        )
        z = ys + xs + 0.1 * image[:, 0]
        points = torch.stack((xs, ys, z), dim=-1)
        normal = torch.stack(
            (
                torch.zeros_like(z),
                torch.full_like(z, 0.6),
                torch.full_like(z, 0.8),
            ),
            dim=-1,
        )
        mask = torch.full((b, h, w), 0.9, device=image.device)
        return {"points": points, "normal": normal, "mask": mask}


def _fake_recover_focal_shift(
    points: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del mask
    b = points.shape[0]
    return (
        torch.ones((b,), device=points.device, dtype=points.dtype),
        torch.zeros((b,), device=points.device, dtype=points.dtype),
    )


def _write_tiny_geo_dit_ckpt(
    ckpt_dir: Path, *, use_rgb: bool = True, use_wrist_edge: bool = False
) -> None:
    dino_cfg = (
        {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 14,
            "image_size": 28,
        }
        if use_rgb
        else None
    )
    cfg = GeoDitConfig(
        geo_hw=(24, 24),
        patch_size=12,
        rgb_hw=(28, 28),
        dim=32,
        enc_layers=1,
        dec_layers=1,
        heads=4,
        state_dim=8,
        action_horizon=8,
        action_dim=10,
        use_wrist_edge=use_wrist_edge,
        use_rgb=use_rgb,
        dinov2_model_path=None,
        dinov2_config=dino_cfg,
    )
    model = GeoDitPolicy(cfg)
    (ckpt_dir / "actor" / "model_state_dict").mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "actor" / "upstream_assets").mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "actor" / "config.json").write_text(
        json.dumps(cfg.to_dict()), encoding="utf-8"
    )
    torch.save(
        model.state_dict(), ckpt_dir / "actor" / "model_state_dict" / "full_weights.pt"
    )
    qtarget = {
        "image_crop_mode": "default",
        "normalization": {
            "action_horizon": 8,
            "action_dim": 10,
            "model_adapter": {"action_representation": "ee_local_delta_pose6d"},
            "schemas": {
                "molmobot": {
                    "state": {
                        "transform": "mean_std",
                        "mean": [0.0] * 8,
                        "std": [1.0] * 8,
                    },
                    "action": {
                        "transform": "mean_std",
                        "mean": [0.5] * 10,
                        "std": [2.0] * 10,
                    },
                }
            },
        },
    }
    (ckpt_dir / "actor" / "upstream_assets" / "canonical_qtarget.json").write_text(
        json.dumps(qtarget), encoding="utf-8"
    )


def _make_raw_obs(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "raw_images": {
            "base_0_rgb": rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8),
            "left_wrist_0_rgb": rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8),
        },
        "state": np.zeros(8, dtype=np.float32),
        "state_mask": np.ones(8, dtype=bool),
        "prompt": "pick up the red mug",
    }


def test_is_geo_dit_checkpoint(tmp_path: Path) -> None:
    """Detect Geo-DiT checkpoints across config layouts and reject non-Geo-DiT dirs."""
    assert not is_geo_dit_checkpoint(tmp_path / "missing")

    actor_ckpt = tmp_path / "actor_ckpt"
    (actor_ckpt / "actor").mkdir(parents=True)
    (actor_ckpt / "actor" / "config.json").write_text(
        json.dumps(GeoDitConfig(use_rgb=False).to_dict()), encoding="utf-8"
    )
    assert is_geo_dit_checkpoint(actor_ckpt)

    root_ckpt = tmp_path / "root_ckpt"
    root_ckpt.mkdir()
    (root_ckpt / "config.json").write_text(
        json.dumps({"model_type": "geo_dit"}), encoding="utf-8"
    )
    assert is_geo_dit_checkpoint(root_ckpt)

    arch_ckpt = tmp_path / "arch_ckpt"
    arch_ckpt.mkdir()
    (arch_ckpt / "config.json").write_text(
        json.dumps({"architectures": ["GeoDitPolicy"]}), encoding="utf-8"
    )
    assert is_geo_dit_checkpoint(arch_ckpt)

    gr00t_ckpt = tmp_path / "gr00t_ckpt"
    gr00t_ckpt.mkdir()
    (gr00t_ckpt / "config.json").write_text(
        json.dumps({"model_type": "Gr00tN1d7"}), encoding="utf-8"
    )
    assert not is_geo_dit_checkpoint(gr00t_ckpt)

    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    (bad_ckpt / "config.json").write_text("{not-json", encoding="utf-8")
    assert not is_geo_dit_checkpoint(bad_ckpt)


def test_parse_bbox_xyxy() -> None:
    """Parse normalized, 0-1000, JSON, fenced, and malformed VLM responses cleanly."""
    assert parse_bbox_xyxy("[0.1, 0.2, 0.4, 0.8]") == pytest.approx(
        (0.1, 0.2, 0.4, 0.8)
    )
    assert parse_bbox_xyxy("[100, 200, 400, 800]") == pytest.approx(
        (0.1, 0.2, 0.4, 0.8)
    )
    assert parse_bbox_xyxy('{"bbox_2d": [250, 300, 500, 700]}') == pytest.approx(
        (0.25, 0.3, 0.5, 0.7)
    )
    fenced = '```json\n[{"bbox_2d": [120, 240, 360, 480], "label": "cup"}]\n```'
    assert parse_bbox_xyxy(fenced) == pytest.approx((0.12, 0.24, 0.36, 0.48))
    thinking = (
        '<think>maybe [0, 0, 1000, 1000]</think>\n{"bbox_2d": [200, 300, 400, 500]}'
    )
    assert parse_bbox_xyxy(thinking) == pytest.approx((0.2, 0.3, 0.4, 0.5))
    assert parse_bbox_xyxy(
        "[128, 180, 1152, 540]", image_hw=(720, 1280)
    ) == pytest.approx((0.1, 0.25, 0.9, 0.75))

    for bad in (
        "",
        "no object detected",
        "{broken json",
        "[100, 200, 300]",
        "[500, 200, 100, 400]",
        "[100, 500, 400, 500]",
        "[-10, 20, 100, 200]",
        '{"bbox_2d": [true, false, true, true]}',
        "[nan, 0, 1, 1]",
    ):
        assert parse_bbox_xyxy(bad) is None


def test_brain_bbox_client_caching_refresh_and_proxy_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-case caching, periodic refresh, episode reset, and ProxyHandler({})."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    responses = [
        '{"bbox_2d": [100, 200, 300, 400]}',
        '{"bbox_2d": [200, 300, 500, 600]}',
        '{"bbox_2d": [400, 400, 800, 800]}',
        "malformed response",
    ]
    server, calls, url = _make_fake_vllm_server(responses)
    try:
        rgb0 = np.zeros((32, 48, 3), dtype=np.uint8)
        rgb1 = np.ones((32, 48, 3), dtype=np.uint8) * 128

        client0 = BrainBboxClient(url, model="qwen3-vl-4b", refresh_every=0)
        b0 = client0.resolve_batch([rgb0, rgb1], ["cup", "mug"], ["c0", "c1"], [0, 0])
        assert len(calls) == 2
        assert all(box is not None for box in b0)

        b1 = client0.resolve_batch([rgb0, rgb1], ["cup", "mug"], ["c0", "c1"], [1, 2])
        assert len(calls) == 2
        assert b1 == b0

        b_reset = client0.resolve_batch([rgb0], ["cup"], ["c0"], [0])
        assert len(calls) == 3
        assert b_reset[0] == pytest.approx((0.4, 0.4, 0.8, 0.8))

        b_bad = client0.resolve_batch([rgb0], ["cup"], ["c_bad"], [0])
        assert len(calls) == 4
        assert b_bad == [None]

        calls.clear()
        client4 = BrainBboxClient(url, model="qwen3-vl-4b", refresh_every=4)
        r0 = client4.resolve_batch([rgb0], ["cup"], ["c0"], [0])
        assert len(calls) == 1
        assert r0[0] == pytest.approx((0.1, 0.2, 0.3, 0.4))
        for gen in (1, 2, 3):
            assert client4.resolve_batch([rgb0], ["cup"], ["c0"], [gen]) == r0
        assert len(calls) == 1
        r4 = client4.resolve_batch([rgb0], ["cup"], ["c0"], [4])
        assert len(calls) == 2
        assert r4[0] == pytest.approx((0.2, 0.3, 0.5, 0.6))
    finally:
        server.shutdown()
        server.server_close()


def test_apply_geo_diagnostics() -> None:
    """Verify FLATTEN_3D and ZERO_MASK zero exact channel slices without mutating inputs."""
    ext = torch.arange(1, 1 + 2 * 6 * 4 * 4, dtype=torch.float32).reshape(2, 6, 4, 4)
    wri = torch.arange(1, 1 + 2 * 5 * 4 * 4, dtype=torch.float32).reshape(2, 5, 4, 4)
    ext_orig, wri_orig = ext.clone(), wri.clone()

    ext_id, wri_id = apply_geo_diagnostics(ext, wri, flatten_3d=False, zero_mask=False)
    assert torch.equal(ext_id, ext_orig) and torch.equal(wri_id, wri_orig)

    ext_flat, wri_flat = apply_geo_diagnostics(
        ext, wri, flatten_3d=True, zero_mask=False
    )
    assert torch.all(ext_flat[:, 0:5] == 0.0)
    assert torch.equal(ext_flat[:, 5:6], ext_orig[:, 5:6])
    assert torch.all(wri_flat[:, 0:4] == 0.0)
    assert torch.equal(wri_flat[:, 4:5], wri_orig[:, 4:5])

    ext_zm, wri_zm = apply_geo_diagnostics(ext, wri, flatten_3d=False, zero_mask=True)
    assert torch.equal(ext_zm[:, 0:4], ext_orig[:, 0:4])
    assert torch.all(ext_zm[:, 4:6] == 0.0)
    assert torch.equal(wri_zm, wri_orig)

    assert torch.equal(ext, ext_orig) and torch.equal(wri, wri_orig)


def test_moge2_runner_skips_scale_head_and_pads_fixed_batch() -> None:
    """Verify ``_MoGe2Runner`` deletes ``scale_head`` and pads/chunks to fixed batch size."""
    raw = _FakeRawMoGe2()
    assert hasattr(raw, "scale_head")
    runner = _MoGe2Runner(
        raw,
        device="cpu",
        num_tokens=768,
        compile_enabled=False,
        pad_batch=0,
        recover_fn=_fake_recover_focal_shift,
    )
    assert not hasattr(runner.model, "scale_head")

    out3 = runner.infer(torch.rand(3, 3, 252, 448))
    assert out3["depth"].shape == (3, 252, 448)
    assert runner.pad_batch == 3

    out1 = runner.infer(torch.rand(1, 3, 252, 448))
    assert out1["depth"].shape == (1, 252, 448)

    out5 = runner.infer(torch.rand(5, 3, 252, 448))
    assert out5["depth"].shape == (5, 252, 448)

    # Every forward call saw identical fixed shape (3, 3, 252, 448) and num_tokens=768.
    assert raw.seen_calls == [((3, 3, 252, 448), 768)] * 4


def test_geo_dit_vla_sim_policy_end_to_end_rgb_and_diag_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GeoDitVlaSimPolicy v2 RGB fusion, MoGe-2 input_hw/num_tokens, and 3 diag flags."""
    ckpt_rgb = tmp_path / "geo_dit_v2_rgb"
    ckpt_norgb = tmp_path / "geo_dit_v2_norgb"
    _write_tiny_geo_dit_ckpt(ckpt_rgb, use_rgb=True, use_wrist_edge=False)
    _write_tiny_geo_dit_ckpt(ckpt_norgb, use_rgb=False, use_wrist_edge=True)

    server, calls, url = _make_fake_vllm_server(['{"bbox_2d": [200, 200, 600, 600]}'])
    raw_models: list[_FakeRawMoGe2] = []

    def _fake_load_moge2(
        model_path: Any,
        device: Any,
        *,
        num_tokens: int = 768,
        compile_enabled: bool = True,
        pad_batch: int = 0,
    ) -> _MoGe2Runner:
        del model_path
        raw = _FakeRawMoGe2()
        raw_models.append(raw)
        return _MoGe2Runner(
            raw,
            device=device,
            num_tokens=num_tokens,
            compile_enabled=compile_enabled,
            pad_batch=pad_batch,
            recover_fn=_fake_recover_focal_shift,
        )

    monkeypatch.setattr(geo_dit_policy, "_load_moge2_model", _fake_load_moge2)
    monkeypatch.setenv("RLINF_BRAIN_VLLM_URL", url)
    monkeypatch.setenv("RLINF_BRAIN_REFRESH_EVERY", "0")
    monkeypatch.delenv("RLINF_GEODIT_DIAG_FLATTEN_3D", raising=False)
    monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_MASK", raising=False)
    monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_RGB", raising=False)
    try:
        policy = GeoDitVlaSimPolicy(
            ckpt_rgb, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        assert policy.exec_chunk == 8
        assert policy.action_horizon == 8
        assert policy.action_dim == 10
        assert policy.metadata["model_type"] == "GeoDitPolicy"
        assert policy.metadata["use_rgb"] is True
        assert policy.metadata["moge2_input_hw"] == [252, 448]
        assert policy.metadata["moge2_num_tokens"] == 768
        assert policy.metadata["diag_zero_rgb"] is False

        assert policy.predict_batch([], [], [], eval_seed=0).shape == (0, 8, 10)

        captured: dict[str, Any] = {}
        orig_sample = policy.model.sample_actions

        def _make_spy(orig: Any) -> Any:
            def _spy(
                ext_geo: torch.Tensor,
                wri_geo: torch.Tensor,
                state: torch.Tensor,
                state_mask: torch.Tensor | None = None,
                *,
                ext_rgb: torch.Tensor | None = None,
                wri_rgb: torch.Tensor | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                captured["ext"] = ext_geo.clone()
                captured["wri"] = wri_geo.clone()
                captured["ext_rgb"] = None if ext_rgb is None else ext_rgb.clone()
                captured["wri_rgb"] = None if wri_rgb is None else wri_rgb.clone()
                return orig(
                    ext_geo,
                    wri_geo,
                    state,
                    state_mask,
                    ext_rgb=ext_rgb,
                    wri_rgb=wri_rgb,
                    **kwargs,
                )

            return _spy

        monkeypatch.setattr(policy.model, "sample_actions", _make_spy(orig_sample))
        obs_batch = [_make_raw_obs(0), _make_raw_obs(1)]
        out0 = policy.predict_batch(obs_batch, ["c0", "c1"], [0, 0], eval_seed=42)
        assert out0.shape == (2, 8, 10) and out0.dtype == np.float32
        assert np.isfinite(out0).all()
        assert len(calls) == 2
        assert captured["ext_rgb"].shape == (2, 3, 28, 28)
        assert captured["wri_rgb"].shape == (2, 3, 28, 28)
        assert (
            0.0
            <= float(captured["ext_rgb"].min())
            <= float(captured["ext_rgb"].max())
            <= 1.0
        )
        assert raw_models[-1].seen_calls == [((2, 3, 252, 448), 768)] * 2

        # Generation 1 hits bbox cache (no new Brain HTTP calls).
        policy.predict_batch(obs_batch, ["c0", "c1"], [1, 1], eval_seed=42)
        assert len(calls) == 2

        # Diagnostic 1: FLATTEN_3D zeroes 3D channels while keeping target_mask intact.
        monkeypatch.setenv("RLINF_GEODIT_DIAG_FLATTEN_3D", "1")
        p_flat = GeoDitVlaSimPolicy(
            ckpt_rgb, device="cpu", num_steps=2, precision="fp32"
        )
        monkeypatch.setattr(
            p_flat.model, "sample_actions", _make_spy(p_flat.model.sample_actions)
        )
        p_flat.predict_batch([obs_batch[0]], ["c_flat"], [0], eval_seed=0)
        assert torch.all(captured["ext"][:, 0:5] == 0.0)
        assert float(captured["ext"][:, 5:6].abs().max()) > 0.5
        assert torch.all(captured["wri"][:, 0:4] == 0.0)
        assert captured["ext_rgb"] is not None

        # Diagnostic 2: ZERO_MASK zeroes depth_diff + target_mask, keeps 3D & RGB.
        monkeypatch.delenv("RLINF_GEODIT_DIAG_FLATTEN_3D", raising=False)
        monkeypatch.setenv("RLINF_GEODIT_DIAG_ZERO_MASK", "1")
        p_zm = GeoDitVlaSimPolicy(ckpt_rgb, device="cpu", num_steps=2, precision="fp32")
        monkeypatch.setattr(
            p_zm.model, "sample_actions", _make_spy(p_zm.model.sample_actions)
        )
        p_zm.predict_batch([obs_batch[0]], ["c_zm"], [0], eval_seed=0)
        assert float(captured["ext"][:, 0:4].abs().max()) > 0.1
        assert torch.all(captured["ext"][:, 4:6] == 0.0)
        assert captured["ext_rgb"] is not None

        # Diagnostic 3: ZERO_RGB passes ext_rgb=None, wri_rgb=None even when use_rgb=True.
        monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_MASK", raising=False)
        monkeypatch.setenv("RLINF_GEODIT_DIAG_ZERO_RGB", "1")
        p_zr = GeoDitVlaSimPolicy(ckpt_rgb, device="cpu", num_steps=2, precision="fp32")
        assert p_zr.metadata["diag_zero_rgb"] is True
        monkeypatch.setattr(
            p_zr.model, "sample_actions", _make_spy(p_zr.model.sample_actions)
        )
        p_zr.predict_batch([obs_batch[0]], ["c_zr"], [0], eval_seed=0)
        assert captured["ext_rgb"] is None and captured["wri_rgb"] is None
        monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_RGB", raising=False)

        # Zero-RGB ablation checkpoint (use_rgb=False) also passes None RGB.
        p_norgb = GeoDitVlaSimPolicy(
            ckpt_norgb, device="cpu", num_steps=2, precision="fp32"
        )
        assert p_norgb.metadata["use_rgb"] is False
        monkeypatch.setattr(
            p_norgb.model, "sample_actions", _make_spy(p_norgb.model.sample_actions)
        )
        p_norgb.predict_batch([obs_batch[0]], ["c_norgb"], [0], eval_seed=0)
        assert captured["ext_rgb"] is None and captured["wri_rgb"] is None
        assert captured["wri"].shape == (1, 5, 24, 24)

        with pytest.raises(ValueError, match="merge_mode"):
            GeoDitVlaSimPolicy(
                ckpt_rgb, device="cpu", merge_mode="vlm_only", precision="fp32"
            )
        with pytest.raises(ValueError, match="flow_time_wrist_route"):
            GeoDitVlaSimPolicy(
                ckpt_rgb,
                device="cpu",
                flow_time_wrist_route=("high_t", 0.5),
                precision="fp32",
            )
    finally:
        server.shutdown()
        server.server_close()
