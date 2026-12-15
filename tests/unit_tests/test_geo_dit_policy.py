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
    ckpt_dir: Path,
    *,
    use_rgb: bool = True,
    use_wrist_edge: bool = False,
    use_robot_frame: bool = False,
    use_ee_plucker: bool = False,
    plucker_frame: str = "base",
    ext_mode: str = "plucker_moge",
    state_representation: str = "qpos8",
    nonzero_weights: bool = False,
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
    state_dim_map = {"qpos8": 8, "ee_rot6d_grip": 7, "ee_grav_grip": 4}
    cfg = GeoDitConfig(
        geo_hw=(24, 24),
        patch_size=12,
        rgb_hw=(28, 28),
        dim=32,
        enc_layers=1,
        dec_layers=1,
        heads=4,
        state_dim=state_dim_map[state_representation],
        action_horizon=8,
        action_dim=10,
        use_robot_frame=use_robot_frame,
        use_ee_plucker=use_ee_plucker,
        plucker_frame=plucker_frame,
        ext_mode=ext_mode,
        state_representation=state_representation,
        use_wrist_edge=use_wrist_edge,
        use_rgb=use_rgb,
        dinov2_model_path=None,
        dinov2_config=dino_cfg,
    )
    model = GeoDitPolicy(cfg)
    if nonzero_weights:
        torch.manual_seed(123)
        with torch.no_grad():
            for param in model.parameters():
                param.uniform_(-0.05, 0.05)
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

    # 9ch Robot-Frame ext_geo: FLATTEN_3D also zeros ray_base(6:9) while preserving mask(5).
    ext9 = torch.arange(1, 1 + 2 * 9 * 4 * 4, dtype=torch.float32).reshape(2, 9, 4, 4)
    ext9_orig = ext9.clone()
    ext9_flat, wri9_flat = apply_geo_diagnostics(
        ext9, wri, flatten_3d=True, zero_mask=False
    )
    assert torch.all(ext9_flat[:, 0:5] == 0.0)
    assert torch.equal(ext9_flat[:, 5:6], ext9_orig[:, 5:6])
    assert torch.all(ext9_flat[:, 6:9] == 0.0)
    assert torch.all(wri9_flat[:, 0:4] == 0.0)
    assert torch.equal(wri9_flat[:, 4:5], wri_orig[:, 4:5])

    ext9_zm, _ = apply_geo_diagnostics(ext9, wri, flatten_3d=False, zero_mask=True)
    assert torch.equal(ext9_zm[:, 0:4], ext9_orig[:, 0:4])
    assert torch.all(ext9_zm[:, 4:6] == 0.0)
    assert torch.equal(ext9_zm[:, 6:9], ext9_orig[:, 6:9])
    assert torch.equal(ext9, ext9_orig)

    # 8ch plucker_only: FLATTEN_3D zeros ray+d_perp (0:6) keeping mask (6:8); ZERO_MASK zeros 6:8.
    ext8 = torch.arange(1, 1 + 2 * 8 * 4 * 4, dtype=torch.float32).reshape(2, 8, 4, 4)
    ext8_orig = ext8.clone()
    ext8_flat, _ = apply_geo_diagnostics(ext8, wri, flatten_3d=True, zero_mask=False)
    assert torch.all(ext8_flat[:, 0:6] == 0.0)
    assert torch.equal(ext8_flat[:, 6:8], ext8_orig[:, 6:8])
    ext8_zm, _ = apply_geo_diagnostics(ext8, wri, flatten_3d=False, zero_mask=True)
    assert torch.equal(ext8_zm[:, 0:6], ext8_orig[:, 0:6])
    assert torch.all(ext8_zm[:, 6:8] == 0.0)
    assert torch.equal(ext8, ext8_orig)

    # 11ch plucker_rgb: FLATTEN_3D zeros ray+d_perp (3:9) keeping rgb (0:3) & mask (9:11); ZERO_MASK zeros 9:11.
    ext11 = torch.arange(1, 1 + 2 * 11 * 4 * 4, dtype=torch.float32).reshape(
        2, 11, 4, 4
    )
    ext11_orig = ext11.clone()
    ext11_flat, _ = apply_geo_diagnostics(ext11, wri, flatten_3d=True, zero_mask=False)
    assert torch.equal(ext11_flat[:, 0:3], ext11_orig[:, 0:3])
    assert torch.all(ext11_flat[:, 3:9] == 0.0)
    assert torch.equal(ext11_flat[:, 9:11], ext11_orig[:, 9:11])
    ext11_zm, _ = apply_geo_diagnostics(ext11, wri, flatten_3d=False, zero_mask=True)
    assert torch.equal(ext11_zm[:, 0:9], ext11_orig[:, 0:9])
    assert torch.all(ext11_zm[:, 9:11] == 0.0)
    assert torch.equal(ext11, ext11_orig)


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


def test_make_policy_obs_camera_info_contract() -> None:
    """Verify ``make_policy_obs`` attaches ``camera_info`` only when supplied."""
    pytest.importorskip("vla_sim_datagen")
    from evaluations.cross_sim.contract import make_policy_obs

    cam_info = {
        "base_0_rgb": {
            "cam2base_cv": np.eye(4).tolist(),
            "intrinsics": [480.0, 480.0, 320.0, 180.0],
            "image_size": [640, 360],
        }
    }
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    obs_no_cam = make_policy_obs(
        img, img, prompt="Pick up cube.", joint_qpos7=np.zeros(7), gripper_width_m=0.08
    )
    assert "camera_info" not in obs_no_cam
    obs_with_cam = make_policy_obs(
        img,
        img,
        prompt="Pick up cube.",
        joint_qpos7=np.zeros(7),
        gripper_width_m=0.08,
        camera_info=cam_info,
    )
    assert obs_with_cam["camera_info"] == cam_info


def test_geo_dit_vla_sim_policy_robot_frame_and_camera_info_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ``use_robot_frame=True`` 9ch inference and missing ``camera_info`` error."""
    ckpt_rf = tmp_path / "geo_dit_v3_rf"
    _write_tiny_geo_dit_ckpt(
        ckpt_rf, use_rgb=True, use_wrist_edge=False, use_robot_frame=True
    )

    server, _, url = _make_fake_vllm_server(['{"bbox_2d": [200, 200, 600, 600]}'])

    def _fake_load_moge2(
        model_path: Any,
        device: Any,
        *,
        num_tokens: int = 768,
        compile_enabled: bool = True,
        pad_batch: int = 0,
    ) -> _MoGe2Runner:
        del model_path
        return _MoGe2Runner(
            _FakeRawMoGe2(),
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

    # 90-deg rotation mapping cam +Z -> base +X, cam +X -> base -Y, cam +Y -> base -Z
    cam2base = [
        [0.0, 0.0, 1.0, -0.5],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 1.0],
    ]
    cam_info = {
        "base_0_rgb": {
            "cam2base_cv": cam2base,
            "intrinsics": [480.0, 480.0, 320.0, 180.0],
            "image_size": [640, 360],
        }
    }

    try:
        policy = GeoDitVlaSimPolicy(
            ckpt_rf, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        assert policy.use_robot_frame is True
        assert policy.metadata["use_robot_frame"] is True

        # Missing camera_info or missing required key raises a clear ValueError.
        obs_missing = _make_raw_obs(0)
        with pytest.raises(ValueError, match="camera_info"):
            policy.predict_batch([obs_missing], ["c_miss"], [0], eval_seed=0)

        obs_partial = _make_raw_obs(1)
        obs_partial["camera_info"] = {"base_0_rgb": {"cam2base_cv": cam2base}}
        with pytest.raises(ValueError, match="camera_info"):
            policy.predict_batch([obs_partial], ["c_part"], [0], eval_seed=0)

        captured: dict[str, Any] = {}
        orig_sample = policy.model.sample_actions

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
            return orig_sample(
                ext_geo,
                wri_geo,
                state,
                state_mask,
                ext_rgb=ext_rgb,
                wri_rgb=wri_rgb,
                **kwargs,
            )

        monkeypatch.setattr(policy.model, "sample_actions", _spy)
        obs_valid = _make_raw_obs(2)
        obs_valid["camera_info"] = cam_info
        out = policy.predict_batch([obs_valid], ["c_rf"], [0], eval_seed=7)
        assert out.shape == (1, 8, 10) and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert captured["ext"].shape == (1, 9, 24, 24)

        # _FakeRawMoGe2 emits constant normal [0, 0.6, 0.8] -> rotated by R_cam2base = [0.8, 0.0, -0.6].
        expected_n = torch.tensor([0.8, 0.0, -0.6], dtype=torch.float32)
        assert torch.allclose(captured["ext"][0, 0:3, 12, 12], expected_n, atol=1e-4)
        # Unit rays in robot base frame; mean around principal point aligns with +X_base.
        rays = captured["ext"][0, 6:9]
        assert torch.allclose(rays.norm(dim=0), torch.ones(24, 24), atol=1e-5)
        center_ray = rays[:, 11:13, 11:13].mean(dim=(1, 2))
        assert float(center_ray[0]) > 0.99

        # FLATTEN_3D zeros both 0:5 and 6:9 while keeping target_mask at channel 5.
        monkeypatch.setenv("RLINF_GEODIT_DIAG_FLATTEN_3D", "1")
        p_flat = GeoDitVlaSimPolicy(
            ckpt_rf, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        orig_flat = p_flat.model.sample_actions
        monkeypatch.setattr(
            p_flat.model,
            "sample_actions",
            lambda ext_geo, wri_geo, state, state_mask=None, **kw: (
                captured.update({"ext_flat": ext_geo.clone()}),
                orig_flat(ext_geo, wri_geo, state, state_mask, **kw),
            )[1],
        )
        p_flat.predict_batch([obs_valid], ["c_rf_flat"], [0], eval_seed=7)
        assert torch.all(captured["ext_flat"][:, 0:5] == 0.0)
        assert float(captured["ext_flat"][:, 5:6].abs().max()) > 0.5
        assert torch.all(captured["ext_flat"][:, 6:9] == 0.0)
    finally:
        server.shutdown()
        server.server_close()


def test_policy_bridge_preserves_camera_info() -> None:
    """Verify binary policy bridge round-trips ``camera_info`` and ``ee_pose_base``."""
    from evaluations.vla_sim.policy_bridge import (
        decode_predict_request,
        encode_predict_request,
    )

    cam_info = {
        "base_0_rgb": {
            "cam2base_cv": np.eye(4).tolist(),
            "intrinsics": [480.0, 480.0, 320.0, 180.0],
            "image_size": [640, 360],
        },
        "left_wrist_0_rgb": {
            "cam2base_cv": np.eye(4).tolist(),
            "intrinsics": [454.0, 454.0, 318.0, 182.0],
            "image_size": [640, 360],
        },
    }
    ee_pose = {
        "pos": [0.45, 0.02, 0.31],
        "rot": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    }
    obs_with = _make_raw_obs(0)
    obs_with["camera_info"] = cam_info
    obs_with["ee_pose_base"] = ee_pose
    obs_without = _make_raw_obs(1)

    payload = encode_predict_request(
        [obs_with, obs_without], ["c0", "c1"], [0, 1], eval_seed=42
    )
    dec_obs, dec_ids, dec_gens, dec_seed = decode_predict_request(payload)
    assert dec_ids == ["c0", "c1"]
    assert dec_gens == [0, 1]
    assert dec_seed == 42
    assert dec_obs[0]["camera_info"] == cam_info
    assert dec_obs[0]["ee_pose_base"] == ee_pose
    assert "camera_info" not in dec_obs[1]
    assert "ee_pose_base" not in dec_obs[1]


def test_rotate_camera_info_180_and_make_policy_obs_ee_pose() -> None:
    """Verify 180-deg camera_info rotation preserves projection and SO(3), plus ee_pose_base."""
    pytest.importorskip("vla_sim_datagen")
    from evaluations.cross_sim.contract import make_policy_obs, rotate_camera_info_180

    t_orig = np.array(
        [
            [0.0, 1.0, 0.0, 0.42],
            [1.0, 0.0, 0.0, -0.05],
            [0.0, 0.0, -1.0, 0.38],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    orig = {
        "cam2base_cv": t_orig.tolist(),
        "intrinsics": [450.0, 460.0, 312.5, 174.25],
        "image_size": [640, 360],
    }
    rot = rotate_camera_info_180(orig)
    # Input dict is never mutated.
    assert orig["intrinsics"] == [450.0, 460.0, 312.5, 174.25]
    t_rot = np.asarray(rot["cam2base_cv"], dtype=np.float64)
    assert np.isclose(np.linalg.det(t_rot[:3, :3]), 1.0, atol=1e-12)
    assert np.allclose(t_rot[:3, 2], t_orig[:3, 2])
    assert np.allclose(t_rot[:3, 3], t_orig[:3, 3])
    assert rot["intrinsics"] == pytest.approx(
        [450.0, 460.0, 640.0 - 312.5, 360.0 - 174.25]
    )

    # Projecting any 3D point maps (u, v) -> (W - u, H - v) identically.
    p_base = np.array([0.48, 0.03, 0.05], dtype=np.float64)

    def _proj(entry: dict[str, Any]) -> tuple[float, float]:
        t = np.asarray(entry["cam2base_cv"], dtype=np.float64)
        p_cam = t[:3, :3].T @ (p_base - t[:3, 3])
        fx, fy, cx, cy = entry["intrinsics"]
        return fx * (p_cam[0] / p_cam[2]) + cx, fy * (p_cam[1] / p_cam[2]) + cy

    u0, v0 = _proj(orig)
    u1, v1 = _proj(rot)
    assert u1 == pytest.approx(640.0 - u0, abs=1e-9)
    assert v1 == pytest.approx(360.0 - v0, abs=1e-9)

    # Double rotation is identity.
    rot2 = rotate_camera_info_180(rot)
    assert np.allclose(rot2["cam2base_cv"], orig["cam2base_cv"])
    assert rot2["intrinsics"] == pytest.approx(orig["intrinsics"])

    with pytest.raises(ValueError, match="4x4"):
        rotate_camera_info_180(
            {
                "cam2base_cv": np.eye(3).tolist(),
                "intrinsics": [1, 1, 1, 1],
                "image_size": [2, 2],
            }
        )

    ee_pose = {"pos": [0.4, 0.0, 0.3], "rot": np.diag([1.0, -1.0, -1.0]).tolist()}
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    obs_no_ee = make_policy_obs(
        img, img, prompt="Pick up cube.", joint_qpos7=np.zeros(7), gripper_width_m=0.08
    )
    assert "ee_pose_base" not in obs_no_ee
    obs_ee = make_policy_obs(
        img,
        img,
        prompt="Pick up cube.",
        joint_qpos7=np.zeros(7),
        gripper_width_m=0.08,
        ee_pose_base=ee_pose,
    )
    assert obs_ee["ee_pose_base"] == ee_pose


def test_apply_geo_diagnostics_v4_ee_plucker() -> None:
    """Verify FLATTEN_3D and ZERO_MASK on 12ch ext_geo and 10ch wri_geo."""
    ext12 = torch.arange(1, 1 + 2 * 12 * 4 * 4, dtype=torch.float32).reshape(
        2, 12, 4, 4
    )
    wri10 = torch.arange(1, 1 + 2 * 10 * 4 * 4, dtype=torch.float32).reshape(
        2, 10, 4, 4
    )
    ext_orig, wri_orig = ext12.clone(), wri10.clone()

    ext_flat, wri_flat = apply_geo_diagnostics(
        ext12, wri10, flatten_3d=True, zero_mask=False
    )
    assert torch.all(ext_flat[:, 0:5] == 0.0)
    assert torch.equal(ext_flat[:, 5:6], ext_orig[:, 5:6])
    assert torch.all(ext_flat[:, 6:12] == 0.0)
    assert torch.all(wri_flat[:, 0:10] == 0.0)

    ext_zm, wri_zm = apply_geo_diagnostics(
        ext12, wri10, flatten_3d=False, zero_mask=True
    )
    assert torch.equal(ext_zm[:, 0:4], ext_orig[:, 0:4])
    assert torch.all(ext_zm[:, 4:6] == 0.0)
    assert torch.equal(ext_zm[:, 6:12], ext_orig[:, 6:12])
    assert torch.equal(wri_zm, wri_orig)
    assert torch.equal(ext12, ext_orig) and torch.equal(wri10, wri_orig)


def test_geo_dit_vla_sim_policy_v4_ee_plucker_and_ee_rot6d_grip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GeoDit v4 (12ch ext + 10ch wri Plucker + 7D ee_rot6d_grip) inference contract."""
    from rlinf.models.embodiment.geo_dit import build_ee_rot6d_grip_state

    ckpt_v4 = tmp_path / "geo_dit_v4_plucker"
    _write_tiny_geo_dit_ckpt(
        ckpt_v4,
        use_rgb=True,
        use_wrist_edge=False,
        use_robot_frame=False,
        use_ee_plucker=True,
        state_representation="ee_rot6d_grip",
    )

    server, _, url = _make_fake_vllm_server(['{"bbox_2d": [200, 200, 600, 600]}'])

    def _fake_load_moge2(
        model_path: Any,
        device: Any,
        *,
        num_tokens: int = 768,
        compile_enabled: bool = True,
        pad_batch: int = 0,
    ) -> _MoGe2Runner:
        del model_path
        return _MoGe2Runner(
            _FakeRawMoGe2(),
            device=device,
            num_tokens=num_tokens,
            compile_enabled=compile_enabled,
            pad_batch=pad_batch,
            recover_fn=_fake_recover_focal_shift,
        )

    monkeypatch.setattr(geo_dit_policy, "_load_moge2_model", _fake_load_moge2)
    monkeypatch.setenv("RLINF_BRAIN_VLLM_URL", url)
    monkeypatch.setenv("RLINF_BRAIN_REFRESH_EVERY", "2")
    monkeypatch.delenv("RLINF_GEODIT_DIAG_FLATTEN_3D", raising=False)
    monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_MASK", raising=False)
    monkeypatch.delenv("RLINF_GEODIT_DIAG_ZERO_RGB", raising=False)

    cam_ext = {
        "cam2base_cv": [
            [0.0, 0.0, 1.0, -0.5],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.6],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "intrinsics": [480.0, 480.0, 320.0, 180.0],
        "image_size": [640, 360],
    }
    cam_wri = {
        "cam2base_cv": [
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.40],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "intrinsics": [454.0, 454.0, 320.0, 180.0],
        "image_size": [640, 360],
    }
    ee_rot = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    ee_pose = {"pos": [0.46, 0.01, 0.35], "rot": ee_rot}

    try:
        policy = GeoDitVlaSimPolicy(
            ckpt_v4, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        assert policy.use_ee_plucker is True
        assert policy.state_representation == "ee_rot6d_grip"
        assert policy.use_wrist_edge is False
        assert policy.metadata["use_ee_plucker"] is True
        assert policy.metadata["state_representation"] == "ee_rot6d_grip"
        assert policy.metadata["brain_refresh_every"] == 2

        # Missing wrist camera_info or ee_pose_base raises clear ValueError.
        obs_no_wri = _make_raw_obs(0)
        obs_no_wri["camera_info"] = {"base_0_rgb": cam_ext}
        obs_no_wri["ee_pose_base"] = ee_pose
        with pytest.raises(ValueError, match="left_wrist_0_rgb"):
            policy.predict_batch([obs_no_wri], ["c_no_wri"], [0], eval_seed=0)

        obs_no_ee = _make_raw_obs(1)
        obs_no_ee["camera_info"] = {"base_0_rgb": cam_ext, "left_wrist_0_rgb": cam_wri}
        with pytest.raises(ValueError, match="ee_pose_base"):
            policy.predict_batch([obs_no_ee], ["c_no_ee"], [0], eval_seed=0)

        captured: dict[str, Any] = {}
        orig_sample = policy.model.sample_actions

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
            captured["state"] = state.clone()
            captured["state_mask"] = None if state_mask is None else state_mask.clone()
            return orig_sample(
                ext_geo,
                wri_geo,
                state,
                state_mask,
                ext_rgb=ext_rgb,
                wri_rgb=wri_rgb,
                **kwargs,
            )

        monkeypatch.setattr(policy.model, "sample_actions", _spy)

        obs_ok = _make_raw_obs(2)
        obs_ok["state"][7] = 0.08
        obs_ok["state_mask"] = np.array([False] * 7 + [True], dtype=bool)
        obs_ok["camera_info"] = {"base_0_rgb": cam_ext, "left_wrist_0_rgb": cam_wri}
        obs_ok["ee_pose_base"] = ee_pose

        obs_masked_grip = _make_raw_obs(3)
        obs_masked_grip["state"][7] = 0.08
        obs_masked_grip["state_mask"] = np.zeros(8, dtype=bool)
        obs_masked_grip["camera_info"] = {
            "base_0_rgb": cam_ext,
            "left_wrist_0_rgb": cam_wri,
        }
        obs_masked_grip["ee_pose_base"] = ee_pose

        out = policy.predict_batch(
            [obs_ok, obs_masked_grip], ["c_ok", "c_mg"], [0, 0], eval_seed=7
        )
        assert out.shape == (2, 8, 10) and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert captured["ext"].shape == (2, 12, 24, 24)
        assert captured["wri"].shape == (2, 10, 24, 24)
        assert captured["state"].shape == (2, 7)

        exp_state0 = build_ee_rot6d_grip_state(ee_rot, 0.08)
        exp_state1 = build_ee_rot6d_grip_state(ee_rot, 0.0)
        assert np.allclose(captured["state"][0].numpy(), exp_state0, atol=1e-6)
        assert np.allclose(captured["state"][1].numpy(), exp_state1, atol=1e-6)
        assert captured["state_mask"][0].tolist() == [True] * 7
        assert captured["state_mask"][1].tolist() == [True] * 6 + [False]

        # FLATTEN_3D zeroes all geometry + Plucker channels while keeping ch5 target_mask.
        monkeypatch.setenv("RLINF_GEODIT_DIAG_FLATTEN_3D", "1")
        p_flat = GeoDitVlaSimPolicy(
            ckpt_v4, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        orig_flat = p_flat.model.sample_actions
        monkeypatch.setattr(
            p_flat.model,
            "sample_actions",
            lambda ext_geo, wri_geo, state, state_mask=None, **kw: (
                captured.update(
                    {"ext_flat": ext_geo.clone(), "wri_flat": wri_geo.clone()}
                ),
                orig_flat(ext_geo, wri_geo, state, state_mask, **kw),
            )[1],
        )
        p_flat.predict_batch([obs_ok], ["c_v4_flat"], [0], eval_seed=7)
        assert torch.all(captured["ext_flat"][:, 0:5] == 0.0)
        assert float(captured["ext_flat"][:, 5:6].abs().max()) > 0.5
        assert torch.all(captured["ext_flat"][:, 6:12] == 0.0)
        assert torch.all(captured["wri_flat"][:, 0:10] == 0.0)
    finally:
        server.shutdown()
        server.server_close()


def test_geo_dit_vla_sim_policy_v41_ee_local_yaw_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GeoDit v4.1 (ee_local Plucker + 4D ee_grav_grip) exact -90 deg yaw invariance."""
    from rlinf.models.embodiment.geo_dit import build_ee_grav_grip_state

    ckpt_v41 = tmp_path / "geo_dit_v41_ee_local"
    _write_tiny_geo_dit_ckpt(
        ckpt_v41,
        use_rgb=True,
        use_wrist_edge=False,
        use_robot_frame=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        state_representation="ee_grav_grip",
        nonzero_weights=True,
    )

    server, _, url = _make_fake_vllm_server(['{"bbox_2d": [200, 200, 600, 600]}'])

    def _fake_load_moge2(
        model_path: Any,
        device: Any,
        *,
        num_tokens: int = 768,
        compile_enabled: bool = True,
        pad_batch: int = 0,
    ) -> _MoGe2Runner:
        del model_path
        return _MoGe2Runner(
            _FakeRawMoGe2(),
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

    cam_ext_mat = np.array(
        [
            [0.0, 0.0, 1.0, -0.5],
            [-1.0, 0.0, 0.0, 0.12],
            [0.0, -1.0, 0.0, 0.62],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam_wri_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, -0.04],
            [0.0, 0.0, -1.0, 0.40],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Non-axis-aligned tilted EE orientation to ensure non-trivial g_ee.
    a = 0.35
    ca, sa = float(np.cos(a)), float(np.sin(a))
    ee_rot_mat = np.array(
        [[ca, 0.0, sa], [0.0, -1.0, 0.0], [sa, 0.0, -ca]], dtype=np.float64
    )
    ee_pos_vec = np.array([0.46, 0.05, 0.35], dtype=np.float64)

    # -90 deg rotation around +Z (LIBERO yaw convention) + arbitrary 3D translation.
    r_z = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    shift = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    t_se2 = np.eye(4, dtype=np.float64)
    t_se2[:3, :3] = r_z
    t_se2[:3, 3] = shift

    def _make_obs_with_pose(
        base_obs: dict[str, Any],
        ext_m: np.ndarray,
        wri_m: np.ndarray,
        pos_v: np.ndarray,
        rot_m: np.ndarray,
        grip_val: float,
        grip_valid: bool = True,
    ) -> dict[str, Any]:
        obs = {
            "raw_images": dict(base_obs["raw_images"]),
            "state": base_obs["state"].copy(),
            "state_mask": np.array([False] * 7 + [grip_valid], dtype=bool),
            "prompt": base_obs["prompt"],
            "camera_info": {
                "base_0_rgb": {
                    "cam2base_cv": ext_m.tolist(),
                    "intrinsics": [480.0, 480.0, 320.0, 180.0],
                    "image_size": [640, 360],
                },
                "left_wrist_0_rgb": {
                    "cam2base_cv": wri_m.tolist(),
                    "intrinsics": [454.0, 454.0, 320.0, 180.0],
                    "image_size": [640, 360],
                },
            },
            "ee_pose_base": {"pos": pos_v.tolist(), "rot": rot_m.tolist()},
        }
        obs["state"][7] = grip_val
        return obs

    try:
        policy = GeoDitVlaSimPolicy(
            ckpt_v41, device="cpu", exec_chunk=8, num_steps=3, precision="fp32"
        )
        assert policy.use_ee_plucker is True
        assert policy.plucker_frame == "ee_local"
        assert policy.state_representation == "ee_grav_grip"
        assert policy.metadata["plucker_frame"] == "ee_local"
        assert policy.metadata["state_representation"] == "ee_grav_grip"

        calls_captured: list[dict[str, Any]] = []
        orig_sample = policy.model.sample_actions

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
            calls_captured.append(
                {
                    "ext": ext_geo.clone(),
                    "wri": wri_geo.clone(),
                    "state": state.clone(),
                    "state_mask": None if state_mask is None else state_mask.clone(),
                }
            )
            return orig_sample(
                ext_geo,
                wri_geo,
                state,
                state_mask,
                ext_rgb=ext_rgb,
                wri_rgb=wri_rgb,
                **kwargs,
            )

        monkeypatch.setattr(policy.model, "sample_actions", _spy)

        base_obs = _make_raw_obs(5)
        obs_orig = _make_obs_with_pose(
            base_obs, cam_ext_mat, cam_wri_mat, ee_pos_vec, ee_rot_mat, 0.08, True
        )
        obs_yaw = _make_obs_with_pose(
            base_obs,
            t_se2 @ cam_ext_mat,
            t_se2 @ cam_wri_mat,
            r_z @ ee_pos_vec + shift,
            r_z @ ee_rot_mat,
            0.08,
            True,
        )
        obs_masked = _make_obs_with_pose(
            base_obs, cam_ext_mat, cam_wri_mat, ee_pos_vec, ee_rot_mat, 0.08, False
        )

        out_orig = policy.predict_batch([obs_orig], ["c_v41"], [0], eval_seed=11)
        out_yaw = policy.predict_batch([obs_yaw], ["c_v41"], [0], eval_seed=11)
        out_masked = policy.predict_batch([obs_masked], ["c_v41_m"], [0], eval_seed=11)

        assert out_orig.shape == (1, 8, 10) and np.isfinite(out_orig).all()
        assert float(np.abs(out_orig - 0.5).max()) > 1e-4
        assert np.allclose(out_orig, out_yaw, atol=1e-5)

        cap_orig, cap_yaw, cap_masked = calls_captured
        assert cap_orig["ext"].shape == (1, 12, 24, 24)
        assert cap_orig["wri"].shape == (1, 10, 24, 24)
        assert cap_orig["state"].shape == (1, 4)
        assert cap_orig["state_mask"][0].tolist() == [True, True, True, True]
        assert cap_masked["state_mask"][0].tolist() == [True, True, True, False]

        assert torch.allclose(cap_orig["ext"], cap_yaw["ext"], atol=1e-5)
        assert torch.allclose(cap_orig["wri"], cap_yaw["wri"], atol=1e-5)
        assert torch.allclose(cap_orig["state"], cap_yaw["state"], atol=1e-5)

        exp_s_ok = build_ee_grav_grip_state(ee_rot_mat, 0.08)
        exp_s_masked = build_ee_grav_grip_state(ee_rot_mat, 0.0)
        assert np.allclose(cap_orig["state"][0].numpy(), exp_s_ok, atol=1e-6)
        assert np.allclose(cap_masked["state"][0].numpy(), exp_s_masked, atol=1e-6)
        assert out_masked.shape == (1, 8, 10) and np.isfinite(out_masked).all()
    finally:
        server.shutdown()
        server.server_close()


def test_geo_dit_vla_sim_policy_v42_ext_modes_skip_ext_moge2_and_rgb_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify plucker_only/plucker_rgb skip external MoGe-2, match RGB parity, and preserve SE(2) yaw."""
    from rlinf.models.embodiment.geo_dit import normalize_ext_rgb_to_geo

    ckpt_only = tmp_path / "geo_dit_v42_plucker_only"
    ckpt_rgb = tmp_path / "geo_dit_v42_plucker_rgb"
    ckpt_moge = tmp_path / "geo_dit_v42_plucker_moge"
    for ckpt_dir, mode in (
        (ckpt_only, "plucker_only"),
        (ckpt_rgb, "plucker_rgb"),
        (ckpt_moge, "plucker_moge"),
    ):
        _write_tiny_geo_dit_ckpt(
            ckpt_dir,
            use_rgb=False,
            use_wrist_edge=False,
            use_robot_frame=False,
            use_ee_plucker=True,
            plucker_frame="ee_local",
            ext_mode=mode,
            state_representation="ee_grav_grip",
            nonzero_weights=True,
        )

    server, _, url = _make_fake_vllm_server(['{"bbox_2d": [200, 200, 600, 600]}'])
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

    cam_ext_mat = np.array(
        [
            [0.0, 0.0, 1.0, -0.5],
            [-1.0, 0.0, 0.0, 0.12],
            [0.0, -1.0, 0.0, 0.62],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam_wri_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, -0.04],
            [0.0, 0.0, -1.0, 0.40],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ee_rot_mat = np.array(
        [
            [0.93937271, 0.0, 0.34289781],
            [0.0, -1.0, 0.0],
            [0.34289781, 0.0, -0.93937271],
        ],
        dtype=np.float64,
    )
    ee_pos_vec = np.array([0.46, 0.05, 0.35], dtype=np.float64)
    r_z = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    shift = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    t_se2 = np.eye(4, dtype=np.float64)
    t_se2[:3, :3] = r_z
    t_se2[:3, 3] = shift

    base_obs = _make_raw_obs(9)

    def _obs_with(
        ext_m: np.ndarray, wri_m: np.ndarray, pos_v: np.ndarray, rot_m: np.ndarray
    ) -> dict[str, Any]:
        return {
            "raw_images": dict(base_obs["raw_images"]),
            "state": base_obs["state"].copy(),
            "state_mask": np.array([False] * 7 + [True], dtype=bool),
            "prompt": base_obs["prompt"],
            "camera_info": {
                "base_0_rgb": {
                    "cam2base_cv": ext_m.tolist(),
                    "intrinsics": [480.0, 480.0, 320.0, 180.0],
                    "image_size": [640, 360],
                },
                "left_wrist_0_rgb": {
                    "cam2base_cv": wri_m.tolist(),
                    "intrinsics": [454.0, 454.0, 320.0, 180.0],
                    "image_size": [640, 360],
                },
            },
            "ee_pose_base": {"pos": pos_v.tolist(), "rot": rot_m.tolist()},
        }

    obs_orig = _obs_with(cam_ext_mat, cam_wri_mat, ee_pos_vec, ee_rot_mat)
    obs_yaw = _obs_with(
        t_se2 @ cam_ext_mat,
        t_se2 @ cam_wri_mat,
        r_z @ ee_pos_vec + shift,
        r_z @ ee_rot_mat,
    )

    try:
        # 1) plucker_only: 1 MoGe-2 call (wrist only), 8ch ext_geo, exact yaw invariance.
        p_only = GeoDitVlaSimPolicy(
            ckpt_only, device="cpu", exec_chunk=8, num_steps=3, precision="fp32"
        )
        raw_only = raw_models[-1]
        assert p_only.ext_mode == "plucker_only"
        assert p_only.metadata["ext_mode"] == "plucker_only"
        captured_only: list[torch.Tensor] = []
        orig_sample_only = p_only.model.sample_actions
        monkeypatch.setattr(
            p_only.model,
            "sample_actions",
            lambda ext_geo, wri_geo, state, state_mask=None, **kw: (
                captured_only.append(ext_geo.clone()),
                orig_sample_only(ext_geo, wri_geo, state, state_mask, **kw),
            )[1],
        )
        out_only_0 = p_only.predict_batch([obs_orig], ["c_only"], [0], eval_seed=17)
        assert len(raw_only.seen_calls) == 1  # Wrist only! External skipped!
        out_only_yaw = p_only.predict_batch([obs_yaw], ["c_only"], [0], eval_seed=17)
        assert len(raw_only.seen_calls) == 2
        assert captured_only[0].shape == (1, 8, 24, 24)
        assert torch.allclose(captured_only[0], captured_only[1], atol=1e-5)
        assert np.allclose(out_only_0, out_only_yaw, atol=1e-5)

        # 2) plucker_rgb: 1 MoGe-2 call (wrist only), 11ch ext_geo with exact [-1, 1] RGB parity.
        p_rgb = GeoDitVlaSimPolicy(
            ckpt_rgb, device="cpu", exec_chunk=8, num_steps=3, precision="fp32"
        )
        raw_rgb = raw_models[-1]
        assert p_rgb.ext_mode == "plucker_rgb"
        assert p_rgb.metadata["ext_mode"] == "plucker_rgb"
        captured_rgb: list[torch.Tensor] = []
        orig_sample_rgb = p_rgb.model.sample_actions
        monkeypatch.setattr(
            p_rgb.model,
            "sample_actions",
            lambda ext_geo, wri_geo, state, state_mask=None, **kw: (
                captured_rgb.append(ext_geo.clone()),
                orig_sample_rgb(ext_geo, wri_geo, state, state_mask, **kw),
            )[1],
        )
        out_rgb = p_rgb.predict_batch([obs_orig], ["c_rgb"], [0], eval_seed=17)
        assert out_rgb.shape == (1, 8, 10) and np.isfinite(out_rgb).all()
        assert len(raw_rgb.seen_calls) == 1  # Wrist only! External skipped!
        assert captured_rgb[0].shape == (1, 11, 24, 24)
        exp_rgb = normalize_ext_rgb_to_geo(
            obs_orig["raw_images"]["base_0_rgb"], p_rgb.geo_hw
        )
        assert torch.allclose(captured_rgb[0][0, :3], exp_rgb, atol=1e-6)
        assert torch.allclose(captured_rgb[0][0, 3:], captured_only[0][0], atol=1e-6)

        # 3) Control: plucker_moge still runs 2 MoGe-2 calls (external + wrist).
        p_moge = GeoDitVlaSimPolicy(
            ckpt_moge, device="cpu", exec_chunk=8, num_steps=2, precision="fp32"
        )
        raw_moge = raw_models[-1]
        p_moge.predict_batch([obs_orig], ["c_moge"], [0], eval_seed=17)
        assert len(raw_moge.seen_calls) == 2
    finally:
        server.shutdown()
        server.server_close()
