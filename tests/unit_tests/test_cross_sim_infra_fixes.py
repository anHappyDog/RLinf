# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Cross-Sim multi-env orchestration and RoPE3D evaluator infra fixes."""

from __future__ import annotations

import http.server
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
from evaluations.cross_sim import eval_three_module_closed_loop as e3m
from evaluations.cross_sim import runner, vec_eval
from evaluations.cross_sim import vlm_point_query as vpq
from rlinf.models.embodiment.rope3d_vla import RoPE3DActionDiT, RoPE3DVlaConfig

# ---------------------------------------------------------------------------
# Picklable mock workers for multiprocessing vec_eval tests
# ---------------------------------------------------------------------------


def _mock_worker_crash_on_case(
    conn: Any,
    camera_view: str,
    robot_uid: str,
    state_mode: str,
    max_steps: int,
) -> None:
    """Mock worker: crashes abruptly on ``case_id == 'crash_me'``, succeeds otherwise."""
    del camera_view, robot_uid, state_mode, max_steps
    try:
        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                return
            if cmd != "start_case":
                continue
            case = msg["case"]
            cid = case["case_id"]
            if cid == "crash_me":
                # Simulate hard process crash (EOF on parent pipe).
                import os

                os._exit(137)
            conn.send({"status": "obs", "obs": {"id": cid}, "case_id": cid, "gen": 0})
            rep = conn.recv()
            if rep.get("cmd") == "shutdown":
                return
            ok = bool(case.get("ok", True))
            rec = {
                "meta": {
                    "case_id": cid,
                    "suite": case["suite"],
                    "prompt": case["prompt"],
                },
                "metrics": {
                    "strict_success": ok,
                    "failure_bucket": "success" if ok else "grasp_fail",
                    "failure_detail": "none" if ok else "failed",
                    "approach_5cm": True,
                },
            }
            frames = (
                [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]
                if msg.get("capture_frames")
                else []
            )
            video_out_dir = msg.get("video_out_dir")
            vpath = vec_eval._save_video_in_worker(
                frames, video_out_dir, rec, float(msg.get("video_fps") or 10.0)
            )
            conn.send(
                {
                    "status": "done",
                    "record": rec,
                    "frames": [] if video_out_dir is not None else frames,
                    "video_path": vpath,
                }
            )
    finally:
        conn.close()


def _mock_worker_hang_on_case(
    conn: Any,
    camera_view: str,
    robot_uid: str,
    state_mode: str,
    max_steps: int,
) -> None:
    """Mock worker: hangs indefinitely on ``case_id == 'hang_me'``."""
    del camera_view, robot_uid, state_mode, max_steps
    try:
        while True:
            msg = conn.recv()
            if msg.get("cmd") == "shutdown":
                return
            if msg.get("cmd") != "start_case":
                continue
            case = msg["case"]
            cid = case["case_id"]
            if cid == "hang_me":
                time.sleep(60.0)
                return
            conn.send({"status": "obs", "obs": {"id": cid}, "case_id": cid, "gen": 0})
            rep = conn.recv()
            if rep.get("cmd") == "shutdown":
                return
            rec = {
                "meta": {
                    "case_id": cid,
                    "suite": case["suite"],
                    "prompt": case["prompt"],
                },
                "metrics": {
                    "strict_success": True,
                    "failure_bucket": "success",
                    "failure_detail": "none",
                    "approach_5cm": True,
                },
            }
            conn.send(
                {"status": "done", "record": rec, "frames": [], "video_path": None}
            )
    finally:
        conn.close()


def _mock_worker_slow_second_wave(
    conn: Any,
    camera_view: str,
    robot_uid: str,
    state_mode: str,
    max_steps: int,
) -> None:
    """Mock worker: wave-1 case sleeps waiting for shutdown while wave-0 triggers policy error."""
    del camera_view, robot_uid, state_mode, max_steps
    try:
        while True:
            msg = conn.recv()
            if msg.get("cmd") == "shutdown":
                return
            if msg.get("cmd") != "start_case":
                continue
            case = msg["case"]
            cid = case["case_id"]
            if cid == "c1":
                # Stay silent long enough for wave-0 policy failure to hit teardown.
                time.sleep(30.0)
                return
            conn.send({"status": "obs", "obs": {"id": cid}, "case_id": cid, "gen": 0})
            rep = conn.recv()
            if rep.get("cmd") == "shutdown":
                return
    finally:
        conn.close()


class _DummyPolicy:
    def predict_batch(
        self,
        obs_list: list[dict[str, Any]],
        case_ids: list[str],
        gens: list[int],
        *,
        eval_seed: int = 0,
    ) -> np.ndarray:
        del case_ids, gens, eval_seed
        return np.zeros((len(obs_list), 8, 10), dtype=np.float32)


class _ExplodingPolicy:
    def predict_batch(self, *args: Any, **kwargs: Any) -> np.ndarray:
        del args, kwargs
        raise RuntimeError("synthetic GPU OOM")


# ---------------------------------------------------------------------------
# 1. vlm_point_query tests
# ---------------------------------------------------------------------------


def test_parse_point_0_1000_word_boundary_reversed_keys_and_corners() -> None:
    # Word boundary prevents matching "max" as "x".
    assert vpq.parse_point_0_1000('{"max": 1000, "y": 500}') is None
    assert vpq.parse_point_0_1000("box_x: 100, y: 200") is None

    # Reversed JSON and key-value order.
    assert vpq.parse_point_0_1000('{"y": 310, "x": 420}') == (420.0, 310.0)
    assert vpq.parse_point_0_1000("y=310, x=420") == (420.0, 310.0)

    # Integer corner points must NOT be scaled by 1000.
    assert vpq.parse_point_0_1000('{"x": 1, "y": 0}') == (1.0, 0.0)
    assert vpq.parse_point_0_1000('{"x": 0, "y": 0}') == (0.0, 0.0)
    assert vpq.parse_point_0_1000('{"x": 1, "y": 1}') == (1.0, 1.0)
    assert vpq.parse_point_0_1000('{"x": 0, "y": 1}') == (0.0, 1.0)

    # Normalized unit-range fractional / explicit 0.xxx coordinates scale to [0, 1000].
    assert vpq.parse_point_0_1000('{"x": 0.42, "y": 0.31}') == pytest.approx(
        (420.0, 310.0)
    )
    assert vpq.parse_point_0_1000('{"x": 0.5, "y": 1}') == pytest.approx(
        (500.0, 1000.0)
    )
    assert vpq.parse_point_0_1000('{"x": 0.0, "y": 1.0}') == pytest.approx(
        (0.0, 1000.0)
    )


def test_query_native_point_vllm_data_url_reuse_and_keepalive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_bodies: list[dict[str, Any]] = []
    seen_roles: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_bodies.append(body)
            txt = body["messages"][0]["content"][1]["text"]
            role = "dest" if "destination" in txt else "target"
            seen_roles.append(role)
            reply = (
                '{"y": 310, "x": 420}' if role == "target" else '{"x": 700, "y": 600}'
            )
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        pre_url = vpq._rgb_to_data_url(rgb)

        def _fail_encode(_: np.ndarray) -> str:
            raise AssertionError(
                "_rgb_to_data_url should not be called when data_url is passed"
            )

        monkeypatch.setattr(vpq, "_rgb_to_data_url", _fail_encode)
        opener = vpq.build_vllm_opener()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        pt1, _, err1, _ = vpq.query_native_point_vllm(
            opener,
            url,
            "test-vlm",
            rgb,
            "Pick up the mug.",
            role="target",
            data_url=pre_url,
        )
        pt2, _, err2, _ = vpq.query_native_point_vllm(
            opener,
            url,
            "test-vlm",
            rgb,
            "Pick up the mug.",
            role="dest",
            data_url=pre_url,
        )
        assert err1 is None and pt1 == (420.0, 310.0)
        assert err2 is None and pt2 == (700.0, 600.0)
        assert len(seen_bodies) == 2
        assert (
            seen_bodies[0]["messages"][0]["content"][0]["image_url"]["url"] == pre_url
        )
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 2. eval_rope3d_vla_closed_loop tests
# ---------------------------------------------------------------------------


def test_map_bucket_preserves_approach_miss() -> None:
    assert ev._map_bucket("approach_miss", False, False, False) == "approach_miss"
    assert ev._map_bucket("approach_miss", False, False, True) == "approach_miss"
    assert ev._map_bucket("grasp_slip", False, False, True) == "grasp_fail"
    assert ev._map_bucket("place_fail", False, False, True) == "place_fail"
    assert ev._map_bucket("wrong_object", False, True, True) == "wrong_target"
    assert ev._map_bucket("timeout", False, False, False) == "timeout"
    assert ev._map_bucket("runtime_error:boom", False, False, False) == "error"
    assert ev._map_bucket("approach_miss", True, False, False) == "success"


def test_derive_ode_noise_determinism_and_seed_sensitivity() -> None:
    n_a = ev.derive_ode_noise(42, "libero_t00_i00", 3, 8, 10, "cpu")
    n_b = ev.derive_ode_noise(42, "libero_t00_i00", 3, 8, 10, "cpu")
    n_other_seed = ev.derive_ode_noise(43, "libero_t00_i00", 3, 8, 10, "cpu")
    n_other_case = ev.derive_ode_noise(42, "libero_t00_i01", 3, 8, 10, "cpu")
    n_other_chunk = ev.derive_ode_noise(42, "libero_t00_i00", 4, 8, 10, "cpu")

    assert n_a.shape == (8, 10)
    assert torch.equal(n_a, n_b)
    assert not torch.allclose(n_a, n_other_seed)
    assert not torch.allclose(n_a, n_other_case)
    assert not torch.allclose(n_a, n_other_chunk)


def test_libero_20hz_prev_delta_scaling() -> None:
    # Constant velocity 0.15 m/s along +x over 5 steps at 20 Hz (dt = 0.25 s).
    # At training rate 15.1515 Hz (dt_train = 33/500 = 0.066 s), 1-step delta is 0.15 * 0.066 = 0.0099 m.
    prev_p = np.array([0.0, 0.0, 0.2], dtype=np.float64)
    cur_p = np.array([0.15 * 0.25, 0.0, 0.2], dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)

    d_20hz = ev._compute_measured_prev_delta(
        cur_p, eye, prev_p, eye, step_div=5, step_dt_s=1.0 / 20.0
    )
    expected_1step = 0.15 * (33.0 / 500.0)
    assert np.isclose(d_20hz[0], expected_1step, atol=1e-6)

    # Unscaled (15.15 Hz native) divides directly by 5 -> 0.0075 m (24% smaller).
    d_raw = ev._compute_measured_prev_delta(cur_p, eye, prev_p, eye, step_div=5)
    assert np.isclose(d_raw[0], 0.0075, atol=1e-6)
    assert d_20hz[0] > d_raw[0] * 1.30


def test_vectorized_extract_mask_3d_points_matches_reference() -> None:
    rng = np.random.default_rng(7)
    h, w = 24, 32
    dm = rng.uniform(0.4, 1.2, size=(h, w)).astype(np.float32)
    dm[5, 6] = 0.0  # Invalid depth hole tested via patch median
    mask = np.zeros((h, w), dtype=bool)
    mask[4:12, 5:15] = True
    intr = (200.0, 210.0, 16.0, 12.0)
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, 3] = np.array([0.1, -0.2, 0.5])
    fr = e3m.MultiModalFrame(
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        depth_m=dm.astype(np.float64),
        target_mask=mask,
        dest_mask=np.zeros_like(mask),
        robot_mask=np.zeros_like(mask),
        intrinsics=intr,
        cam2base_cv=c2b,
    )
    got = ev.RoPE3DClosedLoopAgent._extract_mask_3d_points(dm, fr, mask, max_pts=32)
    assert got is not None and got.shape == (32, 3)

    # Reference scalar loop.
    ys, xs = np.nonzero(mask)
    ref_pts = [
        vpq.unproject_pixel_to_base(dm, intr, c2b, float(x) + 0.5, float(y) + 0.5)
        for y, x in zip(ys, xs)
    ]
    ref_arr = np.asarray([p for p in ref_pts if p is not None], dtype=np.float32)
    idx = np.linspace(0, ref_arr.shape[0] - 1, 32).round().astype(np.int64)
    assert np.allclose(got, ref_arr[idx], atol=1e-5)


def test_predict_batch_matches_single_predict_chunk_and_vlm_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = RoPE3DVlaConfig(
        dim=64,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=8,
        action_dim=10,
        conditioning_mode="anchor_point",
    )
    model = RoPE3DActionDiT(cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "model_state_dict").mkdir(parents=True)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg.__dict__), encoding="utf-8")
    torch.save(model.state_dict(), ckpt_dir / "model_state_dict" / "full_weights.pt")

    args = ev.parse_args(
        [
            "--env",
            "libero",
            "--ckpt",
            str(ckpt_dir),
            "--grounding-mode",
            "anchor_point",
            "--anchor-source",
            "oracle_t0",
            "--ode-steps",
            "4",
            "--seed",
            "77",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(tmp_path / "out.json"),
        ]
    )
    agent = ev.RoPE3DClosedLoopAgent(args)
    try:
        assert agent.needs_gt_seg(0) is True
        assert agent.needs_gt_seg(1) is False

        def _make_frame(val: float) -> e3m.MultiModalFrame:
            h, w = 32, 32
            mask = np.zeros((h, w), dtype=bool)
            mask[10:18, 10:18] = True
            return e3m.MultiModalFrame(
                rgb=np.zeros((h, w, 3), dtype=np.uint8),
                depth_m=np.full((h, w), val, dtype=np.float64),
                target_mask=mask,
                dest_mask=np.zeros((h, w), dtype=bool),
                robot_mask=np.zeros((h, w), dtype=bool),
                intrinsics=(32.0, 32.0, 16.0, 16.0),
                cam2base_cv=np.eye(4, dtype=np.float64),
            )

        f1 = _make_frame(0.6)
        f2 = _make_frame(0.9)
        ee_p = np.array([0.2, 0.0, 0.3], dtype=np.float64)
        ee_r = np.eye(3, dtype=np.float64)
        prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)

        c0_single, _, _ = agent.predict_chunk(
            f1,
            f1,
            "Pick up cube A.",
            ee_p,
            ee_r,
            1.0,
            prev_d,
            0,
            None,
            np.random.default_rng(1),
            case_id="case_a",
            eval_seed=77,
        )
        c1_single, _, _ = agent.predict_chunk(
            f2,
            f2,
            "Pick up cube B.",
            ee_p,
            ee_r,
            0.5,
            prev_d,
            0,
            None,
            np.random.default_rng(2),
            case_id="case_b",
            eval_seed=77,
        )
        batch_chunks, _, _ = agent.predict_batch(
            [
                {
                    "wrist_f": f1,
                    "ext_f": f1,
                    "prompt": "Pick up cube A.",
                    "ee_p": ee_p,
                    "ee_r": ee_r,
                    "grip_norm": 1.0,
                    "prev_delta": prev_d,
                    "chunk_idx": 0,
                    "cached_s": None,
                    "rng": np.random.default_rng(1),
                    "case_id": "case_a",
                    "eval_seed": 77,
                },
                {
                    "wrist_f": f2,
                    "ext_f": f2,
                    "prompt": "Pick up cube B.",
                    "ee_p": ee_p,
                    "ee_r": ee_r,
                    "grip_norm": 0.5,
                    "prev_delta": prev_d,
                    "chunk_idx": 0,
                    "cached_s": None,
                    "rng": np.random.default_rng(2),
                    "case_id": "case_b",
                    "eval_seed": 77,
                },
            ]
        )
        assert batch_chunks.shape == (2, 8, 10)
        assert np.allclose(batch_chunks[0], c0_single, atol=1e-5)
        assert np.allclose(batch_chunks[1], c1_single, atol=1e-5)

        # Verify VLM error capture in vllm_point mode.
        agent.args.anchor_source = "vllm_point"
        agent._vllm_opener = vpq.build_vllm_opener()
        agent._vllm_chat_url = "http://127.0.0.1:1/v1/chat/completions"
        assert agent.needs_gt_seg(0) is False

        monkeypatch.setattr(
            vpq,
            "query_native_point_vllm",
            lambda *a, **kw: (None, 1.5, "URLError:refused", ""),
        )
        _, anc_val, _, _, vlm_errs = agent._resolve_episode_anchors(
            f1,
            f1,
            [f1.depth_m, f1.depth_m],
            "Stack A on B.",
            True,
            np.random.default_rng(0),
        )
        assert not bool(anc_val.any())
        assert any(e.startswith("target:URLError") for e in vlm_errs)
        assert any(e.startswith("dest:URLError") for e in vlm_errs)
    finally:
        agent.close()


def test_validate_eval_contract_rejects_counterfactual_vlm_and_fails_before_isaac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_anc = RoPE3DVlaConfig(conditioning_mode="anchor_point")
    args_vllm = SimpleNamespace(
        env="libero",
        libero_eval_mode="pick",
        grounding_mode="anchor_point",
        anchor_source="vllm_point",
        vlm_url="http://127.0.0.1:8000",
        counterfactual_swap=True,
        num_envs=1,
    )
    with pytest.raises(ValueError, match="vllm_point"):
        ev._validate_eval_contract(cfg_anc, args_vllm)

    cfg_vlm = RoPE3DVlaConfig(conditioning_mode="visual_firewall", text_dim=128)
    args_live = SimpleNamespace(
        env="libero",
        libero_eval_mode="pick",
        grounding_mode="live_vlm_s",
        vlm_model_path=Path("/tmp/vlm"),
        counterfactual_swap=True,
        num_envs=1,
    )
    with pytest.raises(ValueError, match="live_vlm_s"):
        ev._validate_eval_contract(cfg_vlm, args_live)

    # main() must fail contract validation BEFORE instantiating RoboLabSession.
    ckpt_dir = tmp_path / "ckpt_early"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(cfg_anc.__dict__), encoding="utf-8"
    )

    def _boom_session(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("RoboLabSession must not boot before contract validation!")

    monkeypatch.setattr(ev.robolab_env, "RoboLabSession", _boom_session)
    with pytest.raises(ValueError, match="no GT segmentation masks"):
        ev.main(
            [
                "--env",
                "robolab",
                "--ckpt",
                str(ckpt_dir),
                "--grounding-mode",
                "anchor_point",
                "--anchor-source",
                "oracle_t0",
                "--out-json",
                str(tmp_path / "out.json"),
            ]
        )


# ---------------------------------------------------------------------------
# 3. vec_eval tests (work-stealing, crash/timeout isolation, non-deadlock teardown)
# ---------------------------------------------------------------------------


def test_work_stealing_queue_libero_bddl_affinity_and_tail_steal() -> None:
    cases = [
        {"case_id": "a0", "bddl_rel": "a.bddl", "init_idx": 0},
        {"case_id": "a1", "bddl_rel": "a.bddl", "init_idx": 1},
        {"case_id": "a2", "bddl_rel": "a.bddl", "init_idx": 2},
        {"case_id": "b0", "bddl_rel": "b.bddl", "init_idx": 0},
    ]
    q = vec_eval._WorkStealingQueue(cases, group_key="bddl_rel")
    # Slot 0 takes largest unowned group (a.bddl); Slot 1 takes unowned b.bddl.
    c_s0_0 = q.pop_for_slot(0)
    c_s1_0 = q.pop_for_slot(1)
    assert c_s0_0 is not None and c_s0_0["bddl_rel"] == "a.bddl"
    assert c_s1_0 is not None and c_s1_0["bddl_rel"] == "b.bddl"

    # Slot 0 stays on a.bddl (affinity).
    c_s0_1 = q.pop_for_slot(0)
    assert c_s0_1 is not None and c_s0_1["bddl_rel"] == "a.bddl"

    # Slot 1 finishes b.bddl (now empty) and steals remaining a.bddl case at tail!
    c_s1_1 = q.pop_for_slot(1)
    assert c_s1_1 is not None and c_s1_1["bddl_rel"] == "a.bddl"
    assert q.pop_for_slot(0) is None
    assert q.remaining_count() == 0


def test_vec_eval_worker_crash_isolation_and_in_worker_videos(tmp_path: Path) -> None:
    cases = [
        {"case_id": "ok_0", "suite": "s", "prompt": "p0", "ok": True},
        {"case_id": "crash_me", "suite": "s", "prompt": "p1", "ok": True},
        {"case_id": "fail_0", "suite": "s", "prompt": "p2", "ok": False},
        {"case_id": "ok_1", "suite": "s", "prompt": "p3", "ok": True},
        {"case_id": "fail_1", "suite": "s", "prompt": "p4", "ok": False},
    ]
    vid_dir = tmp_path / "vids"
    seen_frames_lens: list[int] = []

    def _on_done(rec: dict[str, Any], frames: list[Any], done: int, total: int) -> None:
        del rec, done, total
        seen_frames_lens.append(len(frames))

    recs = vec_eval.run_vectorized_eval(
        env_name="maniskill3",
        cases=cases,
        policy=_DummyPolicy(),
        state_mode="real_qpos",
        camera_view="native",
        eval_seed=0,
        num_envs=2,
        pipeline_waves=2,
        max_videos=2,  # 1 ok + 1 fail quota
        on_case_done=_on_done,
        worker_timeout_s=10.0,
        video_out_dir=vid_dir,
        video_fps=10.0,
        worker_target=_mock_worker_crash_on_case,
    )
    assert [r["meta"]["case_id"] for r in recs] == [c["case_id"] for c in cases]
    by_id = {r["meta"]["case_id"]: r for r in recs}
    assert by_id["crash_me"]["metrics"]["failure_bucket"] == "sim_or_policy_error"
    assert "worker_crash" in by_id["crash_me"]["metrics"]["failure_detail"]
    assert by_id["ok_0"]["metrics"]["strict_success"] is True
    assert by_id["ok_1"]["metrics"]["strict_success"] is True
    assert by_id["fail_0"]["metrics"]["strict_success"] is False
    # Zero raw frame buffers pickled over Pipe when video_out_dir is set!
    assert all(n == 0 for n in seen_frames_lens)
    saved_ok = list(vid_dir.glob("ok_*.mp4"))
    saved_fail = list(vid_dir.glob("fail_*.mp4"))
    assert len(saved_ok) <= 1 and len(saved_fail) <= 1
    assert len(saved_ok) + len(saved_fail) >= 1


def test_vec_eval_worker_timeout_does_not_hang() -> None:
    cases = [
        {"case_id": "ok_0", "suite": "s", "prompt": "p0"},
        {"case_id": "hang_me", "suite": "s", "prompt": "p1"},
    ]
    t0 = time.monotonic()
    recs = vec_eval.run_vectorized_eval(
        env_name="maniskill3",
        cases=cases,
        policy=_DummyPolicy(),
        state_mode="real_qpos",
        camera_view="native",
        eval_seed=0,
        num_envs=2,
        pipeline_waves=1,
        max_videos=0,
        on_case_done=lambda *a: None,
        worker_timeout_s=7.0,
        worker_target=_mock_worker_hang_on_case,
    )
    dt = time.monotonic() - t0
    assert dt < 20.0
    by_id = {r["meta"]["case_id"]: r for r in recs}
    assert by_id["ok_0"]["metrics"]["strict_success"] is True
    assert by_id["hang_me"]["metrics"]["failure_bucket"] == "sim_or_policy_error"
    assert "worker_timeout" in by_id["hang_me"]["metrics"]["failure_detail"]


def test_vec_eval_2wave_teardown_no_deadlock_on_policy_exception() -> None:
    cases = [
        {"case_id": "c0", "suite": "s", "prompt": "p0"},
        {"case_id": "c1", "suite": "s", "prompt": "p1"},
    ]
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="synthetic GPU OOM"):
        vec_eval.run_vectorized_eval(
            env_name="maniskill3",
            cases=cases,
            policy=_ExplodingPolicy(),
            state_mode="real_qpos",
            camera_view="native",
            eval_seed=0,
            num_envs=2,
            pipeline_waves=2,
            max_videos=0,
            on_case_done=lambda *a: None,
            worker_timeout_s=15.0,
            worker_target=_mock_worker_slow_second_wave,
        )
    # Must terminate workers BEFORE shutting down ThreadPoolExecutor (no 15s-30s hang).
    assert time.monotonic() - t0 < 8.0


# ---------------------------------------------------------------------------
# 4. runner.py tests
# ---------------------------------------------------------------------------


def test_runner_run_tag_uniqueness_pipeline_waves_and_atomic_write(
    tmp_path: Path,
) -> None:
    t_full = runner._build_run_tag(
        label="ckptA",
        env_name="libero",
        robot_uid="panda",
        camera_view="native",
        state_mode="real_qpos",
        eval_seed=0,
        limit=None,
    )
    t_lim = runner._build_run_tag(
        label="ckptA",
        env_name="libero",
        robot_uid="panda",
        camera_view="native",
        state_mode="real_qpos",
        eval_seed=0,
        limit=10,
    )
    t_seed = runner._build_run_tag(
        label="ckptA",
        env_name="libero",
        robot_uid="panda",
        camera_view="native",
        state_mode="real_qpos",
        eval_seed=3,
        limit=None,
    )
    t_both = runner._build_run_tag(
        label="ckptA",
        env_name="libero",
        robot_uid="panda",
        camera_view="native",
        state_mode="real_qpos",
        eval_seed=3,
        limit=10,
    )
    t_dot = runner._build_run_tag(
        label="ckptA",
        env_name="libero",
        robot_uid="panda",
        camera_view="native",
        state_mode="real_qpos",
        eval_seed=3,
        limit=10,
        t0_point_dot_source="oracle_t0",
        counterfactual_swap=True,
    )
    assert t_full == "ckptA_libero_native_real_qpos"
    assert t_lim == "ckptA_libero_native_real_qpos_n10"
    assert t_seed == "ckptA_libero_native_real_qpos_seed3"
    assert t_both == "ckptA_libero_native_real_qpos_seed3_n10"
    assert t_dot == "ckptA_libero_native_real_qpos_dot_oracle_t0_cfswap_seed3_n10"
    assert len({t_full, t_lim, t_seed, t_both, t_dot}) == 5

    assert runner._resolve_pipeline_waves(None, 1) == 1
    assert runner._resolve_pipeline_waves(None, 2) == 2
    assert runner._resolve_pipeline_waves(None, 16) == 2
    assert runner._resolve_pipeline_waves(1, 16) == 1

    out_p = tmp_path / "sub" / "report.json"
    runner._atomic_write_json(out_p, {"ok": True, "n": 42})
    assert json.loads(out_p.read_text(encoding="utf-8")) == {"ok": True, "n": 42}
    assert list(out_p.parent.glob("*.tmp.*")) == []
