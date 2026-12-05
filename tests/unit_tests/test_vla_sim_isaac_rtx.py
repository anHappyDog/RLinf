# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the native Isaac Sim 4.5 RTX renderer integration in evaluations/vla_sim."""

from __future__ import annotations

import inspect
import json
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_vla_sim_eval import _DummyEmbodiment, _DummySimWorld  # noqa: E402

_RLINF_ROOT = Path(__file__).resolve().parents[2]
_BASE_DIR = Path(os.environ.get("VLA_SIM_BASE_DIR", "/mnt/public/daibo"))
_FR3_XML = Path(
    os.environ.get(
        "VLA_SIM_FR3_MODEL_XML",
        str(_BASE_DIR / "results/pickup_standard_eval_smoke_20261123T172922/franka_assets/model.xml"),
    )
)
_GRIPPER_LUT = Path(
    os.environ.get(
        "VLA_SIM_GRIPPER_LUT_NPZ",
        str(_BASE_DIR / "pickup/data-generation/fixed-scene/molmo_gripper_geometry.npz"),
    )
)
_ASSETS_JSON = Path(
    os.environ.get(
        "VLA_SIM_ASSETS_JSON",
        str(_BASE_DIR / "pickup/assets/d13_sim2real_v2/ASSETS_D13.json"),
    )
)
_TEXTURES_DIR = Path(
    os.environ.get(
        "VLA_SIM_TEXTURES_DIR",
        str(_BASE_DIR / "pickup/assets/d13_sim2real_v2/textures"),
    )
)
_REAL_ASSETS_AVAILABLE = (
    _FR3_XML.is_file()
    and _GRIPPER_LUT.is_file()
    and _ASSETS_JSON.is_file()
    and _TEXTURES_DIR.is_dir()
)


def _make_dummy_scene_and_layout(
    *,
    task_type: str = "pick",
    prompt: str = "Pick up the red cube",
    target_name: str = "item_0",
    base_name: str | None = None,
    emb: _DummyEmbodiment | None = None,
) -> tuple[Any, Any, Any, Any]:
    from vla_sim_datagen.tasks.base import EpisodeVerdict, TaskLayout

    emb = emb or _DummyEmbodiment(arm_dof=7)
    objects = [
        SimpleNamespace(name="item_0"),
        SimpleNamespace(name="item_1"),
    ]
    layout = TaskLayout(
        task_type=task_type,
        prompt=prompt,
        target_name=target_name,
        objects=objects,
        base_name=base_name,
    )
    scene = SimpleNamespace(
        embodiment=emb,
        primary_cam_name="calibrated_external",
        wrist_cam_name="robot_0/calibrated_wrist",
        auxiliary_cam_name="calibrated_auxiliary_external",
        entities={},
    )
    cfg = SimpleNamespace(
        embodiment=SimpleNamespace(render_size=(64, 48)),
        task=SimpleNamespace(min_lift_m=0.05, stack_settle_steps=5),
    )

    class _DummyTask:
        def __init__(self) -> None:
            self.verdict = EpisodeVerdict(
                strict_success=False,
                eligible=True,
                status="failed",
                reason="insufficient max lift",
                metrics={},
            )

        def verify(self, *args: Any, **kwargs: Any) -> EpisodeVerdict:
            return self.verdict

    return scene, layout, cfg, _DummyTask()


# ---------------------------------------------------------------------------
# 1. Binary Framing Protocol & RGB Batch Round-Trip
# ---------------------------------------------------------------------------


def test_protocol_abstract_uds_framing_and_rgb_batch_roundtrip():
    from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
        build_abstract_socket_address,
        decode_cli_socket_address,
        encode_cli_socket_address,
        pack_rgb_batch,
        recv_message,
        send_message,
        unpack_rgb_batch,
    )

    addr = build_abstract_socket_address(os.getpid(), "gpu_test", 3)
    assert addr.startswith("\0vla_sim_rtx_")
    cli_addr = encode_cli_socket_address(addr)
    assert cli_addr.startswith("@vla_sim_rtx_")
    assert decode_cli_socket_address(cli_addr) == addr

    rng = np.random.default_rng(1234)
    batch_in = [
        {
            "base_0_rgb": rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8),
            "left_wrist_0_rgb": rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8),
        },
        {},  # All cameras skipped (e.g., full blackout without video)
        {
            "base_0_rgb": rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8),
            "left_wrist_0_rgb": rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8),
            "base_1_rgb": rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8),
        },
    ]
    items_meta, payload = pack_rgb_batch(batch_in)

    received: dict[str, Any] = {}
    ready = threading.Event()

    def _server() -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(addr)
            srv.listen(1)
            ready.set()
            conn, _ = srv.accept()
            with conn:
                hdr, body = recv_message(conn)
                received["hdr"] = hdr
                received["body"] = body
                send_message(conn, {"status": "ok", "items_meta": hdr["items_meta"]}, body)
        finally:
            srv.close()

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)

    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        cli.connect(addr)
        send_message(cli, {"cmd": "echo", "items_meta": items_meta}, payload)
        resp_hdr, resp_body = recv_message(cli)
    finally:
        cli.close()
    t.join(timeout=5.0)

    assert resp_hdr["status"] == "ok"
    batch_out = unpack_rgb_batch(resp_hdr["items_meta"], resp_body)
    assert len(batch_out) == len(batch_in)
    for expected, actual in zip(batch_in, batch_out, strict=True):
        assert set(actual.keys()) == set(expected.keys())
        for k, arr in expected.items():
            assert actual[k].dtype == np.uint8
            assert actual[k].shape == arr.shape
            assert actual[k].flags["C_CONTIGUOUS"]
            assert actual[k].flags["OWNDATA"]
            assert np.array_equal(actual[k], arr)

    # Verify EOF raises ConnectionError cleanly
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s2.close()
    try:
        with pytest.raises(ConnectionError):
            recv_message(s1)
    finally:
        s1.close()


@pytest.mark.skipif(not _REAL_ASSETS_AVAILABLE, reason="Real MuJoCo D13/FR3 assets not present")
def test_protocol_extract_scene_manifest_and_frame_pose_on_real_mujoco_scene(tmp_path: Path):
    from evaluations.vla_sim.panel import generate_panel, reconstruct_case_world
    from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
        extract_frame_pose_state,
        extract_scene_manifest,
    )

    asset_overrides = {
        "embodiment_asset_path": str(_FR3_XML),
        "gripper_lut_path": str(_GRIPPER_LUT),
        "assets_json_path": str(_ASSETS_JSON),
        "textures_dir_path": str(_TEXTURES_DIR),
    }
    panel = generate_panel(
        suites=["pick_id", "pnp"],
        suite_counts={"pick_id": 1, "pnp": 1},
        asset_overrides=asset_overrides,
        max_attempts_per_train_seed=0,
    )
    cache_dir = tmp_path / "asset_cache"

    for case in panel["cases"]:
        with reconstruct_case_world(
            case, asset_overrides=asset_overrides, egl=False, verify=True
        ) as ctx:
            manifest = extract_scene_manifest(
                ctx["world"],
                scene_id=f"{case['case_id']}__0",
                asset_cache_dir=cache_dir,
            )
            gids = [g["gid"] for g in manifest["geoms"]]
            assert len(gids) > 0
            assert len(gids) == len(set(gids)), "Every visual geom must have a unique gid"
            assert isinstance(manifest["desk_dz"], float)
            for g in manifest["geoms"]:
                if g["mesh_npz_path"] is not None:
                    assert Path(g["mesh_npz_path"]).is_file()
                if g["tex_path"] is not None:
                    assert Path(g["tex_path"]).is_file()

            frame_state = extract_frame_pose_state(
                ctx["world"],
                ctx["scene"],
                ctx["scene"].embodiment,
                scene_id=f"{case['case_id']}__0",
                render_size=(624, 352),
                cams=2,
            )
            assert set(frame_state["cameras"].keys()) == {"base_0_rgb", "left_wrist_0_rgb"}
            assert len(frame_state["arm_qpos"]) == ctx["scene"].embodiment.arm_dof
            assert len(frame_state["geom_poses"]) == len(gids)
            encoded_len = len(json.dumps(frame_state).encode("utf-8"))
            assert encoded_len < 16_384, f"FramePoseState unexpectedly large: {encoded_len} bytes"


# ---------------------------------------------------------------------------
# 2. EpisodeSession(render_observations=False), wrong_object_contact_ever & 6 failure_buckets
# ---------------------------------------------------------------------------


def test_episode_session_render_observations_false_and_manifest_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from evaluations.vla_sim.renderers import isaac_rtx_protocol as proto
    from evaluations.vla_sim.rollout import EpisodeSession

    world = _DummySimWorld(arm_dof=7)
    world.q = np.linspace(-0.2, 0.2, 7)
    world.grip_w = 0.055
    scene, layout, cfg, task = _make_dummy_scene_and_layout()

    manifest_calls: list[dict[str, Any]] = []
    frame_calls: list[dict[str, Any]] = []

    def _fake_manifest(w: Any, *, scene_id: str, asset_cache_dir: str | Path) -> dict[str, Any]:
        manifest_calls.append({"scene_id": scene_id, "asset_cache_dir": str(asset_cache_dir)})
        return {"scene_id": scene_id, "desk_dz": 0.01, "geoms": []}

    def _fake_frame(
        w: Any,
        sc: Any,
        emb: Any,
        *,
        scene_id: str,
        render_size: tuple[int, int],
        cams: int,
        skip_camera_slots: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        frame_calls.append(
            {
                "scene_id": scene_id,
                "render_size": render_size,
                "cams": cams,
                "skip_camera_slots": skip_camera_slots,
            }
        )
        return {
            "scene_id": scene_id,
            "arm_qpos": emb.get_arm_qpos(w).tolist(),
            "gripper_driver_rad": 0.0,
            "geom_poses": [],
            "cameras": {},
        }

    monkeypatch.setattr(proto, "extract_scene_manifest", _fake_manifest)
    monkeypatch.setattr(proto, "extract_frame_pose_state", _fake_frame)

    # Case A: blackout_external=True, save_video=False -> skip base_0_rgb
    session = EpisodeSession(
        world=world,
        scene=scene,
        layout=layout,
        task=task,
        cfg=cfg,
        action_representation="absolute",
        action_horizon=4,
        action_dim=8,
        max_steps=8,
        exec_chunk=2,
        cams=2,
        blackout_external=True,
        blackout_wrist=False,
        save_video=False,
        render_observations=False,
        asset_cache_dir=tmp_path,
        scene_id="pick_id_000__0",
    )

    obs0 = session.get_observation()
    assert world.render_calls == []
    assert obs0["raw_images"] == {}
    assert obs0["prompt"] == layout.prompt
    expected_state = np.concatenate([world.q, [world.grip_w]]).astype(np.float32)
    assert np.allclose(obs0["state"], expected_state)
    assert obs0["state_mask"].dtype == bool and obs0["state_mask"].shape == (8,)
    assert obs0["state_mask"].all()
    assert obs0["render_state"]["scene_manifest"] is not None
    assert len(manifest_calls) == 1
    assert frame_calls[-1]["skip_camera_slots"] == ("base_0_rgb",)

    # Step 1 chunk -> obs1 must NOT re-extract scene_manifest and must still do 0 render_rgb calls.
    chunk = np.zeros((4, 8), dtype=np.float32)
    obs1, done, res = session.step_chunk(chunk)
    assert not done and res is None and obs1 is not None
    assert world.render_calls == []
    assert len(manifest_calls) == 1
    assert obs1["render_state"]["scene_manifest"] is None
    assert len(frame_calls) == 2

    # Case B: blackout_external=True, save_video=False, capture_real_for_video=True -> do NOT skip
    session_vid = EpisodeSession(
        world=world,
        scene=scene,
        layout=layout,
        task=task,
        cfg=cfg,
        action_representation="absolute",
        action_horizon=4,
        action_dim=8,
        max_steps=8,
        exec_chunk=2,
        cams=3,
        blackout_external=True,
        blackout_wrist=True,
        save_video=False,
        capture_real_for_video=True,
        render_observations=False,
        asset_cache_dir=tmp_path,
        scene_id="pick_id_001__0",
    )
    _ = session_vid.get_observation()
    assert frame_calls[-1]["skip_camera_slots"] == ()
    assert world.render_calls == []


def test_wrong_object_contact_ever_and_all_six_failure_buckets():
    from vla_sim_datagen.backends.base import ContactPair
    from vla_sim_datagen.tasks.base import EpisodeVerdict

    from evaluations.vla_sim.rollout import EpisodeSession, classify_failure_bucket

    # 1. Direct unit check of all 6 buckets via classify_failure_bucket
    assert (
        classify_failure_bucket(
            strict_success=True,
            failure_mode="none",
            task_type="pick",
            approach_5cm=True,
            correct_target_contact_ever=True,
            wrong_object_lift=False,
            wrong_object_contact_ever=False,
        )
        == "success"
    )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="policy_action_failure:invalid_policy_output",
            task_type="pick",
            approach_5cm=False,
            correct_target_contact_ever=False,
            wrong_object_lift=False,
            wrong_object_contact_ever=False,
        )
        == "sim_or_policy_error"
    )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="simulation_failure:mujoco_badqacc",
            task_type="pnp",
            approach_5cm=True,
            correct_target_contact_ever=True,
            wrong_object_lift=False,
            wrong_object_contact_ever=False,
        )
        == "sim_or_policy_error"
    )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="wrong_object_lift",
            task_type="pick",
            approach_5cm=True,
            correct_target_contact_ever=True,
            wrong_object_lift=True,
            wrong_object_contact_ever=True,
        )
        == "wrong_target"
    )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="insufficient_lift",
            task_type="pick",
            approach_5cm=False,
            correct_target_contact_ever=False,
            wrong_object_lift=False,
            wrong_object_contact_ever=True,
        )
        == "wrong_target"
    )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="insufficient_lift",
            task_type="pick",
            approach_5cm=False,
            correct_target_contact_ever=False,
            wrong_object_lift=False,
            wrong_object_contact_ever=False,
        )
        == "approach_miss"
    )
    for mode in (
        "outside_receptacle",
        "receptacle_tipped",
        "still_in_contact",
        "stack_xy_offset",
        "stack_z_gap",
        "block_tilted",
        "settle_toppled",
    ):
        tt = "pnp" if "receptacle" in mode else "stacking"
        assert (
            classify_failure_bucket(
                strict_success=False,
                failure_mode=mode,
                task_type=tt,
                approach_5cm=True,
                correct_target_contact_ever=True,
                wrong_object_lift=False,
                wrong_object_contact_ever=False,
            )
            == "place_or_release_miss"
        )
    assert (
        classify_failure_bucket(
            strict_success=False,
            failure_mode="object_slipped",
            task_type="pick",
            approach_5cm=True,
            correct_target_contact_ever=True,
            wrong_object_lift=False,
            wrong_object_contact_ever=False,
        )
        == "grasp_slip"
    )

    # 2. End-to-end EpisodeSession + EvalTelemetryRecorder contact tracking -> wrong_target
    world = _DummySimWorld(arm_dof=7)
    # Keep EE far from target item_0 (0.20 m > 0.05 m) and put pad_left in contact with distractor item_1
    world.ee_pos = np.array([0.42, 0.12, 0.25], dtype=np.float64)
    world.contacts = [
        ContactPair(
            body_a="pad_left",
            body_b="item_1",
            geom_a="pad_left_g",
            geom_b="item_1_g",
            distance_m=0.001,
        )
    ]
    scene, layout, cfg, task = _make_dummy_scene_and_layout(task_type="pick")
    session = EpisodeSession(
        world=world,
        scene=scene,
        layout=layout,
        task=task,
        cfg=cfg,
        action_representation="absolute",
        action_horizon=2,
        action_dim=8,
        max_steps=2,
        exec_chunk=2,
    )
    _, done, res = session.step_chunk(np.zeros((2, 8), dtype=np.float32))
    assert done and res is not None
    assert res.telemetry["wrong_object_contact_ever"] is True
    assert res.telemetry["approach_5cm"] is False
    assert res.telemetry["failure_bucket"] == "wrong_target"

    # 3. End-to-end grasp_slip (approached within 5cm, contacted target, failed verify)
    world2 = _DummySimWorld(arm_dof=7)
    world2.ee_pos = np.array([0.42, 0.0, 0.08], dtype=np.float64)  # 3cm from item_0
    world2.contacts = [
        ContactPair(
            body_a="pad_right",
            body_b="item_0",
            geom_a="pad_right_g",
            geom_b="item_0_g",
            distance_m=0.0,
        )
    ]
    scene2, layout2, cfg2, task2 = _make_dummy_scene_and_layout(task_type="pick")
    task2.verdict = EpisodeVerdict(
        strict_success=False,
        eligible=True,
        status="failed",
        reason="object slipped during hold",
        metrics={},
    )
    session2 = EpisodeSession(
        world=world2,
        scene=scene2,
        layout=layout2,
        task=task2,
        cfg=cfg2,
        action_representation="absolute",
        action_horizon=2,
        action_dim=8,
        max_steps=2,
        exec_chunk=2,
    )
    _, done2, res2 = session2.step_chunk(np.zeros((2, 8), dtype=np.float32))
    assert done2 and res2 is not None
    assert res2.telemetry["approach_5cm"] is True
    assert res2.telemetry["wrong_object_contact_ever"] is False
    assert res2.telemetry["failure_bucket"] == "grasp_slip"


# ---------------------------------------------------------------------------
# 3. Blackout + save_video Slot Isolation, Report Aggregation & CLI Args
# ---------------------------------------------------------------------------


def test_rtx_blackout_and_save_video_slot_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from evaluations.vla_sim import eval as eval_mod

    written_videos: dict[str, list[dict[str, np.ndarray]]] = {}

    def _fake_write_video(frames: list[dict[str, np.ndarray]], out_path: Path, fps: int = 4) -> None:
        written_videos[out_path.name] = [
            {k: v.copy() for k, v in f.items()} for f in frames
        ]

    monkeypatch.setattr(eval_mod, "_write_diagnostic_video", _fake_write_video)

    slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]] = {}
    video_futures: list[Any] = []

    def _frame(val: int) -> np.ndarray:
        return np.full((12, 16, 3), val, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=1) as video_exec:
        # Step 1: slot 0 runs case_A, slot 1 runs case_B with blackout_external=True & save_video=True
        obs_a0: dict[str, Any] = {}
        obs_b0: dict[str, Any] = {}
        eval_mod._apply_rtx_rendered_batch(
            [0, 1],
            [obs_a0, obs_b0],
            ["case_A", "case_B"],
            [
                {"base_0_rgb": _frame(11), "left_wrist_0_rgb": _frame(22)},
                {"base_0_rgb": _frame(33), "left_wrist_0_rgb": _frame(44)},
            ],
            cams=2,
            render_size=(16, 12),
            blackout_external=True,
            blackout_wrist=False,
            save_video=True,
            slot_video_frames=slot_video_frames,
        )
        # Policy sees zeroed external camera and real wrist camera
        assert int(obs_a0["raw_images"]["base_0_rgb"].sum()) == 0
        assert int(obs_a0["raw_images"]["left_wrist_0_rgb"][0, 0, 0]) == 22
        assert int(obs_b0["raw_images"]["base_0_rgb"].sum()) == 0
        assert int(obs_b0["raw_images"]["left_wrist_0_rgb"][0, 0, 0]) == 44

        # Slot 0 finishes case_A -> pop & submit BEFORE slot 0 is reused for case_C
        eval_mod._pop_and_submit_slot_video(
            0,
            slot_video_frames,
            video_dir=tmp_path,
            video_executor=video_exec,
            video_futures=video_futures,
        )

        # Step 2: slot 0 is reused for case_C, slot 1 continues case_B
        obs_c0: dict[str, Any] = {}
        obs_b1: dict[str, Any] = {}
        eval_mod._apply_rtx_rendered_batch(
            [0, 1],
            [obs_c0, obs_b1],
            ["case_C", "case_B"],
            [
                {"base_0_rgb": _frame(55), "left_wrist_0_rgb": _frame(66)},
                {"base_0_rgb": _frame(77), "left_wrist_0_rgb": _frame(88)},
            ],
            cams=2,
            render_size=(16, 12),
            blackout_external=True,
            blackout_wrist=False,
            save_video=True,
            slot_video_frames=slot_video_frames,
        )
        eval_mod._pop_and_submit_slot_video(
            0,
            slot_video_frames,
            video_dir=tmp_path,
            video_executor=video_exec,
            video_futures=video_futures,
        )
        eval_mod._pop_and_submit_slot_video(
            1,
            slot_video_frames,
            video_dir=tmp_path,
            video_executor=video_exec,
            video_futures=video_futures,
        )
        for fut in video_futures:
            fut.result()

    # Diagnostic videos have un-blacked real external pixels and zero cross-episode leak
    assert set(written_videos.keys()) == {"case_A.mp4", "case_B.mp4", "case_C.mp4"}
    assert len(written_videos["case_A.mp4"]) == 1
    assert int(written_videos["case_A.mp4"][0]["base_0_rgb"][0, 0, 0]) == 11
    assert len(written_videos["case_C.mp4"]) == 1
    assert int(written_videos["case_C.mp4"][0]["base_0_rgb"][0, 0, 0]) == 55
    assert len(written_videos["case_B.mp4"]) == 2
    assert [int(f["base_0_rgb"][0, 0, 0]) for f in written_videos["case_B.mp4"]] == [33, 77]

    # When save_video=False & blackout_external=True, skipped base_0_rgb is zero-filled cleanly
    obs_no_vid: dict[str, Any] = {}
    eval_mod._apply_rtx_rendered_batch(
        [0],
        [obs_no_vid],
        ["case_D"],
        [{"left_wrist_0_rgb": _frame(99)}],
        cams=2,
        render_size=(16, 12),
        blackout_external=True,
        blackout_wrist=False,
        save_video=False,
        slot_video_frames={},
    )
    assert obs_no_vid["raw_images"]["base_0_rgb"].shape == (12, 16, 3)
    assert int(obs_no_vid["raw_images"]["base_0_rgb"].sum()) == 0
    assert int(obs_no_vid["raw_images"]["left_wrist_0_rgb"][0, 0, 0]) == 99


def test_report_aggregation_new_metrics_and_cli_flags():
    from evaluations.vla_sim.eval import build_eval_report, build_parser
    from evaluations.vla_sim.policy import VlaSimPolicy

    # Verify VlaSimPolicy.__init__ accepts torch_compile kwarg with default False
    sig = inspect.signature(VlaSimPolicy.__init__)
    assert "torch_compile" in sig.parameters
    assert sig.parameters["torch_compile"].default is False

    # Verify CLI parser supports all new Isaac RTX and torch-compile flags
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/fake_ckpt",
            "--panel",
            "/tmp/fake_panel.json",
            "--output",
            "/tmp/out.json",
            "--renderer",
            "isaac_rtx",
            "--isaac-python",
            "/tmp/py",
            "--isaac-cache-dir",
            "/tmp/cache",
            "--isaac-workcell-usd",
            "/tmp/workcell.usda",
            "--isaac-robot-usd-dir",
            "/tmp/robots",
            "--isaac-render-workers",
            "2",
            "--isaac-slots-per-worker",
            "4",
            "--isaac-aa-mode",
            "fxaa",
            "--torch-compile",
        ]
    )
    assert args.renderer == "isaac_rtx"
    assert args.isaac_render_workers == 2
    assert args.isaac_slots_per_worker == 4
    assert args.isaac_aa_mode == "fxaa"
    assert args.torch_compile is True

    # Verify build_eval_report aggregates approach_5cm_rate and failure_bucket_breakdown safely
    cases = [
        {
            "case_id": "pick_id_000",
            "suite": "pick_id",
            "prompt_exact": "Pick up the red cube",
            "episode_seed": 1,
            "eval_seed": 0,
            "strict_success": True,
            "failure_mode": "none",
            "steps": 40,
            "chunks": 5,
            "ik_fallback_steps": 0,
            "wall_s": 1.0,
            "gpu_id": "0",
            "tags": {"pose_regime": "home_exact"},
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": True,
                "approach_5cm": True,
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
                "failure_bucket": "success",
            },
        },
        {
            "case_id": "pick_id_001",
            "suite": "pick_id",
            "prompt_exact": "Pick up the blue cube",
            "episode_seed": 2,
            "eval_seed": 0,
            "strict_success": False,
            "failure_mode": "insufficient_lift",
            "steps": 160,
            "chunks": 20,
            "ik_fallback_steps": 0,
            "wall_s": 2.0,
            "gpu_id": "0",
            "tags": {"pose_regime": "home_exact"},
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": False,
                "approach_5cm": False,
                "correct_target_contact_ever": False,
                "wrong_object_lift": False,
                "failure_bucket": "approach_miss",
            },
        },
    ]
    report = build_eval_report(
        model_name="m",
        policy_meta={"path": "/tmp/ckpt"},
        panel_path=Path("/tmp/panel.json"),
        panel_sha256="abc",
        panel_data={"master_seed": 1},
        selected_suites=["pick_id"],
        eval_config={"renderer": "isaac_rtx", "cams": 2},
        case_results=cases,
        wall_seconds=3.0,
    )
    assert report["per_suite"]["pick_id"]["approach_5cm_rate"] == pytest.approx(0.5)
    assert report["per_suite"]["pick_id"]["failure_bucket_breakdown"] == {
        "approach_miss": 1,
        "success": 1,
    }
    assert report["overall"]["approach_5cm_rate"] == pytest.approx(0.5)
    assert report["overall"]["failure_bucket_breakdown"] == {
        "approach_miss": 1,
        "success": 1,
    }


# ---------------------------------------------------------------------------
# 4. IsaacRtxRendererPool Multi-Worker Fan-Out, Reassembly, Error & Shutdown
# ---------------------------------------------------------------------------

_MOCK_SERVER_CODE = """
import argparse
import os
import socket
import sys
import numpy as np

from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
    PROTOCOL_VERSION,
    decode_cli_socket_address,
    pack_rgb_batch,
    recv_message,
    send_message,
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket-addr", required=True)
    p.add_argument("--phys-gpu-id", default="0")
    p.add_argument("--workcell-usd", default="")
    p.add_argument("--robot-usd-dir", default="")
    p.add_argument("--render-width", type=int, default=32)
    p.add_argument("--render-height", type=int, default=24)
    p.add_argument("--slots-per-worker", type=int, default=2)
    p.add_argument("--aa-mode", default="dlaa")
    p.add_argument("--portable-root", default="")
    args, _ = p.parse_known_args()

    addr = decode_cli_socket_address(args.socket_addr)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(addr)
    srv.listen(4)
    pid_tag = os.getpid() % 251
    shutdown = False
    try:
        while not shutdown:
            conn, _ = srv.accept()
            with conn:
                while not shutdown:
                    try:
                        hdr, _ = recv_message(conn)
                    except ConnectionError:
                        break
                    op = hdr.get("op")
                    if op == "ping":
                        send_message(
                            conn,
                            {
                                "status": "ok",
                                "protocol_version": PROTOCOL_VERSION,
                                "slots_per_worker": args.slots_per_worker,
                                "aa_mode": args.aa_mode,
                                "render_size": [args.render_width, args.render_height],
                            },
                        )
                    elif op == "render_batch":
                        items = hdr.get("items", [])
                        if any(it.get("scene_id") == "FORCE_ERROR" for it in items):
                            send_message(conn, {"status": "error", "error": "injected server error"})
                            continue
                        batch = []
                        for it in items:
                            frames = {}
                            slot_val = int(it.get("slot_idx", 0))
                            local_slot = int(it.get("local_slot", 0))
                            has_manifest = 1 if it.get("scene_manifest") is not None else 0
                            for cam_slot, cam_cfg in it.get("cameras", {}).items():
                                w = int(cam_cfg.get("width", args.render_width))
                                h = int(cam_cfg.get("height", args.render_height))
                                img = np.zeros((h, w, 3), dtype=np.uint8)
                                img[:, :, 0] = slot_val * 10 + local_slot
                                img[:, :, 1] = pid_tag
                                img[:, :, 2] = 100 + has_manifest if cam_slot == "base_0_rgb" else 200 + has_manifest
                                frames[cam_slot] = img
                            batch.append(frames)
                        meta, payload = pack_rgb_batch(batch)
                        send_message(conn, {"status": "ok", "items_meta": meta}, payload)
                    elif op == "shutdown":
                        send_message(conn, {"status": "ok"})
                        shutdown = True
                    else:
                        send_message(conn, {"status": "error", "error": f"bad op {op}"})
    finally:
        srv.close()

if __name__ == "__main__":
    main()
"""


def test_isaac_rtx_renderer_pool_parallel_fanout_order_error_and_shutdown(tmp_path: Path):
    from evaluations.vla_sim.renderers.isaac_rtx_client import IsaacRtxRendererPool

    mock_script = tmp_path / "mock_rtx_server.py"
    mock_script.write_text(_MOCK_SERVER_CODE, encoding="utf-8")
    cache_dir = tmp_path / "rtx_cache"

    pool = IsaacRtxRendererPool(
        phys_gpu_id="0",
        isaac_python=sys.executable,
        cache_dir=cache_dir,
        workcell_usd=tmp_path / "dummy_workcell.usda",
        robot_usd_dir=tmp_path / "dummy_robots",
        render_size=(32, 24),
        render_workers=2,
        slots_per_worker=2,
        aa_mode="auto",
        envs_per_gpu=4,
        startup_timeout_s=15.0,
        rpc_timeout_s=15.0,
        server_script=mock_script,
    )
    try:
        assert pool.aa_mode == "dlaa"
        assert (cache_dir / "gpu0" / "w0").is_dir()
        assert (cache_dir / "gpu0" / "w1").is_dir()

        # Deliberately pass slots out of order [3, 0, 2, 1] across W=2, S=2
        cam_spec = {
            "base_0_rgb": {"width": 32, "height": 24},
            "left_wrist_0_rgb": {"width": 32, "height": 24},
        }
        order = [3, 0, 2, 1]
        reqs = [
            {
                "slot_idx": s,
                "slot_id": s,
                "scene_id": f"case_{s}__0",
                "arm_qpos": [0.0] * 7,
                "gripper_driver_rad": 0.0,
                "geom_poses": [],
                "cameras": cam_spec,
                "scene_manifest": {"scene_id": f"case_{s}__0", "desk_dz": 0.0, "geoms": []}
                if s in (0, 3)
                else None,
            }
            for s in order
        ]
        out = pool.render_batch(reqs)
        assert len(out) == 4

        pid_by_slot: dict[int, int] = {}
        for idx, s in enumerate(order):
            expected_local = (s // 2) % 2
            expected_manifest_flag = 1 if s in (0, 3) else 0
            base = out[idx]["base_0_rgb"]
            wrist = out[idx]["left_wrist_0_rgb"]
            assert base.shape == (24, 32, 3) and base.dtype == np.uint8
            assert wrist.shape == (24, 32, 3) and wrist.dtype == np.uint8
            assert int(base[0, 0, 0]) == s * 10 + expected_local
            assert int(base[0, 0, 2]) == 100 + expected_manifest_flag
            assert int(wrist[0, 0, 2]) == 200 + expected_manifest_flag
            pid_by_slot[s] = int(base[0, 0, 1])

        # Verify slot 0 & 2 hit the same worker (worker 0), slot 1 & 3 hit worker 1 (distinct PID)
        assert pid_by_slot[0] == pid_by_slot[2]
        assert pid_by_slot[1] == pid_by_slot[3]
        assert pid_by_slot[0] != pid_by_slot[1]

        # Verify server error propagation
        with pytest.raises(RuntimeError, match="injected server error"):
            pool.render_batch(
                [
                    {
                        "slot_idx": 0,
                        "scene_id": "FORCE_ERROR",
                        "arm_qpos": [0.0] * 7,
                        "gripper_driver_rad": 0.0,
                        "geom_poses": [],
                        "cameras": cam_spec,
                    }
                ]
            )
    finally:
        pool.close()

    # Pool is closed cleanly and rejects further calls
    with pytest.raises(RuntimeError, match="already closed"):
        pool.render_batch([{"slot_idx": 0, "scene_id": "x", "cameras": {}}])


def test_export_mujoco_texture_atomic_tints_by_mat_rgba(tmp_path: Path):
    """Gate-1 Guardrail #2: exported receptacle textures multiply RGB by mat_rgba[:3] and hash it."""
    from PIL import Image
    from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
        _export_mujoco_texture_atomic,
    )

    class _FakeMjModel:
        def __init__(self) -> None:
            self.tex_height = [4]
            self.tex_width = [4]
            self.tex_nchannel = [3]
            self.tex_adr = [0]
            # Neutral gray (200, 200, 200) grayscale-normalized texture
            self.tex_data = np.full(4 * 4 * 3, 200, dtype=np.uint8)

    fake_model = _FakeMjModel()
    blue_rgba = (0.1, 0.2, 0.9, 1.0)
    red_rgba = (0.9, 0.1, 0.1, 1.0)

    blue_path = _export_mujoco_texture_atomic(fake_model, 0, blue_rgba, tmp_path)
    red_path = _export_mujoco_texture_atomic(fake_model, 0, red_rgba, tmp_path)

    assert blue_path != red_path
    blue_rgb = np.asarray(Image.open(blue_path), dtype=np.uint8)
    red_rgb = np.asarray(Image.open(red_path), dtype=np.uint8)
    np.testing.assert_array_equal(blue_rgb[0, 0], np.array([20, 40, 180], dtype=np.uint8))
    np.testing.assert_array_equal(red_rgb[0, 0], np.array([180, 20, 20], dtype=np.uint8))


# ---------------------------------------------------------------------------
# 5. Per-Camera Renderer Split (--isaac-rtx-cameras) & Flow-Time Wrist Route CLI
# ---------------------------------------------------------------------------


def test_isaac_rtx_cameras_split_base_and_wrist_policy_and_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify --isaac-rtx-cameras={base,wrist} splits MuJoCo vs RTX rendering and merges cleanly."""
    from evaluations.vla_sim import eval as eval_mod
    from evaluations.vla_sim.renderers import isaac_rtx_protocol as proto
    from evaluations.vla_sim.rollout import EpisodeSession

    def _fake_manifest(w: Any, *, scene_id: str, asset_cache_dir: str | Path) -> dict[str, Any]:
        return {"scene_id": scene_id, "desk_dz": 0.0, "geoms": []}

    def _fake_frame(
        w: Any,
        sc: Any,
        emb: Any,
        *,
        scene_id: str,
        render_size: tuple[int, int],
        cams: int,
        skip_camera_slots: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        rw, rh = int(render_size[0]), int(render_size[1])
        all_slots = (
            ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
            if cams == 3
            else ("base_0_rgb", "left_wrist_0_rgb")
        )
        skip_set = set(skip_camera_slots)
        cameras = {
            slot: {"width": rw, "height": rh}
            for slot in all_slots
            if slot not in skip_set
        }
        return {
            "scene_id": scene_id,
            "arm_qpos": emb.get_arm_qpos(w).tolist(),
            "gripper_driver_rad": 0.0,
            "geom_poses": [],
            "cameras": cameras,
            "render_size": [rw, rh],
        }

    monkeypatch.setattr(proto, "extract_scene_manifest", _fake_manifest)
    monkeypatch.setattr(proto, "extract_frame_pose_state", _fake_frame)

    class _MockRtxPool:
        def __init__(self) -> None:
            self.requested_camera_sets: list[set[str]] = []
            self._rtx_values = {
                "base_0_rgb": 51,
                "base_1_rgb": 52,
                "left_wrist_0_rgb": 61,
            }

        def render_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, np.ndarray]]:
            out: list[dict[str, np.ndarray]] = []
            for req in requests:
                cams_dict = req.get("cameras") or {}
                self.requested_camera_sets.append(set(cams_dict.keys()))
                frames: dict[str, np.ndarray] = {}
                for slot, ccfg in cams_dict.items():
                    w = int(ccfg["width"])
                    h = int(ccfg["height"])
                    frames[slot] = np.full((h, w, 3), self._rtx_values[slot], dtype=np.uint8)
                out.append(frames)
            return out

    # _DummySimWorld.render_rgb returns: primary=200, wrist=123, auxiliary=77.
    # _MockRtxPool returns: base_0_rgb=51, base_1_rgb=52, left_wrist_0_rgb=61.
    cases = [
        ("base", 2, ["robot_0/calibrated_wrist"], {"base_0_rgb"}, {"base_0_rgb": 51, "left_wrist_0_rgb": 123}),
        (
            "base",
            3,
            ["robot_0/calibrated_wrist"],
            {"base_0_rgb", "base_1_rgb"},
            {"base_0_rgb": 51, "left_wrist_0_rgb": 123, "base_1_rgb": 52},
        ),
        ("wrist", 2, ["calibrated_external"], {"left_wrist_0_rgb"}, {"base_0_rgb": 200, "left_wrist_0_rgb": 61}),
        (
            "wrist",
            3,
            ["calibrated_external", "calibrated_auxiliary_external"],
            {"left_wrist_0_rgb"},
            {"base_0_rgb": 200, "left_wrist_0_rgb": 61, "base_1_rgb": 77},
        ),
    ]

    for mode, cams, expected_mj_calls, expected_rtx_slots, expected_pixels in cases:
        world = _DummySimWorld(arm_dof=7)
        scene, layout, cfg, task = _make_dummy_scene_and_layout()
        rtx_slots = eval_mod._resolve_rtx_camera_slots(mode, cams)
        session = EpisodeSession(
            world=world,
            scene=scene,
            layout=layout,
            task=task,
            cfg=cfg,
            action_representation="absolute",
            action_horizon=4,
            action_dim=8,
            max_steps=8,
            exec_chunk=2,
            cams=cams,
            save_video=False,
            capture_real_for_video=True,
            render_observations=False,
            asset_cache_dir=tmp_path,
            scene_id=f"{mode}_{cams}cam__0",
            rtx_camera_slots=rtx_slots,
        )
        obs = session.get_observation()
        assert world.render_calls == expected_mj_calls

        pool = _MockRtxPool()
        rs = obs.pop("render_state")
        req = dict(rs["frame_state"])
        req["slot_idx"] = 0
        req["slot_id"] = 0
        if rs.get("scene_manifest") is not None:
            req["scene_manifest"] = rs["scene_manifest"]
        rendered_batch = pool.render_batch([req])
        assert pool.requested_camera_sets == [expected_rtx_slots]

        slot_video_frames: dict[int, tuple[str, list[dict[str, np.ndarray]]]] = {}
        eval_mod._apply_rtx_rendered_batch(
            [0],
            [obs],
            [f"case_{mode}_{cams}"],
            rendered_batch,
            cams=cams,
            render_size=cfg.embodiment.render_size,
            blackout_external=False,
            blackout_wrist=False,
            save_video=True,
            slot_video_frames=slot_video_frames,
        )
        assert "video_images" not in obs
        assert set(obs["raw_images"].keys()) == set(expected_pixels.keys())
        vid_frame = slot_video_frames[0][1][0]
        assert set(vid_frame.keys()) == set(expected_pixels.keys())
        for slot_name, expected_val in expected_pixels.items():
            assert int(obs["raw_images"][slot_name][0, 0, 0]) == expected_val
            assert int(vid_frame[slot_name][0, 0, 0]) == expected_val

    # Blackout + save_video=True under split mode ("base" with blackout_wrist=True):
    # MuJoCo renders real wrist for video, zeros wrist for policy, RTX renders base_0_rgb.
    world_bo = _DummySimWorld(arm_dof=7)
    scene_bo, layout_bo, cfg_bo, task_bo = _make_dummy_scene_and_layout()
    session_bo = EpisodeSession(
        world=world_bo,
        scene=scene_bo,
        layout=layout_bo,
        task=task_bo,
        cfg=cfg_bo,
        action_representation="absolute",
        action_horizon=4,
        action_dim=8,
        max_steps=8,
        exec_chunk=2,
        cams=2,
        blackout_external=False,
        blackout_wrist=True,
        save_video=False,
        capture_real_for_video=True,
        render_observations=False,
        asset_cache_dir=tmp_path,
        scene_id="base_bo_vid__0",
        rtx_camera_slots=eval_mod._resolve_rtx_camera_slots("base", 2),
    )
    obs_bo = session_bo.get_observation()
    assert world_bo.render_calls == ["robot_0/calibrated_wrist"]
    assert int(obs_bo["raw_images"]["left_wrist_0_rgb"].sum()) == 0
    assert int(obs_bo["video_images"]["left_wrist_0_rgb"][0, 0, 0]) == 123

    pool_bo = _MockRtxPool()
    rs_bo = obs_bo.pop("render_state")
    rendered_bo = pool_bo.render_batch([dict(rs_bo["frame_state"], slot_idx=0, slot_id=0)])
    assert pool_bo.requested_camera_sets == [{"base_0_rgb"}]

    svf_bo: dict[int, tuple[str, list[dict[str, np.ndarray]]]] = {}
    eval_mod._apply_rtx_rendered_batch(
        [0],
        [obs_bo],
        ["case_bo_vid"],
        rendered_bo,
        cams=2,
        render_size=cfg_bo.embodiment.render_size,
        blackout_external=False,
        blackout_wrist=True,
        save_video=True,
        slot_video_frames=svf_bo,
    )
    assert "video_images" not in obs_bo
    assert int(obs_bo["raw_images"]["base_0_rgb"][0, 0, 0]) == 51
    assert int(obs_bo["raw_images"]["left_wrist_0_rgb"].sum()) == 0
    assert int(svf_bo[0][1][0]["base_0_rgb"][0, 0, 0]) == 51
    assert int(svf_bo[0][1][0]["left_wrist_0_rgb"][0, 0, 0]) == 123

    # Blackout without video skips MuJoCo render_rgb for the blacked-out MuJoCo slot too.
    world_bo_novid = _DummySimWorld(arm_dof=7)
    session_bo_novid = EpisodeSession(
        world=world_bo_novid,
        scene=scene_bo,
        layout=layout_bo,
        task=task_bo,
        cfg=cfg_bo,
        action_representation="absolute",
        action_horizon=4,
        action_dim=8,
        max_steps=8,
        exec_chunk=2,
        cams=2,
        blackout_external=False,
        blackout_wrist=True,
        save_video=False,
        capture_real_for_video=False,
        render_observations=False,
        asset_cache_dir=tmp_path,
        scene_id="base_bo_novid__0",
        rtx_camera_slots=eval_mod._resolve_rtx_camera_slots("base", 2),
    )
    obs_bo_novid = session_bo_novid.get_observation()
    assert world_bo_novid.render_calls == []
    assert int(obs_bo_novid["raw_images"]["left_wrist_0_rgb"].sum()) == 0
    assert "video_images" not in obs_bo_novid


def test_isaac_rtx_cameras_and_flow_time_wrist_route_cli_and_eval_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify CLI flags and evaluate_single_model plumbing for --isaac-rtx-cameras & --flow-time-wrist-route."""
    from evaluations.vla_sim import eval as eval_mod

    parser = eval_mod.build_parser()
    defaults = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/fake_ckpt",
            "--panel",
            "/tmp/fake_panel.json",
            "--output",
            "/tmp/out.json",
        ]
    )
    assert defaults.isaac_rtx_cameras == "all"
    assert defaults.flow_time_wrist_route == "none"
    assert defaults.flow_time_wrist_tau == pytest.approx(0.6303)

    custom = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/fake_ckpt",
            "--panel",
            "/tmp/fake_panel.json",
            "--output",
            "/tmp/out.json",
            "--renderer",
            "isaac_rtx",
            "--isaac-rtx-cameras",
            "base",
            "--isaac-python",
            "/tmp/py",
            "--isaac-cache-dir",
            "/tmp/cache",
            "--isaac-workcell-usd",
            "/tmp/workcell.usda",
            "--isaac-robot-usd-dir",
            "/tmp/robots",
            "--flow-time-wrist-route",
            "high_t",
            "--flow-time-wrist-tau",
            "0.75",
        ]
    )
    assert custom.isaac_rtx_cameras == "base"
    assert custom.flow_time_wrist_route == "high_t"
    assert custom.flow_time_wrist_tau == pytest.approx(0.75)

    captured_model_cfgs: list[dict[str, Any]] = []

    class _FakeQueue:
        def __init__(self) -> None:
            self._items: list[dict[str, Any]] = []

        def put(self, item: dict[str, Any]) -> None:
            self._items.append(item)

        def get(self, timeout: float | None = None) -> dict[str, Any]:
            return self._items.pop(0)

    class _FakeProc:
        def __init__(self, target: Any, args: Any) -> None:
            self.exitcode = 0
            self._q, self._gpu, self._model_cfg, self._shard = args
            captured_model_cfgs.append(dict(self._model_cfg))

        def start(self) -> None:
            self._q.put(
                {
                    "gpu_id": self._gpu,
                    "policy_meta": {"path": self._model_cfg["model_path"]},
                    "cases": [
                        {
                            "case_id": c["case_id"],
                            "suite": c["suite"],
                            "prompt_exact": "Pick up the red cube",
                            "episode_seed": 1,
                            "eval_seed": 0,
                            "strict_success": True,
                            "failure_mode": "none",
                            "steps": 16,
                            "chunks": 2,
                            "ik_fallback_steps": 0,
                            "wall_s": 0.5,
                            "gpu_id": self._gpu,
                            "tags": {"pose_regime": "home_exact"},
                            "verdict_metrics": {},
                            "telemetry": {
                                "approach_10cm": True,
                                "approach_5cm": True,
                                "correct_target_contact_ever": True,
                                "wrong_object_lift": False,
                                "failure_bucket": "success",
                            },
                        }
                        for c in self._shard
                    ],
                }
            )

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float | None = None) -> None:
            pass

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    class _FakeCtx:
        def Queue(self) -> _FakeQueue:
            return _FakeQueue()

        def Process(self, target: Any, args: Any) -> _FakeProc:
            return _FakeProc(target, args)

    monkeypatch.setattr(eval_mod.mp, "get_context", lambda name: _FakeCtx())
    out_json = tmp_path / "report.json"
    report = eval_mod.evaluate_single_model(
        model_name="m_ftvr",
        model_path=tmp_path / "ckpt",
        merge_mode=None,
        base_ckpt=None,
        panel_path=tmp_path / "panel.json",
        panel_data={"master_seed": 1},
        panel_sha256="deadbeef",
        cases=[{"case_id": "pick_id_000", "suite": "pick_id", "max_steps": 160}],
        selected_suites=["pick_id"],
        gpus=["0"],
        args=custom,
        output_path=out_json,
    )
    assert len(captured_model_cfgs) == 1
    assert captured_model_cfgs[0]["isaac_rtx_cameras"] == "base"
    assert captured_model_cfgs[0]["flow_time_wrist_route"] == "high_t"
    assert captured_model_cfgs[0]["flow_time_wrist_tau"] == pytest.approx(0.75)

    assert report["config"]["isaac_rtx_cameras"] == "base"
    assert report["config"]["isaac_rtx"]["cameras"] == "base"
    assert report["config"]["flow_time_wrist_route"] == "high_t"
    assert report["config"]["flow_time_wrist_tau"] == pytest.approx(0.75)



