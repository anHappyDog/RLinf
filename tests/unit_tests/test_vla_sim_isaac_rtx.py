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
        str(
            _BASE_DIR
            / "results/pickup_standard_eval_smoke_20261123T172922/franka_assets/model.xml"
        ),
    )
)
_GRIPPER_LUT = Path(
    os.environ.get(
        "VLA_SIM_GRIPPER_LUT_NPZ",
        str(
            _BASE_DIR / "pickup/data-generation/fixed-scene/molmo_gripper_geometry.npz"
        ),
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
                send_message(
                    conn, {"status": "ok", "items_meta": hdr["items_meta"]}, body
                )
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


@pytest.mark.skipif(
    not _REAL_ASSETS_AVAILABLE, reason="Real MuJoCo D13/FR3 assets not present"
)
def test_protocol_extract_scene_manifest_and_frame_pose_on_real_mujoco_scene(
    tmp_path: Path,
):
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
            assert len(gids) == len(set(gids)), (
                "Every visual geom must have a unique gid"
            )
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
            assert set(frame_state["cameras"].keys()) == {
                "base_0_rgb",
                "left_wrist_0_rgb",
            }
            assert len(frame_state["arm_qpos"]) == ctx["scene"].embodiment.arm_dof
            assert len(frame_state["geom_poses"]) == len(gids)
            encoded_len = len(json.dumps(frame_state).encode("utf-8"))
            assert encoded_len < 16_384, (
                f"FramePoseState unexpectedly large: {encoded_len} bytes"
            )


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

    def _fake_manifest(
        w: Any, *, scene_id: str, asset_cache_dir: str | Path
    ) -> dict[str, Any]:
        manifest_calls.append(
            {"scene_id": scene_id, "asset_cache_dir": str(asset_cache_dir)}
        )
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

    def _fake_write_video(
        frames: list[dict[str, np.ndarray]], out_path: Path, fps: int = 4
    ) -> None:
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
    assert [int(f["base_0_rgb"][0, 0, 0]) for f in written_videos["case_B.mp4"]] == [
        33,
        77,
    ]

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

    # Verify zero-lag safe defaults when RTX flags are omitted
    default_args = parser.parse_args(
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
        ]
    )
    assert default_args.isaac_render_workers == 1
    assert default_args.isaac_aa_mode == "auto"

    from evaluations.vla_sim.renderers.isaac_rtx_client import IsaacRtxRendererPool
    from evaluations.vla_sim.renderers.isaac_rtx_server import _compute_render_ticks

    pool_sig = inspect.signature(IsaacRtxRendererPool.__init__)
    assert pool_sig.parameters["render_workers"].default == 1
    assert pool_sig.parameters["aa_mode"].default == "auto"
    assert _compute_render_ticks("fxaa") == 3
    assert _compute_render_ticks("fxaa", any_scene_switched=True) == 3
    assert _compute_render_ticks("fxaa", lazy_cam_created=True) == 4
    assert _compute_render_ticks("none") == 3
    assert _compute_render_ticks("dlaa") == 5
    assert _compute_render_ticks("dlaa", any_scene_switched=True) == 6
    assert _compute_render_ticks("dlaa", lazy_cam_created=True) == 6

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


def test_isaac_rtx_renderer_pool_parallel_fanout_order_error_and_shutdown(
    tmp_path: Path,
):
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
        assert pool.aa_mode == "fxaa"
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
                "scene_manifest": {
                    "scene_id": f"case_{s}__0",
                    "desk_dz": 0.0,
                    "geoms": [],
                }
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
    np.testing.assert_array_equal(
        blue_rgb[0, 0], np.array([20, 40, 180], dtype=np.uint8)
    )
    np.testing.assert_array_equal(
        red_rgb[0, 0], np.array([180, 20, 20], dtype=np.uint8)
    )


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

    def _fake_manifest(
        w: Any, *, scene_id: str, asset_cache_dir: str | Path
    ) -> dict[str, Any]:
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

        def render_batch(
            self, requests: list[dict[str, Any]]
        ) -> list[dict[str, np.ndarray]]:
            out: list[dict[str, np.ndarray]] = []
            for req in requests:
                cams_dict = req.get("cameras") or {}
                self.requested_camera_sets.append(set(cams_dict.keys()))
                frames: dict[str, np.ndarray] = {}
                for slot, ccfg in cams_dict.items():
                    w = int(ccfg["width"])
                    h = int(ccfg["height"])
                    frames[slot] = np.full(
                        (h, w, 3), self._rtx_values[slot], dtype=np.uint8
                    )
                out.append(frames)
            return out

    # _DummySimWorld.render_rgb returns: primary=200, wrist=123, auxiliary=77.
    # _MockRtxPool returns: base_0_rgb=51, base_1_rgb=52, left_wrist_0_rgb=61.
    cases = [
        (
            "base",
            2,
            ["robot_0/calibrated_wrist"],
            {"base_0_rgb"},
            {"base_0_rgb": 51, "left_wrist_0_rgb": 123},
        ),
        (
            "base",
            3,
            ["robot_0/calibrated_wrist"],
            {"base_0_rgb", "base_1_rgb"},
            {"base_0_rgb": 51, "left_wrist_0_rgb": 123, "base_1_rgb": 52},
        ),
        (
            "wrist",
            2,
            ["calibrated_external"],
            {"left_wrist_0_rgb"},
            {"base_0_rgb": 200, "left_wrist_0_rgb": 61},
        ),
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
    rendered_bo = pool_bo.render_batch(
        [dict(rs_bo["frame_state"], slot_idx=0, slot_id=0)]
    )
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


# ---------------------------------------------------------------------------
# 6. Upgrades 1-4: Custom RTX Resolution, Persistent Workers, 2-Wave Pipeline, Remote TCP
# ---------------------------------------------------------------------------


def test_write_diagnostic_video_mixed_heights_resizes_proportionally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Upgrade 1: mixed-height camera frames (e.g. 400x224 + 624x352) concatenate cleanly."""
    import types

    from evaluations.vla_sim import eval as eval_mod

    captured_frames: list[np.ndarray] = []

    fake_imageio_v2 = types.ModuleType("imageio.v2")

    def _fake_mimsave(path: str, frames: list[np.ndarray], fps: int = 4) -> None:
        captured_frames.extend(frames)
        Path(path).write_bytes(b"FAKE_MP4")

    fake_imageio_v2.mimsave = _fake_mimsave  # type: ignore[attr-defined]
    fake_imageio = types.ModuleType("imageio")
    fake_imageio.v2 = fake_imageio_v2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "imageio", fake_imageio)
    monkeypatch.setitem(sys.modules, "imageio.v2", fake_imageio_v2)

    frames = [
        {
            "base_0_rgb": np.full((224, 400, 3), 50, dtype=np.uint8),
            "left_wrist_0_rgb": np.full((352, 624, 3), 180, dtype=np.uint8),
        },
        {
            "base_0_rgb": np.full((224, 400, 3), 90, dtype=np.uint8),
            "left_wrist_0_rgb": np.full((352, 624, 3), 210, dtype=np.uint8),
        },
    ]
    out_mp4 = tmp_path / "mixed.mp4"
    eval_mod._write_diagnostic_video(frames, out_mp4, fps=4)
    assert out_mp4.is_file()
    assert len(captured_frames) == 2

    expected_left_w = int(round(400 * (352.0 / 224.0)))
    for idx, (left_val, right_val) in enumerate(((50, 180), (90, 210))):
        stitched = captured_frames[idx]
        assert stitched.dtype == np.uint8
        assert stitched.shape == (352, expected_left_w + 624, 3)
        assert int(stitched[10, 10, 0]) == left_val
        assert int(stitched[10, expected_left_w + 10, 0]) == right_val


def test_rtx_render_size_propagation_and_cli_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Upgrade 1 + Gate-2 P2: custom rtx_render_size propagates to extract_frame_pose_state & XOR/route fail fast."""
    from evaluations.vla_sim import eval as eval_mod
    from evaluations.vla_sim.renderers import isaac_rtx_protocol as proto
    from evaluations.vla_sim.rollout import EpisodeSession

    seen_render_sizes: list[tuple[int, int]] = []

    def _fake_manifest(
        w: Any, *, scene_id: str, asset_cache_dir: str | Path
    ) -> dict[str, Any]:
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
        seen_render_sizes.append((rw, rh))
        return {
            "scene_id": scene_id,
            "arm_qpos": emb.get_arm_qpos(w).tolist(),
            "gripper_driver_rad": 0.0,
            "geom_poses": [],
            "cameras": {
                s: {"width": rw, "height": rh}
                for s in ("base_0_rgb", "left_wrist_0_rgb")
                if s not in set(skip_camera_slots)
            },
            "render_size": [rw, rh],
        }

    monkeypatch.setattr(proto, "extract_scene_manifest", _fake_manifest)
    monkeypatch.setattr(proto, "extract_frame_pose_state", _fake_frame)

    world = _DummySimWorld(arm_dof=7)
    scene, layout, cfg, task = _make_dummy_scene_and_layout()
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
        render_observations=False,
        asset_cache_dir=tmp_path,
        scene_id="custom_res__0",
        rtx_camera_slots=("base_0_rgb",),
        rtx_render_size=(400, 224),
    )
    obs = session.get_observation()
    assert seen_render_sizes == [(400, 224)]
    assert obs["render_state"]["frame_state"]["render_size"] == [400, 224]
    # Non-RTX MuJoCo slot stays at embodiment default resolution (64x48 in dummy fixture).
    assert obs["raw_images"]["left_wrist_0_rgb"].shape == (
        cfg.embodiment.render_size[1],
        cfg.embodiment.render_size[0],
        3,
    )

    # XOR resolution validation
    assert eval_mod._resolve_isaac_render_size(0, 0) is None
    assert eval_mod._resolve_isaac_render_size(400, 224) == (400, 224)
    with pytest.raises(ValueError, match="both be 0 or both be > 0"):
        eval_mod._resolve_isaac_render_size(400, 0)
    with pytest.raises(ValueError, match="both be 0 or both be > 0"):
        eval_mod._resolve_isaac_render_size(0, 224)
    with pytest.raises(ValueError, match=">= 0"):
        eval_mod._resolve_isaac_render_size(-16, 224)

    # CLI flags defaults & overrides
    parser = eval_mod.build_parser()
    defaults = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/m",
            "--panel",
            "/tmp/p.json",
            "--output",
            "/tmp/o.json",
        ]
    )
    assert defaults.isaac_render_width == 0
    assert defaults.isaac_render_height == 0
    assert defaults.pipeline_waves == 0
    assert defaults.persistent_workers is None
    assert defaults.isaac_remote_ssh == ""
    assert defaults.isaac_remote_ssh_port == 22
    assert defaults.isaac_remote_host == ""
    assert defaults.isaac_remote_gpus == ""
    assert defaults.isaac_remote_port_base == 29200

    p_on = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/m",
            "--panel",
            "/tmp/p.json",
            "--output",
            "/tmp/o.json",
            "--persistent-workers",
            "--isaac-render-width",
            "400",
            "--isaac-render-height",
            "224",
            "--pipeline-waves",
            "2",
        ]
    )
    assert p_on.persistent_workers is True
    assert p_on.isaac_render_width == 400
    assert p_on.isaac_render_height == 224
    assert p_on.pipeline_waves == 2

    p_off = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/m",
            "--panel",
            "/tmp/p.json",
            "--output",
            "/tmp/o.json",
            "--no-persistent-workers",
        ]
    )
    assert p_off.persistent_workers is False

    # Fail-fast validation before spawning workers (both XOR width/height and invalid flow-time tau)
    spawned = False

    def _forbid_spawn(name: str) -> Any:
        nonlocal spawned
        spawned = True
        raise AssertionError("mp.get_context should not be called on invalid args")

    monkeypatch.setattr(eval_mod.mp, "get_context", _forbid_spawn)
    bad_xor = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/m",
            "--panel",
            "/tmp/p.json",
            "--output",
            "/tmp/o.json",
            "--isaac-render-width",
            "400",
        ]
    )
    with pytest.raises(ValueError, match="both be 0 or both be > 0"):
        eval_mod.evaluate_single_model(
            model_name="m",
            model_path=tmp_path,
            merge_mode=None,
            base_ckpt=None,
            panel_path=tmp_path / "p.json",
            panel_data={},
            panel_sha256="abc",
            cases=[{"case_id": "c0", "suite": "pick_id", "max_steps": 16}],
            selected_suites=["pick_id"],
            gpus=["0"],
            args=bad_xor,
            output_path=tmp_path / "out.json",
        )
    assert spawned is False

    bad_tau = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/m",
            "--panel",
            "/tmp/p.json",
            "--output",
            "/tmp/o.json",
            "--flow-time-wrist-route",
            "high_t",
            "--flow-time-wrist-tau",
            "1.5",
        ]
    )
    with pytest.raises(ValueError, match="tau in \\(0, 1\\)"):
        eval_mod.evaluate_single_model(
            model_name="m",
            model_path=tmp_path,
            merge_mode=None,
            base_ckpt=None,
            panel_path=tmp_path / "p.json",
            panel_data={},
            panel_sha256="abc",
            cases=[{"case_id": "c0", "suite": "pick_id", "max_steps": 16}],
            selected_suites=["pick_id"],
            gpus=["0"],
            args=bad_tau,
            output_path=tmp_path / "out.json",
        )
    assert spawned is False


def test_partition_remote_gpus_disjoint_and_eval_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Upgrade 4: disjoint contiguous remote GPU partitioning & per-GPU eval_config wiring."""
    from evaluations.vla_sim import eval as eval_mod

    slices = eval_mod.partition_remote_gpus(["1", "2"], ["0", "2", "3", "6", "7"])
    assert slices == [("0", "2"), ("3", "6", "7")]
    flat = [g for s in slices for g in s]
    assert len(flat) == len(set(flat)) == 5

    assert eval_mod.partition_remote_gpus(["0"], ["0", "1"]) == [("0", "1")]
    assert eval_mod.partition_remote_gpus(
        ["0", "1", "2"], ["0", "2", "3", "6", "7"]
    ) == [
        ("0",),
        ("2", "3"),
        ("6", "7"),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        eval_mod.partition_remote_gpus(["0", "1"], ["0", "0", "1"])
    with pytest.raises(ValueError, match="at least one remote GPU per local GPU"):
        eval_mod.partition_remote_gpus(["0", "1", "2"], ["0", "1"])
    with pytest.raises(ValueError, match="non-empty"):
        eval_mod.partition_remote_gpus(["0"], [])

    # Verify evaluate_single_model passes disjoint remote slices to each local GPU worker
    parser = eval_mod.build_parser()
    args = parser.parse_args(
        [
            "run",
            "--model",
            "/tmp/fake_ckpt",
            "--panel",
            "/tmp/fake_panel.json",
            "--output",
            "/tmp/out.json",
            "--gpus",
            "1,2",
            "--envs-per-gpu",
            "8",
            "--renderer",
            "isaac_rtx",
            "--isaac-python",
            "/tmp/py",
            "--isaac-cache-dir",
            "/tmp/cache",
            "--isaac-workcell-usd",
            "/tmp/wc.usda",
            "--isaac-robot-usd-dir",
            "/tmp/robots",
            "--isaac-render-width",
            "480",
            "--isaac-render-height",
            "272",
            "--isaac-remote-ssh",
            "render@remote-box",
            "--isaac-remote-ssh-port",
            "2222",
            "--isaac-remote-host",
            "127.0.0.1",
            "--isaac-remote-gpus",
            "0,2,3,6,7",
            "--isaac-remote-port-base",
            "29500",
        ]
    )

    captured: dict[str, dict[str, Any]] = {}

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
            self._q, self._gpu, self._cfg, self._shard = args
            captured[self._gpu] = dict(self._cfg)

        def start(self) -> None:
            self._q.put(
                {
                    "gpu_id": self._gpu,
                    "policy_meta": {"path": self._cfg["model_path"]},
                    "cases": [
                        {
                            "case_id": c["case_id"],
                            "suite": c["suite"],
                            "prompt_exact": "Pick",
                            "episode_seed": 1,
                            "eval_seed": 0,
                            "strict_success": True,
                            "failure_mode": "none",
                            "steps": 8,
                            "chunks": 1,
                            "ik_fallback_steps": 0,
                            "wall_s": 0.1,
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
    report = eval_mod.evaluate_single_model(
        model_name="m_remote",
        model_path=tmp_path / "ckpt",
        merge_mode=None,
        base_ckpt=None,
        panel_path=tmp_path / "panel.json",
        panel_data={"master_seed": 1},
        panel_sha256="deadbeef",
        cases=[
            {"case_id": "pick_id_000", "suite": "pick_id", "max_steps": 160},
            {"case_id": "pick_id_001", "suite": "pick_id", "max_steps": 160},
        ],
        selected_suites=["pick_id"],
        gpus=["1", "2"],
        args=args,
        output_path=tmp_path / "remote_report.json",
    )
    assert captured["1"]["isaac_remote_gpus"] == ("0", "2")
    assert captured["2"]["isaac_remote_gpus"] == ("3", "6", "7")
    assert captured["1"]["isaac_render_size"] == (480, 272)
    assert captured["1"]["isaac_remote_ssh_port"] == 2222
    assert captured["1"]["isaac_remote_port_base"] == 29500

    assert report["config"]["pipeline_waves"] == 2
    assert report["config"]["isaac_rtx"]["render_size"] == [480, 272]
    assert report["config"]["isaac_rtx"]["remote"]["gpu_partition"] == {
        "1": ["0", "2"],
        "2": ["3", "6", "7"],
    }


def _find_free_tcp_port_block(span: int = 40) -> int:
    """Find a TCP port base where [base, base + span) is currently unbound on 127.0.0.1."""
    import socket

    for base in range(38000, 58000, span):
        sockets: list[socket.socket] = []
        ok = True
        try:
            for offset in (0, 1, 16, 17, 32, 33):
                if offset >= span:
                    continue
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", base + offset))
                sockets.append(s)
        except OSError:
            ok = False
        finally:
            for s in sockets:
                s.close()
        if ok:
            return base
    raise RuntimeError("Could not find free localhost TCP port block")


_MOCK_TCP_SERVER_CODE = r"""
import argparse
import os
import sys
import numpy as np

from evaluations.vla_sim.renderers import isaac_rtx_server as srv


class _DummyTcpRenderer:
    def __init__(self, render_size, slots_per_worker, aa_mode, phys_gpu_id):
        self.render_size = render_size
        self.slots_per_worker = slots_per_worker
        self.aa_mode = aa_mode
        self.phys_gpu_id = phys_gpu_id

    def render_batch(self, items):
        out = []
        for item in items:
            if item.get("scene_id") == "FORCE_ERROR":
                raise RuntimeError("injected remote tcp error")
            slot_idx = int(item.get("slot_idx", 0))
            local_slot = int(item.get("local_slot", 0))
            cams = item.get("cameras") or {}
            frames = {}
            for cname, ccfg in cams.items():
                w = int(ccfg.get("width", self.render_size[0]))
                h = int(ccfg.get("height", self.render_size[1]))
                img = np.zeros((h, w, 3), dtype=np.uint8)
                img[:, :, 0] = (slot_idx * 10 + local_slot) % 256
                img[:, :, 1] = self.phys_gpu_id % 256
                img[:, :, 2] = 111 if cname == "base_0_rgb" else 222
                frames[cname] = img
            out.append(frames)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket-addr", default="")
    p.add_argument("--tcp-host", default="")
    p.add_argument("--tcp-port", type=int, default=0)
    p.add_argument("--exit-on-stdin-eof", action="store_true")
    p.add_argument("--phys-gpu-id", type=int, default=0)
    p.add_argument("--workcell-usd", required=True)
    p.add_argument("--robot-usd-dir", required=True)
    p.add_argument("--render-width", type=int, default=32)
    p.add_argument("--render-height", type=int, default=24)
    p.add_argument("--slots-per-worker", type=int, default=2)
    p.add_argument("--aa-mode", default="dlaa")
    p.add_argument("--portable-root", default="")
    args, _ = p.parse_known_args()
    renderer = _DummyTcpRenderer(
        (args.render_width, args.render_height),
        args.slots_per_worker,
        args.aa_mode,
        args.phys_gpu_id,
    )
    srv._serve_forever(
        renderer,
        args.socket_addr,
        tcp_host=args.tcp_host,
        tcp_port=args.tcp_port,
        exit_on_stdin_eof=args.exit_on_stdin_eof,
    )


if __name__ == "__main__":
    main()
"""


def test_remote_tcp_server_ping_probe_stdin_eof_and_pool_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Upgrade 4: TCP server ping/probe_ok, --exit-on-stdin-eof watchdog, and remote IsaacRtxRendererPool."""
    import socket
    import stat
    import subprocess
    import time

    from evaluations.vla_sim.renderers.isaac_rtx_client import IsaacRtxRendererPool
    from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
        recv_message,
        send_message,
    )

    mock_tcp_script = tmp_path / "mock_tcp_server.py"
    mock_tcp_script.write_text(_MOCK_TCP_SERVER_CODE, encoding="utf-8")

    # Part A: Direct TCP subprocess + ping asset_probe_path + --exit-on-stdin-eof
    port_base = _find_free_tcp_port_block(span=40)
    probe_file = tmp_path / "probe_exists.txt"
    probe_file.write_text("ok", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(_RLINF_ROOT) + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(mock_tcp_script),
            "--tcp-host",
            "127.0.0.1",
            "--tcp-port",
            str(port_base),
            "--phys-gpu-id",
            "0",
            "--workcell-usd",
            str(tmp_path / "wc.usda"),
            "--robot-usd-dir",
            str(tmp_path / "robots"),
            "--render-width",
            "32",
            "--render-height",
            "24",
            "--slots-per-worker",
            "2",
            "--exit-on-stdin-eof",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + 10.0
        sock: socket.socket | None = None
        while time.monotonic() < deadline:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect(("127.0.0.1", port_base))
                sock = s
                break
            except OSError:
                time.sleep(0.05)
        assert sock is not None, "Mock TCP server did not start listening"
        with sock:
            send_message(sock, {"op": "ping", "asset_probe_path": str(probe_file)})
            reply_ok, _ = recv_message(sock)
            assert reply_ok["status"] == "ok"
            assert reply_ok["pid"] == proc.pid
            assert isinstance(reply_ok["pgid"], int)
            assert reply_ok["probe_ok"] is True

            send_message(
                sock,
                {"op": "ping", "asset_probe_path": str(tmp_path / "missing_probe.txt")},
            )
            reply_miss, _ = recv_message(sock)
            assert reply_miss["status"] == "ok"
            assert reply_miss["probe_ok"] is False

        # Closing stdin must trigger --exit-on-stdin-eof clean exit without sending shutdown RPC
        assert proc.stdin is not None
        proc.stdin.close()
        ret = proc.wait(timeout=10.0)
        assert ret == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    # Part B: Full IsaacRtxRendererPool in remote TCP mode using a local fake `ssh` shim
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_ssh = fake_bin / "ssh"
    fake_ssh.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\ncmd="${!#}"\nexec bash -c "$cmd"\n',
        encoding="utf-8",
    )
    fake_ssh.chmod(fake_ssh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    pool_port_base = _find_free_tcp_port_block(span=40)
    cache_dir = tmp_path / "remote_cache"
    asset_cache_dir = cache_dir / "asset_cache"

    pool = IsaacRtxRendererPool(
        phys_gpu_id="0",
        isaac_python=sys.executable,
        cache_dir=cache_dir,
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_size=(32, 24),
        render_workers=1,
        slots_per_worker=2,
        aa_mode="dlaa",
        envs_per_gpu=4,
        startup_timeout_s=15.0,
        rpc_timeout_s=15.0,
        server_script=mock_tcp_script,
        remote_ssh="dummy@localhost",
        remote_ssh_port=22,
        remote_host="127.0.0.1",
        remote_gpus=("0", "1"),
        remote_port_base=pool_port_base,
        asset_cache_dir=asset_cache_dir,
    )
    try:
        assert pool.is_remote is True
        assert pool.render_workers == 2  # len(remote_gpus) * workers_per_gpu
        assert (cache_dir / "remote_gpu0" / "w0").is_dir()
        assert (cache_dir / "remote_gpu1" / "w0").is_dir()

        cam_spec = {
            "base_0_rgb": {"width": 32, "height": 24},
            "left_wrist_0_rgb": {"width": 32, "height": 24},
        }
        reqs = [
            {
                "slot_idx": s,
                "slot_id": s,
                "scene_id": f"rcase_{s}__0",
                "arm_qpos": [0.0] * 7,
                "gripper_driver_rad": 0.0,
                "geom_poses": [],
                "cameras": cam_spec,
            }
            for s in (3, 0, 2, 1)
        ]
        out = pool.render_batch(reqs)
        assert len(out) == 4
        # slots 0,2 -> worker 0 (remote GPU 0); slots 1,3 -> worker 1 (remote GPU 1)
        for idx, s in enumerate((3, 0, 2, 1)):
            base = out[idx]["base_0_rgb"]
            wrist = out[idx]["left_wrist_0_rgb"]
            assert base.shape == (24, 32, 3)
            assert int(base[0, 0, 0]) == s * 10 + ((s // 2) % 2)
            assert int(base[0, 0, 1]) == (s % 2)
            assert int(base[0, 0, 2]) == 111
            assert int(wrist[0, 0, 2]) == 222

        # Server-side RPC failure must propagate cleanly via RuntimeError
        with pytest.raises(RuntimeError, match="injected remote tcp error"):
            pool.render_batch(
                [
                    {
                        "slot_idx": 0,
                        "slot_id": 0,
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

    with pytest.raises(RuntimeError, match="already closed"):
        pool.render_batch([{"slot_idx": 0, "scene_id": "x", "cameras": {}}])

    # Remote launch script must align cache env vars with seeded $WDIR/cache/{omni,cuda,warp}
    from evaluations.vla_sim.renderers.isaac_rtx_client import (
        _build_remote_launch_script,
    )

    script = _build_remote_launch_script(
        cache_dir=cache_dir,
        worker_dir=cache_dir / "remote_gpu0" / "w0",
        isaac_python=Path(sys.executable),
        server_script=mock_tcp_script,
        remote_host="127.0.0.1",
        port=pool_port_base,
        rgpu="0",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_size=(32, 24),
        slots_per_worker=2,
        aa_mode="dlaa",
    )
    assert 'export OMNI_CACHE_DIR="$WDIR/cache/omni"' in script
    assert 'export CUDA_CACHE_PATH="$WDIR/cache/cuda"' in script
    assert 'export WARP_CACHE_DIR="$WDIR/cache/warp"' in script

    # probe_ok=False must fail fast during remote pool initialization and clean up
    orig_wait_ready = IsaacRtxRendererPool._wait_for_workers_ready

    def _unlink_probe_then_wait(self: IsaacRtxRendererPool) -> None:
        assert self._asset_probe_path is not None
        self._asset_probe_path.unlink(missing_ok=True)
        orig_wait_ready(self)

    monkeypatch.setattr(
        IsaacRtxRendererPool, "_wait_for_workers_ready", _unlink_probe_then_wait
    )
    with pytest.raises(RuntimeError, match="failed shared-storage probe"):
        IsaacRtxRendererPool(
            phys_gpu_id="0",
            isaac_python=sys.executable,
            cache_dir=tmp_path / "remote_cache_probe_fail",
            workcell_usd=tmp_path / "wc.usda",
            robot_usd_dir=tmp_path / "robots",
            render_size=(32, 24),
            render_workers=1,
            slots_per_worker=2,
            aa_mode="dlaa",
            envs_per_gpu=2,
            startup_timeout_s=15.0,
            rpc_timeout_s=15.0,
            server_script=mock_tcp_script,
            remote_ssh="dummy@localhost",
            remote_ssh_port=22,
            remote_host="127.0.0.1",
            remote_gpus=("0",),
            remote_port_base=_find_free_tcp_port_block(span=10),
            asset_cache_dir=asset_cache_dir,
        )


def test_two_wave_pipeline_bit_exact_parity_empty_wave_and_exception_teardown():
    """Upgrade 3: 2-wave vs 1-wave bit-exact parity, empty obs_slots wave, and exception teardown order."""
    import time

    from evaluations.vla_sim import eval as eval_mod

    class _MockEnvConn:
        """Deterministic in-memory mock of an env child pipe connection."""

        def __init__(self, slot: int, steps_by_case: dict[str, int]) -> None:
            self.slot = slot
            self._steps_by_case = steps_by_case
            self._pending_reply: dict[str, Any] | None = None
            self._case: dict[str, Any] | None = None
            self._gen = 0
            self._acc = 0.0
            self.closed = False

        def send(self, msg: dict[str, Any]) -> None:
            cmd = msg.get("cmd")
            if cmd == "start_case":
                self._case = msg["case"]
                self._gen = 0
                self._acc = 0.0
                self._pending_reply = self._make_obs_reply()
            elif cmd == "step_chunk":
                assert self._case is not None
                chunk = np.asarray(msg["action_chunk"], dtype=np.float64)
                self._acc += float(chunk.sum())
                self._gen += 1
                limit = self._steps_by_case[self._case["case_id"]]
                if self._gen >= limit:
                    self._pending_reply = {
                        "status": "done",
                        "result": {
                            "case_id": self._case["case_id"],
                            "suite": self._case["suite"],
                            "steps": self._gen * 8,
                            "chunks": self._gen,
                            "acc": round(self._acc, 6),
                            "strict_success": True,
                            "failure_mode": "none",
                        },
                    }
                else:
                    self._pending_reply = self._make_obs_reply()

        def _make_obs_reply(self) -> dict[str, Any]:
            assert self._case is not None
            cid = self._case["case_id"]
            val = (sum(ord(ch) for ch in cid) + self._gen * 13) % 251
            return {
                "status": "obs",
                "case_id": cid,
                "gen": self._gen,
                "obs": {
                    "state": np.array([float(val), float(self._gen)], dtype=np.float32),
                    "state_mask": np.ones(2, dtype=bool),
                    "raw_images": {},
                    "render_state": {
                        "frame_state": {
                            "scene_id": f"{cid}__0",
                            "render_size": [32, 24],
                            "pixel_val": val,
                        },
                        "scene_manifest": {"scene_id": f"{cid}__0"}
                        if self._gen == 0
                        else None,
                    },
                },
            }

        def recv(self) -> dict[str, Any]:
            assert self._pending_reply is not None
            rep = self._pending_reply
            self._pending_reply = None
            return rep

        def close(self) -> None:
            self.closed = True

    class _MockRtxPool:
        def __init__(
            self, *, slow_s: float = 0.0, events: list[str] | None = None
        ) -> None:
            self.batches_seen: list[list[int]] = []
            self._slow_s = slow_s
            self._events = events

        def render_batch(
            self, requests: list[dict[str, Any]]
        ) -> list[dict[str, np.ndarray]]:
            self.batches_seen.append([int(r["slot_idx"]) for r in requests])
            if self._slow_s > 0:
                time.sleep(self._slow_s)
                if self._events is not None:
                    self._events.append("bg_wave_done")
            out = []
            for req in requests:
                v = int(req["pixel_val"])
                out.append(
                    {
                        "base_0_rgb": np.full((24, 32, 3), v, dtype=np.uint8),
                        "left_wrist_0_rgb": np.full(
                            (24, 32, 3), (v + 7) % 256, dtype=np.uint8
                        ),
                    }
                )
            return out

    class _DeterministicPolicy:
        def __init__(self, *, fail_on_call: int | None = None) -> None:
            self.calls = 0
            self.fail_on_call = fail_on_call

        def predict_batch(
            self,
            obs_list: list[dict[str, Any]],
            case_ids: list[str],
            generations: list[int],
            *,
            eval_seed: int = 0,
        ) -> np.ndarray:
            self.calls += 1
            if self.fail_on_call is not None and self.calls == self.fail_on_call:
                raise RuntimeError("injected policy failure")
            chunks = []
            for obs, cid, gen in zip(obs_list, case_ids, generations, strict=True):
                px = float(obs["raw_images"]["base_0_rgb"][0, 0, 0])
                st = float(obs["state"][0])
                v = (px + st + gen * 3.0 + eval_seed + len(cid)) * 0.01
                chunks.append(np.full((4, 8), v, dtype=np.float32))
            return np.stack(chunks, axis=0)

    # 12 cases across 6 slots: wave_0=[0,1,2] all finish at gen=2 simultaneously
    # (forcing obs_slots==[] while wave_active[0] re-dispatches new cases!).
    cases = [
        {"case_id": f"c_{i:02d}", "suite": "pick_id", "max_steps": 160 - (i // 3) * 16}
        for i in range(12)
    ]
    steps_by_case = {
        "c_00": 2,
        "c_01": 2,
        "c_02": 2,  # All 3 wave_0 initial cases finish simultaneously -> empty obs_slots wave!
        "c_03": 1,
        "c_04": 3,
        "c_05": 2,
        "c_06": 2,
        "c_07": 1,
        "c_08": 3,
        "c_09": 1,
        "c_10": 2,
        "c_11": 2,
    }
    base_model_cfg = {
        "renderer": "isaac_rtx",
        "cams": 2,
        "blackout_external": False,
        "blackout_wrist": False,
        "save_video": False,
        "eval_seed": 7,
    }

    # Run 1-wave
    conns_1 = [_MockEnvConn(s, steps_by_case) for s in range(6)]
    pool_1 = _MockRtxPool()
    pol_1 = _DeterministicPolicy()
    res_1 = eval_mod._run_worker_cases(
        cases=cases,
        policy=pol_1,
        conns=conns_1,
        phys_gpu_id="0",
        model_cfg={**base_model_cfg, "pipeline_waves": 1},
        rtx_pool=pool_1,
        default_render_size=(32, 24),
        video_dir_path=None,
        video_executor=None,
        video_futures=[],
        slot_video_frames={},
    )

    # Run 2-wave
    conns_2 = [_MockEnvConn(s, steps_by_case) for s in range(6)]
    pool_2 = _MockRtxPool()
    pol_2 = _DeterministicPolicy()
    res_2 = eval_mod._run_worker_cases(
        cases=cases,
        policy=pol_2,
        conns=conns_2,
        phys_gpu_id="0",
        model_cfg={**base_model_cfg, "pipeline_waves": 2},
        rtx_pool=pool_2,
        default_render_size=(32, 24),
        video_dir_path=None,
        video_executor=None,
        video_futures=[],
        slot_video_frames={},
    )

    by_id_1 = {r["case_id"]: r for r in res_1}
    by_id_2 = {r["case_id"]: r for r in res_2}
    assert set(by_id_1.keys()) == set(by_id_2.keys()) == {c["case_id"] for c in cases}
    assert by_id_1 == by_id_2

    # Verify contiguous-half wave partitioning: no single render_batch mixes {0,1,2} with {3,4,5}
    for batch_slots in pool_2.batches_seen:
        s_set = set(batch_slots)
        assert s_set.issubset({0, 1, 2}) or s_set.issubset({3, 4, 5}), (
            f"Wave batch mixed halves: {batch_slots}"
        )

    # Exception teardown order: background wave thread must complete BEFORE caller closes pool/conns
    events: list[str] = []
    conns_err = [_MockEnvConn(s, steps_by_case) for s in range(6)]
    pool_err = _MockRtxPool(slow_s=0.15, events=events)
    pol_err = _DeterministicPolicy(fail_on_call=1)
    try:
        with pytest.raises(RuntimeError, match="injected policy failure"):
            eval_mod._run_worker_cases(
                cases=cases,
                policy=pol_err,
                conns=conns_err,
                phys_gpu_id="0",
                model_cfg={**base_model_cfg, "pipeline_waves": 2},
                rtx_pool=pool_err,
                default_render_size=(32, 24),
                video_dir_path=None,
                video_executor=None,
                video_futures=[],
                slot_video_frames={},
            )
    finally:
        events.append("pool_closed")
        events.append("conns_closed")

    # Expect wave_0 finished first, then wave_1 (background) finished BEFORE pool_closed!
    assert events.count("bg_wave_done") == 2
    assert events.index("pool_closed") > len(events) - 3
    assert events[-2:] == ["pool_closed", "conns_closed"]


def test_persistent_gpu_worker_reuses_rtx_pool_across_ckpts_and_skip_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Upgrade 2: persistent worker boots IsaacRtxRendererPool ONCE across 2 ckpts with distinct session_cfg/video_dir."""
    import queue as pyqueue

    import torch

    from evaluations.vla_sim import eval as eval_mod
    from evaluations.vla_sim import policy as policy_mod
    from evaluations.vla_sim.renderers import isaac_rtx_client as client_mod

    rtx_init_calls: list[dict[str, Any]] = []
    rtx_close_calls = 0
    spawn_env_calls = 0
    received_session_cfgs: list[tuple[str, dict[str, Any]]] = []
    videos_written: list[Path] = []
    dynamo_resets = 0

    class _FakePool:
        def __init__(self, **kwargs: Any) -> None:
            rtx_init_calls.append(dict(kwargs))

        def render_batch(
            self, requests: list[dict[str, Any]]
        ) -> list[dict[str, np.ndarray]]:
            return [
                {
                    "base_0_rgb": np.full((24, 32, 3), 42, dtype=np.uint8),
                    "left_wrist_0_rgb": np.full((24, 32, 3), 84, dtype=np.uint8),
                }
                for _ in requests
            ]

        def close(self) -> None:
            nonlocal rtx_close_calls
            rtx_close_calls += 1

    class _FakeEnvConn:
        def __init__(self) -> None:
            self._pending: dict[str, Any] | None = None
            self._case: dict[str, Any] | None = None

        def send(self, msg: dict[str, Any]) -> None:
            cmd = msg.get("cmd")
            if cmd == "start_case":
                self._case = msg["case"]
                received_session_cfgs.append(
                    (str(self._case["case_id"]), dict(msg.get("session_cfg") or {}))
                )
                self._pending = {
                    "status": "obs",
                    "case_id": self._case["case_id"],
                    "gen": 0,
                    "obs": {
                        "state": np.zeros(8, dtype=np.float32),
                        "state_mask": np.ones(8, dtype=bool),
                        "raw_images": {},
                        "render_state": {
                            "frame_state": {
                                "scene_id": f"{self._case['case_id']}__0",
                                "render_size": [32, 24],
                            },
                            "scene_manifest": {
                                "scene_id": f"{self._case['case_id']}__0"
                            },
                        },
                    },
                }
            elif cmd == "step_chunk":
                assert self._case is not None
                self._pending = {
                    "status": "done",
                    "result": {
                        "case_id": self._case["case_id"],
                        "suite": self._case["suite"],
                        "prompt_exact": "Pick",
                        "episode_seed": 1,
                        "eval_seed": 0,
                        "strict_success": True,
                        "failure_mode": "none",
                        "steps": 8,
                        "chunks": 1,
                        "ik_fallback_steps": 0,
                        "wall_s": 0.05,
                        "gpu_id": "0",
                        "tags": {},
                        "verdict_metrics": {},
                        "telemetry": {},
                    },
                }

        def recv(self) -> dict[str, Any]:
            assert self._pending is not None
            rep = self._pending
            self._pending = None
            return rep

        def close(self) -> None:
            pass

    class _DummyChildProc:
        def join(self, timeout: float | None = None) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def terminate(self) -> None:
            pass

    def _fake_spawn_env_children(
        phys_gpu_id: str,
        n_envs: int,
        worker_cfg: dict[str, Any],
        *,
        needs_mujoco_egl: bool,
    ) -> tuple[list[Any], list[Any]]:
        nonlocal spawn_env_calls
        spawn_env_calls += 1
        return [_DummyChildProc() for _ in range(n_envs)], [
            _FakeEnvConn() for _ in range(n_envs)
        ]

    class _FakePolicy:
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            self.model_path = str(model_path)
            if "ckpt1" in self.model_path:
                self.action_representation = "ee_local_delta_pose6d"
                self.action_horizon = 8
                self.action_dim = 10
            else:
                self.action_representation = "absolute"
                self.action_horizon = 4
                self.action_dim = 8
            self.metadata = {
                "path": self.model_path,
                "action_representation": self.action_representation,
            }

        def predict_batch(
            self,
            obs_list: list[Any],
            case_ids: list[str],
            gens: list[int],
            *,
            eval_seed: int = 0,
        ) -> np.ndarray:
            return np.zeros(
                (len(obs_list), self.action_horizon, self.action_dim), dtype=np.float32
            )

    def _fake_write_video(
        frames: list[dict[str, np.ndarray]], out_path: Path, fps: int = 4
    ) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"MP4")
        videos_written.append(out_path)

    cleanup_order: list[str] = []

    def _fake_dynamo_reset() -> None:
        nonlocal dynamo_resets
        dynamo_resets += 1
        cleanup_order.append("dynamo_reset")

    def _fake_empty_cache() -> None:
        cleanup_order.append("empty_cache")

    monkeypatch.setattr(client_mod, "IsaacRtxRendererPool", _FakePool)
    monkeypatch.setattr(eval_mod, "_spawn_env_children", _fake_spawn_env_children)
    monkeypatch.setattr(policy_mod, "VlaSimPolicy", _FakePolicy)
    monkeypatch.setattr(eval_mod, "_write_diagnostic_video", _fake_write_video)
    monkeypatch.setattr(torch._dynamo, "reset", _fake_dynamo_reset)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)

    job_q: pyqueue.Queue[Any] = pyqueue.Queue()
    result_q: pyqueue.Queue[Any] = pyqueue.Queue()
    vid_dir_1 = tmp_path / "ckpt1_videos"
    vid_dir_2 = tmp_path / "ckpt2_videos"
    base_cfg = {
        "renderer": "isaac_rtx",
        "isaac_rtx_cameras": "all",
        "isaac_python": "/tmp/py",
        "isaac_cache_dir": str(tmp_path / "cache"),
        "isaac_workcell_usd": "/tmp/wc.usda",
        "isaac_robot_usd_dir": "/tmp/robots",
        "isaac_render_workers": 2,
        "isaac_slots_per_worker": 0,
        "isaac_aa_mode": "auto",
        "isaac_render_size": (400, 224),
        "envs_per_gpu": 2,
        "exec_chunk": 4,
        "num_steps": 4,
        "attention_backend": "eager",
        "controller": "ik",
        "max_joint_delta_rad": 0.25,
        "cams": 2,
        "blackout_external": False,
        "blackout_wrist": False,
        "eval_seed": 0,
        "save_video": True,
        "pipeline_waves": 1,
        "merge_mode": None,
        "base_ckpt": None,
        "ref_assets_path": None,
        "torch_compile": True,
    }
    cases = [
        {"case_id": "pick_id_000", "suite": "pick_id", "max_steps": 16},
        {"case_id": "pick_id_001", "suite": "pick_id", "max_steps": 16},
    ]
    job_q.put(
        {
            "job_id": "ckpt1",
            "model_cfg": {
                **base_cfg,
                "model_path": str(tmp_path / "ckpt1"),
                "video_dir": str(vid_dir_1),
            },
            "cases": cases,
        }
    )
    job_q.put(
        {
            "job_id": "ckpt2",
            "model_cfg": {
                **base_cfg,
                "model_path": str(tmp_path / "ckpt2"),
                "video_dir": str(vid_dir_2),
            },
            "cases": cases,
        }
    )
    job_q.put(None)

    eval_mod._persistent_gpu_worker_main(job_q, result_q, "0", base_cfg)

    out1 = result_q.get_nowait()
    out2 = result_q.get_nowait()
    assert "error" not in out1 and "error" not in out2
    assert out1["job_id"] == "ckpt1"
    assert out2["job_id"] == "ckpt2"
    assert len(out1["cases"]) == 2 and len(out2["cases"]) == 2

    # Pool & env children initialized ONCE and closed ONCE across both checkpoints
    assert len(rtx_init_calls) == 1
    assert rtx_init_calls[0]["render_size"] == (400, 224)
    assert spawn_env_calls == 1
    assert rtx_close_calls == 1
    # ckpt1 -> ckpt2 has a different model signature (1 reset before ckpt2) + 1 reset on shutdown
    assert dynamo_resets == 2
    assert cleanup_order == [
        "empty_cache",
        "dynamo_reset",
        "empty_cache",
        "empty_cache",
        "dynamo_reset",
        "empty_cache",
    ]
    with pytest.raises(ValueError, match="Duplicate GPU IDs"):
        eval_mod.partition_remote_gpus(["1"], ["0", "00"])
    with pytest.raises(ValueError, match="Non-integer GPU ID"):
        eval_mod.partition_remote_gpus(["1"], ["gpu0"])

    # Distinct session_cfg and distinct video directories per checkpoint
    ckpt1_cfgs = [cfg for _, cfg in received_session_cfgs[:2]]
    ckpt2_cfgs = [cfg for _, cfg in received_session_cfgs[2:]]
    assert all(
        c["action_representation"] == "ee_local_delta_pose6d" for c in ckpt1_cfgs
    )
    assert all(
        c["action_dim"] == 10 and c["video_dir"] == str(vid_dir_1) for c in ckpt1_cfgs
    )
    assert all(c["action_representation"] == "absolute" for c in ckpt2_cfgs)
    assert all(
        c["action_dim"] == 8 and c["video_dir"] == str(vid_dir_2) for c in ckpt2_cfgs
    )

    assert sorted(p.parent for p in videos_written) == sorted(
        [vid_dir_1, vid_dir_1, vid_dir_2, vid_dir_2]
    )

    # --skip-existing skips booting persistent pool completely when all specs already exist
    out_dir = tmp_path / "skip_all_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("m1", "m2"):
        (out_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "overall": {"strict_success_rate": 0.5},
                    "per_suite": {"pick_id": {"strict_success_rate": 0.5}},
                    "wall_seconds": 1.0,
                }
            ),
            encoding="utf-8",
        )
    panel_file = tmp_path / "panel_skip.json"
    panel_file.write_text(
        json.dumps({"panel_version": "v1", "cases": cases}), encoding="utf-8"
    )

    booted = False

    def _forbid_persistent(**kwargs: Any) -> Any:
        nonlocal booted
        booted = True
        raise AssertionError(
            "Persistent pool should not boot when all specs are skipped"
        )

    monkeypatch.setattr(eval_mod, "evaluate_models_persistent", _forbid_persistent)
    parser = eval_mod.build_parser()
    skip_args = parser.parse_args(
        [
            "run",
            "--ckpts",
            f"m1={tmp_path / 'ckpt1'}",
            f"m2={tmp_path / 'ckpt2'}",
            "--panel",
            str(panel_file),
            "--output-dir",
            str(out_dir),
            "--renderer",
            "isaac_rtx",
            "--skip-existing",
        ]
    )
    rc = eval_mod._cmd_run(skip_args)
    assert rc == 0
    assert booted is False
    summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
    assert set(summary["models"].keys()) == {"m1", "m2"}


def test_remote_ssh_tunnel_flags_driver_lib_and_preserves_synced_mesh_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSH-tunneled cross-cluster remote mode forwards ports, loads driver_lib, and preserves synced meshes."""
    from evaluations.vla_sim import eval as eval_mod
    from evaluations.vla_sim.renderers import isaac_rtx_client as client_mod

    parser = eval_mod.build_parser()
    parsed = parser.parse_args(
        [
            "run",
            "--model",
            str(tmp_path / "m"),
            "--panel",
            str(tmp_path / "p.json"),
            "--renderer",
            "isaac_rtx",
            "--isaac-remote-ssh",
            "root@example.com",
            "--isaac-remote-ssh-port",
            "43738",
            "--isaac-remote-host",
            "127.0.0.1",
            "--isaac-remote-gpus",
            "0",
            "--isaac-remote-ssh-tunnel",
        ]
    )
    assert parsed.isaac_remote_ssh_tunnel is True

    script = client_mod._build_remote_launch_script(
        cache_dir=tmp_path / "cache",
        worker_dir=tmp_path / "cache" / "remote_gpu0" / "w0",
        isaac_python=tmp_path / "python.sh",
        server_script=tmp_path / "server.py",
        remote_host="127.0.0.1",
        port=29200,
        rgpu="0",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_size=(624, 352),
        slots_per_worker=4,
        aa_mode="fxaa",
    )
    assert 'if [ -d "$CACHE_ROOT/driver_lib" ]; then' in script
    assert 'DEPS="$CACHE_ROOT/driver_lib${DEPS:+:$DEPS}"' in script

    asset_cache_dir = tmp_path / "cache" / "asset_cache"
    asset_cache_dir.mkdir(parents=True, exist_ok=True)
    synced_mesh = asset_cache_dir / "mesh_deadbeef01234567.npz"
    synced_mesh.write_bytes(b"npz-stub")

    captured_cmds: list[list[str]] = []

    class _DummyProc:
        stdin = None

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None:
            return None

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _DummyProc:
        captured_cmds.append(list(cmd))
        return _DummyProc()

    monkeypatch.setattr(client_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        client_mod.IsaacRtxRendererPool,
        "_wait_for_workers_ready",
        lambda self: None,
    )

    pool = client_mod.IsaacRtxRendererPool(
        phys_gpu_id="2",
        isaac_python=tmp_path / "python.sh",
        cache_dir=tmp_path / "cache",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_size=(624, 352),
        render_workers=1,
        envs_per_gpu=4,
        aa_mode="fxaa",
        remote_ssh="root@example.com",
        remote_ssh_port=43738,
        remote_host="127.0.0.1",
        remote_gpus=("0",),
        remote_port_base=29200,
        remote_ssh_tunnel=True,
        asset_cache_dir=asset_cache_dir,
    )
    try:
        assert pool._asset_probe_path == synced_mesh
        assert pool._asset_probe_ephemeral is False
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert "-L" in cmd
        assert "127.0.0.1:29200:127.0.0.1:29200" in cmd
        assert "ExitOnForwardFailure=yes" in cmd
        assert "Compression=no" in cmd
    finally:
        pool.close()

    # Non-ephemeral synced mesh must NEVER be unlinked by close().
    assert synced_mesh.is_file()


# ---------------------------------------------------------------------------
# 7. Infrastructure Correctness & Speedup Regressions
# ---------------------------------------------------------------------------


def test_iter_visual_geom_ids_preserves_non_worldbody_receptacle_walls():
    """_SKIP_NAME_TOKENS only filters worldbody (bid==0), never dynamic box/bowl walls."""
    from evaluations.vla_sim.renderers.isaac_rtx_protocol import _iter_visual_geom_ids

    class _FakeMj:
        class mjtGeom:
            mjGEOM_PLANE = 0
            mjGEOM_SPHERE = 2
            mjGEOM_CAPSULE = 3
            mjGEOM_CYLINDER = 5
            mjGEOM_BOX = 6
            mjGEOM_MESH = 7

    # (gid, group, bodyid, body_name, geom_name, gtype)
    specs = [
        (0, 0, 0, "world", "table", _FakeMj.mjtGeom.mjGEOM_BOX),
        (1, 0, 0, "world", "workcell_wall_back", _FakeMj.mjtGeom.mjGEOM_BOX),
        (2, 0, 0, "world", "room_floor", _FakeMj.mjtGeom.mjGEOM_BOX),
        (3, 0, 0, "world", "support_pad", _FakeMj.mjtGeom.mjGEOM_BOX),
        (4, 0, 1, "robot_0/link1", "arm_vis", _FakeMj.mjtGeom.mjGEOM_MESH),
        (5, 0, 2, "receptacle_0", "tray_wall_px", _FakeMj.mjtGeom.mjGEOM_BOX),
        (6, 0, 2, "receptacle_0", "tray_wall_nx", _FakeMj.mjtGeom.mjGEOM_BOX),
        (7, 0, 3, "bowl_0", "bowl_wall_0", _FakeMj.mjtGeom.mjGEOM_CYLINDER),
        (8, 0, 4, "item_0", "red_cube", _FakeMj.mjtGeom.mjGEOM_BOX),
    ]

    class _FakeModel:
        def __init__(self) -> None:
            self.ngeom = len(specs)
            self.geom_group = [s[1] for s in specs]
            self.geom_bodyid = [s[2] for s in specs]
            self.geom_type = [s[5] for s in specs]
            self._bodies = {s[2]: SimpleNamespace(name=s[3]) for s in specs}
            self._geoms = {s[0]: SimpleNamespace(name=s[4]) for s in specs}

        def body(self, bid: int) -> Any:
            return self._bodies[bid]

        def geom(self, gid: int) -> Any:
            return self._geoms[gid]

    kept = _iter_visual_geom_ids(_FakeModel(), _FakeMj)
    # Skips worldbody table(0), workcell_wall_back(1), room_floor(2), and robot(4).
    # Keeps worldbody support_pad(3) and ALL non-worldbody receptacle/bowl walls(5,6,7) + item(8).
    assert kept == [3, 5, 6, 7, 8]


def test_local_watchdog_ssh_tunnel_bind_and_wave_aligned_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify local --exit-on-stdin-eof + PIPE, non-loopback tunnel 127.0.0.1 bind, and 2-wave mapping."""
    import subprocess

    from evaluations.vla_sim.renderers import isaac_rtx_client as client_mod

    captured_local: list[tuple[list[str], dict[str, Any]]] = []

    class _DummyProc:
        def __init__(self) -> None:
            self.stdin_closed = False
            self.stdin = SimpleNamespace(close=self._close_stdin)

        def _close_stdin(self) -> None:
            self.stdin_closed = True

        def poll(self) -> int | None:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    procs: list[_DummyProc] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _DummyProc:
        p = _DummyProc()
        procs.append(p)
        captured_local.append((list(cmd), dict(kwargs)))
        return p

    monkeypatch.setattr(client_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        client_mod.IsaacRtxRendererPool, "_wait_for_workers_ready", lambda self: None
    )

    # 1. Local pool spawns with --exit-on-stdin-eof and stdin=PIPE, and maps 2 waves onto disjoint worker halves.
    pool = client_mod.IsaacRtxRendererPool(
        phys_gpu_id="0",
        isaac_python=tmp_path / "py",
        cache_dir=tmp_path / "cache",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_workers=4,
        envs_per_gpu=8,
        pipeline_waves=2,
    )
    try:
        assert len(captured_local) == 4
        for cmd, kw in captured_local:
            assert "--exit-on-stdin-eof" in cmd
            assert kw["stdin"] is subprocess.PIPE
        # Wave 0 slots [0..3] -> workers [0, 1]; Wave 1 slots [4..7] -> workers [2, 3]
        assert [pool._map_slot(s) for s in range(4)] == [(0, 0), (1, 0), (0, 1), (1, 1)]
        assert [pool._map_slot(s) for s in range(4, 8)] == [
            (2, 0),
            (3, 0),
            (2, 1),
            (3, 1),
        ]
    finally:
        pool.close()
    assert all(p.stdin_closed for p in procs)

    # 2. SSH tunnel with non-loopback remote_host binds local 127.0.0.1 and connects to 127.0.0.1
    captured_local.clear()
    rpool = client_mod.IsaacRtxRendererPool(
        phys_gpu_id="0",
        isaac_python=tmp_path / "py",
        cache_dir=tmp_path / "rcache",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_workers=1,
        envs_per_gpu=4,
        remote_ssh="u@host",
        remote_host="10.20.30.40",
        remote_gpus=("0",),
        remote_port_base=29200,
        remote_ssh_tunnel=True,
    )
    try:
        cmd, _ = captured_local[0]
        assert "127.0.0.1:29200:10.20.30.40:29200" in cmd
        assert rpool._workers[0].tcp_host == "127.0.0.1"
    finally:
        rpool.close()

    # 3. Remote 2-GPU pool with workers_per_gpu=1 does NOT idle 50% of GPUs in 2-wave mode.
    rpool2 = client_mod.IsaacRtxRendererPool(
        phys_gpu_id="0",
        isaac_python=tmp_path / "py",
        cache_dir=tmp_path / "rcache2",
        workcell_usd=tmp_path / "wc.usda",
        robot_usd_dir=tmp_path / "robots",
        render_workers=1,
        envs_per_gpu=8,
        pipeline_waves=2,
        remote_ssh="u@host",
        remote_host="10.20.30.40",
        remote_gpus=("0", "1"),
        remote_port_base=29300,
    )
    try:
        # Both Wave 0 [0..3] and Wave 1 [4..7] span workers 0 AND 1 (both remote GPUs).
        assert {rpool2._map_slot(s)[0] for s in range(4)} == {0, 1}
        assert {rpool2._map_slot(s)[0] for s in range(4, 8)} == {0, 1}
    finally:
        rpool2.close()


def test_server_missing_mesh_and_texture_fail_loudly_and_empty_wave_short_circuits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Missing mesh/texture raises FileNotFoundError; empty-camera wave skips world.step/render."""
    import types

    from evaluations.vla_sim.renderers import isaac_rtx_server as srv

    # 1. Missing texture raises FileNotFoundError inside _create_pbr_material
    fake_pxr = types.ModuleType("pxr")

    class _DummyAttr:
        def Set(self, *a: Any, **kw: Any) -> None:
            pass

        def ConnectToSource(self, *a: Any, **kw: Any) -> None:
            pass

    class _DummyShader:
        def CreateIdAttr(self, *a: Any) -> None:
            pass

        def CreateInput(self, *a: Any) -> _DummyAttr:
            return _DummyAttr()

        def CreateOutput(self, *a: Any) -> _DummyAttr:
            return _DummyAttr()

        def ConnectableAPI(self) -> Any:
            return self

    class _DummyMat:
        def CreateSurfaceOutput(self) -> _DummyAttr:
            return _DummyAttr()

    fake_pxr.Gf = SimpleNamespace(Vec3f=lambda *a: a)
    fake_pxr.Sdf = SimpleNamespace(
        ValueTypeNames=SimpleNamespace(
            Float="f", Token="t", Asset="a", Float2="f2", Float3="f3", Color3f="c3"
        ),
        AssetPath=lambda p: p,
    )
    fake_pxr.UsdShade = SimpleNamespace(
        Material=SimpleNamespace(Define=lambda *a: _DummyMat()),
        Shader=SimpleNamespace(Define=lambda *a: _DummyShader()),
        MaterialBindingAPI=SimpleNamespace(
            Apply=lambda p: SimpleNamespace(Bind=lambda *a, **kw: None)
        ),
        Tokens=SimpleNamespace(strongerThanDescendants="s"),
    )
    fake_pxr.UsdGeom = SimpleNamespace()
    fake_pxr.Vt = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pxr", fake_pxr)

    with pytest.raises(FileNotFoundError, match="Texture file not found"):
        srv._create_pbr_material(
            stage=None,
            mat_path="/World/M",
            rgba=[1.0, 1.0, 1.0, 1.0],
            texture_path=str(tmp_path / "does_not_exist.png"),
        )

    # 2. Missing mesh NPZ raises FileNotFoundError in _rebuild_slot_scene
    renderer = srv.MultiSlotIsaacRtxRenderer.__new__(srv.MultiSlotIsaacRtxRenderer)
    renderer.stage = SimpleNamespace(
        GetPrimAtPath=lambda p: SimpleNamespace(IsValid=lambda: False),
        DefinePrim=lambda p, t: SimpleNamespace(),
        RemovePrim=lambda p: None,
    )
    renderer.slots_per_worker = 1
    renderer.render_size = (32, 24)
    renderer.aa_mode = "fxaa"
    renderer._manifest_cache = srv.OrderedDict()
    renderer._mesh_cache = srv.OrderedDict()

    step_calls = 0
    render_calls = 0

    class _StubWorld:
        def step(self, render: bool = False) -> None:
            nonlocal step_calls
            step_calls += 1

        def render(self) -> None:
            nonlocal render_calls
            render_calls += 1

    renderer.world = _StubWorld()
    slot = srv._WorkcellSlot(
        slot_idx=0, slot_root="/World/Slot_0", x_offset=0.0, robot=None
    )
    renderer.slots = [slot]
    assert slot.cameras == {}  # Lazy camera creation: starts empty

    with pytest.raises(FileNotFoundError, match="Mesh asset NPZ not found"):
        renderer._rebuild_slot_scene(
            slot,
            {
                "scene_id": "s0",
                "desk_dz": 0.0,
                "geoms": [
                    {
                        "gid": 1,
                        "geom_type": "mesh",
                        "size": [1.0, 1.0, 1.0],
                        "rgba": [1.0, 1.0, 1.0, 1.0],
                        "mesh_npz_path": str(tmp_path / "missing.npz"),
                    }
                ],
            },
        )

    # 3. Empty-camera wave applies manifest (sets slot.scene_id) and skips world.step & world.render
    out = renderer.render_batch(
        [
            {
                "local_slot": 0,
                "scene_id": "empty_cam_scene",
                "scene_manifest": {
                    "scene_id": "empty_cam_scene",
                    "desk_dz": 0.0,
                    "geoms": [],
                },
                "arm_qpos": [0.0] * 7,
                "gripper_driver_rad": 0.0,
                "geom_poses": [],
                "cameras": {},
            }
        ]
    )
    assert out == [{}]
    assert slot.scene_id == "empty_cam_scene"
    assert step_calls == 0
    assert render_calls == 0


def test_collect_worker_outputs_fails_fast_on_worker_error():
    """_collect_worker_outputs raises immediately on error without waiting for sibling GPUs."""
    import queue as pyqueue

    from evaluations.vla_sim import eval as eval_mod

    q: pyqueue.Queue[Any] = pyqueue.Queue()
    q.put({"gpu_id": "0", "error": "RuntimeError: boom"})

    class _AliveProc:
        exitcode = None

        def is_alive(self) -> bool:
            return True

    with pytest.raises(RuntimeError, match="GPU 0 worker error: RuntimeError: boom"):
        eval_mod._collect_worker_outputs(q, [("0", _AliveProc()), ("1", _AliveProc())])


def test_persistent_worker_skips_dynamo_reset_for_identical_consecutive_ckpts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Consecutive checkpoints with identical signature skip torch._dynamo.reset() between jobs."""
    import queue as pyqueue

    import torch

    from evaluations.vla_sim import eval as eval_mod
    from evaluations.vla_sim import policy as policy_mod

    dynamo_resets = 0

    def _fake_reset() -> None:
        nonlocal dynamo_resets
        dynamo_resets += 1

    class _SamePolicy:
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            self.action_representation = "ee_local_delta_pose6d"
            self.action_horizon = 8
            self.action_dim = 10
            self.metadata = {"path": str(model_path)}

    monkeypatch.setattr(policy_mod, "VlaSimPolicy", _SamePolicy)
    monkeypatch.setattr(eval_mod, "_spawn_env_children", lambda *a, **kw: ([], []))
    monkeypatch.setattr(torch._dynamo, "reset", _fake_reset)

    job_q: pyqueue.Queue[Any] = pyqueue.Queue()
    result_q: pyqueue.Queue[Any] = pyqueue.Queue()
    base_cfg = {
        "renderer": "mujoco",
        "envs_per_gpu": 1,
        "exec_chunk": 4,
        "num_steps": 4,
        "attention_backend": "eager",
        "controller": "ik",
        "max_joint_delta_rad": 0.25,
        "cams": 2,
        "blackout_external": False,
        "blackout_wrist": False,
        "eval_seed": 0,
        "save_video": False,
        "merge_mode": None,
        "base_ckpt": None,
        "ref_assets_path": None,
        "torch_compile": True,
    }
    for name in ("ckpt_a", "ckpt_b", "ckpt_c"):
        job_q.put(
            {
                "job_id": name,
                "model_cfg": {**base_cfg, "model_path": str(tmp_path / name)},
                "cases": [],
            }
        )
    job_q.put(None)
    eval_mod._persistent_gpu_worker_main(job_q, result_q, "0", base_cfg)
    outs = [result_q.get_nowait() for _ in range(3)]
    assert [o["job_id"] for o in outs] == ["ckpt_a", "ckpt_b", "ckpt_c"]
    # 0 resets between ckpt_a -> ckpt_b -> ckpt_c; only 1 reset on final worker shutdown
    assert dynamo_resets == 1
