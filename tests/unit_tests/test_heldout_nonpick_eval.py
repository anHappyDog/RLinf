# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Fast pure unit tests for ``heldout_nonpick_eval.py``."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from evaluations.cross_sim import eval_three_module_closed_loop as e3m
from evaluations.cross_sim import heldout_nonpick_eval as hne
from evaluations.cross_sim import libero_env, maniskill_env
from rlinf.models.embodiment.rope3d_vla import (
    PRIMITIVE_NAME_TO_ID,
    RoPE3DActionDiT,
    RoPE3DVlaConfig,
)


def _write_tiny_anchor_ckpt(
    tmp_path: Path, *, points_per_role: int = 1, use_dense_mask: bool = False
) -> Path:
    ckpt_dir = tmp_path / f"tiny_ckpt_{points_per_role}_{int(use_dense_mask)}"
    sd_dir = ckpt_dir / "model_state_dict"
    sd_dir.mkdir(parents=True)
    cfg = RoPE3DVlaConfig(
        dim=32,
        depth=1,
        heads=2,
        text_dim=32,
        action_horizon=8,
        action_dim=10,
        conditioning_mode="anchor_point",
        num_anchors=2,
        points_per_role=points_per_role,
        use_dense_mask=use_dense_mask,
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(cfg.__dict__, indent=2), encoding="utf-8"
    )
    model = RoPE3DActionDiT(cfg).eval()
    torch.save(model.state_dict(), sd_dir / "full_weights.pt")
    return ckpt_dir


def _dummy_frame(
    *,
    h: int = 32,
    w: int = 32,
    target_mask: np.ndarray | None = None,
    dest_mask: np.ndarray | None = None,
) -> e3m.MultiModalFrame:
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), 0.8, dtype=np.float64)
    tm = np.zeros((h, w), dtype=bool) if target_mask is None else target_mask
    dm = np.zeros((h, w), dtype=bool) if dest_mask is None else dest_mask
    rm = np.zeros((h, w), dtype=bool)
    return e3m.MultiModalFrame(
        rgb=rgb,
        depth_m=depth,
        target_mask=tm,
        dest_mask=dm,
        robot_mask=rm,
        intrinsics=(32.0, 32.0, w * 0.5, h * 0.5),
        cam2base_cv=np.eye(4, dtype=np.float64),
    )


def test_parse_args_and_task_ids(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    args = hne.parse_args(["--suite", "libero_goal", "--out-json", str(out)])
    assert args.suite == "libero_goal"
    assert args.env == "libero"
    assert args.camera_view == "d18_aligned"
    assert args.inits_per_task == 5
    assert args.limit is None
    assert hne.parse_task_ids(args.task_ids) == [0, 1, 2, 4, 5, 6, 8, 9]

    args_override = hne.parse_args(
        [
            "--suite",
            "ms3_push_cube",
            "--camera-view",
            "native",
            "--baseline-mode",
            "vlm_point_scripted",
            "--task-ids",
            "0, 5, 5, 8",
            "--out-json",
            str(out),
        ]
    )
    assert args_override.env == "maniskill3"
    assert args_override.camera_view == "native"
    assert hne.parse_task_ids(args_override.task_ids) == [0, 5, 8]

    with pytest.raises(ValueError, match="at least one task ID"):
        hne.parse_task_ids(" , ")

    with pytest.raises(ValueError, match="--ckpt is required"):
        hne.build_agent(args)


def test_build_maniskill_sensor_configs() -> None:
    native = hne.build_maniskill_sensor_configs("native")
    assert native["base_camera"] == {"width": 640, "height": 360}
    assert "pose" not in native["base_camera"]
    assert "fov" not in native["base_camera"]

    aligned = hne.build_maniskill_sensor_configs("d18_aligned")
    assert aligned["base_camera"]["width"] == 640
    assert aligned["base_camera"]["height"] == 360
    assert aligned["base_camera"]["fov"] == pytest.approx(
        maniskill_env.D18_ALIGNED_CAM_FOVY_RAD
    )
    eye = np.asarray(aligned["base_camera"]["pose"].p, dtype=np.float64).reshape(3)
    assert np.allclose(eye, maniskill_env.D18_ALIGNED_CAM_EYE, atol=1e-5)

    with pytest.raises(ValueError, match="Unsupported ManiSkill camera_view"):
        hne.build_maniskill_sensor_configs("invalid_view")


def test_classify_libero_goal_primitive() -> None:
    assert (
        hne.classify_libero_goal_primitive(
            "open_the_middle_drawer_of_the_cabinet",
            [["open", "wooden_cabinet_1_middle_region"]],
            "open the middle drawer of the cabinet",
        )
        == "open"
    )
    assert (
        hne.classify_libero_goal_primitive(
            "push_the_plate_to_the_front_of_the_stove",
            [["on", "plate_1", "main_table_stove_front_region"]],
            "push the plate to the front of the stove",
        )
        == "push"
    )
    for name in (
        "put_the_bowl_on_the_stove",
        "put_the_wine_bottle_on_top_of_the_cabinet",
        "put_the_bowl_on_top_of_the_cabinet",
        "put_the_cream_cheese_in_the_bowl",
        "put_the_bowl_on_the_plate",
        "put_the_wine_bottle_on_the_rack",
    ):
        assert (
            hne.classify_libero_goal_primitive(
                name, [["on", "obj_a", "dest_b"]], name.replace("_", " ")
            )
            == "place"
        )


def test_resolve_libero_drawer_handle_geoms_preferred_and_fallback() -> None:
    def _make_sim(
        geom_map: dict[str, int],
        body_ids: list[int],
        groups: list[int],
        rbounds: list[float],
    ) -> Any:
        model = types.SimpleNamespace(
            ngeom=len(body_ids),
            geom_bodyid=np.array(body_ids, dtype=np.int32),
            geom_group=np.array(groups, dtype=np.int32),
            geom_rbound=np.array(rbounds, dtype=np.float64),
            body_name2id=lambda name: (
                7 if name == "wooden_cabinet_1_cabinet_middle" else -1
            ),
            geom_name2id=lambda name: (
                geom_map[name]
                if name in geom_map
                else (_ for _ in ()).throw(ValueError(name))
            ),
        )
        return types.SimpleNamespace(model=model)

    sim_ok = _make_sim(
        {"wooden_cabinet_1_g28": 2}, [7, 7, 7], [1, 0, 1], [0.20, 0.03, 0.05]
    )
    assert hne.resolve_libero_drawer_handle_geoms(sim_ok) == {2}

    sim_fb = _make_sim({}, [7, 7, 7, 9], [1, 0, 1, 1], [0.20, 0.01, 0.05, 0.02])
    assert hne.resolve_libero_drawer_handle_geoms(sim_fb) == {2}

    sim_wrong = _make_sim(
        {"wooden_cabinet_1_g28": 3},
        [7, 7, 7, 9],
        [1, 0, 1, 1],
        [0.20, 0.01, 0.06, 0.02],
    )
    assert hne.resolve_libero_drawer_handle_geoms(sim_wrong) == {2}

    sim_empty = _make_sim({}, [3, 4], [1, 1], [0.1, 0.2])
    with pytest.raises(RuntimeError, match="Resolved 0 geoms"):
        hne.resolve_libero_drawer_handle_geoms(sim_empty)


def test_resolve_libero_goal_anchors_object_and_site_dest() -> None:
    base_pos = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    base_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    site_state = types.SimpleNamespace(
        get_geom_state=lambda: {"pos": np.array([1.2, 2.3, 0.9], dtype=np.float64)}
    )
    inner_site = types.SimpleNamespace(
        parsed_problem={
            "goal_state": [["on", "plate_1", "main_table_stove_front_region"]]
        },
        objects_dict={"plate_1": object()},
        object_states_dict={"main_table_stove_front_region": site_state},
        sim=None,
    )
    env_site = types.SimpleNamespace(env=inner_site)
    with mock.patch.object(
        libero_env,
        "_resolve_object_geom_ids",
        side_effect=lambda _e, n: {11} if n == "plate_1" else {22},
    ):
        tg, dg, dest_base = hne.resolve_libero_goal_anchors(
            env_site, "push", base_pos, base_rot
        )
    assert tg == {11}
    assert dg is None
    assert dest_base is not None
    assert np.allclose(
        dest_base, np.array([0.3, -0.2, 0.4], dtype=np.float64), atol=1e-6
    )

    inner_obj = types.SimpleNamespace(
        parsed_problem={"goal_state": [["on", "cream_cheese_1", "akita_black_bowl_1"]]},
        objects_dict={"cream_cheese_1": object(), "akita_black_bowl_1": object()},
        object_states_dict={},
        sim=None,
    )
    env_obj = types.SimpleNamespace(env=inner_obj)
    with mock.patch.object(
        libero_env,
        "_resolve_object_geom_ids",
        side_effect=lambda _e, n: {10} if n == "cream_cheese_1" else {20},
    ):
        tg2, dg2, dest_base2 = hne.resolve_libero_goal_anchors(
            env_obj, "place", base_pos, base_rot
        )
    assert tg2 == {10}
    assert dg2 == {20}
    assert dest_base2 is None

    inner_bad = types.SimpleNamespace(
        parsed_problem={"goal_state": [["on", "plate_1", "missing_region"]]},
        objects_dict={"plate_1": object()},
        object_states_dict={},
        sim=None,
    )
    with mock.patch.object(libero_env, "_resolve_object_geom_ids", return_value={11}):
        with pytest.raises(RuntimeError, match="Unresolved LIBERO-Goal destination"):
            hne.resolve_libero_goal_anchors(
                types.SimpleNamespace(env=inner_bad), "place", base_pos, base_rot
            )


def test_heldout_rope3d_agent_primitive_and_site_anchor_injection(
    tmp_path: Path,
) -> None:
    ckpt = _write_tiny_anchor_ckpt(tmp_path, points_per_role=2)
    out = tmp_path / "out.json"
    args = hne.parse_args(
        [
            "--suite",
            "libero_goal",
            "--ckpt",
            str(ckpt),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(out),
        ]
    )
    agent = hne.build_agent(args)
    assert isinstance(agent, hne.HeldOutRoPE3DAgent)

    for prim in ("open", "push", "place", "stack"):
        agent.set_episode_context(prim)
        assert agent._infer_primitive_id("ignored") == PRIMITIVE_NAME_TO_ID[prim]

    tm = np.zeros((32, 32), dtype=bool)
    tm[14:18, 14:18] = True
    ext_f = _dummy_frame(target_mask=tm)
    wri_f = _dummy_frame(target_mask=tm)
    depths = [wri_f.depth_m.astype(np.float32), ext_f.depth_m.astype(np.float32)]
    site_pt = np.array([0.45, -0.12, 0.28], dtype=np.float32)

    agent.set_episode_context("push", dest_pos_base=site_pt)
    anc_pos, anc_val, _, _, _ = agent._resolve_episode_anchors(
        ext_f, wri_f, depths, "Push the plate.", True, np.random.default_rng(0)
    )
    assert bool(anc_val[:2].all()) and bool(anc_val[2:4].all())
    assert np.allclose(anc_pos[2:4].numpy(), np.repeat(site_pt[None, :], 2, axis=0))

    agent.set_episode_context("open", dest_pos_base=site_pt)
    _, anc_val_open, _, _, _ = agent._resolve_episode_anchors(
        ext_f, wri_f, depths, "Open the drawer.", False, np.random.default_rng(0)
    )
    assert bool(anc_val_open[:2].all()) and not bool(anc_val_open[2:4].any())

    args_vlm = hne.parse_args(
        [
            "--suite",
            "libero_goal",
            "--ckpt",
            str(ckpt),
            "--anchor-source",
            "vllm_point",
            "--vlm-url",
            "http://127.0.0.1:9999",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(out),
        ]
    )
    vlm_agent = hne.build_agent(args_vlm)
    assert isinstance(vlm_agent, hne.HeldOutRoPE3DAgent)
    vlm_agent.set_episode_context("place", dest_pos_base=site_pt)
    with mock.patch(
        "evaluations.cross_sim.vlm_point_query.query_native_point_vllm",
        side_effect=[((500.0, 500.0), 1.0, None, ""), (None, 1.0, "miss", "")],
    ):
        _, anc_val_vlm, _, _, vlm_errs = vlm_agent._resolve_episode_anchors(
            ext_f, wri_f, depths, "Put the bowl.", True, np.random.default_rng(0)
        )
    assert bool(anc_val_vlm[:2].all()) and not bool(anc_val_vlm[2:4].any())
    assert vlm_errs

    # t0_static_mask mode injects site dest into t0_pools[1] only when need_dest=True.
    dense_ckpt = _write_tiny_anchor_ckpt(
        tmp_path, points_per_role=1, use_dense_mask=True
    )
    args_dense = hne.parse_args(
        [
            "--suite",
            "libero_goal",
            "--ckpt",
            str(dense_ckpt),
            "--anchor-source",
            "t0_static_mask",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(out),
        ]
    )
    dense_agent = hne.build_agent(args_dense)
    assert isinstance(dense_agent, hne.HeldOutRoPE3DAgent)
    dense_agent.set_episode_context("push", dest_pos_base=site_pt)
    _, _, pools_push, _, _ = dense_agent._resolve_episode_anchors(
        ext_f, wri_f, depths, "Push the plate.", True, np.random.default_rng(0)
    )
    assert pools_push[0] is not None and pools_push[1] is not None
    assert np.allclose(pools_push[1].numpy(), site_pt[None, :])

    dense_agent.set_episode_context("open", dest_pos_base=site_pt)
    _, _, pools_open, _, _ = dense_agent._resolve_episode_anchors(
        ext_f, wri_f, depths, "Open the drawer.", False, np.random.default_rng(0)
    )
    assert pools_open[0] is not None and pools_open[1] is None


def test_run_ms3_episodes_reuses_single_env(tmp_path: Path) -> None:
    import gymnasium as gym

    reset_seeds: list[int] = []
    close_calls = 0

    class _FakeActor:
        def __init__(self, sid: int) -> None:
            self.per_scene_id = torch.tensor([sid])

    class _FakeAgent:
        def __init__(self) -> None:
            self.reset_count = 0
            self.robot = types.SimpleNamespace(links=[_FakeActor(1)])

        def reset(self, _q: torch.Tensor) -> None:
            self.reset_count += 1

    class _FakeUnwrapped:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.agent = _FakeAgent()
            self.cubeA = _FakeActor(10)
            self.cubeB = _FakeActor(20)

        def evaluate(self) -> dict[str, torch.Tensor]:
            return {"success": torch.tensor([True])}

    class _FakeEnv:
        def __init__(self) -> None:
            self.unwrapped = _FakeUnwrapped()

        def reset(self, *, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
            reset_seeds.append(seed)
            return {}, {}

        def step(self, _act: np.ndarray):
            return {}, 0.0, False, False, {}

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    fake_env = _FakeEnv()
    dummy_agent = mock.MagicMock()
    args = hne.parse_args(
        [
            "--suite",
            "ms3_stack_cube",
            "--camera-view",
            "native",
            "--seed",
            "42",
            "--out-json",
            str(tmp_path / "ms3.json"),
        ]
    )

    def _fake_rollout(_ag, _pr, _ms, _gw, _cap, _ee, _gw_fn, exec_fn, _sd):
        raw = np.zeros((8, 10), dtype=np.float32)
        raw[:, 3] = 1.0
        raw[:, 7] = 1.0
        exec_fn(raw, 4)
        return {k: [1.0] for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")}

    ms_state = (
        np.zeros(3),
        np.eye(3),
        np.zeros(7),
        0.08,
        np.zeros(3),
        np.eye(3),
    )
    with (
        mock.patch.object(gym, "make", return_value=fake_env) as m_make,
        mock.patch.object(maniskill_env, "_ensure_robot_registered"),
        mock.patch.object(maniskill_env, "_assert_ms_controller_contract") as m_ctrl,
        mock.patch.object(maniskill_env, "settle_maniskill_env", return_value={}),
        mock.patch.object(
            maniskill_env, "_wrist_rotate_180_for_env", return_value=False
        ),
        mock.patch.object(maniskill_env, "_get_ms_state", return_value=ms_state),
        mock.patch.object(
            maniskill_env, "_world_pose_to_ms_action", return_value=np.zeros(7)
        ),
        mock.patch.object(hne.ev, "_rollout_loop", side_effect=_fake_rollout),
    ):
        eps = hne._run_ms3_episodes(dummy_agent, "ms3_stack_cube", 3, args)

    assert len(eps) == 3
    assert all(ep["success"] for ep in eps)
    assert m_make.call_count == 1
    assert m_ctrl.call_count == 1
    assert reset_seeds == [42, 43, 44]
    assert fake_env.unwrapped.agent.reset_count == 3
    assert close_calls == 1


def test_heldout_scripted_agent_routing_and_site_dest(tmp_path: Path) -> None:
    args = hne.parse_args(
        [
            "--suite",
            "libero_goal",
            "--baseline-mode",
            "vlm_point_scripted",
            "--device",
            "cpu",
            "--out-json",
            str(tmp_path / "scripted.json"),
        ]
    )
    agent = hne.build_agent(args)
    assert isinstance(agent, hne.HeldOutScriptedAgent)
    site_pt = np.array([0.4, 0.1, 0.05], dtype=np.float64)
    agent.set_episode_context("push", dest_pos_base=site_pt)
    assert agent.args.env == "heldout"
    assert agent.args.task_suite == "push"
    tm = np.zeros((32, 32), dtype=bool)
    tm[14:18, 14:18] = True
    ext_f = _dummy_frame(target_mask=tm)
    wri_f = _dummy_frame(target_mask=tm)
    depths = [wri_f.depth_m.astype(np.float32), ext_f.depth_m.astype(np.float32)]
    a0, a1, _ = agent._resolve_t0_anchors(
        ext_f, wri_f, depths, "Push the plate.", True, np.random.default_rng(0)
    )
    assert a0 is not None and a1 is not None
    assert np.allclose(a1, site_pt)


def test_summarize_report_breakdowns(tmp_path: Path) -> None:
    args = hne.parse_args(
        ["--suite", "libero_goal", "--out-json", str(tmp_path / "sum.json")]
    )
    lat = {
        k: {"mean_ms": 10.0, "p50_ms": 10.0, "p95_ms": 12.0}
        for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
    }
    episodes = [
        {
            "case_id": "t00_i00",
            "suite": "libero_goal",
            "task_id": 0,
            "task_name": "open_the_middle_drawer_of_the_cabinet",
            "primitive": "open",
            "prompt": "open.",
            "success": True,
            "failure_bucket": "success",
            "steps": 50,
            "wall_s": 1.0,
            "error": None,
            "latency": lat,
        },
        {
            "case_id": "t05_i00",
            "suite": "libero_goal",
            "task_id": 5,
            "task_name": "push_the_plate_to_the_front_of_the_stove",
            "primitive": "push",
            "prompt": "push.",
            "success": False,
            "failure_bucket": "timeout",
            "steps": 460,
            "wall_s": 5.0,
            "error": None,
            "latency": lat,
        },
        {
            "case_id": "t06_i00",
            "suite": "libero_goal",
            "task_id": 6,
            "task_name": "put_the_cream_cheese_in_the_bowl",
            "primitive": "place",
            "prompt": "put.",
            "success": True,
            "failure_bucket": "success",
            "steps": 120,
            "wall_s": 2.0,
            "error": None,
            "latency": lat,
        },
    ]
    rep = hne.summarize_report(args, episodes)
    assert rep["n_episodes"] == 3
    assert rep["success_count"] == 2
    assert rep["strict_success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert set(rep["by_primitive"].keys()) == {"open", "place", "push"}
    assert rep["by_primitive"]["open"]["strict_success_rate"] == 1.0
    assert rep["by_primitive"]["push"]["strict_success_rate"] == 0.0
    assert rep["by_task"]["put_the_cream_cheese_in_the_bowl"]["primitive"] == "place"
    assert rep["episodes"] == episodes
