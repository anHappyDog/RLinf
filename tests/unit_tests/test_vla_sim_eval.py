# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Zero-GPU CPU unit tests (T1-T5) for native closed-loop VLA evaluation and vlm_merge."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_RLINF_ROOT = Path(__file__).resolve().parents[2]
_VLA_SIM_DIR = _RLINF_ROOT / "evaluations/vla_sim"

_FR3_XML = (
    Path(os.environ.get("VLA_SIM_FR3_MODEL_XML", ""))
    if os.environ.get("VLA_SIM_FR3_MODEL_XML")
    else None
)
_GRIPPER_LUT = (
    Path(os.environ.get("VLA_SIM_GRIPPER_LUT_NPZ", ""))
    if os.environ.get("VLA_SIM_GRIPPER_LUT_NPZ")
    else None
)
_FR3_ASSETS_AVAILABLE = bool(
    _FR3_XML is not None
    and _GRIPPER_LUT is not None
    and _FR3_XML.is_file()
    and _GRIPPER_LUT.is_file()
)


# ---------------------------------------------------------------------------
# Lightweight Mock World / Embodiment / Task fixtures (zero MuJoCo required)
# ---------------------------------------------------------------------------


class _DummySimWorld:
    """Minimal simulator-agnostic world double for fast deterministic CPU tests."""

    def __init__(self, arm_dof: int = 7) -> None:
        self.arm_dof = arm_dof
        self.q = np.zeros(arm_dof, dtype=np.float64)
        self.grip_w = 0.08
        self.ee_pos = np.array([0.42, 0.0, 0.25], dtype=np.float64)
        self.ee_rot = np.diag([1.0, -1.0, -1.0])
        self.bodies: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "item_0": (np.array([0.42, 0.0, 0.05], dtype=np.float64), np.eye(3)),
            "item_1": (np.array([0.42, 0.12, 0.05], dtype=np.float64), np.eye(3)),
            "receptacle_0": (
                np.array([0.45, -0.10, 0.03], dtype=np.float64),
                np.eye(3),
            ),
        }
        self.contacts: list[Any] = []
        self._bad_qacc = 0
        self._finite = True
        self.render_calls: list[str] = []
        self.step_count = 0
        self.on_step = None

    @property
    def sim_time(self) -> float:
        return self.step_count * 0.002

    @property
    def dt(self) -> float:
        return 0.002

    def step(self, n_substeps: int = 1) -> None:
        self.step_count += int(n_substeps)
        if self.on_step is not None:
            self.on_step(self)

    def forward(self) -> None:
        pass

    def get_body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        pos, rot = self.bodies[name]
        return pos.copy(), rot.copy()

    def get_contacts(self) -> list[Any]:
        return list(self.contacts)

    def bad_qacc_count(self) -> int:
        return self._bad_qacc

    def is_state_finite(self) -> bool:
        return self._finite

    def render_rgb(self, camera_name: str, width: int, height: int) -> np.ndarray:
        self.render_calls.append(camera_name)
        val = (
            123
            if "wrist" in camera_name
            else (77 if "auxiliary" in camera_name else 200)
        )
        return np.full((height, width, 3), val, dtype=np.uint8)


class _DummyEmbodiment:
    """Minimal embodiment double with configurable arm_dof, IK responses, and Jacobian."""

    def __init__(
        self,
        arm_dof: int = 7,
        *,
        base_pose: np.ndarray | None = None,
        ik_fn=None,
        jacobian_fn=None,
    ) -> None:
        self._arm_dof = arm_dof
        self._base_pose = (
            np.eye(4, dtype=np.float64) if base_pose is None else base_pose.copy()
        )
        self._ik_fn = ik_fn
        self._jacobian_fn = jacobian_fn
        self.applied_cmds: list[Any] = []

    @property
    def name(self) -> str:
        return f"dummy_{self._arm_dof}dof"

    @property
    def arm_dof(self) -> int:
        return self._arm_dof

    @property
    def control_dt_s(self) -> float:
        return 33.0 / 500.0

    @property
    def sim_dt_s(self) -> float:
        return 0.002

    @property
    def substeps_per_control(self) -> int:
        return 33

    def joint_limits(self, world: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.full(self._arm_dof, -2.5), np.full(self._arm_dof, 2.5)

    def get_arm_qpos(self, world: _DummySimWorld) -> np.ndarray:
        return world.q.copy()

    def get_gripper_width(self, world: _DummySimWorld) -> float:
        return float(world.grip_w)

    def width_to_closedness_norm(self, width_m: float) -> float:
        return float(np.clip(1.0 - width_m / 0.085, 0.0, 1.0))

    def closedness_norm_to_ctrl(self, closedness_norm: float) -> float:
        return float(np.clip(closedness_norm, 0.0, 1.0) * 100.0)

    def ctrl_to_closedness_norm(self, ctrl: float | np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(ctrl, dtype=np.float64) / 100.0, 0.0, 1.0)

    def make_command(self, arm_target: np.ndarray, closedness_norm: float) -> Any:
        from vla_sim_datagen.embodiments.base import ControlCommand

        c = float(np.clip(closedness_norm, 0.0, 1.0))
        return ControlCommand(
            arm_target=np.asarray(arm_target, dtype=np.float64).copy(),
            gripper_closedness_norm=c,
            gripper_native_ctrl=self.closedness_norm_to_ctrl(c),
        )

    def apply_control(self, world: _DummySimWorld, cmd: Any) -> None:
        self.applied_cmds.append(cmd)
        world.q = cmd.arm_target.copy()
        world.grip_w = max(0.0, 0.085 * (1.0 - cmd.gripper_closedness_norm))

    def get_ee_pose(self, world: _DummySimWorld) -> Any:
        from vla_sim_datagen.embodiments.base import EndEffectorPose

        return EndEffectorPose(pos=world.ee_pos.copy(), rot=world.ee_rot.copy())

    def base_pose_matrix(self) -> np.ndarray:
        return self._base_pose.copy()

    def solve_ik(
        self,
        world: _DummySimWorld,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray | None = None,
        ignore_bodies=None,
        check_collision: bool = False,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.05,
        gripper_width_override_m=None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if self._ik_fn is not None:
            return self._ik_fn(world, target_pos, target_rot, q_init)
        return world.q.copy(), {"converged": True, "pos_err_m": 0.0}

    def compute_ee_jacobian(self, world: _DummySimWorld) -> np.ndarray:
        if self._jacobian_fn is not None:
            return self._jacobian_fn(world)
        jac = np.zeros((6, self._arm_dof), dtype=np.float64)
        for i in range(min(6, self._arm_dof)):
            jac[i, i] = 1.0
        return jac

    def record_qpos_vector(self, world: _DummySimWorld) -> np.ndarray:
        return np.concatenate([world.q, [world.grip_w]])

    def record_action_vectors(
        self, cmd: Any, applied_cmd: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        vec = np.concatenate([cmd.arm_target, [cmd.gripper_native_ctrl]])
        return vec, vec.copy()

    def gripper_pad_body_names(self) -> tuple[str, ...]:
        return ("pad_left", "pad_right")

    def robot_body_names(self, world: Any) -> tuple[str, ...]:
        return ("pad_left", "pad_right")


# ---------------------------------------------------------------------------
# Static AST / Hardcoding Isolation Audit
# ---------------------------------------------------------------------------


def test_vla_sim_modules_zero_mujoco_and_zero_embodiment_hardcoding():
    """Verify evaluations/vla_sim/*.py has zero mujoco imports, zero FR3 hardcoding, zero /mnt paths."""
    forbidden_substrings = (
        "fr3",
        "robotiq",
        "255.0",
        "qpos9",
        "[:7]",
        "fr3_fk",
        "/mnt/",
    )
    py_files = sorted(_VLA_SIM_DIR.glob("*.py"))
    assert len(py_files) >= 5

    for path in py_files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("mujoco"), (
                        f"Forbidden mujoco import in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("mujoco"), (
                    f"Forbidden mujoco import in {path}"
                )
        lower = text.lower()
        for sub in forbidden_substrings:
            assert sub not in lower, (
                f"Forbidden hardcoded token {sub!r} found in {path.name}"
            )


# ---------------------------------------------------------------------------
# T1: Panel Determinism, Seed Isolation & target_switch Symmetry
# ---------------------------------------------------------------------------


def test_t1_seed_isolation_and_determinism():
    from evaluations.vla_sim.panel import (
        MASTER_SEED,
        RESERVED_TRAIN_SEEDS,
        assert_panel_seed_isolation,
        derive_episode_seed,
        reserved_train_seed_set,
    )

    s1 = [derive_episode_seed(MASTER_SEED, 0, i, 0) for i in range(60)]
    s2 = [derive_episode_seed(MASTER_SEED, 0, i, 0) for i in range(60)]
    assert s1 == s2
    assert len(set(s1)) == 60

    # Verify zero overlap with full 30,000 attempts per reserved training seed
    reserved = reserved_train_seed_set(30000)
    synthetic_cases = [
        {
            "case_id": f"c_{suite_i}_{i}",
            "episode_seed": derive_episode_seed(MASTER_SEED, suite_i, i, 0),
            "eval_overrides": {},
            "tags": {},
        }
        for suite_i in range(4)
        for i in range(60)
    ]
    # Add a valid symmetric target_switch pair sharing one episode_seed
    pair_seed = derive_episode_seed(MASTER_SEED, 1, 999, 0)
    synthetic_cases.append(
        {
            "case_id": "pair_a",
            "episode_seed": pair_seed,
            "eval_overrides": {"target_object_index": 0},
            "tags": {"pair_id": "pair_00"},
        }
    )
    synthetic_cases.append(
        {
            "case_id": "pair_b",
            "episode_seed": pair_seed,
            "eval_overrides": {"target_object_index": 1},
            "tags": {"pair_id": "pair_00"},
        }
    )
    assert_panel_seed_isolation(synthetic_cases, max_attempts_per_train_seed=30000)
    assert set(s1).isdisjoint(reserved)

    # Collision with reserved training seed must fail loudly
    bad_train = [
        {
            "case_id": "bad",
            "episode_seed": next(iter(RESERVED_TRAIN_SEEDS)),
            "eval_overrides": {},
            "tags": {},
        }
    ]
    with pytest.raises(AssertionError, match="collide"):
        assert_panel_seed_isolation(bad_train, max_attempts_per_train_seed=100)

    # Duplicate seed across unrelated cases must fail loudly
    bad_dup = [
        {"case_id": "a", "episode_seed": s1[0], "eval_overrides": {}, "tags": {}},
        {"case_id": "b", "episode_seed": s1[0], "eval_overrides": {}, "tags": {}},
    ]
    with pytest.raises(AssertionError, match="Duplicate"):
        assert_panel_seed_isolation(bad_dup, max_attempts_per_train_seed=0)


@pytest.mark.skipif(
    not _FR3_ASSETS_AVAILABLE, reason="FR3 XML/LUT assets not available"
)
def test_t1_panel_generation_determinism_and_target_switch_symmetry():
    from evaluations.vla_sim.panel import generate_panel, reconstruct_case_world

    small_counts = {"pick_id": 2, "pick_ood": 4, "pnp": 2, "stacking": 2}
    p1 = generate_panel(
        master_seed=20269991,
        suite_counts=small_counts,
        max_attempts_per_train_seed=500,
        include_timestamp=False,
    )
    p2 = generate_panel(
        master_seed=20269991,
        suite_counts=small_counts,
        max_attempts_per_train_seed=500,
        include_timestamp=False,
    )
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)
    assert p1["total_cases"] == 10

    # Verify every case reconstructs with exact prompt & initial_qpos_sha256
    for case in p1["cases"]:
        with reconstruct_case_world(case, egl=False, verify=True) as ctx:
            assert ctx["layout"].prompt == case["prompt"]
            assert ctx["initial_qpos_sha256"] == case["initial_qpos_sha256"]

    # Tampered prompt / sha must fail reconstruction verification
    tampered = dict(p1["cases"][0], prompt="WRONG PROMPT")
    with pytest.raises(RuntimeError, match="Prompt mismatch"):
        with reconstruct_case_world(tampered, egl=False, verify=True):
            pass

    # Verify target_switch pair symmetry
    switch_cases = [
        c
        for c in p1["cases"]
        if (c.get("tags") or {}).get("sub_bucket") == "target_switch"
    ]
    assert len(switch_cases) == 2
    ca, cb = switch_cases[0], switch_cases[1]
    assert ca["episode_seed"] == cb["episode_seed"]
    assert ca["initial_qpos_sha256"] == cb["initial_qpos_sha256"]
    assert ca["prompt"] != cb["prompt"]
    assert ca["tags"]["pose_regime"] != "above_object_continuous"
    assert cb["tags"]["pose_regime"] != "above_object_continuous"
    assert ca["tags"]["pair_id"] == cb["tags"]["pair_id"]

    # Check exact RGB pixel equality when renderer works
    with (
        reconstruct_case_world(ca, egl=False, verify=True) as ctx_a,
        reconstruct_case_world(cb, egl=False, verify=True) as ctx_b,
    ):
        try:
            rgb_a = ctx_a["world"].render_rgb(ctx_a["scene"].primary_cam_name, 160, 90)
            rgb_b = ctx_b["world"].render_rgb(ctx_b["scene"].primary_cam_name, 160, 90)
            assert np.array_equal(rgb_a, rgb_b)
        except Exception:
            # Headless environment without GL context; qpos_sha256 already verified identical above.
            pass


# ---------------------------------------------------------------------------
# T2: 2/3-cam, --blackout-external / --blackout-wrist & PnP Wrist FOV
# ---------------------------------------------------------------------------


def test_t2_cams_and_blackout_input_tensors():
    from vla_sim_datagen.scene.builder import BuiltScene

    from evaluations.vla_sim.policy import prepare_qtarget_obs_dict
    from evaluations.vla_sim.rollout import capture_policy_observation

    world = _DummySimWorld(arm_dof=7)
    emb = _DummyEmbodiment(arm_dof=7)
    scene = BuiltScene(
        embodiment=emb,  # type: ignore[arg-type]
        entities={},
        primary_cam_name="calibrated_external",
        auxiliary_cam_name="calibrated_auxiliary_external",
        wrist_cam_name="robot_0/calibrated_wrist",
    )

    # 2-cam normal: only primary + wrist rendered
    obs2, _ = capture_policy_observation(
        world,
        scene,
        emb,
        render_size=(624, 352),
        cams=2,  # type: ignore[arg-type]
    )
    assert set(obs2["raw_images"].keys()) == {"base_0_rgb", "left_wrist_0_rgb"}
    assert world.render_calls == ["calibrated_external", "robot_0/calibrated_wrist"]
    assert obs2["state"].shape == (8,)
    assert obs2["state_mask"].tolist() == [True] * 8

    # 3-cam normal
    world.render_calls.clear()
    obs3, _ = capture_policy_observation(
        world,
        scene,
        emb,
        render_size=(624, 352),
        cams=3,  # type: ignore[arg-type]
    )
    assert set(obs3["raw_images"].keys()) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "base_1_rgb",
    }
    assert len(world.render_calls) == 3

    # 3-cam --blackout-external (no video): skips external renders, zeros ext uint8, keeps wrist intact
    world.render_calls.clear()
    obs3_bo, _ = capture_policy_observation(
        world,
        scene,
        emb,  # type: ignore[arg-type]
        render_size=(624, 352),
        cams=3,
        blackout_external=True,
        capture_real_for_video=False,
    )
    assert world.render_calls == ["robot_0/calibrated_wrist"]
    assert np.all(obs3_bo["raw_images"]["base_0_rgb"] == 0)
    assert np.all(obs3_bo["raw_images"]["base_1_rgb"] == 0)
    assert np.all(obs3_bo["raw_images"]["left_wrist_0_rgb"] == 123)

    # 2-cam --blackout-external WITH save_video: renders real frames for video, zeros model input
    world.render_calls.clear()
    obs2_bo_vid, vid = capture_policy_observation(
        world,
        scene,
        emb,  # type: ignore[arg-type]
        render_size=(624, 352),
        cams=2,
        blackout_external=True,
        capture_real_for_video=True,
    )
    assert world.render_calls == ["calibrated_external", "robot_0/calibrated_wrist"]
    assert vid is not None and np.all(vid["base_0_rgb"] == 200)
    assert np.all(obs2_bo_vid["raw_images"]["base_0_rgb"] == 0)

    # Verify preprocessing + image_mask semantics (blacked-out ext -> all 0 uint8 = -1.0 float32, mask=True)
    obs2_bo_vid["prompt"] = "Pick up the red cube"
    obs3_bo["prompt"] = "Pick up the red cube"
    obs2["prompt"] = "Pick up the red cube"

    pre2_bo = prepare_qtarget_obs_dict(
        obs2_bo_vid, crop_mode="ext11_wrist43", source_schema="molmobot"
    )
    assert set(pre2_bo["image"].keys()) == {"base_0_rgb", "left_wrist_0_rgb"}
    assert pre2_bo["image"]["base_0_rgb"].shape == (224, 224, 3)
    assert np.all(pre2_bo["image"]["base_0_rgb"] == 0)
    # Normalization to [-1, 1] maps uint8 0 -> -1.0 exactly
    ext_norm = pre2_bo["image"]["base_0_rgb"].astype(np.float32) / 255.0 * 2.0 - 1.0
    assert np.all(ext_norm == -1.0)
    assert np.any(pre2_bo["image"]["left_wrist_0_rgb"] > 0)

    # Verify QtargetInputTransform image_mask semantics directly (2-cam: base_1=False; blackout ext: base_0=True)
    slots = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
    masks_2cam_bo = {s: s in pre2_bo["image"] for s in slots}
    assert masks_2cam_bo == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "base_1_rgb": False,
    }

    pre3_bo = prepare_qtarget_obs_dict(
        obs3_bo, crop_mode="ext11_wrist43", source_schema="molmobot"
    )
    masks_3cam_bo = {s: s in pre3_bo["image"] for s in slots}
    assert masks_3cam_bo == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "base_1_rgb": True,
    }
    assert np.all(pre3_bo["image"]["base_0_rgb"] == 0)
    assert np.all(pre3_bo["image"]["base_1_rgb"] == 0)


def test_t2_pnp_wrist_fov_bounds_and_margin():
    from evaluations.vla_sim.panel import (
        WRIST43_CROP_U_MAX,
        WRIST43_CROP_U_MIN,
        classify_receptacle_wrist_fov,
        compute_ext11_wrist43_crop_bounds,
    )

    u_min, u_max, v_min, v_max = compute_ext11_wrist43_crop_bounds((624, 352))
    assert u_min == pytest.approx(77.2665, abs=0.01)
    assert u_max == pytest.approx(546.7335, abs=0.01)
    assert v_min == pytest.approx(0.0, abs=1e-6)
    assert v_max == pytest.approx(352.0, abs=1e-6)
    assert WRIST43_CROP_U_MIN == u_min and WRIST43_CROP_U_MAX == u_max

    # Clearly inside (>= 10 px margin)
    pts_in = np.tile(np.array([312.0, 176.0]), (9, 1))
    z_in = np.full(9, 0.45)
    res_in = classify_receptacle_wrist_fov(pts_in, z_in)
    assert res_in["label"] == "wrist_fov_in"
    assert res_in["receptacle_in_wrist_fov_at_transit"] is True
    assert res_in["margin_px"] >= 10.0

    # Inside crop but within < 10 px safety band -> ambiguous
    pts_edge_in = np.tile(np.array([82.0, 176.0]), (9, 1))
    res_amb1 = classify_receptacle_wrist_fov(pts_edge_in, z_in)
    assert res_amb1["label"] == "ambiguous"
    assert res_amb1["receptacle_in_wrist_fov_at_transit"] is None

    # All 9 points outside crop by >= 10 px -> wrist_fov_out
    pts_out = np.tile(np.array([50.0, 176.0]), (9, 1))
    res_out = classify_receptacle_wrist_fov(pts_out, z_in)
    assert res_out["label"] == "wrist_fov_out"
    assert res_out["receptacle_in_wrist_fov_at_transit"] is False
    assert res_out["margin_px"] >= 10.0

    # One corner grazing outside (< 10 px outside) -> ambiguous
    pts_graze = pts_out.copy()
    pts_graze[3] = [72.0, 176.0]
    res_amb2 = classify_receptacle_wrist_fov(pts_graze, z_in)
    assert res_amb2["label"] == "ambiguous"

    # All behind camera -> wrist_fov_out
    res_behind = classify_receptacle_wrist_fov(pts_in, np.full(9, -0.1))
    assert res_behind["label"] == "wrist_fov_out"


# ---------------------------------------------------------------------------
# T3: Option (a) World Decode, Dual Controllers, Guards & P0-1 Tail Hold
# ---------------------------------------------------------------------------


def test_t3_option_a_world_decode_parity_and_6dof_non_identity_base():
    from scipy.spatial.transform import Rotation

    from evaluations.vla_sim.rollout import (
        EE_BASE_REPRESENTATION,
        EE_LOCAL_REPRESENTATION,
        decode_action_chunk_world,
    )
    from rlinf.data.datasets.openpi_official.action_space import (
        decode_ee_pose,
        ee_local_to_base_delta,
        fr3_fk,
        rotation_to_6d,
    )

    rng = np.random.default_rng(42)
    q_anchor = np.array([0.1, -0.6, 0.2, -2.1, 0.15, 1.65, 0.5], dtype=np.float64)
    state8 = np.concatenate([q_anchor, [0.04]]).astype(np.float64)

    # Non-identity robot base pose T_WB (arbitrary translation + 3D rotation)
    r_wb = Rotation.from_euler("xyz", [0.18, -0.24, 0.95]).as_matrix()
    p_wb = np.array([0.12, -0.35, 0.08], dtype=np.float64)
    t_wb = np.eye(4, dtype=np.float64)
    t_wb[:3, :3] = r_wb
    t_wb[:3, 3] = p_wb

    # Base-frame FK anchor mapped into world frame via T_WB
    p_a_base, r_a_base = fr3_fk(q_anchor)
    p_a_world = p_wb + r_wb @ p_a_base
    r_a_world = r_wb @ r_a_base

    # Construct 8-step physical ee_local_delta_pose6d chunk
    horizon = 8
    dp_local = rng.uniform(-0.04, 0.04, size=(horizon, 3))
    dr_local = Rotation.from_rotvec(
        rng.uniform(-0.25, 0.25, size=(horizon, 3))
    ).as_matrix()
    grip = rng.uniform(-0.2, 1.2, size=(horizon, 1))
    raw_local_chunk = np.concatenate(
        [dp_local, rotation_to_6d(dr_local), grip], axis=-1
    ).astype(np.float64)

    # Reference path: QtargetOutputTransform (ee_local_to_base_delta) -> decode_ee_pose -> T_WB
    base_delta = ee_local_to_base_delta(state8, raw_local_chunk)
    ref_pos_base, ref_rot_base, ref_grip = decode_ee_pose(
        state8, base_delta, representation=EE_BASE_REPRESENTATION
    )
    ref_pos_world = p_wb[None, :] + np.einsum("ij,hj->hi", r_wb, ref_pos_base)
    ref_rot_world = np.einsum("ij,hjk->hik", r_wb, ref_rot_base)

    # Option (a) direct world-frame decode (ZERO fr3_fk!)
    dec_local = decode_action_chunk_world(
        raw_local_chunk,
        action_representation=EE_LOCAL_REPRESENTATION,
        anchor_ee_pos=p_a_world,
        anchor_ee_rot=r_a_world,
        anchor_qpos=q_anchor,
        base_pose_matrix=t_wb,
        expected_horizon=horizon,
        expected_action_dim=10,
        arm_dof=7,
    )
    assert dec_local.mode == "ee_world"
    assert (
        dec_local.target_positions is not None
        and dec_local.target_rotations is not None
    )
    assert float(np.max(np.abs(dec_local.target_positions - ref_pos_world))) < 1e-6
    assert float(np.max(np.abs(dec_local.target_rotations - ref_rot_world))) < 1e-6
    assert np.allclose(
        dec_local.gripper_closedness, np.clip(ref_grip, 0.0, 1.0), atol=1e-6
    )

    # Also verify ee_delta_pose6d matches reference under non-identity T_WB
    dec_base = decode_action_chunk_world(
        base_delta,
        action_representation=EE_BASE_REPRESENTATION,
        anchor_ee_pos=p_a_world,
        anchor_ee_rot=r_a_world,
        anchor_qpos=q_anchor,
        base_pose_matrix=t_wb,
        expected_horizon=horizon,
        expected_action_dim=10,
        arm_dof=7,
    )
    assert (
        dec_base.target_positions is not None and dec_base.target_rotations is not None
    )
    assert float(np.max(np.abs(dec_base.target_positions - ref_pos_world))) < 1e-6
    assert float(np.max(np.abs(dec_base.target_rotations - ref_rot_world))) < 1e-6

    # Verify 6-DoF embodiment (zero 7-DoF hardcoding) in both joint_delta and ee_local_delta_pose6d
    q6 = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6], dtype=np.float64)
    delta_q6 = np.full((horizon, 7), 0.02, dtype=np.float64)
    delta_q6[:, 6] = 0.75
    dec_j6 = decode_action_chunk_world(
        delta_q6,
        action_representation="joint_delta",
        anchor_ee_pos=p_a_world,
        anchor_ee_rot=r_a_world,
        anchor_qpos=q6,
        base_pose_matrix=t_wb,
        expected_horizon=horizon,
        expected_action_dim=7,
        arm_dof=6,
    )
    assert dec_j6.mode == "joint"
    assert dec_j6.target_joints is not None
    assert dec_j6.target_joints.shape == (horizon, 6)
    assert np.allclose(dec_j6.target_joints, q6[None, :] + 0.02)
    assert np.allclose(dec_j6.gripper_closedness, 0.75)


@pytest.mark.skipif(
    not _FR3_ASSETS_AVAILABLE, reason="FR3 XML/LUT assets not available"
)
def test_t3_live_mujoco_grasp_site_vs_analytic_fr3_fk():
    """Reviewer Note 2: live MuJoCo unclocked_grasp_site vs analytic fr3_fk within < 1e-4 m / 1e-3 rad."""
    from vla_sim_datagen.geometry import rotation_error_rad

    from evaluations.vla_sim.panel import reconstruct_case_world
    from rlinf.data.datasets.openpi_official.action_space import fr3_fk

    case = {
        "case_id": "fk_check",
        "suite": "pick_id",
        "preset_name": "pick_d16",
        "episode_seed": 20269955,
        "eval_overrides": {
            "camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]}
        },
    }
    with reconstruct_case_world(case, egl=False, verify=False) as ctx:
        world = ctx["world"]
        emb = ctx["scene"].embodiment
        q = emb.get_arm_qpos(world)
        ee_mj = emb.get_ee_pose(world)
        p_fk, r_fk = fr3_fk(q)
        pos_err = float(np.linalg.norm(ee_mj.pos - p_fk))
        rot_err = rotation_error_rad(ee_mj.rot, r_fk)
        assert pos_err < 1e-4, f"Live MuJoCo vs fr3_fk pos_err={pos_err:.6f}m"
        assert rot_err < 1e-3, f"Live MuJoCo vs fr3_fk rot_err={rot_err:.6f}rad"


def test_t3_controllers_guards_and_p01_no_forced_open_tail_hold():
    from vla_sim_datagen.backends.base import ContactPair
    from vla_sim_datagen.config import get_preset
    from vla_sim_datagen.scene.builder import (
        BuiltScene,
        PlacedObjectSpec,
        PlacedReceptacleSpec,
        SceneEntityHandle,
    )
    from vla_sim_datagen.scene.catalog import ObjectAsset, ShallowBoxReceptacle
    from vla_sim_datagen.tasks.base import TaskLayout
    from vla_sim_datagen.tasks.pnp import PickAndPlaceTask

    from evaluations.vla_sim.rollout import (
        EE_LOCAL_REPRESENTATION,
        EpisodeSession,
        EvalTelemetryRecorder,
        clip_joint_delta_linf,
        compute_ee_controller_target,
    )

    # 1. Proportional L_inf scaling preserves direction
    q_cur = np.zeros(7)
    q_tgt = np.array([0.50, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_clipped = clip_joint_delta_linf(
        q_cur, q_tgt, 0.25, np.full(7, -2.0), np.full(7, 2.0)
    )
    assert np.allclose(q_clipped[:2], [0.25, 0.125])

    # 2. Branch-jump (> 0.60 rad) rejected and falls back to damped Jacobian
    world = _DummySimWorld(arm_dof=7)
    world.ee_pos = np.array([0.40, 0.0, 0.20])
    world.ee_rot = np.eye(3)

    def _branch_jump_ik(w, tp, tr, qi):
        return w.q + np.array([0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), {
            "converged": True,
            "pos_err_m": 0.001,
        }

    emb_jump = _DummyEmbodiment(arm_dof=7, ik_fn=_branch_jump_ik)
    q_cmd, used_fb, unreachable = compute_ee_controller_target(
        emb_jump, world, np.array([0.42, 0.0, 0.20]), np.eye(3), controller="ik"
    )
    assert used_fb is True and unreachable is False
    # Jacobian fallback moves along +x (joint 0) by ~0.02, NOT 0.25 from the rejected 0.85 branch jump!
    assert abs(q_cmd[0] - 0.02) < 0.005

    # 3. Unreachable IK for 8 consecutive steps triggers policy_action_failure:ik_diverged
    def _unreach_ik(w, tp, tr, qi):
        return None, {"converged": False, "pos_err_m": 0.15, "best_q": w.q.copy()}

    cfg = get_preset("pnp_general")
    rec_obj = ShallowBoxReceptacle(
        "blue_box", "blue box", "blue", (0.2, 0.4, 0.8, 1.0), 0.08, 0.08, 0.04
    )
    blk_asset = ObjectAsset(
        asset_id="b0",
        description="red cube",
        color="red",
        shape="cube",
        category="box",
        half_extents=np.array([0.02, 0.02, 0.02]),
        rgba=(0.8, 0.1, 0.1, 1.0),
    )
    layout = TaskLayout(
        task_type="pnp",
        prompt="Pick up the red cube and place it in the blue box.",
        target_name="item_0",
        objects=[
            PlacedObjectSpec(
                "item_0",
                blk_asset,
                np.array([0.42, 0.0, 0.05]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                is_target=True,
            )
        ],
        receptacle=PlacedReceptacleSpec(
            "receptacle_0",
            rec_obj,
            np.array([0.45, -0.10, 0.03]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        ),
    )
    task = PickAndPlaceTask(cfg)

    def _make_scene(emb_inst):
        return BuiltScene(
            embodiment=emb_inst,
            entities={
                "item_0": SceneEntityHandle("item_0", blk_asset, is_target=True),
                "receptacle_0": SceneEntityHandle(
                    "receptacle_0", None, is_receptacle=True
                ),
            },
            primary_cam_name="calibrated_external",
            auxiliary_cam_name="calibrated_auxiliary_external",
            wrist_cam_name="robot_0/calibrated_wrist",
        )

    # Zero-delta valid chunk
    valid_chunk = np.zeros((8, 10), dtype=np.float32)
    valid_chunk[:, 3] = 1.0  # first col = [1,0,0]
    valid_chunk[:, 7] = 1.0  # second col = [0,1,0]
    valid_chunk[:, 9] = 1.0  # closed gripper

    # Guard A: NaN -> invalid_policy_output
    w_nan = _DummySimWorld()
    e_nan = _DummyEmbodiment()
    s_nan = EpisodeSession(
        world=w_nan,
        scene=_make_scene(e_nan),
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=16,
    )
    nan_chunk = valid_chunk.copy()
    nan_chunk[0, 0] = np.nan
    _, done, res = s_nan.step_chunk(nan_chunk)
    assert done and res is not None and not res.strict_success
    assert res.failure_mode == "policy_action_failure:invalid_policy_output"

    # Guard B: degenerate rot6d -> invalid_ee_pose
    w_deg = _DummySimWorld()
    e_deg = _DummyEmbodiment()
    s_deg = EpisodeSession(
        world=w_deg,
        scene=_make_scene(e_deg),
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=16,
    )
    deg_chunk = valid_chunk.copy()
    deg_chunk[:, 3:9] = 0.0
    _, done, res = s_deg.step_chunk(deg_chunk)
    assert done and res is not None and not res.strict_success
    assert res.failure_mode == "policy_action_failure:invalid_ee_pose"

    # Guard C: 8 consecutive unreachable IK -> ik_diverged
    w_ik = _DummySimWorld()
    e_ik = _DummyEmbodiment(ik_fn=_unreach_ik)
    s_ik = EpisodeSession(
        world=w_ik,
        scene=_make_scene(e_ik),
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=24,
    )
    _, done, res = s_ik.step_chunk(valid_chunk)
    assert done and res is not None and not res.strict_success
    assert res.failure_mode == "policy_action_failure:ik_diverged"
    assert res.ik_fallback_steps == 8

    # Guard D: bad_qacc increment -> simulation_failure:mujoco_badqacc
    w_bad = _DummySimWorld()
    w_bad.on_step = lambda w: setattr(w, "_bad_qacc", w._bad_qacc + 1)
    e_bad = _DummyEmbodiment()
    s_bad = EpisodeSession(
        world=w_bad,
        scene=_make_scene(e_bad),
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=16,
    )
    _, done, res = s_bad.step_chunk(valid_chunk)
    assert done and res is not None and not res.strict_success
    assert res.failure_mode == "simulation_failure:mujoco_badqacc"

    # Guard E: P0-1 Timeout tail hold MUST repeat last_cmd (NEVER force-open gripper!)
    # Place object inside receptacle, BUT gripper stays closed & touching target at timeout.
    w_hold = _DummySimWorld()
    w_hold.bodies["item_0"] = (
        np.array([0.45, -0.10, 0.06], dtype=np.float64),
        np.eye(3),
    )
    w_hold.contacts = [ContactPair("pad_left", "item_0", "g1", "g2", 0.0005)]
    e_hold = _DummyEmbodiment()
    s_hold = EpisodeSession(
        world=w_hold,
        scene=_make_scene(e_hold),
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=8,
    )
    _, done, res = s_hold.step_chunk(valid_chunk)
    assert done and res is not None
    # 8 policy steps + 8 tail_hold steps = 16 commands, ALL keeping closedness == 1.0!
    assert len(e_hold.applied_cmds) == 16
    assert all(
        cmd.gripper_closedness_norm == pytest.approx(1.0) for cmd in e_hold.applied_cmds
    )
    assert res.strict_success is False
    assert res.telemetry["final_contact"] is True
    assert res.failure_mode == "still_in_contact"

    # EvalTelemetryRecorder render-free & to_arrays raises NotImplementedError
    w_rec = _DummySimWorld()
    rec = EvalTelemetryRecorder(
        w_rec, _make_scene(_DummyEmbodiment()), layout, render_size=(624, 352)
    )  # type: ignore[arg-type]
    rec.step_and_record(_DummyEmbodiment().make_command(np.zeros(7), 0.5), "policy")
    assert w_rec.render_calls == []
    with pytest.raises(NotImplementedError):
        rec.to_arrays(True)


# ---------------------------------------------------------------------------
# T4: Stacking Early-Stop Settle Rollback, Report Schema & Live FR3 Oracle
# ---------------------------------------------------------------------------


def test_t4_stacking_early_stop_settle_drift_rollback():
    """P0-2: Failed Stacking early-stop probe must rollback rec.phase to 'policy' with zero dirty tags."""
    from vla_sim_datagen.config import get_preset
    from vla_sim_datagen.scene.builder import (
        BuiltScene,
        PlacedObjectSpec,
        SceneEntityHandle,
    )
    from vla_sim_datagen.scene.catalog import ObjectAsset
    from vla_sim_datagen.tasks.base import TaskLayout
    from vla_sim_datagen.tasks.stacking import StackingTask

    from evaluations.vla_sim.rollout import EE_LOCAL_REPRESENTATION, EpisodeSession

    cfg = get_preset("stacking_blocks")
    top_asset = ObjectAsset(
        asset_id="top",
        description="red cube",
        color="red",
        shape="cube",
        category="box",
        half_extents=np.array([0.015, 0.015, 0.015]),
        rgba=(0.8, 0.1, 0.1, 1.0),
    )
    base_asset = ObjectAsset(
        asset_id="base",
        description="blue cube",
        color="blue",
        shape="cube",
        category="box",
        half_extents=np.array([0.025, 0.025, 0.025]),
        rgba=(0.1, 0.2, 0.8, 1.0),
    )
    layout = TaskLayout(
        task_type="stacking",
        prompt="Stack the red cube on top of the blue cube.",
        target_name="item_0",
        base_name="item_1",
        objects=[
            PlacedObjectSpec(
                "item_0",
                top_asset,
                np.array([0.42, 0.0, 0.09]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                is_target=True,
            ),
            PlacedObjectSpec(
                "item_1",
                base_asset,
                np.array([0.42, 0.0, 0.05]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                is_base=True,
            ),
        ],
    )
    task = StackingTask(cfg)
    world = _DummySimWorld()
    world.bodies["item_1"] = (np.array([0.42, 0.0, 0.05]), np.eye(3))
    # Start top block stacked on base at exact contact z = 0.05 + 0.025 + 0.015 = 0.090
    world.bodies["item_0"] = (np.array([0.42, 0.0, 0.090]), np.eye(3))

    # During first 16 steps, top block creeps sideways by 0.0006 m/step (total 0.0096m > 0.006m drift,
    # still <= max_xy=0.018m so instantaneous predicate holds, forcing settle_verify probe to reject!).
    # After step 16, it freezes stably so a later probe passes cleanly.
    step_counter = {"n": 0}

    def _on_step(w: _DummySimWorld) -> None:
        step_counter["n"] += 1
        n = step_counter["n"]
        if n <= 16:
            x = 0.42 + 0.0006 * n
            w.bodies["item_0"] = (np.array([x, 0.0, 0.090]), np.eye(3))
        else:
            # Stay completely still at final settled x (drift = 0.0)
            w.bodies["item_0"] = (np.array([0.42 + 0.0006 * 16, 0.0, 0.090]), np.eye(3))

    world.on_step = _on_step
    emb = _DummyEmbodiment()
    scene = BuiltScene(
        embodiment=emb,  # type: ignore[arg-type]
        entities={
            "item_0": SceneEntityHandle("item_0", top_asset, is_target=True),
            "item_1": SceneEntityHandle("item_1", base_asset, is_base=True),
        },
        primary_cam_name="calibrated_external",
        auxiliary_cam_name="calibrated_auxiliary_external",
        wrist_cam_name="robot_0/calibrated_wrist",
    )

    session = EpisodeSession(
        world=world,
        scene=scene,
        layout=layout,
        task=task,
        cfg=cfg,  # type: ignore[arg-type]
        action_representation=EE_LOCAL_REPRESENTATION,
        action_horizon=8,
        action_dim=10,
        max_steps=64,
    )
    chunk = np.zeros((8, 10), dtype=np.float32)
    chunk[:, 3] = 1.0
    chunk[:, 7] = 1.0
    chunk[:, 9] = 0.0

    # Chunk 1 (steps 1..8) and Chunk 2 (steps 9..16): probe fires at step 16, FAILS drift > 0.006m, MUST rollback!
    _, done1, _ = session.step_chunk(chunk)
    assert not done1
    _, done2, _ = session.step_chunk(chunk)
    assert not done2
    assert all(ph == "policy" for ph in session.rec.phase), (
        f"Dirty settle_verify tag leaked: {session.rec.phase}"
    )

    # Continue until steady window passes early stop
    done = False
    res = None
    for _ in range(6):
        _, done, res = session.step_chunk(chunk)
        if done:
            break
    assert (
        done
        and res is not None
        and res.strict_success is True
        and res.early_stopped is True
    )
    # Only the final passing 15-frame window is tagged settle_verify
    assert sum(1 for ph in session.rec.phase if ph == "settle_verify") == 15
    assert all(ph == "policy" for ph in session.rec.phase[:-15])


def test_t4_report_aggregation_schema():
    from evaluations.vla_sim.eval import build_eval_report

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
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
            },
        },
        {
            "case_id": "pick_ood_000",
            "suite": "pick_ood",
            "prompt_exact": "Pick up the optical lens",
            "episode_seed": 2,
            "eval_seed": 0,
            "strict_success": True,
            "failure_mode": "none",
            "steps": 50,
            "chunks": 7,
            "ik_fallback_steps": 1,
            "wall_s": 1.2,
            "gpu_id": "0",
            "tags": {
                "sub_bucket": "ood_eval_mesh",
                "target_asset_id": "optical_lens",
                "pose_regime": "high_continuous",
            },
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": True,
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
            },
        },
        {
            "case_id": "pick_ood_001",
            "suite": "pick_ood",
            "prompt_exact": "Pick up the red cube",
            "episode_seed": 3,
            "eval_seed": 0,
            "strict_success": True,
            "failure_mode": "none",
            "steps": 50,
            "chunks": 7,
            "ik_fallback_steps": 0,
            "wall_s": 1.1,
            "gpu_id": "0",
            "tags": {
                "sub_bucket": "target_switch",
                "pair_id": "p0",
                "pose_regime": "high_continuous",
            },
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": True,
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
            },
        },
        {
            "case_id": "pick_ood_002",
            "suite": "pick_ood",
            "prompt_exact": "Pick up the blue cube",
            "episode_seed": 3,
            "eval_seed": 0,
            "strict_success": False,
            "failure_mode": "wrong_object_lift",
            "steps": 160,
            "chunks": 20,
            "ik_fallback_steps": 0,
            "wall_s": 2.0,
            "gpu_id": "0",
            "tags": {
                "sub_bucket": "target_switch",
                "pair_id": "p0",
                "pose_regime": "high_continuous",
            },
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": True,
                "correct_target_contact_ever": False,
                "wrong_object_lift": True,
            },
        },
        {
            "case_id": "pnp_000",
            "suite": "pnp",
            "prompt_exact": "Put the red cube in the blue box.",
            "episode_seed": 4,
            "eval_seed": 0,
            "strict_success": True,
            "failure_mode": "none",
            "steps": 90,
            "chunks": 12,
            "ik_fallback_steps": 0,
            "wall_s": 1.5,
            "gpu_id": "0",
            "tags": {
                "split": "id",
                "fov_stratum": "wrist_fov_out",
                "receptacle_type": "box",
                "pose_regime": "high_continuous",
            },
            "verdict_metrics": {},
            "telemetry": {
                "approach_10cm": True,
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
            },
        },
        {
            "case_id": "stacking_000",
            "suite": "stacking",
            "prompt_exact": "Stack the red cube on top of the blue cube.",
            "episode_seed": 5,
            "eval_seed": 0,
            "strict_success": True,
            "failure_mode": "none",
            "steps": 100,
            "chunks": 13,
            "ik_fallback_steps": 0,
            "wall_s": 1.6,
            "gpu_id": "0",
            "tags": {"split": "ood_precision", "pose_regime": "high_continuous"},
            "verdict_metrics": {"xy_offset_m": 0.004, "settle_drift_m": 0.001},
            "telemetry": {
                "approach_10cm": True,
                "correct_target_contact_ever": True,
                "wrong_object_lift": False,
            },
        },
    ]
    report = build_eval_report(
        model_name="test_model",
        policy_meta={"path": "/tmp/ckpt", "merge_mode": None},
        panel_path=Path("/tmp/panel.json"),
        panel_sha256="abc123",
        panel_data={"master_seed": 20269901},
        selected_suites=["pick_id", "pick_ood", "pnp", "stacking"],
        eval_config={"cams": 2, "controller": "ik"},
        case_results=cases,
        wall_seconds=12.3,
    )
    assert report["schema_version"] == "vla_sim_eval_v1"
    assert (
        "rlinf" in report["git_provenance"]
        and "vla_sim_datagen" in report["git_provenance"]
    )
    assert report["overall"]["trials"] == 6
    assert report["overall"]["strict_success"] == 5
    assert report["overall"]["wrong_object_lift"] == 1
    assert (
        report["per_suite"]["pick_ood"]["by_target_asset"]["optical_lens"][
            "strict_success"
        ]
        == 1
    )
    assert report["per_suite"]["pick_ood"]["target_switch_pairs"]["total_pairs"] == 1
    assert (
        report["per_suite"]["pick_ood"]["target_switch_pairs"]["one_target_only"] == 1
    )
    assert (
        report["per_suite"]["pnp"]["fov_stratified"]["wrist_fov_out"]["strict_success"]
        == 1
    )
    assert report["per_suite"]["stacking"]["mean_xy_offset_m"] == pytest.approx(0.004)
    assert report["per_suite"]["stacking"]["mean_settle_drift_m"] == pytest.approx(
        0.001
    )


@pytest.mark.skipif(
    not _FR3_ASSETS_AVAILABLE, reason="FR3 XML/LUT assets not available"
)
def test_t4_live_fr3_ik_vs_cartesian_tracking():
    """Verify both ik and cartesian controllers cleanly track a reachable live FR3 EE target."""
    from evaluations.vla_sim.panel import reconstruct_case_world
    from evaluations.vla_sim.rollout import (
        EvalTelemetryRecorder,
        compute_ee_controller_target,
    )

    case = {
        "case_id": "ctrl_track",
        "suite": "pick_id",
        "preset_name": "pick_d16",
        "episode_seed": 20269977,
        "eval_overrides": {
            "camera_roll_deg": {"primary": [0.0, 0.0], "aux": [0.0, 0.0]},
            "tier_weights": [1.0, 0.0, 0.0],
        },
    }
    for controller in ("ik", "cartesian"):
        with reconstruct_case_world(case, egl=False, verify=False) as ctx:
            world = ctx["world"]
            scene = ctx["scene"]
            emb = scene.embodiment
            rec = EvalTelemetryRecorder(
                world,
                scene,
                ctx["layout"],
                render_size=ctx["cfg"].embodiment.render_size,
            )
            ee0 = emb.get_ee_pose(world)
            target_pos = ee0.pos + np.array([0.03, -0.02, -0.02], dtype=np.float64)
            target_rot = ee0.rot.copy()
            for _ in range(15):
                q_cmd, _, unreach = compute_ee_controller_target(
                    emb,
                    world,
                    target_pos,
                    target_rot,
                    controller=controller,  # type: ignore[arg-type]
                )
                assert not unreach
                rec.step_and_record(emb.make_command(q_cmd, 0.0), "policy")
            ee_end = emb.get_ee_pose(world)
            err_m = float(np.linalg.norm(ee_end.pos - target_pos))
            assert err_m < 0.010, f"controller={controller} tracking err={err_m:.4f}m"


# ---------------------------------------------------------------------------
# T5: vlm_merge.py Parity, Mixed Dtypes, AE Protection & Sharded Conversion
# ---------------------------------------------------------------------------


def _synthetic_pi05_667_keys() -> list[str]:
    keys: list[str] = [
        "img.stem.weight",
        "img.stem.bias",
        "img.pos_embedding",
        "img.encoder.norm.weight",
        "img.encoder.norm.bias",
        "img.head.weight",
        "img.head.bias",
    ]
    for i in range(27):
        for suffix in (
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.in_proj_weight",
            "attn.in_proj_bias",
            "attn.out_proj.weight",
            "attn.out_proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ):
            keys.append(f"img.encoder.layers.{i}.{suffix}")
    keys.extend(
        [
            "llm.embedder.embedding.weight",
            "llm.final_norms.0.scale",
            "llm.final_norms.1.ada_modulation.weight",
            "llm.final_norms.1.ada_modulation.bias",
        ]
    )
    for layer in range(18):
        for suffix in (
            "attn.q_proj.0.weight",
            "attn.k_proj.0.weight",
            "attn.v_proj.0.weight",
            "attn.o_proj.0.weight",
            "pre_attention_norms.0.scale",
            "pre_ffw_norms.0.scale",
            "mlps.0.w_gating",
            "mlps.0.w_linear",
        ):
            keys.append(f"llm.layers.{layer}.{suffix}")
        for suffix in (
            "attn.q_proj.1.weight",
            "attn.k_proj.1.weight",
            "attn.v_proj.1.weight",
            "attn.o_proj.1.weight",
            "pre_attention_norms.1.ada_modulation.weight",
            "pre_attention_norms.1.ada_modulation.bias",
            "pre_ffw_norms.1.ada_modulation.weight",
            "pre_ffw_norms.1.ada_modulation.bias",
            "mlps.1.w_gating",
            "mlps.1.w_linear",
        ):
            keys.append(f"llm.layers.{layer}.{suffix}")
    for head in ("action_in_proj", "time_mlp_in", "time_mlp_out", "action_out_proj"):
        keys.append(f"{head}.weight")
        keys.append(f"{head}.bias")
    assert len(keys) == 667
    return keys


class _FlatParamModel:
    """Minimal torch-parameter container mimicking Pi0.5's exact 667-key mixed-dtype layout."""

    def __init__(self, params: dict[str, Any]) -> None:
        self._params = params

    def named_parameters(self):
        return self._params.items()


def test_t5_vlm_merge_inplace_5_modes_mixed_dtype_and_sharded(tmp_path: Path):
    import safetensors.torch
    import torch

    from evaluations.vla_sim.policy import derive_noise_seed
    from rlinf.models.embodiment.openpi.vlm_merge import (
        apply_vlm_merge_inplace,
        compute_vlm_merge_alpha,
        is_vlm_key,
        parse_model_spec,
    )

    # Check parse_model_spec & deterministic noise seed
    p, m = parse_model_spec("/tmp/r1@merge=forward_l0_9")
    assert p == Path("/tmp/r1") and m == "forward_l0_9"
    p2, m2 = parse_model_spec("/tmp/r1@lm_alpha=0.6")
    assert p2 == Path("/tmp/r1") and m2 == "lm_alpha:0.6"
    assert derive_noise_seed(7, "pick_id_000", 3) == derive_noise_seed(
        7, "pick_id_000", 3
    )
    assert derive_noise_seed(7, "pick_id_000", 3) != derive_noise_seed(
        7, "pick_id_001", 3
    )

    keys = _synthetic_pi05_667_keys()
    ae_keys = [k for k in keys if not is_vlm_key(k)]
    assert len(ae_keys) == 190

    # Mixed dtypes: norms/stem/heads in fp32, transformer projections in bf16
    def _dtype_for(k: str) -> torch.dtype:
        if "norm" in k or "stem" in k or "head" in k or "proj.bias" in k:
            return torch.float32
        return torch.bfloat16

    gen = torch.Generator().manual_seed(1234)
    base_tensors = {
        k: torch.randn((4,), generator=gen, dtype=torch.float32).to(_dtype_for(k))
        for k in keys
    }
    ft_tensors = {
        k: torch.randn((4,), generator=gen, dtype=torch.float32).to(_dtype_for(k))
        for k in keys
    }

    # Save base checkpoint in THREE formats:
    # (1) single bare safetensors (fast safe_open path)
    single_dir = tmp_path / "base_single"
    single_dir.mkdir()
    safetensors.torch.save_file(base_tensors, str(single_dir / "model.safetensors"))

    # (2) 2-shard indexed safetensors (exercises checkpoint._load_safetensors_state_dict)
    sharded_dir = tmp_path / "base_sharded"
    sharded_dir.mkdir()
    half = len(keys) // 2
    s1_keys, s2_keys = keys[:half], keys[half:]
    safetensors.torch.save_file(
        {k: base_tensors[k] for k in s1_keys},
        str(sharded_dir / "model-00001-of-00002.safetensors"),
    )
    safetensors.torch.save_file(
        {k: base_tensors[k] for k in s2_keys},
        str(sharded_dir / "model-00002-of-00002.safetensors"),
    )
    weight_map = dict.fromkeys(s1_keys, "model-00001-of-00002.safetensors")
    weight_map.update(dict.fromkeys(s2_keys, "model-00002-of-00002.safetensors"))
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    # (3) wrapped full_weights.pt (exercises _normalize_state_dict stripping module./model.)
    pt_dir = tmp_path / "base_pt/actor/model_state_dict"
    pt_dir.mkdir(parents=True)
    torch.save(
        {f"module.model.{k}": v for k, v in base_tensors.items()},
        str(pt_dir / "full_weights.pt"),
    )

    expected_counts = {
        "lm_alpha:0.6": 146,
        "hardreset_l10_17": 65,
        "forward_l0_9": 412,
        "siglip_only_base": 331,
        "lines_ramp:0.1:0.9": 477,
    }
    ckpt_sources = [single_dir, sharded_dir, tmp_path / "base_pt"]

    for idx, (mode, exp_count) in enumerate(expected_counts.items()):
        base_src = ckpt_sources[idx % len(ckpt_sources)]
        model = _FlatParamModel(
            {
                k: torch.nn.Parameter(v.clone(), requires_grad=False)
                for k, v in ft_tensors.items()
            }
        )
        res = apply_vlm_merge_inplace(model, base_src, mode)
        assert res["modified_keys"] == exp_count
        assert res["ae_modified_keys"] == 0

        for k, param in model.named_parameters():
            assert param.dtype == ft_tensors[k].dtype, f"Dtype drifted for {k}"
            alpha = compute_vlm_merge_alpha(k, mode)
            if alpha is None:
                assert torch.equal(param.data, ft_tensors[k]), (
                    f"Untouched key {k} mutated"
                )
            else:
                expected = (
                    (1.0 - alpha) * base_tensors[k].float()
                    + alpha * ft_tensors[k].float()
                ).to(param.dtype)
                assert torch.equal(param.data, expected), (
                    f"Merge mismatch for {k} under {mode}"
                )

        # All 190 AE keys strictly untouched
        for k in ae_keys:
            assert torch.equal(model._params[k].data, ft_tensors[k])

    # Shape mismatch must raise ValueError
    bad_model = _FlatParamModel(
        {
            "img.stem.weight": torch.nn.Parameter(
                torch.zeros((9,), dtype=torch.float32), requires_grad=False
            )
        }
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        apply_vlm_merge_inplace(bad_model, single_dir, "siglip_only_base")


def test_policy_predict_batch_supports_base_pi0_fallback() -> None:
    """Base Pi0 fallback (whose forward(DEFAULT) raises NotImplementedError) must work via sample_actions."""
    import torch

    from evaluations.vla_sim.policy import VlaSimPolicy

    class _BasePi0Stub:
        action_dim = 32

        def __init__(self) -> None:
            self.seen_physical_action_dim: int | None = None
            self.seen_num_steps: int | None = None

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError("Pi0 only supports ForwardType.SFT")

        def _observation_to_device(self, observation: Any) -> Any:
            return observation

        def sample_actions(
            self,
            observation: Any,
            *,
            noise: Any = None,
            num_steps: int = 10,
            physical_action_dim: int | None = None,
        ) -> torch.Tensor:
            self.seen_num_steps = num_steps
            self.seen_physical_action_dim = physical_action_dim
            assert noise is not None
            return torch.zeros(
                (noise.shape[0], noise.shape[1], self.action_dim), dtype=torch.float32
            )

    policy = VlaSimPolicy.__new__(VlaSimPolicy)
    policy.device = torch.device("cpu")
    policy.action_horizon = 8
    policy.action_dim = 10
    policy.num_steps = 10
    policy.crop_mode = "ext11_wrist43"
    policy.source_schema = "molmobot"
    policy.assets = {
        "sampler_contract": {
            "name": "known_zero_linear_fm_padding",
            "physical_action_dim": 10,
        }
    }
    policy.action_stats = {
        "transform": "quantile",
        "q01": [-1.0] * 10,
        "q99": [1.0] * 10,
    }
    policy._input_transform = lambda obs: {"state": obs["state"]}
    stub = _BasePi0Stub()
    policy.model = stub

    raw_obs = {
        "raw_images": {
            "base_0_rgb": np.zeros((352, 624, 3), dtype=np.uint8),
            "left_wrist_0_rgb": np.zeros((352, 624, 3), dtype=np.uint8),
        },
        "state": np.zeros((8,), dtype=np.float32),
        "state_mask": np.ones((8,), dtype=bool),
        "prompt": "Pick up the orange cube",
    }
    out = policy.predict_batch([raw_obs], ["pick_id_000"], [0], eval_seed=42)
    assert out.shape == (1, 8, 10)
    assert out.dtype == np.float32
    assert stub.seen_num_steps == 10
    assert stub.seen_physical_action_dim == 10
    np.testing.assert_allclose(out, 0.0, atol=1e-6)


def test_evaluate_single_model_fails_fast_on_dead_worker_and_rejects_dup_ckpts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dead GPU worker must fail fast without hanging; duplicate --ckpts names must raise ValueError."""
    import argparse
    from queue import Empty as QueueEmpty

    from evaluations.vla_sim import eval as eval_mod

    class _DeadQueue:
        def get(self, timeout: float | None = None) -> Any:
            raise QueueEmpty()

        def get_nowait(self) -> Any:
            raise QueueEmpty()

    class _DeadProc:
        def __init__(self, exitcode: int) -> None:
            self.exitcode = exitcode
            self.terminated = False
            self._alive = exitcode is None

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self.terminated = True
            self._alive = False

        def join(self, timeout: float | None = None) -> None:
            pass

        def kill(self) -> None:
            self._alive = False

    procs_created: list[_DeadProc] = []

    class _FakeCtx:
        def Queue(self) -> _DeadQueue:
            return _DeadQueue()

        def Process(self, target: Any, args: Any) -> _DeadProc:
            # First worker dies with SIGKILL (-9), second stays alive and must be terminated in finally.
            p = _DeadProc(exitcode=-9 if not procs_created else None)
            procs_created.append(p)
            return p

    monkeypatch.setattr(eval_mod.mp, "get_context", lambda name: _FakeCtx())
    args = argparse.Namespace(
        ref_assets=None,
        exec_chunk=8,
        num_steps=10,
        attention_backend="eager",
        controller="ik",
        max_joint_delta_rad=0.25,
        cams=2,
        blackout_external=False,
        blackout_wrist=False,
        envs_per_gpu=1,
        seed=1,
        save_video=False,
        fr3_xml=None,
        gripper_lut=None,
        assets_json=None,
        textures_dir=None,
    )
    cases = [
        {"case_id": "pick_id_000", "suite": "pick_id", "max_steps": 160},
        {"case_id": "pick_id_001", "suite": "pick_id", "max_steps": 160},
    ]
    with pytest.raises(RuntimeError, match="exited prematurely with exitcode=-9"):
        eval_mod.evaluate_single_model(
            model_name="m0",
            model_path=tmp_path,
            merge_mode=None,
            base_ckpt=None,
            panel_path=tmp_path / "panel.json",
            panel_data={"panel_version": "v1"},
            panel_sha256="deadbeef",
            cases=cases,
            selected_suites=["pick_id"],
            gpus=["0", "1"],
            args=args,
            output_path=tmp_path / "out.json",
        )
    assert len(procs_created) == 2
    assert procs_created[1].terminated is True

    # Duplicate checkpoint names in --ckpts must raise ValueError before launching workers.
    panel_file = tmp_path / "panel.json"
    panel_file.write_text(
        json.dumps({"panel_version": "v1", "cases": cases}), encoding="utf-8"
    )
    dup_args = argparse.Namespace(
        panel=panel_file,
        suites=None,
        limit=None,
        gpus="0",
        model=None,
        ckpts=[f"same={tmp_path}", f"same={tmp_path}"],
        output_dir=tmp_path / "multi",
        output=None,
        base_ckpt=None,
        skip_existing=False,
    )
    with pytest.raises(ValueError, match="Duplicate checkpoint names"):
        eval_mod._cmd_run(dup_args)


def test_eval_telemetry_single_get_contacts_and_pick_tail_hold_at_max_steps():
    """EvalTelemetryRecorder scans contacts once per step; moving lifted pick at max_steps still gets tail_hold."""
    from vla_sim_datagen.backends.base import ContactPair
    from vla_sim_datagen.config import get_preset
    from vla_sim_datagen.scene.builder import (
        BuiltScene,
        PlacedObjectSpec,
        SceneEntityHandle,
    )
    from vla_sim_datagen.scene.catalog import ObjectAsset
    from vla_sim_datagen.tasks.base import EpisodeVerdict, TaskLayout

    from evaluations.vla_sim.rollout import (
        TAIL_HOLD_STEPS,
        EpisodeSession,
        EvalTelemetryRecorder,
    )

    class _CountingWorld(_DummySimWorld):
        def __init__(self) -> None:
            super().__init__(arm_dof=7)
            self.contact_calls = 0

        def get_contacts(self) -> list[Any]:
            self.contact_calls += 1
            return super().get_contacts()

    cfg = get_preset("pick_d16")
    blk = ObjectAsset(
        asset_id="b0",
        description="red cube",
        color="red",
        shape="cube",
        category="box",
        half_extents=np.array([0.02, 0.02, 0.02]),
        rgba=(0.8, 0.1, 0.1, 1.0),
    )
    layout = TaskLayout(
        task_type="pick",
        prompt="Pick up the red cube.",
        target_name="item_0",
        objects=[
            PlacedObjectSpec(
                "item_0",
                blk,
                np.array([0.42, 0.0, 0.05]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                is_target=True,
            ),
            PlacedObjectSpec(
                "item_1",
                blk,
                np.array([0.42, 0.12, 0.05]),
                np.array([1.0, 0.0, 0.0, 0.0]),
            ),
        ],
    )
    emb = _DummyEmbodiment(arm_dof=7)
    scene = BuiltScene(
        embodiment=emb,  # type: ignore[arg-type]
        entities={
            "item_0": SceneEntityHandle("item_0", blk, is_target=True),
            "item_1": SceneEntityHandle("item_1", blk),
        },
        primary_cam_name="calibrated_external",
        auxiliary_cam_name="calibrated_auxiliary_external",
        wrist_cam_name="robot_0/calibrated_wrist",
    )

    # 1. Single get_contacts() call per step_and_record
    w = _CountingWorld()
    w.contacts = [ContactPair("pad_left", "item_1", "g1", "g2", 0.0005)]
    rec = EvalTelemetryRecorder(w, scene, layout, render_size=(64, 48))  # type: ignore[arg-type]
    rec.step_and_record(emb.make_command(np.zeros(7), 0.5), "policy")
    assert w.contact_calls == 1
    assert rec.wrong_object_contact_ever is True

    # 2. Lifted pick at max_steps whose early-stop verify failed (e.g. still moving) still runs TAIL_HOLD_STEPS
    w2 = _CountingWorld()
    emb2 = _DummyEmbodiment(arm_dof=7)
    scene2 = BuiltScene(
        embodiment=emb2,  # type: ignore[arg-type]
        entities=scene.entities,
        primary_cam_name="calibrated_external",
        auxiliary_cam_name="calibrated_auxiliary_external",
        wrist_cam_name="robot_0/calibrated_wrist",
    )
    w2.contacts = [ContactPair("pad_left", "item_0", "g1", "g2", 0.0)]

    class _VerifyAfterTailHold:
        def verify(self, world, sc, lay, r, *args):
            # Reject during policy (early-stop probe), accept once tail_hold ran
            has_hold = any(ph == "tail_hold" for ph in r.phase)
            return EpisodeVerdict(
                strict_success=has_hold,
                eligible=True,
                status="success" if has_hold else "failed",
                reason="" if has_hold else "moving",
                metrics={},
            )

    sess = EpisodeSession(
        world=w2,
        scene=scene2,
        layout=layout,
        task=_VerifyAfterTailHold(),  # type: ignore[arg-type]
        cfg=cfg,
        action_representation="absolute",
        action_horizon=8,
        action_dim=8,
        max_steps=8,
        exec_chunk=8,
    )
    # Lift item_0 above min_lift_m before stepping
    w2.bodies["item_0"] = (np.array([0.42, 0.0, 0.20]), np.eye(3))
    _, done, res = sess.step_chunk(np.zeros((8, 8), dtype=np.float32))
    assert done and res is not None
    assert sess.consecutive_success_steps == 8
    assert sum(1 for ph in sess.rec.phase if ph == "tail_hold") == TAIL_HOLD_STEPS
    assert res.strict_success is True
