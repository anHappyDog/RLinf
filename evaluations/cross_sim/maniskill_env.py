# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""ManiSkill3 (SAPIEN/PhysX) zero-shot Pick-up evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from evaluations.cross_sim.contract import (
    EpisodeMetrics,
    LiftHoldTracker,
    StateMode,
    check_state_bounds,
    compute_panel_sha256,
    decode_d18_ee_local_for_panda,
    encode_panda_targets_to_d18_ee_local,
    make_policy_obs,
    panda_rot_to_d18_rot,
    rotate_camera_info_180,
)

DEFAULT_ASSETS_ROOT = Path("/mnt/public/daibo/datasets/maniskill_assets/carrot")
# Verified inside D18 [q01, q99] on all 8 dims (vs default PickCube j2=+0.401 OOB).
ALIGNED_PANDA_RESET_QPOS = np.array(
    [0.0, -0.25, 0.0, -2.35, 0.0, 2.15, 0.785, 0.04, 0.04], dtype=np.float32
)
CUBE_COLORS: list[tuple[str, list[float]]] = [
    ("red", [0.85, 0.12, 0.12, 1.0]),
    ("green", [0.15, 0.72, 0.20, 1.0]),
    ("blue", [0.15, 0.32, 0.88, 1.0]),
    ("yellow", [0.92, 0.80, 0.12, 1.0]),
    ("orange", [0.95, 0.45, 0.10, 1.0]),
]
NAME_NORMALIZATION = {"zuchinni": "zucchini"}
CONTACT_FORCE_THRESHOLD_N = 0.05
CameraView = Literal["native", "d18_aligned"]
RobotUid = Literal["panda_wristcam", "fr3_robotiq_2f85_wristcam"]
SUPPORTED_ROBOT_UIDS: tuple[RobotUid, ...] = (
    "panda_wristcam",
    "fr3_robotiq_2f85_wristcam",
)
DEFAULT_ROBOT_UID: RobotUid = "panda_wristcam"


def _ensure_robot_registered(robot_uid: RobotUid) -> None:
    if robot_uid not in SUPPORTED_ROBOT_UIDS:
        raise ValueError(
            f"Unsupported ManiSkill robot_uid={robot_uid!r}; expected one of {SUPPORTED_ROBOT_UIDS}"
        )
    if robot_uid == "fr3_robotiq_2f85_wristcam":
        import evaluations.cross_sim.fr3_robotiq_agent  # noqa: F401


def _reset_qpos_for_robot(robot_uid: RobotUid) -> np.ndarray:
    if robot_uid == "panda_wristcam":
        return ALIGNED_PANDA_RESET_QPOS
    if robot_uid == "fr3_robotiq_2f85_wristcam":
        from evaluations.cross_sim.fr3_robotiq_agent import (
            ALIGNED_FR3_ROBOTIQ_RESET_QPOS,
        )

        return ALIGNED_FR3_ROBOTIQ_RESET_QPOS
    raise ValueError(f"Unsupported ManiSkill robot_uid: {robot_uid!r}")


def _wrist_rotate_180_for_env(env) -> bool:
    return bool(getattr(env.unwrapped.agent, "wrist_camera_rotate_180", True))


# D18 calibrated primary camera relative to robot base (config.py:DEFAULT_PRIMARY_CAM2WORLD_CV),
# translated to ManiSkill3 robot base at [-0.615, 0.0, 0.0], with fovy = 2*atan(360/907.59) = 43.3 deg.
D18_ALIGNED_CAM_EYE = (-0.7325, 0.3516, 0.5939)
D18_ALIGNED_CAM_TARGET = (0.0050, -0.1130, 0.1038)
D18_ALIGNED_CAM_FOVY_RAD = 0.7556


def load_daily_object_catalog(
    assets_root: Path = DEFAULT_ASSETS_ROOT,
) -> list[dict[str, Any]]:
    """Load verified graspable daily objects from ``more_carrot/model_db.json``."""
    db_path = assets_root / "more_carrot" / "model_db.json"
    raw_db = json.loads(db_path.read_text(encoding="utf-8"))
    catalog: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for asset_id in sorted(raw_db.keys()):
        entry = raw_db[asset_id]
        scale = float(entry["scales"][0])
        bmin = np.array(entry["bbox"]["min"], dtype=np.float64) * scale
        bmax = np.array(entry["bbox"]["max"], dtype=np.float64) * scale
        dims = bmax - bmin
        min_xy = float(min(dims[0], dims[1]))
        if min_xy > 0.065:
            continue
        asset_dir = assets_root / "more_carrot" / asset_id
        vis = asset_dir / "textured.glb"
        if not vis.is_file():
            vis = asset_dir / "textured.dae"
        col = asset_dir / "collision.obj"
        if not (vis.is_file() and col.is_file()):
            continue
        raw_name = str(entry["name"]).strip()
        clean_name = NAME_NORMALIZATION.get(raw_name.lower(), raw_name)
        if clean_name.lower() in seen_names:
            raise ValueError(f"Duplicate object name {clean_name!r} in catalog")
        seen_names.add(clean_name.lower())
        catalog.append(
            {
                "asset_id": asset_id,
                "name": clean_name,
                "visual_path": str(vis),
                "collision_path": str(col),
                "scale": scale,
                "density": float(entry.get("density", 800.0)),
                "half_height": float(-bmin[2]),
                "dims_xyz": [round(float(x), 4) for x in dims],
            }
        )
    return catalog


def build_maniskill_panel(
    out_path: Path,
    *,
    seed: int = 20261211,
    n_cube: int = 40,
    n_multi: int = 80,
    assets_root: Path = DEFAULT_ASSETS_ROOT,
) -> dict[str, Any]:
    """Build deterministic frozen 120-episode ManiSkill3 Pick-up panel JSON."""
    rng = np.random.default_rng(seed)
    catalog = load_daily_object_catalog(assets_root)
    tex_dir = assets_root / "more_table" / "textures"
    textures = sorted(str(p) for p in tex_dir.glob("*.png"))
    if not textures:
        raise FileNotFoundError(f"No table textures found in {tex_dir}")
    cases: list[dict[str, Any]] = []

    def _sample_xy_list(count: int, min_sep: float = 0.14) -> list[list[float]]:
        pts: list[list[float]] = []
        for _ in range(count):
            for _attempt in range(300):
                xy = [float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.15, 0.15))]
                if all(np.hypot(xy[0] - p[0], xy[1] - p[1]) >= min_sep for p in pts):
                    pts.append(xy)
                    break
            else:
                raise RuntimeError("Failed to sample non-overlapping object placements")
        return pts

    # Cycle shuffled textures to guarantee full texture coverage across the panel.
    tex_cycle: list[str] = []
    while len(tex_cycle) < (n_cube + n_multi):
        perm = rng.permutation(len(textures))
        tex_cycle.extend(textures[int(k)] for k in perm)

    # Subset A: 40 single-cube episodes across varied textures, colors, and lighting.
    for i in range(n_cube):
        color_name, rgba = CUBE_COLORS[i % len(CUBE_COLORS)]
        xy = _sample_xy_list(1)[0]
        cases.append(
            {
                "case_id": f"ms_cube_{i:03d}",
                "suite": "single_cube",
                "seed": int(seed + i),
                "prompt": f"Pick up the {color_name} cube.",
                "table_texture": tex_cycle[i],
                "ambient_rgb": [round(float(x), 3) for x in rng.uniform(0.25, 0.45, 3)],
                "cam_yaw_deg": round(float(rng.uniform(30.0, 45.0)), 2),
                "target_idx": 0,
                "objects": [
                    {
                        "kind": "cube",
                        "name": f"{color_name} cube",
                        "half_size": 0.02,
                        "rgba": rgba,
                        "xy": [round(xy[0], 4), round(xy[1], 4)],
                        "yaw": round(float(rng.uniform(-np.pi, np.pi)), 4),
                    }
                ],
            }
        )

    # Subset B: 80 multi-object real-scanned daily object episodes (2-3 unique-name objects/scene).
    for i in range(n_multi):
        n_obj = int(rng.choice([2, 3]))
        chosen_idx = rng.choice(len(catalog), size=n_obj, replace=False)
        xys = _sample_xy_list(n_obj, min_sep=0.14)
        objs = []
        for j, cidx in enumerate(chosen_idx):
            item = catalog[int(cidx)]
            objs.append(
                {
                    "kind": "mesh",
                    "asset_id": item["asset_id"],
                    "name": item["name"],
                    "visual_path": item["visual_path"],
                    "collision_path": item["collision_path"],
                    "scale": item["scale"],
                    "density": item["density"],
                    "half_height": item["half_height"],
                    "dims_xyz": item["dims_xyz"],
                    "xy": [round(xys[j][0], 4), round(xys[j][1], 4)],
                    "yaw": round(float(rng.uniform(-np.pi, np.pi)), 4),
                }
            )
        target_name = objs[0]["name"]
        cases.append(
            {
                "case_id": f"ms_daily_{i:03d}",
                "suite": "multi_object_daily",
                "seed": int(seed + 1000 + i),
                "prompt": f"Pick up the {target_name}.",
                "table_texture": tex_cycle[n_cube + i],
                "ambient_rgb": [round(float(x), 3) for x in rng.uniform(0.25, 0.45, 3)],
                "cam_yaw_deg": round(float(rng.uniform(30.0, 45.0)), 2),
                "target_idx": 0,
                "objects": objs,
            }
        )

    panel = {
        "schema_version": 2,
        "env": "maniskill3",
        "seed": seed,
        "control_freq_hz": 15,
        "episode_budget_s": 20.0,
        "render_wh": [640, 360],
        "num_cases": len(cases),
        "cases": cases,
    }
    panel["panel_sha256"] = compute_panel_sha256(panel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(panel, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return panel


def _assert_ms_controller_contract(env) -> dict[str, Any]:
    """Assert ManiSkill3 ``pd_ee_pose`` controller matches our adapter contract."""
    ctrls = env.unwrapped.agent.controller.controllers
    arm_cfg = ctrls["arm"].config
    grip_cfg = ctrls["gripper"].config
    if type(ctrls["arm"]).__name__ != "PDEEPoseController":
        raise RuntimeError(
            f"Expected PDEEPoseController, got {type(ctrls['arm']).__name__!r}"
        )
    if arm_cfg.frame != "root_translation:root_aligned_body_rotation":
        raise RuntimeError(f"Unexpected ManiSkill frame={arm_cfg.frame!r}")
    if arm_cfg.use_delta or arm_cfg.normalize_action:
        raise RuntimeError(
            f"Unexpected ManiSkill arm controller flags: use_delta={arm_cfg.use_delta}, "
            f"normalize_action={arm_cfg.normalize_action}"
        )
    if arm_cfg.ee_link != "panda_hand_tcp":
        raise RuntimeError(f"Unexpected ManiSkill ee_link={arm_cfg.ee_link!r}")
    if env.unwrapped.control_freq != 15 or env.unwrapped.sim_freq != 120:
        raise RuntimeError(
            f"Unexpected ManiSkill freqs: control={env.unwrapped.control_freq}, "
            f"sim={env.unwrapped.sim_freq}"
        )
    if not grip_cfg.normalize_action:
        raise RuntimeError(
            "Expected ManiSkill gripper controller normalize_action=True"
        )
    return {
        "arm_controller": type(ctrls["arm"]).__name__,
        "ee_link": arm_cfg.ee_link,
        "frame": arm_cfg.frame,
        "use_delta": arm_cfg.use_delta,
        "normalize_action": arm_cfg.normalize_action,
        "control_freq": env.unwrapped.control_freq,
        "sim_freq": env.unwrapped.sim_freq,
    }


def _make_single_episode_env(
    case: dict[str, Any],
    *,
    camera_view: CameraView = "native",
    robot_uid: RobotUid = DEFAULT_ROBOT_UID,
):
    """Construct a clean single-episode ManiSkill3 SAPIEN/PhysX env for ``case``."""
    _ensure_robot_registered(robot_uid)
    import sapien
    import torch
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.building import actors
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs.types import SimConfig

    if camera_view == "native":
        yaw_rad = float(np.deg2rad(case.get("cam_yaw_deg", 38.0)))
        eye = [0.62 * np.cos(yaw_rad), 0.62 * np.sin(yaw_rad), 0.46]
        cam_pose = sapien_utils.look_at(eye=eye, target=[0.0, 0.0, 0.06])
        ext_cam_cfg = CameraConfig(
            "base_camera", cam_pose, 640, 360, np.deg2rad(52.0), 0.01, 100.0
        )
    elif camera_view == "d18_aligned":
        cam_pose = sapien_utils.look_at(
            eye=list(D18_ALIGNED_CAM_EYE), target=list(D18_ALIGNED_CAM_TARGET)
        )
        ext_cam_cfg = CameraConfig(
            "base_camera", cam_pose, 640, 360, D18_ALIGNED_CAM_FOVY_RAD, 0.01, 100.0
        )
    else:
        raise ValueError(f"Unsupported ManiSkill camera_view: {camera_view!r}")

    class _CasePickEnv(BaseEnv):
        SUPPORTED_ROBOTS = list(SUPPORTED_ROBOT_UIDS)

        @property
        def _default_sensor_configs(self):
            return [ext_cam_cfg]

        @property
        def _default_human_render_camera_configs(self):
            return ext_cam_cfg

        def _load_agent(self, options: dict):
            super()._load_agent(options, sapien.Pose(p=[-0.615, 0.0, 0.0]))

        def _load_lighting(self, options: dict):
            amb = case.get("ambient_rgb", [0.35, 0.35, 0.35])
            self.scene.set_ambient_light(amb)
            self.scene.add_directional_light(
                [0.4, 0.6, -1.0], [1.2, 1.2, 1.2], shadow=True
            )
            self.scene.add_directional_light(
                [-0.4, -0.5, -0.8], [0.5, 0.5, 0.5], shadow=False
            )

        def _load_scene(self, options: dict):
            self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=0.0)
            self.table_scene.build()
            tex_path = case.get("table_texture")
            if tex_path:
                if not Path(tex_path).is_file():
                    raise FileNotFoundError(f"Missing table texture: {tex_path}")
                tex = sapien.render.RenderTexture2D(filename=tex_path)
                for comp in self.table_scene.table._objs[0].components:
                    if isinstance(comp, sapien.render.RenderBodyComponent):
                        for shape in comp.render_shapes:
                            for part in shape.parts:
                                part.material.base_color_texture = tex
                                part.material.roughness = 0.75

            self.obj_actors = []
            self._obj_initial_poses = []
            for idx, spec in enumerate(case["objects"]):
                q = Rotation.from_euler("z", float(spec["yaw"])).as_quat()  # xyzw
                q_wxyz = [q[3], q[0], q[1], q[2]]
                if spec["kind"] == "cube":
                    init_pose = sapien.Pose(
                        p=[
                            spec["xy"][0],
                            spec["xy"][1],
                            float(spec["half_size"]) + 0.002,
                        ],
                        q=q_wxyz,
                    )
                    actor = actors.build_cube(
                        self.scene,
                        half_size=float(spec["half_size"]),
                        color=spec["rgba"],
                        name=f"obj_{idx}",
                        initial_pose=init_pose,
                    )
                else:
                    builder = self.scene.create_actor_builder()
                    sc = [float(spec["scale"])] * 3
                    builder.add_multiple_convex_collisions_from_file(
                        spec["collision_path"], scale=sc, density=float(spec["density"])
                    )
                    builder.add_visual_from_file(spec["visual_path"], scale=sc)
                    z0 = max(0.015, float(spec["half_height"]) + 0.005)
                    init_pose = sapien.Pose(
                        p=[spec["xy"][0], spec["xy"][1], z0],
                        q=q_wxyz,
                    )
                    builder.initial_pose = init_pose
                    actor = builder.build(name=f"obj_{idx}")
                self.obj_actors.append(actor)
                self._obj_initial_poses.append(init_pose)

        def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
            self.table_scene.initialize(env_idx)
            if robot_uid != "panda_wristcam":
                self.agent.robot.set_pose(sapien.Pose([-0.615, 0.0, 0.0]))
            q = torch.tensor(
                _reset_qpos_for_robot(robot_uid), device=self.device
            ).unsqueeze(0)
            self.agent.reset(q)
            zero_vel = torch.zeros(3, dtype=torch.float32, device=self.device)
            for actor, init_pose in zip(self.obj_actors, self._obj_initial_poses):
                actor.set_pose(init_pose)
                actor.set_linear_velocity(zero_vel)
                actor.set_angular_velocity(zero_vel)

        def evaluate(self):
            return {
                "success": torch.zeros(
                    self.num_envs, dtype=torch.bool, device=self.device
                )
            }

    env = _CasePickEnv(
        num_envs=1,
        obs_mode="rgb",
        reward_mode="none",
        control_mode="pd_ee_pose",
        robot_uids=robot_uid,
        sim_config=SimConfig(sim_freq=120, control_freq=15),
        enable_shadow=True,
        sim_backend="cpu",
        sensor_configs={"hand_camera": {"width": 640, "height": 360}},
    )
    try:
        _assert_ms_controller_contract(env)
    except Exception:
        env.close()
        raise
    return env


def _get_ms_tcp_pos(env) -> np.ndarray:
    """Return world-frame TCP position ``[3]`` without rotation or joint readbacks."""
    return env.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy().astype(np.float64)


def _get_ms_state(
    env,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Return (tcp_pos_w, tcp_rot_w, qpos7, grip_width_m, root_pos_w, root_rot_w)."""
    tcp = env.unwrapped.agent.tcp.pose
    p_w = tcp.p[0].detach().cpu().numpy().astype(np.float64)
    q_wxyz = tcp.q[0].detach().cpu().numpy().astype(np.float64)
    r_w = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()

    root = env.unwrapped.agent.robot.pose
    rp_w = root.p[0].detach().cpu().numpy().astype(np.float64)
    rq_wxyz = root.q[0].detach().cpu().numpy().astype(np.float64)
    rr_w = Rotation.from_quat(
        [rq_wxyz[1], rq_wxyz[2], rq_wxyz[3], rq_wxyz[0]]
    ).as_matrix()

    agent = env.unwrapped.agent
    qpos = agent.robot.get_qpos()[0].detach().cpu().numpy().astype(np.float64)
    grip_width = (
        float(agent.get_gripper_width_m())
        if hasattr(agent, "get_gripper_width_m")
        else float(qpos[7] + qpos[8])
    )
    return p_w, r_w, qpos[:7], grip_width, rp_w, rr_w


def _get_ms_ee_pose_base(
    p_cur: np.ndarray,
    r_cur: np.ndarray,
    root_pos_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> dict[str, list[Any]]:
    """Return D18-convention grasp-site pose ``(pos, rot)`` in robot base frame."""
    ee_pos_base = root_rot_w.T @ (np.asarray(p_cur, dtype=np.float64) - root_pos_w)
    ee_rot_base = panda_rot_to_d18_rot(
        root_rot_w.T @ np.asarray(r_cur, dtype=np.float64)
    )
    return {
        "pos": ee_pos_base.tolist(),
        "rot": ee_rot_base.tolist(),
    }


def _get_ms_camera_info(
    obs: dict[str, Any],
    root_pos_w: np.ndarray,
    root_rot_w: np.ndarray,
    width: int,
    height: int,
    *,
    wrist_width: int | None = None,
    wrist_height: int | None = None,
    rotate_wrist_180: bool = True,
) -> dict[str, dict[str, Any]]:
    """Extract robot-base OpenCV extrinsics and intrinsics for ManiSkill cameras."""
    world_to_base = np.eye(4, dtype=np.float64)
    world_to_base[:3, :3] = root_rot_w.T
    world_to_base[:3, 3] = -root_rot_w.T @ root_pos_w

    def _build_entry(cam_key: str, w: int, h: int) -> dict[str, Any]:
        sp = obs["sensor_param"][cam_key]
        cam2world_gl = sp["cam2world_gl"][0].detach().cpu().numpy().astype(np.float64)
        intrinsic = sp["intrinsic_cv"][0].detach().cpu().numpy().astype(np.float64)
        cam2world_cv = cam2world_gl.copy()
        cam2world_cv[:3, :3] = cam2world_gl[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        cam2base_cv = world_to_base @ cam2world_cv
        return {
            "cam2base_cv": cam2base_cv.tolist(),
            "intrinsics": [
                float(intrinsic[0, 0]),
                float(intrinsic[1, 1]),
                float(intrinsic[0, 2]),
                float(intrinsic[1, 2]),
            ],
            "image_size": [int(w), int(h)],
        }

    info: dict[str, dict[str, Any]] = {
        "base_0_rgb": _build_entry("base_camera", width, height)
    }
    if "hand_camera" in obs.get("sensor_param", {}):
        w_w = int(width if wrist_width is None else wrist_width)
        w_h = int(height if wrist_height is None else wrist_height)
        wri_entry = _build_entry("hand_camera", w_w, w_h)
        if rotate_wrist_180:
            wri_entry = rotate_camera_info_180(wri_entry)
        info["left_wrist_0_rgb"] = wri_entry
    return info


def _check_ms_finger_contact(env, target_actor) -> bool:
    """Verify real PhysX bilateral finger contact force (> 0.05 N on both fingers)."""
    import torch

    agent = env.unwrapped.agent
    scene = env.unwrapped.scene
    l_f = float(
        torch.linalg.norm(
            scene.get_pairwise_contact_forces(agent.finger1_link, target_actor), dim=1
        )[0].item()
    )
    r_f = float(
        torch.linalg.norm(
            scene.get_pairwise_contact_forces(agent.finger2_link, target_actor), dim=1
        )[0].item()
    )
    return (l_f > CONTACT_FORCE_THRESHOLD_N) and (r_f > CONTACT_FORCE_THRESHOLD_N)


def _world_pose_to_ms_action(
    target_pos_w: np.ndarray,
    target_rot_w: np.ndarray,
    grip_closedness: float,
    root_pos_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> np.ndarray:
    """Convert world Panda TCP target pose to ManiSkill ``pd_ee_pose`` base-frame action."""
    p_base = root_rot_w.T @ (target_pos_w - root_pos_w)
    r_base = root_rot_w.T @ target_rot_w
    euler_xyz = Rotation.from_matrix(r_base).as_euler("XYZ", degrees=False)
    # Continuous normalized gripper target: closedness 0 -> +1 (open), 1 -> -1 (closed)
    grip_cmd = float(1.0 - 2.0 * np.clip(float(grip_closedness), 0.0, 1.0))
    return np.concatenate([p_base, euler_xyz, [grip_cmd]]).astype(np.float32)


def settle_maniskill_env(
    env,
    *,
    settle_steps: int = 10,
    skip_intermediate_renders: bool = True,
) -> dict[str, Any]:
    """Run standardized reset settling while holding initial Panda TCP open."""
    p0, r0, _, _, rp_w, rr_w = _get_ms_state(env)
    hold_act = _world_pose_to_ms_action(p0, r0, 0.0, rp_w, rr_w)
    n_settle = max(0, int(settle_steps))
    orig_obs_mode = getattr(env.unwrapped, "_obs_mode", None)
    if n_settle == 0:
        return env.unwrapped.get_obs()
    obs = None
    try:
        for s_i in range(n_settle):
            if skip_intermediate_renders and orig_obs_mode is not None:
                env.unwrapped._obs_mode = (
                    orig_obs_mode if s_i == n_settle - 1 else "none"
                )
            obs, _, _, _, _ = env.step(hold_act)
    finally:
        if orig_obs_mode is not None:
            env.unwrapped._obs_mode = orig_obs_mode
    return obs


def run_maniskill_tracking_gate(
    sample_case: dict[str, Any],
    *,
    robot_uid: RobotUid = DEFAULT_ROBOT_UID,
) -> dict[str, Any]:
    """Deterministic injected-action tracking gate (no VLM) verifying frames & controller."""
    env = _make_single_episode_env(sample_case, robot_uid=robot_uid)
    try:
        ctrl_info = _assert_ms_controller_contract(env)
        env.reset(seed=int(sample_case["seed"]))
        settle_maniskill_env(env)
        results: list[dict[str, Any]] = []

        # Test signed D18-local translations, local pitch (non-commuting with R_z(+90)),
        # local yaw, and decoded gripper close/open against INDEPENDENT analytical world targets.
        probes = [
            ("d18_+x_40mm", np.array([0.04, 0.0, 0.0]), "z", 0.0, 0.0),
            ("d18_-x_40mm", np.array([-0.04, 0.0, 0.0]), "z", 0.0, 0.0),
            ("d18_+y_40mm", np.array([0.0, 0.04, 0.0]), "z", 0.0, 0.0),
            ("d18_-y_40mm", np.array([0.0, -0.04, 0.0]), "z", 0.0, 0.0),
            ("d18_+z_down_40mm", np.array([0.0, 0.0, 0.04]), "z", 0.0, 0.0),
            ("d18_-z_up_40mm", np.array([0.0, 0.0, -0.04]), "z", 0.0, 0.0),
            ("d18_pitch_x_+12deg", np.zeros(3), "x", np.deg2rad(12.0), 0.0),
            ("d18_pitch_x_-12deg", np.zeros(3), "x", np.deg2rad(-12.0), 0.0),
            ("d18_yaw_+20deg", np.zeros(3), "z", np.deg2rad(20.0), 0.0),
            ("grip_close", np.zeros(3), "z", 0.0, 1.0),
            ("grip_open", np.zeros(3), "z", 0.0, 0.0),
        ]
        all_ok = True
        c_mat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        for name, dp_d18, rot_axis, rot_rad, grip in probes:
            p0, r0, q0, _, rp_w, rr_w = _get_ms_state(env)
            r_wd0 = r0 @ c_mat
            exp_p = p0 + r_wd0 @ dp_d18
            dr_full = Rotation.from_euler(rot_axis, rot_rad).as_matrix()
            exp_r = r_wd0 @ dr_full @ c_mat.T

            raw = np.zeros((8, 10), dtype=np.float32)
            for k in range(8):
                frac = (k + 1) / 8.0
                raw[k, 0:3] = dp_d18 * frac
                dr = Rotation.from_euler(rot_axis, rot_rad * frac).as_matrix()
                raw[k, 3:9] = np.concatenate([dr[:, 0], dr[:, 1]])
                raw[k, 9] = grip
            dec = decode_d18_ee_local_for_panda(
                raw, anchor_panda_pos=p0, anchor_panda_rot=r0, anchor_qpos=q0
            )
            assert dec.target_positions is not None and dec.target_rotations is not None
            for k in range(8):
                act = _world_pose_to_ms_action(
                    dec.target_positions[k],
                    dec.target_rotations[k],
                    float(dec.gripper_closedness[k]),
                    rp_w,
                    rr_w,
                )
                env.step(act)
            p_replan, _, _, _, _, _ = _get_ms_state(env)
            replan_err_mm = float(np.linalg.norm(p_replan - exp_p) * 1000.0)
            for _ in range(4):
                env.step(act)
            p1, r1, _, gw1, _, _ = _get_ms_state(env)
            pos_err_mm = float(np.linalg.norm(p1 - exp_p) * 1000.0)
            rot_err_deg = float(
                np.rad2deg(
                    np.linalg.norm(Rotation.from_matrix(exp_r @ r1.T).as_rotvec())
                )
            )
            if name == "grip_close":
                ok = gw1 < 0.015
            elif name == "grip_open":
                ok = gw1 > 0.070
            else:
                ok = pos_err_mm < 10.0 and rot_err_deg < 5.0
            all_ok = all_ok and ok
            results.append(
                {
                    "probe": name,
                    "replan_err_mm": round(replan_err_mm, 2),
                    "pos_err_mm": round(pos_err_mm, 2),
                    "rot_err_deg": round(rot_err_deg, 2),
                    "grip_width_mm": round(gw1 * 1000.0, 2),
                    "passed": ok,
                }
            )
        return {
            "passed": all_ok,
            "robot_uid": robot_uid,
            "controller": ctrl_info,
            "probes": results,
        }
    finally:
        env.close()


def _oracle_chunk_for_target(
    tcp_pos_w: np.ndarray,
    tcp_rot_w: np.ndarray,
    target_pos_w: np.ndarray,
    target_rot_w: np.ndarray,
    dims_xyz: list[float] | None,
    phase: list[str],
    in_contact: bool,
) -> np.ndarray:
    """Geometry-aware top-down Pick-up oracle emitting D18 ``ee_local_delta_pose6d`` (8, 10)."""
    # Align Panda gripper closing axis (local y) with the object's narrower XY axis.
    obj_yaw = float(Rotation.from_matrix(target_rot_w).as_euler("zyx")[0])
    grasp_yaw = obj_yaw
    if dims_xyz is not None and dims_xyz[0] < dims_xyz[1]:
        grasp_yaw += np.pi / 2.0
    # Wrap yaw into [-pi/2, pi/2] to keep wrist joint inside D18 comfort zone
    grasp_yaw = float(((grasp_yaw + np.pi / 2.0) % np.pi) - np.pi / 2.0)
    grasp_rot = Rotation.from_euler("z", grasp_yaw).as_matrix() @ np.diag(
        [1.0, -1.0, -1.0]
    )

    xy_err = float(np.linalg.norm(tcp_pos_w[:2] - target_pos_w[:2]))
    z_grasp = max(0.010, float(target_pos_w[2]) + 0.002)
    z_err = float(tcp_pos_w[2] - z_grasp)

    if phase[0] == "approach":
        goal = np.array([target_pos_w[0], target_pos_w[1], target_pos_w[2] + 0.09])
        grip = 0.0
        if xy_err < 0.015 and tcp_pos_w[2] < target_pos_w[2] + 0.12:
            phase[0] = "descend"
    elif phase[0] == "descend":
        goal = np.array([target_pos_w[0], target_pos_w[1], z_grasp])
        grip = 0.0
        if xy_err < 0.015 and abs(z_err) < 0.015:
            phase[0] = "close"
    elif phase[0] == "close":
        goal = np.array([target_pos_w[0], target_pos_w[1], z_grasp])
        grip = 1.0
        phase[0] = "close_hold" if not in_contact else "lift"
    elif phase[0] == "close_hold":
        goal = np.array([target_pos_w[0], target_pos_w[1], z_grasp])
        grip = 1.0
        phase[0] = "lift"
    else:
        goal = np.array([target_pos_w[0], target_pos_w[1], target_pos_w[2] + 0.16])
        grip = 1.0

    step_cap = 0.025
    pts = []
    cur = tcp_pos_w.copy()
    for _ in range(8):
        rem = goal - cur
        d = float(np.linalg.norm(rem))
        cur = cur + rem * (step_cap / d) if d > step_cap else goal.copy()
        pts.append(cur.copy())
    rots = np.repeat(grasp_rot[None, :, :], 8, axis=0)
    grips = np.full((8,), grip, dtype=np.float64)
    return encode_panda_targets_to_d18_ee_local(
        np.stack(pts, axis=0),
        rots,
        grips,
        anchor_panda_pos=tcp_pos_w,
        anchor_panda_rot=tcp_rot_w,
    )


def run_maniskill_episode(
    case: dict[str, Any],
    *,
    policy: Any | None = None,
    oracle: bool = False,
    state_mode: StateMode = "real_qpos",
    camera_view: CameraView = "native",
    robot_uid: RobotUid = DEFAULT_ROBOT_UID,
    max_steps: int = 300,
    eval_seed: int = 0,
    capture_frames: bool = False,
) -> tuple[EpisodeMetrics, dict[str, Any], list[np.ndarray]]:
    """Run one frozen ManiSkill3 Pick-up episode (20 s @ 15 Hz = 300 steps)."""
    env = None
    frames: list[np.ndarray] = []
    bounds_info: dict[str, Any] = {"in_bounds": False, "oob_dims": [], "state8": []}
    tracker: LiftHoldTracker | None = None
    err_msg: str | None = None
    try:
        env = _make_single_episode_env(
            case, camera_view=camera_view, robot_uid=robot_uid
        )
        rotate_wrist = _wrist_rotate_180_for_env(env)
        env.reset(seed=int(case["seed"]))
        obs = settle_maniskill_env(env, settle_steps=10)

        _, _, q0, gw0, _, _ = _get_ms_state(env)
        bounds_info = check_state_bounds(np.append(q0, gw0))
        target_spec = case["objects"][int(case["target_idx"])]
        target_dims = target_spec.get("dims_xyz")
        target_actor = env.unwrapped.obj_actors[int(case["target_idx"])]
        init_t_z = float(target_actor.pose.p[0, 2].item())
        distractors = {
            f"obj_{j}": env.unwrapped.obj_actors[j]
            for j in range(len(env.unwrapped.obj_actors))
            if j != int(case["target_idx"])
        }
        init_d_z = {k: float(a.pose.p[0, 2].item()) for k, a in distractors.items()}

        tracker = LiftHoldTracker(
            initial_target_z=init_t_z,
            initial_distractor_z=init_d_z,
            control_freq_hz=15.0,
        )
        oracle_phase = ["approach"]
        step = 0
        gen_idx = 0
        last_contact = False

        orig_obs_mode = getattr(env.unwrapped, "_obs_mode", None)
        while step < max_steps:
            p_cur, r_cur, q_cur, gw_cur, rp_w, rr_w = _get_ms_state(env)
            t_pose = target_actor.pose
            t_pos = t_pose.p[0].detach().cpu().numpy().astype(np.float64)
            tq_wxyz = t_pose.q[0].detach().cpu().numpy().astype(np.float64)
            t_rot = Rotation.from_quat(
                [tq_wxyz[1], tq_wxyz[2], tq_wxyz[3], tq_wxyz[0]]
            ).as_matrix()
            ext_rgb = obs["sensor_data"]["base_camera"]["rgb"][0].detach().cpu().numpy()
            wri_rgb = obs["sensor_data"]["hand_camera"]["rgb"][0].detach().cpu().numpy()

            if oracle:
                raw_chunk = _oracle_chunk_for_target(
                    p_cur, r_cur, t_pos, t_rot, target_dims, oracle_phase, last_contact
                )
            else:
                assert policy is not None
                camera_info = _get_ms_camera_info(
                    obs,
                    rp_w,
                    rr_w,
                    int(ext_rgb.shape[1]),
                    int(ext_rgb.shape[0]),
                    wrist_width=int(wri_rgb.shape[1]),
                    wrist_height=int(wri_rgb.shape[0]),
                    rotate_wrist_180=rotate_wrist,
                )
                p_obs = make_policy_obs(
                    ext_rgb,
                    wri_rgb,
                    prompt=case["prompt"],
                    joint_qpos7=q_cur,
                    gripper_width_m=gw_cur,
                    state_mode=state_mode,
                    rotate_wrist_180=rotate_wrist,
                    camera_info=camera_info,
                    ee_pose_base=_get_ms_ee_pose_base(p_cur, r_cur, rp_w, rr_w),
                )
                raw_chunk = policy.predict_batch(
                    [p_obs], [case["case_id"]], [gen_idx], eval_seed=eval_seed
                )[0]
            gen_idx += 1

            decoded = decode_d18_ee_local_for_panda(
                raw_chunk,
                anchor_panda_pos=p_cur,
                anchor_panda_rot=r_cur,
                anchor_qpos=q_cur,
                expected_horizon=8,
            )
            assert (
                decoded.target_positions is not None
                and decoded.target_rotations is not None
            )
            rem_steps = min(8, max_steps - step)
            for k in range(rem_steps):
                need_render = (k == rem_steps - 1) or (
                    capture_frames and ((step + 1) % 2 == 0)
                )
                if orig_obs_mode is not None:
                    env.unwrapped._obs_mode = orig_obs_mode if need_render else "none"
                act = _world_pose_to_ms_action(
                    decoded.target_positions[k],
                    decoded.target_rotations[k],
                    float(decoded.gripper_closedness[k]),
                    rp_w,
                    rr_w,
                )
                obs, _, _, _, _ = env.step(act)
                step += 1

                p_now = _get_ms_tcp_pos(env)
                t_now = target_actor.pose.p[0].detach().cpu().numpy().astype(np.float64)
                d_now = {
                    k_d: a.pose.p[0].detach().cpu().numpy().astype(np.float64)
                    for k_d, a in distractors.items()
                }
                last_contact = _check_ms_finger_contact(env, target_actor)
                if capture_frames and (step % 2 == 0):
                    e_f = (
                        obs["sensor_data"]["base_camera"]["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    w_f = (
                        obs["sensor_data"]["hand_camera"]["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    if rotate_wrist:
                        w_f = w_f[::-1, ::-1]
                    frames.append(np.concatenate([e_f, w_f], axis=1))

                if tracker.update(
                    tcp_pos=p_now,
                    target_pos=t_now,
                    distractor_positions=d_now,
                    target_in_contact=last_contact,
                ):
                    break
            if tracker.strict_success:
                break
    except Exception as exc:
        err_msg = f"runtime_error:{type(exc).__name__}:{exc}"
    finally:
        if env is not None:
            if "orig_obs_mode" in locals() and orig_obs_mode is not None:
                env.unwrapped._obs_mode = orig_obs_mode
            env.close()

    if tracker is None:
        tracker = LiftHoldTracker(
            initial_target_z=0.0, initial_distractor_z={}, control_freq_hz=15.0
        )
    metrics = tracker.finalize(sim_or_policy_error=err_msg)
    meta = {
        "case_id": case["case_id"],
        "suite": case["suite"],
        "prompt": case["prompt"],
        "camera_view": camera_view,
        "robot_uid": robot_uid,
        "state_bounds": bounds_info,
    }
    return metrics, meta, frames
