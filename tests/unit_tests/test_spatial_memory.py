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

"""Unit tests for motion-time 3D spatial memory in GeoExpert closed-loop eval."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluations.cross_sim.eval_three_module_closed_loop import (
    GeoActionRunner,
    GeoExpertRunner,
    MultiModalFrame,
    ThreeModuleBundle,
    ThreeModuleEvalConfig,
    VlmGrounder,
    VlmTriggerController,
    _run_geo_action_chunk_loop,
    build_report,
    parse_args,
)
from evaluations.cross_sim.spatial_memory import (
    BaseFrameVoxelMemory,
    SpatialKeyframe,
    SpatialKeyframeCache,
)
from examples.sft.build_geo_action_shards import se3_inv
from examples.sft.train_3d_expert import save_checkpoint as save_geo_expert_checkpoint
from examples.sft.train_geo_action import WeightEma, save_geo_action_checkpoint
from rlinf.models.embodiment.geo_action import GeoActionConfig, GeoActionPolicy
from rlinf.models.embodiment.geo_expert import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    GeoExpert,
    GeoExpertConfig,
    VoxelGrid,
    get_normal_codebook,
)

_TINY_DINOV2_CFG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mlp_ratio": 2,
    "patch_size": 14,
    "image_size": 56,
}


def _pose(
    pos: tuple[float, float, float],
    rot_y_deg: float = 0.0,
    rot_z_deg: float = 0.0,
) -> np.ndarray:
    """Build a 4x4 SE(3) cam2base_cv matrix with optical +Z axis rotated cleanly."""
    ay = math.radians(rot_y_deg)
    az = math.radians(rot_z_deg)
    ry = np.array(
        [
            [math.cos(ay), 0.0, math.sin(ay)],
            [0.0, 1.0, 0.0],
            [-math.sin(ay), 0.0, math.cos(ay)],
        ],
        dtype=np.float64,
    )
    rz = np.array(
        [
            [math.cos(az), -math.sin(az), 0.0],
            [math.sin(az), math.cos(az), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rz @ ry
    mat[:3, 3] = np.asarray(pos, dtype=np.float64)
    return mat


def _dummy_desc(val: float = 1.0) -> torch.Tensor:
    return torch.full((1, 1, 16, 14, 14), float(val), dtype=torch.float32)


def _make_lookat_ee2cam(cam_pos_ee: list[float], target_ee: list[float]) -> np.ndarray:
    cam = np.asarray(cam_pos_ee, dtype=np.float64)
    tgt = np.asarray(target_ee, dtype=np.float64)
    z_ax = tgt - cam
    z_ax /= np.linalg.norm(z_ax)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_ax, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot_c2e = np.column_stack((x_ax, y_ax, z_ax))
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot_c2e.T.astype(np.float32)
    mat[:3, 3] = (-(rot_c2e.T @ cam)).astype(np.float32)
    return mat


def _tiny_geo_expert_ckpt(tmp_path: Path, step: int = 2000) -> Path:
    cfg = GeoExpertConfig(
        grid_origin=(-0.10, -0.10, 0.02),
        voxel_size=0.0125,
        grid_dims=(16, 16, 16),
        desc_channels=16,
        desc_groups=4,
        lateral_channels=(16, 32, 32),
        unet_channels=(16, 32, 64, 64),
        dinov2_config=dict(_TINY_DINOV2_CFG),
        freeze_dinov2=True,
    )
    torch.manual_seed(7)
    model = GeoExpert(cfg, load_pretrained=False)
    with torch.no_grad():
        model.unet.occ_head.bias[OCC_SURFACE] = 2.0
    return save_geo_expert_checkpoint(tmp_path / "geo_expert_run", step, model, cfg)


def _tiny_geo_action_ckpt(tmp_path: Path, step: int = 5000) -> Path:
    cfg = GeoActionConfig(
        dim=64,
        heads=4,
        mlp_ratio=2.0,
        num_anchors=16,
        knn_k=8,
        point_layers=2,
        scene_fusion_layers=1,
        dec_layers=2,
        grid_out_size=(2, 2, 2),
        num_rays=0,
        state_dim=5,
        num_t_samples=4,
    )
    torch.manual_seed(13)
    model = GeoActionPolicy(cfg)
    with torch.no_grad():
        model.action_out_proj.weight.normal_(0.0, 0.05)
        model.action_out_proj.bias.copy_(
            torch.tensor([0.01, -0.01, 0.02, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3])
        )
    ema = WeightEma(model, decay=0.99)
    return save_geo_action_checkpoint(
        tmp_path / "geo_action_run", step, model, cfg, ema=ema, phase=2
    )


def test_keyframe_cache_parallax_angle_multikf_and_gripper_flush() -> None:
    """SpatialKeyframeCache handles parallax scoring, view angle, multi_kf spacing, and anti-ghosting."""
    intr = np.array([56.0, 56.0, 28.0, 28.0], dtype=np.float32)
    cache = SpatialKeyframeCache()

    # Push keyframes at diverse baselines relative to cur=(0.10, 0.0, 0.0).
    assert cache.maybe_push(1, _pose((0.03, 0.0, 0.0)), intr, (56, 56), _dummy_desc(1))
    # Near-duplicate (< 1.5 cm, < 6 deg) must be skipped.
    assert not cache.maybe_push(
        2, _pose((0.035, 0.0, 0.0)), intr, (56, 56), _dummy_desc(2)
    )
    # Pure rotation >= 6 deg should be stored even without translation.
    assert cache.maybe_push(
        3, _pose((0.03, 0.0, 0.0), rot_y_deg=10.0), intr, (56, 56), _dummy_desc(3)
    )
    # Hover frame only 0.4 cm from cur=(0.10, 0.0, 0.0).
    assert cache.maybe_push(5, _pose((0.096, 0.0, 0.0)), intr, (56, 56), _dummy_desc(5))
    # Rejected >45 deg view angle even though baseline is exactly 7 cm.
    assert cache.maybe_push(
        6, _pose((0.03, 0.0, 0.0), rot_y_deg=60.0), intr, (56, 56), _dummy_desc(6)
    )

    cur = _pose((0.10, 0.0, 0.0))
    sel = cache.select(cur, step_idx=7, max_selected=1)
    assert len(sel) == 1
    # Step 3 is 7 cm away with cos(10 deg)=0.985 >= 0.70 and fresher than step 1.
    assert sel[0].step_idx == 3

    # Verify >45 deg frame is strictly rejected when it is the only frame in buffer.
    angle_cache = SpatialKeyframeCache()
    angle_cache.maybe_push(
        0, _pose((0.03, 0.0, 0.0), rot_y_deg=60.0), intr, (56, 56), _dummy_desc()
    )
    assert angle_cache.select(cur, step_idx=1, max_selected=1) == []

    # Verify fallback to largest baseline when all frames are < 1.5 cm.
    hover_cache = SpatialKeyframeCache()
    hover_cache.maybe_push(0, _pose((0.092, 0.0, 0.0)), intr, (56, 56), _dummy_desc(0))
    hover_cache.min_store_dist_m = 0.001
    hover_cache.maybe_push(1, _pose((0.096, 0.0, 0.0)), intr, (56, 56), _dummy_desc(1))
    fb = hover_cache.select(cur, step_idx=2, max_selected=1)
    assert len(fb) == 1 and fb[0].step_idx == 0

    # Verify multi_kf enforces >= 4 cm pairwise spacing (and from cur) + b <= 25 cm.
    mk = SpatialKeyframeCache()
    positions = [
        (0, (0.03, 0.0, 0.0)),  # b=7 cm (best first pick)
        (1, (0.045, 0.0, 0.0)),  # 1.5 cm from step 0 -> must be skipped!
        (2, (0.03, 0.06, 0.0)),  # 6 cm from step 0, b=9.2 cm from cur -> valid 2nd!
        (3, (0.03, -0.06, 0.0)),  # 6 cm from step 0, 12 cm from step 2 -> valid 3rd!
        (4, (0.45, 0.0, 0.0)),  # b=35 cm > 25 cm -> rejected!
        (5, (0.08, 0.0, 0.0)),  # b=2 cm < 4 cm from cur -> rejected for extra picks!
    ]
    for s_idx, pos in positions:
        mk.maybe_push(s_idx, _pose(pos), intr, (56, 56), _dummy_desc(float(s_idx)))
    chosen = mk.select(cur, step_idx=8, max_selected=3)
    assert len(chosen) == 3
    chosen_ids = {k.step_idx for k in chosen}
    assert chosen_ids == {0, 2, 3}
    for i, ka in enumerate(chosen):
        assert np.linalg.norm(ka.cam2base_cv[:3, 3] - cur[:3, 3]) <= 0.25 + 1e-6
        for kb in chosen[i + 1 :]:
            assert (
                np.linalg.norm(ka.cam2base_cv[:3, 3] - kb.cam2base_cv[:3, 3])
                >= 0.04 - 1e-6
            )

    # Verify gripper-close anti-ghosting clears pre-grasp frames and tightens closed age.
    mk.on_gripper_state(0.95)
    assert len(mk) > 0
    mk.on_gripper_state(0.50)  # Open -> closed transition flushes buffer.
    assert len(mk) == 0
    # While closed, only keyframes within closed_max_age=3 are selectable.
    mk.maybe_push(10, _pose((0.03, 0.0, 0.0)), intr, (56, 56), _dummy_desc(10))
    mk.on_gripper_state(0.40)  # Stays closed -> does not flush newly added frame.
    assert len(mk.select(cur, step_idx=13, max_selected=1)) == 1
    assert mk.select(cur, step_idx=14, max_selected=1) == []


def test_forward_volume_with_cache_exact_numerical_equivalence(tmp_path: Path) -> None:
    """Cached-descriptor 3-view forward matches raw 3-RGB forward_volume within <1e-4 in fp32."""
    ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    runner = GeoExpertRunner(ckpt, device="cpu", precision="fp32")

    h, w = 56, 56
    rng = np.random.default_rng(123)
    rgb_ext = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    rgb_wri_t = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    rgb_wri_k = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)

    intr_ext = np.array([56.0, 56.0, 28.0, 28.0], dtype=np.float32)
    intr_wri = np.array([54.0, 54.0, 27.0, 29.0], dtype=np.float32)

    t_ee_k = _pose((0.40, -0.05, 0.30), rot_z_deg=15.0)
    t_ee_t = _pose((0.46, 0.01, 0.28), rot_z_deg=25.0)

    ec_ext_t = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12])
    ec_wri_live = _make_lookat_ee2cam([-0.02, 0.0, -0.18], [0.0, 0.0, 0.12])
    cam2base_wri_k = t_ee_k @ se3_inv(ec_wri_live.astype(np.float64))
    ec_wri_k_at_t = (se3_inv(cam2base_wri_k) @ t_ee_t).astype(np.float32)

    # Step k: obtain cached wrist descriptor via forward_volume_with_cache (no cached kfs).
    _, wri_k_desc, _ = runner.forward_volume_with_cache(
        np.stack((rgb_ext, rgb_wri_k), axis=0),
        np.stack((intr_ext, intr_wri), axis=0),
        np.stack((ec_ext_t, ec_wri_live), axis=0),
        [],
        t_ee_k,
    )
    assert wri_k_desc.shape == (1, 1, 16, h // 4, w // 4)
    kf = SpatialKeyframe(
        step_idx=0,
        cam2base_cv=cam2base_wri_k,
        intrinsics=intr_wri,
        orig_hw=(h, w),
        descriptor=wri_k_desc,
    )

    # Step t: compare raw 3-frame forward_volume vs 2-live + 1-cached forward_volume_with_cache.
    rgb_3 = np.stack((rgb_ext, rgb_wri_t, rgb_wri_k), axis=0)
    intr_3 = np.stack((intr_ext, intr_wri, intr_wri), axis=0)
    ec_3 = np.stack((ec_ext_t, ec_wri_live, ec_wri_k_at_t), axis=0)
    preds_raw, _ = runner.forward_volume(rgb_3, intr_3, ec_3)

    preds_cached, wri_t_desc, lat_ms = runner.forward_volume_with_cache(
        np.stack((rgb_ext, rgb_wri_t), axis=0),
        np.stack((intr_ext, intr_wri), axis=0),
        np.stack((ec_ext_t, ec_wri_live), axis=0),
        [kf],
        t_ee_t,
    )
    assert lat_ms >= 0.0
    assert wri_t_desc.shape == (1, 1, 16, h // 4, w // 4)
    for key in ("occ_logits", "subcell_offset", "normal_ee"):
        diff = (preds_raw[key].float() - preds_cached[key].float()).abs().max().item()
        assert diff < 1e-4, f"{key} max_abs_diff={diff:.6e} exceeded 1e-4"


def test_base_frame_voxel_memory_accumulation_carving_and_grasp_decay() -> None:
    """BaseFrameVoxelMemory preserves rotated/translated surfaces, carves free space, and decays near TCP."""
    grid = VoxelGrid(origin=(-0.04, -0.04, 0.0), voxel_size=0.005, dims=(16, 16, 16))
    mem = BaseFrameVoxelMemory(voxel_size=0.005, dims=(96, 96, 96))

    def _make_preds(
        occ_class: int = OCC_UNKNOWN,
        surf_idx: tuple[int, int, int] | None = None,
        free_idx: tuple[int, int, int] | None = None,
        normal_vec: tuple[float, float, float] = (0.0, 0.0, -1.0),
    ) -> dict[str, torch.Tensor]:
        occ = torch.full((1, 3, 16, 16, 16), -3.0, dtype=torch.float32)
        occ[0, occ_class] = 3.0
        if surf_idx is not None:
            ix, iy, iz = surf_idx
            occ[0, :, ix, iy, iz] = -3.0
            occ[0, OCC_SURFACE, ix, iy, iz] = 3.5
        if free_idx is not None:
            ix, iy, iz = free_idx
            occ[0, :, ix, iy, iz] = -3.0
            occ[0, OCC_FREE, ix, iy, iz] = 3.5
        sub = torch.full((1, 3, 16, 16, 16), 0.125, dtype=torch.float32)
        nrm = torch.zeros((1, 3, 16, 16, 16), dtype=torch.float32)
        nrm[0, 0] = normal_vec[0]
        nrm[0, 1] = normal_vec[1]
        nrm[0, 2] = normal_vec[2]
        return {"occ_logits": occ, "subcell_offset": sub, "normal_ee": nrm}

    # 1) Step 0 at t_ee_0: observe strong surface at EE voxel (10, 8, 8) with normal (1, 0, 0).
    t_ee_0 = _pose((0.40, 0.0, 0.30), rot_z_deg=0.0)
    # Voxel center of (10, 8, 8) in EE: x = -0.04 + 10.5*0.005 = +0.0125, y = +0.0025, z = +0.0425.
    # Base point P = (0.4125, 0.0025, 0.3425), base normal = (1, 0, 0).
    p0 = _make_preds(OCC_UNKNOWN, surf_idx=(10, 8, 8), normal_vec=(1.0, 0.0, 0.0))
    out0 = mem.update_and_readout(
        p0, t_ee_0, grid, grip_open_frac=1.0, baseline_quality=1.0
    )
    assert int(out0["occ_logits"][0, :, 10, 8, 8].argmax().item()) == OCC_SURFACE
    # Unobserved voxels remain identical to current preds; subcell_offset is preserved.
    assert torch.allclose(
        out0["occ_logits"][0, :, 0, 0, 0], p0["occ_logits"][0, :, 0, 0, 0]
    )
    assert torch.equal(out0["subcell_offset"], p0["subcell_offset"])

    # 2) Step 1: translate + rotate EE by +90 deg around Z; current frame sees ONLY unknown!
    # For P = (0.4125, 0.0025, 0.3425) with t_ee_1 at (0.41, 0.0, 0.30) rotated +90 deg around Z:
    # p_ee_1 = R_z(-90) @ (P - ee_p_1) = R_z(-90) @ (0.0025, 0.0025, 0.0425)
    #        = (0.0025, -0.0025, 0.0425) -> voxel idx (8, 7, 8).
    # Base normal (1, 0, 0) rotated into EE_1 -> R_z(-90) @ (1, 0, 0) = (0, -1, 0)!
    t_ee_1 = _pose((0.41, 0.0, 0.30), rot_z_deg=90.0)
    p1_unk = _make_preds(OCC_UNKNOWN)
    out1 = mem.update_and_readout(
        p1_unk, t_ee_1, grid, grip_open_frac=1.0, baseline_quality=1.0
    )
    assert int(out1["occ_logits"][0, :, 8, 7, 8].argmax().item()) == OCC_SURFACE
    nrm_read = out1["normal_ee"][0, :, 8, 7, 8].numpy()
    assert np.allclose(nrm_read, np.array([0.0, -1.0, 0.0]), atol=1e-4)

    # 3) Free-space carving: object moves away -> subsequent frames see FREE at (8, 7, 8).
    p2_free = _make_preds(OCC_UNKNOWN, free_idx=(8, 7, 8))
    out2 = mem.update_and_readout(
        p2_free, t_ee_1, grid, grip_open_frac=1.0, baseline_quality=1.2
    )
    out3 = mem.update_and_readout(
        p2_free, t_ee_1, grid, grip_open_frac=1.0, baseline_quality=1.2
    )
    assert int(out2["occ_logits"][0, :, 8, 7, 8].argmax().item()) == OCC_FREE
    assert int(out3["occ_logits"][0, :, 8, 7, 8].argmax().item()) == OCC_FREE

    # 4) Fast near-TCP decay when gripper closes (<0.75) vs slow far decay.
    mem_g = BaseFrameVoxelMemory(voxel_size=0.005, dims=(128, 128, 128))
    grid_big = VoxelGrid(
        origin=(-0.16, -0.16, 0.0), voxel_size=0.005, dims=(64, 64, 64)
    )
    occ_g = torch.full((1, 3, 64, 64, 64), -3.0, dtype=torch.float32)
    occ_g[0, OCC_UNKNOWN] = 3.0
    # Near voxel (32, 32, 4): center (0.0025, 0.0025, 0.0225) -> dist ~2.3 cm < 10 cm from TCP.
    # Far voxel (60, 32, 40): center (0.1425, 0.0025, 0.2025) -> dist ~24.8 cm > 10 cm from TCP.
    for v_ijk in ((32, 32, 4), (60, 32, 40)):
        occ_g[0, :, v_ijk[0], v_ijk[1], v_ijk[2]] = -3.0
        occ_g[0, OCC_SURFACE, v_ijk[0], v_ijk[1], v_ijk[2]] = 3.5
    preds_g = {
        "occ_logits": occ_g,
        "subcell_offset": torch.zeros_like(occ_g),
        "normal_ee": torch.tensor([0.0, 0.0, -1.0])
        .view(1, 3, 1, 1, 1)
        .expand_as(occ_g)
        .clone(),
    }
    t_ee_g = _pose((0.40, 0.0, 0.30))
    mem_g.update_and_readout(
        preds_g, t_ee_g, grid_big, grip_open_frac=1.0, baseline_quality=1.0
    )

    # Apply 3 unobserved steps with closed gripper (0.45^3 = 0.091 < 0.15 vs 0.92^3 = 0.779 > 0.15).
    unk_g = {
        "occ_logits": torch.full((1, 3, 64, 64, 64), -3.0),
        "subcell_offset": torch.zeros((1, 3, 64, 64, 64)),
        "normal_ee": torch.zeros((1, 3, 64, 64, 64)),
    }
    unk_g["occ_logits"][0, OCC_UNKNOWN] = 3.0
    out_g = unk_g
    for _ in range(3):
        out_g = mem_g.update_and_readout(
            unk_g, t_ee_g, grid_big, grip_open_frac=0.40, baseline_quality=1.0
        )
    # Near-TCP surface has decayed below readout weight -> falls back to OCC_UNKNOWN!
    assert int(out_g["occ_logits"][0, :, 32, 32, 4].argmax().item()) == OCC_UNKNOWN
    # Far static surface persists as OCC_SURFACE!
    assert int(out_g["occ_logits"][0, :, 60, 32, 40].argmax().item()) == OCC_SURFACE


def test_cli_spatial_memory_parsing_and_closed_loop_integration(
    tmp_path: Path,
) -> None:
    """CLI --spatial-memory defaults to 'off' and all spatial memory modes run end-to-end."""
    args_default = parse_args(
        [
            "--env",
            "libero",
            "--suite",
            "libero_spatial",
            "--out-json",
            str(tmp_path / "a.json"),
        ]
    )
    assert args_default.spatial_memory == "off"

    for mode in ("off", "parallax_kf", "multi_kf", "base_occ"):
        args_m = parse_args(
            [
                "--env",
                "libero",
                "--suite",
                "libero_spatial",
                "--spatial-memory",
                mode,
                "--out-json",
                str(tmp_path / f"{mode}.json"),
            ]
        )
        assert args_m.spatial_memory == mode

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--env",
                "libero",
                "--suite",
                "libero_spatial",
                "--spatial-memory",
                "invalid_mode",
                "--out-json",
                str(tmp_path / "bad.json"),
            ]
        )

    # End-to-end closed-loop smoke across parallax_kf, multi_kf, base_occ.
    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000)
    geo_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    act_runner = GeoActionRunner(act_ckpt, device="cpu", precision="fp32")
    codebook = get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)

    h, w = 56, 56
    ee_r = np.diag([1.0, -1.0, -1.0])
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.02, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)

    for mode in ("parallax_kf", "multi_kf", "base_occ"):
        cfg = ThreeModuleEvalConfig(
            env="libero",
            suite="libero_spatial",
            task_suite="libero_spatial",
            geo_source="geo_expert",
            geo_expert_ckpt=geo_ckpt,
            spatial_memory=mode,  # type: ignore[arg-type]
            vlm_source="oracle_mask",
            action_source="geo_action",
            geo_action_ckpt=act_ckpt,
            exec_horizon=4,
            ode_steps=2,
            uncertainty_samples=1,
            max_points=64,
            max_steps=16,
            precision="fp32",
            device="cpu",
        )
        bundle = ThreeModuleBundle(
            cfg=cfg,
            vlm=VlmGrounder(source="oracle_mask"),
            geo_expert=geo_runner,
            geo_action=act_runner,
            grid=geo_runner.grid,
            codebook=codebook,
        )
        step_counter = [0]

        def _get_ee() -> tuple[np.ndarray, np.ndarray]:
            k = step_counter[0]
            return np.array([0.40 + 0.05 * k, 0.0, 0.30], dtype=np.float64), ee_r

        def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
            ee_p, _ = _get_ee()
            t_ee = np.eye(4, dtype=np.float64)
            t_ee[:3, :3] = ee_r
            t_ee[:3, 3] = ee_p
            c2b0 = t_ee @ se3_inv(ec0)
            c2b1 = t_ee @ se3_inv(ec1)
            f0 = MultiModalFrame(
                rgb=np.full((h, w, 3), 120, dtype=np.uint8),
                depth_m=None,
                target_mask=np.ones((h, w), dtype=bool),
                dest_mask=np.zeros((h, w), dtype=bool),
                robot_mask=np.zeros((h, w), dtype=bool),
                intrinsics=(56.0, 56.0, 28.0, 28.0),
                cam2base_cv=c2b0,
            )
            f1 = MultiModalFrame(
                rgb=np.full((h, w, 3), 140, dtype=np.uint8),
                depth_m=None,
                target_mask=np.ones((h, w), dtype=bool),
                dest_mask=np.zeros((h, w), dtype=bool),
                robot_mask=np.zeros((h, w), dtype=bool),
                intrinsics=(56.0, 56.0, 28.0, 28.0),
                cam2base_cv=c2b1,
            )
            return f0, f1

        def _exec(chunk: np.ndarray, h_exec: int) -> tuple[int, bool]:
            step_counter[0] += 1
            return h_exec, False

        trigger = VlmTriggerController(mode="initial_only")
        latencies: dict[str, list[float]] = {
            "geo_ms": [],
            "vlm_ms": [],
            "action_ms": [],
        }
        diag = _run_geo_action_chunk_loop(
            bundle=bundle,
            trigger=trigger,
            prompt="Pick up the mug.",
            case_id=f"sm_{mode}",
            task_intent="pick_d16",
            max_steps=16,
            max_gripper_width_m=0.0868,
            capture_views_fn=_cap,
            get_d18_ee_pose_base_fn=_get_ee,
            get_gripper_width_fn=lambda: 0.085,
            get_fallback_target_base_fn=lambda: np.array([0.45, 0.0, 0.18]),
            get_dest_pos_base_fn=lambda: None,
            execute_chunk_fn=_exec,
            latencies=latencies,
        )
        assert diag["chunks_executed"] == 4
        assert diag["spatial_memory"] == mode
        assert diag["mean_kf_count"] is not None and diag["mean_kf_count"] > 0.0
        assert (
            diag["mean_kf_baseline_cm"] is not None
            and diag["mean_kf_baseline_cm"] >= 4.5
        )
        rep = build_report(cfg, bundle, [])
        assert rep["policy_metadata"]["spatial_memory"] == mode


def test_transverse_baseline_prefers_lateral_over_axial_and_vlm_ablation() -> None:
    """Axial-only motion has zero b_perp; cache must pick lateral keyframe; tight-box works."""
    from evaluations.cross_sim.eval_three_module_closed_loop import (
        _masks_to_tight_boxes,
    )
    from evaluations.cross_sim.spatial_memory import transverse_baseline_m

    cache = SpatialKeyframeCache()
    desc = torch.zeros((1, 1, 4, 2, 2), dtype=torch.float32)
    intr = np.array([100.0, 100.0, 50.0, 50.0], dtype=np.float32)

    cur = np.eye(4, dtype=np.float64)
    # Optical axis is +Z: moving +7cm along Z gives b_perp == 0; moving +6cm along X gives b_perp == 0.06.
    axial_kf = np.eye(4, dtype=np.float64)
    axial_kf[:3, 3] = [0.0, 0.0, -0.07]
    lateral_kf = np.eye(4, dtype=np.float64)
    lateral_kf[:3, 3] = [-0.06, 0.0, 0.0]

    assert transverse_baseline_m(cur, axial_kf) < 1e-9
    assert abs(transverse_baseline_m(cur, lateral_kf) - 0.06) < 1e-9

    cache.maybe_push(1, axial_kf, intr, (16, 16), desc)
    cache.maybe_push(2, lateral_kf, intr, (16, 16), desc)
    picked = cache.select(cur, step_idx=3, max_selected=1)
    assert len(picked) == 1 and picked[0].step_idx == 2

    m = np.zeros((2, 10, 10), dtype=bool)
    m[0, 2, 3] = True
    m[0, 5, 6] = True
    rm = np.zeros_like(m)
    rm[0, 3, 4] = True
    box = _masks_to_tight_boxes(m, rm)
    assert box[0, 2:6, 3:7].sum() == 15  # 4x4=16 minus 1 robot pixel
    assert not box[0, 3, 4]
    assert not np.any(box[1])

    args = parse_args(
        [
            "--env",
            "mujoco_dp",
            "--suite",
            "pnp_general",
            "--vlm-source",
            "vllm",
            "--vlm-ablation",
            "live_source_oracle_dest",
            "--out-json",
            "/tmp/x.json",
        ]
    )
    assert args.vlm_ablation == "live_source_oracle_dest"

    # Negative validation: incompatible (vlm_source, vlm_ablation) & zero-oracle envs must raise.
    with pytest.raises(ValueError, match="oracle_tight_box"):
        ThreeModuleEvalConfig(
            env="mujoco_dp",
            suite="pick_d16",
            task_suite="pick_d16",
            vlm_source="vllm",
            vlm_ablation="oracle_tight_box",
            action_source="geo_action",
        )
    with pytest.raises(ValueError, match="oracle_source_live_dest"):
        ThreeModuleEvalConfig(
            env="mujoco_dp",
            suite="pnp_general",
            task_suite="pnp_general",
            vlm_source="oracle_mask",
            vlm_ablation="oracle_source_live_dest",
            action_source="geo_action",
        )
    with pytest.raises(ValueError, match="zero-oracle"):
        ThreeModuleEvalConfig(
            env="robodojo",
            suite="general_pickup",
            task_suite="general_pickup",
            vlm_source="vllm",
            vlm_ablation="live_source_oracle_dest",
            action_source="geo_action",
        )


def test_vlm_ablation_oracle_source_live_dest_blocks_variance_source_query(
    tmp_path: Path,
) -> None:
    """oracle_source_live_dest must NEVER call vlm.query() even under high action variance."""
    from evaluations.cross_sim.eval_three_module_closed_loop import VlmQueryOutcome

    geo_ckpt = _tiny_geo_expert_ckpt(tmp_path, step=2000)
    act_ckpt = _tiny_geo_action_ckpt(tmp_path, step=5000)
    geo_runner = GeoExpertRunner(geo_ckpt, device="cpu", precision="fp32")
    act_runner = GeoActionRunner(act_ckpt, device="cpu", precision="fp32")
    codebook = get_normal_codebook(torch.device("cpu")).numpy().astype(np.float64)

    class _SpyVlm:
        source_calls = 0
        dest_calls = 0

        def query(self, *args: object, **kwargs: object) -> VlmQueryOutcome:
            self.source_calls += 1
            raise AssertionError("oracle_source_live_dest must not call vlm.query()")

        def query_dest(
            self, rgb_views: np.ndarray, prompt: str, **kwargs: object
        ) -> VlmQueryOutcome:
            self.dest_calls += 1
            mask = np.zeros(
                (rgb_views.shape[0], rgb_views.shape[1], rgb_views.shape[2]), dtype=bool
            )
            mask[0, 10:20, 10:20] = True
            return VlmQueryOutcome(
                active_masks=mask,
                masked_view_indices=(0,),
                valid=True,
                abstained=False,
                latency_ms=1.0,
                vlm_calls=1,
                abstain_count=0,
                protocol_used="ext_only",
            )

    spy = _SpyVlm()
    cfg = ThreeModuleEvalConfig(
        env="mujoco_dp",
        suite="pnp_general",
        task_suite="pnp_general",
        geo_source="geo_expert",
        geo_expert_ckpt=geo_ckpt,
        vlm_source="vllm",
        vlm_ablation="oracle_source_live_dest",
        vlm_trigger="event_uncertainty",
        vlm_var_thresh=0.0,  # Force action_var > vlm_var_thresh on every chunk.
        action_source="geo_action",
        geo_action_ckpt=act_ckpt,
        exec_horizon=4,
        ode_steps=2,
        uncertainty_samples=2,
        max_points=64,
        max_steps=8,
        precision="fp32",
        device="cpu",
    )
    bundle = ThreeModuleBundle(
        cfg=cfg,
        vlm=spy,  # type: ignore[arg-type]
        geo_expert=geo_runner,
        geo_action=act_runner,
        grid=geo_runner.grid,
        codebook=codebook,
    )
    h, w = 56, 56
    ee_r = np.eye(3, dtype=np.float64)
    ec0 = _make_lookat_ee2cam([0.0, -0.25, -0.25], [0.0, 0.0, 0.12]).astype(np.float64)
    ec1 = _make_lookat_ee2cam([0.02, 0.0, -0.18], [0.0, 0.0, 0.12]).astype(np.float64)

    def _get_ee() -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.40, 0.0, 0.30], dtype=np.float64), ee_r

    def _cap(need_depth: bool = False) -> tuple[MultiModalFrame, MultiModalFrame]:
        t_ee = np.eye(4, dtype=np.float64)
        t_ee[:3, 3] = [0.40, 0.0, 0.30]
        f0 = MultiModalFrame(
            rgb=np.full((h, w, 3), 120, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=t_ee @ se3_inv(ec0),
        )
        f1 = MultiModalFrame(
            rgb=np.full((h, w, 3), 140, dtype=np.uint8),
            depth_m=None,
            target_mask=np.ones((h, w), dtype=bool),
            dest_mask=np.zeros((h, w), dtype=bool),
            robot_mask=np.zeros((h, w), dtype=bool),
            intrinsics=(56.0, 56.0, 28.0, 28.0),
            cam2base_cv=t_ee @ se3_inv(ec1),
        )
        return f0, f1

    diag = _run_geo_action_chunk_loop(
        bundle=bundle,
        trigger=VlmTriggerController(mode="event_uncertainty", var_thresh=0.0),
        prompt="Put the cube in the bin.",
        case_id="abl_osld",
        task_intent="pnp_general",
        max_steps=8,
        max_gripper_width_m=0.0868,
        capture_views_fn=_cap,
        get_d18_ee_pose_base_fn=_get_ee,
        get_gripper_width_fn=lambda: 0.085,
        get_fallback_target_base_fn=lambda: np.array([0.45, 0.0, 0.18]),
        get_dest_pos_base_fn=lambda: np.array([0.55, 0.10, 0.15]),
        execute_chunk_fn=lambda chunk, h_exec: (h_exec, False),
        latencies={"geo_ms": [], "vlm_ms": [], "action_ms": []},
    )
    assert diag["chunks_executed"] == 2
    assert spy.source_calls == 0
    assert spy.dest_calls == 1
