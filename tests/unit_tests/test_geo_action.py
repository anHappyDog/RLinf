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

"""Unit tests for pure-3D ``GeoActionPolicy`` and its DDP trainer utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from examples.sft.train_geo_action import (
    GeoActionShardDataset,
    SyntheticGeoActionDataset,
    _pad_or_truncate_points,
    _strip_key,
    augment_3d_sample,
    save_geo_action_checkpoint,
)
from examples.sft.train_geo_action import (
    main as train_geo_action_main,
)
from rlinf.models.embodiment.geo_action import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    POINT_FEATURE_DIM,
    RAY_FEATURE_DIM,
    V2_STATE_DIM,
    CalibratedRayEncoder,
    GeoActionConfig,
    GeoActionPolicy,
    compute_surface_goal_flow,
    extract_calibrated_ray_tokens,
    transform_plucker_rays_rigid,
)


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    kx, ky, kz = u
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle_rad) * k_mat
        + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)
    )


def _make_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _tiny_config(**overrides: object) -> GeoActionConfig:
    defaults: dict[str, object] = {
        "dim": 64,
        "heads": 4,
        "mlp_ratio": 2.0,
        "num_anchors": 16,
        "knn_k": 8,
        "point_layers": 2,
        "scene_fusion_layers": 1,
        "dec_layers": 2,
        "grid_out_size": (2, 2, 2),
        "num_t_samples": 4,
    }
    defaults.update(overrides)
    return GeoActionConfig(**defaults)  # type: ignore[arg-type]


def _make_random_batch(
    batch_size: int = 2, num_points: int = 64, grid_size: int = 16, seed: int = 7
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    pts = torch.zeros((batch_size, num_points, POINT_FEATURE_DIM), dtype=torch.float32)
    pts[..., 0:3] = torch.randn((batch_size, num_points, 3), generator=gen) * 0.15
    nrm = torch.randn((batch_size, num_points, 3), generator=gen)
    pts[..., 3:6] = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    pts[..., 6:7] = torch.rand((batch_size, num_points, 1), generator=gen) * 0.2
    active = torch.zeros((batch_size, num_points), dtype=torch.float32)
    active[:, : num_points // 3] = 1.0
    pts[..., 7] = active
    pts[..., 8:11] = (
        torch.randn((batch_size, num_points, 3), generator=gen)
        * 0.05
        * active.unsqueeze(-1)
    )
    pts[..., 11] = torch.randint(0, 4, (batch_size, num_points), generator=gen).float()

    valid = torch.ones((batch_size, num_points), dtype=torch.bool)
    valid[:, -4:] = False
    occ = torch.randint(
        0, 3, (batch_size, grid_size, grid_size, grid_size), generator=gen
    ).to(torch.uint8)
    state = torch.tensor([[0.0, 0.0, -1.0, 0.5, 1.0]], dtype=torch.float32).repeat(
        batch_size, 1
    )
    actions = torch.randn((batch_size, 8, 10), generator=gen) * 0.1
    return {
        "points": pts,
        "valid_mask": valid,
        "occ_grid": occ,
        "state": state,
        "actions": actions,
    }


def test_default_param_count_and_zero_rgb_vlm() -> None:
    policy = GeoActionPolicy()
    total_params = sum(p.numel() for p in policy.parameters())
    grid_params = sum(p.numel() for p in policy.grid_encoder.parameters())

    assert 60_000_000 <= total_params <= 90_000_000, f"Unexpected total={total_params}"
    assert 4_000_000 <= grid_params <= 8_000_000, (
        f"Unexpected grid_params={grid_params}"
    )
    assert policy.config.num_scene_tokens == 320

    forbidden = ("rgb", "dino", "vlm", "image", "pixel")
    for key in policy.state_dict():
        lower = key.lower()
        assert not any(tok in lower for tok in forbidden), f"Unexpected key {key}"


@pytest.mark.parametrize("num_points", [12, 48])
def test_permutation_invariance_over_point_set(num_points: int) -> None:
    torch.manual_seed(0)
    policy = GeoActionPolicy(_tiny_config(num_anchors=16, knn_k=8)).eval()
    batch = _make_random_batch(batch_size=2, num_points=num_points, seed=11)
    noise = torch.randn((2, 8, 10), generator=torch.Generator().manual_seed(99))

    with torch.no_grad():
        mem_ref, valid_ref = policy.encode_scene(
            batch["points"], batch["valid_mask"], batch["occ_grid"]
        )
        act_ref = policy.predict_action(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=noise,
        )

    rng = np.random.default_rng(123)
    for _ in range(3):
        perm = torch.from_numpy(rng.permutation(num_points))
        pts_p = batch["points"][:, perm, :]
        val_p = batch["valid_mask"][:, perm]
        with torch.no_grad():
            mem_p, valid_p = policy.encode_scene(pts_p, val_p, batch["occ_grid"])
            act_p = policy.predict_action(
                pts_p,
                val_p,
                batch["occ_grid"],
                batch["state"],
                num_steps=4,
                noise=noise,
            )
        assert torch.equal(valid_ref, valid_p)
        assert torch.allclose(mem_ref, mem_p, atol=1e-4, rtol=1e-4)
        assert torch.allclose(act_ref, act_p, atol=1e-4, rtol=1e-4)


def test_compute_surface_goal_flow_se3_rigidity() -> None:
    rng = np.random.default_rng(2026)
    r_ee = _rot_axis_angle(np.array([0.3, -0.7, 0.5]), 0.85)
    p_ee = np.array([0.42, -0.18, 0.31], dtype=np.float64)
    t_ee = _make_se3(r_ee, p_ee)

    r_obj0 = _rot_axis_angle(np.array([1.0, 0.2, -0.4]), 1.1)
    p_obj0 = np.array([0.55, 0.05, 0.12], dtype=np.float64)
    t_obj0 = _make_se3(r_obj0, p_obj0)

    local_obj_pts = rng.uniform(-0.06, 0.06, size=(32, 3))
    pts_base = local_obj_pts @ r_obj0.T + p_obj0
    pts_ee = (pts_base - p_ee) @ r_ee  # base -> ee
    active = np.ones((32,), dtype=np.float32)
    active[20:] = 0.0

    # 1. Pure translation: exact R_ee^T @ d_base on active points, 0 on inactive.
    d_base = np.array([0.04, -0.07, 0.11], dtype=np.float64)
    t_obj_trans = _make_se3(r_obj0, p_obj0 + d_base)
    flow_trans = compute_surface_goal_flow(
        pts_ee.astype(np.float32), t_ee, t_obj0, t_obj_trans, active_mask=active
    )
    expected_trans = (r_ee.T @ d_base).astype(np.float32)
    assert np.allclose(flow_trans[:20], expected_trans[None, :], atol=1e-6)
    assert np.allclose(flow_trans[20:], 0.0, atol=1e-7)

    # 2. Pure rotation around object origin: preserves distances & vanishes at origin.
    r_delta_base = _rot_axis_angle(np.array([0.0, 0.0, 1.0]), math.pi / 2.0)
    t_obj_rot = _make_se3(r_delta_base @ r_obj0, p_obj0)
    obj_origin_ee = ((p_obj0 - p_ee) @ r_ee)[None, :]
    pts_with_origin = np.concatenate((obj_origin_ee, pts_ee), axis=0)
    flow_rot = compute_surface_goal_flow(pts_with_origin, t_ee, t_obj0, t_obj_rot)
    assert np.allclose(flow_rot[0], 0.0, atol=1e-12)

    pts_goal_ee = pts_with_origin + flow_rot
    dist_before = np.linalg.norm(pts_with_origin - obj_origin_ee, axis=-1)
    dist_after = np.linalg.norm(pts_goal_ee - obj_origin_ee, axis=-1)
    assert np.allclose(dist_before, dist_after, atol=1e-12)

    # Exact verification against explicit base-frame rigid rotation.
    pts_goal_base = (local_obj_pts @ (r_delta_base @ r_obj0).T) + p_obj0
    expected_rot_ee = (pts_goal_base - p_ee) @ r_ee - pts_ee
    assert np.allclose(flow_rot[1:], expected_rot_ee, atol=1e-12)

    # 3. Global SE(3) world-frame invariance (yaw + 15cm table shift) + torch/numpy parity.
    t_world = _make_se3(_rot_z(1.23), np.array([0.15, -0.25, 0.15], dtype=np.float64))
    t_obj_both = _make_se3(r_delta_base @ r_obj0, p_obj0 + d_base)
    flow_a = compute_surface_goal_flow(pts_ee, t_ee, t_obj0, t_obj_both)
    flow_b = compute_surface_goal_flow(
        pts_ee, t_world @ t_ee, t_world @ t_obj0, t_world @ t_obj_both
    )
    assert np.allclose(flow_a, flow_b, atol=1e-12)

    flow_t = compute_surface_goal_flow(
        torch.from_numpy(pts_ee).unsqueeze(0).float(),
        torch.from_numpy(t_ee),
        torch.from_numpy(t_obj0),
        torch.from_numpy(t_obj_both),
    )
    assert np.allclose(flow_t.squeeze(0).numpy(), flow_a, atol=1e-6)


def test_se2_gravity_yaw_and_translation_invariance() -> None:
    torch.manual_seed(5)
    policy = GeoActionPolicy(_tiny_config()).eval()
    rng = np.random.default_rng(77)

    r_ee = _rot_axis_angle(np.array([1.0, 0.0, 0.0]), math.pi)
    p_ee = np.array([0.45, 0.05, 0.30], dtype=np.float64)
    t_ee = _make_se3(r_ee, p_ee)
    pts_base = rng.uniform(0.35, 0.55, size=(40, 3))
    nrm_base = rng.normal(size=(40, 3))
    nrm_base /= np.linalg.norm(nrm_base, axis=-1, keepdims=True)
    t_obj0 = _make_se3(np.eye(3), np.array([0.45, 0.05, 0.10]))
    t_obj1 = _make_se3(_rot_z(0.3), np.array([0.48, 0.02, 0.18]))
    occ = torch.full((1, 16, 16, 16), OCC_FREE, dtype=torch.uint8)
    occ[:, 4:10, 4:10, 8:] = OCC_UNKNOWN
    occ[:, 6:8, 6:8, 8] = OCC_SURFACE

    def _build_ee_inputs(world_tf: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        t_ee_w = world_tf @ t_ee
        r_w, p_w = t_ee_w[:3, :3], t_ee_w[:3, 3]
        pts_w = pts_base @ world_tf[:3, :3].T + world_tf[:3, 3]
        nrm_w = nrm_base @ world_tf[:3, :3].T
        p_in_ee = (pts_w - p_w) @ r_w
        n_in_ee = nrm_w @ r_w
        flow = compute_surface_goal_flow(
            p_in_ee, t_ee_w, world_tf @ t_obj0, world_tf @ t_obj1
        )
        s = np.zeros((1, 40, POINT_FEATURE_DIM), dtype=np.float32)
        s[0, :, 0:3] = p_in_ee
        s[0, :, 3:6] = n_in_ee
        s[0, :, 6] = 0.05
        s[0, :, 7] = 1.0
        s[0, :, 8:11] = flow
        s[0, :, 11] = 1.0
        g_ee = -r_w[2, :]
        state = np.array([[g_ee[0], g_ee[1], g_ee[2], 0.8, 1.0]], dtype=np.float32)
        return torch.from_numpy(s), torch.from_numpy(state)

    s0, st0 = _build_ee_inputs(np.eye(4))
    world_shift = _make_se3(_rot_z(1.75), np.array([0.15, -0.22, 0.15]))
    s1, st1 = _build_ee_inputs(world_shift)

    assert torch.allclose(s0, s1, atol=1e-6)
    assert torch.allclose(st0, st1, atol=1e-6)

    valid = torch.ones((1, 40), dtype=torch.bool)
    noise = torch.randn((1, 8, 10), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        a0 = policy.predict_action(s0, valid, occ, st0, num_steps=5, noise=noise)
        a1 = policy.predict_action(s1, valid, occ, st1, num_steps=5, noise=noise)
    assert torch.allclose(a0, a1, atol=1e-6)


def test_shapes_context_isolation_and_empty_masks() -> None:
    cfg = _tiny_config(num_anchors=16, grid_out_size=(2, 2, 2))
    policy = GeoActionPolicy(cfg)
    batch = _make_random_batch(batch_size=2, num_points=32, grid_size=16)

    mem, mem_valid = policy.encode_scene(
        batch["points"], batch["valid_mask"], batch["occ_grid"]
    )
    assert mem.shape == (2, 16 + 8, cfg.dim)
    assert mem_valid.shape == (2, 16 + 8)

    # Context tokens never attend to action queries or state.
    x_t = torch.randn((2, 8, 10), requires_grad=True)
    v_hat = policy.decode_velocity(
        x_t, torch.full((2,), 0.5), mem.detach(), batch["state"], mem_valid=mem_valid
    )
    assert v_hat.shape == (2, 8, 10)
    assert torch.isfinite(v_hat).all()

    # Empty valid_mask (all False) and sparse valid_mask (< M) must stay NaN-free.
    empty_valid = torch.zeros_like(batch["valid_mask"])
    empty_valid[1, :5] = True
    loss, metrics = policy.compute_loss(
        batch["points"],
        empty_valid,
        batch["occ_grid"],
        batch["state"],
        batch["actions"],
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    for name, p in policy.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    with pytest.raises(ValueError, match="Expected points"):
        policy.encode_scene(
            torch.zeros((2, 10, 9)),
            torch.ones((2, 10), dtype=torch.bool),
            batch["occ_grid"],
        )
    with pytest.raises(ValueError, match="loss_balance"):
        GeoActionConfig(loss_balance="invalid")
    with pytest.raises(ValueError, match="action_dim == 10"):
        GeoActionConfig(action_dim=12, loss_balance="subspace")
    assert GeoActionConfig(action_dim=12, loss_balance="element").action_dim == 12

    # Masked-out NaN state entries must not produce NaN outputs (P2-8).
    nan_state = batch["state"].clone()
    nan_state[:, 2] = float("nan")
    state_mask = torch.ones_like(nan_state)
    state_mask[:, 2] = 0.0
    v_nan = policy.decode_velocity(
        x_t.detach(),
        torch.full((2,), 0.5),
        mem.detach(),
        nan_state,
        state_mask=state_mask,
        mem_valid=mem_valid,
    )
    assert torch.isfinite(v_nan).all()


def test_compute_surface_goal_flow_active_mask_shapes() -> None:
    pts = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    t_eye = np.eye(4, dtype=np.float64)
    t_shift = _make_se3(np.eye(3), np.array([0.05, 0.0, 0.0]))
    mask_2d = np.array([[1.0], [0.0]], dtype=np.float32)
    flow = compute_surface_goal_flow(pts, t_eye, t_eye, t_shift, active_mask=mask_2d)
    assert flow.shape == (2, 3)
    assert np.allclose(flow[0], [0.05, 0.0, 0.0], atol=1e-6)
    assert np.allclose(flow[1], [0.0, 0.0, 0.0], atol=1e-7)

    with pytest.raises(ValueError, match="does not match"):
        compute_surface_goal_flow(
            pts, t_eye, t_eye, t_shift, active_mask=np.ones((3,), dtype=np.float32)
        )


def test_phase2_augmentation_and_shard_dataset(tmp_path: Path) -> None:
    ds_syn = SyntheticGeoActionDataset(num_samples=4, num_points=64, grid_size=16)
    sample = ds_syn[0]
    pts = sample["points"].numpy()
    valid = sample["valid_mask"].numpy()
    occ = sample["occ_grid"].numpy()

    # Rigid ±2° / ±2cm perturbation aligns S and G and fills OOB voxels with OCC_UNKNOWN.
    voxel_size = 0.01
    origin = np.array([-0.08, -0.08, -0.08], dtype=np.float64)
    occ_mark = np.full((16, 16, 16), OCC_FREE, dtype=np.uint8)
    occ_mark[8, 8, 8] = OCC_SURFACE
    pts_mark = pts.copy()
    pts_mark[0, 0:3] = (origin + (np.array([8, 8, 8]) + 0.5) * voxel_size).astype(
        np.float32
    )
    pts_mark[0, 11] = 2.0
    rng = np.random.default_rng(10)
    pts_aug, val_aug, occ_aug = augment_3d_sample(
        pts_mark,
        valid,
        occ_mark,
        rng=rng,
        extrinsic_rot_deg=2.0,
        extrinsic_trans_m=0.02,
        active_mask_drop_prob=0.0,
        point_drop_frac=0.0,
        occ_origin=origin,
        occ_voxel_size_m=voxel_size,
    )
    assert np.array_equal(val_aug, valid)
    d_orig = np.linalg.norm(pts_mark[:10, 0:3] - pts_mark[0, 0:3], axis=-1)
    d_aug = np.linalg.norm(pts_aug[:10, 0:3] - pts_aug[0, 0:3], axis=-1)
    assert np.allclose(d_orig, d_aug, atol=1e-5)
    assert np.allclose(np.linalg.norm(pts_aug[val_aug, 3:6], axis=-1), 1.0, atol=1e-5)
    # Transformed point 0 lands in an OCC_SURFACE voxel of rigidly resampled occ_aug.
    ijk_new = np.floor((pts_aug[0, 0:3] - origin) / voxel_size).astype(np.int64)
    assert occ_aug[ijk_new[0], ijk_new[1], ijk_new[2]] == OCC_SURFACE
    assert np.any(occ_aug == OCC_UNKNOWN)

    # Active mask dropout resets active (7), goal_delta_p_ee (8:11), AND contact_mode (11).
    pts_cm = pts.copy()
    pts_cm[:, 11] = 2.0
    pts_drop, _, _ = augment_3d_sample(
        pts_cm,
        valid,
        occ,
        rng=np.random.default_rng(11),
        active_mask_drop_prob=1.0,
    )
    dropped = (pts_cm[:, 7] > 0.5) & (pts_drop[:, 7] <= 0.5)
    assert int(dropped.sum()) > 0
    assert np.allclose(pts_drop[dropped, 8:11], 0.0)
    assert np.allclose(pts_drop[dropped, 11], 0.0)

    # _pad_or_truncate_points packs valid points when n > max_points >= len(valid_idx) (P1-2).
    sparse_pts = np.zeros((32, POINT_FEATURE_DIM), dtype=np.float32)
    sparse_valid = np.zeros((32,), dtype=bool)
    sparse_valid[20:30] = True
    sparse_pts[20:30, 0] = np.arange(10, dtype=np.float32) + 1.0
    packed_pts, packed_val = _pad_or_truncate_points(
        sparse_pts, sparse_valid, max_points=16
    )
    assert int(packed_val.sum()) == 10
    assert np.all(packed_val[:10]) and not np.any(packed_val[10:])
    assert np.allclose(packed_pts[:10, 0], np.arange(10, dtype=np.float32) + 1.0)

    # Shard dataset validates pred_mix_ratio > 0 requires pred_data_dir (P2-6).
    oracle_dir = tmp_path / "oracle"
    pred_dir = tmp_path / "pred"
    oracle_dir.mkdir()
    pred_dir.mkdir()
    zero_flow_pts = pts.copy()
    zero_flow_pts[:, 8:11] = 0.0
    t_ee = np.eye(4, dtype=np.float64)
    t_0 = _make_se3(np.eye(3), np.array([0.0, 0.0, 0.15]))
    t_1 = _make_se3(np.eye(3), np.array([0.03, -0.02, 0.20]))
    for dst in (oracle_dir / "s0.npz", pred_dir / "p0.npz"):
        np.savez(
            dst,
            points=zero_flow_pts,
            valid_mask=valid,
            occ_grid=occ,
            state=sample["state"].numpy(),
            actions=sample["actions"].numpy(),
            ee_pose_base=t_ee,
            obj_pose_t_base=t_0,
            obj_pose_goal_base=t_1,
        )
    with pytest.raises(ValueError, match="requires pred_data_dir"):
        GeoActionShardDataset(oracle_dir, pred_data_dir=None, pred_mix_ratio=0.5)

    shard_ds = GeoActionShardDataset(
        oracle_dir,
        pred_data_dir=pred_dir,
        pred_mix_ratio=0.5,
        max_points=64,
        extrinsic_rot_deg=0.0,
        extrinsic_trans_m=0.0,
    )
    loaded = shard_ds[0]
    act_rows = loaded["points"][:, 7] > 0.5
    expected = torch.tensor([0.03, -0.02, 0.05], dtype=torch.float32)
    assert torch.allclose(
        loaded["points"][act_rows, 8:11],
        expected.expand_as(loaded["points"][act_rows, 8:11]),
        atol=1e-5,
    )

    # Shared-memory epoch propagates across persistent DataLoader workers (P1-1).
    aug_ds = GeoActionShardDataset(
        oracle_dir,
        max_points=64,
        extrinsic_rot_deg=2.0,
        extrinsic_trans_m=0.02,
        seed=99,
    )
    loader = DataLoader(aug_ds, batch_size=1, num_workers=1, persistent_workers=True)
    aug_ds.epoch = 0
    ep0_pts = next(iter(loader))["points"].clone()
    aug_ds.epoch = 1
    ep1_pts = next(iter(loader))["points"].clone()
    assert not torch.allclose(ep0_pts, ep1_pts)


def test_ten_step_synthetic_loss_decrease_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    cfg = _tiny_config(num_t_samples=4)
    policy = GeoActionPolicy(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=1e-2)

    ds = SyntheticGeoActionDataset(num_samples=4, num_points=64, grid_size=16, seed=7)
    samples = [ds[i] for i in range(4)]
    batch = {k: torch.stack([s[k] for s in samples], dim=0) for k in samples[0]}
    fixed_t = torch.linspace(0.15, 0.85, 4)
    fixed_noise = torch.randn((4, 8, 10), generator=torch.Generator().manual_seed(55))

    losses: list[float] = []
    policy.train()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy.compute_loss(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            batch["actions"],
            state_mask=batch["state_mask"],
            action_mask=batch["action_mask"],
            t=fixed_t,
            noise=fixed_noise,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, (
        f"Expected strong 10-step loss drop, got {losses}"
    )

    ckpt_dir = save_geo_action_checkpoint(tmp_path, 10, policy, cfg, phase=1)
    marker = json.loads(
        (ckpt_dir / "CHECKPOINT_COMPLETE.json").read_text(encoding="utf-8")
    )
    assert marker["global_step"] == 10
    assert marker["model_type"] == "GeoActionPolicy"

    reloaded = GeoActionPolicy.from_checkpoint(ckpt_dir).eval()
    policy.eval()
    with torch.no_grad():
        a_orig = policy.predict_action(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=fixed_noise,
        )
        a_load = reloaded.predict_action(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=fixed_noise,
        )
    assert torch.allclose(a_orig, a_load, atol=1e-6)

    # Nested prefix stripping (P2-5) in both _strip_key and from_checkpoint.
    assert _strip_key("module._orig_mod.point_encoder.out_norm.weight") == (
        "point_encoder.out_norm.weight"
    )
    weights_path = ckpt_dir / "actor/model_state_dict/full_weights.pt"
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    nested_sd = {f"module._orig_mod.{k}": v for k, v in raw_sd.items()}
    torch.save(nested_sd, weights_path)
    reloaded_nested = GeoActionPolicy.from_checkpoint(ckpt_dir).eval()
    with torch.no_grad():
        a_nested = reloaded_nested.predict_action(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=fixed_noise,
        )
    assert torch.allclose(a_orig, a_nested, atol=1e-6)

    # Resuming preserves CLI --num-t-samples and --loss-balance overrides (P2-9).
    resumed_dir = tmp_path / "resumed"
    train_geo_action_main(
        [
            "--synthetic-smoke",
            "--output-dir",
            str(resumed_dir),
            "--resume-from",
            str(ckpt_dir),
            "--num-t-samples",
            "2",
            "--loss-balance",
            "element",
            "--max-steps",
            "1",
            "--global-batch-size",
            "2",
            "--micro-batch-size",
            "2",
            "--num-workers",
            "0",
            "--precision",
            "fp32",
            "--save-at-steps",
            "1",
        ]
    )
    resumed_cfg = json.loads(
        (resumed_dir / "global_step_1/actor/config.json").read_text(encoding="utf-8")
    )
    assert resumed_cfg["num_t_samples"] == 2
    assert resumed_cfg["loss_balance"] == "element"


def test_interface_ablation_flags_masking_and_legacy_ckpt_compat(
    tmp_path: Path,
) -> None:
    torch.manual_seed(17)
    base_cfg = _tiny_config()
    base_policy = GeoActionPolicy(base_cfg).eval()
    batch = _make_random_batch(batch_size=2, num_points=48, grid_size=16, seed=31)

    # 1. Legacy checkpoint without ablation keys loads cleanly with all flags False.
    ckpt_dir = save_geo_action_checkpoint(tmp_path, 1, base_policy, base_cfg, phase=1)
    cfg_path = ckpt_dir / "actor/config.json"
    legacy_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("ablate_zero_occ", "ablate_zero_normal", "ablate_zero_contact_mode"):
        legacy_cfg.pop(key, None)
    cfg_path.write_text(json.dumps(legacy_cfg, indent=2) + "\n", encoding="utf-8")

    reloaded = GeoActionPolicy.from_checkpoint(ckpt_dir).eval()
    assert reloaded.config.ablate_zero_occ is False
    assert reloaded.config.ablate_zero_normal is False
    assert reloaded.config.ablate_zero_contact_mode is False

    # Build perturbed variants for each channel.
    occ_pert = torch.where(
        batch["occ_grid"] == OCC_SURFACE,
        torch.full_like(batch["occ_grid"], OCC_FREE),
        torch.full_like(batch["occ_grid"], OCC_SURFACE),
    )
    pts_nrm_pert = batch["points"].clone()
    pts_nrm_pert[..., 3:6] = -pts_nrm_pert[..., 3:6]
    pts_cm_pert = batch["points"].clone()
    pts_cm_pert[..., 11] = (pts_cm_pert[..., 11] + 1.0) % 4.0

    # Expected exact outputs when manually masking inputs on unablated policy.
    occ_unknown = torch.full_like(batch["occ_grid"], OCC_UNKNOWN)
    pts_zero_nrm = batch["points"].clone()
    pts_zero_nrm[..., 3:6] = 0.0
    pts_zero_cm = batch["points"].clone()
    pts_zero_cm[..., 11] = 0.0

    with torch.no_grad():
        ref_zero_occ, _ = base_policy.encode_scene(
            batch["points"], batch["valid_mask"], occ_unknown
        )
        ref_zero_nrm, _ = base_policy.encode_scene(
            pts_zero_nrm, batch["valid_mask"], batch["occ_grid"]
        )
        ref_zero_cm, _ = base_policy.encode_scene(
            pts_zero_cm, batch["valid_mask"], batch["occ_grid"]
        )

    def _clone_with(**ablate_flags: bool) -> GeoActionPolicy:
        pol = GeoActionPolicy(_tiny_config(**ablate_flags)).eval()
        pol.load_state_dict(base_policy.state_dict(), strict=True)
        return pol

    # 2. ablate_zero_occ: invariant to occ_grid, matches OCC_UNKNOWN, sensitive to others.
    pol_occ = _clone_with(ablate_zero_occ=True)
    occ_before = batch["occ_grid"].clone()
    with torch.no_grad():
        m_a, _ = pol_occ.encode_scene(
            batch["points"], batch["valid_mask"], batch["occ_grid"]
        )
        m_b, _ = pol_occ.encode_scene(batch["points"], batch["valid_mask"], occ_pert)
        m_nrm, _ = pol_occ.encode_scene(
            pts_nrm_pert, batch["valid_mask"], batch["occ_grid"]
        )
        m_cm, _ = pol_occ.encode_scene(
            pts_cm_pert, batch["valid_mask"], batch["occ_grid"]
        )
    assert torch.equal(batch["occ_grid"], occ_before)
    assert torch.equal(m_a, m_b)
    assert torch.equal(m_a, ref_zero_occ)
    assert not torch.allclose(m_a, m_nrm, atol=1e-5)
    assert not torch.allclose(m_a, m_cm, atol=1e-5)

    # 3. ablate_zero_normal: invariant to points[..., 3:6], matches zeroed normals.
    pol_nrm = _clone_with(ablate_zero_normal=True)
    pts_before = batch["points"].clone()
    with torch.no_grad():
        m_a, _ = pol_nrm.encode_scene(
            batch["points"], batch["valid_mask"], batch["occ_grid"]
        )
        m_b, _ = pol_nrm.encode_scene(
            pts_nrm_pert, batch["valid_mask"], batch["occ_grid"]
        )
        m_occ, _ = pol_nrm.encode_scene(batch["points"], batch["valid_mask"], occ_pert)
        m_cm, _ = pol_nrm.encode_scene(
            pts_cm_pert, batch["valid_mask"], batch["occ_grid"]
        )
    assert torch.equal(batch["points"], pts_before)
    assert torch.equal(m_a, m_b)
    assert torch.equal(m_a, ref_zero_nrm)
    assert not torch.allclose(m_a, m_occ, atol=1e-5)
    assert not torch.allclose(m_a, m_cm, atol=1e-5)

    # 4. ablate_zero_contact_mode: invariant to points[..., 11], matches zeroed channel.
    pol_cm = _clone_with(ablate_zero_contact_mode=True)
    with torch.no_grad():
        m_a, _ = pol_cm.encode_scene(
            batch["points"], batch["valid_mask"], batch["occ_grid"]
        )
        m_b, _ = pol_cm.encode_scene(
            pts_cm_pert, batch["valid_mask"], batch["occ_grid"]
        )
        m_occ, _ = pol_cm.encode_scene(batch["points"], batch["valid_mask"], occ_pert)
        m_nrm, _ = pol_cm.encode_scene(
            pts_nrm_pert, batch["valid_mask"], batch["occ_grid"]
        )
    assert torch.equal(batch["points"], pts_before)
    assert torch.equal(m_a, m_b)
    assert torch.equal(m_a, ref_zero_cm)
    assert not torch.allclose(m_a, m_occ, atol=1e-5)
    assert not torch.allclose(m_a, m_nrm, atol=1e-5)

    # 5. CLI flags persist into saved checkpoint config and reload via from_checkpoint.
    ablate_dir = tmp_path / "ablate_cli"
    train_geo_action_main(
        [
            "--synthetic-smoke",
            "--output-dir",
            str(ablate_dir),
            "--dim",
            "64",
            "--heads",
            "4",
            "--num-anchors",
            "16",
            "--knn-k",
            "8",
            "--point-layers",
            "2",
            "--scene-fusion-layers",
            "1",
            "--dec-layers",
            "2",
            "--max-points",
            "64",
            "--num-t-samples",
            "2",
            "--ablate-zero-occ",
            "--ablate-zero-normal",
            "--ablate-zero-contact-mode",
            "--max-steps",
            "1",
            "--global-batch-size",
            "2",
            "--micro-batch-size",
            "2",
            "--num-workers",
            "0",
            "--precision",
            "fp32",
            "--save-at-steps",
            "1",
        ]
    )
    loaded_ablate = GeoActionPolicy.from_checkpoint(ablate_dir / "global_step_1")
    assert loaded_ablate.config.ablate_zero_occ is True
    assert loaded_ablate.config.ablate_zero_normal is True
    assert loaded_ablate.config.ablate_zero_contact_mode is True


def test_extract_calibrated_ray_tokens_plucker_geometry_and_determinism() -> None:
    h_img, w_img = 32, 40
    intrinsics = np.array(
        [
            [50.0, 52.0, 20.0, 16.0],
            [45.0, 48.0, 18.0, 14.0],
        ],
        dtype=np.float64,
    )
    rot0 = _rot_axis_angle(np.array([0.4, -0.6, 0.7]), 0.65)
    t0 = np.array([0.12, -0.08, 0.35], dtype=np.float64)
    rot1 = _rot_axis_angle(np.array([-0.3, 0.8, 0.2]), 1.05)
    t1 = np.array([-0.05, 0.04, 0.14], dtype=np.float64)
    ee2cam = np.stack((_make_se3(rot0, t0), _make_se3(rot1, t1)), axis=0)

    # Place one exact 3D target point per view at known pixel center (u+0.5, v+0.5).
    pixels = [(11, 25), (20, 9)]  # (v_row, u_col)
    depths = [0.65, 0.28]
    active_masks = np.zeros((2, h_img, w_img), dtype=bool)
    p_ee_targets: list[np.ndarray] = []
    for v_idx, ((v_row, u_col), z_c) in enumerate(zip(pixels, depths, strict=True)):
        active_masks[v_idx, v_row, u_col] = True
        fx, fy, cx, cy = intrinsics[v_idx]
        p_cam = np.array(
            [(u_col + 0.5 - cx) * z_c / fx, (v_row + 0.5 - cy) * z_c / fy, z_c],
            dtype=np.float64,
        )
        r_e2c = ee2cam[v_idx, :3, :3]
        t_e2c = ee2cam[v_idx, :3, 3]
        p_ee_targets.append(r_e2c.T @ (p_cam - t_e2c))

    tokens, valid = extract_calibrated_ray_tokens(
        active_masks,
        intrinsics,
        ee2cam,
        num_rays=8,
        view_ages=[0.0, 0.25],
    )
    assert tokens.shape == (8, RAY_FEATURE_DIM)
    assert tokens.dtype == np.float32
    assert valid.shape == (8,)
    assert valid.dtype == np.bool_
    assert int(valid.sum()) == 2
    assert np.all(valid[:2]) and not np.any(valid[2:])
    assert np.all(tokens[~valid] == 0.0)

    for idx, p_ee in enumerate(p_ee_targets):
        d_ee = tokens[idx, 0:3].astype(np.float64)
        m_ee = tokens[idx, 3:6].astype(np.float64)
        assert np.isclose(np.linalg.norm(d_ee), 1.0, atol=1e-6)
        assert np.isclose(float(np.dot(d_ee, m_ee)), 0.0, atol=1e-6)
        assert np.allclose(np.cross(p_ee, d_ee), m_ee, atol=1e-5)

    # Check default is_wrist_flags (view 0 -> 0.0, view >= 1 -> 1.0) and metadata flags.
    assert np.allclose(tokens[0, 6:10], [0.0, 1.0, 0.0, 0.0])
    assert np.allclose(tokens[1, 6:10], [1.0, 1.0, 0.0, 0.25])

    # Determinism & 3/4 target + 1/4 dest allocation across dense masks.
    dense_active = np.zeros((2, h_img, w_img), dtype=np.float32)
    dense_active[0, 4:24, 5:35] = 1.0
    dense_active[1, 6:22, 10:30] = 1.0
    dense_dest = np.zeros((2, h_img, w_img), dtype=np.float32)
    dense_dest[0, 10:28, 8:28] = (
        1.0  # View 0 has both target and dest; view 1 target only.
    )

    tok_a, val_a = extract_calibrated_ray_tokens(
        dense_active, intrinsics, ee2cam, num_rays=32, dest_masks=dense_dest
    )
    tok_b, val_b = extract_calibrated_ray_tokens(
        dense_active, intrinsics, ee2cam, num_rays=32, dest_masks=dense_dest
    )
    assert np.array_equal(tok_a, tok_b)
    assert np.array_equal(val_a, val_b)
    assert bool(val_a.all())

    # View 0 quota=16 -> 12 target + 4 dest; View 1 quota=16 -> 16 target + 0 dest.
    v0_mask = tok_a[:, 6] < 0.5
    v1_mask = tok_a[:, 6] > 0.5
    assert int(v0_mask.sum()) == 16 and int(v1_mask.sum()) == 16
    assert int((tok_a[v0_mask, 7] > 0.5).sum()) == 12
    assert int((tok_a[v0_mask, 8] > 0.5).sum()) == 4
    assert int((tok_a[v1_mask, 7] > 0.5).sum()) == 16
    assert int((tok_a[v1_mask, 8] > 0.5).sum()) == 0

    # Remainder goes to earlier views (V=3, num_rays=10 -> 4, 3, 3).
    act3 = np.ones((3, 8, 8), dtype=bool)
    intr3 = np.repeat(intrinsics[:1], 3, axis=0)
    ee2cam3 = np.repeat(ee2cam[:1], 3, axis=0)
    tok3, val3 = extract_calibrated_ray_tokens(
        act3,
        intr3,
        ee2cam3,
        num_rays=10,
        is_wrist_flags=[False, True, True],
        view_ages=[1.0, 2.0, 3.0],
    )
    assert bool(val3.all())
    assert int(np.sum(np.isclose(tok3[:, 9], 1.0))) == 4
    assert int(np.sum(np.isclose(tok3[:, 9], 2.0))) == 3
    assert int(np.sum(np.isclose(tok3[:, 9], 3.0))) == 3

    # Negative validation checks.
    with pytest.raises(ValueError, match="non-negative num_rays"):
        extract_calibrated_ray_tokens(active_masks, intrinsics, ee2cam, num_rays=-1)
    bad_intr = intrinsics.copy()
    bad_intr[0, 0] = 0.0
    with pytest.raises(ValueError, match="non-zero focal lengths"):
        extract_calibrated_ray_tokens(active_masks, bad_intr, ee2cam, num_rays=8)


def test_transform_plucker_rays_rigid_matches_camera_pose() -> None:
    h_img, w_img = 24, 32
    intrinsics = np.array(
        [
            [42.0, 44.0, 16.0, 12.0],
            [38.0, 40.0, 15.0, 11.0],
        ],
        dtype=np.float64,
    )
    ee2cam = np.stack(
        (
            _make_se3(
                _rot_axis_angle(np.array([0.2, 0.9, -0.3]), 0.7),
                np.array([0.18, -0.11, 0.42]),
            ),
            _make_se3(
                _rot_axis_angle(np.array([-0.5, 0.3, 0.8]), 1.2),
                np.array([-0.04, 0.07, 0.16]),
            ),
        ),
        axis=0,
    )
    active = np.zeros((2, h_img, w_img), dtype=bool)
    active[0, 5:15, 6:20] = True
    active[1, 10:12, 12:14] = True  # Only 4 pixels -> leaves padded invalid slots.
    dest = np.zeros((2, h_img, w_img), dtype=bool)
    dest[0, 14:20, 18:28] = True

    tokens, valid = extract_calibrated_ray_tokens(
        active,
        intrinsics,
        ee2cam,
        num_rays=20,
        dest_masks=dest,
        view_ages=[0.1, 0.4],
    )
    assert not bool(valid.all()) and int(valid.sum()) == 14

    rot = _rot_axis_angle(np.array([0.6, -0.4, 0.7]), 0.45)
    trans = np.array([0.07, -0.05, 0.12], dtype=np.float64)
    transformed = transform_plucker_rays_rigid(tokens, valid, rot, trans)

    # Equivalent camera pose under p' = rot @ p + trans -> ee2cam' = ee2cam @ inv(T_aug).
    t_aug_inv = np.eye(4, dtype=np.float64)
    t_aug_inv[:3, :3] = rot.T
    t_aug_inv[:3, 3] = -(rot.T @ trans)
    ee2cam_transformed = np.einsum("vij,jk->vik", ee2cam, t_aug_inv)
    expected, valid_exp = extract_calibrated_ray_tokens(
        active,
        intrinsics,
        ee2cam_transformed,
        num_rays=20,
        dest_masks=dest,
        view_ages=[0.1, 0.4],
    )

    assert np.array_equal(valid, valid_exp)
    assert transformed.dtype == np.float32
    assert np.allclose(transformed[valid], expected[valid], atol=1e-5)
    assert np.all(transformed[~valid] == 0.0)
    assert np.allclose(transformed[valid, 6:10], tokens[valid, 6:10])
    dots = np.sum(transformed[valid, 0:3] * transformed[valid, 3:6], axis=-1)
    assert np.allclose(dots, 0.0, atol=1e-5)


def test_geo_action_v2_rays_empty_fine_box_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = _tiny_config(
        num_rays=32,
        state_dim=V2_STATE_DIM,
        ablate_zero_contact_mode=True,
        ablate_zero_unc=True,
    )
    assert cfg.num_scene_tokens == cfg.num_anchors + cfg.num_grid_tokens + 32
    policy = GeoActionPolicy(cfg)
    assert isinstance(policy.ray_encoder, CalibratedRayEncoder)
    assert policy.ray_type_emb is not None

    batch = _make_random_batch(batch_size=2, num_points=48, grid_size=16, seed=41)
    gen = torch.Generator().manual_seed(42)
    state_v2 = torch.randn((2, V2_STATE_DIM), generator=gen)
    ray_tokens = torch.zeros((2, 32, RAY_FEATURE_DIM), dtype=torch.float32)
    ray_dir = torch.randn((2, 32, 3), generator=gen)
    ray_dir = ray_dir / ray_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ray_orig = torch.randn((2, 32, 3), generator=gen) * 0.3
    ray_tokens[..., 0:3] = ray_dir
    ray_tokens[..., 3:6] = torch.cross(ray_orig, ray_dir, dim=-1)
    ray_tokens[..., 6] = 1.0
    ray_tokens[..., 7] = 1.0
    ray_valid = torch.ones((2, 32), dtype=torch.bool)
    ray_valid[:, 24:] = False
    # Inject NaNs in invalid ray slots to verify masking cleanliness.
    ray_tokens[:, 24:, :] = float("nan")

    # 1. ablate_zero_unc makes scene encoding invariant to points[..., 6:7].
    policy.eval()
    pts_unc_pert = batch["points"].clone()
    pts_unc_pert[..., 6:7] = pts_unc_pert[..., 6:7] * 5.0 + 1.0
    with torch.no_grad():
        mem_a, mval_a = policy.encode_scene(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
        )
        mem_b, _ = policy.encode_scene(
            pts_unc_pert,
            batch["valid_mask"],
            batch["occ_grid"],
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
        )
        # ray_tokens=None allocates zero tokens with all-False ray_valid.
        mem_none, mval_none = policy.encode_scene(
            batch["points"], batch["valid_mask"], batch["occ_grid"]
        )
    assert mem_a.shape == (2, cfg.num_scene_tokens, cfg.dim)
    assert mval_a.shape == (2, cfg.num_scene_tokens)
    assert torch.equal(mem_a, mem_b)
    assert mem_none.shape == (2, cfg.num_scene_tokens, cfg.dim)
    assert not bool(mval_none[:, -32:].any())

    # 2. forward (loss + sample) and sample_actions work with v2 ray inputs.
    noise = torch.randn((2, 8, 10), generator=torch.Generator().manual_seed(77))
    loss_fwd, metrics_fwd = policy(
        batch["points"],
        batch["valid_mask"],
        batch["occ_grid"],
        state_v2,
        batch["actions"],
        ray_tokens=ray_tokens,
        ray_valid=ray_valid,
        noise=noise,
    )
    assert torch.isfinite(loss_fwd)
    assert all(torch.isfinite(v) for v in metrics_fwd.values())

    with torch.no_grad():
        act_fwd = policy(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            state_v2,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            num_steps=4,
            noise=noise,
        )
        act_sample = policy.sample_actions(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            state_v2,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            num_steps=4,
            noise=noise,
        )
    assert act_sample.shape == (2, 8, 10)
    assert torch.isfinite(act_sample).all()
    assert torch.equal(act_fwd, act_sample)

    # 3. CRITICAL: All-empty fine-box (valid_mask=False, occ_grid=OCC_UNKNOWN) + valid rays
    # produces finite actions and non-zero gradients into ray_encoder.
    empty_valid = torch.zeros_like(batch["valid_mask"])
    nan_points = torch.full_like(batch["points"], float("nan"))
    unknown_occ = torch.full_like(batch["occ_grid"], OCC_UNKNOWN)

    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    fixed_t = torch.tensor([0.3, 0.7], dtype=torch.float32)
    # Run 4 steps so AdaLN-Zero output/gate projections become non-zero and route grads to rays.
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss_empty, _ = policy.compute_loss(
            nan_points,
            empty_valid,
            unknown_occ,
            state_v2,
            batch["actions"],
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            t=fixed_t,
            noise=noise,
        )
        assert torch.isfinite(loss_empty)
        loss_empty.backward()
        for name, param in policy.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
        optimizer.step()

    ray_grad_norms = [
        float(p.grad.abs().max().item())
        for p in policy.ray_encoder.parameters()
        if p.grad is not None
    ]
    assert ray_grad_norms and max(ray_grad_norms) > 0.0

    policy.eval()
    with torch.no_grad():
        act_empty = policy.sample_actions(
            nan_points,
            empty_valid,
            unknown_occ,
            state_v2,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            num_steps=4,
            noise=noise,
        )
        ray_tokens_alt = ray_tokens.clone()
        ray_tokens_alt[:, :24, 3:6] = -ray_tokens_alt[:, :24, 3:6]
        act_empty_alt = policy.sample_actions(
            nan_points,
            empty_valid,
            unknown_occ,
            state_v2,
            ray_tokens=ray_tokens_alt,
            ray_valid=ray_valid,
            num_steps=4,
            noise=noise,
        )
    assert act_empty.shape == (2, 8, 10)
    assert torch.isfinite(act_empty).all()
    assert not torch.allclose(act_empty, act_empty_alt, atol=1e-6)

    # 4. Checkpoint save/load round-trip preserves v2 config and exact outputs.
    ckpt_dir = save_geo_action_checkpoint(tmp_path, 4, policy, cfg, phase=1)
    reloaded = GeoActionPolicy.from_checkpoint(ckpt_dir).eval()
    assert reloaded.config.num_rays == 32
    assert reloaded.config.state_dim == V2_STATE_DIM
    assert reloaded.config.ablate_zero_unc is True
    assert reloaded.config.ablate_zero_contact_mode is True
    with torch.no_grad():
        act_reloaded = reloaded.sample_actions(
            nan_points,
            empty_valid,
            unknown_occ,
            state_v2,
            ray_tokens=ray_tokens,
            ray_valid=ray_valid,
            num_steps=4,
            noise=noise,
        )
    assert torch.allclose(act_empty, act_reloaded, atol=1e-6)


def test_geo_action_v1_backwards_compatibility(tmp_path: Path) -> None:
    v1_cfg = _tiny_config(num_rays=0, state_dim=5)
    assert v1_cfg.num_rays == 0
    assert v1_cfg.ablate_zero_unc is False
    assert v1_cfg.num_scene_tokens == v1_cfg.num_anchors + v1_cfg.num_grid_tokens

    v1_policy = GeoActionPolicy(v1_cfg).eval()
    assert v1_policy.ray_encoder is None
    assert v1_policy.ray_type_emb is None
    assert not any("ray" in key for key in v1_policy.state_dict())

    # Legacy config.json without num_rays / ablate_zero_unc loads with strict=True.
    ckpt_dir = save_geo_action_checkpoint(tmp_path, 1, v1_policy, v1_cfg, phase=1)
    cfg_path = ckpt_dir / "actor/config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg.pop("num_rays", None)
    raw_cfg.pop("ablate_zero_unc", None)
    cfg_path.write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")

    reloaded = GeoActionPolicy.from_checkpoint(ckpt_dir).eval()
    assert reloaded.config.num_rays == 0
    assert reloaded.config.ablate_zero_unc is False
    assert reloaded.ray_encoder is None

    batch = _make_random_batch(batch_size=2, num_points=32, grid_size=16, seed=19)
    noise = torch.randn((2, 8, 10), generator=torch.Generator().manual_seed(19))
    with torch.no_grad():
        act_orig = v1_policy.predict_action(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=noise,
        )
        act_load = reloaded.sample_actions(
            batch["points"],
            batch["valid_mask"],
            batch["occ_grid"],
            batch["state"],
            num_steps=4,
            noise=noise,
        )
    assert torch.allclose(act_orig, act_load, atol=1e-6)
