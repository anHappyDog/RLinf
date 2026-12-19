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

"""Unit tests for contact_active_3d foveation, history, and unified policy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rlinf.models.embodiment.contact_active_3d import (
    HIST_FEAT_DIM,
    ContactActiveConfig,
    ContactActivePolicy,
    ContactHistoryBuffer,
    estimate_surface_relative_shift,
    foveate_multiview_depth,
)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _make_camera_and_depth(
    h: int = 32,
    w: int = 32,
    plane_z_m: float = 0.50,
    thin_feature: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.array([[64.0, 0.0, w / 2.0], [0.0, 64.0, h / 2.0], [0.0, 0.0, 1.0]])
    c2b = np.eye(4, dtype=np.float64)
    depth = np.full((h, w), plane_z_m, dtype=np.float32)
    if thin_feature:
        # Thin 1cm-wide protruding ridge at z=0.45m (width ~2 pixels at z=0.45, fx=64).
        depth[12:20, 15:17] = 0.45
    return depth, c2b, k


def test_foveate_shapes_and_thin_feature_preservation():
    d0, c0, k0 = _make_camera_and_depth(plane_z_m=0.50, thin_feature=True)
    d1, c1, k1 = _make_camera_and_depth(plane_z_m=0.50, thin_feature=False)
    p_ee = np.array([0.0, 0.0, 0.44], dtype=np.float64)
    r_ee = np.eye(3, dtype=np.float64)

    out = foveate_multiview_depth(
        [d0, d1],
        [c0, c1],
        [k0, k1],
        p_ee,
        r_ee,
        local_radius_m=0.12,
        n_local=128,
        global_grid_hw=(8, 16),
    )

    assert out["pts_ee"].shape == (512, 8)
    assert out["pts_ee"].dtype == np.float32
    assert out["pts_valid"].shape == (512,)
    assert out["pts_valid"].dtype == np.bool_
    assert out["local_surface_ee"].shape == (3,)
    assert out["local_surface_ee"].dtype == np.float32
    assert out["local_surface_valid"] is True

    # View-0 local points must preserve the protruding ridge at z_ee ≈ +0.01m
    # alongside the background plane at z_ee ≈ +0.06m (no median collapse).
    v0_local = out["pts_ee"][:128][out["pts_valid"][:128]]
    assert np.any(np.abs(v0_local[:, 2] - 0.01) < 1e-3)
    assert np.any(np.abs(v0_local[:, 2] - 0.06) < 1e-3)
    assert np.allclose(v0_local[:, 7], 1.0)
    v0_global = out["pts_ee"][128:256][out["pts_valid"][128:256]]
    assert np.allclose(v0_global[:, 7], 0.0)


def test_foveate_se3_invariance():
    rng = np.random.default_rng(7)
    d0, c0, k0 = _make_camera_and_depth(plane_z_m=0.50, thin_feature=True)
    d1, c1, k1 = _make_camera_and_depth(plane_z_m=0.52, thin_feature=False)
    c1[:3, :3] = _random_so3(rng)
    c1[:3, 3] = np.array([0.08, -0.05, 0.02])

    p_ee = np.array([0.01, -0.02, 0.44], dtype=np.float64)
    r_ee = _random_so3(rng)

    out_a = foveate_multiview_depth([d0, d1], [c0, c1], [k0, k1], p_ee, r_ee)

    # Apply an arbitrary rigid world SE(3) transform to cameras and EE together.
    r_w = _random_so3(rng)
    t_w = np.array([1.2, -0.7, 0.35], dtype=np.float64)
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = r_w
    t_mat[:3, 3] = t_w

    out_b = foveate_multiview_depth(
        [d0, d1],
        [t_mat @ c0, t_mat @ c1],
        [k0, k1],
        r_w @ p_ee + t_w,
        r_w @ r_ee,
    )

    assert np.array_equal(out_a["pts_valid"], out_b["pts_valid"])
    assert np.allclose(out_a["pts_ee"], out_b["pts_ee"], atol=1e-5)
    assert out_a["local_surface_valid"] == out_b["local_surface_valid"]
    assert np.allclose(out_a["local_surface_ee"], out_b["local_surface_ee"], atol=1e-5)


def test_estimate_surface_relative_shift_stick_and_slip():
    rng = np.random.default_rng(11)
    p_ee_prev = np.array([0.3, -0.1, 0.2], dtype=np.float64)
    dx_ee = np.array([0.015, -0.01, 0.005], dtype=np.float64)
    p_ee_curr = p_ee_prev + dx_ee
    r_ee_curr = _random_so3(rng)

    # Object point cluster inside radius_m and outside 1.5 cm TCP self-body sphere.
    offsets = rng.uniform(-0.02, 0.02, size=(64, 3)) + np.array([0.0, 0.0, 0.045])
    prev_pts = p_ee_prev + offsets
    valid = np.ones(64, dtype=bool)

    # Rigid co-motion (engaged/stick): object shifts identically to TCP -> delta == 0.
    curr_pts_stick = prev_pts + dx_ee
    delta_stick, ok_stick = estimate_surface_relative_shift(
        prev_pts, valid, curr_pts_stick, valid, p_ee_prev, p_ee_curr, r_ee_curr
    )
    assert ok_stick is True
    assert np.allclose(delta_stick, np.zeros(3), atol=1e-6)

    # Stationary object (missed/slip): object stays fixed -> delta == -r_ee_curr^T @ dx_ee.
    delta_slip, ok_slip = estimate_surface_relative_shift(
        prev_pts, valid, prev_pts, valid, p_ee_prev, p_ee_curr, r_ee_curr
    )
    expected_slip = -(r_ee_curr.T @ dx_ee)
    assert ok_slip is True
    assert np.allclose(delta_slip, expected_slip, atol=1e-6)

    # Empty / out-of-radius returns zeros and valid=False.
    far_pts = prev_pts + np.array([1.0, 0.0, 0.0])
    delta_empty, ok_empty = estimate_surface_relative_shift(
        far_pts, valid, far_pts, valid, p_ee_prev, p_ee_curr, r_ee_curr
    )
    assert ok_empty is False
    assert np.allclose(delta_empty, np.zeros(3))


def test_foveate_padding_and_empty_depth():
    d_empty = np.full((16, 16), np.nan, dtype=np.float32)
    c2b = np.eye(4, dtype=np.float64)
    k = np.array([[64.0, 0.0, 8.0], [0.0, 64.0, 8.0], [0.0, 0.0, 1.0]])
    out_empty = foveate_multiview_depth(
        [d_empty], [c2b], [k], np.zeros(3), np.eye(3), n_local=16, global_grid_hw=(4, 4)
    )
    assert out_empty["pts_ee"].shape == (32, 8)
    assert not np.any(out_empty["pts_valid"])
    assert out_empty["local_surface_valid"] is False

    # Sparse local points (< n_local) must zero-pad with pts_valid=False.
    d_sparse = np.full((16, 16), 1.5, dtype=np.float32)
    d_sparse[8, 8] = 0.50
    d_sparse[8, 9] = 0.50
    out_sparse = foveate_multiview_depth(
        [d_sparse],
        [c2b],
        [k],
        np.array([0.0, 0.0, 0.48]),
        np.eye(3),
        local_radius_m=0.05,
        n_local=16,
        global_grid_hw=(4, 4),
    )
    assert out_sparse["pts_valid"][:16].sum() == 2
    assert np.all(out_sparse["pts_ee"][2:16] == 0.0)


def test_history_rotation_invariance_clone_and_bias_cancellation():
    rng = np.random.default_rng(19)
    buf = ContactHistoryBuffer(max_len=6)
    r_ee = _random_so3(rng)

    u_list = [rng.normal(scale=0.02, size=3) for _ in range(4)]
    dx_list = [u * 0.7 + rng.normal(scale=0.003, size=3) for u in u_list]
    dp_list = [rng.normal(scale=0.004, size=3) for _ in range(4)]

    for i in range(4):
        buf.append(
            u_list[i],
            dx_list[i],
            dp_list[i],
            surf_valid=(i % 2 == 0),
            grip_cmd=0.5,
            grip_width_norm=0.4 - 0.05 * i,
        )

    # Clone independence.
    cloned = buf.clone()
    cloned.append(np.ones(3), np.zeros(3), np.zeros(3), False, 1.0, 0.1)
    assert len(buf) == 4
    assert len(cloned) == 5

    feat_a, valid_a = buf.to_ee_features(r_ee)
    assert feat_a.shape == (6, HIST_FEAT_DIM)
    assert feat_a.dtype == np.float32
    assert valid_a.tolist() == [True, True, True, True, False, False]

    # World SO(3) rotation invariance.
    r_w = _random_so3(rng)
    buf_rot = ContactHistoryBuffer(max_len=6)
    for i in range(4):
        buf_rot.append(
            r_w @ u_list[i],
            r_w @ dx_list[i],
            r_w @ dp_list[i],
            surf_valid=(i % 2 == 0),
            grip_cmd=0.5,
            grip_width_norm=0.4 - 0.05 * i,
        )
    feat_rot, valid_rot = buf_rot.to_ee_features(r_w @ r_ee)
    assert np.array_equal(valid_a, valid_rot)
    assert np.allclose(feat_a, feat_rot, atol=1e-5)

    # Exact common-mode stiffness bias cancellation on e_ee_diff.
    const_bias_base = np.array([0.017, -0.023, 0.011], dtype=np.float64)
    buf_biased = ContactHistoryBuffer(max_len=6)
    for i in range(4):
        # Shifting dx by -const_bias_base adds +const_bias_base to e = u - dx.
        buf_biased.append(
            u_list[i],
            dx_list[i] - const_bias_base,
            dp_list[i],
            surf_valid=(i % 2 == 0),
            grip_cmd=0.5,
            grip_width_norm=0.4 - 0.05 * i,
        )
    feat_biased, _ = buf_biased.to_ee_features(r_ee)
    assert not np.allclose(feat_a[:4, 6:9], feat_biased[:4, 6:9])
    assert np.allclose(feat_a[:4, 9:12], feat_biased[:4, 9:12], atol=1e-6)

    # Constant proportional stiffness shift cancels exactly in rho_diff (unit-norm u).
    buf_unit = ContactHistoryBuffer(max_len=6)
    buf_unit_shift = ContactHistoryBuffer(max_len=6)
    rho_shift = 0.25
    for i in range(4):
        u_unit = u_list[i] / np.linalg.norm(u_list[i])
        dx_i = dx_list[i]
        buf_unit.append(u_unit, dx_i, dp_list[i], True, 0.0, 0.5)
        buf_unit_shift.append(
            u_unit, dx_i + rho_shift * u_unit, dp_list[i], True, 0.0, 0.5
        )
    f_u, _ = buf_unit.to_ee_features(r_ee)
    f_us, _ = buf_unit_shift.to_ee_features(r_ee)
    assert not np.allclose(f_u[:4, 12], f_us[:4, 12])
    assert np.allclose(f_u[:4, 13], f_us[:4, 13], atol=1e-6)


def _dummy_obs(batch: int = 4, n_pts: int = 32, hist_len: int = 6):
    torch.manual_seed(0)
    pts_ee = torch.randn(batch, n_pts, 8)
    pts_valid = torch.ones(batch, n_pts, dtype=torch.bool)
    pts_valid[-1, :] = False  # Exercise all-invalid point cloud edge case.
    hist_feat = torch.randn(batch, hist_len, HIST_FEAT_DIM)
    hist_valid = torch.zeros(batch, hist_len, dtype=torch.bool)
    hist_valid[:-1, :3] = True  # Last element exercises empty history edge case.
    proprio = torch.randn(batch, 4)
    return pts_ee, pts_valid, hist_feat, hist_valid, proprio


def test_policy_b1_strictly_ignores_history():
    cfg = ContactActiveConfig(
        hidden_dim=64, num_heads=4, num_layers=2, use_history=False
    )
    policy = ContactActivePolicy(cfg)
    pts_ee, pts_valid, hist_a, hist_va, proprio = _dummy_obs()
    hist_b = torch.randn_like(hist_a) * 100.0
    hist_vb = torch.ones_like(hist_va)

    z_a = policy.encode(pts_ee, pts_valid, hist_a, hist_va, proprio)
    z_b = policy.encode(pts_ee, pts_valid, hist_b, hist_vb, proprio)
    z_none = policy.encode(pts_ee, pts_valid, None, None, proprio)

    assert torch.equal(z_a, z_b)
    assert torch.equal(z_a, z_none)
    assert torch.isfinite(z_a).all()


def test_policy_b2_b4_and_counterfactual_q():
    cfg = ContactActiveConfig(
        hidden_dim=64, num_heads=4, num_layers=2, use_history=True
    )
    policy = ContactActivePolicy(cfg)
    pts_ee, pts_valid, hist_feat, hist_valid, proprio = _dummy_obs()

    z = policy.encode(pts_ee, pts_valid, hist_feat, hist_valid, proprio)
    assert z.shape == (4, 64)
    assert torch.isfinite(z).all()

    # B2 / B4 actor + value + PPO evaluate_actions.
    action, log_prob = policy.sample_action(z)
    assert action.shape == (4, 3)
    assert torch.all((action >= -1.0) & (action <= 1.0))
    eval_lp, entropy, value = policy.evaluate_actions(z, action)
    assert torch.allclose(eval_lp, log_prob, atol=1e-6)
    assert entropy.shape == (4,)
    assert value.shape == (4,)

    # Counterfactual twin-Q loss and gradient flow.
    k = 5
    actions_k = torch.tanh(torch.randn(4, k, 3))
    targets_k = torch.randn(4, k)
    branch_valid_k = torch.ones(4, k, dtype=torch.bool)
    branch_valid_k[0, -1] = False
    branch_valid_k[-1, 1:] = (
        False  # Only 1 valid branch -> zero valid pairs for row -1.
    )

    losses = policy.compute_counterfactual_loss(
        z, actions_k, targets_k, branch_valid_k, contrast_weight=2.0
    )
    assert torch.isfinite(losses["loss"])
    assert losses["contrast_loss"].item() >= 0.0
    total = (
        losses["loss"] + value.pow(2).mean() - eval_lp.mean() - 0.01 * entropy.mean()
    )
    total.backward()

    grad_norms = [
        p.grad.norm().item() for p in policy.parameters() if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert policy.q1_head[0][0].weight.grad.norm().item() > 0.0
    assert policy.q2_head[0][0].weight.grad.norm().item() > 0.0

    # Verify exact pairwise counterfactual contrast loss against explicit pair loop.
    with torch.no_grad():
        q1, q2 = policy.q_values(z, actions_k)
        pair_terms = []
        for b in range(4):
            for i in range(k):
                for j in range(i + 1, k):
                    if branch_valid_k[b, i] and branch_valid_k[b, j]:
                        dy_ij = targets_k[b, i] - targets_k[b, j]
                        e1 = ((q1[b, i] - q1[b, j]) - dy_ij).pow(2)
                        e2 = ((q2[b, i] - q2[b, j]) - dy_ij).pow(2)
                        pair_terms.append(0.5 * (e1 + e2))
        expected_contrast = torch.stack(pair_terms).mean()
        assert torch.allclose(losses["contrast_loss"], expected_contrast, atol=1e-6)

    # Q-guided test-time action selection (both pure actor mean and candidate search).
    obs_dict = {
        "pts_ee": pts_ee,
        "pts_valid": pts_valid,
        "hist_feat": hist_feat,
        "hist_valid": hist_valid,
        "proprio": proprio,
    }
    act_mean = policy.select_action_q_guided(
        obs_dict, candidate_actions=None, n_random=0
    )
    with torch.no_grad():
        assert torch.allclose(act_mean, policy.actor_mean(z), atol=1e-6)

    act_q = policy.select_action_q_guided(
        obs_dict, candidate_actions=actions_k, n_random=16, noise_std=0.2
    )
    assert act_q.shape == (4, 3)
    assert torch.all((act_q >= -1.0) & (act_q <= 1.0))

    # Verify Q-guided selection picks the candidate with highest min(Q1, Q2).
    with torch.no_grad():
        cands = torch.tanh(torch.randn(4, 12, 3))
        picked = policy.select_action_q_guided(
            obs_dict, candidate_actions=cands, n_random=0
        )
        all_c = torch.cat([policy.actor_mean(z).unsqueeze(1), cands], dim=1)
        q1, q2 = policy.q_values(z, all_c)
        expected_best = all_c[torch.arange(4), torch.minimum(q1, q2).argmax(dim=-1)]
        assert torch.allclose(picked, expected_best, atol=1e-6)


def test_policy_invalid_action_dims_raises():
    policy = ContactActivePolicy(ContactActiveConfig(hidden_dim=32, num_layers=1))
    z = torch.zeros(2, 32)
    with pytest.raises(ValueError, match="Expected action with 2 or 3 dims"):
        policy.q_values(z, torch.zeros(2, 3, 4, 3))


def test_estimate_surface_relative_shift_fixed_roi_flat_surface_and_self_exclusion():
    rng = np.random.default_rng(23)
    r_ee_curr = _random_so3(rng)
    p_ee_prev = np.array([0.2, -0.1, 0.0], dtype=np.float64)
    dx_ee = np.array([0.015, -0.010, 0.0], dtype=np.float64)
    p_ee_curr = p_ee_prev + dx_ee

    # Large stationary flat surface at z = 0.04 m extending well past radius_m.
    gx, gy = np.meshgrid(
        np.linspace(-0.25, 0.25, 41), np.linspace(-0.25, 0.25, 41), indexing="ij"
    )
    plane_pts = np.stack(
        [
            p_ee_prev[0] + gx.reshape(-1),
            p_ee_prev[1] + gy.reshape(-1),
            np.full(gx.size, 0.04, dtype=np.float64),
        ],
        axis=-1,
    )
    plane_v = np.ones(plane_pts.shape[0], dtype=bool)

    # Sliding laterally over a large stationary plane must NOT cancel out.
    delta_flat, ok_flat = estimate_surface_relative_shift(
        plane_pts, plane_v, plane_pts, plane_v, p_ee_prev, p_ee_curr, r_ee_curr
    )
    expected_slip = -(r_ee_curr.T @ dx_ee)
    assert ok_flat is True
    assert np.allclose(delta_flat, expected_slip, atol=1e-5)

    # Self-body points within 0.015 m of TCP moving rigidly with TCP are excluded
    # when >= 8 exterior surface points remain.
    self_offsets = rng.uniform(-0.006, 0.006, size=(20, 3))
    prev_with_self = np.concatenate([plane_pts, p_ee_prev + self_offsets], axis=0)
    curr_with_self = np.concatenate([plane_pts, p_ee_curr + self_offsets], axis=0)
    valid_with_self = np.ones(prev_with_self.shape[0], dtype=bool)
    delta_no_self, ok_no_self = estimate_surface_relative_shift(
        prev_with_self,
        valid_with_self,
        curr_with_self,
        valid_with_self,
        p_ee_prev,
        p_ee_curr,
        r_ee_curr,
    )
    assert ok_no_self is True
    assert np.allclose(delta_no_self, expected_slip, atol=1e-5)


def test_foveate_roi_first_matches_dense_float64_and_surface_centroid_toggle():
    rng = np.random.default_rng(31)
    h, w = 48, 64
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    depth = (0.48 + 0.0015 * (xx - w / 2.0) - 0.001 * (yy - h / 2.0)).astype(np.float32)
    depth[20:26, 30:33] -= 0.025
    depth[0:4, 0:4] = np.nan

    k = np.array([[96.0, 0.0, w / 2.0], [0.0, 96.0, h / 2.0], [0.0, 0.0, 1.0]])
    c2b = np.eye(4, dtype=np.float64)
    c2b[:3, :3] = _random_so3(rng)
    c2b[:3, 3] = np.array([0.05, -0.04, 0.03])
    p_ee = c2b[:3, :3] @ np.array([0.0, 0.0, 0.45]) + c2b[:3, 3]
    r_ee = _random_so3(rng)

    out_fast = foveate_multiview_depth(
        [depth],
        [c2b],
        [k],
        p_ee,
        r_ee,
        local_radius_m=0.12,
        n_local=64,
        global_grid_hw=(6, 8),
        compute_surface_centroid=True,
    )
    out_no_surf = foveate_multiview_depth(
        [depth],
        [c2b],
        [k],
        p_ee,
        r_ee,
        local_radius_m=0.12,
        n_local=64,
        global_grid_hw=(6, 8),
        compute_surface_centroid=False,
    )
    assert np.array_equal(out_fast["pts_ee"], out_no_surf["pts_ee"])
    assert np.array_equal(out_fast["pts_valid"], out_no_surf["pts_valid"])
    assert out_no_surf["local_surface_valid"] is False
    assert np.all(out_no_surf["local_surface_ee"] == 0.0)

    # Dense float64 reference unprojection + finite-difference normals.
    d64 = depth.astype(np.float64)
    valid = np.isfinite(d64) & (d64 >= 0.03) & (d64 <= 2.5)
    d_safe = np.where(valid, d64, 0.0)
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pts_cam = np.stack(
        [(uu - k[0, 2]) * d_safe / k[0, 0], (vv - k[1, 2]) * d_safe / k[1, 1], d_safe],
        axis=-1,
    )
    # Central differences with one-sided fallback on valid neighbors.
    du = np.zeros_like(pts_cam)
    du_v = np.zeros((h, w), dtype=bool)
    dv = np.zeros_like(pts_cam)
    dv_v = np.zeros((h, w), dtype=bool)
    for r in range(h):
        for c in range(w):
            if not valid[r, c]:
                continue
            r_ok = c + 1 < w and valid[r, c + 1]
            l_ok = c > 0 and valid[r, c - 1]
            if r_ok and l_ok:
                du[r, c] = 0.5 * (pts_cam[r, c + 1] - pts_cam[r, c - 1])
                du_v[r, c] = True
            elif r_ok:
                du[r, c] = pts_cam[r, c + 1] - pts_cam[r, c]
                du_v[r, c] = True
            elif l_ok:
                du[r, c] = pts_cam[r, c] - pts_cam[r, c - 1]
                du_v[r, c] = True
            d_ok = r + 1 < h and valid[r + 1, c]
            u_ok = r > 0 and valid[r - 1, c]
            if d_ok and u_ok:
                dv[r, c] = 0.5 * (pts_cam[r + 1, c] - pts_cam[r - 1, c])
                dv_v[r, c] = True
            elif d_ok:
                dv[r, c] = pts_cam[r + 1, c] - pts_cam[r, c]
                dv_v[r, c] = True
            elif u_ok:
                dv[r, c] = pts_cam[r, c] - pts_cam[r - 1, c]
                dv_v[r, c] = True
    n_cam = np.cross(dv, du)
    norm = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    n_ok = valid & du_v & dv_v & (norm[..., 0] > 1e-8)
    n_cam = np.where(n_ok[..., None], n_cam / np.maximum(norm, 1e-8), 0.0)
    n_cam = np.where(
        np.sum(n_cam * pts_cam, axis=-1, keepdims=True) > 0.0, -n_cam, n_cam
    )

    pts_ee_hw = (pts_cam @ c2b[:3, :3].T + c2b[:3, 3] - p_ee) @ r_ee
    n_ee_hw = n_cam @ c2b[:3, :3].T @ r_ee
    dist_hw = np.linalg.norm(pts_ee_hw, axis=-1)
    loc_mask = valid & (dist_hw <= 0.12)
    idx = np.linspace(0, int(loc_mask.sum()) - 1, 64, dtype=np.int64)
    ref_loc_pts = pts_ee_hw[loc_mask][idx]
    ref_loc_n = n_ee_hw[loc_mask][idx]

    assert np.allclose(out_fast["pts_ee"][:64, 0:3], ref_loc_pts, atol=1e-4)
    assert np.allclose(out_fast["pts_ee"][:64, 3:6], ref_loc_n, atol=1e-4)

    r_idx = np.clip(((np.arange(6) + 0.5) * h / 6).astype(np.int64), 0, h - 1)
    c_idx = np.clip(((np.arange(8) + 0.5) * w / 8).astype(np.int64), 0, w - 1)
    grid = np.ix_(r_idx, c_idx)
    g_valid_ref = valid[grid].reshape(-1)
    assert np.array_equal(out_fast["pts_valid"][64:], g_valid_ref)
    assert np.allclose(
        out_fast["pts_ee"][64:][g_valid_ref, 0:3],
        pts_ee_hw[grid].reshape(-1, 3)[g_valid_ref],
        atol=1e-4,
    )
    assert np.allclose(
        out_fast["pts_ee"][64:][g_valid_ref, 3:6],
        n_ee_hw[grid].reshape(-1, 3)[g_valid_ref],
        atol=1e-4,
    )


def test_safe_mask_branchless_all_false_row():
    from rlinf.models.embodiment.contact_active_3d.policy import _safe_mask

    raw = torch.tensor(
        [
            [False, False, False, False],
            [False, True, False, True],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    raw_orig = raw.clone()
    valid, has_any, safe = _safe_mask(raw)

    assert torch.equal(raw, raw_orig)
    assert torch.equal(valid, raw_orig)
    assert has_any.tolist() == [False, True, True]
    assert safe[0].tolist() == [True, False, False, False]
    assert torch.equal(safe[1:], raw_orig[1:])


def test_counterfactual_loss_equal_per_group_td_weight():
    torch.manual_seed(42)
    policy = ContactActivePolicy(
        ContactActiveConfig(hidden_dim=32, num_heads=4, num_layers=1)
    )
    z = torch.randn(3, 32)
    k = 8
    actions_k = torch.tanh(torch.randn(3, k, 3))
    targets_k = torch.randn(3, k)
    # Row 0: 1-branch rollout group; Row 1: 8-branch cf group; Row 2: empty group.
    branch_valid_k = torch.zeros(3, k, dtype=torch.bool)
    branch_valid_k[0, 0] = True
    branch_valid_k[1, :] = True

    losses = policy.compute_counterfactual_loss(
        z, actions_k, targets_k, branch_valid_k, contrast_weight=0.0
    )
    with torch.no_grad():
        q1, q2 = policy.q_values(z, actions_k)
        td_row0 = 0.5 * (
            (q1[0, 0] - targets_k[0, 0]).pow(2) + (q2[0, 0] - targets_k[0, 0]).pow(2)
        )
        td_row1 = (
            0.5 * ((q1[1] - targets_k[1]).pow(2) + (q2[1] - targets_k[1]).pow(2)).mean()
        )
        expected_equal_td = 0.5 * (td_row0 + td_row1)
        flat_weighted_td = (td_row0 + 8.0 * td_row1) / 9.0
        assert torch.allclose(losses["td_loss"], expected_equal_td, atol=1e-6)
        assert not torch.allclose(losses["td_loss"], flat_weighted_td, atol=1e-4)
        assert torch.isfinite(losses["q_mean"])


def test_select_action_q_guided_generator_reproducibility():
    policy = ContactActivePolicy(
        ContactActiveConfig(hidden_dim=32, num_heads=4, num_layers=1)
    )
    obs = _dummy_obs(batch=2, n_pts=16, hist_len=6)
    g1 = torch.Generator().manual_seed(777)
    g2 = torch.Generator().manual_seed(777)
    a1 = policy.select_action_q_guided(obs, n_random=24, noise_std=0.3, generator=g1)
    a2 = policy.select_action_q_guided(obs, n_random=24, noise_std=0.3, generator=g2)
    assert torch.equal(a1, a2)
