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

"""Pure-3D local surface point-set and occupancy-grid encoders."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OCC_FREE: int = 0
OCC_SURFACE: int = 1
OCC_UNKNOWN: int = 2
NUM_OCC_STATES: int = 3

CONTACT_APPROACH: int = 0
CONTACT_GRASP_CARRY: int = 1
CONTACT_PUSH_PRESS: int = 2
CONTACT_RELEASE: int = 3
NUM_CONTACT_MODES: int = 4

POINT_FEATURE_DIM: int = 12
RAY_FEATURE_DIM: int = 10
V2_STATE_DIM: int = 15
_EDGE_FEATURE_DIM: int = 17
_ANCHOR_FEATURE_DIM: int = 16


def _sample_pixel_indices(num_pixels: int, count: int) -> np.ndarray:
    """Deterministically select ``min(num_pixels, count)`` uniform-stride indices."""
    k = min(num_pixels, count)
    if k <= 0:
        return np.empty((0,), dtype=np.int64)
    idx = np.floor((np.arange(k, dtype=np.float64) + 0.5) * (num_pixels / float(k)))
    return np.clip(idx.astype(np.int64), 0, num_pixels - 1)


def extract_calibrated_ray_tokens(
    active_masks: np.ndarray,
    intrinsics: np.ndarray,
    ee2cam: np.ndarray,
    *,
    num_rays: int = 32,
    is_wrist_flags: Sequence[bool] | None = None,
    dest_masks: np.ndarray | None = None,
    view_ages: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract deterministic EE-frame Plücker ray tokens from calibrated multi-view masks.

    Each 10-dim token encodes ``[d_ee(3), m_ee(3), is_wrist, is_target, is_dest, view_age]``,
    where ``d_ee`` is the unit ray direction and ``m_ee = c_ee x d_ee`` is the Plücker moment
    in the end-effector frame.
    """
    if num_rays < 0:
        raise ValueError(f"Expected non-negative num_rays, got {num_rays}")
    active_arr = np.asarray(active_masks)
    if active_arr.ndim != 3:
        raise ValueError(
            f"Expected active_masks [V, H, W], got {tuple(active_arr.shape)}"
        )
    v_cnt, h_img, w_img = active_arr.shape
    active_bool = active_arr > 0.5

    intr_arr = np.asarray(intrinsics, dtype=np.float64)
    if intr_arr.shape != (v_cnt, 4):
        raise ValueError(
            f"Expected intrinsics ({v_cnt}, 4), got {tuple(intr_arr.shape)}"
        )
    ee2cam_arr = np.asarray(ee2cam, dtype=np.float64)
    if ee2cam_arr.shape != (v_cnt, 4, 4):
        raise ValueError(
            f"Expected ee2cam ({v_cnt}, 4, 4), got {tuple(ee2cam_arr.shape)}"
        )

    dest_bool: np.ndarray | None = None
    if dest_masks is not None:
        dest_arr = np.asarray(dest_masks)
        if dest_arr.shape != (v_cnt, h_img, w_img):
            raise ValueError(
                f"Expected dest_masks {(v_cnt, h_img, w_img)}, got {tuple(dest_arr.shape)}"
            )
        dest_bool = dest_arr > 0.5

    if is_wrist_flags is None:
        wrist_flags = [v >= 1 for v in range(v_cnt)]
    else:
        wrist_flags = [bool(flag) for flag in is_wrist_flags]
        if len(wrist_flags) != v_cnt:
            raise ValueError(
                f"Expected is_wrist_flags length {v_cnt}, got {len(wrist_flags)}"
            )

    if view_ages is None:
        ages = [0.0] * v_cnt
    else:
        ages = [float(age) for age in view_ages]
        if len(ages) != v_cnt:
            raise ValueError(f"Expected view_ages length {v_cnt}, got {len(ages)}")

    ray_tokens = np.zeros((num_rays, RAY_FEATURE_DIM), dtype=np.float32)
    ray_valid = np.zeros((num_rays,), dtype=bool)
    if num_rays == 0 or v_cnt == 0:
        return ray_tokens, ray_valid

    base_quota = num_rays // v_cnt
    remainder = num_rays % v_cnt
    cursor = 0

    for v in range(v_cnt):
        q_v = base_quota + (1 if v < remainder else 0)
        if q_v <= 0:
            continue

        tgt_rc = np.argwhere(active_bool[v])
        dst_rc = (
            np.argwhere(dest_bool[v])
            if dest_bool is not None
            else np.empty((0, 2), dtype=np.int64)
        )
        has_tgt = len(tgt_rc) > 0
        has_dst = len(dst_rc) > 0
        if not has_tgt and not has_dst:
            continue

        if has_tgt and has_dst:
            if q_v == 1:
                n_tgt, n_dst = 1, 0
            else:
                n_dst = max(1, q_v // 4)
                n_tgt = q_v - n_dst
        elif has_tgt:
            n_tgt, n_dst = q_v, 0
        else:
            n_tgt, n_dst = 0, q_v

        fx, fy, cx, cy = intr_arr[v]
        if abs(fx) <= 0.0 or abs(fy) <= 0.0:
            raise ValueError(
                f"Expected non-zero focal lengths for view {v}, got fx={fx}, fy={fy}"
            )
        rot_e2c = ee2cam_arr[v, :3, :3]
        trans_e2c = ee2cam_arr[v, :3, 3]
        c_ee = -(rot_e2c.T @ trans_e2c)

        is_wrist = 1.0 if wrist_flags[v] else 0.0
        age_val = ages[v]

        for rc_pool, n_req, is_target_val, is_dest_val in (
            (tgt_rc, n_tgt, 1.0, 0.0),
            (dst_rc, n_dst, 0.0, 1.0),
        ):
            if n_req <= 0 or len(rc_pool) == 0:
                continue
            sel = rc_pool[_sample_pixel_indices(len(rc_pool), n_req)]
            v_rows = sel[:, 0].astype(np.float64)
            u_cols = sel[:, 1].astype(np.float64)

            d_cam = np.stack(
                (
                    (u_cols + 0.5 - cx) / fx,
                    (v_rows + 0.5 - cy) / fy,
                    np.ones_like(u_cols),
                ),
                axis=-1,
            )
            d_cam = d_cam / np.linalg.norm(d_cam, axis=-1, keepdims=True)
            d_ee = d_cam @ rot_e2c
            d_ee = d_ee / np.linalg.norm(d_ee, axis=-1, keepdims=True)
            m_ee = np.cross(c_ee[None, :], d_ee)

            k_emit = len(sel)
            end = cursor + k_emit
            ray_tokens[cursor:end, 0:3] = d_ee.astype(np.float32)
            ray_tokens[cursor:end, 3:6] = m_ee.astype(np.float32)
            ray_tokens[cursor:end, 6] = is_wrist
            ray_tokens[cursor:end, 7] = is_target_val
            ray_tokens[cursor:end, 8] = is_dest_val
            ray_tokens[cursor:end, 9] = age_val
            ray_valid[cursor:end] = True
            cursor = end

    return ray_tokens, ray_valid


def transform_plucker_rays_rigid(
    ray_tokens: np.ndarray,
    ray_valid: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray:
    """Apply an exact rigid SE(3) transform ``p' = rot @ p + trans`` to Plücker rays."""
    rays_in = np.asarray(ray_tokens)
    if rays_in.ndim != 2 or rays_in.shape[1] != RAY_FEATURE_DIM:
        raise ValueError(
            f"Expected ray_tokens [K, {RAY_FEATURE_DIM}], got {tuple(rays_in.shape)}"
        )
    valid = np.asarray(ray_valid, dtype=bool)
    if valid.shape != (rays_in.shape[0],):
        raise ValueError(
            f"Expected ray_valid ({rays_in.shape[0]},), got {tuple(valid.shape)}"
        )
    rot_m = np.asarray(rot, dtype=np.float64)
    trans_v = np.asarray(trans, dtype=np.float64)
    if rot_m.shape != (3, 3):
        raise ValueError(f"Expected rot (3, 3), got {tuple(rot_m.shape)}")
    if trans_v.shape != (3,):
        raise ValueError(f"Expected trans (3,), got {tuple(trans_v.shape)}")

    rays = rays_in.astype(np.float64, copy=False)
    out = np.zeros_like(rays, dtype=np.float64)
    if np.any(valid):
        d = rays[valid, 0:3]
        m = rays[valid, 3:6]
        d_new = d @ rot_m.T
        d_norm = np.maximum(np.linalg.norm(d_new, axis=-1, keepdims=True), 1e-12)
        d_new = d_new / d_norm
        m_new = m @ rot_m.T + np.cross(trans_v[None, :], d_new)
        out[valid, 0:3] = d_new
        out[valid, 3:6] = m_new
        out[valid, 6:10] = rays[valid, 6:10]
    return out.astype(rays_in.dtype, copy=False)


def compute_surface_goal_flow(
    points_ee: torch.Tensor | np.ndarray,
    ee_pose_base: torch.Tensor | np.ndarray,
    obj_pose_t_base: torch.Tensor | np.ndarray,
    obj_pose_goal_base: torch.Tensor | np.ndarray,
    active_mask: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor | np.ndarray:
    """Compute exact rigid per-surface-point 3D goal flow ``goal_delta_p_ee`` in current EE frame.

    Given a rigid object moving from ``obj_pose_t_base`` to ``obj_pose_goal_base`` in base frame
    while the end-effector is at ``ee_pose_base``, each point ``p_ee`` on the object moves by:
    ``goal_delta_p_ee = (dR_ee - I) @ p_ee + dt_ee``, where
    ``dT_ee = T_ee^{-1} @ T_obj_goal @ T_obj_t^{-1} @ T_ee``.
    """
    is_numpy = isinstance(points_ee, np.ndarray)
    pts = torch.as_tensor(points_ee, dtype=torch.float64)
    unbatched = pts.ndim == 2
    if unbatched:
        if pts.shape[-1] != 3:
            raise ValueError(f"Expected points_ee [N, 3], got {tuple(pts.shape)}")
        pts_b = pts.unsqueeze(0)
    elif pts.ndim == 3 and pts.shape[-1] == 3:
        pts_b = pts
    else:
        raise ValueError(
            f"Expected points_ee [N, 3] or [B, N, 3], got {tuple(pts.shape)}"
        )

    def _to_se3(mat: torch.Tensor | np.ndarray, name: str) -> torch.Tensor:
        t = torch.as_tensor(mat, dtype=torch.float64, device=pts_b.device)
        if t.ndim == 2 and t.shape == (4, 4):
            t = t.unsqueeze(0)
        if t.ndim != 3 or t.shape[1:] != (4, 4):
            raise ValueError(
                f"Expected {name} [4, 4] or [B, 4, 4], got {tuple(t.shape)}"
            )
        if t.shape[0] == 1 and pts_b.shape[0] > 1:
            t = t.expand(pts_b.shape[0], -1, -1)
        return t

    t_ee = _to_se3(ee_pose_base, "ee_pose_base")
    t_0 = _to_se3(obj_pose_t_base, "obj_pose_t_base")
    t_1 = _to_se3(obj_pose_goal_base, "obj_pose_goal_base")

    r_ee, p_ee = t_ee[:, :3, :3], t_ee[:, :3, 3]
    r_0, p_0 = t_0[:, :3, :3], t_0[:, :3, 3]
    r_1, p_1 = t_1[:, :3, :3], t_1[:, :3, 3]

    # Object rigid motion in base frame: x_base' = R_rel @ x_base + t_rel
    r_rel_b = torch.bmm(r_1, r_0.transpose(1, 2))
    t_rel_b = p_1 - torch.bmm(r_rel_b, p_0.unsqueeze(-1)).squeeze(-1)

    # Conjugate into current EE frame: dT_ee = T_ee^{-1} @ dT_base @ T_ee
    r_ee_t = r_ee.transpose(1, 2)
    dr_ee = torch.bmm(r_ee_t, torch.bmm(r_rel_b, r_ee))
    dt_ee = torch.bmm(
        r_ee_t,
        (torch.bmm(r_rel_b, p_ee.unsqueeze(-1)).squeeze(-1) + t_rel_b - p_ee).unsqueeze(
            -1
        ),
    ).squeeze(-1)

    pts_goal = torch.bmm(pts_b, dr_ee.transpose(1, 2)) + dt_ee.unsqueeze(1)
    delta = pts_goal - pts_b

    if active_mask is not None:
        mask = torch.as_tensor(active_mask, dtype=torch.float64, device=pts_b.device)
        if unbatched:
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).unsqueeze(-1)
            elif mask.ndim == 2 and mask.shape[1] == 1:
                mask = mask.unsqueeze(0)
            else:
                raise ValueError(
                    "Expected active_mask [N] or [N, 1] for unbatched points, "
                    f"got {tuple(mask.shape)}"
                )
        else:
            if mask.ndim == 2:
                mask = mask.unsqueeze(-1)
            elif mask.ndim != 3 or mask.shape[2] != 1:
                raise ValueError(
                    "Expected active_mask [B, N] or [B, N, 1] for batched points, "
                    f"got {tuple(mask.shape)}"
                )
        if mask.shape[:2] != pts_b.shape[:2]:
            raise ValueError(
                f"active_mask shape {tuple(mask.shape[:2])} does not match "
                f"points shape {tuple(pts_b.shape[:2])}"
            )
        delta = torch.where(mask > 0.5, delta, torch.zeros_like(delta))

    out = delta.squeeze(0) if unbatched else delta
    if is_numpy:
        return out.cpu().numpy().astype(points_ee.dtype, copy=False)
    return out.to(dtype=points_ee.dtype)


def stratified_fps_anchors(
    p_ee: torch.Tensor,
    active: torch.Tensor,
    valid_mask: torch.Tensor,
    num_anchors: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``num_anchors`` points via deterministic, permutation-invariant stratified FPS.

    Prioritizes valid ``active > 0.5`` surfels first, then fills remaining slots from inactive
    valid surfels using farthest-point distance to all already-selected anchors.
    """
    b, n, _ = p_ee.shape
    device = p_ee.device
    pts = p_ee.float()
    valid = valid_mask.bool()
    act = valid & (active > 0.5)

    # Permutation-invariant initial seed: point farthest from the active (or valid) centroid.
    has_act = act.any(dim=1, keepdim=True)
    seed_pool = torch.where(has_act, act, valid)
    pool_f = seed_pool.float().unsqueeze(-1)
    centroid = (pts * pool_f).sum(dim=1, keepdim=True) / pool_f.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    seed_dist2 = (pts - centroid).pow(2).sum(dim=-1)

    neg_inf = torch.full((b, n), -1.0, device=device, dtype=torch.float32)
    min_dist2 = torch.full((b, n), float("inf"), device=device, dtype=torch.float32)
    selected = torch.zeros((b, n), device=device, dtype=torch.bool)
    anchor_idx = torch.zeros((b, num_anchors), device=device, dtype=torch.long)
    anchor_valid = torch.zeros((b, num_anchors), device=device, dtype=torch.bool)
    batch_arange = torch.arange(b, device=device)

    for step in range(num_anchors):
        unselected_valid = valid & (~selected)
        unselected_act = act & (~selected)
        if step == 0:
            scores = torch.where(seed_pool, seed_dist2, neg_inf)
        else:
            use_act = unselected_act.any(dim=1, keepdim=True)
            act_scores = torch.where(unselected_act, min_dist2, neg_inf)
            all_scores = torch.where(unselected_valid, min_dist2, neg_inf)
            scores = torch.where(use_act, act_scores, all_scores)

        best_val, best_idx = scores.max(dim=1)
        step_valid = best_val >= 0.0
        safe_idx = torch.where(step_valid, best_idx, torch.zeros_like(best_idx))
        anchor_idx[:, step] = safe_idx
        anchor_valid[:, step] = step_valid

        selected[batch_arange, safe_idx] |= step_valid
        chosen_p = pts[batch_arange, safe_idx].unsqueeze(1)
        d2 = (pts - chosen_p).pow(2).sum(dim=-1)
        min_dist2 = torch.where(
            step_valid.unsqueeze(1), torch.minimum(min_dist2, d2), min_dist2
        )

    return anchor_idx, anchor_valid


class _FourierPosEnc3D(nn.Module):
    """Multi-band 3D sinusoidal encoding for metric EE-frame coordinates."""

    def __init__(self, dim: int, num_bands: int = 16, max_freq: float = 128.0) -> None:
        super().__init__()
        freqs = torch.exp(
            torch.linspace(0.0, math.log(max_freq), num_bands, dtype=torch.float32)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(3 * (1 + 2 * num_bands), dim)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = coords.float().unsqueeze(-1) * self.freqs
        enc = torch.cat(
            (
                coords.float(),
                torch.sin(angles).flatten(-2),
                torch.cos(angles).flatten(-2),
            ),
            dim=-1,
        )
        return self.proj(enc.to(dtype=self.proj.weight.dtype))


class _LocalGeoAttentionBlock(nn.Module):
    """Local kNN 3D relative-position attention + anchor self-attention + MLP."""

    def __init__(
        self, dim: int, heads: int, mlp_ratio: float, *, use_qk_norm: bool = True
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5

        self.norm_loc_q = nn.LayerNorm(dim)
        self.norm_loc_kv = nn.LayerNorm(dim)
        self.loc_q = nn.Linear(dim, dim)
        self.loc_kv = nn.Linear(dim, 2 * dim)
        self.loc_q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.loc_k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.loc_proj = nn.Linear(dim, dim)

        self.norm_sa = nn.LayerNorm(dim)
        self.sa_qkv = nn.Linear(dim, 3 * dim)
        self.sa_q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.sa_k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if use_qk_norm else nn.Identity()
        )
        self.sa_proj = nn.Linear(dim, dim)

        hidden = int(round(dim * mlp_ratio))
        self.norm_mlp = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_feat: torch.Tensor,
        loc_rpe: torch.Tensor,
        nbr_valid: torch.Tensor,
        glob_rpe: torch.Tensor,
        anchor_valid: torch.Tensor,
    ) -> torch.Tensor:
        b, m, d = x.shape
        k = edge_feat.shape[2]
        h_cnt, hd = self.heads, self.head_dim

        # 1. Local kNN relative-position attention over 3D neighbor surfels.
        q_l = self.loc_q(self.norm_loc_q(x)).view(b, m, h_cnt, hd)
        kv_l = self.loc_kv(self.norm_loc_kv(edge_feat)).view(b, m, k, 2, h_cnt, hd)
        k_l, v_l = kv_l.permute(3, 0, 1, 4, 2, 5).unbind(0)  # [B, M, H, K, Dh]
        q_l = self.loc_q_norm(q_l).to(dtype=v_l.dtype)
        k_l = self.loc_k_norm(k_l).to(dtype=v_l.dtype)

        logits = torch.einsum("bmhd,bmhkd->bmhk", q_l, k_l) * self.scale + loc_rpe.to(
            dtype=v_l.dtype
        )
        has_nbr = nbr_valid.any(dim=-1, keepdim=True)  # [B, M, 1]
        safe_nbr = torch.where(has_nbr, nbr_valid, torch.ones_like(nbr_valid))
        logits = logits.masked_fill(~safe_nbr.unsqueeze(2), float("-inf"))
        weights = torch.softmax(logits.float(), dim=-1).to(dtype=v_l.dtype)
        loc_out = torch.einsum("bmhk,bmhkd->bmhd", weights, v_l).reshape(b, m, d)
        loc_out = loc_out * has_nbr.to(dtype=loc_out.dtype)
        x = x + self.loc_proj(loc_out)

        # 2. Anchor-to-anchor 3D relative-position self-attention.
        qkv = self.sa_qkv(self.norm_sa(x)).view(b, m, 3, h_cnt, hd)
        q, k_s, v_s = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.sa_q_norm(q).to(dtype=v_s.dtype)
        k_s = self.sa_k_norm(k_s).to(dtype=v_s.dtype)

        has_any = anchor_valid.any(dim=1, keepdim=True)  # [B, 1]
        safe_key = torch.where(has_any, anchor_valid, torch.ones_like(anchor_valid))
        attn_bias = glob_rpe.to(dtype=q.dtype).masked_fill(
            ~safe_key[:, None, None, :], float("-inf")
        )
        sa_out = (
            F.scaled_dot_product_attention(q, k_s, v_s, attn_mask=attn_bias)
            .transpose(1, 2)
            .reshape(b, m, d)
        )
        x = x + self.sa_proj(sa_out)

        # 3. Feed-forward network, zeroing invalid padded anchor slots.
        x = x + self.fc2(F.gelu(self.fc1(self.norm_mlp(x)), approximate="tanh"))
        return x * anchor_valid.unsqueeze(-1).to(dtype=x.dtype)


class Local3DPointEncoder(nn.Module):
    """Encode camera-order-free visible surface points ``S: [B, N, 12]`` into 3D anchor tokens."""

    def __init__(
        self,
        dim: int = 512,
        num_anchors: int = 256,
        knn_k: int = 32,
        num_layers: int = 4,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        *,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_anchors = num_anchors
        self.knn_k = knn_k
        self.num_layers = num_layers
        self.heads = heads

        self.anchor_pos_enc = _FourierPosEnc3D(dim)
        self.anchor_proj = nn.Sequential(
            nn.Linear(_ANCHOR_FEATURE_DIM, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(_EDGE_FEATURE_DIM, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.loc_rpe_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.SiLU(),
            nn.Linear(64, num_layers * heads),
        )
        self.glob_rpe_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.SiLU(),
            nn.Linear(64, num_layers * heads),
        )
        self.blocks = nn.ModuleList(
            [
                _LocalGeoAttentionBlock(dim, heads, mlp_ratio, use_qk_norm=use_qk_norm)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self, points: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``points [B, N, 12]`` + ``valid_mask [B, N]`` -> ``(tokens [B, M, D], valid [B, M])``."""
        if points.ndim != 3 or points.shape[-1] != POINT_FEATURE_DIM:
            raise ValueError(
                f"Expected points [B, N, {POINT_FEATURE_DIM}], got {tuple(points.shape)}"
            )
        if valid_mask.shape != points.shape[:2]:
            raise ValueError(
                f"Expected valid_mask {tuple(points.shape[:2])}, got {tuple(valid_mask.shape)}"
            )

        b, n, _ = points.shape
        dtype = self.anchor_proj[0].weight.dtype
        valid = valid_mask.bool()
        pts_clean = torch.where(
            valid.unsqueeze(-1),
            points.float(),
            torch.zeros_like(points, dtype=torch.float32),
        )
        p_all = pts_clean[..., 0:3]
        n_all = pts_clean[..., 3:6]
        unc_all = pts_clean[..., 6:7]
        act_all = pts_clean[..., 7:8]
        goal_all = pts_clean[..., 8:11]
        mode_idx = pts_clean[..., 11].round().long().clamp(0, NUM_CONTACT_MODES - 1)
        mode_oh = F.one_hot(mode_idx, num_classes=NUM_CONTACT_MODES).float()

        anchor_idx, anchor_valid = stratified_fps_anchors(
            p_all, act_all.squeeze(-1), valid, self.num_anchors
        )
        m = self.num_anchors
        idx3 = anchor_idx.unsqueeze(-1).expand(-1, -1, 3)
        idx1 = anchor_idx.unsqueeze(-1)
        idx4 = anchor_idx.unsqueeze(-1).expand(-1, -1, NUM_CONTACT_MODES)

        p_i = torch.gather(p_all, 1, idx3)
        n_i = torch.gather(n_all, 1, idx3)
        unc_i = torch.gather(unc_all, 1, idx1)
        act_i = torch.gather(act_all, 1, idx1)
        goal_i = torch.gather(goal_all, 1, idx3)
        mode_i = torch.gather(mode_oh, 1, idx4)

        # kNN in 3D Euclidean p_ee space (invalid points masked to +inf).
        k_eff = min(self.knn_k, n)
        dists = torch.cdist(p_i, p_all, p=2.0)
        dists = dists.masked_fill(~valid[:, None, :], float("inf"))
        knn_dist, knn_idx = torch.topk(
            dists, k=k_eff, dim=-1, largest=False, sorted=True
        )
        nbr_valid = torch.isfinite(knn_dist) & anchor_valid.unsqueeze(-1)
        safe_knn_dist = torch.where(nbr_valid, knn_dist, torch.zeros_like(knn_dist))

        flat_idx = knn_idx.reshape(b, m * k_eff)
        p_j = torch.gather(p_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
            b, m, k_eff, 3
        )
        n_j = torch.gather(n_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
            b, m, k_eff, 3
        )
        unc_j = torch.gather(unc_all, 1, flat_idx.unsqueeze(-1)).view(b, m, k_eff, 1)
        act_j = torch.gather(act_all, 1, flat_idx.unsqueeze(-1)).view(b, m, k_eff, 1)
        goal_j = torch.gather(
            goal_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)
        ).view(b, m, k_eff, 3)
        mode_j = torch.gather(
            mode_oh, 1, flat_idx.unsqueeze(-1).expand(-1, -1, NUM_CONTACT_MODES)
        ).view(b, m, k_eff, NUM_CONTACT_MODES)

        dp = p_j - p_i.unsqueeze(2)
        dist_col = safe_knn_dist.unsqueeze(-1)
        n_dot = (n_i.unsqueeze(2) * n_j).sum(dim=-1, keepdim=True)
        raw_edge = torch.cat(
            (dp, dist_col, n_j, n_dot, unc_j, act_j, goal_j, mode_j), dim=-1
        )
        raw_edge = torch.where(
            nbr_valid.unsqueeze(-1), raw_edge, torch.zeros_like(raw_edge)
        )
        edge_feat = self.edge_proj(raw_edge.to(dtype=dtype))

        loc_geom = torch.cat((dp, dist_col, n_dot), dim=-1)
        loc_geom = torch.where(
            nbr_valid.unsqueeze(-1), loc_geom, torch.zeros_like(loc_geom)
        )
        loc_rpes = (
            self.loc_rpe_mlp(loc_geom.to(dtype=dtype))
            .view(b, m, k_eff, self.num_layers, self.heads)
            .permute(3, 0, 1, 4, 2)
        )  # [L, B, M, H, K]

        dp_g = p_i.unsqueeze(1) - p_i.unsqueeze(2)  # [B, M, M, 3]: p_j - p_i
        dist_g = dp_g.norm(dim=-1, keepdim=True)
        ndot_g = (n_i.unsqueeze(2) * n_i.unsqueeze(1)).sum(dim=-1, keepdim=True)
        glob_geom = torch.cat((dp_g, dist_g, ndot_g), dim=-1)
        glob_rpes = (
            self.glob_rpe_mlp(glob_geom.to(dtype=dtype))
            .view(b, m, m, self.num_layers, self.heads)
            .permute(3, 0, 4, 1, 2)
        )  # [L, B, H, M, M]

        anchor_raw = torch.cat(
            (p_i, p_i.norm(dim=-1, keepdim=True), n_i, unc_i, act_i, goal_i, mode_i),
            dim=-1,
        )
        x = self.anchor_proj(anchor_raw.to(dtype=dtype)) + self.anchor_pos_enc(p_i)
        x = x * anchor_valid.unsqueeze(-1).to(dtype=dtype)

        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                edge_feat,
                loc_rpes[layer_idx],
                nbr_valid,
                glob_rpes[layer_idx],
                anchor_valid,
            )
        return self.out_norm(x) * anchor_valid.unsqueeze(-1).to(
            dtype=x.dtype
        ), anchor_valid


class OccupancyGridEncoder(nn.Module):
    """Compact 3D ResNet Conv stem (~5.7M params) encoding ``G [B, X, Y, Z]`` into 64 tokens."""

    def __init__(
        self, dim: int = 512, out_grid: tuple[int, int, int] = (4, 4, 4)
    ) -> None:
        super().__init__()
        self.out_grid = (int(out_grid[0]), int(out_grid[1]), int(out_grid[2]))
        n_tokens = self.out_grid[0] * self.out_grid[1] * self.out_grid[2]

        self.conv1 = nn.Conv3d(
            NUM_OCC_STATES + 3, 64, kernel_size=3, stride=2, padding=1
        )
        self.norm1 = nn.GroupNorm(8, 64)
        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1)
        self.norm2 = nn.GroupNorm(8, 128)
        self.res2a = nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1)
        self.res2a_norm = nn.GroupNorm(8, 128)
        self.res2b = nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1)
        self.res2b_norm = nn.GroupNorm(8, 128)

        self.conv3 = nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1)
        self.norm3 = nn.GroupNorm(16, 256)
        self.res3a = nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1)
        self.res3a_norm = nn.GroupNorm(16, 256)
        self.res3b = nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1)
        self.res3b_norm = nn.GroupNorm(16, 256)

        self.pool = nn.AdaptiveAvgPool3d(self.out_grid)
        self.proj = nn.Conv3d(256, dim, kernel_size=1)
        self.pos_enc = _FourierPosEnc3D(dim, num_bands=8, max_freq=16.0)
        self.grid_pos_emb = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.out_norm = nn.LayerNorm(dim)

        coords = self._make_grid_coords(self.out_grid, device=torch.device("cpu"))
        self.register_buffer("out_coords", coords.reshape(-1, 3), persistent=False)

    @staticmethod
    def _make_grid_coords(
        shape: tuple[int, int, int], device: torch.device
    ) -> torch.Tensor:
        xs = torch.linspace(-1.0, 1.0, shape[0], device=device, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, shape[1], device=device, dtype=torch.float32)
        zs = torch.linspace(-1.0, 1.0, shape[2], device=device, dtype=torch.float32)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        return torch.stack((gx, gy, gz), dim=-1)

    def forward(self, occ_grid: torch.Tensor) -> torch.Tensor:
        """Encode ``occ_grid [B, X, Y, Z]`` ({0=free, 1=surface, 2=unknown}) -> ``[B, 64, D]``."""
        if occ_grid.ndim != 4:
            raise ValueError(
                f"Expected occ_grid [B, X, Y, Z], got {tuple(occ_grid.shape)}"
            )
        b, gx, gy, gz = occ_grid.shape
        dtype = self.conv1.weight.dtype
        occ_oh = (
            F.one_hot(
                occ_grid.long().clamp(0, NUM_OCC_STATES - 1), num_classes=NUM_OCC_STATES
            )
            .permute(0, 4, 1, 2, 3)
            .to(dtype=dtype)
        )
        coords = (
            self._make_grid_coords((gx, gy, gz), occ_grid.device)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .expand(b, -1, -1, -1, -1)
            .to(dtype=dtype)
        )
        h = F.silu(self.norm1(self.conv1(torch.cat((occ_oh, coords), dim=1))))
        h = F.silu(self.norm2(self.conv2(h)))
        h = h + F.silu(
            self.res2b_norm(self.res2b(F.silu(self.res2a_norm(self.res2a(h)))))
        )
        h = F.silu(self.norm3(self.conv3(h)))
        h = h + F.silu(
            self.res3b_norm(self.res3b(F.silu(self.res3a_norm(self.res3a(h)))))
        )
        tokens = self.proj(self.pool(h)).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_enc(self.out_coords).unsqueeze(0) + self.grid_pos_emb
        return self.out_norm(tokens)


class CalibratedRayEncoder(nn.Module):
    """Encode calibrated EE-frame Plücker ray tokens ``[B, K, 10]`` into scene tokens."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.dim = dim
        self.moment_pos_enc = _FourierPosEnc3D(dim)
        self.ray_proj = nn.Sequential(
            nn.Linear(RAY_FEATURE_DIM, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self, ray_tokens: torch.Tensor, ray_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``ray_tokens [B, K, 10]`` + ``ray_valid [B, K]`` -> ``([B, K, D], [B, K])``."""
        if ray_tokens.ndim != 3 or ray_tokens.shape[-1] != RAY_FEATURE_DIM:
            raise ValueError(
                f"Expected ray_tokens [B, K, {RAY_FEATURE_DIM}], got {tuple(ray_tokens.shape)}"
            )
        if ray_valid.shape != ray_tokens.shape[:2]:
            raise ValueError(
                f"Expected ray_valid {tuple(ray_tokens.shape[:2])}, got {tuple(ray_valid.shape)}"
            )
        dtype = self.ray_proj[0].weight.dtype
        valid = ray_valid.bool()
        rays_clean = torch.where(
            valid.unsqueeze(-1),
            ray_tokens.float(),
            torch.zeros_like(ray_tokens, dtype=torch.float32),
        )
        h = self.ray_proj(rays_clean.to(dtype=dtype)) + self.moment_pos_enc(
            rays_clean[..., 3:6]
        )
        tokens = self.out_norm(h) * valid.unsqueeze(-1).to(dtype=h.dtype)
        return tokens, valid
