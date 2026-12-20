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

"""High-MFU pure-PyTorch GPU geometry, degradation, projection, and Morton voxel ops.

Unified V2 pixel-center contract (shared across MuJoCo, SAPIEN, DexYCB,
``gpu_ops``, and ``asset_geometry``): OpenCV integer pixel-center convention
where pixel indices ``u in {0, ..., W-1}``, ``v in {0, ..., H-1}`` satisfy
``x_c = (u - cx) * z / fx``, ``y_c = (v - cy) * z / fy`` and projection
``u = round(fx * x_c / z + cx)``, ``v = round(fy * y_c / z + cy)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .raw_schema import DEPTH_SCALE_M, SEG_AGENT

_MORTON_SENTINEL: int = 1 << 30


def _unproject_cam_xyz(
    z: torch.Tensor, cam_K: torch.Tensor, cam2world: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Back-project metric depth ``[N, H, W]`` into camera and world ``[N, H, W, 3]``.

    Uses the unified V2 OpenCV integer pixel-center convention:
    ``x_c = (u - cx) * z / fx``, ``y_c = (v - cy) * z / fy``.
    """
    n, h, w = z.shape
    dev = z.device
    u = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w)
    v = torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1)
    k = cam_K.to(dtype=torch.float32)
    x_c = (u - k[:, 0, 2].view(n, 1, 1)) * z / k[:, 0, 0].view(n, 1, 1).clamp_min(1e-6)
    y_c = (v - k[:, 1, 2].view(n, 1, 1)) * z / k[:, 1, 1].view(n, 1, 1).clamp_min(1e-6)
    xyz_c = torch.stack((x_c, y_c, z), dim=-1)
    c2w = cam2world.to(dtype=torch.float32)
    rot, trans = c2w[:, :3, :3], c2w[:, :3, 3]
    xyz_w = torch.bmm(
        xyz_c.reshape(n, h * w, 3), rot.transpose(1, 2)
    ) + trans.unsqueeze(1)
    return xyz_c, xyz_w.reshape(n, h, w, 3)


def unproject_depth_batch(
    depth_0p1mm: torch.Tensor,
    cam_K: torch.Tensor,
    cam2world: torch.Tensor,
    seg_id: torch.Tensor | None = None,
    min_d: float = 0.05,
    max_d: float = 2.5,
    *,
    edge_thresh_m: float = 0.04,
    compute_normals: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject batched ``uint16`` depth (0.1 mm) to world ``(xyz, normals, valid)``.

    Excludes ``seg_id == SEG_AGENT (1)``, out-of-range depths, 4-neighbor depth
    discontinuities, 1-px borders, and zero normals. Never reads ``seg_id >= 2``.
    Set ``compute_normals=False`` to skip normal cross-products when normals will be
    recomputed after depth degradation.
    """
    lead = depth_0p1mm.shape[:-2]
    h, w = depth_0p1mm.shape[-2], depth_0p1mm.shape[-1]
    n = math.prod(lead) if lead else 1

    z = depth_0p1mm.reshape(n, h, w).to(dtype=torch.float32) * DEPTH_SCALE_M
    k_flat, c2w_flat = cam_K.reshape(n, 3, 3), cam2world.reshape(n, 4, 4)
    val_d = (z > min_d) & (z < max_d) & torch.isfinite(z)
    if seg_id is not None:
        val_d = val_d & (seg_id.reshape(n, h, w) != SEG_AGENT)

    xyz_c, xyz_w = _unproject_cam_xyz(z, k_flat, c2w_flat)
    nrm_w = torch.zeros_like(xyz_w)
    valid = torch.zeros_like(val_d)
    if h >= 3 and w >= 3:
        zc = z[:, 1:-1, 1:-1]
        nbr_ok = (
            val_d[:, 1:-1, 1:-1]
            & val_d[:, 1:-1, :-2]
            & val_d[:, 1:-1, 2:]
            & val_d[:, :-2, 1:-1]
            & val_d[:, 2:, 1:-1]
        )
        edge_ok = (
            ((z[:, 1:-1, :-2] - zc).abs() < edge_thresh_m)
            & ((z[:, 1:-1, 2:] - zc).abs() < edge_thresh_m)
            & ((z[:, :-2, 1:-1] - zc).abs() < edge_thresh_m)
            & ((z[:, 2:, 1:-1] - zc).abs() < edge_thresh_m)
        )
        if compute_normals:
            dx = xyz_c[:, 1:-1, 2:] - xyz_c[:, 1:-1, :-2]
            dy = xyz_c[:, 2:, 1:-1] - xyz_c[:, :-2, 1:-1]
            cross = torch.linalg.cross(dy, dx, dim=-1)
            norm = torch.linalg.norm(cross, dim=-1)
            ok_int = nbr_ok & edge_ok & (norm > 1e-8)
            unit = cross / norm.clamp_min(1e-8).unsqueeze(-1)
            dot_cam = (unit * xyz_c[:, 1:-1, 1:-1]).sum(dim=-1, keepdim=True)
            unit = torch.where(dot_cam > 0.0, -unit, unit)
            unit = torch.where(ok_int.unsqueeze(-1), unit, 0.0)
            rot = c2w_flat[:, :3, :3].to(dtype=torch.float32)
            n_int_w = torch.bmm(
                unit.reshape(n, (h - 2) * (w - 2), 3), rot.transpose(1, 2)
            )
            nrm_w[:, 1:-1, 1:-1] = n_int_w.reshape(n, h - 2, w - 2, 3)
            valid[:, 1:-1, 1:-1] = ok_int
        else:
            valid[:, 1:-1, 1:-1] = nbr_ok & edge_ok

    xyz_w = torch.where(valid.unsqueeze(-1), xyz_w, 0.0)
    return (
        xyz_w.reshape(*lead, h, w, 3),
        nrm_w.reshape(*lead, h, w, 3),
        valid.reshape(*lead, h, w),
    )


def _world_occlusion_mask(
    xyz_w: torch.Tensor,
    valid: torch.Tensor,
    agent_pos: torch.Tensor | None,
    gen: torch.Generator,
    *,
    n_boxes: int,
    n_cones: int,
    scale: float,
) -> torch.Tensor:
    """World-space convex 3D box/cone + arm-shadow mask fixed across ``L`` & ``V``."""
    bsz = xyz_w.shape[0]
    dev = xyz_w.device
    pts = xyz_w.reshape(bsz, -1, 3).to(dtype=torch.float32)
    px, py, pz = (
        pts[..., 0].contiguous(),
        pts[..., 1].contiguous(),
        pts[..., 2].contiguous(),
    )
    if agent_pos is not None:
        anchor = (
            agent_pos.to(device=dev, dtype=torch.float32)
            .reshape(bsz, -1, 3)
            .mean(dim=1)
        )
    else:
        vm = valid.reshape(bsz, -1, 1).to(dtype=torch.bool)
        anchor = torch.where(vm, pts, 0.0).sum(dim=1) / vm.float().sum(dim=1).clamp_min(
            1.0
        )

    occ = torch.zeros_like(px, dtype=torch.bool)
    for _ in range(n_boxes):
        u_b = torch.rand((bsz, 3), device=dev, generator=gen) - 0.5
        cx = anchor[:, 0:1] + u_b[:, 0:1] * 0.36
        cy_c = anchor[:, 1:2] + u_b[:, 1:2] * 0.36
        cz = anchor[:, 2:3] + u_b[:, 2:3] * 0.24
        half = (0.03 + 0.05 * torch.rand((bsz, 3), device=dev, generator=gen)) * scale
        yaw = torch.rand((bsz, 1), device=dev, generator=gen) * (2.0 * math.pi)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dx, dy, dz = px - cx, py - cy_c, pz - cz
        occ |= (
            ((cy * dx + sy * dy).abs() <= half[:, 0:1])
            & ((-sy * dx + cy * dy).abs() <= half[:, 1:2])
            & (dz.abs() <= half[:, 2:3])
        )

    for _ in range(n_cones):
        u_c = torch.rand((bsz, 3), device=dev, generator=gen) - 0.5
        ax_x = anchor[:, 0:1] + u_c[:, 0:1] * 0.32
        ax_y = anchor[:, 1:2] + u_c[:, 1:2] * 0.32
        ax_z = anchor[:, 2:3] + u_c[:, 2:3] * 0.22
        axis = torch.randn((bsz, 3), device=dev, generator=gen)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        height = (0.10 + 0.14 * torch.rand((bsz, 1), device=dev, generator=gen)) * scale
        tan_a = (0.28 + 0.25 * torch.rand((bsz, 1), device=dev, generator=gen)) * scale
        dx, dy, dz = px - ax_x, py - ax_y, pz - ax_z
        proj = dx * axis[:, 0:1] + dy * axis[:, 1:2] + dz * axis[:, 2:3]
        perp_sq = dx * dx + dy * dy + dz * dz - proj * proj
        lim = proj.clamp_min(0.0) * tan_a
        occ |= (proj >= 0.0) & (proj <= height) & (perp_sq <= lim * lim)

    # Above-agent robot arm shadow frustum fixed in world coordinates across the window.
    tilt = (torch.rand((bsz, 2), device=dev, generator=gen) - 0.5) * 0.7
    arm_ax = torch.stack((tilt[:, 0], tilt[:, 1], torch.ones(bsz, device=dev)), dim=-1)
    arm_ax = arm_ax / arm_ax.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dx, dy, dz = px - anchor[:, 0:1], py - anchor[:, 1:2], pz - (anchor[:, 2:3] + 0.02)
    proj_a = dx * arm_ax[:, 0:1] + dy * arm_ax[:, 1:2] + dz * arm_ax[:, 2:3]
    perp_a = dx * dx + dy * dy + dz * dz - proj_a * proj_a
    r_arm = (0.035 + 0.12 * proj_a.clamp_min(0.0)) * scale
    occ |= (proj_a >= 0.0) & (proj_a <= 0.45 * scale) & (perp_a <= r_arm * r_arm)
    return occ.reshape(valid.shape)


def _apply_active_view_dropout(
    d_out: torch.Tensor,
    x_out: torch.Tensor,
    val_out: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly keep ``V_keep in {1, 2, 3}`` active views with probs ``[0.45, 0.30, 0.25]``."""
    bsz, _, n_v, _, _ = val_out.shape
    if n_v <= 1:
        return d_out, x_out, val_out
    dev = val_out.device
    active_v = val_out.any(dim=(1, 3, 4))  # [B, V]
    n_act_v = active_v.long().sum(dim=1, keepdim=True)  # [B, 1]
    u_v = torch.rand((bsz, 1), device=dev, generator=gen)
    k_raw = torch.where(u_v < 0.45, 1, torch.where(u_v < 0.75, 2, 3))
    k_keep = torch.minimum(k_raw, n_act_v.clamp_min(1))
    rand_v = torch.rand((bsz, n_v), device=dev, generator=gen)
    score_v = torch.where(active_v, rand_v, torch.full_like(rand_v, 2.0))
    v_rank = torch.argsort(torch.argsort(score_v, dim=1), dim=1)
    keep_v = active_v & (v_rank < k_keep)
    val_out = val_out & keep_v[:, None, :, None, None]
    d_out = torch.where(val_out, d_out.to(dtype=torch.int32), 0).to(dtype=torch.uint16)
    x_out = torch.where(val_out.unsqueeze(-1), x_out, 0.0)
    return d_out, x_out, val_out


def apply_window_degradation_gpu(
    depth_0p1mm: torch.Tensor,
    xyz_w: torch.Tensor,
    valid: torch.Tensor,
    cam_K: torch.Tensor,
    cam2world: torch.Tensor,
    agent_pos: torch.Tensor | None,
    mode: str = "d435",
    rng_seed: int | None = None,
    *,
    sync_jitter: bool = True,
    drop_views: bool | None = None,
    is_real_obs: torch.Tensor | None = None,
    sample_modes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply world-space 3D occlusion, D435 sensor defects, and view dropout over ``L`` frames.

    Supports ``[B, L, V, H, W]`` (or ``[B, V, H, W]``) inputs and modes
    ``"clean"``, ``"world_only"``, ``"sensor_only"``, ``"d435"``, ``"heavy"``, ``"train_mix"``.
    Samples marked ``is_real_obs=True`` skip synthetic D435 sensor noise while still receiving
    3D world occlusion and optional active-view dropout.
    """
    if mode not in ("clean", "world_only", "sensor_only", "d435", "heavy", "train_mix"):
        raise ValueError(f"Unsupported degradation mode: {mode!r}")

    do_drop_views = (
        mode in ("sensor_only", "d435", "heavy", "train_mix")
        if drop_views is None
        else bool(drop_views)
    )
    if mode == "clean" and not do_drop_views:
        return depth_0p1mm.clone(), xyz_w.clone(), valid.clone()

    squeezed = depth_0p1mm.ndim == 4
    if squeezed:
        depth_0p1mm, xyz_w, valid = (
            depth_0p1mm.unsqueeze(1),
            xyz_w.unsqueeze(1),
            valid.unsqueeze(1),
        )
        cam_K, cam2world = cam_K.unsqueeze(1), cam2world.unsqueeze(1)

    bsz, win_l, n_v, h, w = depth_0p1mm.shape
    dev = depth_0p1mm.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(rng_seed)) if rng_seed is not None else gen.seed()
    val_base = valid.to(dtype=torch.bool).clone()
    heavy = mode == "heavy"

    is_real = (
        is_real_obs.to(device=dev, dtype=torch.bool).reshape(bsz)
        if is_real_obs is not None
        else torch.zeros((bsz,), device=dev, dtype=torch.bool)
    )

    if mode == "train_mix":
        if sample_modes is not None:
            sm = sample_modes.to(device=dev, dtype=torch.long).reshape(bsz)
        else:
            u_mix = torch.rand((bsz,), device=dev, generator=gen)
            sm_sim = torch.where(u_mix < 0.15, 0, torch.where(u_mix < 0.40, 1, 2))
            sm_real = torch.where(u_mix < 0.35, 0, 1)
            sm = torch.where(is_real, sm_real, sm_sim)
        do_world = sm >= 1
        do_sensor = (sm >= 2) & (~is_real)
    elif mode == "clean":
        do_world = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        do_sensor = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    elif mode == "world_only":
        do_world = torch.ones((bsz,), device=dev, dtype=torch.bool)
        do_sensor = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    elif mode == "sensor_only":
        do_world = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        do_sensor = ~is_real
    else:
        do_world = torch.ones((bsz,), device=dev, dtype=torch.bool)
        do_sensor = ~is_real

    val_world = val_base.clone()
    if mode in ("world_only", "d435", "heavy", "train_mix"):
        occ = _world_occlusion_mask(
            xyz_w,
            val_world,
            agent_pos,
            gen,
            n_boxes=3 if heavy else 2,
            n_cones=2 if heavy else 1,
            scale=1.25 if heavy else 1.0,
        )
        val_world &= ~(occ & do_world[:, None, None, None, None])

    d_world = torch.where(val_world, depth_0p1mm.to(dtype=torch.int32), 0).to(
        dtype=torch.uint16
    )
    x_world = torch.where(val_world.unsqueeze(-1), xyz_w, 0.0)

    if mode in ("clean", "world_only"):
        d_out, x_out, val_out = d_world, x_world, val_world
        if do_drop_views:
            d_out, x_out, val_out = _apply_active_view_dropout(
                d_out, x_out, val_out, gen
            )
        return (
            (d_out.squeeze(1), x_out.squeeze(1), val_out.squeeze(1))
            if squeezed
            else (d_out, x_out, val_out)
        )

    # Synthetic D435 sensor pipeline (applied only to samples with do_sensor=True).
    val_sens = val_world.clone()
    z = depth_0p1mm.to(dtype=torch.float32) * DEPTH_SCALE_M
    if sync_jitter and win_l >= 2:
        # Restrict sync jitter to static views so moving wrist cameras never ghost.
        c2w_diff = (
            (cam2world.float() - cam2world[:, :1].float()).abs().amax(dim=(1, 3, 4))
        )
        is_static_cam = c2w_diff < 1e-4
        do_jit = (
            torch.rand((bsz, n_v), device=dev, generator=gen)
            < (0.50 if heavy else 0.35)
        ) & is_static_cam
        step = torch.where(
            torch.rand((bsz, n_v), device=dev, generator=gen) < 0.5, -1, 1
        )
        shift = torch.where(do_jit, step, 0)
        l_idx = (
            torch.arange(win_l, device=dev).view(1, win_l, 1) + shift[:, None, :]
        ).clamp(0, win_l - 1)
        idx_exp = l_idx[:, :, :, None, None].expand(bsz, win_l, n_v, h, w)
        z, val_sens = torch.gather(z, 1, idx_exp), torch.gather(val_sens, 1, idx_exp)
    val_sens &= z > 0.02

    # Per-(batch, view) depth scale bias +-0.5%, constant across the window.
    z = z * (
        1.0 + (torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen) - 0.5) * 0.01
    )

    # 2-3 px edge bleeding (positive-depth masked average) + stereo edge hole dropout.
    n_img = bsz * win_l * n_v
    zf = z.reshape(n_img, 1, h, w)
    dx_j = F.pad((zf[:, :, :, 1:] - zf[:, :, :, :-1]).abs() > 0.025, (0, 1, 0, 0))
    dy_j = F.pad((zf[:, :, 1:, :] - zf[:, :, :-1, :]).abs() > 0.025, (0, 0, 0, 1))
    k_dil = 7 if heavy else 5
    edge_band = (
        F.max_pool2d((dx_j | dy_j).float(), k_dil, stride=1, padding=k_dil // 2) > 0.5
    )
    pos_m = (zf > 0.02).float()
    z_sum = F.avg_pool2d(
        zf * pos_m, k_dil, stride=1, padding=k_dil // 2, count_include_pad=False
    )
    z_cnt = F.avg_pool2d(
        pos_m, k_dil, stride=1, padding=k_dil // 2, count_include_pad=False
    )
    z_blur = torch.where(z_cnt > 1e-6, z_sum / z_cnt.clamp_min(1e-6), zf)
    u_bleed = torch.rand((n_img, 1, h, w), device=dev, generator=gen)
    u_drop = torch.rand((n_img, 1, h, w), device=dev, generator=gen)
    bleed_a = 0.2 + 0.5 * u_bleed
    z = torch.where(edge_band, (1.0 - bleed_a) * zf + bleed_a * z_blur, zf).reshape(
        bsz, win_l, n_v, h, w
    )
    val_sens &= ~(edge_band & (u_drop < (0.45 if heavy else 0.30))).reshape(
        bsz, win_l, n_v, h, w
    )

    # Realistic z^2-scaled D435 disparity noise (~3.3 mm @ 1 m).
    sigma_1m = 0.0040 if heavy else 0.0033
    z = (
        z + torch.randn(z.shape, device=dev, generator=gen) * (sigma_1m * z * z)
    ).clamp(0.02, 6.5)

    # Realistic D435 spatial ripple (2-4 mm), specular patch dropouts (2-4 patches), & 1 mm quant.
    is_d435_style = mode in ("d435", "heavy", "train_mix")
    if is_d435_style:
        gh, gw = max(4, h // 24), max(4, w // 24)
        raw_rip = torch.randn((bsz * n_v, 1, gh, gw), device=dev, generator=gen)
        rip = F.interpolate(raw_rip, size=(h, w), mode="bilinear", align_corners=False)
        rip = rip / rip.std(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        rip_amp = (
            0.002 + 0.002 * torch.rand((bsz * n_v, 1, 1, 1), device=dev, generator=gen)
        ) * (1.25 if heavy else 1.0)
        z = (z + (rip * rip_amp).reshape(bsz, 1, n_v, h, w)).clamp(0.02, 6.5)

        u_n = torch.linspace(0.0, 1.0, w, device=dev).view(1, 1, 1, 1, w)
        v_n = torch.linspace(0.0, 1.0, h, device=dev).view(1, 1, 1, h, 1)
        n_pat = 4
        p_cnt = torch.randint(2, n_pat + 1, (bsz, 1, n_v, 1), device=dev, generator=gen)
        p_on = torch.arange(n_pat, device=dev).view(1, 1, 1, n_pat) < p_cnt
        cx = torch.rand((bsz, 1, n_v, n_pat), device=dev, generator=gen)
        cy = torch.rand((bsz, 1, n_v, n_pat), device=dev, generator=gen)
        pat_scale = 1.2 if heavy else 1.0
        rx = (
            0.06 + 0.08 * torch.rand((bsz, 1, n_v, n_pat), device=dev, generator=gen)
        ) * pat_scale
        ry = (
            0.08 + 0.08 * torch.rand((bsz, 1, n_v, n_pat), device=dev, generator=gen)
        ) * pat_scale
        spec_drop = torch.zeros((bsz, 1, n_v, h, w), device=dev, dtype=torch.bool)
        for pi in range(n_pat):
            du = (u_n - cx[..., pi : pi + 1, None]) / rx[..., pi : pi + 1, None]
            dv = (v_n - cy[..., pi : pi + 1, None]) / ry[..., pi : pi + 1, None]
            spec_drop |= p_on[..., pi : pi + 1, None] & ((du * du + dv * dv) <= 1.0)
        val_sens &= ~spec_drop

    # D435 left/right border blindzones (only draws RNG on the 6-8% border strips).
    bw = max(1, int(round((0.08 if heavy else 0.06) * w)))
    p_blind = 0.65 if heavy else 0.45
    use_left = torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen) < 0.5
    r_b = torch.rand((bsz, win_l, n_v, h, bw), device=dev, generator=gen) < p_blind
    val_sens[..., :bw] &= ~(use_left & r_b)
    val_sens[..., -bw:] &= ~((~use_left) & r_b)

    if is_d435_style:
        d_raw = ((z / DEPTH_SCALE_M) / 10.0).round() * 10.0
    else:
        d_raw = (z / DEPTH_SCALE_M).round()
    d_sens = torch.where(val_sens, d_raw.clamp(0.0, 65535.0), 0.0).to(
        dtype=torch.uint16
    )
    z_q = d_sens.reshape(n_img, h, w).to(dtype=torch.float32) * DEPTH_SCALE_M
    _, x_flat = _unproject_cam_xyz(
        z_q, cam_K.reshape(n_img, 3, 3), cam2world.reshape(n_img, 4, 4)
    )
    x_sens = torch.where(
        val_sens.unsqueeze(-1), x_flat.reshape(bsz, win_l, n_v, h, w, 3), 0.0
    )

    sens_m = do_sensor[:, None, None, None, None]
    val_out = torch.where(sens_m, val_sens, val_world)
    d_out = torch.where(
        sens_m, d_sens.to(dtype=torch.int32), d_world.to(dtype=torch.int32)
    ).to(dtype=torch.uint16)
    x_out = torch.where(sens_m.unsqueeze(-1), x_sens, x_world)

    if do_drop_views:
        d_out, x_out, val_out = _apply_active_view_dropout(d_out, x_out, val_out, gen)

    return (
        (d_out.squeeze(1), x_out.squeeze(1), val_out.squeeze(1))
        if squeezed
        else (d_out, x_out, val_out)
    )


def projective_voxel_visibility_gpu(
    voxel_centers_w: torch.Tensor,
    depth_0p1mm: torch.Tensor,
    cam_K: torch.Tensor,
    cam2world: torch.Tensor,
    margin_m: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Voxel-centric projective visibility into active depth views (zero ray marching).

    Uses the unified V2 OpenCV integer pixel-center projection
    ``u = round(fx * x_c / z + cx)``, ``v = round(fy * y_c / z + cy)`` and normalizes
    strictly over active views (views with any pixel depth ``> 2 cm``) so dropping or
    zero-padding inactive views matches native single-/multi-view tensors identically.
    """
    bsz, n_vox, _ = voxel_centers_w.shape
    _, n_v, h, w = depth_0p1mm.shape
    c2w = cam2world.to(dtype=torch.float32)
    p_rel = (
        voxel_centers_w.to(dtype=torch.float32)[:, None, :, :]
        - c2w[:, :, :3, 3][:, :, None, :]
    )
    p_cam = torch.matmul(p_rel, c2w[:, :, :3, :3])

    z = p_cam[..., 2]
    z_safe = z.clamp_min(1e-4)
    k = cam_K.to(dtype=torch.float32)
    u = torch.round(
        p_cam[..., 0] * k[:, :, 0, 0].unsqueeze(-1) / z_safe
        + k[:, :, 0, 2].unsqueeze(-1)
    ).long()
    v = torch.round(
        p_cam[..., 1] * k[:, :, 1, 1].unsqueeze(-1) / z_safe
        + k[:, :, 1, 2].unsqueeze(-1)
    ).long()
    in_fov = (z > 0.02) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    view_active = (depth_0p1mm.to(dtype=torch.int32) > 200).any(
        dim=(-2, -1)
    )  # [B, V] bool (> 2 cm)
    lin = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1)).reshape(bsz * n_v, n_vox)
    d_buf = (depth_0p1mm.to(dtype=torch.float32) * DEPTH_SCALE_M).reshape(
        bsz * n_v, h * w
    )
    d_obs = torch.gather(d_buf, 1, lin).reshape(bsz, n_v, n_vox)
    va_exp = view_active[:, :, None]
    has_d = in_fov & (d_obs > 0.02) & torch.isfinite(d_obs) & va_exp

    is_free = has_d & (z < d_obs - margin_m)
    is_surf = has_d & ((z - d_obs).abs() <= margin_m)
    is_unk = (~(is_free | is_surf)) & va_exp

    n_act = view_active.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    has_any_act = view_active.any(dim=1, keepdim=True)
    v_free = is_free.float().sum(dim=1) / n_act
    v_surf = is_surf.float().sum(dim=1) / n_act
    v_unk = torch.where(
        has_any_act, is_unk.float().sum(dim=1) / n_act, torch.ones_like(v_free)
    )
    return v_free, v_surf, v_unk


def _part1by2_10bit(n: torch.Tensor) -> torch.Tensor:
    n = n & 0x3FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    return (n | (n << 2)) & 0x09249249


def _thin_class_ranks(
    cls_rank: torch.Tensor,
    is_cls_new: torch.Tensor,
    n_cls: torch.Tensor,
    k_cls: torch.Tensor,
) -> torch.Tensor:
    """Select exactly ``k_cls`` uniformly spaced unique voxels out of ``n_cls`` (zero sync)."""
    n_safe = n_cls.clamp_min(1)
    k_safe = k_cls.clamp_min(1)
    r_safe = cls_rank.clamp_min(0)
    s_cand = (r_safe * k_safe) // n_safe
    rep_r = (s_cand * n_safe + k_safe - 1) // k_safe
    return (
        is_cls_new
        & (k_cls > 0)
        & torch.where(n_cls > k_cls, cls_rank == rep_r, torch.ones_like(is_cls_new))
    )


def morton3d_sort_voxels(
    pts_l: torch.Tensor,
    valid: torch.Tensor,
    voxel_size: float = 0.005,
    max_voxels: int = 2048,
    core_half: float = 0.20,
    *,
    feats: torch.Tensor | None = None,
    priority_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized GPU 5 mm voxel pooling with subvoxel offset and 3D Morton Z-order sort.

    When ``priority_mask`` (``[B, N]`` bool) is given and unique voxels exceed ``max_voxels``,
    allocates up to ``(3 * max_voxels) // 4`` slots to priority voxels first (or more if
    non-priority voxels do not fill the remainder) while preserving strict Morton Z-order.
    """
    bsz, n_pts, _ = pts_l.shape
    dev = pts_l.device
    grid_n = int(math.ceil(2.0 * core_half / voxel_size))
    if grid_n > 1024:
        raise ValueError(
            f"10-bit Morton grid supports <= 1024 cells/axis, got {grid_n}"
        )

    pts = pts_l.to(dtype=torch.float32)
    in_core = (
        valid.to(dtype=torch.bool)
        & torch.isfinite(pts).all(dim=-1)
        & (pts.abs().amax(dim=-1) < core_half)
    )
    pts_safe = torch.where(in_core.unsqueeze(-1), pts, 0.0)
    ijk_i32 = (
        torch.floor((pts_safe + core_half) / voxel_size)
        .to(dtype=torch.int32)
        .clamp(0, grid_n - 1)
    )
    # 30-bit Morton code + (1 << 30) sentinel fit cleanly in signed int32 (~2x faster CUB sort).
    code = (
        _part1by2_10bit(ijk_i32[..., 0])
        | (_part1by2_10bit(ijk_i32[..., 1]) << 1)
        | (_part1by2_10bit(ijk_i32[..., 2]) << 2)
    )
    code = torch.where(
        in_core, code, torch.full_like(code, _MORTON_SENTINEL, dtype=torch.int32)
    )

    sorted_code, order = torch.sort(code, dim=1)
    order3 = order.unsqueeze(-1).expand(-1, -1, 3)
    pts_s = torch.gather(pts, 1, order3)
    ijk_s = torch.gather(ijk_i32.long(), 1, order3)
    valid_s = torch.gather(in_core, 1, order)

    is_new = valid_s.clone()
    if n_pts > 1:
        is_new[:, 1:] = valid_s[:, 1:] & (sorted_code[:, 1:] != sorted_code[:, :-1])

    rank = torch.cumsum(is_new.long(), dim=1) - 1
    total_uniq = is_new.long().sum(dim=1, keepdim=True)
    overflow = total_uniq > max_voxels

    if priority_mask is not None and n_pts > 0:
        rank_safe = rank.clamp(0, n_pts - 1)
        prio_in = priority_mask.to(device=dev, dtype=torch.bool) & in_core
        prio_s = torch.gather(prio_in, 1, order)
        vox_prio_cnt = torch.zeros((bsz, n_pts), device=dev, dtype=torch.int32)
        vox_prio_cnt.scatter_add_(1, rank_safe, (prio_s & valid_s).to(torch.int32))
        pt_vox_prio = (vox_prio_cnt.gather(1, rank_safe) > 0) & valid_s

        new_prio = is_new & pt_vox_prio
        new_nonprio = is_new & (~pt_vox_prio)
        n_prio = new_prio.long().sum(dim=1, keepdim=True)
        n_nonprio = new_nonprio.long().sum(dim=1, keepdim=True)

        prio_cap = max(1, (3 * max_voxels) // 4)
        k_prio = torch.minimum(
            n_prio,
            torch.maximum(
                torch.full_like(n_prio, prio_cap),
                (max_voxels - n_nonprio).clamp_min(0),
            ),
        )
        k_nonprio = torch.minimum(n_nonprio, (max_voxels - k_prio).clamp_min(0))

        prio_rank = torch.cumsum(new_prio.long(), dim=1) - 1
        nonprio_rank = torch.cumsum(new_nonprio.long(), dim=1) - 1
        keep_new_ov = _thin_class_ranks(
            prio_rank, new_prio, n_prio, k_prio
        ) | _thin_class_ranks(nonprio_rank, new_nonprio, n_nonprio, k_nonprio)
        keep_new = torch.where(overflow, keep_new_ov, is_new & (rank < max_voxels))

        vox_keep_cnt = torch.zeros((bsz, n_pts), device=dev, dtype=torch.int32)
        vox_keep_cnt.scatter_add_(1, rank_safe, keep_new.to(torch.int32))
        keep = valid_s & (vox_keep_cnt.gather(1, rank_safe) > 0)
        slot = (torch.cumsum(keep_new.long(), dim=1) - 1).clamp(0, max_voxels - 1)
    else:
        tu_safe = total_uniq.clamp_min(1)
        slot_raw = torch.where(
            overflow, (rank.clamp_min(0) * max_voxels) // tu_safe, rank.clamp_min(0)
        )
        rep_rank = (slot_raw * tu_safe + max_voxels - 1) // max_voxels
        keep = valid_s & torch.where(overflow, rank == rep_rank, rank < max_voxels)
        slot = slot_raw.clamp(0, max_voxels - 1)

    keep_f = keep.float().unsqueeze(-1)
    is_first_f = (is_new & keep).float().unsqueeze(-1)
    # Single fused scatter_add_ over [pts(3), cnt(1), ijk(3, exact int in 0..1023), feats(C)]
    # replaces 5 separate [B, N] scatters; Morton code is derived from vox_ijk on M<=2048 voxels.
    pack_parts = [
        torch.where(keep.unsqueeze(-1), pts_s, 0.0),
        keep_f,
        ijk_s.float() * is_first_f,
    ]
    c_dim = 0
    if feats is not None:
        c_dim = feats.shape[-1]
        feats_s = torch.gather(
            feats.to(dtype=torch.float32), 1, order.unsqueeze(-1).expand(-1, -1, c_dim)
        )
        pack_parts.append(torch.where(keep.unsqueeze(-1), feats_s, 0.0))
    packed_src = torch.cat(pack_parts, dim=-1)
    packed_dim = packed_src.shape[-1]
    packed_dst = torch.zeros(
        (bsz, max_voxels, packed_dim), device=dev, dtype=torch.float32
    )
    packed_dst.scatter_add_(
        1, slot.unsqueeze(-1).expand(-1, -1, packed_dim), packed_src
    )

    vox_sum = packed_dst[..., :3]
    vox_cnt = packed_dst[..., 3]
    vox_ijk = packed_dst[..., 4:7].round().to(dtype=torch.long)
    vox_valid = vox_cnt > 0.0

    ijk_i32_v = vox_ijk.to(dtype=torch.int32)
    vox_code_i32 = (
        _part1by2_10bit(ijk_i32_v[..., 0])
        | (_part1by2_10bit(ijk_i32_v[..., 1]) << 1)
        | (_part1by2_10bit(ijk_i32_v[..., 2]) << 2)
    )
    vox_code = torch.where(vox_valid, vox_code_i32.long(), 0)

    vox_pts = torch.where(
        vox_valid.unsqueeze(-1), vox_sum / vox_cnt.clamp_min(1.0).unsqueeze(-1), 0.0
    )
    vox_center = torch.where(
        vox_valid.unsqueeze(-1), (vox_ijk.float() + 0.5) * voxel_size - core_half, 0.0
    )
    subvoxel_offset = torch.where(vox_valid.unsqueeze(-1), vox_pts - vox_center, 0.0)
    out: dict[str, torch.Tensor] = {
        "voxel_centers": vox_center,
        "subvoxel_offset": subvoxel_offset,
        "voxel_pts": vox_pts,
        "voxel_ijk": vox_ijk,
        "morton_code": vox_code,
        "voxel_counts": vox_cnt,
        "voxel_valid": vox_valid,
    }
    if feats is not None:
        f_sum = packed_dst[..., 7 : 7 + c_dim]
        out["voxel_feats"] = torch.where(
            vox_valid.unsqueeze(-1), f_sum / vox_cnt.clamp_min(1.0).unsqueeze(-1), 0.0
        )
    return out
