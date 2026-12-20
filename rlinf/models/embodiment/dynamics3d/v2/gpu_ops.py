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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject batched ``uint16`` depth (0.1 mm) to world ``(xyz, normals, valid)``.

    Excludes ``seg_id == SEG_AGENT (1)``, out-of-range depths, 4-neighbor depth
    discontinuities, 1-px borders, and zero normals. Never reads ``seg_id >= 2``.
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
        n_int_w = torch.bmm(unit.reshape(n, (h - 2) * (w - 2), 3), rot.transpose(1, 2))
        nrm_w[:, 1:-1, 1:-1] = n_int_w.reshape(n, h - 2, w - 2, 3)
        valid[:, 1:-1, 1:-1] = ok_int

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
    box_span = torch.tensor([0.36, 0.36, 0.24], device=dev)
    for _ in range(n_boxes):
        ctr = (
            anchor + (torch.rand((bsz, 3), device=dev, generator=gen) - 0.5) * box_span
        )
        half = (0.03 + 0.05 * torch.rand((bsz, 3), device=dev, generator=gen)) * scale
        yaw = torch.rand((bsz, 1), device=dev, generator=gen) * (2.0 * math.pi)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dx, dy, dz = px - ctr[:, 0:1], py - ctr[:, 1:2], pz - ctr[:, 2:3]
        occ |= (
            ((cy * dx + sy * dy).abs() <= half[:, 0:1])
            & ((-sy * dx + cy * dy).abs() <= half[:, 1:2])
            & (dz.abs() <= half[:, 2:3])
        )

    cone_span = torch.tensor([0.32, 0.32, 0.22], device=dev)
    for _ in range(n_cones):
        apex = (
            anchor + (torch.rand((bsz, 3), device=dev, generator=gen) - 0.5) * cone_span
        )
        axis = torch.randn((bsz, 3), device=dev, generator=gen)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        height = (0.10 + 0.14 * torch.rand((bsz, 1), device=dev, generator=gen)) * scale
        tan_a = (0.28 + 0.25 * torch.rand((bsz, 1), device=dev, generator=gen)) * scale
        dx, dy, dz = px - apex[:, 0:1], py - apex[:, 1:2], pz - apex[:, 2:3]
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply world-space 3D occlusion and D435 pixel-space defects over an ``L``-frame window.

    Supports ``[B, L, V, H, W]`` (or ``[B, V, H, W]``) inputs and modes
    ``"clean"``, ``"world_only"``, ``"sensor_only"``, ``"d435"``, ``"heavy"``.
    """
    if mode == "clean":
        return depth_0p1mm.clone(), xyz_w.clone(), valid.clone()
    if mode not in ("world_only", "sensor_only", "d435", "heavy"):
        raise ValueError(f"Unsupported degradation mode: {mode!r}")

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
    val_out = valid.to(dtype=torch.bool).clone()
    heavy = mode == "heavy"

    if mode in ("world_only", "d435", "heavy"):
        val_out &= ~_world_occlusion_mask(
            xyz_w,
            val_out,
            agent_pos,
            gen,
            n_boxes=3 if heavy else 2,
            n_cones=2 if heavy else 1,
            scale=1.25 if heavy else 1.0,
        )
    if mode == "world_only":
        d_out = torch.where(val_out, depth_0p1mm.to(dtype=torch.int32), 0).to(
            dtype=torch.uint16
        )
        x_out = torch.where(val_out.unsqueeze(-1), xyz_w, 0.0)
        return (
            (d_out.squeeze(1), x_out.squeeze(1), val_out.squeeze(1))
            if squeezed
            else (d_out, x_out, val_out)
        )

    z = depth_0p1mm.to(dtype=torch.float32) * DEPTH_SCALE_M
    if sync_jitter and win_l >= 2:
        do_jit = torch.rand((bsz, n_v), device=dev, generator=gen) < (
            0.50 if heavy else 0.35
        )
        step = torch.where(
            torch.rand((bsz, n_v), device=dev, generator=gen) < 0.5, -1, 1
        )
        shift = torch.where(do_jit, step, 0)
        l_idx = (
            torch.arange(win_l, device=dev).view(1, win_l, 1) + shift[:, None, :]
        ).clamp(0, win_l - 1)
        idx_exp = l_idx[:, :, :, None, None].expand(bsz, win_l, n_v, h, w)
        z, val_out = torch.gather(z, 1, idx_exp), torch.gather(val_out, 1, idx_exp)
    val_out &= z > 0.02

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
    val_out &= ~(edge_band & (u_drop < (0.45 if heavy else 0.30))).reshape(
        bsz, win_l, n_v, h, w
    )

    # Realistic z^2-scaled D435 disparity noise (~3.3 mm @ 1 m).
    sigma_1m = 0.0040 if heavy else 0.0033
    z = (
        z + torch.randn(z.shape, device=dev, generator=gen) * (sigma_1m * z * z)
    ).clamp(0.02, 6.5)

    # D435 left/right border blindzones (only draws RNG on the 6-8% border strips).
    bw = max(1, int(round((0.08 if heavy else 0.06) * w)))
    p_blind = 0.65 if heavy else 0.45
    use_left = torch.rand((bsz, 1, n_v, 1, 1), device=dev, generator=gen) < 0.5
    r_b = torch.rand((bsz, win_l, n_v, h, bw), device=dev, generator=gen) < p_blind
    val_out[..., :bw] &= ~(use_left & r_b)
    val_out[..., -bw:] &= ~((~use_left) & r_b)

    # Random view dropout keeping k in {1..V} views per batch item.
    if n_v > 1:
        k_keep = torch.randint(1, n_v + 1, (bsz, 1), device=dev, generator=gen)
        v_rank = torch.argsort(torch.rand((bsz, n_v), device=dev, generator=gen), dim=1)
        val_out &= (v_rank < k_keep)[:, None, :, None, None]

    d_out = torch.where(
        val_out, (z / DEPTH_SCALE_M).round().clamp(0.0, 65535.0), 0.0
    ).to(dtype=torch.uint16)
    z_q = d_out.reshape(n_img, h, w).to(dtype=torch.float32) * DEPTH_SCALE_M
    _, x_flat = _unproject_cam_xyz(
        z_q, cam_K.reshape(n_img, 3, 3), cam2world.reshape(n_img, 4, 4)
    )
    x_out = torch.where(
        val_out.unsqueeze(-1), x_flat.reshape(bsz, win_l, n_v, h, w, 3), 0.0
    )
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
    """Voxel-centric projective visibility into ``V`` depth buffers (zero ray marching).

    Uses the unified V2 OpenCV integer pixel-center projection
    ``u = round(fx * x_c / z + cx)``, ``v = round(fy * y_c / z + cy)``.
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

    lin = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1)).reshape(bsz * n_v, n_vox)
    d_buf = (depth_0p1mm.to(dtype=torch.float32) * DEPTH_SCALE_M).reshape(
        bsz * n_v, h * w
    )
    d_obs = torch.gather(d_buf, 1, lin).reshape(bsz, n_v, n_vox)
    has_d = in_fov & (d_obs > 0.02) & torch.isfinite(d_obs)

    is_free = has_d & (z < d_obs - margin_m)
    is_surf = has_d & ((z - d_obs).abs() <= margin_m)
    is_unk = ~(is_free | is_surf)
    return (
        is_free.float().mean(dim=1),
        is_surf.float().mean(dim=1),
        is_unk.float().mean(dim=1),
    )


def _part1by2_10bit(n: torch.Tensor) -> torch.Tensor:
    n = n & 0x3FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    return (n | (n << 2)) & 0x09249249


def morton3d_sort_voxels(
    pts_l: torch.Tensor,
    valid: torch.Tensor,
    voxel_size: float = 0.005,
    max_voxels: int = 2048,
    core_half: float = 0.20,
    *,
    feats: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized GPU 5 mm voxel pooling with subvoxel offset and 3D Morton Z-order sort."""
    bsz, _, _ = pts_l.shape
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
    ijk = torch.floor((pts_safe + core_half) / voxel_size).long().clamp(0, grid_n - 1)
    code = (
        _part1by2_10bit(ijk[..., 0])
        | (_part1by2_10bit(ijk[..., 1]) << 1)
        | (_part1by2_10bit(ijk[..., 2]) << 2)
    )
    code = torch.where(in_core, code, torch.full_like(code, _MORTON_SENTINEL))

    sorted_code, order = torch.sort(code, dim=1)
    order3 = order.unsqueeze(-1).expand(-1, -1, 3)
    pts_s, ijk_s = torch.gather(pts, 1, order3), torch.gather(ijk, 1, order3)
    valid_s = torch.gather(in_core, 1, order)

    is_new = valid_s.clone()
    if pts.shape[1] > 1:
        is_new[:, 1:] = valid_s[:, 1:] & (sorted_code[:, 1:] != sorted_code[:, :-1])

    rank = torch.cumsum(is_new.long(), dim=1) - 1
    total_uniq = is_new.long().sum(dim=1, keepdim=True).clamp_min(1)
    overflow = total_uniq > max_voxels
    slot_raw = torch.where(
        overflow, (rank.clamp_min(0) * max_voxels) // total_uniq, rank.clamp_min(0)
    )
    rep_rank = (slot_raw * total_uniq + max_voxels - 1) // max_voxels
    keep = valid_s & torch.where(overflow, rank == rep_rank, rank < max_voxels)
    slot = slot_raw.clamp(0, max_voxels - 1)
    slot3 = slot.unsqueeze(-1).expand(-1, -1, 3)

    vox_sum = torch.zeros((bsz, max_voxels, 3), device=dev, dtype=torch.float32)
    vox_cnt = torch.zeros((bsz, max_voxels), device=dev, dtype=torch.float32)
    vox_ijk = torch.zeros((bsz, max_voxels, 3), device=dev, dtype=torch.long)
    vox_code = torch.zeros((bsz, max_voxels), device=dev, dtype=torch.long)

    keep_f = keep.float()
    vox_sum.scatter_add_(1, slot3, torch.where(keep.unsqueeze(-1), pts_s, 0.0))
    vox_cnt.scatter_add_(1, slot, keep_f)
    is_first = (is_new & keep).long()
    vox_ijk.scatter_add_(1, slot3, ijk_s * is_first.unsqueeze(-1))
    vox_code.scatter_add_(1, slot, sorted_code * is_first)

    vox_valid = vox_cnt > 0.0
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
        c_dim = feats.shape[-1]
        feats_s = torch.gather(
            feats.to(dtype=torch.float32), 1, order.unsqueeze(-1).expand(-1, -1, c_dim)
        )
        f_sum = torch.zeros((bsz, max_voxels, c_dim), device=dev, dtype=torch.float32)
        f_sum.scatter_add_(
            1,
            slot.unsqueeze(-1).expand(-1, -1, c_dim),
            torch.where(keep.unsqueeze(-1), feats_s, 0.0),
        )
        out["voxel_feats"] = torch.where(
            vox_valid.unsqueeze(-1), f_sum / vox_cnt.clamp_min(1.0).unsqueeze(-1), 0.0
        )
    return out
