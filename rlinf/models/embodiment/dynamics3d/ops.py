# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized GPU 3D geometry ops, D435 degradation, Morton voxels, and atomic-free 2x upsample."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .schema import MAX_DEPTH_M, MIN_DEPTH_M


def _upsample_1d_2x(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact 2x align_corners=False linear upsample along ``dim`` (zero atomic backward)."""
    dim = dim % x.ndim
    n = x.shape[dim]
    idx = torch.arange(n, device=x.device)
    left = torch.clamp(idx - 1, min=0)
    right = torch.clamp(idx + 1, max=n - 1)
    even = 0.75 * x + 0.25 * x.index_select(dim, left)
    odd = 0.75 * x + 0.25 * x.index_select(dim, right)
    stacked = torch.stack((even, odd), dim=dim + 1)
    out_shape = list(x.shape)
    out_shape[dim] = 2 * n
    return stacked.reshape(out_shape)


def upsample_trilinear_2x(x: torch.Tensor) -> torch.Tensor:
    """Exact 2x trilinear ``align_corners=False`` upsample without Inductor atomic_add backward."""
    return _upsample_1d_2x(_upsample_1d_2x(_upsample_1d_2x(x, -3), -2), -1)


def unproject_depth_batch(
    depth_m: torch.Tensor, cam_k: torch.Tensor, cam2world: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unproject ``[B, L, V, H, W]`` metric depth into world ``[B, L, V, H, W, 3]``."""
    bsz, l_len, n_v, h, w = depth_m.shape
    dev = depth_m.device
    d = depth_m.float()
    valid = (d > MIN_DEPTH_M) & (d < MAX_DEPTH_M) & torch.isfinite(d)
    d_safe = torch.where(valid, d, 0.0)

    ys = torch.arange(h, device=dev, dtype=torch.float32)
    xs = torch.arange(w, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    fx = cam_k[:, None, :, 0, 0].float().clamp_min(1e-6)[:, :, :, None, None]
    fy = cam_k[:, None, :, 1, 1].float().clamp_min(1e-6)[:, :, :, None, None]
    cx = cam_k[:, None, :, 0, 2].float()[:, :, :, None, None]
    cy = cam_k[:, None, :, 1, 2].float()[:, :, :, None, None]

    xc = (gx - cx) * d_safe / fx
    yc = (gy - cy) * d_safe / fy
    pc = torch.stack((xc, yc, d_safe), dim=-1)
    rot = cam2world[..., :3, :3].float()
    trans = cam2world[..., :3, 3].float()
    pw = torch.einsum("blvij,blvhwj->blvhwi", rot, pc) + trans[:, :, :, None, None, :]
    return torch.where(valid[..., None], pw, 0.0), valid


def compute_depth_normals(pts_w: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Compute fast central-difference surface normals ``[B, L, V, H, W, 3]`` on GPU."""
    p = pts_w.float()
    dx = F.pad(p[..., :, 2:, :] - p[..., :, :-2, :], (0, 0, 1, 1, 0, 0))
    dy = F.pad(p[..., 2:, :, :] - p[..., :-2, :, :], (0, 0, 0, 0, 1, 1))
    nrm = torch.cross(dy, dx, dim=-1)
    nrm = F.normalize(nrm, dim=-1, eps=1e-6)
    return torch.where(valid[..., None], nrm, 0.0)


def apply_depth_degradation(
    depth_m: torch.Tensor,
    mode: str,
    generator: torch.Generator | None = None,
    skip_sensor_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply vectorized GPU RealSense D435 sensor degradation (holes, edge fly, view drop)."""
    if mode == "clean":
        return depth_m
    d = depth_m.float().clone()
    bsz, l_len, n_v, h, w = d.shape
    dev = d.device
    valid = (d > MIN_DEPTH_M) & (d < MAX_DEPTH_M)
    view_has_data = valid.any(dim=(1, 3, 4))  # [B, V]
    n_real_v = view_has_data.sum(dim=1)  # [B]

    if mode == "train_mix":
        u_mode = torch.rand((bsz,), device=dev, generator=generator)
        do_d435 = u_mode >= 0.25
        do_vdrop = (u_mode >= 0.55) & (n_real_v > 1)
    else:
        do_d435 = torch.ones((bsz,), device=dev, dtype=torch.bool)
        do_vdrop = torch.zeros((bsz,), device=dev, dtype=torch.bool)

    if skip_sensor_noise is not None:
        do_d435 = do_d435 & (
            ~skip_sensor_noise.to(device=dev, dtype=torch.bool).view(bsz)
        )

    # Distance-dependent Gaussian noise (~2 mm at 1 m), edge dropout, and coarse patch holes (zero CPU sync).
    sigma = 0.002 * (d * d).clamp(0.1, 4.0)
    noise = torch.randn(d.shape, device=dev, generator=generator) * sigma
    gx = F.pad((d[..., 1:] - d[..., :-1]).abs(), (0, 1))
    gy = F.pad((d[..., 1:, :] - d[..., :-1, :]).abs(), (0, 0, 0, 1))
    edge = (gx > 0.025) | (gy > 0.025)
    edge_drop = edge & (torch.rand(d.shape, device=dev, generator=generator) < 0.35)
    bh, bw = max(h // 15, 1), max(w // 16, 1)
    patch = (
        torch.rand((bsz, 1, n_v, bh, bw), device=dev, generator=generator) < 0.04
    ).float()
    patch_hi = (
        F.interpolate(
            patch.reshape(bsz * n_v, 1, bh, bw), size=(h, w), mode="nearest"
        ).reshape(bsz, 1, n_v, h, w)
        > 0.5
    )
    keep = valid & (~edge_drop) & (~patch_hi)
    d_deg = torch.where(keep, (d + noise).clamp(MIN_DEPTH_M, MAX_DEPTH_M), 0.0)
    d = torch.where(do_d435[:, None, None, None, None], d_deg, d)

    if n_v > 1:
        # Rank only populated views so at least one non-empty view is always preserved.
        perm = torch.rand((bsz, n_v), device=dev, generator=generator)
        perm = torch.where(view_has_data, perm, perm + 2.0)
        rank = perm.argsort(dim=1).argsort(dim=1)
        u_keep = torch.rand((bsz,), device=dev, generator=generator)
        keep_n = 1 + torch.floor(u_keep * (n_real_v - 1).clamp_min(1).float()).long()
        v_keep = (rank < keep_n[:, None]) | (~do_vdrop[:, None])
        d = torch.where(v_keep[:, None, :, None, None], d, 0.0)
    return d


def _part1by2(n: torch.Tensor) -> torch.Tensor:
    n = n & 0x000003FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton3d_voxelize(
    pts: torch.Tensor,
    nrms: torch.Tensor,
    valid: torch.Tensor,
    frame_idx: torch.Tensor,
    *,
    z_center: torch.Tensor | None = None,
    hist_len: int = 4,
    voxel_size: float = 0.005,
    max_voxels: int = 2048,
    core_half: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-``scatter_add_`` Morton-3D sparse voxelizer (11D raw feats)."""
    bsz, n_pts, _ = pts.shape
    dev = pts.device
    zc = (
        torch.full((bsz, 1), 0.12, device=dev, dtype=torch.float32)
        if z_center is None
        else z_center.float().view(bsz, 1)
    )
    rel_z = pts[..., 2] - zc
    in_box = (
        valid
        & (pts[..., 0].abs() < core_half)
        & (pts[..., 1].abs() < core_half)
        & (rel_z.abs() < core_half)
    )
    n_bins = max(int(round(2.0 * core_half / voxel_size)), 2)
    rel_pts = torch.stack((pts[..., 0], pts[..., 1], rel_z), dim=-1)
    ijk = (
        torch.floor((rel_pts + core_half) / voxel_size)
        .to(torch.int32)
        .clamp(0, n_bins - 1)
    )
    code = (
        _part1by2(ijk[..., 0])
        | (_part1by2(ijk[..., 1]) << 1)
        | (_part1by2(ijk[..., 2]) << 2)
    )
    sentinel = torch.tensor((1 << 30) - 1, device=dev, dtype=torch.int32)
    sort_key = torch.where(in_box, code, sentinel)
    sorted_key, order = torch.sort(sort_key, dim=1)
    idx3 = order.unsqueeze(-1).expand(-1, -1, 3)
    s_pts = pts.gather(1, idx3)
    s_nrm = nrms.gather(1, idx3)
    s_val = in_box.gather(1, order)
    s_frm = frame_idx.gather(1, order)

    raw_cap = min(max(max_voxels * 4, 8192), max(n_pts, max_voxels))
    is_new = torch.ones_like(s_val)
    is_new[:, 1:] = sorted_key[:, 1:] != sorted_key[:, :-1]
    is_new = is_new & s_val
    vox_id = is_new.long().cumsum(dim=1) - 1
    keep = s_val & (vox_id >= 0) & (vox_id < raw_cap)
    safe_vid = vox_id.clamp(0, raw_cap - 1)

    # Single fused scatter_add_ over all unique cells in ±core_half: [pts(3), nrm(3), occ_hist(L), cnt(1)].
    f_oh = F.one_hot(s_frm.clamp(0, hist_len - 1), num_classes=hist_len).float()
    kf = keep.float().unsqueeze(-1)
    packed = torch.cat((s_pts, s_nrm, f_oh, torch.ones_like(kf)), dim=-1) * kf
    cols = packed.shape[-1]
    acc = torch.zeros((bsz, raw_cap, cols), device=dev, dtype=torch.float32)
    acc.scatter_add_(1, safe_vid.unsqueeze(-1).expand(-1, -1, cols), packed)

    cnt = acc[..., -1]
    v_valid_r = cnt > 0.5
    inv_c = 1.0 / cnt.clamp_min(1.0).unsqueeze(-1)
    v_pos_r = acc[..., :3] * inv_c
    v_nrm_r = F.normalize(acc[..., 3:6], dim=-1, eps=1e-6)
    v_occ_r = (acc[..., 6 : 6 + hist_len] > 0.5).float()

    # Pure radial selection around contact center (0, 0, z_center) before truncating to max_voxels,
    # then re-sort kept cells into exact Morton 3D Z-order for windowed local attention.
    if raw_cap > max_voxels:
        d2 = (
            v_pos_r[..., 0].pow(2)
            + v_pos_r[..., 1].pow(2)
            + (v_pos_r[..., 2] - zc).pow(2)
        )
        d2 = torch.where(v_valid_r, d2, torch.full_like(d2, 1e9))
        sel = d2.topk(max_voxels, dim=1, largest=False).indices
        sel3 = sel.unsqueeze(-1).expand(-1, -1, 3)
        v_pos = v_pos_r.gather(1, sel3)
        v_nrm = v_nrm_r.gather(1, sel3)
        v_occ = v_occ_r.gather(1, sel.unsqueeze(-1).expand(-1, -1, hist_len))
        v_valid = v_valid_r.gather(1, sel)
    else:
        v_pos, v_nrm, v_occ, v_valid = v_pos_r, v_nrm_r, v_occ_r, v_valid_r

    rel_v = torch.stack((v_pos[..., 0], v_pos[..., 1], v_pos[..., 2] - zc), dim=-1)
    ijk_v = (
        torch.floor((rel_v + core_half) / voxel_size)
        .to(torch.int32)
        .clamp(0, n_bins - 1)
    )
    code_v = (
        _part1by2(ijk_v[..., 0])
        | (_part1by2(ijk_v[..., 1]) << 1)
        | (_part1by2(ijk_v[..., 2]) << 2)
    )
    m_order = torch.argsort(torch.where(v_valid, code_v, sentinel), dim=1, stable=True)
    mo3 = m_order.unsqueeze(-1).expand(-1, -1, 3)
    v_pos = v_pos.gather(1, mo3)
    v_nrm = v_nrm.gather(1, mo3)
    v_occ = v_occ.gather(1, m_order.unsqueeze(-1).expand(-1, -1, hist_len))
    v_valid = v_valid.gather(1, m_order)

    # Voxel center sub-offset inside 5mm cell.
    v_ijk = torch.floor((v_pos + core_half) / voxel_size)
    v_ctr = (v_ijk + 0.5) * voxel_size - core_half
    sub_off = (v_pos - v_ctr) / voxel_size
    feats = torch.cat((v_pos[..., 2:3], sub_off, v_nrm, v_occ), dim=-1)
    return (
        torch.where(v_valid[..., None], v_pos, 0.0),
        torch.where(v_valid[..., None], feats, 0.0),
        v_valid,
    )


def build_coarse_grid(
    pts: torch.Tensor,
    valid: torch.Tensor,
    frame_idx: torch.Tensor,
    *,
    hist_len: int = 4,
    grid_size: int = 48,
    half: float = 0.60,
) -> torch.Tensor:
    """Build ``[B, L+1, G, G, G]`` coarse multi-frame occupancy + density grid via 1 scatter_add_."""
    bsz, n_pts, _ = pts.shape
    dev = pts.device
    in_box = (
        valid
        & (pts[..., 0].abs() < half)
        & (pts[..., 1].abs() < half)
        & (pts[..., 2].abs() < half)
    )
    cell = (2.0 * half) / float(grid_size)
    ijk = torch.floor((pts + half) / cell).long().clamp(0, grid_size - 1)
    flat = (ijk[..., 0] * grid_size + ijk[..., 1]) * grid_size + ijk[..., 2]
    f_oh = F.one_hot(frame_idx.clamp(0, hist_len - 1), num_classes=hist_len).float()
    val_f = (f_oh * in_box.float().unsqueeze(-1)).transpose(1, 2)  # [B, L, N]
    g3 = grid_size**3
    occ = torch.zeros((bsz, hist_len, g3), device=dev, dtype=torch.float32)
    occ.scatter_add_(2, flat.unsqueeze(1).expand(-1, hist_len, -1), val_f)
    occ_bin = (occ > 0.5).float()
    density = torch.log1p(occ.sum(dim=1, keepdim=True)) * 0.25
    return torch.cat((occ_bin, density), dim=1).view(
        bsz, hist_len + 1, grid_size, grid_size, grid_size
    )
