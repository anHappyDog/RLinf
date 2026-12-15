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

"""EE-local 3D Geometry Expert model, visible-surface mask voting, and discrete firewall."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cost_volume import (
    LateralFeatureEncoder,
    VoxelGrid,
    build_multiview_cost_volume,
)
from .unet3d import UNet3D

OCC_FREE: int = 0
OCC_SURFACE: int = 1
OCC_UNKNOWN: int = 2

SEM_UNKNOWN: int = 0
SEM_BACKGROUND: int = 1
SEM_ACTIVE: int = 2
SEM_DEST: int = 3


@dataclass
class GeoExpertConfig:
    """Configuration for ``GeoExpert`` (frozen DINOv2 + lateral CNN + 3D U-Net)."""

    grid_origin: tuple[float, float, float] = (-0.16, -0.16, -0.04)
    voxel_size: float = 0.005
    grid_dims: tuple[int, int, int] = (64, 64, 64)
    desc_channels: int = 32
    desc_groups: int = 8
    lateral_channels: tuple[int, int, int] = (64, 128, 256)
    unet_channels: tuple[int, int, int, int] = (48, 96, 192, 384)
    dinov2_model_path: str | None = None
    dinov2_config: dict[str, Any] | None = None
    freeze_dinov2: bool = True
    unfreeze_dinov2_blocks: int = 0
    min_depth_m: float = 0.02
    use_checkpoint: bool = False

    def __post_init__(self) -> None:
        self.grid_origin = tuple(float(v) for v in self.grid_origin)  # type: ignore[assignment]
        self.grid_dims = tuple(int(v) for v in self.grid_dims)  # type: ignore[assignment]
        self.lateral_channels = tuple(int(v) for v in self.lateral_channels)  # type: ignore[assignment]
        self.unet_channels = tuple(int(v) for v in self.unet_channels)  # type: ignore[assignment]
        _ = self.grid

    @property
    def grid(self) -> VoxelGrid:
        """Return the ``VoxelGrid`` defined by this config."""
        return VoxelGrid(
            origin=self.grid_origin,
            voxel_size=float(self.voxel_size),
            dims=self.grid_dims,
        )

    @classmethod
    def fine_grasp(cls, **kwargs: Any) -> GeoExpertConfig:
        """Build default 5 mm ``64x64x64`` fine grasp configuration."""
        g = VoxelGrid.fine_grasp()
        return cls(
            grid_origin=g.origin, voxel_size=g.voxel_size, grid_dims=g.dims, **kwargs
        )

    @classmethod
    def coarse_reach(cls, **kwargs: Any) -> GeoExpertConfig:
        """Build 10 mm ``64x64x48`` coarse reach configuration."""
        g = VoxelGrid.coarse_reach()
        return cls(
            grid_origin=g.origin, voxel_size=g.voxel_size, grid_dims=g.dims, **kwargs
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["grid_origin"] = list(self.grid_origin)
        data["grid_dims"] = list(self.grid_dims)
        data["lateral_channels"] = list(self.lateral_channels)
        data["unet_channels"] = list(self.unet_channels)
        data["model_type"] = "GeoExpert"
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeoExpertConfig:
        """Deserialize configuration from a saved ``config.json`` dictionary."""
        fields = dict(data)
        model_type = fields.pop("model_type", None)
        if model_type is not None and model_type != "GeoExpert":
            raise ValueError(f"Expected model_type='GeoExpert', got {model_type!r}")
        return cls(**fields)


@lru_cache(maxsize=1)
def _icosahedron_162_codebook_cpu() -> torch.Tensor:
    """Build exact 162-direction level-2 subdivided icosahedral unit sphere codebook."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts: list[tuple[float, float, float]] = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ]
    faces: list[tuple[int, int, int]] = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]

    def _unit(p: tuple[float, float, float]) -> tuple[float, float, float]:
        n = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        return (p[0] / n, p[1] / n, p[2] / n)

    verts = [_unit(v) for v in verts]
    for _ in range(2):
        mid_cache: dict[tuple[int, int], int] = {}
        new_faces: list[tuple[int, int, int]] = []

        def _mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            idx = mid_cache.get(key)
            if idx is None:
                a, b = verts[i], verts[j]
                verts.append(_unit((a[0] + b[0], a[1] + b[1], a[2] + b[2])))
                idx = len(verts) - 1
                mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    codebook = torch.tensor(verts, dtype=torch.float32)
    assert codebook.shape == (162, 3), f"Expected 162 directions, got {codebook.shape}"
    return codebook


def get_normal_codebook(device: torch.device) -> torch.Tensor:
    """Return the 162-direction unit sphere codebook ``[162, 3]`` on ``device``."""
    return _icosahedron_162_codebook_cpu().to(device=device)


def _morton_3d(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor) -> torch.Tensor:
    """Compute canonical 3D Z-order (Morton) keys for non-negative voxel indices."""

    def _part1by2(n: torch.Tensor) -> torch.Tensor:
        x = n.to(torch.int64) & 0x3FF
        x = (x | (x << 16)) & 0x30000FF
        x = (x | (x << 8)) & 0x300F00F
        x = (x | (x << 4)) & 0x30C30C3
        x = (x | (x << 2)) & 0x9249249
        return x

    return _part1by2(ix) | (_part1by2(iy) << 1) | (_part1by2(iz) << 2)


def _first_hit_surface_visibility(
    occ_b: torch.Tensor,
    surf_ijk: torch.Tensor,
    surf_pts_ee: torch.Tensor,
    cam_pos_ee: torch.Tensor,
    grid: VoxelGrid,
    depth_tol_voxels: float,
) -> torch.Tensor:
    """Check which surface voxels are first-hit visible from ``cam_pos_ee`` inside ``occ_b``."""
    n_surf = surf_pts_ee.shape[0]
    if n_surf == 0:
        return torch.zeros((0,), device=occ_b.device, dtype=torch.bool)

    device = occ_b.device
    vs = float(grid.voxel_size)
    origin = torch.tensor(grid.origin, device=device, dtype=torch.float32)
    dims = torch.tensor(grid.dims, device=device, dtype=torch.long)
    box_max = origin + dims.float() * vs

    ray_vec = surf_pts_ee - cam_pos_ee.unsqueeze(0)  # [M, 3]
    dist = ray_vec.norm(dim=-1).clamp_min(1e-6)  # [M]
    ray_dir = ray_vec / dist.unsqueeze(-1)

    # Ray-AABB entry distance so we march strictly inside the voxel grid.
    inv_dir = torch.where(
        ray_dir.abs() > 1e-8,
        1.0 / torch.where(ray_dir.abs() > 1e-8, ray_dir, torch.ones_like(ray_dir)),
        torch.full_like(ray_dir, 1e9),
    )
    t0 = (origin.unsqueeze(0) - cam_pos_ee.unsqueeze(0)) * inv_dir
    t1 = (box_max.unsqueeze(0) - cam_pos_ee.unsqueeze(0)) * inv_dir
    t_enter = torch.minimum(t0, t1).max(dim=-1).values.clamp_min(0.0)
    t_stop = (dist - float(depth_tol_voxels) * vs).clamp_min(0.0)
    span = (t_stop - t_enter).clamp_min(0.0)

    max_span = float(span.max().item())
    if max_span <= 1e-6:
        return torch.ones((n_surf,), device=device, dtype=torch.bool)

    step = 0.5 * vs
    n_steps = max(1, int(math.ceil(max_span / step)))
    alphas = torch.linspace(0.0, 1.0, n_steps, device=device, dtype=torch.float32)
    t_samples = t_enter.unsqueeze(1) + span.unsqueeze(1) * alphas.unsqueeze(0)  # [M, K]
    pts = cam_pos_ee.view(1, 1, 3) + t_samples.unsqueeze(-1) * ray_dir.unsqueeze(1)
    ijk = torch.floor((pts - origin.view(1, 1, 3)) / vs).long()

    inb = (
        (span.unsqueeze(1) > 1e-6)
        & (ijk[..., 0] >= 0)
        & (ijk[..., 0] < dims[0])
        & (ijk[..., 1] >= 0)
        & (ijk[..., 1] < dims[1])
        & (ijk[..., 2] >= 0)
        & (ijk[..., 2] < dims[2])
    )
    ix = ijk[..., 0].clamp(0, dims[0] - 1)
    iy = ijk[..., 1].clamp(0, dims[1] - 1)
    iz = ijk[..., 2].clamp(0, dims[2] - 1)
    is_self = (
        ((ix - surf_ijk[:, 0:1]).abs() <= 1)
        & ((iy - surf_ijk[:, 1:2]).abs() <= 1)
        & ((iz - surf_ijk[:, 2:3]).abs() <= 1)
    )
    hit_occ = (occ_b[ix, iy, iz] == OCC_SURFACE) & inb & (~is_self)
    return ~hit_occ.any(dim=1)


@torch.no_grad()
def lift_visible_masks_to_surface(
    occ_state: torch.Tensor,
    active_mask: torch.Tensor,
    intrinsics: torch.Tensor,
    ee2cam: torch.Tensor,
    *,
    grid: VoxelGrid,
    dest_mask: torch.Tensor | None = None,
    depth_tol_voxels: float = 1.0,
    min_depth_m: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Vote 2D VLM masks strictly onto depth-consistent first-hit visible surface voxels.

    Conflicting votes (active vs dest, or tie with background) and unvoted or occluded
    surface voxels remain ``SEM_UNKNOWN (0)``. Non-surface voxels are never lifted.
    """
    b, nx, ny, nz = occ_state.shape
    _, v, h, w = active_mask.shape
    device = occ_state.device
    act_b = active_mask > 0.5
    dst_b = (
        (dest_mask > 0.5)
        if dest_mask is not None
        else torch.zeros_like(act_b, dtype=torch.bool)
    )

    sem_out = torch.full((b, nx, ny, nz), SEM_UNKNOWN, device=device, dtype=torch.uint8)
    vis_out = torch.zeros((b, nx, ny, nz), device=device, dtype=torch.int16)
    origin = torch.tensor(grid.origin, device=device, dtype=torch.float32)
    vs = float(grid.voxel_size)

    for bi in range(b):
        occ_b = occ_state[bi]
        surf_ijk = torch.nonzero(occ_b == OCC_SURFACE, as_tuple=False)
        if surf_ijk.shape[0] == 0:
            continue
        surf_pts = origin.unsqueeze(0) + (surf_ijk.float() + 0.5) * vs  # [M, 3]
        m = surf_pts.shape[0]
        vis_cnt = torch.zeros((m,), device=device, dtype=torch.int32)
        act_votes = torch.zeros((m,), device=device, dtype=torch.int32)
        dst_votes = torch.zeros((m,), device=device, dtype=torch.int32)
        conflict = torch.zeros((m,), device=device, dtype=torch.bool)

        for vi in range(v):
            t_ec = ee2cam[bi, vi].to(device=device, dtype=torch.float32)
            rot, trans = t_ec[:3, :3], t_ec[:3, 3]
            cam_pos_ee = -(rot.T @ trans)
            p_cam = surf_pts @ rot.T + trans.unsqueeze(0)
            z_c = p_cam[:, 2]
            fx, fy, cx, cy = (
                intrinsics[bi, vi].to(device=device, dtype=torch.float32).unbind(0)
            )
            u = torch.floor(fx * (p_cam[:, 0] / z_c.clamp_min(1e-6)) + cx).long()
            v_px = torch.floor(fy * (p_cam[:, 1] / z_c.clamp_min(1e-6)) + cy).long()
            in_fov = (
                (z_c > float(min_depth_m))
                & (u >= 0)
                & (u < w)
                & (v_px >= 0)
                & (v_px < h)
            )
            if not bool(in_fov.any()):
                continue

            fov_idx = torch.nonzero(in_fov, as_tuple=False).squeeze(-1)
            first_hit = _first_hit_surface_visibility(
                occ_b,
                surf_ijk[fov_idx],
                surf_pts[fov_idx],
                cam_pos_ee,
                grid,
                depth_tol_voxels,
            )
            vis_idx = fov_idx[first_hit]
            if vis_idx.numel() == 0:
                continue
            vis_cnt[vis_idx] += 1
            is_a = act_b[bi, vi, v_px[vis_idx], u[vis_idx]]
            is_d = dst_b[bi, vi, v_px[vis_idx], u[vis_idx]]
            act_votes[vis_idx] += (is_a & (~is_d)).int()
            dst_votes[vis_idx] += (is_d & (~is_a)).int()
            conflict[vis_idx] |= is_a & is_d

        bg_votes = (vis_cnt - act_votes - dst_votes).clamp_min(0)
        both = (act_votes > 0) & (dst_votes > 0)
        is_active = (~conflict) & (~both) & (act_votes > 0) & (act_votes > bg_votes)
        is_dest = (~conflict) & (~both) & (dst_votes > 0) & (dst_votes > bg_votes)
        is_bg = (~conflict) & (vis_cnt > 0) & (act_votes == 0) & (dst_votes == 0)

        labels = torch.full((m,), SEM_UNKNOWN, device=device, dtype=torch.uint8)
        labels[is_bg] = SEM_BACKGROUND
        labels[is_active] = SEM_ACTIVE
        labels[is_dest] = SEM_DEST

        ix, iy, iz = surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2]
        sem_out[bi, ix, iy, iz] = labels
        vis_out[bi, ix, iy, iz] = vis_cnt.to(torch.int16)

    return {
        "semantic_label": sem_out,
        "active_surface": sem_out == SEM_ACTIVE,
        "dest_surface": sem_out == SEM_DEST,
        "visible_views": vis_out,
    }


def _stratified_morton_pick(
    surf_ijk: torch.Tensor, sem_labels: torch.Tensor, max_surfels: int
) -> torch.Tensor:
    """Select up to ``max_surfels`` indices with canonical 3D Morton stratification."""
    m = surf_ijk.shape[0]
    if m <= max_surfels:
        order = torch.argsort(
            _morton_3d(surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2])
        )
        return order

    morton = _morton_3d(surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2])
    act_idx = torch.nonzero(sem_labels == SEM_ACTIVE, as_tuple=False).squeeze(-1)
    dst_idx = torch.nonzero(sem_labels == SEM_DEST, as_tuple=False).squeeze(-1)
    oth_idx = torch.nonzero(
        (sem_labels != SEM_ACTIVE) & (sem_labels != SEM_DEST), as_tuple=False
    ).squeeze(-1)

    def _uniform_stride(indices: torch.Tensor, k: int) -> torch.Tensor:
        if indices.numel() == 0 or k <= 0:
            return indices[:0]
        sorted_idx = indices[torch.argsort(morton[indices])]
        if sorted_idx.numel() <= k:
            return sorted_idx
        pos = (
            torch.linspace(0, sorted_idx.numel() - 1, k, device=indices.device)
            .round()
            .long()
        )
        return sorted_idx[pos]

    k_act = min(act_idx.numel(), max_surfels // 2)
    k_dst = min(dst_idx.numel(), max_surfels // 4)
    k_oth = min(oth_idx.numel(), max_surfels - k_act - k_dst)
    rem = max_surfels - (k_act + k_dst + k_oth)
    if rem > 0 and act_idx.numel() > k_act:
        take = min(rem, act_idx.numel() - k_act)
        k_act += take
        rem -= take
    if rem > 0 and dst_idx.numel() > k_dst:
        take = min(rem, dst_idx.numel() - k_dst)
        k_dst += take
        rem -= take
    if rem > 0 and oth_idx.numel() > k_oth:
        k_oth += min(rem, oth_idx.numel() - k_oth)

    chosen = torch.cat(
        (
            _uniform_stride(act_idx, k_act),
            _uniform_stride(dst_idx, k_dst),
            _uniform_stride(oth_idx, k_oth),
        ),
        dim=0,
    )
    return chosen[torch.argsort(morton[chosen])]


def export_discrete_interface(
    occ_logits: torch.Tensor,
    subcell_offset: torch.Tensor,
    normal_ee: torch.Tensor,
    *,
    grid: VoxelGrid,
    semantic_label: torch.Tensor | None = None,
    goal_p_ee: torch.Tensor | None = None,
    num_surfels: int = 512,
    pos_quantum_m: float = 0.002,
) -> dict[str, torch.Tensor]:
    """Export gradient-cut discrete ``(G, S)`` firewall interface for downstream control.

    Surfel layout ``S`` has shape ``[B, N, 12]``:
        ``[0:3]`` 2 mm quantized ``p_ee``,
        ``[3:6]`` 162-dir spherical-codebook quantized ``n_ee``,
        ``[6]`` 4-bin calibrated uncertainty in ``{0, 1/3, 2/3, 1}``,
        ``[7]`` discrete ``active`` flag in ``{0, 1}``,
        ``[8:11]`` 2 mm quantized ``goal_delta_p_ee``,
        ``[11]`` discrete ``contact_mode`` in ``{0, 1, 2, 3}``.
    """
    with torch.no_grad():
        logits = occ_logits.detach().float()
        subcell = subcell_offset.detach().float().clamp(-0.5, 0.5)
        normals = F.normalize(normal_ee.detach().float(), dim=1, eps=1e-6)
        b = logits.shape[0]
        device = logits.device

        probs = F.softmax(logits, dim=1)
        occ_grid = probs.argmax(dim=1).to(torch.uint8)
        entropy = -(probs * probs.clamp_min(1e-7).log()).sum(dim=1) / math.log(3.0)
        unc_bin = torch.floor(entropy.clamp(0.0, 0.999999) * 4.0).clamp(0.0, 3.0) / 3.0

        sem = (
            semantic_label.detach().to(device=device, dtype=torch.uint8)
            if semantic_label is not None
            else torch.zeros_like(occ_grid)
        )
        codebook = get_normal_codebook(device)  # [162, 3]
        origin = torch.tensor(grid.origin, device=device, dtype=torch.float32)
        vs = float(grid.voxel_size)
        q_m = float(pos_quantum_m)

        surfels = torch.zeros((b, num_surfels, 12), device=device, dtype=torch.float32)
        surfel_mask = torch.zeros((b, num_surfels), device=device, dtype=torch.bool)

        for bi in range(b):
            surf_ijk = torch.nonzero(occ_grid[bi] == OCC_SURFACE, as_tuple=False)
            if surf_ijk.shape[0] == 0:
                continue
            ix, iy, iz = surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2]
            sem_all = sem[bi, ix, iy, iz]
            pick = _stratified_morton_pick(surf_ijk, sem_all, num_surfels)
            sel_ijk = surf_ijk[pick]
            sx, sy, sz = sel_ijk[:, 0], sel_ijk[:, 1], sel_ijk[:, 2]
            k = sel_ijk.shape[0]

            off = subcell[bi, :, sx, sy, sz].T  # [K, 3]
            p_raw = origin.unsqueeze(0) + (sel_ijk.float() + 0.5 + off) * vs
            p_q = torch.round(p_raw / q_m) * q_m

            n_raw = normals[bi, :, sx, sy, sz].T  # [K, 3]
            cb_idx = (n_raw @ codebook.T).argmax(dim=-1)
            n_q = codebook[cb_idx]

            u_q = unc_bin[bi, sx, sy, sz].unsqueeze(-1)
            sem_sel = sem[bi, sx, sy, sz]
            act_q = (sem_sel == SEM_ACTIVE).float().unsqueeze(-1)
            mode_q = sem_sel.float().unsqueeze(-1)

            if goal_p_ee is not None:
                goal_pt = goal_p_ee[bi].detach().to(device=device, dtype=torch.float32)
                delta_q = torch.round((goal_pt.unsqueeze(0) - p_q) / q_m) * q_m
            elif bool((sem_all == SEM_DEST).any()):
                d_ijk = surf_ijk[sem_all == SEM_DEST]
                dx, dy, dz = d_ijk[:, 0], d_ijk[:, 1], d_ijk[:, 2]
                d_off = subcell[bi, :, dx, dy, dz].T
                d_pts = origin.unsqueeze(0) + (d_ijk.float() + 0.5 + d_off) * vs
                goal_pt = d_pts.mean(dim=0)
                delta_q = torch.round((goal_pt.unsqueeze(0) - p_q) / q_m) * q_m
            else:
                delta_q = torch.zeros_like(p_q)

            surfels[bi, :k] = torch.cat((p_q, n_q, u_q, act_q, delta_q, mode_q), dim=-1)
            surfel_mask[bi, :k] = True

    return {
        "occ_grid": occ_grid.detach(),
        "surfels": surfels.detach(),
        "surfel_mask": surfel_mask.detach(),
    }


class GeoExpert(nn.Module):
    """EE-local 3D Geometry Expert: frozen DINOv2 + lateral CNN + Cost Volume + 3D U-Net."""

    def __init__(
        self,
        config: GeoExpertConfig | None = None,
        *,
        load_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else GeoExpertConfig()
        c = self.config
        self.encoder = LateralFeatureEncoder(
            dinov2_model_path=c.dinov2_model_path,
            dinov2_config=c.dinov2_config,
            load_pretrained=load_pretrained,
            freeze_dinov2=c.freeze_dinov2,
            unfreeze_dinov2_blocks=c.unfreeze_dinov2_blocks,
            lateral_channels=c.lateral_channels,
            desc_channels=c.desc_channels,
            desc_groups=c.desc_groups,
        )
        if c.dinov2_config is None:
            c.dinov2_config = self.encoder.dinov2.config.to_dict()
        self.unet = UNet3D(
            in_channels=c.desc_groups + 3,
            channels=c.unet_channels,
            use_checkpoint=c.use_checkpoint,
        )

    def train(self, mode: bool = True) -> GeoExpert:
        super().train(mode)
        self.encoder.train(mode)
        return self

    def forward(
        self,
        rgb: torch.Tensor,
        intrinsics: torch.Tensor,
        ee2cam: torch.Tensor,
        *,
        grid: VoxelGrid | None = None,
        return_cost_volume: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict EE-local 3D occupancy, subcell offsets, and outward surface normals."""
        orig_hw = (
            (int(rgb.shape[-2]), int(rgb.shape[-1]))
            if rgb.shape[2] == 3
            else (int(rgb.shape[2]), int(rgb.shape[3]))
        )
        active_grid = grid if grid is not None else self.config.grid
        descriptors = self.encoder(rgb)
        cost_vol = build_multiview_cost_volume(
            descriptors,
            intrinsics,
            ee2cam,
            orig_hw=orig_hw,
            grid=active_grid,
            desc_groups=self.config.desc_groups,
            min_depth_m=self.config.min_depth_m,
        )
        out = self.unet(cost_vol)
        if return_cost_volume:
            out["cost_volume"] = cost_vol
        return out
