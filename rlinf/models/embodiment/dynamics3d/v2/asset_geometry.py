# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Analytic & 64^3 fp16 voxel SDF, balanced surface sampling, and MANO capsule boundary."""

from __future__ import annotations

import hashlib
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .raw_schema import quat_wxyz_to_rotmat

# 21 MANO joints + 11 anatomical midpoints (5 metacarpals, 5 fingertip bones, thumb-index web).
MANO_MIDPOINT_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 5),
    (0, 9),
    (0, 13),
    (0, 17),
    (3, 4),
    (7, 8),
    (11, 12),
    (15, 16),
    (19, 20),
    (1, 5),
)

# Anatomical capsule radii (m): 0.018 wrist, 0.015 palm, 0.009 proximal/middle, 0.008 tips/distal.
MANO_CAPSULE_RADII: np.ndarray = np.array(
    [0.018] + [0.015, 0.009, 0.009, 0.008] * 5 + [0.015] * 5 + [0.008] * 5 + [0.015],
    dtype=np.float32,
)

# (pt_idx, parent_joint, child_joint, is_tip) defining finger capsule axes.
_FINGER_BONES: tuple[tuple[int, int, int, bool], ...] = (
    *(
        entry
        for base in (1, 5, 9, 13, 17)
        for entry in (
            (base + 1, base, base + 2, False),
            (base + 2, base + 1, base + 3, False),
            (base + 3, base + 2, base + 3, True),
        )
    ),
    *((26 + f, 3 + 4 * f, 4 + 4 * f, False) for f in range(5)),
)

_THUMB_BONE_INDICES: frozenset[int] = frozenset({2, 3, 4, 26})

_MJ_GEOM_SPHERE: int = 2
_MJ_GEOM_CAPSULE: int = 3
_MJ_GEOM_ELLIPSOID: int = 4
_MJ_GEOM_CYLINDER: int = 5
_MJ_GEOM_BOX: int = 6
_MJ_GEOM_MESH: int = 7

_GridRec = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool
]
_MEM_CACHE: dict[str, _GridRec] = {}


@dataclass(frozen=True)
class _GeomPart:
    kind: Literal["box", "cylinder", "sphere", "mesh"]
    pos: np.ndarray
    rot: np.ndarray
    size: np.ndarray | None = None
    mesh: trimesh.Trimesh | None = None


def _primitive_sdf_and_grad(
    pts: np.ndarray, kind: str, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pts, dtype=np.float64)
    if kind == "sphere":
        d = np.linalg.norm(p, axis=-1)
        g = np.zeros_like(p)
        m = d > 1e-8
        g[m], g[~m, 2] = p[m] / d[m, None], 1.0
        return d - float(size[0]), g
    if kind == "cylinder":
        r, h = float(size[0]), float(size[1])
        rxy = np.hypot(p[:, 0], p[:, 1])
        dr, dz = rxy - r, np.abs(p[:, 2]) - h
        or_, oz = np.maximum(dr, 0.0), np.maximum(dz, 0.0)
        sdf = np.hypot(or_, oz) + np.minimum(np.maximum(dr, dz), 0.0)
        ux = np.where(rxy > 1e-8, p[:, 0] / np.maximum(rxy, 1e-8), 1.0)
        uy = np.where(rxy > 1e-8, p[:, 1] / np.maximum(rxy, 1e-8), 0.0)
        uz = np.where(p[:, 2] >= 0.0, 1.0, -1.0)
        g, on_all = np.zeros_like(p), np.hypot(or_, oz)
        out = on_all > 1e-8
        if np.any(out):
            on = on_all[out]
            g[out] = np.stack(
                [
                    ux[out] * or_[out] / on,
                    uy[out] * or_[out] / on,
                    uz[out] * oz[out] / on,
                ],
                axis=-1,
            )
        if np.any(~out):
            idx = np.nonzero(~out)[0]
            ri, zi = idx[dr[~out] >= dz[~out]], idx[dr[~out] < dz[~out]]
            g[ri, 0], g[ri, 1], g[zi, 2] = ux[ri], uy[ri], uz[zi]
        return sdf, g
    q = np.abs(p) - size[:3][None, :]
    out = np.maximum(q, 0.0)
    out_n = np.linalg.norm(out, axis=-1)
    sdf = out_n + np.minimum(np.max(q, axis=-1), 0.0)
    g, sgn, ext = np.zeros_like(p), np.where(p >= 0.0, 1.0, -1.0), out_n > 1e-8
    g[ext] = sgn[ext] * (out[ext] / out_n[ext, None])
    if np.any(~ext):
        ii, ax = np.nonzero(~ext)[0], np.argmax(q[~ext], axis=-1)
        g[ii, ax] = sgn[ii, ax]
    return sdf, g


def _sample_primitive_surface(
    kind: str, size: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    if kind == "sphere":
        u = rng.normal(size=(n, 3))
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
        return (u * float(size[0])).astype(np.float32), u.astype(np.float32)
    if kind == "cylinder":
        r, h = float(size[0]), float(size[1])
        a_s, a_c = 4.0 * math.pi * r * h, math.pi * r * r
        part = rng.choice(3, size=n, p=np.array([a_s, a_c, a_c]) / (a_s + 2.0 * a_c))
        pts, nrm = np.zeros((n, 3)), np.zeros((n, 3))
        if np.any(m0 := part == 0):
            ang = rng.uniform(0.0, 2.0 * math.pi, int(m0.sum()))
            pts[m0] = np.stack(
                [r * np.cos(ang), r * np.sin(ang), rng.uniform(-h, h, len(ang))], -1
            )
            nrm[m0] = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], -1)
        for pid, sgn in ((1, 1.0), (2, -1.0)):
            if np.any(mk := part == pid):
                cnt = int(mk.sum())
                rad = r * np.sqrt(rng.uniform(0.0, 1.0, cnt))
                ang = rng.uniform(0.0, 2.0 * math.pi, cnt)
                pts[mk] = np.stack(
                    [rad * np.cos(ang), rad * np.sin(ang), np.full(cnt, sgn * h)], -1
                )
                nrm[mk, 2] = sgn
        return pts.astype(np.float32), nrm.astype(np.float32)
    hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
    fa = np.array(
        [hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy], dtype=np.float64
    )
    faces = rng.choice(6, size=n, p=fa / max(float(fa.sum()), 1e-12))
    u, v = rng.uniform(-1.0, 1.0, n), rng.uniform(-1.0, 1.0, n)
    pts, nrm, half = np.zeros((n, 3)), np.zeros((n, 3)), np.array([hx, hy, hz])
    sgn, ax_a = np.where(faces % 2 == 0, 1.0, -1.0), faces // 2
    for ax in (0, 1, 2):
        if np.any(mk := ax_a == ax):
            o = [i for i in (0, 1, 2) if i != ax]
            pts[mk, ax], nrm[mk, ax] = sgn[mk] * half[ax], sgn[mk]
            pts[mk, o[0]], pts[mk, o[1]] = u[mk] * half[o[0]], v[mk] * half[o[1]]
    return pts.astype(np.float32), nrm.astype(np.float32)


def _clean_mesh(
    mesh: trimesh.Trimesh, scale: Sequence[float] | None = None
) -> trimesh.Trimesh:
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if scale is not None:
        sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
        verts *= sc[None, :]
        if float(np.prod(sc)) < 0.0:
            faces = faces[:, ::-1]
    g = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    g.merge_vertices(merge_tex=True, merge_norm=True)
    if g.is_watertight and g.volume < 0.0:
        g.invert()
    return g


def _mesh_grid_sdf(
    pts: np.ndarray,
    nrms: np.ndarray,
    axes: Sequence[np.ndarray],
    bmin: np.ndarray,
    pitch: float,
    is_watertight: bool,
) -> tuple[np.ndarray, np.ndarray]:
    dims = tuple(int(a.shape[0]) for a in axes)
    tree = cKDTree(pts)
    grid_pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    dists = tree.query(grid_pts)[0].reshape(dims)

    shell = dists <= (0.85 * pitch)
    filled = binary_fill_holes(shell)
    strict_in = filled & (~shell)
    if (not is_watertight) and strict_in.any():
        grads = np.gradient(gaussian_filter(filled.astype(np.float32), 1.2), pitch)
        g_out = np.stack([-grads[0], -grads[1], -grads[2]], axis=-1)
        s_ijk = np.clip(
            np.floor((pts - bmin) / pitch + 0.5).astype(np.int32),
            0,
            np.asarray(dims, dtype=np.int32) - 1,
        )
        g_s = g_out[s_ijk[:, 0], s_ijk[:, 1], s_ijk[:, 2]]
        flip = (np.linalg.norm(g_s, axis=-1) > 1e-6) & (
            np.sum(nrms * g_s, axis=-1) < 0.0
        )
        nrms = np.where(flip[:, None], -nrms, nrms)

    sign = np.where(strict_in, -1.0, 1.0)
    bx, by, bz = np.nonzero(shell)
    if bx.size:
        b_pts = np.stack([axes[0][bx], axes[1][by], axes[2][bz]], -1)
        k_nn = min(3, pts.shape[0])
        _, k_idx = tree.query(b_pts, k=k_nn)
        k_idx = k_idx[:, None] if k_nn == 1 else k_idx
        diff = b_pts[:, None, :] - pts[k_idx]
        w_k = 1.0 / np.maximum(np.linalg.norm(diff, axis=-1), 1e-6) ** 2
        dot_avg = np.sum(w_k * np.sum(diff * nrms[k_idx], axis=-1), axis=-1)
        sign[bx, by, bz] = np.where(dot_avg <= 0.0, -1.0, 1.0)
    return sign * dists, nrms


def _build_voxel_sdf_grid(
    mesh: trimesh.Trimesh, res: int = 64, pad: float = 0.04, n_surf: int = 32768
) -> _GridRec:
    """Build exact isotropic ``(res, res, res)`` fp16 local SDF grid and oriented surface samples."""
    ctr = 0.5 * (mesh.bounds[0].astype(np.float64) + mesh.bounds[1].astype(np.float64))
    half = 0.5 * float(np.max(mesh.extents)) + float(pad)
    bmin, bmax = ctr - half, ctr + half
    pitch = (2.0 * half) / max(res - 1, 1)
    axes = [np.linspace(bmin[i], bmax[i], res, dtype=np.float64) for i in range(3)]

    pts, fidx = trimesh.sample.sample_surface(mesh, n_surf, seed=0)
    nrms = mesh.face_normals[fidx].astype(np.float64)
    wt = bool(mesh.is_watertight)
    sdf, nrms = _mesh_grid_sdf(pts, nrms, axes, bmin, pitch, wt)
    sdf_fp16 = sdf.astype(np.float16)
    idx_s = np.linspace(0, pts.shape[0] - 1, min(4096, pts.shape[0]), dtype=np.int64)
    return (
        bmin,
        bmax,
        sdf_fp16,
        pts[idx_s].astype(np.float32),
        nrms[idx_s].astype(np.float32),
        float(mesh.area),
        wt,
    )


def _part_bounds_and_area(part: _GeomPart) -> tuple[np.ndarray, np.ndarray, float]:
    if part.kind == "mesh":
        assert part.mesh is not None
        return (
            part.mesh.bounds[0].astype(np.float64),
            part.mesh.bounds[1].astype(np.float64),
            float(part.mesh.area),
        )
    assert part.size is not None
    sz = part.size
    if part.kind == "sphere":
        r = float(sz[0])
        return part.pos - r, part.pos + r, 4.0 * math.pi * r * r
    if part.kind == "cylinder":
        r, h = float(sz[0]), float(sz[1])
        az = part.rot[:, 2]
        ext = r * np.sqrt(np.maximum(0.0, 1.0 - az * az)) + h * np.abs(az)
        return part.pos - ext, part.pos + ext, 2.0 * math.pi * r * (r + 2.0 * h)
    hx, hy, hz = float(sz[0]), float(sz[1]), float(sz[2])
    ext = np.abs(part.rot) @ np.array([hx, hy, hz], dtype=np.float64)
    area = 8.0 * (hx * hy + hy * hz + hx * hz)
    return part.pos - ext, part.pos + ext, area


def _build_compound_voxel_sdf_grid(
    parts: Sequence[_GeomPart],
    *,
    res: int = 64,
    pad: float = 0.04,
    n_surf: int = 32768,
) -> _GridRec:
    """Build exact CSG-union fp16 voxel SDF and exterior surface samples for >=1 local parts."""
    if len(parts) == 1 and parts[0].kind == "mesh":
        assert parts[0].mesh is not None
        return _build_voxel_sdf_grid(parts[0].mesh, res=res, pad=pad, n_surf=n_surf)

    bounds_areas = [_part_bounds_and_area(p) for p in parts]
    raw_min = np.min(np.stack([b[0] for b in bounds_areas], axis=0), axis=0)
    raw_max = np.max(np.stack([b[1] for b in bounds_areas], axis=0), axis=0)
    ctr = 0.5 * (raw_min + raw_max)
    half = 0.5 * float(np.max(raw_max - raw_min)) + float(pad)
    bmin, bmax = ctr - half, ctr + half
    pitch = (2.0 * half) / max(res - 1, 1)
    axes = [np.linspace(bmin[i], bmax[i], res, dtype=np.float64) for i in range(3)]
    dims = (res, res, res)
    grid_pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    rng = np.random.default_rng(0)

    if len(parts) == 1:
        p = parts[0]
        assert p.size is not None
        sdf = _primitive_sdf_and_grad((grid_pts - p.pos) @ p.rot, p.kind, p.size)[0]
        lp, ln = _sample_primitive_surface(p.kind, p.size, 4096, rng)
        wp = (lp.astype(np.float64) @ p.rot.T + p.pos).astype(np.float32)
        wn = (ln.astype(np.float64) @ p.rot.T).astype(np.float32)
        return (
            bmin,
            bmax,
            sdf.reshape(dims).astype(np.float16),
            wp,
            wn,
            bounds_areas[0][2],
            True,
        )

    total_area = sum(max(ba[2], 1e-12) for ba in bounds_areas)
    inside_union = np.zeros(dims, dtype=bool)
    part_pts: list[np.ndarray] = []
    part_nrms: list[np.ndarray] = []
    mesh_subgrids: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []

    for part, (pmin, pmax, parea) in zip(parts, bounds_areas):
        nk = max(256, int(round(n_surf * max(parea, 1e-12) / total_area)))
        lo = np.maximum(np.floor((pmin - bmin) / pitch).astype(np.int64) - 2, 0)
        hi = np.minimum(np.ceil((pmax - bmin) / pitch).astype(np.int64) + 3, res)
        for ax in range(3):
            if hi[ax] - lo[ax] < 2:
                if hi[ax] < res:
                    hi[ax] = min(res, lo[ax] + 2)
                else:
                    lo[ax] = max(0, hi[ax] - 2)
        sub_axes = [axes[ax][lo[ax] : hi[ax]] for ax in range(3)]
        sub_bmin = np.array([sub_axes[0][0], sub_axes[1][0], sub_axes[2][0]])
        sub_bmax = np.array([sub_axes[0][-1], sub_axes[1][-1], sub_axes[2][-1]])
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))

        if part.kind == "mesh":
            assert part.mesh is not None
            pts_k, fidx = trimesh.sample.sample_surface(part.mesh, nk, seed=0)
            nrms_k = part.mesh.face_normals[fidx].astype(np.float64)
            sub_sdf, nrms_k = _mesh_grid_sdf(
                pts_k, nrms_k, sub_axes, sub_bmin, pitch, bool(part.mesh.is_watertight)
            )
            inside_union[sl] |= sub_sdf <= 0.0
            part_pts.append(pts_k)
            part_nrms.append(nrms_k)
            mesh_subgrids.append((sub_bmin, sub_bmax, sub_sdf))
        else:
            assert part.size is not None
            lp, ln = _sample_primitive_surface(part.kind, part.size, nk, rng)
            part_pts.append(lp.astype(np.float64) @ part.rot.T + part.pos)
            part_nrms.append(ln.astype(np.float64) @ part.rot.T)
            sub_pts = np.stack(np.meshgrid(*sub_axes, indexing="ij"), -1).reshape(-1, 3)
            sub_sdf = _primitive_sdf_and_grad(
                (sub_pts - part.pos) @ part.rot, part.kind, part.size
            )[0].reshape(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
            inside_union[sl] |= sub_sdf <= 0.0
            mesh_subgrids.append(None)

    def _eval_part_sdf(j: int, q: np.ndarray) -> np.ndarray:
        pj = parts[j]
        if pj.kind != "mesh":
            assert pj.size is not None
            return _primitive_sdf_and_grad((q - pj.pos) @ pj.rot, pj.kind, pj.size)[0]
        sg = mesh_subgrids[j]
        assert sg is not None
        sb_min, sb_max, sb_sdf = sg
        out = np.full(q.shape[0], np.inf, dtype=np.float64)
        in_b = np.all((q >= sb_min) & (q <= sb_max), axis=-1)
        if np.any(in_b):
            out[in_b] = _query_trilinear(sb_min, sb_max, sb_sdf, q[in_b])[0]
        return out

    kept_pts: list[np.ndarray] = []
    kept_nrms: list[np.ndarray] = []
    outer_area = 0.0
    for i, (pts_i, nrms_i) in enumerate(zip(part_pts, part_nrms)):
        keep = np.ones(pts_i.shape[0], dtype=bool)
        for j, pj in enumerate(parts):
            if j == i:
                continue
            tol_in = 1e-4 if pj.kind != "mesh" else 0.25 * pitch
            eps_j = 1e-3 if pj.kind != "mesh" else max(1e-3, 0.5 * pitch)
            s0 = _eval_part_sdf(j, pts_i)
            s1 = _eval_part_sdf(j, pts_i + eps_j * nrms_i)
            keep &= (s0 >= -tol_in) & (s1 > 0.0)
        if np.any(keep):
            kept_pts.append(pts_i[keep])
            kept_nrms.append(nrms_i[keep])
            outer_area += bounds_areas[i][2] * (
                float(keep.sum()) / max(pts_i.shape[0], 1)
            )

    if kept_pts:
        outer_p = np.vstack(kept_pts)
        outer_n = np.vstack(kept_nrms)
    else:
        outer_p = np.vstack(part_pts)
        outer_n = np.vstack(part_nrms)
        outer_area = total_area

    dists = cKDTree(outer_p).query(grid_pts)[0].reshape(dims)
    sdf_fp16 = (np.where(inside_union, -1.0, 1.0) * dists).astype(np.float16)
    idx_s = np.linspace(
        0, outer_p.shape[0] - 1, min(4096, outer_p.shape[0]), dtype=np.int64
    )
    wt = all(
        True
        if p.kind != "mesh"
        else (p.mesh is not None and bool(p.mesh.is_watertight))
        for p in parts
    )
    return (
        bmin,
        bmax,
        sdf_fp16,
        outer_p[idx_s].astype(np.float32),
        outer_n[idx_s].astype(np.float32),
        float(outer_area),
        wt,
    )


def _load_cached_grid(key: str, cache_dir: Path | str | None) -> _GridRec | None:
    if key in _MEM_CACHE:
        return _MEM_CACHE[key]
    if cache_dir is not None and (cp := Path(cache_dir) / f"sdf_{key}.npz").is_file():
        with np.load(cp) as d:
            rec: _GridRec = (
                d["bmin"].astype(np.float64),
                d["bmax"].astype(np.float64),
                d["sdf_grid"].astype(np.float16),
                d["surf_pts"].astype(np.float32),
                d["surf_nrms"].astype(np.float32),
                float(d["area"]),
                bool(d["is_watertight"]),
            )
        _MEM_CACHE[key] = rec
        return rec
    return None


def _save_cached_grid(key: str, rec: _GridRec, cache_dir: Path | str | None) -> None:
    _MEM_CACHE[key] = rec
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cdir / f".sdf_{key}.{os.getpid()}.npz"
        np.savez(
            tmp,
            bmin=rec[0],
            bmax=rec[1],
            sdf_grid=rec[2],
            surf_pts=rec[3],
            surf_nrms=rec[4],
            area=np.array(rec[5]),
            is_watertight=np.array(rec[6]),
        )
        os.replace(tmp, cdir / f"sdf_{key}.npz")


def _parse_xml_geom_pose(
    geom: ET.Element, angle_degrees: bool
) -> tuple[np.ndarray, np.ndarray]:
    pos = (
        np.fromstring(geom.attrib["pos"], sep=" ", dtype=np.float64)
        if "pos" in geom.attrib
        else np.zeros(3, dtype=np.float64)
    )
    if "quat" in geom.attrib:
        rot = quat_wxyz_to_rotmat(
            np.fromstring(geom.attrib["quat"], sep=" ", dtype=np.float64)
        )
    elif "euler" in geom.attrib:
        eul = np.fromstring(geom.attrib["euler"], sep=" ", dtype=np.float64)
        rot = Rotation.from_euler("XYZ", eul, degrees=angle_degrees).as_matrix()
    else:
        rot = np.eye(3, dtype=np.float64)
    return pos, rot


def _query_trilinear(
    bmin: np.ndarray, bmax: np.ndarray, sdf_grid: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pts, dtype=np.float64)
    dims = np.asarray(sdf_grid.shape, dtype=np.int64)
    pitch = (bmax - bmin) / np.maximum(dims - 1, 1)
    clamped = np.clip(p, bmin, bmax)
    out_vec = p - clamped
    out_dist = np.linalg.norm(out_vec, axis=-1)
    u = (clamped - bmin) / pitch
    i0 = np.clip(np.floor(u).astype(np.int64), 0, dims - 2)
    f = u - i0
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c = np.stack(
        [
            sdf_grid[x0 + dx, y0 + dy, z0 + dz]
            for dz in (0, 1)
            for dy in (0, 1)
            for dx in (0, 1)
        ],
        axis=-1,
    ).astype(np.float64)
    c4 = c.reshape(-1, 2, 2, 2)  # [N, z, y, x]
    wx = np.stack([1.0 - fx, fx], -1)
    wy = np.stack([1.0 - fy, fy], -1)
    wz = np.stack([1.0 - fz, fz], -1)
    val = np.einsum("nzyx,nz,ny,nx->n", c4, wz, wy, wx)
    gx = np.einsum("nzy,nz,ny->n", c4[:, :, :, 1] - c4[:, :, :, 0], wz, wy) / pitch[0]
    gy = np.einsum("nzx,nz,nx->n", c4[:, :, 1, :] - c4[:, :, 0, :], wz, wx) / pitch[1]
    gz = np.einsum("nyx,ny,nx->n", c4[:, 1, :, :] - c4[:, 0, :, :], wy, wx) / pitch[2]
    grad = np.stack([gx, gy, gz], -1)
    if np.any(is_out := out_dist > 1e-9):
        val = np.where(is_out, np.maximum(val, 0.0) + out_dist, val)
        grad[is_out] = out_vec[is_out] / out_dist[is_out, None]
    gn = np.linalg.norm(grad, axis=-1, keepdims=True)
    return val, np.where(
        gn > 1e-8, grad / np.maximum(gn, 1e-8), np.array([0.0, 0.0, 1.0])
    )


@dataclass(frozen=True)
class AssetGeometry:
    """Analytic primitive or cached 64^3 fp16 voxel-grid mesh geometry."""

    kind: Literal["box", "cylinder", "sphere", "mesh"]
    size: np.ndarray | None = None
    bmin: np.ndarray | None = None
    bmax: np.ndarray | None = None
    sdf_grid: np.ndarray | None = None  # [res, res, res] fp16
    surf_pts: np.ndarray | None = None
    surf_nrms: np.ndarray | None = None
    area: float = 0.0
    is_watertight: bool = True

    @classmethod
    def from_primitive(
        cls, kind: Literal["box", "cylinder", "sphere"], size: Sequence[float]
    ) -> AssetGeometry:
        sz = np.asarray(size, dtype=np.float64).ravel()
        if kind == "sphere":
            area = 4.0 * math.pi * float(sz[0]) ** 2
        elif kind == "cylinder":
            area = 2.0 * math.pi * float(sz[0]) * (float(sz[0]) + 2.0 * float(sz[1]))
        elif kind == "box":
            area = 8.0 * float(sz[0] * sz[1] + sz[1] * sz[2] + sz[0] * sz[2])
        else:
            raise ValueError(f"Unsupported primitive kind: {kind!r}")
        return cls(kind=kind, size=sz, area=area, is_watertight=True)

    @classmethod
    def from_mesh(
        cls,
        mesh_or_path: trimesh.Trimesh | Path | str,
        *,
        scale: Sequence[float] | None = None,
        res: int = 64,
        pad: float = 0.04,
        cache_dir: Path | str | None = None,
    ) -> AssetGeometry:
        key: str | None = None
        if isinstance(mesh_or_path, (Path, str)):
            p = Path(mesh_or_path).resolve()
            st = p.stat()
            scale_key = tuple(float(x) for x in scale) if scale is not None else None
            sig = f"{p}|{st.st_mtime_ns}|{st.st_size}|{scale_key}|{res}|{pad}|fp16c"
            key = hashlib.sha256(sig.encode()).hexdigest()[:20]
            if (cached := _load_cached_grid(key, cache_dir)) is not None:
                return cls("mesh", None, *cached)
            raw = trimesh.load(p, force="mesh", process=False)
        else:
            raw = mesh_or_path
        rec = _build_voxel_sdf_grid(_clean_mesh(raw, scale=scale), res=res, pad=pad)
        if key is not None:
            _save_cached_grid(key, rec, cache_dir)
        return cls("mesh", None, *rec)

    @classmethod
    def from_mujoco_body(
        cls,
        m: object,
        body_id: int | str,
        *,
        res: int = 64,
        pad: float = 0.04,
        cache_dir: Path | str | None = None,
    ) -> AssetGeometry:
        """Extract all active collision geoms of ``body_id`` directly from a compiled MuJoCo MjModel."""
        if isinstance(body_id, str):
            import mujoco

            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_id))
            if bid < 0:
                raise ValueError(f"MuJoCo body not found: {body_id!r}")
        else:
            bid = int(body_id)

        gids = [
            gid
            for gid in range(int(m.ngeom))  # type: ignore[attr-defined]
            if int(m.geom_bodyid[gid]) == bid  # type: ignore[attr-defined]
            and (
                int(m.geom_contype[gid]) != 0  # type: ignore[attr-defined]
                or int(m.geom_conaffinity[gid]) != 0  # type: ignore[attr-defined]
            )
        ]
        if not gids:
            raise ValueError(f"MuJoCo body {body_id!r} has no active collision geoms")

        parts: list[_GeomPart] = []
        hasher = hashlib.sha256(f"mjbody_fp16v1|{res}|{pad}".encode())
        for gid in gids:
            gtype = int(m.geom_type[gid])  # type: ignore[attr-defined]
            pos = np.asarray(m.geom_pos[gid], dtype=np.float64)  # type: ignore[attr-defined]
            q = np.asarray(m.geom_quat[gid], dtype=np.float64)  # type: ignore[attr-defined]
            if q[0] < 0.0:
                q = -q
            rot = quat_wxyz_to_rotmat(q)
            sz = np.asarray(m.geom_size[gid], dtype=np.float64)  # type: ignore[attr-defined]
            hasher.update(f"|{gtype}".encode())
            hasher.update(pos.tobytes())
            hasher.update(q.tobytes())
            hasher.update(sz.tobytes())

            if gtype == _MJ_GEOM_SPHERE:
                parts.append(_GeomPart("sphere", pos, rot, sz[:1].copy()))
            elif gtype == _MJ_GEOM_CYLINDER:
                parts.append(_GeomPart("cylinder", pos, rot, sz[:2].copy()))
            elif gtype == _MJ_GEOM_BOX:
                parts.append(_GeomPart("box", pos, rot, sz[:3].copy()))
            elif gtype == _MJ_GEOM_CAPSULE:
                cap = trimesh.creation.capsule(
                    height=2.0 * float(sz[1]), radius=float(sz[0]), count=[16, 16]
                )
                v_loc = (
                    np.asarray(cap.vertices, dtype=np.float64) @ rot.T + pos[None, :]
                )
                tm = _clean_mesh(
                    trimesh.Trimesh(vertices=v_loc, faces=cap.faces, process=False)
                )
                parts.append(_GeomPart("mesh", np.zeros(3), np.eye(3), mesh=tm))
            elif gtype == _MJ_GEOM_ELLIPSOID:
                ell = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
                v_loc = (
                    np.asarray(ell.vertices, dtype=np.float64) * sz[:3][None, :]
                ) @ rot.T + pos[None, :]
                tm = _clean_mesh(
                    trimesh.Trimesh(vertices=v_loc, faces=ell.faces, process=False)
                )
                parts.append(_GeomPart("mesh", np.zeros(3), np.eye(3), mesh=tm))
            elif gtype == _MJ_GEOM_MESH:
                mid = int(m.geom_dataid[gid])  # type: ignore[attr-defined]
                v_adr = int(m.mesh_vertadr[mid])  # type: ignore[attr-defined]
                v_num = int(m.mesh_vertnum[mid])  # type: ignore[attr-defined]
                f_adr = int(m.mesh_faceadr[mid])  # type: ignore[attr-defined]
                f_num = int(m.mesh_facenum[mid])  # type: ignore[attr-defined]
                v_raw = np.asarray(
                    m.mesh_vert[v_adr : v_adr + v_num],
                    dtype=np.float64,  # type: ignore[attr-defined]
                )
                f_raw = np.asarray(
                    m.mesh_face[f_adr : f_adr + f_num],
                    dtype=np.int64,  # type: ignore[attr-defined]
                )
                hasher.update(v_raw.astype(np.float32).tobytes())
                hasher.update(f_raw.astype(np.int32).tobytes())
                v_loc = v_raw @ rot.T + pos[None, :]
                tm = _clean_mesh(
                    trimesh.Trimesh(vertices=v_loc, faces=f_raw, process=False)
                )
                parts.append(_GeomPart("mesh", np.zeros(3), np.eye(3), mesh=tm))
            else:
                raise ValueError(
                    f"Unsupported MuJoCo geom type {gtype} on body {body_id!r}"
                )

        if (
            len(parts) == 1
            and parts[0].kind != "mesh"
            and parts[0].size is not None
            and np.allclose(parts[0].pos, 0.0, atol=1e-7)
            and np.allclose(parts[0].rot, np.eye(3), atol=1e-6)
        ):
            return cls.from_primitive(parts[0].kind, parts[0].size)

        key = hasher.hexdigest()[:20]
        if (cached := _load_cached_grid(key, cache_dir)) is not None:
            return cls("mesh", None, *cached)
        rec = _build_compound_voxel_sdf_grid(parts, res=res, pad=pad)
        _save_cached_grid(key, rec, cache_dir)
        return cls("mesh", None, *rec)

    @classmethod
    def from_mujoco_xml(
        cls,
        xml_path: Path | str,
        *,
        res: int = 64,
        pad: float = 0.04,
        cache_dir: Path | str | None = None,
        geom_role: Literal["visual", "collision"] = "visual",
        abs_scale: bool = False,
        scale_mult: float = 1.0,
    ) -> AssetGeometry:
        if geom_role not in ("visual", "collision"):
            raise ValueError(f"Unsupported geom_role: {geom_role!r}")
        xp = Path(xml_path).resolve()
        root = ET.parse(xp).getroot()
        comp = root.find("compiler")
        angle_deg = (comp is None) or (comp.attrib.get("angle", "degree") == "degree")
        meshes = {m.attrib["name"]: m.attrib for m in root.findall(".//asset/mesh")}
        geoms = root.findall(".//worldbody//geom")
        if not geoms:
            raise ValueError(f"No geoms found in MuJoCo XML: {xp}")

        def _is_visual(g: ET.Element) -> bool:
            return (
                g.attrib.get("class") == "__VISUAL_MJT__"
                or "visual" in g.attrib.get("name", "")
                or (
                    g.attrib.get("contype") == "0"
                    and g.attrib.get("conaffinity") == "0"
                )
            )

        if geom_role == "visual":
            vis = [g for g in geoms if _is_visual(g)]
            selected = [vis[0]] if vis else [geoms[0]]
        else:
            col = [g for g in geoms if not _is_visual(g)]
            selected = col if col else geoms

        s_mult = float(scale_mult)
        if len(selected) == 1:
            geom = selected[0]
            pos, rot = _parse_xml_geom_pose(geom, angle_deg)
            is_ident = np.allclose(pos, 0.0, atol=1e-7) and np.allclose(
                rot, np.eye(3), atol=1e-6
            )
            gtype = geom.attrib.get("type", "sphere")
            if is_ident and gtype in ("box", "cylinder", "sphere"):
                sz = [float(x) * s_mult for x in geom.attrib["size"].split()]
                return cls.from_primitive(gtype, sz)  # type: ignore[arg-type]
            if is_ident and gtype == "mesh":
                ma = meshes[geom.attrib["mesh"]]
                raw_sc = (
                    np.fromstring(ma["scale"], sep=" ", dtype=np.float64)
                    if "scale" in ma
                    else np.ones(3, dtype=np.float64)
                )
                if abs_scale:
                    raw_sc = np.abs(raw_sc)
                sc: Sequence[float] | None = (
                    (raw_sc * s_mult).tolist()
                    if ("scale" in ma or s_mult != 1.0)
                    else None
                )
                if "file" in ma:
                    return cls.from_mesh(
                        xp.parent / ma["file"],
                        scale=sc,
                        res=res,
                        pad=pad,
                        cache_dir=cache_dir,
                    )
                verts = np.fromstring(ma["vertex"], sep=" ", dtype=np.float64).reshape(
                    -1, 3
                )
                if ma.get("face"):
                    faces = np.fromstring(ma["face"], sep=" ", dtype=np.int64).reshape(
                        -1, 3
                    )
                    raw_m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                else:
                    raw_m = trimesh.convex.convex_hull(verts)
                return cls.from_mesh(
                    raw_m, scale=sc, res=res, pad=pad, cache_dir=cache_dir
                )

        st = xp.stat()
        hasher = hashlib.sha256(
            f"mjxml_fp16v1|{xp}|{st.st_mtime_ns}|{st.st_size}|{geom_role}|{abs_scale}|{s_mult}|{res}|{pad}".encode()
        )
        parts: list[_GeomPart] = []
        for geom in selected:
            pos, rot = _parse_xml_geom_pose(geom, angle_deg)
            gtype = geom.attrib.get("type", "sphere")
            if gtype in ("box", "cylinder", "sphere"):
                sz = (
                    np.fromstring(geom.attrib["size"], sep=" ", dtype=np.float64)
                    * s_mult
                )
                parts.append(_GeomPart(gtype, pos, rot, sz))  # type: ignore[arg-type]
            elif gtype == "mesh":
                ma = meshes[geom.attrib["mesh"]]
                raw_sc = (
                    np.fromstring(ma["scale"], sep=" ", dtype=np.float64)
                    if "scale" in ma
                    else np.ones(3, dtype=np.float64)
                )
                if abs_scale:
                    raw_sc = np.abs(raw_sc)
                sc_arr = raw_sc * s_mult
                if "file" in ma:
                    mp = (xp.parent / ma["file"]).resolve()
                    mst = mp.stat()
                    hasher.update(
                        f"|{mp}|{mst.st_mtime_ns}|{mst.st_size}|{tuple(float(x) for x in sc_arr)}".encode()
                    )
                    raw_m = trimesh.load(mp, force="mesh", process=False)
                else:
                    verts = np.fromstring(
                        ma["vertex"], sep=" ", dtype=np.float64
                    ).reshape(-1, 3)
                    if ma.get("face"):
                        faces = np.fromstring(
                            ma["face"], sep=" ", dtype=np.int64
                        ).reshape(-1, 3)
                        raw_m = trimesh.Trimesh(
                            vertices=verts, faces=faces, process=False
                        )
                    else:
                        raw_m = trimesh.convex.convex_hull(verts)
                tm = _clean_mesh(raw_m, scale=sc_arr)
                v_loc = np.asarray(tm.vertices, dtype=np.float64) @ rot.T + pos[None, :]
                tm = _clean_mesh(
                    trimesh.Trimesh(vertices=v_loc, faces=tm.faces, process=False)
                )
                parts.append(_GeomPart("mesh", np.zeros(3), np.eye(3), mesh=tm))
            else:
                raise ValueError(f"Unsupported MuJoCo XML geom type {gtype!r} in {xp}")

        key = hasher.hexdigest()[:20]
        if (cached := _load_cached_grid(key, cache_dir)) is not None:
            return cls("mesh", None, *cached)
        rec = _build_compound_voxel_sdf_grid(parts, res=res, pad=pad)
        _save_cached_grid(key, rec, cache_dir)
        return cls("mesh", None, *rec)

    def sdf_and_grad_local(
        self, pts_local: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "mesh":
            assert (
                self.bmin is not None
                and self.bmax is not None
                and self.sdf_grid is not None
            )
            return _query_trilinear(self.bmin, self.bmax, self.sdf_grid, pts_local)
        assert self.size is not None
        return _primitive_sdf_and_grad(pts_local, self.kind, self.size)

    def sdf_and_grad_world(
        self, pts_world: np.ndarray, pos: np.ndarray, rot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p_loc = (np.asarray(pts_world, np.float64) - np.asarray(pos, np.float64)) @ rot
        sdf, g_loc = self.sdf_and_grad_local(p_loc)
        return sdf, g_loc @ rot.T

    def sample_surface_local(
        self, n: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "mesh":
            assert self.surf_pts is not None and self.surf_nrms is not None
            if n <= 0:
                return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
            idx = rng.choice(
                self.surf_pts.shape[0], size=n, replace=self.surf_pts.shape[0] < n
            )
            return self.surf_pts[idx].copy(), self.surf_nrms[idx].copy()
        assert self.size is not None
        return _sample_primitive_surface(self.kind, self.size, n, rng)


def scene_sdf_and_grad(
    pts_world: np.ndarray,
    geometries: Sequence[AssetGeometry],
    poses_7d: np.ndarray,
    *,
    static_plane_z: float | None = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute minimum scene SDF and outward unit gradient across objects and optional table plane."""
    pw, poses = np.asarray(pts_world, np.float64), np.asarray(poses_7d, np.float64)
    best_sdf = (
        pw[:, 2] - float(static_plane_z)
        if static_plane_z is not None
        else np.full(pw.shape[0], np.inf)
    )
    best_nrm = np.tile(np.array([0.0, 0.0, 1.0], np.float64), (pw.shape[0], 1))
    for i, geom in enumerate(geometries):
        s, g = geom.sdf_and_grad_world(
            pw, poses[i, :3], quat_wxyz_to_rotmat(poses[i, 3:7])
        )
        m = s < best_sdf
        best_sdf[m], best_nrm[m] = s[m], g[m]
    return best_sdf, best_nrm


def physical_solid_mask(sdf: np.ndarray) -> np.ndarray:
    """Return physical solid occupancy strictly satisfying ``SOLID <=> sdf <= 0``."""
    return np.asarray(sdf, dtype=np.float64) <= 0.0


def camera_observability(
    pts_world: np.ndarray,
    depth_maps_m: np.ndarray,
    cam_k: np.ndarray,
    cam2world: np.ndarray,
    *,
    surface_tol_m: float = 0.012,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.5,
) -> dict[str, np.ndarray]:
    """Compute camera-ray observability strictly decoupled from physical SDF occupancy."""
    pw = np.asarray(pts_world, dtype=np.float64)
    n = pw.shape[0]
    in_frustum = np.zeros(n, dtype=bool)
    ray_free = np.zeros(n, dtype=bool)
    surface_hit = np.zeros(n, dtype=bool)
    dm_all = np.asarray(depth_maps_m, dtype=np.float64)
    k_all = np.asarray(cam_k, dtype=np.float64)
    c2w_all = np.asarray(cam2world, dtype=np.float64)
    for v in range(dm_all.shape[0]):
        dm, k, c2w = dm_all[v], k_all[v], c2w_all[v]
        h, w = dm.shape
        pc = (pw - c2w[:3, 3][None, :]) @ c2w[:3, :3]
        z = pc[:, 2]
        iu = np.round(k[0, 0] * (pc[:, 0] / np.maximum(z, 1e-6)) + k[0, 2]).astype(
            np.int32
        )
        iv = np.round(k[1, 1] * (pc[:, 1] / np.maximum(z, 1e-6)) + k[1, 2]).astype(
            np.int32
        )
        ib = (z > min_depth_m) & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        in_frustum |= ib
        idx = np.flatnonzero(ib)
        if idx.size:
            d = dm[iv[idx], iu[idx]]
            ok = (d > min_depth_m) & (d < max_depth_m) & np.isfinite(d)
            ray_free[idx[ok & (z[idx] < d - surface_tol_m)]] = True
            surface_hit[idx[ok & (np.abs(z[idx] - d) <= surface_tol_m)]] = True
    return {
        "in_frustum": in_frustum,
        "ray_free": ray_free,
        "surface_hit": surface_hit,
        "occluded": ~(ray_free | surface_hit),
    }


def _allocate_quotas(total: int, weights: np.ndarray, *, floor: int) -> np.ndarray:
    quotas = np.full(weights.shape[0], floor, dtype=np.int64)
    if (rem := total - int(quotas.sum())) <= 0:
        return quotas
    raw = rem * (weights / max(float(weights.sum()), 1e-12))
    add = np.floor(raw).astype(np.int64)
    quotas += add
    if (leftover := rem - int(add.sum())) > 0:
        quotas[np.argsort(-(raw - add), kind="stable")[:leftover]] += 1
    return quotas


def sample_balanced_surface_points(
    objects: Sequence[AssetGeometry],
    n_total: int,
    rng: np.random.Generator,
    *,
    static_geometries: Sequence[tuple[AssetGeometry, np.ndarray]] | None = None,
    static_quota: int = 0,
    min_per_object: int | None = None,
) -> dict[str, np.ndarray]:
    """Sample surface points with guaranteed quota per dynamic object ``1..M`` plus static ``0``."""
    m = len(objects)
    if m == 0 and not static_geometries:
        raise ValueError("At least one dynamic or static geometry is required")
    n_static = min(max(int(static_quota), 0), n_total) if static_geometries else 0
    n_dyn = n_total - n_static
    pts_all, nrm_all, oid_all = [], [], []
    if n_static > 0 and static_geometries:
        s_q = _allocate_quotas(
            n_static,
            np.array([max(g.area, 1e-8) for g, _ in static_geometries]),
            floor=0,
        )
        for (geom, pose7), q in zip(static_geometries, s_q):
            if q > 0:
                lp, ln = geom.sample_surface_local(int(q), rng)
                rot = quat_wxyz_to_rotmat(pose7[3:7])
                pts_all.append(
                    (lp @ rot.T + np.asarray(pose7[:3], np.float64)[None, :]).astype(
                        np.float32
                    )
                )
                nrm_all.append((ln @ rot.T).astype(np.float32))
                oid_all.append(np.zeros(int(q), np.int32))
    if m > 0 and n_dyn > 0:
        floor = (
            min(int(min_per_object), n_dyn // m)
            if min_per_object is not None
            else (max(1, n_dyn // (2 * m)) if n_dyn >= m else 0)
        )
        d_q = _allocate_quotas(
            n_dyn, np.array([max(g.area, 1e-8) for g in objects]), floor=floor
        )
        for idx, (geom, q) in enumerate(zip(objects, d_q), start=1):
            if q > 0:
                lp, ln = geom.sample_surface_local(int(q), rng)
                pts_all.append(lp)
                nrm_all.append(ln)
                oid_all.append(np.full(int(q), idx, np.int32))
    if not pts_all:
        return {
            "local_pts": np.zeros((0, 3), np.float32),
            "local_normals": np.zeros((0, 3), np.float32),
            "obj_id": np.zeros(0, np.int32),
        }
    return {
        "local_pts": np.vstack(pts_all).astype(np.float32),
        "local_normals": np.vstack(nrm_all).astype(np.float32),
        "obj_id": np.concatenate(oid_all).astype(np.int32),
    }


def validate_mano_joints(joints_21: np.ndarray, *, min_z: float = 0.05) -> bool:
    """Return True iff raw camera-frame MANO 21 joints are finite, non-sentinel (-1), and ``z > min_z``."""
    j = np.asarray(joints_21, dtype=np.float64)
    if j.shape != (21, 3):
        raise ValueError(f"Expected MANO joints shape (21, 3), got {j.shape}")
    if not np.all(np.isfinite(j)) or np.any(
        np.all(np.isclose(j, -1.0, atol=1e-4), axis=-1)
    ):
        return False
    return bool(np.all(j[:, 2] > min_z + 1e-6))


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else fallback.copy()


def mano_joints_to_boundary32(
    joints_21: np.ndarray,
    *,
    min_z: float = 0.05,
    transform: np.ndarray | None = None,
    handedness: Literal["right", "left"] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Map camera-frame MANO 21 joints to outer-surface capsule boundary ``(pts, normals, radii, valid)``.

    Offsets each of the 32 skeleton landmarks (21 joints + 11 bone midpoints) onto the
    palmar/distal capsule surface using anatomical radii (~8 mm fingers, ~15 mm palm).
    """
    if not validate_mano_joints(joints_21, min_z=min_z):
        return (
            np.zeros((32, 3), dtype=np.float32),
            np.zeros((32, 3), dtype=np.float32),
            np.zeros((32,), dtype=np.float32),
            False,
        )
    j = np.asarray(joints_21, dtype=np.float64)
    centers = np.concatenate(
        [j, np.stack([0.5 * (j[a] + j[b]) for a, b in MANO_MIDPOINT_PAIRS], axis=0)],
        axis=0,
    )
    raw_pn = _unit(np.cross(j[5] - j[0], j[17] - j[0]), np.array([0.0, 0.0, 1.0]))
    hand_sign = 1.0
    if handedness == "left":
        hand_sign = -1.0
    elif handedness is None:
        curl = np.mean(j[[4, 8, 12, 16, 20]], axis=0) - np.mean(
            j[[5, 9, 13, 17]], axis=0
        )
        if float(np.dot(raw_pn, curl)) < -1e-3:
            hand_sign = -1.0
    pn = hand_sign * raw_pn
    u_lat = _unit(j[17] - j[5], np.array([1.0, 0.0, 0.0]))
    idx_target = 0.5 * (j[5] + j[8])

    normals = np.tile(pn[None, :], (32, 1))
    for k, ia, ib, is_tip in _FINGER_BONES:
        axis = _unit(j[ib] - j[ia], pn)
        if k in _THUMB_BONE_INDICES:
            opp = idx_target - centers[k]
            perp = _unit(opp - float(np.dot(opp, axis)) * axis, pn)
        else:
            perp = _unit(hand_sign * np.cross(axis, u_lat), pn)
        normals[k] = _unit(perp + 0.35 * axis, pn) if is_tip else perp

    radii = MANO_CAPSULE_RADII.astype(np.float64)
    pts = centers + radii[:, None] * normals
    if transform is not None:
        t4 = np.asarray(transform, dtype=np.float64)
        rot = t4[:3, :3]
        pts = pts @ rot.T + t4[:3, 3]
        normals = normals @ rot.T
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    return (
        pts.astype(np.float32),
        normals.astype(np.float32),
        MANO_CAPSULE_RADII.copy(),
        True,
    )
