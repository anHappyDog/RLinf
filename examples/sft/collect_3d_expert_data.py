#!/usr/bin/env python3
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

"""Multi-process MuJoCo z-buffer collector for EE-local 3D Geometry Expert training.

Generates calibrated 3-view (external + 6-8 cm wrist parallax pair) procedural scenes
with independent 5-factor randomization:
  1. 360-deg full-hemisphere external camera azimuth + elevation + FOV.
  2. Table/object height shift in [-12 cm, +18 cm].
  3. Random procedural textures, lighting, and object/table colors.
  4. Diverse object shapes (cubes, cylinders, tall bottles, wide hollow bowls/cups, clutter).
  5. Random wrist pose + 6-8 cm wrist parallax pair + +-2 deg / +-2 cm calibration jitter.

All 3D voxel labels (free / surface / unknown, subcell offset, outward normal) are built
STRICTLY from rendered z-buffers with ZERO CAD backside supervision.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rlinf.models.embodiment.geo_expert import (  # noqa: E402
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    VoxelGrid,
)


def _normalize_rows(
    vecs: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    valid = norms[..., 0] > eps
    out = np.zeros_like(vecs, dtype=np.float64)
    out[valid] = vecs[valid] / norms[valid]
    return out, valid


def _rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis_angle / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


def apply_extrinsic_jitter(
    ee2cam: np.ndarray,
    rng: np.random.Generator,
    *,
    max_rot_deg: float = 2.0,
    max_trans_cm: float = 2.0,
) -> np.ndarray:
    """Apply bounded SE(3) calibration jitter independently to each view in ``ee2cam``."""
    out = np.asarray(ee2cam, dtype=np.float64).copy()
    max_rad = math.radians(float(max_rot_deg))
    max_m = float(max_trans_cm) / 100.0
    for v in range(out.shape[0]):
        if max_rad > 0.0:
            axis = rng.normal(size=3)
            axis_n = float(np.linalg.norm(axis))
            if axis_n > 1e-8:
                angle = float(rng.uniform(-max_rad, max_rad))
                dr = _rodrigues((axis / axis_n) * angle)
                out[v, :3, :3] = dr @ out[v, :3, :3]
        if max_m > 0.0:
            out[v, :3, 3] += rng.uniform(-max_m, max_m, size=3)
    return out.astype(np.float32)


def _look_at_cv(
    cam_pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray, roll_rad: float = 0.0
) -> np.ndarray:
    """Build OpenCV camera-to-world rotation ``[+x right, +y down, +z forward]``."""
    z_ax = target - cam_pos
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-8)
    up = up_hint.astype(np.float64)
    if abs(float(np.dot(z_ax, up))) > 0.98:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = np.cross(z_ax, up)
    x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1e-8)
    y_ax = np.cross(z_ax, x_ax)  # points down in OpenCV convention
    rot_cv = np.column_stack([x_ax, y_ax, z_ax])
    if abs(roll_rad) > 1e-8:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        rot_cv = rot_cv @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot_cv


def _cv_to_mujoco_xyaxes(rot_cv: np.ndarray) -> str:
    """Convert OpenCV ``cam2world`` rotation into MuJoCo ``xyaxes`` (OpenGL +x, +y)."""
    rot_gl = rot_cv @ np.diag([1.0, -1.0, -1.0])
    x_ax = rot_gl[:, 0]
    y_ax = rot_gl[:, 1]
    return (
        f"{x_ax[0]:.6f} {x_ax[1]:.6f} {x_ax[2]:.6f} "
        f"{y_ax[0]:.6f} {y_ax[1]:.6f} {y_ax[2]:.6f}"
    )


def build_zbuffer_voxel_labels(
    depths_m: np.ndarray,
    intrinsics: np.ndarray,
    ee2cam: np.ndarray,
    grid: VoxelGrid,
    *,
    min_depth_m: float = 0.02,
    max_depth_m: float = 2.5,
    max_neighbor_jump_m: float = 0.015,
) -> dict[str, np.ndarray]:
    """Build visible-only EE-local voxel labels strictly from rendered z-buffers.

    Labels follow:
        - ``OCC_FREE (0)``: strictly in front of the first depth hit in >= 1 view.
        - ``OCC_SURFACE (1)``: contains >= 1 backprojected visible depth hit.
        - ``OCC_UNKNOWN (2)``: behind first hit or outside all camera FOVs.
    """
    depths = np.asarray(depths_m, dtype=np.float64)
    intr = np.asarray(intrinsics, dtype=np.float64)
    t_ec_all = np.asarray(ee2cam, dtype=np.float64)
    n_views, h, w = depths.shape
    nx, ny, nz = grid.dims
    origin = np.asarray(grid.origin, dtype=np.float64)
    vs = float(grid.voxel_size)
    half_diag = 0.5 * math.sqrt(3.0) * vs

    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vox_ee = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    any_free = np.zeros(nx * ny * nz, dtype=bool)
    all_pts: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_vdir: list[np.ndarray] = []

    us_grid, vs_grid = np.meshgrid(
        np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    )

    for v in range(n_views):
        d_map = depths[v]
        fx, fy, cx, cy = (float(x) for x in intr[v])
        rot = t_ec_all[v, :3, :3]
        trans = t_ec_all[v, :3, 3]
        cam_pos_ee = -(rot.T @ trans)

        # 1) Projective ray carving strictly in front of first z-buffer hit.
        vox_cam = vox_ee @ rot.T + trans[None, :]
        z_v = vox_cam[:, 2]
        front = z_v > min_depth_m
        if np.any(front):
            idx_f = np.nonzero(front)[0]
            u_f = np.floor(fx * vox_cam[idx_f, 0] / z_v[idx_f] + cx).astype(np.int64)
            v_f = np.floor(fy * vox_cam[idx_f, 1] / z_v[idx_f] + cy).astype(np.int64)
            in_img = (u_f >= 0) & (u_f < w) & (v_f >= 0) & (v_f < h)
            if np.any(in_img):
                idx_i = idx_f[in_img]
                d_meas = d_map[v_f[in_img], u_f[in_img]]
                d_ok = (
                    np.isfinite(d_meas)
                    & (d_meas > min_depth_m)
                    & (d_meas < max_depth_m)
                )
                free_m = d_ok & (z_v[idx_i] < (d_meas - half_diag))
                if np.any(free_m):
                    any_free[idx_i[free_m]] = True

        # 2) Backproject visible z-buffer pixels into EE frame + depth-patch normals.
        valid = np.isfinite(d_map) & (d_map > min_depth_m) & (d_map < max_depth_m)
        z_safe = np.where(valid, d_map, 0.0)
        pts_cam = np.stack(
            [
                (us_grid + 0.5 - cx) * z_safe / fx,
                (vs_grid + 0.5 - cy) * z_safe / fy,
                z_safe,
            ],
            axis=-1,
        )
        pts_ee = np.einsum("ji,hwj->hwi", rot, pts_cam - trans[None, None, :])

        nrm_ee = np.zeros((h, w, 3), dtype=np.float64)
        if h >= 3 and w >= 3:
            dc = d_map[1:-1, 1:-1]
            ok = (
                valid[1:-1, 1:-1]
                & valid[1:-1, :-2]
                & valid[1:-1, 2:]
                & valid[:-2, 1:-1]
                & valid[2:, 1:-1]
                & (np.abs(d_map[1:-1, :-2] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[1:-1, 2:] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[:-2, 1:-1] - dc) < max_neighbor_jump_m)
                & (np.abs(d_map[2:, 1:-1] - dc) < max_neighbor_jump_m)
            )
            du = pts_ee[1:-1, 2:] - pts_ee[1:-1, :-2]
            dv = pts_ee[2:, 1:-1] - pts_ee[:-2, 1:-1]
            n_unit, n_ok = _normalize_rows(np.cross(du, dv).reshape(-1, 3))
            n_unit = n_unit.reshape(h - 2, w - 2, 3)
            ok = ok & n_ok.reshape(h - 2, w - 2)
            vdir_mid = cam_pos_ee[None, None, :] - pts_ee[1:-1, 1:-1]
            flip = np.sum(n_unit * vdir_mid, axis=-1, keepdims=True) < 0.0
            n_unit = np.where(flip, -n_unit, n_unit)
            nrm_ee[1:-1, 1:-1] = np.where(ok[..., None], n_unit, 0.0)

        py, px = np.nonzero(valid)
        if len(py) > 0:
            p_flat = pts_ee[py, px]
            v_flat, _ = _normalize_rows(cam_pos_ee[None, :] - p_flat)
            all_pts.append(p_flat)
            all_nrm.append(nrm_ee[py, px])
            all_vdir.append(v_flat)

    occ = np.full((nx, ny, nz), OCC_UNKNOWN, dtype=np.uint8)
    occ.ravel()[any_free] = OCC_FREE

    if not all_pts:
        return {
            "occ_gt": occ,
            "surface_flat_idx": np.zeros((0,), dtype=np.int32),
            "surface_subcell": np.zeros((0, 3), dtype=np.float16),
            "surface_normal": np.zeros((0, 3), dtype=np.float16),
        }

    pts_cat = np.concatenate(all_pts, axis=0)
    nrm_cat = np.concatenate(all_nrm, axis=0)
    vdir_cat = np.concatenate(all_vdir, axis=0)

    ijk = np.floor((pts_cat - origin[None, :]) / vs).astype(np.int64)
    inb = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < nz)
    )
    if not np.any(inb):
        return {
            "occ_gt": occ,
            "surface_flat_idx": np.zeros((0,), dtype=np.int32),
            "surface_subcell": np.zeros((0, 3), dtype=np.float16),
            "surface_normal": np.zeros((0, 3), dtype=np.float16),
        }

    ijk = ijk[inb]
    pts_in = pts_cat[inb]
    nrm_in = nrm_cat[inb]
    vdir_in = vdir_cat[inb]

    flat_ids = ijk[:, 0] * (ny * nz) + ijk[:, 1] * nz + ijk[:, 2]
    uniq_flat, inv, counts = np.unique(
        flat_ids, return_inverse=True, return_counts=True
    )
    m = len(uniq_flat)

    p_sum = np.zeros((m, 3), dtype=np.float64)
    n_sum = np.zeros((m, 3), dtype=np.float64)
    v_sum = np.zeros((m, 3), dtype=np.float64)
    np.add.at(p_sum, inv, pts_in)
    np.add.at(n_sum, inv, nrm_in)
    np.add.at(v_sum, inv, vdir_in)

    p_mean = p_sum / counts[:, None]
    centers = vox_ee[uniq_flat]
    subcell = np.clip((p_mean - centers) / vs, -0.5, 0.5)

    v_unit, _ = _normalize_rows(v_sum)
    n_unit, n_ok = _normalize_rows(n_sum)
    flip = np.sum(n_unit * v_unit, axis=-1, keepdims=True) < 0.0
    n_unit = np.where(flip, -n_unit, n_unit)
    n_unit = np.where(n_ok[:, None], n_unit, 0.0)

    occ.ravel()[uniq_flat] = OCC_SURFACE
    return {
        "occ_gt": occ,
        "surface_flat_idx": uniq_flat.astype(np.int32),
        "surface_subcell": subcell.astype(np.float16),
        "surface_normal": n_unit.astype(np.float16),
    }


def _sample_object_specs(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Sample target + cluttered distractors covering cubes, cylinders, bottles, and hollow bowls."""
    shapes = ("box", "cylinder", "bottle", "bowl")
    n_objs = int(rng.integers(3, 8))
    specs: list[dict[str, Any]] = []
    centers_xy: list[tuple[float, float, float]] = []

    for idx in range(n_objs):
        kind = str(shapes[int(rng.integers(0, len(shapes)))])
        if kind == "box":
            sx = float(rng.uniform(0.016, 0.048))
            sy = float(rng.uniform(0.016, 0.048))
            sz = float(rng.uniform(0.016, 0.055))
            radius = math.hypot(sx, sy)
            height = 2.0 * sz
            params: dict[str, Any] = {"sx": sx, "sy": sy, "sz": sz}
        elif kind == "cylinder":
            r = float(rng.uniform(0.015, 0.042))
            hz = float(rng.uniform(0.016, 0.060))
            radius = r
            height = 2.0 * hz
            params = {"r": r, "hz": hz}
        elif kind == "bottle":
            r_body = float(rng.uniform(0.020, 0.036))
            h_body = float(rng.uniform(0.065, 0.115))
            r_neck = r_body * float(rng.uniform(0.35, 0.55))
            h_neck = float(rng.uniform(0.030, 0.055))
            radius = r_body
            height = h_body + h_neck
            params = {
                "r_body": r_body,
                "h_body": h_body,
                "r_neck": r_neck,
                "h_neck": h_neck,
            }
        else:  # wide hollow bowl / cup
            r_mid = float(rng.uniform(0.035, 0.072))
            wall_t = float(rng.uniform(0.005, 0.009))
            wall_h = float(rng.uniform(0.035, 0.085))
            base_h = float(rng.uniform(0.006, 0.010))
            radius = r_mid + 0.5 * wall_t
            height = wall_h
            params = {
                "r_mid": r_mid,
                "wall_t": wall_t,
                "wall_h": wall_h,
                "base_h": base_h,
                "n_seg": 12,
            }

        placed = False
        for _ in range(30):
            if idx == 0:
                x = float(rng.uniform(-0.08, 0.08))
                y = float(rng.uniform(-0.08, 0.08))
            else:
                x = float(rng.uniform(-0.22, 0.22))
                y = float(rng.uniform(-0.22, 0.22))
            if all(
                math.hypot(x - ox, y - oy) >= (radius + orad + 0.012)
                for ox, oy, orad in centers_xy
            ):
                centers_xy.append((x, y, radius))
                placed = True
                break
        if not placed:
            continue

        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        rgb1 = rng.uniform(0.08, 0.95, size=3).tolist()
        rgb2 = rng.uniform(0.08, 0.95, size=3).tolist()
        tex_builtin = str(rng.choice(["flat", "checker", "gradient"]))
        specs.append(
            {
                "id": idx,
                "kind": kind,
                "x": x,
                "y": y,
                "yaw": yaw,
                "radius": radius,
                "height": height,
                "params": params,
                "rgb1": rgb1,
                "rgb2": rgb2,
                "tex_builtin": tex_builtin,
                "specular": float(rng.uniform(0.05, 0.8)),
                "shininess": float(rng.uniform(0.1, 0.9)),
            }
        )
    return specs


def _build_scene_xml(
    table_z: float,
    obj_specs: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    rng: np.random.Generator,
) -> str:
    """Assemble procedural MuJoCo XML with random textures, lights, objects, and cameras."""
    t_rgb1 = rng.uniform(0.15, 0.85, size=3)
    t_rgb2 = rng.uniform(0.15, 0.85, size=3)
    t_builtin = str(rng.choice(["checker", "gradient", "flat"]))
    t_rep = int(rng.integers(2, 10))
    f_rgb1 = rng.uniform(0.10, 0.50, size=3)
    f_rgb2 = rng.uniform(0.10, 0.50, size=3)

    assets: list[str] = [
        (
            f'<texture name="tex_table" type="2d" builtin="{t_builtin}" '
            f'rgb1="{t_rgb1[0]:.3f} {t_rgb1[1]:.3f} {t_rgb1[2]:.3f}" '
            f'rgb2="{t_rgb2[0]:.3f} {t_rgb2[1]:.3f} {t_rgb2[2]:.3f}" width="128" height="128"/>'
        ),
        f'<material name="mat_table" texture="tex_table" texrepeat="{t_rep} {t_rep}" '
        f'specular="{rng.uniform(0.05, 0.5):.2f}" shininess="{rng.uniform(0.1, 0.6):.2f}"/>',
        (
            f'<texture name="tex_floor" type="2d" builtin="checker" '
            f'rgb1="{f_rgb1[0]:.3f} {f_rgb1[1]:.3f} {f_rgb1[2]:.3f}" '
            f'rgb2="{f_rgb2[0]:.3f} {f_rgb2[1]:.3f} {f_rgb2[2]:.3f}" width="64" height="64"/>'
        ),
        '<material name="mat_floor" texture="tex_floor" texrepeat="6 6"/>',
    ]

    geoms: list[str] = [
        f'<geom name="floor" type="plane" pos="0 0 {table_z - 0.45:.4f}" size="3 3 0.1" material="mat_floor"/>',
        f'<geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.45 0.45 0.02" material="mat_table"/>',
    ]

    # 2-3 randomized lights
    n_lights = int(rng.integers(2, 4))
    for li in range(n_lights):
        l_az = float(rng.uniform(0.0, 2.0 * math.pi))
        l_r = float(rng.uniform(0.4, 1.8))
        l_z = table_z + float(rng.uniform(0.8, 2.0))
        diff = float(rng.uniform(0.35, 0.85))
        amb = float(rng.uniform(0.08, 0.25)) if li == 0 else 0.0
        geoms.append(
            f'<light pos="{l_r * math.cos(l_az):.3f} {l_r * math.sin(l_az):.3f} {l_z:.3f}" '
            f'dir="{-0.3 * math.cos(l_az):.3f} {-0.3 * math.sin(l_az):.3f} -1" '
            f'diffuse="{diff:.2f} {diff:.2f} {diff:.2f}" '
            f'ambient="{amb:.2f} {amb:.2f} {amb:.2f}" castshadow="true"/>'
        )

    for obj in obj_specs:
        oid = int(obj["id"])
        r1, r2 = obj["rgb1"], obj["rgb2"]
        rep = int(rng.integers(1, 5))
        assets.append(
            f'<texture name="tex_o{oid}" type="2d" builtin="{obj["tex_builtin"]}" '
            f'rgb1="{r1[0]:.3f} {r1[1]:.3f} {r1[2]:.3f}" '
            f'rgb2="{r2[0]:.3f} {r2[1]:.3f} {r2[2]:.3f}" width="64" height="64"/>'
        )
        assets.append(
            f'<material name="mat_o{oid}" texture="tex_o{oid}" texrepeat="{rep} {rep}" '
            f'specular="{obj["specular"]:.2f}" shininess="{obj["shininess"]:.2f}"/>'
        )

        x, y, yaw = float(obj["x"]), float(obj["y"]), float(obj["yaw"])
        p = obj["params"]
        kind = obj["kind"]
        mat = f'material="mat_o{oid}"'
        if kind == "box":
            z0 = table_z + p["sz"]
            geoms.append(
                f'<geom name="o{oid}" type="box" pos="{x:.4f} {y:.4f} {z0:.4f}" '
                f'euler="0 0 {yaw:.4f}" size="{p["sx"]:.4f} {p["sy"]:.4f} {p["sz"]:.4f}" {mat}/>'
            )
        elif kind == "cylinder":
            z0 = table_z + p["hz"]
            geoms.append(
                f'<geom name="o{oid}" type="cylinder" pos="{x:.4f} {y:.4f} {z0:.4f}" '
                f'size="{p["r"]:.4f} {p["hz"]:.4f}" {mat}/>'
            )
        elif kind == "bottle":
            z_b = table_z + 0.5 * p["h_body"]
            z_n = table_z + p["h_body"] + 0.5 * p["h_neck"]
            geoms.append(
                f'<geom name="o{oid}_b" type="cylinder" pos="{x:.4f} {y:.4f} {z_b:.4f}" '
                f'size="{p["r_body"]:.4f} {0.5 * p["h_body"]:.4f}" {mat}/>'
            )
            geoms.append(
                f'<geom name="o{oid}_n" type="cylinder" pos="{x:.4f} {y:.4f} {z_n:.4f}" '
                f'size="{p["r_neck"]:.4f} {0.5 * p["h_neck"]:.4f}" {mat}/>'
            )
        else:  # hollow bowl / cup
            r_mid = p["r_mid"]
            wt = p["wall_t"]
            wh = p["wall_h"]
            bh = p["base_h"]
            n_seg = int(p["n_seg"])
            geoms.append(
                f'<geom name="o{oid}_base" type="cylinder" '
                f'pos="{x:.4f} {y:.4f} {table_z + 0.5 * bh:.4f}" '
                f'size="{r_mid + 0.4 * wt:.4f} {0.5 * bh:.4f}" {mat}/>'
            )
            seg_len = 2.0 * r_mid * math.tan(math.pi / n_seg) * 0.54
            for si in range(n_seg):
                ang = yaw + (2.0 * math.pi * si) / n_seg
                wx = x + r_mid * math.cos(ang)
                wy = y + r_mid * math.sin(ang)
                wz = table_z + 0.5 * wh
                geoms.append(
                    f'<geom name="o{oid}_w{si}" type="box" '
                    f'pos="{wx:.4f} {wy:.4f} {wz:.4f}" euler="0 0 {ang:.4f}" '
                    f'size="{0.5 * wt:.4f} {seg_len:.4f} {0.5 * wh:.4f}" {mat}/>'
                )

    for cam in cameras:
        pos = cam["pos"]
        geoms.append(
            f'<camera name="{cam["name"]}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'xyaxes="{cam["xyaxes"]}" fovy="{cam["fovy"]:.3f}"/>'
        )

    return (
        "<mujoco>"
        '<visual><global offwidth="1024" offheight="1024"/></visual>'
        f"<asset>{''.join(assets)}</asset>"
        f"<worldbody>{''.join(geoms)}</worldbody>"
        "</mujoco>"
    )


def _sample_ee_and_cameras(
    target_world: np.ndarray,
    rng: np.random.Generator,
    *,
    ee_z_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Sample EE pose and calibrated 3-view cameras (360-deg ext + 6-8 cm wrist pair)."""
    hover_z = (
        float(ee_z_override)
        if ee_z_override is not None
        else float(target_world[2] + rng.uniform(0.11, 0.23))
    )
    ee_pos = np.array(
        [
            float(target_world[0] + rng.uniform(-0.045, 0.045)),
            float(target_world[1] + rng.uniform(-0.045, 0.045)),
            hover_z,
        ],
        dtype=np.float64,
    )
    # EE +z points downward toward the scene, +x/+y rotated randomly with small tilt.
    yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    tilt_x = math.radians(float(rng.uniform(-18.0, 18.0)))
    tilt_y = math.radians(float(rng.uniform(-18.0, 18.0)))
    base_down = np.diag([1.0, -1.0, -1.0])
    r_yaw = _rodrigues(np.array([0.0, 0.0, yaw]))
    r_tilt = _rodrigues(np.array([tilt_x, tilt_y, 0.0]))
    ee_rot = r_yaw @ base_down @ r_tilt

    # 1) External camera: full 360-deg hemisphere azimuth + 18..75 deg elevation.
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    el = math.radians(float(rng.uniform(18.0, 75.0)))
    dist = float(rng.uniform(0.48, 1.00))
    ext_pos = target_world + np.array(
        [
            dist * math.cos(el) * math.cos(az),
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
        ]
    )
    ext_look = target_world + rng.uniform(-0.03, 0.03, size=3)
    ext_rot_cv = _look_at_cv(
        ext_pos,
        ext_look,
        np.array([0.0, 0.0, 1.0]),
        roll_rad=math.radians(float(rng.uniform(-12.0, 12.0))),
    )

    # 2) Wrist view 0: near EE looking toward target zone.
    w0_local = np.array(
        [
            float(rng.uniform(-0.02, 0.02)),
            float(rng.uniform(-0.05, -0.02)),
            float(rng.uniform(-0.03, 0.01)),
        ]
    )
    w0_pos = ee_pos + ee_rot @ w0_local
    w_look = target_world + rng.uniform(-0.02, 0.02, size=3)
    w_up = -ee_rot[:, 1]
    w0_rot_cv = _look_at_cv(w0_pos, w_look, w_up, roll_rad=0.0)

    # 3) Wrist view 1: 6-8 cm lateral parallax baseline from wrist_0.
    baseline = float(rng.uniform(0.06, 0.08))
    p_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    shift_local = np.array(
        [baseline * math.cos(p_ang), baseline * math.sin(p_ang), 0.0]
    )
    w1_pos = w0_pos + ee_rot @ shift_local
    w1_rot_cv = _look_at_cv(w1_pos, w_look, w_up, roll_rad=0.0)

    cameras = [
        {
            "name": "ext",
            "pos": ext_pos,
            "rot_cv": ext_rot_cv,
            "xyaxes": _cv_to_mujoco_xyaxes(ext_rot_cv),
            "fovy": float(rng.uniform(40.0, 66.0)),
        },
        {
            "name": "wrist_0",
            "pos": w0_pos,
            "rot_cv": w0_rot_cv,
            "xyaxes": _cv_to_mujoco_xyaxes(w0_rot_cv),
            "fovy": float(rng.uniform(52.0, 72.0)),
        },
        {
            "name": "wrist_1",
            "pos": w1_pos,
            "rot_cv": w1_rot_cv,
            "xyaxes": _cv_to_mujoco_xyaxes(w1_rot_cv),
            "fovy": float(rng.uniform(52.0, 72.0)),
        },
    ]
    return ee_pos, ee_rot, cameras


def render_scene_sample(
    seed: int,
    *,
    grid: VoxelGrid,
    hw: tuple[int, int] = (180, 320),
    table_z_override: float | None = None,
    ee_z_override: float | None = None,
    obj_specs_override: list[dict[str, Any]] | None = None,
    jitter_deg: float = 2.0,
    jitter_cm: float = 2.0,
) -> dict[str, Any]:
    """Render one randomized 3-view scene and compute visible-only EE-local voxel labels."""
    import mujoco

    h, w = int(hw[0]), int(hw[1])
    rng = np.random.default_rng(int(seed))
    table_z = (
        float(table_z_override)
        if table_z_override is not None
        else float(rng.uniform(-0.12, 0.18))
    )
    obj_specs = (
        obj_specs_override
        if obj_specs_override is not None
        else _sample_object_specs(rng)
    )
    t_obj = obj_specs[0]
    target_world = np.array(
        [float(t_obj["x"]), float(t_obj["y"]), table_z + 0.5 * float(t_obj["height"])],
        dtype=np.float64,
    )
    ee_pos, ee_rot, cameras = _sample_ee_and_cameras(
        target_world, rng, ee_z_override=ee_z_override
    )
    xml = _build_scene_xml(table_z, obj_specs, cameras, rng)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    rgbs = np.zeros((len(cameras), h, w, 3), dtype=np.uint8)
    depths = np.zeros((len(cameras), h, w), dtype=np.float32)
    intrinsics = np.zeros((len(cameras), 4), dtype=np.float32)
    ee2cam = np.zeros((len(cameras), 4, 4), dtype=np.float32)

    renderer = mujoco.Renderer(model, height=h, width=w)
    try:
        for vi, cam in enumerate(cameras):
            cname = cam["name"]
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cname)
            rgbs[vi] = renderer.render()

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cname)
            depths[vi] = renderer.render().astype(np.float32)

            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            fovy_rad = math.radians(float(model.cam_fovy[cid]))
            fy = 0.5 * h / math.tan(0.5 * fovy_rad)
            intrinsics[vi] = np.array([fy, fy, 0.5 * w, 0.5 * h], dtype=np.float32)

            cam_pos = data.cam_xpos[cid].astype(np.float64)
            cam_rot_cv = data.cam_xmat[cid].reshape(3, 3).astype(np.float64) @ np.diag(
                [1.0, -1.0, -1.0]
            )
            t_ec = np.eye(4, dtype=np.float64)
            t_ec[:3, :3] = cam_rot_cv.T @ ee_rot
            t_ec[:3, 3] = cam_rot_cv.T @ (ee_pos - cam_pos)
            ee2cam[vi] = t_ec.astype(np.float32)
    finally:
        renderer.close()

    labels = build_zbuffer_voxel_labels(depths, intrinsics, ee2cam, grid)
    ee2cam_jit = apply_extrinsic_jitter(
        ee2cam, rng, max_rot_deg=jitter_deg, max_trans_cm=jitter_cm
    )
    return {
        "rgb": rgbs,
        "intrinsics": intrinsics,
        "ee2cam": ee2cam,
        "ee2cam_jittered": ee2cam_jit,
        "table_z_m": np.float32(table_z),
        "ee_pos_world": ee_pos.astype(np.float32),
        "target_kind": str(t_obj["kind"]),
        **labels,
    }


def _worker_generate(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", str(task["mujoco_gl"]))
    grid = VoxelGrid(
        origin=tuple(task["grid_origin"]),
        voxel_size=float(task["voxel_size"]),
        dims=tuple(task["grid_dims"]),
    )
    hw = (int(task["hw"][0]), int(task["hw"][1]))
    out_path = Path(task["out_path"])
    base_seed = int(task["seed"])

    for attempt in range(8):
        sample = render_scene_sample(
            base_seed + attempt * 1000003,
            grid=grid,
            hw=hw,
            table_z_override=task.get("table_z_override"),
            ee_z_override=task.get("ee_z_override"),
            obj_specs_override=task.get("obj_specs_override"),
            jitter_deg=float(task["jitter_deg"]),
            jitter_cm=float(task["jitter_cm"]),
        )
        n_surf = int(sample["surface_flat_idx"].shape[0])
        if n_surf >= int(task["min_surface_voxels"]) or attempt == 7:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_path,
                rgb=sample["rgb"],
                intrinsics=sample["intrinsics"],
                ee2cam=sample["ee2cam"],
                ee2cam_jittered=sample["ee2cam_jittered"],
                occ_gt=sample["occ_gt"],
                surface_flat_idx=sample["surface_flat_idx"],
                surface_subcell=sample["surface_subcell"],
                surface_normal=sample["surface_normal"],
                table_z_m=sample["table_z_m"],
            )
            return {
                "file": str(out_path.relative_to(Path(task["out_dir"]))),
                "split": str(task["split"]),
                "pair_id": task.get("pair_id"),
                "dz_cm": task.get("dz_cm"),
                "n_surface": n_surf,
                "target_kind": sample["target_kind"],
                "table_z_m": round(float(sample["table_z_m"]), 4),
            }
    raise RuntimeError("Unreachable")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for multi-process 3D geometry data collection."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--num-train", type=int, default=4000)
    ap.add_argument("--num-val", type=int, default=200)
    ap.add_argument("--num-shift15-pairs", type=int, default=32)
    ap.add_argument("--grid-preset", choices=["fine", "coarse"], default="fine")
    ap.add_argument("--hw", type=int, nargs=2, default=[180, 320])
    ap.add_argument("--jitter-deg", type=float, default=2.0)
    ap.add_argument("--jitter-cm", type=float, default=2.0)
    ap.add_argument("--min-surface-voxels", type=int, default=120)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--mujoco-gl", type=str, default="osmesa")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run multi-process procedural z-buffer dataset collection."""
    args = parse_args(argv)
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = (
        VoxelGrid.fine_grasp()
        if args.grid_preset == "fine"
        else VoxelGrid.coarse_reach()
    )

    common = {
        "out_dir": str(out_dir),
        "grid_origin": list(grid.origin),
        "voxel_size": grid.voxel_size,
        "grid_dims": list(grid.dims),
        "hw": [int(args.hw[0]), int(args.hw[1])],
        "jitter_deg": float(args.jitter_deg),
        "jitter_cm": float(args.jitter_cm),
        "min_surface_voxels": int(args.min_surface_voxels),
        "mujoco_gl": str(args.mujoco_gl),
    }

    tasks: list[dict[str, Any]] = []
    for i in range(args.num_train):
        tasks.append(
            {
                **common,
                "split": "train",
                "seed": args.seed * 100000 + i,
                "out_path": str(out_dir / "samples" / f"train_{i:06d}.npz"),
            }
        )
    for i in range(args.num_val):
        tasks.append(
            {
                **common,
                "split": "val",
                "seed": (args.seed + 1) * 100000 + i,
                "out_path": str(out_dir / "samples" / f"val_{i:06d}.npz"),
            }
        )
    # Matched +15 cm height-shift validation pairs: identical layout shifted by +15 cm
    # while holding EE world height fixed at 0.29 m so both dz0 and dz15 stay in the EE grid.
    pair_rng = np.random.default_rng(args.seed + 9999)
    for pi in range(args.num_shift15_pairs):
        specs = _sample_object_specs(pair_rng)
        pair_seed = (args.seed + 2) * 100000 + pi
        for tag, tz, dz_cm in (("dz0", -0.02, 0.0), ("dz15", 0.13, 15.0)):
            tasks.append(
                {
                    **common,
                    "split": "shift15",
                    "pair_id": f"pair_{pi:04d}",
                    "dz_cm": dz_cm,
                    "seed": pair_seed,
                    "table_z_override": tz,
                    "ee_z_override": 0.29,
                    "obj_specs_override": specs,
                    "out_path": str(
                        out_dir / "samples" / f"shift15_{pi:04d}_{tag}.npz"
                    ),
                }
            )

    t0 = time.monotonic()
    n_workers = max(1, int(args.num_workers))
    if n_workers == 1:
        records = [_worker_generate(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            records = list(pool.imap_unordered(_worker_generate, tasks, chunksize=4))

    records.sort(key=lambda r: r["file"])
    shift_pairs: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec["split"] == "shift15" and rec["pair_id"] is not None:
            key = "dz0" if rec["dz_cm"] == 0.0 else "dz15"
            shift_pairs.setdefault(rec["pair_id"], {})[key] = rec["file"]

    manifest = {
        "schema_version": 1,
        "grid_origin": list(grid.origin),
        "voxel_size": grid.voxel_size,
        "grid_dims": list(grid.dims),
        "orig_hw": [int(args.hw[0]), int(args.hw[1])],
        "num_views": 3,
        "train": [r for r in records if r["split"] == "train"],
        "val": [r for r in records if r["split"] == "val"],
        "shift15_pairs": [
            {"pair_id": k, **v}
            for k, v in sorted(shift_pairs.items())
            if "dz0" in v and "dz15" in v
        ],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    elapsed = time.monotonic() - t0
    print(
        f"[collect] wrote {len(manifest['train'])} train, {len(manifest['val'])} val, "
        f"{len(manifest['shift15_pairs'])} shift15 pairs -> {out_dir} in {elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
