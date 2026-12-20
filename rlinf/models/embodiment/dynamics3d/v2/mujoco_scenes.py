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

"""Modular MuJoCo V2 physical scene builder with D13 meshes, 6-DoF gripper, and V=3 cams."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .raw_schema import (
    ART_HINGE_DOOR,
    ART_HINGE_LID,
    ART_SLIDE_DRAWER,
    ART_TRANSVERSE_SLIDE,
    ARTICULATED_SUBTYPES,
    EE_MODE_HAND_PROXY,
    EE_MODE_PARALLEL_JAW,
    EE_MODE_POKER,
    EE_MODES,
    FINGER_HALF_X,
    FINGER_THICK_Y,
    HAND_PALM_HALF_Y,
    IMG_H,
    IMG_W,
    INTERACTION_ARTICULATED,
    INTERACTION_GRASP_LIFT_SLIP,
    INTERACTION_PASSIVE_FREE,
    INTERACTION_PUSH_TOPPLE,
    INTERACTION_STACK_JAM,
    PALM_HALF_X,
    PALM_HALF_Y,
    POKER_RADIUS,
    SEG_AGENT,
    SEG_OBJ_START,
    SEG_STATIC,
    SIM_TIMESTEP_S,
)

_GL_TO_CV: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_PRIMITIVE_BOX_DIMS: dict[
    str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
] = {
    "slender_rod": ((0.068, 0.092), (0.012, 0.015), (0.012, 0.016)),
    "thin_slab": ((0.044, 0.060), (0.036, 0.048), (0.009, 0.012)),
    "grasp_block": ((0.020, 0.025), (0.020, 0.025), (0.022, 0.032)),
    "large_box": ((0.072, 0.128), (0.036, 0.092), (0.032, 0.082)),
    "large_grasp_box": ((0.072, 0.125), (0.018, 0.028), (0.024, 0.046)),
}

_STANDARD_PRIMITIVES: tuple[str, ...] = (
    "tall_bottle",
    "slender_rod",
    "thin_slab",
    "l_block",
    "sphere",
    "rolling_cylinder",
    "hollow_box",
)
_LARGE_PRIMITIVES: tuple[str, ...] = (
    "large_box",
    "large_cylinder",
    "large_hollow_box",
    "large_sphere",
)


@dataclass(frozen=True)
class ParsedAsset:
    """Parsed collision geometry and local bounding box of an external object XML."""

    kind: str  # "file_mesh", "vertex_mesh", or "box"
    geoms: tuple[dict[str, str], ...]
    bbox_min: np.ndarray
    bbox_max: np.ndarray


@dataclass(frozen=True)
class GripperConfig:
    """Randomized 6-DoF gripper morphology and PD actuator parameters."""

    enabled: bool
    ee_mode: str  # "parallel_jaw", "poker", or "hand_proxy"
    finger_len: float
    palm_half_z: float
    max_open: float
    kp_xyz: tuple[float, float, float]
    forcerange: float
    solref_timeconst: float
    solref_dampratio: float = 1.0
    finger_forcerange: float = 45.0
    finger_friction: float = 1.5
    arm_occlusion: bool = False
    wrist_fovy: float = 58.0
    wrist_pos: tuple[float, float, float] = (-0.055, 0.0, 0.149)
    wrist_lookat: tuple[float, float, float] = (0.0, 0.0, -0.01)
    wrist_roll_rad: float = 0.0

    @property
    def poker_mode(self) -> bool:
        return self.ee_mode == EE_MODE_POKER


@dataclass(frozen=True)
class ArticulatedAnchor:
    """Geometric anchor describing an articulated joint and its handle in world frame."""

    subtype: str
    joint_name: str
    handle_pos: np.ndarray
    pull_dir: np.ndarray
    hinge_pos: np.ndarray | None
    hinge_axis: np.ndarray | None
    azimuth_rad: float
    top_handle: bool
    max_travel: float


@dataclass(frozen=True)
class BodyAssetRecord:
    """Exact asset provenance for a tracked dynamic body or articulated moving link."""

    body_name: str
    obj_id: int
    source_kind: str  # "d13_xml", "primitive", "compound", or "articulated"
    xml_path: str | None = None
    abs_scale: bool = False
    scale_mult: float = 1.0
    prim_geoms: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class SceneLayout:
    """Structured metadata for a built MuJoCo V2 scene."""

    interaction_type: int
    submode: str
    hidden_locked: bool
    primary_body: str
    secondary_body: str | None
    obj_bodies: tuple[str, ...]
    obj_geoms: tuple[str, ...]
    ee_geoms: tuple[str, ...]
    static_geoms: tuple[str, ...]
    camera_names: tuple[str, str, str]
    gripper: GripperConfig
    articulated: ArticulatedAnchor | None
    wall_dir: np.ndarray | None
    mass_scale: float
    friction_scale: float
    passive_drop: bool
    body_assets: tuple[BodyAssetRecord, ...] = ()
    table_z: float = 0.0
    table_friction: float = 0.75
    solref_obj_timeconst: float = 0.010
    solref_dampratio: float = 1.0


def _parse_scale3(raw: str) -> np.ndarray:
    sc = np.abs(np.fromstring(raw, sep=" ", dtype=np.float64))
    if sc.size == 1:
        return np.full(3, float(sc[0]), dtype=np.float64)
    if sc.size != 3:
        raise ValueError(f"Expected 1 or 3 scale components, got {raw!r}")
    return sc


def _rotated_aabb(
    bmin: np.ndarray, bmax: np.ndarray, tilt_rad: float, yaw_rad: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return world-aligned rotated AABB ``(rmin, rmax)`` under MuJoCo ``euler=(tilt, 0, yaw)``."""
    ca, sa = math.cos(tilt_rad), math.sin(tilt_rad)
    cz, sz = math.cos(yaw_rad), math.sin(yaw_rad)
    # Default MuJoCo eulerseq="xyz" with ry=0 gives R = Rx(tilt) @ Rz(yaw).
    rot = np.array(
        [
            [cz, -sz, 0.0],
            [ca * sz, ca * cz, -sa],
            [sa * sz, sa * cz, ca],
        ],
        dtype=np.float64,
    )
    corners = np.array(
        [
            [x, y, z]
            for x in (float(bmin[0]), float(bmax[0]))
            for y in (float(bmin[1]), float(bmax[1]))
            for z in (float(bmin[2]), float(bmax[2]))
        ],
        dtype=np.float64,
    )
    rc = corners @ rot.T
    return rc.min(axis=0), rc.max(axis=0)


def _obj_vertices_bbox(
    obj_path: Path, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    arr = np.asarray(verts, dtype=np.float64) * scale[None, :]
    return arr.min(axis=0), arr.max(axis=0)


@lru_cache(maxsize=512)
def parse_d13_asset(xml_path: str) -> ParsedAsset:
    """Parse a D13 object XML (daily collider OBJs, inline vertex mesh, or box) without RGB."""
    path = Path(xml_path).resolve()
    root = ET.parse(path).getroot()
    base_dir = path.parent
    meshes = {m.attrib["name"]: m.attrib for m in root.findall(".//asset/mesh")}

    file_entries: list[dict[str, str]] = []
    mins, maxs = [], []
    for g in root.findall(".//worldbody//geom"):
        if g.attrib.get("class") == "__VISUAL_MJT__":
            continue
        gtype = g.attrib.get("type", "sphere")
        if gtype == "mesh" and g.attrib.get("mesh") in meshes:
            ma = meshes[g.attrib["mesh"]]
            if "file" in ma:
                # Positive scale prevents inverted winding in MuJoCo mesh-box GJK contacts.
                sc = _parse_scale3(ma.get("scale", "1 1 1"))
                fpath = (base_dir / ma["file"]).resolve()
                bmin, bmax = _obj_vertices_bbox(fpath, sc)
                mins.append(bmin)
                maxs.append(bmax)
                file_entries.append(
                    {
                        "file": str(fpath),
                        "scale": f"{sc[0]:.6g} {sc[1]:.6g} {sc[2]:.6g}",
                        "content_type": ma.get("content_type", "model/obj"),
                    }
                )
            elif "vertex" in ma:
                sc = _parse_scale3(ma.get("scale", "1 1 1"))
                v = (
                    np.fromstring(ma["vertex"], sep=" ", dtype=np.float64).reshape(
                        -1, 3
                    )
                    * sc[None, :]
                )
                return ParsedAsset(
                    kind="vertex_mesh",
                    geoms=(
                        {
                            "vertex": ma["vertex"],
                            "face": ma.get("face", ""),
                            "scale": f"{sc[0]:.6g} {sc[1]:.6g} {sc[2]:.6g}",
                        },
                    ),
                    bbox_min=v.min(axis=0),
                    bbox_max=v.max(axis=0),
                )
        elif gtype == "box" and "size" in g.attrib:
            sz = np.fromstring(g.attrib["size"], sep=" ", dtype=np.float64)
            return ParsedAsset("box", ({"size": g.attrib["size"]},), -sz, sz)

    if not file_entries:
        raise ValueError(f"No collision geometry found in D13 object XML: {path}")
    return ParsedAsset(
        "file_mesh",
        tuple(file_entries),
        np.min(np.stack(mins, axis=0), axis=0),
        np.max(np.stack(maxs, axis=0), axis=0),
    )


def _embed_d13_asset_full(
    xml_path: str | Path,
    body_name: str,
    pos_xy: tuple[float, float],
    yaw_rad: float,
    *,
    mass: float,
    friction: str,
    solref: float,
    solref_dampratio: float = 1.0,
    table_z: float = 0.0,
    z_offset: float = 0.0002,
    tilt_rad: float = 0.0,
    max_width: float | None = None,
    target_max_extent: float | None = None,
    ref_y_sep: tuple[float, float, float, float] | None = None,
) -> tuple[str, str, list[str], np.ndarray, np.ndarray, float]:
    """Build zero-RGB D13 XML plus rotated local AABB ``(rmin, rmax)`` and ``scale_mult``."""
    asset = parse_d13_asset(str(Path(xml_path).resolve()))
    ext = asset.bbox_max - asset.bbox_min
    s_mult = 1.0
    if target_max_extent is not None:
        max_dim = max(float(np.max(ext)), 1e-4)
        s_mult = float(target_max_extent) / max_dim
    if max_width is not None:
        # Use median dimension so object remains graspable even if it tips flat during settle.
        grasp_ref = float(np.sort(ext * s_mult)[1])
        if grasp_ref > max_width:
            s_mult *= max_width / grasp_ref
    bmin, bmax = asset.bbox_min * s_mult, asset.bbox_max * s_mult
    rmin, rmax = _rotated_aabb(bmin, bmax, tilt_rad, yaw_rad)
    px, py = float(pos_xy[0]), float(pos_xy[1])
    if ref_y_sep is not None:
        cy_ref, ref_edge, sgn_y, gap_y = ref_y_sep
        if sgn_y >= 0.0:
            py = cy_ref + ref_edge - float(rmin[1]) + gap_y
        else:
            py = cy_ref + ref_edge - float(rmax[1]) - gap_y
    pz, sr = table_z - float(rmin[2]) + z_offset, f"{solref:.4f} {solref_dampratio:.3f}"
    assets_xml, geoms_xml, gnames = [], [], []
    per_m = max(mass / max(len(asset.geoms), 1), 0.01)

    for i, entry in enumerate(asset.geoms):
        gn, mn = f"{body_name}_g{i}", f"{body_name}_m{i}"
        gnames.append(gn)
        common = (
            f'group="0" contype="1" conaffinity="1" condim="6" priority="1" '
            f'mass="{per_m:.4f}" friction="{friction}" solref="{sr}"'
        )
        if asset.kind == "file_mesh":
            sc = _parse_scale3(entry["scale"]) * s_mult
            assets_xml.append(
                f'<mesh name="{mn}" content_type="{entry["content_type"]}" '
                f'file="{entry["file"]}" scale="{sc[0]:.6g} {sc[1]:.6g} {sc[2]:.6g}"/>'
            )
            geoms_xml.append(f'<geom name="{gn}" type="mesh" mesh="{mn}" {common}/>')
        elif asset.kind == "vertex_mesh":
            sc = _parse_scale3(entry.get("scale", "1 1 1")) * s_mult
            f_attr = f' face="{entry["face"]}"' if entry["face"] else ""
            assets_xml.append(
                f'<mesh name="{mn}" vertex="{entry["vertex"]}"{f_attr} '
                f'scale="{sc[0]:.6g} {sc[1]:.6g} {sc[2]:.6g}"/>'
            )
            geoms_xml.append(f'<geom name="{gn}" type="mesh" mesh="{mn}" {common}/>')
        elif asset.kind == "box":
            sz = np.fromstring(entry["size"], sep=" ", dtype=np.float64) * s_mult
            geoms_xml.append(
                f'<geom name="{gn}" type="box" size="{sz[0]:.4f} {sz[1]:.4f} {sz[2]:.4f}" {common}/>'
            )
        else:
            raise ValueError(f"Unknown ParsedAsset kind: {asset.kind!r}")

    body_xml = (
        f'<body name="{body_name}" pos="{px:.4f} {py:.4f} {pz:.5f}" '
        f'euler="{tilt_rad:.4f} 0 {yaw_rad:.4f}"><freejoint name="{body_name}_fj"/>'
        f"{''.join(geoms_xml)}</body>"
    )
    return "".join(assets_xml), body_xml, gnames, rmin, rmax, s_mult


def embed_d13_asset(
    xml_path: str | Path,
    body_name: str,
    pos_xy: tuple[float, float],
    yaw_rad: float,
    *,
    mass: float,
    friction: str,
    solref: float,
    z_offset: float = 0.0002,
    tilt_rad: float = 0.0,
    max_width: float | None = None,
) -> tuple[str, str, list[str], np.ndarray]:
    """Embed a D13 asset cleanly with zero textures, absolute paths, and a freejoint."""
    ax, bx, gnames, rmin, rmax, _ = _embed_d13_asset_full(
        xml_path,
        body_name,
        pos_xy,
        yaw_rad,
        mass=mass,
        friction=friction,
        solref=solref,
        z_offset=z_offset,
        tilt_rad=tilt_rad,
        max_width=max_width,
    )
    return ax, bx, gnames, (rmax - rmin)


def _hollow_box_geoms(
    bname: str,
    hx: float,
    hy: float,
    hz: float,
    wt: float,
    mass: float,
    friction: str,
    sr: str,
) -> tuple[str, list[str], tuple[dict[str, Any], ...]]:
    """Build 5 non-overlapping axis-aligned box geoms forming an open-top cup/container."""
    wh = round(0.5 * wt, 4)
    wall_hz = round(hz - wh, 4)
    wall_z = round(wh, 4)
    inner_hx = round(max(hx - wt, 0.004), 4)
    specs = (
        (f"{bname}_g0", (0.0, 0.0, round(-hz + wh, 4)), (hx, hy, wh), 0.28),
        (f"{bname}_g1", (round(hx - wh, 4), 0.0, wall_z), (wh, hy, wall_hz), 0.18),
        (f"{bname}_g2", (round(-(hx - wh), 4), 0.0, wall_z), (wh, hy, wall_hz), 0.18),
        (
            f"{bname}_g3",
            (0.0, round(hy - wh, 4), wall_z),
            (inner_hx, wh, wall_hz),
            0.18,
        ),
        (
            f"{bname}_g4",
            (0.0, round(-(hy - wh), 4), wall_z),
            (inner_hx, wh, wall_hz),
            0.18,
        ),
    )
    parts: list[str] = []
    gnames: list[str] = []
    pgeoms: list[dict[str, Any]] = []
    for gn, pos, sz, mf in specs:
        gnames.append(gn)
        parts.append(
            f'<geom name="{gn}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'size="{sz[0]:.4f} {sz[1]:.4f} {sz[2]:.4f}" condim="6" priority="1" '
            f'mass="{max(mass * mf, 0.008):.4f}" friction="{friction}" solref="{sr}"/>'
        )
        pgeoms.append({"name": gn, "type": "box", "pos": pos, "size": sz})
    return "".join(parts), gnames, tuple(pgeoms)


def _build_primitive_body(
    kind: str,
    bname: str,
    xy: tuple[float, float],
    yaw_rad: float,
    rng: np.random.Generator,
    *,
    mass: float,
    friction: str,
    solref: float,
    solref_dampratio: float = 1.0,
    table_z: float = 0.0,
    z_offset: float = 0.0002,
    tilt_rad: float = 0.0,
    ref_y_sep: tuple[float, float, float, float] | None = None,
) -> tuple[str, list[str], np.ndarray, np.ndarray, str, tuple[dict[str, Any], ...]]:
    sr = f"{solref:.4f} {solref_dampratio:.3f}"
    eff_tilt = tilt_rad
    if kind in (
        "tall_bottle",
        "rolling_cylinder",
        "large_cylinder",
        "large_grasp_bottle",
    ):
        if kind == "tall_bottle":
            r = round(float(rng.uniform(0.017, 0.023)), 4)
            hz = round(float(rng.uniform(0.056, 0.080)), 4)
        elif kind == "rolling_cylinder":
            r = round(float(rng.uniform(0.018, 0.032)), 4)
            hz = round(float(rng.uniform(0.036, 0.068)), 4)
            eff_tilt = tilt_rad + 0.5 * math.pi
        elif kind == "large_grasp_bottle":
            r = round(float(rng.uniform(0.018, 0.026)), 4)
            hz = round(float(rng.uniform(0.075, 0.125)), 4)
        else:  # large_cylinder
            r = round(float(rng.uniform(0.028, 0.058)), 4)
            hz = round(float(rng.uniform(0.072, 0.128)), 4)
        gs = (
            f'<geom name="{bname}_g0" type="cylinder" size="{r:.4f} {hz:.4f}" '
            f'condim="6" priority="1" mass="{mass:.4f}" friction="{friction}" solref="{sr}"/>'
        )
        gnames = [f"{bname}_g0"]
        bmin, bmax = np.array([-r, -r, -hz]), np.array([r, r, hz])
        src_kind = "primitive"
        prim_geoms: tuple[dict[str, Any], ...] = (
            {
                "name": f"{bname}_g0",
                "type": "cylinder",
                "pos": (0.0, 0.0, 0.0),
                "size": (r, hz),
            },
        )
    elif kind in ("sphere", "large_sphere"):
        r = round(
            float(
                rng.uniform(0.072, 0.112)
                if kind == "large_sphere"
                else rng.uniform(0.018, 0.036)
            ),
            4,
        )
        gs = (
            f'<geom name="{bname}_g0" type="sphere" size="{r:.4f}" '
            f'condim="6" priority="1" mass="{mass:.4f}" friction="{friction}" solref="{sr}"/>'
        )
        gnames = [f"{bname}_g0"]
        bmin, bmax = np.array([-r, -r, -r]), np.array([r, r, r])
        src_kind = "primitive"
        prim_geoms = (
            {
                "name": f"{bname}_g0",
                "type": "sphere",
                "pos": (0.0, 0.0, 0.0),
                "size": (r,),
            },
        )
    elif kind in ("hollow_box", "large_hollow_box"):
        if kind == "large_hollow_box":
            hx = round(float(rng.uniform(0.072, 0.124)), 4)
            hy = round(float(rng.uniform(0.050, 0.094)), 4)
            hz = round(float(rng.uniform(0.036, 0.080)), 4)
            wt = round(float(rng.uniform(0.007, 0.010)), 4)
        else:
            hx = round(float(rng.uniform(0.028, 0.048)), 4)
            hy = round(float(rng.uniform(0.028, 0.048)), 4)
            hz = round(float(rng.uniform(0.026, 0.054)), 4)
            wt = round(float(rng.uniform(0.006, 0.009)), 4)
        gs, gnames, prim_geoms = _hollow_box_geoms(
            bname, hx, hy, hz, wt, mass, friction, sr
        )
        bmin, bmax = np.array([-hx, -hy, -hz]), np.array([hx, hy, hz])
        src_kind = "compound"
    elif kind == "l_block":
        hz = round(float(rng.uniform(0.020, 0.026)), 4)
        gs = (
            f'<geom name="{bname}_g0" type="box" pos="-0.012 0 0" size="0.026 0.014 {hz:.4f}" '
            f'condim="6" priority="1" mass="{mass * 0.6:.4f}" friction="{friction}" solref="{sr}"/>'
            f'<geom name="{bname}_g1" type="box" pos="0.028 0.014 0" size="0.014 0.028 {hz:.4f}" '
            f'condim="6" priority="1" mass="{mass * 0.4:.4f}" friction="{friction}" solref="{sr}"/>'
        )
        gnames = [f"{bname}_g0", f"{bname}_g1"]
        bmin, bmax = np.array([-0.038, -0.014, -hz]), np.array([0.042, 0.042, hz])
        src_kind = "compound"
        prim_geoms = (
            {
                "name": f"{bname}_g0",
                "type": "box",
                "pos": (-0.012, 0.0, 0.0),
                "size": (0.026, 0.014, hz),
            },
            {
                "name": f"{bname}_g1",
                "type": "box",
                "pos": (0.028, 0.014, 0.0),
                "size": (0.014, 0.028, hz),
            },
        )
    elif kind in _PRIMITIVE_BOX_DIMS:
        hx, hy, hz = (
            round(float(rng.uniform(*a)), 4) for a in _PRIMITIVE_BOX_DIMS[kind]
        )
        gs = (
            f'<geom name="{bname}_g0" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'condim="6" priority="1" mass="{mass:.4f}" friction="{friction}" solref="{sr}"/>'
        )
        gnames = [f"{bname}_g0"]
        bmin, bmax = np.array([-hx, -hy, -hz]), np.array([hx, hy, hz])
        src_kind = "primitive"
        prim_geoms = (
            {
                "name": f"{bname}_g0",
                "type": "box",
                "pos": (0.0, 0.0, 0.0),
                "size": (hx, hy, hz),
            },
        )
    else:
        raise ValueError(f"Unknown primitive kind: {kind!r}")

    rmin, rmax = _rotated_aabb(bmin, bmax, eff_tilt, yaw_rad)
    px, py = float(xy[0]), float(xy[1])
    if ref_y_sep is not None:
        cy_ref, ref_edge, sgn_y, gap_y = ref_y_sep
        if sgn_y >= 0.0:
            py = cy_ref + ref_edge - float(rmin[1]) + gap_y
        else:
            py = cy_ref + ref_edge - float(rmax[1]) - gap_y
    pz = table_z - float(rmin[2]) + z_offset
    xml = (
        f'<body name="{bname}" pos="{px:.4f} {py:.4f} {pz:.5f}" '
        f'euler="{eff_tilt:.4f} 0 {yaw_rad:.4f}"><freejoint name="{bname}_fj"/>{gs}</body>'
    )
    return xml, gnames, rmin, rmax, src_kind, prim_geoms


def _cabinet_shell(
    hx: float,
    hy: float,
    hz: float,
    wt: float,
    fr: str,
    sr: str,
    *,
    include_top: bool = True,
) -> tuple[str, list[str]]:
    w = [
        f'<geom name="cab_back" type="box" pos="{hx - wt / 2:.4f} 0 0" size="{wt / 2:.4f} {hy:.4f} {hz:.4f}" friction="{fr}" solref="{sr}"/>',
        f'<geom name="cab_l" type="box" pos="0 {hy - wt / 2:.4f} 0" size="{hx:.4f} {wt / 2:.4f} {hz:.4f}" friction="{fr}" solref="{sr}"/>',
        f'<geom name="cab_r" type="box" pos="0 {-(hy - wt / 2):.4f} 0" size="{hx:.4f} {wt / 2:.4f} {hz:.4f}" friction="{fr}" solref="{sr}"/>',
        f'<geom name="cab_bot" type="box" pos="0 0 {-(hz - wt / 2):.4f}" size="{hx:.4f} {hy:.4f} {wt / 2:.4f}" friction="{fr}" solref="{sr}"/>',
    ]
    names = ["cab_back", "cab_l", "cab_r", "cab_bot"]
    if include_top:
        w.append(
            f'<geom name="cab_top" type="box" pos="0 0 {hz - wt / 2:.4f}" size="{hx:.4f} {hy:.4f} {wt / 2:.4f}" friction="{fr}" solref="{sr}"/>'
        )
        names.append("cab_top")
    return "".join(w), names


def _build_articulated(
    subtype: str,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    locked: bool,
    m_sc: float,
    fr: str,
    solref: float,
    solref_dampratio: float = 1.0,
    table_z: float = 0.0,
) -> tuple[
    str,
    list[str],
    list[str],
    list[str],
    ArticulatedAnchor,
    tuple[dict[str, Any], ...],
]:
    az_rad = math.radians(float(rng.uniform(-120.0, 120.0)))
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    sr, h_tot, wt = (
        f"{solref:.4f} {solref_dampratio:.3f}",
        float(rng.uniform(0.09, 0.32)),
        0.010,
    )

    if subtype == ART_SLIDE_DRAWER:
        clr = 0.007  # >= 6 mm clearance to back and side walls
        hx, hy, hz = (
            float(rng.uniform(0.075, 0.105)),
            float(rng.uniform(0.068, 0.102)),
            0.5 * h_tot,
        )
        two_tier = (h_tot >= 0.17) and bool(rng.random() < 0.5)
        top_hdl = (not two_tier) and (h_tot <= 0.15) and bool(rng.random() < 0.35)
        max_s = min(0.135, 1.35 * hx)
        j_rng = "-0.0002 0.0002" if locked else f"0.0 {max_s:.4f}"
        stiff, damp, floss = ("60000", "400", "0") if locked else ("0", "2.5", "0.25")
        walls, static = _cabinet_shell(hx, hy, hz, wt, fr, sr, include_top=not top_hdl)
        if two_tier:
            lhz = 0.5 * ((hz - wt) - 0.004)
            walls += f'<geom name="cab_lower" type="box" pos="-0.001 0 {-(hz - wt) + lhz:.4f}" size="{hx - wt - 0.002:.4f} {hy - wt - 0.002:.4f} {lhz:.4f}" friction="{fr}" solref="{sr}"/>'
            static.append("cab_lower")
        z_lo = (-0.004 + clr) if two_tier else (-(hz - wt) + clr)
        z_hi = (hz - clr) if top_hdl else (hz - wt - clr)
        x_front, x_back = -hx + 0.002, hx - wt - clr
        dhx, dcx = (
            round(0.5 * (x_back - x_front), 4),
            round(0.5 * (x_back + x_front), 4),
        )
        dhy, dhz, dcz = (
            round(hy - wt - clr, 4),
            round(0.5 * (z_hi - z_lo), 4),
            round(0.5 * (z_hi + z_lo), 4),
        )
        h_loc = (
            np.array([round(x_front + 0.024, 4), 0.0, round(z_hi + 0.014, 4)])
            if top_hdl
            else np.array([round(x_front - 0.014, 4), 0.0, dcz])
        )
        h_sz = (
            (0.014, 0.015, 0.014)
            if top_hdl
            else (0.014, 0.015, round(min(0.016, 0.75 * dhz), 4))
        )
        xml = (
            f'<body name="cabinet" pos="{cx:.4f} {cy:.4f} {table_z + hz:.4f}" euler="0 0 {az_rad:.5f}">{walls}'
            f'<body name="drawer" pos="0 0 0">'
            f'<joint name="art_jnt" type="slide" axis="-1 0 0" range="{j_rng}" stiffness="{stiff}" damping="{damp}" frictionloss="{floss}"/>'
            f'<geom name="drw_body" type="box" pos="{dcx:.4f} 0 {dcz:.4f}" size="{dhx:.4f} {dhy:.4f} {dhz:.4f}" mass="{0.45 * m_sc:.3f}" friction="{fr}" solref="{sr}"/>'
            f'<geom name="drw_hdl" type="box" pos="{h_loc[0]:.4f} {h_loc[1]:.4f} {h_loc[2]:.4f}" size="{h_sz[0]:.4f} {h_sz[1]:.4f} {h_sz[2]:.4f}" mass="0.06" condim="4" priority="2" friction="1.6 0.005 0.0001" solref="{sr}"/>'
            f"</body></body>"
        )
        anchor = ArticulatedAnchor(
            subtype,
            "art_jnt",
            np.array([cx, cy, table_z + hz]) + rz @ h_loc,
            rz @ np.array([-1.0, 0.0, 0.0]),
            None,
            None,
            az_rad,
            top_hdl,
            max_s,
        )
        prim_geoms: tuple[dict[str, Any], ...] = (
            {
                "name": "drw_body",
                "type": "box",
                "pos": (dcx, 0.0, dcz),
                "size": (dhx, dhy, dhz),
            },
            {
                "name": "drw_hdl",
                "type": "box",
                "pos": (float(h_loc[0]), float(h_loc[1]), float(h_loc[2])),
                "size": h_sz,
            },
        )
        return xml, ["drawer"], ["drw_body", "drw_hdl"], static, anchor, prim_geoms

    if subtype == ART_HINGE_DOOR:
        clr, door_t = 0.006, 0.014
        hx, hy, hz = (
            float(rng.uniform(0.060, 0.085)),
            float(rng.uniform(0.060, 0.088)),
            0.5 * h_tot,
        )
        j_rng = "-0.0003 0.0003" if locked else "0.0 1.65"
        stiff, damp, floss = ("60000", "400", "0") if locked else ("0", "0.8", "0.12")
        walls, static = _cabinet_shell(hx, hy, hz, wt, fr, sr)
        door_w, door_hz = 2.0 * hy - wt - clr, round(hz - clr, 4)
        y_d, x_d = round(-(clr + 0.5 * door_w), 4), round(-(clr + 0.5 * door_t), 4)
        p_sx, p_sy = round(0.5 * door_t, 4), round(0.5 * door_w, 4)
        h_loc = np.array(
            [round(-(clr + door_t + 0.014), 4), round(-(clr + 0.78 * door_w), 4), 0.0]
        )
        h_sz_z = round(min(0.018, 0.65 * door_hz), 4)
        hinge_loc = np.array([-hx, hy - wt / 2.0, 0.0])
        xml = (
            f'<body name="cabinet" pos="{cx:.4f} {cy:.4f} {table_z + hz:.4f}" euler="0 0 {az_rad:.5f}">{walls}'
            f'<body name="door" pos="{hinge_loc[0]:.4f} {hinge_loc[1]:.4f} 0">'
            f'<joint name="art_jnt" type="hinge" pos="0 0 0" axis="0 0 -1" range="{j_rng}" stiffness="{stiff}" damping="{damp}" frictionloss="{floss}"/>'
            f'<geom name="door_panel" type="box" pos="{x_d:.4f} {y_d:.4f} 0" size="{p_sx:.4f} {p_sy:.4f} {door_hz:.4f}" mass="{0.25 * m_sc:.3f}" friction="{fr}" solref="{sr}"/>'
            f'<geom name="door_hdl" type="box" pos="{h_loc[0]:.4f} {h_loc[1]:.4f} 0" size="0.014 0.015 {h_sz_z:.4f}" mass="0.05" condim="4" priority="2" friction="1.6 0.005 0.0001" solref="{sr}"/>'
            f"</body></body>"
        )
        hinge_w = np.array([cx, cy, table_z + hz]) + rz @ hinge_loc
        anchor = ArticulatedAnchor(
            subtype,
            "art_jnt",
            hinge_w + rz @ h_loc,
            rz @ np.array([-1.0, 0.0, 0.0]),
            hinge_w,
            np.array([0.0, 0.0, -1.0]),
            az_rad,
            False,
            1.65,
        )
        prim_geoms = (
            {
                "name": "door_panel",
                "type": "box",
                "pos": (x_d, y_d, 0.0),
                "size": (p_sx, p_sy, door_hz),
            },
            {
                "name": "door_hdl",
                "type": "box",
                "pos": (float(h_loc[0]), float(h_loc[1]), 0.0),
                "size": (0.014, 0.015, h_sz_z),
            },
        )
        return xml, ["door"], ["door_panel", "door_hdl"], static, anchor, prim_geoms

    if subtype == ART_HINGE_LID:
        clr, lid_t, hdl_h = 0.006, 0.014, 0.028
        base_h = max(0.042, h_tot - lid_t - clr - hdl_h)
        hx, hy = float(rng.uniform(0.062, 0.088)), float(rng.uniform(0.062, 0.092))
        j_rng = "-0.0003 0.0003" if locked else "0.0 1.65"
        stiff, damp, floss = ("60000", "400", "0") if locked else ("0", "0.8", "0.10")
        lid_len = 2.0 * hx - clr
        p_px, p_pz = round(-0.5 * lid_len, 4), round(0.5 * lid_t, 4)
        p_sx, p_sy, p_sz = (
            round(0.5 * lid_len, 4),
            round(hy - 0.002, 4),
            round(0.5 * lid_t, 4),
        )
        hinge_loc = np.array([hx, 0.0, 0.5 * base_h + clr])
        h_loc = np.array(
            [round(-0.80 * lid_len, 4), 0.0, round(lid_t + 0.5 * hdl_h, 4)]
        )
        h_sz_z = round(0.5 * hdl_h, 4)
        xml = (
            f'<body name="cabinet" pos="{cx:.4f} {cy:.4f} {table_z + 0.5 * base_h:.4f}" euler="0 0 {az_rad:.5f}">'
            f'<geom name="lid_base" type="box" size="{hx:.4f} {hy:.4f} {0.5 * base_h:.4f}" friction="{fr}" solref="{sr}"/>'
            f'<body name="lid" pos="{hinge_loc[0]:.4f} 0 {hinge_loc[2]:.4f}">'
            f'<joint name="art_jnt" type="hinge" pos="0 0 0" axis="0 1 0" range="{j_rng}" stiffness="{stiff}" damping="{damp}" frictionloss="{floss}" solreflimit="0.002 1" solimplimit="0.995 0.999 0.0001"/>'
            f'<geom name="lid_panel" type="box" pos="{p_px:.4f} 0 {p_pz:.4f}" size="{p_sx:.4f} {p_sy:.4f} {p_sz:.4f}" mass="{0.20 * m_sc:.3f}" friction="{fr}" solref="{sr}"/>'
            f'<geom name="lid_hdl" type="box" pos="{h_loc[0]:.4f} 0 {h_loc[2]:.4f}" size="0.014 0.015 {h_sz_z:.4f}" mass="0.04" condim="4" priority="2" friction="1.6 0.005 0.0001" solref="{sr}"/>'
            f"</body></body>"
        )
        hinge_w = np.array([cx, cy, table_z + 0.5 * base_h]) + rz @ hinge_loc
        anchor = ArticulatedAnchor(
            subtype,
            "art_jnt",
            hinge_w + rz @ h_loc,
            np.array([0.0, 0.0, 1.0]),
            hinge_w,
            rz @ np.array([0.0, 1.0, 0.0]),
            az_rad,
            True,
            1.65,
        )
        prim_geoms = (
            {
                "name": "lid_panel",
                "type": "box",
                "pos": (p_px, 0.0, p_pz),
                "size": (p_sx, p_sy, p_sz),
            },
            {
                "name": "lid_hdl",
                "type": "box",
                "pos": (float(h_loc[0]), 0.0, float(h_loc[2])),
                "size": (0.014, 0.015, h_sz_z),
            },
        )
        return xml, ["lid"], ["lid_panel", "lid_hdl"], ["lid_base"], anchor, prim_geoms

    if subtype == ART_TRANSVERSE_SLIDE:
        clr, door_t = 0.006, 0.014
        hx, hy, hz = (
            float(rng.uniform(0.052, 0.072)),
            float(rng.uniform(0.090, 0.125)),
            0.5 * h_tot,
        )
        max_s = hy - wt
        j_rng = "-0.0002 0.0002" if locked else f"0.0 {max_s:.4f}"
        stiff, damp, floss = ("60000", "400", "0") if locked else ("0", "2.0", "0.20")
        walls, static = _cabinet_shell(hx, hy, hz, wt, fr, sr)
        dhy, y_d, x_d, door_hz = (
            round(0.5 * (hy - wt), 4),
            round(0.5 * (hy - wt), 4),
            round(-(hx + clr + 0.5 * door_t), 4),
            round(hz - clr, 4),
        )
        p_sx = round(0.5 * door_t, 4)
        h_loc = np.array([round(-(hx + clr + door_t + 0.014), 4), y_d, 0.0])
        h_sz_z = round(min(0.018, 0.65 * door_hz), 4)
        xml = (
            f'<body name="cabinet" pos="{cx:.4f} {cy:.4f} {table_z + hz:.4f}" euler="0 0 {az_rad:.5f}">{walls}'
            f'<body name="tslide" pos="0 0 0">'
            f'<joint name="art_jnt" type="slide" axis="0 -1 0" range="{j_rng}" stiffness="{stiff}" damping="{damp}" frictionloss="{floss}"/>'
            f'<geom name="tslide_panel" type="box" pos="{x_d:.4f} {y_d:.4f} 0" size="{p_sx:.4f} {dhy:.4f} {door_hz:.4f}" mass="{0.28 * m_sc:.3f}" friction="{fr}" solref="{sr}"/>'
            f'<geom name="tslide_hdl" type="box" pos="{h_loc[0]:.4f} {h_loc[1]:.4f} 0" size="0.014 0.015 {h_sz_z:.4f}" mass="0.05" condim="4" priority="2" friction="1.6 0.005 0.0001" solref="{sr}"/>'
            f"</body></body>"
        )
        anchor = ArticulatedAnchor(
            ART_TRANSVERSE_SLIDE,
            "art_jnt",
            np.array([cx, cy, table_z + hz]) + rz @ h_loc,
            rz @ np.array([0.0, -1.0, 0.0]),
            None,
            None,
            az_rad,
            False,
            max_s,
        )
        prim_geoms = (
            {
                "name": "tslide_panel",
                "type": "box",
                "pos": (x_d, y_d, 0.0),
                "size": (p_sx, dhy, door_hz),
            },
            {
                "name": "tslide_hdl",
                "type": "box",
                "pos": (float(h_loc[0]), float(h_loc[1]), 0.0),
                "size": (0.014, 0.015, h_sz_z),
            },
        )
        return (
            xml,
            ["tslide"],
            ["tslide_panel", "tslide_hdl"],
            static,
            anchor,
            prim_geoms,
        )

    raise ValueError(f"Unknown articulated subtype: {subtype!r}")


def _lookat_xyaxes(pos: np.ndarray, target: np.ndarray, roll_rad: float = 0.0) -> str:
    fwd = target - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    up = (
        np.array([0.0, 0.0, 1.0])
        if abs(float(fwd[2])) <= 0.96
        else np.array([1.0, 0.0, 0.0])
    )
    x_cam = np.cross(fwd, up)
    x_cam /= max(float(np.linalg.norm(x_cam)), 1e-8)
    y_cam = np.cross(-fwd, x_cam)
    if roll_rad != 0.0:
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        x_cam, y_cam = cr * x_cam + sr * y_cam, -sr * x_cam + cr * y_cam
    return f"{x_cam[0]:.5f} {x_cam[1]:.5f} {x_cam[2]:.5f} {y_cam[0]:.5f} {y_cam[1]:.5f} {y_cam[2]:.5f}"


def _sample_gripper_config(
    rng: np.random.Generator,
    enabled: bool,
    allow_poker: bool,
    ee_mode_override: str | None = None,
) -> GripperConfig:
    kp_base = float(rng.uniform(150.0, 700.0))
    kp_xyz = (
        (kp_base, kp_base, kp_base)
        if rng.random() < 0.5
        else tuple(float(rng.uniform(150.0, 700.0)) for _ in range(3))
    )
    if ee_mode_override is not None:
        if ee_mode_override not in EE_MODES:
            raise ValueError(f"Unknown ee_mode: {ee_mode_override!r}")
        mode = ee_mode_override
    else:
        u = float(rng.random())
        if u < 0.15:
            mode = EE_MODE_HAND_PROXY
        elif allow_poker and u < 0.27:
            mode = EE_MODE_POKER
        else:
            mode = EE_MODE_PARALLEL_JAW
    fl = float(rng.uniform(0.056, 0.074))
    w_pos = (
        float(rng.uniform(-0.07, 0.02)),
        float(rng.uniform(-0.11, 0.11)),
        float(rng.uniform(fl + 0.06, fl + 0.13)),
    )
    w_look = (
        float(rng.uniform(-0.015, 0.015)),
        float(rng.uniform(-0.015, 0.015)),
        float(rng.uniform(-0.02, 0.01)),
    )
    return GripperConfig(
        enabled=enabled,
        ee_mode=mode,
        finger_len=fl,
        palm_half_z=0.014,
        max_open=float(rng.uniform(0.06, 0.10)),
        kp_xyz=kp_xyz,  # type: ignore[arg-type]
        forcerange=float(rng.uniform(25.0, 80.0)),
        solref_timeconst=float(rng.uniform(0.004, 0.025)),
        solref_dampratio=float(rng.uniform(0.6, 1.2)),
        finger_forcerange=float(rng.uniform(15.0, 75.0)),
        finger_friction=float(rng.uniform(0.6, 2.0)),
        arm_occlusion=bool(enabled and rng.random() < 0.50),
        wrist_fovy=float(rng.uniform(42.0, 66.0)),
        wrist_pos=w_pos,
        wrist_lookat=w_look,
        wrist_roll_rad=math.radians(float(rng.uniform(-8.0, 8.0))),
    )


def _build_gripper_xml(
    cfg: GripperConfig, rng: np.random.Generator | None = None
) -> tuple[str, str, tuple[str, ...]]:
    if not cfg.enabled:
        return "", "", ()
    fl, phz, half_open = cfg.finger_len, cfg.palm_half_z, 0.5 * cfg.max_open
    sr = f"{cfg.solref_timeconst:.4f} {cfg.solref_dampratio:.3f}"
    w_pos = np.asarray(cfg.wrist_pos, dtype=np.float64)
    w_look = np.asarray(cfg.wrist_lookat, dtype=np.float64)
    w_cam = (
        f'<camera name="wrist" pos="{w_pos[0]:.4f} {w_pos[1]:.4f} {w_pos[2]:.4f}" '
        f'xyaxes="{_lookat_xyaxes(w_pos, w_look, cfg.wrist_roll_rad)}" '
        f'fovy="{cfg.wrist_fovy:.2f}"/>'
    )
    joints = (
        '<joint name="ee_x" type="slide" axis="1 0 0" range="-0.8 1.2" damping="0" armature="0.02"/>'
        '<joint name="ee_y" type="slide" axis="0 1 0" range="-0.8 0.8" damping="0" armature="0.02"/>'
        '<joint name="ee_z" type="slide" axis="0 0 1" range="-0.3 0.9" damping="0" armature="0.02"/>'
        '<joint name="ee_rz" type="hinge" axis="0 0 1" range="-6.3 6.3" damping="2.0" armature="0.02"/>'
        '<joint name="ee_ry" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="2.0" armature="0.02"/>'
        '<joint name="ee_rx" type="hinge" axis="1 0 0" range="-2.5 2.5" damping="2.0" armature="0.02"/>'
    )
    py = HAND_PALM_HALF_Y if cfg.ee_mode == EE_MODE_HAND_PROXY else PALM_HALF_Y
    palm = (
        f'<geom name="ee_palm" type="box" pos="0 0 {fl + phz:.4f}" '
        f'size="{PALM_HALF_X:.4f} {py:.4f} {phz:.4f}" mass="0.80" '
        f'friction="0.8 0.005 0.0001" solref="{sr}"/>'
    )
    arm_xml = ""
    arm_geoms: tuple[str, ...] = ()
    if cfg.arm_occlusion:
        # Place visual-only forearm links strictly above wrist camera plane so wrist view is never blocked.
        z0 = max(fl + 2.0 * phz + 0.015, float(w_pos[2]) + 0.025)
        l1 = float(rng.uniform(0.14, 0.22)) if rng is not None else 0.18
        l2 = float(rng.uniform(0.24, 0.36)) if rng is not None else 0.30
        r1 = float(rng.uniform(0.032, 0.044)) if rng is not None else 0.038
        r2 = float(rng.uniform(0.040, 0.054)) if rng is not None else 0.046
        az = float(rng.uniform(-0.7, 0.7)) if rng is not None else 0.0
        tilt1 = float(rng.uniform(0.08, 0.32)) if rng is not None else 0.18
        tilt2 = float(rng.uniform(0.55, 1.10)) if rng is not None else 0.80
        x1 = -l1 * math.sin(tilt1) * math.cos(az)
        y1 = l1 * math.sin(tilt1) * math.sin(az)
        z1 = z0 + l1 * math.cos(tilt1)
        x2 = x1 - l2 * math.sin(tilt2) * math.cos(az)
        y2 = y1 + l2 * math.sin(tilt2) * math.sin(az)
        z2 = z1 + l2 * math.cos(tilt2)
        arm_xml = (
            f'<geom name="ee_arm_link1" type="capsule" group="0" contype="0" conaffinity="0" '
            f'mass="0.001" fromto="0 0 {z0:.4f} {x1:.4f} {y1:.4f} {z1:.4f}" size="{r1:.4f}"/>'
            f'<geom name="ee_arm_link2" type="capsule" group="0" contype="0" conaffinity="0" '
            f'mass="0.001" fromto="{x1:.4f} {y1:.4f} {z1:.4f} {x2:.4f} {y2:.4f} {z2:.4f}" size="{r2:.4f}"/>'
        )
        arm_geoms = ("ee_arm_link1", "ee_arm_link2")

    kpx, kpy, kpz = cfg.kp_xyz
    fr = cfg.forcerange
    f_fr = cfg.finger_forcerange
    f_kp = round(9.0 * f_fr, 1)
    f_kv = round(1.5 * math.sqrt(f_kp), 1)
    f_mu = f"{cfg.finger_friction:.3f} 0.005 0.0001"
    acts = [
        f'<position name="act_x" joint="ee_x" kp="{kpx:.1f}" kv="{2 * math.sqrt(kpx):.1f}" forcerange="{-fr:.1f} {fr:.1f}"/>',
        f'<position name="act_y" joint="ee_y" kp="{kpy:.1f}" kv="{2 * math.sqrt(kpy):.1f}" forcerange="{-fr:.1f} {fr:.1f}"/>',
        f'<position name="act_z" joint="ee_z" kp="{kpz:.1f}" kv="{2 * math.sqrt(kpz):.1f}" forcerange="{-fr:.1f} {fr:.1f}"/>',
        '<position name="act_rz" joint="ee_rz" kp="140" kv="18" forcerange="-30 30"/>',
        '<position name="act_ry" joint="ee_ry" kp="140" kv="18" forcerange="-30 30"/>',
        '<position name="act_rx" joint="ee_rx" kp="140" kv="18" forcerange="-30 30"/>',
    ]
    if cfg.ee_mode == EE_MODE_POKER:
        inner = (
            f'{joints}{w_cam}{palm}{arm_xml}<geom name="ee_poker" type="cylinder" pos="0 0 {0.5 * fl:.4f}" '
            f'size="{POKER_RADIUS:.4f} {0.5 * fl:.4f}" mass="0.12" condim="4" friction="{f_mu}" solref="{sr}"/>'
        )
        ee_geoms: tuple[str, ...] = ("ee_palm", "ee_poker", *arm_geoms)
    elif cfg.ee_mode == EE_MODE_HAND_PROXY:
        # 3-digit hand-like contact proxy: 2 fingers on +Y (x=+-0.016) + 1 opposing thumb on -Y.
        inner = (
            f"{joints}{w_cam}{palm}{arm_xml}"
            f'<body name="ee_fl" pos="0 0.008 {0.5 * fl:.4f}" gravcomp="1">'
            f'<joint name="finger_l" type="slide" axis="0 1 0" range="0.0 {half_open:.4f}" damping="4.0" armature="0.01"/>'
            f'<geom name="ee_fl1_g" type="cylinder" pos="0.016 0 0" size="0.008 {0.5 * fl:.4f}" mass="0.06" condim="4" friction="{f_mu}" solref="{sr}"/>'
            f'<geom name="ee_fl2_g" type="cylinder" pos="-0.016 0 0" size="0.008 {0.5 * fl:.4f}" mass="0.06" condim="4" friction="{f_mu}" solref="{sr}"/></body>'
            f'<body name="ee_fr" pos="0 -0.009 {0.5 * fl:.4f}" gravcomp="1">'
            f'<joint name="finger_r" type="slide" axis="0 -1 0" range="0.0 {half_open:.4f}" damping="4.0" armature="0.01"/>'
            f'<geom name="ee_fr_g" type="cylinder" pos="0 0 0" size="0.009 {0.5 * fl:.4f}" mass="0.08" condim="4" friction="{f_mu}" solref="{sr}"/></body>'
        )
        acts.extend(
            [
                f'<position name="act_fl" joint="finger_l" kp="{f_kp:.1f}" kv="{f_kv:.1f}" forcerange="{-f_fr:.1f} {f_fr:.1f}"/>',
                f'<position name="act_fr" joint="finger_r" kp="{f_kp:.1f}" kv="{f_kv:.1f}" forcerange="{-f_fr:.1f} {f_fr:.1f}"/>',
            ]
        )
        ee_geoms = ("ee_palm", "ee_fl1_g", "ee_fl2_g", "ee_fr_g", *arm_geoms)
    elif cfg.ee_mode == EE_MODE_PARALLEL_JAW:
        fy = 0.5 * FINGER_THICK_Y
        inner = (
            f"{joints}{w_cam}{palm}{arm_xml}"
            f'<body name="ee_fl" pos="0 {fy:.4f} {0.5 * fl:.4f}" gravcomp="1">'
            f'<joint name="finger_l" type="slide" axis="0 1 0" range="0.0 {half_open:.4f}" damping="4.0" armature="0.01"/>'
            f'<geom name="ee_fl_g" type="box" size="{FINGER_HALF_X:.4f} {fy:.4f} {0.5 * fl:.4f}" mass="0.10" condim="4" friction="{f_mu}" solref="{sr}"/></body>'
            f'<body name="ee_fr" pos="0 {-fy:.4f} {0.5 * fl:.4f}" gravcomp="1">'
            f'<joint name="finger_r" type="slide" axis="0 -1 0" range="0.0 {half_open:.4f}" damping="4.0" armature="0.01"/>'
            f'<geom name="ee_fr_g" type="box" size="{FINGER_HALF_X:.4f} {fy:.4f} {0.5 * fl:.4f}" mass="0.10" condim="4" friction="{f_mu}" solref="{sr}"/></body>'
        )
        acts.extend(
            [
                f'<position name="act_fl" joint="finger_l" kp="{f_kp:.1f}" kv="{f_kv:.1f}" forcerange="{-f_fr:.1f} {f_fr:.1f}"/>',
                f'<position name="act_fr" joint="finger_r" kp="{f_kp:.1f}" kv="{f_kv:.1f}" forcerange="{-f_fr:.1f} {f_fr:.1f}"/>',
            ]
        )
        ee_geoms = ("ee_palm", "ee_fl_g", "ee_fr_g", *arm_geoms)
    else:
        raise ValueError(f"Unknown ee_mode: {cfg.ee_mode!r}")
    return (
        f'<body name="ee_base" pos="0 0 0" gravcomp="1">{inner}</body>',
        f"<actuator>{''.join(acts)}</actuator>",
        ee_geoms,
    )


def extract_body_state(
    m: mujoco.MjModel, d: mujoco.MjData, layout: SceneLayout
) -> dict[str, np.ndarray]:
    """Extract independent per-body/per-link poses and explicit geom-to-body/seg mappings."""
    body_ids = np.array(
        [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in layout.obj_bodies
        ],
        dtype=np.int32,
    )
    body_poses = np.empty((len(body_ids), 7), dtype=np.float32)
    for k, bid in enumerate(body_ids):
        body_poses[k, :3] = d.xpos[bid]
        q = d.xquat[bid]
        body_poses[k, 3:] = -q if q[0] < 0.0 else q

    geom_to_body_id = m.geom_bodyid.astype(np.int32).copy()
    bid_to_idx = {int(bid): idx for idx, bid in enumerate(body_ids)}
    ee_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in layout.ee_geoms
    }
    geom_to_tracked_idx = np.full(m.ngeom, -1, dtype=np.int32)
    geom_to_seg_id = np.full(m.ngeom, SEG_STATIC, dtype=np.int32)
    for gid in range(m.ngeom):
        if gid in ee_gids:
            geom_to_seg_id[gid] = SEG_AGENT
        elif int(geom_to_body_id[gid]) in bid_to_idx:
            tidx = bid_to_idx[int(geom_to_body_id[gid])]
            geom_to_tracked_idx[gid] = tidx
            geom_to_seg_id[gid] = SEG_OBJ_START + tidx
    return {
        "body_ids": body_ids,
        "body_poses": body_poses,
        "geom_to_body_id": geom_to_body_id,
        "geom_to_tracked_idx": geom_to_tracked_idx,
        "geom_to_seg_id": geom_to_seg_id,
    }


def extract_camera_params(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    cam_names: Sequence[str],
    h: int = IMG_H,
    w: int = IMG_W,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract OpenCV ``(cam_K, cam2world)`` matching ``gpu_ops.unproject_depth_batch``.

    Converts MuJoCo OpenGL ``d.cam_xmat`` via ``R_cv = R_gl @ diag(1, -1, -1)`` and uses
    integer pixel centers ``cx = (w - 1) / 2``, ``cy = (h - 1) / 2``.
    """
    n = len(cam_names)
    cam_k = np.zeros((n, 3, 3), dtype=np.float32)
    cam2world = np.zeros((n, 4, 4), dtype=np.float32)
    cx, cy = 0.5 * float(w - 1), 0.5 * float(h - 1)
    for i, cname in enumerate(cam_names):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cname)
        if cid < 0:
            raise ValueError(f"Unknown MuJoCo camera name: {cname!r}")
        f = 0.5 * float(h) / math.tan(0.5 * math.radians(float(m.cam_fovy[cid])))
        cam_k[i] = np.array(
            [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ _GL_TO_CV
        c2w[:3, 3] = d.cam_xpos[cid]
        cam2world[i] = c2w.astype(np.float32)
    return cam_k, cam2world


def seg_map_from_mujoco(raw_seg: np.ndarray, geom_to_seg_id: np.ndarray) -> np.ndarray:
    """Map MuJoCo segmentation ``(H, W)`` or ``(H, W, 2)`` to uint8 IDs, sky (< 0) -> SEG_STATIC."""
    arr = np.asarray(raw_seg)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        geom_ids = arr[..., 0]
        is_geom = arr[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    else:
        geom_ids = arr
        is_geom = np.ones(geom_ids.shape, dtype=bool)
    lut = np.asarray(geom_to_seg_id, dtype=np.uint8)
    valid = is_geom & (geom_ids >= 0) & (geom_ids < lut.shape[0])
    out = np.full(geom_ids.shape, SEG_STATIC, dtype=np.uint8)
    if np.any(valid):
        out[valid] = lut[geom_ids[valid]]
    return out


def build_scene_xml(
    interaction_type: int,
    rng: np.random.Generator,
    *,
    d13_xml_paths: Sequence[str | Path] = (),
    with_gripper: bool | None = None,
    submode: str | None = None,
    articulated_subtype: str | None = None,
    hidden_locked: bool | None = None,
    passive_drop: bool = False,
    mass_scale: float | None = None,
    friction_scale: float | None = None,
    ee_mode_override: str | None = None,
    d13_prob: float = 0.65,
) -> tuple[str, SceneLayout]:
    """Build a complete zero-RGB MuJoCo V2 XML and layout for any of the 5 interaction types."""
    use_ee = (
        (interaction_type != INTERACTION_PASSIVE_FREE)
        if with_gripper is None
        else with_gripper
    )
    allow_poker = (
        interaction_type == INTERACTION_PUSH_TOPPLE or submode == "wall_channel_jam"
    )
    grip = _sample_gripper_config(rng, use_ee, allow_poker, ee_mode_override)
    m_sc = float(
        math.exp(float(rng.uniform(math.log(0.25), math.log(4.0))))
        if mass_scale is None
        else mass_scale
    )
    f_sc = float(
        math.exp(float(rng.uniform(math.log(0.24), math.log(2.4))))
        if friction_scale is None
        else friction_scale
    )
    fr_tors = math.exp(float(rng.uniform(math.log(0.002), math.log(0.020))))
    fr_roll = math.exp(float(rng.uniform(math.log(0.0005), math.log(0.005))))
    fr = f"{0.75 * f_sc:.3f} {fr_tors:.4f} {fr_roll:.4f}"
    table_mu = float(rng.uniform(0.20, 1.40))
    table_fr = f"{table_mu:.3f} {fr_tors:.4f} {fr_roll:.4f}"
    # Keep resting object/table contact sag strictly < 0.35 mm across full damp-ratio range.
    sr_dr = grip.solref_dampratio
    sr = min(grip.solref_timeconst, 0.018 / max(sr_dr, 0.9))
    sr_str = f"{sr:.4f} {sr_dr:.3f}"
    z_table = round(float(rng.uniform(-0.02, 0.02)), 4)
    cx, cy = float(rng.uniform(0.41, 0.49)), float(rng.uniform(-0.07, 0.07))
    yaw = math.radians(float(rng.uniform(-45.0, 45.0)))

    assets_parts: list[str] = []
    world_parts: list[str] = []
    obj_bodies: list[str] = []
    obj_geoms: list[str] = []
    body_assets: list[BodyAssetRecord] = []
    static_geoms: list[str] = ["table_top"]
    placed_xy: list[tuple[float, float, float, float]] = []
    sec_body: str | None = None
    art_anchor: ArticulatedAnchor | None = None
    wall_dir: np.ndarray | None = None
    locked = False
    resolved_sub = submode or ""

    def _overlaps(
        x0: float, x1: float, y0: float, y1: float, margin: float = 0.026
    ) -> bool:
        for ax0, ax1, ay0, ay1 in placed_xy:
            if (
                (x1 + margin > ax0)
                and (x0 - margin < ax1)
                and (y1 + margin > ay0)
                and (y0 - margin < ay1)
            ):
                return True
        return False

    def spawn_free(
        bname: str,
        xy: tuple[float, float],
        y_rad: float,
        *,
        prim: str | None = None,
        prefer_d13: bool = True,
        max_w: float | None = None,
        target_max_ext: float | None = None,
        z_off: float = 0.0002,
        tilt: float = 0.0,
        mass_base: float = 0.25,
        ref_y_sep: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        obj_id = len(obj_bodies) + 1
        if prefer_d13 and len(d13_xml_paths) > 0 and prim is None:
            pick = Path(
                d13_xml_paths[int(rng.integers(0, len(d13_xml_paths)))]
            ).resolve()
            ax, bx, gn, rmin, rmax, s_mult = _embed_d13_asset_full(
                pick,
                bname,
                xy,
                y_rad,
                mass=mass_base * m_sc,
                friction=fr,
                solref=sr,
                solref_dampratio=sr_dr,
                table_z=z_table,
                z_offset=z_off,
                tilt_rad=tilt,
                max_width=max_w,
                target_max_extent=target_max_ext,
                ref_y_sep=ref_y_sep,
            )
            assets_parts.append(ax)
            rec = BodyAssetRecord(
                body_name=bname,
                obj_id=obj_id,
                source_kind="d13_xml",
                xml_path=str(pick),
                abs_scale=True,
                scale_mult=float(s_mult),
                prim_geoms=(),
            )
        else:
            if prim is not None:
                kind = prim
            elif target_max_ext is not None:
                kind = str(rng.choice(_LARGE_PRIMITIVES))
            else:
                kind = str(rng.choice(_STANDARD_PRIMITIVES))
            bx, gn, rmin, rmax, src_kind, pgeoms = _build_primitive_body(
                kind,
                bname,
                xy,
                y_rad,
                rng,
                mass=mass_base * m_sc,
                friction=fr,
                solref=sr,
                solref_dampratio=sr_dr,
                table_z=z_table,
                z_offset=z_off,
                tilt_rad=tilt,
                ref_y_sep=ref_y_sep,
            )
            rec = BodyAssetRecord(
                body_name=bname,
                obj_id=obj_id,
                source_kind=src_kind,
                xml_path=None,
                abs_scale=False,
                scale_mult=1.0,
                prim_geoms=pgeoms,
            )
        px, py = float(xy[0]), float(xy[1])
        if ref_y_sep is not None:
            cy_ref, ref_edge, sgn_y, gap_y = ref_y_sep
            py = (
                cy_ref + ref_edge - float(rmin[1]) + gap_y
                if sgn_y >= 0.0
                else cy_ref + ref_edge - float(rmax[1]) - gap_y
            )
        placed_xy.append(
            (
                px + float(rmin[0]),
                px + float(rmax[0]),
                py + float(rmin[1]),
                py + float(rmax[1]),
            )
        )
        world_parts.append(bx)
        obj_bodies.append(bname)
        obj_geoms.extend(gn)
        body_assets.append(rec)
        return rmin, rmax

    def spawn_clutter(
        n_target: int,
        *,
        z_off: float = 0.0002,
        large_prob: float = 0.30,
        exclude_zone: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Spawn additional non-overlapping tabletop clutter objects up to ``n_target``."""
        while len(obj_bodies) < n_target:
            bname = f"obj{len(obj_bodies)}"
            is_large = bool(rng.random() < large_prob)
            t_ext = float(rng.uniform(0.14, 0.25)) if is_large else None
            use_d13 = len(d13_xml_paths) > 0 and rng.random() < d13_prob
            y_c = math.radians(float(rng.uniform(-180.0, 180.0)))
            est_r = 0.12 if is_large else 0.055
            chosen_xy: tuple[float, float] | None = None
            for _ in range(48):
                qx = cx + float(rng.uniform(-0.32, 0.32))
                qy = cy + float(rng.uniform(-0.34, 0.34))
                if exclude_zone is not None:
                    ex0, ex1, ey0, ey1 = exclude_zone
                    if (
                        (qx + est_r > ex0)
                        and (qx - est_r < ex1)
                        and (qy + est_r > ey0)
                        and (qy - est_r < ey1)
                    ):
                        continue
                if not _overlaps(
                    qx - est_r, qx + est_r, qy - est_r, qy + est_r, margin=0.025
                ):
                    chosen_xy = (qx, qy)
                    break
            if chosen_xy is None:
                break
            spawn_free(
                bname,
                chosen_xy,
                y_c,
                prefer_d13=use_d13,
                target_max_ext=t_ext,
                z_off=z_off,
                mass_base=0.30 if is_large else 0.22,
            )

    if interaction_type == INTERACTION_PASSIVE_FREE:
        resolved_sub = resolved_sub or (
            "passive_drop" if passive_drop else "passive_static"
        )
        z_off = float(rng.uniform(0.05, 0.10)) if passive_drop else 0.0002
        tilt = math.radians(float(rng.uniform(15.0, 28.0))) if passive_drop else 0.0
        large0 = bool(rng.random() < 0.25)
        rmin0, rmax0 = spawn_free(
            "obj0",
            (cx, cy),
            yaw,
            prefer_d13=(len(d13_xml_paths) > 0 and rng.random() < d13_prob),
            target_max_ext=float(rng.uniform(0.14, 0.26)) if large0 else None,
            z_off=z_off,
            tilt=tilt,
            mass_base=0.30 if large0 else 0.25,
        )
        u_clut = float(rng.random())
        n_target = (
            int(rng.choice((3, 4))) if u_clut < 0.34 else (2 if u_clut < 0.68 else 1)
        )
        if n_target >= 2:
            sgn_y = float(rng.choice([-1.0, 1.0]))
            edge0 = float(rmax0[1]) if sgn_y >= 0.0 else float(rmin0[1])
            spawn_free(
                "obj1",
                (cx + float(rng.uniform(-0.04, 0.04)), cy),
                yaw,
                prefer_d13=(len(d13_xml_paths) > 0 and rng.random() < d13_prob),
                z_off=z_off * 0.6,
                ref_y_sep=(cy, edge0, sgn_y, 0.045),
            )
            sec_body = "obj1"
        if n_target >= 3:
            spawn_clutter(n_target, z_off=z_off * 0.5, large_prob=0.28)

    elif interaction_type == INTERACTION_PUSH_TOPPLE:
        resolved_sub = resolved_sub or str(
            rng.choice(
                (
                    "center_push",
                    "ecc_left",
                    "ecc_right",
                    "high_com_topple",
                    "push_a_into_b",
                    "push_into_wall",
                    "null_hover",
                    "pull_drag",
                )
            )
        )
        large0 = (resolved_sub != "high_com_topple") and bool(rng.random() < 0.25)
        if resolved_sub == "high_com_topple":
            rmin0, rmax0 = spawn_free(
                "obj0", (cx, cy), yaw, prim="tall_bottle", prefer_d13=False
            )
        else:
            use_d13 = len(d13_xml_paths) > 0 and rng.random() < d13_prob
            rmin0, rmax0 = spawn_free(
                "obj0",
                (cx, cy),
                yaw,
                prefer_d13=use_d13,
                target_max_ext=float(rng.uniform(0.14, 0.26)) if large0 else None,
                mass_base=0.30 if large0 else 0.25,
            )
            if resolved_sub == "push_a_into_b":
                spawn_free(
                    "obj1",
                    (cx, cy),
                    0.0,
                    prim="grasp_block",
                    prefer_d13=False,
                    ref_y_sep=(cy, float(rmax0[1]), 1.0, 0.055),
                )
                sec_body = "obj1"
            elif resolved_sub == "push_into_wall":
                wx = cx + float(rmax0[0]) + 0.014 + 0.045
                world_parts.append(
                    f'<geom name="wall_g" type="box" pos="{wx:.4f} {cy:.4f} {z_table + 0.045:.4f}" '
                    f'size="0.014 0.13 0.045" friction="{fr}" solref="{sr_str}"/>'
                )
                static_geoms.append("wall_g")
                placed_xy.append((wx - 0.02, wx + 0.02, cy - 0.14, cy + 0.14))
                wall_dir = np.array([1.0, 0.0, 0.0])
        if rng.random() < 0.32:
            # Keep clutter clear of obj0 push/pull/hover corridor.
            corridor = (
                cx + float(rmin0[0]) - 0.16,
                cx + float(rmax0[0]) + 0.18,
                cy + float(rmin0[1]) - 0.15,
                cy + float(rmax0[1]) + 0.15,
            )
            spawn_clutter(int(rng.choice((3, 4))), exclude_zone=corridor)

    elif interaction_type == INTERACTION_GRASP_LIFT_SLIP:
        resolved_sub = resolved_sub or str(
            rng.choice(
                (
                    "clean_lift",
                    "side_clean_lift",
                    "true_slip_drop",
                    "air_release",
                    "knock_neighbor",
                    "place_set_down",
                    "fast_lift_transport",
                )
            )
        )
        max_w = max(0.032, grip.max_open - 0.020)
        large0 = bool(rng.random() < 0.24)
        if resolved_sub == "side_clean_lift":
            rmin0, rmax0 = spawn_free(
                "obj0",
                (cx, cy),
                yaw,
                prim="large_grasp_bottle" if large0 else "tall_bottle",
                prefer_d13=False,
                mass_base=0.22,
            )
        else:
            use_d13 = len(d13_xml_paths) > 0 and rng.random() < d13_prob
            prim = (
                None
                if use_d13
                else (
                    str(rng.choice(("large_grasp_box", "large_grasp_bottle")))
                    if large0
                    else str(rng.choice(("grasp_block", "tall_bottle")))
                )
            )
            rmin0, rmax0 = spawn_free(
                "obj0",
                (cx, cy),
                yaw,
                prim=prim,
                prefer_d13=use_d13,
                max_w=max_w,
                target_max_ext=float(rng.uniform(0.14, 0.24))
                if (large0 and use_d13)
                else None,
                mass_base=0.20,
            )
        sgn_y = float(rng.choice([-1.0, 1.0]))
        edge0 = float(rmax0[1]) if sgn_y >= 0.0 else float(rmin0[1])
        gap_y = float(rng.uniform(0.065, 0.095))
        spawn_free(
            "obj1",
            (cx, cy),
            0.0,
            prim="tall_bottle" if resolved_sub == "knock_neighbor" else "grasp_block",
            prefer_d13=False,
            mass_base=0.16,
            ref_y_sep=(cy, edge0, sgn_y, gap_y),
        )
        sec_body = "obj1"
        if rng.random() < 0.34:
            corridor = (
                cx + float(rmin0[0]) - 0.12,
                cx + float(rmax0[0]) + 0.12,
                cy + float(rmin0[1]) - 0.12,
                cy + float(rmax0[1]) + 0.12,
            )
            spawn_clutter(int(rng.choice((3, 4))), exclude_zone=corridor)

    elif interaction_type == INTERACTION_ARTICULATED:
        art_sub = articulated_subtype or str(rng.choice(ARTICULATED_SUBTYPES))
        resolved_sub = art_sub
        locked = (
            bool(rng.random() < 0.5) if hidden_locked is None else bool(hidden_locked)
        )
        ax_xml, ob, og, sg, art_anchor, art_pgeoms = _build_articulated(
            art_sub, rng, cx, cy, locked, m_sc, fr, sr, sr_dr, z_table
        )
        # Ensure wrist camera stays above table even on low side-handle cabinets (ry=+90 deg).
        if (
            use_ee
            and not art_anchor.top_handle
            and float(art_anchor.handle_pos[2]) - grip.wrist_pos[0] < 0.042
        ):
            safe_wx = -max(abs(grip.wrist_pos[0]), 0.025)
            grip = GripperConfig(
                **{
                    **grip.__dict__,
                    "wrist_pos": (safe_wx, grip.wrist_pos[1], grip.wrist_pos[2]),
                }
            )
        world_parts.append(ax_xml)
        for bname in ob:
            obj_bodies.append(bname)
            body_assets.append(
                BodyAssetRecord(
                    body_name=bname,
                    obj_id=len(obj_bodies),
                    source_kind="articulated",
                    xml_path=None,
                    abs_scale=False,
                    scale_mult=1.0,
                    prim_geoms=art_pgeoms,
                )
            )
        obj_geoms.extend(og)
        static_geoms.extend(sg)

    elif interaction_type == INTERACTION_STACK_JAM:
        resolved_sub = resolved_sub or str(
            rng.choice(
                ("stack_center_place", "stack_eccentric_topple", "wall_channel_jam")
            )
        )
        if resolved_sub == "wall_channel_jam":
            _, rmax0 = spawn_free(
                "obj0", (cx, cy), 0.0, prim="grasp_block", prefer_d13=False
            )
            wx, wy = (
                cx + float(rmax0[0]) + 0.048,
                cy + float(rmax0[1]) + 0.018,
            )
            world_parts.append(
                f'<geom name="wall_g" type="box" pos="{wx:.4f} {cy:.4f} {z_table + 0.045:.4f}" '
                f'size="0.014 0.11 0.045" friction="{fr}" solref="{sr_str}"/>'
                f'<geom name="wall_g2" type="box" pos="{cx + 0.02:.4f} {wy:.4f} {z_table + 0.045:.4f}" '
                f'size="0.070 0.012 0.045" friction="{fr}" solref="{sr_str}"/>'
            )
            static_geoms.extend(["wall_g", "wall_g2"])
            wall_dir = np.array([1.0, 0.0, 0.0])
        else:
            spawn_free(
                "obj0",
                (cx, cy - 0.095),
                0.0,
                prim="grasp_block",
                prefer_d13=False,
                mass_base=0.18,
            )
            world_parts.append(
                f'<body name="obj1" pos="{cx:.4f} {cy + 0.035:.4f} {z_table + 0.0222:.5f}"><freejoint name="obj1_fj"/>'
                f'<geom name="obj1_g0" type="box" size="0.038 0.038 0.022" condim="6" priority="1" mass="{0.55 * m_sc:.3f}" friction="{fr}" solref="{sr_str}"/></body>'
            )
            obj_bodies.append("obj1")
            obj_geoms.append("obj1_g0")
            body_assets.append(
                BodyAssetRecord(
                    body_name="obj1",
                    obj_id=len(obj_bodies),
                    source_kind="primitive",
                    xml_path=None,
                    abs_scale=False,
                    scale_mult=1.0,
                    prim_geoms=(
                        {
                            "name": "obj1_g0",
                            "type": "box",
                            "pos": (0.0, 0.0, 0.0),
                            "size": (0.038, 0.038, 0.022),
                        },
                    ),
                )
            )
            sec_body = "obj1"
    else:
        raise ValueError(f"Unknown interaction_type: {interaction_type}")

    ee_xml, act_xml, ee_geoms = _build_gripper_xml(grip, rng)
    base_focus = np.array([cx, cy, z_table + 0.08], dtype=np.float64)
    az0 = float(rng.uniform(-120.0, 120.0))
    az_list = [az0, az0 + float(rng.choice([-1.0, 1.0]) * rng.uniform(70.0, 110.0))]
    if not use_ee:
        az_list.append(az0 + 180.0 + float(rng.uniform(-25.0, 25.0)))
    cam_xmls, cam_names = [], []
    for ci, az_d in enumerate(az_list):
        el_d = float(rng.uniform(15.0, 65.0))
        rad = float(rng.uniform(0.55, 1.15))
        fovy_d = float(rng.uniform(40.0, 68.0))
        roll_r = math.radians(float(rng.uniform(-8.0, 8.0)))
        focus_i = base_focus + rng.uniform(-0.08, 0.08, size=3)
        focus_i[2] = max(float(focus_i[2]), z_table + 0.02)
        cpos = np.array(
            [
                cx - rad * math.cos(math.radians(el_d)) * math.cos(math.radians(az_d)),
                cy + rad * math.cos(math.radians(el_d)) * math.sin(math.radians(az_d)),
                z_table + 0.06 + rad * math.sin(math.radians(el_d)),
            ]
        )
        cam_names.append(f"ext{ci}")
        cam_xmls.append(
            f'<camera name="ext{ci}" pos="{cpos[0]:.4f} {cpos[1]:.4f} {cpos[2]:.4f}" '
            f'xyaxes="{_lookat_xyaxes(cpos, focus_i, roll_r)}" fovy="{fovy_d:.2f}"/>'
        )
    if use_ee:
        cam_names.append("wrist")

    asset_block = f"<asset>{''.join(assets_parts)}</asset>" if assets_parts else ""
    xml = (
        f'<mujoco model="phys3d_v2"><compiler angle="radian"/>'
        f'<visual><quality offsamples="0"/></visual>'
        f'<option timestep="{SIM_TIMESTEP_S}" integrator="implicitfast" cone="elliptic" impratio="10"/>'
        f'{asset_block}<worldbody><light pos="0.45 0 1.8" dir="0 0 -1"/>{"".join(cam_xmls)}'
        f'<geom name="table_top" type="box" pos="0.45 0 {z_table - 0.05:.4f}" '
        f'size="0.75 0.75 0.05" friction="{table_fr}" solref="{sr_str}"/>'
        f"{''.join(world_parts)}{ee_xml}</worldbody>{act_xml}</mujoco>"
    )
    layout = SceneLayout(
        interaction_type=interaction_type,
        submode=resolved_sub,
        hidden_locked=locked,
        primary_body=obj_bodies[0],
        secondary_body=sec_body,
        obj_bodies=tuple(obj_bodies),
        obj_geoms=tuple(obj_geoms),
        ee_geoms=ee_geoms,
        static_geoms=tuple(static_geoms),
        camera_names=(cam_names[0], cam_names[1], cam_names[2]),
        gripper=grip,
        articulated=art_anchor,
        wall_dir=wall_dir,
        mass_scale=m_sc,
        friction_scale=f_sc,
        passive_drop=passive_drop,
        body_assets=tuple(body_assets),
        table_z=z_table,
        table_friction=table_mu,
        solref_obj_timeconst=sr,
        solref_dampratio=sr_dr,
    )
    return xml, layout
