# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Wire protocol and MuJoCo visual extraction for the Isaac Sim 4.5 RTX renderer.

Compatible with both Python 3.11 (policy/MuJoCo env) and Python 3.10 (Isaac Sim 4.5).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import struct
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_VERSION = 1

# Nominal Z of DeskSurface center in real_workcell.usda (calibrated against D08 table).
REAL_WORKCELL_DESK_CENTER_Z = 0.01831826

_HEADER_STRUCT = struct.Struct("!I")
_SKIP_GEOM_NAMES = frozenset({"table", "floor"})
_SKIP_NAME_TOKENS = (
    "wall",
    "backdrop",
    "floor",
    "bg_",
    "room",
    "ceiling",
    "divider",
    "workcell_",
)


def build_abstract_socket_address(
    parent_pid: int,
    phys_gpu_id: str | int,
    worker_idx: int,
) -> str:
    """Return a Linux abstract Unix domain socket address (zero filesystem files)."""
    return f"\0vla_sim_rtx_{int(parent_pid)}_{phys_gpu_id}_w{int(worker_idx)}"


def encode_cli_socket_address(addr: str) -> str:
    """Encode an abstract socket address for POSIX argv (replaces leading NUL with '@')."""
    if addr.startswith("\0"):
        return "@" + addr[1:]
    return addr


def decode_cli_socket_address(cli_addr: str) -> str:
    """Decode a CLI socket address back to bind/connect form ('@...' -> '\\0...')."""
    if cli_addr.startswith("@"):
        return "\0" + cli_addr[1:]
    return cli_addr


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
    if nbytes == 0:
        return bytearray()
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        chunk_len = sock.recv_into(view[received:], nbytes - received)
        if chunk_len == 0:
            raise ConnectionError(
                f"Socket closed early while reading {nbytes} bytes (got {received})"
            )
        received += chunk_len
    return buf


def send_message(
    sock: socket.socket,
    header: dict[str, Any],
    payload: bytes | bytearray | memoryview = b"",
) -> None:
    """Send a framed binary RPC message: [4B header_len][JSON header][payload bytes]."""
    wire_header = dict(header)
    wire_header["payload_len"] = len(payload)
    header_bytes = json.dumps(wire_header, separators=(",", ":")).encode("utf-8")
    prefix = _HEADER_STRUCT.pack(len(header_bytes))
    sock.sendall(prefix + header_bytes)
    if payload:
        sock.sendall(payload)


def recv_message(sock: socket.socket) -> tuple[dict[str, Any], bytes | bytearray]:
    """Receive a framed binary RPC message; raises ConnectionError on EOF/short read."""
    prefix = _recv_exact(sock, _HEADER_STRUCT.size)
    (header_len,) = _HEADER_STRUCT.unpack(prefix)
    header_bytes = _recv_exact(sock, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Expected JSON object header, got {type(header).__name__}")
    payload_len = int(header.get("payload_len", 0))
    if payload_len < 0:
        raise ValueError(f"Negative payload_len: {payload_len}")
    payload: bytes | bytearray = _recv_exact(sock, payload_len) if payload_len else b""
    return header, payload


def pack_rgb_batch(
    batch_frames: list[dict[str, np.ndarray]],
) -> tuple[list[list[dict[str, Any]]], bytearray]:
    """Pack a batch of per-slot uint8 RGB dicts into metadata + one contiguous payload."""
    items_meta: list[list[dict[str, Any]]] = []
    arrays: list[np.ndarray] = []
    offset = 0
    for item_frames in batch_frames:
        slot_metas: list[dict[str, Any]] = []
        for slot_name, arr in item_frames.items():
            rgb = np.ascontiguousarray(arr, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(
                    f"Expected (H, W, 3) RGB array for slot {slot_name!r}, got {rgb.shape}"
                )
            h, w, c = int(rgb.shape[0]), int(rgb.shape[1]), int(rgb.shape[2])
            nbytes = int(rgb.nbytes)
            slot_metas.append(
                {
                    "slot": str(slot_name),
                    "h": h,
                    "w": w,
                    "c": c,
                    "offset": offset,
                    "nbytes": nbytes,
                }
            )
            arrays.append(rgb)
            offset += nbytes
        items_meta.append(slot_metas)
    payload = bytearray(offset)
    if offset:
        out_view = memoryview(payload)
        pos = 0
        for rgb in arrays:
            nbytes = int(rgb.nbytes)
            out_view[pos : pos + nbytes] = memoryview(rgb).cast("B")
            pos += nbytes
    return items_meta, payload


def unpack_rgb_batch(
    items_meta: list[list[dict[str, Any]]],
    payload: bytes | bytearray | memoryview,
) -> list[dict[str, np.ndarray]]:
    """Unpack framed RGB batch metadata + payload into owned uint8 (H, W, 3) arrays."""
    view = memoryview(payload)
    total_len = len(payload)
    out: list[dict[str, np.ndarray]] = []
    for slot_metas in items_meta:
        frames: dict[str, np.ndarray] = {}
        for meta in slot_metas:
            off = int(meta["offset"])
            nbytes = int(meta["nbytes"])
            h = int(meta["h"])
            w = int(meta["w"])
            c = int(meta.get("c", 3))
            if h * w * c != nbytes:
                raise ValueError(
                    f"Shape {(h, w, c)} does not match nbytes={nbytes} for slot {meta['slot']!r}"
                )
            if off < 0 or off + nbytes > total_len:
                raise ValueError(
                    f"Slice [{off}:{off + nbytes}] out of payload bounds ({total_len})"
                )
            arr = (
                np.frombuffer(view[off : off + nbytes], dtype=np.uint8)
                .reshape(h, w, c)
                .copy()
            )
            frames[str(meta["slot"])] = arr
        out.append(frames)
    return out


def rot_matrix_to_quat_wxyz(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix to a unit scalar-first quaternion [w, x, y, z]."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (float(r[2, 1]) - float(r[1, 2])) / s
        y = (float(r[0, 2]) - float(r[2, 0])) / s
        z = (float(r[1, 0]) - float(r[0, 1])) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(
            max(1.0 + float(r[0, 0]) - float(r[1, 1]) - float(r[2, 2]), 1e-16)
        )
        w = (float(r[2, 1]) - float(r[1, 2])) / s
        x = 0.25 * s
        y = (float(r[0, 1]) + float(r[1, 0])) / s
        z = (float(r[0, 2]) + float(r[2, 0])) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(
            max(1.0 + float(r[1, 1]) - float(r[0, 0]) - float(r[2, 2]), 1e-16)
        )
        w = (float(r[0, 2]) - float(r[2, 0])) / s
        x = (float(r[0, 1]) + float(r[1, 0])) / s
        y = 0.25 * s
        z = (float(r[1, 2]) + float(r[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(
            max(1.0 + float(r[2, 2]) - float(r[0, 0]) - float(r[1, 1]), 1e-16)
        )
        w = (float(r[1, 0]) - float(r[0, 1])) / s
        x = (float(r[0, 2]) + float(r[2, 0])) / s
        y = (float(r[1, 2]) + float(r[2, 1])) / s
        z = 0.25 * s

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        return [1.0, 0.0, 0.0, 0.0]
    inv = 1.0 / norm
    return [w * inv, x * inv, y * inv, z * inv]


def _iter_visual_geom_ids(model: Any, mj: Any) -> list[int]:
    """Return all non-robot, non-table/background visual geom IDs in a MuJoCo model."""
    supported_types = (
        int(mj.mjtGeom.mjGEOM_BOX),
        int(mj.mjtGeom.mjGEOM_CYLINDER),
        int(mj.mjtGeom.mjGEOM_SPHERE),
        int(mj.mjtGeom.mjGEOM_CAPSULE),
        int(mj.mjtGeom.mjGEOM_MESH),
    )
    plane_type = int(mj.mjtGeom.mjGEOM_PLANE)
    gids: list[int] = []
    for gid in range(int(model.ngeom)):
        group = int(model.geom_group[gid])
        if group not in (0, 1, 2):
            continue
        bid = int(model.geom_bodyid[gid])
        bname = model.body(bid).name or ""
        if bname == "robot_0" or bname.startswith("robot_0/"):
            continue
        if bid == 0:
            gname = model.geom(gid).name or f"geom_{gid}"
            gname_lo = gname.lower()
            bname_lo = bname.lower()
            if (
                gname_lo in _SKIP_GEOM_NAMES
                or any(tok in gname_lo for tok in _SKIP_NAME_TOKENS)
                or any(tok in bname_lo for tok in _SKIP_NAME_TOKENS)
            ):
                continue
        gtype = int(model.geom_type[gid])
        if gtype == plane_type or gtype not in supported_types:
            continue
        gids.append(gid)
    return gids


def _export_mujoco_texture_atomic(
    model: Any,
    tex_id: int,
    mat_rgba: list[float],
    cache_dir: Path,
) -> str:
    """Export a MuJoCo RGB texture pre-multiplied by mat_rgba[:3] atomically to PNG."""
    from PIL import Image

    h = int(model.tex_height[tex_id])
    w = int(model.tex_width[tex_id])
    c = int(model.tex_nchannel[tex_id])
    adr = int(model.tex_adr[tex_id])
    raw = np.asarray(model.tex_data[adr : adr + h * w * c], dtype=np.uint8).reshape(
        h, w, c
    )
    if c == 1:
        rgb = np.repeat(raw, 3, axis=-1)
    elif c >= 3:
        rgb = raw[:, :, :3]
    else:
        rgb = np.repeat(raw[:, :, :1], 3, axis=-1)

    # Gate-1 Guardrail #2: multiply texture RGB by mat_rgba[:3] so tinted pnp
    # receptacles (e.g., "blue bowl") preserve their MuJoCo color in USD/RTX.
    tint = np.asarray(mat_rgba[:3], dtype=np.float32)
    rgb_tinted = np.rint(
        np.clip(rgb.astype(np.float32) * tint[None, None, :], 0.0, 255.0)
    ).astype(np.uint8)

    hasher = hashlib.sha1()
    hasher.update(rgb_tinted.tobytes())
    hasher.update(np.asarray(mat_rgba, dtype=np.float32).tobytes())
    digest = hasher.hexdigest()[:16]
    out_path = cache_dir / f"mjtex_{w}x{h}_{digest}.png"
    if not out_path.exists():
        tmp_path = cache_dir / f".{out_path.name}.{os.getpid()}.{id(rgb_tinted)}.tmp"
        try:
            Image.fromarray(rgb_tinted).save(tmp_path, format="PNG")
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return str(out_path)


def _export_mujoco_mesh_atomic(
    model: Any,
    mesh_id: int,
    cache_dir: Path,
) -> str:
    """Export MuJoCo mesh vertices, triangle faces, and USD-flipped faceVarying UVs atomically."""
    v_adr = int(model.mesh_vertadr[mesh_id])
    v_num = int(model.mesh_vertnum[mesh_id])
    f_adr = int(model.mesh_faceadr[mesh_id])
    f_num = int(model.mesh_facenum[mesh_id])

    verts = np.ascontiguousarray(
        model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float32
    )
    faces = np.ascontiguousarray(model.mesh_face[f_adr : f_adr + f_num], dtype=np.int32)

    uv_num = int(model.mesh_texcoordnum[mesh_id])
    if uv_num > 0:
        uv_adr = int(model.mesh_texcoordadr[mesh_id])
        uvs = np.asarray(
            model.mesh_texcoord[uv_adr : uv_adr + uv_num], dtype=np.float32
        )
        face_uv = np.asarray(
            model.mesh_facetexcoord[f_adr : f_adr + f_num], dtype=np.int32
        )
        valid_uv = np.clip(face_uv.reshape(-1), 0, uv_num - 1)
        fv_uv = np.ascontiguousarray(uvs[valid_uv].copy(), dtype=np.float32)
        # Flip V: MuJoCo PNG textures are top-down while USD UsdUVTexture V=0 is bottom.
        fv_uv[:, 1] = 1.0 - fv_uv[:, 1]
    else:
        fv_uv = np.zeros((0, 2), dtype=np.float32)

    hasher = hashlib.sha1()
    hasher.update(verts.tobytes())
    hasher.update(faces.tobytes())
    hasher.update(fv_uv.tobytes())
    digest = hasher.hexdigest()[:16]
    out_path = cache_dir / f"mesh_{digest}.npz"
    if not out_path.exists():
        tmp_path = cache_dir / f".{out_path.name}.{os.getpid()}.{id(verts)}.tmp"
        try:
            with open(tmp_path, "wb") as f:
                np.savez(f, verts=verts, faces=faces, fv_uv=fv_uv)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return str(out_path)


def extract_scene_manifest(
    world: Any,
    *,
    scene_id: str,
    asset_cache_dir: str | Path,
) -> dict[str, Any]:
    """Extract a one-time per-episode visual manifest from a compiled MuJoCo world."""
    import mujoco as mj

    model = world.native_handle.model
    data = world.native_handle.data
    mj.mj_forward(model, data)

    desk_dz = 0.0
    try:
        table_gid = int(model.geom("table").id)
        table_rot = np.asarray(data.geom_xmat[table_gid], dtype=np.float64).reshape(
            3, 3
        )
        table_half_z = float(model.geom_size[table_gid, 2])
        table_top_center = (
            np.asarray(data.geom_xpos[table_gid], dtype=np.float64)
            + table_rot[:, 2] * table_half_z
        )
        desk_dz = float(table_top_center[2] - (REAL_WORKCELL_DESK_CENTER_Z - 0.0003))
    except Exception:
        desk_dz = 0.0

    cache_dir = Path(asset_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    type_map = {
        int(mj.mjtGeom.mjGEOM_BOX): "box",
        int(mj.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mj.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mj.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mj.mjtGeom.mjGEOM_MESH): "mesh",
    }
    rgb_role = int(mj.mjtTextureRole.mjTEXROLE_RGB)

    geoms: list[dict[str, Any]] = []
    for gid in _iter_visual_geom_ids(model, mj):
        gtype = int(model.geom_type[gid])
        geom_type_str = type_map[gtype]

        raw_size = [float(v) for v in model.geom_size[gid]]
        if geom_type_str == "sphere":
            size_list = [raw_size[0]]
        elif geom_type_str in ("cylinder", "capsule"):
            size_list = [raw_size[0], raw_size[1]]
        else:
            size_list = raw_size[:3]

        mat_id = int(model.geom_matid[gid])
        rgba = [float(v) for v in model.geom_rgba[gid]]
        tex_path: str | None = None
        if mat_id >= 0:
            mat_rgba = [float(v) for v in model.mat_rgba[mat_id]]
            rgba = mat_rgba
            mat_texid = model.mat_texid
            if np.ndim(mat_texid) >= 2:
                tex_id = int(mat_texid[mat_id, rgb_role])
            else:
                tex_id = int(mat_texid[mat_id])
            if tex_id >= 0:
                tex_path = _export_mujoco_texture_atomic(
                    model, tex_id, mat_rgba, cache_dir
                )

        mesh_npz_path: str | None = None
        if geom_type_str == "mesh":
            mesh_id = int(model.geom_dataid[gid])
            mesh_npz_path = _export_mujoco_mesh_atomic(model, mesh_id, cache_dir)

        geoms.append(
            {
                "gid": int(gid),
                "geom_type": geom_type_str,
                "size": size_list,
                "rgba": rgba,
                "tex_path": tex_path,
                "mesh_npz_path": mesh_npz_path,
            }
        )

    return {
        "scene_id": str(scene_id),
        "desk_dz": float(desk_dz),
        "geoms": geoms,
    }


def extract_frame_pose_state(
    world: Any,
    scene: Any,
    emb: Any,
    *,
    scene_id: str,
    render_size: tuple[int, int],
    cams: int,
    skip_camera_slots: tuple[str, ...] = (),
    tracked_gids: list[int] | None = None,
) -> dict[str, Any]:
    """Extract lightweight per-chunk dynamic robot/object/camera pose state (< 2 KB JSON)."""
    import mujoco as mj

    if cams not in (2, 3):
        raise ValueError(f"Expected cams in (2, 3), got {cams}")

    model = world.native_handle.model
    data = world.native_handle.data
    mj.mj_fwdPosition(model, data)

    arm_qpos = [float(v) for v in np.asarray(emb.get_arm_qpos(world), dtype=np.float64)]
    qvec = np.asarray(emb.record_qpos_vector(world), dtype=np.float64)
    gripper_driver_rad = float(qvec[int(emb.arm_dof)])

    gids = (
        [int(g) for g in tracked_gids]
        if tracked_gids is not None
        else _iter_visual_geom_ids(model, mj)
    )
    geom_poses = [
        [
            int(gid),
            [float(v) for v in data.geom_xpos[gid]],
            [
                float(v)
                for v in np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(9)
            ],
        ]
        for gid in gids
    ]

    w, h = int(render_size[0]), int(render_size[1])
    skip_set = set(skip_camera_slots)
    cam_specs: list[tuple[str, str]] = [
        ("base_0_rgb", scene.primary_cam_name),
        ("left_wrist_0_rgb", scene.wrist_cam_name),
    ]
    if cams == 3:
        cam_specs.append(("base_1_rgb", scene.auxiliary_cam_name))

    cameras: dict[str, dict[str, Any]] = {}
    for slot_name, cam_name in cam_specs:
        if slot_name in skip_set:
            continue
        pos, rot_gl = world.get_camera_world_pose(cam_name)
        quat_wxyz = rot_matrix_to_quat_wxyz(rot_gl)
        fx, fy, cx, cy = world.get_camera_intrinsics(cam_name, w, h)
        cameras[slot_name] = {
            "pos": [float(v) for v in pos],
            "quat_wxyz": quat_wxyz,
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "width": w,
            "height": h,
        }

    return {
        "scene_id": str(scene_id),
        "arm_qpos": arm_qpos,
        "gripper_driver_rad": gripper_driver_rad,
        "geom_poses": geom_poses,
        "cameras": cameras,
        "render_size": [w, h],
    }
