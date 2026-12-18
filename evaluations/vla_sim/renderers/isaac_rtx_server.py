#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Standalone multi-slot Isaac Sim 4.5 RTX renderer worker process.

Executed by ``--isaac-python`` (Python 3.10 Isaac Sim environment) and controlled by
``IsaacRtxRendererPool`` over a Linux abstract Unix domain socket or direct TCP.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import socket
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from evaluations.vla_sim.renderers.isaac_rtx_protocol import (
    PROTOCOL_VERSION,
    decode_cli_socket_address,
    pack_rgb_batch,
    recv_message,
    send_message,
)

SLOT_X_SPACING_M = 12.0
CAMERA_CLIP_RANGE = (0.01, 8.0)
CAMERA_FOCAL_LENGTH_MM = 18.0
ARM_DOF_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
DEFAULT_CAMERA_SLOTS = ("base_0_rgb", "left_wrist_0_rgb")
_MANIFEST_CACHE_MAX = 128
_MESH_CACHE_MAX = 256


def _get_or_create_transform_op(prim: Any) -> Any:
    """Return a prim's local ``xformOp:transform``, creating it if absent."""
    from pxr import UsdGeom

    xf = UsdGeom.Xformable(prim)
    for candidate in xf.GetOrderedXformOps():
        if candidate.GetOpType() == UsdGeom.XformOp.TypeTransform:
            return candidate
    xf.ClearXformOpOrder()
    return xf.AddTransformOp()


def _set_transform_op_pose(op: Any, pos: np.ndarray, rot_3x3: np.ndarray) -> None:
    """Write a pure rigid transform into a cached ``UsdGeom.XformOp``."""
    from pxr import Gf

    # USD Gf.Matrix4d uses row-vector convention (p_parent = p_local * M):
    # rotation block is R^T and bottom row is translation.
    mat = Gf.Matrix4d(
        float(rot_3x3[0, 0]),
        float(rot_3x3[1, 0]),
        float(rot_3x3[2, 0]),
        0.0,
        float(rot_3x3[0, 1]),
        float(rot_3x3[1, 1]),
        float(rot_3x3[2, 1]),
        0.0,
        float(rot_3x3[0, 2]),
        float(rot_3x3[1, 2]),
        float(rot_3x3[2, 2]),
        0.0,
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        1.0,
    )
    op.Set(mat)


def _set_prim_local_pose(prim: Any, pos: np.ndarray, rot_3x3: np.ndarray) -> None:
    """Write a pure rigid transform into a prim's local xformOp:transform."""
    _set_transform_op_pose(_get_or_create_transform_op(prim), pos, rot_3x3)


def _create_pbr_material(
    stage: Any,
    mat_path: str,
    rgba: list[float] | tuple[float, ...],
    *,
    texture_path: str | None = None,
    roughness: float = 0.45,
    metallic: float = 0.05,
) -> Any:
    """Create a UsdPreviewSurface PBR material with optional sRGB texture."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))

    if texture_path is not None:
        if not os.path.isfile(str(texture_path)):
            raise FileNotFoundError(f"Texture file not found: {texture_path}")
        uv_reader = UsdShade.Shader.Define(stage, f"{mat_path}/UV")
        uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
        uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv_out = uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, f"{mat_path}/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(str(texture_path))
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex_rgb
        )
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(rgba[0]), float(rgba[1]), float(rgba[2]))
        )

    if len(rgba) >= 4 and float(rgba[3]) < 0.99:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def mount_gripper(
    stage: Any,
    gripper_usd: Path | str,
    *,
    slot_root: str,
    flange_path: str,
    clock_deg: float = 90.0,
) -> list[str]:
    """Rigidly mount the native Robotiq 2F-85 onto the FR3 flange inside ``slot_root``.

    Must be called AFTER ``slot_root`` has its spatial translation op set so
    ``flange_transform`` includes the slot offset and ``set_world_pose`` places
    ``{slot_root}/Robotiq`` at the exact flange world pose without double-offsetting.
    """
    from isaacsim.core.prims import SingleXFormPrim
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    robotiq_path = f"{slot_root}/Robotiq"
    mount_path = f"{slot_root}/RobotiqMount"

    root = stage.DefinePrim(robotiq_path, "Xform")
    root.GetReferences().AddReference(
        str(gripper_usd), Sdf.Path("/World/Robotiq_2F_85")
    )
    root.RemoveAPI(UsdPhysics.ArticulationRootAPI)

    flange = stage.GetPrimAtPath(flange_path)
    flange_transform = UsdGeom.XformCache().GetLocalToWorldTransform(flange)
    rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), float(clock_deg))
    mount_transform = Gf.Matrix4d(1.0).SetRotate(rotation)
    quat = (mount_transform * flange_transform).ExtractRotationQuat()

    SingleXFormPrim(str(root.GetPath())).set_world_pose(
        position=np.asarray(flange_transform.ExtractTranslation(), dtype=np.float64),
        orientation=np.array([quat.GetReal(), *quat.GetImaginary()], dtype=np.float64),
    )

    base = stage.GetPrimAtPath(f"{robotiq_path}/base_link")
    base_local = UsdGeom.Xformable(base).GetLocalTransformation()
    mount = UsdPhysics.FixedJoint.Define(stage, mount_path)
    mount.CreateBody0Rel().SetTargets([flange.GetPath()])
    mount.CreateBody1Rel().SetTargets([base.GetPath()])
    mount.CreateLocalPos0Attr(Gf.Vec3f(0.0))
    mount.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    mount.CreateLocalRot0Attr(
        Gf.Quatf((base_local * mount_transform).ExtractRotationQuat())
    )
    mount.CreateLocalRot1Attr(Gf.Quatf(1.0))
    if base_local.ExtractTranslation().GetLength() > 1e-6:
        raise RuntimeError(
            f"Expected zero-offset native 2F-85 base link at {robotiq_path}/base_link"
        )
    return [f"{robotiq_path}/{side}_inner_finger" for side in ("left", "right")]


@dataclass
class _WorkcellSlot:
    slot_idx: int
    slot_root: str
    x_offset: float
    robot: Any
    cameras: dict[str, Any] = field(default_factory=dict)
    cam_prims: dict[str, Any] = field(default_factory=dict)
    cam_last_pose: dict[str, tuple[float, ...]] = field(default_factory=dict)
    cam_last_intrinsics: dict[str, tuple[float, ...]] = field(default_factory=dict)
    arm_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    gripper_dof_map: dict[str, int] = field(default_factory=dict)
    joint_indices: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    joint_zeros: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    joint_values: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    gripper_scales: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    scene_id: str | None = None
    geom_prims: dict[int, Any] = field(default_factory=dict)
    geom_xform_ops: dict[int, Any] = field(default_factory=dict)


def _compute_render_ticks(
    aa_mode: str,
    *,
    any_scene_switched: bool = False,
    lazy_cam_created: bool = False,
) -> int:
    """Return synchronous ``world.render()`` tick count needed for zero-lag readback."""
    mode = str(aa_mode).lower()
    if mode == "dlaa":
        return 6 if (any_scene_switched or lazy_cam_created) else 5
    return 4 if lazy_cam_created else 3


class MultiSlotIsaacRtxRenderer:
    """Multi-slot Isaac Sim 4.5 RTX renderer hosting ``S`` spatially separated workcells."""

    def __init__(
        self,
        *,
        workcell_usd: Path,
        robot_usd_dir: Path,
        render_size: tuple[int, int] = (624, 352),
        slots_per_worker: int = 4,
        aa_mode: str = "fxaa",
        warmup_frames: int = 4,
    ) -> None:
        import carb
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

        self.render_size = (int(render_size[0]), int(render_size[1]))
        self.slots_per_worker = max(1, int(slots_per_worker))
        self.aa_mode = str(aa_mode).lower()
        if self.aa_mode not in ("dlaa", "fxaa", "none"):
            raise ValueError(f"Unsupported aa_mode={self.aa_mode!r}")

        arm_usd = Path(robot_usd_dir) / "Franka" / "FR3" / "fr3.usd"
        gripper_usd = (
            Path(robot_usd_dir) / "Robotiq" / "2F-85" / "Robotiq_2F_85_edit.usd"
        )
        if not arm_usd.is_file():
            raise FileNotFoundError(f"FR3 USD not found: {arm_usd}")
        if not gripper_usd.is_file():
            raise FileNotFoundError(f"Robotiq 2F-85 USD not found: {gripper_usd}")
        if not Path(workcell_usd).is_file():
            raise FileNotFoundError(f"Workcell USD not found: {workcell_usd}")

        # Re-enable Python GC (Isaac Sim disables it during SimulationApp init) and cap
        # texture streaming VRAM budget to keep multi-worker GPU memory bounded.
        gc.enable()
        settings = carb.settings.get_settings()
        settings.set("/app/viewport/grid/enabled", False)
        settings.set(
            "/rtx-transient/resourcemanager/texturestreaming/memoryBudget", 0.1
        )
        if self.aa_mode == "dlaa":
            settings.set("/rtx/post/dlss/execMode", 3)
            settings.set("/rtx/post/aa/op", 2)
        elif self.aa_mode == "fxaa":
            settings.set("/rtx/post/dlss/execMode", 0)
            settings.set("/rtx/post/aa/op", 1)
        else:
            settings.set("/rtx/post/dlss/execMode", 0)
            settings.set("/rtx/post/aa/op", 0)

        self.world = World(
            physics_dt=1e-5, rendering_dt=0.066, stage_units_in_meters=1.0
        )
        self.stage = get_current_stage()

        # Zero gravity so the 1e-5s kinematic flush never sags any arm or finger.
        for prim in self.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                UsdPhysics.Scene(prim).CreateGravityMagnitudeAttr().Set(0.0)

        # Global ambient + directional key lighting (shared across all spatial slots).
        dome = UsdLux.DomeLight.Define(self.stage, "/World/PilotAmbient")
        dome.CreateIntensityAttr(650.0)

        sun = UsdLux.DistantLight.Define(self.stage, "/World/KeyLight")
        sun.CreateIntensityAttr(700.0)
        sun.CreateAngleAttr(6.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(28.0, 22.0, 0.0))

        # Construct S spatially separated workcells at x_offset = s * 12.0 m.
        self.slots: list[_WorkcellSlot] = []
        for s in range(self.slots_per_worker):
            slot_root = f"/World/Slot_{s}"
            x_off = float(s) * SLOT_X_SPACING_M
            slot_prim = self.stage.DefinePrim(slot_root, "Xform")
            UsdGeom.Xformable(slot_prim).AddTranslateOp().Set(Gf.Vec3d(x_off, 0.0, 0.0))

            # FR3 arm (disable native Franka hand so Robotiq 2F-85 mounts cleanly).
            fr3_root = f"{slot_root}/FR3"
            add_reference_to_stage(str(arm_usd), fr3_root)
            for name in (
                "fr3_hand",
                "fr3_leftfinger",
                "fr3_rightfinger",
                "fr3_hand_tcp",
                "fr3_link8/fr3_hand_joint",
            ):
                prim = self.stage.GetPrimAtPath(f"{fr3_root}/{name}")
                if prim.IsValid():
                    prim.SetActive(False)

            mount_gripper(
                self.stage,
                gripper_usd,
                slot_root=slot_root,
                flange_path=f"{fr3_root}/fr3_link8",
                clock_deg=90.0,
            )

            roots = [
                str(prim.GetPath())
                for prim in self.stage.Traverse()
                if prim.GetPath().HasPrefix(fr3_root)
                and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
            ]
            if len(roots) != 1:
                raise RuntimeError(
                    f"Expected 1 FR3 articulation root under {fr3_root}, found {roots}"
                )
            robot = self.world.scene.add(SingleArticulation(roots[0], name=f"fr3_s{s}"))

            # Real calibrated workcell + per-slot soft overhead light + dynamic object root.
            add_reference_to_stage(str(workcell_usd), f"{slot_root}/RealAppearance")
            rect = UsdLux.RectLight.Define(self.stage, f"{slot_root}/DeskSoftLight")
            rect.CreateIntensityAttr(550.0)
            rect.CreateWidthAttr(1.4)
            rect.CreateHeightAttr(1.0)
            UsdGeom.Xformable(rect).AddTranslateOp().Set(Gf.Vec3d(0.35, -0.25, 1.35))

            self.stage.DefinePrim(f"{slot_root}/SimObjects", "Xform")

            # Cameras are lazily created in _ensure_camera() so unused slots (e.g.
            # split base/wrist rendering or blackout) incur zero Hydra overhead.
            self.slots.append(
                _WorkcellSlot(
                    slot_idx=s,
                    slot_root=slot_root,
                    x_offset=x_off,
                    robot=robot,
                )
            )

        self.world.reset()

        for slot in self.slots:
            dof_names = list(slot.robot.dof_names)
            slot.arm_indices = np.array(
                [dof_names.index(n) for n in ARM_DOF_NAMES], dtype=np.int32
            )
            slot.gripper_dof_map = {
                dname: idx
                for idx, dname in enumerate(dof_names)
                if dname not in ARM_DOF_NAMES
            }
            self._init_slot_joint_buffers(slot)

        for _ in range(int(warmup_frames)):
            self.world.render()

        self._manifest_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._mesh_cache: OrderedDict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = OrderedDict()

    def _cache_manifest(self, scene_id: str, manifest: dict[str, Any]) -> None:
        self._manifest_cache[scene_id] = manifest
        self._manifest_cache.move_to_end(scene_id)
        while len(self._manifest_cache) > _MANIFEST_CACHE_MAX:
            self._manifest_cache.popitem(last=False)

    def _load_mesh_npz(
        self, mesh_npz_path: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._mesh_cache.get(mesh_npz_path)
        if cached is not None:
            self._mesh_cache.move_to_end(mesh_npz_path)
            return cached
        with np.load(mesh_npz_path) as data:
            verts = np.ascontiguousarray(data["verts"], dtype=np.float32)
            faces = np.ascontiguousarray(data["faces"], dtype=np.int32)
            fv_uv = np.ascontiguousarray(data["fv_uv"], dtype=np.float32)
        entry = (verts, faces, fv_uv)
        self._mesh_cache[mesh_npz_path] = entry
        while len(self._mesh_cache) > _MESH_CACHE_MAX:
            self._mesh_cache.popitem(last=False)
        return entry

    def _ensure_camera(self, slot: _WorkcellSlot, cam_slot: str) -> tuple[Any, bool]:
        """Return camera for ``cam_slot``, lazily creating non-default slots (e.g. base_1_rgb)."""
        existing = slot.cameras.get(cam_slot)
        if existing is not None:
            return existing, False

        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        w, h = self.render_size
        cam_path = f"{slot.slot_root}/Cam_{cam_slot}"
        cam = Camera(
            cam_path, name=f"cam_s{slot.slot_idx}_{cam_slot}", resolution=(w, h)
        )
        cam_prim = UsdGeom.Camera(self.stage.GetPrimAtPath(cam_path))
        cam_prim.CreateClippingRangeAttr(
            Gf.Vec2f(CAMERA_CLIP_RANGE[0], CAMERA_CLIP_RANGE[1])
        )
        cam.initialize()
        slot.cameras[cam_slot] = cam
        slot.cam_prims[cam_slot] = cam_prim
        return cam, True

    @staticmethod
    def _init_slot_joint_buffers(slot: _WorkcellSlot) -> None:
        """Preallocate joint index/zero/value buffers for zero-alloc per-chunk updates."""
        indices = list(slot.arm_indices.tolist())
        scales: list[float] = []
        for dname, idx in slot.gripper_dof_map.items():
            if "inner_finger_joint" in dname or "inner_finger_knuckle" in dname:
                scale = -1.0
            elif "outer_finger" in dname:
                scale = 0.0
            else:
                scale = 1.0
            indices.append(idx)
            scales.append(scale)
        slot.joint_indices = np.asarray(indices, dtype=np.int32)
        slot.joint_zeros = np.zeros(len(indices), dtype=np.float64)
        slot.joint_values = np.zeros(len(indices), dtype=np.float64)
        slot.gripper_scales = np.asarray(scales, dtype=np.float64)

    def _rebuild_slot_scene(
        self, slot: _WorkcellSlot, manifest: dict[str, Any]
    ) -> None:
        """Replace all visual objects under ``/World/Slot_{s}/SimObjects`` with zero prim leaks."""
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        sim_root_path = f"{slot.slot_root}/SimObjects"
        sim_root = self.stage.GetPrimAtPath(sim_root_path)
        if sim_root.IsValid():
            for child in list(sim_root.GetChildren()):
                self.stage.RemovePrim(child.GetPath())
        slot.geom_prims.clear()
        slot.geom_xform_ops.clear()
        slot.scene_id = None

        # Gate-1 Guardrail #1: DeskSurface is a child of /World/Slot_{s}/RealAppearance,
        # so its local pose uses (0, 0, desk_dz) with NO +x_offset.
        desk_dz = float(manifest.get("desk_dz", 0.0))
        desk_prim = self.stage.GetPrimAtPath(
            f"{slot.slot_root}/RealAppearance/DeskSurface"
        )
        if desk_prim.IsValid():
            _set_prim_local_pose(
                desk_prim,
                np.array([0.0, 0.0, desk_dz], dtype=np.float64),
                np.eye(3, dtype=np.float64),
            )

        for geom_spec in manifest.get("geoms", ()):
            gid = int(geom_spec["gid"])
            gtype = str(geom_spec["geom_type"])
            size = [float(v) for v in geom_spec["size"]]
            rgba = [float(v) for v in geom_spec["rgba"]]
            tex_path = geom_spec.get("tex_path")
            mesh_npz_path = geom_spec.get("mesh_npz_path")

            prim_path = f"{sim_root_path}/G_{gid}"
            mat_path = f"{sim_root_path}/Mat_{gid}"

            xf_prim = self.stage.DefinePrim(prim_path, "Xform")
            if gtype == "box":
                hx, hy, hz = size[0], size[1], size[2]
                child = UsdGeom.Cube.Define(self.stage, f"{prim_path}/Geom")
                child.GetSizeAttr().Set(1.0)
                child.AddScaleOp().Set(Gf.Vec3f(2.0 * hx, 2.0 * hy, 2.0 * hz))
                geom_prim = child.GetPrim()
            elif gtype == "cylinder":
                r, hz = size[0], size[1]
                child = UsdGeom.Cylinder.Define(self.stage, f"{prim_path}/Geom")
                child.GetAxisAttr().Set("Z")
                child.GetRadiusAttr().Set(r)
                child.GetHeightAttr().Set(2.0 * hz)
                geom_prim = child.GetPrim()
            elif gtype == "sphere":
                r = size[0]
                child = UsdGeom.Sphere.Define(self.stage, f"{prim_path}/Geom")
                child.GetRadiusAttr().Set(r)
                geom_prim = child.GetPrim()
            elif gtype == "capsule":
                r, hz = size[0], size[1]
                child = UsdGeom.Capsule.Define(self.stage, f"{prim_path}/Geom")
                child.GetAxisAttr().Set("Z")
                child.GetRadiusAttr().Set(r)
                child.GetHeightAttr().Set(2.0 * hz)
                geom_prim = child.GetPrim()
            elif gtype == "mesh":
                if not mesh_npz_path or not os.path.isfile(str(mesh_npz_path)):
                    raise FileNotFoundError(
                        f"Mesh asset NPZ not found for geom gid={gid}: {mesh_npz_path!r}"
                    )
                verts, faces, fv_uv = self._load_mesh_npz(str(mesh_npz_path))
                mesh = UsdGeom.Mesh.Define(self.stage, f"{prim_path}/Geom")
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
                mesh.CreateFaceVertexIndicesAttr(
                    Vt.IntArray.FromNumpy(faces.reshape(-1))
                )
                if fv_uv.size > 0 and tex_path is not None:
                    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                        "st",
                        Sdf.ValueTypeNames.TexCoord2fArray,
                        UsdGeom.Tokens.faceVarying,
                    )
                    pv.Set(Vt.Vec2fArray.FromNumpy(fv_uv))
                geom_prim = mesh.GetPrim()
            else:
                self.stage.RemovePrim(prim_path)
                continue

            mat = _create_pbr_material(
                self.stage,
                mat_path,
                rgba,
                texture_path=tex_path,
                roughness=0.45,
                metallic=0.05,
            )
            UsdShade.MaterialBindingAPI.Apply(geom_prim).Bind(
                mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            slot.geom_prims[gid] = xf_prim
            slot.geom_xform_ops[gid] = _get_or_create_transform_op(xf_prim)

        slot.scene_id = str(manifest["scene_id"])

    def _build_joint_targets(
        self,
        slot: _WorkcellSlot,
        arm_qpos: list[float],
        gripper_driver_rad: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(slot.joint_indices) == 0 and (
            len(slot.arm_indices) > 0 or slot.gripper_dof_map
        ):
            self._init_slot_joint_buffers(slot)
        n_arm = len(slot.arm_indices)
        if len(arm_qpos) != n_arm:
            raise ValueError(f"Expected {n_arm} arm joints, got {len(arm_qpos)}")
        drv_clamped = float(np.clip(float(gripper_driver_rad), 0.0, math.pi / 4.0))
        slot.joint_values[:n_arm] = arm_qpos
        if slot.gripper_scales.size:
            slot.joint_values[n_arm:] = slot.gripper_scales * drv_clamped
        return slot.joint_indices, slot.joint_values

    def _sync_slot_camera(
        self,
        slot: _WorkcellSlot,
        cam_slot: str,
        cam_cfg: dict[str, Any],
    ) -> bool:
        from pxr import UsdGeom

        cam, created = self._ensure_camera(slot, cam_slot)
        raw_pos = cam_cfg["pos"]
        raw_quat = cam_cfg["quat_wxyz"]
        pose_key = (
            float(raw_pos[0]),
            float(raw_pos[1]),
            float(raw_pos[2]),
            float(raw_quat[0]),
            float(raw_quat[1]),
            float(raw_quat[2]),
            float(raw_quat[3]),
        )
        if created or slot.cam_last_pose.get(cam_slot) != pose_key:
            pos = np.array(
                [pose_key[0] + slot.x_offset, pose_key[1], pose_key[2]],
                dtype=np.float64,
            )
            # Gate-1 Guardrail #1: ONLY Camera.set_world_pose adds slot.x_offset!
            quat_wxyz = np.array(pose_key[3:], dtype=np.float64)
            cam.set_world_pose(position=pos, orientation=quat_wxyz, camera_axes="usd")
            slot.cam_last_pose[cam_slot] = pose_key

        w = float(cam_cfg["width"])
        h = float(cam_cfg["height"])
        fx = float(cam_cfg["fx"])
        fy = float(cam_cfg["fy"])
        cx = float(cam_cfg["cx"])
        cy = float(cam_cfg["cy"])
        intr_key = (w, h, fx, fy, cx, cy)
        if created or slot.cam_last_intrinsics.get(cam_slot) != intr_key:
            prim = slot.cam_prims.get(cam_slot)
            if prim is None:
                prim = UsdGeom.Camera(self.stage.GetPrimAtPath(cam.prim_path))
                slot.cam_prims[cam_slot] = prim
            focal = CAMERA_FOCAL_LENGTH_MM
            prim.GetFocalLengthAttr().Set(focal)
            prim.GetHorizontalApertureAttr().Set(focal * w / fx)
            prim.GetVerticalApertureAttr().Set(focal * h / fy)
            prim.GetHorizontalApertureOffsetAttr().Set(focal * (0.5 * w - cx) / fx)
            prim.GetVerticalApertureOffsetAttr().Set(focal * (cy - 0.5 * h) / fy)
            slot.cam_last_intrinsics[cam_slot] = intr_key
        return created

    def _capture_camera_rgb(
        self,
        slot: _WorkcellSlot,
        cam_slot: str,
        req_width: int,
        req_height: int,
    ) -> np.ndarray:
        cam = slot.cameras[cam_slot]
        rgba = cam.get_rgba()
        if rgba is None or rgba.ndim != 3 or rgba.shape[-1] < 3:
            raise RuntimeError(
                f"Isaac Sim RTX returned empty frame for slot={slot.slot_idx} cam={cam_slot}"
            )
        rgb = rgba[:, :, :3]
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.shape[1] != req_width or rgb.shape[0] != req_height:
            from PIL import Image

            rgb = np.asarray(
                Image.fromarray(rgb).resize((req_width, req_height), Image.BILINEAR),
                dtype=np.uint8,
            )
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def render_batch(self, items: list[dict[str, Any]]) -> list[dict[str, np.ndarray]]:
        """Render a batch of FramePoseState requests in disjoint-slot waves."""
        if not items:
            return []

        # Partition requests into waves where each wave touches each local_slot at most once.
        waves: list[list[tuple[int, int, dict[str, Any]]]] = []
        wave_used_slots: list[set[int]] = []
        for orig_idx, item in enumerate(items):
            local_slot = int(
                item.get(
                    "local_slot",
                    int(item.get("slot_id", orig_idx)) % self.slots_per_worker,
                )
            )
            if not (0 <= local_slot < self.slots_per_worker):
                raise ValueError(
                    f"local_slot={local_slot} out of range [0, {self.slots_per_worker})"
                )
            placed = False
            for wave, used in zip(waves, wave_used_slots):
                if local_slot not in used:
                    wave.append((orig_idx, local_slot, item))
                    used.add(local_slot)
                    placed = True
                    break
            if not placed:
                waves.append([(orig_idx, local_slot, item)])
                wave_used_slots.append({local_slot})

        results: list[dict[str, np.ndarray] | None] = [None] * len(items)

        for wave in waves:
            any_scene_switched = False
            lazy_cam_created = False
            updated_joints: list[tuple[_WorkcellSlot, np.ndarray, np.ndarray]] = []
            any_cameras = any(bool(item.get("cameras")) for _, _, item in wave)

            for _, local_slot, item in wave:
                slot = self.slots[local_slot]
                scene_id = str(item["scene_id"])
                manifest = item.get("scene_manifest")
                if manifest is not None:
                    self._cache_manifest(scene_id, manifest)

                if slot.scene_id != scene_id:
                    resolved_manifest = manifest
                    if resolved_manifest is None:
                        resolved_manifest = self._manifest_cache.get(scene_id)
                        if resolved_manifest is not None:
                            self._manifest_cache.move_to_end(scene_id)
                    if resolved_manifest is None:
                        raise KeyError(
                            f"Missing scene_manifest for scene_id={scene_id!r} on local_slot={local_slot}"
                        )
                    self._rebuild_slot_scene(slot, resolved_manifest)
                    any_scene_switched = True

                if not any_cameras:
                    continue

                # Stage joint positions + zero velocities before the single wave physics flush.
                indices, values = self._build_joint_targets(
                    slot,
                    item["arm_qpos"],
                    float(item["gripper_driver_rad"]),
                )
                slot.robot.set_joint_positions(values, joint_indices=indices)
                slot.robot.set_joint_velocities(slot.joint_zeros, joint_indices=indices)
                updated_joints.append((slot, indices, values))

                # Update visual geom local poses directly from MuJoCo (NO +x_offset!).
                for pose_entry in item.get("geom_poses", ()):
                    gid = int(pose_entry[0])
                    op = slot.geom_xform_ops.get(gid)
                    if op is None:
                        prim = slot.geom_prims.get(gid)
                        if prim is None:
                            continue
                        op = _get_or_create_transform_op(prim)
                        slot.geom_xform_ops[gid] = op
                    pos = np.asarray(pose_entry[1], dtype=np.float64)
                    rot = np.asarray(pose_entry[2], dtype=np.float64).reshape(3, 3)
                    _set_transform_op_pose(op, pos, rot)

                # Sync requested cameras for this slot.
                for cam_slot, cam_cfg in item.get("cameras", {}).items():
                    created = self._sync_slot_camera(slot, str(cam_slot), cam_cfg)
                    if created:
                        lazy_cam_created = True

            if not any_cameras:
                for orig_idx, _, _ in wave:
                    results[orig_idx] = {}
                continue

            # Single kinematic PhysX flush for all updated slots in this wave.
            self.world.step(render=False)

            # Re-pin exact joint positions so PhysX drives cannot drift from MuJoCo.
            for slot, indices, values in updated_joints:
                slot.robot.set_joint_positions(values, joint_indices=indices)
                slot.robot.set_joint_velocities(slot.joint_zeros, joint_indices=indices)

            # Isaac Sim 4.5 Camera/Replicator rgb annotator has a 3-tick pipeline depth
            # (USD write -> Hydra sync -> RTX render -> annotator readback). With FXAA/none
            # (no temporal ring), 3 ticks synchronously flushes the exact current pose/scene
            # (4 ticks on lazy camera creation). Explicit DLAA keeps a multi-frame temporal
            # history across multi-camera slots and requires extra ticks to flush ghosting.
            n_renders = _compute_render_ticks(
                self.aa_mode,
                any_scene_switched=any_scene_switched,
                lazy_cam_created=lazy_cam_created,
            )
            for _ in range(n_renders):
                self.world.render()

            for orig_idx, local_slot, item in wave:
                slot = self.slots[local_slot]
                frames: dict[str, np.ndarray] = {}
                for cam_slot, cam_cfg in item.get("cameras", {}).items():
                    req_w = int(cam_cfg.get("width", self.render_size[0]))
                    req_h = int(cam_cfg.get("height", self.render_size[1]))
                    frames[str(cam_slot)] = self._capture_camera_rgb(
                        slot, str(cam_slot), req_w, req_h
                    )
                results[orig_idx] = frames

        return [res if res is not None else {} for res in results]


def _validate_transport_args(socket_addr: str, tcp_host: str, tcp_port: int) -> None:
    """Validate that exactly one of UDS (--socket-addr) or TCP (--tcp-host + --tcp-port) is set."""
    port = int(tcp_port)
    if port < 0 or port > 65535:
        raise ValueError(f"--tcp-port must be in [0, 65535], got {tcp_port}")
    use_uds = bool(socket_addr)
    use_tcp = port > 0
    if use_uds == use_tcp:
        raise ValueError(
            "Exactly one of --socket-addr or (--tcp-host + --tcp-port > 0) must be specified "
            f"(got socket_addr={socket_addr!r}, tcp_host={tcp_host!r}, tcp_port={tcp_port!r})"
        )
    if use_tcp and not str(tcp_host).strip():
        raise ValueError("--tcp-host must be non-empty when --tcp-port > 0")


def _start_stdin_eof_watchdog(
    shutdown_event: threading.Event,
    eof_callbacks: list[Callable[[], None]],
    callbacks_lock: threading.Lock,
    grace_s: float = 3.0,
) -> threading.Thread:
    """Start a daemon thread that shuts down the server when stdin reaches EOF."""

    def _watch() -> None:
        try:
            stdin_buf = sys.stdin.buffer
            while True:
                chunk = stdin_buf.read(1)
                if not chunk:
                    break
        except Exception:
            pass
        shutdown_event.set()
        with callbacks_lock:
            callbacks = list(eof_callbacks)
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass
        time.sleep(max(0.0, float(grace_s)))
        os._exit(0)

    thread = threading.Thread(target=_watch, name="stdin_eof_watchdog", daemon=True)
    thread.start()
    return thread


def _serve_forever(
    renderer: MultiSlotIsaacRtxRenderer,
    socket_addr: str = "",
    *,
    tcp_host: str = "",
    tcp_port: int = 0,
    exit_on_stdin_eof: bool = False,
    shutdown_event: threading.Event | None = None,
    eof_callbacks: list[Callable[[], None]] | None = None,
    callbacks_lock: threading.Lock | None = None,
) -> None:
    _validate_transport_args(socket_addr, tcp_host, tcp_port)

    if shutdown_event is None:
        shutdown_event = threading.Event()
    if callbacks_lock is None:
        callbacks_lock = threading.Lock()
    if eof_callbacks is None:
        eof_callbacks = []
        if exit_on_stdin_eof:
            _start_stdin_eof_watchdog(shutdown_event, eof_callbacks, callbacks_lock)

    if shutdown_event.is_set():
        return

    use_tcp = int(tcp_port) > 0
    is_abstract = (not use_tcp) and socket_addr.startswith("\0")
    if use_tcp:
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    else:
        if not is_abstract:
            sock_path = Path(socket_addr)
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()
        server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

    conn_lock = threading.Lock()
    active_conn: list[socket.socket | None] = [None]

    def _unblock_sockets() -> None:
        with conn_lock:
            conn_ref = active_conn[0]
        if conn_ref is not None:
            try:
                conn_ref.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn_ref.close()
            except OSError:
                pass
        try:
            server_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            server_sock.close()
        except OSError:
            pass

    with callbacks_lock:
        eof_callbacks.append(_unblock_sockets)

    try:
        if shutdown_event.is_set():
            return
        if use_tcp:
            server_sock.bind((str(tcp_host).strip(), int(tcp_port)))
        else:
            server_sock.bind(socket_addr)
        server_sock.listen(8)
        server_sock.settimeout(0.5)

        shutdown_requested = False
        while not shutdown_requested and not shutdown_event.is_set():
            try:
                conn, _ = server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if shutdown_event.is_set():
                    break
                raise
            conn.settimeout(None)
            if use_tcp:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with conn_lock:
                active_conn[0] = conn
            try:
                with conn:
                    while not shutdown_requested and not shutdown_event.is_set():
                        try:
                            header, _ = recv_message(conn)
                        except (ConnectionError, OSError):
                            break
                        op = str(header.get("op", ""))
                        if op == "ping":
                            reply: dict[str, Any] = {
                                "status": "ok",
                                "protocol_version": PROTOCOL_VERSION,
                                "slots_per_worker": renderer.slots_per_worker,
                                "aa_mode": renderer.aa_mode,
                                "render_size": list(renderer.render_size),
                                "pid": os.getpid(),
                                "pgid": os.getpgrp(),
                            }
                            probe_path = header.get("asset_probe_path")
                            if probe_path is not None:
                                reply["probe_ok"] = os.path.isfile(str(probe_path))
                            try:
                                send_message(conn, reply)
                            except (BrokenPipeError, ConnectionError, OSError):
                                break
                        elif op == "render_batch":
                            try:
                                items = header.get("items", [])
                                batch_frames = renderer.render_batch(items)
                                items_meta, payload = pack_rgb_batch(batch_frames)
                            except Exception as exc:
                                tb = traceback.format_exc()
                                print(tb, file=sys.stderr, flush=True)
                                try:
                                    send_message(
                                        conn,
                                        {
                                            "status": "error",
                                            "error": f"{type(exc).__name__}: {exc}",
                                            "traceback": tb,
                                        },
                                    )
                                except (BrokenPipeError, ConnectionError, OSError):
                                    break
                            else:
                                try:
                                    send_message(
                                        conn,
                                        {"status": "ok", "items_meta": items_meta},
                                        payload,
                                    )
                                except (BrokenPipeError, ConnectionError, OSError):
                                    break
                        elif op == "shutdown":
                            try:
                                send_message(conn, {"status": "ok"})
                            except (BrokenPipeError, ConnectionError, OSError):
                                pass
                            shutdown_requested = True
                        else:
                            try:
                                send_message(
                                    conn,
                                    {"status": "error", "error": f"Unknown op: {op!r}"},
                                )
                            except (BrokenPipeError, ConnectionError, OSError):
                                break
            finally:
                with conn_lock:
                    if active_conn[0] is conn:
                        active_conn[0] = None
    finally:
        with callbacks_lock:
            try:
                eof_callbacks.remove(_unblock_sockets)
            except ValueError:
                pass
        try:
            server_sock.close()
        except OSError:
            pass
        if (
            (not use_tcp)
            and (not is_abstract)
            and socket_addr
            and os.path.exists(socket_addr)
        ):
            try:
                os.unlink(socket_addr)
            except OSError:
                pass


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Multi-slot Isaac Sim 4.5 RTX renderer server."
    )
    parser.add_argument("--socket-addr", default="", type=str)
    parser.add_argument("--tcp-host", default="", type=str)
    parser.add_argument("--tcp-port", type=int, default=0)
    parser.add_argument("--exit-on-stdin-eof", action="store_true")
    parser.add_argument("--phys-gpu-id", type=int, default=0)
    parser.add_argument("--workcell-usd", required=True, type=Path)
    parser.add_argument("--robot-usd-dir", required=True, type=Path)
    parser.add_argument("--render-width", type=int, default=624)
    parser.add_argument("--render-height", type=int, default=352)
    parser.add_argument("--slots-per-worker", type=int, default=4)
    parser.add_argument("--aa-mode", choices=("dlaa", "fxaa", "none"), default="fxaa")
    parser.add_argument("--portable-root", type=str, default="")
    return parser.parse_known_args()


def main() -> None:
    args, kit_args = _parse_args()
    _validate_transport_args(args.socket_addr, args.tcp_host, args.tcp_port)

    shutdown_event = threading.Event()
    eof_callbacks: list[Callable[[], None]] = []
    callbacks_lock = threading.Lock()
    if args.exit_on_stdin_eof:
        _start_stdin_eof_watchdog(shutdown_event, eof_callbacks, callbacks_lock)

    # Sanitize sys.argv before SimulationApp initializes Kit so custom server CLI flags
    # do not leak into Kit while --portable-root is explicitly forwarded to Kit.
    new_argv = [sys.argv[0]]
    if args.portable_root:
        Path(args.portable_root).mkdir(parents=True, exist_ok=True)
        new_argv.extend(["--portable-root", str(args.portable_root)])
    new_argv.extend(kit_args)
    sys.argv = new_argv

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": int(args.phys_gpu_id),
            "physics_gpu": 0,
            "multi_gpu": False,
            "max_gpu_count": 1,
            "renderer": "RayTracedLighting",
        }
    )
    try:
        if shutdown_event.is_set():
            return
        renderer = MultiSlotIsaacRtxRenderer(
            workcell_usd=args.workcell_usd,
            robot_usd_dir=args.robot_usd_dir,
            render_size=(args.render_width, args.render_height),
            slots_per_worker=args.slots_per_worker,
            aa_mode=args.aa_mode,
        )
        socket_addr = (
            decode_cli_socket_address(args.socket_addr) if args.socket_addr else ""
        )
        _serve_forever(
            renderer,
            socket_addr,
            tcp_host=args.tcp_host,
            tcp_port=args.tcp_port,
            exit_on_stdin_eof=args.exit_on_stdin_eof,
            shutdown_event=shutdown_event,
            eof_callbacks=eof_callbacks,
            callbacks_lock=callbacks_lock,
        )
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
