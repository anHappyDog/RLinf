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

"""Reusable geometry and target-channel tensor utilities for Geo-DiT."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

REL_DEPTH_CLIP = 4.0
DEFAULT_JITTER_PX = 25.0
DEFAULT_SCALE_JITTER = (0.75, 1.35)
DEFAULT_BLUR_PROB = 0.10
DEFAULT_DROP_PROB = 0.05
_REF_WIDTH = 640.0
_REF_HEIGHT = 360.0


def dequantize_geo_i8(arr_i8: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Dequantize int8 geometry tensor ``[..., C, H, W]`` (C=4 or C=5) to float32."""
    x = torch.as_tensor(arr_i8, dtype=torch.float32)
    if x.ndim < 3 or x.shape[-3] not in (4, 5):
        raise ValueError(
            f"Expected geometry tensor [..., C, H, W] with C in (4, 5), got {tuple(x.shape)}"
        )
    normal = x[..., :3, :, :] / 127.0
    rel_depth = x[..., 3:4, :, :] * (REL_DEPTH_CLIP / 127.0)
    if x.shape[-3] == 5:
        edge = x[..., 4:5, :, :] / 127.0
        return torch.cat((normal, rel_depth, edge), dim=-3)
    return torch.cat((normal, rel_depth), dim=-3)


def quantize_geo_i8(geo: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Quantize float geometry tensor ``[..., C, H, W]`` (C=4 or C=5) to int8."""
    x = torch.as_tensor(geo, dtype=torch.float32)
    if x.ndim < 3 or x.shape[-3] not in (4, 5):
        raise ValueError(
            f"Expected geometry tensor [..., C, H, W] with C in (4, 5), got {tuple(x.shape)}"
        )
    normal = torch.round(x[..., :3, :, :].clamp(-1.0, 1.0) * 127.0)
    rel_depth = torch.round(
        x[..., 3:4, :, :].clamp(-REL_DEPTH_CLIP, REL_DEPTH_CLIP)
        * (127.0 / REL_DEPTH_CLIP)
    )
    parts = [normal, rel_depth]
    if x.shape[-3] == 5:
        parts.append(torch.round(x[..., 4:5, :, :].clamp(-1.0, 1.0) * 127.0))
    return torch.cat(parts, dim=-3).to(torch.int8)


def _to_b1hw(tensor: torch.Tensor | np.ndarray, name: str) -> tuple[torch.Tensor, bool]:
    t = torch.as_tensor(tensor, dtype=torch.float32)
    if t.ndim == 2:
        return t.unsqueeze(0).unsqueeze(0), True
    if t.ndim == 3:
        if t.shape[0] == 1:
            return t.unsqueeze(0), True
        return t.unsqueeze(1), False
    if t.ndim == 4 and t.shape[1] == 1:
        return t, False
    raise ValueError(
        f"Expected {name} shape [H, W], [B, H, W], or [B, 1, H, W], got {tuple(t.shape)}"
    )


def _to_b3hw(
    normal: torch.Tensor | np.ndarray, hw: tuple[int, int], unbatched: bool
) -> torch.Tensor:
    n = torch.as_tensor(normal, dtype=torch.float32)
    if unbatched:
        if n.ndim != 3:
            raise ValueError(
                f"Expected unbatched normal [H, W, 3] or [3, H, W], got {tuple(n.shape)}"
            )
        if n.shape[:2] == hw and n.shape[2] == 3:
            return n.permute(2, 0, 1).unsqueeze(0)
        if n.shape[0] == 3 and n.shape[1:] == hw:
            return n.unsqueeze(0)
        raise ValueError(
            f"Normal shape {tuple(n.shape)} does not match depth spatial size {hw}"
        )
    if n.ndim != 4:
        raise ValueError(
            f"Expected batched normal [B, H, W, 3] or [B, 3, H, W], got {tuple(n.shape)}"
        )
    if n.shape[1:3] == hw and n.shape[3] == 3:
        return n.permute(0, 3, 1, 2)
    if n.shape[1] == 3 and n.shape[2:] == hw:
        return n
    raise ValueError(
        f"Normal shape {tuple(n.shape)} does not match depth spatial size {hw}"
    )


def compute_rel_depth_and_normal(
    depth: torch.Tensor | np.ndarray,
    normal: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    out_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Postprocess MoGe-2 depth/normal into unit normals and clipped log-MAD relative depth.

    Returns:
        ``(normal_out, rel_depth)`` as float32 tensors of shape ``[3, H_out, W_out]``
        and ``[1, H_out, W_out]`` for single-frame inputs, or ``[B, 3, H_out, W_out]``
        and ``[B, 1, H_out, W_out]`` for batched inputs.
    """
    depth_b, unbatched = _to_b1hw(depth, "depth")
    mask_b, _ = _to_b1hw(mask, "mask")
    hw = (int(depth_b.shape[-2]), int(depth_b.shape[-1]))
    if mask_b.shape != depth_b.shape:
        raise ValueError(
            f"Mask shape {tuple(mask_b.shape)} does not match depth shape {tuple(depth_b.shape)}"
        )
    normal_b = _to_b3hw(normal, hw, unbatched).to(device=depth_b.device)
    mask_b = mask_b.to(device=depth_b.device)
    out_size = (int(out_hw[0]), int(out_hw[1]))

    valid = (mask_b > 0.5) & torch.isfinite(depth_b) & (depth_b > 0.0)
    safe_depth = torch.where(valid, depth_b, torch.ones_like(depth_b)).clamp_min(1e-4)
    log_d = torch.where(valid, torch.log(safe_depth), torch.zeros_like(safe_depth))
    if hw != out_size:
        m_f = valid.float()
        m_ds = F.interpolate(m_f, size=out_size, mode="bilinear", align_corners=False)
        log_d = F.interpolate(
            log_d * m_f, size=out_size, mode="bilinear", align_corners=False
        ) / m_ds.clamp_min(1e-6)
        valid = m_ds > 0.5

    rel_list = []
    for b in range(log_d.shape[0]):
        v_b = valid[b]
        vals = log_d[b][v_b]
        if vals.numel() > 0:
            med = vals.median()
            mad = (vals - med).abs().median()
            rel = ((log_d[b] - med) / (mad + 1e-4)).clamp(
                -REL_DEPTH_CLIP, REL_DEPTH_CLIP
            )
            rel = torch.where(v_b, rel, torch.zeros_like(rel))
        else:
            rel = torch.zeros_like(log_d[b])
        rel_list.append(rel)
    rel_depth = torch.stack(rel_list, dim=0)

    normal_clean = torch.nan_to_num(normal_b, nan=0.0, posinf=0.0, neginf=0.0)
    if hw != out_size:
        normal_clean = F.interpolate(
            normal_clean, size=out_size, mode="bilinear", align_corners=False
        )
    norm = normal_clean.norm(dim=1, keepdim=True)
    normal_out = torch.where(
        norm > 1e-6, normal_clean / norm.clamp_min(1e-6), torch.zeros_like(normal_clean)
    )

    if unbatched:
        return normal_out[0], rel_depth[0]
    return normal_out, rel_depth


def compute_lighting_invariant_edge(
    rgb_hwc: torch.Tensor | np.ndarray,
    out_hw: tuple[int, int],
) -> torch.Tensor:
    """Compute lighting-invariant Sobel edge map normalized by per-frame p95 into ``[-1, 1]``."""
    rgb = torch.as_tensor(rgb_hwc, dtype=torch.float32)
    unbatched = rgb.ndim == 3
    if unbatched:
        if rgb.shape[-1] != 3:
            raise ValueError(f"Expected rgb_hwc [H, W, 3], got {tuple(rgb.shape)}")
        rgb = rgb.unsqueeze(0)
    elif rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected rgb_hwc [B, H, W, 3], got {tuple(rgb.shape)}")

    gray = (
        0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]
    ).unsqueeze(1)
    out_size = (int(out_hw[0]), int(out_hw[1]))
    if tuple(gray.shape[-2:]) != out_size:
        gray = F.interpolate(gray, size=out_size, mode="bilinear", align_corners=False)

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    mag = torch.hypot(F.conv2d(padded, kx), F.conv2d(padded, ky))

    p95 = torch.quantile(mag.flatten(1), 0.95, dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
    edge = (mag / p95).clamp(0.0, 1.0) * 2.0 - 1.0
    return edge[0] if unbatched else edge


def _resolve_scale_bounds(
    scale_jitter: float | tuple[float, float], augment: bool
) -> tuple[float, float] | None:
    if isinstance(scale_jitter, tuple):
        lo, hi = float(scale_jitter[0]), float(scale_jitter[1])
        if lo <= 0.0 or hi < lo:
            raise ValueError(f"Expected 0 < scale_lo <= scale_hi, got {(lo, hi)}")
        return (lo, hi)
    val = float(scale_jitter)
    if val < 0.0:
        raise ValueError(f"Expected non-negative scale_jitter, got {val}")
    if val > 0.0:
        return (max(0.1, 1.0 - val), 1.0 + val)
    return DEFAULT_SCALE_JITTER if augment else None


def _resolve_bbox_pixels(
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    h: int,
    w: int,
    *,
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float, float, float] | None:
    """Resolve (possibly augmented) bbox to ``(px1, py1, px2, py2, sigma)`` or ``None``."""
    if bbox_xyxy is None:
        return None
    box = np.asarray(bbox_xyxy, dtype=np.float64).reshape(-1)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if x2 <= x1 or y2 <= y1:
        return None

    eff_jitter = (
        DEFAULT_JITTER_PX if (augment and jitter_px == 0.0) else float(jitter_px)
    )
    eff_scale = _resolve_scale_bounds(scale_jitter, augment)
    eff_blur = DEFAULT_BLUR_PROB if (augment and blur_prob == 0.0) else float(blur_prob)
    eff_drop = DEFAULT_DROP_PROB if (augment and drop_prob == 0.0) else float(drop_prob)
    gen = rng if rng is not None else np.random.default_rng()

    if eff_drop > 0.0 and float(gen.random()) < eff_drop:
        return None

    cx = 0.5 * (x1 + x2) * w
    cy = 0.5 * (y1 + y2) * h
    bw = (x2 - x1) * w
    bh = (y2 - y1) * h

    if eff_jitter > 0.0:
        cx += float(gen.uniform(-eff_jitter, eff_jitter)) * (w / _REF_WIDTH)
        cy += float(gen.uniform(-eff_jitter, eff_jitter)) * (h / _REF_HEIGHT)
    if eff_scale is not None:
        bw = max(bw * float(gen.uniform(eff_scale[0], eff_scale[1])), 1.0)
        bh = max(bh * float(gen.uniform(eff_scale[0], eff_scale[1])), 1.0)

    px1 = max(0.0, cx - 0.5 * bw)
    px2 = min(float(w), cx + 0.5 * bw)
    py1 = max(0.0, cy - 0.5 * bh)
    py2 = min(float(h), cy + 0.5 * bh)
    if px2 <= px1 + 1e-4 or py2 <= py1 + 1e-4:
        return None

    soft = eff_blur > 0.0 and float(gen.random()) < eff_blur
    sigma = max(3.0, 0.08 * min(h, w)) if soft else max(1.0, 0.02 * min(h, w))
    return (px1, py1, px2, py2, sigma)


def build_ext_target_channels(
    normal: torch.Tensor | np.ndarray,
    rel_depth: torch.Tensor | np.ndarray,
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    *,
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Build ``ext_geo = cat([normal, rel_depth, depth_diff, target_mask], dim=0)`` ``[6, H, W]``.

    When ``augment=True``, applies Brain error augmentation defaults unless overridden:
    center shift ``±25 px`` (scaled by ``W/640, H/360``), scale jitter ``0.75x-1.35x``,
    10% Gaussian softness, and 5% full box dropout.
    """
    norm_t = torch.as_tensor(normal, dtype=torch.float32)
    depth_t = torch.as_tensor(rel_depth, dtype=torch.float32)
    if depth_t.ndim == 2:
        depth_t = depth_t.unsqueeze(0)
    if norm_t.ndim != 3 or norm_t.shape[0] != 3:
        raise ValueError(f"Expected normal [3, H, W], got {tuple(norm_t.shape)}")
    if (
        depth_t.ndim != 3
        or depth_t.shape[0] != 1
        or depth_t.shape[1:] != norm_t.shape[1:]
    ):
        raise ValueError(
            f"Expected rel_depth [1, H, W] matching normal {tuple(norm_t.shape)}, got {tuple(depth_t.shape)}"
        )
    _, h, w = depth_t.shape
    norm_t = norm_t.to(device=depth_t.device)
    zeros = torch.zeros_like(depth_t)

    def _assemble(diff: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.cat((norm_t, depth_t, diff, mask), dim=0)

    resolved = _resolve_bbox_pixels(
        bbox_xyxy,
        h,
        w,
        augment=augment,
        jitter_px=jitter_px,
        scale_jitter=scale_jitter,
        blur_prob=blur_prob,
        drop_prob=drop_prob,
        rng=rng,
    )
    if resolved is None:
        return _assemble(zeros, zeros)

    px1, py1, px2, py2, sigma = resolved
    ys = torch.arange(h, device=depth_t.device, dtype=torch.float32).view(h, 1) + 0.5
    xs = torch.arange(w, device=depth_t.device, dtype=torch.float32).view(1, w) + 0.5
    dx_out = (px1 - xs).clamp_min(0.0) + (xs - px2).clamp_min(0.0)
    dy_out = (py1 - ys).clamp_min(0.0) + (ys - py2).clamp_min(0.0)
    dist = torch.sqrt(dx_out * dx_out + dy_out * dy_out)
    target_mask = torch.exp(-0.5 * (dist / sigma).pow(2)).unsqueeze(0)

    inside = target_mask > 0.5
    if not bool(inside.any()):
        return _assemble(zeros, zeros)
    target_med = depth_t[inside].median()
    depth_diff = (depth_t - target_med).clamp(-REL_DEPTH_CLIP, REL_DEPTH_CLIP)
    return _assemble(depth_diff, target_mask)


def normalize_ext_rgb_to_geo(
    rgb: torch.Tensor | np.ndarray,
    out_hw: tuple[int, int],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Normalize uint8 RGB ``[3, H, W]`` or ``[H, W, 3]`` into ``[-1, 1]`` float32 at ``out_hw``."""
    if isinstance(rgb, np.ndarray):
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB array, got dtype={rgb.dtype}")
        t = torch.from_numpy(np.ascontiguousarray(rgb))
    elif isinstance(rgb, torch.Tensor):
        if rgb.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 RGB tensor, got dtype={rgb.dtype}")
        t = rgb
    else:
        raise ValueError(f"Expected uint8 ndarray or Tensor, got {type(rgb).__name__}")
    if device is not None:
        t = t.to(device=device)
    if t.ndim != 3:
        raise ValueError(
            f"Expected 3D RGB [3, H, W] or [H, W, 3], got {tuple(t.shape)}"
        )
    if t.shape[0] == 3 and t.shape[2] != 3:
        chw = t
    elif t.shape[2] == 3 and t.shape[0] != 3:
        chw = t.permute(2, 0, 1)
    elif t.shape[0] == 3:
        chw = t
    else:
        raise ValueError(f"Expected 3 RGB channels in dim 0 or 2, got {tuple(t.shape)}")
    target_hw = (int(out_hw[0]), int(out_hw[1]))
    if target_hw[0] <= 0 or target_hw[1] <= 0:
        raise ValueError(f"Expected positive out_hw (H, W), got {target_hw}")
    x = chw.to(dtype=torch.float32) / 127.5 - 1.0
    if tuple(x.shape[-2:]) != target_hw:
        x = F.interpolate(
            x.unsqueeze(0),
            size=target_hw,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
    return x.clamp(-1.0, 1.0)


def render_target_mask_channels(
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    out_hw: tuple[int, int],
    *,
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Render 2ch pure-2D target bbox mask ``[2, H, W]`` without depth.

    Channel 0 is the soft-edge box support mask (matching ``build_ext_target_channels``);
    channel 1 is an anisotropic Gaussian centered at the box centroid. Both channels
    are zero when ``bbox_xyxy`` is missing, invalid, or dropped.
    """
    h, w = int(out_hw[0]), int(out_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Expected positive out_hw (H, W), got {(h, w)}")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    resolved = _resolve_bbox_pixels(
        bbox_xyxy,
        h,
        w,
        augment=augment,
        jitter_px=jitter_px,
        scale_jitter=scale_jitter,
        blur_prob=blur_prob,
        drop_prob=drop_prob,
        rng=rng,
    )
    if resolved is None:
        return torch.zeros((2, h, w), device=dev, dtype=torch.float32)

    px1, py1, px2, py2, sigma = resolved
    ys = torch.arange(h, device=dev, dtype=torch.float32).view(h, 1) + 0.5
    xs = torch.arange(w, device=dev, dtype=torch.float32).view(1, w) + 0.5
    dx_out = (px1 - xs).clamp_min(0.0) + (xs - px2).clamp_min(0.0)
    dy_out = (py1 - ys).clamp_min(0.0) + (ys - py2).clamp_min(0.0)
    dist = torch.sqrt(dx_out * dx_out + dy_out * dy_out)
    box_mask = torch.exp(-0.5 * (dist / sigma).pow(2))

    cx = 0.5 * (px1 + px2)
    cy = 0.5 * (py1 + py2)
    sx = max(0.25 * (px2 - px1), 1.0)
    sy = max(0.25 * (py2 - py1), 1.0)
    center_gauss = torch.exp(-0.5 * (((xs - cx) / sx).pow(2) + ((ys - cy) / sy).pow(2)))
    return torch.stack((box_mask, center_gauss), dim=0)


def _extract_rot3x3(
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    mat = torch.as_tensor(cam2base_cv, dtype=torch.float32)
    if device is not None:
        mat = mat.to(device=device)
    if mat.ndim != 2 or mat.shape not in ((3, 3), (4, 4)):
        raise ValueError(
            f"Expected cam2base_cv shape (3, 3) or (4, 4), got {tuple(mat.shape)}"
        )
    if not torch.isfinite(mat).all():
        raise ValueError("cam2base_cv contains non-finite values")
    return mat[:3, :3]


def compute_robot_frame_rays(
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    out_hw: tuple[int, int],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute per-pixel unit viewing rays ``[3, H_out, W_out]`` in Robot Base Frame."""
    rot = _extract_rot3x3(cam2base_cv, device=device)
    if isinstance(intrinsics, torch.Tensor):
        intr = intrinsics.detach().cpu().to(dtype=torch.float64).numpy().reshape(-1)
    else:
        intr = np.asarray(intrinsics, dtype=np.float64).reshape(-1)
    if intr.shape != (4,) or not np.isfinite(intr).all():
        raise ValueError(
            f"Expected intrinsics (fx, fy, cx, cy), got shape {intr.shape}"
        )
    fx, fy, cx, cy = (float(v) for v in intr)
    w_cal, h_cal = float(calib_size[0]), float(calib_size[1])
    h_out, w_out = int(out_hw[0]), int(out_hw[1])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Expected positive focal lengths, got fx={fx}, fy={fy}")
    if w_cal <= 0.0 or h_cal <= 0.0:
        raise ValueError(f"Expected positive calib_size (W, H), got {(w_cal, h_cal)}")
    if h_out <= 0 or w_out <= 0:
        raise ValueError(f"Expected positive out_hw (H, W), got {(h_out, w_out)}")

    sx = float(w_out) / w_cal
    sy = float(h_out) / h_cal
    fx_s = fx * sx
    fy_s = fy * sy
    cx_s = cx * sx
    cy_s = cy * sy

    dev = rot.device
    u = torch.arange(w_out, device=dev, dtype=torch.float32) + 0.5
    v = torch.arange(h_out, device=dev, dtype=torch.float32) + 0.5
    x_cam = ((u - cx_s) / fx_s).view(1, w_out).expand(h_out, w_out)
    y_cam = ((v - cy_s) / fy_s).view(h_out, 1).expand(h_out, w_out)
    z_cam = torch.ones((h_out, w_out), device=dev, dtype=torch.float32)
    d_cam = F.normalize(torch.stack((x_cam, y_cam, z_cam), dim=0), dim=0)
    ray_base = torch.einsum("ij,jhw->ihw", rot, d_cam)
    return F.normalize(ray_base, dim=0)


def _validate_and_rotate_normals(
    normal_cam: torch.Tensor | np.ndarray,
    rel_depth: torch.Tensor | np.ndarray,
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    norm_t = torch.as_tensor(normal_cam, dtype=torch.float32)
    depth_t = torch.as_tensor(rel_depth, dtype=torch.float32)
    if depth_t.ndim == 2:
        depth_t = depth_t.unsqueeze(0)
    if norm_t.ndim != 3 or norm_t.shape[0] != 3:
        raise ValueError(f"Expected normal_cam [3, H, W], got {tuple(norm_t.shape)}")
    if (
        depth_t.ndim != 3
        or depth_t.shape[0] != 1
        or depth_t.shape[1:] != norm_t.shape[1:]
    ):
        raise ValueError(
            f"Expected rel_depth [1, H, W] matching normal_cam {tuple(norm_t.shape)}, "
            f"got {tuple(depth_t.shape)}"
        )
    norm_t = norm_t.to(device=depth_t.device)
    rot = _extract_rot3x3(cam2base_cv, device=depth_t.device)
    n_rot = torch.einsum("ij,jhw->ihw", rot, norm_t)
    valid = norm_t.norm(dim=0, keepdim=True) > 1e-6
    n_norm = n_rot.norm(dim=0, keepdim=True)
    n_base = torch.where(
        valid & (n_norm > 1e-6),
        n_rot / n_norm.clamp_min(1e-6),
        torch.zeros_like(n_rot),
    )
    return n_base, depth_t


def transform_ext_geo_to_robot_frame(
    normal_cam: torch.Tensor | np.ndarray,
    rel_depth: torch.Tensor | np.ndarray,
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    *,
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Build 9ch canonical Robot-Base-Frame ``ext_geo`` ``[9, H, W]``.

    Channel layout: ``[n_base(0:3), rel_depth(3), depth_diff(4), target_mask(5), ray_base(6:9)]``.
    """
    n_base, depth_t = _validate_and_rotate_normals(normal_cam, rel_depth, cam2base_cv)
    ext6 = build_ext_target_channels(
        n_base,
        depth_t,
        bbox_xyxy,
        augment=augment,
        jitter_px=jitter_px,
        scale_jitter=scale_jitter,
        blur_prob=blur_prob,
        drop_prob=drop_prob,
        rng=rng,
    )
    _, h, w = depth_t.shape
    ray_base = compute_robot_frame_rays(
        cam2base_cv, intrinsics, calib_size, (h, w), device=depth_t.device
    )
    return torch.cat((ext6, ray_base), dim=0)


def compute_ee_plucker_rays(
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    out_hw: tuple[int, int],
    ee_pos_base: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-pixel unit rays and EE-centric Plucker perpendicular vectors.

    Returns:
        ``(ray_base, d_perp_ee)`` each ``[3, H_out, W_out]`` float32 in Robot Base Frame.
        ``d_perp_ee`` is the exact signed metric vector from ``ee_pos_base`` to the
        closest point on each pixel's 3D ray (3D translation-invariant).
    """
    mat64 = torch.as_tensor(cam2base_cv, dtype=torch.float64)
    if mat64.ndim != 2 or mat64.shape != (4, 4):
        raise ValueError(f"Expected cam2base_cv shape (4, 4), got {tuple(mat64.shape)}")
    if not torch.isfinite(mat64).all():
        raise ValueError("cam2base_cv contains non-finite values")
    ee64 = torch.as_tensor(ee_pos_base, dtype=torch.float64)
    if ee64.ndim != 1 or ee64.shape != (3,):
        raise ValueError(f"Expected ee_pos_base shape (3,), got {tuple(ee64.shape)}")
    if not torch.isfinite(ee64).all():
        raise ValueError("ee_pos_base contains non-finite values")

    ray_base = compute_robot_frame_rays(
        mat64, intrinsics, calib_size, out_hw, device=device
    )
    # Subtract camera origin and EE position in float64 for exact translation invariance.
    o_ee = (
        (mat64[:3, 3].to(device=ee64.device) - ee64)
        .to(device=ray_base.device, dtype=torch.float32)
        .view(3, 1, 1)
    )
    d_perp_ee = o_ee - (o_ee * ray_base).sum(dim=0, keepdim=True) * ray_base
    return ray_base, d_perp_ee


def transform_ext_geo_to_ee_plucker(
    normal_cam: torch.Tensor | np.ndarray,
    rel_depth: torch.Tensor | np.ndarray,
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    *,
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    ee_pos_base: Sequence[float] | np.ndarray | torch.Tensor,
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Build 12ch EE-centric Plucker ``ext_geo`` ``[12, H, W]``.

    Channel layout:
    ``[n_base(0:3), rel_depth(3), depth_diff(4), target_mask(5), ray_base(6:9), d_perp_ee(9:12)]``.
    """
    n_base, depth_t = _validate_and_rotate_normals(normal_cam, rel_depth, cam2base_cv)
    ext6 = build_ext_target_channels(
        n_base,
        depth_t,
        bbox_xyxy,
        augment=augment,
        jitter_px=jitter_px,
        scale_jitter=scale_jitter,
        blur_prob=blur_prob,
        drop_prob=drop_prob,
        rng=rng,
    )
    _, h, w = depth_t.shape
    ray_base, d_perp_ee = compute_ee_plucker_rays(
        cam2base_cv, intrinsics, calib_size, (h, w), ee_pos_base, device=depth_t.device
    )
    return torch.cat((ext6, ray_base, d_perp_ee), dim=0)


def build_ext_plucker_channels(
    bbox_xyxy: Sequence[float] | np.ndarray | torch.Tensor | None,
    out_hw: tuple[int, int],
    *,
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    ee_pos_base: Sequence[float] | np.ndarray | torch.Tensor,
    ext_rgb: torch.Tensor | np.ndarray | None = None,
    augment: bool = False,
    jitter_px: float = 0.0,
    scale_jitter: float | tuple[float, float] = 0.0,
    blur_prob: float = 0.0,
    drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build MoGe-free EE-centric Plucker ``ext_geo`` (8ch or 11ch with RGB).

    Channel layout:
    - ``ext_rgb is None`` (``plucker_only``, ``[8, H, W]``):
      ``[ray_ee(0:3), d_perp_ee(3:6), target_mask(6:8)]``.
    - ``ext_rgb is not None`` (``plucker_rgb``, ``[11, H, W]``):
      ``[rgb_norm(0:3), ray_ee(3:6), d_perp_ee(6:9), target_mask(9:11)]``.
    """
    ray_ee, d_perp_ee = compute_ee_plucker_rays(
        cam2base_cv, intrinsics, calib_size, out_hw, ee_pos_base, device=device
    )
    target_mask = render_target_mask_channels(
        bbox_xyxy,
        out_hw,
        augment=augment,
        jitter_px=jitter_px,
        scale_jitter=scale_jitter,
        blur_prob=blur_prob,
        drop_prob=drop_prob,
        rng=rng,
        device=ray_ee.device,
    )
    if ext_rgb is not None:
        rgb_norm = normalize_ext_rgb_to_geo(ext_rgb, out_hw, device=ray_ee.device)
        return torch.cat((rgb_norm, ray_ee, d_perp_ee, target_mask), dim=0)
    return torch.cat((ray_ee, d_perp_ee, target_mask), dim=0)


def transform_wri_geo_to_ee_plucker(
    normal_cam: torch.Tensor | np.ndarray,
    rel_depth: torch.Tensor | np.ndarray,
    *,
    cam2base_cv: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    intrinsics: Sequence[float] | np.ndarray | torch.Tensor,
    calib_size: tuple[int, int] | Sequence[int],
    ee_pos_base: Sequence[float] | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Build 10ch EE-centric Plucker ``wri_geo`` ``[10, H, W]``.

    Channel layout:
    ``[n_base_wri(0:3), rel_depth(3), ray_base(4:7), d_perp_ee(7:10)]``.
    """
    n_base, depth_t = _validate_and_rotate_normals(normal_cam, rel_depth, cam2base_cv)
    _, h, w = depth_t.shape
    ray_base, d_perp_ee = compute_ee_plucker_rays(
        cam2base_cv, intrinsics, calib_size, (h, w), ee_pos_base, device=depth_t.device
    )
    return torch.cat((n_base, depth_t, ray_base, d_perp_ee), dim=0)


def build_ee_rot6d_grip_state(
    ee_rot_base: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    gripper_norm: float,
) -> np.ndarray:
    """Build 7D float32 state ``[rot6d(ee_rot_base), gripper_norm]`` in column order."""
    rot = np.asarray(ee_rot_base, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError(f"Expected finite ee_rot_base (3, 3), got {rot.shape}")
    grip = float(gripper_norm)
    if not np.isfinite(grip):
        raise ValueError(f"Expected finite gripper_norm, got {gripper_norm!r}")
    return np.concatenate(
        (rot[:, 0], rot[:, 1], np.array([grip], dtype=np.float64)), axis=0
    ).astype(np.float32)


def compose_cam2ee_cv(
    cam2base_cv: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    ee_pos_base: np.ndarray | torch.Tensor | Sequence[float],
    ee_rot_base: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute exact float64 rigid transform ``T_{cam->ee} = T_{ee->base}^{-1} T_{cam->base}``."""
    r_ee = np.asarray(ee_rot_base, dtype=np.float64)
    if r_ee.shape != (3, 3) or not np.isfinite(r_ee).all():
        raise ValueError(f"Expected finite ee_rot_base (3, 3), got {r_ee.shape}")
    p_ee = np.asarray(ee_pos_base, dtype=np.float64)
    if p_ee.ndim != 1 or p_ee.shape != (3,) or not np.isfinite(p_ee).all():
        raise ValueError(f"Expected finite ee_pos_base (3,), got {p_ee.shape}")
    mat = np.asarray(cam2base_cv, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite cam2base_cv (4, 4), got {mat.shape}")
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_ee.T @ mat[:3, :3]
    out[:3, 3] = r_ee.T @ (mat[:3, 3] - p_ee)
    return out


def build_ee_grav_grip_state(
    ee_rot_base: np.ndarray | torch.Tensor | Sequence[Sequence[float]],
    gripper_norm: float,
) -> np.ndarray:
    """Build 4D float32 yaw-invariant state ``[g_ee(3), gripper_norm]``."""
    rot = np.asarray(ee_rot_base, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError(f"Expected finite ee_rot_base (3, 3), got {rot.shape}")
    grip = float(gripper_norm)
    if not np.isfinite(grip):
        raise ValueError(f"Expected finite gripper_norm, got {gripper_norm!r}")
    g_ee = -rot[2, :]
    return np.array([g_ee[0], g_ee[1], g_ee[2], grip], dtype=np.float32)


def apply_ext_bg_geometry_dropout(
    ext_geo: torch.Tensor,
    *,
    normal_drop_prob: float = 0.0,
    bg_drop_prob: float = 0.0,
    bg_mask_threshold: float = 0.02,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Randomly drop external normals (0:3) and/or background geometry (0:5) on ``[C, H, W]``."""
    if ext_geo.ndim != 3 or ext_geo.shape[0] < 6:
        raise ValueError(
            f"Expected ext_geo [C, H, W] with C >= 6, got {tuple(ext_geo.shape)}"
        )
    p_norm = float(normal_drop_prob)
    p_bg = float(bg_drop_prob)
    if not (0.0 <= p_norm <= 1.0):
        raise ValueError(f"Expected normal_drop_prob in [0, 1], got {p_norm}")
    if not (0.0 <= p_bg <= 1.0):
        raise ValueError(f"Expected bg_drop_prob in [0, 1], got {p_bg}")
    if p_norm <= 0.0 and p_bg <= 0.0:
        return ext_geo

    gen = rng if rng is not None else np.random.default_rng()
    drop_norm = p_norm > 0.0 and float(gen.random()) < p_norm
    drop_bg = p_bg > 0.0 and float(gen.random()) < p_bg
    if not drop_norm and not drop_bg:
        return ext_geo

    out = ext_geo.clone()
    if drop_norm:
        out[0:3] = 0.0
    if drop_bg:
        bg = out[5] < float(bg_mask_threshold)
        out[0:5, bg] = 0.0
    return out


def compose_wrist_cam2base_cv(
    link7_pos: np.ndarray | Sequence[float],
    link7_rot: np.ndarray | Sequence[Sequence[float]],
    wrist_cam_pos_local: np.ndarray | Sequence[float],
    wrist_cam_quat_local_wxyz: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Compose OpenCV 4x4 wrist ``cam2base_cv`` from ``fr3_link7`` pose and MuJoCo local pose."""
    l7_p = np.asarray(link7_pos, dtype=np.float64)
    l7_r = np.asarray(link7_rot, dtype=np.float64)
    pos_local = np.asarray(wrist_cam_pos_local, dtype=np.float64)
    quat = np.asarray(wrist_cam_quat_local_wxyz, dtype=np.float64)
    if l7_p.shape != (3,) or not np.isfinite(l7_p).all():
        raise ValueError(f"Expected finite link7_pos (3,), got {l7_p.shape}")
    if l7_r.shape != (3, 3) or not np.isfinite(l7_r).all():
        raise ValueError(f"Expected finite link7_rot (3, 3), got {l7_r.shape}")
    if pos_local.shape != (3,) or not np.isfinite(pos_local).all():
        raise ValueError(
            f"Expected finite wrist_cam_pos_local (3,), got {pos_local.shape}"
        )
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError(
            f"Expected finite wrist_cam_quat_local_wxyz (4,), got {quat.shape}"
        )
    q_norm = float(np.linalg.norm(quat))
    if q_norm <= 1e-8:
        raise ValueError("wrist_cam_quat_local_wxyz has near-zero norm")
    w, x, y, z = (float(v) / q_norm for v in quat)
    rot_gl = np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )
    # MuJoCo camera frame (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward).
    rot_cv = rot_gl.copy()
    rot_cv[:, 1:] *= -1.0
    cam2base = np.eye(4, dtype=np.float64)
    cam2base[:3, :3] = l7_r @ rot_cv
    cam2base[:3, 3] = l7_p + l7_r @ pos_local
    return cam2base
