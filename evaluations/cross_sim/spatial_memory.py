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

"""Motion-time 3D spatial memory for closed-loop GeoExpert evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from rlinf.models.embodiment.geo_expert import (
    OCC_FREE,
    OCC_SURFACE,
    OCC_UNKNOWN,
    VoxelGrid,
)

SpatialMemoryMode = Literal["off", "parallax_kf", "multi_kf", "base_occ"]


def transverse_baseline_m(
    cur_cam2base_cv: np.ndarray, kf_cam2base_cv: np.ndarray
) -> float:
    """Return effective lateral baseline perpendicular to current optical axis (+Z)."""
    cur = np.asarray(cur_cam2base_cv, dtype=np.float64).reshape(4, 4)
    kf = np.asarray(kf_cam2base_cv, dtype=np.float64).reshape(4, 4)
    dp = cur[:3, 3] - kf[:3, 3]
    axis = _unit_vec3(cur[:3, 2])
    return float(np.linalg.norm(dp - float(np.dot(dp, axis)) * axis))


def _unit_vec3(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _rot_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = np.asarray(rot_a, dtype=np.float64) @ np.asarray(rot_b, dtype=np.float64).T
    return math.degrees(
        math.acos(float(np.clip(0.5 * (np.trace(rel) - 1.0), -1.0, 1.0)))
    )


@dataclass
class SpatialKeyframe:
    """Cached historical wrist observation with pre-encoded 2D descriptor."""

    step_idx: int
    cam2base_cv: np.ndarray  # [4, 4] float64
    intrinsics: np.ndarray  # [4] float32
    orig_hw: tuple[int, int]
    descriptor: torch.Tensor  # [1, 1, C, H4, W4] detached


@dataclass
class SpatialKeyframeCache:
    """Parallax-aware descriptor cache with gripper-close anti-ghosting."""

    max_buffer: int = 32
    max_age: int = 20
    min_view_cos: float = 0.70
    target_baseline_m: float = 0.07
    min_baseline_m: float = 0.015
    max_baseline_m: float = 0.25
    min_pair_spacing_m: float = 0.04
    min_store_dist_m: float = 0.015
    min_store_rot_deg: float = 6.0
    grip_closed_thresh: float = 0.75
    closed_max_age: int = 3
    _keyframes: list[SpatialKeyframe] = field(default_factory=list, init=False)
    _is_closed: bool = field(default=False, init=False)

    def __len__(self) -> int:
        return len(self._keyframes)

    def clear(self) -> None:
        self._keyframes.clear()

    def on_gripper_state(self, grip_open_frac: float) -> None:
        """Clear pre-grasp keyframes on close transition; tighten age while closed."""
        frac = float(grip_open_frac)
        if not math.isfinite(frac):
            return
        now_closed = frac < self.grip_closed_thresh
        if now_closed and not self._is_closed:
            self._keyframes.clear()
        self._is_closed = now_closed

    def maybe_push(
        self,
        step_idx: int,
        cam2base_cv: np.ndarray,
        intrinsics: np.ndarray,
        orig_hw: tuple[int, int],
        descriptor: torch.Tensor,
    ) -> bool:
        """Append wrist keyframe if empty or motion exceeds storage thresholds."""
        c2b = np.array(cam2base_cv, dtype=np.float64, copy=True).reshape(4, 4)
        intr = np.array(intrinsics, dtype=np.float32, copy=True).reshape(4)
        if descriptor.ndim != 5 or descriptor.shape[:2] != (1, 1):
            raise ValueError(f"Expected [1,1,C,H4,W4], got {tuple(descriptor.shape)}")
        if self._keyframes:
            last = self._keyframes[-1].cam2base_cv
            dist = float(np.linalg.norm(c2b[:3, 3] - last[:3, 3]))
            rot = _rot_angle_deg(c2b[:3, :3], last[:3, :3])
            if dist < self.min_store_dist_m and rot < self.min_store_rot_deg:
                return False
        hw = (int(orig_hw[0]), int(orig_hw[1]))
        kf = SpatialKeyframe(int(step_idx), c2b, intr, hw, descriptor.detach())
        self._keyframes.append(kf)
        del self._keyframes[: max(0, len(self._keyframes) - self.max_buffer)]
        return True

    def select(
        self, cur_cam2base_cv: np.ndarray, step_idx: int, *, max_selected: int = 1
    ) -> list[SpatialKeyframe]:
        """Select optimal historical wrist keyframes for multi-view parallax."""
        k_max = int(max_selected)
        if k_max <= 0 or not self._keyframes:
            return []
        c2b = np.asarray(cur_cam2base_cv, dtype=np.float64).reshape(4, 4)
        cur_d = _unit_vec3(c2b[:3, 2])
        lim = self.closed_max_age if self._is_closed else self.max_age
        lim = min(self.max_age, lim)
        cands: list[tuple[SpatialKeyframe, float, int]] = []
        for kf in self._keyframes:
            age = int(step_idx) - kf.step_idx
            vcos = float(np.dot(cur_d, _unit_vec3(kf.cam2base_cv[:3, 2])))
            if 0 <= age <= lim and vcos >= self.min_view_cos:
                b_perp = transverse_baseline_m(c2b, kf.cam2base_cv)
                if k_max == 1 or b_perp <= self.max_baseline_m:
                    cands.append((kf, b_perp, age))
        if not cands:
            return []

        def _score(c: tuple[SpatialKeyframe, float, int]) -> float:
            return abs(c[1] - self.target_baseline_m) + 0.001 * float(c[2])

        good = [c for c in cands if c[1] >= self.min_baseline_m]
        first = (
            min(good, key=_score) if good else max(cands, key=lambda c: (c[1], -c[2]))
        )
        sel, sel_p = [first[0]], [first[0].cam2base_cv[:3, 3]]
        sp = self.min_pair_spacing_m
        for kf, b, _ in sorted((c for c in cands if c[0] is not first[0]), key=_score):
            if len(sel) >= k_max:
                break
            p = kf.cam2base_cv[:3, 3]
            if b >= sp and all(float(np.linalg.norm(p - q)) >= sp for q in sel_p):
                sel.append(kf)
                sel_p.append(p)
        return sel


@dataclass
class BaseFrameVoxelMemory:
    """Bounded base-frame 5 mm log-odds & normal fusion with free-space carving."""

    voxel_size: float = 0.005
    dims: tuple[int, int, int] = (192, 192, 128)
    decay_normal: float = 0.92
    decay_grasp: float = 0.45
    grasp_radius_m: float = 0.10
    grip_closed_thresh: float = 0.75
    obs_prob_thresh: float = 0.35
    min_readout_weight: float = 0.15
    _origin: torch.Tensor | None = field(default=None, init=False)
    log_odds_surf: torch.Tensor | None = field(default=None, init=False)
    log_odds_known: torch.Tensor | None = field(default=None, init=False)
    normal_sum: torch.Tensor | None = field(default=None, init=False)
    weight: torch.Tensor | None = field(default=None, init=False)

    def reset(self) -> None:
        self._origin = self.log_odds_surf = self.log_odds_known = None
        self.normal_sum = self.weight = None

    def _init_grid(self, ee_p: torch.Tensor, dev: torch.device) -> None:
        nx, ny, nz = self.dims
        vs = self.voxel_size
        off = torch.tensor([0.5 * nx, 0.5 * ny, 0.53125 * nz], device=dev) * vs
        self._origin = torch.floor((ee_p.detach().float() - off) / vs) * vs
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        self.log_odds_surf = torch.zeros(self.dims, device=dev, dtype=dt)
        self.log_odds_known = torch.zeros(self.dims, device=dev, dtype=dt)
        self.normal_sum = torch.zeros((3, *self.dims), device=dev, dtype=dt)
        self.weight = torch.zeros(self.dims, device=dev, dtype=dt)

    def _decay_near_ee(self, ee_p: torch.Tensor) -> None:
        origin, surf = self._origin, self.log_odds_surf
        known, nrm, wt = self.log_odds_known, self.normal_sum, self.weight
        assert origin is not None and surf is not None and known is not None
        assert nrm is not None and wt is not None
        vs, rv = self.voxel_size, int(math.ceil(self.grasp_radius_m / self.voxel_size))
        rel = ((ee_p - origin) / vs).tolist()
        lo = [max(0, int(math.floor(rel[i])) - rv) for i in range(3)]
        hi = [min(self.dims[i], int(math.ceil(rel[i])) + rv + 1) for i in range(3)]
        if any(lo[i] >= hi[i] for i in range(3)):
            return
        dev = ee_p.device
        a0 = origin[0] + (torch.arange(lo[0], hi[0], device=dev) + 0.5) * vs - ee_p[0]
        a1 = origin[1] + (torch.arange(lo[1], hi[1], device=dev) + 0.5) * vs - ee_p[1]
        a2 = origin[2] + (torch.arange(lo[2], hi[2], device=dev) + 0.5) * vs - ee_p[2]
        d2 = a0.square()[:, None, None] + a1.square()[None, :, None] + a2.square()
        ex = self.decay_grasp / max(self.decay_normal, 1e-6)
        sc = torch.where(d2 <= self.grasp_radius_m**2, ex, 1.0).to(wt.dtype)
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        for b in (surf, known, wt):
            b[sl].mul_(sc)
        nrm[(slice(None), *sl)].mul_(sc.unsqueeze(0))

    @torch.no_grad()
    def update_and_readout(
        self,
        preds: dict[str, torch.Tensor],
        t_ee_d18: np.ndarray,
        grid: VoxelGrid,
        *,
        grip_open_frac: float,
        baseline_quality: float,
    ) -> dict[str, torch.Tensor]:
        """Fuse EE-local predictions into base-frame voxel memory and read back."""
        occ_in, nrm_in = preds["occ_logits"], preds["normal_ee"]
        dev = occ_in.device
        t_ee = np.asarray(t_ee_d18, dtype=np.float32).reshape(4, 4)
        ee_r = torch.from_numpy(t_ee[:3, :3].copy()).to(device=dev)
        ee_p = torch.from_numpy(t_ee[:3, 3].copy()).to(device=dev)
        if self._origin is None:
            self._init_grid(ee_p, dev)
        origin, surf = self._origin, self.log_odds_surf
        known, nrm, wt = self.log_odds_known, self.normal_sum, self.weight
        assert origin is not None and surf is not None and known is not None
        assert nrm is not None and wt is not None
        for b in (surf, known, nrm, wt):
            b.mul_(self.decay_normal)
        if math.isfinite(grip_open_frac) and grip_open_frac < self.grip_closed_thresh:
            self._decay_near_ee(ee_p)

        _, ny, nz = self.dims
        dims_t = torch.tensor(self.dims, device=dev, dtype=torch.long)
        pts_ee = grid.voxel_centers_ee(dev, dtype=torch.float32).reshape(-1, 3)
        ijk = torch.floor((ee_p + pts_ee @ ee_r.T - origin) / self.voxel_size).long()
        inb = ((ijk >= 0) & (ijk < dims_t)).all(dim=1)

        probs = F.softmax(occ_in[0].float(), dim=0).reshape(3, -1)
        p_free, p_surf, p_unk = probs[OCC_FREE], probs[OCC_SURFACE], probs[OCC_UNKNOWN]
        obs_p = p_free + p_surf
        w_obs = float(max(0.3, min(1.5, float(baseline_quality))))
        if bool((upd := inb & (obs_p > self.obs_prob_thresh)).any()):
            idx = torch.nonzero(upd, as_tuple=False).squeeze(-1)
            u = ijk[idx]
            flat = u[:, 0] * (ny * nz) + u[:, 1] * nz + u[:, 2]
            uniq, inv = torch.unique(flat, return_inverse=True)
            m = uniq.numel()
            cnt = torch.bincount(inv, minlength=m).float().clamp_min(1.0)[:, None]
            ps, pf, po, pu = p_surf[idx], p_free[idx], obs_p[idx], p_unk[idx]
            lo_d = torch.log(ps.clamp_min(1e-4) / pf.clamp_min(1e-4)).clamp(-4.0, 4.0)
            kn_d = torch.log(po.clamp_min(1e-4) / pu.clamp_min(1e-4)).clamp(0.0, 4.0)
            n_ee = F.normalize(nrm_in[0].float(), dim=0, eps=1e-6).reshape(3, -1).T
            n_bw = (n_ee[idx] @ ee_r.T) * ps[:, None]
            vals = torch.cat((lo_d[:, None], kn_d[:, None], n_bw), dim=1)
            mv = torch.zeros((m, 5), device=dev).index_add_(0, inv, vals) / cnt

            sf, kf, wf, nf = surf.view(-1), known.view(-1), wt.view(-1), nrm.view(3, -1)
            new_s = (sf[uniq].float() + w_obs * mv[:, 0]).clamp(-8.0, 8.0)
            new_k = (kf[uniq].float() + w_obs * mv[:, 1]).clamp(0.0, 8.0)
            new_n = nf[:, uniq].float() + w_obs * mv[:, 2:].T
            new_n[:, new_s < 0.0] = 0.0
            sf[uniq], kf[uniq] = new_s.to(wt.dtype), new_k.to(wt.dtype)
            wf[uniq] = (wf[uniq].float() + w_obs).clamp(0.0, 20.0).to(wt.dtype)
            nf[:, uniq] = new_n.to(wt.dtype)

        occ_out, nrm_out = occ_in.contiguous().clone(), nrm_in.contiguous().clone()
        if bool(inb.any()):
            inb_i = torch.nonzero(inb, as_tuple=False).squeeze(-1)
            bx, by, bz = ijk[inb_i].unbind(dim=1)
            hm = wt[bx, by, bz].float() > self.min_readout_weight
            if bool(hm.any()):
                sel, sx, sy, sz = inb_i[hm], bx[hm], by[hm], bz[hm]
                lo_s = (0.5 * surf[sx, sy, sz].float()).to(occ_out.dtype)
                lo_k = (-0.5 * known[sx, sy, sz].float().clamp_min(0.5)).to(occ_out)
                of = occ_out[0].view(3, -1)
                of[OCC_SURFACE, sel] = lo_s
                of[OCC_FREE, sel] = -lo_s
                of[OCC_UNKNOWN, sel] = lo_k
                nb = nrm[:, sx, sy, sz].float().T
                nb_n = nb.norm(dim=-1)
                hn = nb_n > 1e-4
                if bool(hn.any()):
                    ne = (nb[hn] / nb_n[hn].unsqueeze(-1)) @ ee_r
                    nrm_out[0].view(3, -1)[:, sel[hn]] = ne.T.to(nrm_out.dtype)
        return {**preds, "occ_logits": occ_out, "normal_ee": nrm_out}
