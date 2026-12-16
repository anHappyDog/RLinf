# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""DDP trainer, shard cache builder, and probe_pack evaluator for FrustumDepthHead."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluations.cross_sim import geometry_3d_probe as g3p  # noqa: E402
from evaluations.cross_sim import unbounded_pointmap_probe as upp  # noqa: E402
from examples.sft import predict_geo_action_shards as pgas  # noqa: E402
from rlinf.models.embodiment.geo_expert import frustum_depth_head as fdh  # noqa: E402

DEFAULT_PACK = g3p.DEFAULT_OUT_DIR / "probe_pack"
TARGET_HW: tuple[int, int] = (176, 312)
TAUS: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.85)


def _h64(s: str) -> int:
    b = hashlib.blake2b(s.encode(), digest_size=8).digest()
    return int.from_bytes(b, "little")


def _up(t: torch.Tensor, hw: tuple[int, int], bil: bool = True) -> np.ndarray:
    kw: dict[str, Any] = {"mode": "bilinear", "align_corners": False} if bil else {}
    return F.interpolate(t, hw, **kw)[0].cpu().numpy()


def _extract_ep(t_in: tuple[Any, ...]) -> tuple[np.ndarray, ...] | None:
    dn, ep_s, k_ep, seed, thw = t_in
    ep, cams = Path(ep_s), ("wrist", "primary", "auxiliary")
    vm = {c: pgas.resolve_camera_video_path(ep, c) for c in cams}
    if vm["wrist"] is None or not (ep / "geometry_gt.npz").is_file():
        return None
    with np.load(ep / "geometry_gt.npz") as geo:
        fs, ks = set(geo.files), ("depth_mm", "cam2base_cv", "intrinsics")
        has = {c for c, vp in vm.items() if vp and all(f"{c}_{k}" in fs for k in ks)}
        exts = [c for c in ("primary", "auxiliary") if c in has]
        tl = int(geo["wrist_depth_mm"].shape[0]) if "wrist" in has else 0
        if not exts or tl < 6:
            return None
        rng = np.random.default_rng(_h64(f"{seed}:{dn}:{ep.name}"))
        ts = np.unique(np.linspace(4, tl - 1, min(k_ep, tl - 4)).round().astype(int))
        plans, need = [], {"wrist": set(), **{c: set() for c in exts}}
        for t in (int(x) for x in ts):
            dt = int(rng.integers(3, min(13, t + 1)))
            ec = exts[int(rng.integers(len(exts)))]
            if len(exts) == 2 and rng.random() < 0.3:
                vl = [("primary", t), ("auxiliary", t), ("wrist", t)]
            else:
                vl = [(ec, t), ("wrist", t), ("wrist", t - dt)]
            plans.append(vl)
            for c, fi in vl:
                need[c].add(fi)
        try:
            dec = {
                c: pgas.decode_mp4_frames(vm[c], ix, target_hw=thw)  # type: ignore[arg-type]
                for c, ix in need.items()
                if ix and vm[c]
            }
        except Exception:  # noqa: BLE001
            return None
        out: list[list[np.ndarray]] = [[], [], [], []]
        for vl in plans:
            vs: list[list[np.ndarray]] = [[], [], [], []]
            for c, fi in vl:
                da = np.asarray(geo[f"{c}_depth_mm"][fi], dtype=np.uint16)
                ghw = (int(da.shape[0]), int(da.shape[1]))
                if ghw != thw:
                    t_ = torch.from_numpy(da.astype(np.float32))[None, None]
                    da = _up(t_, thw, False)[0].astype(np.uint16)
                ri = np.asarray(geo[f"{c}_intrinsics"], dtype=np.float64)
                i4 = pgas.scale_intrinsics(ri[fi] if ri.ndim == 2 else ri, ghw, thw)
                c2b = np.asarray(geo[f"{c}_cam2base_cv"][fi], dtype=np.float32)
                for j, arr in enumerate((dec[c][fi], da, c2b, i4)):
                    vs[j].append(arr)
            for j in range(4):
                out[j].append(np.stack(vs[j]))
    return tuple(np.stack(c) for c in out)


def build_frame_cache(
    dataset_dirs: list[Path], cache_dir: Path, **kw: Any
) -> dict[str, Any]:
    """Extract multi-view frames into memmap ``.npy`` shards split by episode."""
    k_ep = int(kw.get("frames_per_episode", 8))
    m_ep = int(kw.get("max_episodes_per_dataset", 0))
    vr, sh_sz = float(kw.get("val_ratio", 0.05)), int(kw.get("shard_size", 512))
    wks, seed = int(kw.get("workers", 16)), int(kw.get("seed", 42))
    thw: tuple[int, int] = tuple(kw.get("target_hw", TARGET_HW))  # type: ignore[assignment]
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[Any]] = {"train": [], "val": []}
    for d in dataset_dirs:
        rt = d.expanduser().resolve()
        par = rt / "episodes" if (rt / "episodes").is_dir() else rt
        eps = [c for c in sorted(par.iterdir()) if (c / "geometry_gt.npz").is_file()]
        for ep in eps[:m_ep] if m_ep > 0 else eps:
            h = _h64(f"{seed}:{rt.name}:{ep.name}") % 10000
            sp = "val" if h < int(vr * 1e4) else "train"
            splits[sp].append((rt.name, str(ep), k_ep, seed, thw))
    if not splits["train"] and not splits["val"]:
        raise RuntimeError(f"No episodes found under {dataset_dirs}")
    man: dict[str, Any] = {"target_hw": list(thw), "splits": {}}
    for sp, tasks in splits.items():
        buf, nb, sid, sh = [], 0, 0, []
        with ProcessPoolExecutor(max_workers=max(1, wks)) as ex:
            for r in [*ex.map(_extract_ep, tasks, chunksize=4), None]:
                if r is not None:
                    buf.append(r)
                    nb += int(r[0].shape[0])
                if buf and (r is None or nb >= sh_sz):
                    tag = f"{sp}_{sid:04d}"
                    for i, nm in enumerate(("rgb", "depth", "c2b", "intr")):
                        arr = np.concatenate([x[i] for x in buf])
                        np.save(cache_dir / f"{tag}_{nm}.npy", arr)
                    sh.append({"tag": tag, "count": nb})
                    buf, nb, sid = [], 0, sid + 1
        ns = sum(x["count"] for x in sh)
        man["splits"][sp] = {"episodes": len(tasks), "samples": ns, "shards": sh}
    (cache_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


class ShardFrameDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Zero-copy memmap multi-view frame dataset backed by ``.npy`` shards."""

    def __init__(self, cache_dir: Path, split: str, shuffle_views: bool = True) -> None:
        self.dir, self.shuf = cache_dir, shuffle_views
        m = json.loads((cache_dir / "manifest.json").read_text())
        self.orig_hw = (int(m["target_hw"][0]), int(m["target_hw"][1]))
        self.shards = m["splits"][split]["shards"]
        self.off = np.cumsum([0, *(int(s["count"]) for s in self.shards)])
        self._mm: dict[int, tuple[np.ndarray, ...]] = {}

    def __len__(self) -> int:
        return int(self.off[-1]) if len(self.off) else 0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        sid = int(np.searchsorted(self.off, idx, side="right")) - 1
        if sid not in self._mm:
            t, ks = self.shards[sid]["tag"], ("rgb", "depth", "c2b", "intr")
            self._mm[sid] = tuple(
                np.load(self.dir / f"{t}_{k}.npy", mmap_mode="r") for k in ks
            )
        loc = idx - int(self.off[sid])
        r, d, c, i = (np.array(a[loc], copy=True) for a in self._mm[sid])
        if self.shuf:
            p = np.random.permutation(r.shape[0])
            r, d, c, i = r[p], d[p], c[p], i[p]
        dm = d.astype(np.float32) / 1000.0
        return tuple(torch.from_numpy(x) for x in (r, dm, c, i))


def _load_dino(path: Path, dev: torch.device) -> tuple[Any, torch.Tensor, torch.Tensor]:
    from transformers import Dinov2Model

    m = Dinov2Model.from_pretrained(str(path), local_files_only=True).to(dev).eval()
    m.requires_grad_(False)
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    return m, mu, sd


def _aug_dino(
    m: Any,
    rgb: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    dino_hw: tuple[int, int] = (364, 644),
) -> torch.Tensor:
    b, v, c, h, w = rgb.shape
    x, dv = rgb.reshape(b * v, c, h, w), rgb.device
    gn = torch.empty((b * v, 3, 1, 1), device=dv).uniform_(0.85, 1.15)
    ct = torch.empty((b * v, 1, 1, 1), device=dv).uniform_(0.75, 1.25)
    br = torch.empty((b * v, 1, 1, 1), device=dv).uniform_(-0.18, 0.18)
    gm = torch.empty((b * v, 1, 1, 1), device=dv).uniform_(0.75, 1.35)
    x = (((x - 0.5) * ct + 0.5 + br) * gn).clamp(1e-4, 1.0).pow(gm)
    bl = F.avg_pool2d(x, 3, 1, 1)
    x = torch.where(torch.rand((b * v, 1, 1, 1), device=dv) < 0.3, bl, x).clamp(0, 1)
    x = F.interpolate(x, dino_hw, mode="bicubic", antialias=True).clamp(0.0, 1.0)
    gh, gw = dino_hw[0] // 14, dino_hw[1] // 14
    with torch.no_grad(), torch.autocast(dv.type, torch.bfloat16, dv.type == "cuda"):
        tok = m(pixel_values=(x - mu) / sd).last_hidden_state[:, 1:, :]
    return F.normalize(tok.float().transpose(1, 2).reshape(b, v, -1, gh, gw), dim=2)


def _extract_dino_clean(
    m: Any,
    rgb_np: np.ndarray,
    mu: torch.Tensor,
    sd: torch.Tensor,
    dino_hw: tuple[int, int],
) -> torch.Tensor:
    dev = mu.device
    x = torch.from_numpy(rgb_np).permute(0, 3, 1, 2).to(dev).float() / 255.0
    x = F.interpolate(x, dino_hw, mode="bicubic", antialias=True).clamp(0.0, 1.0)
    gh, gw = dino_hw[0] // 14, dino_hw[1] // 14
    with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, dev.type == "cuda"):
        tok = m(pixel_values=(x - mu) / sd).last_hidden_state[:, 1:, :]
    return F.normalize(
        tok.float().transpose(1, 2).reshape(1, rgb_np.shape[0], -1, gh, gw), dim=2
    )


def train(args: argparse.Namespace) -> None:
    """Run DDP training of ``FrustumDepthHead`` on cached multi-view shards."""
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    lrk, rk = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("RANK", "0"))
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rk)
    np.random.seed(args.seed + rk)
    ds = ShardFrameDataset(args.cache_dir, "train", shuffle_views=True)
    sp = DistributedSampler(ds, shuffle=True, seed=args.seed) if ddp else None
    dl_kw = {"num_workers": args.num_workers, "pin_memory": True, "drop_last": True}
    ldr = DataLoader(ds, args.batch_size, sp is None, sp, **dl_kw)
    dino, mu, sd = _load_dino(args.dinov2_dir, dev)
    cfg = fdh.FrustumDepthConfig(
        args.num_planes,
        args.volume_channels,
        args.head_channels,
        shift_equivariant=bool(
            args.shift_equivariant or args.local_residual or args.depth_only_3d
        ),
        local_residual=bool(args.local_residual or args.depth_only_3d),
        depth_only_3d=bool(args.depth_only_3d),
        affinity_agg_passes=int(args.affinity_agg_passes),
        dino_hw=(int(args.dino_h), int(args.dino_w)),
    )
    raw = fdh.FrustumDepthHead(cfg).to(dev)
    head: torch.nn.Module = DDP(raw, device_ids=[lrk]) if ddp else raw
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    out = Path(args.out_dir)
    if rk == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
    step, ep, t0, ls_s, it = 0, 0, time.perf_counter(), 0, iter(ldr)
    while step < args.steps:
        try:
            r_u8, dep_m, c2b, intr = next(it)
        except StopIteration:
            ep += 1
            if sp is not None:
                sp.set_epoch(ep)
            it = iter(ldr)
            r_u8, dep_m, c2b, intr = next(it)
        step += 1
        w, rem = (
            max(1, args.warmup_steps),
            max(1, args.steps - max(1, args.warmup_steps)),
        )
        sc = step / w if step <= w else 0.5 * (1 + math.cos(math.pi * (step - w) / rem))
        for g in opt.param_groups:
            g["lr"] = args.lr * max(0.05, sc)
        rgb = r_u8.to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        d_ref, c2b_g, intr_g = dep_m[:, 0:1].to(dev), c2b.to(dev), intr.to(dev)
        feats = _aug_dino(dino, rgb, mu, sd, cfg.dino_hw)
        dr = torch.empty((d_ref.shape[0], 2), device=dev)
        for i in range(d_ref.shape[0]):
            v = d_ref[i][d_ref[i] > 0.05]
            med = float(v.median()) if v.numel() else 0.8
            d0, d1 = (0.08, 1.2) if med < 0.55 else (0.25, 2.5)
            lo_j, hi_j = (0.65, 1.50) if cfg.shift_equivariant else (0.85, 1.15)
            j0 = float(torch.empty(1).uniform_(lo_j, hi_j))
            j1 = float(torch.empty(1).uniform_(lo_j, hi_j))
            d0 = max(0.05, d0 * j0)
            dr[i, 0], dr[i, 1] = d0, max(2.0 * d0, d1 * j1)
        if (
            args.view_dropout_prob > 0.0
            and float(torch.rand(())) < args.view_dropout_prob
        ):
            srcs: tuple[int, ...] = (1,) if float(torch.rand(())) < 0.5 else (2,)
        else:
            srcs = (1, 2)
        vol, ld, _ = fdh.build_frustum_cost_volume(
            feats,
            intr_g,
            c2b_g,
            ref_idx=0,
            src_indices=srcs,
            orig_hw=ds.orig_hw,
            depth_range=dr,
            num_planes=cfg.num_planes,
        )
        gn_f, gnv_f = fdh.compute_cam_fd_normals(
            d_ref, intr_g[:, 0], orig_hw=ds.orig_hw
        )
        hwf = (vol.shape[-2], vol.shape[-1])
        gt_d = F.interpolate(d_ref, hwf, mode="nearest")
        lo, hi = dr[:, 0].view(-1, 1, 1, 1), dr[:, 1].view(-1, 1, 1, 1)
        gt_v = torch.isfinite(gt_d) & (gt_d >= lo) & (gt_d <= hi)
        gt_n = F.normalize(F.interpolate(gn_f, hwf, mode="nearest"), dim=1, eps=1e-6)
        gt_nv = F.interpolate(gnv_f.float(), hwf, mode="nearest") > 0.5
        ref_aff = (
            fdh.compute_ref_affinity_3x3(feats[:, 0])
            if cfg.affinity_agg_passes > 0
            else None
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, torch.bfloat16, dev.type == "cuda"):
            ls = fdh.compute_frustum_loss(
                head(vol, ld, ref_affinity=ref_aff),
                gt_d,
                gt_v,
                gt_normal_cam=gt_n,
                gt_normal_valid=gt_nv,
                log_d=ld if (cfg.local_residual or cfg.depth_only_3d) else None,
                conf_err_thresh_m=cfg.conf_err_thresh_m,
                weights=(1.0, float(args.grad_weight), 0.5, 0.5),
            )
        ls["loss"].backward()
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        opt.step()
        log_it = (
            step in (1, 50, 500) or step % args.log_every == 0 or step == args.steps
        )
        if rk == 0 and log_it:
            now = time.perf_counter()
            s_it, t0, ls_s = (now - t0) / max(1, step - ls_s), now, step
            hbm = (
                torch.cuda.max_memory_allocated(dev) / 1e9
                if dev.type == "cuda"
                else 0.0
            )
            ks = "step loss depth_l1_mm normal_deg conf_bce grad_norm s_it peak_hbm_gb"
            vs = [
                step,
                float(ls["loss"]),
                float(ls["depth_l1_mm"]),
                float(ls["normal_deg"]),
                float(ls["loss_conf"]),
                gn,
                s_it,
                hbm,
            ]
            rec = {
                k: round(v, 4) if i else int(v)
                for i, (k, v) in enumerate(zip(ks.split(), vs))
            }
            line = json.dumps(rec)
            print(f"[frustum] {line}", flush=True)
            with (out / "metrics.jsonl").open("a") as fh:
                fh.write(line + "\n")
        if rk == 0 and (step % args.save_every == 0 or step == args.steps):
            torch.save(raw.state_dict(), out / "model.pt")
    if ddp:
        dist.destroy_process_group()


@torch.no_grad()
def eval_probe_pack(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a trained checkpoint on the 70-scene cross-sim probe_pack."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck_arg = Path(args.ckpt)
    ck = ck_arg.parent if ck_arg.is_file() else ck_arg
    cfg = fdh.FrustumDepthConfig.from_dict(json.loads((ck / "config.json").read_text()))
    head = fdh.FrustumDepthHead(cfg).to(dev).eval()
    w_p = ck_arg if ck_arg.is_file() else (ck / "model.pt")
    sd_w = torch.load(w_p, map_location="cpu", weights_only=True)
    head.load_state_dict(sd_w)
    dino, mu, sd = _load_dino(args.dinov2_dir, dev)
    ents = g3p._load_pack_entries(args.pack_dir)
    rows: dict[str, list[dict[str, Any]]] = {"wrist_0": [], "ext": []}
    lats: list[tuple[float, float, float]] = []
    vspecs = (("wrist_0", 1, (0, 2), (0.08, 1.2)), ("ext", 0, (1, 2), (0.25, 2.5)))
    for i_s, ent in enumerate(ents):
        d = np.load(args.pack_dir / ent["npz_file"])
        rgb, dg, mg = d["rgb"], d["depth_m"], d["target_mask"]
        c2b, intr = d["cam2base_cv"], d["intrinsics"]
        hw = (int(rgb.shape[1]), int(rgb.shape[2]))
        upp._sync(dev)
        t0 = time.perf_counter()
        ft = _extract_dino_clean(dino, rgb, mu, sd, cfg.dino_hw)
        upp._sync(dev)
        t1 = time.perf_counter()
        it_ = torch.as_tensor(intr, device=dev, dtype=torch.float32)[None]
        ct_ = torch.as_tensor(c2b, device=dev, dtype=torch.float32)[None]
        preds = {}
        for vn, ri, sr, dr in vspecs:
            vol, ld, _ = fdh.build_frustum_cost_volume(
                ft,
                it_,
                ct_,
                ref_idx=ri,
                src_indices=sr,
                orig_hw=hw,
                depth_range=dr,
                num_planes=cfg.num_planes,
            )
            ref_aff = (
                fdh.compute_ref_affinity_3x3(ft[:, ri])
                if cfg.affinity_agg_passes > 0
                else None
            )
            preds[vn] = head(vol, ld, ref_affinity=ref_aff)
        upp._sync(dev)
        t2 = time.perf_counter()
        if i_s >= 3:
            lats.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3))
        for vn, vi, _, _ in vspecs:
            pr = preds[vn]
            dm, cf = _up(pr["depth_m"], hw)[0], _up(pr["confidence"], hw)[0]
            ov = _up(pr["overlap_mask"].float(), hw, False)[0] > 0.5
            nc = F.normalize(
                torch.from_numpy(_up(pr["normal_cam"], hw)), dim=0, eps=1e-6
            )
            nb = nc.permute(1, 2, 0).numpy() @ c2b[vi, :3, :3].T
            gp = g3p.unproject_depth_to_base(dg[vi], intr[vi], c2b[vi])
            pp = g3p.unproject_depth_to_base(dm, intr[vi], c2b[vi])
            ws = np.isfinite(dg[vi]) & (dg[vi] > 0.05) & (dg[vi] < 2.2)
            tg = mg[vi].astype(bool) & np.isfinite(dg[vi]) & (dg[vi] > 0.05)
            de = np.abs(dm - dg[vi]) * 1e3
            pt, _ = upp.compute_gt_pca_normals(gp, ws, tg, c2b[vi, :3, 3], dev)
            ang = np.rad2deg(np.arccos(np.clip((nb[tg] * pt).sum(-1), -1, 1)))
            mo, mn = ws & ov, ws & (~ov)
            r: dict[str, Any] = {
                "cond": ent["condition"],
                "pk": ent["pair_key"],
                "pc": pp[tg].mean(0),
                "gc": gp[tg].mean(0),
                "tgt_p50_mm": float(
                    np.median(np.linalg.norm(pp[tg] - gp[tg], axis=-1) * 1e3)
                ),
                "tgt_c_mm": float(
                    np.linalg.norm(pp[tg].mean(0) - gp[tg].mean(0)) * 1e3
                ),
                "normal_p50_deg": float(np.median(ang)),
                "overlap_frac": float(mo.sum() / max(int(ws.sum()), 1)),
                "overlap_conf": float(cf[mo].mean()) if mo.any() else float("nan"),
                "non_overlap_conf": float(cf[mn].mean()) if mn.any() else float("nan"),
                "overlap_p50_mm": float(np.median(de[mo]))
                if mo.any()
                else float("nan"),
                "non_overlap_p50_mm": float(np.median(de[mn]))
                if mn.any()
                else float("nan"),
            }
            for tau in TAUS:
                s = ws & (cf >= tau)
                r[f"c_{tau}"] = float(s.sum() / max(int(ws.sum()), 1))
                r[f"p50_{tau}"] = float(np.median(de[s])) if s.any() else float("nan")
                r[f"p75_{tau}"] = (
                    float(np.quantile(de[s], 0.75)) if s.any() else float("nan")
                )
            rows[vn].append(r)
    views: dict[str, Any] = {}
    for vn, rs in rows.items():
        d0 = {r["pk"]: r for r in rs if r["cond"] == "ms3_single_cube_dz0"}
        d15 = {r["pk"]: r for r in rs if r["cond"] == "ms3_single_cube_dz15"}
        pks = sorted(set(d0) & set(d15))
        dz = [
            ((d15[p]["pc"][2] - d0[p]["pc"][2]) - (d15[p]["gc"][2] - d0[p]["gc"][2]))
            * 1e3
            for p in pks
        ]
        fl = {}
        for sk in ("libero_spatial", "libero_object"):
            ma = {r["pk"]: r for r in rs if r["cond"] == f"{sk}_d18_aligned"}
            mb = {r["pk"]: r for r in rs if r["cond"] == f"{sk}_native"}
            sh = [
                float(np.linalg.norm(mb[p]["pc"] - ma[p]["pc"]) * 1e3)
                for p in sorted(set(ma) & set(mb))
            ]
            fl[sk] = {"p50_mm": upp._st(sh, 0.5), "mean_mm": upp._st(sh)}
        cv = {
            str(t): {
                "cov": upp._st([r[f"c_{t}"] for r in rs]),
                "p50_mm": upp._st([r[f"p50_{t}"] for r in rs], 0.5),
                "p75_mm": upp._st([r[f"p75_{t}"] for r in rs], 0.5),
            }
            for t in TAUS
        }
        med_ks = "tgt_p50_mm tgt_c_mm normal_p50_deg overlap_p50_mm non_overlap_p50_mm"
        mn_ks = "overlap_frac overlap_conf non_overlap_conf"
        views[vn] = {
            **upp._agg(rs, med_ks, mn_ks),
            "dz15_bias_mm": upp._st(dz),
            "flip_180": fl,
            "conf_curves": cv,
        }
    lt = {
        "dino_p50": upp._st([x[0] for x in lats], 0.5),
        "head_p50": upp._st([x[1] for x in lats], 0.5),
        "e2e_p50": upp._st([x[2] for x in lats], 0.5),
        "e2e_p95": upp._st([x[2] for x in lats], 0.95),
    }
    sm = {"num_scenes": len(ents), "latency_ms": lt, "views": views}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(sm, indent=2) + "\n")
    print(json.dumps(sm, indent=2), flush=True)
    return sm


def main() -> int:
    """CLI entrypoint for cache building, DDP training, and probe_pack evaluation."""
    ap = argparse.ArgumentParser(description="Train/eval FrustumDepthHead")
    ap.add_argument("--dataset-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--eval-probe-pack", action="store_true")
    ap.add_argument("--shift-equivariant", action="store_true")
    ap.add_argument("--local-residual", action="store_true")
    ap.add_argument("--depth-only-3d", action="store_true")
    specs = (
        "cache-dir:P: dinov2-dir:P: out-dir:P: ckpt:P: pack-dir:P: out-json:P: "
        "frames-per-episode:i:8 max-episodes-per-dataset:i:0 val-ratio:f:0.05 "
        "cache-workers:i:16 steps:i:0 batch-size:i:8 num-workers:i:4 lr:f:3e-4 "
        "warmup-steps:i:100 num-planes:i:64 volume-channels:i:48 head-channels:i:64 "
        "dino-h:i:364 dino-w:i:644 affinity-agg-passes:i:0 view-dropout-prob:f:0.0 grad-weight:f:0.5 "
        "log-every:i:100 save-every:i:1000 seed:i:42"
    )
    tm: dict[str, Any] = {"P": Path, "i": int, "f": float}
    dm = {"dinov2-dir": g3p.DEFAULT_DINOV2_DIR, "pack-dir": DEFAULT_PACK}
    for sp in specs.split():
        nm, tc, dv = sp.split(":")
        df = dm.get(nm, tm[tc](dv) if dv else None)
        ap.add_argument(f"--{nm}", type=tm[tc], default=df)
    a = ap.parse_args()
    if a.build_cache:
        m = build_frame_cache(
            a.dataset_dirs,
            a.cache_dir,
            frames_per_episode=a.frames_per_episode,
            max_episodes_per_dataset=a.max_episodes_per_dataset,
            val_ratio=a.val_ratio,
            workers=a.cache_workers,
            seed=a.seed,
        )
        t_n, v_n = m["splits"]["train"]["samples"], m["splits"]["val"]["samples"]
        print(f"[cache] {a.cache_dir}: {t_n} tr / {v_n} va", flush=True)
    if a.steps > 0:
        train(a)
    if a.eval_probe_pack:
        eval_probe_pack(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
