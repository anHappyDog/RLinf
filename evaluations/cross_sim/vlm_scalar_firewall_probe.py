"""Pre-Experiment H2: Visual Firewall 1-step prefill scalar semantic relevance probe."""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from scipy.ndimage import distance_transform_edt
from transformers import (
    AutoConfig,
    AutoProcessor,
    GroundingDinoForObjectDetection,
)

NULL_PROMPT = "Describe the image."
PROMPT_B = 'Find the target object to manipulate in this instruction: "{p}". Target:'
VIEWS = (("ext", 0), ("wrist_0", 1))
PREP_RE = re.compile(r"\b(between|next to|on|in|from)\b", re.IGNORECASE)
STOP_WORDS = frozenset(
    {"the", "a", "an", "of", "and", "to", "in", "on", "at", "from", "between", "next"}
)
METRICS = (
    "peak_in_mask",
    "peak_le20px",
    "peak_dist_px",
    "top5_mass_in_mask",
    "centroid_in_mask",
    "auroc",
    "auroc_local",
    "iou_top5",
    "iou_top2",
    "best_iou",
)
MODELS = {
    "qwen25_vl_3b": "/mnt/public/daibo/models/Qwen2.5-VL-3B-Instruct",
    "qwen25_vl_7b": "/mnt/public/daibo/models/Qwen2.5-VL-7B-Instruct",
    "qwen3_vl_4b_action": "/mnt/public/daibo/models/Qwen3-VL-4B-Instruct-Action",
    "grounding_dino_tiny": "/mnt/public/daibo/models/grounding-dino-tiny",
}


def auroc_exact(scores: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    """Computes exact tie-aware ROC-AUC between positive and negative mask pixels."""
    p, n = scores[pos].astype(np.float64), scores[neg].astype(np.float64)
    np_, nn = p.size, n.size
    if np_ == 0 or nn == 0:
        return float("nan")
    s = np.concatenate([p, n])
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    diff = np.empty(ss.size + 1, dtype=bool)
    diff[0] = diff[-1] = True
    diff[1:-1] = ss[1:] != ss[:-1]
    st = np.flatnonzero(diff)
    ranks = np.repeat(0.5 * (st[:-1] + st[1:] + 1), np.diff(st))
    return float((ranks[order < np_].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn))


def build_local_neg_mask(
    depth: np.ndarray, tmask: np.ndarray, intr: np.ndarray, c2b: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Builds 20 cm non-table foreground distractor mask around target 3D centroid."""
    h, w = depth.shape
    fx, fy, cx, cy = (float(v) for v in intr)
    yy, xx = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float32, copy=False)
    pts = np.stack([(xx - cx) * z / fx, (yy - cy) * z / fy, z], axis=-1)
    pts = pts @ c2b[:3, :3].T.astype(np.float32) + c2b[:3, 3].astype(np.float32)
    valid = (z > 0.05) & (z < 5.0)
    tpts = pts[tmask & valid]
    if tpts.shape[0] == 0:
        return ~tmask, False
    med = np.median(tpts, axis=0)
    dist = np.linalg.norm(pts - med, axis=-1)
    near = valid & (np.linalg.norm(pts[..., :2] - med[:2], axis=-1) < 0.40)
    zt = float(np.percentile(pts[near, 2], 15)) if near.any() else float(med[2] - 0.05)
    fg = valid & (~tmask) & (dist < 0.20) & (pts[..., 2] > zt + 0.015)
    if int(fg.sum()) >= 20:
        return fg, True
    loc = valid & (~tmask) & (dist < 0.20)
    return (loc if int(loc.sum()) >= 20 else ~tmask), False


def _up(smap: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinearly upsamples a 2D map to (h, w)."""
    if smap.shape == (h, w):
        return smap.astype(np.float32, copy=False)
    t = torch.from_numpy(smap.astype(np.float32, copy=False))[None, None]
    return F.interpolate(t, (h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


def _norm(arr: np.ndarray) -> np.ndarray:
    """Normalizes spatial maps along the last two axes to sum to 1."""
    return arr / np.maximum(arr.sum(axis=(-2, -1), keepdims=True), 1e-12)


def _lstat(xs: list[float]) -> dict[str, float]:
    """Summarizes latency milliseconds as mean, p50, and p95."""
    a = np.asarray(xs, dtype=np.float64)
    p50, p95 = float(np.percentile(a, 50)), float(np.percentile(a, 95))
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }


def eval_scalar_map(
    smap: np.ndarray,
    tm: np.ndarray,
    ln: np.ndarray,
    edt: np.ndarray | None = None,
) -> dict[str, float]:
    """Upsamples a 2D scalar map to target_mask resolution and scores all metrics."""
    h, w = tm.shape
    s = _up(smap, h, w)
    py, px = divmod(int(np.argmax(s)), w)
    dpx = (
        float(edt[py, px]) if edt is not None else (0.0 if tm[py, px] else float("nan"))
    )
    tau5, tau2 = float(np.quantile(s, 0.95)), float(np.quantile(s, 0.98))
    top5, top2, wpos = s >= tau5, s >= tau2, s - float(s.min())
    ys, xs = np.nonzero(top5)
    wts = np.maximum(s[ys, xs] - tau5, 0.0) + 1e-6
    cy = int(np.clip(round(float((ys * wts).sum() / wts.sum())), 0, h - 1))
    cx = int(np.clip(round(float((xs * wts).sum() / wts.sum())), 0, w - 1))
    tsum, biou = int(tm.sum()), 0.0
    for thr in np.unique(np.quantile(s, np.linspace(0.50, 0.998, 25))):
        pred = s >= thr
        inter = int((pred & tm).sum())
        union = int(pred.sum()) + tsum - inter
        biou = max(biou, inter / union) if union > 0 else biou
    return {
        "peak_in_mask": float(tm[py, px]),
        "peak_le20px": float(dpx <= 20.0) if not np.isnan(dpx) else float("nan"),
        "peak_dist_px": dpx,
        "top5_mass_in_mask": float(wpos[top5 & tm].sum() / (wpos[top5].sum() + 1e-12)),
        "centroid_in_mask": float(tm[cy, cx]),
        "auroc": auroc_exact(s, tm, ~tm),
        "auroc_local": auroc_exact(s, tm, ln),
        "iou_top5": float((top5 & tm).sum() / max(int((top5 | tm).sum()), 1)),
        "iou_top2": float((top2 & tm).sum() / max(int((top2 | tm).sum()), 1)),
        "best_iou": float(biou),
    }


def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates overall and per-condition mean metrics."""

    def _m(xs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(xs)}
        for k in METRICS:
            vs = [float(x[k]) for x in xs if k in x and not np.isnan(float(x[k]))]
            out[k] = round(float(np.mean(vs)), 4) if vs else float("nan")
        dists = [
            float(x["peak_dist_px"])
            for x in xs
            if "peak_dist_px" in x and not np.isnan(float(x["peak_dist_px"]))
        ]
        if dists:
            out["med_dist_px"] = round(float(np.median(dists)), 2)
            misses = [d for d in dists if d > 0.0]
            out["med_miss_dist_px"] = (
                round(float(np.median(misses)), 2) if misses else 0.0
            )
        fg = [float(x["auroc_local"]) for x in xs if x["has_fg"]]
        if fg:
            out["auroc_local_fg_only"] = round(float(np.mean(fg)), 4)
            out["n_fg_only"] = len(fg)
        return out

    by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_c[r["condition"]].append(r)
    return {"overall": _m(recs), "by_condition": {c: _m(by_c[c]) for c in sorted(by_c)}}


def _load_vlm(path: str, attn: str) -> tuple[Any, Any]:
    """Loads Qwen2.5-VL or Qwen3-VL model and processor on cuda:0."""
    mtype = AutoConfig.from_pretrained(path).model_type
    cls_name = (
        "Qwen2_5_VLForConditionalGeneration"
        if mtype == "qwen2_5_vl"
        else "Qwen3VLForConditionalGeneration"
    )
    cls = getattr(transformers, cls_name, None)
    if cls is None:
        raise ImportError(
            f"{cls_name} unavailable in transformers=={transformers.__version__}"
        )
    kw = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": attn,
        "device_map": "cuda:0",
    }
    return cls.from_pretrained(path, **kw).eval(), AutoProcessor.from_pretrained(path)


def _chat_inp(proc: Any, img: Image.Image, prompt: str) -> Any:
    """Tokenizes a single-image chat prompt for 1-step prefill on cuda:0."""
    msg = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    return proc(text=[txt], images=[img], return_tensors="pt").to("cuda:0")


@torch.inference_mode()
def _vlm_prefill(
    model: Any, proc: Any, img: Image.Image, prompt: str, cos: bool
) -> dict[str, np.ndarray]:
    """Runs 1-step eager prefill and returns per-layer text->vision attention maps."""
    inp = _chat_inp(proc, img, prompt)
    out = model(
        **inp, output_attentions=True, output_hidden_states=cos, use_cache=False
    )
    ids = inp["input_ids"][0]
    vi = torch.where(ids == model.config.image_token_id)[0]
    v0, v1 = int(vi[0]), int(vi[-1]) + 1
    ends = torch.where(ids[v1:] == proc.tokenizer.convert_tokens_to_ids("<|im_end|>"))[
        0
    ]
    t0, t1 = v1 + 1, (v1 + int(ends[0]) if ends.numel() > 0 else int(ids.shape[0]) - 1)
    ms = int(model.config.vision_config.spatial_merge_size)
    gh, gw = (
        int(inp["image_grid_thw"][0, 1]) // ms,
        int(inp["image_grid_thw"][0, 2]) // ms,
    )
    lm, tm, th = [], [], []
    for la in out.attentions:
        a = la[0]
        at = a[:, t0:t1, v0:v1].float().mean(1)
        lm.append(a[:, -1, v0:v1].float().mean(0).reshape(gh, gw).cpu().numpy())
        tm.append(at.mean(0).reshape(gh, gw).cpu().numpy())
        th.append(at.max(0).values.reshape(gh, gw).cpu().numpy())
    res = {"last": np.stack(lm), "text": np.stack(tm), "text_hmax": np.stack(th)}
    if cos:
        h0 = out.hidden_states[0][0].float()
        sim = F.normalize(h0[v0:v1], dim=-1) @ F.normalize(h0[t0:t1], dim=-1).T
        res["cosine"] = sim.mean(-1).reshape(gh, gw).cpu().numpy()
    return res


@torch.inference_mode()
def _bench_vlm(
    path: str, imgs: list[Image.Image], prompts: list[str], attn: str
) -> dict[str, float]:
    """Benchmarks CUDA-synchronized 1-step prefill latency."""
    model, proc = _load_vlm(path, attn)
    lat: list[float] = []
    for i in range(23):
        p = PROMPT_B.format(p=prompts[i % len(prompts)])
        inp = _chat_inp(proc, imgs[i % len(imgs)], p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(**inp, output_attentions=(attn == "eager"), use_cache=False)
        torch.cuda.synchronize()
        if i >= 3:
            lat.append((time.perf_counter() - t0) * 1000.0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return _lstat(lat)


def evaluate_vlm(key: str, path: str, scenes: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluates a frozen VLM across all scenes and views via 1-step prefill."""
    model, proc = _load_vlm(path, "eager")
    nl = int(getattr(model.config, "text_config", model.config).num_hidden_layers)
    b1, b2 = nl // 3, (2 * nl) // 3
    bands = {
        "early": slice(0, b1),
        "mid": slice(b1, b2),
        "late": slice(b2, nl),
        "mid_late": slice(b1, nl),
    }
    rmap: dict[str, dict[str, list[Any]]] = {v: defaultdict(list) for v, _ in VIEWS}
    stacks: dict[str, dict[str, list[Any]]] = {
        v: {"A_text_sink": [], "B_text_sink": []} for v, _ in VIEWS
    }
    s_imgs, s_prompts = [], []
    for si, sc in enumerate(scenes):
        for vn, vi in VIEWS:
            img = Image.fromarray(sc["rgb"][vi])
            if vi == 0 and si < 10:
                s_imgs.append(img)
                s_prompts.append(sc["prompt"])
            ma = _vlm_prefill(model, proc, img, sc["prompt"], True)
            mna = _vlm_prefill(model, proc, img, NULL_PROMPT, False)
            mb = _vlm_prefill(model, proc, img, PROMPT_B.format(p=sc["prompt"]), False)
            mnb = _vlm_prefill(model, proc, img, PROMPT_B.format(p=NULL_PROMPT), False)
            tm, (ln, fg) = sc["target_mask"][vi], sc["local_neg"][vi]
            meta = {
                "condition": sc["condition"],
                "case_id": sc["case_id"],
                "has_fg": fg,
            }
            rv = rmap[vn]
            rv["cosine_raw"].append({**meta, **eval_scalar_map(ma["cosine"], tm, ln)})
            cfgs = (
                ("A_last", ma["last"], mna["last"]),
                ("B_last", mb["last"], mnb["last"]),
                ("A_text", ma["text"], mna["text"]),
                ("B_text", mb["text"], mnb["text"]),
                ("A_text_hmax", ma["text_hmax"], mna["text_hmax"]),
                ("B_text_hmax", mb["text_hmax"], mnb["text_hmax"]),
            )
            for tag, ps, ns in cfgs:
                for bn, sl in bands.items():
                    if bn != "mid_late" and tag not in ("A_text", "B_text"):
                        continue
                    pr, nr = ps[sl].mean(0), ns[sl].mean(0)
                    pn, nn = _norm(pr), _norm(nr)
                    rv[f"{tag}_{bn}_raw"].append(
                        {**meta, **eval_scalar_map(pr, tm, ln)}
                    )
                    rv[f"{tag}_{bn}_sink"].append(
                        {**meta, **eval_scalar_map(pn - nn, tm, ln)}
                    )
                    if bn == "mid_late" and tag in ("A_text", "B_text"):
                        rv[f"{tag}_{bn}_ratio"].append(
                            {**meta, **eval_scalar_map(pn / (nn + 1e-3), tm, ln)}
                        )
            stacks[vn]["A_text_sink"].append(
                (_norm(ma["text"]) - _norm(mna["text"]), tm, ln, meta)
            )
            stacks[vn]["B_text_sink"].append(
                (_norm(mb["text"]) - _norm(mnb["text"]), tm, ln, meta)
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    lat = {
        "eager_all_layers": _bench_vlm(path, s_imgs, s_prompts, "eager"),
        "sdpa_prefill": _bench_vlm(path, s_imgs, s_prompts, "sdpa"),
    }
    vout: dict[str, Any] = {}
    for vn, _ in VIEWS:
        sw: dict[str, Any] = {}
        for sk, ents in stacks[vn].items():
            pks = []
            for li in range(nl):
                hits = [
                    tm[divmod(int(np.argmax(_up(st[li], *tm.shape))), tm.shape[1])]
                    for st, tm, _, _ in ents
                ]
                pks.append(float(np.mean(hits)))
            bl = int(np.argmax(pks))
            sw[sk] = {
                "best_fixed_layer": bl,
                "layer_sweep_peak": [round(x, 4) for x in pks],
            }
            rmap[vn][f"{sk}_bestL{bl:02d}"] = [
                {**m, **eval_scalar_map(st[bl], tm, ln)} for st, tm, ln, m in ents
            ]
        vout[vn] = {
            "layer_sweeps": sw,
            "methods": {k: _agg(v) for k, v in rmap[vn].items()},
        }
    return {
        "model_key": key,
        "model_path": path,
        "n_layers": nl,
        "latency": lat,
        "views": vout,
    }


@torch.inference_mode()
def evaluate_gdino(key: str, path: str, scenes: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluates GroundingDINO-tiny dense FPN maps and box-splat heatmaps."""
    proc = AutoProcessor.from_pretrained(path)
    model = GroundingDinoForObjectDetection.from_pretrained(path).to("cuda:0").eval()
    rmap: dict[str, dict[str, list[Any]]] = {v: defaultdict(list) for v, _ in VIEWS}
    lat32, lat16, ho, wo = [], [], 360, 640
    yy, xx = np.mgrid[0:ho, 0:wo].astype(np.float32)
    shapes: list[tuple[int, int]] | None = None
    for si, sc in enumerate(scenes):
        ph = sc["prompt"].lower().removeprefix("pick up ").strip()
        ph = ph if ph.endswith(".") else f"{ph}."
        for vn, vi in VIEWS:
            inp = proc(
                images=Image.fromarray(sc["rgb"][vi]), text=ph, return_tensors="pt"
            ).to("cuda:0")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(**inp)
            torch.cuda.synchronize()
            if vi == 0 and si >= 3:
                lat32.append((time.perf_counter() - t0) * 1000.0)
            if vi == 0 and 3 <= si < 23:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(**inp)
                torch.cuda.synchronize()
                lat16.append((time.perf_counter() - t1) * 1000.0)
            if shapes is None:
                fms, _ = model.model.backbone(inp["pixel_values"], inp["pixel_mask"])
                shapes = [(f[0].shape[-2], f[0].shape[-1]) for f in fms]
                shapes.append(((shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2))
            ids = inp["input_ids"][0]
            tidx = torch.where(
                (ids != 101) & (ids != 102) & (ids != 1012) & (ids != 0)
            )[0]
            ep = out.enc_outputs_class[0][:, tidx].sigmoid()
            tm, (ln, fg) = sc["target_mask"][vi], sc["local_neg"][vi]
            meta = {
                "condition": sc["condition"],
                "case_id": sc["case_id"],
                "has_fg": fg,
            }
            for mode, vec in (
                ("dense_enc_mean", ep.mean(-1)),
                ("dense_enc_max", ep.max(-1).values),
            ):
                acc, off = np.zeros((ho, wo), dtype=np.float32), 0
                for fh, fw in shapes:
                    acc += _up(
                        vec[off : off + fh * fw].reshape(fh, fw).cpu().numpy(), ho, wo
                    )
                    off += fh * fw
                rmap[vn][mode].append(
                    {**meta, **eval_scalar_map(acc / len(shapes), tm, ln)}
                )
            topk = torch.topk(out.logits[0][:, tidx].sigmoid().max(-1).values, k=10)
            hmap = np.zeros((ho, wo), dtype=np.float32)
            for (bcx, bcy, bw, bh), sv in zip(
                out.pred_boxes[0, topk.indices].cpu().numpy(), topk.values.cpu().numpy()
            ):
                sx, sy = max(float(bw) * wo / 3.0, 4.0), max(float(bh) * ho / 3.0, 4.0)
                hmap += (float(sv) ** 2) * np.exp(
                    -0.5 * (((xx - bcx * wo) / sx) ** 2 + ((yy - bcy * ho) / sy) ** 2)
                )
            rmap[vn]["box_heatmap"].append({**meta, **eval_scalar_map(hmap, tm, ln)})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    lat = {"forward_fp32": _lstat(lat32), "forward_bf16": _lstat(lat16)}
    views = {v: {"methods": {m: _agg(r) for m, r in rmap[v].items()}} for v, _ in VIEWS}
    return {"model_key": key, "model_path": path, "latency": lat, "views": views}


def load_scenes(
    pack: Path, prompt_json: Path, limit: int | None
) -> list[dict[str, Any]]:
    """Loads scenes from probe_pack aligned with exact per-scene prompts."""
    idx = json.loads((pack / "index.json").read_text())
    qd = json.loads(prompt_json.read_text())
    pmap = {
        (r["condition"], r["case_id"]): r["prompt"]
        for r in qd["protocols"]["ext_only"]["records"]
    }
    scenes = []
    for s in idx["scenes"][:limit] if limit else idx["scenes"]:
        d = np.load(pack / s["npz_file"])
        lneg = {
            vi: build_local_neg_mask(
                d["depth_m"][vi],
                d["target_mask"][vi],
                d["intrinsics"][vi],
                d["cam2base_cv"][vi],
            )
            for _, vi in VIEWS
        }
        scenes.append(
            {
                "condition": s["condition"],
                "case_id": s["case_id"],
                "prompt": pmap[(s["condition"], s["case_id"])],
                "rgb": d["rgb"],
                "depth_m": d["depth_m"],
                "intrinsics": d["intrinsics"],
                "cam2base_cv": d["cam2base_cv"],
                "target_mask": d["target_mask"],
                "edt": {
                    vi: distance_transform_edt(~d["target_mask"][vi]).astype(np.float32)
                    for _, vi in VIEWS
                },
                "local_neg": lneg,
            }
        )
    return scenes


def parse_prompt_spans(prompt: str) -> tuple[str, list[str]]:
    """Parses target noun phrase and optional landmark noun phrases from prompt."""
    body = prompt.strip().rstrip(".")
    m_pick = re.match(r"^pick up\s+(?:the|a|an)?\s*", body, re.IGNORECASE)
    rest = body[m_pick.end() :] if m_pick else body
    m_prep = PREP_RE.search(rest)
    if not m_prep:
        return rest.strip(), []
    target = rest[: m_prep.start()].strip()
    after_prep = rest[m_prep.end() :].strip()
    parts = [
        re.sub(r"^(?:the|a|an)\s+", "", x.strip(), flags=re.IGNORECASE)
        for x in re.split(r"\band\b", after_prep, flags=re.IGNORECASE)
    ]
    return target, [p for p in parts if p]


def _content_word_spans(text: str, sub: str, base_off: int) -> list[tuple[int, int]]:
    """Returns character spans of non-stopword words inside substring `sub`."""
    idx = text.lower().find(sub.lower(), base_off)
    if idx < 0:
        return []
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"[A-Za-z0-9]+", sub):
        if m.group(0).lower() not in STOP_WORDS:
            spans.append((idx + m.start(), idx + m.end()))
    return spans or [(idx, idx + len(sub))]


def _spans_to_rel_idx(
    offsets: list[tuple[int, int]],
    char_spans: list[tuple[int, int]],
    rel_start: int,
    rel_end: int,
) -> list[int]:
    """Maps character spans to token indices relative to text start `t0`."""
    out: list[int] = []
    for ti in range(rel_start, rel_end):
        a, b = offsets[ti]
        if any(b > c0 and a < c1 for c0, c1 in char_spans):
            out.append(ti - rel_start)
    return out


@torch.inference_mode()
def _vlm_prefill_tokenwise(
    model: Any,
    proc: Any,
    img: Image.Image,
    full_prompt: str,
    raw_instruction: str | None,
    layer_slice: slice,
) -> dict[str, Any]:
    """Runs 1-step eager prefill and returns mid-layer token-wise text->vision maps."""
    msg = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": full_prompt}],
        }
    ]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[txt], images=[img], return_tensors="pt").to("cuda:0")
    out = model(
        **inp, output_attentions=True, output_hidden_states=False, use_cache=False
    )
    ids = inp["input_ids"][0]
    vi = torch.where(ids == model.config.image_token_id)[0]
    v0, v1 = int(vi[0]), int(vi[-1]) + 1
    ends = torch.where(ids[v1:] == proc.tokenizer.convert_tokens_to_ids("<|im_end|>"))[
        0
    ]
    t0, t1 = v1 + 1, (v1 + int(ends[0]) if ends.numel() > 0 else int(ids.shape[0]) - 1)
    ms = int(model.config.vision_config.spatial_merge_size)
    gh, gw = (
        int(inp["image_grid_thw"][0, 1]) // ms,
        int(inp["image_grid_thw"][0, 2]) // ms,
    )
    # Average over heads and mid-layers -> (M, gh, gw)
    tok_maps = torch.stack(
        [la[0][:, t0:t1, v0:v1].float().mean(0) for la in out.attentions[layer_slice]],
        dim=0,
    ).mean(0)
    s_tok = tok_maps.reshape(t1 - t0, gh, gw).cpu().numpy()
    spans: dict[str, list[int]] = {"full": list(range(t1 - t0))}
    if raw_instruction is not None:
        marker = "<|vision_end|>"
        after_txt = txt[txt.index(marker) + len(marker) :]
        enc = proc.tokenizer(
            after_txt, return_offsets_mapping=True, add_special_tokens=False
        )
        assert enc["input_ids"] == ids[t0:].tolist(), "Token offset alignment mismatch."
        offsets = enc["offset_mapping"]
        rel_end = t1 - t0
        base_off = after_txt.lower().index(raw_instruction.lower())
        t_str, lm_strs = parse_prompt_spans(raw_instruction)
        spans["instr"] = _spans_to_rel_idx(
            offsets, [(base_off, base_off + len(raw_instruction))], 0, rel_end
        )
        t_idx = _spans_to_rel_idx(
            offsets, _content_word_spans(after_txt, t_str, base_off), 0, rel_end
        )
        spans["target"] = t_idx or spans["instr"]
        lm_char_spans: list[tuple[int, int]] = []
        lm_parts: list[list[int]] = []
        for lm in lm_strs:
            cs = _content_word_spans(after_txt, lm, base_off)
            lm_char_spans.extend(cs)
            p_idx = _spans_to_rel_idx(offsets, cs, 0, rel_end)
            if p_idx:
                lm_parts.append(p_idx)
        spans["landmark"] = _spans_to_rel_idx(offsets, lm_char_spans, 0, rel_end)
        spans["landmark_parts"] = lm_parts  # type: ignore[assignment]
    return {"s_tok": s_tok, "spans": spans, "grid": (gh, gw)}


def _unproject_view(
    depth: np.ndarray, intr: np.ndarray, c2b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unprojects a depth image into 3D base coordinates and returns (pts, valid)."""
    h, w = depth.shape
    fx, fy, cx, cy = (float(v) for v in intr)
    yy, xx = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float32, copy=False)
    pts = np.stack([(xx - cx) * z / fx, (yy - cy) * z / fy, z], axis=-1)
    pts = pts @ c2b[:3, :3].T.astype(np.float32) + c2b[:3, 3].astype(np.float32)
    return pts, (z > 0.05) & (z < 5.0)


def _peak_3d_point(
    py: int, px: int, pts: np.ndarray, valid: np.ndarray
) -> np.ndarray | None:
    """Returns 3D base point at (py, px), or nearest valid pixel within 5x5 window."""
    if valid[py, px]:
        return pts[py, px]
    h, w = valid.shape
    y0, y1 = max(0, py - 2), min(h, py + 3)
    x0, x1 = max(0, px - 2), min(w, px + 3)
    ys, xs = np.nonzero(valid[y0:y1, x0:x1])
    if ys.size == 0:
        return None
    ys, xs = ys + y0, xs + x0
    best = int(np.argmin((ys - py) ** 2 + (xs - px) ** 2))
    return pts[ys[best], xs[best]]


def _project_score_between_views(
    src_map: np.ndarray,
    dst_pts: np.ndarray,
    dst_valid: np.ndarray,
    src_depth: np.ndarray,
    src_intr: np.ndarray,
    src_c2b: np.ndarray,
    depth_tol_m: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects dst 3D points into src view, checks visibility, bilinearly samples."""
    h, w = src_map.shape
    b2s = np.linalg.inv(src_c2b).astype(np.float32)
    p_src = dst_pts @ b2s[:3, :3].T + b2s[:3, 3]
    z_proj = p_src[..., 2]
    fx, fy, cx, cy = (float(v) for v in src_intr)
    u = p_src[..., 0] * fx / np.maximum(z_proj, 1e-6) + cx
    v = p_src[..., 1] * fy / np.maximum(z_proj, 1e-6) + cy
    inb = (
        dst_valid
        & (z_proj > 0.05)
        & (u >= 0.0)
        & (u <= w - 1.0)
        & (v >= 0.0)
        & (v <= h - 1.0)
    )
    ui = np.clip(np.round(u).astype(np.int32), 0, w - 1)
    vi = np.clip(np.round(v).astype(np.int32), 0, h - 1)
    d_src = src_depth[vi, ui]
    covis = inb & (d_src > 0.05) & (np.abs(z_proj - d_src) < depth_tol_m)
    gx = (2.0 * u / (w - 1.0) - 1.0).astype(np.float32)
    gy = (2.0 * v / (h - 1.0) - 1.0).astype(np.float32)
    grid = torch.from_numpy(np.stack([gx, gy], axis=-1))[None]
    inp = torch.from_numpy(src_map.astype(np.float32, copy=False))[None, None]
    sampled = F.grid_sample(
        inp, grid, mode="bilinear", padding_mode="border", align_corners=True
    )[0, 0].numpy()
    return sampled, covis


def _eval_3d_points(
    pts: np.ndarray,
    scores: np.ndarray,
    tm: np.ndarray,
    ln: np.ndarray,
    has_fg: bool,
) -> dict[str, Any]:
    """Evaluates 3D point-cloud scalar scores on peak hit, 3D dist, and AUROC."""
    if scores.size == 0 or not tm.any():
        return {
            "peak_in_mask": float("nan"),
            "peak_le2cm": float("nan"),
            "peak_le5cm": float("nan"),
            "peak_dist_3d_cm": float("nan"),
            "auroc": float("nan"),
            "auroc_local": float("nan"),
            "has_fg": has_fg,
        }
    pk = int(np.argmax(scores))
    hit = bool(tm[pk])
    if hit:
        d_cm = 0.0
    else:
        d_cm = float(np.linalg.norm(pts[tm] - pts[pk], axis=-1).min() * 100.0)
    return {
        "peak_in_mask": float(hit),
        "peak_le2cm": float(d_cm <= 2.0),
        "peak_le5cm": float(d_cm <= 5.0),
        "peak_dist_3d_cm": d_cm,
        "auroc": auroc_exact(scores, tm, ~tm),
        "auroc_local": auroc_exact(scores, tm, ln),
        "has_fg": has_fg,
    }


def _agg_3d(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates 3D point-cloud metrics overall and by condition."""
    keys = (
        "peak_in_mask",
        "peak_le2cm",
        "peak_le5cm",
        "peak_dist_3d_cm",
        "auroc",
        "auroc_local",
    )

    def _m(xs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(xs)}
        for k in keys:
            vs = [float(x[k]) for x in xs if not np.isnan(float(x[k]))]
            out[k] = round(float(np.mean(vs)), 4) if vs else float("nan")
        ds = [
            float(x["peak_dist_3d_cm"])
            for x in xs
            if not np.isnan(float(x["peak_dist_3d_cm"]))
        ]
        if ds:
            out["med_dist_3d_cm"] = round(float(np.median(ds)), 2)
        fg = [
            float(x["auroc_local"])
            for x in xs
            if x["has_fg"] and not np.isnan(float(x["auroc_local"]))
        ]
        if fg:
            out["auroc_local_fg_only"] = round(float(np.mean(fg)), 4)
        return out

    by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_c[r["condition"]].append(r)
    return {"overall": _m(recs), "by_condition": {c: _m(by_c[c]) for c in sorted(by_c)}}


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Computes cosine similarity between two flattened arrays."""
    fa, fb = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    den = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return float(np.dot(fa, fb) / den) if den > 1e-12 else 0.0


def _entity_pair_metrics(
    p_t: np.ndarray,
    p_l: np.ndarray,
    s_t: np.ndarray,
    s_l: np.ndarray,
    pts: np.ndarray,
    valid: np.ndarray,
    h: int,
    w: int,
) -> dict[str, float]:
    """Measures spatial separation and map dissimilarity between target & landmark."""
    st_up, sl_up = _up(s_t, h, w), _up(s_l, h, w)
    ty, tx = divmod(int(np.argmax(st_up)), w)
    ly, lx = divmod(int(np.argmax(sl_up)), w)
    sep_px = float(np.hypot(ty - ly, tx - lx))
    pt_t = _peak_3d_point(ty, tx, pts, valid)
    pt_l = _peak_3d_point(ly, lx, pts, valid)
    sep_cm = (
        float(np.linalg.norm(pt_t - pt_l) * 100.0)
        if (pt_t is not None and pt_l is not None)
        else float("nan")
    )
    t5 = st_up >= float(np.quantile(st_up, 0.95))
    l5 = sl_up >= float(np.quantile(sl_up, 0.95))
    cos_signed = _cos_sim(s_t, s_l)
    cos_pos = _cos_sim(np.maximum(s_t, 0.0), np.maximum(s_l, 0.0))
    cos_raw = _cos_sim(_norm(p_t), _norm(p_l))
    return {
        "sep_px": round(sep_px, 2),
        "sep_3d_cm": round(sep_cm, 2) if not np.isnan(sep_cm) else float("nan"),
        "cos_signed": round(cos_signed, 4),
        "cos_dissim_signed": round(1.0 - cos_signed, 4),
        "cos_pos": round(cos_pos, 4),
        "cos_dissim_pos": round(1.0 - cos_pos, 4),
        "cos_raw": round(cos_raw, 4),
        "top5_iou": round(float((t5 & l5).sum() / max(int((t5 | l5).sum()), 1)), 4),
    }


def _summarize_dicts(
    rows: list[dict[str, Any]], keys: tuple[str, ...]
) -> dict[str, Any]:
    """Computes mean and median summary statistics for numeric fields."""
    out: dict[str, Any] = {"n": len(rows)}
    for k in keys:
        vs = [float(r[k]) for r in rows if not np.isnan(float(r[k]))]
        if vs:
            out[f"{k}_mean"] = round(float(np.mean(vs)), 4)
            out[f"{k}_med"] = round(float(np.median(vs)), 4)
    return out


def evaluate_entity_and_3d(
    key: str,
    path: str,
    scenes: list[dict[str, Any]],
    run_hires: bool,
) -> dict[str, Any]:
    """Runs Follow-up Probe H2b: entity disentanglement, 504x896 check, 3D consensus."""
    model, proc = _load_vlm(path, "eager")
    nl = int(getattr(model.config, "text_config", model.config).num_hidden_layers)
    mid = slice(nl // 3, (2 * nl) // 3)
    h, w = 360, 640

    # Q1 + Q3 storage
    span_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ent_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fuse_2d: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fuse_3d: dict[str, list[dict[str, Any]]] = defaultdict(list)
    covis_stats: list[dict[str, float]] = []
    hires_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    s_imgs_360: list[Image.Image] = []
    s_imgs_504: list[Image.Image] = []
    s_prompts: list[str] = []

    for si, sc in enumerate(scenes):
        raw_p = sc["prompt"]
        p_b = PROMPT_B.format(p=raw_p)
        null_b = PROMPT_B.format(p=NULL_PROMPT)
        pts_v: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        maps_v: dict[int, dict[str, np.ndarray]] = {0: {}, 1: {}}
        for vn, vi in VIEWS:
            img = Image.fromarray(sc["rgb"][vi])
            if vi == 0 and si < 10:
                s_imgs_360.append(img)
                s_imgs_504.append(img.resize((896, 504), Image.Resampling.BICUBIC))
                s_prompts.append(raw_p)
            pts, val = _unproject_view(
                sc["depth_m"][vi], sc["intrinsics"][vi], sc["cam2base_cv"][vi]
            )
            pts_v[vi] = (pts, val)
            tm, edt, (ln, fg) = (
                sc["target_mask"][vi],
                sc["edt"][vi],
                sc["local_neg"][vi],
            )
            meta = {
                "condition": sc["condition"],
                "case_id": sc["case_id"],
                "has_fg": fg,
            }

            # Prompt A & Prompt B 1-step prefills
            oa = _vlm_prefill_tokenwise(model, proc, img, raw_p, raw_p, mid)
            ona = _vlm_prefill_tokenwise(model, proc, img, NULL_PROMPT, None, mid)
            ob = _vlm_prefill_tokenwise(model, proc, img, p_b, raw_p, mid)
            onb = _vlm_prefill_tokenwise(model, proc, img, null_b, None, mid)
            na_norm = _norm(ona["s_tok"].mean(0))
            nb_norm = _norm(onb["s_tok"].mean(0))

            for tag, obj, nn in (("A", oa, na_norm), ("B", ob, nb_norm)):
                st = obj["s_tok"]
                sp = obj["spans"]
                p_full = st.mean(0)
                p_tgt = st[sp["target"]].mean(0)
                s_full = _norm(p_full) - nn
                s_tgt = _norm(p_tgt) - nn
                maps_v[vi][f"{tag}_full"] = _up(s_full, h, w)
                maps_v[vi][f"{tag}_target"] = _up(s_tgt, h, w)
                if vi == 0:
                    span_recs[f"{tag}_full"].append(
                        {**meta, **eval_scalar_map(s_full, tm, ln, edt)}
                    )
                    span_recs[f"{tag}_target"].append(
                        {**meta, **eval_scalar_map(s_tgt, tm, ln, edt)}
                    )
                    if sp["landmark"]:
                        p_lm = st[sp["landmark"]].mean(0)
                        s_lm = _norm(p_lm) - nn
                        span_recs[f"{tag}_landmark_spatial"].append(
                            {**meta, **eval_scalar_map(s_lm, tm, ln, edt)}
                        )
                        em = _entity_pair_metrics(
                            p_tgt, p_lm, s_tgt, s_lm, pts, val, h, w
                        )
                        ent_rows[tag].append(
                            {
                                "condition": sc["condition"],
                                "case_id": sc["case_id"],
                                "prompt": raw_p,
                                **em,
                            }
                        )
                        lm_parts = sp["landmark_parts"]
                        if len(lm_parts) >= 2:
                            p_l0 = st[lm_parts[0]].mean(0)
                            p_l1 = st[lm_parts[1]].mean(0)
                            em_ll = _entity_pair_metrics(
                                p_l0,
                                p_l1,
                                _norm(p_l0) - nn,
                                _norm(p_l1) - nn,
                                pts,
                                val,
                                h,
                                w,
                            )
                            ent_rows[f"{tag}_lm_vs_lm"].append(
                                {
                                    "condition": sc["condition"],
                                    "case_id": sc["case_id"],
                                    **em_ll,
                                }
                            )

        # Q3: 3D multi-view consensus between ext (0) and wrist_0 (1)
        pts_e, val_e = pts_v[0]
        pts_w, val_w = pts_v[1]
        tm_e, edt_e, (ln_e, fg_e) = (
            sc["target_mask"][0],
            sc["edt"][0],
            sc["local_neg"][0],
        )
        tm_w, edt_w, (ln_w, fg_w) = (
            sc["target_mask"][1],
            sc["edt"][1],
            sc["local_neg"][1],
        )
        meta_e = {
            "condition": sc["condition"],
            "case_id": sc["case_id"],
            "has_fg": fg_e,
        }
        meta_w = {
            "condition": sc["condition"],
            "case_id": sc["case_id"],
            "has_fg": fg_w,
        }
        meta_u = {
            "condition": sc["condition"],
            "case_id": sc["case_id"],
            "has_fg": fg_e or fg_w,
        }

        for mkey in ("A_full", "B_full", "A_target", "B_target"):
            se, sw = maps_v[0][mkey], maps_v[1][mkey]
            sw_on_e, cov_e = _project_score_between_views(
                sw,
                pts_e,
                val_e,
                sc["depth_m"][1],
                sc["intrinsics"][1],
                sc["cam2base_cv"][1],
            )
            se_on_w, cov_w = _project_score_between_views(
                se,
                pts_w,
                val_w,
                sc["depth_m"][0],
                sc["intrinsics"][0],
                sc["cam2base_cv"][0],
            )
            if mkey == "A_full":
                covis_stats.append(
                    {
                        "ext_covis_frac": float(cov_e.mean()),
                        "ext_target_covis_frac": float(
                            (cov_e & tm_e).sum() / max(int(tm_e.sum()), 1)
                        ),
                        "wrist_covis_frac": float(cov_w.mean()),
                        "wrist_target_covis_frac": float(
                            (cov_w & tm_w).sum() / max(int(tm_w.sum()), 1)
                        ),
                    }
                )
            se_pos, sw_pos = np.maximum(se, 0.0), np.maximum(sw, 0.0)
            sw_on_e_pos = np.maximum(sw_on_e, 0.0)
            se_on_w_pos = np.maximum(se_on_w, 0.0)

            e_mean = np.where(cov_e, 0.5 * se + 0.5 * sw_on_e, se)
            e_geo = np.where(cov_e, np.sqrt(se_pos * sw_on_e_pos), se_pos)
            e_geo_cov = np.where(cov_e, np.sqrt(se_pos * sw_on_e_pos), 0.0)
            w_mean = np.where(cov_w, 0.5 * sw + 0.5 * se_on_w, sw)
            w_geo = np.where(cov_w, np.sqrt(sw_pos * se_on_w_pos), sw_pos)
            w_geo_cov = np.where(cov_w, np.sqrt(sw_pos * se_on_w_pos), 0.0)

            fuse_2d[f"{mkey}_ext_single"].append(
                {**meta_e, **eval_scalar_map(se, tm_e, ln_e, edt_e)}
            )
            fuse_2d[f"{mkey}_wrist_single"].append(
                {**meta_w, **eval_scalar_map(sw, tm_w, ln_w, edt_w)}
            )
            fuse_2d[f"{mkey}_ext_fuse_mean"].append(
                {**meta_e, **eval_scalar_map(e_mean, tm_e, ln_e, edt_e)}
            )
            fuse_2d[f"{mkey}_ext_fuse_geomean"].append(
                {**meta_e, **eval_scalar_map(e_geo, tm_e, ln_e, edt_e)}
            )
            fuse_2d[f"{mkey}_ext_fuse_geomean_covis"].append(
                {**meta_e, **eval_scalar_map(e_geo_cov, tm_e, ln_e, edt_e)}
            )
            fuse_2d[f"{mkey}_wrist_fuse_mean"].append(
                {**meta_w, **eval_scalar_map(w_mean, tm_w, ln_w, edt_w)}
            )
            fuse_2d[f"{mkey}_wrist_fuse_geomean"].append(
                {**meta_w, **eval_scalar_map(w_geo, tm_w, ln_w, edt_w)}
            )
            fuse_2d[f"{mkey}_wrist_fuse_geomean_covis"].append(
                {**meta_w, **eval_scalar_map(w_geo_cov, tm_w, ln_w, edt_w)}
            )

            # Unified 3D point cloud (ext valid U wrist valid)
            u_pts = np.concatenate([pts_e[val_e], pts_w[val_w]], axis=0)
            u_tm = np.concatenate([tm_e[val_e], tm_w[val_w]], axis=0)
            u_ln = np.concatenate([ln_e[val_e], ln_w[val_w]], axis=0)
            fuse_3d[f"{mkey}_3d_ext_single"].append(
                {
                    **meta_e,
                    **_eval_3d_points(
                        pts_e[val_e], se[val_e], tm_e[val_e], ln_e[val_e], fg_e
                    ),
                }
            )
            fuse_3d[f"{mkey}_3d_wrist_single"].append(
                {
                    **meta_w,
                    **_eval_3d_points(
                        pts_w[val_w], sw[val_w], tm_w[val_w], ln_w[val_w], fg_w
                    ),
                }
            )
            fuse_3d[f"{mkey}_3d_union_mean"].append(
                {
                    **meta_u,
                    **_eval_3d_points(
                        u_pts,
                        np.concatenate([e_mean[val_e], w_mean[val_w]]),
                        u_tm,
                        u_ln,
                        fg_e or fg_w,
                    ),
                }
            )
            fuse_3d[f"{mkey}_3d_union_geomean"].append(
                {
                    **meta_u,
                    **_eval_3d_points(
                        u_pts,
                        np.concatenate([e_geo[val_e], w_geo[val_w]]),
                        u_tm,
                        u_ln,
                        fg_e or fg_w,
                    ),
                }
            )
            fuse_3d[f"{mkey}_3d_union_geomean_covis"].append(
                {
                    **meta_u,
                    **_eval_3d_points(
                        u_pts,
                        np.concatenate([e_geo_cov[val_e], w_geo_cov[val_w]]),
                        u_tm,
                        u_ln,
                        fg_e or fg_w,
                    ),
                }
            )

        # Q2: Higher resolution 504x896 (18x32 patches) on ext view
        if run_hires:
            img_hi = Image.fromarray(sc["rgb"][0]).resize(
                (896, 504), Image.Resampling.BICUBIC
            )
            oah = _vlm_prefill_tokenwise(model, proc, img_hi, raw_p, raw_p, mid)
            onah = _vlm_prefill_tokenwise(model, proc, img_hi, NULL_PROMPT, None, mid)
            obh = _vlm_prefill_tokenwise(model, proc, img_hi, p_b, raw_p, mid)
            onbh = _vlm_prefill_tokenwise(model, proc, img_hi, null_b, None, mid)
            nah = _norm(onah["s_tok"].mean(0))
            nbh = _norm(onbh["s_tok"].mean(0))
            for tag, obj, nn in (("A", oah, nah), ("B", obh, nbh)):
                st, sp = obj["s_tok"], obj["spans"]
                hires_recs[f"{tag}_full_504x896"].append(
                    {
                        **meta_e,
                        **eval_scalar_map(_norm(st.mean(0)) - nn, tm_e, ln_e, edt_e),
                    }
                )
                hires_recs[f"{tag}_target_504x896"].append(
                    {
                        **meta_e,
                        **eval_scalar_map(
                            _norm(st[sp["target"]].mean(0)) - nn, tm_e, ln_e, edt_e
                        ),
                    }
                )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    lat: dict[str, Any] = {}
    if run_hires:
        lat["res_360x640_eager"] = _bench_vlm(path, s_imgs_360, s_prompts, "eager")
        lat["res_360x640_sdpa"] = _bench_vlm(path, s_imgs_360, s_prompts, "sdpa")
        lat["res_504x896_eager"] = _bench_vlm(path, s_imgs_504, s_prompts, "eager")
        lat["res_504x896_sdpa"] = _bench_vlm(path, s_imgs_504, s_prompts, "sdpa")

    ekeys = (
        "sep_px",
        "sep_3d_cm",
        "cos_signed",
        "cos_dissim_signed",
        "cos_pos",
        "cos_dissim_pos",
        "cos_raw",
        "top5_iou",
    )
    out: dict[str, Any] = {
        "model_key": key,
        "model_path": path,
        "n_layers": nl,
        "mid_layers": [mid.start, mid.stop],
        "q1_entity_disentanglement": {
            k: {"summary": _summarize_dicts(v, ekeys), "per_scene": v}
            for k, v in ent_rows.items()
        },
        "q1_span_localization_ext": {k: _agg(v) for k, v in span_recs.items()},
        "q3_covisibility_stats": _summarize_dicts(
            covis_stats,
            (
                "ext_covis_frac",
                "ext_target_covis_frac",
                "wrist_covis_frac",
                "wrist_target_covis_frac",
            ),
        ),
        "q3_multiview_2d": {k: _agg(v) for k, v in fuse_2d.items()},
        "q3_multiview_3d": {k: _agg_3d(v) for k, v in fuse_3d.items()},
    }
    if run_hires:
        out["q2_hires_504x896_ext"] = {
            "grid_360x640": [13, 23],
            "grid_504x896": [18, 32],
            "latency": lat,
            "methods_360x640": {
                k: _agg(span_recs[k])
                for k in ("A_full", "A_target", "B_full", "B_target")
            },
            "methods_504x896": {k: _agg(v) for k, v in hires_recs.items()},
        }
    return out


def main() -> None:
    """CLI entrypoint for Pre-Experiment H2 / H2b scalar firewall probe."""
    base = Path("/mnt/public/daibo/pickup/evaluations")
    ap = argparse.ArgumentParser(
        description="H2 / H2b Visual Firewall scalar relevance probe."
    )
    ap.add_argument(
        "--mode",
        choices=("default", "entity_and_3d"),
        default="default",
    )
    ap.add_argument(
        "--probe-pack",
        type=Path,
        default=base / "exp3_3d_expert_probe_20261215/probe_pack",
    )
    ap.add_argument(
        "--prompt-json",
        type=Path,
        default=base / "exp3_qwen35_scaling_20261215/qwen35_0.8b.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=base / "arch_v3_preexp_20261216/h2_scalar_firewall",
    )
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--hires-models", nargs="*", default=["qwen25_vl_3b"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes(args.probe_pack, args.prompt_json, args.limit)
    summary: dict[str, Any] = {
        "mode": args.mode,
        "num_scenes": len(scenes),
        "models": {},
    }
    for mk in args.models:
        t0 = time.perf_counter()
        if args.mode == "entity_and_3d":
            res = evaluate_entity_and_3d(
                mk, MODELS[mk], scenes, run_hires=(mk in args.hires_models)
            )
        else:
            fn = evaluate_gdino if mk == "grounding_dino_tiny" else evaluate_vlm
            res = fn(mk, MODELS[mk], scenes)
        res["wall_time_s"] = round(time.perf_counter() - t0, 1)
        summary["models"][mk] = res
        (args.out_dir / f"{mk}.json").write_text(json.dumps(res, indent=2))
        print(f"[DONE] {mk} ({args.mode}) in {res['wall_time_s']}s", flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
