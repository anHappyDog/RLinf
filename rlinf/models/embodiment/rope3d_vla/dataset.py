# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shard/VLM-scalar cache builders, dataset, and balanced sampler for RoPE3D-VLA."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import re
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from rlinf.data.datasets.openpi_official.action_space import (
    EE_LOCAL_REPRESENTATION,
    encode_actions,
    rotation_to_6d,
)

from .model import (
    compute_observer_axes_base,
    lift_multiview_depth_to_tokens,
    resolve_primitive_id,
)

SEG_TARGET, SEG_DEST = 1, 2
DEFAULT_MAX_GRIPPER_WIDTH_M = 0.0868
NULL_PROMPT = "Describe the image."
_STOP = frozenset(
    "the a an of and to in on onto into inside at from with it that this up down "
    "over above next top pick grasp grab lift place put stack move drop set then "
    "open close pull push slide turn switch press click off".split()
)
_SPLIT_RE = re.compile(
    r"\b(?:and\s+(?:place|put|stack|drop|move|set)\b.*?"
    r"\b(?:onto|on top of|into|inside|over|above|next to|on|in|to)\b|"
    r"(?:onto|on top of|into|inside|over|above)\b)",
    re.IGNORECASE,
)
_PREP_RE = re.compile(
    r"\b(?:onto|on top of|into|inside|over|above|next to|on|in|to)\b", re.IGNORECASE
)
_LOC_RE = re.compile(
    r"(?<![\w-])(?:between|from|next\s+to|in\s+front\s+of|behind|near|beside|"
    r"to\s+the\s+(?:left|right)\s+of|on\s+the|in\s+the)(?![\w-])",
    re.IGNORECASE,
)
_SHARD_TENSOR_KEYS = (
    "p_scene",
    "n_scene",
    "log_rho",
    "conf",
    "scene_valid",
    "seg_ids",
    "p_ee",
    "r_ee",
    "grip",
    "prev_delta",
    "obs_axes",
    "actions",
    "action_mask",
)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64).reshape(4))
    s = 2.0 / max(w * w + x * x + y * y + z * z, 1e-12)
    wx, wy, wz, xx, xy, xz = (
        w * x * s,
        w * y * s,
        w * z * s,
        x * x * s,
        x * y * s,
        x * z * s,
    )
    yy, yz, zz = y * y * s, y * z * s, z * z * s
    r0, r1, r2 = (
        [1 - yy - zz, xy - wz, xz + wy],
        [xy + wz, 1 - xx - zz, yz - wx],
        [xz - wy, yz + wx, 1 - xx - yy],
    )
    return np.array([r0, r1, r2], dtype=np.float64)


def _spans(text: str, off: int = 0) -> list[tuple[int, int]]:
    return [
        (off + m.start(), off + m.end())
        for m in re.finditer(r"[A-Za-z0-9]+", text)
        if m.group(0).lower() not in _STOP
    ]


def parse_entity_token_roles(
    prompt: str, tokenizer: Any | None = None, *, max_tokens: int = 32
) -> dict[str, Any]:
    """Parse prompt into token IDs, valid mask, and target/dest content token indices."""
    clean = prompt.strip()
    ms = _SPLIT_RE.search(clean)
    if ms is not None:
        src_s, dst_s, dst_off = clean[: ms.start()], clean[ms.end() :], ms.end()
    elif re.match(
        r"^\s*(?:place|put|stack|move|drop|set|push|slide)\b", clean, re.IGNORECASE
    ):
        mp_ = _PREP_RE.search(clean)
        src_s, dst_s, dst_off = (
            (clean[: mp_.start()], clean[mp_.end() :], mp_.end())
            if mp_
            else (clean, "", len(clean))
        )
    else:
        src_s, dst_s, dst_off = clean, "", len(clean)
    ml = _LOC_RE.search(src_s)
    if ml is not None and _spans(src_s[: ml.start()]):
        src_s = src_s[: ml.start()]
    src_sp, dst_sp = (
        _spans(src_s) or [(0, len(clean))],
        (_spans(dst_s, dst_off) if dst_s.strip() else []),
    )
    if tokenizer is not None:
        enc = tokenizer(
            clean,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
        )
        raw_ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    else:
        ws = list(re.finditer(r"\S+", clean))[:max_tokens]
        raw_ids = [
            int.from_bytes(
                hashlib.blake2b(w.group(0).lower().encode(), digest_size=4).digest(),
                "little",
            )
            % 65536
            for w in ws
        ]
        offsets = [(w.start(), w.end()) for w in ws]
    n = len(raw_ids)
    t_idx = [
        i
        for i, (a, b) in enumerate(offsets)
        if any(b > c0 and a < c1 for c0, c1 in src_sp)
    ]
    d_idx = [
        i
        for i, (a, b) in enumerate(offsets)
        if any(b > c0 and a < c1 for c0, c1 in dst_sp)
    ]
    return {
        "prompt": clean,
        "input_ids": raw_ids + [0] * (max_tokens - n),
        "valid_mask": [True] * n + [False] * (max_tokens - n),
        "target_indices": t_idx or list(range(n)),
        "dest_indices": d_idx,
        "num_tokens": n,
    }


def _load_embed_weight(vlm_path: Path) -> torch.Tensor:
    from safetensors import safe_open

    idx_p = vlm_path / "model.safetensors.index.json"
    if idx_p.is_file():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        k = next(k for k in wm if k.endswith("embed_tokens.weight"))
        with safe_open(vlm_path / wm[k], framework="pt", device="cpu") as f:
            return f.get_tensor(k)
    with safe_open(vlm_path / "model.safetensors", framework="pt", device="cpu") as f:
        return f.get_tensor(
            next(k for k in f.keys() if k.endswith("embed_tokens.weight"))
        )


def _find_subspan_last(seq: list[int], sub: list[int]) -> tuple[int, int]:
    """Find the last exact or boundary-merged occurrence of ``sub`` in ``seq``."""
    if not sub or len(sub) > len(seq):
        raise RuntimeError(
            f"Empty or overlong subspan (sub={len(sub)}, seq={len(seq)})"
        )
    best: tuple[int, int] | None = None
    for k in range(len(seq) - len(sub), -1, -1):
        if seq[k : k + len(sub)] == sub:
            best = (k, k + len(sub))
            break
    if len(sub) >= 2:
        tail = sub[1:]
        for k in range(len(seq) - len(tail), 0, -1):
            if seq[k : k + len(tail)] == tail:
                cand = (k - 1, k + len(tail))
                if best is None or cand[0] > best[0]:
                    best = cand
                break
    if best is not None:
        return best
    raise RuntimeError(
        f"Failed to align Echo-Prefill 2nd copy token span (sub_len={len(sub)}, seq_len={len(seq)})"
    )


def _load_vlm_model_and_processor(
    vlm_model_path: str | Path,
    device: str,
    *,
    attn_implementation: str = "eager",
) -> tuple[Any, Any, str]:
    """Load a frozen Qwen-VL model and its processor on ``device``."""
    import transformers
    from transformers import AutoConfig, AutoProcessor

    mp_ = str(Path(vlm_model_path).expanduser().resolve())
    mtype = AutoConfig.from_pretrained(mp_).model_type
    cls_name = (
        "Qwen2_5_VLForConditionalGeneration"
        if mtype == "qwen2_5_vl"
        else "Qwen3VLForConditionalGeneration"
    )
    cls = getattr(transformers, cls_name, None)
    if cls is None:
        raise ImportError(
            f"{cls_name} is unavailable in transformers=={transformers.__version__}"
        )
    model = cls.from_pretrained(
        mp_,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        device_map=device,
    ).eval()
    return model, AutoProcessor.from_pretrained(mp_), mtype


@torch.inference_mode()
def extract_vlm_text_embeddings(
    prompts: Sequence[str],
    *,
    vlm_model_path: str | Path | None = None,
    max_tokens: int = 32,
    fallback_dim: int = 256,
    text_repr_mode: str = "embed",
    text_layer_frac: float = 0.75,
    device: str | None = None,
    batch_size: int = 64,
    vlm_model: Any = None,
    vlm_processor: Any = None,
) -> dict[str, Any]:
    """Build frozen prompt text embeddings (static ``embed`` or text-only ``echo_hidden``)."""
    if text_repr_mode not in ("embed", "echo_hidden"):
        raise ValueError(f"Unsupported text_repr_mode={text_repr_mode!r}")
    if not (0.0 < float(text_layer_frac) <= 1.0):
        raise ValueError(f"text_layer_frac must be in (0, 1], got {text_layer_frac!r}")
    if text_repr_mode == "echo_hidden":
        if vlm_model is None or vlm_processor is None:
            if vlm_model_path is None:
                raise ValueError(
                    "text_repr_mode='echo_hidden' requires vlm_model_path or (vlm_model, vlm_processor)"
                )
            dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            vlm_model, vlm_processor, _ = _load_vlm_model_and_processor(
                vlm_model_path, dev, attn_implementation="sdpa"
            )
        dev_m = next(vlm_model.parameters()).device
        tok = vlm_processor.tokenizer
        tcfg = getattr(vlm_model.config, "text_config", vlm_model.config)
        nl = int(tcfg.num_hidden_layers)
        tdim = int(tcfg.hidden_size)
        layer_idx = max(1, min(nl, int(round(nl * float(text_layer_frac)))))
        parsed = [
            parse_entity_token_roles(p, tok, max_tokens=max_tokens) for p in prompts
        ]
        embs = torch.zeros((len(parsed), max_tokens, tdim), dtype=torch.float16)
        valid = torch.zeros((len(parsed), max_tokens), dtype=torch.bool)
        if not parsed:
            return {
                "embeds": embs,
                "valid_mask": valid,
                "parsed": parsed,
                "text_dim": tdim,
                "text_repr_mode": text_repr_mode,
                "text_layer_frac": float(text_layer_frac),
            }
        prev_pad_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "right"
        try:
            bs = max(1, int(batch_size))
            for st in range(0, len(parsed), bs):
                chunk = parsed[st : st + bs]
                chats = [
                    vlm_processor.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{it['prompt']}\n{it['prompt']}",
                                    }
                                ],
                            }
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for it in chunk
                ]
                inp = tok(chats, return_tensors="pt", padding=True).to(dev_m)
                out = vlm_model(
                    **inp,
                    output_attentions=False,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hs_layer = out.hidden_states[layer_idx]
                ids_b = inp["input_ids"]
                am_b = inp["attention_mask"]
                im_end = tok.convert_tokens_to_ids("<|im_end|>")
                for bi, it in enumerate(chunk):
                    n = int(it["num_tokens"])
                    if not n:
                        continue
                    valid[st + bi, :n] = True
                    vpos = torch.nonzero(am_b[bi].bool(), as_tuple=False).squeeze(-1)
                    vids = ids_b[bi, vpos].tolist()
                    if isinstance(im_end, int) and im_end in vids:
                        # Trim to the last user turn end (before assistant generation header).
                        cut = len(vids) - 1 - vids[::-1].index(im_end)
                        vpos = vpos[:cut]
                        vids = vids[:cut]
                    s0, s1 = _find_subspan_last(vids, it["input_ids"][:n])
                    sel_pos = vpos[s0:s1]
                    embs[st + bi, :n] = hs_layer[bi, sel_pos].to(
                        device="cpu", dtype=torch.float16
                    )
        finally:
            tok.padding_side = prev_pad_side
        return {
            "embeds": embs,
            "valid_mask": valid,
            "parsed": parsed,
            "text_dim": tdim,
            "text_repr_mode": text_repr_mode,
            "text_layer_frac": float(text_layer_frac),
        }

    tok, ew = None, None
    if vlm_model_path is not None:
        from transformers import AutoTokenizer

        mp_ = Path(vlm_model_path).expanduser().resolve()
        tok, ew = (
            AutoTokenizer.from_pretrained(str(mp_), use_fast=True),
            _load_embed_weight(mp_),
        )
        tdim = int(ew.shape[1])
    else:
        tdim = int(fallback_dim)
    parsed = [parse_entity_token_roles(p, tok, max_tokens=max_tokens) for p in prompts]
    embs = torch.zeros((len(parsed), max_tokens, tdim), dtype=torch.float16)
    valid = torch.zeros((len(parsed), max_tokens), dtype=torch.bool)
    for i, it in enumerate(parsed):
        n = it["num_tokens"]
        if not n:
            continue
        valid[i, :n] = True
        if ew is not None:
            embs[i, :n] = ew[torch.tensor(it["input_ids"][:n], dtype=torch.long)].to(
                torch.float16
            )
        else:
            for j, tid in enumerate(it["input_ids"][:n]):
                v = torch.randn(
                    (tdim,), generator=torch.Generator().manual_seed(int(tid) + 1)
                )
                embs[i, j] = (v / v.norm().clamp_min(1e-6)).to(torch.float16)
    return {
        "embeds": embs,
        "valid_mask": valid,
        "parsed": parsed,
        "text_dim": tdim,
        "text_repr_mode": text_repr_mode,
        "text_layer_frac": float(text_layer_frac),
    }


def build_vlm_text_cache(
    shard_dir: str | Path,
    vlm_model_path: str | Path,
    *,
    text_cache_file: str = "text_cache_echo_hidden.pt",
    text_repr_mode: str = "echo_hidden",
    text_layer_frac: float = 0.75,
    device: str = "cuda:0",
    batch_size: int = 64,
) -> Path:
    """Build an alternate frozen VLM text cache aligned to existing shard ``prompt_id``s."""
    root = Path(shard_dir).expanduser().resolve()
    mf = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    base_tc = torch.load(root / "text_cache.pt", map_location="cpu", weights_only=False)
    prompts = [p["prompt"] for p in base_tc["parsed"]]
    tc = extract_vlm_text_embeddings(
        prompts,
        vlm_model_path=vlm_model_path,
        max_tokens=int(mf["max_text_tokens"]),
        text_repr_mode=text_repr_mode,
        text_layer_frac=text_layer_frac,
        device=device,
        batch_size=batch_size,
    )
    out_p = root / text_cache_file
    tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
    torch.save(tc, tmp_p)
    os.replace(tmp_p, out_p)
    return out_p


@dataclass(frozen=True)
class VlmHeadProfile:
    """Calibrated VLM text-to-vision grounding heads and normalization contract."""

    heads: tuple[tuple[int, int], ...]
    joint_scale: bool = True
    model_type: str | None = None

    def __post_init__(self) -> None:
        if not self.heads:
            raise ValueError("VlmHeadProfile.heads must be non-empty")
        for pair in self.heads:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for v in pair
                )
            ):
                raise ValueError(f"Invalid (layer, head) pair: {pair!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return {
            "heads": [[l_i, h_i] for l_i, h_i in self.heads],
            "joint_scale": bool(self.joint_scale),
            "model_type": self.model_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VlmHeadProfile:
        """Deserialize and validate profile from a dictionary."""
        raw = data.get("heads")
        if not isinstance(raw, list) or not raw:
            raise ValueError("VlmHeadProfile requires a non-empty 'heads' list")
        parsed: list[tuple[int, int]] = []
        for item in raw:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for v in item
                )
            ):
                raise ValueError(f"Invalid head entry: {item!r}")
            parsed.append((item[0], item[1]))
        js = data.get("joint_scale", True)
        if not isinstance(js, bool):
            raise ValueError(f"joint_scale must be bool, got {js!r}")
        mt = data.get("model_type")
        if mt is not None and not isinstance(mt, str):
            raise ValueError(f"model_type must be str or None, got {mt!r}")
        return cls(heads=tuple(parsed), joint_scale=js, model_type=mt)


def load_vlm_head_profile(path: str | Path) -> VlmHeadProfile:
    """Load and validate a ``VlmHeadProfile`` JSON file."""
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return VlmHeadProfile.from_dict(data)


def score_vlm_grounding_heads(
    attn_prompt: torch.Tensor,
    attn_null: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-head target-vs-background z-contrast ``[L, H]`` for calibration."""
    if attn_prompt.ndim != 4 or attn_null.shape != attn_prompt.shape:
        raise ValueError("Expected matching [L, H, gh, gw] attention tensors")
    mg = target_mask.to(device=attn_prompt.device, dtype=torch.bool)
    if mg.shape != attn_prompt.shape[-2:] or not mg.any() or mg.all():
        raise ValueError("target_mask must match [gh, gw] with both fg and bg pixels")
    pp = attn_prompt.float()
    pn = attn_null.float()
    pp = pp / pp.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    pn = pn / pn.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    df = pp - pn
    fg = df[:, :, mg].mean(-1)
    bg = df[:, :, ~mg].mean(-1)
    sd = df.flatten(-2).std(-1).clamp_min(1e-6)
    return (fg - bg) / sd


@torch.inference_mode()
def extract_vlm_s_for_views(
    model: Any,
    processor: Any,
    rgb_views: Sequence[np.ndarray],
    prompt: str,
    *,
    max_tokens: int = 32,
    null_prompt: str = NULL_PROMPT,
    head_profile: VlmHeadProfile | None = None,
    echo_prefill: bool = False,
) -> list[torch.Tensor]:
    """Run sink-removed 1-step (or symmetric Echo) prefill ``text->vision`` scalar relevance."""
    from PIL import Image

    dev = next(model.parameters()).device
    tcfg = getattr(model.config, "text_config", model.config)
    nl = int(tcfg.num_hidden_layers)
    nh = int(tcfg.num_attention_heads)
    sl, ms = (
        slice(nl // 3, (2 * nl) // 3),
        int(model.config.vision_config.spatial_merge_size),
    )
    if head_profile is not None:
        mt = getattr(model.config, "model_type", None)
        if head_profile.model_type is not None and mt != head_profile.model_type:
            raise ValueError(
                f"VlmHeadProfile model_type={head_profile.model_type!r} != {mt!r}"
            )
        for l_i, h_i in head_profile.heads:
            if not (0 <= l_i < nl and 0 <= h_i < nh):
                raise ValueError(
                    f"Head {(l_i, h_i)} out of range for layers={nl}, heads={nh}"
                )
    im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    out_m: list[torch.Tensor] = []
    clean_p = prompt.strip()
    clean_n = null_prompt.strip()
    p_ids = (
        processor.tokenizer(
            clean_p, add_special_tokens=False, truncation=True, max_length=max_tokens
        )["input_ids"]
        if echo_prefill
        else None
    )
    n_ids = (
        processor.tokenizer(clean_n, add_special_tokens=False)["input_ids"]
        if echo_prefill
        else None
    )

    def _pf(
        img: Image.Image, text: str, *, slice_last_sub: list[int] | None = None
    ) -> torch.Tensor:
        msg = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }
        ]
        txt = processor.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True
        )
        inp = processor(text=[txt], images=[img], return_tensors="pt").to(dev)
        out = model(
            **inp, output_attentions=True, output_hidden_states=False, use_cache=False
        )
        ids = inp["input_ids"][0]
        vi = torch.where(ids == model.config.image_token_id)[0]
        v0, v1 = int(vi[0]), int(vi[-1]) + 1
        ends = torch.where(ids[v1:] == im_end)[0]
        t0, t1 = (
            v1 + 1,
            (v1 + int(ends[0]) if ends.numel() > 0 else int(ids.shape[0]) - 1),
        )
        if slice_last_sub is not None:
            s0, s1 = _find_subspan_last(ids[t0:t1].tolist(), slice_last_sub)
            t0, t1 = t0 + s0, t0 + s1
        gh, gw = (
            int(inp["image_grid_thw"][0, 1]) // ms,
            int(inp["image_grid_thw"][0, 2]) // ms,
        )
        if head_profile is not None:
            a = torch.stack(
                [
                    out.attentions[l_i][0, h_i, t0:t1, v0:v1].float()
                    for l_i, h_i in head_profile.heads
                ]
            ).mean(0)
        else:
            a = torch.stack(
                [la[0][:, t0:t1, v0:v1].float().mean(0) for la in out.attentions[sl]]
            ).mean(0)
        return a.reshape(t1 - t0, gh, gw)

    use_joint = bool(head_profile.joint_scale) if head_profile is not None else False
    eff_p = f"{clean_p}\n{clean_p}" if echo_prefill else prompt
    eff_n = f"{clean_n}\n{clean_n}" if echo_prefill else null_prompt
    for rgb in rgb_views:
        img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        ap = _pf(img, eff_p, slice_last_sub=p_ids)
        an = _pf(img, eff_n, slice_last_sub=n_ids).mean(0)
        pn = an / an.sum().clamp_min(1e-12)
        pp = ap[:max_tokens] / ap[:max_tokens].sum((-2, -1), keepdim=True).clamp_min(
            1e-12
        )
        df = pp - pn[None]
        if use_joint:
            z = (df - df.mean()) / df.std().clamp_min(1e-6)
        else:
            z = (df - df.mean((-2, -1), keepdim=True)) / df.std(
                (-2, -1), keepdim=True
            ).clamp_min(1e-6)
        z = z.clamp(-6.0, 6.0).permute(1, 2, 0)
        if z.shape[-1] < max_tokens:
            z = F.pad(z, (0, max_tokens - z.shape[-1]), value=-2.0)
        out_m.append(z.cpu())
    return out_m


def compute_ee_local_action_chunk(
    states_raw: np.ndarray,
    state_masks_raw: np.ndarray,
    actions_raw: np.ndarray,
    t: int,
    action_horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 10D ``ee_local_delta_pose6d`` chunk matching ``build_geo_action_shards``."""
    tl, aw = int(actions_raw.shape[0]), int(actions_raw.shape[-1])
    src = t + np.arange(action_horizon, dtype=np.int64)
    val = src < tl
    raw = actions_raw[np.minimum(src, tl - 1)]
    if aw == 10:
        ok = val & np.isfinite(raw).all(-1)
        return np.where(ok[:, None], raw, 0.0).astype(np.float32), ok.astype(np.float32)
    a10, m10 = encode_actions(
        states_raw[t],
        raw,
        val[:, None] & np.isfinite(raw),
        state_masks_raw[t].astype(bool) & np.isfinite(states_raw[t]),
        EE_LOCAL_REPRESENTATION,
    )
    ok = m10.all(-1)
    return np.where(ok[:, None], a10, 0.0).astype(np.float32), ok.astype(np.float32)


def _discover_episodes(ds_dir: Path) -> tuple[list[Path], dict[str, str]]:
    root, prompts = ds_dir.expanduser().resolve(), {}
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        if (jp := root / name).is_file():
            for ln in jp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if isinstance(r.get("data_file"), str):
                        prompts[Path(r["data_file"]).parent.name] = str(
                            r.get("prompt") or r.get("task") or ""
                        )
    ep_r = root / "episodes" if (root / "episodes").is_dir() else root
    eps = [
        c
        for c in sorted(ep_r.iterdir())
        if c.is_dir()
        and (c / "geometry_gt.npz").is_file()
        and (c / "episode.parquet").is_file()
    ]
    return eps, prompts


def _ep_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    ep, prompt, gid, stride, hor, wg, eg, mgw, inc_h = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    tbl = pq.read_table(ep / "episode.parquet")
    cols = set(tbl.column_names)
    st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
    ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)
    sm = (
        np.asarray(tbl["observation.state_mask"].to_pylist(), dtype=np.float64)
        if "observation.state_mask" in cols
        else np.isfinite(st).astype(np.float64)
    )
    hld = (
        np.asarray(tbl["source.post_policy_hold"].to_pylist(), dtype=bool)
        if "source.post_policy_hold" in cols
        else np.zeros(len(st), dtype=bool)
    )
    if not prompt and (ep / "meta.json").is_file():
        m = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        prompt = str(m.get("prompt") or m.get("task") or "")
    out: list[dict[str, Any]] = []
    with np.load(ep / "geometry_gt.npz") as g:
        ee7 = np.asarray(g["ee_pose_base"], dtype=np.float64)
        ecam = "primary" if "primary_depth_mm" in g.files else "auxiliary"
        wd, ws, wc, wi = (
            g["wrist_depth_mm"],
            g["wrist_seg"],
            g["wrist_cam2base_cv"],
            g["wrist_intrinsics"],
        )
        ed, es, ec, ei = (
            g[f"{ecam}_depth_mm"],
            g[f"{ecam}_seg"],
            g[f"{ecam}_cam2base_cv"],
            g[f"{ecam}_intrinsics"],
        )
        for t in range(0, len(ee7), max(1, stride)):
            if (not inc_h and bool(hld[t])) or not (
                np.isfinite(ee7[t]).all() and np.isfinite(st[t]).all()
            ):
                continue
            a10, am = compute_ee_local_action_chunk(st, sm, ac, t, hor)
            if not bool(am.any()):
                continue
            rc, pc = _quat_to_mat(ee7[t, 3:7]), ee7[t, :3]
            if t > 0 and np.isfinite(ee7[t - 1]).all():
                rp = _quat_to_mat(ee7[t - 1, 3:7])
                pd = np.concatenate(
                    (rc.T @ (pc - ee7[t - 1, :3]), rotation_to_6d(rc.T @ rp))
                ).astype(np.float32)
            else:
                pd = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
            tk = lift_multiview_depth_to_tokens(
                [wd[t].astype(np.float32) * 1e-3, ed[t].astype(np.float32) * 1e-3],
                [wc[t], ec[t]],
                [wi[t] if wi.ndim == 2 else wi, ei[t] if ei.ndim == 2 else ei],
                grid_sizes=(wg, eg),
                seg_maps=[ws[t], es[t]],
            )
            row = {
                "p_scene": tk["p_scene"].half().numpy(),
                "n_scene": tk["n_scene"].half().numpy(),
                "log_rho": tk["log_rho"].half().numpy(),
                "conf": tk["conf"].half().numpy(),
                "scene_valid": tk["scene_valid"].numpy(),
                "seg_ids": tk["seg_ids"].numpy(),
                "p_ee": np.asarray(pc, dtype=np.float32)[None],
                "r_ee": np.asarray(rc, dtype=np.float32)[None],
                "grip": np.array(
                    [[float(np.clip(st[t, -1] / mgw, 0, 1))]], dtype=np.float32
                ),
                "prev_delta": np.asarray(pd, dtype=np.float32)[None],
                "obs_axes": compute_observer_axes_base(
                    torch.as_tensor(ec[t], dtype=torch.float32)
                ).numpy()[None],
                "actions": np.asarray(a10, dtype=np.float32),
                "action_mask": np.asarray(am, dtype=np.float32),
                "prompt": prompt,
                "task_group_id": gid,
                "episode_dir": str(ep),
                "step_idx": t,
                "ext_cam": ecam,
            }
            out.append(row)
    return out


def build_shard_cache(
    dataset_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    task_groups: Sequence[str] | None = None,
    vlm_model_path: str | Path | None = None,
    sample_stride: int = 2,
    action_horizon: int = 8,
    max_text_tokens: int = 32,
    shard_size: int = 512,
    num_workers: int = 8,
    wrist_grid: tuple[int, int] = (32, 32),
    ext_grid: tuple[int, int] = (16, 16),
    max_gripper_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M,
    include_hold_steps: bool = False,
) -> Path:
    """Pre-build chunked ``.pt`` 3D-token shards and frozen VLM text cache."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    groups = list(task_groups) if task_groups else [Path(d).name for d in dataset_dirs]
    jobs = [
        (
            ep,
            pm.get(ep.name, ""),
            gid,
            sample_stride,
            action_horizon,
            wrist_grid,
            ext_grid,
            max_gripper_width_m,
            include_hold_steps,
        )
        for gid, dd in enumerate(dataset_dirs)
        for eps, pm in [_discover_episodes(Path(dd))]
        for ep in eps
    ]
    p2i: dict[str, int] = {}
    plist, buf, smeta, gcnt = [], [], [], defaultdict(int)

    def _flush() -> None:
        if not buf:
            return
        fn = f"shard_{len(smeta):04d}.pt"
        pk: dict[str, Any] = {
            k: torch.from_numpy(np.stack([x[k] for x in buf]))
            for k in _SHARD_TENSOR_KEYS
        }
        pk["prompt_id"] = torch.tensor([x["prompt_id"] for x in buf], dtype=torch.int32)
        pk["task_group_id"] = torch.tensor(
            [x["task_group_id"] for x in buf], dtype=torch.int32
        )
        for k in ("episode_dir", "step_idx", "ext_cam"):
            pk[k] = [x[k] for x in buf]
        torch.save(pk, out / fn)
        smeta.append(
            {
                "file": fn,
                "num_samples": len(buf),
                "group_ids": [int(x["task_group_id"]) for x in buf],
            }
        )
        buf.clear()

    def _add(xs: list[dict[str, Any]]) -> None:
        for s in xs:
            p = s.pop("prompt")
            if p not in p2i:
                p2i[p] = len(plist)
                plist.append(p)
            s["prompt_id"] = p2i[p]
            gcnt[groups[s["task_group_id"]]] += 1
            buf.append(s)
            if len(buf) >= shard_size:
                _flush()

    if num_workers > 1 and len(jobs) > 1:
        with mp.Pool(min(num_workers, len(jobs))) as pool:
            for xs in pool.imap(_ep_worker, jobs):
                _add(xs)
    else:
        for j in jobs:
            _add(_ep_worker(j))
    _flush()
    tc = extract_vlm_text_embeddings(
        plist, vlm_model_path=vlm_model_path, max_tokens=max_text_tokens
    )
    torch.save(tc, out / "text_cache.pt")
    mf = {
        "num_samples": sum(s["num_samples"] for s in smeta),
        "num_shards": len(smeta),
        "task_groups": groups,
        "group_counts": dict(gcnt),
        "text_dim": tc["text_dim"],
        "max_text_tokens": max_text_tokens,
        "action_horizon": action_horizon,
        "wrist_grid": list(wrist_grid),
        "ext_grid": list(ext_grid),
        "shards": smeta,
    }
    (out / "manifest.json").write_text(
        json.dumps(mf, indent=2) + "\n", encoding="utf-8"
    )
    return out


def _read_frames(mp4: Path, idxs: Sequence[int]) -> dict[int, np.ndarray]:
    import cv2

    cap, out, cur = cv2.VideoCapture(str(mp4)), {}, 0
    for idx in sorted({int(i) for i in idxs}):
        if idx != cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cur = idx
        ok, bgr = cap.read()
        if ok and bgr is not None:
            out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cur += 1
    cap.release()
    return out


def reproject_s_rel_multiview(
    p_base: torch.Tensor,
    keyframes: Sequence[
        tuple[
            torch.Tensor,
            np.ndarray | torch.Tensor,
            np.ndarray | torch.Tensor,
            tuple[int, int],
        ]
    ],
    *,
    oob_value: float = -2.0,
) -> torch.Tensor:
    """Reproject 3D points into ordered keyframe views, filling OOB points from later views."""
    if p_base.ndim != 2 or p_base.shape[-1] != 3:
        raise ValueError(f"Expected p_base [N, 3], got {tuple(p_base.shape)}")
    if not keyframes:
        raise ValueError("keyframes must be non-empty")
    if keyframes[0][0].ndim != 3:
        raise ValueError(
            f"Expected s_kf_grid [gh, gw, M], got {tuple(keyframes[0][0].shape)}"
        )
    dev = p_base.device
    m = int(keyframes[0][0].shape[-1])
    out = torch.full(
        (int(p_base.shape[0]), m), float(oob_value), device=dev, dtype=torch.float32
    )
    filled = torch.zeros((int(p_base.shape[0]),), device=dev, dtype=torch.bool)
    for s_grid, c2b, intr, hw in keyframes:
        if s_grid.ndim != 3 or int(s_grid.shape[-1]) != m:
            raise ValueError(
                f"Expected s_kf_grid [gh, gw, {m}], got {tuple(s_grid.shape)}"
            )
        h_img, w_img = int(hw[0]), int(hw[1])
        if h_img <= 0 or w_img <= 0:
            raise ValueError(f"Invalid image_hw={hw!r}")
        fx, fy, cx, cy = (
            float(v) for v in torch.as_tensor(intr, dtype=torch.float32).reshape(4)
        )
        if bool(filled.all()):
            continue
        c2b_t = torch.as_tensor(c2b, device=dev, dtype=torch.float32)
        b2c = torch.linalg.inv(c2b_t)
        pc = p_base.float() @ b2c[:3, :3].T + b2c[:3, 3]
        z = pc[:, 2]
        safe_z = z.clamp_min(1e-4)
        gx = 2.0 * ((fx * (pc[:, 0] / safe_z) + cx) / float(w_img)) - 1.0
        gy = 2.0 * ((fy * (pc[:, 1] / safe_z) + cy) / float(h_img)) - 1.0
        in_b = (z > 0.03) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
        take = (~filled) & in_b
        if not bool(take.any()):
            continue
        s_in = s_grid.to(device=dev, dtype=torch.float32).permute(2, 0, 1)[None]
        grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2)
        warped = F.grid_sample(
            s_in, grid, mode="bilinear", padding_mode="border", align_corners=False
        )[0, :, 0, :].T
        out = torch.where(take[:, None], warped, out)
        filled = filled | take
    return out


def reproject_s_rel_from_keyframe(
    p_base: torch.Tensor,
    s_kf_grid: torch.Tensor,
    cam2base_kf: torch.Tensor | np.ndarray,
    intrinsics_kf: torch.Tensor | np.ndarray,
    image_hw: tuple[int, int],
    *,
    oob_value: float = -2.0,
) -> torch.Tensor:
    """Warp keyframe ``[gh, gw, M]`` scalar field onto ``p_base [N, 3]`` via 3D projection."""
    return reproject_s_rel_multiview(
        p_base,
        [(s_kf_grid, cam2base_kf, intrinsics_kf, image_hw)],
        oob_value=oob_value,
    )


def build_vlm_s_cache(
    shard_dir: str | Path,
    vlm_model_path: str | Path,
    *,
    keyframe_stride: int = 1,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cuda:0",
    head_profile: VlmHeadProfile | None = None,
    s_rel_subdir: str | None = None,
    warp_wrist_3d: bool = False,
    echo_prefill: bool = False,
) -> None:
    """Compute aligned ``s_rel_shard_XXXX.pt`` using frozen VLM sink-removed prefill."""
    root = Path(shard_dir).expanduser().resolve()
    out_root = root / s_rel_subdir if s_rel_subdir else root
    out_root.mkdir(parents=True, exist_ok=True)
    model, proc, mtype = _load_vlm_model_and_processor(
        vlm_model_path, device, attn_implementation="eager"
    )
    if rank == 0:
        prof_p = out_root / "vlm_head_profile.json"
        if head_profile is not None:
            tmp_p = prof_p.with_name(f".{prof_p.name}.tmp.{os.getpid()}")
            tmp_p.write_text(
                json.dumps(head_profile.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            os.replace(tmp_p, prof_p)
        elif prof_p.is_file():
            prof_p.unlink()
        meta_p = out_root / "s_rel_meta.json"
        tmp_m = meta_p.with_name(f".{meta_p.name}.tmp.{os.getpid()}")
        tmp_m.write_text(
            json.dumps(
                {
                    "echo_prefill": bool(echo_prefill),
                    "model_type": mtype,
                    "vlm_model_name": Path(vlm_model_path).name,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_m, meta_p)
    mf = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    prompts = [
        p["prompt"]
        for p in torch.load(
            root / "text_cache.pt", map_location="cpu", weights_only=False
        )["parsed"]
    ]
    wg, eg, mt = (
        tuple(mf["wrist_grid"]),
        tuple(mf["ext_grid"]),
        int(mf["max_text_tokens"]),
    )
    for sid in range(rank, len(mf["shards"]), world_size):
        sh = torch.load(
            root / mf["shards"][sid]["file"], map_location="cpu", weights_only=False
        )
        s_out = torch.zeros(
            (int(sh["prompt_id"].shape[0]), wg[0] * wg[1] + eg[0] * eg[1], mt),
            dtype=torch.float16,
        )
        by_ep: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i in range(s_out.shape[0]):
            by_ep[(sh["episode_dir"][i], sh["ext_cam"][i])].append(i)
        for (ep_s, ecam), idxs in by_ep.items():
            kfs = [idxs[j] for j in range(0, len(idxs), max(1, keyframe_stride))]
            steps = [int(sh["step_idx"][i]) for i in kfs]
            wf, ef = (
                _read_frames(Path(ep_s) / "wrist_rgb.mp4", steps),
                _read_frames(Path(ep_s) / f"{ecam}_rgb.mp4", steps),
            )
            wc_all, wi_all, w_geo_hw = None, None, None
            ec_all, ei_all, e_geo_hw = None, None, None
            if warp_wrist_3d:
                with np.load(Path(ep_s) / "geometry_gt.npz") as geo:
                    wc_all = np.asarray(geo["wrist_cam2base_cv"], dtype=np.float32)
                    wi_all = np.asarray(geo["wrist_intrinsics"], dtype=np.float32)
                    wd_s = geo["wrist_depth_mm"].shape
                    w_geo_hw = (int(wd_s[1]), int(wd_s[2]))
                    ec_all = np.asarray(geo[f"{ecam}_cam2base_cv"], dtype=np.float32)
                    ei_all = np.asarray(geo[f"{ecam}_intrinsics"], dtype=np.float32)
                    ed_s = geo[f"{ecam}_depth_mm"].shape
                    e_geo_hw = (int(ed_s[1]), int(ed_s[2]))
            nw = wg[0] * wg[1]
            last, kf_set = None, set(kfs)
            kf_views: list[
                tuple[torch.Tensor, np.ndarray, np.ndarray, tuple[int, int]]
            ] = []
            kf_re: torch.Tensor | None = None
            for i in idxs:
                if i in kf_set or last is None:
                    st = int(sh["step_idx"][i])
                    ms_ = extract_vlm_s_for_views(
                        model,
                        proc,
                        [wf[st], ef[st]],
                        prompts[int(sh["prompt_id"][i])],
                        max_tokens=mt,
                        head_profile=head_profile,
                        echo_prefill=echo_prefill,
                    )
                    rw = (
                        F.interpolate(
                            ms_[0].permute(2, 0, 1)[None], wg, mode="bilinear"
                        )[0]
                        .permute(1, 2, 0)
                        .reshape(-1, mt)
                    )
                    re_ = (
                        F.interpolate(
                            ms_[1].permute(2, 0, 1)[None], eg, mode="bilinear"
                        )[0]
                        .permute(1, 2, 0)
                        .reshape(-1, mt)
                    )
                    last = torch.cat((rw, re_), 0).half()
                    if (
                        warp_wrist_3d
                        and wc_all is not None
                        and wi_all is not None
                        and w_geo_hw is not None
                        and ec_all is not None
                        and ei_all is not None
                        and e_geo_hw is not None
                    ):
                        kf_re = re_
                        w_in = wi_all[st] if wi_all.ndim == 2 else wi_all
                        e_in = ei_all[st] if ei_all.ndim == 2 else ei_all
                        kf_views = [
                            (ms_[0], wc_all[st], w_in, w_geo_hw),
                            (ms_[1], ec_all[st], e_in, e_geo_hw),
                        ]
                    s_out[i] = last
                elif warp_wrist_3d and kf_views and kf_re is not None:
                    pw = sh["p_scene"][i, :nw].float()
                    sv_w = sh["scene_valid"][i, :nw]
                    rw_w = reproject_s_rel_multiview(pw, kf_views)
                    rw_w = torch.where(sv_w[:, None], rw_w, torch.full_like(rw_w, -2.0))
                    s_out[i] = torch.cat((rw_w, kf_re), 0).half()
                else:
                    s_out[i] = last
        torch.save(s_out, out_root / f"s_rel_shard_{sid:04d}.pt")


@torch.inference_mode()
def build_frustum_depth_cache(
    shard_dir: str | Path,
    depth_ckpt: str | Path,
    dinov2_model_path: str | Path,
    *,
    depth_cache_subdir: str,
    mask_non_overlap: bool = False,
    batch_size: int = 16,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cuda:0",
) -> None:
    """Precompute ``FrustumDepthHead`` 3D tokens for sensor-substitution fine-tuning."""
    from transformers import AutoModel

    from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
        FrustumDepthConfig,
        FrustumDepthHead,
        build_frustum_cost_volume,
        compute_ref_affinity_3x3,
        upsample_frustum_outputs,
    )

    root = Path(shard_dir).expanduser().resolve()
    out_root = root / depth_cache_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    mf = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    wg, eg = tuple(mf["wrist_grid"]), tuple(mf["ext_grid"])
    ntok = wg[0] * wg[1] + eg[0] * eg[1]
    dev = torch.device(device)

    ck = Path(depth_ckpt).expanduser().resolve()
    c_root = ck.parent if ck.is_file() else ck
    if (c_root / "actor").is_dir():
        c_root = c_root / "actor"
    cfg_p = c_root / "config.json"
    fcfg = (
        FrustumDepthConfig.from_dict(json.loads(cfg_p.read_text("utf-8")))
        if cfg_p.is_file()
        else FrustumDepthConfig()
    )
    w_p = ck if ck.is_file() else (c_root / "model.pt")
    if not w_p.is_file():
        w_p = c_root / "model_state_dict" / "full_weights.pt"
    fhead = FrustumDepthHead(fcfg).to(dev).eval()
    raw_sd = torch.load(w_p, map_location="cpu", weights_only=True)
    fhead.load_state_dict({k.removeprefix("module."): v for k, v in raw_sd.items()})
    dino = (
        AutoModel.from_pretrained(str(Path(dinov2_model_path).expanduser().resolve()))
        .to(dev)
        .eval()
    )
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    dh, dw = fcfg.dino_hw
    gh, gw = dh // 14, dw // 14
    bs = max(1, int(batch_size))

    for sid in range(rank, len(mf["shards"]), world_size):
        out_p = out_root / f"depth_shard_{sid:04d}.pt"
        sh = torch.load(
            root / mf["shards"][sid]["file"], map_location="cpu", weights_only=False
        )
        n_rows = int(sh["prompt_id"].shape[0])
        p_out = torch.zeros((n_rows, ntok, 3), dtype=torch.float16)
        n_out = torch.zeros((n_rows, ntok, 3), dtype=torch.float16)
        r_out = torch.zeros((n_rows, ntok, 1), dtype=torch.float16)
        c_out = torch.zeros((n_rows, ntok, 1), dtype=torch.float16)
        v_out = torch.zeros((n_rows, ntok), dtype=torch.bool)
        by_ep: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i in range(n_rows):
            by_ep[(sh["episode_dir"][i], sh["ext_cam"][i])].append(i)
        for (ep_s, ecam), idxs in by_ep.items():
            steps = [int(sh["step_idx"][i]) for i in idxs]
            wf = _read_frames(Path(ep_s) / "wrist_rgb.mp4", steps)
            ef = _read_frames(Path(ep_s) / f"{ecam}_rgb.mp4", steps)
            with np.load(Path(ep_s) / "geometry_gt.npz") as geo:
                wc_all = np.asarray(geo["wrist_cam2base_cv"], dtype=np.float32)
                wi_all = np.asarray(geo["wrist_intrinsics"], dtype=np.float32)
                ec_all = np.asarray(geo[f"{ecam}_cam2base_cv"], dtype=np.float32)
                ei_all = np.asarray(geo[f"{ecam}_intrinsics"], dtype=np.float32)
                wd_s = geo["wrist_depth_mm"].shape
                ed_s = geo[f"{ecam}_depth_mm"].shape
                if wd_s[1:3] != ed_s[1:3]:
                    raise ValueError(
                        f"Wrist/ext geometry resolution mismatch: {wd_s[1:3]} vs {ed_s[1:3]}"
                    )
                gh_geo, gw_geo = int(wd_s[1]), int(wd_s[2])
            for off in range(0, len(idxs), bs):
                ch_i = idxs[off : off + bs]
                b = len(ch_i)
                st_b = [int(sh["step_idx"][i]) for i in ch_i]
                rgbs = np.stack(
                    [np.stack([wf[st], ef[st]], axis=0) for st in st_b], axis=0
                )
                ho, wo = int(rgbs.shape[2]), int(rgbs.shape[3])
                x = (
                    torch.from_numpy(rgbs)
                    .reshape(b * 2, ho, wo, 3)
                    .permute(0, 3, 1, 2)
                    .to(dev)
                    .float()
                    / 255.0
                )
                x = F.interpolate(x, (dh, dw), mode="bicubic", antialias=True).clamp(
                    0, 1
                )
                with torch.amp.autocast(
                    dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
                ):
                    tok = dino(pixel_values=(x - mu) / sd_t).last_hidden_state[:, 1:]
                feats = F.normalize(
                    tok.float().transpose(1, 2).reshape(b, 2, -1, gh, gw), dim=2
                )
                wi_b = np.stack(
                    [wi_all[st] if wi_all.ndim == 2 else wi_all for st in st_b]
                )
                ei_b = np.stack(
                    [ei_all[st] if ei_all.ndim == 2 else ei_all for st in st_b]
                )
                intrs = torch.from_numpy(np.stack([wi_b, ei_b], axis=1)).to(dev)
                c2bs = torch.from_numpy(
                    np.stack([wc_all[st_b], ec_all[st_b]], axis=1)
                ).to(dev)
                dms, nbs, cfs = [], [], []
                for vi in (0, 1):
                    dr = (0.08, 1.5) if vi == 0 else (0.25, 2.5)
                    vol, ld, _ = build_frustum_cost_volume(
                        feats,
                        intrs,
                        c2bs,
                        ref_idx=vi,
                        src_indices=[1 - vi],
                        orig_hw=(gh_geo, gw_geo),
                        depth_range=dr,
                        num_planes=fcfg.num_planes,
                    )
                    raf = (
                        compute_ref_affinity_3x3(feats[:, vi])
                        if fcfg.affinity_agg_passes > 0
                        else None
                    )
                    pred = fhead(vol, ld, ref_affinity=raf)
                    dm, nc, cf = upsample_frustum_outputs(
                        pred["depth_m"],
                        pred["normal_cam"],
                        pred["confidence"],
                        pred["overlap_mask"],
                        (gh_geo, gw_geo),
                        mask_non_overlap=mask_non_overlap,
                    )
                    nb = torch.einsum(
                        "bhwc,bjc->bhwj",
                        F.normalize(nc, dim=1, eps=1e-6).permute(0, 2, 3, 1),
                        c2bs[:, vi, :3, :3],
                    )
                    dms.append(dm)
                    nbs.append(nb)
                    cfs.append(cf)
                for bi, row_i in enumerate(ch_i):
                    tk = lift_multiview_depth_to_tokens(
                        [dms[0][bi], dms[1][bi]],
                        [c2bs[bi, 0], c2bs[bi, 1]],
                        [intrs[bi, 0], intrs[bi, 1]],
                        grid_sizes=(wg, eg),
                        normals_base=[nbs[0][bi], nbs[1][bi]],
                        confidences=[cfs[0][bi], cfs[1][bi]],
                        device=dev,
                    )
                    p_out[row_i] = tk["p_scene"].half().cpu()
                    n_out[row_i] = tk["n_scene"].half().cpu()
                    r_out[row_i] = tk["log_rho"].half().cpu()
                    c_out[row_i] = tk["conf"].half().cpu()
                    v_out[row_i] = tk["scene_valid"].cpu()
        torch.save(
            {
                "p_scene": p_out,
                "n_scene": n_out,
                "log_rho": r_out,
                "conf": c_out,
                "scene_valid": v_out,
            },
            out_p,
        )


_AUTO_PRELOAD_MAX_BYTES = 4 * 1024**3


class TaskBalancedSampler(Sampler[int]):
    """Deterministic DDP-safe sampler balancing each epoch evenly across task groups."""

    def __init__(
        self,
        group_indices: dict[int, list[int]],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
    ) -> None:
        self.groups = [
            (k, np.asarray(v, dtype=np.int64))
            for k, v in sorted(group_indices.items())
            if v
        ]
        if not self.groups:
            raise ValueError(
                "TaskBalancedSampler requires at least one non-empty group"
            )
        if num_replicas <= 0 or not (0 <= rank < num_replicas):
            raise ValueError(f"Invalid num_replicas={num_replicas}, rank={rank}")
        self.num_replicas, self.rank, self.seed, self.epoch = (
            num_replicas,
            rank,
            seed,
            0,
        )
        lcm = math.lcm(len(self.groups), num_replicas)
        raw = sum(len(v) for _, v in self.groups)
        self.total_size = max(lcm, int(math.ceil(raw / float(lcm))) * lcm)
        self.per_group, self.num_samples = (
            self.total_size // len(self.groups),
            self.total_size // num_replicas,
        )

    def set_epoch(self, epoch: int) -> None:
        """Update per-epoch RNG seed."""
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch * 100_003)
        parts = []
        for _, idxs in self.groups:
            reps, rem = divmod(self.per_group, len(idxs))
            ch = [rng.permutation(idxs) for _ in range(reps)]
            if rem > 0:
                ch.append(rng.choice(idxs, size=rem, replace=False))
            parts.append(np.concatenate(ch))
        all_idx = np.concatenate(parts)
        rng.shuffle(all_idx)
        return iter(all_idx[self.rank : self.total_size : self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples


def build_t0_anchor_pool(
    shard_dir: str | Path,
    *,
    max_pts_per_role: int = 32,
    cache_file: str = "t0_anchor_pool.pt",
    depth_cache_subdir: str | None = None,
) -> Path:
    """Build or load per-episode earliest-visible 3D target/dest surface point pools."""
    root = Path(shard_dir).expanduser().resolve()
    depth_root = root / depth_cache_subdir if depth_cache_subdir else None
    out_p = (depth_root if depth_root is not None else root) / cache_file
    if out_p.is_file():
        return out_p
    mf = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    wg = mf.get("wrist_grid", [32, 32])
    nw = int(wg[0]) * int(wg[1])
    tgt_best: dict[str, tuple[int, torch.Tensor]] = {}
    dst_best: dict[str, tuple[int, torch.Tensor]] = {}

    def _subsample(pts: torch.Tensor) -> torch.Tensor:
        n = int(pts.shape[0])
        if n <= max_pts_per_role:
            return pts.half().contiguous()
        idx = torch.linspace(0, n - 1, max_pts_per_role).round().long()
        return pts[idx].half().contiguous()

    for sid, sm in enumerate(mf["shards"]):
        sh = torch.load(root / sm["file"], map_location="cpu", weights_only=False)
        if depth_root is not None:
            d_sh = torch.load(
                depth_root / f"depth_shard_{sid:04d}.pt",
                map_location="cpu",
                weights_only=False,
            )
            p_all = d_sh["p_scene"]
            v_all = d_sh["scene_valid"]
        else:
            p_all = sh["p_scene"]
            v_all = sh["scene_valid"]
        s_all = sh["seg_ids"]
        eps = sh["episode_dir"]
        steps = sh["step_idx"]
        for i in range(len(eps)):
            ep = str(eps[i])
            st = int(steps[i])
            seg = s_all[i]
            sv = v_all[i]
            # Prefer external-view target points to match inference VLM pointing on ext view.
            cur_t = tgt_best.get(ep)
            if cur_t is None or st < cur_t[0]:
                mt_ext = (seg[nw:] == SEG_TARGET) & sv[nw:]
                if bool(mt_ext.any()):
                    tgt_best[ep] = (st, _subsample(p_all[i, nw:][mt_ext]))
                else:
                    mt_any = (seg == SEG_TARGET) & sv
                    if bool(mt_any.any()):
                        tgt_best[ep] = (st, _subsample(p_all[i][mt_any]))
            cur_d = dst_best.get(ep)
            if cur_d is None or st < cur_d[0]:
                md_ext = (seg[nw:] == SEG_DEST) & sv[nw:]
                if bool(md_ext.any()):
                    dst_best[ep] = (st, _subsample(p_all[i, nw:][md_ext]))
                else:
                    md_any = (seg == SEG_DEST) & sv
                    if bool(md_any.any()):
                        dst_best[ep] = (st, _subsample(p_all[i][md_any]))

    payload = {
        "tgt_pool": {ep: pts for ep, (_, pts) in tgt_best.items()},
        "dst_pool": {ep: pts for ep, (_, pts) in dst_best.items()},
    }
    tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, out_p)
    return out_p


class RoPE3DShardDataset(Dataset[dict[str, torch.Tensor]]):
    """Chunked shard dataset supporting ``oracle_role``, ``live_vlm_s``, and ``anchor_point``."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        grounding_mode: str = "oracle_role",
        oracle_noise_std: float = 0.25,
        anchor_mode: str = "t0_static",
        points_per_role: int = 1,
        anchor_noise_std_m: float = 0.012,
        static_mask_radius_m: float = 0.025,
        depth_noise_std_m: float = 0.0,
        conf_drop_prob: float = 0.0,
        ext_drop_prob: float = 0.0,
        text_drop_prob: float = 0.0,
        entity_rand_prob: float = 0.0,
        s_rel_subdir: str | None = None,
        depth_cache_subdir: str | None = None,
        text_cache_file: str = "text_cache.pt",
        cache_shards: int = 32,
        preload_shards: bool | None = None,
    ) -> None:
        if grounding_mode not in ("oracle_role", "live_vlm_s", "anchor_point"):
            raise ValueError(f"Unsupported grounding_mode={grounding_mode!r}")
        if anchor_mode not in (
            "t0_static",
            "per_step",
            "none",
            "t0_static_mask",
            "per_step_mask",
        ):
            raise ValueError(f"Unsupported anchor_mode={anchor_mode!r}")
        if (
            int(points_per_role) <= 0
            or not math.isfinite(static_mask_radius_m)
            or static_mask_radius_m <= 0.0
            or not math.isfinite(anchor_noise_std_m)
            or anchor_noise_std_m < 0.0
            or not math.isfinite(depth_noise_std_m)
            or depth_noise_std_m < 0.0
            or not (0.0 <= conf_drop_prob <= 1.0)
            or not (0.0 <= ext_drop_prob <= 1.0)
            or not (0.0 <= text_drop_prob <= 1.0)
            or not (0.0 <= entity_rand_prob <= 1.0)
        ):
            raise ValueError("Invalid augmentation parameters")
        self.root, self.grounding_mode = (
            Path(shard_dir).expanduser().resolve(),
            grounding_mode,
        )
        self.s_rel_root = self.root / s_rel_subdir if s_rel_subdir else self.root
        self.depth_root = self.root / depth_cache_subdir if depth_cache_subdir else None
        self.oracle_noise_std, self.cache_shards = (
            float(oracle_noise_std),
            max(1, cache_shards),
        )
        self.anchor_mode = str(anchor_mode)
        self.points_per_role = int(points_per_role)
        self.anchor_noise_std_m = float(anchor_noise_std_m)
        self.static_mask_radius_m = float(static_mask_radius_m)
        self.depth_noise_std_m = float(depth_noise_std_m)
        self.conf_drop_prob = float(conf_drop_prob)
        self.ext_drop_prob = float(ext_drop_prob)
        self.text_drop_prob = float(text_drop_prob)
        self.entity_rand_prob = float(entity_rand_prob)
        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        wg = self.manifest.get("wrist_grid", [32, 32])
        self.n_wrist = int(wg[0]) * int(wg[1])
        task_groups = self.manifest.get("task_groups", [])
        self._task_groups = [str(g) for g in task_groups]
        self._group_to_prim = [resolve_primitive_id(g) for g in self._task_groups] or [
            0
        ]
        self._prompts: list[str] = []
        self._prim_lookup: dict[tuple[int, int], int] = {}
        self.tgt_pool: dict[str, torch.Tensor] = {}
        self.dst_pool: dict[str, torch.Tensor] = {}
        if self.grounding_mode == "anchor_point":
            pool_p = build_t0_anchor_pool(
                self.root, depth_cache_subdir=depth_cache_subdir
            )
            pool_d = torch.load(pool_p, map_location="cpu", weights_only=False)
            self.tgt_pool = pool_d["tgt_pool"]
            self.dst_pool = pool_d["dst_pool"]
            tc_path = self.root / text_cache_file
            if tc_path.is_file():
                tc_meta = torch.load(tc_path, map_location="cpu", weights_only=False)
                self._prompts = [
                    str(p.get("prompt", "")) if isinstance(p, dict) else str(p)
                    for p in tc_meta.get("parsed", [])
                ]
                del tc_meta
            self._prim_lookup = {
                (gid, pid): resolve_primitive_id(gname, prompt=prompt)
                for gid, gname in enumerate(self._task_groups)
                for pid, prompt in enumerate(self._prompts)
            }
            self.text_embeds = torch.zeros((1, 1, 1), dtype=torch.float32)
            self.text_valid = torch.ones((1, 1), dtype=torch.bool)
            self.parsed: list[dict[str, Any]] = []
            self.text_dim = 1
            self.text_repr_mode = "embed"
            self.text_layer_frac = 0.75
        else:
            tc = torch.load(
                self.root / text_cache_file, map_location="cpu", weights_only=False
            )
            self.text_embeds, self.text_valid, self.parsed = (
                tc["embeds"],
                tc["valid_mask"],
                tc["parsed"],
            )
            self.text_dim = int(tc.get("text_dim", self.text_embeds.shape[-1]))
            self.text_repr_mode = str(tc.get("text_repr_mode", "embed"))
            self.text_layer_frac = float(tc.get("text_layer_frac", 0.75))
        self.index: list[tuple[int, int]] = []
        self.group_indices: dict[int, list[int]] = defaultdict(list)
        for sid, sm in enumerate(self.manifest["shards"]):
            for loc, gid in enumerate(sm["group_ids"]):
                self.group_indices[int(gid)].append(len(self.index))
                self.index.append((sid, loc))
        self._cache: OrderedDict[
            int, tuple[dict[str, Any], torch.Tensor | None, dict[str, Any] | None]
        ] = OrderedDict()
        self._preloaded: (
            list[tuple[dict[str, Any], torch.Tensor | None, dict[str, Any] | None]]
            | None
        ) = None
        should_preload = preload_shards
        if should_preload is None:
            files: list[Path] = []
            for sid, sm in enumerate(self.manifest["shards"]):
                files.append(self.root / sm["file"])
                if self.grounding_mode == "live_vlm_s":
                    files.append(self.s_rel_root / f"s_rel_shard_{sid:04d}.pt")
                if self.depth_root is not None:
                    files.append(self.depth_root / f"depth_shard_{sid:04d}.pt")
            should_preload = (
                bool(files)
                and all(p.is_file() for p in files)
                and sum(p.stat().st_size for p in files) <= _AUTO_PRELOAD_MAX_BYTES
            )
        if should_preload:
            self._preloaded = [
                self._load_shard(sid) for sid in range(len(self.manifest["shards"]))
            ]

    def _load_shard(
        self, sid: int
    ) -> tuple[dict[str, Any], torch.Tensor | None, dict[str, Any] | None]:
        sh = torch.load(
            self.root / self.manifest["shards"][sid]["file"],
            map_location="cpu",
            weights_only=False,
        )
        sr = (
            torch.load(
                self.s_rel_root / f"s_rel_shard_{sid:04d}.pt",
                map_location="cpu",
                weights_only=False,
            )
            if self.grounding_mode == "live_vlm_s"
            else None
        )
        dp = (
            torch.load(
                self.depth_root / f"depth_shard_{sid:04d}.pt",
                map_location="cpu",
                weights_only=False,
            )
            if self.depth_root is not None
            else None
        )
        return sh, sr, dp

    def _get(
        self, sid: int
    ) -> tuple[dict[str, Any], torch.Tensor | None, dict[str, Any] | None]:
        if self._preloaded is not None:
            return self._preloaded[sid]
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return self._cache[sid]
        item = self._load_shard(sid)
        self._cache[sid] = item
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return item

    def __len__(self) -> int:
        return len(self.index)

    def _sample_anchor_points(
        self,
        ep: str,
        p_raw: torch.Tensor,
        seg: torch.Tensor,
        sv: torch.Tensor,
        seg_val: int,
        pool: dict[str, torch.Tensor],
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pts: torch.Tensor | None = None
        if self.anchor_mode == "per_step":
            m = (seg == seg_val) & sv
            if bool(m.any()):
                pts = p_raw[m].float()
        if pts is None:
            cached = pool.get(ep)
            if cached is not None and cached.shape[0] > 0:
                pts = cached.float()
            else:
                m = (seg == seg_val) & sv
                if bool(m.any()):
                    pts = p_raw[m].float()
        if pts is None or pts.shape[0] == 0:
            return torch.zeros((k, 3), dtype=torch.float32), torch.zeros(
                (k,), dtype=torch.bool
            )
        n_pts = int(pts.shape[0])
        if k == 1:
            ri = int(torch.randint(0, n_pts, (1,)).item())
            chosen = pts[ri : ri + 1].clone()
        else:
            # Randomized farthest-point sampling for K spread surface anchors.
            sel = [int(torch.randint(0, n_pts, (1,)).item())]
            min_d = (pts - pts[sel[0]]).norm(dim=-1)
            for _ in range(1, k):
                if len(sel) < n_pts:
                    nxt = int(min_d.argmax().item())
                    sel.append(nxt)
                    min_d = torch.minimum(min_d, (pts - pts[nxt]).norm(dim=-1))
                else:
                    sel.append(int(torch.randint(0, n_pts, (1,)).item()))
            chosen = pts[torch.tensor(sel, dtype=torch.long)].clone()
        if self.anchor_noise_std_m > 0.0:
            chosen = chosen + torch.randn_like(chosen) * self.anchor_noise_std_m
        return chosen, torch.ones((k,), dtype=torch.bool)

    def _build_dense_mask(
        self,
        ep: str,
        p_scene: torch.Tensor,
        seg: torch.Tensor,
        sv: torch.Tensor,
    ) -> torch.Tensor:
        n = int(p_scene.shape[0])
        dm = torch.zeros((n, 2), dtype=torch.float32)
        if self.anchor_mode == "per_step_mask":
            dm[:, 0] = ((seg == SEG_TARGET) & sv).float()
            dm[:, 1] = ((seg == SEG_DEST) & sv).float()
            return dm
        for ch, (pool, seg_val) in enumerate(
            ((self.tgt_pool, SEG_TARGET), (self.dst_pool, SEG_DEST))
        ):
            ref = pool.get(ep)
            if ref is not None and ref.shape[0] > 0:
                dists = torch.cdist(p_scene, ref.float()).amin(dim=-1)
                dm[:, ch] = ((dists <= self.static_mask_radius_m) & sv).float()
            else:
                dm[:, ch] = ((seg == seg_val) & sv).float()
        return dm

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sid, loc = self.index[idx]
        sh, s_sh, d_sh = self._get(sid)
        geom_src = d_sh if d_sh is not None else sh
        p_scene = geom_src["p_scene"][loc].float()
        n_scene = geom_src["n_scene"][loc].float()
        log_rho = geom_src["log_rho"][loc].float()
        conf = geom_src["conf"][loc].float()
        scene_valid = geom_src["scene_valid"][loc]
        if self.depth_noise_std_m > 0.0:
            nw = min(self.n_wrist, int(p_scene.shape[0]))
            bias = torch.zeros_like(p_scene)
            bias[:nw] = torch.randn((1, 3)) * (0.5 * self.depth_noise_std_m)
            if nw < p_scene.shape[0]:
                bias[nw:] = torch.randn((1, 3)) * (0.5 * self.depth_noise_std_m)
            jitter = torch.randn_like(p_scene) * self.depth_noise_std_m
            p_scene = torch.where(
                scene_valid[:, None], p_scene + bias + jitter, p_scene
            )
        if self.conf_drop_prob > 0.0 and float(torch.rand(())) < self.conf_drop_prob:
            conf = conf * torch.empty_like(conf).uniform_(0.15, 0.95)
        if (
            self.ext_drop_prob > 0.0
            and self.n_wrist < int(scene_valid.shape[0])
            and float(torch.rand(())) < self.ext_drop_prob
        ):
            scene_valid = scene_valid.clone()
            conf = conf.clone()
            scene_valid[self.n_wrist :] = False
            conf[self.n_wrist :] = 0.0

        if self.grounding_mode == "anchor_point":
            ep = str(sh["episode_dir"][loc])
            p_raw = geom_src["p_scene"][loc]
            seg = sh["seg_ids"][loc]
            sv_raw = geom_src["scene_valid"][loc]
            kpr = self.points_per_role
            if self.anchor_mode in ("none", "t0_static_mask", "per_step_mask"):
                anc_pos = torch.zeros((2 * kpr, 3), dtype=torch.float32)
                anc_val = torch.zeros((2 * kpr,), dtype=torch.bool)
            else:
                p_src, ok_src = self._sample_anchor_points(
                    ep, p_raw, seg, sv_raw, SEG_TARGET, self.tgt_pool, kpr
                )
                p_dst, ok_dst = self._sample_anchor_points(
                    ep, p_raw, seg, sv_raw, SEG_DEST, self.dst_pool, kpr
                )
                anc_pos = torch.cat((p_src, p_dst), dim=0)
                anc_val = torch.cat((ok_src, ok_dst), dim=0)
            gid = int(sh["task_group_id"][loc])
            pid = int(sh["prompt_id"][loc])
            prim_id = self._prim_lookup.get(
                (gid, pid),
                self._group_to_prim[gid] if 0 <= gid < len(self._group_to_prim) else 0,
            )
            out: dict[str, torch.Tensor] = {
                "p_scene": p_scene,
                "n_scene": n_scene,
                "log_rho": log_rho,
                "conf": conf,
                "scene_valid": scene_valid,
                "anchor_pos": anc_pos,
                "anchor_valid": anc_val,
                "primitive_id": torch.tensor(prim_id, dtype=torch.long),
                "p_ee": sh["p_ee"][loc].float(),
                "r_ee": sh["r_ee"][loc].float(),
                "grip": sh["grip"][loc].float(),
                "prev_delta": sh["prev_delta"][loc].float(),
                "obs_axes": sh["obs_axes"][loc].float(),
                "actions": sh["actions"][loc].float(),
                "action_mask": sh["action_mask"][loc].float(),
            }
            if self.anchor_mode in ("t0_static_mask", "per_step_mask"):
                out["dense_mask"] = self._build_dense_mask(
                    ep, p_scene, seg, scene_valid
                )
            return out

        pid = int(sh["prompt_id"][loc])
        t_txt, t_val = self.text_embeds[pid].float(), self.text_valid[pid]
        pi = self.parsed[pid]
        if self.grounding_mode == "oracle_role":
            seg = sh["seg_ids"][loc]
            s_rel = torch.full(
                (seg.shape[0], int(t_txt.shape[0])), -2.0, dtype=torch.float32
            )
            tr = torch.nonzero(seg == SEG_TARGET, as_tuple=False).squeeze(-1)
            if tr.numel() > 0 and pi["target_indices"]:
                s_rel[tr[:, None], torch.tensor(pi["target_indices"])[None, :]] = 4.0
            dr = torch.nonzero(seg == SEG_DEST, as_tuple=False).squeeze(-1)
            if dr.numel() > 0 and pi["dest_indices"]:
                s_rel[dr[:, None], torch.tensor(pi["dest_indices"])[None, :]] = 4.0
            if self.oracle_noise_std > 0.0:
                s_rel = s_rel + torch.randn_like(s_rel) * self.oracle_noise_std
        else:
            assert s_sh is not None
            s_rel = s_sh[loc].float()
        if (
            self.entity_rand_prob > 0.0
            and float(torch.rand(())) < self.entity_rand_prob
        ):
            t_txt = t_txt.clone()
            for span in (pi["target_indices"], pi["dest_indices"]):
                if not span:
                    continue
                idx_t = torch.tensor(span, dtype=torch.long)
                mean_n = t_txt[idx_t].norm(dim=-1).mean().clamp_min(1e-3)
                code = F.normalize(torch.randn((1, t_txt.shape[-1])), dim=-1) * mean_n
                t_txt[idx_t] = code
        if self.text_drop_prob > 0.0:
            keep = (torch.rand((int(t_txt.shape[0]), 1)) >= self.text_drop_prob).to(
                t_txt.dtype
            )
            t_txt = t_txt * keep
        return {
            "p_scene": p_scene,
            "n_scene": n_scene,
            "log_rho": log_rho,
            "conf": conf,
            "scene_valid": scene_valid,
            "s_rel": s_rel,
            "t_txt": t_txt,
            "text_valid_mask": t_val,
            "p_ee": sh["p_ee"][loc].float(),
            "r_ee": sh["r_ee"][loc].float(),
            "grip": sh["grip"][loc].float(),
            "prev_delta": sh["prev_delta"][loc].float(),
            "obs_axes": sh["obs_axes"][loc].float(),
            "actions": sh["actions"][loc].float(),
            "action_mask": sh["action_mask"][loc].float(),
        }
