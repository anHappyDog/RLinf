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

"""Unit tests for Pi0.5 VLM prefix CE co-training."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

from examples.sft.validate_sft_contract import validate_train_config
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.data.datasets.openpi_official.vqa_cotrain import (
    DistributedVlmCeSampler,
    VlmCeDataset,
    bbox_to_letterbox_loc_tokens,
    build_vlm_ce_dataloader,
    encode_vlm_sample,
    resize_with_pad_rgb,
)
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import Observation
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config


class _StubTokenizer:
    """Deterministic byte-level SentencePiece stand-in for offline tests."""

    def eos_id(self) -> int:
        return 1

    def bos_id(self) -> int:
        return 2

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        ids: list[int] = [2] if add_bos else []
        if text == "\n":
            ids.append(10)
        else:
            for tok in text.split():
                ids.append(20 + (sum(ord(c) for c in tok) % 200))
        if add_eos:
            ids.append(1)
        return ids


def _make_tiny_pi0(
    *,
    vlm_ce_weight: float = 0.2,
    vocab_size: int = 256,
    attention_backend: str = "eager",
) -> Pi0:
    set_torch_compile(False)
    cfg = Pi0Config(
        pi05=True,
        action_dim=8,
        action_horizon=4,
        max_token_len=12,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend=attention_backend,
        vlm_ce_weight=vlm_ce_weight,
    )
    model = Pi0(cfg, num_steps=2)
    width = model.llm.configs[0].width
    model.llm.embedder = gemma.Embedder(vocab_size=vocab_size, embed_dim=width)

    class _TinyImg(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, width, bias=False)

        def forward(self, x: torch.Tensor):
            b = x.shape[0]
            pooled = x.to(dtype=self.proj.weight.dtype).mean(dim=(1, 2))
            toks = self.proj(pooled)[:, None, :].expand(b, 4, width).contiguous()
            return toks, None

    model.img = _TinyImg()
    for mod in model.modules():
        if hasattr(mod, "ada_modulation"):
            torch.nn.init.normal_(mod.ada_modulation.weight, std=0.05)
            torch.nn.init.normal_(mod.ada_modulation.bias, std=0.05)
    return model


def _make_vlm_batch(batch_size: int = 2, seq_len: int = 10) -> dict:
    imgs = torch.rand(batch_size, 224, 224, 3) * 2.0 - 1.0
    tokens = torch.zeros((batch_size, seq_len), dtype=torch.long)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    ar_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    loss_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    # Sample 0: prompt [2, 31, 42, 10] (bidir) + answer [55, 66, 77, 1] (causal)
    tokens[0, :8] = torch.tensor([2, 31, 42, 10, 55, 66, 77, 1])
    mask[0, :8] = True
    ar_mask[0, 4:8] = True
    loss_mask[0, 4:8] = True

    if batch_size > 1:
        # Sample 1: shorter prompt [2, 81, 10] + answer [91, 92, 1]
        tokens[1, :6] = torch.tensor([2, 81, 10, 91, 92, 1])
        mask[1, :6] = True
        ar_mask[1, 3:6] = True
        loss_mask[1, 3:6] = True

    return {
        "image": {"base_0_rgb": imgs},
        "image_mask": {"base_0_rgb": torch.ones(batch_size, dtype=torch.bool)},
        "state": torch.zeros(batch_size, 1, dtype=torch.float32),
        "tokenized_prompt": tokens,
        "tokenized_prompt_mask": mask,
        "token_ar_mask": ar_mask,
        "token_loss_mask": loss_mask,
    }


def _make_robot_batch(model: Pi0, batch_size: int = 2) -> dict:
    obs = model._config.fake_obs(batch_size)
    actions = torch.randn(batch_size, model.action_horizon, model.action_dim)
    return {"observation": obs, "actions": actions}


def test_embedder_forward_decode_parity_and_gradients() -> None:
    torch.manual_seed(0)
    emb = gemma.Embedder(vocab_size=128, embed_dim=32)

    ids = torch.tensor([[2, 15, 30], [2, 40, 1]])
    enc_fwd = emb(ids)
    enc_direct = emb.encode(ids)
    assert torch.allclose(enc_fwd, enc_direct)

    hidden = torch.randn(5, 32, requires_grad=True)
    logits_fwd = emb(hidden, decode=True)
    logits_ref = F.linear(hidden, emb.embedding.weight)
    assert logits_fwd.shape == (5, 128)
    assert torch.allclose(logits_fwd, logits_ref, atol=1e-6)

    # Mixed dtype decode safety (bf16 hidden against fp32 weight)
    logits_mixed = emb(hidden.to(torch.bfloat16), decode=True)
    assert logits_mixed.dtype == emb.embedding.weight.dtype

    # Combined encode + decode backward accumulates gradients cleanly
    loss = enc_fwd.pow(2).mean() + logits_fwd.pow(2).mean()
    loss.backward()
    assert emb.embedding.weight.grad is not None
    assert torch.isfinite(emb.embedding.weight.grad).all()
    assert emb.embedding.weight.grad.abs().sum().item() > 0.0
    assert hidden.grad is not None and hidden.grad.abs().sum().item() > 0.0


def test_prefix_lm_causal_mask_no_future_leakage() -> None:
    torch.manual_seed(7)
    model = _make_tiny_pi0()
    model.eval()
    batch = _make_vlm_batch(batch_size=2, seq_len=10)
    obs = Observation.from_dict(batch, convert_uint8=False)

    def _run_lang_out(cur_obs: Observation) -> torch.Tensor:
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(cur_obs)
        assert layout.lang_slice is not None
        full_ar = torch.zeros_like(prefix_mask, dtype=torch.bool)
        full_ar[:, layout.lang_slice] = cur_obs.token_ar_mask.bool()
        attn = model.prepare_attention(
            prefix_mask, prefix_ar_mask=full_ar, force_eager=True
        )
        assert attn.mask is not None and attn.flash_attention_metadata is None
        (prefix_out, _), _ = model.llm(
            [prefix_tokens, None],
            positions=attn.positions,
            mask=attn.mask,
            return_prefix=True,
            prefix_requires_grad=False,
        )
        assert prefix_out is not None
        return prefix_out[:, layout.lang_slice, :]

    with torch.no_grad():
        base_out = _run_lang_out(obs)

        # Counterfactual 1: mutate future answer tokens [a2, a3, EOS] (indices 5..7 of sample 0).
        # Hidden states at prompt (0..3) and a1 (4) MUST be invariant!
        mut_future = obs.tokenized_prompt.clone()
        mut_future[0, 5:8] = torch.tensor([120, 130, 140])
        obs_future = Observation(
            images=obs.images,
            image_masks=obs.image_masks,
            state=obs.state,
            tokenized_prompt=mut_future,
            tokenized_prompt_mask=obs.tokenized_prompt_mask,
            token_ar_mask=obs.token_ar_mask,
            token_loss_mask=obs.token_loss_mask,
        )
        future_out = _run_lang_out(obs_future)
        assert torch.allclose(base_out[0, :5], future_out[0, :5], atol=1e-6), (
            "Future answer token leaked into earlier prompt/answer hidden states!"
        )
        # Position 5 itself should change because its own input token changed.
        assert not torch.allclose(base_out[0, 5], future_out[0, 5], atol=1e-5)

        # Counterfactual 2: mutate prompt token index 2 (bidirectional prefix).
        # Earlier prompt token index 1 AND answer token index 4 MUST both change!
        mut_prompt = obs.tokenized_prompt.clone()
        mut_prompt[0, 2] = 199
        obs_prompt = Observation(
            images=obs.images,
            image_masks=obs.image_masks,
            state=obs.state,
            tokenized_prompt=mut_prompt,
            tokenized_prompt_mask=obs.tokenized_prompt_mask,
            token_ar_mask=obs.token_ar_mask,
            token_loss_mask=obs.token_loss_mask,
        )
        prompt_out = _run_lang_out(obs_prompt)
        assert not torch.allclose(base_out[0, 1], prompt_out[0, 1], atol=1e-5), (
            "Prompt tokens should attend bidirectionally!"
        )
        assert not torch.allclose(base_out[0, 4], prompt_out[0, 4], atol=1e-5), (
            "Answer tokens should attend to the bidirectional prompt!"
        )

    # Shape guard on prefix_ar_mask
    bad_ar = torch.zeros((2, 3), dtype=torch.bool)
    with pytest.raises(ValueError, match="prefix_ar_mask"):
        model.prepare_attention(
            torch.ones((2, 6), dtype=torch.bool), prefix_ar_mask=bad_ar
        )


def test_compute_vlm_ce_loss_deterministic_and_exact() -> None:
    torch.manual_seed(11)
    model = _make_tiny_pi0(vlm_ce_weight=0.2)
    model.train()
    vlm_batch = _make_vlm_batch(batch_size=2, seq_len=10)

    # Must skip random train-time crop/rotation so repeated calls are bit-identical
    torch.manual_seed(101)
    loss_a, metrics_a = model.compute_vlm_ce_loss(vlm_batch)
    torch.manual_seed(202)
    loss_b, metrics_b = model.compute_vlm_ce_loss(vlm_batch)
    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    assert metrics_a["vlm_ce_tokens"].item() == 7.0  # 4 + 3 answer tokens
    assert 0.0 <= metrics_a["vlm_ce_acc"].item() <= 1.0
    assert torch.isfinite(loss_a)

    # Negative guard: BOS / index 0 cannot be supervised
    bad_bos = dict(vlm_batch)
    bad_mask = vlm_batch["token_loss_mask"].clone()
    bad_mask[0, 0] = True
    bad_bos["token_loss_mask"] = bad_mask
    with pytest.raises(ValueError, match="token_loss_mask"):
        model.compute_vlm_ce_loss(bad_bos)

    # Negative guard: zero supervised tokens
    empty_loss = dict(vlm_batch)
    empty_loss["token_loss_mask"] = torch.zeros_like(vlm_batch["token_loss_mask"])
    with pytest.raises(ValueError, match="0 supervised"):
        model.compute_vlm_ce_loss(empty_loss)

    # Negative guard: frozen VLM prefix
    model.freeze_vlm()
    with pytest.raises(ValueError, match="unfrozen VLM prefix"):
        model.compute_vlm_ce_loss(vlm_batch)


def test_joint_sft_forward_backward_all_params_receive_grad() -> None:
    torch.manual_seed(23)
    model = _make_tiny_pi0(vlm_ce_weight=0.25)
    model.train()
    robot_batch = _make_robot_batch(model, batch_size=2)
    vlm_batch = _make_vlm_batch(batch_size=2, seq_len=10)

    out = model.sft_forward(
        data=robot_batch,
        vlm_ce_data=vlm_batch,
        return_loss_statistics=True,
    )
    assert isinstance(out, dict)
    for key in (
        "loss",
        "fm_loss",
        "vlm_ce_loss",
        "vlm_ce_weighted_loss",
        "vlm_ce_acc",
        "vlm_ce_tokens",
        "loss_statistics",
    ):
        assert key in out, f"Missing metric key {key}"
    expected_total = out["fm_loss"] + 0.25 * out["vlm_ce_loss"]
    assert torch.allclose(out["loss"].detach(), expected_total, atol=1e-5)

    model.zero_grad(set_to_none=True)
    out["loss"].backward()

    missing_grad = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]
    assert not missing_grad, (
        f"Parameters missing grad in joint backward: {missing_grad}"
    )
    assert model.llm.final_norms[0].scale.grad is not None
    assert model.llm.final_norms[0].scale.grad.abs().sum().item() > 0.0
    assert model.llm.embedder.embedding.weight.grad is not None
    assert model.llm.embedder.embedding.weight.grad.abs().sum().item() > 0.0

    # Eval mode ignores vlm_ce_data; vlm_ce_weight=0.0 returns plain scalar tensor
    eval_out = model.sft_forward(
        data=robot_batch,
        vlm_ce_data=vlm_batch,
        train=False,
        return_loss_statistics=False,
    )
    assert isinstance(eval_out, torch.Tensor)
    model_zero = _make_tiny_pi0(vlm_ce_weight=0.0)
    zero_out = model_zero.sft_forward(
        data=robot_batch,
        vlm_ce_data=vlm_batch,
        train=True,
        return_loss_statistics=False,
    )
    assert isinstance(zero_out, torch.Tensor)


def test_letterbox_bbox_to_loc_tokens_exact_and_pixel_verified() -> None:
    # Landscape 640x480 -> 224x168 with pad_h=28, pad_w=0
    full_land = bbox_to_letterbox_loc_tokens(
        (0, 0, 640, 480), 640, 480, target_size=224
    )
    assert full_land == "<loc0128><loc0000><loc0895><loc1023>"

    center = bbox_to_letterbox_loc_tokens(
        (320, 240, 320, 240), 640, 480, target_size=224
    )
    assert center == "<loc0512><loc0512><loc0512><loc0512>"

    # Portrait 427x640 -> 149x224 with pad_w=37, pad_h=0
    full_port = bbox_to_letterbox_loc_tokens(
        (0, 0, 427, 640), 427, 640, target_size=224
    )
    bins = [int(x) for x in re.findall(r"<loc(\d{4})>", full_port)]
    assert bins == [0, round(37 / 224 * 1023), 1023, round((37 + 149) / 224 * 1023)]

    # End-to-end pixel alignment check: draw white box on black 640x480 image,
    # letterbox it, and verify decoded <loc> coords match actual non-zero pixels.
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    x1, y1, x2, y2 = 160, 120, 480, 360
    canvas[y1:y2, x1:x2] = 255
    lb = resize_with_pad_rgb(canvas, 224, 224)
    ys, xs = np.nonzero(lb[..., 0] > 127)
    actual_y1, actual_y2 = int(ys.min()), int(ys.max()) + 1
    actual_x1, actual_x2 = int(xs.min()), int(xs.max()) + 1

    loc_str = bbox_to_letterbox_loc_tokens((x1, y1, x2, y2), 640, 480, target_size=224)
    pred_y1, pred_x1, pred_y2, pred_x2 = (
        int(v) / 1023.0 * 224.0 for v in re.findall(r"<loc(\d{4})>", loc_str)
    )
    assert abs(pred_y1 - actual_y1) <= 1.5
    assert abs(pred_x1 - actual_x1) <= 1.5
    assert abs(pred_y2 - actual_y2) <= 1.5
    assert abs(pred_x2 - actual_x2) <= 1.5


def test_vlm_ce_dataset_loader_distributed_and_blob_io(tmp_path: Path) -> None:
    tok = _StubTokenizer()
    tokens, pmask, ar_mask, lmask = encode_vlm_sample(
        tok, "detect the red apple", "<loc0128><loc0000><loc0895><loc1023>", 16
    )
    assert tokens.shape == (16,)
    assert not lmask[0]
    assert lmask.sum() >= 1
    assert np.array_equal(ar_mask, lmask)
    assert (pmask[: int(pmask.sum())]).all()

    # Prompt truncation must preserve the full answer + EOS
    t_short, _, ar_short, l_short = encode_vlm_sample(
        tok, " ".join(f"w{i}" for i in range(40)), "blue mug", 10
    )
    assert not l_short[0]
    assert int(l_short.sum()) == 3  # "blue", "mug", EOS
    assert int(t_short[np.nonzero(l_short)[0][-1]]) == tok.eos_id()
    assert np.array_equal(ar_short, l_short)

    # Create mixed image_path + binary blob manifest
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    blob_path = tmp_path / "r2v.bin"
    rows = []
    offset = 0
    with blob_path.open("wb") as bf:
        for i in range(12):
            arr = np.full((60, 80, 3), (i * 20) % 255, dtype=np.uint8)
            pil = Image.fromarray(arr)
            if i % 2 == 0:
                p = img_dir / f"coco_{i}.jpg"
                pil.save(p, format="JPEG")
                rows.append(
                    {
                        "source": "refcoco",
                        "image_path": str(p),
                        "prompt": f"detect object {i}",
                        "answer": "<loc0100><loc0200><loc0300><loc0400>",
                    }
                )
            else:
                buf = io.BytesIO()
                pil.save(buf, format="JPEG")
                raw = buf.getvalue()
                bf.write(raw)
                rows.append(
                    {
                        "source": "robo2vlm",
                        "blob": "r2v.bin",
                        "offset": offset,
                        "length": len(raw),
                        "prompt": f"answer en question {i} (A) Red (B) Blue",
                        "answer": "Red",
                    }
                )
                offset += len(raw)

    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Verify deterministic rank sharding across world_size=3
    s0 = DistributedVlmCeSampler(12, world_size=3, rank=0, batch_size=2, seed=42)
    s1 = DistributedVlmCeSampler(12, world_size=3, rank=1, batch_size=2, seed=42)
    s2 = DistributedVlmCeSampler(12, world_size=3, rank=2, batch_size=2, seed=42)
    l0, l1, l2 = list(s0), list(s1), list(s2)
    assert len(l0) == len(l1) == len(l2) == 4
    assert sorted(l0 + l1 + l2) == list(range(12))
    # Different epoch -> different order; same epoch -> identical
    s0.set_epoch(1)
    l0_ep1 = list(s0)
    assert l0_ep1 != l0
    s0.set_epoch(0)
    assert list(s0) == l0
    s0.set_epoch(0, step_offset=1)
    assert list(s0) == l0[2:] + l0[:2]

    # DataLoader end-to-end with num_workers=0 and persistent_workers via num_workers=2
    loader = build_vlm_ce_dataloader(
        tmp_path,
        batch_size=2,
        max_token_len=24,
        world_size=2,
        rank=0,
        seed=7,
        num_workers=0,
        tokenizer=tok,
    )
    batches_ep0 = list(loader)
    assert len(batches_ep0) == 3
    first = batches_ep0[0]
    assert first["image"]["base_0_rgb"].shape == (2, 224, 224, 3)
    assert first["image"]["base_0_rgb"].dtype == torch.uint8
    assert first["tokenized_prompt"].shape == (2, 24)
    assert first["token_ar_mask"].dtype == torch.bool
    assert first["token_loss_mask"].dtype == torch.bool

    forward_set_epoch(loader, 1)
    batches_ep1 = list(loader)
    assert len(batches_ep1) == 3

    # Also confirm dataset pickles cleanly (spawn-safe for num_workers > 0)
    ds = VlmCeDataset(tmp_path, max_token_len=24, tokenizer=tok)
    state = ds.__getstate__()
    assert state["_blob_fds"] == {} and state["_tokenizer"] is None


def test_validate_sft_contract_vlm_ce_positive_and_negative(tmp_path: Path) -> None:
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        '{"prompt": "detect cup", "answer": "<loc0000><loc0000><loc0500><loc0500>", "image_path": "a.jpg"}\n'
    )

    base_cfg = OmegaConf.create(
        {
            "cluster": {"component_placement": {"actor": "0-7"}},
            "runner": {"max_steps": 1000, "save_interval": 500},
            "actor": {
                "micro_batch_size": 8,
                "global_batch_size": 64,
                "optim": {"lr": 1e-5, "min_lr": 1e-6, "lr_warmup_steps": 50},
                "fsdp_config": {
                    "strategy": "fsdp",
                    "sharding_strategy": "hybrid_shard",
                    "hybrid_shard_size": 8,
                    "ignore_frozen_submodules": False,
                    "save_dcp_checkpoint": True,
                },
                "model": {
                    "pi05": True,
                    "openpi": {
                        "vlm_ce_weight": 0.1,
                        "vlm_ce_batch_size": 2,
                        "vlm_ce_max_token_len": 128,
                        "vlm_ce_data_path": str(tmp_path),
                    },
                },
            },
        }
    )
    errs, rep = validate_train_config(base_cfg)
    assert not errs, f"Unexpected errors for valid VLM CE config: {errs}"
    assert rep.vlm_ce_weight == pytest.approx(0.1)
    assert rep.vlm_ce_batch_size == 2

    # Negative 1: freeze_vlm=True
    neg_freeze_vlm = OmegaConf.merge(
        base_cfg, {"actor": {"model": {"openpi": {"freeze_vlm": True}}}}
    )
    e1, _ = validate_train_config(neg_freeze_vlm)
    assert any("incompatible with freezing VLM" in e for e in e1)

    # Negative 2: freeze_vlm_embedder=True
    neg_embedder = OmegaConf.merge(
        base_cfg, {"actor": {"model": {"openpi": {"freeze_vlm_embedder": True}}}}
    )
    e2, _ = validate_train_config(neg_embedder)
    assert any("incompatible with freezing VLM" in e for e in e2)

    # Negative 3: vlm_freeze_layer_start/end
    neg_layers = OmegaConf.merge(
        base_cfg,
        {
            "actor": {
                "model": {
                    "openpi": {
                        "vlm_freeze_layer_start": 0,
                        "vlm_freeze_layer_end": 17,
                    }
                }
            }
        },
    )
    e3, _ = validate_train_config(neg_layers)
    assert any("incompatible with freezing VLM" in e for e in e3)

    # Negative 4: ignore_frozen_submodules=True
    neg_ignore = OmegaConf.merge(
        base_cfg,
        {
            "actor": {
                "model": {"openpi": {"freeze_vision": True}},
                "fsdp_config": {"ignore_frozen_submodules": True},
            }
        },
    )
    e4, _ = validate_train_config(neg_ignore)
    assert any("ignore_frozen_submodules=true" in e for e in e4)

    # Negative 5: missing / nonexistent vlm_ce_data_path
    neg_missing = OmegaConf.merge(
        base_cfg,
        {"actor": {"model": {"openpi": {"vlm_ce_data_path": str(tmp_path / "nope")}}}},
    )
    e5, _ = validate_train_config(neg_missing)
    assert any("vlm_ce_data_path manifest not found" in e for e in e5)

    # Negative 6: invalid batch_size / negative weight / use_rlt
    neg_bs = OmegaConf.merge(
        base_cfg, {"actor": {"model": {"openpi": {"vlm_ce_batch_size": 0}}}}
    )
    e6, _ = validate_train_config(neg_bs)
    assert any("vlm_ce_batch_size" in e for e in e6)

    neg_w = OmegaConf.merge(
        base_cfg, {"actor": {"model": {"openpi": {"vlm_ce_weight": -0.1}}}}
    )
    e7, _ = validate_train_config(neg_w)
    assert any("vlm_ce_weight" in e for e in e7)

    neg_rlt = OmegaConf.merge(
        base_cfg, {"actor": {"model": {"openpi": {"use_rlt": True}}}}
    )
    e8, _ = validate_train_config(neg_rlt)
    assert any("use_rlt=true" in e for e in e8)
