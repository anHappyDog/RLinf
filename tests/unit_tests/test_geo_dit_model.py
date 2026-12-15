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

"""Unit tests for Geo-DiT v2 geometry utilities, DINOv2+DiT model, and DDP trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from evaluations.vla_sim.policy import load_policy_metadata
from examples.sft.train_geo_dit import (
    GeoCacheDataset,
    WeightEma,
    augment_rgb_photometric,
    build_optimizer_param_groups,
    cosine_warmup_lr,
    parse_args,
    save_geo_dit_checkpoint,
)
from rlinf.data.datasets.openpi_official.action_space import (
    fr3_fk,
    fr3_link7_and_ee_fk,
    rotation_to_6d,
)
from rlinf.data.datasets.openpi_official.qtarget import RECIPE
from rlinf.models.embodiment.geo_dit import (
    GeoDitConfig,
    GeoDitPolicy,
    apply_ext_bg_geometry_dropout,
    build_ee_grav_grip_state,
    build_ee_rot6d_grip_state,
    build_ext_plucker_channels,
    build_ext_target_channels,
    compose_cam2ee_cv,
    compose_wrist_cam2base_cv,
    compute_ee_plucker_rays,
    compute_lighting_invariant_edge,
    compute_rel_depth_and_normal,
    compute_robot_frame_rays,
    dequantize_geo_i8,
    normalize_ext_rgb_to_geo,
    quantize_geo_i8,
    render_target_mask_channels,
    transform_ext_geo_to_ee_plucker,
    transform_ext_geo_to_robot_frame,
    transform_wri_geo_to_ee_plucker,
)

_TINY_DINOV2_CONFIG = {
    "hidden_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "mlp_ratio": 2,
    "patch_size": 14,
    "image_size": 224,
    "num_channels": 3,
}


def _small_config(
    *,
    use_rgb: bool = True,
    use_robot_frame: bool = False,
    use_wrist_edge: bool = False,
    freeze_dinov2: bool = False,
    rgb_drop_prob: float = 0.30,
) -> GeoDitConfig:
    return GeoDitConfig(
        geo_hw=(36, 48),
        patch_size=12,
        rgb_hw=(42, 56),
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        mlp_ratio=4.0,
        use_robot_frame=use_robot_frame,
        use_wrist_edge=use_wrist_edge,
        use_rgb=use_rgb,
        dinov2_model_path=None,
        dinov2_config=dict(_TINY_DINOV2_CONFIG) if use_rgb else None,
        freeze_dinov2=freeze_dinov2,
        rgb_drop_prob=rgb_drop_prob,
    )


def _sample_normalization_json() -> dict:
    return {
        "version": 2,
        "target_recipe": dict(RECIPE),
        "sampling_unit": "episode",
        "action_horizon": 8,
        "action_dim": 10,
        "model_adapter": {"action_representation": "ee_local_delta_pose6d"},
        "schemas": {
            "molmobot": {
                "weight": 1.0,
                "robot_identity": {
                    "robot_type": "franka_fr3",
                    "gripper_type": "robotiq_2f85",
                },
                "state": {
                    "q01": [-1.0] * 7 + [0.0],
                    "q99": [1.0] * 7 + [0.085],
                    "transform": "quantile",
                },
                "action": {
                    "q01": [-0.1] * 3 + [-1.0] * 6 + [0.0],
                    "q99": [0.1] * 3 + [1.0] * 6 + [1.0],
                    "transform": "quantile",
                },
            }
        },
    }


_DINOV2_BASE_CONFIG = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "mlp_ratio": 4,
    "patch_size": 14,
    "image_size": 518,
    "num_channels": 3,
}


def test_default_v2_parameter_counts_rgb_and_zero_rgb():
    # Use explicit DINOv2-Base config dict to avoid any host path dependency.
    cfg_rgb = GeoDitConfig(use_rgb=True, dinov2_config=dict(_DINOV2_BASE_CONFIG))
    m_rgb = GeoDitPolicy(cfg_rgb, load_pretrained=False)
    total_rgb = sum(p.numel() for p in m_rgb.parameters())
    dino_params = sum(p.numel() for p in m_rgb.dinov2.parameters())
    enc_params = sum(p.numel() for p in m_rgb.encoder_blocks.parameters())
    dec_params = sum(p.numel() for p in m_rgb.decoder_blocks.parameters())
    assert 85_000_000 <= dino_params <= 88_000_000
    assert 55_000_000 <= enc_params <= 58_000_000
    assert 74_000_000 <= dec_params <= 77_000_000
    assert 215_000_000 <= total_rgb <= 230_000_000
    assert m_rgb.config.dinov2_config is not None
    assert m_rgb.dinov2.embeddings.mask_token.requires_grad is False
    assert cfg_rgb.geo_hw == (108, 192)
    assert cfg_rgb.rgb_hw == (126, 224)
    assert cfg_rgb.out_hw == (108, 192)
    assert cfg_rgb.wri_channels == 4

    cfg_zero_rgb = GeoDitConfig(use_rgb=False)
    m_zero = GeoDitPolicy(cfg_zero_rgb)
    total_zero = sum(p.numel() for p in m_zero.parameters())
    assert m_zero.dinov2 is None and m_zero.vis_proj is None
    assert 130_000_000 <= total_zero <= 145_000_000


@pytest.mark.parametrize("use_rgb", [True, False])
def test_forward_loss_and_backward_gradient_flow(use_rgb: bool):
    torch.manual_seed(0)
    cfg = _small_config(use_rgb=use_rgb, rgb_drop_prob=0.0)
    model = GeoDitPolicy(cfg, load_pretrained=False)
    b, h, w = 2, 36, 48
    ext_geo = torch.randn(b, 6, h, w)
    wri_geo = torch.randn(b, 4, h, w)
    ext_rgb = torch.rand(b, 3, h, w) if use_rgb else None
    wri_rgb = torch.rand(b, 3, h, w) if use_rgb else None
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)
    action_mask = torch.ones(b, 8, 10, dtype=torch.bool)
    action_mask[0, 5:] = False

    # AdaLN-Zero init yields exact zero velocity on initial forward.
    mem = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=ext_rgb, wri_rgb=wri_rgb
    )
    v0 = model.decode_velocity(torch.randn(b, 8, 10), torch.full((b,), 0.5), mem)
    assert torch.allclose(v0, torch.zeros_like(v0))

    # Masked action positions must not affect loss.
    noise = torch.randn_like(actions)
    t = torch.tensor([0.3, 0.7])
    loss_a, metrics = model.compute_loss(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        actions,
        action_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        t=t,
        noise=noise,
    )
    actions_perturbed = actions.clone()
    actions_perturbed[0, 5:] = 999.0
    loss_b, _ = model.compute_loss(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        actions_perturbed,
        action_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        t=t,
        noise=noise,
    )
    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    assert set(metrics.keys()) == {"loss", "position3", "rotation6", "gripper1"}
    for val in metrics.values():
        assert torch.isfinite(val)

    # After 3 AdamW steps from AdaLN-Zero init, every active parameter receives finite grad.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, _ = model(
            ext_geo,
            wri_geo,
            state,
            state_mask,
            actions,
            action_mask,
            ext_rgb=ext_rgb,
            wri_rgb=wri_rgb,
        )
        loss.backward()
        opt.step()

    if use_rgb:
        assert model.dinov2.embeddings.mask_token.requires_grad is False
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_rgb_dropout_freeze_and_optimizer_param_groups():
    torch.manual_seed(4)
    cfg = _small_config(use_rgb=True, rgb_drop_prob=1.0)
    model = GeoDitPolicy(cfg, load_pretrained=False)
    b, h, w = 2, 36, 48
    ext_geo = torch.randn(b, 6, h, w)
    wri_geo = torch.randn(b, 4, h, w)
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    rgb_a = torch.zeros(b, 3, h, w)
    rgb_b = torch.ones(b, 3, h, w)

    # During training with rgb_drop_prob=1.0, RGB is dropped -> identical to Zero-RGB.
    model.train()
    mem_drop_a = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=rgb_a, wri_rgb=rgb_a
    )
    mem_drop_b = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=rgb_b, wri_rgb=rgb_b
    )
    mem_none = model.encode_condition(ext_geo, wri_geo, state, state_mask)
    assert torch.allclose(mem_drop_a, mem_drop_b, atol=1e-6)
    assert torch.allclose(mem_drop_a, mem_none, atol=1e-6)

    # During eval, rgb_drop_prob is inactive -> RGB actively modulates tokens.
    model.eval()
    mem_eval_a = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=rgb_a, wri_rgb=rgb_a
    )
    mem_eval_b = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=rgb_b, wri_rgb=rgb_b
    )
    assert not torch.allclose(mem_eval_a, mem_eval_b)

    # Separate DINOv2 (0.1x) vs DiT (1.0x) param groups.
    groups = build_optimizer_param_groups(
        model, lr=3e-4, weight_decay=1e-2, dinov2_lr_scale=0.1
    )
    by_name = {g["name"]: g for g in groups}
    assert by_name["dit_decay"]["lr"] == pytest.approx(3e-4)
    assert by_name["dit_nodecay"]["weight_decay"] == 0.0
    assert by_name["dinov2_decay"]["lr"] == pytest.approx(3e-5)
    assert by_name["dinov2_nodecay"]["lr"] == pytest.approx(3e-5)

    # Frozen DINOv2 stays in eval mode and is excluded from optimizer groups.
    frozen = GeoDitPolicy(
        _small_config(use_rgb=True, freeze_dinov2=True), load_pretrained=False
    )
    frozen.train()
    assert not frozen.dinov2.training
    assert all(not p.requires_grad for p in frozen.dinov2.parameters())
    frozen_groups = build_optimizer_param_groups(
        frozen, lr=3e-4, weight_decay=1e-2, dinov2_lr_scale=0.1
    )
    assert all(not g["name"].startswith("dinov2_") for g in frozen_groups)


@pytest.mark.parametrize("use_rgb", [True, False])
@pytest.mark.parametrize(
    "hw,expected_tokens",
    [
        ((108, 192), 2 * (9 * 16) + 1),
        ((144, 256), 2 * (12 * 22) + 1),
        ((96, 144), 2 * (8 * 12) + 1),
    ],
)
def test_2d_rope_arbitrary_resolutions(use_rgb: bool, hw, expected_tokens: int):
    torch.manual_seed(1)
    cfg = _small_config(use_rgb=use_rgb)
    model = GeoDitPolicy(cfg, load_pretrained=False).eval()
    b = 2
    ext_geo = torch.randn(b, 6, hw[0], hw[1])
    wri_geo = torch.randn(b, 4, hw[0], hw[1])
    ext_rgb = torch.rand(b, 3, hw[0], hw[1]) if use_rgb else None
    wri_rgb = torch.rand(b, 3, hw[0], hw[1]) if use_rgb else None
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)

    mem = model.encode_condition(
        ext_geo, wri_geo, state, state_mask, ext_rgb=ext_rgb, wri_rgb=wri_rgb
    )
    assert mem.shape == (b, expected_tokens, cfg.dim)
    assert torch.isfinite(mem).all()

    loss, _ = model.compute_loss(
        ext_geo, wri_geo, state, state_mask, actions, ext_rgb=ext_rgb, wri_rgb=wri_rgb
    )
    assert torch.isfinite(loss)

    pred = model.sample_actions(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=4,
    )
    assert pred.shape == (b, 8, 10)
    assert torch.isfinite(pred).all()


def test_deterministic_sample_actions_and_encoder_called_once():
    torch.manual_seed(2)
    cfg = _small_config(use_rgb=True)
    model = GeoDitPolicy(cfg, load_pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.05, 0.05)
    model.eval()

    ext_geo = torch.randn(2, 6, 36, 48)
    wri_geo = torch.randn(2, 4, 36, 48)
    ext_rgb = torch.rand(2, 3, 36, 48)
    wri_rgb = torch.rand(2, 3, 36, 48)
    state = torch.randn(2, 8)
    state_mask = torch.ones(2, 8, dtype=torch.bool)
    noise = torch.randn(2, 8, 10)

    counts = {"enc": 0, "dec": 0}
    orig_enc = model.encode_condition
    orig_dec = model.decode_velocity

    def _wrapped_enc(*args, **kwargs):
        counts["enc"] += 1
        return orig_enc(*args, **kwargs)

    def _wrapped_dec(*args, **kwargs):
        counts["dec"] += 1
        return orig_dec(*args, **kwargs)

    model.encode_condition = _wrapped_enc
    model.decode_velocity = _wrapped_dec

    out1 = model.sample_actions(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=10,
        noise=noise,
    )
    assert counts == {"enc": 1, "dec": 10}

    out2 = model.sample_actions(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=10,
        noise=noise,
    )
    assert torch.equal(out1, out2)

    dropped_mask = state_mask.clone()
    dropped_mask[:, :7] = False
    out_masked = model.sample_actions(
        ext_geo,
        wri_geo,
        state,
        dropped_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=10,
        noise=noise,
    )
    assert not torch.allclose(out1, out_masked)


def test_geometry_quantize_depth_normal_and_edge_invariance():
    raw5 = torch.zeros(2, 5, 16, 24)
    raw5[:, :3] = torch.tensor([0.0, 0.6, -0.8]).view(1, 3, 1, 1)
    raw5[:, 3:4] = 2.0
    raw5[:, 4:5] = -0.5
    q5 = quantize_geo_i8(raw5)
    assert q5.dtype == torch.int8
    dq5 = dequantize_geo_i8(q5)
    assert torch.allclose(dq5, raw5, atol=0.05)
    assert dequantize_geo_i8(q5[0, :4]).shape == (4, 16, 24)

    h, w = 48, 64
    yy, xx = torch.meshgrid(
        torch.linspace(0.5, 2.5, h), torch.linspace(0.5, 2.0, w), indexing="ij"
    )
    depth = yy + 0.5 * xx
    normal = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)
    mask = torch.ones((h, w), dtype=torch.bool)
    mask[:4, :4] = False
    depth_dirty = depth.clone()
    depth_dirty[0, 0] = float("inf")
    normal_dirty = normal.clone()
    normal_dirty[0, 0] = float("nan")

    n1, d1 = compute_rel_depth_and_normal(depth_dirty, normal_dirty, mask, (24, 32))
    n2, d2 = compute_rel_depth_and_normal(
        depth_dirty * 3.7, normal_dirty, mask, (24, 32)
    )
    assert n1.shape == (3, 24, 32) and d1.shape == (1, 24, 32)
    assert torch.allclose(d1, d2, atol=1e-5)
    assert torch.allclose(n1, n2, atol=1e-5)
    norms = n1.norm(dim=0)
    assert torch.allclose(
        norms[norms > 0], torch.ones_like(norms[norms > 0]), atol=1e-5
    )
    assert d1.min().item() >= -4.0 and d1.max().item() <= 4.0

    rgb = torch.zeros(48, 64, 3)
    rgb[12:36, 16:48] = 80.0
    rgb[20:28, 24:40] = 160.0
    e_base = compute_lighting_invariant_edge(rgb, (24, 32))
    e_scaled = compute_lighting_invariant_edge(rgb * 2.5 + 35.0, (24, 32))
    assert e_base.shape == (1, 24, 32)
    assert e_base.min().item() >= -1.0 and e_base.max().item() <= 1.0
    assert torch.allclose(e_base, e_scaled, atol=1e-4)


def test_build_ext_target_channels_dropout_jitter_blur_and_depth_diff():
    h, w = 108, 192
    normal = torch.zeros(3, h, w)
    normal[2] = 1.0
    rel_depth = torch.linspace(-2.0, 2.0, h).view(1, h, 1).expand(1, h, w).clone()
    bbox = [0.25, 0.25, 0.55, 0.65]

    clean = build_ext_target_channels(normal, rel_depth, bbox, augment=False)
    assert clean.shape == (6, h, w)
    assert torch.equal(clean[:3], normal)
    assert torch.equal(clean[3:4], rel_depth)
    diff = clean[4:5]
    mask = clean[5:6]
    assert mask.min().item() >= 0.0 and mask.max().item() <= 1.0
    assert mask[0, int(0.45 * h), int(0.40 * w)].item() == pytest.approx(1.0)
    assert diff[mask > 0.5].median().item() == pytest.approx(0.0, abs=1e-5)

    none_out = build_ext_target_channels(normal, rel_depth, None)
    drop_out = build_ext_target_channels(
        normal, rel_depth, bbox, drop_prob=1.0, rng=np.random.default_rng(0)
    )
    assert torch.equal(none_out[4:6], torch.zeros(2, h, w))
    assert torch.equal(drop_out[4:6], torch.zeros(2, h, w))

    blur_out = build_ext_target_channels(
        normal, rel_depth, bbox, blur_prob=1.0, rng=np.random.default_rng(1)
    )
    assert blur_out[5].sum().item() > mask.sum().item()

    aug1 = build_ext_target_channels(
        normal,
        rel_depth,
        bbox,
        augment=True,
        drop_prob=0.0,
        rng=np.random.default_rng(7),
    )
    aug2 = build_ext_target_channels(
        normal,
        rel_depth,
        bbox,
        augment=True,
        drop_prob=0.0,
        rng=np.random.default_rng(7),
    )
    assert torch.equal(aug1, aug2)
    assert not torch.allclose(aug1[5], mask)


@pytest.mark.parametrize("use_rgb", [True, False])
def test_checkpoint_round_trip_and_load_policy_metadata(tmp_path: Path, use_rgb: bool):
    torch.manual_seed(3)
    cfg = _small_config(use_rgb=use_rgb)
    model = GeoDitPolicy(cfg, load_pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.02, 0.02)
    model.eval()

    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
        "image_keys": ["base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"],
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path, 500, model, cfg, assets)
    assert (ckpt_dir / "CHECKPOINT_COMPLETE.json").is_file()
    assert (ckpt_dir / "actor/config.json").is_file()
    assert (ckpt_dir / "actor/canonical_qtarget.json").is_file()
    assert (ckpt_dir / "actor/upstream_assets/canonical_qtarget.json").is_file()
    assert (ckpt_dir / "actor/model_state_dict/full_weights.pt").is_file()

    cfg_disk = json.loads((ckpt_dir / "actor/config.json").read_text(encoding="utf-8"))
    assert cfg_disk["model_type"] == "GeoDitPolicy"
    assert cfg_disk["use_rgb"] is use_rgb

    loaded_assets, meta, is_fallback = load_policy_metadata(ckpt_dir)
    assert not is_fallback
    assert loaded_assets["normalization"]["action_dim"] == 10
    assert meta["action_horizon"] == 8
    assert meta["action_dim"] == 10
    assert meta["action_representation"] == "ee_local_delta_pose6d"

    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    ext_geo = torch.randn(1, 6, 36, 48)
    wri_geo = torch.randn(1, 4, 36, 48)
    ext_rgb = torch.rand(1, 3, 36, 48) if use_rgb else None
    wri_rgb = torch.rand(1, 3, 36, 48) if use_rgb else None
    state = torch.randn(1, 8)
    state_mask = torch.ones(1, 8, dtype=torch.bool)
    noise = torch.randn(1, 8, 10)
    out_orig = model.sample_actions(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=5,
        noise=noise,
    )
    out_reload = reloaded.sample_actions(
        ext_geo,
        wri_geo,
        state,
        state_mask,
        ext_rgb=ext_rgb,
        wri_rgb=wri_rgb,
        num_steps=5,
        noise=noise,
    )
    assert torch.equal(out_orig, out_reload)


def test_geo_cache_dataset_v2_rgb_and_photometric_aug(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    dataset_dir.mkdir()
    cache_dir.mkdir()

    frames = 12
    h, w = 24, 36
    parquet_path = dataset_dir / "ep0.parquet"
    action_rows = [[0.01 * i] * 7 + [float(i >= 6)] for i in range(frames)]
    state_rows = [
        [0.01 * i] * 7 + [0.08 * (1.0 - float(i >= 6))] for i in range(frames)
    ]
    mask_rows = [[True] * 8 for _ in range(frames)]
    table = pa.table(
        {
            "action": pa.array(action_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state": pa.array(state_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state_mask": pa.array(mask_rows, type=pa.list_(pa.bool_(), 8)),
        }
    )
    pq.write_table(table, parquet_path)

    (dataset_dir / "normalization.json").write_text(
        json.dumps(_sample_normalization_json()), encoding="utf-8"
    )
    train_row = {
        "catalog_id": "d18:ep_0000",
        "schema_id": "molmobot",
        "data_file": str(parquet_path),
        "row_offset": 0,
        "frames": frames,
        "core_range": [0, frames],
        "anchor_indices": list(range(frames)),
        "fps": 15.0,
    }
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(train_row) + "\n", encoding="utf-8"
    )

    for view in ("primary", "aux", "wrist"):
        geo = np.zeros((frames, 4, h, w), dtype=np.int8)
        geo[:, 2] = 127
        (cache_dir / f"shard_000_{view}.i8").write_bytes(geo.tobytes())
        rgb = np.zeros((frames, 3, h, w), dtype=np.uint8)
        rgb[:, 0] = 200
        rgb[:, 1] = 100
        rgb[:, 2] = 50
        (cache_dir / f"shard_000_{view}_rgb.u8").write_bytes(rgb.tobytes())

    ep_idx = {
        "shard_id": 0,
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "episode_id": "ep_0000",
        "data_file": str(parquet_path),
        "frames": frames,
        "shard_frame_offset": 0,
        "bbox_primary_xyxy": [0.2, 0.2, 0.6, 0.6],
        "bbox_aux_xyxy": [0.3, 0.3, 0.7, 0.7],
        "valid_bbox": True,
    }
    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(ep_idx) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": 2,
        "geo_hw": [h, w],
        "channels": {
            "primary": ["nx", "ny", "nz", "rel_depth"],
            "aux": ["nx", "ny", "nz", "rel_depth"],
            "wrist": ["nx", "ny", "nz", "rel_depth"],
            "primary_rgb": ["r", "g", "b"],
            "aux_rgb": ["r", "g", "b"],
            "wrist_rgb": ["r", "g", "b"],
        },
        "shards": [{"shard_id": 0, "total_frames": frames}],
        "complete": True,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Photometric aug produces valid [0, 1] RGB and exact grayscale when gray_prob=1.0.
    raw_rgb = np.stack(
        [np.full((h, w), 0.8), np.full((h, w), 0.4), np.full((h, w), 0.2)], axis=0
    ).astype(np.float32)
    aug_gray = augment_rgb_photometric(raw_rgb, np.random.default_rng(0), gray_prob=1.0)
    assert aug_gray.shape == (3, h, w)
    assert 0.0 <= aug_gray.min() <= aug_gray.max() <= 1.0
    assert np.allclose(aug_gray[0], aug_gray[1]) and np.allclose(
        aug_gray[1], aug_gray[2]
    )

    ds_rgb = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=True,
        use_wrist_edge=False,
        state_qpos_dropout_prob=1.0,
        bbox_augment=False,
        rgb_augment=True,
    )
    assert len(ds_rgb) == frames
    sample = ds_rgb[2]
    assert sample["ext_geo"].shape == (6, h, w)
    assert sample["wri_geo"].shape == (4, h, w)
    assert sample["ext_rgb"].shape == (3, h, w)
    assert sample["wri_rgb"].shape == (3, h, w)
    assert (
        0.0 <= sample["ext_rgb"].min().item() <= sample["ext_rgb"].max().item() <= 1.0
    )
    # Geometry normals are untouched by RGB photometric aug.
    assert torch.allclose(sample["ext_geo"][2], torch.ones(h, w))
    assert sample["state"].shape == (8,)
    assert sample["actions"].shape == (8, 10)
    assert sample["action_mask"].shape == (8, 10)
    assert torch.equal(sample["state"][:7], torch.zeros(7))
    assert not bool(sample["state_mask"][:7].any())
    assert bool(sample["state_mask"][7])

    # Zero-RGB mode omits ext_rgb / wri_rgb keys cleanly.
    ds_zero = GeoCacheDataset(cache_dir, dataset_dir, use_rgb=False, bbox_augment=False)
    sample_zero = ds_zero[2]
    assert "ext_rgb" not in sample_zero and "wri_rgb" not in sample_zero

    assert cosine_warmup_lr(250, 3e-4, 1e-5, 500, 1000) == pytest.approx(1.5e-4)
    assert cosine_warmup_lr(500, 3e-4, 1e-5, 500, 1000) == pytest.approx(3e-4)
    assert cosine_warmup_lr(1000, 3e-4, 1e-5, 500, 1000) == pytest.approx(1e-5)


def _look_at_cam2base_cv(
    cam_pos: np.ndarray, target: np.ndarray, *, roll_deg: float = 0.0
) -> np.ndarray:
    """Build OpenCV cam2base 4x4 (+X right, +Y down, +Z forward) in Robot Base Frame."""
    z_axis = target - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    if roll_deg != 0.0:
        rad = np.deg2rad(roll_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        x_rot = c * x_axis + s * y_axis
        y_rot = -s * x_axis + c * y_axis
        x_axis, y_axis = x_rot, y_rot
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = cam_pos
    return mat


def test_robot_frame_canonical_normals_and_viewing_rays():
    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    cam_a = _look_at_cam2base_cv(np.array([1.15, 0.0, 0.65]), target)
    # Camera B rotated 90 deg in azimuth around target with distinct height and roll.
    cam_b = _look_at_cam2base_cv(np.array([0.45, 0.70, 0.45]), target, roll_deg=20.0)
    assert not np.allclose(cam_a[:3, :3], cam_b[:3, :3])

    calib_size = (1280, 720)
    intrinsics = (900.0, 900.0, 640.0, 360.0)
    h, w = 108, 192
    n_table_base = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    n_cam_a_vec = (cam_a[:3, :3].T @ n_table_base).astype(np.float32)
    n_cam_b_vec = (cam_b[:3, :3].T @ n_table_base).astype(np.float32)
    assert not np.allclose(n_cam_a_vec, n_cam_b_vec)

    normal_a = torch.from_numpy(n_cam_a_vec).view(3, 1, 1).expand(3, h, w).clone()
    normal_b = torch.from_numpy(n_cam_b_vec).view(3, 1, 1).expand(3, h, w).clone()
    normal_a[:, :4, :4] = 0.0
    normal_b[:, :4, :4] = 0.0
    rel_depth = torch.linspace(-1.0, 1.0, h).view(1, h, 1).expand(1, h, w).clone()
    bbox = [0.25, 0.25, 0.55, 0.65]

    out_a = transform_ext_geo_to_robot_frame(
        normal_a,
        rel_depth,
        bbox,
        cam2base_cv=cam_a,
        intrinsics=intrinsics,
        calib_size=calib_size,
        augment=False,
    )
    out_b = transform_ext_geo_to_robot_frame(
        normal_b,
        rel_depth,
        bbox,
        cam2base_cv=cam_b,
        intrinsics=intrinsics,
        calib_size=calib_size,
        augment=False,
    )
    assert out_a.shape == (9, h, w) and out_b.shape == (9, h, w)
    expected_up = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
    assert torch.allclose(
        out_a[:3, 4:, 4:], expected_up.expand(3, h - 4, w - 4), atol=1e-5
    )
    assert torch.allclose(
        out_b[:3, 4:, 4:], expected_up.expand(3, h - 4, w - 4), atol=1e-5
    )
    assert torch.equal(out_a[:3, :4, :4], torch.zeros(3, 4, 4))
    assert torch.equal(out_b[:3, :4, :4], torch.zeros(3, 4, 4))
    assert torch.allclose(out_a[6:9].norm(dim=0), torch.ones(h, w), atol=1e-5)
    assert torch.allclose(out_b[6:9].norm(dim=0), torch.ones(h, w), atol=1e-5)

    # Verify viewing ray at projected pixel of a 3D point P_base matches (P_base - cam_pos)/||...||.
    p_base = np.array([0.52, -0.12, 0.08], dtype=np.float64)
    for cam in (cam_a, cam_b):
        # High-res check (calib_size == out_hw -> sub-pixel error < 1e-3).
        rays_hi = compute_robot_frame_rays(
            cam, intrinsics, calib_size, (calib_size[1], calib_size[0])
        )
        p_cam = cam[:3, :3].T @ (p_base - cam[:3, 3])
        assert p_cam[2] > 0.0
        u_px = intrinsics[0] * p_cam[0] / p_cam[2] + intrinsics[2]
        v_px = intrinsics[1] * p_cam[1] / p_cam[2] + intrinsics[3]
        col = int(np.floor(u_px))
        row = int(np.floor(v_px))
        expected_dir = (p_base - cam[:3, 3]) / np.linalg.norm(p_base - cam[:3, 3])
        assert torch.allclose(
            rays_hi[:, row, col],
            torch.from_numpy(expected_dir.astype(np.float32)),
            atol=1e-3,
        )

        # Downscaled out_hw=(108, 192) exact pixel-center projection check.
        rays_lo = compute_robot_frame_rays(cam, intrinsics, calib_size, (h, w))
        sx, sy = w / calib_size[0], h / calib_size[1]
        fx_s, fy_s = intrinsics[0] * sx, intrinsics[1] * sy
        cx_s, cy_s = intrinsics[2] * sx, intrinsics[3] * sy
        row_lo, col_lo = 42, 117
        p_cam_exact = np.array(
            [(col_lo + 0.5 - cx_s) / fx_s, (row_lo + 0.5 - cy_s) / fy_s, 1.0],
            dtype=np.float64,
        )
        p_base_exact = cam[:3, :3] @ (0.85 * p_cam_exact) + cam[:3, 3]
        exp_lo = (p_base_exact - cam[:3, 3]) / np.linalg.norm(p_base_exact - cam[:3, 3])
        assert torch.allclose(
            rays_lo[:, row_lo, col_lo],
            torch.from_numpy(exp_lo.astype(np.float32)),
            atol=1e-5,
        )


def test_geo_dit_v3_robot_frame_forward_backward_and_checkpoint_round_trip(
    tmp_path: Path,
):
    # Backward compatibility: default config and legacy v2 dict stay 6ch / use_robot_frame=False.
    default_cfg = GeoDitConfig()
    assert default_cfg.use_robot_frame is False
    assert default_cfg.ext_channels == 6
    legacy_dict = default_cfg.to_dict()
    legacy_dict.pop("use_robot_frame")
    legacy_cfg = GeoDitConfig.from_dict(legacy_dict)
    assert legacy_cfg.use_robot_frame is False
    assert legacy_cfg.ext_channels == 6

    torch.manual_seed(11)
    cfg = _small_config(use_rgb=False, use_robot_frame=True, use_wrist_edge=True)
    assert cfg.use_robot_frame is True
    assert cfg.ext_channels == 9
    assert cfg.wri_channels == 5

    model = GeoDitPolicy(cfg, load_pretrained=False)
    assert model.dinov2 is None
    assert model.ext_patch_embed.in_channels == 9
    assert model.wri_patch_embed.in_channels == 5

    b, h, w = 2, 36, 48
    ext_geo = torch.randn(b, 9, h, w)
    wri_geo = torch.randn(b, 5, h, w)
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)
    action_mask = torch.ones(b, 8, 10, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, metrics = model(ext_geo, wri_geo, state, state_mask, actions, action_mask)
        assert torch.isfinite(loss)
        assert all(torch.isfinite(v) for v in metrics.values())
        loss.backward()
        opt.step()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    model.eval()
    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
        "image_keys": ["base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"],
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path, 1000, model, cfg, assets)
    cfg_disk = json.loads((ckpt_dir / "actor/config.json").read_text(encoding="utf-8"))
    assert cfg_disk["use_robot_frame"] is True
    assert cfg_disk["ext_channels"] == 9
    assert cfg_disk["use_wrist_edge"] is True
    assert cfg_disk["wri_channels"] == 5

    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    assert reloaded.config.use_robot_frame is True
    assert reloaded.config.ext_channels == 9
    noise = torch.randn(b, 8, 10)
    out_orig = model.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=5, noise=noise
    )
    out_reload = reloaded.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=5, noise=noise
    )
    assert torch.equal(out_orig, out_reload)


def test_geo_cache_dataset_v3_robot_frame_and_missing_cameras(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    dataset_dir.mkdir()
    cache_dir.mkdir()

    frames = 6
    h, w = 24, 36
    parquet_path = dataset_dir / "ep0.parquet"
    action_rows = [[0.01 * i] * 7 + [float(i >= 3)] for i in range(frames)]
    state_rows = [
        [0.01 * i] * 7 + [0.08 * (1.0 - float(i >= 3))] for i in range(frames)
    ]
    mask_rows = [[True] * 8 for _ in range(frames)]
    table = pa.table(
        {
            "action": pa.array(action_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state": pa.array(state_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state_mask": pa.array(mask_rows, type=pa.list_(pa.bool_(), 8)),
        }
    )
    pq.write_table(table, parquet_path)

    (dataset_dir / "normalization.json").write_text(
        json.dumps(_sample_normalization_json()), encoding="utf-8"
    )
    train_row = {
        "catalog_id": "d18:ep_0000",
        "schema_id": "molmobot",
        "data_file": str(parquet_path),
        "row_offset": 0,
        "frames": frames,
        "core_range": [0, frames],
        "anchor_indices": list(range(frames)),
        "fps": 15.0,
    }
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(train_row) + "\n", encoding="utf-8"
    )

    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    cam_p = _look_at_cam2base_cv(np.array([1.15, 0.0, 0.65]), target)
    cam_a = _look_at_cam2base_cv(np.array([0.45, 0.70, 0.65]), target)
    intr_p = [900.0, 900.0, 640.0, 360.0]
    intr_a = [850.0, 850.0, 640.0, 360.0]
    calib_size = [1280, 720]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for view, cam_mat in (("primary", cam_p), ("aux", cam_a), ("wrist", np.eye(4))):
        n_cam = (cam_mat[:3, :3].T @ up).astype(np.float32)
        geo_f = torch.zeros(frames, 4, h, w, dtype=torch.float32)
        geo_f[:, :3] = torch.from_numpy(n_cam).view(1, 3, 1, 1)
        geo_i8 = quantize_geo_i8(geo_f).numpy()
        (cache_dir / f"shard_000_{view}.i8").write_bytes(geo_i8.tobytes())
        rgb = np.full((frames, 3, h, w), 120, dtype=np.uint8)
        (cache_dir / f"shard_000_{view}_rgb.u8").write_bytes(rgb.tobytes())

    ep_idx = {
        "shard_id": 0,
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "episode_id": "ep_0000",
        "data_file": str(parquet_path),
        "frames": frames,
        "shard_frame_offset": 0,
        "bbox_primary_xyxy": [0.2, 0.2, 0.6, 0.6],
        "bbox_aux_xyxy": [0.3, 0.3, 0.7, 0.7],
        "valid_bbox": True,
    }
    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(ep_idx) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": 2,
        "geo_hw": [h, w],
        "channels": {
            "primary": ["nx", "ny", "nz", "rel_depth"],
            "aux": ["nx", "ny", "nz", "rel_depth"],
            "wrist": ["nx", "ny", "nz", "rel_depth"],
        },
        "shards": [{"shard_id": 0, "total_frames": frames}],
        "complete": True,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Missing episode_cameras.jsonl and no inline camera fields -> FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="episode_cameras.jsonl"):
        GeoCacheDataset(cache_dir, dataset_dir, use_rgb=False, use_robot_frame=True)

    # episode_cameras.jsonl present but missing this catalog_id -> KeyError.
    cam_file = cache_dir / "episode_cameras.jsonl"
    cam_file.write_text(
        json.dumps(
            {
                "ep_idx": 99,
                "catalog_id": "d18:ep_other",
                "primary_cam2base_cv": cam_p.tolist(),
                "aux_cam2base_cv": cam_a.tolist(),
                "primary_intrinsics": intr_p,
                "aux_intrinsics": intr_a,
                "calib_size": calib_size,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="d18:ep_0000"):
        GeoCacheDataset(cache_dir, dataset_dir, use_rgb=False, use_robot_frame=True)

    # Valid episode_cameras.jsonl -> 9ch ext_geo with canonical [0, 0, +1] normals & unit rays.
    cam_row = {
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "primary_cam2base_cv": cam_p.tolist(),
        "aux_cam2base_cv": cam_a.tolist(),
        "primary_intrinsics": intr_p,
        "aux_intrinsics": intr_a,
        "calib_size": calib_size,
    }
    cam_file.write_text(json.dumps(cam_row) + "\n", encoding="utf-8")

    ds_primary = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_robot_frame=True,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    sample_p = ds_primary[1]
    assert sample_p["ext_geo"].shape == (9, h, w)
    expected_up = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, h, w)
    assert torch.allclose(sample_p["ext_geo"][:3], expected_up, atol=0.02)
    exp_rays_p = compute_robot_frame_rays(cam_p, intr_p, tuple(calib_size), (h, w))
    assert torch.allclose(sample_p["ext_geo"][6:9], exp_rays_p, atol=1e-5)

    ds_aux = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_robot_frame=True,
        aux_view_prob=1.0,
        bbox_augment=False,
    )
    sample_a = ds_aux[1]
    assert sample_a["ext_geo"].shape == (9, h, w)
    assert torch.allclose(sample_a["ext_geo"][:3], expected_up, atol=0.02)
    exp_rays_a = compute_robot_frame_rays(cam_a, intr_a, tuple(calib_size), (h, w))
    assert torch.allclose(sample_a["ext_geo"][6:9], exp_rays_a, atol=1e-5)
    assert not torch.allclose(sample_p["ext_geo"][6:9], sample_a["ext_geo"][6:9])

    # Fallback to inline camera fields in episode_index.jsonl when episode_cameras.jsonl is absent.
    cam_file.unlink()
    ep_idx_inline = {**ep_idx, **{k: cam_row[k] for k in cam_row if k not in ep_idx}}
    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(ep_idx_inline) + "\n", encoding="utf-8"
    )
    ds_inline = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_robot_frame=True,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    assert torch.equal(ds_inline[1]["ext_geo"], sample_p["ext_geo"])


@pytest.mark.parametrize(
    "hw,expected_grid",
    [
        ((108, 192), (14, 24)),
        ((144, 144), (18, 18)),
        ((96, 128), (12, 16)),
    ],
)
def test_conv_patch_stem_arbitrary_resolutions_and_validation(
    hw: tuple[int, int], expected_grid: tuple[int, int]
):
    with pytest.raises(ValueError, match="divisible by 4"):
        GeoDitConfig(patch_size=10, use_conv_stem=True, use_rgb=False)

    torch.manual_seed(21)
    cfg = GeoDitConfig(
        geo_hw=hw,
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_robot_frame=True,
        use_wrist_edge=True,
        use_conv_stem=True,
    )
    model = GeoDitPolicy(cfg, load_pretrained=False)
    b = 2
    ext_geo = torch.randn(b, 9, hw[0], hw[1])
    wri_geo = torch.randn(b, 5, hw[0], hw[1])
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)

    mem = model.encode_condition(ext_geo, wri_geo, state, state_mask)
    expected_tokens = 2 * (expected_grid[0] * expected_grid[1]) + 1
    assert mem.shape == (b, expected_tokens, cfg.dim)
    assert torch.isfinite(mem).all()

    loss, _ = model.compute_loss(ext_geo, wri_geo, state, state_mask, actions)
    assert torch.isfinite(loss)
    pred = model.sample_actions(ext_geo, wri_geo, state, state_mask, num_steps=3)
    assert pred.shape == (b, 8, 10) and torch.isfinite(pred).all()


def test_time_view_bias_zero_init_grad_flow_and_round_trip(tmp_path: Path):
    torch.manual_seed(22)
    base_cfg = _small_config(use_rgb=False)
    bias_cfg = GeoDitConfig.from_dict(
        {**base_cfg.to_dict(), "use_time_view_bias": True}
    )
    base = GeoDitPolicy(base_cfg, load_pretrained=False)
    with_bias = GeoDitPolicy(bias_cfg, load_pretrained=False)

    # Give all shared parameters identical non-zero weights while keeping time_view_bias zero.
    with torch.no_grad():
        for p in base.parameters():
            p.uniform_(-0.05, 0.05)
    missing, unexpected = with_bias.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == 2 * bias_cfg.dec_layers
    for block in with_bias.decoder_blocks:
        assert block.time_view_bias is not None
        assert torch.equal(
            block.time_view_bias.weight, torch.zeros_like(block.time_view_bias.weight)
        )
        assert torch.equal(
            block.time_view_bias.bias, torch.zeros_like(block.time_view_bias.bias)
        )

    base.eval()
    with_bias.eval()
    ext_geo = torch.randn(2, 6, 36, 48)
    wri_geo = torch.randn(2, 4, 36, 48)
    state = torch.randn(2, 8)
    state_mask = torch.ones(2, 8, dtype=torch.bool)
    noise = torch.randn(2, 8, 10)
    out_base = base.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    out_bias = with_bias.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    assert torch.allclose(out_base, out_bias, atol=1e-5)

    # Verify non-zero gradients flow into time_view_bias.weight and .bias.
    with_bias.train()
    actions = torch.randn(2, 8, 10)
    loss, _ = with_bias.compute_loss(ext_geo, wri_geo, state, state_mask, actions)
    loss.backward()
    for block in with_bias.decoder_blocks:
        assert block.time_view_bias is not None
        assert block.time_view_bias.weight.grad is not None
        assert torch.isfinite(block.time_view_bias.weight.grad).all()
        assert block.time_view_bias.weight.grad.abs().sum().item() > 0.0
        assert block.time_view_bias.bias.grad.abs().sum().item() > 0.0

    # Non-zero time_view_bias modulates predictions and survives checkpoint round-trip.
    with torch.no_grad():
        for block in with_bias.decoder_blocks:
            block.time_view_bias.weight.uniform_(-0.2, 0.2)
    with_bias.eval()
    out_mod = with_bias.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    assert not torch.allclose(out_base, out_mod)

    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path, 250, with_bias, bias_cfg, assets)
    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    assert reloaded.config.use_time_view_bias is True
    out_reload = reloaded.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    assert torch.equal(out_mod, out_reload)


def test_multi_t_stratified_fm_and_subspace_loss_balance():
    torch.manual_seed(23)
    k = 8
    cfg = GeoDitConfig(
        geo_hw=(32, 32),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_conv_stem=True,
        use_time_view_bias=True,
        time_sampling="uniform_stratified",
        num_t_samples=k,
        loss_balance="subspace",
    )
    model = GeoDitPolicy(cfg, load_pretrained=False)
    b = 3
    ext_geo = torch.randn(b, 6, 32, 32)
    wri_geo = torch.randn(b, 4, 32, 32)
    state = torch.randn(b, 8)
    state_mask = torch.ones(b, 8, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)
    action_mask = torch.ones(b, 8, 10, dtype=torch.bool)
    action_mask[0, 6:] = False

    seen: dict[str, object] = {"enc": 0, "dec": 0, "t": None, "mem_shape": None}
    orig_enc = model.encode_condition
    orig_dec = model.decode_velocity

    def _spy_enc(*args, **kwargs):
        seen["enc"] = int(seen["enc"]) + 1
        return orig_enc(*args, **kwargs)

    def _spy_dec(x_t, t, mem, **kwargs):
        seen["dec"] = int(seen["dec"]) + 1
        seen["t"] = t.detach().clone()
        seen["mem_shape"] = tuple(mem.shape)
        return orig_dec(x_t, t, mem, **kwargs)

    model.encode_condition = _spy_enc
    model.decode_velocity = _spy_dec

    loss, metrics = model.compute_loss(
        ext_geo, wri_geo, state, state_mask, actions, action_mask
    )
    assert seen["enc"] == 1
    assert seen["dec"] == 1
    assert seen["mem_shape"][0] == b * k
    t_bk = seen["t"].view(b, k)
    for j in range(k):
        lo = max(1e-4, j / float(k)) - 1e-6
        hi = min(1.0 - 1e-4, (j + 1) / float(k)) + 1e-6
        assert bool(((t_bk[:, j] >= lo) & (t_bk[:, j] <= hi)).all())

    # Subspace-balanced loss equals exact (pos3 + rot6 + grip1) / 3.
    expected_sub = (
        metrics["position3"] + metrics["rotation6"] + metrics["gripper1"]
    ) / 3.0
    assert torch.allclose(loss.detach(), expected_sub, atol=1e-6)

    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"

    # Partial empty subspace mask (gripper masked out -> average over pos3 & rot6 only).
    no_grip_mask = torch.ones(b, 8, 10, dtype=torch.bool)
    no_grip_mask[:, :, 9:10] = False
    loss_ng, metrics_ng = model.compute_loss(
        ext_geo, wri_geo, state, state_mask, actions, no_grip_mask
    )
    expected_ng = 0.5 * (metrics_ng["position3"] + metrics_ng["rotation6"])
    assert torch.allclose(loss_ng.detach(), expected_ng, atol=1e-6)

    # Stratified logit_normal also covers ordered quantiles with finite loss.
    cfg_ln = GeoDitConfig.from_dict({**cfg.to_dict(), "time_sampling": "logit_normal"})
    model_ln = GeoDitPolicy(cfg_ln, load_pretrained=False)
    loss_ln, _ = model_ln.compute_loss(ext_geo, wri_geo, state, state_mask, actions)
    assert torch.isfinite(loss_ln)


def test_ema_update_checkpoint_round_trip_and_legacy_compat(tmp_path: Path):
    # Legacy v2/v3 config without v3.5 keys deserializes to exact defaults.
    legacy = GeoDitConfig().to_dict()
    for key in ("use_conv_stem", "use_time_view_bias", "num_t_samples", "loss_balance"):
        legacy.pop(key)
    restored = GeoDitConfig.from_dict(legacy)
    assert restored.use_conv_stem is False
    assert restored.use_time_view_bias is False
    assert restored.num_t_samples == 1
    assert restored.loss_balance == "element"

    # CLI parser accepts all v3.5 flags with expected defaults & overrides.
    args_default = parse_args(
        ["--cache-dir", "/tmp/c", "--dataset-dir", "/tmp/d", "--output-dir", "/tmp/o"]
    )
    assert args_default.use_conv_stem is False
    assert args_default.use_time_view_bias is False
    assert args_default.num_t_samples == 1
    assert args_default.loss_balance == "element"
    assert args_default.ema_decay == 0.0
    assert args_default.adam_beta2 == pytest.approx(0.95)

    args_v35 = parse_args(
        [
            "--cache-dir",
            "/tmp/c",
            "--dataset-dir",
            "/tmp/d",
            "--output-dir",
            "/tmp/o",
            "--use-conv-stem",
            "--use-time-view-bias",
            "--num-t-samples",
            "8",
            "--loss-balance",
            "subspace",
            "--time-sampling",
            "uniform_stratified",
            "--ema-decay",
            "0.999",
            "--adam-beta2",
            "0.995",
        ]
    )
    assert args_v35.use_conv_stem is True
    assert args_v35.use_time_view_bias is True
    assert args_v35.num_t_samples == 8
    assert args_v35.loss_balance == "subspace"
    assert args_v35.time_sampling == "uniform_stratified"
    assert args_v35.ema_decay == pytest.approx(0.999)
    assert args_v35.adam_beta2 == pytest.approx(0.995)

    # WeightEma warmup math + _orig_mod unwrapping + EMA primary checkpoint save/load.
    torch.manual_seed(24)
    cfg = _small_config(use_rgb=False)
    model = GeoDitPolicy(cfg, load_pretrained=False)

    class _CompileStub(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    wrapped = _CompileStub(model)
    ema = WeightEma(wrapped, decay=0.999)
    init_view = model.view_emb.detach().clone()

    with torch.no_grad():
        model.view_emb.fill_(2.0)
    d1 = ema.update(wrapped, step=1)
    assert d1 == pytest.approx(2.0 / 11.0)
    expected_step1 = d1 * init_view + (1.0 - d1) * torch.full_like(init_view, 2.0)
    assert torch.allclose(ema.shadow["view_emb"], expected_step1, atol=1e-6)

    # Saving with ema writes EMA weights (not live model weights) as full_weights.pt.
    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path, 500, wrapped, cfg, assets, ema=ema)
    marker = json.loads(
        (ckpt_dir / "CHECKPOINT_COMPLETE.json").read_text(encoding="utf-8")
    )
    assert marker["ema_decay"] == pytest.approx(0.999)

    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu")
    assert torch.allclose(reloaded.view_emb, expected_step1, atol=1e-6)
    assert not torch.allclose(reloaded.view_emb, model.view_emb)


def test_ee_plucker_translation_invariance_two_view_triangulation_and_fk():
    # 1. Exact FR3 FK parity with action_space.fr3_fk (< 1e-12) for single and batched q7.
    rng = np.random.default_rng(42)
    q_batch = rng.uniform(-1.5, 1.5, size=(16, 7))
    l7_p_b, l7_r_b, ee_p_b, ee_r_b = fr3_link7_and_ee_fk(q_batch)
    ref_p_b, ref_r_b = fr3_fk(q_batch)
    assert np.max(np.abs(ee_p_b - ref_p_b)) < 1e-12
    assert np.max(np.abs(ee_r_b - ref_r_b)) < 1e-12
    assert np.max(np.abs((ee_p_b - l7_p_b) - l7_r_b[..., :, 2] * 0.262)) < 1e-12

    q_single = np.array([0.2, -0.5, 0.3, -2.1, -0.4, 1.4, 0.7], dtype=np.float64)
    l7_p, l7_r, ee_p, ee_r = fr3_link7_and_ee_fk(q_single)
    ref_p, ref_r = fr3_fk(q_single)
    assert np.max(np.abs(ee_p - ref_p)) < 1e-12
    assert np.max(np.abs(ee_r - ref_r)) < 1e-12

    # build_ee_rot6d_grip_state matches action_space.rotation_to_6d column order.
    s7 = build_ee_rot6d_grip_state(ee_r, 0.75)
    assert s7.shape == (7,) and s7.dtype == np.float32
    assert np.allclose(s7[:6], rotation_to_6d(ee_r).astype(np.float32), atol=1e-6)
    assert s7[6] == pytest.approx(0.75)

    # 2. Exact 3D translation invariance of compute_ee_plucker_rays (bit-identical d_perp_ee).
    target = np.array([0.48, -0.05, 0.05], dtype=np.float64)
    cam_ext = _look_at_cam2base_cv(np.array([1.15, 0.15, 0.65]), target, roll_deg=10.0)
    calib_size = (1280, 720)
    intr_ext = (908.0, 907.0, 643.0, 364.0)
    out_hw = (108, 192)
    ray_a, d_perp_a = compute_ee_plucker_rays(
        cam_ext, intr_ext, calib_size, out_hw, ee_p
    )
    delta = np.array([1.25, -0.75, 0.5], dtype=np.float64)
    cam_ext_shifted = cam_ext.copy()
    cam_ext_shifted[:3, 3] += delta
    ray_b, d_perp_b = compute_ee_plucker_rays(
        cam_ext_shifted, intr_ext, calib_size, out_hw, ee_p + delta
    )
    assert torch.equal(ray_a, ray_b)
    assert torch.equal(d_perp_a, d_perp_b)
    # Every d_perp_ee vector is orthogonal to its viewing ray.
    assert torch.allclose((d_perp_a * ray_a).sum(dim=0), torch.zeros(out_hw), atol=1e-5)

    # Reject non-4x4 cam2base_cv and non-finite inputs.
    with pytest.raises(ValueError, match="4, 4"):
        compute_ee_plucker_rays(np.eye(3), intr_ext, calib_size, out_hw, ee_p)
    with pytest.raises(ValueError, match="non-finite"):
        compute_ee_plucker_rays(
            cam_ext, intr_ext, calib_size, out_hw, np.array([0.0, np.nan, 0.0])
        )

    # 3. Exact two-view Plucker ray intersection reconstructing P_base - ee_pos_base.
    # Compose wrist camera from link7 pose + nominal MuJoCo local pose.
    wrist_pos_local = np.array([-0.0111594, -0.0986077, 0.118217], dtype=np.float64)
    wrist_quat_wxyz = np.array(
        [-0.0406168, 0.00948838, 0.969315, -0.242259], dtype=np.float64
    )
    cam_wri = compose_wrist_cam2base_cv(l7_p, l7_r, wrist_pos_local, wrist_quat_wxyz)
    assert cam_wri.shape == (4, 4)
    assert np.allclose(cam_wri[:3, :3].T @ cam_wri[:3, :3], np.eye(3), atol=1e-12)
    assert np.linalg.det(cam_wri[:3, :3]) == pytest.approx(1.0, abs=1e-12)

    intr_wri = (909.875, 908.881, 642.1258, 377.137)
    # Place 3D point 0.25m in front of the wrist camera so it is visible in both cameras.
    p_base = cam_wri[:3, 3] + 0.25 * cam_wri[:3, 2]
    cam_ext2 = _look_at_cam2base_cv(p_base + np.array([0.45, 0.35, 0.40]), p_base)
    hi_hw = (calib_size[1], calib_size[0])

    ray_ext_hi, dperp_ext_hi = compute_ee_plucker_rays(
        cam_ext2, intr_ext, calib_size, hi_hw, ee_p
    )
    ray_wri_hi, dperp_wri_hi = compute_ee_plucker_rays(
        cam_wri, intr_wri, calib_size, hi_hw, ee_p
    )

    def _project_rc(cam_mat: np.ndarray, intr: tuple[float, ...], pt: np.ndarray):
        p_cam = cam_mat[:3, :3].T @ (pt - cam_mat[:3, 3])
        assert p_cam[2] > 0.05
        u = intr[0] * p_cam[0] / p_cam[2] + intr[2]
        v = intr[1] * p_cam[1] / p_cam[2] + intr[3]
        return int(np.floor(v)), int(np.floor(u))

    r_e, c_e = _project_rc(cam_ext2, intr_ext, p_base)
    r_w, c_w = _project_rc(cam_wri, intr_wri, p_base)
    u1 = ray_ext_hi[:, r_e, c_e].numpy().astype(np.float64)
    p1 = dperp_ext_hi[:, r_e, c_e].numpy().astype(np.float64)
    u2 = ray_wri_hi[:, r_w, c_w].numpy().astype(np.float64)
    p2 = dperp_wri_hi[:, r_w, c_w].numpy().astype(np.float64)

    # Solve closest intersection of L1(s) = p1 + s*u1 and L2(t) = p2 + t*u2 in EE frame.
    dot12 = float(np.dot(u1, u2))
    denom = 1.0 - dot12 * dot12
    assert denom > 0.05
    diff = p2 - p1
    s = (float(np.dot(diff, u1)) - dot12 * float(np.dot(diff, u2))) / denom
    t = (dot12 * float(np.dot(diff, u1)) - float(np.dot(diff, u2))) / denom
    p_ee_recon = 0.5 * ((p1 + s * u1) + (p2 + t * u2))
    p_ee_true = p_base - ee_p
    assert np.linalg.norm(p_ee_recon - p_ee_true) < 1e-3

    # 4. Verify 12ch ext_geo and 10ch wri_geo channel assembly.
    h, w = 24, 36
    up_base = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n_ext_cam = (
        torch.from_numpy((cam_ext2[:3, :3].T @ up_base).astype(np.float32))
        .view(3, 1, 1)
        .expand(3, h, w)
        .clone()
    )
    n_wri_cam = (
        torch.from_numpy((cam_wri[:3, :3].T @ up_base).astype(np.float32))
        .view(3, 1, 1)
        .expand(3, h, w)
        .clone()
    )
    rel_d = torch.zeros(1, h, w)
    ext12 = transform_ext_geo_to_ee_plucker(
        n_ext_cam,
        rel_d,
        [0.2, 0.2, 0.6, 0.6],
        cam2base_cv=cam_ext2,
        intrinsics=intr_ext,
        calib_size=calib_size,
        ee_pos_base=ee_p,
        augment=False,
    )
    wri10 = transform_wri_geo_to_ee_plucker(
        n_wri_cam,
        rel_d,
        cam2base_cv=cam_wri,
        intrinsics=intr_wri,
        calib_size=calib_size,
        ee_pos_base=ee_p,
    )
    assert ext12.shape == (12, h, w)
    assert wri10.shape == (10, h, w)
    exp_up = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, h, w)
    assert torch.allclose(ext12[:3], exp_up, atol=1e-5)
    assert torch.allclose(wri10[:3], exp_up, atol=1e-5)
    assert torch.allclose(ext12[6:9].norm(dim=0), torch.ones(h, w), atol=1e-5)
    assert torch.allclose(wri10[4:7].norm(dim=0), torch.ones(h, w), atol=1e-5)


def test_geo_dit_v4_ee_plucker_qk_norm_compile_and_v35_compat(tmp_path: Path):
    # Mutual exclusivity & config validation.
    with pytest.raises(ValueError, match="mutually exclusive"):
        GeoDitConfig(use_ee_plucker=True, use_robot_frame=True, use_rgb=False)
    with pytest.raises(ValueError, match="mutually exclusive"):
        GeoDitConfig(use_ee_plucker=True, use_wrist_edge=True, use_rgb=False)
    with pytest.raises(ValueError, match="state_representation"):
        GeoDitConfig(state_representation="invalid", use_rgb=False)

    # Backward compat: legacy v3.5 config dict without v4 keys deserializes cleanly.
    v35_dict = GeoDitConfig(
        use_rgb=False,
        use_robot_frame=True,
        use_wrist_edge=True,
        use_conv_stem=True,
        use_time_view_bias=True,
        num_t_samples=4,
        loss_balance="subspace",
    ).to_dict()
    for key in ("use_ee_plucker", "use_qk_norm", "state_representation"):
        v35_dict.pop(key)
    v35_restored = GeoDitConfig.from_dict(v35_dict)
    assert v35_restored.use_ee_plucker is False
    assert v35_restored.use_qk_norm is False
    assert v35_restored.state_representation == "qpos8"
    assert v35_restored.state_dim == 8
    assert v35_restored.ext_channels == 9
    assert v35_restored.wri_channels == 5

    # v4 full config: 12ch ext, 10ch wri, 7D ee_rot6d_grip state, QK-Norm, conv stem, view bias.
    torch.manual_seed(31)
    cfg = GeoDitConfig(
        geo_hw=(32, 48),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_ee_plucker=True,
        use_qk_norm=True,
        state_representation="ee_rot6d_grip",
        use_conv_stem=True,
        use_time_view_bias=True,
        num_t_samples=4,
        loss_balance="subspace",
        time_sampling="uniform_stratified",
    )
    assert cfg.ext_channels == 12
    assert cfg.wri_channels == 10
    assert cfg.state_dim == 7

    model = GeoDitPolicy(cfg, load_pretrained=False)
    assert model.ext_patch_embed.in_channels == 12
    assert model.wri_patch_embed.in_channels == 10
    for blk in model.encoder_blocks:
        assert isinstance(blk.q_norm, torch.nn.RMSNorm)
        assert isinstance(blk.k_norm, torch.nn.RMSNorm)
    for blk in model.decoder_blocks:
        assert isinstance(blk.sa_q_norm, torch.nn.RMSNorm)
        assert isinstance(blk.sa_k_norm, torch.nn.RMSNorm)
        assert isinstance(blk.ca_q_norm, torch.nn.RMSNorm)
        assert isinstance(blk.ca_k_norm, torch.nn.RMSNorm)

    b, h, w = 2, 32, 48
    ext_geo = torch.randn(b, 12, h, w)
    wri_geo = torch.randn(b, 10, h, w)
    state = torch.randn(b, 7)
    state_mask = torch.ones(b, 7, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)
    action_mask = torch.ones(b, 8, 10, dtype=torch.bool)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, metrics = model(ext_geo, wri_geo, state, state_mask, actions, action_mask)
        assert torch.isfinite(loss)
        assert all(torch.isfinite(v) for v in metrics.values())
        loss.backward()
        opt.step()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    # Checkpoint roundtrip preserves exact v4 config & deterministic sample_actions output.
    model.eval()
    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path, 400, model, cfg, assets)
    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    assert reloaded.config.use_ee_plucker is True
    assert reloaded.config.use_qk_norm is True
    assert reloaded.config.state_representation == "ee_rot6d_grip"
    assert reloaded.config.state_dim == 7
    noise = torch.randn(b, 8, 10)
    out_orig = model.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    out_reload = reloaded.sample_actions(
        ext_geo, wri_geo, state, state_mask, num_steps=4, noise=noise
    )
    assert torch.equal(out_orig, out_reload)

    # bf16 + torch.compile(fullgraph=True) zero graph-breaks verification on CUDA.
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        m_cuda = GeoDitPolicy(cfg, load_pretrained=False).to(dev)
        m_compiled = torch.compile(m_cuda, fullgraph=True)
        ext_c = ext_geo.to(dev)
        wri_c = wri_geo.to(dev)
        st_c = state.to(dev)
        sm_c = state_mask.to(dev)
        act_c = actions.to(dev)
        am_c = action_mask.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_c, _ = m_compiled(ext_c, wri_c, st_c, sm_c, act_c, am_c)
        loss_c.backward()
        assert torch.isfinite(loss_c)


def test_geo_cache_dataset_v4_ee_plucker_and_cli(tmp_path: Path):
    args_v4 = parse_args(
        [
            "--cache-dir",
            "/tmp/c",
            "--dataset-dir",
            "/tmp/d",
            "--output-dir",
            "/tmp/o",
            "--use-ee-plucker",
            "--use-qk-norm",
            "--state-representation",
            "ee_rot6d_grip",
            "--ee-rot-noise-std",
            "0.03",
        ]
    )
    assert args_v4.use_ee_plucker is True
    assert args_v4.use_qk_norm is True
    assert args_v4.state_representation == "ee_rot6d_grip"
    assert args_v4.ee_rot_noise_std == pytest.approx(0.03)

    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    dataset_dir.mkdir()
    cache_dir.mkdir()

    frames = 6
    h, w = 24, 36
    parquet_path = dataset_dir / "ep0.parquet"
    q_base = [0.2, -0.5, 0.3, -2.1, -0.4, 1.4, 0.7]
    action_rows = [
        [q + 0.01 * i for q in q_base] + [float(i >= 3)] for i in range(frames)
    ]
    state_rows = [
        [q + 0.01 * i for q in q_base] + [0.08 * (1.0 - float(i >= 3))]
        for i in range(frames)
    ]
    mask_rows = [[True] * 8 for _ in range(frames)]
    table = pa.table(
        {
            "action": pa.array(action_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state": pa.array(state_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state_mask": pa.array(mask_rows, type=pa.list_(pa.bool_(), 8)),
        }
    )
    pq.write_table(table, parquet_path)
    (dataset_dir / "normalization.json").write_text(
        json.dumps(_sample_normalization_json()), encoding="utf-8"
    )
    train_row = {
        "catalog_id": "d18:ep_0000",
        "schema_id": "molmobot",
        "data_file": str(parquet_path),
        "row_offset": 0,
        "frames": frames,
        "core_range": [0, frames],
        "anchor_indices": list(range(frames)),
        "fps": 15.0,
    }
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(train_row) + "\n", encoding="utf-8"
    )

    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    cam_p = _look_at_cam2base_cv(np.array([1.15, 0.0, 0.65]), target)
    cam_a = _look_at_cam2base_cv(np.array([0.45, 0.70, 0.65]), target)
    intr_p = [900.0, 900.0, 640.0, 360.0]
    intr_a = [850.0, 850.0, 640.0, 360.0]
    intr_w = [910.0, 909.0, 642.0, 377.0]
    wrist_pos_local = [-0.011, -0.098, 0.118]
    wrist_quat_wxyz = [-0.0406, 0.0095, 0.9693, -0.2423]
    calib_size = [1280, 720]

    for view in ("primary", "aux", "wrist"):
        geo_f = torch.zeros(frames, 4, h, w, dtype=torch.float32)
        geo_f[:, 2] = 1.0
        (cache_dir / f"shard_000_{view}.i8").write_bytes(
            quantize_geo_i8(geo_f).numpy().tobytes()
        )
    ep_idx = {
        "shard_id": 0,
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "episode_id": "ep_0000",
        "data_file": str(parquet_path),
        "frames": frames,
        "shard_frame_offset": 0,
        "bbox_primary_xyxy": [0.2, 0.2, 0.6, 0.6],
        "bbox_aux_xyxy": [0.3, 0.3, 0.7, 0.7],
        "valid_bbox": True,
    }
    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(ep_idx) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": 2,
        "geo_hw": [h, w],
        "channels": {
            "primary": ["nx", "ny", "nz", "rel_depth"],
            "aux": ["nx", "ny", "nz", "rel_depth"],
            "wrist": ["nx", "ny", "nz", "rel_depth"],
        },
        "shards": [{"shard_id": 0, "total_frames": frames}],
        "complete": True,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Missing wrist camera keys in episode_cameras.jsonl -> KeyError.
    cam_file = cache_dir / "episode_cameras.jsonl"
    cam_row_no_wrist = {
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "primary_cam2base_cv": cam_p.tolist(),
        "aux_cam2base_cv": cam_a.tolist(),
        "primary_intrinsics": intr_p,
        "aux_intrinsics": intr_a,
        "calib_size": calib_size,
    }
    cam_file.write_text(json.dumps(cam_row_no_wrist) + "\n", encoding="utf-8")
    with pytest.raises(KeyError, match="wrist_cam_pos_local"):
        GeoCacheDataset(cache_dir, dataset_dir, use_rgb=False, use_ee_plucker=True)

    # Full v4 episode_cameras.jsonl -> 12ch ext_geo, 10ch wri_geo, 7D ee_rot6d_grip.
    cam_row_v4 = {
        **cam_row_no_wrist,
        "wrist_cam_pos_local": wrist_pos_local,
        "wrist_cam_quat_local_wxyz": wrist_quat_wxyz,
        "wrist_intrinsics": intr_w,
    }
    cam_file.write_text(json.dumps(cam_row_v4) + "\n", encoding="utf-8")

    ds_clean = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        state_representation="ee_rot6d_grip",
        ee_rot_noise_std=0.0,
        state_qpos_dropout_prob=1.0,  # Must NOT drop ee_rot6d_grip!
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    sample = ds_clean[1]
    assert sample["ext_geo"].shape == (12, h, w)
    assert sample["wri_geo"].shape == (10, h, w)
    assert sample["state"].shape == (7,)
    assert sample["state_mask"].shape == (7,)
    assert bool(sample["state_mask"].all())

    q1 = np.asarray(state_rows[1][:7], dtype=np.float64)
    l7_p, l7_r, ee_p, ee_r = fr3_link7_and_ee_fk(q1)
    assert np.allclose(
        sample["state"][:6].numpy(), rotation_to_6d(ee_r).astype(np.float32), atol=1e-5
    )
    exp_ray_p, exp_dperp_p = compute_ee_plucker_rays(
        cam_p, intr_p, tuple(calib_size), (h, w), ee_p
    )
    assert torch.allclose(sample["ext_geo"][6:9], exp_ray_p, atol=1e-5)
    assert torch.allclose(sample["ext_geo"][9:12], exp_dperp_p, atol=1e-5)

    wri_cam2base = compose_wrist_cam2base_cv(
        l7_p, l7_r, wrist_pos_local, wrist_quat_wxyz
    )
    exp_ray_w, exp_dperp_w = compute_ee_plucker_rays(
        wri_cam2base, intr_w, tuple(calib_size), (h, w), ee_p
    )
    assert torch.allclose(sample["wri_geo"][4:7], exp_ray_w, atol=1e-5)
    assert torch.allclose(sample["wri_geo"][7:10], exp_dperp_w, atol=1e-5)

    # SO(3) rotation noise preserves orthonormal columns in rot6d.
    ds_noisy = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        state_representation="ee_rot6d_grip",
        ee_rot_noise_std=0.05,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    s_noisy = ds_noisy[1]["state"].numpy()
    c1, c2 = s_noisy[:3], s_noisy[3:6]
    assert np.linalg.norm(c1) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(c2) == pytest.approx(1.0, abs=1e-5)
    assert abs(float(np.dot(c1, c2))) < 1e-5
    assert not np.allclose(s_noisy[:6], sample["state"][:6].numpy())


def _rot_z_mat(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_ee_local_plucker_exact_se2_yaw_and_translation_invariance():
    # Construct arbitrary external + wrist cameras and EE pose.
    q_single = np.array([0.35, -0.45, 0.25, -2.05, -0.35, 1.45, 0.65], dtype=np.float64)
    l7_p, l7_r, ee_p, ee_r = fr3_link7_and_ee_fk(q_single)
    wrist_pos_local = np.array([-0.0111594, -0.0986077, 0.118217], dtype=np.float64)
    wrist_quat_wxyz = np.array(
        [-0.0406168, 0.00948838, 0.969315, -0.242259], dtype=np.float64
    )
    cam_wri = compose_wrist_cam2base_cv(l7_p, l7_r, wrist_pos_local, wrist_quat_wxyz)
    cam_ext = _look_at_cam2base_cv(
        np.array([1.15, 0.22, 0.68], dtype=np.float64),
        np.array([0.46, -0.04, 0.08], dtype=np.float64),
        roll_deg=14.0,
    )
    calib_size = (1280, 720)
    intr_ext = (908.0, 907.0, 643.0, 364.0)
    intr_wri = (909.875, 908.881, 642.1258, 377.137)
    h, w = 24, 32

    torch.manual_seed(41)
    n_ext_cam = torch.nn.functional.normalize(torch.randn(3, h, w), dim=0)
    n_wri_cam = torch.nn.functional.normalize(torch.randn(3, h, w), dim=0)
    rel_d_ext = torch.linspace(-1.5, 1.5, h).view(1, h, 1).expand(1, h, w).clone()
    rel_d_wri = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, h, w).clone()
    bbox = [0.22, 0.25, 0.62, 0.70]
    grip_norm = 0.42
    zeros_origin = np.zeros(3, dtype=np.float64)

    cfg = GeoDitConfig(
        geo_hw=(h, w),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        use_qk_norm=True,
        state_representation="ee_grav_grip",
        use_conv_stem=True,
        use_time_view_bias=True,
    )
    assert cfg.state_dim == 4
    model = GeoDitPolicy(cfg, load_pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.05, 0.05)
    model.eval()
    noise = torch.randn(1, 8, 10)
    state_mask = torch.ones(1, 4, dtype=torch.bool)

    ext_ref = transform_ext_geo_to_ee_plucker(
        n_ext_cam,
        rel_d_ext,
        bbox,
        cam2base_cv=compose_cam2ee_cv(cam_ext, ee_p, ee_r),
        intrinsics=intr_ext,
        calib_size=calib_size,
        ee_pos_base=zeros_origin,
        augment=False,
    )
    wri_ref = transform_wri_geo_to_ee_plucker(
        n_wri_cam,
        rel_d_wri,
        cam2base_cv=compose_cam2ee_cv(cam_wri, ee_p, ee_r),
        intrinsics=intr_wri,
        calib_size=calib_size,
        ee_pos_base=zeros_origin,
    )
    state_ref = build_ee_grav_grip_state(ee_r, grip_norm)
    assert ext_ref.shape == (12, h, w)
    assert wri_ref.shape == (10, h, w)
    assert state_ref.shape == (4,) and state_ref.dtype == np.float32
    assert np.linalg.norm(state_ref[:3]) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(state_ref[:3], ee_r.T @ np.array([0.0, 0.0, -1.0]), atol=1e-6)
    assert state_ref[3] == pytest.approx(grip_norm)

    act_ref = model.sample_actions(
        ext_ref.unsqueeze(0),
        wri_ref.unsqueeze(0),
        torch.from_numpy(state_ref).unsqueeze(0),
        state_mask,
        num_steps=4,
        noise=noise,
    )
    assert float(act_ref.abs().max()) > 1e-4

    shift = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    for yaw_deg in (-90.0, 137.0, 180.0):
        r_z = _rot_z_mat(yaw_deg)
        t_se2 = np.eye(4, dtype=np.float64)
        t_se2[:3, :3] = r_z
        t_se2[:3, 3] = shift

        cam_ext_rot = t_se2 @ cam_ext
        cam_wri_rot = t_se2 @ cam_wri
        ee_p_rot = r_z @ ee_p + shift
        ee_r_rot = r_z @ ee_r

        ext_rot = transform_ext_geo_to_ee_plucker(
            n_ext_cam,
            rel_d_ext,
            bbox,
            cam2base_cv=compose_cam2ee_cv(cam_ext_rot, ee_p_rot, ee_r_rot),
            intrinsics=intr_ext,
            calib_size=calib_size,
            ee_pos_base=zeros_origin,
            augment=False,
        )
        wri_rot = transform_wri_geo_to_ee_plucker(
            n_wri_cam,
            rel_d_wri,
            cam2base_cv=compose_cam2ee_cv(cam_wri_rot, ee_p_rot, ee_r_rot),
            intrinsics=intr_wri,
            calib_size=calib_size,
            ee_pos_base=zeros_origin,
        )
        state_rot = build_ee_grav_grip_state(ee_r_rot, grip_norm)
        act_rot = model.sample_actions(
            ext_rot.unsqueeze(0),
            wri_rot.unsqueeze(0),
            torch.from_numpy(state_rot).unsqueeze(0),
            state_mask,
            num_steps=4,
            noise=noise,
        )

        assert torch.allclose(ext_rot, ext_ref, atol=1e-5), f"yaw={yaw_deg}"
        assert torch.allclose(wri_rot, wri_ref, atol=1e-5), f"yaw={yaw_deg}"
        assert np.allclose(state_rot, state_ref, atol=1e-5), f"yaw={yaw_deg}"
        assert torch.allclose(act_rot, act_ref, atol=1e-5), f"yaw={yaw_deg}"

    # Input validation for compose_cam2ee_cv and build_ee_grav_grip_state.
    with pytest.raises(ValueError, match="cam2base_cv"):
        compose_cam2ee_cv(np.eye(3), ee_p, ee_r)
    with pytest.raises(ValueError, match="ee_pos_base"):
        compose_cam2ee_cv(cam_ext, np.zeros(4), ee_r)
    with pytest.raises(ValueError, match="ee_rot_base"):
        compose_cam2ee_cv(cam_ext, ee_p, np.eye(4))
    with pytest.raises(ValueError, match="ee_rot_base"):
        build_ee_grav_grip_state(np.eye(2), 0.5)
    with pytest.raises(ValueError, match="gripper_norm"):
        build_ee_grav_grip_state(ee_r, float("nan"))


def test_apply_ext_bg_geometry_dropout():
    h, w = 24, 32
    ext = torch.arange(1, 1 + 12 * h * w, dtype=torch.float32).reshape(12, h, w)
    # Set target_mask (ch 5) to 1.0 on target patch and 0.0 on background.
    ext[5] = 0.0
    ext[5, 8:16, 10:22] = 0.9
    orig = ext.clone()
    fg = orig[5] >= 0.02
    bg = ~fg

    # Both probs 0 -> unchanged and no mutation.
    noop = apply_ext_bg_geometry_dropout(
        ext, normal_drop_prob=0.0, bg_drop_prob=0.0, rng=np.random.default_rng(0)
    )
    assert torch.equal(noop, orig)

    # Background drop only: preserves target interior 0:5, target_mask 5, and ray+d_perp 6:12.
    bg_only = apply_ext_bg_geometry_dropout(
        ext, normal_drop_prob=0.0, bg_drop_prob=1.0, rng=np.random.default_rng(1)
    )
    assert torch.equal(ext, orig)
    assert torch.equal(bg_only[0:5, fg], orig[0:5, fg])
    assert torch.all(bg_only[0:5, bg] == 0.0)
    assert torch.equal(bg_only[5], orig[5])
    assert torch.equal(bg_only[6:12], orig[6:12])

    # Normal drop only: zeroes 0:3 everywhere, leaves 3:12 untouched.
    norm_only = apply_ext_bg_geometry_dropout(
        ext, normal_drop_prob=1.0, bg_drop_prob=0.0, rng=np.random.default_rng(2)
    )
    assert torch.all(norm_only[0:3] == 0.0)
    assert torch.equal(norm_only[3:12], orig[3:12])

    # Both active: 0:3 zero everywhere, 3:5 preserved on target and zero on bg, 5:12 untouched.
    both = apply_ext_bg_geometry_dropout(
        ext, normal_drop_prob=1.0, bg_drop_prob=1.0, rng=np.random.default_rng(3)
    )
    assert torch.all(both[0:3] == 0.0)
    assert torch.equal(both[3:5, fg], orig[3:5, fg])
    assert torch.all(both[3:5, bg] == 0.0)
    assert torch.equal(both[5:12], orig[5:12])

    # Box dropped (all-zero target_mask): zeroes 0:5 cleanly, preserves 5:12.
    no_box = orig.clone()
    no_box[4:6] = 0.0
    no_box_bg = apply_ext_bg_geometry_dropout(
        no_box, normal_drop_prob=0.0, bg_drop_prob=1.0, rng=np.random.default_rng(4)
    )
    assert torch.all(no_box_bg[0:5] == 0.0)
    assert torch.equal(no_box_bg[5:12], no_box[5:12])

    # Validation errors.
    with pytest.raises(ValueError, match="C >= 6"):
        apply_ext_bg_geometry_dropout(torch.zeros(5, 4, 4), bg_drop_prob=1.0)
    with pytest.raises(ValueError, match="normal_drop_prob"):
        apply_ext_bg_geometry_dropout(ext, normal_drop_prob=1.5)
    with pytest.raises(ValueError, match="bg_drop_prob"):
        apply_ext_bg_geometry_dropout(ext, bg_drop_prob=-0.1)


def test_geo_dit_v41_ee_local_dataset_backward_compat_and_compile(tmp_path: Path):
    # Config validation & v4 backward compatibility.
    with pytest.raises(ValueError, match="plucker_frame"):
        GeoDitConfig(plucker_frame="world", use_ee_plucker=True, use_rgb=False)
    with pytest.raises(ValueError, match="use_ee_plucker=True"):
        GeoDitConfig(plucker_frame="ee_local", use_ee_plucker=False, use_rgb=False)

    v4_dict = GeoDitConfig(
        use_rgb=False,
        use_ee_plucker=True,
        use_qk_norm=True,
        state_representation="ee_rot6d_grip",
    ).to_dict()
    v4_dict.pop("plucker_frame")
    v4_restored = GeoDitConfig.from_dict(v4_dict)
    assert v4_restored.plucker_frame == "base"
    assert v4_restored.state_representation == "ee_rot6d_grip"
    assert v4_restored.state_dim == 7

    # CLI parser defaults & v4.1 flags.
    args_def = parse_args(
        ["--cache-dir", "/tmp/c", "--dataset-dir", "/tmp/d", "--output-dir", "/tmp/o"]
    )
    assert args_def.plucker_frame == "base"
    assert args_def.ext_normal_drop_prob == pytest.approx(0.0)
    assert args_def.ext_bg_drop_prob == pytest.approx(0.0)

    args_v41 = parse_args(
        [
            "--cache-dir",
            "/tmp/c",
            "--dataset-dir",
            "/tmp/d",
            "--output-dir",
            "/tmp/o",
            "--use-ee-plucker",
            "--plucker-frame",
            "ee_local",
            "--state-representation",
            "ee_grav_grip",
            "--ext-normal-drop-prob",
            "0.25",
            "--ext-bg-drop-prob",
            "0.35",
        ]
    )
    assert args_v41.plucker_frame == "ee_local"
    assert args_v41.state_representation == "ee_grav_grip"
    assert args_v41.ext_normal_drop_prob == pytest.approx(0.25)
    assert args_v41.ext_bg_drop_prob == pytest.approx(0.35)

    # Full v4.1 model + checkpoint roundtrip + CUDA bf16 fullgraph compile.
    torch.manual_seed(43)
    cfg = GeoDitConfig(
        geo_hw=(32, 48),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        use_qk_norm=True,
        state_representation="ee_grav_grip",
        use_conv_stem=True,
        use_time_view_bias=True,
        num_t_samples=4,
        loss_balance="subspace",
        time_sampling="uniform_stratified",
    )
    assert cfg.state_dim == 4
    assert cfg.ext_channels == 12
    assert cfg.wri_channels == 10
    model = GeoDitPolicy(cfg, load_pretrained=False)

    b, h, w = 2, 32, 48
    ext_geo = torch.randn(b, 12, h, w)
    wri_geo = torch.randn(b, 10, h, w)
    state = torch.randn(b, 4)
    state_mask = torch.ones(b, 4, dtype=torch.bool)
    actions = torch.randn(b, 8, 10)
    action_mask = torch.ones(b, 8, 10, dtype=torch.bool)

    loss, metrics = model(ext_geo, wri_geo, state, state_mask, actions, action_mask)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    loss.backward()

    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path / "ckpt", 410, model, cfg, assets)
    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    assert reloaded.config.plucker_frame == "ee_local"
    assert reloaded.config.state_representation == "ee_grav_grip"
    assert reloaded.config.state_dim == 4

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        m_cuda = GeoDitPolicy(cfg, load_pretrained=False).to(dev)
        m_compiled = torch.compile(m_cuda, fullgraph=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_c, _ = m_compiled(
                ext_geo.to(dev),
                wri_geo.to(dev),
                state.to(dev),
                state_mask.to(dev),
                actions.to(dev),
                action_mask.to(dev),
            )
        loss_c.backward()
        assert torch.isfinite(loss_c)

    # GeoCacheDataset v4.1 (plucker_frame="ee_local", state="ee_grav_grip", dropout probs).
    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    dataset_dir.mkdir()
    cache_dir.mkdir()
    frames = 6
    dh, dw = 24, 36
    parquet_path = dataset_dir / "ep0.parquet"
    q_base = [0.2, -0.5, 0.3, -2.1, -0.4, 1.4, 0.7]
    action_rows = [
        [q + 0.01 * i for q in q_base] + [float(i >= 3)] for i in range(frames)
    ]
    state_rows = [
        [q + 0.01 * i for q in q_base] + [0.08 * (1.0 - float(i >= 3))]
        for i in range(frames)
    ]
    mask_rows = [[True] * 8 for _ in range(frames)]
    table = pa.table(
        {
            "action": pa.array(action_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state": pa.array(state_rows, type=pa.list_(pa.float32(), 8)),
            "observation.state_mask": pa.array(mask_rows, type=pa.list_(pa.bool_(), 8)),
        }
    )
    pq.write_table(table, parquet_path)
    (dataset_dir / "normalization.json").write_text(
        json.dumps(_sample_normalization_json()), encoding="utf-8"
    )
    train_row = {
        "catalog_id": "d18:ep_0000",
        "schema_id": "molmobot",
        "data_file": str(parquet_path),
        "row_offset": 0,
        "frames": frames,
        "core_range": [0, frames],
        "anchor_indices": list(range(frames)),
        "fps": 15.0,
    }
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(train_row) + "\n", encoding="utf-8"
    )

    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    cam_p = _look_at_cam2base_cv(np.array([1.15, 0.0, 0.65]), target)
    cam_a = _look_at_cam2base_cv(np.array([0.45, 0.70, 0.65]), target)
    intr_p = [900.0, 900.0, 640.0, 360.0]
    intr_a = [850.0, 850.0, 640.0, 360.0]
    intr_w = [910.0, 909.0, 642.0, 377.0]
    wrist_pos_local = [-0.011, -0.098, 0.118]
    wrist_quat_wxyz = [-0.0406, 0.0095, 0.9693, -0.2423]
    calib_size = [1280, 720]

    for view in ("primary", "aux", "wrist"):
        geo_f = torch.zeros(frames, 4, dh, dw, dtype=torch.float32)
        geo_f[:, 2] = 1.0
        geo_f[:, 3] = 0.5
        (cache_dir / f"shard_000_{view}.i8").write_bytes(
            quantize_geo_i8(geo_f).numpy().tobytes()
        )
    ep_idx = {
        "shard_id": 0,
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "episode_id": "ep_0000",
        "data_file": str(parquet_path),
        "frames": frames,
        "shard_frame_offset": 0,
        "bbox_primary_xyxy": [0.3, 0.3, 0.6, 0.6],
        "bbox_aux_xyxy": [0.3, 0.3, 0.7, 0.7],
        "valid_bbox": True,
    }
    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(ep_idx) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": 2,
        "geo_hw": [dh, dw],
        "channels": {
            "primary": ["nx", "ny", "nz", "rel_depth"],
            "aux": ["nx", "ny", "nz", "rel_depth"],
            "wrist": ["nx", "ny", "nz", "rel_depth"],
        },
        "shards": [{"shard_id": 0, "total_frames": frames}],
        "complete": True,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cam_row = {
        "ep_idx": 0,
        "catalog_id": "d18:ep_0000",
        "primary_cam2base_cv": cam_p.tolist(),
        "aux_cam2base_cv": cam_a.tolist(),
        "primary_intrinsics": intr_p,
        "aux_intrinsics": intr_a,
        "calib_size": calib_size,
        "wrist_cam_pos_local": wrist_pos_local,
        "wrist_cam_quat_local_wxyz": wrist_quat_wxyz,
        "wrist_intrinsics": intr_w,
    }
    (cache_dir / "episode_cameras.jsonl").write_text(
        json.dumps(cam_row) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="use_ee_plucker=True"):
        GeoCacheDataset(
            cache_dir,
            dataset_dir,
            use_rgb=False,
            use_ee_plucker=False,
            plucker_frame="ee_local",
        )

    ds_v41 = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        state_representation="ee_grav_grip",
        ee_rot_noise_std=0.0,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    s_clean = ds_v41[1]
    assert s_clean["ext_geo"].shape == (12, dh, dw)
    assert s_clean["wri_geo"].shape == (10, dh, dw)
    assert s_clean["state"].shape == (4,)
    assert s_clean["state_mask"].tolist() == [True, True, True, True]

    q1 = np.asarray(state_rows[1][:7], dtype=np.float64)
    l7_p, l7_r, ee_p, ee_r = fr3_link7_and_ee_fk(q1)
    zeros_origin = np.zeros(3, dtype=np.float64)
    cam_p_ee = compose_cam2ee_cv(cam_p, ee_p, ee_r)
    exp_ray_p, exp_dperp_p = compute_ee_plucker_rays(
        cam_p_ee, intr_p, tuple(calib_size), (dh, dw), zeros_origin
    )
    assert torch.allclose(s_clean["ext_geo"][6:9], exp_ray_p, atol=1e-5)
    assert torch.allclose(s_clean["ext_geo"][9:12], exp_dperp_p, atol=1e-5)

    wri_cam2ee = compose_cam2ee_cv(
        compose_wrist_cam2base_cv(l7_p, l7_r, wrist_pos_local, wrist_quat_wxyz),
        ee_p,
        ee_r,
    )
    exp_ray_w, exp_dperp_w = compute_ee_plucker_rays(
        wri_cam2ee, intr_w, tuple(calib_size), (dh, dw), zeros_origin
    )
    assert torch.allclose(s_clean["wri_geo"][4:7], exp_ray_w, atol=1e-5)
    assert torch.allclose(s_clean["wri_geo"][7:10], exp_dperp_w, atol=1e-5)

    exp_g_ee = (-ee_r[2, :]).astype(np.float32)
    assert np.allclose(s_clean["state"][:3].numpy(), exp_g_ee, atol=1e-5)

    # SO(3) jitter preserves unit gravity vector while perturbing it.
    ds_jitter = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        state_representation="ee_grav_grip",
        ee_rot_noise_std=0.05,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    g_jit = ds_jitter[1]["state"][:3].numpy()
    assert np.linalg.norm(g_jit) == pytest.approx(1.0, abs=1e-5)
    assert not np.allclose(g_jit, exp_g_ee)

    # External normal + background dropout integrated in GeoCacheDataset.
    ds_drop = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        state_representation="ee_grav_grip",
        ee_rot_noise_std=0.0,
        ext_normal_drop_prob=1.0,
        ext_bg_drop_prob=1.0,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    s_drop = ds_drop[1]
    fg = s_clean["ext_geo"][5] >= 0.02
    bg = ~fg
    assert bool(fg.any()) and bool(bg.any())
    assert torch.all(s_drop["ext_geo"][0:3] == 0.0)
    assert torch.all(s_drop["ext_geo"][3:5, bg] == 0.0)
    assert torch.allclose(s_drop["ext_geo"][3:5, fg], s_clean["ext_geo"][3:5, fg])
    assert torch.allclose(s_drop["ext_geo"][5:12], s_clean["ext_geo"][5:12])


def test_geo_dit_v42_ext_modes_config_and_backward_compat():
    # Auto-resolution of ext_channels by ext_mode.
    cfg_moge = GeoDitConfig(use_rgb=False, use_ee_plucker=True, ext_mode="plucker_moge")
    cfg_only = GeoDitConfig(use_rgb=False, use_ee_plucker=True, ext_mode="plucker_only")
    cfg_rgb = GeoDitConfig(use_rgb=False, use_ee_plucker=True, ext_mode="plucker_rgb")
    assert cfg_moge.ext_channels == 12 and cfg_moge.wri_channels == 10
    assert cfg_only.ext_channels == 8 and cfg_only.wri_channels == 10
    assert cfg_rgb.ext_channels == 11 and cfg_rgb.wri_channels == 10

    # Validation errors on invalid ext_mode, missing use_ee_plucker, or channel mismatch.
    with pytest.raises(ValueError, match="ext_mode"):
        GeoDitConfig(use_rgb=False, use_ee_plucker=True, ext_mode="rgb_only")
    with pytest.raises(ValueError, match="use_ee_plucker=True"):
        GeoDitConfig(use_rgb=False, use_ee_plucker=False, ext_mode="plucker_only")
    with pytest.raises(ValueError, match="use_ee_plucker=True"):
        GeoDitConfig(use_rgb=False, use_ee_plucker=False, ext_mode="plucker_rgb")
    with pytest.raises(ValueError, match="ext_channels=8"):
        GeoDitConfig(
            use_rgb=False,
            use_ee_plucker=True,
            ext_mode="plucker_only",
            ext_channels=12,
        )
    with pytest.raises(ValueError, match="ext_channels=11"):
        GeoDitConfig(
            use_rgb=False,
            use_ee_plucker=True,
            ext_mode="plucker_rgb",
            ext_channels=8,
        )
    with pytest.raises(ValueError, match="wri_channels=10"):
        GeoDitConfig(
            use_rgb=False,
            use_ee_plucker=True,
            ext_mode="plucker_only",
            wri_channels=5,
        )

    # Backward compatibility: v4.1 config.json without ext_mode restores as plucker_moge (12ch).
    v41_dict = GeoDitConfig(
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        state_representation="ee_grav_grip",
    ).to_dict()
    v41_dict.pop("ext_mode")
    restored = GeoDitConfig.from_dict(v41_dict)
    assert restored.ext_mode == "plucker_moge"
    assert restored.ext_channels == 12
    assert restored.wri_channels == 10

    # CLI flags.
    base_argv = [
        "--cache-dir",
        "/tmp/c",
        "--dataset-dir",
        "/tmp/d",
        "--output-dir",
        "/tmp/o",
    ]
    assert parse_args(base_argv).ext_mode == "plucker_moge"
    assert (
        parse_args([*base_argv, "--ext-mode", "plucker_only"]).ext_mode
        == "plucker_only"
    )
    assert (
        parse_args([*base_argv, "--ext-mode", "plucker_rgb"]).ext_mode == "plucker_rgb"
    )


def test_geo_dit_v42_plucker_only_se2_equivariance_and_loss(tmp_path: Path):
    q_single = np.array([0.35, -0.45, 0.25, -2.05, -0.35, 1.45, 0.65], dtype=np.float64)
    l7_p, l7_r, ee_p, ee_r = fr3_link7_and_ee_fk(q_single)
    wrist_pos_local = np.array([-0.0111594, -0.0986077, 0.118217], dtype=np.float64)
    wrist_quat_wxyz = np.array(
        [-0.0406168, 0.00948838, 0.969315, -0.242259], dtype=np.float64
    )
    cam_wri = compose_wrist_cam2base_cv(l7_p, l7_r, wrist_pos_local, wrist_quat_wxyz)
    cam_ext = _look_at_cam2base_cv(
        np.array([1.15, 0.22, 0.68], dtype=np.float64),
        np.array([0.46, -0.04, 0.08], dtype=np.float64),
        roll_deg=14.0,
    )
    calib_size = (1280, 720)
    intr_ext = (908.0, 907.0, 643.0, 364.0)
    intr_wri = (909.875, 908.881, 642.1258, 377.137)
    h, w = 24, 32
    bbox = [0.22, 0.25, 0.62, 0.70]
    grip_norm = 0.42
    zeros_origin = np.zeros(3, dtype=np.float64)

    # Verify render_target_mask_channels contract.
    mask_2ch = render_target_mask_channels(bbox, (h, w), augment=False)
    assert mask_2ch.shape == (2, h, w)
    ref_ext6 = build_ext_target_channels(
        torch.zeros(3, h, w), torch.zeros(1, h, w), bbox, augment=False
    )
    assert torch.allclose(mask_2ch[0], ref_ext6[5], atol=1e-6)
    assert float(mask_2ch[1].max()) == pytest.approx(1.0, abs=0.05)
    assert torch.all(render_target_mask_channels(None, (h, w)) == 0.0)
    assert torch.all(
        render_target_mask_channels(
            bbox, (h, w), drop_prob=1.0, rng=np.random.default_rng(0)
        )
        == 0.0
    )

    torch.manual_seed(42)
    n_wri_cam = torch.nn.functional.normalize(torch.randn(3, h, w), dim=0)
    rel_d_wri = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, h, w).clone()

    cfg = GeoDitConfig(
        geo_hw=(h, w),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        ext_mode="plucker_only",
        use_qk_norm=True,
        state_representation="ee_grav_grip",
        use_conv_stem=True,
        use_time_view_bias=True,
    )
    assert cfg.ext_channels == 8 and cfg.wri_channels == 10 and cfg.state_dim == 4
    model = GeoDitPolicy(cfg, load_pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.05, 0.05)

    ext_ref = build_ext_plucker_channels(
        bbox,
        (h, w),
        cam2base_cv=compose_cam2ee_cv(cam_ext, ee_p, ee_r),
        intrinsics=intr_ext,
        calib_size=calib_size,
        ee_pos_base=zeros_origin,
        augment=False,
    )
    wri_ref = transform_wri_geo_to_ee_plucker(
        n_wri_cam,
        rel_d_wri,
        cam2base_cv=compose_cam2ee_cv(cam_wri, ee_p, ee_r),
        intrinsics=intr_wri,
        calib_size=calib_size,
        ee_pos_base=zeros_origin,
    )
    state_ref = build_ee_grav_grip_state(ee_r, grip_norm)
    assert ext_ref.shape == (8, h, w)
    assert torch.allclose(ext_ref[6:8], mask_2ch, atol=1e-6)

    # Train loss + backward + checkpoint roundtrip.
    state_t = torch.from_numpy(state_ref).unsqueeze(0)
    state_mask = torch.ones(1, 4, dtype=torch.bool)
    actions = torch.randn(1, 8, 10)
    action_mask = torch.ones(1, 8, 10, dtype=torch.bool)
    loss, metrics = model(
        ext_ref.unsqueeze(0),
        wri_ref.unsqueeze(0),
        state_t,
        state_mask,
        actions,
        action_mask,
    )
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    loss.backward()

    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(tmp_path / "ckpt_only", 420, model, cfg, assets)
    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu").eval()
    assert reloaded.config.ext_mode == "plucker_only"
    assert reloaded.config.ext_channels == 8

    # Exact 360 deg SE(2) yaw + 3D translation equivariance (< 1e-5).
    noise = torch.randn(1, 8, 10)
    act_ref = reloaded.sample_actions(
        ext_ref.unsqueeze(0),
        wri_ref.unsqueeze(0),
        state_t,
        state_mask,
        num_steps=4,
        noise=noise,
    )
    assert float(act_ref.abs().max()) > 1e-4

    shift = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    for yaw_deg in (-90.0, 137.0, 180.0):
        r_z = _rot_z_mat(yaw_deg)
        t_se2 = np.eye(4, dtype=np.float64)
        t_se2[:3, :3] = r_z
        t_se2[:3, 3] = shift

        ext_rot = build_ext_plucker_channels(
            bbox,
            (h, w),
            cam2base_cv=compose_cam2ee_cv(
                t_se2 @ cam_ext, r_z @ ee_p + shift, r_z @ ee_r
            ),
            intrinsics=intr_ext,
            calib_size=calib_size,
            ee_pos_base=zeros_origin,
            augment=False,
        )
        wri_rot = transform_wri_geo_to_ee_plucker(
            n_wri_cam,
            rel_d_wri,
            cam2base_cv=compose_cam2ee_cv(
                t_se2 @ cam_wri, r_z @ ee_p + shift, r_z @ ee_r
            ),
            intrinsics=intr_wri,
            calib_size=calib_size,
            ee_pos_base=zeros_origin,
        )
        state_rot = build_ee_grav_grip_state(r_z @ ee_r, grip_norm)
        act_rot = reloaded.sample_actions(
            ext_rot.unsqueeze(0),
            wri_rot.unsqueeze(0),
            torch.from_numpy(state_rot).unsqueeze(0),
            state_mask,
            num_steps=4,
            noise=noise,
        )
        assert torch.allclose(ext_rot, ext_ref, atol=1e-5), f"yaw={yaw_deg}"
        assert torch.allclose(act_rot, act_ref, atol=1e-5), f"yaw={yaw_deg}"


def test_geo_dit_v42_plucker_rgb_model_dataset_and_parity(tmp_path: Path):
    # 11ch plucker_rgb model forward/loss/sample + checkpoint roundtrip.
    dh, dw = 24, 32
    cfg_rgb = GeoDitConfig(
        geo_hw=(dh, dw),
        patch_size=8,
        dim=128,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        ext_mode="plucker_rgb",
        use_qk_norm=True,
        state_representation="ee_grav_grip",
        use_conv_stem=True,
    )
    assert cfg_rgb.ext_channels == 11 and cfg_rgb.wri_channels == 10
    model = GeoDitPolicy(cfg_rgb, load_pretrained=False)
    ext11 = torch.randn(2, 11, dh, dw)
    wri10 = torch.randn(2, 10, dh, dw)
    state4 = torch.randn(2, 4)
    smask = torch.ones(2, 4, dtype=torch.bool)
    acts = torch.randn(2, 8, 10)
    amask = torch.ones(2, 8, 10, dtype=torch.bool)
    loss, metrics = model(ext11, wri10, state4, smask, acts, amask)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    pred = model.eval().sample_actions(ext11, wri10, state4, smask, num_steps=2)
    assert pred.shape == (2, 8, 10) and torch.isfinite(pred).all()

    assets = {
        "version": 1,
        "recipe": dict(RECIPE),
        "normalization": _sample_normalization_json(),
    }
    ckpt_dir = save_geo_dit_checkpoint(
        tmp_path / "ckpt_rgb", 421, model, cfg_rgb, assets
    )
    reloaded = GeoDitPolicy.from_checkpoint(ckpt_dir, device="cpu")
    assert reloaded.config.ext_mode == "plucker_rgb"
    assert reloaded.config.ext_channels == 11

    # RGB preprocessing parity: uint8 CHW vs HWC, native geo_hw vs resized rgb_hw.
    rng = np.random.default_rng(7)
    rgb_hwc_big = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    rgb_chw_big = np.transpose(rgb_hwc_big, (2, 0, 1))
    n_hwc = normalize_ext_rgb_to_geo(rgb_hwc_big, (dh, dw))
    n_chw = normalize_ext_rgb_to_geo(rgb_chw_big, (dh, dw))
    assert n_hwc.shape == (3, dh, dw) and n_hwc.dtype == torch.float32
    assert float(n_hwc.min()) >= -1.0 and float(n_hwc.max()) <= 1.0
    assert torch.allclose(n_hwc, n_chw, atol=1e-6)

    rgb_native = rng.integers(0, 256, size=(3, dh, dw), dtype=np.uint8)
    n_native = normalize_ext_rgb_to_geo(rgb_native, (dh, dw))
    expected_native = torch.from_numpy(rgb_native.astype(np.float32) / 127.5 - 1.0)
    assert torch.allclose(n_native, expected_native, atol=1e-6)

    # GeoCacheDataset tests for plucker_only (no ext .i8 on disk!) and plucker_rgb.
    dataset_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"
    dataset_dir.mkdir()
    cache_dir.mkdir()
    frames = 4
    parquet_path = dataset_dir / "ep0.parquet"
    q_base = [0.2, -0.5, 0.3, -2.1, -0.4, 1.4, 0.7]
    action_rows = [[q + 0.01 * i for q in q_base] + [0.0] for i in range(frames)]
    state_rows = [[q + 0.01 * i for q in q_base] + [0.08] for i in range(frames)]
    mask_rows = [[True] * 8 for _ in range(frames)]
    pq.write_table(
        pa.table(
            {
                "action": pa.array(action_rows, type=pa.list_(pa.float32(), 8)),
                "observation.state": pa.array(
                    state_rows, type=pa.list_(pa.float32(), 8)
                ),
                "observation.state_mask": pa.array(
                    mask_rows, type=pa.list_(pa.bool_(), 8)
                ),
            }
        ),
        parquet_path,
    )
    (dataset_dir / "normalization.json").write_text(
        json.dumps(_sample_normalization_json()), encoding="utf-8"
    )
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "catalog_id": "d18:ep_0000",
                "schema_id": "molmobot",
                "data_file": str(parquet_path),
                "row_offset": 0,
                "frames": frames,
                "core_range": [0, frames],
                "anchor_indices": list(range(frames)),
                "fps": 15.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Write ONLY wrist .i8 (omit primary.i8 and aux.i8 completely!) + primary/aux RGB .u8.
    wri_f = torch.zeros(frames, 4, dh, dw, dtype=torch.float32)
    wri_f[:, 2] = 1.0
    (cache_dir / "shard_000_wrist.i8").write_bytes(
        quantize_geo_i8(wri_f).numpy().tobytes()
    )
    rgb_hw = (
        36,
        48,
    )  # Intentionally different from geo_hw=(24, 32) to verify resize parity.
    primary_rgb_arr = rng.integers(0, 256, size=(frames, 3, *rgb_hw), dtype=np.uint8)
    aux_rgb_arr = rng.integers(0, 256, size=(frames, 3, *rgb_hw), dtype=np.uint8)
    (cache_dir / "shard_000_primary_rgb.u8").write_bytes(primary_rgb_arr.tobytes())
    (cache_dir / "shard_000_aux_rgb.u8").write_bytes(aux_rgb_arr.tobytes())

    target = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    cam_p = _look_at_cam2base_cv(np.array([1.15, 0.0, 0.65]), target)
    cam_a = _look_at_cam2base_cv(np.array([0.45, 0.70, 0.65]), target)
    intr_p = [900.0, 900.0, 640.0, 360.0]
    intr_a = [850.0, 850.0, 640.0, 360.0]
    intr_w = [910.0, 909.0, 642.0, 377.0]
    wrist_pos_local = [-0.011, -0.098, 0.118]
    wrist_quat_wxyz = [-0.0406, 0.0095, 0.9693, -0.2423]
    calib_size = [1280, 720]

    (cache_dir / "episode_index.jsonl").write_text(
        json.dumps(
            {
                "shard_id": 0,
                "ep_idx": 0,
                "catalog_id": "d18:ep_0000",
                "episode_id": "ep_0000",
                "data_file": str(parquet_path),
                "frames": frames,
                "shard_frame_offset": 0,
                "bbox_primary_xyxy": [0.3, 0.3, 0.6, 0.6],
                "bbox_aux_xyxy": [0.3, 0.3, 0.7, 0.7],
                "valid_bbox": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (cache_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 2,
                "geo_hw": [dh, dw],
                "rgb_hw": list(rgb_hw),
                "rgb_layout": "chw",
                "channels": {
                    "primary": ["nx", "ny", "nz", "rel_depth"],
                    "aux": ["nx", "ny", "nz", "rel_depth"],
                    "wrist": ["nx", "ny", "nz", "rel_depth"],
                },
                "shards": [{"shard_id": 0, "total_frames": frames}],
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "episode_cameras.jsonl").write_text(
        json.dumps(
            {
                "ep_idx": 0,
                "catalog_id": "d18:ep_0000",
                "primary_cam2base_cv": cam_p.tolist(),
                "aux_cam2base_cv": cam_a.tolist(),
                "primary_intrinsics": intr_p,
                "aux_intrinsics": intr_a,
                "calib_size": calib_size,
                "wrist_cam_pos_local": wrist_pos_local,
                "wrist_cam_quat_local_wxyz": wrist_quat_wxyz,
                "wrist_intrinsics": intr_w,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Validation: ext_normal_drop_prob / ext_bg_drop_prob forbidden for non-plucker_moge.
    with pytest.raises(ValueError, match="ext_mode='plucker_moge'"):
        GeoCacheDataset(
            cache_dir,
            dataset_dir,
            use_rgb=False,
            use_ee_plucker=True,
            plucker_frame="ee_local",
            ext_mode="plucker_only",
            ext_normal_drop_prob=0.1,
        )
    with pytest.raises(ValueError, match="ext_mode='plucker_moge'"):
        GeoCacheDataset(
            cache_dir,
            dataset_dir,
            use_rgb=False,
            use_ee_plucker=True,
            plucker_frame="ee_local",
            ext_mode="plucker_rgb",
            ext_bg_drop_prob=0.1,
        )

    # plucker_only works without primary.i8 / aux.i8 on disk.
    ds_only = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        ext_mode="plucker_only",
        state_representation="ee_grav_grip",
        ee_rot_noise_std=0.0,
        aux_view_prob=0.0,
        bbox_augment=False,
    )
    s_only = ds_only[1]
    assert s_only["ext_geo"].shape == (8, dh, dw)
    assert s_only["wri_geo"].shape == (10, dh, dw)

    # plucker_rgb works without primary.i8 / aux.i8, matches normalize_ext_rgb_to_geo exactly,
    # and does NOT apply photometric jitter even when rgb_augment=True.
    ds_rgb = GeoCacheDataset(
        cache_dir,
        dataset_dir,
        use_rgb=False,
        use_ee_plucker=True,
        plucker_frame="ee_local",
        ext_mode="plucker_rgb",
        state_representation="ee_grav_grip",
        ee_rot_noise_std=0.0,
        aux_view_prob=0.0,
        bbox_augment=False,
        rgb_augment=True,
    )
    s_rgb = ds_rgb[1]
    assert s_rgb["ext_geo"].shape == (11, dh, dw)
    assert torch.allclose(s_rgb["ext_geo"][3:], s_only["ext_geo"], atol=1e-6)
    exp_rgb_from_eval_hwc = normalize_ext_rgb_to_geo(
        np.transpose(primary_rgb_arr[1], (1, 2, 0)), (dh, dw)
    )
    assert torch.allclose(s_rgb["ext_geo"][:3], exp_rgb_from_eval_hwc, atol=1e-6)
