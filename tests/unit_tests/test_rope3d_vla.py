# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoPE3D-VLA (model, visual firewall, lifting, dataset, action parity)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from rlinf.data.datasets.openpi_official.action_space import (
    EE_LOCAL_REPRESENTATION,
    encode_actions,
)
from rlinf.models.embodiment.rope3d_vla import (
    SEG_DEST,
    SEG_TARGET,
    RoPE3DActionDiT,
    RoPE3DShardDataset,
    RoPE3DVlaConfig,
    TaskBalancedSampler,
    VisualFirewallFusion,
    build_shard_cache,
    compute_ee_local_action_chunk,
    compute_observer_axes_base,
    lift_multiview_depth_to_tokens,
    parse_entity_token_roles,
)


def _rz(deg: float) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return torch.tensor(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    )


def _make_obs(
    b: int = 2, n: int = 64, m: int = 8, ke: int = 1, text_dim: int = 64, seed: int = 0
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    angles = torch.rand((b, ke), generator=g) * math.tau
    r_ee = torch.stack(
        [torch.stack([_rz(float(a) * 180 / math.pi) for a in row]) for row in angles]
    )
    ext_c2b = torch.eye(4).unsqueeze(0).repeat(b, 1, 1)
    ext_c2b[:, :3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
    ).T
    obs_ax = compute_observer_axes_base(ext_c2b)
    n_s = torch.randn((b, n, 3), generator=g)
    n_s = n_s / n_s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return {
        "p_scene": torch.randn((b, n, 3), generator=g) * 0.3,
        "n_scene": n_s,
        "log_rho": torch.randn((b, n, 1), generator=g) * 0.5 - 4.0,
        "conf": torch.rand((b, n, 1), generator=g) * 0.5 + 0.5,
        "scene_valid": torch.ones((b, n), dtype=torch.bool),
        "s_rel": torch.randn((b, n, m), generator=g) * 2.0,
        "t_txt": torch.randn((b, m, text_dim), generator=g),
        "text_valid_mask": torch.ones((b, m), dtype=torch.bool),
        "p_ee": torch.randn((b, ke, 3), generator=g) * 0.2,
        "r_ee": r_ee,
        "grip": torch.rand((b, ke, 1), generator=g),
        "prev_delta": torch.randn((b, ke, 9), generator=g) * 0.05,
        "obs_axes": obs_ax,
    }


def _activate_zero_init(model: RoPE3DActionDiT) -> None:
    torch.manual_seed(7)
    for blk in model.blocks:
        nn.init.normal_(blk.ada[1].weight, std=0.05)
    nn.init.normal_(model.f_ada[1].weight, std=0.05)
    nn.init.normal_(model.head.weight, std=0.1)


def test_se2z_exact_invariance() -> None:
    """Joint translation (+1.5, -0.8, +0.15) m and yaw (0/90/180 deg) must satisfy max |dv| < 1e-5."""
    cfg = RoPE3DVlaConfig(dim=128, depth=3, heads=4, text_dim=64, action_horizon=8)
    model = RoPE3DActionDiT(cfg).eval()
    _activate_zero_init(model)
    obs = _make_obs(b=2, n=64, m=8, ke=1, text_dim=64, seed=11)
    x_t = torch.randn(2, 8, 10)
    t = torch.full((2,), 0.4)
    dp = torch.tensor([1.5, -0.8, 0.15], dtype=torch.float32)

    with torch.inference_mode():
        v0 = model(obs, x_t, t)
        assert float(v0.abs().max()) > 0.05
        for deg in (0.0, 90.0, 180.0):
            rz = _rz(deg)
            ax = obs["obs_axes"]
            ax_rot = torch.cat((ax[..., :3] @ rz.T, ax[..., 3:6] @ rz.T), dim=-1)
            obs2 = {
                **obs,
                "p_scene": obs["p_scene"] @ rz.T + dp,
                "n_scene": obs["n_scene"] @ rz.T,
                "p_ee": obs["p_ee"] @ rz.T + dp,
                "r_ee": torch.einsum("ij,bkjl->bkil", rz, obs["r_ee"]),
                "obs_axes": ax_rot,
            }
            dv = float((v0 - model(obs2, x_t, t)).abs().max())
            assert dv < 1e-5, f"SE(2)+Z invariance violated at yaw={deg}: max |dv|={dv}"


def test_observer_change_sensitivity_and_wrist_invariance() -> None:
    """Rotating ONLY observer axes 180 deg must change output; wrist roll must not alter observer axes."""
    cfg = RoPE3DVlaConfig(dim=128, depth=2, heads=4, text_dim=64, action_horizon=8)
    model = RoPE3DActionDiT(cfg).eval()
    _activate_zero_init(model)
    obs = _make_obs(b=2, n=32, m=6, ke=1, text_dim=64, seed=19)
    x_t, t = torch.randn(2, 8, 10), torch.full((2,), 0.5)

    ext_c2b = torch.eye(4)
    ext_c2b[:3, :3] = torch.tensor(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    ax_base = compute_observer_axes_base(ext_c2b)
    # Wrist twist does not touch ext_c2b, so observer axes remain identical.
    assert torch.allclose(ax_base, compute_observer_axes_base(ext_c2b), atol=1e-7)
    assert abs(float(ax_base[2])) < 1e-6 and abs(float(ax_base[5])) < 1e-6
    assert abs(float(torch.dot(ax_base[:3], ax_base[3:6]))) < 1e-6

    with torch.inference_mode():
        v_orig = model(obs, x_t, t)
        obs_flipped = {**obs, "obs_axes": -obs["obs_axes"]}
        v_flip = model(obs_flipped, x_t, t)
        diff = float((v_orig - v_flip).abs().max())
        assert diff > 1e-3, f"Model ignored 180-deg observer rotation: diff={diff}"


def test_single_entity_absolute_foreground_gate() -> None:
    """With M=1 valid token, background S=-2.0 must get g_i ~ 0 (NOT 1.0) and route to t_bg."""
    fw = VisualFirewallFusion(dim=64, text_dim=32).eval()
    for m_total, valid in (
        (1, [[True]]),
        (6, [[True, False, False, False, False, False]]),
    ):
        s_rel = torch.full((1, 4, m_total), -2.0)
        s_rel[0, 0, 0] = 4.0  # foreground patch
        s_rel[0, 1:, 0] = -2.0  # background patches
        tv = torch.tensor(valid, dtype=torch.bool)
        g, _ = fw.compute_gate(s_rel, tv)
        assert float(g[0, 0, 0]) > 0.98
        assert float(g[0, 1:, 0].max()) < 0.02


def test_multiview_depth_lifting_default_1280_tokens() -> None:
    """Default 2-view lift produces 32x32 + 16x16 = 1280 tokens with valid normals & seg votes."""
    h, w = 64, 64
    d0 = torch.full((h, w), 0.5, dtype=torch.float32)
    d1 = torch.full((h, w), 0.9, dtype=torch.float32)
    d0[16:32, 16:32] = 0.35
    seg0 = torch.zeros((h, w), dtype=torch.uint8)
    seg0[16:32, 16:32] = SEG_TARGET
    seg1 = torch.zeros((h, w), dtype=torch.uint8)
    seg1[32:48, 32:48] = SEG_DEST
    c2b = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
    intr = torch.tensor([[60.0, 60.0, 32.0, 32.0], [60.0, 60.0, 32.0, 32.0]])
    toks = lift_multiview_depth_to_tokens([d0, d1], c2b, intr, seg_maps=[seg0, seg1])
    assert toks["p_scene"].shape == (1280, 3)
    assert toks["n_scene"].shape == (1280, 3)
    assert toks["log_rho"].shape == (1280, 1)
    assert toks["conf"].shape == (1280, 1)
    assert bool(toks["scene_valid"].all())
    assert int((toks["seg_ids"] == SEG_TARGET).sum()) > 0
    assert int((toks["seg_ids"] == SEG_DEST).sum()) > 0
    assert (
        torch.isfinite(toks["p_scene"]).all() and torch.isfinite(toks["n_scene"]).all()
    )


def test_action_chunk_math_parity() -> None:
    """``compute_ee_local_action_chunk`` matches ``encode_actions(..., ee_local_delta_pose6d)``."""
    rng = np.random.default_rng(123)
    t_len = 16
    states = rng.uniform(-0.5, 0.5, size=(t_len, 8))
    states[:, 7] = np.linspace(0.08, 0.02, t_len)
    actions = states + rng.uniform(-0.03, 0.03, size=(t_len, 8))
    actions[:, 7] = np.clip(rng.uniform(0.0, 1.0, size=t_len), 0.0, 1.0)
    smask = np.ones_like(states)
    t0, h = 4, 8
    got, gmask = compute_ee_local_action_chunk(states, smask, actions, t0, h)
    ref, rmask = encode_actions(
        states[t0],
        actions[t0 : t0 + h],
        np.ones((h, 8), dtype=bool),
        np.ones(8, dtype=bool),
        EE_LOCAL_REPRESENTATION,
    )
    assert np.allclose(got, ref, atol=1e-6)
    assert np.allclose(gmask, rmask.all(axis=-1).astype(np.float32))
    # Tail masking when t + h > t_len
    _, tail_mask = compute_ee_local_action_chunk(states, smask, actions, t_len - 3, h)
    assert np.array_equal(
        tail_mask, np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    )


@pytest.mark.parametrize("n_tok,ke", [(256, 1), (1280, 1), (1536, 1), (1280, 2)])
def test_multiview_bimanual_shapes_and_gradients(n_tok: int, ke: int) -> None:
    """Verify V=1/2/3 token counts, bimanual K_ee=2 shapes, stratified FM loss, and gradients."""
    cfg = RoPE3DVlaConfig(
        dim=128, depth=2, heads=4, text_dim=64, action_horizon=8, num_t_samples=2
    )
    model = RoPE3DActionDiT(cfg)
    obs = _make_obs(b=2, n=n_tok, m=8, ke=ke, text_dim=64, seed=3)
    acts = torch.randn(2, 8, 10)
    amask = torch.ones(2, 8)
    loss, metrics = model.compute_loss(obs, acts, action_mask=amask)
    assert torch.isfinite(loss)
    assert set(metrics) == {"loss", "pos3", "rot6", "grip1"}
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Bad grad on {name}"
            )
    sampled = model.sample_actions(obs, num_steps=3)
    assert sampled.shape == (2, 8, 10) and torch.isfinite(sampled).all()


def test_parse_roles_shard_cache_and_dataset(tmp_path: Path) -> None:
    """End-to-end shard build, oracle_role s_rel verification, and TaskBalancedSampler."""
    r_pick = parse_entity_token_roles("Pick up the red mug.")
    assert len(r_pick["target_indices"]) > 0 and len(r_pick["dest_indices"]) == 0
    r_pnp = parse_entity_token_roles(
        "Pick up the green bowl and place it on the blue plate."
    )
    assert len(r_pnp["target_indices"]) > 0 and len(r_pnp["dest_indices"]) > 0
    assert set(r_pnp["target_indices"]).isdisjoint(set(r_pnp["dest_indices"]))
    r_push = parse_entity_token_roles(
        "Slide the blue cylinder to the black target pad."
    )
    assert len(r_push["target_indices"]) > 0 and len(r_push["dest_indices"]) > 0
    assert set(r_push["target_indices"]).isdisjoint(set(r_push["dest_indices"]))
    r_drw = parse_entity_token_roles("Open the drawer.")
    assert len(r_drw["target_indices"]) > 0 and len(r_drw["dest_indices"]) == 0

    ds_dirs = []
    for name, prompt in (
        ("pick", "Pick up the red mug."),
        ("pnp", "Place the red cube onto the blue plate."),
    ):
        d = tmp_path / name
        ep = d / "episodes" / "ep_0000"
        ep.mkdir(parents=True)
        t_len, hw = 10, (16, 16)
        st = np.zeros((t_len, 8), dtype=np.float32)
        st[:, 7] = 0.08
        ac = np.zeros((t_len, 10), dtype=np.float32)
        ac[:, 3], ac[:, 7] = 1.0, 1.0
        tbl = pa.table({"observation.state": st.tolist(), "action": ac.tolist()})
        pq.write_table(tbl, ep / "episode.parquet")
        ee7 = np.tile(
            np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_len, 1)
        )
        c2b = np.tile(np.eye(4, dtype=np.float32), (t_len, 1, 1))
        intr = np.array([32.0, 32.0, 8.0, 8.0], dtype=np.float32)
        dmm = np.full((t_len, *hw), 600, dtype=np.uint16)
        seg = np.zeros((t_len, *hw), dtype=np.uint8)
        seg[:, 4:8, 4:8] = SEG_TARGET
        seg[:, 8:12, 8:12] = SEG_DEST
        np.savez_compressed(
            ep / "geometry_gt.npz",
            ee_pose_base=ee7,
            wrist_depth_mm=dmm,
            wrist_seg=seg,
            wrist_cam2base_cv=c2b,
            wrist_intrinsics=intr,
            primary_depth_mm=dmm,
            primary_seg=seg,
            primary_cam2base_cv=c2b,
            primary_intrinsics=intr,
        )
        (d / "train.jsonl").write_text(
            json.dumps({"data_file": str(ep / "episode.parquet"), "prompt": prompt})
            + "\n",
            encoding="utf-8",
        )
        ds_dirs.append(d)

    out_sh = build_shard_cache(
        ds_dirs,
        tmp_path / "shards",
        task_groups=["pick", "pnp"],
        sample_stride=2,
        shard_size=4,
        num_workers=1,
        wrist_grid=(8, 8),
        ext_grid=(4, 4),
    )
    ds = RoPE3DShardDataset(out_sh, grounding_mode="oracle_role", oracle_noise_std=0.0)
    assert len(ds) == 10
    pnp_item = ds[len(ds) - 1]
    assert pnp_item["p_scene"].shape == (80, 3)
    assert float(pnp_item["s_rel"].max()) == pytest.approx(4.0)
    assert float(pnp_item["s_rel"].min()) == pytest.approx(-2.0)
    sampler = TaskBalancedSampler(ds.group_indices, num_replicas=2, rank=0, seed=42)
    assert len(list(sampler)) == len(sampler)

    ds_aug = RoPE3DShardDataset(
        out_sh,
        grounding_mode="oracle_role",
        oracle_noise_std=0.0,
        depth_noise_std_m=0.02,
        conf_drop_prob=1.0,
        ext_drop_prob=1.0,
        text_drop_prob=1.0,
    )
    aug_item = ds_aug[len(ds_aug) - 1]
    assert not torch.equal(aug_item["p_scene"], pnp_item["p_scene"])
    assert not aug_item["scene_valid"][64:].any()
    assert float(aug_item["conf"][64:].max()) == 0.0
    assert float(aug_item["conf"][:64].max()) <= 0.95 + 1e-6
    assert float(aug_item["t_txt"].abs().max()) == 0.0
    assert torch.equal(aug_item["text_valid_mask"], pnp_item["text_valid_mask"])
    assert float(ds_aug.text_embeds.abs().max()) > 0.0
    # Verify cached shard tensors were not mutated in-place.
    sid_last, loc_last = ds_aug.index[-1]
    cached_sh, *_ = ds_aug._get(sid_last)
    assert cached_sh["scene_valid"][loc_last][64:].any()
    assert float(cached_sh["conf"][loc_last][64:].max()) > 0.0
    for kw in (
        {"depth_noise_std_m": -0.01},
        {"depth_noise_std_m": float("nan")},
        {"depth_noise_std_m": float("inf")},
        {"conf_drop_prob": -0.1},
        {"conf_drop_prob": 1.1},
        {"ext_drop_prob": -0.1},
        {"ext_drop_prob": 1.5},
        {"text_drop_prob": -0.1},
        {"text_drop_prob": 1.2},
    ):
        with pytest.raises(ValueError, match="Invalid augmentation"):
            RoPE3DShardDataset(out_sh, grounding_mode="oracle_role", **kw)


def test_default_param_count_and_train_eval_smoke(tmp_path: Path) -> None:
    """Default model is ~50M params; train CLI saves checkpoint; shuffled_s alters eval output."""
    default_model = RoPE3DActionDiT()
    n_params = sum(p.numel() for p in default_model.parameters())
    assert 45_000_000 <= n_params <= 55_000_000, f"Unexpected param count: {n_params}"

    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
    from evaluations.cross_sim.eval_three_module_closed_loop import MultiModalFrame
    from examples.sft import train_rope3d_vla as tr

    # Build tiny synthetic dataset and run 2 training steps via CLI.
    d = tmp_path / "pick"
    ep = d / "episodes" / "ep_0000"
    ep.mkdir(parents=True)
    t_len = 10
    st = np.zeros((t_len, 8), dtype=np.float32)
    st[:, 7] = 0.08
    ac = np.zeros((t_len, 10), dtype=np.float32)
    ac[:, 3], ac[:, 7] = 1.0, 1.0
    pq.write_table(
        pa.table({"observation.state": st.tolist(), "action": ac.tolist()}),
        ep / "episode.parquet",
    )
    ee7 = np.tile(
        np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_len, 1)
    )
    c2b = np.tile(np.eye(4, dtype=np.float32), (t_len, 1, 1))
    intr = np.array([32.0, 32.0, 8.0, 8.0], dtype=np.float32)
    dmm = np.full((t_len, 16, 16), 600, dtype=np.uint16)
    seg = np.zeros((t_len, 16, 16), dtype=np.uint8)
    seg[:, 4:8, 4:8] = SEG_TARGET
    np.savez_compressed(
        ep / "geometry_gt.npz",
        ee_pose_base=ee7,
        wrist_depth_mm=dmm,
        wrist_seg=seg,
        wrist_cam2base_cv=c2b,
        wrist_intrinsics=intr,
        primary_depth_mm=dmm,
        primary_seg=seg,
        primary_cam2base_cv=c2b,
        primary_intrinsics=intr,
    )
    (d / "train.jsonl").write_text(
        json.dumps(
            {"data_file": str(ep / "episode.parquet"), "prompt": "Pick up the red mug."}
        )
        + "\n",
        encoding="utf-8",
    )
    sh_dir, out_dir = tmp_path / "shards", tmp_path / "ckpt"
    tr.main(
        [
            "--build-shard-cache",
            "--dataset-dirs",
            str(d),
            "--shard-dir",
            str(sh_dir),
            "--num-workers",
            "1",
            "--sample-stride",
            "2",
        ]
    )
    tr.main(
        [
            "--shard-dir",
            str(sh_dir),
            "--output-dir",
            str(out_dir),
            "--dim",
            "64",
            "--depth",
            "2",
            "--heads",
            "4",
            "--num-t-samples",
            "2",
            "--batch-size",
            "2",
            "--max-steps",
            "2",
            "--save-every",
            "2",
            "--log-every",
            "1",
            "--num-workers",
            "0",
            "--precision",
            "fp32",
        ]
    )
    ckpt_dir = out_dir / "global_step_2"
    assert (ckpt_dir / "CHECKPOINT_COMPLETE.json").is_file()
    assert (out_dir / "train_metrics.jsonl").is_file()

    # Load into closed-loop agent and verify oracle_role vs shuffled_s counterfactual sensitivity.
    args_o = ev.parse_args(
        [
            "--env",
            "mujoco_dp",
            "--ckpt",
            str(ckpt_dir),
            "--grounding-mode",
            "oracle_role",
            "--ode-steps",
            "2",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(tmp_path / "o.json"),
        ]
    )
    args_s = ev.parse_args(
        [
            "--env",
            "mujoco_dp",
            "--ckpt",
            str(ckpt_dir),
            "--grounding-mode",
            "shuffled_s",
            "--ode-steps",
            "2",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-json",
            str(tmp_path / "s.json"),
        ]
    )
    ag_o, ag_s = ev.RoPE3DClosedLoopAgent(args_o), ev.RoPE3DClosedLoopAgent(args_s)
    _activate_zero_init(ag_o.model)
    ag_s.model.load_state_dict(ag_o.model.state_dict())
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    dm = np.full((32, 32), 0.6, dtype=np.float32)
    tmask = np.zeros((32, 32), dtype=bool)
    tmask[8:16, 8:16] = True
    fr = MultiModalFrame(
        rgb,
        dm,
        tmask,
        np.zeros_like(tmask),
        np.zeros_like(tmask),
        (32.0, 32.0, 16.0, 16.0),
        np.eye(4),
    )
    prev_d = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
    torch.manual_seed(99)
    ch_o, _, _ = ag_o.predict_chunk(
        fr,
        fr,
        "Pick up the red mug.",
        np.zeros(3),
        np.eye(3),
        0.9,
        prev_d,
        0,
        None,
        np.random.default_rng(1),
    )
    torch.manual_seed(99)
    ch_s, _, _ = ag_s.predict_chunk(
        fr,
        fr,
        "Pick up the red mug.",
        np.zeros(3),
        np.eye(3),
        0.9,
        prev_d,
        0,
        None,
        np.random.default_rng(1),
    )
    assert ch_o.shape == (8, 10) and ch_s.shape == (8, 10)
    assert float(np.abs(ch_o - ch_s).max()) > 1e-5


def test_vlm_head_profile_joint_scale_and_calibration(tmp_path: Path) -> None:
    """Calibrated head profile isolates target heads, avoids stopword blowup, and validates inputs."""
    import types

    from rlinf.models.embodiment.rope3d_vla import (
        VlmHeadProfile,
        extract_vlm_s_for_views,
        load_vlm_head_profile,
        score_vlm_grounding_heads,
    )

    with pytest.raises(ValueError, match="non-empty"):
        VlmHeadProfile(heads=())
    with pytest.raises(ValueError, match="Invalid"):
        VlmHeadProfile(heads=((-1, 0),))
    with pytest.raises(ValueError, match="Invalid"):
        VlmHeadProfile(heads=((True, 0),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid"):
        VlmHeadProfile.from_dict({"heads": [[2.9, 1]]})
    with pytest.raises(ValueError, match="joint_scale"):
        VlmHeadProfile.from_dict({"heads": [[2, 1]], "joint_scale": "false"})

    # Calibration head scoring picks the exact head attending to target_mask.
    ap = torch.full((4, 3, 4, 4), 1.0 / 16.0)
    an = torch.full((4, 3, 4, 4), 1.0 / 16.0)
    mask = torch.zeros((4, 4), dtype=torch.bool)
    mask[1:3, 1:3] = True
    ap[2, 1, 1:3, 1:3] = 0.25
    scores = score_vlm_grounding_heads(ap, an, mask)
    assert scores.shape == (4, 3)
    best = int(scores.reshape(-1).argmax().item())
    assert (best // 3, best % 3) == (2, 1)
    with pytest.raises(ValueError, match="target_mask"):
        score_vlm_grounding_heads(ap, an, torch.zeros((4, 4), dtype=torch.bool))

    # Mock VLM: 4 layers x 3 heads, 4 visual tokens (2x2), 2 user tokens (tok0=stopword, tok1=entity).
    class _MockTok:
        def convert_tokens_to_ids(self, tok: str) -> int:
            return 99

    class _MockProc:
        tokenizer = _MockTok()

        def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True):
            return msg[0]["content"][1]["text"]

        def __call__(self, text, images, return_tensors="pt"):
            is_null = text[0] == "Describe the image."
            # Layout: [img x 4 (id=10), sep (11), tok0, tok1, im_end (99)]
            t_ids = [10, 10, 10, 10, 11, 20, 21, 99]
            return types.SimpleNamespace(
                data={
                    "input_ids": torch.tensor([t_ids], dtype=torch.long),
                    "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                    "is_null": is_null,
                },
                to=lambda dev: {
                    "input_ids": torch.tensor([t_ids], dtype=torch.long, device=dev),
                    "image_grid_thw": torch.tensor(
                        [[1, 2, 2]], dtype=torch.long, device=dev
                    ),
                    "is_null": is_null,
                },
            )

    class _MockVlm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(
                model_type="mock_vl",
                image_token_id=10,
                text_config=types.SimpleNamespace(
                    num_hidden_layers=4, num_attention_heads=3
                ),
                vision_config=types.SimpleNamespace(spatial_merge_size=1),
            )

        def forward(
            self, input_ids, image_grid_thw, is_null=False, **kwargs
        ) -> types.SimpleNamespace:
            attns = []
            for l_i in range(4):
                a = torch.full((1, 3, 8, 8), 0.25)
                if not is_null:
                    # Unselected noisy head with huge spurious peak at wrong patch 3
                    a[0, 0, 5:7, 3] = 100.0
                    # Selected grounding head (layer=2, head=1):
                    # tok0 (stopword, idx 5): tiny 1e-3 ripple; tok1 (entity, idx 6): strong peak at patch 0
                    if l_i == 2:
                        a[0, 1, 5, 0] = 0.25 + 1e-3
                        a[0, 1, 6, 0] = 0.90
                        a[0, 1, 6, 1:4] = 0.03
                attns.append(a)
            return types.SimpleNamespace(attentions=tuple(attns))

    vlm, proc = _MockVlm(), _MockProc()
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    prof = VlmHeadProfile(heads=((2, 1),), joint_scale=True, model_type="mock_vl")
    p_file = tmp_path / "profile.json"
    p_file.write_text(json.dumps(prof.to_dict()), encoding="utf-8")
    loaded = load_vlm_head_profile(p_file)
    assert loaded == prof

    # With joint_scale=True: entity token (1) vastly dominates stopword token (0) at patch (0,0)
    z_joint = extract_vlm_s_for_views(
        vlm, proc, [rgb], "the mug", max_tokens=4, head_profile=loaded
    )[0]
    assert z_joint.shape == (2, 2, 4)
    assert float(z_joint[0, 0, 1]) > 1.5
    assert float(z_joint[0, 0, 0].abs()) < 0.2

    # With joint_scale=False: stopword tiny 1e-3 ripple gets blown up to the same peak as entity!
    prof_per_tok = VlmHeadProfile(
        heads=((2, 1),), joint_scale=False, model_type="mock_vl"
    )
    z_per = extract_vlm_s_for_views(
        vlm, proc, [rgb], "the mug", max_tokens=4, head_profile=prof_per_tok
    )[0]
    assert float(z_per[0, 0, 0]) > 1.4

    # Backward compatibility: head_profile=None uses mid-layer all-head mean + per-token norm.
    z_legacy = extract_vlm_s_for_views(
        vlm, proc, [rgb], "the mug", max_tokens=4, head_profile=None
    )[0]
    assert z_legacy.shape == (2, 2, 4)
    # Noisy head 0 dominates patch (1,1) = index 3 under legacy all-head mean.
    assert float(z_legacy[1, 1, 0]) > 1.0 and float(z_legacy[1, 1, 1]) > 1.0

    # Checkpoint -> Eval auto-load, CLI override, and train cache-vs-CLI mismatch check.
    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
    from examples.sft import train_rope3d_vla as tr

    cfg_sm = RoPE3DVlaConfig(dim=64, depth=1, heads=4, text_dim=32, action_horizon=8)
    ckpt_dir = tr.save_checkpoint(
        tmp_path / "run",
        10,
        RoPE3DActionDiT(cfg_sm),
        cfg_sm,
        "live_vlm_s",
        head_profile=prof,
    )
    assert (ckpt_dir / "actor" / "vlm_head_profile.json").is_file()
    ag_auto = ev.RoPE3DClosedLoopAgent(
        ev.parse_args(
            [
                "--env",
                "mujoco_dp",
                "--ckpt",
                str(ckpt_dir),
                "--grounding-mode",
                "oracle_role",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--out-json",
                str(tmp_path / "a.json"),
            ]
        )
    )
    assert ag_auto.head_profile == prof

    alt_p = tmp_path / "alt_profile.json"
    alt_prof = VlmHeadProfile(heads=((1, 2),), joint_scale=False, model_type="mock_vl")
    alt_p.write_text(json.dumps(alt_prof.to_dict()), encoding="utf-8")
    ag_ovr = ev.RoPE3DClosedLoopAgent(
        ev.parse_args(
            [
                "--env",
                "mujoco_dp",
                "--ckpt",
                str(ckpt_dir),
                "--vlm-head-profile",
                str(alt_p),
                "--grounding-mode",
                "oracle_role",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--out-json",
                str(tmp_path / "b.json"),
            ]
        )
    )
    assert ag_ovr.head_profile == alt_prof

    cache_dir = tmp_path / "s_cache"
    cache_dir.mkdir()
    (cache_dir / "vlm_head_profile.json").write_text(
        json.dumps(prof.to_dict()), encoding="utf-8"
    )
    assert tr.resolve_train_head_profile("live_vlm_s", cache_dir, None) == prof
    assert tr.resolve_train_head_profile("live_vlm_s", cache_dir, p_file) == prof
    with pytest.raises(ValueError, match="disagrees"):
        tr.resolve_train_head_profile("live_vlm_s", cache_dir, alt_p)

    # High-dim VLM text_dim checkpoint must reject missing --vlm-model-path.
    cfg_vlm = RoPE3DVlaConfig(dim=64, depth=1, heads=4, text_dim=2048, action_horizon=8)
    ckpt_vlm = tr.save_checkpoint(
        tmp_path / "run_vlm", 1, RoPE3DActionDiT(cfg_vlm), cfg_vlm, "oracle_role"
    )
    with pytest.raises(ValueError, match="--vlm-model-path"):
        ev.RoPE3DClosedLoopAgent(
            ev.parse_args(
                [
                    "--env",
                    "mujoco_dp",
                    "--ckpt",
                    str(ckpt_vlm),
                    "--grounding-mode",
                    "oracle_role",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--out-json",
                    str(tmp_path / "c.json"),
                ]
            )
        )

    # Mismatched model_type and out-of-range head must raise ValueError.
    with pytest.raises(ValueError, match="model_type"):
        extract_vlm_s_for_views(
            vlm,
            proc,
            [rgb],
            "the mug",
            max_tokens=4,
            head_profile=VlmHeadProfile(heads=((2, 1),), model_type="other_vl"),
        )
    with pytest.raises(ValueError, match="out of range"):
        extract_vlm_s_for_views(
            vlm,
            proc,
            [rgb],
            "the mug",
            max_tokens=4,
            head_profile=VlmHeadProfile(heads=((9, 0),), model_type="mock_vl"),
        )


def test_no_obs_axes_observer_yaw_invariance() -> None:
    """Setting ``use_obs_axes=False`` makes predictions invariant to 180-deg observer flip."""
    cfg = RoPE3DVlaConfig(
        dim=64, depth=2, heads=4, text_dim=32, action_horizon=4, use_obs_axes=False
    )
    assert RoPE3DVlaConfig.from_dict(cfg.to_dict()) == cfg
    torch.manual_seed(17)
    model = RoPE3DActionDiT(cfg).eval()
    _activate_zero_init(model)
    assert model.ee_proj[0].in_features == 16
    b, n, m = 2, 12, 4
    obs = {
        "p_scene": torch.randn(b, n, 3) * 0.3,
        "n_scene": torch.nn.functional.normalize(torch.randn(b, n, 3), dim=-1),
        "log_rho": torch.zeros(b, n, 1),
        "conf": torch.ones(b, n, 1),
        "scene_valid": torch.ones(b, n, dtype=torch.bool),
        "s_rel": torch.randn(b, n, m),
        "t_txt": torch.randn(b, m, 32),
        "text_valid_mask": torch.ones(b, m, dtype=torch.bool),
        "p_ee": torch.zeros(b, 1, 3),
        "r_ee": torch.eye(3).view(1, 1, 3, 3).expand(b, 1, 3, 3).clone(),
        "grip": torch.full((b, 1, 1), 0.5),
        "prev_delta": torch.zeros(b, 1, 9),
        "obs_axes": torch.tensor([[0.0, -1.0, 0.0, 1.0, 0.0, 0.0]])
        .expand(b, 6)
        .clone(),
    }
    obs_flip = {**obs, "obs_axes": -obs["obs_axes"]}
    obs_missing = {k: v for k, v in obs.items() if k != "obs_axes"}
    x_t = torch.randn(b, 4, 10)
    t = torch.full((b,), 0.5)
    with torch.no_grad():
        v_a = model(obs, x_t, t)
        v_b = model(obs_flip, x_t, t)
        v_c = model(obs_missing, x_t, t)
    assert float(v_a.abs().max()) > 1e-3
    assert torch.equal(v_a, v_b)
    assert torch.equal(v_a, v_c)


def test_text_pos_and_decoupled_ctx_drop() -> None:
    """1D text_pos breaks Bag-of-Words symmetry and text_ctx_drop_prob keeps Path A intact."""
    with pytest.raises(ValueError, match="text_ctx_drop_prob"):
        RoPE3DVlaConfig(dim=64, depth=1, heads=4, text_dim=32, text_ctx_drop_prob=1.5)

    cfg = RoPE3DVlaConfig(
        dim=64,
        depth=1,
        heads=4,
        text_dim=32,
        action_horizon=4,
        max_text_tokens=6,
        use_obs_axes=False,
        use_text_pos=True,
        text_ctx_drop_prob=1.0,
    )
    assert RoPE3DVlaConfig.from_dict(cfg.to_dict()) == cfg
    torch.manual_seed(23)
    model = RoPE3DActionDiT(cfg).eval()
    _activate_zero_init(model)
    b, n, m = 1, 8, 4
    t_txt = torch.randn(b, m, 32)
    s_rel = torch.randn(b, n, m)
    obs = {
        "p_scene": torch.randn(b, n, 3) * 0.2,
        "n_scene": torch.nn.functional.normalize(torch.randn(b, n, 3), dim=-1),
        "log_rho": torch.zeros(b, n, 1),
        "conf": torch.ones(b, n, 1),
        "scene_valid": torch.ones(b, n, dtype=torch.bool),
        "s_rel": s_rel,
        "t_txt": t_txt,
        "text_valid_mask": torch.ones(b, m, dtype=torch.bool),
        "p_ee": torch.zeros(b, 1, 3),
        "r_ee": torch.eye(3).view(1, 1, 3, 3),
        "grip": torch.full((b, 1, 1), 0.5),
        "prev_delta": torch.zeros(b, 1, 9),
    }
    # Swapping two text tokens (along with their s_rel columns) changes Path B via text_pos.
    perm = torch.tensor([1, 0, 2, 3])
    obs_swap = {**obs, "t_txt": t_txt[:, perm], "s_rel": s_rel[:, :, perm]}
    x_t, t = torch.randn(b, 4, 10), torch.full((b,), 0.5)
    with torch.no_grad():
        va, vb = model(obs, x_t, t), model(obs_swap, x_t, t)
    assert not torch.allclose(va, vb, atol=1e-5)

    # In train() mode with text_ctx_drop_prob=1.0, Path B is masked out while Path A stays intact.
    model.train()
    c_tr, _, _, vc_tr, *_ = model._encode_ctx(obs)
    model.eval()
    c_ev, _, _, vc_ev, *_ = model._encode_ctx(obs)
    assert torch.equal(c_tr[:, : n + 1], c_ev[:, : n + 1])
    assert torch.all(c_tr[:, n + 1 :] == 0.0)
    assert not vc_tr[:, n + 1 :].any()
    assert vc_ev[:, n + 1 :].all()

    # Exceeding max_text_tokens with use_text_pos=True raises ValueError.
    obs_long = {
        **obs,
        "s_rel": torch.randn(b, n, 8),
        "t_txt": torch.randn(b, 8, 32),
        "text_valid_mask": torch.ones(b, 8, dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="max_text_tokens"):
        model._encode_ctx(obs_long)


def test_parse_entity_token_roles_strips_locative_modifiers() -> None:
    """Locative clauses after target noun must not leak distractor nouns into target_indices."""
    p1 = "pick up the black bowl between the plate and the ramekin"
    r1 = parse_entity_token_roles(p1)
    words1 = p1.split()
    assert [words1[i] for i in r1["target_indices"]] == ["black", "bowl"]
    assert r1["dest_indices"] == []

    p2 = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    r2 = parse_entity_token_roles(p2)
    words2 = p2.split()
    assert [words2[i] for i in r2["target_indices"]] == ["black", "bowl"]
    assert [words2[i] for i in r2["dest_indices"]] == ["plate"]

    # Phrasal verb ("turn on the stove"), "from ..." locative, and hyphenated words.
    p3 = "turn on the stove"
    r3 = parse_entity_token_roles(p3)
    assert [p3.split()[i] for i in r3["target_indices"]] == ["stove"]

    p4 = "Pick up the black bowl from table center."
    r4 = parse_entity_token_roles(p4)
    assert [p4.split()[i] for i in r4["target_indices"]] == ["black", "bowl"]

    p5 = "pick up the red in-between block"
    r5 = parse_entity_token_roles(p5)
    assert [p5.split()[i] for i in r5["target_indices"]] == [
        "red",
        "in-between",
        "block",
    ]


def test_eval_cli_mask_non_overlap_and_zero_bleed() -> None:
    """Masked frustum upsampling prevents non-overlap depth bleed and invalidates rays."""
    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev

    a0 = ev.parse_args(
        ["--env", "mujoco_dp", "--ckpt", "/tmp/x", "--out-json", "/tmp/o.json"]
    )
    a1 = ev.parse_args(
        [
            "--env",
            "mujoco_dp",
            "--ckpt",
            "/tmp/x",
            "--mask-non-overlap",
            "--out-json",
            "/tmp/o.json",
        ]
    )
    assert a0.mask_non_overlap is False
    assert a1.mask_non_overlap is True

    # Left half overlap (depth=0.5m), right half non-overlap (garbage depth=99.0m).
    depth_lr = torch.tensor([[[[0.5, 99.0], [0.5, 99.0]]]], dtype=torch.float32)
    norm_lr = torch.zeros((1, 3, 2, 2), dtype=torch.float32)
    norm_lr[:, 2, :, 0] = -1.0
    norm_lr[:, 0, :, 1] = 1.0
    conf_lr = torch.tensor([[[[0.8, 0.01], [0.8, 0.01]]]], dtype=torch.float32)
    ov_lr = torch.tensor([[[[True, False], [True, False]]]], dtype=torch.bool)
    dm, nc, cf = ev._upsample_frustum_outputs(
        depth_lr, norm_lr, conf_lr, ov_lr, (8, 8), mask_non_overlap=True
    )
    assert dm.shape == (8, 8) and nc.shape == (3, 8, 8) and cf.shape == (8, 8)
    assert torch.allclose(dm[:, :4], torch.full((8, 4), 0.5), atol=1e-5)
    assert torch.all(dm[:, 4:] == 0.0)
    assert torch.allclose(cf[:, :4], torch.full((8, 4), 0.8), atol=1e-5)
    assert torch.all(cf[:, 4:] == 0.0)
    assert torch.allclose(nc[2, :, :4], torch.full((8, 4), -1.0), atol=1e-5)
    assert torch.all(nc[0, :, :4] == 0.0)

    # Zeroed non-overlap rays become scene_valid=False in lift_multiview_depth_to_tokens.
    tk = lift_multiview_depth_to_tokens(
        [dm.numpy()],
        [np.eye(4, dtype=np.float32)],
        [np.array([8.0, 8.0, 4.0, 4.0], dtype=np.float32)],
        grid_sizes=((2, 2),),
    )
    valid_grid = tk["scene_valid"].reshape(2, 2)
    assert bool(valid_grid[:, 0].all())
    assert not bool(valid_grid[:, 1].any())


def test_reproject_s_rel_from_keyframe_exact_and_oob() -> None:
    """3D keyframe reprojection tracks moved 3D points accurately and masks out-of-bounds."""
    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
    from examples.sft import train_rope3d_vla as tr
    from rlinf.models.embodiment.rope3d_vla import reproject_s_rel_from_keyframe

    # Keyframe camera at origin looking along +Z; H=W=8, fx=fy=8, cx=cy=4.
    c2b_kf = np.eye(4, dtype=np.float32)
    intr = np.array([8.0, 8.0, 4.0, 4.0], dtype=np.float32)
    s_kf = torch.full((8, 8, 2), -1.0, dtype=torch.float32)
    # Place a peak at pixel (row=2, col=6) -> center (u=6.5, v=2.5).
    s_kf[2, 6, 0] = 5.0
    s_kf[2, 6, 1] = 3.0

    # 3D point at z=0.5m that projects exactly to (u=6.5, v=2.5) in keyframe camera.
    x_tgt = (6.5 - 4.0) * 0.5 / 8.0
    y_tgt = (2.5 - 4.0) * 0.5 / 8.0
    p_base = torch.tensor(
        [
            [x_tgt, y_tgt, 0.5],  # exact hit on peak pixel
            [0.0, 0.0, -0.2],  # behind camera -> OOB
            [5.0, 0.0, 0.5],  # outside horizontal frustum -> OOB
        ],
        dtype=torch.float32,
    )
    out = reproject_s_rel_from_keyframe(
        p_base, s_kf, c2b_kf, intr, (8, 8), oob_value=-2.0
    )
    assert out.shape == (3, 2)
    assert torch.allclose(out[0], torch.tensor([5.0, 3.0]), atol=1e-4)
    assert torch.allclose(out[1], torch.tensor([-2.0, -2.0]), atol=1e-6)
    assert torch.allclose(out[2], torch.tensor([-2.0, -2.0]), atol=1e-6)

    # Cross-view fallback: point OOB in view 0 (p_base[2]) is recovered from view 1!
    from rlinf.models.embodiment.rope3d_vla import reproject_s_rel_multiview

    c2b_ext = np.eye(4, dtype=np.float32)
    c2b_ext[0, 3] = 5.0  # centered on x=5.0 where p_base[2] sits!
    s_ext = torch.full((8, 8, 2), 1.5, dtype=torch.float32)
    out_mv = reproject_s_rel_multiview(
        p_base,
        [(s_kf, c2b_kf, intr, (8, 8)), (s_ext, c2b_ext, intr, (8, 8))],
        oob_value=-2.0,
    )
    assert torch.allclose(out_mv[0], torch.tensor([5.0, 3.0]), atol=1e-4)  # from view 0
    assert torch.allclose(out_mv[1], torch.tensor([-2.0, -2.0]), atol=1e-6)  # OOB both
    assert torch.allclose(out_mv[2], torch.tensor([1.5, 1.5]), atol=1e-4)  # from view 1

    # Negative validation tests for reproject_s_rel_multiview.
    with pytest.raises(ValueError, match="keyframes"):
        reproject_s_rel_multiview(p_base, [])
    with pytest.raises(ValueError, match="p_base"):
        reproject_s_rel_multiview(torch.zeros((0, 2)), [(s_kf, c2b_kf, intr, (8, 8))])
    with pytest.raises(ValueError, match="image_hw"):
        reproject_s_rel_multiview(p_base, [(s_kf, c2b_kf, intr, (0, 8))])
    with pytest.raises(ValueError, match="s_kf_grid"):
        reproject_s_rel_multiview(
            p_base,
            [
                (s_kf, c2b_kf, intr, (8, 8)),
                (torch.zeros((8, 8, 1)), c2b_ext, intr, (8, 8)),
            ],
        )

    # Validate error handling and CLI flags.
    with pytest.raises(ValueError, match="p_base"):
        reproject_s_rel_from_keyframe(torch.zeros((2, 2)), s_kf, c2b_kf, intr, (8, 8))
    assert (
        tr.parse_args(["--shard-dir", "/tmp/s", "--warp-wrist-3d"]).warp_wrist_3d
        is True
    )
    assert (
        ev.parse_args(
            [
                "--env",
                "mujoco_dp",
                "--ckpt",
                "/tmp/c",
                "--warp-cached-vlm-s",
                "--out-json",
                "/tmp/o.json",
            ]
        ).warp_cached_vlm_s
        is True
    )


def test_tie_text_proj_text_rope1d_and_entity_rand(tmp_path: Path) -> None:
    """Verify tied projection, shift-invariant 1D-RoPE text order, entity rand, and depth cache."""
    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
    from examples.sft import train_rope3d_vla as tr
    from rlinf.models.embodiment.rope3d_vla import (
        RoPE3DActionDiT,
        RoPE3DShardDataset,
        RoPE3DVlaConfig,
        TextOrderBlock,
    )

    # 1. TextOrderBlock is strictly shift-invariant and NaN-safe when all tokens are masked.
    blk = TextOrderBlock(dim=32, heads=4).eval()
    torch.nn.init.normal_(blk.proj.weight, std=0.1)
    torch.manual_seed(0)
    toks = torch.randn(1, 4, 32)
    x_a = torch.zeros(1, 12, 32)
    v_a = torch.zeros(1, 12, dtype=torch.bool)
    x_a[:, 1:5], v_a[:, 1:5] = toks, True
    x_b = torch.zeros(1, 12, 32)
    v_b = torch.zeros(1, 12, dtype=torch.bool)
    x_b[:, 6:10], v_b[:, 6:10] = toks, True
    assert torch.allclose(blk(x_a, v_a)[:, 1:5], blk(x_b, v_b)[:, 6:10], atol=1e-5)
    out_empty = blk(x_a, torch.zeros_like(v_a))
    assert torch.isfinite(out_empty).all()

    # 2. RoPE3DActionDiT with tie_text_proj=True + use_text_rope1d=True + full ctx drop.
    cfg = RoPE3DVlaConfig(
        dim=32,
        depth=2,
        heads=4,
        text_dim=16,
        action_horizon=4,
        num_t_samples=2,
        use_obs_axes=False,
        tie_text_proj=True,
        use_text_rope1d=True,
        text_ctx_drop_prob=1.0,
    )
    model = RoPE3DActionDiT(cfg).train()
    assert isinstance(model.firewall.sem_branch, torch.nn.LayerNorm)
    obs = {
        "p_scene": torch.randn(2, 16, 3) * 0.2,
        "n_scene": torch.nn.functional.normalize(torch.randn(2, 16, 3), dim=-1),
        "log_rho": torch.zeros(2, 16, 1),
        "conf": torch.ones(2, 16, 1),
        "scene_valid": torch.ones(2, 16, dtype=torch.bool),
        "s_rel": torch.randn(2, 16, 8),
        "t_txt": torch.randn(2, 8, 16),
        "text_valid_mask": torch.ones(2, 8, dtype=torch.bool),
        "p_ee": torch.zeros(2, 1, 3),
        "r_ee": torch.eye(3).view(1, 1, 3, 3).expand(2, 1, 3, 3).clone(),
        "grip": torch.ones(2, 1, 1) * 0.5,
        "prev_delta": torch.zeros(2, 1, 9),
    }
    loss, _ = model.compute_loss(obs, torch.zeros(2, 4, 10))
    assert torch.isfinite(loss)
    model.eval()
    act = model.sample_actions(obs, num_steps=2)
    assert act.shape == (2, 4, 10) and torch.isfinite(act).all()

    # 3. Entity-span randomization & depth_cache_subdir override in RoPE3DShardDataset.
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds_dir = tmp_path / "ds"
    ep = ds_dir / "episodes" / "ep_0000"
    ep.mkdir(parents=True)
    t_len, hw = 10, (16, 16)
    st = np.zeros((t_len, 8), dtype=np.float32)
    st[:, 7] = 0.08
    ac = np.zeros((t_len, 10), dtype=np.float32)
    ac[:, 3], ac[:, 7] = 1.0, 1.0
    pq.write_table(
        pa.table({"observation.state": st.tolist(), "action": ac.tolist()}),
        ep / "episode.parquet",
    )
    (ep / "meta.json").write_text(
        json.dumps({"prompt": "Pick up the red mug and place it on the blue plate."}),
        encoding="utf-8",
    )
    ee7 = np.tile(
        np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_len, 1)
    )
    c2b = np.tile(np.eye(4, dtype=np.float32), (t_len, 1, 1))
    intr = np.array([32.0, 32.0, 8.0, 8.0], dtype=np.float32)
    dmm = np.full((t_len, *hw), 600, dtype=np.uint16)
    seg = np.zeros((t_len, *hw), dtype=np.uint8)
    seg[:, 4:8, 4:8], seg[:, 8:12, 8:12] = SEG_TARGET, SEG_DEST
    np.savez_compressed(
        ep / "geometry_gt.npz",
        ee_pose_base=ee7,
        wrist_depth_mm=dmm,
        wrist_seg=seg,
        wrist_cam2base_cv=c2b,
        wrist_intrinsics=intr,
        primary_depth_mm=dmm,
        primary_seg=seg,
        primary_cam2base_cv=c2b,
        primary_intrinsics=intr,
    )
    sh_dir = tmp_path / "shards"
    tr.build_shard_cache([ds_dir], sh_dir, shard_size=8, max_text_tokens=16)
    ds_ref = RoPE3DShardDataset(sh_dir, entity_rand_prob=0.0)
    ds_rnd = RoPE3DShardDataset(sh_dir, entity_rand_prob=1.0)
    s_ref, s_rnd = ds_ref[0], ds_rnd[0]
    pi = ds_ref.parsed[0]
    assert pi["target_indices"] and pi["dest_indices"]
    # Verbs untouched; entity spans randomized with identical code per span and preserved norm.
    verb_idx = 0
    assert torch.allclose(s_ref["t_txt"][verb_idx], s_rnd["t_txt"][verb_idx])
    for span in (pi["target_indices"], pi["dest_indices"]):
        span_t = s_rnd["t_txt"][span]
        assert not torch.allclose(span_t, s_ref["t_txt"][span])
        if len(span) > 1:
            assert torch.allclose(span_t[0], span_t[1], atol=1e-5)
        ref_n = s_ref["t_txt"][span].norm(dim=-1).mean()
        assert torch.isclose(span_t[0].norm(), ref_n, rtol=1e-4)

    # Depth cache override replaces p_scene and scene_valid cleanly.
    dc = sh_dir / "frustum_v3_test"
    dc.mkdir()
    sh0 = torch.load(sh_dir / "shard_0000.pt", map_location="cpu", weights_only=False)
    n_rows, n_tok = sh0["p_scene"].shape[:2]
    fake_p = torch.full((n_rows, n_tok, 3), 0.42, dtype=torch.float16)
    fake_v = torch.zeros((n_rows, n_tok), dtype=torch.bool)
    fake_v[:, :4] = True
    torch.save(
        {
            "p_scene": fake_p,
            "n_scene": sh0["n_scene"],
            "log_rho": sh0["log_rho"],
            "conf": sh0["conf"],
            "scene_valid": fake_v,
        },
        dc / "depth_shard_0000.pt",
    )
    ds_dc = RoPE3DShardDataset(sh_dir, depth_cache_subdir="frustum_v3_test")
    s_dc = ds_dc[0]
    assert torch.allclose(s_dc["p_scene"], torch.full((n_tok, 3), 0.42), atol=1e-2)
    assert int(s_dc["scene_valid"].sum().item()) == 4

    # CLI flags parse cleanly.
    targs = tr.parse_args(
        [
            "--shard-dir",
            "/tmp/s",
            "--tie-text-proj",
            "--use-text-rope1d",
            "--entity-rand-prob",
            "0.75",
            "--depth-cache-subdir",
            "frustum_v3",
        ]
    )
    assert (
        targs.tie_text_proj and targs.use_text_rope1d and targs.entity_rand_prob == 0.75
    )
    eargs = ev.parse_args(
        [
            "--env",
            "mujoco_dp",
            "--ckpt",
            "/tmp/c",
            "--vlm-model-path",
            "/tmp/v7",
            "--text-embed-vlm-path",
            "/tmp/v3",
            "--out-json",
            "/tmp/o.json",
        ]
    )
    assert eargs.text_embed_vlm_path == Path("/tmp/v3")

    # Batched upsample_frustum_outputs (B=2) matches mask_non_overlap=True/False cleanly.
    from rlinf.models.embodiment.geo_expert.frustum_depth_head import (
        upsample_frustum_outputs,
    )

    dm_lr = torch.ones((2, 1, 4, 4), dtype=torch.float32) * 0.5
    nc_lr = torch.zeros((2, 3, 4, 4), dtype=torch.float32)
    nc_lr[:, 2] = 1.0
    cf_lr = torch.ones((2, 1, 4, 4), dtype=torch.float32)
    ov_lr = torch.zeros((2, 1, 4, 4), dtype=torch.bool)
    ov_lr[:, :, :, :2] = True
    dm_raw, nc_raw, cf_raw = upsample_frustum_outputs(
        dm_lr, nc_lr, cf_lr, ov_lr, (8, 8), mask_non_overlap=False
    )
    dm_msk, nc_msk, cf_msk = upsample_frustum_outputs(
        dm_lr, nc_lr, cf_lr, ov_lr, (8, 8), mask_non_overlap=True
    )
    assert dm_raw.shape == (2, 8, 8) and nc_raw.shape == (2, 3, 8, 8)
    assert torch.allclose(dm_msk[:, :, :4], torch.full((2, 8, 4), 0.5), atol=1e-5)
    assert float(dm_msk[:, :, 4:].abs().max()) == 0.0
    assert float(cf_msk[:, :, 4:].abs().max()) == 0.0
    assert torch.allclose(nc_msk[:, 2, :, :4], torch.ones((2, 8, 4)), atol=1e-5)


def test_token_salience_modes_and_echo_subspan(tmp_path: Path) -> None:
    """Verify non-positive log_gate, w_only invariance, gradient flow, and Echo alignment."""
    from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
    from examples.sft import train_rope3d_vla as tr
    from rlinf.models.embodiment.rope3d_vla.dataset import _find_subspan_last
    from rlinf.models.embodiment.rope3d_vla.model import VisualFirewallFusion

    # Config validation (negative tests)
    for kw in (
        {"token_salience_mode": "invalid"},
        {"text_repr_mode": "invalid"},
        {"text_layer_frac": 0.0},
        {"text_layer_frac": 1.5},
    ):
        with pytest.raises(ValueError):
            RoPE3DVlaConfig(**kw)

    # Subspan alignment: picks 2nd copy cleanly and rejects missing spans
    seq = [10, 11, 12, 99, 10, 11, 12, 5]
    assert _find_subspan_last(seq, [10, 11, 12]) == (4, 7)
    assert _find_subspan_last([10, 11, 12, 55, 11, 12], [10, 11, 12]) == (3, 6)
    with pytest.raises(RuntimeError):
        _find_subspan_last([1, 2, 3], [4, 5])

    torch.manual_seed(0)
    b, n, m, d = 2, 16, 6, 32
    s_rel = torch.randn(b, n, m)
    tv = torch.ones(b, m, dtype=torch.bool)
    tv[:, -1] = False
    t_txt = torch.randn(b, m, d)

    fw_none = VisualFirewallFusion(d, d, tie_text_proj=True, token_salience_mode="none")
    g_none, w_none = fw_none.compute_gate(s_rel, tv, t_txt)

    # log_gate: u <= 0 strictly, so g_log <= g_none everywhere (never inflates background)
    fw_lg = VisualFirewallFusion(
        d, d, tie_text_proj=True, token_salience_mode="log_gate"
    )
    with torch.no_grad():
        fw_lg.salience_head.weight.fill_(1.0)
        fw_lg.salience_head.bias.fill_(50.0)
    u_lg = fw_lg.compute_token_salience(t_txt)
    assert float(u_lg.max().item()) <= 0.0
    g_lg, _ = fw_lg.compute_gate(s_rel, tv, t_txt)
    assert bool((g_lg <= g_none + 1e-6).all())

    # w_only: g is strictly invariant to salience_head, while w changes
    fw_wo = VisualFirewallFusion(d, d, tie_text_proj=True, token_salience_mode="w_only")
    with torch.no_grad():
        fw_wo.salience_head.weight.normal_(0.0, 2.0)
        fw_wo.salience_head.bias.fill_(3.0)
    g_wo, w_wo = fw_wo.compute_gate(s_rel, tv, t_txt)
    assert torch.allclose(g_wo, g_none, atol=1e-6)
    assert not torch.allclose(w_wo, w_none, atol=1e-3)

    # Missing t_txt must fail loudly for non-none modes
    with pytest.raises(ValueError, match="t_txt is required"):
        fw_lg.compute_gate(s_rel, tv, None)
    with pytest.raises(ValueError, match="t_txt is required"):
        fw_wo.compute_gate(s_rel, tv, None)

    # End-to-end training step gradient check for both modes
    for mode in ("log_gate", "w_only"):
        cfg = RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=32,
            action_horizon=4,
            tie_text_proj=True,
            use_obs_axes=False,
            token_salience_mode=mode,
            text_repr_mode="echo_hidden",
            echo_prefill=True,
        )
        mdl = RoPE3DActionDiT(cfg)
        # Un-zero DiT output head and adaLN gates to verify end-to-end grad path to salience_head
        with torch.no_grad():
            mdl.head.weight.normal_(0.0, 0.05)
            for blk in mdl.blocks:
                blk.ada[1].weight.normal_(0.0, 0.05)
        obs = {
            "p_scene": torch.randn(2, 16, 3),
            "n_scene": torch.randn(2, 16, 3),
            "log_rho": torch.zeros(2, 16, 1),
            "conf": torch.ones(2, 16, 1),
            "scene_valid": torch.ones(2, 16, dtype=torch.bool),
            "s_rel": torch.randn(2, 16, 6),
            "t_txt": torch.randn(2, 6, 32),
            "text_valid_mask": tv,
            "p_ee": torch.zeros(2, 1, 3),
            "r_ee": torch.eye(3).view(1, 1, 3, 3).expand(2, 1, 3, 3).clone(),
            "grip": torch.zeros(2, 1, 1),
            "prev_delta": torch.zeros(2, 1, 9),
        }
        loss, _ = mdl(obs, actions=torch.randn(2, 4, 10), action_mask=torch.ones(2, 4))
        loss.backward()
        assert mdl.firewall.salience_head is not None
        assert mdl.firewall.salience_head.weight.grad is not None
        assert float(mdl.firewall.salience_head.weight.grad.abs().sum().item()) > 0.0

    # CLI flags parse cleanly
    targs = tr.parse_args(
        [
            "--shard-dir",
            "/tmp/s",
            "--build-vlm-text-cache",
            "--text-cache-file",
            "tc_echo.pt",
            "--text-repr-mode",
            "echo_hidden",
            "--text-layer-frac",
            "0.75",
            "--echo-prefill",
            "--token-salience-mode",
            "log_gate",
        ]
    )
    assert targs.build_vlm_text_cache and targs.echo_prefill
    assert (
        targs.token_salience_mode == "log_gate"
        and targs.text_repr_mode == "echo_hidden"
    )
    eargs = ev.parse_args(
        [
            "--env",
            "mujoco_dp",
            "--ckpt",
            "/tmp/c",
            "--echo-prefill",
            "--out-json",
            "/tmp/o.json",
        ]
    )
    assert eargs.echo_prefill

    # Untied tie_text_proj=False salience paths & s_rel_meta.json contract checks
    for mode in ("log_gate", "w_only"):
        fw_u = VisualFirewallFusion(
            d, d + 8, tie_text_proj=False, token_salience_mode=mode
        )
        tu = torch.randn(b, m, d + 8)
        gu, wu = fw_u.compute_gate(s_rel, tv, tu)
        assert gu.shape == (b, n, 1) and wu.shape == (b, n, m)

    # Legacy cache (no s_rel_meta.json) or echo_prefill=False must reject CLI --echo-prefill
    legacy_dir = tmp_path / "legacy_srel"
    legacy_dir.mkdir()
    assert not tr.resolve_train_echo_prefill("live_vlm_s", legacy_dir, False)
    with pytest.raises(ValueError, match="echo_prefill=False"):
        tr.resolve_train_echo_prefill("live_vlm_s", legacy_dir, True)
    (legacy_dir / "s_rel_meta.json").write_text(
        json.dumps({"echo_prefill": False}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="echo_prefill=False"):
        tr.resolve_train_echo_prefill("live_vlm_s", legacy_dir, True)
    (legacy_dir / "s_rel_meta.json").write_text(
        json.dumps({"echo_prefill": True}), encoding="utf-8"
    )
    assert tr.resolve_train_echo_prefill("live_vlm_s", legacy_dir, False)
    assert tr.resolve_train_echo_prefill("live_vlm_s", legacy_dir, True)


def _make_anchor_obs(
    b: int = 2, n: int = 64, seed: int = 19
) -> dict[str, torch.Tensor]:
    base = _make_obs(b=b, n=n, m=4, ke=1, text_dim=8, seed=seed)
    g = torch.Generator().manual_seed(seed + 101)
    return {
        "p_scene": base["p_scene"],
        "n_scene": base["n_scene"],
        "log_rho": base["log_rho"],
        "conf": base["conf"],
        "scene_valid": base["scene_valid"],
        "anchor_pos": torch.randn((b, 2, 3), generator=g) * 0.25,
        "anchor_valid": torch.tensor([[True, False], [True, True]], dtype=torch.bool),
        "primitive_id": torch.tensor([0, 1], dtype=torch.long),
        "p_ee": base["p_ee"],
        "r_ee": base["r_ee"],
        "grip": base["grip"],
        "prev_delta": base["prev_delta"],
        "obs_axes": base["obs_axes"],
    }


def test_anchor_point_se2z_exact_invariance_and_zero_leak() -> None:
    """Anchor-point RoPE3DActionDiT must be SE(2)+Z invariant and leak zero from invalid slots."""
    cfg = RoPE3DVlaConfig(
        dim=128,
        depth=3,
        heads=4,
        text_dim=1,
        action_horizon=8,
        use_obs_axes=False,
        conditioning_mode="anchor_point",
    )
    model = RoPE3DActionDiT(cfg).eval()
    _activate_zero_init(model)
    obs = _make_anchor_obs(b=2, n=64, seed=23)
    x_t = torch.randn(2, 8, 10)
    t = torch.full((2,), 0.35)
    dp = torch.tensor([1.5, -0.8, 0.15], dtype=torch.float32)

    with torch.inference_mode():
        v0 = model(obs, x_t, t)
        assert float(v0.abs().max()) > 0.05
        for deg in (0.0, 90.0, 180.0):
            rz = _rz(deg)
            obs2 = {
                **obs,
                "p_scene": obs["p_scene"] @ rz.T + dp,
                "n_scene": obs["n_scene"] @ rz.T,
                "anchor_pos": obs["anchor_pos"] @ rz.T + dp,
                "p_ee": obs["p_ee"] @ rz.T + dp,
                "r_ee": torch.einsum("ij,bkjl->bkil", rz, obs["r_ee"]),
            }
            dv = float((v0 - model(obs2, x_t, t)).abs().max())
            assert dv < 1e-5, f"Anchor SE(2)+Z invariance failed at yaw={deg}: {dv}"

        # Perturbing invalid dest slot (batch 0, slot 1) including NaN must have zero effect.
        obs_inv = {**obs, "anchor_pos": obs["anchor_pos"].clone()}
        obs_inv["anchor_pos"][0, 1] = float("nan")
        dv_inv = float((v0[0] - model(obs_inv, x_t, t)[0]).abs().max())
        assert dv_inv < 1e-6, f"Invalid anchor slot leaked: {dv_inv}"

        # Moving valid source slot (batch 0, slot 0) must change output.
        obs_mv = {**obs, "anchor_pos": obs["anchor_pos"].clone()}
        obs_mv["anchor_pos"][0, 0] += 0.12
        dv_mv = float((v0[0] - model(obs_mv, x_t, t)[0]).abs().max())
        assert dv_mv > 1e-3, f"Valid anchor slot had no effect: {dv_mv}"

    # Verify training loss + backward + sampling work cleanly.
    model.train()
    acts = torch.randn(2, 8, 10) * 0.05
    loss, metrics = model(obs, actions=acts)
    assert torch.isfinite(loss) and "pos3" in metrics
    loss.backward()
    assert (
        model.anchor_role_emb is not None
        and model.anchor_role_emb.weight.grad is not None
    )
    model.eval()
    sampled = model.sample_actions(obs, num_steps=4)
    assert sampled.shape == (2, 8, 10) and torch.isfinite(sampled).all()


def test_anchor_point_dataset_t0_static_vs_per_step_and_vlm_query(
    tmp_path: Path,
) -> None:
    """Dataset must sample static t=0 anchors vs per-step anchors and unproject accurately."""
    import evaluations.cross_sim.eval_rope3d_vla_closed_loop as ev
    import evaluations.cross_sim.vlm_point_query as vpq
    import examples.sft.train_rope3d_vla as tr

    n_tok = 20  # 16 wrist + 4 ext
    p_scene = torch.zeros((2, n_tok, 3), dtype=torch.float32)
    p_scene[0, 17] = torch.tensor([0.50, 0.10, 0.05])  # t=0 target on ext
    p_scene[1, 17] = torch.tensor([0.50, 0.10, 0.35])  # t=10 lifted target
    seg_ids = torch.zeros((2, n_tok), dtype=torch.uint8)
    seg_ids[:, 17] = SEG_TARGET
    sh = {
        "p_scene": p_scene,
        "n_scene": torch.zeros((2, n_tok, 3)),
        "log_rho": torch.zeros((2, n_tok, 1)),
        "conf": torch.ones((2, n_tok, 1)),
        "scene_valid": torch.ones((2, n_tok), dtype=torch.bool),
        "seg_ids": seg_ids,
        "p_ee": torch.zeros((2, 1, 3)),
        "r_ee": torch.eye(3).view(1, 1, 3, 3).repeat(2, 1, 1, 1),
        "grip": torch.ones((2, 1, 1)),
        "prev_delta": torch.zeros((2, 1, 9)),
        "obs_axes": torch.zeros((2, 1, 6)),
        "actions": torch.zeros((2, 8, 10)),
        "action_mask": torch.ones((2, 8)),
        "prompt_id": torch.tensor([0, 1], dtype=torch.long),
        "task_group_id": torch.tensor([0, 0], dtype=torch.long),
        "episode_dir": ["/ep/a", "/ep/a"],
        "step_idx": [0, 10],
        "ext_cam": ["ext", "ext"],
    }
    torch.save(sh, tmp_path / "shard_0000.pt")
    torch.save(
        {
            "parsed": [
                {"prompt": "Open the drawer."},
                {"prompt": "Push the drawer closed."},
            ]
        },
        tmp_path / "text_cache.pt",
    )
    mf = {
        "num_samples": 2,
        "num_shards": 1,
        "task_groups": ["drawer"],
        "group_counts": {"drawer": 2},
        "action_horizon": 8,
        "wrist_grid": [4, 4],
        "ext_grid": [2, 2],
        "shards": [{"file": "shard_0000.pt", "group_ids": [0, 0]}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(mf), encoding="utf-8")

    ds_static = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="t0_static",
        anchor_noise_std_m=0.0,
    )
    item_t0 = ds_static[0]
    item_t10 = ds_static[1]
    assert int(item_t0["primitive_id"]) == 3  # open
    assert int(item_t10["primitive_id"]) == 5  # close (not push!)
    assert bool(item_t10["anchor_valid"][0]) and not bool(item_t10["anchor_valid"][1])
    assert torch.allclose(
        item_t10["anchor_pos"][0], torch.tensor([0.50, 0.10, 0.05]), atol=1e-3
    )

    ds_dyn = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="per_step",
        anchor_noise_std_m=0.0,
    )
    assert torch.allclose(
        ds_dyn[1]["anchor_pos"][0], torch.tensor([0.50, 0.10, 0.35]), atol=1e-3
    )

    # Single-pixel 3D unprojection parity with compute_fd_normals_base at pixel center (iu+0.5, iv+0.5)
    from rlinf.models.embodiment.rope3d_vla import (
        compute_fd_normals_base,
        resolve_primitive_id,
    )

    assert resolve_primitive_id("open_loop_pick") == 0
    assert resolve_primitive_id("rim_bowl") == 0
    assert resolve_primitive_id("rim_grasp_pick") == 0
    assert resolve_primitive_id("drawer_open_close") == 3
    assert (
        resolve_primitive_id("drawer_open_close", prompt="Pull open the drawer.") == 3
    )
    assert (
        resolve_primitive_id("drawer_open_close", prompt="Push the drawer closed.") == 5
    )
    assert resolve_primitive_id("push_to_target", prompt="Push the cube.") == 4
    assert vpq.parse_point_0_1000('{"point_2d": [298, 744]}') == (298.0, 744.0)
    assert vpq.parse_point_0_1000('{"x": 420, "y": 310}') == (420.0, 310.0)
    dm = np.full((16, 16), 1.2, dtype=np.float32)
    intr = (12.0, 14.0, 8.0, 7.5)
    c2b = np.eye(4, dtype=np.float32)
    pts_fd, _, _ = compute_fd_normals_base(
        torch.from_numpy(dm), torch.tensor(intr), torch.from_numpy(c2b)
    )
    p3 = vpq.unproject_pixel_to_base(dm, intr, c2b, 5.5, 9.5)
    assert p3 is not None and np.allclose(p3, pts_fd[9, 5].numpy(), atol=1e-5)

    # CLI flags
    targs = tr.parse_args(
        [
            "--shard-dir",
            str(tmp_path),
            "--grounding-mode",
            "anchor_point",
            "--anchor-mode",
            "t0_static",
            "--anchor-noise-std-m",
            "0.012",
        ]
    )
    assert targs.grounding_mode == "anchor_point" and targs.anchor_mode == "t0_static"
    eargs = ev.parse_args(
        [
            "--env",
            "libero",
            "--ckpt",
            "/tmp/c",
            "--grounding-mode",
            "anchor_point",
            "--anchor-source",
            "vllm_point",
            "--vlm-url",
            "http://127.0.0.1:18904",
            "--out-json",
            "/tmp/o.json",
        ]
    )
    assert (
        eargs.grounding_mode == "anchor_point" and eargs.anchor_source == "vllm_point"
    )


def test_v3_minimal_causal_interface_and_semantic_frontier(tmp_path: Path) -> None:
    """Verify v3 Markovian/no-log-rho/local-radius firewalls, K=4 symmetry, and dense-mask arms."""
    import evaluations.cross_sim.eval_rope3d_vla_closed_loop as ev
    import examples.sft.train_rope3d_vla as tr

    # 1. Markovian (use_prev_delta=False) + no_log_rho + local_radius_m=0.30 zero-leak & SE(2)+Z.
    cfg_m = RoPE3DVlaConfig(
        dim=128,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=8,
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        local_radius_m=0.30,
        conditioning_mode="anchor_point",
    )
    model_m = RoPE3DActionDiT(cfg_m).eval()
    _activate_zero_init(model_m)
    obs = _make_anchor_obs(b=2, n=32, seed=31)
    # Place token 0 strictly inside 0.1m of EE and token 1 far away (> 2.0m from EE and anchors).
    obs["p_scene"] = obs["p_scene"].clone()
    obs["p_scene"][:, 0] = obs["p_ee"][:, 0] + 0.05
    obs["p_scene"][:, 1] = obs["p_ee"][:, 0] + 3.0
    x_t, t = torch.randn(2, 8, 10), torch.full((2,), 0.5)
    with torch.inference_mode():
        v0 = model_m(obs, x_t, t)
        obs_pert = {
            **obs,
            "prev_delta": obs["prev_delta"] + 50.0,
            "log_rho": obs["log_rho"] + 25.0,
            "p_scene": obs["p_scene"].clone(),
        }
        obs_pert["p_scene"][:, 1] += 2.5
        dv_leak = float((v0 - model_m(obs_pert, x_t, t)).abs().max())
        assert dv_leak < 1e-6, f"v3 causal firewall leaked: {dv_leak}"

        rz = _rz(90.0)
        dp = torch.tensor([0.8, -0.5, 0.2], dtype=torch.float32)
        obs_se2 = {
            **obs,
            "p_scene": obs["p_scene"] @ rz.T + dp,
            "n_scene": obs["n_scene"] @ rz.T,
            "anchor_pos": obs["anchor_pos"] @ rz.T + dp,
            "p_ee": obs["p_ee"] @ rz.T + dp,
            "r_ee": torch.einsum("ij,bkjl->bkil", rz, obs["r_ee"]),
        }
        dv_se2 = float((v0 - model_m(obs_se2, x_t, t)).abs().max())
        assert dv_se2 < 1e-5, f"v3 local-radius SE(2)+Z invariance failed: {dv_se2}"

    # 2. K=4 points_per_role permutation invariance across points of the same role.
    cfg_k4 = RoPE3DVlaConfig(
        dim=128,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=8,
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        points_per_role=4,
        conditioning_mode="anchor_point",
    )
    model_k4 = RoPE3DActionDiT(cfg_k4).eval()
    _activate_zero_init(model_k4)
    g = torch.Generator().manual_seed(41)
    obs_k4 = {
        **obs,
        "anchor_pos": torch.randn((2, 8, 3), generator=g) * 0.2,
        "anchor_valid": torch.tensor(
            [
                [True, True, True, True, False, False, False, False],
                [True, True, True, True, True, True, True, True],
            ],
            dtype=torch.bool,
        ),
    }
    perm = torch.tensor([2, 0, 3, 1, 6, 4, 7, 5], dtype=torch.long)
    obs_k4_perm = {
        **obs_k4,
        "anchor_pos": obs_k4["anchor_pos"][:, perm],
        "anchor_valid": obs_k4["anchor_valid"][:, perm],
    }
    with torch.inference_mode():
        dv_perm = float(
            (model_k4(obs_k4, x_t, t) - model_k4(obs_k4_perm, x_t, t)).abs().max()
        )
        assert dv_perm < 1e-5, f"K=4 role permutation invariance failed: {dv_perm}"

    # 3. Dense mask arm forward/backward + negative validation.
    cfg_dm = RoPE3DVlaConfig(
        dim=128,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=8,
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        use_dense_mask=True,
        conditioning_mode="anchor_point",
    )
    model_dm = RoPE3DActionDiT(cfg_dm)
    obs_dm = {
        **obs,
        "anchor_valid": torch.zeros((2, 2), dtype=torch.bool),
        "dense_mask": torch.zeros((2, 32, 2), dtype=torch.float32),
    }
    obs_dm["dense_mask"][:, :4, 0] = 1.0
    loss_dm, _ = model_dm(obs_dm, actions=torch.randn(2, 8, 10) * 0.05)
    assert torch.isfinite(loss_dm)
    loss_dm.backward()
    with pytest.raises(ValueError, match="dense_mask"):
        model_dm({**obs_dm, "dense_mask": torch.zeros((2, 32, 3))}, x_t, t)
    with pytest.raises(ValueError, match="points_per_role"):
        RoPE3DVlaConfig(points_per_role=0)
    with pytest.raises(ValueError, match="local_radius_m"):
        RoPE3DVlaConfig(local_radius_m=-0.1)

    # 4. Dataset frontier modes (none, t0_static K=4, t0_static_mask, per_step_mask).
    n_tok = 20
    p_scene = torch.zeros((2, n_tok, 3), dtype=torch.float32)
    for j in range(4):
        p_scene[0, 16 + j] = torch.tensor([0.4 + 0.02 * j, 0.1, 0.05])
        p_scene[1, 16 + j] = torch.tensor([0.4 + 0.02 * j, 0.1, 0.35])
    seg_ids = torch.zeros((2, n_tok), dtype=torch.uint8)
    seg_ids[:, 16:20] = SEG_TARGET
    sh = {
        "p_scene": p_scene,
        "n_scene": torch.zeros((2, n_tok, 3)),
        "log_rho": torch.zeros((2, n_tok, 1)),
        "conf": torch.ones((2, n_tok, 1)),
        "scene_valid": torch.ones((2, n_tok), dtype=torch.bool),
        "seg_ids": seg_ids,
        "p_ee": torch.zeros((2, 1, 3)),
        "r_ee": torch.eye(3).view(1, 1, 3, 3).repeat(2, 1, 1, 1),
        "grip": torch.ones((2, 1, 1)),
        "prev_delta": torch.zeros((2, 1, 9)),
        "obs_axes": torch.zeros((2, 1, 6)),
        "actions": torch.zeros((2, 8, 10)),
        "action_mask": torch.ones((2, 8)),
        "prompt_id": torch.tensor([0, 0], dtype=torch.long),
        "task_group_id": torch.tensor([0, 0], dtype=torch.long),
        "episode_dir": ["/ep/z", "/ep/z"],
        "step_idx": [0, 10],
        "ext_cam": ["ext", "ext"],
    }
    torch.save(sh, tmp_path / "shard_0000.pt")
    torch.save({"parsed": [{"prompt": "Pick up the mug."}]}, tmp_path / "text_cache.pt")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "num_samples": 2,
                "num_shards": 1,
                "task_groups": ["pick"],
                "group_counts": {"pick": 2},
                "action_horizon": 8,
                "wrist_grid": [4, 4],
                "ext_grid": [2, 2],
                "shards": [{"file": "shard_0000.pt", "group_ids": [0, 0]}],
            }
        ),
        encoding="utf-8",
    )
    ds_none = RoPE3DShardDataset(
        tmp_path, grounding_mode="anchor_point", anchor_mode="none"
    )
    assert not bool(ds_none[0]["anchor_valid"].any())
    ds_k4 = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="t0_static",
        points_per_role=4,
        anchor_noise_std_m=0.0,
    )
    it_k4 = ds_k4[1]
    assert it_k4["anchor_pos"].shape == (8, 3)
    assert bool(it_k4["anchor_valid"][:4].all()) and not bool(
        it_k4["anchor_valid"][4:].any()
    )
    ds_sm = RoPE3DShardDataset(
        tmp_path, grounding_mode="anchor_point", anchor_mode="t0_static_mask"
    )
    assert float(ds_sm[0]["dense_mask"][16:20, 0].sum()) == 4.0
    assert float(ds_sm[1]["dense_mask"][16:20, 0].sum()) == 0.0  # lifted 30cm away
    ds_dm = RoPE3DShardDataset(
        tmp_path, grounding_mode="anchor_point", anchor_mode="per_step_mask"
    )
    assert float(ds_dm[1]["dense_mask"][16:20, 0].sum()) == 4.0

    targs = tr.parse_args(
        [
            "--shard-dir",
            str(tmp_path),
            "--grounding-mode",
            "anchor_point",
            "--anchor-mode",
            "t0_static",
            "--points-per-role",
            "4",
            "--no-prev-delta",
            "--no-log-rho",
            "--local-radius-m",
            "0.30",
        ]
    )
    assert (
        targs.no_prev_delta
        and targs.no_log_rho
        and targs.points_per_role == 4
        and targs.local_radius_m == pytest.approx(0.30)
    )
    eargs = ev.parse_args(
        [
            "--env",
            "libero",
            "--ckpt",
            "/tmp/c",
            "--grounding-mode",
            "anchor_point",
            "--anchor-source",
            "oracle_t0",
            "--prev-delta-mode",
            "zero",
            "--anchor-noise-mm",
            "20.0",
            "--counterfactual-swap",
            "--out-json",
            "/tmp/o.json",
        ]
    )
    assert (
        eargs.prev_delta_mode == "zero"
        and eargs.anchor_noise_mm == pytest.approx(20.0)
        and eargs.counterfactual_swap
    )

    # 5. Anchor-only config options must fail fast under visual_firewall mode.
    for kw in (
        {"use_log_rho": False},
        {"use_dense_mask": True},
        {"points_per_role": 4},
        {"local_radius_m": 0.30},
    ):
        with pytest.raises(ValueError, match="Anchor-only options"):
            RoPE3DVlaConfig(conditioning_mode="visual_firewall", **kw)

    # 6. Verify _compute_prev_delta_from_chunk & _compute_measured_prev_delta parity with training.
    from scipy.spatial.transform import Rotation as ScipyRot

    from rlinf.data.datasets.openpi_official.action_space import rotation_to_6d

    p0 = np.array([0.4, -0.1, 0.25], dtype=np.float64)
    r0 = ScipyRot.from_euler("xyz", [0.2, -0.3, 0.5]).as_matrix()
    step_dp = np.array([0.01, -0.005, 0.004], dtype=np.float64)
    step_dr = ScipyRot.from_rotvec(np.array([0.02, -0.01, 0.03])).as_matrix()
    ps = [p0]
    rs = [r0]
    for _ in range(4):
        ps.append(ps[-1] + rs[-1] @ step_dp)
        rs.append(rs[-1] @ step_dr)
    chunk = np.zeros((4, 10), dtype=np.float32)
    for k in range(4):
        chunk[k, :3] = r0.T @ (ps[k + 1] - p0)
        chunk[k, 3:9] = rotation_to_6d(r0.T @ rs[k + 1])
    expected_1step = np.concatenate(
        (rs[4].T @ (ps[4] - ps[3]), rotation_to_6d(rs[4].T @ rs[3]))
    ).astype(np.float32)
    got_pred = ev._compute_prev_delta_from_chunk(chunk, exec_horizon=4)
    assert np.allclose(got_pred, expected_1step, atol=1e-5)
    got_meas = ev._compute_measured_prev_delta(
        p0 + 4.0 * step_dp, r0 @ (step_dr @ step_dr @ step_dr @ step_dr), p0, r0, 4
    )
    expected_rot = rotation_to_6d(
        (r0 @ (step_dr @ step_dr @ step_dr @ step_dr)).T
        @ (r0 @ (step_dr @ step_dr @ step_dr))
    )
    assert np.allclose(got_meas[3:9], expected_rot, atol=1e-5)

    # 7. RoboLab & RoboDojo CLI wiring, depth guards, and view-dict conversion.
    from evaluations.cross_sim import robodojo_env, robolab_env

    for env_name, suite in (
        ("robolab", "PickOrangeObjectTask"),
        ("robodojo", "general_pickup"),
    ):
        rargs = ev.parse_args(
            [
                "--env",
                env_name,
                "--task-suite",
                suite,
                "--ckpt",
                "/tmp/c",
                "--grounding-mode",
                "anchor_point",
                "--anchor-source",
                "vllm_point",
                "--vlm-url",
                "http://127.0.0.1:18904",
                "--out-json",
                "/tmp/o.json",
            ]
        )
        assert rargs.env == env_name and rargs.task_suite == suite

    rl_sess = robolab_env.RoboLabSession("PickOrangeObjectTask", enable_depth=False)
    assert rl_sess.rendering_mode == "performance" and rl_sess.disable_viewport_cam
    with pytest.raises(ValueError, match="enable_depth=True"):
        rl_sess.capture_views({}, need_depth=True)

    rd_sess = robodojo_env.RoboDojoFR3Session(
        "general_pickup", enable_depth=False, target_hw=None
    )
    assert rd_sess.rendering_mode == "performance" and rd_sess.target_hw is None
    with pytest.raises(ValueError, match="enable_depth=True"):
        rd_sess.capture_views(need_depth=True)

    fr = ev._frame_from_view_dict(
        {
            "rgb": np.zeros((16, 24, 3), dtype=np.uint8),
            "depth_m": np.ones((16, 24), dtype=np.float32) * 0.7,
            "intrinsics": (20.0, 20.0, 12.0, 8.0),
            "cam2base_cv": np.eye(4, dtype=np.float64),
        }
    )
    assert fr.rgb.shape == (16, 24, 3) and fr.depth_m is not None
    assert fr.depth_m.shape == (16, 24) and fr.target_mask.shape == (16, 24)

    # Negative validation tests for robolab/robodojo grounding contracts & depth sanitization.
    cfg_anc = RoPE3DVlaConfig(
        dim=64, depth=1, heads=4, text_dim=1, conditioning_mode="anchor_point"
    )
    cfg_vf = RoPE3DVlaConfig(
        dim=64, depth=1, heads=4, text_dim=16, conditioning_mode="visual_firewall"
    )
    for env_n in ("robolab", "robodojo"):
        for bad_src in ("oracle_t0", "t0_static_mask", "per_step_mask"):
            bad_a = ev.parse_args(
                [
                    "--env",
                    env_n,
                    "--ckpt",
                    "/tmp/c",
                    "--grounding-mode",
                    "anchor_point",
                    "--anchor-source",
                    bad_src,
                    "--out-json",
                    "/tmp/o.json",
                ]
            )
            with pytest.raises(ValueError):
                ev._validate_eval_contract(cfg_anc, bad_a)
        bad_vf = ev.parse_args(
            [
                "--env",
                env_n,
                "--ckpt",
                "/tmp/c",
                "--grounding-mode",
                "oracle_role",
                "--out-json",
                "/tmp/o.json",
            ]
        )
        with pytest.raises(ValueError, match="no GT segmentation masks"):
            ev._validate_eval_contract(cfg_vf, bad_vf)

    # Verify NaN/Inf/<=0 sanitization in RoboLabSession.capture_views and missing depth in RoboDojo.
    import types as _types

    raw_d = torch.tensor(
        [[[[float("inf")], [float("nan")], [-0.2], [0.85]]]], dtype=torch.float32
    )
    rl_d = robolab_env.RoboLabSession("PickOrangeObjectTask", enable_depth=True)
    rl_d.capture_camera_views = lambda _obs: (  # type: ignore[method-assign]
        (np.zeros((1, 4, 3), dtype=np.uint8), (1.0, 1.0, 2.0, 0.5), np.eye(4)),
        (np.zeros((1, 4, 3), dtype=np.uint8), (1.0, 1.0, 2.0, 0.5), np.eye(4)),
    )
    fake_sensor = _types.SimpleNamespace(
        data=_types.SimpleNamespace(output={"distance_to_image_plane": raw_d})
    )
    rl_d.env = _types.SimpleNamespace(
        scene=_types.SimpleNamespace(
            sensors={
                robolab_env.ROBOLAB_EXT_CAM_NAME: fake_sensor,
                robolab_env.ROBOLAB_WRIST_CAM_NAME: fake_sensor,
            }
        )
    )
    ext_v, wri_v = rl_d.capture_views({}, need_depth=True)
    assert np.allclose(ext_v["depth_m"], np.array([[0.0, 0.0, 0.0, 0.85]]))
    assert np.allclose(wri_v["depth_m"], np.array([[0.0, 0.0, 0.0, 0.85]]))

    rd_miss = robodojo_env.RoboDojoFR3Session(
        "general_pickup", enable_depth=True, target_hw=None
    )
    rd_miss._root_pose_w = lambda: (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))  # type: ignore[method-assign]
    rd_miss.get_base_link_pose_base = lambda: (np.zeros(3), np.eye(3))  # type: ignore[method-assign]
    fake_xform = _types.SimpleNamespace(
        get_world_pose=lambda: (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    )
    rd_miss.env = _types.SimpleNamespace(
        render=lambda: None,
        get_obs=lambda env_idx=0: {
            "vision": {
                robodojo_env.ROBODOJO_EXT_CAM_NAME: {
                    "color": np.zeros((4, 4, 3), dtype=np.uint8),
                    "intrinsic_matrix": np.eye(3),
                    "depth": None,
                },
                robodojo_env.ROBODOJO_WRIST_CAM_NAME: {
                    "color": np.zeros((4, 4, 3), dtype=np.uint8),
                    "intrinsic_matrix": np.eye(3),
                    "depth": None,
                },
            }
        },
        camera_manager=_types.SimpleNamespace(
            camera_names=[
                [
                    robodojo_env.ROBODOJO_EXT_CAM_NAME,
                    robodojo_env.ROBODOJO_WRIST_CAM_NAME,
                ]
            ],
            cameras_xform=[[fake_xform, fake_xform]],
        ),
    )
    with pytest.raises(RuntimeError, match="Missing depth buffer"):
        rd_miss.capture_views(need_depth=True)


def test_spatial_decay_bounded_geom_registers_invariance_and_grads() -> None:
    """Verify v4 Gaussian/Linear spatial decay, bounded geom, registers, SE(2)+Z, and far-field invariance."""
    # 1. Config round-trip, legacy compatibility, and negative validation checks.
    cfg_g = RoPE3DVlaConfig(
        dim=128,
        depth=3,
        heads=4,
        text_dim=1,
        action_horizon=8,
        conditioning_mode="anchor_point",
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        spatial_decay_mode="gaussian",
        spatial_decay_scales_m=(0.06, 0.12, 0.20, 0.30),
        bounded_geom=True,
        num_registers=4,
    )
    rt = RoPE3DVlaConfig.from_dict(json.loads(json.dumps(cfg_g.to_dict())))
    assert rt == cfg_g
    legacy = RoPE3DVlaConfig.from_dict(
        {
            "dim": 64,
            "depth": 2,
            "heads": 4,
            "text_dim": 1,
            "conditioning_mode": "anchor_point",
            "model_type": "RoPE3DActionDiT",
        }
    )
    assert (
        legacy.spatial_decay_mode == "none"
        and not legacy.bounded_geom
        and legacy.num_registers == 0
    )

    for bad_kw in (
        {"spatial_decay_mode": "bad"},
        {"spatial_decay_mode": "none", "spatial_decay_scales_m": (0.1, 0.2, 0.3, 0.4)},
        {"spatial_decay_mode": "gaussian", "spatial_decay_scales_m": (0.1, 0.2)},
        {
            "spatial_decay_mode": "gaussian",
            "spatial_decay_scales_m": (0.1, 0.0, 0.2, 0.3),
        },
        {"num_registers": -1},
        {"conditioning_mode": "visual_firewall", "bounded_geom": True},
        {"conditioning_mode": "visual_firewall", "num_registers": 2},
        {
            "conditioning_mode": "visual_firewall",
            "spatial_decay_mode": "gaussian",
            "spatial_decay_scales_m": (0.1, 0.2, 0.3, 0.4),
        },
    ):
        base = {
            "dim": 64,
            "depth": 1,
            "heads": 4,
            "text_dim": 16,
            "conditioning_mode": "anchor_point",
        }
        base.update(bad_kw)
        with pytest.raises(ValueError):
            RoPE3DVlaConfig(**base)

    # 2. SE(2)+Z exact equivariance + asymptotic far-field invariance + 2-hop isolation.
    def _anchor_obs(n_near: int = 32, n_far: int = 0) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(29)
        p_near = torch.randn((2, n_near, 3), generator=g) * 0.12
        n_near_v = torch.randn((2, n_near, 3), generator=g)
        n_near_v = n_near_v / n_near_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if n_far > 0:
            p_far = torch.randn((2, n_far, 3), generator=g) * 0.2 + torch.tensor(
                [2.2, -1.5, -0.52]
            )
            n_far_v = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(2, n_far, 3)
            p_sc = torch.cat((p_near, p_far), dim=1)
            n_sc = torch.cat((n_near_v, n_far_v), dim=1)
        else:
            p_sc, n_sc = p_near, n_near_v
        n_tot = n_near + n_far
        angles = torch.tensor([[0.4], [2.1]])
        r_ee = torch.stack(
            [
                torch.stack([_rz(float(a) * 180 / math.pi) for a in row])
                for row in angles
            ]
        )
        anc = torch.zeros((2, 2, 3))
        anc[:, 0] = torch.tensor([[0.15, -0.05, 0.02], [-0.10, 0.12, -0.03]])
        return {
            "p_scene": p_sc,
            "n_scene": n_sc,
            "conf": torch.ones((2, n_tot, 1)),
            "scene_valid": torch.ones((2, n_tot), dtype=torch.bool),
            "anchor_pos": anc,
            "anchor_valid": torch.tensor([[True, False], [True, False]]),
            "primitive_id": torch.tensor([0, 3], dtype=torch.long),
            "p_ee": torch.tensor([[[0.02, -0.01, 0.05]], [[-0.03, 0.04, 0.02]]]),
            "r_ee": r_ee,
            "grip": torch.tensor([[[0.8]], [[0.3]]]),
        }

    for mode in ("gaussian", "linear", "plateau"):
        cfg_m = RoPE3DVlaConfig(
            dim=128,
            depth=3,
            heads=4,
            text_dim=1,
            action_horizon=8,
            conditioning_mode="anchor_point",
            use_obs_axes=False,
            use_prev_delta=False,
            use_log_rho=False,
            spatial_decay_mode=mode,
            spatial_decay_scales_m=(0.06, 0.12, 0.20, 0.30),
            bounded_geom=True,
            num_registers=4,
        )
        model = RoPE3DActionDiT(cfg_m).eval()
        _activate_zero_init(model)
        obs0 = _anchor_obs(n_near=32, n_far=0)
        x_t = torch.randn(2, 8, 10, generator=torch.Generator().manual_seed(5))
        t = torch.full((2,), 0.4)
        dp = torch.tensor([1.3, -0.7, 0.22])
        with torch.inference_mode():
            v0 = model(obs0, x_t, t)
            assert float(v0.abs().max()) > 0.05
            rz = _rz(135.0)
            obs_rot = {
                **obs0,
                "p_scene": obs0["p_scene"] @ rz.T + dp,
                "n_scene": obs0["n_scene"] @ rz.T,
                "anchor_pos": obs0["anchor_pos"] @ rz.T + dp,
                "p_ee": obs0["p_ee"] @ rz.T + dp,
                "r_ee": torch.einsum("ij,bkjl->bkil", rz, obs0["r_ee"]),
            }
            dv = float((v0 - model(obs_rot, x_t, t)).abs().max())
            assert dv < 1e-5, f"SE(2)+Z violated for mode={mode}: max |dv|={dv}"
            if mode in ("gaussian", "plateau"):
                obs_far = _anchor_obs(n_near=32, n_far=64)
                v_far = model(obs_far, x_t, t)
                far_diff = float((v0 - v_far).abs().max())
                assert far_diff < 1e-4, (
                    f"Far-field invariance violated ({mode}): {far_diff}"
                )
                # Verify 2-hop isolation: Prim/Reg queries to Scene keys are strictly -inf.
                ctx = model._encode_ctx(obs_far)
                pos_c, rc, vc, pe, sc_m = ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]
                oh = torch.ones((2, 8), dtype=torch.bool)
                pos_all = torch.cat((pos_c, pe[:, :1].expand(2, 8, 3)), dim=1)
                am = model._build_attn_mask(
                    pos_all,
                    torch.cat((rc, oh), dim=1),
                    torch.cat((vc, oh), dim=1),
                    torch.cat((sc_m, torch.zeros((2, 8), dtype=torch.bool)), dim=1),
                    torch.float32,
                )
                assert am is not None
                ns_q = ~torch.cat((rc, oh), dim=1)[0]
                assert bool(torch.isneginf(am[:, :, ns_q, :96]).all())
                if mode == "plateau":
                    # Inside r <= scale_h, plateau bias must be exact 0.0 (zero near-field penalty).
                    d_mat = torch.cdist(pos_all, pos_all)
                    for hi, sc in enumerate(cfg_m.spatial_decay_scales_m):
                        near_pair = d_mat[:, :32, :32] <= sc - 1e-4
                        assert bool((am[:, hi, :32, :32][near_pair] == 0.0).all())

    # 3. Gradients (fp32 + bf16 CUDA if available) across all ablation configs.
    for kw in (
        {
            "spatial_decay_mode": "gaussian",
            "spatial_decay_scales_m": (0.06, 0.12, 0.20, 0.30),
            "bounded_geom": True,
            "num_registers": 4,
        },
        {
            "spatial_decay_mode": "plateau",
            "spatial_decay_scales_m": (0.10, 0.16, 0.24, 0.36),
            "bounded_geom": True,
            "num_registers": 4,
        },
        {
            "spatial_decay_mode": "linear",
            "spatial_decay_scales_m": (0.06, 0.12, 0.20, 0.30),
            "bounded_geom": True,
            "num_registers": 4,
        },
        {
            "spatial_decay_mode": "none",
            "spatial_decay_scales_m": (),
            "bounded_geom": True,
            "num_registers": 4,
        },
        {
            "spatial_decay_mode": "gaussian",
            "spatial_decay_scales_m": (0.06, 0.12, 0.20, 0.30),
            "bounded_geom": False,
            "num_registers": 0,
        },
    ):
        cfg_t = RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=1,
            action_horizon=8,
            num_t_samples=2,
            conditioning_mode="anchor_point",
            use_obs_axes=False,
            use_prev_delta=False,
            use_log_rho=False,
            **kw,
        )
        m_t = RoPE3DActionDiT(cfg_t)
        obs_t = _anchor_obs(n_near=24, n_far=8)
        loss, _ = m_t.compute_loss(obs_t, torch.randn(2, 8, 10))
        assert torch.isfinite(loss)
        loss.backward()
        for nm, p in m_t.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), (
                    f"Bad grad: {nm}"
                )
        out_s = m_t.sample_actions(obs_t, num_steps=2)
        assert out_s.shape == (2, 8, 10) and torch.isfinite(out_s).all()

    # 4. Edge cases: empty scene_valid, use_rope3d=False, points_per_role=2 + bounded_geom.
    obs_empty = _anchor_obs(n_near=16, n_far=0)
    obs_empty["scene_valid"] = torch.zeros_like(obs_empty["scene_valid"])
    cfg_nr = RoPE3DVlaConfig(
        dim=64,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=8,
        conditioning_mode="anchor_point",
        use_rope3d=False,
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        spatial_decay_mode="gaussian",
        spatial_decay_scales_m=(0.06, 0.12, 0.20, 0.30),
        bounded_geom=True,
        num_registers=4,
    )
    m_nr = RoPE3DActionDiT(cfg_nr)
    loss_e, _ = m_nr.compute_loss(obs_empty, torch.randn(2, 8, 10))
    assert torch.isfinite(loss_e)
    loss_e.backward()

    cfg_kpr = RoPE3DVlaConfig(
        dim=64,
        depth=1,
        heads=4,
        text_dim=1,
        action_horizon=8,
        conditioning_mode="anchor_point",
        points_per_role=2,
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        bounded_geom=True,
        num_registers=2,
    )
    obs_kpr = _anchor_obs(n_near=16, n_far=0)
    obs_kpr["anchor_pos"] = torch.zeros((2, 4, 3))
    obs_kpr["anchor_pos"][:, 0] = 0.1
    obs_kpr["anchor_valid"] = torch.tensor(
        [[True, False, False, False], [True, True, False, False]]
    )
    assert torch.isfinite(
        RoPE3DActionDiT(cfg_kpr).sample_actions(obs_kpr, num_steps=2)
    ).all()

    # 5. CUDA bf16 autocast parity: amask must stay bf16 (no fp32 promotion / HBM blowup).
    if torch.cuda.is_available():
        dev_c = torch.device("cuda:0")
        m_c = RoPE3DActionDiT(cfg_g).to(dev_c)
        obs_c = {k: v.to(dev_c) for k, v in _anchor_obs(n_near=24, n_far=8).items()}
        acts_c = torch.randn(2, 8, 10, device=dev_c)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ctx_c = m_c._encode_ctx(obs_c)
            oh_c = torch.ones((2, 8), device=dev_c, dtype=torch.bool)
            am_c = m_c._build_attn_mask(
                torch.cat((ctx_c[1], ctx_c[4][:, :1].expand(2, 8, 3)), dim=1),
                torch.cat((ctx_c[2], oh_c), dim=1),
                torch.cat((ctx_c[3], oh_c), dim=1),
                torch.cat(
                    (ctx_c[5], torch.zeros((2, 8), device=dev_c, dtype=torch.bool)),
                    dim=1,
                ),
                torch.get_autocast_dtype("cuda"),
            )
            assert am_c is not None and am_c.dtype == torch.bfloat16
            loss_c, _ = m_c.compute_loss(obs_c, acts_c)
        assert torch.isfinite(loss_c)
        loss_c.backward()
        for nm, p in m_c.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), (
                    f"Bad CUDA grad: {nm}"
                )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_c = m_c.sample_actions(obs_c, num_steps=2)
        assert out_c.shape == (2, 8, 10) and torch.isfinite(out_c).all()


def test_dual_center_spatial_decay_preserves_target_and_suppresses_far_field() -> None:
    """Dual-center decay keeps target-near scene geometry crisp from afar while suppressing background."""
    scales = (0.05, 0.10, 0.20, 0.40)
    with pytest.raises(ValueError, match="dual_center_decay"):
        RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=1,
            conditioning_mode="anchor_point",
            spatial_decay_mode="none",
            dual_center_decay=True,
        )
    with pytest.raises(ValueError, match="anchor_point"):
        RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=8,
            conditioning_mode="visual_firewall",
            spatial_decay_mode="linear",
            spatial_decay_scales_m=scales,
            dual_center_decay=True,
        )

    cfg = RoPE3DVlaConfig(
        dim=64,
        depth=2,
        heads=4,
        text_dim=1,
        action_horizon=4,
        conditioning_mode="anchor_point",
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        spatial_decay_mode="linear",
        spatial_decay_scales_m=scales,
        dual_center_decay=True,
        bounded_geom=True,
        num_registers=4,
    )
    model = RoPE3DActionDiT(cfg).eval()
    # EE at origin; anchor 0.50m away on +x; 3 scene tokens:
    #   tok 0: near EE (0.02m from EE, 0.48m from anchor)
    #   tok 1: near target anchor (0.52m from EE, 0.02m from anchor)
    #   tok 2: far floor (0.90m below EE, >1.0m from anchor)
    p_sc = torch.tensor(
        [[[0.02, 0.0, 0.0], [0.52, 0.0, 0.0], [0.0, 0.0, -0.90]]],
        dtype=torch.float32,
    )
    obs = {
        "p_scene": p_sc,
        "n_scene": torch.tensor([[[0.0, 0.0, 1.0]]] * 3).transpose(0, 1),
        "conf": torch.ones((1, 3, 1)),
        "scene_valid": torch.ones((1, 3), dtype=torch.bool),
        "anchor_pos": torch.tensor([[[0.50, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        "anchor_valid": torch.tensor([[True, False]]),
        "primitive_id": torch.zeros((1,), dtype=torch.long),
        "p_ee": torch.zeros((1, 1, 3)),
        "r_ee": torch.eye(3).view(1, 1, 3, 3),
        "grip": torch.zeros((1, 1, 1)),
    }
    ctx = model._encode_ctx(obs)
    c_tok, pos_c, rc, vc, pe, sc_mask, anc_mask = ctx
    h = cfg.action_horizon
    oh = torch.ones((1, h), dtype=torch.bool)
    pos_all = torch.cat((pos_c, pe[:, :1].expand(1, h, 3)), dim=1)
    pos_mask = torch.cat((rc, oh), dim=1)
    vm = torch.cat((vc, oh), dim=1)
    sc_all = torch.cat((sc_mask, torch.zeros((1, h), dtype=torch.bool)), dim=1)
    anc_all = torch.cat((anc_mask, torch.zeros((1, h), dtype=torch.bool)), dim=1)
    am = model._build_attn_mask(
        pos_all, pos_mask, vm, sc_all, torch.float32, anc_all=anc_all
    )
    assert am is not None
    # Action query (last token) -> tok 0 (near EE) AND tok 1 (near anchor, 0.52m from EE) both use d=0.02m!
    act_q = pos_all.shape[1] - 1
    assert torch.allclose(am[0, 0, act_q, 0], torch.tensor(-0.02 / 0.05), atol=1e-4)
    assert torch.allclose(am[0, 0, act_q, 1], torch.tensor(-0.02 / 0.05), atol=1e-4)
    # Action query -> far floor tok 2 stays strongly suppressed (d=0.90m, bias=-18.0 on head 0)
    assert float(am[0, 0, act_q, 2]) < -17.5
    # Scene-to-scene (tok 1 -> tok 2) stays strictly pairwise (>1.0m, zero multi-hop leak!)
    assert float(am[0, 0, 1, 2]) < -20.0
    # Registers -> scene stays -inf
    reg_q = 3 + 1 + 2 + 1
    assert torch.isneginf(am[0, :, reg_q, :3]).all()
    # Edge case: all anchors invalid -> clean finite fallback to pairwise distance
    obs_no_anc = {**obs, "anchor_valid": torch.tensor([[False, False]])}
    out_no_anc = model.sample_actions(obs_no_anc, num_steps=2)
    assert torch.isfinite(out_no_anc).all()
    # CUDA bf16 autocast parity
    if torch.cuda.is_available():
        dev_c = torch.device("cuda:0")
        mc = RoPE3DActionDiT(cfg).to(dev_c)
        oc = {k: v.to(dev_c) for k, v in obs.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_c, _ = mc.compute_loss(oc, torch.randn(1, h, 10, device=dev_c))
        assert torch.isfinite(loss_c)
        loss_c.backward()
        assert torch.isfinite(mc.sample_actions(oc, num_steps=2)).all()


def test_fp32_geometry_guard_under_bf16_autocast_and_fp16_bias() -> None:
    """SE(2)+Z canonicalization, RoPE3D, and spatial bias stay FP32-accurate under BF16/FP16."""
    from rlinf.models.embodiment.rope3d_vla.model import RoPE3D, canonicalize_se2z

    # At 2.0m workspace offset, BF16 ULP is ~15.6mm; 1mm separation must survive canonicalization.
    p_ee = torch.tensor([[[2.0, -1.5, 0.4]]], dtype=torch.float32)
    r_ee = _rz(37.0).view(1, 1, 3, 3)
    p_s = torch.tensor(
        [[[2.050, -1.500, 0.400], [2.051, -1.500, 0.400]]], dtype=torch.float32
    )
    n_s = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    obs_ax = torch.tensor([[0.0, -1.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

    ref = canonicalize_se2z(p_s, n_s, p_ee, r_ee, obs_ax)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        got = canonicalize_se2z(p_s, n_s, p_ee, r_ee, obs_ax)
    for g_t, r_t in zip(got, ref, strict=True):
        assert g_t.dtype == torch.float32
        assert torch.allclose(g_t, r_t, atol=1e-6)
    # 1mm difference preserved exactly in canonical frame
    assert float((got[0][0, 1] - got[0][0, 0]).norm()) == pytest.approx(1e-3, abs=1e-6)

    # RoPE3D.cos_sin under BF16 autocast matches FP32 reference cast to bf16 and resolves 1mm.
    rope = RoPE3D(head_dim=32)
    mask = torch.ones((1, 2), dtype=torch.bool)
    c_ref, s_ref = rope.cos_sin(ref[0], mask, 32, out_dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        c_got, s_got = rope.cos_sin(got[0], mask, 32, out_dtype=torch.bfloat16)
    assert c_got.dtype == torch.bfloat16 and s_got.dtype == torch.bfloat16
    assert torch.equal(c_got, c_ref) and torch.equal(s_got, s_ref)
    assert not torch.equal(c_got[0, 0, 0], c_got[0, 0, 1])

    # Large distances with FP16 target bias dtype must not produce NaN (intermediate math in FP32).
    cfg = RoPE3DVlaConfig(
        dim=64,
        depth=1,
        heads=4,
        text_dim=1,
        conditioning_mode="anchor_point",
        use_obs_axes=False,
        use_prev_delta=False,
        use_log_rho=False,
        spatial_decay_mode="gaussian",
        spatial_decay_scales_m=(0.01, 0.05, 0.1, 0.2),
    )
    model = RoPE3DActionDiT(cfg).eval()
    pos_far = torch.tensor(
        [[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]], dtype=torch.float32
    )
    pm = torch.ones((1, 3), dtype=torch.bool)
    sc = torch.tensor([[True, True, False]])
    am_fp16 = model._build_attn_mask(pos_far, pm, pm, sc, torch.float16)
    assert am_fp16 is not None and am_fp16.dtype == torch.float16
    assert not torch.isnan(am_fp16).any()


def test_stride8_aligned_amask_and_hoisted_decode_parity() -> None:
    """Stride-8 aligned masks, hoisted static decode/sample_actions, and k>1 compute_loss parity."""
    from rlinf.models.embodiment.rope3d_vla.model import _repeat_aligned_mask

    for decay_mode, scales, n_reg in (
        ("none", (), 0),
        ("none", (), 3),
        ("gaussian", (0.06, 0.12, 0.20, 0.30), 3),
        ("plateau", (0.08, 0.16, 0.24, 0.32), 2),
    ):
        cfg = RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=1,
            action_horizon=4,
            num_t_samples=4,
            conditioning_mode="anchor_point",
            use_obs_axes=False,
            use_prev_delta=False,
            use_log_rho=False,
            spatial_decay_mode=decay_mode,
            spatial_decay_scales_m=scales,
            bounded_geom=True,
            num_registers=n_reg,
        )
        model = RoPE3DActionDiT(cfg).eval()
        _activate_zero_init(model)
        # Choose n=17 so total seq length S is intentionally NOT divisible by 8.
        obs = _make_anchor_obs(b=2, n=17, seed=55)
        obs["scene_valid"][0, -2:] = False
        ctx = model._encode_ctx(obs)
        amask, cos, sin = model._prepare_decode_static(ctx, 4, torch.float32)
        s_tot = ctx[0].shape[1] + 4
        assert amask is not None
        assert amask.shape[-1] == s_tot
        assert amask.stride(-2) % 8 == 0
        amask_rep = _repeat_aligned_mask(amask, 4)
        assert amask_rep.shape == (8, amask.shape[1], amask.shape[2], s_tot)
        assert amask_rep.stride(-2) % 8 == 0
        assert torch.equal(amask_rep, amask.repeat_interleave(4, dim=0))

        # Exact parity between hoisted static _decode and unhoisted _decode(static=None).
        x_t = torch.randn(2, 4, 10, generator=torch.Generator().manual_seed(12))
        t = torch.tensor([0.2, 0.7])
        with torch.inference_mode():
            v_unhoisted = model._decode(ctx, x_t, t, static=None)
            v_hoisted = model._decode(ctx, x_t, t, static=(amask, cos, sin))
            assert torch.allclose(v_hoisted, v_unhoisted, atol=1e-6)

            # Exact parity for sample_actions vs manual per-step unhoisted Euler loop.
            noise = torch.randn(2, 4, 10, generator=torch.Generator().manual_seed(13))
            got_act = model.sample_actions(obs, num_steps=4, noise=noise)
            x_ref = noise.clone()
            dt = 0.25
            for i in range(4):
                x_ref = (
                    x_ref
                    + dt
                    * model._decode(
                        ctx, x_ref, torch.full((2,), i * dt), static=None
                    ).float()
                )
            ref_act = x_ref / model.action_scale
            assert torch.allclose(got_act, ref_act, atol=1e-6)

            # Exact parity for compute_loss with k=4 vs unhoisted B*k reference.
            acts = torch.randn(2, 4, 10, generator=torch.Generator().manual_seed(14))
            torch.manual_seed(777)
            loss_got, m_got = model.compute_loss(obs, acts)
            torch.manual_seed(777)
            af = acts.float() * model.action_scale
            k = cfg.num_t_samples
            eps = torch.randn((2, k, 4, 10))
            ti = ((torch.arange(k)[None] + torch.rand((2, k))) / k).reshape(2 * k)
            ae, tv = af[:, None].expand(-1, k, -1, -1), ti.view(2, k, 1, 1)
            xt_ref = ((1 - tv) * eps + tv * ae).reshape(2 * k, 4, 10)
            vgt_ref = (ae - eps).reshape(2 * k, 4, 10)
            ctx_rep = tuple(z.repeat_interleave(k, dim=0) for z in ctx)
            sq_ref = (
                model._decode(ctx_rep, xt_ref, ti, static=None).float() - vgt_ref
            ).pow(2)
            loss_ref = (
                sq_ref[..., :3].mean()
                + sq_ref[..., 3:9].mean()
                + sq_ref[..., 9:10].mean()
            ) / 3.0
            assert torch.allclose(loss_got, loss_ref, atol=1e-6)
            assert torch.allclose(m_got["pos3"], sq_ref[..., :3].mean(), atol=1e-6)


def test_nan_sanitization_and_config_guards() -> None:
    """Invalid scene NaNs must not leak into model or depth lifting; broken configs fail fast."""
    # Config guards
    for bad_kw in (
        {"dim": 16, "heads": 4},  # head_dim=4 < 6
        {"dim": 28, "heads": 4},  # head_dim=7 odd
        {"dim": 64, "heads": 0},  # heads <= 0
        {"dim": 64, "heads": 4, "action_dim": 7, "loss_balance": "subspace"},
        {
            "dim": 64,
            "heads": 4,
            "conditioning_mode": "anchor_point",
            "use_dense_mask": True,
            "local_radius_m": 0.3,
        },
        {
            "dim": 64,
            "heads": 4,
            "conditioning_mode": "anchor_point",
            "use_dense_mask": True,
            "spatial_decay_mode": "linear",
            "spatial_decay_scales_m": (0.1, 0.2, 0.3, 0.4),
            "dual_center_decay": True,
        },
    ):
        with pytest.raises(ValueError):
            RoPE3DVlaConfig(**bad_kw)

    # NaN sanitization in anchor_point and visual_firewall models
    for mode in ("anchor_point", "visual_firewall"):
        cfg = RoPE3DVlaConfig(
            dim=64,
            depth=2,
            heads=4,
            text_dim=16 if mode == "visual_firewall" else 1,
            action_horizon=4,
            conditioning_mode=mode,
            use_obs_axes=False,
        )
        mdl = RoPE3DActionDiT(cfg).eval()
        _activate_zero_init(mdl)
        obs_zero = (
            _make_anchor_obs(b=2, n=16, seed=61)
            if mode == "anchor_point"
            else _make_obs(b=2, n=16, m=6, ke=1, text_dim=16, seed=61)
        )
        obs_zero["scene_valid"] = obs_zero["scene_valid"].clone()
        obs_zero["scene_valid"][0, 0:3] = False
        obs_zero["p_scene"] = obs_zero["p_scene"].clone()
        obs_zero["n_scene"] = obs_zero["n_scene"].clone()
        obs_zero["log_rho"] = obs_zero["log_rho"].clone()
        obs_zero["conf"] = obs_zero["conf"].clone()
        obs_zero["p_scene"][0, 0:3] = 0.0
        obs_zero["n_scene"][0, 0:3] = 0.0
        obs_zero["log_rho"][0, 0:3] = 0.0
        obs_zero["conf"][0, 0:3] = 0.0

        obs_nan = {
            **obs_zero,
            "p_scene": obs_zero["p_scene"].clone(),
            "n_scene": obs_zero["n_scene"].clone(),
            "log_rho": obs_zero["log_rho"].clone(),
            "conf": obs_zero["conf"].clone(),
        }
        obs_nan["p_scene"][0, 0:3] = float("nan")
        obs_nan["n_scene"][0, 0:3] = float("nan")
        obs_nan["log_rho"][0, 0:3] = float("nan")
        obs_nan["conf"][0, 0:3] = float("nan")

        x_t, t = torch.randn(2, 4, 10), torch.full((2,), 0.5)
        with torch.inference_mode():
            v0 = mdl(obs_zero, x_t, t)
            vn = mdl(obs_nan, x_t, t)
        assert torch.isfinite(vn).all()
        assert torch.allclose(v0, vn, atol=1e-6)

    # NaN sanitization in lift_multiview_depth_to_tokens for normals_base & confidences
    d0 = torch.full((16, 16), 0.6, dtype=torch.float32)
    d0[:4, :4] = 0.0  # invalid depth
    nrm = torch.zeros((16, 16, 3), dtype=torch.float32)
    nrm[..., 2] = 1.0
    nrm[:6, :6] = float("nan")
    cnf = torch.ones((16, 16), dtype=torch.float32)
    cnf[:6, :6] = float("nan")
    tk = lift_multiview_depth_to_tokens(
        [d0],
        [torch.eye(4)],
        [torch.tensor([16.0, 16.0, 8.0, 8.0])],
        grid_sizes=((4, 4),),
        normals_base=[nrm],
        confidences=[cnf],
    )
    for k in ("p_scene", "n_scene", "log_rho", "conf"):
        assert torch.isfinite(tk[k]).all(), f"Non-finite {k} from NaN inputs"


def test_sampler_empty_guard_ema_foreach_and_dataset_preload_depth_pool(
    tmp_path: Path,
) -> None:
    """Verify empty sampler guard, WeightEma _foreach_lerp_ parity, shard preload, and depth pool."""
    import examples.sft.train_rope3d_vla as tr

    # 1. TaskBalancedSampler empty guard
    with pytest.raises(ValueError, match="non-empty"):
        TaskBalancedSampler({})
    with pytest.raises(ValueError, match="non-empty"):
        TaskBalancedSampler({0: []})

    # 2. WeightEma vectorized _foreach_lerp_ exact parity (including non-float buffer)
    class _ToyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 4)
            self.register_buffer("step_cnt", torch.tensor(0, dtype=torch.int64))

    torch.manual_seed(9)
    m = _ToyMod()
    ema = tr.WeightEma(m, decay=0.95)
    ref_shadow = {k: v.detach().clone() for k, v in m.state_dict().items()}
    for st in (1, 2, 5, 20):
        with torch.no_grad():
            m.lin.weight.add_(torch.randn_like(m.lin.weight) * 0.1)
            m.lin.bias.add_(torch.randn_like(m.lin.bias) * 0.1)
            m.step_cnt.fill_(st)
        ema.update(m, st)
        d = min(0.95, float(1 + st) / float(10 + st))
        for k, v in m.state_dict().items():
            if ref_shadow[k].is_floating_point():
                ref_shadow[k].lerp_(v.detach(), 1.0 - d)
            else:
                ref_shadow[k].copy_(v.detach())
    for k in ref_shadow:
        assert torch.allclose(ema.shadow[k], ref_shadow[k], atol=1e-7)
    assert int(ema.shadow["step_cnt"].item()) == 20

    # CLI --torch-compile flag defaults False and parses True
    assert tr.parse_args(["--shard-dir", "/tmp/s"]).torch_compile is False
    assert (
        tr.parse_args(["--shard-dir", "/tmp/s", "--torch-compile"]).torch_compile
        is True
    )

    # 3. RoPE3DShardDataset preload_shards parity + depth-cache anchor pool alignment
    n_tok = 20
    p_gt = torch.zeros((2, n_tok, 3), dtype=torch.float16)
    p_gt[:, 17] = torch.tensor([0.50, 0.10, 0.05], dtype=torch.float16)
    p_pred = torch.zeros((2, n_tok, 3), dtype=torch.float16)
    p_pred[0, 17] = torch.tensor([0.62, -0.05, 0.12], dtype=torch.float16)
    p_pred[1, 17] = torch.tensor([0.62, -0.05, 0.30], dtype=torch.float16)
    seg_ids = torch.zeros((2, n_tok), dtype=torch.uint8)
    seg_ids[:, 17] = SEG_TARGET
    sh = {
        "p_scene": p_gt,
        "n_scene": torch.zeros((2, n_tok, 3), dtype=torch.float16),
        "log_rho": torch.zeros((2, n_tok, 1), dtype=torch.float16),
        "conf": torch.ones((2, n_tok, 1), dtype=torch.float16),
        "scene_valid": torch.ones((2, n_tok), dtype=torch.bool),
        "seg_ids": seg_ids,
        "p_ee": torch.zeros((2, 1, 3), dtype=torch.float32),
        "r_ee": torch.eye(3).view(1, 1, 3, 3).repeat(2, 1, 1, 1),
        "grip": torch.ones((2, 1, 1), dtype=torch.float32),
        "prev_delta": torch.zeros((2, 1, 9), dtype=torch.float32),
        "obs_axes": torch.zeros((2, 1, 6), dtype=torch.float32),
        "actions": torch.zeros((2, 8, 10), dtype=torch.float32),
        "action_mask": torch.ones((2, 8), dtype=torch.float32),
        "prompt_id": torch.tensor([0, 1], dtype=torch.long),
        "task_group_id": torch.tensor([0, 0], dtype=torch.long),
        "episode_dir": ["/ep/d", "/ep/d"],
        "step_idx": [0, 10],
        "ext_cam": ["ext", "ext"],
    }
    torch.save(sh, tmp_path / "shard_0000.pt")
    torch.save(
        {"parsed": [{"prompt": "Open the drawer."}, {"prompt": "Close the drawer."}]},
        tmp_path / "text_cache.pt",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "num_samples": 2,
                "num_shards": 1,
                "task_groups": ["drawer"],
                "group_counts": {"drawer": 2},
                "action_horizon": 8,
                "wrist_grid": [4, 4],
                "ext_grid": [2, 2],
                "shards": [{"file": "shard_0000.pt", "group_ids": [0, 0]}],
            }
        ),
        encoding="utf-8",
    )
    dc_dir = tmp_path / "pred_depth"
    dc_dir.mkdir()
    torch.save(
        {
            "p_scene": p_pred,
            "n_scene": sh["n_scene"],
            "log_rho": sh["log_rho"],
            "conf": sh["conf"],
            "scene_valid": sh["scene_valid"],
        },
        dc_dir / "depth_shard_0000.pt",
    )

    ds_pre = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="t0_static",
        anchor_noise_std_m=0.0,
        depth_cache_subdir="pred_depth",
        preload_shards=True,
    )
    ds_lru = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="t0_static",
        anchor_noise_std_m=0.0,
        depth_cache_subdir="pred_depth",
        preload_shards=False,
    )
    assert (dc_dir / "t0_anchor_pool.pt").is_file()
    assert not (tmp_path / "t0_anchor_pool.pt").is_file()
    assert ds_pre._preloaded is not None and len(ds_pre._preloaded) == 1
    assert ds_lru._preloaded is None
    for idx in (0, 1):
        a, b_it = ds_pre[idx], ds_lru[idx]
        for k in a:
            assert torch.equal(a[k], b_it[k]), f"Mismatch on key {k} at idx={idx}"
    # t0_static anchor must match predicted depth t=0 point, NOT GT point
    assert torch.allclose(
        ds_pre[1]["anchor_pos"][0], torch.tensor([0.62, -0.05, 0.12]), atol=1e-3
    )
    assert int(ds_pre[0]["primitive_id"]) == 3 and int(ds_pre[1]["primitive_id"]) == 5

    # per_step anchor must also sample from predicted depth geom_src (not GT sh)
    ds_dyn = RoPE3DShardDataset(
        tmp_path,
        grounding_mode="anchor_point",
        anchor_mode="per_step",
        anchor_noise_std_m=0.0,
        depth_cache_subdir="pred_depth",
    )
    assert torch.allclose(
        ds_dyn[1]["anchor_pos"][0], torch.tensor([0.62, -0.05, 0.30]), atol=1e-3
    )
