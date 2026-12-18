# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the matched-data DP3 3D point-cloud baseline."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluations.cross_sim import eval_rope3d_vla_closed_loop as eval_cl  # noqa: E402
from examples.sft import train_rope3d_vla as train_mod  # noqa: E402
from rlinf.models.embodiment.rope3d_vla.dp3_baseline import (  # noqa: E402
    DP3ActionPolicy,
    DP3Config,
)


def _make_obs(
    b: int = 2,
    n: int = 64,
    num_anchors: int = 2,
    points_per_role: int = 1,
    seed: int = 0,
    with_dense_mask: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ka = num_anchors * points_per_role
    # Random yaw-only + small tilt rotation matrices for EE
    r_raw = torch.randn((b, 1, 3, 3), generator=g)
    q, _ = torch.linalg.qr(r_raw)
    det = torch.linalg.det(q).sign().view(b, 1, 1, 1)
    r_ee = q * det
    sv = torch.ones((b, n), dtype=torch.bool)
    sv[:, -8:] = False
    obs = {
        "p_scene": torch.randn((b, n, 3), generator=g) * 0.4,
        "n_scene": torch.nn.functional.normalize(
            torch.randn((b, n, 3), generator=g), dim=-1
        ),
        "log_rho": torch.randn((b, n, 1), generator=g) * 0.5 - 3.0,
        "conf": torch.rand((b, n, 1), generator=g),
        "scene_valid": sv,
        "anchor_pos": torch.randn((b, ka, 3), generator=g) * 0.3,
        "anchor_valid": torch.ones((b, ka), dtype=torch.bool),
        "primitive_id": torch.arange(b, dtype=torch.long) % 6,
        "p_ee": torch.randn((b, 1, 3), generator=g) * 0.3,
        "r_ee": r_ee,
        "grip": torch.rand((b, 1, 1), generator=g),
    }
    if with_dense_mask:
        obs["dense_mask"] = (torch.rand((b, n, num_anchors), generator=g) > 0.8).float()
    return obs


def _small_cfg(**overrides: object) -> DP3Config:
    kw: dict[str, object] = {
        "point_dims": (32, 64, 64),
        "point_out_dim": 32,
        "cond_dim": 16,
        "time_dim": 32,
        "down_dims": (32, 64, 96),
        "n_groups": 8,
    }
    kw.update(overrides)
    return DP3Config(**kw)  # type: ignore[arg-type]


def test_default_param_count_matched_capacity() -> None:
    model = DP3ActionPolicy(DP3Config())
    n_params = sum(p.numel() for p in model.parameters())
    assert 30_000_000 <= n_params <= 52_000_000, f"Unexpected params: {n_params:,}"


@pytest.mark.parametrize("bounded_geom", [True, False])
@pytest.mark.parametrize("use_log_rho", [False, True])
def test_forward_loss_and_backward(bounded_geom: bool, use_log_rho: bool) -> None:
    cfg = _small_cfg(bounded_geom=bounded_geom, use_log_rho=use_log_rho)
    model = DP3ActionPolicy(cfg)
    obs = _make_obs(b=2, n=48)
    x_t = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    t = torch.rand(2)

    vel = model(obs, x_t, t)
    assert isinstance(vel, torch.Tensor)
    assert vel.shape == (2, cfg.action_horizon, cfg.action_dim)
    assert torch.isfinite(vel).all()

    actions = torch.randn(2, cfg.action_horizon, cfg.action_dim) * 0.05
    action_mask = torch.ones(2, cfg.action_horizon)
    loss, metrics = model.compute_loss(obs, actions, action_mask=action_mask)
    assert torch.isfinite(loss)
    assert set(metrics.keys()) == {"loss", "pos3", "rot6", "grip1"}
    assert all(torch.isfinite(v) for v in metrics.values())

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads if g is not None)


def test_sample_actions_shape_and_variants() -> None:
    cfg = _small_cfg(points_per_role=3, use_dense_mask=True, local_radius_m=0.8)
    model = DP3ActionPolicy(cfg).eval()
    obs = _make_obs(b=2, n=48, points_per_role=3, with_dense_mask=True)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    a1 = model.sample_actions(obs, num_steps=10, noise=noise)
    a2 = model.sample_actions(obs, num_steps=10, noise=noise)
    assert a1.shape == (2, cfg.action_horizon, cfg.action_dim)
    assert torch.isfinite(a1).all()
    assert torch.equal(a1, a2)


def test_zero_history_markov_and_se2z_invariance() -> None:
    model = DP3ActionPolicy(_small_cfg()).eval()
    # Non-zero head weights so output actually depends on conditioning.
    torch.nn.init.normal_(model.unet.out[-1].weight, std=0.05)
    obs = _make_obs(b=2, n=48, seed=7)
    x_t = torch.randn(2, 8, 10)
    t = torch.tensor([0.25, 0.75])

    out_base = model(obs, x_t, t)
    obs_extra = {
        **obs,
        "prev_delta": torch.randn(2, 1, 9) * 50.0,
        "obs_axes": torch.randn(2, 1, 6) * 50.0,
    }
    assert torch.equal(out_base, model(obs_extra, x_t, t))

    # Apply SE(2)+Z rigid transform (yaw rotation + 3D translation).
    yaw = 1.13
    c, s = math.cos(yaw), math.sin(yaw)
    rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    shift = torch.tensor([0.7, -0.4, 0.25])
    obs_rot = {
        **obs,
        "p_scene": obs["p_scene"] @ rz.T + shift,
        "n_scene": obs["n_scene"] @ rz.T,
        "anchor_pos": obs["anchor_pos"] @ rz.T + shift,
        "p_ee": obs["p_ee"] @ rz.T + shift,
        "r_ee": rz @ obs["r_ee"],
    }
    out_rot = model(obs_rot, x_t, t)
    assert torch.allclose(out_base, out_rot, atol=1e-5, rtol=1e-5)


def test_invalid_point_and_anchor_mask_invariance() -> None:
    model = DP3ActionPolicy(_small_cfg()).eval()
    torch.nn.init.normal_(model.unet.out[-1].weight, std=0.05)
    obs = _make_obs(b=2, n=48, seed=11)
    obs["anchor_valid"][0, 1] = False
    x_t = torch.randn(2, 8, 10)
    t = torch.tensor([0.3, 0.6])
    out_clean = model(obs, x_t, t)

    obs_dirty = {k: v.clone() for k, v in obs.items()}
    inv = ~obs_dirty["scene_valid"]
    obs_dirty["p_scene"][inv] = float("nan")
    obs_dirty["n_scene"][inv] = 1e6
    obs_dirty["conf"][inv] = float("inf")
    obs_dirty["anchor_pos"][0, 1] = float("nan")

    out_dirty = model(obs_dirty, x_t, t)
    assert torch.equal(out_clean, out_dirty)

    model.train()
    loss, _ = model.compute_loss(obs_dirty, torch.randn(2, 8, 10) * 0.02)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_all_invalid_points_guard() -> None:
    model = DP3ActionPolicy(_small_cfg())
    torch.nn.init.normal_(model.unet.out[-1].weight, std=0.05)
    obs = _make_obs(b=2, n=32, seed=19)
    obs["scene_valid"].zero_()
    obs["p_scene"].fill_(float("nan"))

    vel = model(obs, torch.randn(2, 8, 10), torch.tensor([0.2, 0.8]))
    assert vel.shape == (2, 8, 10) and torch.isfinite(vel).all()

    actions = model.sample_actions(obs, num_steps=4)
    assert actions.shape == (2, 8, 10) and torch.isfinite(actions).all()

    loss, _ = model.compute_loss(obs, torch.randn(2, 8, 10) * 0.02)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_config_checkpoint_and_eval_dispatch_roundtrip(tmp_path: Path) -> None:
    cfg = _small_cfg(bounded_geom=True, use_log_rho=False, points_per_role=1)
    d = cfg.to_dict()
    assert d["model_type"] == "DP3ActionPolicy"
    assert DP3Config.from_dict(d) == cfg

    model = DP3ActionPolicy(cfg).eval()
    torch.nn.init.normal_(model.unet.out[-1].weight, std=0.05)
    step_dir = train_mod.save_checkpoint(
        tmp_path, 100, model, cfg, grounding_mode="anchor_point"
    )
    saved_cfg = json.loads((step_dir / "actor" / "config.json").read_text("utf-8"))
    marker = json.loads((step_dir / "CHECKPOINT_COMPLETE.json").read_text("utf-8"))
    assert saved_cfg["model_type"] == "DP3ActionPolicy"
    assert marker["model_type"] == "DP3ActionPolicy"

    # Verify CLI --arch dp3 parsing
    parsed = train_mod.parse_args(
        ["--shard-dir", str(tmp_path), "--arch", "dp3", "--output-dir", str(tmp_path)]
    )
    assert parsed.arch == "dp3"

    # Verify closed-loop evaluator dispatches DP3ActionPolicy from checkpoint config.json
    eval_args = argparse.Namespace(
        ckpt=str(step_dir),
        device="cpu",
        precision="fp32",
        grounding_mode="anchor_point",
        anchor_source="oracle_t0",
        env="mujoco",
        libero_eval_mode="pick",
        depth_source="gt",
        depth_ckpt=None,
        dinov2_model_path=None,
        vlm_head_profile=None,
        vlm_model_path=None,
        vlm_url=None,
        mask_non_overlap=False,
    )
    agent = eval_cl.RoPE3DClosedLoopAgent(eval_args)
    assert isinstance(agent.model, DP3ActionPolicy)
    assert agent.is_anchor_model is True

    obs = _make_obs(b=1, n=32, seed=23)
    noise = torch.randn(1, 8, 10)
    assert torch.equal(
        model.sample_actions(obs, num_steps=4, noise=noise),
        agent.model.sample_actions(obs, num_steps=4, noise=noise),
    )

    bad_args = argparse.Namespace(
        **{**vars(eval_args), "grounding_mode": "oracle_role"}
    )
    with pytest.raises(ValueError, match="conditioning_mode"):
        eval_cl._validate_eval_contract(cfg, bad_args)


def test_config_validation_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="conditioning_mode"):
        DP3Config(conditioning_mode="visual_firewall")
    with pytest.raises(ValueError, match="action_horizon"):
        DP3Config(action_horizon=6, down_dims=(32, 64, 96))
    with pytest.raises(ValueError, match="kernel_size"):
        DP3Config(kernel_size=4)
    with pytest.raises(ValueError, match="n_groups"):
        DP3Config(down_dims=(30, 64, 96), n_groups=8)
