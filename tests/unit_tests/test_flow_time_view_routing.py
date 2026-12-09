# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Flow-Time View Routing (FT-VR) training and inference."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from evaluations.vla_sim.policy import VlaSimPolicy, normalize_flow_time_wrist_route
from rlinf.models.embodiment.openpi.car_drop import (
    CARDropConfig,
    build_car_drop_config,
)
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import Observation
from rlinf.models.embodiment.openpi.pi0 import Pi0, PrefixTokenLayout
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config


def _has_cuda_fa2() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401

        return True
    except Exception:
        return False


requires_cuda_fa2 = pytest.mark.skipif(
    not _has_cuda_fa2(), reason="Requires CUDA and flash_attn"
)


class _TinyPatchImgEncoder(torch.nn.Module):
    """Fast deterministic image encoder emitting ``num_patches`` tokens per view."""

    def __init__(self, embed_dim: int, num_patches: int = 4):
        super().__init__()
        self.num_patches = num_patches
        self.proj = torch.nn.Linear(3, embed_dim)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, None]:
        flat = images.reshape(images.shape[0], self.num_patches, -1, 3).mean(dim=2)
        return self.proj(flat.to(self.proj.weight.dtype)), None


def _build_tiny_pi0(
    *,
    car_drop_cfg: CARDropConfig | None = None,
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"),
    num_patches: int = 4,
    depth: int | None = None,
    dtype: str = "float32",
    attention_backend: str = "eager",
    device: str = "cpu",
    seed: int = 123,
) -> Pi0:
    torch.manual_seed(seed)
    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        max_token_len=6,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype=dtype,
        attention_backend=attention_backend,
    )
    model = Pi0(pi0_cfg, car_drop_cfg=car_drop_cfg)
    if depth is not None:
        cfg_p = gemma.Config(
            width=64,
            depth=depth,
            mlp_dim=128,
            num_heads=4,
            num_kv_heads=1,
            head_dim=16,
        )
        cfg_s = gemma.Config(
            width=32,
            depth=depth,
            mlp_dim=64,
            num_heads=4,
            num_kv_heads=1,
            head_dim=16,
        )
        model.llm = gemma.Module(
            configs=[cfg_p, cfg_s],
            embed_dtype=dtype,
            adarms=[False, True],
            use_gradient_checkpointing=False,
        )
        model.action_in_proj = torch.nn.Linear(8, 32)
        model.time_mlp_in = torch.nn.Linear(32, 32)
        model.time_mlp_out = torch.nn.Linear(32, 32)
        model.action_out_proj = torch.nn.Linear(32, 8)
    model.img = _TinyPatchImgEncoder(embed_dim=64, num_patches=num_patches)
    model.image_keys = image_keys
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "ada_modulation" in name:
                param.normal_(mean=0.0, std=0.2)
    model = model.to(device)
    if dtype == "bfloat16":
        model.to_bfloat16_for_selected_params("bfloat16")
    return model


def _make_tiny_obs(
    batch_size: int = 2,
    *,
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"),
    inactive_keys: tuple[str, ...] = (),
    prompt_len: int = 6,
    valid_prompt_len: int = 4,
    action_dim: int = 8,
    device: str = "cpu",
    seed: int = 42,
) -> Observation:
    gen = torch.Generator().manual_seed(seed)
    images = {
        k: (torch.rand((batch_size, 8, 8, 3), generator=gen) * 2.0 - 1.0).to(device)
        for k in image_keys
    }
    image_masks = {
        k: torch.full(
            (batch_size,),
            k not in inactive_keys,
            dtype=torch.bool,
            device=device,
        )
        for k in image_keys
    }
    prompt = torch.randint(1, 50, (batch_size, prompt_len), generator=gen).to(device)
    prompt_mask = torch.zeros((batch_size, prompt_len), dtype=torch.bool, device=device)
    prompt_mask[:, :valid_prompt_len] = True
    state = torch.randn((batch_size, action_dim), generator=gen).to(device)
    return Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=prompt,
        tokenized_prompt_mask=prompt_mask,
    )


# ---------------------------------------------------------------------------
# 1. Config Validation
# ---------------------------------------------------------------------------


def test_car_drop_config_flow_time_validation():
    # Default config
    cfg_default = build_car_drop_config(OmegaConf.create({}))
    assert cfg_default.flow_time_wrist_drop_mode == "none"
    assert cfg_default.flow_time_wrist_drop_tau == pytest.approx(0.6303)
    assert not cfg_default.wrist_drop_enabled

    # Valid high_t / low_t / case normalization / None mode
    cfg_hi = build_car_drop_config(
        OmegaConf.create(
            {
                "flow_time_wrist_drop_mode": " HIGH_T ",
                "flow_time_wrist_drop_tau": 0.6303,
            }
        )
    )
    assert cfg_hi.flow_time_wrist_drop_mode == "high_t"
    assert cfg_hi.wrist_drop_enabled

    cfg_lo = build_car_drop_config(
        OmegaConf.create(
            {"flow_time_wrist_drop_mode": "low_t", "flow_time_wrist_drop_tau": 0.5}
        )
    )
    assert cfg_lo.flow_time_wrist_drop_mode == "low_t"
    assert cfg_lo.flow_time_wrist_drop_tau == pytest.approx(0.5)
    assert cfg_lo.wrist_drop_enabled

    cfg_none = build_car_drop_config(
        OmegaConf.create({"flow_time_wrist_drop_mode": None})
    )
    assert cfg_none.flow_time_wrist_drop_mode == "none"

    # Direct dataclass construction keeps backward compat with test_models.py:3529
    direct_p1 = CARDropConfig(wrist_token_drop_prob=1.0)
    assert direct_p1.wrist_drop_enabled

    # Invalid mode values (including bool, empty, unknown)
    for bad_mode in (True, False, "", "mid_t", 123):
        with pytest.raises(ValueError, match="flow_time_wrist_drop_mode"):
            build_car_drop_config(
                OmegaConf.create({"flow_time_wrist_drop_mode": bad_mode})
            )

    # Invalid tau values (bool, None, NaN, +/-inf, non-numeric)
    for bad_tau in (
        True,
        False,
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        "abc",
    ):
        with pytest.raises(ValueError, match="flow_time_wrist_drop_tau"):
            build_car_drop_config(
                OmegaConf.create({"flow_time_wrist_drop_tau": bad_tau})
            )

    # Out-of-range tau when active
    for bad_tau in (0.0, -0.2, 1.0, 1.5):
        with pytest.raises(ValueError, match="flow_time_wrist_drop_tau"):
            build_car_drop_config(
                OmegaConf.create(
                    {
                        "flow_time_wrist_drop_mode": "high_t",
                        "flow_time_wrist_drop_tau": bad_tau,
                    }
                )
            )

    # Mutual exclusion with wrist_token_drop_prob > 0
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_car_drop_config(
            OmegaConf.create(
                {
                    "wrist_token_drop_prob": 0.5,
                    "flow_time_wrist_drop_mode": "high_t",
                }
            )
        )


# ---------------------------------------------------------------------------
# 2. Mask, Metric, Guard, and Stale-Clearing Semantics
# ---------------------------------------------------------------------------


def test_resolve_wrist_drop_mask_modes_guards_and_metrics():
    model = _build_tiny_pi0(
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode="high_t",
            flow_time_wrist_drop_tau=0.6303,
        )
    )
    model.train()

    layout = PrefixTokenLayout(
        image_slices={
            "base_0_rgb": slice(0, 4),
            "left_wrist_0_rgb": slice(4, 8),
        },
        wrist_slices=(slice(4, 8),),
        ext_slices=(slice(0, 4),),
        lang_slice=slice(8, 12),
        prefix_len=12,
    )
    prefix_mask = torch.ones((4, 12), dtype=torch.bool)
    # Include exact boundary tau == 0.6303
    time = torch.tensor([0.85, 0.6303, 0.6302, 0.20], dtype=torch.float32)

    # high_t: drops t >= tau -> samples 0, 1 dropped; 2, 3 kept
    mask_hi = model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=time)
    assert mask_hi is not None
    assert not mask_hi[0, 4:8].any()
    assert not mask_hi[1, 4:8].any()
    assert mask_hi[2, 4:8].all()
    assert mask_hi[3, 4:8].all()
    assert mask_hi[:, 0:4].all()
    assert model._last_wrist_drop_metrics is not None
    assert model._last_wrist_drop_metrics["wrist_drop_frac"].ndim == 0
    assert not model._last_wrist_drop_metrics["wrist_drop_frac"].requires_grad
    assert model._last_wrist_drop_metrics["wrist_drop_frac"].item() == pytest.approx(
        0.5
    )
    assert model._last_wrist_drop_metrics["wrist_drop_t_mean"].item() == pytest.approx(
        (0.85 + 0.6303) / 2.0, abs=1e-5
    )

    # low_t: drops t < tau -> samples 2, 3 dropped; 0, 1 kept (boundary tau is kept!)
    model.car_drop_cfg = CARDropConfig(
        flow_time_wrist_drop_mode="low_t",
        flow_time_wrist_drop_tau=0.6303,
    )
    mask_lo = model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=time)
    assert mask_lo is not None
    assert mask_lo[0, 4:8].all()
    assert mask_lo[1, 4:8].all()
    assert not mask_lo[2, 4:8].any()
    assert not mask_lo[3, 4:8].any()
    assert model._last_wrist_drop_metrics is not None
    assert model._last_wrist_drop_metrics["wrist_drop_frac"].item() == pytest.approx(
        0.5
    )
    assert model._last_wrist_drop_metrics["wrist_drop_t_mean"].item() == pytest.approx(
        (0.6302 + 0.20) / 2.0, abs=1e-5
    )

    # has_ext=False guard: sample 2 loses ext view -> must NOT drop its wrist view
    prefix_no_ext_2 = prefix_mask.clone()
    prefix_no_ext_2[2, 0:4] = False
    mask_guarded = model._resolve_wrist_drop_mask(
        prefix_no_ext_2, layout, train=True, time=time
    )
    assert mask_guarded is not None
    assert mask_guarded[2, 4:8].all()
    assert not mask_guarded[3, 4:8].any()
    assert model._last_wrist_drop_metrics["wrist_drop_frac"].item() == pytest.approx(
        0.25
    )

    # Empty ext_slices guard: no sample may drop wrist
    layout_no_ext = PrefixTokenLayout(
        image_slices={"left_wrist_0_rgb": slice(0, 4)},
        wrist_slices=(slice(0, 4),),
        ext_slices=(),
        lang_slice=slice(4, 8),
        prefix_len=8,
    )
    mask_empty_ext = model._resolve_wrist_drop_mask(
        torch.ones((4, 8), dtype=torch.bool),
        layout_no_ext,
        train=True,
        time=time,
    )
    assert mask_empty_ext is not None
    assert mask_empty_ext[:, 0:4].all()
    assert model._last_wrist_drop_metrics["wrist_drop_frac"].item() == pytest.approx(
        0.0
    )
    assert model._last_wrist_drop_metrics["wrist_drop_t_mean"].item() == pytest.approx(
        0.0
    )

    # Stale metric clearing when wrist_slices is empty
    assert model._last_wrist_drop_metrics is not None
    layout_no_wrist = PrefixTokenLayout(
        image_slices={"base_0_rgb": slice(0, 4)},
        wrist_slices=(),
        ext_slices=(slice(0, 4),),
        lang_slice=slice(4, 8),
        prefix_len=8,
    )
    assert (
        model._resolve_wrist_drop_mask(
            torch.ones((4, 8), dtype=torch.bool),
            layout_no_wrist,
            train=True,
            time=time,
        )
        is None
    )
    assert model._last_wrist_drop_metrics is None

    # const_drop mode with and without time
    model.car_drop_cfg = CARDropConfig(wrist_token_drop_prob=0.5)
    gen = torch.Generator().manual_seed(7)
    mask_const = model._resolve_wrist_drop_mask(
        prefix_mask, layout, train=True, rng=gen, time=time
    )
    assert mask_const is not None
    assert "wrist_drop_frac" in model._last_wrist_drop_metrics
    assert "wrist_drop_t_mean" in model._last_wrist_drop_metrics

    gen2 = torch.Generator().manual_seed(7)
    model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, rng=gen2, time=None)
    assert model._last_wrist_drop_metrics is not None
    assert "wrist_drop_frac" in model._last_wrist_drop_metrics
    assert "wrist_drop_t_mean" not in model._last_wrist_drop_metrics

    # train=False and model.eval() must be no-op and clear stale metrics
    assert (
        model._resolve_wrist_drop_mask(prefix_mask, layout, train=False, time=time)
        is None
    )
    assert model._last_wrist_drop_metrics is None

    model.car_drop_cfg = CARDropConfig(flow_time_wrist_drop_mode="high_t")
    model.eval()
    assert (
        model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=time)
        is None
    )
    assert model._last_wrist_drop_metrics is None

    # Explicit drop_wrist keeps highest priority even in eval()
    explicit = model._resolve_wrist_drop_mask(
        prefix_mask,
        layout,
        train=False,
        drop_wrist=torch.tensor([True, False, True, False]),
    )
    assert explicit is not None
    assert not explicit[0, 4:8].any()
    assert explicit[1, 4:8].all()
    assert not explicit[2, 4:8].any()
    assert explicit[3, 4:8].all()
    assert model._last_wrist_drop_metrics is None

    # Stub SimpleNamespace compatibility (no flow_time_* attrs)
    model.train()
    model.car_drop_cfg = SimpleNamespace(wrist_token_drop_prob=0.0)
    assert (
        model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=time)
        is None
    )

    # Validation errors on bad mode / missing time / bad time shape
    model.car_drop_cfg = CARDropConfig(flow_time_wrist_drop_mode="bad_mode")
    with pytest.raises(ValueError, match="flow_time_wrist_drop_mode"):
        model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=time)

    model.car_drop_cfg = CARDropConfig(flow_time_wrist_drop_mode="high_t")
    with pytest.raises(ValueError, match="requires a non-None time"):
        model._resolve_wrist_drop_mask(prefix_mask, layout, train=True, time=None)
    with pytest.raises(ValueError, match="Expected time shape"):
        model._resolve_wrist_drop_mask(
            prefix_mask, layout, train=True, time=torch.ones((2,))
        )


def test_sft_forward_reports_wrist_drop_metrics_only_when_training():
    model = _build_tiny_pi0(
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode="high_t",
            flow_time_wrist_drop_tau=0.6303,
        )
    )
    obs = _make_tiny_obs(batch_size=2)
    actions = torch.randn(2, 4, 8)
    time = torch.tensor([0.9, 0.2], dtype=torch.float32)

    model.train()
    out_train = model.sft_forward(
        {"observation": obs, "actions": actions},
        train=True,
        time=time,
        return_loss_statistics=True,
    )
    assert isinstance(out_train, dict)
    assert out_train["wrist_drop_frac"].item() == pytest.approx(0.5)
    assert out_train["wrist_drop_t_mean"].item() == pytest.approx(0.9, abs=1e-5)

    out_eval = model.sft_forward(
        {"observation": obs, "actions": actions},
        train=False,
        time=time,
        return_loss_statistics=True,
    )
    assert isinstance(out_eval, dict)
    assert "wrist_drop_frac" not in out_eval
    assert "wrist_drop_t_mean" not in out_eval


# ---------------------------------------------------------------------------
# 3. Empirical Beta(1.5, 1.0) Median Split Verification
# ---------------------------------------------------------------------------


def test_beta_1_5_1_0_median_tau_0_6303_yields_50_percent_drop_rate():
    torch.manual_seed(20261205)
    n = 200_000
    t_raw = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((n,))
    t = t_raw * 0.999 + 0.001
    tau = 0.6303
    hi_rate = (t >= tau).float().mean().item()
    lo_rate = (t < tau).float().mean().item()
    assert abs(hi_rate - 0.50) < 0.01, f"Expected ~0.50, got {hi_rate}"
    assert abs(lo_rate - 0.50) < 0.01, f"Expected ~0.50, got {lo_rate}"


# ---------------------------------------------------------------------------
# 4. Gradient Seam Proofs (Depth=1 Unfrozen & Multi-Layer Frozen-Prefix KV)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["high_t", "low_t"])
def test_gradient_seam_depth1_unfrozen_eager(mode: str):
    """Depth=1 unfrozen Pi0: dropped sample wrist prefix grad is identically 0.0."""
    model = _build_tiny_pi0(
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode=mode,
            flow_time_wrist_drop_tau=0.6303,
        ),
        depth=1,
        dtype="float32",
        attention_backend="eager",
    )
    model.train()

    obs = _make_tiny_obs(batch_size=2, inactive_keys=("base_1_rgb",))
    actions = torch.randn(2, 4, 8)
    noise = torch.randn(2, 4, 8)
    time = torch.tensor([0.85, 0.25], dtype=torch.float32)

    captured: dict[str, torch.Tensor | PrefixTokenLayout] = {}
    orig_embed = model.embed_prefix_with_layout

    def _capturing_embed(o):
        toks, mask, layout = orig_embed(o)
        toks.retain_grad()
        captured["tokens"] = toks
        captured["layout"] = layout
        return toks, mask, layout

    model.embed_prefix_with_layout = _capturing_embed  # type: ignore[method-assign]
    loss = model.compute_loss(obs, actions, train=True, noise=noise, time=time)
    loss.sum().backward()

    toks = captured["tokens"]
    layout = captured["layout"]
    assert isinstance(toks, torch.Tensor) and toks.grad is not None
    assert isinstance(layout, PrefixTokenLayout)
    ext_sl = layout.image_slices["base_0_rgb"]
    wrist_sl = layout.image_slices["left_wrist_0_rgb"]

    dropped_idx = 0 if mode == "high_t" else 1
    kept_idx = 1 - dropped_idx

    # Dropped sample: zero wrist grad, non-zero ext grad
    assert toks.grad[dropped_idx, wrist_sl].abs().max().item() == 0.0
    assert toks.grad[dropped_idx, ext_sl].abs().max().item() > 0.0
    # Kept sample: both wrist and ext grads non-zero
    assert toks.grad[kept_idx, wrist_sl].abs().max().item() > 0.0
    assert toks.grad[kept_idx, ext_sl].abs().max().item() > 0.0


@requires_cuda_fa2
@pytest.mark.parametrize("mode", ["high_t", "low_t"])
def test_gradient_seam_depth1_unfrozen_packed_fa2_cuda(mode: str):
    """Depth=1 unfrozen Pi0 on CUDA packed FA2: dropped sample wrist grad is 0.0."""
    model = _build_tiny_pi0(
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode=mode,
            flow_time_wrist_drop_tau=0.6303,
        ),
        depth=1,
        dtype="bfloat16",
        attention_backend="flash_attention_2",
        device="cuda",
    )
    model.train()

    # Include inactive camera + trailing prompt padding so packed FA2 path is active!
    obs = _make_tiny_obs(
        batch_size=2,
        inactive_keys=("base_1_rgb",),
        prompt_len=6,
        valid_prompt_len=4,
        device="cuda",
    )
    actions = torch.randn(2, 4, 8, device="cuda")
    noise = torch.randn(2, 4, 8, device="cuda")
    time = torch.tensor([0.85, 0.25], dtype=torch.float32, device="cuda")

    captured: dict[str, torch.Tensor | PrefixTokenLayout] = {}
    orig_embed = model.embed_prefix_with_layout

    def _capturing_embed(o):
        toks, mask, layout = orig_embed(o)
        toks.retain_grad()
        captured["tokens"] = toks
        captured["layout"] = layout
        return toks, mask, layout

    model.embed_prefix_with_layout = _capturing_embed  # type: ignore[method-assign]
    loss = model.compute_loss(obs, actions, train=True, noise=noise, time=time)
    loss.sum().backward()

    toks = captured["tokens"]
    layout = captured["layout"]
    assert isinstance(toks, torch.Tensor) and toks.grad is not None
    assert isinstance(layout, PrefixTokenLayout)
    ext_sl = layout.image_slices["base_0_rgb"]
    wrist_sl = layout.image_slices["left_wrist_0_rgb"]

    dropped_idx = 0 if mode == "high_t" else 1
    kept_idx = 1 - dropped_idx

    assert toks.grad[dropped_idx, wrist_sl].abs().max().item() == 0.0
    assert toks.grad[dropped_idx, ext_sl].abs().max().item() > 0.0
    assert toks.grad[kept_idx, wrist_sl].abs().max().item() > 0.0
    assert toks.grad[kept_idx, ext_sl].abs().max().item() > 0.0


@pytest.mark.parametrize("mode", ["high_t", "low_t"])
def test_gradient_seam_multilayer_frozen_prefix_kv_cache(mode: str):
    """Multi-layer frozen-prefix KV cache: wrist KV grad is identically 0.0 on every layer."""
    model = _build_tiny_pi0(
        car_drop_cfg=CARDropConfig(
            flow_time_wrist_drop_mode=mode,
            flow_time_wrist_drop_tau=0.6303,
        ),
        depth=3,
    )
    model.freeze_vlm()
    model.train()

    obs = _make_tiny_obs(batch_size=2)
    time = torch.tensor([0.85, 0.25], dtype=torch.float32)
    x_t = torch.randn(2, 4, 8)

    with torch.no_grad():
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(obs)
        prefix_attn = model.prepare_attention(prefix_mask)
        _, kv_raw = model.llm(
            [prefix_tokens, None],
            positions=prefix_attn.positions,
            mask=prefix_attn.mask,
            return_prefix=False,
        )

    suffix_prefix_mask = model._resolve_wrist_drop_mask(
        prefix_mask, layout, train=True, time=time
    )
    assert suffix_prefix_mask is not None

    kv_leaves = tuple(
        (
            k.detach().clone().requires_grad_(True),
            v.detach().clone().requires_grad_(True),
        )
        for k, v in kv_raw
    )
    v_t = model.velocity_from_suffix(
        model.run_suffix(
            obs,
            x_t,
            time,
            kv_leaves,
            prefix_mask,
            suffix_prefix_mask=suffix_prefix_mask,
        )
    )
    v_t.sum().backward()

    ext_sl = layout.image_slices["base_0_rgb"]
    wrist_sl = layout.image_slices["left_wrist_0_rgb"]
    dropped_idx = 0 if mode == "high_t" else 1
    kept_idx = 1 - dropped_idx

    for k_leaf, v_leaf in kv_leaves:
        assert k_leaf.grad is not None and v_leaf.grad is not None
        assert k_leaf.grad[dropped_idx, wrist_sl].abs().max().item() == 0.0
        assert v_leaf.grad[dropped_idx, wrist_sl].abs().max().item() == 0.0
        assert k_leaf.grad[dropped_idx, ext_sl].abs().max().item() > 0.0
        assert k_leaf.grad[kept_idx, wrist_sl].abs().max().item() > 0.0
        assert v_leaf.grad[kept_idx, wrist_sl].abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 5. Inference-Time Routing Consistency (pi0.py + policy.py)
# ---------------------------------------------------------------------------


def _manual_routed_sample_actions(
    model: Pi0,
    observation: Observation,
    *,
    num_steps: int,
    noise: torch.Tensor,
    route_mode: str,
    route_tau: float,
    compact: bool,
) -> torch.Tensor:
    from rlinf.models.embodiment.openpi.modules import model as openpi_model

    obs = openpi_model.preprocess_observation(
        observation, train=False, image_keys=model.image_keys
    )
    dt = -1.0 / num_steps
    B = obs.state.shape[0]
    device = obs.state.device

    _, prefix_mask, kv_cache, wrist_dropped_mask = model.build_prefix_cache(
        obs, compact=compact, return_wrist_drop_mask=True
    )
    attn_full = model.prepare_suffix_attention(prefix_mask, noise.shape[1])
    attn_no_wrist = model.prepare_attention(
        prefix_mask,
        suffix_len=noise.shape[1] + int(not model.pi05),
        cached=True,
        suffix_prefix_mask=wrist_dropped_mask,
    )

    x_t = noise
    t = 1.0
    while t >= -dt / 2:
        t_tensor = torch.full((B,), t, device=device, dtype=torch.float32)
        use_no_wrist = (route_mode == "high_t" and t >= route_tau) or (
            route_mode == "low_t" and t < route_tau
        )
        suffix_out = model.run_suffix(
            obs,
            x_t,
            t_tensor,
            kv_cache,
            prefix_mask,
            attention=attn_no_wrist if use_no_wrist else attn_full,
        )
        x_t = x_t + dt * model.velocity_from_suffix(suffix_out)
        t = t + dt
    return x_t


def test_inference_routing_eager_parity_and_compact_equivalence():
    model = _build_tiny_pi0(depth=2, dtype="float32", attention_backend="eager")
    model.eval()
    assert model.inference_wrist_route == ("none", 0.6303)

    # Inactive base_1_rgb + trailing prompt padding ensures compact=True drops columns
    obs = _make_tiny_obs(
        batch_size=2,
        inactive_keys=("base_1_rgb",),
        prompt_len=6,
        valid_prompt_len=4,
    )
    noise = torch.randn(2, 4, 8)

    # Default build_prefix_cache still returns a 3-tuple
    with torch.no_grad():
        res3 = model.build_prefix_cache(obs, compact=True)
        assert len(res3) == 3
        res4 = model.build_prefix_cache(obs, compact=True, return_wrist_drop_mask=True)
        assert len(res4) == 4
        # 4 patches base_0 + 4 patches wrist + 4 valid prompt = 12 compacted cols (from 18)
        assert res4[1].shape == (2, 12)
        assert res4[3].shape == (2, 12)
        assert res4[3][:, 0:4].all()
        assert not res4[3][:, 4:8].any()
        assert res4[3][:, 8:12].all()

        # route="none" is bit-identical to unrouted default
        act_default = model.sample_actions(obs, num_steps=10, noise=noise)
        act_none = model.sample_actions(
            obs, num_steps=10, noise=noise, wrist_route=("none", 0.6303)
        )
        assert torch.equal(act_default, act_none)

        # high_t matches manual reference (both compact=True and compact=False!)
        act_hi = model.sample_actions(
            obs, num_steps=10, noise=noise, wrist_route=("high_t", 0.6303)
        )
        ref_hi_compact = _manual_routed_sample_actions(
            model,
            obs,
            num_steps=10,
            noise=noise,
            route_mode="high_t",
            route_tau=0.6303,
            compact=True,
        )
        ref_hi_uncompact = _manual_routed_sample_actions(
            model,
            obs,
            num_steps=10,
            noise=noise,
            route_mode="high_t",
            route_tau=0.6303,
            compact=False,
        )
        assert torch.equal(act_hi, ref_hi_compact)
        assert torch.allclose(act_hi, ref_hi_uncompact, atol=1e-6, rtol=1e-6)
        assert (act_hi - act_default).abs().max().item() > 1e-5

        # low_t matches manual reference & differs from high_t and unrouted
        act_lo = model.sample_actions(
            obs, num_steps=10, noise=noise, wrist_route=("low_t", 0.6303)
        )
        ref_lo_uncompact = _manual_routed_sample_actions(
            model,
            obs,
            num_steps=10,
            noise=noise,
            route_mode="low_t",
            route_tau=0.6303,
            compact=False,
        )
        assert torch.allclose(act_lo, ref_lo_uncompact, atol=1e-6, rtol=1e-6)
        assert (act_lo - act_hi).abs().max().item() > 1e-5

        # model.inference_wrist_route attribute is honored when wrist_route=None
        model.inference_wrist_route = ("high_t", 0.6303)
        act_attr = model.sample_actions(obs, num_steps=10, noise=noise)
        assert torch.equal(act_attr, act_hi)
        # Explicit wrist_route overrides attribute
        act_override = model.sample_actions(
            obs, num_steps=10, noise=noise, wrist_route=("none", 0.6303)
        )
        assert torch.equal(act_override, act_default)

    # Invalid wrist_route raises ValueError
    with pytest.raises(ValueError, match="wrist_route"):
        model.sample_actions(obs, num_steps=2, noise=noise, wrist_route=("bad", 0.5))
    with pytest.raises(ValueError, match="wrist_route"):
        model.sample_actions(obs, num_steps=2, noise=noise, wrist_route=("high_t", 1.0))


@requires_cuda_fa2
def test_inference_routing_fa2_cuda_compact_equivalence():
    model = _build_tiny_pi0(
        depth=2,
        dtype="bfloat16",
        attention_backend="flash_attention_2",
        device="cuda",
    )
    model.eval()
    obs = _make_tiny_obs(
        batch_size=2,
        inactive_keys=("base_1_rgb",),
        prompt_len=6,
        valid_prompt_len=4,
        device="cuda",
    )
    noise = torch.randn(2, 4, 8, device="cuda")

    with torch.no_grad():
        act_none = model.sample_actions(obs, num_steps=10, noise=noise)
        act_hi = model.sample_actions(
            obs, num_steps=10, noise=noise, wrist_route=("high_t", 0.6303)
        )
        ref_hi_compact = _manual_routed_sample_actions(
            model,
            obs,
            num_steps=10,
            noise=noise,
            route_mode="high_t",
            route_tau=0.6303,
            compact=True,
        )
        ref_hi_uncompact = _manual_routed_sample_actions(
            model,
            obs,
            num_steps=10,
            noise=noise,
            route_mode="high_t",
            route_tau=0.6303,
            compact=False,
        )
        assert torch.equal(act_hi, ref_hi_compact)
        assert torch.allclose(act_hi, ref_hi_uncompact, atol=1e-3, rtol=1e-3)
        assert (act_hi - act_none).abs().max().item() > 1e-4


def test_vla_sim_policy_flow_time_wrist_route_validation_and_metadata(monkeypatch):
    # Direct validator checks
    assert normalize_flow_time_wrist_route(("none", 0.6303)) == ("none", 0.6303)
    assert normalize_flow_time_wrist_route(("HIGH_T", 0.5)) == ("high_t", 0.5)
    assert normalize_flow_time_wrist_route(["low_t", 0.25]) == ("low_t", 0.25)

    for bad in (
        ("bad", 0.5),
        (True, 0.5),
        ("high_t", True),
        ("high_t", None),
        ("high_t", float("nan")),
        ("high_t", 0.0),
        ("high_t", 1.0),
        ("high_t",),
    ):
        with pytest.raises(ValueError, match="flow_time_wrist_route"):
            normalize_flow_time_wrist_route(bad)

    # Wire VlaSimPolicy with stubbed model/assets so no checkpoint is required
    fake_assets = {
        "normalization": {
            "action_horizon": 4,
            "action_dim": 8,
            "schemas": {"molmobot": {"action": {"mean": [0.0] * 8, "std": [1.0] * 8}}},
            "model_adapter": {"action_representation": "absolute"},
        },
        "image_crop_mode": "default",
        "image_keys": ["base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"],
    }
    fake_meta = {
        "action_horizon": 4,
        "action_dim": 8,
        "action_representation": "absolute",
        "crop_mode": "default",
        "source_schema": "molmobot",
        "image_keys": ["base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"],
    }

    stub_model = _build_tiny_pi0(depth=1)
    monkeypatch.setattr(
        "evaluations.vla_sim.policy.load_policy_metadata",
        lambda *a, **kw: (fake_assets, fake_meta, False),
    )
    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi.get_model",
        lambda cfg: copy.deepcopy(stub_model),
    )
    monkeypatch.setattr(
        "rlinf.data.datasets.openpi_official.qtarget.QtargetInputTransform",
        lambda cfg, assets: SimpleNamespace(),
    )

    policy = VlaSimPolicy(
        "/tmp/unused_ckpt",
        device="cpu",
        exec_chunk=4,
        num_steps=10,
        attention_backend="eager",
        flow_time_wrist_route=("high_t", 0.6303),
    )
    assert policy.model.inference_wrist_route == ("high_t", 0.6303)
    assert policy.metadata["flow_time_wrist_route"] == {
        "mode": "high_t",
        "tau": 0.6303,
    }


def test_ode_complementary_wrist_drop_probability_monotonic():
    cfg = build_car_drop_config(
        OmegaConf.create(
            {
                "flow_time_wrist_drop_mode": "ode_complementary",
                "flow_time_wrist_drop_tau": 0.4,
            }
        )
    )
    assert cfg.flow_time_wrist_drop_mode == "ode_complementary"
    assert cfg.wrist_drop_enabled

    model = _build_tiny_pi0(car_drop_cfg=cfg)
    model.train()
    layout = PrefixTokenLayout(
        image_slices={"base_0_rgb": slice(0, 4), "left_wrist_0_rgb": slice(4, 8)},
        wrist_slices=(slice(4, 8),),
        ext_slices=(slice(0, 4),),
        lang_slice=slice(8, 12),
        prefix_len=12,
    )
    B = 2000
    prefix_mask = torch.ones((B, 12), dtype=torch.bool)
    t_low = torch.full((B,), 0.1, dtype=torch.float32)
    t_mid = torch.full((B,), 0.4, dtype=torch.float32)
    t_high = torch.full((B,), 0.9, dtype=torch.float32)

    m_low = model._resolve_wrist_drop_mask(
        prefix_mask,
        layout,
        train=True,
        rng=torch.Generator().manual_seed(1),
        time=t_low,
    )
    p_low = float((~m_low[:, 4]).float().mean())
    m_mid = model._resolve_wrist_drop_mask(
        prefix_mask,
        layout,
        train=True,
        rng=torch.Generator().manual_seed(2),
        time=t_mid,
    )
    p_mid = float((~m_mid[:, 4]).float().mean())
    m_high = model._resolve_wrist_drop_mask(
        prefix_mask,
        layout,
        train=True,
        rng=torch.Generator().manual_seed(3),
        time=t_high,
    )
    p_high = float((~m_high[:, 4]).float().mean())

    # Analytical p(t) = t^2 / (0.4^2 + t^2): 0.0588, 0.5000, 0.8351
    assert p_low == pytest.approx(0.01 / 0.17, abs=0.03)
    assert p_mid == pytest.approx(0.5, abs=0.03)
    assert p_high == pytest.approx(0.81 / 0.97, abs=0.03)
    assert p_low < p_mid < p_high


def test_flow_time_wrist_drop_scope_validation_and_prefix_execution():
    """flow_time_wrist_drop_scope='prefix' skips SigLIP & prefix tokens on dropped samples."""
    cfg_default = build_car_drop_config(OmegaConf.create({}))
    assert cfg_default.flow_time_wrist_drop_scope == "ae_only"

    cfg_prefix = build_car_drop_config(
        OmegaConf.create(
            {
                "flow_time_wrist_drop_mode": "high_t",
                "flow_time_wrist_drop_tau": 0.6303,
                "flow_time_wrist_drop_scope": " PREFIX ",
            }
        )
    )
    assert cfg_prefix.flow_time_wrist_drop_scope == "prefix"

    for bad in (True, False, "", "all", 123):
        with pytest.raises(ValueError, match="flow_time_wrist_drop_scope"):
            build_car_drop_config(OmegaConf.create({"flow_time_wrist_drop_scope": bad}))

    pol = _build_tiny_pi0(car_drop_cfg=cfg_prefix, depth=2)
    pol.train()
    seen_img_counts: list[int] = []
    orig_img_fwd = pol.img.forward

    def _spy_img(imgs):
        seen_img_counts.append(int(imgs.shape[0]))
        return orig_img_fwd(imgs)

    pol.img.forward = _spy_img  # type: ignore[method-assign]

    # B=4, 3 cameras (base_0, left_wrist, base_1) -> 12 total slots;
    # sample 0 & 1 have t >= 0.6303 (wrist dropped), sample 1 has no ext -> guarded!
    # Wait: test explicit has_ext guard on sample 0: base_0=False, base_1=False.
    obs = _make_tiny_obs(batch_size=4)
    obs.image_masks["base_0_rgb"][0] = False
    obs.image_masks["base_1_rgb"][0] = False
    actions = torch.randn(4, 4, 8)
    noise = torch.randn(4, 4, 8)
    time = torch.tensor([0.9, 0.85, 0.2, 0.3], dtype=torch.float32)

    out = pol.sft_forward(
        {"observation": obs, "actions": actions},
        train=True,
        noise=noise,
        time=time,
        return_loss_statistics=True,
    )
    # 12 total - 2 inactive ext on sample 0 - 1 dropped wrist on sample 1 = 9 images!
    assert seen_img_counts[-1] == 9
    assert out["wrist_drop_frac"].item() == pytest.approx(0.25)
    assert out["wrist_drop_t_mean"].item() == pytest.approx(0.85, abs=1e-5)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert pol.img.proj.weight.grad is not None
    assert torch.isfinite(pol.img.proj.weight.grad).all()
