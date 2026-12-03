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

"""Unit tests for ConSFT (arXiv:2605.08879) sample reweighting in Pi0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config


def _make_stub_pi0(
    *,
    consft_tau: float = 0.0,
    action_chunk: int | None = None,
    action_env_dim: int | None = None,
) -> Pi0:
    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    cfg = Pi0Config(consft_tau=consft_tau)
    policy._config = cfg
    policy.config = SimpleNamespace(consft_tau=cfg.consft_tau)
    policy.action_chunk = action_chunk
    policy.action_env_dim = action_env_dim
    policy._last_consft_metrics = None
    return policy


def test_consft_tau_disabled_is_bit_exact_unmasked_and_masked():
    torch.manual_seed(0)
    raw = torch.rand(4, 6, 8, dtype=torch.float32)

    policy_disabled = _make_stub_pi0(consft_tau=0.0)

    # Unmasked bit-exact parity for value and gradient.
    x_consft = raw.clone().requires_grad_(True)
    x_ref = raw.clone().requires_grad_(True)
    loss_consft = policy_disabled._reduce_sft_loss(x_consft, False, None)
    loss_ref = x_ref.mean()
    loss_consft.backward()
    loss_ref.backward()

    torch.testing.assert_close(loss_consft, loss_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x_consft.grad, x_ref.grad, rtol=0.0, atol=0.0)
    assert policy_disabled._last_consft_metrics is None

    # Masked bit-exact parity for value and gradient.
    mask = torch.zeros_like(raw, dtype=torch.bool)
    mask[0, :2, :4] = True
    mask[1, :5, :6] = True
    mask[2, 1:4, :8] = True
    mask[3, :1, :2] = True

    x_consft_m = raw.clone().requires_grad_(True)
    x_ref_m = raw.clone().requires_grad_(True)
    loss_consft_m = policy_disabled._reduce_sft_loss(x_consft_m, False, mask)
    valid_counts = mask.sum(dim=(1, 2))
    loss_ref_m = (
        x_ref_m.masked_fill(~mask, 0.0).sum(dim=(1, 2)) / valid_counts
    ).mean()
    loss_consft_m.backward()
    loss_ref_m.backward()

    torch.testing.assert_close(loss_consft_m, loss_ref_m, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x_consft_m.grad, x_ref_m.grad, rtol=0.0, atol=0.0)
    assert policy_disabled._last_consft_metrics is None


@pytest.mark.parametrize("tau", [0.25, 1.0, 5.0])
def test_consft_matches_analytic_formula_unmasked_and_masked(tau: float):
    torch.manual_seed(7)
    raw = torch.rand(5, 4, 6, dtype=torch.float64) * 3.0
    policy = _make_stub_pi0(consft_tau=tau, action_chunk=3, action_env_dim=4)

    # Unmasked, full tensor
    actual = policy._reduce_sft_loss(raw, False, None)
    sample_losses = raw.mean(dim=(1, 2))
    weights = torch.exp(-sample_losses / tau)
    expected = (weights * sample_losses).mean()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert policy._last_consft_metrics is not None
    torch.testing.assert_close(
        policy._last_consft_metrics["consft_mean_weight"],
        weights.mean(),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        policy._last_consft_metrics["raw_fm_loss"],
        sample_losses.mean(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert not policy._last_consft_metrics["consft_mean_weight"].requires_grad
    assert not policy._last_consft_metrics["raw_fm_loss"].requires_grad

    # Masked + action_chunk slicing
    mask = torch.zeros_like(raw, dtype=torch.bool)
    mask[0, :1, :2] = True
    mask[1, :3, :4] = True
    mask[2, :2, :3] = True
    mask[3, 1:3, :4] = True
    mask[4, :3, :1] = True
    # Put huge values outside mask/chunk to confirm exclusion before ConSFT weighting
    corrupted = raw.clone()
    corrupted[~mask] = 1e6
    corrupted[:, 3:, :] = 1e6
    corrupted[:, :, 4:] = 1e6

    actual_masked = policy._reduce_sft_loss(corrupted, True, mask)
    sliced = raw[:, :3, :4]
    sliced_mask = mask[:, :3, :4]
    sample_losses_m = (
        sliced.masked_fill(~sliced_mask, 0.0).sum(dim=(1, 2))
        / sliced_mask.sum(dim=(1, 2))
    )
    weights_m = torch.exp(-sample_losses_m / tau)
    expected_masked = (weights_m * sample_losses_m).mean()
    torch.testing.assert_close(actual_masked, expected_masked, rtol=1e-12, atol=1e-12)


def test_consft_stop_grad_exact_derivative():
    tau = 0.75
    policy = _make_stub_pi0(consft_tau=tau)

    # Represent each sample's loss L_i as a leaf scalar expanded to [B, H, D].
    # For L_ConSFT = (1/B) * sum_i sg(exp(-L_i / tau)) * L_i,
    # d(B * L_ConSFT) / d(L_i) MUST equal exp(-L_i / tau),
    # NOT exp(-L_i / tau) * (1 - L_i / tau).
    sample_l = torch.tensor([0.2, 0.8, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    batch_size = sample_l.shape[0]
    per_elem = sample_l[:, None, None].expand(batch_size, 4, 5)

    loss = policy._reduce_sft_loss(per_elem, False, None)
    loss.backward()

    expected_grad = torch.exp(-sample_l.detach() / tau) / batch_size
    leaky_grad = (
        torch.exp(-sample_l.detach() / tau)
        * (1.0 - sample_l.detach() / tau)
        / batch_size
    )

    torch.testing.assert_close(sample_l.grad, expected_grad, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(sample_l.grad, leaky_grad)

    # Also verify element-wise gradient with heterogeneous mask.
    mask = torch.zeros(batch_size, 4, 5, dtype=torch.bool)
    mask[0, :1, :2] = True  # 2 valid elements
    mask[1, :2, :5] = True  # 10 valid elements
    mask[2, :4, :3] = True  # 12 valid elements
    mask[3, :1, :1] = True  # 1 valid element

    per_elem_leaf = (
        sample_l.detach()[:, None, None]
        .expand(batch_size, 4, 5)
        .clone()
        .requires_grad_(True)
    )
    loss_m = policy._reduce_sft_loss(per_elem_leaf, False, mask)
    loss_m.backward()

    counts = mask.sum(dim=(1, 2)).to(torch.float64)
    expected_elem_grad = (
        (torch.exp(-sample_l.detach() / tau) / (batch_size * counts))[:, None, None]
        * mask.to(torch.float64)
    )
    torch.testing.assert_close(
        per_elem_leaf.grad, expected_elem_grad, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "bad_tau",
    [-1e-6, -0.5, -10.0, float("nan"), float("inf"), float("-inf"), True],
)
def test_pi0_config_rejects_invalid_consft_tau(bad_tau):
    with pytest.raises(ValueError, match="consft_tau"):
        Pi0Config(consft_tau=bad_tau)


def test_pi0_config_default_and_positive_consft_tau():
    assert Pi0Config().consft_tau == 0.0
    assert Pi0Config(consft_tau=0.5).consft_tau == 0.5


def test_sft_forward_logs_consft_diagnostics_in_metrics_dict():
    def _run_sft_forward(tau: float, return_loss_statistics: bool):
        policy = _make_stub_pi0(consft_tau=tau)
        policy.rlt_cfg = SimpleNamespace(use_rlt=False)
        policy._observation_to_device = lambda obs: obs
        policy._actions_to_device = lambda acts: acts
        fixed_per_elem = torch.tensor(
            [[[0.5, 0.5]], [[2.0, 2.0]]], dtype=torch.float32
        )
        policy.compute_loss = lambda obs, acts, train=True, **kw: fixed_per_elem
        return policy.sft_forward(
            data={"observation": object(), "actions": torch.zeros(2, 1, 2)},
            return_loss_statistics=return_loss_statistics,
        )

    out_disabled = _run_sft_forward(0.0, return_loss_statistics=True)
    assert set(out_disabled.keys()) == {"loss", "loss_statistics"}

    out_enabled = _run_sft_forward(1.0, return_loss_statistics=True)
    assert "loss" in out_enabled
    assert "loss_statistics" in out_enabled
    assert "consft_mean_weight" in out_enabled
    assert "raw_fm_loss" in out_enabled
    expected_w = torch.exp(torch.tensor([-0.5, -2.0])).mean()
    torch.testing.assert_close(out_enabled["consft_mean_weight"], expected_w)
    torch.testing.assert_close(out_enabled["raw_fm_loss"], torch.tensor(1.25))

    # Without return_loss_statistics, return type stays a scalar tensor.
    tensor_out = _run_sft_forward(1.0, return_loss_statistics=False)
    assert isinstance(tensor_out, torch.Tensor)
    assert tensor_out.ndim == 0


def test_openpi_get_model_wires_consft_tau_into_pi0_config(monkeypatch, tmp_path):
    import rlinf.models.embodiment.openpi as openpi_pkg
    import rlinf.models.embodiment.openpi.pi0 as pi0_mod
    import rlinf.models.embodiment.openpi.qtarget as qtarget_mod

    captured: list[Pi0Config] = []

    class _DummyPi0(torch.nn.Module):
        def __init__(self, config: Pi0Config, **kwargs):
            super().__init__()
            captured.append(config)
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def to_bfloat16_for_selected_params(self, dtype: str):
            pass

    monkeypatch.setattr(pi0_mod, "Pi0", _DummyPi0)
    monkeypatch.setattr(
        openpi_pkg, "resolve_model_safetensors", lambda p: tmp_path / "model.safetensors"
    )
    monkeypatch.setattr(openpi_pkg, "resolve_full_weights", lambda p: None)
    monkeypatch.setattr(openpi_pkg, "load_base_safetensors", lambda m, p: None)
    monkeypatch.setattr(qtarget_mod, "load_qtarget_assets", lambda p, d: None)

    for tau_cfg, expected_tau in [(None, 0.0), (0.75, 0.75)]:
        captured.clear()
        openpi_section = {
            "task": "sft",
            "model_action_dim": 32,
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
            "action_horizon": 50,
            "torch_compile": False,
        }
        if tau_cfg is not None:
            openpi_section["consft_tau"] = tau_cfg
        cfg = OmegaConf.create(
            {
                "model_path": str(tmp_path),
                "precision": "fp32",
                "pi05": True,
                "action_dim": 7,
                "num_action_chunks": 50,
                "num_steps": 10,
                "openpi": openpi_section,
            }
        )
        openpi_pkg.get_model(cfg)
        assert len(captured) == 1
        assert captured[0].consft_tau == expected_tau

    # Bool consft_tau in YAML must fail loudly rather than coercing to 1.0.
    bad_cfg = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "precision": "fp32",
            "pi05": True,
            "action_dim": 7,
            "num_action_chunks": 50,
            "num_steps": 10,
            "openpi": {
                "task": "sft",
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "action_horizon": 50,
                "torch_compile": False,
                "consft_tau": True,
            },
        }
    )
    with pytest.raises(ValueError, match="consft_tau"):
        openpi_pkg.get_model(bad_cfg)


def test_consft_disabled_when_train_false():
    model = _make_stub_pi0(consft_tau=0.5)
    per_elem = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.4]], [[1.0, 2.0], [3.0, 4.0]]],
        dtype=torch.float32,
    )
    eval_loss = model._reduce_sft_loss(per_elem, False, None, train=False)
    train_loss = model._reduce_sft_loss(per_elem, False, None, train=True)
    assert torch.equal(eval_loss, per_elem.mean())
    assert train_loss < eval_loss
