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

"""Model registration, embeddings, inference adapters, and reward helpers."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.losses import compute_ppo_critic_loss
from rlinf.config import SupportedModel
from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy
from rlinf.models import get_model, register_model
from rlinf.models.embodiment.modules.rlt_token_transformer import (
    RLTTokenTransformer,
)
from rlinf.models.embodiment.openpi.apxinf_adapter import (
    OpenPIApxInfAdapter,
    _active_token_ids,
)
from rlinf.scheduler import Worker
from rlinf.utils.env_helpers import HistoryManager
from rlinf.utils.env_helpers.delay_sampler import (
    ConstantDelaySampler,
    DelaySampler,
    ExponentialDelaySampler,
    GaussianDelaySampler,
    UniformDelaySampler,
)


class _DummyModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self


class _DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


class _DummyFSDPModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _DummyBlock()
        self.head = torch.nn.Linear(4, 2)
        self.head._fsdp_wrap_name = "custom_head"


@pytest.fixture
def openpi_sft_reducer():
    from rlinf.models.embodiment.openpi.pi0 import Pi0

    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    policy.action_chunk = 2
    policy.action_env_dim = 3
    return policy._reduce_sft_loss


def test_openpi_selective_cast_preserves_fp32_values():
    from rlinf.models.embodiment.openpi.pi0 import Pi0

    policy = Pi0.__new__(Pi0)
    torch.nn.Module.__init__(policy)
    policy.llm = torch.nn.Module()
    policy.llm.proj = torch.nn.Linear(2, 2)
    policy.llm.final_norms = torch.nn.Linear(2, 2)
    policy.img = torch.nn.Module()
    policy.img.stem = torch.nn.Linear(2, 2)
    policy.img.pos_embedding = torch.nn.Parameter(torch.full((2,), 1.001))
    policy.action_out_proj = torch.nn.Linear(2, 2)
    for parameter in policy.parameters():
        parameter.data.fill_(1.001)
    original = {name: p.detach().clone() for name, p in policy.named_parameters()}

    policy.to_bfloat16_for_selected_params("bfloat16")

    for name, parameter in policy.named_parameters():
        if name.startswith("llm.proj."):
            assert parameter.dtype == torch.bfloat16
        else:
            assert parameter.dtype == torch.float32
            torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)


def test_openpi_observation_keeps_measured_state_fp32():
    from rlinf.models.embodiment.openpi.modules.model import (
        Observation,
        _observation_to_dtype,
    )

    state = torch.tensor([[1.001, -0.123456]], dtype=torch.float32)
    observation = Observation(
        images={"base_0_rgb": torch.zeros(1, 8, 8, 3)},
        image_masks={"base_0_rgb": torch.ones(1, dtype=torch.bool)},
        state=state,
    )
    converted = _observation_to_dtype(observation, torch.bfloat16)

    assert converted.state.dtype == torch.float32
    torch.testing.assert_close(converted.state, state, rtol=0, atol=0)


def test_openpi_sft_mask_excludes_padding_context_and_tail(openpi_sft_reducer):
    losses = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
    mask = torch.zeros_like(losses, dtype=torch.bool)
    mask[:, 1:3, :3] = True
    changed = losses.clone().masked_fill(~mask, 1e6).requires_grad_()

    actual = openpi_sft_reducer(changed, False, mask)

    torch.testing.assert_close(actual, losses[mask].mean())
    torch.testing.assert_close(actual, openpi_sft_reducer(losses, False, mask))
    actual.backward()
    torch.testing.assert_close(
        changed.grad[~mask], torch.zeros_like(changed.grad[~mask])
    )
    torch.testing.assert_close(changed.grad[mask], torch.full((6,), 1 / 6))


def test_openpi_sft_mask_gives_different_valid_dims_and_lengths_equal_weight(
    openpi_sft_reducer,
):
    losses = torch.zeros(2, 4, 14)
    mask = torch.zeros_like(losses, dtype=torch.bool)
    losses[0, :1, :8] = 2
    losses[1, :3, :14] = 6
    mask[0, :1, :8] = True
    mask[1, :3, :14] = True

    actual = openpi_sft_reducer(losses, False, mask)

    torch.testing.assert_close(actual, torch.tensor(4.0))


@pytest.mark.parametrize("use_action_chunk_loss", [False, True])
def test_openpi_sft_without_mask_retains_original_mean(
    openpi_sft_reducer, use_action_chunk_loss
):
    losses = torch.arange(48, dtype=torch.float32).reshape(2, 4, 6)
    expected = losses[:, :2, :3] if use_action_chunk_loss else losses

    actual = openpi_sft_reducer(losses, use_action_chunk_loss)

    torch.testing.assert_close(actual, expected.mean())


def test_openpi_sft_chunk_slices_the_supervision_mask(openpi_sft_reducer):
    losses = torch.full((2, 4, 6), 1000.0)
    mask = torch.ones_like(losses, dtype=torch.bool)
    mask[0, 0, :2] = False
    losses[0, :2, :3] = 2
    losses[1, :2, :3] = 6

    actual = openpi_sft_reducer(losses, True, mask.to(torch.int32))

    torch.testing.assert_close(actual, torch.tensor(4.0))


@pytest.mark.parametrize("mask_shape", [(2, 4), (2, 4, 1), (1, 4, 6)])
def test_openpi_sft_mask_requires_exact_loss_shape(openpi_sft_reducer, mask_shape):
    with pytest.raises(ValueError, match="action_loss_mask must match"):
        openpi_sft_reducer(
            torch.ones(2, 4, 6), False, torch.ones(mask_shape, dtype=torch.bool)
        )


@pytest.mark.parametrize("use_action_chunk_loss", [False, True])
def test_openpi_sft_mask_rejects_a_sample_without_supervision(
    openpi_sft_reducer, use_action_chunk_loss
):
    mask = torch.ones(2, 4, 6, dtype=torch.bool)
    mask[1] = False
    if use_action_chunk_loss:
        mask[1, 2:, :] = True

    with pytest.raises(ValueError, match="every SFT sample"):
        openpi_sft_reducer(torch.ones(2, 4, 6), use_action_chunk_loss, mask)


@pytest.mark.parametrize("forward_kwargs", [{}, {"train": False}])
def test_openpi_sft_dict_routes_mask_and_training_mode(
    openpi_sft_reducer, forward_kwargs
):
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.openpi.modules.model import Observation

    policy = openpi_sft_reducer.__self__
    policy.register_parameter("anchor", torch.nn.Parameter(torch.zeros(())))
    policy.action_dim = 6
    policy.rlt_cfg = SimpleNamespace(use_rlt=False)
    losses = torch.arange(48, dtype=torch.float32).reshape(2, 4, 6)
    policy.compute_loss = MagicMock(return_value=losses)
    mask = torch.zeros_like(losses, dtype=torch.bool)
    mask[0, 1, :2] = True
    mask[1, 1:3, :3] = True
    actions = torch.zeros_like(losses)
    batch = {
        "observation": {
            "image": {"base_0_rgb": torch.zeros(2, 8, 8, 3)},
            "image_mask": {"base_0_rgb": torch.ones(2, dtype=torch.bool)},
            "state": torch.zeros(2, 6),
        },
        "actions": actions,
        "action_loss_mask": mask,
    }

    actual = policy(forward_type=ForwardType.SFT, data=batch, **forward_kwargs)

    expected = torch.stack([losses[i][mask[i]].mean() for i in range(2)]).mean()
    torch.testing.assert_close(actual, expected)
    policy.compute_loss.assert_called_once()
    call = policy.compute_loss.call_args
    assert isinstance(call.args[0], Observation)
    torch.testing.assert_close(call.args[1], actions)
    assert call.kwargs == {"train": forward_kwargs.get("train", True)}


def test_custom_model_registration_smoke():
    model_type = f"custom_model_smoke_{int(time.time() * 1000)}"
    received = {"torch_dtype": None}

    def _builder(cfg, torch_dtype):
        received["torch_dtype"] = torch_dtype
        return _DummyModel()

    register_model(model_type, _builder, category="embodied")

    supported_model = SupportedModel(model_type)
    assert supported_model.value == model_type

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    model = get_model(cfg)

    assert isinstance(model, _DummyModel)
    assert received["torch_dtype"] == torch.float32


def test_custom_model_registration_with_fsdp_wrap_policy():
    model_type = f"custom_model_fsdp_{int(time.time() * 1000)}"

    def _builder(cfg, torch_dtype):
        return _DummyFSDPModel()

    register_model(
        model_type,
        _builder,
        category="embodied",
    )

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    fsdp_cfg = OmegaConf.create(
        {
            "wrap_policy": {
                "transformer_layer_cls_to_wrap": ["_DummyBlock"],
                "module_classes_to_wrap": ["_DummyBlock"],
                "no_split_names": ["custom_head"],
            },
            "use_orig_params": True,
        }
    )
    model = get_model(cfg)
    wrap_policy = get_fsdp_wrap_policy(
        module=model,
        config=fsdp_cfg,
        is_lora=False,
        model_type=model_type,
    )

    assert wrap_policy is not None
    assert wrap_policy(module=model.block, recurse=False, nonwrapped_numel=0)
    assert wrap_policy(module=model.head, recurse=False, nonwrapped_numel=0)


def _make_model(*, prefix_seq_len: int = 5) -> RLTTokenTransformer:
    torch.manual_seed(0)
    return RLTTokenTransformer(
        input_dim=8,
        embed_dim=8,
        prefix_seq_len=prefix_seq_len,
        num_layers=1,
        num_heads=2,
        dropout_rate=0.0,
    )


def test_decoder_causal_mask_blocks_future_teacher_targets():
    model = _make_model()
    model.eval()
    rl_tokens = torch.randn(1, 1, model.embed_dim)
    targets = torch.randn(1, model.prefix_seq_len, model.input_dim)

    changed_targets = targets.clone()
    changed_targets[:, 2:] += 100.0

    original_output = model.decode(rl_tokens, targets)
    changed_output = model.decode(rl_tokens, changed_targets)

    # target[2:] enters decoder positions 3+, so positions 0..2 must not
    # change when causal attention prevents access to future positions.
    torch.testing.assert_close(
        original_output[:, :3],
        changed_output[:, :3],
        rtol=1e-6,
        atol=1e-6,
    )
    assert not torch.allclose(original_output[:, 3:], changed_output[:, 3:])


def test_loss_masks_trailing_padding():
    model = _make_model(prefix_seq_len=4)
    model.eval()
    prefix_embs = torch.randn(2, 4, model.input_dim)
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
        ]
    )

    loss, _ = model.loss(prefix_embs, mask)
    reconstructed, _ = model.reconstruct(prefix_embs, mask)
    valid = mask.unsqueeze(-1).to(dtype=torch.float32)
    expected_loss = (
        torch.square(reconstructed.float() - prefix_embs.float()) * valid
    ).sum() / (valid.sum() * model.input_dim)
    torch.testing.assert_close(loss, expected_loss)

    changed_padding = prefix_embs.clone()
    changed_padding[~mask] += 1000.0
    changed_loss, _ = model.loss(changed_padding, mask)
    torch.testing.assert_close(loss, changed_loss, rtol=1e-5, atol=1e-5)


def test_reconstruct_output_shape_matches_prefix_embeddings():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(3, 4, model.input_dim)

    reconstructed, _ = model.reconstruct(prefix_embs)

    assert reconstructed.shape == prefix_embs.shape


def test_reconstruct_detaches_targets_but_trains_encoder_and_decoder():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(2, 4, model.input_dim, requires_grad=True)

    loss, _ = model.loss(prefix_embs)
    loss.backward()

    assert prefix_embs.grad is None
    encoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.encoder.parameters()
        if parameter.grad is not None
    )
    decoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.decoder.parameters()
        if parameter.grad is not None
    )
    assert encoder_grad_norm > 0
    assert decoder_grad_norm > 0


class _FakeValueExpert:
    def __init__(self, image_emb, lang_emb):
        self.image_emb = image_emb
        self.lang_emb = lang_emb

    def embed_image(self, image):
        return self.image_emb.to(device=image.device)

    def embed_language_tokens(self, tokens):
        return self.lang_emb.to(device=tokens.device)


def _load_value_critic_model(monkeypatch):
    value_model_dir = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/value_model/recap"
    )
    package_name = "value_model_under_test"
    package = ModuleType(package_name)
    package.__path__ = [str(value_model_dir)]
    monkeypatch.setitem(sys.modules, package_name, package)

    module_name = f"{package_name}.modeling_critic"
    spec = importlib.util.spec_from_file_location(
        module_name,
        value_model_dir / "modeling_critic.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module.ValueCriticModel


def test_value_model_does_not_rescale_gemma3_language_embeddings(monkeypatch):
    """Gemma3 embed_tokens already applies sqrt(hidden_size) internally."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("transformers.Gemma3ForCausalLM")

    ValueCriticModel = _load_value_critic_model(monkeypatch)

    hidden_size = 4
    image_emb = torch.zeros(1, 2, hidden_size)
    lang_emb = torch.arange(12, dtype=torch.float32).reshape(1, 3, hidden_size)

    model = SimpleNamespace(
        gradient_checkpointing_enabled=False,
        training=False,
        value_expert=_FakeValueExpert(image_emb=image_emb, lang_emb=lang_emb),
        _apply_checkpoint=lambda func, *args: func(*args),
    )

    prefix_embs, prefix_pad_masks = ValueCriticModel.embed_prefix(
        model,
        images=[torch.empty(1, 3, 8, 8)],
        img_masks=[torch.tensor([True])],
        lang_tokens=torch.tensor([[1, 2, 3]]),
        lang_masks=torch.tensor([[True, True, False]]),
    )

    torch.testing.assert_close(prefix_embs[:, 2:], lang_emb)
    torch.testing.assert_close(
        prefix_pad_masks,
        torch.tensor([[True, True, True, True, False]]),
    )


_STARVLA_UTILS_DIR = (
    Path(__file__).resolve().parents[2] / "rlinf/models/embodiment/starvla/utils"
)
_FRANKA_ACTION_STATS = {
    "q01": [-0.5] * 7,
    "q99": [0.5] * 7,
    "min": [-1.0] * 7,
    "max": [1.0] * 7,
    "mask": [True] * 6 + [False],
}


def _load_starvla_util(name: str) -> ModuleType:
    # The starvla package __init__ imports starVLA, which only its venv has.
    spec = importlib.util.spec_from_file_location(
        f"starvla_{name}_under_test", _STARVLA_UTILS_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("source", "bound"), [("q01q99", 0.5), ("minmax", 1.0)])
def test_starvla_action_stats_follow_the_configured_source(source, bound):
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    stats = action_space.resolve_action_norm_stats(
        model, "franka", action_dim=7, action_stats_source=source
    )

    np.testing.assert_array_equal(stats["q99"], [bound] * 7)
    np.testing.assert_array_equal(stats["q01"], [-bound] * 7)
    np.testing.assert_array_equal(stats["mask"], [True] * 6 + [False])


def test_starvla_action_stats_name_the_available_keys_for_an_unknown_key():
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    with pytest.raises(RuntimeError, match=r"available keys: \['franka'\]"):
        action_space.resolve_action_norm_stats(model, "libero_spatial", action_dim=7)


def test_starvla_action_stats_require_a_norm_stats_mapping():
    action_space = _load_starvla_util("action_space")

    with pytest.raises(RuntimeError, match="no usable 'norm_stats' mapping"):
        action_space.resolve_action_norm_stats(
            SimpleNamespace(norm_stats=None), "franka", action_dim=7
        )


def test_starvla_env_actions_keep_their_shape_and_map_the_libero_gripper(monkeypatch):
    action_space = _load_starvla_util("action_space")
    received_shapes = []

    def unnormalize_actions(actions, action_norm_stats):
        received_shapes.append(actions.shape)
        return actions

    tools = ModuleType("starVLA.model.tools")
    tools.FrameworkTools = SimpleNamespace(unnormalize_actions=unnormalize_actions)
    monkeypatch.setitem(sys.modules, "starVLA.model.tools", tools)

    normalized = np.zeros((2, 3, 7), dtype=np.float32)
    normalized[..., 0] = 0.25
    normalized[0, :, 6] = 1.0
    stats = {"q99": np.ones(7), "q01": -np.ones(7), "mask": np.ones(7, dtype=bool)}

    env_actions = action_space.unnormalize_actions_for_env(
        normalized, stats, policy_setup="libero"
    )

    # starVLA unnormalizes [T, action_dim]; the chunk layout comes back intact.
    assert received_shapes == [(6, 7)]
    assert env_actions.shape == (2, 3, 7)
    np.testing.assert_array_equal(env_actions[..., 0], 0.25)
    # LIBERO wants the 0/1 gripper as -1 (open) / +1 (closed).
    np.testing.assert_array_equal(env_actions[0, :, 6], -1.0)
    np.testing.assert_array_equal(env_actions[1, :, 6], 1.0)


def test_starvla_autocast_targets_the_worker_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    # CPU stands in for a non-CUDA accelerator such as an Ascend NPU.
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    with accelerator.accelerator_autocast(torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16


def test_starvla_autocast_is_a_noop_without_an_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    monkeypatch.setattr(Worker, "torch_device_type", None)

    with accelerator.accelerator_autocast(torch.bfloat16):
        assert not torch.is_autocast_enabled("cpu")
        assert not torch.is_autocast_enabled("cuda")


def test_starvla_gaussian_is_float32_and_keeps_the_gradient_path():
    accelerator = _load_starvla_util("accelerator")
    mean = torch.zeros(2, 3, dtype=torch.bfloat16, requires_grad=True)
    log_std = torch.nn.Parameter(torch.zeros(3))

    dist = accelerator.build_gaussian(mean, log_std.exp())
    sample = dist.rsample()

    assert dist.loc.dtype == dist.scale.dtype == sample.dtype == torch.float32
    dist.log_prob(sample.detach()).sum().backward()
    assert mean.grad is not None and mean.grad.dtype == torch.bfloat16
    assert log_std.grad is not None


class _QwenVisionPatchEmbed(torch.nn.Module):
    """Shape contract of Qwen2.5-VL PatchEmbed: Conv3d kernel == stride."""

    def __init__(self, in_channels=3, temporal=2, patch=4, embed_dim=8):
        super().__init__()
        self.in_channels = in_channels
        self.temporal_patch_size = temporal
        self.patch_size = patch
        kernel = (temporal, patch, patch)
        self.proj = torch.nn.Conv3d(
            in_channels, embed_dim, kernel_size=kernel, stride=kernel, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(self.proj.weight.dtype))
        return hidden_states.view(-1, self.proj.out_channels)


def test_qwen_vl_linear_patch_embed_matches_conv3d_and_backprops():
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        _linear_patch_embed_forward,
    )

    torch.manual_seed(0)
    module = _QwenVisionPatchEmbed()
    patches = torch.randn(5, 3 * 2 * 4 * 4, requires_grad=True)

    conv_out = module(patches)
    linear_out = _linear_patch_embed_forward(module, patches)
    torch.testing.assert_close(linear_out, conv_out, rtol=1e-5, atol=1e-5)

    linear_out.sum().backward()
    assert module.proj.weight.grad is not None
    assert patches.grad is not None


def test_qwen_vl_linear_patch_embed_is_rebound_on_npu(monkeypatch):
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        _linear_patch_embed_forward,
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())
    original_forward = model[0].forward

    assert patch_vision_patch_embed(model) == 1
    assert model[0].forward.__func__ is _linear_patch_embed_forward
    assert original_forward.__func__ is not _linear_patch_embed_forward


def test_qwen_vl_linear_patch_embed_is_left_alone_on_nvidia(monkeypatch):
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())

    assert patch_vision_patch_embed(model) == 0
    assert model[0].forward.__func__ is _QwenVisionPatchEmbed.forward


_WAN_NPU_PATCHES = "rlinf.envs.sim.world_model.backend.npu_patches"


@pytest.fixture
def wan_dit(monkeypatch):
    """diffsynth's Wan DiT module, whose operators the NPU patches rebind."""
    from rlinf.utils.patcher import Patcher

    def flash_attention(q, k, v, num_heads, compatibility_mode=False):
        return q

    def rope_apply(x, freqs, num_heads):
        return x

    class RMSNorm(torch.nn.Module):
        def forward(self, x):
            return x

    dit = ModuleType("diffsynth.models.wan_video_dit")
    dit.flash_attention, dit.rope_apply, dit.RMSNorm = (
        flash_attention,
        rope_apply,
        RMSNorm,
    )
    for name in ("diffsynth", "diffsynth.models"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, dit.__name__, dit)
    yield dit
    Patcher.clear()


def _import_wan_npu_patches(monkeypatch, *, mindiesd: bool) -> ModuleType:
    """Import the Wan NPU patches on an Ascend stack with or without MindIE-SD."""
    vendor = {"torch_npu": ModuleType("torch_npu"), "mindiesd": None}
    if mindiesd:
        names = (
            "mindiesd",
            "mindiesd.layers",
            "mindiesd.layers.flash_attn",
            "mindiesd.layers.flash_attn.attention_forward",
        )
        vendor.update({name: ModuleType(name) for name in names})
        vendor["mindiesd"].rotary_position_embedding = lambda *args, **kwargs: None
        vendor[names[-1]].attention_forward = lambda *args, **kwargs: None
    for name, module in vendor.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.find_spec(_WAN_NPU_PATCHES)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _WAN_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _patch_like_wan_backend(npu_patches: ModuleType) -> None:
    """Run the patch sequence ``WanBackend._build_pipeline`` runs."""
    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    npu_patches.apply_npu_patches(Patcher)
    Patcher.apply()


def _wan_operators(dit: ModuleType) -> tuple:
    return dit.flash_attention, dit.rope_apply, dit.RMSNorm.forward


def test_wan_npu_patches_leave_diffsynth_alone_on_nvidia(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators


def test_wan_npu_patches_log_why_mindiesd_is_unavailable(wan_dit, monkeypatch, caplog):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=False)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators
    assert "import of mindiesd halted" in caplog.text


def test_wan_npu_patches_rebind_the_dit_operators_on_every_build(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    kernels = (
        npu_patches.npu_flash_attention,
        npu_patches.npu_rope_apply,
        npu_patches.npu_rmsnorm_forward,
    )

    # Every WanBackend in the process repeats the sequence on the patched module.
    for _ in range(2):
        _patch_like_wan_backend(npu_patches)
        assert _wan_operators(wan_dit) == kernels


_DREAMZERO_NPU_PATCHES = "rlinf.models.embodiment.dreamzero.patch.npu_patches"


@pytest.fixture
def dreamzero_npu_patches(monkeypatch) -> ModuleType:
    """DreamZero's NPU operators, loaded without the DreamZero (groot) package.

    The dreamzero package ``__init__`` builds the model and imports groot; the
    replacement operators only need torch.
    """
    path = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/dreamzero/patch/npu_patches.py"
    )
    spec = importlib.util.spec_from_file_location(_DREAMZERO_NPU_PATCHES, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _DREAMZERO_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _complex_rope_params(max_seq_len: int, dim: int) -> torch.Tensor:
    """DreamZero's CUDA RoPE table: complex128 rotations per channel pair."""
    angles = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(angles), angles)


def _complex_rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    batch, seq_len, heads, _ = x.shape
    pairs = torch.view_as_complex(x.double().reshape(batch, seq_len, heads, -1, 2))
    return torch.view_as_real(pairs * freqs.unsqueeze(0)).flatten(3).float()


def _video_rope_freqs(tables: list[torch.Tensor], f: int, h: int, w: int):
    """Concatenate the frame/height/width tables per token, as the DiT does."""
    return torch.cat(
        [
            tables[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            tables[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            tables[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)


def test_dreamzero_npu_rope_matches_the_complex_cuda_rope(dreamzero_npu_patches):
    ops = dreamzero_npu_patches
    head_dim, f, h, w = 128, 3, 4, 5
    num_action, num_state, blocks = 16, 1, 2
    splits = [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]
    video = _video_rope_freqs([ops.rope_params(1024, d) for d in splits], f, h, w)
    video_ref = _video_rope_freqs(
        [_complex_rope_params(1024, d) for d in splits], f, h, w
    )
    action, action_ref = (
        ops.rope_params(10240, head_dim),
        _complex_rope_params(10240, head_dim),
    )
    state, state_ref = (
        ops.rope_params(1024, head_dim),
        _complex_rope_params(1024, head_dim),
    )
    torch.manual_seed(0)

    x = torch.randn(2, f * h * w, 4, head_dim)
    torch.testing.assert_close(
        ops.rope_apply(x, None, video), _complex_rope_apply(x, video_ref)
    )

    # Training appends every action block, then every state block.
    register = blocks * (num_action + num_state)
    x = torch.randn(2, f * h * w + register, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[: blocks * num_action].unsqueeze(1),
            state_ref[: blocks * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.rope_action_apply(x, video, action, state, register, num_action, num_state),
        _complex_rope_apply(x, expected),
    )

    # A cached rollout block uses the offsets of its own action/state index.
    x = torch.randn(2, f * h * w + num_action + num_state, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[num_action : 2 * num_action].unsqueeze(1),
            state_ref[num_state : 2 * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.causal_rope_action_apply(
            x, video, action, state, num_action + num_state, num_action, num_state, 1
        ),
        _complex_rope_apply(x, expected),
    )

    # FP32 angles drift ~3e-5 from FP64 at t=999; the DiT casts the embedding
    # to bf16 right after, whose rounding is ~100x coarser.
    timesteps = torch.tensor([0.0, 17.0, 999.0])
    angles = torch.outer(
        timesteps.double(),
        torch.pow(10000, -torch.arange(128, dtype=torch.float64).div(128)),
    )
    torch.testing.assert_close(
        ops.sinusoidal_embedding_1d(256, timesteps),
        torch.cat([angles.cos(), angles.sin()], dim=1).float(),
        atol=1e-4,
        rtol=0,
    )


def _masked_attention(q, k, v, mask):
    """Attention over [B, L, H, D] tensors with an explicit [B, Lq, Lk] mask."""
    q, k, v = q.float(), k.float(), v.float()
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v).nan_to_num(0.0)


def test_dreamzero_npu_attention_aligns_masks_like_flash_attention(
    dreamzero_npu_patches,
):
    attention = dreamzero_npu_patches.flash_attention
    torch.manual_seed(0)
    q = torch.randn(2, 6, 2, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    rows, cols = torch.arange(6)[:, None], torch.arange(10)[None]
    # FlashAttention aligns causal and window masks to the bottom-right corner,
    # so query i of 6 sees key i + 4 of 10, not key i as in SDPA's is_causal.
    diagonal = rows + 4
    lengths = torch.tensor([10, 7])
    cases = {
        "causal": ({"causal": True}, cols <= diagonal),
        "window": (
            {"window_size": (3, 0)},
            (cols >= diagonal - 3) & (cols <= diagonal),
        ),
        "k_lens": ({"k_lens": lengths}, cols < lengths[:, None, None]),
    }
    for name, (kwargs, mask) in cases.items():
        expected = _masked_attention(q, k, v, mask.expand(2, 6, 10))
        actual = attention(q, k, v, **kwargs)
        assert actual.dtype == torch.bfloat16, name
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

    # Padded query rows have no keys to attend to and come back as zeros.
    q_lens = torch.tensor([6, 4])
    actual = attention(q, k, v, q_lens=q_lens, k_lens=lengths)
    assert actual[1, 4:].abs().max() == 0
    torch.testing.assert_close(
        actual[1, :4].float(),
        _masked_attention(q, k, v, (cols < 7).expand(2, 6, 10))[1, :4],
        atol=2e-2,
        rtol=2e-2,
    )


def test_dreamzero_npu_patches_leave_torch_alone_off_npu(
    dreamzero_npu_patches, monkeypatch
):
    from rlinf.scheduler import AcceleratorType
    from rlinf.utils.patcher import Patcher

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    Patcher.clear()
    dreamzero_npu_patches.apply_npu_patches(Patcher)
    # Nothing is registered, so applying never imports DreamZero.
    Patcher.apply()
    Patcher.clear()

    assert not torch._dynamo.config.disable
    assert "torch_npu.contrib.transfer_to_npu" not in sys.modules


def _history_cfg():
    return OmegaConf.create(
        {
            "model": {
                "history_buffers": {
                    "main": {
                        "history_size": 2,
                        "min_history_size": 1,
                        "input_interval": 3,
                        "history_keys": ["main_images"],
                        "input_on_done": True,
                    }
                }
            }
        }
    )


def _append_step(manager: HistoryManager, value: int) -> None:
    manager.append_to_history_entries(
        {"main_images": torch.tensor([[value], [value + 10]])}
    )


def test_build_history_input_skips_between_interval_ticks():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_input == {}
    assert history_length == {}
    assert manager.history_counts == [2, 2]


def test_build_history_input_emits_on_interval_tick():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)
    _append_step(manager, 3)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_length == {"main": [2, 2]}
    assert history_input["main"]["main_images"][0] == [
        torch.tensor([2]),
        torch.tensor([3]),
    ]
    assert history_input["main"]["main_images"][1] == [
        torch.tensor([12]),
        torch.tensor([13]),
    ]


def _success_potential_state_machine():
    from rlinf.models.embodiment.reward.vlm_reward_model import (
        ShapedVLMRewardModel,
    )

    model = ShapedVLMRewardModel.__new__(ShapedVLMRewardModel)
    model.potential_gamma = 1.0
    model.potential_scale = 1.0
    model.potential_ema_alpha = 0.5
    model.potential_clip = 0.0
    model.success_threshold = 0.5
    model.success_bonus = 1.0
    model.success_confirmation_windows = 1
    model.gt_success_bonus = 0.0
    model.infer_micro_batch_size = 0
    model._previous_potentials = None
    model._success_fired = None
    model._success_streak = None
    return model


def test_empty_history_input_still_resets_shaping_state_on_done():
    model = _success_potential_state_machine()
    model._previous_potentials = torch.tensor([0.4, 0.8])
    model._success_fired = torch.tensor([True, True])
    model._success_streak = torch.tensor([3, 1], dtype=torch.int32)

    rewards = model.compute_reward(
        {
            "history_input": {},
            "dones": torch.tensor([True, False]),
        }
    )

    assert rewards.tolist() == pytest.approx([0.0, 0.0])
    assert torch.isnan(model._previous_potentials[0])
    assert float(model._previous_potentials[1]) == pytest.approx(0.8)
    assert model._success_fired.tolist() == [False, True]
    assert model._success_streak.tolist() == [0, 1]


VALUE_CLIP = 0.2
HUBER_DELTA = 10.0


def _critic_metrics(values, prev_values, returns, loss_mask=None):
    _, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=loss_mask,
    )
    return metrics


def test_value_clip_ratio_is_zero_when_no_update_is_clipped():
    prev_values = torch.zeros(4, 8)
    values = torch.full((4, 8), VALUE_CLIP / 2)
    returns = torch.zeros(4, 8)

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_clip_ratio_reports_the_fraction_of_clipped_updates():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    # Half of the entries move outside the trust region, half stay inside.
    values = torch.full((4, 8), VALUE_CLIP / 2)
    values[:, :4] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_grows_with_the_size_of_the_value_update():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)

    ratios = [
        float(
            _critic_metrics(torch.full((4, 8), scale), prev_values, returns)[
                "critic/value_clip_ratio"
            ]
        )
        for scale in (0.5 * VALUE_CLIP, 2 * VALUE_CLIP)
    ]

    assert ratios == [pytest.approx(0.0), pytest.approx(1.0)]


def test_value_clip_ratio_ignores_masked_out_entries():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    loss_mask[:, :2] = True

    # Every valid entry is clipped; every padded entry is not.
    values = torch.zeros(4, 8)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(1.0)


def test_value_clip_ratio_broadcasts_a_narrower_loss_mask():
    prev_values = torch.zeros(4, 8, 3)
    returns = torch.zeros(4, 8, 3)
    loss_mask = torch.zeros(4, 8, 1, dtype=torch.bool)
    loss_mask[:, :4] = True

    values = torch.zeros(4, 8, 3)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    # 2 of the 4 unmasked steps are clipped.
    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_is_zero_when_every_entry_is_masked_out():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    values = torch.full((4, 8), 10 * VALUE_CLIP)

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_loss_is_unchanged_by_the_metric_computation():
    torch.manual_seed(0)
    prev_values = torch.randn(4, 8)
    values = torch.randn(4, 8, requires_grad=True)
    returns = torch.randn(4, 8)

    loss, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=None,
    )

    value_pred_clipped = prev_values + (values - prev_values).clamp(
        -VALUE_CLIP, VALUE_CLIP
    )
    expected = torch.max(
        torch.nn.functional.huber_loss(
            values, returns, delta=HUBER_DELTA, reduction="none"
        ),
        torch.nn.functional.huber_loss(
            value_pred_clipped, returns, delta=HUBER_DELTA, reduction="none"
        ),
    ).mean()

    assert float(loss.detach()) == pytest.approx(float(expected.detach()), abs=1e-6)
    assert loss.requires_grad
    assert not metrics["critic/value_clip_ratio"].requires_grad


def test_create_builds_expected_sampler_types():
    constant = DelaySampler.create(
        OmegaConf.create({"type": "constant", "delay": 0.12})
    )
    uniform = DelaySampler.create(
        OmegaConf.create({"type": "uniform", "min_delay": 0.03, "max_delay": 0.08})
    )
    exponential = DelaySampler.create(
        OmegaConf.create({"type": "exponential", "rate": 0.5})
    )
    gaussian = DelaySampler.create(
        OmegaConf.create({"type": "gaussian", "mean": 0.20, "stddev": 0.03})
    )

    assert isinstance(constant, ConstantDelaySampler)
    assert isinstance(uniform, UniformDelaySampler)
    assert isinstance(exponential, ExponentialDelaySampler)
    assert isinstance(gaussian, GaussianDelaySampler)


def test_create_accepts_none():
    assert DelaySampler.create(None) is None


def test_same_seed_produces_same_sequence_per_sampler():
    first = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)
    second = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)

    assert first.sample(8) == second.sample(8)


def test_constant_sampler_uses_seconds_helpers():
    sampler = ConstantDelaySampler(delay=0.25)

    assert sampler.sample(3) == [0.25, 0.25, 0.25]
    assert sampler.sample_one() == 0.25


def test_gaussian_sampler_never_returns_negative_seconds():
    sampler = GaussianDelaySampler(mean=0, stddev=0.1, seed=0)

    assert all(delay >= 0 for delay in sampler.sample(100))


def test_invalid_ranges_raise_clear_errors():
    with pytest.raises(ValueError, match="min_delay must be <="):
        UniformDelaySampler(min_delay=0.2, max_delay=0.1)

    with pytest.raises(ValueError, match="rate must be > 0"):
        ExponentialDelaySampler(rate=0)


def test_num_samples_must_be_non_negative_int():
    sampler = ConstantDelaySampler(delay=1)

    with pytest.raises(TypeError, match="num_samples must be an int"):
        sampler.sample(1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_samples must be >= 0"):
        sampler.sample(-1)


class _FakeEnv:
    """Minimal non-gym env exposing the chunk_step/reset surface."""

    def chunk_step(self, *args, **kwargs):
        return "stepped"

    def reset(self, *args, **kwargs):
        return "obs", {}


# Mock gymnasium and its transitive imports for unit-test environments that
# do not install the embodied extras. A minimal gym.Wrapper shim is enough
# because InsertDelay only delegates to self.env.


class _FakeGymEnv:
    pass


class _FakeGymWrapper:
    def __init__(self, env):
        self.env = env


_fake_gym = MagicMock()
_fake_gym.Env = _FakeGymEnv
_fake_gym.Wrapper = _FakeGymWrapper

if "gymnasium" not in sys.modules:
    sys.modules["gymnasium"] = _fake_gym
if "imageio" not in sys.modules:
    sys.modules["imageio"] = MagicMock()


def _delayed_env(delay: float):
    from rlinf.envs.wrappers import InsertDelay

    return InsertDelay(
        _FakeEnv(), OmegaConf.create({"type": "constant", "delay": delay})
    )


def test_chunk_step_does_not_block_the_caller():
    env = _delayed_env(0.5)

    start = time.monotonic()
    assert env.chunk_step() == "stepped"
    elapsed = time.monotonic() - start

    # The delay is sampled, not slept: blocking here would stall the event loop.
    assert elapsed < 0.05


def test_wait_delay_waits_out_the_accumulated_delay():
    env = _delayed_env(0.05)
    env.chunk_step()
    env.chunk_step()

    start = time.monotonic()
    asyncio.run(env.wait_delay())
    elapsed = time.monotonic() - start

    # Both sampled delays are paid, never dropped.
    assert elapsed == pytest.approx(0.1, abs=0.03)


def test_wait_delay_yields_to_other_coroutines():
    env = _delayed_env(0.2)
    env.chunk_step()
    progressed = []

    async def main():
        async def ticker():
            for _ in range(4):
                await asyncio.sleep(0.01)
                progressed.append(1)

        await asyncio.gather(env.wait_delay(), ticker())

    asyncio.run(main())
    # A blocking sleep would have starved the ticker entirely.
    assert len(progressed) == 4


def test_wait_delay_is_a_noop_when_nothing_is_pending():
    env = _delayed_env(0.5)

    start = time.monotonic()
    asyncio.run(env.wait_delay())

    assert time.monotonic() - start < 0.05


def test_delay_metrics_report_every_sample():
    env = _delayed_env(0.03)
    env.chunk_step()
    env.reset()

    metrics = env.insert_delay_metrics()

    assert metrics.tolist() == pytest.approx([0.03, 0.03])
    assert env.insert_delay_metrics().numel() == 0


class _FakeApxInfModel:
    action_horizon = 10
    action_dim = 32
    num_views = 2
    image_size = 224

    def __init__(self, output_shape=(10, 32)):
        self.output_shape = output_shape
        self.calls = []
        self.closed = False

    def infer_rgb(self, rgb_u8, layout, token_ids, *, noise=None):
        self.calls.append((rgb_u8, layout, token_ids, noise))
        offset = len(self.calls) * 1000
        return (
            np.arange(np.prod(self.output_shape), dtype=np.float32).reshape(
                self.output_shape
            )
            + offset
        )

    def close(self):
        self.closed = True


class _FakeApxInfProcessor:
    def __init__(self):
        self.preprocess_calls = []
        self.postprocess_calls = []

    def preprocess_batch(self, env_obs, *, num_views, image_size):
        self.preprocess_calls.append((env_obs, num_views, image_size))
        prepared = []
        for index in range(len(env_obs["task_descriptions"])):
            prepared.append(
                {
                    "rgb_u8": np.full(
                        (num_views, image_size, image_size, 3),
                        index,
                        dtype=np.uint8,
                    ),
                    "token_ids": np.array([index, index + 1], dtype=np.uint32),
                    "state": np.full(32, index, dtype=np.float32),
                }
            )
        return prepared

    def postprocess_batch(self, normalized_actions, prepared):
        self.postprocess_calls.append((normalized_actions.copy(), prepared))
        return torch.from_numpy(normalized_actions[:, :5, :7].copy())


def _apxinf_model_cfg(**apxinf_overrides):
    apxinf = {
        "action_horizon": 10,
        "num_flow_steps": 5,
        "noise_source": "apxinf",
        "seed": 0,
        **apxinf_overrides,
    }
    return OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": "/not/loaded/in/unit/test",
            "num_action_chunks": 5,
            "action_dim": 7,
            "openpi": {
                "config_name": "pi05_libero",
                "num_steps": 5,
                "noise_method": "flow_sde",
                "noise_level": 0.3,
            },
            "apxinf": apxinf,
        }
    )


def _apxinf_env_obs(batch_size=2):
    return {
        "main_images": torch.zeros(batch_size, 8, 8, 3, dtype=torch.uint8),
        "wrist_images": torch.ones(batch_size, 8, 8, 3, dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(batch_size, 8),
        "task_descriptions": [f"task {index}" for index in range(batch_size)],
    }


def _apxinf_adapter(*, model=None, processor=None, **apxinf_overrides):
    return OpenPIApxInfAdapter(
        _apxinf_model_cfg(**apxinf_overrides),
        "cpu",
        model=model or _FakeApxInfModel(),
        processor=processor or _FakeApxInfProcessor(),
    )


def test_apxinf_strips_openpi_prompt_padding_before_l1_inference():
    transformed = {
        "tokenized_prompt": np.array([2, 42, 108, 0, 0], dtype=np.int32),
        "tokenized_prompt_mask": np.array([True, True, True, False, False]),
    }

    tokens = _active_token_ids(transformed)

    np.testing.assert_array_equal(tokens, np.array([2, 42, 108], dtype=np.uint32))
    assert tokens.flags.c_contiguous


def test_apxinf_calls_l1_infer_rgb_and_delegates_pre_and_postprocessing():
    model = _FakeApxInfModel()
    processor = _FakeApxInfProcessor()
    adapter = _apxinf_adapter(model=model, processor=processor)
    env_obs = _apxinf_env_obs()

    actions, result = adapter.predict_action_batch(env_obs, mode="eval")

    assert actions.shape == (2, 5, 7)
    assert actions.dtype == torch.float32
    assert processor.preprocess_calls == [(env_obs, 2, 224)]
    assert len(model.calls) == 2
    assert model.calls[0][0].shape == (2, 224, 224, 3)
    assert model.calls[0][0].dtype == np.uint8
    assert model.calls[0][1] == "nhwc"
    assert model.calls[0][2].dtype == np.uint32
    assert model.calls[0][3] is None
    normalized = processor.postprocess_calls[0][0]
    assert normalized.shape == (2, 10, 32)
    assert len(result["apxinf_timing"]) == 2


def test_apxinf_explicit_noise_is_split_and_forwarded_exactly():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model, noise_source="observation")
    env_obs = _apxinf_env_obs()
    env_obs["noise"] = torch.arange(2 * 10 * 32, dtype=torch.float32).reshape(2, 10, 32)

    adapter.predict_action_batch(env_obs)

    np.testing.assert_array_equal(model.calls[0][3], env_obs["noise"][0].numpy())
    np.testing.assert_array_equal(model.calls[1][3], env_obs["noise"][1].numpy())


def test_apxinf_observation_noise_is_required():
    adapter = _apxinf_adapter(noise_source="observation")
    with pytest.raises(ValueError, match="requires env_obs"):
        adapter.predict_action_batch(_apxinf_env_obs())


def test_apxinf_observation_noise_does_not_override_other_noise_sources():
    env_obs = _apxinf_env_obs()
    explicit_noise = torch.full((2, 10, 32), 123.0)
    env_obs["noise"] = explicit_noise

    apxinf_model = _FakeApxInfModel()
    _apxinf_adapter(model=apxinf_model, noise_source="apxinf").predict_action_batch(
        env_obs
    )
    assert all(call[3] is None for call in apxinf_model.calls)

    torch_model = _FakeApxInfModel()
    torch_adapter = _apxinf_adapter(model=torch_model, noise_source="torch")
    torch_adapter.predict_action_batch(env_obs)
    assert all(call[3] is not None for call in torch_model.calls)
    for index, call in enumerate(torch_model.calls):
        assert not np.array_equal(call[3], explicit_noise[index].numpy())


def test_apxinf_torch_noise_is_reproducible_and_has_model_shape():
    model_a = _FakeApxInfModel()
    model_b = _FakeApxInfModel()
    adapter_a = _apxinf_adapter(model=model_a, noise_source="torch", seed=7)
    adapter_b = _apxinf_adapter(model=model_b, noise_source="torch", seed=7)

    adapter_a.predict_action_batch(_apxinf_env_obs())
    adapter_b.predict_action_batch(_apxinf_env_obs())

    assert model_a.calls[0][3].shape == (10, 32)
    np.testing.assert_array_equal(model_a.calls[0][3], model_b.calls[0][3])
    np.testing.assert_array_equal(model_a.calls[1][3], model_b.calls[1][3])


def test_apxinf_rejects_bad_normalized_action_shape():
    adapter = _apxinf_adapter(model=_FakeApxInfModel(output_shape=(10, 7)))
    with pytest.raises(ValueError, match="normalized actions have shape"):
        adapter.predict_action_batch(_apxinf_env_obs(batch_size=1))


def test_apxinf_rejects_mismatched_openpi_and_apxinf_flow_steps():
    with pytest.raises(ValueError, match="must match OpenPI num_steps"):
        _apxinf_adapter(num_flow_steps=10)


def test_apxinf_rejects_training_mode():
    adapter = _apxinf_adapter()
    with pytest.raises(ValueError, match="eval-only"):
        adapter.predict_action_batch(_apxinf_env_obs(), mode="train")


def test_apxinf_close_delegates_to_model():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model)
    adapter.close()
    assert model.closed


def _stub_apxinf_robo(monkeypatch, resolved_tactics=None):
    """Install a fake ``apxinf_robo`` and record what ``_load_model`` asks it for."""
    seen = {}

    def load_bare_model(path, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _FakeApxInfModel()

    def resolve_tactics(device, precision, **kwargs):
        seen["resolve"] = {"device": device, "precision": precision, **kwargs}
        return resolved_tactics

    module = ModuleType("apxinf_robo")
    module.load_bare_model = load_bare_model
    engine = ModuleType("apxinf_robo.engine")
    engine.resolve_tactics = resolve_tactics
    module.engine = engine
    monkeypatch.setitem(sys.modules, "apxinf_robo", module)
    monkeypatch.setitem(sys.modules, "apxinf_robo.engine", engine)
    return seen


def test_apxinf_loads_through_the_apxinf_robo_l1_entry_point(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(_apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor())

    assert seen["path"] == Path("/not/loaded/in/unit/test")
    kwargs = seen["kwargs"]
    assert kwargs["model"] == "pi05"
    assert kwargs["device"] == "cpu"
    assert kwargs["precision"] == "bf16"
    assert kwargs["action_horizon"] == 10
    assert kwargs["num_flow_steps"] == 5
    assert kwargs["sampling_seed"] == 0
    # Left out so load_bare_model selects the tuned tactics.
    assert "tactics" not in kwargs
    assert "resolve" not in seen


def test_apxinf_a_configured_tactics_file_wins_over_the_default_selection(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(tactics="/mine.json"), "cpu", processor=_FakeApxInfProcessor()
    )

    assert seen["kwargs"]["tactics"] == "/mine.json"
    assert "resolve" not in seen


def test_apxinf_an_explicit_weights_file_resolves_tactics_from_the_checkpoint_dir(
    monkeypatch,
):
    seen = _stub_apxinf_robo(monkeypatch, resolved_tactics="/ckpt/tactics.json")

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(checkpoint="/ckpt/model-00001-of-00002.safetensors"),
        "cpu",
        processor=_FakeApxInfProcessor(),
    )

    # The weights file goes to the loader, the directory to the tactics lookup:
    # keying the lookup on the file would miss a checkpoint-local tactics.json.
    assert seen["path"] == Path("/ckpt/model-00001-of-00002.safetensors")
    assert seen["resolve"]["model_dir"] == Path("/not/loaded/in/unit/test")
    assert seen["resolve"]["precision"] == "bf16"
    assert seen["kwargs"]["tactics"] == "/ckpt/tactics.json"


def test_apxinf_a_missing_apxinf_robo_names_what_to_install(monkeypatch):
    # ``None`` in sys.modules is how CPython marks an import as unavailable.
    monkeypatch.setitem(sys.modules, "apxinf_robo", None)

    with pytest.raises(ImportError, match="apxinf_robo"):
        OpenPIApxInfAdapter(
            _apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor()
        )


def _cosmos3_sglang_cfg(batching_max_size=None):
    server = (
        {} if batching_max_size is None else {"batching_max_size": batching_max_size}
    )
    return OmegaConf.create(
        {
            "rollout": {
                "model": {"num_action_chunks": 16},
                "sglang": {"server": server},
            },
            "env": {"eval": {"env_type": "libero"}},
        }
    )


def test_cosmos3_sglang_requests_group_envs_by_prompt_up_to_the_server_batch():
    # The Cosmos3 server rejects a batch whose prompts tokenize to different
    # lengths, and one larger than its --batching-max-size.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(batching_max_size=2), rank=0)
    tasks = ["pick the bowl", "open the drawer", "pick the bowl", "pick the bowl"]

    groups = adapter.request_groups({"task_descriptions": tasks})

    assert groups == [[0, 2], [3], [1]]


def test_cosmos3_sglang_requests_default_to_one_env_like_sglang():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    groups = adapter.request_groups({"task_descriptions": ["a", "a", "a"]})

    assert groups == [[0], [1], [2]]


def test_sglang_request_groups_round_trip_to_env_order():
    from rlinf.models.embodiment.sglang_adapter import (
        gather_env_rows,
        select_env_rows,
    )

    env_obs = {
        "main_images": torch.arange(5).view(5, 1),
        "task_descriptions": ["a", "b", "a", "a", "b"],
        "wrist_images": None,
        "_rlinf_stage_id": 1,
    }
    groups = [[0, 2], [3], [1, 4]]

    parts = [select_env_rows(env_obs, group) for group in groups]
    assert parts[2]["task_descriptions"] == ["b", "b"]
    assert parts[0]["_rlinf_stage_id"] == 1 and parts[0]["wrist_images"] is None

    # Each "request" answers with its envs' rows; gathering restores env order.
    order = [index for group in groups for index in group]
    actions = gather_env_rows([p["main_images"] * 10 for p in parts], order)
    info = gather_env_rows([{"x": {"y": p["main_images"]}} for p in parts], order)
    assert torch.equal(actions, torch.arange(5).view(5, 1) * 10)
    assert torch.equal(info["x"]["y"], torch.arange(5).view(5, 1))


def test_cosmos3_sglang_response_keeps_every_env_in_input_order():
    # The action envelope carries one ``data`` entry per env of the request.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    def entry(input_index, gripper):
        values = np.zeros((16, 12), dtype=np.float32)
        values[:, 3] = 1.0  # rot6d columns (1, 0, 0) and (0, 1, 0): no rotation
        values[:, 7] = 1.0
        values[:, 9] = gripper
        return {"input_index": input_index, "action": {"values": values}}

    actions, _ = adapter.parse_response(
        {"data": [entry(1, 0.5), entry(0, -0.5)]}, state={}
    )

    assert actions.shape == (2, 16, 7)
    assert torch.all(actions[0, :, 6] == -0.5)
    assert torch.all(actions[1, :, 6] == 0.5)


@pytest.mark.parametrize("step", [0, 4, 9])
def test_lingbotvlav2_sde_has_finite_first_and_last_step_density(step):
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
        gaussian_logprob,
    )

    x = torch.zeros(2, 50, 55)
    velocity = torch.ones_like(x, requires_grad=True)
    times = torch.linspace(1, 0, 11)
    time, delta = times[step], times[step] - times[step + 1]
    mean, std = flow_sde_transition(x, velocity, time, delta, 0.3)
    assert torch.isfinite(mean).all() and std > 0
    sample = (mean + std).detach()
    score = gaussian_logprob(sample, mean, std)
    expected = -0.5 - std.log() - 0.5 * np.log(2 * np.pi)
    torch.testing.assert_close(
        score, torch.full_like(score, expected), atol=1e-5, rtol=0
    )
    score.sum().backward()
    assert torch.isfinite(velocity.grad).all()


def test_lingbotvlav2_zero_noise_recovers_flow_ode():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
    )

    x, velocity = torch.randn(2, 50, 55), torch.randn(2, 50, 55)
    mean, std = flow_sde_transition(
        x, velocity, torch.tensor(0.5), torch.tensor(0.1), 0
    )
    torch.testing.assert_close(mean, x - 0.1 * velocity)
    assert std == 0


def test_lingbotvlav2_replay_reproduces_the_sampled_sde_step():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        sample_with_one_sde_step,
        score_sde_step,
    )

    weight = torch.nn.Parameter(torch.tensor(0.5))

    def velocity_fn(x, time):
        return weight * x + time.view(-1, 1, 1)

    torch.manual_seed(0)
    times = torch.linspace(1, 0, 11)
    noise = torch.randn(3, 50, 55)
    sde_steps = torch.tensor([0, 4, 9])
    with torch.no_grad():
        _, states, logprobs = sample_with_one_sde_step(
            noise, velocity_fn, times, 0.3, sde_steps
        )
        # The ODE over the first nine steps reaches the last step's input.
        before_last, _, _ = sample_with_one_sde_step(
            noise, velocity_fn, times[:10], 0.3, None
        )
    torch.testing.assert_close(states[0, 0], noise[0], rtol=0, atol=0)
    torch.testing.assert_close(states[2, 0], before_last[2], rtol=0, atol=0)

    replay = score_sde_step(states, velocity_fn, times, sde_steps, 0.3)
    torch.testing.assert_close(replay, logprobs, rtol=0, atol=0)
    replay.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad)


def test_lingbotvlav2_rl_trains_the_action_expert_but_not_its_routers():
    from rlinf.models.embodiment.lingbotvlav2.utils import is_rl_trainable

    layer = "model.qwenvl_with_expert.qwen_expert.model.layers.3.mlp"
    assert not is_rl_trainable(f"{layer}.gate.weight")
    assert is_rl_trainable(f"{layer}.experts.gate_proj")
    assert is_rl_trainable(f"{layer}.shared_expert.gate_proj.weight")
    assert is_rl_trainable("model.action_out_proj.weight")
    assert not is_rl_trainable(
        "model.qwenvl_with_expert.qwenvl.model.layers.0.mlp.gate_proj.weight"
    )


def _lingbotvlav2_ppo_cfg(overrides: dict):
    """The PPO settings LingBot-VLA V2 accepts, with dotted-key overrides."""
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "only_eval": False},
            "actor": {
                "model": {"model_type": "lingbotvlav2", "precision": "fp32"},
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "cast_forward_inputs": False,
                    },
                },
            },
            "rollout": {"model": {"precision": "bf16"}},
            "algorithm": {"logprob_type": "token_level", "reward_type": "chunk_level"},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("algorithm.reward_type", "action_level", "reward_type=chunk_level"),
        ("actor.fsdp_config.strategy", "fsdp", "strategy=fsdp2"),
        ("actor.model.precision", "bf16", "actor.model.precision=fp32"),
        ("actor.fsdp_config.mixed_precision.param_dtype", "fp32", "param_dtype=bf16"),
        (
            "actor.fsdp_config.mixed_precision.cast_forward_inputs",
            True,
            "cast_forward_inputs",
        ),
        ("rollout.model.precision", "fp32", "rollout.model.precision=bf16"),
    ],
)
def test_lingbotvlav2_rejects_unsupported_ppo_settings(key, value, message):
    from rlinf.config import validate_embodied_cfg

    with pytest.raises(ValueError, match=message):
        validate_embodied_cfg(_lingbotvlav2_ppo_cfg({key: value}))


def test_lingbotvlav2_treats_a_missing_cast_forward_inputs_as_the_fsdp_default():
    from rlinf.config import validate_embodied_cfg

    cfg = _lingbotvlav2_ppo_cfg({})
    del cfg.actor.fsdp_config.mixed_precision["cast_forward_inputs"]
    with pytest.raises(ValueError, match="cast_forward_inputs"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_eval_rejects_fp32_rollout_weights():
    from rlinf.config import validate_embodied_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied_eval", "only_eval": True},
            "rollout": {
                "model": {
                    "model_type": "lingbotvlav2",
                    "num_action_chunks": 50,
                    "precision": "fp32",
                }
            },
        }
    )
    with pytest.raises(ValueError, match="rollout.model.precision=bf16"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_smoke_config_composes(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", "/explicit/asset")
    monkeypatch.setenv("LINGBOT_VLA_V2_PATH", "/explicit/lingbot-vla-v2")
    with initialize_config_dir(
        config_dir=str(root / "tests/e2e_tests/embodied"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_ppo_lingbotvlav2")
    OmegaConf.resolve(cfg)
    assert dict(cfg.cluster.component_placement) == {"actor, env, rollout": "0-1"}
    assert cfg.actor.model.model_type == "lingbotvlav2"
    assert cfg.actor.model.action_dim == 14
    assert cfg.actor.model.num_action_chunks == 50
    assert cfg.actor.model.precision == "fp32" and cfg.rollout.model.precision == "bf16"
    assert not cfg.actor.fsdp_config.mixed_precision.cast_forward_inputs
    assert cfg.actor.model.lingbotvlav2.stats_path.startswith(
        "/explicit/lingbot-vla-v2/"
    )
    assert cfg.algorithm.adv_type == "gae" and cfg.algorithm.loss_type == "actor_critic"
    assert cfg.runner.max_steps == 2 and cfg.env.train.total_num_envs == 4


@pytest.fixture
def native_mixture_policy_io(tmp_path):
    from rlinf.models.embodiment.openpi.mixture_io import MixturePolicyIO

    schema = {
        "action": {
            "transform": "quantile",
            "q01": [-2, -4, 0],
            "q99": [2, 4, 1],
            "passthrough_indices": [2],
        },
        "state": {
            "transform": "quantile",
            "q01": [0, 0, 0],
            "q99": [20, 20, 1],
            "passthrough_indices": [2],
        },
        "adapter": {
            "kind": "joint_relative",
            "joint_action_indices": [0, 1],
            "joint_state_indices": [0, 1],
            "gripper_action_indices": [2],
            "gripper_state_indices": [2],
            "gripper_open": 1.0,
            "gripper_closed": 0.0,
        },
        "cameras": {"base_0_rgb": "observation.images.primary"},
        "control_mode": "joint_relative",
        "fps": 30,
    }
    manifest = {
        "version": 2,
        "action_horizon": 2,
        "action_dim": 5,
        "schemas": {"test": schema},
    }
    (tmp_path / "normalization.json").write_text(json.dumps(manifest))
    return MixturePolicyIO(tmp_path, "test", action_dim=5)


class _MixtureTokenizer:
    """Stand in for the optional upstream tokenizer at the package boundary."""

    def tokenize(self, prompt, state):
        return np.array([len(prompt), len(state)]), np.array([True, True])


def test_native_mixture_input_matches_shared_training_preparation(
    native_mixture_policy_io,
):
    from rlinf.models.embodiment.openpi.mixture_io import (
        build_observation,
        build_prompt,
    )

    io = native_mixture_policy_io
    io._tokenizer = _MixtureTokenizer()
    image = np.full((40, 80, 3), 128, dtype=np.uint8)
    raw_state = np.array([2.0, 5.0, 0.8], dtype=np.float32)
    images = {"base_0_rgb": image}
    task = "Pick up the cube."
    state = np.array([-0.8, -0.5, 0.2, 0, 0], dtype=np.float32)
    expected = build_observation(
        state, images, build_prompt("test", "joint_relative", 30, task), io._tokenizer
    )

    actual = io.prepare_observation(raw_state, images, task)

    for key in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
        np.testing.assert_allclose(actual[key], expected[key])
    for slot in expected["image"]:
        np.testing.assert_array_equal(actual["image"][slot], expected["image"][slot])
        assert actual["image_mask"][slot] == expected["image_mask"][slot]
    assert actual["image"]["base_0_rgb"].shape == (224, 224, 3)
    np.testing.assert_array_equal(actual["image"]["base_0_rgb"][:56], -1)
    assert not actual["image_mask"]["left_wrist_0_rgb"]


def test_native_mixture_decode_uses_explicit_original_state(native_mixture_policy_io):
    io = native_mixture_policy_io
    io._tokenizer = _MixtureTokenizer()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    state_a = np.array([[2.0, 5.0, 0.8]], dtype=np.float32)
    state_b = np.array([[20.0, 50.0, 0.2]], dtype=np.float32)
    env = {
        "states": state_a,
        "main_images": image[None],
        "task_descriptions": ["Pick up the cube."],
    }
    io.batch_observation(env)
    io.batch_observation({**env, "states": state_b})
    actions = np.array(
        [[[1, 2, 0.25, 999, 999], [3, 4, 0.75, 999, 999]]], dtype=np.float32
    )

    decoded_a = io.decode(actions, state_a)
    decoded_b = io.decode(actions, state_b)

    np.testing.assert_allclose(decoded_a, [[[4, 13, 0.75], [8, 21, 0.25]]])
    np.testing.assert_allclose(decoded_b, [[[22, 58, 0.75], [26, 66, 0.25]]])
    np.testing.assert_array_equal(state_a, [[2.0, 5.0, np.float32(0.8)]])
    assert decoded_a.shape == (1, 2, 3)


def test_native_mixture_env_output_uses_native_reference_and_chunk(
    native_mixture_policy_io,
):
    from rlinf.models.embodiment.openpi.env_io import EnvIO

    env_io = EnvIO()
    env_io.action_chunk = 1
    env_io.device = torch.device("cpu")
    env_io.setup_mixture_io(native_mixture_policy_io)
    model_actions = torch.tensor([[[1.0, 2.0, 0.25, 999, 999], [3, 4, 0.75, 999, 999]]])
    raw_state = torch.tensor([[2.0, 5.0, 0.8]])

    actual = env_io.decode_actions(model_actions, raw_state)

    torch.testing.assert_close(actual, torch.tensor([[[4.0, 13.0, 0.75]]]))
    with pytest.raises(ValueError, match="original observation state"):
        env_io._predict_eval(SimpleNamespace(state=raw_state))


def test_native_mixture_eval_factory_installs_prepared_schema(
    native_mixture_policy_io, tmp_path
):
    from rlinf.models.embodiment.openpi import _install_transforms
    from rlinf.models.embodiment.openpi.env_io import EnvIO

    model = EnvIO()
    model.action_dim = 5
    model.action_horizon = 2
    model.max_token_len = 200
    cfg = OmegaConf.create(
        {
            "openpi": {
                "task": "eval",
                "mixture": {"manifest_dir": str(tmp_path), "schema_id": "test"},
            }
        }
    )

    assert _install_transforms(model, cfg, "native_mixture") is model
    assert model._mixture_io.schema_id == "test"
    assert model._mixture_io.schema == native_mixture_policy_io.schema
    model.action_horizon = 3
    with pytest.raises(ValueError, match="Prepared action horizon"):
        _install_transforms(model, cfg, "native_mixture")


@pytest.mark.parametrize("task", ["rl", "dagger", "dsrl"])
def test_native_mixture_factory_rejects_unwired_rollout_tasks(task):
    from rlinf.models.embodiment.openpi import _install_transforms

    cfg = OmegaConf.create({"openpi": {"task": task}})
    with pytest.raises(ValueError, match="currently supports task=eval"):
        _install_transforms(None, cfg, "native_mixture")


def test_native_mixture_rejects_bound_model_dimension(
    native_mixture_policy_io, tmp_path
):
    from rlinf.models.embodiment.openpi.mixture_io import MixturePolicyIO

    with pytest.raises(ValueError, match="Prepared action_dim 5 differs from model 6"):
        MixturePolicyIO(tmp_path, "test", action_dim=6)


def test_native_mixture_verifies_normalization_in_checkpoint_assets(
    native_mixture_policy_io, tmp_path
):
    from rlinf.models.embodiment.openpi.mixture_io import MixturePolicyIO

    normalization = tmp_path / "normalization.json"
    contract = {
        "files": {
            "normalization.json": hashlib.sha256(
                normalization.read_bytes()
            ).hexdigest(),
            "train.jsonl": "unused-training-manifest-hash",
        }
    }
    (tmp_path / "contract.json").write_text(json.dumps(contract))
    assert not (tmp_path / "train.jsonl").exists()
    restored = MixturePolicyIO(tmp_path, "test", action_dim=5)
    assert restored.schema == native_mixture_policy_io.schema

    modified = json.loads(normalization.read_text())
    modified["schemas"]["test"]["action"]["q99"][0] = 100
    normalization.write_text(json.dumps(modified))
    with pytest.raises(
        ValueError, match="normalization.json differs from its contract"
    ):
        MixturePolicyIO(tmp_path, "test", action_dim=5)


def test_native_mixture_factory_rejects_rtc_without_anchor_rebasing():
    from rlinf.models.embodiment.openpi import _install_transforms

    cfg = OmegaConf.create({"openpi": {"task": "eval", "rtc_enabled": True}})
    with pytest.raises(ValueError, match="RTC requires rebasing previous actions"):
        _install_transforms(None, cfg, "native_mixture")


def test_official_checkpoint_export_restores_shared_weights(tmp_path):
    safetensors = pytest.importorskip("safetensors")
    from safetensors.torch import load_model

    from rlinf.models.embodiment.openpi_official.checkpoint import export_core_weights

    class TiedCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(7, 4)
            self.head = torch.nn.Linear(4, 7, bias=False)
            self.head.weight = self.embedding.weight

        def forward(self, tokens):
            return self.head(self.embedding(tokens))

    source = TiedCore()
    actor_state = {
        f"core.{name}": value.clone() for name, value in source.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    export_core_weights(TiedCore(), actor_state, path)
    restored = TiedCore()
    load_model(restored, path)
    assert restored.embedding.weight is restored.head.weight
    tokens = torch.tensor([[0, 3, 6]])
    torch.testing.assert_close(restored(tokens), source(tokens), atol=0, rtol=0)
    with safetensors.safe_open(path, framework="pt") as stored:
        assert len(stored.keys()) == 1
        assert stored.metadata() == {"head.weight": "embedding.weight"}
    assert not path.with_suffix(".safetensors.partial").exists()


def test_official_template_supports_the_shared_model_factory():
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from rlinf.config import (
        SUPPORTED_TRAINING_BACKENDS,
        validate_fsdp_cfg,
        validate_sft_cfg,
    )

    directory = Path(__file__).resolve().parents[2] / "examples/sft/config"
    with initialize_config_dir(config_dir=str(directory), version_base="1.1"):
        cfg = compose(config_name="franka_pickup_sft_openpi_official")
    cfg = validate_sft_cfg(cfg)
    assert cfg.actor.training_backend in SUPPORTED_TRAINING_BACKENDS
    cfg.actor = validate_fsdp_cfg(cfg.actor)
    assert cfg.actor.fsdp_config.strategy == "fsdp2"
    cfg = cfg.actor.model
    model_type = "test_official_template_factory"

    def build_model(model_cfg, dtype):
        assert dtype is None
        return torch.nn.Linear(2, 1, bias=False)

    register_model(model_type, build_model, force=True)
    cfg.model_type = model_type
    with open_dict(cfg):
        cfg.load_to_device = False
    model = get_model(cfg)
    assert model.weight.shape == (1, 2)


def test_official_checkpoint_export_rejects_inconsistent_actor_state(tmp_path):
    pytest.importorskip("safetensors")
    from rlinf.models.embodiment.openpi_official.checkpoint import export_core_weights

    core = torch.nn.ModuleDict(
        {
            "embedding": torch.nn.Embedding(3, 2),
            "head": torch.nn.Linear(2, 3, bias=False),
        }
    )
    core["head"].weight = core["embedding"].weight
    actor_state = {
        f"core.{name}": value.clone() for name, value in core.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    with pytest.raises(ValueError, match="only core"):
        export_core_weights(core, {"other.weight": torch.ones(2)}, path)
    missing = dict(actor_state)
    del missing["core.head.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        export_core_weights(core, missing, path)
    actor_state["core.head.weight"] += 1
    with pytest.raises(ValueError, match="Shared core parameter values differ"):
        export_core_weights(core, actor_state, path)
    assert not path.exists()


def test_official_trajectory_loss_ignores_padding_and_missing_targets(monkeypatch):
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.openpi_official.policy import OfficialOpenPiPolicy

    upstream = ModuleType("openpi.models.model")
    upstream.Observation = SimpleNamespace(from_dict=lambda observation: observation)
    monkeypatch.setitem(sys.modules, "openpi.models.model", upstream)

    class RegressionCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prediction = torch.nn.Parameter(torch.zeros(2, 16, 8))

        def forward(self, observation, actions, noise=None, time=None):
            return (self.prediction - actions).square()

    policy = OfficialOpenPiPolicy.__new__(OfficialOpenPiPolicy)
    torch.nn.Module.__init__(policy)
    policy.arm_action_dim = None
    policy.core = RegressionCore()
    actions = torch.full((2, 16, 8), 1_000_000.0)
    actions[0, 0, 0] = 2
    actions[1, 0, :2] = torch.tensor([3.0, 4.0])
    mask = torch.zeros_like(actions, dtype=torch.bool)
    mask[0, 0, 0] = True
    mask[1, 0, :2] = True
    batch = {"observation": {}, "actions": actions, "action_loss_mask": mask}
    loss = policy(ForwardType.SFT, data=batch)
    output = policy(
        ForwardType.SFT,
        data=batch,
        return_loss_statistics=True,
        loss_statistic_slices=(slice(None), slice(0, 7), slice(7, 8)),
    )
    torch.testing.assert_close(output["loss"], loss)
    assert not output["loss_statistics"].requires_grad
    torch.testing.assert_close(
        output["loss_statistics"],
        torch.tensor(
            [
                [[4, 1, 1], [4, 1, 1], [0, 0, 0]],
                [[12.5, 1, 2], [12.5, 1, 2], [0, 0, 0]],
            ],
            dtype=torch.float64,
        ),
    )
    output["loss"].backward()
    gradient_with_statistics = policy.core.prediction.grad.clone()
    policy.core.prediction.grad = None
    assert loss.item() == pytest.approx(8.25)
    loss.backward()
    expected_gradient = torch.zeros_like(actions)
    expected_gradient[0, 0, 0] = -2
    expected_gradient[1, 0, :2] = torch.tensor([-1.5, -2.0])
    torch.testing.assert_close(policy.core.prediction.grad, expected_gradient)
    torch.testing.assert_close(gradient_with_statistics, expected_gradient)

    batch["actions"] = actions.masked_fill(~mask, -12.0)
    assert policy(ForwardType.SFT, data=batch).item() == pytest.approx(8.25)
    del batch["action_loss_mask"]
    torch.testing.assert_close(
        policy(ForwardType.SFT, data=batch), batch["actions"].square().mean()
    )


def test_official_dataset_loss_pools_counts_across_microbatches_and_ranks(monkeypatch):
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    worker = object.__new__(FSDPVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {"data": {"official": {"recipe": "realized_trajectory"}}}
    )
    schemas = ["a", "b", "absent"]
    totals = torch.zeros(3, 3, 3, dtype=torch.float64)
    # Rank 0 sees two microbatches of a, and no samples of b.
    for means in ([2.0], [4.0, 6.0]):
        statistics = torch.zeros(len(means), 3, 3, dtype=torch.float64)
        statistics[:, :2, 0] = torch.tensor(means)[:, None]
        statistics[:, :2, 1:] = 1
        worker._accumulate_dataset_loss(
            totals, {"sample_schema": ["a"] * len(means)}, statistics, schemas
        )
    remote = torch.zeros_like(totals)
    remote[0, :2] = torch.tensor([8.0, 1.0, 7.0])
    remote[1] = torch.tensor([[10.0, 1, 8], [9.0, 1, 7], [17.0, 1, 1]])
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda values: values.add_(remote)
    )
    metrics = worker._reduce_dataset_loss(totals, schemas)
    assert metrics["loss_by_dataset/a"] == pytest.approx(5.0)
    assert metrics["loss_by_dataset/a/samples"] == 4
    assert metrics["loss_by_dataset/a/mask_elements"] == 10
    assert metrics["loss_by_dataset/b"] == 10
    assert metrics["loss_by_dataset/b/gripper1"] == 17
    assert "loss_by_dataset/a/gripper1" not in metrics
    assert not any("absent" in key for key in metrics)


@pytest.mark.parametrize("arm_dim", [7, 9])
def test_official_action_groups_keep_gripper_weight(monkeypatch, arm_dim):
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.openpi_official.policy import OfficialOpenPiPolicy

    upstream = ModuleType("openpi.models.model")
    upstream.Observation = SimpleNamespace(from_dict=lambda observation: observation)
    monkeypatch.setitem(sys.modules, "openpi.models.model", upstream)

    class RegressionCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prediction = torch.nn.Parameter(torch.zeros(2, 16, 32))

        def forward(self, observation, actions, noise=None, time=None):
            return (self.prediction - actions).square()

    policy = OfficialOpenPiPolicy.__new__(OfficialOpenPiPolicy)
    torch.nn.Module.__init__(policy)
    policy.core = RegressionCore()
    policy.arm_action_dim = arm_dim
    actions = torch.full((2, 16, 32), 1_000_000.0)
    actions[0, :2, :arm_dim] = 2
    actions[0, :2, arm_dim] = 4
    actions[1, 0, :arm_dim] = 3
    actions[1, 0, arm_dim] = 1
    mask = torch.zeros_like(actions, dtype=torch.bool)
    mask[0, :2, : arm_dim + 1] = True
    mask[1, 0, : arm_dim + 1] = True
    batch = {"observation": {}, "actions": actions, "action_loss_mask": mask}
    output = policy(ForwardType.SFT, data=batch, return_loss_statistics=True)
    assert output["loss"].item() == pytest.approx(6.75)
    torch.testing.assert_close(
        output["loss_statistics"][:, 0, 0],
        torch.tensor([5.5, 8.0], dtype=torch.float64),
    )
    output["loss"].backward()
    expected = torch.zeros_like(actions)
    expected[0, :2, :arm_dim] = -0.875 / arm_dim
    expected[0, :2, arm_dim] = -0.25
    expected[1, 0, :arm_dim] = -2.625 / arm_dim
    expected[1, 0, arm_dim] = -0.125
    torch.testing.assert_close(policy.core.prediction.grad, expected)
    batch["actions"] = actions.masked_fill(~mask, -12)
    assert policy(ForwardType.SFT, data=batch).item() == pytest.approx(6.75)
    mask[1, 0, arm_dim] = False
    with pytest.raises(ValueError, match="each action group"):
        policy(ForwardType.SFT, data=batch)


@pytest.mark.parametrize("physical_dim", [8, 10])
def test_official_known_zero_padding_follows_training_path(physical_dim):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    class PrefixCache:
        def __init__(self):
            self.paligemma = SimpleNamespace(
                language_model=SimpleNamespace(config=SimpleNamespace())
            )

        def forward(self, **kwargs):
            return None, ()

    class AnalyticFlow:
        sample_actions = PI0Pytorch.sample_actions

        def __init__(self):
            self.config = SimpleNamespace(action_horizon=3, action_dim=32)
            self.paligemma_with_expert = PrefixCache()
            self.calls = []

        def _preprocess_observation(self, observation, train=False):
            return None, None, None, None, observation.state

        def embed_prefix(self, *args):
            return (
                torch.zeros(2, 1, 1),
                torch.ones(2, 1, dtype=torch.bool),
                torch.zeros(2, 1, dtype=torch.bool),
            )

        def _prepare_attention_masks_4d(self, mask):
            return mask[:, None]

        def denoise_step(self, state, masks, cache, actions, time):
            self.calls.append((actions.clone(), time.clone()))
            velocity = torch.full_like(actions, 123)
            velocity[..., :physical_dim] = actions[..., physical_dim:].mean(
                dim=-1, keepdim=True
            )
            return velocity

    observation = SimpleNamespace(state=torch.zeros(2, 32))
    noise = torch.linspace(-1, 1, 2 * 3 * 32).reshape(2, 3, 32)
    original = noise.clone()
    rng_state = torch.get_rng_state().clone()
    flow = AnalyticFlow()
    actual = flow.sample_actions(
        "cpu",
        observation,
        noise=noise,
        num_steps=4,
        physical_action_dim=physical_dim,
    )
    assert len(flow.calls) == 4
    for inputs, flow_time in flow.calls:
        torch.testing.assert_close(
            inputs[..., physical_dim:],
            flow_time[:, None, None] * original[..., physical_dim:],
            rtol=0,
            atol=0,
        )
    expected = original[..., :physical_dim] - 0.625 * original[..., physical_dim:].mean(
        dim=-1, keepdim=True
    )
    torch.testing.assert_close(actual[..., :physical_dim], expected)
    assert torch.count_nonzero(actual[..., physical_dim:]) == 0
    assert actual.dtype == noise.dtype and actual.device == noise.device
    assert torch.equal(noise, original)
    assert torch.equal(torch.get_rng_state(), rng_state)
    legacy = AnalyticFlow()
    legacy_result = legacy.sample_actions("cpu", observation, noise=noise, num_steps=4)
    torch.testing.assert_close(
        legacy_result[..., physical_dim:], original[..., physical_dim:] - 123
    )
    assert not torch.allclose(
        legacy_result[..., :physical_dim], actual[..., :physical_dim]
    )


def test_openpi_ae_lowrank_prox_and_vlm_freeze(tmp_path):
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.ae_lowrank import build_ae_lowrank_config
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    cfg_off = build_ae_lowrank_config(OmegaConf.create({}))
    assert cfg_off.ae_lowrank_every == 0
    assert not cfg_off.enabled

    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    base_model = Pi0(pi0_cfg)
    base_pt = tmp_path / "base_weights.pt"
    torch.save(base_model.state_dict(), base_pt)

    cfg_on = build_ae_lowrank_config(
        OmegaConf.create(
            {
                "ae_lowrank_every": 25,
                "ae_lowrank_rank": 4,
                "ae_prox_shrink": 0.5,
                "ae_lowrank_base_ckpt": str(base_pt),
            }
        )
    )
    assert cfg_on.enabled
    model = Pi0(pi0_cfg, ae_lowrank_cfg=cfg_on)

    # Test partial VLM freeze leaves expert-1 trainable
    frozen = model.freeze_vlm_layers([0, 1], freeze_embedder=True, freeze_final_norm=False)
    assert frozen > 0
    assert not model.llm.embedder.embedding.weight.requires_grad
    assert not model.llm.layers[0].attn.q_proj[0].weight.requires_grad
    assert model.llm.layers[2].attn.q_proj[0].weight.requires_grad
    assert model.llm.layers[0].attn.q_proj[1].weight.requires_grad

    w_base = model._get_ae_base_weights()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for i, blk in enumerate(model.llm.layers):
            for k, p in (
                ("q_proj", blk.attn.q_proj[1].weight),
                ("k_proj", blk.attn.k_proj[1].weight),
                ("v_proj", blk.attn.v_proj[1].weight),
                ("o_proj", blk.attn.o_proj[1].weight),
                ("w_gating", blk.mlps[1].w_gating),
                ("w_linear", blk.mlps[1].w_linear),
            ):
                p.data.copy_(w_base[i][k] + 0.05 * torch.randn(p.shape, generator=gen))

    vlm_before = [blk.attn.q_proj[0].weight.detach().clone() for blk in model.llm.layers]
    m1 = model.apply_ae_lowrank(torch.device("cpu"), step=25)
    assert m1["ae_proj/layers"] == float(len(model.llm.layers))
    assert m1["ae_proj/rel_drift_base_l0_9"] > 0.0

    for prev, blk in zip(vlm_before, model.llm.layers):
        assert torch.equal(prev, blk.attn.q_proj[0].weight)

    for i, blk in enumerate(model.llm.layers):
        for w_cur, wb in (
            (blk.attn.q_proj[1].weight, w_base[i]["q_proj"]),
            (blk.attn.k_proj[1].weight, w_base[i]["k_proj"]),
            (blk.attn.v_proj[1].weight, w_base[i]["v_proj"]),
            (blk.attn.o_proj[1].weight, w_base[i]["o_proj"]),
            (blk.mlps[1].w_linear, w_base[i]["w_linear"]),
            (blk.mlps[1].w_gating[0], w_base[i]["w_gating"][0]),
            (blk.mlps[1].w_gating[1], w_base[i]["w_gating"][1]),
        ):
            s = torch.linalg.svdvals(w_cur.float() - wb)
            if len(s) > 4:
                assert float(s[4]) < 1e-5 * max(float(s[0]), 1e-8)

    # Perturb away from W_init and verify shrink=0.5 contracts toward W_init
    w_init_q0 = model._ae_refs["w_init"][0]["q_proj"].clone()
    with torch.no_grad():
        model.llm.layers[0].attn.q_proj[1].weight.data.copy_(w_init_q0 + 0.1)
    dist_before = float((model.llm.layers[0].attn.q_proj[1].weight - w_init_q0).norm())
    model.apply_ae_lowrank(torch.device("cpu"), step=50)
    dist_after = float((model.llm.layers[0].attn.q_proj[1].weight - w_init_q0).norm())
    assert dist_after < dist_before


def test_ae_lowrank_gram_eigh_matches_svd():
    from rlinf.models.embodiment.openpi.ae_lowrank import project_ae_lowrank_prox_2d

    def svd_reference(w_cur, w_base, w_init, *, rank, shrink):
        w_cand = w_init + shrink * (w_cur - w_init)
        dw = w_cand - w_base
        k = min(int(rank), min(dw.shape))
        if k <= 0:
            return w_base.clone()
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        return w_base + (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :]

    gen = torch.Generator().manual_seed(1234)
    cases = [
        ("wide", (64, 256), 16, 0.99),
        ("tall", (256, 64), 16, 0.99),
        ("square", (128, 128), 16, 0.5),
        ("full_rank", (16, 64), 16, 0.99),
        ("rank_deficient", (64, 128), 16, 0.99),
        ("ill_conditioned", (64, 128), 16, 0.99),
        ("zero", (64, 128), 16, 0.99),
        ("tiny_scale", (64, 128), 16, 0.99),
    ]
    for name, shape, rank, shrink in cases:
        wb = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
        wi = wb + 0.02 * torch.randn(shape, generator=gen, dtype=torch.float32)
        if name == "zero":
            wi = wb.clone()
            wc = wb.clone()
        elif name == "rank_deficient":
            wi = wb.clone()
            u_low = torch.randn(shape[0], 3, generator=gen)
            v_low = torch.randn(3, shape[1], generator=gen)
            wc = wb + 0.02 * (u_low @ v_low)
        elif name == "ill_conditioned":
            wi = wb.clone()
            u_ic, _, vh_ic = torch.linalg.svd(
                torch.randn(shape, generator=gen), full_matrices=False
            )
            s_ic = torch.logspace(0, -5, min(shape)) * 0.1
            wc = wb + (u_ic * s_ic) @ vh_ic
        elif name == "tiny_scale":
            wi = wb.clone()
            wc = wb + 1e-20 * torch.randn(shape, generator=gen)
        else:
            wc = wi + 0.02 * torch.randn(shape, generator=gen, dtype=torch.float32)

        actual = project_ae_lowrank_prox_2d(wc, wb, wi, rank=rank, shrink=shrink)
        expected = svd_reference(wc, wb, wi, rank=rank, shrink=shrink)
        max_diff = float((actual - expected).abs().max().item())
        assert max_diff < 1e-5, f"{name}: max_abs_diff={max_diff:.3e} >= 1e-5"
        if name != "zero":
            svals = torch.linalg.svdvals(actual - wb)
            if len(svals) > rank:
                assert float(svals[rank]) < 1e-5 * max(float(svals[0]), 1e-8)


def _make_dummy_openpi_obs(batch_size: int = 2, seed: int = 11):
    from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation

    gen = torch.Generator().manual_seed(seed)
    images = {
        key: torch.rand((batch_size, 224, 224, 3), generator=gen, dtype=torch.float32)
        * 2.0
        - 1.0
        for key in IMAGE_KEYS
    }
    # Mixed valid/invalid masks across views and batch elements
    image_masks = {
        IMAGE_KEYS[0]: torch.ones(batch_size, dtype=torch.bool),
        IMAGE_KEYS[1]: torch.tensor([True, False][:batch_size], dtype=torch.bool),
        IMAGE_KEYS[2]: torch.tensor([False, True][:batch_size], dtype=torch.bool),
    }
    if batch_size > 2:
        image_masks[IMAGE_KEYS[1]] = torch.tensor(
            [i % 2 == 0 for i in range(batch_size)], dtype=torch.bool
        )
        image_masks[IMAGE_KEYS[2]] = torch.tensor(
            [i % 2 == 1 for i in range(batch_size)], dtype=torch.bool
        )
    # Zero out masked views just like training data
    for key, mask in image_masks.items():
        images[key] = images[key] * mask[:, None, None, None].float()

    prompt = torch.randint(1, 100, (batch_size, 12), generator=gen, dtype=torch.long)
    prompt_mask = torch.ones((batch_size, 12), dtype=torch.bool)
    prompt_mask[:, -3:] = False
    state = torch.randn((batch_size, 8), generator=gen, dtype=torch.float32)
    actions = torch.randn((batch_size, 4, 8), generator=gen, dtype=torch.float32)
    noise = torch.randn((batch_size, 4, 8), generator=gen, dtype=torch.float32)
    time_t = torch.linspace(0.2, 0.8, batch_size, dtype=torch.float32)
    obs = Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=prompt,
        tokenized_prompt_mask=prompt_mask,
    )
    return obs, actions, noise, time_t


def test_openpi_frozen_prefix_compute_loss_exact_parity(monkeypatch):
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    torch.manual_seed(0)
    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    model = Pi0(pi0_cfg)
    model.train()
    # Non-zero head weights so vision tokens carry signal into prefix K/V
    with torch.no_grad():
        torch.nn.init.normal_(model.img.head.weight, std=0.05)
        torch.nn.init.normal_(model.img.head.bias, std=0.02)

    assert not model._is_prefix_frozen()

    # Freeze vision (incl. head), embedder, and all VLM layers (Stage-2 config)
    model.img.requires_grad_(False)
    assert not model._is_prefix_frozen()
    model.freeze_vlm_layers(
        range(len(model.llm.layers)),
        freeze_embedder=True,
        freeze_final_norm=True,
    )
    assert model._is_prefix_frozen()

    # Unfreezing a single prefix param must immediately disable the fast path
    model.img.head.weight.requires_grad_(True)
    assert not model._is_prefix_frozen()
    model.img.head.weight.requires_grad_(False)
    assert model._is_prefix_frozen()

    obs, actions, noise, time_t = _make_dummy_openpi_obs(batch_size=2, seed=21)

    # 1) Frozen-prefix torch.no_grad() KV-cache path
    model.zero_grad(set_to_none=True)
    loss_fast = model.compute_loss(obs, actions, train=False, noise=noise, time=time_t)
    loss_fast.mean().backward()
    grads_fast = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param {name} unexpectedly got grad"

    # 2) Full-concat reference path (disable fast path while keeping exact same requires_grad)
    monkeypatch.setattr(model, "_is_prefix_frozen", lambda: False)
    model.zero_grad(set_to_none=True)
    loss_ref = model.compute_loss(obs, actions, train=False, noise=noise, time=time_t)
    loss_ref.mean().backward()
    grads_ref = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    loss_diff = float((loss_fast.detach() - loss_ref.detach()).abs().max().item())
    assert loss_diff < 1e-5, f"Forward loss max_abs_diff={loss_diff:.3e}"

    assert set(grads_fast.keys()) == set(grads_ref.keys())
    assert len(grads_fast) > 0
    max_grad_diff = 0.0
    for name in sorted(grads_fast):
        assert grads_fast[name] is not None and grads_ref[name] is not None
        diff = float((grads_fast[name] - grads_ref[name]).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
        assert diff < 1e-5, f"Grad mismatch on {name}: max_abs_diff={diff:.3e}"


def test_openpi_batched_valid_view_embed_prefix_and_siglip_sdpa_parity(monkeypatch):
    import einops

    from rlinf.models.embodiment.openpi.modules import model as openpi_model
    from rlinf.models.embodiment.openpi.modules.siglip import Encoder1DBlock
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    torch.manual_seed(3)
    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    model = Pi0(pi0_cfg)
    model.eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.img.head.weight, std=0.05)
        torch.nn.init.normal_(model.img.head.bias, std=0.02)

    obs, actions, noise, time_t = _make_dummy_openpi_obs(batch_size=2, seed=31)
    obs_prep = openpi_model.preprocess_observation(
        obs, train=False, image_keys=model.image_keys
    )

    # Track self.img call count & batch sizes on the batched valid-view path
    call_batch_sizes: list[int] = []
    orig_img_forward = model.img.forward

    def tracked_img_forward(image):
        call_batch_sizes.append(int(image.shape[0]))
        return orig_img_forward(image)

    monkeypatch.setattr(model.img, "forward", tracked_img_forward)
    tokens_batched, mask_batched = model.embed_prefix(obs_prep)
    # 3 views x B=2 = 6 total, 2 masked out => 1 single call with B=4
    assert call_batch_sizes == [4], f"Expected single valid-only call [4], got {call_batch_sizes}"
    monkeypatch.setattr(model.img, "forward", orig_img_forward)

    # Sequential reference with legacy need_weights=True SigLIP attention
    def legacy_block_forward(self, x):
        norm_dtype = self.norm1.weight.dtype
        y = self.norm1(x.to(norm_dtype))
        y, _ = self.attn(y, y, y, need_weights=True)
        y = self.dropout1(y)
        x = x + y
        y = self.norm2(x.to(norm_dtype))
        y = self.mlp(y)
        y = self.dropout2(y)
        return x + y

    with monkeypatch.context() as mp:
        mp.setattr(Encoder1DBlock, "forward", legacy_block_forward)
        seq_tokens = []
        seq_masks = []
        image_names = [k for k in openpi_model.IMAGE_KEYS if k in obs_prep.images]
        for name in image_names:
            img_tok, _ = model.img(obs_prep.images[name])
            seq_tokens.append(img_tok)
            seq_masks.append(
                einops.repeat(obs_prep.image_masks[name], "b -> b s", s=img_tok.shape[1])
            )
        seq_tokens.append(model.llm.embed(obs_prep.tokenized_prompt))
        seq_masks.append(obs_prep.tokenized_prompt_mask)
        tokens_seq = torch.cat(seq_tokens, dim=1)
        mask_seq = torch.cat(seq_masks, dim=1)

    assert torch.equal(mask_batched, mask_seq)
    valid_diff = float(
        (tokens_batched[mask_batched] - tokens_seq[mask_seq]).abs().max().item()
    )
    assert valid_diff < 1e-5, f"Valid token max_abs_diff={valid_diff:.3e}"
    # Masked image positions (prefix excluding prompt) must be zeroed
    num_img_tokens = tokens_batched.shape[1] - obs_prep.tokenized_prompt.shape[1]
    masked_img = ~mask_batched[:, :num_img_tokens]
    assert masked_img.any()
    assert float(tokens_batched[:, :num_img_tokens][masked_img].abs().max().item()) == 0.0

    # End-to-end loss & gradient parity (both SigLIP and AE trainable!) with mixed masks
    model.train()
    model.zero_grad(set_to_none=True)
    loss_batched = model.compute_loss(obs, actions, train=False, noise=noise, time=time_t)
    loss_batched.mean().backward()
    grads_batched = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }

    def legacy_embed_prefix(obs_in):
        toks, msks = [], []
        for name in openpi_model.IMAGE_KEYS:
            if name in obs_in.images:
                img_tok, _ = model.img(obs_in.images[name])
                toks.append(img_tok)
                msks.append(
                    einops.repeat(obs_in.image_masks[name], "b -> b s", s=img_tok.shape[1])
                )
        if obs_in.tokenized_prompt is not None:
            toks.append(model.llm.embed(obs_in.tokenized_prompt))
            msks.append(obs_in.tokenized_prompt_mask)
        return torch.cat(toks, dim=1), torch.cat(msks, dim=1)

    with monkeypatch.context() as mp:
        mp.setattr(Encoder1DBlock, "forward", legacy_block_forward)
        mp.setattr(model, "embed_prefix", legacy_embed_prefix)
        model.zero_grad(set_to_none=True)
        loss_seq = model.compute_loss(obs, actions, train=False, noise=noise, time=time_t)
        loss_seq.mean().backward()
        grads_seq = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

    loss_diff = float((loss_batched.detach() - loss_seq.detach()).abs().max().item())
    assert loss_diff < 1e-5, f"End-to-end loss diff={loss_diff:.3e}"
    assert set(grads_batched.keys()) == set(grads_seq.keys())
    for n in sorted(grads_batched):
        gdiff = float((grads_batched[n] - grads_seq[n]).abs().max().item())
        assert gdiff < 1e-5, f"Grad diff on {n}: {gdiff:.3e}"

    # Degenerate all-masked batch must still run cleanly without error
    all_masked_obs = openpi_model.Observation(
        images=obs_prep.images,
        image_masks={k: torch.zeros_like(v) for k, v in obs_prep.image_masks.items()},
        state=obs_prep.state,
        tokenized_prompt=obs_prep.tokenized_prompt,
        tokenized_prompt_mask=obs_prep.tokenized_prompt_mask,
    )
    toks_zero, masks_zero = model.embed_prefix(all_masked_obs)
    assert not masks_zero[:, :num_img_tokens].any()
    assert float(toks_zero[:, :num_img_tokens].abs().max().item()) == 0.0


def test_ae_lowrank_start_layer10_on_manifold_save_and_fp32_master_guard(
    tmp_path, monkeypatch
):
    import safetensors.torch
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.fsdp.optim import FP32MasterAdamW
    from rlinf.models.embodiment.openpi.ae_lowrank import (
        build_ae_lowrank_config,
        load_ae_base_weights,
    )
    from rlinf.models.embodiment.openpi.modules import gemma
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    # Build a 12-layer tiny dummy Pi0 to test real ae_lowrank_start_layer=10 (L10-L11)
    orig_get_config = gemma.get_config

    def dummy_12_get_config(variant):
        cfg = orig_get_config(variant)
        if variant == "dummy":
            return gemma.Config(
                width=32,
                depth=12,
                mlp_dim=64,
                num_heads=4,
                num_kv_heads=1,
                head_dim=8,
            )
        return cfg

    monkeypatch.setattr(gemma, "get_config", dummy_12_get_config)

    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    base_model = Pi0(pi0_cfg)
    base_st = tmp_path / "model.safetensors"
    safetensors.torch.save_file(
        {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()},
        str(base_st),
    )

    # Selective safetensors loading must only keep layers >= 10
    loaded_base = load_ae_base_weights(base_st, num_layers=12, start_layer=10)
    assert sorted(loaded_base.keys()) == [10, 11]

    cfg_on = build_ae_lowrank_config(
        OmegaConf.create(
            {
                "ae_lowrank_every": 20,
                "ae_lowrank_rank": 4,
                "ae_prox_shrink": 0.99,
                "ae_lowrank_start_layer": 10,
                "ae_lowrank_base_ckpt": str(tmp_path),
            }
        )
    )
    model = Pi0(pi0_cfg, ae_lowrank_cfg=cfg_on)
    model.load_state_dict(base_model.state_dict())

    # Perturb ALL 12 AE layers away from base
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for blk in model.llm.layers:
            for p in (
                blk.attn.q_proj[1].weight,
                blk.attn.k_proj[1].weight,
                blk.attn.v_proj[1].weight,
                blk.attn.o_proj[1].weight,
                blk.mlps[1].w_linear,
                blk.mlps[1].w_gating,
            ):
                p.data.add_(0.05 * torch.randn(p.shape, generator=gen))

    l0_9_before = [
        blk.attn.q_proj[1].weight.detach().clone() for blk in model.llm.layers[:10]
    ]
    metrics = model.apply_ae_lowrank(torch.device("cpu"), step=20)
    assert metrics["ae_proj/layers"] == 2.0
    assert "ae_proj/rel_drift_base_l0_9" not in metrics
    assert metrics["ae_proj/rel_drift_base_l10_17"] > 0.0
    assert "ae_proj/rel_drift_init_l10_17" in metrics

    # Layers 0..9 must remain bit-exact untouched
    for prev, blk in zip(l0_9_before, model.llm.layers[:10]):
        assert torch.equal(prev, blk.attn.q_proj[1].weight)
    # Layers 10..11 must satisfy rank <= 4 relative to base
    for layer_idx in (10, 11):
        blk = model.llm.layers[layer_idx]
        s = torch.linalg.svdvals(
            blk.attn.q_proj[1].weight.float() - loaded_base[layer_idx]["q_proj"]
        )
        assert float(s[4]) < 1e-5 * max(float(s[0]), 1e-8)

    # Test FSDPVlaSftWorker on-manifold save_checkpoint guarantee + no double projection
    worker = FSDPVlaSftWorker.__new__(FSDPVlaSftWorker)
    worker.model = model
    worker.device = torch.device("cpu")
    worker._rank = 0
    worker._world_size = 1
    worker.optimizer_steps = 10  # Off-manifold (10 % 20 != 0)
    worker._ae_lowrank_last_projected_step = -1
    worker.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    worker.cfg = OmegaConf.create({"data": {"type": "other"}})
    worker.data_loader = None
    warnings_logged: list[str] = []
    infos_logged: list[str] = []
    worker.log_warning = warnings_logged.append
    worker.log_info = infos_logged.append

    # Perturb L10 off-manifold again before off-cadence save at step 10
    with torch.no_grad():
        model.llm.layers[10].attn.q_proj[1].weight.data.add_(
            0.05 * torch.randn_like(model.llm.layers[10].attn.q_proj[1].weight)
        )
    s_before = torch.linalg.svdvals(
        model.llm.layers[10].attn.q_proj[1].weight.float() - loaded_base[10]["q_proj"]
    )
    assert float(s_before[4]) > 1e-3 * float(s_before[0])

    saved_ranks: list[float] = []

    def fake_super_save(self_w, save_path, step=0):
        s_now = torch.linalg.svdvals(
            self_w.model.llm.layers[10].attn.q_proj[1].weight.float()
            - loaded_base[10]["q_proj"]
        )
        saved_ranks.append(float(s_now[4] / max(float(s_now[0]), 1e-8)))

    monkeypatch.setattr(FSDPSftWorker, "save_checkpoint", fake_super_save)
    worker.save_checkpoint(str(tmp_path / "ckpt_step10"), step=10)
    assert len(saved_ranks) == 1 and saved_ranks[0] < 1e-5
    assert worker._ae_lowrank_last_projected_step == 10
    assert any("off-manifold" in msg for msg in warnings_logged)

    # On a scheduled step (step=20) already projected by _maybe_apply_ae_lowrank,
    # save_checkpoint must NOT re-project a second time.
    proj_calls = 0
    orig_apply = model.apply_ae_lowrank

    def count_apply(*args, **kwargs):
        nonlocal proj_calls
        proj_calls += 1
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(model, "apply_ae_lowrank", count_apply)
    worker.optimizer_steps = 20
    worker._maybe_apply_ae_lowrank({})
    assert proj_calls == 1
    worker.save_checkpoint(str(tmp_path / "ckpt_step20"), step=20)
    assert proj_calls == 1

    # FP32MasterAdamW guard must fail fast with NotImplementedError
    worker.optimizer = FP32MasterAdamW(model.parameters(), lr=1e-4)
    worker.optimizer_steps = 40
    with pytest.raises(NotImplementedError, match="FP32MasterAdamW"):
        worker._maybe_apply_ae_lowrank({})
    with pytest.raises(NotImplementedError, match="FP32MasterAdamW"):
        worker.save_checkpoint(str(tmp_path / "ckpt_step40"), step=40)


def _dist_ae_lowrank_worker(rank: int, world_size: int, port: int, base_pt: str, out_dir: str):
    import torch.distributed as dist
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.ae_lowrank import build_ae_lowrank_config
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        pi0_cfg = Pi0Config(
            pi05=True,
            action_horizon=4,
            action_dim=8,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            dtype="float32",
            attention_backend="eager",
        )
        cfg_on = build_ae_lowrank_config(
            OmegaConf.create(
                {
                    "ae_lowrank_every": 20,
                    "ae_lowrank_rank": 4,
                    "ae_prox_shrink": 0.99,
                    "ae_lowrank_start_layer": 2,
                    "ae_lowrank_base_ckpt": base_pt,
                }
            )
        )
        model = Pi0(pi0_cfg, ae_lowrank_cfg=cfg_on)
        sd = torch.load(base_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        # Deliberately introduce tiny rank-specific perturbation before projection:
        # sharded broadcast must still produce 0-ULP bit-identical weights on both ranks!
        gen = torch.Generator().manual_seed(55)
        with torch.no_grad():
            for blk in model.llm.layers[2:]:
                for p in (
                    blk.attn.q_proj[1].weight,
                    blk.attn.k_proj[1].weight,
                    blk.attn.v_proj[1].weight,
                    blk.attn.o_proj[1].weight,
                    blk.mlps[1].w_linear,
                    blk.mlps[1].w_gating,
                ):
                    p.data.add_(0.05 * torch.randn(p.shape, generator=gen))
            if rank == 1:
                model.llm.layers[2].attn.q_proj[1].weight.data.add_(1e-4)
        metrics = model.apply_ae_lowrank(torch.device("cpu"), step=20)
        assert metrics["ae_proj/layers"] == 2.0
        torch.save(
            {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
                if k.startswith(("llm.layers.2.", "llm.layers.3."))
            },
            f"{out_dir}/rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_ae_lowrank_distributed_sharded_broadcast_bit_identical(tmp_path):
    import socket

    import torch.multiprocessing as mp

    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    base_model = Pi0(pi0_cfg)
    base_pt = tmp_path / "base.pt"
    torch.save(base_model.state_dict(), base_pt)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    mp.spawn(
        _dist_ae_lowrank_worker,
        args=(2, port, str(base_pt), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    sd0 = torch.load(tmp_path / "rank_0.pt", map_location="cpu", weights_only=False)
    sd1 = torch.load(tmp_path / "rank_1.pt", map_location="cpu", weights_only=False)
    assert set(sd0.keys()) == set(sd1.keys())
    for k in sorted(sd0):
        assert torch.equal(sd0[k], sd1[k]), f"Rank 0 vs 1 drift on {k}"


def test_surgical_reset_ckpt_start_layer10_and_final_norm_guard(tmp_path):
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[2] / "examples/sft/surgical_reset_ckpt.py"
    )
    spec = importlib.util.spec_from_file_location("surgical_reset_ckpt", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gen = torch.Generator().manual_seed(77)
    num_layers = 12
    sd_base: dict[str, torch.Tensor] = {
        "llm.embedder.embedding.weight": torch.randn((16, 16), generator=gen),
        "llm.final_norms.0.scale": torch.randn((16,), generator=gen),
        "llm.final_norms.1.ada_modulation.weight": torch.randn((16, 16), generator=gen),
    }
    for i in range(num_layers):
        sd_base[f"llm.layers.{i}.attn.q_proj.0.weight"] = torch.randn((16, 16), generator=gen)
        sd_base[f"llm.layers.{i}.attn.q_proj.1.weight"] = torch.randn((16, 16), generator=gen)
        sd_base[f"llm.layers.{i}.attn.k_proj.1.weight"] = torch.randn((16, 16), generator=gen)
        sd_base[f"llm.layers.{i}.attn.v_proj.1.weight"] = torch.randn((16, 16), generator=gen)
        sd_base[f"llm.layers.{i}.attn.o_proj.1.weight"] = torch.randn((16, 16), generator=gen)
        sd_base[f"llm.layers.{i}.mlps.1.w_gating"] = torch.randn((2, 16, 24), generator=gen)
        sd_base[f"llm.layers.{i}.mlps.1.w_linear"] = torch.randn((24, 16), generator=gen)

    sd_ft = {
        k: v + 0.1 * torch.randn(v.shape, generator=gen) for k, v in sd_base.items()
    }
    base_dir = tmp_path / "base"
    stage1_dir = tmp_path / "stage1"
    (base_dir / "actor/model_state_dict").mkdir(parents=True)
    (stage1_dir / "actor/model_state_dict").mkdir(parents=True)
    torch.save(sd_base, base_dir / "actor/model_state_dict/full_weights.pt")
    torch.save(sd_ft, stage1_dir / "actor/model_state_dict/full_weights.pt")

    out_dir = tmp_path / "reset_l10"
    stats = mod.build_surgical_reset_checkpoint(
        stage1_ckpt=stage1_dir,
        base_ckpt=base_dir,
        output_dir=out_dir,
        vlm_keep_end=9,
        ae_svd_rank=4,
        ae_svd_start_layer=10,
    )
    assert stats["max_ae_rank"] <= 4
    sd_out = torch.load(
        out_dir / "actor/model_state_dict/full_weights.pt",
        map_location="cpu",
        weights_only=False,
    )
    # VLM L0-9 kept from Stage-1; VLM L10-11 + final_norms.0.scale reset to base
    for i in range(10):
        assert torch.equal(
            sd_out[f"llm.layers.{i}.attn.q_proj.0.weight"],
            sd_ft[f"llm.layers.{i}.attn.q_proj.0.weight"],
        )
        # AE L0-9 bit-exact full-rank from Stage-1
        assert torch.equal(
            sd_out[f"llm.layers.{i}.attn.q_proj.1.weight"],
            sd_ft[f"llm.layers.{i}.attn.q_proj.1.weight"],
        )
        assert torch.equal(
            sd_out[f"llm.layers.{i}.mlps.1.w_gating"],
            sd_ft[f"llm.layers.{i}.mlps.1.w_gating"],
        )
    for i in (10, 11):
        assert torch.equal(
            sd_out[f"llm.layers.{i}.attn.q_proj.0.weight"],
            sd_base[f"llm.layers.{i}.attn.q_proj.0.weight"],
        )
        s = torch.linalg.svdvals(
            sd_out[f"llm.layers.{i}.attn.q_proj.1.weight"].float()
            - sd_base[f"llm.layers.{i}.attn.q_proj.1.weight"].float()
        )
        assert float(s[4]) < 1e-5 * max(float(s[0]), 1e-8)
    assert torch.equal(
        sd_out["llm.final_norms.0.scale"], sd_base["llm.final_norms.0.scale"]
    )

    # When vlm_keep_end == num_layers - 1 (11), final_norms.0.scale must NOT be reset
    out_all_kept = tmp_path / "reset_keep_all_vlm"
    mod.build_surgical_reset_checkpoint(
        stage1_ckpt=stage1_dir,
        base_ckpt=base_dir,
        output_dir=out_all_kept,
        vlm_keep_end=11,
        ae_svd_rank=4,
        ae_svd_start_layer=10,
    )
    sd_kept = torch.load(
        out_all_kept / "actor/model_state_dict/full_weights.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert torch.equal(
        sd_kept["llm.final_norms.0.scale"], sd_ft["llm.final_norms.0.scale"]
    )


def test_save_dcp_checkpoint_false_writes_only_full_weights(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.fsdp import strategy as _strategy_pkg
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy import base as strategy_base

    del _strategy_pkg
    tiny_model = torch.nn.Linear(4, 3)

    monkeypatch.setattr(strategy_base, "clear_memory", lambda: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **kw: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(
        strategy_base,
        "get_model_state_dict",
        lambda model, options=None: {k: v.detach().cpu() for k, v in model.state_dict().items()},
    )

    def fail_if_dcp_called(*args, **kwargs):
        raise AssertionError("Checkpoint/DCP must not be invoked when save_dcp_checkpoint=False")

    monkeypatch.setattr(strategy_base, "Checkpoint", fail_if_dcp_called)

    save_dir = tmp_path / "ckpt_no_dcp"
    strategy_base.FSDPStrategyBase.save_checkpoint(
        tiny_model,
        optimizers=[],
        lr_schedulers=[],
        save_path=str(save_dir),
        save_full_model_weights=True,
        save_dcp_checkpoint=False,
    )
    assert not (save_dir / "dcp_checkpoint").exists()
    fw_path = save_dir / "model_state_dict" / "full_weights.pt"
    assert fw_path.is_file()
    loaded = torch.load(fw_path, map_location="cpu", weights_only=False)
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(loaded[k], v)

    # Verify FSDPModelManager forwards save_dcp_checkpoint from fsdp_config
    captured: dict[str, object] = {}

    class _DummyStrategy:
        def save_checkpoint(self, *args, **kwargs):
            captured.update(kwargs)

    mgr = FSDPModelManager.__new__(FSDPModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.model = tiny_model
    mgr.optimizer = None
    mgr.lr_scheduler = None
    mgr._strategy = _DummyStrategy()
    mgr._cfg = OmegaConf.create(
        {
            "fsdp_config": {
                "save_full_model_weights": True,
                "save_dcp_checkpoint": False,
            }
        }
    )
    mgr.save_checkpoint(str(tmp_path / "mgr_ckpt"), step=1)
    assert captured["save_dcp_checkpoint"] is False
    assert captured["save_full_model_weights"] is True


class _TinyPatchImgEncoder(torch.nn.Module):
    """Fast deterministic image encoder emitting 4 patch tokens per view."""

    def __init__(self, embed_dim: int, num_patches: int = 4):
        super().__init__()
        self.num_patches = num_patches
        self.proj = torch.nn.Linear(3, embed_dim)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, None]:
        # images: (N, H, W, 3) -> pool into num_patches distinct token slices
        flat = images.reshape(images.shape[0], self.num_patches, -1, 3).mean(dim=2)
        return self.proj(flat.to(self.proj.weight.dtype)), None


def _build_tiny_pi0_for_cardrop(
    *,
    car_drop_cfg=None,
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"),
    num_patches: int = 4,
):
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    torch.manual_seed(123)
    pi0_cfg = Pi0Config(
        pi05=True,
        action_horizon=4,
        action_dim=8,
        max_token_len=6,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        attention_backend="eager",
    )
    model = Pi0(pi0_cfg, car_drop_cfg=car_drop_cfg)
    model.img = _TinyPatchImgEncoder(embed_dim=64, num_patches=num_patches)
    model.image_keys = image_keys
    # Pi0.5 initializes adaRMS modulation to zero (gate=0); populate non-zero
    # gates like a trained checkpoint so attention outputs actively drive v_t.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "ada_modulation" in name:
                param.normal_(mean=0.0, std=0.2)
    return model


def _make_tiny_obs(
    batch_size: int = 2,
    *,
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"),
    prompt_len: int = 6,
    action_dim: int = 8,
):
    from rlinf.models.embodiment.openpi.modules.model import Observation

    gen = torch.Generator().manual_seed(42)
    images = {
        k: torch.rand((batch_size, 8, 8, 3), generator=gen) * 2.0 - 1.0
        for k in image_keys
    }
    image_masks = {k: torch.ones(batch_size, dtype=torch.bool) for k in image_keys}
    prompt = torch.randint(1, 50, (batch_size, prompt_len), generator=gen)
    prompt_mask = torch.ones((batch_size, prompt_len), dtype=torch.bool)
    prompt_mask[:, -1] = False
    state = torch.randn((batch_size, action_dim), generator=gen)
    return Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=prompt,
        tokenized_prompt_mask=prompt_mask,
    )


def test_openpi_wrist_token_dropout_zero_leakage_and_rope_parity():
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.car_drop import (
        CARDropConfig,
        build_car_drop_config,
    )
    from rlinf.models.embodiment.openpi.modules.flash_attention import (
        prepare_flash_attention,
    )

    # Strict config validation checks
    with pytest.raises(ValueError, match="wrist_token_drop_prob"):
        build_car_drop_config(OmegaConf.create({"wrist_token_drop_prob": 1.0}))
    with pytest.raises(ValueError, match="wrist_token_drop_prob"):
        build_car_drop_config(OmegaConf.create({"wrist_token_drop_prob": -0.1}))
    with pytest.raises(ValueError, match="car_anchor_cache_path"):
        build_car_drop_config(OmegaConf.create({"car_weight": 0.5}))
    with pytest.raises(ValueError, match="car_every"):
        build_car_drop_config(OmegaConf.create({"car_every": 0}))
    with pytest.raises(ValueError, match="car_batch_size"):
        build_car_drop_config(OmegaConf.create({"car_batch_size": 0}))

    image_keys = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
    model = _build_tiny_pi0_for_cardrop(
        car_drop_cfg=CARDropConfig(wrist_token_drop_prob=0.35),
        image_keys=image_keys,
        num_patches=4,
    )
    model.freeze_vlm()
    model.train()

    obs = _make_tiny_obs(batch_size=2, image_keys=image_keys, prompt_len=6)
    with torch.no_grad():
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(obs)
        prefix_attn = model.prepare_attention(prefix_mask)
        _, kv_cache_raw = model.llm(
            [prefix_tokens, None],
            positions=prefix_attn.positions,
            mask=prefix_attn.mask,
            return_prefix=False,
        )

    # Dynamic slice discovery (4 patches per view, zero hardcoded 256:512)
    assert layout.image_slices["base_0_rgb"] == slice(0, 4)
    assert layout.image_slices["left_wrist_0_rgb"] == slice(4, 8)
    assert layout.image_slices["base_1_rgb"] == slice(8, 12)
    assert layout.wrist_slices == (slice(4, 8),)
    assert layout.lang_slice == slice(12, 18)

    drop_wrist = torch.tensor([True, False], dtype=torch.bool)
    suffix_prefix_mask = layout.apply_wrist_drop(prefix_mask, drop_wrist)

    # 1. RoPE positions on dropped sample must be IDENTICAL to un-dropped sample.
    attn_orig = model.prepare_attention(prefix_mask, suffix_len=4, cached=True)
    attn_drop = model.prepare_attention(
        prefix_mask,
        suffix_len=4,
        cached=True,
        suffix_prefix_mask=suffix_prefix_mask,
    )
    assert torch.equal(attn_drop.positions, attn_orig.positions)

    # Verify FlashAttention packing also drops interior wrist keys only for sample 0.
    fa_meta = prepare_flash_attention(
        prefix_mask, 4, cached=True, suffix_prefix_mask=suffix_prefix_mask
    )
    key_len = prefix_mask.shape[1] + 4
    sample0_keys = fa_meta.blocks[0].key_indices[
        fa_meta.blocks[0].key_indices < key_len
    ]
    sample1_keys = (
        fa_meta.blocks[0].key_indices[fa_meta.blocks[0].key_indices >= key_len]
        - key_len
    )
    for w_idx in range(4, 8):
        assert w_idx not in sample0_keys.tolist()
        assert w_idx in sample1_keys.tolist()

    # 2. Zero-leakage & zero-gradient into wrist KV on dropped sample [0],
    #    and bit-identical output on non-dropped sample [1].
    x_t = torch.randn(2, 4, 8)
    t_tensor = torch.tensor([0.5, 0.5])

    def _clone_kv(kv, *, req_grad: bool = False):
        return tuple(
            (
                k.detach().clone().requires_grad_(req_grad),
                v.detach().clone().requires_grad_(req_grad),
            )
            for k, v in kv
        )

    kv_base = _clone_kv(kv_cache_raw, req_grad=True)
    v_t_drop = model.velocity_from_suffix(
        model.run_suffix(
            obs,
            x_t,
            t_tensor,
            kv_base,
            prefix_mask,
            suffix_prefix_mask=suffix_prefix_mask,
        )
    )
    v_t_drop[0].sum().backward()
    for k_leaf, v_leaf in kv_base:
        assert k_leaf.grad is not None and v_leaf.grad is not None
        assert k_leaf.grad[0, 4:8].abs().max().item() == 0.0
        assert v_leaf.grad[0, 4:8].abs().max().item() == 0.0
        assert k_leaf.grad[0, 0:4].abs().max().item() > 0.0

    # Perturb wrist KV by +1000.0 -> max_abs_diff == 0.0 on dropped sample [0]
    kv_wrist_pert = _clone_kv(kv_cache_raw)
    with torch.no_grad():
        for k_t, v_t_kv in kv_wrist_pert:
            k_t[:, 4:8].add_(1000.0)
            v_t_kv[:, 4:8].add_(1000.0)
        v_t_drop_ref = model.velocity_from_suffix(
            model.run_suffix(
                obs,
                x_t,
                t_tensor,
                _clone_kv(kv_cache_raw),
                prefix_mask,
                suffix_prefix_mask=suffix_prefix_mask,
            )
        )
        v_t_wrist_pert = model.velocity_from_suffix(
            model.run_suffix(
                obs,
                x_t,
                t_tensor,
                kv_wrist_pert,
                prefix_mask,
                suffix_prefix_mask=suffix_prefix_mask,
            )
        )
        v_t_nodrop = model.velocity_from_suffix(
            model.run_suffix(obs, x_t, t_tensor, _clone_kv(kv_cache_raw), prefix_mask)
        )
    assert (v_t_wrist_pert[0] - v_t_drop_ref[0]).abs().max().item() == 0.0
    assert (v_t_wrist_pert[1] - v_t_drop_ref[1]).abs().max().item() > 1e-4
    # Non-dropped sample [1] is bit-identical to wrist_token_drop_prob=0.0
    assert torch.equal(v_t_drop_ref[1], v_t_nodrop[1])

    # Perturb ext KV -> DOES change dropped sample [0]
    kv_ext_pert = _clone_kv(kv_cache_raw)
    with torch.no_grad():
        for k_t, v_t_kv in kv_ext_pert:
            k_t[:, 0:4].add_(10.0)
            v_t_kv[:, 0:4].add_(10.0)
        v_t_ext_pert = model.velocity_from_suffix(
            model.run_suffix(
                obs,
                x_t,
                t_tensor,
                kv_ext_pert,
                prefix_mask,
                suffix_prefix_mask=suffix_prefix_mask,
            )
        )
    assert (v_t_ext_pert[0] - v_t_drop_ref[0]).abs().max().item() > 1e-4

    # Perturb lang KV -> DOES change dropped sample [0]
    kv_lang_pert = _clone_kv(kv_cache_raw)
    with torch.no_grad():
        for k_t, v_t_kv in kv_lang_pert:
            k_t[:, 12:17].add_(10.0)
            v_t_kv[:, 12:17].add_(10.0)
        v_t_lang_pert = model.velocity_from_suffix(
            model.run_suffix(
                obs,
                x_t,
                t_tensor,
                kv_lang_pert,
                prefix_mask,
                suffix_prefix_mask=suffix_prefix_mask,
            )
        )
    assert (v_t_lang_pert[0] - v_t_drop_ref[0]).abs().max().item() > 1e-4

    # Eval mode must never apply WristDrop even when wrist_token_drop_prob=1.0
    model.car_drop_cfg = CARDropConfig(wrist_token_drop_prob=1.0)
    actions = torch.randn(2, 4, 8)
    noise = torch.randn(2, 4, 8)
    model.eval()
    with torch.no_grad():
        loss_eval_p1 = model.compute_loss(
            obs, actions, train=False, noise=noise, time=t_tensor
        )
        model.car_drop_cfg = CARDropConfig(wrist_token_drop_prob=0.0)
        loss_eval_p0 = model.compute_loss(
            obs, actions, train=False, noise=noise, time=t_tensor
        )
    assert torch.equal(loss_eval_p1, loss_eval_p0)


def test_openpi_car_loss_routing_kl_and_gradients(tmp_path):
    from contextlib import nullcontext

    from rlinf.models.embodiment.openpi.car_drop import (
        CARDropConfig,
        extract_prefix_routing_distributions,
    )
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    image_keys = ("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb")
    model = _build_tiny_pi0_for_cardrop(image_keys=image_keys, num_patches=4)
    model.freeze_vlm()
    model.eval()

    # Build a synthetic anchor cache from the reference model (layers 2..3 of 4-layer dummy)
    obs = _make_tiny_obs(batch_size=4, image_keys=image_keys, prompt_len=6)
    gen = torch.Generator().manual_seed(7)
    x_t = torch.randn((4, 4, 8), generator=gen)
    time_vec = torch.ones((4,), dtype=torch.float32)
    car_start_layer = 2
    target_layers = {2, 3}

    with torch.no_grad():
        prefix_tokens, prefix_mask, layout = model.embed_prefix_with_layout(obs)
        prefix_attn = model.prepare_attention(prefix_mask)
        _, kv_cache = model.llm(
            [prefix_tokens, None],
            positions=prefix_attn.positions,
            mask=prefix_attn.mask,
            return_prefix=False,
        )
        ext_mask, wrist_mask, lang_mask = layout.modality_masks(prefix_mask)
        _, ref_attn_maps = model.run_suffix(
            obs,
            x_t,
            time_vec,
            kv_cache,
            prefix_mask,
            return_prefix_attn_layers=target_layers,
            return_prefix_attn_only=True,
        )
        ref_mod_probs = {}
        ref_tok_probs = {}
        for layer_idx in sorted(target_layers):
            mod_p, tok_p = extract_prefix_routing_distributions(
                ref_attn_maps[layer_idx], ext_mask, wrist_mask, lang_mask
            )
            ref_mod_probs[layer_idx] = mod_p.cpu()
            ref_tok_probs[layer_idx] = tok_p.cpu()

    cache_path = tmp_path / "car_anchor_cache.pt"
    torch.save(
        {
            "kv_cache": tuple((k.detach().cpu(), v.detach().cpu()) for k, v in kv_cache),
            "prefix_mask": prefix_mask.cpu(),
            "ext_mask": ext_mask.cpu(),
            "wrist_mask": wrist_mask.cpu(),
            "lang_mask": lang_mask.cpu(),
            "state": obs.state.cpu(),
            "x_t": x_t.cpu(),
            "time": time_vec.cpu(),
            "ref_mod_probs": ref_mod_probs,
            "ref_tok_probs": ref_tok_probs,
        },
        cache_path,
    )

    model.car_drop_cfg = CARDropConfig(
        wrist_token_drop_prob=0.35,
        car_anchor_cache_path=str(cache_path),
        car_weight=0.5,
        car_tok_weight=0.1,
        car_start_layer=car_start_layer,
        car_every=4,
        car_batch_size=2,
    )
    model.train()

    # 1. Model == reference -> car_loss == 0.0 within <1e-6
    loss_eq, metrics_eq = model.compute_car_loss(step=0, device=torch.device("cpu"))
    assert abs(loss_eq.item()) < 1e-6
    assert abs(metrics_eq["car_loss"]) < 1e-6
    share_sum = (
        metrics_eq["car_wrist_share"]
        + metrics_eq["car_ext_share"]
        + metrics_eq["car_lang_share"]
    )
    assert abs(share_sum - 1.0) < 1e-5

    # 2. Perturb AE L2..3 q_proj -> car_loss > 0 and exact gradient flow
    with torch.no_grad():
        for layer_idx in (2, 3):
            model.llm.layers[layer_idx].attn.q_proj[1].weight.add_(
                0.25 * torch.randn_like(model.llm.layers[layer_idx].attn.q_proj[1].weight)
            )
    model.zero_grad(set_to_none=True)
    loss_pert, metrics_pert = model.compute_car_loss(step=4, device=torch.device("cpu"))
    assert loss_pert.item() > 1e-4
    assert metrics_pert["car_loss"] > 1e-4
    loss_pert.backward()

    # Nonzero grads flow into AE L2..3 q_proj
    for layer_idx in (2, 3):
        q_grad = model.llm.layers[layer_idx].attn.q_proj[1].weight.grad
        assert q_grad is not None and q_grad.abs().max().item() > 0.0

    # ZERO grads into frozen VLM (img, embedder, expert-0, final_norms.0)
    for p in model.img.parameters():
        assert p.grad is None
    for p in model.llm.embedder.parameters():
        assert p.grad is None
    for blk in model.llm.layers:
        for sub in (
            blk.pre_attention_norms[0],
            blk.pre_ffw_norms[0],
            blk.mlps[0],
            blk.attn.q_proj[0],
            blk.attn.k_proj[0],
            blk.attn.v_proj[0],
            blk.attn.o_proj[0],
        ):
            if sub is not None:
                for p in sub.parameters():
                    assert p.grad is None
    for p in model.llm.final_norms[0].parameters():
        assert p.grad is None

    # Last layer MLP / V / O + final_norms.1 + action_out_proj get ZERO grad;
    # and no weight-rank constraint is active (ae_lowrank disabled).
    last_blk = model.llm.layers[3]
    for p in last_blk.mlps[1].parameters():
        assert p.grad is None
    for p in last_blk.attn.v_proj[1].parameters():
        assert p.grad is None
    for p in last_blk.attn.o_proj[1].parameters():
        assert p.grad is None
    for p in model.llm.final_norms[1].parameters():
        assert p.grad is None
    for p in model.action_out_proj.parameters():
        assert p.grad is None
    assert not model.ae_lowrank_cfg.enabled

    # 3. Verify FSDPVlaSftWorker.after_micro_batches scheduling & gradient accumulation
    class _NoOpScaler:
        def scale(self, loss):
            return loss

    worker = FSDPVlaSftWorker.__new__(FSDPVlaSftWorker)
    worker.model = model
    worker.amp_context = nullcontext()
    worker.grad_scaler = _NoOpScaler()
    worker.optimizer_steps = 1  # not divisible by car_every=4 -> skip
    assert worker.after_micro_batches() == {}

    model.zero_grad(set_to_none=True)
    worker.optimizer_steps = 4  # divisible by car_every=4 -> run CAR
    car_metrics = worker.after_micro_batches()
    assert set(car_metrics) >= {
        "car_loss",
        "car_wrist_share",
        "car_ext_share",
        "car_lang_share",
    }
    assert car_metrics["car_loss"] > 1e-4
    assert model.llm.layers[3].attn.q_proj[1].weight.grad is not None
    assert model.llm.layers[3].attn.q_proj[1].weight.grad.abs().max().item() > 0.0


def test_sft_contract_validation_layers_and_cross_checks(tmp_path: Path):
    """Verify all 3 layers of validate_sft_contract on valid and broken SFT configs."""
    import hashlib
    import json
    import sys

    sft_dir = Path(__file__).resolve().parents[2] / "examples/sft"
    if str(sft_dir) not in sys.path:
        sys.path.insert(0, str(sft_dir))

    import validate_sft_contract as vsc

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # Build a minimal synthetic upstream + canonical dataset with COLLECTION_CONFIG.json
    collect_dir = tmp_path / "pick_sim"
    ep_dir = collect_dir / "episodes/ep0"
    ep_dir.mkdir(parents=True)
    source_npz = ep_dir / "steps.npz"
    source_npz.write_bytes(b"stub")
    (collect_dir / "COLLECTION_CONFIG.json").write_text(
        json.dumps(
            {
                "randomization": {
                    "wrist_rpy_deg": [-12.0, 12.0],
                    "fovy_scale_range": [0.88, 1.12],
                }
            }
        )
    )

    upstream_dir = tmp_path / "upstream_canonical"
    upstream_dir.mkdir()
    up_train = upstream_dir / "train.jsonl"
    up_train.write_text(json.dumps({"source_npz": str(source_npz)}) + "\n")
    up_contract = upstream_dir / "contract.json"
    up_contract.write_text(json.dumps({"files": {"train.jsonl": _sha(up_train)}}))

    ds_dir = tmp_path / "D17-unit-h8-ee-local"
    ds_dir.mkdir()
    (ds_dir / "train.jsonl").symlink_to(up_train)
    sa_file = ds_dir / "statistics_anchors.json"
    sa_file.write_text(json.dumps({"anchors": [0, 1]}))
    sa_sha = _sha(sa_file)
    up_contract_sha = _sha(up_contract)

    norm_payload = {
        "action_horizon": 8,
        "action_dim": 10,
        "model_adapter": {"action_representation": "ee_local_delta_pose6d"},
        "source_contract_sha256": up_contract_sha,
        "statistics_anchors_sha256": sa_sha,
        "schemas": {
            "molmobot": {
                "action": {
                    "mean": [0.0] * 10,
                    "std": [1.0] * 10,
                    "q01": [-1.0] * 10,
                    "q99": [1.0] * 10,
                }
            }
        },
    }
    norm_file = ds_dir / "normalization.json"
    norm_file.write_text(json.dumps(norm_payload))
    (ds_dir / "contract.json").write_text(
        json.dumps(
            {
                "files": {
                    "normalization.json": _sha(norm_file),
                    "statistics_anchors.json": sa_sha,
                }
            }
        )
    )

    model_dir = tmp_path / "pi05_base_stub"
    model_dir.mkdir()

    # Fake CanonicalQtargetDataset returning clean normalized numeric items
    class _FakeDataset:
        def __init__(self, *args, **kwargs):
            self.episodes = list(range(10))
            self.ends = [10 * (i + 1) for i in range(10)]

        def numeric_item(self, idx: int):
            st = np.zeros(8, dtype=np.float32)
            act = np.zeros((8, 10), dtype=np.float32)
            mask = np.ones((8, 10), dtype=bool)
            return None, None, st, act, mask

    base_cfg = vsc.load_hydra_cfg(
        sft_dir / "config/franka_pickup_sft_pi05_ee_stage1.yaml",
        overrides=[
            f"data.train_data_paths={ds_dir}",
            f"actor.model.model_path={model_dir}",
            "data.samples_per_epoch=1267623",
            "runner.logger.log_path=/tmp/unit_sft_log",
        ],
    )

    orig_cls = vsc.CanonicalQtargetDataset
    vsc.CanonicalQtargetDataset = _FakeDataset
    try:
        # 1. Valid Stage-1 config passes cleanly & auto-discovers COLLECTION_CONFIG.json
        rep = vsc.validate_resolved_cfg(base_cfg, sample_episodes=10)
        assert rep.ok
        assert rep.cross is not None
        assert rep.cross.dataset_wrist_rpy_deg == 12.0
        assert abs(rep.cross.dataset_fovy_dev - 0.12) < 1e-6
        assert rep.cross.wrist_rand_source.endswith("COLLECTION_CONFIG.json")

        # 2. Broken: wrist_geom_aug=true on 3D randomized dataset -> hard reject
        bad_aug = vsc.load_hydra_cfg(
            sft_dir / "config/franka_pickup_sft_pi05_ee_stage1.yaml",
            overrides=[
                f"data.train_data_paths={ds_dir}",
                f"actor.model.model_path={model_dir}",
                "data.samples_per_epoch=1267623",
                "runner.logger.log_path=/tmp/unit_sft_log",
                "data.official.wrist_geom_aug=true",
            ],
        )
        with pytest.raises(vsc.SftContractValidationError, match="Double wrist distortion"):
            vsc.validate_resolved_cfg(bad_aug, sample_episodes=10)

        # 3. Broken: mismatched action_dim & qtarget_manifest_dir
        bad_dim = vsc.load_hydra_cfg(
            sft_dir / "config/franka_pickup_sft_pi05_ee_stage1.yaml",
            overrides=[
                f"data.train_data_paths={ds_dir}",
                f"actor.model.model_path={model_dir}",
                f"actor.model.openpi.qtarget_manifest_dir={tmp_path}",
                "actor.model.action_dim=8",
                "data.samples_per_epoch=1267623",
                "runner.logger.log_path=/tmp/unit_sft_log",
            ],
        )
        rep_dim = vsc.validate_sft_contract(bad_dim, sample_episodes=10)
        assert not rep_dim.ok
        assert any("action_dim=8" in e for e in rep_dim.errors)
        assert any("qtarget_manifest_dir" in e for e in rep_dim.errors)

        # 4. Broken Layer 2: ignore_frozen_submodules=true with no frozen params, bad LR/warmup/batch/divisibility
        bad_train = vsc.load_hydra_cfg(
            sft_dir / "config/franka_pickup_sft_pi05_ee_stage1.yaml",
            overrides=[
                f"data.train_data_paths={ds_dir}",
                f"actor.model.model_path={model_dir}",
                "data.samples_per_epoch=1267623",
                "runner.logger.log_path=/tmp/unit_sft_log",
                "+actor.fsdp_config.ignore_frozen_submodules=true",
                "actor.optim.lr=1.0e-6",
                "actor.optim.min_lr=5.0e-6",
                "actor.optim.lr_warmup_steps=3300",
                "actor.global_batch_size=380",
                "actor.model.openpi.ae_lowrank_every=20",
                "runner.save_interval=1650",
            ],
        )
        rep_tr = vsc.validate_sft_contract(bad_train, sample_episodes=10)
        assert not rep_tr.ok
        assert any("ignore_frozen_submodules=true" in e for e in rep_tr.errors)
        assert any("min_lr" in e for e in rep_tr.errors)
        assert any("lr_warmup_steps" in e for e in rep_tr.errors)
        assert any("global_batch_size=380" in e for e in rep_tr.errors)
        assert any("Off-manifold saves" in e for e in rep_tr.errors)

        # 5. Valid Stage-2 with ignore_frozen_submodules=true + matching canonical_qtarget.json
        s2_ckpt = tmp_path / "stage2_init"
        (s2_ckpt / "actor/upstream_assets").mkdir(parents=True)
        (s2_ckpt / "actor/upstream_assets/canonical_qtarget.json").write_text(
            json.dumps({"normalization": norm_payload})
        )
        valid_s2 = vsc.load_hydra_cfg(
            sft_dir / "config/franka_pickup_sft_pi05_ee_stage2_ae_lowrank.yaml",
            overrides=[
                f"data.train_data_paths={ds_dir}",
                f"actor.model.model_path={s2_ckpt}",
                "data.samples_per_epoch=1267623",
                "runner.logger.log_path=/tmp/unit_sft_log",
                "actor.model.openpi.ae_lowrank_every=0",
                "actor.model.openpi.ae_lowrank_base_ckpt=null",
                "+actor.fsdp_config.ignore_frozen_submodules=true",
                "actor.optim.lr=5.0e-6",
                "runner.max_steps=1650",
                "actor.optim.total_training_steps=1650",
                "runner.save_interval=660",
                "+runner.save_at_steps=[1650]",
            ],
        )
        assert vsc.validate_resolved_cfg(valid_s2, sample_episodes=10).ok

        # 6. Broken Stage-2: checkpoint canonical_qtarget.json has transplanted D13 anchors SHA
        bad_norm = dict(norm_payload)
        bad_norm["statistics_anchors_sha256"] = "deadbeef" * 8
        (s2_ckpt / "actor/upstream_assets/canonical_qtarget.json").write_text(
            json.dumps({"normalization": bad_norm})
        )
        with pytest.raises(
            vsc.SftContractValidationError, match="canonical_qtarget.json"
        ):
            vsc.validate_resolved_cfg(valid_s2, sample_episodes=10)

        # 7. Broken Layer 1: transplanted normalization.json (D13-style anchors/source mismatch)
        norm_file.write_text(json.dumps(bad_norm))
        (ds_dir / "contract.json").write_text(
            json.dumps(
                {
                    "files": {
                        "normalization.json": _sha(norm_file),
                        "statistics_anchors.json": sa_sha,
                    }
                }
            )
        )
        with pytest.raises(
            vsc.SftContractValidationError, match="statistics_anchors_sha256"
        ):
            vsc.validate_resolved_cfg(base_cfg, sample_episodes=10)
    finally:
        vsc.CanonicalQtargetDataset = orig_cls


def test_sft_contract_p0_guards_and_canonical_stage2_yaml(tmp_path: Path):
    """Verify ListConfig/DictConfig guard, strict Hydra typo rejection, and canonical Stage-2 YAML."""
    import hashlib
    import json
    import sys

    from hydra.errors import ConfigCompositionException
    from omegaconf import OmegaConf

    sft_dir = Path(__file__).resolve().parents[2] / "examples/sft"
    if str(sft_dir) not in sys.path:
        sys.path.insert(0, str(sft_dir))

    import run_sft_queue as rsq
    import validate_sft_contract as vsc

    # 1. P0: Long multi-dataset ListConfig (>255 chars) and DictConfig must NEVER raise OSError(ENAMETOOLONG)
    long_list_cfg = OmegaConf.create(
        {
            "cluster": {"component_placement": {"actor": "0-7"}},
            "runner": {"max_steps": 1000, "save_interval": 250},
            "data": {
                "type": "lerobot",
                "train_data_paths": [
                    {
                        "dataset_path": f"/very/long/multi/dataset/path/entry_{i}/" + "x" * 60,
                        "weight": 1.0,
                    }
                    for i in range(6)
                ],
            },
            "actor": {
                "micro_batch_size": 4,
                "global_batch_size": 32,
                "optim": {"lr": 1.0e-5, "min_lr": 1.0e-6, "lr_warmup_steps": 10},
                "fsdp_config": {"strategy": "fsdp", "sharding_strategy": "full_shard"},
                "model": {"openpi": {}},
            },
        }
    )
    assert len(str(long_list_cfg.data.train_data_paths)) > 255
    assert vsc._is_canonical_qtarget_cfg(long_list_cfg) is False
    rep_list = vsc.validate_resolved_cfg(long_list_cfg, sample_episodes=5)
    assert rep_list.ok

    dict_cfg = OmegaConf.create(
        {
            "cluster": {"component_placement": {"actor": "0-3"}},
            "runner": {"max_steps": 100, "save_interval": 50},
            "data": {
                "type": "official_mixture",
                "train_data_paths": {
                    "target": "/path/to/target",
                    "auxiliary": "/path/to/aux",
                },
                "official": {"recipe": "target_exposure"},
            },
            "actor": {
                "micro_batch_size": 2,
                "global_batch_size": 8,
                "optim": {"lr": 1.0e-5, "min_lr": 1.0e-6, "lr_warmup_steps": 5},
                "fsdp_config": {"strategy": "fsdp", "sharding_strategy": "full_shard"},
                "model": {"openpi": {}},
            },
        }
    )
    assert vsc._is_canonical_qtarget_cfg(dict_cfg) is False
    assert vsc.validate_resolved_cfg(dict_cfg, sample_episodes=5).ok

    # Canonical qtarget with ListConfig fails cleanly at Layer 1 instead of OSError
    bad_canonical_list = OmegaConf.merge(
        long_list_cfg,
        {"data": {"type": "official_mixture", "official": {"recipe": "canonical_qtarget"}}},
    )
    rep_bad_list = vsc.validate_sft_contract(bad_canonical_list, sample_episodes=5)
    assert not rep_bad_list.ok
    assert any("must be a single dataset directory path" in e for e in rep_bad_list.errors)

    # 2. P0: Bare override typo must fail loudly with Hydra ConfigCompositionException (no silent ++)
    stage1_yaml = sft_dir / "config/franka_pickup_sft_pi05_ee_stage1.yaml"
    with pytest.raises(ConfigCompositionException):
        vsc.load_hydra_cfg(
            stage1_yaml,
            overrides=["data.official.wrist_geom_augg=true"],
        )
    with pytest.raises(ConfigCompositionException):
        vsc.load_hydra_cfg(
            stage1_yaml,
            overrides=["actor.optm.lr=5.0e-6"],
        )

    # Valid explicit +key=val override still succeeds
    cfg_plus = vsc.load_hydra_cfg(
        stage1_yaml,
        overrides=["+runner.save_at_steps=[1650]"],
    )
    assert list(cfg_plus.runner.save_at_steps) == [1650]

    # 3. P1: Canonical Stage-2 HardReset_AEFree YAML defaults & full contract validation
    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    ds_dir = tmp_path / "D17-stage2-unit"
    ds_dir.mkdir()
    (ds_dir / "train.jsonl").write_text(json.dumps({"source_npz": "/tmp/stub.npz"}) + "\n")
    sa_file = ds_dir / "statistics_anchors.json"
    sa_file.write_text(json.dumps({"anchors": [0]}))
    sa_sha = _sha(sa_file)
    norm_payload = {
        "action_horizon": 8,
        "action_dim": 10,
        "model_adapter": {"action_representation": "ee_local_delta_pose6d"},
        "source_contract_sha256": "a" * 64,
        "statistics_anchors_sha256": sa_sha,
        "schemas": {
            "molmobot": {
                "action": {
                    "mean": [0.0] * 10,
                    "std": [1.0] * 10,
                    "q01": [-1.0] * 10,
                    "q99": [1.0] * 10,
                }
            }
        },
    }
    norm_file = ds_dir / "normalization.json"
    norm_file.write_text(json.dumps(norm_payload))
    (ds_dir / "contract.json").write_text(
        json.dumps(
            {
                "files": {
                    "normalization.json": _sha(norm_file),
                    "statistics_anchors.json": sa_sha,
                }
            }
        )
    )
    s2_ckpt = tmp_path / "stage2_init_ckpt"
    (s2_ckpt / "actor/upstream_assets").mkdir(parents=True)
    (s2_ckpt / "actor/model_state_dict").mkdir(parents=True)
    (s2_ckpt / "actor/upstream_assets/canonical_qtarget.json").write_text(
        json.dumps({"normalization": norm_payload})
    )
    torch.save(
        {f"llm.layers.0.k{i}": torch.zeros(1) for i in range(667)},
        s2_ckpt / "actor/model_state_dict/full_weights.pt",
    )

    seen_numeric_cache: list[Any] = []

    class _FakeDataset:
        def __init__(self, *args, **kwargs):
            seen_numeric_cache.append(kwargs.get("numeric_cache_dir"))
            self.episodes = list(range(6))
            self.ends = [10 * (i + 1) for i in range(6)]

        def numeric_item(self, idx: int):
            return (
                None,
                None,
                np.zeros(8, dtype=np.float32),
                np.zeros((8, 10), dtype=np.float32),
                np.ones((8, 10), dtype=bool),
            )

    canonical_s2_yaml = (
        sft_dir / "config/franka_pickup_sft_pi05_ee_stage2_hardreset_aefree.yaml"
    )
    num_cache_dir = tmp_path / "num_cache"
    num_cache_dir.mkdir()
    s2_cfg = vsc.load_hydra_cfg(
        canonical_s2_yaml,
        overrides=[
            f"data.train_data_paths={ds_dir}",
            f"actor.model.model_path={s2_ckpt}",
            f"data.official.numeric_cache_dir={num_cache_dir}",
            "data.samples_per_epoch=1267623",
            "runner.logger.log_path=/tmp/unit_s2_log",
        ],
    )
    assert s2_cfg.data.official.wrist_geom_aug is False
    assert s2_cfg.actor.model.openpi.ae_lowrank_every == 0
    assert s2_cfg.actor.model.openpi.ae_lowrank_base_ckpt is None
    assert s2_cfg.actor.optim.lr == pytest.approx(5.0e-6)
    assert s2_cfg.actor.optim.min_lr == pytest.approx(1.0e-6)
    assert s2_cfg.actor.optim.lr_warmup_steps == 100
    assert s2_cfg.runner.max_steps == 1650
    assert s2_cfg.actor.optim.total_training_steps == 1650
    assert s2_cfg.runner.save_interval == 660
    assert list(s2_cfg.runner.save_at_steps) == [1650]
    assert s2_cfg.actor.optim.fused_adamw is True
    assert s2_cfg.actor.fsdp_config.forward_prefetch is True
    assert s2_cfg.actor.fsdp_config.mixed_precision.reduce_dtype == "bf16"
    assert s2_cfg.actor.fsdp_config.ignore_frozen_submodules is True
    assert s2_cfg.actor.fsdp_config.save_dcp_checkpoint is False

    orig_cls = vsc.CanonicalQtargetDataset
    vsc.CanonicalQtargetDataset = _FakeDataset
    try:
        rep_s2 = vsc.validate_resolved_cfg(s2_cfg, sample_episodes=4)
        assert rep_s2.ok
        assert rep_s2.cross is not None
        assert rep_s2.cross.tensor_count == 667
        assert seen_numeric_cache == [num_cache_dir]
    finally:
        vsc.CanonicalQtargetDataset = orig_cls

    # 4. P1: run_sft_queue max_steps parity check & failed-job manifest status update
    manifest_bad_steps = tmp_path / "QUEUE_BAD_STEPS.json"
    manifest_bad_steps.write_text(
        json.dumps(
            {
                "queue_root": str(tmp_path / "q_bad"),
                "base_ckpt": str(s2_ckpt),
                "jobs": [
                    {
                        "id": "J1",
                        "experiment_name": "exp_mismatch",
                        "config_name": "franka_pickup_sft_pi05_ee_stage2_hardreset_aefree",
                        "dataset": str(ds_dir),
                        "model_path": str(s2_ckpt),
                        "max_steps": 999,
                        "overrides": [
                            f"data.train_data_paths={ds_dir}",
                            "data.samples_per_epoch=1000",
                        ],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="manifest max_steps=999 != Hydra-resolved"):
        rsq.run_queue(manifest_bad_steps, dry_run=True)

    manifest_fail = tmp_path / "QUEUE_FAIL.json"
    manifest_fail.write_text(
        json.dumps(
            {
                "queue_root": str(tmp_path / "q_fail"),
                "base_ckpt": str(s2_ckpt),
                "jobs": [
                    {
                        "id": "J_FAIL",
                        "experiment_name": "exp_fail",
                        "config_name": "franka_pickup_sft_pi05_ee_stage2_hardreset_aefree",
                        "dataset": str(ds_dir),
                        "model_path": str(s2_ckpt),
                        "max_steps": 1650,
                        "overrides": [
                            f"data.train_data_paths={ds_dir}",
                            "data.samples_per_epoch=1000",
                        ],
                    }
                ],
            }
        )
    )
    orig_preflight = rsq.run_preflight

    def _boom(**kwargs):
        raise RuntimeError("injected_preflight_failure")

    rsq.run_preflight = _boom
    try:
        with pytest.raises(RuntimeError, match="injected_preflight_failure"):
            rsq.run_queue(manifest_fail, dry_run=False)
    finally:
        rsq.run_preflight = orig_preflight

    final_state = json.loads(manifest_fail.read_text())
    assert final_state["status"] == "failed"
    assert final_state["jobs"][0]["status"] == "failed"
    assert "injected_preflight_failure" in final_state["jobs"][0]["note"]

    # 5. P0: run_sft_queue.run_preflight preserves leading '+' overrides
    captured_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))

    orig_subproc = rsq.subprocess.run
    rsq.subprocess.run = _fake_subproc_run
    try:
        rsq.run_preflight(
            python_bin="python",
            config_name="franka_pickup_sft_pi05_ee_stage2_hardreset_aefree",
            dataset=ds_dir,
            model_path=s2_ckpt,
            base_ckpt=s2_ckpt,
            stage1_ckpt=None,
            overrides=["+runner.save_at_steps=[1650]", "actor.optim.lr=5.0e-6"],
            env={},
        )
    finally:
        rsq.subprocess.run = orig_subproc
    assert len(captured_cmds) == 1
    assert "+runner.save_at_steps=[1650]" in captured_cmds[0]

    # 6. P1: sync_ckpt_4090 build-retain missing train_config.pkl guard + alpha idempotency check
    import sync_ckpt_4090 as sc4090

    bad_ft_dir = tmp_path / "ft_missing_tcfg"
    (bad_ft_dir / "actor/model_state_dict").mkdir(parents=True)
    (bad_ft_dir / "actor/upstream_assets").mkdir(parents=True)
    (bad_ft_dir / "actor/model_state_dict/full_weights.pt").write_bytes(b"stub")
    (bad_ft_dir / "actor/upstream_assets/canonical_qtarget.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="train_config.pkl"):
        sc4090.build_retain_nvme(
            dest_name="retain_test",
            ft_name=None,
            ft_dir=bad_ft_dir,
            alpha=0.6,
            base_safetensors=tmp_path / "base.safetensors",
            nvme_root=tmp_path / "nvme",
            home_models_root=tmp_path / "home_models",
            eval_fr3_script=tmp_path / "eval_fr3.py",
            skip_eval_fr3_check=True,
        )

    # 7. P1: sync_ckpt_4090 --require-complete / --wait-complete / staging cleanup tests
    missing_cc_dir = tmp_path / "ckpt_no_complete"
    (missing_cc_dir / "actor/model_state_dict").mkdir(parents=True)
    (missing_cc_dir / "actor/model_state_dict/full_weights.pt").write_bytes(b"stub")
    with pytest.raises(FileNotFoundError, match="CHECKPOINT_COMPLETE.json"):
        sc4090.pack_checkpoint(
            dest_name="no_cc_test",
            ckpt_dir=missing_cc_dir,
            base_safetensors=tmp_path / "base.safetensors",
            out_dir=tmp_path / "out_pack",
            require_complete=True,
        )

    tr_args = sc4090.build_parser().parse_args(
        [
            "transfer",
            "--model",
            f"wait_test=nxb:{missing_cc_dir}",
            "--work-dir",
            str(tmp_path / "work"),
            "--wait-complete",
            "--poll-interval",
            "0.05",
            "--wait-timeout",
            "0.12",
        ]
    )
    assert tr_args.wait_complete is True
    assert tr_args.keep_stage_packs is False
    orch = sc4090.TransferOrchestrator(tr_args)
    with pytest.raises(TimeoutError, match="CHECKPOINT_COMPLETE.json"):
        orch.wait_for_checkpoint_complete({"name": "wait_test", "source": "nxb", "ckpt_dir": str(missing_cc_dir)})

    (missing_cc_dir / "CHECKPOINT_COMPLETE.json").write_text("{not valid json")
    with pytest.raises(ValueError, match="Invalid CHECKPOINT_COMPLETE.json"):
        sc4090.pack_checkpoint(
            dest_name="bad_cc_test",
            ckpt_dir=missing_cc_dir,
            base_safetensors=tmp_path / "base.safetensors",
            out_dir=tmp_path / "out_pack",
            require_complete=True,
        )

    (missing_cc_dir / "CHECKPOINT_COMPLETE.json").write_text(
        json.dumps({"global_step": 100, "completed_at": "2026-12-03T00:00:00Z", "actor_path": str(missing_cc_dir / "actor")})
    )
    orch.wait_for_checkpoint_complete({"name": "wait_test", "source": "nxb", "ckpt_dir": str(missing_cc_dir)})

    # Transient BJD SSH error during --wait-complete must retry rather than abort immediately.
    probe_calls = {"n": 0}
    orig_check = orch._check_complete_once

    def _flaky_bjd_probe(src: str, cdir: str) -> bool:
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            raise OSError("transient ssh drop")
        return True

    orch._check_complete_once = _flaky_bjd_probe
    try:
        orch.wait_for_checkpoint_complete({"name": "bjd_wait", "source": "bjd", "ckpt_dir": "/remote/ckpt"})
    finally:
        orch._check_complete_once = orig_check
    assert probe_calls["n"] == 2

    # 8. P1: eval_fr3.py bench backend validation & dry-run contract
    eval_fr3_dir = Path(__file__).resolve().parents[2] / "evaluations/realworld"
    if str(eval_fr3_dir) not in sys.path:
        sys.path.insert(0, str(eval_fr3_dir))
    import eval_fr3 as ef3

    assert ef3._parse_bench_backends("eager,flash_attention_2") == ["eager", "flash_attention_2"]
    assert ef3._parse_compile_modes("false,true") == [False, True]
    with pytest.raises(ValueError, match="Unsupported attention backend"):
        ef3._parse_bench_backends("eager,sdpa")
    fake_eval_root = tmp_path / "pickup/evaluations"
    fake_model = tmp_path / "pickup/models/20261203_dummy"
    fake_eval_root.mkdir(parents=True)
    fake_model.mkdir(parents=True)
    rc = ef3.main(["--eval-root", str(fake_eval_root), "bench", "-m", "20261203_dummy", "--backends", "eager", "--compile-modes", "false,true", "--dry-run"])
    assert rc == 0



