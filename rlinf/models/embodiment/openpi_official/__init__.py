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

"""Optional upstream OpenPI integration, separate from RLinf's in-tree port."""

import json
from pathlib import Path
from typing import Any


def get_model(cfg: Any, torch_dtype: Any = None) -> Any:
    """Load an original PyTorch checkpoint without changing parameter dtypes."""
    from openpi.policies.policy_config import create_trained_policy

    from rlinf.models.embodiment.openpi_official.config import load_train_config
    from rlinf.models.embodiment.openpi_official.policy import (
        OfficialOpenPiPolicy,
        load_exported_policy,
    )

    if torch_dtype is not None:
        raise ValueError(
            "openpi_official requires precision=null to retain checkpoint dtypes"
        )
    train_config = load_train_config(cfg.model_path, cfg.openpi_official.config_name)
    qtarget_path = Path(cfg.model_path) / "assets" / "canonical_qtarget.json"
    qtarget_manifest = cfg.openpi_official.get("qtarget_manifest_dir")
    arm_action_dim = None
    physical_action_dim = None
    recipe_assets = Path(cfg.model_path) / "assets" / "realized_trajectory.json"
    manifest_dir = cfg.openpi_official.get("trajectory_manifest_dir")
    if qtarget_path.is_file() or qtarget_manifest is not None:
        from types import SimpleNamespace

        from safetensors import safe_open
        from safetensors.torch import load_model

        from rlinf.data.datasets.openpi_official.qtarget import (
            OFFICIAL_FULL32_LOSS_CONTRACT,
            OFFICIAL_FULL32_SAMPLER_CONTRACT,
            QtargetInputTransform,
            QtargetOutputTransform,
            qtarget_assets,
        )

        assets = (
            qtarget_assets(qtarget_manifest)
            if qtarget_manifest is not None
            else json.loads(qtarget_path.read_text())
        )
        adapter = assets["normalization"].get("model_adapter", {})
        if adapter.get("loss_reduction") == "arm_gripper_7_1":
            arm_action_dim = adapter["arm_action_dim"]
        sampler = assets.get("sampler_contract")
        loss_contract = assets.get("loss_contract")
        if loss_contract is not None:
            if (
                loss_contract != OFFICIAL_FULL32_LOSS_CONTRACT
                or sampler != OFFICIAL_FULL32_SAMPLER_CONTRACT
                or adapter.get("loss_reduction") != "full_action_mean"
                or adapter.get("action_representation") != "absolute"
                or adapter.get("common_arm_mask", False)
                or train_config.model.action_dim != 32
            ):
                raise ValueError("Unsupported official full32 loss/sampler contract")
            arm_action_dim = None
            physical_action_dim = None
        elif sampler is not None:
            physical_action_dim = assets["normalization"]["action_dim"]
            if sampler != {
                "name": "known_zero_linear_fm_padding",
                "version": 1,
                "physical_action_dim": physical_action_dim,
                "padding_clean_value": 0.0,
                "padding_path": "time_times_initial_noise",
            }:
                raise ValueError("Unsupported canonical sampler contract")
        if qtarget_path.is_file():
            saved_assets = json.loads(qtarget_path.read_text())
            if {k: v for k, v in assets.items() if k != "image_crop_mode"} != {
                k: v for k, v in saved_assets.items() if k != "image_crop_mode"
            }:
                raise ValueError(
                    "Checkpoint and requested canonical qtarget assets differ"
                )
            if "image_crop_mode" in saved_assets and "image_crop_mode" not in assets:
                assets["image_crop_mode"] = saved_assets["image_crop_mode"]
        weight_path = str(Path(cfg.model_path) / "model.safetensors")
        with safe_open(weight_path, framework="pt", device="cpu") as file:
            saved_heatmap = "target_heatmap_proj.weight" in file.keys()
        if saved_heatmap:
            from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

            core = PI0Pytorch(train_config.model)
            core.enable_target_heatmap()
        else:
            core = train_config.model.load_pytorch(train_config, weight_path)
        core.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        load_model(core, weight_path, strict=True, device="cpu")
        if not saved_heatmap and cfg.openpi_official.get("target_heatmap", False):
            core.enable_target_heatmap()
        core.to("cpu").eval()
        policy = SimpleNamespace(
            _model=core,
            _input_transform=QtargetInputTransform(train_config, assets),
            _output_transform=QtargetOutputTransform(assets),
            _sample_kwargs={"num_steps": cfg.num_steps},
        )
    elif recipe_assets.is_file() or manifest_dir is not None:
        from rlinf.models.embodiment.openpi_official.trajectory import (
            TrajectoryInputTransform,
            TrajectoryOutputTransform,
            trajectory_assets,
        )

        assets = (
            trajectory_assets(manifest_dir)
            if manifest_dir is not None
            else json.loads(recipe_assets.read_text())
        )
        if recipe_assets.is_file() and assets != json.loads(recipe_assets.read_text()):
            raise ValueError(
                "Checkpoint and requested realized trajectory assets differ"
            )
        from types import SimpleNamespace

        from safetensors.torch import load_model

        weight_path = str(Path(cfg.model_path) / "model.safetensors")
        core = train_config.model.load_pytorch(train_config, weight_path)
        core.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        if (Path(cfg.model_path) / "EXPORT.json").is_file():
            load_model(core, weight_path, strict=True, device="cpu")
        core.to("cpu").eval()
        policy = SimpleNamespace(
            _model=core,
            _input_transform=TrajectoryInputTransform(train_config, assets),
            _output_transform=TrajectoryOutputTransform(assets),
            _sample_kwargs={"num_steps": cfg.num_steps},
        )
    else:
        loader = (
            load_exported_policy
            if (Path(cfg.model_path) / "EXPORT.json").is_file()
            else create_trained_policy
        )
        policy = loader(
            train_config,
            cfg.model_path,
            pytorch_device="cpu",
            sample_kwargs={"num_steps": cfg.num_steps},
        )
    target_aux_mode = cfg.openpi_official.get("target_aux_mode")
    if target_aux_mode is not None:
        policy._model.enable_target_position_head(target_aux_mode)
    tcp_path_weight = cfg.openpi_official.get("tcp_path_loss_weight")
    tcp_path = None
    if tcp_path_weight is not None:
        if not (qtarget_path.is_file() or qtarget_manifest is not None):
            raise ValueError("TCP path loss requires canonical qtarget assets")
        if target_aux_mode is not None or tcp_path_weight < 0:
            raise ValueError(
                "TCP path loss requires a nonnegative weight and no position head"
            )
        from rlinf.models.embodiment.openpi_official.tcp_path import TcpPathLoss

        tcp_path = TcpPathLoss(assets["normalization"])
    return OfficialOpenPiPolicy(
        policy,
        freeze_vision=cfg.openpi_official.freeze_vision,
        arm_action_dim=arm_action_dim,
        physical_action_dim=physical_action_dim,
        tcp_path=tcp_path,
        tcp_path_weight=tcp_path_weight,
    )
