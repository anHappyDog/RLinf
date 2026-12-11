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

"""Unit tests for late-stage VLM LR consolidation and external-view Gram anchor."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.hybrid_engines.fsdp.utils import get_lr_scheduler
from rlinf.models.embodiment.openpi.vl_consistency import (
    build_vl_consistency_config,
    compute_external_gram_geometry_loss,
)


def test_vlm_lr_consolidate_schedule_exact_and_resumable() -> None:
    p_ae = torch.nn.Parameter(torch.zeros(4))
    p_vlm = torch.nn.Parameter(torch.zeros(4))
    p_vis = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW(
        [
            {"params": [p_ae], "lr": 1.0e-5, "lr_schedule_tag": "default"},
            {"params": [p_vlm], "lr": 1.0e-5, "lr_schedule_tag": "vlm"},
            {"params": [p_vis], "lr": 1.0e-6, "lr_schedule_tag": "vlm"},
        ]
    )
    sched = get_lr_scheduler(
        lr_scheduler="openpi_cosine",
        optimizer=opt,
        num_warmup_steps=450,
        num_training_steps=11334,
        min_lr=1.0e-6,
        vlm_lr_consolidate_start_step=2833,
        vlm_lr_consolidate_end_step=5667,
        vlm_lr_consolidate_min_mult=0.25,
    )

    def lrs_at(step: int) -> tuple[float, float, float]:
        sched.last_epoch = step - 1
        sched.step()
        return tuple(g["lr"] for g in opt.param_groups)

    # Step 450 (peak warmup): VLM consolidation not started yet -> AE == VLM, vision == 0.1*VLM.
    ae_450, vlm_450, vis_450 = lrs_at(450)
    assert math.isclose(ae_450, 1.0e-5, rel_tol=1e-6)
    assert math.isclose(vlm_450, ae_450, rel_tol=1e-6)
    assert math.isclose(vis_450, 0.1 * vlm_450, rel_tol=1e-6)

    # Step 2833 (exact start of consolidation): multiplier == 1.0.
    ae_2833, vlm_2833, vis_2833 = lrs_at(2833)
    assert math.isclose(vlm_2833, ae_2833, rel_tol=1e-6)
    assert math.isclose(vis_2833, 0.1 * vlm_2833, rel_tol=1e-6)

    # Midpoint step 4250: u = 0.5 -> 0.25**0.5 = 0.5.
    ae_4250, vlm_4250, vis_4250 = lrs_at(4250)
    assert math.isclose(vlm_4250 / ae_4250, 0.5, rel_tol=1e-4)
    assert math.isclose(vis_4250 / vlm_4250, 0.1, rel_tol=1e-6)

    # Step 5667 and 11334 (full consolidation): strictly 0.25x nominal, never recursive.
    ae_5667, vlm_5667, vis_5667 = lrs_at(5667)
    assert math.isclose(vlm_5667 / ae_5667, 0.25, rel_tol=1e-6)
    assert math.isclose(vis_5667 / vlm_5667, 0.1, rel_tol=1e-6)

    # Save & reload state_dict at step 5667, then advance to 11334.
    saved = sched.state_dict()
    opt2 = torch.optim.AdamW(
        [
            {
                "params": [torch.nn.Parameter(torch.zeros(4))],
                "lr": 1.0e-5,
                "lr_schedule_tag": "default",
            },
            {
                "params": [torch.nn.Parameter(torch.zeros(4))],
                "lr": 1.0e-5,
                "lr_schedule_tag": "vlm",
            },
            {
                "params": [torch.nn.Parameter(torch.zeros(4))],
                "lr": 1.0e-6,
                "lr_schedule_tag": "vlm",
            },
        ]
    )
    sched2 = get_lr_scheduler(
        lr_scheduler="openpi_cosine",
        optimizer=opt2,
        num_warmup_steps=450,
        num_training_steps=11334,
        min_lr=1.0e-6,
        vlm_lr_consolidate_start_step=2833,
        vlm_lr_consolidate_end_step=5667,
        vlm_lr_consolidate_min_mult=0.25,
    )
    sched2.load_state_dict(saved)
    assert math.isclose(opt2.param_groups[0]["lr"], ae_5667, rel_tol=1e-6)
    assert math.isclose(opt2.param_groups[1]["lr"], vlm_5667, rel_tol=1e-6)
    assert math.isclose(opt2.param_groups[2]["lr"], vis_5667, rel_tol=1e-6)

    sched2.last_epoch = 11333
    sched2.step()
    ae_end, vlm_end, vis_end = tuple(g["lr"] for g in opt2.param_groups)
    assert math.isclose(ae_end, 1.0e-6, rel_tol=1e-6)
    assert math.isclose(vlm_end, 0.25e-6, rel_tol=1e-6)
    assert math.isclose(vis_end, 0.025e-6, rel_tol=1e-6)


def test_vlm_lr_consolidate_validation_rejects_invalid_configs() -> None:
    p = torch.nn.Parameter(torch.zeros(4))
    opt_no_tag = torch.optim.AdamW([{"params": [p], "lr": 1.0e-5}])
    with pytest.raises(ValueError, match="lr_schedule_tag='vlm'"):
        get_lr_scheduler(
            lr_scheduler="openpi_cosine",
            optimizer=opt_no_tag,
            num_warmup_steps=10,
            num_training_steps=100,
            vlm_lr_consolidate_start_step=20,
            vlm_lr_consolidate_end_step=50,
            vlm_lr_consolidate_min_mult=0.25,
        )
    opt_tagged = torch.optim.AdamW(
        [{"params": [p], "lr": 1.0e-5, "lr_schedule_tag": "vlm"}]
    )
    with pytest.raises(ValueError, match="vlm_lr_consolidate_start_step"):
        get_lr_scheduler(
            lr_scheduler="openpi_cosine",
            optimizer=opt_tagged,
            num_warmup_steps=10,
            num_training_steps=100,
            vlm_lr_consolidate_start_step=50,
            vlm_lr_consolidate_end_step=50,
            vlm_lr_consolidate_min_mult=0.25,
        )


def test_external_gram_geometry_loss_rotation_invariant_and_wrist_excluded() -> None:
    torch.manual_seed(0)
    bsz, n_patches, dim = 2, 16, 32
    # 3 cameras (2 external + 1 wrist) of 16 patches (4x4 -> pool to 2x2) + 4 lang tokens.
    seq_len = 3 * n_patches + 4
    base_h = torch.randn(bsz, seq_len, dim)
    # Apply an arbitrary orthogonal rotation Q to student features.
    q_mat, _ = torch.linalg.qr(torch.randn(dim, dim))
    student_h = (base_h @ q_mat).clone().detach().requires_grad_(True)

    # Corrupt wrist slice heavily on student; must have ZERO effect on external Gram loss.
    image_slices = {
        "base_0_rgb": slice(0, n_patches),
        "base_1_rgb": slice(n_patches, 2 * n_patches),
        "left_wrist_0_rgb": slice(2 * n_patches, 3 * n_patches),
    }
    student_h_mod = student_h.clone()
    student_h_mod[:, image_slices["left_wrist_0_rgb"], :] = (
        student_h_mod[:, image_slices["left_wrist_0_rgb"], :] * 100.0 + 7.0
    )
    image_masks = {
        "base_0_rgb": torch.tensor([True, True]),
        "base_1_rgb": torch.tensor([True, False]),
        "left_wrist_0_rgb": torch.tensor([True, True]),
    }

    loss_rot, metrics_rot = compute_external_gram_geometry_loss(
        student_h_mod,
        base_h,
        image_slices,
        image_masks,
        batch_size=bsz,
        pool_grid=2,
    )
    assert loss_rot.item() < 1e-10
    assert metrics_rot["vl/geom_h_views"].item() == 3.0

    # Non-orthogonal perturbation on present external view produces positive loss & gradient.
    pert = base_h.clone().detach().requires_grad_(True)
    pert_ext = pert.clone()
    pert_ext[:, image_slices["base_0_rgb"], :] = pert_ext[
        :, image_slices["base_0_rgb"], :
    ] + 0.5 * torch.randn(bsz, n_patches, dim)
    loss_pert, _ = compute_external_gram_geometry_loss(
        pert_ext,
        base_h,
        image_slices,
        image_masks,
        batch_size=bsz,
        pool_grid=2,
    )
    assert loss_pert.item() > 1e-3
    loss_pert.backward()
    assert pert.grad is not None
    # Masked-out base_1_rgb on sample 1 and wrist on both samples receive zero gradient.
    assert pert.grad[:, image_slices["left_wrist_0_rgb"], :].abs().max().item() == 0.0
    assert pert.grad[1, image_slices["base_1_rgb"], :].abs().max().item() == 0.0
    assert pert.grad[0, image_slices["base_0_rgb"], :].abs().max().item() > 0.0


def test_external_gram_geometry_loss_packed_matches_dense() -> None:
    torch.manual_seed(42)
    bsz, n_patches, dim = 2, 16, 16
    seq_len = 2 * n_patches
    image_slices = {
        "base_0_rgb": slice(0, n_patches),
        "base_1_rgb": slice(n_patches, 2 * n_patches),
    }
    image_masks = {
        "base_0_rgb": torch.tensor([True, True]),
        "base_1_rgb": torch.tensor([True, False]),
    }
    prefix_mask = torch.cat(
        [
            image_masks["base_0_rgb"][:, None].expand(bsz, n_patches),
            image_masks["base_1_rgb"][:, None].expand(bsz, n_patches),
        ],
        dim=1,
    )
    student_dense = torch.randn(bsz, seq_len, dim, requires_grad=True)
    base_dense = torch.randn(bsz, seq_len, dim)

    flat_valid = prefix_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    lengths = prefix_mask.sum(dim=1)
    cu_seqlens = torch.cat(
        [torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32)]
    )
    packed_meta = SimpleNamespace(
        prefix_length=seq_len,
        prefix_cu_seqlens=cu_seqlens,
        flat_valid_indices=flat_valid,
    )
    student_packed = student_dense.reshape(-1, dim)[flat_valid].unsqueeze(0)
    base_packed = base_dense.reshape(-1, dim)[flat_valid].unsqueeze(0)

    loss_dense, _ = compute_external_gram_geometry_loss(
        student_dense,
        base_dense,
        image_slices,
        image_masks,
        batch_size=bsz,
        pool_grid=2,
    )
    loss_packed, _ = compute_external_gram_geometry_loss(
        student_packed,
        base_packed,
        image_slices,
        image_masks,
        batch_size=bsz,
        student_packed_meta=packed_meta,
        base_packed_meta=packed_meta,
        pool_grid=2,
    )
    assert torch.allclose(loss_dense, loss_packed, atol=1e-6)


def test_geom_anchor_config_validation() -> None:
    cfg = build_vl_consistency_config(
        OmegaConf.create(
            {
                "geom_anchor_layer": 12,
                "geom_anchor_weight": 0.05,
                "geom_anchor_pool_grid": 4,
            }
        ),
        default_base_ckpt_path="/tmp/base_ckpt",
    )
    assert cfg.geom_anchor_enabled
    assert cfg.enabled
    assert cfg.base_v_anchor_ckpt_path == "/tmp/base_ckpt"

    with pytest.raises(ValueError, match="geom_anchor_layer"):
        build_vl_consistency_config(
            OmegaConf.create({"geom_anchor_layer": -1, "geom_anchor_weight": 0.05})
        )
    with pytest.raises(ValueError, match="geom_anchor_pool_grid"):
        build_vl_consistency_config(
            OmegaConf.create(
                {
                    "geom_anchor_layer": 12,
                    "geom_anchor_weight": 0.05,
                    "geom_anchor_pool_grid": 1,
                }
            )
        )
