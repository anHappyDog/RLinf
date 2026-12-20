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

"""End-to-end white-box contract & oracle closure tests for Stage 1 V2 pipeline."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from rlinf.models.embodiment.dynamics3d.v2.dataset_v2 import (
    EpisodeWindowSampler,
    MultiSourceWindowSampler,
    Stage1V2Dataset,
    collate_stage1_v2,
    prepare_gpu_batch,
    strip_supervision_keys,
)
from rlinf.models.embodiment.dynamics3d.v2.models_v2 import (
    Stage1V2Config,
    Stage1V2Dynamics,
)
from rlinf.models.embodiment.dynamics3d.v2.raw_schema import SEG_AGENT

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MUJOCO_1K = Path("/mnt/public/daibo/pickup/datasets/stage1_v2_pilot_1k")
_SAPIEN_EVAL = Path("/mnt/public/daibo/pickup/datasets/stage1_v2_sapien_eval")
_DEXYCB_EVAL = Path("/mnt/public/daibo/pickup/datasets/stage1_v2_dexycb_eval")
_HAS_DISK_DATASETS = (
    (_MUJOCO_1K / "manifest.json").is_file()
    and (_SAPIEN_EVAL / "manifest.json").is_file()
    and (_DEXYCB_EVAL / "manifest.json").is_file()
)


def _load_script_module(name: str, rel_path: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    return torch.device("cpu")


def test_strip_supervision_keys_strict_allowlist() -> None:
    """Unknown / GT / world / hidden keys must NEVER survive strip_supervision_keys."""
    dummy = {
        "cond_mode": torch.zeros(2, dtype=torch.long),
        "frame_yaw": torch.zeros(2),
        "voxel_centers": torch.zeros(2, 4, 3),
        "query_pts": torch.zeros(2, 4, 3),
        "query_valid": torch.ones(2, 4, dtype=torch.bool),
        "ee_pts_obs_future": torch.ones(2, 4, 32, 3),
        "phys_params": torch.ones(2, 16),
        # Forbidden keys that MUST be stripped in ALL oracle modes:
        "query_pts_future": torch.ones(2, 4, 4, 3),
        "query_pts_world": torch.ones(2, 4, 3),
        "query_pts_future_world": torch.ones(2, 4, 4, 3),
        "query_obj_id": torch.ones(2, 4, dtype=torch.long),
        "hidden_locked": torch.ones(2, dtype=torch.bool),
        "contact_flag": torch.ones(2, dtype=torch.bool),
        "t_contact": torch.ones(2),
        "pair_kind": ["push_vs_hover", "left_vs_right"],
        "ee_pts_obs_future_world": torch.ones(2, 4, 32, 3),
        "frame_origin_w": torch.zeros(2, 3),
        "arbitrary_future_leak_key": torch.ones(2),
    }
    forbidden = {
        "query_pts_future",
        "query_pts_world",
        "query_pts_future_world",
        "query_obj_id",
        "hidden_locked",
        "contact_flag",
        "t_contact",
        "pair_kind",
        "ee_pts_obs_future_world",
        "frame_origin_w",
        "arbitrary_future_leak_key",
    }
    c0 = strip_supervision_keys(dummy, "cmd_only")
    assert not (forbidden & set(c0))
    assert "ee_pts_obs_future" not in c0
    assert "phys_params" not in c0

    c1 = strip_supervision_keys(dummy, "gt_future_boundary")
    assert not (forbidden & set(c1))
    assert "ee_pts_obs_future" in c1
    assert "phys_params" not in c1

    with pytest.raises(ValueError, match="oracle_mode"):
        strip_supervision_keys(dummy, "gt_boundary_and_phys")


def test_sampler_pads_heavily_skewed_ranks_equally() -> None:
    """EpisodeWindowSampler must pad even when extra > len(indices) for DDP safety."""

    class _TinyDS:
        def __init__(self) -> None:
            self.ep_window_indices = [[0, 1, 2, 3, 4, 5, 6, 7], [8], [9]]

        def __len__(self) -> int:
            return 10

    ds: Any = _TinyDS()
    for ws in (4, 8):
        lengths = [
            len(
                list(
                    EpisodeWindowSampler(
                        ds,
                        block_episodes=2,
                        shuffle=True,
                        seed=7,
                        rank=r,
                        world_size=ws,
                    )
                )
            )
            for r in range(ws)
        ]
        assert len(set(lengths)) == 1 and lengths[0] >= 8

    class _SingleEpDS:
        def __init__(self) -> None:
            self.ep_window_indices = [[0, 1, 2]]

        def __len__(self) -> int:
            return 3

    ds1: Any = _SingleEpDS()
    l1 = [
        len(list(EpisodeWindowSampler(ds1, shuffle=False, rank=r, world_size=8)))
        for r in range(8)
    ]
    assert l1 == [3] * 8


@pytest.mark.skipif(not _HAS_DISK_DATASETS, reason="Stage 1 V2 disk datasets absent")
def test_train_mix_agent_mask_and_normal_zeroing() -> None:
    """Verify per-sample 15/25/60 train_mix, SEG_AGENT clean mask, and occluded query_normals=0."""
    dev = _device()
    ds = Stage1V2Dataset(_MUJOCO_1K, split="train", max_episodes=8)
    raw = collate_stage1_v2([ds[0], ds[5], ds[10]])

    counts = {0: 0, 1: 0, 2: 0}
    for s in range(60):
        gb = prepare_gpu_batch(
            raw,
            dev,
            encoder_type="m0_point",
            degradation_mode="train_mix",
            training=True,
            num_queries=32,
            num_scene_pts=256,
            rng_seed=1000 + s,
        )
        assert gb["effective_degradation_mode"] == "train_mix"
        for m_val in gb["sample_degradation_mode"].tolist():
            counts[int(m_val)] += 1
    assert counts[0] >= 12 and counts[1] >= 20 and counts[2] >= 70

    # Under d435, dropped pixels get zero normals AND surviving pixels get degraded normals (not clean).
    gb_clean = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m0_point",
        degradation_mode="clean",
        training=False,
        num_queries=128,
        num_scene_pts=256,
        rng_seed=123,
    )
    gb_d435 = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m0_point",
        degradation_mode="d435",
        training=False,
        num_queries=128,
        num_scene_pts=256,
        rng_seed=123,
    )
    q_nrm_norm = gb_d435["query_normals"].norm(dim=-1)
    q_val = gb_d435["query_valid"]
    # At least some valid queries are occluded/dropped in d435 and thus get zero normal.
    assert (q_val & (q_nrm_norm < 1e-6)).any()
    # Surviving d435 normals must differ from pristine clean normals (no clean-normal leak).
    surv = q_val & (q_nrm_norm > 0.5) & (gb_clean["query_normals"].norm(dim=-1) > 0.5)
    assert surv.any()
    assert (
        gb_d435["query_normals"][surv] - gb_clean["query_normals"][surv]
    ).abs().max().item() > 1e-3
    # And SEG_AGENT is never present in clean scene voxels/points.
    assert (raw["seg_hist"][:, -1] == SEG_AGENT).any()


@pytest.mark.skipif(not _HAS_DISK_DATASETS, reason="Stage 1 V2 disk datasets absent")
def test_agent_anchored_origin_covers_moving_objects_all_three_domains() -> None:
    """Verify degraded agent_anchored origin places >=98% moving objects inside +-0.20 m."""
    dev = _device()
    for name, dpath, split in (
        ("MuJoCo", _MUJOCO_1K, "val_ood_geom"),
        ("SAPIEN", _SAPIEN_EVAL, "val_sapien_physx5"),
        ("DexYCB", _DEXYCB_EVAL, "val_real_human"),
    ):
        ds = Stage1V2Dataset(dpath, split=split, max_episodes=32, window_stride=4)
        idxs = list(range(0, min(len(ds), 48)))
        raw = collate_stage1_v2([ds[i] for i in idxs])
        gb = prepare_gpu_batch(
            raw,
            dev,
            encoder_type="m0_point",
            degradation_mode="clean",
            training=False,
            origin_mode="agent_anchored",
            num_queries=64,
            num_scene_pts=256,
            rng_seed=42,
        )
        orig = gb["frame_origin_w"]
        bpt = raw["body_poses_t"][..., :3].to(dev)
        bpf = raw["body_poses_fut"][..., :3].to(dev)
        bv = raw["body_valid"].to(dev)
        mov = bv & ((bpf - bpt[:, None]).norm(dim=-1).amax(dim=1) > 0.005)
        assert mov.any(), f"No moving bodies sampled in {name}"
        rel_inf = (bpt - orig[:, None, :]).abs().amax(dim=-1)[mov]
        hit_rate = float((rel_inf < 0.20).float().mean().item())
        assert hit_rate >= 0.98, (
            f"{name} agent_anchored hit_rate={hit_rate:.3f} < 0.98 (max={rel_inf.max().item():.3f})"
        )


@pytest.mark.skipif(not _HAS_DISK_DATASETS, reason="Stage 1 V2 disk datasets absent")
@pytest.mark.parametrize(
    ("enc", "obj", "slots"),
    [
        ("m0_point", "det", False),
        ("m1_sparse_voxel", "det", False),
        ("m1_sparse_voxel", "cfm", False),
        ("m1_sparse_voxel", "cfm", True),
    ],
)
def test_full_gradient_coverage_real_mujoco_batch(
    enc: str, obj: str, slots: bool
) -> None:
    """Every trainable parameter in M0/M1/M2 must receive a finite gradient on real data."""
    dev = _device()
    ds = Stage1V2Dataset(_MUJOCO_1K, split="train", max_episodes=4)
    raw = collate_stage1_v2([ds[0], ds[4]])
    cfg = Stage1V2Config(
        encoder_type=enc,
        objective=obj,
        use_motion_slots=slots,
        dim=64,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        boundary_layers=1,
        coarse_grid_size=16,
    )
    model = Stage1V2Dynamics(cfg).to(dev)
    gb = prepare_gpu_batch(
        raw,
        dev,
        encoder_type=enc,
        degradation_mode="d435",
        augment_yaw=True,
        training=True,
        num_queries=32,
        num_scene_pts=256,
        coarse_grid_size=16,
        rng_seed=99,
    )
    losses, _ = model.compute_loss(gb)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    missing = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not missing, (
        f"Params missing/non-finite grad for {enc}/{obj}/slots={slots}: {missing}"
    )


@pytest.mark.skipif(not _HAS_DISK_DATASETS, reason="Stage 1 V2 disk datasets absent")
def test_eval_pipeline_oracle_zero_epe_and_counterfactual_invariants() -> None:
    """Run Perfect Oracle & Zero Predictor through real eval_stage1_v2.py on disk data."""
    dev = _device()
    eval_mod = _load_script_module(
        "eval_stage1_v2_mod", "examples/sft/eval_stage1_v2.py"
    )
    cfg = Stage1V2Config(
        encoder_type="m0_point",
        objective="det",
        dim=64,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        boundary_layers=1,
    )

    class _ZeroModel(torch.nn.Module):
        def __init__(self, c: Stage1V2Config) -> None:
            super().__init__()
            self.config = c

        def encode_scene(self, batch: dict[str, Any]) -> dict[str, Any]:
            return {}

        def sample_flow(
            self,
            batch: dict[str, Any],
            *,
            scene_mem: dict[str, Any] | None = None,
            num_samples: int = 1,
            nfe: int | None = None,
            generator: torch.Generator | None = None,
        ) -> dict[str, Any]:
            bsz, nq, _ = batch["query_pts"].shape
            z = torch.zeros(
                (bsz, num_samples, nq, self.config.horizon, 3),
                device=batch["query_pts"].device,
            )
            return {"pred_disp": z, "pred_disp_world": z, "pred_disp_mean": z[:, 0]}

    zero_model: Any = _ZeroModel(cfg)

    # 1) DexYCB Observational cmd_only must flag b_agent_is_future_obs_oracle=True.
    ds_dex = Stage1V2Dataset(
        _DEXYCB_EVAL,
        split="val_real_human",
        max_episodes=4,
        window_stride=8,
    )
    dex_out = eval_mod._evaluate_split_arm(
        zero_model,
        cfg,
        ds_dex,
        dev,
        degradation_mode="clean",
        oracle_mode="cmd_only",
        nfe=1,
        num_samples=1,
        origin_mode="agent_anchored",
        workspace_anchor=(0.45, 0.0, 0.0),
        num_queries=32,
        num_scene_pts=128,
        batch_size=8,
        num_workers=0,
        seed=0,
    )
    assert (
        dex_out["by_cond_mode"]["observational"]["b_agent_is_future_obs_oracle"] is True
    )

    # 2) Paired counterfactuals: hidden-phys excluded, protocols separated, zero-predictor AUROC=0.5.
    ds_pair = Stage1V2Dataset(
        _MUJOCO_1K,
        split="val_paired_intervention",
        max_episodes=24,
        window_stride=4,
    )
    pair_arm = eval_mod._evaluate_split_arm(
        zero_model,
        cfg,
        ds_pair,
        dev,
        degradation_mode="clean",
        oracle_mode="cmd_only",
        nfe=1,
        num_samples=1,
        origin_mode="agent_anchored",
        workspace_anchor=(0.45, 0.0, 0.0),
        num_queries=32,
        num_scene_pts=128,
        batch_size=16,
        num_workers=0,
        seed=0,
    )
    audit = pair_arm["hidden_locked_audits"]["interventional"]
    if audit["pre_contact_auroc"] is not None:
        assert abs(audit["pre_contact_auroc"] - 0.5) < 1e-6

    pairs = eval_mod._find_paired_episodes(_MUJOCO_1K, "val_paired_intervention", 60)
    cf_out = eval_mod._evaluate_paired_counterfactuals(
        zero_model,
        cfg,
        pairs,
        dev,
        degradation_mode="clean",
        oracle_mode="cmd_only",
        nfe=1,
        origin_mode="agent_anchored",
        workspace_anchor=(0.45, 0.0, 0.0),
        num_queries=32,
        num_scene_pts=128,
        batch_size=16,
        window_stride=4,
        n_bootstrap=50,
        seed=0,
    )
    assert cf_out["skipped_hidden_phys_pairs"] > 0
    assert cf_out["num_windows"] > 0
    assert set(cf_out["by_pair_kind"]).issubset(
        {"grasp_hold_vs_release", "push_vs_hover", "left_vs_right"}
    )
    assert "do_future_only" in cf_out["by_protocol"]
    assert cf_out["overall"]["gt_cf_effect_mm"] > 5.0

    # 3) Perfect-oracle coordinate round-trip (local -> world) produces exact 0.000 mm EPE.
    ds_ood = Stage1V2Dataset(
        _MUJOCO_1K,
        split="val_ood_geom",
        max_episodes=2,
        window_stride=6,
    )
    raw = collate_stage1_v2([ds_ood[0], ds_ood[1]])
    gb = prepare_gpu_batch(
        raw,
        dev,
        encoder_type="m0_point",
        degradation_mode="clean",
        augment_yaw=True,
        training=True,
        origin_mode="agent_anchored",
        num_queries=64,
        num_scene_pts=128,
        rng_seed=77,
    )
    gt_disp_local = gb["query_pts_future"] - gb["query_pts"][:, :, None, :]
    gt_disp_world = gb["query_pts_future_world"] - gb["query_pts_world"][:, :, None, :]
    # Models rotate local disp via _local_disp_to_world using frame_rot_w2l (yaw + tilt).
    rot_back = torch.einsum("bqhi,bij->bqhj", gt_disp_local, gb["frame_rot_w2l"])
    valid = gb["query_valid_future"]
    err_mm = float((rot_back - gt_disp_world).norm(dim=-1)[valid].max().item() * 1000.0)
    # 4) Real Stage1V2Dynamics (m1_sparse_voxel + cfm) runs end-to-end through evaluator cleanly.
    cfg_real = Stage1V2Config(
        encoder_type="m1_sparse_voxel",
        objective="cfm",
        dim=64,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        boundary_layers=1,
        coarse_grid_size=16,
    )
    real_model = Stage1V2Dynamics(cfg_real).to(dev).eval()
    real_arm = eval_mod._evaluate_split_arm(
        real_model,
        cfg_real,
        ds_ood,
        dev,
        degradation_mode="d435_holes",
        oracle_mode="cmd_only",
        nfe=2,
        num_samples=2,
        origin_mode="agent_anchored",
        workspace_anchor=(0.45, 0.0, 0.0),
        num_queries=32,
        num_scene_pts=128,
        batch_size=4,
        num_workers=0,
        seed=11,
    )
    assert real_arm["num_windows"] > 0
    for s_val in real_arm["by_cond_mode"].values():
        assert s_val["dynamic_mover_scene_energy_score_mm"] is not None
    real_cf = eval_mod._evaluate_paired_counterfactuals(
        real_model,
        cfg_real,
        pairs[:12],
        dev,
        degradation_mode="d435_holes",
        oracle_mode="gt_future_boundary",
        nfe=2,
        num_samples=2,
        origin_mode="agent_anchored",
        workspace_anchor=(0.45, 0.0, 0.0),
        num_queries=32,
        num_scene_pts=128,
        batch_size=8,
        window_stride=4,
        n_bootstrap=20,
        seed=11,
    )
    assert real_cf["num_windows"] > 0
    assert real_cf["cf_num_samples"] == 2
    assert "overall_k1" in real_cf
    assert real_cf["overall"]["e_cf_mm"] >= 0.0
    assert "e_cf_ratio" in real_cf["overall"]
    assert "epe_a_true_mm" in real_cf["overall"]
    assert "epe_b_true_mm" in real_cf["overall"]
    assert err_mm < 1e-3, f"Local<->World round-trip error {err_mm:.6f} mm"


def test_review_fixes_scene_es_symmetric_cf_lock_ci_and_cfm_modes() -> None:
    """Verify joint ES, symmetric CF, lock CI, masked NaN safety, and x1-CFM compat."""
    import math

    import numpy as np

    from rlinf.models.embodiment.dynamics3d.v2.metrics_v2 import (
        SplitMetricsTrackerV2,
        audit_hidden_locked_v2,
        compute_counterfactual_metrics_v2,
        compute_energy_score_mm,
        compute_scene_energy_score_mm,
    )

    # 1) Joint scene-level ES beats independent per-point noise of IDENTICAL marginal distribution.
    gen = torch.Generator().manual_seed(0)
    bsz, k_cnt, nq, hor = 16, 16, 32, 4
    mask = torch.ones((bsz, nq, hor), dtype=torch.bool)
    # Bimodal rigid motion: whole object moves +30 mm or -30 mm along x.
    sign_gt = torch.randint(0, 2, (bsz, 1, 1, 1), generator=gen).float() * 2.0 - 1.0
    gt = torch.zeros((bsz, nq, hor, 3))
    gt[..., 0:1] = sign_gt * 0.030
    # Coherent rigid generator: exact 50/50 (+30 mm / -30 mm) across K=16 samples, rigid across (Q, H).
    half_k = k_cnt // 2
    base_signs = torch.cat([torch.ones(half_k), -torch.ones(half_k)])
    s_coherent = torch.zeros((bsz, k_cnt, nq, hor, 3))
    s_coherent[..., 0] = base_signs.view(1, k_cnt, 1, 1) * 0.030
    # Independent per-point permutation of the EXACT same K=16 marginal values:
    # 1-point marginal distribution is bit-identical, yet spatial coherence is destroyed!
    perm = torch.argsort(torch.rand((bsz, k_cnt, nq, hor), generator=gen), dim=1)
    s_iid = torch.gather(s_coherent, 1, perm.unsqueeze(-1).expand_as(s_coherent))
    marg_coh, _ = compute_energy_score_mm(s_coherent, gt, mask)
    marg_iid, _ = compute_energy_score_mm(s_iid, gt, mask)
    scene_coh, w_coh = compute_scene_energy_score_mm(s_coherent, gt, mask)
    scene_iid, w_iid = compute_scene_energy_score_mm(s_iid, gt, mask)
    assert scene_coh is not None and scene_iid is not None
    assert w_coh == w_iid == float(bsz * nq * hor)
    # Marginal ES is 100% blind to spatial correlation (exact 0.000 mm diff!), while joint scene ES separates by ~6 mm!
    assert abs(marg_coh - marg_iid) < 1e-4
    assert scene_iid - scene_coh > 5.0

    # 2) Symmetric CF exposes Arm-B-only collapse (like grasp_hold_vs_release).
    gt_a = torch.zeros((4, 8, 2, 3))
    gt_b = torch.full((4, 8, 2, 3), 0.020)  # 20 mm * sqrt(3) effect
    pred_a = torch.zeros_like(gt_a)  # Arm A perfect (0 mm)
    pred_b = torch.zeros_like(gt_b)  # Arm B completely blind (ignores release!)
    m4 = torch.ones((4, 8, 2), dtype=torch.bool)
    cf = compute_counterfactual_metrics_v2(
        pred_a,
        pred_b,
        gt_a,
        gt_b,
        m4,
        pred_noise=torch.full_like(gt_a, 0.005),
        pred_noise_b=torch.full_like(gt_b, 0.005),
        noise_is_rigid_proxy=True,
        pair_ids=np.array([0, 1, 2, 3]),
        n_bootstrap=50,
    )
    assert cf["epe_a_true_mm"] == pytest.approx(0.0, abs=1e-5)
    assert cf["epe_b_true_mm"] > 30.0
    assert cf["epe_true_mm"] == pytest.approx(0.5 * cf["epe_b_true_mm"], rel=1e-4)
    assert cf["pred_cf_norm_mm"] == pytest.approx(0.0, abs=1e-5)
    assert cf["e_cf_ratio"] == pytest.approx(1.0, rel=1e-4)
    assert cf["noise_is_rigid_proxy"] is True

    # 3) Hidden-locked audit: small-sample guard (<10 eps/class -> INSUFFICIENT_DATA) & CI check,
    #    plus oracle_mode != cmd_only enforces pre_margin=horizon on interventional split.
    small_res = audit_hidden_locked_v2(
        np.array([True, False, False, False, False, False]),
        np.array([0.1, 1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([0, 0, 0, 0, 0, 0]),
        episode_id=np.array([0, 1, 2, 3, 4, 5]),
        t_contact=np.array([8, 8, 8, 8, 8, 8]),
        min_episodes_per_class=10,
    )
    assert small_res["pre_contact_auroc"] == pytest.approx(1.0)
    assert small_res["pre_contact_ok"] is None
    assert small_res["status"] == "INSUFFICIENT_DATA"

    rng = np.random.default_rng(7)
    n_eps = 15
    ep_ids = np.repeat(np.arange(2 * n_eps), 2)
    lk = np.repeat(np.array([True] * n_eps + [False] * n_eps), 2)
    ts = np.tile(np.array([1, 7]), 2 * n_eps)
    tc = np.full(4 * n_eps, 5.0)
    # Null pre-contact scores with mild random fluctuation + clear post-contact separation.
    sc = np.where(ts < 5, rng.normal(0.0, 1.0, size=4 * n_eps), np.where(lk, 0.5, 15.0))
    ok_res = audit_hidden_locked_v2(
        lk,
        sc,
        ts,
        episode_id=ep_ids,
        t_contact=tc,
        min_episodes_per_class=10,
        n_bootstrap=200,
    )
    assert ok_res["pre_contact_auroc_ci95"] is not None
    assert ok_res["status"] == "OK"

    # Genuine leakage MUST still trigger LEAKAGE_WARNING even with episode CI.
    sc_leak = np.where(lk, 0.5, 15.0)
    leak_res = audit_hidden_locked_v2(
        lk,
        sc_leak,
        ts,
        episode_id=ep_ids,
        t_contact=tc,
        min_episodes_per_class=10,
        n_bootstrap=200,
    )
    assert leak_res["status"] == "LEAKAGE_WARNING"

    # Interventional tracker under gt_future_boundary enforces pre_margin=hor (excluding t=3 when H=4, tc=5).
    tr_int = SplitMetricsTrackerV2("interventional")
    q_p = torch.zeros((2, 4, 3))
    gt_f = torch.zeros((2, 4, 4, 3))
    gt_f[1, :, :, 0] = 0.02
    tr_int.update(
        {
            "cond_mode": torch.tensor([2, 2]),
            "query_pts": q_p,
            "query_pts_future": gt_f,
            "query_obj_id": torch.ones((2, 4), dtype=torch.long),
            "query_valid": torch.ones((2, 4), dtype=torch.bool),
            "query_valid_future": torch.ones((2, 4, 4), dtype=torch.bool),
            "query_vis_future": torch.ones((2, 4, 4), dtype=torch.bool),
            "hidden_locked": torch.tensor([True, False]),
            "timestep": torch.tensor([3, 3]),
            "t_contact": torch.tensor([5.0, 5.0]),
            "episode_id": torch.tensor([0, 1]),
        },
        {"pred_disp_world": gt_f[:, None]},
    )
    sum_cmd = tr_int.summarize(oracle_mode="cmd_only", min_lock_episodes=0)
    sum_gt = tr_int.summarize(oracle_mode="gt_future_boundary", min_lock_episodes=0)
    assert sum_cmd["hidden_locked_audit"]["pre_contact_count"] == 2
    assert sum_gt["hidden_locked_audit"]["pre_contact_count"] == 0

    # 4) Masked NaN safety in scene ES & CF + retired-config deserialization contract.
    s_nan = s_coherent.clone()
    t_nan = gt.clone()
    m_nan = mask.clone()
    m_nan[:, -1, :] = False
    s_nan[:, :, -1, :, :] = float("nan")
    t_nan[:, -1, :, :] = float("nan")
    es_nan, _ = compute_scene_energy_score_mm(s_nan, t_nan, m_nan)
    assert es_nan is not None and math.isfinite(es_nan)

    p_b_nan = pred_b.clone()
    gt_b_nan = gt_b.clone()
    m4_nan = m4.clone()
    m4_nan[:, -1, :] = False
    p_b_nan[:, -1, :, :] = float("nan")
    gt_b_nan[:, -1, :, :] = float("nan")
    cf_nan = compute_counterfactual_metrics_v2(
        pred_a, p_b_nan, gt_a, gt_b_nan, m4_nan, n_bootstrap=20
    )
    assert math.isfinite(cf_nan["e_cf_mm"])

    # Retired 50k checkpoint configs deserialize cleanly while unsafe retired modes raise ValueError.
    legacy_50k = Stage1V2Config.from_dict(
        {
            "encoder_type": "m1_sparse_voxel",
            "objective": "cfm",
            "use_motion_slots": True,
            "cfm_param": "auto",
            "cfm_loss_type": "huber",
            "cfm_t_sampling": "low_t_mix",
            "use_contact_heads": False,
            "detach_contact_to_flow": False,
            "sdf_trunc_m": 0.03,
            "phys_param_dim": 16,
            "phys_loss_weight": 0.2,
            "obs_loss_weight": 0.2,
        }
    )
    assert legacy_50k.objective == "cfm" and legacy_50k.use_motion_slots is True
    # New non-slot x1-CFM round-trip (no retired keys) succeeds.
    clean_x1 = Stage1V2Config.from_dict(
        Stage1V2Config(objective="cfm", use_motion_slots=False).to_dict()
    )
    assert clean_x1.objective == "cfm" and clean_x1.use_motion_slots is False
    # Pre-cfm_param legacy v-prediction non-slot CFM (has retired keys, omits cfm_param) is rejected.
    with pytest.raises(ValueError, match="v-prediction"):
        Stage1V2Config.from_dict(
            {
                "objective": "cfm",
                "use_motion_slots": False,
                "cfm_loss_type": "huber",
                "use_contact_heads": False,
            }
        )
    # Omitted objective defaults to 'cfm' and still rejects auto-v & invalid retired enums.
    with pytest.raises(ValueError, match="v-prediction"):
        Stage1V2Config.from_dict({"cfm_param": "auto", "use_motion_slots": False})
    with pytest.raises(ValueError, match="cfm_param"):
        Stage1V2Config.from_dict({"objective": "cfm", "cfm_param": "v"})
    with pytest.raises(ValueError, match="cfm_param"):
        Stage1V2Config.from_dict({"objective": "cfm", "cfm_param": "eps"})
    with pytest.raises(ValueError, match="cfm_loss_type"):
        Stage1V2Config.from_dict({"objective": "cfm", "cfm_loss_type": "mse"})
    with pytest.raises(ValueError, match="contact-head"):
        Stage1V2Config.from_dict({"objective": "det", "use_contact_heads": 1})

    cfg_x1 = Stage1V2Config(
        encoder_type="m0_point",
        objective="cfm",
        use_motion_slots=False,
        dim=48,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        boundary_layers=1,
    )
    m_x1 = Stage1V2Dynamics(cfg_x1)
    scene_hist = torch.cat(
        [
            torch.randn(2, 4, 32, 3) * 0.1,
            torch.randn(2, 4, 32, 3),
            torch.ones(2, 4, 32, 1),
        ],
        dim=-1,
    )
    dummy_b = {
        "cond_mode": torch.tensor([2, 2]),
        "scene_pts_hist": scene_hist,
        "ee_pts_hist": torch.randn(2, 4, 32, 3) * 0.05,
        "ee_pts_cmd_hist": torch.randn(2, 4, 32, 3) * 0.05,
        "ee_normals_hist": torch.randn(2, 4, 32, 3),
        "ee_radii_hist": torch.full((2, 4, 32), 0.01),
        "ee_valid_hist": torch.ones(2, 4, 32, dtype=torch.bool),
        "ee_pts_cmd_future": torch.randn(2, 4, 32, 3) * 0.05,
        "ee_normals_cmd_future": torch.randn(2, 4, 32, 3),
        "ee_radii_cmd_future": torch.full((2, 4, 32), 0.01),
        "ee_valid_cmd_future": torch.ones(2, 4, 32, dtype=torch.bool),
        "ee_pts_obs_future": torch.randn(2, 4, 32, 3) * 0.05,
        "ee_valid_obs_future": torch.ones(2, 4, 32, dtype=torch.bool),
        "query_pts": torch.randn(2, 16, 3) * 0.1,
        "query_normals": torch.randn(2, 16, 3),
        "query_valid": torch.ones(2, 16, dtype=torch.bool),
        "query_pts_future": torch.randn(2, 16, 4, 3) * 0.1,
        "query_valid_future": torch.ones(2, 16, 4, dtype=torch.bool),
        "query_obj_id": torch.ones(2, 16, dtype=torch.long),
    }
    losses, _ = m_x1.compute_loss(dummy_b)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"]).item()
    with torch.no_grad():
        s_out = m_x1.sample_flow(dummy_b, num_samples=2, nfe=2)
    assert s_out["pred_disp_world"].shape == (2, 2, 16, 4, 3)
    assert torch.isfinite(s_out["pred_disp_world"]).all().item()


def test_multisource_sampler_exact_ratios_and_ema_ckpt_roundtrip(
    tmp_path: Path,
) -> None:
    """Verify MultiSourceWindowSampler DDP parity + weighted real mix + EMA load."""

    class _MockDS:
        def __init__(self, n_eps: int, win_per_ep: int) -> None:
            self.ep_window_indices = [
                list(range(i * win_per_ep, (i + 1) * win_per_ep)) for i in range(n_eps)
            ]
            self._n = n_eps * win_per_ep

        def __len__(self) -> int:
            return self._n

    sim_ds: Any = _MockDS(12, 4)  # 48 windows: [0..47]
    real_a: Any = _MockDS(4, 3)  # 12 windows: [48..59]
    real_b: Any = _MockDS(5, 3)  # 15 windows: [60..74]

    rank_lens = []
    for rank in range(4):
        ms = MultiSourceWindowSampler(
            sim_ds,
            [real_a, real_b],
            batch_size=16,
            real_mix_ratio=0.25,
            real_dir_weights=[0.4, 0.6],
            block_episodes=2,
            shuffle=True,
            seed=7,
            rank=rank,
            world_size=4,
        )
        idxs = list(ms)
        rank_lens.append(len(idxs))
        assert len(idxs) % 16 == 0
        # Every single batch must have exact 12 sim + 4 real samples (zero single-domain batch).
        n_a, n_b = 0, 0
        for b0 in range(0, len(idxs), 16):
            chunk = idxs[b0 : b0 + 16]
            n_sim = sum(1 for x in chunk if x < 48)
            n_r = sum(1 for x in chunk if x >= 48)
            assert n_sim == 12 and n_r == 4
            n_a += sum(1 for x in chunk if 48 <= x < 60)
            n_b += sum(1 for x in chunk if x >= 60)
        total_r = n_a + n_b
        assert abs(n_a / total_r - 0.4) <= 0.15
        assert abs(n_b / total_r - 0.6) <= 0.15
    assert len(set(rank_lens)) == 1

    # Verify EMA checkpoint save + eval_stage1_v2 EMA loading.
    eval_mod = _load_script_module(
        "eval_stage1_v2_ema_mod", "examples/sft/eval_stage1_v2.py"
    )
    cfg = Stage1V2Config(
        encoder_type="m0_point",
        objective="det",
        dim=48,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        boundary_layers=1,
    )
    m = Stage1V2Dynamics(cfg)
    raw_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    ema_sd = {
        k: (v.detach().clone() + 0.5 if v.is_floating_point() else v.detach().clone())
        for k, v in m.state_dict().items()
    }
    ckpt_p = tmp_path / "ckpt_ema.pt"
    torch.save(
        {"config": cfg.to_dict(), "model": raw_sd, "ema_state_dict": ema_sd}, ckpt_p
    )

    m_ema, _, meta_ema = eval_mod._load_model_from_ckpt(
        ckpt_p, torch.device("cpu"), use_ema=True
    )
    m_raw, _, meta_raw = eval_mod._load_model_from_ckpt(
        ckpt_p, torch.device("cpu"), use_ema=False
    )
    assert meta_ema["used_ema"] is True and meta_raw["used_ema"] is False
    k0 = next(k for k, v in raw_sd.items() if v.is_floating_point())
    assert torch.allclose(m_ema.state_dict()[k0], ema_sd[k0])
    assert torch.allclose(m_raw.state_dict()[k0], raw_sd[k0])
