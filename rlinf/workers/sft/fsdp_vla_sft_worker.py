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
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.config import SupportedModel
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.data.datasets.openpi_official.action_space import EE_REPRESENTATIONS
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_data_transform_contract(source_dir, target_dir, saved_assets) -> dict:
    """Bind a physical-time transform stage to unchanged prepared sample lists."""
    from rlinf.data.datasets.openpi_official.time_grid import (
        PHYSICAL_TIME_GRID,
        physical_qtarget_recipe,
    )

    source, target = Path(source_dir), Path(target_dir)
    old_contract = json.loads((source / "contract.json").read_text())
    new_contract = json.loads((target / "contract.json").read_text())
    old_norm = json.loads((source / "normalization.json").read_text())
    new_norm = json.loads((target / "normalization.json").read_text())
    if saved_assets["normalization"] != old_norm:
        raise ValueError(
            "Transform-stage source statistics do not match the checkpoint"
        )
    source_hash = _file_sha256(source / "contract.json")
    if new_norm["source_contract_sha256"] != source_hash:
        raise ValueError(
            "Physical-time preparation is not bound to the source contract"
        )
    manifests = {}
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        expected = old_contract["files"][name]
        if new_contract["files"][name] != expected or any(
            _file_sha256(root / name) != expected for root in (source, target)
        ):
            raise ValueError(f"Transform-stage sample list changed: {name}")
        manifests[name] = expected
    for root, contract in ((source, old_contract), (target, new_contract)):
        if (
            _file_sha256(root / "normalization.json")
            != contract["files"]["normalization.json"]
        ):
            raise ValueError("Transform-stage normalization differs from its contract")
    for key in (
        "action_horizon",
        "action_dim",
        "sampling_unit",
        "model_adapter",
        "approved_manifest_sha256",
    ):
        if old_norm[key] != new_norm[key]:
            raise ValueError(f"Transform-stage representation changed: {key}")
    if (
        old_norm["action_horizon"] != 16
        or old_norm["action_dim"] != 8
        or old_norm["model_adapter"] != {"action_representation": "joint_delta"}
    ):
        raise ValueError(
            "Transform-stage continuation requires joint_delta action8/H16"
        )
    if (
        new_norm["target_recipe"] != physical_qtarget_recipe(old_norm["target_recipe"])
        or new_norm.get("time_grid") != PHYSICAL_TIME_GRID
    ):
        raise ValueError(
            "Transform-stage continuation requires the approved 16Hz physical grid"
        )
    if old_norm["schemas"].keys() != new_norm["schemas"].keys():
        raise ValueError("Transform-stage sources differ from the checkpoint")
    for schema, old in old_norm["schemas"].items():
        new = new_norm["schemas"][schema]
        for key in ("weight", "robot_identity"):
            if old[key] != new[key]:
                raise ValueError(
                    f"Transform-stage source identity or weight changed: {schema}/{key}"
                )
        for key in ("state", "action"):
            if old[key]["transform"] != new[key]["transform"] or any(
                len(new[key][statistic]) != 8
                for statistic in ("mean", "std", "q01", "q99")
            ):
                raise ValueError(
                    f"Transform-stage canonical units changed: {schema}/{key}"
                )
    return {
        "source_prepared_dir": str(source),
        "prepared_dir": str(target),
        "source_contract_sha256": source_hash,
        "manifest_sha256": manifests,
        "old_normalization_sha256": old_contract["files"]["normalization.json"],
        "new_normalization_sha256": new_contract["files"]["normalization.json"],
        "old_target_recipe": old_norm["target_recipe"],
        "new_target_recipe": new_norm["target_recipe"],
        "old_time_grid": old_norm.get("time_grid"),
        "new_time_grid": new_norm["time_grid"],
        "weights": {
            schema: value["weight"] for schema, value in old_norm["schemas"].items()
        },
        "bitwise_resume": False,
        "restore_policy": "checkpoint model, Adam, scheduler and rank RNG; unchanged delivered sample prefix",
    }


def data_transform_sampler_state(reader, expected, saved_fingerprint, micro_batch_size):
    """Rebind only the fingerprint after validating the delivered prefix."""
    if reader["_steps_since_snapshot"] != 0 or reader["_iterator_finished"]:
        raise ValueError(
            "Transform-stage resume requires a complete active reader snapshot"
        )
    delivered = reader["_snapshot"]["_main_snapshot"]["_sampler_iter_state"]
    state = dict(delivered["sampler_state"])
    if state["manifest_fingerprint"] != saved_fingerprint:
        raise ValueError(
            "Transform-stage sampler does not match the checkpoint contract"
        )
    for key, value in expected.items():
        if (
            key not in {"epoch", "position", "manifest_fingerprint"}
            and state.get(key) != value
        ):
            raise ValueError(f"Transform-stage sampler identity changed: {key}")
    position = delivered["samples_yielded"]
    budget = expected["global_samples"] // expected["world_size"]
    if position != state["position"] or not 0 <= position <= budget:
        raise ValueError(
            "Transform-stage resume requires a valid delivered sample prefix"
        )
    state["manifest_fingerprint"] = expected["manifest_fingerprint"]
    return state


class _ProfiledDataIterator:
    def __init__(self, iterator):
        self.iterator = iterator

    def __next__(self):
        with torch.profiler.record_function("sft/data_wait"):
            return next(self.iterator)


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        if (
            cfg.actor.get("physical_micro_batch_size") is not None
            and cfg.data.get("type") != "official_mixture"
        ):
            raise ValueError(
                "Physical microbatch partitioning requires the official mixture loader"
            )
        super().__init__(cfg)
        if cfg.actor.get("physical_micro_batch_size") is not None:
            self.micro_batch_size = int(self.data_loader.batch_size)
            self.gradient_accumulation = (
                self.global_batch_size // self.micro_batch_size // self._world_size
            )
            self.log_info(
                f"Logical microbatch={cfg.actor.micro_batch_size}; "
                f"physical microbatch={self.micro_batch_size}, "
                f"physical accumulation={self.gradient_accumulation}, "
                f"global batch={self.global_batch_size}"
            )
        self._mixture_exposure = {"schemas": {}, "groups": {}}
        self._world_size_migrations = []
        self._data_transform_migrations = []
        self._short_profiler = None
        self._short_profile_steps = 0
        self._ae_lowrank_last_projected_step = -1
        self.vlm_ce_loader = None
        self.vlm_ce_iter = None
        self._vlm_ce_epoch = 0
        if self.data_loader is not None:
            self._init_vlm_ce_dataloader()

    def _dataset_loss_components(self):
        if self.cfg.data.official.get("recipe") == "canonical_qtarget":
            dataset = self.data_loader.dataset
            adapter = dataset.model_adapter
            if dataset.assets.get("loss_contract", {}).get("name") == "official_full32":
                return (
                    ("", slice(None)),
                    ("/physical8", slice(0, 8)),
                    ("/padding24", slice(8, 32)),
                    ("/joint7", slice(0, 7)),
                    ("/gripper1", slice(7, 8)),
                )
            if adapter.get("action_representation") in EE_REPRESENTATIONS:
                return (
                    ("", slice(None)),
                    ("/position3", slice(0, 3)),
                    ("/rotation6", slice(3, 9)),
                    ("/gripper1", slice(9, 10)),
                )
        if self.cfg.data.official.get("recipe") in (
            "realized_trajectory",
            "canonical_qtarget",
        ):
            return (
                ("", slice(None)),
                ("/joint7", slice(0, 7)),
                ("/gripper1", slice(7, 8)),
            )
        return (("", slice(None)),)

    def _loss_statistics_options(self):
        return {
            "return_loss_statistics": True,
            "loss_statistic_slices": tuple(
                part for _, part in self._dataset_loss_components()
            ),
        }

    def _accumulate_dataset_loss(self, totals, batch, statistics, schemas):
        """Accumulate per-sample means and valid sample counts without host transfers."""
        membership = torch.tensor(
            [
                [source == schema for source in batch["sample_schema"]]
                for schema in schemas
            ],
            device=statistics.device,
            dtype=statistics.dtype,
        )
        totals.add_(torch.einsum("sb,bck->sck", membership, statistics))

    def _reduce_dataset_loss(self, totals, schemas):
        """Pool numerators and denominators across ranks before division."""
        torch.distributed.all_reduce(totals)
        values = totals.cpu().tolist()
        metrics = {}
        for schema, components in zip(schemas, values, strict=True):
            for (component, _), (numerator, denominator, elements) in zip(
                self._dataset_loss_components(), components, strict=True
            ):
                if denominator:
                    tag = f"loss_by_dataset/{schema}{component}"
                    metrics[tag] = numerator / denominator
                    metrics[f"{tag}/samples"] = denominator
                    metrics[f"{tag}/mask_elements"] = elements
        return metrics

    def _check_ae_lowrank_optimizer_compat(self) -> None:
        from rlinf.hybrid_engines.fsdp.optim import FP32MasterAdamW

        optimizer = getattr(self, "optimizer", None)
        if isinstance(optimizer, FP32MasterAdamW):
            raise NotImplementedError(
                "ae_lowrank_every > 0 is incompatible with FP32MasterAdamW "
                "(use_fp32_master_params=true) because apply_ae_lowrank mutates "
                "model parameters directly without syncing fp32_master_param. "
                "Set actor.optim.use_fp32_master_params=false (with fp32 params)."
            )

    def _log_ae_lowrank_metrics(
        self, step: int, ae_metrics: dict[str, float], *, prefix: str = ""
    ) -> None:
        if self._rank != 0 or not ae_metrics:
            return
        parts = [
            f"{prefix}[AE LowRank step={step}]",
            f"wall={ae_metrics['ae_proj/wall_s']:.3f}s",
            f"layers={int(ae_metrics['ae_proj/layers'])}",
        ]
        for key, label in (
            ("ae_proj/rel_drift_base_l0_9", "rel_drift_base_l0_9"),
            ("ae_proj/rel_drift_base_l10_17", "rel_drift_base_l10_17"),
            ("ae_proj/rel_drift_init_l10_17", "rel_drift_init_l10_17"),
        ):
            if key in ae_metrics:
                parts.append(f"{label}={ae_metrics[key]:.6f}")
        self.log_info(" ".join(parts))

    def _maybe_snapshot_ae_lowrank_init(self) -> None:
        base_model = getattr(self.model, "module", self.model)
        ae_cfg = getattr(base_model, "ae_lowrank_cfg", None)
        if (
            ae_cfg is not None
            and ae_cfg.ae_lowrank_every > 0
            and hasattr(base_model, "has_ae_lowrank_init")
            and not base_model.has_ae_lowrank_init()
        ):
            self._check_ae_lowrank_optimizer_compat()
            base_model.snapshot_ae_lowrank_init(self.device, root_fsdp=self.model)
            if self._rank == 0:
                self.log_info(
                    f"[AE LowRank] Snapshotted W_init (rank={ae_cfg.ae_lowrank_rank}, "
                    f"shrink={ae_cfg.ae_prox_shrink}, every={ae_cfg.ae_lowrank_every}, "
                    f"start_layer={ae_cfg.ae_lowrank_start_layer}, "
                    f"base={ae_cfg.ae_lowrank_base_ckpt})"
                )

    def _maybe_apply_ae_lowrank(
        self, metrics: dict[str, Any] | None = None, *, force: bool = False
    ) -> dict[str, float]:
        base_model = getattr(self.model, "module", self.model)
        ae_cfg = getattr(base_model, "ae_lowrank_cfg", None)
        if ae_cfg is None or ae_cfg.ae_lowrank_every <= 0:
            return {}
        self._check_ae_lowrank_optimizer_compat()
        last_projected = getattr(self, "_ae_lowrank_last_projected_step", -1)
        should_apply = False
        if force:
            should_apply = (
                self.optimizer_steps > 0 and last_projected != self.optimizer_steps
            )
        elif (
            self.optimizer_steps > 0
            and self.optimizer_steps % ae_cfg.ae_lowrank_every == 0
        ):
            should_apply = True
        if not should_apply:
            return {}
        if force and self._rank == 0:
            self.log_warning(
                f"[AE LowRank] Checkpoint save at optimizer_steps={self.optimizer_steps} "
                f"is off-manifold (last_projected={last_projected}, "
                f"ae_lowrank_every={ae_cfg.ae_lowrank_every}); projecting before save."
            )
        ae_metrics = base_model.apply_ae_lowrank(
            self.device, step=self.optimizer_steps, root_fsdp=self.model
        )
        self._ae_lowrank_last_projected_step = self.optimizer_steps
        if ae_metrics:
            if metrics is not None:
                metrics.update(ae_metrics)
            self._log_ae_lowrank_metrics(
                self.optimizer_steps,
                ae_metrics,
                prefix="(pre-save) " if force else "",
            )
        return ae_metrics

    def run_training(self):
        self._maybe_snapshot_ae_lowrank_init()
        official = self.cfg.data.get("type") == "official_mixture"
        if not official:
            metrics = self._run_training()
            self._maybe_apply_ae_lowrank(metrics)
            return metrics
        schemas = self.data_loader.dataset.schemas
        self._dataset_loss_totals = torch.zeros(
            (len(schemas), len(self._dataset_loss_components()), 3),
            device=self.device,
            dtype=torch.float64,
        )
        try:
            metrics = self._run_training()
            metrics.update(
                self._reduce_dataset_loss(self._dataset_loss_totals, schemas)
            )
            self._maybe_apply_ae_lowrank(metrics)
            return metrics
        finally:
            del self._dataset_loss_totals

    def _run_training(self):
        profile_dir = self.cfg.runner.get("short_profile_dir")
        if not profile_dir or self._rank != 0 or self._short_profile_steps >= 3:
            return super().run_training()
        if self._short_profiler is None:
            output = Path(profile_dir)
            output.mkdir(parents=True, exist_ok=True)
            self._short_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=2, repeat=1),
                on_trace_ready=lambda profiler: profiler.export_chrome_trace(
                    str(output / "rank0.trace.json")
                ),
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
            )
            self._short_profiler.start()
        iterator = _ProfiledDataIterator(self.data_iter)
        self.data_iter = iterator
        try:
            with torch.profiler.record_function("sft/update"):
                metrics = super().run_training()
        finally:
            if self.data_iter is iterator:
                self.data_iter = iterator.iterator
        self._short_profiler.step()
        self._short_profile_steps += 1
        if self._short_profile_steps == 3:
            self._short_profiler.stop()
        return metrics

    def init_worker(self):
        # SFT forwards draw augmentation, noise and time from the global RNGs;
        # seed them per rank so runs follow actor.seed.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.GR00T_N1D7:
            from rlinf.data.datasets.gr00t import build_gr00t_sft_dataloader

            return build_gr00t_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        if model_type == SupportedModel.OPENPI_OFFICIAL or (
            model_type == SupportedModel.OPENPI
            and self.cfg.data.get("type") == "official_mixture"
        ):
            from rlinf.data.datasets.openpi_official import (
                build_official_mixture_sft_dataloader,
            )

            return build_official_mixture_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                build_openpi_sft_dataloader,
            )

            return build_openpi_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.LINGBOTVLA:
            from rlinf.models.embodiment.lingbotvla.sft_builder import (
                build_lingbot_sft_dataloader,
            )

            return build_lingbot_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.DREAMZERO:
            from rlinf.data.datasets.dreamzero import (
                build_dreamzero_sft_dataloader,
            )

            return build_dreamzero_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.COSMOS3:
            from rlinf.data.datasets.cosmos3 import (
                build_cosmos3_sft_dataloader,
            )

            return build_cosmos3_sft_dataloader(self.cfg, data_paths, eval_dataset)
        elif model_type == SupportedModel.EVO1:
            from rlinf.models.embodiment.evo1.sft_builder import (
                build_evo1_sft_dataloader,
            )

            return build_evo1_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.FASTWAM:
            from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

            return build_fastwam_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def get_eval_model_output(self, batch: dict[str, Any]):
        # now the eval is not supported for embodied sft
        raise NotImplementedError("eval is not supported for embodied sft right now.")

    @torch.no_grad()
    def run_eval(self):
        """Evaluate mixture flow loss with repeatable RNG and restored training state."""
        official = self.cfg.data.get("type") == "official_mixture"
        if self.cfg.data.get("type") not in ("mixture", "official_mixture"):
            return super().run_eval()

        with self.worker_timer():
            rng_state = get_rng_state()
            was_training = self.model.training
            self.model.eval()
            totals = torch.zeros(2, device=self.device, dtype=torch.float64)
            target_aux_totals = None
            if official:
                schemas = self.eval_data_loader.dataset.schemas
                dataset_totals = torch.zeros(
                    (len(schemas), len(self._dataset_loss_components()), 3),
                    device=self.device,
                    dtype=torch.float64,
                )
            try:
                forward_set_epoch(self.eval_data_loader, 0)
                seed_everything(self.cfg.actor.seed + self._rank)
                if official:
                    model_type = OmegaConf.select(
                        self.cfg, "actor.model.model_type", default=None
                    )
                    is_official_openpi_policy = (
                        getattr(model_type, "value", model_type)
                        == SupportedModel.OPENPI_OFFICIAL.value
                    )
                for batch in self.eval_data_loader:
                    with self.amp_context:
                        if official:
                            options = (
                                self._loss_statistics_options()
                                if is_official_openpi_policy
                                else {
                                    "train": False,
                                    **self._loss_statistics_options(),
                                }
                            )
                        else:
                            options = {"train": False}
                        output = self.model(
                            forward_type=ForwardType.SFT, data=batch, **options
                        )
                        loss = (
                            output
                            if isinstance(output, torch.Tensor)
                            else output["loss"]
                        )
                    if official:
                        self._accumulate_dataset_loss(
                            dataset_totals, batch, output["loss_statistics"], schemas
                        )
                        if "target_aux_statistics" in output:
                            stats = output["target_aux_statistics"].detach().double()
                            if target_aux_totals is None:
                                target_aux_totals = torch.zeros_like(stats)
                            target_aux_totals += stats
                            loss = output["action_loss"]
                    eval_model_type = OmegaConf.select(
                        self.cfg, "actor.model.model_type", default=None
                    )
                    count = (
                        batch["inputs"]["action"].shape[0]
                        if getattr(eval_model_type, "value", eval_model_type)
                        == SupportedModel.GR00T_N1D7.value
                        else batch["actions"].shape[0]
                    )
                    totals[0] += loss.detach().double() * count
                    totals[1] += count
            finally:
                set_rng_state(rng_state)
                self.model.train(was_training)
            torch.distributed.all_reduce(totals)
            metric = "augmented_flow_loss" if official else "loss"
            metrics = {metric: (totals[0] / totals[1]).item()}
            if official:
                metrics.update(self._reduce_dataset_loss(dataset_totals, schemas))
            if target_aux_totals is not None:
                torch.distributed.all_reduce(target_aux_totals)
                error_sum, valid_count, count = target_aux_totals.tolist()
                metrics["target_aux_valid_fraction"] = valid_count / count
                if valid_count:
                    metrics["target_aux_mae_m"] = error_sum / valid_count
            return metrics

    def _init_vlm_ce_dataloader(self) -> None:
        vlm_ce_weight = float(
            OmegaConf.select(self.cfg, "actor.model.openpi.vlm_ce_weight", default=0.0)
            or 0.0
        )
        if vlm_ce_weight <= 0.0:
            return
        data_path = OmegaConf.select(
            self.cfg, "actor.model.openpi.vlm_ce_data_path", default=None
        )
        if not data_path:
            raise ValueError(
                "actor.model.openpi.vlm_ce_weight > 0 requires "
                "actor.model.openpi.vlm_ce_data_path to be set."
            )
        from rlinf.data.datasets.openpi_official.vqa_cotrain import (
            build_vlm_ce_dataloader,
        )

        raw_bs = OmegaConf.select(
            self.cfg, "actor.model.openpi.vlm_ce_batch_size", default=2
        )
        raw_len = OmegaConf.select(
            self.cfg, "actor.model.openpi.vlm_ce_max_token_len", default=128
        )
        raw_workers = OmegaConf.select(
            self.cfg, "actor.model.openpi.vlm_ce_num_workers", default=2
        )
        batch_size = 2 if raw_bs is None else int(raw_bs)
        max_token_len = 128 if raw_len is None else int(raw_len)
        num_workers = 2 if raw_workers is None else int(raw_workers)
        self.vlm_ce_loader = build_vlm_ce_dataloader(
            data_path,
            batch_size=batch_size,
            max_token_len=max_token_len,
            world_size=self._world_size,
            rank=self._rank,
            seed=int(self.cfg.actor.seed),
            num_workers=num_workers,
        )
        if self._rank == 0:
            self.log_info(
                f"[VLM CE Co-train] Enabled weight={vlm_ce_weight}, "
                f"batch_size={batch_size}, max_token_len={max_token_len}, "
                f"samples={len(self.vlm_ce_loader.dataset)}, path={data_path}"
            )

    def _next_vlm_ce_batch(self) -> dict[str, Any]:
        assert self.vlm_ce_loader is not None
        if self.vlm_ce_iter is None:
            self.vlm_ce_iter = iter(self.vlm_ce_loader)
        try:
            return next(self.vlm_ce_iter)
        except StopIteration:
            self._vlm_ce_epoch += 1
            forward_set_epoch(self.vlm_ce_loader, self._vlm_ce_epoch)
            self.vlm_ce_iter = iter(self.vlm_ce_loader)
            return next(self.vlm_ce_iter)

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        vlm_ce_batch = (
            self._next_vlm_ce_batch() if self.vlm_ce_loader is not None else None
        )
        with self.amp_context:
            options = (
                self._loss_statistics_options()
                if self.cfg.data.get("type") == "official_mixture"
                else {}
            )
            if vlm_ce_batch is not None:
                options["vlm_ce_data"] = vlm_ce_batch
            output = self.model(forward_type=ForwardType.SFT, data=batch, **options)
        if "return_loss_statistics" in options:
            self._accumulate_dataset_loss(
                self._dataset_loss_totals,
                batch,
                output["loss_statistics"],
                self.data_loader.dataset.schemas,
            )

        if isinstance(output, torch.Tensor):
            loss = output
        else:
            loss = output["loss"]

        step_metrics: dict[str, Any] = {"loss": loss.detach()}
        if isinstance(batch, dict) and "sample_schema" in batch:
            for schema, group in zip(
                batch["sample_schema"], batch["sample_group"], strict=True
            ):
                counts = self._mixture_exposure["schemas"]
                counts[schema] = counts.get(schema, 0) + 1
                groups = self._mixture_exposure["groups"].setdefault(schema, {})
                groups[group] = groups.get(group, 0) + 1
            for schema in self.data_loader.dataset.schemas:
                step_metrics[f"samples/{schema}"] = batch["sample_schema"].count(schema)
        if isinstance(output, dict):
            for key, value in output.items():
                if key == "loss":
                    continue
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        step_metrics[key] = value.detach()
                elif isinstance(value, (float, int)):
                    step_metrics[key] = value
        return loss, step_metrics

    def after_micro_batches(self) -> dict[str, Any]:
        """Run the periodic CAR anchor forward/backward once per scheduled step."""
        base_model = getattr(self.model, "module", self.model)
        car_cfg = getattr(base_model, "car_drop_cfg", None)
        if (
            car_cfg is None
            or not car_cfg.car_enabled
            or (self.optimizer_steps % car_cfg.car_every != 0)
        ):
            return {}
        with self.amp_context:
            car_loss, car_metrics = self.model(
                forward_type=ForwardType.SFT,
                car_only=True,
                car_step=self.optimizer_steps,
            )
        self.grad_scaler.scale(car_loss).backward()
        return car_metrics

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        self._maybe_apply_ae_lowrank(force=True)
        super().save_checkpoint(save_path, step)

        if self.cfg.data.get("type") == "official_mixture":
            exposures = [None] * self._world_size
            torch.distributed.all_gather_object(exposures, self._mixture_exposure)
            if self._rank == 0:
                root = Path(save_path)
                (root / "official_data_contract.json").write_text(
                    json.dumps(
                        {
                            "manifest_fingerprint": self.data_loader.dataset.manifest_fingerprint
                        },
                        indent=2,
                    )
                    + "\n"
                )
                (root / "official_exposure.json").write_text(
                    json.dumps(exposures, indent=2) + "\n"
                )
                if self._world_size_migrations:
                    (root / "world_size_migrations.json").write_text(
                        json.dumps(self._world_size_migrations, indent=2) + "\n"
                    )
                if self._data_transform_migrations:
                    (root / "data_transform_migrations.json").write_text(
                        json.dumps(self._data_transform_migrations, indent=2) + "\n"
                    )
                is_gr00t_n1d7 = (
                    SupportedModel(self.cfg.actor.model.model_type)
                    == SupportedModel.GR00T_N1D7
                )
                if is_gr00t_n1d7:
                    from rlinf.data.datasets.gr00t import build_gr00t_sft_contract
                    from rlinf.data.datasets.openpi_official.qtarget import (
                        save_qtarget_assets,
                    )

                    base_model = getattr(self.model, "module", self.model)
                    base_model.config.save_pretrained(root)
                    base_model._modality_transform.save_pretrained(root / "processor")
                    dataset = self.data_loader.dataset
                    image_crop_mode = getattr(dataset, "image_crop_mode", "default")
                    image_target_size = int(getattr(dataset, "image_target_size", 256))
                    disable_processor_aug = bool(
                        getattr(dataset, "disable_processor_aug", True)
                    )
                    save_qtarget_assets(
                        dataset.root,
                        root / "upstream_assets",
                        image_crop_mode=image_crop_mode,
                    )
                    norm = dataset.assets["normalization"]
                    target_hz = (
                        dataset.time_grid["target_hz"]
                        if dataset.time_grid is not None
                        else norm["target_recipe"].get("target_hz", "source_native")
                    )
                    gr00t_contract = build_gr00t_sft_contract(
                        action_dim=dataset.action_width,
                        action_horizon=dataset.action_horizon,
                        action_representation=dataset.model_adapter.get(
                            "action_representation", "absolute"
                        ),
                        target_hz=target_hz,
                        image_crop_mode=image_crop_mode,
                        image_target_size=image_target_size,
                        disable_processor_aug=disable_processor_aug,
                        backbone_model_name=str(
                            getattr(base_model.config, "model_name", "")
                        )
                        or None,
                    )
                    (root / "upstream_assets" / "gr00t_sft_contract.json").write_text(
                        json.dumps(gr00t_contract, indent=2) + "\n"
                    )
                else:
                    model_path = Path(self.cfg.actor.model.model_path)
                    search_roots = (
                        (
                            model_path.parent,
                            model_path.parent.parent,
                            model_path.parent.parent.parent,
                        )
                        if model_path.is_file()
                        else (model_path,)
                    )
                    source_assets = next(
                        (
                            base / directory
                            for base in search_roots
                            for directory in (
                                "assets",
                                "upstream_assets",
                                "actor/upstream_assets",
                            )
                            if (base / directory).is_dir()
                        ),
                        None,
                    )
                    if source_assets is not None:
                        shutil.copytree(
                            source_assets,
                            root / "upstream_assets",
                            dirs_exist_ok=True,
                        )
                    else:
                        (root / "upstream_assets").mkdir(parents=True, exist_ok=True)
                    if self.cfg.data.official.get("recipe") == "canonical_qtarget":
                        from rlinf.data.datasets.openpi_official.qtarget import (
                            save_qtarget_assets,
                        )

                        save_qtarget_assets(
                            self.data_loader.dataset.root,
                            root / "upstream_assets",
                            image_crop_mode=getattr(
                                self.data_loader.dataset, "image_crop_mode", "default"
                            ),
                        )
                    if self.cfg.data.official.get("recipe") == "realized_trajectory":
                        from rlinf.models.embodiment.openpi_official.trajectory import (
                            save_trajectory_assets,
                        )

                        save_trajectory_assets(
                            self.data_loader.dataset.root, root / "upstream_assets"
                        )

        if self.cfg.data.get("type") == "mixture":
            exposures = [None] * self._world_size
            torch.distributed.all_gather_object(exposures, self._mixture_exposure)
            if self._rank == 0:
                root = self.data_loader.dataset.root
                assets = Path(save_path) / "mixture_assets"
                assets.mkdir(exist_ok=True)
                for name in ("normalization.json", "summary.json", "contract.json"):
                    source = root / name
                    if source.exists():
                        shutil.copy2(source, assets / name)
                (assets / "exposure.json").write_text(
                    json.dumps(exposures, indent=2) + "\n"
                )

        if isinstance(self.data_loader, StatefulDataLoader):
            state = self.data_loader.state_dict()

            all_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_states, state)

            if self._rank == 0:
                torch.save(all_states, os.path.join(save_path, "data.pt"))

            torch.distributed.barrier()

            rng_state = get_rng_state()
            all_rng_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_rng_states, rng_state)
            if self._rank == 0:
                torch.save(all_rng_states, os.path.join(save_path, "rng.pt"))

            torch.distributed.barrier()

    def _migrate_official_data(self, load_path: str, exposures: list[dict]) -> dict:
        from rlinf.data.datasets.openpi.mixture import MixtureSampler
        from rlinf.data.datasets.openpi.realized_trajectory import (
            RealizedTrajectorySampler,
        )

        sampler = self.data_loader.sampler
        if not isinstance(sampler, (MixtureSampler, RealizedTrajectorySampler)):
            raise ValueError(
                "World-size migration requires a weighted or realized trajectory sampler"
            )
        all_states = torch.load(Path(load_path) / "data.pt", weights_only=False)
        if len(all_states) != len(exposures):
            raise ValueError("Checkpoint reader and exposure rank counts differ")
        states = []
        for reader in all_states:
            snapshot = reader["_snapshot"]["_main_snapshot"]
            state = dict(snapshot["_sampler_iter_state"]["sampler_state"])
            # Snapshot sampler cursors exclude prefetched, not-yet-yielded batches.
            state["position"] += reader["_steps_since_snapshot"] * self.micro_batch_size
            if reader["_iterator_finished"]:
                raise ValueError(
                    "World-size migration requires an active epoch checkpoint"
                )
            states.append(state)
        migration = sampler.migrate_world_size(states)
        consumed = migration["global_samples_consumed_in_epoch"]
        if consumed % self.global_batch_size:
            raise ValueError(
                "World-size migration must start at a completed global batch"
            )
        combined = {"schemas": {}, "groups": {}}
        for exposure in exposures:
            for schema, count in exposure["schemas"].items():
                combined["schemas"][schema] = combined["schemas"].get(schema, 0) + count
            for schema, groups in exposure["groups"].items():
                target = combined["groups"].setdefault(schema, {})
                for group, count in groups.items():
                    target[group] = target.get(group, 0) + count
        total_exposure = sum(combined["schemas"].values())
        expected_exposure = (
            migration["epoch"] * migration["global_samples_per_epoch"] + consumed
        )
        if total_exposure != expected_exposure:
            raise ValueError(
                "Checkpoint exposure does not match the consumed sampler prefix"
            )
        # Historical totals have one owner so subsequent all-gathers count them once.
        self._mixture_exposure = (
            combined if self._rank == 0 else {"schemas": {}, "groups": {}}
        )
        migration.update(
            {
                "checkpoint": str(Path(load_path)),
                "historical_exposure_samples": total_exposure,
                "historical_exposure_owner_rank": 0,
                "rng_policy": "restore saved RNG for surviving ranks; seed added ranks",
                "checkpoint_world_size": len(exposures),
                "actor_seed": int(self.cfg.actor.seed),
                "bitwise_resume": False,
            }
        )
        self._world_size_migrations.append(migration)
        return migration

    def load_checkpoint(self, load_path: str) -> None:
        migration = None
        transform_receipt = None
        transform_states = None
        transform_requested = self.cfg.runner.get("resume_data_transform_change", False)
        transform_history = Path(load_path) / "data_transform_migrations.json"
        self._data_transform_migrations = (
            json.loads(transform_history.read_text())
            if transform_history.exists()
            else []
        )
        if transform_requested and (
            self.cfg.data.get("type") != "official_mixture"
            or self.cfg.data.official.get("recipe") != "canonical_qtarget"
            or self.cfg.runner.get("resume_world_size_migration", False)
            or not isinstance(self.data_loader, StatefulDataLoader)
        ):
            raise ValueError(
                "Data-transform continuation requires a same-world canonical-qtarget stateful loader"
            )
        migration_path = Path(load_path) / "world_size_migrations.json"
        self._world_size_migrations = (
            json.loads(migration_path.read_text()) if migration_path.exists() else []
        )
        migrate = self.cfg.get("runner", {}).get("resume_world_size_migration", False)
        if migrate and (
            self.cfg.data.get("type") != "official_mixture"
            or self.cfg.data.official.get("recipe")
            not in ("canonical_qtarget", "realized_trajectory")
        ):
            raise ValueError(
                "World-size migration requires official canonical targets or realized trajectories"
            )
        if self.cfg.data.get("type") == "official_mixture":
            root = Path(load_path)
            if self.cfg.data.official.get("recipe") == "realized_trajectory":
                from rlinf.models.embodiment.openpi_official.trajectory import (
                    trajectory_assets,
                )

                saved_assets = json.loads(
                    (root / "upstream_assets" / "realized_trajectory.json").read_text()
                )
                if saved_assets != trajectory_assets(self.data_loader.dataset.root):
                    raise ValueError(
                        "Checkpoint trajectory recipe or normalization differs from this dataset"
                    )
            contract = json.loads((root / "official_data_contract.json").read_text())
            contract_changed = (
                contract["manifest_fingerprint"]
                != self.data_loader.dataset.manifest_fingerprint
            )
            if contract_changed and not transform_requested:
                raise ValueError(
                    "Official mixture checkpoint data contract differs from this dataset"
                )
            exposures = json.loads((root / "official_exposure.json").read_text())
            if transform_requested:
                if (
                    len(exposures) != self._world_size
                    or self.cfg.actor.model.action_dim != 32
                    or self.cfg.actor.model.num_action_chunks != 16
                ):
                    raise ValueError(
                        "Data-transform continuation requires the checkpoint world size and action32/H16 model"
                    )
                if (
                    Path(
                        self.cfg.actor.model.openpi_official.qtarget_manifest_dir
                    ).resolve()
                    != self.data_loader.dataset.root.resolve()
                ):
                    raise ValueError(
                        "Model and loader must use the same transformed statistics"
                    )
                if not (root / "rng.pt").is_file():
                    raise ValueError(
                        "Data-transform continuation requires the checkpoint rank RNG states"
                    )
                if contract_changed:
                    result = [None]
                    if self._rank == 0:
                        try:
                            saved_assets = json.loads(
                                (
                                    root / "upstream_assets" / "canonical_qtarget.json"
                                ).read_text()
                            )
                            result[0] = {
                                "receipt": validate_data_transform_contract(
                                    self.cfg.runner.resume_data_transform_source_dir,
                                    self.data_loader.dataset.root,
                                    saved_assets,
                                )
                            }
                        except Exception as error:
                            result[0] = {"error": repr(error)}
                    torch.distributed.broadcast_object_list(result, src=0)
                    if "error" in result[0]:
                        raise ValueError(
                            f"Data-transform contract rejected: {result[0]['error']}"
                        )
                    transform_receipt = {
                        **result[0]["receipt"],
                        "checkpoint": str(root),
                        "old_manifest_fingerprint": contract["manifest_fingerprint"],
                        "new_manifest_fingerprint": self.data_loader.dataset.manifest_fingerprint,
                        "actor_seed": int(self.cfg.actor.seed),
                        "world_size": self._world_size,
                        "global_batch_size": self.global_batch_size,
                    }
                transform_states = torch.load(root / "data.pt", weights_only=False)
                if len(transform_states) != self._world_size:
                    raise ValueError(
                        "Data-transform reader rank count differs from the checkpoint"
                    )
                expected = self.data_loader.sampler.state_dict()
                adapted = [
                    data_transform_sampler_state(
                        reader,
                        {**expected, "rank": rank},
                        contract["manifest_fingerprint"],
                        self.micro_batch_size,
                    )
                    for rank, reader in enumerate(transform_states)
                ]
                if len({(item["epoch"], item["position"]) for item in adapted}) != 1:
                    raise ValueError(
                        "Data-transform checkpoint readers do not share one delivered prefix"
                    )
                transform_states = adapted
                if transform_receipt is not None:
                    transform_receipt.update(
                        sampler_epoch=adapted[0]["epoch"],
                        rank_sample_position=adapted[0]["position"],
                        target_micro_batch_size=self.micro_batch_size,
                        first_epoch_tail_samples_per_rank=(
                            expected["global_samples"] // self._world_size
                            - adapted[0]["position"]
                        )
                        % self.micro_batch_size,
                    )
                    self._data_transform_migrations.append(transform_receipt)
            if len(exposures) != self._world_size:
                if not migrate:
                    raise ValueError(
                        "Official mixture exact resume requires the original world size"
                    )
                migration = self._migrate_official_data(load_path, exposures)
            else:
                self._mixture_exposure = exposures[self._rank]
        assets = Path(load_path) / "mixture_assets"
        if self.cfg.data.get("type") == "mixture" and getattr(
            self.data_loader.dataset, "requires_contract", False
        ):
            if not (assets / "contract.json").exists():
                raise ValueError(
                    "Adapted mixture resume requires checkpoint assets; use weights-only warm start for older checkpoints"
                )
            exposures = json.loads((assets / "exposure.json").read_text())
            if len(exposures) != self._world_size:
                raise ValueError(
                    "Mixture exact resume requires the original checkpoint world size"
                )
        if (
            self.cfg.data.get("type") == "mixture"
            and (assets / "contract.json").exists()
        ):
            expected = (self.data_loader.dataset.root / "contract.json").read_bytes()
            if (assets / "contract.json").read_bytes() != expected:
                raise ValueError(
                    "Checkpoint mixture contract differs; use a weights-only warm start for new data"
                )
        super().load_checkpoint(load_path)
        if (assets / "exposure.json").exists():
            self._mixture_exposure = json.loads((assets / "exposure.json").read_text())[
                self._rank
            ]

        if migration is not None:
            self.data_iter = None
            seed_everything(self.cfg.actor.seed + self._rank)
            self.data_iter = iter(self.data_loader)
            if self._rank < migration["checkpoint_world_size"]:
                rng_states = torch.load(Path(load_path) / "rng.pt", weights_only=False)
                set_rng_state(rng_states[self._rank])
            self._data_epoch = self.data_loader.sampler.epoch
            self._data_iter_offset = (
                migration["new_rank_position"] // self.micro_batch_size
            )
            self.log_info(
                f"World-size checkpoint migration: {json.dumps(migration, sort_keys=True)}"
            )
            torch.distributed.barrier()
            return

        if isinstance(self.data_loader, StatefulDataLoader):
            all_states = torch.load(
                os.path.join(load_path, "data.pt"), weights_only=False
            )
            state = all_states[self._rank]
            self.data_iter = None
            rebatch = self.cfg.runner.get("resume_rebatch", False)
            if transform_requested:
                sampler_state = transform_states[self._rank]
                self.data_loader.sampler.load_state_dict(sampler_state)
                self._data_iter_offset = (
                    sampler_state["position"] // self.micro_batch_size
                )
                if self._rank == 0:
                    receipt_dir = (
                        Path(self.cfg.runner.logger.log_path)
                        / self.cfg.runner.logger.experiment_name
                    )
                    receipt_dir.mkdir(parents=True, exist_ok=True)
                    (receipt_dir / "data_transform_migrations.json").write_text(
                        json.dumps(self._data_transform_migrations, indent=2) + "\n"
                    )
                self.log_info(
                    "Data-transform stage restores Adam/scheduler/RNG and the delivered sampler prefix; bitwise_resume=False"
                )
            elif rebatch:
                if (
                    self.cfg.data.get("type") != "official_mixture"
                    or self.cfg.data.official.get("recipe")
                    not in ("realized_trajectory", "canonical_qtarget")
                    or state["_steps_since_snapshot"] != 0
                    or state["_iterator_finished"]
                ):
                    raise ValueError(
                        "Rebatch requires a complete active official-mixture reader snapshot"
                    )
                delivered = state["_snapshot"]["_main_snapshot"]["_sampler_iter_state"]
                sampler_state = delivered["sampler_state"]
                position = delivered["samples_yielded"]
                if (
                    position != sampler_state["position"]
                    or position % self.micro_batch_size
                ):
                    raise ValueError(
                        "Rebatch requires an aligned delivered sample prefix"
                    )
                self.data_loader.sampler.load_state_dict(sampler_state)
                self._data_iter_offset = position // self.micro_batch_size
                self.log_info(
                    f"Rebatch reader from delivered position {position} with micro batch {self.micro_batch_size}; checkpoint RNG retained; worker augmentation RNG was not saved; bitwise_resume=False"
                )
            else:
                self.data_loader.load_state_dict(state)
            self.data_iter = iter(self.data_loader)
            if self.cfg.data.get("type") in ("mixture", "official_mixture"):
                self._data_epoch = self.data_loader.sampler.epoch

            rng_path = os.path.join(load_path, "rng.pt")
            if os.path.exists(rng_path):
                all_rng_states = torch.load(rng_path, weights_only=False)
                set_rng_state(all_rng_states[self._rank])

            torch.distributed.barrier()

    def get_max_steps_per_epoch(self):
        if self.data_loader is None:
            return 0
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                get_official_openpi_sft_num_batches,
                is_official_openpi_sft_dataloader,
            )

            num_batches = (
                get_official_openpi_sft_num_batches(self.data_loader)
                if is_official_openpi_sft_dataloader(self.data_loader)
                else len(self.data_loader)
            )
        else:
            return super().get_max_steps_per_epoch()
        return max(1, num_batches // self.gradient_accumulation)
