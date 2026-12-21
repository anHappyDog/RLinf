# Copyright 2025 The RLinf Authors.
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

import json
import logging
import sys
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

_SFT_DIR = Path(__file__).resolve().parent
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

from validate_sft_contract import validate_resolved_cfg  # noqa: E402

from rlinf.config import validate_cfg  # noqa: E402
from rlinf.runners.sft_runner import SFTRunner  # noqa: E402
from rlinf.scheduler import Cluster  # noqa: E402
from rlinf.utils.placement import HybridComponentPlacement  # noqa: E402
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker  # noqa: E402

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1", config_path="config", config_name="maniskill_ppo_openvlaoft"
)
def main(cfg) -> None:
    contract_report = validate_resolved_cfg(cfg)
    logging.info("\n%s", contract_report.format_summary())
    cfg = validate_cfg(cfg)
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    # Create actor worker group
    actor_placement = component_placement.get_strategy("actor")

    if cfg.actor.training_backend == "fsdp" or cfg.actor.training_backend == "fsdp2":
        actor_group = FSDPVlaSftWorker.create_group(cfg).launch(
            cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
        )

    else:
        raise ValueError(f"{cfg.actor.training_backend} backend is not supported yet")

    runner = SFTRunner(
        cfg=cfg,
        actor=actor_group,
    )

    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
