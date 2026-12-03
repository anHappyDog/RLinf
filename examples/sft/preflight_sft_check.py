#!/usr/bin/env python3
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

"""Thin CLI pre-flight gate delegating all checks to validate_sft_contract.py.

Zero duplicated validation logic, zero bypass flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf, open_dict

_SFT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SFT_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

from validate_sft_contract import (  # noqa: E402
    DEFAULT_CLI_SAMPLE_EPISODES,
    DEFAULT_FRAMES_PER_EPISODE,
    _is_missing_value,
    load_hydra_cfg,
    validate_sft_contract,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-flight Data-Config x Train-Config SFT contract gate (zero bypass flags)."
    )
    parser.add_argument("--config", type=Path, required=True, help="Hydra YAML path")
    parser.add_argument("--dataset", type=Path, required=True, help="Training dataset dir")
    parser.add_argument("--model-path", type=Path, required=True, help="Init checkpoint dir")
    parser.add_argument("--base-ckpt", type=Path, required=True, help="pi05_base dir/file")
    parser.add_argument(
        "--stage1-ckpt",
        type=Path,
        default=None,
        help="Optional Stage-1 ckpt for Stage-2 667/667 tensor & canonical_qtarget audit",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="key=value overrides matching launch CLI",
    )
    parser.add_argument(
        "--sample-episodes",
        type=int,
        default=DEFAULT_CLI_SAMPLE_EPISODES,
        help="Number of training episodes sampled for normalized batch outlier audit",
    )
    parser.add_argument(
        "--frames-per-episode",
        type=int,
        default=DEFAULT_FRAMES_PER_EPISODE,
        help="Number of frames sampled per episode",
    )
    args = parser.parse_args()

    cfg = load_hydra_cfg(args.config, args.override)
    with open_dict(cfg):
        if _is_missing_value(cfg, "data.train_data_paths"):
            OmegaConf.update(cfg, "data.train_data_paths", str(args.dataset))
        if _is_missing_value(cfg, "actor.model.model_path"):
            OmegaConf.update(cfg, "actor.model.model_path", str(args.model_path))

    report = validate_sft_contract(
        cfg,
        dataset_dir=args.dataset,
        model_path=args.model_path,
        base_ckpt=args.base_ckpt,
        stage1_ckpt=args.stage1_ckpt,
        config_label=args.config.name,
        sample_episodes=args.sample_episodes,
        frames_per_episode=args.frames_per_episode,
    )

    print(report.format_summary())
    if not report.ok:
        for err in report.errors:
            print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(1)
    print("PREFLIGHT_GATE_PASSED")


if __name__ == "__main__":
    main()
