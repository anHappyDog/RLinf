#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Launch evaluations/molmobot/fast_eval.py with the verified offline MolmoSpaces/OpenPI/FA2 runtime.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${RLINF_REPO:-}" ]; then
  REPO_DIR="${RLINF_REPO}"
elif [ -d "${SCRIPT_DIR}/../../rlinf" ]; then
  REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_DIR="/mnt/public/daibo/pickup/rlinf"
fi
BASE_DIR="/mnt/public/daibo"
RUNTIME="${BASE_DIR}/runtime/franka_sft_official_20261106"
NATIVE="${BASE_DIR}/results/franka_matched_contract_sft_20261107/nxb_eval_runtime"
SMOKE="${BASE_DIR}/results/pickup_standard_eval_smoke_20261123T172922"
PRIOR="${BASE_DIR}/results/pickup_reset_approach_loop_20261122"
FA2="${BASE_DIR}/experiments/pi05_action_space_20261115/fa2_candidate/packages"

PYTHON_BIN="${RUNTIME}/venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Expected runtime python at ${PYTHON_BIN}" >&2
  exit 1
fi

export PATH="${RUNTIME}/venv/bin:${PATH}"
export PYTHONPATH="${BASE_DIR}/pickup/data-generation/push-to-target:${BASE_DIR}/pickup/data-generation/fixed-scene:${BASE_DIR}/results/pickup864_wrist_geometry_20261124/wrist_alignment/runtime:${BASE_DIR}/pickup/data-generation/paired-native-sources/pickup_matched_native_pilot_20261123:${BASE_DIR}/pickup/data-generation/paired-native-sources/pickup_matched_native_scale_20261123/conversion/teacher:${BASE_DIR}/robot-data-pipeline/workflows/qtarget:${REPO_DIR}:${REPO_DIR}/dependency_overlay:${BASE_DIR}/pickup/data-generation/molmospaces:${PRIOR}/dual_reset/sim_overlay:${BASE_DIR}/results/molmobot_rlinf_e2e_20261115/overlay:${NATIVE}/overlay:${FA2}:${RUNTIME}/overlay:${RUNTIME}/sources/MolmoBot:${RUNTIME}/sources/openpi/src:${RUNTIME}/sources/openpi/packages/openpi-client/src:${RUNTIME}/sources/lerobot${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${RUNTIME}/driver_lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME="${RUNTIME}/openpi_cache"
export HF_HOME="${RUNTIME}/hf_cache"
export NLTK_DATA="${NATIVE}/nltk_data"
export MLSPACES_ASSETS_DIR="${SMOKE}/franka_assets"
export MLSPACES_DOWNLOAD_EXTRACT_ALL_SCENES_OBJECTS_GRASPS="False"
export MPLBACKEND="Agg"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export JAX_PLATFORMS="cpu"
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE="false"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RLINF_PLATFORM="${RLINF_PLATFORM:-nvidia}"

CACHE_ROOT="${FAST_EVAL_CACHE_DIR:-/tmp/fast_eval_cache_$(id -u)}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${CACHE_ROOT}/warp_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${CACHE_ROOT}/matplotlib_cache}"
mkdir -p "${WARP_CACHE_PATH}" "${MPLCONFIGDIR}"

unset CUDA_VISIBLE_DEVICES RLINF_EXT_MODULE RLINF_NODE_RANK || true

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/fast_eval.py" "$@"
