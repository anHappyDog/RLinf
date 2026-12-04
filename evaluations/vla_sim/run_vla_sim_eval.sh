#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Launch evaluations/vla_sim/eval.py with offline EGL / FA2 / vla_sim_datagen runtime.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${RLINF_REPO:-}" ]; then
  REPO_DIR="${RLINF_REPO}"
elif [ -d "${SCRIPT_DIR}/../../rlinf" ]; then
  REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

BASE_DIR="${VLA_SIM_BASE_DIR:-/mnt/public/daibo}"
RUNTIME="${VLA_SIM_RUNTIME:-${BASE_DIR}/runtime/franka_sft_official_20261106}"
FA2_DIR="${VLA_SIM_FA2_DIR:-${BASE_DIR}/experiments/pi05_action_space_20261115/fa2_candidate/packages}"
DATAGEN_REPO="${VLA_SIM_DATAGEN_REPO:-${BASE_DIR}/pickup/data-generation/datapipeline20261202}"

PYTHON_BIN="${VLA_SIM_PYTHON:-${RUNTIME}/venv/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Expected runtime python at ${PYTHON_BIN} (override via VLA_SIM_PYTHON)" >&2
  exit 1
fi

export PATH="${RUNTIME}/venv/bin:${PATH}"

EXTRA_PYPATH=""
for candidate in \
  "${REPO_DIR}" \
  "${DATAGEN_REPO}" \
  "${FA2_DIR}" \
  "${RUNTIME}/overlay" \
  "${RUNTIME}/sources/openpi/src" \
  "${RUNTIME}/sources/openpi/packages/openpi-client/src" \
  "${RUNTIME}/sources/lerobot"; do
  if [ -d "${candidate}" ]; then
    EXTRA_PYPATH="${EXTRA_PYPATH:+${EXTRA_PYPATH}:}${candidate}"
  fi
done
export PYTHONPATH="${EXTRA_PYPATH}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${RUNTIME}/driver_lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Asset environment defaults (override freely via env vars or CLI flags)
export VLA_SIM_FR3_MODEL_XML="${VLA_SIM_FR3_MODEL_XML:-${BASE_DIR}/results/pickup_standard_eval_smoke_20261123T172922/franka_assets/model.xml}"
export VLA_SIM_GRIPPER_LUT_NPZ="${VLA_SIM_GRIPPER_LUT_NPZ:-${BASE_DIR}/pickup/data-generation/fixed-scene/molmo_gripper_geometry.npz}"
export VLA_SIM_ASSETS_JSON="${VLA_SIM_ASSETS_JSON:-${BASE_DIR}/pickup/assets/d13_sim2real_v2/ASSETS_D13.json}"
export VLA_SIM_TEXTURES_DIR="${VLA_SIM_TEXTURES_DIR:-${BASE_DIR}/pickup/assets/d13_sim2real_v2/textures}"

# Isaac Sim 4.5 RTX renderer defaults (override freely via env vars or CLI flags)
export VLA_SIM_ISAAC_PYTHON="${VLA_SIM_ISAAC_PYTHON:-${BASE_DIR}/venv/behavior_openpi/bin/python}"
export VLA_SIM_ISAAC_CACHE_DIR="${VLA_SIM_ISAAC_CACHE_DIR:-${BASE_DIR}/pickup/cache_nxb}"
export VLA_SIM_ISAAC_WORKCELL_USD="${VLA_SIM_ISAAC_WORKCELL_USD:-${BASE_DIR}/results/pickup_isaac_appearance_20261125/appearance/real_workcell.usda}"
export VLA_SIM_ISAAC_ROBOT_USD_DIR="${VLA_SIM_ISAAC_ROBOT_USD_DIR:-${BASE_DIR}/pickup/data-generation/isaac-sim/assets/isaac45/Isaac/Robots}"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${RUNTIME}/openpi_cache}"
export HF_HOME="${HF_HOME:-${RUNTIME}/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM="false"
export MPLBACKEND="Agg"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export JAX_PLATFORMS="cpu"
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE="false"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RLINF_PLATFORM="${RLINF_PLATFORM:-nvidia}"

CACHE_ROOT="${VLA_SIM_EVAL_CACHE_DIR:-${VLA_SIM_ISAAC_CACHE_DIR:-/tmp/vla_sim_eval_cache_$(id -u)}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${CACHE_ROOT}/matplotlib_cache}"
mkdir -p "${MPLCONFIGDIR}"
if [ -n "${VLA_SIM_EVAL_CACHE_DIR:-}" ] || [ -n "${VLA_SIM_ISAAC_CACHE_DIR:-}" ]; then
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_ROOT}/torchinductor_cache}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton_cache}"
  export TMPDIR="${TMPDIR:-${CACHE_ROOT}/tmp}"
  mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TMPDIR}"
fi

# Eval uses physical GPU IDs in --gpus and pins per-worker CUDA_VISIBLE_DEVICES & EGL_DEVICE_ID.
unset CUDA_VISIBLE_DEVICES RLINF_EXT_MODULE RLINF_NODE_RANK || true

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/eval.py" "$@"
