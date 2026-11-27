#! /bin/bash

set -eo pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/train_vla_sft.py"

export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"

export PYTHONPATH=${REPO_PATH}:${LIBERO_REPO_PATH}:$PYTHONPATH

export DREAMZERO_PATH=${DREAMZERO_PATH:-"/path/to/DreamZero"}
export PYTHONPATH=${DREAMZERO_PATH}:$PYTHONPATH

CONFIG_NAME="${1:-maniskill_ppo_openvlaoft}"
if [ $# -gt 0 ]; then
    shift
fi

echo "Using Python at $(which python)"
LOG_DIR="${RLINF_LOG_DIR:-${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}}"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD=(python "${SRC_FILE}" --config-path "${EMBODIED_PATH}/config"
    --config-name "${CONFIG_NAME}" "$@")
for arg in "$@"; do
    if [[ "$arg" == runner.logger.log_path=* ]]; then
        break
    fi
done
if [[ "${arg:-}" != runner.logger.log_path=* ]]; then
    CMD+=("runner.logger.log_path=${LOG_DIR}")
fi
echo "${CMD[*]}"
"${CMD[@]}" 2>&1 | tee -a "${MEGA_LOG_FILE}"
