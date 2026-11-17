#!/usr/bin/env bash
# Run a command in the pinned environment WITHOUT Docker (for example on a GPU server where the
# job already runs inside a container). It mirrors scripts/dk.sh: the repository must be reachable
# at /workspace (a symlink is enough), data and weights at third_party/task-vector-estimation/{data,weights},
# and ENV_PREFIX must point to a Python environment built from docker/pip-freeze.txt.
#
# Usage:  ENV_PREFIX=/path/to/env scripts/local_env.sh <command...>
set -euo pipefail
: "${ENV_PREFIX:?set ENV_PREFIX to the Python environment (built from docker/pip-freeze.txt)}"
TVE=/workspace/third_party/task-vector-estimation
export PATH="${ENV_PREFIX}/bin:${PATH}"
G="git -c safe.directory=* -C /workspace"
GIT_COMMIT="$($G rev-parse --short=12 HEAD)"
if [[ -n "$($G status --porcelain --untracked-files=no)" ]]; then
  GIT_COMMIT="${GIT_COMMIT}-dirty"
fi
export GIT_COMMIT
export WANDB_MODE=offline
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${HF_HUB_OFFLINE}"
export PYTHONPATH=/workspace/src
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "${TVE}"
exec "$@"
