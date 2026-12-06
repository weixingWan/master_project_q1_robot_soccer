#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$D/../../../.." && pwd)
cd "$D"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
S="$R/kicking-course-grader"
export PYTHONPATH="$S/shared/supermimic:$S/shared/q1-mujoco:$S/courses/pole-weaving:$S/3rdparty/SuperMimic/src:$R/linux-kicking-training/logs/kicking-training-audit-20261205-2216/python-libs"
exec "$R/.miniforge3/envs/env_q1/bin/python" "$@"
