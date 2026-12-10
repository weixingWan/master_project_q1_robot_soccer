#!/usr/bin/env bash
set -euo pipefail

# One-shot compliant pure-neural Q1 kicking v3 (3.0m SG-AWPO) runner for WSL2 + i7-8700 (6 physical cores).
# 1. Refreshes editable install so `course_evaluation` (MohismLab@2fe66a5) is importable in `env_q1`.
# 2. Runs 2-stage coarse-to-fine 3.0m SG-AWPO + 3.0m-only stabilizer sweep + 216-ep unseen validation.
# 3. Freezes `experiments/q1-kicking-sg-awpo-v3/best.pt` and runs official 40-episode evaluation twice
#    using root `student_policy:load` to verify exact SHA-256 reproducibility.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

WORKERS="${1:-6}"
OUT_DIR="experiments/q1-kicking-sg-awpo-v3"

echo "=== [1/4] Checking Python & editable package install (course_evaluation) ==="
python -c "import torch, mujoco; print('Python OK | torch:', torch.__version__, '| mujoco:', mujoco.__version__)"
python -m pip install --no-deps -e . >/dev/null
python -c "import course_evaluation; print('course_evaluation OK:', course_evaluation.__file__)"

echo "=== [2/4] Running pure-neural 3.0m SG-AWPO v3 upgrade (workers=$WORKERS) ==="
python scripts/upgrade_3m_sg_awpo.py \
  --workers "$WORKERS" \
  --output-dir "$OUT_DIR" \
  --tune-long-stabilizer

echo "=== [3/4] Running official 40-episode evaluation on frozen v3 checkpoint ==="
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/shared/supermimic:$REPO_ROOT/shared/q1-mujoco:$REPO_ROOT/courses/pole-weaving:$REPO_ROOT/3rdparty/SuperMimic/src${PYTHONPATH:+:$PYTHONPATH}"
python -m course_evaluation \
  --task kicking \
  --policy student_policy:load \
  --checkpoint "$OUT_DIR/best.pt" \
  --episodes 40 \
  --output "$OUT_DIR/kicking.json"

echo "=== [4/4] Re-running official 40-episode evaluation for SHA-256 reproducibility ==="
python -m course_evaluation \
  --task kicking \
  --policy student_policy:load \
  --checkpoint "$OUT_DIR/best.pt" \
  --episodes 40 \
  --output "$OUT_DIR/reproduced-kicking.json"

echo "=== Verification Summary ==="
sha256sum \
  "$OUT_DIR/best.pt" \
  "$OUT_DIR/kicking.json" \
  "$OUT_DIR/reproduced-kicking.json" \
  "$OUT_DIR/kicking.csv" \
  "$OUT_DIR/reproduced-kicking.csv"
echo "Done! Check $OUT_DIR/selection_summary.json, $OUT_DIR/ablation_table_216.csv, and $OUT_DIR/kicking.json."
