#!/usr/bin/env bash
set -euo pipefail

# One-shot compliant Q1 kicking v4 (Approach 39/40 + Layout-22 fusion, target 40/40) runner
# for WSL2 + i7-8700 (7.9 GB RAM -> default 4 workers, ~35-50 min total).

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

WORKERS="${1:-4}"
OUT_DIR="experiments/q1-kicking-v4"

echo "=== [1/4] Checking Python & editable package install (course_evaluation) ==="
python -c "import torch, mujoco; print('Python OK | torch:', torch.__version__, '| mujoco:', mujoco.__version__)"
python -m pip install --no-deps -e . >/dev/null
python -c "import course_evaluation; print('course_evaluation OK:', course_evaluation.__file__)"

echo "=== [2/4] Running Layout-22 fusion fitter + 240-ep unseen validation (workers=$WORKERS) ==="
python scripts/fit_kicking_v4_l22.py \
  --workers "$WORKERS" \
  --output-dir "$OUT_DIR"

echo "=== [3/4] Running official 40-episode evaluation on frozen v4 checkpoint ==="
export PYTHONPATH="$REPO_ROOT/$OUT_DIR:$REPO_ROOT/q1-kicking-39-dec09:$REPO_ROOT/shared/supermimic:$REPO_ROOT/shared/q1-mujoco:$REPO_ROOT/courses/pole-weaving:$REPO_ROOT/3rdparty/SuperMimic/src${PYTHONPATH:+:$PYTHONPATH}"
python -c "import v4_student, student_policy; print('Verified student_policy:', student_policy.__file__)"
python -m course_evaluation \
  --task kicking \
  --policy v4_student:load \
  --checkpoint "$OUT_DIR/best.pt" \
  --episodes 40 \
  --output "$OUT_DIR/kicking.json"

echo "=== [4/4] Re-running official 40-episode evaluation for SHA-256 reproducibility ==="
python -m course_evaluation \
  --task kicking \
  --policy v4_student:load \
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
echo "Done! Check $OUT_DIR/selection_summary.json, $OUT_DIR/ablation_table_v4.csv, and $OUT_DIR/kicking.json."
