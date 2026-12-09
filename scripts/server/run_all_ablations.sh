#!/usr/bin/env bash
# Run every ablation one after another (resumable: rerun the same command after a crash),
# then aggregate the tables. Use inside tmux:  bash scripts/server/run_in_tmux.sh all bash scripts/server/run_all_ablations.sh
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
CONFIGS=${CONFIGS:-"C1_knn_baseline C2_refined_fit A_robust_no_refine C3_robust_transfer C4_full C5_dqs"}
for c in $CONFIGS; do
  echo "=== $c ==="
  python scripts/run_benchmark.py --config configs/$c.yaml "$@" || echo "!! $c exited with errors"
done
python scripts/aggregate.py $(for c in $CONFIGS; do echo "$WORK/outputs/$c"; done) --out "$WORK/results"
