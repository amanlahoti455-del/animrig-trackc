#!/usr/bin/env bash
# Stage-1 baseline: ECON on the prepared source images (run in the 'econ' env).
#   bash scripts/run_baseline_econ.sh
# Writes $WORK/baselines/econ/econ/obj/<id>_0_full.obj and <id>_smpl_00.npy (read by animrig.data.baselines).
# Peak VRAM / time are logged for the Stage-1 compute table.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); source "$REPO/scripts/server/env.sh"
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate econ
mkdir -p "$WORK/baselines/econ" "$REPO/logs"
cd "$ECON_DIR"
START=$(date +%s)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$REPO/logs/econ_vram.csv" &
SMI=$!
python -m apps.infer -cfg ./configs/econ.yaml -in_dir "$WORK/inputs/images" -out_dir "$WORK/baselines/econ" \
  2>&1 | tee "$REPO/logs/econ_infer.log"
kill $SMI || true
END=$(date +%s)
echo "{\"wall_s\": $((END-START)), \"peak_vram_mib\": $(sort -n "$REPO/logs/econ_vram.csv" | tail -1)}" \
  | tee "$WORK/baselines/econ/compute.json"
# Optional: ECON's own avatarizer output for a qualitative sanity check of our C1 re-implementation
#   for f in $WORK/baselines/econ/econ/obj/*_0_full.obj; do n=$(basename $f _0_full.obj); python -m apps.avatarizer -n $n; done
