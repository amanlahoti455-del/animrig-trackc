#!/usr/bin/env bash
# Second baseline: LHM (run in the 'lhm' env). LHM-MINI / LHM-500M fit in 16 GB.
#   MODEL=LHM-500M bash scripts/run_baseline_lhm.sh
# LHM's CLI changes between releases: check $LHM_DIR/README.md for the exact
# arguments of inference_mesh.sh. This script runs it per image and then
# collects the mesh + SMPL-X parameters into $WORK/baselines/lhm/<id>/{mesh.obj, smplx_params.npz}
# (the layout configs/A_lhm_full.yaml expects). Edit the two marked lines if the output names differ.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); source "$REPO/scripts/server/env.sh"
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate lhm
MODEL=${MODEL:-LHM-500M}
cd "$LHM_DIR"
for img in "$WORK"/inputs/images/*.png; do
  id=$(basename "$img" .png); out="$WORK/baselines/lhm/$id"; mkdir -p "$out"
  [ -f "$out/mesh.obj" ] && continue
  bash ./inference_mesh.sh "$img" "$MODEL" 2>&1 | tee "$out/log.txt"      # <-- check args in LHM README
  cp "$(ls -t ./exps/meshs/*.ply ./exps/meshs/*.obj 2>/dev/null | head -1)" "$out/mesh.obj" || true   # <-- output path
  python "$REPO/scripts/convert_lhm_params.py" --lhm_dir "$LHM_DIR" --out "$out/smplx_params.npz" || true
done
