# Source this on every machine:  source scripts/server/env.sh
# Edit the two paths for your server (use a scratch/data disk, not a small home quota).
export DATA_ROOT=${DATA_ROOT:-/scratch/$USER/data}      # 4D-DRESS/, body_models/smplx/, CAPE/
export WORK=${WORK:-/scratch/$USER/trackc_work}         # inputs, baselines, keypoints, outputs
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}      # Hugging Face weights cache
export TORCH_HOME=${TORCH_HOME:-/scratch/$USER/torch_cache}
export ECON_DIR=${ECON_DIR:-$HOME/ECON}
export LHM_DIR=${LHM_DIR:-$HOME/LHM}
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd):$PYTHONPATH
mkdir -p "$DATA_ROOT" "$WORK" "$HF_HOME" "$TORCH_HOME" 2>/dev/null || true
