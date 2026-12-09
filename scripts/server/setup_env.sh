#!/usr/bin/env bash
# One-time setup on the GPU server (no root needed).
#   bash scripts/server/setup_env.sh            # our pipeline env "trackc"
#   bash scripts/server/setup_env.sh econ       # + ECON baseline env
#   bash scripts/server/setup_env.sh lhm        # + LHM baseline env
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/scripts/server/env.sh"

if ! command -v mamba >/dev/null 2>&1 && [ ! -x "$HOME/miniforge3/bin/mamba" ]; then
  echo ">> installing Miniforge into ~/miniforge3"
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p "$HOME/miniforge3"
fi
source "$HOME/miniforge3/etc/profile.d/conda.sh"
source "$HOME/miniforge3/etc/profile.d/mamba.sh" 2>/dev/null || true

echo ">> GPU / driver:"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
CUDA_TAG=${CUDA_TAG:-cu121}   # match the driver: cu118 for older drivers, cu121/cu124 for newer

case "${1:-trackc}" in
  trackc)
    conda env list | grep -q '^trackc ' || mamba env create -f "$REPO/envs/trackc.yml"
    conda activate trackc
    pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
    pip install -r "$REPO/requirements.txt"
    python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
    ;;
  econ)
    [ -d "$ECON_DIR" ] || git clone https://github.com/YuliangXiu/ECON.git "$ECON_DIR"
    echo ">> Follow $ECON_DIR/docs/installation-ubuntu.md (conda env 'econ', python 3.8)."
    echo ">> Then register at https://icon.is.tue.mpg.de and https://smpl-x.is.tue.mpg.de and run:"
    echo "   cd $ECON_DIR && bash fetch_data.sh"
    ;;
  lhm)
    [ -d "$LHM_DIR" ] || git clone https://github.com/aigc3d/LHM.git "$LHM_DIR"
    conda env list | grep -q '^lhm ' || mamba create -y -n lhm python=3.10
    conda activate lhm
    cd "$LHM_DIR" && pip install rembg && bash ./install_${CUDA_TAG}.sh
    ;;
esac
