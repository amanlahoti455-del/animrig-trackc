#!/usr/bin/env bash
# SLURM version (only if the server uses SLURM: check with `sinfo`).
#   sbatch --export=ALL,CONFIG=C4_full scripts/server/benchmark.sbatch
#   array over shards:  sbatch --array=0-3 --export=ALL,CONFIG=C4_full,NSHARD=4 scripts/server/benchmark.sbatch
#SBATCH --job-name=trackc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/server/env.sh
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate trackc
SHARD=${SLURM_ARRAY_TASK_ID:-0}; NSHARD=${NSHARD:-1}
python scripts/run_benchmark.py --config "configs/${CONFIG}.yaml" --shard "${SHARD}/${NSHARD}"
