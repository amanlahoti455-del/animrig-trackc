#!/usr/bin/env bash
# Laptop -> server and server -> laptop transfers (resumable). Host alias "gpu" from ~/.ssh/config.
#   bash scripts/server/sync_data.sh push-data   /local/4D-DRESS        # dataset to server
#   bash scripts/server/sync_data.sh push-smplx  /local/body_models     # SMPL-X model files
#   bash scripts/server/sync_data.sh pull-results                       # tables + metrics back
set -euo pipefail
HOST=${HOST:-gpu}
REMOTE_DATA=${REMOTE_DATA:-/scratch/\$USER/data}
REMOTE_WORK=${REMOTE_WORK:-/scratch/\$USER/trackc_work}
case "$1" in
  push-data)   rsync -avhP --partial "$2/" "$HOST:$REMOTE_DATA/4D-DRESS/" ;;
  push-smplx)  rsync -avhP --partial "$2/" "$HOST:$REMOTE_DATA/body_models/" ;;
  pull-results)
    mkdir -p results outputs_light
    rsync -avhP "$HOST:$REMOTE_WORK/results/" results/
    rsync -avhP --include='*/' --include='metrics.json' --exclude='*' "$HOST:$REMOTE_WORK/outputs/" outputs_light/ ;;
  pull-meshes) rsync -avhP "$HOST:$REMOTE_WORK/outputs/$2/" "outputs/$2/" ;;
  *) echo "unknown command $1"; exit 1 ;;
esac
