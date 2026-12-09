#!/usr/bin/env bash
# Start a command in a detached tmux session that survives SSH disconnects, with a log file.
#   bash scripts/server/run_in_tmux.sh c4 python scripts/run_benchmark.py --config configs/C4_full.yaml
# Watch:   tail -f logs/c4_*.log      Attach: tmux attach -t c4      Detach: Ctrl-b d
set -euo pipefail
NAME=$1; shift
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$REPO/logs"
LOG="$REPO/logs/${NAME}_$(date +%F_%H%M).log"
CMD="cd $REPO && source scripts/server/env.sh && source \$HOME/miniforge3/etc/profile.d/conda.sh && conda activate trackc && $* 2>&1 | tee $LOG"
tmux new-session -d -s "$NAME" "bash -lc '$CMD'"
echo "started tmux session '$NAME' -> $LOG"
