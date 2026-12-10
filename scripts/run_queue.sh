#!/usr/bin/env bash
# Sequential unattended training queue inside the 4xA800 container (ALFWorld 3B).
# Usage:
#   bash /workspace/scripts/run_queue.sh alf_pure_grpo alf_early_stop_60 alf_seed alf_rsipo
set -euo pipefail

if (( $# == 0 )); then
  echo "Usage: bash scripts/run_queue.sh <exp1> [exp2 ...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
QUEUE_LOG="$WORKSPACE/logs/queue_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORKSPACE/logs"

echo "=== Starting queue ($*) at $(date) ===" | tee -a "$QUEUE_LOG"
for exp in "$@"; do
  echo ">>> [$(date)] Launching $exp" | tee -a "$QUEUE_LOG"
  if WORKSPACE="$WORKSPACE" bash "$WORKSPACE/scripts/run_exp.sh" "$exp"; then
    echo ">>> [$(date)] FINISHED $exp (rc=0)" | tee -a "$QUEUE_LOG"
  else
    rc=$?
    echo ">>> [$(date)] FAILED $exp (rc=$rc) — continuing to next experiment" | tee -a "$QUEUE_LOG"
  fi
done
echo "=== Queue complete at $(date) ===" | tee -a "$QUEUE_LOG"
