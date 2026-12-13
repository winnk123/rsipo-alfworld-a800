#!/usr/bin/env bash
# One-command safe restart script for 4xA800 80GB after pulling the fast A800 config (commit 69172f7+).
# Stops the slow bs=1/offload run, clears Ray/GPU processes, removes the <30-step partial log dir,
# and relaunches the 4-experiment ALFWorld 3B queue with param_offload=False & ppo_micro_batch_size_per_gpu=4.
#
# Usage (inside container):
#   cd /workspace && git pull origin main && bash /workspace/scripts/restart_fast_a800.sh
# Optional background launch:
#   DETACH=1 bash /workspace/scripts/restart_fast_a800.sh
# Optional custom experiment list:
#   bash /workspace/scripts/restart_fast_a800.sh alf_pure_grpo alf_early_stop_60 alf_seed alf_rsipo
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_DIR="${VENV_DIR:-$WORKSPACE/data/venv}"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

# Verify fast A800 config is present in run_exp.sh
if ! grep -q "A800_PPO_MBS" "$WORKSPACE/scripts/run_exp.sh"; then
  echo "ERROR: $WORKSPACE/scripts/run_exp.sh does not have the fast A800 config yet." >&2
  echo "Run 'cd $WORKSPACE && git pull origin main' first." >&2
  exit 1
fi

EXPS=("$@")
if (( ${#EXPS[@]} == 0 )); then
  EXPS=(alf_pure_grpo alf_early_stop_60 alf_seed alf_rsipo)
fi

echo "=== [1/4] Stopping previous training & Ray processes ==="
# Kill previous run_queue / run_exp / verl trainer processes without killing self
MY_PID=$$
for pat in "scripts/run_queue.sh" "scripts/run_exp.sh" "scripts/rsipo/train.sh" "verl.trainer.main_ppo"; do
  pids=$(pgrep -f "$pat" 2>/dev/null | grep -v "^${MY_PID}$" || true)
  if [[ -n "$pids" ]]; then
    echo "  Stopping $pat: $pids"
    kill -TERM $pids 2>/dev/null || true
  fi
done
sleep 3
for pat in "verl.trainer.main_ppo" "vllm::EngineCore" "ray::WorkerDict" "ray::TaskRunner"; do
  pids=$(pgrep -f "$pat" 2>/dev/null | grep -v "^${MY_PID}$" || true)
  if [[ -n "$pids" ]]; then
    echo "  Force-killing residual $pat: $pids"
    kill -KILL $pids 2>/dev/null || true
  fi
done
if command -v ray >/dev/null 2>&1; then
  ray stop --force >/dev/null 2>&1 || true
fi

echo "=== [2/4] Waiting for target GPUs to release VRAM ==="
N_GPUS="${N_GPUS:-4}"
for i in $(seq 1 15); do
  busy=$(N_GPUS="$N_GPUS" python3 - << 'PYEOF'
import os, subprocess
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
vis_ids = [x.strip() for x in vis.split(",") if x.strip()] if vis else None
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
busy = []
for line in out:
    idx, used, free = [x.strip() for x in line.split(",")]
    if vis_ids is None or idx in vis_ids:
        if int(free) < 68000:
            busy.append(f"GPU{idx}:{used}MiB_used/{free}MiB_free")
print(" ".join(busy))
PYEOF
)
  if [[ -z "$busy" ]]; then
    echo "  All target GPUs have >=68 GiB free."
    break
  fi
  echo "  Waiting (${i}/15)... still busy: $busy"
  sleep 2
done
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader

echo "=== [3/4] Cleaning partial <30-step log dir (safe guard) ==="
FIRST_EXP="${EXPS[0]}"
FIRST_DIR="$WORKSPACE/logs/$FIRST_EXP"
if [[ -d "$FIRST_DIR" ]]; then
  if ls "$FIRST_DIR"/run/checkpoints/global_step_* >/dev/null 2>&1 && [[ "${FORCE_CLEAN:-0}" != "1" ]]; then
    echo "  Found existing checkpoint(s) in $FIRST_DIR/run/checkpoints — keeping directory."
    echo "  (Set FORCE_CLEAN=1 if you really want to wipe it and restart from step 0.)"
  else
    echo "  Removing partial log directory (no saved checkpoints): $FIRST_DIR"
    rm -rf "$FIRST_DIR"
  fi
fi

echo "=== [4/4] Launching fast 4xA800 queue: ${EXPS[*]} ==="
echo "  Config: param_offload=False, optimizer_offload=False, ppo_micro_batch_size_per_gpu=${A800_PPO_MBS:-4}, log_prob_mbs=${A800_LP_MBS:-16}, max_num_seqs=${A800_MAX_NUM_SEQS:-64}"

if [[ "${DETACH:-0}" == "1" ]]; then
  BG_LOG="$WORKSPACE/logs/restart_fast_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "$WORKSPACE/logs"
  nohup env WORKSPACE="$WORKSPACE" bash "$WORKSPACE/scripts/run_queue.sh" "${EXPS[@]}" > "$BG_LOG" 2>&1 < /dev/null &
  BG_PID=$!
  echo "  Launched in background: PID=$BG_PID"
  echo "  Monitor with: tail -f $BG_LOG"
  echo "  Or per-exp : tail -f $WORKSPACE/logs/${FIRST_EXP}/train.log | grep --line-buffered -E 'Training Progress:|timing_s/step|episode/success_rate'"
else
  exec env WORKSPACE="$WORKSPACE" bash "$WORKSPACE/scripts/run_queue.sh" "${EXPS[@]}"
fi
