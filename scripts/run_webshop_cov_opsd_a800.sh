#!/usr/bin/env bash
# Turnkey 4xA800 (80GB PCIe) WebShop 3B Launcher for CoDe-OPD / Cov-OPSD ("Distill the Difference").
# Runs INSIDE the A800 container (/workspace -> /mnt/tank/milkyway/rsipo_exp).
#
# Default 3-arm controlled suite (150 steps each + 500-goal x 4-pass final eval + HF export + ModelScope upload):
#   ARMS="skillsd_base cov_opsd_fixed cov_opsd_adaptive"  STEPS=150  SKIP_EVAL=0
#   bash /workspace/scripts/run_webshop_cov_opsd_a800.sh
#
# Dry-run (prints exact Hydra commands & verifies configs without GPUs):
#   DRY_RUN=1 bash /workspace/scripts/run_webshop_cov_opsd_a800.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
CODE_OPD_DIR="$WORKSPACE/CoDe-OPD"
VENV_DIR="${VENV_DIR:-$WORKSPACE/data/venv}"
JDK_DIR="$WORKSPACE/data/jdk11"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi
if [[ -x "$JDK_DIR/bin/java" ]]; then
  export JAVA_HOME="$JDK_DIR"
  export PATH="$JDK_DIR/bin:$PATH"
  if [[ -d "$JDK_DIR/lib/server" ]]; then
    export LD_LIBRARY_PATH="$JDK_DIR/lib/server:${LD_LIBRARY_PATH:-}"
  fi
  if [[ -f "$JDK_DIR/lib/server/libjvm.so" ]]; then
    export JVM_PATH="$JDK_DIR/lib/server/libjvm.so"
  fi
fi
# Cap per-worker JVM heap so 128-500 concurrent WebShop Ray workers cannot exhaust container RAM.
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:--Xms64m -Xmx256m}"

# --- Task, Model, and 4xA800 (80GB PCIe) OOM-Safe Fast Hardware Profile ---
# For Qwen2.5-3B on PCIe A800 (no NVLink), TP=1 runs 4 independent vLLM replicas with zero
# cross-GPU PCIe all-reduce during rollout (matching official RSIPO/verl-agent 3B config).
# GPU_MEM_UTIL=0.45 caps vLLM at ~36 GiB/GPU (~27 GiB KV cache x 4 = ~108 GiB total KV cache)
# and leaves ~44 GiB/GPU for 3B FSDP weights/Adam (~15 GiB) + MICRO_BS=2 activations.
export TASK="${TASK:-webshop}"
export MODEL="${MODEL:-$WORKSPACE/data/models/Qwen2.5-3B-Instruct}"
export ARMS="${ARMS:-skillsd_base cov_opsd_fixed cov_opsd_adaptive}"
export GPUS="${GPUS:-4}"
export TP="${TP:-1}"
export MICRO_BS="${MICRO_BS:-2}"
export LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-8}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.45}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-4608}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export SEED="${SEED:-0}"
export STEPS="${STEPS:-150}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export TEST_FREQ="${TEST_FREQ:-10}"
export LOGGER="${LOGGER:-console}"
export PROJECT_NAME="${PROJECT_NAME:-cov-opsd-a800-${TASK}}"
export OUT_ROOT="${OUT_ROOT:-$WORKSPACE/logs/webshop_cov_opsd_3b_s${SEED}}"

# Optional Cov-OPSD overrides (leave unset to use per-arm defaults in cord/recipes.py)
COV_OPSD_TAU="${COV_OPSD_TAU:-}"
COV_OPSD_DEC_COEF="${COV_OPSD_DEC_COEF:-}"
COV_OPSD_OTHER_COEF="${COV_OPSD_OTHER_COEF:-}"
COV_OPSD_TOP_K="${COV_OPSD_TOP_K:-}"

DRY_RUN="${DRY_RUN:-0}"
SKIP_GPU_CHECK="${SKIP_GPU_CHECK:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"
RESUME_SKIP_DONE="${RESUME_SKIP_DONE:-1}"
EXPORT_HF="${EXPORT_HF:-1}"
EXPORT_STEPS="${EXPORT_STEPS:-60 150}"
MODELSCOPE_REPO="${MODELSCOPE_REPO:-zcy12333/CoDe-OPD-StageA-SearchQA-A800}"
BUNDLE_NAME="${BUNDLE_NAME:-webshop_cov_opsd_3b_s${SEED}_logs_bundle.tar.gz}"

# --- NAS Runtime Paths & PCIe A800 Env ---
export WEBSHOP_DATA="${WEBSHOP_DATA:-$WORKSPACE/data/webshop}"
export WEBSHOP_INDEX="${WEBSHOP_INDEX:-$WEBSHOP_DATA/indexes}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORKSPACE/data/alfworld}"
export HF_HOME="${HF_HOME:-$WORKSPACE/data/cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$WORKSPACE/data/cache/torch}"
export TMPDIR="${TMPDIR:-$WORKSPACE/data/cache/tmp}"
if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$WORKSPACE/data/cache/ray" "$TMPDIR" "$OUT_ROOT"
  ln -sfn "$WORKSPACE/data/cache/ray" /tmp/r
fi
export RAY_TMPDIR="/tmp/r"

export PYTHONPATH="$CODE_OPD_DIR:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Skip heavy full-vocab float64 CoDe branch diagnostics on projection_mode='none' (skillsd_base)
# so inplace_backward stays enabled (~10-15 GiB lower peak VRAM and faster backward).
export CODE_OPD_DISABLE_BRANCH_DIAG="${CODE_OPD_DISABLE_BRANCH_DIAG:-1}"

if [[ ! -d "$CODE_OPD_DIR/cord" || ! -d "$CODE_OPD_DIR/verl" ]]; then
  echo "ERROR: $CODE_OPD_DIR missing. Pull latest rsipo-alfworld-a800." >&2
  exit 1
fi

cleanup_ray() {
  if command -v ray >/dev/null 2>&1; then
    ray stop --force >/dev/null 2>&1 || true
  fi
  sleep 3
}

archive_and_upload() {
  local tag="$1"
  local bundle_path="$OUT_ROOT/$BUNDLE_NAME"
  local tmp_bundle="${bundle_path}.tmp"
  echo "[BUNDLE][$tag] Packing logs, metrics, configs, and evaluation files -> $bundle_path"
  tar -czf "$tmp_bundle" \
    --exclude="*/checkpoints/*" \
    --exclude="*/hf_exports/*" \
    --exclude="*/.runtime/*" \
    --exclude="*.pt" \
    --exclude="*.pth" \
    --exclude="*.ckpt" \
    --exclude="*.optim" \
    --exclude="*.safetensors" \
    --exclude="*.bin" \
    --exclude="$BUNDLE_NAME" \
    --exclude="${BUNDLE_NAME}.tmp" \
    -C "$OUT_ROOT" .
  mv -f "$tmp_bundle" "$bundle_path"
  ls -lh "$bundle_path"

  if [[ -n "${MODELSCOPE_API_TOKEN:-}" ]]; then
    echo "[UPLOAD][$tag] Uploading bundle + HF checkpoints to ModelScope: $MODELSCOPE_REPO"
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
      HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
      python3 "$CODE_OPD_DIR/scripts/export_hf_and_upload.py" upload \
      --repo-id "$MODELSCOPE_REPO" \
      --bundle "$bundle_path" \
      --hf-root "$OUT_ROOT/hf_exports" \
      || echo "[WARN][$tag] ModelScope upload failed; local files are intact at $OUT_ROOT" >&2
  else
    echo "[UPLOAD][$tag] Skipped (MODELSCOPE_API_TOKEN not set)."
  fi
}

# --- 4xA800 VRAM Guard (matches run_exp.sh) ---
if [[ "$DRY_RUN" != "1" && "$SKIP_GPU_CHECK" != "1" ]]; then
  echo "=== Checking GPU VRAM availability (need ${GPUS} GPUs with >=68 GiB free) ==="
  N_GPUS="$GPUS" python3 - << 'PYEOF'
import os, subprocess, sys
need = int(os.environ.get("N_GPUS", "4"))
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
vis_ids = [x.strip() for x in vis.split(",") if x.strip()] if vis else None

out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
rows = []
for line in out:
    idx, used, free = [x.strip() for x in line.split(",")]
    if vis_ids is None or idx in vis_ids:
        rows.append((idx, int(used), int(free)))
busy = []
for idx, used, free in rows:
    print(f"  GPU {idx}: used={used} MiB, free={free} MiB")
    if free < 68000:
        busy.append((idx, used, free))
if len(rows) < need:
    print(f"ERROR: Expected at least {need} visible GPUs, found {len(rows)}", file=sys.stderr)
    sys.exit(1)
if busy:
    print(f"ABORT: Target GPUs still occupied: {busy}", file=sys.stderr)
    print("Wait until GPUs are free, or set SKIP_GPU_CHECK=1 if intentional.", file=sys.stderr)
    sys.exit(2)
PYEOF

  if [[ "$TASK" == "webshop" && ! -d "$WEBSHOP_INDEX" ]]; then
    echo "ERROR: WebShop Lucene index not found at $WEBSHOP_INDEX." >&2
    echo "Run: bash /workspace/scripts/04_setup_webshop_a800.sh" >&2
    exit 1
  fi
  if [[ ! -f "$MODEL/config.json" && "$HF_HUB_OFFLINE" == "1" ]]; then
    echo "ERROR: Local model not found at $MODEL (and HF_HUB_OFFLINE=1)." >&2
    echo "Run: bash /workspace/scripts/04_setup_webshop_a800.sh" >&2
    exit 1
  fi
fi

echo "================================================================"
echo "4xA800 CoDe-OPD / Cov-OPSD WebShop 3B Pipeline"
echo "  TASK         : $TASK"
echo "  MODEL        : $MODEL"
echo "  ARMS         : $ARMS"
echo "  STEPS        : $STEPS (SAVE_FREQ=$SAVE_FREQ, TEST_FREQ=$TEST_FREQ)"
echo "  HARDWARE     : GPUS=$GPUS TP=$TP MICRO_BS=$MICRO_BS LOGPROB_MBS=$LOGPROB_MICRO_BS MEM=$GPU_MEM_UTIL MAX_LEN=$MAX_MODEL_LEN (no CPU offload)"
echo "  JVM_OPTS     : $JAVA_TOOL_OPTIONS"
echo "  SKIP_EVAL    : $SKIP_EVAL"
echo "  OUT_ROOT     : $OUT_ROOT"
echo "  MS_REPO      : $MODELSCOPE_REPO (auto-upload after each arm when MODELSCOPE_API_TOKEN is set)"
echo "  DRY_RUN      : $DRY_RUN"
echo "================================================================"

cd "$CODE_OPD_DIR"
FAILED_ARMS=()

for arm in $ARMS; do
  ARM_OUT="$OUT_ROOT/$arm"
  FINAL_CKPT="$ARM_OUT/checkpoints/global_step_${STEPS}"
  FINAL_SHARD="$FINAL_CKPT/actor/model_world_size_${GPUS}_rank_0.pt"

  echo ""
  echo "==================== ARM: $arm (task=$TASK, steps=$STEPS) ===================="
  TRAIN_OK=1
  if [[ "$DRY_RUN" != "1" && "$RESUME_SKIP_DONE" == "1" && -f "$FINAL_SHARD" ]]; then
    echo "[SKIP TRAIN] Final checkpoint already exists: $FINAL_CKPT"
  else
    if [[ "$DRY_RUN" != "1" ]]; then
      if [[ -d "$ARM_OUT/checkpoints" ]] && [[ -n "$(ls -A "$ARM_OUT/checkpoints" 2>/dev/null)" ]]; then
        PARTIAL_BACKUP="${ARM_OUT}.partial_$(date '+%Y%m%d_%H%M%S')"
        echo "[RESUME] Archiving incomplete previous run $ARM_OUT -> $PARTIAL_BACKUP"
        mv "$ARM_OUT" "$PARTIAL_BACKUP"
      fi
      mkdir -p "$ARM_OUT"
      cleanup_ray
    fi

    TRAIN_CMD=(
      python3 -m cord.launch train
      --task "$TASK"
      --method "$arm"
      --model "$MODEL"
      --gpus "$GPUS"
      --tensor-parallel "$TP"
      --micro-batch-size "$MICRO_BS"
      --logprob-micro-batch-size "$LOGPROB_MICRO_BS"
      --gpu-memory-utilization "$GPU_MEM_UTIL"
      --max-model-len "$MAX_MODEL_LEN"
      --train-batch-size "$TRAIN_BATCH_SIZE"
      --rollout-n "$ROLLOUT_N"
      --steps "$STEPS"
      --save-freq "$SAVE_FREQ"
      --test-freq "$TEST_FREQ"
      --seed "$SEED"
      --logger "$LOGGER"
      --project-name "$PROJECT_NAME"
      --experiment-name "a800-${TASK}-${arm}-s${SEED}"
      --output-dir "$ARM_OUT"
    )
    if [[ -n "$COV_OPSD_TAU" ]]; then
      TRAIN_CMD+=(--cov-opsd-tau "$COV_OPSD_TAU")
    fi
    if [[ -n "$COV_OPSD_DEC_COEF" ]]; then
      TRAIN_CMD+=(--cov-opsd-dec-coef "$COV_OPSD_DEC_COEF")
    fi
    if [[ -n "$COV_OPSD_OTHER_COEF" ]]; then
      TRAIN_CMD+=(--cov-opsd-other-coef "$COV_OPSD_OTHER_COEF")
    fi
    if [[ -n "$COV_OPSD_TOP_K" ]]; then
      TRAIN_CMD+=(--cov-opsd-top-k "$COV_OPSD_TOP_K")
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
      TRAIN_CMD+=(--dry-run)
      "${TRAIN_CMD[@]}"
      continue
    fi

    echo "[START TRAIN] $(date '+%F %T') -> $ARM_OUT/train_stdout.log"
    if ! "${TRAIN_CMD[@]}" 2>&1 | tee "$ARM_OUT/train_stdout.log"; then
      echo "[ERROR] Training failed for arm=$arm (see $ARM_OUT/train_stdout.log)" >&2
      FAILED_ARMS+=("${arm}:train")
      TRAIN_OK=0
      cleanup_ray
      continue
    fi
    cleanup_ray
  fi

  if [[ "$DRY_RUN" != "1" && "$TRAIN_OK" == "1" && "$SKIP_EVAL" != "1" ]]; then
    EXISTING_EVAL_SUMMARY="$(find "$ARM_OUT/runs" -maxdepth 3 -path "*/evaluate-*/evaluation/summary.json" 2>/dev/null | head -n 1 || true)"
    if [[ "$RESUME_SKIP_DONE" == "1" && -n "$EXISTING_EVAL_SUMMARY" ]]; then
      echo "[SKIP EVAL] Final evaluation summary already exists: $EXISTING_EVAL_SUMMARY"
    else
      cleanup_ray
      echo "[START EVAL] $(date '+%F %T') -> $ARM_OUT/eval_stdout.log"
      # Use train-batch-size=1, rollout-n=1 in evaluate mode to avoid spawning 128 unused train WebShop JVMs.
      if ! python3 -m cord.launch evaluate \
        --task "$TASK" \
        --method "$arm" \
        --model "$MODEL" \
        --gpus "$GPUS" \
        --tensor-parallel "$TP" \
        --micro-batch-size "$MICRO_BS" \
        --logprob-micro-batch-size "$LOGPROB_MICRO_BS" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-model-len "$MAX_MODEL_LEN" \
        --train-batch-size 1 \
        --rollout-n 1 \
        --seed "$SEED" \
        --logger "$LOGGER" \
        --project-name "$PROJECT_NAME" \
        --experiment-name "a800-${TASK}-${arm}-eval-s${SEED}" \
        --output-dir "$ARM_OUT" \
        --checkpoint "$FINAL_CKPT" \
        2>&1 | tee "$ARM_OUT/eval_stdout.log"; then
        echo "[ERROR] Evaluation failed for arm=$arm (see $ARM_OUT/eval_stdout.log); continuing to export/upload & next arm." >&2
        FAILED_ARMS+=("${arm}:eval")
      fi
      cleanup_ray
    fi
  fi

  if [[ "$DRY_RUN" != "1" && "$TRAIN_OK" == "1" && "$SKIP_VERIFY" != "1" ]]; then
    python3 scripts/verify_deliverables.py "$ARM_OUT" \
      --method "$arm" \
      --steps "$STEPS" \
      --gpus "$GPUS" \
      || echo "[WARN] verify_deliverables reported warnings for $arm"
  fi

  if [[ "$DRY_RUN" != "1" && "$TRAIN_OK" == "1" && "$EXPORT_HF" == "1" ]]; then
    mkdir -p "$OUT_ROOT/hf_exports"
    for s in $EXPORT_STEPS; do
      CKPT_S="$ARM_OUT/checkpoints/global_step_${s}"
      HF_OUT="$OUT_ROOT/hf_exports/webshop_cov_opsd_3b_${arm}_step${s}"
      if [[ -d "$CKPT_S/actor" && ! -f "$HF_OUT/config.json" ]]; then
        echo "[EXPORT HF] $CKPT_S -> $HF_OUT"
        python3 "$CODE_OPD_DIR/scripts/export_hf_and_upload.py" merge \
          --actor-dir "$CKPT_S/actor" \
          --out-dir "$HF_OUT" || echo "[WARN] HF export failed for $CKPT_S" >&2
      fi
    done
  fi

  if [[ "$DRY_RUN" != "1" && "$TRAIN_OK" == "1" ]]; then
    archive_and_upload "$arm"
  fi
done

echo ""
if (( ${#FAILED_ARMS[@]} > 0 )); then
  echo "=== [FINISHED WITH ERRORS] Failed stages: ${FAILED_ARMS[*]} ($(date '+%F %T')) ===" >&2
  echo "Completed outputs saved under: $OUT_ROOT" >&2
  exit 1
fi
echo "=== [DONE] All requested arms finished ($(date '+%F %T')): $ARMS ==="
echo "Outputs saved under: $OUT_ROOT"
