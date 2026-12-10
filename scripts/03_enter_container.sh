#!/usr/bin/env bash
# Launch the 4xA800 training container using the lightweight standalone image (default: rsipo-thin:py310).
# Usage:
#   bash scripts/03_enter_container.sh
# Or run a command directly inside the container:
#   bash scripts/03_enter_container.sh bash /workspace/scripts/run_queue.sh alf_pure_grpo alf_early_stop_60 alf_seed alf_rsipo
# You can also override BASE_IMAGE to use any other image on the host:
#   BASE_IMAGE="<other_image:tag>" bash scripts/03_enter_container.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_ROOT="${HOST_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BASE_IMAGE="${BASE_IMAGE:-rsipo-thin:py310}"
CONTAINER_NAME="${CONTAINER_NAME:-rsipo_a800_train}"

if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  echo "ERROR: Docker image '$BASE_IMAGE' not found locally." >&2
  echo "Build the lightweight ~1 GiB image first: bash scripts/00_build_thin_image.sh" >&2
  exit 1
fi

mkdir -p "$HOST_ROOT/data/cache/tmp" "$HOST_ROOT/data/cache/pip" "$HOST_ROOT/data/cache/ray" \
         "$HOST_ROOT/data/cache/hf" "$HOST_ROOT/data/cache/torch" "$HOST_ROOT/logs"

INTERACTIVE_FLAGS="-it"
if (( $# > 0 )); then
  INTERACTIVE_FLAGS="-i"
fi

exec docker run --rm $INTERACTIVE_FLAGS \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --shm-size=64g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$HOST_ROOT:/workspace" \
  -w /workspace \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e TMPDIR=/workspace/data/cache/tmp \
  -e TEMP=/workspace/data/cache/tmp \
  -e PIP_CACHE_DIR=/workspace/data/cache/pip \
  -e RAY_TMPDIR=/tmp/r \
  -e HF_HOME=/workspace/data/cache/hf \
  -e MODELSCOPE_CACHE=/workspace/data/cache/modelscope \
  -e TORCH_HOME=/workspace/data/cache/torch \
  -e ALFWORLD_DATA=/workspace/data/alfworld \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_V1=0 \
  -e VLLM_ATTENTION_BACKEND=FLASH_ATTN \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_CUMEM_ENABLE=0 \
  -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  -e WANDB_MODE=offline \
  "$BASE_IMAGE" \
  "${@:-bash}"
