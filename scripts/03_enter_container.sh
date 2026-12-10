#!/usr/bin/env bash
# Launch container on the 4xA800 host reusing the EXISTING AMP image (0 GB system disk used!).
# Usage:
#   BASE_IMAGE="<existing_amp_image:tag>" bash scripts/03_enter_container.sh
# Or run a command directly inside the container:
#   BASE_IMAGE="<existing_amp_image:tag>" bash scripts/03_enter_container.sh bash /workspace/scripts/run_queue.sh alf_pure_grpo
set -euo pipefail

HOST_ROOT="${HOST_ROOT:-/mnt/tank/milkyway/rsipo_exp}"
BASE_IMAGE="${BASE_IMAGE:?Please set BASE_IMAGE to an existing image on this host (check with: docker images)}"
CONTAINER_NAME="${CONTAINER_NAME:-rsipo_a800_train}"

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
  -e TMPDIR=/workspace/data/cache/tmp \
  -e TEMP=/workspace/data/cache/tmp \
  -e PIP_CACHE_DIR=/workspace/data/cache/pip \
  -e RAY_TMPDIR=/workspace/data/cache/ray \
  -e HF_HOME=/workspace/data/cache/hf \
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
