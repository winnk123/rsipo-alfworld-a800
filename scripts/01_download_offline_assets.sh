#!/usr/bin/env bash
# Run this on a machine that CAN reach Hugging Face (e.g. local Mac or 24G machine),
# then sync ./offline_bundle/ to /mnt/tank/milkyway/rsipo_exp/data/ on the A800 server.
set -euo pipefail

OUT_DIR="${1:-./offline_bundle}"
mkdir -p "$OUT_DIR/models" "$OUT_DIR/alfworld"

echo "=== 1. Downloading Stage-1 SFT 3B checkpoints ==="
if ! command -v huggingface-cli >/dev/null 2>&1 && ! command -v hf >/dev/null 2>&1; then
  echo "Installing huggingface_hub CLI..."
  pip install -q "huggingface_hub[cli]"
fi

DL_CMD="hf download"
command -v hf >/dev/null 2>&1 || DL_CMD="huggingface-cli download"

$DL_CMD Karl28/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld \
  --local-dir "$OUT_DIR/models/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"

if [[ "${INCLUDE_SEARCH:-0}" == "1" ]]; then
  $DL_CMD Karl28/RSIPO-SFT-Qwen2.5-3B-Instruct-Search \
    --local-dir "$OUT_DIR/models/RSIPO-SFT-Qwen2.5-3B-Instruct-Search"
  $DL_CMD intfloat/e5-base-v2 \
    --local-dir "$OUT_DIR/models/e5-base-v2"
fi

echo "=== 2. Downloading ALFWorld game assets ==="
export ALFWORLD_DATA="$OUT_DIR/alfworld"
if command -v alfworld-download >/dev/null 2>&1; then
  alfworld-download -f
else
  echo "NOTE: alfworld-download not installed locally; ALFWorld games are hosted on GitHub Releases"
  echo "and can also be downloaded directly inside the A800 container (GitHub HTTP 200 verified)."
fi

echo "=== Done! Sync $OUT_DIR/models -> /mnt/tank/milkyway/rsipo_exp/data/models ==="
