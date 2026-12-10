#!/usr/bin/env bash
# Run INSIDE the A800 container (mounted at /workspace -> /mnt/tank/milkyway/rsipo_exp).
# Installs a completely self-contained Python venv on NAS (0 GB used on the 8.9 GiB system disk).
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
VENV_DIR="$WORKSPACE/data/venv"
CACHE_DIR="$WORKSPACE/data/cache"
mkdir -p "$CACHE_DIR/pip" "$CACHE_DIR/tmp" "$CACHE_DIR/torch" "$CACHE_DIR/hf" "$CACHE_DIR/ray"

export TMPDIR="$CACHE_DIR/tmp"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TORCH_HOME="$CACHE_DIR/torch"
export HF_HOME="$CACHE_DIR/hf"
export ALFWORLD_DATA="$WORKSPACE/data/alfworld"

echo "=== Checking system disk & NAS free space ==="
df -h / "$WORKSPACE"

# Prefer python3.10 if present, otherwise current python3
PY_BIN="$(command -v python3.10 || command -v python3)"
echo "Using Python: $PY_BIN ($($PY_BIN --version))"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "=== Creating NAS venv at $VENV_DIR ==="
  "$PY_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools

echo "=== Installing PyTorch 2.6.0 (cu124, fully compatible with A800 sm_80 + CUDA 13.2 driver) ==="
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "=== Installing vLLM 0.8.5 + Transformers 4.51.3 + Ray 2.46.0 ==="
pip install vllm==0.8.5 transformers==4.51.3 "ray[default]==2.46.0" omegaconf hydra-core tensordict codetiming

echo "=== Installing flash-attn 2.7.3 (prebuilt wheel if available, else build in NAS tmp) ==="
pip install ninja packaging
pip install flash-attn==2.7.3 --no-build-isolation

echo "=== Installing RSIPO (editable) ==="
pip install -e "$WORKSPACE/RSIPO"

echo "=== Installing ALFWorld dependencies ==="
pip install alfworld==0.4.2 textworld==1.6.2 gym==0.24.0 gymnasium==0.29.1 stable-baselines3==2.6.0

if [[ ! -d "$ALFWORLD_DATA/json_2.1.1" ]]; then
  echo "=== Downloading ALFWorld game assets to $ALFWORLD_DATA (via GitHub) ==="
  mkdir -p "$ALFWORLD_DATA"
  alfworld-download -f
fi

if [[ "${INSTALL_SEARCH:-0}" == "1" ]]; then
  echo "=== Installing Search-QA retriever dependencies ==="
  pip install -e "$WORKSPACE/RSIPO/agent_system/environments/env_package/search/third_party"
  pip install faiss-cpu==1.8.0.post1 fastapi uvicorn
fi

echo "=== Running quick sanity check ==="
python - << 'PYEOF'
import torch, vllm, transformers, ray, alfworld
print("torch:", torch.__version__, "cuda_avail:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
print("vllm:", vllm.__version__, "transformers:", transformers.__version__, "ray:", ray.__version__)
from verl.trainer.ppo.core_algos import compute_opd_loss
import inspect
print("compute_opd_loss params:", list(inspect.signature(compute_opd_loss).parameters.keys()))
PYEOF

echo "=== NAS venv setup complete! Disk check: ==="
df -h / "$WORKSPACE"
du -sh "$VENV_DIR"
