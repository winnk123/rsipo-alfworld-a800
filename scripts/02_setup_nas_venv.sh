#!/usr/bin/env bash
# Run INSIDE the A800 container (mounted at /workspace -> /mnt/tank/milkyway/rsipo_exp).
# Installs a completely self-contained Python venv on NAS (~12 GB on NAS, 0 GB on system disk).
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
VENV_DIR="$WORKSPACE/data/venv"
CACHE_DIR="$WORKSPACE/data/cache"
mkdir -p "$CACHE_DIR/pip" "$CACHE_DIR/tmp" "$CACHE_DIR/torch" "$CACHE_DIR/hf" "$CACHE_DIR/ray"

export TMPDIR="$CACHE_DIR/tmp"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TORCH_HOME="$CACHE_DIR/torch"
export HF_HOME="$CACHE_DIR/hf"
export MODELSCOPE_CACHE="$CACHE_DIR/modelscope"
export ALFWORLD_DATA="$WORKSPACE/data/alfworld"
mkdir -p "$MODELSCOPE_CACHE" "$WORKSPACE/data/models"

echo "=== Checking system disk & NAS free space ==="
df -h / "$WORKSPACE"

PY_BIN="$(command -v python3.10 || command -v python3)"
echo "Using Python: $PY_BIN ($($PY_BIN --version))"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "=== Creating NAS venv at $VENV_DIR ==="
  "$PY_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools

echo "=== Installing PyTorch 2.6.0 (cu124 bundled runtime, compatible with A800 sm_80 + CUDA 13.2 driver) ==="
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0

echo "=== Installing vLLM 0.8.5 + Transformers 4.51.3 + Ray 2.46.0 + RSIPO core deps ==="
pip install \
  vllm==0.8.5 \
  transformers==4.51.3 \
  "huggingface_hub>=0.30.0,<1.0" \
  tokenizers==0.21.4 \
  "ray[default]==2.46.0" \
  fastapi==0.115.12 \
  starlette==0.46.2 \
  pydantic==2.10.6 \
  "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  accelerate==1.6.0 datasets==3.6.0 dill peft==0.15.2 "pyarrow>=19.0.0" pybind11 pylatexenc torchdata wandb==0.19.11 \
  protobuf==4.25.8 \
  "opentelemetry-api==1.26.0" "opentelemetry-sdk==1.26.0" "opentelemetry-proto==1.26.0" "opentelemetry-exporter-otlp-proto-common==1.26.0" \
  omegaconf hydra-core codetiming ninja packaging modelscope

echo "=== Installing flash-attn 2.7.3 (prebuilt wheel, no nvcc required) ==="
FA_WHL="flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
if [[ -f "$CACHE_DIR/$FA_WHL" ]]; then
  pip install "$CACHE_DIR/$FA_WHL"
else
  pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/${FA_WHL}"
fi

echo "=== Installing ALFWorld dependencies ==="
pip install alfworld==0.4.2 textworld==1.6.2 gym==0.24.0 gymnasium==0.29.1 stable-baselines3==2.6.0

echo "=== Installing patched RSIPO (editable) ==="
pip install -e "$WORKSPACE/RSIPO" --no-deps

if [[ ! -d "$ALFWORLD_DATA/json_2.1.1" ]]; then
  echo "=== Downloading ALFWorld game assets to $ALFWORLD_DATA (via GitHub) ==="
  mkdir -p "$ALFWORLD_DATA"
  alfworld-download -f
fi

MODEL_DIR="$WORKSPACE/data/models/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld"
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "=== Downloading Stage-1 SFT 3B checkpoint from ModelScope (zcy12333/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld) ==="
  modelscope download --model zcy12333/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld --local_dir "$MODEL_DIR"
fi

echo "=== Running quick sanity check ==="
python - << 'PYEOF'
import inspect, torch, vllm, transformers, ray, alfworld, flash_attn
print("torch:", torch.__version__, "cuda_ver:", torch.version.cuda, "cuda_avail:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
print("vllm:", vllm.__version__, "flash_attn:", flash_attn.__version__, "transformers:", transformers.__version__, "ray:", ray.__version__)
from verl.trainer.ppo.core_algos import compute_opd_loss
print("compute_opd_loss params:", list(inspect.signature(compute_opd_loss).parameters.keys()))
PYEOF

echo "=== NAS venv setup complete! Disk check: ==="
df -h / "$WORKSPACE"
du -sh "$VENV_DIR"
