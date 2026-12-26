#!/usr/bin/env bash
# Run INSIDE the 4xA800 Docker container (/workspace -> /mnt/tank/milkyway/rsipo_exp).
# Adds WebShop + CoDe-OPD (Cov-OPSD) runtime dependencies onto NAS WITHOUT touching
# the system disk (/) and WITHOUT breaking the existing RSIPO ALFWorld setup.
#
# Usage:
#   bash /workspace/scripts/04_setup_webshop_a800.sh
#
# Optional env overrides:
#   HF_ENDPOINT=https://hf-mirror.com   (default for Mainland China servers)
#   MODEL_ID=Qwen/Qwen2.5-3B-Instruct   (downloaded via ModelScope to /workspace/data/models/Qwen2.5-3B-Instruct)
#   SKIP_MODEL_DOWNLOAD=0               (set 1 if weights already exist locally)
#   SKIP_PYTEST=0                       (set 1 to skip CoDe-OPD unit test check)
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
CODE_OPD_DIR="$WORKSPACE/CoDe-OPD"
VENV_DIR="${VENV_DIR:-$WORKSPACE/data/venv}"
CACHE_DIR="$WORKSPACE/data/cache"
JDK_DIR="$WORKSPACE/data/jdk11"
WEBSHOP_DATA="${WEBSHOP_DATA:-$WORKSPACE/data/webshop}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_DIR="${MODEL_DIR:-$WORKSPACE/data/models/Qwen2.5-3B-Instruct}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
SKIP_MODEL_DOWNLOAD="${SKIP_MODEL_DOWNLOAD:-0}"
SKIP_PYTEST="${SKIP_PYTEST:-0}"

mkdir -p "$CACHE_DIR/pip" "$CACHE_DIR/tmp" "$CACHE_DIR/torch" "$CACHE_DIR/hf" "$CACHE_DIR/ray" "$CACHE_DIR/modelscope" "$WORKSPACE/data/models" "$WEBSHOP_DATA"

export TMPDIR="$CACHE_DIR/tmp"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TORCH_HOME="$CACHE_DIR/torch"
export HF_HOME="$CACHE_DIR/hf"
export MODELSCOPE_CACHE="$CACHE_DIR/modelscope"
export HF_ENDPOINT
# Allow downloading WebShop catalog + ModelScope weights during setup
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

echo "=== [0/6] Checking disk space & existing NAS venv ==="
df -h / "$WORKSPACE"
if [[ ! -d "$CODE_OPD_DIR/verl" || ! -d "$CODE_OPD_DIR/cord" ]]; then
  echo "ERROR: $CODE_OPD_DIR not found. Make sure you pulled the latest rsipo-alfworld-a800 repo." >&2
  exit 1
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "ERROR: Base NAS venv not found at $VENV_DIR. Run scripts/02_setup_nas_venv.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
echo "Using Python: $(command -v python) ($(python --version))"

echo "=== [1/6] Ensuring portable OpenJDK 11 on NAS ($JDK_DIR, 0 bytes on /) ==="
if [[ ! -x "$JDK_DIR/bin/java" ]]; then
  if command -v java >/dev/null 2>&1; then
    echo "System java already present: $(command -v java)"
  else
    JDK_TGZ="$CACHE_DIR/OpenJDK11U-jdk_x64_linux_hotspot_11.0.25_9.tar.gz"
    JDK_URLS=(
      "https://mirrors.tuna.tsinghua.edu.cn/Adoptium/11/jdk/x64/linux/OpenJDK11U-jdk_x64_linux_hotspot_11.0.25_9.tar.gz"
      "https://github.com/adoptium/temurin11-binaries/releases/download/jdk-11.0.25%2B9/OpenJDK11U-jdk_x64_linux_hotspot_11.0.25_9.tar.gz"
    )
    if [[ ! -s "$JDK_TGZ" ]]; then
      DOWNLOADED=0
      for url in "${JDK_URLS[@]}"; do
        echo "Downloading OpenJDK 11 from: $url"
        if curl -fL --retry 3 --connect-timeout 20 -o "${JDK_TGZ}.part" "$url"; then
          mv "${JDK_TGZ}.part" "$JDK_TGZ"
          DOWNLOADED=1
          break
        fi
        rm -f "${JDK_TGZ}.part"
      done
      if [[ "$DOWNLOADED" != "1" ]]; then
        echo "ERROR: Failed to download OpenJDK 11 tarball. Download any Linux x64 JDK 11 tarball to $JDK_TGZ or unpack it to $JDK_DIR and rerun." >&2
        exit 1
      fi
    fi
    rm -rf "${JDK_DIR}.tmp"
    mkdir -p "${JDK_DIR}.tmp"
    tar -xzf "$JDK_TGZ" -C "${JDK_DIR}.tmp" --strip-components=1
    rm -rf "$JDK_DIR"
    mv "${JDK_DIR}.tmp" "$JDK_DIR"
  fi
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
java -version

echo "=== [2/6] Installing lightweight WebShop Python packages (locking existing torch/vllm/transformers/flash-attn/RSIPO) ==="
# Do NOT run `pip install -e CoDe-OPD` so existing editable RSIPO/verl stays intact;
# CoDe-OPD is cleanly prioritized via PYTHONPATH in run_webshop_cov_opsd_a800.sh.
# Generate a constraints file from already-installed core packages so pip cannot overwrite them.
CONSTRAINT_FILE="$CACHE_DIR/tmp/webshop_core_constraints.txt"
python - << 'PYEOF' > "$CONSTRAINT_FILE"
import importlib.metadata as m
lock_pkgs = (
    "torch", "torchvision", "torchaudio", "vllm", "transformers", "tokenizers",
    "huggingface-hub", "ray", "numpy", "pydantic", "protobuf", "flash-attn",
    "tensordict", "accelerate", "peft", "datasets", "fastapi", "starlette", "gym",
)
for pkg in lock_pkgs:
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PYEOF
echo "Locked core venv constraints:"
cat "$CONSTRAINT_FILE"

pip install --upgrade-strategy only-if-needed -c "$CONSTRAINT_FILE" \
  beautifulsoup4==4.11.1 \
  cleantext==1.1.4 \
  Flask==3.1.3 \
  Werkzeug==3.1.6 \
  rank_bm25==0.2.2 \
  rich==13.9.4 \
  "spacy>=3.7.0,<3.9.0" \
  thefuzz==0.19.0 \
  RapidFuzz \
  Cython \
  pyjnius \
  faiss-cpu \
  lightgbm \
  onnxruntime \
  scipy \
  tqdm \
  sentencepiece \
  PyYAML \
  pandas \
  scikit-learn \
  pytest

# Install pyserini==0.17.0 with --no-deps to skip its legacy nmslib>=2.1.1 C++ source build
# (all actual runtime deps are installed above; matches the verified 4090D venv).
pip install --no-deps pyserini==0.17.0

if ! python -c "import spacy; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
  SPACY_WHL="${SPACY_WHL:-https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl}"
  pip install --no-deps "$SPACY_WHL" || python -m spacy download en_core_web_sm
fi

echo "=== [3/6] Downloading $MODEL_ID to $MODEL_DIR (via ModelScope) ==="
if [[ "$SKIP_MODEL_DOWNLOAD" != "1" && ! -f "$MODEL_DIR/config.json" ]]; then
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    modelscope download --model "$MODEL_ID" --local_dir "$MODEL_DIR"
else
  echo "Model already present (or SKIP_MODEL_DOWNLOAD=1): $MODEL_DIR"
fi

echo "=== [4/6] Building 1000-product WebShop Lucene index on NAS ($WEBSHOP_DATA) ==="
mkdir -p "$CACHE_DIR/ray"
ln -sfn "$CACHE_DIR/ray" /tmp/r
export RAY_TMPDIR="/tmp/r"
PYTHONPATH="$CODE_OPD_DIR:${PYTHONPATH:-}" python -m cord.setup_webshop --directory "$WEBSHOP_DATA"

echo "=== [5/6] Verifying CoDe-OPD imports, WebShop Lucene index, and Qwen2.5-3B tokenizer ==="
PYTHONPATH="$CODE_OPD_DIR:${PYTHONPATH:-}" WEBSHOP_DATA="$WEBSHOP_DATA" MODEL_DIR="$MODEL_DIR" CODE_OPD_DIR="$CODE_OPD_DIR" python - << 'PYEOF'
import os, shutil
import torch, vllm, transformers, ray, flash_attn, pyserini, spacy
import verl, cord
from pyserini.search.lucene import LuceneSearcher
from verl.trainer.ppo.cord_utils import compute_conditional_opsd_loss, build_decision_mask

code_opd = os.path.realpath(os.environ["CODE_OPD_DIR"])
verl_path = os.path.realpath(verl.__file__)
assert verl_path.startswith(code_opd), f"Expected CoDe-OPD verl, got {verl_path}"
print(f"[OK] verl resolved to CoDe-OPD: {verl_path}")
print(f"[OK] torch={torch.__version__}, vllm={vllm.__version__}, transformers={transformers.__version__}, flash_attn={flash_attn.__version__}")
spacy.load("en_core_web_sm")
assert shutil.which("java"), "java missing from PATH"
searcher = LuceneSearcher(os.path.join(os.environ["WEBSHOP_DATA"], "indexes"))
assert searcher.num_docs == 1000, f"Expected 1000 WebShop docs, got {searcher.num_docs}"
print(f"[OK] WebShop Lucene index verified: {searcher.num_docs} products")
model_dir = os.environ["MODEL_DIR"]
if os.path.isfile(os.path.join(model_dir, "config.json")):
    tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    print(f"[OK] Local model tokenizer verified: {model_dir} (vocab={len(tok)})")
PYEOF

if [[ "$SKIP_PYTEST" != "1" ]]; then
  echo "=== [6/6] Running CoDe-OPD Cov-OPSD unit tests (tests/test_cov_opsd.py) ==="
  (
    cd "$CODE_OPD_DIR"
    PYTHONPATH="$CODE_OPD_DIR:${PYTHONPATH:-}" pytest -v tests/test_cov_opsd.py
  )
fi

echo ""
echo "=== [WEBSHOP A800 SETUP COMPLETE] Disk check: ==="
df -h / "$WORKSPACE"
echo "Ready to launch 4xA800 WebShop 3B pilot:"
echo "  bash /workspace/scripts/run_webshop_cov_opsd_a800.sh"
