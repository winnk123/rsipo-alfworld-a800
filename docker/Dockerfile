# Thin standalone Docker image (< 1.2 GiB) for 4xA800 (linux/amd64, CUDA 13.2 driver).
# Designed for hosts with tight system disk (e.g., 8.9 GiB free) and large NAS (/mnt/tank).
# Heavy Python packages (PyTorch 2.6 + cu124 wheels, vLLM 0.8.5, FlashAttention 2.7.3, Ray, ALFWorld)
# are installed into the NAS-mounted venv (/workspace/data/venv) via scripts/02_setup_nas_venv.sh,
# while CUDA driver libraries are injected at runtime by the NVIDIA Container Toolkit.

ARG BASE_IMAGE=docker.1panel.live/library/ubuntu:22.04
FROM --platform=linux/amd64 ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_USE_V1=0 \
    VLLM_ATTENTION_BACKEND=FLASH_ATTN \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NCCL_IB_DISABLE=1 \
    NCCL_CUMEM_ENABLE=0 \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    WANDB_MODE=offline

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 \
      python3.10-venv \
      python3.10-dev \
      python3-pip \
      git \
      curl \
      ca-certificates \
      build-essential \
      pkg-config \
      tmux \
      unzip \
      libglib2.0-0 \
      libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3

WORKDIR /workspace
CMD ["bash"]
