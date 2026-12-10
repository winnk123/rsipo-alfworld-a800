#!/usr/bin/env bash
# Build the lightweight standalone Docker image (~1 GiB) on the 4xA800 host.
# Fits safely inside tight system disks (e.g., 8.9 GiB free) while isolating our runtime completely.
# Usage:
#   bash scripts/00_build_thin_image.sh
# Optional overrides:
#   BASE_IMAGE=docker.m.daocloud.io/library/ubuntu:22.04 IMAGE_TAG=rsipo-thin:py310 bash scripts/00_build_thin_image.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-docker.1panel.live/library/ubuntu:22.04}"
IMAGE_TAG="${IMAGE_TAG:-rsipo-thin:py310}"

echo "=== System disk before build ==="
df -h /

echo "=== Building thin image $IMAGE_TAG from $BASE_IMAGE ==="
docker build \
  --platform linux/amd64 \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  -t "$IMAGE_TAG" \
  -f "$REPO_ROOT/docker/Dockerfile" \
  "$REPO_ROOT"

echo "=== Build complete! Image size & system disk check ==="
docker images "$IMAGE_TAG"
df -h /
