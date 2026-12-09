#!/usr/bin/env bash
# Runs the NVPTX backend's tests where there is an NVIDIA GPU (Linux, CUDA driver installed).
#
#   crates/codegen/nvptx/tests_data/cloud.sh [cargo test filters...]
#
# Uses ptxas from PATH or $PTXAS; without one, installs NVIDIA's pip wheel into a venv.
# The tests are made to fail, not skip, if ptxas or the GPU cannot be used.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

if [ -z "${PTXAS:-}" ] && ! command -v ptxas >/dev/null; then
  venv="${TMPDIR:-/tmp}/obsidian-ptxas"
  if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet nvidia-cuda-nvcc-cu12
  fi
  PTXAS="$(find "$venv" -name ptxas -type f | head -1)"
  [ -n "$PTXAS" ] || { echo "ptxas not found in the nvidia-cuda-nvcc-cu12 wheel" >&2; exit 1; }
  export PTXAS
fi
echo "ptxas: $("${PTXAS:-ptxas}" --version | tail -1)"
python3 crates/codegen/nvptx/tests_data/run_cuda.py --info
command -v nvidia-smi >/dev/null && nvidia-smi -L || true

OBSIDIAN_REQUIRE_PTXAS=1 OBSIDIAN_REQUIRE_CUDA=1 \
  cargo test -p obsidian-codegen-nvptx -- "$@"
