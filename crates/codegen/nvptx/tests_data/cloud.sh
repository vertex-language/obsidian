#!/usr/bin/env bash
# Runs the NVPTX backend's tests where there is an NVIDIA GPU (Linux, CUDA driver installed).
#
#   crates/codegen/nvptx/tests_data/cloud.sh [cargo test filters...]
#
# Every module goes through two ptxas: CUDA 12's, the newest that still assembles sm_70 and
# sm_72, and CUDA 13's. With $PTXAS set, only that one. Missing ones are installed from
# NVIDIA's pip wheels into venvs under $TMPDIR. The tests are made to fail, not skip, if
# ptxas or the GPU cannot be used.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

# wheel_ptxas VENV PACKAGE: ptxas from NVIDIA's pip wheel, installed on first use.
wheel_ptxas() {
  local venv="${TMPDIR:-/tmp}/$1"
  if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet "$2"
  fi
  local p
  p="$(find "$venv" -path '*/nvidia/*' -name ptxas -type f | head -1)"
  [ -n "$p" ] || { echo "ptxas not found in the $2 wheel" >&2; exit 1; }
  echo "$p"
}

if [ -n "${PTXAS:-}" ]; then
  assemblers=("$PTXAS")
else
  assemblers=("$(wheel_ptxas obsidian-ptxas nvidia-cuda-nvcc-cu12)" "$(wheel_ptxas obsidian-ptxas13 'nvidia-cuda-nvcc>=13')")
fi

python3 crates/codegen/nvptx/tests_data/run_cuda.py --info
command -v nvidia-smi >/dev/null && nvidia-smi -L || true

for p in "${assemblers[@]}"; do
  echo "== ptxas: $("$p" --version | tail -1)"
  PTXAS="$p" OBSIDIAN_REQUIRE_PTXAS=1 OBSIDIAN_REQUIRE_CUDA=1 \
    cargo test -p obsidian-codegen-nvptx -- "$@"
done
