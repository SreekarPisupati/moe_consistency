#!/usr/bin/env bash
set -euo pipefail

# Self-contained AIKosh Linux bundle runner (aikosh-5g / aikosh-20g)
# Usage: bash scripts/run_aikosh.sh

export GPU_TIER="${GPU_TIER:-aikosh-5g}"
export MAX_VRAM_MB="${MAX_VRAM_MB:-4200}"
if [[ "$GPU_TIER" == "aikosh-20g" ]]; then
  export MAX_VRAM_MB="${MAX_VRAM_MB:-18000}"
fi

echo "[1/4] Compiling CUDA kernel csrc/invariant_router.cu..."
ARCH="sm_80"
nvcc -O3 -arch="${ARCH}" --shared -Xcompiler -fPIC csrc/invariant_router.cu -o build_invariant_router.so

echo "[2/4] Running pytest suite..."
PYTHONPATH=src timeout 300 python3 -m pytest -q

echo "[3/4] Running unified P1 benchmark CLI (tier=${GPU_TIER})..."
PYTHONPATH=src timeout 600 python3 -m p1_moe.bench

echo "[4/4] Archiving outputs before session wipe..."
tar -czf p1_aikosh_results.tar.gz results/ build_invariant_router.so
echo "Done: p1_aikosh_results.tar.gz ready for download."
