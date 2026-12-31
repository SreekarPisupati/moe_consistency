#!/usr/bin/env bash
set -euo pipefail

# Self-contained AIKosh Linux bundle runner (aikosh-5g / aikosh-20g)
# Usage: bash scripts/run_aikosh.sh

export GPU_TIER="${GPU_TIER:-aikosh-5g}"
export MAX_VRAM_MB="${MAX_VRAM_MB:-4200}"
if [[ "$GPU_TIER" == "aikosh-20g" ]]; then
  export MAX_VRAM_MB="${MAX_VRAM_MB:-18000}"
fi
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"

echo "[1/4] Building CUDA router extension via torch cpp_extension..."
python3 -m pip install --quiet ninja || true
python3 -c "from p1_moe.cuda_router import load_router_extension; ext = load_router_extension(verbose=True); assert ext is not None, 'CUDA extension failed to build'"

echo "[2/4] Running pytest suite..."
timeout 300 python3 -m pytest -q

echo "[3/4] Running unified P1 benchmark CLI (tier=${GPU_TIER})..."
timeout 900 python3 -m p1_moe.bench

echo "[4/4] Archiving outputs before session wipe..."
tar -czf p1_aikosh_results.tar.gz results/ csrc/build/
echo "Done: p1_aikosh_results.tar.gz ready for download."
