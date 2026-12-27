# P1 — MoE Bitwise & Routing Consistency Suite

Tests, quantifies, and verifies fixes for the three primary causes of training–inference MoE divergence in RL post-training:
1. **Router precision & `-20` cancellation** (`src/p1_moe/router_fuzzer.py`, `src/p1_moe/invariant_router.py`, `csrc/invariant_router.cu`)
2. **Padding alignment, batch invariance & `ChunkedRouterReplay` residual KL drift** (`src/p1_moe/batch_invariance.py`)
3. **10-step BF16 in-place sync drift & `float8_e4m3fn` ULP quantiles** (`src/p1_moe/conversion_drift.py`)

## Reproduce Locally (`local-4050`)
```powershell
.venv\Scripts\python.exe c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m p1_moe.bench
```

## Reproduce on AIKosh Linux (`aikosh-5g` / `aikosh-20g`)
```bash
GPU_TIER=aikosh-20g bash scripts/run_aikosh.sh
```
Outputs are archived to `p1_aikosh_results.tar.gz` before session expiry.
