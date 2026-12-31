# P1 - MoE Bitwise & Routing Consistency Suite

A standalone testbed for the router and weight-sync arithmetic that causes training/inference
divergence in MoE RL post-training. `bytedance/Invariant-kernel` is the contract reference:
define each routing reduction once (ordering, tie-break, rounding, masking) and make every
implementation match it bit-for-bit and row-independently.

Three things are covered with runnable code and tests:

1. **Router arithmetic contract** - `src/p1_moe/invariant_router.py` (PyTorch reference) and
   `csrc/invariant_router.cu` (fused CUDA kernel) implement two contracts:
   - `sigmoid` mode (DeepSeek/FlashInfer style): FP32 exp-form sigmoid, selection key = score + bias,
     output weights = unbiased selected scores normalized in top-k slot order.
   - `softmax` mode (Invariant-kernel `routing.py` style): raw FP32 logits ranked descending,
     selected-logit FP32 softmax. Exact ties always go to the lower expert id.
   One CTA per valid token row, rows never read each other, and rows past `num_valid_rows` are
   never launched - so results are bitwise batch-invariant and NaN/Inf padding cannot leak.
2. **Padding alignment, batch invariance & `ChunkedRouterReplay` residual KL drift** -
   `src/p1_moe/batch_invariance.py`.
3. **10-step BF16 in-place sync drift & `float8_e4m3fn` quantiles** -
   `src/p1_moe/conversion_drift.py`.

## What I measured (RTX 4050 Laptop 6 GB, SM 8.9, torch 2.11.0+cu128)

| Check | Result | Evidence |
|---|---|---|
| CUDA router vs PyTorch reference, 8 shape/mode configs | indices match 8/8, max weight abs diff `5.96e-8` | `results/kernel_invariance.json` |
| Row-bitwise batch invariance | 128/128 rows match their B=1 result, all 8 configs | `results/kernel_invariance.json` |
| Tail masking with NaN/Inf padding | bitwise clean, tail stays zeroed | `results/kernel_invariance.json` |
| CUDA kernel preallocated p50 vs torch reference | `0.066-0.096 ms` vs `1.09-1.21 ms` (12-24x) | `results/bench_router_kernel.csv` |
| Top-k expert flips under router noise | `100%` -> `0%` (buggy -> invariant) | `results/flip_rate_curve.csv` |
| 10-step BF16 in-place sync | max `32,768` ULP -> out-of-place FP32 master: `0` ULP | `results/conversion_drift.json` |
| `ChunkedRouterReplay` KL drift | `0.05627` -> `2.01e-6` | `results/replay_kl_drift.json` |

Full tables: [`REPORT.md`](REPORT.md). Root-cause write-up: [`docs/RCA_ROUTER_REPLAY_KL.md`](docs/RCA_ROUTER_REPLAY_KL.md).

## Reproduce locally

```powershell
# CUDA extension needs ninja + MSVC BuildTools + nvcc (JIT-builds on first import)
.venv\Scripts\python.exe -m pytest -q          # 33 tests
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m p1_moe.bench
```

`p1_moe.bench` writes `results/bench_router_parity.csv`, `bench_router_kernel.csv`,
`kernel_invariance.json`, `flip_rate_curve.csv`, `replay_kl_drift.json`, and
`conversion_drift.json`.

For the Linux A100 MIG bundle (`aikosh-5g`/`aikosh-20g`):

```bash
GPU_TIER=aikosh-20g bash scripts/run_aikosh.sh
```

## Scope, honestly

- This is a standalone harness, not a patched Megatron-Core / FlashInfer / vLLM fork. The
  CUDA kernel and reference implementations are self-contained and tested here; wiring them
  into a specific training stack is separate work.
- `docs/SPEC.md` lists the original invariants and where the implementation now stands.
- The `aikosh_5g` results directory holds the earlier A100 MIG run; the CUDA kernel benchmark
  in this repo was run on the local RTX 4050.
