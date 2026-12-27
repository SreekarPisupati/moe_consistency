# RCA: Why `ChunkedRouterReplay` Eliminates Flip KL Yet Leaves Residual KL Drift

**Date:** 2026-12-24 · **Hardware:** `local-4050` (NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MB, SM 8.9, `torch 2.11.0+cu128`)

## 1. Root Cause
MoE training–inference divergence in RL splits into two distinct layers:
1. **Discrete routing divergence:** `BF16` `tanh`-form sigmoid collapses extreme negative logits (`-20.0`) to exact `0.0`, and `BF16`-rounded correction bias flips near-tie `top_k` expert indices (`FlashInfer #7928`). Sending a token to a different expert produces large, discontinuous logit errors that off-policy importance sampling cannot repair.
2. **Continuous precision divergence:** Even when `ChunkedRouterReplay` forces the trainer to execute the exact `replay_topk_idx` chosen during rollout, downstream expert GEMMs and `lm_head` running in `BF16` vs. `FP32` still accumulate rounding differences in the output logits.

## 2. Quantitative Evidence (`results/`)
All numbers measured via `python -m p1_moe.bench` (`verify_tier.py --tier auto`: `11 passed in 2.26s`, exit `0`):
- **Router vectorization speedup (`results/bench_router_parity.csv`):**
  - Before (Python `for row` + `for j` loop): `36.1748 ms` p50 at `B=16` (`35.6×` slower than `baseline_bf16`).
  - After (vectorized `invariant_route`): **`0.2324 ms` p50 at `B=16`** (**`155.7×` speedup** over looped version; `+0.0693 ms` vs. `baseline_bf16`'s `0.1631 ms`), with `row0_idx_equal=True`, `row0_w_equal=True`, `max_abs_diff=0.0`.
- **Router flip-rate curve (`results/flip_rate_curve.csv`):**
  - `buggy_flip_rate`: `100.0%` at `noise_std ∈ {1e-4, 1e-3, 1e-2}`, `96.875%` at `1e-1` (`zero_weight_rate_buggy = 25.0%`).
  - `invariant_flip_rate`: **`0.0%`** across all noise scales.
- **Residual KL drift (`results/replay_kl_drift.json`):**
  - `routing_mismatch_rate`: `1.0` (`100%`).
  - Un-replayed `BF16`: `KL = 0.05627`, `max_logit_diff = 2.6300`.
  - With `ChunkedRouterReplay`: **`KL = 2.01e-6`**, **`max_logit_diff = 0.00654`** (~`28,000×` drop, yet strictly `> 0`).
- **10-step weight-sync drift (`results/conversion_drift.json`, peak `37.13 MB`):**
  - In-place `BF16` overwrite: `bitwise_equal = false`, `ULP p50=16384 / p95=31132 / p99=32444 / max=32768`.
  - Immutable `FP32` master + out-of-place cast: `bitwise_equal = true`, **`ULP = 0`** across all quantiles.
  - `float8_e4m3fn` round-trip: `max_abs_err = 0.03125`.

## 3. Fix
1. Keep router sigmoid (`exp`-form) and correction bias strictly in `FP32` with deterministic lower-index tie-breaking (`stable=True`) and strict tail slicing (`logits[:valid_rows]`).
2. Use `ChunkedRouterReplay` to remove discrete expert-selection flips during trainer recompute.
3. Keep `FP32` master weights immutable and cast out-of-place during every RL weight sync.

## 4. Remaining Failure Modes (Next Tiers)
- `ChunkedRouterReplay` alone cannot zero out continuous `BF16`/`FP8` GEMM and `lm_head` drift (`KL = 2.01e-6` residual). Full zero-KL parity requires matching forward kernels (`moe_match_generation_forward` / batch-invariant kernels).
- `csrc/invariant_router.cu` uses 1 active thread/row and requires Linux `nvcc` (`aikosh-5g` / `20g`) for compilation, `compute-sanitizer` (`memcheck`/`racecheck`), warp-parallel reduction optimization, and `B=128` benchmarking against `thinking-machines-lab/batch_invariant_ops` and `bytedance/Invariant-kernel`.
