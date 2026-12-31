# P1 Measured Report - MoE Bitwise & Router Consistency

**Tiers:** primary `local-4050` (NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB, SM 8.9,
`torch 2.11.0+cu128`, `nvcc 12.9`); secondary `aikosh-5g` (NVIDIA A100 MIG 5 GB, earlier run).
Every number below is copied from the CSV/JSON files under `results/`.

## Headline results

| Finding | Buggy / baseline | Fixed / invariant | Evidence |
|---|---|---|---|
| CUDA router kernel contract (8 mode/shape configs) | torch reference `1.09-1.21 ms` p50 | indices 8/8 exact, max weight abs diff `5.96e-8`, prealloc p50 `0.066-0.096 ms` | `results/kernel_invariance.json`, `results/bench_router_kernel.csv` |
| Row-bitwise batch invariance | - | 128/128 rows equal their `B=1` result in every config | `results/kernel_invariance.json` |
| Tail mask with NaN/Inf padding | - | bitwise clean, tail rows stay zero | `results/kernel_invariance.json` |
| Top-k expert flip rate under router-noise sweep | **100%** at `noise_std` 1e-4 . 1e-2, **96.875%** at 1e-1 | **0.0%** at every noise level | `results/flip_rate_curve.csv` |
| Zero-weight expert rate (buggy path) | **25%** | - | `results/flip_rate_curve.csv` |
| 10-step BF16 in-place weight sync | `bitwise_equal = false`, ULP p50 16,384 / p95 31,132 / p99 32,444 / **max 32,768** | out-of-place FP32-master cast: `bitwise_equal = true`, **0 ULP** at all quantiles | `results/conversion_drift.json` |
| `float8_e4m3fn` round-trip | max abs error **0.03125** | - | `results/conversion_drift.json` |
| `ChunkedRouterReplay` residual KL drift | KL **0.05627**, max logit diff **2.6300**, routing mismatch 100% | KL **2.01e-6**, max logit diff **0.00654** | `results/replay_kl_drift.json` |

## 0. CUDA invariant router kernel - `results/kernel_invariance.json`, `results/bench_router_kernel.csv`

`csrc/invariant_router.cu` + `csrc/bindings.cpp` + `src/p1_moe/cuda_router.py` implement the
router as one fused CTA-per-row kernel with two modes:

- `sigmoid`: `score = FP32 sigmoid(logit)`, selection key `score + bias`, weights are the
  selected unbiased scores divided by their sum in top-k slot order.
- `softmax`: selection key is the raw FP32 logit, weights are a selected-logit FP32 softmax
  (subtract top logit, exp, sum), matching `bytedance/Invariant-kernel`'s `routing.py` contract.

Selection is descending key with lower expert id winning exact ties. Each row is reduced by a
fixed tree in shared memory; no cross-row reads, and rows `>= num_valid_rows` are not launched,
so padding cannot leak. Host checks reject bad shapes/dtypes/top_k, and the preallocated entry
point (`route_cuda_out`) skips per-call allocations.

### Invariance audit (8 configs = 2 modes x 4 shapes, `B = 128` rows)

| Config (experts, top-k) | Indices match reference | Max weight abs diff | Every row bitwise batch-invariant | Tail mask clean |
|---|---|---|---|---|
| sigmoid (64, 8) | True | 2.98e-08 | True | True |
| sigmoid (128, 8) | True | 2.98e-08 | True | True |
| sigmoid (256, 8) | True | 2.98e-08 | True | True |
| sigmoid (512, 10) | True | 1.49e-08 | True | True |
| softmax (64, 8) | True | 5.96e-08 | True | True |
| softmax (128, 8) | True | 5.96e-08 | True | True |
| softmax (256, 8) | True | 2.98e-08 | True | True |
| softmax (512, 10) | True | 5.96e-08 | True | True |

The batch-invariance check runs all 128 rows once as a batch and once per row at `B = 1` and
compares indices with `torch.equal` and weights as raw `int32` bit patterns. Tail masking
fills rows `>= valid` with NaN/Inf, calls the kernel with `num_valid_rows`, and checks the valid
prefix is bit-identical to a clean run and the tail is zero.

### Latency (median p50 across `B in {1, 7, 16, 64, 128}`, CUDA events, 30 outer x 20 inner calls)

| Mode | Shape | torch reference | CUDA alloc | CUDA prealloc |
|---|---|---|---|---|
| sigmoid | (64, 8) | 1.0994 ms | 0.2301 ms | 0.0757 ms |
| sigmoid | (128, 8) | 1.2076 ms | 0.2241 ms | 0.0773 ms |
| sigmoid | (256, 8) | 1.1460 ms | 0.2259 ms | 0.0662 ms |
| sigmoid | (512, 10) | 1.1787 ms | 0.1744 ms | 0.0762 ms |
| softmax | (64, 8) | 1.0867 ms | 0.2374 ms | 0.0922 ms |
| softmax | (128, 8) | 1.1188 ms | 0.2363 ms | 0.0961 ms |
| softmax | (256, 8) | 1.1199 ms | 0.2359 ms | 0.0958 ms |
| softmax | (512, 10) | 1.1099 ms | 0.2295 ms | 0.0912 ms |

Across all 40 batch/shape cells, the preallocated kernel is 12.3-21.6x (sigmoid) and
10.6-24.5x (softmax) faster than the PyTorch reference; the allocating entry point is
4.0-10.0x and 4.4-9.4x. Per-call timings are from a laptop GPU so treat absolute milliseconds
as tier-local; the parity and invariance assertions are exact.

## 1. Router parity benchmark - `results/bench_router_parity.csv` (local-4050)

`num_experts = 64`, `top_k = 8`, BF16 logits, bias `U(0, 0.01)`; `row0_idx_equal` and
`row0_w_equal` are `True` with `max_abs_diff = 0.0` on all rows. Reference routing is computed
on the `B = 1` slice, so the sweep doubles as a row-prefix batch-invariance check.

| impl | batch | p50 ms | p95 ms | max ms | peak VRAM MB |
|---|---|---|---|---|---|
| baseline_bf16 | 1 | 0.7942 | 0.8531 | 0.8638 | 0.009 |
| baseline_bf16 | 7 | 0.6142 | 0.7800 | 0.7855 | 0.011 |
| baseline_bf16 | 16 | 0.7216 | 0.8312 | 0.8749 | 0.016 |
| invariant_route_vectorized | 1 | 1.1685 | 1.2438 | 1.2480 | 0.016 |
| invariant_route_vectorized | 7 | 1.1013 | 1.2993 | 1.3969 | 0.018 |
| invariant_route_vectorized | 16 | 1.1991 | 1.3396 | 1.3940 | 0.031 |

The PyTorch reference path is slower than the BF16 baseline because it upcasts to FP32 and uses
a stable argsort; the fused CUDA kernel above is the fast invariant path. Against the original
Python row-loop in `docs/RCA_ROUTER_REPLAY_KL.md` (36.1748 ms p50 at B=16), the vectorized path
is ~30x faster.

## 2. Flip-rate curve - `results/flip_rate_curve.csv`

Setup: `trials = 20`, `batch_size = 16`, `num_experts = 64`, `top_k = 8`.

| noise_std | buggy_flip_rate | invariant_flip_rate | zero_weight_rate_buggy | peak VRAM MB |
|---|---|---|---|---|
| 1e-4 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-3 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-2 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-1 | 0.96875 | 0.0 | 0.25 | 0.035 |

## 3. 10-step weight-sync conversion drift - `results/conversion_drift.json`

- `steps = 10`, `peak_vram_mb = 37.13`
- In-place BF16 overwrite: `in_place_bitwise_equal = false`,
  `in_place_ulp = {p50: 16384, p95: 31132, p99: 32444, max: 32768}`
- Immutable FP32 master + out-of-place cast: `out_of_place_bitwise_equal = true`,
  `out_of_place_ulp` all zero
- `float8_e4m3fn`: `fp8_max_abs_err = 0.03125`,
  `fp8_ulp = {p50: 265240, p95: 503552, p99: 588448, max: 981467136}`

## 4. `ChunkedRouterReplay` residual KL - `results/replay_kl_drift.json`

| metric | no replay | with replay |
|---|---|---|
| KL | 0.05627 | 2.01e-6 |
| max logit diff | 2.6300 | 0.00654 |

Root cause and the three fixes are written up in `docs/RCA_ROUTER_REPLAY_KL.md`.

## AIKosh 5 GB tier

`results/aikosh_5g/` holds the same CSV/JSON bundles plus `p1_moe.log` from the earlier A100 MIG
run. Flip-rate and conversion-drift files are identical to the local tier; parity timings from
that run are in the log. The CUDA kernel benchmark here was run locally on the RTX 4050.

## Reproduce

```powershell
.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m p1_moe.bench
```

The CUDA extension JIT-builds on first use via `torch.utils.cpp_extension` (needs `ninja`, nvcc,
and MSVC on Windows or g++ on Linux); `cuda_router.py` adds VS BuildTools to `PATH` if `cl.exe`
is not discoverable.

## Artifacts

- `results/` - CSV/JSON evidence for the tables above
- `results/figures/` - plots (`p1_flip_rate_and_kl`, `p1_conversion_drift_ulp`, `p1_router_parity_latency`)
- `docs/RCA_ROUTER_REPLAY_KL.md` - root-cause analysis of router-replay KL drift
- `docs/SPEC.md` - invariants, contract, and current implementation status
