# P1 Measured Report — MoE Bitwise & Router Consistency

**Tiers:** primary `local-4050` (NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB, SM 8.9, `torch 2.11.0+cu128`);
secondary `aikosh-5g` (NVIDIA A100 MIG 5 GB). Every number below is copied from the
CSV/JSON files under `results/`.

## Headline results

| Finding | Buggy / baseline | Fixed / invariant | Evidence |
|---|---|---|---|
| Top-k expert flip rate under router-noise sweep | **100%** at `noise_std` 1e-4 … 1e-2, **96.875%** at 1e-1 | **0.0%** at every noise level | `results/flip_rate_curve.csv` |
| Zero-weight expert rate (buggy path) | **25%** | — | `results/flip_rate_curve.csv` |
| 10-step BF16 in-place weight sync | `bitwise_equal = false`, ULP p50 16,384 / p95 31,132 / p99 32,444 / **max 32,768** | out-of-place FP32-master cast: `bitwise_equal = true`, **0 ULP** at all quantiles | `results/conversion_drift.json` |
| `float8_e4m3fn` round-trip | max abs error **0.03125** | — | `results/conversion_drift.json` |
| `ChunkedRouterReplay` residual KL drift | KL **0.05627**, max logit diff **2.6300**, routing mismatch 100% | KL **2.01e-6**, max logit diff **0.00654** | `results/replay_kl_drift.json` |

## 1. Router parity benchmark — `results/bench_router_parity.csv` (local-4050)

`num_experts = 64`, `top_k = 8`, BF16 logits, bias `U(0, 0.01)`; `row0_idx_equal` and `row0_w_equal` are `True`
with `max_abs_diff = 0.0` on all rows. Reference routing is computed on the `B = 1` slice, i.e. the sweep is
also a row-prefix batch-invariance check.

| impl | batch | p50 ms | p95 ms | max ms | peak VRAM MB |
|---|---|---|---|---|---|
| baseline_bf16 | 1 | 0.1303 | 0.3857 | 0.5315 | 0.009 |
| baseline_bf16 | 7 | 0.1300 | 0.1668 | 0.3011 | 0.011 |
| baseline_bf16 | 16 | 0.1631 | 0.2120 | 0.2388 | 0.016 |
| invariant_route_vectorized | 1 | 0.2518 | 0.3359 | 0.4035 | 0.016 |
| invariant_route_vectorized | 7 | 0.2222 | 0.2827 | 0.4709 | 0.018 |
| invariant_route_vectorized | 16 | 0.2324 | 0.3400 | 0.6831 | 0.031 |

Per `docs/RCA_ROUTER_REPLAY_KL.md`: the vectorized `invariant_route` is **155.7x** faster than the
original Python row-loop implementation (`36.1748 ms` p50 at B=16 -> `0.2324 ms`).

## 2. Flip-rate curve — `results/flip_rate_curve.csv`

Setup: `trials = 20`, `batch_size = 16`, `num_experts = 64`, `top_k = 8`.

| noise_std | buggy_flip_rate | invariant_flip_rate | zero_weight_rate_buggy | peak VRAM MB |
|---|---|---|---|---|
| 1e-4 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-3 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-2 | 1.0 | 0.0 | 0.25 | 0.035 |
| 1e-1 | 0.96875 | 0.0 | 0.25 | 0.035 |

## 3. 10-step weight-sync conversion drift — `results/conversion_drift.json`

- `steps = 10`, `peak_vram_mb = 37.13`
- In-place BF16 overwrite: `in_place_bitwise_equal = false`,
  `in_place_ulp = {p50: 16384, p95: 31132, p99: 32444, max: 32768}`
- Immutable FP32 master + out-of-place cast: `out_of_place_bitwise_equal = true`,
  `out_of_place_ulp` all zero
- `float8_e4m3fn`: `fp8_max_abs_err = 0.03125`,
  `fp8_ulp = {p50: 265240, p95: 503552, p99: 588448, max: 981467136}`

## 4. `ChunkedRouterReplay` residual KL — `results/replay_kl_drift.json`

| metric | no replay | with replay |
|---|---|---|
| KL | 0.05627 | 2.01e-6 |
| max logit diff | 2.6300 | 0.00654 |

Root cause and the three fixes are written up in `docs/RCA_ROUTER_REPLAY_KL.md`. Remaining
failure modes (BF16/FP8 GEMM + `lm_head` drift, CUDA router kernel guards) are listed there.

## AIKosh 5 GB tier

`results/aikosh_5g/` holds the same CSV/JSON bundles plus `p1_moe.log` from the A100 MIG 5 GB run.
The flip-rate and conversion-drift files are identical to the local tier; parity timings
(`baseline_bf16` p50 `0.1434 ms` at B=1, `invariant_route_vectorized` p50 `0.2314 ms` at B=16) are in the log.

## Reproduce

```powershell
.venv\Scripts\python.exe c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m p1_moe.bench
```

## Artifacts

- `results/` — CSV/JSON evidence for the tables above
- `results/figures/` — plots (`p1_flip_rate_and_kl`, `p1_conversion_drift_ulp`, `p1_router_parity_latency`)
- `docs/RCA_ROUTER_REPLAY_KL.md` — root-cause analysis of router-replay KL drift
- `docs/SPEC.md` — invariants and definitions under test
