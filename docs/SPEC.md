# P1 - Invariant MoE Router Contract

## What the router does (per token row)

Inputs: `logits [B, E]` in BF16/FP16/FP32, optional `bias [E]` in FP32, `k` experts, and an
optional `num_valid_rows` prefix.

Two arithmetic contracts are implemented and tested:

- **sigmoid** (DeepSeek/FlashInfer style)
  1. `score = FP32 sigmoid(logit)` using the numerically safe exp form (no BF16 tanh).
  2. Selection key = `score + bias`; pick top `k` descending, exact ties to the lower expert id.
  3. Output weights = unbiased selected scores normalized by their sum in FP32, top-k slot order.
- **softmax** (ordered top-k contract from `bytedance/Invariant-kernel` `routing.py`)
  1. Rank raw FP32 logits descending, exact ties to the lower expert id.
  2. Output weights = FP32 softmax over the selected logits (subtract top logit, exp, sum).

## Invariants that must always hold

1. **No `-20` zeroing:** a logit of `-20.0` keeps a tiny positive sigmoid (`~2.06e-9`).
2. **Deterministic tie-breaking:** exact ties always pick the smaller expert id.
3. **Row-bitwise batch invariance:** a row computed at `B = 1` and inside any batch produces
   identical indices and identical weight bit patterns.
4. **No padding leakage:** rows `>= num_valid_rows` are never read; outputs for those rows stay
   zero even if their buffer holds NaN/Inf.
5. **Memory cap:** local runs stay under `4800 MB` on the RTX 4050.

## Implementation status

- **Reference (PyTorch):** `src/p1_moe/invariant_router.py` - `invariant_route` (sigmoid) and
  `ordered_topk_softmax` (softmax).
- **CUDA kernel:** `csrc/invariant_router.cu` + `csrc/bindings.cpp` + `src/p1_moe/cuda_router.py`.
  One CTA per valid row, fixed shared-memory tree reduction per top-k slot, no cross-row reads.
  JIT-builds through `torch.utils.cpp_extension` on Windows (MSVC BuildTools + nvcc) and Linux.
  Two entry points: allocating (`invariant_route_cuda`) and preallocated
  (`invariant_route_cuda_out` / `route_cuda_out`).
- **Tests:** `tests/test_cuda_router.py` covers reference parity across shapes/dtypes, tie-break,
  `-20` positivity, per-row bitwise batch invariance, NaN/Inf tail masking, and empty valid rows.
- **Benchmark:** `src/p1_moe/kernel_bench.py` writes `results/bench_router_kernel.csv` and
  `results/kernel_invariance.json`; results are summarized in `REPORT.md`.

## Scope note

This is a standalone harness and contract testbed. It does not patch Megatron-Core, FlashInfer,
or vLLM; those integrations would consume the same contract and kernel interface.
