# P1 — Step 1 Spec: Invariant MoE Router

## What This File Is For
A plain-English contract for both of us: **what we are building** and **what counts as passing**.

## What the Router Does (3 Steps per Token)
For each token, we have:
- `logits`: raw scores for each expert (e.g., 64 experts)
- `bias`: small balance adjustments (one per expert)
- `k`: how many experts the token picks (e.g., 8)

The router computes:
1. Turn each raw logit into a score between `0` and `1` using `FP32` **sigmoid**: `1 / (1 + e^-x)`.
2. Add each expert's `bias`, then pick the **top `k` expert numbers** (`topk_idx`).
3. Grab the *unbiased* sigmoid scores of those `k` winners, sum them in a fixed left-to-right order (`0..k-1`), and divide each by that sum (`topk_w`) so the weights add to `1.0`.

## The 5 Rules That Must Always Stay True ("Invariants")
1. **No `-20` zeroing:** Even if a logit is `-20.0`, its score stays a tiny positive number (`~2.06e-9`), never exact `0.0`.
2. **Consistent tie-breaking:** If two experts tie with the exact same score, the **smaller expert number** always wins.
3. **Batch invariance:** Running Token 0 alone (`B = 1`) vs. inside a batch of `7` or `16` gives the **exact same answer bit-for-bit**.
4. **No padding garbage leakage:** If a buffer holds `130` real tokens followed by `126` fake rows full of `NaN` or `+inf`, the fake rows never touch or corrupt the `130` real rows.
5. **Memory cap:** Peak GPU memory stays under `4800 MB` on your RTX 4050.

## Why Option B for Running Our Kernel
- Your Windows machine has `nvcc 12.9`, but no Visual Studio C++ (`cl.exe`), so Windows cannot compile `.cu` to a `.dll` yet.
- **Now (`local-4050`):** `src/p1_moe/invariant_router.py` runs the exact `FP32`-safe logic on your RTX 4050 so all 5 tests pass today.
- **Next (`aikosh-5g` Linux):** `csrc/invariant_router.cu` holds the real fused CUDA kernel, ready to compile with `gcc` + `nvcc` and check with `compute-sanitizer`.
