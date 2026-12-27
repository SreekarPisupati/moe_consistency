
// Fused invariant MoE router kernel (1 thread per token row for small E, or 1 block per row).
// Designed for Linux nvcc + compute-sanitizer (aikosh-5g / aikosh-20g) and Windows (once MSVC is installed).
//
// Invariants:
//   1. FP32 exp-sigmoid: 1.0f / (1.0f + expf(-x)) avoids BF16 tanh cancellation around -20.
//   2. Deterministic tie-break: higher biased score wins; exact ties pick lower expert index.
//   3. Zero cross-row interaction: each row b < num_valid_rows is computed independently.
//   4. Tail masking: if (row >= num_valid_rows) return immediately before touching logits.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float sigmoid_fp32_safe(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

extern "C" __global__ void invariant_router_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,  // [B_buf, E]
    const float* __restrict__ bias,            // [E]
    int64_t* __restrict__ out_idx,             // [B_buf, k]
    float* __restrict__ out_w,                 // [B_buf, k]
    int num_valid_rows,
    int num_experts,
    int top_k
) {
    int row = blockIdx.x;
    if (row >= num_valid_rows) return;
    if (threadIdx.x != 0) return;  // Minimal reference kernel: 1 active thread/row => fixed order.

    const __nv_bfloat16* row_logits = logits + static_cast<size_t>(row) * num_experts;
    int64_t* row_idx = out_idx + static_cast<size_t>(row) * top_k;
    float* row_w = out_w + static_cast<size_t>(row) * top_k;

    // Selection loop over top_k using strict lower-index tie-breaking.
    // Tracks already-selected experts via a simple linear check (valid for small k <= 16).
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        float best_biased = -INFINITY;
        float best_score = 0.0f;
        int best_e = 0;

        for (int e = 0; e < num_experts; ++e) {
            bool used = false;
            for (int prev = 0; prev < slot; ++prev) {
                if (row_idx[prev] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;

            float s = sigmoid_fp32_safe(__bfloat162float(row_logits[e]));
            float b = s + bias[e];
            // Strictly greater keeps the lower expert index on exact ties.
            if (b > best_biased) {
                best_biased = b;
                best_score = s;
                best_e = e;
            }
        }
        row_idx[slot] = static_cast<int64_t>(best_e);
        row_w[slot] = best_score;
        total += best_score;
    }

    float denom = fmaxf(total, 1e-30f);
    for (int slot = 0; slot < top_k; ++slot) {
        row_w[slot] /= denom;
    }
}
