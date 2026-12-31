// Fused per-row invariant MoE router kernels.
//
// Contract (see docs/ARITHMETIC_CONTRACT.md):
//   * sigmoid mode: score = FP32 exp-form sigmoid(logit); selection key = score + bias;
//     weights = unbiased selected scores normalised in top-k slot order.
//   * softmax mode: selection key = FP32 logit; weights = softmax over the selected
//     logits in top-k slot order (matches the ordered top-k contract used by
//     bytedance/Invariant-kernel's routing.py).
//   * Selection is descending key with lower expert id winning exact ties.
//   * One CTA per valid token row. No row ever reads another row, so outputs are
//     bitwise identical for a token regardless of batch size or trailing rows.
//   * Rows >= num_valid_rows are never launched/read, so poisoned padding cannot leak.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {

constexpr int kBlockThreads = 128;

__device__ __forceinline__ float sigmoid_fp32_safe(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

template <typename T>
__device__ __forceinline__ float load_float(const T* ptr) {
    return static_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float load_float<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return __bfloat162float(*ptr);
}

template <>
__device__ __forceinline__ float load_float<__half>(const __half* ptr) {
    return __half2float(*ptr);
}

// Deterministic max-reduction comparator: larger key wins; exact ties pick lower expert id.
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <typename T, bool kSoftmax>
__global__ void invariant_router_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    int num_experts,
    int top_k) {
    extern __shared__ float smem[];
    float* s_score = smem;
    float* s_key = s_score + num_experts;
    float* s_reduce_val = s_key + num_experts;
    int* s_reduce_idx = reinterpret_cast<int*>(s_reduce_val + kBlockThreads);
    float* s_sel_score = reinterpret_cast<float*>(s_reduce_idx + kBlockThreads);
    int* s_sel_idx = reinterpret_cast<int*>(s_sel_score + top_k);

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_off = static_cast<int64_t>(row) * num_experts;

    for (int e = tid; e < num_experts; e += kBlockThreads) {
        const float x = load_float<T>(logits + row_off + e);
        float score;
        if constexpr (kSoftmax) {
            score = x;
        } else {
            score = sigmoid_fp32_safe(x);
        }
        float key = score;
        if constexpr (!kSoftmax) {
            key = score + bias[e];
        }
        if (isnan(score)) score = -INFINITY;
        if (isnan(key)) key = -INFINITY;
        s_score[e] = score;
        s_key[e] = key;
    }
    __syncthreads();

    // Deterministic top-k: fixed CTA tree reduction each slot, then mask winner.
    for (int slot = 0; slot < top_k; ++slot) {
        float best_v = -INFINITY;
        int best_i = num_experts;
        for (int e = tid; e < num_experts; e += kBlockThreads) {
            const float v = s_key[e];
            if (better(v, e, best_v, best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        s_reduce_val[tid] = best_v;
        s_reduce_idx[tid] = best_i;
        __syncthreads();
        for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float va = s_reduce_val[tid];
                const int ia = s_reduce_idx[tid];
                const float vb = s_reduce_val[tid + stride];
                const int ib = s_reduce_idx[tid + stride];
                if (better(vb, ib, va, ia)) {
                    s_reduce_val[tid] = vb;
                    s_reduce_idx[tid] = ib;
                }
            }
            __syncthreads();
        }
        const int winner = s_reduce_idx[0];
        s_sel_idx[slot] = winner;
        s_sel_score[slot] = s_score[winner];
        s_key[winner] = -INFINITY;
        __syncthreads();
    }

    if (tid == 0) {
        float weights[64];  // top_k <= 64 checked on host
        if constexpr (kSoftmax) {
            const float max_score = s_sel_score[0];
            float total = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                weights[j] = expf(s_sel_score[j] - max_score);
                total += weights[j];
            }
            const float inv = 1.0f / total;
            for (int j = 0; j < top_k; ++j) {
                weights[j] *= inv;
            }
        } else {
            float total = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                weights[j] = s_sel_score[j];
                total += weights[j];
            }
            const float denom = fmaxf(total, 1e-30f);
            for (int j = 0; j < top_k; ++j) {
                weights[j] /= denom;
            }
        }
        int64_t* row_idx = out_idx + static_cast<int64_t>(row) * top_k;
        float* row_w = out_w + static_cast<int64_t>(row) * top_k;
        for (int j = 0; j < top_k; ++j) {
            row_idx[j] = static_cast<int64_t>(s_sel_idx[j]);
            row_w[j] = weights[j];
        }
    }
}

template <typename T>
void launch_router(
    const at::Tensor& logits,
    const at::Tensor& bias,
    at::Tensor& out_idx,
    at::Tensor& out_w,
    int64_t num_valid_rows,
    int64_t top_k,
    bool softmax_mode) {
    const int num_experts = static_cast<int>(logits.size(1));
    const int64_t shared_bytes =
        (2LL * num_experts + 2LL * kBlockThreads + 2LL * top_k) * sizeof(float);
    const T* logits_ptr = reinterpret_cast<const T*>(logits.data_ptr());
    const float* bias_ptr = softmax_mode ? nullptr : bias.data_ptr<float>();
    int64_t* out_idx_ptr = out_idx.data_ptr<int64_t>();
    float* out_w_ptr = out_w.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();
    if (softmax_mode) {
        invariant_router_kernel<T, true><<<static_cast<unsigned int>(num_valid_rows), kBlockThreads,
                                          static_cast<size_t>(shared_bytes), stream>>>(
            logits_ptr, bias_ptr, out_idx_ptr, out_w_ptr, num_experts, static_cast<int>(top_k));
    } else {
        invariant_router_kernel<T, false><<<static_cast<unsigned int>(num_valid_rows), kBlockThreads,
                                           static_cast<size_t>(shared_bytes), stream>>>(
            logits_ptr, bias_ptr, out_idx_ptr, out_w_ptr, num_experts, static_cast<int>(top_k));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace


void invariant_route_cuda_out(
    const at::Tensor& logits,
    const at::Tensor& bias,
    at::Tensor& out_idx,
    at::Tensor& out_w,
    int64_t top_k,
    bool softmax_mode,
    int64_t num_valid_rows) {
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(logits.dim() == 2, "logits must be [B, E]");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
    const int64_t total_rows = logits.size(0);
    const int64_t num_experts = logits.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= num_experts, "top_k out of range");
    TORCH_CHECK(top_k <= 64, "top_k > 64 is not supported by this kernel");
    if (num_valid_rows < 0) num_valid_rows = total_rows;
    TORCH_CHECK(num_valid_rows >= 0 && num_valid_rows <= total_rows,
                "num_valid_rows out of range");
    TORCH_CHECK(out_idx.is_cuda() && out_idx.scalar_type() == at::kLong &&
                    out_idx.is_contiguous() && out_idx.sizes() == at::IntArrayRef({total_rows, top_k}),
                "out_idx must be contiguous int64 CUDA tensor [B, k]");
    TORCH_CHECK(out_w.is_cuda() && out_w.scalar_type() == at::kFloat &&
                    out_w.is_contiguous() && out_w.sizes() == at::IntArrayRef({total_rows, top_k}),
                "out_w must be contiguous float32 CUDA tensor [B, k]");
    if (!softmax_mode) {
        TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat &&
                        bias.is_contiguous() && bias.numel() == num_experts,
                    "sigmoid mode requires contiguous float32 CUDA bias of shape [E]");
    }
    if (num_valid_rows < total_rows) {
        out_idx.slice(0, num_valid_rows, total_rows).zero_();
        out_w.slice(0, num_valid_rows, total_rows).zero_();
    }
    if (num_valid_rows == 0) return;

    switch (logits.scalar_type()) {
        case at::kBFloat16:
            launch_router<__nv_bfloat16>(logits, bias, out_idx, out_w, num_valid_rows, top_k,
                                         softmax_mode);
            break;
        case at::kFloat:
            launch_router<float>(logits, bias, out_idx, out_w, num_valid_rows, top_k,
                                 softmax_mode);
            break;
        case at::kHalf:
            launch_router<__half>(logits, bias, out_idx, out_w, num_valid_rows, top_k,
                                  softmax_mode);
            break;
        default:
            TORCH_CHECK(false, "logits must be bfloat16, float16, or float32");
    }
}

std::tuple<at::Tensor, at::Tensor> invariant_route_cuda(
    const at::Tensor& logits,
    const at::Tensor& bias,
    int64_t top_k,
    bool softmax_mode,
    int64_t num_valid_rows) {
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(logits.dim() == 2, "logits must be [B, E]");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
    const int64_t total_rows = logits.size(0);
    const int64_t num_experts = logits.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= num_experts, "top_k out of range");
    TORCH_CHECK(top_k <= 64, "top_k > 64 is not supported by this kernel");
    if (num_valid_rows < 0) num_valid_rows = total_rows;
    TORCH_CHECK(num_valid_rows >= 0 && num_valid_rows <= total_rows,
                "num_valid_rows out of range");
    if (!softmax_mode) {
        TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat &&
                        bias.is_contiguous() && bias.numel() == num_experts,
                    "sigmoid mode requires contiguous float32 CUDA bias of shape [E]");
    }

    auto out_idx = at::zeros({total_rows, top_k}, logits.options().dtype(at::kLong));
    auto out_w = at::zeros({total_rows, top_k}, logits.options().dtype(at::kFloat));
    if (num_valid_rows == 0) {
        return {out_idx, out_w};
    }

    const at::Tensor bias_c = bias;
    switch (logits.scalar_type()) {
        case at::kBFloat16:
            launch_router<__nv_bfloat16>(logits, bias_c, out_idx, out_w, num_valid_rows, top_k,
                                         softmax_mode);
            break;
        case at::kFloat:
            launch_router<float>(logits, bias_c, out_idx, out_w, num_valid_rows, top_k,
                                 softmax_mode);
            break;
        case at::kHalf:
            launch_router<__half>(logits, bias_c, out_idx, out_w, num_valid_rows, top_k,
                                  softmax_mode);
            break;
        default:
            TORCH_CHECK(false, "logits must be bfloat16, float16, or float32");
    }
    return {out_idx, out_w};
}
