#include <torch/extension.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> invariant_route_cuda(
    const at::Tensor& logits,
    const at::Tensor& bias,
    int64_t top_k,
    bool softmax_mode,
    int64_t num_valid_rows);

void invariant_route_cuda_out(
    const at::Tensor& logits,
    const at::Tensor& bias,
    at::Tensor& out_idx,
    at::Tensor& out_w,
    int64_t top_k,
    bool softmax_mode,
    int64_t num_valid_rows);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("invariant_route_cuda", &invariant_route_cuda,
          "Deterministic invariant MoE router (CUDA)",
          py::arg("logits"), py::arg("bias"), py::arg("top_k"),
          py::arg("softmax_mode") = false, py::arg("num_valid_rows") = -1);
    m.def("invariant_route_cuda_out", &invariant_route_cuda_out,
          "Deterministic invariant MoE router into preallocated outputs (CUDA)",
          py::arg("logits"), py::arg("bias"), py::arg("out_idx"), py::arg("out_w"),
          py::arg("top_k"), py::arg("softmax_mode") = false, py::arg("num_valid_rows") = -1);
}
