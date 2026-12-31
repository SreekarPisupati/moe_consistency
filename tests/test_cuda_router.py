"""CUDA invariant-router contract tests: parity, tie-break, batch invariance, tail mask."""

from __future__ import annotations

import pytest
import torch

from p1_moe.cuda_router import load_router_extension, route_cuda
from p1_moe.invariant_router import invariant_route, ordered_topk_softmax


@pytest.fixture(scope="module", autouse=True)
def _require_cuda_router():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    ext = load_router_extension()
    if ext is None:
        pytest.fail("CUDA router extension failed to build")


def _inputs(rows: int, experts: int, seed: int, dtype=torch.bfloat16):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(rows, experts, generator=gen, dtype=torch.float32).to(device="cuda", dtype=dtype)
    bias = (torch.rand(experts, generator=gen, dtype=torch.float32) * 0.01).cuda()
    return logits, bias


@pytest.mark.parametrize("experts,k", [(8, 2), (64, 8), (128, 8), (256, 8), (512, 10)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_sigmoid_matches_reference(experts: int, k: int, dtype: torch.dtype) -> None:
    logits, bias = _inputs(32, experts, seed=experts + k, dtype=dtype)
    ref_idx, ref_w = invariant_route(logits, bias, k)
    idx, w = route_cuda(logits, bias, k, mode="sigmoid")
    assert torch.equal(idx, ref_idx)
    assert torch.allclose(w, ref_w, atol=2e-6, rtol=1e-5)
    assert torch.allclose(w.sum(dim=-1), torch.ones(32, device="cuda"), atol=1e-5)


@pytest.mark.parametrize("experts,k", [(8, 2), (64, 8), (128, 8), (256, 8), (512, 10)])
def test_cuda_softmax_matches_invariant_kernel_contract(experts: int, k: int) -> None:
    logits, _ = _inputs(32, experts, seed=experts * 3 + k)
    ref_idx, ref_w = ordered_topk_softmax(logits, k)
    idx, w = route_cuda(logits, None, k, mode="softmax")
    assert torch.equal(idx, ref_idx)
    assert torch.allclose(w, ref_w, atol=2e-6, rtol=1e-5)


def test_cuda_exact_tie_breaks_lower_index_both_modes() -> None:
    logits = torch.full((4, 16), 0.5, dtype=torch.float32, device="cuda")
    bias = torch.zeros(16, dtype=torch.float32, device="cuda")
    idx_s, w_s = route_cuda(logits, bias, 4, mode="sigmoid")
    idx_m, w_m = route_cuda(logits, None, 4, mode="softmax")
    expected = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda").expand(4, 4)
    assert torch.equal(idx_s, expected)
    assert torch.equal(idx_m, expected)
    assert torch.allclose(w_s, torch.full_like(w_s, 0.25), atol=1e-6)
    assert torch.allclose(w_m, torch.full_like(w_m, 0.25), atol=1e-6)


def test_cuda_sigmoid_keeps_minus_20_positive() -> None:
    logits = torch.tensor([[1.0, 0.9, -20.0, 0.2]], dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(4, dtype=torch.float32, device="cuda")
    idx, w = route_cuda(logits, bias, 4, mode="sigmoid")
    pos = (idx[0] == 2).nonzero(as_tuple=True)[0].item()
    assert w[0, pos].item() > 0.0
    assert torch.isclose(w.sum(), torch.tensor(1.0, device="cuda"), atol=1e-6)


@pytest.mark.parametrize("mode", ["sigmoid", "softmax"])
def test_cuda_batch_invariance_is_bitwise_for_every_row(mode: str) -> None:
    rows, experts, k = 64, 256, 8
    logits, bias = _inputs(rows, experts, seed=99)
    batch_idx, batch_w = route_cuda(logits, bias if mode == "sigmoid" else None, k, mode=mode)
    # Each row computed alone must be bitwise identical to its batched result.
    for r in range(rows):
        single_idx, single_w = route_cuda(
            logits[r : r + 1], bias if mode == "sigmoid" else None, k, mode=mode
        )
        assert torch.equal(single_idx[0], batch_idx[r])
        assert torch.equal(single_w[0].view(torch.int32), batch_w[r].view(torch.int32))


@pytest.mark.parametrize("mode", ["sigmoid", "softmax"])
def test_cuda_tail_padding_garbage_never_leaks(mode: str) -> None:
    valid_rows, buffer_rows, experts, k = 130, 256, 128, 8
    gen = torch.Generator(device="cpu").manual_seed(7)
    real = torch.randn(valid_rows, experts, generator=gen, dtype=torch.bfloat16).cuda()
    buf = torch.full((buffer_rows, experts), float("nan"), dtype=torch.bfloat16, device="cuda")
    buf[valid_rows::2] = float("inf")
    buf[:valid_rows] = real
    bias = (torch.rand(experts, generator=gen, dtype=torch.float32) * 0.01).cuda()
    bias_arg = bias if mode == "sigmoid" else None
    ref_idx, ref_w = route_cuda(real, bias_arg, k, mode=mode)
    buf_idx, buf_w = route_cuda(buf, bias_arg, k, mode=mode, num_valid_rows=valid_rows)
    assert torch.equal(buf_idx[:valid_rows], ref_idx)
    assert torch.equal(buf_w[:valid_rows].view(torch.int32), ref_w.view(torch.int32))
    assert not torch.isnan(buf_w[:valid_rows]).any()
    assert (buf_w[valid_rows:] == 0).all()
    assert (buf_idx[valid_rows:] == 0).all()


def test_cuda_empty_valid_rows_and_zero_tail() -> None:
    logits = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(64, dtype=torch.float32, device="cuda")
    idx, w = route_cuda(logits, bias, 8, mode="sigmoid", num_valid_rows=0)
    assert idx.shape == (16, 8) and w.shape == (16, 8)
    assert (idx == 0).all() and (w == 0).all()
    idx2, w2 = route_cuda(logits, bias, 8, mode="sigmoid", num_valid_rows=5)
    assert (idx2[5:] == 0).all() and (w2[5:] == 0).all()
    assert torch.allclose(w2[:5].sum(dim=-1), torch.ones(5, device="cuda"), atol=1e-5)
