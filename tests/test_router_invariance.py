"""Step 1 TDD tests: Invariant MoE router contract (fail before implementation)."""

from __future__ import annotations

import torch

from p1_moe.invariant_router import invariant_route


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_sigmoid_does_not_zero_at_minus_20() -> None:
    dev = _device()
    logits = torch.tensor([[1.0, 0.9, -20.0, 0.2]], dtype=torch.bfloat16, device=dev)
    bias = torch.zeros(4, dtype=torch.float32, device=dev)
    idx, w = invariant_route(logits, bias, k=4)
    # Find the slot for expert 2 (logit = -20.0)
    pos = (idx[0] == 2).nonzero(as_tuple=True)[0].item()
    assert w[0, pos].item() > 0.0
    assert torch.isclose(w[0].sum(), torch.tensor(1.0, device=dev), atol=1e-6)


def test_bias_picks_winner_but_is_dropped_from_weights() -> None:
    dev = _device()
    logits = torch.tensor([[1.0, 0.9, -20.0, 0.2]], dtype=torch.float32, device=dev)
    bias = torch.tensor([0.0, 0.05, 0.0, 0.0], dtype=torch.float32, device=dev)
    idx, w = invariant_route(logits, bias, k=2)
    assert idx[0].tolist() == [1, 0]
    # Unbiased sigmoid weights: sigmoid(0.9)/(s0+s1) ~= 0.4930, sigmoid(1.0)/(s0+s1) ~= 0.5070
    assert torch.allclose(w[0], torch.tensor([0.4930, 0.5070], device=dev), atol=1e-3)


def test_exact_tie_breaks_to_lower_expert_index() -> None:
    dev = _device()
    logits = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32, device=dev)
    bias = torch.zeros(4, dtype=torch.float32, device=dev)
    idx, _ = invariant_route(logits, bias, k=2)
    assert idx[0].tolist() == [0, 1]


def test_batch_invariance_row0_across_batch_sizes() -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(0)
    logits_16 = torch.randn(16, 64, generator=gen, dtype=torch.bfloat16).to(dev)
    bias = (torch.rand(64, generator=gen, dtype=torch.float32) * 0.01).to(dev)

    idx_1, w_1 = invariant_route(logits_16[:1], bias, k=8)
    for b in (7, 16):
        idx_b, w_b = invariant_route(logits_16[:b], bias, k=8)
        assert torch.equal(idx_1[0], idx_b[0])
        assert torch.equal(w_1[0], w_b[0])


def test_tail_padding_garbage_does_not_leak() -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(42)
    valid_b = 130
    buf = torch.full((256, 64), float("nan"), dtype=torch.float32, device=dev)
    buf[valid_b::2] = float("inf")
    real = torch.randn(valid_b, 64, generator=gen, dtype=torch.float32).to(dev)
    buf[:valid_b] = real
    bias = torch.zeros(64, dtype=torch.float32, device=dev)

    idx_ref, w_ref = invariant_route(real, bias, k=8)
    idx_buf, w_buf = invariant_route(buf, bias, k=8, num_valid_rows=valid_b)
    assert torch.equal(idx_ref, idx_buf[:valid_b])
    assert torch.equal(w_ref, w_buf[:valid_b])
    assert not torch.isnan(w_buf[:valid_b]).any()
    assert not torch.isinf(w_buf[:valid_b]).any()
