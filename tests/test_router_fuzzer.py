"""Tests for Module A: Router precision & logit -20 fuzzer."""

from __future__ import annotations

import torch

from p1_moe.invariant_router import invariant_route
from p1_moe.router_fuzzer import (
    fuzz_router_parity,
    route_buggy_bf16,
    sigmoid_tanh_bf16,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_tanh_sigmoid_zeroes_at_minus_20() -> None:
    dev = _device()
    logits = torch.tensor([-20.0, -25.0], dtype=torch.float32, device=dev)
    buggy = sigmoid_tanh_bf16(logits)
    assert torch.all(buggy == 0.0)


def test_bf16_bias_rounding_flip_witness() -> None:
    dev = _device()
    logits = torch.tensor(
        [[0.99654835, 1.00627327, 1.00571537, 0.99714535, 1.00037646, 0.98969787]],
        dtype=torch.float32,
        device=dev,
    )
    bias = torch.tensor(
        [0.50450325, 0.50843483, 0.50912160, 0.50199890, 0.50209141, 0.50562835],
        dtype=torch.float32,
        device=dev,
    )
    ref_idx, _ = invariant_route(logits, bias, k=1)
    bug_idx, _ = route_buggy_bf16(logits, bias, top_k=1)
    assert not torch.equal(ref_idx, bug_idx)


def test_fuzzer_catches_flips_and_zero_weights() -> None:
    report = fuzz_router_parity(batch_size=16, num_experts=64, top_k=8, trials=20, noise_std=0.01, seed=42)
    assert report.buggy_flip_rate > 0.0
    assert report.invariant_flip_rate == 0.0
    assert report.zero_weight_rate_buggy > 0.0
    assert report.peak_vram_mb < 4800.0
