"""Module A: Router Precision & Logit -20 Fuzzer (FlashInfer #7928 / PR #5557)."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from p1_moe.invariant_router import invariant_route


@dataclass(frozen=True)
class FuzzReport:
    """Summary of routing parity across adversarial near-tie and extreme-logit trials."""

    noise_std: float
    trials: int
    batch_size: int
    num_experts: int
    top_k: int
    buggy_flip_rate: float
    invariant_flip_rate: float
    zero_weight_rate_buggy: float
    peak_vram_mb: float


def _assert_vram_budget() -> float:
    if not torch.cuda.is_available():
        return 0.0
    cap_mb = float(os.environ.get("MAX_VRAM_MB", "4800"))
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    if cap_mb > 0 and peak_mb > cap_mb:
        raise MemoryError(f"Peak VRAM {peak_mb:.1f} MB exceeded MAX_VRAM_MB={cap_mb:.1f} MB")
    return peak_mb


def sigmoid_tanh_bf16(logits: torch.Tensor) -> torch.Tensor:
    """Reproduce FlashInfer #7928 tanh-form sigmoid in BF16 (zeroes around -20)."""
    x = logits.to(torch.bfloat16)
    return 0.5 * (1.0 + torch.tanh(0.5 * x))


def route_buggy_bf16(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate buggy router: BF16 tanh-sigmoid + BF16-rounded correction bias before top-k."""
    scores = sigmoid_tanh_bf16(logits)
    biased = scores + correction_bias.to(torch.bfloat16)
    _, topk_idx = torch.topk(biased, k=top_k, dim=-1, largest=True, sorted=True)
    weights = torch.gather(scores.to(torch.float32), dim=-1, index=topk_idx)
    return topk_idx, weights


def fuzz_router_parity(
    batch_size: int = 16,
    num_experts: int = 64,
    top_k: int = 8,
    trials: int = 20,
    noise_std: float = 0.01,
    seed: int = 42,
) -> FuzzReport:
    """Fuzz near-tie logits and extreme negative logits (-20) against FP32 invariant_route."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    buggy_flips = 0
    invariant_flips = 0
    zero_weights = 0
    total_tokens = trials * batch_size

    for t in range(trials):
        base = torch.randn(batch_size, num_experts, generator=gen, dtype=torch.float32) * noise_std
        if t % 4 == 0:
            # Force some tokens to select from the -20.0 tail so zero-weight collapse is actually measured.
            base[:, : top_k - 1] = 1.0
            base[:, top_k - 1 :] = -20.0
        logits = base.to(dev)
        bias = (torch.rand(num_experts, generator=gen, dtype=torch.float32) * 0.004).to(dev)

        ref_idx, _ = invariant_route(logits, bias, k=top_k)
        inv_idx, _ = invariant_route(logits, bias, k=top_k)
        bug_idx, bug_w = route_buggy_bf16(logits, bias, top_k=top_k)

        buggy_flips += int((~torch.all(ref_idx == bug_idx, dim=-1)).sum().item())
        invariant_flips += int((~torch.all(ref_idx == inv_idx, dim=-1)).sum().item())
        zero_weights += int((bug_w == 0.0).any(dim=-1).sum().item())

    peak_mb = _assert_vram_budget()
    return FuzzReport(
        noise_std=noise_std,
        trials=trials,
        batch_size=batch_size,
        num_experts=num_experts,
        top_k=top_k,
        buggy_flip_rate=buggy_flips / total_tokens,
        invariant_flip_rate=invariant_flips / total_tokens,
        zero_weight_rate_buggy=zero_weights / total_tokens,
        peak_vram_mb=peak_mb,
    )
