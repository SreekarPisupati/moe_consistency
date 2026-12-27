"""Module C: 10-step BF16 sync drift, ULP distributions, and SM 8.9 FP8 checks."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ULPDistribution:
    """Quantile summary of integer ULP distance between two FP32 tensors."""

    p50: int
    p95: int
    p99: int
    max: int


@dataclass(frozen=True)
class DriftReport:
    """Bitwise and ULP drift comparison for in-place vs immutable FP32 master sync."""

    steps: int
    in_place_bitwise_equal: bool
    in_place_ulp: ULPDistribution
    out_of_place_bitwise_equal: bool
    out_of_place_ulp: ULPDistribution
    fp8_max_abs_err: float
    fp8_ulp: ULPDistribution
    peak_vram_mb: float


def ulp_distribution(a: torch.Tensor, b: torch.Tensor) -> ULPDistribution:
    """Compute p50/p95/p99/max integer ULP distance between two FP32 tensors."""
    ai = a.detach().float().cpu().contiguous().view(torch.int32)
    bi = b.detach().float().cpu().contiguous().view(torch.int32)
    diffs = (ai - bi).abs().flatten().to(torch.float64)
    q = torch.quantile(diffs, torch.tensor([0.50, 0.95, 0.99, 1.0], dtype=torch.float64))
    return ULPDistribution(
        p50=int(q[0].item()),
        p95=int(q[1].item()),
        p99=int(q[2].item()),
        max=int(q[3].item()),
    )


def run_sync_drift_experiment(
    num_experts: int = 8,
    hidden_dim: int = 256,
    inter_dim: int = 512,
    steps: int = 10,
    seed: int = 123,
) -> DriftReport:
    """Compare in-place BF16 overwrite vs immutable FP32 master + float8_e4m3fn round-trip."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    master = (torch.rand(num_experts, hidden_dim, inter_dim, generator=gen) * 2.0 - 1.0).to(dev)

    in_place = master.clone()
    for _ in range(steps):
        synced_bf16 = in_place.to(torch.bfloat16)
        in_place.copy_(synced_bf16.to(torch.float32))

    immutable_master = master.clone()
    for _ in range(steps):
        _inference_view = immutable_master.to(torch.bfloat16)

    fp8 = master.to(torch.float8_e4m3fn)
    recovered = fp8.to(torch.float32)
    fp8_max_abs_err = float((master - recovered).abs().max().item())

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if dev.type == "cuda" else 0.0
    cap_mb = float(os.environ.get("MAX_VRAM_MB", "4800"))
    if cap_mb > 0 and peak_mb > cap_mb:
        raise MemoryError(f"Peak VRAM {peak_mb:.1f} MB exceeded MAX_VRAM_MB={cap_mb:.1f} MB")

    return DriftReport(
        steps=steps,
        in_place_bitwise_equal=torch.equal(master, in_place),
        in_place_ulp=ulp_distribution(master, in_place),
        out_of_place_bitwise_equal=torch.equal(master, immutable_master),
        out_of_place_ulp=ulp_distribution(master, immutable_master),
        fp8_max_abs_err=fp8_max_abs_err,
        fp8_ulp=ulp_distribution(master, recovered),
        peak_vram_mb=peak_mb,
    )
