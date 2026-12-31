"""Unified P1 benchmark CLI: python -m p1_moe.bench."""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from p1_moe.batch_invariance import measure_replay_kl_drift
from p1_moe.conversion_drift import run_sync_drift_experiment
from p1_moe.kernel_bench import run_cuda_kernel_benchmark
from p1_moe.invariant_router import invariant_route
from p1_moe.router_fuzzer import fuzz_router_parity


def _baseline_bf16_route(logits: torch.Tensor, bias: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sigmoid(logits.to(torch.bfloat16))
    biased = s + bias.to(torch.bfloat16)
    _, idx = torch.topk(biased, k=k, dim=-1, largest=True, sorted=True)
    w = torch.gather(s.to(torch.float32), dim=-1, index=idx)
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return idx, w


def _pct(sorted_vals: list[float], p: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1))))]


def _time_fn(fn, warmup: int = 10, iters: int = 30, inner: int = 25) -> tuple[float, float, float]:
    """Amortise launch and event overhead so sub-millisecond kernels are measurable."""
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        vals: list[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            torch.cuda.synchronize()
            vals.append(start.elapsed_time(end) / inner)
        vals.sort()
    else:
        vals = []
        for _ in range(iters):
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
            vals.append((time.perf_counter() - t0) * 1000.0 / inner)
        vals.sort()
    return _pct(vals, 50), _pct(vals, 95), vals[-1]


def main() -> int:
    tier = os.environ.get("GPU_TIER", "local-4050")
    cap_mb = float(os.environ.get("MAX_VRAM_MB", "4800"))
    batch_sizes = (1, 7, 16, 128) if tier in {"aikosh-20g", "spot-h100-b200"} else (1, 7, 16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Router parity & latency sweep
    gen = torch.Generator(device="cpu").manual_seed(42)
    num_experts, top_k = 64, 8
    logits_full = torch.randn(max(batch_sizes), num_experts, generator=gen, dtype=torch.bfloat16).to(dev)
    bias = (torch.rand(num_experts, generator=gen, dtype=torch.float32) * 0.01).to(dev)
    ref_i_b, ref_w_b = _baseline_bf16_route(logits_full[:1], bias, top_k)
    ref_i_v, ref_w_v = invariant_route(logits_full[:1], bias, k=top_k)

    parity_rows = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for name, fn_fac, ri, rw in (
        ("baseline_bf16", lambda x: _baseline_bf16_route(x, bias, top_k), ref_i_b, ref_w_b),
        ("invariant_route_vectorized", lambda x: invariant_route(x, bias, k=top_k), ref_i_v, ref_w_v),
    ):
        for b in batch_sizes:
            x = logits_full[:b]
            idx, w = fn_fac(x)
            p50, p95, mx = _time_fn(lambda: fn_fac(x))
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if dev.type == "cuda" else 0.0
            parity_rows.append({
                "tier": tier,
                "impl": name,
                "batch_size": b,
                "row0_idx_equal": bool(torch.equal(ri[0], idx[0])),
                "row0_w_equal": bool(torch.equal(rw[0], w[0])),
                "row0_max_abs_diff": f"{float((rw[0].float() - w[0].float()).abs().max().item()):.3e}",
                "p50_ms": f"{p50:.4f}",
                "p95_ms": f"{p95:.4f}",
                "max_ms": f"{mx:.4f}",
                "peak_vram_mb": f"{peak_mb:.3f}",
            })
    with (out_dir / "bench_router_parity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(parity_rows[0].keys()))
        w.writeheader()
        w.writerows(parity_rows)

    # 2. Flip-rate curve across noise scales
    flip_rows = [
        asdict(fuzz_router_parity(batch_size=16, num_experts=64, top_k=8, trials=20, noise_std=s, seed=42))
        for s in (1e-4, 1e-3, 1e-2, 1e-1)
    ]
    with (out_dir / "flip_rate_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flip_rows[0].keys()))
        w.writeheader()
        w.writerows(flip_rows)

    # 3. ChunkedRouterReplay residual KL drift
    kl_report = measure_replay_kl_drift(batch_size=16, num_experts=16, hidden_dim=64, top_k=4, seed=7)
    (out_dir / "replay_kl_drift.json").write_text(json.dumps(asdict(kl_report), indent=2), encoding="utf-8")

    # 4. 10-step BF16 sync drift & FP8 ULP quantiles
    drift_report = run_sync_drift_experiment(num_experts=8, hidden_dim=256, inter_dim=512, steps=10, seed=123)
    (out_dir / "conversion_drift.json").write_text(json.dumps(asdict(drift_report), indent=2), encoding="utf-8")

    peak_total = torch.cuda.max_memory_allocated() / (1024 * 1024) if dev.type == "cuda" else 0.0
    if cap_mb > 0 and peak_total > cap_mb:
        raise MemoryError(f"Peak VRAM {peak_total:.1f} MB exceeded MAX_VRAM_MB={cap_mb:.1f} MB")

    print("=== Router Parity ===")
    for r in parity_rows:
        print(r)
    print("=== Flip Rate Curve ===")
    for r in flip_rows:
        print(r)
    print("=== Replay KL Drift ===")
    print(json.dumps(asdict(kl_report), indent=2))
    print("=== Conversion Drift ===")
    print(json.dumps(asdict(drift_report), indent=2))

    if dev.type == "cuda":
        kernel_summary = run_cuda_kernel_benchmark(out_dir)
        print("=== CUDA Router Kernel Contract ===")
        print(json.dumps({k: v for k, v in kernel_summary.items() if k != "audits"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
