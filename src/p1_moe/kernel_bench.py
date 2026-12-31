"""CUDA invariant-router kernel benchmark and bitwise invariance audit."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from p1_moe.cuda_router import load_router_extension, route_cuda, route_cuda_out
from p1_moe.invariant_router import invariant_route, ordered_topk_softmax


@dataclass(frozen=True)
class InvarianceAudit:
    mode: str
    experts: int
    top_k: int
    batch_rows: int
    indices_match_reference: bool
    max_weight_abs_diff: float
    every_row_bitwise_batch_invariant: bool
    tail_mask_bitwise_clean: bool


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def _time_cuda_fn(fn, warmup: int = 10, iters: int = 30, inner: int = 20) -> tuple[float, float, float]:
    """Amortise event/launch overhead over an inner loop; report ms per call."""
    for _ in range(warmup):
        fn()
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
    return _pct(vals, 50), _pct(vals, 95), max(vals)


def run_cuda_kernel_benchmark(out_dir: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the router kernel benchmark")
    ext = load_router_extension()
    if ext is None:
        raise RuntimeError("failed to build the CUDA router extension")
    out_dir.mkdir(parents=True, exist_ok=True)

    shapes = [(64, 8), (128, 8), (256, 8), (512, 10)]
    batches = [1, 7, 16, 64, 128]
    rows: list[dict] = []
    audits: list[InvarianceAudit] = []

    for mode in ("sigmoid", "softmax"):
        for experts, k in shapes:
            gen = torch.Generator(device="cpu").manual_seed(1000 + experts + k)
            max_b = max(batches)
            logits_full = torch.randn(max_b, experts, generator=gen, dtype=torch.float32).to(
                device="cuda", dtype=torch.bfloat16
            )
            bias = (torch.rand(experts, generator=gen, dtype=torch.float32) * 0.01).cuda()

            if mode == "sigmoid":
                ref_fn = lambda x: invariant_route(x, bias, k)
                cuda_bias = bias
            else:
                ref_fn = lambda x: ordered_topk_softmax(x, k)
                cuda_bias = None

            ref_idx, ref_w = ref_fn(logits_full)
            idx_all, w_all = route_cuda(logits_full, cuda_bias, k, mode=mode)
            max_diff = float((w_all - ref_w).abs().max().item())
            indices_match = bool(torch.equal(idx_all, ref_idx))

            # Every row computed alone must be bitwise identical to the batched row.
            bitwise_all = True
            for r in range(max_b):
                i1, w1 = route_cuda(logits_full[r : r + 1], cuda_bias, k, mode=mode)
                if not (
                    torch.equal(i1[0], idx_all[r])
                    and torch.equal(w1[0].view(torch.int32), w_all[r].view(torch.int32))
                ):
                    bitwise_all = False
                    break

            # Tail padding filled with NaN/Inf must not alter valid rows.
            valid = max_b - 3
            poisoned = torch.full_like(logits_full, float("nan"))
            poisoned[valid::2] = float("inf")
            poisoned[:valid] = logits_full[:valid]
            p_idx, p_w = route_cuda(poisoned, cuda_bias, k, mode=mode, num_valid_rows=valid)
            tail_clean = bool(
                torch.equal(p_idx[:valid], idx_all[:valid])
                and torch.equal(p_w[:valid].view(torch.int32), w_all[:valid].view(torch.int32))
                and (p_w[valid:] == 0).all()
            )

            audits.append(
                InvarianceAudit(
                    mode=mode,
                    experts=experts,
                    top_k=k,
                    batch_rows=max_b,
                    indices_match_reference=indices_match,
                    max_weight_abs_diff=max_diff,
                    every_row_bitwise_batch_invariant=bitwise_all,
                    tail_mask_bitwise_clean=tail_clean,
                )
            )

            for b in batches:
                x = logits_full[:b]
                out_idx_buf = torch.empty((b, k), dtype=torch.int64, device="cuda")
                out_w_buf = torch.empty((b, k), dtype=torch.float32, device="cuda")
                for impl, fn in (
                    ("torch_reference", lambda x=x, ref_fn=ref_fn: ref_fn(x)),
                    ("cuda_kernel_alloc", lambda x=x, b=b: route_cuda(x, cuda_bias, k, mode=mode)),
                    (
                        "cuda_kernel_prealloc",
                        lambda x=x, oi=out_idx_buf, ow=out_w_buf: route_cuda_out(
                            x, cuda_bias, oi, ow, k, mode=mode
                        ),
                    ),
                ):
                    p50, p95, mx = _time_cuda_fn(fn)
                    rows.append(
                        {
                            "mode": mode,
                            "experts": experts,
                            "top_k": k,
                            "impl": impl,
                            "batch": b,
                            "p50_ms": f"{p50:.4f}",
                            "p95_ms": f"{p95:.4f}",
                            "max_ms": f"{mx:.4f}",
                            "row_bitwise_invariant": bitwise_all,
                            "indices_match_reference": indices_match,
                            "tail_mask_clean": tail_clean,
                        }
                    )

    with (out_dir / "bench_router_kernel.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "shapes": [{"experts": e, "top_k": k} for e, k in shapes],
        "batch_sizes": batches,
        "all_indices_match_reference": all(a.indices_match_reference for a in audits),
        "all_rows_bitwise_batch_invariant": all(a.every_row_bitwise_batch_invariant for a in audits),
        "all_tail_masks_clean": all(a.tail_mask_bitwise_clean for a in audits),
        "max_weight_abs_diff": max(a.max_weight_abs_diff for a in audits),
        "audits": [asdict(a) for a in audits],
    }
    (out_dir / "kernel_invariance.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    summary = run_cuda_kernel_benchmark(Path("results"))
    print(json.dumps({k: v for k, v in summary.items() if k != "audits"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
