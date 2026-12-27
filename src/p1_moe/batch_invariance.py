"""Module B: Padding contract, batch invariance, and ChunkedRouterReplay residual KL drift."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from p1_moe.invariant_router import invariant_route


@dataclass(frozen=True)
class ReplayKLReport:
    """Comparison of un-replayed BF16 vs ChunkedRouterReplay vs FP32 reference."""

    kl_no_replay: float
    kl_with_replay: float
    max_logit_diff_no_replay: float
    max_logit_diff_with_replay: float
    routing_mismatch_rate: float


def _round_up(value: int, align: int) -> int:
    if align <= 0:
        raise ValueError(f"align must be > 0, got {align}")
    return ((value + align - 1) // align) * align


def pad_intermediate_dim(inter_dim: int, align: int = 128) -> int:
    """Pad MoE intermediate dimension to 128 (MXFP8) or 256 (NVFP4)."""
    return _round_up(inter_dim, align)


def pad_launch_rows(num_local_experts: int, align: int = 128) -> int:
    """Compute FlashInfer #7939 launch row padding: align * num_local_experts + 1."""
    return align * num_local_experts + 1


class MiniMoELayer(nn.Module):
    """Minimal MoE layer supporting optional ChunkedRouterReplay for KL drift measurement."""

    def __init__(self, num_experts: int, hidden_dim: int, top_k: int, seed: int = 0) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.weights = nn.Parameter(
            torch.randn(num_experts, hidden_dim, hidden_dim, generator=gen, dtype=torch.float32) * (hidden_dim**-0.5)
        )
        self.lm_head = nn.Linear(hidden_dim, 128, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(
                torch.randn(128, hidden_dim, generator=gen, dtype=torch.float32) * (hidden_dim**-0.5)
            )

    def forward_logits(
        self,
        hidden: torch.Tensor,
        router_logits: torch.Tensor,
        bias: torch.Tensor,
        replay_topk_idx: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.float32,
        use_buggy_bf16_router: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if replay_topk_idx is not None:
            topk_idx = replay_topk_idx
            scores = torch.sigmoid(router_logits.float())
            topk_w = torch.gather(scores, dim=-1, index=topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        elif use_buggy_bf16_router:
            scores = 0.5 * (1.0 + torch.tanh(0.5 * router_logits.to(torch.bfloat16)))
            biased = scores + bias.to(torch.bfloat16)
            _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1, largest=True, sorted=True)
            topk_w = torch.gather(scores.float(), dim=-1, index=topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        else:
            topk_idx, topk_w = invariant_route(router_logits, bias, k=self.top_k)

        h = hidden.to(compute_dtype)
        w = self.weights.to(compute_dtype)
        # Gather selected expert weights: [B, k, H, H]
        sel_w = w[topk_idx]
        # Per-token matmul: [B, k, 1, H] @ [B, k, H, H] -> [B, k, H]
        exp_out = torch.matmul(h.unsqueeze(1).unsqueeze(2), sel_w).squeeze(2).float()
        combined = (exp_out * topk_w.unsqueeze(-1)).sum(dim=1)
        out_logits = F.linear(combined.to(compute_dtype), self.lm_head.weight.to(compute_dtype)).float()
        return out_logits, topk_idx


def measure_replay_kl_drift(
    batch_size: int = 16,
    num_experts: int = 16,
    hidden_dim: int = 64,
    top_k: int = 4,
    seed: int = 7,
) -> ReplayKLReport:
    """Measure why ChunkedRouterReplay removes flip KL yet leaves residual precision KL drift."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layer = MiniMoELayer(num_experts, hidden_dim, top_k, seed=seed).to(dev)

    hidden = torch.randn(batch_size, hidden_dim, generator=gen, dtype=torch.float32).to(dev)
    router_logits = (torch.randn(batch_size, num_experts, generator=gen, dtype=torch.float32) * 0.01).to(dev)
    bias = (torch.rand(num_experts, generator=gen, dtype=torch.float32) * 0.005).to(dev)

    with torch.no_grad():
        ref_logits, ref_idx = layer.forward_logits(hidden, router_logits, bias, compute_dtype=torch.float32)
        bf16_logits, bf16_idx = layer.forward_logits(
            hidden,
            router_logits,
            bias,
            compute_dtype=torch.bfloat16,
            use_buggy_bf16_router=True,
        )
        replay_logits, _ = layer.forward_logits(
            hidden,
            router_logits,
            bias,
            replay_topk_idx=ref_idx,
            compute_dtype=torch.bfloat16,
        )

    p_ref = F.softmax(ref_logits, dim=-1)
    log_p_ref = F.log_softmax(ref_logits, dim=-1)
    kl_no_replay = float(
        F.kl_div(F.log_softmax(bf16_logits, dim=-1), p_ref, reduction="batchmean").item()
    )
    kl_with_replay = float(
        F.kl_div(F.log_softmax(replay_logits, dim=-1), p_ref, reduction="batchmean").item()
    )
    mismatch_rate = float((~torch.all(ref_idx == bf16_idx, dim=-1)).float().mean().item())
    _ = log_p_ref  # kept explicit for inspection
    return ReplayKLReport(
        kl_no_replay=kl_no_replay,
        kl_with_replay=kl_with_replay,
        max_logit_diff_no_replay=float((ref_logits - bf16_logits).abs().max().item()),
        max_logit_diff_with_replay=float((ref_logits - replay_logits).abs().max().item()),
        routing_mismatch_rate=mismatch_rate,
    )
