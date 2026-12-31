"""Step 1: Vectorized invariant MoE router (FP32-safe sigmoid, deterministic ties, tail masking)."""

from __future__ import annotations

import torch


def invariant_route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    num_valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route valid token rows with FP32-safe sigmoid, deterministic lower-index ties, and tail masking.

    Vectorized across rows with no per-row or per-k Python loops so latency avoids
    launch-bound overhead while keeping each row mathematically independent.

    Args:
        logits: Tensor of shape [B_buf, E] in BF16/FP16/FP32.
        bias: Tensor of shape [E] in FP32 (used only for top-k selection, not output weights).
        k: Number of experts to select per token (1 <= k <= E).
        num_valid_rows: Optional count of real rows at the front of `logits`.
            Rows >= num_valid_rows are never read and remain zeroed in outputs.

    Returns:
        topk_idx: int64 tensor [B_buf, k] with deterministic lower-index tie-breaking.
        topk_w: float32 tensor [B_buf, k] whose valid rows sum to 1.0.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, E], got shape {tuple(logits.shape)}")
    total_rows, num_experts = logits.shape
    if bias.shape != (num_experts,):
        raise ValueError(f"Expected bias shape ({num_experts},), got {tuple(bias.shape)}")
    if not (1 <= k <= num_experts):
        raise ValueError(f"k ({k}) must be in [1, {num_experts}]")

    valid_rows = total_rows if num_valid_rows is None else num_valid_rows
    if not (0 <= valid_rows <= total_rows):
        raise ValueError(f"num_valid_rows ({valid_rows}) must be in [0, {total_rows}]")

    dev = logits.device
    out_idx = torch.zeros((total_rows, k), dtype=torch.int64, device=dev)
    out_w = torch.zeros((total_rows, k), dtype=torch.float32, device=dev)
    if valid_rows == 0:
        return out_idx, out_w

    # Slice strictly to valid rows so garbage/NaN/inf in [valid_rows:] is never read.
    row_logits = logits[:valid_rows].to(torch.float32)

    # Invariant 1: FP32 exp-sigmoid (never BF16 tanh), so -20.0 stays strictly > 0.
    scores = torch.sigmoid(row_logits)
    biased = scores + bias.to(torch.float32).unsqueeze(0)

    # Invariant 2: deterministic lower-index tie-breaking via stable argsort descending.
    order = torch.argsort(biased, dim=-1, descending=True, stable=True)
    chosen = order[:, :k]


    # Gather unbiased sigmoid scores and normalize in FP32.
    chosen_scores = torch.gather(scores, dim=-1, index=chosen)
    total = chosen_scores.sum(dim=-1, keepdim=True)
    norm_w = chosen_scores / total.clamp_min(1e-30)

    out_idx[:valid_rows] = chosen
    out_w[:valid_rows] = norm_w
    return out_idx, out_w


def ordered_topk_softmax(
    logits: torch.Tensor,
    k: int,
    num_valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Selected-logit softmax top-k with stable lower-index tie-breaking.

    This is the router arithmetic contract used by bytedance/Invariant-kernel's
    `routing.py`: rank raw FP32 logits descending, break exact ties by lower
    expert id, then normalize the selected logits with a numerically stable
    FP32 softmax (subtract the top logit, exponentiate, sum).
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, E], got shape {tuple(logits.shape)}")
    total_rows, num_experts = logits.shape
    if not (1 <= k <= num_experts):
        raise ValueError(f"k ({k}) must be in [1, {num_experts}]")
    valid_rows = total_rows if num_valid_rows is None else num_valid_rows
    if not (0 <= valid_rows <= total_rows):
        raise ValueError(f"num_valid_rows ({valid_rows}) must be in [0, {total_rows}]")

    dev = logits.device
    out_idx = torch.zeros((total_rows, k), dtype=torch.int64, device=dev)
    out_w = torch.zeros((total_rows, k), dtype=torch.float32, device=dev)
    if valid_rows == 0:
        return out_idx, out_w

    row_logits = logits[:valid_rows].to(torch.float32)
    order = torch.argsort(row_logits, dim=-1, descending=True, stable=True)
    chosen = order[:, :k]
    selected = torch.gather(row_logits, dim=-1, index=chosen)
    raw = torch.exp(selected - selected[:, :1])
    weights = raw / raw.sum(dim=-1, keepdim=True)
    out_idx[:valid_rows] = chosen
    out_w[:valid_rows] = weights
    return out_idx, out_w
