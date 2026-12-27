"""Tests for Module B: padding contract and ChunkedRouterReplay residual KL drift."""

from __future__ import annotations

from p1_moe.batch_invariance import (
    measure_replay_kl_drift,
    pad_intermediate_dim,
    pad_launch_rows,
)


def test_padding_contract_mxfp8_and_nvfp4() -> None:
    assert pad_intermediate_dim(1856, align=128) == 1920
    assert pad_intermediate_dim(1856, align=256) == 2048
    assert pad_launch_rows(num_local_experts=8, align=128) == 1025


def test_replay_reduces_but_does_not_zero_kl_drift() -> None:
    report = measure_replay_kl_drift(batch_size=16, num_experts=16, hidden_dim=64, top_k=4, seed=7)
    assert report.routing_mismatch_rate > 0.0
    assert report.kl_with_replay < report.kl_no_replay
    # Residual BF16 matmul/lm_head drift remains strictly > 0 even when expert indices match.
    assert report.kl_with_replay > 0.0
    assert report.max_logit_diff_with_replay > 0.0
