"""Tests for Module C: 10-step BF16 sync drift, ULP quantiles, and FP8 round-trip."""

from __future__ import annotations

from p1_moe.conversion_drift import run_sync_drift_experiment


def test_sync_drift_and_fp8_bounds() -> None:
    report = run_sync_drift_experiment(num_experts=8, hidden_dim=256, inter_dim=512, steps=10, seed=123)
    assert report.in_place_bitwise_equal is False
    assert report.in_place_ulp.max > 0
    assert report.out_of_place_bitwise_equal is True
    assert report.out_of_place_ulp.max == 0
    assert report.fp8_max_abs_err <= 0.125
    assert report.peak_vram_mb < 4800.0
