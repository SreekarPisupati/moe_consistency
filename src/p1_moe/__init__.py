"""P1: MoE Bitwise & Routing Consistency Suite."""

from p1_moe.batch_invariance import (
    MiniMoELayer,
    ReplayKLReport,
    measure_replay_kl_drift,
    pad_intermediate_dim,
    pad_launch_rows,
)
from p1_moe.conversion_drift import DriftReport, ULPDistribution, run_sync_drift_experiment, ulp_distribution
from p1_moe.invariant_router import invariant_route
from p1_moe.router_fuzzer import FuzzReport, fuzz_router_parity, route_buggy_bf16, sigmoid_tanh_bf16

__all__ = [
    "DriftReport",
    "FuzzReport",
    "MiniMoELayer",
    "ReplayKLReport",
    "ULPDistribution",
    "fuzz_router_parity",
    "invariant_route",
    "measure_replay_kl_drift",
    "pad_intermediate_dim",
    "pad_launch_rows",
    "route_buggy_bf16",
    "run_sync_drift_experiment",
    "sigmoid_tanh_bf16",
    "ulp_distribution",
]
