# P1 Backlog & 5-Minute Triage

## Bucket A — Direct Plug-In (Benchmark Against Our Kernel on Linux / AIKosh)
- `https://github.com/thinking-machines-lab/batch_invariant_ops` — Baseline batch-invariant matmul/reduction ops for `p1_moe.bench` comparison on `aikosh-5g` / `aikosh-20g`.
- `https://github.com/bytedance/Invariant-kernel` — Custom batch-invariant MatMul/Attention/MoE kernels for RL training–inference parity & throughput comparison on `aikosh-5g` / `aikosh-20g`.
- `FlashInfer` (`tests/moe/test_moe_rl_bitwise.py`) — Run Linux `compute-sanitizer` (`memcheck` / `racecheck`) and `NVFP4` checks on `aikosh-5g` / spot `B200`.

## Bucket B — Parking Lot (Later)
- Warp-parallel reduction version of `csrc/invariant_router.cu` (replace `if (threadIdx.x != 0) return;` with fixed-tree warp shuffle reduction + verify under `racecheck`).
- `https://github.com/lxe/inference-optimization.git` — Reference for kernel roofline & quantization baselines (indexed in `.agents/skills/inference-optimization-ref/SKILL.md`).
