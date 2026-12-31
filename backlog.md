# P1 Backlog & 5-Minute Triage

## Done
- Warp/block-parallel reduction in `csrc/invariant_router.cu` (CTA-per-row, shared-memory tree,
  both sigmoid and selected-logit softmax contracts) with bitwise batch-invariance tests.
- Preallocated output entry point (`route_cuda_out`) to remove per-call allocations.

## Bucket A - Direct Plug-In (benchmark against our kernel on Linux / AIKosh)
- `https://github.com/thinking-machines-lab/batch_invariant_ops` - Baseline batch-invariant
  matmul/reduction ops for `p1_moe.bench` comparison on `aikosh-5g` / `aikosh-20g`.
- `https://github.com/bytedance/Invariant-kernel` - Run our contract tests alongside their
  MoE routing kernel; compare ordered top-k and softmax parity directly.
- `FlashInfer` (`tests/moe/test_moe_rl_bitwise.py`) - Run Linux `compute-sanitizer`
  (`memcheck` / `racecheck`) and `NVFP4` checks on `aikosh-5g` / spot `B200`.

## Bucket B - Parking Lot (Later)
- Multi-CTA path for huge expert counts (`E > 1024`) and a warp-shuffle-only variant.
- Pack top-k indices into `int32` for a narrower wire format.
- `https://github.com/lxe/inference-optimization.git` - Reference for kernel roofline &
  quantization baselines (indexed in `.agents/skills/inference-optimization-ref/SKILL.md`).
