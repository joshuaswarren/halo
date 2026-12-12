# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, baseten
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-stack-preview

## What changed and why

The branch stacks fused CUDA kernels for Inkling-2-Mini's forward with host-side launch reductions that
every row shares.

On Inkling-2-Mini, the base runs each layer as dozens of small eager ops on a Blackwell GPU that idles
between them. The stack fuses the softcapped SwiGLU, the message gate, the block attention residual, the
static and dynamic short convolutions, and the attention L2 clips and output gate into single kernel
launches. The LM head scores through Liger's fused linear cross-entropy instead of materializing logits,
attention runs either FlexAttention on a 128x128 cc12.x forward tile with head-major relative logits or a
fused banded relative-bias kernel, and the frozen expert banks dequantize once per activation-checkpoint
recompute and prefetch beside the expert dispatch.

The cross-row work cuts the per-step launch count and the host syncs that stall compute-bound rows: a
multi-tensor fused AdamW launch on sm_90 and sm_120, a ``_foreach`` pass for fp32 params, dtype-grouped
``_foreach`` grad clipping, one stacked fp64 readback for the Liger-CE mask statistics instead of three
``.item()`` syncs, a ``_foreach`` expert-grad divide, batched gpt_oss auxiliary-loss reductions, one
grouped GEMM for GptOss's gate and up projections, grouped-GEMM wide-tile pipeline staging on the expert
GEMMs, fused PEFT LoRA forward and backward epilogues on every dense LoRA row, offline-GRPO row packing,
and a fused CPU tokenize+pack shard pipeline. EP rows get a
two-chunk dispatch/combine overlap and ~1 GiB batched weight-push all-gathers.

## Result

Tokens per second per GPU on reference row inkling2-mini-sft-lora-1gpu, 25 steps after one discarded
warm-up launch, 3 interleaved repeats per side, seed 42, on one RTX 6000 PRO. Geometric mean over the 7
points both sides fit: 1,427.9 to 4,301.7, a gain of 3.0126 (+201.3%), every measured point outside noise
and every check (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean) passing on
every repeat.

- seq 1k, batch 1: 778.4 → 2,527.4; seq 1k, batch 8: 1,581.9 → 5,032.8
- seq 2k, batch 1: 1,374.0 → 4,616.3; seq 2k, batch 5: 1,598.4 → 4,824.2
- seq 4k, batch 1: 1,626.1 → 4,353.7; seq 4k, batch 2: 1,665.9 → 4,759.9
- seq 8k, batch 1: 1,651.9 → 4,642.8
- seq 16k, batch 1: does not fit on the base; the head runs it at 4,387.3 tok/s/GPU, 73.5 GiB
- seq 32k, batch 1: fits on neither side

Peak allocated memory rises by design on the smallest points — the adaptive checkpoint skip retains
activations instead of recomputing them where both a 20 GiB free floor and a per-layer input-size gate
allow it (65.3 vs 53.6 GiB at seq 1k batch 1, where the gain is +225%); larger points keep full
checkpointing and use less memory than the base (61.4 vs 84.2 GiB at seq 8k batch 1). The manifest's
``conditions`` and ``points`` fields
carry the same numbers with the per-point memory, timing, and gradient-norm detail; the measured result
JSON sits at ``competition/artifacts/inkling2-mini-sft-lora-1gpu-result.json``.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x8
```

One GPU, RTX 6000 PRO, about 8 minutes including the row's data build; the command builds the row's data
when it is missing and runs on the base commit unchanged.

## What it builds on

Liger-Kernel's fused linear cross-entropy and PyTorch's FlexAttention, both already Halo dependencies;
nothing else.

## Limits

The Inkling-2 fusions are model-specific: other models keep only the cross-row changes, whose gain varies
by row. Everything was measured on Blackwell; the cc12.x tile choices have no sm_90 counterpart
measurement. Seq 32k fits on neither side.

## Acknowledgment

- Rules read and accepted by: @joshuaswarren, 2026-12-03
