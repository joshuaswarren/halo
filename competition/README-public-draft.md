# Inkling-2-Mini SFT step-time optimization

This branch trains `thinkingmachines/Inkling-2-Mini` (the `inkling2-mini-sft-lora-1gpu` reference row) faster on
one Blackwell GPU. Measured with the row's own harness against the base commit: **3.013x geomean over the seven
canonical points on an RTX 6000 PRO** (see `competition/SUBMISSION.md` for the manifest), all checks green on
every point.

## What changed

The base runs each layer as dozens of small eager kernels, recomputes activations it does not have to, and
materializes vocabulary logits twice. The branch:

- fuses Inkling-2's softcapped SwiGLU, message gate, block attention residual, static and dynamic short
  convolutions, and the attention L2 clips and output gate into single launches,
- replaces FlexAttention with a banded relative-bias kernel that carries the sinks in the online softmax,
- skips gradient checkpointing per layer while the device holds memory and the layer is small, instead of a
  fixed policy,
- groups the MoE token sort once per pass and runs the experts through a Triton grouped GEMM tuned for SM120,
- fuses the LM head into Liger's linear cross-entropy,
- keeps AdamW on a multi-tensor fused path on sm_90 and sm_120.

Everything above is bitwise-checkable against the eager reference at the kernel level, and the row's own checks
(`batch_digests`, `step1_loss`, `loss_band`, `loss_mean`) pass on every point of the submission harness.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x8
```

One GPU, RTX 6000 PRO, about 8 minutes including the row's data build.

## Scope

The Inkling-2 fusions are model-specific; every other model keeps only the cross-row changes (checkpoint skip,
grouped GEMM, FLCE, optimizer), whose gain varies by row. Everything was measured on Blackwell.
