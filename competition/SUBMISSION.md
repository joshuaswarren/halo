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

The branch stacks fused CUDA kernels, SM120 hybrid FP8 MoE compute, kernel tile tuning, selective CUDA
graphs, size-scaled adaptive checkpointing, and host-side launch reductions on the competition base.

On Inkling-2-Mini, the base runs each layer as dozens of small eager ops on a Blackwell GPU that stalls on
launches, recomputation, and BF16 MoE expert bandwidth. This stack fuses the softcapped SwiGLU, message gate,
block attention residual, static and dynamic short convolutions, and attention L2 clips and output gate into
single kernel launches, scores the LM head through Liger's fused linear cross-entropy, widens BandedAttention's
forward tile (`BLOCK_N=128`, 1 stage), and speeds up cc12.x BF16 grouped-GEMM `dgrad` tiles (`_MID_WIDE` and
`_WIDE`). For frozen Inkling-2 expert banks, a hybrid FP8 Triton grouped GEMM uses 1x128 block scaling at
small batch (`<=96` rows/expert) and rowwise scaling with a single-pass fused GLU+FP8 quantize epilogue at
larger batch, paired with BF16 straight-through `dgrad` while `_GroupedMMFunction` omits saving `mat_a` when
expert weights are frozen. Selective per-layer and auxiliary CUDA graphs engage by default at small sequence
lengths (`<=1536` tokens) with cached masks, while size-scaled adaptive activation-checkpoint skipping
(up to 25M-element hidden states, accounting for PyTorch allocator slack) cuts recomputation at medium and large
batches without OOMing at 16k. Frozen expert banks dequantize once per recompute and prefetch beside dispatch.

Cross-row changes cut launch count and host syncs across models: multi-tensor fused AdamW on `sm_90`/`sm_120`,
`_foreach` fp32-param and grad-clipping passes, one stacked fp64 Liger-CE readback, `_foreach` expert-grad
divides, batched `gpt_oss` aux-loss, one grouped GEMM for GptOss gate+up, two-chunk EP dispatch/combine
overlap, batched weight-push all-gathers, fused PEFT LoRA epilogues, fused Muse Glimmer norms and GLU,
chunked preference log-prob scoring, offline-GRPO row packing, and a fused CPU tokenize+pack shard pipeline.

## Result

Tokens per second per GPU on reference row `inkling2-mini-sft-lora-1gpu`, 25 steps after one discarded
warm-up launch, 3 interleaved repeats per side, seed 42, on one RTX 6000 PRO. Geometric mean over the 7
points both sides fit: **1,563.6 to 5,152.9 tok/s/GPU**, a gain of **3.2955 (+229.55%)**, every measured point
outside noise and every check (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`,
`loss_mean`) passing on every repeat.

- seq 1k, batch 1: 1,173.3 -> 4,398.5 (3.749x); seq 1k, batch 8: 1,591.2 -> 5,481.2 (3.445x)
- seq 2k, batch 1: 1,622.8 -> 5,497.0 (3.387x); seq 2k, batch 5: 1,603.0 -> 5,090.6 (3.176x)
- seq 4k, batch 1: 1,691.7 -> 5,439.4 (3.215x); seq 4k, batch 2: 1,675.1 -> 5,194.5 (3.101x)
- seq 8k, batch 1: 1,660.2 -> 5,060.5 (3.048x)
- seq 16k, batch 1: does not fit on the base; head fits at 4,527.9 tok/s/GPU (84.4 GiB)
- seq 32k, batch 1: fits on neither side

Peak allocated memory trades unused free VRAM for throughput: small-batch layer+aux CUDA graphs and 24-layer
FP8 weights run at 88.2 GiB at seq 1k batch 1 (3.749x gain), size-scaled adaptive checkpointing + 12-layer loop
FP8 weights run at 87.3 to 92.1 GiB across seq 1k batch 8 through seq 8k batch 1, and full checkpointing at
seq 16k batch 1 fits at 84.4 GiB where the base OOMs. Full per-point memory, timing, gradient norm, and update
counts are in `competition/artifacts/inkling2-mini-sft-lora-1gpu-result.json` and `competition/submission.yaml`.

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

The Inkling-2 fusions and hybrid FP8 MoE path are model-specific; other models keep only the cross-row
changes, whose gain varies by row. Tile choices target `cc 12.x` (Blackwell RTX 6000 PRO) and have no `sm_90`
counterpart run for this tip. Seq 32k fits on neither side.

## Acknowledgment

- Rules read and accepted by: @joshuaswarren, 2026-12-03
