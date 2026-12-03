# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-stack-preview

## What changed and why

Preview integration branch: all six hardened optimization branches stacked on the competition base, so a
single checkout carries every optimization for sweep measurement. Not a submission itself — each branch
submits separately. The stack:

- **CPU data-prep** (opt-cpu-prep): batch-level text processing off the per-sample path.
- **Inkling-2 SFT** (opt-inkling): softcap/truncated-vocab scoring through Liger's fused linear
  cross-entropy with byte-budgeted row chunks (upstream's default shards a 200k-vocab head into ~64 skinny
  GEMMs that fall to sm80 split-K on Blackwell), frozen-bank dequant reuse under checkpoint recompute, one
  batched flex-attention call per layer, and the ``gate_up`` bank dequantized on a side stream beside the
  dispatch all-to-all.
- **Gemma-4 SFT** (opt-gemma): Liger family-spec coverage for the A4B hybrid.
- **Fused LoRA DPO/SMPO** (opt-lora-fused): chunked preference logps and self-distillation loss paths.
- **Nemotron hybrid-dense SFT** (opt-hybrid-dense): hybrid dense/MoE family support.
- **EP overlap + weight-sync** (opt-ep-overlap): the MoE dispatch/combine span runs as two token chunks on
  a per-device side stream so each chunk's all-to-all hides under the other's expert GEMMs, gated on the
  group-minimum tokens/rank the capacity all-reduce carries; and the dense weight push batches ``Shard(0)``
  params into one ``all_gather`` per ~1 GiB with the next batch's gather in flight on a side stream while
  the previous drains.

The seam between the Inkling-2 frozen-bank prefetch and the two-chunk overlap resolves through the
per-stream-ID sync in ``frozen_banks.py``: whichever stream runs the expert GEMMs — main or the two-chunk
side stream — waits on the prefetch stream once, so a chunked layer still gets its bank overlap.

## Result

Not measured yet: the stack is queued for the reference rows' ``compare.py measure`` once GPU access is
available.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Liger-Kernel's fused linear cross-entropy, already a Halo dependency; nothing else.

## Limits

Every optimization keeps its own gates and fallbacks from its branch; none is measured on hardware yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @joshuaswarren, 2026-12-03
