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
- Branch of the public fork that holds the final code: opt-ep-overlap

## What changed and why

Every DeepEP ``dispatch`` and ``combine`` in the EP MoE layer ran synchronously, so the all-to-all — the
largest single share of step time at ep8 — sat on the critical path with the SMs idle. The layer now runs the
span as two token chunks (the DeepSeek dual-batch shape): chunk B's dispatch all-to-all is issued right after
chunk A's, then chunk A's expert GEMMs run while B's transfer is in flight, and A's combine likewise hides
under B's expert compute. The autograd engine replays each chunk's backward on its own stream, so the same
overlap covers the backward pass. Three guardrails bound it: the split gate reads the group-minimum
tokens/rank that the capacity all-reduce now also carries, so every rank of a dispatch group takes or skips
the split together and the a2a peers always pair; each chunk owns its dispatch handle and recompute slot; and
the arena is sized on the full token count before the split, so each chunk's dispatch is inside its bound. The
decision is cached in the checkpoint's recompute scope so a recompute replays it without a second capacity
collective, and layers on the lowp expert kernels (a shared quant cache the two streams would race) plus
non-reentrant-checkpoint first passes keep the serial span. Per-token math is unchanged; outputs and grads
agree up to grouped-GEMM tiling order, not bit-for-bit.

The branch also pipelines the weight-sync push: ``Shard(0)`` dense params gather in one ``all_gather`` per
~1 GiB batch instead of one serialized ``full_tensor()`` each, and the next batch's gather is issued on a
side stream while the previous one drains, so the gather overlaps the sends and the broadcast the client
runs. Only ``Shard(0)`` params whose global dim-0 divides the mesh and whose dtype matches the batch join a
batch — everything else keeps the serial path, so the bytes on the wire are unchanged.

## Result

Not measured yet: the change is queued for the reference row's ``compare.py measure`` once GPU access is
available.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Nothing.

## Limits

Applies to EP rows only (no-op dispatcher and the legacy buffer take the serial path unchanged), and helps
only where the all-to-all is a real share of the span — at seq=1k the split gate may leave the serial path
on. Costs one extra dispatch/combine call pair and one output cat per MoE layer. Not yet measured on
hardware; the parity argument is by construction (every token's routed rows are computed and summed
identically — the split changes only which all-to-all carries which tokens).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @joshuaswarren, 2026-12-03
