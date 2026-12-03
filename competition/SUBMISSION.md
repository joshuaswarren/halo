# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-core

## What changed and why

The weight push sent every tensor to the client as unowned, so ``snapshot_to_sync_device`` copied each gathered
``full_tensor()`` and each EP expert assembly a second time before buffering it for broadcast. The forwarder now
carries an ``owned`` flag from the send site through to the client: a contiguous tensor the push itself made —
a DTensor gather, a LoRA fold, a hand-sliced TP gather, an engine-loaded buffer that had to be materialized —
becomes the snapshot directly. Tensors that still alias a live weight, an unfolded plain param or an
unmaterialized buffer, keep the copy, so no buffered weight can be rewritten by a later optimizer step. The
result is one full-size device copy less per pushed tensor on the forwarding rank, inside the sync's measured
span, with the pushed bytes unchanged.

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

Helps only the push itself, not rollout or training time. Costs nothing on paths that must copy: any tensor
still aliasing a live weight keeps its snapshot. Not yet measured on hardware; the parity argument is by
construction (the adopted tensor is byte-identical to the one the copy would have staged).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @joshuaswarren, 2026-12-03
