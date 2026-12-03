# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-small-sft-lora-ep4
- Best-use tracks: none
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Four changes, each small and self-contained. `halo/model_loading/liger/cross_entropy.py` teaches the fused-loss forward to score through a softcapped, vocabulary-truncated head (softcap to the kernel's `final_logit_softcapping`, cut on the weight rows it sees), and the Inkling-2 `LigerFamilySpec`s in `halo/model_loading/liger/family_specs.py` declare it — `causal_lm`, `fp32_logits`, `flce_default` — so `use_liger_kernel` installs the fused head and a training forward with labels never materializes the `[tokens, 200058]` logits plane at all, the biggest single step-time and peak-memory lever on both rows; and a byte-budgeted `chunk_mem_const` keeps the kernel's row chunks wide enough that the head GEMMs stay on nvjet (upstream's default shards 1,024 rows into 64 skinny chunks that fall back to sm80 split-K CUTLASS); a PEFT-wrapped `lm_head` refuses the fused path rather than silently drop the adapter's delta. `halo/kernels/lowp/frozen_bank.py` lets the caller stash the dequantized bank on a reentrant checkpoint's recompute ctx — the EP layer hands over `down_proj` only, the bank whose stash frees soonest — cutting one of three per-step dequantizations of the smaller frozen NVFP4/MXFP8 bank. `halo/models/attention/inkling2_relative_flex.py` replaces the per-row flex-attention loop with one batch-aware call per layer, removing ~6,000 kernel calls per microbatch at the Mini row's largest point. `halo/distributed/expert_parallel/moe_layer/layer.py` launches the `gate_up` bank's dequantize on a side stream before the dispatch all-to-all — the weight reads no token — and `frozen_banks.py` hands each materialized weight to its GEMM, every consuming stream syncing on the side stream once.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-sft-lora-ep4 --point 32768x1
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Liger-Kernel's fused linear cross-entropy (its `final_logit_softcapping` and weight contraction), already a Halo dependency; nothing else.

## Limits

The fused head engages under `use_liger_kernel` and only pays off on forwards that score: eval and logits-returning calls keep the materialized path. The bank handoff only fires under reentrant gradient checkpointing and only for the `down_proj` bank; `gate_up`'s dequantize repeats in backward as before. Batched flex attention keeps one extra dynamo graph family (the single-row call stays its own specialization). The dequant prefetch covers `gate_up` alone, holds a layer's materialized bank through its expert compute, and is skipped in the recompute pass, which has no all-to-all to hide behind. Not yet measured on real hardware: every number in `result` waits on GPU credits.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @joshuaswarren, 2026-12-02
