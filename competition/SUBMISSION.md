# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

A collated offline GRPO micro-batch left-pads prompts and right-pads completions to the widest
sequence in the batch, forcing every transformer layer to compute over padding tokens (roughly half
the GEMM work on `qwen3-4b-offline-grpo-1gpu` at `6144x8`).

This 2-commit change adds 44 lines of production code across `halo/trainers/grpo/offline/offline_rules.py`
and `halo/trainers/grpo/offline/trainer.py` (plus 142 lines of CPU unit tests, 8/8 mutants killed)
to enable Halo's existing varlen packed forward path and chunked log-prob scorer inside
`OfflineGRPOTrainer` whenever the policy and any live reference model run on a varlen backend with
a chunked-head-compatible family on dense non-CP/PP/EP layouts and micro-batch size >= 2. Single-row
micro-batches bypass packing so `6144x1` stays on the base padded path with zero overhead.

## Result

Samples per second per GPU on reference row `qwen3-4b-offline-grpo-1gpu`, 100 steps after one
discarded warm-up launch per side per point, 3 interleaved repeats per side, seed 42, on 1x RTX 6000
PRO. Geometric mean over all 2 of 2 canonical points: **6.18 to 8.16 samples/s/GPU**, a gain of
**1.3209 (+32.09%)**, all checks (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`) passing
on every repeat with identical peak allocated VRAM (`31.4 GiB`) and stepped-parameter counts (`398/398`).

- seq 6k, batch 1: 4.02 -> 4.03 (within noise, 1.000x; peak VRAM 31.4 / 31.4 GiB)
- seq 6k, batch 8: 9.49 -> 16.6 (**1.745x / +74.5%**; peak VRAM 31.4 / 31.4 GiB)

Full per-point memory, timing, gradient norm, and stepped-parameter records are in
`competition/artifacts/qwen3-4b-offline-grpo-1gpu-result.json` and `competition/submission.yaml`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One RTX 6000 PRO GPU (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), about 3 minutes including
data load; runs on the base commit unchanged.

## What it builds on

Uses only Halo's own built-in varlen packed forward and chunked log-prob scorer; nothing else.

## Limits

Measured on 1x NVIDIA RTX PRO 6000 Blackwell. By design, packing activates only for multi-row
micro-batches (`batch >= 2`) on dense non-CP/PP/EP varlen backends whose LM head matches Halo's
chunked log-prob scorer; single-row batches and CP/PP/EP/unsupported layouts stay on the unmodified
padded path.

## Acknowledgment

- Rules read and accepted by: @joshuaswarren, 2026-12-03
