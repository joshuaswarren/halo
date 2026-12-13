# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @joshuaswarren
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Full fine-tuning of Gemma 4 26B-A4B on 2x H200 (EP2) stalls on materializing the 262,144-vocabulary
logits tensor at larger token batches, eager Gemma-mode RMSNorm (`(1 + weight)` scaling), and
host-side fp32-parameter AdamW launches. Meanwhile, splitting small `ep_size <= 2` groups across
two-chunk EP overlap adds dispatch overhead without hiding latency.

This branch routes Gemma 4's LM head through memory-budgeted Liger fused linear cross-entropy,
replaces eager Gemma RMSNorm with a fused Triton CUDA kernel (`halo/kernels/rms_norm.py`), keeps
`ep_size <= 2` groups on the serial EP span while retaining two-chunk overlap for wider EP groups,
and batches fp32-parameter AdamW updates into a single `_foreach` pass.

## Result

Tokens per second per GPU on reference row `gemma4-26b-a4b-sft-ep2`, 25 steps after one discarded
warm-up launch per side, 3 interleaved repeats per side, seed 42, on 2x NVIDIA H200. Geometric mean
over all 5 points both sides fit: **5,052.1 to 5,948.9 tok/s/GPU**, a gain of **1.1775 (+17.75%)**,
zero slowdowns outside noise, and all 7 checks (`finite_loss`, `batch_digests`, `order`, `data`,
`step1_loss`, `loss_band`, `loss_mean`) passing on every repeat.

- seq 1k, batch 1: 2,928.7 -> 2,854.4 (within noise, 1.000x; peak VRAM 101.7 -> 100.4 GiB)
- seq 1k, largest batch that fits (6): 3,753.6 -> 8,308.4 (**2.213x**; peak VRAM 135.4 -> 125.1 GiB)
- seq 2k, batch 1: 5,236.2 -> 5,241.0 (within noise, 1.000x; peak VRAM 101.8 -> 100.4 GiB)
- seq 2k, largest batch that fits (2): 7,679.7 -> 7,747.6 (within noise, 1.000x; peak VRAM 117.9 -> 112.3 GiB)
- seq 4k, batch 1 and largest batch (1): 7,445.2 -> 7,614.5 (**1.023x**; peak VRAM 121.8 -> 117.5 GiB)
- seq 8k, 16k, 32k: fit on neither side on 2x H200

Full per-point memory, timing, gradient norm, and stepped-parameter records are in
`competition/artifacts/gemma4-26b-a4b-sft-ep2-result.json` and `competition/submission.yaml`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 1024x6
```

Two H200 GPUs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), about 5 minutes including the row's
data build; runs on the base commit unchanged.

## What it builds on

Liger-Kernel's fused linear cross-entropy (already a Halo dependency); nothing else.

## Limits

Measured on 2x NVIDIA H200. Seq 8k, 16k, and 32k do not fit on either side under the pinned
no-checkpointing EP2 protocol. Throughput gains concentrate at seq 1k batch 6 (2.213x) and seq 4k
batch 1 (1.023x), while every fitting point saves 1.3 to 10.3 GiB peak allocated VRAM.

## Acknowledgment

- Rules read and accepted by: @joshuaswarren, 2026-12-03
