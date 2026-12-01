---
name: gpu-perf-mfu
description: Measure how far a distributed GPU training job is from its GPUs' peak. Counts useful work in tokens, computes model FLOPs utilization (MFU) against the dense BF16 peak, and checks each GPU's measured GEMM rate to find a slow rank. Use when the user asks how efficient a training job is, what MFU or tokens per second it reaches, whether one GPU is slower than the others, or what a realistic ceiling is.
license: MIT-0
compatibility: Decoder-only transformer training with PyTorch on NVIDIA GPUs. The GEMM check needs PyTorch with CUDA; the MFU calculator needs Python 3.8+ only.
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Useful work and ceilings

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

- Count the work in **tokens, meaning next-token targets**: a sample of T
  positions has T - 1 targets.
- Model FLOPs utilization compares the arithmetic the model requires with the
  peak of the GPUs ([PaLM](https://arxiv.org/abs/2204.02311), section 4.1):

  > MFU = FLOP the model requires per update ÷ (seconds per update × GPUs × dense peak FLOP/s per GPU)

- For a decoder-only transformer, training needs about
  **6N + 12·L·d·T FLOP per token**: all N parameters forward and backward,
  plus attention scores and weighted values over L layers of hidden size d at
  sequence length T ([PaLM](https://arxiv.org/abs/2204.02311), appendix B).
- The **dense peak** is the GPU's published BF16 rate **without structured
  sparsity**. If the datasheet does not say whether its figure includes
  sparsity, report the peak as an estimate. See
  [references/dense-peaks.md](references/dense-peaks.md).

## Procedure

1. **Time the work correctly.** Time the same consecutive updates on every
   rank after warm-up, in one interval that starts on all ranks together and
   ends when every GPU has finished its work.
   [Synchronize the GPU before you read the clock](https://docs.pytorch.org/docs/2.9/notes/cuda.html#asynchronous-execution)
   at each end, and take times from runs without the profiler.
2. **Compute MFU** with the bundled calculator, which only does arithmetic:

   ```bash
   python3 scripts/mfu.py --params 1711376384 --layers 24 --hidden 2048 --seq 2048 \
     --tokens-per-second 45470 --gpus 16 --gpu-name "NVIDIA RTX PRO 4500 Blackwell Server Edition"
   # or --peak-tflops <dense BF16 peak per GPU>, and --gemm-tflops <measured> for the share of your GEMM peak
   ```

   It prints FLOP per token, MFU, whether the peak is an estimate, and, with
   `--gemm-tflops`, the share of the measured GEMM peak.
3. **Measure every GPU's GEMM rate**, because a slow rank delays the
   computation on other ranks that needs its result. On each node, in the
   job's container:

   ```bash
   python3 scripts/gemm_check.py            # every visible GPU, BF16 8192^3, best of 30
   ```

   It prints each GPU's TFLOP/s and flags any GPU below 90% of the node's
   median. Run it on every node and compare across nodes as well.
4. **Report** MFU with its denominator stated, the share of the measured GEMM
   peak, and any slow GPU by host, index and UUID. MFU is a ratio against a
   datasheet number; the share of the measured GEMM peak shows how much of
   what the GPU actually does the job uses.

## Worked example

[references/example-g7.md](references/example-g7.md): measured ceilings of two
g7.48xlarge nodes (16 GPUs) from the AIM347 lab, labelled as an example, not a
baseline for another cluster.
