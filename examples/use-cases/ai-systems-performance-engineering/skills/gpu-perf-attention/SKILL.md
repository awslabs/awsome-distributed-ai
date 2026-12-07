---
name: gpu-perf-attention
description: Check whether a fused attention kernel (FlashAttention, memory-efficient or cuDNN) actually ran in a PyTorch training job, or whether scaled_dot_product_attention fell back to the math backend or the model runs eager attention that writes the T x T score matrices to GPU memory. Use when the user switches to SDPA, sees high attention time or memory in a profile, changes dropout or sequence length, or asks whether FlashAttention is in use.
compatibility: PyTorch 2.9 or later; reads torch.profiler Chrome traces. Python 3.8+, standard library only.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Attention and memory

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

- For a sequence of T positions, **eager attention** writes a T × T matrix
  for every head into GPU memory. A fused kernel such as
  [FlashAttention](https://arxiv.org/abs/2205.14135) computes the same
  attention in tiles and keeps the matrix out of GPU memory.
- **Calling `scaled_dot_product_attention` does not prove that a fused kernel
  ran.** PyTorch 2.9
  [takes the first backend in its priority order that is enabled and accepts the input](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L860-L921),
  and that backend can be
  [the math backend, which writes the T × T matrices](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/attention.cpp#L903-L911).
- PyTorch can choose another backend when an attention setting such as
  dropout, or an input shape, changes.

## Procedure

1. **Profile a run with the settings you train with** (same dtype, mask,
   dropout, sequence length and head size).
2. **Identify the backend** from the attention operators:

   ```bash
   python3 scripts/attention_backend.py trace-rank-0.json
   ```

   It counts `_scaled_dot_product_flash_attention`, `_efficient_attention`,
   `_cudnn_attention` and `_attention_math`, and softmax with batched matmuls
   for eager attention, and prints a verdict. It only reads the trace.
3. **If the math backend or eager attention ran**, check the reasons a fused
   backend refuses the input: dtype (FP32), an explicit attention mask,
   dropout in training, head size, or a disabled backend. The
   [SDPA documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)
   lists each backend's input limits.
4. **Check again after any change** to dropout, shapes or the mask, and
   compare the losses of the eager and the fused run over the same updates:
   the backends' outputs differ slightly, so compare trends, not bits.
5. **Measure the effect** on update time with repeated runs
   (`gpu-perf-profile`, `compare_runs.py`), and peak memory, which falls
   when the T × T matrices leave memory.
