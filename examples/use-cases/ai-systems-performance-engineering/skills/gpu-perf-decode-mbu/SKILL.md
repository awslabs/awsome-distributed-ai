---
name: gpu-perf-decode-mbu
description: Predict and measure how fast a served language model decodes on a GPU, using the weight bytes, the GPU's memory-read rate and the decode step time, and report decode memory-bandwidth utilization (MBU) and tokens per second at several requests per step. Use when the user serves a model (for example with vLLM), asks what decode rate to expect, why decode is memory-bound, or how batching more requests changes throughput.
compatibility: Any GPU inference server that exposes per-token latency (for example vLLM's inter-token latency metrics). The memory-read check needs PyTorch with CUDA; the calculator needs Python 3.8+ only.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Decode rate and MBU

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

- A server first runs the model over the whole prompt (**prefill**), then
  generates one token per request per **decode step**. A step can serve many
  requests at once ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)).
- Each decode step reads **every weight once** and, with one request, does
  about 1 FLOP per byte read, far left of the GPU's ridge point: decode is
  **memory-bound**. With R requests the step still reads the weights once and
  does about R FLOP per byte.
- **Weight-read time** = weight bytes ÷ memory-read rate, the step time if
  reading the weights were all a step did. **Decode MBU** = that
  time ÷ the measured step time. It counts weights only (not the KV cache), and
  a step can read faster than a streaming-read benchmark, so MBU can exceed
  100 %.

## Procedure

1. **Measure the memory-read ceiling** on each GPU, in the serving container:

   ```bash
   python3 scripts/memread_check.py     # median of 30 streaming reads of 1 GiB per GPU
   ```

2. **Predict** before measuring:

   ```bash
   python3 scripts/mbu.py --params 1711376384 --read-gbps 663 --requests 4
   ```

   It prints the time to read the weights, the decode rate of one request at
   that step, and what R requests would reach if the step did not grow.
3. **Measure the step time** from the server's own counters: the sum of its
   inter-token latency divided by its count, read before and after a load
   level with a fixed number of concurrent requests and no other traffic (in
   vLLM, `vllm:inter_token_latency_seconds`).
4. **Compute MBU and the decode rate** per level:

   ```bash
   python3 scripts/mbu.py --params 1711376384 --read-gbps 663 --step-ms 6.5 --requests 4
   ```

5. **Report** per level: requests per step, ms per step, decode tokens/s per
   GPU and MBU. Where the step grows with more requests, the KV cache reads and
   compute begin to matter; say so, and do not attribute it to weights alone.

## Worked example

[references/example-g7.md](references/example-g7.md): SmolLM2-1.7B on one
g7.48xlarge GPU, from the AIM347 lab.
