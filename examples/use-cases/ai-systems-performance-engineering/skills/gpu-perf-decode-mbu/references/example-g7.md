# Worked example: SmolLM2-1.7B decode on g7.48xlarge (AIM347 lab)

Example values from the AIM347 lab, not a baseline for another cluster.

- Weights: 1,711,376,384 BF16 parameters = 3.42 GB.
- Memory-read ceiling: 663 GB/s per GPU (median of 30 streaming reads of 1 GiB).
- Read time of the weights: 3.42 GB ÷ 663 GB/s = 5.16 ms, so one request per
  GPU gets about 194 tokens/s at that step. The lab measured 5.06 ms and 197
  tokens/s, MBU 102 %: a decode step can read faster than the streaming-read
  benchmark.
- KV cache: 192 KiB per token of context for this model.
- The lab measures 1, 4, 16 and 64 requests per GPU with vLLM 0.20.2, one
  server per GPU, each request generating 256 tokens. The step time grows far
  less than the request count, so the decode rate per GPU rises nearly in
  proportion at first, and MBU falls as the KV cache and compute start to
  matter.
