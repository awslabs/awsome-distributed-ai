# Worked example: two g7.48xlarge nodes (AIM347 lab)

These values were measured on the AIM347 lab pair (2 × g7.48xlarge, 16 ×
NVIDIA RTX PRO 4500 Blackwell Server Edition) on 2026-11-03. They show what
the numbers look like; measure your own cluster rather than comparing with
them.

**Ceilings.** BF16 GEMM 8192³, best of 30 per GPU: median 167.9 TFLOP/s per
GPU, range 164.3 to 172.2 across the 16 GPUs, so no slow GPU. 1 GiB streaming
read, median of 30: 663 GB/s per GPU. Ridge point: 253 FLOP per byte.

**Training job.** SmolLM2-1.7B (1,711,376,384 parameters, 24 layers, hidden
2048), sequence length 2048, global batch 32, FSDP2 over 16 GPUs:

| Stage | Tokens/s | MFU (dense peak 202.8, estimate) | Share of measured GEMM peak |
|---|---|---|---|
| Baseline: NCCL over TCP sockets, eager attention | 19,863 | 7.0 % | 8.5 % |
| Collectives over EFA, eager attention | 45,470 | 16.1 % | 19.4 % |

FLOP per token: 6 × 1,711,376,384 + 12 × 24 × 2048 × 2048 = 1.148 × 10¹⁰.
Moving the collectives from sockets to EFA was the largest single change; the
`gpu-perf-attention` skill covers the next one.
