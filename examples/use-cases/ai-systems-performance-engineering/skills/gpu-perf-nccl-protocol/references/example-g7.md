# Worked example: LL against Simple on two g7.48xlarge (AIM347 lab)

`all_reduce_perf` from 1 MiB to 64 MiB on 16 GPUs over EFA with
`OFI_NCCL_PROTOCOL=RDMA`, once with `NCCL_PROTO` unset and once with
`NCCL_PROTO=Simple`. Example values from the AIM347 lab:

| Size | Unset: busbw (GB/s), NCCL ran | Simple: busbw (GB/s), NCCL ran |
|---|---|---|
| 1 MiB | 0.54, RING/LL | 3.82, TREE/SIMPLE |
| 2 MiB | 0.26, RING/LL | 4.57, TREE/SIMPLE |
| 4 MiB | 0.28, RING/LL | 8.10, TREE/SIMPLE |
| 8 MiB | 0.26, RING/LL | 13.20, TREE/SIMPLE |
| 16 MiB | 30.42, RING/SIMPLE | 30.60, RING/SIMPLE |
| 32 MiB | 34.77, RING/SIMPLE | 34.79, RING/SIMPLE |
| 64 MiB | 37.43, RING/SIMPLE | 37.72, RING/SIMPLE |

NCCL chose LL for all-reduce from 64 KiB to 8 MiB, and from 1 MiB that range
ran many times slower than with Simple. The GPUs connect over PCIe, so NCCL
turns LL128 off. The lab therefore sets `NCCL_PROTO=Simple` for its EFA runs,
with this measurement as the reason.
