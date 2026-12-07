# Worked example: Socket and EFA runs on two g7.48xlarge (AIM347 lab)

The AIM347 lab trains SmolLM2-1.7B with FSDP2 on 16 GPUs and runs the same job
once with NCCL over TCP sockets and once over EFA (2026-11-03). Example values,
not a baseline for another cluster.

| | Socket stage | EFA stage |
|---|---|---|
| `Using network` | `Socket` on 16 of 16 processes | `AWS Libfabric` on 16 of 16 processes |
| `Using transport protocol` | not logged | `RDMA` |
| `Selected provider is` | not logged | `efa` |
| EFA bytes during the run | none | about 128 GB sent and 128 GB received per node |
| Tokens per second | 19,863 | 45,470 (2.3 times) |

Nothing failed in the Socket run: the only signs were the `Using network`
line, the idle EFA counters and the throughput.
