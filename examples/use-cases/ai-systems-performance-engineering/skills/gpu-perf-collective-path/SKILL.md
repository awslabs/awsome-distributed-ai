---
name: gpu-perf-collective-path
description: Check whether a distributed GPU job's NCCL collectives actually crossed EFA, layer by layer - the network NCCL chose (plugin or Socket fallback), aws-ofi-nccl's transport protocol (RDMA or SENDRECV), the libfabric provider (efa), and the bytes the EFA devices moved. Use when a job is slower than expected, after an image, container or launcher change, or before trusting a measurement that assumes EFA.
compatibility: NCCL with aws-ofi-nccl over EFA on Amazon EC2 (AWS PCS, ParallelCluster, SageMaker HyperPod, EKS). Python 3.8+, standard library only.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Collective path

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

NCCL [tries an external network plugin first](https://github.com/NVIDIA/nccl/blob/v2.30.4-1/src/plugin/net.cc#L281-L292).
If the plugin cannot be used and NCCL falls back to its internal Socket
network, **the job trains over TCP without an error.** A collective over EFA
passes four layers, and each has its own evidence:

| # | Read | It shows |
|---|---|---|
| 1 | `Using network <name>` | [The network NCCL chose](https://github.com/NVIDIA/nccl/blob/v2.30.4-1/src/init.cc#L481): the plugin (`AWS Libfabric`) or `Socket` |
| 2 | `Using transport protocol <p>` | [The plugin's transport](https://github.com/aws/aws-ofi-nccl/blob/v1.19.0/src/nccl_ofi_net.cpp#L207-L225), RDMA or SENDRECV |
| 3 | `Selected provider is <p>` | [The provider](https://github.com/aws/aws-ofi-nccl/blob/v1.19.0/src/nccl_ofi_net.cpp#L594-L597), `efa` on EFA |
| 4 | `hw_counters` | The bytes the device has moved |

A collective that falls back to Socket passes none of layers 2 to 4.

## Procedure

1. **Log the layers** (ask first: this changes the job's environment). In the
   environment **of the ranks**, set
   `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,ENV,NET,TUNING`. A launcher
   or a container can drop your shell's values: if rank 0 of a communicator
   logs an `NCCL INFO` line with a collective's name, its `Bytes -> Algo`
   and its `proto`, then `INFO` and `TUNING` are in effect on that rank.
2. **Read layers 1 to 3**:

   ```bash
   python3 scripts/nccl_path.py launch.log --expect-ranks 16
   ```

   It counts each layer per process, shows any `NCCL_PROTO` and the protocol
   choices rank 0 logged, and prints a verdict: Socket fallback, another
   provider, undecided, or the plugin over `efa`. It only reads logs.
3. **Read layer 4** on every node, before the collectives start and after
   they complete, **while nothing else uses the devices**: the counters are
   [cumulative and count all traffic of the device](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-working-monitor.html).

   ```bash
   python3 scripts/efa_counters.py snapshot > before.json   # waits out hw_counters/lifespan first
   # ... the collectives ...
   python3 scripts/efa_counters.py snapshot > after.json
   python3 scripts/efa_counters.py diff before.json after.json
   ```

   The kernel caches counter values for each device's
   [`hw_counters/lifespan`](https://www.kernel.org/doc/Documentation/ABI/stable/sysfs-class-infiniband)
   milliseconds, so `snapshot` waits that long plus a margin before reading.
   Note which of `tx_bytes`, `rdma_read_bytes`, `rdma_write_bytes` and
   `rdma_write_recv_bytes` rose. Which counters rise depends on the transport
   and the instance type, so do not infer the transport from them: on
   g7.48xlarge with `OFI_NCCL_PROTOCOL=RDMA`, `tx_bytes` and `rx_bytes` rose
   by about 128 GB per node in the lab. Read the transport from layer 2.
4. **If it fell back to Socket**, check where the plugin went missing: the
   container's library path (`LD_LIBRARY_PATH`, the `libnccl-net*.so` it
   should find), `FI_PROVIDER`, and `NCCL_NET`. Setting `NCCL_NET` to the
   plugin's name makes a missing plugin fail the job instead of falling back.
5. **Report** each layer's evidence, which counters rose, and what stayed
   undecided. Propose the fix; do not change the cluster's image or settings.

## Worked example

[references/example-g7.md](references/example-g7.md): the AIM347 lab's
Socket and EFA runs of the same job on two g7.48xlarge nodes.
