---
name: gpu-nccl-efa-baseline
description: Record a healthy NCCL/EFA baseline on a GPU cluster and compare a slow job against it. Checks the NCCL "Using network" line for a silent fallback to Socket when the aws-ofi-nccl plugin fails to load, nccl-tests busbw at a fixed shape, and EFA hardware byte counters. Use when a training job or all-reduce is slower than before with no error, after a cluster or image change, or to set up pre-job node checks.
license: MIT-0
compatibility: NVIDIA GPUs with NCCL, aws-ofi-nccl and EFA on Amazon EC2 (ParallelCluster, AWS PCS, SageMaker HyperPod, EKS). Python 3.8+ for the bundled script.
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# NCCL and EFA baseline

## The key fact

If the AWS OFI NCCL plugin does not load when a job starts, NCCL can
[fall back on its internal IB or Socket network](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-net)
**without an error**. In the line `NCCL_DEBUG=INFO` prints for a
communicator, `Using network Socket` means NCCL chose TCP sockets, not EFA's
OS-bypass path, for that communicator's traffic between nodes. A slow job
with no error only shows up against a healthy value measured **on the same
cluster**; never copy healthy values from another cluster or from this skill.

## Record a healthy baseline

On a cluster the user believes is healthy, run one nccl-tests command at a
fixed node count, ranks per node and message size range, with
`NCCL_DEBUG=INFO`, and snapshot each node's EFA counters around it. The
repository's [`micro-benchmarks/nccl-tests`](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/nccl-tests)
has ready-made job scripts. How `busbw` is computed for each collective:
[nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/afd59abab774a6a4b492eb344bd0c845a0b7bb4d/doc/PERFORMANCE.md).

```bash
python3 scripts/efa_counters.py snapshot > gpu-1-before.json      # on each GPU node
# ... run the nccl-tests command, saving its output and NCCL log ...
python3 scripts/efa_counters.py snapshot > gpu-1-after.json       # on each GPU node
python3 scripts/record_baseline.py record --out baseline \
  --nccl-log nccl.log --nccl-tests all_reduce_perf.txt \
  --efa gpu-1-before.json:gpu-1-after.json --efa gpu-2-before.json:gpu-2-after.json \
  --healthcheck healthcheck.log \
  --command "<the exact nccl-tests command>" --nodes 2 --ranks-per-node 8
```

`efa_counters.py` only reads `/sys/class/infiniband/*/ports/*/hw_counters/*bytes*`
of EFA devices, and refuses a diff if counters changed or reset.
`record_baseline.py` only parses the files it is given. It writes
`baseline.json` and a readable `baseline.md` with the `Using network` line,
the plugin and NCCL versions, the `Init COMPLETE` count, `busbw` and `#wrong`
at every size, the EFA devices that moved bytes on each node, the health-check
verdicts, and the exact command and shape. Ask the user where to keep it,
for example beside the job scripts, and record again after any change to the
image, driver, NCCL or plugin.

## Compare a slow job

1. Record the current run the same way (`--out current`), with the **same**
   command and shape, then compare:

   ```bash
   python3 scripts/record_baseline.py compare baseline.json current.json
   ```

   It prints SAME, CHANGED, MISSING or NOT COMPARABLE per check, and exits 1
   if anything changed. A different command, shape or NCCL version makes
   the bandwidth comparison only indicative.
2. An unexpected `Socket` (or IB where EFA is expected) points to the job's
   NCCL settings and the plugin: check `NCCL_NET`, `FI_PROVIDER`,
   `LD_LIBRARY_PATH` and whether `libnccl-net*.so` is found. Setting
   `NCCL_NET` to the expected network makes NCCL fail instead of silently
   falling back ([NCCL env docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)).
3. EFA byte deltas near zero during an inter-node run confirm traffic did
   not cross EFA. Uneven deltas across devices or nodes point to specific
   devices or hosts.
4. If `Using network` is correct but `busbw` is lower, narrow it to hosts:
   run 2-node tests on pairs and look for the host common to every slow pair.
   A host that runs at the normal value with another host is cleared.
   See Incident 1 in [references/case-cards.md](references/case-cards.md).
5. Report: network line (expected vs seen), busbw (baseline vs now, same
   command), counter deltas, suspected hosts, and what is still undecided.
   Proposing that hosts are held out of the pool is for the user to approve.

## Checks to add before the next failure

- Before each job, check each node's GPUs and EFA devices, for example with
  the repository's
  [GPU Cluster Health Check Suite](https://github.com/awslabs/awsome-distributed-ai/tree/main/validation/gpu-cluster-healthcheck) or a
  [Slurm Prolog](https://slurm.schedmd.com/prolog_epilog.html#failure_handling)
  (a failing Prolog drains the node).
- At start-up, have each rank check that it sees the GPUs assigned to it and
  the EFA devices it needs, and fail fast otherwise.
- Register a stack-dump handler in every rank and DataLoader worker
  (`faulthandler.register(signal.SIGUSR1)`); see `gpu-collective-timeout`.
- A check that gave no verdict has not passed.
