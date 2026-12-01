---
name: gpu-perf-nccl-protocol
description: Decide whether to fix NCCL's protocol (NCCL_PROTO) for a job over EFA, by comparing nccl-tests with NCCL's own protocol choice and with one protocol at the job's message sizes, and by reading which algorithm and protocol NCCL chose per call. Use when collectives at some message sizes are much slower than at others, when a job sets NCCL_PROTO and the user asks why, or before setting NCCL_PROTO on a new instance type.
compatibility: NCCL 2.30 with aws-ofi-nccl over EFA; nccl-tests. Python 3.8+, standard library only, for the comparison.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# NCCL protocols

## The key facts

- NCCL moves data with one of three protocols, **LL, LL128 and Simple**, and
  picks the algorithm (Ring or Tree) and the protocol with the
  [lowest estimated time](https://github.com/NVIDIA/nccl/blob/v2.30.4-1/src/enqueue.cc#L1940-L1958)
  for each call. [`NCCL_PROTO`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-proto)
  limits which it may use.
- NCCL's documentation **advises against setting `NCCL_PROTO`**: set it only
  where a measurement on the same nodes shows NCCL's estimate is wrong, and
  record why.
- With `NCCL_DEBUG_SUBSYS` including `TUNING`, rank 0 logs each call's
  `Bytes -> Algo <a> proto <p>`, so the choice can be read rather than guessed.

## Procedure

1. **Run the same nccl-tests twice** on the job's nodes, over the job's
   message sizes, with the job's EFA settings (for example
   `OFI_NCCL_PROTOCOL=RDMA`): once with `NCCL_PROTO` unset, once with one
   protocol (for example `Simple`), each with `NCCL_DEBUG=INFO` and
   `NCCL_DEBUG_SUBSYS=INIT,NET,ENV,TUNING`. Save each run's output.
2. **Compare size by size**:

   ```bash
   python3 scripts/protocol_compare.py choice.txt simple.txt --labels "NCCL choice" "NCCL_PROTO=Simple"
   ```

   It prints both bus bandwidths per size and marks sizes where one run is
   more than 10 % faster.
3. **Read what NCCL chose** at the slow sizes, from the TUNING lines (the
   `gpu-perf-collective-path` skill's `nccl_path.py` lists them), and check
   that every rank of the fixed run read the setting (`NCCL_PROTO set by
   environment`).
4. **Repeat both runs** before trusting a difference near the margin, then
   confirm in the job itself: a faster collective helps only if it was on the
   critical path (`gpu-perf-profile`).
5. **Propose** setting `NCCL_PROTO` only for the measured case, with the
   evidence. Do not set it on the cluster yourself.

## Worked example

[references/example-g7.md](references/example-g7.md): on two g7.48xlarge,
NCCL's own choice ran LL from 1 to 8 MiB at a fraction of Simple's rate.
