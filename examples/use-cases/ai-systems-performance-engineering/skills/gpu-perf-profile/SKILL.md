---
name: gpu-perf-profile
description: Find what limits one update of a distributed PyTorch training job, from a torch.profiler trace of the slowest rank, and decide whether a change actually helped. Splits the update into compute, NCCL, communication not overlapped with compute, and GPU idle, lists the top kernels, and compares repeated runs against their run-to-run spread. Use when the user asks what to change first, where the time goes, whether communication overlaps compute, or whether a tuning change made a difference.
compatibility: torch.profiler Chrome traces from PyTorch 2.x (ProfilerStep spans per update). Python 3.8+, standard library only.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Find the limit

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

- NCCL runs a collective on the GPU alongside computation, so a collective can
  overlap computation that does not need its result. Computation that needs
  the result waits until the collective finishes.
- A profile's kernel times show **when** kernels ran, not **which**
  computation waited for a collective. Time in which only NCCL kernels ran is
  a **hypothesis** about the wait.
- After a change that shortens a collective, check whether the **update**
  also finishes sooner. A shorter collective that was already overlapped
  gains nothing.
- The profiler adds work: take update **times** from runs without it.

## Procedure

1. **Profile one update after warm-up** with `torch.profiler`, calling
   `prof.step()` once per update so that each update gets a
   `ProfilerStep#N` span. Export a Chrome trace per rank
   (`prof.export_chrome_trace`).
2. **Read the slowest rank first**:

   ```bash
   python3 scripts/profile_breakdown.py trace-rank-*.json --update 4   # update 4 = ProfilerStep#3
   ```

   Updates count from 1, so update u is the span `ProfilerStep#<u-1>`
   (`--step N` picks a span by its own number). Without either, it reads the
   last complete update: the last span runs from the final `prof.step()` to
   `prof.stop()` and holds no update. It attributes each kernel to the update
   whose CPU code launched it, because GPU work runs after its CPU span. It
   prints compute busy, NCCL busy, communication not overlapped, GPU idle and
   the top kernels on each rank, then names the slowest. It only reads the
   traces.
3. **Interpret:**

   | Large share | Likely limit | Next |
   |---|---|---|
   | Communication not overlapped | Collectives on the critical path | Check the transport first (`gpu-perf-collective-path`): a Socket fallback is the usual cause; then overlap and bucket sizes |
   | Compute, with eager attention in the model | Possibly attention: kernel names cannot separate attention GEMMs from projection GEMMs | `gpu-perf-attention`, and mark attention with `record_function` ranges to measure it |
   | GPU idle | Input pipeline, host work or synchronization | Profile the CPU side; check the data loader |
   | Compute, spread over GEMMs | The model's arithmetic | Compare MFU with the GEMM ceiling (`gpu-perf-mfu`) |

4. **Change one setting per run**, and repeat the changed and the unchanged
   run on the same allocation. Then:

   ```bash
   python3 scripts/compare_runs.py --before 41.2 40.8 41.5 --after 38.9 39.4 39.1   # seconds per update, 3+ runs each
   ```

   It reports "shown" only when every run with the change beats every run
   without it; otherwise the difference is within the spread and the verdict is
   "not shown". Until then, the measurement has not shown an effect.

## Read more

[Holistic Trace Analysis](https://hta.readthedocs.io/en/latest/source/features/temporal_breakdown.html),
Meta, version 0.6.1, Temporal Breakdown: compute, non-compute and idle time
per rank.
