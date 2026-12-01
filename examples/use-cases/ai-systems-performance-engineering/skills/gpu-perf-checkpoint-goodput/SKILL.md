---
name: gpu-perf-checkpoint-goodput
description: Choose how a distributed PyTorch training job saves checkpoints, and measure what saving and an interruption cost, as training goodput (retained progress rate over the fault-free rate). Covers synchronous and asynchronous saves with PyTorch Distributed Checkpoint (DCP), when a save counts as complete, testing a restore, a first estimate of the save interval, and matching saves to Lustre and EFA node counters in Grafana. Use when the user asks how often to checkpoint, whether async saving helps, what an interruption costs, or why the dashboard shows write spikes.
compatibility: PyTorch 2.9 Distributed Checkpoint; FSx for Lustre or other shared storage; Prometheus/Grafana node counters optional. Python 3.8+ for the calculator.
license: MIT-0
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Checkpoints and training goodput

**Ask before running anything.** Benchmarks, profiling runs, nccl-tests and changes to
environment variables use the cluster's GPUs and can affect other jobs: propose the
command and its effect, and let the user run or approve it. Reading files the user gave
you needs no approval.

## The key facts

- A **complete checkpoint** holds the progress up to its save start, and only
  once
  [all the state of this save is on storage that survives the failure you plan for and its success is recorded](https://mlsysbook.ai/vol2/07_fault_tolerance/07_fault_tolerance.html#sec-fault-tolerance-reliability-reliability-synchronous-vs-asynchronous-checkpointing-ecc1).
  After an unplanned stop the job resumes from the last complete checkpoint,
  and repeats the work since its save start.
- **Retained progress rate** = tokens of the updates that the last complete
  checkpoint holds, less those of the state the interval started from, ÷ the
  interval's wall time. End the interval **after the last save is complete**,
  and compare ways of saving over intervals with the same start and end.
- **Fault-free rate** = tokens per second of the same job with the same
  allocation, configuration and work per update, over consecutive updates
  after warm-up, with no saves and no profiler.

  > [training goodput](https://mlsysbook.ai/vol2/backmatter/appendix_reliability.html#sec-appdx-reliability-foundations-goodput) = retained progress rate ÷ fault-free rate

  Even a run without saves stays below 1, because its interval also holds
  start-up and warm-up.

## Procedure

1. **Save correctly with DCP:**
   - With `async_save` of
     [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html),
     do not modify the state you passed
     [until DCP has finished its local copy, the staging](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/staging.py#L93-L97).
   - Write each save to a **new directory**: in PyTorch 2.9 DCP's file-system
     writer
     [overwrites an existing checkpoint by default](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/filesystem.py#L585-L611).
   - Record each save's start and its completion. Call it complete only then,
     and **test a restore**.
2. **Measure goodput** for each way of saving, over the same interval:

   ```bash
   python3 scripts/goodput.py --initial-tokens 0 --retained-tokens <tokens in last complete checkpoint> \
     --seconds <interval> --fault-free-tps <rate of the no-save run>
   ```

   It warns when goodput exceeds 1, which means the fault-free run is not a
   fair reference.
3. **Choose the interval.** A first estimate of the time between saves is
   Young's, sqrt(2 × cost of one save × mean time between failures), which
   Daly refines
   ([Reddi, section 7.8.1](https://mlsysbook.ai/vol2/07_fault_tolerance/07_fault_tolerance.html#sec-fault-tolerance-young-daly)):

   ```bash
   python3 scripts/goodput.py --save-seconds 30 --mtbf-hours 24
   ```

4. **Match saves to node counters** when the user reads a dashboard: see
   [references/counters-and-panels.md](references/counters-and-panels.md). A
   rise in Lustre writes shows a save passing through the clients; it does not
   show that a checkpoint is complete.
5. **Report** the goodput of each way of saving with both intervals stated,
   the save interval proposed, and the restore test's result. The user
   changes the job; do not delete or move checkpoints yourself.

## Worked example

[references/example-g7.md](references/example-g7.md): synchronous and
process-mode saves and an interruption, from the AIM347 lab.
