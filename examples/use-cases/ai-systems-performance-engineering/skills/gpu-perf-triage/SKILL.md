---
name: gpu-perf-triage
description: Entry point for tuning a distributed PyTorch training or serving job on GPU instances with EFA. Maps what the user wants to decide (how far from peak, what to change first, whether collectives use EFA, whether a fused attention kernel ran, how to save checkpoints, what decode rate to expect, which NCCL protocol to use) to the first evidence to read and the specialised skill to load next. Use when a job is slower than expected, before changing a setting, or when comparing two configurations.
license: MIT-0
compatibility: NVIDIA GPU instances with EFA, PyTorch 2.9 or later, NCCL with aws-ofi-nccl; works with any agent that reads the SKILL.md format.
metadata:
  source: "AWS re:Invent 2026 AIM347 - AI Systems Performance Engineering on AWS: A practitioner's deep dive"
  revision: "2026-11-22"
---

# GPU performance triage

Use this when the user wants a distributed GPU job to run faster or to cost
less, or wants to know whether a change helped. Pick the row that matches the
decision, read that evidence first, then load the named skill.

## Rules for every measurement

- **Count useful work in tokens**, meaning next-token targets, and time it
  over the same consecutive updates on every rank, after warm-up.
- **Change one setting per run**, and repeat the changed and the unchanged
  run on the same allocation. Until the repeats separate the difference from
  the run-to-run spread, the measurement has not shown an effect.
- **A profile shows when kernels ran, not why.** Time in which only NCCL
  kernels ran is a hypothesis about waiting, not a proof.
- **Take update times from runs without the profiler**, because the profiler
  adds work.
- **Ask before running anything, and never change a cluster yourself.**
  Benchmarks, profiling runs, nccl-tests and changes to settings, images or
  nodes use GPUs that other jobs may need. Propose the command or change and
  its expected effect, and let the user run or approve it.
- **Report what stayed undecided** rather than guessing.

## Starting points

| What the user wants to decide | First evidence to read | Load next |
|---|---|---|
| How far the job is from its GPUs' peak | Tokens per second and MFU, beside each GPU's GEMM rate | `gpu-perf-mfu` |
| Which part of the update to change first | A profile of one update on the slowest rank | `gpu-perf-profile` |
| Whether the collectives crossed EFA | `Using network`, `Using transport protocol`, `Selected provider`, then the EFA counters | `gpu-perf-collective-path` |
| Whether a fused attention kernel ran | The attention operators in a profile of the run | `gpu-perf-attention` |
| Which way of saving checkpoints to choose | Each save's start and completion, and the fault-free rate | `gpu-perf-checkpoint-goodput` |
| Whether node counters show the saves | The Lustre write rate beside the save times in the log | `gpu-perf-checkpoint-goodput` |
| How fast a model can decode when served | Seconds per decode step, the weight bytes and the GPU's memory-read rate | `gpu-perf-decode-mbu` |
| Whether to set `NCCL_PROTO` | nccl-tests with NCCL's own choice and with one protocol, at the job's message sizes | `gpu-perf-nccl-protocol` |

If a specialised skill is not installed, follow the "First evidence" column
directly and apply the rules above.

## Gather before asking

Look in the working directory first for what the user already has: training
logs with the NCCL `INFO` lines, a `torch.profiler` trace (`*.json` with
`traceEvents`), per-update timings, nccl-tests output, EFA counter snapshots,
checkpoint logs. Ask only for what the chosen row needs and is missing:

- The model's parameter count, layer count, hidden size and sequence length.
- GPU model, GPUs per node and node count.
- The global batch, the microbatch and how the model is sharded.
- Software versions: PyTorch, NCCL, aws-ofi-nccl, CUDA, driver.

## Report format

End each analysis with:

1. **Measurement**: the numbers, how they were taken, and over which interval.
2. **Finding**: what limits the job, and what the evidence does not show.
3. **Unknowns**: what stayed undecided, and what run would decide it.
4. **Proposed change**: one setting, its expected effect, and how to confirm
   it with repeated runs.
