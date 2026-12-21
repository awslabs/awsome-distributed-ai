---
name: gpu-stop-cost
description: Plan recovery after a distributed GPU training job stops and work out what the stop cost in GPU-hours. Chooses the last trustworthy checkpoint (not always the newest), records the UTC times to keep, computes GPU-hours lost = T x N, and lists the checks that confirm a recovery. Use when a job or node is about to be restarted, after a crash loop, or when the user asks how much time or money a failure cost.
license: MIT-0
compatibility: Any checkpointed distributed training job on a GPU cluster.
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Recovery and its cost

If the working directory holds an evidence folder (`evidence-*/summary.md`,
from `gpu-job-triage`), start from it: it lists the earliest errors across
all ranks and each node's findings. Fetch only what it lacks.

## Choose the checkpoint

After a stop, load the **last checkpoint the user trusts**. After a wrong
value (NaN, a replica-hash mismatch, a suspected bad GPU) that may not be the
newest one: pick the last checkpoint saved before the first sign of the
fault. Ask the user if this is unclear; do not pick for them.

## Record the times

Before restarting, record in UTC, from logs rather than memory:

1. **Checkpoint reached**: when the job reached the progress saved in the
   restored checkpoint (the step it saved, not when the file was written, if
   they differ).
2. **Progress stopped**: the last step that completed, if a record shows it.
3. **Training runs again**: the first step after the restart completes.

Leave a time blank if no record shows it. Label any value that is an
estimate.

## Compute the cost

A stop costs `T` hours on each of the `N` GPUs that waited. `T` runs from
**checkpoint reached** until **training runs again**:

```text
GPU-hours lost = T x N
```

Example: the job reached the checkpoint at 10:00, training runs again at
11:00, and 256 GPUs waited in between, so the stop loses 256 GPU-hours.

```text
checkpoint reached        progress stopped            training runs again
       |---- discarded progress ----|-------- downtime --------|
       |<---------------------------- T ---------------------->|
```

The middle mark splits `T` into discarded progress and downtime **only** if a
record shows when progress stopped. Lengths are not to scale. In a crash
loop, `T` still runs from the restored checkpoint to the first attempt that
trains again.

To show money, multiply by the user's own per-GPU-hour price; ask for it
rather than assuming one.

## Confirm the recovery

Confirm with a **new** job, and report each item as passed, failed or not run:

- Every expected GPU reads `gpu_recovery_action` `None`.
- The kernel log for that period holds no new `NVRM: Xid`.
- The check that exposed the fault passes.
- The job resumes from the chosen checkpoint and advances past the step where
  the old job stopped.
- The ranks' hashes of the same fixed matrix product match
  (`gpu-replica-hash-check`).

## Context

[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), section 3.3.4
and Table 5, reports 419 unexpected interruptions in 54 days, so stop cost is
a recurring line item at scale. The crash-loop case in
[references/case-cards.md](references/case-cards.md) shows a 240-node job
that restarted repeatedly because one node saw zero GPUs.
