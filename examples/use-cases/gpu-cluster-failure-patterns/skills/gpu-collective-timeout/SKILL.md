---
name: gpu-collective-timeout
description: Diagnose a PyTorch distributed job that stopped with an NCCL collective timeout ("Watchdog caught collective operation timeout", WorkNCCL, ProcessGroupNCCL), or that hangs with no output and no progress. Finds the earliest error across ranks, reads the stacks of ranks that printed no timeout, compares the collectives each rank called, and saves node evidence before any reboot. Use when some or all ranks time out, or a job shows as running but no step completes.
license: MIT-0
compatibility: PyTorch 2.9 to 2.15 with the NCCL backend, on Linux GPU clusters (Slurm or Kubernetes).
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Collective timeouts and hangs

If the working directory holds an evidence folder (`evidence-*/summary.md`,
from `gpu-job-triage`), start from it: it lists the earliest errors across
all ranks and each node's findings. Fetch only what it lacks.

## The key fact

A collective timeout records **where the ranks waited**. It does not record
**what failed first**.

In PyTorch's NCCL backend, each rank's watchdog checks a deadline
([10 minutes by default](https://docs.pytorch.org/docs/2.15/distributed.html))
only for operations PyTorch has enqueued for it to watch. A rank with
nothing enqueued has no deadline to check, so it prints **no** timeout line.
With `TORCH_NCCL_BLOCKING_WAIT=1`, no watchdog runs and the caller's `wait()`
checks the deadline.

Three patterns, for one process group that runs only collectives, in eager mode:

| Pattern | What it usually means |
|---|---|
| **Some** ranks print a timeout; one or more print nothing | The silent ranks never reached the collective: they crashed, hung earlier, or are stuck in non-collective code (data loading, I/O, Python) |
| **Every** rank prints a timeout | All ranks entered a collective that could not complete: network or device trouble, a peer that died, or mismatched collectives |
| **No** rank prints anything and progress stops | Nothing is enqueued anywhere: a hang before the collective (DataLoader worker, deadlock, file system), so read stacks |

## Procedure

1. **Find the earliest error.** Collect logs from every rank of one attempt.
   Using timestamps from synchronized clocks, find the earliest error line
   across all ranks and read the lines around it on the rank that printed it.
   Later errors on other ranks (EFA errors, `Connection closed by remote peer`,
   timeouts) are often consequences.
2. **Read the silent ranks.** In the process group that timed out, read the
   last lines and the stack of each rank that printed **no** timeout line, to
   learn whether it reached the collective the others waited on.
   - If the job is still running, dump Python stacks (see "Getting stacks").
3. **Compare the collectives.** Across the ranks of that group, compare the
   collective each called at the same point in the group's sequence, because
   [a mismatch of collective type or message size can hang](https://docs.pytorch.org/docs/2.15/distributed.html#other-nccl-environment-variables).
   - One timeout line can cover several NCCL calls that PyTorch issued
     together, and it does not show their sizes.
   - Record **mismatch** if two calls conflict, **match** if all ranks agree,
     or **undecided** otherwise. Do not guess.
4. **Before any reboot**, save each node's kernel log with UTC times
   (`journalctl -k -o short-iso-precise --utc`; `dmesg -T` prints local
   time and only the current boot) and run its GPU and EFA checks. Look for OOM kills,
   `NVRM: Xid`, EFA, NVMe or file-system errors. If an Xid appears, load
   `gpu-xid-recovery`.
5. Report the earliest error, the per-rank stack findings, the
   match/mismatch/undecided verdict, and the node findings. Propose any
   restart to the user; do not perform it.

## Getting stacks

Ask the user to add this at start-up in every rank, and in every DataLoader
worker through `worker_init_fn`, before the next run:

```python
import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)
```

Then `kill -USR1 <pid>` prints that process's Python traceback to stderr.
**Warning:** without a registered handler, SIGUSR1's default action
[terminates the process](https://man7.org/linux/man-pages/man7/signal.7.html).
Never send it to a process unless the user confirms the handler is installed.

If the handler is not installed, `py-spy dump --pid <pid>` (if available on
the node) reads a stack without a handler: it attaches with ptrace, which
pauses the process briefly and may need root or ptrace permission. Ask
before running either on a production job.

## Version note

The NCCL backend that is the default from
[PyTorch 2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) is a
rewrite. [Its timeout line](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp)
lacks the `SeqNum` that
[the legacy backend's line](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
prints, for example:

```text
[Rank 13] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=607, OpType=_ALLGATHER_BASE, NumelIn=1, NumelOut=16, Timeout(ms)=30000) ran for 30016 milliseconds before timing out.
```

On 2.15 and later, align ranks by their logs and stacks instead of `SeqNum`.

## Worked examples

[references/case-cards.md](references/case-cards.md) holds production
cases: local-disk failure behind a timeout, a job "running" for 19.8 hours
with no step, an OOM-killed DataLoader worker that surfaced as EFA errors on
every node, and a hang that `NCCL_NVLS_ENABLE` switches on and off. Read the
one closest to the user's symptom.
