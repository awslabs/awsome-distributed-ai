---
name: gpu-job-triage
description: Entry point for a distributed GPU training job (PyTorch, NCCL, EFA, Slurm or Kubernetes) that is slow, has stopped, hangs with no output, crashed with a CUDA or Xid error, or produced a result the user doubts. Maps the symptom to the first evidence to read and to the specialised skill to load next (gpu-collective-timeout, gpu-nccl-efa-baseline, gpu-xid-recovery, gpu-replica-hash-check, gpu-stop-cost). Gathers the evidence of a job (logs of all ranks, earliest error, node state) into one folder with a bundled read-only script. Use before restarting, rebooting or replacing anything.
license: MIT-0
compatibility: Linux GPU clusters with NVIDIA GPUs; works with any agent that reads SKILL.md (Claude Code, OpenCode, Kiro).
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
---

# GPU job triage

Use this when a distributed training job on the user's cluster is slow, has
stopped, or has produced a result they doubt. Pick the row that matches what
the user sees, read that evidence first, then load the named skill.

## Rules for every investigation

- **Collect before you restart.** A reboot, GPU reset, node replacement or
  job resubmission destroys evidence: kernel logs, GPU state and process
  stacks. Save them first.
- **Never act on shared resources without the user.** Do not drain, reset,
  reboot, cancel or replace a node or job yourself. Propose the action, say
  what it affects (other jobs on the same GPUs or node), and wait for the
  user to confirm. The cluster's operator decides what to restart.
- **A timeout line shows where ranks waited, not what failed first.** Always
  look for the earliest error across all ranks of one attempt, using
  timestamps from synchronized clocks.
- **A check that gave no verdict has not passed.** Report "undecided"
  rather than guessing.
- **Compare with a healthy run.** Many failures print no error and show
  only as a difference from a baseline the user recorded on the same cluster.
  Look for one (`baseline.json`, written by `record_baseline.py` of
  `gpu-nccl-efa-baseline`) before asking for anything. Never treat values
  recorded on another cluster, including a workshop's lab pair, as this
  cluster's baseline.

## Starting points

| What the user sees | First evidence to read | Load next |
|---|---|---|
| The job is slow, with no error | The NCCL `Using network` line, EFA byte counters and nccl-tests `busbw`, beside a healthy run | `gpu-nccl-efa-baseline` |
| Some ranks print a collective timeout | The earliest error, then the stack of each group member that printed none | `gpu-collective-timeout` |
| Every rank prints a collective timeout | The collective each rank waited in, then each node's kernel log before a reboot | `gpu-collective-timeout` |
| Progress stops and nothing prints | The stack of every rank and DataLoader worker | `gpu-collective-timeout` |
| A CUDA error comes before any timeout | The `NVRM: Xid` lines of that time and every GPU's `gpu_recovery_action` | `gpu-xid-recovery` |
| A GPU is missing from `nvidia-smi` | Kernel log of that boot, `lspci`, and whether a replacement lands on the same host | `gpu-xid-recovery` |
| Checks pass, but a result is doubtful (NaN on one node, drifting loss) | Every rank's hash of the same fixed matrix product, before any reduction | `gpu-replica-hash-check` |
| A job or node is about to be restarted | The last checkpoint the user trusts, and the UTC time the job reached it | `gpu-stop-cost` |

If a specialised skill is not installed, follow the "First evidence" column
directly and apply the rules above.

## Gather the evidence first

Fetch what you can yourself, and ask the user only for what is missing.

1. **Use what exists.** If the working directory holds an evidence folder
   (`evidence-*/summary.md`) or a `baseline.json`, read them first.
2. **Otherwise collect it**, with the user's permission, using the bundled
   script, which only reads and writes only into its output folder:

   ```bash
   # Slurm: finds the job's logs through sacct and scontrol
   python3 scripts/collect_job_evidence.py --job <job id> --logs '<path to per-rank logs>/*.log'
   # add node state (kernel log, GPU recovery actions, EFA counters, full disks), if allowed:
   #   --nodes-via ssh     (ssh to each node), or
   #   --nodes-via srun    (srun --overlap into the job; the job must still be running)
   #   --sudo              (read the kernel log through sudo -n; ask first)
   # No scheduler, or a post-mortem: point it at the files
   python3 scripts/collect_job_evidence.py --logs 'rank*.log' --kernel-log node-a.kern
   ```

   Run it where the logs are, for example on the login node over SSH, and
   copy it there first if needed. It writes `evidence-<job>/summary.md`:
   the transport lines, the earliest errors across all ranks sorted by time,
   which ranks printed a timeout and which printed none, each node's
   findings, and what it could not collect.
3. **Read `summary.md`, then the lines it points to.** Times marked `~` are
   borrowed from the nearest timed line above in the same file, so confirm
   the order from the raw lines when two candidates are close. `NCCL WARN`
   lines at start-up can be benign; judge them by what follows.
4. **Ask for the rest**, only what the chosen row needs and the evidence
   lacks:
   - Logs from **all** ranks, if only some were found.
   - Node names, instance type, GPU count per node.
   - Software versions: PyTorch, NCCL, aws-ofi-nccl, CUDA, NVIDIA driver.
   - Node state the script could not collect, as commands for the user to
     run.

## Report format

End each investigation with:

1. **Earliest evidence**: the first error with rank, host, GPU UUID and UTC time.
2. **Finding**: what the records show, and what they do not show.
3. **Unknowns**: what stayed undecided, and what record would decide it.
4. **Proposed action**: for the user to confirm, with its impact on other jobs.

Name the evidence folder in the report, so the next person starts from it.
