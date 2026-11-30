---
name: gpu-xid-recovery
description: Decide whether a GPU training failure is a device or an application problem and which restart it needs. Reads NVRM Xid lines from the kernel log, matches their PCI address to the failed rank's GPU, reads nvidia-smi gpu_recovery_action (None, Reset, Reboot, Drain and Reset, Drain P2P, Bus Reset, System Reboot and others), and applies a restart decision table. Use when a CUDA error (device-side assert, illegal memory access, ECC, "GPU has fallen off the bus") appears before any timeout, when dmesg shows an Xid, or when a GPU is missing after boot.
license: MIT-0
compatibility: NVIDIA data-center GPUs on Linux; gpu_recovery_action needs nvidia-smi v570 or later. Python 3.8+ for the bundled script.
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Xid errors: device or application

If the working directory holds an evidence folder (`evidence-*/summary.md`,
from `gpu-job-triage`), start from it: it lists the earliest errors across
all ranks and each node's findings. Fetch only what it lacks.

## The key facts

- An Xid is an error report from the NVIDIA driver that
  [can indicate a hardware problem, an NVIDIA software problem or a user application problem](https://docs.nvidia.com/deploy/xid-errors/620/introduction.html).
  The Xid number alone does not decide which.
- The `GPU Recovery Action` field of `nvidia-smi` gives
  [the action that clears a fault that already happened](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
  `None` means the driver asks for no action, **not** that the hardware is healthy.

## Procedure

1. **Before any restart**, save the evidence. On the node of the failed rank:

   ```bash
   python3 scripts/collect_gpu_evidence.py --out gpu-evidence-$(hostname) --since "<job start time>"
   ```

   Take the job start from `sacct -j <job> --format=Start` or the first line
   of the job log; a time without a zone is read in the node's local time,
   as Slurm prints it. With `--since`, the script reads kernel messages of
   every boot since the job started, so a node that was rebooted, once or
   more, still shows its Xid lines; if the journal holds nothing from before
   the reboot, it says the history is undecided. Without `--since` it reads
   only the current boot.

   It is read-only. It saves the `NVRM: Xid` lines of the kernel log,
   `nvidia-smi --query-gpu=index,uuid,pci.bus_id,gpu_recovery_action --format=csv`,
   the compute-process table, and `nvidia-smi -q`, and prints which GPU each
   Xid line's PCI address belongs to. Reading the kernel log may need `sudo`;
   ask the user before using it.
2. From the job logs, record the **first** CUDA error with its rank, host,
   GPU UUID, PID and UTC time. Match it to the Xid lines by time, PID
   (Xid lines often carry `pid=`) and PCI address. Note whether the Xid is on
   the failed rank's GPU.
3. Find the NVIDIA guidance for the user's GPU model. For Ampere and newer,
   take the Xid lines through
   [the four steps of NVIDIA's Xid catalog](https://docs.nvidia.com/deploy/xid-errors/620/analyzing-xid-catalog.html),
   version 620.
4. Choose the restart from the table below and **propose** it. Before any
   action, the user must confirm with the cluster's operator which other jobs
   use the same GPUs or node, and use their platform's procedure to drain,
   reset or reboot. Never run `nvidia-smi --gpu-reset`, `scontrol reboot`,
   `reboot` or a node replacement yourself.

| Restart | When | How |
|---|---|---|
| Application only | Records show an application fault, old processes ended, every expected GPU reads `None`, no other device finding | Correct the code or input that failed, then start fresh processes from a trusted checkpoint |
| GPU reset | Field reads `Reset` | End every process on the GPUs to reset |
| Reboot | Field reads `Reboot` | An OS reboot is enough |
| Drain, then reset | Field reads `Drain and Reset` | Schedule no new work on the GPU. Jobs it does not affect may finish or reach a checkpoint; then reset the GPU |
| Drain peer-to-peer | Field reads `Drain P2P` | Schedule no new work, end the processes that use peer-to-peer traffic and turn off UVM persistence mode, then read the field again. If it still reads `Drain P2P`, reset the GPU |
| Bus reset | Field reads `Bus Reset` | End every process on the GPU, then reset it with a bus reset |
| System reboot | Field reads `System Reboot` | Reboot the system to restore the platform to a consistent state |
| Other value | Any other value, such as `Recover IMEX Domain` | Keep the job stopped and ask the cluster's operator |
| Not yet | Field reads `N/A` or the query fails, neither of which is `None` | Keep the job stopped and let other evidence, such as a missing GPU, decide the recovery |

The rows follow the descriptions of the field's eight values in the
[nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html), v620,
which lists `Recover IMEX Domain` without a description. `Drain and Reset`
differs from `Reset`: other work on the GPU may finish first, which matters
on a shared node.

## Platform notes

- [Slurm reboot in AWS PCS](https://docs.aws.amazon.com/pcs/latest/userguide/slurm-reboot.html):
  `scontrol reboot` keeps the instance
  [unless you set `nextstate=DOWN`](https://docs.aws.amazon.com/pcs/latest/userguide/slurm-reboot-faq.html);
  any other reboot makes AWS PCS replace it.
- [Amazon EKS node monitoring agent](https://docs.aws.amazon.com/eks/latest/userguide/node-health-nma.html)
  reports well-known Xid codes as a node condition and other codes only as
  events; [node auto repair settings](https://docs.aws.amazon.com/eks/latest/userguide/node-repair.html)
  decide the action.
- [SageMaker HyperPod deep health checks](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-resiliency-deep-health-checks.html)
  include an optional training test, `MultiNodeTrainingValidation`, on
  EKS-orchestrated clusters with supported EFA-enabled NVIDIA GPU instance
  types. On Kubernetes, reading the kernel log or running `nvidia-smi` on a
  node needs a privileged pod (`kubectl debug node/<node>` or the GPU
  operator's driver pod): propose it, and let the user start it.
- A GPU missing on every boot can follow the **host**, not the instance: a
  replacement that lands on the same host shows the same fault. See Card A in
  [references/case-cards.md](references/case-cards.md).

## Confirming recovery

Recovery is confirmed only by a new job: every expected GPU reads `None`, the
kernel log for that period holds no new Xid, the check that exposed the
fault passes, the job resumes from the chosen checkpoint and advances past
the step where the old job stopped, and the ranks' replica hashes match
(`gpu-replica-hash-check`).

## Worked examples

- [references/incident5-recorded-log.md](references/incident5-recorded-log.md):
  a recorded two-node run where an application assertion produced Xid 43;
  the PID on the first error matches the Xid line, every GPU read `None`,
  and fresh processes resumed on the same GPUs without a reset or reboot.
- [references/case-cards.md](references/case-cards.md): the same Xid number
  in two different investigations, and a GPU that disappears on every boot.
