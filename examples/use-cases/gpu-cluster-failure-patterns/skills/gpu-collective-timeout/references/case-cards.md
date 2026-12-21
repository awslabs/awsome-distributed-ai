# Case cards: timeouts, hangs and the earliest error

> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. Times are relative to the first line of each excerpt unless noted. Try the questions before reading the answer.

## Incident 2: Why did my job stop with a collective timeout?

### Local disk writes fail on most of a cluster

**Symptom.** Training stopped on most nodes of a cluster because every write to the local NVMe disk returned `Input/output error`, while the service dashboard showed every node healthy.

**Context.** A SageMaker HyperPod cluster of 55 ml.p5.48xlarge nodes, orchestrated by Amazon EKS, ran three PyTorch training jobs. Each job copies its model to the node's local NVMe disk, mounted at `/opt/dlami/nvme`, before training starts. The customer ran a probe (`mkdir`, `touch`, `bash`) on every ready node and got the same error from each command. Nodes that replaced failed ones failed the same way.

In the excerpt:

- `<cmd>` stands for the probe command, and `<day 1>` is the day the node condition first appeared.
- The last line comes from a second record of the same case and is a kernel message from the same nodes.
- The `Usable cluster` line does not say what its count of 77 covers.

```text
mkdir /opt/dlami/nvme/cache/prob
# → mkdir: cannot create directory: Input/output error
dmesg | grep "device dm-0"
# → EXT4-fs error (device dm-0): __ext4_find_entry:1683: inode #2: comm <cmd>: reading directory lblock 0
# → Buffer I/O error on dev dm-0, logical block 0, lost sync page write
| Filesystem | OK | FAIL |
|---|---|---|
| Container root (overlay → EBS) | 55/55 | 0 |
| `/opt/dlami/nvme` (LVM ephemeral) | **4/55** | **51/55** |
- `KernelDeadlock=True since <day 1>` — latent for 2 weeks, escalated cluster-wide ~<day 14> 23:00 UTC
- 3 production PyTorchJob trainings (256 / 64 / 64 ranks) blocked — model staging (rclone to NVMe) fails immediately
- Usable cluster: 77 → 57 → 3 in past 2 hours; SageMaker autohealing decommissions but replacements often inherit same defect
- Check all nodes on SageMaker dashboard, but all nodes are healthy

Kernel Message: EXT4-fs (dm-0): Remounting filesystem read-only
```

**Questions.**

1. Which record is dated earliest? The probe and kernel lines carry no times. Read in order of cause, which layer do they show failing first: the training job, the file system or the block device under it?
2. Replacement nodes failed the same way, and the dashboard showed every node healthy. Would replacing more nodes help, and why?
3. Most nodes failed within about two hours. What kind of change reaches every node at once, and what would you list on one failing node before you replace it?

#### Answer: Local disk writes fail on most of a cluster

**What was found.** The customer had installed the Amazon EKS add-on for the EC2 Local Instance Store CSI driver. The driver runs as a DaemonSet on every node. At startup it deleted the existing NVMe namespace on the instance-store devices so that it could manage them itself. That namespace held the LVM volume group that the HyperPod machine image builds at boot. The block device under the mounted ext4 file system (`dm-0`) therefore disappeared, and every write to `/opt/dlami/nvme` failed. Because the driver runs on every node, the nodes failed together, and a replacement node failed once the driver started on it.

**Hypotheses that were wrong.** Failed NVMe drives: the drives were found healthy. Damaged LVM metadata from a boot script: the customer reported that no boot script had changed and that the nodes ran the standard HyperPod machine image.

**What was done.** The customer removed the add-on, and the cluster recovered. The jobs moved to `hostPath` volumes. The [Amazon EKS User Guide page for the driver](https://docs.aws.amazon.com/eks/latest/userguide/lis-csi.html#lis-csi-considerations) warns that installing it erases all data on the instance-store disks, and asks you to back up first any data that LVM or a file system manages there.

**What stayed unknown.** What the training jobs themselves printed. The case holds only that the model copy failed. Why the `KernelDeadlock` condition appeared two weeks earlier. The case treats it as a possible first effect of installing the add-on, which was not confirmed.

**Answers.** (1) The `KernelDeadlock` node condition, dated two weeks before the failure. The probe and kernel lines carry no times, so they are read in order of cause: the buffer I/O error on `dm-0` shows the block device failing, the EXT4 errors show the file system on it failing, and the job's failed model copy follows from both. (2) No. A replacement node inherits whatever every node runs at startup, and the dashboard did not see the failure, so a healthy status does not clear a node. (3) Something installed or configured on every node, such as an add-on, a DaemonSet or a boot setting. On one failing node, list what changed recently: the DaemonSets and add-ons it runs, and what owns the device under the mount (`lsblk`, the LVM volume group).

**Tie to Incident 2.** In Incident 2 the waiting ranks' watchdog lines pointed at communication, and the earlier write error, in the rank that never arrived, named the cause. Here the first error is two layers below the job, and the recovery removes what changed on every node. Replacing nodes repeats the failure while that change remains.

## Incident 3: Why did my job stop making progress?

### A job that showed as running for 19.8 hours

**Symptom.** A fine-tuning job showed `InProgress` for 19.8 hours, no rank printed an error, and no step ever completed.

**Context.** One ml.p5.48xlarge instance with 8 GPUs ran a managed fine-tuning recipe as a SageMaker training job. The excerpt has two blocks:

- First block, first line: the status that the training-job API reports. It is the only line the customer saw.
- First block, other lines: the job's own log, read later by the service team. On a self-managed job they would be the job's ordinary output. The dataset lines printed about 10 minutes before the weight restore. From 2 minutes after the restore, the two warnings repeated every 2 minutes on all 8 ranks until the job was stopped, and the excerpt shows them near the end. `<model-name>` replaces the model's name.
- Second block: a different case, for comparison, a 64-rank job on eight p5.48xlarge nodes. Its two lines were printed 30 minutes after that job hung. `t+` is the time since the ranks started.

```text
Status observed: InProgress | Failure reason: null | Ended: null | Secondary status: Training
[dataset_validator.py:104:run] Set min_records to 32 for <model-name>
[dataset_processor.py:85:run]  Training samples after conversion: 64
[dataset_processor.py:94:run]  Validation samples after conversion: 16
[NeMo I megatron_strategy:848] Finished restoring from RestoreConfig(path='/tmp/pretrained_dcp_checkpoint', ...)
[pt_data_module.py:750:val_dataloader] [5] Using evaluation sets ['custom_validation_val'].
[WARNING] [utils.py:1481:report_stall_warning] [0] Pipeline `custom_validation_val` has received
  no data for 7.19e+04s (1 iterators obtained, avg/min/max loading time 0/0/0s for 0 items,
  avg/min/max yield time 0/0/0s for 0 yields).
[WARNING] [custom_validation_val] [broadcasting_data_loader.py:255:__iter__] [1..7]
  No new element could be read within 71280s.
[checkpoint_sidecar.py:541:_list_s3_checkpoints_memhf] scan result — 0 complete checkpoint(s) out of 0 step dir(s) found
```

```text
[5]:[rank37]:[E t+00:30:47.095362573 ProcessGroupNCCL.cpp:683] [Rank 37] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=12, OpType=BROADCAST, NumelIn=155713536, NumelOut=155713536, Timeout(ms)=1800000) ran for 1800011 milliseconds before timing out.
[5]:[rank37]:[E t+00:30:47.098240641 ProcessGroupNCCL.cpp:2241] [PG ID 0 PG GUID 0(default_pg) Rank 37]  failure detected by watchdog at work sequence id: 12 PG status: last enqueued work: 13, last completed work: 11
```

**Questions.**

1. Where do the ranks of the first job wait, and which lines tell you?
2. In the comparison case the watchdog fired after its 30-minute timeout. What state were its ranks in, and why did no watchdog fire in the first job in 19.8 hours?
3. The validator set a minimum of 32 records for training. How many validation samples were there, and which change would turn this wait into an error within a minute?

#### Answer: A job that showed as running for 19.8 hours

**What was found.** The validation set held 16 samples after conversion. The job was set to a global batch of 32 samples and 2 validation batches. The first analysis put the need at 64 validation samples, 32 for each of the 2 batches. The later analysis named the cause as a validation set smaller than one global batch of 32. Both counts are larger than 16. The training channel had a minimum-records check, and the validation channel skipped it. The data loader that broadcasts each batch to all ranks then waited for a batch it could never assemble, without raising an error. The job stayed `InProgress` until it was stopped after 19.8 hours.

**What was done.** The fix applies the minimum-records check to the validation set too. In testing, the same input now fails in about 40 seconds at the dataset validation step. Until the fix shipped, the workaround was a validation set of at least 32 records, or no validation channel.

**What stayed unknown.** The data loader's exact blocking condition, which the service team inferred from the logs and did not read in the code. The record also does not show how a validation set of 32 to 63 samples behaves.

**The comparison case.** Eight p5.48xlarge nodes hung at the 12th collective, a broadcast of 155,713,536 elements, after 11 smaller collectives had completed. Every rank had enqueued the broadcast (`last enqueued work: 13, last completed work: 11`), so the watchdog's 30-minute timeout fired on every rank. The team found that NCCL's mixed path of NVLink peer-to-peer and EFA deadlocked on this broadcast, and that `NCCL_P2P_DISABLE=1` avoided it. Why the deadlock happened on that instance type, and not on a newer one with the same settings, was not established.

**Answers.** (1) In the validation data loader, right after the weights were restored: the loader of `custom_validation_val` received no data, and ranks 1 to 7 could read no new element. (2) In the comparison case every rank was inside collective 12, which the watchdog was timing. In the first job no line shows a collective in flight. The ranks waited for input, and nothing timed that wait. (3) 16 samples, fewer than one global batch of 32. A minimum-records check on the validation set turns the wait into an error at start-up. A deadline on the data loader's wait turns it into an error when the deadline passes, which is after a minute with `DataLoader(timeout=60)` as in the lab.

**Tie to Incident 3.** In Incident 3 every rank waited in the DataLoader before its next collective, so no watchdog fired and `squeue` kept showing the job in state `R` (running). Here the ranks waited for input in the validation data loader, and nothing timed that wait for 19.8 hours. The comparison case shows that a wait inside a collective does print a watchdog line.

## Incident 6: Why did my job fail partway through training?

### Every worker aborts with an EFA error

**Symptom.** Every worker of an 8-node training job aborted within a few minutes, and each printed an EFA error.

**Context.** Eight p5en.48xlarge instances on a Kubernetes cluster ran a JAX training job whose input pipeline uses PyTorch DataLoader worker processes. The case was opened as a repeated hardware problem. The first three lines come from one node's kernel log and from the job's log on that node. The NCCL and coordination lines were printed one to three minutes later, and `node-B` replaces the peer's address in them. All 8 workers then exited with SIGABRT.

```text
t+0s   oom-kill:constraint=CONSTRAINT_NONE,nodemask=(null),task=pt_data_worker,pid=729057,uid=1001
t+0s   Out of memory: Killed process 729057 (pt_data_worker) total-vm:780284888kB, anon-rss:526790172kB
t+13s  RuntimeError: DataLoader worker (pid 1552) is killed by signal: Killed.
  [c10d] socketProgressOpt: Call to send to node-B<50817> failed:
  Connection reset by peer
  NCCL WARN NET/OFI Request 0x7f2adc027f10 completed with error.
  RC: 107. Error: 9 (Bad queue pair (QP) number
  (QP does not exist or is in error state))
  E coordination_service.cc:1839] The following tasks are unhealthy
  (stopped sending heartbeats)
  F client.h:88] Terminating process because the JAX distributed service
  detected fatal errors.
```

**Questions.**

1. Which line comes first in time, and which component does it name?
2. Which kernel records and EFA checks would help you distinguish a device fault from a lost peer? Are those records in this excerpt?
3. Would rebooting or replacing that node prevent the next stop? What would you change instead, and how would you confirm the change?

#### Answer: Every worker aborts with an EFA error

**What was found.** On one node, four DataLoader worker processes had grown to about 1.8 TB of the node's roughly 2 TB of memory, and the kernel's OOM killer killed one of them. The job's processes on that node then died, and the other nodes' NCCL connections to it failed. That failure is the `Bad queue pair` error every worker printed, so the EFA error was a consequence of the OOM kill.

**What was done.** The engineers recommended fewer DataLoader workers (`num_workers`) and a smaller prefetch.

**What stayed unknown.** Whether a later run with fewer workers completed. The case holds only the recommendation.

**The rest of the same case.** The case held three more stops of the same team's jobs, and only one of them was a device fault. A GPU on one node of a 384-node job could not be initialized after GPU and NVLink errors had appeared in that node's kernel log, so the job saw 3071 devices instead of 3072. A reboot brought the node back clean. In another stop, all 384 workers called an experiment-tracking service at once, received HTTP 429 and died. In the last, one worker's data pipeline yielded no samples, so that worker never reached the collective and the other 383 waited inside it.

**Answers.** (1) The kernel's OOM killer named a `pt_data_worker` before the peers lost their connections. (2) To test the EFA hypothesis, look for a driver event at the time of the stop and read the EFA enumeration and loopback checks. This excerpt contains neither check's result. (3) Replacing the node would leave the job's memory demand unchanged. To test the engineers' recommendation, watch memory use and training progress in a fresh run with fewer workers and less prefetch. The case does not record that run.

**Tie to Incident 6.** In Incident 6 every rank reported at once, so the device carrying every rank's traffic was the first hypothesis, and the kernel log and the checks then named the part. Here the same reading of the kernel log named the OOM killer. The recovery is a change to the job, which a fresh run has to confirm.

### Card B: a hang that one setting switches on and off

**Symptom.** NCCL `all_reduce` hangs with one NCCL setting and completes with the other, while every NVLink reports healthy.

**Context.** One p6-b300.48xlarge instance, whose 8 GPUs connect through NVSwitch, in a Capacity Block. [`NCCL_NVLS_ENABLE=1`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable) turns on NVLink SHARP (NVLS), with which NCCL offloads collectives such as all-reduce to the NVSwitch. With `NCCL_NVLS_ENABLE=0`, NCCL does not use NVLS, and the collective runs over the same NVLinks without the NVSwitch's reduction.

The first five lines summarize the customer's comparison. In the test that follows, `INIT…` marks the point before `init_process_group`. A successful run would print `FIRST ALLREDUCE OK` after a small all-reduce, then a timing line every 200 large all-reduces. The ranks printed `INIT…`; no success or timing line appeared before the customer interrupted the test about 11 minutes later.

```text
NCCL all_reduce operations hang when NCCL_NVLS_ENABLE=1, but succeed with NCCL_NVLS_ENABLE=0.
All 8 GPUs report all 18 NVLinks healthy at 53.125 GB/s per link.
Remapping Failure Occurred: No (all 8 GPUs)
Remapped Rows: None
Customer confirmed these are the same UUIDs after terminate/relaunch — proving same physical host.
W t+00:00:00.000000 1 torch/distributed/run.py:851] *****************************************
[rank 0] INIT…
[rank 5] INIT…
[rank 6] INIT…
[rank 4] INIT…
[rank 2] INIT…
[rank 7] INIT…
[rank 3] INIT…
[rank 1] INIT…
^CW t+00:11:24.155000 1 torch/distributed/elastic/agent/server/api.py:739] Received 2 death signal, shutting down workers
```

**Questions.**

1. Which part of the communication path does the hang point to, and which records tell you?
2. Why do healthy NVLinks not clear the host?
3. Which action is a mitigation and which is the fix, and how would you confirm the fix?

#### Answer: Card B: a hang that one setting switches on and off

**What was found.** The instance hung in its first NCCL operations when NVLS was enabled and ran with it disabled, while every link and memory report was clean. A second instance in the same Capacity Block, on other hardware, ran the same workload.

**What was done.** The host was isolated, removed from service for repair, and the instance moved to other hardware.

**What stayed unknown.** The cause of the hang. Whether the customer's workload ran cleanly after the move. The record does not show the passing run with `NCCL_NVLS_ENABLE=0`, or which setting the reproducer run used.

**Answers.** (1) The NVLink SHARP path through the NVSwitch: the same collective hangs with NVLS on and completes with it off, and all 18 NVLinks of every GPU report healthy. (2) The link reports cover each GPU's NVLinks to the NVSwitch, which both settings use. They say nothing about the reduction inside the NVSwitch, which only NVLS uses, and the hang appeared only with NVLS enabled. The UUID line shows that each relaunch came back on the same host. (3) `NCCL_NVLS_ENABLE=0` is a mitigation: it keeps jobs running without the NVSwitch reduction while the host stays as it was. The fix chosen in this case was moving the instance to other hardware. Confirm it by recording GPU UUIDs that differ from the old host's and by running the same reproducer with NVLS enabled until it prints `FIRST ALLREDUCE OK` and its timing lines.
