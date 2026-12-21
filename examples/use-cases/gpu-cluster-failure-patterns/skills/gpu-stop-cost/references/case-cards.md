# Case card: a crash loop and what it cost

> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. Times are relative to the first line of each excerpt unless noted. Try the questions before reading the answer.

## The whole hour: a job that crash-loops on a closed connection

### A job that crash-loops on a closed connection

**Symptom.** A 240-node training job failed again and again, and its workers reported `Connection closed by remote peer`.

**Context.** The job ran on about 240 p6-b200.48xlarge nodes of a Kubernetes cluster and restarted automatically after each failure, about every 2 minutes. The team first suspected two worker pods. Each of their logs held only 11 lines, all from the init script, with no Python output. Every other worker had 33 to more than 850 lines, including Python tracebacks with NCCL errors. The team cordoned those two nodes, so that Kubernetes scheduled no new pods on them. The lines below are the team's description of the failure. `node-A` replaces the host name in the NCCL message.

```text
We have a 240-node 45B distillation job on the … P6-B200 cluster that is stuck in a crash loop 
(18+ restarts in 50 minutes, each cycle ~2 min). The job crashes during NCCL communicator setup 
with "Connection closed by remote peer node-A".
- Crash pattern: NCCL broadcast fails at trainer.__setup_profiler() → strategy.broadcast(dirpath)
  with "socketProgress: Connection closed by remote peer node-A"
```

**Questions.**

1. Which ranks report `Connection closed by remote peer`, and where were they when it printed?
2. Is a pod that printed nothing a good first suspect here? Whose logs do you search, and for which line, before you cordon a node?
3. Which checks before the job could keep it off a node that cannot run it, and which record would tell you which of them applied here?

#### Answer: A job that crash-loops on a closed connection

**What was found.** On `node-B`, the training process saw zero GPUs. Dividing `world_size` by that count raised `ZeroDivisionError` at every restart, and the training processes on that node exited. Other workers, already setting up NCCL, saw the connection close. Searching all the workers' logs turned up the traceback below. The restart counts are grouped by job attempt (`…` stands for the job name prefix):

```text
  File "/usr/local/lib/python3.10/dist-packages/torch/distributed/elastic/multiprocessing/errors/__init__.py", line 357, in wrapper
    return f(*args, **kwargs)
  File "<workdir>/entrypoints/pretrain_universal.py", line 218, in main
    cfg.trainer.num_nodes = world_size // torch.cuda.device_count()
ZeroDivisionError: integer division or modulo by zero
| job-name | kubernetes.host | count_distinct(job-restart-count) |
| …-ftzv | node-B | 17 |
| …-pmek | node-B | 21 |
| …-sb2m | node-B | 1 |
| …-rw36 | node-B | 3 |
```

**What was done.** The team cordoned that node and uncordoned the two first suspects. The job had crash-looped 42 times across the four attempts.

**What stayed unknown.** Why the GPUs were invisible to the training process, and how many workers reported the closed connection. The records do not establish whether the peer named by NCCL (`node-A`) was the host where the process failed (`node-B`).

**Answers.** (1) The reporting workers were waiting in NCCL communicator setup. Their message says where they waited, not why the peer exited. (2) Search every worker's log for an earlier error. The two quiet pods were not the source of this stop. (3) This lab's Slurm Prolog checks the GPU inventory and EFA devices. Its GPU check would catch a shortfall if `nvidia-smi` on the host also saw fewer GPUs than expected. The traceback tells you only what the training process could see. Compare `torch.cuda.device_count()` with the expected count inside the training container before communicator setup.

**Tie to the session.** In Incident 2 the rank with no watchdog line had the write error. Here the traceback came from neither quiet pod. In both cases, the earliest error across the workers explained why the reporting ranks were left waiting.
