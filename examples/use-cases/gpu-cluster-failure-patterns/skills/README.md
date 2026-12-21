# GPU Failure-Diagnosis Agent Skills

Agent skills that guide a coding agent through diagnosing and recovering a
distributed GPU training job that is slow, has stopped, or produced a result
you doubt. They package the take-home runbook of the AWS re:Invent 2026
session AIM344, *GPU cluster failure patterns on AWS: observe, diagnose,
recover*, together with its production support-case cards.

Each skill is a folder with a `SKILL.md` in the open
[Agent Skills](https://agentskills.io) format, so they work with any agent
that reads that format. They were tested with
[Claude Code](https://docs.claude.com/en/docs/claude-code/skills),
[OpenCode](https://opencode.ai/docs/skills/) and
[Kiro](https://kiro.dev/docs/skills/). You don't call a skill by name: the
agent loads one when what you describe matches it.

## Quick start

You need `git`, `bash`, Python 3.8 or later, and an agent that reads the
`SKILL.md` format, with model access. This downloads only this folder, under
1 MB, and installs the skills user-wide for Claude Code, OpenCode and Kiro
(use `--dest <skills directory>` for another agent):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/awslabs/awsome-distributed-ai.git ~/aim344-skills
cd ~/aim344-skills
git sparse-checkout set examples/use-cases/gpu-cluster-failure-patterns/skills
bash examples/use-cases/gpu-cluster-failure-patterns/skills/install.sh
```

Start a new agent session and describe a problem, for example: "Half my
ranks printed an NCCL watchdog timeout and the rest printed nothing."

## Skills

| Skill | Use when |
|---|---|
| [`gpu-job-triage`](gpu-job-triage/SKILL.md) | Start here: maps what you see to the first evidence and the next skill |
| [`gpu-collective-timeout`](gpu-collective-timeout/SKILL.md) | NCCL watchdog timeouts on some or all ranks, or a job that hangs with no output |
| [`gpu-nccl-efa-baseline`](gpu-nccl-efa-baseline/SKILL.md) | A job is slower than before with no error; record a healthy NCCL/EFA baseline |
| [`gpu-xid-recovery`](gpu-xid-recovery/SKILL.md) | A CUDA error or `NVRM: Xid` before any timeout, or a missing GPU; choose the restart |
| [`gpu-replica-hash-check`](gpu-replica-hash-check/SKILL.md) | Checks pass but a result is doubtful: NaN on one node, suspected silent data corruption |
| [`gpu-stop-cost`](gpu-stop-cost/SKILL.md) | Before a restart: pick the checkpoint, record times, compute GPU-hours lost |

## What the skills will and won't do

- They **collect evidence before any restart**, and ask you for the logs and
  records they need.
- They **propose, never perform**, a drain, GPU reset, reboot, job
  cancellation or node replacement. They name what the action affects and
  wait for you.
- They report what stayed **undecided**, rather than guessing.
- They **gather the evidence themselves** where they have access, and ask
  you only for what is missing.
- The bundled scripts only read state and write only into their output
  files, except `replica_hash.py`, which runs a small matrix product on the
  GPUs you launch it on.

Your agent's own permission settings still apply. Keep it asking before it
runs shell commands, and don't run it as a user that can `sudo` on shared
nodes unless you mean to.

## Install options

Run `install.sh` from this folder:

```bash
./install.sh                                  # Claude Code, OpenCode and Kiro, user-wide (default)
./install.sh --agent kiro                     # one of them: claude, opencode or kiro
./install.sh --dest ~/.my-agent/skills        # any agent that reads SKILL.md, by its skills directory
./install.sh --scope project --project-dir ~/my-training-repo   # one project only
./install.sh --link                           # symlink instead of copy
./install.sh --uninstall                      # remove these skills again (only unchanged copies and links)
```

`--scope project` puts the skills in the project's `.claude/skills/`,
`.opencode/skills/` or `.kiro/skills/`. Commit that folder to share the
skills with everyone who works in the repository.

To copy the folders yourself, put the six `gpu-*` folders in your agent's
skills directory. For the three tested agents:

| Agent | Project | User-wide |
|---|---|---|
| Claude Code | `.claude/skills/` | `~/.claude/skills/` |
| OpenCode | `.opencode/skills/` (also reads `.claude/skills/` and `.agents/skills/`) | `~/.config/opencode/skills/` |
| Kiro | `.kiro/skills/` | `~/.kiro/skills/` |

### Update

```bash
cd ~/aim344-skills && git pull
bash examples/use-cases/gpu-cluster-failure-patterns/skills/install.sh --force
```

With `--link`, `git pull` alone updates the skills.

## Using the skills in different situations

The skills are for your own clusters after the workshop; the lab itself
doesn't use them. They work the same everywhere. What changes is how the
agent sees your cluster: over SSH, through what you paste, or by running on
the cluster.

| Situation | Where the agent runs | The scripts |
|---|---|---|
| [After the workshop](#after-the-workshop) | Anywhere | Not needed |
| [Record a baseline on your cluster](#record-a-baseline-on-your-cluster) | Anywhere with the run's outputs | Run |
| [When a job fails: gather the evidence](#when-a-job-fails-gather-the-evidence) | Where the logs are | Run, with your approval |
| [Agent on your laptop over SSH](#agent-on-your-laptop-over-ssh) (recommended) | Your laptop | Read-only commands over SSH, with your approval; you run the rest |
| [Agent on your laptop, logs pasted in](#agent-on-your-laptop-logs-pasted-in) | Your laptop | You run them when asked |
| [Agent on the login node](#agent-on-the-login-node) | Login node | Run, with your approval |
| [Kubernetes and SageMaker HyperPod EKS](#kubernetes-and-sagemaker-hyperpod-eks) | Laptop with `kubectl` | Run in a pod you approve |
| [After the job is gone](#after-the-job-is-gone) | Anywhere | Not needed |
| [Sharing with your team](#sharing-with-your-team) | Your team's repository | As above |

### After the workshop

Start by recording a baseline on your own cluster (next section): it
replaces the healthy values you wrote down in the lab, which belong to the
lab's pair, not to your cluster. Your lab notes stay useful to you as a
reminder of what each failure looked like; the skills don't need them.

To practise, give the agent a case card without its answer:

> Here is a support case. Don't read the answer in your skills' references.
> Walk me through it: *(paste a card's Symptom, Context and records)*

### Record a baseline on your cluster

Do this once while the cluster is healthy, and again after a change to the
image, drivers, NCCL or the plugin. Every later comparison needs it.

> Record a healthy NCCL and EFA baseline for this cluster: 2 nodes, 8 GPUs
> each, using our nccl-tests job script. Save it as baseline.json here.

The agent runs, or asks you to run, one nccl-tests command with
`NCCL_DEBUG=INFO` and EFA counter snapshots around it, then
`record_baseline.py record`. That writes `baseline.json` and a readable
`baseline.md`: the `Using network` line, plugin and NCCL versions, `busbw`
and `#wrong` at every size, the EFA devices that moved bytes, health-check
verdicts, and the exact command. Later, `record_baseline.py compare
baseline.json current.json` reports what changed. Keep `baseline.json` where
you run the agent.

### When a job fails: gather the evidence

Ask the agent to collect the evidence before anyone restarts anything:

> Job 48121 failed. Collect the evidence and tell me what failed first.

It runs `collect_job_evidence.py`, which finds the job's logs through Slurm,
reads every rank's log, sorts the errors by time, and, if you allow it,
reads each node's kernel log, GPU recovery actions, EFA counters and disk
space over `ssh` or `srun --overlap`. Everything goes into one folder,
`evidence-48121/`, with a `summary.md` that every skill reads first. The
agent asks you only for what the folder lacks. Without Slurm, point it at
the files: `--logs 'rank*.log' --kernel-log node-a.kern`.

### Agent on your laptop over SSH

This is the recommended way. The agent stays where you already use it, and
reads the cluster with ordinary commands such as
`ssh login sacct -j 48121` or `ssh login tail -n 200 <log>`.

Set it up so that the **cluster**, not the agent, limits what SSH can do. An
agent permission that allows `ssh` allows any remote command, including
`ssh login sudo reboot`:

1. **Give the agent its own user without `sudo`** on the login node, with read
   access to the job logs (a group or an ACL) and to the kernel log (the
   `systemd-journal` group). Slurm doesn't let an ordinary user drain,
   update or reboot nodes, so the boundary holds even if the agent ignores
   its instructions.
2. **Keep the agent asking before every command.** Don't add `ssh` to its
   list of commands that run without asking.
3. **Reach the node without opening a port** if it has none open: on AWS,
   tunnel SSH through Session Manager.

   ```text
   Host login
     HostName <login instance ID>
     User gpu-agent
     ProxyCommand aws ssm start-session --target %h --document-name AWS-StartSSHSession --parameters portNumber=%p
     ControlMaster auto
     ControlPath ~/.ssh/cm-%r@%h
     ControlPersist 10m
   ```

   The `ControlMaster` lines reuse one connection for all of the agent's
   commands.

> You can ssh to `login`. Job 48121 failed with NCCL timeouts. Find the
> earliest error across all ranks and tell me whether any node needs a
> restart.

You stay the operator. The agent's user can't `srun` into your allocation or
run `sudo`, so when it needs a collector run on a GPU node, or proposes a
recovery, it tells you the command and you run it as yourself.

On a shared production cluster, go one step further: put a forced command
in the agent key's `authorized_keys` entry that allows only the read-only
commands, or, on AWS, give the agent a custom SSM document that holds only
the collectors and an IAM role that can run only that document. Don't use
`AWS-RunShellScript` for this, because it runs commands as root.

### Agent on your laptop, logs pasted in

Use this when the agent can't reach the cluster at all. Paste or attach the
logs the agent asks for, from **all** ranks, not only rank 0.

> Our 32-node job stopped. Ranks 0-15 printed `Watchdog caught collective
> operation timeout`, ranks 16-31 printed nothing. Logs attached.

When the agent needs node state (`journalctl -k`, `nvidia-smi`), it gives
you the command to run. A script runs on the node, so copy it there first,
for example `collect_gpu_evidence.py` from `gpu-xid-recovery/scripts/`.

### Agent on the login node

If you can install an agent CLI on the login node and sign it in to your
model provider, it can read job logs directly:

```bash
# on the login node, after the Quick start clone there
bash ~/aim344-skills/examples/use-cases/gpu-cluster-failure-patterns/skills/install.sh \
  --scope project --project-dir ~/incidents --agent claude
cd ~/incidents && claude      # or your agent's command, e.g. opencode / kiro-cli chat
```

The same rules apply: run it as a user without `sudo` on every node, and
don't put shared or long-lived model keys on a shared node.

### Kubernetes and SageMaker HyperPod EKS

The skills apply as written; only the commands differ. The agent reads rank
logs with `kubectl logs` (all pods of the job, with `--previous` for
restarted containers) and node events with `kubectl describe node`. The
kernel log and `nvidia-smi` need a pod on that node: `kubectl debug node/…`
or the GPU operator's driver pod. Those are privileged, so the agent
proposes them and you start them. The node monitoring agent and HyperPod
deep health checks are covered in `gpu-xid-recovery`.

### After the job is gone

For a post-mortem, give the agent what was saved: job logs, the kernel log,
Slurm or Kubernetes events, and checkpoint times.

> This job failed on Tuesday. Here are the logs. What failed first, what
> did the stop cost in GPU-hours, and which checkpoint should we have resumed
> from?

Without live node state, the agent marks the device questions
**undecided** rather than guessing, and `gpu-stop-cost` still gives you the
cost from the logged times.

### Sharing with your team

Install with `--scope project` into your training repository and commit the
skills folder, so everyone's agent uses the same runbook. Commit your
cluster's `baseline.md` next to it. Keep each cluster's baseline separate,
and record again after any change to the image, drivers or NCCL.

## Troubleshooting

| Problem | Fix |
|---|---|
| The skill doesn't load | Start a new session. Skills load when a session starts |
| Still doesn't load | Check the folder is `<skills dir>/gpu-job-triage/SKILL.md`, not one level deeper. In OpenCode, `opencode debug skill` lists what it found |
| Kiro custom agent ignores the skills | Add `skill://.kiro/skills/*/SKILL.md` or `skill://~/.kiro/skills/*/SKILL.md` to the agent's `resources` |
| `install.sh` says `skip` | A skill of that name exists (or, on uninstall, differs from this folder). Use `--force` to replace or remove it |
| A script says the kernel log is `UNREADABLE` | Rerun with `--sudo` if you're allowed to. The result stays "undecided", not "clean", until then |
| `efa_counters.py` finds no counters | It runs on a GPU node with EFA, not on the login node |

## Scripts

| Script | Runs on | Effect |
|---|---|---|
| `gpu-job-triage/scripts/collect_job_evidence.py` | Where the logs are (login node); node state over `ssh` or `srun --overlap` | Gathers a job's logs, earliest errors across ranks, and node state into one evidence folder with `summary.md` |
| `gpu-nccl-efa-baseline/scripts/record_baseline.py` | Anywhere | Parses a run's NCCL log, nccl-tests output, EFA snapshots and health check into `baseline.json`; `record` and `compare` |
| `gpu-nccl-efa-baseline/scripts/efa_counters.py` | Each GPU node | Reads EFA byte counters; `snapshot` and `diff` |
| `gpu-xid-recovery/scripts/collect_gpu_evidence.py` | The failed rank's node | Saves Xid lines, `gpu_recovery_action`, compute processes and `nvidia-smi -q`; maps each Xid to a GPU |
| `gpu-replica-hash-check/scripts/replica_hash.py` | One process per GPU (torchrun/srun) | Hashes a fixed matrix product on every rank and compares the hashes |

## Versions

Written against PyTorch 2.9 to 2.15, NCCL 2.32.3, NVIDIA Xid catalog and
nvidia-smi documentation v620, Slurm 26.05 and CUDA 13.0. Sources were
checked on 2026-11-21 and 2026-11-22. Measure healthy values on your own
cluster; never copy them from another one.

## For maintainers

### Testing

[TESTING.md](TESTING.md) describes how the skills are tested, from static
checks that run anywhere to an end-to-end run of the six lab incidents on a
GPU pair. Run the tests that need no GPU with:

```bash
python3 -m unittest discover -s tests
```

### Case cards

The case cards in each skill's `references/` come from the AIM344 workshop
content, which is not in this repository. Here, the `references/` files are
the source: edit them in place.

## Related

- [The AIM344 lab](..): the jobs and the six incidents that these skills
  were written from, and the testbed for their end-to-end test.
- [GPU Cluster Health Check Suite](../../../../validation/gpu-cluster-healthcheck):
  GPU and EFA node checks for Slurm and Kubernetes, which the skills
  recommend before each job.
- [NCCL tests](../../../../micro-benchmarks/nccl-tests): job scripts for the
  `busbw` baseline.
