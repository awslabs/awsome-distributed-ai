# GPU Performance-Engineering Agent Skills

Agent skills that guide a coding agent through tuning a distributed GPU
training or serving job on AWS: how far it is from its GPUs' peak, what limits
an update, whether the collectives cross EFA, whether a fused attention kernel
ran, how to save checkpoints, what decode rate to expect, and whether to fix
NCCL's protocol. They package the take-home of the AWS re:Invent 2026 workshop
AIM347, *AI Systems Performance Engineering on AWS: A practitioner's deep
dive*, with worked examples from the workshop's lab.

Each skill is a folder with a `SKILL.md` in the open
[Agent Skills](https://agentskills.io) format, so they work with any agent
that reads that format. They were written for
[Claude Code](https://docs.claude.com/en/docs/claude-code/skills),
[OpenCode](https://opencode.ai/docs/skills/) and
[Kiro](https://kiro.dev/docs/skills/). You don't call a skill by name: the
agent loads one when what you describe matches it.

## Quick start

You need `git`, `bash`, Python 3.8 or later, and an agent that reads the
`SKILL.md` format, with model access. This downloads only this folder and
installs the skills user-wide for Claude Code, OpenCode and Kiro (use
`--dest <skills directory>` for another agent):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/awslabs/awsome-distributed-ai.git ~/aim347-skills
cd ~/aim347-skills
git sparse-checkout set examples/use-cases/ai-systems-performance-engineering/skills
bash examples/use-cases/ai-systems-performance-engineering/skills/install.sh
```

Start a new agent session and describe the decision, for example: "My 16-GPU
training job reaches 45,000 tokens per second. How far is that from the GPUs'
peak, and what should I change first?"

## Skills

| Skill | Use when |
|---|---|
| [`gpu-perf-triage`](gpu-perf-triage/SKILL.md) | Start here: maps the decision to the first evidence and the next skill |
| [`gpu-perf-mfu`](gpu-perf-mfu/SKILL.md) | Tokens per second, MFU against the dense BF16 peak, and a slow GPU |
| [`gpu-perf-profile`](gpu-perf-profile/SKILL.md) | What limits an update, from a profile; whether a change helped, from repeated runs |
| [`gpu-perf-collective-path`](gpu-perf-collective-path/SKILL.md) | Whether the collectives crossed EFA, layer by layer, or fell back to TCP sockets |
| [`gpu-perf-attention`](gpu-perf-attention/SKILL.md) | Whether a fused attention kernel ran, or the math backend or eager attention |
| [`gpu-perf-checkpoint-goodput`](gpu-perf-checkpoint-goodput/SKILL.md) | How to save checkpoints, training goodput, the save interval, Lustre and EFA panels |
| [`gpu-perf-decode-mbu`](gpu-perf-decode-mbu/SKILL.md) | Decode rate and MBU of a served model |
| [`gpu-perf-nccl-protocol`](gpu-perf-nccl-protocol/SKILL.md) | Whether to set `NCCL_PROTO`, from nccl-tests with NCCL's choice and one protocol |

They complement the failure-diagnosis skills of the AIM344 lab
([`gpu-cluster-failure-patterns/skills`](../../gpu-cluster-failure-patterns/skills)):
install both when a job is slow and you don't yet know whether something is
broken.

## What the skills will and won't do

- They **measure before they recommend**: one setting per run, repeated runs,
  and no effect claimed until it beats the run-to-run spread.
- They **propose, never perform**, changes to a cluster's settings, images or
  jobs.
- They report what stayed **undecided**, rather than guessing.
- The bundled scripts only read files or do arithmetic, except
  `gemm_check.py` and `memread_check.py`, which run a short benchmark on the
  GPUs you launch them on.

## Install options

```bash
./install.sh                                  # Claude Code, OpenCode and Kiro, user-wide (default)
./install.sh --agent kiro                     # one of them: claude, opencode or kiro
./install.sh --dest ~/.my-agent/skills        # any agent that reads SKILL.md, by its skills directory
./install.sh --scope project --project-dir ~/my-training-repo   # one project only
./install.sh --link                           # symlink instead of copy
./install.sh --uninstall                      # remove these skills again (only unchanged copies and links)
```

To update: `cd ~/aim347-skills && git pull`, then run `install.sh --force`.

## Using the skills

| Situation | Example prompt |
|---|---|
| Before tuning a new cluster | "Measure the GEMM and memory-read ceilings of every GPU and flag slow ones." |
| A job is slower than expected | "Our job runs at 7 % MFU. Here is its log and a profile of update 6. What limits it?" |
| A change may or may not have helped | "Here are three runs with microbatch 2 and three without. Did it help?" |
| After a container or launcher change | "Check that this job's collectives still use EFA." |
| Choosing how to checkpoint | "Synchronous saves cost us a lot. Would async DCP saves help, and how often should we save?" |
| Serving a model | "We serve a 1.7B model with vLLM. What decode rate should one GPU reach?" |
| Collectives slow at some sizes | "all_reduce is slow from 1 to 8 MiB on our g7 nodes. Should we set NCCL_PROTO?" |

The agent can work from files you give it (logs, `torch.profiler` traces,
nccl-tests output, counter snapshots) or, with your permission, run the read-only
scripts where those files are. The AIM344 skills' README describes the ways of
connecting an agent to a cluster: the same choices apply here.

## Scripts

| Script | Effect |
|---|---|
| `gpu-perf-mfu/scripts/mfu.py` | MFU and the share of the measured GEMM peak, from model size and tokens/s |
| `gpu-perf-mfu/scripts/gemm_check.py` | BF16 GEMM rate of every visible GPU; flags slow ones (needs PyTorch) |
| `gpu-perf-profile/scripts/profile_breakdown.py` | Compute, NCCL, communication not overlapped, idle and top kernels of one update, per rank |
| `gpu-perf-profile/scripts/compare_runs.py` | Whether repeated runs with and without a change separate |
| `gpu-perf-collective-path/scripts/nccl_path.py` | Layers 1 to 3 of the collective path and the protocol choices, from NCCL logs |
| `gpu-perf-collective-path/scripts/efa_counters.py` | EFA byte counters before and after, waiting out the counter cache |
| `gpu-perf-attention/scripts/attention_backend.py` | Which SDPA backend ran, from a profile |
| `gpu-perf-checkpoint-goodput/scripts/goodput.py` | Training goodput and a first estimate of the save interval |
| `gpu-perf-decode-mbu/scripts/mbu.py` | Decode rate and MBU from weight bytes, memory-read rate and step time |
| `gpu-perf-decode-mbu/scripts/memread_check.py` | Memory-read rate of every visible GPU (needs PyTorch) |
| `gpu-perf-nccl-protocol/scripts/protocol_compare.py` | Two nccl-tests runs compared size by size |

## Versions

Written against NCCL 2.30.4-1, aws-ofi-nccl 1.19.0, PyTorch 2.9 and Grafana
13.0. Sources were checked on 2026-11-21 and 2026-11-22. The worked examples
were measured on two g7.48xlarge in the AIM347 lab; measure your own cluster
rather than comparing with them.

## For maintainers

[TESTING.md](TESTING.md) describes how the skills are tested. Run the tests
that need no GPU with `python3 -m unittest discover -s tests`. The worked
examples in each skill's `references/` are the source here: edit them in
place.

## Related

- [The AIM347 lab](..): the job and the stages these skills were written from,
  and the testbed for their end-to-end test.
- [The AIM344 failure-diagnosis skills](../../gpu-cluster-failure-patterns/skills).
