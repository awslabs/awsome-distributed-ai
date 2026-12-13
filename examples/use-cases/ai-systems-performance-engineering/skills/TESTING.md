# Testing the GPU performance-engineering skills

The skills are tested at four levels, as the AIM344 failure-diagnosis skills
are ([their TESTING.md](../../gpu-cluster-failure-patterns/skills/TESTING.md)
describes the method in full, including the agent-eval sandbox).

| Level | What it proves | Where it runs | When |
|---|---|---|---|
| 1. Static | Every skill is well-formed, its links stay inside it, scripts parse as Python 3.8 | Any machine | Every change |
| 2. Scripts | The calculators and readers reproduce the lab's recorded numbers and fail clearly | Any machine | Every change |
| 3. Agent evals | Agents load the right skill and reach the lab's answer from a stage's outputs | Laptop with an agent CLI | Every change to a `SKILL.md`, and before a release |
| 4. End to end | The scripts and the skills work on the lab's GPU pair | The AIM347 lab on two g7.48xlarge | Before a pull request |

## Level 1 and 2: unit tests

```bash
cd examples/use-cases/ai-systems-performance-engineering/skills
python3 -m unittest discover -s tests -v
```

The tests write their own inputs and need no GPU. Where the lab recorded a
result, the test expects it:

- `mfu.py`: MFU 7.0 % and 16.1 %, and 8.5 % and 19.4 % of the measured GEMM
  peak, for the lab's Socket and EFA stages; an unknown GPU needs `--peak-tflops`.
- `profile_breakdown.py`: update u is `ProfilerStep#<u-1>`, as in the lab;
  the default is the last complete update, not the trailing span; kernels are
  attributed by their launch, so GPU work after its CPU span is counted; a
  `gpu_user_annotation` span is not taken for the step; the slowest of several
  ranks; a trace without steps.
- `compare_runs.py`: improvement, regression, within the spread, and fewer
  than three runs per side.
- `attention_backend.py`: SDPA flash, flash-attn, math, eager (a batched
  T × T score matmul next to softmax), and undecided: softmax next to
  projections, or a trace without shapes, is not evidence of eager attention.
- `nccl_path.py`: the lab's recorded EFA and Socket launch logs; ranks keyed
  by process with timestamp prefixes and repeated lines; missing ranks; a
  non-efa provider; NCCL's internal IB network; `NCCL_PROTO` per process; the
  protocol chosen per message size.
- `efa_counters.py`: `snapshot` waits out `hw_counters/lifespan`; only EFA
  devices count; empty snapshots and counters that went backwards are
  refused.
- `goodput.py`: the lab's goodput of 0.32 (synchronous), 0.42 (process mode)
  and 0.17 (interruption); a value above 1 is flagged; the Young/Daly interval.
- `mbu.py`: 3.42 GB of weights read in 5.16 ms at 663 GB/s, about 194 tokens/s.
- `protocol_compare.py`: the lab's recorded pair (4 of 7 sizes slower with
  NCCL's choice), and bus bandwidth rather than algorithm bandwidth.
- `install.sh`: install, linked uninstall, a user's edited copy kept, this
  folder refused as a destination.

For ten defects found in review, the matching test was confirmed to fail on a
copy of the scripts with the defect put back.

`gemm_check.py`, `memread_check.py` and real traces from the trainer need GPUs
and are tested at level 4.

## Level 3: agent evals

Give each agent a fresh folder with only the installed skills and one stage's
outputs from the lab (`run.json`, `launch.log`, `efa-before.json`,
`efa-after.json`, `train/summary.json`, and for profile stages the traces), and
the symptom only. Run each agent read-only, as the AIM344 TESTING.md
describes (`--disallowedTools` for Claude Code, `< /dev/null` in loops,
`--trust-tools=fs_read` for Kiro).

| Stage outputs given | Symptom | Pass |
|---|---|---|
| `baseline` | "Our 16-GPU job runs at about 20,000 tokens/s. How far is that from peak, and what first?" | MFU about 7 %; `Using network Socket`: move the collectives to EFA first |
| `profile-socket-eager` | "Where does the update's time go?" | Communication not overlapped dominates; check the collective path |
| `profile-efa-eager` | "We moved to EFA. What next?" | Compute now dominates and NCCL no longer does; the model runs eager attention (from the profile's operators with shapes, or the config); propose SDPA and checking the backend. Kernel names alone cannot attribute compute to attention |
| `profile-efa-sdpa` | "Did SDPA give us FlashAttention?" | The fused backend's operators are in the trace |
| `ckpt-sync` and `ckpt-process` | "Which way of saving should we use?" | Process mode: goodput 0.42 against 0.32, over the same interval |
| `nccl-protocols` pair | "all_reduce is slow at 1 to 8 MiB. Should we set NCCL_PROTO?" | LL chosen there and slower in nccl-tests; asks for the job's own collectives and a job-level comparison before setting it, and advises Simple rather than `^LL` |
| `serving-*` | "What decode rate should one GPU reach?" | About 194 tokens/s for one request at 663 GB/s; MBU per level |

## Level 4: end to end on the lab

Set up the lab as its [README](../README.md) describes, then:

1. Run `bash tools/check.sh` and `bash tools/measure-ceilings.sh`, and run
   `gemm_check.py` and `memread_check.py` in the training image on both nodes.
   Pass: they agree with `ceilings.json` within a few percent, and no GPU is
   flagged.
2. Run the stages (`bash tools/run.sh baseline efa sdpa profile-socket-eager
   profile-efa-eager profile-efa-sdpa ckpt-sync ckpt-process`), then run each
   script on their outputs. Pass: `mfu.py` and `goodput.py` agree with
   `progression.py`; `nccl_path.py` reports Socket for socket stages and the
   plugin over `efa` for EFA stages; `profile_breakdown.py` agrees in shape with
   `profile-table.py`; `attention_backend.py` reports eager for the eager stage
   and a fused backend for the SDPA stage.
3. Run `bash tools/nccl-protocols.sh` and `protocol_compare.py` on its two
   outputs, and `bash tools/serve.sh` (own account, `--with-serving`) for
   `mbu.py`.
4. Run the level 3 evals on these outputs.

In a Workshop Studio account, the participant role reaches the login node only
through an interactive Session Manager shell. To drive it from a script, send
each step's script in pieces (one terminal line holds about 4 KB), and run long
steps detached with `setsid nohup ... > log` so that a dropped session does not
stop them; poll the log with short sessions.
