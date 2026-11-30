---
name: gpu-replica-hash-check
description: Check whether GPUs compute correct results when every health check passes, by having every rank compute the same fixed matrix product, hash the bits, all-gather the hashes and compare them before any reduction. Use for suspected silent data corruption, NaN or Inf on one node only, loss that drifts on some nodes, or a result the user doubts after a job finished cleanly.
license: MIT-0
compatibility: PyTorch with CUDA and the NCCL backend, launched with torchrun or srun. Compare only GPUs of the same model running the same software stack.
metadata:
  source: "AWS re:Invent 2026 AIM344 - GPU cluster failure patterns on AWS: observe, diagnose, recover"
  revision: "2026-11-22"
  sources-checked: "2026-11-22"
---

# Results you can trust: replica hashes

If the working directory holds an evidence folder (`evidence-*/summary.md`,
from `gpu-job-triage`), start from it: it lists the earliest errors across
all ranks and each node's findings. Fetch only what it lacks.

## The key facts

- A check that only **reads** GPU state (nvidia-smi, ECC counters, Xid
  history) runs no arithmetic, so it verifies no result the GPU computes.
- When every rank runs the same deterministic computation on the same input,
  the results are replicas and must match **bit for bit**.
  [cuBLAS 13.0, section 2.1.4](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#results-reproducibility)
  states when its results are bit-identical. Compare only GPUs of the same
  model running the same software stack.
- Compare **before** any reduction: after an all-reduce every rank holds the
  same result, wrong or not.

## Procedure

1. Run the bundled check on the suspect nodes (and, ideally, at least one
   node already trusted). It needs a GPU allocation; ask the user to run it
   or to confirm the allocation:

   ```bash
   # Slurm, one task per GPU, inside an allocation
   first=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
   # The node's address, not its Slurm name: node names such as gpu-1 need not resolve in DNS
   export MASTER_ADDR=$(scontrol show node "$first" -o | tr ' ' '\n' | sed -n 's/^NodeAddr=//p') MASTER_PORT=29500
   [ -n "$MASTER_ADDR" ] || echo "no NodeAddr for $first"
   # give the total task count and CPUs per task: inside an allocation of one task per
   # node, a step that asks only for --ntasks-per-node silently runs one rank per node
   srun --nodes=<N> --ntasks=<N x gpus-per-node> --ntasks-per-node=<gpus-per-node> \
     --cpus-per-task=<CPUs per GPU> python3 scripts/replica_hash.py
   # or torchrun on each node
   torchrun --nnodes=<N> --nproc-per-node=<gpus-per-node> \
     --rdzv-backend=c10d --rdzv-endpoint=<host>:29500 scripts/replica_hash.py
   ```

   If PyTorch runs in a container (Pyxis/Enroot), add the job's usual
   `--container-image` and mount the script's directory.

   Check the `world=` line and the `checked` line: every GPU of every node
   should be a rank. The script warns when it covered fewer GPUs than the
   nodes have.

   Every rank builds the same input from a fixed seed on the CPU, multiplies
   it on its GPU with TF32 disabled, fingerprints the result's bits on the GPU
   (any single flipped bit changes it; PyTorch only, no NumPy) and all-gathers
   `(rank, host, GPU UUID, fingerprint)`. Rank 0 prints the groups and
   exits non-zero if they differ. Options: `--size`, `--iters`, `--dtype`.
2. If hashes differ, record each rank's host and GPU UUID (and training step,
   if checking during training). Two results that disagree do **not** show
   which is wrong: compare with a third replica on another GPU, or with a
   result already trusted. The majority group across many GPUs is the
   reference.
3. If that singles out one GPU, run the same check again on the same GPUs.
   If the same UUID differs again, propose that the user take the node out
   of service. If it singles out none, report that the wrong GPU remains
   unknown.
4. Report the groups, the outlier UUIDs, whether the result repeated, and
   what stayed undecided.

## In training code

The same idea works inside a job: at a fixed interval, every data-parallel
replica hashes the same fixed matrix product (not its gradients, which
differ by data shard), all-gathers the hashes and compares them. See
[Understanding Silent Data Corruption in LLM Training](https://arxiv.org/abs/2502.12340),
Ma et al., section 6, for nodes whose loss stays close to a healthy node's
while the weights drift.

## Worked example

[references/case-cards.md](references/case-cards.md), Incident 4: NaN on all
eight GPUs of one node while the kernel log, DCGM and EFA tests were clean.
