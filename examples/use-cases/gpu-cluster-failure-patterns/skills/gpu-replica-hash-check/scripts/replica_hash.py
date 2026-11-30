#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Compare bit-exact replicas of one fixed matrix product across all ranks.

Launch one process per GPU with torchrun (RANK/WORLD_SIZE/LOCAL_RANK) or
srun (SLURM_PROCID/SLURM_NTASKS/SLURM_LOCALID; also set MASTER_ADDR and
MASTER_PORT). Every rank builds the same input on the CPU from a fixed seed,
multiplies it on its own GPU, hashes the result's bytes and all-gathers the
hashes. Rank 0 prints the groups. Exit code: 0 all match, 1 mismatch.

Hashes are comparable only between GPUs of the same model running the same
PyTorch, CUDA and cuBLAS versions.
"""
import argparse
import collections
import hashlib
import os
import socket
import sys

import torch
import torch.distributed as dist


def env(*names, default=None):
    for n in names:
        if n in os.environ:
            return os.environ[n]
    return default


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=4096, help="square matrix size")
    p.add_argument("--iters", type=int, default=8, help="chained products per check")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    rank = int(env("RANK", "SLURM_PROCID", default="0"))
    world = int(env("WORLD_SIZE", "SLURM_NTASKS", default="1"))
    local_rank = int(env("LOCAL_RANK", "SLURM_LOCALID", default="0"))
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world))

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, args.dtype)

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    a = (torch.rand(args.size, args.size, generator=g) - 0.5).to(dtype)
    b = (torch.rand(args.size, args.size, generator=g) - 0.5).to(dtype)
    a, b = a.cuda(), b.cuda()

    c = a
    for _ in range(args.iters):
        c = torch.matmul(c, b)
        c = c / c.abs().amax().clamp_min(1e-30)  # keep values finite
    torch.cuda.synchronize()

    digest = hashlib.sha256(c.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
    props = torch.cuda.get_device_properties(local_rank)
    uuid = str(getattr(props, "uuid", "unknown"))
    nonfinite = int((~torch.isfinite(c)).sum().item())
    mine = (rank, socket.gethostname(), local_rank, uuid, props.name, digest, nonfinite)

    gathered = [None] * world
    dist.all_gather_object(gathered, mine)

    status = 0
    if rank == 0:
        groups = collections.defaultdict(list)
        for r in gathered:
            groups[r[5]].append(r)
        print(f"world={world} size={args.size} iters={args.iters} dtype={args.dtype} "
              f"torch={torch.__version__} cuda={torch.version.cuda}")
        models = {r[4] for r in gathered}
        if len(models) > 1:
            print(f"warning: mixed GPU models {sorted(models)}; hashes may differ legitimately")
        for digest_, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            print(f"hash {digest_}: {len(members)} rank(s)")
            for r in members:
                flag = f" nonfinite={r[6]}" if r[6] else ""
                print(f"  rank {r[0]:>4} host {r[1]} local_gpu {r[2]} uuid {r[3]}{flag}")
        if len(groups) == 1:
            print("RESULT: all ranks match")
        else:
            print("RESULT: MISMATCH; compare outliers with a third replica before deciding which is wrong")
            status = 1

    flag = torch.tensor([status], device="cuda")
    dist.broadcast(flag, src=0)
    dist.destroy_process_group()
    return int(flag.item())


if __name__ == "__main__":
    sys.exit(main())
