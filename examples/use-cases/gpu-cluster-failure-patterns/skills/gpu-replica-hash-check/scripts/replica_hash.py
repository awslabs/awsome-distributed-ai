#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Compare bit-exact replicas of one fixed matrix product across all ranks.

Launch one process per GPU with torchrun (RANK/WORLD_SIZE/LOCAL_RANK) or
srun (SLURM_PROCID/SLURM_NTASKS/SLURM_LOCALID; also set MASTER_ADDR, to the first
node's address (NodeAddr in `scontrol show node`; Slurm node names need not resolve), and
MASTER_PORT). Every rank builds the same input on the CPU from a fixed seed,
multiplies it on its own GPU, fingerprints the result's bits on the GPU and
all-gathers the fingerprints. It needs only PyTorch: no NumPy, which many
training containers leave out. Rank 0 prints the groups. Exit code: 0 all match, 1 mismatch.

Hashes are comparable only between GPUs of the same model running the same
PyTorch, CUDA and cuBLAS versions.
"""
import argparse
import collections
import os
import socket
import sys

import torch
import torch.distributed as dist


def fingerprint(t):
    """Bit-exact fingerprint of a tensor, computed on its device.

    The result's words (int32 for 4-byte types, int16 for 2-byte types) are summed
    twice as int64: weighted by an odd number per position, and unweighted. Integer
    addition gives the same total in any reduction order, and an odd weight turns a
    flipped bit into a nonzero change of the weighted sum, so any single-bit
    difference changes the fingerprint.
    """
    flat = t.contiguous().view(-1)
    words = flat.view(torch.int32 if flat.element_size() == 4 else torch.int16).to(torch.int64)
    weights = torch.arange(words.numel(), device=words.device, dtype=torch.int64) * 2 + 1
    weighted = int((words * weights).sum().item()) & 0xFFFFFFFFFFFFFFFF
    plain = int(words.sum().item()) & 0xFFFFFFFF
    return f'{weighted:016x}{plain:08x}'


RECORD_BYTES = 512


def gather_records(record, world):
    """All-gather one tuple of plain values per rank as a fixed-size uint8 tensor on the GPU."""
    raw = repr(record).encode()
    if len(raw) > RECORD_BYTES - 2:
        raise SystemExit(f"rank record of {len(raw)} bytes exceeds {RECORD_BYTES - 2}; shorten the host name")
    buf = torch.zeros(RECORD_BYTES, dtype=torch.uint8, device="cuda")
    buf[:2] = torch.tensor([len(raw) // 256, len(raw) % 256], dtype=torch.uint8)
    buf[2:2 + len(raw)] = torch.tensor(list(raw), dtype=torch.uint8)
    out = torch.empty(world * RECORD_BYTES, dtype=torch.uint8, device="cuda")
    dist.all_gather_into_tensor(out, buf)
    rows = out.view(world, RECORD_BYTES).cpu().tolist()
    import ast
    return [ast.literal_eval(bytes(row[2:2 + row[0] * 256 + row[1]]).decode()) for row in rows]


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

    digest = fingerprint(c)
    props = torch.cuda.get_device_properties(local_rank)
    uuid = str(getattr(props, "uuid", "unknown"))
    nonfinite = int((~torch.isfinite(c)).sum().item())
    # The node identity: hostnames can repeat across nodes on some images, boot IDs do not.
    try:
        node_id = open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError:
        node_id = env("SLURM_NODEID", "GROUP_RANK", default=socket.gethostname())
    mine = (rank, socket.gethostname(), local_rank, uuid, props.name, digest, nonfinite,
            torch.cuda.device_count(), node_id)

    # all_gather_object pickles through NumPy, which many training containers lack, so the
    # records travel as fixed-size byte tensors instead.
    gathered = gather_records(mine, world)

    status = 0
    if rank == 0:
        groups = collections.defaultdict(list)
        for r in gathered:
            groups[r[5]].append(r)
        print(f"world={world} size={args.size} iters={args.iters} dtype={args.dtype} "
              f"torch={torch.__version__} cuda={torch.version.cuda}")
        nodes = {r[8]: r[7] for r in gathered}
        gpus = sum(nodes.values())
        print(f"checked {world} of {gpus} allocated GPUs on {len(nodes)} node(s)")
        if world != gpus:
            print(f"warning: {world} ranks for {gpus} allocated GPUs; launch one task per GPU "
                  "(srun --ntasks=<nodes x GPUs per node>) so that every GPU is checked once")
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
