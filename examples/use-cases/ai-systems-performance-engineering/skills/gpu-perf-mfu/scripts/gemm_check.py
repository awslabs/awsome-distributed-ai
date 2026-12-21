#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Time a dense BF16 GEMM on every visible GPU and flag slow ones. Needs PyTorch with CUDA.

  gemm_check.py [--size 8192] [--trials 30] [--slow-pct 90]

Each GPU runs an n x n x n matmul with BF16 inputs (FP32 accumulation in cuBLAS) and reports its
best rate over the trials, timed with CUDA events after a warm-up. A GPU below --slow-pct of the
node's median is flagged: a slow rank delays every rank that waits for its result. Run it on every
node, with nothing else on the GPUs, and compare the nodes too. It only computes; it changes no
setting.
"""
import argparse
import socket
import statistics
import sys

import torch


def best_tflops(device, n, trials):
    torch.cuda.set_device(device)
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(3):
        torch.matmul(a, b)
    torch.cuda.synchronize(device)
    best = 0.0
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.matmul(a, b)
        end.record()
        end.synchronize()
        seconds = start.elapsed_time(end) / 1e3
        best = max(best, 2 * n ** 3 / seconds / 1e12)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--size', type=int, default=8192)
    p.add_argument('--trials', type=int, default=30)
    p.add_argument('--slow-pct', type=float, default=90.0)
    a = p.parse_args()
    if not torch.cuda.is_available():
        print('no CUDA device visible', file=sys.stderr)
        return 2
    rows = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        rows.append((i, props.name, str(getattr(props, 'uuid', '?')), best_tflops(i, a.size, a.trials)))
    median = statistics.median(r[3] for r in rows)
    print(f'host {socket.gethostname()}: BF16 GEMM {a.size}^3, best of {a.trials}; median {median:.1f} TFLOP/s')
    slow = 0
    for i, name, uuid, tflops in rows:
        flag = tflops < median * a.slow_pct / 100
        slow += flag
        print(f'  gpu {i} {uuid} {name}: {tflops:.1f} TFLOP/s' + ('   SLOW' if flag else ''))
    return 1 if slow else 0


if __name__ == '__main__':
    sys.exit(main())
