#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Measure each visible GPU's memory-read rate with a streaming read. Needs PyTorch with CUDA.

  memread_check.py [--gib 1] [--trials 30]

Sums a --gib GiB tensor on each GPU and reports the median read rate in GB/s, the memory-read
ceiling that mbu.py takes. It only reads; it changes no setting. Run with nothing else on the GPUs.
"""
import argparse
import socket
import statistics
import sys

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gib', type=float, default=1.0)
    p.add_argument('--trials', type=int, default=30)
    a = p.parse_args()
    if not torch.cuda.is_available():
        print('no CUDA device visible', file=sys.stderr)
        return 2
    n = int(a.gib * 2 ** 30 // 4)
    print(f'host {socket.gethostname()}: streaming read of {a.gib:g} GiB, median of {a.trials}')
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_device(i)
        x = torch.ones(n, device=i, dtype=torch.float32)
        x.sum()
        torch.cuda.synchronize(i)
        rates = []
        for _ in range(a.trials):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            x.sum()
            e.record()
            e.synchronize()
            rates.append(n * 4 / (s.elapsed_time(e) / 1e3) / 1e9)
        print(f'  gpu {i} {torch.cuda.get_device_name(i)}: {statistics.median(rates):.0f} GB/s')
        del x
    return 0


if __name__ == '__main__':
    sys.exit(main())
