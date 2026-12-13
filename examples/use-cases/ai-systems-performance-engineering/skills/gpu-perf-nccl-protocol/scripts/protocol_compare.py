#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Compare two nccl-tests runs size by size: NCCL's own protocol choice and one fixed protocol.

  protocol_compare.py CHOICE.txt FIXED.txt [--labels "NCCL choice" "NCCL_PROTO=Simple"] [--margin-pct 10]

Each file is the output of one nccl-tests binary (for example all_reduce_perf), with or without
srun -l task prefixes. For every size in both, prints the out-of-place time and bus bandwidth of
each run, and marks sizes where one is faster by more than --margin-pct. Repeat both runs before
trusting a difference near the margin. Standard library only.
"""
import argparse
import re
import sys

ROW = re.compile(r'^\s*(?:\d+:\s*)?(\d+)\s+(\d+)\s+(\w+)\s+(\w+)\s+(-?\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s')


def rows(path):
    out = {}
    for line in open(path, errors='replace'):
        m = ROW.match(line)
        if m:
            out[int(m.group(1))] = (float(m.group(6)), float(m.group(8)))
    return out


def human(n):
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if n < 1024 or unit == 'GiB':
            return f'{n:g} {unit}'
        n /= 1024


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('choice')
    p.add_argument('fixed')
    p.add_argument('--labels', nargs=2, default=['NCCL choice', 'fixed protocol'])
    p.add_argument('--margin-pct', type=float, default=10.0)
    a = p.parse_args(argv)
    c, f = rows(a.choice), rows(a.fixed)
    sizes = sorted(set(c) & set(f))
    if not sizes:
        print('no common sizes with result rows in both files', file=sys.stderr)
        return 2
    print(f'{"size":>10}  {a.labels[0] + " busbw":>22}  {a.labels[1] + " busbw":>26}  faster')
    worse = 0
    for s in sizes:
        (ct, cb), (ft, fb) = c[s], f[s]
        ratio = ct / ft if ft else float('nan')
        mark = ''
        if ratio > 1 + a.margin_pct / 100:
            mark, worse = f'{a.labels[1]} ({ratio:.1f}x)', worse + 1
        elif ratio < 1 - a.margin_pct / 100:
            mark = f'{a.labels[0]} ({1 / ratio:.1f}x)'
        print(f'{human(s):>10}  {cb:>18.2f} GB/s  {fb:>22.2f} GB/s  {mark}')
    print(f'{worse} of {len(sizes)} size(s) are more than {a.margin_pct:g} % slower with {a.labels[0]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
