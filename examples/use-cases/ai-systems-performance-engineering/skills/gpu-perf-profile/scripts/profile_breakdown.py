#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Where the GPU time of one training update goes, from a torch.profiler trace. Standard library only.

  profile_breakdown.py TRACE.json [TRACE2.json ...] [--update U] [--top 5]

The window of update u is the CPU span ProfilerStep#u that torch.profiler records per step
(default: the last one). For that window it reports, in seconds and as a share of the update:

  compute kernels busy        union of non-NCCL kernel intervals over all streams
  NCCL kernels busy           union of kernels whose name starts with ncclDevKernel or ncclKernel
  communication not overlapped  NCCL busy while no compute kernel runs: a hypothesis about waiting
  GPU idle                    no kernel and no copy running
  top kernels                 the kernels with the most time in the window

Several traces (one per rank) print one table each and name the rank with the longest update.
Kernel times show when kernels ran, not which computation waited for a collective.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

NCCL_PREFIXES = ('ncclDevKernel', 'ncclKernel')


def load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        data = json.load(f)
    events = data['traceEvents'] if isinstance(data, dict) else data
    return [e for e in events if e.get('ph') == 'X' and 'dur' in e and 'ts' in e]


def merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def total(intervals):
    return sum(hi - lo for lo, hi in intervals)


def subtract(a, b):
    """Length of the union a minus the union b (both merged)."""
    covered, j = 0.0, 0
    for lo, hi in a:
        for blo, bhi in b:
            if bhi <= lo or blo >= hi:
                continue
            covered += min(hi, bhi) - max(lo, blo)
    return total(a) - covered


def clip(events, lo, hi):
    return merge([(max(e['ts'], lo), min(e['ts'] + e['dur'], hi)) for e in events
                  if e['ts'] < hi and e['ts'] + e['dur'] > lo])


def steps(events):
    out = {}
    for e in events:
        name = e.get('name', '')
        if name.startswith('ProfilerStep#'):
            try:
                out[int(name.split('#', 1)[1])] = (e['ts'], e['ts'] + e['dur'])
            except ValueError:
                pass
    return out


def breakdown(events, update=None, top=5):
    spans = steps(events)
    if not spans:
        raise SystemExit('no ProfilerStep# span in the trace: profile with torch.profiler and call prof.step() per update')
    if update is None:
        update = max(spans)
    if update not in spans:
        raise SystemExit(f'no ProfilerStep#{update}; the trace has {sorted(spans)}')
    lo, hi = spans[update]
    kernels = [e for e in events if e.get('cat') == 'kernel']
    copies = [e for e in events if e.get('cat') in ('gpu_memcpy', 'gpu_memset')]
    nccl = [k for k in kernels if k.get('name', '').startswith(NCCL_PREFIXES)]
    compute = [k for k in kernels if not k.get('name', '').startswith(NCCL_PREFIXES)]
    nccl_u, compute_u = clip(nccl, lo, hi), clip(compute, lo, hi)
    busy = clip(kernels + copies, lo, hi)
    per_kernel = {}
    for k in kernels:
        s = min(k['ts'] + k['dur'], hi) - max(k['ts'], lo)
        if s > 0:
            per_kernel[k['name']] = per_kernel.get(k['name'], 0.0) + s
    length = hi - lo
    return {
        'update': update, 'seconds': length / 1e6,
        'compute': total(compute_u) / 1e6, 'nccl': total(nccl_u) / 1e6,
        'exposed': subtract(nccl_u, compute_u) / 1e6, 'idle': (length - total(busy)) / 1e6,
        'top': sorted(per_kernel.items(), key=lambda kv: -kv[1])[:top],
    }


def show(name, t):
    share = lambda s: f'{100 * s / t["seconds"]:5.1f} %' if t['seconds'] else '  n/a'
    print(f'{name}: update ProfilerStep#{t["update"]}, {t["seconds"]:.3f} s')
    for label, key, note in (('compute kernels busy', 'compute', ''), ('NCCL kernels busy', 'nccl', ''),
                             ('communication not overlapped', 'exposed', '  (NCCL busy, no compute kernel)'),
                             ('GPU idle', 'idle', '  (no kernel, no copy)')):
        print(f'  {label:<30}{t[key]:8.3f} s  {share(t[key])}{note}')
    print('  top kernels by time')
    for kname, us in t['top']:
        print(f'    {us / 1e6:8.3f} s  {kname[:100]}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('traces', nargs='+', type=Path)
    p.add_argument('--update', type=int)
    p.add_argument('--top', type=int, default=5)
    a = p.parse_args(argv)
    tables = []
    for path in a.traces:
        t = breakdown(load(path), a.update, a.top)
        show(path.name, t)
        tables.append((path.name, t))
    if len(tables) > 1:
        slowest = max(tables, key=lambda nt: nt[1]['seconds'])
        print(f'slowest rank: {slowest[0]} ({slowest[1]["seconds"]:.3f} s); read its table first')
    return 0


if __name__ == '__main__':
    sys.exit(main())
