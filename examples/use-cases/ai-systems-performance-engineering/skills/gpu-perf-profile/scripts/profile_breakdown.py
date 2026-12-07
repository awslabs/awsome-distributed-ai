#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Where the GPU time of one training update goes, from a torch.profiler trace. Standard library only.

  profile_breakdown.py TRACE.json [TRACE2.json ...] [--update U | --step N] [--top 5]

torch.profiler names the CPU span of each step ProfilerStep#N, counting from 0, so update u (counted
from 1) is ProfilerStep#<u-1>; --step N selects a span by its own number. The default is the last
complete update: the second-to-last span, because the last span runs from the final prof.step()
to prof.stop() and holds no update. GPU work runs after the CPU code that launched it, so the
update's kernels are the ones whose launch (the cuda_runtime event with the same correlation id)
lies inside the span, and the window is from the first of them to start to the last to end. A
trace without correlation ids falls back to the CPU span and says so. For the window it reports,
in seconds and as a share of the update:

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
    covered = 0.0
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
    """CPU spans of the steps only: a gpu_user_annotation of the same name is not the step."""
    out = {}
    for e in events:
        name = e.get('name', '')
        if name.startswith('ProfilerStep#') and e.get('cat') in ('user_annotation', 'cpu_op', None):
            try:
                out[int(name.split('#', 1)[1])] = (e['ts'], e['ts'] + e['dur'])
            except ValueError:
                pass
    return out


def correlation(e):
    return (e.get('args') or {}).get('correlation')


def breakdown(events, step=None, top=5):
    spans = steps(events)
    if not spans:
        raise SystemExit('no ProfilerStep# span in the trace: profile with torch.profiler and call prof.step() per update')
    if step is None:
        numbers = sorted(spans)
        step = numbers[-2] if len(numbers) > 1 else numbers[-1]
    if step not in spans:
        raise SystemExit(f'no ProfilerStep#{step}; the trace has {sorted(spans)}')
    cpu_lo, cpu_hi = spans[step]
    launched = {correlation(e) for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')
                and cpu_lo <= e['ts'] < cpu_hi and correlation(e) is not None}
    gpu = [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    mine = [e for e in gpu if correlation(e) in launched]
    if mine:
        lo, hi = min(e['ts'] for e in mine), max(e['ts'] + e['dur'] for e in mine)
        how = 'kernels launched in the step'
    else:
        lo, hi, mine = cpu_lo, cpu_hi, gpu
        how = 'the CPU span (no correlation ids: GPU work that lags the span is missed)'
    kernels = [e for e in mine if e.get('cat') == 'kernel']
    copies = [e for e in mine if e.get('cat') in ('gpu_memcpy', 'gpu_memset')]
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
        'step': step, 'window': how, 'cpu_seconds': (cpu_hi - cpu_lo) / 1e6, 'seconds': length / 1e6,
        'compute': total(compute_u) / 1e6, 'nccl': total(nccl_u) / 1e6,
        'exposed': subtract(nccl_u, compute_u) / 1e6, 'idle': (length - total(busy)) / 1e6,
        'top': sorted(per_kernel.items(), key=lambda kv: -kv[1])[:top],
    }


def show(name, t):
    share = lambda s: f'{100 * s / t["seconds"]:5.1f} %' if t['seconds'] else '  n/a'
    print(f'{name}: update {t["step"] + 1} (ProfilerStep#{t["step"]}), GPU window {t["seconds"]:.4f} s '
          f'from {t["window"]}; CPU span {t["cpu_seconds"]:.4f} s')
    for label, key, note in (('compute kernels busy', 'compute', ''), ('NCCL kernels busy', 'nccl', ''),
                             ('communication not overlapped', 'exposed', '  (NCCL busy, no compute kernel)'),
                             ('GPU idle', 'idle', '  (no kernel, no copy)')):
        print(f'  {label:<30}{t[key]:9.4f} s  {share(t[key])}{note}')
    print('  top kernels by time')
    for kname, us in t['top']:
        print(f'    {us / 1e6:9.4f} s  {kname[:100]}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('traces', nargs='+', type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--update', type=int, help='update number counted from 1 (ProfilerStep#<update-1>)')
    g.add_argument('--step', type=int, help='ProfilerStep number')
    p.add_argument('--top', type=int, default=5)
    a = p.parse_args(argv)
    tables = []
    for path in a.traces:
        step = a.step if a.step is not None else (a.update - 1 if a.update is not None else None)
        t = breakdown(load(path), step, a.top)
        show(path.name, t)
        tables.append((path.name, t))
    if len(tables) > 1:
        slowest = max(tables, key=lambda nt: nt[1]['seconds'])
        print(f'slowest rank: {slowest[0]} ({slowest[1]["seconds"]:.3f} s); read its table first')
    return 0


if __name__ == '__main__':
    sys.exit(main())
