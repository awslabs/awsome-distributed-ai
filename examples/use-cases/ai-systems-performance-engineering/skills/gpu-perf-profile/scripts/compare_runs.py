#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Has a change shown an effect? Compare repeated runs with and without it. Arithmetic only.

  compare_runs.py --before 41.2 40.8 41.5 --after 38.9 39.4 39.1 [--lower-is-better | --higher-is-better]

Values are one number per run: seconds per update (default, lower is better) or tokens per second
(--higher-is-better). The change has shown an effect only when the two sets do not overlap: every
run with the change beats every run without it. Otherwise the difference is within the
run-to-run spread and the verdict is "not shown": repeat both runs on the same allocation. At least
three runs per side are needed: with two each, two sets with no real difference separate in a given
direction one time in six; with three each, one time in twenty.
"""
import argparse
import statistics
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--before', type=float, nargs='+', required=True)
    p.add_argument('--after', type=float, nargs='+', required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--lower-is-better', action='store_true', default=True)
    g.add_argument('--higher-is-better', action='store_true')
    a = p.parse_args(argv)
    higher = a.higher_is_better
    b, c = a.before, a.after
    mb, mc = statistics.median(b), statistics.median(c)
    print(f'before: median {mb:g}, range {min(b):g} to {max(b):g} over {len(b)} run(s)')
    print(f'after:  median {mc:g}, range {min(c):g} to {max(c):g} over {len(c)} run(s)')
    change = (mc - mb) / mb * 100 if mb else float('nan')
    print(f'median change: {change:+.1f} %')
    if len(b) < 3 or len(c) < 3:
        print('VERDICT: not shown; run each side at least three times on the same allocation')
        return 2
    better = min(c) > max(b) if higher else max(c) < min(b)
    worse = max(c) < min(b) if higher else min(c) > max(b)
    if better:
        print('VERDICT: improvement shown; every run with the change beats every run without it')
        return 0
    if worse:
        print('VERDICT: regression shown; every run with the change is worse than every run without it')
        return 1
    print('VERDICT: not shown; the runs overlap, so the difference is within the run-to-run spread')
    return 2


if __name__ == '__main__':
    sys.exit(main())
