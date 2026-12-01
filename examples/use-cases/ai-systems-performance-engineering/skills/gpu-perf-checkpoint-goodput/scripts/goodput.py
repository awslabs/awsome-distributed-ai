#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Training goodput of a way of saving checkpoints, and a first estimate of the save interval.

  goodput.py --initial-tokens A --retained-tokens B --seconds S --fault-free-tps R
  goodput.py --save-seconds C --mtbf-hours M          (Young/Daly first estimate)

Retained progress rate = (B - A) / S, where B is the tokens of the updates that the last COMPLETE
checkpoint holds, A those of the state the interval started from, and S the interval's wall time,
ended after the last save is complete. Training goodput = retained rate / fault-free rate, the
tokens per second of the same job, allocation, configuration and work per update, timed over
consecutive updates after warm-up with no saves and no profiler. Arithmetic only.
"""
import argparse
import math
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--initial-tokens', type=float)
    p.add_argument('--retained-tokens', type=float)
    p.add_argument('--seconds', type=float)
    p.add_argument('--fault-free-tps', type=float)
    p.add_argument('--save-seconds', type=float, help='time one save costs the job')
    p.add_argument('--mtbf-hours', type=float, help='mean time between failures of the whole job')
    a = p.parse_args(argv)
    done = False
    if None not in (a.initial_tokens, a.retained_tokens, a.seconds):
        if a.seconds <= 0 or a.retained_tokens < a.initial_tokens or a.initial_tokens < 0:
            p.error('need seconds > 0 and retained tokens >= initial tokens >= 0')
        rate = (a.retained_tokens - a.initial_tokens) / a.seconds
        print(f'retained progress: {a.retained_tokens - a.initial_tokens:.6g} tokens in {a.seconds:.6g} s '
              f'= {rate:.6g} tokens/s')
        if a.fault_free_tps:
            g = rate / a.fault_free_tps
            print(f'training goodput: {g:.3f} of the fault-free {a.fault_free_tps:.6g} tokens/s')
            if g > 1:
                print('warning: above 1: the fault-free run is not comparable (different work per update, or it saved or was profiled)')
        done = True
    if a.save_seconds and a.mtbf_hours:
        interval = math.sqrt(2 * a.save_seconds * a.mtbf_hours * 3600)
        print(f'first estimate of the time between saves (Young/Daly, sqrt(2 x save x MTBF)): {interval / 60:.1f} min')
        done = True
    if not done:
        p.error('give --initial-tokens --retained-tokens --seconds [--fault-free-tps], or --save-seconds --mtbf-hours')
    return 0


if __name__ == '__main__':
    sys.exit(main())
