#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Decode rate and memory-bandwidth utilization (MBU) of a served model. Arithmetic only.

  mbu.py --params N [--bytes-per-param 2] --read-gbps G [--step-ms S --requests R]

Each decode step reads every weight once and adds one token to each request in the step. The
time to read the weights at the memory-read ceiling G (GB/s per GPU) is the shortest step;
decode MBU = that time / the measured step time. It counts weights only (not the KV cache), and a
step can read faster than a streaming-read benchmark, so MBU can exceed 100 %. With R requests per
step, decode tokens/s per GPU = R / step seconds.
"""
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--params', type=float, required=True)
    p.add_argument('--bytes-per-param', type=float, default=2.0)
    p.add_argument('--read-gbps', type=float, required=True, help='memory-read ceiling per GPU in GB/s')
    p.add_argument('--step-ms', type=float)
    p.add_argument('--requests', type=int, default=1)
    a = p.parse_args(argv)
    weight_bytes = a.params * a.bytes_per_param
    floor_s = weight_bytes / (a.read_gbps * 1e9)
    print(f'weights: {weight_bytes / 1e9:.3f} GB; read at {a.read_gbps:g} GB/s in {floor_s * 1e3:.2f} ms')
    print(f'one request per GPU at that step: {1 / floor_s:.0f} tokens/s; {a.requests} request(s) '
          f'if the step did not grow: {a.requests / floor_s:.0f} tokens/s')
    if a.step_ms:
        step = a.step_ms / 1e3
        print(f'measured step {a.step_ms:g} ms with {a.requests} request(s): '
              f'{a.requests / step:.0f} decode tokens/s per GPU, MBU {100 * floor_s / step:.1f} %')
    return 0


if __name__ == '__main__':
    sys.exit(main())
