#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Model FLOPs utilization (MFU) of a decoder-only transformer training run. Arithmetic only.

  mfu.py --params N --layers L --hidden D --seq T --gpus G
         (--tokens-per-second R | --tokens K --seconds S)
         (--peak-tflops P | --gpu-name NAME) [--gemm-tflops M] [--flop-per-token F]

FLOP per token is 6N + 12 L D T (PaLM, arXiv:2204.02311, appendix B) unless --flop-per-token is
given. Tokens are next-token targets: a sample of T positions has T - 1. MFU divides by the GPU
count times the dense BF16 peak, without structured sparsity. --gemm-tflops, a measured GEMM rate
per GPU, adds the share of that measured peak, which is not MFU.
"""
import argparse
import sys

# Dense BF16 peak per GPU in TFLOP/s and whether it is an estimate (see references/dense-peaks.md).
DENSE_BF16_PEAKS = {
    'NVIDIA RTX PRO 4500 Blackwell Server Edition': (202.8, True),   # g7.48xlarge
    'NVIDIA L40S': (362.05, False),                                    # g6e
    'NVIDIA RTX PRO 6000 Blackwell Server Edition': (467.8, True),   # g7e
}


def flop_per_token(params, layers, hidden, seq):
    return 6 * params + 12 * layers * hidden * seq


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--params', type=float)
    p.add_argument('--layers', type=int)
    p.add_argument('--hidden', type=int)
    p.add_argument('--seq', type=int)
    p.add_argument('--flop-per-token', type=float)
    p.add_argument('--tokens-per-second', type=float)
    p.add_argument('--tokens', type=float)
    p.add_argument('--seconds', type=float)
    p.add_argument('--gpus', type=int, required=True)
    p.add_argument('--peak-tflops', type=float)
    p.add_argument('--gpu-name')
    p.add_argument('--gemm-tflops', type=float)
    a = p.parse_args(argv)

    if a.flop_per_token:
        fpt, how = a.flop_per_token, 'given'
    elif None not in (a.params, a.layers, a.hidden, a.seq):
        fpt, how = flop_per_token(a.params, a.layers, a.hidden, a.seq), '6N + 12 L d T'
    else:
        p.error('give --flop-per-token, or all of --params --layers --hidden --seq')
    if a.tokens_per_second:
        rate = a.tokens_per_second
    elif a.tokens and a.seconds:
        rate = a.tokens / a.seconds
    else:
        p.error('give --tokens-per-second, or --tokens and --seconds')
    if a.peak_tflops:
        peak, estimated, source = a.peak_tflops, None, 'given'
    elif a.gpu_name in DENSE_BF16_PEAKS:
        peak, estimated = DENSE_BF16_PEAKS[a.gpu_name]
        source = 'from the table, an estimate' if estimated else 'from the table'
    else:
        p.error(f'no dense peak for {a.gpu_name!r}; give --peak-tflops from the datasheet, without sparsity')
    if rate <= 0 or a.gpus < 1 or peak <= 0:
        p.error('rate, GPUs and peak must be positive')

    flops = fpt * rate
    mfu = flops / (a.gpus * peak * 1e12)
    print(f'FLOP per token: {fpt:.4g} ({how})')
    print(f'model FLOP/s: {flops:.4g} over {a.gpus} GPUs at {rate:.6g} tokens/s')
    print(f'dense BF16 peak: {peak:g} TFLOP/s per GPU ({source})')
    print(f'MFU: {100 * mfu:.1f} %' + (' (peak is an estimate)' if estimated else ''))
    if a.gemm_tflops:
        print(f'share of your measured GEMM peak ({a.gemm_tflops:g} TFLOP/s per GPU): '
              f'{100 * flops / (a.gpus * a.gemm_tflops * 1e12):.1f} %  (not MFU)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
