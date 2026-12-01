#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Which scaled_dot_product_attention backend ran, from a torch.profiler trace. Standard library only.

  attention_backend.py TRACE.json [...]

Calling scaled_dot_product_attention does not prove that a fused kernel ran: PyTorch takes the
first enabled backend that accepts the input, and that can be the math backend, which writes the
T x T score matrix of every head to GPU memory. This counts the backend operators in the trace:

  flash      aten::_scaled_dot_product_flash_attention (and its backward)
  efficient  aten::_scaled_dot_product_efficient_attention (memory-efficient)
  cudnn      aten::_scaled_dot_product_cudnn_attention
  math       aten::_scaled_dot_product_attention_math
  eager      no SDPA operator, but aten::softmax with aten::bmm or aten::matmul: attention written out

and prints a verdict. Profile with the settings you train with; dropout or a shape change can
switch the backend, so check again after such a change.
"""
import gzip
import json
import sys
from pathlib import Path

BACKENDS = (('flash', '_scaled_dot_product_flash_attention'), ('efficient', '_scaled_dot_product_efficient_attention'),
            ('cudnn', '_scaled_dot_product_cudnn_attention'), ('math', '_scaled_dot_product_attention_math'))


def count(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        data = json.load(f)
    events = data['traceEvents'] if isinstance(data, dict) else data
    ops = [e.get('name', '') for e in events if e.get('cat') == 'cpu_op']
    counts = {name: sum(1 for o in ops if marker in o and 'backward' not in o) for name, marker in BACKENDS}
    counts['softmax'] = sum(1 for o in ops if o in ('aten::softmax', 'aten::_softmax'))
    counts['bmm'] = sum(1 for o in ops if o in ('aten::bmm', 'aten::matmul', 'aten::baddbmm'))
    return counts


def verdict(c):
    fused = [n for n in ('flash', 'efficient', 'cudnn') if c[n]]
    if fused and not c['math']:
        return f'fused: {", ".join(fused)}'
    if c['math']:
        return 'math backend ran: it writes the T x T matrices; check dtype, mask, dropout and head size'
    if c['softmax'] and c['bmm']:
        return 'eager attention: softmax and batched matmuls, no SDPA operator; the T x T matrices are in memory'
    return 'undecided: no attention operator found; profile a step that runs attention, with record_shapes off or on'


def main(argv=None):
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not paths or any(a in ('-h', '--help') for a in map(str, paths)):
        print(__doc__)
        return 0 if paths else 2
    for path in paths:
        c = count(path)
        print(f'{path.name}: ' + ', '.join(f'{k} {v}' for k, v in c.items()))
        print(f'  VERDICT: {verdict(c)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
