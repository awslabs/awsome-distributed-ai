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
  flash_attn flash_attn:: operators (the flash-attn package, as in transformers' flash_attention_2)
  flex       FlexAttention operators (flex_attention)
  eager      a matmul or bmm whose output is [.., T, T] with T >= 64, next to a softmax: the score
             matrix written out. Needs shapes in the trace (torch.profiler record_shapes=True);
             without them, eager attention cannot be told apart from the model's other matmuls

and prints a verdict. Profile with the settings you train with; dropout or a shape change can
switch the backend, so check again after such a change.
"""
import gzip
import json
import sys
from pathlib import Path

BACKENDS = (('flash', '_scaled_dot_product_flash_attention'), ('efficient', '_scaled_dot_product_efficient_attention'),
            ('cudnn', '_scaled_dot_product_cudnn_attention'), ('math', '_scaled_dot_product_attention_math'))


def square_output(e):
    """True for an attention-score matmul: both operands batched (>= 3-D), [.., T, e] x [.., e, T]
    with T >= 64. A projection multiplies by a 2-D weight, so it never matches, even when the
    sequence length equals the hidden size."""
    dims = (e.get('args') or {}).get('Input Dims') or []
    if len(dims) < 2 or not all(isinstance(d, list) and len(d) >= 3 for d in dims[:2]):
        return False
    a, b = dims[0], dims[1]
    return a[-1] == b[-2] and a[-2] == b[-1] and a[-2] >= 64


def count(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        data = json.load(f)
    events = data['traceEvents'] if isinstance(data, dict) else data
    ops = [e.get('name', '') for e in events if e.get('cat') == 'cpu_op']
    counts = {name: sum(1 for o in ops if marker in o and 'backward' not in o) for name, marker in BACKENDS}
    counts['flash_attn'] = sum(1 for o in ops if o.startswith('flash_attn::') and 'backward' not in o)
    counts['flex'] = sum(1 for o in ops if 'flex_attention' in o and 'backward' not in o)
    counts['softmax'] = sum(1 for o in ops if o in ('aten::softmax', 'aten::_softmax'))
    cpu = [e for e in events if e.get('cat') == 'cpu_op']
    counts['shapes'] = any('Input Dims' in (e.get('args') or {}) for e in cpu)
    counts['scores'] = sum(1 for e in cpu if e.get('name') in ('aten::bmm', 'aten::matmul', 'aten::baddbmm')
                           and square_output(e))
    return counts


def verdict(c):
    fused = [n for n in ('flash', 'efficient', 'cudnn', 'flash_attn', 'flex') if c[n]]
    if c['math']:
        return ('math backend ran' + (f' (beside {", ".join(fused)})' if fused else '')
                + ': it writes the T x T matrices; check dtype, mask, dropout and head size')
    if fused:
        return f'fused: {", ".join(fused)}'
    if c['scores'] and c['softmax']:
        return 'eager attention: matmuls with a T x T output next to softmax; the score matrices are in memory'
    if not c['shapes']:
        return ('undecided: no fused or math attention operator; the trace has no shapes, so eager attention '
                'cannot be told apart from other matmuls. Profile again with record_shapes=True')
    return 'undecided: no attention operator and no T x T matmul found; profile a step that runs attention'


def main(argv=None):
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not paths or any(a in ('-h', '--help') for a in map(str, paths)):
        print(__doc__)
        return 0 if paths else 2
    for path in paths:
        c = count(path)
        print(f'{path.name}: ' + ', '.join(f'{k} {v}' for k, v in c.items() if k != 'shapes'))
        print(f'  VERDICT: {verdict(c)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
