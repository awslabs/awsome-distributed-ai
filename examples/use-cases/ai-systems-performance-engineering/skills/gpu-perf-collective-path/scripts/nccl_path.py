#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Which path the collectives took, layer by layer, from NCCL's INFO lines. Standard library only.

  nccl_path.py LOG [LOG ...] [--expect-ranks 16]

Run the job with NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=INIT,ENV,NET,TUNING in the ranks'
environment. The script reads, per process:

  1  Using network <name>              the network NCCL chose: the plugin (AWS Libfabric) or Socket
  2  Using transport protocol <p>      aws-ofi-nccl's transport: RDMA or SENDRECV
  3  Selected provider is <p>          the libfabric provider: efa on EFA
  -  NCCL_PROTO / Algo ... proto       the protocol settings and choices that rank 0 logged (TUNING)

Layer 4, the bytes the EFA devices moved, comes from efa_counters.py. A Socket network means the
plugin was not used: the collectives ran over TCP without an error. Exit 0 when every process used
the plugin over the efa provider, 1 when any used Socket or another provider, 2 when undecided.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

PROCESS = re.compile(r'^(?:\[\d+\]\s*)?(?:\d+:\s*)?(\S+?):(\d+):\d+ \[(\d+)\] NCCL INFO ')
PATTERNS = {
    'network': re.compile(r'NCCL INFO Using network (.+?)\s*$'),
    'transport': re.compile(r'Using transport protocol (\S+)'),
    'provider': re.compile(r'Selected [Pp]rovider is ([^,\s]+)'),
    'proto_env': re.compile(r'NCCL_PROTO set by environment to (\S+)'),
    'choice': re.compile(r'(\w+): (\d+) Bytes -> Algo (\w+) proto (\w+)'),
}


def read(paths):
    per_process, choices, proto_env = {}, Counter(), Counter()
    for path in paths:
        for line in Path(path).read_text(errors='replace').splitlines():
            m = PROCESS.search(line)
            key = (m.group(1), m.group(2)) if m else (str(path), '?')
            for name in ('network', 'transport', 'provider'):
                v = PATTERNS[name].search(line)
                if v:
                    per_process.setdefault(key, {}).setdefault(name, Counter())[v.group(1)] += 1
            v = PATTERNS['proto_env'].search(line)
            if v:
                proto_env[v.group(1)] += 1
            v = PATTERNS['choice'].search(line)
            if v:
                choices[(v.group(1), v.group(3), v.group(4))] += 1
    return per_process, choices, proto_env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('logs', nargs='+')
    p.add_argument('--expect-ranks', type=int)
    a = p.parse_args(argv)
    procs, choices, proto_env = read(a.logs)
    layer = {name: Counter() for name in ('network', 'transport', 'provider')}
    for values in procs.values():
        for name in layer:
            for v in values.get(name, {}):
                layer[name][v] += 1
    with_network = sum(1 for v in procs.values() if 'network' in v)
    print(f'processes with a "Using network" line: {with_network}' +
          (f' of {a.expect_ranks} expected' if a.expect_ranks else ''))
    for n, (name, label) in enumerate((('network', 'Using network'), ('transport', 'Using transport protocol'),
                                       ('provider', 'Selected provider is')), 1):
        print(f'  {n} {label:<26} ' + (', '.join(f'{k}: {c} process(es)' for k, c in layer[name].items()) or 'not logged'))
    print(f'  - NCCL_PROTO from the environment: {dict(proto_env) or "not logged (unset, or ENV not in NCCL_DEBUG_SUBSYS)"}')
    if choices:
        print('  - protocol choices logged (TUNING):')
        for (coll, algo, proto), c in sorted(choices.items())[:12]:
            print(f'      {coll} algo {algo} proto {proto}: {c} message size(s)')
    networks = set(layer['network'])
    socket = any(n.lower().startswith('socket') for n in networks)
    if socket:
        print('VERDICT: Socket fallback: the plugin was not used by some or all processes; the collectives ran over TCP')
        return 1
    if not networks or (a.expect_ranks and with_network < a.expect_ranks):
        print('VERDICT: undecided: "Using network" missing for some processes; check NCCL_DEBUG=INFO reached every rank')
        return 2
    providers = set(layer['provider'])
    if providers and providers != {'efa'}:
        print(f'VERDICT: provider is {sorted(providers)}, not efa')
        return 1
    if not providers:
        print('VERDICT: plugin network in use; provider not logged (add NET to NCCL_DEBUG_SUBSYS) - read the EFA counters')
        return 2
    logged = sum(layer['provider'].values())
    print(f'VERDICT: the plugin network on every process with a network line, and provider efa on the '
          f'{logged} process(es) that logged it; confirm with the EFA counters')
    return 0


if __name__ == '__main__':
    sys.exit(main())
