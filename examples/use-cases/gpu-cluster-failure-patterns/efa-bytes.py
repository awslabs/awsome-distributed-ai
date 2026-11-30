#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Print the bytes each EFA device sent, received and sent again during a sweep.

    python3 efa-bytes.py <sweep log>

The argument is the sweep's log, the path that ends in .nccl.log, as for
summarize.py. The sweep saves the change of every EFA byte counter on each node
beside that log, in <name>.counters.log (efa-counters.py delta): one JSON line
per node, with 18 counters on g7.48xlarge. This prints three of them for each
device, one line per device, so that two runs can be compared at a glance. A
counter that the node did not report is printed as n/a, never as 0: a missing
counter is not zero traffic.
"""
import json
import sys


def amount(counters, device, name):
    value = counters.get(f'/sys/class/infiniband/{device}/ports/1/hw_counters/{name}')
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def gigabytes(value):
    return '    n/a   ' if value is None else f'{value / 1e9:7.1f} GB'


def main(argv):
    if len(argv) != 2 or not argv[1].endswith('.nccl.log'):
        print('Usage: python3 efa-bytes.py <sweep log, the path that ends in .nccl.log>', file=sys.stderr)
        return 2
    path = argv[1][:-len('.nccl.log')] + '.counters.log'
    try:
        with open(path) as stream:
            lines = [line for line in stream if line.strip()]
    except OSError as error:
        print(f'Cannot read the counters of this sweep: {path} ({error.strerror})', file=sys.stderr)
        return 1
    for line in lines:
        node = json.loads(line)
        counters = node.get('deltas_bytes') or {}
        devices = sorted({name.split('/')[4] for name in counters if name.startswith('/sys/class/infiniband/')})
        if not devices:
            print(f"{node.get('host', '?')}  no EFA byte counters in this record")
        for device in devices:
            again = amount(counters, device, 'retrans_bytes')
            print(f"{node.get('host', '?')}  {device:11}  sent {gigabytes(amount(counters, device, 'tx_bytes'))}  "
                  f"received {gigabytes(amount(counters, device, 'rx_bytes'))}  "
                  f"retrans {'n/a' if again is None else again}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
