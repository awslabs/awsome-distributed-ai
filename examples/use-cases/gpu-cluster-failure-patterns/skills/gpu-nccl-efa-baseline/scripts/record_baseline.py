#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Record a healthy NCCL/EFA baseline from a run's outputs, and compare a later run with it.

Record (from the outputs of one run; every input is optional except --nccl-tests or --nccl-log):

  record_baseline.py record --out baseline \\
      --nccl-log job.log                      # a log of the run with NCCL_DEBUG=INFO
      --nccl-tests all_reduce_perf.txt        # the nccl-tests output of the same run
      --efa node1-before.json:node1-after.json --efa node2-before.json:node2-after.json
      --healthcheck healthcheck.log           # output with [PASS]/[WARN]/[FAIL] lines
      --command "srun -N2 ... all_reduce_perf -b 8 -e 2G -f 2 -g 1" --nodes 2 --ranks-per-node 8

  writes baseline.json and baseline.md. Record a later run the same way (--out current).

Compare:

  record_baseline.py compare baseline.json current.json [--tolerance-pct 5] [--min-size 1048576]

  prints one line per check (SAME, CHANGED, MISSING or NOT COMPARABLE) and exits 1 if any
  check changed. Bandwidth is compared only at sizes of at least --min-size bytes, where
  run-to-run noise is small.

The EFA snapshots are the JSON that efa_counters.py snapshot prints. Nothing on the system is
read or changed: the script only parses the files it is given.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

SCHEMA = 1
# An optional task prefix (`0:` from srun -l) may precede every line.
TASK_PREFIX = r'^\s*(?:\d+:\s*)?'
RANK_ROW = re.compile(TASK_PREFIX + r'(\d+)\s+(\d+)\s+(\w+)\s+(\w+)\s+(-?\d+)\s+'
                      r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s*$')


def parse_nccl_log(text):
    networks = sorted(set(re.findall(r'Using network (\S+)', text)))
    plugin = re.search(r'NET/OFI Initializing (aws-ofi-nccl \S+)', text)
    nccl = re.search(r'NCCL version (\S+)', text)
    init_complete = len(re.findall(r'Init COMPLETE', text))
    warnings = sorted(set(m.strip() for m in re.findall(r'NCCL WARN (.*)', text)))[:20]
    return {
        'using_network': networks,
        'plugin': plugin.group(1) if plugin else None,
        'nccl_version': nccl.group(1) if nccl else None,
        'init_complete_lines': init_complete,
        'nccl_warnings': warnings,
    }


def parse_nccl_tests(text):
    rows = []
    for line in text.splitlines():
        m = RANK_ROW.match(line)
        if not m:
            continue
        g = m.groups()
        rows.append({
            'size_bytes': int(g[0]), 'count': int(g[1]), 'type': g[2], 'redop': g[3],
            'oop_algbw': float(g[6]), 'oop_busbw': float(g[7]), 'oop_wrong': g[8],
            'ip_algbw': float(g[10]), 'ip_busbw': float(g[11]), 'ip_wrong': g[12],
        })
    avg = re.search(r'Avg bus bandwidth\s*:\s*([\d.]+)', text)
    header = re.search(r'#\s*nThread.*', text)
    return {
        'rows': rows,
        'avg_busbw': float(avg.group(1)) if avg else None,
        'header': header.group(0).strip() if header else None,
        # nccl-tests run with -c 0 prints N/A in #wrong: correctness was not checked, which is not a failure.
        'all_correct': correctness(rows),
    }


def correctness(rows):
    """True if every #wrong is 0, False if any is nonzero, None if any was not checked (N/A)."""
    wrong = [w for r in rows for w in (r['oop_wrong'], r['ip_wrong'])]
    if not wrong or any(w.isdigit() and w != '0' for w in wrong):
        return False
    if any(not w.isdigit() for w in wrong):
        return None
    return True


def efa_delta(pair):
    before_path, after_path = pair.split(':', 1)
    before = json.loads(Path(before_path).read_text())
    after = json.loads(Path(after_path).read_text())
    if before.get('host') != after.get('host'):
        raise SystemExit(f'{pair}: snapshots come from different hosts')
    if not before['counters'] or not after['counters']:
        raise SystemExit(f'{pair}: a snapshot holds no EFA byte counters; is EFA present on {after.get("host")}?')
    if before['counters'].keys() != after['counters'].keys():
        raise SystemExit(f'{pair}: the EFA devices changed between snapshots; repeat the measurement')
    elapsed = after['time_unix'] - before['time_unix']
    devices = {}
    for dev, values in after['counters'].items():
        deltas = {name: value - before['counters'][dev].get(name, value) for name, value in values.items()}
        if any(d < 0 for d in deltas.values()):
            raise SystemExit(f'{pair}: counter reset on {dev}; repeat the measurement')
        devices[dev] = {'bytes': sum(deltas.values()), 'by_counter': deltas}
    return after['host'], {'elapsed_s': round(elapsed, 3), 'devices': devices}


def parse_healthcheck(text):
    lines = [l.strip() for l in text.splitlines() if re.match(TASK_PREFIX + r'\[(PASS|WARN|FAIL|SKIP)\]', l)]
    return {'lines': lines, 'fail': sum('[FAIL]' in l for l in lines), 'warn': sum('[WARN]' in l for l in lines)}


def record(args):
    if not (args.nccl_log or args.nccl_tests):
        raise SystemExit('give at least --nccl-log or --nccl-tests')
    data = {
        'schema': SCHEMA,
        'label': args.label,
        'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'shape': {'command': args.command, 'nodes': args.nodes, 'ranks_per_node': args.ranks_per_node},
        'sources': {},
    }
    if args.nccl_log:
        data['nccl'] = parse_nccl_log(args.nccl_log.read_text(errors='replace'))
        data['sources']['nccl_log'] = str(args.nccl_log)
    if args.nccl_tests:
        data['nccl_tests'] = parse_nccl_tests(args.nccl_tests.read_text(errors='replace'))
        data['sources']['nccl_tests'] = str(args.nccl_tests)
        if not data['nccl_tests']['rows']:
            raise SystemExit(f'{args.nccl_tests}: no nccl-tests result rows found')
    if args.efa:
        data['efa'] = dict(efa_delta(pair) for pair in args.efa)
    if args.healthcheck:
        data['healthcheck'] = parse_healthcheck(args.healthcheck.read_text(errors='replace'))
        if not data['healthcheck']['lines']:
            raise SystemExit(f'{args.healthcheck}: no [PASS], [WARN], [FAIL] or [SKIP] line found')
    out = Path(args.out)
    # Append the suffix: with_suffix would turn baseline-p5.48xlarge into baseline-p5.json.
    json_path, md_path = Path(f'{out}.json'), Path(f'{out}.md')
    json_path.write_text(json.dumps(data, indent=2) + '\n')
    md_path.write_text(render_md(data))
    print(f'wrote {json_path} and {md_path}')
    return 0


def render_md(d):
    s = [f'# NCCL/EFA baseline{": " + d["label"] if d.get("label") else ""}', '',
         f'Recorded {d["recorded_utc"]}. Compare a later run only with the same command and shape.', '',
         '| Item | Value |', '|---|---|']
    shape = d['shape']
    s.append(f'| Command | `{shape["command"]}` |' if shape['command'] else '| Command | not recorded |')
    s.append(f'| Nodes x ranks per node | {shape["nodes"] or "?"} x {shape["ranks_per_node"] or "?"} |')
    if 'nccl' in d:
        n = d['nccl']
        s.append(f'| Using network | {", ".join(n["using_network"]) or "not found"} |')
        s.append(f'| Plugin | {n["plugin"] or "not loaded or not logged"} |')
        s.append(f'| NCCL version | {n["nccl_version"] or "not logged"} |')
        s.append(f'| `Init COMPLETE` lines | {n["init_complete_lines"]} |')
    if 'nccl_tests' in d:
        t = d['nccl_tests']
        big = max(t['rows'], key=lambda r: r['size_bytes'])
        s.append(f'| Largest size | {big["size_bytes"]} B: busbw {big["oop_busbw"]} GB/s out of place, '
                 f'{big["ip_busbw"]} GB/s in place |')
        s.append(f'| Avg bus bandwidth | {t["avg_busbw"]} |')
        verdict = {True: '0 at every size', False: 'NONZERO at some size',
                   None: 'not checked (nccl-tests run with -c 0)'}[t['all_correct']]
        s.append(f'| Wrong elements | {verdict} |')
    for host, e in d.get('efa', {}).items():
        moved = sum(1 for v in e['devices'].values() if v['bytes'] > 0)
        s.append(f'| EFA devices that moved bytes, {host} | {moved} of {len(e["devices"])} |')
    if 'healthcheck' in d:
        h = d['healthcheck']
        s.append(f'| Health check | {h["fail"]} FAIL, {h["warn"]} WARN |')
    return '\n'.join(s) + '\n'


def compare(args):
    base = json.loads(args.baseline.read_text())
    cur = json.loads(args.current.read_text())
    results = []

    def add(status, check, detail):
        results.append((status, check, detail))

    bs, cs = base['shape'], cur['shape']
    comparable = all(bs[k] == cs[k] for k in ('command', 'nodes', 'ranks_per_node'))
    if not comparable:
        add('NOT COMPARABLE', 'shape', f'baseline {bs} vs current {cs}; bandwidth checks are only indicative')
    if 'nccl' in base and 'nccl' in cur:
        b, c = base['nccl'], cur['nccl']
        add('SAME' if b['using_network'] == c['using_network'] else 'CHANGED', 'Using network',
            f'{b["using_network"]} -> {c["using_network"]}')
        if any(n.lower().startswith('socket') for n in c['using_network']):
            add('CHANGED', 'Socket transport', 'NCCL uses TCP sockets between nodes; check the plugin and NCCL_NET')
        add('SAME' if b['plugin'] == c['plugin'] else 'CHANGED', 'plugin', f'{b["plugin"]} -> {c["plugin"]}')
        if b['nccl_version'] != c['nccl_version']:
            add('NOT COMPARABLE', 'NCCL version', f'{b["nccl_version"]} -> {c["nccl_version"]}')
        add('SAME' if b['init_complete_lines'] == c['init_complete_lines'] else 'CHANGED',
            'Init COMPLETE lines', f'{b["init_complete_lines"]} -> {c["init_complete_lines"]}')
    elif 'nccl' in base:
        add('MISSING', 'NCCL log', 'the current run has no NCCL log')
    if 'nccl_tests' in base and 'nccl_tests' in cur:
        brows = {r['size_bytes']: r for r in base['nccl_tests']['rows']}
        worst = None
        for r in cur['nccl_tests']['rows']:
            b = brows.get(r['size_bytes'])
            if not b or r['size_bytes'] < args.min_size or b['oop_busbw'] <= 0:
                continue
            drop = 100 * (b['oop_busbw'] - r['oop_busbw']) / b['oop_busbw']
            if worst is None or drop > worst[0]:
                worst = (drop, r['size_bytes'], b['oop_busbw'], r['oop_busbw'])
        if worst is None:
            add('MISSING', 'busbw', f'no common sizes of at least {args.min_size} B')
        else:
            drop, size, was, now = worst
            status = 'CHANGED' if drop > args.tolerance_pct else 'SAME'
            add(status, 'busbw', f'largest drop {drop:.1f}% at {size} B ({was} -> {now} GB/s out of place; '
                                 f'tolerance {args.tolerance_pct}%)')
        checked = cur['nccl_tests']['all_correct']
        if checked is None:
            add('MISSING', 'wrong elements', 'not checked in the current run (nccl-tests -c 0)')
        else:
            add('SAME' if checked else 'CHANGED', 'wrong elements',
                '0 at every size' if checked else 'nonzero #wrong in the current run')
    elif 'nccl_tests' in base:
        add('MISSING', 'nccl-tests', 'the current run has no nccl-tests output')
    if 'efa' in base:
        for host, b in base['efa'].items():
            c = cur.get('efa', {}).get(host)
            if not c:
                add('MISSING', f'EFA {host}', 'no EFA snapshots for this host in the current run')
                continue
            bmoved = {d for d, v in b['devices'].items() if v['bytes'] > 0}
            cmoved = {d for d, v in c['devices'].items() if v['bytes'] > 0}
            add('SAME' if bmoved == cmoved else 'CHANGED', f'EFA devices moving bytes, {host}',
                f'{sorted(bmoved)} -> {sorted(cmoved)}')
    if 'healthcheck' in base and 'healthcheck' not in cur:
        add('MISSING', 'health check', 'the current run has no health-check output')
    if 'healthcheck' in base and 'healthcheck' in cur:
        b, c = base['healthcheck'], cur['healthcheck']
        same = (b['fail'], b['warn']) == (c['fail'], c['warn'])
        add('SAME' if same else 'CHANGED', 'health check',
            f'{b["fail"]} FAIL/{b["warn"]} WARN -> {c["fail"]} FAIL/{c["warn"]} WARN')

    for status, check, detail in results:
        print(f'{status:<15} {check}: {detail}')
    return 1 if any(s == 'CHANGED' for s, _, _ in results) else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record')
    r.add_argument('--out', default='baseline', help='output path without suffix (default: baseline)')
    r.add_argument('--label')
    r.add_argument('--nccl-log', type=Path)
    r.add_argument('--nccl-tests', type=Path)
    r.add_argument('--efa', action='append', metavar='BEFORE.json:AFTER.json')
    r.add_argument('--healthcheck', type=Path)
    r.add_argument('--command', help='the exact benchmark command line')
    r.add_argument('--nodes', type=int)
    r.add_argument('--ranks-per-node', type=int)
    c = sub.add_parser('compare')
    c.add_argument('baseline', type=Path)
    c.add_argument('current', type=Path)
    c.add_argument('--tolerance-pct', type=float, default=5.0)
    c.add_argument('--min-size', type=int, default=1 << 20)
    args = p.parse_args()
    return record(args) if args.cmd == 'record' else compare(args)


if __name__ == '__main__':
    sys.exit(main())
