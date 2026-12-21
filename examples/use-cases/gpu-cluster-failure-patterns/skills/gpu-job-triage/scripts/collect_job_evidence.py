#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Gather the evidence of a failed or stuck distributed GPU job into one folder. Read-only.

  collect_job_evidence.py --job 48121 [--logs 'ranks/*.log' ...] [--nodes-via ssh|srun] [--sudo]
  collect_job_evidence.py --logs job.log rank*.log [--kernel-log node-a.kern ...]   # no scheduler

Writes into --out (default evidence-<job or time>/):

  summary.md       read this first: job state, transport lines, the earliest errors across all
                   ranks sorted by time, timeouts per rank, node findings, and what was not collected
  findings.json    matched lines with category, time, rank, file and line number: per category,
                   the earliest 200 by time and the first untimed line of each file and category. Counts and the
                   ranks that printed a timeout are computed from every line, not from this list
  job/             sacct and scontrol output (with --job)
  logs/            copies of the logs that were read, under their path relative to the logs'
                   common folder (files over --max-copy-mb are referenced, not copied)
  nodes/<host>.json  node state (with --nodes-via): boot time, kernel-log lines of interest of
                   every boot since --since (the job start), whether the journal still covers a
                   reboot in that window,
                   GPU recovery actions, compute processes, EFA byte counters, full file systems

--nodes-via ssh runs this script on each node with `ssh <node> python3 - --node-mode`;
--nodes-via srun uses `srun --overlap --jobid <job>` and needs the job to be still running.
Both only read. --sudo reads the kernel log through `sudo -n`. Log times without a zone are taken
as UTC, except dmesg -T and syslog-style times ("Nov 05 13:44:27"), which are local time; save
kernel logs with `journalctl -k -o short-iso-precise --utc` to avoid the question. --since, and the job start from sacct that it defaults to, are read in each node's local
time unless they carry a zone, as Slurm prints job times in local time.
With --since, kernel messages of every boot since then are read (journalctl _TRANSPORT=kernel);
a node that rebooted in that window and whose journal holds nothing from before it is reported
undecided. Nothing is restarted, drained, cancelled or reset.
"""
import argparse
import datetime as dt
import collections
import glob
import heapq
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys

UTC = dt.timezone.utc
# Categories of lines that report a problem, most specific first: a line gets the first match.
ERROR_PATTERNS = [
    ('xid', r'NVRM: Xid'),
    ('cuda_error', r'CUDA error|device-side assert|AcceleratorError|illegal memory access|Assertion `.*` failed|'
                   r'uncorrectable ECC|CUDA_ERROR_\w+|cudaError\w+'),
    ('nccl_timeout', r'Watchdog caught collective operation timeout|collective operation timeout|'
                     r'WorkNCCL\(.*Timeout\(ms\)'),
    ('nccl_error', r'NCCL WARN|NCCL error|nccl(Internal|System|Remote|InvalidUsage)Error|'
                   r'unhandled (system|cuda) error'),
    ('network', r'Connection closed by remote peer|Connection reset by peer|Bad queue pair|'
                r'Failed to process command|\befa\b.*(error|fail)|fi_\w+ (failed|returned)'),
    ('storage', r'No space left on device|ENOSPC|Input/output error|Read-only file system|'
                r'Disk quota exceeded|EXT4-fs error|Buffer I/O error'),
    ('memory', r'Out of memory|OutOfMemoryError|oom-kill|oom_reaper|Killed process|killed by signal'),
    # Replica checks report a disagreeing rank as "checksum ... differs" or "N/M checksums agree".
    ('numeric', r'\bNaN\b|loss\W{0,3}(is\W{0,3})?nan\b|checksum mismatch|\b[1-9]\d* mismatch|'
                r'checksum \S+ differs from the other \d+ ranks|rank \d+ differed on \d+ of \d+ steps|'
                r'RESULT: MISMATCH'),
    ('python_error', r'Traceback \(most recent call last\)|\b[A-Z]\w*(Error|Exception): '),
    ('exit', r'SIGABRT|SIGSEGV|SIGBUS|exited with exit code [1-9]|exitcode\s*:\s*-?[1-9]|'
             r'ChildFailedError|srun: error'),
]
ERROR_RES = [(name, re.compile(rx, re.I if name in ('network',) else 0)) for name, rx in ERROR_PATTERNS]
INFO_RES = {
    'using_network': re.compile(r'Using network (\S+)'),
    'plugin': re.compile(r'NET/OFI Initializing (aws-ofi-nccl \S+)'),
    'init_complete': re.compile(r'Init COMPLETE'),
    'nccl_version': re.compile(r'NCCL version (\S+)'),
    # Not group_world_size (torchrun's node count) or LOCAL_WORLD_SIZE (ranks per node).
    'world_size': re.compile(r'(?<![\w])(?:world_size|WORLD_SIZE)=(\d+)'),
}
RANK_RE = re.compile(r'\[rank(\d+)\]|\[Rank (\d+)\]|\brank[= ](\d+)\b', re.I)
ISO_RE = re.compile(r'(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:\.\d+)?)(Z|[+-]\d{2}:?\d{2})?')
GLOG_RE = re.compile(r'\[[EWIF](\d{2})(\d{2}) (\d{2}:\d{2}:\d{2}(?:\.\d+)?)')
DMESG_T_RE = re.compile(r'\[\w{3} (\w{3}) +(\d+) (\d{2}:\d{2}:\d{2}) (\d{4})\]')
# journalctl's default output and syslog: "Nov 05 13:44:27 host ...", in local time, without a year.
SYSLOG_RE = re.compile(r'^(?:<\d+>)?([A-Z][a-z]{2}) +(\d{1,2}) (\d{2}:\d{2}:\d{2})(?:\.\d+)? ')
RANK_FILE_RE = re.compile(r'rank[-_]?(\d+)', re.I)
# Word boundaries keep "default", "failover" and the like out.
ERRORISH = re.compile(r'\b(errors?|fail(ed|ure)?|faults?|killed|out of memory|oom-kill|uncorrectable|reset|'
                      r'read-only|fallen off|timed? ?out|hardware error)\b', re.I)
UNIX_RE = re.compile(r'timestamp=(\d{10}(?:\.\d+)?)')
TIME_IN_LINE = re.compile(ISO_RE.pattern + '|' + GLOG_RE.pattern + '|' + DMESG_T_RE.pattern + '|'
                          + SYSLOG_RE.pattern.lstrip('^') + '|' + UNIX_RE.pattern)
KERNEL_INTEREST = re.compile(r'NVRM|Xid|\befa\b|\boom|Out of memory|Killed process|I/O error|EXT4-fs|'
                             r'nvme|NVMe|Hardware Error|mce:|PCIe Bus Error|AER', re.I)
MAX_MATCHES_PER_CATEGORY = 200


# ---------- small helpers ----------

def run(cmd, timeout=120, stdin=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=stdin)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, '', str(e)


def six_digits(clock):
    # Python before 3.11 accepts only 3 or 6 fraction digits; PyTorch logs print 9.
    whole, _, frac = clock.partition('.')
    return f'{whole}.{(frac + "000000")[:6]}' if frac else whole


def parse_time(line, year):
    m = ISO_RE.search(line)
    if m:
        frac = six_digits(m.group(2))
        zone = m.group(3) or '+00:00'
        if zone == 'Z':
            zone = '+00:00'
        elif ':' not in zone:
            zone = zone[:3] + ':' + zone[3:]
        try:
            return dt.datetime.fromisoformat(f'{m.group(1)}T{frac}{zone}').astimezone(UTC)
        except ValueError:
            pass
    m = GLOG_RE.search(line)
    if m:
        try:
            return dt.datetime.fromisoformat(f'{year}-{m.group(1)}-{m.group(2)}T{six_digits(m.group(3))}+00:00')
        except ValueError:
            pass
    m = DMESG_T_RE.search(line)
    if m:
        try:  # dmesg -T prints local time
            return dt.datetime.strptime(' '.join(m.groups()), '%b %d %H:%M:%S %Y').astimezone(UTC)
        except ValueError:
            pass
    m = SYSLOG_RE.search(line)
    if m:
        try:  # local time, and the year comes from --year
            return dt.datetime.strptime(f'{year} {" ".join(m.groups())}', '%Y %b %d %H:%M:%S').astimezone(UTC)
        except ValueError:
            pass
    m = UNIX_RE.search(line)
    if m:
        return dt.datetime.fromtimestamp(float(m.group(1)), UTC)
    return None


def code(text):
    # Inline code that survives backticks inside the text.
    return f'`` {text} ``' if '`' in text else f'`{text}`'


def compact(ranks):
    """[2, 3, 4, 7] -> '2-4, 7'."""
    out, start = [], None
    for i, r in enumerate(ranks):
        if start is None:
            start = r
        if i + 1 == len(ranks) or ranks[i + 1] != r + 1:
            out.append(str(start) if start == r else f'{start}-{r}')
            start = None
    return ', '.join(out)


def rank_of(line):
    m = RANK_RE.search(line)
    return int(next(g for g in m.groups() if g is not None)) if m else None


# ---------- node mode: runs on a GPU node, prints JSON ----------

def boot_time():
    try:
        for line in Path('/proc/stat').read_text().splitlines():
            if line.startswith('btime '):
                return dt.datetime.fromtimestamp(int(line.split()[1]), UTC)
    except (OSError, ValueError):
        pass
    return None


def parse_since(since):
    """Read --since as a UTC time. A time with a zone (+hh:mm, Z or a trailing " UTC") keeps it;
    a time without one is in this node's local time, as Slurm prints job times. None if unreadable."""
    if not since:
        return None
    text, utc = since.strip(), False
    if text.upper().endswith(" UTC"):
        text, utc = text[:-4].strip(), True
    elif text.endswith("Z"):
        text, utc = text[:-1], True
    try:
        value = dt.datetime.fromisoformat(text.replace(" ", "T"))
    except ValueError:
        return None
    if utc:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else None
    return (value if value.tzinfo else value.astimezone()).astimezone(UTC)


def journal_since(since):
    """The --since value for journalctl: an explicit UTC time if readable, else as given (journalctl
    also understands forms such as "yesterday")."""
    parsed = parse_since(since)
    return f"{parsed:%Y-%m-%d %H:%M:%S} UTC" if parsed else since


def reboot_check(boot, since):
    """(rebooted, note): note is None when the check ran, else why its result is undecided."""
    if not since:
        return False, ("not checked: no --since (job start) given, so only the current boot was read; "
                       "Xid history before this boot is undecided")
    parsed = parse_since(since)
    if parsed is None:
        return False, f"undecided: --since {since!r} not understood, so a reboot after it cannot be ruled out"
    if boot is None:
        return False, "undecided: boot time unknown, so a reboot after --since cannot be ruled out"
    return boot > parsed, None


def journal_entries(out):
    """Lines of journalctl output, without its "-- No entries --" style markers."""
    return [l for l in out.splitlines() if l.strip() and not l.startswith("-- ")]


def journal_denied(err):
    # journalctl exits 0 with no entries when it may not read the system journal; only a hint on
    # stderr says so: "insufficient permissions", "No journal files", or, when the user can read
    # only their own journal, "not seeing messages from other users and the system".
    return any(hint in err for hint in ("insufficient permissions", "No journal files", "not seeing messages"))


def read_kernel(prefix, since):
    """Read the kernel log and say whether the result is complete. Returns a dict with source (the
    command that worked, or None), lines, scope, complete, and a note when it is not complete.

    With a readable --since, kernel messages of every boot since then are read: journalctl -k
    implies -b, the current boot only, while matching _TRANSPORT=kernel covers any number of
    reboots. The window counts as complete only if the journal also holds a kernel message from
    before --since: the journal drops its oldest entries first, so that shows nothing in the window
    was dropped, and that this user can read the system journal at all."""
    base = prefix + ["journalctl", "--utc", "--no-pager", "-o", "short-iso-precise"]
    parsed = parse_since(since)
    if parsed:
        window = journal_since(since)
        cmd = base + ["_TRANSPORT=kernel", "--since", window]
        rc, out, err = run(cmd)
        if rc == 0 and not journal_denied(err):
            lines = journal_entries(out)
            rc2, out2, err2 = run(base + ["_TRANSPORT=kernel", "-n", "1", "--until", window])
            if rc2 == 0 and not journal_denied(err2) and journal_entries(out2):
                return {"source": " ".join(cmd), "lines": lines, "scope": f"all boots since {window}",
                        "complete": True}
            if lines:
                return {"source": " ".join(cmd), "lines": lines, "scope": f"all boots since {window}",
                        "complete": False,
                        "note": "the journal holds no kernel message from before --since (not kept, or "
                                "not readable by this user), so lines in the window may be missing"}
    else:
        cmd = base + ["-k"] + (["--since", since] if since else [])
        rc, out, err = run(cmd)
        # Every boot logs kernel messages, so an empty current boot means the journal is not readable.
        if rc == 0 and not journal_denied(err) and journal_entries(out):
            return {"source": " ".join(cmd), "lines": journal_entries(out), "scope": "current boot only",
                    "complete": True}
    cmd = prefix + ["dmesg", "-T"]
    rc, out, err = run(cmd)
    if rc == 0 and out.strip():
        return {"source": " ".join(cmd), "lines": out.splitlines(), "scope": "current boot only (ring buffer)",
                "complete": False,
                "note": "only the kernel ring buffer was readable: it holds the current boot only and drops "
                        "its oldest lines when full"}
    return {"source": None, "lines": [], "scope": None, "complete": False,
            "note": "kernel log unreadable (try --sudo)"}


def node_state(since, use_sudo):
    prefix = ['sudo', '-n'] if use_sudo else []
    state = {'host': socket.gethostname(), 'collected_utc': dt.datetime.now(UTC).isoformat()}
    try:
        state['boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        state['uptime_s'] = float(Path('/proc/uptime').read_text().split()[0])
    except OSError:
        pass
    boot = boot_time()
    state['boot_utc'] = boot.isoformat() if boot else None
    rebooted, note = reboot_check(boot, since)
    state['rebooted_after_since'] = rebooted
    state['reboot_check'] = note
    kernel = read_kernel(prefix, since)
    kernel['lines'] = [l for l in kernel['lines'] if KERNEL_INTEREST.search(l)]
    state['kernel'] = kernel

    rc, out, err = run(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,gpu_recovery_action', '--format=csv,noheader'])
    if rc != 0:
        rc, out, err2 = run(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'])
        state['gpu_recovery_action'] = 'unavailable (needs nvidia-smi v570 or later)' if rc == 0 else None
        err = err or err2
    state['gpus'] = [[c.strip() for c in row.split(',')] for row in out.splitlines() if row.strip()] if rc == 0 else None
    if rc != 0:
        state['gpu_error'] = (err or '').strip() or f'nvidia-smi exited {rc}'
    rc, out, err = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'])
    state['compute_apps'] = [l.strip() for l in out.splitlines() if l.strip()] if rc == 0 else None
    if rc != 0:
        state['compute_apps_error'] = (err or '').strip() or f'nvidia-smi exited {rc}'

    efa = {}
    for counter in sorted(Path('/sys/class/infiniband').glob('*/ports/*/hw_counters/*bytes*')):
        driver = counter.parents[3] / 'device' / 'driver'
        if driver.exists() and driver.resolve().name == 'efa':
            try:
                efa[f'{counter.parts[-5]}/{counter.name}'] = int(counter.read_text().strip())
            except (OSError, ValueError):
                pass
    state['efa_bytes'] = efa
    rc, out, _ = run(['df', '-P', '-l'])
    full = []
    for row in out.splitlines()[1:]:
        f = row.split()
        if len(f) >= 6 and f[4].endswith('%') and f[4][:-1].isdigit() and int(f[4][:-1]) >= 95:
            full.append({'mount': f[5], 'used_pct': int(f[4][:-1])})
    state['full_filesystems'] = full
    return state


# ---------- login side ----------

def slurm_job(job, out_dir, notes):
    info = {'job_id': job}
    rc, sacct, err = run(['sacct', '-j', job, '-P', '--format=JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList'])
    (out_dir / 'job/sacct.txt').write_text(sacct or err)
    if rc == 0 and sacct.strip():
        rows = [r.split('|') for r in sacct.strip().splitlines()]
        head, main = rows[0], (rows[1] if len(rows) > 1 else None)
        if main:
            info.update(dict(zip([h.lower() for h in head], main)))
    else:
        notes.append(f'sacct failed: {err.strip() or rc}')
    rc, sc, err = run(['scontrol', 'show', 'job', job])
    (out_dir / 'job/scontrol.txt').write_text(sc or err)
    logs = []
    if rc == 0:
        for key in ('StdOut', 'StdErr'):
            m = re.search(rf'\b{key}=(\S+)', sc)
            if m and m.group(1) not in logs:
                logs.append(m.group(1))
        m = re.search(r'\bNodeList=(\S+)', sc)
        if m and m.group(1) != '(null)':
            info['nodelist'] = m.group(1)
        # Clusters without Slurm accounting (AWS PCS by default) have no sacct record: take the
        # state and times from scontrol, so the job start still reaches the reboot check.
        state = re.search(r'\bJobState=(\S+)', sc)
        state = state.group(1) if state else ''
        fields = [('state', 'JobState'), ('exitcode', 'ExitCode')]
        if state != 'PENDING':  # a pending job's StartTime is a forecast
            fields.append(('start', 'StartTime'))
        if state not in ('PENDING', 'RUNNING', 'SUSPENDED', 'CONFIGURING', 'COMPLETING'):
            fields.append(('end', 'EndTime'))  # a running job's EndTime is its time limit
        for key, field in fields:
            m = re.search(rf'\b{field}=(\S+)', sc)
            if m and not info.get(key) and m.group(1) not in ('Unknown', 'None', '(null)'):
                info[key] = m.group(1)
    else:
        notes.append('scontrol show job failed (the job may have left slurmctld memory); pass its logs with --logs')
    nodelist = info.get('nodelist')
    hosts = []
    if nodelist and nodelist not in ('None', 'None assigned'):
        rc, out, _ = run(['scontrol', 'show', 'hostnames', nodelist])
        hosts = out.split() if rc == 0 else []
    return info, logs, hosts


def analyse(files, year):
    """Keep the earliest MAX_MATCHES_PER_CATEGORY timed findings of each category and the first untimed
    one of each file; count every match and collect ranks from every line, so neither depends on
    what was kept."""
    info = {k: {} for k in INFO_RES}
    per_cat, kept, untimed, other = {}, {}, {}, []
    ranks = {'timeout': set(), 'seen': set(), 'present': set()}
    seq = 0
    for f in files:
        try:
            handle = open(f, errors='replace')
        except OSError as e:
            other.append({'category': 'unreadable', 'file': str(f), 'line': 0, 'text': str(e)})
            continue
        file_rank = RANK_FILE_RE.search(Path(f).name)
        if file_rank:
            ranks['present'].add(int(file_rank.group(1)))
        with handle:
            last_time = None
            for n, line in enumerate(handle, 1):
                line = line.rstrip('\n')
                line_rank = rank_of(line)
                if line_rank is not None:
                    ranks['present'].add(line_rank)
                line_time = parse_time(line, year)
                if line_time:
                    last_time = line_time
                for key, rx in INFO_RES.items():
                    m = rx.search(line)
                    if m:
                        value = next((g for g in m.groups() if g), 'present') if m.groups() else 'present'
                        info[key][value] = info[key].get(value, 0) + 1
                for name, rx in ERROR_RES:
                    if rx.search(line):
                        if name == 'numeric' and re.search(r'\b0 mismatches\b', line):
                            break
                        per_cat[name] = per_cat.get(name, 0) + 1
                        rank = rank_of(line)
                        if rank is not None:
                            ranks['seen'].add(rank)
                            if name == 'nccl_timeout':
                                ranks['timeout'].add(rank)
                        # An untimed line takes the time of the last timed line above it in the
                        # same file, marked approximate.
                        t = line_time or last_time
                        finding = {'category': name, 'time': t.isoformat() if t else None,
                                   'time_approx': bool(t) and not line_time, 'rank': rank,
                                   'file': str(f), 'line': n, 'text': line.strip()[:400]}
                        if t is None:
                            untimed.setdefault((str(f), name), finding)
                        else:
                            seq += 1
                            heap = kept.setdefault(name, [])
                            # A max-heap on time keeps the earliest matches of the category.
                            item = (-t.timestamp(), -seq, finding)
                            if len(heap) < MAX_MATCHES_PER_CATEGORY:
                                heapq.heappush(heap, item)
                            elif item > heap[0]:
                                heapq.heapreplace(heap, item)
                        break
    # Equal times (a traceback's untimed lines share the last time above them) keep the order read.
    findings = [i[2] for i in sorted((i for heap in kept.values() for i in heap), key=lambda i: (-i[0], -i[1]))]
    findings += list(untimed.values()) + other
    return findings, info, per_cat, {k: sorted(v) for k, v in ranks.items()}


def collect_nodes(hosts, via, job, since, use_sudo, out_dir, notes):
    states = {}
    script = Path(__file__).resolve()
    for host in hosts:
        args = ['python3', '-', '--node-mode'] + (['--since', since] if since else []) + (['--sudo'] if use_sudo else [])
        if via == 'ssh':
            cmd = ['ssh', '-o', 'BatchMode=yes', host, shlex.join(args)]  # ssh joins arguments into one string
        else:
            cmd = ['srun', '--overlap', f'--jobid={job}', '-w', host, '-N1', '-n1'] + args
        with open(script) as stdin:
            rc, out, err = run(cmd, timeout=180, stdin=stdin)
        try:
            state = json.loads(out)
        except json.JSONDecodeError:
            notes.append(f'node {host}: not collected via {via} (rc={rc}): {err.strip()[:200]}')
            continue
        (out_dir / 'nodes' / f'{host}.json').write_text(json.dumps(state, indent=2) + '\n')
        states[host] = state
    return states


def node_summary(host, s):
    lines = [f'### {host}', '']
    boot = s.get('boot_utc') or 'unknown'
    if s.get('rebooted_after_since'):
        lines.append(f'- **Rebooted after the job started** (booted {boot}): the current boot cannot show the fault')
    elif s.get('reboot_check'):
        lines.append(f'- Reboot check {s["reboot_check"]}')
    k = s.get('kernel', {})
    if k.get('source'):
        xids = [l for l in k['lines'] if 'Xid' in l]
        lines.append(f'- Kernel log ({k.get("scope", "?")}; {k["source"]}): '
                     f'{len(k["lines"])} line(s) of interest, {len(xids)} Xid')
        for l in xids[:5]:
            lines.append(f'  - {code(l.strip()[:300])}')
        # Error lines first, so boot noise (nvme, EXT4 mounts, AER) does not hide an OOM kill.
        others = [l for l in k['lines'] if 'Xid' not in l]
        others = [l for l in others if ERRORISH.search(l)] + [l for l in others if not ERRORISH.search(l)]
        for l in others[:5]:
            lines.append(f'  - {code(l.strip()[:300])}')
    if not k.get('complete'):
        lines.append(f'- Kernel log incomplete: {k.get("note", "not collected")}. Xid history is undecided, not clean.')
    elif s.get('rebooted_after_since'):
        lines.append('  - The journal reaches back past the job start, so lines from before the reboot are included.')
    if s.get('gpus') is None:
        lines.append(f'- GPUs: query FAILED ({s.get("gpu_error")}); treat as "Not yet", not "None"')
    else:
        actions = {}
        for g in s['gpus']:
            a = g[3] if len(g) > 3 else 'unavailable'
            actions[a] = actions.get(a, 0) + 1
        lines.append(f'- GPUs visible: {len(s["gpus"])}; recovery actions: {actions}')
    if s.get('compute_apps') is None:
        lines.append(f'- Compute-process query FAILED ({s.get("compute_apps_error", "?")}): whether processes '
                     'still hold the GPUs is undecided')
    elif s['compute_apps']:
        lines.append(f'- Processes still on GPUs: {len(s["compute_apps"])}')
    else:
        lines.append('- Processes still on GPUs: none')
    efa_devices = sorted({k.split('/')[0] for k in s.get('efa_bytes', {})})
    lines.append(f'- EFA devices with byte counters: {len(efa_devices)} {efa_devices}')
    for fs in s.get('full_filesystems', []):
        lines.append(f'- File system {fs["mount"]} is {fs["used_pct"]}% full')
    lines.append(f'- Boot ID {s.get("boot_id", "?")}, booted {boot}')
    return lines + ['']


def write_summary(out_dir, job_info, info, findings, per_cat, ranks, names, nodes, notes, missing_nodes):
    s = ['# Evidence summary', '']
    if job_info:
        s += [f'Job {job_info.get("job_id")}: state {job_info.get("state", "?")}, exit {job_info.get("exitcode", "?")}, '
              f'start {job_info.get("start", "?")}, end {job_info.get("end", "?")}, nodes {job_info.get("nodelist", "?")}.', '']
    s += ['## Transport and setup', '']
    s.append(f'- `Using network`: {info["using_network"] or "not found (was NCCL_DEBUG=INFO set?)"}')
    s.append(f'- Plugin: {info["plugin"] or "no NET/OFI line"}')
    s.append(f'- NCCL version: {info["nccl_version"] or "not logged"}')
    worlds = sorted(info['world_size'], key=int)
    world = worlds[0] if len(worlds) == 1 else None
    s.append(f'- `Init COMPLETE` lines: {sum(info["init_complete"].values())}'
             + (f' (world size {world})' if world else ''))
    if len(worlds) > 1:
        s.append(f'- Several world sizes in the logs ({", ".join(worlds)}): several jobs or process groups; '
                 'silent ranks are undecided.')
    if any(n.lower().startswith('socket') for n in info['using_network']):
        s.append('- **NCCL is using TCP sockets between nodes**: check the plugin and NCCL_NET.')
    s += ['', '## Earliest errors across all logs', '']
    timed = sorted((f for f in findings if f.get('time')), key=lambda f: f['time'])
    if timed:
        s += ['A time marked `~` is the time of the last timed line above it in the same file.', '',
              '| Time (UTC) | Category | Rank | Where | Line |', '|---|---|---|---|---|']
        # One row per distinct line, with a count, so a retry loop does not fill the table.
        # Count every repeat first (lines that differ only in their time stamp are the same line),
        # then show the first 15 distinct lines.
        def same_line(f):
            return f['category'], TIME_IN_LINE.sub('', f['text'])
        repeats = collections.Counter(same_line(f) for f in timed)
        rows, seen = [], set()
        for f in timed:
            if same_line(f) in seen:
                continue
            seen.add(same_line(f))
            rows.append(f)
            if len(rows) == 15:
                break
        for f in rows:
            text = f['text'].replace('|', '\\|')[:200]
            more = repeats[same_line(f)]
            s.append(f'| {"~" if f.get("time_approx") else ""}{f["time"]} | {f["category"]} | {f["rank"] if f["rank"] is not None else ""} | '
                     f'{names.get(f["file"], f["file"])}:{f["line"]}{f" (and {more - 1} more)" if more > 1 else ""} | {code(text)} |')
    else:
        s.append('No error line carries a time stamp, so the order across files is undecided.')
    untimed = [f for f in findings if not f.get('time') and f['category'] != 'unreadable']
    if untimed:
        s += ['', 'First untimed error in each file (order across files undecided):', '']
        seen = set()
        for f in untimed:
            if f['file'] in seen:
                continue
            seen.add(f['file'])
            s.append(f'- {names.get(f["file"], f["file"])}:{f["line"]} [{f["category"]}] {code(f["text"][:200])}')
    s += ['', '## Counts by category', '']
    s += [f'- {name}: {count}' for name, count in sorted(per_cat.items(), key=lambda kv: -kv[1])] or ['- none']
    timeout_ranks, seen_ranks = ranks['timeout'], ranks['seen']
    problems = {name for name in per_cat if name != 'exit'}
    readable = len(names) - sum(1 for f in findings if f['category'] == 'unreadable')
    state = job_info.get('state', '')
    ended_badly = per_cat.get('exit') or state.startswith(('FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL',
                                                           'OUT_OF_MEMORY', 'PREEMPTED', 'DEADLINE'))
    # Only for a job that ended badly, with logs that were read: a clean or running job is not a hang.
    if not problems and readable > 0 and ended_badly:
        s += ['', '## Pattern', '',
              '- No error and no collective timeout before the job ended' + (' (killed or cancelled)' if per_cat.get('exit') else '')
              + ': the "progress stops and nothing prints" pattern. Read the stack of every rank and DataLoader '
              'worker (gpu-collective-timeout), and the last progress line of each log.']
    if timeout_ranks:
        s += ['', '## Collective timeouts', '',
              f'- Ranks that printed a timeout: {timeout_ranks}']
        if world:
            silent = sorted(set(range(int(world))) - set(timeout_ranks))
            # A rank whose log was not read is not evidence of a rank that stayed silent.
            read = set(ranks['present'])
            quiet = [r for r in silent if r in read]
            unread = [r for r in silent if r not in read]
            if quiet:
                s.append(f'- Ranks that printed none: {quiet}. Read their last lines and stacks first.')
            if unread:
                s.append(f'- No log was read for ranks {compact(unread)}: whether they printed a timeout is '
                         'undecided. Collect their logs.')
            if not silent:
                s.append(f'- Every rank of world size {world} printed a timeout: read the collective each '
                         'waited in, then each node\'s kernel log.')
        else:
            s.append(f'- Ranks seen in error lines: {seen_ranks}. World size unknown, so silent ranks are undecided.')
    s += ['', '## Nodes', '']
    if nodes:
        for host, state in nodes.items():
            s += node_summary(host, state)
    else:
        s.append('Node state was not collected. Rerun with --nodes-via ssh or srun if allowed.')
        s.append('')
    if missing_nodes or notes:
        s += ['## Not collected or undecided', '']
        s += [f'- {n}' for n in notes]
        s += [f'- node {h}: no state collected' for h in missing_nodes]
    (out_dir / 'summary.md').write_text('\n'.join(s).rstrip() + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--job', help='Slurm job ID')
    p.add_argument('--logs', nargs='*', default=[], help='log files or glob patterns, e.g. one per rank')
    p.add_argument('--kernel-log', nargs='*', default=[], help='saved kernel logs to analyse with the job logs')
    p.add_argument('--out', type=Path)
    p.add_argument('--nodes-via', choices=['none', 'ssh', 'srun'], default='none')
    p.add_argument('--since', help='kernel log start time on nodes, e.g. "2026-11-05 13:00" (default: job start)')
    p.add_argument('--sudo', action='store_true', help='read the kernel log through sudo -n')
    p.add_argument('--year', type=int, help='year for glog times, which carry none (default: job start or now)')
    p.add_argument('--max-copy-mb', type=float, default=200)
    p.add_argument('--node-mode', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.node_mode:
        print(json.dumps(node_state(args.since, args.sudo)))
        return 0
    if not args.job and not args.logs and not args.kernel_log:
        p.error('give --job, --logs or --kernel-log')

    stamp = args.job or dt.datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    out_dir = args.out or Path(f'evidence-{stamp}')
    for sub in ('job', 'logs', 'nodes'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    notes, job_info, hosts = [], {}, []
    files = []
    if args.job:
        job_info, slurm_logs, hosts = slurm_job(args.job, out_dir, notes)
        files += [l for l in slurm_logs if Path(l).is_file()]
        notes += [f'job log {l} not readable here' for l in slurm_logs if not Path(l).is_file()]
    for pattern in args.logs + args.kernel_log:
        matched = sorted(glob.glob(pattern)) or ([pattern] if Path(pattern).exists() else [])
        if not matched:
            notes.append(f'no file matches {pattern}')
        for m in matched:
            if Path(m).is_file():
                files.append(m)
            else:
                notes.append(f'{m} is not a regular file; skipped')
    files = list(dict.fromkeys(files))

    year = args.year
    if not year and re.match(r'\d{4}', job_info.get('start', '')):
        year = int(job_info['start'][:4])
    year = year or dt.datetime.now(UTC).year

    # Name each log by its path relative to the logs' common folder, so that per-rank logs with the
    # same file name (<host>/stdout.log) neither overwrite each other nor look alike in the summary.
    absolute = [os.path.abspath(f) for f in files]
    common = os.path.commonpath([os.path.dirname(a) for a in absolute]) if absolute else ''
    names = {f: os.path.relpath(a, common) for f, a in zip(files, absolute)}
    for f in files:
        try:
            size_mb = os.path.getsize(f) / 2**20
            if size_mb <= args.max_copy_mb:
                target = out_dir / 'logs' / names[f]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
            else:
                notes.append(f'{f} is {size_mb:.0f} MB; analysed in place, not copied')
        except OSError as e:
            notes.append(f'{f} not copied: {e}')
    findings, info, per_cat, ranks = analyse(files, year)

    nodes, missing = {}, []
    if args.nodes_via != 'none':
        if not hosts:
            notes.append('no node list known, so node state was not collected')
        else:
            since = args.since
            start = job_info.get('start', '')
            if not since and re.match(r'\d{4}-\d{2}-\d{2}T', start):
                since = start.replace('T', ' ')
            nodes = collect_nodes(hosts, args.nodes_via, args.job, since, args.sudo, out_dir, notes)
            missing = [h for h in hosts if h not in nodes]
    elif hosts:
        notes.append(f'node state not collected for {hosts}; rerun with --nodes-via ssh or srun if allowed')

    (out_dir / 'findings.json').write_text(json.dumps(
        {'job': job_info, 'files': files, 'info': info, 'counts': per_cat, 'ranks': ranks,
         'findings_bound': f'earliest {MAX_MATCHES_PER_CATEGORY} per category by time, plus the first '
                           'untimed line of each file and category', 'findings': findings,
         'notes': notes}, indent=2) + '\n')
    write_summary(out_dir, job_info, info, findings, per_cat, ranks, names, nodes, notes, missing)
    print(f'wrote {out_dir}/summary.md ({len(findings)} finding(s) from {len(files)} file(s))')
    return 0


if __name__ == '__main__':
    sys.exit(main())
