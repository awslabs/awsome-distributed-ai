#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Save GPU fault evidence on this node before any restart. Read-only.

Usage:
  collect_gpu_evidence.py [--out DIR] [--sudo] [--since "2026-11-05 13:00"]

Saves into DIR:
  kernel-xid.log      NVRM: Xid lines from the kernel log (journalctl -k --utc, else dmesg -T)
  gpus.csv            index, uuid, pci.bus_id, gpu_recovery_action
  compute-apps.csv    processes still using each GPU
  nvidia-smi-q.txt    full `nvidia-smi -q`
  summary.txt         each Xid line mapped to the GPU at its PCI address

--sudo runs the kernel-log readers through `sudo -n` (no password prompt).
The script never resets, drains or reboots anything.
"""
import argparse
import re
import socket
import subprocess
import sys
from pathlib import Path

XID_RE = re.compile(r"NVRM: Xid \(PCI:([0-9A-Fa-f]+):([0-9A-Fa-f]+):([0-9A-Fa-f]+)[^)]*\): (\d+)")
BUS_RE = re.compile(r"([0-9A-Fa-f]+):([0-9A-Fa-f]+):([0-9A-Fa-f]+)\.[0-9A-Fa-f]+")


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", str(e)


def kernel_log(use_sudo, since):
    prefix = ["sudo", "-n"] if use_sudo else []
    journal = prefix + ["journalctl", "-k", "--utc", "--no-pager", "-o", "short-iso-precise"]
    if since:
        journal += ["--since", since]
    for cmd in (journal, prefix + ["dmesg", "-T"]):
        rc, out, err = run(cmd)
        if rc == 0 and out.strip():
            return " ".join(cmd), out
    return None, ""


def pci_key(domain, bus, device):
    return int(domain, 16), int(bus, 16), int(device, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(f"gpu-evidence-{socket.gethostname()}"))
    parser.add_argument("--sudo", action="store_true")
    parser.add_argument("--since", help="journalctl --since value, e.g. '2026-11-05 13:00'")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = [f"host: {socket.gethostname()}"]

    source, klog = kernel_log(args.sudo, args.since)
    xid_lines = [line for line in klog.splitlines() if "NVRM: Xid" in line]
    (args.out / "kernel-xid.log").write_text("\n".join(xid_lines) + ("\n" if xid_lines else ""))
    if source is None:
        summary.append("kernel log: UNREADABLE (try --sudo); Xid history is undecided, not clean")
    else:
        summary.append(f"kernel log: {source}; {len(xid_lines)} Xid line(s)")

    rc, gpus, err = run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,gpu_recovery_action",
                         "--format=csv"])
    (args.out / "gpus.csv").write_text(gpus or err)
    gpu_by_pci = {}
    if rc != 0:
        summary.append(f"nvidia-smi query FAILED (rc={rc}): {err.strip()} -> treat as 'Not yet', not 'None'")
    else:
        for row in gpus.splitlines()[1:]:
            cols = [c.strip() for c in row.split(",")]
            if len(cols) == 4 and (m := BUS_RE.search(cols[2])):
                gpu_by_pci[pci_key(*m.groups())] = cols
        summary.append(f"GPUs visible: {len(gpu_by_pci)}")
        for cols in gpu_by_pci.values():
            summary.append(f"  gpu {cols[0]} {cols[1]} {cols[2]} recovery_action={cols[3]}")

    _, apps, err = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv"])
    (args.out / "compute-apps.csv").write_text(apps or err)
    _, q, err = run(["nvidia-smi", "-q"])
    (args.out / "nvidia-smi-q.txt").write_text(q or err)

    summary.append("Xid lines mapped to GPUs:")
    for line in xid_lines:
        m = XID_RE.search(line)
        if not m:
            summary.append(f"  (unparsed) {line}")
            continue
        gpu = gpu_by_pci.get(pci_key(*m.groups()[:3]))
        where = f"gpu {gpu[0]} {gpu[1]}" if gpu else "NO VISIBLE GPU at this PCI address"
        summary.append(f"  Xid {m.group(4)} -> {where}: {line.strip()}")

    text = "\n".join(summary) + "\n"
    (args.out / "summary.txt").write_text(text)
    print(text, end="")
    print(f"saved to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
