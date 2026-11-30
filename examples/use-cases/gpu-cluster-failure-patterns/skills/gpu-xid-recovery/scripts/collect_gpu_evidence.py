#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Save GPU fault evidence on this node before any restart. Read-only.

Usage:
  collect_gpu_evidence.py [--out DIR] [--sudo] [--since "2026-11-05 13:00"]

Saves into DIR:
  kernel-xid.log      NVRM: Xid lines from the kernel log: with --since, of every boot since then
                      (journalctl _TRANSPORT=kernel); without it, of the current boot (-k or dmesg -T)
  gpus.csv            index, uuid, pci.bus_id, gpu_recovery_action
  compute-apps.csv    processes still using each GPU
  nvidia-smi-q.txt    full `nvidia-smi -q`
  summary.txt         each Xid line mapped to the GPU at its PCI address

--sudo runs the kernel-log readers through `sudo -n` (no password prompt). Give --since the
job's start time; without a zone it is read in this node's local time, as Slurm prints it. journalctl -k and dmesg read only the current boot, so with
--since the script reads kernel messages of every boot since then, and when the node booted
after --since but the journal holds nothing from before that boot, reports Xid history as
undecided.
The script never resets, drains or reboots anything.
"""
import argparse
import datetime as dt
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


def journal_entries(out):
    """Lines of journalctl output, without its "-- No entries --" style markers."""
    return [l for l in out.splitlines() if l.strip() and not l.startswith("-- ")]


def journal_denied(err):
    # Without permission journalctl prints no entries and exits 0; only this hint tells it apart.
    return "insufficient permissions" in err or "No journal files" in err


def read_kernel(prefix, since):
    """Kernel lines since --since across all boots in the journal, or of the current boot without
    --since. Returns (source, lines, all_boots); source is None if no reader worked."""
    base = prefix + ["journalctl", "--utc", "--no-pager", "-o", "short-iso-precise"]
    readers = []
    if parse_since(since):
        # journalctl -k implies -b (current boot only); matching the transport covers every boot
        # since the job start, however many reboots came after it.
        readers.append((base + ["_TRANSPORT=kernel", "--since", journal_since(since)], True))
    else:
        readers.append((base + ["-k"] + (["--since", since] if since else []), False))
    readers.append((prefix + ["dmesg", "-T"], False))  # the running kernel's buffer only
    for cmd, all_boots in readers:
        rc, out, err = run(cmd)
        if rc == 0 and not journal_denied(err) and (cmd[len(prefix)] == "journalctl" or out.strip()):
            return " ".join(cmd), journal_entries(out), all_boots
    return None, [], False


def journal_covers(prefix, since, boot):
    """True if the journal holds any entry between --since and the boot, so a reboot in that window
    did not take the earlier kernel lines with it."""
    cmd = prefix + ["journalctl", "--utc", "--no-pager", "-o", "short-iso-precise", "-n", "1",
                    "--since", journal_since(since), "--until", f"{boot:%Y-%m-%d %H:%M:%S} UTC"]
    rc, out, err = run(cmd)
    return rc == 0 and not journal_denied(err) and bool(journal_entries(out))


def boot_time():
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime "):
                return dt.datetime.fromtimestamp(int(line.split()[1]), dt.timezone.utc)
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
        return value.replace(tzinfo=dt.timezone.utc) if value.tzinfo is None else None
    return (value if value.tzinfo else value.astimezone()).astimezone(dt.timezone.utc)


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

    boot = boot_time()
    rebooted, check_note = reboot_check(boot, args.since)
    prefix = ["sudo", "-n"] if args.sudo else []
    source, lines, all_boots = read_kernel(prefix, args.since)
    xid_lines = [line for line in lines if "NVRM: Xid" in line]
    if source is None:
        summary.append("kernel log: UNREADABLE (try --sudo); Xid history is undecided, not clean")
    else:
        scope = f"all boots since {journal_since(args.since)}" if all_boots else "current boot only"
        summary.append(f"kernel log ({scope}): {source}; {len(xid_lines)} Xid line(s)")
    if check_note:
        summary.append(f"reboot check: {check_note}")
    if rebooted:
        if source and all_boots and journal_covers(prefix, args.since, boot):
            summary.append(f"REBOOTED after --since ({journal_since(args.since)}); the journal covers the time "
                           "before the reboot, so its Xid lines are included above")
        else:
            summary.append(f"REBOOTED after --since ({journal_since(args.since)}), and the journal holds nothing "
                           "from before the reboot: Xid history before it is undecided, not clean")
    (args.out / "kernel-xid.log").write_text("\n".join(xid_lines) + ("\n" if xid_lines else ""))

    rc, gpus, err = run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,gpu_recovery_action",
                         "--format=csv"])
    if rc != 0:
        # Drivers older than nvidia-smi v570 reject the gpu_recovery_action field; keep the inventory.
        rc, gpus, err2 = run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv"])
        if rc == 0:
            summary.append("gpu_recovery_action: unavailable (needs nvidia-smi v570 or later); "
                           "treat as 'Not yet', not 'None'")
        err = err or err2
    (args.out / "gpus.csv").write_text(gpus or err)
    gpu_by_pci = {}
    if rc != 0:
        summary.append(f"nvidia-smi query FAILED (rc={rc}): {err.strip()} -> treat as 'Not yet', not 'None'")
    else:
        for row in gpus.splitlines()[1:]:
            cols = [c.strip() for c in row.split(",")]
            if len(cols) >= 3 and (m := BUS_RE.search(cols[2])):
                gpu_by_pci[pci_key(*m.groups())] = cols + ["unavailable"] * (4 - len(cols))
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
        if gpu:
            where = f"gpu {gpu[0]} {gpu[1]}"
        else:
            # rc is the exit status of the inventory query: a failed query proves no GPU missing.
            where = "GPU inventory failed; mapping undecided" if rc != 0 else "NO VISIBLE GPU at this PCI address"
        summary.append(f"  Xid {m.group(4)} -> {where}: {line.strip()}")

    text = "\n".join(summary) + "\n"
    (args.out / "summary.txt").write_text(text)
    print(text, end="")
    print(f"saved to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
