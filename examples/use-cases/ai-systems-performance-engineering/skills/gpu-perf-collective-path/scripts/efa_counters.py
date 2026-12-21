#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Read-only snapshot and diff of EFA hardware byte counters on this node.

Usage:
  efa_counters.py snapshot [--root /sys/class/infiniband] > before.json
  efa_counters.py diff before.json after.json

`snapshot` waits for the counter cache (hw_counters/lifespan) to expire, then reads every counter whose name contains "bytes" under
<root>/<device>/ports/<port>/hw_counters/ for devices bound to the efa driver,
and prints JSON. `diff` prints the per-device, per-counter increase between two
snapshots of the same node. Missing counters are not zero traffic: `diff`
refuses snapshots whose counter sets differ or whose counters went backwards.
Nothing is written to the system.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path


def settle(root: Path) -> float:
    """Wait for each EFA device's counter cache to expire: hw_counters/lifespan (ms) plus a margin.

    The kernel serves cached counter values for lifespan milliseconds; a reading taken sooner can
    miss traffic that just happened. Returns the seconds waited.
    """
    lifespans = []
    for f in root.glob("*/ports/*/hw_counters/lifespan"):
        try:
            lifespans.append(int(f.read_text().strip()))
        except (OSError, ValueError):
            pass
    wait = (max(lifespans) if lifespans else 10) / 1000 + 0.02
    time.sleep(wait)
    return wait


def snapshot(root: Path) -> dict:
    counters = {}
    for counter in sorted(root.glob("*/ports/*/hw_counters/*")):
        if "bytes" not in counter.name or not counter.is_file():
            continue
        driver = counter.parents[3] / "device" / "driver"
        if not driver.exists() or driver.resolve().name != "efa":
            continue
        device = counter.parts[-5]
        port = counter.parts[-3]
        try:
            value = int(counter.read_text().strip())
        except (OSError, ValueError):
            continue
        counters.setdefault(f"{device}/port{port}", {})[counter.name] = value
    return {"host": socket.gethostname(), "time_unix": time.time(), "counters": counters}


def diff(before: dict, after: dict) -> int:
    if not before["counters"] or not after["counters"]:
        print("error: a snapshot holds no EFA byte counters; is EFA present on this node?", file=sys.stderr)
        return 1
    if before.get("host") != after.get("host"):
        print(f"warning: snapshots come from different hosts: "
              f"{before.get('host')} vs {after.get('host')}", file=sys.stderr)
    if set(before["counters"]) != set(after["counters"]) or any(
            set(before["counters"][d]) != set(after["counters"][d]) for d in before["counters"]):
        print("error: counter set changed between snapshots; repeat the measurement", file=sys.stderr)
        return 1
    for dev, values in after["counters"].items():
        if any(v < before["counters"][dev][n] for n, v in values.items()):
            print(f"error: counter reset or wrap on {dev}; repeat the measurement", file=sys.stderr)
            return 1
    elapsed = after["time_unix"] - before["time_unix"]
    print(f"host={after.get('host')} elapsed_s={elapsed:.1f}")
    print(f"{'device':<24} {'counter':<24} {'delta_bytes':>18} {'GB/s':>8}")
    for dev in sorted(set(before["counters"]) | set(after["counters"])):
        b = before["counters"].get(dev, {})
        a = after["counters"].get(dev, {})
        for name in sorted(set(a) | set(b)):
            delta = a[name] - b[name]
            rate = delta / elapsed / 1e9 if elapsed > 0 else 0.0
            print(f"{dev:<24} {name:<24} {delta:>18} {rate:>8.2f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--root", default="/sys/class/infiniband", type=Path)
    snap.add_argument("--no-settle", action="store_true",
                      help="read at once instead of waiting out hw_counters/lifespan first")
    d = sub.add_parser("diff")
    d.add_argument("before", type=Path)
    d.add_argument("after", type=Path)
    args = parser.parse_args()

    if args.cmd == "snapshot":
        if not args.no_settle:
            settle(args.root)
        data = snapshot(args.root)
        if not data["counters"]:
            print(f"no byte counters found under {args.root}; is EFA present and the driver loaded?",
                  file=sys.stderr)
            json.dump(data, sys.stdout, indent=2)
            return 1
        json.dump(data, sys.stdout, indent=2)
        print()
        return 0
    return diff(json.loads(args.before.read_text()), json.loads(args.after.read_text()))


if __name__ == "__main__":
    sys.exit(main())
