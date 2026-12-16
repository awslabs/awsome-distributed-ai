#!/usr/bin/env python3
"""Check one in-cluster harness run end to end; run every check and exit non-zero if any failed.

Reads the harness Job's /results (../4.measure.sh runs it in the harness pod) and checks:
  harness     harness.json records the traffic and ramp steps (and verify-transport with --transport),
              and every step exited 0
  completed   there is one <rate>-measured.json for every rate the recorded ramp step was given, and in
              each one every planned call was sent and completed (none failed)
  jsonl       <rate>-measured.jsonl has one line per call record, in the same order and with the same ok,
              every rid is unique across the run, and every completed call has every field filled with
              ordered wall-clock marks
  join        with --engine-log, every completed call's join key appears in each given log as a whole name:
              the request id the engine reported (engine_request_id) when there is one, else the rid.
              No key may be a whole name inside another key, or one log line would count for both.
              A proxy that replaces the client's request id (llm-d's Envoy and routing sidecar) leaves
              only the engine's own name in its log
  transport   with --transport, verify-transport.json is VALIDATED with a positive EFA RDMA byte delta
  collected   with --collected, collect.py wrote summary.csv with exactly one row for each measured file
              (matched by file name) and a non-empty qualified-rates.json
Each check prints one JSON line; the last line is {"result": "PASS"} or {"result": "FAIL"}.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from benchmark import DEFAULT_RATES, JSONL_FIELDS

# A later turn is scheduled when its predecessor ends, so its actual send can trail the schedule by the
# client's own event-loop delay; ramp.py's --max-client-lag-ms bounds that separately.
SCHEDULE_TOLERANCE_S = 0.5
# Filled only when the engine reports them; --require-field makes them mandatory for one engine.
OPTIONAL_FIELDS = ("error", "engine_request_id", "cached_tokens")


def check_harness(results, transport=False):
    record = json.loads((results / "harness.json").read_text())
    names = [s["name"] for s in record["steps"]]
    failed = [s["name"] for s in record["steps"] if s["returncode"] != 0]
    required = ("verify-transport", "traffic", "ramp") if transport else ("traffic", "ramp")
    missing = [n for n in required if n not in names]
    return {"pass": record["ok"] and not failed and not missing, "steps": names, "failed_steps": failed,
            "missing_steps": missing}


def expected_rates(results):
    """The rate file names (<rate:g>) the recorded ramp step was asked to write."""
    record = json.loads((results / "harness.json").read_text())
    argv = next(s["argv"] for s in record["steps"] if s["name"] == "ramp")
    # Read --rates the way ramp.py does (same option, same default), ignoring its other options.
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--rates", type=float, nargs="+", default=list(DEFAULT_RATES))
    return {f"{r:g}" for r in p.parse_known_args(argv[2:])[0].rates}


def measured_files(results):
    files = sorted(results.glob("*-measured.json"))
    if not files:
        raise FileNotFoundError(f"no *-measured.json in {results}")
    missing = sorted(expected_rates(results) - {f.name[:-len("-measured.json")] for f in files})
    if missing:
        raise FileNotFoundError(f"no measured file for rate {', '.join(missing)} that the ramp step was given")
    return files


def check_completed(files):
    rates = {}
    for f in files:
        s = json.loads(f.read_text())["summary"]
        rates[f.name] = {k: s[k] for k in ("planned_calls", "sent_calls", "completed_calls", "failed_or_skipped_calls")}
    bad = [n for n, s in rates.items() if not (s["planned_calls"] == s["sent_calls"] == s["completed_calls"] > 0)]
    return {"pass": not bad, "files": rates, "not_all_completed": bad}


def jsonl_problems(f, required=()):
    """What is wrong with the JSONL next to one measured JSON file, as a list of strings."""
    requests = json.loads(f.read_text())["requests"]
    path = f.with_suffix(".jsonl")
    if not path.is_file():
        return [f"{path.name} is missing"], []
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    problems = []
    if len(lines) != len(requests):
        problems.append(f"{path.name}: {len(lines)} lines for {len(requests)} call records")
    rids = [x.get("rid") for x in lines]
    if not all(rids) or len(set(rids)) != len(rids):
        problems.append(f"{path.name}: rids are not all present and unique")
    if [x.get("rid") for x in requests] != rids[:len(requests)]:
        problems.append(f"{path.name}: rids differ from {f.name}'s call records")
    elif [bool(x.get("ok")) for x in requests] != [bool(x.get("ok")) for x in lines[:len(requests)]]:
        problems.append(f"{path.name}: ok differs from {f.name}'s call records")
    for x in lines:
        if not x.get("ok"):
            continue
        empty = [k for k in JSONL_FIELDS if (k not in OPTIONAL_FIELDS or k in required) and x.get(k) is None]
        if empty:
            problems.append(f"{path.name}: {x['rid']} completed with {', '.join(empty)} empty")
        elif not (x["scheduled_send_unix_s"] <= x["actual_send_unix_s"] + SCHEDULE_TOLERANCE_S
                  and x["actual_send_unix_s"] <= x["first_token_unix_s"] <= x["end_unix_s"]):
            problems.append(f"{path.name}: {x['rid']} has wall-clock marks out of order")
    return problems, rids


def check_jsonl(files, required=()):
    problems, rids = [], []
    for f in files:
        p, r = jsonl_problems(f, required)
        problems += p
        rids += r
    if len(set(rids)) != len(rids):
        problems.append("a rid appears in more than one measured file")
    return {"pass": not problems, "lines": len(rids), "problems": problems[:20]}


def completed_join_keys(files):
    return [x.get("engine_request_id") or x["rid"] for f in files for x in json.loads(f.read_text())["requests"] if x.get("ok")]


# Characters that continue a request id: run-t1 is not found inside run-t10. A hyphen or an
# underscore ends a name, because vLLM logs its own id wrapped as cmpl-<id>-0.
NAME = r"[0-9A-Za-z]"


def logged(key, text):
    """Whether key appears in text as a whole name (see NAME)."""
    return re.search(r"(?<!" + NAME + ")" + re.escape(key) + r"(?!" + NAME + ")", text) is not None


def nested_keys(keys):
    """The keys that are also a whole name inside another key (run-t1 inside run-t1-x).

    A log line that names the longer key would also count as finding the shorter one, so the join
    cannot tell them apart and check_join fails instead of passing on such a run.
    """
    def name_char(ch):
        return re.fullmatch(NAME, ch) is not None

    keyset, nested = set(keys), set()
    for key in keyset:
        starts = [i for i in range(len(key)) if i == 0 or not name_char(key[i - 1])]
        ends = [i for i in range(1, len(key) + 1) if i == len(key) or not name_char(key[i])]
        nested |= {key[s:e] for s in starts for e in ends if e > s and (s, e) != (0, len(key))} & keyset
    return nested


def _trie_pattern(keys):
    """One regex alternation for many literal keys, shared prefixes merged."""
    trie = {}
    for key in keys:
        node = trie
        for ch in key:
            node = node.setdefault(ch, {})
        node[""] = {}

    def emit(node):
        ends = "" in node
        branches = [re.escape(ch) + emit(child) for ch, child in sorted(node.items()) if ch]
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 and not ends else "(?:" + "|".join(branches) + ")"
        return body + "?" if ends else body

    return emit(trie)


def logged_any(keys, text):
    """The keys found by one pass over text, each as a whole name (see logged).

    The pass reports at most one key per start position, so a key it does not report may still
    be present (a shorter key that prefixes a longer one at the same place); check_join confirms
    those with logged(). Reading the text once per key took tens of minutes on long runs.
    """
    keys = sorted(set(keys))
    if not keys:
        return set()
    pattern = re.compile(r"(?<!" + NAME + r")(?=(" + _trie_pattern(keys) + r")(?!" + NAME + r"))")
    wanted = set(keys)
    return {m.group(1) for m in pattern.finditer(text)} & wanted


# Terminal colour codes (ESC [ ... letter). sgl-router colours its log fields, so a raw line reads
# "...request_id\x1b[0m\x1b[2m=\x1b[0mrun-t1 ..." and the "m" before the id would hide it from the
# whole-name match.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def check_join(files, logs):
    rids = completed_join_keys(files)
    nested = sorted(nested_keys(rids))
    found = {}
    for log in logs:
        text = ANSI_ESCAPE.sub("", Path(log).read_text(errors="replace"))
        seen = logged_any(rids, text)
        missing = [r for r in rids if r not in seen and not logged(r, text)]
        found[str(log)] = {"found": len(rids) - len(missing), "of": len(rids), "missing_examples": missing[:5]}
    return {"pass": bool(rids) and not nested and all(v["found"] == v["of"] for v in found.values()),
            "nested_keys": nested[:5], "logs": found}


def check_transport(results):
    v = json.loads((results / "verify-transport.json").read_text())
    return {"pass": v["status"] == "VALIDATED" and v["rdma_counter_delta_bytes"] > 0, "status": v["status"],
            "placement": v.get("placement"), "efa_shm_transfer_disabled": v.get("efa_shm_transfer_disabled"),
            "rdma_counter_delta_bytes": v["rdma_counter_delta_bytes"]}


def check_collected(collected, files):
    with (collected / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    qualified = json.loads((collected / "qualified-rates.json").read_text())
    scored = sorted(Path(r.get("source") or "").name for r in rows)
    measured = sorted(f.name for f in files)
    return {"pass": scored == measured and bool(qualified), "summary_csv_rows": len(rows), "measured_files": len(files),
            "unmatched_rows": sorted(set(scored) ^ set(measured)), "qualified_rate_groups": len(qualified)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, type=Path, help="The harness Job's /results, copied out")
    p.add_argument("--engine-log", action="append", default=[], help="An engine log every completed rid must appear in (repeat)")
    p.add_argument("--transport", action="store_true", help="Require verify-transport.json to be VALIDATED with RDMA bytes")
    p.add_argument("--collected", type=Path, help="collect.py's --output directory for these results")
    p.add_argument("--require-field", action="append", default=[], choices=OPTIONAL_FIELDS[1:],
                   help="A JSONL field this engine must fill on every completed call (repeat)")
    a = p.parse_args(argv)
    checks = [("harness", lambda: check_harness(a.results, a.transport))]
    files = []

    def files_or_raise():
        files.extend(measured_files(a.results))
        return check_completed(files)
    checks.append(("completed", files_or_raise))
    checks.append(("jsonl", lambda: check_jsonl(files, a.require_field)))
    if a.engine_log:
        checks.append(("join", lambda: check_join(files, a.engine_log)))
    if a.transport:
        checks.append(("transport", lambda: check_transport(a.results)))
    if a.collected:
        checks.append(("collected", lambda: check_collected(a.collected, files)))
    ok = True
    for name, check in checks:
        try:
            result = check()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
        ok = ok and result["pass"]
        print(json.dumps({"check": name, **result}), flush=True)
        if name == "completed" and not files:
            break
    print(json.dumps({"result": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
