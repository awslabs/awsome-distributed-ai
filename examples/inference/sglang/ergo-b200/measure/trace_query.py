#!/usr/bin/env python3
"""Read back from Tempo the spans of every successful profiling call, in the measurement Job.

For each rate's AIPerf export it takes the calls that succeeded (postprocess.is_success) and asks
Tempo's TraceQL search for the spans whose rid attribute is the call's id (AIPerf sends its
X-Request-ID as the body's rid, and SGLang puts the rid on its spans), one query per call: Tempo's tag-values API returns only part of a large set. It records,
per call, each span's service name (sglang-<role>) and the pod that sent it (k8s.pod.name). A call
whose spans do not yet show every role of --roles is asked again, since Tempo makes a span
searchable some seconds after it arrives; no query starts, and none waits, past --wait-s from the
start, over all rates together. It needs no credentials: Tempo's API is plain HTTP on its Service.
Nothing here decides the verdict; verdict.py does.
"""
import argparse
import concurrent.futures
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from postprocess import is_success

QUERY_TIMEOUT_S = 30
PARALLEL = 8
RETRY_PAUSE_S = 10
# Seconds added around the calls' own window when asking Tempo, for clock skew between nodes.
MARGIN_S = 300


def successful_calls(export):
    """(rid, start s, end s) of each successful profiling call of one AIPerf export."""
    calls = []
    with open(export) as f:
        for line in f:
            record = json.loads(line)
            if not is_success(record):
                continue
            md = record["metadata"]
            calls.append((md["x_request_id"], md["request_start_ns"] // 10**9, md["request_end_ns"] // 10**9 + 1))
    return calls


def traceql(rid):
    quoted = rid.replace("\\", "\\\\").replace('"', '\\"')
    return f'{{span.rid="{quoted}"}} | select(resource.service.name, resource.k8s.pod.name)'


def attributes(span):
    """A span's attributes from a search result, keyed without the resource. prefix."""
    out = {}
    for a in span.get("attributes") or []:
        key = a.get("key", "")
        key = key[len("resource."):] if key.startswith("resource.") else key
        v = a.get("value") or {}
        out[key] = v.get("stringValue", next(iter(v.values()), None) if v else None)
    return out


def spans_of(doc):
    """[service, pod] of every span in a /api/search answer."""
    found = []
    for trace in doc.get("traces") or []:
        sets = trace.get("spanSets") or ([trace["spanSet"]] if trace.get("spanSet") else [])
        for spanset in sets:
            for span in spanset.get("spans") or []:
                a = attributes(span)
                found.append([a.get("service.name") or trace.get("rootServiceName"), a.get("k8s.pod.name")])
    return found


def search(tempo_url, rid, start, end, timeout):
    query = urllib.parse.urlencode({"q": traceql(rid), "start": start - MARGIN_S, "end": end + MARGIN_S,
                                    "limit": 100, "spss": 100})
    with urllib.request.urlopen(f"{tempo_url}/api/search?{query}", timeout=timeout) as r:
        return spans_of(json.load(r))


def complete(spans, services):
    return services <= {s for s, _ in spans}


def collect(tempo_url, calls, roles, wait_s, search=search, sleep=time.sleep, clock=time.monotonic):
    """{rid: {"spans": [[service, pod], ...], "error": str or None}} for every call; a call never
    asked before the deadline keeps the error "not asked before the deadline"."""
    services = {f"sglang-{r}" for r in roles}
    seen = {rid: {"spans": [], "error": "not asked before the deadline"} for rid, _, _ in calls}
    window = {rid: (s, e) for rid, s, e in calls}
    deadline = clock() + wait_s

    def ask(rid):
        left = deadline - clock()
        if left <= 0:
            return
        try:
            seen[rid] = {"spans": sorted(search(tempo_url, rid, *window[rid], min(QUERY_TIMEOUT_S, left))), "error": None}
        except Exception as exc:  # any failure to ask Tempo is recorded, never raised
            seen[rid] = {"spans": seen[rid]["spans"], "error": f"{type(exc).__name__}: {exc}"[:300]}

    pending = list(seen)
    with concurrent.futures.ThreadPoolExecutor(PARALLEL) as pool:
        while pending:
            list(pool.map(ask, pending))
            pending = [rid for rid in pending if seen[rid]["error"] or not complete(seen[rid]["spans"], services)]
            left = deadline - clock()
            if not pending or left <= 0:
                break
            sleep(min(RETRY_PAUSE_S, left))
    return seen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tempo-url", required=True, help="Tempo's HTTP API, http://<host>:3200")
    p.add_argument("--rate-dir", action="append", required=True, metavar="RATE=DIR",
                   help="A rate and the directory holding its aiperf/profile_export.jsonl; repeat in order")
    p.add_argument("--roles", required=True, help="The serving roles, space-separated: agg, or prefill decode")
    p.add_argument("--wait-s", type=int, required=True, help="How long, over all rates, to keep asking for calls not yet seen whole")
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    roles = a.roles.split()
    rates, calls_of = {}, {}
    for pair in a.rate_dir:
        rate, directory = pair.split("=", 1)
        try:
            calls_of[rate] = successful_calls(Path(directory) / "aiperf/profile_export.jsonl")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rates[rate] = {"calls": None, "error": f"{type(exc).__name__}: {exc}"[:300], "rids": {}}
    # One deadline for every rate: the spans of all but the last rate have long arrived.
    seen = collect(a.tempo_url, [c for calls in calls_of.values() for c in calls], roles, a.wait_s)
    for rate, calls in calls_of.items():
        rates[rate] = {"calls": len(calls), "error": None, "rids": {rid: seen[rid] for rid, _, _ in calls}}
    rates = {pair.split("=", 1)[0]: rates[pair.split("=", 1)[0]] for pair in a.rate_dir}
    with open(a.output, "w") as f:
        json.dump({"tempo_url": a.tempo_url, "roles": roles, "rates": rates}, f, indent=2)
    for rate, r in rates.items():
        whole = sum(1 for v in r["rids"].values() if complete(v["spans"], {f"sglang-{x}" for x in roles}))
        print(f"rate {rate} calls={r['calls']} seen_in_every_role={whole}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
