#!/usr/bin/env python3
"""Turn each rate's AIPerf output into counts, latencies and the reasons the rate is invalid.

Every profiling call AIPerf made is counted, finished or not. A failed call is one of three kinds:
router_stream_idle_timeout (the router closed the connection after its --stream-idle-timeout-secs
of silence, which is how a queue that outgrows the offered rate shows), http_503_no_workers (the
router answered 503 with one of the codes it uses when it has no engine to send the call to,
chiefly while its circuit breaker is open), or other. A rate is invalid when its numbers cannot be
read as a measurement of the layout: AIPerf failed, is not the pinned version or wrote a record
this script cannot read, it made clearly fewer calls than the rate and duration ask for, it sent a
prompt twice (the engines' prefix cache would serve the repeat), a call failed for another reason,
a successful call returned less than half the requested output, AIPerf cancelled a call that was still open when the grace period
ended, or nothing succeeded. AIPerf's warnings that its own load generation fell behind are kept with
the rate, with the longest event-loop stall they report, and do not invalidate it. Nothing here
decides the run's verdict; verdict.py does.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

KINDS = ("router_stream_idle_timeout", "http_503_no_workers", "other")
LOAD_WARNINGS = ("is taking too long to run", "AIPerf results may be inaccurate")
# AIPerf's event-loop monitor ends its warning with how late the loop ran ("Overhead: 26.27ms").
STALL = re.compile(r"Overhead: ([0-9,]+(?:\.[0-9]+)?)ms")
REASONS = ("export_missing", "export_unreadable", "aiperf_exit_nonzero", "aiperf_version_mismatch", "no_profiling_records",
           "rate_not_offered", "prompts_repeated", "no_successful_call", "cancelled_calls", "other_failures",
           "short_output")
# The codes sgl-router 0.1.0 puts in a 503 body when it has no engine to send a call to
# (ErrorClass::NoTarget in src/server/error.rs).
NO_WORKER_CODES = ("no_healthy_workers", "no_prefill_workers_available", "no_decode_workers_available", "breaker_open")
# How many standard deviations of a Poisson count below the expected number of calls a rate may fall.
OFFERED_SIGMAS = 4
NS_PER_MS = 1_000_000


def value(metrics, name):
    """A metric of a record, unwrapped from AIPerf's {"value": ..., "unit": ...}."""
    v = (metrics or {}).get(name)
    return v.get("value") if isinstance(v, dict) else v


def percentile(values, q):
    """Nearest-rank percentile of a non-empty list."""
    s = sorted(values)
    return s[max(0, min(len(s) - 1, -(-q * len(s) // 100) - 1))]


def summary(values, qs):
    return {name: round(percentile(values, q), 3) for name, q in qs} if values else None


def silence_ms(record):
    """Milliseconds between the call's last chunk (else its start) and its end."""
    m, md = record.get("metrics"), record["metadata"]
    elapsed = (md["request_end_ns"] - md["request_start_ns"]) / NS_PER_MS
    ttft = value(m, "time_to_first_token")
    if ttft is None:
        return elapsed
    return elapsed - ttft - sum(value(m, "inter_chunk_latency") or [])


def router_code(error):
    """The code of the router's JSON error body, else None."""
    try:
        return (json.loads(error.get("message") or "").get("error") or {}).get("code")
    except (ValueError, AttributeError):
        return None


def kind(record, idle_timeout_s):
    error = record["error"]
    if error.get("code") == 503 and router_code(error) in NO_WORKER_CODES:
        return "http_503_no_workers"
    if (error.get("type") == "ServerDisconnectedError" and error.get("code") is None
            and silence_ms(record) >= idle_timeout_s * 1000):
        return "router_stream_idle_timeout"
    return "other"


def profiling(record):
    """A call of the measured window, not of AIPerf's warmup."""
    return record["metadata"].get("benchmark_phase") == "profiling"


def is_success(record):
    """A profiling call that was neither cancelled nor failed; trace_query.py asks Tempo about these."""
    return profiling(record) and not record["metadata"].get("was_cancelled") and not record.get("error")


def read_or(read, default):
    """read(), or default when the file is missing or unreadable."""
    try:
        return read()
    except (OSError, ValueError):
        return default


def rate_result(directory, rate, duration_s, osl, idle_timeout_s, pinned_version):
    d = Path(directory)
    export, summary_file, log_file, exit_file = (d / "aiperf/profile_export.jsonl", d / "aiperf/profile_export_aiperf.json",
                                                 d / "aiperf.log", d / "exit-code")
    exit_code = read_or(lambda: int(exit_file.read_text().strip()), None)
    aiperf = read_or(lambda: json.loads(summary_file.read_text()), {})
    aiperf = aiperf if isinstance(aiperf, dict) else {}
    log = log_file.read_text(errors="replace").splitlines() if log_file.exists() else []
    calls = succeeded = cancelled = short = records = 0
    prompts = set()
    failures = dict.fromkeys(KINDS, 0)
    other_examples, worst_itl, ttft, send_delay = [], [], [], []
    unreadable = False
    if export.exists():
        with export.open() as f:
            try:
                for line in f:
                    record = json.loads(line)
                    md = record["metadata"]
                    records += 1
                    prompts.add(md["conversation_id"])
                    if not profiling(record):
                        continue
                    delay = (md["request_start_ns"] - md["credit_issued_ns"]) / NS_PER_MS
                    if md.get("was_cancelled"):
                        cancelled += 1
                    elif not is_success(record):
                        k = kind(record, idle_timeout_s)
                        failures[k] += 1
                        if k == "other" and len(other_examples) < 3:
                            other_examples.append(json.dumps(record["error"])[:300])
                    else:
                        chunks = value(record["metrics"], "inter_chunk_latency") or []
                        first = value(record["metrics"], "time_to_first_token")
                        # The server's own count from the stream's usage; AIPerf's output_sequence_length
                        # re-tokenizes the text and can count fewer tokens than were generated.
                        tokens = value(record["metrics"], "usage_completion_tokens")
                        succeeded += 1
                        if tokens is None or tokens < osl / 2:
                            short += 1
                        if chunks:
                            worst_itl.append(max(chunks))
                        if first is not None:
                            ttft.append(first)
                    calls += 1
                    send_delay.append(delay)
            except (ValueError, KeyError, TypeError, AttributeError):
                unreadable = True
    expected = float(rate) * duration_s
    # The run summary holds each metric as {"unit": ..., "avg": ...}.
    goodput = aiperf.get("goodput")
    goodput = goodput.get("avg") if isinstance(goodput, dict) else None
    warnings = [line.strip() for line in log if any(w in line for w in LOAD_WARNINGS)]
    stalls = [float(m.group(1).replace(",", "")) for m in map(STALL.search, warnings) if m]
    present = {
        "export_missing": not export.exists(),
        "export_unreadable": unreadable,
        "aiperf_exit_nonzero": exit_code != 0,
        "aiperf_version_mismatch": aiperf.get("aiperf_version") != pinned_version,
        "no_profiling_records": export.exists() and not unreadable and calls == 0,
        "rate_not_offered": not unreadable and calls < expected - OFFERED_SIGMAS * math.sqrt(expected),
        "prompts_repeated": not unreadable and len(prompts) < records,
        "no_successful_call": calls > 0 and succeeded == 0,
        "cancelled_calls": cancelled > 0,
        "other_failures": failures["other"] > 0,
        "short_output": short > 0,
    }
    reasons = [r for r in REASONS if present[r]]
    return {"exit_code": exit_code, "aiperf_version": aiperf.get("aiperf_version"), "offered_expected": expected,
            "calls": calls, "succeeded": succeeded, "short_outputs": short, "records": records, "distinct_prompts": len(prompts),
            "cancelled": cancelled, "failures": failures, "other_examples": other_examples,
            "worst_itl_ms": summary(worst_itl, (("p50", 50), ("p99", 99), ("max", 100))),
            "ttft_ms": summary(ttft, (("p50", 50), ("p99", 99))),
            "send_delay_ms": summary(send_delay, (("p50", 50), ("p99", 99), ("max", 100))),
            "aiperf_goodput": goodput, "load_warnings": warnings,
            "load_stall_max_ms": max(stalls) if stalls else None, "invalid": bool(reasons), "invalid_reasons": reasons}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate-dir", action="append", required=True, metavar="RATE=DIR",
                   help="A rate and the directory holding its aiperf/, aiperf.log and exit-code; repeat in order")
    p.add_argument("--duration-s", type=int, required=True, help="Each rate's --benchmark-duration")
    p.add_argument("--osl", type=int, required=True, help="The output tokens AIPerf asked for per call")
    p.add_argument("--stream-idle-timeout-s", type=int, required=True, help="The router's --stream-idle-timeout-secs")
    p.add_argument("--pinned-aiperf-version", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    pairs = [x.split("=", 1) for x in a.rate_dir]
    if not any(Path(d).is_dir() for _, d in pairs):
        print("postprocess.py: none of the rate directories exists", file=sys.stderr)
        return 1
    rates = {}
    for rate, directory in pairs:
        r = rates[rate] = rate_result(directory, rate, a.duration_s, a.osl, a.stream_idle_timeout_s, a.pinned_aiperf_version)
        f = r["failures"]
        print(f"rate {rate} calls={r['calls']} succeeded={r['succeeded']} failures={f['router_stream_idle_timeout']}/"
              f"{f['http_503_no_workers']}/{f['other']} cancelled={r['cancelled']} invalid={str(r['invalid']).lower()}")
    with open(a.output, "w") as f:
        json.dump({"pinned_aiperf_version": a.pinned_aiperf_version, "duration_s": a.duration_s, "osl": a.osl,
                   "stream_idle_timeout_s": a.stream_idle_timeout_s,
                   "rates": rates}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
