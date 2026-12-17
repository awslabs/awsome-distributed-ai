#!/usr/bin/env python3
"""The verdict of one measurement run, from the files 4.measure.sh copied out of it.

The run FAILs when the measurement Job did not finish, when any rate is invalid (postprocess.py
gives the reasons), in a smoke run when any call failed or was cancelled, when an engine or router
pod or the router's settings changed during the run, on a PD layout when the EFA check is missing
or is not VALIDATED, when an engine that was serving at the start finished no request during the
run or its count could not be read (snapshot-compare.json, from SGLang's own counter), or, when the
engines export traces (snapshot-before.json lists a trace
endpoint), when trace.json does not show every successful call in every serving
role, from a pod that was serving that role. A missing or unreadable input is a reason, never a crash. This is the
only place a verdict is decided.
"""
import argparse
import json
import sys

from snapshot import serving

TRANSPORT_OK = "VALIDATED"
TRACE_OK = "JOINED"
EXAMPLES = 5


def load(path):
    if not path:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def serving_pods(before):
    """{pod: role} of the engines that were serving when the run started."""
    return {name: p["role"] for name, p in (before or {}).get("pods", {}).items() if serving(p)}


def trace_join(post, before, trace):
    """(reasons, status, summary) of the trace check: every successful call has a span from each
    serving role, and every span comes from a pod that was serving the role its service name says.
    A trace.json that is missing or not of the shape trace_query.py writes is trace_missing."""
    try:
        pods = serving_pods(before)
    except (AttributeError, TypeError, KeyError):
        return ["trace_missing"], "MISSING", {"roles": []}
    roles = sorted(set(pods.values()))
    if post is None or not isinstance(post.get("rates"), dict):
        # Already postprocess_missing: there is no list of successful calls to check against.
        return [], "NOT_CHECKED", {"roles": roles}
    try:
        return check_trace(post, pods, roles, trace)
    except (AttributeError, TypeError, ValueError, KeyError):
        return ["trace_missing"], "MISSING", {"roles": roles}


def check_trace(post, pods, roles, trace):
    reasons, missing, mismatched, errors = [], [], [], []
    served = {}
    checked = 0
    for rate, r in post["rates"].items():
        t = trace["rates"].get(rate) or {}
        rids = t.get("rids") or {}
        if t.get("calls") is None or t["calls"] != r.get("succeeded") or len(rids) != r.get("succeeded"):
            reasons.append(f"trace_incomplete:{rate}")
        for rid, seen in rids.items():
            checked += 1
            spans = [tuple(s) for s in seen.get("spans") or []]
            have = {service for service, _ in spans}
            lacking = [role for role in roles if f"sglang-{role}" not in have]
            if lacking:
                missing.append({"rid": rid, "rate": rate, "lacking": lacking, "error": seen.get("error")})
                if seen.get("error"):
                    errors.append(seen["error"])
            for service, pod in spans:
                if pod in pods and service == f"sglang-{pods[pod]}":
                    served[pod] = served.get(pod, 0) + 1
                else:
                    mismatched.append({"rid": rid, "rate": rate, "service": service, "pod": pod})
    if missing:
        reasons.append("trace_join_missing")
    # Asking Tempo failed for a call it did not show whole: the cause may be Tempo, not the engines.
    if errors:
        reasons.append("trace_query_failed")
    if mismatched:
        reasons.append("trace_pod_mismatch")
    if not checked and not reasons:
        reasons.append("trace_no_calls")
    return reasons, "NOT_JOINED" if reasons else TRACE_OK, {
        "roles": roles, "checked": checked, "missing": len(missing), "pod_mismatches": len(mismatched),
        "spans_per_pod": served, "missing_examples": missing[:EXAMPLES], "mismatch_examples": mismatched[:EXAMPLES],
        "query_errors": sorted(set(errors))[:EXAMPLES]}


def served_check(before, compare):
    """(reasons, summary) of the check that every engine serving at the start finished at least one
    request during the run. The counts come from compare's "served", which snapshot.py writes; the
    calls AIPerf counted as successful are not compared with them, because the warm-up calls and the
    one-token completion the Job sends before the first rate are counted too."""
    try:
        pods = serving_pods(before)
    except (AttributeError, TypeError, KeyError):
        pods = {}
    if not pods:
        # snapshot-before.json is missing, unreadable or lists no serving engine.
        return ["served_count_missing"], None
    served = (compare or {}).get("served")
    if not isinstance(served, dict):
        return ([] if compare is None or "ok" not in compare else ["served_count_missing"]), None
    deltas, unread, idle, by_role = {}, [], [], {}
    for name, role in sorted(pods.items()):
        entry = served.get(name) if isinstance(served.get(name), dict) else {}
        delta = entry.get("delta")
        if not isinstance(delta, int):
            unread.append({"pod": name, "error": entry.get("error") or "no count"})
            continue
        deltas[name] = delta
        by_role[role] = by_role.get(role, 0) + delta
        if delta <= 0:
            idle.append(name)
    reasons = (["served_count_missing"] if unread else []) + (["engine_idle"] if idle else [])
    return reasons, {"per_pod": deltas, "by_role": by_role, "idle": idle, "unread": unread[:EXAMPLES]}


def decide(mode, layout, job_done, post, compare, transport, before=None, trace=None, check_served=False):
    reasons = []
    if not job_done:
        reasons.append("job_not_done")
    rates = {}
    if post is None or not isinstance(post.get("rates"), dict):
        reasons.append("postprocess_missing")
    else:
        for rate, r in post["rates"].items():
            rates[rate] = {k: r.get(k) for k in ("invalid", "invalid_reasons", "failures", "cancelled", "calls",
                                         "load_stall_max_ms")}
            rates[rate]["load_warnings"] = len(r.get("load_warnings") or [])
            if r.get("invalid", True):
                reasons.append(f"invalid_rate:{rate}")
        if mode == "smoke":
            reasons += [f"failed_calls:{rate}" for rate, r in post["rates"].items()
                        if any((r.get("failures") or {}).values()) or r.get("cancelled")]
    if compare is None or "ok" not in compare:
        reasons.append("snapshot_compare_missing")
    elif not compare["ok"]:
        reasons.append("snapshot_changed")
    status = None
    if layout == "pd":
        status = (transport or {}).get("status")
        if transport is None:
            reasons.append("transport_missing")
        elif status != TRANSPORT_OK:
            reasons.append(f"transport_status:{status}")
    served_summary = None
    if check_served:
        served_reasons, served_summary = served_check(before, compare)
        reasons += served_reasons
    trace_status, trace_summary = "n/a", None
    if any((before or {}).get("trace_endpoints") or []):
        trace_reasons, trace_status, trace_summary = trace_join(post, before, trace)
        reasons += trace_reasons
    return {"result": "FAIL" if reasons else "PASS", "mode": mode, "reasons": reasons, "rates": rates,
            "transport_status": status, "served": served_summary, "trace_status": trace_status, "trace": trace_summary}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=("smoke", "full"), help="smoke fails on any failed call")
    p.add_argument("--layout", required=True, choices=("agg", "pd"))
    p.add_argument("--job-done", required=True, choices=("0", "1"), help="1 when the Job printed DONE")
    p.add_argument("--postprocess", required=True)
    p.add_argument("--snapshot-compare", required=True)
    p.add_argument("--verify-transport", help="verify-transport.json of a PD layout")
    p.add_argument("--snapshot-before", help="snapshot-before.json: the serving engines and their trace endpoints; "
                   "given, every engine serving in it must have finished a request during the run")
    p.add_argument("--trace", help="trace.json the Job wrote when the engines export traces")
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    result = decide(a.mode, a.layout, a.job_done == "1", load(a.postprocess), load(a.snapshot_compare), load(a.verify_transport),
                    load(a.snapshot_before), load(a.trace), check_served=a.snapshot_before is not None)
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"result": result["result"]}))
    return 0 if result["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
