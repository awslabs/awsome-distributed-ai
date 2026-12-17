#!/usr/bin/env python3
"""The verdict of one measurement run, from the files 4.measure.sh copied out of it.

The run FAILs when the measurement Job did not finish, when any rate is invalid (postprocess.py
gives the reasons), in a smoke run when any call failed or was cancelled, when an engine or router
pod or the router's settings changed during the run, or, on a PD layout, when the EFA check is
missing or is not VALIDATED. A missing or unreadable input is a reason, never a crash. This is the
only place a verdict is decided.
"""
import argparse
import json
import sys

TRANSPORT_OK = "VALIDATED"


def load(path):
    if not path:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def decide(mode, layout, job_done, post, compare, transport):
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
    return {"result": "FAIL" if reasons else "PASS", "mode": mode, "reasons": reasons, "rates": rates,
            "transport_status": status}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=("smoke", "full"), help="smoke fails on any failed call")
    p.add_argument("--layout", required=True, choices=("agg", "pd"))
    p.add_argument("--job-done", required=True, choices=("0", "1"), help="1 when the Job printed DONE")
    p.add_argument("--postprocess", required=True)
    p.add_argument("--snapshot-compare", required=True)
    p.add_argument("--verify-transport", help="verify-transport.json of a PD layout")
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    result = decide(a.mode, a.layout, a.job_done == "1", load(a.postprocess), load(a.snapshot_compare), load(a.verify_transport))
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"result": result["result"]}))
    return 0 if result["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
