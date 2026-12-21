"""Wait until the router can serve the whole layout, before the first rate.

Run inside the measurement Job. The router adds an engine only after its own health check passes, so
it answers 503 for a while after it is Ready. This waits until the router's /metrics counts exactly
the serving engines per mode that snapshot.py found, then until one one-token completion succeeds.
On success it exits 0; otherwise it prints one line saying why, with the last thing it saw, and
exits 1.
"""
import argparse
import json
import re
import sys
import time
import urllib.request

WORKERS = re.compile(r'^sgl_router_workers\{mode="([a-z]+)"\} (\S+)$', re.M)


def expected_workers(spec):
    """{"plain": 2} from "agg=2", {"decode": 1, "prefill": 1} from "decode=1 prefill=1"."""
    expected = {}
    for item in spec.split():
        role, n = item.split("=")
        expected["plain" if role == "agg" else role] = int(n)
    if not expected:
        raise ValueError("no expected workers")
    return expected


def registered(metrics_text):
    """sgl_router_workers per mode, from a /metrics body."""
    return {mode: int(float(n)) for mode, n in WORKERS.findall(metrics_text)}


def matches(expected, found):
    return all(found.get(mode, 0) == n for mode, n in expected.items())


def describe(found):
    return " ".join(f"{m}={n}" for m, n in sorted(found.items())) or "no sgl_router_workers"


def get(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode()


def post_completion(url, model):
    body = json.dumps({"model": model, "prompt": "ping", "max_tokens": 1}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status


def wait(router_url, model, spec, wait_s, fetch=get, post=post_completion, clock=time.monotonic, sleep=time.sleep):
    """None when the router is ready, else the reason it is not."""
    expected = expected_workers(spec)
    deadline = clock() + wait_s
    last = "nothing read yet"
    while True:
        try:
            found = registered(fetch(router_url + "/metrics"))
            if matches(expected, found):
                break
            last = describe(found)
        except Exception as exc:  # noqa: BLE001 - any failure is retried and reported
            last = f"{type(exc).__name__}: {exc}"
        if clock() >= deadline:
            return f"router has not registered {spec} within {wait_s} s (last: {last})"
        sleep(10)
    while True:
        try:
            status = post(router_url + "/v1/completions", model)
            if status == 200:
                return None
            last = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if clock() >= deadline:
            return f"router answered no completion within {wait_s} s (last: {last})"
        sleep(10)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--router-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--expected-workers", required=True, help='"agg=2" or "decode=1 prefill=1"')
    p.add_argument("--wait-s", type=int, required=True)
    a = p.parse_args(argv)
    why = wait(a.router_url, a.model, a.expected_workers, a.wait_s)
    if why:
        print(why)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
