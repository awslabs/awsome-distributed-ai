#!/usr/bin/env python3
"""Read the running layout once before a measurement and once after.

`take` reads every engine pod and router pod, the nodes the engines run on and the router
Deployment, and prints the layout and the two router settings the measurement depends on: how long
the router waits for an upstream chunk before it ends a stream, and how long its circuit breaker
stays open. It also records the endpoints the serving engines export their spans to. `compare`
reports any engine or router pod that was serving before and was replaced, restarted, disappeared,
or is no longer running, ready or kept; any pod that started serving between the two snapshots;
and a change of the router's arguments or image. `take` also reads, through the API server's pod
proxy, how many requests each serving engine has finished (SGLang's sglang:num_requests_total), and
`compare` reports how many each engine finished between the two snapshots. Neither decides a verdict;
verdict.py does.
"""
import argparse
import datetime
import json
import subprocess
import sys

from kube import flag, kubectl

LAYOUTS = {frozenset({"agg"}): "agg", frozenset({"prefill", "decode"}): "pd"}
# sgl-router's defaults for the flags read below.
DEFAULT_STREAM_IDLE_TIMEOUT_S = 180
DEFAULT_CB_COOL_DOWN_S = 30
# SGLang's counter of finished requests, one series per label set (engine_type, is_streaming, model_name).
SERVED_METRIC = "sglang:num_requests_total"


def router_settings(deployment):
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    args = container.get("args") or []
    defaulted = sorted(f for f in ("--stream-idle-timeout-secs", "--cb-cool-down-secs") if flag(args, f) is None)
    return {"deployment": deployment["metadata"]["name"], "image": container.get("image"), "args": args,
            "stream_idle_timeout_s": int(flag(args, "--stream-idle-timeout-secs", DEFAULT_STREAM_IDLE_TIMEOUT_S)),
            "cb_disabled": "--disable-circuit-breaker" in args,
            "cb_cool_down_s": int(flag(args, "--cb-cool-down-secs", DEFAULT_CB_COOL_DOWN_S)), "defaulted": defaulted}


def node_regions(names):
    """Region of each node, best effort: (regions, error message or None)."""
    if not names:
        return {}, None
    try:
        doc = json.loads(kubectl("get", "node", *names, "-o", "json"))
    except (subprocess.CalledProcessError, ValueError) as exc:
        return {}, str(exc)
    items = doc["items"] if doc.get("kind") == "List" else [doc]
    return {n["metadata"]["name"]: (n["metadata"].get("labels") or {}).get("topology.kubernetes.io/region") for n in items}, None


def trace_endpoint(p):
    """The TRACE_ENDPOINT a pod's containers were given, "" when none: 3.deploy.sh sets it on every
    engine when TRACE=on."""
    for c in p["spec"].get("containers") or []:
        for e in c.get("env") or []:
            if e.get("name") == "TRACE_ENDPOINT" and e.get("value"):
                return e["value"]
    return ""


def http_port(p):
    """The containerPort named http, which serves the engine's API and /metrics; None when there is none."""
    for c in p["spec"].get("containers") or []:
        for port in c.get("ports") or []:
            if port.get("name") == "http":
                return port.get("containerPort")
    return None


def served_requests(namespace, name, port):
    """(requests the engine has finished, error message or None): the sum of every SERVED_METRIC
    series on the pod's /metrics."""
    if port is None:
        return None, "no containerPort named http"
    try:
        text = kubectl("get", "--raw", f"/api/v1/namespaces/{namespace}/pods/{name}:{port}/proxy/metrics")
    except subprocess.CalledProcessError as exc:
        return None, (exc.stderr or str(exc)).strip()[:200]
    values = [line.rsplit(None, 1)[-1] for line in text.splitlines()
              if line.startswith(SERVED_METRIC + "{") or line.startswith(SERVED_METRIC + " ")]
    if not values:
        return None, f"{SERVED_METRIC} not exported"
    try:
        return int(sum(float(v) for v in values)), None
    except ValueError:
        return None, f"{SERVED_METRIC} has a value that is not a number"


def pod_record(p):
    """What a snapshot keeps of one Pod object."""
    return {"trace_endpoint": trace_endpoint(p), "uid": p["metadata"]["uid"], "node": p["spec"].get("nodeName"),
            "role": (p["metadata"].get("labels") or {}).get("component"),
            "http_port": http_port(p), "phase": p["status"].get("phase"), "terminating": bool(p["metadata"].get("deletionTimestamp")),
            "ready": any(c.get("type") == "Ready" and c.get("status") == "True" for c in p["status"].get("conditions") or []),
            "containers": {c["name"]: c.get("restartCount", 0) for c in p["status"].get("containerStatuses") or []}}


def pod_states(namespace, selector):
    """Every pod of the selector, whatever its phase."""
    return {p["metadata"]["name"]: pod_record(p)
            for p in json.loads(kubectl("-n", namespace, "get", "pods", "-l", selector, "-o", "json"))["items"]}


def serving(pod):
    return pod["phase"] == "Running" and not pod["terminating"] and pod["ready"]


def take(namespace, pod_selector, router_selector, any_roles=False):
    pods = pod_states(namespace, pod_selector)
    roles = frozenset(p["role"] for p in pods.values() if p["role"] and serving(p))
    if roles not in LAYOUTS and not any_roles:
        raise SystemExit(f"snapshot.py: roles {sorted(roles)} of the running pods of {pod_selector} are neither [agg] nor [decode, prefill]")
    routers = json.loads(kubectl("-n", namespace, "get", "deployment", "-l", router_selector, "-o", "json"))["items"]
    if not routers:
        raise SystemExit("snapshot.py: no router Deployment")
    router_pods = pod_states(namespace, router_selector)
    for p in router_pods.values():
        del p["role"]
    for name, p in pods.items():
        if p["role"] and serving(p):
            p["served"], p["served_error"] = served_requests(namespace, name, p["http_port"])
    nodes, node_error = node_regions(sorted({p["node"] for p in pods.values() if p["node"]}))
    return {"taken_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "namespace": namespace,
            "layout": LAYOUTS.get(roles), "roles": sorted(roles),
            "engines": {r: sum(1 for p in pods.values() if p["role"] == r and serving(p)) for r in sorted(roles)},
            # The distinct trace endpoints of the serving engines, "" for one that exports none: [""]
            # when 3.deploy.sh ran with TRACE=off, one endpoint with TRACE=on.
            "trace_endpoints": sorted({p["trace_endpoint"] for p in pods.values() if serving(p)}),
            "pods": pods, "router_pods": router_pods,
            "nodes": nodes, "node_error": node_error, "router": router_settings(routers[0])}


def compare_pods(before, after):
    """Changes to the pods that were serving before, and pods that started serving since."""
    problems = []
    for name, b in before.items():
        if not serving(b):
            continue
        a = after.get(name)
        if a is None:
            problems.append({"pod": name, "kind": "gone", "detail": "no longer exists"})
            continue
        if a["uid"] != b["uid"]:
            problems.append({"pod": name, "kind": "replaced", "detail": f"uid {b['uid']} -> {a['uid']}"})
            continue
        for container, count in b["containers"].items():
            now = a["containers"].get(container)
            if now is None or now > count:
                problems.append({"pod": name, "kind": "restarted", "detail": f"container {container}: {count} -> {now}"})
        if a["phase"] != "Running":
            problems.append({"pod": name, "kind": "not_running", "detail": f"phase {a['phase']}"})
        if a["terminating"]:
            problems.append({"pod": name, "kind": "terminating", "detail": "being deleted"})
        if not a["ready"]:
            problems.append({"pod": name, "kind": "not_ready", "detail": "Ready condition is not True"})
    for name in sorted(n for n, a in after.items() if serving(a) and not (n in before and serving(before[n]))):
        problems.append({"pod": name, "kind": "new", "detail": "started serving during the run"})
    return problems


def compare_served(before, after):
    """{pod: {role, before, after, delta}} for every engine that was serving before: delta is None
    when either count is missing or the pod was replaced, since a new pod's counter starts at 0."""
    served = {}
    for name, b in before.items():
        if not (b.get("role") and serving(b)):
            continue
        a = after.get(name) or {}
        n0, n1 = b.get("served"), a.get("served")
        same = a.get("uid") == b["uid"]
        served[name] = {"role": b["role"], "before": n0, "after": n1,
                        "delta": n1 - n0 if same and n0 is not None and n1 is not None else None,
                        "error": b.get("served_error") or a.get("served_error") or (None if same else "pod replaced or gone")}
    return served


def compare(before, after):
    problems = compare_pods(before["pods"], after["pods"]) + compare_pods(before["router_pods"], after["router_pods"])
    b, a = before["router"], after["router"]
    if (b["args"], b["image"]) != (a["args"], a["image"]):
        problems.append({"pod": a["deployment"], "kind": "router_changed", "detail": "router args or image changed"})
    return {"ok": not problems, "problems": problems, "served": compare_served(before["pods"], after["pods"])}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("take", help="Snapshot the engines, their nodes and the router; print '<layout> <idle timeout s> <breaker wait s> <role>=<engines>...'")
    t.add_argument("--namespace", required=True)
    t.add_argument("--pod-selector", required=True)
    t.add_argument("--router-selector", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--any-roles", action="store_true", help="Record whatever roles serve, for the snapshot after a run")
    c = sub.add_parser("compare", help="What changed between two snapshots")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "take":
        snap = take(a.namespace, a.pod_selector, a.router_selector, a.any_roles)
        with open(a.output, "w") as f:
            json.dump(snap, f, indent=2)
        r = snap["router"]
        print(snap["layout"], r["stream_idle_timeout_s"], 0 if r["cb_disabled"] else r["cb_cool_down_s"],
              *(f"{role}={n}" for role, n in snap["engines"].items()))
        return 0
    with open(a.before) as fb, open(a.after) as fa:
        result = compare(json.load(fb), json.load(fa))
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
