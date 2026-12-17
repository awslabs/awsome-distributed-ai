#!/usr/bin/env python3
"""Check that a PD layout's KV cache crossed EFA during the measurement.

`baseline`, before the load, reads every SGLang engine's launch plan from its running process
(PID 1 of the sglang container), asserts that it selects NIXL over LIBFABRIC on EFA, and reads
each engine node's EFA RDMA byte counters from the counter reader pod on that node. `check`, after
the load, reads the same counters again. The measurement's own requests are the traffic: this
script sends none. A KV transfer counts on the node that sends it, so only the nodes that host a
prefill engine are read. The status is VALIDATED when the RDMA counters of every one of them moved,
VALIDATED-SELECTORS-ONLY when they moved but a prefill and a decode engine share a node with
libfabric's shared-memory path on (the KV cache may then not have used EFA), and UNVALIDATED
otherwise. The counters are per node: traffic of any other EFA user on those nodes counts too.
"""
import argparse
import json
import subprocess
import sys

from kube import flag, kubectl
from snapshot import pod_record, serving

ENGINE_CONTAINER = "sglang"
READER_CONTAINER = "reader"
RDMA_KEYS = ("rdma_write_bytes", "rdma_read_bytes")

COUNTERS = '''import pathlib,json
values={}
for p in pathlib.Path('/sys/class/infiniband').glob('*/ports/*/hw_counters/*'):
    if p.name in ('rdma_write_bytes','rdma_read_bytes','send_bytes','recv_bytes'):
        try: values[str(p)]=int(p.read_text().strip())
        except (OSError,ValueError): pass
print(json.dumps(values))'''

# argv and the transport env of PID 1: the entrypoint execs the engine, so a shell wrapper in the pod
# spec does not hide the real flags.
PROC_PLAN = """import json,pathlib
args=pathlib.Path('/proc/1/cmdline').read_text().strip('\\0').split('\\0')
env=dict(x.split('=',1) for x in pathlib.Path('/proc/1/environ').read_text().strip('\\0').split('\\0') if '=' in x)
keep=('FI_PROVIDER','FI_EFA_USE_DEVICE_RDMA','FI_EFA_ENABLE_SHM_TRANSFER','SGLANG_DISAGGREGATION_NIXL_BACKEND','CUDA_VISIBLE_DEVICES')
print(json.dumps(dict(args=args,env={k:v for k,v in env.items() if k in keep})))"""

INSTALLED = """import importlib.metadata as m,json
v={}
for n in ('sglang','nixl','nixl-cu13','nixl-cu12'):
    try: v[n]=m.version(n)
    except m.PackageNotFoundError: pass
print(json.dumps(v))"""


def pods(namespace, selector):
    return json.loads(kubectl("-n", namespace, "get", "pods", "-l", selector, "-o", "json"))["items"]


def serving_engines(namespace, selector):
    """The engine pods that serve, by the snapshot's own definition."""
    return [p for p in pods(namespace, selector) if serving(pod_record(p))]


def running_readers(namespace, selector):
    return [p for p in pods(namespace, selector) if p["status"].get("phase") == "Running"]


def exec_json(namespace, pod, container, code):
    return json.loads(kubectl("-n", namespace, "exec", pod, "-c", container, "--", "python3", "-c", code))


def launch_role(name, plan):
    """The engine's role, after asserting its launch plan selects NIXL over LIBFABRIC on EFA."""
    args, env = plan["args"], plan["env"]
    if env.get("FI_PROVIDER") != "efa":
        raise SystemExit(f"verify_transport.py: {name}: FI_PROVIDER is {env.get('FI_PROVIDER')!r}, not efa")
    if flag(args, "--disaggregation-transfer-backend") != "nixl":
        raise SystemExit(f"verify_transport.py: {name}: --disaggregation-transfer-backend is not nixl")
    if env.get("SGLANG_DISAGGREGATION_NIXL_BACKEND") != "LIBFABRIC":
        raise SystemExit(f"verify_transport.py: {name}: SGLANG_DISAGGREGATION_NIXL_BACKEND is not LIBFABRIC")
    return flag(args, "--disaggregation-mode")


def placement(roles, nodes):
    """same-node when any prefill engine shares a node with any decode engine."""
    by_role = {}
    for pod, role in roles.items():
        by_role.setdefault(role, set()).add(nodes[pod])
    return "same-node" if by_role.get("prefill", set()) & by_role.get("decode", set()) else "separate-nodes"


class CounterReadError(Exception):
    def __init__(self, pod, returncode):
        super().__init__(f"could not read the counters again on {pod}: exit {returncode}")


def counters(namespace, reader_pods):
    values = {}
    for pod in reader_pods:
        try:
            values[pod] = exec_json(namespace, pod, READER_CONTAINER, COUNTERS)
        except subprocess.CalledProcessError as exc:
            raise CounterReadError(pod, exc.returncode) from exc
    return values


def baseline(namespace, selector, counter_selector):
    engines = serving_engines(namespace, selector)
    roles, nodes, versions, launches = {}, {}, {}, {}
    for pod in engines:
        name = pod["metadata"]["name"]
        launches[name] = exec_json(namespace, name, ENGINE_CONTAINER, PROC_PLAN)
        roles[name] = launch_role(name, launches[name])
        nodes[name] = pod["spec"]["nodeName"]
        versions[name] = exec_json(namespace, name, ENGINE_CONTAINER, INSTALLED)
    if set(roles.values()) != {"prefill", "decode"}:
        raise SystemExit(f"verify_transport.py: roles {sorted(set(roles.values()))} of {selector} are not [decode, prefill]")
    readers = {p["spec"]["nodeName"]: p["metadata"]["name"] for p in running_readers(namespace, counter_selector)}
    missing = sorted(set(nodes.values()) - readers.keys())
    if missing:
        raise SystemExit(f"verify_transport.py: no running counter reader of {counter_selector} on {missing}")
    counter_pods = {node: readers[node] for node in sorted(set(nodes.values()))}
    before = counters(namespace, counter_pods.values())
    for node, pod in counter_pods.items():
        if not any(key.endswith(RDMA_KEYS) for key in before[pod]):
            raise SystemExit(f"verify_transport.py: the counter reader on {node} sees no EFA RDMA byte counter")
    return {"selector": selector, "counter_selector": counter_selector, "namespace": namespace, "roles": roles,
            "nodes": nodes, "versions": versions, "launches": launches, "placement": placement(roles, nodes),
            "efa_shm_transfer_disabled": all(p["env"].get("FI_EFA_ENABLE_SHM_TRANSFER") == "0" for p in launches.values()),
            "counter_pods": counter_pods, "prefill_nodes": sorted({nodes[p] for p, r in roles.items() if r == "prefill"}),
            "before_bytes": before}


def check(base):
    result = dict(base)
    try:
        after = counters(base["namespace"], base["counter_pods"].values())
    except CounterReadError as exc:
        result.update(after_bytes=None, delta_bytes=None, rdma_counter_delta_bytes=0, status="UNVALIDATED",
                      reason=str(exc))
        return result
    deltas = {pod: {key: after[pod].get(key, value) - value for key, value in values.items()}
              for pod, values in base["before_bytes"].items()}
    moved = {node: sum(max(0, v) for k, v in deltas[base["counter_pods"][node]].items() if k.endswith(RDMA_KEYS))
             for node in base["prefill_nodes"]}
    rdma = sum(moved.values())
    still = sorted(node for node, n in moved.items() if n <= 0)
    if not moved:
        status, reason = "UNVALIDATED", "the baseline names no prefill node"
    elif still:
        status, reason = "UNVALIDATED", f"the EFA RDMA byte counters did not move on {', '.join(still)}"
    elif base["placement"] == "same-node" and not base["efa_shm_transfer_disabled"]:
        status, reason = "VALIDATED-SELECTORS-ONLY", "a prefill and a decode engine share a node with libfabric shared memory on"
    else:
        status, reason = "VALIDATED", None
    result.update(after_bytes=after, delta_bytes=deltas, rdma_counter_delta_bytes=rdma, status=status, reason=reason)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("baseline", help="Assert the launch plans and read the counters before the load")
    b.add_argument("--selector", required=True, help="Label selector of the engine pods")
    b.add_argument("--counter-selector", required=True, help="Label selector of the hostNetwork counter reader pods")
    b.add_argument("--namespace", required=True)
    b.add_argument("--output", required=True)
    c = sub.add_parser("check", help="Read the counters after the load and decide the status")
    c.add_argument("--baseline", required=True)
    c.add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "baseline":
        result = baseline(a.namespace, a.selector, a.counter_selector)
        line = {"placement": result["placement"], "roles": result["roles"]}
    else:
        with open(a.baseline) as f:
            result = check(json.load(f))
        line = {"status": result["status"], "rdma_counter_delta_bytes": result["rdma_counter_delta_bytes"]}
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
