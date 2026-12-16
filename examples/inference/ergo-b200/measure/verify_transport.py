#!/usr/bin/env python3
"""Check installed versions, both launch selectors, and EFA RDMA byte deltas.

Two ways to name the engines:
  --config config.json    this lab's own deployment (engine container "engine", label component=engine)
  --selector app=ergo-pd  any SGLang or vLLM PD deployment (--engine): the pods matching a label
                          selector, inspected through the running engine process (PID 1 of --container),
                          not the pod spec
"""
import argparse
import asyncio
import json
from pathlib import Path
from benchmark import APIS, stream_request
from deployment import kubectl, read_config
from traffic import tokenizer, initial_prompt
import httpx

COUNTERS = '''import pathlib,json
values={}
for p in pathlib.Path('/sys/class/infiniband').glob('*/ports/*/hw_counters/*'):
    if p.name in ('rdma_write_bytes','rdma_read_bytes','send_bytes','recv_bytes'):
        try: values[str(p)]=int(p.read_text().strip())
        except (OSError,ValueError): pass
print(json.dumps(values))'''


# The launch plan of the running engine: argv and the transport env of PID 1 (the entrypoint execs
# the engine, so a shell wrapper in the pod spec does not hide the real flags).
PROC_PLAN = """import json,pathlib
args=pathlib.Path('/proc/1/cmdline').read_text().strip('\\0').split('\\0')
env=dict(x.split('=',1) for x in pathlib.Path('/proc/1/environ').read_text().strip('\\0').split('\\0') if '=' in x)
keep=('FI_PROVIDER','FI_EFA_USE_DEVICE_RDMA','FI_EFA_ENABLE_SHM_TRANSFER','SGLANG_DISAGGREGATION_NIXL_BACKEND','CUDA_VISIBLE_DEVICES',
      'VLLM_NIXL_SIDE_CHANNEL_HOST','VLLM_NIXL_SIDE_CHANNEL_PORT')
print(json.dumps(dict(args=args,env={k:v for k,v in env.items() if k in keep})))"""

INSTALLED = """import importlib.metadata as m,json
v={}
for n in ('sglang','vllm','nixl','nixl-cu13','nixl-cu12'):
    try: v[n]=m.version(n)
    except m.PackageNotFoundError: pass
print(json.dumps({'installed_versions':v}))"""


def snapshot(c, pods, container="engine"):
    return {p["metadata"]["name"]: json.loads(kubectl(c, "exec", p["metadata"]["name"], "-c", container, "--", "python3", "-c", COUNTERS, capture_output=True).stdout) for p in pods}


async def smoke(c, url, **api):
    tok = tokenizer(c["model_id"], c["model_revision"])
    shape = json.loads(Path("shape-b.json").read_text())
    shape["input_tokens"] = 1024
    import uuid
    ids = initial_prompt(tok, shape, "transport", uuid.uuid4().hex)
    async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
        return await stream_request(client, url, ids, 4, 310, **api)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.json")
    p.add_argument("--selector", help="Label selector of the engine pods; replaces --config")
    p.add_argument("--engine", choices=("sglang", "vllm"), default="sglang",
                   help="Engine of the --selector pods: which launch flags prove NIXL over LIBFABRIC")
    p.add_argument("--api", choices=APIS, help="Request format of the smoke request (default: sglang for SGLang, openai for vLLM)")
    p.add_argument("--served-model-name", help="Model name for the smoke request with --api openai")
    p.add_argument("--role-label", default="llm-d.ai/role",
                   help="Pod label holding prefill/decode (with --engine vllm, whose launch flags do not name the role)")
    p.add_argument("--container", help="Engine container name (with --selector; default: sglang or vllm, as --engine)")
    p.add_argument("--namespace", default="default", help="With --selector")
    p.add_argument("--context", help="kubectl context (with --selector; default: current)")
    p.add_argument("--model", help="Tokenizer for the smoke request: HF id or local path (with --selector)")
    p.add_argument("--revision", help="HF revision of --model (with --selector)")
    p.add_argument("--instance-type", help="Recorded in the result (with --selector)")
    p.add_argument("--counter-selector", help="Pods with hostNetwork that read the EFA counters of their node, "
                   "e.g. app=efa-counter-reader (efa-counter-reader.yaml). Needed when the engines run "
                   "on the pod network, where the kernel does not publish hw_counters (with --selector)")
    p.add_argument("--url", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bandwidth-gib-s", type=float, help="Measured GPU-buffer fabric bandwidth, never a datasheet peak")
    p.add_argument("--bandwidth-evidence", help="Path to the matching hardware microbenchmark transcript")
    a = p.parse_args()
    if a.selector:
        if not a.model:
            p.error("--selector needs --model for the smoke request")
        a.container = a.container or a.engine
        return selector_mode(a)
    c = read_config(a.config)
    if a.bandwidth_gib_s is not None and c.get('engine_profile') == 'v4-optional':
        p.error('The optional V4 cache layout needs separate byte accounting; the V2 MLA wire-time formula does not apply')
    pods = json.loads(kubectl(c, "get", "pods", "-l", "component=engine", "-o", "json", capture_output=True).stdout)["items"]
    packed = c.get('placement') == 'packed'
    assert len(pods) == 1 if packed else len(pods) >= 2
    if not packed:
        assert len({x["spec"]["nodeName"] for x in pods}) == len(pods), "Transfer must cross nodes"
    versions = {}
    launches = {}
    for pod in pods:
        engine = next(x for x in pod["spec"]["containers"] if x["name"] == "engine")
        plans = [{'args': engine.get('args', []), 'env': {x['name']: x.get('value') for x in engine['env']}}]
        if packed:
            code = "import json,pathlib; plans=json.load(open('/tmp/aim345-engine-plans.json')); print(json.dumps([dict(role=p['role'],args=pathlib.Path('/proc/%s/cmdline'%p['pid']).read_text().strip('\\0').split('\\0'),env=dict(x.split('=',1) for x in pathlib.Path('/proc/%s/environ'%p['pid']).read_text().strip('\\0').split('\\0') if x.startswith(('FI_PROVIDER=','SGLANG_DISAGGREGATION_NIXL_BACKEND=','CUDA_VISIBLE_DEVICES=')))) for p in plans]))"
            plans = json.loads(kubectl(c, 'exec', pod['metadata']['name'], '-c', 'engine', '--', 'python3', '-c', code, capture_output=True).stdout)
            assert {x['role'] for x in plans} == {'prefill', 'decode'}
        for plan in plans:
            args, env = plan['args'], plan['env']
            assert args[args.index("--disaggregation-transfer-backend") + 1] == "nixl"
            assert "--disaggregation-ib-device" not in args
            assert env["SGLANG_DISAGGREGATION_NIXL_BACKEND"] == "LIBFABRIC"
            assert env["FI_PROVIDER"] == "efa"
        launches[pod['metadata']['name']] = plans
        versions[pod["metadata"]["name"]] = json.loads(kubectl(c, "exec", pod["metadata"]["name"], "-c", "engine", "--", "python3", "-c", Path(__file__).with_name("verify_image.py").read_text(), capture_output=True).stdout)
    profiles = {v['engine_profile'] for v in versions.values()}
    expected = c.get('engine_profile', 'mainline')
    assert profiles == {expected}, f"Expected {expected}, observed {profiles}"
    before = snapshot(c, pods)
    response = asyncio.run(smoke(c, a.url))
    after = snapshot(c, pods)
    deltas = {pod: {key: after[pod][key] - value for key, value in values.items()} for pod, values in before.items()}
    rdma_bytes = sum(max(0, value) for values in deltas.values() for key, value in values.items() if key.endswith(("rdma_write_bytes", "rdma_read_bytes")))
    # Packed placement cannot reach the RDMA assertion: prefill and decode are processes on one node
    # and libfabric is free to complete the transfer over `shm`, leaving the EFA counters flat. Report
    # that outcome under its own status value instead of the same `VALIDATED` the cross-node path earns,
    # so a flat counter is not read as "KV transfer over EFA was verified".
    if not response["ok"]:
        status = "UNVALIDATED"
    elif packed:
        status = "VALIDATED-SELECTORS-ONLY"
    else:
        status = "VALIDATED" if rdma_bytes > 0 else "UNVALIDATED"
    result = {"instance_type": c["instance_type"], "evidence_scope": "mechanism-validation", "versions": versions, "engine_profile": expected, "pods": pods, "response": response, "before_bytes": before, "after_bytes": after, "delta_bytes": deltas,
              "status": status, "rdma_counter_delta_bytes": rdma_bytes,
              "launches": launches, "placement": c.get('placement', 'separate-nodes'),
              "cross_node_efa_status": "UNVALIDATED: co-located prefill/decode" if packed else ("VALIDATED positive path" if response['ok'] and rdma_bytes > 0 else "UNVALIDATED"),
              "rdma_counter_note": "Packed placement: a zero delta is the expected observation and shows libfabric selected a same-node provider. It is evidence about provider selection, not a transport failure." if packed else "Separate-node placement: a positive delta is required for VALIDATED.",
              "scope": "Positive configured path only. Shared-node counters include other traffic; inspect provider/GPU registration logs. This does not validate negative selector controls or GPUDirect absence of staging by itself."}
    if a.bandwidth_gib_s is not None:
        assert a.bandwidth_gib_s > 0 and a.bandwidth_evidence
        transcript = Path(a.bandwidth_evidence).read_text()
        # MLA logical cache, all layers. TP replication and protocol overhead are not included.
        import urllib.request
        cfg = json.load(urllib.request.urlopen(f"https://huggingface.co/{c['model_id']}/resolve/{c['model_revision']}/config.json"))
        logical_bytes = 1024 * cfg["num_hidden_layers"] * (cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]) * 2
        result["attribution"] = {"input_tokens": 1024, "logical_kv_bytes": logical_bytes, "bf16_bytes_per_element": 2, "measured_fabric_gib_per_s": a.bandwidth_gib_s, "ideal_wire_time_ms": logical_bytes / (a.bandwidth_gib_s * 1024**3) * 1000, "bandwidth_evidence": transcript, "qualification": "Lower-bound estimate; count all layers and tensor-parallel replication before attributing a residual to connection setup"}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "engine_profile": expected, "instance_type": c["instance_type"], "placement": result['placement'], "cross_node_efa_status": result['cross_node_efa_status'], "rdma_counter_delta_bytes": rdma_bytes, "rdma_counter_note": result["rdma_counter_note"], "file": str(out)}))
    if result["status"] not in ("VALIDATED", "VALIDATED-SELECTORS-ONLY"):
        raise SystemExit(1)

def selector_mode(a):
    """Same evidence as the config mode for engines this lab did not deploy. Placement is read from
    the pods: prefill and decode on one node count as VALIDATED only when libfabric's shm path is
    off (FI_EFA_ENABLE_SHM_TRANSFER=0) and the EFA counters moved, i.e. the KV went through the
    EFA device (loopback) rather than host shared memory."""
    c = {"context": a.context or kubectl_current_context(), "namespace": a.namespace,
         "model_id": a.model, "model_revision": a.revision, "instance_type": a.instance_type}
    pods = [x for x in json.loads(kubectl(c, "get", "pods", "-l", a.selector, "-o", "json", capture_output=True).stdout)["items"]
            if x["status"].get("phase") == "Running"]
    launches, versions, roles = {}, {}, {}
    for pod in pods:
        name = pod["metadata"]["name"]
        plan = json.loads(kubectl(c, "exec", name, "-c", a.container, "--", "python3", "-c", PROC_PLAN, capture_output=True).stdout)
        roles[name] = launch_role(a, pod, plan)
        launches[name] = [plan]
        # vLLM images: verify_image.py also reads the NIXL backend fallback from the installed source.
        probe = INSTALLED if a.engine == "sglang" else Path(__file__).with_name("verify_image.py").read_text()
        versions[name] = json.loads(kubectl(c, "exec", name, "-c", a.container, "--", "python3", "-c", probe, capture_output=True).stdout)
    assert {"prefill", "decode"} <= set(roles.values()), f"Need a running prefill and decode engine, found {roles}"
    nodes = {x["spec"]["nodeName"] for x in pods}
    placement = classify_placement(pods, roles)
    shm_off = all(p[0]["env"].get("FI_EFA_ENABLE_SHM_TRANSFER") == "0" for p in launches.values())
    # Counters are per EFA device and the kernel publishes them only in the host network namespace,
    # so with engines on the pod network they are read once per node from a hostNetwork reader pod.
    if a.counter_selector:
        readers = {x["spec"]["nodeName"]: x for x in json.loads(kubectl(c, "get", "pods", "-l", a.counter_selector, "-o", "json", capture_output=True).stdout)["items"]
                   if x["status"].get("phase") == "Running"}
        missing = sorted(nodes - readers.keys())
        assert not missing, f"No running counter reader on {missing}"
        counter_pods, counter_container = [readers[n] for n in sorted(nodes)], "reader"
    else:
        counter_pods, counter_container = pods, a.container
    before = snapshot(c, counter_pods, counter_container)
    assert any(before.values()), ("No EFA hw_counters visible in " + ", ".join(before) +
                                  "; engines on the pod network need --counter-selector")
    response = asyncio.run(smoke(c, a.url, **smoke_api(a)))
    after = snapshot(c, counter_pods, counter_container)
    deltas = {pod: {key: after[pod][key] - value for key, value in values.items()} for pod, values in before.items()}
    rdma_bytes = sum(max(0, value) for values in deltas.values() for key, value in values.items() if key.endswith(("rdma_write_bytes", "rdma_read_bytes")))
    if not response["ok"] or rdma_bytes <= 0:
        status = "UNVALIDATED"
    elif placement == "same-node" and not shm_off:
        # The counters may belong to other traffic; with shm on, the KV may not have used EFA.
        status = "VALIDATED-SELECTORS-ONLY"
    else:
        status = "VALIDATED"
    result = {"instance_type": a.instance_type, "evidence_scope": "mechanism-validation", "selector": a.selector, "engine": a.engine, "versions": versions,
              "roles": roles, "pods": pods, "response": response, "before_bytes": before, "after_bytes": after, "delta_bytes": deltas,
              "status": status, "rdma_counter_delta_bytes": rdma_bytes, "launches": launches, "placement": placement,
              "counters_read_from": sorted(before),
              "efa_shm_transfer_disabled": shm_off,
              "rdma_counter_note": ("Same node with libfabric shm off: a positive delta shows the KV transfer went through the EFA device (loopback)."
                                    if placement == "same-node" else "Separate-node placement: a positive delta is required for VALIDATED."),
              "scope": "Positive configured path only. Shared-node counters include other traffic; inspect provider/GPU registration logs."}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": status, "placement": placement, "efa_shm_transfer_disabled": shm_off, "roles": roles,
                      "rdma_counter_delta_bytes": rdma_bytes, "file": str(out)}))
    if status not in ("VALIDATED", "VALIDATED-SELECTORS-ONLY"):
        raise SystemExit(1)


def classify_placement(pods, roles):
    """same-node when any prefill engine shares a node with any decode engine: some KV transfers can
    then stay on one node (host shared memory unless libfabric's shm path is off), even if other
    engines sit on other nodes. separate-nodes only when the prefill and decode node sets are disjoint."""
    by_role = {}
    for pod in pods:
        by_role.setdefault(roles[pod["metadata"]["name"]], set()).add(pod["spec"]["nodeName"])
    return "same-node" if by_role.get("prefill", set()) & by_role.get("decode", set()) else "separate-nodes"


def launch_role(a, pod, plan):
    """The role of one running engine, after asserting its launch plan selects NIXL over LIBFABRIC on EFA.
    SGLang names the backend and the role in its flags and env; vLLM names the connector and the NIXL
    backend in --kv-transfer-config, and the role only in the pod label the router reads."""
    name, args, env = pod["metadata"]["name"], plan["args"], plan["env"]
    assert env.get("FI_PROVIDER") == "efa", (name, env)
    if a.engine == "sglang":
        assert args[args.index("--disaggregation-transfer-backend") + 1] == "nixl", (name, args)
        assert env.get("SGLANG_DISAGGREGATION_NIXL_BACKEND") == "LIBFABRIC", (name, env)
        return args[args.index("--disaggregation-mode") + 1]
    kv = vllm_kv_transfer_config(args)
    assert kv is not None, (name, "no --kv-transfer-config", args)
    assert kv.get("kv_connector") == "NixlConnector", (name, kv)
    assert (kv.get("kv_connector_extra_config") or {}).get("backends") == ["LIBFABRIC"], (name, kv)
    role = (pod["metadata"].get("labels") or {}).get(a.role_label)
    assert role in ("prefill", "decode"), (name, f"label {a.role_label}={role!r}")
    return role


def vllm_kv_transfer_config(args):
    """The parsed --kv-transfer-config of a vllm serve command line (either spelling), or None."""
    for i, arg in enumerate(args):
        if arg == "--kv-transfer-config" and i + 1 < len(args):
            return json.loads(args[i + 1])
        if arg.startswith("--kv-transfer-config="):
            return json.loads(arg.split("=", 1)[1])
    return None


def smoke_api(a):
    """stream_request keyword arguments of the smoke request."""
    api = a.api or ("sglang" if a.engine == "sglang" else "openai")
    if api == "sglang":
        return {}
    if not a.served_model_name:
        raise SystemExit("--api openai needs --served-model-name")
    return {"api": api, "model": a.served_model_name}


def kubectl_current_context():
    import subprocess
    return subprocess.run(["kubectl", "config", "current-context"], check=True, text=True, capture_output=True).stdout.strip()


if __name__ == "__main__":
    main()
