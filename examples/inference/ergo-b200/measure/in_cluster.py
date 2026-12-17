#!/usr/bin/env python3
"""Driver of the in-cluster harness Job (harness-job.yaml).

Runs, in order and from this directory: verify_transport.py --selector (only when
VERIFY_SELECTOR is set; VERIFY_ARGS adds its arguments, such as --engine vllm --served-model-name
<name> for vLLM engines), the traffic generator, and ramp.py against ROUTER_URL. Every value comes
from the environment the Job sets. Each step's command, exit status and duration go to
<results>/harness.json; the exit status is non-zero when any step failed. A failed transport check
does not stop the ramp, so one Job still measures the stack, but the Job reports the failure.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

GENERATORS = ("generate_agentic.py", "generate_long_context.py")
# ramp.py arguments the driver sets itself; RAMP_ARGS must not repeat them.
DRIVER_ARGS = ("--traffic", "--url", "--output")
# verify_transport.py arguments the driver sets itself; VERIFY_ARGS must not repeat them.
VERIFY_DRIVER_ARGS = ("--selector", "--namespace", "--context", "--url", "--model", "--revision", "--counter-selector", "--instance-type", "--output")
SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


class SettingsError(ValueError):
    pass


def settings(env):
    """The Job's settings, checked before anything runs."""
    s = {k: env.get(k, "") for k in ("ROUTER_URL", "TOKENIZER_MODEL", "TOKENIZER_REVISION", "GENERATOR", "RAMP_ARGS",
                                     "VERIFY_SELECTOR", "VERIFY_ARGS", "COUNTER_SELECTOR", "INSTANCE_TYPE", "POD_NAMESPACE", "KUBECTL_VERSION", "KUBECTL_SHA256")}
    for k in ("ROUTER_URL", "TOKENIZER_MODEL", "GENERATOR", "RAMP_ARGS"):
        if not s[k]:
            raise SettingsError(f"{k} is empty")
    if not s["ROUTER_URL"].startswith(("http://", "https://")):
        raise SettingsError(f"ROUTER_URL must be an http(s) base URL, got {s['ROUTER_URL']!r}")
    if s["GENERATOR"] not in GENERATORS:
        raise SettingsError(f"GENERATOR must be one of {', '.join(GENERATORS)}, got {s['GENERATOR']!r}")
    s["ramp_args"] = shlex.split(s["RAMP_ARGS"])
    repeated = [x for x in s["ramp_args"] if x.split("=", 1)[0] in DRIVER_ARGS]
    if repeated:
        raise SettingsError(f"RAMP_ARGS must not set {', '.join(repeated)}; the driver sets them")
    for k in ("COUNTER_SELECTOR", "VERIFY_ARGS"):
        if s[k] and not s["VERIFY_SELECTOR"]:
            raise SettingsError(f"{k} is only used with VERIFY_SELECTOR")
    s["verify_args"] = shlex.split(s["VERIFY_ARGS"])
    repeated = [x for x in s["verify_args"] if x.split("=", 1)[0] in VERIFY_DRIVER_ARGS]
    if repeated:
        raise SettingsError(f"VERIFY_ARGS must not set {', '.join(repeated)}; the driver sets them")
    if s["VERIFY_SELECTOR"]:
        for k in ("POD_NAMESPACE", "KUBECTL_VERSION", "KUBECTL_SHA256"):
            if not s[k]:
                raise SettingsError(f"{k} is empty; VERIFY_SELECTOR needs it")
    # A local tokenizer directory has no Hugging Face revision; the results record "local".
    s["revision"] = s["TOKENIZER_REVISION"] or "local"
    return s


def plan(s, results, python=sys.executable):
    """The steps in order: (name, argv, stdout file or None)."""
    steps = []
    if s["VERIFY_SELECTOR"]:
        steps.append(("verify-transport", [python, "verify_transport.py", "--selector", s["VERIFY_SELECTOR"],
                                           "--namespace", s["POD_NAMESPACE"], "--context", "in-cluster", "--url", s["ROUTER_URL"],
                                           "--model", s["TOKENIZER_MODEL"], "--revision", s["revision"],
                                           *(["--counter-selector", s["COUNTER_SELECTOR"]] if s["COUNTER_SELECTOR"] else []),
                                           *(["--instance-type", s["INSTANCE_TYPE"]] if s["INSTANCE_TYPE"] else []),
                                           *s["verify_args"],
                                           "--output", str(Path(results) / "verify-transport.json")], None))
    steps.append(("traffic", [python, s["GENERATOR"], "--output", str(Path(results) / "traffic.json"),
                              "--model", s["TOKENIZER_MODEL"], "--revision", s["revision"]], None))
    steps.append(("ramp", [python, "ramp.py", "--traffic", str(Path(results) / "traffic.json"), "--url", s["ROUTER_URL"],
                           "--output", str(results), *s["ramp_args"]], Path(results) / "ramp-summary.jsonl"))
    return steps


def kubeconfig(namespace, path, service_account=SERVICE_ACCOUNT):
    """A kubeconfig for the pod's own ServiceAccount. The token is read from its projected file at each
    call (tokenFile), so a rotated token is picked up."""
    doc = {"apiVersion": "v1", "kind": "Config", "current-context": "in-cluster",
           "clusters": [{"name": "in-cluster", "cluster": {"server": "https://kubernetes.default.svc",
                                                            "certificate-authority": str(service_account / "ca.crt")}}],
           "users": [{"name": "sa", "user": {"tokenFile": str(service_account / "token")}}],
           "contexts": [{"name": "in-cluster", "context": {"cluster": "in-cluster", "user": "sa", "namespace": namespace}}]}
    Path(path).write_text(json.dumps(doc))
    return path


def fetch_kubectl(version, sha256, target, opener=urllib.request.urlopen):
    """Download kubectl and refuse it unless its SHA-256 is the pinned one."""
    data = opener(f"https://dl.k8s.io/release/{version}/bin/linux/amd64/kubectl").read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"kubectl {version} has SHA-256 {digest}, expected {sha256}")
    Path(target).write_bytes(data)
    os.chmod(target, 0o755)
    return target


def run(steps, results, runner=subprocess.run):
    """Run the steps; stop at the first failure except the transport check. Returns the record."""
    record = {"steps": [], "ok": True}
    for name, argv, stdout in steps:
        started = time.time()
        if stdout is None:
            rc = runner(argv).returncode
        else:
            # The ramp's per-rate summary lines are kept in a file and still shown in the Job log.
            with open(stdout, "w") as f:
                proc = runner(argv, stdout=subprocess.PIPE, text=True)
                f.write(proc.stdout or "")
            sys.stdout.write(proc.stdout or "")
            rc = proc.returncode
        record["steps"].append({"name": name, "argv": argv, "returncode": rc, "seconds": round(time.time() - started, 3)})
        print(f"[harness] {name} exited {rc}", flush=True)
        if rc != 0:
            record["ok"] = False
            if name != "verify-transport":
                break
    (Path(results) / "harness.json").write_text(json.dumps(record, indent=2))
    return record


def main(argv=None, env=os.environ):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="/results", help="Directory the results go to")
    p.add_argument("--bin", default="/usr/local/bin", help="Where kubectl is installed (with VERIFY_SELECTOR)")
    a = p.parse_args(argv)
    try:
        s = settings(env)
    except SettingsError as exc:
        p.error(str(exc))
    Path(a.results).mkdir(parents=True, exist_ok=True)
    if s["VERIFY_SELECTOR"]:
        fetch_kubectl(s["KUBECTL_VERSION"], s["KUBECTL_SHA256"], Path(a.bin) / "kubectl")
        os.environ["KUBECONFIG"] = str(kubeconfig(s["POD_NAMESPACE"], Path(tempfile.gettempdir()) / "in-cluster-kubeconfig.json"))
    record = run(plan(s, a.results), a.results)
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
