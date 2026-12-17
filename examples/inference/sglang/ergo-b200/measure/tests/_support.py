"""Shared helpers for the measure/ unit tests.

Not picked up by `python -m unittest discover` (it does not match test*.py),
so it is safe to import from the test modules.
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess


@contextlib.contextmanager
def patched_kubectl(module, fake):
    """Monkeypatch `module.kubectl = fake` for the duration of the block and
    always restore the original attribute afterwards, per the contract's
    Interface section ("snapshot.py and verify_transport.py do `from kube
    import kubectl, flag` and call the module-level name kubectl, so tests
    still replace snapshot.kubectl / verify_transport.kubectl and restore
    it")."""
    original = module.kubectl
    module.kubectl = fake
    try:
        yield
    finally:
        module.kubectl = original


def run_main(main, argv):
    """Call `main(argv)` in-process and normalize how it reports failure.

    A script's `main` may signal a CLI failure either by raising
    `SystemExit(status_or_message)` or by returning a non-zero int (with
    `if __name__ == "__main__": sys.exit(main())` at module scope making the
    two equivalent at the real command line). This helper tolerates both so
    tests do not depend on which style a given script uses, and always
    returns `(status, stdout_text, stderr_text)` with `status` a plain int
    (0 or 1) and `stderr_text` holding the failure message either way: text
    actually written to stderr, or -- when `main` raised `SystemExit` with a
    message instead of printing one -- that message itself.
    """
    out, err = io.StringIO(), io.StringIO()
    status = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = main(argv)
        if result:
            status = int(result)
    except SystemExit as exc:
        reason = exc.code
        if reason is None:
            status = 0
        elif isinstance(reason, int):
            status = reason
        else:
            status = 1
            if not err.getvalue():
                err.write(str(reason))
    return status, out.getvalue(), err.getvalue()


def pod(name, uid, node=None, role=None, phase="Running", containers=None, terminating=False,
        ready=True, no_ready_condition=False, http_port=None):
    """A pod as `kubectl get pods -o json` would report it.

    `terminating=True` sets `metadata.deletionTimestamp` (revision 2:
    snapshot.py's `terminating` field is "true when metadata.deletionTimestamp
    is set"). `ready` sets the pod's `Ready` condition (revision 3:
    snapshot.py's `ready` field is "true when its Ready condition is
    'True'"); `no_ready_condition=True` omits the condition entirely
    (covering the real-world case of a pod with no Ready condition at all
    yet, e.g. still scheduling), which must also read as not ready."""
    labels = {"component": role} if role else {}
    metadata = {"name": name, "uid": uid, "labels": labels}
    if terminating:
        metadata["deletionTimestamp"] = "2026-12-17T00:00:00Z"
    conditions = [] if no_ready_condition else [{"type": "Ready", "status": "True" if ready else "False"}]
    return {
        "metadata": metadata,
        "spec": {"nodeName": node, **({"containers": [{"name": "engine", "ports": [{"name": "http", "containerPort": http_port}]}]}
                                       if http_port else {})},
        "status": {
            "phase": phase,
            "containerStatuses": [
                {"name": cname, "restartCount": count} for cname, count in (containers or {}).items()
            ],
            "conditions": conditions,
        },
    }


def pods_list(*pods):
    return {"kind": "PodList", "items": list(pods)}


def node_obj(name, region=None):
    labels = {"topology.kubernetes.io/region": region} if region is not None else {}
    return {"kind": "Node", "metadata": {"name": name, "labels": labels}}


def node_list(*nodes):
    return {"kind": "List", "items": list(nodes)}


def deployment(name, args, image="router:latest"):
    return {
        "metadata": {"name": name},
        "spec": {"template": {"spec": {"containers": [{"image": image, "args": args}]}}},
    }


def deployments_list(*deployments):
    return {"kind": "DeploymentList", "items": list(deployments)}


class SnapshotKubectl:
    """A fake `kubectl(*args)` for `snapshot.kubectl`.

    `take` makes three kinds of call: a pod listing (engine pods by
    `--pod-selector`, and -- revision 2 -- router pods by
    `--router-selector`, both `get pods -l <selector>`), a node lookup
    (`get node N1 N2 ...`), and a Deployment lookup (`get deployment -l
    <router-selector>`). Pod listings are told apart only by which selector
    string appears in the call's args, so `pods_by_selector` must have one
    entry per selector actually used (engine and router).
    """

    def __init__(self, pods_by_selector, node_response, deployment_response, metrics_by_pod=None):
        self.pods_by_selector = pods_by_selector
        # `get --raw .../pods/<name>:<port>/proxy/metrics`: the text to return, or an exception to raise.
        self.metrics_by_pod = metrics_by_pod or {}
        self.node_response = node_response
        self.deployment_response = deployment_response
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        if "--raw" in args:
            path = args[args.index("--raw") + 1]
            name = path.split("/pods/", 1)[1].split(":", 1)[0]
            value = self.metrics_by_pod.get(name, subprocess.CalledProcessError(1, ["kubectl"], stderr="not found"))
            if isinstance(value, BaseException):
                raise value
            return value
        if "get" in args and ("pods" in args or "po" in args):
            for selector, doc in self.pods_by_selector.items():
                if selector in args:
                    return json.dumps(doc)
            raise AssertionError(f"SnapshotKubectl: no canned pods response matches {args!r}")
        if "node" in args:
            value = self.node_response
            if isinstance(value, BaseException) or (isinstance(value, type) and issubclass(value, BaseException)):
                raise value
            return json.dumps(value)
        if any(tok in args for tok in ("deployment", "deployments", "deploy")):
            return json.dumps(self.deployment_response)
        raise AssertionError(f"SnapshotKubectl: unhandled kubectl call {args!r}")


class FakeKubectl:
    """A stateful fake for `verify_transport.kubectl`, tolerant of whichever
    exact call shape the implementation uses.

    - A `get ... pods ...` call is matched by a selector token appearing
      anywhere in its args, and answered from `pods_by_selector`.
    - An `exec <pod> ...` call is answered by popping the next canned
      response off `exec_responses[pod]` (a list consumed in call order, so
      the same pod can be exec'd more than once with different answers in
      a row, e.g. the launch-plan probe then the installed-versions probe).
    - Any call that mentions a pod listed in `gone_pods` raises
      `subprocess.CalledProcessError`, regardless of whether that call is an
      `exec` or a liveness `get`, modelling "this pod no longer exists" at
      whichever point the implementation chooses to notice it. `gone_pods`
      may be an iterable of names (returncode defaults to 1) or a
      `{name: returncode}` mapping, so a test can pin the exact returncode
      a reason string must echo.
    """

    def __init__(self, pods_by_selector=None, exec_responses=None, gone_pods=None):
        self.pods_by_selector = pods_by_selector or {}
        self.exec_responses = {k: list(v) for k, v in (exec_responses or {}).items()}
        if gone_pods is None:
            gone_pods = {}
        elif not isinstance(gone_pods, dict):
            gone_pods = {name: 1 for name in gone_pods}
        self.gone_pods = gone_pods
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        for name, returncode in self.gone_pods.items():
            if name in args:
                raise subprocess.CalledProcessError(returncode, ["kubectl", *args], stderr=f'pods "{name}" not found')
        if "get" in args and ("pods" in args or "po" in args):
            for selector, doc in self.pods_by_selector.items():
                if selector in args:
                    return json.dumps(doc)
            raise AssertionError(f"FakeKubectl: no canned pods response matches {args!r}")
        if "exec" in args:
            pod = args[args.index("exec") + 1]
            queue = self.exec_responses.get(pod)
            if not queue:
                raise AssertionError(f"FakeKubectl: no exec response queued for pod {pod!r} in {args!r}")
            return json.dumps(queue.pop(0))
        raise AssertionError(f"FakeKubectl: unhandled kubectl call {args!r}")
