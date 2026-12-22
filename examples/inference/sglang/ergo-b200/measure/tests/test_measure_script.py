"""tests/test_measure_script.py: integration tests for 4.measure.sh under
bash, with a stub `kubectl`, `envsubst` and `sleep` on PATH and the real
python3 -- so the real snapshot.py / verify_transport.py / postprocess.py
/ verdict.py in measure/ run for real here, and themselves go through the
stub kubectl via kube.py. Covers the run lock (its id includes a
timestamp; the trap that tears it down reads the holder with
`--ignore-not-found` and handles an unreadable read), the run timeout
floor, and the DONE wait, which counts consecutive unanswered
Job-existence polls.

"The script lives at ../4.measure.sh relative to measure/": these tests
locate both the script and measure/ from this file's own path, so they do
not depend on the test runner's cwd.

Stub design: `kubectl` and `envsubst` are small python3 scripts written to
a temporary bin/ directory and put first on PATH. `kubectl` logs every
call's argv (one JSON line each) to a file so a test can assert which
calls did or did not happen (e.g. "was the lock deleted?"), and answers
each call from environment variables / fixture files set up per test,
built from the pod/deployment/node JSON shapes already established in
_support.py. `envsubst` does the same restricted substitution the real
tool does: only the `${NAME}` placeholders named in its first argument are
replaced from the environment; anything else is left untouched. Neither
stub ever reads real stdin outside the calls that are genuinely fed by
an internal pipe in the script (the lock manifest into `kubectl create -f
-`, and the Job or counter reader manifest into `kubectl apply -f -`), so
no call can hang waiting for input that never arrives.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._support import deployment, deployments_list, node_obj, pod, pods_list

TESTS_DIR = Path(__file__).resolve().parent
MEASURE_DIR = TESTS_DIR.parent          # .../measure
SCRIPT = MEASURE_DIR.parent / "4.measure.sh"   # .../4.measure.sh, one level up

REQUIRED_ENV = {
    "INSTANCE_TYPE": "p6-b300",
    "NVME_HOST_PATH": "/mnt/nvme",
    "MODEL_NAME": "stub-model",
    "SERVED_MODEL_NAME": "stub-model",
}

# The only variables the subprocess inherits from this process's own
# environment; everything else (MEASURE_*, RUN_NAME, RESULTS_DIR, TRACE,
# ...) comes only from REQUIRED_ENV, the dict below and run_script's own
# MEASURE_RATES/MEASURE_DURATION_S/MEASURE_TIMEOUT_S/extra_env, so a
# result never depends on what the caller's shell happens to export.
INHERITED_ENV = ("PATH", "HOME", "LANG")

ENGINE_PODS = pods_list(
    pod("engine-0", "uid-engine-0", node="node-1", role="agg", phase="Running",
        containers={"main": 0}, terminating=False, ready=True)
)
ROUTER_PODS = pods_list(
    pod("router-0", "uid-router-0", node="node-1", phase="Running",
        containers={"router": 0}, terminating=False, ready=True)
)
# Empty container args -> snapshot.py's documented defaults apply
# (stream_idle_timeout_s=180, cb_cool_down_s=30), which this file's own
# "need" computation below assumes.
ROUTER_DEPLOYMENT = deployments_list(deployment("ergo-b200-router", args=[], image="router:stub"))
NODE = node_obj("node-1", region="us-east-1")  # kubectl returns a bare Node for a single name

# A PD-shaped layout (role set {"prefill", "decode"}), for the "dies
# after the EFA counter DaemonSet was applied" scenario. The counter
# reader pod exists (so verify_transport.py's baseline gets as far as
# reading it) but the stub kubectl's `exec` always fails (see "13." below),
# so the counter read -- and so baseline -- fails deterministically,
# without this file needing to guess verify_transport.py's own exact
# validation order.
PD_ENGINE_PODS = pods_list(
    pod("prefill-0", "uid-prefill-0", node="node-1", role="prefill", phase="Running",
        containers={"main": 0}, terminating=False, ready=True),
    pod("decode-0", "uid-decode-0", node="node-2", role="decode", phase="Running",
        containers={"main": 0}, terminating=False, ready=True),
)
COUNTER_PODS = pods_list(
    pod("counter-0", "uid-counter-0", node="node-1", phase="Running",
        containers={"reader": 0}, terminating=False, ready=True)
)

IDLE_TIMEOUT_S = 180
CB_WAIT_S = 30

STUB_SLEEP = r'''#!/usr/bin/env python3
"""Stub sleep: returns at once regardless of its arguments, so a test that
drives many polling iterations (e.g. 20 consecutive unanswered Job-
existence polls, each normally followed by `sleep 15`) does not actually
wait."""
import sys
sys.exit(0)
'''

STUB_KUBECTL = r'''#!/usr/bin/env python3
"""Stub kubectl for test_measure_script.py: logs argv, answers from env."""
import json
import os
import sys


def log(argv):
    path = os.environ.get("STUB_KUBECTL_LOG")
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps({"argv": argv}) + "\n")


def value_after(rest, flag):
    for i, tok in enumerate(rest):
        if tok == flag and i + 1 < len(rest):
            return rest[i + 1]
    return None


def cat(path_env, default="{}"):
    path = os.environ.get(path_env)
    if path and os.path.exists(path):
        sys.stdout.write(open(path).read())
    else:
        sys.stdout.write(default)


def poll_count():
    """Advances and returns a 1-indexed counter persisted across this
    stub's separate process invocations, one per DONE-wait loop
    iteration."""
    path = os.environ.get("STUB_JOB_POLL_COUNTER_FILE")
    n = 0
    if path and os.path.exists(path):
        n = int(open(path).read().strip() or "0")
    n += 1
    if path:
        with open(path, "w") as f:
            f.write(str(n))
    return n


def main():
    argv = sys.argv[1:]
    log(argv)
    rest = argv[2:] if argv[:1] == ["-n"] else argv[:]

    # 1. The lock ConfigMap, created by piping its manifest on stdin.
    if "create" in rest and "-f" in rest and "-" in rest:
        body = sys.stdin.read()
        if "ergo-harness-lock" in body:
            mode = os.environ.get("LOCK_CREATE_MODE", "ok")
            if mode == "already_exists":
                # Real `kubectl create -f -` wording, observed live: carries
                # the "AlreadyExists" token.
                sys.stderr.write('Error from server (AlreadyExists): error when creating "STDIN": configmaps "ergo-harness-lock" already exists\n')
                return 1
            if mode == "already_exists_lowercase":
                # Real `kubectl create configmap ...` wording, observed
                # live: no "AlreadyExists" token at all, only the lowercase
                # phrase -- this is exactly why the script's case pattern
                # is `*AlreadyExists*|*"already exists"*`, not just the
                # first alternative.
                sys.stderr.write('error: failed to create configmap: configmaps "ergo-harness-lock" already exists\n')
                return 1
            if mode == "forbidden":
                sys.stderr.write('Error from server (Forbidden): configmaps is forbidden: User "stub" cannot create resource "configmaps"\n')
                return 1
            holder = started = ""
            for line in body.splitlines():
                line = line.strip()
                if line.startswith("holder:"):
                    holder = line.split(":", 1)[1].strip().strip('"')
                elif line.startswith("started:"):
                    started = line.split(":", 1)[1].strip().strip('"')
            state_path = os.environ.get("STUB_LOCK_STATE")
            if state_path:
                with open(state_path, "w") as f:
                    json.dump({"holder": holder, "started": started}, f)
            if mode == "interrupted":
                # The create reached the API server and the object now
                # exists (the state above reflects it), but the client
                # never saw a successful response -- some other,
                # non-AlreadyExists error. The script's case statement
                # must fall to its `*)` branch and die() on this text, yet
                # the trap must still find and release this run's own lock.
                sys.stderr.write("Error from server: etcdserver: request timed out\n")
                return 1
            return 0
        return 0

    # 2. Reading the lock ConfigMap back (holder only, or "holder since started").
    if "configmap" in rest and "ergo-harness-lock" in rest and "get" in rest:
        if os.environ.get("STUB_LOCK_GET_FAIL") == "1":
            sys.stderr.write("Error from server: etcdserver: request timed out\n")
            return 1
        state_path = os.environ.get("STUB_LOCK_STATE")
        state = {}
        if state_path and os.path.exists(state_path):
            state = json.load(open(state_path))
        holder = os.environ.get("STUB_LOCK_HOLDER_OVERRIDE") or state.get("holder", "")
        started = state.get("started", "")
        jsonpath = value_after(rest, "-o") or ""
        if "since" in jsonpath:
            sys.stdout.write(f"{holder} since {started}")
        else:
            sys.stdout.write(holder)
        return 0

    # 3. Deleting the lock ConfigMap (already logged above; just succeed).
    if "configmap" in rest and "ergo-harness-lock" in rest and "delete" in rest:
        return 0

    # 4. Is another Job of this harness already active?
    if "job" in rest and "get" in rest and "-l" in rest and "app=ergo-harness" in rest:
        sys.stdout.write(os.environ.get("STUB_ACTIVE_JOB", ""))
        return 0

    # 5. Readiness of the engine/router Deployments before the run.
    if "rollout" in rest and "status" in rest:
        return 0

    # 6. snapshot.py / verify_transport.py's own pod, deployment and node reads.
    if "pods" in rest and "get" in rest:
        if "app=ergo-b200-router" in rest:
            cat("STUB_ROUTER_PODS_FILE")
        elif "app=efa-counter-reader" in rest:
            cat("STUB_COUNTER_PODS_FILE")
        else:
            cat("STUB_ENGINE_PODS_FILE")
        return 0
    if "deployment" in rest and "get" in rest:
        cat("STUB_ROUTER_DEPLOYMENT_FILE")
        return 0
    if "node" in rest and "get" in rest:
        cat("STUB_NODE_FILE")
        return 0

    # 7. The Job's own pod: has it started, what is its name, and its phase,
    #    asked by label or by the name answered here.
    if "pod" in rest and "get" in rest and (
            any(tok.startswith("job-name=") for tok in rest) or "stub-job-pod" in rest):
        jsonpath = value_after(rest, "-o") or ""
        if "metadata.name" in jsonpath:
            sys.stdout.write("stub-job-pod")
        elif "status.phase" in jsonpath:
            sys.stdout.write(os.environ.get("STUB_JOB_POD_PHASE", "Running"))
        return 0

    # 8. The ergo-harness ConfigMap (router_probe.py mount).
    if "configmap" in rest and "ergo-harness" in rest:
        if "create" in rest and os.environ.get("STUB_HARNESS_CONFIGMAP_CREATE_FAIL") == "1":
            # A bare kubectl failure with no `|| die` around it in the
            # script: under `set -e` this must abort the run right here,
            # with no die() message and no verdict -- only the EXIT trap's
            # own safety net turns this into exit status 2.
            sys.stderr.write('Error from server: configmaps "ergo-harness" could not be created\n')
            return 1
        return 0

    # 9. Applying the Job (or, on a PD layout, the counter reader DaemonSet).
    # Both are piped in through `-f -`; read the manifest as the real kubectl does, or the writer
    # on the other side of the pipe can die of a broken pipe depending on timing.
    if "apply" in rest:
        if "-" in rest:
            sys.stdin.read()
        return 0

    # 10. Cleanup deletes (Job, DaemonSet) -- always tolerated.
    if "delete" in rest and ("job" in rest or "daemonset" in rest):
        return 0

    # 11. The DONE-wait loop's existence/failed checks for the run's own Job.
    if "job" in rest and "get" in rest:
        if "-o" in rest and value_after(rest, "-o") == "name":
            if os.environ.get("STUB_JOB_UNANSWERED_INTERMITTENT") == "1":
                # A fixed, non-consecutive schedule: unreadable on polls
                # 1-15 and 17-31, readable on poll 16 (which must reset
                # the streak) and from poll 32 on (where the log then
                # shows DONE) -- the max consecutive run is 15, never 20.
                n = poll_count()
                if n <= 15 or 17 <= n <= 31:
                    sys.stderr.write("Error from server: etcdserver: request timed out\n")
                    return 1
                sys.stdout.write(f"job.batch/{os.environ.get('RUN_NAME', 'stub-run')}")
                return 0
            if os.environ.get("STUB_JOB_EXISTS_UNREADABLE") == "1":
                # The API server itself cannot answer this poll (not "the
                # Job is gone" -- the call fails outright).
                sys.stderr.write("Error from server: etcdserver: request timed out\n")
                return 1
            exists = os.environ.get("STUB_JOB_EXISTS", "1") == "1"
            sys.stdout.write(f"job.batch/{os.environ.get('RUN_NAME', 'stub-run')}" if exists else "")
        else:
            sys.stdout.write(os.environ.get("STUB_JOB_FAILED", ""))
        return 0

    # 12. The Job's log.
    if "logs" in rest:
        if os.environ.get("STUB_JOB_UNANSWERED_INTERMITTENT") == "1":
            # The same poll counter the "name" query above already
            # advanced this iteration: DONE appears only once polling has
            # reached the readable tail (poll 32 on).
            path = os.environ.get("STUB_JOB_POLL_COUNTER_FILE")
            n = int(open(path).read().strip()) if path and os.path.exists(path) else 0
            sys.stdout.write("[aiperf-job] DONE rc=0\n" if n >= 32 else "")
            return 0
        sys.stdout.write(os.environ.get("STUB_JOB_LOG", ""))
        return 0

    # 13. The results copy -- never exercised by these tests; fail harmlessly.
    if "exec" in rest:
        return 1

    sys.stderr.write(f"stub kubectl: unhandled call {argv!r}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
'''

STUB_ENVSUBST = r'''#!/usr/bin/env python3
"""Stub envsubst: substitutes only the ${NAME} placeholders named in argv[1]
(the real tool's "restricted variable list" form), from the environment;
every other ${...} placeholder is left untouched."""
import os
import re
import sys

names = set(re.findall(r"\$\{(\w+)\}", sys.argv[1])) if len(sys.argv) > 1 else None
text = sys.stdin.read()


def repl(m):
    name = m.group(1)
    if names is None or name in names:
        return os.environ.get(name, "")
    return m.group(0)


sys.stdout.write(re.sub(r"\$\{(\w+)\}", repl, text))
'''


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


class MeasureScriptHarness(unittest.TestCase):
    """Base class: sets up a stub kubectl/envsubst on PATH, a results
    directory and a kubectl call log, then runs 4.measure.sh under bash.
    Not itself a test case with test_ methods."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        bindir = root / "bin"
        bindir.mkdir()
        _write_executable(bindir / "kubectl", STUB_KUBECTL)
        _write_executable(bindir / "envsubst", STUB_ENVSUBST)
        _write_executable(bindir / "sleep", STUB_SLEEP)

        self.kubectl_log = root / "kubectl.log"
        self.lock_state = root / "lock-state.json"
        self.poll_counter = root / "poll-counter.txt"
        self.results_dir = root / "results"
        fixtures = root / "fixtures"
        fixtures.mkdir()
        (fixtures / "engine-pods.json").write_text(json.dumps(ENGINE_PODS))
        (fixtures / "router-pods.json").write_text(json.dumps(ROUTER_PODS))
        (fixtures / "router-deployment.json").write_text(json.dumps(ROUTER_DEPLOYMENT))
        (fixtures / "node.json").write_text(json.dumps(NODE))
        (fixtures / "pd-engine-pods.json").write_text(json.dumps(PD_ENGINE_PODS))
        (fixtures / "counter-pods.json").write_text(json.dumps(COUNTER_PODS))
        self.pd_engine_pods_file = str(fixtures / "pd-engine-pods.json")
        self.counter_pods_file = str(fixtures / "counter-pods.json")

        self.env = {k: os.environ[k] for k in INHERITED_ENV if k in os.environ}
        self.env["PATH"] = f"{bindir}:{self.env.get('PATH', '')}"
        self.env.update(REQUIRED_ENV)
        self.env.update({
            "NAMESPACE": "test-ns",  # skips `kubectl config view --minify` entirely
            "RUN_NAME": "stub-run",
            "RESULTS_DIR": str(self.results_dir),
            "STUB_KUBECTL_LOG": str(self.kubectl_log),
            "STUB_LOCK_STATE": str(self.lock_state),
            "STUB_JOB_POLL_COUNTER_FILE": str(self.poll_counter),
            "STUB_ENGINE_PODS_FILE": str(fixtures / "engine-pods.json"),
            "STUB_ROUTER_PODS_FILE": str(fixtures / "router-pods.json"),
            "STUB_ROUTER_DEPLOYMENT_FILE": str(fixtures / "router-deployment.json"),
            "STUB_NODE_FILE": str(fixtures / "node.json"),
        })

    def run_script(self, mode="smoke", rates="1", duration_s="30", timeout_s=None, extra_env=None):
        env = dict(self.env)
        env["MEASURE_RATES"] = rates
        env["MEASURE_DURATION_S"] = duration_s
        if timeout_s is not None:
            env["MEASURE_TIMEOUT_S"] = str(timeout_s)
        if extra_env:
            env.update(extra_env)
        result = subprocess.run(
            ["bash", str(SCRIPT), mode],
            env=env, cwd=str(MEASURE_DIR), capture_output=True, text=True,
            stdin=subprocess.DEVNULL, timeout=60,
        )
        return result

    def kubectl_calls(self):
        if not self.kubectl_log.exists():
            return []
        return [json.loads(line)["argv"] for line in self.kubectl_log.read_text().splitlines() if line.strip()]

    def was_called(self, *tokens):
        return any(all(tok in call for tok in tokens) for call in self.kubectl_calls())


class EmptyRateListTests(MeasureScriptHarness):
    """A rate list with no item (any whitespace) is refused, and input
    errors like this one exit 2. No kubectl call happens at all here
    (NAMESPACE is preset), so this also proves the refusal happens before
    any cluster access."""

    def test_a_whitespace_only_rate_list_is_refused_before_any_kubectl_call(self):
        result = self.run_script(rates="   ")
        self.assertEqual(result.returncode, 2)
        self.assertIn("MEASURE_RATES names no rate", result.stderr)
        self.assertEqual(self.kubectl_calls(), [], "must not touch the cluster at all")


class TimeoutBelowFloorTests(MeasureScriptHarness):
    """4.measure.sh refuses a MEASURE_TIMEOUT_S below the floor it
    computes: rates x (duration + idle + 60 + breaker + 120) +
    ROUTER_WAIT_S + 300, the 120 being AIPerf's own start, dataset, warmup
    and export time per rate. With defaults (idle=180, breaker=30,
    ROUTER_WAIT_S=600) and 1 rate for 30 s, the floor is 1*(30+180+60+30+
    120)+600+300 = 1320 s."""

    def test_a_timeout_below_the_computed_floor_is_refused_with_the_floor_named(self):
        result = self.run_script(rates="1", duration_s="30", timeout_s=1000)
        self.assertEqual(result.returncode, 2)
        self.assertIn("MEASURE_TIMEOUT_S=1000 is below the 1320 s these rates can take", result.stderr)
        # Reaching this point needed a successful snapshot.py take, so the
        # engine/router pod and deployment reads must all have happened.
        self.assertTrue(self.was_called("get", "pods", "app=ergo-b200"))
        self.assertTrue(self.was_called("get", "pods", "app=ergo-b200-router"))
        self.assertTrue(self.was_called("get", "deployment", "app=ergo-b200-router"))

    def test_a_timeout_at_or_above_the_floor_is_accepted_and_the_run_proceeds_past_the_check(self):
        # Not a full happy-path run (no further stub responses are wired
        # up for the Job/apply phase here); proves only that the floor
        # check itself passes and the script moves on to create the run's
        # output directory, rather than dying with the floor message.
        result = self.run_script(rates="1", duration_s="30", timeout_s=1320, extra_env={"STUB_JOB_LOG": "[aiperf-job] ABORT ok\n"})
        self.assertNotIn("is below the", result.stderr)


class LockHeldByAnotherRunTests(MeasureScriptHarness):
    """An AlreadyExists on the run lock's creation is refused, and the
    message names the existing holder and started time and the delete
    command needed to clear it."""

    def test_an_existing_lock_is_refused_naming_the_holder_and_the_delete_command(self):
        result = self.run_script(extra_env={
            "LOCK_CREATE_MODE": "already_exists",
            "STUB_LOCK_HOLDER_OVERRIDE": "other-host-42",
        })
        self.assertEqual(result.returncode, 2)
        self.assertIn("another ./4.measure.sh is running in test-ns", result.stderr)
        self.assertIn("other-host-42", result.stderr)
        self.assertIn("kubectl -n test-ns delete configmap ergo-harness-lock", result.stderr)
        # Refused before ever reading the cluster layout.
        self.assertFalse(self.was_called("get", "pods"))

    def test_an_existing_lock_with_only_the_lowercase_wording_is_also_refused(self):
        # The script's case pattern is `*AlreadyExists*|*"already exists"*`
        # for a reason: live kubectl wording differs by command shape.
        # `kubectl create -f -` carries the "AlreadyExists" token (covered
        # above); `kubectl create configmap` does not, only the lowercase
        # phrase. A message with ONLY the lowercase phrase must still be
        # recognised -- this is the second alternative's own test, not
        # just a restatement of the first.
        result = self.run_script(extra_env={
            "LOCK_CREATE_MODE": "already_exists_lowercase",
            "STUB_LOCK_HOLDER_OVERRIDE": "other-host-77",
        })
        self.assertEqual(result.returncode, 2)
        self.assertIn("another ./4.measure.sh is running in test-ns", result.stderr)
        self.assertIn("other-host-77", result.stderr)
        self.assertIn("kubectl -n test-ns delete configmap ergo-harness-lock", result.stderr)
        self.assertFalse(self.was_called("get", "pods"))


class LockCreateForbiddenTests(MeasureScriptHarness):
    """Any other error creating the run lock is exit 2 with kubectl's own
    message -- distinct from the AlreadyExists case, this is some other
    create failure (e.g. an RBAC denial), and the die message must carry
    kubectl's own text, not a holder/started guess."""

    def test_a_non_already_exists_create_failure_is_refused_with_kubectls_own_message(self):
        result = self.run_script(extra_env={"LOCK_CREATE_MODE": "forbidden"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("could not create the run lock", result.stderr)
        self.assertIn("Forbidden", result.stderr)
        self.assertNotIn("another ./4.measure.sh is running", result.stderr, "must not be mistaken for the AlreadyExists case")


class JobAbortTests(MeasureScriptHarness):
    """`[aiperf-job] ABORT` in the Job log is exit 2 with the Job's
    reason, no verdict. The reason text must survive into the die message
    verbatim."""

    def test_an_abort_line_in_the_job_log_is_refused_with_its_reason(self):
        result = self.run_script(extra_env={
            "STUB_JOB_LOG": "[aiperf-job] ABORT router has not registered agg=1 within 600 s (last: no sgl_router_workers)\n",
        })
        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "the Job ran no rate: router has not registered agg=1 within 600 s (last: no sgl_router_workers)",
            result.stderr,
        )
        # No verdict was ever printed.
        self.assertNotIn('{"result": ', result.stdout)

    def test_only_the_last_abort_line_is_used_when_several_are_logged(self):
        # die uses `sed ... | tail -n 1`: an earlier ABORT line (e.g. from
        # a retried rate) must not be the one quoted.
        result = self.run_script(extra_env={
            "STUB_JOB_LOG": "[aiperf-job] ABORT first reason\n[aiperf-job] ABORT second reason\n",
        })
        self.assertEqual(result.returncode, 2)
        self.assertIn("the Job ran no rate: second reason", result.stderr)
        self.assertNotIn("first reason", result.stderr)


class CopyFailureTests(MeasureScriptHarness):
    """When /results cannot be copied out of the Job's pod, the Job is kept,
    since deleting it would delete the only copy of rates that finished, and
    the message names the commands that copy it and then delete it. The stub
    kubectl's `exec` always fails, so every copy attempt fails here."""

    def test_a_failed_copy_keeps_the_job_and_names_how_to_copy_and_delete_it(self):
        result = self.run_script(extra_env={"STUB_JOB_LOG": "[aiperf-job] DONE rc=0\n"})
        self.assertIn("could not copy /results out of stub-job-pod; kept Job", result.stderr)
        self.assertIn("kubectl -n test-ns exec stub-job-pod -- tar -C /results -czf - .", result.stderr)
        self.assertFalse(self.was_called("delete", "job", "--wait=false"))

    def test_a_job_that_ran_no_rate_is_deleted(self):
        # The converse: with nothing measured there is nothing to keep, and
        # the trap deletes the Job as before.
        self.run_script(extra_env={"STUB_JOB_LOG": "[aiperf-job] ABORT router has not registered\n"})
        self.assertTrue(self.was_called("delete", "job", "--wait=false"))


class LockTrapTests(MeasureScriptHarness):
    """The exit trap deletes the run lock only while its holder is this
    run; when the holder is another run instead, it leaves the lock alone
    and prints a line saying so. Both runs below fail for the same unrelated
    reason (the timeout floor) after the lock was already acquired, so the
    only variable between them is whether the stored holder still matches
    this run by the time the EXIT trap checks it."""

    def _run_past_the_lock_then_fail_on_the_timeout_floor(self, holder_override=None):
        extra = {}
        if holder_override is not None:
            extra["STUB_LOCK_HOLDER_OVERRIDE"] = holder_override
        result = self.run_script(rates="1", duration_s="30", timeout_s=1000, extra_env=extra)
        self.assertEqual(result.returncode, 2)
        self.assertIn("is below the", result.stderr, "sanity: failed for the expected unrelated reason")
        return result

    def test_the_trap_deletes_the_lock_when_its_holder_is_still_this_run(self):
        result = self._run_past_the_lock_then_fail_on_the_timeout_floor()
        self.assertTrue(self.was_called("delete", "configmap", "ergo-harness-lock"))
        self.assertNotIn("the run lock is no longer this run's", result.stderr)

    def test_the_trap_leaves_the_lock_alone_when_its_holder_is_another_run(self):
        result = self._run_past_the_lock_then_fail_on_the_timeout_floor(holder_override="someone-elses-run-99")
        self.assertFalse(self.was_called("delete", "configmap", "ergo-harness-lock"))
        self.assertIn("the run lock is no longer this run's; left it and the counter reader alone", result.stderr)


class TrapSafetyNetTests(MeasureScriptHarness):
    """Any exit without a printed verdict is exit 2: the EXIT trap's own
    `[ "$status" = 0 ] || [ "$verdict_printed" = 1 ] || exit 2` line turns
    a non-zero status before the verdict into 2. This is distinct from
    every `die()`-triggered test above: `die` already sets status to 2
    itself, so those tests cannot tell this line apart from a no-op.
    These two tests need a failure `die()` never sees (a bare command
    failing under `set -e`), and a verdict that prints and so must NOT be
    forced to 2."""

    def test_a_bare_kubectl_failure_with_no_die_around_it_still_exits_2_with_no_verdict(self):
        # `k create configmap ergo-harness --from-file=...` has no `||`
        # around it in the script; under `set -e` a failure there aborts
        # the run immediately, with no die() message and no verdict ever
        # printed -- only the trap's safety net can turn that failure's
        # own exit status (1) into the promised 2.
        result = self.run_script(rates="1", duration_s="30", extra_env={"STUB_HARNESS_CONFIGMAP_CREATE_FAIL": "1"})
        self.assertEqual(result.returncode, 2)
        self.assertNotIn('{"result": ', result.stdout, "no verdict was ever printed")
        # The run still got as far as reading the layout, proving this is
        # not just another early die().
        self.assertTrue(self.was_called("get", "pods", "app=ergo-b200"))

    def test_a_fail_verdict_that_does_print_exits_1_and_is_not_forced_to_2(self):
        # Force job_done=0 by having the Job disappear before DONE (the
        # "get job ... -o name" check reports it gone, so the DONE-wait
        # loop's own "no longer exists" branch breaks out, never calling
        # die()); with no results ever copied, postprocess.py also has no
        # rate directory to read, giving verdict.py "job_not_done" and
        # "postprocess_missing" -- real FAIL reasons verdict.py decides,
        # not a die(). verdict.py must still print a verdict and exit 1;
        # the trap must leave that 1 alone precisely because
        # verdict_printed was set.
        result = self.run_script(rates="1", duration_s="30", extra_env={"STUB_JOB_EXISTS": "0"})
        self.assertEqual(result.returncode, 1)
        self.assertIn('{"result": "FAIL"}', result.stdout)


class PdCounterReaderTrapTests(MeasureScriptHarness):
    """When this run owns the lock, the exit trap deletes the EFA counter
    DaemonSet (when applied) along with the lock, exercised on a PD
    layout that dies AFTER the DaemonSet was applied (so
    `reader_applied=1`), not before it. The PD engine pods and a counter-
    reader pod are wired in; the stub kubectl's `exec` always fails (see
    the stub's own "13." branch), so verify_transport.py's baseline fails
    deterministically and the script dies right after applying the
    reader, with no need to model its internal validation order."""

    def _run_pd_until_the_baseline_fails(self, holder_override=None):
        extra = {
            "STUB_ENGINE_PODS_FILE": self.pd_engine_pods_file,
            "STUB_COUNTER_PODS_FILE": self.counter_pods_file,
            # The stub kubectl's exec always fails, so kube.kubectl() would
            # otherwise retry with real 2s/4s/8s waits before baseline
            # gives up; skip them (kube.py's production default is
            # unaffected unless this variable is set).
            "KUBE_RETRY_WAITS_S": "0,0,0",
        }
        if holder_override is not None:
            extra["STUB_LOCK_HOLDER_OVERRIDE"] = holder_override
        result = self.run_script(rates="1", duration_s="30", extra_env=extra)
        self.assertEqual(result.returncode, 2)
        self.assertIn("the transport baseline failed; nothing is measured", result.stderr)
        self.assertTrue(self.was_called("apply"), "sanity: the DaemonSet was applied before the baseline ran")
        return result

    def test_the_trap_deletes_the_daemonset_and_the_lock_when_the_holder_is_still_this_run(self):
        result = self._run_pd_until_the_baseline_fails()
        # Foreground and waited for: the readers are gone before the lock is released.
        self.assertTrue(self.was_called("delete", "daemonset", "efa-counter-reader", "--cascade=foreground", "--wait=true"))
        self.assertTrue(self.was_called("delete", "configmap", "ergo-harness-lock"))
        self.assertNotIn("the run lock is no longer this run's", result.stderr)

    def test_the_trap_leaves_the_daemonset_and_the_lock_alone_when_the_holder_is_another_run(self):
        result = self._run_pd_until_the_baseline_fails(holder_override="someone-elses-run-123")
        self.assertFalse(self.was_called("delete", "daemonset", "efa-counter-reader"))
        self.assertFalse(self.was_called("delete", "configmap", "ergo-harness-lock"))
        self.assertIn("the run lock is no longer this run's; left it and the counter reader alone", result.stderr)


class LockReadFailsInTrapTests(MeasureScriptHarness):
    """When the exit trap's own lock read is unreadable (kubectl
    non-zero), it prints `could not read the run lock; ...` and deletes
    nothing. Reuses the timeout-floor die() (any unrelated failure after
    the lock was acquired works) so the only variable is whether the
    trap's own `holder()` read can succeed."""

    def test_an_unreadable_lock_in_the_trap_is_reported_and_nothing_is_deleted(self):
        result = self.run_script(rates="1", duration_s="30", timeout_s=1000, extra_env={"STUB_LOCK_GET_FAIL": "1"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("is below the", result.stderr, "sanity: failed for the expected unrelated reason")
        self.assertIn(
            "could not read the run lock; when this run is gone, run "
            "kubectl -n test-ns delete configmap/ergo-harness-lock daemonset/efa-counter-reader --ignore-not-found",
            result.stderr,
        )
        self.assertFalse(self.was_called("delete", "configmap", "ergo-harness-lock"))
        self.assertFalse(self.was_called("delete", "daemonset"))


class InterruptedLockCreateTests(MeasureScriptHarness):
    """A create that reached the API server but was interrupted before it
    returned is released here too. The create call itself fails with a
    non-AlreadyExists error (so the script dies
    on "could not create the run lock"), but the stub still records the
    holder from the create's own stdin manifest -- the script's own
    `$lock_id` -- so the later trap read finds it and recognises it as
    this run's."""

    def test_the_trap_releases_a_lock_whose_create_call_failed_but_actually_landed(self):
        result = self.run_script(extra_env={"LOCK_CREATE_MODE": "interrupted"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("could not create the run lock", result.stderr)
        self.assertIn("etcdserver: request timed out", result.stderr)
        self.assertTrue(self.was_called("delete", "configmap", "ergo-harness-lock"))


class UnansweredJobExistenceTests(MeasureScriptHarness):
    """The DONE wait counts consecutive polls where the Job's existence
    could not be read; at 20 it dies (exit 2) with `the API server has
    not answered for 5 minutes; the Job <run> may still be running`. The
    harness's stub `sleep` (on PATH for every test) returns at once, so
    the 20 real 15 s waits the script would otherwise do cost nothing
    here."""

    def test_twenty_consecutive_unreadable_polls_is_refused_with_the_right_message(self):
        result = self.run_script(rates="1", duration_s="30", extra_env={"STUB_JOB_EXISTS_UNREADABLE": "1"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("the API server has not answered for 5 minutes; the Job stub-run may still be running", result.stderr)

    def test_only_consecutive_failures_count_a_reset_by_one_success_does_not_accumulate(self):
        # "counts consecutive polls" means a single successful poll must
        # reset the streak: 15 unreadable, 1 readable, 15 unreadable again
        # (max run 15, never 20), then the Job reports DONE. Without the
        # `unanswered=0` reset this would die around poll 21 instead of
        # ever reaching DONE at poll 32.
        result = self.run_script(rates="1", duration_s="30", extra_env={"STUB_JOB_UNANSWERED_INTERMITTENT": "1"})
        self.assertNotIn("the API server has not answered", result.stderr)


def traced(p, endpoint):
    p["spec"]["containers"] = [{"name": "sglang", "env": [{"name": "TRACE_ENDPOINT", "value": endpoint}]}]
    return p


class TracingTests(MeasureScriptHarness):
    """Engines given a TRACE_ENDPOINT (3.deploy.sh with TRACE=on) make the Job read their spans
    back from Tempo on port 3200 of the endpoint's host, add the trace wait to the timeout floor,
    and hand trace.json to verdict.py; engines without one change nothing."""

    def use_engine_pods(self, *endpoints):
        pods = pods_list(*(traced(pod(f"engine-{i}", f"uid-engine-{i}", node="node-1", role="agg", phase="Running",
                                      containers={"main": 0}, terminating=False, ready=True), e)
                           for i, e in enumerate(endpoints)))
        path = Path(self.tmp.name) / "fixtures" / "traced-engine-pods.json"
        path.write_text(json.dumps(pods))
        self.env["STUB_ENGINE_PODS_FILE"] = str(path)

    def job_env(self):
        job = (self.results_dir / "stub-run" / "job.yaml").read_text()
        return dict(re.findall(r'- name: (\w+)\n\s+value: "([^"]*)"', job))

    def test_the_trace_wait_is_part_of_the_timeout_floor(self):
        self.use_engine_pods("ergo-b200-tempo:4317")
        result = self.run_script(rates="1", duration_s="30", timeout_s=1000)
        self.assertIn("is below the 1500 s these rates can take", result.stderr)

    def test_the_job_is_given_tempos_query_url_and_the_trace_query_script(self):
        self.use_engine_pods("ergo-b200-tempo:4317")
        result = self.run_script(extra_env={"STUB_JOB_LOG": "[aiperf-job] DONE rc=0\n"})
        env = self.job_env()
        self.assertEqual(env["TEMPO_URL"], "http://ergo-b200-tempo:3200")
        self.assertEqual(env["TRACE_WAIT_S"], "180")
        self.assertTrue(self.was_called("create", "configmap", "ergo-harness"))
        create = next(c for c in self.kubectl_calls() if "create" in c and "ergo-harness" in c)
        self.assertTrue(any(a.endswith("/trace_query.py") for a in create), create)
        # No results came back (the stub's exec fails): the run fails on the missing postprocess.json,
        # and the trace check, with no successful calls to check against, is not blamed for it.
        verdict = json.loads((self.results_dir / "stub-run" / "result.json").read_text())
        self.assertIn("postprocess_missing", verdict["reasons"])
        self.assertEqual(verdict["trace_status"], "NOT_CHECKED")
        self.assertEqual(result.stdout.strip().splitlines()[-1], '{"result": "FAIL"}')

    def test_engines_without_an_endpoint_leave_tracing_off(self):
        self.use_engine_pods("")
        self.run_script(extra_env={"STUB_JOB_LOG": "[aiperf-job] DONE rc=0\n"})
        self.assertEqual(self.job_env()["TEMPO_URL"], "")
        verdict = json.loads((self.results_dir / "stub-run" / "result.json").read_text())
        self.assertEqual(verdict["trace_status"], "n/a")
        self.assertNotIn("trace_missing", verdict["reasons"])

    def test_engines_exporting_to_two_endpoints_are_refused(self):
        self.use_engine_pods("ergo-b200-tempo:4317", "other:4317")
        result = self.run_script()
        self.assertEqual(result.returncode, 2)
        self.assertIn("do not all export traces to one host:port endpoint", result.stderr)

    def test_a_mix_of_traced_and_untraced_engines_is_refused(self):
        self.use_engine_pods("ergo-b200-tempo:4317", "")
        result = self.run_script()
        self.assertEqual(result.returncode, 2)
        self.assertIn("(- ergo-b200-tempo:4317, - for none)", result.stderr)

    def test_a_full_run_on_traced_engines_warns(self):
        self.use_engine_pods("ergo-b200-tempo:4317")
        result = self.run_script(mode="full", timeout_s=100)
        self.assertIn("WARNING: the engines export traces", result.stderr)


if __name__ == "__main__":
    unittest.main()
