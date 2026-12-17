"""snapshot.py: `take` reads the running layout and router settings once
(every pod of SEL, whatever its phase); `compare` reports what changed
between two snapshots, over both the engine pods and the router pods.
Contract: CONTRACT.md, section "snapshot.py" (revision 2), "## Revision 3",
section "snapshot.py" (adds `ready`/`serving` and restricts `compare` to
pods that were serving in before), and "## Revision 4", section
"snapshot.py" (names `pod_record`/`serving` as the shared definitions,
`--any-roles`, and a per-role serving-engine count on the `take` stdout
line).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import kube
import snapshot

from _support import (
    SnapshotKubectl,
    deployment,
    deployments_list,
    node_list,
    node_obj,
    patched_kubectl,
    pod,
    pods_list,
    run_main,
)

NS = "ergo"
POD_SEL = "app=ergo-b200"
ROUTER_SEL = "app=sgl-router"


def take_argv(output, any_roles=False):
    argv = ["take", "--namespace", NS, "--pod-selector", POD_SEL, "--router-selector", ROUTER_SEL, "--output", str(output)]
    if any_roles:
        argv.append("--any-roles")
    return argv


def run_take(engine_pods_doc, router_pods_doc=None, node_response=None, router_args=None, any_roles=False):
    fake = SnapshotKubectl(
        pods_by_selector={POD_SEL: engine_pods_doc, ROUTER_SEL: router_pods_doc if router_pods_doc is not None else pods_list()},
        node_response=node_response if node_response is not None else node_list(),
        deployment_response=deployments_list(deployment("sgl-router", router_args or [])),
    )
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "snapshot.json"
        with patched_kubectl(snapshot, fake):
            status, stdout, stderr = run_main(snapshot.main, take_argv(out, any_roles=any_roles))
        written = out.exists()
        doc = json.loads(out.read_text()) if written else None
    return status, stdout.strip(), stderr.strip(), written, doc


class RoleSetTests(unittest.TestCase):
    """The role set, over pods that are Running and not terminating
    (ignoring pods with no `component` label), must equal exactly {"agg"}
    or {"prefill", "decode"}; any other set is exit 1 with nothing
    written."""

    def test_role_set_agg_only_is_accepted(self):
        status, stdout, _stderr, written, doc = run_take(pods_list(pod("a1", "u1", "n1", "agg")))
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertEqual(doc["layout"], "agg")
        self.assertEqual(doc["roles"], ["agg"])
        # Revision 4: the stdout line also carries the serving engine count
        # per role, sorted by role.
        self.assertEqual(stdout, "agg 180 30 agg=1")

    def test_role_set_prefill_and_decode_is_accepted(self):
        docs = pods_list(pod("p1", "u1", "n1", "prefill"), pod("d1", "u2", "n2", "decode"))
        status, stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertEqual(doc["layout"], "pd")
        self.assertEqual(doc["roles"], ["decode", "prefill"])
        self.assertEqual(stdout, "pd 180 30 decode=1 prefill=1")

    def test_a_missing_role_fails(self):
        status, _stdout, stderr, written, _doc = run_take(pods_list(pod("p1", "u1", "n1", "prefill")))
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)

    def test_an_unexpected_extra_role_fails(self):
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill"), pod("d1", "u2", "n2", "decode"), pod("x1", "u3", "n3", "extra")
        )
        status, _stdout, stderr, written, _doc = run_take(docs)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)

    def test_pods_without_a_role_label_are_ignored(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg"), pod("unlabeled", "u2", "n2", role=None))
        status, _stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertEqual(doc["layout"], "agg")
        self.assertIn("unlabeled", doc["pods"])

    def test_a_pod_that_is_not_running_does_not_count_toward_the_role_set(self):
        # Revision 2: a pod of any phase is now recorded, but the role set
        # is still computed only over Running, non-terminating pods -- a
        # Pending prefill replica must not satisfy "prefill".
        docs = pods_list(pod("p1", "u1", "n1", "prefill", phase="Pending"), pod("d1", "u2", "n2", "decode"))
        status, _stdout, stderr, written, _doc = run_take(docs)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)

    def test_a_terminating_running_pod_does_not_count_toward_the_role_set(self):
        # New in revision 2: a pod can be phase=Running yet have
        # metadata.deletionTimestamp set (mid-termination); that pod must
        # not satisfy its role either.
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill", phase="Running", terminating=True),
            pod("d1", "u2", "n2", "decode", phase="Running"),
        )
        status, _stdout, stderr, written, _doc = run_take(docs)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)

    def test_a_pod_of_any_phase_is_recorded_even_when_excluded_from_the_role_set(self):
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill", phase="Running"),
            pod("d1", "u2", "n2", "decode", phase="Running"),
            pod("d2", "u3", "n3", "decode", phase="Pending"),
        )
        status, _stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertEqual(doc["layout"], "pd")
        self.assertIn("d2", doc["pods"])
        self.assertEqual(doc["pods"]["d2"]["phase"], "Pending")
        self.assertFalse(doc["pods"]["d2"]["terminating"])

    def test_a_running_but_not_ready_pod_does_not_count_toward_the_role_set(self):
        # Revision 3: the role set now uses "serving" (Running, not
        # terminating, AND ready); a Running-but-not-ready prefill replica
        # must not satisfy "prefill".
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill", phase="Running", ready=False),
            pod("d1", "u2", "n2", "decode", phase="Running"),
        )
        status, _stdout, stderr, written, _doc = run_take(docs)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)

    def test_a_pod_with_no_ready_condition_at_all_does_not_count_toward_the_role_set(self):
        # A pod with no Ready condition yet (e.g. still being scheduled)
        # must read the same as explicitly ready=False, not as ready.
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill", phase="Running", no_ready_condition=True),
            pod("d1", "u2", "n2", "decode", phase="Running"),
        )
        status, _stdout, stderr, written, _doc = run_take(docs)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)


class ReadyFieldTests(unittest.TestCase):
    """Revision 3: "Each pod also records ready: true when its Ready
    condition is 'True'." Recorded regardless of whether the pod counts
    toward the role set."""

    def test_a_ready_pod_records_ready_true(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg", ready=True), pod("a2", "u2", "n2", "agg", ready=True))
        status, _stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertTrue(doc["pods"]["a1"]["ready"])

    def test_a_not_ready_pod_records_ready_false(self):
        # Mix in one ready "agg" pod so the role set still passes and the
        # snapshot is written, letting us see the not-ready pod's own
        # recorded field.
        docs = pods_list(pod("a1", "u1", "n1", "agg", ready=True), pod("a2", "u2", "n2", "agg", ready=False))
        status, _stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertFalse(doc["pods"]["a2"]["ready"])

    def test_a_pod_with_no_ready_condition_records_ready_false(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg", ready=True), pod("a2", "u2", "n2", "agg", no_ready_condition=True))
        status, _stdout, _stderr, written, doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertFalse(doc["pods"]["a2"]["ready"])


class PodRecordTests(unittest.TestCase):
    """Revision 4: "pod_record(raw) builds one pod's record (uid, node,
    role, phase, terminating, ready, containers) from a Pod object." A
    record also keeps trace_endpoint, the TRACE_ENDPOINT its containers were
    given ("" when none). A
    named, directly callable function, not only something `take`
    performs inline (and the function `verify_transport.py` is told to
    reuse -- see test_verify_transport.py)."""

    def test_builds_the_contracted_fields_from_a_running_pod(self):
        raw = pod("p1", "u1", "n1", "prefill", phase="Running", containers={"engine": 2}, ready=True)
        record = snapshot.pod_record(raw)
        self.assertEqual(record, {
            "uid": "u1", "node": "n1", "role": "prefill", "phase": "Running",
            "terminating": False, "ready": True, "containers": {"engine": 2}, "trace_endpoint": "",
            "http_port": None,
        })

    def test_a_pod_with_no_role_label_has_role_none(self):
        raw = pod("unlabeled", "u2", "n1", role=None)
        record = snapshot.pod_record(raw)
        self.assertIsNone(record["role"])

    def test_terminating_and_not_ready_are_both_reflected(self):
        raw = pod("p1", "u1", "n1", "prefill", terminating=True, ready=False)
        record = snapshot.pod_record(raw)
        self.assertTrue(record["terminating"])
        self.assertFalse(record["ready"])

    def test_a_pod_with_no_ready_condition_at_all_records_ready_false(self):
        raw = pod("p1", "u1", "n1", "prefill", no_ready_condition=True)
        record = snapshot.pod_record(raw)
        self.assertFalse(record["ready"])


class ServingTests(unittest.TestCase):
    """Revision 4: "serving(record) is the one definition of a serving
    engine, used by verify_transport.py too." A pure function over a
    pod_record()-shaped dict (phase/terminating/ready), independent of
    `take`'s own kubectl plumbing."""

    def _record(self, phase="Running", terminating=False, ready=True):
        return {"uid": "u", "node": "n1", "role": "agg", "phase": phase, "terminating": terminating,
                "ready": ready, "containers": {}}

    def test_running_not_terminating_and_ready_is_serving(self):
        self.assertTrue(snapshot.serving(self._record()))

    def test_not_running_is_not_serving(self):
        self.assertFalse(snapshot.serving(self._record(phase="Pending")))

    def test_terminating_is_not_serving(self):
        self.assertFalse(snapshot.serving(self._record(terminating=True)))

    def test_not_ready_is_not_serving(self):
        self.assertFalse(snapshot.serving(self._record(ready=False)))


class NodeReadTests(unittest.TestCase):
    def test_a_single_node_name_returns_a_bare_node_object(self):
        docs = pods_list(pod("a1", "u1", "node-1", "agg"))
        status, _stdout, _stderr, written, doc = run_take(docs, node_response=node_obj("node-1", "us-east-1"))
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertEqual(doc["nodes"], {"node-1": "us-east-1"})
        self.assertIsNone(doc["node_error"])

    def test_several_node_names_return_a_list(self):
        docs = pods_list(pod("a1", "u1", "node-1", "agg"), pod("a2", "u2", "node-2", "agg"))
        node_response = node_list(node_obj("node-1", "us-east-1"), node_obj("node-2", "us-west-2"))
        status, _stdout, _stderr, written, doc = run_take(docs, node_response=node_response)
        self.assertEqual(status, 0)
        self.assertEqual(doc["nodes"], {"node-1": "us-east-1", "node-2": "us-west-2"})
        self.assertIsNone(doc["node_error"])

    def test_a_failed_node_read_is_best_effort(self):
        docs = pods_list(pod("a1", "u1", "node-1", "agg"))
        error = subprocess.CalledProcessError(1, ["kubectl", "get", "node"], stderr="boom")
        status, _stdout, _stderr, written, doc = run_take(docs, node_response=error)
        self.assertEqual(status, 0, "a node-read failure must not fail the whole snapshot")
        self.assertTrue(written)
        self.assertEqual(doc["nodes"], {})
        self.assertIsNotNone(doc["node_error"])
        self.assertEqual(doc["layout"], "agg")


class RouterArgsAndDefaultedTests(unittest.TestCase):
    def test_defaults_when_no_flags_are_present(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg"))
        status, stdout, _stderr, written, doc = run_take(docs, router_args=[])
        self.assertEqual(status, 0)
        router = doc["router"]
        self.assertEqual(router["stream_idle_timeout_s"], 180)
        self.assertFalse(router["cb_disabled"])
        self.assertEqual(router["cb_cool_down_s"], 30)
        self.assertEqual(stdout, "agg 180 30 agg=1")
        self.assertEqual(sorted(router["defaulted"]), ["--cb-cool-down-secs", "--stream-idle-timeout-secs"])

    def test_separate_value_spelling_and_nothing_defaulted(self):
        args = ["--stream-idle-timeout-secs", "45", "--cb-cool-down-secs", "10"]
        docs = pods_list(pod("a1", "u1", "n1", "agg"))
        status, stdout, _stderr, written, doc = run_take(docs, router_args=args)
        router = doc["router"]
        self.assertEqual(status, 0)
        self.assertEqual(router["stream_idle_timeout_s"], 45)
        self.assertFalse(router["cb_disabled"])
        self.assertEqual(router["cb_cool_down_s"], 10)
        self.assertEqual(stdout, "agg 45 10 agg=1")
        self.assertEqual(router["defaulted"], [])

    def test_equals_spelling_and_breaker_disabled_forces_cb_wait_zero(self):
        args = ["--stream-idle-timeout-secs=45", "--disable-circuit-breaker", "--cb-cool-down-secs=10"]
        docs = pods_list(pod("a1", "u1", "n1", "agg"))
        status, stdout, _stderr, written, doc = run_take(docs, router_args=args)
        router = doc["router"]
        self.assertEqual(status, 0)
        self.assertEqual(router["stream_idle_timeout_s"], 45)
        self.assertTrue(router["cb_disabled"])
        self.assertEqual(router["cb_cool_down_s"], 10)
        self.assertEqual(stdout, "agg 45 0 agg=1")
        self.assertEqual(router["defaulted"], [])

    def test_only_the_absent_flag_is_listed_as_defaulted(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg"))
        status, _stdout, _stderr, _written, doc = run_take(docs, router_args=["--stream-idle-timeout-secs", "45"])
        self.assertEqual(status, 0)
        self.assertEqual(doc["router"]["defaulted"], ["--cb-cool-down-secs"])

        status, _stdout, _stderr, _written, doc = run_take(docs, router_args=["--cb-cool-down-secs", "10"])
        self.assertEqual(status, 0)
        self.assertEqual(doc["router"]["defaulted"], ["--stream-idle-timeout-secs"])

    def test_no_router_deployment_fails(self):
        fake = SnapshotKubectl(
            pods_by_selector={POD_SEL: pods_list(pod("a1", "u1", "n1", "agg")), ROUTER_SEL: pods_list()},
            node_response=node_list(),
            deployment_response=deployments_list(),
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "snapshot.json"
            with patched_kubectl(snapshot, fake):
                status, _stdout, stderr = run_main(snapshot.main, take_argv(out))
            self.assertFalse(out.exists())
        self.assertEqual(status, 1)
        self.assertEqual(stderr.strip(), "snapshot.py: no router Deployment")


class RouterPodsTests(unittest.TestCase):
    """Router pods -- every pod of the router selector -- are recorded like
    engine pods, regardless of phase."""

    def test_router_pods_are_recorded_with_their_containers(self):
        engine_docs = pods_list(pod("a1", "u1", "n1", "agg"))
        router_docs = pods_list(pod("router-0", "ru0", "n2", containers={"router": 0}))
        status, _stdout, _stderr, written, doc = run_take(engine_docs, router_pods_doc=router_docs)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertIn("router-0", doc["router_pods"])
        self.assertEqual(doc["router_pods"]["router-0"]["uid"], "ru0")
        self.assertEqual(doc["router_pods"]["router-0"]["node"], "n2")
        self.assertEqual(doc["router_pods"]["router-0"]["containers"], {"router": 0})

    def test_a_non_running_router_pod_is_still_recorded(self):
        engine_docs = pods_list(pod("a1", "u1", "n1", "agg"))
        router_docs = pods_list(pod("router-1", "ru1", "n2", phase="Pending"))
        status, _stdout, _stderr, written, doc = run_take(engine_docs, router_pods_doc=router_docs)
        self.assertEqual(status, 0)
        self.assertIn("router-1", doc["router_pods"])
        self.assertEqual(doc["router_pods"]["router-1"]["phase"], "Pending")


class AnyRolesTests(unittest.TestCase):
    """Revision 4: "take gets --any-roles: the roles check is skipped and
    layout is the layout name when the roles match one, else null."""

    def test_any_roles_accepts_an_incomplete_role_set_and_sets_layout_null(self):
        # Without --any-roles this exact pod set (prefill only, no decode)
        # is exit 1 with nothing written (RoleSetTests.test_a_missing_role_
        # fails); --any-roles must instead succeed with layout null.
        docs = pods_list(pod("p1", "u1", "n1", "prefill"))
        status, _stdout, _stderr, written, doc = run_take(docs, any_roles=True)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertIsNone(doc["layout"])

    def test_any_roles_still_names_the_layout_when_the_roles_do_match(self):
        docs = pods_list(pod("a1", "u1", "n1", "agg"))
        status, _stdout, _stderr, written, doc = run_take(docs, any_roles=True)
        self.assertEqual(status, 0)
        self.assertEqual(doc["layout"], "agg")

    def test_any_roles_also_accepts_an_unexpected_extra_role(self):
        docs = pods_list(pod("p1", "u1", "n1", "prefill"), pod("d1", "u2", "n2", "decode"), pod("x1", "u3", "n3", "extra"))
        status, _stdout, _stderr, written, doc = run_take(docs, any_roles=True)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertIsNone(doc["layout"])

    def test_without_the_flag_the_same_incomplete_role_set_still_fails(self):
        # Regression guard: --any-roles is opt-in, not the new default.
        docs = pods_list(pod("p1", "u1", "n1", "prefill"))
        status, _stdout, stderr, written, _doc = run_take(docs, any_roles=False)
        self.assertEqual(status, 1)
        self.assertTrue(stderr.startswith("snapshot.py: roles "), stderr)
        self.assertFalse(written)


class PerRoleCountStdoutTests(unittest.TestCase):
    """Revision 4: "take also prints, after the three existing fields, the
    serving engine count per role as <role>=<n> items sorted by role." Only
    *serving* engines count -- a terminating/not-ready/not-running replica
    of a role must not inflate that role's number, even though it is still
    recorded in `pods`."""

    def test_counts_two_roles_sorted_and_separated_by_a_space(self):
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill"), pod("p2", "u2", "n2", "prefill"), pod("d1", "u3", "n3", "decode"),
        )
        status, stdout, _stderr, _written, _doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertEqual(stdout, "pd 180 30 decode=1 prefill=2")

    def test_a_terminating_replica_of_a_role_is_not_counted(self):
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill"),
            pod("p2", "u2", "n2", "prefill", terminating=True),
            pod("d1", "u3", "n3", "decode"),
        )
        status, stdout, _stderr, _written, _doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertEqual(stdout, "pd 180 30 decode=1 prefill=1")

    def test_a_not_ready_replica_of_a_role_is_not_counted(self):
        docs = pods_list(
            pod("p1", "u1", "n1", "prefill"),
            pod("p2", "u2", "n2", "prefill", ready=False),
            pod("d1", "u3", "n3", "decode"),
        )
        status, stdout, _stderr, _written, _doc = run_take(docs)
        self.assertEqual(status, 0)
        self.assertEqual(stdout, "pd 180 30 decode=1 prefill=1")

    def test_a_role_with_zero_serving_replicas_is_not_listed_at_all(self):
        # With --any-roles, an entirely non-serving role must not appear
        # as "<role>=0" -- it is simply absent from the per-role items.
        # (The exact token printed for a null layout isn't pinned by the
        # contract, so this only checks the part that is: the fixed
        # stream_idle_timeout_s/cb_wait_s fields and the per-role items.)
        docs = pods_list(pod("p1", "u1", "n1", "prefill", phase="Pending"), pod("d1", "u2", "n2", "decode"))
        status, stdout, _stderr, written, doc = run_take(docs, any_roles=True)
        self.assertEqual(status, 0)
        self.assertTrue(written)
        self.assertIsNone(doc["layout"])
        fields = stdout.split()
        self.assertEqual(fields[1:3], ["180", "30"])
        self.assertEqual(fields[3:], ["decode=1"])


def full_snapshot(pods, router_pods=None, layout="agg", router_args=None, router_image="router:latest"):
    return {
        "taken_at": "2026-12-17T00:00:00+00:00",
        "namespace": NS,
        "layout": layout,
        "roles": sorted({p["role"] for p in pods.values() if p.get("role")}),
        "pods": pods,
        "router_pods": router_pods or {},
        "nodes": {},
        "node_error": None,
        "router": {
            "deployment": "sgl-router",
            "image": router_image,
            "args": router_args or [],
            "stream_idle_timeout_s": 180,
            "cb_disabled": False,
            "cb_cool_down_s": 30,
            "defaulted": [],
        },
    }


def entry(uid, node="n1", role="agg", phase="Running", terminating=False, containers=None, ready=True):
    return {"uid": uid, "node": node, "role": role, "phase": phase, "terminating": terminating,
            "containers": containers or {"engine": 0}, "ready": ready}


class CompareTests(unittest.TestCase):
    """Revision 3: `compare` now judges only pods that were "serving" in
    before (Running, not terminating, ready); a pod not serving in before
    is ignored unless it becomes serving in after, which is reported as
    `new`."""

    def _compare(self, before, after):
        with tempfile.TemporaryDirectory() as d:
            before_path, after_path, out_path = Path(d) / "before.json", Path(d) / "after.json", Path(d) / "compare.json"
            before_path.write_text(json.dumps(before))
            after_path.write_text(json.dumps(after))
            status, _stdout, _stderr = run_main(
                snapshot.main, ["compare", "--before", str(before_path), "--after", str(after_path), "--output", str(out_path)]
            )
            doc = json.loads(out_path.read_text())
        return status, doc

    def test_no_changes_is_ok(self):
        before = full_snapshot({"a1": entry("u1")}, router_pods={"r0": entry("ru0", role=None)})
        status, doc = self._compare(before, json.loads(json.dumps(before)))
        self.assertEqual(status, 0)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["problems"], [])

    def test_pod_replaced_is_reported_by_uid_not_name(self):
        before = full_snapshot({"a1": entry("u1")})
        after = full_snapshot({"a1": entry("u2")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0, "compare exits 0 whenever the file is written, even with problems")
        self.assertFalse(doc["ok"])
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "replaced")])

    def test_container_restart_count_going_up_is_reported(self):
        before = full_snapshot({"a1": entry("u1", containers={"engine": 0})})
        after = full_snapshot({"a1": entry("u1", containers={"engine": 1})})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "restarted")])

    def test_a_disappeared_container_is_also_restarted(self):
        before = full_snapshot({"a1": entry("u1", containers={"engine": 0, "sidecar": 0})})
        after = full_snapshot({"a1": entry("u1", containers={"engine": 0})})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "restarted")])

    def test_pod_gone_is_reported(self):
        before = full_snapshot({"a1": entry("u1")})
        after = full_snapshot({})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "gone")])

    def test_new_pod_is_reported(self):
        before = full_snapshot({"a1": entry("u1")})
        after = full_snapshot({"a1": entry("u1"), "a2": entry("u9", node="n2")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a2", "new")])

    def test_a_pod_that_became_not_running_is_reported(self):
        before = full_snapshot({"a1": entry("u1", phase="Running")})
        after = full_snapshot({"a1": entry("u1", phase="Pending")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "not_running")])

    def test_a_pod_that_became_terminating_is_reported(self):
        before = full_snapshot({"a1": entry("u1", terminating=False)})
        after = full_snapshot({"a1": entry("u1", terminating=True)})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "terminating")])

    def test_a_pod_not_running_in_before_and_still_not_running_in_after_is_ignored(self):
        # Revision 3 replaces the old "only the after state is judged"
        # rule: a pod that was already not serving in before (here:
        # Pending, so not Running) is now ignored outright, even if it
        # stays broken in after -- it is never judged at all.
        before = full_snapshot({"a1": entry("u1", phase="Pending")})
        after = full_snapshot({"a1": entry("u1", phase="Pending")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual(doc["problems"], [])
        self.assertTrue(doc["ok"])

    def test_a_pod_terminating_in_before_and_still_terminating_in_after_is_ignored(self):
        # Same rule for the other "not serving" cause: already terminating
        # in before (so not serving) means it is not judged in after either.
        before = full_snapshot({"a1": entry("u1", terminating=True)})
        after = full_snapshot({"a1": entry("u1", terminating=True)})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual(doc["problems"], [])

    def test_a_pod_not_ready_in_before_is_ignored_even_if_it_disappears_in_after(self):
        # Not ready in before means not serving in before; such a pod must
        # not be reported as "gone" even if it is absent from after.
        before = full_snapshot({"a1": entry("u1", ready=False)})
        after = full_snapshot({})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual(doc["problems"], [])

    def test_a_pod_not_serving_in_before_that_becomes_serving_in_after_is_new(self):
        # "A pod not serving in before is ignored unless it is serving in
        # after, which is new" -- this holds even for the *same* pod
        # identity (same uid), not only for a pod absent from before.
        before = full_snapshot({"a1": entry("u1", phase="Pending")})
        after = full_snapshot({"a1": entry("u1", phase="Running")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "new")])

    def test_a_pod_absent_from_before_but_not_serving_in_after_is_ignored(self):
        # The contract's explicit edge case: absent from before, present
        # but not serving in after -- not "new", not anything.
        before = full_snapshot({})
        after = full_snapshot({"a2": entry("u9", phase="Pending")})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual(doc["problems"], [])

    def test_a_pod_that_became_not_ready_is_reported_as_not_ready(self):
        # New revision-3 problem kind: still Running and not terminating,
        # but its Ready condition flipped to False.
        before = full_snapshot({"a1": entry("u1", ready=True)})
        after = full_snapshot({"a1": entry("u1", ready=False)})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("a1", "not_ready")])

    def test_router_pods_not_serving_in_before_are_also_ignored_the_same_way(self):
        before = full_snapshot({"a1": entry("u1")}, router_pods={"r0": entry("ru0", node="n2", role=None, phase="Pending")})
        after = full_snapshot({"a1": entry("u1")}, router_pods={})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual(doc["problems"], [])

    def test_router_pods_are_compared_the_same_way_as_engine_pods(self):
        before = full_snapshot({"a1": entry("u1")}, router_pods={"r0": entry("ru0", node="n2", role=None)})
        after = full_snapshot({"a1": entry("u1")}, router_pods={"r0": entry("ru1", node="n2", role=None)})
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("r0", "replaced")])

    def test_router_args_changed_is_router_changed_keyed_by_the_deployment_name(self):
        before = full_snapshot({"a1": entry("u1")}, router_args=["--stream-idle-timeout-secs", "45"])
        after = full_snapshot({"a1": entry("u1")}, router_args=["--stream-idle-timeout-secs", "90"])
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("sgl-router", "router_changed")])

    def test_router_image_changed_is_also_router_changed(self):
        before = full_snapshot({"a1": entry("u1")}, router_image="router:v1")
        after = full_snapshot({"a1": entry("u1")}, router_image="router:v2")
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertEqual([(p["pod"], p["kind"]) for p in doc["problems"]], [("sgl-router", "router_changed")])

    def test_an_unchanged_router_is_not_a_problem(self):
        before = full_snapshot({"a1": entry("u1")}, router_args=["--x", "1"])
        after = full_snapshot({"a1": entry("u1")}, router_args=["--x", "1"])
        status, doc = self._compare(before, after)
        self.assertEqual(status, 0)
        self.assertTrue(doc["ok"])


class TraceEndpointTests(unittest.TestCase):
    """Each pod's record keeps the TRACE_ENDPOINT its containers were given ("" when none):
    4.measure.sh and verdict.py read from it whether the engines export traces."""

    def with_env(self, p, env):
        p["spec"]["containers"] = [{"name": "sglang", "env": env}]
        return p

    def test_the_endpoint_of_a_traced_engine_is_recorded(self):
        traced = self.with_env(pod("a1", "u1", node="n1", role="agg"), [{"name": "ROLE", "value": "agg"},
                                                                         {"name": "TRACE_ENDPOINT", "value": "ergo-b200-tempo:4317"}])
        status, _out, _err, _written, doc = run_take(pods_list(traced))
        self.assertEqual(status, 0)
        self.assertEqual(doc["pods"]["a1"]["trace_endpoint"], "ergo-b200-tempo:4317")
        self.assertEqual(doc["trace_endpoints"], ["ergo-b200-tempo:4317"])

    def test_only_serving_engines_count_towards_the_trace_endpoints(self):
        serving_one = self.with_env(pod("a1", "u1", node="n1", role="agg"), [{"name": "TRACE_ENDPOINT", "value": "t:4317"}])
        leaving = self.with_env(pod("a2", "u2", node="n1", role="agg", terminating=True),
                                [{"name": "TRACE_ENDPOINT", "value": "old:4317"}])
        status, _out, _err, _written, doc = run_take(pods_list(serving_one, leaving))
        self.assertEqual(status, 0)
        self.assertEqual(doc["trace_endpoints"], ["t:4317"])

    def test_an_empty_endpoint_and_no_env_at_all_both_read_as_no_tracing(self):
        empty = self.with_env(pod("a1", "u1", node="n1", role="agg"), [{"name": "TRACE_ENDPOINT", "value": ""}])
        bare = pod("a2", "u2", node="n1", role="agg")
        status, _out, _err, _written, doc = run_take(pods_list(empty, bare))
        self.assertEqual(status, 0)
        self.assertEqual(doc["pods"]["a1"]["trace_endpoint"], "")
        self.assertEqual(doc["pods"]["a2"]["trace_endpoint"], "")
        self.assertEqual(doc["trace_endpoints"], [""])


if __name__ == "__main__":
    unittest.main()


METRICS = """# HELP sglang:num_requests_total Number of requests processed.
# TYPE sglang:num_requests_total counter
sglang:num_requests_total{engine_type="prefill",is_streaming="false",model_name="amazon-ergo"} 4.0
sglang:num_requests_total{engine_type="prefill",is_streaming="true",model_name="amazon-ergo"} 214.0
sglang:num_requests_running{engine_type="prefill",model_name="amazon-ergo"} 3.0
"""


def run_take_served(metrics_by_pod, pods=None):
    pods = pods or pods_list(pod("prefill-0", "u1", node="n1", role="prefill", http_port=30000),
                             pod("decode-0", "u2", node="n2", role="decode", http_port=30000))
    fake = SnapshotKubectl(pods_by_selector={POD_SEL: pods, ROUTER_SEL: pods_list()}, node_response=node_list(),
                           deployment_response=deployments_list(deployment("sgl-router", [])), metrics_by_pod=metrics_by_pod)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "snapshot.json"
        with patched_kubectl(snapshot, fake):
            status, _stdout, _stderr = run_main(snapshot.main, take_argv(out))
        return status, json.loads(out.read_text()), fake


class ServedRequestsTests(unittest.TestCase):
    """`take` records, for each serving engine, the sum of every sglang:num_requests_total series on
    its /metrics, read through the pod proxy on its http port; `compare` reports the difference."""

    def test_take_sums_every_series_of_the_counter_and_ignores_other_metrics(self):
        status, doc, fake = run_take_served({"prefill-0": METRICS, "decode-0": METRICS})
        self.assertEqual(status, 0)
        self.assertEqual(doc["pods"]["prefill-0"]["served"], 218)
        self.assertIsNone(doc["pods"]["prefill-0"]["served_error"])
        raw = [c for c in fake.calls if "--raw" in c]
        self.assertIn("/api/v1/namespaces/ergo/pods/prefill-0:30000/proxy/metrics", raw[0])

    def test_an_unreadable_metrics_page_is_recorded_not_raised(self):
        with mock.patch.object(kube.time, "sleep", lambda _s: None):
            status, doc, _ = run_take_served({"prefill-0": METRICS})
        self.assertEqual(status, 0)
        self.assertIsNone(doc["pods"]["decode-0"]["served"])
        self.assertIn("not found", doc["pods"]["decode-0"]["served_error"])

    def test_a_page_without_the_counter_is_an_error(self):
        status, doc, _ = run_take_served({"prefill-0": METRICS, "decode-0": "sglang:num_requests_running 1\n"})
        self.assertIsNone(doc["pods"]["decode-0"]["served"])
        self.assertIn("not exported", doc["pods"]["decode-0"]["served_error"])

    def test_a_pod_without_an_http_port_is_an_error_and_is_not_asked(self):
        pods = pods_list(pod("agg-0", "u1", node="n1", role="agg"))
        status, doc, fake = run_take_served({}, pods=pods)
        self.assertEqual(doc["pods"]["agg-0"]["served_error"], "no containerPort named http")
        self.assertFalse([c for c in fake.calls if "--raw" in c])

    def snap(self, served, uid="u1", ready=True):
        return {"pods": {"prefill-0": {"role": "prefill", "uid": uid, "phase": "Running", "terminating": False, "ready": ready,
                                       "containers": {}, "served": served, "served_error": None if served is not None else "x"}},
                "router_pods": {}, "router": {"deployment": "r", "args": [], "image": "i"}}

    def test_compare_reports_the_difference_of_each_engine_serving_before(self):
        result = snapshot.compare(self.snap(10), self.snap(42))
        self.assertEqual(result["served"]["prefill-0"], {"role": "prefill", "before": 10, "after": 42, "delta": 32, "error": None})

    def test_a_replaced_pod_has_no_difference(self):
        result = snapshot.compare(self.snap(10), self.snap(3, uid="u9"))
        self.assertIsNone(result["served"]["prefill-0"]["delta"])
        self.assertEqual(result["served"]["prefill-0"]["error"], "pod replaced or gone")

    def test_a_missing_count_has_no_difference_and_keeps_its_error(self):
        result = snapshot.compare(self.snap(10), self.snap(None))
        self.assertIsNone(result["served"]["prefill-0"]["delta"])
        self.assertEqual(result["served"]["prefill-0"]["error"], "x")

    def test_a_pod_not_serving_before_is_not_counted(self):
        result = snapshot.compare(self.snap(10, ready=False), self.snap(42))
        self.assertEqual(result["served"], {})
