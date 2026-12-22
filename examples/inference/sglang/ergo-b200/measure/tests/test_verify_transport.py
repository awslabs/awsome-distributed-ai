"""verify_transport.py (SGLang only, no request of its own): `baseline`
asserts the launch plan and takes the EFA counters before; `check` reads
them again and decides the transport status. See README.md's
`verify_transport.py` row and "How a run is decided"'s `VALIDATED`
paragraph. `check` judges each prefill node's own delta individually,
not just the cross-node sum, and `baseline`'s engines are the
selector's pods for which `serving(pod_record(p))` holds; readers are
unaffected, still just phase Running.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import verify_transport

from tests._support import FakeKubectl, patched_kubectl, pod, pods_list, run_main

NS = "ergo"
SELECTOR = "app=ergo-pd"
COUNTER_SELECTOR = "app=efa-counter-reader"

GOOD_PLAN = {
    "args": ["python3", "-m", "sglang.launch_server", "--disaggregation-mode", "prefill", "--disaggregation-transfer-backend", "nixl"],
    "env": {"FI_PROVIDER": "efa", "SGLANG_DISAGGREGATION_NIXL_BACKEND": "LIBFABRIC", "FI_EFA_ENABLE_SHM_TRANSFER": "1"},
}


def engine_plan(role, **env_overrides):
    args = list(GOOD_PLAN["args"])
    args[args.index("prefill")] = role
    env = {**GOOD_PLAN["env"], **env_overrides}
    return {"args": args, "env": env}


def baseline_argv(output, selector=SELECTOR, counter_selector=COUNTER_SELECTOR, namespace=NS):
    return ["baseline", "--selector", selector, "--counter-selector", counter_selector, "--namespace", namespace, "--output", str(output)]


class BaselineLaunchAssertTests(unittest.TestCase):
    """baseline asserts FI_PROVIDER=efa, --disaggregation-transfer-backend
    nixl and SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC before trusting a
    pod's role, rejecting with a SystemExit that names the setting; via
    run_main that is status 1 with the setting named in the message."""

    def _run_baseline(self, plans, counter_responses=None):
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        fake = FakeKubectl(
            pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods},
            exec_responses={
                "p1": [plans["p1"]],
                "d1": [plans["d1"]],
                "reader-node-1": [counter_responses or {"/sys/.../rdma_write_bytes": 0}],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, err = run_main(verify_transport.main, baseline_argv(out))
            self.assertFalse(out.exists(), "a bad launch plan must not be accepted")
        return status, err

    def test_wrong_fi_provider_is_refused(self):
        status, err = self._run_baseline({"p1": engine_plan("prefill", FI_PROVIDER="tcp"), "d1": engine_plan("decode")})
        self.assertEqual(status, 1)
        self.assertIn("FI_PROVIDER", err)

    def test_wrong_transfer_backend_is_refused(self):
        bad = dict(engine_plan("prefill"))
        bad["args"] = [a if a != "nixl" else "rdma" for a in bad["args"]]
        status, err = self._run_baseline({"p1": bad, "d1": engine_plan("decode")})
        self.assertEqual(status, 1)
        self.assertIn("--disaggregation-transfer-backend", err)

    def test_wrong_nixl_backend_env_is_refused(self):
        status, err = self._run_baseline(
            {"p1": engine_plan("prefill", SGLANG_DISAGGREGATION_NIXL_BACKEND="UCX"), "d1": engine_plan("decode")}
        )
        self.assertEqual(status, 1)
        self.assertIn("SGLANG_DISAGGREGATION_NIXL_BACKEND", err)


class BaselineRoleSetTests(unittest.TestCase):
    def _run_baseline(self, pods, roles_plans):
        engine_pods = pods_list(*pods)
        counter_pods = pods_list(*(pod(f"reader-{p.get('spec', {}).get('nodeName')}", f"ur-{i}", p["spec"]["nodeName"]) for i, p in enumerate(pods)))
        exec_responses = {}
        for name, plan in roles_plans.items():
            exec_responses[name] = [plan]
        for i, p in enumerate(pods):
            exec_responses[f"reader-{p['spec']['nodeName']}"] = [{"/sys/.../rdma_write_bytes": 0}]
        fake = FakeKubectl(pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods}, exec_responses=exec_responses)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, baseline_argv(out))
            written = out.exists()
        return status, written

    def test_only_prefill_running_fails(self):
        pods = [pod("p1", "u1", "node-1")]
        status, written = self._run_baseline(pods, {"p1": engine_plan("prefill")})
        self.assertEqual(status, 1)

    def test_both_prefill_and_decode_running_succeeds(self):
        pods = [pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1")]
        status, written = self._run_baseline(pods, {"p1": engine_plan("prefill"), "d1": engine_plan("decode")})
        self.assertEqual(status, 0)
        self.assertTrue(written)


class EngineServingFilterTests(unittest.TestCase):
    """baseline treats as engines the pods of --selector for which
    serving(pod_record(p)) holds; readers are the pods of --counter-selector
    that are Running and not being deleted. A terminating or not-Ready
    engine pod (even if phase Running) must not count as an engine at all;
    a reader has no readiness probe, so only its phase and deletion
    matter."""

    def _run_baseline(self, engine_pods, counter_pods, exec_responses):
        fake = FakeKubectl(pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods}, exec_responses=exec_responses)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, baseline_argv(out))
            written = out.exists()
        return status, written

    def test_a_terminating_prefill_pod_does_not_count_as_an_engine(self):
        # The only prefill replica is terminating; excluding it leaves the
        # engine role set missing "prefill" entirely, so baseline must
        # fail the same way as if the pod were simply absent.
        engine_pods = pods_list(pod("p1", "u1", "node-1", terminating=True), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        exec_responses = {
            "p1": [engine_plan("prefill")],
            "d1": [engine_plan("decode")],
            "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
        }
        status, written = self._run_baseline(engine_pods, counter_pods, exec_responses)
        self.assertEqual(status, 1)
        self.assertFalse(written)

    def test_a_not_ready_prefill_pod_does_not_count_as_an_engine(self):
        engine_pods = pods_list(pod("p1", "u1", "node-1", ready=False), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        exec_responses = {
            "p1": [engine_plan("prefill")],
            "d1": [engine_plan("decode")],
            "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
        }
        status, written = self._run_baseline(engine_pods, counter_pods, exec_responses)
        self.assertEqual(status, 1)
        self.assertFalse(written)

    def test_a_terminating_pod_is_quietly_excluded_not_probed_at_all(self):
        # With a healthy prefill replica also present, the terminating one
        # must be excluded without ever being exec'd for its launch plan
        # -- no exec response is queued for it, so FakeKubectl would raise
        # if baseline() probed it anyway.
        engine_pods = pods_list(
            pod("p1", "u1", "node-1"),
            pod("p-gone", "u9", "node-1", terminating=True),
            pod("d1", "u2", "node-1"),
        )
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        exec_responses = {
            "p1": [engine_plan("prefill")],
            "d1": [engine_plan("decode")],
            "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
        }
        status, written = self._run_baseline(engine_pods, counter_pods, exec_responses)
        self.assertEqual(status, 0)
        self.assertTrue(written)

    def test_a_not_ready_reader_is_accepted_since_it_has_no_readiness_probe(self):
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1", ready=False))
        exec_responses = {
            "p1": [engine_plan("prefill")],
            "d1": [engine_plan("decode")],
            "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
        }
        status, written = self._run_baseline(engine_pods, counter_pods, exec_responses)
        self.assertEqual(status, 0)
        self.assertTrue(written)

    def test_a_terminating_reader_is_not_used_since_it_is_gone_before_the_run_ends(self):
        # A reader left by the previous run's cleanup is still phase Running
        # until it stops; the check after the run could not read it again.
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1", terminating=True))
        exec_responses = {
            "p1": [engine_plan("prefill")],
            "d1": [engine_plan("decode")],
        }
        status, written = self._run_baseline(engine_pods, counter_pods, exec_responses)
        self.assertEqual(status, 1)
        self.assertFalse(written)


class BaselineCounterReaderTests(unittest.TestCase):
    def test_a_node_without_a_counter_reader_fails(self):
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-2"))
        # Only node-1 has a counter reader; node-2 has none.
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        fake = FakeKubectl(
            pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods},
            exec_responses={
                "p1": [engine_plan("prefill")],
                "d1": [engine_plan("decode")],
                "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, baseline_argv(out))
            self.assertFalse(out.exists())
        self.assertEqual(status, 1)

    def test_before_bytes_is_keyed_by_reader_pod(self):
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        fake = FakeKubectl(
            pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods},
            exec_responses={
                "p1": [engine_plan("prefill")],
                "d1": [engine_plan("decode")],
                "reader-node-1": [{"/sys/.../rdma_write_bytes": 500}],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, baseline_argv(out))
            doc = json.loads(out.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(doc["before_bytes"], {"reader-node-1": {"/sys/.../rdma_write_bytes": 500}})
        self.assertEqual(doc["counter_pods"], {"node-1": "reader-node-1"})

    def test_a_reader_with_no_rdma_counter_key_fails_naming_the_node(self):
        # A reader whose counter read has no key ending rdma_write_bytes
        # or rdma_read_bytes refuses with exit 1, stderr naming the node.
        engine_pods = pods_list(pod("p1", "u1", "node-1"), pod("d1", "u2", "node-1"))
        counter_pods = pods_list(pod("reader-node-1", "ur", "node-1"))
        fake = FakeKubectl(
            pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods},
            exec_responses={
                "p1": [engine_plan("prefill")],
                "d1": [engine_plan("decode")],
                # No key ends in rdma_write_bytes or rdma_read_bytes.
                "reader-node-1": [{"/sys/.../some_other_counter": 0}],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                try:
                    status, _out, err = run_main(verify_transport.main, baseline_argv(out))
                except AssertionError as exc:
                    self.assertIn("node-1", str(exc))
                    self.assertFalse(out.exists())
                    return
            self.assertEqual(status, 1)
            self.assertIn("node-1", err)
            self.assertFalse(out.exists())


class BaselinePrefillNodesTests(unittest.TestCase):
    def test_prefill_nodes_lists_only_the_nodes_hosting_a_prefill_engine(self):
        # Two prefill engines (node-1, node-3), one decode engine (node-2):
        # prefill_nodes must be the sorted list of just the prefill-hosting
        # nodes, excluding the decode node.
        engine_pods = pods_list(
            pod("p1", "u1", "node-1", role="prefill"),
            pod("p2", "u2", "node-3", role="prefill"),
            pod("d1", "u3", "node-2", role="decode"),
        )
        counter_pods = pods_list(
            pod("reader-node-1", "ur1", "node-1"),
            pod("reader-node-2", "ur2", "node-2"),
            pod("reader-node-3", "ur3", "node-3"),
        )
        fake = FakeKubectl(
            pods_by_selector={SELECTOR: engine_pods, COUNTER_SELECTOR: counter_pods},
            exec_responses={
                "p1": [engine_plan("prefill")],
                "p2": [engine_plan("prefill")],
                "d1": [engine_plan("decode")],
                "reader-node-1": [{"/sys/.../rdma_write_bytes": 0}],
                "reader-node-2": [{"/sys/.../rdma_write_bytes": 0}],
                "reader-node-3": [{"/sys/.../rdma_write_bytes": 0}],
            },
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, baseline_argv(out))
            doc = json.loads(out.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(doc["prefill_nodes"], ["node-1", "node-3"])


def make_baseline(placement, shm_off, before_bytes, counter_pods, prefill_nodes=None):
    return {
        "selector": SELECTOR,
        "counter_selector": COUNTER_SELECTOR,
        "namespace": NS,
        "roles": {"p1": "prefill", "d1": "decode"},
        "nodes": {"p1": "node-1", "d1": "node-1" if placement == "same-node" else "node-2"},
        "launches": {"p1": engine_plan("prefill"), "d1": engine_plan("decode")},
        "placement": placement,
        "efa_shm_transfer_disabled": shm_off,
        "counter_pods": counter_pods,
        "before_bytes": before_bytes,
        # p1 (prefill) is always on node-1 in these baselines, so the
        # default scopes the delta sum to node-1's reader only.
        "prefill_nodes": prefill_nodes if prefill_nodes is not None else ["node-1"],
    }


class CheckStatusTests(unittest.TestCase):
    def _run_check(self, baseline, after_by_reader):
        # `check` re-reads the reader pods; the implementation may do that
        # through `exec` again, or first confirm each reader pod is still
        # `Running` via a plain `get pods <name>`. Answer both so the test
        # does not pin down which one a correct implementation chooses.
        pods_by_selector = {
            reader: pods_list(pod(reader, f"ur-{reader}", node, phase="Running"))
            for node, reader in baseline["counter_pods"].items()
        }
        pods_by_selector[baseline["counter_selector"]] = pods_list(
            *(pod(reader, f"ur-{reader}", node, phase="Running") for node, reader in baseline["counter_pods"].items())
        )
        fake = FakeKubectl(
            pods_by_selector=pods_by_selector,
            exec_responses={reader: [counters] for reader, counters in after_by_reader.items()},
        )
        with tempfile.TemporaryDirectory() as d:
            baseline_path, out = Path(d) / "baseline.json", Path(d) / "check.json"
            baseline_path.write_text(json.dumps(baseline))
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, ["check", "--baseline", str(baseline_path), "--output", str(out)])
            doc = json.loads(out.read_text())
        return status, doc

    def test_same_node_with_shm_on_and_a_positive_delta_is_validated_selectors_only(self):
        baseline = make_baseline("same-node", shm_off=False, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 5000}})
        self.assertEqual(status, 0)
        self.assertEqual(doc["status"], "VALIDATED-SELECTORS-ONLY")
        self.assertEqual(doc["rdma_counter_delta_bytes"], 4000)

    def test_same_node_with_shm_off_and_a_positive_delta_is_validated(self):
        baseline = make_baseline("same-node", shm_off=True, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 5000}})
        self.assertEqual(status, 0)
        self.assertEqual(doc["status"], "VALIDATED")

    def test_separate_nodes_sum_is_scoped_to_prefill_nodes_only(self):
        # The delta sum is over the readers of prefill_nodes only:
        # node-1 is prefill (counted); node-2 is decode (ignored),
        # even though its reader also shows a rise.
        baseline = make_baseline("separate-nodes", shm_off=False,
                                  before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}, "reader-node-2": {"rdma_write_bytes": 0}},
                                  counter_pods={"node-1": "reader-node-1", "node-2": "reader-node-2"},
                                  prefill_nodes=["node-1"])
        status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 5000}, "reader-node-2": {"rdma_write_bytes": 2000}})
        self.assertEqual(status, 0)
        self.assertEqual(doc["status"], "VALIDATED")
        self.assertEqual(doc["rdma_counter_delta_bytes"], 4000, "the decode node's (node-2) rise must not be added in")

    def test_a_decode_node_rise_alone_does_not_validate_the_transport(self):
        # A KV transfer increments the RDMA counters of the *sending*
        # (prefill) node only, so a rise on
        # the decode node's reader, with none on the prefill node's, must
        # not be mistaken for a validated transfer.
        baseline = make_baseline("separate-nodes", shm_off=False,
                                  before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}, "reader-node-2": {"rdma_write_bytes": 0}},
                                  counter_pods={"node-1": "reader-node-1", "node-2": "reader-node-2"},
                                  prefill_nodes=["node-1"])
        status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 1000}, "reader-node-2": {"rdma_write_bytes": 50000}})
        self.assertEqual(status, 0)
        self.assertEqual(doc["rdma_counter_delta_bytes"], 0)
        self.assertEqual(doc["status"], "UNVALIDATED")
        self.assertEqual(doc["reason"], "the EFA RDMA byte counters did not move on node-1")

    def test_a_zero_delta_is_unvalidated(self):
        baseline = make_baseline("separate-nodes", shm_off=True, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 1000}})
        self.assertEqual(status, 0)
        self.assertEqual(doc["status"], "UNVALIDATED")
        self.assertEqual(doc["rdma_counter_delta_bytes"], 0)
        # The exact reason text: "the EFA RDMA byte counters did not
        # move on <node>[, <node>...]".
        self.assertEqual(doc["reason"], "the EFA RDMA byte counters did not move on node-1")

    def test_a_validated_status_has_a_null_reason(self):
        baseline = make_baseline("separate-nodes", shm_off=True, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        _status, doc = self._run_check(baseline, {"reader-node-1": {"rdma_write_bytes": 9000}})
        self.assertEqual(doc["status"], "VALIDATED")
        self.assertIsNone(doc["reason"])

    def test_a_gone_reader_pods_exact_reason_names_the_pod_and_exit_code(self):
        # The exact reason text: "could not read the counters again on
        # <reader pod>: exit <returncode>" (no command text) -- not just
        # "some non-null reason".
        baseline = make_baseline("same-node", shm_off=True, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        fake = FakeKubectl(gone_pods={"reader-node-1": 1})
        with tempfile.TemporaryDirectory() as d:
            baseline_path, out = Path(d) / "baseline.json", Path(d) / "check.json"
            baseline_path.write_text(json.dumps(baseline))
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, ["check", "--baseline", str(baseline_path), "--output", str(out)])
            doc = json.loads(out.read_text())
        self.assertEqual(status, 0, "a gone reader is UNVALIDATED, not a crashed run")
        self.assertEqual(doc["status"], "UNVALIDATED")
        self.assertEqual(doc["reason"], "could not read the counters again on reader-node-1: exit 1")

    def test_a_gone_reader_pods_reason_echoes_its_own_exit_code(self):
        baseline = make_baseline("same-node", shm_off=True, before_bytes={"reader-node-1": {"rdma_write_bytes": 1000}},
                                  counter_pods={"node-1": "reader-node-1"})
        fake = FakeKubectl(gone_pods={"reader-node-1": 7})
        with tempfile.TemporaryDirectory() as d:
            baseline_path, out = Path(d) / "baseline.json", Path(d) / "check.json"
            baseline_path.write_text(json.dumps(baseline))
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, ["check", "--baseline", str(baseline_path), "--output", str(out)])
            doc = json.loads(out.read_text())
        self.assertEqual(doc["reason"], "could not read the counters again on reader-node-1: exit 7")


def make_multi_prefill_baseline(prefill_nodes, decode_node, counter_pods, before_bytes):
    """A `check --baseline` doc with more than one prefill node, for the
    per-node validation rule. `check` only reads these fields off the
    baseline FILE; it never recomputes roles/placement itself."""
    nodes = {f"p{i}": node for i, node in enumerate(prefill_nodes)}
    nodes["d1"] = decode_node
    roles = {name: "prefill" for name in nodes if name != "d1"}
    roles["d1"] = "decode"
    return {
        "selector": SELECTOR,
        "counter_selector": COUNTER_SELECTOR,
        "namespace": NS,
        "roles": roles,
        "nodes": nodes,
        "launches": {name: engine_plan("prefill" if roles[name] == "prefill" else "decode") for name in nodes},
        "placement": "separate-nodes",
        "efa_shm_transfer_disabled": False,
        "counter_pods": counter_pods,
        "before_bytes": before_bytes,
        "prefill_nodes": sorted(prefill_nodes),
    }


class MultiPrefillNodeCheckTests(unittest.TestCase):
    """Status is UNVALIDATED when any prefill node's reader shows no
    positive delta, and the reason names it/them (sorted). This is a
    per-node check, not merely the cross-node sum (CheckStatusTests above
    already covers the single-prefill-node case, where the two readings
    cannot be told apart)."""

    def _run_check(self, baseline, after_by_reader):
        pods_by_selector = {
            reader: pods_list(pod(reader, f"ur-{reader}", node, phase="Running"))
            for node, reader in baseline["counter_pods"].items()
        }
        pods_by_selector[baseline["counter_selector"]] = pods_list(
            *(pod(reader, f"ur-{reader}", node, phase="Running") for node, reader in baseline["counter_pods"].items())
        )
        fake = FakeKubectl(
            pods_by_selector=pods_by_selector,
            exec_responses={reader: [counters] for reader, counters in after_by_reader.items()},
        )
        with tempfile.TemporaryDirectory() as d:
            baseline_path, out = Path(d) / "baseline.json", Path(d) / "check.json"
            baseline_path.write_text(json.dumps(baseline))
            with patched_kubectl(verify_transport, fake):
                status, _out, _err = run_main(verify_transport.main, ["check", "--baseline", str(baseline_path), "--output", str(out)])
            doc = json.loads(out.read_text())
        return status, doc

    def test_one_non_moving_prefill_node_is_unvalidated_even_though_the_total_sum_is_positive(self):
        baseline = make_multi_prefill_baseline(
            prefill_nodes=["node-1", "node-3"], decode_node="node-2",
            counter_pods={"node-1": "reader-node-1", "node-2": "reader-node-2", "node-3": "reader-node-3"},
            before_bytes={"reader-node-1": {"rdma_write_bytes": 0}, "reader-node-2": {"rdma_write_bytes": 0}, "reader-node-3": {"rdma_write_bytes": 0}},
        )
        status, doc = self._run_check(baseline, {
            "reader-node-1": {"rdma_write_bytes": 5000},  # moved
            "reader-node-3": {"rdma_write_bytes": 0},     # did not move
            "reader-node-2": {"rdma_write_bytes": 999},   # decode, irrelevant
        })
        self.assertEqual(status, 0)
        # The cross-node sum over prefill nodes (5000 + 0 = 5000) is
        # positive, but node-3 alone did not move, so the overall status
        # must still be UNVALIDATED (a sum-only check would wrongly pass).
        self.assertEqual(doc["rdma_counter_delta_bytes"], 5000)
        self.assertEqual(doc["status"], "UNVALIDATED")
        self.assertEqual(doc["reason"], "the EFA RDMA byte counters did not move on node-3")

    def test_both_non_moving_prefill_nodes_are_named_together_sorted(self):
        baseline = make_multi_prefill_baseline(
            prefill_nodes=["node-3", "node-1"], decode_node="node-2",
            counter_pods={"node-1": "reader-node-1", "node-2": "reader-node-2", "node-3": "reader-node-3"},
            before_bytes={"reader-node-1": {"rdma_write_bytes": 0}, "reader-node-2": {"rdma_write_bytes": 0}, "reader-node-3": {"rdma_write_bytes": 0}},
        )
        status, doc = self._run_check(baseline, {
            "reader-node-1": {"rdma_write_bytes": 0},
            "reader-node-3": {"rdma_write_bytes": 0},
            "reader-node-2": {"rdma_write_bytes": 0},
        })
        self.assertEqual(status, 0)
        self.assertEqual(doc["rdma_counter_delta_bytes"], 0)
        self.assertEqual(doc["status"], "UNVALIDATED")
        self.assertEqual(doc["reason"], "the EFA RDMA byte counters did not move on node-1, node-3")

    def test_every_prefill_node_moving_is_validated_as_before(self):
        baseline = make_multi_prefill_baseline(
            prefill_nodes=["node-1", "node-3"], decode_node="node-2",
            counter_pods={"node-1": "reader-node-1", "node-2": "reader-node-2", "node-3": "reader-node-3"},
            before_bytes={"reader-node-1": {"rdma_write_bytes": 0}, "reader-node-2": {"rdma_write_bytes": 0}, "reader-node-3": {"rdma_write_bytes": 0}},
        )
        status, doc = self._run_check(baseline, {
            "reader-node-1": {"rdma_write_bytes": 3000},
            "reader-node-3": {"rdma_write_bytes": 2000},
            "reader-node-2": {"rdma_write_bytes": 0},
        })
        self.assertEqual(status, 0)
        self.assertEqual(doc["status"], "VALIDATED")
        self.assertEqual(doc["rdma_counter_delta_bytes"], 5000)
        self.assertIsNone(doc["reason"])


if __name__ == "__main__":
    unittest.main()
