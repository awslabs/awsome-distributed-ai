"""verify_transport.py --selector: what it reads from the pods and which status it gives, with kubectl faked."""
import argparse
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('verify_transport', 'verify_transport.py')
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)

COUNTER = '/sys/class/infiniband/rdmap{}/ports/1/hw_counters/rdma_write_bytes'


def _pod(name, node, labels=None):
    return {"metadata": {"name": name, "labels": labels or {}}, "spec": {"nodeName": node}, "status": {"phase": "Running"}}


class FakeCluster:
    """Answers the kubectl calls selector mode makes: pod lists, the engine's launch plan, versions and counters."""

    def __init__(self, engines, readers=(), shm="0", backend="LIBFABRIC", written=50338048, engine="sglang"):
        self.engines, self.readers, self.shm, self.backend, self.written = engines, list(readers), shm, backend, written
        self.engine = engine
        self.smoke_api = None
        self.reads = {}
        self.calls = []

    def __call__(self, c, *args, **kwargs):
        self.calls.append(args)
        if args[:2] == ("get", "pods"):
            items = self.readers if args[3].startswith("app=efa-counter-reader") else [p for p, _ in self.engines]
            return SimpleNamespace(stdout=json.dumps({"items": items}))
        name, code = args[1], args[-1]
        if code == vt.PROC_PLAN:
            if self.engine == "vllm":
                kv = {"kv_connector": "NixlConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"backends": [self.backend]}}
                argv = ["/usr/bin/python3", "/usr/local/bin/vllm", "serve", "/models/m", "--kv-transfer-config", json.dumps(kv)]
                env = {"FI_PROVIDER": "efa", "FI_EFA_ENABLE_SHM_TRANSFER": self.shm}
                return SimpleNamespace(stdout=json.dumps({"args": argv, "env": env}))
            role = dict((p["metadata"]["name"], r) for p, r in self.engines)[name]
            argv = ["python3", "-m", "sglang.launch_server", "--disaggregation-mode", role, "--disaggregation-transfer-backend", "nixl"]
            env = {"SGLANG_DISAGGREGATION_NIXL_BACKEND": self.backend, "FI_PROVIDER": "efa", "FI_EFA_ENABLE_SHM_TRANSFER": self.shm}
            return SimpleNamespace(stdout=json.dumps({"args": argv, "env": env}))
        if code == vt.INSTALLED:
            return SimpleNamespace(stdout=json.dumps({"installed_versions": {"sglang": "x", "nixl": "1.6.0"}}))
        if self.engine == "vllm" and "inspect_vllm_image" in code:
            return SimpleNamespace(stdout=json.dumps({"installed_versions": {"vllm": "x", "nixl": "1.6.0"}}))
        if code == vt.COUNTERS:
            # Every pod that is read twice sees `written` more bytes the second time.
            n = self.reads[name] = self.reads.get(name, -1) + 1
            return SimpleNamespace(stdout=json.dumps({COUNTER.format(0): 1000 + n * self.written}))
        raise AssertionError(f"unexpected kubectl call {args}")


def _args(d, **kw):
    a = dict(selector="app=ergo-pd", container="sglang", namespace="ns", context="ctx", model="/models/m", revision="local",
             instance_type="p6-b200.48xlarge", counter_selector="app=efa-counter-reader", url="http://router:30080", output=str(Path(d) / "v.json"),
             engine="sglang", api=None, served_model_name=None, role_label="llm-d.ai/role")
    a.update(kw)
    return argparse.Namespace(**a)


def _verify(cluster, **kw):
    async def smoke(c, url, **api):
        cluster.smoke_api = api
        return {"ok": True}
    with tempfile.TemporaryDirectory() as d, patch.object(vt, "kubectl", cluster), patch.object(vt, "smoke", smoke), \
            contextlib.redirect_stdout(io.StringIO()):
        try:
            vt.selector_mode(_args(d, **kw))
            exited = None
        except SystemExit as exc:
            exited = exc.code
        return json.loads(Path(d, "v.json").read_text()), exited


SAME_NODE = [(_pod("prefill-0", "n1"), "prefill"), (_pod("decode-0", "n1"), "decode")]
READER = _pod("efa-counter-reader-x", "n1")


class SelectorModeTests(unittest.TestCase):
    def test_same_node_with_shm_off_and_moving_counters_on_the_host_reader_is_validated(self):
        cluster = FakeCluster(SAME_NODE, readers=[READER])
        result, exited = _verify(cluster)
        self.assertIsNone(exited)
        self.assertEqual((result["status"], result["placement"], result["efa_shm_transfer_disabled"]), ("VALIDATED", "same-node", True))
        self.assertEqual(result["rdma_counter_delta_bytes"], 50338048)
        self.assertEqual(result["roles"], {"prefill-0": "prefill", "decode-0": "decode"})
        # The counters are read from the hostNetwork reader, not from the engine pods.
        self.assertEqual(result["counters_read_from"], ["efa-counter-reader-x"])
        self.assertFalse([c for c in cluster.calls if c[0] == "exec" and c[1] != "efa-counter-reader-x" and c[-1] == vt.COUNTERS])

    def test_same_node_with_shm_on_is_selectors_only_even_with_moving_counters(self):
        result, exited = _verify(FakeCluster(SAME_NODE, readers=[READER], shm="1"))
        self.assertEqual((result["status"], exited), ("VALIDATED-SELECTORS-ONLY", None))

    def test_flat_counters_are_unvalidated_and_exit_non_zero(self):
        result, exited = _verify(FakeCluster(SAME_NODE, readers=[READER], written=0))
        self.assertEqual((result["status"], exited), ("UNVALIDATED", 1))

    def test_separate_nodes_read_one_reader_per_node_and_need_a_positive_delta(self):
        engines = [(_pod("prefill-0", "n1"), "prefill"), (_pod("decode-0", "n2"), "decode")]
        result, _ = _verify(FakeCluster(engines, readers=[READER, _pod("efa-counter-reader-y", "n2")]))
        self.assertEqual((result["status"], result["placement"]), ("VALIDATED", "separate-nodes"))
        self.assertEqual(result["counters_read_from"], ["efa-counter-reader-x", "efa-counter-reader-y"])
        self.assertEqual(result["rdma_counter_delta_bytes"], 2 * 50338048)

    def test_wrong_inputs_stop_before_any_request(self):
        cases = {
            "no reader on the engines' node": (FakeCluster(SAME_NODE, readers=[_pod("efa-counter-reader-y", "n2")]), {}),
            "no decode engine": (FakeCluster(SAME_NODE[:1], readers=[READER]), {}),
            "another NIXL backend": (FakeCluster(SAME_NODE, readers=[READER], backend="UCX"), {}),
        }
        for name, (cluster, kw) in cases.items():
            with self.subTest(name=name), self.assertRaises(AssertionError):
                _verify(cluster, **kw)

    def test_without_counter_readers_the_engine_pods_are_read_and_an_empty_snapshot_is_refused(self):
        class NoCounters(FakeCluster):
            def __call__(self, c, *args, **kwargs):
                if args[-1] == vt.COUNTERS:
                    return SimpleNamespace(stdout="{}")
                return super().__call__(c, *args, **kwargs)
        with self.assertRaisesRegex(AssertionError, "counter-selector"):
            _verify(NoCounters(SAME_NODE), counter_selector=None)


def _vllm_pod(name, node, role):
    return _pod(name, node, {"llm-d.ai/role": role})


VLLM_SAME_NODE = [(_vllm_pod("prefill-0", "n1", "prefill"), "prefill"), (_vllm_pod("decode-0", "n1", "decode"), "decode")]


class VllmSelectorModeTests(unittest.TestCase):
    """vLLM names NIXL and its backend in --kv-transfer-config and the role only in the router's pod label."""

    def test_nixl_over_libfabric_with_moving_counters_is_validated_and_the_smoke_request_is_openai(self):
        cluster = FakeCluster(VLLM_SAME_NODE, readers=[READER], engine="vllm")
        result, exited = _verify(cluster, engine="vllm", container="vllm", served_model_name="m")
        self.assertEqual((result["status"], exited, result["engine"]), ("VALIDATED", None, "vllm"))
        self.assertEqual(result["roles"], {"prefill-0": "prefill", "decode-0": "decode"})
        self.assertEqual(cluster.smoke_api, {"api": "openai", "model": "m"})

    def test_the_ucx_default_a_missing_role_label_or_a_missing_model_name_is_refused(self):
        unlabeled = [(_pod("prefill-0", "n1"), "prefill"), (_vllm_pod("decode-0", "n1", "decode"), "decode")]
        cases = {"UCX backend": (FakeCluster(VLLM_SAME_NODE, readers=[READER], engine="vllm", backend="UCX"), AssertionError, {}),
                 "no role label": (FakeCluster(unlabeled, readers=[READER], engine="vllm"), AssertionError, {}),
                 "no served model name": (FakeCluster(VLLM_SAME_NODE, readers=[READER], engine="vllm"), SystemExit, {"served_model_name": None})}
        for name, (cluster, error, kw) in cases.items():
            with self.subTest(name=name), self.assertRaises(error):
                vt_args = {"engine": "vllm", "container": "vllm", "served_model_name": "m", **kw}
                with tempfile.TemporaryDirectory() as d, patch.object(vt, "kubectl", cluster), contextlib.redirect_stdout(io.StringIO()):
                    vt.selector_mode(_args(d, **vt_args))

    def test_both_spellings_of_the_kv_transfer_config_are_read(self):
        kv = {"kv_connector": "NixlConnector"}
        self.assertEqual(vt.vllm_kv_transfer_config(["vllm", "serve", "--kv-transfer-config", json.dumps(kv)]), kv)
        self.assertEqual(vt.vllm_kv_transfer_config(["vllm", "serve", "--kv-transfer-config=" + json.dumps(kv)]), kv)
        self.assertIsNone(vt.vllm_kv_transfer_config(["vllm", "serve"]))


class PlacementTests(unittest.TestCase):
    def test_any_prefill_engine_sharing_a_node_with_a_decode_engine_is_same_node(self):
        roles = {"p0": "prefill", "d0": "decode", "d1": "decode"}
        mixed = [_pod("p0", "n1"), _pod("d0", "n1"), _pod("d1", "n2")]
        apart = [_pod("p0", "n1"), _pod("d0", "n2"), _pod("d1", "n3")]
        self.assertEqual(vt.classify_placement(mixed, roles), "same-node")
        self.assertEqual(vt.classify_placement(apart, roles), "separate-nodes")

    def test_a_shared_node_with_shm_on_is_not_validated_even_when_other_engines_are_apart(self):
        engines = [(_pod("prefill-0", "n1"), "prefill"), (_pod("decode-0", "n1"), "decode"), (_pod("decode-1", "n2"), "decode")]
        readers = [_pod("reader-n1", "n1", {"app": "efa-counter-reader"}), _pod("reader-n2", "n2", {"app": "efa-counter-reader"})]
        result, _ = _verify(FakeCluster(engines, readers=readers, shm="1"))
        self.assertEqual((result["placement"], result["status"]), ("same-node", "VALIDATED-SELECTORS-ONLY"))


if __name__ == "__main__":
    unittest.main()
