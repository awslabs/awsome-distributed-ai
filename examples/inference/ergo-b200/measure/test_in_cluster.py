"""What the in-cluster harness driver (in_cluster.py) runs, refuses and records, and one full run against a mock engine."""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import in_cluster
from traffic import MODEL, REVISION

ENV = {"ROUTER_URL": "http://router:30080", "TOKENIZER_MODEL": "/models/m", "TOKENIZER_REVISION": "", "GENERATOR": "generate_long_context.py",
       "RAMP_ARGS": "--architecture disaggregated --instance-type t --region r --evidence-scope local-mock --gpus 8 --rates 0.5 1",
       "VERIFY_SELECTOR": "", "COUNTER_SELECTOR": "", "POD_NAMESPACE": "ns", "KUBECTL_VERSION": "v1.37.0", "KUBECTL_SHA256": "0" * 64}


class EngineLog(BaseHTTPRequestHandler):
    """An SGLang /generate stream that emits the requested number of tokens and logs each rid like --log-requests."""
    log = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        EngineLog.log.append(f"Receive: obj=GenerateReqInput(rid='{body.get('rid')}')")
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        n = body['sampling_params']['max_new_tokens']
        for count in (1, n // 2, n):
            self.wfile.write(('data: ' + json.dumps({'text': 'x' * count, 'meta_info': {'completion_tokens': count, 'cached_tokens': 0}}) + '\n\n').encode())
            self.wfile.flush()
        self.wfile.write(b'data: [DONE]\n\n')
        EngineLog.log.append(f"Finish: rid='{body.get('rid')}'")


class SettingsTests(unittest.TestCase):
    def test_the_ramp_arguments_are_split_and_a_local_tokenizer_records_revision_local(self):
        s = in_cluster.settings(ENV)
        self.assertEqual(s["ramp_args"][:2], ["--architecture", "disaggregated"])
        self.assertEqual(s["revision"], "local")

    def test_values_the_driver_sets_itself_or_cannot_use_are_refused_before_anything_runs(self):
        for change, message in ((dict(RAMP_ARGS=ENV["RAMP_ARGS"] + " --url http://other"), "--url"),
                                (dict(RAMP_ARGS=ENV["RAMP_ARGS"] + " --output=/tmp"), "--output=/tmp"),
                                (dict(GENERATOR="collect.py"), "GENERATOR"),
                                (dict(ROUTER_URL="router:30080"), "ROUTER_URL"),
                                (dict(TOKENIZER_MODEL=""), "TOKENIZER_MODEL"),
                                (dict(COUNTER_SELECTOR="app=efa-counter-reader"), "COUNTER_SELECTOR"),
                                (dict(VERIFY_SELECTOR="app=ergo-pd", KUBECTL_SHA256=""), "KUBECTL_SHA256")):
            with self.subTest(change=change), self.assertRaisesRegex(in_cluster.SettingsError, re.escape(message)):
                in_cluster.settings({**ENV, **change})


class PlanTests(unittest.TestCase):
    def test_without_a_selector_the_job_generates_traffic_then_ramps_into_the_results(self):
        steps = in_cluster.plan(in_cluster.settings(ENV), "/results", python="py")
        self.assertEqual([s[0] for s in steps], ["traffic", "ramp"])
        self.assertEqual(steps[0][1], ["py", "generate_long_context.py", "--output", "/results/traffic.json", "--model", "/models/m", "--revision", "local"])
        self.assertEqual(steps[1][1][:8], ["py", "ramp.py", "--traffic", "/results/traffic.json", "--url", "http://router:30080", "--output", "/results"])
        self.assertEqual(steps[1][1][8:], ENV["RAMP_ARGS"].split())
        self.assertEqual(steps[1][2], Path("/results/ramp-summary.jsonl"))

    def test_a_selector_adds_the_transport_check_first_with_the_counter_readers(self):
        s = in_cluster.settings({**ENV, "VERIFY_SELECTOR": "app=ergo-pd", "COUNTER_SELECTOR": "app=efa-counter-reader"})
        name, argv, _ = in_cluster.plan(s, "/results", python="py")[0]
        self.assertEqual(name, "verify-transport")
        self.assertEqual(argv, ["py", "verify_transport.py", "--selector", "app=ergo-pd", "--namespace", "ns", "--context", "in-cluster",
                                "--url", "http://router:30080", "--model", "/models/m", "--revision", "local",
                                "--counter-selector", "app=efa-counter-reader", "--output", "/results/verify-transport.json"])

    def test_the_job_instance_type_is_recorded_by_the_transport_check(self):
        s = in_cluster.settings({**ENV, "VERIFY_SELECTOR": "app=ergo-pd", "INSTANCE_TYPE": "p6-b200.48xlarge"})
        argv = in_cluster.plan(s, "/results", python="py")[0][1]
        self.assertEqual(argv[argv.index("--instance-type") + 1], "p6-b200.48xlarge")
        with self.assertRaises(in_cluster.SettingsError):
            in_cluster.settings({**ENV, "VERIFY_SELECTOR": "app=x", "VERIFY_ARGS": "--instance-type other"})

    def test_verify_args_are_split_onto_the_transport_check_and_cannot_repeat_driver_arguments(self):
        s = in_cluster.settings({**ENV, "VERIFY_SELECTOR": "app=ergo-pd", "VERIFY_ARGS": "--engine vllm --served-model-name m"})
        argv = in_cluster.plan(s, "/results", python="py")[0][1]
        i = argv.index("--engine")
        self.assertEqual(argv[i:i + 4], ["--engine", "vllm", "--served-model-name", "m"])
        for env in ({"VERIFY_ARGS": "--engine vllm"}, {"VERIFY_SELECTOR": "app=x", "VERIFY_ARGS": "--url=http://other"}):
            with self.subTest(env=env), self.assertRaises(in_cluster.SettingsError):
                in_cluster.settings({**ENV, **env})


class RunTests(unittest.TestCase):
    def _run(self, codes):
        calls = []

        def runner(argv, **kwargs):
            calls.append(argv[1])
            return SimpleNamespace(returncode=codes[argv[1]], stdout='{"summary": {}}\n' if "stdout" in kwargs else None)
        s = in_cluster.settings({**ENV, "VERIFY_SELECTOR": "app=ergo-pd"})
        with tempfile.TemporaryDirectory() as d, patch("sys.stdout", io.StringIO()):
            record = in_cluster.run(in_cluster.plan(s, d, python="py"), d, runner=runner)
            stored = json.loads((Path(d) / "harness.json").read_text())
            summary = (Path(d) / "ramp-summary.jsonl").read_text() if (Path(d) / "ramp-summary.jsonl").exists() else None
        self.assertEqual(record, stored)
        return calls, record, summary

    def test_a_failed_transport_check_still_measures_but_fails_the_job(self):
        calls, record, summary = self._run({"verify_transport.py": 1, "generate_long_context.py": 0, "ramp.py": 0})
        self.assertEqual(calls, ["verify_transport.py", "generate_long_context.py", "ramp.py"])
        self.assertFalse(record["ok"])
        self.assertEqual(summary, '{"summary": {}}\n')

    def test_a_failed_traffic_step_stops_before_the_ramp(self):
        calls, record, _ = self._run({"verify_transport.py": 0, "generate_long_context.py": 2, "ramp.py": 0})
        self.assertEqual(calls, ["verify_transport.py", "generate_long_context.py"])
        self.assertEqual([(x["name"], x["returncode"]) for x in record["steps"]], [("verify-transport", 0), ("traffic", 2)])

    def test_every_step_passing_is_ok(self):
        _, record, _ = self._run({"verify_transport.py": 0, "generate_long_context.py": 0, "ramp.py": 0})
        self.assertTrue(record["ok"])


class KubectlTests(unittest.TestCase):
    def test_kubectl_is_refused_unless_its_checksum_is_the_pinned_one(self):
        with tempfile.TemporaryDirectory() as d:
            opener = lambda url: io.BytesIO(b"binary")
            with self.assertRaisesRegex(RuntimeError, "expected"):
                in_cluster.fetch_kubectl("v1.37.0", "0" * 64, Path(d) / "kubectl", opener=opener)
            self.assertFalse((Path(d) / "kubectl").exists())
            good = hashlib.sha256(b"binary").hexdigest()
            path = in_cluster.fetch_kubectl("v1.37.0", good, Path(d) / "kubectl", opener=opener)
            self.assertTrue(os.access(path, os.X_OK))

    def test_the_kubeconfig_names_the_in_cluster_context_and_reads_the_token_from_its_file(self):
        with tempfile.TemporaryDirectory() as d:
            doc = json.loads(Path(in_cluster.kubeconfig("ns", Path(d) / "k", Path("/sa"))).read_text())
        self.assertEqual(doc["current-context"], "in-cluster")
        self.assertEqual(doc["contexts"][0]["context"]["namespace"], "ns")
        self.assertEqual(doc["users"][0]["user"], {"tokenFile": "/sa/token"})
        self.assertNotIn("token", doc["users"][0]["user"])


class EndToEndTests(unittest.TestCase):
    def test_the_driver_measures_a_mock_engine_and_e2e_check_passes_on_its_results(self):
        EngineLog.log = []
        server = ThreadingHTTPServer(('127.0.0.1', 0), EngineLog)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = {**os.environ, "ROUTER_URL": f"http://127.0.0.1:{server.server_port}", "TOKENIZER_MODEL": MODEL, "TOKENIZER_REVISION": REVISION,
               "GENERATOR": "generate_long_context.py", "VERIFY_SELECTOR": "", "COUNTER_SELECTOR": "",
               "RAMP_ARGS": "--architecture unified --instance-type test --region test --evidence-scope local-mock --gpus 1 --rates 2 --duration-s 2 --timeout-s 30"}
        try:
            with tempfile.TemporaryDirectory() as d:
                results = Path(d) / "results"
                driver = subprocess.run([sys.executable, "in_cluster.py", "--results", str(results)], env=env, capture_output=True, text=True)
                self.assertEqual(driver.returncode, 0, driver.stdout + driver.stderr)
                (Path(d) / "engine.log").write_text("\n".join(EngineLog.log))
                collect = subprocess.run([sys.executable, "collect.py", "--runs", str(results), "--output", str(Path(d) / "collected")], capture_output=True, text=True)
                self.assertEqual(collect.returncode, 0, collect.stdout + collect.stderr)
                check = subprocess.run([sys.executable, "e2e_check.py", "--results", str(results), "--engine-log", str(Path(d) / "engine.log"),
                                        "--collected", str(Path(d) / "collected")], capture_output=True, text=True)
                lines = [json.loads(x) for x in check.stdout.splitlines()]
                self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
                self.assertEqual([x.get("check") for x in lines[:-1]], ["harness", "completed", "jsonl", "join", "collected"])
                self.assertEqual(lines[-1], {"result": "PASS"})
                self.assertGreater(lines[1]["files"]["2-measured.json"]["completed_calls"], 0)
                self.assertEqual(sorted(p.name for p in results.iterdir()),
                                 ["2-measured.json", "2-measured.jsonl", "2-warmup.json", "harness.json", "ramp-summary.jsonl", "traffic.json"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
