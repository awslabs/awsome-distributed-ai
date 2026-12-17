"""What e2e_check.py accepts and what makes it fail."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import e2e_check
from benchmark import JSONL_FIELDS


def _call(rid, ok=True, t=1000.0):
    row = {k: 1 for k in JSONL_FIELDS}
    # Without an engine-reported id the rid is the join key.
    row["engine_request_id"] = None
    row.update(rid=rid, ok=ok, sent=True, error=None if ok else "HTTPStatusError", scheduled_send_unix_s=t, actual_send_unix_s=t + .01,
               first_token_unix_s=t + .1, end_unix_s=t + 1)
    return row


def _ramp_argv(*rates):
    return ["python3", "ramp.py", "--traffic", "traffic.json", "--url", "http://router:8000", "--output", "/results",
            "--architecture", "disaggregated", *(["--rates", *rates] if rates else [])]


def _write_rate(r, rate, calls):
    completed = sum(c["ok"] for c in calls)
    summary = {"planned_calls": len(calls), "sent_calls": len(calls), "completed_calls": completed, "failed_or_skipped_calls": len(calls) - completed}
    (r / f"{rate}-measured.json").write_text(json.dumps({"metadata": {}, "summary": summary, "requests": calls}))
    (r / f"{rate}-measured.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))


def _results(d, calls, harness_ok=True, transport=None, steps=None):
    """A results directory as the harness Job leaves it: one measured rate, its JSONL and harness.json."""
    r = Path(d) / "results"
    r.mkdir()
    _write_rate(r, "1", calls)
    if steps is None:
        steps = ([{"name": "verify-transport", "argv": [], "returncode": 0}] if transport else []) + [
            {"name": "traffic", "argv": [], "returncode": 0},
            {"name": "ramp", "argv": _ramp_argv("1"), "returncode": 0 if harness_ok else 1}]
    (r / "harness.json").write_text(json.dumps({"ok": harness_ok, "steps": steps}))
    if transport:
        (r / "verify-transport.json").write_text(json.dumps(transport))
    return r


def _check(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = e2e_check.main([str(a) for a in args])
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    return rc, {x["check"]: x for x in lines if "check" in x}, lines[-1]


class E2eCheckTests(unittest.TestCase):
    def test_a_complete_run_whose_rids_are_in_every_engine_log_passes(self):
        calls = [_call(f"run-task-{i}-t0") for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, calls, transport={"status": "VALIDATED", "rdma_counter_delta_bytes": 50338048})
            for name in ("prefill.log", "decode.log"):
                (Path(d) / name).write_text("".join(f"Receive: rid='{c['rid']}'\n" for c in calls))
            rc, checks, last = _check("--results", r, "--engine-log", Path(d) / "prefill.log", "--engine-log", Path(d) / "decode.log", "--transport")
        self.assertEqual((rc, last), (0, {"result": "PASS"}))
        self.assertEqual(list(checks), ["harness", "completed", "jsonl", "join", "transport"])
        self.assertEqual(checks["join"]["logs"][str(Path(d) / "decode.log")]["found"], 3)

    def test_each_defect_fails_its_own_check(self):
        good = [_call(f"r{i}") for i in range(3)]
        cases = {
            "completed": lambda d: _results(d, good[:2] + [_call("r2", ok=False)]),
            "harness": lambda d: _results(d, good, harness_ok=False),
            "jsonl": lambda d: _results(d, good[:2] + [_call("r1")]),
        }
        for check, make in cases.items():
            with self.subTest(check=check), tempfile.TemporaryDirectory() as d:
                rc, checks, last = _check("--results", make(d))
                self.assertEqual((rc, last["result"], checks[check]["pass"]), (1, "FAIL", False))

    def test_a_completed_call_with_an_empty_field_or_unordered_marks_fails_the_jsonl_check(self):
        empty, unordered = _call("a"), _call("b")
        empty["first_token_unix_s"] = None
        unordered["end_unix_s"] = unordered["actual_send_unix_s"] - 1
        with tempfile.TemporaryDirectory() as d:
            rc, checks, _ = _check("--results", _results(d, [empty, unordered]))
        self.assertEqual(rc, 1)
        self.assertEqual(len(checks["jsonl"]["problems"]), 2)
        self.assertIn("first_token_unix_s empty", checks["jsonl"]["problems"][0])
        self.assertIn("out of order", checks["jsonl"]["problems"][1])

    def test_a_missing_jsonl_line_fails(self):
        calls = [_call("a"), _call("b")]
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, calls)
            (r / "1-measured.jsonl").write_text(json.dumps(calls[0]) + "\n")
            rc, checks, _ = _check("--results", r)
        self.assertEqual(rc, 1)
        self.assertIn("1 lines for 2 call records", checks["jsonl"]["problems"][0])

    def test_a_rid_missing_from_one_engine_log_fails_the_join(self):
        calls = [_call("a"), _call("b")]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "engine.log").write_text("rid='a'\n")
            rc, checks, _ = _check("--results", _results(d, calls), "--engine-log", Path(d) / "engine.log")
        self.assertEqual(rc, 1)
        self.assertEqual(checks["join"]["logs"][str(Path(d) / "engine.log")]["missing_examples"], ["b"])

    def test_a_rid_that_only_prefixes_a_logged_rid_is_missing(self):
        calls = [_call("run-t1"), _call("run-t12")]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "engine.log").write_text("Receive: rid='run-t12'\nrequest_id=run-t12 status=200\n")
            rc, checks, _ = _check("--results", _results(d, calls), "--engine-log", Path(d) / "engine.log")
        self.assertEqual(rc, 1)
        self.assertEqual(checks["join"]["logs"][str(Path(d) / "engine.log")]["missing_examples"], ["run-t1"])

    def test_the_one_pass_join_agrees_with_the_per_key_search(self):
        keys = ["run-t1", "run-t10", "run-t1-a", "a-b", "b", "x9", "absent"]
        text = "rid=run-t10 rid=run-t1-a ok\nxrun-t1 a-b z\nx9y x9.\n"
        seen = e2e_check.logged_any(keys, text)
        self.assertTrue(seen <= {k for k in keys if e2e_check.logged(k, text)})
        self.assertEqual({k for k in keys if k in seen or e2e_check.logged(k, text)},
                         {k for k in keys if e2e_check.logged(k, text)})
        self.assertEqual(seen & {"absent", "run-t1"}, set())

    def test_a_rid_in_a_colored_router_log_line_is_found(self):
        calls = [_call("run-t1")]
        line = "\x1b[2m2026-01-01T00:00:00Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[3mrequest_id\x1b[0m\x1b[2m=\x1b[0mrun-t1 \x1b[3mstatus\x1b[0m\x1b[2m=\x1b[0m200\n"
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "router.log").write_text(line)
            rc, checks, _ = _check("--results", _results(d, calls), "--engine-log", Path(d) / "router.log")
        self.assertEqual(checks["join"]["logs"][str(Path(d) / "router.log")], {"found": 1, "of": 1, "missing_examples": []})

    def test_the_transport_check_needs_validated_and_a_positive_rdma_delta(self):
        for transport in ({"status": "VALIDATED-SELECTORS-ONLY", "rdma_counter_delta_bytes": 10}, {"status": "UNVALIDATED", "rdma_counter_delta_bytes": 0}, None):
            with self.subTest(transport=transport), tempfile.TemporaryDirectory() as d:
                rc, checks, _ = _check("--results", _results(d, [_call("a")], transport=transport), "--transport")
                self.assertEqual((rc, checks["transport"]["pass"]), (1, False))

    def test_no_measured_file_fails_without_judging_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d) / "results"
            r.mkdir()
            (r / "harness.json").write_text(json.dumps({"ok": True, "steps": [{"name": "traffic", "argv": [], "returncode": 0},
                                                                              {"name": "ramp", "argv": _ramp_argv("1"), "returncode": 0}]}))
            rc, checks, last = _check("--results", r, "--engine-log", Path(d) / "absent.log")
        self.assertEqual((rc, list(checks), last["result"]), (1, ["harness", "completed"], "FAIL"))

    def test_the_collected_check_needs_one_summary_row_named_after_each_measured_file(self):
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, [_call("a")])
            collected = Path(d) / "collected"
            collected.mkdir()
            (collected / "qualified-rates.json").write_text(json.dumps([{"group": []}]))
            (collected / "summary.csv").write_text(f"source\n{r / '1-measured.json'}\n")
            rc, checks, _ = _check("--results", r, "--collected", collected)
            self.assertEqual((rc, checks["collected"]["summary_csv_rows"]), (0, 1))
            (collected / "summary.csv").write_text("source\nother/0.5-measured.json\n")
            rc, checks, _ = _check("--results", r, "--collected", collected)
            self.assertEqual((rc, checks["collected"]["unmatched_rows"]), (1, ["0.5-measured.json", "1-measured.json"]))
            (collected / "summary.csv").write_text("source\n")
            rc, checks, _ = _check("--results", r, "--collected", collected)
            self.assertEqual((rc, checks["collected"]["pass"]), (1, False))

    def test_the_engine_reported_name_is_the_join_key_and_must_match_a_whole_name(self):
        calls = [_call("run-t1"), _call("run-t2")]
        calls[0]["engine_request_id"], calls[1]["engine_request_id"] = "e-1", "e-2"
        with tempfile.TemporaryDirectory() as d:
            r, log = _results(d, calls), Path(d) / "engine.log"
            log.write_text("Received request cmpl-e-1-0: p\nReceived request cmpl-e-20-0: p\n")
            rc, checks, _ = _check("--results", r, "--engine-log", log)
            self.assertEqual((rc, checks["join"]["logs"][str(log)]["missing_examples"]), (1, ["e-2"]))
            log.write_text("Received request cmpl-e-1-0\nReceived request cmpl-e-2-0\n")
            self.assertEqual(_check("--results", r, "--engine-log", log)[0], 0)

    def test_a_required_field_must_be_filled_on_every_completed_call(self):
        call = _call("a")
        call["cached_tokens"] = None
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, [call])
            self.assertEqual(_check("--results", r)[0], 0)
            rc, checks, _ = _check("--results", r, "--require-field", "cached_tokens")
        self.assertEqual(rc, 1)
        self.assertIn("cached_tokens empty", checks["jsonl"]["problems"][0])

    def test_a_rate_the_ramp_was_given_without_a_measured_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            steps = [{"name": "traffic", "argv": [], "returncode": 0}, {"name": "ramp", "argv": _ramp_argv("0.5", "1"), "returncode": 0}]
            rc, checks, last = _check("--results", _results(d, [_call("a")], steps=steps))
        self.assertEqual((rc, last["result"], checks["completed"]["pass"]), (1, "FAIL", False))
        self.assertIn("rate 0.5", checks["completed"]["error"])

    def test_the_ramp_defaults_are_expected_when_it_was_given_no_rates(self):
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, [_call("a")])
            (r / "harness.json").write_text(json.dumps({"ok": True, "steps": [{"name": "traffic", "argv": [], "returncode": 0},
                                                                              {"name": "ramp", "argv": _ramp_argv(), "returncode": 0}]}))
            self.assertEqual(e2e_check.expected_rates(r), {"0.25", "0.5", "1", "2", "4", "8"})
            for i, rate in enumerate(("0.25", "0.5", "2", "4", "8")):
                _write_rate(r, rate, [_call(f"b{i}")])
            self.assertEqual(_check("--results", r)[0], 0)

    def test_a_harness_record_without_the_traffic_and_ramp_steps_fails(self):
        cases = {"no steps": [], "no ramp": [{"name": "traffic", "argv": [], "returncode": 0}]}
        for name, steps in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                r = _results(d, [_call("a")])
                (r / "harness.json").write_text(json.dumps({"ok": True, "steps": steps}))
                self.assertFalse(e2e_check.check_harness(r)["pass"])
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, [_call("a")])
            self.assertEqual(e2e_check.check_harness(r, transport=True)["missing_steps"], ["verify-transport"])

    def test_a_jsonl_line_whose_ok_differs_from_the_call_record_fails(self):
        calls = [_call("a"), _call("b")]
        with tempfile.TemporaryDirectory() as d:
            r = _results(d, calls)
            lines = [dict(calls[0]), dict(calls[1], ok=False)]
            (r / "1-measured.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            rc, checks, _ = _check("--results", r)
        self.assertEqual(rc, 1)
        self.assertIn("ok differs", checks["jsonl"]["problems"][0])

    def test_a_rid_repeated_in_two_measured_files_fails(self):
        with tempfile.TemporaryDirectory() as d:
            steps = [{"name": "traffic", "argv": [], "returncode": 0}, {"name": "ramp", "argv": _ramp_argv("0.5", "1"), "returncode": 0}]
            r = _results(d, [_call("a")], steps=steps)
            _write_rate(r, "0.5", [_call("a")])
            rc, checks, _ = _check("--results", r)
        self.assertEqual(rc, 1)
        self.assertIn("more than one measured file", checks["jsonl"]["problems"][0])

    def test_a_key_that_is_a_whole_name_inside_another_key_fails_the_join(self):
        self.assertEqual(e2e_check.nested_keys(["run-t1", "run-t1-x", "run-t10", "a_b", "b"]), {"run-t1", "b"})
        calls = [_call("run-t1"), _call("run-t1-x")]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "engine.log").write_text("rid='run-t1-x'\n")
            steps = [{"name": "traffic", "argv": [], "returncode": 0}, {"name": "ramp", "argv": _ramp_argv("1"), "returncode": 0}]
            rc, checks, _ = _check("--results", _results(d, calls, steps=steps), "--engine-log", Path(d) / "engine.log")
        self.assertEqual((rc, checks["join"]["nested_keys"]), (1, ["run-t1"]))


if __name__ == "__main__":
    unittest.main()
