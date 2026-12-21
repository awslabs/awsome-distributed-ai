"""trace_query.py: which calls it asks Tempo about, how it reads a /api/search answer, and how
long it keeps asking. No network: the search function is replaced.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import trace_query

from tests._support import run_main

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def record(rid, phase="profiling", cancelled=False, error=None, start=1_000 * 10**9, end=1_002 * 10**9 + 5):
    return {"metadata": {"x_request_id": rid, "benchmark_phase": phase, "was_cancelled": cancelled,
                         "request_start_ns": start, "request_end_ns": end}, "error": error}


class SuccessfulCallsTests(unittest.TestCase):
    """The calls postprocess.py counts as succeeded, and only those."""

    def test_warmup_cancelled_and_failed_calls_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            export = Path(d) / "profile_export.jsonl"
            export.write_text("\n".join(json.dumps(r) for r in (
                record("ok"), record("warm", phase="warmup"), record("cancel", cancelled=True),
                record("err", error={"code": 503}))) + "\n")
            calls = trace_query.successful_calls(export)
        self.assertEqual(calls, [("ok", 1000, 1003)])

    def test_the_ok_fixture_yields_its_profiling_calls(self):
        calls = trace_query.successful_calls(FIXTURES / "aiperf/ok/aiperf/profile_export.jsonl")
        self.assertTrue(calls)
        self.assertTrue(all(isinstance(rid, str) and rid for rid, _, _ in calls))


class TraceqlTests(unittest.TestCase):
    def test_the_query_selects_the_service_and_pod_of_spans_with_the_rid(self):
        self.assertEqual(trace_query.traceql("abc-1"),
                         '{span.rid="abc-1"} | select(resource.service.name, resource.k8s.pod.name)')

    def test_quotes_and_backslashes_in_a_rid_are_escaped(self):
        self.assertIn(r'span.rid="a\"b\\c"', trace_query.traceql('a"b\\c'))


class SpansOfTests(unittest.TestCase):
    """A /api/search answer as Tempo returns it (captured from a live Tempo)."""

    def test_the_captured_answer_gives_one_service_and_pod_per_span(self):
        doc = json.loads((FIXTURES / "tempo/search-pd.json").read_text())
        spans = sorted(trace_query.spans_of(doc))
        self.assertEqual([s for s, _ in spans], ["sglang-decode", "sglang-prefill"])
        self.assertTrue(all(p for _, p in spans))

    def test_a_span_without_selected_attributes_falls_back_to_the_root_service(self):
        doc = {"traces": [{"rootServiceName": "sglang-agg", "spanSets": [{"spans": [{"spanID": "1"}]}]}]}
        self.assertEqual(trace_query.spans_of(doc), [["sglang-agg", None]])

    def test_the_single_spanset_form_is_read_too(self):
        doc = {"traces": [{"spanSet": {"spans": [{"attributes": [
            {"key": "service.name", "value": {"stringValue": "sglang-agg"}},
            {"key": "k8s.pod.name", "value": {"stringValue": "agg-0"}}]}]}}]}
        self.assertEqual(trace_query.spans_of(doc), [["sglang-agg", "agg-0"]])

    def test_no_traces_is_no_spans(self):
        self.assertEqual(trace_query.spans_of({"traces": []}), [])
        self.assertEqual(trace_query.spans_of({}), [])


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s


PD = [["sglang-prefill", "p-0"], ["sglang-decode", "d-0"]]


class CollectTests(unittest.TestCase):
    def test_a_call_seen_in_every_role_is_asked_once(self):
        asked = []

        def search(url, rid, start, end, timeout):
            asked.append(rid)
            return PD

        clock = Clock()
        seen = trace_query.collect("http://t:3200", [("a", 1, 2)], ["prefill", "decode"], 60,
                                   search=search, sleep=clock.sleep, clock=clock)
        self.assertEqual(asked, ["a"])
        self.assertEqual(seen["a"], {"spans": sorted(PD), "error": None})

    def test_a_call_missing_a_role_is_asked_again_until_it_shows_up(self):
        answers = {"a": [PD[:1], PD]}

        def search(url, rid, start, end, timeout):
            return answers[rid].pop(0)

        clock = Clock()
        seen = trace_query.collect("http://t:3200", [("a", 1, 2)], ["prefill", "decode"], 60,
                                   search=search, sleep=clock.sleep, clock=clock)
        self.assertEqual(seen["a"]["spans"], sorted(PD))
        self.assertEqual(clock.now, trace_query.RETRY_PAUSE_S)

    def test_asking_stops_at_the_deadline_and_keeps_what_was_seen(self):
        clock = Clock()
        seen = trace_query.collect("http://t:3200", [("a", 1, 2)], ["prefill", "decode"], 25,
                                   search=lambda *a: PD[:1], sleep=clock.sleep, clock=clock)
        self.assertEqual(seen["a"]["spans"], PD[:1])
        self.assertEqual(clock.now, 25)

    def test_no_query_starts_past_the_deadline_and_each_is_cut_to_the_time_left(self):
        clock = Clock()
        timeouts = []

        def search(url, rid, start, end, timeout):
            timeouts.append(timeout)
            clock.now += 7
            return PD

        with mock.patch.object(trace_query, "PARALLEL", 1):
            seen = trace_query.collect("http://t:3200", [("a", 1, 2), ("b", 1, 2), ("c", 1, 2)], ["agg"], 10,
                                       search=search, sleep=clock.sleep, clock=clock)
        self.assertEqual(timeouts, [10, 3])
        self.assertEqual(seen["c"], {"spans": [], "error": "not asked before the deadline"})

    def test_an_unreachable_tempo_is_recorded_per_call_not_raised(self):
        def search(url, rid, start, end, timeout):
            raise ConnectionRefusedError("refused")

        clock = Clock()
        seen = trace_query.collect("http://t:3200", [("a", 1, 2), ("b", 1, 2)], ["agg"], 15,
                                   search=search, sleep=clock.sleep, clock=clock)
        self.assertEqual(seen["a"]["spans"], [])
        self.assertIn("ConnectionRefusedError", seen["a"]["error"])
        self.assertIn("ConnectionRefusedError", seen["b"]["error"])


class MainTests(unittest.TestCase):
    def test_an_unreadable_export_is_recorded_for_its_rate(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "trace.json"
            status, _out, _err = run_main(trace_query.main, [
                "--tempo-url", "http://t:3200", "--rate-dir", f"1={d}/missing", "--roles", "agg",
                "--wait-s", "1", "--output", str(out)])
            doc = json.loads(out.read_text())
        self.assertEqual(status, 0)
        self.assertIsNone(doc["rates"]["1"]["calls"])
        self.assertIn("FileNotFoundError", doc["rates"]["1"]["error"])
        self.assertEqual(doc["roles"], ["agg"])


if __name__ == "__main__":
    unittest.main()
