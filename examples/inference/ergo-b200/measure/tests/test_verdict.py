"""verdict.py: the only place a verdict is decided, from postprocess.json,
snapshot-compare.json, (PD) verify-transport.json and the per-rate exit
codes already folded into postprocess.json. Contract: CONTRACT.md,
section "verdict.py" (revision 2).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import verdict

from _support import run_main

REQUIRED_RATE_KEYS = {"invalid", "invalid_reasons", "failures", "cancelled", "calls", "load_warnings", "load_stall_max_ms"}


def rate_record(invalid, invalid_reasons=(), extra=None):
    record = {
        "invalid": invalid,
        "invalid_reasons": list(invalid_reasons),
        "failures": {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 0},
        "cancelled": 0,
        "calls": 10,
    }
    if extra:
        record.update(extra)
    return record


def postprocess_doc(rate_items):
    """`rate_items`: an ordered list of (rate, record) pairs; dict insertion
    order is preserved by json.dumps, so this controls "rate order of the
    file" deterministically, independent of how the rate strings sort."""
    return {"pinned_aiperf_version": "0.15.0", "stream_idle_timeout_s": 180, "rates": dict(rate_items)}


def compare_doc(ok, problems=()):
    return {"ok": ok, "problems": list(problems)}


def transport_doc(status, reason=None):
    return {"selector": "app=ergo-pd", "counter_selector": "app=reader", "namespace": "ergo",
            "placement": "separate-nodes", "efa_shm_transfer_disabled": True, "status": status, "reason": reason}


class VerdictHarness(unittest.TestCase):
    """Common plumbing: write the JSON inputs verdict.py reads, run it, and
    read back its own output FILE."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name, doc):
        path = self.dir / name
        path.write_text(json.dumps(doc))
        return path

    def run_verdict(self, layout, job_done, postprocess, snapshot_compare, verify_transport=None, output=None, mode="full"):
        output = output or (self.dir / "verdict.json")
        argv = ["--layout", layout, "--mode", mode, "--job-done", str(job_done),
                "--postprocess", str(postprocess), "--snapshot-compare", str(snapshot_compare), "--output", str(output)]
        if verify_transport is not None:
            argv += ["--verify-transport", str(verify_transport)]
        status, stdout, _stderr = run_main(verdict.main, argv)
        doc = json.loads(output.read_text())
        return status, stdout, doc


class ModeFieldTests(VerdictHarness):
    def test_file_echoes_the_mode_it_was_run_with(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        _status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="full")
        self.assertEqual(doc["mode"], "full")

    def test_file_echoes_smoke_mode_too(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        _status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="smoke")
        self.assertEqual(doc["mode"], "smoke")


class ReasonOrderTests(VerdictHarness):
    """Every applicable reason appears, in the contract's order: job_not_done,
    postprocess_missing, invalid_rate:<R> (file order), failed_calls:<R>
    (smoke only), snapshot_compare_missing, snapshot_changed, then (PD)
    transport_missing or transport_status:<STATUS>. Run in "full" mode
    unless a test is specifically about failed_calls, so failed_calls never
    appears here and the order of the rest is unaffected by the new flag."""

    def test_several_reasons_at_once_appear_in_the_contracts_order(self):
        postprocess = self.write("postprocess.json", postprocess_doc([
            ("0.5", rate_record(invalid=True, invalid_reasons=["no_successful_call"])),
            ("1", rate_record(invalid=True, invalid_reasons=["cancelled_calls"])),
            ("2", rate_record(invalid=False)),
        ]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=False, problems=[{"pod": "p1", "kind": "restarted", "detail": "x"}]))
        transport = self.write("verify-transport.json", transport_doc("UNVALIDATED", reason="zero delta"))
        status, _stdout, doc = self.run_verdict("pd", job_done=0, postprocess=postprocess, snapshot_compare=compare, verify_transport=transport, mode="full")
        self.assertEqual(status, 1)
        self.assertEqual(doc["result"], "FAIL")
        self.assertEqual(doc["reasons"], [
            "job_not_done",
            "invalid_rate:0.5",
            "invalid_rate:1",
            "snapshot_changed",
            "transport_status:UNVALIDATED",
        ])

    def test_invalid_rates_are_listed_in_the_postprocess_files_order_not_sorted(self):
        # "2" before "0.5" before "1": neither numeric nor lexical order, so a
        # verdict.py that sorts the rates (instead of walking the file's
        # dict order) is caught here.
        postprocess = self.write("postprocess.json", postprocess_doc([
            ("2", rate_record(invalid=True, invalid_reasons=["other_failures"])),
            ("0.5", rate_record(invalid=True, invalid_reasons=["other_failures"])),
            ("1", rate_record(invalid=True, invalid_reasons=["other_failures"])),
        ]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="full")
        self.assertEqual(status, 1)
        self.assertEqual(doc["reasons"], ["invalid_rate:2", "invalid_rate:0.5", "invalid_rate:1"])


class FailedCallsSmokeOnlyTests(VerdictHarness):
    """failed_calls:<R> fires in smoke mode for any rate with a failure of
    any kind or a cancelled call -- independent of whether postprocess.py
    itself marked that rate invalid -- and never fires in full mode."""

    def test_a_rate_with_failures_but_not_marked_invalid_triggers_failed_calls_in_smoke_mode(self):
        # http_503_no_workers and router_stream_idle_timeout do not, by
        # themselves, make postprocess.py mark a rate invalid (CONTRACT.md's
        # invalid-rate list has no such condition) -- smoke mode's
        # failed_calls reason exists precisely to still flag this.
        rate = rate_record(invalid=False, extra={"failures": {"router_stream_idle_timeout": 0, "http_503_no_workers": 2, "other": 0}})
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="smoke")
        self.assertEqual(status, 1)
        self.assertIn("failed_calls:1", doc["reasons"])

    def test_the_same_rate_does_not_trigger_failed_calls_in_full_mode(self):
        rate = rate_record(invalid=False, extra={"failures": {"router_stream_idle_timeout": 0, "http_503_no_workers": 2, "other": 0}})
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="full")
        self.assertEqual(status, 0)
        self.assertNotIn("failed_calls:1", doc["reasons"])

    def test_a_cancelled_call_also_triggers_failed_calls_in_smoke_mode(self):
        rate = rate_record(invalid=False, extra={"cancelled": 1})
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="smoke")
        self.assertEqual(status, 1)
        self.assertIn("failed_calls:1", doc["reasons"])

    def test_a_rate_with_no_failures_and_no_cancellations_never_gets_failed_calls_even_in_smoke_mode(self):
        rate = rate_record(invalid=False)
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="smoke")
        self.assertEqual(status, 0)
        self.assertEqual(doc["reasons"], [])

    def test_failed_calls_entries_are_grouped_after_all_invalid_rate_entries_in_file_order(self):
        # Ambiguity (flagged in the report): CONTRACT.md's reasons list
        # reads as code-family buckets in order (all invalid_rate entries,
        # in file order, then all failed_calls entries, in file order) --
        # not interleaved per rate. Rate A is both invalid and has
        # failures; rate B has failures but is not invalid; rate C is
        # invalid with no failures/cancellations at all.
        rate_a = rate_record(invalid=True, invalid_reasons=["other_failures"], extra={"failures": {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1}})
        rate_b = rate_record(invalid=False, extra={"failures": {"router_stream_idle_timeout": 1, "http_503_no_workers": 0, "other": 0}})
        rate_c = rate_record(invalid=True, invalid_reasons=["aiperf_version_mismatch"])
        postprocess = self.write("postprocess.json", postprocess_doc([("A", rate_a), ("B", rate_b), ("C", rate_c)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, mode="smoke")
        self.assertEqual(status, 1)
        self.assertEqual(doc["reasons"], ["invalid_rate:A", "invalid_rate:C", "failed_calls:A", "failed_calls:B"])


class MissingInputsAreReasonsTests(VerdictHarness):
    """A missing or unreadable input file is a reason in the output, never
    an uncaught exception."""

    def test_missing_postprocess_and_snapshot_compare_files_become_reasons(self):
        missing_postprocess = self.dir / "no-such-postprocess.json"
        missing_compare = self.dir / "no-such-compare.json"
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=missing_postprocess, snapshot_compare=missing_compare)
        self.assertEqual(status, 1)
        self.assertEqual(doc["result"], "FAIL")
        self.assertEqual(doc["reasons"], ["postprocess_missing", "snapshot_compare_missing"])
        self.assertEqual(doc["rates"], {})

    def test_an_unreadable_unparsable_postprocess_file_is_also_postprocess_missing_not_a_crash(self):
        garbage = self.dir / "postprocess.json"
        garbage.write_text("{not valid json")
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=garbage, snapshot_compare=compare)
        self.assertEqual(status, 1)
        self.assertIn("postprocess_missing", doc["reasons"])

    def test_a_missing_output_dependent_check_never_raises_out_of_main(self):
        # Belt and braces on top of the two cases above: every combination of
        # missing postprocess/compare must return cleanly, not raise.
        for pp_missing, cmp_missing in ((True, False), (False, True), (True, True)):
            with self.subTest(postprocess_missing=pp_missing, compare_missing=cmp_missing):
                postprocess = (self.dir / "missing-pp.json") if pp_missing else self.write(f"pp-{pp_missing}-{cmp_missing}.json", postprocess_doc([]))
                compare = (self.dir / "missing-cmp.json") if cmp_missing else self.write(f"cmp-{pp_missing}-{cmp_missing}.json", compare_doc(ok=True))
                status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare,
                                                          output=self.dir / f"out-{pp_missing}-{cmp_missing}.json")
                self.assertIn(status, (0, 1))
                self.assertIn(doc["result"], ("PASS", "FAIL"))


class PdRequiresVerifyFileTests(VerdictHarness):
    """PD fails when verify-transport.json is missing -- including when
    --verify-transport was never given at all."""

    def _good_postprocess_and_compare(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        return postprocess, compare

    def test_pd_without_the_verify_transport_flag_at_all_fails(self):
        postprocess, compare = self._good_postprocess_and_compare()
        status, _stdout, doc = self.run_verdict("pd", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=None)
        self.assertEqual(status, 1)
        self.assertIn("transport_missing", doc["reasons"])

    def test_pd_with_a_verify_transport_path_that_does_not_exist_fails(self):
        postprocess, compare = self._good_postprocess_and_compare()
        missing = self.dir / "no-such-verify-transport.json"
        status, _stdout, doc = self.run_verdict("pd", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=missing)
        self.assertEqual(status, 1)
        self.assertIn("transport_missing", doc["reasons"])

    def test_pd_with_a_validated_transport_file_passes(self):
        postprocess, compare = self._good_postprocess_and_compare()
        transport = self.write("verify-transport.json", transport_doc("VALIDATED"))
        status, _stdout, doc = self.run_verdict("pd", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=transport)
        self.assertEqual(status, 0)
        self.assertEqual(doc["result"], "PASS")
        self.assertEqual(doc["reasons"], [])
        self.assertEqual(doc["transport_status"], "VALIDATED")

    def test_pd_with_a_validated_selectors_only_transport_file_now_fails(self):
        # Revision 2: "VALIDATED-SELECTORS-ONLY is no longer a pass." This
        # inverts the revision-1 expectation (it used to pass) -- a
        # verdict.py still carrying the old revision-1 pass set must fail
        # this test.
        postprocess, compare = self._good_postprocess_and_compare()
        transport = self.write("verify-transport.json", transport_doc("VALIDATED-SELECTORS-ONLY"))
        status, _stdout, doc = self.run_verdict("pd", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=transport)
        self.assertEqual(status, 1)
        self.assertEqual(doc["result"], "FAIL")
        self.assertIn("transport_status:VALIDATED-SELECTORS-ONLY", doc["reasons"])
        self.assertEqual(doc["transport_status"], "VALIDATED-SELECTORS-ONLY")


class AggIgnoresTransportTests(VerdictHarness):
    """agg never needs verify-transport.json: its absence is not a reason,
    and a FAIL reported for it would never come from a transport check."""

    def test_agg_passes_with_no_verify_transport_flag_given(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=None)
        self.assertEqual(status, 0)
        self.assertEqual(doc["result"], "PASS")
        self.assertNotIn("transport_missing", doc["reasons"])

    def test_agg_still_passes_even_if_a_verify_transport_file_with_a_bad_status_is_handed_to_it(self):
        # The contract scopes the transport FAIL conditions to PD only. For
        # agg this must never fire, even if a (irrelevant) transport file
        # happens to be given.
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        transport = self.write("verify-transport.json", transport_doc("UNVALIDATED", reason="n/a for agg"))
        status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare, verify_transport=transport)
        self.assertEqual(status, 0)
        self.assertEqual(doc["result"], "PASS")


class ExitStatusAndStdoutTests(VerdictHarness):
    def test_pass_exits_0_and_the_last_stdout_line_is_the_pass_result(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare)
        self.assertEqual(status, 0)
        self.assertEqual(doc["result"], "PASS")
        last_line = stdout.strip().splitlines()[-1]
        self.assertEqual(last_line, json.dumps({"result": "PASS"}))

    def test_fail_exits_1_and_the_last_stdout_line_is_the_fail_result(self):
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rate_record(invalid=False))]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        status, stdout, doc = self.run_verdict("agg", job_done=0, postprocess=postprocess, snapshot_compare=compare)
        self.assertEqual(status, 1)
        self.assertEqual(doc["result"], "FAIL")
        last_line = stdout.strip().splitlines()[-1]
        self.assertEqual(last_line, json.dumps({"result": "FAIL"}))


class RatesProjectionTests(VerdictHarness):
    """The FILE's "rates" map carries exactly invalid/invalid_reasons/
    failures/cancelled/calls per rate, plus the load-side marks (the
    number of AIPerf load warnings and the longest event-loop stall) --
    postprocess.json's richer per-rate record (ttft_ms, worst_itl_ms,
    aiperf_version, ...) is not leaked through unfiltered."""

    def test_only_the_contracted_fields_are_echoed_per_rate(self):
        rich = rate_record(invalid=False, extra={"aiperf_version": "0.15.0", "ttft_ms": {"p50": 12, "p99": 40},
                                                   "worst_itl_ms": {"p50": 1, "p99": 2, "max": 3},
                                                   "load_warnings": ["a", "b"], "load_stall_max_ms": 26.27})
        postprocess = self.write("postprocess.json", postprocess_doc([("1", rich)]))
        compare = self.write("snapshot-compare.json", compare_doc(ok=True))
        _status, _stdout, doc = self.run_verdict("agg", job_done=1, postprocess=postprocess, snapshot_compare=compare)
        self.assertEqual(set(doc["rates"]["1"].keys()), REQUIRED_RATE_KEYS)
        self.assertEqual(doc["rates"]["1"]["invalid"], False)
        self.assertEqual(doc["rates"]["1"]["calls"], 10)
        self.assertEqual(doc["rates"]["1"]["load_warnings"], 2)
        self.assertEqual(doc["rates"]["1"]["load_stall_max_ms"], 26.27)


if __name__ == "__main__":
    unittest.main()
