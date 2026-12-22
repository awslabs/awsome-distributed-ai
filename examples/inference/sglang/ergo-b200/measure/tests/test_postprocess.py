"""postprocess.py: per rate, from profile_export.jsonl and the rate's
AIPerf log, counts by kind out of every profiling call, worst gap between
chunks, AIPerf version, load-side warnings, send delay; marks a rate
invalid with reasons. See README.md's "postprocess.py" row and "How a
run is decided" for the fields and the reasons a rate is invalid.

Fixtures are real AIPerf 0.15.0 records captured against this example's pd
layout with the router's --stream-idle-timeout-secs set to 5 (see
fixtures/README.md); the tests below use that same idle timeout.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import postprocess

from tests._support import run_main

FIXTURES = Path(__file__).parent / "fixtures" / "aiperf"
IDLE_TIMEOUT_S = 5
PINNED_VERSION = "0.15.0"
# Every captured fixture case has exactly 3 profiling calls (ok, cancelled,
# other) or 7 (failures). With rate "1" (R=1) and this duration, offered_
# expected = 1*3 = 3 and the rate_not_offered floor (offered_expected -
# 4*sqrt(offered_expected)) is negative, so it never fires by accident for
# these fixture-driven tests; rate_not_offered gets its own dedicated tests
# below with numbers chosen to cross the floor on purpose.
DEFAULT_DURATION_S = 3
# All of the captured fixtures' successful records have output_sequence_
# length 200 (see fixtures/README.md's N=200 ignore_eos run); with this
# osl the short-output floor (osl/2 = 100) is nowhere near them, so the
# fixture-driven tests below are unaffected unless a test edits the osl
# itself.
DEFAULT_OSL = 200

# postprocess.py's own invalid_reasons order (postprocess.REASONS).
REASONS_ORDER = (
    "export_missing",
    "export_unreadable",
    "aiperf_exit_nonzero",
    "aiperf_version_mismatch",
    "no_profiling_records",
    "rate_not_offered",
    "prompts_repeated",
    "no_successful_call",
    "cancelled_calls",
    "other_failures",
    "short_output",
)


def rate_dir_argv(rate_dirs, output, idle_timeout_s=IDLE_TIMEOUT_S, pinned_version=PINNED_VERSION,
                   duration_s=DEFAULT_DURATION_S, osl=DEFAULT_OSL):
    argv = []
    for rate, directory in rate_dirs:
        argv += ["--rate-dir", f"{rate}={directory}"]
    argv += [
        "--duration-s", str(duration_s),
        "--osl", str(osl),
        "--stream-idle-timeout-s", str(idle_timeout_s),
        "--pinned-aiperf-version", pinned_version,
        "--output", str(output),
    ]
    return argv


def run_postprocess(rate_dirs, output, **kwargs):
    return run_main(postprocess.main, rate_dir_argv(rate_dirs, output, **kwargs))


# AIPerf's goodput for each captured case: its count of successful calls,
# since every successful record meets the case's (absent) objectives.
GOODPUT = {"ok": 3.0, "failures": 3.0, "cancelled": 2.0, "other": 2.0}


def copy_case(case, dest):
    """Lay out one rate of a captured fixture case in `dest`, as
    aiperf-job.yaml does, so a test can edit it without touching the
    checked-in fixture: the captured records, AIPerf's run summary with the
    two fields postprocess.py reads, and AIPerf's exit status 0."""
    (dest / "aiperf").mkdir(parents=True)
    shutil.copy(FIXTURES / case / "aiperf" / "profile_export.jsonl", dest / "aiperf")
    (dest / "aiperf" / "profile_export_aiperf.json").write_text(json.dumps(
        {"aiperf_version": PINNED_VERSION, "goodput": {"unit": "requests/sec", "avg": GOODPUT[case]}}))
    (dest / "exit-code").write_text("0\n")
    return dest


def jsonl_lines(path):
    return [line for line in path.read_text().splitlines() if line.strip()]


class FixtureCaseTests(unittest.TestCase):
    """The four captured cases, read straight off disk: their exact field
    names and error shapes come from these real records, not from a
    written-out rule. The three whitelisted "no workers" 503 codes
    (postprocess.NO_WORKER_CODES) include `no_decode_workers_available`,
    the code the real router actually sends, so these fixture outcomes
    exercise that classification rule as it really fires."""

    def _run(self, case):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "postprocess.json"
            status, stdout, _stderr = run_postprocess([("1", str(copy_case(case, Path(d) / "case")))], out)
            doc = json.loads(out.read_text())
            rate = doc["rates"]["1"]
        return status, stdout, doc, rate

    def test_ok_is_valid_and_the_warmup_record_is_not_counted(self):
        # The fixture's jsonl has 4 records total: 1 warmup + 3 profiling
        # (fixtures/README.md: "3 successful, plus 1 warmup record that is
        # not counted"); calls must be 3, not 4.
        status, stdout, doc, rate = self._run("ok")
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["succeeded"], 3)
        self.assertEqual(rate["cancelled"], 0)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 0})
        self.assertFalse(rate["invalid"])
        self.assertEqual(rate["invalid_reasons"], [])
        self.assertIn("rate 1 calls=3 succeeded=3 failures=0/0/0 cancelled=0 invalid=false", stdout)
        # FILE holds duration_s, and each rate gets offered_expected =
        # R * duration_s = 1 * 3.
        self.assertEqual(doc["duration_s"], DEFAULT_DURATION_S)
        self.assertEqual(rate["offered_expected"], 3)
        # The fixture's 3 profiling calls all have usage_completion_tokens
        # 200 (>= osl/2 = 100), so short_output does not fire here.
        self.assertEqual(rate["short_outputs"], 0)
        # distinct_prompts and records both count every record of the
        # export, warmup included (1 warmup + 3 profiling = 4, all with
        # distinct conversation_ids), so prompts_repeated also does not
        # fire here.
        self.assertEqual(rate["records"], 4)
        self.assertEqual(rate["distinct_prompts"], 4)
        self.assertNotIn("prompts_repeated", rate["invalid_reasons"])

    def test_failures_is_valid_with_both_failure_kinds_counted_but_not_invalidating(self):
        # fixtures/README.md: "3 successful, 2 ended by the router's idle
        # timeout ..., 2 answered 503 ...", expected "valid, failures 2/2/0".
        # Neither router_stream_idle_timeout nor http_503_no_workers makes a
        # rate invalid by itself (README.md's "A rate is invalid when"
        # list has no such condition). The fixture's 503 code is
        # no_decode_workers_available, in postprocess.NO_WORKER_CODES, so
        # it still counts as http_503_no_workers (not "other").
        status, stdout, _doc, rate = self._run("failures")
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 7)
        self.assertEqual(rate["succeeded"], 3)
        self.assertEqual(rate["cancelled"], 0)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 2, "http_503_no_workers": 2, "other": 0})
        self.assertFalse(rate["invalid"])
        self.assertEqual(rate["invalid_reasons"], [])
        self.assertIn("rate 1 calls=7 succeeded=3 failures=2/2/0 cancelled=0 invalid=false", stdout)

    def test_cancelled_is_invalid_with_cancelled_calls_and_not_counted_as_a_failure(self):
        # fixtures/README.md: "2 successful, 1 cancelled by AIPerf",
        # expected "invalid: cancelled_calls". A cancelled record is
        # counted in cancelled and not in failures.
        status, _stdout, _doc, rate = self._run("cancelled")
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["succeeded"], 2)
        self.assertEqual(rate["cancelled"], 1)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 0})
        self.assertTrue(rate["invalid"])
        self.assertEqual(rate["invalid_reasons"], ["cancelled_calls"])

    def test_other_is_invalid_with_other_failures(self):
        # fixtures/README.md: "2 successful, 1 disconnect after 1 s",
        # expected "invalid: other_failures" (the disconnect is well inside
        # the 5 s idle window, so it is not a router_stream_idle_timeout).
        status, _stdout, _doc, rate = self._run("other")
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["succeeded"], 2)
        self.assertEqual(rate["cancelled"], 0)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1})
        self.assertTrue(rate["invalid"])
        self.assertEqual(rate["invalid_reasons"], ["other_failures"])


class EditedFixtureTests(unittest.TestCase):
    """Edited copies of a captured case, isolating one reason at a time."""

    def _run_edited(self, case, edit):
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case(case, Path(d) / "case")
            edit(case_dir)
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        return status, rate

    def test_a_nonzero_exit_code_is_aiperf_exit_nonzero(self):
        status, rate = self._run_edited("ok", lambda d: (d / "exit-code").write_text("1\n"))
        self.assertEqual(status, 0)
        self.assertEqual(rate["exit_code"], 1)
        self.assertEqual(rate["invalid_reasons"], ["aiperf_exit_nonzero"])
        self.assertTrue(rate["invalid"])

    def test_a_missing_exit_code_file_is_also_aiperf_exit_nonzero(self):
        # exit_code is None when the file is absent, and `exit_code != 0`
        # is then True, so a run that never wrote exit-code is treated the
        # same as a nonzero one rather than ignored.
        status, rate = self._run_edited("ok", lambda d: (d / "exit-code").unlink())
        self.assertEqual(status, 0)
        self.assertIsNone(rate["exit_code"])
        self.assertEqual(rate["invalid_reasons"], ["aiperf_exit_nonzero"])

    def test_a_missing_export_file_is_export_missing_only(self):
        status, rate = self._run_edited("ok", lambda d: (d / "aiperf" / "profile_export.jsonl").unlink())
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 0)
        self.assertEqual(rate["succeeded"], 0)
        # Not also no_profiling_records / no_successful_call / rate_not_
        # offered: those require the export file to exist, so the
        # REASONS codes stay distinct.
        self.assertEqual(rate["invalid_reasons"], ["export_missing"])

    def test_an_empty_export_file_is_no_profiling_records_not_export_missing(self):
        status, rate = self._run_edited("ok", lambda d: (d / "aiperf" / "profile_export.jsonl").write_text(""))
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 0)
        self.assertEqual(rate["invalid_reasons"], ["no_profiling_records"])

    def test_a_version_mismatch_is_a_reason_and_the_read_version_is_echoed(self):
        def edit(case_dir):
            summary_path = case_dir / "aiperf" / "profile_export_aiperf.json"
            summary = json.loads(summary_path.read_text())
            summary["aiperf_version"] = "0.14.0"
            summary_path.write_text(json.dumps(summary))

        status, rate = self._run_edited("ok", edit)
        self.assertEqual(status, 0)
        self.assertEqual(rate["aiperf_version"], "0.14.0")
        self.assertEqual(rate["invalid_reasons"], ["aiperf_version_mismatch"])

    def test_every_profiling_call_failing_is_no_successful_call(self):
        def edit(case_dir):
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            kept = []
            for line in jsonl_lines(jsonl_path):
                record = json.loads(line)
                md = record["metadata"]
                was_successful = (
                    md.get("benchmark_phase") == "profiling"
                    and not md.get("was_cancelled")
                    and record.get("error") is None
                )
                if not was_successful:
                    kept.append(line)
            jsonl_path.write_text("\n".join(kept) + "\n")

        # "failures" has 3 successful + 2 idle-timeout + 2 503 profiling
        # calls; dropping the 3 successful ones leaves every remaining call
        # failed, with neither cancelled_calls nor other_failures involved.
        status, rate = self._run_edited("failures", edit)
        self.assertEqual(status, 0)
        self.assertEqual(rate["succeeded"], 0)
        self.assertEqual(rate["calls"], 4)
        self.assertEqual(rate["invalid_reasons"], ["no_successful_call"])

    def test_a_503_code_outside_the_no_target_whitelist_is_other_not_http_503(self):
        # Only no_healthy_workers, no_prefill_workers_available,
        # no_decode_workers_available and breaker_open mean "nothing to
        # send to" (postprocess.NO_WORKER_CODES); other 503 codes such as
        # worker_misconfigured are not "no workers" and must fall into
        # "other".
        def edit(case_dir):
            template = json.loads(
                [l for l in jsonl_lines(FIXTURES / "failures" / "aiperf" / "profile_export.jsonl") if '"code":503' in l or '"code": 503' in l][0]
            )
            nested = json.loads(template["error"]["message"])
            nested["error"]["code"] = "worker_misconfigured"
            template["error"]["message"] = json.dumps(nested)
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            with jsonl_path.open("a") as f:
                f.write(json.dumps(template) + "\n")

        status, rate = self._run_edited("ok", edit)
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 4)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1})
        self.assertEqual(rate["invalid_reasons"], ["other_failures"])

    def test_an_idle_shaped_disconnect_with_an_error_code_present_is_other_not_idle_timeout(self):
        # router_stream_idle_timeout requires error.type ==
        # ServerDisconnectedError *and no error.code* (postprocess.kind).
        # Adding a code key, even one that is not 503, must disqualify it
        # from both http_503_no_workers and router_stream_idle_timeout,
        # landing it in "other".
        def edit(case_dir):
            idle_lines = [
                l for l in jsonl_lines(FIXTURES / "failures" / "aiperf" / "profile_export.jsonl")
                if '"ServerDisconnectedError"' in l
            ]
            template = json.loads(idle_lines[0])
            template["error"]["code"] = 1
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            with jsonl_path.open("a") as f:
                f.write(json.dumps(template) + "\n")

        status, rate = self._run_edited("ok", edit)
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 4)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1})
        self.assertEqual(rate["invalid_reasons"], ["other_failures"])

    def test_a_long_silent_disconnect_of_a_different_error_type_is_other_not_idle_timeout(self):
        # router_stream_idle_timeout requires error.type ==
        # "ServerDisconnectedError" specifically, not merely "no
        # error.code plus a long silence". Reusing the fixture's own
        # idle-timeout record (no code, silence >= stream_idle_timeout_s)
        # but with its type changed to something else must still fall into
        # "other": dropping the type check from kind() would wrongly count
        # this as router_stream_idle_timeout.
        def edit(case_dir):
            idle_lines = [
                l for l in jsonl_lines(FIXTURES / "failures" / "aiperf" / "profile_export.jsonl")
                if '"ServerDisconnectedError"' in l
            ]
            template = json.loads(idle_lines[0])
            self.assertNotIn("code", template["error"], "fixture precondition: no error.code")
            template["error"]["type"] = "ClientPayloadError"
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            with jsonl_path.open("a") as f:
                f.write(json.dumps(template) + "\n")

        status, rate = self._run_edited("ok", edit)
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 4)
        self.assertEqual(rate["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1})
        self.assertEqual(rate["invalid_reasons"], ["other_failures"])


class LoadWarningTests(unittest.TestCase):
    """A load-side warning line in aiperf.log is echoed back verbatim and
    leaves the rate valid; the longest event-loop stall it reports is kept
    as load_stall_max_ms, so the reader can weigh it against the latencies."""

    def _append_log_line(self, line):
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            with (case_dir / "aiperf.log").open("a") as f:
                # The fixture log already ends in a newline; do not add
                # another one first, or splitlines() sees a blank line.
                f.write(line + "\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        return status, rate

    def _append_log_lines(self, lines):
        return self._append_log_line("\n".join(lines))

    def test_an_event_loop_warning_is_recorded_and_leaves_the_rate_valid(self):
        # The line AIPerf 0.15.0 printed during a 300-second rate.
        line = ("09:27:16.028 WARNING  Event loop for worker_c4d150fc is taking too long to run. "
                "Overhead: 26.27ms (event_loop_monitor.py:89)")
        status, rate = self._append_log_line(line)
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], [])
        self.assertFalse(rate["invalid"])
        self.assertEqual(rate["load_warnings"], [line])
        self.assertEqual(rate["load_stall_max_ms"], 26.27)

    def test_load_stall_max_ms_is_the_longest_stall_and_reads_a_thousands_separator(self):
        lines = ["10:00:00.000 WARNING  Event loop for worker_a is taking too long to run. Overhead: 31.50ms (x.py:1)",
                 "10:00:01.000 WARNING  Event loop for worker_b is taking too long to run. Overhead: 1,204.75ms (x.py:1)",
                 "10:00:02.000 WARNING  Event loop for worker_a is taking too long to run. Overhead: 40.00ms (x.py:1)"]
        status, rate = self._append_log_lines(lines)
        self.assertEqual(status, 0)
        self.assertEqual(rate["load_warnings"], lines)
        self.assertEqual(rate["load_stall_max_ms"], 1204.75)
        self.assertFalse(rate["invalid"])

    def test_a_cpu_warning_is_recorded_with_no_stall(self):
        line = "03:36:00.000 WARNING  CPU usage for worker_x is 97%. AIPerf results may be inaccurate. (foo.py:2)"
        status, rate = self._append_log_line(line)
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], [])
        self.assertEqual(rate["load_warnings"], [line])
        self.assertIsNone(rate["load_stall_max_ms"])

    def test_an_ordinary_log_line_is_not_a_load_warning(self):
        status, rate = self._append_log_line("03:36:00.000 INFO     Nothing unusual here (foo.py:3)")
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], [])
        self.assertEqual(rate["load_warnings"], [])
        self.assertIsNone(rate["load_stall_max_ms"])


class GoodputTests(unittest.TestCase):
    def test_goodput_is_read_from_the_summarys_avg_field(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(copy_case("ok", Path(d) / "case")))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["aiperf_goodput"], 3.0)

    def test_goodput_is_null_when_the_summary_has_no_goodput_field(self):
        def edit(case_dir):
            summary_path = case_dir / "aiperf" / "profile_export_aiperf.json"
            summary = json.loads(summary_path.read_text())
            del summary["goodput"]
            summary_path.write_text(json.dumps(summary))

        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            edit(case_dir)
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertIsNone(rate["aiperf_goodput"])


def success_record(conversation_id, chunks, ttft, delay_ms, tokens=DEFAULT_OSL):
    """A minimal successful profiling record: chunks is inter_chunk_latency (ms), ttft is
    time_to_first_token (ms), delay_ms is request_start_ns - credit_issued_ns in ms."""
    credit_issued_ns = 1_000_000_000
    request_start_ns = credit_issued_ns + round(delay_ms * postprocess.NS_PER_MS)
    return {
        "metadata": {"conversation_id": conversation_id, "benchmark_phase": "profiling",
                     "credit_issued_ns": credit_issued_ns, "request_start_ns": request_start_ns},
        "metrics": {"inter_chunk_latency": {"value": chunks, "unit": "ms"},
                    "time_to_first_token": {"value": ttft, "unit": "ms"},
                    "usage_completion_tokens": {"value": tokens, "unit": "tokens"}},
    }


class LatencySummaryTests(unittest.TestCase):
    """ttft_ms, worst_itl_ms and send_delay_ms must be the exact per-call figures summary()
    computes, not just "some number": each is wrong in a different way (percentile() returning
    the smallest value, or the worst gap of a call using min(chunks) instead of max(chunks)) while
    every other assertion in this file still passes, since none of them pins an exact value."""

    def _run(self, records):
        with tempfile.TemporaryDirectory() as d:
            case_dir = Path(d) / "case" / "aiperf"
            case_dir.mkdir(parents=True)
            (case_dir / "profile_export.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
            (case_dir / "profile_export_aiperf.json").write_text(json.dumps({"aiperf_version": PINNED_VERSION}))
            (case_dir.parent / "exit-code").write_text("0\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir.parent))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        return status, rate

    def test_the_three_summaries_match_hand_computed_percentiles(self):
        # Three calls with distinct, hand-chosen chunk gaps, ttft and send
        # delays. percentile()'s nearest-rank formula over 3 values puts
        # p50 at the middle value and p99 (and max) at the largest.
        records = [
            success_record("call-a", chunks=[5, 1, 9], ttft=100, delay_ms=10),
            success_record("call-b", chunks=[2, 2, 2], ttft=300, delay_ms=50),
            success_record("call-c", chunks=[7, 3], ttft=200, delay_ms=20),
        ]
        status, rate = self._run(records)
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["succeeded"], 3)
        # worst_itl per call: max([5,1,9])=9, max([2,2,2])=2, max([7,3])=7 -> sorted [2, 7, 9].
        self.assertEqual(rate["worst_itl_ms"], {"p50": 7, "p99": 9, "max": 9})
        # ttft per call: 100, 300, 200 -> sorted [100, 200, 300].
        self.assertEqual(rate["ttft_ms"], {"p50": 200, "p99": 300})
        # send delay per call: 10, 50, 20 -> sorted [10, 20, 50].
        self.assertEqual(rate["send_delay_ms"], {"p50": 20, "p99": 50, "max": 50})


class ShortOutputTests(unittest.TestCase):
    """short_output reads usage_completion_tokens (unwrapped), the
    server's own count from the stream's usage, not AIPerf's
    output_sequence_length recount; a call with a usage absent or below
    --osl / 2 is short. Motivating fact: a real agg call had
    usage_completion_tokens 200 (and 200 chunks) but output_sequence_
    length 89, because AIPerf re-tokenizes the returned text;
    short_output must follow the server's own count, not AIPerf's
    recount."""

    def _edit_one_successful_record(self, case_dir, usage_completion_tokens, output_sequence_length=200):
        # The "ok" fixture's last jsonl line is a profiling success
        # (fixtures/README.md / confirmed via jq: warmup first, then 3
        # profiling successes).
        jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
        lines = jsonl_lines(jsonl_path)
        record = json.loads(lines[-1])
        if output_sequence_length is None:
            record["metrics"].pop("output_sequence_length", None)
        else:
            record["metrics"]["output_sequence_length"]["value"] = output_sequence_length
        if usage_completion_tokens is None:
            record["metrics"].pop("usage_completion_tokens", None)
        else:
            record["metrics"]["usage_completion_tokens"]["value"] = usage_completion_tokens
        lines[-1] = json.dumps(record)
        jsonl_path.write_text("\n".join(lines) + "\n")

    def _run(self, usage_completion_tokens, output_sequence_length=200, osl=DEFAULT_OSL):
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            self._edit_one_successful_record(case_dir, usage_completion_tokens, output_sequence_length)
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out, osl=osl)
            rate = json.loads(out.read_text())["rates"]["1"]
        return status, rate

    def test_a_usage_well_below_half_the_osl_is_short_output_but_still_counts_as_succeeded(self):
        status, rate = self._run(usage_completion_tokens=50)
        self.assertEqual(status, 0)
        self.assertEqual(rate["succeeded"], 3, "a short output is still a success")
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["short_outputs"], 1)
        self.assertEqual(rate["invalid_reasons"], ["short_output"])
        self.assertTrue(rate["invalid"])

    def test_a_missing_usage_completion_tokens_is_also_a_short_output(self):
        status, rate = self._run(usage_completion_tokens=None)
        self.assertEqual(status, 0)
        self.assertEqual(rate["succeeded"], 3)
        self.assertEqual(rate["short_outputs"], 1)
        self.assertEqual(rate["invalid_reasons"], ["short_output"])

    def test_a_usage_exactly_at_half_the_osl_is_not_short(self):
        # osl=200 -> the floor is osl/2=100; "below" is a strict less-than,
        # so a call landing exactly on the floor must not count.
        status, rate = self._run(usage_completion_tokens=100)
        self.assertEqual(status, 0)
        self.assertEqual(rate["short_outputs"], 0)
        self.assertNotIn("short_output", rate["invalid_reasons"])

    def test_a_usage_just_below_half_the_osl_is_short(self):
        status, rate = self._run(usage_completion_tokens=99)
        self.assertEqual(status, 0)
        self.assertEqual(rate["short_outputs"], 1)
        self.assertIn("short_output", rate["invalid_reasons"])

    def test_a_low_output_sequence_length_with_a_full_usage_completion_tokens_is_not_short(self):
        # The exact real-world shape that motivated this clause: AIPerf's
        # own recount (output_sequence_length) is low, but the server's
        # own count (usage_completion_tokens) is full -- not short.
        status, rate = self._run(usage_completion_tokens=200, output_sequence_length=89)
        self.assertEqual(status, 0)
        self.assertEqual(rate["short_outputs"], 0)
        self.assertNotIn("short_output", rate["invalid_reasons"])

    def test_a_full_output_sequence_length_with_a_low_usage_completion_tokens_is_short(self):
        # The mirror image: a high AIPerf recount must not mask a low
        # server-reported count -- short_output reads usage_completion_tokens
        # only, never falls back to output_sequence_length.
        status, rate = self._run(usage_completion_tokens=50, output_sequence_length=200)
        self.assertEqual(status, 0)
        self.assertEqual(rate["short_outputs"], 1)
        self.assertIn("short_output", rate["invalid_reasons"])


class DistinctPromptsTests(unittest.TestCase):
    """distinct_prompts counts the distinct metadata.conversation_id over
    every record of the export, warmup included; prompts_repeated fires
    when distinct_prompts is below records, the count of every record
    (warmup included too)."""

    def test_records_counts_every_record_including_warmup(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(copy_case("ok", Path(d) / "case")))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3, "calls is still profiling-only, unaffected by this change")
        self.assertEqual(rate["records"], 4, "records is every record: 1 warmup + 3 profiling")

    def test_a_repeated_conversation_id_among_profiling_calls_is_still_prompts_repeated(self):
        def edit(case_dir):
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            records = [json.loads(l) for l in jsonl_lines(jsonl_path)]
            profiling = [r for r in records if r["metadata"]["benchmark_phase"] == "profiling"]
            # Force two of the three profiling calls (out of "ok"'s 1
            # warmup + 3 profiling) to share one prompt; the dict objects
            # are shared with `records`, so this mutates it too. The
            # warmup record keeps its own distinct id.
            profiling[1]["metadata"]["conversation_id"] = profiling[0]["metadata"]["conversation_id"]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")

        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            edit(case_dir)
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3)
        self.assertEqual(rate["records"], 4)
        # 4 total records, one pair of profiling calls sharing an id, the
        # warmup keeping its own: 3 distinct ids over 4 records.
        self.assertEqual(rate["distinct_prompts"], 3)
        self.assertIn("prompts_repeated", rate["invalid_reasons"])
        self.assertTrue(rate["invalid"])

    def test_a_repeated_conversation_id_shared_with_the_warmup_record_also_counts(self):
        # The warmup record participates in the distinctness count too,
        # not only the profiling calls.
        def edit(case_dir):
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            records = [json.loads(l) for l in jsonl_lines(jsonl_path)]
            warmup = next(r for r in records if r["metadata"]["benchmark_phase"] == "warmup")
            profiling = [r for r in records if r["metadata"]["benchmark_phase"] == "profiling"]
            warmup["metadata"]["conversation_id"] = profiling[0]["metadata"]["conversation_id"]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")

        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            edit(case_dir)
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3, "calls is unaffected: still only the 3 profiling records")
        self.assertEqual(rate["records"], 4)
        self.assertEqual(rate["distinct_prompts"], 3)
        self.assertIn("prompts_repeated", rate["invalid_reasons"])

    def test_all_distinct_conversation_ids_including_the_warmups_do_not_trigger_prompts_repeated(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(copy_case("ok", Path(d) / "case")))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["distinct_prompts"], rate["records"])
        self.assertNotIn("prompts_repeated", rate["invalid_reasons"])


class OfferedExpectedTests(unittest.TestCase):
    """offered_expected = R * duration-s; rate_not_offered when calls falls
    more than 4*sqrt(offered_expected) short of it (postprocess.
    OFFERED_SIGMAS)."""

    def _run(self, rate_label, duration_s):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([(rate_label, str(copy_case("ok", Path(d) / "case")))], out, duration_s=duration_s)
            rate = json.loads(out.read_text())["rates"][rate_label]
        return status, rate

    def test_far_fewer_calls_than_offered_is_rate_not_offered(self):
        # R=10, duration=10s -> offered_expected=100, floor=100-4*sqrt(100)
        # =60. The "ok" fixture's 3 calls are nowhere near that.
        status, rate = self._run("10", duration_s=10)
        self.assertEqual(status, 0)
        self.assertEqual(rate["offered_expected"], 100)
        self.assertEqual(rate["calls"], 3)
        self.assertIn("rate_not_offered", rate["invalid_reasons"])
        self.assertTrue(rate["invalid"])

    def test_calls_close_to_the_small_offered_expected_do_not_trigger_it(self):
        # R=1, duration=3s -> offered_expected=3, floor=3-4*sqrt(3)~=-3.93
        # (negative); 3 calls is not below a negative floor.
        status, rate = self._run("1", duration_s=3)
        self.assertEqual(status, 0)
        self.assertEqual(rate["offered_expected"], 3)
        self.assertEqual(rate["calls"], 3)
        self.assertNotIn("rate_not_offered", rate["invalid_reasons"])


class ExportUnreadableTests(unittest.TestCase):
    """A record that is not JSON, or lacks a field the count needs, is
    export_unreadable; counting stops for that rate only, never an
    exception, and other rate-dirs in the same run are unaffected."""

    def test_a_malformed_json_line_after_good_calls_is_export_unreadable_without_losing_them(self):
        with tempfile.TemporaryDirectory() as d:
            ok_dir = copy_case("ok", Path(d) / "rate1")
            with (ok_dir / "aiperf" / "profile_export.jsonl").open("a") as f:
                f.write("{this is not valid json\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(ok_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 3, "the 3 good calls read before the bad line must still be counted")
        self.assertEqual(rate["succeeded"], 3)
        self.assertEqual(rate["invalid_reasons"], ["export_unreadable"])
        self.assertTrue(rate["invalid"])

    def test_a_record_missing_metadata_is_export_unreadable_and_stops_counting_that_rate(self):
        with tempfile.TemporaryDirectory() as d:
            ok_dir = copy_case("ok", Path(d) / "rate1")
            jsonl_path = ok_dir / "aiperf" / "profile_export.jsonl"
            lines = jsonl_lines(jsonl_path)
            last = json.loads(lines[-1])
            del last["metadata"]  # cannot tell warmup from profiling, or anything else, without it
            lines[-1] = json.dumps(last)
            jsonl_path.write_text("\n".join(lines) + "\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(ok_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["calls"], 2, "the 2 good profiling calls before the broken record must still be counted")
        self.assertEqual(rate["succeeded"], 2)
        self.assertEqual(rate["invalid_reasons"], ["export_unreadable"])

    def test_a_broken_rate_does_not_affect_another_rate_in_the_same_run(self):
        with tempfile.TemporaryDirectory() as d:
            broken_dir = copy_case("ok", Path(d) / "rate1")
            with (broken_dir / "aiperf" / "profile_export.jsonl").open("a") as f:
                f.write("not json at all\n")
            clean_dir = copy_case("other", Path(d) / "rate2")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(broken_dir)), ("2", str(clean_dir))], out)
            doc = json.loads(out.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(doc["rates"]["1"]["invalid_reasons"], ["export_unreadable"])
        # rate "2" ("other" fixture, untouched) gets its ordinary outcome,
        # unaffected by rate "1" being broken: never an exception that would
        # have aborted the whole run before writing FILE.
        rate2 = doc["rates"]["2"]
        self.assertEqual(rate2["calls"], 3)
        self.assertEqual(rate2["succeeded"], 2)
        self.assertEqual(rate2["failures"], {"router_stream_idle_timeout": 0, "http_503_no_workers": 0, "other": 1})
        self.assertEqual(rate2["invalid_reasons"], ["other_failures"])

    def test_export_unreadable_also_suppresses_prompts_repeated(self):
        # When export_unreadable, prompts_repeated is not judged either.
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            records = [json.loads(l) for l in jsonl_lines(jsonl_path)]
            profiling = [r for r in records if r["metadata"]["benchmark_phase"] == "profiling"]
            # Would trip prompts_repeated (3 distinct ids over 4 records,
            # warmup included) if counting ran to completion.
            profiling[1]["metadata"]["conversation_id"] = profiling[0]["metadata"]["conversation_id"]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            with jsonl_path.open("a") as f:
                f.write("not json at all\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], ["export_unreadable"])


class ReasonOrderTests(unittest.TestCase):
    """invalid_reasons follows REASONS_ORDER regardless of the order the
    underlying conditions are introduced in."""

    def test_several_reasons_at_once_follow_the_fixed_order(self):
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("cancelled", Path(d) / "case")
            # Add an "other"-kind failure on top of the fixture's own
            # cancelled call (a disconnect well inside the idle window, cut
            # from the "other" fixture's own failing record).
            other_record = json.loads(jsonl_lines(FIXTURES / "other" / "aiperf" / "profile_export.jsonl")[2])
            # Both fixtures were cut from one run, so the record's prompt id
            # is already in the file; give it its own so prompts_repeated
            # stays absent.
            other_record["metadata"]["conversation_id"] = "session_999999"
            other_line = json.dumps(other_record)
            with (case_dir / "aiperf" / "profile_export.jsonl").open("a") as f:
                # The fixture jsonl already ends in a newline; writing
                # another one first would leave a blank line that
                # json.loads() cannot parse.
                f.write(other_line + "\n")
            # A version mismatch.
            summary_path = case_dir / "aiperf" / "profile_export_aiperf.json"
            summary = json.loads(summary_path.read_text())
            summary["aiperf_version"] = "0.14.0"
            summary_path.write_text(json.dumps(summary))
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        # Present: aiperf_version_mismatch, cancelled_calls, other_failures
        # - in REASONS_ORDER's order, not introduction order.
        self.assertEqual(rate["invalid_reasons"], ["aiperf_version_mismatch", "cancelled_calls", "other_failures"])
        self.assertEqual(
            [r for r in REASONS_ORDER if r in rate["invalid_reasons"]],
            rate["invalid_reasons"],
            "invalid_reasons must be a sub-sequence of REASONS_ORDER, in that order",
        )

    def test_export_unreadable_and_a_count_independent_reason_also_follow_the_order(self):
        # Once counting stops partway through a rate, no_profiling_records
        # and rate_not_offered are not judged for that rate -- both depend
        # on having read the whole file. aiperf_exit_nonzero reads a
        # separate file (exit-code) and does not depend on the jsonl at
        # all, so pairing it with export_unreadable still proves the
        # ordering (export_unreadable, 2nd in REASONS_ORDER, before
        # aiperf_exit_nonzero, 3rd) without resting on a reason that is
        # itself suppressed.
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            with (case_dir / "aiperf" / "profile_export.jsonl").open("a") as f:
                f.write("not json at all\n")
            (case_dir / "exit-code").write_text("1\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], ["export_unreadable", "aiperf_exit_nonzero"])

    def test_export_unreadable_suppresses_no_profiling_records_and_rate_not_offered_for_that_rate(self):
        # With counting stopped partway through (export_unreadable) and a
        # rate chosen so a *complete* read of only the surviving calls
        # would have tripped rate_not_offered, invalid_reasons must still
        # be exactly ["export_unreadable"] -- not also rate_not_offered.
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("ok", Path(d) / "case")
            with (case_dir / "aiperf" / "profile_export.jsonl").open("a") as f:
                f.write("not json at all\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("50", str(case_dir))], out, duration_s=10)
            rate = json.loads(out.read_text())["rates"]["50"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], ["export_unreadable"])

    def test_prompts_repeated_and_short_output_also_follow_the_order(self):
        # Start from "cancelled" (already trips cancelled_calls), add a
        # repeated conversation_id (prompts_repeated) and shrink one
        # successful call's usage_completion_tokens (short_output, which
        # reads usage_completion_tokens, not output_sequence_length);
        # expect all three in REASONS_ORDER's order.
        with tempfile.TemporaryDirectory() as d:
            case_dir = copy_case("cancelled", Path(d) / "case")
            jsonl_path = case_dir / "aiperf" / "profile_export.jsonl"
            records = [json.loads(l) for l in jsonl_lines(jsonl_path)]
            records[0]["metadata"]["conversation_id"] = records[1]["metadata"]["conversation_id"]
            for r in records:
                if r.get("error") is None and not r["metadata"].get("was_cancelled"):
                    r["metrics"]["usage_completion_tokens"]["value"] = 10
                    break
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            out = Path(d) / "postprocess.json"
            status, _stdout, _stderr = run_postprocess([("1", str(case_dir))], out)
            rate = json.loads(out.read_text())["rates"]["1"]
        self.assertEqual(status, 0)
        self.assertEqual(rate["invalid_reasons"], ["prompts_repeated", "cancelled_calls", "short_output"])
        self.assertEqual(
            [r for r in REASONS_ORDER if r in rate["invalid_reasons"]],
            rate["invalid_reasons"],
        )


class CliNoRateDirectoryTests(unittest.TestCase):
    def test_exit_1_and_the_output_file_is_not_written_when_no_rate_directory_exists(self):
        # postprocess.main returns 1 before ever opening --output when
        # none of the rate directories exists.
        with tempfile.TemporaryDirectory() as d:
            missing = Path(d) / "no-such-rate-dir"
            out = Path(d) / "postprocess.json"
            status, _stdout, stderr = run_postprocess([("1", str(missing))], out)
            self.assertFalse(out.exists())
        self.assertEqual(status, 1)
        self.assertTrue(stderr)


if __name__ == "__main__":
    unittest.main()
