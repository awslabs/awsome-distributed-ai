"""measure/router_probe.py (new in revision 5, runs in the Job): polls the
router's /metrics until the expected workers are registered, then polls
`/v1/completions` until one answers 200, both inside one shared deadline.
Contract: CONTRACT.md, "## Revision 5", section
"measure/router_probe.py (new, runs in the Job)".

Pure functions (`expected_workers`, `registered`, `matches`, `wait`) are
tested directly; `wait` takes `fetch`/`post`/`clock`/`sleep` as injected
callables, so no real network or real waiting is involved anywhere here.
"""
from __future__ import annotations

import contextlib
import http.client
import unittest

import router_probe

from _support import run_main

# Real /metrics text (coordinator-supplied, captured from live routers;
# the two worker_url addresses are replaced with documentation-range IPs
# per internal-IP-redaction convention -- the values themselves are never
# read by registered(), only the metric name/label/value shape is).
METRICS_AGG = """\
# HELP sgl_router_workers Number of healthy workers per mode
# TYPE sgl_router_workers gauge
sgl_router_workers{mode="plain"} 2
sgl_router_workers{mode="prefill"} 0
sgl_router_workers{mode="decode"} 0
# HELP sgl_router_worker_health Per-worker health (1 healthy, 0 not)
# TYPE sgl_router_worker_health gauge
sgl_router_worker_health{worker_url="http://192.0.2.10:30000"} 1
sgl_router_worker_health{worker_url="http://192.0.2.11:30000"} 1
"""

METRICS_PD = """\
# HELP sgl_router_workers Number of healthy workers per mode
# TYPE sgl_router_workers gauge
sgl_router_workers{mode="plain"} 0
sgl_router_workers{mode="prefill"} 1
sgl_router_workers{mode="decode"} 1
"""

METRICS_WITH_UNRELATED_COUNTER = """\
# HELP sgl_router_workers Number of healthy workers per mode
# TYPE sgl_router_workers gauge
sgl_router_workers{mode="plain"} 0
sgl_router_workers{mode="prefill"} 1
sgl_router_workers{mode="decode"} 1
# HELP sgl_router_requests_total Total requests handled
# TYPE sgl_router_requests_total counter
sgl_router_requests_total 42
"""

METRICS_NO_WORKERS_LINE = """\
# HELP sgl_router_requests_total Total requests handled
# TYPE sgl_router_requests_total counter
sgl_router_requests_total 42
"""


class ExpectedWorkersTests(unittest.TestCase):
    """expected_workers(spec): "agg=2" -> {"plain": 2}; "decode=1
    prefill=1" -> {"decode": 1, "prefill": 1}; empty -> ValueError."""

    def test_agg_maps_to_mode_plain(self):
        self.assertEqual(router_probe.expected_workers("agg=2"), {"plain": 2})

    def test_decode_and_prefill_map_to_their_own_mode_names(self):
        self.assertEqual(router_probe.expected_workers("decode=1 prefill=1"), {"decode": 1, "prefill": 1})

    def test_the_order_of_roles_in_the_spec_does_not_matter(self):
        self.assertEqual(router_probe.expected_workers("prefill=1 decode=2"), {"prefill": 1, "decode": 2})

    def test_an_empty_spec_is_a_value_error(self):
        with self.assertRaises(ValueError):
            router_probe.expected_workers("")


class RegisteredTests(unittest.TestCase):
    """registered(text): {mode: int} from lines
    sgl_router_workers{mode="<m>"} <n> of a /metrics body."""

    def test_an_agg_routers_metrics_body_parses_to_one_mode(self):
        self.assertEqual(router_probe.registered(METRICS_AGG), {"plain": 2, "prefill": 0, "decode": 0})

    def test_a_pd_routers_metrics_body_parses_to_two_modes(self):
        self.assertEqual(router_probe.registered(METRICS_PD), {"plain": 0, "prefill": 1, "decode": 1})

    def test_unrelated_sgl_router_metric_lines_are_not_mistaken_for_worker_counts(self):
        self.assertEqual(router_probe.registered(METRICS_WITH_UNRELATED_COUNTER), {"plain": 0, "prefill": 1, "decode": 1})

    def test_help_and_type_comment_lines_are_ignored(self):
        # METRICS_PD already interleaves # HELP / # TYPE lines; a direct
        # check that a body with *only* comments and an unrelated counter,
        # no sgl_router_workers line at all, yields nothing.
        self.assertEqual(router_probe.registered(METRICS_NO_WORKERS_LINE), {})

    def test_worker_health_lines_are_not_mistaken_for_worker_counts(self):
        # METRICS_AGG also carries sgl_router_worker_health{worker_url=...}
        # lines; only mode="<m>" counts under the workers metric name must
        # be read.
        self.assertNotIn("http://192.0.2.10:30000", router_probe.registered(METRICS_AGG))
        self.assertEqual(len(router_probe.registered(METRICS_AGG)), 3)


class MatchesTests(unittest.TestCase):
    """matches(expected, found): every expected mode's count equals the
    expected count exactly; a mode absent counts 0; modes not expected are
    ignored."""

    def test_an_exact_match_is_true(self):
        self.assertTrue(router_probe.matches({"plain": 2}, {"plain": 2}))

    def test_fewer_than_expected_is_false(self):
        self.assertFalse(router_probe.matches({"plain": 2}, {"plain": 1}))

    def test_more_than_expected_is_also_false(self):
        # Exact equality, not "at least" -- a router that has registered
        # more workers than expected is not a match either.
        self.assertFalse(router_probe.matches({"plain": 2}, {"plain": 3}))

    def test_an_absent_mode_counts_as_zero(self):
        self.assertFalse(router_probe.matches({"decode": 1, "prefill": 1}, {"decode": 1}))

    def test_a_mode_present_in_found_but_not_expected_is_ignored(self):
        self.assertTrue(router_probe.matches({"decode": 1, "prefill": 1}, {"decode": 1, "prefill": 1, "plain": 5}))

    def test_every_expected_mode_must_match_not_just_one(self):
        self.assertFalse(router_probe.matches({"decode": 1, "prefill": 1}, {"decode": 1, "prefill": 2}))


class FakeTime:
    """Ties a fake `clock` and a fake `sleep` to the same counter, the way
    real `time.time`/`time.sleep` would stay in sync -- needed to prove
    `wait`'s single shared deadline (clock() + wait_s) rather than merely
    recording call counts the way kube.py's retry tests do."""

    def __init__(self, start=0):
        self.t = start
        self.sleep_calls = []

    def clock(self):
        return self.t

    def sleep(self, seconds):
        self.sleep_calls.append(seconds)
        self.t += seconds


def canned(*values):
    """A fetch/post stand-in that returns (or raises) the next item of
    `values` on each call, repeating the last item once exhausted."""
    state = {"i": 0}

    def call(*_args, **_kwargs):
        i = min(state["i"], len(values) - 1)
        state["i"] += 1
        value = values[i]
        if isinstance(value, BaseException) or (isinstance(value, type) and issubclass(value, BaseException)):
            raise value
        return value

    return call


class WaitSuccessPathTests(unittest.TestCase):
    def test_both_phases_succeed_on_the_first_try(self):
        ft = FakeTime()
        calls = {"fetch": [], "post": []}

        def fetch(url):
            calls["fetch"].append(url)
            return METRICS_PD

        def post(url, model):
            calls["post"].append((url, model))
            return 200

        result = router_probe.wait(
            "http://router", "my-model", "decode=1 prefill=1", 60, fetch, post, ft.clock, ft.sleep,
        )
        self.assertIsNone(result)
        self.assertEqual(calls["fetch"], ["http://router/metrics"])
        self.assertEqual(calls["post"], [("http://router/v1/completions", "my-model")])
        self.assertEqual(ft.sleep_calls, [], "no retry needed, so no sleep")

    def test_registration_needs_a_couple_of_retries_before_matching(self):
        ft = FakeTime()
        fetch = canned(METRICS_AGG, METRICS_AGG, METRICS_PD)  # matches on the 3rd try
        post = canned(200)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 60, fetch, post, ft.clock, ft.sleep)
        self.assertIsNone(result)
        self.assertEqual(ft.sleep_calls, [10, 10], "slept between the two failed registration attempts")

    def test_the_completion_check_needs_a_couple_of_retries_before_a_200(self):
        ft = FakeTime()
        fetch = canned(METRICS_PD)
        post = canned(503, 503, 200)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 60, fetch, post, ft.clock, ft.sleep)
        self.assertIsNone(result)

    def test_a_non_oserror_exception_from_fetch_is_also_retried(self):
        # "Any exception from fetch/post/parsing is retried" -- not just
        # OSError/network-shaped ones. http.client.IncompleteRead is a
        # plain Exception (HTTPException), not an OSError, so a narrowed
        # `except OSError` would let it propagate uncaught instead.
        ft = FakeTime()
        fetch = canned(http.client.IncompleteRead(b""), http.client.IncompleteRead(b""), METRICS_PD)
        post = canned(200)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 60, fetch, post, ft.clock, ft.sleep)
        self.assertIsNone(result)

    def test_a_non_oserror_exception_from_post_is_also_retried(self):
        ft = FakeTime()
        fetch = canned(METRICS_PD)
        post = canned(ValueError("boom"), 200)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 60, fetch, post, ft.clock, ft.sleep)
        self.assertIsNone(result)


class WaitNeverRegistersTests(unittest.TestCase):
    """wait() returns the "not registered" message, with the last observed
    counts, when the deadline passes before matches() ever succeeds."""

    def test_a_partial_registration_that_never_completes_is_reported_with_its_last_counts(self):
        ft = FakeTime()
        # Never matches decode=1/prefill=1: always reports the agg body
        # (plain=2, prefill=0, decode=0), so decode and prefill both stay
        # short. <obs> lists every mode the router reported (not just the
        # expected ones), sorted by mode name -- so "plain=2" appears too,
        # between "decode=0" and "prefill=0".
        fetch = lambda url: METRICS_AGG  # noqa: E731
        post = canned(200)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router has not registered decode=1 prefill=1 within 25 s (last: decode=0 plain=2 prefill=0)")

    def test_a_metrics_body_with_no_workers_line_is_reported_as_no_workers(self):
        ft = FakeTime()
        fetch = lambda url: METRICS_NO_WORKERS_LINE  # noqa: E731
        post = canned(200)
        result = router_probe.wait("http://router", "m", "agg=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router has not registered agg=1 within 25 s (last: no sgl_router_workers)")

    def test_a_persistently_raising_fetch_is_retried_and_its_last_exception_is_reported(self):
        ft = FakeTime()

        def fetch(url):
            raise TimeoutError("connection timed out")

        post = canned(200)
        result = router_probe.wait("http://router", "m", "agg=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router has not registered agg=1 within 25 s (last: TimeoutError: connection timed out)")

    def test_a_persistently_raising_non_oserror_fetch_is_also_retried_and_reported(self):
        # TimeoutError above is itself an OSError subclass; ValueError is
        # not, so this is the test that a narrowed `except OSError` cannot
        # pass: "any exception from fetch/post/parsing is retried" means
        # ALL exceptions, not just OSError-shaped ones.
        ft = FakeTime()

        def fetch(url):
            raise ValueError("bad")

        post = canned(200)
        result = router_probe.wait("http://router", "m", "agg=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router has not registered agg=1 within 25 s (last: ValueError: bad)")


class WaitNeverCompletesTests(unittest.TestCase):
    """Registration succeeds, but the completion check never gets a 200
    before the deadline."""

    def test_a_persistent_503_is_reported_as_the_last_http_status(self):
        ft = FakeTime()
        fetch = canned(METRICS_PD)
        post = canned(503)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router answered no completion within 25 s (last: HTTP 503)")

    def test_a_persistently_raising_post_is_retried_and_its_last_exception_is_reported(self):
        ft = FakeTime()
        fetch = canned(METRICS_PD)

        def post(url, model):
            raise ConnectionError("refused")

        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router answered no completion within 25 s (last: ConnectionError: refused)")


class WaitSharedDeadlineTests(unittest.TestCase):
    """"both inside one deadline clock() + wait_s": time already spent
    waiting for registration is not refunded to the completion check."""

    def test_registration_eating_most_of_the_budget_leaves_little_for_completion(self):
        ft = FakeTime()
        # Registration matches only on the 3rd attempt: 2 sleeps of 10 s
        # each, so by the time it succeeds the clock reads 20 (out of a
        # 25 s budget). A buggy implementation that reset the deadline for
        # the completion phase would let this run far past 2*25=50; a
        # correctly shared deadline keeps the whole run close to 25-35.
        fetch = canned(METRICS_AGG, METRICS_AGG, METRICS_PD)
        post = canned(503)  # never completes
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 25, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router answered no completion within 25 s (last: HTTP 503)")
        self.assertLess(ft.t, 40, "the completion phase must not get a fresh 25 s budget of its own")

    def test_registration_that_barely_fits_leaves_no_time_at_all_for_completion(self):
        # Registration succeeds only on the very last possible attempt
        # before the deadline; completion must then fail immediately
        # (or after at most one more poll interval), not get its own
        # fresh window.
        ft = FakeTime()
        fetch = canned(METRICS_AGG, METRICS_AGG, METRICS_AGG, METRICS_PD)  # 3 sleeps = 30 s used
        post = canned(503)
        result = router_probe.wait("http://router", "m", "decode=1 prefill=1", 31, fetch, post, ft.clock, ft.sleep)
        self.assertEqual(result, "router answered no completion within 31 s (last: HTTP 503)")
        self.assertLess(ft.t, 50)


@contextlib.contextmanager
def patched_wait(fake):
    """Monkeypatch `router_probe.wait = fake` so the CLI contract (argument
    wiring, stdout, exit code) can be tested without any real network or
    real waiting, the same way other modules' tests replace `kubectl`."""
    original = router_probe.wait
    router_probe.wait = fake
    try:
        yield
    finally:
        router_probe.wait = original


def cli_argv(router_url="http://router", model="my-model", expected_workers="agg=1", wait_s="60"):
    return ["--router-url", router_url, "--model", model, "--expected-workers", expected_workers, "--wait-s", wait_s]


class CliTests(unittest.TestCase):
    def test_success_exits_0(self):
        with patched_wait(lambda *a, **kw: None):
            status, _stdout, _stderr = run_main(router_probe.main, cli_argv())
        self.assertEqual(status, 0)

    def test_a_reason_from_wait_is_printed_and_exits_1(self):
        # The reason goes to stdout specifically (confirmed by the
        # coordinator's Revision 5 clarification), not just "somewhere".
        reason = "router has not registered agg=1 within 60 s (last: no sgl_router_workers)"
        with patched_wait(lambda *a, **kw: reason):
            status, stdout, _stderr = run_main(router_probe.main, cli_argv())
        self.assertEqual(status, 1)
        self.assertIn(reason, stdout)

    def test_the_cli_arguments_are_passed_through_to_wait_unchanged(self):
        captured = {}

        # main() calls wait(router_url, model, spec, wait_s) with only four
        # positional arguments; fetch/post/clock/sleep are keyword
        # arguments with their own defaults inside router_probe.py, so the
        # fake must tolerate being called without them.
        def fake_wait(router_url, model, spec, wait_s, **_kw):
            captured.update(router_url=router_url, model=model, spec=spec, wait_s=wait_s)
            return None

        with patched_wait(fake_wait):
            status, _stdout, _stderr = run_main(
                router_probe.main, cli_argv(router_url="http://r2", model="m2", expected_workers="decode=1 prefill=1", wait_s="45")
            )
        self.assertEqual(status, 0)
        self.assertEqual(captured["router_url"], "http://r2")
        self.assertEqual(captured["model"], "m2")
        self.assertEqual(captured["spec"], "decode=1 prefill=1")
        self.assertEqual(captured["wait_s"], 45, "--wait-s must be read as an int")


if __name__ == "__main__":
    unittest.main()
