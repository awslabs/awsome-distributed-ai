"""kube.py: `kubectl(*args, sleep=time.sleep)` and `flag(args, name,
default=None)`, shared by snapshot.py and verify_transport.py. Only those
two. Contract: CONTRACT.md, section "Interface" and `snapshot.py` ("Files
in measure/ after this PR": kube.py), and "## Revision 3", section
"kube.py" (a 300 s timeout, `TimeoutExpired` retried like a failure, a
synthesized `CalledProcessError` on exhaustion, stderr written before
raising).

Revision 1 had a copy of the retry test under both test_snapshot.py and
test_verify_transport.py, testing each module's own `kubectl`; revision 2
moves the one real implementation into kube.py, so the retry behaviour is
tested once here, against `kube.kubectl` directly.
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import unittest
from unittest.mock import patch

import kube


class KubectlRetryTests(unittest.TestCase):
    """kubectl(*args) retries a failed call 3 more times, waiting 2, 4, 8 s,
    then raises subprocess.CalledProcessError; it returns stdout on
    success."""

    def test_a_persistently_failing_call_is_retried_three_times_then_raises(self):
        waits = []
        error = subprocess.CalledProcessError(1, ["kubectl", "get", "pods"])
        with patch("subprocess.run", side_effect=error) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(run.call_count, 4, "one call plus three retries")
        self.assertEqual(waits, [2, 4, 8])

    def test_a_call_that_recovers_before_the_retries_are_exhausted_succeeds(self):
        error = subprocess.CalledProcessError(1, ["kubectl", "get", "pods"])
        ok = subprocess.CompletedProcess(["kubectl", "get", "pods"], 0, stdout="{}", stderr="")
        with patch("subprocess.run", side_effect=[error, error, ok]):
            waits = []
            result = kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(result, "{}")
        self.assertEqual(waits, [2, 4])

    def test_a_call_that_succeeds_first_try_does_not_sleep_or_retry(self):
        ok = subprocess.CompletedProcess(["kubectl", "get", "pods"], 0, stdout='{"items": []}', stderr="")
        waits = []
        with patch("subprocess.run", return_value=ok) as run:
            result = kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(result, '{"items": []}')
        self.assertEqual(run.call_count, 1)
        self.assertEqual(waits, [])

    def test_subprocess_run_is_called_with_check_true_captured_text_output_and_a_300s_timeout(self):
        ok = subprocess.CompletedProcess(["kubectl", "get", "pods"], 0, stdout="{}", stderr="")
        with patch("subprocess.run", return_value=ok) as run:
            kube.kubectl("get", "pods", sleep=lambda _s: None)
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["kubectl", "get", "pods"])
        self.assertTrue(kwargs.get("check"))
        self.assertTrue(kwargs.get("text"))
        self.assertTrue(kwargs.get("capture_output"))
        # Revision 3: "subprocess.run gets timeout=300."
        self.assertEqual(kwargs.get("timeout"), 300)

    def test_the_last_failures_stderr_is_written_to_this_processs_stderr_before_raising(self):
        # Revision 3: "When the last retry fails, kubectl's stderr is
        # written to this process's stderr before raising."
        error = subprocess.CalledProcessError(1, ["kubectl", "get", "pods"], stderr="boom from kubectl")
        captured = io.StringIO()
        with patch("subprocess.run", side_effect=error):
            with contextlib.redirect_stderr(captured):
                with self.assertRaises(subprocess.CalledProcessError):
                    kube.kubectl("get", "pods", sleep=lambda _s: None)
        self.assertIn("boom from kubectl", captured.getvalue())

    def test_a_non_final_failures_stderr_is_not_written(self):
        # Only the *last* (exhausting) failure's stderr goes to our own
        # stderr -- not every retried attempt's.
        error = subprocess.CalledProcessError(1, ["kubectl", "get", "pods"], stderr="transient blip")
        ok = subprocess.CompletedProcess(["kubectl", "get", "pods"], 0, stdout="{}", stderr="")
        captured = io.StringIO()
        with patch("subprocess.run", side_effect=[error, ok]):
            with contextlib.redirect_stderr(captured):
                kube.kubectl("get", "pods", sleep=lambda _s: None)
        self.assertNotIn("transient blip", captured.getvalue())


class TimeoutRetryTests(unittest.TestCase):
    """Revision 3: "a subprocess.TimeoutExpired is retried like a failure,
    and after the last retry raised as subprocess.CalledProcessError
    (returncode=-1, cmd=..., stderr='timed out after 300 s')."""

    def test_a_persistently_timing_out_call_is_retried_and_finally_raises_a_synthesized_error(self):
        waits = []
        timeout = subprocess.TimeoutExpired(cmd=["kubectl", "get", "pods"], timeout=300)
        with patch("subprocess.run", side_effect=timeout) as run:
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(run.call_count, 4, "one call plus three retries, same budget as CalledProcessError")
        self.assertEqual(waits, [2, 4, 8])
        self.assertEqual(ctx.exception.returncode, -1)
        self.assertEqual(ctx.exception.stderr, "timed out after 300 s")

    def test_a_timeout_that_recovers_before_the_retries_are_exhausted_succeeds(self):
        timeout = subprocess.TimeoutExpired(cmd=["kubectl", "get", "pods"], timeout=300)
        ok = subprocess.CompletedProcess(["kubectl", "get", "pods"], 0, stdout="{}", stderr="")
        waits = []
        with patch("subprocess.run", side_effect=[timeout, timeout, ok]):
            result = kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(result, "{}")
        self.assertEqual(waits, [2, 4])

    def test_a_called_process_error_and_a_timeout_share_one_retry_budget(self):
        # A buggy implementation that gave CalledProcessError and
        # TimeoutExpired each their own 3-retry counter would let this
        # sequence (3 CalledProcessErrors, then a 4th-attempt timeout that
        # itself still has "retries left") succeed; the shared budget must
        # instead be exhausted by the 4th attempt and raise.
        cmd = ["kubectl", "get", "pods"]
        errors = [subprocess.CalledProcessError(1, cmd), subprocess.CalledProcessError(1, cmd),
                  subprocess.CalledProcessError(1, cmd), subprocess.TimeoutExpired(cmd=cmd, timeout=300)]
        waits = []
        with patch("subprocess.run", side_effect=errors) as run:
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                kube.kubectl("get", "pods", sleep=waits.append)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(waits, [2, 4, 8])
        # The exhausting (4th, final) attempt was the timeout, so the
        # raised error is the synthesized one.
        self.assertEqual(ctx.exception.returncode, -1)
        self.assertEqual(ctx.exception.stderr, "timed out after 300 s")

    def test_a_final_attempt_that_is_a_called_process_error_is_raised_as_is_not_synthesized(self):
        # The mirror image: timeouts first, then a real CalledProcessError
        # as the exhausting attempt -- the raised error must be that real
        # one (its own returncode/stderr), not the synthesized -1/"timed
        # out" one.
        cmd = ["kubectl", "get", "pods"]
        errors = [subprocess.TimeoutExpired(cmd=cmd, timeout=300), subprocess.TimeoutExpired(cmd=cmd, timeout=300),
                  subprocess.TimeoutExpired(cmd=cmd, timeout=300), subprocess.CalledProcessError(7, cmd, stderr="boom real")]
        with patch("subprocess.run", side_effect=errors):
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                kube.kubectl("get", "pods", sleep=lambda _s: None)
        self.assertEqual(ctx.exception.returncode, 7)
        self.assertEqual(ctx.exception.stderr, "boom real")

    def test_the_synthesized_timeout_errors_stderr_is_also_written_to_this_processs_stderr(self):
        timeout = subprocess.TimeoutExpired(cmd=["kubectl", "get", "pods"], timeout=300)
        captured = io.StringIO()
        with patch("subprocess.run", side_effect=timeout):
            with contextlib.redirect_stderr(captured):
                with self.assertRaises(subprocess.CalledProcessError):
                    kube.kubectl("get", "pods", sleep=lambda _s: None)
        self.assertIn("timed out after 300 s", captured.getvalue())


class FlagTests(unittest.TestCase):
    """flag(args, name, default=None): the value of --name in an argv list,
    written as two items or as --name=value."""

    def test_the_separate_value_spelling_is_read(self):
        self.assertEqual(kube.flag(["--stream-idle-timeout-secs", "45"], "--stream-idle-timeout-secs"), "45")

    def test_the_equals_spelling_is_read(self):
        self.assertEqual(kube.flag(["--stream-idle-timeout-secs=45"], "--stream-idle-timeout-secs"), "45")

    def test_an_absent_flag_returns_the_default(self):
        self.assertIsNone(kube.flag([], "--stream-idle-timeout-secs"))
        self.assertEqual(kube.flag([], "--stream-idle-timeout-secs", "180"), "180")
        self.assertEqual(kube.flag(["--other", "x"], "--stream-idle-timeout-secs", "180"), "180")

    def test_an_unrelated_boolean_style_flag_does_not_disturb_the_default(self):
        # --disable-circuit-breaker takes no value; callers detect its
        # presence with plain membership, not flag(). Asking flag() for a
        # different name must not choke on it and must still fall back to
        # the default.
        self.assertEqual(kube.flag(["--disable-circuit-breaker"], "--stream-idle-timeout-secs", "180"), "180")

    def test_a_value_shaped_like_a_flag_is_still_read_literally(self):
        # The value after a separate-value flag is taken as-is, even if it
        # happens to look like another flag.
        self.assertEqual(kube.flag(["--stream-idle-timeout-secs", "--cb-cool-down-secs"], "--stream-idle-timeout-secs"),
                          "--cb-cool-down-secs")

    def test_the_last_item_being_the_flag_with_no_following_value_falls_back_to_default(self):
        self.assertEqual(kube.flag(["--stream-idle-timeout-secs"], "--stream-idle-timeout-secs", "180"), "180")


if __name__ == "__main__":
    unittest.main()
