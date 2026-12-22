"""The kubectl call and the argv lookup that snapshot.py and verify_transport.py share."""
import os
import subprocess
import sys
import time

RETRY_WAITS_S = (2, 4, 8)
TIMEOUT_S = 300


def retry_waits_s():
    """RETRY_WAITS_S, or KUBE_RETRY_WAITS_S's comma-separated seconds when set: lets a test that
    runs kubectl() in a subprocess (so it cannot monkeypatch sleep=) skip the real waits instead."""
    override = os.environ.get("KUBE_RETRY_WAITS_S")
    return tuple(float(w) for w in override.split(",")) if override else RETRY_WAITS_S


def kubectl(*args, sleep=time.sleep):
    """kubectl's stdout; a failed or stalled call is made again after each wait of retry_waits_s()."""
    cmd = ["kubectl", *args]
    for wait in (*retry_waits_s(), None):
        try:
            return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=TIMEOUT_S).stdout
        except subprocess.TimeoutExpired:
            error = subprocess.CalledProcessError(-1, cmd, stderr=f"timed out after {TIMEOUT_S} s")
        except subprocess.CalledProcessError as exc:
            error = exc
        if wait is None:
            sys.stderr.write(error.stderr or "")
            raise error
        sleep(wait)


def flag(args, name, default=None):
    """The value of --name in an argv list, written as two items or as --name=value."""
    for i, arg in enumerate(args):
        if arg == name and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default
