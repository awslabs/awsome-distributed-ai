# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""The orchestrator's time limit for each check; no GPU, DCGM or NCCL command runs.

Checks 4, 5 and 6 are replaced by stubs that sleep. Check 1 runs as shipped,
with `pgrep` and `dcgmi` mocked, to show that its own timeout fires before the
orchestrator's. Short limits are set through the same environment variables
that set them in production.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

SUITE = Path(__file__).resolve().parents[1]
STUBS = {
    4: '4-dcgm-diag-l4.sh',
    5: '5-nccl-allreduce.sh',
    6: '6-efa-loopback.sh',
}
MOCKS = {
    'pgrep': 'echo 4242',
    'dcgmi': 'case "$1" in diag) exec sleep 30;; *) echo "Version : 4.8.0";; esac',
}


class OrchestratorTimeLimitTests(unittest.TestCase):

    def run_check(self, check, sleep=0, args=(), **env_overrides):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'suite'
            bindir = Path(tmp) / 'bin'
            shutil.copytree(SUITE, root, ignore=shutil.ignore_patterns('tests', '__pycache__'))
            if check in STUBS:
                (root / 'checks' / STUBS[check]).write_text(f'#!/bin/bash\nsleep {sleep}\n')
            bindir.mkdir()
            for name, body in MOCKS.items():
                (bindir / name).write_text('#!/bin/sh\n' + body + '\n')
                (bindir / name).chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.endswith('TIMEOUT') and not k.startswith(('NCCL_', 'DCGM_', 'CHECK_'))}
            env.update(PATH=f'{bindir}:/usr/bin:/bin', INSTANCE_TYPE='p5.48xlarge',
                       RESULTS_DIR=str(Path(tmp) / 'results'))
            env.update(env_overrides)
            result = subprocess.run(
                ['bash', str(root / 'gpu-healthcheck.sh'), '--check', str(check), '--exclusive', '-v', *args],
                env=env, text=True, capture_output=True, timeout=60)
            output = result.stdout + result.stderr
            match = re.search(rf'Check {check} time limit: (\d+)s', output)
            return result.returncode, int(match.group(1)) if match else None, output

    def test_a_check_gets_its_own_limit_plus_the_margin(self):
        code, limit, output = self.run_check(4, 1, DCGM_L4_TIMEOUT='1000', CHECK_TIMEOUT_MARGIN='3')
        self.assertEqual(limit, 1003, output)
        self.assertEqual(code, 0, output)
        self.assertNotIn('timed out', output)

    def test_the_default_exceeds_the_checks_own_default(self):
        _, limit, output = self.run_check(4)
        self.assertEqual(limit, 9300, output)

    def test_raising_the_checks_own_limit_raises_the_orchestrators(self):
        _, limit, output = self.run_check(4, DCGM_L4_TIMEOUT='12000')
        self.assertEqual(limit, 12300, output)

    def test_the_limit_is_never_below_900_s(self):
        _, limit, output = self.run_check(4, DCGM_L4_TIMEOUT='60')
        self.assertEqual(limit, 900, output)

    def test_durations_take_the_forms_timeout_accepts(self):
        for value, expected in (('150m', 9300), ('9000s', 9300), ('3h', 11100), ('0900', 1200),
                                ('2.5h', 9300), ('8999.5', 9300)):
            _, limit, output = self.run_check(4, DCGM_L4_TIMEOUT=value)
            self.assertEqual(limit, expected, f'{value}: {output}')

    def test_an_own_limit_of_0_leaves_the_orchestrator_without_one(self):
        _, limit, output = self.run_check(4, DCGM_L4_TIMEOUT='0')
        self.assertEqual(limit, 0, output)

    def test_an_own_limit_it_cannot_read_falls_back_to_900_s(self):
        _, limit, output = self.run_check(4, DCGM_L4_TIMEOUT='2,5h')
        self.assertEqual(limit, 900, output)
        self.assertIn('not a duration', output)

    def test_check_5_counts_the_isolation_sub_tests(self):
        _, limit, output = self.run_check(5, NCCL_TIMEOUT='1000', NCCL_ISOLATION_TESTS='1',
                                          NCCL_ISOLATION_TIMEOUT='10', CHECK_TIMEOUT_MARGIN='1')
        self.assertEqual(limit, 1021, output)
        _, limit, output = self.run_check(5, NCCL_TIMEOUT='1000', CHECK_TIMEOUT_MARGIN='1')
        self.assertEqual(limit, 1001, output)

    def test_a_check_without_its_own_limit_gets_900_s(self):
        _, limit, output = self.run_check(6)
        self.assertEqual(limit, 900, output)

    def test_an_explicit_timeout_applies_to_every_check(self):
        code, limit, output = self.run_check(4, 5, args=('--timeout', '1'), DCGM_L4_TIMEOUT='9000')
        self.assertEqual(limit, 1, output)
        self.assertNotEqual(code, 0, output)
        self.assertIn('Check timed out after 1s', output)
        _, limit, output = self.run_check(4, CHECK_TIMEOUT='7')
        self.assertEqual(limit, 7, output)

    def test_the_margin_must_be_above_0(self):
        for margin in ('0', 'ten'):
            code, _, output = self.run_check(4, CHECK_TIMEOUT_MARGIN=margin)
            self.assertNotEqual(code, 0, output)
            self.assertIn('CHECK_TIMEOUT_MARGIN must be', output)

    def test_the_checks_own_timeout_fires_first_and_names_the_command(self):
        code, limit, output = self.run_check(1, DCGM_TIMEOUT='2')
        self.assertEqual(limit, 900, output)
        self.assertNotEqual(code, 0, output)
        self.assertIn('DCGM L2 diagnostics timed out after 2s', output)
        self.assertNotIn('Check timed out after', output)


if __name__ == '__main__':
    unittest.main()
