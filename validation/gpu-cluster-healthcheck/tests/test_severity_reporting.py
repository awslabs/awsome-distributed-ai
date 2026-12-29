#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""What the Kubernetes agent and the quarantine Job report for a node.

Covers kubernetes/determine-severity.py and the recommendation written by
kubernetes/manifests/05-job-quarantine.yaml.
"""

import json
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

SUITE = Path(__file__).resolve().parents[1]


def determine(records):
    """Run determine-severity.py on check-*.json files with these records."""
    with tempfile.TemporaryDirectory() as tmp:
        for index, record in enumerate(records):
            (Path(tmp) / f'check-{index}.json').write_text(json.dumps(record))
        return subprocess.run(
            ['python3', str(SUITE / 'kubernetes/determine-severity.py'), '--results-dir', tmp],
            text=True, capture_output=True, check=True, timeout=10).stdout.strip()


def recommendation(status, severity):
    """Run the Job's summary snippet with the shell variables filled in."""
    manifest = (SUITE / 'kubernetes/manifests/05-job-quarantine.yaml').read_text()
    start = manifest.index('SUMMARY=$(python3 -c "') + len('SUMMARY=$(python3 -c "')
    code = textwrap.dedent(manifest[start:manifest.index('\n              ")', start)])
    for name, value in (('NODE', 'node-a'), ('STATUS', status), ('SEVERITY', severity)):
        code = code.replace('${%s}' % name, value)
    out = subprocess.run(['python3', '-c', code], text=True, capture_output=True,
                         check=True, timeout=10).stdout
    return json.loads(out)['recommendation']


class DetermineSeverity(unittest.TestCase):
    def test_all_checks_passing_is_pass_pass(self):
        self.assertEqual(determine([{'status': 'PASS', 'severity': 'PASS'},
                                    {'status': 'PASS', 'severity': ''}]), 'pass:PASS')

    def test_skipped_checks_do_not_rename_a_pass(self):
        self.assertEqual(determine([{'status': 'PASS', 'severity': 'PASS'},
                                    {'status': 'SKIP', 'severity': 'SKIP'}]), 'pass:PASS')

    def test_higher_severities_keep_their_names(self):
        for status, severity, expected in (('WARN', 'MONITOR', 'warn:MONITOR'),
                                           ('FAIL', 'RESET', 'fail:RESET'),
                                           ('FAIL', 'REBOOT', 'fail:REBOOT'),
                                           ('FAIL', 'ISOLATE', 'fail:ISOLATE')):
            with self.subTest(severity=severity):
                self.assertEqual(determine([{'status': 'PASS', 'severity': 'PASS'},
                                            {'status': status, 'severity': severity}]), expected)

    def test_no_result_files_is_fail_reset(self):
        self.assertEqual(determine([]), 'fail:RESET')


class QuarantineRecommendation(unittest.TestCase):
    def test_recommendation_follows_status_and_severity(self):
        for status, severity, expected in (('pass', 'PASS', 'return-to-service'),
                                           ('warn', 'MONITOR', 'investigate'),
                                           ('fail', 'RESET', 'investigate'),
                                           ('fail', 'REBOOT', 'investigate'),
                                           ('fail', 'ISOLATE', 'replace')):
            with self.subTest(status=status, severity=severity):
                self.assertEqual(recommendation(status, severity), expected)


if __name__ == '__main__':
    unittest.main()
