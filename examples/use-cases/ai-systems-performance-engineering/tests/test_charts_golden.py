"""The charts under run.sh's result and nccl-protocols.sh's table, for the result files of the run of 2026-11-03.

After an intended change, write the expected outputs again from tests/fixtures/spain-20261103:
GPUS_PER_NODE=8 python3 ../../../lib/workshop.py nccl-protocols-table nccl-protocols/20261103T133213Z \\
    > nccl-protocols.txt
and, for sdpa-result.txt, the lines of workshop.result_lines() that the first test builds.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
FIXTURE = LAB / 'tests/fixtures/spain-20261103'
sys.path.insert(0, str(LAB / 'lib'))
import workshop  # noqa: E402


class ChartsGoldenTest(unittest.TestCase):
    def test_the_result_of_sdpa_and_its_three_charts(self):
        run = json.loads((FIXTURE / 'sdpa/run.json').read_text())
        lines = workshop.result_lines(run['plan'], FIXTURE / 'sdpa', run, FIXTURE, 16)
        self.assertEqual('\n'.join(lines) + '\n', (FIXTURE / 'sdpa-result.txt').read_text())

    def test_the_protocol_table_and_its_chart(self):
        # A relative directory, so that the printed log paths do not depend on the checkout.
        env = {'PATH': os.environ['PATH'], 'GPUS_PER_NODE': '8'}
        result = subprocess.run([sys.executable, str(LAB / 'lib/workshop.py'), 'nccl-protocols-table',
                                 'nccl-protocols/20261103T133213Z'], cwd=FIXTURE, env=env,
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, (FIXTURE / 'nccl-protocols.txt').read_text())


if __name__ == '__main__':
    unittest.main()
