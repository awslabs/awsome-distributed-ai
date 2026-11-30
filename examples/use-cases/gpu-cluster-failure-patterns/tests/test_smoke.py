# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Smoke tests that need no GPU: syntax, and job.sh's six incidents against stub Slurm commands."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parent.parent
# What each incident's job must pass to its ranks (plugin-state.sh for Incident 1, workload.py otherwise).
INCIDENT_ARGUMENTS = {
    1: ['plugin-state.sh hide', 'sweep-rank.sh'],
    2: ['--writer-rank=9', '--inject'],
    3: ['dataloader', '--dataset-cache=rank-thread'],
    4: ['--corrupt-rank=13', '--corrupt-step=37', '--corrupt-bit=22'],
    5: ['--assert-rank=0', '--assert-step=201'],
    6: ['device', '--duration-seconds=120'],
}
STUB_SRUN = '''#!/bin/bash
printf '%s\\n' "$*" >> "$SRUN_LOG"
case "$*" in *SLURM_GPUS_ON_NODE*) printf '8\\n8\\n' ;; esac
'''
STUB_SCONTROL = '''#!/bin/bash
case "$*" in
  "show hostnames"*) printf 'gpu-1\\ngpu-2\\n' ;;
  "show node"*) echo 'NodeName=gpu-1 NodeAddr=10.0.0.1' ;;
esac
'''


def efa_counters(device, **bytes_by_counter):
    """One device's part of a node's deltas_bytes, keyed by sysfs path as efa-counters.py records it."""
    return {f'/sys/class/infiniband/{device}/ports/1/hw_counters/{name}': value
            for name, value in bytes_by_counter.items()}


def write_counters_log(path, *nodes):
    """One JSON line per node, as run_sweep saves the output of efa-counters.py delta."""
    Path(path).write_text(''.join(json.dumps(node) + '\n' for node in nodes))


def efa_bytes(sweep_log):
    return subprocess.run([sys.executable, str(LAB / 'efa-bytes.py'), sweep_log], capture_output=True, text=True)


class Smoke(unittest.TestCase):
    def test_scripts_parse(self):
        for script in LAB.glob('*.sh'):
            subprocess.run(['bash', '-n', str(script)], check=True)
        for module in LAB.glob('*.py'):
            compile(module.read_text(), str(module), 'exec')

    def test_job_options_exist_in_workload(self):
        workload = (LAB / 'workload.py').read_text()
        for option in set(re.findall(r'--[a-z][a-z-]+(?==|\b)', (LAB / 'job.sh').read_text())):
            if option.startswith(('--dataset', '--dataloader', '--reinit', '--writer', '--duration', '--checkpoint',
                                  '--replica', '--stack', '--start', '--epochs', '--inject', '--resume', '--end',
                                  '--corrupt', '--assert')):
                self.assertIn(f"'{option}'", workload, option)

    def run_job(self, home, *arguments):
        bin_dir = Path(home, 'bin')
        bin_dir.mkdir(exist_ok=True)
        for name, text in (('srun', STUB_SRUN), ('scontrol', STUB_SCONTROL)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        log = Path(home, 'srun.log')
        log.write_text('')
        env = dict(os.environ, HOME=home, PATH=f'{bin_dir}:{os.environ["PATH"]}', SRUN_LOG=str(log),
                   SLURM_JOB_ID='7', SLURM_JOB_NUM_NODES='2', SLURM_JOB_CPUS_PER_NODE='192(x2)',
                   SLURM_JOB_NODELIST='gpu-[1-2]', AIM344_EFA_DEVICE='rdmap1s0', RESULTS_DIR=f'{home}/results',
                   TORCH_IMAGE='/opt/aim344/aim344.sqsh', NCCL_ENROOT_IMAGE='/opt/aim344/nccl-baseline.sqsh',
                   CHECKPOINT_DIR='/run/aim344-checkpoints')
        result = subprocess.run(['bash', str(LAB / 'job.sh'), *arguments], env=env, capture_output=True, text=True)
        return result, log.read_text()

    def test_each_incident_starts_its_job(self):
        with tempfile.TemporaryDirectory() as home:
            for number, expected in INCIDENT_ARGUMENTS.items():
                # The pages give the number; without one, job.sh starts the next incident.
                arguments = ['incident'] if number == 2 else ['incident', str(number)]
                result, calls = self.run_job(home, *arguments)
                self.assertIn(f'Starting incident {number}.', result.stdout, result.stderr)
                for text in expected:
                    self.assertIn(text, calls, f'incident {number}')
                if number != 1:  # the stub sweep prints no table for summarize.py
                    self.assertEqual(result.returncode, 0, result.stderr)
            result, calls = self.run_job(home, 'rerun', '--dataset-cache', 'worker-thread')
            self.assertEqual(result.returncode, 2)  # the current incident is 6
            Path(home, 'aim344-results', 'current-incident').write_text('3\n')
            result, calls = self.run_job(home, 'rerun', '--dataset-cache', 'worker-thread')
            self.assertIn('--dataset-cache=worker-thread', calls)
            result, calls = self.run_job(home, 'resume')
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_resume_in_incident_6_says_how_to_recover(self):
        with tempfile.TemporaryDirectory() as home:
            results = Path(home, 'aim344-results')
            results.mkdir()
            (results / 'current-incident').write_text('6\n')
            result, _ = self.run_job(home, 'resume')
            self.assertEqual(result.returncode, 2)
            # resume runs only inside the allocation, where the records are collected before leaving it.
            self.assertIn('Collect your records first, then type exit and run: bash lab.sh recover', result.stderr)

    def test_lab_collect_saves_the_kernel_log_that_the_page_greps(self):
        with tempfile.TemporaryDirectory() as home:
            lab = Path(home, 'lab')
            shutil.copytree(LAB, lab, ignore=shutil.ignore_patterns('tests', '__pycache__'))
            (lab / 'lab.env').write_text('export PARTITION=gpu GPUS_PER_NODE=8 AIM344_TARGET_NODE=gpu-1\n')
            bin_dir = Path(home, 'bin')
            bin_dir.mkdir()
            kernel_line = 'kernel: NVRM: Xid (PCI:0000:53:00): 43, pid=4242, name=python3'
            for name, text in (('squeue', '#!/bin/bash\n'), ('srun', f'#!/bin/bash\necho "{kernel_line}"\n')):
                (bin_dir / name).write_text(text)
                (bin_dir / name).chmod(0o755)
            env = dict(os.environ, HOME=home, PATH=f'{bin_dir}:{os.environ["PATH"]}')
            result = subprocess.run(['bash', str(lab / 'lab.sh'), 'collect', 'kernel'], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = result.stdout.splitlines()[-1].removeprefix('Saved: ')
            # Incident 5's page reads the record with: grep -E 'NVRM|Xid' "$record"
            found = subprocess.run(['grep', '-E', 'NVRM|Xid', record], capture_output=True, text=True)
            self.assertEqual(found.stdout.strip(), kernel_line)

    def test_setup_derives_lab_env_from_the_target_node(self):
        # print_lab_env is the part of setup.sh that reads only srun and scontrol output, so it runs against stubs.
        (function,) = re.findall(r'^print_lab_env\(\) \{\n.*?^\}\n', (LAB / 'setup.sh').read_text(), re.M | re.S)
        script = ('set -euo pipefail\npartition=gpu lab=/opt/lab SLURM_BIN=/opt/slurm/bin\n'
                  f'{function}print_lab_env gpu-1 gpu-2\n')
        # Slurm prints a node's GPUs with or without a type, and with the sockets they sit on.
        for gres in ('gpu:8', 'gpu:l4:8(S:0-1)'):
            with tempfile.TemporaryDirectory() as home:
                # The stubs answer for the node they are asked about, and the peer's values differ from the target's.
                node = f'NodeName=gpu-1 CPUAlloc=0 CPUEfctv=190 CPUTot=192 CPULoad=0.10 Gres={gres} NodeAddr=10.0.0.1'
                peer = 'NodeName=gpu-2 CPUAlloc=0 CPUEfctv=96 CPUTot=96 CPULoad=0.10 Gres=gpu:4 NodeAddr=10.0.0.2'
                for name, text in (
                        ('srun', '#!/bin/bash\ncase " $* " in\n'
                                 "  *' --nodelist=gpu-1 '*) echo '2 rdmap83s0 ens5' ;;\n"
                                 "  *) echo '1 rdmap99s0 ens9' ;;\nesac\n"),
                        ('scontrol', '#!/bin/bash\n'
                                     f"if [[ $* == 'show node gpu-1 -o' ]]; then echo '{node}'; else echo '{peer}'; fi\n")):
                    Path(home, name).write_text(text)
                    Path(home, name).chmod(0o755)
                env = dict(os.environ, PATH=f'{home}:{os.environ["PATH"]}')
                result = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                for text in ('export LAB_DIR=/opt/lab\n',
                             'export PARTITION=gpu GPUS_PER_NODE=8 CPUS_PER_RANK=24 MEMORY_PER_NODE=0\n',
                             'AIM344_TARGET_NODE=gpu-1 AIM344_PEER_NODE=gpu-2 AIM344_EFA_DEVICE=rdmap83s0\n',
                             'export AIM344_SLURM_BIN=/opt/slurm/bin\n',
                             'AIM344_EXPECTED_EFA_DEVICES=2 HEALTHCHECK_EXPECTED_EFA_COUNT=2\n',
                             'NCCL_SOCKET_IFNAME==ens5 '):
                    self.assertIn(text, result.stdout, gres)

    def test_notes(self):
        with tempfile.TemporaryDirectory() as home:
            result, _ = self.run_job(home, 'notes')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('# Incident 6', Path(home, 'aim344-results', 'notes.md').read_text())

    def test_efa_bytes_prints_each_device_of_each_node(self):
        nodes = (
            # rdma_read_bytes stands for the byte counters that efa-bytes.py does not print.
            {'host': 'gpu-1', 'deltas_bytes': {
                **efa_counters('rdmap1s0', tx_bytes=400_000_000, rx_bytes=90_000_000_000, retrans_bytes=0,
                               rdma_read_bytes=5),
                **efa_counters('rdmap2s0', tx_bytes=180_000_000_000, rx_bytes=90_000_000_000, retrans_bytes=0)}},
            {'host': 'gpu-2', 'deltas_bytes': {
                **efa_counters('rdmap1s0', tx_bytes=90_000_000_000, rx_bytes=135_600_000_000, retrans_bytes=0),
                **efa_counters('rdmap2s0', tx_bytes=90_000_000_000, rx_bytes=45_200_000_000, retrans_bytes=0)}})
        with tempfile.TemporaryDirectory() as results:
            write_counters_log(f'{results}/job-1.counters.log', *nodes)
            result = efa_bytes(f'{results}/job-1.nccl.log')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            'gpu-1  rdmap1s0     sent     0.4 GB  received    90.0 GB  retrans 0',
            'gpu-1  rdmap2s0     sent   180.0 GB  received    90.0 GB  retrans 0',
            'gpu-2  rdmap1s0     sent    90.0 GB  received   135.6 GB  retrans 0',
            'gpu-2  rdmap2s0     sent    90.0 GB  received    45.2 GB  retrans 0',
        ])

    def test_efa_bytes_prints_a_missing_counter_as_not_available(self):
        nodes = (
            {'host': 'gpu-1', 'deltas_bytes': {
                **efa_counters('rdmap1s0', tx_bytes=10_000_000_000, rx_bytes=20_000_000_000, retrans_bytes=4096),
                **efa_counters('rdmap2s0', tx_bytes=30_000_000_000, retrans_bytes=0)}},
            {'host': 'gpu-2', 'deltas_bytes': {}})
        with tempfile.TemporaryDirectory() as results:
            write_counters_log(f'{results}/job-1.counters.log', *nodes)
            result = efa_bytes(f'{results}/job-1.nccl.log')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            'gpu-1  rdmap1s0     sent    10.0 GB  received    20.0 GB  retrans 4096',
            'gpu-1  rdmap2s0     sent    30.0 GB  received     n/a     retrans 0',
            'gpu-2  no EFA byte counters in this record',
        ])

    def test_efa_bytes_takes_the_sweep_log(self):
        with tempfile.TemporaryDirectory() as results:
            # A torch job's log ends in .log; only a sweep's .nccl.log has a counters log beside it.
            result = efa_bytes(f'{results}/job-1.log')
            self.assertEqual(result.returncode, 2)
            self.assertIn('Usage: python3 efa-bytes.py', result.stderr)
            result = efa_bytes(f'{results}/job-1.nccl.log')
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'Cannot read the counters of this sweep: {results}/job-1.counters.log', result.stderr)

if __name__ == '__main__':
    unittest.main()
