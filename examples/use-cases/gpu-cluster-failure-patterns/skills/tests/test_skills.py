# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Level 1 and 2 tests of the agent skills: no GPU, no network, standard library only.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import datetime as dt
import io
import time
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILLS = Path(__file__).resolve().parent.parent
SKILL_DIRS = sorted(p for p in SKILLS.glob('gpu-*') if p.is_dir())
EXPECTED = {'gpu-job-triage', 'gpu-collective-timeout', 'gpu-nccl-efa-baseline',
            'gpu-xid-recovery', 'gpu-replica-hash-check', 'gpu-stop-cost'}
# Front-matter fields that Claude Code, OpenCode and Kiro all accept.
PORTABLE_FIELDS = {'name', 'description', 'license', 'compatibility', 'metadata'}
EFA = SKILLS / 'gpu-nccl-efa-baseline/scripts/efa_counters.py'
EVIDENCE = SKILLS / 'gpu-xid-recovery/scripts/collect_gpu_evidence.py'
BASELINE = SKILLS / 'gpu-nccl-efa-baseline/scripts/record_baseline.py'
JOB_EVIDENCE = SKILLS / 'gpu-job-triage/scripts/collect_job_evidence.py'
# Lines of the recorded Incident 5 run (gpu-xid-recovery/references/incident5-recorded-log.md, sections 1-3),
# written by the tests themselves: the repository ignores *.log files.
INCIDENT5 = {
    'rank0.log': (
        'host:1:1 [0] NCCL INFO Using network Libfabric\n'
        'checkpoint saved: next_step=200 (step index)\n'
        'Application validation: step=201; rank=0; host=node-A; GPU=GPU-A; PCI=00000000:57:00.0; pid=24208; '
        'timestamp=1793886267.407577\n'
        '/pytorch/aten/src/ATen/native/cuda/TensorCompare.cu:112: _assert_async_cuda_kernel: block: [0,0,0], '
        'thread: [0,0,0] Assertion `batch validation condition failed` failed.\n'
        '[rank0]: torch.AcceleratorError: CUDA error: device-side assert triggered\n'),
    'rank13.log': (
        '[rank13]:[E1105 13:44:57.086954180 ProcessGroupNCCL.cpp:683] [Rank 13] Watchdog caught collective '
        'operation timeout: WorkNCCL(SeqNum=607, OpType=_ALLGATHER_BASE, NumelIn=1, NumelOut=16, '
        'Timeout(ms)=30000) ran for 30016 milliseconds before timing out.\n'),
    'kernel-node-A.log': (
        '2026-11-05T13:44:27.426665+00:00 node-A kernel: NVRM: Xid (PCI:0000:57:00): 43, pid=24208, '
        'name=python3, channel 0x00000002\n'
        '2026-11-05T13:44:27.810188+00:00 node-A kernel: efa 0000:53:00.0 rdmap83s0: Failed to process '
        'command DEREG_MR (opcode 8) comp_status 7 err -22\n'),
}


def write_incident5(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in INCIDENT5.items():
        (directory / name).write_text(text)
    return directory
# The kernel line of the Incident 5 recorded run (references/incident5-recorded-log.md).
XID_LINE = ('2026-11-05T13:44:27.426665+00:00 node-A kernel: NVRM: Xid (PCI:0000:57:00): 43, '
            'pid=24208, name=python3, channel 0x00000002')


def front_matter(path):
    text = path.read_text()
    match = re.match(r'---\n(.*?)\n---\n', text, re.S)
    if not match:
        raise AssertionError(f'{path}: no front matter')
    fields = {}
    for line in match.group(1).splitlines():
        top = re.match(r'([A-Za-z][\w-]*):\s*(.*)$', line)
        if top:
            fields[top.group(1)] = top.group(2).strip().strip('"')
    return fields, text[match.end():]


def load(path, name):
    """Import a script as a module, to test its functions with patched helpers."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_stub(directory, name, body):
    path = directory / name
    path.write_text('#!/bin/bash\nprintf "%s %s\\n" "' + name + '" "$*" >> "$CALLS"\n' + body + '\n')
    path.chmod(0o755)


class StaticTests(unittest.TestCase):
    def test_all_skills_present(self):
        self.assertEqual({p.name for p in SKILL_DIRS}, EXPECTED)

    def test_front_matter_is_portable(self):
        for skill in SKILL_DIRS:
            with self.subTest(skill=skill.name):
                fields, body = front_matter(skill / 'SKILL.md')
                self.assertLessEqual(set(fields), PORTABLE_FIELDS)
                self.assertEqual(fields['name'], skill.name)
                self.assertRegex(fields['name'], r'^[a-z0-9]+(-[a-z0-9]+)*$')
                self.assertLessEqual(len(fields['name']), 64)
                self.assertTrue(0 < len(fields['description']) <= 1024)
                self.assertTrue(body.strip())

    def test_relative_links_stay_inside_the_skill(self):
        for skill in SKILL_DIRS:
            for md in skill.rglob('*.md'):
                for target in re.findall(r'\]\(([^)\s#]+)', md.read_text()):
                    if re.match(r'[a-z]+:', target):
                        continue
                    with self.subTest(file=str(md.relative_to(SKILLS)), link=target):
                        resolved = (md.parent / target).resolve()
                        self.assertTrue(resolved.exists())
                        inside = os.path.commonpath([str(resolved), str(skill.resolve())]) == str(skill.resolve())
                        self.assertTrue(inside, 'a skill is installed alone, so links must stay inside it')

    def test_scripts_compile(self):
        for script in SKILLS.glob('gpu-*/scripts/*.py'):
            with self.subTest(script=script.name):
                # The scripts claim Python 3.8; parse with that grammar whatever Python runs the tests.
                import ast
                ast.parse(script.read_text(), str(script), feature_version=(3, 8))
        subprocess.run(['bash', '-n', str(SKILLS / 'install.sh')], check=True)


class EfaCountersTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = self.tmp / 'infiniband'
        (self.tmp / 'drivers/efa').mkdir(parents=True)
        (self.tmp / 'drivers/mlx5_core').mkdir(parents=True)
        self.counter('rdmap0', 'efa', 'rdma_read_bytes', 100)
        self.counter('rdmap0', 'efa', 'tx_bytes', 10)
        self.counter('rdmap1', 'efa', 'rdma_read_bytes', 200)
        self.counter('mlx5_0', 'mlx5_core', 'rdma_read_bytes', 7)

    def counter(self, device, driver, name, value):
        hw = self.root / device / 'ports/1/hw_counters'
        hw.mkdir(parents=True, exist_ok=True)
        link = self.root / device / 'device'
        if not link.exists():
            link.mkdir()
            (link / 'driver').symlink_to(self.tmp / 'drivers' / driver)
        (hw / name).write_text(f'{value}\n')

    def snapshot(self, name):
        out = subprocess.run([sys.executable, '-I', str(EFA), 'snapshot', '--root', str(self.root)],
                             capture_output=True, text=True)
        (self.tmp / name).write_text(out.stdout)
        return out

    def diff(self):
        return subprocess.run([sys.executable, '-I', str(EFA), 'diff', str(self.tmp / 'b.json'),
                               str(self.tmp / 'a.json')], capture_output=True, text=True)

    def test_counts_only_efa_devices(self):
        out = self.snapshot('b.json')
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(set(json.loads(out.stdout)['counters']), {'rdmap0/port1', 'rdmap1/port1'})

    def test_diff_reports_deltas(self):
        self.snapshot('b.json')
        self.counter('rdmap0', 'efa', 'rdma_read_bytes', 5_000_000_100)
        self.snapshot('a.json')
        out = self.diff()
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertRegex(out.stdout, r'rdmap0/port1\s+rdma_read_bytes\s+5000000000')
        self.assertRegex(out.stdout, r'rdmap1/port1\s+rdma_read_bytes\s+0\b')

    def test_no_counters_is_an_error(self):
        out = subprocess.run([sys.executable, '-I', str(EFA), 'snapshot', '--root', str(self.tmp / 'none')],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 1)
        self.assertIn('no byte counters', out.stderr)

    def test_changed_counter_set_is_refused(self):
        self.snapshot('b.json')
        self.counter('rdmap1', 'efa', 'tx_bytes', 1)
        self.snapshot('a.json')
        out = self.diff()
        self.assertEqual(out.returncode, 1)
        self.assertIn('counter set changed', out.stderr)

    def test_counter_reset_is_refused(self):
        self.snapshot('b.json')
        self.counter('rdmap0', 'efa', 'rdma_read_bytes', 3)
        self.snapshot('a.json')
        out = self.diff()
        self.assertEqual(out.returncode, 1)
        self.assertIn('reset or wrap', out.stderr)


class GpuEvidenceTests(unittest.TestCase):
    GPUS_CSV = ('index, uuid, pci.bus_id, gpu_recovery_action\n'
                '0, GPU-A, 00000000:57:00.0, None\n'
                '1, GPU-B, 00000000:68:00.0, None\n')

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.bin = self.tmp / 'bin'
        self.bin.mkdir()
        self.calls = self.tmp / 'calls.log'
        self.calls.touch()
        (self.tmp / 'gpus.csv').write_text(self.GPUS_CSV)
        (self.tmp / 'kernel.log').write_text(
            '2026-11-05T13:44:20+00:00 node-A kernel: unrelated line\n' + XID_LINE + '\n'
            '2026-11-05T13:50:00+00:00 node-A kernel: NVRM: Xid (PCI:0000:99:00): 79, GPU has fallen off the bus.\n')
        self.stub_nvidia_smi(fail=False)
        write_stub(self.bin, 'journalctl', f'cat "{self.tmp}/kernel.log"')
        write_stub(self.bin, 'dmesg', 'exit 1')
        write_stub(self.bin, 'sudo', '[ "$1" = -n ] && shift; exec "$@"')

    def stub_nvidia_smi(self, fail):
        if fail:
            body = 'echo "Failed to initialize NVML" >&2; exit 9'
        else:
            body = (f'case "$*" in *--query-gpu*) cat "{self.tmp}/gpus.csv" ;; '
                    '*--query-compute-apps*) echo "gpu_uuid, pid, process_name" ;; '
                    '-q) echo "==============NVSMI LOG==============" ;; *) exit 2 ;; esac')
        write_stub(self.bin, 'nvidia-smi', body)

    def run_script(self, *args):
        env = {'PATH': f'{self.bin}:/usr/bin:/bin', 'CALLS': str(self.calls), 'HOME': str(self.tmp)}
        out = subprocess.run([sys.executable, '-I', str(EVIDENCE), '--out', str(self.tmp / 'ev'), *args],
                             capture_output=True, text=True, env=env, cwd=self.tmp)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_maps_xid_to_gpu(self):
        out = self.run_script()
        self.assertIn('Xid 43 -> gpu 0 GPU-A', out)
        self.assertIn('Xid 79 -> NO VISIBLE GPU at this PCI address', out)
        self.assertIn('2 Xid line(s)', out)
        self.assertEqual(len((self.tmp / 'ev/kernel-xid.log').read_text().splitlines()), 2)
        for name in ('gpus.csv', 'compute-apps.csv', 'nvidia-smi-q.txt', 'summary.txt'):
            self.assertTrue((self.tmp / 'ev' / name).exists(), name)

    def test_unreadable_kernel_log_is_undecided(self):
        write_stub(self.bin, 'journalctl', 'exit 1')
        out = self.run_script()
        self.assertIn('UNREADABLE', out)
        self.assertIn('undecided, not clean', out)

    def test_failed_query_is_not_none(self):
        self.stub_nvidia_smi(fail=True)
        out = self.run_script()
        self.assertIn("treat as 'Not yet', not 'None'", out)
        # A failed inventory is no evidence of a missing GPU.
        self.assertIn('Xid 43 -> GPU inventory failed; mapping undecided', out)
        self.assertNotIn('NO VISIBLE GPU', out)

    def test_older_driver_keeps_the_mapping(self):
        write_stub(self.bin, 'nvidia-smi',
                   'case "$*" in *gpu_recovery_action*) echo "Field is not a valid field" >&2; exit 2 ;; '
                   '*--query-gpu*) printf "index, uuid, pci.bus_id\\n0, GPU-A, 00000000:57:00.0\\n" ;; '
                   '*) echo "" ;; esac')
        out = self.run_script()
        self.assertIn('gpu_recovery_action: unavailable', out)
        self.assertIn('Xid 43 -> gpu 0 GPU-A', out)

    def run_main(self, module, out_dir, *args):
        argv = sys.argv
        sys.argv = ['collect', '--out', str(out_dir), *args]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                module.main()
        finally:
            sys.argv = argv
        return (out_dir / 'summary.txt').read_text()

    def fake_journal(self, kernel_out, covers=True, denied=False, calls=None):
        """A run() stand-in: kernel lines for the transport query, one entry (or none) for the
        coverage query, and the GPU inventory."""
        def fake_run(cmd):
            if calls is not None:
                calls.append(cmd)
            if cmd[0] == 'journalctl':
                if denied:
                    return 0, '-- No entries --\n', 'Hint: No journal files were opened due to insufficient permissions.'
                if '--until' in cmd:
                    return 0, ('2026-11-05T13:50:00+00:00 node-A systemd[1]: Started x\n' if covers
                               else '-- No entries --\n'), ''
                return 0, kernel_out, ''
            if '--query-gpu=index,uuid,pci.bus_id,gpu_recovery_action' in cmd:
                return 0, self.GPUS_CSV, ''
            return 0, '', ''
        return fake_run

    def test_reboot_after_since_reads_every_boot(self):
        """Two reboots after the fault: the Xid is two boots back, which -b -1 would miss."""
        module = load(EVIDENCE, 'collect_gpu_evidence_mod')
        calls = []
        module.run = self.fake_journal(XID_LINE + '\n2026-11-05T15:10:00+00:00 node-A kernel: Linux version 6.8\n',
                                       calls=calls)
        module.boot_time = lambda: dt.datetime(2026, 11, 5, 15, 10, tzinfo=dt.timezone.utc)
        summary = self.run_main(module, self.tmp / 'ev-reboot', '--since', '2026-11-05 13:40:00 UTC')
        self.assertIn('kernel log (all boots since 2026-11-05 13:40:00 UTC)', summary)
        self.assertIn('REBOOTED after --since', summary)
        self.assertIn('the journal reaches back past --since', summary)
        self.assertNotIn('INCOMPLETE', summary)
        self.assertIn('Xid 43 -> gpu 0 GPU-A', summary)
        journal_calls = [c for c in calls if c[0] == 'journalctl']
        self.assertIn('_TRANSPORT=kernel', journal_calls[0])
        self.assertFalse(any('-b' in c or '-k' in c for c in journal_calls), journal_calls)

    def test_reboot_without_earlier_journal_is_undecided(self):
        module = load(EVIDENCE, 'collect_gpu_evidence_mod2')
        module.run = self.fake_journal('2026-11-05T14:30:00+00:00 node-A kernel: Linux version 6.8\n', covers=False)
        module.boot_time = lambda: dt.datetime(2026, 11, 5, 14, 30, tzinfo=dt.timezone.utc)
        summary = self.run_main(module, self.tmp / 'ev-reboot2', '--since', '2026-11-05 13:40:00 UTC')
        self.assertIn('kernel log INCOMPLETE: the journal holds no kernel message from before --since', summary)
        self.assertIn('undecided, not clean', summary)

    def test_journal_of_own_user_only_is_unreadable(self):
        """Not in adm/systemd-journal: no entries, exit 0, and only this hint on stderr."""
        module = load(EVIDENCE, 'collect_gpu_evidence_mod4')

        def fake_run(cmd):
            if cmd[0] == 'journalctl':
                return 0, '-- No entries --\n', ('Hint: You are currently not seeing messages from other users '
                                                 'and the system.')
            if any('--query-gpu' in c for c in cmd):
                return 0, self.GPUS_CSV, ''
            return 1, '', 'dmesg: read kernel buffer failed: Operation not permitted'
        module.run = fake_run
        module.boot_time = lambda: None
        for since in ('2026-11-05 13:40:00 UTC', None):
            args = ['--since', since] if since else []
            summary = self.run_main(module, self.tmp / f'ev-own-{bool(since)}', *args)
            self.assertIn('kernel log: UNREADABLE', summary)
            self.assertNotIn('0 Xid line(s)', summary)

    def test_journal_without_permission_is_unreadable(self):
        module = load(EVIDENCE, 'collect_gpu_evidence_mod3')
        module.run = self.fake_journal('', denied=True)
        module.boot_time = lambda: None
        summary = self.run_main(module, self.tmp / 'ev-denied', '--since', '2026-11-05 13:40:00 UTC')
        self.assertIn('kernel log: UNREADABLE', summary)

    def test_only_read_commands_run(self):
        self.run_script('--sudo')
        calls = self.calls.read_text().splitlines()
        self.assertTrue(calls)
        for call in calls:
            command, _, args = call.partition(' ')
            self.assertIn(command, {'journalctl', 'dmesg', 'nvidia-smi', 'sudo'}, call)
            if command == 'sudo':
                self.assertRegex(args, r'^-n (journalctl|dmesg) ', call)
            if command == 'nvidia-smi':
                self.assertNotRegex(args, r'(^|\s)(-r|--gpu-reset)\b', call)



def nccl_tests_output(busbw_at_2g, socket=False):
    """An all_reduce_perf output with every doubling from 8 B to 2 GiB, in the 13-column layout."""
    rows = ['#       size         count      type   redop    root     time   algbw   busbw  #wrong'
            '     time   algbw   busbw  #wrong']
    for power in range(3, 32):
        size = 2 ** power
        busbw = busbw_at_2g * min(1.0, size / 2 ** 27)
        rows.append(f'{size:>12} {size // 4:>13}     float     sum      -1   100.0  {busbw:.2f}  {busbw:.2f}'
                    f'       0   100.0  {busbw:.2f}  {busbw:.2f}       0')
    rows.append(f'# Avg bus bandwidth    : {busbw_at_2g / 2:.2f}')
    return '\n'.join(rows) + '\n'


def nccl_log(network, ranks=16):
    plugin = '' if network == 'Socket' else 'host:1:1 [0] NCCL INFO NET/OFI Initializing aws-ofi-nccl 1.19.0\n'
    return (f'host:1:1 [0] NCCL INFO NCCL version 2.30.4+cuda13.0\n{plugin}'
            f'host:1:1 [0] NCCL INFO Using network {network}\n'
            + ''.join(f'host:1:1 [{r % 8}] NCCL INFO comm 0x1 rank {r} nranks {ranks} - Init COMPLETE\n'
                      for r in range(ranks)))


class RecordBaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def efa_pair(self, name, host, read_bytes):
        before = {'host': host, 'time_unix': 100.0,
                  'counters': {'rdmap0/port1': {'rdma_read_bytes': 0}, 'rdmap1/port1': {'rdma_read_bytes': 0}}}
        after = {'host': host, 'time_unix': 110.0,
                 'counters': {'rdmap0/port1': {'rdma_read_bytes': read_bytes[0]},
                              'rdmap1/port1': {'rdma_read_bytes': read_bytes[1]}}}
        (self.tmp / f'{name}-b.json').write_text(json.dumps(before))
        (self.tmp / f'{name}-a.json').write_text(json.dumps(after))
        return f'{self.tmp}/{name}-b.json:{self.tmp}/{name}-a.json'

    def record(self, name, network, busbw, efa_bytes, command='srun all_reduce_perf -b 8 -e 2G'):
        (self.tmp / f'{name}.log').write_text(nccl_log(network))
        (self.tmp / f'{name}.txt').write_text(nccl_tests_output(busbw))
        out = subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / name),
                              '--nccl-log', str(self.tmp / f'{name}.log'), '--nccl-tests', str(self.tmp / f'{name}.txt'),
                              '--efa', self.efa_pair(name, 'gpu-1', efa_bytes), '--command', command,
                              '--nodes', '2', '--ranks-per-node', '8'], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads((self.tmp / f'{name}.json').read_text())

    def compare(self):
        return subprocess.run([sys.executable, '-I', str(BASELINE), 'compare', str(self.tmp / 'base.json'),
                               str(self.tmp / 'cur.json')], capture_output=True, text=True)

    def test_record_reads_every_source(self):
        data = self.record('base', 'Libfabric', 39.87, (10, 12))
        self.assertEqual(data['nccl']['using_network'], ['Libfabric'])
        self.assertEqual(data['nccl']['plugin'], 'aws-ofi-nccl 1.19.0')
        self.assertEqual(data['nccl']['init_complete_lines'], 16)
        self.assertEqual(len(data['nccl_tests']['rows']), 29)
        self.assertTrue(data['nccl_tests']['all_correct'])
        self.assertIn('2 of 2', (self.tmp / 'base.md').read_text())

    def test_same_run_compares_clean(self):
        self.record('base', 'Libfabric', 39.87, (10, 12))
        self.record('cur', 'Libfabric', 39.5, (11, 12))
        out = self.compare()
        self.assertEqual(out.returncode, 0, out.stdout)
        self.assertNotIn('CHANGED', out.stdout)

    def test_socket_fallback_is_flagged(self):
        """Incident 1: the plugin is not loaded, NCCL falls back on sockets, EFA moves nothing."""
        self.record('base', 'Libfabric', 39.87, (10, 12))
        self.record('cur', 'Socket', 4.1, (0, 0))
        out = self.compare()
        self.assertEqual(out.returncode, 1)
        for expected in ('CHANGED         Using network', 'Socket transport', 'CHANGED         plugin',
                         'CHANGED         busbw', 'CHANGED         EFA devices moving bytes'):
            self.assertIn(expected, out.stdout)

    def test_task_prefixes_are_parsed(self):
        """srun -l prefixes every line with the task number, as in micro-benchmarks/nccl-tests."""
        prefixed = ''.join(f'0: {line}\n' for line in nccl_tests_output(39.87).splitlines())
        (self.tmp / 'p.txt').write_text(prefixed)
        (self.tmp / 'hc.log').write_text('0: [WARN] 0-nvidia-smi: Found 3 Xid message(s)\n'
                                         '1: [FAIL] 2-efa-enumeration: expected 2 EFA devices\n'
                                         '0: [PASS] 3-topology\n')
        out = subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'p'),
                              '--nccl-tests', str(self.tmp / 'p.txt'), '--healthcheck', str(self.tmp / 'hc.log')],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads((self.tmp / 'p.json').read_text())
        self.assertEqual(len(data['nccl_tests']['rows']), 29)
        self.assertEqual((data['healthcheck']['fail'], data['healthcheck']['warn']), (1, 1))

    def test_healthcheck_without_verdicts_is_refused(self):
        (self.tmp / 't.txt').write_text(nccl_tests_output(39.87))
        (self.tmp / 'hc.log').write_text('suite started\nsuite finished\n')
        out = subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'x'),
                              '--nccl-tests', str(self.tmp / 't.txt'), '--healthcheck', str(self.tmp / 'hc.log')],
                             capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn('no [PASS]', out.stderr)

    def test_unchecked_and_missing_parts_are_reported(self):
        self.record('base', 'Libfabric', 39.87, (10, 12))
        # The current run: correctness off (-c 0 prints N/A), and no health check given.
        (self.tmp / 'cur.log').write_text(nccl_log('Libfabric'))
        (self.tmp / 'cur.txt').write_text(nccl_tests_output(39.5).replace('       0   ', '     N/A   '))
        (self.tmp / 'hc.log').write_text('[PASS] 3-topology\n')
        subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'base'),
                        '--nccl-log', str(self.tmp / 'base.log'), '--nccl-tests', str(self.tmp / 'base.txt'),
                        '--healthcheck', str(self.tmp / 'hc.log'), '--command', 'srun all_reduce_perf -b 8 -e 2G',
                        '--nodes', '2', '--ranks-per-node', '8'], check=True, capture_output=True)
        subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'cur'),
                        '--nccl-log', str(self.tmp / 'cur.log'), '--nccl-tests', str(self.tmp / 'cur.txt'),
                        '--command', 'srun all_reduce_perf -b 8 -e 2G', '--nodes', '2', '--ranks-per-node', '8'],
                       check=True, capture_output=True)
        self.assertIn('not checked (nccl-tests run with -c 0)', (self.tmp / 'cur.md').read_text())
        out = self.compare().stdout
        self.assertIn('MISSING         wrong elements', out)
        self.assertIn('MISSING         health check', out)
        self.assertNotIn('CHANGED         wrong elements', out)

    def test_missing_nccl_tests_output_is_reported(self):
        self.record('base', 'Libfabric', 39.87, (10, 12))
        (self.tmp / 'cur.log').write_text(nccl_log('Libfabric'))
        subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'cur'),
                        '--nccl-log', str(self.tmp / 'cur.log'), '--command', 'srun all_reduce_perf -b 8 -e 2G',
                        '--nodes', '2', '--ranks-per-node', '8'], check=True, capture_output=True)
        self.assertIn('MISSING         nccl-tests', self.compare().stdout)

    def test_output_name_with_dots_is_kept(self):
        (self.tmp / 't.txt').write_text(nccl_tests_output(39.87))
        subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'baseline-p5.48xlarge'),
                        '--nccl-tests', str(self.tmp / 't.txt')], check=True, capture_output=True)
        self.assertTrue((self.tmp / 'baseline-p5.48xlarge.json').is_file())
        self.assertTrue((self.tmp / 'baseline-p5.48xlarge.md').is_file())

    def test_bad_efa_snapshots_are_refused(self):
        (self.tmp / 't.txt').write_text(nccl_tests_output(39.87))
        empty = {'host': 'gpu-1', 'time_unix': 1.0, 'counters': {}}
        (self.tmp / 'e1.json').write_text(json.dumps(empty))
        (self.tmp / 'e2.json').write_text(json.dumps({**empty, 'time_unix': 2.0}))
        reset = self.efa_pair('r', 'gpu-1', (10, 12))
        after = json.loads((self.tmp / 'r-a.json').read_text())
        after['counters']['rdmap0/port1']['rdma_read_bytes'] = -5
        (self.tmp / 'r-a.json').write_text(json.dumps(after))
        for pair, message in ((f'{self.tmp}/e1.json:{self.tmp}/e2.json', 'no EFA byte counters'),
                              (reset, 'counter reset')):
            out = subprocess.run([sys.executable, '-I', str(BASELINE), 'record', '--out', str(self.tmp / 'x'),
                                  '--nccl-tests', str(self.tmp / 't.txt'), '--efa', pair],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0, pair)
            self.assertIn(message, out.stderr)
        out = subprocess.run([sys.executable, '-I', str(EFA), 'diff', str(self.tmp / 'e1.json'),
                              str(self.tmp / 'e2.json')], capture_output=True, text=True)
        self.assertEqual(out.returncode, 1)

    def test_different_shape_is_not_comparable(self):
        self.record('base', 'Libfabric', 39.87, (10, 12))
        self.record('cur', 'Libfabric', 39.87, (10, 12), command='srun all_reduce_perf -b 8 -e 128M')
        self.assertIn('NOT COMPARABLE  shape', self.compare().stdout)


class JobEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def collect(self, *args, env=None):
        out = subprocess.run([sys.executable, '-I', str(JOB_EVIDENCE), '--out', str(self.tmp / 'ev'), *args],
                             capture_output=True, text=True, env=env, cwd=self.tmp)
        self.assertEqual(out.returncode, 0, out.stderr)
        return (self.tmp / 'ev/summary.md').read_text(), json.loads((self.tmp / 'ev/findings.json').read_text())

    def test_incident5_earliest_error_is_the_assert(self):
        """The recorded Incident 5 lines: rank 0's assert, then Xid 43 on its GPU, then rank 13's timeout."""
        logs = write_incident5(self.tmp / 'incident5')
        summary, data = self.collect('--logs', str(logs / 'rank*.log'),
                                     '--kernel-log', str(logs / 'kernel-node-A.log'), '--year', '2026')
        timed = sorted((f for f in data['findings'] if f['time']), key=lambda f: f['time'])
        self.assertEqual([f['category'] for f in timed[:3]], ['cuda_error', 'cuda_error', 'xid'])
        self.assertTrue(timed[0]['time_approx'])
        self.assertEqual(timed[-1]['category'], 'nccl_timeout')
        self.assertEqual(timed[-1]['rank'], 13)
        self.assertIn('Ranks that printed a timeout: [13]', summary)
        self.assertIn("'Libfabric': 1", summary)
        self.assertTrue((self.tmp / 'ev/logs/rank0.log').is_file())

    def timeout_line(self, rank, second):
        return (f'[rank{rank}]:[E1105 13:44:{second:02d}.000000 ProcessGroupNCCL.cpp:683] [Rank {rank}] Watchdog '
                f'caught collective operation timeout: WorkNCCL(SeqNum=7, OpType=ALLREDUCE, NumelIn=1, '
                f'NumelOut=1, Timeout(ms)=30000) ran for 30016 milliseconds before timing out.\n')

    def test_every_rank_of_256_timing_out_leaves_none_silent(self):
        logs = self.tmp / 'ranks'
        logs.mkdir()
        for rank in range(256):
            (logs / f'rank{rank}.log').write_text(f'world_size=256 rank={rank}\n' + self.timeout_line(rank, 50) * 3)
        summary, data = self.collect('--logs', str(logs / '*.log'), '--year', '2026')
        self.assertEqual(data['counts']['nccl_timeout'], 768)
        self.assertEqual(data['ranks']['timeout'], list(range(256)))
        self.assertIn('Every rank of world size 256 printed a timeout', summary)
        self.assertNotIn('Ranks that printed none', summary)

    def test_earliest_error_survives_in_the_last_file(self):
        logs = self.tmp / 'ranks'
        logs.mkdir()
        for rank in range(256):
            second = 20 if rank == 255 else 45
            (logs / f'rank{rank:03d}.log').write_text(
                f'[rank{rank}]:[W1105 13:44:{second:02d}.000000 init.cpp:1] NCCL WARN NET/OFI something failed\n')
        summary, data = self.collect('--logs', str(logs / '*.log'), '--year', '2026')
        first_row = next(l for l in summary.splitlines() if l.startswith('| 2026'))
        # rank255.log is read last, after 255 other matches: a cap on lines read would drop it.
        self.assertIn('rank255.log', first_row)
        self.assertEqual(data['findings'][0]['rank'], 255)
        self.assertEqual(data['counts']['nccl_error'], 256)
        self.assertLessEqual(len([f for f in data['findings'] if f['category'] == 'nccl_error']), 200)

    def test_logs_with_the_same_name_are_all_kept(self):
        for host in ('gpu-1', 'gpu-2'):
            (self.tmp / 'run' / host).mkdir(parents=True)
            (self.tmp / 'run' / host / 'stdout.log').write_text(f'RuntimeError: on {host}\n')
        summary, _ = self.collect('--logs', str(self.tmp / 'run/*/stdout.log'))
        for host in ('gpu-1', 'gpu-2'):
            self.assertTrue((self.tmp / f'ev/logs/{host}/stdout.log').is_file())
            self.assertIn(f'{host}/stdout.log', summary)

    def test_node_mode_reports_a_reboot_after_the_job_started(self):
        module = load(JOB_EVIDENCE, 'collect_job_evidence_mod')
        module.boot_time = lambda: dt.datetime(2026, 11, 5, 14, 30, tzinfo=dt.timezone.utc)
        for covers, expected in ((True, 'reaches back past the job start'),
                                 (False, 'Kernel log incomplete')):
            calls = []

            def fake_run(cmd, timeout=120, stdin=None, covers=covers):
                calls.append(cmd)
                if cmd[0] == 'journalctl' and '--until' in cmd:
                    return 0, ('2026-11-05T13:50:00+00:00 h systemd[1]: x\n' if covers else '-- No entries --\n'), ''
                if cmd[0] == 'journalctl':
                    return 0, XID_LINE + '\n', ''
                return 0, '', ''
            module.run = fake_run
            state = module.node_state('2026-11-05 13:40:00 UTC', use_sudo=False)
            self.assertTrue(state['rebooted_after_since'])
            self.assertEqual(state['kernel']['complete'], covers)
            lines = '\n'.join(module.node_summary('gpu-1', state))
            self.assertIn('Rebooted after the job started', lines)
            self.assertIn('all boots since 2026-11-05 13:40:00 UTC', lines)
            self.assertIn('1 Xid', lines)
            self.assertIn(expected, lines)
            self.assertFalse(any('-b' in c or '-k' in c for c in calls if c[0] == 'journalctl'), calls)

    def test_errors_sharing_a_time_keep_file_order(self):
        """A traceback's untimed lines share the time of the line above them; keep them in order."""
        for extra in (5, 205):
            log = self.tmp / f'burst{extra}.log'
            log.write_text('[E1105 13:44:57.000000 x.cpp:1] NCCL WARN first failure\n'
                           + ''.join(f'RuntimeError: follow-up {i}\n' for i in range(extra)))
            summary, data = self.collect('--logs', str(log), '--year', '2026')
            first_row = next(l for l in summary.splitlines() if l.startswith('| 2026') or l.startswith('| ~2026'))
            self.assertIn(f'burst{extra}.log:1 ', first_row)
            self.assertEqual([f['line'] for f in data['findings']][:3], [1, 2, 3])

    def test_since_without_zone_is_local_time(self):
        module = load(JOB_EVIDENCE, 'collect_job_evidence_tz')
        old = os.environ.get('TZ')
        os.environ['TZ'] = 'Asia/Tokyo'  # UTC+9
        time.tzset()
        try:
            self.assertEqual(module.journal_since('2026-11-05 22:40:00'), '2026-11-05 13:40:00 UTC')
            self.assertEqual(module.journal_since('2026-11-05T13:40:00-08:00'), '2026-11-05 21:40:00 UTC')
            self.assertEqual(module.journal_since('2026-11-05T13:40:00Z'), '2026-11-05 13:40:00 UTC')
            boot = dt.datetime(2026, 11, 5, 14, 30, tzinfo=dt.timezone.utc)
            # 22:40 in Tokyo is 13:40 UTC, before the 14:30 UTC boot: a reboot after the job started.
            self.assertEqual(module.reboot_check(boot, '2026-11-05 22:40:00'), (True, None))
        finally:
            if old is None:
                os.environ.pop('TZ')
            else:
                os.environ['TZ'] = old
            time.tzset()

    def test_reboot_check_that_cannot_run_is_undecided(self):
        module = load(JOB_EVIDENCE, 'collect_job_evidence_undecided')
        boot = dt.datetime(2026, 11, 5, 14, 30, tzinfo=dt.timezone.utc)
        for since, unknown_boot in ((None, False), ('Unknown', False), ('2026-11-05 13:40:00 UTC', True)):
            rebooted, note = module.reboot_check(None if unknown_boot else boot, since)
            self.assertFalse(rebooted)
            self.assertRegex(note, r'undecided')
        module.boot_time = lambda: None
        module.run = lambda cmd, timeout=120, stdin=None: (0, '', '')
        lines = '\n'.join(module.node_summary('gpu-1', module.node_state('2026-11-05 13:40:00 UTC', False)))
        self.assertIn('Reboot check undecided: boot time unknown', lines)

    def test_job_start_from_scontrol_without_accounting(self):
        """AWS PCS runs without Slurm accounting: sacct fails, and scontrol gives the start time."""
        bin_dir = self.tmp / 'bin'
        bin_dir.mkdir()
        calls = self.tmp / 'calls.log'
        calls.touch()
        write_stub(bin_dir, 'sacct', 'echo "sacct: error: Slurm accounting storage is disabled" >&2; exit 1')
        write_stub(bin_dir, 'scontrol', 'case "$*" in "show job"*) echo "JobId=9 JobState=RUNNING ExitCode=0:0 '
                                        'StartTime=2026-11-30T20:52:00 EndTime=Unknown NodeList=gpu-[1-2]" ;; '
                                        '"show hostnames"*) printf "gpu-1\\n" ;; *) exit 1 ;; esac')
        write_stub(bin_dir, 'ssh', 'echo "$@" >> "$CALLS.ssh"; exit 255')
        env = {'PATH': f'{bin_dir}:{Path(sys.executable).parent}:/usr/bin:/bin', 'CALLS': str(calls),
               'HOME': str(self.tmp)}
        summary, data = self.collect('--job', '9', '--nodes-via', 'ssh', env=env)
        self.assertIn('Job 9: state RUNNING, exit 0:0, start 2026-11-30T20:52:00', summary)
        self.assertEqual(data['job']['start'], '2026-11-30T20:52:00')
        self.assertIn('--since', (self.tmp / 'calls.log.ssh').read_text())

    def test_group_world_size_does_not_hide_a_silent_rank(self):
        logs = self.tmp / 'ranks'
        logs.mkdir()
        (logs / 'agent.log').write_text('INFO torchrun Result: restart_count=0 group_rank=0 group_world_size=2 '
                                        'LOCAL_WORLD_SIZE=8\n')
        for rank in range(16):
            text = f'world_size=16 rank={rank}\n'
            if rank != 7:
                text += self.timeout_line(rank, 50)
            (logs / f'rank{rank}.log').write_text(text)
        summary, data = self.collect('--logs', str(logs / '*.log'), '--year', '2026')
        self.assertEqual(data['info']['world_size'], {'16': 16})
        self.assertIn('Ranks that printed none: [7]', summary)
        self.assertNotIn('Every rank', summary)

    def test_ranks_without_a_log_are_not_called_silent(self):
        logs = self.tmp / 'two'
        logs.mkdir()
        (logs / 'rank0.log').write_text('world_size=16\n' + self.timeout_line(0, 50))
        (logs / 'rank1.log').write_text(self.timeout_line(1, 50))
        summary, _ = self.collect('--logs', str(logs / '*.log'), '--year', '2026')
        self.assertIn('No log was read for ranks 2-15', summary)
        self.assertNotIn('Ranks that printed none', summary)

    def test_unreadable_files_and_directories_do_not_crash(self):
        run_dir = self.tmp / 'run'
        (run_dir / 'subdir').mkdir(parents=True)
        (run_dir / 'ok.log').write_text('RuntimeError: boom\n')
        locked = run_dir / 'locked.log'
        locked.write_text('RuntimeError: hidden\n')
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o644)
        summary, data = self.collect('--logs', str(run_dir / '*'))
        self.assertIn('subdir is not a regular file; skipped', summary)
        if os.geteuid() != 0:  # root reads it anyway
            self.assertTrue(any(f['category'] == 'unreadable' for f in data['findings']))
        self.assertTrue(any(f['text'] == 'RuntimeError: boom' for f in data['findings']))

    def test_syslog_style_kernel_logs_get_a_time(self):
        kern = self.tmp / 'node-a.kern'
        kern.write_text('Nov 05 13:44:27 node-A kernel: NVRM: Xid (PCI:0000:57:00): 43, pid=24208\n'
                        '[Thu Nov  5 13:44:30 2026] NVRM: Xid (PCI:0000:57:00): 43, pid=24209\n')
        out = subprocess.run([sys.executable, '-I', str(JOB_EVIDENCE), '--out', str(self.tmp / 'ev'),
                              '--kernel-log', str(kern), '--year', '2026'],
                             capture_output=True, text=True, env={**os.environ, 'TZ': 'UTC'})
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads((self.tmp / 'ev/findings.json').read_text())
        self.assertEqual([f['time'] for f in data['findings']],
                         ['2026-11-05T13:44:27+00:00', '2026-11-05T13:44:30+00:00'])

    def test_node_summary_shows_errors_before_boot_noise(self):
        module = load(JOB_EVIDENCE, 'collect_job_evidence_noise')
        noise = [f'2026-11-05T13:0{i}:00+00:00 h kernel: nvme nvme{i}: 8/0/0 default/read/poll queues' for i in range(5)]
        oom = '2026-11-05T13:44:00+00:00 h kernel: Out of memory: Killed process 4242 (pt_data_worker)'
        state = {'kernel': {'source': 'journalctl', 'lines': noise + [oom], 'scope': 'x', 'complete': True},
                 'gpus': [], 'compute_apps': [], 'efa_bytes': {}, 'full_filesystems': []}
        self.assertIn('Killed process 4242', '\n'.join(module.node_summary('gpu-1', state)))

    def test_node_mode_distrusts_a_journal_that_warns(self):
        """If journalctl says it cannot see the system's messages, what it printed is not the kernel log."""
        module = load(JOB_EVIDENCE, 'collect_job_evidence_warn')
        module.boot_time = lambda: None
        hint = 'Hint: You are currently not seeing messages from other users and the system.'
        module.run = lambda cmd, timeout=120, stdin=None: (
            (0, XID_LINE + '\n', hint) if 'journalctl' in cmd else (1, '', 'not permitted'))
        for since in ('2026-11-05 13:40:00 UTC', None):
            state = module.node_state(since, use_sudo=False)
            self.assertIsNone(state['kernel']['source'], since)
            self.assertFalse(state['kernel']['complete'])
            self.assertIn('Kernel log incomplete: kernel log unreadable', '\n'.join(module.node_summary('h', state)))

    def test_node_mode_details(self):
        """sudo -n, the retry without gpu_recovery_action, and a failed compute-process query."""
        module = load(JOB_EVIDENCE, 'collect_job_evidence_node')
        module.boot_time = lambda: None
        calls = []

        def fake_run(cmd, timeout=120, stdin=None):
            calls.append(cmd)
            if 'gpu_recovery_action' in ' '.join(cmd):
                return 2, '', 'Field "gpu_recovery_action" is not a valid field to query.'
            if '--query-gpu=index,uuid,pci.bus_id' in cmd:
                return 0, '0, GPU-A, 00000000:57:00.0\n', ''
            if any('--query-compute-apps' in c for c in cmd):
                return 9, '', 'Unknown Error'
            if 'journalctl' in cmd:
                return 0, XID_LINE + '\n', ''
            return 0, '', ''
        module.run = fake_run
        state = module.node_state('2026-11-05 13:40:00 UTC', use_sudo=True)
        reads = [c for c in calls if 'journalctl' in c or 'dmesg' in c]
        self.assertTrue(reads and all(c[:2] == ['sudo', '-n'] for c in reads), reads)
        self.assertEqual(state['gpus'], [['0', 'GPU-A', '00000000:57:00.0']])
        lines = '\n'.join(module.node_summary('gpu-1', state))
        self.assertIn("recovery actions: {'unavailable': 1}", lines)
        self.assertIn('Compute-process query FAILED', lines)

    def test_replica_disagreement_and_hang_pattern(self):
        """Lines the lab printed on the GPU pair: Incident 4's replica check, Incident 3's silent kill."""
        inc4 = self.tmp / 'inc4.log'
        inc4.write_text('AIM344 replica check: step=37; rank 13 (ip-10-1-20-119, LOCAL_RANK 5, CUDA device 5, UUID '
                        'GPU-9818e769, PCI 00000000:B6:00.0) checksum 125941227184150 differs from the other 15 ranks '
                        '(125941222989846).\n'
                        'AIM344 replica check: step=39; 15/16 checksums agree over the last 20 steps; rank 13 '
                        'differed on 1 of 20 steps.\n'
                        'AIM344 replica check: step=59; 16/16 checksums agree over the last 20 steps.\n')
        _, data = self.collect('--logs', str(inc4))
        # Both disagreement lines count; the 16/16 line does not. Untimed lines keep their first match.
        self.assertEqual(data['counts'].get('numeric'), 2)
        numeric = [f for f in data['findings'] if f['category'] == 'numeric']
        self.assertEqual((numeric[0]['line'], numeric[0]['rank']), (1, 13))
        self.assertEqual(data['ranks']['seen'], [13])
        inc3 = self.tmp / 'inc3.log'
        inc3.write_text('[2026-11-30T21:27:04.430+00:00] error: *** STEP 11.43 ON gpu-1 CANCELLED AT '
                        '2026-11-30T21:27:04 DUE to SIGNAL Killed ***\nsrun: error: gpu-1: task 0: Killed\n')
        summary, _ = self.collect('--logs', str(inc3))
        self.assertIn('progress stops and nothing prints', summary)

    def test_repeated_lines_collapse_in_the_table(self):
        log = self.tmp / 'retry.log'
        log.write_text('[E1130 21:22:59.941577 ckpt.py:1] start\n'
                       + 'checkpoint write retry: [Errno 28] No space left on device\n' * 7
                       + 'RuntimeError: checkpoint failed\n')
        summary, _ = self.collect('--logs', str(log), '--year', '2026')
        rows = [l for l in summary.splitlines() if l.startswith('| ~2026')]
        self.assertEqual(len(rows), 2, rows)
        self.assertIn('(and 6 more)', rows[0])
        self.assertNotIn('progress stops', summary)

    def test_hang_hint_only_for_a_job_that_ended_badly(self):
        clean = self.tmp / 'clean.log'
        clean.write_text('AIM344 replica check: step=19; 16/16 checksums agree over the last 20 steps.\n')
        summary, _ = self.collect('--logs', str(clean))
        self.assertNotIn('## Pattern', summary)
        summary, _ = self.collect('--logs', str(self.tmp / 'missing.log'))
        self.assertNotIn('## Pattern', summary)

    def test_timed_repeats_collapse_and_are_all_counted(self):
        log = self.tmp / 'retry.log'
        lines = [f'2026-11-30T21:22:{s:02d}Z ckpt: [Errno 28] No space left on device' for s in range(20)]
        lines.insert(10, '2026-11-30T21:22:09.5Z worker: RuntimeError: other failure')
        lines += [f'2026-11-30T21:23:{s:02d}Z rank: RuntimeError: late {s}' for s in range(20)]
        lines += ['2026-11-30T21:24:00Z ckpt: [Errno 28] No space left on device'] * 3
        log.write_text('\n'.join(lines) + '\n')
        summary, _ = self.collect('--logs', str(log))
        rows = [l for l in summary.splitlines() if l.startswith('| 2026')]
        self.assertIn('(and 22 more)', rows[0])  # 20 + 3 identical lines, whatever their time
        self.assertEqual(sum('No space left' in r for r in rows), 1)

    def test_replica_patterns_do_not_match_ordinary_lines(self):
        log = self.tmp / 'ordinary.log'
        log.write_text('dtype differs from the other input\nrsync: checksum file differs\n'
                       'the run differed on 3 of 8 nodes\n')
        _, data = self.collect('--logs', str(log))
        self.assertNotIn('numeric', data['counts'])
        log.write_text('RESULT: MISMATCH; compare outliers with a third replica before deciding which is wrong\n')
        _, data = self.collect('--logs', str(log))
        self.assertEqual(data['counts'].get('numeric'), 1)

    def test_scontrol_times_of_a_running_or_pending_job(self):
        bin_dir = self.tmp / 'bin'
        bin_dir.mkdir()
        write_stub(bin_dir, 'sacct', 'exit 1')
        env = {'PATH': f'{bin_dir}:{Path(sys.executable).parent}:/usr/bin:/bin', 'CALLS': str(self.tmp / 'c'),
               'HOME': str(self.tmp)}
        for state, start, end in (('RUNNING', '2026-11-30T20:52:00', None), ('PENDING', None, None),
                                  ('FAILED', '2026-11-30T20:52:00', '2026-11-30T21:00:00')):
            write_stub(bin_dir, 'scontrol', f'case "$*" in "show job"*) echo "JobId=9 JobState={state} ExitCode=0:0 '
                                            'StartTime=2026-11-30T20:52:00 EndTime=2026-11-30T21:00:00" ;; *) exit 1 ;; esac')
            _, data = self.collect('--job', '9', env=env)
            self.assertEqual((data['job'].get('start'), data['job'].get('end')), (start, end), state)

    def test_benign_lines_are_not_errors(self):
        log = self.tmp / 'ok.log'
        log.write_text('AIM344 replica check: step=19; 16/16 checksums agree; 0 mismatches.\n'
                       'loading defaults from config, no error\n')
        _, data = self.collect('--logs', str(log))
        self.assertEqual(data['findings'], [])

    def test_slurm_job_with_nodes_over_ssh(self):
        bin_dir = self.tmp / 'bin'
        bin_dir.mkdir()
        calls = self.tmp / 'calls.log'
        calls.touch()
        rank_log = self.tmp / 'slurm-4812.out'
        logs = write_incident5(self.tmp / 'incident5')
        rank_log.write_text((logs / 'rank0.log').read_text()
                            + 'host:1:1 [0] NCCL INFO world_size=16\n')
        write_stub(bin_dir, 'sacct', 'echo "JobID|JobName|State|ExitCode|Start|End|Elapsed|NodeList"; '
                                     'echo "4812|train|FAILED|1:0|2026-11-05T13:40:00|2026-11-05T13:45:00|00:05:00|gpu-[1-2]"')
        write_stub(bin_dir, 'scontrol', 'case "$*" in "show job"*) echo "JobId=4812 NodeList=gpu-[1-2] '
                                        f'StdOut={rank_log} StdErr={rank_log}" ;; '
                                        '"show hostnames"*) printf "gpu-1\\ngpu-2\\n" ;; *) exit 1 ;; esac')
        # ssh runs the remote command locally, so node mode runs against the stubs below.
        write_stub(bin_dir, 'ssh', 'exec bash -c "${@: -1}"')
        write_stub(bin_dir, 'journalctl', f'cat "{logs}/kernel-node-A.log"')
        write_stub(bin_dir, 'nvidia-smi', 'case "$*" in *--query-gpu*) echo "0, GPU-A, 00000000:57:00.0, None" ;; '
                                          '*--query-compute-apps*) ;; *) exit 2 ;; esac')
        write_stub(bin_dir, 'df', 'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"; '
                                  'echo "tmpfs 32768 32768 0 100% /run/aim344-checkpoints"')
        python_dir = str(Path(sys.executable).parent)
        env = {'PATH': f'{bin_dir}:{python_dir}:/usr/bin:/bin', 'CALLS': str(calls), 'HOME': str(self.tmp)}
        summary, data = self.collect('--job', '4812', '--nodes-via', 'ssh', env=env)
        self.assertIn('Job 4812: state FAILED', summary)
        self.assertIn('### gpu-1', summary)
        self.assertIn('1 Xid', summary)
        self.assertIn("recovery actions: {'None': 1}", summary)
        self.assertIn('/run/aim344-checkpoints is 100% full', summary)
        self.assertEqual(data['info']['world_size'], {'16': 1})
        # The job start reached node mode: the nodes read every boot since then, not -k.
        journal = [c for c in calls.read_text().splitlines() if c.startswith('journalctl ')]
        self.assertTrue(journal and all('_TRANSPORT=kernel' in c and '--since' in c
                                        for c in journal if '-n 1' not in c), journal)
        self.assertTrue((self.tmp / 'ev/nodes/gpu-2.json').is_file())
        for call in calls.read_text().splitlines():
            command = call.split(' ', 1)[0]
            self.assertIn(command, {'sacct', 'scontrol', 'ssh', 'journalctl', 'dmesg', 'nvidia-smi', 'df'}, call)
            if command == 'scontrol':
                self.assertRegex(call, r'^scontrol show ', call)
            if command == 'ssh':
                self.assertIn('--node-mode', call)
                self.assertIn('--since', call)
            if command == 'nvidia-smi':
                self.assertNotRegex(call, r'(-r|--gpu-reset)\b', call)


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.env = {**os.environ, 'HOME': str(self.tmp / 'home')}
        self.env.pop('XDG_CONFIG_HOME', None)

    def install(self, *args):
        return subprocess.run(['bash', str(SKILLS / 'install.sh'), *args], capture_output=True,
                              text=True, env=self.env, check=True).stdout

    def test_global_install_for_every_agent(self):
        self.install()
        for base in ('.claude/skills', '.config/opencode/skills', '.kiro/skills'):
            installed = {p.name for p in (self.tmp / 'home' / base).iterdir()}
            self.assertEqual(installed, EXPECTED, base)
            self.assertTrue((self.tmp / 'home' / base / 'gpu-job-triage/SKILL.md').is_file())

    def test_existing_skill_is_kept_without_force(self):
        self.install('--agent', 'kiro')
        marker = self.tmp / 'home/.kiro/skills/gpu-job-triage/SKILL.md'
        marker.write_text('local edit')
        self.assertIn('skip', self.install('--agent', 'kiro'))
        self.assertEqual(marker.read_text(), 'local edit')
        self.install('--agent', 'kiro', '--force')
        self.assertNotEqual(marker.read_text(), 'local edit')

    def test_option_without_value_is_an_error(self):
        for args in (['--dest'], ['--dest', '--link'], ['--agent', '--force']):
            out = subprocess.run(['bash', str(SKILLS / 'install.sh'), *args], capture_output=True, text=True,
                                 env=self.env)
            self.assertEqual(out.returncode, 2, args)
            self.assertIn(f'{args[0]} needs a value', out.stderr)

    def test_this_folder_is_never_a_destination(self):
        for args in (['--dest', str(SKILLS), '--uninstall'], ['--dest', str(SKILLS), '--force'],
                     ['--dest', str(SKILLS / 'gpu-stop-cost'), '--force'], ['--dest', str(SKILLS / 'new/inside')]):
            out = subprocess.run(['bash', str(SKILLS / 'install.sh'), *args], capture_output=True, text=True,
                                 env=self.env)
            self.assertEqual(out.returncode, 2, args)
            self.assertIn('refusing', out.stderr)
        self.assertEqual({p.name for p in SKILL_DIRS if (p / 'SKILL.md').is_file()}, EXPECTED)

    def test_dest_installs_for_any_agent(self):
        dest = self.tmp / 'some-agent/skills'
        self.install('--dest', str(dest))
        self.assertEqual({p.name for p in dest.iterdir()}, EXPECTED)
        self.assertFalse((self.tmp / 'home/.claude').exists())
        self.install('--dest', str(dest), '--uninstall')
        self.assertEqual(list(dest.iterdir()), [])

    def test_uninstall_keeps_a_skill_it_did_not_install(self):
        self.install('--agent', 'claude')
        mine = self.tmp / 'home/.claude/skills/gpu-stop-cost/SKILL.md'
        mine.write_text('my own skill')
        out = self.install('--agent', 'claude', '--uninstall')
        self.assertIn('skip', out)
        self.assertEqual(mine.read_text(), 'my own skill')
        self.install('--agent', 'claude', '--uninstall', '--force')
        self.assertFalse(mine.exists())

    def test_uninstall_removes_only_these_skills(self):
        self.install()
        other = self.tmp / 'home/.claude/skills/someone-elses-skill'
        other.mkdir()
        out = self.install('--uninstall')
        self.assertEqual(out.count('removed'), 3 * len(EXPECTED))
        for base in ('.claude/skills', '.config/opencode/skills', '.kiro/skills'):
            remaining = {p.name for p in (self.tmp / 'home' / base).iterdir()}
            self.assertFalse(remaining & EXPECTED, base)
        self.assertTrue(other.is_dir())

    def test_linked_install_uninstalls(self):
        dest = self.tmp / 'linked'
        self.install('--dest', str(dest), '--link')
        out = self.install('--dest', str(dest), '--uninstall')
        self.assertEqual(out.count('removed'), len(EXPECTED))
        self.assertEqual(list(dest.iterdir()), [])
        self.assertEqual({p.name for p in SKILL_DIRS}, EXPECTED)

    def test_project_install_with_links(self):
        project = self.tmp / 'project'
        self.install('--agent', 'claude', '--scope', 'project', '--project-dir', str(project), '--link')
        for name in EXPECTED:
            link = project / '.claude/skills' / name
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), (SKILLS / name).resolve())


@unittest.skipUnless(shutil.which('opencode'), 'opencode not installed')
class OpenCodeDiscoveryTests(unittest.TestCase):
    def test_opencode_lists_all_skills(self):
        project = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, project)
        subprocess.run(['git', 'init', '-q'], cwd=project, check=True)
        subprocess.run(['bash', str(SKILLS / 'install.sh'), '--agent', 'opencode', '--scope', 'project',
                        '--project-dir', str(project)], check=True, capture_output=True)
        # opencode truncates large output written to a pipe, so write it to a file.
        listing = project / 'skills.json'
        with listing.open('w') as stdout:
            subprocess.run(['opencode', 'debug', 'skill'], cwd=project, stdout=stdout,
                           stderr=subprocess.DEVNULL, timeout=180, check=True)
        text = listing.read_text()
        listed = json.loads(text[text.index('['):])
        self.assertLessEqual(EXPECTED, {skill['name'] for skill in listed})


if __name__ == '__main__':
    unittest.main()
