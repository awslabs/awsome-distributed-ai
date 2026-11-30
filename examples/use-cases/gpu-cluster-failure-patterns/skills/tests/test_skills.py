# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Level 1 and 2 tests of the agent skills: no GPU, no network, standard library only.

Run: python3 -m unittest discover -s tests -v
"""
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
FIXTURES = Path(__file__).resolve().parent / 'fixtures'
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
                        self.assertTrue(resolved.is_relative_to(skill.resolve()),
                                        'a skill is installed alone, so links must stay inside it')

    def test_scripts_compile(self):
        for script in SKILLS.glob('gpu-*/scripts/*.py'):
            with self.subTest(script=script.name):
                compile(script.read_text(), str(script), "exec")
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
        summary, data = self.collect('--logs', str(FIXTURES / 'incident5/rank*.log'),
                                     '--kernel-log', str(FIXTURES / 'incident5/kernel-node-A.log'), '--year', '2026')
        timed = sorted((f for f in data['findings'] if f['time']), key=lambda f: f['time'])
        self.assertEqual([f['category'] for f in timed[:3]], ['cuda_error', 'cuda_error', 'xid'])
        self.assertTrue(timed[0]['time_approx'])
        self.assertEqual(timed[-1]['category'], 'nccl_timeout')
        self.assertEqual(timed[-1]['rank'], 13)
        self.assertIn('Ranks that printed a timeout: [13]', summary)
        self.assertIn("'Libfabric': 1", summary)
        self.assertTrue((self.tmp / 'ev/logs/rank0.log').is_file())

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
        rank_log.write_text((FIXTURES / 'incident5/rank0.log').read_text()
                            + 'host:1:1 [0] NCCL INFO world_size=16\n')
        write_stub(bin_dir, 'sacct', 'echo "JobID|JobName|State|ExitCode|Start|End|Elapsed|NodeList"; '
                                     'echo "4812|train|FAILED|1:0|2026-11-05T13:40:00|2026-11-05T13:45:00|00:05:00|gpu-[1-2]"')
        write_stub(bin_dir, 'scontrol', 'case "$*" in "show job"*) echo "JobId=4812 NodeList=gpu-[1-2] '
                                        f'StdOut={rank_log} StdErr={rank_log}" ;; '
                                        '"show hostnames"*) printf "gpu-1\\ngpu-2\\n" ;; *) exit 1 ;; esac')
        # ssh runs the remote command locally, so node mode runs against the stubs below.
        write_stub(bin_dir, 'ssh', 'exec bash -c "${@: -1}"')
        write_stub(bin_dir, 'journalctl', f'cat "{FIXTURES}/incident5/kernel-node-A.log"')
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
        self.assertTrue((self.tmp / 'ev/nodes/gpu-2.json').is_file())
        for call in calls.read_text().splitlines():
            command = call.split(' ', 1)[0]
            self.assertIn(command, {'sacct', 'scontrol', 'ssh', 'journalctl', 'dmesg', 'nvidia-smi', 'df'}, call)
            if command == 'scontrol':
                self.assertRegex(call, r'^scontrol show ', call)
            if command == 'ssh':
                self.assertIn('--node-mode', call)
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
