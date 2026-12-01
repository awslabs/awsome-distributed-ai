# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Level 1 and 2 tests of the AIM347 performance-engineering skills: no GPU, no network, stdlib only.

Run: python3 -m unittest discover -s tests -v
The tests write their own inputs (the repository ignores *.log). Expected values come from the
AIM347 lab's recorded runs on two g7.48xlarge where the lab recorded them.
"""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

SKILLS = Path(__file__).resolve().parent.parent
LAB = SKILLS.parent
SKILL_DIRS = sorted(p for p in SKILLS.glob('gpu-perf-*') if p.is_dir())
EXPECTED = {'gpu-perf-triage', 'gpu-perf-mfu', 'gpu-perf-profile', 'gpu-perf-collective-path',
            'gpu-perf-attention', 'gpu-perf-checkpoint-goodput', 'gpu-perf-decode-mbu', 'gpu-perf-nccl-protocol'}
PORTABLE_FIELDS = {'name', 'description', 'license', 'compatibility', 'metadata'}
SCRIPT = {name: SKILLS / path for name, path in {
    'mfu': 'gpu-perf-mfu/scripts/mfu.py', 'profile': 'gpu-perf-profile/scripts/profile_breakdown.py',
    'compare': 'gpu-perf-profile/scripts/compare_runs.py', 'attention': 'gpu-perf-attention/scripts/attention_backend.py',
    'path': 'gpu-perf-collective-path/scripts/nccl_path.py', 'efa': 'gpu-perf-collective-path/scripts/efa_counters.py',
    'goodput': 'gpu-perf-checkpoint-goodput/scripts/goodput.py', 'mbu': 'gpu-perf-decode-mbu/scripts/mbu.py',
    'protocol': 'gpu-perf-nccl-protocol/scripts/protocol_compare.py'}.items()}
SMOL = ['--params', '1711376384', '--layers', '24', '--hidden', '2048', '--seq', '2048']
G7 = 'NVIDIA RTX PRO 4500 Blackwell Server Edition'


def run(name, *args, check=True):
    out = subprocess.run([sys.executable, '-I', str(SCRIPT[name]), *map(str, args)], capture_output=True, text=True)
    if check is not None and check != (out.returncode == 0):
        raise AssertionError(f'{name} {args}: rc {out.returncode}\n{out.stdout}\n{out.stderr}')
    return out


def front_matter(path):
    text = path.read_text()
    m = re.match(r'---\n(.*?)\n---\n', text, re.S)
    fields = {}
    for line in m.group(1).splitlines():
        top = re.match(r'([A-Za-z][\w-]*):\s*(.*)$', line)
        if top:
            fields[top.group(1)] = top.group(2).strip().strip('"')
    return fields, text[m.end():]


def trace(path, events):
    path.write_text(json.dumps({'traceEvents': events}))
    return path


def k(name, ts, dur, cat='kernel'):
    return {'ph': 'X', 'cat': cat, 'name': name, 'ts': ts, 'dur': dur}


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
                        root = str(skill.resolve())
                        self.assertEqual(os.path.commonpath([str(resolved), root]), root)

    def test_scripts_parse_with_python_38(self):
        for script in SKILLS.glob('gpu-perf-*/scripts/*.py'):
            with self.subTest(script=script.name):
                ast.parse(script.read_text(), str(script), feature_version=(3, 8))
        subprocess.run(['bash', '-n', str(SKILLS / 'install.sh')], check=True)


class MfuTests(unittest.TestCase):
    def test_lab_stages(self):
        """The lab's baseline (Socket) and efa stages: 7.0 % and 16.1 % MFU, 8.5 % and 19.4 % of the GEMM peak."""
        for tps, mfu, share in ((19863.15, '7.0 %', '8.5 %'), (45469.53, '16.1 %', '19.4 %')):
            out = run('mfu', *SMOL, '--tokens-per-second', tps, '--gpus', 16, '--gpu-name', G7,
                      '--gemm-tflops', 167.882689).stdout
            self.assertIn(f'MFU: {mfu} (peak is an estimate)', out)
            self.assertIn(f'GEMM peak (167.883 TFLOP/s per GPU): {share}', out)
            self.assertIn('FLOP per token: 1.148e+10', out)

    def test_tokens_and_seconds_and_unknown_gpu(self):
        out = run('mfu', *SMOL, '--tokens', 454695.3, '--seconds', 10, '--gpus', 16, '--peak-tflops', 202.8).stdout
        self.assertIn('MFU: 16.1 %', out)
        self.assertNotIn('estimate', out.splitlines()[-1])
        out = run('mfu', *SMOL, '--tokens-per-second', 1000, '--gpus', 8, '--gpu-name', 'Some GPU', check=False)
        self.assertIn('no dense peak', out.stderr)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def rank(self, name, step_us, nccl_end):
        return trace(self.tmp / name, [
            {'ph': 'X', 'cat': 'user_annotation', 'name': 'ProfilerStep#5', 'ts': 0, 'dur': step_us},
            {'ph': 'X', 'cat': 'user_annotation', 'name': 'ProfilerStep#6', 'ts': 1000, 'dur': 100},
            k('sm90_gemm', 1000, 60), k('ncclDevKernel_AllGather', 1040, nccl_end - 40),
            k('Memcpy DtoH', 1095, 2, cat='gpu_memcpy')])

    def test_breakdown_of_one_update(self):
        """Compute 0-60 and NCCL 40-90 of a 100 us update: 30 us not overlapped, 8 us idle."""
        out = run('profile', self.rank('rank0.json', 900, 90), '--update', 6).stdout
        rows = dict(re.findall(r'  (compute kernels busy|NCCL kernels busy|communication not overlapped|GPU idle)\s+([\d.]+) s', out))
        self.assertEqual(rows, {'compute kernels busy': '0.000', 'NCCL kernels busy': '0.000',
                                'communication not overlapped': '0.000', 'GPU idle': '0.000'})
        self.assertRegex(out, r'compute kernels busy\s+0\.000 s\s+60\.0 %')
        self.assertRegex(out, r'NCCL kernels busy\s+0\.000 s\s+50\.0 %')
        self.assertRegex(out, r'communication not overlapped\s+0\.000 s\s+30\.0 %')
        self.assertRegex(out, r'GPU idle\s+0\.000 s\s+8\.0 %')
        self.assertIn('sm90_gemm', out)

    def test_slowest_rank_and_default_update(self):
        a, b = self.rank('rank0.json', 900, 90), self.rank('rank1.json', 1900, 90)
        out = run('profile', a, b, '--update', 5).stdout
        self.assertIn('slowest rank: rank1.json', out)
        self.assertIn('update ProfilerStep#6', run('profile', a).stdout)

    def test_trace_without_steps(self):
        out = run('profile', trace(self.tmp / 'x.json', [k('gemm', 0, 5)]), check=False)
        self.assertIn('no ProfilerStep# span', out.stderr)


class CompareRunsTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertIn('improvement shown', run('compare', '--before', 41.2, 40.8, 41.5, '--after', 38.9, 39.4, 39.1).stdout)
        out = run('compare', '--before', 41.2, 40.8, 41.5, '--after', 40.9, 41.0, 41.3, check=False)
        self.assertEqual(out.returncode, 2)
        self.assertIn('not shown', out.stdout)
        out = run('compare', '--before', 41.2, '--after', 30.0, check=False)
        self.assertIn('repeat each run at least twice', out.stdout)
        out = run('compare', '--higher-is-better', '--before', 100, 101, '--after', 90, 91, check=False)
        self.assertIn('regression shown', out.stdout)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def verdict(self, names):
        path = trace(self.tmp / 't.json', [{'ph': 'X', 'cat': 'cpu_op', 'name': n, 'ts': i, 'dur': 1}
                                            for i, n in enumerate(names)])
        return run('attention', path).stdout.split('VERDICT: ', 1)[1]

    def test_backends(self):
        self.assertTrue(self.verdict(['aten::_scaled_dot_product_flash_attention',
                                      'aten::_scaled_dot_product_flash_attention_backward']).startswith('fused: flash'))
        self.assertTrue(self.verdict(['aten::_scaled_dot_product_attention_math', 'aten::softmax']).startswith('math backend'))
        self.assertTrue(self.verdict(['aten::matmul', 'aten::softmax', 'aten::matmul']).startswith('eager attention'))
        self.assertTrue(self.verdict(['aten::linear']).startswith('undecided'))


class CollectivePathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_lab_logs(self):
        """The lab's recorded launch logs of its efa and socket stages."""
        efa = run('path', LAB / 'tests/fixtures/nccl-efa-2048.txt', '--expect-ranks', 16).stdout
        self.assertIn('AWS Libfabric: 16 process(es)', efa)
        self.assertIn('RDMA', efa)
        self.assertIn('provider efa on the 1 process(es)', efa)
        out = run('path', LAB / 'tests/fixtures/nccl-socket-2048.txt', check=False)
        self.assertEqual(out.returncode, 1)
        self.assertIn('Socket fallback', out.stdout)

    def test_missing_ranks_and_tuning_lines(self):
        log = self.tmp / 'launch.log'
        log.write_text('0: node-1:100:100 [0] NCCL INFO Using network AWS Libfabric\n'
                       'node-1:100:100 [0] NCCL INFO NCCL_PROTO set by environment to Simple\n'
                       'node-1:100:100 [0] NCCL INFO AllReduce: 1048576 Bytes -> Algo TREE proto SIMPLE channel 0\n')
        out = run('path', log, '--expect-ranks', 16, check=False)
        self.assertEqual(out.returncode, 2)
        self.assertIn("{'Simple': 1}", out.stdout)
        self.assertIn('AllReduce algo TREE proto SIMPLE', out.stdout)

    def test_counter_snapshot_waits_out_the_cache(self):
        root = self.tmp / 'ib'
        hw = root / 'rdmap0/ports/1/hw_counters'
        hw.mkdir(parents=True)
        (hw / 'tx_bytes').write_text('10\n')
        (hw / 'lifespan').write_text('300\n')
        (self.tmp / 'drivers/efa').mkdir(parents=True)
        (root / 'rdmap0/device').mkdir()
        (root / 'rdmap0/device/driver').symlink_to(self.tmp / 'drivers/efa')
        start = time.monotonic()
        out = run('efa', 'snapshot', '--root', root)
        self.assertGreaterEqual(time.monotonic() - start, 0.3)
        self.assertEqual(json.loads(out.stdout)['counters'], {'rdmap0/port1': {'tx_bytes': 10}})
        start = time.monotonic()
        run('efa', 'snapshot', '--root', root, '--no-settle')
        self.assertLess(time.monotonic() - start, 0.3)
        empty = self.tmp / 'e.json'
        empty.write_text(json.dumps({'host': 'h', 'time_unix': 1, 'counters': {}}))
        self.assertIn('no EFA byte counters', run('efa', 'diff', empty, empty, check=False).stderr)


class GoodputAndDecodeTests(unittest.TestCase):
    def test_lab_goodput(self):
        """Synchronous 24,473 and process-mode 32,158 tokens/s against 76,839 fault-free: 0.32 and 0.42."""
        for rate, value in ((24473, '0.318'), (32158, '0.419')):
            out = run('goodput', '--initial-tokens', 0, '--retained-tokens', rate * 100, '--seconds', 100,
                      '--fault-free-tps', 76839).stdout
            self.assertIn(f'training goodput: {value}', out)
        out = run('goodput', '--initial-tokens', 0, '--retained-tokens', 2620160, '--seconds', 197.07,
                  '--fault-free-tps', 76839).stdout
        self.assertIn('13295.6 tokens/s', out)
        self.assertIn('training goodput: 0.173', out)
        self.assertIn('warning: above 1', run('goodput', '--initial-tokens', 0, '--retained-tokens', 2e6,
                                              '--seconds', 10, '--fault-free-tps', 1e5).stdout)
        self.assertIn('37.9 min', run('goodput', '--save-seconds', 30, '--mtbf-hours', 24).stdout)
        self.assertIn('retained tokens >= initial', run('goodput', '--initial-tokens', 5, '--retained-tokens', 1,
                                                        '--seconds', 1, check=False).stderr)

    def test_lab_decode(self):
        """SmolLM2-1.7B in BF16 at 663 GB/s: 3.42 GB read in 5.16 ms, about 194 tokens/s for one request."""
        out = run('mbu', '--params', 1711376384, '--read-gbps', 663).stdout
        self.assertIn('weights: 3.423 GB; read at 663 GB/s in 5.16 ms', out)
        self.assertIn('194 tokens/s', out)
        out = run('mbu', '--params', 1711376384, '--read-gbps', 663, '--step-ms', 6.5, '--requests', 4).stdout
        self.assertIn('615 decode tokens/s per GPU, MBU 79.4 %', out)


class ProtocolTests(unittest.TestCase):
    def test_lab_ll_against_simple(self):
        """The lab's 1 to 64 MiB pair: NCCL's choice (LL) is slower at 1-8 MiB, equal from 16 MiB."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        rows = [(1, 3632.3, 0.54, 514.7, 3.82), (2, 15190.8, 0.26, 859.5, 4.57), (4, 28533.4, 0.28, 971.1, 8.10),
                (8, 59493.3, 0.26, 1191.3, 13.20), (16, 1034.0, 30.42, 1027.8, 30.60),
                (32, 1809.3, 34.77, 1808.4, 34.79), (64, 3361.7, 37.43, 3335.6, 37.72)]

        def write(name, col):
            lines = ['#  size count type redop root time algbw busbw #wrong time algbw busbw #wrong']
            for mib, *v in rows:
                t, b = v[col], v[col + 1]
                size = mib * 2 ** 20
                lines.append(f'0: {size:>12} {size // 4:>10} float sum -1 {t:>9} {b:>6} {b:>6} 0 {t:>9} {b:>6} {b:>6} 0')
            (tmp / name).write_text('\n'.join(lines) + '\n')
            return tmp / name
        out = run('protocol', write('choice.txt', 0), write('simple.txt', 2), '--labels', 'NCCL choice', 'Simple').stdout
        self.assertIn('4 of 7 size(s) are more than 10 % slower with NCCL choice', out)
        self.assertRegex(out, r'1 MiB\s+0\.54 GB/s\s+3\.82 GB/s\s+Simple \(7\.1x\)')


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.env = {**os.environ, 'HOME': str(self.tmp / 'home')}
        self.env.pop('XDG_CONFIG_HOME', None)

    def install(self, *args, rc=0):
        out = subprocess.run(['bash', str(SKILLS / 'install.sh'), *args], capture_output=True, text=True, env=self.env)
        self.assertEqual(out.returncode, rc, out.stderr)
        return out.stdout + out.stderr

    def test_install_and_uninstall(self):
        self.install()
        for base in ('.claude/skills', '.config/opencode/skills', '.kiro/skills'):
            self.assertEqual({p.name for p in (self.tmp / 'home' / base).iterdir()}, EXPECTED)
        dest = self.tmp / 'other/skills'
        self.install('--dest', str(dest), '--link')
        self.assertEqual(self.install('--dest', str(dest), '--uninstall').count('removed'), len(EXPECTED))
        mine = self.tmp / 'home/.kiro/skills/gpu-perf-mfu/SKILL.md'
        mine.write_text('edited')
        self.assertIn('skip', self.install('--agent', 'kiro', '--uninstall'))
        self.assertEqual(mine.read_text(), 'edited')

    def test_refuses_this_folder_and_missing_values(self):
        self.assertIn('refusing', self.install('--dest', str(SKILLS / 'gpu-perf-mfu'), rc=2))
        self.assertIn('--dest needs a value', self.install('--dest', rc=2))
        self.assertEqual({p.name for p in SKILL_DIRS}, EXPECTED)


if __name__ == '__main__':
    unittest.main()
