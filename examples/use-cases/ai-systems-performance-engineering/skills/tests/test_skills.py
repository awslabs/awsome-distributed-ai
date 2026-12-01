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

    def rank(self, name, lag_ms=0.0, nccl_ms=50.0, correlate=True):
        """Steps #0..#4 of 100 ms each, plus a trailing span #5 (prof.step() to prof.stop()).
        Step #3 (update 4) launches a 60 ms GEMM and an NCCL kernel starting 40 ms later, both on the
        GPU lag_ms after the span starts, and a 2 ms copy."""
        ms = 1000
        events = [{'ph': 'X', 'cat': 'user_annotation', 'name': f'ProfilerStep#{s}', 'ts': s * 100 * ms, 'dur': 100 * ms}
                  for s in range(5)]
        events.append({'ph': 'X', 'cat': 'user_annotation', 'name': 'ProfilerStep#5', 'ts': 500 * ms, 'dur': 5 * ms})
        events.append({'ph': 'X', 'cat': 'gpu_user_annotation', 'name': 'ProfilerStep#3', 'ts': 0, 'dur': 1})
        base = 300 * ms + lag_ms * ms
        gpu = [('sm90_gemm', base, 60 * ms, 'kernel', 1), ('ncclDevKernel_AllGather', base + 40 * ms, nccl_ms * ms, 'kernel', 2),
               ('Memcpy DtoH', base + 95 * ms, 2 * ms, 'gpu_memcpy', 3)]
        for kname, ts, dur, cat, cid in gpu:
            e = {'ph': 'X', 'cat': cat, 'name': kname, 'ts': ts, 'dur': dur}
            if correlate:
                e['args'] = {'correlation': cid}
                events.append({'ph': 'X', 'cat': 'cuda_runtime', 'name': 'cudaLaunchKernel', 'ts': 300 * ms + cid * ms,
                               'dur': 5, 'args': {'correlation': cid}})
            events.append(e)
        return trace(self.tmp / name, events)

    def shares(self, out):
        return {label: float(v) for label, v in re.findall(
            r'  (compute kernels busy|NCCL kernels busy|communication not overlapped|GPU idle)\s+[\d.]+ s\s+([\d.]+) %', out)}

    def test_update_numbering_and_breakdown(self):
        """Update 4 is ProfilerStep#3: compute 60 ms, NCCL 40-90 ms, 30 ms not overlapped, idle 3 ms of 97."""
        out = run('profile', self.rank('rank0.json'), '--update', 4).stdout
        self.assertIn('update 4 (ProfilerStep#3)', out)
        self.assertRegex(out, r'compute kernels busy\s+0\.0600 s')
        self.assertRegex(out, r'communication not overlapped\s+0\.0300 s')
        self.assertIn('kernels launched in the step', out)
        self.assertEqual(out, run('profile', self.rank('rank0.json'), '--step', 3).stdout)

    def test_default_is_the_last_complete_update(self):
        out = run('profile', self.rank('rank0.json')).stdout
        self.assertIn('update 5 (ProfilerStep#4)', out)

    def test_gpu_work_after_its_cpu_span_is_counted(self):
        """The kernels run 80 ms after the span starts, mostly past its end: still attributed to update 4."""
        lagged = self.shares(run('profile', self.rank('lag.json', lag_ms=80), '--update', 4).stdout)
        self.assertEqual(lagged, self.shares(run('profile', self.rank('nolag.json'), '--update', 4).stdout))
        self.assertLess(lagged['GPU idle'], 6)  # 5 ms of the 97 ms window: the gap before the copy
        out = run('profile', self.rank('nocorr.json', correlate=False), '--update', 4).stdout
        self.assertIn('no correlation ids', out)

    def test_slowest_rank_and_missing_steps(self):
        a, b = self.rank('rank0.json'), self.rank('rank1.json', nccl_ms=150)
        self.assertIn('slowest rank: rank1.json', run('profile', a, b, '--update', 4).stdout)
        self.assertIn('no ProfilerStep#9', run('profile', a, '--update', 10, check=False).stderr)
        out = run('profile', trace(self.tmp / 'x.json', [k('gemm', 0, 5)]), check=False)
        self.assertIn('no ProfilerStep# span', out.stderr)


class CompareRunsTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertIn('improvement shown', run('compare', '--before', 41.2, 40.8, 41.5, '--after', 38.9, 39.4, 39.1).stdout)
        out = run('compare', '--before', 41.2, 40.8, 41.5, '--after', 40.9, 41.0, 41.3, check=False)
        self.assertEqual(out.returncode, 2)
        self.assertIn('within the run-to-run spread', out.stdout)
        out = run('compare', '--before', 41.2, 41.0, '--after', 30.0, 30.1, check=False)
        self.assertIn('at least three times', out.stdout)
        out = run('compare', '--higher-is-better', '--before', 100, 101, 102, '--after', 90, 91, 92, check=False)
        self.assertIn('regression shown', out.stdout)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def verdict(self, ops):
        events = []
        for i, op in enumerate(ops):
            name, dims = op if isinstance(op, tuple) else (op, None)
            e = {'ph': 'X', 'cat': 'cpu_op', 'name': name, 'ts': i, 'dur': 1}
            if dims is not None:
                e['args'] = {'Input Dims': dims}
            events.append(e)
        return run('attention', trace(self.tmp / 't.json', events)).stdout.split('VERDICT: ', 1)[1]

    def test_backends(self):
        proj = ('aten::matmul', [[8, 2048, 2048], [2048, 2048]])   # a projection: [B, T, d] x [d, d]
        scores = ('aten::matmul', [[8, 32, 2048, 64], [8, 32, 64, 2048]])  # [B, H, T, e] x [B, H, e, T]
        self.assertTrue(self.verdict(['aten::_scaled_dot_product_flash_attention', proj, 'aten::softmax'])
                        .startswith('fused: flash'))
        self.assertTrue(self.verdict(['flash_attn::_flash_attn_forward', proj, 'aten::softmax']).startswith('fused: flash_attn'))
        self.assertTrue(self.verdict(['aten::_scaled_dot_product_attention_math']).startswith('math backend'))
        self.assertTrue(self.verdict([proj, scores, 'aten::softmax']).startswith('eager attention'))
        # Without shapes, softmax next to matmuls (projections, a MoE router) is not evidence of eager attention.
        self.assertIn('record_shapes=True', self.verdict(['aten::matmul', 'aten::softmax']))
        self.assertTrue(self.verdict([proj, 'aten::softmax']).startswith('undecided'))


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
        self.assertIn('Simple on 1 process(es)', out.stdout)
        self.assertIn('AllReduce TREE/SIMPLE: 1 size(s), 1048576 to 1048576 bytes', out.stdout)

    def test_rank_keys_providers_and_internal_networks(self):
        lines = []
        for r in range(4):
            # NCCL logs the network once per communicator, so each process prints it more than once.
            for c in range(3):
                lines.append(f'2026-11-30T21:00:0{r}.{c}Z ip-10-1-2-3:{100 + r}:{100 + r} [{r}] NCCL INFO Using network AWS Libfabric')
            lines.append(f'2026-11-30T21:00:0{r}Z ip-10-1-2-3:{100 + r}:{100 + r} [{r}] NCCL INFO NCCL_PROTO set by environment to Simple')
        lines.append('ip-10-1-2-3:100:100 [0] NCCL INFO NET/OFI Selected provider is efa, fabric is efa (found 2 nics)')
        log = self.tmp / 'four.log'
        log.write_text('\n'.join(lines) + '\n')
        out = run('path', log, '--expect-ranks', 4).stdout
        self.assertIn('"Using network" line: 4 of 4', out)
        self.assertIn('Simple on 4 process(es)', out)
        self.assertEqual(run('path', log, '--expect-ranks', 8, check=False).returncode, 2)
        log.write_text('\n'.join(lines[:2]) + '\nip-10-1-2-3:100:100 [0] NCCL INFO NET/OFI Selected provider is tcp, fabric is x\n')
        self.assertIn("provider is ['tcp']", run('path', log, check=False).stdout)
        log.write_text('ip-10-1-2-3:100:100 [0] NCCL INFO Using network IB\n')
        self.assertIn('internal network', run('path', log, check=False).stdout)

    def test_tuning_lines_keep_message_sizes(self):
        log = self.tmp / 'tuning.log'
        log.write_text(''.join(f'h:1:1 [0] NCCL INFO AllReduce: {s} Bytes -> Algo RING proto LL channel 0\n'
                               for s in (1 << 20, 1 << 21, 1 << 22, 1 << 23)) +
                       'h:1:1 [0] NCCL INFO AllReduce: 16777216 Bytes -> Algo RING proto SIMPLE channel 0\n')
        out = run('path', log, check=False).stdout
        self.assertIn('AllReduce RING/LL: 4 size(s), 1048576 to 8388608 bytes', out)
        self.assertIn('AllReduce RING/SIMPLE: 1 size(s), 16777216 to 16777216 bytes', out)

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
        # Only EFA devices count, and a counter that went backwards is refused.
        other = root / 'mlx5_0/ports/1/hw_counters'
        other.mkdir(parents=True)
        (other / 'tx_bytes').write_text('7\n')
        (root / 'mlx5_0/device').mkdir()
        self.assertEqual(set(json.loads(run('efa', 'snapshot', '--root', root, '--no-settle').stdout)['counters']),
                         {'rdmap0/port1'})
        b, a2 = self.tmp / 'b.json', self.tmp / 'a.json'
        b.write_text(json.dumps({'host': 'h', 'time_unix': 1, 'counters': {'rdmap0/port1': {'tx_bytes': 10}}}))
        a2.write_text(json.dumps({'host': 'h', 'time_unix': 2, 'counters': {'rdmap0/port1': {'tx_bytes': 3}}}))
        self.assertIn('reset or wrap', run('efa', 'diff', b, a2, check=False).stderr)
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
    def test_lab_recorded_pair(self):
        """The lab's recorded pair (2026-11-03): NCCL's choice is far slower from 1 to 8 MiB."""
        d = LAB / 'tests/fixtures/spain-20261103/nccl-protocols/20261103T133213Z'
        out = run('protocol', d / 'nccl-choice/all_reduce_perf.txt', d / 'simple/all_reduce_perf.txt',
                  '--labels', 'NCCL choice', 'Simple').stdout
        self.assertIn('4 of 7 size(s) are more than 10 % slower with NCCL choice', out)
        self.assertRegex(out, r'1 MiB\s+1\.32 GB/s')

    def test_reads_busbw_not_algbw(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        row = '0: {s:>10} {c:>8} float sum -1 {t:>8} {alg:>6} {bus:>6} N/A {t:>8} {alg:>6} {bus:>6} N/A\n'
        for name, t_us, alg, bus in (('a.txt', 200.0, 5.0, 9.4), ('b.txt', 100.0, 10.0, 18.8)):
            (tmp / name).write_text('#  size count type redop root time algbw busbw #wrong\n'
                                    + row.format(s=1048576, c=262144, t=t_us, alg=alg, bus=bus))
        out = run('protocol', tmp / 'a.txt', tmp / 'b.txt').stdout
        self.assertRegex(out, r'1 MiB\s+9\.40 GB/s\s+18\.80 GB/s\s+fixed protocol \(2\.0x\)')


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
