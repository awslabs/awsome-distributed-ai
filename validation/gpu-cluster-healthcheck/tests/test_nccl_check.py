# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Check 5 launch and Check 6 counter regressions; mocks are not hardware qualification.

Adapted from the existing test_nccl_check.py at public revision ffed0df6102e68b3e94806373006b045e432298f.
Launch/profile and main-result parsing regressions use mocked commands, not GPUs.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SUITE = Path(__file__).resolve().parents[1]
ROW = (Path(__file__).parent / 'nccl-valid-rows.txt').read_text()
PROVIDER = 'NET/OFI Selected Provider is efa\n'
HEADER = '# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n'


class NvidiaXidTests(unittest.TestCase):
    """Text-only Check 0 regressions, with all GPU/kernel commands mocked."""

    def run_check(self, kernel_log):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'kernel.log').write_text(kernel_log)
            commands = {
                'nvidia-smi': '''case "$*" in
*--query-gpu=gpu_name,*)
    printf 'NVIDIA RTX PRO 4500, 00000000:57:00.0, 32768 MiB\\n%.0s' 1 2 3 4 5 6 7 8;;
*--query-gpu=mig.mode.current*) printf 'Disabled\\n';;
*--query-gpu=persistence_mode*) printf 'Enabled\\n';;
*--query-gpu=index,serial,uuid*) printf '0, serial-test, GPU-test\\n';;
*--query-gpu=index,ecc.errors*) printf '0, 0, 0, No, 0, 0\\n';;
*) exit 91;;
esac''',
                'journalctl': 'exec /bin/cat "$TEST_KERNEL_LOG"',
                'dmesg': 'exit 0',
                'fuser': 'exit 1',
                'lsof': 'exit 1',
                'curl': 'exit 92',
                'ec2-metadata': 'exit 92',
            }
            for name, body in commands.items():
                executable = root / name
                executable.write_text('#!/bin/sh\n' + body + '\n')
                executable.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('SLURM_', 'NCCL_', 'EXPECTED_', 'INSTANCE_',
                                        'HEALTHCHECK_', 'DRY_RUN', 'NVLINK_',
                                        'STRICT_PSHC', 'NVIDIA_LOG_', 'KERNEL_LOG_'))}
            env.update(PATH=f'{root}:/usr/bin:/bin', INSTANCE_TYPE='g7.48xlarge',
                       TEST_KERNEL_LOG=str(root / 'kernel.log'),
                       RESULTS_DIR=str(root / 'results'))
            result = subprocess.run(['bash', str(SUITE / 'checks/0-nvidia-smi-check.sh')],
                                    env=env, text=True, capture_output=True, timeout=20)
            self.last_output = result.stdout + result.stderr
            self.last_raw = (root / 'results/xid-errors.log').read_text()
            report = json.loads((root / 'results/check-0-nvidia-smi.json').read_text())
            return result.returncode, report

    def test_xid154_uses_transition_destination(self):
        line = ('NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
                'from 0x1 (GPU Reset Required) to 0x0 (None)\n')
        rc, report = self.run_check(line)
        self.assertEqual(rc, 0, self.last_output)
        self.assertEqual((report['status'], report['severity']), ('WARN', 'MONITOR'))
        self.assertNotIn('derived action -> RESET', self.last_output)
        self.assertEqual(self.last_raw, line)

    def test_xid154_reboot_to_reset_uses_reset(self):
        line = ('NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
                'from 0x2 (Node Reboot Required) to 0x1 (GPU Reset Required)\n')
        rc, report = self.run_check(line)
        self.assertEqual((rc, report['severity']), (1, 'RESET'), self.last_output)
        self.assertNotIn('derived action -> REBOOT', self.last_output)

    def test_xid154_known_destinations_escalate(self):
        for value, action, severity in [('0x2', 'Node Reboot Required', 'REBOOT'),
                                        ('0x1', 'GPU Reset Required', 'RESET'),
                                        ('0x4', 'Drain and Reset', 'RESET'),
                                        ('0x3', 'Drain P2P', 'RESET')]:
            with self.subTest(action=action):
                line = ('NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action '
                        f'changed from 0x0 (None) to {value} ({action})\n')
                rc, report = self.run_check(line)
                self.assertEqual((rc, report['severity']), (1, severity), self.last_output)
                self.assertEqual(self.last_raw, line)

    def test_xid154_does_not_parse_other_codes_payload(self):
        line = ('NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
                'from 0x0 (None) to 0x0 (None)\n'
                'NVRM: Xid (PCI:0000:59:00): 13, pid=154, '
                'GPU recovery action changed from 0x0 (None) '
                'to 0x2 (Node Reboot Required)\n')
        rc, report = self.run_check(line)
        self.assertEqual((rc, report['status']), (0, 'WARN'), self.last_output)
        self.assertNotIn('derived action -> REBOOT', self.last_output)
        self.assertEqual(self.last_raw, line)

    def test_xid154_clear_does_not_erase_required_events(self):
        for required in [
            'NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
            'from 0x0 (None) to 0x2 (Node Reboot Required)\n',
            'NVRM: Xid (PCI:0000:59:00): 79, GPU has fallen off the bus\n',
        ]:
            with self.subTest(required=required):
                line = required + (
                    'NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
                    'from 0x2 (Node Reboot Required) to 0x0 (None)\n')
                rc, report = self.run_check(line)
                self.assertEqual((rc, report['severity']), (1, 'REBOOT'), self.last_output)
                self.assertEqual(self.last_raw, line)

    def test_xid154_unknown_destination_keeps_warning(self):
        line = ('NVRM: Xid (PCI:0000:57:00): 154, GPU recovery action changed '
                'from 0x1 (GPU Reset Required) to 0xf (Future action)\n')
        rc, report = self.run_check(line)
        self.assertEqual((rc, report['status'], report['severity']),
                         (0, 'WARN', 'MONITOR'), self.last_output)
        self.assertEqual(self.last_raw, line)


class NcclResultTests(unittest.TestCase):
    def run_check(self, *, instance='g7.48xlarge', imds='g7.48xlarge',
                  dmi='', binary=None, local=False, isolation=False, exit_code=0,
                  orchestrator=False, nodes='2', mpi='pmix', long_help=False,
                  wrapper=False, container=None, output=None, efa_stats=None,
                  rdma_exit=0, pin_ignored=False, efa_domains=2):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in {
                'cat': 'if [ "$1" = /sys/devices/virtual/dmi/id/product_name ]; then printf "%s\\n" "$TEST_DMI"; else exec /bin/cat "$@"; fi',
                'curl': 'echo curl >> "$TEST_DETECTION"; printf "%s\\n" "$TEST_IMDS"',
                'ec2-metadata': 'exit 1',
                'nvidia-smi': 'echo fixture-driver',
                'srun': '''if [ "$1" = --help ]; then
    [ "$TEST_LOCAL" = 1 ] || echo container-image
    if [ "$TEST_LONG_HELP" = 1 ]; then
        python3 -c 'print("Slurm help fixture\\n" * 40000)'
        exit $?
    fi
    exit 0
fi
# Do not execute the wrapper's per-node DCGM/EFA phase.
if [ "$1" = --ntasks-per-node=1 ] && [ "$2" = bash ]; then exit 0; fi
python3 -c 'import json,os,sys; open(os.environ["TEST_ARGS"],"a").write(json.dumps(sys.argv[1:])+"\\n")' "$@"
cat "$TEST_OUTPUT"
exit "$TEST_EXIT"''',
            }.items():
                p = root / name
                p.write_text('#!/bin/sh\n' + body + '\n')
                p.chmod(0o755)
            (root / 'output').write_text(
                PROVIDER + HEADER + ROW + '# Out of bounds values : 0 OK\n'
                if output is None else output)
            # No inherited scheduler, NCCL or profile settings may influence fixtures.
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('SLURM_', 'NCCL_', 'EXPECTED_', 'INSTANCE_',
                                        'HEALTHCHECK_', 'DRY_RUN', 'NVLINK_', 'EFA_PROVIDER'))}
            env.update(PATH=f'{root}:/usr/bin:/bin', SLURM_JOB_NUM_NODES=nodes,
                       SLURM_NTASKS='16', INSTANCE_TYPE=instance, TEST_IMDS=imds,
                       TEST_DMI=dmi, TEST_DETECTION=str(root / 'detection'),
                       TEST_OUTPUT=str(root / 'output'), TEST_ARGS=str(root / 'args'),
                       TEST_LOCAL=str(int(local)), TEST_EXIT=str(exit_code),
                       RESULTS_DIR=str(root / 'results'), NCCL_ISOLATION_TESTS=str(int(isolation)),
                       NCCL_MPI=mpi, TEST_LONG_HELP=str(int(long_help)))
            if efa_stats is not None:
                # Extend this existing command-mock bench; never invoke EFA hardware.
                (root / 'statistics').write_text(efa_stats)
                for name, body in {
                    'fi_info': 'printf "%s\\n" "$TEST_EFA_DOMAINS"',
                    'fi_pingpong': '''printf "%s|%s|%s\\n" "$FI_EFA_IFACE" "$FI_EFA_ENABLE_SHM_TRANSFER" "$*" >> "$TEST_PIN_CALLS"
if [ "$TEST_PIN_IGNORED" != 1 ]; then
    case "$FI_EFA_IFACE" in rdma0|rdma1) ;; *) exit 61;; esac
fi
printf 'fixture loopback output for %s\\n' "$FI_EFA_IFACE"
case "$*" in *localhost) exit 0;; *) exec /bin/sleep 30;; esac''',
                    'sleep': 'exit 0',
                    'rdma': 'printf "%s\\n" "$*" >> "$TEST_ARGS"; cat "$TEST_STATS"; exit "$TEST_RDMA_EXIT"',
                    'grep': '''case "$*" in
*hw_counters*send_bytes*) printf '/fixture/rdma0/send_bytes:512\\n/fixture/rdma0/recv_bytes:256\\n';;
*) exec /usr/bin/grep "$@";;
esac''',
                }.items():
                    p = root / name
                    p.write_text('#!/bin/sh\n' + body + '\n')
                    p.chmod(0o755)
                env.update(TEST_EFA_DOMAINS=''.join(f'domain: rdma{i}-rdm\n' for i in range(efa_domains)),
                           TEST_STATS=str(root / 'statistics'),
                           TEST_PIN_CALLS=str(root / 'pin-calls'),
                           TEST_PIN_IGNORED=str(int(pin_ignored)),
                           TEST_RDMA_EXIT=str(rdma_exit), VERBOSE='1')
                p = subprocess.run(['bash', str(SUITE / 'checks/6-efa-loopback.sh')],
                                   env=env, text=True, capture_output=True, timeout=20)
                self.last_output = p.stdout + p.stderr
                raw = root / 'results/efa-statistics.txt'
                self.last_raw = raw.read_text() if raw.exists() else None
                self.last_rdma_calls = ((root / 'args').read_text().splitlines()
                                        if (root / 'args').exists() else [])
                self.last_pin_calls = ((root / 'pin-calls').read_text().splitlines()
                                       if (root / 'pin-calls').exists() else [])
                self.last_result_files = {p.name: p.read_text() for p in (root / 'results').iterdir()
                                          if p.suffix in ('.log', '.txt')}
                report = json.loads((root / 'results/check-6-efa-loopback.json').read_text())
                return p.returncode, report, [], False
            if container is not None:
                env['NCCL_CONTAINER'] = container
            if wrapper:
                env.update(HEALTHCHECK_DIR=str(SUITE), RESULTS_BASE=str(root / 'wrapper'),
                           SLURM_JOB_ID='fixture', SLURM_JOB_NODELIST='fixture-[1-2]')
            if binary is not None:
                env['NCCL_TESTS_BIN'] = binary
            if local:
                # A real executable fixture on PATH exercises local binary selection.
                p = root / (binary or 'all_reduce_perf')
                p.write_text('#!/bin/sh\nexit 0\n')
                p.chmod(0o755)
            entry = ['gpu-healthcheck.sh', '--check', '5'] if orchestrator else ['checks/5-nccl-allreduce.sh']
            if wrapper:
                entry = ['slurm/sbatch-intensive.sh']
            p = subprocess.run(['bash', str(SUITE / entry[0]), *entry[1:]],
                               env=env, text=True, capture_output=True, timeout=20)
            result_dir = root / 'wrapper/job-fixture-intensive/nccl' if wrapper else root / 'results'
            report = json.loads((result_dir / 'check-5-nccl-allreduce.json').read_text())
            calls = [json.loads(line) for line in (root / 'args').read_text().splitlines()] if (root / 'args').exists() else []
            self.last_output = p.stdout + p.stderr
            raw = result_dir / 'nccl-allreduce-raw.txt'
            self.last_raw = raw.read_text() if raw.exists() else None
            return p.returncode, report, calls, (root / 'detection').exists()

    def test_check6_absolute_all_links_not_domain_or_delta(self):
        # Synthetic rdma text; not an incident capture or pinning proof.
        stats = ('link rdma0/1 rx_drops 0 retrans_timeout_events 1\n'
                 'link rdma1/1\n    rx_drops 2\n    retrans_timeout_events 3\n'
                 'link other0/2 rx_drops 0 retrans_timeout_events 5\n')
        rc, report, _, _ = self.run_check(efa_stats=stats)
        self.assertEqual(rc, 0)
        self.assertEqual(report['status'], 'WARN')
        self.assertEqual(self.last_rdma_calls, ['-p statistic show'])
        self.assertEqual(self.last_raw, stats)
        self.assertIn('cumulative absolute totals over all RDMA links returned', self.last_output)
        self.assertIn('not per-domain or loopback/fault deltas', self.last_output)
        self.assertIn('EFA retransmission timeouts detected (9)', self.last_output)
        self.assertIn('EFA rx_drops detected (2)', self.last_output)
        zero = ('\n\tlink rdma0/1\r\n'
                '  tx_pkts 18446744073709551615 rx_drops 0\r\n'
                '\n  retrans_timeout_events 0 retrans_bytes 99\n'
                ' link other0/2 rx_drops 0 retrans_timeout_events 0\n')
        _, report, _, _ = self.run_check(efa_stats=zero)
        self.assertEqual(report['status'], 'PASS')
        self.assertIn('statistics clean', self.last_output)
        self.assertNotIn('absolute totals unknown', self.last_output)
        self.assertEqual(self.last_rdma_calls, ['-p statistic show'])

    def test_check6_missing_malformed_counters_are_unknown(self):
        good = 'link rdma0/1 rx_drops 0 retrans_timeout_events 0\n'
        cases = ['', 'link rdma0/1\n', good.replace('retrans_timeout_events 0', ''),
                 good + 'link rdma1/1 rx_drops 0\n', good + good,
                 good.replace('link rdma0/1 ', ''),
                 good.replace('rdma0/1', 'rdma0'),
                 good.replace('rdma0/1', 'rdma0/0'),
                 good.replace('rx_drops 0', 'rx_drops 0 rx_drops 0')]
        # Independent review: an incomplete next header must not be absorbed
        # into a preceding valid zero block, even with whitespace or no final LF.
        cases += [good + 'link\n', good + 'link  \n', good + 'link',
                  good + '\t link\t\r\n', good + '\n  link\n',
                  good.rstrip('\n') + ' link\n',
                  good + 'link\nrdma1/1 rx_drops 0 retrans_timeout_events 0\n']
        malformed_sections = (
            'link\n',
            'link rx_drops 0 retrans_timeout_events 0\n',
            'link /1 rx_drops 0 retrans_timeout_events 0\n',
            'link rdma1/ rx_drops 0 retrans_timeout_events 0\n',
            'link rdma1/1\n',
            'link rdma1/1 rx_drops\n',
            'link rdma1/1 rx_drops 0 retrans_timeout_events\n',
            'rdma1/1\n',
            'lin\n',
            'link: rdma1/1\n',
            'damaged-section\n',
            'damaged-section rdma1/1\n',
            'link rdma1/1 rx_drops\n 0 retrans_timeout_events 0\n',
            'link rdma1/1 rx_drops 0\n retrans_timeout_events\n 0\n',
            'link rdma1/1 rx_drops 0 retrans_timeout_events 0 tx_pkts\n',
            'link rdma1/1 rx_drops 0 retrans_timeout_events 0 tx_pkts N/A\n',
        )
        other = good.replace('rdma0/1', 'other0/2')
        for malformed in malformed_sections:
            cases.extend((malformed + good, good + malformed,
                          good + malformed + other))
        # No partial nonzero sum may positively mark an incomplete snapshot
        # as observed to the controller either.
        cases.append(good.replace('rx_drops 0', 'rx_drops 4') +
                     'link rdma1/1 rx_drops 0\n')
        cases.append(good.rstrip('\n') + ' link rdma1/1\n')
        for value in ('N/A', '-1', '1.0', '2x', '18446744073709551616'):
            cases.append(good.replace('retrans_timeout_events 0',
                                      'retrans_timeout_events ' + value))
        for stats in cases:
            with self.subTest(stats=stats):
                _, report, _, _ = self.run_check(efa_stats=stats)
                self.assertEqual(report['status'], 'WARN')
                self.assertIn('[WARN]', self.last_output)
                self.assertIn('rx_drops=unknown, retrans_timeout_events=unknown',
                              self.last_output)
                self.assertIn('absolute totals unknown, not zero', self.last_output)
                self.assertNotIn('statistics clean', self.last_output)
                self.assertNotIn('EFA rx_drops detected', self.last_output)
                self.assertNotIn('EFA retransmission timeouts detected', self.last_output)
                self.assertEqual(self.last_rdma_calls, ['-p statistic show'])

    def test_check6_u64_absolute_and_reset_wrap_do_not_create_delta(self):
        # Separate executions, not a measured pair. A drop could be reset/wrap;
        # equal values likewise cannot establish a stable driver epoch.
        for before, after in ((2, 9), (2, 1), (4, 4), (18446744073709551615, 0)):
            with self.subTest(before=before, after=after):
                for value in (before, after):
                    stats = f'link rdma0/1 rx_drops 0 retrans_timeout_events {value}\n'
                    self.run_check(efa_stats=stats)
                    self.assertIn('not per-domain or loopback/fault deltas', self.last_output)
                    self.assertEqual(self.last_rdma_calls, ['-p statistic show'])
                    if value:
                        self.assertIn(f'EFA retransmission timeouts detected ({value})', self.last_output)
                    else:
                        self.assertIn('no delta or epoch continuity established', self.last_output)
        maximum = 18446744073709551615
        self.run_check(efa_stats=''.join(
            f'link rdma{i}/1 rx_drops 0 retrans_timeout_events {maximum}\n' for i in (0, 1)))
        self.assertIn(f'EFA retransmission timeouts detected ({maximum * 2})', self.last_output)

    def test_check6_rdma_failure_stays_skipped_not_zero(self):
        self.run_check(efa_stats='', rdma_exit=1)
        self.assertIn('rdma statistic show failed -- EFA statistics skipped', self.last_output)
        self.assertNotIn('rx_drops=0', self.last_output)

    def test_check6_owner_pinning_and_negative_control(self):
        stats = 'link rdma0/1 rx_drops 0 retrans_timeout_events 0\n'
        rc, report, _, _ = self.run_check(efa_stats=stats)
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        calls = [line.split('|', 2) for line in self.last_pin_calls]
        self.assertEqual({c[0] for c in calls},
                         {'rdma0', 'rdma1', 'definitely-nonexistent-device'})
        self.assertTrue(all(c[1] == '0' for c in calls))
        for iface in ('rdma0', 'rdma1'):
            selected = [c[2] for c in calls if c[0] == iface]
            self.assertEqual(len(selected), 2)
            self.assertEqual(sum(c.endswith('localhost') for c in selected), 1)
        rc, report, _, _ = self.run_check(efa_stats=stats, pin_ignored=True)
        self.assertNotEqual(rc, 0)
        self.assertEqual((report['status'], report['severity']), ('FAIL', 'RESET'))
        self.assertIn('Negative control failed', self.last_output)
        self.assertEqual(self.last_rdma_calls, [])
        self.assertIsNone(self.last_raw)

    def test_check6_retains_per_domain_logs(self):
        rc, report, _, _ = self.run_check(
            efa_stats='link rdma0/1 rx_drops 0 retrans_timeout_events 0\n')
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        for domain in ('rdma0-rdm', 'rdma1-rdm'):
            for side in ('server', 'client'):
                with self.subTest(domain=domain, side=side):
                    name = f'efa-{domain}-{side}.log'
                    self.assertIn(name, self.last_result_files)
                    self.assertIn('fixture loopback output', self.last_result_files[name])

    def test_check6_retains_byte_counter_snapshots(self):
        rc, report, _, _ = self.run_check(
            efa_stats='link rdma0/1 rx_drops 0 retrans_timeout_events 0\n')
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        for domain in ('rdma0-rdm', 'rdma1-rdm'):
            for phase in ('before', 'after'):
                with self.subTest(domain=domain, phase=phase):
                    name = f'efa-{domain}-{phase}.txt'
                    self.assertIn(name, self.last_result_files)
                    self.assertEqual(self.last_result_files[name],
                                     '/fixture/rdma0/send_bytes:512\n/fixture/rdma0/recv_bytes:256\n')
        self.assertIn('not per-domain or loopback/fault deltas', self.last_output)

    def test_check6_requires_the_expected_domain_count(self):
        rc, report, _, _ = self.run_check(
            efa_stats='link rdma0/1 rx_drops 0 retrans_timeout_events 0\n',
            efa_domains=1)
        self.assertEqual((rc, report['status'], report['severity']), (1, 'FAIL', 'ISOLATE'))
        self.assertIn('EFA domain count mismatch: expected=2, detected=1', self.last_output)
        self.assertEqual(self.last_pin_calls, [])
        self.assertEqual(self.last_rdma_calls, [])
        rc, report, _, _ = self.run_check(
            instance='g7.24xlarge', efa_domains=1,
            efa_stats='link rdma0/1 rx_drops 0 retrans_timeout_events 0\n')
        self.assertEqual((rc, report['status']), (0, 'PASS'))

    def test_owner_severity_maximum_and_existing_consumers(self):
        # Reproduce #1270's published local test plan; all commands are local.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = {'status': 'PASS', 'severity': '', 'overall_status': 'PASS',
                    'overall_severity': '', 'tests': [{'gpu': 0, 'result': 'seed'}]}
            (root / 'check-0-nvidia-smi.json').write_text(json.dumps(seed))
            command = '''source "$1"
log_result "0-nvidia-smi" "FAIL" "Xid 79: GPU fell off the bus" "ISOLATE"
log_result "0-nvidia-smi" "WARN" "Persistence mode disabled" "MONITOR"
log_result "5-nccl-allreduce" "WARN" "Bus bandwidth below threshold"
log_result "5-nccl-allreduce" "PASS" "NCCL all_reduce completed"
log_result "6-efa-loopback" "WARN" "timeout warning" "MONITOR"
log_result "6-efa-loopback" "PASS" "loopback completed"
log_result "6-efa-loopback" "PASS" "loopback completed"
'''
            p = subprocess.run(['bash', '-c', command, 'test', str(SUITE / 'lib/common.sh')],
                               env=dict(os.environ, RESULTS_DIR=tmp, JSON_OUTPUT='1'),
                               text=True, capture_output=True, timeout=10)
            self.assertEqual(p.returncode, 0, p.stderr)
            events = [json.loads(line) for line in p.stdout.splitlines()]
            self.assertEqual(events[-1]['status'], 'PASS')
            records = {p.name: json.loads(p.read_text()) for p in root.glob('check-*.json')}
            r = records['check-0-nvidia-smi.json']
            self.assertEqual((r['status'], r['severity']), ('FAIL', 'ISOLATE'))
            self.assertEqual(r['tests'], seed['tests'])
            self.assertNotIn('overall_status', r)
            self.assertNotIn('overall_severity', r)
            self.assertEqual(records['check-5-nccl-allreduce.json']['status'], 'WARN')
            r = records['check-6-efa-loopback.json']
            self.assertEqual((r['status'], r['severity']), ('WARN', 'MONITOR'))
            self.assertEqual(r['details'], 'timeout warning | loopback completed')
            for remove_fault, status, severity in ((False, 'FAIL', 'ISOLATE'),
                                                   (True, 'WARN', 'MONITOR')):
                if remove_fault:
                    (root / 'check-0-nvidia-smi.json').unlink()
                a = subprocess.run(['python3', str(SUITE / 'lib/aggregate-results.py'),
                                    '--results-dir', tmp], text=True, capture_output=True,
                                   check=True, timeout=10)
                summary = json.loads(a.stdout)
                self.assertEqual((summary['overall_status'], summary['overall_severity']),
                                 (status, severity))
                k = subprocess.run(['python3', str(SUITE / 'kubernetes/determine-severity.py'),
                                    '--results-dir', tmp], text=True, capture_output=True,
                                   check=True, timeout=10)
                self.assertEqual(k.stdout.strip(), f'{status.lower()}:{severity}')

    def test_owner_severity_accumulation_resets_per_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(['bash', '-c', '''source "$1"
log_result "6-efa-loopback" "FAIL" "old fault" "ISOLATE"
init_check "6-efa-loopback"
log_result "6-efa-loopback" "PASS" "new execution"
''', 'test', str(SUITE / 'lib/common.sh')],
                env=dict(os.environ, RESULTS_DIR=tmp, EXPECTED_GPU_COUNT='8', DRY_RUN='0'),
                text=True, capture_output=True, timeout=10)
            self.assertEqual(p.returncode, 0, p.stderr)
            r = json.loads((Path(tmp) / 'check-6-efa-loopback.json').read_text())
            self.assertEqual((r['status'], r['severity'], r['details']),
                             ('PASS', '', 'new execution'))

    def captured_output(self, job=252):
        return (Path(__file__).parent / f'nccl-captured-{job}.txt').read_text()

    def test_captured_correctness_and_provider(self):
        for job in (252, 294):
            with self.subTest(job=job):
                output = self.captured_output(job)
                # Independent reference: both #wrong columns, not the implementation parser.
                rows = [line.split() for line in output.splitlines()
                        if line.split() and line.split()[0].isdigit()]
                self.assertEqual(len(rows), 25)
                self.assertTrue(all(len(row) == 13 and row[8] == row[12] == '0'
                                    for row in rows))
                self.assertIn('# Out of bounds values : 0 OK', output)
                for route in ({}, {'orchestrator': True}, {'wrapper': True}):
                    with self.subTest(route=route):
                        rc, report, _, _ = self.run_check(
                            output=output, orchestrator=route.get('orchestrator', False),
                            wrapper=route.get('wrapper', False))
                        self.assertEqual((rc, report['status']), (0, 'PASS'))
                        self.assertNotIn('EFA provider not confirmed', self.last_output)
                        self.assertIn(f"max busbw={max(float(row[11]) for row in rows):g}",
                                      report['details'])
                        self.assertEqual(self.last_raw, output)

    def test_provider_detection_consumes_large_output(self):
        output = self.captured_output() + ('NCCL INFO fixture padding\n' * 10000)
        rc, report, _, _ = self.run_check(output=output)
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        self.assertNotIn('EFA provider not confirmed', self.last_output)

    def test_missing_or_malformed_correctness_never_passes(self):
        good = self.captured_output()
        lines = good.splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.split() and line.split()[0].isdigit())
        cases = {'empty': '', 'provider_only': PROVIDER,
                 'summary_only': '# Out of bounds values : 0 OK\n',
                 'missing_summary': good.replace('# Out of bounds values : 0 OK\n', ''),
                 'bad_summary': good.replace('values : 0 OK', 'values : N/A OK'),
                 'nonzero_summary': good.replace('values : 0 OK', 'values : 1 FAILED')}
        for column in (8, 12):
            for value in ('1', 'N/A', '-1', '0.0'):
                changed = lines.copy()
                fields = changed[row_index].split()
                fields[column] = value
                changed[row_index] = ' '.join(fields)
                cases[f'wrong_{column}_{value}'] = '\n'.join(changed) + '\n'
            changed = lines.copy()
            fields = changed[row_index].split()
            del fields[column]
            changed[row_index] = ' '.join(fields)
            cases[f'missing_wrong_{column}'] = '\n'.join(changed) + '\n'
        for column, value in ((7, 'nan'), (11, 'inf'), (11, '-1')):
            changed = lines.copy()
            fields = changed[row_index].split()
            fields[column] = value
            changed[row_index] = ' '.join(fields)
            cases[f'bandwidth_{column}_{value}'] = '\n'.join(changed) + '\n'
        for name, output in cases.items():
            for orchestrator in (False, True):
                with self.subTest(case=name, orchestrator=orchestrator):
                    rc, report, _, _ = self.run_check(output=output, orchestrator=orchestrator)
                    self.assertEqual((rc, report['status']), (1, 'FAIL'))
                    self.assertNotIn('[PASS]', self.last_output)
                    self.assertEqual(self.last_raw, output.rstrip('\n') + '\n')

    def test_malformed_size_cannot_hide_result_rows(self):
        lines = self.captured_output().splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.split() and line.split()[0].isdigit())
        # Keep the other 24 rows and completion intact: this is not a row-count test.
        for size in ('8x', 'N/A', '-8', '8.0', '1e1'):
            for wrong in ('0', '1'):
                changed = lines.copy()
                fields = changed[row_index].split()
                fields[0], fields[8] = size, wrong
                changed[row_index] = ' '.join(fields)
                output = '\n'.join(changed) + '\n'
                for route in ({}, {'orchestrator': True}, {'wrapper': True}):
                    with self.subTest(size=size, wrong=wrong, route=route):
                        rc, report, _, _ = self.run_check(
                            output=output, orchestrator=route.get('orchestrator', False),
                            wrapper=route.get('wrapper', False))
                        self.assertEqual((rc, report['status']), (1, 'FAIL'))
                        self.assertNotIn('[PASS]', self.last_output)
                        self.assertEqual(self.last_raw, output)

    def test_missing_and_truncated_columns_cannot_hide_result_rows(self):
        lines = self.captured_output().splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.split() and line.split()[0].isdigit())
        fields = lines[row_index].split()
        cases = {
            'review_invalid_size_missing_count':
                '8x float sum -1 54.23 0.00 0.00 1 53.44 0.00 0.00 0',
            'review_missing_size_count':
                'float sum -1 54.23 0.00 0.00 1 53.44 0.00 0.00 0',
            'review_invalid_size_double':
                '8x 2 double sum -1 54.23 0.00 0.00 1 53.44 0.00 0.00 0',
            'unknown_fragment': 'damaged-result',
            'embedded_log_token': '8x NCCL INFO ' + ' '.join(fields[3:]),
        }
        for column in range(len(fields)):
            cases[f'missing_column_{column}'] = ' '.join(fields[:column] + fields[column + 1:])
        for cut in range(1, len(fields)):
            cases[f'missing_prefix_{cut}'] = ' '.join(fields[cut:])
            cases[f'missing_suffix_{cut}'] = ' '.join(fields[:-cut])
        # Keep all other measured rows and the normal completion. No row-count rule.
        for name, row in cases.items():
            changed = lines.copy()
            changed[row_index] = row
            output = '\n'.join(changed) + '\n'
            for route in ({}, {'orchestrator': True}, {'wrapper': True}):
                with self.subTest(case=name, route=route):
                    rc, report, _, _ = self.run_check(
                        output=output, orchestrator=route.get('orchestrator', False),
                        wrapper=route.get('wrapper', False))
                    self.assertEqual((rc, report['status']), (1, 'FAIL'))
                    self.assertNotIn('[PASS]', self.last_output)
                    self.assertEqual(self.last_raw, output)

    def test_table_context_is_required_and_comments_do_not_end_it(self):
        good = self.captured_output()
        header = next(line for line in good.splitlines() if line.startswith('#') and 'size' in line)
        first_row = next(line for line in good.splitlines()
                         if line.split() and line.split()[0].isdigit())
        cases = {
            'missing_header': good.replace(header + '\n', ''),
            'malformed_header': good.replace(header, '# size count type redop'),
            'comment_then_bad_row': good.replace(first_row, '# interleaved comment\n\ndamaged-result'),
            'repeated_header_then_bad_row': good.replace(first_row, HEADER + 'damaged-result'),
        }
        for name, output in cases.items():
            for route in ({}, {'orchestrator': True}, {'wrapper': True}):
                with self.subTest(case=name, route=route):
                    rc, report, _, _ = self.run_check(
                        output=output, orchestrator=route.get('orchestrator', False),
                        wrapper=route.get('wrapper', False))
                    self.assertEqual((rc, report['status']), (1, 'FAIL'))
                    self.assertEqual(self.last_raw, output)

    def test_nonfinite_numeric_fields_never_pass(self):
        lines = self.captured_output().splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.split() and line.split()[0].isdigit())
        cases = [(column, value) for column in (5, 6, 7, 9, 10, 11)
                 for value in ('1e9999', '9' * 400, 'inf', 'NaN')]
        cases += [(column, '9' * 400) for column in (0, 1, 8, 12)]
        for column, value in cases:
            changed = lines.copy()
            fields = changed[row_index].split()
            fields[column] = value
            changed[row_index] = ' '.join(fields)
            output = '\n'.join(changed) + '\n'
            for route in ({}, {'orchestrator': True}, {'wrapper': True}):
                with self.subTest(column=column, value=value, route=route):
                    rc, report, _, _ = self.run_check(
                        output=output, orchestrator=route.get('orchestrator', False),
                        wrapper=route.get('wrapper', False))
                    self.assertEqual((rc, report['status']), (1, 'FAIL'))
                    self.assertNotIn('[PASS]', self.last_output)
                    self.assertEqual(self.last_raw, output)

    def test_finite_scientific_notation_and_diagnostics_remain_valid(self):
        lines = self.captured_output().splitlines()
        row_index = next(i for i, line in enumerate(lines)
                         if line.split() and line.split()[0].isdigit())
        fields = lines[row_index].split()
        # nccl-tests getFloatStr emits both integer and decimal mantissas.
        for column, value in zip((5, 6, 7, 9, 10, 11),
                                 ('5.423e+01', '0e0', '0E+00', '5E1', '1e-03', '2E-03')):
            fields[column] = value
        lines[row_index] = ' '.join(fields)
        lines.insert(row_index + 1, 'node:123:456 [0] NCCL INFO interleaved diagnostic')
        lines.insert(row_index + 2, 'NCCL INFO diagnostic a b c d e f g h i j')
        lines.insert(row_index + 3, '# (B) (elements) (us) (GB/s) (GB/s)')
        lines.insert(row_index + 4, '')
        lines.insert(row_index + 5, HEADER.rstrip('\n'))
        # Non-table prologue/epilogue is not parsed as a result by column count.
        lines.insert(0, '1 launcher diagnostic outside the result table')
        lines.append('2 launcher diagnostic after completion')
        output = '\n'.join(lines) + '\n'
        for route in ({}, {'orchestrator': True}, {'wrapper': True}):
            with self.subTest(route=route):
                rc, report, _, _ = self.run_check(
                    output=output, orchestrator=route.get('orchestrator', False),
                    wrapper=route.get('wrapper', False))
                self.assertEqual((rc, report['status']), (0, 'PASS'))
                self.assertIn('max busbw=39.53', report['details'])
                self.assertNotIn('EFA provider not confirmed', self.last_output)
                self.assertEqual(self.last_raw, output)

    def test_provider_absence_still_warns(self):
        output = '\n'.join(line for line in self.captured_output().splitlines()
                           if 'Selected provider' not in line) + '\n'
        for provider in ('', 'Selected Provider is efa_fake\n',
                         'Selected Provider is efabric\n'):
            with self.subTest(provider=provider):
                rc, _, _, _ = self.run_check(output=provider + output)
                self.assertEqual(rc, 0)
                self.assertIn('EFA provider not confirmed', self.last_output)

    def test_nonzero_execution_and_timeout_remain_failures(self):
        for exit_code in (1, 124, 127, 137):
            with self.subTest(exit_code=exit_code):
                rc, report, _, _ = self.run_check(output=self.captured_output(),
                                                 exit_code=exit_code)
                self.assertEqual((rc, report['status']), (1, 'FAIL'))
                self.assertEqual(self.last_raw, self.captured_output())

    def test_verbose_provider_output_does_not_fail_on_sigpipe(self):
        output = PROVIDER + ('NCCL INFO channel initialized\n' * 40000) + self.captured_output()
        rc, report, _, _ = self.run_check(output=output)
        self.assertEqual((rc, report['status']), (0, 'PASS'))

    def test_verbose_error_keeps_isolate_severity(self):
        output = 'NCCL WARN unhandled system error\n' + ('NCCL INFO teardown\n' * 40000)
        rc, report, _, _ = self.run_check(output=output, exit_code=1)
        self.assertEqual((rc, report['status'], report['severity']), (1, 'FAIL', 'ISOLATE'))

    def test_container_binary_and_g7_rank_mapping(self):
        rc, report, calls, _ = self.run_check()
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        args, = calls
        self.assertIn('/opt/nccl-tests/build/all_reduce_perf', args)
        self.assertIn('--ntasks=2', args)
        self.assertIn('--nodes=2', args)
        self.assertIn('--mpi=pmix', args)
        self.assertEqual(args[args.index('-g') + 1], '8')

    def test_explicit_type_survives_orchestrator_and_child(self):
        rc, report, calls, detection = self.run_check(imds='', orchestrator=True)
        self.assertEqual((rc, report['instance_type']), (0, 'g7.48xlarge'))
        self.assertEqual(calls[0][calls[0].index('-g') + 1], '8')
        self.assertFalse(detection)

    def test_dmi_without_imds_or_override(self):
        rc, report, calls, detection = self.run_check(instance='', imds='', dmi='g7.48xlarge', orchestrator=True)
        self.assertEqual((rc, report['instance_type']), (0, 'g7.48xlarge'))
        self.assertEqual(calls[0][calls[0].index('-g') + 1], '8')
        self.assertFalse(detection)

    def test_imds_fallback(self):
        rc, report, calls, detection = self.run_check(instance='', dmi='Not an EC2 type')
        self.assertEqual((rc, report['instance_type']), (0, 'g7.48xlarge'))
        self.assertEqual(calls[0][calls[0].index('-g') + 1], '8')
        self.assertTrue(detection)

    def test_unknown_profile_never_launches_zero_gpus(self):
        rc, report, calls, _ = self.run_check(instance='unknown.test', imds='unknown.test')
        self.assertNotEqual(rc, 0)
        self.assertEqual(report['status'], 'FAIL')
        self.assertEqual(calls, [])

    def test_unavailable_metadata_never_guesses_eight_gpus(self):
        rc, report, calls, _ = self.run_check(instance='', imds='')
        self.assertNotEqual(rc, 0)
        self.assertEqual(report['status'], 'FAIL')
        self.assertEqual(calls, [])

    def test_isolation_launches_share_container_binary(self):
        rc, _, calls, _ = self.run_check(instance='p4d.24xlarge', isolation=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        for args in calls:
            self.assertIn('/opt/nccl-tests/build/all_reduce_perf', args)
            self.assertEqual(args[args.index('-g') + 1], '8')
            self.assertIn('--ntasks=2', args)

    def test_container_override_is_one_quoted_argument(self):
        binary = '/custom nccl/build/all_reduce_perf'
        rc, _, calls, _ = self.run_check(instance='p4d.24xlarge', binary=binary, isolation=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        for args in calls:
            self.assertIn(binary, args)

    def test_long_help_keeps_container_detection_and_mpi_override(self):
        rc, _, calls, _ = self.run_check(long_help=True, mpi='pmix_v4')
        self.assertEqual(rc, 0)
        self.assertIn('/opt/nccl-tests/build/all_reduce_perf', calls[0])
        self.assertIn('--mpi=pmix_v4', calls[0])

    def test_local_path_fallback_is_retained(self):
        rc, _, calls, _ = self.run_check(instance='p4d.24xlarge', local=True, isolation=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        for args in calls:
            self.assertIn('all_reduce_perf', args)
            self.assertFalse(any(a.startswith('--container-image') for a in args))

    def test_local_override(self):
        rc, _, calls, _ = self.run_check(instance='p4d.24xlarge', local=True, binary='custom_all_reduce_perf', isolation=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        for args in calls:
            self.assertIn('custom_all_reduce_perf', args)

    def test_wrapper_uses_check5_default_and_preserves_image_override(self):
        default = ('docker://public.ecr.aws#hpc-cloud/nccl-tests:'
                   'cuda13.0.2-efa1.48.0-ofiv1.19.0-ncclv2.30.4-1-testsv2.18.3')
        for container in (None, '', '/staged image/native-sm120.sqsh'):
            with self.subTest(container=container):
                rc, report, calls, _ = self.run_check(wrapper=True, container=container)
                self.assertEqual((rc, report['status']), (0, 'PASS'))
                args, = calls
                self.assertIn('--container-image=' + (container or default), args)
                self.assertIn('/opt/nccl-tests/build/all_reduce_perf', args)
                self.assertIn('--ntasks=2', args)
                self.assertEqual(args[args.index('-g') + 1], '8')

    def test_nvlink_split_is_node_local_and_scoped_to_subtest(self):
        for local in (False, True):
            with self.subTest(local=local):
                rc, _, calls, _ = self.run_check(instance='p4d.24xlarge', local=local,
                                                  isolation=True, nodes='4')
                self.assertEqual(rc, 0)
                self.assertEqual(len(calls), 3)
                nvlink, efa, main = calls
                binary = 'all_reduce_perf' if local else '/opt/nccl-tests/build/all_reduce_perf'
                self.assertEqual(nvlink[nvlink.index('env'):nvlink.index(binary)],
                                 ['env', 'NCCL_TESTS_SPLIT_MASK=0xffffffff',
                                  'NCCL_P2P_LEVEL=NVL', 'NCCL_NET=Socket'])
                for args in calls:
                    self.assertIn('--nodes=4', args)
                    self.assertIn('--ntasks=4', args)
                    self.assertIn('--ntasks-per-node=1', args)
                    self.assertIn('--mpi=pmix', args)
                    self.assertEqual(args[args.index('-g') + 1], '8')
                for args in (efa, main):
                    self.assertFalse(any('NCCL_TESTS_SPLIT' in arg for arg in args))

    def test_non_nvlink_profiles_skip_only_nvlink_subtest(self):
        for instance in ('g7.48xlarge', 'g6.48xlarge'):
            with self.subTest(instance=instance):
                rc, _, calls, _ = self.run_check(instance=instance, isolation=True)
                self.assertEqual(rc, 0)
                efa, main = calls
                self.assertIn('256M', efa)
                self.assertIn('128M', main)
                for args in calls:
                    self.assertFalse(any('NCCL_TESTS_SPLIT' in arg for arg in args))
                    self.assertIn('/opt/nccl-tests/build/all_reduce_perf', args)

    def test_missing_binary_is_not_a_pass(self):
        rc, report, _, _ = self.run_check(exit_code=127)
        self.assertNotEqual(rc, 0)
        self.assertEqual(report['status'], 'FAIL')

    def test_one_node_still_skips(self):
        rc, report, calls, _ = self.run_check(nodes='1')
        self.assertEqual((rc, report['status'], calls), (0, 'SKIP', []))

    def test_existing_profiles_and_exact_matching(self):
        for instance, expected in [('p4d.24xlarge', '8|4|true|efa'),
                                   ('p5en.48xlarge', '8|16|true|efa'),
                                   ('p6-b200.48xlarge', '8|8|true|efa'),
                                   ('p7-verarubin.88xlarge', '4|2|true|efa'),
                                   ('p7n-verarubin.88xlarge', '4|10|true|efa'),
                                   ('g7.24xlarge', '4|1|false|efa'),
                                   ('g7.48xlarge', '8|2|false|efa'),
                                   ('g7e.48xlarge', '8|4|false|efa'),
                                   ('g7x48xlarge', '0|0|false|efa')]:
            with self.subTest(instance=instance):
                p = subprocess.run(
                    ['bash', '-c', 'curl() { return 1; }; ec2-metadata() { return 1; }; '
                     'source "$1"; load_instance_profile; '
                     'printf "%s|%s|%s|%s" "$EXPECTED_GPU_COUNT" "$EXPECTED_EFA_COUNT" '
                     '"$NVLINK_EXPECTED" "$EFA_PROVIDER"', 'profile-test',
                     str(SUITE / 'lib/common.sh')],
                    env=dict(os.environ, INSTANCE_TYPE=instance),
                    text=True, capture_output=True, timeout=10)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout, expected)

    def test_sibling_gpu_check_rejects_missing_g7_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Stop before kernel-log reads: seven fixture GPUs must fail count validation.
            for name, body in {
                'nvidia-smi': 'printf "fixture GPU\\n%.0s" {1..7}',
                'curl': 'exit 1',
                'ec2-metadata': 'exit 1',
                'journalctl': 'exit 0',
                'dmesg': 'exit 0',
                'cat': 'if [[ "$1" = /sys/devices/virtual/dmi/id/product_name ]]; then exit 1; else exec /bin/cat "$@"; fi',
            }.items():
                p = root / name
                p.write_text('#!/bin/bash\n' + body + '\n')
                p.chmod(0o755)
            p = subprocess.run(['bash', str(SUITE / 'checks/0-nvidia-smi-check.sh')],
                               env=dict(os.environ, PATH=f'{root}:/usr/bin:/bin',
                                        INSTANCE_TYPE='g7.48xlarge', DRY_RUN='0',
                                        RESULTS_DIR=str(root / 'results')),
                               text=True, capture_output=True, timeout=10)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('GPU count mismatch: expected=8, detected=7', p.stdout)

    def test_g7e_dmi_preserves_eight_gpu_launch(self):
        rc, report, calls, imds_called = self.run_check(
            instance='', dmi='g7e.48xlarge', orchestrator=True)
        self.assertEqual((rc, report['status']), (0, 'PASS'))
        self.assertEqual(report['instance_type'], 'g7e.48xlarge')
        self.assertFalse(imds_called)
        self.assertIn('--ntasks=2', calls[-1])
        self.assertEqual(calls[-1][calls[-1].index('-g') + 1], '8')

    def test_assigned_efa_profile_and_invalid_contract(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('INSTANCE_', 'HEALTHCHECK_', 'EXPECTED_'))}
        for count in ('1', '2', '4', '0', '5', '-1', '02', '', '2;id'):
            with self.subTest(count=count):
                result = subprocess.run(
                    ['bash', '-c', 'source "$1"; load_instance_profile; '
                     'printf "%s|%s|%s" "$EXPECTED_GPU_COUNT" "$EXPECTED_EFA_COUNT" "$NVLINK_EXPECTED"',
                     '_', str(SUITE / 'lib/common.sh')],
                    env=dict(env, INSTANCE_TYPE='g7e.48xlarge', HEALTHCHECK_EXPECTED_EFA_COUNT=count),
                    text=True, capture_output=True, timeout=10)
                if count in ('1', '2', '4'):
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, f'8|{count}|false')
                else:
                    self.assertNotEqual(result.returncode, 0)
        for entry in ('gpu-healthcheck.sh', 'checks/2-efa-enumeration.sh'):
            with tempfile.TemporaryDirectory() as temporary:
                args = ['--check', '2', '--dry-run'] if '/' not in entry else ['--dry-run']
                result = subprocess.run(['bash', str(SUITE / entry), *args],
                    env=dict(env, INSTANCE_TYPE='g7e.48xlarge', HEALTHCHECK_EXPECTED_EFA_COUNT='0',
                             RESULTS_DIR=temporary), text=True, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('[PASS]', result.stdout)

    def run_efa_check(self, *, instance='g7e.48xlarge', expected='2', bound=2,
                      rdma=2, uverbs=2, domains=2, assigned=True):
        # Reuse the Check 2 command fixture, not hardware. Relocate read-only
        # inventory paths, including optional GDRCopy, to keep execution CPU-only.
        import shutil
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'checks').mkdir()
            shutil.copytree(SUITE / 'lib', root / 'lib')
            shutil.copyfile(SUITE / 'instance-profiles.conf', root / 'instance-profiles.conf')
            devices = root / 'infiniband'
            if uverbs:
                devices.mkdir()
                for i in range(uverbs):
                    (devices / f'uverbs{i}').touch()
            sysfs = root / 'sysfs'
            sysfs.mkdir()
            for i in range(2):
                (sysfs / f'rdma{i}').mkdir()
            script = (SUITE / 'checks/2-efa-enumeration.sh').read_text()
            script = script.replace('/dev/infiniband', str(devices)).replace(
                '/sys/class/infiniband', str(sysfs)).replace(
                '/opt/gdrcopy', str(root / 'no-gdrcopy'))
            (root / 'checks/check.sh').write_text(script)
            binary = root / 'bin'
            binary.mkdir()
            programs = {
                'lspci': 'if [[ $1 == -Dk ]]; then for ((i=0; i<' + str(bound) + '; i++)); do printf "Kernel driver in use: efa\\n"; done; else printf "EFA device\\nEFA device\\n"; fi',
                'ibv_devices': 'printf "device node GUID\\n----------------\\n"; for ((i=0; i<' + str(rdma) + '; i++)); do printf "rdma%s guid\\n" "$i"; done',
                'fi_info': ('printf "provider: efa\\n"; for ((i=0; i<' + str(domains) + '; i++)); do printf "domain: rdma%s-rdm\\ndomain: rdma%s-dgrm\\n" "$i" "$i"; done') if domains else 'exit 1',
                'lsmod': 'printf "efa 1\\nib_uverbs 1\\nib_core 1\\n"',
            }
            for name, body in programs.items():
                path = binary / name
                path.write_text('#!/bin/bash\n' + body + '\n')
                path.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('INSTANCE_', 'HEALTHCHECK_', 'EXPECTED_', 'DRY_RUN'))}
            env.update(PATH=f'{binary}:/usr/bin:/bin', INSTANCE_TYPE=instance,
                       RESULTS_DIR=str(root / 'results'))
            if assigned:
                env['HEALTHCHECK_EXPECTED_EFA_COUNT'] = expected
            result = subprocess.run(['bash', str(root / 'checks/check.sh')], env=env,
                                    text=True, capture_output=True, timeout=10)
            self.last_output = result.stdout + result.stderr
            report_path = root / 'results/check-2-efa-enumeration.json'
            report = json.loads(report_path.read_text()) if report_path.exists() else {}
            return result.returncode, report

    def test_efa_assignment_detects_unbound_and_missing_provider(self):
        for bound, rdma, uverbs, domains, assigned, mismatch in (
                (2, 2, 2, 2, True, None),
                (1, 2, 2, 2, True, 'driver-bound'),
                (2, 1, 2, 2, True, 'RDMA'),
                (2, 2, 0, 2, True, 'uverbs'),
                (2, 2, 2, 1, True, 'provider-domains'),
                (2, 2, 2, 0, True, 'provider-domains'),
                (2, 2, 2, 2, False, 'PCI device')):
            with self.subTest(bound=bound, rdma=rdma, uverbs=uverbs,
                              domains=domains, assigned=assigned):
                rc, report = self.run_efa_check(bound=bound, rdma=rdma, uverbs=uverbs,
                                                domains=domains, assigned=assigned)
                self.assertEqual(rc != 0, mismatch is not None, self.last_output)
                if mismatch:
                    self.assertEqual((report['status'], report['severity']), ('FAIL', 'ISOLATE'))
                    self.assertIn(f'EFA {mismatch} count mismatch:', self.last_output)
                else:
                    # The host's memlock may cause WARN: never erase that advisory.
                    self.assertIn(report['status'], ('PASS', 'WARN'))
        for count in ('0', '5', '-1', '02', '', '2;id'):
            with self.subTest(invalid_count=count):
                rc, report = self.run_efa_check(expected=count)
                self.assertNotEqual(rc, 0)
                self.assertEqual(report, {})
                self.assertIn('must be positive and at most profile capacity 4', self.last_output)
                self.assertNotIn('[PASS]', self.last_output)

    def test_efa_unassigned_g7_retains_warnings_without_strict_gate(self):
        rc, report = self.run_efa_check(instance='g7.48xlarge', assigned=False,
                                      bound=1, rdma=1, uverbs=0, domains=0)
        self.assertEqual(rc, 0, self.last_output)
        self.assertEqual(report['status'], 'WARN')
        self.assertNotEqual(report['severity'], 'ISOLATE')
        self.assertIn('RDMA device count mismatch: ibv_devices=1', self.last_output)
        self.assertIn('fi_info did not confirm EFA provider', self.last_output)
        self.assertIn('infiniband directory not found', self.last_output)
        self.assertNotIn('[FAIL]', self.last_output)

    def test_g7e_profile_and_kubernetes_copy(self):
        expected = 'g7e.48xlarge|8|4|false|efa'
        self.assertIn(expected, (SUITE / 'instance-profiles.conf').read_text().splitlines())
        self.assertIn(expected, (SUITE / 'kubernetes/manifests/01-configmap.yaml').read_text())

    def test_g7_profile_and_kubernetes_copy(self):
        for expected in ('g7.48xlarge|8|2|false|efa', 'g7.24xlarge|4|1|false|efa'):
            with self.subTest(profile=expected):
                self.assertIn(expected, (SUITE / 'instance-profiles.conf').read_text().splitlines())
                self.assertIn(expected, (SUITE / 'kubernetes/manifests/01-configmap.yaml').read_text())

    def test_p7_verarubin_profiles_and_kubernetes_copy(self):
        configmap = [line.strip() for line in
                     (SUITE / 'kubernetes/manifests/01-configmap.yaml').read_text().splitlines()]
        for expected in ('p7-verarubin.88xlarge|4|2|true|efa',
                         'p7n-verarubin.88xlarge|4|10|true|efa'):
            with self.subTest(profile=expected):
                self.assertIn(expected, (SUITE / 'instance-profiles.conf').read_text().splitlines())
                self.assertIn(expected, configmap)

    def test_agent_leaves_a_node_in_quarantine_before_dcgm_l4(self):
        # Text checks only: whether Kubernetes deletes the pod is not tested here.
        agent = (SUITE / 'kubernetes/manifests/03-daemonset-agent.yaml').read_text()
        job = (SUITE / 'kubernetes/manifests/05-job-quarantine.yaml').read_text()
        self.assertRegex(agent, r'- key: gpu-healthcheck\.aws-samples\.io/mode\n\s+operator: NotIn\n'
                                r'\s+values: \["quarantine"\]\n')
        mark = job.index('\\"${LABEL_PREFIX}/mode\\": \\"quarantine\\"')
        clear = job.index('\\"${LABEL_PREFIX}/quarantine-result\\": null')
        wait = job.index('--field-selector "spec.nodeName=${NODE}"')
        self.assertLess(max(mark, clear), wait)
        self.assertLess(wait, job.index('--check 4'))


class TopologyFabricTests(unittest.TestCase):
    """Check 3 fabric step, with all GPU and process commands mocked.

    The topology matrix and every fabric line other than
    ``Completed, Success`` are synthetic, not captured output.
    """

    # systemctl in the Ubuntu 24.04 based image with the host PID namespace:
    # the binary is there, systemd is not. Modeled on what that image returned
    # for the commands the checks use.
    NO_SYSTEMD = '''case "$1" in
--version) exit 0;;
list-unit-files) echo "0 unit files listed."; exit 1;;
*) echo "Running in chroot, ignoring command '$1'" >&2;;
esac'''
    # A reachable systemd whose Fabric Manager unit is installed and inactive.
    INACTIVE_UNIT = '''case "$1" in
--version) exit 0;;
show) echo "Version=255";;
list-unit-files) echo "nvidia-fabricmanager.service enabled enabled";;
is-active) echo inactive; exit 3;;
*) exit 1;;
esac'''

    def run_check(self, instance, gpus, fabric, systemctl=NO_SYSTEMD, pgrep='exit 1',
                  nvlink_errors=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'topo.txt').write_text(
                '\t' + '\t'.join(f'GPU{i}' for i in range(gpus)) + '\n' + ''.join(
                    f'GPU{i}\t' + '\t'.join(' X ' if i == j else 'NV4' for j in range(gpus)) + '\n'
                    for i in range(gpus)))
            if fabric is None:
                query = 'echo \'Field "fabric.state" is not a valid field to query.\'; exit 2'
            else:
                (root / 'fabric.txt').write_text(fabric)
                query = 'exec /bin/cat "$TEST_ROOT/fabric.txt"'
            if nvlink_errors is not None:
                (root / 'nvlink-errors.txt').write_text(nvlink_errors)
            commands = {
                'nvidia-smi': '''case "$*" in
"topo -m") exec /bin/cat "$TEST_ROOT/topo.txt";;
"--query-gpu=index,fabric.state,fabric.status --format=csv,noheader") ''' + query + ''';;
"nvlink -e") [ -f "$TEST_ROOT/nvlink-errors.txt" ] || exit 91; exec /bin/cat "$TEST_ROOT/nvlink-errors.txt";;
*) exit 91;;
esac''',
                'systemctl': systemctl,
                'pgrep': pgrep,
                'curl': 'exit 92',
                'ec2-metadata': 'exit 92',
            }
            for name, body in commands.items():
                executable = root / name
                executable.write_text('#!/bin/sh\n' + body + '\n')
                executable.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('SLURM_', 'EXPECTED_', 'INSTANCE_', 'HEALTHCHECK_',
                                        'DRY_RUN', 'NVLINK_'))}
            env.update(PATH=f'{root}:/usr/bin:/bin', INSTANCE_TYPE=instance,
                       TEST_ROOT=str(root), RESULTS_DIR=str(root / 'results'), VERBOSE='1')
            result = subprocess.run(['bash', str(SUITE / 'checks/3-topology-check.sh')],
                                    env=env, text=True, capture_output=True, timeout=20)
            self.last_output = result.stdout + result.stderr
            saved = root / 'results/fabric-state.txt'
            self.last_fabric = saved.read_text() if saved.exists() else None
            report = json.loads((root / 'results/check-3-topology-check.json').read_text())
            return result.returncode, report

    def test_verarubin_passes_without_fabric_manager_when_gpus_are_registered(self):
        fabric = ''.join(f'{i}, Completed, Success\n' for i in range(4))
        for instance in ('p7-verarubin.88xlarge', 'p7n-verarubin.88xlarge'):
            with self.subTest(instance=instance):
                rc, report = self.run_check(instance, 4, fabric)
                self.assertEqual((rc, report['status']), (0, 'PASS'), self.last_output)
                self.assertEqual(self.last_fabric, fabric)
                self.assertNotIn('nvidia-fabricmanager', self.last_output)

    def test_verarubin_fails_unless_every_gpu_is_registered(self):
        good = ['0, Completed, Success\n', '1, Completed, Success\n',
                '2, Completed, Success\n', '3, Completed, Success\n']
        cases = {
            'state': (good[:2] + ['2, In Progress, Success\n'] + good[3:], 3, 4),
            'status': (good[:2] + ['2, Completed, Failure\n'] + good[3:], 3, 4),
            'missing line': (good[:3], 3, 3),
            'repeated line': (good[:1] * 4, 1, 4),
            'index outside the profile': (good[:3] + ['4, Completed, Success\n'], 3, 4),
            'not an index': (good[:3] + ['GPU3, Completed, Success\n'], 3, 4),
            'additional line': (good + ['3, In Progress, Success\n'], 4, 5),
            'no output': ([], 0, 0),
        }
        for name, (lines, registered, count) in cases.items():
            with self.subTest(case=name):
                rc, report = self.run_check('p7n-verarubin.88xlarge', 4, ''.join(lines))
                self.assertNotEqual(rc, 0)
                self.assertEqual((report['status'], report['severity']), ('FAIL', 'RESET'))
                self.assertIn(f'{registered} of 4 GPUs registered with the NVLink fabric '
                              f'(state Completed, status Success) in {count} line(s)',
                              self.last_output)

    def test_verarubin_fails_when_the_fabric_query_fails(self):
        rc, report = self.run_check('p7n-verarubin.88xlarge', 4, None)
        self.assertNotEqual(rc, 0)
        self.assertEqual((report['status'], report['severity']), ('FAIL', 'RESET'))
        self.assertIn('nvidia-smi fabric state query failed', self.last_output)
        # The saved file holds this run's output, not an earlier good one.
        self.assertIn('not a valid field', self.last_fabric or '')

    # Field names and layout of "nvidia-smi nvlink -e" on a Rubin GPU (driver
    # 620.70.10), shortened to two links. The values are synthetic.
    RUBIN_COUNTERS = ('Malformed packet Errors', 'Buffer overrun Errors', 'Rx Errors',
                      'Rx remote Errors', 'Rx General Errors', 'Local link integrity Errors',
                      'Link recovery successful events', 'Link recovery failed events',
                      'Total link recovery events', 'Effective Errors', 'Symbol Errors')

    def rubin_nvlink_errors(self, links=2, drop=(), **nonzero):
        """nonzero maps a counter name with "_" for " " to its value on link 0."""
        values = {name.replace('_', ' '): value for name, value in nonzero.items()}
        lines = ['GPU 0: NVIDIA VR NVL72 (UUID: GPU-00000000-0000-0000-0000-000000000000)']
        for link in range(links):
            fields = [('Tx packets', 114548124412), ('Rx bytes', 14668377607162)]
            fields += [(name, 0) for name in self.RUBIN_COUNTERS[:6]]
            fields += [('Tx discards', 0)]
            fields += [(name, 0) for name in self.RUBIN_COUNTERS[6:10]]
            fields += [('Effective BER', '15e-255'), (self.RUBIN_COUNTERS[10], 0),
                       ('Symbol BER', '15e-255'), ('FEC Errors - 0', 6980403273254),
                       ('FEC Errors - 1', 4323643), ('FEC Errors - 2', 15),
                       ('Raw BER Lane 0', 1803), ('Raw Errors Lane 0', 1287308),
                       ('PLR Xmit Blocks', 3490000000000), ('PLR Xmit Retry Blocks', 0)]
            for name, value in fields:
                if name in drop:
                    continue
                if link == 0:
                    value = values.get(name, value)
                lines.append(f'\t Link {link}: {name}: {value}')
        return '\n'.join(lines) + '\n'

    def run_rubin(self, nvlink_errors, instance='p7n-verarubin.88xlarge'):
        fabric = ''.join(f'{i}, Completed, Success\n' for i in range(4))
        return self.run_check(instance, 4, fabric, nvlink_errors=nvlink_errors)

    def test_verarubin_reads_the_nvlink5_error_counters(self):
        # Corrected FEC bins, bit error rates, raw errors and PLR blocks are
        # non-zero on healthy links and must not be reported.
        rc, report = self.run_rubin(self.rubin_nvlink_errors())
        self.assertEqual((rc, report['status']), (0, 'PASS'), self.last_output)
        self.assertIn('No NVLink errors detected: 11 counters on 2 link(s) of 1 GPU(s)',
                      self.last_output)
        self.assertNotIn('syntax error', self.last_output)
        self.assertNotIn('NVLink errors detected across', self.last_output)

    def test_verarubin_warns_on_each_nvlink5_error_counter(self):
        for name in self.RUBIN_COUNTERS:
            with self.subTest(counter=name):
                rc, report = self.run_rubin(self.rubin_nvlink_errors(**{name.replace(' ', '_'): 3}))
                self.assertEqual((rc, report['status'], report['severity']), (0, 'WARN', 'MONITOR'),
                                 self.last_output)
                self.assertIn(f'NVLink errors detected across 2 link(s): 3 {name}',
                              self.last_output)

    def test_verarubin_ignores_counters_that_dcgm_does_not_watch(self):
        self.run_rubin(self.rubin_nvlink_errors(Tx_discards=5, PLR_Xmit_Retry_Blocks=7))
        self.assertIn('No NVLink errors detected', self.last_output)

    def test_verarubin_does_not_report_no_errors_when_counters_are_missing(self):
        cases = {
            'one counter missing': (self.rubin_nvlink_errors(drop=('Rx Errors',)),
                                    'GPU 0 lacks 2 of 22 counter values (first: Link 0 Rx Errors)'),
            'legacy field names': ('GPU 0: X\n\t Link 0: Replay Errors: 0\n'
                                   '\t Link 0: Recovery Errors: 0\n\t Link 0: CRC Errors: 0\n',
                                   'GPU 0 lacks 11 of 11 counter values '
                                   '(first: Link 0 Malformed packet Errors)'),
            'no output': ('', 'no GPU line in the nvidia-smi nvlink -e output'),
        }
        for name, (text, missing) in cases.items():
            with self.subTest(case=name):
                rc, report = self.run_rubin(text)
                self.assertEqual((rc, report['status'], report['severity']), (0, 'WARN', 'MONITOR'),
                                 self.last_output)
                self.assertIn(f'NVLink error counters not fully evaluated: {missing}', self.last_output)
                self.assertNotIn('No NVLink errors detected', self.last_output)
                self.assertNotIn('syntax error', self.last_output)

    def test_verarubin_warns_when_one_link_lacks_a_counter(self):
        rc, report = self.run_rubin(
            self.rubin_nvlink_errors().replace('\t Link 1: Rx Errors: 0\n', ''))
        self.assertEqual((rc, report['status'], report['severity']), (0, 'WARN', 'MONITOR'),
                         self.last_output)
        self.assertIn('NVLink error counters not fully evaluated: '
                      'GPU 0 lacks 1 of 22 counter values (first: Link 1 Rx Errors)', self.last_output)
        self.assertNotIn('No NVLink errors detected', self.last_output)

    def test_verarubin_warns_when_a_gpu_has_no_link_lines(self):
        # Layout of a GPU that needs a reset: its header line and no link lines.
        text = self.rubin_nvlink_errors() + (
            'GPU 1: NVIDIA VR NVL72 (UUID: GPU-00000000-0000-0000-0000-000000000001)\n'
            'Unable to get MIG Mode\n')
        rc, report = self.run_rubin(text)
        self.assertEqual((rc, report['status'], report['severity']), (0, 'WARN', 'MONITOR'),
                         self.last_output)
        self.assertIn('NVLink error counters not fully evaluated: GPU 1 has no link lines',
                      self.last_output)
        self.assertNotIn('No NVLink errors detected', self.last_output)

    def test_verarubin_names_a_nonzero_counter_when_another_is_missing(self):
        rc, report = self.run_rubin(self.rubin_nvlink_errors(drop=('Symbol Errors',), Rx_Errors=3))
        self.assertEqual((rc, report['status'], report['severity']), (0, 'WARN', 'MONITOR'),
                         self.last_output)
        self.assertIn('NVLink errors detected across 2 link(s): 3 Rx Errors; '
                      'NVLink error counters not fully evaluated: '
                      'GPU 0 lacks 2 of 22 counter values (first: Link 0 Symbol Errors)',
                      self.last_output)

    def test_other_nvlink_types_keep_the_legacy_error_counters(self):
        fabric = ''.join(f'{i}, Completed, Success\n' for i in range(8))
        legacy = 'GPU 0: X\n\t Link 0: Replay Errors: 2\n\t Link 0: Recovery Errors: 0\n\t Link 0: CRC Errors: 0\n'
        self.run_check('p5.48xlarge', 8, fabric, pgrep='echo 4242', nvlink_errors=legacy)
        self.assertIn('NVLink errors detected: 2 replay, 0 recovery, 0 CRC errors across links',
                      self.last_output)

    def test_other_nvlink_types_still_fail_without_a_fabric_manager_process(self):
        # systemctl without systemd must not turn the process check into a skip.
        fabric = ''.join(f'{i}, Completed, Success\n' for i in range(8))
        rc, report = self.run_check('p5.48xlarge', 8, fabric)
        self.assertNotEqual(rc, 0)
        self.assertEqual((report['status'], report['severity']), ('FAIL', 'RESET'))
        self.assertIn('nvidia-fabricmanager process not detected', self.last_output)
        self.assertIsNone(self.last_fabric)

    def test_other_nvlink_types_still_use_the_systemd_unit_when_systemd_answers(self):
        fabric = ''.join(f'{i}, Completed, Success\n' for i in range(8))
        rc, report = self.run_check('p5.48xlarge', 8, fabric,
                                    systemctl=self.INACTIVE_UNIT, pgrep='echo 4242')
        self.assertNotEqual(rc, 0)
        self.assertEqual((report['status'], report['severity']), ('FAIL', 'RESET'))
        self.assertIn('nvidia-fabricmanager service is not running (status: inactive)',
                      self.last_output)


if __name__ == '__main__':
    unittest.main()
