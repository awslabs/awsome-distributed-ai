"""What benchmark.py and ramp.py record and refuse."""
import argparse
import asyncio
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import httpx
import benchmark
from benchmark import run_rate, stream_request
from scoring import gap_data_available
from test_lab import StreamHandler


class OpenAIStreamHandler(BaseHTTPRequestHandler):
    """A vLLM-like /v1/completions stream: per-chunk usage, a final usage-only chunk with cached tokens."""
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        OpenAIStreamHandler.seen.append((self.path, body, self.headers.get('X-Request-Id')))
        name = 'cmpl-' + (self.headers.get('X-Request-Id') or body.get('request_id') or 'random')
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        n = body['max_tokens']
        for count, finish in ((1, None), (n, 'length')):
            chunk = {'id': name, 'object': 'text_completion', 'choices': [{'index': 0, 'text': 'w' * count, 'finish_reason': finish}],
                     'usage': {'prompt_tokens': len(body['prompt']), 'completion_tokens': count, 'total_tokens': count + 1}}
            self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.flush()
            time.sleep(.01)
        usage = {'prompt_tokens': len(body['prompt']), 'completion_tokens': n, 'prompt_tokens_details': {'cached_tokens': 3}}
        final = {'id': name, 'choices': [], 'usage': usage}
        self.wfile.write(('data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n').encode())


def serve(handler, fn):
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        return asyncio.run(fn(f'http://127.0.0.1:{server.server_port}'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class OpenAIApiTests(unittest.TestCase):
    def setUp(self):
        OpenAIStreamHandler.seen = []

    def call(self, rid='run-task-0-t0', **kw):
        async def fn(url):
            async with httpx.AsyncClient(trust_env=False) as client:
                return await stream_request(client, url, [5, 6], 4, 2, rid, api='openai', model='served', **kw)
        return serve(OpenAIStreamHandler, fn)

    def test_the_rid_goes_in_the_header_and_the_body_of_a_token_id_completion(self):
        result = self.call()
        path, body, header = OpenAIStreamHandler.seen[0]
        self.assertEqual(path, '/v1/completions')
        self.assertEqual((body['request_id'], header), ('run-task-0-t0', 'run-task-0-t0'))
        self.assertEqual((body['prompt'], body['max_tokens'], body['model'], body['ignore_eos']), ([5, 6], 4, 'served', True))
        self.assertEqual(body['stream_options'], {'include_usage': True, 'continuous_usage_stats': True})
        self.assertTrue(result['ok'], result)

    def test_usage_counts_make_the_same_chunks_cached_tokens_and_engine_name_as_sglang(self):
        result = self.call()
        self.assertEqual([c['n'] for c in result['chunks']], [1, 3])
        self.assertEqual((result['output_tokens'], result['cached_tokens']), (4, 3))
        self.assertEqual(result['engine_request_id'], 'run-task-0-t0')
        self.assertEqual(result['text'], 'w' + 'wwww')
        self.assertLessEqual(result['first_token_unix_s'], result['end_unix_s'])

    def test_a_short_stream_is_a_failed_call(self):
        async def fn(url):
            async with httpx.AsyncClient(trust_env=False) as client:
                return await stream_request(client, url, [5], 9, 2, 'r', api='openai', model='served')

        class Short(OpenAIStreamHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.end_headers()
                chunk = {'id': 'cmpl-r', 'choices': [{'index': 0, 'text': 'w', 'finish_reason': 'abort'}],
                         'usage': {'completion_tokens': 1}}
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\ndata: [DONE]\n\n').encode())
        result = serve(Short, fn)
        self.assertFalse(result['ok'])
        self.assertIn('RuntimeError', result['error'])

    def test_the_openai_api_needs_a_model_name(self):
        with self.assertRaises(ValueError):
            benchmark.request_body('openai', [1], 1, 'r', None)

    def test_ramp_refuses_openai_without_a_served_model_name(self):
        with tempfile.TemporaryDirectory() as d:
            done = subprocess.run([sys.executable, 'ramp.py', '--traffic', str(Path(d) / 'missing.json'), '--url', 'http://127.0.0.1:9',
                                   '--output', d, '--architecture', 'unified', '--instance-type', 'test', '--region', 'test',
                                   '--evidence-scope', 'local-mock', '--gpus', '1', '--api', 'openai'],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn('--served-model-name', done.stderr)


class BenchmarkTests(unittest.TestCase):
    def test_each_chunk_that_adds_tokens_is_recorded_with_its_time_and_token_count(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), StreamHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def call():
            async with httpx.AsyncClient(trust_env=False) as client:
                return await stream_request(client, f'http://127.0.0.1:{server.server_port}', [1], 4, 2)
        try:
            result = asyncio.run(call())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertTrue(result['ok'])
        self.assertEqual([c['n'] for c in result['chunks']], [1, 3])
        self.assertLess(result['chunks'][0]['t_ms'], result['chunks'][1]['t_ms'])

    def test_the_last_count_the_server_reports_is_the_output_even_when_it_is_lower(self):
        class Recount(OpenAIStreamHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.end_headers()
                for count, finish in ((5, None), (4, 'length')):
                    chunk = {'id': 'cmpl-r', 'choices': [{'index': 0, 'text': 'w', 'finish_reason': finish}], 'usage': {'completion_tokens': count}}
                    self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                self.wfile.write(b'data: [DONE]\n\n')

        async def fn(url):
            async with httpx.AsyncClient(trust_env=False) as client:
                return await stream_request(client, url, [5], 4, 2, 'r', api='openai', model='served')
        result = serve(Recount, fn)
        self.assertEqual((result['output_tokens'], [c['n'] for c in result['chunks']]), (4, [5]))

    def test_the_rid_goes_in_the_request_body_and_the_wall_clock_marks_are_ordered(self):
        seen = []

        class Recording(StreamHandler):
            def do_POST(self):
                length = int(self.headers['Content-Length'])
                body = self.rfile.read(length)
                seen.append((json.loads(body), self.headers.get('X-Request-Id')))
                self.rfile = io.BytesIO(body)
                super().do_POST()
        server = ThreadingHTTPServer(('127.0.0.1', 0), Recording)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def call():
            async with httpx.AsyncClient(trust_env=False) as client:
                return await stream_request(client, f'http://127.0.0.1:{server.server_port}', [1], 4, 2, 'run-task-0-t0')
        try:
            result = asyncio.run(call())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertTrue(result['ok'])
        self.assertEqual((seen[0][0]['rid'], seen[0][1]), ('run-task-0-t0', 'run-task-0-t0'))
        self.assertEqual((result['rid'], result['http_status']), ('run-task-0-t0', 200))
        self.assertLessEqual(result['actual_send_unix_s'], result['first_token_unix_s'])
        self.assertLessEqual(result['first_token_unix_s'], result['end_unix_s'])

    def test_every_planned_call_gets_one_jsonl_line_with_a_unique_rid(self):
        async def ok(client, url, ids, n, timeout_s, rid=None):
            now = time.time()
            return {'ok': True, 'text': 'x', 'chunks': [], 'rid': rid, 'engine_request_id': rid, 'http_status': 200, 'input_tokens': 1,
                    'output_tokens': n, 'cached_tokens': 0, 'ttft_ms': 1.0, 'tpot_ms': 1.0, 'latency_ms': 2.0,
                    'actual_send_unix_s': now, 'first_token_unix_s': now, 'end_unix_s': now}
        data = {'model': 'm', 'revision': 'r', 'tasks': [{'task_id': 't', 'calls': 3}],
                'shape': {'name': 'A-agentic', 'output_tokens': 4}}
        args = argparse.Namespace(
            seed=1, duration_s=2, max_tasks=50, url='http://router', timeout_s=1,
            context_length_tokens=100, gpus=1, ttft_slo_ms=2000, tpot_slo_ms=100,
            attainment_fraction=0.9, max_client_lag_ms=1000, architecture='disaggregated',
            instance_type='test', region='test', evidence_scope='local-mock')
        original = (benchmark.stream_request, benchmark.initial_prompt, benchmark.continuation)
        benchmark.stream_request, benchmark.initial_prompt = ok, lambda *_: [1]
        benchmark.continuation = lambda tok, shape, prompt, *_: (prompt + [1], 0.5)
        try:
            result = asyncio.run(run_rate(data, args, 4, 'measured', None))
        finally:
            benchmark.stream_request, benchmark.initial_prompt, benchmark.continuation = original
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / '4-measured.jsonl'
            benchmark.write_jsonl(path, result, 4)
            lines = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual(len(lines), len(result['requests']))
        self.assertEqual(len({x['rid'] for x in lines}), len(lines))
        for x in lines:
            self.assertEqual(x['url'], 'http://router')
            self.assertTrue(all(x[k] is not None for k in benchmark.JSONL_FIELDS if k != 'error'), x)

    def test_calls_skipped_after_a_failed_first_turn_keep_the_rate_judgeable_under_the_gap_rules(self):
        async def failed(*_):
            return {'ok': False, 'text': '', 'error': 'HTTPStatusError', 'chunks': []}
        data = {'model': 'm', 'revision': 'r', 'tasks': [{'task_id': 't', 'calls': 3}],
                'shape': {'name': 'A-agentic', 'output_tokens': 4}}
        args = argparse.Namespace(
            seed=1, duration_s=0.001, max_tasks=10, url='http://unused', timeout_s=1,
            context_length_tokens=100, gpus=1, ttft_slo_ms=2000, tpot_slo_ms=100,
            attainment_fraction=0.9, max_client_lag_ms=1000, architecture='unified',
            instance_type='test', region='test', evidence_scope='local-mock')
        original = (benchmark.stream_request, benchmark.initial_prompt)
        benchmark.stream_request, benchmark.initial_prompt = failed, lambda *_: [1]
        try:
            records = asyncio.run(run_rate(data, args, 1, 'measured', None))['requests']
        finally:
            benchmark.stream_request, benchmark.initial_prompt = original
        first_task = [r for r in records if r['task_id'] == 't-0']
        self.assertEqual([r.get('error') for r in first_task], ['HTTPStatusError'] + ['Skipped after failed predecessor'] * 2)
        self.assertTrue(gap_data_available(records))

    def test_calls_refused_for_the_context_budget_keep_the_rate_judgeable_under_the_gap_rules(self):
        data = {'model': 'm', 'revision': 'r', 'tasks': [{'task_id': 't', 'calls': 2}],
                'shape': {'name': 'A-agentic', 'output_tokens': 4}}
        args = argparse.Namespace(
            seed=1, duration_s=0.001, max_tasks=10, url='http://unused', timeout_s=1,
            context_length_tokens=3, gpus=1, ttft_slo_ms=2000, tpot_slo_ms=100,
            attainment_fraction=0.9, max_client_lag_ms=1000, architecture='unified',
            instance_type='test', region='test', evidence_scope='local-mock')
        original = benchmark.initial_prompt
        benchmark.initial_prompt = lambda *_: [1]
        try:
            records = asyncio.run(run_rate(data, args, 1, 'measured', None))['requests']
        finally:
            benchmark.initial_prompt = original
        first_task = [r for r in records if r['task_id'] == 't-0']
        self.assertEqual([r.get('error') for r in first_task], ['Context budget exceeded', 'Skipped after failed predecessor'])
        self.assertTrue(gap_data_available(records))

    def test_a_repeated_rate_is_rejected_before_any_traffic(self):
        with tempfile.TemporaryDirectory() as d:
            done = subprocess.run([sys.executable, 'ramp.py', '--traffic', str(Path(d) / 'missing.json'), '--url', 'http://127.0.0.1:9',
                                   '--output', d, '--architecture', 'unified', '--instance-type', 'test', '--region', 'test',
                                   '--evidence-scope', 'local-mock', '--gpus', '1', '--rates', '1', '2', '1.0000001'],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn('--rates names one rate twice', done.stderr)
            self.assertEqual(list(Path(d).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
