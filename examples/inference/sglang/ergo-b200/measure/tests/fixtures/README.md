# Test fixtures

## AIPerf fixtures

Each directory under `aiperf/` is laid out as `aiperf-job.yaml` writes one rate: `aiperf/profile_export.jsonl`, `aiperf/profile_export_aiperf.json`, `aiperf.log` and `exit-code`. The records were written by AIPerf 0.15.0 against the pd layout of this example with the router's `--stream-idle-timeout-secs` set to 5, so the tests read them with an idle timeout of 5 seconds.

| Directory | Profiling records | Expected |
|---|---|---|
| `ok` | 3 successful, plus 1 warmup record that is not counted | valid |
| `failures` | 3 successful, 2 ended by the router's idle timeout (`ServerDisconnectedError` after 5.01 s with no token), 2 answered `503 no_decode_workers_available` | valid, failures 2/2/0 |
| `cancelled` | 2 successful, 1 cancelled by AIPerf | invalid: `cancelled_calls` |
| `other` | 2 successful, 1 disconnect after 1 s | invalid: `other_failures` |

The successful, idle-timeout and 503 records are unchanged. The cancelled and the other record are a real idle-timeout record edited: the cancelled one carries the `was_cancelled`, `cancellation_time_ns` and the `499 RequestCancellationError` that AIPerf 0.15.0 sets when it cancels a call (`aiperf/transports/aiohttp_client.py`), and the other one ends 1 second after it started. The run summaries keep only the fields `postprocess.py` reads, with `goodput` in the `{"unit", "avg"}` form AIPerf writes for every metric.

## Tempo fixture

`tempo/search-pd.json` is the answer of Grafana Tempo 2.8.1 to `trace_query.py`'s search, `{span.rid="<rid>"} | select(resource.service.name, resource.k8s.pod.name)`, for one call through the pd layout of this example with `TRACE=on`, unchanged: one trace per role, each with its root span's `service.name`, `k8s.pod.name` and `rid`.
