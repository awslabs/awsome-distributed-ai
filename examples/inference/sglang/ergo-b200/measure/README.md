<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# Measurement

[`../4.measure.sh`](../4.measure.sh) runs these files: it reads the layout, runs NVIDIA AIPerf against the router from a Job inside the cluster, copies the results out and decides the verdict. Run it through `4.measure.sh`; the files are not meant to be called one by one. The Job generates the load and, before it, reads the router's `/metrics` to wait for the router to count every engine, and, when the engines export traces, after it reads their spans back from Tempo; every other read of the cluster and every decision happens on the client, with the client's kubectl.

| File | Runs | What it does |
|---|---|---|
| `aiperf-job.yaml` | In the cluster | The Job: runs NVIDIA's AIPerf image, pinned by digest, as a non-root user, and runs AIPerf once per rate, each rate with as many prompts as it can send calls and its own random seed. It has no Kubernetes credentials |
| `snapshot.py` | On the client | `take` reads every engine and router pod, the engines' nodes and the router Deployment, requires the roles of the serving engines to be exactly `agg` or exactly `prefill` and `decode`, and prints the layout, the router's `--stream-idle-timeout-secs`, how long its circuit breaker stays open and the number of serving engines per role, and records with each pod the trace endpoint it was given, if any, and, for each serving engine, the sum of the `sglang:num_requests_total` series on its `/metrics`, read with `kubectl get --raw` through the pod proxy on its port named `http` (or why it could not be read); with `--any-roles`, used after the run, it records whatever roles serve. `compare` lists, for the pods that were running and Ready before, those replaced, restarted, gone, no longer running, no longer Ready or being deleted, then the pods that started serving, and a change of the router's arguments or image; and, as `served`, how many requests each engine serving before finished between the two snapshots (none when the pod was replaced or a count is missing) |
| `verify_transport.py` | On the client (PD) | `baseline` asserts each engine's launch plan (NIXL over LIBFABRIC on EFA, read from the running process) and reads each engine node's EFA RDMA byte counters; `check` reads them again after the rates. The rates' own requests are the traffic it sees |
| `postprocess.py` | On the client | Per rate, from AIPerf's per-call export and log: calls, successes, cancellations, failures by kind, the worst gap between chunks of each call, time to first token, the delay between AIPerf scheduling a call and sending it, AIPerf's goodput, AIPerf's warnings about its own load with the longest stall they report, and the reasons the rate is invalid |
| `trace_query.py` | In the Job (traced engines) | After the rates, asks Tempo's TraceQL search for the spans of each successful profiling call by its `rid`, one query per call, and records each span's service name (`sglang-<role>`) and pod (`k8s.pod.name`) in `trace.json`. It asks again for the calls not yet seen in every role, since Tempo makes a span searchable some seconds after it arrives, and starts no query after `MEASURE_TRACE_WAIT_S` (180 s by default) from its start, over all rates together. It counts as successful the calls `postprocess.py` does (`postprocess.is_success`) |
| `router_probe.py` | In the Job | Before the first rate, waits until the router's `/metrics` counts exactly the serving engines per role that `snapshot.py take` found, then until a one-token completion succeeds; otherwise prints why, with the last counts or error it saw |
| `verdict.py` | On the client | The run's verdict from those files; the only place one is decided |
| `kube.py` | On the client | The kubectl call, stopped after 300 seconds and retried after 2, 4 and 8 seconds, that `snapshot.py` and `verify_transport.py` share |
| `efa-counter-reader.yaml` | Applied for PD | A DaemonSet on the host network, from which `verify_transport.py` reads each node's EFA RDMA byte counters; the kernel publishes them only in the host network namespace. The repository's [`observability/efa-node-exporter`](../../../../../observability/efa-node-exporter) exports the same counters; this reader is used instead so that a measurement needs no Prometheus, and it runs only while one runs |

## How a run is decided

A failed call is one of three kinds, and every profiling call AIPerf made counts, finished or not:

| Kind | What happened | Makes the rate invalid |
|---|---|---|
| `router_stream_idle_timeout` | The router closed the connection (`ServerDisconnectedError`, no HTTP status) after `--stream-idle-timeout-secs` with no chunk from the engine. A queue that outgrows the offered rate shows this way. AIPerf records no chunk timing for a failed call, so the silence is measured from the call's start | No; counted and reported |
| `http_503_no_workers` | The router answered 503 with `no_healthy_workers`, `no_prefill_workers_available`, `no_decode_workers_available` or `breaker_open`: it had no engine to send the call to, chiefly while its circuit breaker is open | No; counted and reported |
| `other` | Anything else, such as an engine that crashed or was killed mid-stream | Yes |

A rate is invalid when:

- its export is missing or has a record `postprocess.py` cannot read;
- AIPerf exited non-zero, or the export's AIPerf version is not the pinned one;
- it has no profiling call, or no successful one;
- AIPerf made fewer calls than the rate times the duration minus four standard deviations of a Poisson count, so the load was not offered;
- AIPerf sent a prompt twice, warmup included (two records share a `conversation_id`), so the engines' prefix cache could serve the repeat;
- AIPerf cancelled a call: it does so for the calls still open when the rate's window and its grace period end, and the grace period is the router's idle timeout plus 60 seconds;
- a call failed as `other`;
- a successful call returned fewer than half the requested output tokens, by the count the server reports in the stream's usage (`usage_completion_tokens`), or reported none.

A rate stays valid when AIPerf warns about its own load, and the warning is kept with the rate. AIPerf prints `Event loop for <service> is taking too long to run. Overhead: <n>ms` when one of its event loops ran late by more than its threshold (25 ms by default), and `CPU usage for <worker> is <n>%. AIPerf results may be inaccurate.` when a worker's CPU is busy. `postprocess.json` keeps each such line in `load_warnings` and the longest overhead in `load_stall_max_ms`, and `result.json` shows both next to each rate. A stall delays the time AIPerf records for a chunk it reads during the stall by about the length of the stall, so the time to first token and the gaps between chunks of the calls open then can read longer than they were. AIPerf logs only stalls longer than its threshold, so `load_stall_max_ms` is the longest stall it saw, not a bound on every delay. A worst gap close to `load_stall_max_ms` may therefore come from AIPerf rather than from the engines.

Before the first rate the Job waits, up to `MEASURE_ROUTER_WAIT_S` (600 s by default), until the router's `/metrics` counts every serving engine as registered and one one-token completion succeeds. If it does not, the Job prints `[aiperf-job] ABORT <why>`, and `4.measure.sh` stops with exit status 2 and no verdict.

Between rates the Job waits as long as the router's circuit breaker stays open, so that a rate does not start with the rejections a previous rate caused.

The run is FAIL when:

- the Job did not print `DONE`, or `postprocess.json` is missing;
- a rate is invalid;
- in `smoke`, any call failed or was cancelled;
- the snapshot comparison is missing or found a change;
- on a PD layout, `verify-transport.json` is missing or its status is not `VALIDATED`;
- an engine that was serving at the start finished no request during the run (`engine_idle`), or its count is missing from `snapshot-compare.json` (`served_count_missing`); the counts include the warm-up calls and the one-token completion the Job sends before the first rate, and not the engines' `/health` checks;
- when the engines export traces, `trace.json` is missing (`trace_missing`), does not hold exactly the successful calls of a rate (`trace_incomplete:<rate>`), lacks a span from a serving role for a successful call (`trace_join_missing`, with `trace_query_failed` too when asking Tempo about such a call failed, which points at Tempo rather than the engines), has a span from a pod that was not serving the role its service name says, or with no pod name (`trace_pod_mismatch`), or holds no call at all (`trace_no_calls`).

`result.json` lists the reasons, `served` (the requests each serving engine finished, per pod and per role), and `trace_status`: `n/a` when the engines do not export traces, `JOINED` when every check above on `trace.json` passed, else `NOT_JOINED`, `MISSING`, or `NOT_CHECKED` when `postprocess.json` is missing; `trace` gives the counts, the spans per pod and up to five examples of each problem. `VALIDATED` means the RDMA byte counters of every node that hosts a prefill engine moved during the run, and no prefill engine shares a node with a decode engine while libfabric's shared-memory path is on. A KV transfer counts on the node that sends it. The counters are per node, so traffic of any other EFA user on those nodes counts too.

## Unit tests

The tests need Python 3.12 and no package, cluster or GPU. The fixtures in `tests/fixtures/` are records from real AIPerf runs against a PD layout; `tests/fixtures/README.md` says what each holds and which records were edited.

```bash
cd examples/inference/sglang/ergo-b200/measure
python3 -m unittest discover -s tests
```

The run ends with `OK`.
