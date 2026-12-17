# Design of the Ergo on p6-b200 example

The [README](../README.md) says how to run this example. This document says why it is built the way it is: what each part is responsible for and which alternatives were compared. Each decision is written as the decision, the options compared, and the reason.

## Scope

- One model, Amazon Ergo, served on one to N `p6-b200.48xlarge` nodes of one EKS cluster.
- Two layouts. **agg**: every engine does prefill and decode. **PD**: prefill engines and decode engines are separate, and the KV cache moves from prefill to decode over EFA.
- An engine has tensor parallel size (TP) 4 or 8 and never spans nodes. Pipeline parallelism is out of scope.
- One router in front, speaking the OpenAI API.

## Architecture

![Components and the traffic between them](diagrams/architecture.drawio.svg)

| Part | Kubernetes object | Responsibility |
|---|---|---|
| Engine | One Deployment and one Service per role: `ergo-b200-agg`, or `ergo-b200-prefill` and `ergo-b200-decode` | Runs SGLang on `TP_SIZE` GPUs and `TP_SIZE` EFA devices of one node |
| Router | Deployment `ergo-b200-router` | Discovers the engines by label through the Kubernetes API and sends each request to an engine (agg) or to a prefill and a decode engine (PD) |
| Weight stager | DaemonSet from [`2.stage-model.sh`](../2.stage-model.sh) | Copies the weights from S3 to each node's instance-store NVMe once, and marks the copy as complete |
| Trace store (optional) | Deployment `ergo-b200-tempo`, only with `TRACE=on` | Keeps the engines' spans so that the measurement can match each call to the engines that served it (D10) |
| Measurement | A Job named after the run and, for PD, DaemonSet `efa-counter-reader` | Sends load through the router with NVIDIA AIPerf from inside the cluster, counts every call by failure kind, checks that no engine or router pod changed and, for PD, confirms that the KV cache crossed EFA (D8) |

A request in PD goes to the router, then to a prefill engine, which computes the prompt's KV cache and writes it into the decode engine's GPU memory with NIXL over EFA (thick dashed line), then to the decode engine, which generates the tokens. Decode finds prefill's KV transfer endpoint on prefill's bootstrap port 8998, on the prefill pod IP.

## D1. One Deployment per role, a router that discovers pods by label

**Decision.** Each role is a plain Deployment. The router finds the engines by label. Nothing else coordinates them.

| Option | What it gives | Why not here |
|---|---|---|
| **Deployment per role + label discovery (chosen)** | Runs on any EKS cluster with the NVIDIA and EFA device plugins; each role scales on its own; same shape as the single-node siblings | - |
| LeaderWorkerSet | Starts a group of pods with stable names as one unit and rolls the group out as one version | Needs the LeaderWorkerSet controller, which a cluster may not run. Its main gain, an engine that spans nodes, is outside the scope |
| Ray Serve LLM | Autoscaling and multi-model serving | [Its SGLang backend](https://github.com/ray-project/ray/blob/5f28d23ce3a9fc3eeb85130a0c99afc1d6cc7f9a/doc/source/serve/llm/user-guides/sglang.md) is in early development and does not integrate prefill disaggregation, wide expert parallelism or multiple engine replicas. SGLang itself does not use Ray: its workers talk over `torch.distributed` and NCCL |
| One engine across nodes (`--nnodes 2`) | One bigger engine | Needs stable pod names (a StatefulSet or LeaderWorkerSet) for `--dist-init-addr`. In a separate run on the same image, the same load took at least twice as long as on two TP 8 engines on the same two nodes |

**Why separate pods per engine.** With the KV transfer on EFA, no engine needs CUDA IPC access to another's GPUs. So each pod sees only its own GPUs and EFA devices: no `hostIPC`, no `hostPID`, no privileged mode. The engines set `FI_EFA_ENABLE_SHM_TRANSFER=0` so that libfabric does not move a same-node transfer through host shared memory, a path that would need access to the other pod's GPU memory.

## D2. The engine's command line lives in the engine template

**Decision.** [`engine.yaml`](../engine.yaml) builds the SGLang argv inside the container, as a bash array, and starts SGLang with `exec`. `3.deploy.sh` passes values only.

![Who knows what: 3.deploy.sh, the templates and the contract between them](diagrams/contract.drawio.svg)

| Option | Where SGLang knowledge lives | Changing an SGLang flag means |
|---|---|---|
| **Template builds the argv (chosen)** | `engine.yaml` only | Editing `engine.yaml` |
| The deploy script builds the argv and inlines it into the manifest | Split between the script (flags) and `engine.yaml` (ports, probes, environment) | Editing the script, and the template when the flag names a port; a port is then stated in two files |
| A generator program writes the whole manifest | The generator | Editing the generator. This suits a harness that sweeps many configurations |
| The argv script in a ConfigMap | A script file | Editing the script. It allows `render` to print the final argv, but adds an object that the siblings do not have |

**Why one router template per layout.** sgl-router turns on PD mode when both `--prefill-selector` and `--decode-selector` are given, and the router image has no shell to choose its flags at start. So each layout has its own template, and the two differ only in the selector flags and in PD's `--decode-policy`.

**What 3.deploy.sh passes.** Neutral values: role, replicas, `TP_SIZE`, image, model, placement, CPU and memory. Any other placeholder the templates contain is an engine or router setting, which `3.deploy.sh` passes through without reading it; it only checks that the value cannot break the YAML. Defaults, validation and derived values of those settings live next to their use, in the template.

**What this costs.** An engine setting with a wrong value is caught when the pod starts, not at `render`. The engine's entrypoint script exits with the reason, which `terminationMessagePolicy: FallbackToLogsOnError` puts into the pod's status. The apply gate (D4) prints it when the container exits while the gate waits; an engine that exits later, after image pull and weight loading, shows up in `rollout status` and in `kubectl describe pod`. Once the settings are valid, the engine prints its argv on its first log line.

## D3. The contract between the parts

The scripts, the router and the measurement rely on these:

| Item | Value | Who relies on it |
|---|---|---|
| Names | Deployment and Service `ergo-b200-<role>`, router Service `ergo-b200-router` on port 30080 | Readers and `kubectl` users; `4.measure.sh` sends its load to the router Service by name. The scripts select engines by label, not by name |
| HTTP port | 30000, one port per Service | The router: sgl-router dials the first port of each EndpointSlice, and an EndpointSlice does not keep the Service's port order |
| Readiness | `/ready` | The router admits only Ready pods |
| Labels | `app=ergo-b200`, `component=<agg, prefill, decode>`, and `tp-size` on the engine Deployments | Router selectors, the spread constraints, `3.deploy.sh`, `4.measure.sh`, `5.cleanup.sh` |
| Devices | `TP_SIZE` GPUs and `TP_SIZE` EFA devices of one node | Placement and the KV transfer |

`component` is the key the [disaggregated inference use case](../../../../use-cases/disaggregated-inference-prefill-decode) uses, so its harness selects these engines with the same settings.

## D4. Checking that a layout fits: the real scheduler decides

**Decision.** Before anything changes, `3.deploy.sh apply` checks only what it can know for certain: that the named nodes exist and that, even if they were empty, they could hold the engines. After applying, it waits until the Kubernetes scheduler has placed every new pod. If it has not within the timeout, it stops with the scheduler's own reason.

![The order of apply and where it can stop](diagrams/apply-gate.drawio.svg)

| Option | Problem |
|---|---|
| Compute free GPUs per node in the script | It would have to model every constraint the pod carries: GPUs, EFA devices, CPU and memory, taints, affinity and the per-role spread. Each missed one is a wrong answer. For example, at `TP_SIZE=4` with two prefill engines and two nodes of which one is full, counting free GPUs says yes, but the spread constraint leaves the second engine Pending |
| Server-side dry run | Validates and runs admission, but does not schedule |
| Create the new engines first, then remove the old | The old engines hold the GPUs the new ones need; the engines use `maxSurge: 0` for this reason |
| Placeholder pods | Pending while the old engines run; with the same labels, the router would pick them up |

**What this guarantees.** `apply` succeeds only after the real scheduler has placed every engine and router pod, with every constraint taken into account. It fails within the timeout with the scheduler's reason, the file holding the previous manifests, and the commands to go back or give up. It does not promise that nothing changed in that case: by then the old engines are gone. It also needs no permission to list pods in other namespaces.

## D5. Memory: size the KV cache after the CUDA graphs exist

**Decision.** By default each engine sizes its KV pool after it has captured its CUDA graphs and warmed up its kernels, from the memory actually left (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1`), instead of estimating that memory before.

- Agg and prefill engines that run a prefill CUDA graph (`deepep_v2`) leave about 8.8 GB free (`--mem-fraction-static 0.95` of the about 176.55 GB available before the weights load). With SGLang's own choice, about 2.3 GB free, they ran out of memory under sustained load, in memory the graph runner and Triton kernels allocate outside the captured pools. A prefill engine's pool only holds prompts until their KV cache has been written to decode, so the smaller pool costs little.
- Decode admits as many requests as its largest CUDA graph (`DECODE_MAX_RUNNING_REQUESTS`, default 512), because past that size post-capture sizing sets activation memory aside for the excess and the pool shrinks.
- A decode engine sized after capture is given a `--mem-fraction-static` computed from the GPU memory, `TP_SIZE`, `DECODE_MAX_RUNNING_REQUESTS` and the model's vocabulary, so that the memory left outside the KV pool holds SGLang's own floor plus the largest sampling peak, 24 bytes per request and vocabulary entry for a request with a seed. SGLang keeps only the larger of the two, and measures the sampling peak as zero for the main model. Without it a decode engine at `TP_SIZE=4` ran out of memory in the sampler with a batch of 344 requests. Compared: sampling with `torch.multinomial` (`SGLANG_OPT_USE_GUMBEL_SAMPLE=0`), which allocates less but stops the engine with a device-side assert on an invalid distribution; lowering `DECODE_MAX_RUNNING_REQUESTS` to 256, which halves the requests decode can hold; and sizing for Gumbel-max only, which leaves a seeded request without its memory. The cost is a smaller pool: 994,688 tokens instead of 1,409,024 for a decode engine at `TP_SIZE=4`.
- Where SGLang does not support post-capture sizing (agg and prefill with the `none` backend, which run without a prefill CUDA graph), its up-front estimate is used, which holds for those roles. A fixed fraction can be set for every engine with `MEM_FRACTION_STATIC`.

## D6. MoE all-to-all: `none` by default, `deepep_v2` selectable

**Decision.** `MOE_A2A_BACKEND=none` is the default. `deepep_v2` stays available as a setting.

In paired short runs (same nodes and layout, 64 requests of 2,048 input tokens and 256 output tokens), `deepep_v2` had a higher mean time per output token in all seven pairs, by 2.5 to 3.6 ms, and a lower mean time to first token in four of the seven. Earlier single short runs at `TP_SIZE=8` on three nodes showed no consistent gain either (`deepep_v2` against `none`: load 7.9 s against 6.6 s, GSM8K throughput 1,912 against 1,856 output tokens/s). The two backends also differ in one flag: with `none` the engines run `--disable-prefill-cuda-graph`, because the MoE layers' extra scratch memory leaves no room to capture prefill CUDA graphs. Every engine's expert-parallel group is inside one node, where the token exchange runs on NVLink. That is the case DeepEP's direct mode is for, so the setting stays for measurements on other loads.

DeepEP v2 between nodes uses NCCL's GPU-initiated networking (GIN). The engines use GIN type 2, aws-ofi-nccl's CPU proxy. Type 5 (EFA GDA) is not offered. Every expert-parallel group is inside one node, so DeepEP v2 runs in direct mode, where DeepEP asks for strong and VA signals; aws-ofi-nccl 1.23.0's GDA backend does not support them, and DeepEP's unordered kernel, which needs only weak signals, runs only in hybrid mode. With `NCCL_GIN_TYPE=5` the engines stop at start, with or without `EP_HYBRID_KERNEL=unordered`. Past that, in DeepEP's own two-node test on the same image GDA mapped the EFA doorbell only in a root container with `SYS_ADMIN` and `IPC_LOCK`, which the engines' non-root, no-capability security context rules out. The README's Notes link the sources.

## D7. Placement

- **Engines of one role spread across nodes, as a hard rule.** At `TP_SIZE=4`, no node then holds two engines of a role while another usable node holds none. A node failure then takes away part of a role, not all of it, and each role's KV traffic is spread over the nodes' EFA devices. All engines together spread as a soft rule. Both constraints count only nodes the pods may use.
- **The router runs on a GPU node of the layout.** It reads the tokenizer from the staged weights, and those exist only there. It holds no GPU. It leaves an unreachable or not-ready node after 30 s instead of 300 s, and starts on another node.
- **One router replica.** sgl-router's `cache_aware` policy keeps an approximate prefix tree in the router process. Two replicas would each see part of the traffic and send repeated prefixes to different engines. A failed router is replaced on another node, and requests fail until it is Ready.
- **Agg engines request EFA devices too.** An agg layout moves no KV cache between engines, but one engine template for every role keeps a switch to PD from needing different node resources.
- **At `TP_SIZE=4`, GPUs and EFA devices of an engine are not aligned.** On `p6-b200.48xlarge` each PCIe switch holds two GPUs and two EFA devices, and the NVIDIA and EFA device plugins hand them out independently, so an engine that owns half the node gets EFA devices from any switch. In a `TP_SIZE=4` PD 3+3 run on three nodes, NIXL's start-up line (`N of 4 device(s) reach their accelerator through a PCIe switch`) gave 3, 3, 0, 3, 0 and 3 for the six engines; the two with 0 had all four EFA devices on the other NUMA node. The three prefill engines, with 3, 0 and 3 aligned devices, took 51, 55 and 52 ms on average to send a 2.7K-token prompt's KV cache; longer prompts move more bytes and may show more. Aligning them needs Dynamic Resource Allocation with a shared `pcieRoot` constraint, which these templates do not use. At `TP_SIZE=8` an engine owns all devices of its node.

## D8. One measurement path: `4.measure.sh smoke` and `full`

**Decision.** One script sends load and checks the result, in two sizes. `smoke` runs one rate for 30 seconds and answers "does this layout serve, and for PD did the KV cache cross EFA". `full` runs several rates and answers "how does it behave as load rises". Both run the same AIPerf Job inside the cluster and the same verdict.

| Option | Why not here |
|---|---|
| **One harness, two sizes (chosen)** | - |
| A separate short check (its own load Job and pass rule) next to the harness | Two load generators and two pass rules drift apart; a layout that passes one says nothing about the other |
| Drive the load from outside the cluster, as the use case does | The client's network path to the router becomes part of every latency; inside the cluster it is one hop on the pod network |

The load generator is NVIDIA AIPerf 0.15.0, run from NVIDIA's AIPerf image pinned by digest, one `aiperf profile` per rate. AIPerf synthesizes 100 prompts unless told otherwise and sends them again in turn, so each rate asks for one prompt per call it can send, and each run starts from a new seed: a repeated prompt would be served largely from the engines' prefix cache. The Job generates the load, reads only the router's `/metrics` besides (and, with traced engines, Tempo's search API; D10), and holds no Kubernetes credentials; the snapshots, the EFA check, the post-processing and the verdict run on the client with the client's kubectl. Every profiling call counts, finished or not, and each failed call is classified: the router ended it after its stream idle timeout with no chunk (a queue that outgrows the offered rate), the router answered 503 with no engine to send to (its circuit breaker open), or something else, which makes the rate invalid. Both router settings are read from the router Deployment, so the grace period after a rate's window and the wait between rates follow them. A rate is also invalid when AIPerf failed, is not the pinned version, made clearly fewer calls than the rate asks for, sent a prompt twice, cancelled a call still open after the grace period, or had a successful call return less than half the requested output. AIPerf's warnings that its own event loop or CPU fell behind do not invalidate a rate; they are kept with the rate together with the longest stall they report, because a stall inflates the times of the calls open during it by about its length and a reader needs it next to the worst gap. Before the first rate the Job waits until the router has registered every serving engine and answers a one-token completion, and a Job that cannot start a rate stops the run with no verdict. `smoke` also fails on any failed call. A snapshot of the engine and router pods before and after the run fails it when a pod that was serving before was replaced, restarted, stopped, deleted or no longer Ready, or a pod started serving, or the router's arguments or image changed. For PD the EFA RDMA byte counters of the engines' nodes are read before the first rate and after the last (`measure/verify_transport.py`), and the counters of every node that hosts a prefill engine must have moved, since a KV transfer counts on the sending node; the rates' own requests are the traffic. The counters are per node, so another EFA user on those nodes would count too. The counters are visible only from the host network namespace, so the counter DaemonSet runs with `hostNetwork: true`, exists only during a PD measurement, and is deleted when it ends. `measure/verdict.py` is the one place the verdict is decided.

## D9. Security defaults

- The engines run as the image's non-root user with every capability dropped and the runtime's default seccomp profile. No `IPC_LOCK` is needed: libfabric pins GPUDirect RDMA memory within the container runtime's memlock limit, which was unlimited on the validated nodes.
- The router runs as a non-root user with a read-only root filesystem. Its Role allows reading pods, Services and EndpointSlices in its own namespace only.
- The weight stager runs as root because the host directory is root-owned, with every capability dropped and a read-only root filesystem.
- The harness Job runs NVIDIA's AIPerf image, pinned by digest, as its non-root user with every capability dropped, so it needs egress to `nvcr.io` and installs nothing at start. It mounts no ServiceAccount token. The EFA counter readers run on the host network only while a PD measurement runs.
- The example ships no NetworkPolicy for the engines and the router. The README says which flows a policy has to admit: the router to the engines on 30000, decode to prefill on 8998, clients to the router on 30080, and with `TRACE=on` the engines to Tempo on 4317 and the harness to Tempo on 3200. `tempo.yaml` ships its own NetworkPolicy that admits only those two (D10). The KV transfer over EFA does not use the pod network.

## D10. Which engines served: a counter on every run, tracing optional

**Decision.** Every run reads each serving engine's `sglang:num_requests_total` (SGLang's count of finished requests, exported with `--enable-metrics`) through the API server's pod proxy in the snapshots before and after, and FAILs when an engine that was serving at the start finished none in between or its count cannot be read. Tracing is separate: `TRACE=on|off` in `3.deploy.sh`, default `off`. With `on`, Tempo is deployed in the namespace, the engines export their spans to it, and `4.measure.sh` adds a check to the verdict: every successful call has a span from each serving role, each from a pod that served that role. With `off`, the engines start SGLang with the arguments and environment of a build without tracing, plus one empty variable, `TRACE_ENDPOINT`; the entrypoint script adds the trace flags only when it is set.

**Why.** The question every PD run has to answer is whether each engine it deployed served. The counter answers it with no change to the engines and no cost to latency, so it holds for `full` runs too. It cannot say which prefill engine was paired with which decode engine for a call, and its difference also includes the warm-up calls and the one-token completion the Job sends before the first rate (the engines' `/health` checks are not counted), so it is not compared with AIPerf's count of successful calls. Tracing is the one way to show which engine pair served each call. But it costs latency: on pd 1+1 at `TP_SIZE=8`, the median over calls of each call's inter-token latency was 6 to 9% higher with tracing at 16 requests per second, and 43 to 45% higher at 32 requests per second, than the same runs without it. So a measurement cannot run with it on. A short smoke run with it on, separate from the measurement, gives the evidence without changing the numbers.

| Option | Pros | Cons |
|---|---|---|
| A counter on every run, tracing optional, off by default, both checked by the verdict (chosen) | Measurements are unaffected; the check is part of the same PASS/FAIL; no CRD, no cluster-scoped object, no Collector | One more Deployment while it is on; the check needs Tempo up |
| Tracing alone, optional | Pairing for each call | A `full` run carries no evidence that every engine served, since tracing is off there |
| Tracing always on | Every run carries the evidence | Raises inter-token latency under load, so every measurement would be off |
| An OpenTelemetry Collector with the `k8sattributes` processor | Pod and node names without touching the engines | A Role that lists pods, one more component; the engines' own resource attributes already carry the pod name |
| Tempo's tag-values API (`/api/v2/search/tag/span.rid/values`) instead of a search per call | One query per role | On hardware it returned 143 and 141 of 205 rids, while a search per rid found all 205 in each role: it misses calls, which would read as calls the engines never saw |
| A gateway or a sidecar that injects `traceparent`, to join both roles in one trace | One trace per call | A gateway with its own CRDs, or an extra proxy in the request path; the `rid` attribute already joins the two traces |

**Where each decision lives.** Whether the engines trace: `snapshot.py` (`trace_endpoints` of the serving engines). Which calls count as successful: `postprocess.is_success`, also used by `trace_query.py`. Whether the join holds: `verdict.py`, the only place a verdict is decided. The Job only asks Tempo and records what it saw.

**Limits.** The pod name in a span is the engine's hostname, which is its pod name for these Deployments (no `hostNetwork`, no `spec.hostname`). A span refused by Tempo's limits reads as a missing span; `max_traces_per_user` is raised to 200,000 for that reason. The NetworkPolicy is enforced only where the cluster's network plugin enforces NetworkPolicy.
