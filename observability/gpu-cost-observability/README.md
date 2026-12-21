# GPU Cost Observability for Inference on Amazon EKS <!-- omit from toc -->

See who is using the GPUs on a shared EKS cluster, what it costs, and how much of that spend is idle:

- GPU cost per namespace, team, model and inference engine
- Idle cost: GPUs that pods requested but don't keep busy
- Unallocated cost: GPUs on running nodes that no pod requested
- Dollars per million output tokens, by model, engine and instance type

This directory adds only the cost layer: OpenCost setup, a label convention, recording rules and a Grafana dashboard. It reuses an existing Prometheus/Grafana backend and existing inference examples instead of installing its own.

The cost layer works with any inference engine. Only the engine's metric names are engine-specific: a small recording-rule file per engine maps them to the series that count tokens and attribute pods to teams and models. Files for vLLM and SGLang are included.

This example targets plain Amazon EKS. SageMaker HyperPod EKS nodes report `ml.*` instance types with their own pricing, so they need a separate pricing check (see [Known issues and limitations](#known-issues-and-limitations)).

- [How it works](#how-it-works)
- [Price basis](#price-basis)
- [Prerequisites](#prerequisites)
- [Deploy](#deploy)
- [Other Prometheus backends](#other-prometheus-backends)
- [Label convention](#label-convention)
- [Add another inference engine](#add-another-inference-engine)
- [Metric reference](#metric-reference)
- [Known issues and limitations](#known-issues-and-limitations)
- [Cleanup](#cleanup)

## How it works

```text
OpenCost (collector mode) ─┐ node prices, GPU requests per pod, node labels
DCGM Exporter ─────────────┼─► Prometheus backend ─► recording rules ─► Grafana dashboard
labelled inference Services┘ GPU utilization,      (gpu-cost +
 (vLLM, SGLang, ...)          token counters        engine adapters)
```

1. **OpenCost** runs in collector mode. It reads nodes and pods from the Kubernetes API and prices from the AWS public price list, and publishes `node_total_hourly_cost`, `node_gpu_count`, `container_gpu_allocation` and `kube_node_labels`. It never queries Prometheus, so it works with either backend and needs no SigV4 proxy.
2. **The Prometheus backend** is [`eks-managed-observability`](../prometheus-grafana/eks-managed-observability/) (ADOT Collector, Amazon Managed Service for Prometheus and Amazon Managed Grafana). Its collector scrapes OpenCost, the DCGM Exporter and every inference Service that carries the [label convention](#label-convention). See [Other Prometheus backends](#other-prometheus-backends) for `eks-in-cluster`.
3. **Recording rules** turn the raw series into cost series:
   - [`recording-rules/gpu-cost.yaml`](./recording-rules/gpu-cost.yaml) is engine-agnostic. It prices each GPU and attributes the cost to pods, teams and models. It does not filter on job names, and it accepts the workload labels both with and without `honor_labels`, so it isn't tied to one collector.
   - [`recording-rules/engines/<engine>.yaml`](./recording-rules/engines/) maps one engine's metric names to three common series.
4. **The dashboard** [`dashboards/gpu-cost-attribution.json`](./dashboards/gpu-cost-attribution.json) reads only the recorded series.

**Pricing model.** A GPU node exists for its GPUs, so each GPU is charged the whole node price divided by the node's GPU count, with the node's CPU, memory and local storage included. For example, a node that costs $4.00/h with 4 GPUs charges $1.00/h for each GPU a pod requests. GPU sharing (MIG and time-slicing) is not modeled.

## Price basis

The node price comes from OpenCost. Which price it can use depends on how the instance was bought. The rules read the purchase option from the node label `eks.amazonaws.com/capacityType` (EKS managed node groups) or `karpenter.sh/capacity-type` (Karpenter), and the dashboard's **Nodes** table shows it with the price basis for every GPU node.

| Purchase option (`capacity_type`) | Price used (`price_basis`) |
|---|---|
| On-Demand (`on-demand`) | AWS public On-Demand list price for the instance type and region (`on-demand-list`) |
| Spot (`spot`) | The Spot price for the instance type and Availability Zone from EC2 `DescribeSpotPriceHistory`, when OpenCost has that permission. Otherwise the On-Demand list price (`spot-or-on-demand-list`). **If the cluster has Spot nodes, deploy OpenCost with `ENABLE_SPOT_PRICE_HISTORY=true`** (step 0). |
| Capacity Block for ML (`capacity-block`), with a rate you supply | The hourly rate from your `CAPACITY_BLOCK_RATES_FILE` for the instance type (`capacity-block-rate`). See below. |
| Capacity Block for ML (`capacity-block`), no rate supplied | On-Demand list price (`on-demand-list`). This is not what you paid for the block. |
| Karpenter `reserved` (On-Demand Capacity Reservation) | On-Demand list price (`on-demand-list`) |
| No capacity-type label (`unknown`), e.g. self-managed nodes | On-Demand list price (`on-demand-list`) |
| Any node for which OpenCost publishes no price, or 0 | No price (`none`). For example `p6e-gb200.36xlarge`, which is sold only as Capacity Blocks and has no On-Demand list price. |

**Capacity Block rates.** The AWS price list has no hourly rate for a Capacity Block; you pay an upfront fee. Copy [`recording-rules/capacity-block-rates.example.yaml`](./recording-rules/capacity-block-rates.example.yaml), set one rate per instance type (upfront fee ÷ instances ÷ hours in the block), and pass it to step 1 with `CAPACITY_BLOCK_RATES_FILE`. The rate replaces the node price for Capacity Block nodes of that instance type, so every pod, idle and per-token figure uses it. Rates are keyed by instance type only, so blocks of one instance type bought at different rates need their average.

The node price never includes Savings Plans, Reserved Instance or negotiated discounts. For billed cost, use AWS Cost and Usage Reports with [split cost allocation data for EKS](https://docs.aws.amazon.com/cur/latest/userguide/split-cost-allocation-data.html).

## Prerequisites

- A plain Amazon EKS cluster with NVIDIA GPU nodes and the NVIDIA GPU Operator (for DCGM Exporter), as described in [`eks-managed-observability`](../prometheus-grafana/eks-managed-observability/README.md#installing-dcgm-exporter).
- [`eks-managed-observability`](../prometheus-grafana/eks-managed-observability/), already installed, with DCGM metrics enabled and the Amazon Managed Grafana data source added. Note its region and CloudFormation stack name.
- At least one inference workload from [`examples/inference/vllm`](../../examples/inference/vllm/) or [`examples/inference/sglang`](../../examples/inference/sglang/). [`vllm/cosmos-reason`](../../examples/inference/vllm/cosmos-reason/kubernetes/) runs on a single A10G, L4 or L40S GPU and is the cheapest to try. Deploy it twice, in two namespaces such as `team-a` and `team-b`, by setting `NAMESPACE` in its `env_vars`. On a cluster from [`architectures/amazon-eks`](../../architectures/amazon-eks/), two changes are needed: add a toleration for the `nvidia.com/gpu` taint, and on A10G (24 GB) set `MAX_MODEL_LEN=8192`, because the default of 24576 does not leave enough KV cache memory (see [Known issues and limitations](#known-issues-and-limitations)).
- Nodes can reach the internet, because OpenCost downloads the AWS price list.
- `aws` CLI v2, `kubectl`, Helm 3, and `envsubst` (from the `gettext` package).
- For the managed backend: IAM permissions to read its CloudFormation stack and to manage rule groups namespaces in its Amazon Managed Service for Prometheus workspace (`aps:CreateRuleGroupsNamespace`, `aps:PutRuleGroupsNamespace`, `aps:DescribeRuleGroupsNamespace`, `aps:DeleteRuleGroupsNamespace`).

Pinned versions:

| Component | Version |
|---|---|
| OpenCost Helm chart | 2.5.36 (OpenCost 1.121.5; the chart pins the images by digest) |
| Load generator | `python:3.12-slim` pinned by digest, standard library only |
| Engine metric names | checked against vLLM v0.21.0 and SGLang v0.5.16 |

## Deploy

```bash
cd observability/gpu-cost-observability
export CLUSTER_NAME=<your-cluster-name>
export AWS_REGION=<cluster-region>
```

### 0. Install OpenCost

```bash
./0.deploy-opencost.sh
# To price Spot nodes from Spot price history instead of On-Demand list prices:
# ENABLE_SPOT_PRICE_HISTORY=true ./0.deploy-opencost.sh
```

The script installs OpenCost in the `opencost` namespace and waits until it publishes `node_total_hourly_cost`. It prints the GPU nodes and the hourly node prices OpenCost found.

`ENABLE_SPOT_PRICE_HISTORY=true` creates the IAM role `opencost-spot-price-history-<CLUSTER_NAME>` (override with `SPOT_ROLE_NAME`), which may only call `ec2:DescribeSpotPriceHistory`, and an EKS Pod Identity association for the `opencost` ServiceAccount. It requires the EKS Pod Identity Agent add-on, which `eks-managed-observability` installs.

### 1. Connect the Prometheus backend

```bash
export AWS_REGION_AMGP=us-east-1        # region of the AMP/AMG stack
export STACK_NAME=eks-observability     # deploy-obs.sh default
# Every scrape job you enabled with deploy-obs.sh, so it is kept:
export BASE_SCRAPE_CONFIGS="dcgm-exporter.yaml"   # e.g. "dcgm-exporter.yaml sglang.yaml efa-exporter.yaml"

./1.connect-managed-backend.sh
```

The script does two things, and re-running it updates both in place:

1. It renders the base `adot-collector-prometheus.yaml` with your `BASE_SCRAPE_CONFIGS` plus [`scrape-configs/opencost.yaml`](./scrape-configs/opencost.yaml) and [`scrape-configs/inference-services.yaml`](./scrape-configs/inference-services.yaml), and applies it.
2. It creates or updates the rule groups namespaces `gpu-cost`, `inference-engine-vllm` and `inference-engine-sglang` in the workspace, and waits until each is `ACTIVE`.

If you have Capacity Block nodes, also pass their hourly rates (see [Price basis](#price-basis)):

```bash
cp recording-rules/capacity-block-rates.example.yaml ~/capacity-block-rates.yaml   # then edit the rates
CAPACITY_BLOCK_RATES_FILE=~/capacity-block-rates.yaml ./1.connect-managed-backend.sh
```

### 2. Label the inference Services

Apply the [label convention](#label-convention) to each inference Service. For two `cosmos-reason` deployments:

```bash
./2.label-inference-service.sh team-a cosmos-reason team-a cosmos-reason1-7b vllm
./2.label-inference-service.sh team-b cosmos-reason team-b cosmos-reason1-7b vllm
```

The script adds the `awsome-distributed-ai/target-*` labels and, if the Service has none, a port named `metrics` that targets the engine's HTTP port. It doesn't change the Deployment or restart the pods.

### 3. Generate load

```bash
export TARGETS="http://cosmos-reason.team-a.svc.cluster.local:8000|nvidia/Cosmos-Reason1-7B"
./3.run-load.sh
```

The [load generator](./manifests/load-generator.yaml) sends OpenAI-compatible completion requests to each target for 30 minutes, with 8 requests in flight per target, and prints a summary every minute. Set `CONCURRENCY`, `DURATION_SECONDS` or `MAX_TOKENS` to change that. Leaving `team-b` out of `TARGETS` makes its GPU show up as idle cost.

Allow 5–10 minutes for the first data. The scrapes run every 15–60 seconds, the rules every minute, and token rates use a 5-minute window.

### 4. Open the dashboard

Import [`dashboards/gpu-cost-attribution.json`](./dashboards/gpu-cost-attribution.json) in Amazon Managed Grafana (**Dashboards** → **New** → **Import**) and select the Amazon Managed Service for Prometheus data source.

To check the data first, run these queries in Grafana **Explore**:

```promql
gpu_cost:node_per_gpu_hourly:usd     # one series per GPU node
gpu_cost:node_price_basis:info       # purchase option and price basis per GPU node
gpu_cost:pod_hourly:usd              # one series per GPU pod
inference:pod_info                   # one series per labelled inference pod
inference:usd_per_1m_output_tokens   # one series per team/model with traffic
```

The dashboard has these sections:

- **Overview.** GPU node spend per hour and projected per month, cost allocated to pods, allocated-but-idle cost, unallocated cost, and waste as a share of spend.
- **Cost attribution.** GPU cost over time by team, spend in the selected time range by team and by model, GPU cost by namespace for all GPU pods, and unattributed spend.
- **Unit economics.** Dollars per 1M output tokens by model, engine and instance type, and input and output tokens per second.
- **Idle GPU cost.** Idle cost by team, unallocated cost by node, and a table of every GPU pod with its cost, idle cost and GPU utilization.
- **Nodes.** Each GPU node with its purchase option, price basis, price, GPU count, price per GPU and unallocated cost.

Use the **Team** variable to filter the inference panels.

The screenshots below are from the end-to-end test: one `g5.12xlarge` (4 × A10G, $5.67/h On-Demand), two `cosmos-reason` deployments with one GPU each, load sent to `team-a` only, and two GPUs left unrequested.

![Overview: GPU node spend, projected monthly spend and cost allocated to pods](assets/dashboard-overview.png)

![GPU cost by team over time and spend by team in the time range](assets/dashboard-cost-by-team.png)

![GPU cost by namespace and unattributed GPU cost](assets/dashboard-namespace-unattributed.png)

![Dollars per million output tokens for team-a](assets/dashboard-cost-per-token.png)

## Other Prometheus backends

[`eks-in-cluster`](https://github.com/awslabs/awsome-distributed-ai/pull/1345) (open PR #1345) installs Prometheus and Grafana inside the cluster. It doesn't load rule files yet, so this example doesn't support it. The label convention and the recording rules are ready for it: the labels are its own opt-in convention, and the rules accept the `exported_namespace` / `exported_pod` labels its scrape jobs produce. Once it loads rule files, it needs OpenCost and the DCGM Exporter as scrape services, the inference namespaces as scrape namespaces, and the opt-in label `awsome-distributed-ai/scrape: <monitoring namespace>` on each Service (`MONITORING_NAMESPACE` in `2.label-inference-service.sh`).

## Label convention

The labels follow the opt-in convention of [`eks-in-cluster`](https://github.com/awslabs/awsome-distributed-ai/pull/1345) (open PR #1345). They go on a **Service** that selects the engine pods:

```yaml
apiVersion: v1
kind: Service
metadata:
  labels:
    awsome-distributed-ai/target-inference-engine: vllm   # selects recording-rules/engines/vllm.yaml
    awsome-distributed-ai/target-team: search-team       # who pays
    awsome-distributed-ai/target-model: llama-3.1-8b     # what is served
spec:
  ports:
  - name: metrics              # the engine's /metrics endpoint
    port: 9464
    targetPort: 8000
```

Each `awsome-distributed-ai/target-<name>` label becomes the series label `<name>`, with `-` turned into `_`. The three labels above become `inference_engine`, `team` and `model`.

Engine settings: vLLM serves `/metrics` on its API port by default. Start SGLang with `--enable-metrics`.

The Service must select the **engine pods**, the ones that hold the GPUs. A Service in front of a router selects pods with no GPU, so their tokens can't be joined to any GPU cost.

Label only one Service per engine pod. Two labelled Services that select the same pods double its token counts.

GPU pods behind unlabelled Services still appear in **GPU cost by namespace** and in **Unattributed GPU cost**.

### Which Service to label in the repository's examples

| Example | Service to label |
|---|---|
| [`vllm/cosmos-reason`](../../examples/inference/vllm/cosmos-reason/) | `cosmos-reason` |
| [`sglang/dsv4pro-b300-single-node`](../../examples/inference/sglang/dsv4pro-b300-single-node/) | `dsv4pro` |
| [`sglang/kimi2.6-h200-1p1d`](../../examples/inference/sglang/kimi2.6-h200-1p1d/) | `sglang-prefill` and `sglang-decode`. Not `prefill-headless` or `decode-headless`, which select the same pods, and not `sglang-router`. |
| [`sglang/glm5.2-b300-tp2-dp4`](../../examples/inference/sglang/glm5.2-b300-tp2-dp4/), [`sglang/dsv41flash-pd-autodiscovery`](../../examples/inference/sglang/dsv41flash-pd-autodiscovery/) | None: their only Service is the router's. Create a metrics-only Service for the engine pods (below), then label it. |
| [`sglang/qwen3.5-27b-b300-intra-pd`](../../examples/inference/sglang/qwen3.5-27b-b300-intra-pd/) | Not supported: one pod runs eight engines on eight metrics ports, which a single `metrics` port can't cover. |

A metrics-only Service for the engine pods of `glm5.2-b300-tp2-dp4`. For `dsv41flash-pd-autodiscovery`, use the selector `app: dsv41flash`, which covers both prefill and decode:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: glm52-engine-metrics
  namespace: <example namespace>
spec:
  clusterIP: None
  selector:
    app: glm52-tp2
  ports:
  - name: metrics
    port: 30000
    targetPort: 30000
```

## Add another inference engine

An engine adapter is a rule file that records three series with the labels `namespace`, `pod`, `team`, `model` and `inference_engine`:

| Series | Meaning |
|---|---|
| `inference:pod_info` | `1` for every scraped pod of this engine |
| `inference:generation_tokens:rate5m` | Output tokens per second |
| `inference:prompt_tokens:rate5m` | Input (prefill) tokens per second |

To add an engine:

1. Copy [`recording-rules/engines/vllm.yaml`](./recording-rules/engines/vllm.yaml) to `recording-rules/engines/<engine>.yaml`.
2. Change the group name, the `inference_engine` value and the three source metric names. For `inference:pod_info`, use any gauge the engine always exports.
3. Label the engine's Services with `awsome-distributed-ai/target-inference-engine: <engine>` and load the rules again.

The dashboard and `gpu-cost.yaml` need no change.

## Metric reference

All costs are in US dollars per hour unless the name says otherwise.

| Series | Labels | Meaning |
|---|---|---|
| `gpu_cost:node_list_hourly:usd` | `node`, `instance_type`, `region` | Price OpenCost publishes for each GPU node |
| `gpu_cost:node_hourly:usd` | `node`, `instance_type`, `region` | Node price used for all cost figures: the supplied Capacity Block rate, or the OpenCost price |
| `gpu_cost:node_gpu_capacity:count` | `node`, `instance_type`, `region` | GPUs on the node |
| `gpu_cost:node_per_gpu_hourly:usd` | `node`, `instance_type`, `region` | Node price / GPU count |
| `gpu_cost:node_capacity_type:info` | `node`, `capacity_type` | Purchase option (value 1), one series per node |
| `gpu_cost:node_price_basis:info` | `node`, `capacity_type`, `price_basis` | Purchase option and price basis (value 1) |
| `gpu_cost:capacity_block_hourly:usd` | `instance_type` | Optional, supplied by you: Capacity Block rate |
| `gpu_cost:pod_gpu_allocation:count` | `namespace`, `pod`, `node` | GPUs the pod requested |
| `gpu_cost:pod_hourly:usd` | `namespace`, `pod`, `node`, `instance_type`, `region` | GPUs requested × price per GPU |
| `gpu_util:pod:ratio` | `namespace`, `pod` | Average GPU utilization of the pod's GPUs, 0–1, from `DCGM_FI_DEV_GPU_UTIL_RATIO` (DCGM Exporter 4.9.0 and later) or `DCGM_FI_DEV_GPU_UTIL` / 100 (earlier versions) |
| `gpu_cost:pod_idle_hourly:usd` | as `gpu_cost:pod_hourly:usd` | Pod GPU cost × (1 − utilization) |
| `gpu_cost:node_unallocated_hourly:usd` | `node`, `instance_type`, `region` | Unrequested GPUs × price per GPU |
| `inference:pod_hourly:usd` | pod cost labels + `team`, `model`, `inference_engine` | GPU cost of each inference pod |
| `inference:pod_output_tokens_per_hour` | `namespace`, `pod`, `team`, `model`, `inference_engine`, `node`, `instance_type` | Output tokens per hour |
| `inference:usd_per_1m_output_tokens` | `team`, `model`, `inference_engine`, `instance_type` | Total GPU cost / total output tokens × 10⁶, over the last 5 minutes |

The rules have unit tests with synthetic series for both label shapes, the price basis (including Capacity Block rates and a second `kube_node_labels` source) and the dashboard's spend-in-range and waste expressions, in [`recording-rules/tests/rules.test.yaml`](./recording-rules/tests/rules.test.yaml). Run them from `recording-rules/`:

```bash
docker run --rm -v "$PWD:/rules" -w /rules --entrypoint promtool \
  prom/prometheus:v3.5.0 test rules tests/rules.test.yaml
```

## Known issues and limitations

- **SageMaker HyperPod EKS is not supported yet.** HyperPod nodes report `ml.*` instance types, which are not in the EC2 price list OpenCost reads, so their prices are missing or wrong.
- **Spot prices.** The dashboard can't tell whether OpenCost found a Spot price or fell back to the On-Demand list price, because OpenCost publishes only the price it used. To check, look for `Using spot price history data for node` in `kubectl -n opencost logs deployment/opencost -c opencost`.
- **OpenCost read in step 0.** The script reads OpenCost through the API server's service proxy, so the control plane must reach port 9003 on the OpenCost pod. The EKS cluster security group allows this; a node security group that admits the control plane only on a few ports may not, and the script then reports a timeout. OpenCost itself still works, because the collector scrapes it from inside the cluster.
- **Price list access.** Without internet egress from the nodes, OpenCost can't download the AWS price list, and node prices are missing or use OpenCost's defaults.
- **GPU utilization is coarse.** DCGM's GPU utilization (`DCGM_FI_DEV_GPU_UTIL_RATIO` from DCGM Exporter 4.9.0, `DCGM_FI_DEV_GPU_UTIL` before) is the share of time any kernel was running, not how much of the GPU was used. A GPU can show 100% while doing little work, so treat idle cost as a lower bound on waste.
- **DCGM pod mapping.** Idle cost needs the DCGM Exporter's GPU-to-pod mapping (the GPU Operator default). Without it, idle cost is $0 and **Waste** shows only the unallocated share.
- **OpenCost restarts.** Collector mode keeps its short history in memory. That only affects the OpenCost UI and API; the cost series used here are stored in Prometheus.
- **OpenCost UI.** The UI has no authentication and no Ingress here. To view it, run `kubectl -n opencost port-forward service/opencost 9090:9090`, which listens on `127.0.0.1` only, and open `http://localhost:9090`.
- **`cosmos-reason` on the `amazon-eks` stack.** Its manifest tolerates only the HyperPod taint, so on that stack's GPU nodes (taint `nvidia.com/gpu=true:NoSchedule`) the pods stay Pending. Add the toleration after applying it:

  ```bash
  kubectl -n "$NAMESPACE" patch deployment cosmos-reason --type json -p \
    '[{"op":"add","path":"/spec/template/spec/tolerations/-","value":{"key":"nvidia.com/gpu","operator":"Exists","effect":"NoSchedule"}}]'
  ```

  On A10G, vLLM v0.21.0 fails at startup with `ValueError: To serve at least one request with the models's max seq len (24576)` unless `MAX_MODEL_LEN` is 8192 or lower.
- **Spend in a time range** sums the recording rules' 1-minute samples and divides by 60. It assumes the rules' `interval: 1m`; change the divisor if you change the interval.
- **Re-applying an example's manifest** keeps the labels and the `metrics` port added in step 2, because `kubectl apply` leaves fields it did not set. Deleting and recreating the Service removes them; run step 2 again.

## Cleanup

```bash
# Also set AWS_REGION_AMGP, STACK_NAME and BASE_SCRAPE_CONFIGS to remove the
# scrape jobs and recording rules.
./cleanup.sh
# If you deployed with ENABLE_SPOT_PRICE_HISTORY=true, run it the same way
# (with the same SPOT_ROLE_NAME, if you set one):
# ENABLE_SPOT_PRICE_HISTORY=true ./cleanup.sh
```

This deletes the load generator and OpenCost. With `AWS_REGION_AMGP` and `STACK_NAME` set, it also removes the cost scrape jobs from the ADOT collector and deletes the rule groups namespaces, including `capacity-block-rates`. Only with `ENABLE_SPOT_PRICE_HISTORY=true` does it delete the Spot price history role and its Pod Identity association, so cleaning up one cluster never removes another cluster's role. It asks for confirmation first.

Delete the dashboard in Grafana by hand. The Prometheus/Grafana backend and the inference examples stay; remove them with their own cleanup steps.
