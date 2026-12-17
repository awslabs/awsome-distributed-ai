<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# Amazon Ergo on p6-b200: aggregated or prefill/decode serving on one or more nodes (EKS)

Amazon Ergo (1.1T MoE, MXFP4) served on one or more `p6-b200.48xlarge` nodes behind one router, in either of two layouts:

- **Aggregated (`LAYOUT=agg`)**: `AGG_REPLICAS` identical engines, each serving whole requests with chunked prefill. The router's `cache_aware` policy sends a request to the engine holding its longest cached prefix unless the engines' loads diverge, when it balances load instead.
- **Prefill/decode disaggregated (`LAYOUT=pd`)**: `PREFILL_REPLICAS` prefill engines and `DECODE_REPLICAS` decode engines. The router picks the prefill engine with the same `cache_aware` policy and the decode engine by `power_of_two` (the less loaded of two picked at random). The KV cache moves from prefill to decode over NIXL with the LIBFABRIC backend through EFA.

The engines are SGLang and the router is sgl-router. One template, [`engine.yaml`](engine.yaml), serves every role, and [`router-agg.yaml`](router-agg.yaml) or [`router-pd.yaml`](router-pd.yaml) is the router of the layout. The same files run 2 aggregated engines on 2 nodes or 2 prefill and 2 decode engines of 4 GPUs each on the same 2 nodes; nothing in the templates names a node count.

## How this relates to the other Ergo and PD examples

| Example | What it covers |
|---|---|
| [`use-cases/disaggregated-inference-prefill-decode`](../../../use-cases/disaggregated-inference-prefill-decode) | A lab that compares one fixed unified layout with one fixed prefill/decode layout of SGLang, for when to split prefill from decode. Its measurement harness is the base of [`measure/`](measure) here |
| [`sglang/dsv41flash-pd-autodiscovery`](../dsv41flash-pd-autodiscovery) | DeepSeek-V4.1-Flash on B200 as prefill/decode with one engine per pod, prefill and decode scaled independently, and sgl-router discovering the engines; one set of manifests for each KV transport, NIXL over EFA or over NVLink |
| This example | One model, Amazon Ergo, on `p6-b200.48xlarge`, any number of engines per role on one or more nodes, agg and PD from one engine template |

This example is a directory of its own, not an extension of the use case, for these reasons:

1. **A router in front of any layout.** The use case pairs two fixed layouts (two unified replicas behind a round-robin Service, and one prefill and one decode worker). Here one router discovers the engines by label, so one template serves agg and PD at any replica count across nodes, and a layout change is one `./3.deploy.sh apply`.
2. **One model and one instance type.** The scripts serve Amazon Ergo on `p6-b200.48xlarge`, which fixes the model-specific pieces (the image pins, the MoE backend, the KV cache sizing) to one tested combination instead of a parameter of the lab.
3. **Measurement inside the cluster, from NVIDIA AIPerf.** The use case drives the load from outside the cluster with its own open-loop client. Here NVIDIA AIPerf 0.15.0 runs as a Job inside the cluster, with a prompt of its own for every call; every call it makes is counted with its failure kind, a snapshot of the engine and router pods before and after the run catches a pod that changed during it, and for PD the EFA RDMA byte counters of the prefill engines' nodes show that the KV cache crossed EFA. [`measure/README.md`](measure/README.md) says how a run is decided.
4. **Per-role KV cache sizing after CUDA-graph capture.** Each engine sizes its KV pool from the memory left after it has captured its CUDA graphs (see [Memory](#memory)), which a decode engine of Ergo needs to start at all at a fraction that leaves room for the other roles.

`sglang/dsv41flash-pd-autodiscovery` shares the engine, the instance type and the router discovery, and its manifests scale prefill and decode independently. It is not extended either, because what this example adds sits outside its manifests: an agg layout from the same template, a choice of `TP_SIZE`, an `apply` that checks the layout fits on the given nodes before it replaces anything and fails with the scheduler's reason, the KV cache sizing per role, and the measurement with its EFA check. Adding these to it would give that directory the scripts of this one.

The use case's files are not changed by this example.

## Support matrix

`./3.deploy.sh apply` deploys any replica counts at `TP_SIZE` 4 or 8 on any number of nodes; nothing in the scripts or templates lists layouts or node counts. The router finds engines by label (`--service-discovery` with `--selector`, or `--prefill-selector` and `--decode-selector` for PD), and the scheduler decides whether a layout fits on the nodes you give it, so a larger layout needs no change here.

What has to work for an arbitrary layout is a small set of properties, and the table below lists each property with the layouts that exercised it. A new layout adds a name to a cell, not a row. Every layout listed was deployed with `./3.deploy.sh apply` on one to four `p6-b200.48xlarge` nodes, with `MOE_A2A_BACKEND=none` and `MEM_FRACTION_STATIC` unset, and served a smoke load with no failed call; layouts marked with `*` also served a sweep of rates. For PD, the KV bytes are what the EFA counters of the engines' nodes moved for one request. The runs show that each layout serves correctly, not which is faster. They were made before decode engines kept memory for the sampler outside the KV pool (see [Memory](#memory)); with that, pd 1+1 at `TP_SIZE=8` passed `./4.measure.sh smoke` again, and pd 3+1 at `TP_SIZE=4` served the load described there. The current `./4.measure.sh` has passed `smoke` and `full` on pd 1+1 at `TP_SIZE=8` and `smoke` on agg 2 at `TP_SIZE=8`, and `smoke` on pd 2+2 at `TP_SIZE=4`, where the two prefill engines are on different nodes and the EFA counters of both nodes moved.

| Property | Layouts that exercised it | Result |
|---|---|---|
| One engine per node (`TP_SIZE=8`), aggregated | agg 1\*, 2\*, 3, 4\* | PASS |
| Two engines per node (`TP_SIZE=4`), aggregated | agg 4\* (2 nodes), 8 (4 nodes) | PASS |
| PD with the KV cache crossing nodes over EFA | `TP_SIZE=8`: pd 1+1\*, 1+2, 1+3, 2+2\*; `TP_SIZE=4`: pd 1+1\* | PASS; 83,898,880 B (`TP_SIZE=8`) and 83,892,480 B (`TP_SIZE=4`) per request |
| PD with prefill and decode on the same node | `TP_SIZE=4`: pd 2+2\* (2 nodes), 3+3 (3 nodes), 4+4 (4 nodes) | PASS; 83,892,480 B per request |
| Unequal prefill and decode counts | pd 1+2, 1+3 (`TP_SIZE=8`) | PASS |

Not covered:

| Item | Status |
|---|---|
| Layouts not named in the table, such as pd 2+1 or unequal counts at `TP_SIZE=4`, and more than four nodes | Deployed by `apply` like any other layout; not checked with `./4.measure.sh` |
| `MOE_A2A_BACKEND=deepep_v2` | Selectable; not in the matrix |
| The steps below without `TOLERATIONS` and `NODE_NAMES`, on GPU nodes that carry only the `nvidia.com/gpu` taint | Rendered only; the nodes used carry two more taints and are shared, so every run set both |
| A cluster created from [`architectures/amazon-eks`](../../../../architectures/amazon-eks), or SageMaker HyperPod EKS | Not run. HyperPod is expected to work with `NVME_HOST_PATH=/opt/dlami/nvme` |
| NCCL GIN type `5` (EFA GDA) for DeepEP v2 | Does not work; see [Notes](#notes) |
| One engine spanning two nodes (`TP_SIZE=16`), pipeline parallelism | Not supported by these templates |

## Files

| File | What |
|---|---|
| [`0.preflight.sh`](0.preflight.sh) | Checks that the cluster has Ready nodes with the GPUs and EFA devices, and that the client has the tools |
| [`1.build-image.sh`](1.build-image.sh) | Builds the engine image and pushes it to ECR; prints the image by digest |
| [`2.stage-model.sh`](2.stage-model.sh), [`model/`](model) | Copies the checkpoint from S3 to each node's instance-store NVMe once, with a DaemonSet |
| [`3.deploy.sh`](3.deploy.sh) | Renders and applies the layout in the environment: `render` or `apply` |
| [`4.measure.sh`](4.measure.sh), [`measure/`](measure) | Sends load through the router from an NVIDIA AIPerf Job in the cluster, checks the layout before and after and, for PD, the EFA transport, and reports a verdict: `smoke` or `full` |
| [`tempo.yaml`](tempo.yaml) | Grafana Tempo, deployed only with `TRACE=on` to collect the engines' spans (see [Tracing](#tracing)) |
| [`5.cleanup.sh`](5.cleanup.sh) | Removes everything steps 2 to 4 created; the staged weights stay on the nodes |
| [`engine.yaml`](engine.yaml) | One engine role (`agg`, `prefill` or `decode`): a Service whose labels the router matches, and a Deployment of identical engines. Its entrypoint script builds the `sglang serve` command line |
| [`router-agg.yaml`](router-agg.yaml), [`router-pd.yaml`](router-pd.yaml) | sgl-router with namespace-scoped, read-only discovery RBAC, selecting the agg or the prefill and decode engines |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Why the example is built this way |

## Prerequisites

The cluster has to provide the pieces in the table. A cluster created from [`architectures/amazon-eks`](../../../../architectures/amazon-eks) with `GpuInstanceType=p6-b200.48xlarge` and `GpuNodeCount` set to the number of nodes provides all of them; on any other cluster, check each row, because the example installs none of them itself.

| Requirement | Why | `architectures/amazon-eks` | Any other cluster |
|---|---|---|---|
| Kubernetes 1.26 or later | `nodeTaintsPolicy` in the spread constraint | Yes | Upgrade the cluster |
| Ready `p6-b200.48xlarge` nodes, as many as the layout needs, in one Availability Zone, in a security group that allows all traffic between its members | EFA traffic stays within one AZ and needs the [EFA security group rules](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start.html#efa-start-security) | Yes | Add a node group with one EFA interface per network card ([EFA on EKS](https://docs.aws.amazon.com/eks/latest/userguide/node-efa.html)) |
| Each node advertises `nvidia.com/gpu: 8` and `vpc.amazonaws.com/efa: 8` | The engines request both | Yes | Install the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) or the GPU Operator, and the [EFA device plugin](https://github.com/aws/eks-charts/tree/master/stable/aws-efa-k8s-device-plugin) |
| Each node's instance-store NVMe mounted at `NVME_HOST_PATH` | The weights (about 630 GB) are copied there once per node and read from there at every engine start; the root volume cannot hold them | Yes, assembled as RAID0 at `/mnt/k8s-disks/0` | `localStorage: strategy: RAID0` in the nodeadm `NodeConfig`, or `instanceStorePolicy: RAID0` on a Karpenter `EC2NodeClass` (both mount at `/mnt/k8s-disks/0`); `/opt/dlami/nvme` on SageMaker HyperPod EKS |
| The Amazon Ergo checkpoint under an S3 prefix, `WEIGHTS_S3_PREFIX/MODEL_NAME` | The weight stager copies it from there | Not provided | Upload the checkpoint once, for example with `aws s3 sync` |
| The EKS Pod Identity Agent add-on, and an IAM role that can read that prefix | The weight stager reads S3 with Pod Identity credentials; step 2 associates the role with the stager's ServiceAccount | The add-on, yes; the role is yours | `aws eks create-addon --cluster-name "$CLUSTER_NAME" --addon-name eks-pod-identity-agent` |
| Egress from the pods to `nvcr.io` and Docker Hub | The harness Job of step 4 runs NVIDIA's AIPerf image from `nvcr.io`, and on a PD layout the EFA counter readers run the `python` image from Docker Hub, both by digest | Yes, through the NAT gateway | Allow both, or mirror the two images |
| The namespace admits `hostPath` volumes, and for `./4.measure.sh` on a PD layout also `hostNetwork` | The engines, the router, the stager and the harness read the weights from `NVME_HOST_PATH`; the EFA counter readers run on the host network, the only network namespace in which a pod sees the devices' `hw_counters`. Both are outside the Pod Security Standards `baseline` level | Yes, unless the namespace carries a `pod-security.kubernetes.io/enforce` label | Label the namespace `pod-security.kubernetes.io/enforce=privileged`, or exempt it from your admission policy |

On the client, the machine you run the commands below from: `kubectl` for the cluster, the AWS CLI, `envsubst` (GNU gettext), Python 3 and `tar` for step 4, and Docker for step 1. The commands below run from this directory.

The steps need these Kubernetes permissions, where apply means get, create and patch, and delete by label means list and delete. Everything except reading nodes is inside `NAMESPACE`: the built-in `admin` ClusterRole bound in the namespace covers steps 3 to 5, and reading nodes, which is cluster-scoped, is needed by step 0 and is optional in steps 3 and 4. Without it, step 0 reports that one check as FAIL and the other checks still run. Step 3 creates a Role for the router (get, list and watch on pods, Services and EndpointSlices), and Kubernetes lets a user create a Role only with permissions the user holds or with escalate on Roles, and bind it only with those permissions or with bind on that Role.

| Step | Permissions |
|---|---|
| 0 | get on ServiceAccounts (the namespace's `default`, to see that the namespace exists); list on nodes; create, get, list and delete on pods, get on `pods/log` and list on events, for the `NVME_HOST_PATH` check; the check on creating Deployments asks the API server and needs no permission of its own |
| 2 | get and create on ServiceAccounts; apply on DaemonSets, and list and watch on them for `rollout status`. The Pod Identity association before it is an AWS call (`eks:CreatePodIdentityAssociation`) |
| 3 | apply on Deployments, Services, ServiceAccounts, Roles and RoleBindings, and with `TRACE=on` on ConfigMaps and NetworkPolicies; delete by label on Deployments and Services, and on ConfigMaps and NetworkPolicies to remove Tempo; list on pods; list and watch on Deployments for `rollout status`. list on nodes is optional: without it the capacity check before apply is skipped |
| 4 | get, list and watch on Deployments; get and list on pods; create, get and delete on ConfigMaps; apply, get, list and delete on Jobs; apply, delete, list and watch on DaemonSets; get on `pods/log`; get on `pods/proxy`, which reads each engine's count of finished requests from its `/metrics`; create on `pods/exec`, which copies the results out and, for PD, reads the engines' launch plans and the EFA counters. get on nodes is optional: without it the snapshots carry no region |
| 5 | delete by label on Deployments, Services, ServiceAccounts, Roles, RoleBindings, ConfigMaps, NetworkPolicies, Jobs, DaemonSets and pods (the preflight check pods); delete on ConfigMaps; list and watch on pods |

## Steps

Set the values every step shares; `WEIGHTS_S3_PREFIX` is the prefix that holds the `Ergo/` checkpoint directory, and `STAGER_ROLE_ARN` the IAM role that can read it. `TOLERATIONS` and `NODE_NAMES` are optional: if the GPU nodes carry taints other than `nvidia.com/gpu`, export `TOLERATIONS`, a YAML flow list that replaces the default; if other workloads can use the same nodes, export `NODE_NAMES`, comma-separated values of the nodes' `kubernetes.io/hostname` label that this layout may use. Without `NODE_NAMES` the spread constraint counts nodes another workload has filled, and engines that would have to double up on a free node stay Pending.

```bash
export AWS_REGION=us-east-1
export CLUSTER_NAME=my-cluster
export NAMESPACE="${NAMESPACE:-ergo}"
export ROUTER_IMAGE=lmsysorg/sgl-router@sha256:461d547638d07c7f6097d4809823239bc932a58b3af869fb3e2a4f548dee969f
export WEIGHTS_S3_PREFIX="s3://ergo-weights-$(aws sts get-caller-identity --query Account --output text)/Amazon-FMR"
export STAGER_ROLE_ARN="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/ergo-model-stager"
export INSTANCE_TYPE=p6-b200.48xlarge
export NVME_HOST_PATH=/mnt/k8s-disks/0
export MODEL_NAME=Ergo
export SERVED_MODEL_NAME=amazon-ergo
export KV_CACHE_DTYPE=fp8_e4m3
echo "NAMESPACE=$NAMESPACE"
```

`NAMESPACE` keeps a value already exported in the shell, and the line above prints the one every step will use; `./5.cleanup.sh` deletes this example's objects there. The namespace must exist. Creating one needs create on namespaces, which is cluster-scoped, so on a shared cluster a cluster administrator runs this once and you skip it; it changes nothing when the namespace exists:

```bash
kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
```

Every script passes `NAMESPACE` to each `kubectl` call itself and never changes your kubeconfig's current context. Use a namespace of its own: `./5.cleanup.sh` removes everything in it that carries this example's labels. If Karpenter provisions the GPU nodes, give its NodePool a limit of the number of nodes you mean to use: engines that wait for GPUs are Pending pods, and Karpenter would launch nodes for them that have no staged weights.

**0. Preflight.** Checks that the API server answers, that you may create Deployments in `NAMESPACE`, that at least one node of the type is Ready with 8 GPUs and 8 EFA devices, that `NVME_HOST_PATH` is a mount point on every such node `NODE_NAMES` allows (a short pod per node reads its own mount table), and that the tools are on the client:

```bash
./0.preflight.sh "$INSTANCE_TYPE" 8 8 envsubst aws docker
```

**1. Build the engine image.** Builds on the pinned base image and pushes to the ECR repository `ergo-sglang`; the last line is the image by digest:

```bash
export ENGINE_IMAGE="$(./1.build-image.sh | tail -n 1)"
echo "$ENGINE_IMAGE"
```

**2. Stage the weights** on every node an engine can land on, and wait until each stager pod is Ready, which it becomes only after its copy has been checked against the S3 object count. The repository's shared stager, [`../download-model-daemonset.yaml`](../download-model-daemonset.yaml), downloads a Hugging Face repository into the Hugging Face cache layout; Ergo's weights are read from S3 and staged as a plain directory, so this example has its own stager. The first command lets the stager's ServiceAccount use the role; skip it if the association exists:

```bash
aws eks create-pod-identity-association --cluster-name "$CLUSTER_NAME" --namespace "$NAMESPACE" --service-account model-stager --role-arn "$STAGER_ROLE_ARN"
./2.stage-model.sh "${WEIGHTS_S3_PREFIX}/${MODEL_NAME}" "$MODEL_NAME" "$INSTANCE_TYPE"
kubectl -n "$NAMESPACE" rollout status daemonset/model-stager-ergo --timeout=90m
```

A stager that cannot start waits rather than fails: with `NVME_HOST_PATH` missing its pod stays in `ContainerCreating`, and without a Pod Identity association in this namespace it restarts. If `kubectl -n "$NAMESPACE" get pods -l app=model-stager` shows either after a minute or two, look at the pod's events and log.

**3. Deploy a layout.** One prefill and one decode engine, one per node:

```bash
export LAYOUT=pd PREFILL_REPLICAS=1 DECODE_REPLICAS=1 TP_SIZE=8
./3.deploy.sh apply
kubectl -n "$NAMESPACE" rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=70m
```

Two aggregated engines, one per node, replacing the layout above:

```bash
export LAYOUT=agg AGG_REPLICAS=2 TP_SIZE=8
./3.deploy.sh apply
kubectl -n "$NAMESPACE" rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=70m
```

`./3.deploy.sh render` prints the manifests instead of applying them, for any layout, including each engine's entrypoint script that builds the `sglang serve` command line; the final command line is the first line of each engine's log. `apply` first checks that the nodes the layout may use could fit it even if empty and has the API server check the new manifests; only then does it remove the engines of any role the new layout does not use and of any other `TP_SIZE`, apply the rest, and wait up to `SCHEDULE_TIMEOUT` for every new pod to be scheduled, printing how to go back if one is not. When a check before the change fails, nothing is changed.

**4. Measure.** `smoke` sends one rate for 30 seconds and checks the run; `full` runs the rates of `MEASURE_RATES` for `MEASURE_DURATION_S` each:

```bash
./4.measure.sh smoke
```

The script reads the layout from the running engine pods, not from `LAYOUT`, and the router's idle timeout and circuit-breaker wait from the router Deployment. For PD it reads the EFA counters before the first rate. It then runs one `aiperf profile` per rate of `MEASURE_RATES` in a Job inside the cluster, each rate with its own warmup, its own random seed and a prompt for every call, so that no prompt reaches the engines' prefix cache twice. After the last rate it copies the results out, for PD reads the EFA counters again, compares the engine and router pods with the snapshot taken before, and decides the verdict. The results land in `results/<run name>/`; an existing directory of that name is refused, so a finished run is not overwritten:

| File | What it holds |
|---|---|
| `run.json` | The mode, rates, duration, tokens, warmup, seed base, pinned AIPerf version and router settings the run used |
| `postprocess.json` | Per rate: calls, successes, cancellations, failures by kind, worst gap between chunks, time to first token, AIPerf's goodput, and the reasons the rate is invalid |
| `r<rate>/aiperf/`, `r<rate>/aiperf.log`, `r<rate>/exit-code` | AIPerf's own output directory (per-call export, summary, prompts), its log, and its exit status |
| `transport-baseline.json`, `verify-transport.json` | PD only: launch plans, placement, counters before and after, and the status |
| `snapshot-before.json`, `snapshot-after.json`, `snapshot-compare.json` | The engine and router pods and the router settings, and what changed between the two |
| `result.json` | The verdict and its reasons, and how many requests each serving engine finished during the run |

The last line printed is the verdict, and the exit status is 0 for PASS and 1 for FAIL; an input error, a harness error, or a router that never counts every serving engine stops the script with exit status 2 before a verdict:

```text
{"result": "PASS"}
```

Calls that the router ended after its idle timeout, as a queue does at an offered rate the layout cannot sustain, and 503s while its circuit breaker is open are counted and reported in `full`, not failures of the run; in `smoke`, which asks whether the layout serves, any failed call fails the run. Any other failed call makes its rate invalid and the run FAIL. [`measure/README.md`](measure/README.md) lists every rule. `full` is a measurement on one cluster, not a benchmark result.

**5. Clean up.** Removes the engines, the router, Tempo, the harness and the stagers in `NAMESPACE`:

```bash
./5.cleanup.sh
```

What stays: the staged weights on each node's NVMe under `NVME_HOST_PATH/models` (a later `./2.stage-model.sh` skips the copy), the stager's ServiceAccount and its Pod Identity association, the namespace, the image in ECR and the local `results/`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ENGINE_IMAGE`, `ROUTER_IMAGE` | (required) | Images, preferably by digest |
| `INSTANCE_TYPE` | (required) | Node type, `p6-b200.48xlarge` |
| `NVME_HOST_PATH` | (required; `2.stage-model.sh` defaults to `/mnt/k8s-disks/0`) | Node path of the instance-store NVMe |
| `MODEL_NAME`, `SERVED_MODEL_NAME` | (required) | Checkpoint directory name under `NVME_HOST_PATH/models`, and the model name the API serves |
| `AWS_REGION`, `IMAGE_TAG` | (required), `ergo-nixl1.6.0` | `1.build-image.sh` only: ECR Region and the tag it pushes |
| `STAGER_SERVICE_ACCOUNT`, `MODEL_S3_REGION` | `model-stager`, `AWS_REGION` | `2.stage-model.sh` only: the stager's ServiceAccount, and the bucket's Region |
| `LAYOUT` | (required) | `agg` or `pd` |
| `AGG_REPLICAS` / `PREFILL_REPLICAS`, `DECODE_REPLICAS` | (required) | Engines per role |
| `TP_SIZE` | (required) | GPUs per engine, `4` or `8`; `ep-size` follows it. `8` is one engine per node, `4` is two. Ergo does not fit on fewer GPUs |
| `NAMESPACE` | the kubeconfig's current-context namespace, else `default`; `5.cleanup.sh` has no default and requires it | Namespace every script targets |
| `SCHEDULE_TIMEOUT` | `120` | `apply` only: seconds to wait for every new pod to be scheduled before failing, counted once the replaced pods are gone (up to 600 s more) |
| `MEM_FRACTION_STATIC` | `auto` | See [Memory](#memory); a fraction pins `--mem-fraction-static` on every engine |
| `DECODE_MAX_RUNNING_REQUESTS` | `512` | Requests one decode engine runs at a time, and its largest decode CUDA graph batch |
| `CHUNKED_PREFILL_SIZE` | SGLang decides; with `deepep_v2`, `8192` at `TP_SIZE=8` and `4096` at `TP_SIZE=4` | Prefill chunk of agg and prefill engines |
| `MOE_A2A_BACKEND` | `none` | MoE token exchange inside each engine: `none` or `deepep_v2` (DeepEP v2 in direct mode, on GIN type `2`) |
| `KV_CACHE_DTYPE` | (required) | KV cache data type, `fp8_e4m3` for Ergo |
| `TRACE` | `off` | `3.deploy.sh` only: `on` also deploys Grafana Tempo (`tempo.yaml`) in the namespace, and every engine exports the OpenTelemetry spans of each call to it under the service name `sglang-<role>`, tagged with the call's `rid` and the engine's pod name. `off` deploys no Tempo and removes one left by an earlier `on`. See [Tracing](#tracing) |
| `CPU_PER_ENGINE`, `MEMORY_PER_ENGINE` | `32`, `256Gi` | Pod requests per engine |
| `TOLERATIONS` | the `nvidia.com/gpu` taint | Tolerations for every pod |
| `NODE_NAMES` | any node of `INSTANCE_TYPE` | `kubernetes.io/hostname` values of the nodes the pods may land on |
| `MEASURE_RATES`, `MEASURE_DURATION_S` | `smoke`: `1`, `30`; `full`: `0.5 1 2 4`, `120` | `4.measure.sh` only: offered tasks per second, and seconds per rate |
| `MEASURE_ISL`, `MEASURE_OSL` | `1000`, `200` | `4.measure.sh` only: input and output tokens per request AIPerf synthesizes |
| `MEASURE_WARMUP_COUNT` | `10` | `4.measure.sh` only: requests discarded before each rate is scored |
| `MEASURE_SEED_BASE` | The run's start time in seconds | `4.measure.sh` only: the first rate's `--random-seed`; each later rate adds one. Set it to send the prompts of an earlier run again |
| `MEASURE_TTFT_GOODPUT_MS`, `MEASURE_ITL_MEAN_GOODPUT_MS` | `2000`, `100` | `4.measure.sh` only: AIPerf's own `--goodput` ceilings |
| `MEASURE_TIMEOUT_S` | `7200` | `4.measure.sh` only: seconds to wait for the measurement Job. A value below what the rates can take is refused before the Job is created |
| `MEASURE_ROUTER_WAIT_S` | `600` | `4.measure.sh` only: seconds the Job waits, before the first rate, for the router to register every serving engine and answer a completion |
| `MEASURE_TRACE_WAIT_S` | `180` | `4.measure.sh` only: with traced engines, how long the Job keeps asking Tempo, over all rates together, for calls it does not yet show in every serving role |
| `RUN_NAME`, `RESULTS_DIR` | `ergo-<layout>-<time>`, `./results` | `4.measure.sh` only: the Job's name and where its results go |

## Tracing

Every run checks that each serving engine finished at least one request, from SGLang's own counter, at no cost to latency. Tracing adds, call by call, which prefill and which decode engine served a request. It is off by default, because recording a span for every call lengthens the engines' inter-token latency under load. Use it for a short check, not for a measurement. Each change of `TRACE` changes the engines' pod template, so `apply` restarts every engine, with a cold start (about 6 minutes) during which a one-replica role does not serve:

```bash
TRACE=on ./3.deploy.sh apply
kubectl -n "$NAMESPACE" rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=70m
./4.measure.sh smoke
TRACE=off ./3.deploy.sh apply
```

With `TRACE=on`, `3.deploy.sh` also applies `tempo.yaml`: a single Grafana Tempo pod, pinned by digest, running as Tempo's own non-root user with a read-only root file system, its spans in an emptyDir, and a NetworkPolicy that lets only the engines send spans (port 4317) and only the measurement Job read them (port 3200), where the cluster's network plugin enforces NetworkPolicy. The engines' `TRACE_ENDPOINT` points at it, and each engine starts SGLang with `--enable-trace --otlp-traces-endpoint ergo-b200-tempo:4317 --otlp-service-name sglang-<role>` and `OTEL_RESOURCE_ATTRIBUTES=k8s.pod.name=<pod>`.

`4.measure.sh` needs no setting of its own: it reads from the engines whether they trace. When they do, the Job asks Tempo, after the rates, for the spans of every successful call by the `rid` AIPerf gave it, and the run FAILs unless every successful call has a span from each serving role (`agg`, or `prefill` and `decode`), each from a pod that was serving that role when the run started. `result.json` gives `trace_status` (`JOINED`, `NOT_JOINED`, `MISSING`, `NOT_CHECKED`, or `n/a` when the engines do not trace), and `trace` the number of calls checked, the spans per pod and examples of any problem. A `full` run on traced engines prints a warning; the Job asks Tempo once per successful call, eight at a time, within `MEASURE_TRACE_WAIT_S`, so a `full` run needs a larger value or its calls not yet asked count as missing. `./5.cleanup.sh` removes Tempo with the rest.

The join is by attribute, not by trace: AIPerf sends no `traceparent`, so a PD call leaves one trace per role, and the two are matched by the `rid` attribute that sgl-router forwards unchanged to both legs.

With `TRACE=on`, `./4.measure.sh smoke` on pd 1+1 at `TP_SIZE=8` passed with `trace_status` `JOINED`: each of the 20 successful calls had one span from the prefill pod and one from the decode pod. With Tempo scaled to zero, the same run failed with `trace_join_missing` and `trace_query_failed`, and after `TRACE=off ./3.deploy.sh apply` it passed with `trace_status` `n/a` and no Tempo objects left.

## Memory

With `MEM_FRACTION_STATIC=auto` the engines run with SGLang's post-capture KV sizing (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1`): an engine reserves address space for its KV pool, captures its CUDA graphs and warms up its kernels, and only then backs the pool with the memory actually left. The memory those steps take is measured, not estimated up front, which is what a fixed fraction gets wrong in both directions on Ergo: a decode engine given SGLang's up-front estimate fails at start-up, and a fraction low enough for every role leaves much of the GPU unused. Ergo mixes full-attention layers with sliding-window (SWA) layers, and SGLang sizes them as two pools; the counts below are `full_layer_tokens`, the full-attention pool's size, from SGLang's `Post-capture KV sizing` log line. A decode engine's full-attention KV pool held these many tokens; the `auto` counts for `deepep_v2` were measured before decode engines kept memory for the sampler outside the pool (the last item below), so a decode engine gets fewer now:

| Decode engine | `MEM_FRACTION_STATIC` fixed | `auto` |
|---|---|---|
| `TP_SIZE=4`, `none` | 437,696 at `0.90` | 994,688 |
| `TP_SIZE=4`, `deepep_v2` | fails at start-up at `0.887` | 1,345,856 |
| `TP_SIZE=8`, `none` | 5,136,704 at `0.80` | 22,125,696 |
| `TP_SIZE=8`, `deepep_v2` | (not measured) | 22,245,952 |

Four settings come with it:

- A decode engine runs every batch through a captured CUDA graph only up to the largest graph batch size; when it admits more requests than that, post-capture sizing keeps eager-mode memory aside for the rest and the pool shrinks to a sixth or less, so the decode engine's request limit and its largest graph batch are both `DECODE_MAX_RUNNING_REQUESTS`.
- An agg or prefill engine with a prefill CUDA graph (`deepep_v2`) gets `--mem-fraction-static 0.95`, which with post-capture sizing means "leave 5% of the memory available before the weights load free after the pool"; left to its own choice, such an engine at `TP_SIZE=8` ran out of memory under sustained load, in memory its graph runner and late-loaded Triton kernels allocate outside the captured pools.
- Agg and prefill engines with `none` run without a prefill CUDA graph, which post-capture sizing does not support; for them SGLang falls back to its up-front estimate.
- A decode engine sized after capture gets a `--mem-fraction-static` that also keeps sampling's memory outside the KV pool. After capture SGLang leaves outside the pool the larger of 1536 + 128 × `TP_SIZE` MiB ([`memory_hook.py#L328-L329`](https://github.com/sgl-project/sglang/blob/64f2f82a2c42563a978e045ecbc9240cc15bccb3/python/sglang/srt/arg_groups/memory_hook.py#L328-L329)) and a sampler peak measured by a prewarm step ([`kv_pool_runtime.py#L79-L124`](https://github.com/sgl-project/sglang/blob/64f2f82a2c42563a978e045ecbc9240cc15bccb3/python/sglang/srt/model_executor/model_runner_components/kv_pool_runtime.py#L79-L124)), which records nothing for the main model ([`model_runner.py#L1322-L1325`](https://github.com/sgl-project/sglang/blob/64f2f82a2c42563a978e045ecbc9240cc15bccb3/python/sglang/srt/model_executor/model_runner.py#L1322-L1325)), so sampling has to fit in that floor. Sampling runs outside the CUDA graph and holds tensors of the running requests times the vocabulary: 12 bytes per entry for the default Gumbel-max sampler ([`sampler.py#L1032-L1040`](https://github.com/sgl-project/sglang/blob/64f2f82a2c42563a978e045ecbc9240cc15bccb3/python/sglang/srt/layers/sampler.py#L1032-L1040)) and 24 for a request with a seed ([`sampler.py#L1001-L1016`](https://github.com/sgl-project/sglang/blob/64f2f82a2c42563a978e045ecbc9240cc15bccb3/python/sglang/srt/layers/sampler.py#L1001-L1016)), the most of SGLang's sampling paths; for 512 requests and Ergo's 262,144-token vocabulary that is 3 GiB. The engine therefore sets the fraction to (GPU memory − 1536 − 128 × `TP_SIZE` MiB − 24 bytes × requests × vocabulary) / GPU memory, rounded down and lowered by one more thousandth because SGLang takes the floor as a share of the memory free before the weights load rather than of the whole GPU: 0.971 at `TP_SIZE=4` and 0.968 at `TP_SIZE=8` on `p6-b200.48xlarge`, where SGLang's own choice is 0.989 and 0.986. In PD 3+1 at `TP_SIZE=4` under 48 requests per second of 1,000 input and 200 output tokens, the decode engine at SGLang's own fraction ran out of memory in the sampler with a batch of 344 requests; at 0.971 it ran without a restart with default sampling, with `top_p` 0.95 and `top_k` 50, and with a seed, at the cost of a KV pool of 994,688 tokens instead of 1,409,024.

## Versions

| Component | Version |
|---|---|
| Engine base image | `lmsysorg/sglang:ergo@sha256:9ee14efcc12302596731874c7a6624efc350ea80a764a87b7aa8ce1df6b4ac28` (SGLang `0.0.0.dev1+g64f2f82a2`, PyTorch 2.14.1+cu130) |
| NIXL | 1.6.0 |
| EFA installer | 1.52.0 (aws-ofi-nccl 1.23.0, NGC package) |
| NCCL | 2.31.2 |
| sgl-router | `lmsysorg/sgl-router@sha256:461d547638d07c7f6097d4809823239bc932a58b3af869fb3e2a4f548dee969f` (v0.1.0) |
| Load generator | NVIDIA AIPerf 0.15.0, `nvcr.io/nvidia/ai-dynamo/aiperf:0.15.0@sha256:d35c5ca78e2a5b7be83410ac78b6a21948cbf0d0859239f1deb4a678f20bde4c` |
| Kubernetes | 1.35 |
| NVIDIA driver | 595.112.07 |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| An engine pod stays in `Init` and its `wait-for-weights` log repeats `waiting` | The weights are not staged on that node. Check that a stager pod runs on the node and is Ready; the stager needs the same `TOLERATIONS` and `NODE_NAMES` as the engines |
| A stager pod fails with `Staging FAILED: ... is the instance-store NVMe mounted there?` | `NVME_HOST_PATH` is on the root volume or is not mounted. Mount the instance store there (see [Prerequisites](#prerequisites)) |
| Engine pods stay `Pending` with `didn't match pod topology spread constraints` | Fewer free nodes than engines of one role. Set `NODE_NAMES` to nodes this layout may use, or lower the replica count |
| `./3.deploy.sh apply` stops with `not enough GPUs` | The nodes `NODE_NAMES` selects (or every node of `INSTANCE_TYPE`) could not hold the layout's engines even if empty. Nothing was changed |
| `./3.deploy.sh apply` stops after apply with `not every new pod was placed` or `a new pod's container exited` | Not every new pod was scheduled within `SCHEDULE_TIMEOUT`, or a container exited while the gate waited (an invalid engine setting shows up in the printed message; one that exits after the gate shows up as a restarting pod in `rollout status`, with the reason in `kubectl describe pod`). The printed command removes the new engines and restores the previous layout's Deployments and Services; `./5.cleanup.sh` gives up on both |
| `./4.measure.sh` ends with `{"result": "FAIL"}` | `result.json`'s `reasons` names what failed: `invalid_rate:<rate>` (the rate's `invalid_reasons` in `postprocess.json` say why, and `other_examples` shows the errors of `other` failures), `snapshot_changed` (`snapshot-compare.json` names the pod), `engine_idle` (an engine that was serving at the start finished no request during the run; `result.json`'s `served` names it) or `served_count_missing` (an engine's count could not be read; `served.unread` gives the error), `failed_calls:<rate>` (`smoke` only: a call of that rate failed or was cancelled), for PD `transport_status:UNVALIDATED` (the EFA RDMA counters of a prefill engine's node did not move; `verify-transport.json`'s `reason` names the nodes) or `transport_status:VALIDATED-SELECTORS-ONLY` (a prefill engine shares a node with a decode engine while libfabric's shared-memory path is on), or `job_not_done`, `postprocess_missing`, `snapshot_compare_missing` or `transport_missing` (that step wrote nothing; the lines before the verdict say why) |
| An engine restarts with `CUDA out of memory` with `MEM_FRACTION_STATIC` set to a number | A fixed fraction does not fit every role. Leave `MEM_FRACTION_STATIC` unset (`auto`) |
| DeepEP v2 engines log `GIN: DevComm setup failed on all available backends` | NCCL loaded no network plugin, or GIN type `5` was forced. Keep `NCCL_NET_PLUGIN=ofi` and type `2` (see [Notes](#notes)) |
| Right after a layout change the router answers `no_healthy_workers` | The router adds an engine only after its own health check passes, which can take a minute or two after the pods are Ready. Repeat the request; `./4.measure.sh` waits for it before the first rate |
| `./4.measure.sh` stops with `the Job ran no rate: ...` | Nothing was measured and there is no verdict. `router has not registered ...` means the router did not count every serving engine within `MEASURE_ROUTER_WAIT_S`; `last:` shows the counts per mode it reported, or the error it returned. Check the router's log and the engines' readiness, then run again |
| `./4.measure.sh` stops with `another ./4.measure.sh is running` | Each run holds the ConfigMap `ergo-harness-lock`, which names the machine and process that holds it and since when, and deletes it when it ends. A run killed with `SIGKILL`, or one that could not reach the API server when it ended, leaves it; when that run is gone, delete it with the command the message prints |

## Notes

- **NCCL GIN.** DeepEP v2 moves tokens between nodes with NCCL's GPU-initiated networking (GIN), which aws-ofi-nccl provides over EFA. The engines use type `2`, aws-ofi-nccl's CPU proxy, which works on the nodes as shipped. Type `5` (EFA GDA) does not work with this example, and the templates do not offer it. Every engine's expert-parallel group is inside one node, so the engines run DeepEP v2 in direct mode, and SGLang [enables DeepEP's hybrid mode](https://github.com/sgl-project/sglang/blob/47a7e2e0a1c646e92c9e5efec4982c70f0e3c984/python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py#L122-L123) only with `--deepep-v2-mode hybrid`. DeepEP uses its unordered kernel, which works with weak signals, [only in hybrid mode](https://github.com/sgl-project/DeepEP/blob/3beb1e2116f57ec3671bf5946f024afcecd6724e/csrc/kernels/backend/nccl.cu#L81); otherwise it asks NCCL for [strong and VA signals](https://github.com/sgl-project/DeepEP/blob/3beb1e2116f57ec3671bf5946f024afcecd6724e/csrc/kernels/backend/nccl.cu#L96-L127), which aws-ofi-nccl 1.23.0's GDA backend [does not support](https://github.com/aws/aws-ofi-nccl/blob/ad3a3c25f3e8b44321d5a338dda5c442cb979119/doc/gin-getting-started.md#L56-L69). With `NCCL_GIN_TYPE=5` every engine stops at start with `GIN strong signals are required, but the GIN plugin does not support them` from [NCCL](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/gin/gin_host.cc#L226-L239), with or without `EP_HYBRID_KERNEL=unordered`. A second requirement remains after the first. In DeepEP's own two-node test in hybrid mode on the same image, type 5 passed only with `EP_HYBRID_KERNEL=unordered` and `NCCL_SYM_GIN_KERNELS_ENABLE=0`, and only in a container running as root with the `SYS_ADMIN` and `IPC_LOCK` capabilities: without them GDA fails to map the EFA device's doorbell into GPU address space (`host_register_iomem failed`). The engines here run as a non-root user with every capability dropped, and the test passed with the driver's `NVreg_RegistryDwords` empty, so the `PeerMappingOverride=1` that the error message names was not needed on these nodes. In an image built on an NGC-derived base such as `lmsysorg/sglang`, the EFA installer installs only its NGC package of aws-ofi-nccl, whose plugin is `libnccl-net-ofi.so` with no `libnccl-net.so`, the name NCCL loads by default. The engines therefore set `NCCL_NET_PLUGIN=ofi`; without it NCCL uses its built-in sockets between nodes without a warning and finds no GIN backend.
- **Container hardening.** The engines run as the image's `ubuntu` user (uid 1000) with every Linux capability dropped and the runtime's default seccomp profile; the router runs as uid 65532 with a read-only root filesystem. The harness Job's container runs as the AIPerf image's non-root user (uid 1000); it drops every capability, uses the default seccomp profile, cannot escalate privileges and mounts no Kubernetes credentials. No `IPC_LOCK` is needed: libfabric pins the memory GPUDirect RDMA registers within the container runtime's memlock limit, which on the nodes used was unlimited. If `ulimit -l` in an engine prints a number on your nodes, raise the runtime's limit. `kubectl cp` into an engine fails, because `tar` cannot set the files' owner; stream a file in with `kubectl exec -i` instead.
- **Start-up.** A cold start (weights from NVMe, then CUDA-graph capture) took about 6 minutes per layout, from `./3.deploy.sh apply` to every engine Ready; the startup probe allows up to an hour, and `progressDeadlineSeconds` is 4200 on the engines and the router, so image pull time fits too.
- **Layout changes are not rolling.** `apply` deletes the engines of a role the new layout does not use, or of another `TP_SIZE`, before it creates the new ones, and an engine Deployment replaces its pods one at a time without a surge (an engine holds all its GPUs). A change of layout, or of a one-replica role, leaves the router without that role for a cold start.
- **Network access.** The engines and the router accept traffic from any pod in the cluster: the example has no NetworkPolicy. In a shared cluster, add one that admits to the engines only the router (port 30000) and the other engines of the layout (decode reaches prefill's bootstrap port 8998), and to the router (port 30080) only your clients and the harness. With `TRACE=on`, `tempo.yaml` adds a NetworkPolicy for Tempo itself: the engines send spans to it on port 4317 and the harness reads them on port 3200, and a policy of your own has to admit both. The KV transfer over EFA does not pass through the pod network.
