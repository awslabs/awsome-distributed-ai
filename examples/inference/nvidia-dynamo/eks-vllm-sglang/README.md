# NVIDIA Dynamo 1.7 on Amazon EKS with vLLM and SGLang

[NVIDIA Dynamo](https://docs.nvidia.com/dynamo/) serves LLMs on Kubernetes with KV-cache-aware
routing and disaggregated prefill and decode. This example runs Dynamo 1.7.1 on a plain Amazon EKS
cluster with either engine, **vLLM** or **SGLang**, each **aggregated** (one worker does prefill and
decode) and **disaggregated** (a prefill worker hands the KV cache to a decode worker).

It sits next to the [parent example](../README.md), which targets SageMaker HyperPod with
Dynamo 0.7 and SGLang. The differences:

| | [Parent example](../README.md) | This example |
|---|---|---|
| Cluster | SageMaker HyperPod EKS, instance groups with fixed names | Any EKS cluster; pods are placed by one node label you choose |
| Dynamo | 0.7.0, `v1alpha1` manifests, etcd and NATS on EBS volumes | 1.7.1, `nvidia.com/v1beta1` manifests, no etcd, NATS or EBS |
| Engines | SGLang | vLLM and SGLang |
| Deploy | One script per scenario | `scripts/03-deploy-scenario.sh <scenario>` |
| KV transfer | NIXL | NIXL with its UCX backend, for both engines |

## Scenarios

| Scenario | Model | Engine | Layout | GPUs | Runs on |
|---|---|---|---|---|---|
| `qwen-vllm-agg` | Qwen3-0.6B | vLLM | 1 worker | 1 | Any NVIDIA GPU node |
| `qwen-vllm-disagg` | Qwen3-0.6B | vLLM | prefill + decode, NIXL (UCX) | 2 | One multi-GPU instance, or any two instances |
| `qwen-sglang-agg` | Qwen3-0.6B | SGLang | 1 worker | 1 | Any NVIDIA GPU node |
| `qwen-sglang-disagg` | Qwen3-0.6B | SGLang | prefill + decode, NIXL | 2 | One multi-GPU instance, or any two instances |
| `qwen-vllm-disagg-nvlink` | Qwen3-0.6B | vLLM | prefill + decode, NIXL (UCX) over NVLink between instances | 2 | Two instances of one NVLink domain |
| `qwen-sglang-disagg-nvlink` | Qwen3-0.6B | SGLang | prefill + decode, NIXL (UCX) over NVLink between instances | 2 | Two instances of one NVLink domain |

The scenarios use a small public model so that they are quick to try and portable. The first four
need no NVLink between instances, so they run on instances whose NVLink stays inside one instance
(8 GPUs, for example `p6-b200.48xlarge`) as well as on instances that belong to a multi-node NVLink
domain (P6e-GB200, P6e-GB300, P7-VeraRubin UltraServers). The two `-nvlink` scenarios need two
instances of one NVLink domain; see "NVLink between instances".

## Which path the KV cache takes

In a disaggregated scenario the prefill and decode workers are separate pods. What connects their
GPUs decides how the KV cache can travel:

| Layout | KV transfer with these manifests |
|---|---|
| Both workers on one instance (NVLink inside the instance) | TCP over the pod network in our runs: UCX does not select `cuda_ipc` between two pods with the stock settings. Whether two pods on one instance can use NVLink is not established here (see "What was tested") |
| Workers on two instances without a shared NVLink domain | Not tested here. UCX has the pod network (TCP) to use. NIXL's libfabric backend can use EFA, but the stock 1.7.1 vLLM image ships the NIXL libfabric plugin without libfabric itself |
| Workers on two instances of one NVLink domain (UltraServer) | NVLink with the `-nvlink` scenarios (UCX `cuda_ipc`); UCX's control messages still use TCP. The other disaggregated scenarios do not set this up |

Set `UCX_PROTO_INFO=y` in `env_vars` to make UCX print the transport it selects (`qwen-vllm-disagg`
and the `-nvlink` scenarios): `tcp/eth0` is the pod network, `cuda_ipc/cuda` is NVLink. Check it before you compare
numbers between deployments: a deployment that runs over TCP still answers requests.

The NIXL wheel in the 1.7.1 runtime images (NIXL 1.5.2) brings its own UCX, which reports version
1.23.0. The system UCX of the image is not used for KV transfer.

### NVLink between instances

The `-nvlink` scenarios are the `qwen-*-disagg` scenarios plus what UCX needs to use `cuda_ipc`
between pods on two instances of one NVLink domain:

- a `ComputeDomain`, and both workers claiming a channel of it (an IMEX channel), which needs the
  NVIDIA DRA driver with ComputeDomains (see "Prerequisites");
- `UCX_TLS=cuda_copy,cuda_ipc,tcp` and `UCX_CUDA_IPC_ENABLE_MNNVL=y`, plus `UCX_MEMTYPE_CACHE=n` and
  `UCX_CUDA_COPY_DMABUF=n`, following NVIDIA's Vera Rubin recipe
  `recipes/mistral-large-4/vllm/disagg-vr-agentic` in ai-dynamo/dynamo v1.7.1;
- vLLM: `--block-size 2048` and `kv_buffer_device` `cuda`, so the pieces vLLM transfers are GPU memory
  and large;
- SGLang: the image `SGLANG_UCX_IMAGE`, which you build from `docker/sglang-ucx.Dockerfile`. It
  replaces the UCX under the NIXL wheel with UCX at the commit of openucx/ucx#12635 (reports 1.25.0).
  With the UCX 1.23.0 of the stock `sglang-runtime:1.7.1`, only the first CUDA allocation of an
  SGLang KV buffer is reachable over `cuda_ipc`, and the transfer fails. This is a test image: NIXL
  itself is unchanged and was compiled against UCX 1.23 headers.

The channel of the `ComputeDomain` is allocated one per instance (`allocationMode: Single`), so the
scheduler places the two workers on different instances. Pinning both to one node leaves the second
worker Pending with `cannot allocate all claims`.

What still uses TCP: UCX needs a transport for its control messages (active messages) whenever it
reads or writes remote memory, and `cuda_ipc` and `cuda_copy` have none, so `tcp` cannot be removed
from `UCX_TLS`: endpoint creation would fail with `no active messages transport`
(`src/ucp/wireup/select.c` in UCX v1.23.0). The rendezvous handshake of each transfer goes over TCP,
and UCX selects TCP for GPU pieces of up to 8176 bytes; larger pieces go over `cuda_ipc`. HTTP
requests and Dynamo's own traffic between the pods use the pod network as in every scenario.

To check a run, compare the NVLink data counters of the two workers' GPUs before and after requests
(`nvidia-smi nvlink -gt d` in each worker) with the pod network counters
(`/sys/class/net/eth0/statistics/{rx,tx}_bytes`).

`scripts/09-cleanup-inference.sh` deletes the `DynamoGraphDeployment` first and the `ComputeDomain`
only after the worker pods are gone. Deleting a `ComputeDomain` under running workers takes away
their IMEX channel.

## Prerequisites

| Requirement | Detail |
|---|---|
| EKS cluster | `kubectl`, `helm` v3, `envsubst` (GNU gettext), `curl`, `jq` on your machine |
| GPU nodes | Nodes that advertise `nvidia.com/gpu` (NVIDIA device plugin or GPU Operator) |
| Shared volume | A `PersistentVolumeClaim` in the namespace that every node can mount, for the model weights; FSx for Lustre is what we used. The manifests in [`../manifests/fsx`](../manifests/fsx) create one from an existing file system |
| Hugging Face token | Not needed for Qwen3-0.6B. Needed for gated models |
| `-nvlink` scenarios only | Instances of one NVLink domain; the NVIDIA DRA driver with ComputeDomains (below); `nvidia-imex.service` disabled and masked on the nodes, because the DRA driver runs its own IMEX daemons; for SGLang, an image built from `docker/sglang-ucx.Dockerfile` in a registry the nodes can pull from |

The NVIDIA DRA driver with ComputeDomains, as installed on the test cluster (chart 0.5.1, GPU
resources left to the device plugin):

```bash
helm upgrade --install dra-driver-nvidia-gpu \
  oci://registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu \
  -n dra-driver-nvidia-gpu --create-namespace --version 0.5.1 \
  --set resources.gpus.enabled=false --set resources.computeDomains.enabled=true
```

The SGLang image for `qwen-sglang-disagg-nvlink` (set `SGLANG_UCX_IMAGE` in `env_vars` to the
pushed tag; `scripts/03-deploy-scenario.sh` refuses that scenario while it is empty):

```bash
docker build -f docker/sglang-ucx.Dockerfile -t <registry>/sglang-runtime:1.7.1-ucx-bf0f84d docker/
docker push <registry>/sglang-runtime:1.7.1-ucx-bf0f84d
```

## Steps

```bash
cp env_vars.example env_vars        # then edit: NODE_SELECTOR_VALUE, PVC, images
```

`NODE_SELECTOR_KEY` and `NODE_SELECTOR_VALUE` name the node label that every pod of a scenario
selects. The default key is the instance type. To keep both workers of a disaggregated scenario on
one instance, select one node: `NODE_SELECTOR_KEY=kubernetes.io/hostname` and
`NODE_SELECTOR_VALUE=<node name>`.

```bash
# 1. Dynamo operator, CRDs and hf-token-secret
scripts/01-install-platform.sh

# 2. Model weights onto the shared volume, once
scripts/02-download-model.sh qwen

# 3. Deploy, test, benchmark, remove
scripts/03-deploy-scenario.sh qwen-vllm-agg
scripts/07-test-inference.sh qwen-vllm-agg
scripts/08-benchmark.sh qwen-vllm-agg        # optional AIPerf sweep, output under results/
scripts/09-cleanup-inference.sh qwen-vllm-agg

# Remove the platform
scripts/10-uninstall-platform.sh
```

The frontend is OpenAI-compatible. To use it directly:

```bash
kubectl port-forward -n dynamo-system svc/<scenario>-frontend 8000:8000
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":100}'
```

To serve another model, add it to `model_info` in `env_vars` and copy a scenario directory.

## Notes for P7-VeraRubin

- The SGLang scenarios run on Rubin GPUs with the stock `sglang-runtime:1.7.1` because of three
  settings that are already in their manifests: `TRITON_PTXAS_BLACKWELL_PATH`, the `triton` attention
  backend (`SGLANG_ATTENTION_BACKEND` in `env_vars`; FlashInfer has no TRTLLM attention kernel for
  `sm_107`), and a tolerant liveness probe with `DYN_HEALTH_CHECK_ENABLED=false`. On other GPUs the
  first and the last are harmless, and you can set a faster attention backend.
- Stock `vllm-runtime:1.7.1` does not run a standard small model such as Qwen3 on Rubin GPUs
  (`sm_107`): Triton picks a `ptxas` that does not know `sm_107`, and FlashInfer has no attention
  kernel for it. For the vLLM scenarios set `VLLM_IMAGE` to the image of NVIDIA's Vera Rubin
  recipe, `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0-mistral-large-4-dev.1`.
- Use the EKS AMI and node setup described for P7-VeraRubin in
  [`micro-benchmarks/nccl-tests`](../../../../micro-benchmarks/nccl-tests).

## What was tested

Tested on two `p7n-verarubin.88xlarge` instances of one UltraServer, EKS 1.37, Dynamo 1.7.1, with
scripts 01, 02, 03, 07, 08 and 09.

| Scenario | Placement in the test | Result |
|---|---|---|
| `qwen-vllm-agg` | one instance | Deploy, chat requests, AIPerf sweep and cleanup pass |
| `qwen-vllm-disagg` | both workers on one instance | Passes. UCX carries the KV cache over `tcp/eth0` |
| `qwen-sglang-agg` | one instance | Passes |
| `qwen-sglang-disagg` | workers on two instances, and both on one instance | Passes in both placements |
| `qwen-vllm-disagg-nvlink` | workers on two instances | Passes. KV cache over NVLink, see below |
| `qwen-sglang-disagg-nvlink` | workers on two instances | Passes. KV cache over NVLink, see below |

The vLLM scenarios were run with `VLLM_IMAGE` set to NVIDIA's Vera Rubin image (see "Notes for
P7-VeraRubin"), the SGLang ones with the stock image, except the workers of
`qwen-sglang-disagg-nvlink`, which used the image from `docker/sglang-ucx.Dockerfile` (built with
BuildKit on the cluster, arm64; the workers load UCX 1.25.0). The cluster already had the NVIDIA DRA
driver 0.5.1 with ComputeDomains installed with the settings shown in "Prerequisites".

`-nvlink` scenarios: three chat requests each, with `UCX_PROTO_INFO=y`. The NVLink data counters of
the prefill GPU (sent) and the decode GPU (received) increased by the same amount, about 2 GiB for
vLLM and 1.7 GiB for SGLang. Over the same requests the pod network of the prefill worker sent less
than 100 KB, which includes its control traffic. UCX listed `cuda_ipc/cuda` for GPU pieces above
8176 bytes and `tcp/eth0` for smaller ones and for host memory.

Two pods on one instance and NVLink: with `UCX_TLS=cuda_copy,cuda_ipc,tcp`, `UCX_MEMTYPE_CACHE=n`
and `UCX_CUDA_COPY_DMABUF=n` added to the workers of `qwen-vllm-disagg`, UCX still used TCP. With
`hostIPC` and `hostPID` added as well, UCX listed `cuda_ipc` for the connection, but the NVLink data
counters of the two GPUs did not change, so we cannot say that the KV cache moved over NVLink in
that layout.

Not tested: x86 instances and instances other than P7-VeraRubin, `qwen-vllm-disagg` with its
workers on two instances, the `-nvlink` scenarios on other NVLink-domain instances (P6e-GB200,
P6e-GB300), and `scripts/10-uninstall-platform.sh`.

## Layout

```text
env_vars.example             settings, the scenario list, and the helpers the scripts share
docker/sglang-ucx.Dockerfile SGLang runtime with a newer UCX, for qwen-sglang-disagg-nvlink
manifests/
  platform/values.yaml       Helm values for dynamo-platform 1.7.1
  jobs/                      model download and AIPerf benchmark Jobs
  scenarios/<scenario>/      one DynamoGraphDeployment each (plus a ComputeDomain for -nvlink)
scripts/                     01 platform, 02 download, 03 deploy, 07 test, 08 benchmark,
                             09 cleanup, 10 uninstall
```

The scenario manifests contain `${...}` placeholders; `scripts/03-deploy-scenario.sh` renders them
with `envsubst` from `env_vars`. To see the rendered manifest:
`source env_vars && render manifests/scenarios/qwen-vllm-agg/qwen-vllm-agg.yaml`.
