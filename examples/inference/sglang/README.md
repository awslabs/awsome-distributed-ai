<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# SGLang test cases

[SGLang](https://github.com/sgl-project/sglang) deployments on AWS. Each sub-directory is a self-contained sample — most are EKS / SageMaker HyperPod manifests applied with `kubectl`; `dsr1-deepep-efa` runs directly on EC2 with Docker.

| Test case | Hardware | Topology | Engine image |
| --- | --- | --- | --- |
| [`dsr1-deepep-efa`](./dsr1-deepep-efa) | 2–4× `p5`/`p5en.48xlarge` | EC2 (Docker) — DeepSeek-R1 colocated 2-node (TP16/EP16) and 2P2D prefill/decode-disaggregated (4-node, KV over EFA via Mooncake), **DeepEP** MoE all-to-all over NVSHMEM-libfabric/EFA; selects DeepEP, SGLang's ordinary all-to-all, pure TP, or UCCL-EP for comparison, ± DP-attention | Custom build, SGLang 0.5.13.post1 + DeepEP |
| [`qwen3.5-27b-b300-intra-pd`](./qwen3.5-27b-b300-intra-pd) | 1× B300 (8 GPU) | Intra-node PD — 6 prefill + 2 decode in one pod, NIXL, SGLang router sidecar | `lmsysorg/sglang:v0.5.12.post1-cu130`, no inter-node RDMA support |
| [`kimi2.6-h200-1p1d`](./kimi2.6-h200-1p1d) | 2× H200 nodes | Node-level 1P1D — prefill + decode StatefulSets, NIXL over EFA | Custom ECR build from [`Dockerfile.efa`](./Dockerfile.efa) (lmsysorg/sglang:v0.5.12.post1-cu130 + EFA layer), inter-node RDMA enabled |
| [`dsv4pro-b300-single-node`](./dsv4pro-b300-single-node) | 1× B300 (8 GPU) | Unified (non-PD) baseline | `lmsysorg/sglang:v0.5.12.post1-cu130`, no inter-node RDMA support |
| [`glm5.2-b300-tp2-dp4`](./glm5.2-b300-tp2-dp4) | 1× B300 (8 GPU) | 4× independent tp=2 engines behind an SGLang router (cache-aware LB, cluster-level dp=4) | `lmsysorg/sglang@sha256:bafcd0…` (the `dev-glm52-nvfp4` tag pinned by digest — GLM-5.2 NVFP4 support not yet in a tagged release) |
| [`ergo-b200`](./ergo-b200) | 1–4× `p6-b200.48xlarge` | Amazon Ergo aggregated or prefill/decode (TP 4 or 8 per engine), with the layouts its support matrix lists checked on 1 to 4 nodes, behind sgl-router with Kubernetes service discovery; KV over NIXL/LIBFABRIC on EFA, and an in-cluster measurement with NVIDIA AIPerf | Custom ECR build from the shared [`Dockerfile.efa`](./Dockerfile.efa) on `lmsysorg/sglang:ergo` pinned by digest |
| [`dsv41flash-pd-autodiscovery`](./dsv41flash-pd-autodiscovery) | 1–2× B200 (8 GPU); accepts B300 node labels, verified on B200 so far | DeepSeek-V4.1-Flash PD as one engine per pod (tp=2 each), prefill and decode scaled independently behind an SGLang router with Kubernetes service discovery. Two KV transports, measured equivalent: **pd-rdma** (default) — NIXL/LIBFABRIC on EFA, same node or across nodes; **pd-nvlink** — NIXL/UCX over CUDA IPC, same node only | Custom ECR build from the shared [`Dockerfile.efa`](./Dockerfile.efa) on `lmsysorg/sglang@sha256:e56358…` (the `dev-dsv41` tag pinned by digest — DeepSeek-V4.1 support not yet in a tagged release) |

For the kernel-level DeepEP-on-EFA dispatch/combine benchmarks (Slurm and EKS
launchers, 1–32 nodes) see
[`micro-benchmarks/expert-parallelism/deepep-benchmark`](../../../micro-benchmarks/expert-parallelism/deepep-benchmark).
For a PD-disaggregated MoE deployment on vLLM — UCCL-EP rather than DeepEP, KV
over NIXL, orchestrated on EKS — see
[`examples/inference/vllm/dsv3-uccl-nixl`](../vllm/dsv3-uccl-nixl).

> The Qwen3.5 intra-node PD sample deliberately runs several engine processes in one pod — not the usual one-process-per-pod shape. Intra-node KV transfer rides NVLink via CUDA IPC, which requires all engines to share an IPC namespace and see each other's GPUs — not possible across separate pods or containers as scheduled by default, so the engines share one container (its README explains the rationale). The DeepSeek-V4.1 sample splits PD across pods by moving KV over EFA instead, and also ships a same-node pod-per-engine NVLink variant that needs `hostIPC` + `hostPID` with all GPUs visible.

> All samples except GLM-5.2 and DeepSeek-V4.1 serve on the same upstream `lmsysorg/sglang:v0.5.12.post1-cu130` image (Kimi adds only an EFA layer on top
for inter-node RDMA); the DeepSeek-V4.1 sample builds the shared EFA layer on the `dev-dsv41` image (pinned by digest) until V4.1 support lands in a tagged release; the GLM-5.2 sample uses the `dev-glm52-nvfp4` image (pinned by digest in its manifest, since `dev-*` tags are mutable) until NVFP4 support for that model lands in a tagged release.

## Shared helpers

Reusable across all the samples above:

### EFA-enabled image (multi-node only)

Multi-node samples (e.g. `kimi2.6-h200-1p1d`) move the KV cache between nodes
over EFA, which the stock `lmsysorg/sglang` image can't do on its own.
[`Dockerfile.efa`](./Dockerfile.efa) layers the AWS EFA installer onto the same
upstream image; [`build-image.sh`](./build-image.sh) builds it and pushes it to
ECR, printing the image URI on the last line:

```bash
./build-image.sh   # -> <account>.dkr.ecr.<region>.amazonaws.com/sgl-dev-cu13:<tag>
```

Set that URI as `<YOUR_ECR_IMAGE>` in the sample's manifest. Single-node samples run the upstream image directly and don't need this build.
Samples that need a different SGLang build pass `BASE_IMAGE`, `EFA_VERSION` and `ALGORITHM_NAME` (the ECR repository) through the
environment; the defaults build the image above. The DeepSeek-V4.1 sample's README gives its values. `NIXL_VERSION` reinstalls `nixl` and `nixl-cu13` at that version (empty, the default, keeps the base image's own NIXL), `IMAGE_TAG` sets the pushed tag (default: a timestamp), and `AWS_REGION` picks the ECR region (default: `AWS_DEFAULT_REGION`, then the profile's region).
The image sets `NCCL_NET_PLUGIN=ofi`, so NCCL loads the aws-ofi-nccl plugin whichever package the EFA installer chose (installer 1.42.0 and later, whose aws-ofi-nccl ships `libnccl-net-ofi.so`); `build-image.sh` runs the built image once and exits without pushing if the variable is not `ofi` or `libnccl-net-ofi.so` does not load.

### Pre-stage model weights

Download a Hugging Face repo to every matching node's local NVMe so the serving pods read weights from fast local disk instead of pulling them at
startup. [`download-model.sh`](./download-model.sh) renders [`download-model-daemonset.yaml`](./download-model-daemonset.yaml) and applies it. The
weights are staged in **HF cache layout** under `<nvme>/huggingface` — the dir every serving manifest mounts at `/root/.cache/huggingface`, with the
engines loading by repo id, so the staged snapshot is found as a cache hit:

```bash
./download-model.sh moonshotai/Kimi-K2.6        ml.p5en.48xlarge
./download-model.sh deepseek-ai/DeepSeek-V4-Pro ml.p6-b300.48xlarge
# watch: kubectl logs -f -l app=model-downloader   (each node prints "Download complete!")
# then:  kubectl delete daemonset model-downloader
```

Like the serving manifests, the daemonset's NVMe `hostPath` defaults to HyperPod's `/opt/dlami/nvme` — on self-managed EKS change it to `/mnt/k8s-disks/0` so it stages to the disk the serving pods actually mount.

### Metrics

Every serving pod already exposes SGLang metrics on `:30000/metrics` (the engines start with `--enable-metrics`) and carries the `sglang-metrics=true` label plus the `prometheus.io/{scrape,port,path}` scrape annotations. Point any Prometheus-compatible scraper at those pods — e.g. an in-cluster Prometheus **agent** remote-writing to **Amazon Managed Prometheus (AMP)** with **Amazon Managed Grafana** reading from AMP, or a self-managed Prometheus + Grafana stack. Wiring up the scrape backend is left to your cluster's existing observability setup; the manifests here only produce the metrics.
