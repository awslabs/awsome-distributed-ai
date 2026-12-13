# NIXL benchmark (nixlbench)

[NVIDIA Inference Xfer Library (NIXL)](https://github.com/ai-dynamo/nixl) moves the KV cache between prefill and decode workers in disaggregated inference, for example in vLLM's `NixlConnector` and NVIDIA Dynamo. [nixlbench](https://github.com/ai-dynamo/nixl/tree/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench) is NIXL's own benchmark. It moves GPU memory between two processes through one NIXL backend and reports bandwidth and latency per block size.

Use it to measure the KV cache transfer path on its own. If nixlbench reaches the expected bandwidth on a path and the serving engine does not, look at the engine's configuration (backend, buffer allocation, descriptor size and count), not at the network.

This directory contains a container image, Kubernetes manifests for two paths on `p6-b200.48xlarge` and a manifest for multi-node NVLink on P7-VeraRubin UltraServers.

| File | What it runs |
|---|---|
| [`nixlbench.Dockerfile`](nixlbench.Dockerfile) | Image with nixlbench, the NIXL UCX and LIBFABRIC backends, UCX, and libfabric from the EFA installer |
| [`kubernetes/nixlbench-efa.yaml`](kubernetes/nixlbench-efa.yaml) | 2 pods on 2 instances, 1 GPU each, over EFA. Runs the LIBFABRIC backend, then the UCX backend. Prints the EFA counters of each node |
| [`kubernetes/nixlbench-nvlink.yaml`](kubernetes/nixlbench-nvlink.yaml) | 1 pod with 2 GPUs of one instance, over NVLink. Runs the UCX backend. Prints the NVLink counters of both GPUs |
| [`kubernetes/nixlbench-p7-verarubin.yaml`](kubernetes/nixlbench-p7-verarubin.yaml) | 2 pods on 2 instances of one P7-VeraRubin UltraServer, over multi-node NVLink. Run on two instances, see section 4 |

## Versions

| Build arg | Default | Source |
|---|---|---|
| `NIXL_VERSION` | `v1.6.0` | [NIXL v1.6.0](https://github.com/ai-dynamo/nixl/releases/tag/v1.6.0), the latest release (2026-12-11), commit `cf2461e0` |
| `UCX_REF` | `221bb2a2f70539f9e51bca4a5bff1d88249e2bca` | The UCX commit that NIXL v1.6.0 pins in [`contrib/Dockerfile` L69](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/contrib/Dockerfile#L69). It is on the UCX v1.23.x branch, 5 commits after [v1.23.0](https://github.com/openucx/ucx/releases/tag/v1.23.0). The `nixl-cu13` 1.6.0 wheel on PyPI bundles the same commit |
| `EFA_INSTALLER_VERSION` | `1.52.0` | [EFA installer changelog](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-changelog.html). Bundles libfabric 2.7.0amzn4.0 and rdma-core 65.0 |
| `CUDA_VERSION` | `13.5.1` | [CUDA container tags](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda/tags). NIXL v1.6.0 builds on CUDA 13.4, but Rubin GPUs (compute capability 10.7) need CUDA 13.5 or later |
| `GDRCOPY_VERSION` | `v2.7` | [GDRCopy v2.7](https://github.com/NVIDIA/gdrcopy/releases/tag/v2.7). The image installs the user-space library only |
| `CUDA_ARCH_LIST` | `80,86,89,90,100,103,107,120` | CUDA targets for NIXL and nixlbench device code. `100` is B200, `107` is Rubin |

The build follows NIXL's [`contrib/Dockerfile`](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/contrib/Dockerfile) and [`benchmark/nixlbench/contrib/Dockerfile`](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/contrib/Dockerfile), and the Amazon EC2 guide [Get started with EFA and NIXL for inference workloads](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start-nixl.html). Like the EC2 guide, it builds the NIXL LIBFABRIC backend against the libfabric of the EFA installer (`-Dlibfabric_path=/opt/amazon/efa`). It builds only the UCX and LIBFABRIC plugins. It builds no etcd client, because nixlbench's ASIO runtime pairs two processes over TCP without etcd. The ASIO runtime exists in NIXL v1.1.0 and later, so `NIXL_VERSION` must be `v1.1.0` or later.

## Prerequisites

- An Amazon EKS cluster with two `p6-b200.48xlarge` nodes that run nothing else, so that the EFA and NVLink counters show only this benchmark.
- The [NVIDIA Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin) and the [EFA device plugin](https://docs.aws.amazon.com/eks/latest/userguide/node-efa.html).
- Docker with BuildKit on an x86_64 build host, and an Amazon ECR repository for the image.

## 1. Build the image

```bash
cd micro-benchmarks/nixlbench
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export REGISTRY=${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com
export IMAGE=${REGISTRY}/nixlbench:nixl-v1.6.0
docker build -f nixlbench.Dockerfile -t ${IMAGE} .
aws ecr create-repository --repository-name nixlbench --region ${AWS_REGION} || true
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${REGISTRY}
docker push ${IMAGE}
```

The build took about 8 minutes on a 192-vCPU x86_64 host, after the base image pull. The last step fails the build if the UCX or LIBFABRIC plugin is missing, and prints the UCX and libfabric versions:

```text
# Library version: 1.23.0
# Git branch '<unknown>', revision 221bb2a
fi_info: 2.7.0amzn4.0
```

### Match the NIXL version of a serving image

To compare with a serving engine, build nixlbench from the same NIXL release as the engine. Find the version in the engine's image:

```bash
docker run --rm --entrypoint pip <serving-image> list 2>/dev/null | grep -i nixl
```

In NVIDIA Dynamo, the `vllm` and `sglang` extras of `pyproject.toml` pin the NIXL wheel. Dynamo v1.7.1 pins `nixl[cu13]==1.5.0` in both ([`pyproject.toml` L69 and L87](https://github.com/ai-dynamo/dynamo/blob/c3420db28514c60335e7bb1dc514f084bf2c51c3/pyproject.toml#L67-L87)). Set `NIXL_VERSION` to the matching tag. The PyPI NIXL wheels bundle their own UCX, so also set `UCX_REF` to the UCX commit in that release's wheels. The NIXL v1.5.0 wheels contain UCX commit `65e342a8`:

```bash
docker build -f nixlbench.Dockerfile \
  --build-arg NIXL_VERSION=v1.5.0 \
  --build-arg UCX_REF=65e342a82dd2609a28c8c2b8c45ed7fe2cb33fa0 \
  -t ${REGISTRY}/nixlbench:nixl-v1.5.0 .
```

The Dockerfile passes a NIXL meson option only when the checked-out NIXL version has it, so older tags build with the same command.

### Build for arm64

P7-VeraRubin instances are arm64 (Vera CPU). Build on an arm64 host with the same command, or cross-build with `docker buildx build --platform linux/arm64`. A cross-build runs under QEMU; it took 63 minutes on a 192-vCPU x86_64 host.

## 2. Run on p6-b200

Replace the `image` field of each manifest with `${IMAGE}`. If your GPU nodes have taints, add the matching tolerations to the pod template.

### 2.1 Two instances over EFA

[`kubernetes/nixlbench-efa.yaml`](kubernetes/nixlbench-efa.yaml) creates a headless Service and an Indexed Job with two pods on two `p6-b200.48xlarge` instances. Each pod requests 1 GPU and all 8 EFA devices of its instance. With all 8 devices in the pod, NIXL and UCX can pick the EFA device closest to the GPU, and the counter deltas show which device they picked.

```bash
kubectl apply -f kubernetes/nixlbench-efa.yaml
kubectl wait --for=condition=complete job/nixlbench-efa --timeout=30m
kubectl logs -l app=nixlbench-efa,batch.kubernetes.io/job-completion-index=0 --tail=-1 > initiator.log
kubectl logs -l app=nixlbench-efa,batch.kubernetes.io/job-completion-index=1 --tail=-1 > target.log
kubectl delete -f kubernetes/nixlbench-efa.yaml
```

The pods start nixlbench in a fixed order because of how its ASIO runtime pairs the two processes. The process that can bind `--asio_address` listens and becomes rank 0, the initiator. The other one connects once, without retrying, and becomes the target. The listener gives up after 25 s. Each pod first waits until the other pod's DNS name resolves. Index 0 then starts with its own pod IP, and index 1 starts 5 s later with the IP of index 0. Only the initiator prints the result table. With the default `--op_type WRITE`, the initiator's node sends the bytes.

`CASES` in the manifest lists one case per line: the backend, then any extra nixlbench options. The default runs the full block-size sweep (4 KiB to 64 MiB) with `--check_consistency`, once with LIBFABRIC and once with UCX.

### 2.2 Two GPUs of one instance over NVLink

[`kubernetes/nixlbench-nvlink.yaml`](kubernetes/nixlbench-nvlink.yaml) runs both nixlbench processes in one pod with 2 GPUs and no EFA device.

```bash
kubectl apply -f kubernetes/nixlbench-nvlink.yaml
kubectl wait --for=condition=complete job/nixlbench-nvlink --timeout=30m
kubectl logs job/nixlbench-nvlink --tail=-1 > nvlink.log
kubectl delete -f kubernetes/nixlbench-nvlink.yaml
```

Both processes must be in one pod. Two pods are in different PID namespaces, and the UCX `cuda_ipc` transport then accepts only buffers that have fabric handles ([`cuda_ipc_iface.c` L170-L215](https://github.com/openucx/ucx/blob/221bb2a2f70539f9e51bca4a5bff1d88249e2bca/src/uct/cuda/cuda_ipc/cuda_ipc_iface.c#L170-L215)). nixlbench's default `cudaMalloc` buffers have none. With two pods on one `p6-b200.48xlarge`, UCX sent the data over TCP and host memory at 4.6 GB/s instead of NVLink at 640 GB/s.

nixlbench puts its buffer on CUDA device 0 of each process. The manifest starts the initiator with `CUDA_VISIBLE_DEVICES=0,1` and the target with `CUDA_VISIBLE_DEVICES=1,0`, so the processes use different GPUs and both see both GPUs.

`CASES` lists one case per line: extra nixlbench options, or `default` for none. `--enable_vmm` allocates the buffers with `cuMemCreate` and fabric handles, which needs an IMEX channel in the pod. `p6-b200.48xlarge` nodes have none, so on them `--enable_vmm` fails with `Failed to create allocation (Error code: 800 - operation not permitted)`.

### 2.3 Running on P7-VeraRubin UltraServers

[`kubernetes/nixlbench-p7-verarubin.yaml`](kubernetes/nixlbench-p7-verarubin.yaml) measures NIXL transfers between two instances of one P7-VeraRubin UltraServer over multi-node NVLink. Section 4 says what a run on two `p7n-verarubin.88xlarge` instances showed.

Both `p7-verarubin.88xlarge` and `p7n-verarubin.88xlarge` are arm64, so build the image for arm64 with `docker build --platform linux/arm64`, or build it on an arm64 instance. The image also builds natively with BuildKit in a pod on a `p7n-verarubin.88xlarge` node. To compare with a serving engine, set `--build-arg NIXL_VERSION=<tag>` to the NIXL version installed in the engine's image.

The cluster needs the components that [Use P6e-GB200 UltraServers with Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) describes for multi-node NVLink: the NVIDIA DRA driver with ComputeDomains enabled, which creates the IMEX channel for the pods, and NVIDIA GPU Feature Discovery, which labels each node with its NVLink domain in `nvidia.com/gpu.clique`. The `nccl-tests` P7-VeraRubin example uses the same setup.

The manifest creates a ComputeDomain, a headless Service and an Indexed Job with two pods. Each pod requests one GPU, the ComputeDomain's IMEX channel and no EFA devices. Pod affinity on `nvidia.com/gpu.clique` keeps both pods in one NVLink domain, and pod anti-affinity on `kubernetes.io/hostname` puts them on different instances, so every byte crosses multi-node NVLink or falls back to TCP. UCX has no third path here, because the pods have no EFA devices.

The pods start nixlbench in a fixed order because of how its ASIO runtime pairs the two processes. The process that can bind `--asio_address` listens and becomes rank 0, the initiator ([`asio_runtime.h` L52-L60](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/runtime/asio_runtime.h#L52-L60), [`worker.cpp` L156-L160](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/worker/worker.cpp#L156-L160)). The other process connects once, without retrying, and becomes the target. Both sides give up after 25 s ([`asio_runtime.h` L168-L195](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/runtime/asio_runtime.h#L168-L195)). Each pod first waits until the other pod's DNS name resolves, which happens once its container is running. Index 0 then starts with its own pod IP, and index 1 connects to the IP of index 0. Index 1 repeats a case while nixlbench fails within 10 s, up to 30 times, because the initiator may not be listening yet. Without the retry the target's first case failed with `Connection refused`, the target moved on to the second case, and the two pods ran different cases against each other. Each pod resolves the peer's name once and reuses the address: in one run a second lookup returned nothing and nixlbench stopped with `Invalid argument`.

Each pod runs two cases in order, and the difference between them is how the GPU buffers are allocated.

| Case | nixlbench option | Buffer allocation |
|---|---|---|
| `cudamalloc` | none (default) | `cudaMalloc` |
| `vmm` | `--enable_vmm` | `cuMemCreate` with a fabric handle ([`nixl_worker.cpp` L684-L724](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/worker/nixl/nixl_worker.cpp#L684-L724)) |

The allocation matters because of how the UCX `cuda_ipc` transport shares GPU memory with a peer. In the UCX source that NIXL v1.6.0 builds against, `cuda_ipc` shares `cudaMalloc` memory through a legacy CUDA IPC handle and `cuMemCreate` memory through a fabric handle ([`cuda_ipc_md.c` L357-L405](https://github.com/openucx/ucx/blob/221bb2a2f70539f9e51bca4a5bff1d88249e2bca/src/uct/cuda/cuda_ipc/cuda_ipc_md.c#L357-L405)). It treats a peer on another host as reachable only when multi-node NVLink is available and both GPUs are in the same NVLink domain. It also requires fabric handle support on both sides when the peer is in another PID namespace, which is always true for two pods ([`cuda_ipc_iface.c` L170-L215](https://github.com/openucx/ucx/blob/221bb2a2f70539f9e51bca4a5bff1d88249e2bca/src/uct/cuda/cuda_ipc/cuda_ipc_iface.c#L170-L215)). The source suggests that the `vmm` case goes over multi-node NVLink and that the `cudamalloc` case either falls back to TCP or fails. The measurement on `p7n-verarubin.88xlarge` (section 4) did not confirm the second part: both cases went over multi-node NVLink. The `cudamalloc` case was slower, and UCX reported a different protocol for it.

Run the job and read the initiator's output:

```bash
kubectl apply -f kubernetes/nixlbench-p7-verarubin.yaml
kubectl wait --for=condition=complete job/nixlbench-p7-verarubin --timeout=30m
kubectl logs -l app=nixlbench-p7-verarubin,batch.kubernetes.io/job-completion-index=0 --tail=-1
kubectl logs -l app=nixlbench-p7-verarubin,batch.kubernetes.io/job-completion-index=1 --tail=-1
kubectl delete -f kubernetes/nixlbench-p7-verarubin.yaml
```

Check three things in the logs of each case to see which path carried the bytes:

- The UCX protocol lines (`UCX_PROTO_INFO=y`) name the transport, for example `cuda_ipc` for NVLink or `tcp` for the fallback.
- The NVLink counters that `nvidia-smi nvlink -gt d` prints before and after the case grow by about the transferred bytes when the data went over NVLink, and stay flat when it went over TCP.
- `UCX_CUDA_IPC_ENABLE_MNNVL=y` makes UCX log `multi-node NVLINK support is requested but not supported` when it cannot use multi-node NVLink, for example when the IMEX channel is missing ([`cuda_ipc_md.c` L822-L891](https://github.com/openucx/ucx/blob/221bb2a2f70539f9e51bca4a5bff1d88249e2bca/src/uct/cuda/cuda_ipc/cuda_ipc_md.c#L822-L891)). Unlike `NCCL_MNNVL_ENABLE=1` in the `nccl-tests` example, this setting does not stop the run, so check the first two items as well.
- If the `vmm` case prints `Failed to create allocation (Error code: 800 - operation not permitted)`, the pod has no IMEX channel. Check that the ComputeDomain is ready and that the pod's resource claim is allocated. The same error appears on `p6-b200.48xlarge`, which has no IMEX channel (section 2.2).

## 3. Tell which path carried the bytes

Check the counters, not only the bandwidth. Compare the counter deltas with the bytes that nixlbench moved.

Bytes moved: nixlbench rounds `--num_iter` and `--warmup_iter` up to a multiple of `16 x --num_threads` and prints `WARNING: Adjusting num_iter to ...`. Block sizes above 1 MiB run 1/16 of the count. Warmup iterations move data too. Each iteration moves block size x batch size bytes per thread ([`utils.cpp` L1034-L1046](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/utils/utils.cpp#L1034-L1046), [`nixl_worker.cpp` L2375-L2501](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/worker/nixl/nixl_worker.cpp#L2375-L2501)). The default sweep with 1 thread moves 11,592,663,040 bytes in 10,500 transfers. Pass `--num_iter 1024 --warmup_iter 128` to get the same count with 1, 2, 4 or 8 threads.

- EFA: `rdma -j statistic show` lists the counters of every EFA device (`rdmap*`) of the node, also inside an unprivileged pod. The counters are per node and keep growing, so take a delta. The EFA manifest prints one `EFA_DELTA <device> {...}` line per device and case. A GPU memory WRITE shows up as `rdma_write_bytes` on the initiator's node and `rdma_write_recv_bytes` on the target's node. `send_bytes` and `recv_bytes` carry NIXL's notification (one per transfer) and the UCX control messages.
- NVLink: `nvidia-smi nvlink -gt d` prints `Data Tx` and `Data Rx` in KiB per link. Sum the 18 links of a B200. Run it inside a GPU pod; `nvidia-smi` is not on the host `PATH` of every EKS AMI.
- UCX: `UCX_PROTO_INFO=y` prints a table per operation. The Config column names the transport: `cuda_ipc/cuda` is NVLink, `srd/rdmap<n>s0:1` is EFA, `tcp/eth0` is TCP. `cuda_copy ... frag host` in the Description column means the data is staged through host memory.
- LIBFABRIC: `NIXL_LOG_LEVEL=INFO` prints the provider (`Created 8 rails using provider=efa`), the EFA device closest to each GPU (`Accelerator-PCI 0:52:00.0 → [rdmap80s0-rdm]`) and the registration of the GPU buffer (`Registered memory on 1 rails, mem_type=VRAM_SEG`).

## 4. Example output

Measured on 2026-12-12 on two `p6-b200.48xlarge` instances (Amazon EKS, ap-south-2, Ubuntu 24.04, kernel 7.0.0-1014-aws, NVIDIA driver 595.112.07, EFA driver 3.3.1g) with the image built from this Dockerfile. Bandwidth is nixlbench's B/W column in GB/s (10^9 bytes per second), default sweep, 1 thread, `--check_consistency`, WRITE.

| Block size | LIBFABRIC over EFA | UCX over EFA | UCX over NVLink (one pod) |
|---|---|---|---|
| 64 KiB | 2.28 | 0.65 | 4.38 |
| 1 MiB | 18.68 | 6.25 | 66.88 |
| 8 MiB | 38.92 | 13.16 | 317.79 |
| 64 MiB | 46.52 | 14.83 | 640.29 |

A repeat on the same nodes gave 46.53 GB/s for LIBFABRIC and 627.74 GB/s for NVLink at 64 MiB.

LIBFABRIC case, initiator log (excerpt):

```text
I1212 07:07:09.013937      54 libfabric_topology.cpp:395] Accelerator-PCI 0:52:00.0 → [rdmap80s0-rdm]
I1212 07:07:09.329766      54 libfabric_rail_manager.cpp:236] Created 8 rails using provider=efa
I1212 07:07:20.285753      54 libfabric_rail_manager.cpp:982] Registered memory on 1 rails, mem_type=VRAM_SEG device=0
Block Size (B)      Batch Size     B/W (GB/Sec)   Avg Lat. (us)  Avg Prep (us)  P99 Prep (us)  Avg Post (us)  P99 Post (us)  Avg Tx (us)    P99 Tx (us)
67108864            1              46.524401      1442.4         6.0            6.0            2.0            12.0           1440.2         1480.0
EFA_DELTA rdmap79s0 {"recv_bytes": 166, "recv_wrs": 2, "rx_bytes": 166, "send_bytes": 578344, "send_wrs": 10502, "tx_bytes": 4201736}
EFA_DELTA rdmap80s0 {"rdma_write_bytes": 11592663040, "rdma_write_wrs": 10500, "recv_bytes": 48, "recv_wrs": 1, "rx_bytes": 48, "send_bytes": 96, "send_wrs": 2, "tx_bytes": 11592663136}
```

`rdma_write_bytes` on `rdmap80s0`, the EFA device closest to the GPU, equals the 11,592,663,040 bytes of the sweep, in 10,500 RDMA writes. The 10,502 sends on `rdmap79s0` are the notifications, which NIXL sends on its first rail. The other six EFA devices did not move.

NVLink case, UCX selection and counters (excerpt):

```text
| initiator intra-node cfg#2                                           |
| remote memory write by ucp_put*(multi) from cuda/GPU0 to cuda/dev[0] |
| 0..inf | zero-copy   | cuda_ipc/cuda                                 |
```

The sum of the 18 links grew by 11,592,663,040 bytes of `Data Tx` on GPU 0 and the same `Data Rx` on GPU 1.

UCX over EFA used the UCX EFA transport (`srd`) with RDMA writes on two EFA devices, but staged the GPU data through host memory:

```text
| 524289..inf | pipeline cuda_copy, write to remote, frag host | 50% on srd/rdmap79s0:1 and 50% on srd/rdmap80s0:1 |
```

With `UCX_TLS=tcp,cuda_copy,self`, UCX used `tcp/eth0` at 1.19 GB/s for 64 MiB, and no EFA counter moved on either node.

### P7-VeraRubin, two instances over multi-node NVLink

Measured on 2026-12-12 on two `p7n-verarubin.88xlarge` instances of one UltraServer with [`kubernetes/nixlbench-p7-verarubin.yaml`](kubernetes/nixlbench-p7-verarubin.yaml): Amazon EKS 1.37, us-east-1, EKS-optimized AL2027 public preview AMI (arm64, NVIDIA, 64 KB pages), kernel 7.3.5, NVIDIA driver 620.70.10, NVIDIA GPU Operator v26.7.3, NVIDIA DRA driver 0.5.1. The image was built from this Dockerfile for arm64 with the default `NIXL_VERSION=v1.6.0` (UCX 1.23.0). One GPU per pod, default sweep, 1 thread, `--check_consistency`, WRITE, five runs.

- Both cases went over multi-node NVLink. In both, the NVLink counters grew by 11,592,663,040 bytes of `Data Tx` on the initiator's GPU and the same `Data Rx` on the target's GPU, which is the byte count of the sweep. UCX did not log `multi-node NVLINK support is requested but not supported`.
- The `cudamalloc` case was slower than the `vmm` case at every block size.
- The bandwidth varies a lot between runs. Run the job several times before you compare two settings.
- The first run with an earlier version of the manifest paired different cases in the two pods (section 2.3), so its output was not usable.

UCX selection for the GPU-to-GPU write (`UCX_PROTO_INFO=y`), `vmm` case:

```text
| initiator inter-node cfg#2                                           |
| remote memory write by ucp_put*(multi) from cuda/GPU0 to cuda/dev[0] |
| 0..inf | zero-copy   | cuda_ipc/cuda                                 |
```

`cudamalloc` case:

```text
| initiator inter-node cfg#2                                                                                      |
| remote memory write by ucp_put*(multi) from cuda/GPU0 to cuda                                                   |
|        1..16M | (?) rndv using zero-copy flushed write to remote, cuda_copy, frag cuda          | cuda_ipc/cuda |
| 16777217..inf | (?) rndv using pipeline zero-copy flushed write to remote, cuda_copy, frag cuda | cuda_ipc/cuda |
```

In the `vmm` case UCX knows the remote GPU (`cuda/dev[0]`) and writes directly. In the `cudamalloc` case the remote device is not named, and UCX uses a rendezvous protocol whose description includes `cuda_copy, frag cuda` on the `cuda_ipc` lane. Why the two allocations get different protocols has not been traced in the UCX source.

### Threads

nixlbench `--num_threads` and vLLM's `num_threads` are different settings ([`nixl_worker.cpp` L200-L251](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/benchmark/nixlbench/src/worker/nixl/nixl_worker.cpp#L200-L251)).

- nixlbench `--num_threads N` runs N benchmark threads. Each thread posts its own transfer requests. It is not passed to the backend's `num_threads`.
- nixlbench `--progress_threads N` sets the backend parameter `num_threads`. vLLM's `num_threads` in `kv_connector_extra_config` sets the same UCX backend parameter, and only when all configured backends are UCX ([vLLM v0.35.0 `base_worker.py` L903-L914](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L903-L914)). The UCX backend uses these threads only for a request with at least 1024 descriptors, and splits the descriptors between them ([`ucx_thread_pool_engine.cpp` L386-L478](https://github.com/ai-dynamo/nixl/blob/cf2461e0efd5839a975d325c92c317b827462745/src/plugins/ucx/ucx_thread_pool_engine.cpp#L386-L478)). It never splits one descriptor.

To emulate vLLM's `num_threads`, run `--num_threads 1 --enable_pt --progress_threads N` with batches of 1024 or more descriptors. Measured on the same nodes (GB/s):

| Case | 1 MiB x 1 | 64 MiB x 1 | 64 KiB x 1024 | 256 KiB x 1024 |
|---|---|---|---|---|
| LIBFABRIC over EFA, `--num_threads` 1 / 4 / 8 | 18.79 / 47.22 / 48.65 | 45.52 / 48.80 / 48.80 | | |
| LIBFABRIC over EFA, `--progress_threads` 0 / 4 / 8 | | | 45.28 / 42.94 / 34.07 | 47.88 / 46.97 / 47.11 |
| UCX over NVLink, `--num_threads` 1 / 4 / 8 | 57.26 / 107.30 / 132.27 | 625.54 / 706.87 / 711.09 | | |
| UCX over NVLink, `--progress_threads` 0 / 4 / 8 | | | 12.76 / 16.41 / 16.16 | 44.04 / 63.95 / 62.99 |

More benchmark threads help small blocks, because more requests are in flight. For UCX over NVLink, 4 progress threads raised the bandwidth of batches of 1024 to 4096 descriptors by 29% to 52%, and 8 were 1.5% to 2.9% slower than 4. For LIBFABRIC, 8 progress threads lowered the bandwidth of 64 KiB batches.

## 5. Compare with a serving engine's KV transfer

1. Build nixlbench with the engine's NIXL version and UCX commit (section 1).
2. Use the engine's backend. vLLM's `NixlConnector` uses `["UCX"]` unless `backends` is set in `kv_connector_extra_config`.
3. Use the engine's direction. vLLM pulls the KV cache by default: the decode worker reads from the prefill worker, so pass `--op_type READ`.
4. Use the engine's descriptor size and count. vLLM registers one NIXL region per attention layer and posts one descriptor per layer and KV block. For example, 16 tokens x 8 KV heads x 2 (K and V) x 128 x 2 bytes is 64 KiB per descriptor. Pass that as `--start_block_size` and `--max_block_size`, and the number of descriptors per request as `--start_batch_size` and `--max_batch_size`.
5. Use the engine's threads: `--num_threads 1 --enable_pt --progress_threads <vLLM num_threads>`.
6. Set `UCX_PROTO_INFO=y` in the engine's pods too, and compare the transport in its log with the transport in nixlbench's log.
7. Divide the engine's KV bytes per request by its transfer time, and compare with nixlbench's bandwidth for the same descriptor size and count. If nixlbench is fast on the same path and the engine is slow, the transfer path is not the bottleneck.

### 5.1 Python benchmark matched to vLLM's `NixlConnector`

nixlbench runs one process per pod and posts neighbouring blocks. [`kv-transfer-python/`](kv-transfer-python) does what vLLM does for one request with tensor parallelism, using the `nixl` Python wheel of the serving image, so it also measures the UCX build that the serving engine really uses.

- Each pod runs `GPUS` processes with one GPU and one NIXL agent each, like vLLM's tensor-parallel ranks. Rank r on the initiator reads from rank r on the target, and all ranks start together.
- The agent settings are vLLM's: progress thread on, `num_threads`, telemetry on.
- Each read is a prepared transfer with a notification (`prep_xfer_dlist`, `make_prepped_xfer`, `transfer`), polled with `check_xfer_state`, and timed by wall clock and by NIXL's telemetry.
- The pieces are separated by gaps, so NIXL cannot merge them and the posted piece count is the real one.
- It prints the NVLink counters before and after, and with `UCX_PROTO_INFO=used` UCX prints how many operations used each protocol.

```bash
cd kv-transfer-python
IMAGE=<serving image with the nixl wheel and torch> ./run.sh together
IMAGE=<...> GPUS=1 ./run.sh one-rank
IMAGE=<...> ./run.sh serial SERIAL=1
kubectl delete pod nixl-target nixl-initiator && kubectl delete computedomain nixl-kv-bench && kubectl delete configmap nixl-kv-bench
```

Delete the pods before the ComputeDomain. `run.sh` uses the current kubectl context and namespace, and saves the log of both pods in the current directory.

What it showed on the two `p7n-verarubin.88xlarge` instances above with `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.1` (NIXL 1.5.0 wheel), READ, GPU to GPU across instances:

- The time follows the piece count, not the bytes: the same number of pieces takes the same time for different totals.
- Concurrent rank pairs slow each other down. Four pairs started together take several times longer than the same four pairs taking turns (`SERIAL=1`). `NIXL_THREADS` 0 or 8 and `POLL_MS=1` did not change it.
- The cause is a GPU driver call that UCX makes for every piece. `pods.yaml` sets `UCX_MEMTYPE_CACHE=n`, as the Dynamo recipes do. Without the cache, UCX looks up the memory type of each piece, and for GPU memory that lookup exports a dma-buf of the whole allocation and closes it again (`uct_cuda_copy_md_mem_query` in `src/uct/cuda/cuda_copy/cuda_copy_md.c`). A loop of only that driver call (`cuMemGetHandleForAddressRange` with `CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD`, then `close`), without NIXL or UCX, gets slower per call as more processes run it, although each process uses its own GPU. The same pattern appears on `p6-b200.48xlarge`, less strongly.
- `UCX_CUDA_COPY_DMABUF=n` removes the slowdown: UCX skips the export, and four pairs started together then take the same time per piece as one pair. Pieces above 512 KiB still use `cuda_ipc`, and the NVLink counters grow as before. To compare, run the benchmark twice:

  ```bash
  IMAGE=<serving image> ./run.sh baseline
  IMAGE=<serving image> ./run.sh dmabuf-n UCX_CUDA_COPY_DMABUF=n
  ```

  In a disaggregated vLLM deployment, set it on the prefill and the decode worker. The option also stops UCX from registering GPU memory with RDMA devices through dma-buf, so check before using it with an RDMA transport in `UCX_TLS`; it was tested here only with `cuda_copy,cuda_ipc,tcp`.
- Keep `UCX_MEMTYPE_CACHE=n`. Turning the cache on would also avoid the lookup, but the Dynamo GB300 recipe gives the reason it is off: ["UCX's memory-type cache misattributes MNNVL-mapped buffers"](https://github.com/ai-dynamo/dynamo/blob/3828441b4bf277d3b3a2a9663bda81261ea4a6ec/recipes/inkling/vllm/disagg-gb300-agentic/kustomize/base/deploy.yaml#L183-L184). `UCX_MEMTYPE_CACHE=y` was not tested here.
- The benchmark reproduced the KV transfer time of vLLM v0.33.0 in the same image for the same bytes and piece count, so the time is spent in the NIXL and UCX path, not in vLLM's own code.
- With this image's UCX, a GPU-to-GPU READ of up to 524,288 bytes goes over `tcp/eth0`, and only larger pieces use `cuda_ipc`. vLLM posts one piece per layer and run of neighbouring KV blocks, so with the default `--block-size 16` most pieces are far below that and travel over TCP. `UCX_RNDV_SCHEME=get_zcopy` lowered the boundary to 150,457 bytes, but did not remove the slowdown between concurrent ranks.
- The growth of the NVLink counters matched the bytes of the pieces above 512 KiB.

## 6. Known issues

- UCX over EFA stages GPU memory through host memory, so use the LIBFABRIC backend on EFA. UCX probes dmabuf support with `ibv_reg_dmabuf_mr` and the access flags `UCT_IB_MEM_ACCESS_FLAGS`, which include remote atomics ([`ib_md.c` L1337-L1361](https://github.com/openucx/ucx/blob/221bb2a2f70539f9e51bca4a5bff1d88249e2bca/src/uct/ib/base/ib_md.c#L1337-L1361)). On `p6-b200.48xlarge` (EFA driver 3.3.1g) that call returned `EOPNOTSUPP`, while the same call without remote atomics returned `EBADF` (dmabuf supported). `ucx_info -d` then lists only `host` memory for the EFA memory domains. UCX reached 14.8 GB/s at 64 MiB, and 2 to 5 GB/s for batches of 64 KiB to 256 KiB descriptors, against 45 to 49 GB/s for LIBFABRIC.
- `--enable_vmm` needs an IMEX channel. Without one, `cuMemCreate` with a fabric handle fails with CUDA error 800.
- Two pods on one instance do not get `cuda_ipc` for `cudaMalloc` buffers (section 2.2). Two pods on two `p7n-verarubin.88xlarge` instances with an IMEX channel do (section 4).
- Do not set `UCX_RNDV_THRESH`. NIXL sets it to `inf`. Any other value, with NIXL's default peer error handling, makes UCX require memory invalidation support that the EFA transport does not have.
- The initiator must start first and the target must connect within 25 s. If the target's log ends with `ASIO Connection failed`, start the pods again. The P7-VeraRubin manifest retries on the target instead (section 2.3). When a pod runs several cases, check that both pods ran the same case: a target that skips a failed case pairs with the initiator's previous case.
- `NIXL_VERSION` must be `v1.1.0` or later (ASIO runtime).
- Do not set `NIXL_VERSION` to v1.2.0, v1.3.0 or v1.3.1 for LIBFABRIC. These releases batch writes with `FI_MORE` ([#1626](https://github.com/ai-dynamo/nixl/pull/1626)) and can leave a batch unsubmitted until later traffic on the same EFA device, which makes KV transfers hang or take minutes. [#1966](https://github.com/ai-dynamo/nixl/pull/1966) fixed it in v1.3.2, v1.4.0 and later.
- For LIBFABRIC on GB200 and other systems that register GPU memory through dmabuf, use EFA installer 1.49.0 or later (libfabric 2.4.0amzn5.0 or later). Older libfabric failed to register GPU memory ([#1609](https://github.com/ai-dynamo/nixl/issues/1609)). The image uses EFA installer 1.52.0.
