<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# DeepSeek-V4-Flash on SGLang behind the llm-d router, aggregated (B200, EKS)

This sample runs four aggregated SGLang replicas, each doing both prefill and decode, of `deepseek-ai/DeepSeek-V4-Flash-0731` (`tp=2` each, DSpark speculative decoding) on one `p6-b200.48xlarge`. They sit behind the [llm-d](https://github.com/llm-d/llm-d) router configured as in the v1.0.0 [`optimized-baseline`](https://github.com/llm-d/llm-d/tree/v1.0.0/guides/optimized-baseline) guide, in [Standalone Mode](../README.md#standalone-mode). The Endpoint Picker (EPP) picks a replica for every request by prefix-cache affinity and token load.

The sample shows two llm-d router features on aggregated SGLang: prefix-cache affinity with token-load scoring, and optional [flow control with priority bands](#flow-control-and-priority-optional).

```mermaid
flowchart LR
    client["client"] -->|HTTP| svc["Service dsv4flash-router-epp :80"]
    subgraph routerPod["Pod dsv4flash-router-epp"]
        envoy["envoy-proxy :8081"]
        epp["epp :9002 ext_proc / :9090 metrics"]
        envoy <-->|ext_proc gRPC| epp
    end
    svc --> envoy
    subgraph ms["Deployment dsv4flash-sglang (4 pods x 2 B200)"]
        p["SGLang replica :8000 (x4)"]
    end
    envoy ==>|"to the pod EPP picked"| ms
    pool[("InferencePool dsv4flash-router<br/>selector llm-d.ai/guide=dsv4flash")]
    epp -.->|watch InferencePool / Pods| pool
    epp -.->|scrape /metrics: queue, KV, page size| ms
```

| Path | What it is | Details |
| --- | --- | --- |
| [`modelserver.values.yaml`](./modelserver.values.yaml) | Values for the shared [`sglang-modelserver`](../charts/sglang-modelserver) chart: model, `tp`, engine flags, instance types, resources | Comments in the file |
| [`router/`](./router) | This sample's overrides for the `llm-d-router-standalone` chart, and the optional flow-control overlay | [`router/README.md`](./router/README.md) |

## Prerequisites

- EKS with a `p6-b200.48xlarge` node, the NVIDIA device plugin, and the node tainted `nvidia.com/gpu:NoSchedule`.
- `kubectl` and Helm ≥ 3.8 (OCI charts).
- Local NVMe for the 156 GB of weights: `/opt/dlami/nvme` on HyperPod, or `/mnt/k8s-disks/0` on self-managed EKS after `/usr/bin/setup-local-disks raid0 --no-bind-mounts` on the node.
- About 8 CPU free for the router pod (it tolerates the GPU node).

Pre-stage the weights. On self-managed EKS, first change the `nvme` volume's `hostPath` in `../../sglang/download-model-daemonset.yaml` from `/opt/dlami/nvme` to `/mnt/k8s-disks/0` (the script applies that file as is):

```bash
cd examples/inference/llm-d/dsv4flash-agg
sed -i 's#path: /opt/dlami/nvme#path: /mnt/k8s-disks/0#' ../../sglang/download-model-daemonset.yaml   # self-managed EKS only
../../sglang/download-model.sh deepseek-ai/DeepSeek-V4-Flash-0731 p6-b200.48xlarge
kubectl logs -f -l app=model-downloader     # wait for "Download complete!"
kubectl delete daemonset model-downloader
```

## Deploy

Run from this directory:

```bash
export NS=dsv4flash-llmd
export NVME_HOST_PATH=/mnt/k8s-disks/0     # /opt/dlami/nvme on HyperPod
export LLMD=https://raw.githubusercontent.com/llm-d/llm-d/v1.0.0/guides
```

1. Install the `InferencePool` CRD as in [CRDs](../README.md#crds).

2. Install the SGLang model servers:

   ```bash
   helm upgrade --install dsv4flash-sglang ../charts/sglang-modelserver -n $NS --create-namespace \
     -f modelserver.values.yaml --set nvmeHostPath=$NVME_HOST_PATH
   ```

3. Install the llm-d router, with the two upstream values files read by URL ([Values layering](../README.md#values-layering)):

   ```bash
   helm upgrade --install dsv4flash-router oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
     --version v1.0.0 -n $NS \
     -f $LLMD/recipes/router/base.values.yaml \
     -f $LLMD/optimized-baseline/router/optimized-baseline.values.yaml \
     -f router/values.yaml
   ```

4. Wait for the replicas (about 22 min on a fresh node, including the image pull and an empty JIT cache; about 3 min on a warm restart):

   ```bash
   kubectl -n $NS rollout status deploy/dsv4flash-sglang --timeout=45m
   kubectl -n $NS get inferencepool,deploy,pods,svc
   ```

## Verify

EPP should see 4 ready replicas, and a request through the router should return `391`:

```bash
kubectl -n $NS get endpointslices -l kubernetes.io/service-name=dsv4flash-router-epp-model-servers \
  -o jsonpath='{range .items[*].endpoints[*]}{.addresses[0]} ready={.conditions.ready}{"\n"}{end}'   # 4 x ready=true

kubectl -n $NS port-forward svc/dsv4flash-router-epp 8080:80 &
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
  "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}],
  "max_tokens": 64}' | python3 -m json.tool
```

Repeating a long prompt should show `usage.prompt_tokens_details.cached_tokens` covering almost all of it from the second request on (prefix affinity).

## Flow control and priority (Optional)

The overlay turns on [flow control](../README.md#flow-control) with three tiers, and queues new requests once the pool holds ready replicas × 128 in flight (512 with 4 replicas). Why each value was chosen is in [Flow control overlay](./router/README.md#flow-control-overlay).

| `x-llm-d-inference-objective` | Priority |
| --- | --- |
| `premium` | 100 |
| `standard`, or no header | 0 |
| `best-effort` | -10 |

1. Install the `InferenceObjective` CRD as in [CRDs](../README.md#crds).

2. Re-run [Deploy](#deploy) step 3 with the overlay added last:

   ```bash
   helm upgrade --install dsv4flash-router oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
     --version v1.0.0 -n $NS \
     -f $LLMD/recipes/router/base.values.yaml \
     -f $LLMD/optimized-baseline/router/optimized-baseline.values.yaml \
     -f router/values.yaml \
     -f router/flow-control.values.yaml
   ```

3. Check that it is on, and send a premium request for tenant `tenant-a`:

   ```bash
   kubectl -n $NS logs deploy/dsv4flash-router-epp -c epp | grep 'Initializing Flow Control layer'
   kubectl -n $NS get inferenceobjectives    # premium, standard, best-effort

   kill %1 2>/dev/null   # stop the port-forward from Verify; the upgrade replaced the EPP pod
   kubectl -n $NS port-forward svc/dsv4flash-router-epp 8080:80 &
   curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -H 'x-llm-d-inference-objective: premium' -H 'x-llm-d-inference-fairness-id: tenant-a' \
     -d '{"model": "deepseek-ai/DeepSeek-V4-Flash-0731", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16}'
   ```

Requests queue only above 512 in flight. To see priority in effect, follow [Verifying flow control](./router/README.md#verifying-flow-control), and start it before step 1: its baseline run needs flow control off. Its [Reference results](./router/README.md#reference-results) are from one run on this node. To turn flow control off, re-run [Deploy](#deploy) step 3 as written, without the overlay.

## Scaling (Optional)

`helm upgrade dsv4flash-sglang ../charts/sglang-modelserver -n $NS --reuse-values --set replicas=N`. Pods join or leave the pool by readiness, with no router change. Prefer this over `kubectl scale`, which the next `helm upgrade` resets.

## Cleanup

```bash
helm uninstall dsv4flash-router -n $NS
helm uninstall dsv4flash-sglang -n $NS
kubectl delete namespace $NS
# Cluster-scoped CRDs. Remove them only if nothing else uses them:
# kubectl delete -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/v1-manifests.yaml
# kubectl delete -f https://github.com/llm-d/llm-d-router/releases/download/v1.0.0/manifests.yaml   # if installed for flow control
```

## Known limitations

- Verified on one B200 node (4 replicas) on EKS only. The chart also accepts the HyperPod node label `ml.p6-b200.48xlarge`, but that is untested.
- Any load balancer between clients and the Service needs an idle timeout as long as the longest time to first token you expect.
