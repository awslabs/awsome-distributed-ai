<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# llm-d test cases

[llm-d](https://github.com/llm-d/llm-d) deployments on AWS. llm-d puts a Kubernetes-native, inference-aware router (the Endpoint Picker, EPP, from the [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension)) in front of ordinary model-server pods. Each recipe directory below holds its model-specific values and its own README; the parts they share are described on this page.

| Test case | Hardware | Topology | Images |
| --- | --- | --- | --- |
| [`dsv4flash-agg`](./dsv4flash-agg) | 1× B200 (`p6-b200.48xlarge`, 8 GPU) | DeepSeek-V4-Flash-0731 as 4× aggregated SGLang tp=2 replicas behind the llm-d router (v1.0.0 optimized-baseline, Standalone Mode: EPP + Envoy sidecar, no Gateway controller). Replicas are discovered through an `InferencePool`; prefix-cache-aware routing | `lmsysorg/sglang:v0.5.22`, `ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0` (pinned by the chart) |

| Path | What it is |
| --- | --- |
| [`charts/sglang-modelserver/`](./charts/sglang-modelserver) | Helm chart for SGLang replicas that an `InferencePool` selects, plus an optional benchmark client pod. A recipe sets the model, `tp`, engine flags, instance types and resources in its `modelserver.values.yaml`; the defaults and each value are described in [`values.yaml`](./charts/sglang-modelserver/values.yaml) |
| `<recipe>/router/` | The recipe's values for the llm-d `llm-d-router-standalone` chart, and an optional flow-control overlay |

## CRDs

The router chart creates an `InferencePool`, so the cluster needs that CRD from the Gateway API Inference Extension. It is cluster-scoped and adds resource types only:

```bash
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/v1-manifests.yaml
```

Flow control also needs the `InferenceObjective` CRD from the llm-d-router v1.0.0 release:

```bash
kubectl apply -f https://github.com/llm-d/llm-d-router/releases/download/v1.0.0/manifests.yaml
```

## Standalone Mode

The recipes install the router with the `llm-d-router-standalone` chart (`oci://ghcr.io/llm-d/charts/llm-d-router-standalone`, v1.0.0). It creates the `InferencePool` and one pod running EPP with an Envoy sidecar, so no Gateway API controller is needed. Clients send requests to the `<release>-epp` Service on port 80. Envoy asks EPP over `ext_proc` which replica to use, and EPP picks one of the Ready pods the `InferencePool` selects by label. Pods join the pool when they turn Ready and leave when they stop being Ready, so scaling needs no router change. Without flow control, EPP logs `InferenceObjective GVK does not exist ... Skipping`. That is expected.

## Values layering

Each recipe layers the router values in this order, the later file winning:

1. llm-d v1.0.0 [`guides/recipes/router/base.values.yaml`](https://github.com/llm-d/llm-d/blob/v1.0.0/guides/recipes/router/base.values.yaml), passed to `helm -f` by URL.
2. llm-d v1.0.0 [`guides/optimized-baseline/router/optimized-baseline.values.yaml`](https://github.com/llm-d/llm-d/blob/v1.0.0/guides/optimized-baseline/router/optimized-baseline.values.yaml), passed by URL.
3. `<recipe>/router/values.yaml`: the recipe's overrides. Make changes here.
4. `<recipe>/router/flow-control.values.yaml`: optional, see [Flow control](#flow-control).

`helm -f` accepts a URL, so the two upstream files are read from the `v1.0.0` tag instead of being copied:

```bash
LLMD=https://raw.githubusercontent.com/llm-d/llm-d/v1.0.0/guides
helm upgrade --install <release> oci://ghcr.io/llm-d/charts/llm-d-router-standalone --version v1.0.0 -n $NS \
  -f $LLMD/recipes/router/base.values.yaml \
  -f $LLMD/optimized-baseline/router/optimized-baseline.values.yaml \
  -f router/values.yaml
```

The chart writes each `epp.pluginsCustomConfig` key into ConfigMap `<release>-epp`, and EPP loads `/config/<pluginsConfigFile>`.

## Flow control

With llm-d's flow control on, EPP holds requests once the pool is saturated and releases them by priority as slots free up, instead of letting the backlog form in the model servers' queues. With the `concurrency-detector` as saturation detector, EPP queues new requests once more than ready replicas × `maxConcurrency` requests are in flight. As slots free up, it releases them by priority band, then round-robin across `x-llm-d-inference-fairness-id` values, then first come, first served. Clients pick a priority with the `x-llm-d-inference-objective` header, which names an `InferenceObjective`; requests with neither header go into one default flow at priority 0.

- If `maxConcurrency` is too high, the backlog moves back into the model servers, where priority does not apply. If it is too low, GPUs sit idle. See [Tune Flow Control Concurrency](https://github.com/llm-d/llm-d/blob/v1.0.0/docs/operations/traffic/flow-control-tuning.md).
- A full queue or an expired TTL returns `429` with `x-llm-d-request-dropped-reason` (`rejected-saturated` / `rejected-ttl-expired`).
- Clients can set the `x-llm-d-*` headers themselves. Behind a public endpoint, strip them and set them from the caller's identity.

Each recipe's `router/README.md` lists the values it uses and how they were chosen.
