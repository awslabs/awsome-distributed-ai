<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# Measurement harness

[`../4.measure.sh`](../4.measure.sh) runs these files in a Job inside the cluster: it generates the traffic, ramps the offered rate through the router, scores each rate against the latency objectives, and checks the run end to end. Run it through `4.measure.sh`; the files are not meant to be called one by one.

The harness comes from the [disaggregated inference use case](../../../use-cases/disaggregated-inference-prefill-decode), which measures the same quantities from a workstation for two fixed layouts. The table says, for every file here, where it comes from and what differs. "Unchanged" files are byte-identical to the use case's file at commit [`b26ac27a`](https://github.com/awslabs/awsome-distributed-ai/tree/b26ac27a6e071374d2937ad75631e90f9067c971/examples/use-cases/disaggregated-inference-prefill-decode); the blob column is that file's git blob, so `git hash-object <file>` here prints the same value. The numbered steps of the use case lose their numbers here, because this directory is not run in order by hand.

| File | Source in the use case | Blob at `b26ac27a` | Here |
|---|---|---|---|
| `generate_agentic.py` | `2.generate-agentic.py` | `3a73fecca0fb` | Unchanged |
| `generate_long_context.py` | `3.generate-long-context.py` | `aa215b30c4b2` | Unchanged |
| `requirements.txt` | `requirements.txt` | `ecdabf04461f` | Unchanged |
| `scoring.py` | `scoring.py` | `58e5c33df19f` | Unchanged |
| `shape-a.json`, `shape-b.json` | same names | `d0fa906fdbdd`, `b6981ca368f1` | Unchanged |
| `benchmark.py` | `benchmark.py` | `dc3af1cdaaad` | Changed. Speaks either SGLang's native `/generate` or the OpenAI completions API with token-id prompts (`--api openai`, for vLLM). Sends a request id with every call and records the id the engine reports, so a call can be found in the engine logs. Keeps the output token count of the server's last streamed event, and records wall-clock send, first-token and end times |
| (not copied) | `config.example.json` | `449bd02bdd94` | Not copied; read only by `deployment.py` |
| (not copied) | `deployment.py` | `758cd8f653a2` | Not copied; the use case's own deployment, which nothing in this example runs |
| `collect.py` | `5.collect.py` | `a246ba1b8fd6` | Changed. Drops `--config`, which collected the use case's own resources and logs by its labels |
| `ramp.py` | `4.ramp.py` | `57ccba6c6ba9` | Changed. Passes `--api` and `--served-model-name` through to `benchmark.py`; the default rates come from `benchmark.py` |
| `traffic.py` | `traffic.py` | `679715338c37` | Changed. Loads a staged checkpoint whose `tokenizer_config.json` names a tokenizer class only its engine registers (Amazon Ergo's) from its `tokenizer.json`, and accepts tokenizers without a BOS or EOS token |
| `verify_image.py` | `verify_image.py` | `2df161a6ccc8` | Changed. Also inspects a vLLM image: the installed versions and the NIXL backend vLLM falls back to when its launch flags name none |
| `verify_transport.py` | `7.verify-transport.py` | `7826bdd8bc33` | Changed. Finds the engines and the EFA counter readers by label selector instead of the use case's fixed Deployment names, so it works for any replica count; reads each engine's launch plan from the pod. The use case's `--config` mode, which read the use case's own deployment from a `config.json` (template `config.example.json`) through `deployment.py`, is removed, and with it the options and outputs only that mode used: `--bandwidth-gib-s`, `--bandwidth-evidence`, the `attribution` result and the `VALIDATED-SELECTORS-ONLY` status. `--selector` and `--model` are now required |
| `test_benchmark.py`, `test_collect.py`, `test_lab.py` | same names | `56eaeda8074a`, `44ff2ad67440`, `562c2bbc550d` | Changed to cover the changes above |
| `e2e_check.py` | - | - | New. Checks one run end to end (every call sent and completed, every completed call found in the logs of every role, the KV transfer over EFA for PD, the scored summary) and prints `{"result": "PASS"}` or `{"result": "FAIL"}` |
| `in_cluster.py` | - | - | New. The harness Job's driver: runs the transport check (PD only), the traffic generator and the ramp in order and records each step's exit status in `harness.json` |
| `harness-job.yaml` | - | - | New. The Job `4.measure.sh` renders |
| `harness-verify-rbac.yaml` | - | - | New. The harness's ServiceAccount may get and list pods and `exec` into pods of its namespace, which `verify_transport.py` needs to read the engines' launch plans and the counter readers' counters |
| `efa-counter-reader.yaml` | - | - | New. A DaemonSet on the host network, created only during a PD measurement, from which `verify_transport.py` reads each node's EFA RDMA byte counters. The repository's [`observability/efa-node-exporter`](../../../../observability/efa-node-exporter) exports the same counters; this reader is used instead so that a measurement needs no Prometheus, and it runs only while a PD measurement does, with no Linux capability |
| `test_e2e_check.py`, `test_in_cluster.py`, `test_verify_transport.py` | - | - | New tests of the new and changed files |

## Unit tests

The tests run on a CPU machine with Python 3.12, no cluster or GPU:

```bash
cd examples/inference/ergo-b200/measure
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -p 'test_*.py'
```

The run ends with `OK` (72 tests).
