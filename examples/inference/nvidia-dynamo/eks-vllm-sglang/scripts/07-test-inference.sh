#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Sends one chat request through a port-forward. Usage: 07-test-inference.sh <scenario> [prompt]
# Needs curl and jq. LOCAL_PORT (default 8000) is the local port of the port-forward.

scenario="${1:?usage: $0 <scenario> [prompt]}"
prompt="${2:-Explain NVLink in one sentence.}"
model_info "$(scenario_model "$scenario")"
port="${LOCAL_PORT:-8000}"

# kubectl directly, not k(): $! must be the kubectl process so that the trap can stop it.
kubectl ${KUBE_CONTEXT:+--context "$KUBE_CONTEXT"} port-forward -n "$NAMESPACE" "svc/${scenario}-frontend" "$port:8000" >/dev/null 2>&1 &
pf=$!; trap 'kill $pf 2>/dev/null' EXIT
for _ in $(seq 30); do curl -sf --max-time 300 "localhost:$port/v1/models" >/dev/null && break; sleep 1; done

echo "== /v1/models";  curl -sf --max-time 300 "localhost:$port/v1/models"; echo
echo "== /v1/chat/completions"
curl -sf --max-time 300 "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "$(jq -n --arg m "$MODEL_ID" --arg p "$prompt" \
        '{model: $m, messages: [{role: "user", content: $p}], max_tokens: 128, stream: false}')"
echo
