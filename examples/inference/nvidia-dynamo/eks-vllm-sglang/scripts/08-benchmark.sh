#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Runs an AIPerf concurrency sweep from inside the cluster and saves the output under results/.
# Usage: 08-benchmark.sh <scenario>
# Tunables: CONCURRENCIES (default 1,4,16), ISL (2000), OSL (256), REQUESTS (100).

scenario="${1:?usage: $0 <scenario>}"
model_info "$(scenario_model "$scenario")"
export JOB="bench-$scenario" MODEL="$MODEL_ID"
export URL="http://${scenario}-frontend.${NAMESPACE}.svc.cluster.local:8000"
export CONCURRENCIES="${CONCURRENCIES:-1,4,16}" ISL="${ISL:-2000}" OSL="${OSL:-256}" REQUESTS="${REQUESTS:-100}"

k delete job "$JOB" -n "$NAMESPACE" --ignore-not-found
envsubst '$JOB $NAMESPACE $URL $CONCURRENCIES $MODEL $MODEL_PATH $PVC $ISL $OSL $REQUESTS $NODE_SELECTOR_KEY $NODE_SELECTOR_VALUE' \
  < manifests/jobs/benchmark.yaml | k apply -f -

k wait -n "$NAMESPACE" --for=condition=Ready pod -l "job-name=$JOB" --timeout=300s
mkdir -p results
k logs -n "$NAMESPACE" -f "job/$JOB" | tee "results/$JOB-$(date +%Y%m%d-%H%M%S).log"
