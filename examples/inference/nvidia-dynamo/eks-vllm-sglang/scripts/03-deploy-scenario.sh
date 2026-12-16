#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Deploys one scenario. Usage: 03-deploy-scenario.sh <scenario>     (scenarios: see env_vars, SCENARIOS)
# GPUs needed: aggregated 1, disaggregated 2.
# Remove other deployments first if they hold the GPUs (09-cleanup-inference.sh).

scenario="${1:?usage: $0 <scenario>   (one of: $SCENARIOS)}"
scenario_model "$scenario" >/dev/null
[ -d "manifests/scenarios/$scenario" ] || { echo "No manifests/scenarios/$scenario" >&2; exit 1; }
if grep -q 'SGLANG_UCX_IMAGE' manifests/scenarios/"$scenario"/*.yaml && [ -z "${SGLANG_UCX_IMAGE:-}" ]; then
  echo "$scenario needs SGLANG_UCX_IMAGE (build docker/sglang-ucx.Dockerfile, set it in env_vars)" >&2; exit 1
fi

others=$(k get dynamographdeployment -n "$NAMESPACE" -o name 2>/dev/null | grep -v "/$scenario\$" || true)
if [ -n "$others" ]; then echo "Note: other deployments are present and may hold GPUs:"; echo "$others"; fi

for f in manifests/scenarios/"$scenario"/*.yaml; do render "$f" | k apply -f -; done

echo
echo "Watch:  kubectl get pods -n $NAMESPACE -w"
echo "State:  kubectl get dynamographdeployment -n $NAMESPACE $scenario"
echo "Then:   scripts/07-test-inference.sh $scenario"
