#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Removes inference deployments and benchmark jobs. Usage: 09-cleanup-inference.sh <scenario|all>
# Leaves the platform and everything on the shared volume in place.
# Order: the DynamoGraphDeployment first, then, once its pods are gone, any other object of the scenario manifest.

target="${1:?usage: $0 <scenario|all>}"
if [ "$target" = all ]; then scenarios="$SCENARIOS"; else scenario_model "$target" >/dev/null; scenarios="$target"; fi

for s in $scenarios; do
  k delete dynamographdeployment "$s" -n "$NAMESPACE" --ignore-not-found
  k delete job "bench-$s" -n "$NAMESPACE" --ignore-not-found
  k wait --for=delete pod -n "$NAMESPACE" -l "nvidia.com/dynamo-graph-deployment-name=$s" --timeout=600s
  left=$(k get pods -n "$NAMESPACE" -l "nvidia.com/dynamo-graph-deployment-name=$s" -o name)
  if [ -n "$left" ]; then echo "Pods of $s are still present; its other objects are left in place:"; echo "$left"; continue; fi
  for f in manifests/scenarios/"$s"/*.yaml; do render "$f" | k delete -f - --ignore-not-found; done
done
k get pods -n "$NAMESPACE"
