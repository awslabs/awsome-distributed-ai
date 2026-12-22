#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Downloads a model to the shared volume once. Usage: 02-download-model.sh <model key>
# Model keys are defined in env_vars (model_info). qwen is about 1.5 GB.

key="${1:?usage: $0 <model key, for example qwen>}"
model_info "$key"
export JOB="download-$key"
k get pvc "$PVC" -n "$NAMESPACE" >/dev/null || { echo "PersistentVolumeClaim $PVC not found in $NAMESPACE" >&2; exit 1; }

k delete job "$JOB" -n "$NAMESPACE" --ignore-not-found
envsubst '$JOB $NAMESPACE $MODEL_ID $MODEL_PATH $PVC $NODE_SELECTOR_KEY $NODE_SELECTOR_VALUE' \
  < manifests/jobs/download-model.yaml | k apply -f -

echo "Started. $MODEL_ID -> $MODEL_PATH"
echo "  follow:    kubectl logs -n $NAMESPACE -f job/$JOB"
echo "  done when: kubectl get job -n $NAMESPACE $JOB   shows 1/1"
