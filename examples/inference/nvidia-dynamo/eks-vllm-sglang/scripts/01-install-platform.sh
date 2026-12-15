#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Installs the Dynamo platform (operator and CRDs) and the Hugging Face token secret.
# HF_TOKEN is optional: export it in your shell for gated models. Without it, an existing
# hf-token-secret is left as it is, and a placeholder is created if there is none.

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# curl, not `helm fetch`: helm fetch fails when any local repository has no cached index.
curl -fsSL -o "$tmp/dynamo-platform-${DYNAMO_VERSION}.tgz" \
  "https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-${DYNAMO_VERSION}.tgz"
h upgrade --install dynamo-platform "$tmp/dynamo-platform-${DYNAMO_VERSION}.tgz" \
  -n "$NAMESPACE" --create-namespace -f manifests/platform/values.yaml --wait --timeout 10m

# Key name HF_TOKEN: the download job reads it as an environment variable.
if [ -n "${HF_TOKEN:-}" ]; then
  k create secret generic hf-token-secret -n "$NAMESPACE" \
    --from-literal=HF_TOKEN="$HF_TOKEN" --dry-run=client -o yaml | k apply -f -
elif ! k get secret hf-token-secret -n "$NAMESPACE" >/dev/null 2>&1; then
  k create secret generic hf-token-secret -n "$NAMESPACE" --from-literal=HF_TOKEN=placeholder
fi

k get pods -n "$NAMESPACE"
k get crd | grep -i dynamo || { echo "No Dynamo CRDs found" >&2; exit 1; }
k get pvc "$PVC" -n "$NAMESPACE" >/dev/null 2>&1 || \
  echo "Note: PersistentVolumeClaim $PVC does not exist in $NAMESPACE yet; create it before the next step (README, Prerequisites)."
