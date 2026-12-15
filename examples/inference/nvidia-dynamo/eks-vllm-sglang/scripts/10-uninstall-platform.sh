#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ./env_vars ] || { echo "env_vars not found: cp env_vars.example env_vars and edit it" >&2; exit 1; }
source ./env_vars

# Uninstalls the Dynamo platform. Run `09-cleanup-inference.sh all` first.
# Leaves: the namespace, hf-token-secret, and the PersistentVolumeClaim and its data.

read -r -p "Uninstall dynamo-platform from namespace $NAMESPACE (context: ${KUBE_CONTEXT:-current})? [y/N] " ok
[ "$ok" = y ] || exit 1
h uninstall dynamo-platform -n "$NAMESPACE"
