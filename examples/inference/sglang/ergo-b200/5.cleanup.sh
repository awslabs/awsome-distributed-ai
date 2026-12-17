#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Remove everything steps 2 to 4 created in the namespace: the engines, the
# router, the trace store of TRACE=on, the harness Job, its ConfigMap and its run lock, the EFA counter
# readers and the weight stagers. Reads no other setting: everything carries one of the
# labels below. Kept on purpose: the weights staged on the nodes' NVMe (a
# later ./2.stage-model.sh skips the copy; remove <NVME_HOST_PATH>/models on
# the nodes to free that space), the stager's ServiceAccount, which may carry
# a Pod Identity association, and the namespace.
#
# Usage:
#   ./5.cleanup.sh

set -euo pipefail
# The one script that deletes: it takes the namespace only from NAMESPACE,
# never from the kubeconfig, so a new shell cannot point it elsewhere.
NAMESPACE=${NAMESPACE:?set NAMESPACE to the namespace of steps 2 to 4}
k() { kubectl -n "$NAMESPACE" "$@"; }
echo "5.cleanup.sh: deleting in context $(kubectl config current-context), namespace $NAMESPACE" >&2

k delete deployment,service -l app=ergo-b200 --ignore-not-found
k delete deployment,service,serviceaccount,role,rolebinding -l app=ergo-b200-router --ignore-not-found
k delete deployment,service,configmap,networkpolicy -l app=ergo-b200-tempo --ignore-not-found
k delete job -l app=ergo-harness --ignore-not-found
k delete serviceaccount,role,rolebinding -l app=ergo-harness --ignore-not-found
k delete configmap ergo-harness ergo-harness-lock --ignore-not-found
k delete daemonset efa-counter-reader --ignore-not-found
k delete daemonset -l app=model-stager --ignore-not-found
k delete pod -l app=ergo-preflight --ignore-not-found
pods='app in (ergo-b200, ergo-b200-router, ergo-b200-tempo, ergo-harness, efa-counter-reader, model-stager, ergo-preflight)'
if [ -n "$(k get pods -l "$pods" -o name)" ]; then
    k wait --for=delete pod -l "$pods" --timeout=10m
fi
