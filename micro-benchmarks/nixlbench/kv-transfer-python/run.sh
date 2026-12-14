#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Runs nixl_kv_transfer_bench.py between two instances and saves the logs of both pods.
# Usage: IMAGE=<serving image with the nixl wheel and torch> ./run.sh [label] [NAME=value ...]
#   NAME=value pairs become environment variables of both pods, for example
#   SERIAL=1, POLL_MS=1, UCX_RNDV_SCHEME=get_zcopy or UCX_CUDA_COPY_DMABUF=n.
# Tunables: GPUS (4, rank pairs), NIXL_THREADS (8), UCX_TLS (cuda_copy,cuda_ipc,tcp), UCX_PROTO_INFO (used)
set -euo pipefail
cd "$(dirname "$0")"
: "${IMAGE:?set IMAGE to the serving image you compare with}"
label="${1:-default}"; shift || true
EXTRA_ENV=""; for kv in "$@"; do EXTRA_ENV+="    - { name: ${kv%%=*}, value: \"${kv#*=}\" }"$'\n'; done
export IMAGE EXTRA_ENV GPUS="${GPUS:-4}" NIXL_THREADS="${NIXL_THREADS:-8}" \
       UCX_TLS="${UCX_TLS:-cuda_copy,cuda_ipc,tcp}" UCX_PROTO_INFO="${UCX_PROTO_INFO:-used}"
V='$IMAGE $ROLE $TARGET_IP $NIXL_THREADS $UCX_TLS $UCX_PROTO_INFO $EXTRA_ENV $GPUS'
kubectl delete pod nixl-target nixl-initiator --ignore-not-found > /dev/null
kubectl create configmap nixl-kv-bench --from-file=nixl_kv_transfer_bench.py --dry-run=client -o yaml | kubectl apply -f - > /dev/null
ROLE=target TARGET_IP="" envsubst "$V" < pods.yaml | kubectl apply -f - > /dev/null
kubectl wait pod/nixl-target --for=condition=Ready --timeout=600s > /dev/null
TARGET_IP=$(kubectl get pod nixl-target -o jsonpath='{.status.podIP}'); export TARGET_IP
ROLE=initiator envsubst "$V" < pods.yaml | kubectl apply -f - > /dev/null
kubectl wait pod/nixl-initiator --for=jsonpath='{.status.phase}'=Succeeded --timeout=900s > /dev/null || true
out="nixl-kv-bench-${label}-$(date -u +%Y%m%dT%H%M%SZ).log"
{ echo "# label=${label} gpus=${GPUS} threads=${NIXL_THREADS} UCX_TLS=${UCX_TLS} extra=$*"
  kubectl get pods -l app=nixl-kv-bench -o wide
  echo "## initiator"; kubectl logs nixl-initiator
  echo "## target"; kubectl logs nixl-target; } > "$out" 2>&1
grep -a '^ranks\|^case\|MiB/\|data check\|nvlink ' "$out" | cut -c1-200
echo "saved: $out"
# The pods are left in place so that you can read their logs again. Remove everything with:
#   kubectl delete pod nixl-target nixl-initiator; kubectl delete configmap nixl-kv-bench; kubectl delete computedomain nixl-kv-bench
