#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Render model/stage-model-hf-daemonset.yaml for one Hugging Face repository at
# one revision and one node type, and apply it, downloading the model to
# <NVME_HOST_PATH>/models/<MODEL_NAME> on every matching node.
#
# Usage:
#   ./2.stage-model.sh <MODEL_NAME> <INSTANCE_TYPE>
#
# Environment:
#   NAMESPACE        namespace of the DaemonSet and its ServiceAccount (default
#                    the kubeconfig's current-context namespace, else default)
#   NVME_HOST_PATH   node path of the local NVMe (default /mnt/k8s-disks/0;
#                    /opt/dlami/nvme on HyperPod)
#   MODEL_REPO       Hugging Face repository (default Amazon-FMR/Ergo)
#   MODEL_REVISION   the repository's commit, 40 hex characters (default the
#                    revision this example was run with)
#   TOLERATIONS      YAML flow list of tolerations (default the nvidia.com/gpu
#                    NoSchedule taint), for GPU nodes with more taints
#   NODE_NAMES       comma-separated node names to stage on (default every node
#                    of INSTANCE_TYPE), for clusters shared with other workloads
#
# Example:
#   ./2.stage-model.sh Ergo p6-b200.48xlarge

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <MODEL_NAME> <INSTANCE_TYPE>" >&2
    exit 1
fi

NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}
k() { kubectl -n "$NAMESPACE" "$@"; }
export MODEL_NAME="$1"
export INSTANCE_TYPE="$2"
export NVME_HOST_PATH="${NVME_HOST_PATH:-/mnt/k8s-disks/0}"
export MODEL_REPO="${MODEL_REPO:-Amazon-FMR/Ergo}"
export MODEL_REVISION="${MODEL_REVISION:-6c3135eb42c8ef2ae46eb693e1a503f57432ff26}"
# A branch or tag can move, so the marker would no longer say what is on disk.
[[ "$MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]] || { echo "MODEL_REVISION must be a commit of the repository, 40 hex characters" >&2; exit 1; }
# These values land in YAML unquoted.
for v in MODEL_NAME INSTANCE_TYPE NVME_HOST_PATH MODEL_REPO; do
    [[ "${!v}" =~ ^[A-Za-z0-9._/-]+$ ]] || { echo "$v has characters outside [A-Za-z0-9._/-]" >&2; exit 1; }
done
default_tolerations='[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'
export TOLERATIONS="${TOLERATIONS:-$default_tolerations}"
[[ "$TOLERATIONS" == \[*\] ]] || { echo "TOLERATIONS must be a YAML flow list, [...]" >&2; exit 1; }
if [[ -n "${NODE_NAMES:-}" ]]; then
    [[ "$NODE_NAMES" =~ ^[a-z0-9.-]+(,[a-z0-9.-]+)*$ ]] || { echo "NODE_NAMES must be comma-separated node names" >&2; exit 1; }
    export NODE_NAME_EXPR="- {key: kubernetes.io/hostname, operator: In, values: [\"${NODE_NAMES//,/\", \"}\"]}"
else
    export NODE_NAME_EXPR=""
fi
# DaemonSet names are DNS labels: lowercase, dots and underscores to dashes.
MODEL_STAGER_SUFFIX="$(echo "${MODEL_NAME}" | tr '[:upper:]._' '[:lower:]--' | cut -c1-40)"
export MODEL_STAGER_SUFFIX

if [[ "${INSTANCE_TYPE}" == ml.* ]]; then
    export INSTANCE_TYPE_ALT="${INSTANCE_TYPE#ml.}"
else
    export INSTANCE_TYPE_ALT="ml.${INSTANCE_TYPE}"
fi

echo "==> Staging ${MODEL_REPO}@${MODEL_REVISION}"
echo "    nodes:  ${INSTANCE_TYPE} / ${INSTANCE_TYPE_ALT}"
echo "    target: ${NVME_HOST_PATH}/models/${MODEL_NAME}"

k create configmap "model-stager-${MODEL_STAGER_SUFFIX}" --from-file=requirements.txt="${SCRIPT_DIR}/model/requirements.txt" \
    --dry-run=client -o yaml | kubectl label --local -f - app=model-stager -o yaml | k apply -f -

# The single quotes are the point: envsubst gets the variable names, not their values.
# shellcheck disable=SC2016
envsubst '${MODEL_REPO} ${MODEL_REVISION} ${MODEL_NAME} ${MODEL_STAGER_SUFFIX} ${INSTANCE_TYPE} ${INSTANCE_TYPE_ALT} ${NVME_HOST_PATH} ${TOLERATIONS} ${NODE_NAME_EXPR}' \
    < "${SCRIPT_DIR}/model/stage-model-hf-daemonset.yaml" \
    | k apply -f -

# rollout status reports success for a DaemonSet that matches no node, so a
# wrong INSTANCE_TYPE, NODE_NAMES or TOLERATIONS would look like a finished copy.
for _ in $(seq 1 12); do
    nodes=$(k get daemonset "model-stager-${MODEL_STAGER_SUFFIX}" -o jsonpath='{.status.desiredNumberScheduled}')
    [ "${nodes:-0}" -ge 1 ] && break
    sleep 5
done
[ "${nodes:-0}" -ge 1 ] || { echo "No node matched the stager: check INSTANCE_TYPE, NODE_NAMES and TOLERATIONS" >&2; exit 1; }
echo "    staging on ${nodes} node(s)"

echo
echo "==> Applied. Wait for the download on every node (a pod is Ready once its files are verified):"
echo "    kubectl -n ${NAMESPACE} rollout status daemonset/model-stager-${MODEL_STAGER_SUFFIX} --timeout=90m"
echo "    Progress: kubectl -n ${NAMESPACE} logs -f -l app=model-stager,model=${MODEL_STAGER_SUFFIX}"
echo "    Remove the stager once done: kubectl -n ${NAMESPACE} delete daemonset,configmap model-stager-${MODEL_STAGER_SUFFIX}"
