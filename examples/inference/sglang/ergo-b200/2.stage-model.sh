#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Render model/stage-model-s3-daemonset.yaml for one S3 model prefix and node type
# and apply it, copying the model to <NVME_HOST_PATH>/models/<MODEL_NAME> on
# every matching node.
#
# Usage:
#   ./2.stage-model.sh <MODEL_S3_URI> <MODEL_NAME> <INSTANCE_TYPE>
#
# Environment:
#   NAMESPACE        namespace of the DaemonSet and its ServiceAccount (default
#                    the kubeconfig's current-context namespace, else default)
#   NVME_HOST_PATH   node path of the local NVMe (default /mnt/k8s-disks/0;
#                    /opt/dlami/nvme on HyperPod)
#   MODEL_S3_REGION  Region of the bucket (default: AWS_REGION, or the AWS CLI's
#                    configured Region)
#   STAGER_SERVICE_ACCOUNT
#                    ServiceAccount the pods read S3 as (default model-stager);
#                    it needs an EKS Pod Identity association with read access
#   TOLERATIONS      YAML flow list of tolerations (default the nvidia.com/gpu
#                    NoSchedule taint), for GPU nodes with more taints
#   NODE_NAMES       comma-separated node names to stage on (default every node
#                    of INSTANCE_TYPE), for clusters shared with other workloads
#
# Example:
#   ./2.stage-model.sh "s3://${WEIGHTS_BUCKET}/Amazon-FMR/Ergo" Ergo p6-b200.48xlarge

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <MODEL_S3_URI> <MODEL_NAME> <INSTANCE_TYPE>" >&2
    exit 1
fi

NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}
k() { kubectl -n "$NAMESPACE" "$@"; }
export MODEL_S3_URI="${1%/}"
export MODEL_NAME="$2"
export INSTANCE_TYPE="$3"
export NVME_HOST_PATH="${NVME_HOST_PATH:-/mnt/k8s-disks/0}"
# These values land in the stager's root shell script and in YAML unquoted.
[[ "$MODEL_S3_URI" =~ ^s3://[A-Za-z0-9._/-]+$ ]] || { echo "MODEL_S3_URI must look like s3://bucket/prefix" >&2; exit 1; }
for v in MODEL_NAME INSTANCE_TYPE NVME_HOST_PATH; do
    [[ "${!v}" =~ ^[A-Za-z0-9._/-]+$ ]] || { echo "$v has characters outside [A-Za-z0-9._/-]" >&2; exit 1; }
done
export MODEL_S3_REGION="${MODEL_S3_REGION:-${AWS_REGION:-$(aws configure get region)}}"
export STAGER_SERVICE_ACCOUNT="${STAGER_SERVICE_ACCOUNT:-model-stager}"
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

echo "==> Staging ${MODEL_S3_URI}"
echo "    nodes:  ${INSTANCE_TYPE} / ${INSTANCE_TYPE_ALT}"
echo "    target: ${NVME_HOST_PATH}/models/${MODEL_NAME}"

# An existing ServiceAccount (for example one a platform already manages with
# its Pod Identity association) is used as is, never re-applied.
k get serviceaccount "${STAGER_SERVICE_ACCOUNT}" >/dev/null 2>&1 \
    || k create serviceaccount "${STAGER_SERVICE_ACCOUNT}"

# The single quotes are the point: envsubst gets the variable names, not their values.
# shellcheck disable=SC2016
envsubst '${MODEL_S3_URI} ${MODEL_NAME} ${MODEL_STAGER_SUFFIX} ${INSTANCE_TYPE} ${INSTANCE_TYPE_ALT} ${NVME_HOST_PATH} ${MODEL_S3_REGION} ${STAGER_SERVICE_ACCOUNT} ${TOLERATIONS} ${NODE_NAME_EXPR}' \
    < "${SCRIPT_DIR}/model/stage-model-s3-daemonset.yaml" \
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
echo "==> Applied. Wait for the copy on every node (a pod is Ready once its copy is verified):"
echo "    kubectl -n ${NAMESPACE} rollout status daemonset/model-stager-${MODEL_STAGER_SUFFIX} --timeout=90m"
echo "    Progress: kubectl -n ${NAMESPACE} logs -f -l app=model-stager,model=${MODEL_STAGER_SUFFIX}"
echo "    Remove the stager once done: kubectl -n ${NAMESPACE} delete daemonset model-stager-${MODEL_STAGER_SUFFIX}"
