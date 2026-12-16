#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Check, before deploying, that the cluster and this machine have what a
# this example needs, and exit non-zero naming every missing piece.
#
# Usage:
#   ./0.preflight.sh <INSTANCE_TYPE> <GPUS> <EFA_DEVICES> [TOOL...]
#
#   INSTANCE_TYPE  node type the example runs on (the ml.-prefixed HyperPod
#                  spelling is accepted too)
#   GPUS           nvidia.com/gpu the node must have allocatable
#   EFA_DEVICES    vpc.amazonaws.com/efa the node must have allocatable
#                  (0 when the example does not use EFA)
#   TOOL           commands that must be on this machine's PATH
#
# What it checks, against the current kubectl context and NAMESPACE (default
# the context's namespace, else default):
#   - the API server answers, the namespace exists (its default
#     ServiceAccount can be read) and you may create Deployments in it
#   - you may list nodes, which is cluster-scoped; when RBAC denies it the
#     check says so instead of reporting a missing node type
#   - at least one node of INSTANCE_TYPE is Ready and advertises GPUS GPUs
#     and EFA_DEVICES EFA devices, which needs the NVIDIA device plugin, the
#     EFA device plugin, and EFA interfaces attached when the instance was
#     launched (with Karpenter or an auto-scaling group at zero, start the
#     node first). Other nodes of the type that fall short are listed as
#     WARN lines and do not fail the check.
#
# Example:
#   ./0.preflight.sh p6-b200.48xlarge 8 8 envsubst aws docker

set -uo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <INSTANCE_TYPE> <GPUS> <EFA_DEVICES> [TOOL...]" >&2
    exit 2
fi
INSTANCE_TYPE="$1"
GPUS="$2"
EFA="$3"
shift 3
failed=0

pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; failed=1; }
warn() { echo "WARN $*"; }

for tool in kubectl "$@"; do
    if command -v "$tool" >/dev/null 2>&1; then pass "tool ${tool}"; else fail "tool ${tool}: not on PATH"; fi
done

if ! kubectl version --request-timeout=20s >/dev/null 2>&1; then
    fail "API server: kubectl cannot reach the current context ($(kubectl config current-context 2>/dev/null || echo none))"
    exit 1
fi
namespace="${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}"
namespace="${namespace:-default}"
pass "API server: context $(kubectl config current-context), namespace ${namespace}"
if [[ "$(kubectl auth can-i create deployments -n "${namespace}" 2>/dev/null)" == yes ]]; then
    pass "permission: create deployments in ${namespace}"
else
    fail "permission: cannot create deployments in ${namespace}"
fi
if ! kubectl -n "${namespace}" get serviceaccount default >/dev/null 2>&1; then
    fail "namespace: ${namespace} does not exist or its default ServiceAccount cannot be read (README, Steps: create the namespace)"
fi

# One call for every node: name, type, allocatable GPUs and EFA devices, Ready.
# Listing nodes is cluster-scoped; RBAC is asked first, so a denial is reported
# as itself and any other failure of the call as a failed call.
listed=1
nodes=""
if [[ "$(kubectl auth can-i list nodes 2>/dev/null)" == no ]]; then
    listed=0
    fail "node: you may not list nodes, which is cluster-scoped (a cluster administrator can grant list on nodes)"
elif ! nodes="$(kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.labels.node\.kubernetes\.io/instance-type}{"\t"}{.status.allocatable.nvidia\.com/gpu}{"\t"}{.status.allocatable.vpc\.amazonaws\.com/efa}{"\t"}{.status.conditions[?(@.type=="Ready")].status}{"\n"}{end}')"; then
    listed=0
    fail "node: kubectl get nodes failed (its error is above)"
fi
matched=0
qualified=0
while IFS=$'\t' read -r name type gpu efa ready; do
    [[ "${type}" == "${INSTANCE_TYPE}" || "${type}" == "ml.${INSTANCE_TYPE}" ]] || continue
    matched=$((matched + 1))
    short=()
    [[ "${ready}" == True ]] || short+=("not Ready")
    (( ${gpu:-0} >= GPUS )) || short+=("${gpu:-0} nvidia.com/gpu, need ${GPUS} (NVIDIA device plugin running on the node?)")
    (( ${efa:-0} >= EFA )) || short+=("${efa:-0} vpc.amazonaws.com/efa, need ${EFA} (EFA device plugin, and EFA interfaces attached at launch?)")
    if (( ${#short[@]} == 0 )); then
        qualified=$((qualified + 1))
        pass "node ${name}: Ready, ${gpu:-0} nvidia.com/gpu (need ${GPUS}), ${efa:-0} vpc.amazonaws.com/efa (need ${EFA})"
    else
        for reason in "${short[@]}"; do warn "node ${name}: ${reason}"; done
    fi
done <<<"${nodes}"
if (( listed && matched == 0 )); then
    fail "node: no node of type ${INSTANCE_TYPE} (start one first; a DaemonSet does not make Karpenter launch a node)"
elif (( listed && qualified == 0 )); then
    fail "node: none of the ${matched} nodes of type ${INSTANCE_TYPE} is Ready with ${GPUS} nvidia.com/gpu and ${EFA} vpc.amazonaws.com/efa (see the WARN lines)"
fi

if (( failed )); then
    echo "PREFLIGHT FAILED"
    exit 1
fi
echo "PREFLIGHT PASSED"
