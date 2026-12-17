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
#   - NVME_HOST_PATH (default /mnt/k8s-disks/0, as in 2.stage-model.sh): on
#     every such node that NODE_NAMES allows
#     (every one when it is unset), the path is a mount point, which a short
#     pod per node reads from its own mount table. A path that is missing, or
#     a directory on the root volume, would hold the weight stager's pod on
#     that node in ContainerCreating or fail it after it started.
#
# Example:
#   ./0.preflight.sh p6-b200.48xlarge 8 8 envsubst aws docker

# The image the EFA counter readers of ./4.measure.sh use, for its shell.
CHECK_IMAGE=python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
CHECK_WAIT_S=180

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
if ! err="$(kubectl -n "${namespace}" get serviceaccount default 2>&1 >/dev/null)"; then
    fail "namespace: cannot read the default ServiceAccount of ${namespace}: ${err} (README, Steps: create the namespace)"
fi
if [[ "$(kubectl auth can-i create deployments -n "${namespace}" 2>/dev/null)" == yes ]]; then
    pass "permission: create deployments in ${namespace}"
else
    fail "permission: cannot create deployments in ${namespace}"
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
candidates=()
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
        [[ -z "${NODE_NAMES:-}" || ",${NODE_NAMES}," == *",${name},"* ]] && candidates+=("${name}")
    else
        for reason in "${short[@]}"; do warn "node ${name}: ${reason}"; done
    fi
done <<<"${nodes}"
if (( listed && matched == 0 )); then
    fail "node: no node of type ${INSTANCE_TYPE} (start one first; a DaemonSet does not make Karpenter launch a node)"
elif (( listed && qualified == 0 )); then
    fail "node: none of the ${matched} nodes of type ${INSTANCE_TYPE} is Ready with ${GPUS} nvidia.com/gpu and ${EFA} vpc.amazonaws.com/efa (see the WARN lines)"
fi

# NVME_HOST_PATH on each node: one pod per node, pinned with nodeName, mounts
# the path read-only (hostPath type Directory, so a missing path never
# mounts) and prints the line of its own mount table for it. Field 4 of that
# line is the directory of the source filesystem the path is; "/" means the
# path is the root of a filesystem mounted there.
NVME_HOST_PATH="${NVME_HOST_PATH:-/mnt/k8s-disks/0}"
if (( listed && qualified > 0 )); then
    default_tolerations='[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'
    tolerations="${TOLERATIONS:-$default_tolerations}"
    if [[ ! "${NVME_HOST_PATH}" =~ ^/[A-Za-z0-9._/-]*$ ]]; then
        fail "NVME_HOST_PATH: ${NVME_HOST_PATH} is not an absolute path of [A-Za-z0-9._/-]"
    elif [[ "${tolerations}" != \[*\] ]]; then
        fail "TOLERATIONS: must be a YAML flow list, [...]"
    elif (( ${#candidates[@]} == 0 )); then
        fail "nvme: no node of NODE_NAMES is among the nodes that passed above"
    else
        trap 'kubectl -n "${namespace}" delete pod -l app=ergo-preflight --ignore-not-found --wait=false >/dev/null 2>&1' EXIT
        # A pod left by an earlier run would answer with that run's mount table.
        if ! err="$(kubectl -n "${namespace}" delete pod -l app=ergo-preflight --ignore-not-found --wait=true 2>&1 >/dev/null)"; then
            fail "nvme: could not delete the check pods of an earlier run: ${err}"
            candidates=()
        fi
        i=0
        for node in "${candidates[@]}"; do
            if ! err="$(kubectl -n "${namespace}" create -f - 2>&1 >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: ergo-preflight-nvme-${i}
  labels: {app: ergo-preflight}
spec:
  nodeName: ${node}
  restartPolicy: Never
  automountServiceAccountToken: false
  tolerations: ${tolerations}
  securityContext: {runAsNonRoot: true, runAsUser: 65534, seccompProfile: {type: RuntimeDefault}}
  containers:
    - name: check
      image: ${CHECK_IMAGE}
      command: [awk, '\$5 == "/nvme" { for (f = 7; \$f != "-"; f++); print \$4, \$(f + 1), \$(f + 2) }', /proc/self/mountinfo]
      resources: {requests: {cpu: 10m, memory: 16Mi}, limits: {memory: 64Mi}}
      securityContext: {allowPrivilegeEscalation: false, readOnlyRootFilesystem: true, capabilities: {drop: [ALL]}}
      volumeMounts: [{name: nvme, mountPath: /nvme, readOnly: true}]
  volumes:
    - name: nvme
      hostPath: {path: ${NVME_HOST_PATH}, type: Directory}
EOF
)"; then
                fail "nvme ${node}: could not create the check pod: ${err}"
            fi
            i=$((i + 1))
        done
        deadline=$(( $(date +%s) + CHECK_WAIT_S ))
        i=0
        for node in "${candidates[@]}"; do
            pod="ergo-preflight-nvme-${i}"
            i=$((i + 1))
            phase=""
            while :; do
                phase="$(kubectl -n "${namespace}" get pod "${pod}" -o jsonpath='{.status.phase}' 2>/dev/null)" || break
                [[ "${phase}" == Succeeded || "${phase}" == Failed ]] && break
                (( $(date +%s) < deadline )) || break
                sleep 3
            done
            if [[ "${phase}" != Succeeded ]]; then
                why="$(kubectl -n "${namespace}" get events --field-selector "involvedObject.name=${pod}" --sort-by=.lastTimestamp -o jsonpath='{range .items[*]}{.reason}: {.message}{"\n"}{end}' 2>/dev/null | grep -v '^Scheduled:' | tail -n 1)"
                fail "nvme ${node}: ${NVME_HOST_PATH} could not be read (pod ${phase:-missing} after ${CHECK_WAIT_S} s${why:+; ${why}})"
                continue
            fi
            if ! line="$(kubectl -n "${namespace}" logs "${pod}" 2>&1)" || [[ -z "${line}" ]]; then
                fail "nvme ${node}: could not read the check pod's result: ${line:-empty log}"
                continue
            fi
            read -r root fstype source <<<"${line}"
            if [[ "${root}" == / ]]; then
                pass "nvme ${node}: ${NVME_HOST_PATH} is a mount point (${fstype} on ${source})"
            else
                fail "nvme ${node}: ${NVME_HOST_PATH} is not a mount point but the directory ${root:-?} of ${source:-?} (${fstype:-?}); mount the instance-store NVMe there (README, Prerequisites)"
            fi
        done
    fi
fi

if (( failed )); then
    echo "PREFLIGHT FAILED"
    exit 1
fi
echo "PREFLIGHT PASSED"
