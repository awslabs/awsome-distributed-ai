#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Render or apply one Ergo serving layout on one or more p6-b200 nodes: the
# SGLang engines of engine.yaml (once per role) and the sgl-router of
# router.yaml. With TRACE=on it adds Grafana Tempo (tempo.yaml) and
# has every engine export its OpenTelemetry spans there.
#
# Usage:
#   ./3.deploy.sh render   print the manifests of the layout in the environment
#   ./3.deploy.sh apply    apply them, replacing engines of another role or TP_SIZE
#
# ./4.measure.sh sends load through the router; ./5.cleanup.sh removes
# everything. Settings are read from the environment; the README's Settings
# table lists them with their defaults. Every kubectl call goes through k()
# below, which adds -n "$NAMESPACE"; this script never changes the
# kubeconfig's context.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 render|apply" >&2
    exit 2
}
die() { echo "3.deploy.sh: $*" >&2; exit 1; }

action=${1:-}
case "$action" in render|apply) ;; *) usage ;; esac

# NAMESPACE defaults to the kubeconfig's current context namespace, else
# "default"; every kubectl call below goes through k(), never bare kubectl.
NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}
k() { kubectl -n "$NAMESPACE" "$@"; }
where() {
    echo "3.deploy.sh: $1 in context $(kubectl config current-context), namespace $NAMESPACE" >&2
}

for v in ENGINE_IMAGE ROUTER_IMAGE NVME_HOST_PATH INSTANCE_TYPE MODEL_NAME SERVED_MODEL_NAME LAYOUT TP_SIZE KV_CACHE_DTYPE; do
    [ -n "${!v:-}" ] || die "$v is not set"
done

is_count() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
# Values that land in YAML or on the command line unquoted.
is_word() { [[ "$1" =~ ^[A-Za-z0-9._:/@-]+$ ]]; }
# Pass-through tunables (the engine template's entrypoint script owns their
# meaning, defaults and validation): this is only the YAML-safety check,
# empty allowed.
is_word_or_empty() { [ -z "$1" ] || is_word "$1"; }

case "$TP_SIZE" in 4|8) ;; *) die "TP_SIZE must be 4 or 8";; esac
# Off by default: tracing every call costs the engines inter-token latency
# under load, so a measurement runs without it.
TRACE=${TRACE:-off}
case "$TRACE" in
    on) TRACE_ENDPOINT=ergo-b200-tempo:4317 ;;
    off) TRACE_ENDPOINT= ;;
    *) die "TRACE must be on or off" ;;
esac
CPU_PER_ENGINE=${CPU_PER_ENGINE:-32}
SCHEDULE_TIMEOUT=${SCHEDULE_TIMEOUT:-120}
is_count "$SCHEDULE_TIMEOUT" || die "SCHEDULE_TIMEOUT must be a positive integer"
MEMORY_PER_ENGINE=${MEMORY_PER_ENGINE:-256Gi}
TOLERATIONS=${TOLERATIONS:-'[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'}
is_count "$CPU_PER_ENGINE" || die "CPU_PER_ENGINE must be a positive integer"
[[ "$MEMORY_PER_ENGINE" =~ ^[1-9][0-9]*(Gi|Mi)$ ]] || die "MEMORY_PER_ENGINE must look like 256Gi"
for v in ENGINE_IMAGE ROUTER_IMAGE; do
    [[ "${!v}" != *@* || "${!v}" =~ @sha256:[0-9a-f]{64}$ ]] || die "$v has a malformed digest"
done
for v in ENGINE_IMAGE ROUTER_IMAGE NVME_HOST_PATH INSTANCE_TYPE MODEL_NAME SERVED_MODEL_NAME; do
    is_word "${!v}" || die "$v has characters outside [A-Za-z0-9._:/@-]"
done
[[ "$TOLERATIONS" == \[*\] ]] || die "TOLERATIONS must be a YAML flow list, [...]"
# The router also leaves a node that stops responding after 30 s, not 300 s.
ROUTER_EVICT='{key: node.kubernetes.io/unreachable, operator: Exists, effect: NoExecute, tolerationSeconds: 30}, {key: node.kubernetes.io/not-ready, operator: Exists, effect: NoExecute, tolerationSeconds: 30}'
if [[ "$TOLERATIONS" =~ ^\[[[:space:]]*\]$ ]]; then
    ROUTER_TOLERATIONS="[$ROUTER_EVICT]"
else
    ROUTER_TOLERATIONS="${TOLERATIONS%]}, $ROUTER_EVICT]"
fi

if [ -n "${NODE_NAMES:-}" ]; then
    [[ "$NODE_NAMES" =~ ^[a-z0-9.-]+(,[a-z0-9.-]+)*$ ]] || die "NODE_NAMES must be comma-separated node names"
    NODE_NAME_EXPR="- {key: kubernetes.io/hostname, operator: In, values: [\"${NODE_NAMES//,/\", \"}\"]}"
else
    NODE_NAME_EXPR=""
fi

# role:replicas pairs of the layout.
case "$LAYOUT" in
    agg)
        is_count "${AGG_REPLICAS:-}" || die "AGG_REPLICAS must be a positive integer"
        roles="agg:$AGG_REPLICAS"
        # The policy picks the worker holding the longest cached prefix.
        router_args="--selector app=ergo-b200 component=agg --policy cache_aware"
        ;;
    pd)
        is_count "${PREFILL_REPLICAS:-}" && is_count "${DECODE_REPLICAS:-}" \
            || die "PREFILL_REPLICAS and DECODE_REPLICAS must be positive integers"
        roles="prefill:$PREFILL_REPLICAS decode:$DECODE_REPLICAS"
        # Prefill: the worker holding the longest cached prefix. Decode: the
        # less loaded of two samples.
        router_args="--prefill-selector app=ergo-b200 component=prefill --decode-selector app=ergo-b200 component=decode --policy cache_aware --decode-policy power_of_two"
        ;;
    *) die "LAYOUT must be agg or pd" ;;
esac
engine_file=engine.yaml
router_file=router.yaml

# The manifests' placeholders are ${TPL_<name>}; only those are substituted.
# These are the values 3.deploy.sh itself owns and has checked above.
NAMES="ENGINE_IMAGE ROUTER_IMAGE NVME_HOST_PATH INSTANCE_TYPE MODEL_NAME SERVED_MODEL_NAME
TP_SIZE CPU_PER_ENGINE MEMORY_PER_ENGINE TOLERATIONS ROUTER_TOLERATIONS NODE_NAME_EXPR TRACE_ENDPOINT"
PER_ROLE="ROLE REPLICAS"
# Written by render() below as one list item per argument, not by envsubst.
OWN_LINES="ROUTER_LAYOUT_ARGS"
VARS=""
for n in $PER_ROLE; do VARS="$VARS \${TPL_$n}"; done
for n in $NAMES; do
    export "TPL_$n=${!n}"
    VARS="$VARS \${TPL_$n}"
done
# Every other placeholder in the two templates is an engine or router setting
# (MOE_A2A_BACKEND, for example). Its meaning, default and validation belong
# to the template that uses it; 3.deploy.sh passes the environment variable of
# the same name through, unset as empty, and only checks that the value
# cannot break the YAML.
for n in $(cat "$SCRIPT_DIR/$engine_file" "$SCRIPT_DIR/$router_file" | grep -o '\${TPL_[A-Z0-9_]*}' | sed 's/^\${TPL_//; s/}$//' | sort -u); do
    [[ " $PER_ROLE $OWN_LINES ${NAMES//$'\n'/ } " == *" $n "* ]] && continue
    is_word_or_empty "${!n:-}" || die "$n has characters outside [A-Za-z0-9._:/@-]"
    export "TPL_$n=${!n:-}"
    VARS="$VARS \${TPL_$n}"
done

# envsubst over one template. VARS names every placeholder of the two
# templates but ROUTER_LAYOUT_ARGS, which render() writes.
subst() { envsubst "$VARS" < "$SCRIPT_DIR/$1"; }

render() {
    local pair role
    for pair in $roles; do
        role=${pair%%:*}
        TPL_ROLE=$role TPL_REPLICAS=${pair#*:} subst "$engine_file"
    done
    subst "$router_file" | awk -v args="$router_args" '
        /^ *\$\{TPL_ROUTER_LAYOUT_ARGS\}$/ {
            indent = substr($0, 1, index($0, "$") - 1)
            n = split(args, a, " ")
            for (i = 1; i <= n; i++) print indent "- " a[i]
            next
        }
        { print }'
    [ "$TRACE" = off ] || subst tempo.yaml
}

# Engines (of TP_SIZE GPUs each) the layout asks for.
engines_needed() {
    local pair n=0
    for pair in $roles; do n=$((n + ${pair#*:})); done
    echo "$n"
}
# A necessary-conditions-only check, not a live availability promise: it asks
# whether this layout could fit even if every node of INSTANCE_TYPE (matched
# by NODE_NAMES if set) were completely empty, not whether GPUs are free
# right now, since apply's own deletes below may free the ones this layout
# needs. For each such node that is not cordoned and is Ready,
# floor(allocatable nvidia.com/gpu / TP_SIZE) engines fit, summed over nodes
# (an engine cannot span nodes, so free GPUs are not summed across nodes
# first). If RBAC denies listing nodes, this check is skipped, not failed;
# the real gate is the scheduling wait after apply.
node_capacity_ok() {
    local need=$1 nodes have rc=0
    nodes=$(k get nodes -l "node.kubernetes.io/instance-type in (${INSTANCE_TYPE}, ml.${INSTANCE_TYPE})" \
        -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.labels.kubernetes\.io/hostname}{"\t"}{.status.allocatable.nvidia\.com/gpu}{"\t"}{.spec.unschedulable}{"\t"}{range .status.conditions[?(@.type=="Ready")]}{.status}{end}{"\n"}{end}' 2>/dev/null) || rc=$?
    if [ "$rc" -ne 0 ]; then
        if [ "$(kubectl auth can-i list nodes 2>/dev/null)" = no ]; then
            echo "3.deploy.sh: cannot list nodes (RBAC); skipping the node-capacity check" >&2
            return 0
        fi
        die "kubectl get nodes failed (exit $rc); nothing was changed"
    fi
    have=$(awk -F '\t' -v names=",${NODE_NAMES:-}," -v tp="$TP_SIZE" '
        {
            hostname = ($2 == "" ? $1 : $2); cap = $3 + 0; cordoned = $4; ready = $5
            if (names != ",," && index(names, "," hostname ",") == 0) next
            if (cordoned == "true") next
            if (ready != "True") next
            s += int(cap / tp)
        }
        END { print s + 0 }' <<<"$nodes")
    [ "$have" -ge "$need" ]
}

# The real gate, up to SCHEDULE_TIMEOUT after apply: every engine and router
# pod reaches PodScheduled=True, and every Deployment has placed at least one
# pod from its new template. node_capacity_ok above is only a sanity floor,
# not this promise. A Deployment of two or more replicas whose template
# changed creates its next new pod only once the previous one is Ready
# (maxSurge 0), minutes later; each of those takes the GPUs an old pod of the
# same size just released, so the gate does not wait for them and leaves
# them to `kubectl rollout status`, bounded by progressDeadlineSeconds. Also fails early if a new pod's container has
# already terminated (an invalid engine tunable shows up as its termination
# message, via FallbackToLogsOnError). On failure, prints the pod and its
# PodScheduled message or termination message verbatim, and how to recover
# from the manifests saved at $1.
wait_for_schedule() {
    local backup=$1 want=$2 deadline unscheduled terminated placed
    # A pod of a Deployment that is being replaced still holds its GPUs
    # while it shuts down; the clock starts once none is left.
    local gone_by=$(($(date +%s) + 600))
    while [ -n "$(k get pods -l 'app in (ergo-b200, ergo-b200-router)' -o jsonpath='{.items[?(@.metadata.deletionTimestamp)].metadata.name}')" ] \
        && [ "$(date +%s)" -lt "$gone_by" ]; do
        sleep 5
    done
    deadline=$(($(date +%s) + SCHEDULE_TIMEOUT))
    while :; do
        # A container that exited, or keeps exiting, with its termination
        # message (the log tail, FallbackToLogsOnError); a restart that has
        # since recovered does not count.
        terminated=$(k get pods -l 'app in (ergo-b200, ergo-b200-router)' -o go-template='{{range .items}}{{$p := .metadata.name}}{{range .status.containerStatuses}}{{$m := ""}}{{if .state.terminated}}{{$m = .state.terminated.message}}{{else if .state.waiting}}{{if eq .state.waiting.reason "CrashLoopBackOff"}}{{if .lastState.terminated}}{{$m = .lastState.terminated.message}}{{end}}{{end}}{{end}}{{if $m}}{{$p}} exited:{{"\n"}}{{$m}}{{"\n"}}{{end}}{{end}}{{end}}')
        [ -z "$terminated" ] || break
        unscheduled=$(k get pods -l 'app in (ergo-b200, ergo-b200-router)' \
            -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{range .status.conditions[?(@.type=="PodScheduled")]}{.status}{"\t"}{.message}{end}{"\n"}{end}' |
            awk -F '\t' '$2 != "True"')
        # A Deployment whose pod template changed in place keeps its old pods
        # until its controller replaces them, and counting those would pass
        # the gate before a new pod exists: every Deployment of the layout
        # must report that it has seen its latest spec and created a replica
        # from that template. `rolling` names those that have more to create.
        deployments=$(k get deployment -l 'app in (ergo-b200, ergo-b200-router)' \
            -o jsonpath='{range .items[*]}{.metadata.name}{"|"}{.metadata.generation}{"|"}{.status.observedGeneration}{"|"}{.spec.replicas}{"|"}{.status.updatedReplicas}{"\n"}{end}')
        # `|`, not whitespace: a status field the controller has not written
        # yet is empty, and whitespace splitting would shift the next one in.
        stale=$(awk -F '|' '$3 + 0 < $2 || ($4 > 0 && $5 + 0 < 1) {print $1}' <<<"$deployments")
        rolling=$(awk -F '|' '$5 + 0 < $4 {print $1}' <<<"$deployments")
        # Pods that exist, are not shutting down, and are placed: the gate
        # also waits for the Deployment controllers to create them.
        placed=$(k get pods -l 'app in (ergo-b200, ergo-b200-router)' \
            -o jsonpath='{range .items[*]}{.metadata.deletionTimestamp}{"\t"}{range .status.conditions[?(@.type=="PodScheduled")]}{.status}{end}{"\n"}{end}' |
            awk -F '\t' '$1 == "" && $2 == "True" {n++} END {print n + 0}')
        if [ -z "$stale" ] && [ -z "$unscheduled" ] && [ "$placed" -ge "$want" ]; then
            [ -z "$rolling" ] || echo "3.deploy.sh: placed; still replacing one pod at a time: $(echo $rolling); wait with kubectl rollout status" >&2
            return 0
        fi
        [ "$(date +%s)" -lt "$deadline" ] || break
        sleep 5
    done
    if [ -n "$terminated" ]; then
        echo "3.deploy.sh: a new pod's container exited:" >&2
        echo "$terminated" >&2
    else
        echo "3.deploy.sh: not every new pod was placed within ${SCHEDULE_TIMEOUT}s ($placed of $want placed):" >&2
        [ -z "$unscheduled" ] || echo "$unscheduled" >&2
        [ -z "$stale" ] || echo "3.deploy.sh: Deployments with no pod from their new template yet: $(echo $stale)" >&2
    fi
    if [ -n "$backup" ]; then
        echo "3.deploy.sh: the previous layout's manifests were saved to $backup" >&2
        echo "3.deploy.sh: to go back: kubectl -n \"$NAMESPACE\" delete deployment,service -l app=ergo-b200 && kubectl -n \"$NAMESPACE\" apply -f \"$backup\"; or ./5.cleanup.sh to give up" >&2
    else
        echo "3.deploy.sh: nothing was deployed before this apply; ./5.cleanup.sh to clean up" >&2
    fi
    exit 1
}
case "$action" in
    render) render ;;
    apply)
        need=$(engines_needed)
        node_capacity_ok "$need" \
            || die "not enough GPUs: needs $need engines of $TP_SIZE GPUs, even on nodes it may use that are completely empty; nothing was changed"
        out=$(mktemp)
        trap 'rm -f "$out"' EXIT
        render > "$out"
        where applying
        # Saved so a failed scheduling gate below can be undone with one
        # kubectl apply; named after the namespace, readable by this user only.
        tmp=${TMPDIR:-/tmp}
        backup=$(mktemp "${tmp%/}/ergo-b200-backup-${NAMESPACE}.XXXXXX")
        # Each object's last-applied configuration, not its live state, so the
        # file can be applied again after the objects are gone.
        (k get deployment,service -l 'app in (ergo-b200, ergo-b200-router)' \
             -o jsonpath='{range .items[*]}{.metadata.annotations.kubectl\.kubernetes\.io/last-applied-configuration}{"\n"}{end}' |
             awk 'NF {items = items sep $0; sep = ","} END {printf "{\"apiVersion\": \"v1\", \"kind\": \"List\", \"items\": [%s]}\n", items}' > "$backup")
        # An empty namespace has no previous layout to go back to.
        if grep -q '"items": \[\]' "$backup"; then rm -f "$backup"; backup=; fi
        # A user who may not bind roles, such as a namespace admin, can create
        # a RoleBinding only to a Role that is already stored, and a server
        # dry run stores nothing. The router's Role is created first; it
        # grants nothing until its RoleBinding exists.
        awk '/^---$/ {if (doc ~ /\nkind: Role\n/) printf "%s", doc; doc = ""} {doc = doc $0 "\n"} END {if (doc ~ /\nkind: Role\n/) printf "%s", doc}' "$out" |
            k apply -f - > /dev/null
        # Nothing is removed until the API server has accepted the new manifests.
        k apply --dry-run=server -f "$out" > /dev/null
        # Engines of a role this layout does not use, or of another TP_SIZE,
        # would keep holding GPUs: a rolling update with maxSurge 0 cannot
        # replace them while the new pods wait for those GPUs.
        keep=$(for pair in $roles; do printf '%s,' "${pair%%:*}"; done)
        k delete deployment,service -l "app=ergo-b200,component notin (${keep%,})" --ignore-not-found
        k delete deployment -l "app=ergo-b200,tp-size!=${TP_SIZE}" --ignore-not-found
        k apply -f "$out"
        wait_for_schedule "$backup" $((need + 1))
        [ -z "$backup" ] || rm -f "$backup"
        # Only once the new engines are placed: until then the rollback above may bring back
        # engines that export to Tempo.
        if [ "$TRACE" = on ]; then
            k rollout status deployment/ergo-b200-tempo --timeout=5m
        elif [ -n "$(k get deployment,service -l app=ergo-b200-tempo -o name)" ]; then
            k delete deployment,service,configmap,networkpolicy -l app=ergo-b200-tempo --ignore-not-found
        fi
        ;;
esac
