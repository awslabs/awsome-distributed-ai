#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Send open-loop load through the router of the layout ./3.deploy.sh applied,
# from a Job inside the cluster (measure/harness-job.yaml), and check the run
# end to end (measure/e2e_check.py).
#
# Usage:
#   ./4.measure.sh smoke   one rate for 30 s: is the layout serving, and on a
#                          PD layout, did the KV cache cross EFA
#   ./4.measure.sh full    the rates of MEASURE_RATES, MEASURE_DURATION_S each
#
# Results land in RESULTS_DIR/<run name>/ (default ./results): the harness's
# files, the engine logs, collected/ (summary.csv) and check.jsonl. The last
# line printed is the check's verdict, {"result": "PASS"} or {"result": "FAIL"},
# and the exit status follows it. Scoring and checking run in the harness pod,
# so this script needs only kubectl and envsubst.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="$SCRIPT_DIR/measure"

usage() {
    echo "Usage: $0 smoke|full" >&2
    exit 2
}
die() { echo "4.measure.sh: $*" >&2; exit 1; }

mode=${1:-}
case "$mode" in
    smoke) rates=${MEASURE_RATES:-1}; duration=${MEASURE_DURATION_S:-30} ;;
    full) rates=${MEASURE_RATES:-0.5 1 2 4}; duration=${MEASURE_DURATION_S:-120} ;;
    *) usage ;;
esac

NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}
k() { kubectl -n "$NAMESPACE" "$@"; }
# The same call, made again with growing waits when it fails, for the steps
# after the harness is done: each one only reads or rewrites the same file, so
# repeating it is safe, and a dropped connection to the API server there would
# otherwise lose a run whose measurement already finished.
kr() {
    local try
    for try in 1 2 3 4 5; do
        k "$@" && return 0
        sleep $((try * 15))
    done
    return 1
}

for v in INSTANCE_TYPE NVME_HOST_PATH MODEL_NAME; do
    [ -n "${!v:-}" ] || die "$v is not set"
done
TOLERATIONS=${TOLERATIONS:-'[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'}
[[ "$TOLERATIONS" == \[*\] ]] || die "TOLERATIONS must be a YAML flow list, [...]"
if [ -n "${NODE_NAMES:-}" ]; then
    [[ "$NODE_NAMES" =~ ^[a-z0-9.-]+(,[a-z0-9.-]+)*$ ]] || die "NODE_NAMES must be comma-separated node names"
    NODE_NAME_EXPR="- {key: kubernetes.io/hostname, operator: In, values: [\"${NODE_NAMES//,/\", \"}\"]}"
else
    NODE_NAME_EXPR=""
fi
for r in $rates; do
    [[ "$r" =~ ^[0-9]+(\.[0-9]+)?$ && ! "$r" =~ ^0+(\.0+)?$ ]] || die "MEASURE_RATES must be positive numbers"
done
[[ "$duration" =~ ^[1-9][0-9]*$ ]] || die "MEASURE_DURATION_S must be a positive integer"
MEASURE_TIMEOUT_S=${MEASURE_TIMEOUT_S:-7200}
[[ "$MEASURE_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || die "MEASURE_TIMEOUT_S must be a positive integer"

# The running layout, from the engine Deployments 3.deploy.sh labels: this
# script renders no engine template and reads no LAYOUT setting.
k get service ergo-b200-router > /dev/null || die "no router Service; run ./3.deploy.sh apply first"
k rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=5m > /dev/null \
    || die "the engines or the router are not ready"
components=$(k get deployment -l app=ergo-b200 -o jsonpath='{.items[*].metadata.labels.component}') \
    || die "cannot list the engine Deployments"
if [[ " $components " == *" prefill "* ]]; then layout=pd; arch=disaggregated; else layout=agg; arch=unified; fi
gpus=$(k get pods -l app=ergo-b200 -o jsonpath='{range .items[*]}{range .spec.containers[*]}{.resources.requests.nvidia\.com/gpu}{"\n"}{end}{end}' |
    awk '{s += $1} END {print s + 0}')
[ "$gpus" -gt 0 ] || die "the engine pods request no GPUs"
region=$(k get pods -l app=ergo-b200 -o jsonpath='{.items[0].spec.nodeName}' |
    xargs -I{} kubectl get node {} -o jsonpath='{.metadata.labels.topology\.kubernetes\.io/region}' 2>/dev/null || true)
region=${region:-${AWS_REGION:-unknown}}

run=${RUN_NAME:-ergo-$layout-$(date +%Y%m%d%H%M%S)}
[[ "$run" =~ ^[a-z0-9]([a-z0-9-]{0,50}[a-z0-9])?$ ]] || die "RUN_NAME must be a lowercase DNS label of at most 52 characters"
out="${RESULTS_DIR:-./results}/$run"
mkdir -p "$out"
echo "4.measure.sh: $mode run $run, $layout layout on $gpus GPUs, namespace $NAMESPACE, rates $rates for ${duration}s each" >&2

# The harness code, as a ConfigMap of measure/ without its tests. Created, not
# applied: kubectl apply would store the whole content again in an annotation.
k delete configmap ergo-harness --ignore-not-found > /dev/null
(cd "$M" && k create configmap ergo-harness \
    $(ls *.py requirements.txt shape-*.json | grep -v '^test_' | sed 's/^/--from-file=/') > /dev/null)

export HARNESS_JOB_NAME=$run INSTANCE_TYPE NVME_HOST_PATH TOLERATIONS NODE_NAME_EXPR
export ROUTER_URL=http://ergo-b200-router:30080 TOKENIZER_MODEL=/models/$MODEL_NAME TOKENIZER_REVISION=
export GENERATOR=generate_agentic.py VERIFY_ARGS=
export RAMP_ARGS="--architecture $arch --instance-type $INSTANCE_TYPE --region $region --evidence-scope mechanism-validation --gpus $gpus --rates $rates --duration-s $duration"
if [ "$layout" = pd ]; then
    # verify_transport.py reads the engines' launch plans and the EFA RDMA byte
    # counters of their nodes before and after one request; the counters come
    # from hostNetwork readers, as the engines run on the pod network.
    export VERIFY_SELECTOR=app=ergo-b200 COUNTER_SELECTOR=app=efa-counter-reader
    k apply -f "$M/harness-verify-rbac.yaml" > /dev/null
    # The readers run on the host network; the EXIT trap below removes them
    # whether the measurement passed, failed or stopped early. A Job that
    # failed is kept for inspection: it holds no GPU and ends after HOLD_S.
    trap 'k delete daemonset efa-counter-reader --ignore-not-found > /dev/null 2>&1 || true' EXIT
    envsubst '${INSTANCE_TYPE} ${TOLERATIONS} ${NODE_NAME_EXPR}' < "$M/efa-counter-reader.yaml" | k apply -f - > /dev/null
    k rollout status daemonset/efa-counter-reader --timeout=10m > /dev/null
else
    export VERIFY_SELECTOR= COUNTER_SELECTOR=
fi
JOB_VARS='${HARNESS_JOB_NAME} ${ROUTER_URL} ${INSTANCE_TYPE} ${NVME_HOST_PATH} ${TOKENIZER_MODEL} ${TOKENIZER_REVISION} ${GENERATOR} ${VERIFY_SELECTOR} ${COUNTER_SELECTOR} ${VERIFY_ARGS} ${RAMP_ARGS} ${TOLERATIONS} ${NODE_NAME_EXPR}'
envsubst "$JOB_VARS" < "$M/harness-job.yaml" > "$out/job.yaml"
k delete job "$run" --ignore-not-found --wait=true > /dev/null
# Where each engine ran, so the result says how many nodes the layout used.
k get pods -l app=ergo-b200 -o custom-columns=POD:.metadata.name,ROLE:.metadata.labels.component,NODE:.spec.nodeName --no-headers > "$out/placement.txt"
# Every engine pod's log, followed from now until the harness is done: the
# kubelet rotates a container's log file (10 MiB by default) and kubectl logs
# without --follow returns only the current file, which loses the early calls
# of a long run. Following also keeps earlier runs' lines out. A stream that
# drops (a reset connection to the API server, a restarted container) is
# followed again from 10 seconds before the last moment it was delivering
# lines, however long the connection stayed down; the repeated lines do not
# change the join, which looks for each request id, not for how often it
# appears.
follow_log() {
    local since=1s last size
    last=$(date +%s)
    : >> "$out/$1.log"
    until [ -e "$out/.stop-followers" ]; do
        size=$(( $(wc -c < "$out/$1.log") ))
        k logs -f "$1" -c "$2" --since="$since" >> "$out/$1.log" 2>> "$out/$1.log.err" || true
        [ $(( $(wc -c < "$out/$1.log") )) -eq "$size" ] || last=$(date +%s)
        since=$(( $(date +%s) - last + 10 ))s
        sleep 2
    done
}
rm -f "$out/.stop-followers"
followers=()
for p in $(k get pods -l app=ergo-b200 -o jsonpath='{.items[*].metadata.name}'); do
    follow_log "$p" "$(k get pod "$p" -o jsonpath='{.spec.containers[0].name}')" &
    followers+=($!)
done
stop_followers() {
    [ "${#followers[@]}" -gt 0 ] || return 0
    touch "$out/.stop-followers"
    for f in "${followers[@]}"; do pkill -P "$f" 2>/dev/null || true; kill "$f" 2>/dev/null || true; done
    wait "${followers[@]}" 2>/dev/null || true
    followers=()
    rm -f "$out/.stop-followers"
}
trap 'stop_followers; k delete daemonset efa-counter-reader --ignore-not-found > /dev/null 2>&1 || true' EXIT
k apply -f "$out/job.yaml" > /dev/null

# The Job prints "[harness] DONE rc=<n>" when its steps are over and then holds
# /results; a failed pod before that line, or the deadline, stops the wait.
deadline=$(($(date +%s) + MEASURE_TIMEOUT_S))
until k logs "job/$run" > "$out/harness.log" 2>/dev/null && grep -q '^\[harness\] DONE' "$out/harness.log"; do
    if [ "$(k get job "$run" -o jsonpath='{.status.failed}')" = 1 ]; then
        tail -n 30 "$out/harness.log" >&2
        die "the harness Job failed before its steps were over"
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        k describe pod -l "job-name=$run" >&2 || true
        die "the harness did not finish within ${MEASURE_TIMEOUT_S}s"
    fi
    sleep 30
done
grep '^\[harness\] DONE' "$out/harness.log" >&2
pod=$(kr get pod -l "job-name=$run" -o jsonpath='{.items[0].metadata.name}')

# The followed logs, joined per role: e2e_check.py requires every completed
# call's request id in each log it is given, and a call reaches one engine of
# each role, not every engine. A follower's errors (a dropped stream it
# followed again) are printed; a gap it could not cover shows in the join.
sleep 5
stop_followers
for p in $(kr get pods -l app=ergo-b200 -o jsonpath='{.items[*].metadata.name}'); do
    if [ -s "$out/$p.log.err" ]; then
        echo "4.measure.sh: following $p's log:" >&2
        cat "$out/$p.log.err" >&2
    fi
done
logs=()
for role in $components; do
    : > "$out/$role.log"
    for p in $(kr get pods -l "app=ergo-b200,component=$role" -o jsonpath='{.items[*].metadata.name}'); do
        cat "$out/$p.log" >> "$out/$role.log"
    done
    for try in 1 2 3 4 5; do
        k exec -i "$pod" -- sh -c "cat > /tmp/$role.log" < "$out/$role.log" && break
        [ "$try" -lt 5 ] || die "could not copy $role.log into $pod"
        sleep $((try * 15))
    done
    logs+=(--engine-log "/tmp/$role.log")
done
check=(python3 e2e_check.py --results /results "${logs[@]}" --collected /results/collected)
[ "$layout" = pd ] && check+=(--transport)
kr exec "$pod" -- sh -c 'cd /harness && python3 collect.py --runs /results --output /results/collected' > "$out/collect.log" 2>&1 \
    || { tail -n 20 "$out/collect.log" >&2; die "collect.py failed"; }
# A failed check also exits non-zero, so the check is made again only when
# it printed no result at all, which is what a dropped connection leaves.
rc=0
for try in 1 2 3 4 5; do
    rc=0
    k exec "$pod" -- sh -c "cd /harness && $(printf '%q ' "${check[@]}")" > "$out/check.jsonl" || rc=$?
    grep -q '"result"' "$out/check.jsonl" && break
    sleep $((try * 15))
done

# The results, file by file with a retry: a dropped exec stream would leave a
# truncated copy, and gzip -t catches that. The waits grow so that a short
# outage of the API server connection does not lose a file.
for f in $(kr exec "$pod" -- sh -c 'cd /results && find . -type f | sed "s#^\./##"'); do
    mkdir -p "$out/$(dirname "$f")"
    ok=
    for try in 1 2 3; do
        if k exec "$pod" -- gzip -c "/results/$f" > "$out/$f.gz" && gzip -t "$out/$f.gz" 2>/dev/null; then
            gunzip -f "$out/$f.gz"; ok=1; break
        fi
        sleep $((try * 15))
    done
    [ -n "$ok" ] || { echo "4.measure.sh: could not copy $f" >&2; rc=1; }
done
kr delete job "$run" --ignore-not-found > /dev/null || true

echo "4.measure.sh: results in $out" >&2
grep '"check"' "$out/check.jsonl" >&2 || true
tail -n 1 "$out/check.jsonl"
exit "$rc"
