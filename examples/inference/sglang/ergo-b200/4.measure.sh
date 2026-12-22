#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Measure the running layout through its router with NVIDIA AIPerf, from a Job inside the cluster,
# and decide the run's verdict.
#
# Usage:
#   ./4.measure.sh smoke   one rate for 30 s: is the layout serving without a failed call, and on a
#                          PD layout, did the KV cache cross EFA
#   ./4.measure.sh full    the rates of MEASURE_RATES, MEASURE_DURATION_S each
#
# When the engines export traces (./3.deploy.sh apply with TRACE=on), the Job also reads back from
# Tempo the spans of every successful call, and the run fails unless each call shows up in every
# serving role, from a pod that was serving it.
#
# Results land in RESULTS_DIR/<run name>/ (default ./results). The last line printed is
# {"result": "PASS"} or {"result": "FAIL"}, and the exit status is 0 or 1 to match; result.json
# gives the reasons. An input or harness error ends the script with exit status 2 and no verdict;
# any exit that does not print a verdict is exit status 2.
# This script needs kubectl, envsubst, tar and python3.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="$SCRIPT_DIR/measure"

die() { echo "4.measure.sh: $*" >&2; exit 2; }
positive_int() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer"; }

# Whatever ends the script, what this run created does not outlive it, and an exit before the
# verdict is printed is a harness error.
NAMESPACE=${NAMESPACE:-} run= lock_tried=0 locked=0 reader_applied=0 verdict_printed=0 tmp=
lock_id="${HOSTNAME:-$(uname -n)}-$$-$(date +%s)"
k() { kubectl -n "$NAMESPACE" "$@"; }
# Empty with status 0 when the lock is gone; non-zero when it cannot be read.
holder() { k get configmap ergo-harness-lock --ignore-not-found -o jsonpath='{.data.holder}' 2>/dev/null; }
cleanup() {
    status=$?
    [ -z "$tmp" ] || rm -f "$tmp" "$tmp.line"
    [ -z "$run" ] || k delete job "$run" --ignore-not-found --wait=false > /dev/null 2>&1 || true
    if [ "$lock_tried" = 1 ]; then
        # Only while the lock is still this run's: an operator may have cleared it and started
        # another run that now uses the counter reader. A create that reached the API server but
        # was interrupted before it returned is released here too.
        if ! owner=$(holder); then
            echo "4.measure.sh: could not read the run lock; when this run is gone, run kubectl -n $NAMESPACE delete configmap/ergo-harness-lock daemonset/efa-counter-reader --ignore-not-found" >&2
        elif [ "$owner" = "$lock_id" ]; then
            # Foreground: the readers are gone before the lock is released, so the next run never
            # counts on a reader that is being deleted.
            [ "$reader_applied" = 0 ] || k delete daemonset efa-counter-reader --ignore-not-found --cascade=foreground --wait=true --timeout=2m > /dev/null 2>&1 || true
            k delete configmap ergo-harness-lock > /dev/null 2>&1 \
                || echo "4.measure.sh: could not release the run lock; run kubectl -n $NAMESPACE delete configmap ergo-harness-lock" >&2
        elif [ "$locked" = 1 ]; then
            echo "4.measure.sh: the run lock is no longer this run's; left it and the counter reader alone" >&2
        fi
    fi
    [ "$status" = 0 ] || [ "$verdict_printed" = 1 ] || exit 2
}
trap cleanup EXIT

mode=${1:-}
case "$mode" in
    smoke) rates=${MEASURE_RATES:-1}; duration=${MEASURE_DURATION_S:-30} ;;
    full) rates=${MEASURE_RATES:-0.5 1 2 4}; duration=${MEASURE_DURATION_S:-120} ;;
    *) echo "Usage: $0 smoke|full" >&2; exit 2 ;;
esac

NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}

for v in INSTANCE_TYPE NVME_HOST_PATH MODEL_NAME SERVED_MODEL_NAME; do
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
export INSTANCE_TYPE NVME_HOST_PATH SERVED_MODEL_NAME TOLERATIONS NODE_NAME_EXPR
set -- $rates
[ $# -gt 0 ] || die "MEASURE_RATES names no rate"
rate_count=$#
seen=" "
for r in $rates; do
    [[ "$r" =~ ^[0-9]+(\.[0-9]+)?$ && ! "$r" =~ ^0+(\.0+)?$ ]] || die "MEASURE_RATES must be positive numbers"
    [[ "$seen" != *" $r "* ]] || die "MEASURE_RATES names $r twice; each rate has one results directory"
    seen="$seen$r "
done
positive_int MEASURE_DURATION_S "$duration"
MEASURE_TIMEOUT_S=${MEASURE_TIMEOUT_S:-7200}
positive_int MEASURE_TIMEOUT_S "$MEASURE_TIMEOUT_S"
ISL=${MEASURE_ISL:-1000} OSL=${MEASURE_OSL:-200} WARMUP_COUNT=${MEASURE_WARMUP_COUNT:-10}
positive_int MEASURE_ISL "$ISL"
positive_int MEASURE_OSL "$OSL"
positive_int MEASURE_WARMUP_COUNT "$WARMUP_COUNT"
# A new base per run, so no run sends the prompts of an earlier one into the engines' prefix cache.
SEED_BASE=${MEASURE_SEED_BASE:-$(date +%s)}
positive_int MEASURE_SEED_BASE "$SEED_BASE"
ROUTER_WAIT_S=${MEASURE_ROUTER_WAIT_S:-600}
positive_int MEASURE_ROUTER_WAIT_S "$ROUTER_WAIT_S"
TRACE_WAIT_S=${MEASURE_TRACE_WAIT_S:-180}
positive_int MEASURE_TRACE_WAIT_S "$TRACE_WAIT_S"
AIPERF_VERSION=$(sed -n 's#^ *image: .*/aiperf:\([^@]*\)@sha256:.*#\1#p' "$M/aiperf-job.yaml")
[ -n "$AIPERF_VERSION" ] || die "no AIPerf image with a tag and a digest in $M/aiperf-job.yaml"

# One run per namespace: creating the lock is atomic, and a second run is refused until the first
# one's trap deletes it.
lock_manifest() {
    printf 'apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: ergo-harness-lock\n  labels: {app: ergo-harness}\ndata:\n  holder: "%s"\n  started: "%s"\n' \
        "$lock_id" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
lock_tried=1
if ! lock_error=$(lock_manifest | k create -f - 2>&1 > /dev/null); then
    case "$lock_error" in
        *AlreadyExists*|*"already exists"*)
            held=$(k get configmap ergo-harness-lock -o jsonpath='{.data.holder} since {.data.started}' 2>/dev/null || true)
            die "another ./4.measure.sh is running in $NAMESPACE (${held:-holder unknown}); if none is, run kubectl -n $NAMESPACE delete configmap ergo-harness-lock" ;;
        *) die "could not create the run lock: $lock_error" ;;
    esac
fi
locked=1
active=$(k get job -l app=ergo-harness -o jsonpath='{range .items[?(@.status.active)]}{.metadata.name} {end}')
[ -z "$active" ] || die "the measurement Job $active is still running; delete it with kubectl -n $NAMESPACE delete job $active"
k rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=5m > /dev/null \
    || die "the engines or the router are not ready; run ./3.deploy.sh apply first"

tmp=$(mktemp)
python3 "$M/snapshot.py" take --namespace "$NAMESPACE" --pod-selector app=ergo-b200 \
    --router-selector app=ergo-b200-router --output "$tmp" > "$tmp.line" || die "could not read the layout"
read -r layout idle_timeout cb_wait EXPECTED_WORKERS < "$tmp.line"
defaulted=$(python3 -c 'import json, sys; print(", ".join(json.load(open(sys.argv[1]))["router"]["defaulted"]))' "$tmp")
# The trace endpoints of the serving engines, "-" for one that exports none: "-" with TRACE=off,
# the one endpoint ./3.deploy.sh sets with TRACE=on. Tempo answers queries on port 3200 of the
# endpoint's host (tempo.yaml).
trace_endpoints=$(python3 -c 'import json, sys; print(" ".join(e or "-" for e in json.load(open(sys.argv[1]))["trace_endpoints"]))' "$tmp")
TEMPO_URL=
trace_wait=0
if [ "$trace_endpoints" != - ]; then
    [[ "$trace_endpoints" =~ ^[a-z0-9.-]+:[0-9]+$ ]] \
        || die "the serving engines do not all export traces to one host:port endpoint ($trace_endpoints, - for none); run ./3.deploy.sh apply again"
    TEMPO_URL=http://${trace_endpoints%:*}:3200
    trace_wait=$TRACE_WAIT_S
    [ "$mode" != full ] \
        || echo "4.measure.sh: WARNING: the engines export traces, which lengthens their inter-token latency under load; measure with ./3.deploy.sh apply under TRACE=off" >&2
fi
# Per rate: its window, its grace period (idle timeout + 60 s), the breaker wait and 120 s for AIPerf
# to start, build its prompts, warm up and write its export. Once: the wait for Tempo to show the
# calls when the engines trace, the router check and 300 s for the
# pod to start and install its packages.
need=$((rate_count * (duration + idle_timeout + 60 + cb_wait + 120) + trace_wait + ROUTER_WAIT_S + 300))
[ "$MEASURE_TIMEOUT_S" -ge "$need" ] || die "MEASURE_TIMEOUT_S=$MEASURE_TIMEOUT_S is below the $need s these rates can take"

name=${RUN_NAME:-ergo-$layout-$(date +%Y%m%d%H%M%S)}
[[ "$name" =~ ^[a-z0-9]([a-z0-9-]{0,50}[a-z0-9])?$ ]] || die "RUN_NAME must be a lowercase DNS label of at most 52 characters"
out="${RESULTS_DIR:-./results}/$name"
[ ! -e "$out" ] || die "$out exists; set RUN_NAME or move it, so a finished run is not overwritten"
mkdir -p "$out"
mv "$tmp" "$out/snapshot-before.json"
rate_list=$(printf '"%s",' $rates)
printf '{"run": "%s", "mode": "%s", "layout": "%s", "namespace": "%s", "rates": [%s], "duration_s": %s, "isl": %s, "osl": %s, "warmup_count": %s, "seed_base": %s, "aiperf_version": "%s", "stream_idle_timeout_s": %s, "cb_wait_s": %s, "tempo_url": "%s"}\n' \
    "$name" "$mode" "$layout" "$NAMESPACE" "${rate_list%,}" "$duration" "$ISL" "$OSL" "$WARMUP_COUNT" "$SEED_BASE" \
    "$AIPERF_VERSION" "$idle_timeout" "$cb_wait" "$TEMPO_URL" > "$out/run.json"
echo "4.measure.sh: $mode run $name, $layout layout, namespace $NAMESPACE, rates $rates for ${duration}s each; engines $EXPECTED_WORKERS, router idle timeout ${idle_timeout}s, breaker wait ${cb_wait}s${defaulted:+ (router defaults for $defaulted)}${TEMPO_URL:+; traces from $TEMPO_URL}" >&2

job_done=0
if [ "$layout" = pd ]; then
    reader_applied=1
    envsubst '${INSTANCE_TYPE} ${TOLERATIONS} ${NODE_NAME_EXPR}' < "$M/efa-counter-reader.yaml" | k apply -f - > /dev/null
    k rollout status daemonset/efa-counter-reader --timeout=10m > /dev/null || die "the EFA counter reader did not start"
    python3 "$M/verify_transport.py" baseline --selector app=ergo-b200 --counter-selector app=efa-counter-reader \
        --namespace "$NAMESPACE" --output "$out/transport-baseline.json" > /dev/null \
        || die "the transport baseline failed; nothing is measured"
fi

k delete configmap ergo-harness --ignore-not-found > /dev/null
k create configmap ergo-harness --from-file="$M/router_probe.py" --from-file="$M/trace_query.py" --from-file="$M/postprocess.py" > /dev/null
export JOB_NAME=$name
export ROUTER_URL=http://ergo-b200-router:30080 TOKENIZER_MODEL=/models/$MODEL_NAME
export RATES="$rates" DURATION_S="$duration" ISL OSL WARMUP_COUNT SEED_BASE
export STREAM_IDLE_TIMEOUT_S=$idle_timeout CB_WAIT_S=$cb_wait EXPECTED_WORKERS ROUTER_WAIT_S TEMPO_URL TRACE_WAIT_S
export TTFT_GOODPUT_MS=${MEASURE_TTFT_GOODPUT_MS:-2000} ITL_MEAN_GOODPUT_MS=${MEASURE_ITL_MEAN_GOODPUT_MS:-100}
JOB_VARS='${JOB_NAME} ${ROUTER_URL} ${SERVED_MODEL_NAME} ${TOKENIZER_MODEL} ${RATES} ${DURATION_S} ${ISL} ${OSL} ${WARMUP_COUNT} ${SEED_BASE} ${STREAM_IDLE_TIMEOUT_S} ${CB_WAIT_S} ${EXPECTED_WORKERS} ${ROUTER_WAIT_S} ${TEMPO_URL} ${TRACE_WAIT_S} ${TTFT_GOODPUT_MS} ${ITL_MEAN_GOODPUT_MS} ${INSTANCE_TYPE} ${NVME_HOST_PATH} ${TOLERATIONS} ${NODE_NAME_EXPR}'
envsubst "$JOB_VARS" < "$M/aiperf-job.yaml" > "$out/job.yaml"
run=$name
k delete job "$run" --ignore-not-found --wait=true > /dev/null
k apply -f "$out/job.yaml" > /dev/null

# A pod that cannot be scheduled or pulled would otherwise hold the run for MEASURE_TIMEOUT_S.
start_deadline=$(($(date +%s) + 900))
until [[ "$(k get pod -l "job-name=$run" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)" =~ ^(Running|Succeeded|Failed)$ ]]; do
    if [ "$(date +%s)" -ge "$start_deadline" ]; then
        k get pod -l "job-name=$run" -o wide >&2 || true
        k describe pod -l "job-name=$run" 2>/dev/null | tail -n 20 >&2 || true
        die "the Job's pod has not started 900 s after the apply"
    fi
    sleep 10
done

# The Job prints "[aiperf-job] DONE rc=<n>" when the rates are over and then waits for
# /results/.collected, or "[aiperf-job] ABORT <why>" when no rate could start.
deadline=$(($(date +%s) + MEASURE_TIMEOUT_S))
touch "$out/job.log"
unanswered=0
while :; do
    # The Job's state first and its log second, so a Job that printed its last line and then ended is
    # seen with that line. A failed read keeps the previous log.
    exists=$(k get job "$run" --ignore-not-found -o name 2>/dev/null || echo unknown)
    if [ "$exists" = unknown ]; then
        unanswered=$((unanswered + 1))
        [ "$unanswered" -lt 20 ] || die "the API server has not answered for 5 minutes; the Job $run may still be running"
    else
        unanswered=0
    fi
    failed=$(k get job "$run" -o jsonpath='{.status.failed}' 2>/dev/null || true)
    if k logs "job/$run" > "$out/job.log.part" 2>/dev/null; then mv "$out/job.log.part" "$out/job.log"; fi
    if grep -q '^\[aiperf-job\] DONE' "$out/job.log"; then job_done=1; break; fi
    if grep -q '^\[aiperf-job\] ABORT' "$out/job.log"; then
        die "the Job ran no rate: $(sed -n 's/^\[aiperf-job\] ABORT *//p' "$out/job.log" | tail -n 1)"
    fi
    if [ -z "$exists" ]; then
        echo "4.measure.sh: the Job $run no longer exists" >&2
        break
    fi
    [ "$failed" != 1 ] || { echo "4.measure.sh: the Job failed before DONE" >&2; break; }
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "4.measure.sh: no DONE within ${MEASURE_TIMEOUT_S}s" >&2
        k get pod -l "job-name=$run" -o wide >&2 || true
        break
    fi
    sleep 15
done
grep '^\[aiperf-job\]' "$out/job.log" >&2 || tail -n 30 "$out/job.log" >&2 || true

# One archive of /results, read whole and kept only when the read completed, so a dropped
# connection to the API server costs a retry, never a run whose rates finished.
pod=$(k get pod -l "job-name=$run" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
phase=$( [ -z "$pod" ] || k get pod "$pod" -o jsonpath='{.status.phase}' 2>/dev/null || true)
if [ "$phase" = Running ]; then
    for try in 1 2 3 4 5; do
        if k exec "$pod" -- tar -C /results -czf - . > "$out/results.tgz.part" \
                && tar -tzf "$out/results.tgz.part" > /dev/null 2>&1; then
            mv "$out/results.tgz.part" "$out/results.tgz"
            break
        fi
        rm -f "$out/results.tgz.part"
        sleep $((try * 15))
    done
    if [ -f "$out/results.tgz" ]; then
        if tar -C "$out" -xzf "$out/results.tgz"; then
            rm -f "$out/results.tgz"
            k exec "$pod" -- touch /results/.collected > /dev/null 2>&1 || true
        else
            echo "4.measure.sh: could not extract $out/results.tgz" >&2
        fi
    else
        echo "4.measure.sh: could not copy /results out of $pod; kept Job $run while its pod waits (up to an hour): kubectl -n $NAMESPACE exec $pod -- tar -C /results -czf - . > $out/results.tgz, then kubectl -n $NAMESPACE delete job $run" >&2
        run=
    fi
else
    echo "4.measure.sh: the Job's pod is ${phase:-gone}; there are no results to copy" >&2
fi

if [ "$layout" = pd ]; then
    python3 "$M/verify_transport.py" check --baseline "$out/transport-baseline.json" \
        --output "$out/verify-transport.json" > /dev/null \
        || echo "4.measure.sh: the transport check could not be written" >&2
fi

python3 "$M/snapshot.py" take --any-roles --namespace "$NAMESPACE" --pod-selector app=ergo-b200 \
    --router-selector app=ergo-b200-router --output "$out/snapshot-after.json" > /dev/null \
    && python3 "$M/snapshot.py" compare --before "$out/snapshot-before.json" --after "$out/snapshot-after.json" \
        --output "$out/snapshot-compare.json" \
    || echo "4.measure.sh: could not take the snapshot after the run" >&2

rate_dirs=()
for r in $rates; do rate_dirs+=(--rate-dir "$r=$out/r$r"); done
python3 "$M/postprocess.py" "${rate_dirs[@]}" --duration-s "$duration" --osl "$OSL" --stream-idle-timeout-s "$idle_timeout" \
    --pinned-aiperf-version "$AIPERF_VERSION" --output "$out/postprocess.json" >&2 \
    || echo "4.measure.sh: postprocess.py wrote nothing" >&2

transport=()
[ "$layout" != pd ] || transport=(--verify-transport "$out/verify-transport.json")
echo "4.measure.sh: results in $out" >&2
set +e
python3 "$M/verdict.py" --mode "$mode" --layout "$layout" --job-done "$job_done" --postprocess "$out/postprocess.json" \
    --snapshot-compare "$out/snapshot-compare.json" ${transport[@]+"${transport[@]}"} \
    --snapshot-before "$out/snapshot-before.json" --trace "$out/trace.json" --output "$out/result.json" > "$out/verdict.txt"
rc=$?
set -e
last=$(tail -n 1 "$out/verdict.txt")
[[ "$last" == '{"result": '* ]] || die "verdict.py printed no verdict (exit $rc)"
cat "$out/result.json" >&2
echo "$last"
verdict_printed=1
exit "$rc"
