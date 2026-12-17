#!/bin/bash
# Start the load generator Job and follow its log. Stopping this script
# (Ctrl+C) does not stop the Job.
#
# Required environment:
#   TARGETS  comma-separated "<base URL>|<served model name>" pairs, e.g.
#            "http://cosmos-reason.team-a.svc.cluster.local:8080|nvidia/Cosmos-Reason1-7B"
# Optional:
#   CONCURRENCY (default 8), DURATION_SECONDS (default 1800), MAX_TOKENS (default 256)
set -euo pipefail

: "${TARGETS:?set TARGETS, e.g. http://cosmos-reason.team-a.svc.cluster.local:8080|<served model name>}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

kubectl create namespace load-generator --dry-run=client -o yaml | kubectl apply -f -
kubectl -n load-generator create configmap load-generator-settings \
  --from-literal=TARGETS="$TARGETS" \
  --from-literal=CONCURRENCY="${CONCURRENCY:-8}" \
  --from-literal=DURATION_SECONDS="${DURATION_SECONDS:-1800}" \
  --from-literal=MAX_TOKENS="${MAX_TOKENS:-256}" \
  --dry-run=client -o yaml | kubectl apply -f -

# A Job's pod template cannot be changed, so replace the Job.
kubectl -n load-generator delete job load-generator --ignore-not-found --wait=true
kubectl apply -f "$SCRIPT_DIR/manifests/load-generator.yaml"
kubectl -n load-generator wait --for=condition=Ready pod -l job-name=load-generator --timeout=3m
kubectl -n load-generator logs -f job/load-generator
