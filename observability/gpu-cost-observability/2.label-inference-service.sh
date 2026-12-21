#!/bin/bash
# Apply the cost-attribution label convention to an existing inference
# Service, for example one from examples/inference/vllm/cosmos-reason:
#   - labels awsome-distributed-ai/target-team, target-model and
#     target-inference-engine, which become the series labels team, model
#     and inference_engine
#   - a Service port named "metrics" that targets the engine's HTTP port,
#     if the Service has none
#   - with MONITORING_NAMESPACE set, the opt-in label
#     awsome-distributed-ai/scrape=<MONITORING_NAMESPACE> that the in-cluster
#     Prometheus from eks-in-cluster requires
# The engine pods and their manifests are not changed.
#
# Usage:
#   ./2.label-inference-service.sh NAMESPACE SERVICE TEAM MODEL ENGINE
#   e.g. ./2.label-inference-service.sh team-a cosmos-reason team-a cosmos-reason1-7b vllm
# Optional environment:
#   MONITORING_NAMESPACE   in-cluster backend only, e.g. in-cluster-monitoring
#   METRICS_SERVICE_PORT   Service port number for the added "metrics" port (default 9464)
set -euo pipefail

if [ $# -ne 5 ]; then
  sed -n '2,22p' "$0" >&2
  exit 2
fi
NS="$1" SVC="$2" TEAM="$3" MODEL="$4" ENGINE="$5"
METRICS_SERVICE_PORT="${METRICS_SERVICE_PORT:-9464}"
DOMAIN=awsome-distributed-ai
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Kubernetes label values: up to 63 characters, alphanumerics plus - _ . inside.
LABEL_RE='^[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?$'
for v in "$TEAM" "$MODEL" "$ENGINE" ${MONITORING_NAMESPACE:+"$MONITORING_NAMESPACE"}; do
  [[ "$v" =~ $LABEL_RE ]] || { echo "Not a valid Kubernetes label value: '$v'" >&2; exit 2; }
done
[[ "$METRICS_SERVICE_PORT" =~ ^[0-9]+$ ]] || { echo "METRICS_SERVICE_PORT must be a number" >&2; exit 2; }
if [ ! -f "$SCRIPT_DIR/recording-rules/engines/$ENGINE.yaml" ]; then
  echo "Warning: no recording-rules/engines/$ENGINE.yaml; this engine's tokens will not be counted" >&2
  echo "and its cost will not be attributed to the team or model (only to the namespace)." >&2
fi

kubectl -n "$NS" get service "$SVC" >/dev/null

LABELS=("$DOMAIN/target-team=$TEAM" "$DOMAIN/target-model=$MODEL" "$DOMAIN/target-inference-engine=$ENGINE")
[ -n "${MONITORING_NAMESPACE:-}" ] && LABELS+=("$DOMAIN/scrape=$MONITORING_NAMESPACE")
kubectl -n "$NS" label service "$SVC" --overwrite "${LABELS[@]}"

if kubectl -n "$NS" get service "$SVC" -o jsonpath='{.spec.ports[*].name}' | tr ' ' '\n' | grep -qx metrics; then
  echo "Service $NS/$SVC already has a port named metrics."
else
  TARGET_PORT=$(kubectl -n "$NS" get service "$SVC" -o jsonpath='{.spec.ports[0].targetPort}')
  [ -n "$TARGET_PORT" ] || { echo "Service $NS/$SVC has no ports." >&2; exit 1; }
  # A string targetPort is a container port name; keep it a string in the patch.
  if [[ "$TARGET_PORT" =~ ^[0-9]+$ ]]; then TP="$TARGET_PORT"; else TP="\"$TARGET_PORT\""; fi
  kubectl -n "$NS" patch service "$SVC" --type json -p \
    "[{\"op\":\"add\",\"path\":\"/spec/ports/-\",\"value\":{\"name\":\"metrics\",\"port\":$METRICS_SERVICE_PORT,\"targetPort\":$TP,\"protocol\":\"TCP\"}}]"
  echo "Added port metrics ($METRICS_SERVICE_PORT -> $TARGET_PORT) to $NS/$SVC."
fi
kubectl -n "$NS" get service "$SVC" --show-labels
