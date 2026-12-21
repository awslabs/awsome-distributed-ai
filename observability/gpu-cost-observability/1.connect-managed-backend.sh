#!/bin/bash
# Backend: eks-managed-observability (ADOT collector -> Amazon Managed Service
# for Prometheus). For the in-cluster Prometheus, see the README instead.
#
# 1. Re-renders the ADOT collector from
#    ../prometheus-grafana/eks-managed-observability with the scrape jobs in
#    scrape-configs/ added, and applies it.
# 2. Loads the recording rules into the AMP workspace, one rule groups
#    namespace per file:
#      recording-rules/gpu-cost.yaml           -> gpu-cost
#      recording-rules/engines/<engine>.yaml   -> inference-engine-<engine>
# Re-running updates both in place.
#
# Usage:
#   ./1.connect-managed-backend.sh           add the scrape jobs and the rules
#   ./1.connect-managed-backend.sh --remove  remove them again (used by cleanup.sh)
#
# Required environment (the values used for deploy-obs.sh):
#   AWS_REGION_AMGP  region of the AMP/AMG CloudFormation stack
#   STACK_NAME       name of that stack (deploy-obs.sh default: eks-observability)
# Optional:
#   CAPACITY_BLOCK_RATES_FILE  your copy of recording-rules/capacity-block-rates.example.yaml,
#                        loaded as the rule groups namespace capacity-block-rates
#   BASE_SCRAPE_CONFIGS  space-separated files in eks-managed-observability/scrape-configs
#                        to keep (default: "dcgm-exporter.yaml"). List every job you
#                        selected with deploy-obs.sh, or it is dropped.
set -euo pipefail

: "${AWS_REGION_AMGP:?set AWS_REGION_AMGP to the AMP/AMG region}"
: "${STACK_NAME:?set STACK_NAME to the AMP/AMG CloudFormation stack name}"
BASE_SCRAPE_CONFIGS="${BASE_SCRAPE_CONFIGS:-dcgm-exporter.yaml}"
MODE="${1:-add}"
case "$MODE" in
  add|--remove) ;;
  *) echo "Usage: $0 [--remove]" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$SCRIPT_DIR/../prometheus-grafana/eks-managed-observability"

command -v envsubst >/dev/null || { echo "envsubst is required (gettext package)." >&2; exit 1; }

stack_output() {
  aws cloudformation describe-stacks \
    --stack-name "$STACK_NAME" --region "$AWS_REGION_AMGP" \
    --query "Stacks[0].Outputs[?OutputKey==\`$1\`].OutputValue" --output text
}

# --- Rule groups namespace names, one per rule file ---------------------------
RULE_FILES=("$SCRIPT_DIR/recording-rules/gpu-cost.yaml" "$SCRIPT_DIR"/recording-rules/engines/*.yaml)
RATES_FILE="${CAPACITY_BLOCK_RATES_FILE:-}"
if [ "$MODE" = add ] && [ -n "$RATES_FILE" ]; then
  [ -f "$RATES_FILE" ] || { echo "No such file: $RATES_FILE" >&2; exit 1; }
  RULE_FILES+=("$RATES_FILE")
fi
rule_namespace() {
  if [ -n "$RATES_FILE" ] && [ "$1" = "$RATES_FILE" ]; then echo capacity-block-rates; return; fi
  local base
  base=$(basename "$1" .yaml)
  if [ "$base" = gpu-cost ]; then echo gpu-cost; else echo "inference-engine-$base"; fi
}

AMP_ENDPOINT=$(stack_output AMPRemoteWriteURL)
if [ -z "$AMP_ENDPOINT" ] || [ "$AMP_ENDPOINT" = "None" ]; then
  echo "Stack $STACK_NAME has no AMPRemoteWriteURL output." >&2
  exit 1
fi
WORKSPACE_ID=$(sed -nE 's#.*/workspaces/(ws-[^/]+)/?.*#\1#p' <<<"$(stack_output AMPEndPointUrl)")
[ -n "$WORKSPACE_ID" ] || { echo "Could not read the AMP workspace ID from stack $STACK_NAME." >&2; exit 1; }
echo "AMP workspace: $WORKSPACE_ID ($AWS_REGION_AMGP)"

# --- 1. ADOT collector scrape jobs --------------------------------------------
FILES=()
for f in $BASE_SCRAPE_CONFIGS; do
  [ -f "$BASE_DIR/scrape-configs/$f" ] || { echo "No such scrape config: $BASE_DIR/scrape-configs/$f" >&2; exit 1; }
  FILES+=("$BASE_DIR/scrape-configs/$f")
done
if [ "$MODE" = add ]; then
  FILES+=("$SCRIPT_DIR/scrape-configs/opencost.yaml" "$SCRIPT_DIR/scrape-configs/inference-services.yaml")
fi

# Same rendering as deploy-obs.sh: indent the jobs to sit under scrape_configs.
SCRAPE_CONFIGS=$(sed '1!s/^/          /' "${FILES[@]}")
export AMP_ENDPOINT AWS_REGION_AMGP SCRAPE_CONFIGS

RENDERED=$(mktemp)
trap 'rm -f "$RENDERED"' EXIT
envsubst '${AMP_ENDPOINT} ${AWS_REGION_AMGP} ${SCRAPE_CONFIGS}' \
  < "$BASE_DIR/adot-collector-prometheus.yaml" > "$RENDERED"

echo "ADOT collector scrape jobs:"
for f in "${FILES[@]}"; do echo "  ${f#"$SCRIPT_DIR/"}"; done
kubectl apply -f "$RENDERED"

# The operator rolls the collector Deployment when its config changes.
sleep 5
kubectl -n adot-col rollout status deployment/adot-prometheus-collector --timeout=3m

# --- 2. Recording rules ---------------------------------------------------------
rule_status() {
  aws amp describe-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
    --name "$1" --region "$AWS_REGION_AMGP" --query "ruleGroupsNamespace.status.$2" --output text
}

apply_rules() {
  local name="$1" file="$2" status=""
  if aws amp describe-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
       --name "$name" --region "$AWS_REGION_AMGP" >/dev/null 2>&1; then
    aws amp put-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
      --name "$name" --data "fileb://$file" --region "$AWS_REGION_AMGP" >/dev/null
  else
    aws amp create-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
      --name "$name" --data "fileb://$file" --region "$AWS_REGION_AMGP" >/dev/null
  fi
  for _ in $(seq 1 30); do
    status=$(rule_status "$name" statusCode)
    case "$status" in
      ACTIVE) echo "  $name: ACTIVE"; return 0 ;;
      *FAILED) rule_status "$name" statusReason >&2; return 1 ;;
    esac
    sleep 5
  done
  echo "  $name: still $status after 150s" >&2
  return 1
}

echo "Recording rules:"
if [ "$MODE" = --remove ]; then
  # Also remove the Capacity Block rates, if they were loaded.
  if aws amp delete-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
       --name capacity-block-rates --region "$AWS_REGION_AMGP" 2>/dev/null; then
    echo "  capacity-block-rates: deleted"
  fi
fi
for f in "${RULE_FILES[@]}"; do
  name=$(rule_namespace "$f")
  if [ "$MODE" = add ]; then
    apply_rules "$name" "$f"
  elif aws amp delete-rule-groups-namespace --workspace-id "$WORKSPACE_ID" \
         --name "$name" --region "$AWS_REGION_AMGP" 2>/dev/null; then
    echo "  $name: deleted"
  fi
done

if [ "$MODE" = add ]; then
  echo "Managed backend connected."
else
  echo "Cost scrape jobs and recording rules removed."
fi
