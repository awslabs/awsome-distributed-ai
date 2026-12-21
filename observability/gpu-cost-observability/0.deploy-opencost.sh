#!/bin/bash
# Install OpenCost in collector mode and check that it publishes cost metrics.
# Works with either Prometheus backend: OpenCost does not query Prometheus,
# it is only scraped.
#
# Required environment:
#   CLUSTER_NAME   EKS cluster name, used as OpenCost's cluster ID
# Optional:
#   ENABLE_SPOT_PRICE_HISTORY=true  price Spot nodes from EC2 DescribeSpotPriceHistory.
#       Creates the IAM role SPOT_ROLE_NAME (allowed only
#       ec2:DescribeSpotPriceHistory) and an EKS Pod Identity association for
#       the opencost ServiceAccount. Needs AWS_REGION (the cluster's region),
#       the EKS Pod Identity Agent add-on, and IAM permissions to create roles.
#       Without it, Spot nodes are priced at the On-Demand list price.
#   SPOT_ROLE_NAME  IAM role name (default opencost-spot-price-history-$CLUSTER_NAME).
#       IAM role names are account-wide, so the default includes the cluster name.
set -euo pipefail

: "${CLUSTER_NAME:?set CLUSTER_NAME to your EKS cluster name}"
ENABLE_SPOT_PRICE_HISTORY="${ENABLE_SPOT_PRICE_HISTORY:-false}"

OPENCOST_CHART_VERSION=2.5.36   # OpenCost 1.121.5
NAMESPACE=opencost
SPOT_ROLE_NAME="${SPOT_ROLE_NAME:-opencost-spot-price-history-$CLUSTER_NAME}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ "$ENABLE_SPOT_PRICE_HISTORY" = "true" ]; then
  : "${AWS_REGION:?set AWS_REGION to the EKS cluster region}"
  TRUST=$(mktemp)
  trap 'rm -f "$TRUST"' EXIT
  cat > "$TRUST" <<'EOF'
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "pods.eks.amazonaws.com"},
    "Action": ["sts:AssumeRole", "sts:TagSession"]
  }]
}
EOF
  if ! aws iam get-role --role-name "$SPOT_ROLE_NAME" >/dev/null 2>&1; then
    aws iam create-role --role-name "$SPOT_ROLE_NAME" \
      --assume-role-policy-document "file://$TRUST" \
      --description "OpenCost: read EC2 Spot price history" >/dev/null
  fi
  # DescribeSpotPriceHistory does not support resource-level permissions.
  aws iam put-role-policy --role-name "$SPOT_ROLE_NAME" \
    --policy-name describe-spot-price-history \
    --policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"ec2:DescribeSpotPriceHistory","Resource":"*"}]}'
  ROLE_ARN=$(aws iam get-role --role-name "$SPOT_ROLE_NAME" --query Role.Arn --output text)
  EXISTING=$(aws eks list-pod-identity-associations --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" \
    --namespace "$NAMESPACE" --service-account opencost --query 'associations[0].associationId' --output text)
  if [ "$EXISTING" = "None" ] || [ -z "$EXISTING" ]; then
    aws eks create-pod-identity-association --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" \
      --namespace "$NAMESPACE" --service-account opencost --role-arn "$ROLE_ARN" >/dev/null
  fi
  echo "Spot price history enabled with role $ROLE_ARN"
fi

helm repo add opencost https://opencost.github.io/opencost-helm-chart >/dev/null 2>&1 || true
helm repo update opencost >/dev/null

helm upgrade --install opencost opencost/opencost \
  --version "$OPENCOST_CHART_VERSION" \
  --namespace "$NAMESPACE" --create-namespace \
  -f "$SCRIPT_DIR/opencost-values.yaml" \
  --set opencost.exporter.defaultClusterId="$CLUSTER_NAME" \
  --wait --timeout 10m

# Pod Identity credentials are injected only when a pod is created.
if [ "$ENABLE_SPOT_PRICE_HISTORY" = "true" ]; then
  kubectl -n "$NAMESPACE" rollout restart deployment/opencost
fi
kubectl -n "$NAMESPACE" rollout status deployment/opencost --timeout=5m

# Read the metrics through the API server proxy; this opens no local port.
echo "Waiting for OpenCost to publish node prices (up to 5 minutes)..."
# The read goes through the API server's service proxy, so the control plane
# must reach port 9003 on the OpenCost pod. Each try is bounded to 5 seconds.
METRICS=""
LAST_ERR=""
ERR_FILE=$(mktemp)
for _ in $(seq 1 30); do
  if METRICS=$(kubectl get --raw "/api/v1/namespaces/$NAMESPACE/services/opencost:9003/proxy/metrics" \
       --request-timeout=5s 2>"$ERR_FILE"); then
    LAST_ERR=""
    grep -q '^node_total_hourly_cost' <<<"$METRICS" && break
  else
    LAST_ERR=$(tail -1 "$ERR_FILE")
  fi
  sleep 5
done
rm -f "$ERR_FILE"

if ! grep -q '^node_total_hourly_cost' <<<"$METRICS"; then
  if [ -n "$LAST_ERR" ]; then
    echo "Could not read OpenCost's metrics through the API server: $LAST_ERR" >&2
    echo "If this is a timeout, the node security group may block the control plane" >&2
    echo "from port 9003. Check with: kubectl -n $NAMESPACE port-forward service/opencost 9003:9003" >&2
  else
    echo "OpenCost is running but has not published node_total_hourly_cost yet." >&2
    echo "Check: kubectl -n $NAMESPACE logs deployment/opencost -c opencost" >&2
  fi
  exit 1
fi

echo "GPU nodes found by OpenCost (node_gpu_count > 0):"
grep '^node_gpu_count' <<<"$METRICS" | grep -v ' 0$' || echo "  none: is a GPU node running?"
echo
echo "Hourly node prices:"
grep '^node_total_hourly_cost' <<<"$METRICS" | sed -E 's/.*instance_type="([^"]*)".*node="([^"]*)".* ([0-9.e+-]+)$/  \2 (\1): \3/'
