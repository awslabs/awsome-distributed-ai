#!/bin/bash
# Remove what this example added: the load generator, OpenCost, and (for the
# eks-managed-observability backend) the cost scrape jobs and the AMP rule
# groups namespaces. The Prometheus/Grafana backend and the inference
# examples stay; remove those with their own cleanup steps.
#
# Optional environment:
#   AWS_REGION_AMGP, STACK_NAME   set them to also clean up the managed backend
#                                 (collector scrape jobs and recording rules)
#   BASE_SCRAPE_CONFIGS           see 1.connect-managed-backend.sh
#   CLUSTER_NAME, AWS_REGION      set them to also remove the Spot price history
#                                 role and Pod Identity association, if created
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "This deletes the namespaces load-generator and opencost."
[ -n "${STACK_NAME:-}" ] && echo "It also removes the cost scrape jobs and the rule groups namespaces gpu-cost and inference-engine-* from stack $STACK_NAME."
read -r -p "Type 'delete' to continue: " confirm
[ "$confirm" = "delete" ] || { echo "Aborted."; exit 1; }

kubectl delete namespace load-generator --ignore-not-found
helm uninstall opencost -n opencost 2>/dev/null || true
kubectl delete namespace opencost --ignore-not-found

if [ -n "${CLUSTER_NAME:-}" ] && [ -n "${AWS_REGION:-}" ]; then
  ASSOC=$(aws eks list-pod-identity-associations --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" \
    --namespace opencost --service-account opencost --query 'associations[0].associationId' --output text 2>/dev/null || echo None)
  if [ -n "$ASSOC" ] && [ "$ASSOC" != "None" ]; then
    aws eks delete-pod-identity-association --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" --association-id "$ASSOC" >/dev/null
    echo "Deleted Pod Identity association $ASSOC"
  fi
  if aws iam get-role --role-name opencost-spot-price-history >/dev/null 2>&1; then
    aws iam delete-role-policy --role-name opencost-spot-price-history --policy-name describe-spot-price-history 2>/dev/null || true
    aws iam delete-role --role-name opencost-spot-price-history
    echo "Deleted IAM role opencost-spot-price-history"
  fi
fi

if [ -n "${AWS_REGION_AMGP:-}" ] && [ -n "${STACK_NAME:-}" ]; then
  "$SCRIPT_DIR/1.connect-managed-backend.sh" --remove
fi
echo "Cleanup complete. Delete the dashboard in Grafana by hand if you imported it."
echo "The awsome-distributed-ai/target-* labels and the added metrics port stay on"
echo "your inference Services until those are deleted."
