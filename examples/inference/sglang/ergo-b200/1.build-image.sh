#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Build the SGLang engine image and push it to ECR, printing the image
# reference by digest on the last line (what ./3.deploy.sh takes as
# ENGINE_IMAGE, so a re-pushed tag never changes a running deployment).
#
# Usage:
#   ./1.build-image.sh
#
# It runs the shared ../build-image.sh (Docker on this
# machine) on the lmsysorg/sglang:ergo tag pinned by its multi-arch index
# digest. That base already carries aws-ofi-nccl 1.22, which the default EFA
# installer 1.47.0 cannot install over (its 1.18 package would overwrite the
# same file), so EFA installer 1.52.0 is used. Every pin is passed here, so a
# later change of that script's defaults does not change this image.
#
# Environment:
#   AWS_REGION   Region of the ECR repository
#   IMAGE_TAG    tag to push (default ergo-nixl1.6.0)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
die() { echo "1.build-image.sh: $*" >&2; exit 1; }

[ -n "${AWS_REGION:-}" ] || die "AWS_REGION is not set"
IMAGE_TAG=${IMAGE_TAG:-ergo-nixl1.6.0}
export AWS_REGION IMAGE_TAG

repository=ergo-sglang
BASE_IMAGE=lmsysorg/sglang:ergo@sha256:9ee14efcc12302596731874c7a6624efc350ea80a764a87b7aa8ce1df6b4ac28 \
    EFA_VERSION=1.52.0 NIXL_VERSION=1.6.0 ALGORITHM_NAME=$repository \
    "$SCRIPT_DIR/../build-image.sh" >&2

account=$(aws sts get-caller-identity --query Account --output text)
digest=$(aws ecr describe-images --region "$AWS_REGION" --repository-name "$repository" \
    --image-ids imageTag="$IMAGE_TAG" --query 'imageDetails[0].imageDigest' --output text)
echo "${account}.dkr.ecr.${AWS_REGION}.amazonaws.com/${repository}@${digest}"
