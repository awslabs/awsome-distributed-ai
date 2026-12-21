# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
# Dockerfile -- GPU Cluster Health Check Agent for Kubernetes
#
# Base image bundles dcgmi + nv-hostengine. nvidia-smi is NOT included;
# it is injected at runtime by the NVIDIA device plugin / GPU Operator.
# For Rubin GPUs (P7-VeraRubin) build on DCGM 4.8.0 or later:
#   --build-arg DCGM_IMAGE_TAG=4.8.0-ubuntu24.04

ARG DCGM_IMAGE_TAG=3.3.7-1-ubuntu22.04
FROM nvcr.io/nvidia/cloud-native/dcgm:${DCGM_IMAGE_TAG}

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        pciutils \
        kmod \
        curl \
        jq \
        python3 \
        procps \
        iproute2 \
        ca-certificates \
        gnupg \
        lsb-release \
    && rm -rf /var/lib/apt/lists/*

# Install kubectl for the image's CPU architecture
RUN curl -fsSL "https://dl.k8s.io/release/$(curl -fsSL https://dl.k8s.io/release/stable.txt)/bin/linux/$(dpkg --print-architecture)/kubectl" \
        -o /usr/local/bin/kubectl \
    && chmod +x /usr/local/bin/kubectl

# Install EFA userspace libraries (skip kernel modules -- host provides them)
# Re-populate apt lists (cleaned in prior layer) so efa_installer.sh can resolve deps
RUN apt-get update \
    && cd /tmp \
    && curl -fsSL https://efa-installer.amazonaws.com/aws-efa-installer-latest.tar.gz \
        -o efa-installer.tar.gz \
    && tar xzf efa-installer.tar.gz \
    && cd aws-efa-installer \
    && ./efa_installer.sh -y -g -d --skip-kmod --skip-limit-conf --no-verify \
    && cd / \
    && rm -rf /tmp/aws-efa-installer /tmp/efa-installer.tar.gz \
    && rm -rf /var/lib/apt/lists/*

# The EFA installer adds its bin directory to PATH for login shells only
ENV PATH=/opt/amazon/efa/bin:${PATH}

# Copy health check suite
COPY . /opt/gpu-healthcheck
RUN chmod +x /opt/gpu-healthcheck/gpu-healthcheck.sh \
              /opt/gpu-healthcheck/checks/*.sh \
              /opt/gpu-healthcheck/kubernetes/agent.sh \
              /opt/gpu-healthcheck/kubernetes/sweeper.sh

WORKDIR /opt/gpu-healthcheck

ENTRYPOINT ["/opt/gpu-healthcheck/kubernetes/agent.sh"]
