# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# Megatron-LM on the NGC PyTorch container, for platforms that the container supports as shipped.
# Unlike aws-megatron-lm.Dockerfile, this file does not replace the base image's MPI, libfabric or
# NCCL plugin. It only adds Megatron-LM and its Python dependencies.

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
FROM ${BASE_IMAGE}

ARG TRANSFORMERS_VERSION=4.57.6
ARG MEGATRON_LM_VERSION=core_v0.20.1

RUN pip install transformers==${TRANSFORMERS_VERSION} sentencepiece==0.2.3 nltk==3.10.4

RUN git clone --depth 1 --branch ${MEGATRON_LM_VERSION} https://github.com/NVIDIA/Megatron-LM.git /workspace/Megatron-LM \
    && cd /workspace/Megatron-LM \
    && pip install .

# Build the dataset index helper in the source tree, as aws-megatron-lm.Dockerfile does. Megatron-LM
# builds it on first use on rank 0 only, and /workspace is local to each container, so ranks on other
# nodes would not find it.
RUN cd /workspace/Megatron-LM/megatron/core/datasets \
    && g++ -O3 -Wall -shared -std=c++17 -fPIC \
       -I$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))') \
       -I$(python3 -c 'import pybind11; print(pybind11.get_include())') \
       helpers.cpp -o helpers_cpp$(python3-config --extension-suffix)

WORKDIR /workspace/Megatron-LM
