# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# nixlbench (NVIDIA NIXL transfer benchmark) with the UCX and LIBFABRIC backends.
# The build follows NIXL's own Dockerfiles (contrib/Dockerfile and
# benchmark/nixlbench/contrib/Dockerfile) and the Amazon EC2 guide
# "Get started with EFA and NIXL", trimmed to what nixlbench needs:
#   - libfabric comes from the EFA installer (/opt/amazon/efa), as in the EC2 guide.
#   - UCX is built from the commit that NIXL pins in contrib/Dockerfile.
#   - NIXL and nixlbench are built from the NIXL_VERSION tag.
# nixlbench uses its ASIO runtime (NIXL v1.1.0 and later), so no etcd is built.
ARG CUDA_VERSION=13.5.1
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04

# NIXL release tag. Set it to the NIXL version of the serving image you compare with.
ARG NIXL_VERSION=v1.6.0
# UCX commit pinned by NIXL v1.6.0 contrib/Dockerfile (UCX_REF), on the v1.23.x branch.
ARG UCX_REF=221bb2a2f70539f9e51bca4a5bff1d88249e2bca
ARG EFA_INSTALLER_VERSION=1.52.0
ARG GDRCOPY_VERSION=v2.7
# CUDA targets for NIXL and nixlbench device code. 107 is Rubin (P7), 100 is B200/GB200.
ARG CUDA_ARCH_LIST=80,86,89,90,100,103,107,120

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y && apt-get install -y --no-install-recommends \
    autoconf \
    automake \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    hwloc \
    iproute2 \
    libaio-dev \
    libgflags-dev \
    libhwloc-dev \
    libnuma-dev \
    libtool \
    meson \
    ninja-build \
    numactl \
    pciutils \
    pkg-config \
    pybind11-dev \
    python3-dev \
    && apt-get purge -y 'cuda-compat-*' \
    && rm -rf /var/lib/apt/lists/*

# The NVIDIA container runtime bind-mounts the host OpenCL ICD at this path.
# Create the mount target for Kubernetes runtimes that inject the driver stack.
RUN mkdir -p /etc/OpenCL/vendors \
    && touch /etc/OpenCL/vendors/nvidia.icd

#################################################
## GDRCopy user-space library (libfabric loads it with dlopen)
RUN git clone -b ${GDRCOPY_VERSION} --depth 1 https://github.com/NVIDIA/gdrcopy.git /tmp/gdrcopy \
    && cd /tmp/gdrcopy \
    && make prefix=/opt/gdrcopy lib_install \
    && echo /opt/gdrcopy/lib > /etc/ld.so.conf.d/gdrcopy.conf \
    && ldconfig \
    && rm -rf /tmp/gdrcopy

#################################################
## EFA installer: rdma-core with the EFA provider and libfabric in /opt/amazon/efa.
# --disable-ngc: on an nvcr.io/nvidia/cuda base the installer can detect an NGC
# container and skip rdma-core, which this image needs for libibverbs and efadv.
# The installer pulls its third-party dependencies with apt, so refresh the lists first.
RUN apt-get update -y \
    && cd /tmp \
    && curl -fsSLO https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_INSTALLER_VERSION}.tar.gz \
    && tar -xf aws-efa-installer-${EFA_INSTALLER_VERSION}.tar.gz \
    && cd aws-efa-installer \
    && ./efa_installer.sh -y --skip-kmod --skip-limit-conf --no-verify --skip-mpi --skip-plugin --disable-ngc \
    && cd / && rm -rf /tmp/aws-efa-installer* /var/lib/apt/lists/* \
    && ldconfig

#################################################
## UCX, configured as in NIXL contrib/Dockerfile (CUDA, verbs, EFA SRD, CMA, multi-threaded).
RUN git clone https://github.com/openucx/ucx.git /tmp/ucx \
    && cd /tmp/ucx \
    && git checkout ${UCX_REF} \
    && ./autogen.sh \
    && ./contrib/configure-release-mt \
        --prefix=/usr/local/ucx \
        --enable-shared \
        --disable-static \
        --disable-doxygen-doc \
        --enable-optimizations \
        --without-avx \
        --enable-cma \
        --enable-devel-headers \
        --with-cuda=/usr/local/cuda \
        --with-verbs \
        --with-dm \
        --without-gdrcopy \
        --with-efa \
    && make -j"$(nproc)" \
    && make install-strip \
    && echo /usr/local/ucx/lib > /etc/ld.so.conf.d/ucx.conf \
    && ldconfig \
    && rm -rf /tmp/ucx

#################################################
## NIXL and nixlbench
# meson_opt adds -D<name>=<value> only when the checked-out NIXL version has that option,
# so older NIXL_VERSION tags build with the same command.
RUN git clone --depth 1 --branch ${NIXL_VERSION} https://github.com/ai-dynamo/nixl.git /opt/nixl-src \
    && cd /opt/nixl-src \
    && meson_opt() { grep -q "option('$2'" "$1/meson_options.txt" && echo "-D$2=$3" || true; } \
    && meson setup build \
        --prefix=/usr/local/nixl \
        --buildtype=release \
        -Ducx_path=/usr/local/ucx \
        -Dlibfabric_path=/opt/amazon/efa \
        $(meson_opt . enable_plugins UCX,LIBFABRIC) \
        $(meson_opt . build_tests false) \
        $(meson_opt . build_examples false) \
        $(meson_opt . nixl_cuda_arch_list ${CUDA_ARCH_LIST}) \
    && ninja -C build -j"$(nproc)" install \
    && echo "/usr/local/nixl/lib/$(gcc -dumpmachine)" > /etc/ld.so.conf.d/nixl.conf \
    && echo "/usr/local/nixl/lib/$(gcc -dumpmachine)/plugins" >> /etc/ld.so.conf.d/nixl.conf \
    && ldconfig \
    && cd benchmark/nixlbench \
    && meson setup build \
        --prefix=/usr/local/nixlbench \
        --buildtype=release \
        -Dnixl_path=/usr/local/nixl \
        $(meson_opt . ucx_path /usr/local/ucx) \
        $(meson_opt . ucx_device_cuda_arch_list ${CUDA_ARCH_LIST}) \
    && ninja -C build -j"$(nproc)" install \
    && rm -rf /opt/nixl-src/build /opt/nixl-src/benchmark/nixlbench/build

ENV PATH=/usr/local/nixlbench/bin:/usr/local/nixl/bin:/usr/local/ucx/bin:/opt/amazon/efa/bin:$PATH
ENV NIXL_VERSION=${NIXL_VERSION} \
    UCX_REF=${UCX_REF} \
    EFA_INSTALLER_VERSION=${EFA_INSTALLER_VERSION}

# Fail the build if nixlbench, either network plugin, or a shared library is missing.
# libcuda.so.1 comes from the host driver at run time, so it is not in the image.
RUN P=/usr/local/nixl/lib/$(gcc -dumpmachine)/plugins \
    && ls ${P}/libplugin_UCX.so ${P}/libplugin_LIBFABRIC.so \
    && ! ldd /usr/local/nixlbench/bin/nixlbench ${P}/libplugin_UCX.so ${P}/libplugin_LIBFABRIC.so \
        | grep "not found" | grep -v "libcuda.so.1" \
    && ucx_info -v \
    && fi_info --version
