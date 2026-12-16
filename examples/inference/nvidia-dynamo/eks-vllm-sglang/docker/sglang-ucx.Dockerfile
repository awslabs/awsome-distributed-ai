# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# The Dynamo SGLang runtime image with a newer UCX under its NIXL wheel.
#
# Why: the NIXL wheel of sglang-runtime:1.7.1 bundles UCX 1.23.0. Over NVLink between two pods that UCX reaches
# only the first of the CUDA allocations inside one SGLang KV buffer, and SGLang's NIXL transfer fails. UCX master
# has keys for such buffers (openucx/ucx#11991, #12369, #12438); the default UCX_REF below is the commit of
# openucx/ucx#12635, which also stops reads of ordinary GPU buffers from falling back to TCP.
#
# NIXL itself is unchanged and was compiled against UCX 1.23 headers, so this is a test image, not a supported build.
#
# Build:  docker build -f docker/sglang-ucx.Dockerfile -t <registry>/sglang-runtime:1.7.1-ucx-bf0f84d docker/
ARG BASE_IMAGE=nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.7.1
FROM ${BASE_IMAGE}
ARG UCX_REF=bf0f84dcd3b4ac48c97d7a0bedcb6420e080abe9
USER root
RUN set -ex; export DEBIAN_FRONTEND=noninteractive; \
    apt-get update -qq && apt-get install -y -qq git autoconf automake libtool pkg-config >/dev/null; \
    git init -q /tmp/ucx && cd /tmp/ucx && git fetch -q --depth 1 https://github.com/openucx/ucx.git "$UCX_REF" && git checkout -q FETCH_HEAD; \
    git log -1 --format='UCX source: %H %cd %s' --date=short; \
    ./autogen.sh >/dev/null 2>&1; \
    ./contrib/configure-release-mt --prefix=/opt/ucx-new --enable-shared --disable-static --disable-doxygen-doc \
      --enable-experimental-api --enable-optimizations --without-avx --enable-cma --with-cuda=/usr/local/cuda \
      --without-verbs --without-gdrcopy --without-rdmacm --without-knem --without-xpmem --without-go --without-java \
      >/tmp/ucx-configure.log 2>&1 || { tail -30 /tmp/ucx-configure.log; exit 1; }; \
    # Without these two declarations the build has no NVLink support between instances.
    for d in nvmlDeviceGetGpuFabricInfoV CU_MEM_HANDLE_TYPE_FABRIC; do \
      grep -q "$d is declared... yes" /tmp/ucx-configure.log || { echo "configure did not find $d"; exit 1; }; done; \
    make -j"$(nproc)" >/tmp/ucx-make.log 2>&1 || { tail -40 /tmp/ucx-make.log; exit 1; }; make install >/dev/null 2>&1; \
    # The wheel names its UCX libraries lib<name>-<hash>.so.0.0.0 and NIXL asks for them by those names.
    L="$(python3 -c 'import nixl_cu13, os; print(os.path.dirname(nixl_cu13.__file__))').libs"; \
    for n in ucp uct ucs ucm; do old=$(ls "$L"/lib$n-*.so.0.0.0); cp /opt/ucx-new/lib/lib$n.so.0.0.0 "$old"; ln -sf "$(basename "$old")" "$L/lib$n.so.0"; done; \
    rm -f "$L"/ucx/*; cp -a /opt/ucx-new/lib/ucx/*.so* "$L/ucx/"; ls -la "$L" "$L/ucx"; \
    rm -rf /tmp/ucx /var/lib/apt/lists/*
# Fail the build if NIXL would still load the wheel's UCX 1.23.
RUN python3 -c "import ctypes, glob, nixl_cu13, os; p = glob.glob(os.path.dirname(nixl_cu13.__file__) + '.libs/libucp-*.so.0.0.0')[0]; f = ctypes.CDLL(p).ucp_get_version_string; f.restype = ctypes.c_char_p; v = f().decode(); print('libucp', p, v); assert not v.startswith('1.23'), v"
USER 1000
