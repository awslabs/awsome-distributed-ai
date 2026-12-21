#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
# Install the lab on an AWS PCS cluster: on the login node and on the two GPU nodes of the lab's partition.
# Run it as ubuntu on the login node, from a checkout of this repository:
#   bash setup.sh
# AIM344_PARTITION names the partition (default gpu). AIM344_NODE_WAIT_SECONDS bounds the wait for its nodes
# (default 1800).
# The script runs git in its checkout: it installs the lab's tracked files at the checked-out commit, and it fetches
# the health suite commit of pins.env into the checkout. ubuntu must therefore own the checkout and be able to write
# to it.
# Every step can run again, so after a failure fix the cause and run setup.sh again.
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
partition=${AIM344_PARTITION:-gpu}
stage=/fsx/aim344
lab=/opt/aim344/device-recovery/companion
SLURM_BIN=$(dirname "$(command -v salloc)")
# The lab's files, the health suite archive and the image build of this run. Removed when the script ends. A removal
# that fails must not change the exit status, which the caller reads.
work=$(mktemp -d "${TMPDIR:-/var/tmp}/aim344-setup.XXXXXX")
trap 'rm -rf "$work" || true' EXIT

# Slurm shows a node idle while its first boot is still running, so each node answers for itself:
# 0 when its first boot finished and /fsx is mounted, 3 when it also waits for a reboot.
node_is_prepared() {
    [[ $(sinfo -h -N -n "$1" -o '%t') == idle ]] || return 1
    # shellcheck disable=SC2016
    timeout 120 srun --partition="$partition" --nodelist="$1" --nodes=1 --ntasks=1 --time=00:02:00 bash -c '
      ls /etc/amazon/pcs/.boot-complete-* > /dev/null 2>&1 || exit 1
      [[ $(findmnt -n -o FSTYPE -T /fsx) == lustre ]] || exit 1
      [[ ! -e /var/run/reboot-required ]] || exit 3' < /dev/null
}

# Print lab.env for the pair TARGET PEER. The target's values: GPU and CPU counts from Slurm, the EFA device the
# stand-in uses (and Incident 6 resets), and the interface of the default route for NCCL's socket setup.
print_lab_env() {
    local target=$1 peer=$2 efa_count efa_device management target_info gpus cpus
    # shellcheck disable=SC2016
    read -r efa_count efa_device management < <(srun --partition="$partition" --nodelist="$target" --nodes=1 --ntasks=1 bash -c '
      echo "$(ls /sys/class/infiniband | wc -l) $(ls /sys/class/infiniband | tail -n 1) $(ip -4 route show default | awk "NR == 1 {print \$5}")"' < /dev/null)
    target_info=$(scontrol show node "$target" -o)
    gpus=$(sed -En 's/.* Gres=gpu(:[^:,( ]+)?:([0-9]+).*/\2/p' <<< "$target_info")
    cpus=$(sed -n 's/.* CPUTot=\([0-9]*\).*/\1/p' <<< "$target_info")
    cat <<LAB_ENV
export LAB_DIR=$lab
export PARTITION=$partition GPUS_PER_NODE=$gpus CPUS_PER_RANK=$((cpus / gpus)) MEMORY_PER_NODE=0
export AIM344_TARGET_NODE=$target AIM344_PEER_NODE=$peer AIM344_EFA_DEVICE=$efa_device
export AIM344_SLURM_BIN=$SLURM_BIN
export NCCL_ENROOT_IMAGE=/opt/aim344/nccl-baseline.sqsh NCCL_CONTAINER=/opt/aim344/nccl-baseline.sqsh
export TORCH_IMAGE=/opt/aim344/aim344.sqsh CHECKPOINT_DIR=/run/aim344-checkpoints
export AIM344_SUITE_ENTRY=/opt/aim344-healthcheck/validation/gpu-cluster-healthcheck/gpu-healthcheck.sh
export AIM344_EXPECTED_EFA_DEVICES=$efa_count HEALTHCHECK_EXPECTED_EFA_COUNT=$efa_count
export NCCL_SOCKET_IFNAME==$management NCCL_PROTO=Simple FI_EFA_USE_HUGE_PAGE=0
LAB_ENV
}

echo "== the lab's files and the health suite, from this checkout"
checkout=$(git -C "$source_dir" rev-parse --show-toplevel)
mkdir "$work/companion"
# Run in the lab directory, git archive packs that directory alone: its tracked files at the checked-out commit.
git -C "$source_dir" -c tar.umask=0022 archive HEAD | tar -x -C "$work/companion"
# The health suite commit of pins.env can be outside the history that the checkout holds, so fetch it by its ID.
# A shallow checkout takes that commit alone; a full one must not become shallow.
HEALTHCHECK_COMMIT=$(sed -n 's/^HEALTHCHECK_COMMIT=//p' "$work/companion/pins.env")
depth=()
[[ $(git -C "$checkout" rev-parse --is-shallow-repository) == false ]] || depth=(--depth=1)
git -C "$checkout" fetch -q --no-tags "${depth[@]}" https://github.com/awslabs/awsome-distributed-ai.git \
    "$HEALTHCHECK_COMMIT"
git -C "$checkout" -c tar.umask=0022 archive "$HEALTHCHECK_COMMIT" validation/gpu-cluster-healthcheck |
    gzip > "$work/healthcheck-pinned.tgz"

echo "== wait for both GPU nodes"
deadline=$((SECONDS + ${AIM344_NODE_WAIT_SECONDS:-1800})) rebooted=''
while :; do
    waiting=
    mapfile -t NODES < <(sinfo -h -p "$partition" -N -o '%N' | sort -u)
    [[ ${#NODES[@]} -eq 2 ]] || waiting='Expected exactly two nodes in the lab partition.'
    for node in "${NODES[@]}"; do
        rc=0; node_is_prepared "$node" || rc=$?
        [[ $rc != 0 ]] || continue
        waiting="$node is not ready (idle, first boot finished, /fsx mounted)."
        if [[ $rc == 3 && $rebooted != *" $node "* ]]; then
            sudo "$SLURM_BIN/scontrol" reboot ASAP nextstate=RESUME "$node"
            rebooted+=" $node "
        fi
    done
    [[ -n $waiting ]] || break
    (( SECONDS < deadline )) || { echo "$waiting" >&2; exit 2; }
    sleep 30
done
TARGET=${NODES[0]} PEER=${NODES[1]}

echo "== build both images on the login node"
sudo install -d -o "$USER" "$stage"
if [[ ! -s $stage/aim344.sqsh || ! -s $stage/nccl-baseline.sqsh ]]; then
    # Docker and Enroot get directories of this run, so the build depends on nothing in the login account's Docker
    # configuration or Enroot directories. A subshell, so the jobs that setup.sh starts later do not inherit them.
    (
        export DOCKER_CONFIG=$work/docker ENROOT_CACHE_PATH=$work/enroot-cache
        export ENROOT_DATA_PATH=$work/enroot-data ENROOT_RUNTIME_PATH=$work/enroot-runtime
        mkdir "$DOCKER_CONFIG" "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
        for name in nccl-baseline aim344; do
            # The build context is the lab's tracked files, which the aim344 target copies into the image.
            docker build --target "$name" --iidfile "$work/$name.iid" "$work/companion"
            # Use the fast zstd setting for the large CUDA layers.
            ENROOT_SQUASH_OPTIONS='-comp zstd -Xcompression-level 1 -b 1M' \
                enroot import -o "$work/$name.sqsh" "dockerd://$(< "$work/$name.iid")"
        done
    )
    cp "$work"/{aim344,nccl-baseline}.sqsh "$stage/"
fi
sudo install -d /opt/aim344/device-recovery
sudo rm -rf "$lab"
sudo cp -r "$work/companion" "$lab"
# check5.sh starts the health suite in the allocation shell, which is on the login node.
sudo install -d /opt/aim344-healthcheck
sudo tar -xzf "$work/healthcheck-pinned.tgz" --no-same-owner -C /opt/aim344-healthcheck

echo "== lab.env"
print_lab_env "$TARGET" "$PEER" > "$work/lab.env"
sudo install -m 0644 "$work/lab.env" "$lab/lab.env"
# The nodes get the lab with its lab.env, so the Prolog that setup-node.sh installs finds the EFA count.
tar -cf "$stage/node-source.tar" -C /opt/aim344/device-recovery companion -C "$work" healthcheck-pinned.tgz

echo "== both GPU nodes: images, lab, health suite, Prolog and checkpoint tmpfs"
srun --partition="$partition" --nodes=2 --ntasks=2 --ntasks-per-node=1 --exclusive --time=00:30:00 sudo bash -c '
  set -euo pipefail
  install -d /opt/aim344/device-recovery
  # Mode 0644 whatever umask the import ran under: the jobs read the images as the participant.
  install -m 0644 /fsx/aim344/aim344.sqsh /fsx/aim344/nccl-baseline.sqsh /opt/aim344/
  rm -rf /opt/aim344/device-recovery/companion
  tar -xf /fsx/aim344/node-source.tar --no-same-owner -C /opt/aim344/device-recovery
  mv /opt/aim344/device-recovery/healthcheck-pinned.tgz /opt/aim344/
  bash /opt/aim344/device-recovery/companion/setup-node.sh ubuntu /opt/aim344/healthcheck-pinned.tgz
  # Read both images once, so that the first container start does not read them from the volume.
  cat /opt/aim344/*.sqsh > /dev/null' < /dev/null

grep -qF '# AIM344 login profile' "$HOME/.bashrc" 2>/dev/null ||
    echo "[ -r $lab/profile.sh ] && . $lab/profile.sh  # AIM344 login profile" >> "$HOME/.bashrc"
# shellcheck source=/dev/null
source "$lab/lab.env"
echo "target=$AIM344_TARGET_NODE peer=$AIM344_PEER_NODE efa=$AIM344_EFA_DEVICE"

echo "== pre-session Check 6 on the target, and the healthy jobs on the pair"
export PATH=/opt/amazon/efa/bin:$PATH
mkdir -p "$HOME/aim344-results"
[[ -s $HOME/aim344-results/pre-session-check6.txt ]] ||
    bash "$lab/lab.sh" collect 6 | tee "$HOME/aim344-results/pre-session-check6.txt"
# shellcheck disable=SC2153  # PARTITION and the other upper-case names are lab.env's
salloc --job-name=aim344-setup --exclusive --partition="$PARTITION" --nodes=2 --gres="gpu:$GPUS_PER_NODE" \
    --ntasks-per-node=1 --cpus-per-task="$((GPUS_PER_NODE * CPUS_PER_RANK))" --mem="$MEMORY_PER_NODE" \
    bash "$lab/job.sh" run < /dev/null
echo "The lab is ready. Open a new shell to load the lab environment."
