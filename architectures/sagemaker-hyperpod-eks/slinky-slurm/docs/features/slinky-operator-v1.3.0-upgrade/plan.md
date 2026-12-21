---
id: slinky-operator-v1.3.0-upgrade
status: done
started: 2026-12-15
completed: 2026-12-15
---

# Slinky Slurm Operator v1.3.0 Upgrade — Plan

## Version Matrix

| Component | Before | After |
|-----------|--------|-------|
| `slurm-operator` chart | 1.0.1 | 1.3.0 |
| `slurm` chart | 1.0.1 | 1.3.0 |
| Kubernetes (EKS) | 1.34 | 1.35 |
| Slurm (all components) | 25.11 (chart default) / 25.11.1 (slurmd) | 26.05.6 |
| slurmd base image | `slurmd:25.11.1-ubuntu24.04` | `slurmd:26.05.6-ubuntu24.04` |
| `dlc-slurmd` default tag | `25.11.1-ubuntu24.04` | `26.05.6-ubuntu24.04` |

All Slurm components are pinned to the same `26.05.6-ubuntu24.04` patch tag
rather than the chart's floating `26.05-ubuntu26.04`, so the controller, login,
REST API, accounting and compute nodes run an identical Slurm build. Ubuntu
24.04 is kept because the DLC stage is Ubuntu 22.04 and glibc compatibility is
only forward (see `dlc-slurmd.Dockerfile`).

## Steps

### Infrastructure

- [x] 1. `params.json`: `KubernetesVersion` → `1.35`
- [x] 2. `custom.tfvars`: `kubernetes_version` → `"1.35"`
- [x] 3. Verify CFN template / TF module accept 1.35 without other changes
      (static check done: both are free-form strings, no `AllowedValues`)

### Helm / install

- [x] 4. `install.sh`: `SLURM_OPERATOR_VERSION` / `SLURM_CHART_VERSION` → `1.3.0`
- [x] 5. `slurm-values.yaml.template`:
  - [x] 5a. Header chart version + image tag example
  - [x] 5b. `controller.extraConfMap` restoring pruned defaults:
        `GresTypes=gpu`, `ReturnToService=2`, `ProctrackType=proctrack/cgroup`,
        `TaskPlugin=task/affinity,task/cgroup`, `PrologFlags=Contain`,
        `AccountingStorageTRES=gres/gpu`, `JobAcctGatherType=jobacct_gather/cgroup`
  - [x] 5c. Pin `slurmctld`, `reconfigure`, `slurmrestd`, `slurmdbd`, `login`
        images to `26.05.6-ubuntu24.04`
  - [x] 5d. `nodesets.slinky.partition.enabled: true`, `configMap` with
        `Default: "YES"`, `State: UP`, `MaxTime: UNLIMITED`
  - [x] 5e. Remove `loginsets.slinky.extraSshdConfig`; add `extraObjects`
        ConfigMap `slurm-login-sshd-config` with `10-slinky.conf`; mount at
        `/etc/ssh/sshd_config.d/10-slinky.conf` via `subPath`
- [x] 6. `helm template` with chart 1.3.0 renders; inspect LoginSet/NodeSet/
      Controller CRs

### Image

- [x] 7. `dlc-slurmd.Dockerfile`: `FROM ghcr.io/slinkyproject/slurmd:26.05.6-ubuntu24.04`
- [x] 8. Default tag → `26.05.6-ubuntu24.04` in `setup.sh`, `codebuild.tf`,
      `codebuild-stack.yaml`, `buildspec.yml`

### Docs, skills, tests

- [x] 9. `README.md`, `Docker-Build-README.md`, `AGENTS.md`, `.opencode/skills/*`:
      versions, expected `sinfo` output (single `slinky*` partition)
- [x] 10. `tests/fixtures/*` byte-identical with root files; update tag
      literals in `tests/test_deploy.bats` / `tests/test_setup.bats`
- [x] 11. Add bats assertions: version constants = 1.3.0, template has
      `partition.enabled: true`, no `extraSshdConfig`, `GresTypes`
- [x] 12. `bats tests/` all pass; `bash -n` on scripts; markdownlint

### Cluster-scoped IAM names (added during e2e prep)

- [x] 12a. `lib/deploy_helpers.sh`: add `resolve_iam_names <eks_cluster_name> <region>`
      deriving `AmazonEKS_LB_Controller_Role_<cluster>-<region>`,
      `AWSLoadBalancerControllerIAMPolicy_<cluster>-<region>` and
      `AmazonEKS_EBS_CSI_DriverRole_<cluster>-<region>` (IAM-safe chars; roles
      ≤64 chars, policy ≤128; region added in review so one cluster name in
      two regions does not collide)
- [x] 12b. `install.sh` / `destroy.sh`: source helpers and use the derived
      names; `destroy.sh` skips IAM cleanup when `EKS_CLUSTER_NAME` is unset
- [x] 12c. bats: unit tests for `resolve_iam_names`, assert no hardcoded names

Rationale: the test account already had in-use
`*_slinky` roles from another Slinky deployment in us-east-1. IAM is global,
so the fixed names meant `install.sh` silently reused another cluster's role
(whose inline policy is scoped to that cluster's region and EKS ARN, so EBS
attach would fail) and `destroy.sh` would have deleted it.

- [x] 12d. `codebuild.tf` / `codebuild-stack.yaml`: CodeBuild IAM role is
      `<repo>-codebuild-role-<region>` (a `dlc-slurmd-codebuild-role` from a
      us-east-1 deployment already existed, so a second region failed with
      `EntityAlreadyExists`)

### End-to-end validation (Terraform, ap-northeast-1, 2x ml.g5.8xlarge in apne1-az1)

First attempt in ap-southeast-3 stopped at `terraform plan` (nothing created):
the shared `hyperpod-eks-tf` module builds the Grafana provider URL from a
workspace endpoint that is null in regions without Amazon Managed Grafana.
Fixing that is a shared-module change and out of scope; test moved to a
Grafana-supported region. 2 GPU nodes are needed to exercise multi-node
`srun`/NCCL over EFA (`ml.g5.8xlarge` is the smallest g5 with EFA).

- [x] 13. `deploy.sh --infra tf --region ap-northeast-1 --az-id apne1-az1
      --instance-type ml.g5.8xlarge --instance-count 2`
  - Apply blocker in the shared module (fixed in a **separate PR**, not on
    this branch): the HyperPod observability add-on rejected
    `metricsProvider.customMetrics` and top-level `logging`; the add-on
    schema uses `metricsProvider.clusterMetrics` and `metricsProvider.logging`.
    Branch `fix/hyperpod-eks-tf-observability-addon-schema`. Applied to the
    test cluster as an uncommitted working-tree change only.
  - Local-environment issue (no repo change): the module's local Helm chart
    clone had no local `main` branch, so its `git_cleanup` step
    (`git checkout main`) failed after the chart was installed; created it
    from `origin/main`.
- [x] 14. `install.sh` (CodeBuild image build + Helm installs)
- [x] 15. Validate EFA on the rebuilt image: `vpc.amazonaws.com/efa` allocated to
      slurmd pods, `fi_info -p efa` in a slurmd pod, and the multi-node NCCL log
      shows the OFI plugin with the `efa` provider (not `NET/Socket`)
- [x] 15a. Validate: pods healthy, `sinfo`, versions, GRES, sacct TRES, SSH,
      FSx mount, `srun nvidia-smi`, FSDP sbatch
- [x] 16. `destroy.sh`; write `shipped.md`

## Design Notes

### Why restore pruned `slurm.conf` options

Upstream pruned them to be un-opinionated. This sample *is* opinionated: it
runs GPU training. Without `GresTypes=gpu`, the NodeSet's `Gres=gpu:a10g:1`
is rejected by slurmctld; without `ReturnToService=2`, a node that restarts
(e.g. HyperPod auto-repair) stays DOWN; without cgroup proctrack/task plugins,
job processes are not tracked or CPU/memory-bound per job.

Note: these plugins alone do **not** isolate GPUs between jobs. The
operator-generated `cgroup.conf` (unchanged since v1.0.1) sets only
`CgroupPlugin=cgroup/v2` and `IgnoreSystemd=yes`, so `ConstrainDevices=no`.
Verified on the test cluster: a job without `--gres` still sees
`/dev/nvidia0`. With one GPU per slurmd pod this has no practical effect;
on multi-GPU pods, jobs that don't request GPUs can see all of the pod's
GPUs. Device constraint is a separate change, out of scope here.

### Why the sshd drop-in instead of `extraSshdConfig`

`extraSshdConfig` still works in v1.3.0 but is deprecated. The login image's
`/etc/ssh/sshd_config` starts with `Include /etc/ssh/sshd_config.d/*.conf`
(the operator only mounts its own `sshd_config` when `extraSshdConfig` is
set), and sshd uses the first value per keyword, so the drop-in wins. The ConfigMap is created via the chart's new
`extraObjects` so it is lifecycle-managed with the Helm release.
`AuthorizedKeysFile` and `Port 22` are defaults and dropped from the config.

### Upgrade path for existing v1.0.1 clusters

Out of scope for automated handling; documented in `shipped.md` (not via
`install.sh`; follow the chart's UPGRADE.md, including keeping the JWT key):
upgrade CRDs, operator, then the slurm chart with the new values. Slurm supports upgrading
slurmdbd/slurmctld 25.11 → 26.05 (within the two-release window).
