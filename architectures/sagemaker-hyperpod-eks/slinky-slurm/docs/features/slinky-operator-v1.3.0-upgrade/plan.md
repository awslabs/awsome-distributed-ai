---
id: slinky-operator-v1.3.0-upgrade
status: in-progress
started: 2026-12-15
---

# Slinky Slurm Operator v1.3.0 Upgrade — Plan

## Version Matrix

| Component | Before | After |
|-----------|--------|-------|
| `slurm-operator` chart | 1.0.1 | 1.3.0 |
| `slurm` chart | 1.0.1 | 1.3.0 |
| Kubernetes (EKS) | 1.34 | 1.35 |
| Slurm (all components) | 25.11 (chart default) / 25.11.1 (slurmd) | 26.05.6 |
| slurmd base image | `slurmd:26.05.6-ubuntu24.04` | `slurmd:26.05.6-ubuntu24.04` |
| `dlc-slurmd` default tag | `26.05.6-ubuntu24.04` | `26.05.6-ubuntu24.04` |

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

### End-to-end validation (ml.g5.8xlarge, 4 nodes, us-west-2)

- [ ] 13. `deploy.sh --infra cfn` on Kubernetes 1.35
- [ ] 14. `install.sh` (CodeBuild image build + Helm installs)
- [ ] 15. Validate: pods healthy, `sinfo`, versions, GRES, sacct TRES, SSH,
      FSx mount, `srun nvidia-smi`, FSDP sbatch
- [ ] 16. `destroy.sh`; write `shipped.md`

## Design Notes

### Why restore pruned `slurm.conf` options

Upstream pruned them to be un-opinionated. This sample *is* opinionated: it
runs GPU training. Without `GresTypes=gpu`, the NodeSet's `Gres=gpu:a10g:1`
is rejected by slurmctld; without `ReturnToService=2`, a node that restarts
(e.g. HyperPod auto-repair) stays DOWN; without cgroup task/proctrack, GPU
device isolation between jobs is lost.

### Why the sshd drop-in instead of `extraSshdConfig`

`extraSshdConfig` still works in v1.3.0 but is deprecated. The operator's
generated `sshd_config` starts with `Include /etc/ssh/sshd_config.d/*.conf`,
and sshd uses the first value per keyword, so a drop-in also wins over
operator settings. The ConfigMap is created via the chart's new
`extraObjects` so it is lifecycle-managed with the Helm release.
`AuthorizedKeysFile` and `Port 22` are defaults and dropped from the config.

### Upgrade path for existing v1.0.1 clusters

Out of scope for automated handling; document in README: upgrade CRDs,
operator, then the slurm chart with the new values. Slurm supports upgrading
slurmdbd/slurmctld 25.11 → 26.05 (within the two-release window).
