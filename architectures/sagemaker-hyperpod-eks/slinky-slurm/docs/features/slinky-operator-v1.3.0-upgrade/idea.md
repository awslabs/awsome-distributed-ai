---
id: slinky-operator-v1.3.0-upgrade
name: Slinky Slurm Operator v1.3.0 Upgrade
type: Enhancement
priority: P1
effort: Medium
impact: High
created: 2026-12-15
---

# Slinky Slurm Operator v1.3.0 Upgrade

## Problem Statement

The sample pins `slurm-operator` and the `slurm` chart to v1.0.1, three minor
releases behind upstream v1.3.0 (released 2026-11-19). A customer deploying
Slinky on HyperPod EKS today would get an operator that is outside the latest
patch stream, and the Slurm control plane would be 25.11 while upstream
defaults are now 26.05.

Upgrading is not a simple version bump. Between v1.0.1 and v1.3.0 the
operator and chart changed several defaults this sample relies on.

## Breaking Changes That Affect This Sample

| # | Upstream change (version) | Impact on the sample |
|---|---------------------------|----------------------|
| 1 | Compatibility matrix starts at Kubernetes 1.35 | Sample defaults to 1.34 |
| 2 | NodeSet `partition.enabled` defaults to `false` (v1.1.0) | `slinky` partition disappears |
| 3 | Default `all` partition removed (v1.2.0) | No default partition; `srun`/`sbatch` without `-p` fails |
| 4 | Default `slurm.conf` pruned (v1.2.0): `GresTypes=gpu`, `ReturnToService=2`, `ProctrackType=proctrack/cgroup`, `TaskPlugin=task/affinity,task/cgroup`, `PrologFlags=Contain`, `SlurmctldParameters=enable_stepmgr` | GPU GRES no longer valid without `GresTypes=gpu`; nodes no longer auto-return; no cgroup process tracking |
| 5 | `AccountingStorageTRES=gres/gpu` and `JobAcctGatherType=jobacct_gather/cgroup` no longer set | GPU usage not tracked in `sacct` |
| 6 | LoginSet `extraSshdConfig` deprecated (v1.3.0) | Must move to a ConfigMap mounted under `/etc/ssh/sshd_config.d/` |
| 7 | Default images moved to `26.05-ubuntu26.04` (v1.2.0) | `dlc-slurmd` built on `slurmd:26.05.6-ubuntu24.04` would run an older slurmd than slurmctld |
| 8 | Default NodeSet/LoginSet entries removed; `nodesetDefaults`/`loginsetDefaults` introduced (v1.2.0) | Sample already defines its own `slinky` entries — no change needed, but verify |

Items 1, 2/3, 6 and 7 were in the initial assessment. Items 4 and 5 were found
while diffing `internal/builder/controller_config.go` between v1.0.1 and
v1.3.0 (commit `3e828eae`, "prune all non-required Slurm config options").

## Proposed Solution

1. Kubernetes 1.35 in `params.json`, `custom.tfvars` and test fixtures.
2. `SLURM_OPERATOR_VERSION` / `SLURM_CHART_VERSION` to `1.3.0` in `install.sh`.
3. `slurm-values.yaml.template`:
   - `nodesets.slinky.partition.enabled: true` with `Default: "YES"` so jobs
     land in `slinky` without `-p`.
   - Restore the pruned settings via `controller.extraConfMap`
     (`GresTypes`, `ReturnToService`, cgroup proctrack/task plugins,
     `PrologFlags`, `AccountingStorageTRES`, `JobAcctGatherType`).
   - Replace `extraSshdConfig` with an `extraObjects` ConfigMap mounted at
     `/etc/ssh/sshd_config.d/` on the LoginSet.
   - Pin controller / restapi / accounting / login images to the same
     `26.05.x-ubuntu24.04` patch as the slurmd base.
4. `dlc-slurmd.Dockerfile`: base on `slurmd:26.05.x-ubuntu24.04` (stays on
   Ubuntu 24.04 to remain glibc-forward-compatible with the DLC stage).
5. Update default image tag in `setup.sh`, `codebuild.tf`,
   `codebuild-stack.yaml`, `buildspec.yml`, docs and skills.
6. Update bats tests and fixtures; deploy and validate a test cluster.

## Infrastructure Assessment

No AWS infrastructure changes are expected beyond the Kubernetes version
parameter:

- HyperPod EKS supports Kubernetes 1.31–1.37.
- The HyperPod CFN template's `KubernetesVersion` is a free-form `String`
  (no `AllowedValues`), so `1.35` is accepted.
- The Terraform `kubernetes_version` variable is a free-form string passed
  to `aws_eks_cluster.version`; EKS add-ons in the module do not pin
  versions.
- To be confirmed during deploy: EBS CSI addon, LB Controller chart 1.11.0,
  cert-manager 1.19.2, MariaDB operator 25.10.4 all run on 1.35.

## Success Criteria

- [ ] `helm template` of chart 1.3.0 with the generated values renders cleanly
- [ ] All bats tests pass
- [ ] Test cluster on Kubernetes 1.35 deploys end to end via `deploy.sh` +
      `install.sh`
- [ ] `sinfo` shows a default `slinky*` partition with all nodes `idle`
- [ ] `sinfo --version` on login and `slurmd -V` on compute both report 26.05.x
- [ ] `srun --gres=gpu:1 nvidia-smi` succeeds; `sacct` shows `gres/gpu` TRES
- [ ] SSH to login node via NLB works with key auth only
- [ ] FSDP sbatch runs on g5 profile
