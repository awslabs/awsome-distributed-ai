---
id: slinky-operator-v1.3.0-upgrade
status: shipped
started: 2026-12-15
completed: 2026-12-15
shipped: 2026-12-15
---

# Shipped: Slinky Slurm Operator v1.3.0 Upgrade

## Summary

Upgraded the sample from Slinky `slurm-operator` and `slurm` chart v1.0.1 to
v1.3.0, Kubernetes 1.34 to 1.35, and Slurm 25.11 to 26.05.6 on every
component. Chart v1.1.0–v1.2.0 removed defaults the sample depended on
(per-NodeSet and `all` partitions, GPU and cgroup settings in `slurm.conf`),
so the values template now sets them explicitly. Validated end to end on a
2-node GPU HyperPod EKS cluster deployed with Terraform.

## What Changed

### Upgrade

- `install.sh`: `SLURM_OPERATOR_VERSION` / `SLURM_CHART_VERSION` 1.0.1 → 1.3.0.
- `params.json`, `custom.tfvars`: Kubernetes 1.34 → 1.35 (minimum in the
  v1.3.0 compatibility matrix).
- `dlc-slurmd.Dockerfile`: base `slurmd:25.11.1-ubuntu24.04` →
  `slurmd:26.05.6-ubuntu24.04`; default image tag updated in `setup.sh`,
  `codebuild.tf`, `codebuild-stack.yaml`, `buildspec.yml`, docs and skills.
- `slurm-values.yaml.template`:
  - controller, login, REST API and accounting images pinned to the same
    `26.05.6-ubuntu24.04` tag as slurmd (chart default is `26.05-ubuntu26.04`);
  - `nodesets.slinky.partition.enabled: true` with `Default=YES`;
  - `controller.extraConfMap` restores options pruned in chart v1.2.0:
    `GresTypes=gpu`, `ReturnToService=2`, `ProctrackType=proctrack/cgroup`,
    `TaskPlugin=task/affinity,task/cgroup`, `PrologFlags=Contain`,
    `AccountingStorageTRES=gres/gpu`, `JobAcctGatherType=jobacct_gather/cgroup`;
  - deprecated `extraSshdConfig` replaced by an `extraObjects` ConfigMap
    mounted at `/etc/ssh/sshd_config.d/10-slinky.conf` (key-only auth,
    `PermitRootLogin prohibit-password`, `ClientAliveInterval 60` for the
    NLB's 350 s idle timeout).
- README: new versions; expected `sinfo` shows a single `slinky*` partition.

### Fixes found during validation and review

All are part of [#1411](https://github.com/awslabs/awsome-distributed-ai/pull/1411).

| Area | Fix |
|------|-----|
| IAM names | `install.sh` / `destroy.sh` derive the LB Controller and EBS CSI role and policy names from the EKS cluster name and region (`resolve_iam_names`). The fixed `*_slinky` names collided with another live Slinky deployment in the same account, and the cluster name alone still collides across regions; `destroy.sh` would have deleted the other cluster's roles. Names longer than the IAM limit are truncated with a checksum suffix so they stay distinct. |
| CodeBuild IAM | The CodeBuild IAM role is `<repo>-codebuild-role-<region>`, since IAM names are account-wide. A second region failed with `EntityAlreadyExists`. |
| Executable bits | `install.sh`, `setup.sh`, `destroy.sh` committed as `100755`. They were `100644`, so the README's `./install.sh` failed on a fresh clone. |
| Login NLB lookup | Uses the Service name. Chart v1.2+ labels it `instance=slurm-login-slinky`, so the old `instance=slurm` selector matched nothing and the README SSH command was empty. |
| Login NLB creation | NLB annotations and `loadBalancerClass: service.k8s.aws/nlb` are set in the LoginSet values instead of patched in after install. The patch made the LB Controller replace an internal NLB (so `install.sh` printed a hostname that stopped resolving), and the operator then failed every reconcile because the webhook-set `loadBalancerClass` cannot change. `setup.sh` now substitutes the source IP; rerunning `install.sh` no longer refreshes it (use `helm upgrade`). |
| NodeSet CRD cleanup | `install.sh` only deletes `nodesets.slinky.slurm.net` when it lacks `v1beta1` (pre-1.0). It used to delete it on every run, removing all NodeSets and workers on an installed cluster. |
| S3 bucket names | On the CloudFormation path `deploy.sh` appends the account ID and region to `ResourceNamePrefix` (the HyperPod template names its buckets `<prefix>-bucket` / `<prefix>-logs`, and S3 names are global) and records it in `env_vars.sh` for `setup.sh`'s FSx lookup. Existing stacks keep the prefix they were created with. |
| `destroy.sh` | `--cluster-name` for bring-your-own-cluster installs and `--skip-iam`; skipping IAM no longer hides the preserved S3 bucket message. |
| `enable_stepmgr` | Restored in `SlurmctldParameters`; v1.0.1 set it and chart v1.2.0 dropped it. |

All have bats coverage; the suite is 197 tests, all passing.

### Separate PRs (shared code, kept off this branch)

- [#1408](https://github.com/awslabs/awsome-distributed-ai/pull/1408):
  `hyperpod-eks-tf` observability add-on config. The add-on schema
  (v1.1.0–v1.5.0) rejects `metricsProvider.customMetrics` and top-level
  `logging`, so `terraform apply` fails whenever observability is enabled.
- [#1410](https://github.com/awslabs/awsome-distributed-ai/pull/1410):
  `examples/training/fsdp`. Meta-device weights were never initialized
  (loss pinned at `ln(vocab)` = 10.82837), and checkpoint resume always
  failed (`model state_dict is empty`). Both came from the FSDP2 port (#951).

## Validation

**Environment:** SageMaker HyperPod (EKS), Terraform
(`deploy.sh --infra tf`), `ap-northeast-1` / `apne1-az1`, Kubernetes
1.35.2, 2× `ml.g5.8xlarge` (1× A10G, 1 EFA each) + 2× `ml.m5.4xlarge`,
observability (AMP + AMG) enabled.

| Check | Result |
|-------|--------|
| Image build (CodeBuild, Terraform path) | `dlc-slurmd:26.05.6-ubuntu24.04`, SUCCEEDED |
| Operator / cluster pods | `slurm-operator` 1.3.0, controller, accounting, restapi, login, 2 workers all Running |
| Slurm version | `slurm 26.05.6` on controller, login and both slurmd |
| Partition | `slinky* up infinite 2 idle slinky-[0-1]`; `Default=YES` |
| Rendered `slurm.conf` | all 7 restored options present; `scontrol show config` reflects them |
| GRES | `gpu:a10g:1` on both nodes; `srun -N2 --gres=gpu:1 nvidia-smi` → A10G each |
| GPU accounting | `sacct` AllocTRES shows `gres/gpu=2` for 2-node jobs |
| SSH via NLB | key login OK; password auth `Permission denied (publickey)`; `sshd -T` shows drop-in values |
| FSx for Lustre | `/fsx` 1.2T mounted on login and workers |
| EFA | `vpc.amazonaws.com/efa=1` per node; `fi_info -p efa` in both pods; NCCL `Selected Provider is efa`, channels `via NET/Libfabric` |
| NCCL all-reduce, 2 nodes | 256 MiB, correct result, 3.0 GB/s bus bandwidth |
| FSDP llama2_7b sbatch, 2 nodes | 23.0k tokens/s; with #1410, loss 10.97 → 6.10 (validation, step 499), checkpoints every 100 steps |
| Requeue / resume | job cancelled at step 284; resubmitted job loaded `llama_v2-200steps` and continued at batch 200 with the same LR schedule (with #1410) |
| `ReturnToService=2` | Checked in review: after `state=down`, killing slurmd inside the running pod (container restart) returned the node to `idle` 2 s after slurmd registered, with no admin action. Deleting the worker pod does not test this setting: the operator drains the node and resumes it itself. |
| Observability | add-on ACTIVE (with #1408); AMP has `DCGM_FI_DEV_GPU_UTIL` for both slurmd pods (peak 100%) and EFA tx counters (~681 GB per node during runs); AMG workspace with 5 dashboards |

### Review-fix validation (CloudFormation)

**Environment:** SageMaker HyperPod (EKS), CloudFormation
(`deploy.sh --infra cfn`), `ap-northeast-1` / `apne1-az1`, Kubernetes
1.35.2, 2× `ml.g6e.16xlarge` (1× L40S, 1 EFA each) + 2× `ml.m5.4xlarge`.

| Check | Result |
|-------|--------|
| `ResourceNamePrefix` | `slinky-hp-eks-<account>-ap-northeast-1`; both S3 buckets, FSx Name tag and EKS cluster carry it; recorded in `env_vars.sh`; `setup.sh` found FSx by it |
| Image build (CodeBuild, CloudFormation) | `dlc-slurmd:26.05.6-ubuntu24.04` SUCCEEDED |
| IAM names | Cluster name is now long enough to exercise truncation: roles `…_slinky-hp-eks-<account>-<checksum>` (≤64), policy keeps the full `<cluster>-<region>` suffix |
| Login NLB | One NLB, created internet-facing with `loadBalancerClass: service.k8s.aws/nlb`; the hostname `install.sh` printed is the one SSH used; 0 operator `loadBalancerClass` / `Failed "Service"` errors |
| Cluster | `slinky* up infinite 2 idle slinky-[0-1]`; `srun -N2 --gres=gpu:1 nvidia-smi -L` shows an L40S on each; `/fsx` 1.2T mounted |
| `slurm.conf` | `SlurmctldParameters = enable_configless,enable_stepmgr,reconfig_on_restart`; `GresTypes = gpu`; `ReturnToService = 2` |
| sshd | key login OK; password: `Permission denied (publickey)` |
| `install.sh --skip-setup` rerun | exit 0; NodeSet CRD (`v1beta1`), NodeSet and both worker pods kept (ages unchanged) |
| `destroy.sh` | stack deleted; the three cluster-scoped IAM resources deleted; pre-existing `*_slinky` roles untouched; ECR repo and build bucket preserved |

## Known Limitations

- **GPU device isolation.** The operator-generated `cgroup.conf` sets only
  `CgroupPlugin=cgroup/v2` and `IgnoreSystemd=yes` (unchanged since v1.0.1),
  so `ConstrainDevices=no`. A job without `--gres` still sees
  `/dev/nvidia0`. With one GPU per slurmd pod this has no practical effect.
- **sssd restarts** in login and slurmd pods (`No domains configured`) are
  harmless supervisord noise without LDAP; unchanged from v1.0.1 behavior.
- **NCCL interface.** The base image's `/etc/nccl.conf` sets
  `NCCL_SOCKET_IFNAME=^docker0`, which lets NCCL bootstrap on `lo` and fail
  across nodes. The sample's sbatch scripts override it
  (`NCCL_SOCKET_IFNAME=eth0` for g5, `^lo` for p5); custom jobs must do the
  same.
- **p5 profile** not validated (no capacity); unchanged from earlier releases.
- **Regions without Amazon Managed Grafana** (e.g. ap-southeast-3): the
  shared Terraform module's Grafana provider fails at plan time. This is a
  shared-module issue, out of scope here; set `create_observability_module =
  false` there.

## Upgrading an Existing v1.0.1 Cluster

Not automated, and **do not rerun `install.sh` to upgrade**: it skips the
`slurm` chart when the release exists, so the cluster would keep the old
values. Follow the chart's
[UPGRADE.md at v1.3.0](https://github.com/SlinkyProject/slurm-operator/blob/v1.3.0/helm/slurm/UPGRADE.md):
upgrade the CRDs and operator first, then `helm upgrade` the `slurm` chart
with a values file regenerated by `setup.sh`. The 1.0 to 1.1 section requires
`jwtKey.create: false` and a `secretRef` to the existing JWT key secret, which
`slurm-values.yaml.template` does not set; add them before upgrading. Slurm
25.11 → 26.05 is within Slurm's two-release upgrade window.
