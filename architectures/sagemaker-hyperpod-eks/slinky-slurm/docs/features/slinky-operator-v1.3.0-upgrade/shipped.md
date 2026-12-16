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

### Upgrade (`8c416164`)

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

### Fixes found during validation (each its own commit)

| Commit | Fix |
|--------|-----|
| `ef3258de` | IAM role/policy names in `install.sh` / `destroy.sh` derived from `EKS_CLUSTER_NAME` (`resolve_iam_names`). The fixed `*_slinky` names collided with another live Slinky deployment in the same account; `destroy.sh` would have deleted its roles. |
| `1917cfb1` | CodeBuild IAM role is `<repo>-codebuild-role-<region>`, since IAM names are account-wide. A second region failed with `EntityAlreadyExists`. |
| `f3f9c9b5` | `install.sh`, `setup.sh`, `destroy.sh` committed as `100755`. They were `100644`, so the README's `./install.sh` failed on a fresh clone. |
| `75d19fbc` | Login NLB lookup uses the Service name. Chart v1.2+ labels it `instance=slurm-login-slinky`, so the old `instance=slurm` selector matched nothing: `install.sh` reported "NLB hostname not yet available" on a working cluster, and the README SSH command was empty. |

All have bats coverage; the suite is 177 tests, all passing.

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
| `ReturnToService=2` | `scontrol update state=down` + worker pod delete → node back to `idle` in ~10 s with no admin action |
| Observability | add-on ACTIVE (with #1408); AMP has `DCGM_FI_DEV_GPU_UTIL` for both slurmd pods (peak 100%) and EFA tx counters (~681 GB per node during runs); AMG workspace with 5 dashboards |

## Known Limitations

- **GPU device isolation.** The operator-generated `cgroup.conf` sets only
  `CgroupPlugin=cgroup/v2` and `IgnoreSystemd=yes` (unchanged since v1.0.1),
  so `ConstrainDevices=no`. A job without `--gres` still sees
  `/dev/nvidia0`. With one GPU per slurmd pod this has no practical effect.
- **sssd restarts** in login and slurmd pods (`No domains configured`) are
  harmless supervisord noise without LDAP; unchanged from v1.0.1 behavior.
- **NCCL interface.** The base image's `/etc/nccl.conf` sets
  `NCCL_SOCKET_IFNAME=^docker0`, which lets NCCL bootstrap on `lo` and fail
  across nodes. The sample's sbatch scripts already set
  `NCCL_SOCKET_IFNAME=eth0`; custom jobs must do the same.
- **p5 profile** not validated (no capacity); unchanged from earlier releases.
- **Regions without Amazon Managed Grafana** (e.g. ap-southeast-3): the
  shared Terraform module's Grafana provider fails at plan time. This is a
  shared-module issue, out of scope here; set `create_observability_module =
  false` there.

## Upgrading an Existing v1.0.1 Cluster

Not automated. Upgrade the CRDs and operator first, then the `slurm` chart
with a regenerated values file (`setup.sh`). Slurm 25.11 → 26.05 is within
Slurm's two-release upgrade window.
