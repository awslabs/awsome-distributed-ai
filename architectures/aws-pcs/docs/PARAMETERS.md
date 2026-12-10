# Parameter Reference — `pcs-ml-cluster-deploy-all.yaml`

Full parameter list for the all-in-one deployment template. The sections and their order
match the CloudFormation console's parameter groups exactly (the console shows friendly
labels via `AWS::CloudFormation::Interface`). Defaults give the most common production
setup — the latest PCS-Ready Deep Learning AMI auto-resolved from SSM, Enroot/Pyxis
installed at first boot via `InstallEnrootPyxis`, monitoring enabled — so a default
deploy only needs the Availability Zone (`PrimarySubnetAZ`). To pre-bake Enroot/Pyxis into
a custom AMI for faster boots, build it separately with
[`pcs-ready-dlami-with-enroot-pyxis.yaml`](../README.md#85-pre-baking-enrootpyxis-into-a-custom-ami)
and pass its output as `AmiId`.

For conceptual guidance (GPU instance/EFA selection, FSx Region availability, container
runtime options), see the [README](../README.md#4-configuration).

## 1. Network Configuration

| Parameter | Default | Purpose |
|---|---|---|
| `PrimarySubnetAZ` | *(required)* | Availability Zone to deploy into — the one required parameter. Holds the public subnet (login node), the primary private subnet (compute, FSx), and the single NAT gateway |
| `AdditionalSubnetAZ2` | *(empty)* | (Optional) 2nd AZ for an additional private subnet. Empty = single-AZ. Enables multi-AZ layouts (e.g. OpenZFS `MULTI_AZ`). Shares the primary AZ's NAT gateway (cross-AZ egress, no per-AZ NAT) |
| `AdditionalSubnetAZ3` | *(empty)* | (Optional) 3rd AZ for an additional private subnet. Requires `AdditionalSubnetAZ2` to also be set. Max 3 private AZs total |
| `CreateS3Endpoint` | `true` | Create an S3 VPC endpoint |

The VPC name is fixed to `${StackName}-VPC` (derived from the stack name, so
multiple deployments in one account get unique VPC names automatically) — there
is no `VPCName` parameter on the all-in-one template. The standalone
`ml-cluster-prerequisites.yaml` still accepts a `VPCName` parameter if you deploy
it directly.

## 2. PCS Cluster Configuration

| Parameter | Default | Purpose |
|---|---|---|
| `SlurmVersion` | `25.11` | Slurm version (`25.05`, `25.11` or `26.05`). Drives which monitoring you get (Slurm OpenMetrics is 25.11+ only) and is also passed to the `install-enroot-pyxis` lifecycle action so the right-version Pyxis is installed; see [OPERATIONS.md §1](./OPERATIONS.md#1-slurm-version-selection) |
| `LoginNodeInstanceType` | `m6i.4xlarge` | Login node instance type |
| `RootVolumeSize` | `300` | Root EBS volume size (GiB) on every node (login + compute); 300 leaves room for large container images (Megatron `.sqsh` ~20 GB) |
| `AmiId` | *(empty → SSM auto-resolve)* | AMI ID for every node group. **Empty (default) auto-resolves to the latest PCS-Ready Deep Learning AMI** (Ubuntu 24.04, x86_64) from SSM (`/aws/service/pcs/ami/dlami-base-ubuntu2404/x86_64/latest/ami-id`). For production, **pin to a specific `ami-xxx`** so a later scale-out cannot drift onto a newer base. Use a custom AMI built off the PCS-Ready DLAMI base (e.g. via [`pcs-ready-dlami-with-enroot-pyxis.yaml`](../README.md#85-pre-baking-enrootpyxis-into-a-custom-ami)) when you want Enroot/Pyxis pre-baked or other customizations. The AMI must carry **PCS agent >= 1.5.0-1** (PCS-Ready DLAMI builds since 2026-07-20 — see [PCS-READY-DLAMI.md](./PCS-READY-DLAMI.md)): node setup runs through node lifecycle actions, which older agents don't support. See [OPERATIONS.md §2.5](./OPERATIONS.md#25-ami-selection-amiid--pin-in-production) With `SlurmVersion=26.05` the AMI must also ship Slurm 26.05; see [OPERATIONS.md §1](./OPERATIONS.md#1-slurm-version-selection). |
| `SSHAccessCidr` | *(empty)* | When set to a CIDR, opens SSH/22 on the login node to that CIDR via a login-only security group (attached to the login node only, never compute). Empty (default) = SSH over SSM only. Set to your office/VPN range for direct `ssh`/`scp`/VS Code Remote (common for multi-user clusters) |
| `ManagedAccounting` | `disabled` | Enable Slurm managed accounting (requires Slurm 24.11+) |
| `AccountingPolicyEnforcement` | `none` | Slurm accounting policy enforcement (`none` or `associations,limits,safe`) |

## 3. On-Demand Compute Node Group (CPU)

| Parameter | Default | Purpose |
|---|---|---|
| `DeployOnDemandCNG` | `true` | Deploy the CPU queue |
| `OnDemandInstanceType` | `c6i.4xlarge` | CPU queue instance type |
| `OnDemandMinCount` | `0` | CPU queue minimum nodes (0 = dynamic scaling) |
| `OnDemandMaxCount` | `4` | CPU queue maximum nodes |
| `OnDemandCngName` | `cpu1` | CPU node-group name |
| `OnDemandQueueName` | `cpu1` | CPU Slurm queue name |
| `OnDemandEfaInterfaceCount` | `0` | EFA interfaces on the CPU CNG. **`0` (default) = no EFA** (standard ENA). `1` or `2` = enable EFA with that many interfaces (switches the LaunchTemplate to a `NetworkInterfaces` block with `InterfaceType=efa` + a cluster placement group). Set the count to the instance type's `MaximumEfaInterfaces`: `hpc8a.96xlarge`/`hpc7a.*`/`hpc6id.32xlarge`=2; `hpc6a.48xlarge`/`c7i.metal`=1. **EFA needs an EFA-capable type** — a non-EFA type (e.g. the default `c6i.4xlarge`) fails to launch with count > 0. No effect on the GPU CNG. See [README §8.6 CPU compute node group](../README.md#86-cpu-compute-node-group--advanced-settings) |
| `OnDemandPlacementGroupName` | *(empty)* | Existing cluster placement group name to launch nodes into. Empty + `OnDemandEfaInterfaceCount > 0` auto-creates a per-CNG cluster placement group; supplying a name reuses an existing one (e.g. shared across multiple CPU CNGs, or a customer-owned CPG holding reserved capacity). A supplied name is honored with or without EFA (so a CPG-held targeted ODCR is consumable on non-EFA types); empty + EFA off = no placement group, as before. Also accepts a placement group ID (`pg-…`), required for a group shared from another account; a value starting with `pg-` is treated as an ID. The GPU queue's equivalent is `PseriesPlacementGroupName` |
| `OnDemandCapacityReservationId` | *(empty)* | **Targeted ODCR** ID for the CPU queue: launches bill On-Demand against the reservation, everything else (EFA, placement) is unaffected. Leave empty for plain On-Demand; an "open" ODCR is consumed automatically and must not be listed here. The reservation's instance type / AZ must match `OnDemandInstanceType` / `PrimarySubnetAZ`. Keep `OnDemandMaxCount` ≤ the reservation's instance count — a direct ODCR target does not backfill with On-Demand, so launches beyond the reservation fail |

## 4. GPU Compute Node Group — P5/P6/G7 (Optional)

See [GPU compute](../README.md#gpu-compute-p5p6) for instance/EFA/capacity guidance.

| Parameter | Default | Purpose |
|---|---|---|
| `DeployPseriesCNG` | `false` | Deploy a GPU (P5/P6/G7) queue |
| `PseriesInstanceType` | `p5.48xlarge` | GPU instance type; selects the matching multi-NIC template **and** EFA interface count automatically. `p6-b300.48xlarge-efa-only` launches `p6-b300.48xlarge` from `add-cng-p6-b300-efa-only.yaml` (`efa-only` interfaces, one private IP per node). Includes `g7.48xlarge` via `add-cng.yaml` with two EFA interfaces |
| `PseriesMinCount` | `0` | GPU queue minimum nodes |
| `PseriesMaxCount` | `4` | GPU queue maximum nodes |
| `CapacityReservationId` | *(empty)* | Capacity reservation ID for the GPU queue — a Capacity **Block** or a **targeted ODCR**, per `CapacityReservationType`. Leave empty for On-Demand; an "open" ODCR is consumed automatically and must not be listed here. For a targeted ODCR keep `PseriesMaxCount` ≤ the reservation's instance count — a direct ODCR target does not backfill with On-Demand, so launches beyond the reservation fail |
| `CapacityReservationType` | `capacity-block` | How `CapacityReservationId` is consumed: `capacity-block` (sets `MarketType=capacity-block`; the reservation's own placement is used) or `targeted-odcr` (On-Demand billing against the reservation; keeps the cluster placement group). Ignored when the ID is empty. G7 reservation IDs require `targeted-odcr` |
| `PseriesPlacementGroupName` | *(empty)* | Existing cluster placement group for the GPU queue — e.g. to consume a targeted ODCR held in a customer-owned CPG. Empty auto-creates a per-CNG placement group. Also accepts a placement group ID (`pg-…`), required for a group shared from another account; a value starting with `pg-` is treated as an ID. Ignored on the Capacity Block path |
| `PseriesCngName` | `gpu-p5` | GPU node-group name |
| `PseriesQueueName` | `gpu-p5` | GPU Slurm queue name |

## 5.1. Additional Cluster Configuration: Monitoring

| Parameter | Default | Purpose |
|---|---|---|
| `MonitoringStack` | `Prometheus-LoginNode` | Monitoring stack to deploy. `Prometheus-LoginNode` = self-hosted Prometheus + Grafana + DCGM Exporter on the login node. `none` = no monitoring. (Renamed from the old boolean `DeployMonitoring`; `<what>-<where>` enum, extensible to future `AMP-AMG`/`CloudWatch`) |
| `GrafanaAccessCidr` | *(empty)* | When set to a CIDR, opens HTTPS/443 (Grafana) on the login node to that CIDR via the login-only security group. Empty = SSM port-forward only. **443 also exposes the unauthenticated `/prometheus/`, `/pushgateway/`, `/slurmexporter/` proxy paths**, not just the password-gated Grafana. Use the tightest CIDR you can. (Renamed from `GrafanaPublicAccessCidr`) |
| `MonitoringRepo` | `aws-samples/aws-parallelcluster-monitoring` | GitHub `owner/repo` for the monitoring stack; override with a fork + a branch in `MonitoringVersion` to test unreleased changes |
| `MonitoringVersion` | `v2.10.2` | [aws-parallelcluster-monitoring](https://github.com/aws-samples/aws-parallelcluster-monitoring) git ref (release tag or branch). `v2.10.2` adds the `ec2_sd` credential-refresh fix (restarts prometheus on IMDS credential rotation, so compute metrics keep flowing past ~6 h); `v2.9.1` added the `DCGM_EXPORTER_IMAGE` override (needed for B300 GPU metrics) and Grafana 13; `v2.6.4`+ carry the PCS `/opt` install + Docker-29.x DCGM fixes. Pin to a tag for stability. Migration notes: [OPERATIONS.md §3](./OPERATIONS.md#3-monitoring-monitoringversion) |
| `DcgmExporterImage` | DCGM 4.5.2 by digest | `dcgm-exporter` image used on GPU nodes. Defaults to a DCGM 4.5.2 build pinned by digest (`nvcr.io/nvidia/k8s/dcgm-exporter@sha256:a7ad6547...`) covering Hopper / B200 / B300. The digest pull bypasses the Docker-29.x OCI-index failure on newer NVCR tags. Override (any image reference, ideally also a digest) to pin to a different build — e.g. the monitoring stack's older default 4.2.0. No effect on CPU nodes. See [OPERATIONS.md §3.1](./OPERATIONS.md#31-dcgmexporterimage--the-default-and-when-to-change-it) |

## 5.2. Additional Cluster Configuration: Multi-User Directory

| Parameter | Default | Purpose |
|---|---|---|
| `DirectoryService` | `none` | Multi-user directory. `none` = single `ubuntu` user. `OpenLDAP-LoginNode` = slapd on the login node (DB on shared `/home/ldap-db`) + SSSD on all compute nodes. **Single login node only** — keep the login node group at 1 instance while enabled. See [USER-MANAGEMENT.md](./USER-MANAGEMENT.md) |
| `DirectoryDomainSuffix` | `dc=cluster,dc=internal` | LDAP domain suffix. Only used when `DirectoryService != none` |

## 5.3. Additional Cluster Configuration: Container Runtime (Enroot/Pyxis)

Whether the Enroot/Pyxis container runtime is installed on every node at first
boot. For any other first-boot customization, attach your own script to the
compute node group's node lifecycle actions directly (PCS runs it natively).

| Parameter | Default | Purpose |
|---|---|---|
| `InstallEnrootPyxis` | `true` | Install the Enroot/Pyxis container runtime on every node at first boot (an `install-enroot-pyxis` node lifecycle action running `scripts/install-enroot-pyxis.sh` from the templates bucket — instance-role fetch, so a **private** bucket works). Set `false` when the runtime is pre-baked into `AmiId` or containers aren't needed (the installer is idempotent either way — a fast no-op on a pre-baked AMI). PCS now supports [node lifecycle actions](https://docs.aws.amazon.com/pcs/latest/userguide/cng-node-lifecycle-actions.html) natively, so for any other first-boot customization add your own script to the compute node group's lifecycle actions instead of proxying it through this stack |

## 6. Shared Storage (`/home` and `/fsx`)

See [README §8.1 Storage](../README.md#81-storage-filesystem-choice--sizing) for choosing
the filesystems, Region availability, and the "deploy small, expand after" tip.

| Parameter | Default | Purpose |
|---|---|---|
| `HomeStorageType` | `FSxOpenZFS` | Filesystem for `/home`: `FSxOpenZFS` (sized by `HomeCapacity` / `HomeThroughput` / `OpenZFSDeploymentType`) or `EFS` (Amazon EFS, elastic throughput, nothing to size — the three OpenZFS parameters are ignored). Choose at creation: changing it later deletes `/home` — see [OPERATIONS §4.6](./OPERATIONS.md#46-amazon-efs-home-homestoragetypeefs) |
| `DeployFSxLustre` | `true` | Create the FSx for Lustre `/fsx` filesystem. `false` = no `/fsx` on any node and the Lustre parameters below are ignored. Changing `true` → `false` later deletes `/fsx` (see [OPERATIONS §4.6](./OPERATIONS.md#46-amazon-efs-home-homestoragetypeefs)) |
| `Capacity` | `1200` | FSx for Lustre (`/fsx`) capacity (GiB; 1200 or increments of 2400). Can be increased after creation, so start small for a faster first deploy |
| `LustreDeploymentType` | `PERSISTENT_2` | FSx for Lustre (`/fsx`) deployment type (`PERSISTENT_2` / `PERSISTENT_1`) — Region-dependent |
| `PerUnitStorageThroughput` | `250` | FSx for Lustre (`/fsx`) throughput (MB/s/TiB); valid values depend on the deployment type |
| `Compression` | `LZ4` | FSx for Lustre (`/fsx`) data compression (`LZ4` / `NONE`) |
| `LustreVersion` | `2.15` | FSx for Lustre (`/fsx`) software version (`2.15` / `2.12`) |
| `FSxLustreEnableEfa` | `false` | Enable EFA on the FSx for Lustre filesystem. **The headline feature is GPUDirect Storage (GDS) for P5/P5e/P5en/P6-B200 GPU clients**, which DMAs file data straight into GPU memory (requires the NVIDIA `nvidia-fs` / cuFile stack on the client — tracked as a follow-up in [docs/ROADMAP.md](./ROADMAP.md)). EFA-capable CPU CNGs (`OnDemandEfaInterfaceCount > 0`) get the EFA *transport* path to storage as a secondary benefit, useful when a single client is pushing past ~10 GBps. **PERSISTENT_2 SSD only** — a CFN Rule on the prerequisites template fails the stack at create time when combined with PERSISTENT_1 (rather than silently ignoring the opt-in). **Requires a much larger `Capacity` than non-EFA**: at `PerUnitStorageThroughput=250` the minimum is **19200 GiB** (16× the 1200 GiB non-EFA default). The full minimum-capacity matrix per throughput tier is in the [FSx for Lustre User Guide](https://docs.aws.amazon.com/fsx/latest/LustreGuide/efa.html). The FSx side rejects undersized capacity at stack-create time with a clear error |
| `HomeCapacity` | `512` | FSx for OpenZFS (`/home`) capacity (GiB). Can be increased after creation |
| `HomeThroughput` | `320` | FSx for OpenZFS (`/home`) throughput (MB/s) |
| `OpenZFSDeploymentType` | `SINGLE_AZ_HA_2` | FSx for OpenZFS (`/home`) deployment type (`SINGLE_AZ_HA_2` / `SINGLE_AZ_HA_1` / `SINGLE_AZ_2` / `SINGLE_AZ_1`) — Region-dependent |

## 7. Developer / Advanced

| Parameter | Default | Purpose |
|---|---|---|
| `S3BucketName` | `awsome-distributed-ai` | S3 bucket the nested templates **and the boot-time lifecycle scripts** (`scripts/*.sh`) are fetched from. The compute instance role's S3 read is load-bearing: a node that cannot fetch its mount script is terminated and replaced. Point this at your own bucket only after syncing **both** templates and scripts to it (see [DEPLOY-TESTING](./DEPLOY-TESTING.md)). |
| `S3KeyPrefix` | `templates/aws-pcs/` | S3 key prefix for the nested templates and the `scripts/` boot scripts under it |

For direct `add-cng.yaml` callers, `CapacityReservationType` defaults to
`targeted-odcr`, preserving CPU reservation behavior. The deploy-all GPU
parameter retains its `capacity-block` default and forwards it explicitly.
G7 uses two EFA interfaces and requires `targeted-odcr` for a reservation.
