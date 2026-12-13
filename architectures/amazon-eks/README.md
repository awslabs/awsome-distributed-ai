# Amazon EKS GPU cluster architecture

This directory provides CloudFormation templates that create an Amazon EKS cluster with an EFA-enabled GPU node group for distributed training and inference, and the eksctl manifests that preceded them.

- [`cfn/eks-gpu-cluster-deploy-all.yaml`](./cfn/eks-gpu-cluster-deploy-all.yaml): one-click CloudFormation stack (VPC, EKS cluster, system node group, GPU node group, device plugins, optional node AMI and FSx for Lustre). It creates the four templates in the next item as nested stacks.
- [`cfn/eks-cluster-prerequisites.yaml`](./cfn/eks-cluster-prerequisites.yaml), [`cfn/eks-cluster.yaml`](./cfn/eks-cluster.yaml), [`cfn/eks-add-gpu-nodegroup.yaml`](./cfn/eks-add-gpu-nodegroup.yaml), [`cfn/eks-gpu-node-ami.yaml`](./cfn/eks-gpu-node-ami.yaml): the same deploy split by concern, each also useful on its own. See [section 10](#10-deploying-a-single-template).
- [`cfn/eks-add-ultraserver-nodegroup.yaml`](./cfn/eks-add-ultraserver-nodegroup.yaml): a self-managed node group of NVLink UltraServer instances (P7n-VeraRubin, P6e-GB200) for a cluster that already exists, with a node subnet it creates in the zone of the capacity, deployed on its own; the root does not create it. See [section 11](#11-nvlink-ultraserver-node-groups).
- [`eksctl/`](./eksctl/): eksctl cluster manifests for the same topology, kept for users who manage clusters with eksctl. See [section 5](#5-eksctl-manifests).

## 1. Architecture

<img align="center" src="../../assets/eks-model-training-single-az.png" width="60%" />

The stack creates a VPC with a public subnet, a private subnet for the nodes, and a second private subnet in another Availability Zone for the EKS control plane. It also creates an S3 gateway endpoint and ECR interface endpoints, so a pull from the Region's private ECR does not cross the NAT gateway. The EKS cluster runs two managed node groups: `system` (`SystemNodeCount` x `SystemInstanceType`, default 2 x `m7i.xlarge`) for CoreDNS and other cluster services, and `gpu` (`GpuNodeCount` x `GpuInstanceType`) for the workload. The GPU nodes launch from a launch template that places them in a cluster placement group, or targets a capacity reservation instead when one is given, attaches one EFA interface per network card, and assembles the local NVMe drives as a RAID0 volume. A CodeBuild project runs after the node groups exist; it installs the NVIDIA and EFA Kubernetes device plugins with Helm at pinned chart versions, waits until every GPU node advertises `nvidia.com/gpu` and `vpc.amazonaws.com/efa` in the counts its instance type carries, and optionally pulls a container image onto every GPU node. It does not report success before that wait ends, so a stack that reaches `CREATE_COMPLETE` has GPU nodes the scheduler can place work on rather than only the charts that are supposed to make them so.

Two parts of that are optional. `DeployFsxLustre=true` adds an FSx for Lustre filesystem and its CSI driver for model weights. The `NodeImage` inputs add an EC2 Image Builder build that produces the node AMI, for the case where the AMI EKS resolves does not carry what the nodes need; [section 3](#3-gpu-instance-types) covers it.

The GPU nodes carry the label `role=gpu` and the taint `nvidia.com/gpu=true:NoSchedule`, which is what the inference examples in this repository already expect: a pod from `examples/inference/` tolerates that taint as written, and the step in those instructions that installs the two device plugins is already done on a cluster from here. An example written for SageMaker HyperPod EKS is the exception, because it selects nodes by a HyperPod label this cluster does not carry; replace those selectors with `role=gpu` or `node.kubernetes.io/instance-type`.

## 2. Quick start

A deploy needs three things from the account. The principal that creates the stack has to be allowed to create the IAM roles the templates define, which is why the commands pass `CAPABILITY_IAM`, and `iam:CreateServiceLinkedRole`, because EKS, EKS managed node groups, Auto Scaling, and FSx for Lustre and EC2 Image Builder when used, create their service-linked roles on first use in an account. The Region needs GPU capacity for `GpuNodeCount` x `GpuInstanceType` in `PrimarySubnetAZ`: a capacity reservation, or enough On-Demand vCPU quota for the instance family (*Running On-Demand G and VT instances* or *Running On-Demand P instances*), since a node group that cannot launch fails the deploy. The CLI path below needs the AWS CLI, and using the cluster afterwards needs `kubectl`.

[![Launch](images/launch-stack.svg)](https://console.aws.amazon.com/cloudformation/home#/stacks/quickcreate?templateUrl=https://awsome-distributed-ai.s3.amazonaws.com/templates/amazon-eks/eks-gpu-cluster-deploy-all.yaml&stackName=eks-gpu-cluster)

Or from the CLI:

```bash
aws cloudformation create-stack \
  --stack-name eks-gpu-cluster \
  --template-url https://awsome-distributed-ai.s3.amazonaws.com/templates/amazon-eks/eks-gpu-cluster-deploy-all.yaml \
  --capabilities CAPABILITY_IAM \
  --region us-east-1 \
  --parameters \
    ParameterKey=PrimarySubnetAZ,ParameterValue=us-east-1a \
    ParameterKey=SecondarySubnetAZ,ParameterValue=us-east-1b \
    ParameterKey=GpuInstanceType,ParameterValue=g7e.12xlarge \
    ParameterKey=GpuNodeCount,ParameterValue=2 \
    ParameterKey=CapacityReservationId,ParameterValue=cr-0123456789abcdef0 \
    ParameterKey=CapacityReservationType,ParameterValue=targeted-odcr
```

The root template is fetched by URL rather than deployed from the local file, because it creates the other four as nested stacks and CloudFormation fetches those by URL too. [Section 8](#8-testing-changes-before-they-are-published) covers deploying a copy that is not published yet.

`PrimarySubnetAZ` has to be the Availability Zone of the capacity reservation: EFA traffic stays within one AZ. With a reservation the stack creates no placement group, because the reserved capacity is not inside a group the stack creates, and requiring one refuses instances the reservation still holds with `InsufficientInstanceCapacity`. The stack name becomes the cluster name. Expect 20 to 25 minutes; the CodeBuild bootstrap adds a few minutes plus the image pull time when `PrePullImage` is set, and a node image build runs alongside the cluster rather than after it, so it adds the difference between its own time and the cluster's.

After the stack completes:

```bash
aws eks update-kubeconfig --name eks-gpu-cluster --region us-east-1
kubectl get nodes -l role=gpu -o custom-columns='NAME:.metadata.name,TYPE:.metadata.labels.node\.kubernetes\.io/instance-type,GPU:.status.allocatable.nvidia\.com/gpu,EFA:.status.allocatable.vpc\.amazonaws\.com/efa'
```

The `KubeconfigCommand` stack output contains the first command with the stack's cluster name and region. With `DeployFsxLustre=true`, the `FsxFileSystemId`, `FsxDnsName` and `FsxMountName` outputs are what a static `PersistentVolume` binds to; [`pv-fsx-lustre-static.yaml`](../../examples/use-cases/openvla-oft/kubernetes/libero/pv-fsx-lustre-static.yaml) is one that does. Without it, the node's local NVMe under `/mnt/k8s-disks/0` is the shortest path to a model cache, and it disappears with the node.

## 3. GPU instance types

`GpuInstanceType` selects the instance type; the template derives the network interface layout from the `NicLayout` mapping, which records the network card count, how many cards carry EFA, whether card 0 supports EFA, and the device index used on the other cards for each type (`describe-instance-types`, `NetworkInfo.MaximumNetworkCards` and `NetworkInfo.EfaInfo`). Card 0 is device index 0; it receives `InterfaceType: efa` when the type supports EFA on card 0 and omits the property otherwise. Every other card takes the type's `SecondaryDeviceIndex` with `InterfaceType: efa`.

| Instance type | GPUs | Network cards | EFA interfaces | Launched |
|---|---|---|---|---|
| `g7.12xlarge` | 2 | 1 | 1 | eu-south-2, 2026-09-28 |
| `g7.24xlarge` | 4 | 1 | 1 |  |
| `g7.48xlarge` | 8 | 2 | 2 | eu-south-2, 2026-09-29 |
| `g7e.12xlarge` | 2 | 1 | 1 |  |
| `g7e.24xlarge` | 4 | 2 | 2 |  |
| `g7e.48xlarge` | 8 | 4 | 4 |  |
| `g6e.12xlarge` | 4 | 1 | 1 |  |
| `g6e.48xlarge` | 8 | 4 | 4 |  |
| `g5.12xlarge` | 4 | 1 | 1 |  |
| `g4dn.8xlarge` | 1 | 1 | 1 | us-west-2, 2026-09-28 |
| `p4d.24xlarge` | 8 | 4 | 4 |  |
| `p4de.24xlarge` | 8 | 4 | 4 |  |
| `p5.48xlarge` | 8 | 32 | 32 |  |
| `p5en.48xlarge` | 8 | 16 | 16 |  |
| `p6-b200.48xlarge` | 8 | 8 | 8 |  |
| `p6-b300.48xlarge` | 8 | 17 | 16 (card 0 is ENA only) |  |

`Launched` records where and when a type passed the hardware procedure in [`tests/gpu-efa-test.md`](./tests/gpu-efa-test.md) from this template; a type without an entry has only been checked against `ec2:DescribeInstanceTypes`.

NVLink UltraServer types (`p7n-verarubin.88xlarge`, `p6e-gb200.36xlarge`) are not in this table: `eks-add-gpu-nodegroup.yaml` does not offer them, and [section 11](#11-nvlink-ultraserver-node-groups) covers them with their own template.

To add a type, append a `NicLayout` entry with `Cards`, `EfaInterfaces`, `PrimaryEfa` and `SecondaryDeviceIndex`, a `GpuCount` entry, and the type to `GpuInstanceType.AllowedValues`. `tests/lint-templates.sh` checks the card and EFA counts against `ec2:DescribeInstanceTypes` and refuses a type that has a row in one mapping and not the other; the per-card interface blocks are emitted by `tests/render-nic-block.py` rather than edited by hand.

### The node AMI

The GPU nodes boot from the AMI EKS resolves for `AmiType` unless you say otherwise. Build one when that AMI does not carry what the nodes need — a driver newer than the one it ships, a monitoring agent, a filesystem client. Whatever its source, a node AMI has to carry `nodeadm`, so EKS can bootstrap it against the `NodeConfig` the launch template passes; a driver that enumerates the GPUs of the instance type it will run on; and the NVIDIA container toolkit, whose runtime the `NodeConfig` makes containerd's default, so a node without it starts no pods and never becomes `Ready`.

Three ways, and setting more than one is refused before any resource is created. `NodeAmiId` boots the nodes from an image that already exists, from any tool or pipeline. `NodeImagePackages` names packages to install into a recipe the stack composes. `NodeImageRecipeArn` builds an EC2 Image Builder recipe you already maintain.

Naming packages covers the common case. Those values are comma-separated, which the CLI's shorthand syntax splits into a list, so they go in a parameters file. `--parameters` takes either a file or shorthand, not both, so the file carries every other parameter of the deploy too; the entries below are the ones added to it.

```json
[
  {"ParameterKey": "NodeImageRepoPackages", "ParameterValue": "nvidia-release"},
  {"ParameterKey": "NodeImagePackages",
   "ParameterValue": "nvidia-open-595.91.07-1.amzn2023,nvidia-container-toolkit-1.19.1-1"},
  {"ParameterKey": "NodeImageAssertPaths",
   "ParameterValue": "/usr/bin/nvidia-container-runtime,/usr/bin/kubelet,/usr/bin/nodeadm"}
]
```

`NodeImageRepoPackages` are installed first and one at a time, because a package can be how a repository arrives and a name from a repository cannot resolve before the repository exists; both packages above come from the repository `nvidia-release` brings, which is why `NodeImageRepoFiles` and `NodeImageRepoKeys` are absent here. `NodeImageAssertPaths` is required alongside the packages, because a build with nothing to assert publishes an image whose contents were never checked.

The AMI EKS resolves for `AmiType`, and the NVIDIA variant the recipe example below builds on, already carry NVIDIA Fabric Manager. An image built from the standard parent with the packages above does not, and on instance types whose GPUs are joined by NVSwitch, such as `p5en.48xlarge`, it needs Fabric Manager at the driver's version: add `nvidia-fabricmanager-595.91.07-1.amzn2023` to `NodeImagePackages` and `/usr/bin/nv-fabricmanager` to `NodeImageAssertPaths`, and the package enables its service. Without it the nodes still advertise their GPUs and pass the stack's verification, and CUDA then fails with `system not yet initialized`.

Bringing a recipe covers the rest: a payload built from source, a file laid down at a path, anything `dnf` cannot express. The recipe's parent image needs the Systems Manager agent, which Image Builder uses to reach the build instance. The image it produces needs the three things above; the example below builds on the EKS-optimized AL2023 NVIDIA image, which carries all of them and the agent.

```yaml
Parameters:
  PayloadUrl:
    Type: String
    Description: Archive the build unpacks into /opt.

Resources:
  PayloadComponent:
    Type: AWS::ImageBuilder::Component
    Properties:
      Name: node-payload
      Platform: Linux
      Version: 1.0.0
      SupportedOsVersions: ["Amazon Linux 2023"]
      Data: |
        name: node-payload
        schemaVersion: 1.0
        parameters:
          - PayloadUrl:
              type: string
              description: Archive the build unpacks into /opt.
        phases:
          - name: build
            steps:
              - name: InstallFromSource
                action: ExecuteBash
                inputs:
                  commands:
                    - |
                      set -euo pipefail
                      curl -fsSL -o /tmp/payload.tar.gz '{{ PayloadUrl }}'
                      tar -C /opt -xzf /tmp/payload.tar.gz
              - name: RebootAfterInstall
                action: Reboot
          - name: test
            steps:
              - name: RequirePayload
                action: ExecuteBash
                inputs:
                  commands:
                    - |
                      set -euo pipefail
                      test -x /opt/payload/bin/agent

  Recipe:
    Type: AWS::ImageBuilder::ImageRecipe
    Properties:
      Name: node-with-payload
      Version: 1.0.0
      ParentImage: !Sub "{{resolve:ssm:/aws/service/eks/optimized-ami/1.36/amazon-linux-2023/x86_64/nvidia/recommended/image_id}}"
      Components:
        - ComponentArn: !Ref PayloadComponent
          Parameters:
            - Name: PayloadUrl
              Value: [!Ref PayloadUrl]
      BlockDeviceMappings:
        - DeviceName: /dev/xvda
          Ebs: {VolumeSize: 100, VolumeType: gp3, DeleteOnTermination: true}
```

Put the assertions in the `test` phase rather than in `build`: `test` runs on an instance launched from the produced image, so it asserts what the build publishes rather than the state of the build host. The example checks reboot-dependent state there, after the build phase and its reboot have finished. Image Builder resources are immutable per semantic version: editing the component document needs the component version raised, and changing which component a recipe carries or what it passes the component needs the recipe version raised.

Pass the recipe's ARN as `NodeImageRecipeArn`. The stack then creates no component and no recipe of its own, and contributes the build environment: the security group, the subnet it is passed, the instance profile unless one is supplied, and the wait. That build runs with an instance profile whose role carries `EC2InstanceProfileForImageBuilder` and `AmazonSSMManagedInstanceCore`, and a payload from a public repository needs no more than that. A payload the build has to authenticate for, from a private bucket or registry, needs permissions no template here can know: supply the profile by name with `NodeImageBuildInstanceProfile`, whose role grants what Image Builder, Systems Manager and the payload source require. Where the payload is in another account and its resource policy names the role, create the role first — the one this stack would create has a generated name that does not exist until the stack does, so the grant cannot be written ahead of the build.

A build from a recipe you maintain logs under the log group Image Builder names after that recipe, which this stack does not own and does not delete, and it is not held to the assertion requirement the packages path enforces, because a recipe you maintain is responsible for its own `test` phase, which is why the example above has one.

## 4. Parameters

The parameters below decide a deploy. [`docs/PARAMETERS.md`](./docs/PARAMETERS.md) is the full reference: every parameter of all six templates, with its default and what it affects.

| Parameter | Default | Description |
|---|---|---|
| `PrimarySubnetAZ` | (required) | AZ of the public and node subnets; the AZ of the capacity reservation |
| `SecondarySubnetAZ` | (required) | Second AZ for the EKS control plane subnet. Must differ from the first |
| `GpuInstanceType` | `g7e.12xlarge` | GPU instance type (see section 3) |
| `GpuNodeCount` | `2` | GPU nodes, min = desired = max. `0` creates the cluster and device plugins without GPU nodes |
| `CapacityReservationId` | empty | Targeted ODCR or Capacity Block ID. Empty launches On-Demand and consumes an open ODCR with matching attributes |
| `CapacityReservationType` | `targeted-odcr` | `targeted-odcr` targets the reservation with On-Demand billing against it; `capacity-block` sets `MarketType=capacity-block` and `CapacityType=CAPACITY_BLOCK`. With a reservation id, neither creates a placement group |
| `KubernetesVersion` | `1.36` | EKS version. Selects the AL2023 NVIDIA AMI release. The `kubectl` the bootstrap downloads is `KubectlVersion`, which has to stay within one minor of this |
| `SystemInstanceType` | `m7i.xlarge` | Instance type of the 2-node system node group. The default is the newest generation offered in every Region the GPU types appear in |
| `NodeAmiId` | empty | Node AMI for the GPU nodes, from any source. Leave the `NodeImage` inputs empty when using it (see section 3) |
| `NodeImagePackages`, `NodeImageRecipeArn` | empty | Build the node AMI in the stack, from packages or from a recipe you maintain (see section 3) |
| `AmiType` | `AL2023_x86_64_NVIDIA` | EKS AMI type for the GPU nodes, used when no image input is given. Validated by the EKS API rather than enumerated here |
| `PrePullImage` | empty | Image pulled onto every GPU node by a DaemonSet after the device plugins are ready |
| `AdminRoleArn` | empty | Additional IAM principal that receives `AmazonEKSClusterAdminPolicy`; the stack creator always has it |
| `VpcCidr` | `10.0.0.0/16` | VPC CIDR, split into three /20 subnets |
| `ServiceIpv4Cidr` | `172.20.0.0/16` | CIDR the cluster allocates Service addresses from. Must not overlap `VpcCidr` |
| `DeployFsxLustre` | `false` | `true` creates an FSx for Lustre filesystem and its CSI driver for model weights |
| `GpuRootVolumeSize` | `300` | Root EBS volume in GiB. Inference images are large, and they land on the root volume unless containerd is pointed at the NVMe volume |

Outputs: `ClusterName`, `ClusterArn`, `VpcId`, `PrivateSubnetId`, `GpuNodeGroupName`, `GpuInstanceType`, `Region`, `KubeconfigCommand`, `BootstrapLogGroup`, `NodeAmiId`, and with FSx, `FsxFileSystemId`, `FsxDnsName`, `FsxMountName`.

Combinations that cannot work are refused before any resource is created: two identical Availability Zones, a Capacity Block with no reservation id, a `PrePullImage` with `GpuNodeCount=0`, two image sources at once, and a package-build input alongside a source that ignores it.

## 5. eksctl manifests

The manifests under [`eksctl/`](./eksctl/) create the same two-node-group topology with [eksctl](https://eksctl.io). Each file names its instance type and capacity source; replace the `PLACEHOLDER_*` values (region, AZs, VPC and subnet IDs, capacity reservation ID) before use. They pin older Kubernetes versions and are not maintained alongside the CloudFormation path.

| Manifest | Nodes | Capacity |
|---|---|---|
| `eks-g4dn.yaml` | 2 x g4dn.8xlarge, new VPC | On-Demand |
| `eks-g4dn-vpc.yaml` | 2 x g4dn.8xlarge, existing VPC | On-Demand |
| `eks-p4de-odcr.yaml` | 2 x p4de.24xlarge, new VPC | ODCR |
| `eks-p4de-odcr-vpc.yaml` | 2 x p4de.24xlarge, existing VPC | ODCR |
| `eks-p5-odcr-vpc.yaml` | 1 x p5.48xlarge, existing VPC | ODCR |
| `eks-p5-capacity-block.yaml` | 1 x p5.48xlarge, existing VPC | Capacity Block |
| `eks-g5-node-autorepair.yaml` | 2 x g5.8xlarge with node auto repair and the CloudWatch observability add-on | On-Demand |

```bash
eksctl create cluster -f eksctl/eks-p4de-odcr-vpc.yaml
eksctl delete cluster -f eksctl/eks-p4de-odcr-vpc.yaml
```

The eksctl path installs both device plugins itself, the EFA one through `efaEnabled: true` and the NVIDIA one on GPU node groups that run the EKS-optimized accelerated AMI; the CloudFormation path installs both from the CodeBuild bootstrap and verifies them.

## 6. Cleanup

```bash
aws cloudformation delete-stack --stack-name eks-gpu-cluster
```

Nested stacks are deleted with the root. Delete any LoadBalancer services and persistent volumes created inside the cluster first, because the stack does not own them. In accounts with Amazon GuardDuty Runtime Monitoring enabled, GuardDuty creates a managed `guardduty-data` interface VPC endpoint and `GuardDutyManagedSecurityGroup-*` after the VPC appears. Those resources are outside the stack. The endpoint keeps the subnets in use; after it is deleted, the managed security group keeps the VPC in use. If the stack reaches `DELETE_FAILED`, delete the endpoint and managed security group, then retry stack deletion.

Two log groups also outlive a deletion, because neither belongs to the stack: `/aws/eks/<cluster>/cluster`, which EKS creates when cluster logging is on, and `/aws/lambda/<stack>-BootstrapTrigger-*`, which Lambda creates on its first invocation. An AMI a node image build produced outlives the stack too and has to be deregistered separately. With `STACK` set to the stack name, this lists the log groups:

```bash
aws logs describe-log-groups --query \
  "logGroups[?contains(logGroupName,'$STACK')].logGroupName" --output text
```


## 7. Updating the GPU instance type

A managed node group cannot update its launch-template version and its instance type in the same operation; EKS returns `Version and release version updates cannot be combined with other updates`. Choose `GpuInstanceType` when creating the stack. To change it later, replace the GPU node group stack, or deploy a second one with a different `NodeGroupName` as in section 10, rather than updating the parameter in place.

Moving between the AMI EKS resolves and a node AMI of your own is the same kind of change. Setting or clearing `NodeAmiId` or the `NodeImage` inputs switches the node group's `AmiType` to or from `CUSTOM`, which replaces the node group, and EKS refuses the replacement while the old node group still holds its name (`NodeGroup already exists`). On an `eks-add-gpu-nodegroup.yaml` stack, change `NodeGroupName` in the same update; the root always names its group `gpu`, so there it means deleting and recreating the stack. Moving from one node AMI of your own to another is an ordinary update that replaces the nodes and verifies them again.

A Capacity Block node group adds one more constraint: EKS refuses to change its launch template while it has nodes (`Upgrade of the node group is not allowed when the current capacity of the Auto Scaling group is not zero and the capacity type is set to CAPACITY_BLOCK`), and one update cannot both scale it and change its AMI. Change the AMI in three updates: `GpuNodeCount=0`; the new `NodeAmiId` at a count of 0; then the count back. An AMI update that fails and rolls back leaves the launch template one version ahead of the node group, after which the next update fails with `Version and release version updates cannot be combined with other updates`; scale the node group to zero first with `aws eks update-nodegroup-config --cluster-name "$CLUSTER" --nodegroup-name "$NODE_GROUP" --scaling-config minSize=0,maxSize=1,desiredSize=0`, and the AMI update at a count of 0 then goes through.

## 8. Testing changes before they are published

The quick-create link and the `Launch` button read the templates from the public bucket, which holds the version on `main`. The root creates its children by URL, so testing a change means publishing the set somewhere first and pointing the root at it with `S3BucketName` and `S3KeyPrefix`:

```bash
aws s3 sync cfn/ "s3://$BUCKET/templates/amazon-eks/" --exclude '*' --include '*.yaml'
aws cloudformation create-stack --stack-name "$STACK" \
  --template-url "https://$BUCKET.s3.amazonaws.com/templates/amazon-eks/eks-gpu-cluster-deploy-all.yaml" \
  --capabilities CAPABILITY_IAM --parameters \
    ParameterKey=S3BucketName,ParameterValue=$BUCKET \
    ParameterKey=S3KeyPrefix,ParameterValue=templates/amazon-eks/ \
    ParameterKey=PrimarySubnetAZ,ParameterValue=$AZ_A \
    ParameterKey=SecondarySubnetAZ,ParameterValue=$AZ_B
```

`GpuNodeCount=0` exercises the VPC, cluster, system node group, device plugin installation and the launch template without GPU capacity. The generated launch template can be read back with `aws ec2 describe-launch-template-versions` to check the interface list for a given `GpuInstanceType`.

`bash tests/lint-templates.sh` runs eleven mechanical checks before a deploy, nine of which need no AWS account; most of them read the templates with PyYAML (`python3 -m pip install pyyaml`): that the mappings cover the same instance types with every key present, that the committed interface block is what `tests/render-nic-block.py` produces, that every parameter has a row in `docs/PARAMETERS.md`, that every template the root fetches is published where the root looks for it, that the templates agree on the default and the validation of `KubernetesVersion` and that `KubectlVersion` is within one minor of it, that the FSx and node security groups carry the rules FSx for Lustre requires, that every relative link resolves, and that nothing installs an unpinned version. With an account it adds `validate-template` on each template and checks `NicLayout` against `ec2:DescribeInstanceTypes`. [`tests/gpu-efa-test.md`](./tests/gpu-efa-test.md) is the hardware procedure for the GPU and EFA claims the API cannot answer.

Known limits: the GPU instance type is fixed when the node group is created (section 7); a Capacity Block stack asks for its nodes at once, and until the block starts the launches fail with `Capacity Reservation ... is not yet active` and are retried, so create it after the block is active or within minutes of its start, and 40 minutes before the block ends EKS scales the node group to zero on its own, which the stack does not record, so delete the stack once the block is over; `GpuNodeCount` sets minimum, desired and maximum to the same value, so a partly available reservation fails the deploy rather than delivering fewer nodes; the verification counts the GPUs and EFA devices each node advertises and does not run CUDA, so a node image that advertises GPUs it cannot run work on, such as one built without Fabric Manager for an NVSwitch type, passes it; updating `GpuNodeCount` on a live stack re-runs the verification, which waits until the node group has exactly the new count; and each root or prerequisites deploy takes one NAT gateway and one Elastic IP.

## 9. References

- [Amazon EKS user guide](https://docs.aws.amazon.com/eks/latest/userguide/)
- [Elastic Fabric Adapter on EKS](https://docs.aws.amazon.com/eks/latest/userguide/node-efa.html)
- [NVIDIA device plugin for Kubernetes](https://github.com/NVIDIA/k8s-device-plugin)
- [aws-efa-k8s-device-plugin](https://github.com/aws/eks-charts/tree/master/stable/aws-efa-k8s-device-plugin)
- [EC2 Image Builder](https://docs.aws.amazon.com/imagebuilder/latest/userguide/)
- [aws-do-eks](https://github.com/aws-samples/aws-do-eks)

## 10. Deploying a single template

Each of the four child templates deploys on its own. The one that stands alone most usefully is [`cfn/eks-add-gpu-nodegroup.yaml`](./cfn/eks-add-gpu-nodegroup.yaml): it adds a GPU node group, its device plugins and their verification to a cluster that already exists, in a VPC with an EFA-capable security group. Pass `KubectlVersion` within one minor of the cluster's version, because the bootstrap downloads that `kubectl`; the node AMI follows the cluster's version whatever `KubernetesVersion` says. `HelmVersion`, `NvidiaDevicePluginChartVersion` and `EfaDevicePluginChartVersion` are parameters too, with the versions this architecture was tested with as their defaults.

```bash
CLUSTER=my-cluster
aws cloudformation create-stack \
  --stack-name my-cluster-gpu \
  --region "$AWS_REGION" \
  --template-body file://cfn/eks-add-gpu-nodegroup.yaml \
  --capabilities CAPABILITY_IAM \
  --parameters \
    ParameterKey=ClusterName,ParameterValue=$CLUSTER \
    ParameterKey=PrivateSubnetId,ParameterValue=subnet-0123456789abcdef0 \
    ParameterKey=NodeSecurityGroupId,ParameterValue=sg-0123456789abcdef0 \
    ParameterKey=ClusterSecurityGroupId,ParameterValue=$(aws eks describe-cluster --name $CLUSTER \
      --region "$AWS_REGION" --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text) \
    ParameterKey=GpuInstanceType,ParameterValue=g7e.12xlarge \
    ParameterKey=GpuNodeCount,ParameterValue=2
```

`ClusterSecurityGroupId` is not optional: as soon as a launch template specifies security groups, EKS stops attaching the cluster security group, and nodes that do not carry it never join. The existing cluster also needs an `AuthenticationMode` of `API` or `API_AND_CONFIG_MAP`, because the stack grants the bootstrap access with an `AWS::EKS::AccessEntry` that a `CONFIG_MAP`-only cluster rejects, and an API endpoint CodeBuild can reach. CodeBuild runs outside your VPC unless `BootstrapVpcId` is set; on a cluster with private endpoint access only, set it to the VPC of `PrivateSubnetId`, and the bootstrap runs in that subnet with `ClusterSecurityGroupId`, which the endpoint's network interfaces carry. The subnet also needs its route to the internet, which the build downloads its tools from and answers CloudFormation through. The stack recognises the device plugins by the two release names it installs them under, so a device plugin installed another way, by the GPU Operator or under another release name, goes unseen and the stack installs a second one beside it. On a cluster created with eksctl, GPU and EFA node groups come with device plugins eksctl installs: delete those DaemonSets from `kube-system`, or create the eksctl node groups with `--install-nvidia-plugin=false`, before deploying.

Deploying it more than once against the same cluster, under different `NodeGroupName` values, is how a cluster gets GPU node groups of different instance types or from different reservations. The device plugins are a constraint on that: one release of each serves the whole cluster, and the versions it runs have to match the versions the stack being deployed pins. A stack that pins a different version fails rather than moving the release under the node groups already using it. To move to a new version, upgrade the releases with Helm 3.14 or later first, keeping the values the stack set on top of the new chart's defaults, then update every stack on the cluster to pin the same versions; each then finds the releases matching and leaves them alone. With `NVDP_VERSION` and `EFA_VERSION` set to the new chart versions:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo add eks https://aws.github.io/eks-charts
helm repo update
helm upgrade nvdp nvdp/nvidia-device-plugin -n nvidia-device-plugin --version "$NVDP_VERSION" --reset-then-reuse-values
helm upgrade aws-efa-k8s-device-plugin eks/aws-efa-k8s-device-plugin -n kube-system --version "$EFA_VERSION" --reset-then-reuse-values
```

Deleting one of these stacks while the cluster stays leaves three things on the cluster: the two Helm releases, which the other node groups keep using; the `prepull-` DaemonSet in `kube-system` named after the node group when `PrePullImage` was set, now matching no node; and the access entry EKS created for the node role, which EKS does not remove with the node group and whose role, named after the stack, no longer exists. `aws eks list-access-entries --cluster-name "$CLUSTER"` lists it, and `aws eks delete-access-entry` removes it. Delete these stacks before the cluster itself: the tool that created the cluster deletes only the node groups it created, and EKS refuses to delete a cluster that still has one (`Cluster has nodegroups attached`).

## 11. NVLink UltraServer node groups

The UltraServers this section covers are sets of instances whose GPUs share one NVLink domain. A `u-p7n-verarubinx72` UltraServer is 18 `p7n-verarubin.88xlarge` instances with 4 Rubin GPUs each, 72 GPUs in all ([P7 instances](https://aws.amazon.com/ec2/instance-types/p7/)). P6e-GB200 comes as `u-p6e-gb200x72` with 72 GPUs and `u-p6e-gb200x36` with 36, made of `p6e-gb200.36xlarge` instances with 4 GPUs each ([P6 instances](https://aws.amazon.com/ec2/instance-types/p6/), [accelerated computing specifications](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)). The CPUs are NVIDIA Vera on P7n-VeraRubin and NVIDIA Grace on P6e-GB200, and the nodes boot arm64 AMIs. A process reaches GPU memory on another instance of its UltraServer over NVLink through IMEX, which a job on a single instance does not need ([MNNVL User Guide](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/overview.html)).

[`cfn/eks-add-ultraserver-nodegroup.yaml`](./cfn/eks-add-ultraserver-nodegroup.yaml) adds a node group of one of these types to a cluster that already exists, and is deployed on its own, the way [section 10](#10-deploying-a-single-template) deploys `eks-add-gpu-nodegroup.yaml`. It is a self-managed node group: the stack creates a subnet for the nodes, an IAM role with its instance profile, an EKS access entry for that role, a launch template and an Auto Scaling group. An Amazon Linux 2027 node registers under its instance ID by default, which fits an access entry of type `EC2`, whose user name is `system:node:{{SessionName}}` ([Amazon Linux 2027 preview notice](https://github.com/awslabs/amazon-eks-ami/issues/2849), [access entry types](https://docs.aws.amazon.com/eks/latest/userguide/creating-access-entries.html)). As of 2026-12-13 `AWS::EKS::Nodegroup` has no Amazon Linux 2027 `AmiType` ([AWS::EKS::Nodegroup](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/aws-resource-eks-nodegroup.html)), so a managed node group takes this AMI only as a custom AMI, and EKS creates a managed node group's access entry with the type `EC2_LINUX`, for which the node has to register under its private DNS name instead ([eksctl custom AMI support](https://github.com/eksctl-io/eksctl/blob/v0.234.0/userdocs/src/usage/custom-ami-support.md)). The template uses a self-managed group so that the nodes keep the AMI's default name: it states the AMI, the role and the `EC2` entry itself, and it creates the entry before the Auto Scaling group. The root template `eks-gpu-cluster-deploy-all.yaml` does not include this template, because the root always creates the generic GPU node group and installs the `nvdp` NVIDIA device plugin release, which would run beside the GPU Operator's device plugin on the UltraServer nodes.

The template does not offer `p7-verarubin.88xlarge`, which AWS lists for deployments within a single UltraServer, with `p7n-verarubin.88xlarge` for deployments that span several ([P7 instances](https://aws.amazon.com/ec2/instance-types/p7/)).

### IMEX and ComputeDomains

IMEX (NVIDIA Internode Memory Exchange) is the `nvidia-imex` daemon. It maps GPU memory over NVLink between the GPUs of an NVLink domain: the daemons exchange the mapping information over TCP and gRPC on the Ethernet network, and the memory reads and writes go over NVLink. A process uses the domain through an IMEX channel, a character device under `/dev/nvidia-caps-imex-channels/`, and a CUDA application that can open the channel can share GPU memory with processes on the other nodes ([MNNVL User Guide](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/overview.html), [NVIDIA Vera Rubin Kubernetes blog](https://developer.nvidia.com/blog/making-kubernetes-ai-ready-for-nvidia-vera-rubin-on-day-one)).

On Kubernetes the NVIDIA DRA driver runs these daemons. When you create a `ComputeDomain` object (`resource.nvidia.com/v1beta1`), the driver's controller creates a DaemonSet for that domain whose pods each run `nvidia-imex` on their node, and a `ResourceClaimTemplate` for its channel, named by `spec.channel.resourceClaimTemplate.name`; each daemon publishes its address, clique and readiness in a `ComputeDomainClique` object ([ComputeDomains](https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/concepts/compute-domains)). A pod gets the channel through a claim made from that template: add a claim under the pod's `spec.resourceClaims` with `resourceClaimTemplateName` set to that name, and name the claim in the container's `resources.claims`, as the example manifest of the [EKS guide for P6e-GB200](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) does. The driver's kubelet plugin then puts the channel device (`/dev/nvidia-caps-imex-channels/chan*`) into the container. NVIDIA describes a ComputeDomain as following the workload: once pods that request it are scheduled onto nodes, the domain forms around them (NVIDIA GPU Operator documentation, "NVIDIA DRA Driver for GPUs").

GPU Feature Discovery, which the GPU Operator runs by default, sets the node label `nvidia.com/gpu.clique` to the GPU fabric's cluster UUID and clique ID. Nodes with the same value reach each other over NVLink, the NVIDIA DRA driver reads the label for the domain's topology, and a job keeps its pods in one NVLink domain with pod affinity on `topologyKey: nvidia.com/gpu.clique` ([EKS guide](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html), [GPU Feature Discovery labels](https://github.com/NVIDIA/k8s-device-plugin/tree/main/docs/gpu-feature-discovery)). The DRA driver chart can set the label itself with `kubeletPlugin.containers.computeDomains.gpuCliqueLabelEnabled`, which is off by default.

A node serves one ComputeDomain at a time: the EKS guide states that there can be only one ComputeDomain (IMEX channel) per node, and that `channel.allocationMode` must stay `Single`, because `All` can keep the ComputeDomain and its pods from being allocated and scheduled. Two jobs that each need a ComputeDomain therefore run on separate nodes.

`spec.numNodes` is the intended number of IMEX daemons. The CRD that the NVIDIA DRA driver chart 0.5.1 and the GPU Operator chart v26.7.3 both ship defaults it to 0 and recommends 0, and the EKS guide sets it to 0, describing ComputeDomains as elastic from NVIDIA DRA driver v25.8.0. The GPU Operator chart v26.7.0 shipped a copy of the CRD that requires `numNodes` and has no default, and Helm does not install or upgrade a CRD that is already present ([limitations on CRDs](https://helm.sh/docs/topics/charts/#limitations-on-crds)), so a cluster that had that version installed keeps its copy ([NVIDIA Vera Rubin Kubernetes blog](https://developer.nvidia.com/blog/making-kubernetes-ai-ready-for-nvidia-vera-rubin-on-day-one)). Set `numNodes` explicitly in every ComputeDomain, as [`tests/ultraserver-computedomain-check.yaml`](./tests/ultraserver-computedomain-check.yaml) does.

The second part of the launch template's user data runs `systemctl disable --now nvidia-imex.service` and `systemctl mask nvidia-imex.service` on the host, and step 2b of the test procedure reads the unit's state. NVIDIA's instruction for DRA-managed IMEX is to stop, disable and mask the host's static `nvidia-imex` service to prevent ownership conflicts, and a host-managed IMEX daemon and DRA-managed ComputeDomains cannot share a node ([NVIDIA Vera Rubin Kubernetes blog](https://developer.nvidia.com/blog/making-kubernetes-ai-ready-for-nvidia-vera-rubin-on-day-one)).

### Instance types

| Instance type | GPUs | Network cards | Interfaces the template attaches | Node AMI (SSM parameter segment) | Access entry type | Launched |
|---|---|---|---|---|---|---|
| `p7n-verarubin.88xlarge` (default) | 4 | 10 | 10: card 0 `efa`, cards 1 to 9 `efa-only` | `amazon-linux-2027/arm64/nvidia-64k` | `EC2` |  |
| `p6e-gb200.36xlarge` | 4 | 17 | 5: card 0 without `InterfaceType` (ENA), cards 1, 5, 9 and 13 `efa-only` | `amazon-linux-2023/arm64/nvidia` | `EC2_LINUX` |  |

Each interface is at device index 0 of its card, in the subnet the stack creates, with `NodeSecurityGroupId` and `ClusterSecurityGroupId`. The GPU and network card counts come from the EC2 instance type tables ([accelerated computing specifications](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html), [network cards](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-eni.html)). The P6e-GB200 layout is the one the EC2 User Guide gives for that type, card 0 for ENA and one EFA-only interface on cards 1, 5, 9 and 13 ([multiple network cards](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-acc-inst-types.html)). As of 2026-12-13 that page gives no layout for `p7n-verarubin.88xlarge`; the template puts one interface on each of its 10 network cards. A launch template with device index 0 on several network cards is what the EKS guide's example for P6-B200 uses on cards 1 to 7 ([Manage EFA devices on Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/device-management-efa.html)).

The template resolves the AMI from `/aws/service/eks/optimized-ami/<KubernetesVersion>/<segment>/recommended/image_id` unless `NodeAmiId` is set. The access entry type follows the name a node registers under: Amazon Linux 2027 uses the instance ID by default, and an `EC2` entry gives the role the user name `system:node:{{SessionName}}`; Amazon Linux 2023 uses the private DNS name, and an `EC2_LINUX` entry gives `system:node:{{EC2PrivateDNSName}}` ([access entry types](https://docs.aws.amazon.com/eks/latest/userguide/creating-access-entries.html)). The EKS optimized Amazon Linux 2027 AMI is a public preview, published for Kubernetes 1.37 in `us-east-1` and `us-west-2`, and the notice calls it the preview AMI for Vera Rubin support ([EKS-optimized AL2027 Public Preview](https://github.com/awslabs/amazon-eks-ami/issues/2849)). Of Amazon Linux 2027, AWS says: "AL2027 is currently available for preview. It is intended for evaluation and testing only and is not recommended for production workloads" ([Amazon Linux 2027 known issues](https://docs.aws.amazon.com/linux/al2027/ug/known-issues.html)).

`Launched` records where and when a type passed the hardware procedure in [`tests/ultraserver-test.md`](./tests/ultraserver-test.md) from this template; an empty cell means no passing run is recorded for the type, and its row rests on the public pages linked here and on the template.

### Deploy

Deploy three stacks in this order: `cfn/eks-cluster-prerequisites.yaml`, `cfn/eks-cluster.yaml` with `KubernetesVersion=1.37`, then `cfn/eks-add-ultraserver-nodegroup.yaml`. The version is 1.37 because the third stack selects the node AMI by the cluster's version, and the Amazon Linux 2027 AMI is published for 1.37. EKS supports P6e-GB200 UltraServers from Kubernetes 1.33 ([EKS guide](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html)), so 1.37 serves both families.

Build the cluster in two Availability Zones of the Region that offer the system instance type, `AZ1` and `AZ2` below. They need not include the zone of the capacity: `eks-cluster.yaml` gives the prerequisites stack's private subnet to the cluster and puts the system node group in it, and UltraServer capacity can be in a zone that takes neither. As of 2026-12-13 the EC2 User Guide lists P6e-GB200 UltraServer Capacity Blocks in the Dallas Local Zone `us-east-1-dfw-2a` only ([Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)), and Amazon EKS does not accept a Local Zone subnet when a cluster is created, while nodes can run in a Local Zone ([Amazon EKS and Local Zones](https://docs.aws.amazon.com/eks/latest/userguide/local-zones.html)). The UltraServer stack therefore creates its own subnet in `UltraServerSubnetAZ` and associates it with `PrivateRouteTableId`. To use a Capacity Block in a Local Zone, opt in to the Local Zone first ([Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)). With `CLUSTER` set to the cluster name, `BLOCK` to the reservation ID of the Capacity Block and `TYPE` to the instance type the block reserves, for example `p7n-verarubin.88xlarge`:

```bash
BLOCK_AZ=$(aws ec2 describe-capacity-reservations --region "$AWS_REGION" --capacity-reservation-ids "$BLOCK" \
  --query 'CapacityReservations[0].AvailabilityZone' --output text)
out() { aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$1" \
  --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text; }

aws cloudformation create-stack \
  --stack-name $CLUSTER-prereq \
  --region "$AWS_REGION" \
  --template-body file://cfn/eks-cluster-prerequisites.yaml \
  --parameters \
    ParameterKey=PrimarySubnetAZ,ParameterValue=$AZ1 \
    ParameterKey=SecondarySubnetAZ,ParameterValue=$AZ2
aws cloudformation wait stack-create-complete --stack-name $CLUSTER-prereq --region "$AWS_REGION"

aws cloudformation create-stack \
  --stack-name $CLUSTER \
  --region "$AWS_REGION" \
  --template-body file://cfn/eks-cluster.yaml \
  --capabilities CAPABILITY_IAM \
  --parameters \
    ParameterKey=ClusterName,ParameterValue=$CLUSTER \
    ParameterKey=KubernetesVersion,ParameterValue=1.37 \
    ParameterKey=PrivateSubnetId,ParameterValue=$(out $CLUSTER-prereq PrivateSubnetId) \
    ParameterKey=ControlPlaneSubnetId,ParameterValue=$(out $CLUSTER-prereq ControlPlaneSubnetId) \
    ParameterKey=NodeSecurityGroupId,ParameterValue=$(out $CLUSTER-prereq NodeSecurityGroupId)
aws cloudformation wait stack-create-complete --stack-name $CLUSTER --region "$AWS_REGION"

aws cloudformation create-stack \
  --stack-name $CLUSTER-ultraserver \
  --region "$AWS_REGION" \
  --template-body file://cfn/eks-add-ultraserver-nodegroup.yaml \
  --capabilities CAPABILITY_IAM \
  --parameters \
    ParameterKey=ClusterName,ParameterValue=$CLUSTER \
    ParameterKey=KubernetesVersion,ParameterValue=1.37 \
    ParameterKey=ClusterEndpoint,ParameterValue=$(out $CLUSTER ClusterEndpoint) \
    ParameterKey=ClusterCertificateAuthority,ParameterValue=$(out $CLUSTER ClusterCertificateAuthority) \
    ParameterKey=ClusterServiceCidr,ParameterValue=$(out $CLUSTER ClusterServiceCidr) \
    ParameterKey=ClusterSecurityGroupId,ParameterValue=$(out $CLUSTER ClusterSecurityGroupId) \
    ParameterKey=VpcId,ParameterValue=$(out $CLUSTER-prereq VpcId) \
    ParameterKey=PrivateRouteTableId,ParameterValue=$(out $CLUSTER-prereq PrivateRouteTableId) \
    ParameterKey=NodeSecurityGroupId,ParameterValue=$(out $CLUSTER-prereq NodeSecurityGroupId) \
    ParameterKey=UltraServerSubnetAZ,ParameterValue=$BLOCK_AZ \
    ParameterKey=UltraServerInstanceType,ParameterValue=$TYPE \
    ParameterKey=UltraServerNodeCount,ParameterValue=0 \
    ParameterKey=CapacityReservationId,ParameterValue=$BLOCK \
    ParameterKey=CapacityReservationType,ParameterValue=capacity-block
aws cloudformation wait stack-create-complete --stack-name $CLUSTER-ultraserver --region "$AWS_REGION"
```

The new template takes the cluster's endpoint, certificate authority and service CIDR as parameters because a self-managed node gets no bootstrap data from EKS, so its `NodeConfig` names the cluster in full. `ClusterServiceCidr` is an IPv4 CIDR: the template is written for clusters with an IPv4 service CIDR, which is what `eks-cluster.yaml` creates. `ClusterSecurityGroupId` is the group EKS creates for the cluster and puts on the control plane's network interfaces and, unless a launch template brings security groups of its own, on the nodes of managed node groups, such as the system node group of `eks-cluster.yaml`; its default rules allow all traffic between the cluster and the nodes that carry it ([Amazon EKS security group requirements](https://docs.aws.amazon.com/eks/latest/userguide/sec-group-reqs.html), [launch templates for managed node groups](https://docs.aws.amazon.com/eks/latest/userguide/launch-templates.html)). The template attaches it to every network interface of a node, next to `NodeSecurityGroupId`. `UltraServerSubnetCidr` defaults to `10.0.48.0/20`, the fourth /20 block of the prerequisites stack's default `VpcCidr`, whose first three blocks that stack uses; with another `VpcCidr`, or for a second UltraServer stack in the same VPC, pass a free block. The cluster's authentication mode has to be `API` or `API_AND_CONFIG_MAP`, because the node role gets its access through an access entry; `eks-cluster.yaml` creates the cluster with `API`. [`docs/PARAMETERS.md`](./docs/PARAMETERS.md#eks-add-ultraserver-nodegroupyaml) lists every parameter of the template.

The Amazon VPC CNI (`aws-node`) reads the network interface limits of each instance type from a table built into it. At v1.23.3 (the default `vpc-cni` add-on version that `aws eks describe-addon-versions` returned for Kubernetes 1.37 on 2026-12-13 was `v1.23.3-eksbuild.2`), that table has no entry for `p7n-verarubin.88xlarge` or `p6e-gb200.36xlarge` ([vpc_ip_resource_limit.go](https://github.com/aws/amazon-vpc-cni-k8s/blob/v1.23.3/pkg/vpc/vpc_ip_resource_limit.go)). For a type that is missing, `aws-node` calls `ec2:DescribeInstanceTypes` when it starts and fails if the call does not return the type ([`FetchInstanceTypeLimits`](https://github.com/aws/amazon-vpc-cni-k8s/blob/v1.23.3/pkg/awsutils/awsutils.go#L2095-L2135)). `aws-node` makes the call with the node role unless the cluster gives the add-on an IAM role of its own, which `eks-cluster.yaml` does not ([Configure Amazon VPC CNI plugin to use IRSA](https://docs.aws.amazon.com/eks/latest/userguide/cni-iam-role.html)), and the template attaches `AmazonEKS_CNI_Policy`, which allows the call, to the node role ([AmazonEKS_CNI_Policy](https://docs.aws.amazon.com/aws-managed-policy/latest/reference/AmazonEKS_CNI_Policy.html)). What remains is that your account can describe the instance type. Check it before you deploy; an `InvalidInstanceType` error means it cannot:

```bash
aws ec2 describe-instance-types --region "$AWS_REGION" --instance-types $TYPE \
  --query 'InstanceTypes[0].NetworkInfo.MaximumNetworkCards'
```

A Capacity Block is zonal ([EKS node groups for Capacity Blocks](https://docs.aws.amazon.com/eks/latest/userguide/capacity-blocks.html)), which is why the stack creates the node subnet in `UltraServerSubnetAZ`. Create the stack with `UltraServerNodeCount=0` before the block starts: at 0 the stack creates everything except the Auto Scaling group. The EKS page gives the same rule for node groups: one created before its block is active starts with a desired capacity of 0. Once the block is active, update the stack with `COUNT` set to the number of instances the block reserves; the group's minimum, desired and maximum size are all `UltraServerNodeCount`:

```bash
aws cloudformation update-stack --stack-name $CLUSTER-ultraserver --region "$AWS_REGION" \
  --use-previous-template --capabilities CAPABILITY_IAM \
  --parameters ParameterKey=UltraServerNodeCount,ParameterValue=$COUNT \
    $(for k in ClusterName KubernetesVersion ClusterEndpoint ClusterCertificateAuthority ClusterServiceCidr \
        ClusterSecurityGroupId VpcId PrivateRouteTableId NodeSecurityGroupId NodeGroupName UltraServerInstanceType \
        UltraServerSubnetAZ UltraServerSubnetCidr CapacityReservationId CapacityReservationType NodeAmiId; do
        echo ParameterKey=$k,UsePreviousValue=true; done)
```

Run the same update with `COUNT=0` before the block ends; at 0 the stack removes the Auto Scaling group and its instances. Nothing else scales this group down: EKS schedules the scale-down of a managed node group on a Capacity Block ([EKS node groups for Capacity Blocks](https://docs.aws.amazon.com/eks/latest/userguide/capacity-blocks.html)), and this stack creates no scheduled action. The instances of an UltraServer Capacity Block that are still running begin terminating 60 minutes before the block's end time ([how Capacity Blocks work](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-how.html)), so finish the scale-down before that.

With the outputs `NodeLaunchTemplateId` and `NodeLaunchTemplateVersion` you can also launch an instance without the Auto Scaling group:

```bash
aws ec2 run-instances --region "$AWS_REGION" --launch-template \
  LaunchTemplateId=$(out $CLUSTER-ultraserver NodeLaunchTemplateId),Version=$(out $CLUSTER-ultraserver NodeLaunchTemplateVersion)
```

Every interface in the launch template carries the subnet, so the launch template alone is a complete launch. An Auto Scaling group does not use a launch template's subnet, because the group's own subnet settings take precedence ([launch templates for Auto Scaling groups](https://docs.aws.amazon.com/autoscaling/ec2/userguide/create-launch-template.html)); here the group's subnet is the same one. An instance launched with `run-instances` is not a resource of the stack and not a member of the Auto Scaling group, and it uses one instance of the reservation: terminate it and wait until the reservation's `AvailableInstanceCount` (`aws ec2 describe-capacity-reservations`) counts it again before you raise `UltraServerNodeCount` to the full count of the reservation, and terminate it before you delete the stack. A change to the launch template applies to instances launched after it, and running instances keep the version they started from.

### Software on the cluster

The stack installs no Kubernetes software. With a kubeconfig entry for the cluster (`aws eks update-kubeconfig --name $CLUSTER --region "$AWS_REGION"`) and Helm 3.10 or later, which `--set-json` needs, install the GPU Operator, the NVIDIA DRA driver and the EFA device plugin at pinned versions. `helm list -A` shows the releases the cluster already has. Do not install a second copy of one that is there: it runs with the values it was installed with, so compare them with the flags below (`helm get values <release> --namespace <namespace>`) before you rely on it:

```bash
helm install gpu-operator gpu-operator --repo https://helm.ngc.nvidia.com/nvidia --version v26.7.3 --namespace gpu-operator --create-namespace \
  --set driver.enabled=false --set toolkit.enabled=false --set migManager.enabled=false
helm install dra-driver-nvidia-gpu oci://registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu --version 0.5.1 \
  --namespace nvidia-dra-driver-gpu --create-namespace \
  --set resources.gpus.enabled=false --set resources.computeDomains.enabled=true
helm install aws-efa-k8s-device-plugin aws-efa-k8s-device-plugin --repo https://aws.github.io/eks-charts --version v0.5.35 --namespace kube-system \
  --set-json 'supportedInstanceLabels.values=["p7n-verarubin.88xlarge"]'
```

With its chart defaults, the GPU Operator runs the NVIDIA Kubernetes device plugin, which advertises `nvidia.com/gpu`, Node Feature Discovery, and GPU Feature Discovery, which sets `nvidia.com/gpu.clique`. `driver.enabled=false` and `toolkit.enabled=false` leave the GPU driver and the container toolkit to the AMI, as the EKS guide does for P6e-GB200, whose Amazon Linux 2023 accelerated AMI carries both. For P7n-VeraRubin these two values assume that the Amazon Linux 2027 `nvidia-64k` AMI carries both as well; as of 2026-12-13 the preview notice does not list the AMI's NVIDIA components. The test procedure reads both: in step 4 the device plugin advertises the GPUs it finds through the node's driver, and in step 6 a pod runs `nvidia-smi`, which its image does not contain and which is there only when the container runtime puts the driver's utilities into the container. `migManager.enabled=false` follows the same guide. Each of the three defaults to true in the chart.

The NVIDIA DRA driver provides the `ComputeDomain` resource and runs the IMEX daemons. The chart enables both `resources.gpus` and `resources.computeDomains` by default; `resources.gpus.enabled=false` leaves whole-GPU allocation to the device plugin, which is how NVIDIA's own Vera Rubin validation runs ([NVIDIA Vera Rubin Kubernetes blog](https://developer.nvidia.com/blog/making-kubernetes-ai-ready-for-nvidia-vera-rubin-on-day-one)).

The EFA device plugin advertises `vpc.amazonaws.com/efa`. Its DaemonSet requires a node's `node.kubernetes.io/instance-type` to be in `supportedInstanceLabels.values`, and at chart v0.5.35 the default list contains `p6e-gb200.36xlarge` but not `p7n-verarubin.88xlarge` ([chart values](https://github.com/aws/eks-charts/blob/master/stable/aws-efa-k8s-device-plugin/values.yaml)). `--set-json` replaces the whole list, so name every EFA instance type of the cluster in it, for example `'supportedInstanceLabels.values=["p7n-verarubin.88xlarge","p6e-gb200.36xlarge"]'`; on a cluster whose EFA nodes are all P6e-GB200, leave the flag out. Setting one entry with `--set 'supportedInstanceLabels.values[N]=...'` does not append to the list: Helm then renders every other entry as `null`.

For P6e-GB200, the EKS User Guide page [Use P6e-GB200 UltraServers with Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) gives the versions AWS documents for that family: GPU Operator 25.3.4 or later, NVIDIA DRA driver 25.8.0 or later and EFA device plugin 0.5.14 or later. Its DRA driver chart, `nvidia/nvidia-dra-driver-gpu`, is the name from before the project moved from `NVIDIA/k8s-dra-driver-gpu` to `kubernetes-sigs/dra-driver-nvidia-gpu` and renamed the chart `dra-driver-nvidia-gpu` ([upgrade guide](https://dra-driver-nvidia-gpu.sigs.k8s.io/docs/upgrade)). The same page offers the EFA DRA driver as the alternative to the EFA device plugin; run only one of the two on a node, because the page states that they cannot coexist on the same node.

The nodes carry no taint and no label of their own, so no pod needs a toleration to run on them. Select them with `node.kubernetes.io/instance-type`. The system nodes of `eks-cluster.yaml` are x86_64 (`SystemAmiType` defaults to `AL2023_x86_64_STANDARD`), so a pod whose image is built for arm64 only, such as an MPIJob launcher that uses the workers' image, needs that selector or `kubernetes.io/arch: arm64`.

### Container images

The template assumes no libfabric and no NCCL plugin on the host, so a job that runs NCCL over EFA brings both in its image, built for arm64. For Vera Rubin, the Amazon Linux 2027 preview notice names libfabric `2.7.0amzn4.0` and the AWS OFI NCCL plugin `1.23.0` as the versions container images need to get the expected NCCL throughput over EFA ([Amazon Linux 2027 preview notice](https://github.com/awslabs/amazon-eks-ami/issues/2849)). NCCL uses multi-node NVLink only when an IMEX domain is configured and operational for all the nodes of the NVLink domain ([NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)), which is what a ComputeDomain sets up for the pods that claim its channel.

[`tests/ultraserver-test.md`](./tests/ultraserver-test.md) is the hardware procedure for this template, from the deploy of the stack through a ComputeDomain on two nodes to the teardown.

### A cluster with `eks-add-gpu-nodegroup.yaml` stacks

This section and `tests/ultraserver-test.md` describe a cluster without `eks-add-gpu-nodegroup.yaml` stacks, and combining the two on one cluster is not covered here, for two reasons. That stack recognises device plugins only by its own release names, so it installs its `nvdp` NVIDIA device plugin release beside the GPU Operator's device plugin (section 10), and nothing in that install keeps `nvdp` off the UltraServer nodes, while the GPU Operator's DaemonSets tolerate the `nvidia.com/gpu` taint of the generic GPU nodes by default (`daemonsets.tolerations` in the chart's values); a node with NVIDIA GPUs can then run two NVIDIA device plugins. Both sides also install the EFA device plugin under the release name `aws-efa-k8s-device-plugin` in `kube-system`, with different values: the instance type list here, a toleration for the `nvidia.com/gpu` taint there. That stack leaves a release whose chart version matches its `EfaDevicePluginChartVersion` as it finds it and fails on any other version.

### Deleting

Delete the UltraServer stack first, then the cluster stack, then the prerequisites stack:

```bash
aws cloudformation delete-stack --stack-name $CLUSTER-ultraserver --region "$AWS_REGION"
aws cloudformation wait stack-delete-complete --stack-name $CLUSTER-ultraserver --region "$AWS_REGION"
aws cloudformation delete-stack --stack-name $CLUSTER --region "$AWS_REGION"
aws cloudformation wait stack-delete-complete --stack-name $CLUSTER --region "$AWS_REGION"
aws cloudformation delete-stack --stack-name $CLUSTER-prereq --region "$AWS_REGION"
```

Deleting the UltraServer stack removes the Auto Scaling group with its instances, the launch template, the access entry, the instance profile, the role and the subnet. The Auto Scaling group belongs to that stack, not to the cluster, so deleting the cluster first leaves the instances running, with their network interfaces in the UltraServer subnet and the security group of the prerequisites stack. Terminate instances you launched with `aws ec2 run-instances` before deleting the stack: they are not stack resources, their network interfaces keep the stack from deleting its subnet, and they run with the instance profile the stack deletes. The Helm releases and any `ComputeDomain` objects are not part of the stack and stay on the cluster.
