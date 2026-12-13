# UltraServer node group tests

The test that decides whether [`../cfn/eks-add-ultraserver-nodegroup.yaml`](../cfn/eks-add-ultraserver-nodegroup.yaml) gives a cluster working NVLink UltraServer nodes. Two instances of one UltraServer must join the cluster as arm64 nodes, the host's `nvidia-imex.service` must be masked, the nodes must advertise the GPU count of the instance type and one EFA device per EFA interface the template attaches, both nodes must carry the same `nvidia.com/gpu.clique` label, and one ComputeDomain must give a pod on each node an IMEX channel. The procedure does not send data between the instances, over NVLink or over EFA.

Run it on two `p7n-verarubin.88xlarge` instances of one `u-p7n-verarubinx72` UltraServer. Where `p6e-gb200.36xlarge` expects a different value, the step gives it.

The expected outputs follow from the template and from the documentation that README section 11 links. The `Launched` column of that section records the instance types that have passed this procedure. Run one step at a time, stop at the first step whose output differs from the expected one, and keep the terminal output of the whole run, because it is the record of the result. The blocks are written for bash.

You need:

- an EKS cluster with an IPv4 service CIDR whose authentication mode is `API` or `API_AND_CONFIG_MAP`, at the Kubernetes version the node AMI is published for (1.37 for `p7n-verarubin.88xlarge`). `cfn/eks-cluster-prerequisites.yaml` and `cfn/eks-cluster.yaml` create one ([README section 11](../README.md#deploy));
- on that cluster, no `eks-add-gpu-nodegroup.yaml` stack (README section 11 says why), no other `p7n-verarubin.88xlarge` or `p6e-gb200.36xlarge` node, because step 6 schedules its pods on any such node, and none of the three Helm releases of step 3;
- in the cluster's VPC, a route table that gives nodes without a public address a path to the cluster's endpoint, Amazon ECR and the other endpoints they call, a security group that allows all traffic between its members, and a free CIDR block for the node subnet. The prerequisites stack's outputs `PrivateRouteTableId`, which routes through a NAT gateway, and `NodeSecurityGroupId` are such a table and such a group;
- capacity for two instances of one UltraServer: a Capacity Block for the instance type, active by step 1;
- the AWS CLI, `kubectl`, and Helm 3.10 or later, because step 3 passes `--set-json`.

Placeholders:

```bash
export REGION=us-east-1                       # the Region of the capacity
export CLUSTER=eks-ultraserver                # name of the EKS cluster
export STACK=$CLUSTER-ultraserver             # the stack this procedure creates
export INSTANCE_TYPE=p7n-verarubin.88xlarge
export CR_ID=cr-0123456789abcdef0             # the Capacity Block
export CAPACITY_AZ=us-east-1a                 # its zone, the AvailabilityZone that describe-capacity-reservations prints for it
export SUBNET_CIDR=10.0.48.0/20               # a free block of the cluster's VPC
export ROUTE_TABLE_ID=rtb-0123456789abcdef0   # PrivateRouteTableId of the prerequisites stack
export NODE_SG=sg-0123456789abcdef0           # NodeSecurityGroupId of the prerequisites stack
```

Every command below runs from `architectures/amazon-eks`. Read the cluster's values and bind `kubectl` and `helm` to this cluster: `$K` and `$H` name the cluster's context in every call, so that no later command reaches another cluster of your kubeconfig. `out` prints one output of the stack this procedure creates:

```bash
cd architectures/amazon-eks
out() { aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
read -r CLUSTER_ARN ENDPOINT CA SERVICE_CIDR CLUSTER_SG VPC_ID K8S_VERSION AUTH_MODE <<<"$(aws eks describe-cluster \
  --region "$REGION" --name "$CLUSTER" --output text \
  --query 'cluster.[arn,endpoint,certificateAuthority.data,kubernetesNetworkConfig.serviceIpv4Cidr,resourcesVpcConfig.clusterSecurityGroupId,resourcesVpcConfig.vpcId,version,accessConfig.authenticationMode]')"
echo "$CLUSTER_ARN $K8S_VERSION $AUTH_MODE $VPC_ID $CLUSTER_SG $SERVICE_CIDR $ENDPOINT"
aws eks update-kubeconfig --region "$REGION" --name "$CLUSTER"
K="kubectl --context ${CLUSTER_ARN:?describe-cluster returned no cluster}"
H="helm --kube-context ${CLUSTER_ARN:?describe-cluster returned no cluster}"
$K cluster-info
```

**Expected:** one line with the cluster's ARN, the Kubernetes version (`1.37` for `p7n-verarubin.88xlarge`), `API` or `API_AND_CONFIG_MAP`, the VPC ID, the cluster security group ID, the service CIDR and the endpoint, then the context that `update-kubeconfig` wrote, and from `cluster-info` the same endpoint. A line with fewer than seven values, or `None` in place of the service CIDR, means the cluster cannot be used as it is: stop here, because every later step uses these values.

---

## Step 0: read the instance type, then deploy the stack with no instances

### 0a. The instance type's network cards

```bash
aws ec2 describe-instance-types --region "$REGION" --instance-types "$INSTANCE_TYPE" \
  --query 'InstanceTypes[0].NetworkInfo.{MaximumNetworkCards: MaximumNetworkCards, MaximumNetworkInterfaces: MaximumNetworkInterfaces, MaximumEfaInterfaces: EfaInfo.MaximumEfaInterfaces, NetworkCards: NetworkCards[].{NetworkCardIndex: NetworkCardIndex, MaximumNetworkInterfaces: MaximumNetworkInterfaces}}' \
  --output json
```

**Expected:** `MaximumNetworkCards` is `10` for `p7n-verarubin.88xlarge` and `17` for `p6e-gb200.36xlarge`, and `NetworkCards` has one entry per card, with its `NetworkCardIndex` and `MaximumNetworkInterfaces`. Keep this output with the test record, because it is what the interface layout in the template is compared against ([README section 11](../README.md#instance-types)).

What a different output means:

- `InvalidInstanceType`: the account cannot describe the type. `aws-node` on the node makes the same call when it starts ([README section 11](../README.md#deploy)), and the layout cannot be compared. Stop here.
- Fewer network cards than the highest `NetworkCardIndex` the template uses plus one (10 for `p7n-verarubin.88xlarge`, 14 for `p6e-gb200.36xlarge`): EC2 will reject the launch. More network cards: the template leaves the others without an interface, which is what it does on `p6e-gb200.36xlarge`.

### 0b. Deploy the stack

```bash
aws cloudformation create-stack --region "$REGION" --stack-name "$STACK" \
  --template-body file://cfn/eks-add-ultraserver-nodegroup.yaml \
  --capabilities CAPABILITY_IAM \
  --parameters \
    ParameterKey=ClusterName,ParameterValue="$CLUSTER" \
    ParameterKey=KubernetesVersion,ParameterValue="$K8S_VERSION" \
    ParameterKey=ClusterEndpoint,ParameterValue="$ENDPOINT" \
    ParameterKey=ClusterCertificateAuthority,ParameterValue="$CA" \
    ParameterKey=ClusterServiceCidr,ParameterValue="$SERVICE_CIDR" \
    ParameterKey=ClusterSecurityGroupId,ParameterValue="$CLUSTER_SG" \
    ParameterKey=VpcId,ParameterValue="$VPC_ID" \
    ParameterKey=PrivateRouteTableId,ParameterValue="$ROUTE_TABLE_ID" \
    ParameterKey=NodeSecurityGroupId,ParameterValue="$NODE_SG" \
    ParameterKey=UltraServerSubnetAZ,ParameterValue="$CAPACITY_AZ" \
    ParameterKey=UltraServerSubnetCidr,ParameterValue="$SUBNET_CIDR" \
    ParameterKey=UltraServerInstanceType,ParameterValue="$INSTANCE_TYPE" \
    ParameterKey=UltraServerNodeCount,ParameterValue=0 \
    ParameterKey=CapacityReservationId,ParameterValue="$CR_ID" \
    ParameterKey=CapacityReservationType,ParameterValue=capacity-block
aws cloudformation wait stack-create-complete --region "$REGION" --stack-name "$STACK"
aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query 'Stacks[0].Outputs[].[OutputKey,OutputValue]' --output text
aws eks describe-access-entry --region "$REGION" --cluster-name "$CLUSTER" \
  --principal-arn "$(out NodeRoleArn)" --query 'accessEntry.[type,username]' --output text
```

**Expected:** the wait returns without output, which means `CREATE_COMPLETE`, and the stack has five outputs:

```text
NodeRoleArn                 arn:aws:iam::<account>:role/<stack>-NodeRole-<suffix>
NodeAccessEntryType         EC2
UltraServerSubnetId         subnet-0123456789abcdef0
NodeLaunchTemplateId        lt-0123456789abcdef0
NodeLaunchTemplateVersion   1
```

There is no `NodeAutoScalingGroupName` output, because `UltraServerNodeCount=0` creates no Auto Scaling group. The access entry prints `EC2` and `system:node:{{SessionName}}` on `p7n-verarubin.88xlarge`; on `p6e-gb200.36xlarge` the output and the entry are `EC2_LINUX` and `system:node:{{EC2PrivateDNSName}}`. With this template's NodeConfig an Amazon Linux 2027 node registers under its instance ID, and `{{SessionName}}` is the instance ID in the node's role session, so the `EC2` entry gives the node the user name `system:node:<instance ID>`.

If `create-stack` itself is refused, its message names the parameter; `ClusterServiceCidr` is refused when the cluster has no IPv4 service CIDR. If the wait fails, read the reason before deleting anything:

```bash
aws cloudformation describe-stack-events --region "$REGION" --stack-name "$STACK" \
  --query 'StackEvents[?ResourceStatus==`CREATE_FAILED`].[LogicalResourceId,ResourceStatusReason]' \
  --output text
aws ssm get-parameter --region "$REGION" \
  --name /aws/service/eks/optimized-ami/1.37/amazon-linux-2027/arm64/nvidia-64k/recommended/image_id \
  --query Parameter.Value --output text
```

The first command prints the resource that failed and the reason. A reason on `NodeAccessEntry` that names the authentication mode means the cluster uses `CONFIG_MAP`; the template needs `API` or `API_AND_CONFIG_MAP`. A reason on `UltraServerSubnet` that names the CIDR block means `SUBNET_CIDR` overlaps an existing subnet or lies outside the VPC, and one that names the zone means the zone is not available to the account; a Local Zone has to be opted in first. For a reason that names the SSM parameter, the second command shows whether the Region has the AMI parameter: it prints an AMI ID such as `ami-0123456789abcdef0`, or fails. On P6e-GB200 the parameter path has `amazon-linux-2023/arm64/nvidia` in place of `amazon-linux-2027/arm64/nvidia-64k`.

---

## Step 1: launch two instances of the UltraServer

The stack now holds the subnet, the node role with its instance profile, the access entry and the launch template, and no instance. Once the Capacity Block is active, launch two instances in one of the two ways below. Both start two `$INSTANCE_TYPE` instances in `$CR_ID` and leave their IDs in `INSTANCE_IDS`. The instances run until step 7 removes them.

### 1a. Through the Auto Scaling group

```bash
aws cloudformation update-stack --region "$REGION" --stack-name "$STACK" \
  --use-previous-template --capabilities CAPABILITY_IAM \
  --parameters $(for k in ClusterName KubernetesVersion ClusterEndpoint ClusterCertificateAuthority \
      ClusterServiceCidr ClusterSecurityGroupId VpcId PrivateRouteTableId NodeSecurityGroupId NodeGroupName \
      UltraServerInstanceType UltraServerSubnetAZ UltraServerSubnetCidr CapacityReservationId \
      CapacityReservationType NodeAmiId; do
      printf 'ParameterKey=%s,UsePreviousValue=true ' "$k"; done) \
    ParameterKey=UltraServerNodeCount,ParameterValue=2
if aws cloudformation wait stack-update-complete --region "$REGION" --stack-name "$STACK"; then
  for i in $(seq 1 30); do
    INSTANCE_IDS=$(aws autoscaling describe-auto-scaling-groups --region "$REGION" \
      --auto-scaling-group-names "$STACK-ultraserver" \
      --query 'AutoScalingGroups[0].Instances[].InstanceId' --output text)
    [ "$(echo $INSTANCE_IDS | wc -w)" -eq 2 ] && break
    sleep 20
  done
  echo "instances: $INSTANCE_IDS"
else
  aws cloudformation describe-stack-events --region "$REGION" --stack-name "$STACK" --no-paginate \
    --query 'StackEvents[?ends_with(ResourceStatus, `_FAILED`)].[Timestamp,LogicalResourceId,ResourceStatus,ResourceStatusReason]' \
    --output text | head -5
fi
aws autoscaling describe-scaling-activities --region "$REGION" \
  --auto-scaling-group-name "$STACK-ultraserver" --include-deleted-groups \
  --query 'Activities[].[StartTime,StatusCode,StatusMessage]' --output text
```

**Expected:** `instances:` followed by two instance IDs such as `i-0123456789abcdef0`, and activities that read `Successful`. The group's name is the stack name followed by `-ultraserver`, the default `NodeGroupName`.

This template puts every interface at device index 0 of its own network card. The Auto Scaling user guide says that a launch template cannot specify duplicate device indexes across network interfaces ([launch templates for Auto Scaling groups](https://docs.aws.amazon.com/autoscaling/ec2/userguide/create-launch-template.html)), while the launch template that the EKS guide gives for managed node groups and self-managed nodes on P6-B200 uses device index 0 on each of the network cards 1 to 7 ([Manage EFA devices on Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/device-management-efa.html)). This step shows what an Auto Scaling group does with this template's layout for the instance type under test. If the update fails, the block prints the stack's newest failed events instead of the instances; copy the reason of the events of this update, and the `StatusMessage` of an activity that reads `Failed` or `Cancelled`, into the result. A message about capacity or permissions says nothing about the layout.

A stack whose update failed rolls back to `UltraServerNodeCount=0` by itself. Wait for the rollback and read how many instances the reservation can launch again before you use 1b:

```bash
aws cloudformation wait stack-rollback-complete --region "$REGION" --stack-name "$STACK"
aws ec2 describe-capacity-reservations --region "$REGION" --capacity-reservation-ids "$CR_ID" \
  --query 'CapacityReservations[0].AvailableInstanceCount' --output text
```

### 1b. With `aws ec2 run-instances` from the launch template

```bash
INSTANCE_IDS=$(aws ec2 run-instances --region "$REGION" --count 2 \
  --launch-template "LaunchTemplateId=$(out NodeLaunchTemplateId),Version=$(out NodeLaunchTemplateVersion)" \
  --query 'Instances[].InstanceId' --output text)
echo "instances: $INSTANCE_IDS"
```

**Expected:** `instances:` followed by two instance IDs such as `i-0123456789abcdef0`. The launch template holds the AMI, the instance type, the instance profile, the Capacity Block, every network interface with its subnet and both security groups, and the user data, so the call needs no other parameter. These instances do not belong to the stack; step 7 terminates them before the stack is deleted.

### 1c. Read the interfaces and wait for the nodes

```bash
aws ec2 wait instance-running --region "$REGION" --instance-ids $INSTANCE_IDS
for id in $INSTANCE_IDS; do
  echo "== $id"
  aws ec2 describe-instances --region "$REGION" --instance-ids "$id" \
    --query 'sort_by(Reservations[0].Instances[0].NetworkInterfaces,&Attachment.NetworkCardIndex)[].[Attachment.NetworkCardIndex,Attachment.DeviceIndex,InterfaceType]' \
    --output text
done
```

**Expected:** for each `p7n-verarubin.88xlarge` instance the ten lines `0 0 efa` and `1 0 efa-only` to `9 0 efa-only`. A `p6e-gb200.36xlarge` instance has the five lines `0 0 interface`, `1 0 efa-only`, `5 0 efa-only`, `9 0 efa-only` and `13 0 efa-only`. Further lines of the type `interface` at a device index above 0 are interfaces that the Amazon VPC CNI attached after the launch for pod addresses; they are not a deviation. If one of the lines named here is missing or has another type, the instance did not get the interfaces the launch template asks for: save the launch template (`aws ec2 describe-launch-template-versions --launch-template-id "$(out NodeLaunchTemplateId)" --versions "$(out NodeLaunchTemplateVersion)"`) and the instance's complete `describe-instances` output with the result.

Find the two nodes by their instance IDs and wait until they are ready:

```bash
for i in $(seq 1 40); do
  NODES=$($K get nodes -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.spec.providerID}{"\n"}{end}' \
    | grep -E "/($(echo $INSTANCE_IDS | tr ' ' '|'))\$" | cut -d' ' -f1 | tr '\n' ' ')
  [ "$(echo $NODES | wc -w)" -eq 2 ] && break
  sleep 30
done
echo "nodes: $NODES"
[ "$(echo $NODES | wc -w)" -eq 2 ] && $K wait --for=condition=Ready $(printf 'node/%s ' $NODES) --timeout=15m
```

**Expected:** `nodes:` followed by two node names, then `condition met` for both. The loop gives up after 20 minutes. With fewer than two names the wait does not run: stop here, because every later step reads `$NODES`. If both instances are `running` and a node is missing, the node has not registered: check that the access entry of step 0b has the type that README section 11 lists for the instance type, and read the kubelet's log on the instance (`journalctl -u kubelet`, through AWS Systems Manager Session Manager).

---

## Step 2: check the nodes and the host IMEX service

### 2a. Ready, arm64, named by the instance ID, no taint

```bash
$K get node ${NODES:?step 1c found no nodes} -o wide -L kubernetes.io/arch
$K get node ${NODES:?step 1c found no nodes} -o jsonpath='{range .items[*]}{.metadata.name}{"\ttaints="}{.spec.taints}{"\n"}{end}'
```

**Expected:**

```text
NAME                  STATUS   ROLES    AGE   VERSION          ...   OS-IMAGE                       ...   ARCH
i-0123456789abcdef0   Ready    <none>   5m    v1.37.<patch>    ...   Amazon Linux 2027.<release>    ...   arm64
i-0fedcba9876543210   Ready    <none>   5m    v1.37.<patch>    ...   Amazon Linux 2027.<release>    ...   arm64
```

The two names are the two instance IDs of step 1, because with this template's NodeConfig Amazon Linux 2027 registers a node under its instance ID. The second command prints `taints=` with nothing after it for both nodes: the template adds no taint, and a taint you see came from somewhere else and has to be recorded. On `p6e-gb200.36xlarge` the nodes run Amazon Linux 2023, so `OS-IMAGE` reads `Amazon Linux 2023.<release>` and the names are the instances' private DNS names. If a `p7n-verarubin.88xlarge` node has a private DNS name, compare the AMI the instance runs (`NodeAmiId`, or the AMI the launch template resolved) with the Amazon Linux 2027 AMI of README section 11.

### 2b. The host's `nvidia-imex.service` is masked

The second part of the template's user data runs `systemctl disable --now nvidia-imex.service` and `systemctl mask nvidia-imex.service`, and this step reads the result. NVIDIA's instruction for DRA-managed IMEX is to stop, disable and mask the host's own `nvidia-imex` service, because a host-managed IMEX daemon and DRA-managed ComputeDomains cannot share a node. Read the unit's state on both hosts with AWS Systems Manager Run Command; the template gives the node role the `AmazonSSMManagedInstanceCore` policy.

```bash
CMD_ID=$(aws ssm send-command --region "$REGION" --instance-ids $INSTANCE_IDS \
  --document-name AWS-RunShellScript \
  --parameters 'commands=["systemctl is-enabled nvidia-imex.service; systemctl is-active nvidia-imex.service; true"]' \
  --query Command.CommandId --output text)
for id in $INSTANCE_IDS; do
  aws ssm wait command-executed --region "$REGION" --command-id "$CMD_ID" --instance-id "$id"
  aws ssm get-command-invocation --region "$REGION" --command-id "$CMD_ID" --instance-id "$id" \
    --query '[InstanceId,StatusDetails,StandardOutputContent]' --output text
done
```

**Expected,** for each instance:

```text
i-0123456789abcdef0  Success  masked
inactive
```

The AWS CLI separates the three fields with tabs.

Read the two lines only when the second field is `Success`. `aws ssm wait` fails when the command has not reached `Success` after 100 seconds; `StatusDetails` then says how far it got, and the check is not evaluated, which is not a pass. A first line other than `masked` means the two commands of the user data did not take effect on that host: record the output and read `/var/log/cloud-init-output.log` on the host, which holds what the user data's script printed. `active` on the second line means the host's own IMEX daemon is running, and a ComputeDomain result from step 6 on that node does not count. `not-found` on the first line, or no first line before `inactive`, means the host has no `nvidia-imex.service` unit.

---

## Step 3: install the GPU Operator, the NVIDIA DRA driver and the EFA device plugin

The stack installs no Kubernetes software. This procedure is written for a cluster that has none of the three releases yet, and the first command shows what the cluster has. If one of them is already installed, do not install it again: record its chart version and its values (`$H get values <release> --namespace <namespace>`) with the result, because they are then part of what was tested, and leave it in place in step 7. Install the charts in this order, with the pinned versions of README section 11:

```bash
$H list -A
$H install gpu-operator gpu-operator --repo https://helm.ngc.nvidia.com/nvidia --version v26.7.3 --namespace gpu-operator --create-namespace \
  --set driver.enabled=false --set toolkit.enabled=false --set migManager.enabled=false
$H install dra-driver-nvidia-gpu oci://registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu --version 0.5.1 \
  --namespace nvidia-dra-driver-gpu --create-namespace \
  --set resources.gpus.enabled=false --set resources.computeDomains.enabled=true
$H install aws-efa-k8s-device-plugin aws-efa-k8s-device-plugin --repo https://aws.github.io/eks-charts --version v0.5.35 --namespace kube-system \
  --set-json 'supportedInstanceLabels.values=["p7n-verarubin.88xlarge"]'
```

The GPU Operator runs the NVIDIA device plugin, which advertises `nvidia.com/gpu`, and GPU Feature Discovery, which sets the `nvidia.com/gpu.clique` label. Its driver and toolkit installs are off because the node AMI is expected to carry both: the EKS guide for P6e-GB200 says so for the Amazon Linux 2023 accelerated AMI, and for the Amazon Linux 2027 AMI steps 4 and 6 read it. The NVIDIA DRA driver serves ComputeDomains only, and GPUs stay with the device plugin. The EFA chart's default list of instance types does not contain `p7n-verarubin.88xlarge` at chart v0.5.35, and its DaemonSet's node affinity is built from that list. `--set-json` replaces the whole list, so if the cluster has other EFA instance types, put every one of them in the array. On `p6e-gb200.36xlarge` leave the flag off: the type is in the chart's default list.

```bash
for n in ${NODES:?step 1c found no nodes}; do
  echo "== $n"
  $K get pods -A -o wide --field-selector spec.nodeName=$n | grep -E 'NAME|nvidia|gpu|dra|efa'
done
$K get deviceclasses
```

**Expected,** a few minutes after the installs:

- On each of the two nodes, all `Running` or `Completed`: a `nvidia-device-plugin-daemonset` pod and a `gpu-feature-discovery` pod of the GPU Operator, a `dra-driver-nvidia-gpu-kubelet-plugin` pod, and an `aws-efa-k8s-device-plugin` pod. No driver or toolkit pod, because both are disabled.
- `get deviceclasses` lists `compute-domain-daemon.nvidia.com` and `compute-domain-default-channel.nvidia.com`.

No `aws-efa-k8s-device-plugin` pod on a node means that the node does not match the DaemonSet's node affinity: compare the node's `node.kubernetes.io/instance-type` with the release's list (`$H get values aws-efa-k8s-device-plugin --namespace kube-system`). For a pod in `CrashLoopBackOff`, read its log; `exec format error` there means the image has no arm64 build. The `kubelet-plugin` DaemonSet selects nodes by labels that Node Feature Discovery and GPU Feature Discovery set, so its pod appears on a node after the GPU Operator has labelled the node.

---

## Step 4: the nodes advertise the GPUs and the EFA interfaces

```bash
WANT_GPU=4; WANT_EFA=10     # p6e-gb200.36xlarge: WANT_EFA=4
for i in $(seq 1 30); do
  ALLOC=$($K get node ${NODES:?step 1c found no nodes} --no-headers -o custom-columns=\
'NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,EFA:.status.allocatable.vpc\.amazonaws\.com/efa')
  [ "$(echo "$ALLOC" | grep -c -E "[[:space:]]${WANT_GPU}[[:space:]]+${WANT_EFA}\$")" -eq 2 ] && break
  sleep 30
done
echo "$ALLOC"
```

**Expected** on `p7n-verarubin.88xlarge`:

```text
i-0123456789abcdef0   4     10
i-0fedcba9876543210   4     10
```

`4` is the instance type's GPU count, and `10` is one EFA device for each `efa` and `efa-only` interface of step 1c. On `p6e-gb200.36xlarge` both columns read `4`: four GPUs and the four `efa-only` interfaces on cards 1, 5, 9 and 13; card 0 has no EFA. The loop gives up after 15 minutes and prints what the nodes advertise then. The numbers must be equal to these, not merely above zero. The GPU count is what the device plugin found through the node's driver: for `<none>` under `GPU`, read the log of the `nvidia-device-plugin-daemonset` pod on that node. For `<none>` under `EFA`, or a count other than the number of `efa` and `efa-only` lines of step 1c, read the log of the `aws-efa-k8s-device-plugin` pod on that node, which lists the devices it found.

---

## Step 5: both nodes are in one NVLink domain

```bash
$K get node ${NODES:?step 1c found no nodes} -L nvidia.com/gpu.clique
```

**Expected:** a `GPU.CLIQUE` column with the same value on both nodes, of the form `<ClusterUUID>.<CliqueId>`, for example `7b968a6d-c8aa-45e1-9e07-e1e51be99c31.1`. GPU Feature Discovery builds the value from the GPU fabric's cluster UUID and clique ID, and nodes with the same value can reach each other over multi-node NVLink. An empty column means GPU Feature Discovery has not set the label on that node; read its pod's log. Two different values mean the two instances are not in one NVLink domain. With these two nodes as the only eligible ones, the second pod of step 6 then stays `Pending`: launch two instances of the same UltraServer.

---

## Step 6: one ComputeDomain gives a pod on each node an IMEX channel

[`ultraserver-computedomain-check.yaml`](./ultraserver-computedomain-check.yaml) holds a ComputeDomain `ultraserver-cd` (`numNodes: 0`, `allocationMode: Single`) and a Job `ultraserver-cd-check` with two pods. Node affinity keeps the pods on `p7n-verarubin.88xlarge` and `p6e-gb200.36xlarge` nodes, pod affinity on `nvidia.com/gpu.clique` keeps them in one NVLink domain, and pod anti-affinity on `kubernetes.io/hostname` puts them on two nodes. Each pod requests one GPU and claims the ComputeDomain's channel through the ResourceClaimTemplate that the ComputeDomain names in `channel.resourceClaimTemplate.name`. Its container checks that `/dev/nvidia-caps-imex-channels/channel0` is a character device and that `nvidia-smi -L` lists a GPU, prints the `Fabric` section of `nvidia-smi -q`, prints `device checks passed` and sleeps for ten minutes. A readiness probe makes the pod ready only after those checks, so two ready pods mean that both passed, and the commands below run while both pods hold the channel. `create` fails if an object of these names exists, instead of taking it over.

```bash
$K create -f tests/ultraserver-computedomain-check.yaml
for i in $(seq 1 60); do
  S=$($K get job ultraserver-cd-check -o jsonpath='{.status.ready}/{.status.failed}')
  case "$S" in 2/|2/0|*/[1-9]*) break;; esac
  sleep 10
done
echo "ready/failed: $S"
$K get pods -l app=ultraserver-cd-check -o wide
$K get computedomain ultraserver-cd -o jsonpath='{.status}'; echo
$K get pods -A -l resource.nvidia.com/computeDomain -o wide
$K logs -l app=ultraserver-cd-check --prefix --tail=-1
```

**Expected:**

- `ready/failed: 2/` or `2/0`, which means two ready pods and no failed pod. The loop gives up after ten minutes.
- Two pods `Running`, on the two nodes of step 1 (the `NODE` column).
- The ComputeDomain status, on one line:

  ```text
  {"nodes":[{"cliqueID":"<ClusterUUID>.<CliqueId>","index":<n>,"ipAddress":"<IP address>","name":"<node A>","status":"<status>"},{"cliqueID":"<ClusterUUID>.<CliqueId>","index":<n>,"ipAddress":"<IP address>","name":"<node B>","status":"<status>"}],"status":"Ready"}
  ```

  The top-level `status` is `Ready`, `status.nodes` has two entries with the names of the two nodes of step 1, and both entries carry the same `cliqueID`, in the same `<ClusterUUID>.<CliqueId>` form as the label of step 5.
- Two IMEX daemon pods, `Running`, one on each of the two nodes.
- From each pod of the Job: `node:` and the node name, a listing of `/dev/nvidia-caps-imex-channels/` with one character device `channel0` (`crw-rw-rw- 1 root root <major>, 0 <date> channel0`), the line of `nvidia-smi -L` for its GPU, the `Fabric` section with `State` `Completed` and `Status` `Success`, and `device checks passed`.

What a different output means:

- A number above 0 after the slash in `ready/failed`: a pod failed, and its log ends where it failed. An error from `ls` means the claim did not bring the channel directory into the container. `FAIL: channel0 is not a character device` and `FAIL: nvidia-smi -L listed no GPU` name their check. `nvidia-smi: command not found` means the container runtime did not put the driver's utilities into the container; save the pod's description (`$K describe pod <pod>`) with the result.
- Fewer than two ready pods after ten minutes: `$K describe pod` names the reason for a pod that is `Pending`. A reason about pod affinity or anti-affinity means that fewer than two nodes with one `nvidia.com/gpu.clique` value can take a pod (step 5). For a reason about the resource claim, read the claim (`$K get resourceclaims`) and the log of the `dra-driver-nvidia-gpu-kubelet-plugin` pod on that node; a node serves one ComputeDomain at a time, and `$K get computedomains -A` lists them. A pod that is `Running` and not ready is still in its checks; its log shows how far it got.
- `status` `NotReady`, or fewer than two entries, while both pods are ready: read the IMEX daemon pods' logs (`$K logs -n nvidia-dra-driver-gpu -l resource.nvidia.com/computeDomain --tail=50`).
- `State` other than `Completed`, or `Status` other than `Success`: that GPU has not registered with the NVLink fabric.
- `nvidia-smi -q printed no Fabric section`: the driver on the node prints the fabric state under another heading. Save `$K exec <pod> -- nvidia-smi -q` with the result.

---

## Step 7: clean up

Delete the Job first and wait until its pods are gone. Do not use `delete -f`, which removes the ComputeDomain while the pods still hold claims made from its ResourceClaimTemplate:

```bash
$K delete job ultraserver-cd-check --timeout=120s
$K wait --for=delete pod -l app=ultraserver-cd-check --timeout=5m
$K get pods -l app=ultraserver-cd-check
```

**Expected:** `No resources found` from the last command. Only then delete the ComputeDomain:

```bash
$K delete computedomain ultraserver-cd --timeout=180s
$K get computedomains -A
```

**Expected:** `No resources found`. Only then uninstall the Helm releases that step 3 installed, and only those:

```bash
$H uninstall aws-efa-k8s-device-plugin --namespace kube-system
$H uninstall dra-driver-nvidia-gpu --namespace nvidia-dra-driver-gpu
$H uninstall gpu-operator --namespace gpu-operator
```

If the instances came from `run-instances` (1b), terminate them before you delete the stack: the stack does not own them, their network interfaces keep the stack from deleting its subnet, and its deletion removes the role and the access entry they run with. The command terminates every instance in `$INSTANCE_IDS`; check first that `echo $INSTANCE_IDS` prints exactly the two IDs of step 1:

```bash
aws ec2 terminate-instances --region "$REGION" --instance-ids $INSTANCE_IDS
aws ec2 wait instance-terminated --region "$REGION" --instance-ids $INSTANCE_IDS
```

Then delete the stack:

```bash
aws cloudformation delete-stack --region "$REGION" --stack-name "$STACK"
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$STACK"
```

**Expected:** the wait returns without output. Deleting the stack removes the Auto Scaling group with its instances (1a), the launch template, the access entry, the instance profile, the node role and the subnet. The cluster stays; README section 11 covers deleting a cluster that the templates of this directory created. Finish before the instances of the Capacity Block begin terminating, which for an UltraServer Capacity Block is 60 minutes before its end time ([how Capacity Blocks work](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-how.html)).

---

## Recording the result

A pass is every observation below on one cluster in one session. A check that was not evaluated is not a pass.

1. Step 0: the `describe-instance-types` output of 0a, a stack that reached `CREATE_COMPLETE` with its five outputs, and an access entry of type `EC2` (`EC2_LINUX` on P6e-GB200).
2. Step 1c: the interface lines of the instance type on both instances.
3. Step 2a: two `Ready` arm64 nodes without taint, named by their instance IDs on P7n-VeraRubin.
4. Step 2b: `Success`, `masked` and `inactive` on both hosts.
5. Step 4: `GPU 4` and `EFA 10` on both nodes (`4` and `4` on P6e-GB200).
6. Step 5: one `nvidia.com/gpu.clique` value on both nodes.
7. Step 6: `ready/failed: 2/` or `2/0` with the two pods on the two nodes of step 1, a ComputeDomain `Ready` with those two nodes under one `cliqueID`, and in both pods `channel0`, a `Completed` and `Success` fabric state and `device checks passed`.

Record whether the instances came from the Auto Scaling group (1a) or from `run-instances` (1b), the stack event or scaling activity message if 1a failed, and the chart version and values of any Helm release that was already installed. Add the Region and the date to the instance type's `Launched` cell in [README section 11](../README.md#instance-types) only when all seven passed.
