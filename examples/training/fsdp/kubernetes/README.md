# Run Distributed Training with PyTorch FSDP on Amazon EKS

These scripts provide an easy way to get started with multinode [FSDP](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html) training on EKS. It is designed to be as simple as possible, requires no data preparation, and uses a container image. If you would like to run FSDP with SLURM, please refer to [README.md](../slurm/README.md).

This document will run you through how to run Llama 3.1 8B model training with FSDP. You will also find in this folder manifests to run Llama 2(7B, 13B, 70B), Llama 3.1(8B, 70B), Llama 3.2(1B, 3B),  Mistral 8x7b and Mistral Mathstral. For SageMaker HyperPod EKS clusters, `HyperPodPyTorchJob` (HPTO) manifests are also available for Llama 3.1 8B and Llama 3.2 1B (see [section 4a](#4a-launch-llama-32-1b-training-with-hyperpod-hpto)).

## 0. Prerequisites

### 0.1. EKS Cluster

Before running this training, you'll need to create an Amazon EKS or a SageMaker HyperPod EKS cluster. Instructions can be found in [architectures](../../../../architectures), the [aws-do-eks](https://bit.ly/do-eks) project, or the [eks-blueprints](https://github.com/aws-ia/terraform-aws-eks-blueprints) project.

### 0.2. Connect to your EKS Cluster

Run the [aws eks update-kubeconfig](https://awscli.amazonaws.com/v2/documentation/api/latest/reference/eks/update-kubeconfig.html)  command to update your local kube config file (located at ~/.kube/config) with the credentials and configuration needed to connect to your EKS cluster using the kubectl command.

```bash
aws eks update-kubeconfig --name <EKS_CLUSTER_NAME>
```

You can verify that you are connected to the EKS cluster by running this commands:

```bash
kubectl config current-context
```

```
arn:aws:eks:us-west-1:xxxxxxxxxxxx:cluster/xxx-eks-cluster
```

### 0.3. Clone the awsome-distributed-ai reposource code

Clone this repo.

```
git clone https://github.com/awslabs/awsome-distributed-ai/
cd awsome-distributed-ai/examples/training/fsdp/kubernetes
```

### 0.4. Envsubst

If the [envsubst](https://github.com/a8m/envsubst) utility is not available in your environment, please install it, following the instructions appropriate for your operating system.

### 0.5. Kubeflow training operator

Deploy the Kubeflow training operator

```bash
kubectl apply -k "github.com/kubeflow/training-operator/manifests/overlays/standalone?ref=v1.9.1"
```

## 1. Build container image

Build a container image for this example using the code below:

```bash
export AWS_REGION=$(aws ec2 describe-availability-zones --output text --query 'AvailabilityZones[0].[RegionName]')
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export REGISTRY=${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/
pushd ../
docker build -f Dockerfile -t ${REGISTRY}fsdp:pytorch2.7.1 .
popd
```

The PyTorch FSDP container uses the [nccl-tests](https://github.com/awslabs/awsome-distributed-ai/blob/main/micro-benchmarks/nccl-tests/nccl-tests.Dockerfile) container as base.

## 2. Push container image to Amazon ECR

In this step we create a container registry if one does not exist, and push the container image to it.

```bash
# Create registry if needed
REGISTRY_COUNT=$(aws ecr describe-repositories | grep \"fsdp\" | wc -l)
if [ "$REGISTRY_COUNT" == "0" ]; then
        aws ecr create-repository --repository-name fsdp
fi

# Login to registry
echo "Logging in to $REGISTRY ..."
aws ecr get-login-password | docker login --username AWS --password-stdin $REGISTRY

# Push image to registry
docker image push ${REGISTRY}fsdp:pytorch2.7.1
```

## 3. Data

For this example, we'll be using the [allenai/c4](https://huggingface.co/datasets/allenai/c4) dataset. Instead of downloading the entire dataset, the `create_streaming_dataloaders` function will stream the dataset from [HuggingFace](https://huggingface.co/datasets), so there's no data prep required for running this training.

**For this dataset, we will need a Hugging Face access token**. First, create a [Hugging Face account](https://huggingface.co/welcome). Then [generate your access token with read permissions](https://huggingface.co/docs/hub/en/security-tokens). We will use this token and set it in our environment variables in the next step.

If you'd like to instead use your own dataset, you can do so by [formatting it as a HuggingFace dataset](https://huggingface.co/docs/datasets/create_dataset), and passing its location to the `--dataset` argument.

## 4. Launch Llama 3.1 8B training job

Generate the Kubernetes manifest and apply it to the cluster.

Create environment variables:

``` bash
cat << EOF > env_vars
export IMAGE_URI=${REGISTRY}fsdp:pytorch2.7.1
export INSTANCE_TYPE=<INSTANCE TYPE>
export NUM_NODES=<NUMBER OF NODES>
export GPU_PER_NODE=<NUMBER OF GPUS PER NODE>
export EFA_PER_NODE=<NUMBER OF EFA PER NODE>
export FI_PROVIDER=efa
export HF_TOKEN=<YOUR HF ACCESS TOKEN>
EOF
```

For reference, we are running the Llama 3.1 8B model on 4 x p5.48xlarge instances and below is the configuration of our environment variables:

``` bash
cat << EOF > env_vars
export IMAGE_URI=${REGISTRY}fsdp:pytorch2.7.1
export INSTANCE_TYPE=p5.48xlarge
export NUM_NODES=4
export GPU_PER_NODE=8
export EFA_PER_NODE=32
export FI_PROVIDER=efa
export HF_TOKEN=<YOUR HF ACCESS TOKEN>
EOF
```

Fill in `env_vars` and then source variables:

``` bash
source env_vars
```

Apply yaml:

``` bash
envsubst < llama3_1_8b-fsdp.yaml | kubectl apply -f -
```

EFA level variables are available for adjustment in fsdp.yaml-template
Keep FI_*values commented out for non-efa instances (G5, G4d, P3) or P5
Uncomment FI_* values for P4d instances

You can also adjust the training parameters in `TRAINING_ARGS` (for example, to train Llama 3.1 70B). Additional parameters can be found in `src/model_utils/arguments.py`. Note that we use the same directory for both `--checkpoint_dir` and `--resume_from_checkpoint`. If there are multiple checkpoints, `--resume_from_checkpoint` will automatically select the most recent one. This way if our training is interupted for any reason, it will automatically pick up the most recent checkpoint.

## 4a. Launch Llama 3.2 1B training with HyperPod (HPTO)

This section describes how to run a lightweight Llama 3.2 1B FSDP training job using a `HyperPodPyTorchJob` (HPTO) manifest. This is suitable for smaller GPU instances (e.g., g5.8xlarge) and requires a **SageMaker HyperPod EKS cluster**.

### Prerequisites

- A SageMaker HyperPod EKS cluster (the HPTO manifest uses the `sagemaker.amazonaws.com/v1` API group which is not available on vanilla EKS)
- The container image must be built using the `hpto` target of the Dockerfile, which includes `hyperpod-elastic-agent==1.1.2`:

``` bash
pushd ../
docker build -f Dockerfile --target hpto -t ${REGISTRY}fsdp:pytorch2.7.1-hpto .
popd
```

Push this image to ECR following the same steps in section 2.

### Launch the training job

Create environment variables:

``` bash
cat << EOF > env_vars
export IMAGE_URI=${REGISTRY}fsdp:pytorch2.7.1-hpto
export NUM_NODES=<NUMBER OF NODES>
export GPU_PER_NODE=<NUMBER OF GPUS PER NODE>
export EFA_PER_NODE=<NUMBER OF EFA PER NODE>
export HF_TOKEN=<YOUR HF ACCESS TOKEN>
EOF
```

For reference, this manifest was validated on 8 x ml.g5.8xlarge instances (1 GPU, 1 EFA per node):

``` bash
cat << EOF > env_vars
export IMAGE_URI=${REGISTRY}fsdp:pytorch2.7.1-hpto
export NUM_NODES=8
export GPU_PER_NODE=1
export EFA_PER_NODE=1
export HF_TOKEN=<YOUR HF ACCESS TOKEN>
EOF
```

Source variables and apply:

``` bash
source env_vars
envsubst < llama3_2_1b-fsdp-hpto.yaml | kubectl apply -f -
```

> **Note:** The manifest sets `FI_EFA_USE_DEVICE_RDMA=0` because g5 instances do not support GPUDirect RDMA. If you adapt this manifest for p4d/p5 instances, set this value to `1`.

### Monitor and stop

Monitor the HPTO job:

``` bash
kubectl get hyperpodpytorchjob
kubectl get pods
kubectl logs -f llama3-2-1b-fsdp-hpto-pods-0
```

Stop the job:

``` bash
envsubst < llama3_2_1b-fsdp-hpto.yaml | kubectl delete -f -
```

## 5. Monitor training job

To see the status of your job, use the commands below

```bash
kubectl get pytorchjob 
kubectl get pods 
```

```log
NAME               STATE     AGE
llama3-1-8b-fsdp   Running   5m38s
NAME                        READY   STATUS    RESTARTS   AGE
llama3-1-8b-fsdp-worker-0   1/1     Running   0          5m39s
llama3-1-8b-fsdp-worker-1   1/1     Running   0          5m39s
llama3-1-8b-fsdp-worker-2   1/1     Running   0          5m39s
llama3-1-8b-fsdp-worker-3   1/1     Running   0          5m39s
```

Each of the pods produces job logs. One of the pods is elected master during job initialization. Only this pod will show the progress of the training job in its log. To find out which pod is currently the master, run the command below.

```bash
kubectl logs llama3-1-8b-fsdp-worker-0 | grep master_addr=
```

```log
I0620 14:27:39.789000 1 torch/distributed/elastic/agent/server/api.py:525]   master_addr=llama3-1-8b-fsdp-worker-0
```

This shows that the pod `llama3-1-8b-fsdp-worker-0` is currently the master. To look at the current job logs, use the command below:

```bash
kubectl logs -f llama3-1-8b-fsdp-worker-0
```

```log
...
2025-06-20 14:17:10 I [train.py:103] Batch 90 Loss: 7.24291, Speed: 9.41 samples/sec, lr: 0.000010
2025-06-20 14:17:14 I [train.py:103] Batch 91 Loss: 7.27470, Speed: 8.94 samples/sec, lr: 0.000010
2025-06-20 14:17:17 I [train.py:103] Batch 92 Loss: 7.06632, Speed: 9.42 samples/sec, lr: 0.000010
2025-06-20 14:17:21 I [train.py:103] Batch 93 Loss: 7.17624, Speed: 8.96 samples/sec, lr: 0.000010
2025-06-20 14:17:24 I [train.py:103] Batch 94 Loss: 7.24291, Speed: 9.06 samples/sec, lr: 0.000010
2025-06-20 14:17:28 I [train.py:103] Batch 95 Loss: 7.13051, Speed: 9.05 samples/sec, lr: 0.000010
2025-06-20 14:17:32 I [train.py:103] Batch 96 Loss: 7.16901, Speed: 8.30 samples/sec, lr: 0.000010
2025-06-20 14:17:36 I [train.py:103] Batch 97 Loss: 7.50217, Speed: 8.51 samples/sec, lr: 0.000010
```

## 6. Stop training job

To stop the current training job, use the following command.

```bash
kubectl delete -f ./llama3_1_8b-fsdp.yaml
```

If you wish to launch a new job, you must first stop the previous one, even if it is in `Completed` state.

## 7. Run on P7-VeraRubin with Kubeflow Trainer

This section runs the `llama3_2_1b` configuration of this example (`models/llama3_2_1b.txt`) with FSDP on two or more instances of one P7-VeraRubin UltraServer, with the GPUs of the instances exchanging the FSDP traffic over multi-node NVLink. It uses the manifest `llama3_2_1b-fsdp-p7-verarubin.yaml`, which starts the job as a Kubeflow Trainer `TrainJob` and not as a `PyTorchJob`, so it does not need the training operator of section 0.5. A `TrainJob` is the job object of [Kubeflow Trainer](https://github.com/kubeflow/trainer): it starts the pods from a training runtime (`TrainingRuntime`) that holds the pod template, and it sets the `PET_*` variables from which `torch.distributed.run` forms one process group across the pods.

### 7.1. Prerequisites

- Instances of type `p7-verarubin.88xlarge` or `p7n-verarubin.88xlarge` in one UltraServer. Both types are arm64 and have 4 Rubin GPUs each, and the 72 GPUs of an UltraServer share one NVLink domain. The nodes need an NVIDIA driver of branch R620 or later, because the NGC PyTorch container 26.11 is based on CUDA 13.5 and the [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) name R620 as its driver branch.
- The NVIDIA DRA driver with ComputeDomains enabled and NVIDIA GPU Feature Discovery, as [Use P6e-GB200 UltraServers with Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) describes for multi-node NVLink. A ComputeDomain is an object of the DRA driver that creates an IMEX channel for the pods that claim it, and the IMEX channel is what lets processes on different instances share GPU memory over NVLink ([ComputeDomain guide](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/compute-domain-workloads.md)). GPU Feature Discovery labels each node with its NVLink domain in `nvidia.com/gpu.clique`, and the manifest places all pods on nodes with the same value.
- Kubeflow Trainer `v2.4.0`, installed with the commands below.
- An Amazon FSx for Lustre file system with a PersistentVolumeClaim. The job writes its checkpoints there.
- A Hugging Face access token, created as in section 3. The job streams `allenai/c4` from the Hugging Face Hub, so the pods need access to it, and without a token the requests of all ranks can reach the Hub's rate limit for anonymous clients.

Install Kubeflow Trainer and wait until its controllers are ready:

```bash
kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/manager?ref=v2.4.0"
kubectl wait --for=condition=Available --timeout=300s -n kubeflow-system deployment/kubeflow-trainer-controller-manager deployment/jobset-controller-manager
```

The overlay also installs JobSet. A cluster that already has Kubeflow Trainer `v2.4.0` skips this step.

Run the other commands of this section in the namespace that holds the volume claim, because the manifest names no namespace.

### 7.2. Build and push the container image

`REGISTRY`, the `fsdp` repository and the registry login are as in sections 1 and 2. Build the image for linux/arm64 and push it:

```bash
export IMAGE_URI=${REGISTRY}fsdp:p7-verarubin
pushd ../
docker buildx build --platform linux/arm64 --target base --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3 --build-arg REQUIREMENTS=requirements-p7-verarubin.txt -t ${IMAGE_URI} --push .
popd
```

`BASE_IMAGE` replaces the nccl-tests image with the NGC PyTorch container 26.11, which brings its own PyTorch, CUDA and NCCL and is the first release with general availability support for Rubin GPUs ([release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-11.html)). `REQUIREMENTS` makes pip install `src/requirements-p7-verarubin.txt` instead of `src/requirements.txt`; that file lists `datasets` and `transformers` and no torch, so the PyTorch of the container stays. `--target base` leaves out the HyperPod stage of section 4a. A build on an x86_64 host needs QEMU emulation in Docker for linux/arm64.

### 7.3. Launch the training job

Set `FSX_PVC_NAME` to the name of your volume claim and replace `<YOUR HF ACCESS TOKEN>` with your Hugging Face token, then render and apply the manifest:

```bash
export IMAGE_URI=${REGISTRY}fsdp:p7-verarubin
export NUM_NODES=2
export FSX_PVC_NAME=fsx-claim
export HF_TOKEN="<YOUR HF ACCESS TOKEN>"
envsubst < llama3_2_1b-fsdp-p7-verarubin.yaml | kubectl apply -f -
```

The manifest creates the ComputeDomain `fsdp-p7-verarubin-compute-domain`, the training runtime `fsdp-p7-verarubin` and the TrainJob `fsdp-p7-verarubin`. Kubeflow Trainer starts `NUM_NODES` pods, one per instance, each with 4 GPUs and the IMEX channel of the ComputeDomain. The job trains for 100 steps in one epoch (`--max_steps=100 --epochs=1`) and shards the model over all GPUs (`--sharding_strategy=full`), so every step moves data between the instances.

The run writes two checkpoints, `llama_v3-50steps` and `llama_v3-100steps`, of about 14 GB each, 28 GB in total, to `/checkpoints/fsdp-p7-verarubin` on the volume. The manifest passes no `--resume_from_checkpoint`, so a later run starts again from step 0 and overwrites them.

In the manifest, `NCCL_MNNVL_ENABLE=1` asks NCCL for multi-node NVLink, and `NCCL_CUMEM_ENABLE=1` makes NCCL allocate its buffers with the CUDA cuMem API, which multi-node NVLink requires. `NCCL_NVLS_ENABLE=0` turns NVLink SHARP off, as NVIDIA's Megatron-Bridge sets for every hardware recipe ([`COMMON_RECIPE_ENV_VARS`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/recipes/utils/environment_utils.py#L22-L27)); remove it to let NCCL decide. `NCCL_DEBUG=INFO` prints the NCCL lines that section 7.4 checks.

### 7.4. Check the job

```bash
kubectl get pods -l jobset.sigs.k8s.io/jobset-name=fsdp-p7-verarubin -o wide
kubectl get trainjob fsdp-p7-verarubin
kubectl logs -l jobset.sigs.k8s.io/jobset-name=fsdp-p7-verarubin --tail=-1 --prefix
```

The first command shows the state of each pod and its node. The pods must be on different instances, and a pod does not start until the IMEX daemon on its node is ready ([ComputeDomain guide](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/compute-domain-workloads.md)). Add `-f` to the `kubectl logs` command to follow the log, and with more than five pods also `--max-log-requests=${NUM_NODES}`, because `kubectl` follows at most five pods by default. `--prefix` puts the pod name in front of each line. Check these lines:

- NVLink between the instances. `NCCL_MNNVL_ENABLE=1` asks NCCL to use NVLink between the instances, but NCCL can still start without it and send the traffic between the pods over sockets, so check the NCCL lines of every run. Over multi-node NVLink, the log shows a communicator with `nRanks 8 nNodes 1 ... MNNVL 1` (for 2 instances) and `via P2P/MNNVL` on a channel between ranks of different pods. After a fallback to sockets, it shows `nNodes 2 ... MNNVL 0` and `via NET/Socket` between the pods. `Using network Socket` appears in both cases, because the pods have no EFA device. If NCCL stops with a warning that starts with `MNNVL (cliqueSize` and says `is available but not working on this system`, the IMEX channel is not usable in the pod.
- The NVLink data counters (`nvidia-smi nvlink -gt d`) that each pod prints before and after the training grow on every GPU. They also grow from traffic between the GPUs of one instance, so the NCCL lines above decide whether the traffic between the instances used NVLink.
- Training. The pod whose name starts with `fsdp-p7-verarubin-node-0-0` (rank 0) prints a `Batch <n> Loss:` line for each batch up to batch 99, then `Batch 99 Validation loss:`. `Writing checkpoint to /checkpoints/fsdp-p7-verarubin/llama_v3-50steps.` and `Writing checkpoint to /checkpoints/fsdp-p7-verarubin/llama_v3-100steps.` are each followed by `Completed checkpoint.`.
- End. Both pods end as `Completed`, and `kubectl get trainjob fsdp-p7-verarubin` shows `Complete`. A failed run shows the `Failed` condition.

### 7.5. Stop and delete the job

Delete the TrainJob first, wait until its pods are gone, and only then delete the ComputeDomain. Use the same order to stop a running job:

```bash
kubectl delete trainjob fsdp-p7-verarubin && kubectl wait --for=delete pod -l jobset.sigs.k8s.io/jobset-name=fsdp-p7-verarubin --timeout=600s && kubectl delete computedomain fsdp-p7-verarubin-compute-domain
kubectl delete trainingruntime fsdp-p7-verarubin
```

Do not run `kubectl delete -f` on the manifest while the job runs: it deletes the ComputeDomain together with the job.

## References

Llama 2 and  Llama 3.x models parameters are based on the values in the [Llama 2 paper](https://arxiv.org/abs/2307.09288) and [Llama 3 paper](https://arxiv.org/abs/2407.21783)

| Parameter            | Llama 2 7B | Llama 2 13B | Llama 2 70B | Llama 3.1 8B | Llama 3.1 70B | Llama 3.2 1B | Llama 3.2 3B |
|----------------------|------------|-------------|-------------|--------------|---------------|--------------|--------------|
| intermediate_size    | 11008      | 13824       | 28672       | 14336        | 28672         | 8192         | 11008        |
| num_key_value_heads  | 32         | 40          | 8           | 8            | 8             | 8            | 8            |
| hidden_width         | 4096       | 5120        | 8192        | 4096         | 8192          | 2048         | 3072         |
| num_layers           | 32         | 40          | 80          | 32           | 80            | 16           | 28           |
| num_heads            | 32         | 40          | 64          | 32           | 64            | 32           | 24           |
| max_context_length   | 4096       | 4096        | 4096        | 8192         | 8192          | 8192         | 8192         |
