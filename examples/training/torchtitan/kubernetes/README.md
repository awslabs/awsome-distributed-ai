# torchtitan on P7-VeraRubin with Kubeflow Trainer

This page describes how to run torchtitan on instances of one P7-VeraRubin UltraServer on Amazon EKS. The job is a Kubeflow Trainer `TrainJob`, the object that describes one training run, and it starts one pod with 4 GPUs on each instance. The GPUs of the instances talk to each other over multi-node NVLink.

[`torchtitan-p7-verarubin.yaml`](torchtitan-p7-verarubin.yaml) holds three objects. The `ComputeDomain` makes the NVIDIA DRA driver set up an IMEX channel, which lets a GPU reach the memory of GPUs in other instances of the same NVLink domain. The `TrainingRuntime` holds the pod template. The `TrainJob` runs that template on `NUM_NODES` instances.

## What you need

- A P7-VeraRubin UltraServer consists of 18 instances, each with 4 Rubin GPUs, and its 72 GPUs share one NVLink domain. The job runs on `p7-verarubin.88xlarge` or `p7n-verarubin.88xlarge` instances ([P7 product page](https://aws.amazon.com/ec2/instance-types/p7/)) of one UltraServer. Both instance types are arm64. The nodes need an NVIDIA driver of branch R620 or later, because the NGC PyTorch container 26.11 is based on CUDA 13.5 and the [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) name R620 as its driver branch.
- The NVIDIA DRA driver with ComputeDomains enabled, which creates the IMEX channel ([ComputeDomain workloads](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/compute-domain-workloads.md)), and NVIDIA GPU Feature Discovery, which labels each node with its NVLink domain in `nvidia.com/gpu.clique`. [Use P6e-GB200 UltraServers with Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) describes both components for multi-node NVLink.
- [Kubeflow Trainer](https://github.com/kubeflow/trainer) `v2.4.0`, which runs the TrainJob.

Install Kubeflow Trainer and wait until its two controllers are available. The overlay also installs JobSet, and a cluster that already has Kubeflow Trainer `v2.4.0` skips this step.

```bash
kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/manager?ref=v2.4.0"
kubectl wait --for=condition=Available --timeout=300s -n kubeflow-system deployment/kubeflow-trainer-controller-manager deployment/jobset-controller-manager
```

The manifest names no namespace, so its objects go to the namespace of your current `kubectl` context. Run every command below in the same namespace.

## The image

There is no image to build. The manifest uses NVIDIA's PyTorch container `nvcr.io/nvidia/pytorch:26.11-py3`, which has a linux/arm64 variant and includes torchtitan with its source tree under `/opt/pytorch/torchtitan`. NVIDIA's [release notes for 26.11](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-11.html) state that the containers support the NVIDIA Rubin GPU architecture starting in 26.11.

Early in the job log, torchtitan prints its version:

```text
torchtitan version: 0.2.2+git771b634d (0.0.0 means __version__ is not defined correctly).
```

`pip show torchtitan` in the container prints the same version. This is the copy that the container ships, built from commit `771b634d` of [pytorch/torchtitan](https://github.com/pytorch/torchtitan), not a torchtitan release. The [Slurm instructions](../slurm/README.md) of this example use release `v0.2.2`.

## Run the job

From the `examples/training/torchtitan` directory, set the number of instances and apply the manifest:

```bash
export NUM_NODES=2
envsubst < kubernetes/torchtitan-p7-verarubin.yaml | kubectl apply -f -
```

The TrainJob starts one pod per instance with 4 processes, one per GPU, and Kubeflow Trainer passes the rendezvous settings to `torch.distributed.run` in `PET_*` environment variables. Pod affinity on `nvidia.com/gpu.clique` keeps the pods in one NVLink domain, and pod anti-affinity on `kubernetes.io/hostname` puts each pod on its own instance.

Show the pods, the logs of all pods and the state of the job:

```bash
kubectl get pods -l jobset.sigs.k8s.io/jobset-name=torchtitan-p7-verarubin -o wide
kubectl logs -l jobset.sigs.k8s.io/jobset-name=torchtitan-p7-verarubin --tail=-1 --prefix
kubectl get trainjob torchtitan-p7-verarubin
```

The first command shows the state of each pod and the node it runs on, and the pods must be on different instances. A pod does not start until the IMEX daemon on its node is ready ([ComputeDomain workloads](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/compute-domain-workloads.md)). Add `-f` to the `kubectl logs` command to follow the log while the job runs. With more than five pods, also add `--max-log-requests` with the number of pods, because `kubectl` follows at most five streams by default.

## What to check in the log

`NCCL_MNNVL_ENABLE=1` asks NCCL to use NVLink between instances, but NCCL can still start without it and send the traffic between the pods over sockets, so check the NCCL lines of every run. A run over multi-node NVLink shows a communicator with `nRanks 8 nNodes 1 ... MNNVL 1` (for 2 instances) and `via P2P/MNNVL` on a channel between ranks of different pods. A run that fell back to sockets shows `nNodes 2 ... MNNVL 0` and `via NET/Socket` between the pods. `Using network Socket` appears in both, because the pods have no EFA device. If NCCL stops with a warning that starts with `MNNVL (cliqueSize` and says `is available but not working on this system`, the IMEX channel is not usable in the pod.

- The NVLink data counters (`nvidia-smi nvlink -gt d`) that the job prints before torchtitan starts and again after it exits grow on every GPU. They also grow from traffic between the GPUs of one instance, so the NCCL lines above decide whether the traffic between the instances used NVLink.
- For 2 instances, `Building device mesh with parallelism: pp=1, dp_replicate=1, dp_shard=8, cp=1, tp=1, ep=1`: FSDP shards the model over all 8 GPUs, so every training step moves data between the instances.
- Steps 1 to 10, each with a `loss:` value. Every rank logs its steps, so each step appears once per GPU. Then `Training completed` and `Process group destroyed`.
- `kubectl get trainjob torchtitan-p7-verarubin` shows `Complete`. A job that failed shows `Failed`.

## Environment variables

The runtime sets these variables in each pod. `NCCL_MNNVL_ENABLE=1` asks NCCL to use multi-node NVLink. `NCCL_CUMEM_ENABLE=1` makes NCCL allocate its buffers with the CUDA virtual memory API (cuMem), which multi-node NVLink requires. `NCCL_NVLS_ENABLE=0` turns off NVLink SHARP, the reductions in the NVLink switches, as NVIDIA's Megatron-Bridge sets for every hardware recipe ([`COMMON_RECIPE_ENV_VARS`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/recipes/utils/environment_utils.py#L22-L27)); remove it to let NCCL decide. `NCCL_DEBUG=INFO` prints the NCCL lines that the checks above read. `PYTORCH_ALLOC_CONF=expandable_segments:True` is the PyTorch memory allocator setting that the `run_train.sh` of torchtitan uses. The pods set no `FI_*` variable and request no EFA device, because the traffic stays inside the NVLink domain.

## The debug model and other configurations

The command of the manifest is `python3 -m torch.distributed.run -m torchtitan.train --module llama3 --config llama3_debugmodel`. The debug model is a small Llama 3 model for tests that trains for 10 steps. It reads its tokenizer and its training data from `tests/assets` under `/opt/pytorch/torchtitan`, the working directory of the pods, so it needs no Hugging Face token and no data preparation. To run another configuration, change `--module` and `--config` in the command of the manifest and provide the tokenizer and the dataset that this configuration reads.

## Stop and delete the job

Delete the TrainJob first, wait until its pods are gone, and then delete the ComputeDomain and the runtime. The same commands stop a job that is still running:

```bash
kubectl delete trainjob torchtitan-p7-verarubin && kubectl wait --for=delete pod -l jobset.sigs.k8s.io/jobset-name=torchtitan-p7-verarubin --timeout=600s && kubectl delete computedomain torchtitan-p7-verarubin-compute-domain
kubectl delete trainingruntime torchtitan-p7-verarubin
```

Do not use `kubectl delete -f` on the manifest while the job runs: it deletes the ComputeDomain together with the TrainJob, and the ComputeDomain must stay until the pods that use its IMEX channel are gone.
