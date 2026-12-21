# GPT Model Training on EKS with MegatronLM

This directory contains Kubernetes-specific instructions and templates for setting up and running GPT model training using MegatronLM on an EKS cluster.

## 1. Preparation

Before proceeding with GPT3 training setup, please follow the steps described in [../README.md](../README.md) to prepare your environment
The following example assumes that you have a PVC named `fsx-claim` and the `REPO_URI` environment variable is exported.

### 1.1 Determine Compute Resources

Before running the training, you need to determine the compute resources available on your EKS cluster nodes. This will help you set the correct resource limits for GPUs and EFA (Elastic Fabric Adapter) network interfaces.

Export the following environment variables based on your instance type:

```bash
# Example for p5.48xlarge
export INSTANCE_TYPE=p5.48xlarge
export GPU_PER_NODE=8
export EFA_PER_NODE=32
export NUM_NODES=2
```

You can refer to the following table to find the correct values for your instance type:

| Instance Type | GPUs | EFA Interfaces
|---------------|------|----------------
| p5.48xlarge   | 8    | 32
| p5e.48xlarge  | 8    | 32
| p5en.48xlarge | 8    | 16
| p6-b200.48xlarge | 8 | 8

### 2. Data Preprocessing

1. Run the following snippet to crete a job container that mounts the fsx volume and downloads the input datasets and vocabulary on it:

   #### Step 1: Create and Apply the Data Download Job

    Generate the `getdata-job.yaml` manifest from the template and apply it:

    ```bash
    envsubst < manifests/getdata-job.yaml-template > manifests/getdata-job.yaml
    kubectl apply -f manifests/getdata-job.yaml
    ```

   #### Step 2: Verify Job Creation

    List jobs to confirm creation:

    ```bash
    kubectl get jobs
    ```

    You should see an entry for `getdata-job` with information about its status, completions, and age. To get more details about the pods created by the job, run:

    ```bash
    kubectl get pods -l job-name=getdata-job
    ```

    This will show the pod(s) managed by the job. If you want to describe the job and see events or issues, use:

    ```bash
    kubectl describe job getdata-job
    ```

   #### Step 3: Monitor Job Progress

    Stream the logs to monitor download progress:

    ```bash
    kubectl logs -f job/getdata-job
    ```

    **Note:** You should be able to see output similar to the following once the downloads have completed successfully:

    ```text
    ...
    Saving to: 'gpt2-merges.txt'

         0K .......... .......... .......... .......... .......... 11% 19.2M 0s
        50K .......... .......... .......... .......... .......... 22% 55.9M 0s
       100K .......... .......... .......... .......... .......... 33% 57.3M 0s
       150K .......... .......... .......... .......... .......... 44% 66.1M 0s
       200K .......... .......... .......... .......... .......... 56%  106M 0s
       250K .......... .......... .......... .......... .......... 67%  132M 0s
       300K .......... .......... .......... .......... .......... 78%  139M 0s
       350K .......... .......... .......... .......... .......... 89%  133M 0s
       400K .......... .......... .......... .......... .....     100%  122M=0.007s

    2025-06-20 08:59:58 (62.9 MB/s) - 'gpt2-merges.txt' saved [456318/456318]

    total 940M
    drwxr-xr-x 2 root root   33K Jun 20 09:00 .
    drwxr-xr-x 5 root root   33K Jun 20 08:59 ..
    -rw-r--r-- 1 root root  446K Feb 18  2019 gpt2-merges.txt
    -rw-r--r-- 1 root root 1018K Feb 18  2019 gpt2-vocab.json
    -rw-r--r-- 1 root root  1.1G Jul 24  2021 oscar-1GB.jsonl
    Download completed.
    ```

   #### Step 5: Cleanup

    Once the job status is `Completed`, delete the job and its pod:

    ```bash
    kubectl delete -f manifests/getdata-job.yaml
    ```

2. Preprocess the data

    Launch the preprocessing job to convert the downloaded data for training.

    ```bash
    cat manifests/prepdata-job.yaml-template | envsubst > manifests/prepdata-job.yaml
    kubectl apply -f ./manifests/prepdata-job.yaml
    ```

    Check pods for `prepdata-job`:

    ```bash
    kubectl get pods -l job-name=prepdata-job
    ```

    Monitor the job's progress by streaming its logs:

    ```bash
    kubectl logs -f job/prepdata-job
    ```

    The expected log output from the above command should look similar to the following when preprocessing completes successfully:

    ```text
    ...
    -rw-r--r--  1 root root 3.4K Jun 14 02:55 pretrain_vision_classify.py
    -rw-r--r--  1 root root 3.5K Jun 14 02:55 pretrain_vision_dino.py
    -rw-r--r--  1 root root 4.8K Jun 14 02:55 pretrain_vision_inpaint.py
    -rw-r--r--  1 root root 8.2K Jun 14 02:55 pretrain_vlm.py
    -rw-r--r--  1 root root  824 Jun 14 02:55 pyproject.toml
    -rw-r--r--  1 root root 4.0K Jun 14 02:55 setup.py
    drwxr-xr-x  8 root root  200 Jun 14 02:55 tasks
    drwxr-xr-x  4 root root   67 Jun 14 02:55 tests
    drwxr-xr-x  6 root root 4.0K Jun 14 02:55 tools
    Data preprocessing completed.
    ```

    After the job status is `Completed`, clean up the job and its pod:

    ```bash
    kubectl delete -f prepdata-job.yaml
    ```

    Voilà! The preprocessing job has finished. You are now ready to proceed to the training step.

### 3. Distributed training

Now that the data is preprocessed, we will pretrain a GPT3 model MegatronLM.  Launch a PyTorchJob with the environment variables:

```bash
export TENSOR_PARALLEL=8
export PIPELINE_PARALLEL=1
export NUM_LAYERS=36
export HIDDEN_SIZE=4096
export NUM_ATTENTION_HEADS=32
export SEQ_LENGTH=2048
export MAX_POSITION_EMBEDDINGS=2048
export MICRO_BATCH_SIZE=1
export GLOBAL_BATCH_SIZE=288
cat manifests/pytorchjob.yaml-template | envsubst > manifests/pytorchjob.yaml
kubectl apply -f ./manifests/pytorchjob.yaml
```

The training starts running:

```bash
kubectl get pods
```

You should see one etcd and one worker pod.

```bash
NAME                    READY   STATUS      RESTARTS   AGE
etcd-7787559c74-wpcb9   1/1     Running     0          3m10s
megatron-worker-0       1/1     Running     0          3m10s
```

Log lines describing the iterations show that the training is working properly.

```bash
kubectl logs -f megatron-worker-0
```

An abbreviated sample log is shown below:

   An abbreviated sample log is shown below:

   ```text
   ...
   using torch.float16 for parameters ...
   ------------------------ arguments ------------------------
   accumulate_allreduce_grads_in_fp32 .............. False
   adam_beta1 ...................................... 0.9
   adam_beta2 ...................................... 0.95
   ...
   -------------------- end of arguments ---------------------
   setting number of micro-batches to constant 288
   > building GPT2BPETokenizer tokenizer ...
   > padded vocab (size: 50257) with 943 dummy tokens (new size: 51200)
   > initializing torch distributed ...
   > initialized tensor model parallel with size 8
   > initialized pipeline model parallel with size 1
   > setting random seeds to 1234 ...
   > compiling dataset index builder ...
   make: Entering directory '/workspace/Megatron-LM/megatron/core/datasets'
   ...
   time to initialize megatron (seconds): 15.424
   [after megatron is initialized] datetime: 2024-07-16 22:14:01
   building GPT model ...
   > number of parameters on (tensor, pipeline) model parallel rank (4, 0): 941594624
   ...
   > building train, validation, and test datasets ...
   > datasets target sizes (minimum size):
       train:      146484375
       validation: 5863680
       test:       11520
   ...
   iteration        1/  508626 | consumed samples:          288 | elapsed time per iteration (ms): 255940.5 | learning rate: 0.000E+00 | global batch size:   288 | loss scale: 4294967296.0 | number of skipped iterations:   1 | number of nan iterations:   0 |
   iteration        2/  508626 | consumed samples:          576 | elapsed time per iteration (ms): 243438.3 | learning rate: 0.000E+00 | global batch size:   288 | loss scale: 2147483648.0 | number of skipped iterations:   1 | number of nan iterations:   0 |
   iteration        3/  508626 | consumed samples:          864 | elapsed time per iteration (ms): 243344.4 | learning rate: 0.000E+00 | global batch size:   288 | loss scale: 1073741824.0 | number of skipped iterations:   1 | number of nan iterations:   0 |
   ...
   ```

   You can stop the training job by executing:

   ```bash
   kubectl delete -f ./pytorchjob.yaml
   ```

## P7-VeraRubin with Kubeflow Trainer

This section takes the place of sections 1 to 3 on P7-VeraRubin. It runs the GPT pretraining of section 3 with a smaller model on instances of one P7-VeraRubin UltraServer, where the GPUs of different instances exchange data over NVLink. It uses [Kubeflow Trainer](https://github.com/kubeflow/trainer) `v2.4.0` instead of the Kubeflow Training Operator named in [../README.md](../README.md), its own Dockerfile, and no EFA device.

### What you need

- Instances of one P7-VeraRubin UltraServer, which the [P7 product page](https://aws.amazon.com/ec2/instance-types/p7/) describes. An UltraServer consists of 18 instances, each with 4 Rubin GPUs and 2 Vera CPUs, and its 72 GPUs share one NVLink domain. `p7-verarubin.88xlarge` is for deployments within one UltraServer, and `p7n-verarubin.88xlarge` adds EFA for deployments that span UltraServers. The manifest accepts either instance type within one UltraServer. Both instance types are arm64.
- An NVIDIA driver of branch R620 or later on the nodes, because the NGC PyTorch container 26.11 is based on CUDA 13.5 and the [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) name R620 as its driver branch. The [EKS-optimized AL2027 public preview](https://github.com/awslabs/amazon-eks-ami/issues/2849) provides an NVIDIA arm64 AMI with 64 KB pages for Kubernetes 1.37.
- The NVIDIA DRA driver with ComputeDomains, and GPU Feature Discovery. A ComputeDomain is an object of the DRA driver that creates an IMEX channel for the pods of one job, and NCCL needs that channel to use NVLink between instances. GPU Feature Discovery labels every node with its NVLink domain (`nvidia.com/gpu.clique`), and the manifest uses the label to place all pods in one domain. [Use P6e-GB200 UltraServers with Amazon EKS](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-nvidia-ultraserver.html) describes both components for multi-node NVLink.
- An FSx for Lustre file system with a PersistentVolumeClaim, as in [../README.md](../README.md). The manifests mount it at `/fsx`.
- Kubeflow Trainer `v2.4.0`, installed and checked with the commands below. The overlay also installs JobSet, which Kubeflow Trainer uses to create the pods. A cluster that already has Kubeflow Trainer `v2.4.0` skips this step.

```bash
kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/manager?ref=v2.4.0"
kubectl wait --for=condition=Available --timeout=300s -n kubeflow-system deployment/kubeflow-trainer-controller-manager deployment/jobset-controller-manager
```

The two commands above run as printed. The commands of the following subsections, from the data preparation to the teardown, run in the namespace that holds the volume claim, because the manifests name no namespace.

### Build the image

The NGC PyTorch container 26.11 is the first release with general availability support for the NVIDIA Rubin GPU architecture, as the [release notes of the container](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-11.html) state, and it ships its own MPI, libfabric and NCCL plugin. `aws-megatron-lm-p7-verarubin.Dockerfile` leaves these in place and adds only Megatron-LM `core_v0.20.1` and its Python packages to that container.

Build and push the image from `examples/training/megatron-lm`. `REGISTRY`, the `aws-megatron-lm` repository and the registry login are those of section 2 of [../README.md](../README.md). A build on an x86_64 host needs QEMU emulation for arm64 in Docker.

```bash
export REPO_URI=${REGISTRY}/aws-megatron-lm:p7-verarubin
docker buildx build --platform linux/arm64 -f aws-megatron-lm-p7-verarubin.Dockerfile -t ${REPO_URI} --push .
```

### Prepare the data

Run the following commands in this directory (`kubernetes/gpt3`) and in the shell where you set `REPO_URI` in the build step, because the data Job template and the TrainJob template both read it. Set `FSX_PVC_NAME` to the name of your volume claim.

```bash
export FSX_PVC_NAME=fsx-claim
envsubst < manifests/data-job-p7-verarubin.yaml-template > manifests/data-job-p7-verarubin.yaml
kubectl apply -f manifests/data-job-p7-verarubin.yaml
kubectl wait --for=condition=complete --timeout=1800s job/data-job-p7-verarubin
kubectl logs job/data-job-p7-verarubin
```

If the Job fails, `kubectl wait` returns only after its timeout; `kubectl get job data-job-p7-verarubin` and the `kubectl logs` command show the failure earlier.

The Job downloads the OSCAR sample and the GPT-2 vocabulary and merge files into `/fsx/gpt2` and tokenizes the sample. The listing at the end of its log shows `my-gpt2_text_document.bin` and `my-gpt2_text_document.idx`, the two files the training reads. The Job requests one GPU because importing Megatron-LM loads the CUDA driver library, so `tools/preprocess_data.py` fails in a container without GPU access.

### Run the training

```bash
export NUM_NODES=2
export TENSOR_PARALLEL=8
export PIPELINE_PARALLEL=1
export NUM_LAYERS=24
export HIDDEN_SIZE=2304
export NUM_ATTENTION_HEADS=24
export SEQ_LENGTH=2048
export MAX_POSITION_EMBEDDINGS=2048
export MICRO_BATCH_SIZE=1
export GLOBAL_BATCH_SIZE=16
envsubst < manifests/trainjob-p7-verarubin.yaml-template > manifests/trainjob-p7-verarubin.yaml
kubectl apply -f manifests/trainjob-p7-verarubin.yaml
```

These values train the 1.7B model of the table in section 4 on two instances with 4 GPUs each. Tensor parallelism 8 splits every layer across all 8 GPUs, so the all-reduce of every layer crosses both instances.

The rendered file holds three objects. The ComputeDomain `megatron-p7-verarubin-compute-domain` creates the IMEX channel. The TrainingRuntime `megatron-p7-verarubin` holds the pod template: the image, 4 GPUs, the channel claim `compute-domain-channel`, the FSx volume at `/fsx`, a memory-backed `/dev/shm`, and affinity rules that put one pod on each instance and all pods in one NVLink domain. The TrainJob `megatron-p7-verarubin` runs `NUM_NODES` pods from that runtime. Kubeflow Trainer gives each pod the rendezvous variables `PET_NNODES`, `PET_NPROC_PER_NODE`, `PET_NODE_RANK`, `PET_MASTER_ADDR` and `PET_MASTER_PORT`, which `python3 -m torch.distributed.run` reads, so the command passes no rendezvous flags.

The arguments are those of `manifests/pytorchjob.yaml-template` with these differences:

- `--train-iters=50`, `--lr-decay-iters=45` and `--lr-warmup-iters=2` in place of the sample counts, as in appendix 4.2, so that the job ends after 50 iterations.
- `--eval-iters=0` and `--split=100,0,0`, as in appendix 4.1, so that the job only trains.
- `--bf16` in place of `--fp16`, because BF16 needs no loss scaling, so the first iterations are not skipped as they are in the fp16 sample log of section 3.
- No `--recompute-activations`, because a model of this size trains without recomputing activations.

The runtime sets `NCCL_MNNVL_ENABLE=1` so that NCCL uses NVLink between instances, `NCCL_CUMEM_ENABLE=1` because NCCL needs the CUDA cuMem API for that, `NCCL_NVLS_ENABLE=0` to turn NVLink SHARP off, as NVIDIA's Megatron-Bridge sets for every hardware recipe ([`COMMON_RECIPE_ENV_VARS`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/recipes/utils/environment_utils.py#L22-L27)), and `NCCL_DEBUG=INFO` for the log lines of the check below. Removing `NCCL_NVLS_ENABLE` lets NCCL decide. The other variables keep their values from `manifests/pytorchjob.yaml-template`, and no `FI_*` variable is set because the pods have no EFA device.

### Check the log

```bash
kubectl get pods -l jobset.sigs.k8s.io/jobset-name=megatron-p7-verarubin -o wide
kubectl get trainjob megatron-p7-verarubin
kubectl logs -l jobset.sigs.k8s.io/jobset-name=megatron-p7-verarubin --tail=-1 --prefix
```

The first command shows the state of each pod and its node, and the pods must be on different instances. A pod does not start until the IMEX daemon on its node is ready (see the [ComputeDomain guide](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/compute-domain-workloads.md)). `kubectl get trainjob` shows `Complete` at the end, or a `Failed` condition. Add `-f` to the `kubectl logs` command to follow the log while the job runs, and with more than five pods also `--max-log-requests` with the number of pods, because `kubectl` follows at most five streams by default. Check these lines:

- `NCCL_MNNVL_ENABLE=1` asks NCCL to use NVLink between instances, but NCCL can still start without that path and send the traffic between the pods over sockets, so check the NCCL lines of every run. Over multi-node NVLink, the log shows a communicator with `nRanks 8 nNodes 1 ... MNNVL 1` (for 2 instances) and `via P2P/MNNVL` on a channel between ranks of different pods. After a fallback to sockets, it shows `nNodes 2 ... MNNVL 0` and `via NET/Socket` between the pods. `Using network Socket` appears in both cases, because the pods have no EFA device. If NCCL stops with a warning that starts with `MNNVL (cliqueSize` and says `is available but not working on this system`, the IMEX channel is not usable in the pod.
- The job prints the NVLink data counters of `nvidia-smi nvlink -gt d` before and after the training. They grow on every GPU, but they also grow from traffic between the GPUs of one instance, so the NCCL lines of the first item decide whether the traffic between instances used NVLink.
- Megatron-LM logs `> initialized tensor model parallel with size 8`.
- The last pod (`megatron-p7-verarubin-node-0-1-...` with two instances) logs one line per iteration, for iterations 1 to 50. Each line has a timestamp, `iteration` with the iteration number, `lm loss`, `number of skipped iterations` and `number of nan iterations`. Megatron-LM prints these lines on the last rank only, so they are in the log of the last pod.

### Stop and delete

Delete the TrainJob first and the ComputeDomain only after the pods are gone. The same commands stop a running job.

```bash
kubectl delete trainjob megatron-p7-verarubin && kubectl wait --for=delete pod -l jobset.sigs.k8s.io/jobset-name=megatron-p7-verarubin --timeout=600s && kubectl delete computedomain megatron-p7-verarubin-compute-domain
kubectl delete trainingruntime megatron-p7-verarubin
kubectl delete job data-job-p7-verarubin
```

Do not run `kubectl delete -f manifests/trainjob-p7-verarubin.yaml` while the job runs: it deletes the ComputeDomain at the same time as the job, while the pods still use its IMEX channel.

## 4. What's next?

The example is based on the GPT3 example from MegatronLM's [repository](https://github.com/NVIDIA/Megatron-LM/blob/main/examples/pretrain_gpt.sh). You can modify `NUM_ATTENTION_HEADS`, `NUM_LAYERS`, and `HIDDEN_SIZE`  based on the Table 1 (Page 8) of the document [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) to change the model size. You can also run the following commands to launch training for different model sizes before submitting a job as follows: `NUM_LAYERS=64 HIDDEN_SIZE=8192 NUM_ATTENTION_HEADS=48 sbatch  3.distributed-training.sbatch`

| Model size | Parameters                                                |
|------------|-----------------------------------------------------------|
| 1.7B       | `NUM_ATTENTION_HEADS=24 HIDDEN_SIZE=2304 NUM_LAYERS=24`   |
| 3.6B       | `NUM_ATTENTION_HEADS=32 HIDDEN_SIZE=3072 NUM_LAYERS=30`   |
| 7.5B       | `NUM_ATTENTION_HEADS=32 HIDDEN_SIZE=4096 NUM_LAYERS=36`   |
| 18.4B      | `NUM_ATTENTION_HEADS=48 HIDDEN_SIZE=6144 NUM_LAYERS=40`   |
| 39.1B      | `NUM_ATTENTION_HEADS=64 HIDDEN_SIZE=8192 NUM_LAYERS=48`   |
| 76.1B      | `NUM_ATTENTION_HEADS=80 HIDDEN_SIZE=10240 NUM_LAYERS=60`  |
| 145.6B     | `NUM_ATTENTION_HEADS=96 HIDDEN_SIZE=12288 NUM_LAYERS=80`  |
| 310.1B     | `NUM_ATTENTION_HEADS=128 HIDDEN_SIZE=16384 NUM_LAYERS=96` |

## 4. Appendix

### 4.1. Benchmark mode

To run in benchmark mode (i.e., train only, no validation and test), apply these changes to the `pretrain_gpt.py` arguments in `manifests/pytorchjob.yaml-template`:

```diff
-                - --eval-iters=40
-                - --split=98,2,0
+                - --eval-iters=0
+                - --split=100,0,0
```

Keep `--eval-interval`. Megatron-LM `core_v0.17.0` computes the number of evaluation samples as `(train_iters // eval_interval + 1) * eval_iters` even when `--eval-iters` is 0, so without it the job stops before the first iteration with `TypeError: unsupported operand type(s) for //: 'int' and 'NoneType'`.

Other incorrect settings cause this error message to appear in the training logs:

```text
Traceback (most recent call last):
  File "/workspace/Megatron-LM/pretrain_gpt.py", line 198, in <module>
    pretrain(train_valid_test_datasets_provider,
  File "/workspace/Megatron-LM/megatron/training.py", line 227, in pretrain
    = build_train_valid_test_data_iterators(
  File "/workspace/Megatron-LM/megatron/training.py", line 1283, in build_train_valid_test_data_iterators
    build_train_valid_test_data_loaders(
  File "/workspace/Megatron-LM/megatron/training.py", line 1244, in build_train_valid_test_data_loaders
    train_ds, valid_ds, test_ds = build_train_valid_test_datasets(
  File "/workspace/Megatron-LM/megatron/training.py", line 1214, in build_train_valid_test_datasets
    return build_train_valid_test_datasets_provider(train_val_test_num_samples)
  File "/workspace/Megatron-LM/pretrain_gpt.py", line 186, in train_valid_test_datasets_provider
    ).build()
  File "/workspace/Megatron-LM/megatron/core/datasets/blended_megatron_dataset_builder.py", line 56, in build
    return self._build_blended_dataset_splits()
  File "/workspace/Megatron-LM/megatron/core/datasets/blended_megatron_dataset_builder.py", line 76, in _build_blended_dataset_splits
    return self._build_megatron_dataset_splits(blend[0], split, self.sizes)
  File "/workspace/Megatron-LM/megatron/core/datasets/blended_megatron_dataset_builder.py", line 216, in _build_megatron_dataset_splits
    self.build_generic_dataset(
  File "/workspace/Megatron-LM/megatron/core/datasets/blended_megatron_dataset_builder.py", line 258, in build_generic_dataset
    dataset = cls(*args)
  File "/workspace/Megatron-LM/megatron/core/datasets/gpt_dataset.py", line 68, in __init__
    super().__init__(indexed_dataset, indexed_indices, num_samples, index_split, config)
  File "/workspace/Megatron-LM/megatron/core/datasets/megatron_dataset.py", line 42, in __init__
    assert num_samples > 0
AssertionError
```

### 4.2. Adjust training steps

By default, the training job specifies the number of samples, then the number of training steps equals to `--train_samples` / `--global-batch-size`. To directly specify the number of steps, apply these changes to the `pretrain_gpt.py` arguments in `manifests/pytorchjob.yaml-template`. Note that `samples` and `iters` are mutually exclusive.

```diff
-                - --train-samples=146484375
-                - --lr-decay-samples=126953125
-                - --lr-warmup-samples=183105
+                - --train-iters=50
+                - --lr-decay-iters=45
+                - --lr-warmup-iters=2
```

=======

Following the same pattern, you can train other models. Pretraining scripts for models like
Bert, ICT, and T5 are already included in the Megatron-LM container under `/workspace/Megatron-LM`.
