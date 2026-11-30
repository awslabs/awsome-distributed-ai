# Incident 5: recorded two-node application assertion and recovery

Follow one application assertion from the failing rank to the kernel log, then compare it with the restart on the same GPUs. These excerpts come from one Incident 5 run on two g7.48xlarge nodes with eight GPUs each. `node-A`, `node-B` and `GPU-A` identify the same hosts and faulting GPU throughout. Use the recorded times, process IDs and step indexes to match the lines.

The incident's job returned 1; the resume returned 0. All 16 ranks had new process IDs on the same hosts. Both nodes kept their boot IDs and all 16 GPU identities, every recovery action read `None` at the end, and the compute-process tables were empty. No GPU reset or node reboot happened in this incident.

## 1. Application error after checkpoint 200

```text
checkpoint saved: next_step=200 (step index)
Application validation: step=201; rank=0; host=node-A; GPU=GPU-A; PCI=00000000:57:00.0; pid=24208; timestamp=1793886267.407577
/pytorch/aten/src/ATen/native/cuda/TensorCompare.cu:112: _assert_async_cuda_kernel: block: [0,0,0], thread: [0,0,0] Assertion `batch validation condition failed` failed.
[rank0]: torch.AcceleratorError: CUDA error: device-side assert triggered
```

## 2. Matching kernel event and later teardown message

```text
2026-11-05T13:44:27.426665+00:00 node-A kernel: NVRM: Xid (PCI:0000:57:00): 43, pid=24208, name=python3, channel 0x00000002
2026-11-05T13:44:27.810188+00:00 node-A kernel: efa 0000:53:00.0 rdmap83s0: Failed to process command DEREG_MR (opcode 8) comp_status 7 err -22
```

## 3. Later error on the peer node

```text
[rank13]:[E1105 13:44:57.086954180 ProcessGroupNCCL.cpp:683] [Rank 13] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=607, OpType=_ALLGATHER_BASE, NumelIn=1, NumelOut=16, Timeout(ms)=30000) ran for 30016 milliseconds before timing out.
```

## 4. Current action after the failed processes ended

```text
index, uuid, pci.bus_id, gpu_recovery_action
0, GPU-A, 00000000:57:00.0, None
gpu_uuid, pid, process_name
```

In this run (PyTorch 2.9.0, CUDA 13.0, NVIDIA driver 595.91.07), the complete query returned eight distinct GPUs on node-A, all with action `None`, and a compute-process table with no rows. Both queries returned 0.

## 5. Fresh processes resume and save the next checkpoint

```text
Incident 5 may resume.
Resuming from last successful checkpoint: next_step=200 (step index).
AIM344 replica check: step=219; 16/16 checksums agree over the last 20 steps.
AIM344 replica check: step=399; 16/16 checksums agree over the last 20 steps.
checkpoint saved: next_step=400 (step index)
AIM344 replica check: step=419; 16/16 checksums agree over the last 20 steps.
Device workload completed: 220 collectives; 0 mismatches.
launcher_exit_code=0 (dimensionless)
```

## 6. Post-run checks preserve history

```text
0: [WARN] 0-nvidia-smi: Found 3 Xid message(s): Xid 43 (MONITOR/IGNORE)
1: [PASS] 0-nvidia-smi: nvidia-smi OK, 8 GPU(s) detected
0: [PASS] 0-nvidia-smi: nvidia-smi OK, 8 GPU(s) detected
```

## 7. Post-run topology checks

```text
0: [PASS] 3-topology-check: Topology OK: 8 GPUs, connectivity validated
1: [PASS] 3-topology-check: Topology OK: 8 GPUs, connectivity validated
```

## Interpret the sequence

The first application error and the kernel's Xid line name the same process. The peer's ranks later time out in the all-gather that the replica check uses. The target's EFA deregistration errors come after the assertion, while the failed processes are exiting. Because they come later, they do not show that an EFA reset started this incident. Keep such messages in the timeline, in their order, so that the diagnosis accounts for them.

A current action of `None` does not by itself show that the hardware is healthy. Here it came with the known application assertion, old processes that had ended, unchanged GPU identities and passing device checks, and a fresh-process run then completed correct work. That run saved checkpoint 400 and printed eleven 20-step agreement windows, all `16/16`. Check 0 listed three Xid 43 events from this boot: the assertion and two events already documented on this node before it. The resumed job added none. Check 3 passed on both nodes.
