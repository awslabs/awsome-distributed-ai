# Case cards: Xid errors and missing GPUs

> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. Times are relative to the first line of each excerpt unless noted. Try the questions before reading the answer.

## Incident 5: Why did the job stop, and what needs restarting?

### Card C: the same Xid number, two different investigations

**Symptom.** A large training job stopped three times in about two hours. At each stop, one GPU on each affected node logged Xid 31. Either one node was affected, or two nodes of one group were affected in the same second. On each affected node, the other seven GPUs logged Xid 43 101 seconds later, and the rest of the job timed out waiting for them.

**Context.** A Mixture-of-Experts pre-training job on about 500 nodes of eight GPUs each, on a Kubernetes cluster, with expert-parallel groups of four nodes. Its expert-parallel communication library issues the GPU-to-GPU transfers itself over NVLink and the network, and prints its own timeout lines when a barrier does not complete. The record covers three stops:

- **First stop.** The first block below: the kernel log of `node-A` and the job's log.
- **Second stop.** The same pattern on other nodes: two nodes of one expert-parallel group, in the same second.
- **Third stop.** The same pattern on a different node whose rank number was the same as in the second stop.

In every case the faulting GPU was the node's GPU at PCI `b2:00` and the fault type was a page-table fault on a write (`FAULT_PDE ACCESS_TYPE_VIRT_WRITE`). The job ran again after each stop on the same cluster, and no node was replaced. The record of these three stops does not say how each run was restarted, which checkpoint it loaded, or whether it ran on the same set of nodes.

In the first block, parenthetical notes on the two barrier timeouts identify the waiting peers. The Xid 43 entry summarizes reports from seven GPUs, and the final line gives the application's error name.

```text
t+0s     NVRM: Xid (PCI:0000:b2:00): 31, pid=2567209, name=python, channel 0x00000015, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC4 GPCCLIENT_T1_10 faulted @ 0xae4_91f77000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_WRITE
t+100s   [default0]:DeepEP NVLink barrier timeout, tag: 7, nvl: 0, thread: 0, status: 1, signal: 7, phase: 1, target: 8, counter: 131282     (x7 GPUs, GPU6 missing)
t+100s   [default2]:DeepEP Gin barrier timeout, tag: 6, scaleout: 3, scaleup: 2, thread: 0, signal: 218652, target: 218653          (other EP nodes, each short by 1)
t+101s   Xid 43 on the other 7 GPUs
t+5m01s  c10::AcceleratorError: illegal memory access
```

The second block is from the same cluster, a different host (`node-B`), about a week later. The job stopped four times in two days with this node involved: twice its GPU at PCI `67:00` logged Xid 43 about 101 seconds before the node's other seven GPUs, and twice it logged nothing while the other seven logged Xid 43. The first three lines are the third of those stops. On this GPU, and on no other GPU of the node, the customer had also seen the Xid 31 signature of the fourth line (`GPC5 GPCCLIENT_T1_8`, a read) 36 times in four weeks, from different processes, and four Xid 13 lines, all at `GPC 5, TPC 4, SM 0`. The node had not been rebooted in that time. A deep health check of the node (DCGM diagnostic level 4 on all eight GPUs, EFA loopback, NCCL) passed. The last two lines are from the customer's own test program (`probe-A` replaces its name), which deliberately provokes faults on one streaming multiprocessor of one GPU; they are the customer's record that SM 88 is the location named in the earlier lines.

```text
t+0s     NVRM: Xid (PCI:0000:67:00): 43, pid=408917, name=python, channel 0x00000002
t+101s   NVRM: Xid (PCI:0000:58:00): 43, pid=408916, name=python, channel 0x00000002
t+101s   NVRM: Xid (PCI:0000:76:00): 43, pid=408918, name=python, channel 0x00000002
...      (the node's other five GPUs, same second)

(next day)
NVRM: Xid (PCI:0000:67:00): 31, pid=1912135, name=python3, channel 0x00000002, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC5 GPCCLIENT_T1_8 faulted @ 0x1c9_64b71000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ

(customer's test program, the day after)
NVRM: Xid (PCI:0000:67:00): 13, Graphics SM Warp Exception on (GPC 5, TPC 4, SM 0): Misaligned Address
NVRM: Xid (PCI:0000:67:00): 31, pid=3589068, name=probe-A, channel 0x00000002, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC5 GPCCLIENT_T1_8 faulted @ 0x80cc_41000000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ
```

**Questions.**

1. In the first block, which line comes first, and which GPU and which process does it name? What do the barrier timeouts on the other seven GPUs and on the other three nodes record, and what does the Xid 43 a second later record?
2. The [NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) gives `RESTART_APP` as the immediate action for Xid 31 and Xid 13, and says of Xid 31 that these are typically application-level bugs but can also be driver or hardware bugs. The second stop hit two nodes in the same second, and the third hit a different host than the second with the same rank number.
    - (a) Which of these facts argue for a fault in the application rather than in a GPU?
    - (b) Before you restart the job on that node, what do you read on the GPU itself?
    - (c) Which value would stop you from restarting only the application?
    - (d) What do you watch after the restart?
3. The second block shows the same Xid number on one GPU. Is `RESTART_APP` still the whole answer? Which facts separate `node-B` from `node-A`, and what would you ask for?

#### Answer: Card C: the same Xid number, two different investigations

**What was found.** The first stop's first record was the Xid 31 on one GPU of `node-A`: a write to an unmapped page by the job's own process (`name=python`). The other seven GPUs of the node then waited at the library's intra-node barrier for that GPU (`signal: 7, target: 8`). The other three nodes of the group waited at the inter-node barrier for the node (each `signal` one short of `target`). The Xid 43 on the seven GPUs a second later recorded that the job's work on those GPUs had stopped after a software-induced fault. After such an event, the catalog says, the application must terminate and the GPU itself remains healthy. The kernel lines do not record when those processes exited; the job's own error five minutes later is what the job logged. Four Xid 31 lines across the three stops shared one signature (the GPU at `b2:00`, channel `0x15`, a write to addresses in one range) but hit at different points of the computation. The customer's review of the library's source found a collision in the signal counters of its cached dispatch path, under which a receiver could accept a slot before its data had landed and forward corrupted destination ranks; the customer reported this collision as associated with the Xid failures and as resolved in a later commit of the library.

On `node-B`, the same Xid 31 number came from one GPU at one location (`GPC5 GPCCLIENT_T1_8`) 36 times in four weeks, with four Xid 13 at one SM, while the other seven GPUs of the node never logged either. The customer reported that when they shuffled the GPU-to-rank mapping, the fault followed the physical GPU. The customer's test of that SM found silently wrong results in bit-counting instructions on one lane, and a correct result on the neighbouring SM and on the other seven GPUs; ECC counts and remapped rows were zero. The platform's deep health check passed. The provider's own testing confirmed a hardware fault on that GPU.

**What was done.** For the first block, the job ran again after each stop on the same cluster, and no node was replaced; the customer reported the fix as a change to the application's communication library. The record does not say how each of the three runs was restarted or whether the fixed build then ran clean. For `node-B`, the customer cordoned the node and continued training without it; the provider took the host out of service, confirmed the fault in its own testing, and arranged the GPU's removal for the vendor's failure analysis.

**What stayed unknown.** No faulting kernel or program counter was captured for the Xid 31 of the first block, so the collision is the cause the customer's code review found, not one shown in a trace, and the record holds no run of the fixed build that completed. In a three-day window a week later, Xid 31 page faults on writes still appeared on 25 nodes of the cluster, 15 of them with one shared signature and moving between hosts; the record does not say which build of the library those nodes ran. For `node-B`'s GPU, the record ends with the removal arranged; whether it was removed, and what the failure analysis found, is not in it.

**Answers.** (1) The Xid 31 line, which names the GPU at PCI `0000:b2:00` and the process `python` (the job's rank on that GPU). The barrier timeouts record where the other GPUs and nodes waited, and for whom: the seven local GPUs are one signal short, so the missing GPU is the one that faulted; the other nodes are one short, so the missing node is this one. The Xid 43 records that the job's work on the other seven GPUs stopped after the fault; it does not by itself record when their processes exited.

(2) Two nodes faulted in the same second, and the same rank number faulted on different hosts. That points first to something the ranks share: the code and its data. Before restarting, match the 31 and 43 entries to the GPUs, processes and times in this stop. Then read the rest of the kernel log. Another 31 or 43 at a different time is a separate event. If you can't account for a line, keep the records and stop.

Read the GPU's current `GPU Recovery Action` in `nvidia-smi`. `None` means the driver requests no GPU recovery. `Reset`, `Reboot`, `Drain P2P` and `Drain and Reset` each call for more than an application restart. An unreadable field or `N/A` doesn't clear the GPU either. Before trying fresh processes, account for the errors, correct the application and check that the GPU is present and its ECC and remapped-row counters haven't changed. Don't reuse the failed CUDA context. Watch the new job for progress and agreement across ranks, and the kernel log for new Xid lines. These are the checks you'd make. The case records no such readings or completed run of the fixed build; it records the customer's library change and no node replacement.

(3) No. `node-B` has the same number, but from one GPU, at one location, repeatedly, over weeks and across processes, and the fault followed the physical GPU when the mapping changed. Those facts are what the catalog's "can also be … hardware bugs" looks like. The customer reported repeated failures on that physical GPU. The deep health check passed while the customer's targeted arithmetic test found wrong results, so that passing check did not exclude this fault. Ask for the host to be isolated and the GPU replaced, and record the GPU's UUID and serial so that a replacement instance can be checked against them.

**Tie to Incident 5.** In Incident 5 the job's first CUDA error leads you from a rank to a node to a GPU, and the kernel log's Xid together with the GPU's current recovery action decide whether a restart of the application is enough. Here the first record was the same Xid 31 that `RESTART_APP` covers, the other GPUs' Xid 43 and the other nodes' timeouts were consequences, no node was replaced, and the customer's fix was in the application. What the record does not show is the check the incident asks you to make: the recovery action read before the restart, and the fresh job watched after it. The second block is the exception the number alone does not show: one GPU, one location, every time. The pattern across time and across processes, not the Xid number, is what moved that recovery from the application to the hardware, as in Card A.

## Incident 6: Why did my job fail partway through training?

### Card A: a GPU that disappears on every boot

**Symptom.** After every boot, one of the instance's eight GPUs is missing, and the kernel log reports GPU errors.

**Context.** One p4de.24xlarge instance with 8 A100 GPUs, in an Auto Scaling group. The previous instance had run for 155 days before it was terminated. The group's new instance came up with 7 of 8 GPUs, and the customer terminated it about 30 minutes later. The next replacement landed on the same host and also came up with 7 of 8 GPUs. The lines below are from that replacement's kernel log, about 4 minutes after it launched, followed by `lspci` and the `nvidia-smi` result.

```text
t+0s  NVRM: Xid (PCI:0000:90:1d): 120, GSP kernel panic: unhandled state (2) @ pc:0x400bc74, aux:0x2
t+5s  NVRM: Xid (PCI:0000:90:1d): 119, Timeout after 6s of waiting for RPC response from GPU7 GSP! Expected function 4097 (GSP_INIT_DONE) sequence 0 (0x0 0x0).
t+5s  NVRM: Xid (PCI:0000:90:1d): 140, An uncorrectable ECC error detected (possible firmware handling failure) DRAM:18, LTC:0, MMU:0, PCIE:0
t+7s  NVRM: _kgspBootGspRm: unexpected WPR2 already up, cannot proceed with booting GSP
t+7s  NVRM: GPU 0000:90:1d.0: RmInitAdapter failed! (0x62:0x40:2015)
t+7s  NVRM: gpuClearFbhubPoisonIntrForBug2924523_GA100: FBHUB Interrupt detected. Clearing it.

90:1d.0 3D controller: NVIDIA Corporation GA100 [A100 SXM4 80GB] (rev a1)

Only 7 of 8 GPUs enumerate. Missing GPU is at PCI 00000000:90:1D.0 (RmInitAdapter failed).
```

**Questions.**

1. Which line comes first, and which GPU does it name?
2. What does each of the three Xid lines, 120, 119 and 140, report?
3. What would you record so that you could tell whether a replacement instance is on the same host?

#### Answer: Card A: a GPU that disappears on every boot

**What was found.** One A100, at PCI address 90:1D.0, failed driver initialization with uncorrectable DRAM ECC errors on every boot, so every instance on that host saw 7 of 8 GPUs. Terminating the instance did not help, because the replacement landed on the same host.

**What was done.** The provider took the host out of service, and the customer was asked to stop and start the instance so that it moved to other hardware.

**What stayed unknown.** Whether the workload was training or inference. Whether the host was repaired. Only its removal from service is recorded.

**Answers.** (1) The Xid 120 line, which names the GPU at PCI `0000:90:1d`. (2) Xid 120 reports a GSP kernel panic, 119 a GSP timeout and 140 uncorrectable ECC errors in DRAM. A fault that returns on every boot means the instance has to move to another host. (3) The GPU UUIDs and serial numbers before and after the replacement. The same identities mean the same host.
