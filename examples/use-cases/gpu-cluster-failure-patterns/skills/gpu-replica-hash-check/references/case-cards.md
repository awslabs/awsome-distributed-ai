# Case cards: wrong results with passing checks

> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. Times are relative to the first line of each excerpt unless noted. Try the questions before reading the answer.

## Incident 4: Can I trust the result of a job that finished cleanly?

### NaN on one node while every health check passes

**Symptom.** All eight GPUs of one node reported NaN gradients while the other three nodes of the same job ran cleanly, and every health check passed.

**Context.** A fine-tuning job on four ml.p5.48xlarge instances, one rank per GPU, ran as a SageMaker training job. The three blocks below come from three runs:

- The first job stopped about 49 minutes into training (first block).
- The customer reran the same configuration, and about 10 minutes into training, ranks 16 to 23, on another instance, stopped the same way (second block). The kernel log was clean, with no Xid or ECC error, and DCGM (NVIDIA's Data Center GPU Manager, which runs diagnostic tests on the GPUs), the EFA tests and the platform's health checks reported every node healthy.
- The provider then took one host out of service, and a retry with the same configuration ran for about 18 hours and completed (third block).

The first block uses `...nan...` for repeated NaN messages.

```text
  t+0s: RuntimeError: Rank 1, node node-A, device 1, iteration -1: Unexpected result nan (message='found NaN in local grad norm for bucket #0 in backward pass
  before data-parallel communication collective')
  t+0s: RuntimeError: Rank 0, node node-A, device 0, iteration -1: ...nan...
  t+1s: RuntimeError: Rank 2, device 2, iteration -1: ...nan...
  t+1s: RuntimeError: Rank 3, device 3, iteration -1: ...nan...
  t+4s: RuntimeError: Rank 7, device 7, iteration -1: ...nan...
  t+5s: RuntimeError: Rank 4, device 4, iteration -1: ...nan...
  t+5s: RuntimeError: Rank 5, device 5, iteration -1: ...nan...
  t+5s: RuntimeError: Rank 6, device 6, iteration -1: ...nan...
```

```text
  [t+10m06s] [process_command.py:142:launch] [INFO] RuntimeError: Rank 16, node node-B, device 0, iteration -1: Unexpected
  result nan (message='found NaN in local grad norm for bucket #0 in backward pass before data-parallel communication collective')
```

```text
Training    t+00:00:00  t+18:06:37 (65197.229 secs) Training image download completed. Training in progress.
Completed   t+18:09:41  t+18:09:41 (     0.0 secs) Training job completed
```

**Questions.**

1. Which boundary do the NaN ranks follow: one GPU, one node or the whole job? Which lines show it?
2. The two failing groups of ranks ran on different instances. What would you record for each node so that you could tell whether both instances ran on the same physical host?
3. If the records of question 2 show that both instances ran on the same physical host, would you roll back to the last checkpoint and rerun, or isolate the host? What would replacing one GPU of that host prove about the NaN?

#### Answer: NaN on one node while every health check passes

**What was found.** Both failing nodes were the same physical host, under two instance IDs. In each job the other three nodes had no NaN, and the health checks passed. The host's own records, which the customer could not see, later showed uncontained memory errors (Xid 95) and NVLink errors (Xid 74) on two of its GPUs ([NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)).

**What was done.** The provider took the host out of service, and the retry ran on other hardware and completed. In the provider's tests one GPU of the host failed a stress test and was replaced, and the host returned to service.

**What stayed unknown.** Whether the replaced GPU caused the NaN. The engineer who returned the host to service wrote that they "can't really say whether that logical GPU is the culprit". Why all eight GPUs of the node produced NaN when the host's records name two GPUs.

**Answers.** (1) One node: ranks 0 to 7 in the first job and ranks 16 to 23 in the second, while each job's other nodes ran cleanly. (2) The GPU UUIDs or serial numbers of each node, recorded at the failure. The same UUIDs under two instance IDs mean the same host. (3) Isolate the host and request a replacement. The same fault on the same host twice is a recurring fault, and rolling back to rerun on the same host repeats it. Replacing a GPU shows that the suspect part is gone. It shows that the part caused the NaN only if the same job then runs cleanly on the repaired host, and the record has no such run.

**Tie to Incident 4.** Each rank's NaN check caught the wrong values before the data-parallel collective, as the lab's per-step checksum caught one flipped bit. In both cases the checks that read GPU state passed. The recovery followed from which ranks had wrong values (one GPU in the lab, one node here) and which physical GPU or host they ran on.
