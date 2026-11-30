# Case cards: slow collectives

> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. Times are relative to the first line of each excerpt unless noted. Try the questions before reading the answer.

## Incident 1: Why is my all-reduce slower than before?

### A benchmark that ran slower with nothing failing

**Symptom.** A team's nightly NCCL benchmark ran slower from one night on, and nothing failed or timed out.

**Context.** The team runs nccl-tests every night on 16 p5en.48xlarge instances. From one night on, the AllGather bus bandwidth fell to about 41 to 44 GB/s, against 45 to 46 GB/s before, on two code branches and four operating systems. A 16-node run gave equal numbers with two versions of the network plugin. A newly built 16-node cluster with the same machine image did not show the drop. The team then moved two suspect hosts into a small cluster and ran 2-node AllGather tests on pairs of hosts. Each pair label names its two hosts, written here as A to F. The second run's header and its 2 GB and 4 GB rows are left out. The BW columns are in GB/s.

```text
2-node AllGather 0x7
Node Pair       Size       Size (B)     Count   Min BW     Avg BW     Max BW     Variance     Std Dev   
A-C             2GB        2147483648   5       40.893     40.916     40.929     0.000        0.016     
A-C             4GB        4294967296   5       41.046     41.056     41.062     0.000        0.006     
A-C             8GB        8589934592   5       41.123     41.134     41.139     0.000        0.007
...
D-C             2GB        2147483648   3       45.084     45.141     45.187     0.003        0.053     
D-C             4GB        4294967296   3       45.719     45.781     45.877     0.007        0.084     
D-C             8GB        8589934592   3       46.006     46.050     46.133     0.005        0.072 

2-node AllGather 0x7
B-E             8GB        8589934592   3       43.962     43.990     44.010     0.001        0.025   
...
F-E             8GB        8589934592   3       45.983     46.009     46.022     0.000        0.022 
```

**Questions.**

1. Nothing in these lines is an error. Which rows show the problem, and what do you compare them with?
2. Host C appears in one slow pair and one normal pair, and so does host E. Which hosts do you suspect, and which rows clear C and E?
3. The two plugin versions gave equal numbers, and the newly built cluster showed no drop. Which hypotheses do these two results make less likely, and what do they leave?

#### Answer: A benchmark that ran slower with nothing failing

**What was found.** Every pair that contained host A or host B ran slower than a pair of healthy hosts at the same size. Host A's pair was 9 to 11 percent slower (41.134 against 46.050 GB/s at 8 GB), and host B's about 4 percent (43.990 against 46.009 GB/s). Host C ran at the normal value with host D, and host E at the normal value with host F, so the slow pairs were slow because of A and B. Before the pair runs, two results had narrowed the search. Equal numbers with two plugin versions made a regression in the network plugin less likely, and a newly built cluster on the same image without the drop made the image less likely. That left a fault in particular hosts.

**What was done.** The team held hosts A and B out of the pool, and the nightly numbers returned to their earlier values. The case was closed as a hardware issue, with a follow-up about host A, the slower of the two.

**What stayed unknown.** What was wrong with the two hosts. The follow-up's result is not in the record.

**Answers.** (1) The Avg BW rows of the pairs with A and with B, compared with a pair of healthy hosts at the same size and with the earlier nightly value of 45 to 46 GB/s. (2) A and B. Rows D-C and F-E clear C and E, because each of them runs at the normal value with another host. (3) A regression in the plugin and a fault in the image become less likely. The remaining explanation is that particular hosts are slow, which the pair runs then tested.

**Tie to Incident 1.** In Incident 1 the bandwidth fell by more than half and the transport line named `Socket`. Here the drop was 4 to 11 percent. Neither case printed an error, and in both the change showed only against a healthy value: your healthy sweep in Incident 1, a pair of healthy hosts here.
