# Worked example: saving and an interruption on two g7.48xlarge (AIM347 lab)

Example values from the AIM347 workshop pages (Module 6; SmolLM2-1.7B, FSDP2
over 16 GPUs, EFA, SDPA attention), not a baseline for another cluster. They
come from a different session than the MFU example's recorded runs.

**Fault-free rate.** 76,839 tokens/s: the same job with no saves and no
profiler, over consecutive updates after warm-up.

**Two ways of saving**, each saving after updates 5, 20 and 40 to FSx for
Lustre (2,400 GiB). Each interval runs from the end of setup to the end of the
final flush and the closing synchronization across ranks, so it also holds the
data loader's start and two warm-up updates, which the fault-free rate leaves
out.

| Saving | Retained progress rate | Training goodput |
|---|---|---|
| Synchronous: training waits until the save is written | 24,473 tokens/s | 0.32 |
| Process mode (asynchronous, in a separate process) | 32,158 tokens/s | 0.42 |

**An interruption.** A process-mode run stopped after update 30 and resumed
from its last complete checkpoint. The command retained 2,620,160 targets, the
work through durable update 40 counted once, over 197.07 s including both
launches and both model loads: 13,296 tokens/s, goodput 0.17.

The goodput values are low partly because these runs are short: start-up and
warm-up weigh heavily against 40 updates. Compare ways of saving over the same
interval, as here, rather than reading one value on its own.
