# Dense BF16 peaks per GPU

MFU divides by the GPU count times the GPU's published BF16 Tensor Core rate
**without structured sparsity** (PaLM, arXiv:2204.02311, section 4.1 and
appendix B). Dense BF16 training cannot use a 2:4 sparse rate. These values come
from the AIM347 lab's `lib/workshop.py`, which records how each was derived.

| GPU (CUDA device name) | Instance | Dense BF16 TFLOP/s | Estimate? | Basis |
|---|---|---|---|---|
| NVIDIA RTX PRO 4500 Blackwell Server Edition | g7.48xlarge | 202.8 | yes | The datasheet lists "FP16 / BF16 Tensor Core 406 TFLOPS" without saying whether sparsity is included. 1,024 dense FLOP per SM per clock × 82 SMs × 2,415 MHz boost = 202.8, half of 406. A measured BF16 GEMM of about 167.6 TFLOP/s per GPU (the workshop's figure; the lab run in example-g7.md measured 167.9) exceeds the 101.4 a half rate would allow, which supports the full-rate assumption. |
| NVIDIA L40S | g6e | 362.05 | no | NVIDIA's L40S page: "BFLOAT16 Tensor Core TFLOPS 362.05 / 733*", "*With Sparsity". |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | g7e.48xlarge | 467.8 | yes | 1,024 × 188 SMs × 2,430 MHz boost. A measured BF16 GEMM of 429.1 TFLOP/s on g7e.12xlarge exceeds the 233.9 a half rate would allow. |

For another GPU, take the dense BF16 figure from the datasheet. When the
datasheet does not say whether its figure includes sparsity, derive the dense
rate from the architecture and report MFU as an estimate. Always state the
denominator next to an MFU value.
