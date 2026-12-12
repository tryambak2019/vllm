# PR #67794: GPTQ cutoff validation on sm_120

## Question

Does lowering the 4-bit GPTQ reconstruct cutoff from 64 to 32 improve the
`M=32,50,64`, `K=N=4096` kernels on an RTX PRO 6000 Blackwell Server Edition?

## Builds

- PR head: `f56fb3cd6691398bd0520d02fe1b51fad068d1c2`
- Image source: `8d1991504e96fca29364c4b498d28d3c9fbac281`
- GitHub Actions run:
  [47207494710](https://github.com/tryambak2019/vllm/actions/runs/47207494710)

The fused and reconstruct variants were built in `Release` mode for `sm_120`
from the same source tree. Each build forces one dispatch path so both can be
measured at every shape.

## Protocol

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`)
- Power limit: 600 W enforced / 600 W default
- Driver: 620.70.06
- PyTorch: `2.14.0+cu132`
- CUDA: 13.2
- CUPTI Python: 13.5.0
- Shapes: GPTQ 4-bit, `M={32,50,64}`, `K=N=4096`, group size 128
- Timing: FlashInfer CUPTI, CUDA graph, cold L2
- Stabilization: 60 seconds per arm
- Order: forced fused A, forced reconstruct, forced fused B
- Trials: seven medians of 100 repetitions per shape and arm
- Correctness limit: relative L2 below 0.01 against an FP32-dequantized
  reference

## Result

| M | Fused A | Reconstruct | Fused B | Fused mean | Reconstruct delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 40.1285 us | 57.6335 us | 40.0640 us | 40.0962 us | +43.74% |
| 50 | 52.5120 us | 62.2250 us | 52.6570 us | 52.5845 us | +18.33% |
| 64 | 53.9290 us | 62.9780 us | 53.9190 us | 53.9240 us | +16.79% |

All nine correctness checks passed. Maximum relative L2 error was
`0.0009798114`. Fused bookend drift was 0.161% at M=32, 0.276% at M=50, and
0.019% at M=64.

Forced fused was faster at every measured shape. In particular, PR #67794
would select reconstruct at M=50, where it was 18.33% slower on this GPU. This
result does not support a universal cutoff of 32 for every compute-capability
12.0 device.

## Artifacts

- [`fused-a.json`](fused-a.json)
- [`reconstruct.json`](reconstruct.json)
- [`fused-b.json`](fused-b.json)
- [`SHA256SUMS`](SHA256SUMS)

The first attempt lacked CUPTI timing and is intentionally excluded. These
artifacts are from the corrected fail-closed CUPTI/cold-L2 run only.
Operational metadata unrelated to validating the result is omitted.

AI assistance was used for the validation workflow, benchmark harness, and
analysis.
