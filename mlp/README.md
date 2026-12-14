# Qwen3-8B MLP prefill on one H200

`y = down( silu(gate(x)) * up(x) )`, bf16 in and out, `x` = `[S, 4096]`, intermediate size 12288.
Real layer-0 weights; synthetic Gaussian `x` scaled by the layer's RMSNorm weight. Error is measured against an FP32 run.

    make && sbatch job.sh bin/roofline bin/baseline bin/kernel

| file | what |
|---|---|
| `baseline/qwen3-8b-mlp-prefill.cu` | `cublasGemmEx` x3 + SiLU*mul (the baseline to beat), and a naive tiled kernel |
| `kernels/qwen3-8b-mlp-prefill.cu` | the optimized kernel |
| `roofline/roofline.cu` | measured hardware ceilings |

## Roofline

Work is 302 MFLOP per token (S=4096: 1.237 TFLOP). Weights are 302 MB.

| ceiling | paper | measured |
|---|---|---|
| tensor core, bf16 | 989 TFLOP/s (4096 FLOP/clk/SM, 132 SMs, 1.83 GHz) | 826-854 TFLOP/s: 100% of 4096 FLOP/clk/SM, but at ~1590 MHz |
| HBM read | 4.8 TB/s | 4.30 TB/s |
| L2 read | - | 9.1 TB/s |

The per-clock peak is reachable. The clock is not: at full tensor-core load the 700 W power cap
drops the SM clock from 1980 to ~1590 MHz. So the real ceiling is **~850 TFLOP/s (1.46 ms at S=4096)**, and that is
with operands already in shared memory. Every byte moved from L2 or HBM spends power that then lowers the clock, so
reducing data movement matters even when no bandwidth limit is hit.

## Results (sustained, back-to-back)

| version | S=512 | S=2048 | S=4096 | rel. error |
|---|---|---|---|---|
| naive tiled | - | 6.5 TFLOP/s | - | 2.57e-3 |
| cuBLAS | 598 TFLOP/s | 644 TFLOP/s | 648 TFLOP/s (1908 us) | 2.58e-3 |
| v1 128x256, gate and up back to back | 487 TFLOP/s | 632 TFLOP/s | 628 TFLOP/s (same job: cuBLAS 632) | 2.14e-3 |
| v2 gate+up in one tile (2 x 64x128 accumulators) | 516 TFLOP/s | 609 TFLOP/s | 593-614 TFLOP/s (same job: cuBLAS 630) | 1.89e-3 |

Nodes and temperatures differ between jobs, so compare a version only with the cuBLAS run from the same job.

## Log

- **v1** ties cuBLAS. Nsight Compute: down keeps the tensor cores ~98% busy while active (776K cycles vs 763K ideal),
  gate/up only 84% (1825K vs 1526K). L2 is ~60% utilized, so it is not the limit.
- **v2 is a regression.** Fusing gate and up in registers removed epilogue work but phase 1 got slower (2012K cycles).
  Suspected cause: 64x128 WGMMAs read the x tile from shared memory twice, ~96 B/clk of operands + ~47 B/clk of TMA
  fills against a ~128 B/clk port. 64x256 needs ~80 + 47.
