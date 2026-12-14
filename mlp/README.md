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
| v3 fast SiLU, gate held in shared memory, 16-row groups | 484 TFLOP/s | 654 TFLOP/s (same job: cuBLAS 634) | 653 TFLOP/s (same job: cuBLAS 636-638) | 2.14e-3 |
| v4 4-slot ring, silu(g) in registers, K-split | 572 (cuBLAS 581) | 664 (cuBLAS 621) | 662 (cuBLAS 625-626) | 2.14e-3 |
| v5 both phases in one launch | 547 (cuBLAS 567) | 637 (v4 658, cuBLAS 614) | 629 (v4 655, cuBLAS 621) | 2.14e-3 |
| v6 single launch for short prompts only | 537 (cuBLAS 558-560) | 629 (cuBLAS 603) | 630 (cuBLAS 612) | 2.14e-3 |

v4 at S=1024: 668 vs cuBLAS 617 TFLOP/s. At S=256 it loses, 376 vs 518.

Nodes and temperatures differ between jobs, so compare a version only with the cuBLAS run from the same job.

## Log

- **v1** ties cuBLAS. Nsight Compute: down keeps the tensor cores ~98% busy while active (776K cycles vs 763K ideal),
  gate/up only 84% (1825K vs 1526K). L2 is ~60% utilized, so it is not the limit.
- **v2 is a regression.** Fusing gate and up in registers removed epilogue work but phase 1 got slower (2012K cycles).
  Suspected cause: 64x128 WGMMAs read the x tile from shared memory twice, ~96 B/clk of operands + ~47 B/clk of TMA
  fills against a ~128 B/clk port. 64x256 needs ~80 + 47.
- **v3 finds the real v1/v2 epilogue cost**: in-kernel counters showed ~12.9K cycles per gate/up epilogue vs 1.8K for down.
  The difference was an IEEE-exact division in SiLU. Single-instruction ex2/rcp fixes it. (The v1 theory, a slow trip
  through L2, was wrong; the v2 tile was still slower in its main loop.)
- **Energy model** from `roofline`: tensor cores 0.82 pJ/FLOP, L2->SM ~17 J/TB, HBM ~79 J/TB. For S=4096 that predicts
  1.41 J per call; measured 1.39-1.42 J. At 700 W that is 2.0 ms, so joules bound throughput.
- **Ring depth**: 2 slots 55%, 3 slots 86%, 4 slots 98% tensor-core efficiency. Keep four.
- **Row groups** (S=4096, gate/up HBM reads): all rows 1.05 GB, 16-tile groups 0.78 GB, 8-tile groups 1.06 GB.
- **v4** keeps silu(g) as packed bf16 in 64 spare registers per thread, so both phases get a 4-slot ring. Tensor-core
  efficiency while active: gate/up 94%, down 98%. K-splitting a tile over 2 SMs helps S=512 (506 -> 572 TFLOP/s) but a
  4-way split of gate/up is counterproductive.
- **v5** (single launch, per-row dependencies) is slower than v4 for S >= 512: down tiles start out of step and stop sharing
  loads. At S=256 it helps, 480 vs 376 TFLOP/s for v4 (different jobs), because it removes a launch gap.
- **True clock**: cycle counter / global timer inside the kernel shows ~1330-1370 MHz under sustained load where NVML reports
  ~1490. The "% of peak/clk" column uses NVML and therefore understates real utilization.
- **v6** shows the single launch was not what helped v5 at S=256: one launch 475, two launches 468 TFLOP/s with the same
  K-split choice. The dependency tracking also slows long prompts (lead over cuBLAS 2.9% vs ~5.5% for v4). Dropped.
- **Multicast**: active idle 134 W; unicast L2 reads cost ~17 J/TB, loads multicast to SM pairs ~12 J/TB delivered.
  Weights are 2/3 of the 14.5 GB that SMs load at S=4096, so pairing could save up to ~5% of the energy.
