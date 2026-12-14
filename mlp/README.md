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

## Result

Final kernel vs cuBLAS, TFLOP/s sustained (back-to-back calls), same GPU and same job (25254819):

| S | kernel | cuBLAS | difference |
|---|---|---|---|
| 8192 | 644 | 620 | +4% |
| 4096 | 651-663 | 618-619 | +5 to +7% |
| 2048 | 651-659 | 611 | +7 to +8% |
| 1024 | 633 | 602 | +5% |
| 512 | 538 | 565 | -5% |
| 256 | 467 | 499 | -6% |
| 128 | 332 | 358 | -7% |

Ranges: the v4 and final builds, which run the same algorithm at these lengths, so the spread is measurement noise (~1-2%).
Relative error vs FP32: 2.14e-3 (cuBLAS 2.58e-3; up is not rounded to bf16 before the multiply).
The naive tiled kernel reaches 6.5 TFLOP/s at S=2048. **For S <= 768 use cuBLAS.**

## Why it stops here

At S=4096 the kernel takes ~1.88 ms. The synthetic ceiling (no data movement at all) is ~1.47 ms, 820-854 TFLOP/s.

1. *Cycles are nearly used up.* While tiles run, tensor cores are busy 94% (gate/up) and 98% (down) of the time. Uneven
   tile counts per SM cost another ~4%.
2. *Power sets the clock.* The chip sits at its 700 W cap, at ~1330 MHz true clock. Measured energies predict
   1.01 J (tensor cores) + ~0.25 J (14.5 GB L2->SM) + ~0.07 J (1.3 GB HBM) = ~1.33 J per call, i.e. ~1.9 ms at 700 W. That is
   what we measure, so going faster requires moving fewer bytes, not better scheduling.
3. *The ways to move fewer bytes that were tried do not pay.* 192x256 tiles leave room for only 2-3 ring slots and starve;
   multicast to SM pairs halves throughput; regrouping rows already cut HBM reads and what is left is worth <= ~3%.

This is an argument from measurements, not a proof. The main open question is multicast: both implementations here delivered
only 4-5 TB/s (~5.6 TB/s needed). If that could be fixed, the energy model allows up to ~5%.

## Versions

TFLOP/s; cuBLAS from the same job in parentheses. Compare ratios, not absolute values: GPUs differ between jobs.

| version | S=512 | S=2048 | S=4096 |
|---|---|---|---|
| v1 producer-less WGMMA/TMA ring | 487 | 632 | 628 (632) |
| v2 gate+up in one tile | 516 (580) | 609 | 593-614 (630) |
| v3 fast SiLU, gate tile in shared memory | 484 | 654 (634) | 653 (636-638) |
| v4 4-slot ring, gate tile in registers, K-split | 572 (581) | 664 (621) | 662 (625-626) |
| v5 both phases in one launch | 547 (567) | 637 (614) | 629 (621) |
| v6 one launch for short prompts only | 537 (558-560) | 629 (603) | 630 (612) |
| v7 SM pairs, multicast weights | - | 307 (611) | 309 (618-619) |
| **final** = v4 + v6's split choice | 538 (565) | 651 (611) | 651 (618-619) |

v5 has no commit of its own; v6's source runs it with `BENCH_SINGLE=99999`.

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
- **v7** pairs SMs so each weight slot is read from L2 once and multicast to both. Correct, but half the speed (32% tensor-core
  efficiency, waiting on loads): delivery saturates at ~4-5 TB/s. Dropped.
- **Final** removes the pairing code. Its production kernels compile to exactly the instructions benchmarked as "v7 single".
