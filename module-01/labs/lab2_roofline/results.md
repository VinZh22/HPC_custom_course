# Lab 2 — Results

<!-- Results only (format decision 2026-07-17): measured numbers + their context.
     Paste from program/bench output. No prediction or interpretation sections —
     conceptual checks live in the module README self-check (MCQ). -->

## Measured

| Field | Value |
|---|---|
| Date / machine | 23/07/2026 / Docker in VM |
| CPU (`lscpu` Model name) | INTEL(R) XEON(R) PLATINUM 8558 |
| Compiler + flags (peakflops) | Same as before |
| `CPU_GHZ / SIMD_LANES_F64 / FMA_PORTS` used | 2.1 / 8 / 2 |
| Exact command | `python3 module-01/labs/lab2_roofline/bench.py` |

Bench output (the machine lines, `kernel=…` lines, dot prediction line, PASS):

```
peak_gflops=119.64 scalar_gflops=10.10 bw_gbs=12.87
theory_gflops=67.20 ridge_ai=9.294
kernel=dot_dram ai=0.1250 gflops=1.00
kernel=matmul_naive ai=64.0000 gflops=0.66
kernel=matmul_reordered ai=64.0000 gflops=9.01
kernel=matmul_blocked ai=64.0000 gflops=10.99
dot_predicted=1.61
plot=/workspace/test/HPC_custom_course/module-01/labs/lab2_roofline/roofline.png
dot_dram: predicted 1.61 GFLOP/s from the roofline, measured 1.00  (ratio 0.62)
PASS
```

## Evidence

- [x] `roofline.png` committed next to this file.
