# Lab 1 — Results

<!-- Results only (format decision 2026-07-17): measured numbers + their context.
     Paste from program/bench output. No prediction or interpretation sections —
     conceptual checks live in the module README self-check (MCQ). -->

## Measured

| Field | Value |
|---|---|
| Date / machine | 22/07/2026 / Docker in VM |
| CPU (`lscpu` Model name) | INTEL(R) XEON(R) PLATINUM 8558 |
| Compiler + flags | gcc 13.3.0, -O3 -march=native -g -Wall -Wextra |
| `DEFAULT_BS` used | 375 |
| Exact command | `uv run module-01/labs/lab1_matmul/bench.py` |

Bench output (the `variant=…` summary lines, speedup lines, and the PASS line):

```
n=1024      naive: best 3.267e+00 s     0.66 GFLOP/s
n=1024  reordered: best 2.382e-01 s     9.01 GFLOP/s
n=1024    blocked: best 1.954e-01 s    10.99 GFLOP/s
n=2048  reordered: best 2.485e+00 s     6.91 GFLOP/s
n=2048 blocked bs=64 : best 1.681e+00 s    10.22 GFLOP/s
n=2048 blocked bs=128: best 1.414e+00 s    12.15 GFLOP/s
n=2048 blocked bs=256: best 1.348e+00 s    12.74 GFLOP/s
n=2048 blocked bs=375: best 1.306e+00 s    13.15 GFLOP/s  <- best
n=2048 blocked bs=512: best 1.557e+00 s    11.04 GFLOP/s
n=2048 blocked bs=1024: best 2.333e+00 s     7.36 GFLOP/s
@1024 reordered vs naive:    13.7x  (target >= 4.0x)
@1024 blocked   vs naive:    16.7x  (target >= 6.0x, >= 6.0 GFLOP/s)
@2048 blocked vs reordered:  1.90x at bs=375  (target >= 1.2x, >= 8.0 GFLOP/s)
PASS
```

## Evidence

- [x] `measurements.json` written by bench.py and committed next to this file
      (Lab 2 reads it to place these kernels on the roofline).
- Optional: block-size sweep you tried for `DEFAULT_BS` (one line per bs):

```
(64, 128, 256, 375, 512, 1024)
```
