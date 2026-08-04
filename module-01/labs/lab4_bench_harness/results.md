# Lab 4 — Results

<!-- Results only (format decision 2026-07-17): measured numbers + their context.
     Paste from program/bench output. No prediction or interpretation sections. -->

## Measured

| Field | Value |
|---|---|
| Date / machine | 2026-08-04 / `77ea31dc4185`, Intel Xeon Platinum 8558, 128 logical cores |
| Exact command | `MPLCONFIGDIR=/tmp/claude-1000/mpl uv run module-01/labs/lab4_bench_harness/bench.py` |

Bench output (the `[ ok ]` gate lines and PASS):

```
[ ok ] run_binary parses the lab-1 binary 
[ ok ] gflops() agrees with the C accounting 
[ ok ] best_of returns a keyed run 
[ ok ] arithmetic_intensity matches lab 2's convention 
[ ok ] roofline math is self-consistent 
[ ok ] plot_roofline regenerates the roofline 
PASS
```

(`MPLCONFIGDIR` is set only to silence matplotlib's unwritable-cache warning; it does
not affect the gate.)

`pytest module-01/labs/lab4_bench_harness -q` → `10 passed in 2.22s`.

## Evidence

- [x] `pytest module-01/labs/lab4_bench_harness` green (the API contract).
- [x] `roofline_v1.png` committed next to this file.
