# Lab 3 — Results

<!-- Results only (format decision 2026-07-17): measured numbers + their context.
     Paste from program/bench output. No prediction or interpretation sections —
     conceptual checks live in the module README self-check (MCQ). -->

## Measured

| Field | Value |
|---|---|
| Date / machine | 26/07/2026 |
| torch version | 2.13.0 |
| Exact command | `uv run module-01/labs/lab3_transformer_flops/bench.py` |

Bench output (config line, component lines, the three ratio lines, MFU line, PASS):

```
config: L=4 d=256 H=4 ff=1024 S=128 B=4 V=4096
qkv=2.013e+08 scores=3.355e+07 av=3.355e+07 out=6.711e+07 mlp=5.369e+08
block=8.724e+08 lm_head=1.074e+09
analytic_fwd=4.5634e+09 measured_fwd=4.56458e+09 ratio_fwd=1.0003
analytic_fwd_bwd=1.36902e+10 measured_fwd_bwd=1.36919e+10 ratio_fwd_bwd=1.0001
sixnd=1.28849e+10 sixnd_vs_exact=0.9412
mfu_100k_tok_s_h200=0.002704
PASS
```
