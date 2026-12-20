#!/usr/bin/env python3
"""Lab 5 gate: Triton fused Bias + GELU + LayerNorm vs PyTorch eager.  PROVIDED."""
import json
import platform
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(LAB))

ROWS = 16384
D = 4096
WARMUP = 10
REPS = 30

MIN_SPEEDUP = 1.8
MIN_GBPS = 1800.0
GBPS_RAIL = 5200.0


def bench_cuda_fn(fn, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e-3)
    times.sort()
    return times[0], times[len(times) // 2]


def main():
    from common import bench as cb
    from fused_triton import fused_bias_gelu_ln

    torch.manual_seed(0)
    x = torch.randn(ROWS, D, device="cuda", dtype=torch.float32)
    b = torch.randn(D, device="cuda", dtype=torch.float32)
    w = torch.randn(D, device="cuda", dtype=torch.float32) + 1.0
    bln = torch.randn(D, device="cuda", dtype=torch.float32)

    def eager():
        return F.layer_norm(F.gelu(x + b, approximate="tanh"), (D,), w, bln, eps=1e-5)

    try:
        triton_best, triton_med = bench_cuda_fn(lambda: fused_bias_gelu_ln(x, b, w, bln, 1e-5))
    except NotImplementedError as e:
        print(f"fused_triton.py not finished: {e}")
        print("FAIL")
        return 1

    eager_best, eager_med = bench_cuda_fn(eager)
    eff_bytes = 2.0 * ROWS * D * 4.0
    eager_gbps = eff_bytes / eager_best / 1e9
    triton_gbps = eff_bytes / triton_best / 1e9
    speedup = eager_best / triton_best

    print(f"rows={ROWS} D={D} dtype=fp32 reps={REPS}")
    print(f"  pytorch_eager: best={eager_best:.4e} s  eff_bw={eager_gbps:7.1f} GB/s")
    print(f"  triton_fused : best={triton_best:.4e} s  eff_bw={triton_gbps:7.1f} GB/s  ({speedup:.2f}x vs eager)")

    # Optional cross-comparison with Lab 4 CUDA measurements if present
    lab4_json = REPO / "module-03" / "labs" / "lab4_fused_cuda" / "measurements.json"
    lab4_gbps = None
    if lab4_json.exists():
        d4 = json.loads(lab4_json.read_text())
        lab4_gbps = d4.get("results", {}).get("fused", {}).get("gbps")
        if lab4_gbps:
            print(f"  lab4_cuda    : eff_bw={lab4_gbps:7.1f} GB/s  (triton/cuda = {triton_gbps / lab4_gbps:.2f}x)")

    out = {
        "rows": ROWS, "d": D,
        "eager": {"best": eager_best, "median": eager_med, "gbps": eager_gbps},
        "triton": {"best": triton_best, "median": triton_med, "gbps": triton_gbps},
        "speedup_vs_eager": speedup,
        "lab4_cuda_gbps": lab4_gbps,
        "context": {"machine": platform.node(), "gpu": torch.cuda.get_device_name(0)},
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")

    oks = [
        cb.check(f"triton >= {MIN_SPEEDUP}x PyTorch eager", speedup >= MIN_SPEEDUP,
                 f"got {speedup:.2f}x"),
        cb.check(f"triton effective BW >= {MIN_GBPS:.0f} GB/s", triton_gbps >= MIN_GBPS,
                 f"got {triton_gbps:.1f} GB/s"),
        cb.check(f"honesty rail: <= {GBPS_RAIL:.0f} GB/s", triton_gbps <= GBPS_RAIL,
                 "exceeds H200 HBM3e peak"),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
