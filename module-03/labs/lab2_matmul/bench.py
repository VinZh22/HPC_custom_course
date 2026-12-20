#!/usr/bin/env python3
"""Lab 2 gate: CUDA SGEMM ladder vs. cuBLAS + H200 FP32 Roofline.  PROVIDED."""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

N = 4096
REPS = 3
BEST_OF = 2
TILE = 32

# H200 FP32 dense specs (from module-00/cluster-report.md)
H200_FP32_GFLOPS = 67_000.0
H200_HBM3E_GBS = 4_800.0

MIN_TILED_VS_NAIVE = 2.5
MIN_TILED_TFLOPS = 6.0
CUBLAS_WINDOW = (25.0, 70.0)
TFLOPS_RAIL = 75.0


def main():
    from common import bench as cb

    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = LAB / "matmul"
    results = {}
    for v in ("naive", "tiled", "cublas"):
        try:
            results[v] = cb.best_of(
                lambda v=v: cb.run_binary([str(binary), str(N), str(REPS), v]),
                BEST_OF, key="best")
        except RuntimeError as e:
            print(f"{v} failed:\n{e}")
            print("FAIL")
            return 1

    print(f"n={N} reps={REPS} best_of={BEST_OF} tile={TILE} (FP32 non-TF32)")
    for v in ("naive", "tiled", "cublas"):
        r = results[v]
        pct = 100.0 * r["tflops"] / (H200_FP32_GFLOPS / 1000.0)
        print(f"  {v:<7}: best={r['best']:.4e} s  {r['tflops']:6.2f} TFLOP/s  ({pct:4.1f}% of 67 TFLOP/s)")

    speedup = results["tiled"]["tflops"] / results["naive"]["tflops"]
    ratio_cublas = results["tiled"]["tflops"] / results["cublas"]["tflops"]
    print(f"tiled vs naive: {speedup:.2f}x   tiled / cublas: {ratio_cublas:.2f}x")

    # Place all three kernels on the H200 FP32 roofline
    ai_naive = 0.25
    ai_tiled = TILE / 4.0
    ai_cublas = 2.0 * N / (3.0 * 4.0)  # ideal algorithmic reuse upper bound
    kernels = [
        ("naive SGEMM", ai_naive, results["naive"]["tflops"] * 1000.0),
        (f"tiled SGEMM (T={TILE})", ai_tiled, results["tiled"]["tflops"] * 1000.0),
        ("cuBLAS FP32", ai_cublas, results["cublas"]["tflops"] * 1000.0),
    ]
    png = LAB / "roofline_m3.png"
    cb.plot_roofline(H200_FP32_GFLOPS, H200_HBM3E_GBS, kernels, str(png),
                     title=f"NVIDIA H200 FP32 Roofline — SGEMM Ladder (N={N})")
    print(f"wrote {png}")

    out = {
        "n": N, "tile": TILE, "reps": REPS, "best_of": BEST_OF,
        "results": results,
        "tiled_vs_naive": speedup,
        "tiled_vs_cublas": ratio_cublas,
        "context": {"machine": platform.node(), "command": f"./matmul {N} {REPS} all"},
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")

    lo, hi = CUBLAS_WINDOW
    peak = max(r["tflops"] for r in results.values())
    oks = [
        cb.check(f"tiled >= {MIN_TILED_VS_NAIVE}x naive", speedup >= MIN_TILED_VS_NAIVE,
                 f"got {speedup:.2f}x"),
        cb.check(f"tiled >= {MIN_TILED_TFLOPS} TFLOP/s", results["tiled"]["tflops"] >= MIN_TILED_TFLOPS,
                 f"got {results['tiled']['tflops']:.2f} TFLOP/s — check shared-memory coalescing and tile size"),
        cb.check(f"cublas sanity in [{lo}, {hi}] TFLOP/s", lo <= results["cublas"]["tflops"] <= hi,
                 f"got {results['cublas']['tflops']:.2f} TFLOP/s"),
        cb.check(f"honesty rail: all <= {TFLOPS_RAIL} TFLOP/s", peak <= TFLOPS_RAIL,
                 f"peak {peak:.2f} TFLOP/s exceeds FP32 SIMT ceiling"),
        cb.check("roofline_m3.png written", png.exists() and png.stat().st_size > 5_000, str(png)),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
