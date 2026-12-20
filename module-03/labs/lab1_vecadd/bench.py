#!/usr/bin/env python3
"""Lab 1 gate: CUDA vector add & HBM3e bandwidth floor.        PROVIDED."""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

N = 1 << 26           # 67,108,864 fp32 elems -> 3 * 256 MB = 768 MB traffic
REPS = 5
BEST_OF = 3

MIN_GBPS = 2000.0     # H200 peak 4,800 GB/s; clean grid-stride hits 3,200-4,200 GB/s
GBPS_RAIL = 5200.0    # honesty rail: > 4,800 GB/s means missing cudaEventSynchronize!


def main():
    from common import bench as cb

    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = LAB / "vecadd"
    try:
        res = cb.best_of(lambda: cb.run_binary([str(binary), str(N), str(REPS)]),
                         BEST_OF, key="best")
    except RuntimeError as e:
        print(f"run failed:\n{e}")
        print("FAIL")
        return 1

    gbps = res["gbps"]
    pct = 100.0 * gbps / 4800.0
    print(f"n={N} reps={REPS} best_of={BEST_OF}")
    print(f"vecadd: best={res['best']:.4e} s  median={res['median']:.4e} s  "
          f"{gbps:7.1f} GB/s  ({pct:4.1f}% of 4,800 GB/s HBM3e)")

    out = {
        "n": N, "reps": REPS, "best_of": BEST_OF,
        "best_sec": res["best"], "median_sec": res["median"], "gbps": gbps,
        "pct_hbm3e_peak": pct,
        "context": {"machine": platform.node(), "command": f"./vecadd {N} {REPS}"},
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")

    oks = [
        cb.check(f"sustained bandwidth >= {MIN_GBPS:.0f} GB/s",
                 gbps >= MIN_GBPS,
                 f"measured {gbps:.1f} GB/s — check grid size, block size (256), and coalescing"),
        cb.check(f"honesty rail: bandwidth <= {GBPS_RAIL:.0f} GB/s",
                 gbps <= GBPS_RAIL,
                 f"{gbps:.1f} GB/s exceeds H200 HBM3e physics — did you cudaEventSynchronize(stop)?"),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
