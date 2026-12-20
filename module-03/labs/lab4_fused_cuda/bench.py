#!/usr/bin/env python3
"""Lab 4 gate: Fused CUDA Bias + GELU + LayerNorm vs Unfused.   PROVIDED."""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

ROWS = 16384
D = 4096
REPS = 5
BEST_OF = 3

MIN_SPEEDUP = 1.8     # theoretical HBM traffic drop is 3x (6 passes -> 2 passes)
MIN_GBPS = 1800.0
GBPS_RAIL = 5200.0


def main():
    from common import bench as cb

    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = LAB / "fused_ops"
    res = {}
    for v in ("unfused", "fused"):
        try:
            res[v] = cb.best_of(
                lambda v=v: cb.run_binary([str(binary), str(ROWS), str(D), str(REPS), v]),
                BEST_OF, key="best")
        except RuntimeError as e:
            print(f"{v} failed:\n{e}")
            print("FAIL")
            return 1

    speedup = res["unfused"]["best"] / res["fused"]["best"]
    print(f"rows={ROWS} D={D} reps={REPS} best_of={BEST_OF}")
    for v in ("unfused", "fused"):
        r = res[v]
        print(f"  {v:<8}: best={r['best']:.4e} s  eff_bw={r['gbps']:7.1f} GB/s")
    print(f"fused vs unfused speedup: {speedup:.2f}x")

    out = {"rows": ROWS, "d": D, "results": res, "speedup": speedup,
           "context": {"machine": platform.node(), "command": f"./fused_ops {ROWS} {D} {REPS} all"}}
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")

    oks = [
        cb.check(f"fused >= {MIN_SPEEDUP}x unfused", speedup >= MIN_SPEEDUP,
                 f"got {speedup:.2f}x — verify x is read from HBM only once"),
        cb.check(f"fused effective BW >= {MIN_GBPS:.0f} GB/s", res["fused"]["gbps"] >= MIN_GBPS,
                 f"got {res['fused']['gbps']:.1f} GB/s"),
        cb.check(f"honesty rail: <= {GBPS_RAIL:.0f} GB/s", res["fused"]["gbps"] <= GBPS_RAIL,
                 "exceeds H200 HBM3e peak"),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
