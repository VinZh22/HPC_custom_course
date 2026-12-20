#!/usr/bin/env python3
"""Lab 3 gate: Warp-shuffled Softmax & LayerNorm bandwidth.     PROVIDED."""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

ROWS = 8192
D = 4096
REPS = 5
BEST_OF = 3

MIN_GBPS = 1500.0
GBPS_RAIL = 5200.0


def main():
    from common import bench as cb

    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = LAB / "softmax_ln"
    res = {}
    for v in ("softmax", "layernorm"):
        try:
            res[v] = cb.best_of(
                lambda v=v: cb.run_binary([str(binary), str(ROWS), str(D), str(REPS), v]),
                BEST_OF, key="best")
        except RuntimeError as e:
            print(f"{v} failed:\n{e}")
            print("FAIL")
            return 1

    print(f"rows={ROWS} D={D} reps={REPS} best_of={BEST_OF}")
    for v in ("softmax", "layernorm"):
        r = res[v]
        print(f"  {v:<10}: best={r['best']:.4e} s  {r['gbps']:7.1f} GB/s  "
              f"({100.0 * r['gbps'] / 4800.0:4.1f}% of 4,800 GB/s)")

    out = {"rows": ROWS, "d": D, "results": res,
           "context": {"machine": platform.node(), "command": f"./softmax_ln {ROWS} {D} {REPS} all"}}
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")

    oks = [
        cb.check(f"softmax >= {MIN_GBPS:.0f} GB/s", res["softmax"]["gbps"] >= MIN_GBPS,
                 f"got {res['softmax']['gbps']:.1f} GB/s"),
        cb.check(f"layernorm >= {MIN_GBPS:.0f} GB/s", res["layernorm"]["gbps"] >= MIN_GBPS,
                 f"got {res['layernorm']['gbps']:.1f} GB/s"),
        cb.check(f"honesty rail: all <= {GBPS_RAIL:.0f} GB/s",
                 max(r["gbps"] for r in res.values()) <= GBPS_RAIL,
                 "exceeds H200 HBM3e peak"),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
