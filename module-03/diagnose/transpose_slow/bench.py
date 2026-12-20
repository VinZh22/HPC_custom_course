#!/usr/bin/env python3
"""Diagnose gate: transpose_slow must approach coalesced copy bandwidth.  PROVIDED."""
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
REPO = DIR.parents[2]
sys.path.insert(0, str(REPO))

N = 8192
REPS = 10
BEST_OF = 3

MIN_RATIO_VS_COPY = 0.78   # fixed tiled transpose approaches copy bandwidth closely (~27% shipped)
MIN_GBPS = 1400.0          # calibrated on H200 at N=8192 (copy baseline ~2,000 GB/s; shipped ~538 GB/s)
GBPS_RAIL = 5200.0


def main():
    from common import bench as cb

    b = subprocess.run(["make", "-C", str(DIR)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = DIR / "transpose"
    copy_res = cb.best_of(lambda: cb.run_binary([str(binary), str(N), str(REPS), "copy"]), BEST_OF, key="best")
    tr_res = cb.best_of(lambda: cb.run_binary([str(binary), str(N), str(REPS), "transpose"]), BEST_OF, key="best")

    ratio = tr_res["gbps"] / copy_res["gbps"]
    print(f"n={N} reps={REPS} best_of={BEST_OF}")
    print(f"  copy     : best={copy_res['best']:.4e} s  {copy_res['gbps']:7.1f} GB/s")
    print(f"  transpose: best={tr_res['best']:.4e} s  {tr_res['gbps']:7.1f} GB/s  ({100.0 * ratio:5.1f}% of copy)")

    oks = [
        cb.check(f"transpose >= {MIN_RATIO_VS_COPY:.2f}x copy", ratio >= MIN_RATIO_VS_COPY,
                 f"got {ratio:.2f}x — keep investigating per symptom.md and Chapter 3 §3.3"),
        cb.check(f"transpose >= {MIN_GBPS:.0f} GB/s", tr_res["gbps"] >= MIN_GBPS,
                 f"got {tr_res['gbps']:.1f} GB/s"),
        cb.check(f"honesty rail: <= {GBPS_RAIL:.0f} GB/s", tr_res["gbps"] <= GBPS_RAIL,
                 "exceeds H200 HBM3e physics"),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
