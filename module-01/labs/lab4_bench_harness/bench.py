#!/usr/bin/env python3
"""Lab 4 gate: does common/bench reproduce what labs 1–2 measured?  PROVIDED.

This script re-drives the earlier labs THROUGH your harness — proof that the
refactor preserved behavior. It is also the first consumer of the API you just
built: from Module 2 on, every bench.py in the course looks like this file.

PASS requires ALL of (each line printed by YOUR check()):
  - run_binary + parse_keyvals read the lab-1 binary correctly
  - gflops() agrees with the C code's own GFLOP/s within 1%
  - best_of() returns a real run, keyed as asked
  - roofline math agrees with lab 2's placements (ai = n/16)
  - plot_roofline() regenerates a roofline PNG from lab-1's measurements.json

Needs Lab 1 finished (its binary + measurements.json); the roofs below are
reused reference values, so Lab 2 is not re-measured here. Runtime ~1 minute.
"""
import json
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

LAB1 = REPO / "module-01" / "labs" / "lab1_matmul"

# Course-machine roofs, from Lab 2 (the plot here smoke-tests YOUR function,
# it is not a new measurement — bench.py files must stay fast).
REF_PEAK_GFLOPS, REF_SCALAR_GFLOPS, REF_BW_GBS = 120.0, 10.0, 13.0


def main():
    try:
        from common import bench as cb
    except Exception as e:  # noqa: BLE001
        print(f"cannot import common.bench: {e}")
        print("FAIL")
        return 1

    try:
        oks = []

        b = subprocess.run(["make", "-C", str(LAB1)], capture_output=True,
                           text=True)
        if b.returncode != 0:
            print(f"lab 1 build failed:\n{b.stderr}")
            print("FAIL")
            return 1

        n = 512
        r = cb.run_binary([str(LAB1 / "matmul"), str(n), "2", "blocked"])
        oks.append(cb.check("run_binary parses the lab-1 binary",
                            {"best", "gflops"} <= set(r),
                            f"got keys {sorted(r)}"))

        mine = cb.gflops(2.0 * n ** 3, r["best"])
        oks.append(cb.check(
            "gflops() agrees with the C accounting",
            abs(mine - r["gflops"]) <= 0.01 * r["gflops"],
            f"harness {mine:.2f} vs binary {r['gflops']:.2f} GFLOP/s"))

        best = cb.best_of(
            lambda: cb.run_binary([str(LAB1 / "matmul"), "256", "2",
                                   "reordered"]),
            2, key="best")
        oks.append(cb.check("best_of returns a keyed run",
                            isinstance(best, dict) and best.get("best", 0) > 0))

        ai = cb.arithmetic_intensity(2.0 * n ** 3, 4.0 * 8 * n ** 2)
        oks.append(cb.check("arithmetic_intensity matches lab 2's convention",
                            abs(ai - n / 16) < 1e-9,
                            f"ai={ai} expected {n / 16}"))
        oks.append(cb.check(
            "roofline math is self-consistent",
            abs(cb.attainable_gflops(cb.ridge_ai(REF_PEAK_GFLOPS, REF_BW_GBS),
                                     REF_PEAK_GFLOPS, REF_BW_GBS)
                - REF_PEAK_GFLOPS) < 1e-6))

        mpath = LAB1 / "measurements.json"
        if not mpath.exists():
            print(f"{mpath} not found — finish Lab 1 first.")
            print("FAIL")
            return 1
        data = json.loads(mpath.read_text())
        kernels = [(f"matmul_{v}", data["n"] / 16, d["gflops"])
                   for v, d in data["variants"].items()]
        out = LAB / "roofline_v1.png"
        cb.plot_roofline(REF_PEAK_GFLOPS, REF_BW_GBS, kernels, out,
                         scalar_gflops=REF_SCALAR_GFLOPS,
                         title="common.bench v1 — lab 1 kernels")
        oks.append(cb.check("plot_roofline regenerates the roofline",
                            out.exists() and out.stat().st_size > 5_000,
                            str(out)))

        return cb.finish(oks)
    except NotImplementedError as e:  # noqa: BLE001
        print(f"common.bench is not finished: NotImplementedError {e}")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's specified failure (nonzero exit)
        print(f"a driven binary failed — is Lab 1 fully done?\n{e}")
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
