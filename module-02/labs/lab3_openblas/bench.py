#!/usr/bin/env python3
"""Lab 3 gate: your OpenMP matmul vs OpenBLAS dgemm, at matched thread counts.

Drives TWO binaries through common.bench: this lab's dgemm_bench and Lab 1's
omp_matmul (its `omp` variant is the "yours" column — finish Lab 1 first).
Prints a matched table (per T: yours / openblas / ratio), writes blas_gap.json.

The point is the honest ratio, not a victory lap: a clean tiled+OpenMP kernel
with no register blocking and no packing lands at a small fraction of OpenBLAS
on this machine — README §2.6 and the Goto & van de Geijn reading are the
account of what closing the rest costs.

PASS requires ALL of (gates calibrated 2026-07 on the course machine;
reference numbers live in the solutions-branch results.md):
  - openblas @ T=1 inside OPENBLAS_1T_BAND      (sanity: env var reaches the binary)
  - yours/openblas >= MIN_RATIO_16 at T=16      (your kernel is in the expected band)
  - openblas @ T=64 >= MIN_OPENBLAS_SCALING_64 x openblas @ T=1
                                                (the gap persists at scale)
  - nothing (yours or openblas) above GFLOPS_RAIL (deleted-work honesty rail)

If the ratio gate fails: that gap is the README §2.6 story — first check you
are comparing at MATCHED thread counts and the same n on both sides. If
openblas@1 is outside its band: is OPENBLAS_NUM_THREADS actually reaching the
binary? (pthread build — OMP_NUM_THREADS does not control it.)
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

LAB1 = REPO / "module-02" / "labs" / "lab1_omp_matmul"

N, REPS, BEST_OF = 2048, 3, 2
THREADS = [1, 16, 64]          # T_LO sanity / T_MID ratio gate / T_HI scaling

# Sanity window for openblas @ T=1, GFLOP/s (wide on purpose — the box is
# shared; reference measured ~60-110 across runs, 107 at calibration).
OPENBLAS_1T_BAND = (40.0, 160.0)
# yours/openblas at T=16 (reference solution measured 0.23 at calibration;
# gate ≈ 0.5x that, and the plan's aspirational 50% is a stated deviation).
MIN_RATIO_16 = 0.10
# openblas @ T=64 over openblas @ T=1 (reference measured 11.0x).
MIN_OPENBLAS_SCALING_64 = 6.0
# ~2x the 1175 GFLOP/s OpenBLAS@64 measured at calibration — anything above
# means the harness is timing deleted work.
GFLOPS_RAIL = 2500.0


def main():
    try:
        from common import bench as cb
    except Exception as e:  # noqa: BLE001
        print(f"cannot import common.bench: {e}")
        print("FAIL")
        return 1

    try:
        for lab, tag in ((LAB, "lab 3"), (LAB1, "lab 1")):
            b = subprocess.run(["make", "-C", str(lab)], capture_output=True,
                               text=True)
            if b.returncode != 0:
                print(f"{tag} build failed:\n{b.stderr}")
                if lab is LAB1:
                    print("this bench drives Lab 1's omp_matmul for the "
                          "'yours' column — finish Module 2 Lab 1 first.")
                print("FAIL")
                return 1

        t_lo, t_mid, t_hi = THREADS
        rows = {}
        for t in THREADS:
            yours = cb.best_of(lambda t=t: cb.run_binary(
                [str(LAB1 / "omp_matmul"), str(N), str(REPS), "omp"],
                env_extra={"OMP_NUM_THREADS": str(t),
                           "OMP_PROC_BIND": "spread",
                           "OMP_PLACES": "cores"}), BEST_OF)
            blas = cb.best_of(lambda t=t: cb.run_binary(
                [str(LAB / "dgemm_bench"), str(N), str(REPS)],
                env_extra={"OPENBLAS_NUM_THREADS": str(t)}), BEST_OF)
            rows[t] = {"yours": yours["gflops"], "openblas": blas["gflops"],
                       "ratio": yours["gflops"] / blas["gflops"]}

        print(f"n={N} reps={REPS} best_of={BEST_OF}")
        for t in THREADS:
            r = rows[t]
            print(f"T={t:<4} yours {r['yours']:8.2f} GFLOP/s   "
                  f"openblas {r['openblas']:8.2f} GFLOP/s   "
                  f"ratio {r['ratio']:.3f}")
        scaling = rows[t_hi]["openblas"] / rows[t_lo]["openblas"]
        print(f"openblas scaling T={t_hi} vs T={t_lo}: {scaling:.1f}x  "
              f"(target >= {MIN_OPENBLAS_SCALING_64}x)")

        out = {
            "n": N, "reps": REPS, "best_of": BEST_OF,
            "threads": {str(t): rows[t] for t in THREADS},
            "context": {
                "machine": platform.node(),
                "command": "bench.py: omp_matmul <n> <reps> omp vs "
                           "dgemm_bench <n> <reps>, matched T",
                "flags": "-O3 -march=native (both Makefiles); "
                         "OMP spread/cores vs OPENBLAS_NUM_THREADS",
            },
        }
        (LAB / "blas_gap.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"wrote {LAB / 'blas_gap.json'}")

        oks = []
        lo, hi = OPENBLAS_1T_BAND
        g1 = rows[t_lo]["openblas"]
        oks.append(cb.check(
            f"openblas@T={t_lo} in sanity band [{lo}, {hi}] GFLOP/s",
            lo <= g1 <= hi,
            f"got {g1:.1f} — is OPENBLAS_NUM_THREADS reaching the binary? "
            "(pthread build: OMP_NUM_THREADS does not control it)"))
        r16 = rows[t_mid]["ratio"]
        oks.append(cb.check(
            f"yours/openblas at T={t_mid} >= {MIN_RATIO_16}",
            r16 >= MIN_RATIO_16,
            f"ratio {r16:.3f} — the gap itself is expected (README §2.6); "
            f"check you're comparing at MATCHED thread counts and n={N} on "
            "both sides"))
        oks.append(cb.check(
            f"openblas scales: T={t_hi} >= {MIN_OPENBLAS_SCALING_64}x T={t_lo}",
            scaling >= MIN_OPENBLAS_SCALING_64,
            f"got {scaling:.1f}x — shared box? re-run when quiet; if it "
            f"persists, the pthread pool may be misbehaving at T={t_hi}"))
        worst = max(v for r in rows.values()
                    for v in (r["yours"], r["openblas"]))
        oks.append(cb.check(
            f"honesty rail: everything <= {GFLOPS_RAIL} GFLOP/s",
            worst <= GFLOPS_RAIL,
            f"{worst:.0f} GFLOP/s is beyond fp64 reality on this socket — "
            "the harness is measuring deleted work"))
        return cb.finish(oks)
    except NotImplementedError as e:  # noqa: BLE001
        print(f"common.bench is not finished: NotImplementedError {e}")
        print("finish Module 1 Lab 4 first.")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's specified failure (nonzero exit)
        print("a driven binary failed — are Module 2 Lab 1 and this lab's "
              f"dgemm_bench fully implemented?\n{e}")
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
