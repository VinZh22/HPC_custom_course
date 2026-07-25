#!/usr/bin/env python3
"""Lab 1 gate: your module-01 matmul, scaled across the socket.   PROVIDED.

First module-02 bench: everything runs through common/bench (your Module 1
Lab 4 harness). Every bench.py from here on looks like this file.

Stages (n=2048, bs = the binary's DEFAULT_BS):
  serial @ 1 thread       — T(1): the module-01 kernel, re-hosted (TODO 1)
  omp    @ SWEEP threads  — strong scaling; every measured OMP run gets
                            OMP_PROC_BIND=spread OMP_PLACES=cores (README §2.2)
  omp    @ 1 thread, omp_matmul_novec — the SIMD forfeit, priced at one
                            thread before threads multiply it (README §2.4)
  Amdahl fit              — your amdahl.fit_serial_fraction on the sweep (§2.5)

PASS requires ALL of (gates calibrated 2026-07 on the course machine;
reference-solution numbers in parentheses):
  - omp@1 / serial within OMP_1T_VS_SERIAL_BAND   (pragma-overhead sanity)
  - speedup@16 >= MIN_SPEEDUP_16                  (reference measured 15.4x)
  - speedup@64 >= MIN_SPEEDUP_64                  (reference 29.7x. This gate
    catches parallelizing ONE outer loop: at n=2048, bs=96 that loop has ~22
    chunks — 22 chunks cannot feed 64 threads, so the curve plateaus at
    ~22x minus imbalance, below this gate.)
  - omp@1 / novec@1 >= MIN_VEC_VS_NOVEC_1T        (reference 2.6x — the novec
    build only forfeits loop vectorization; scalar FMA remains, so the ratio
    is real but not the full 8-lane story)
  - fitted serial fraction <= MAX_FITTED_S        (reference fit: s = 0.017)
  - no point above GFLOPS_RAIL                    (~2x the best aggregate
    ever measured here — beyond it the harness is timing deleted work, not
    a faster matmul)

If speedup@64 fails while speedup@16 passes: how many chunks does your
parallel loop have? (README §2.2, collapse). If omp@1 is far below serial:
did the pragma change the loop order, or privatize something it shouldn't?
If the novec ratio is low: check -fopt-info-vec on the hot loop (README §2.4).

Each point is best-of-BEST_OF invocations (REPS timed calls inside): shared
machine — the quietest run is the machine, the rest is neighbors.
Writes scaling.png (via your amdahl.plot_scaling) and measurements.json.
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))   # common/bench (Module 1 Lab 4)
sys.path.insert(0, str(LAB))    # amdahl.py (this lab)

N = 2048
REPS = 2
BEST_OF = 2
SWEEP = [1, 2, 4, 8, 16, 32, 64, 96, 128]   # OMP_NUM_THREADS values

# Gates — calibrated 2026-07-25 against the reference solution (quiet run).
OMP_1T_VS_SERIAL_BAND = (0.70, 1.15)  # omp@1/serial GFLOP/s: pragma-overhead sanity band
MIN_SPEEDUP_16 = 11.0       # reference measured 15.4x at 16 threads
MIN_SPEEDUP_64 = 24.0       # reference 29.7x; one-outer-loop parallelism plateaus at ~n/bs ≈ 22x
MIN_VEC_VS_NOVEC_1T = 2.0   # reference 2.6x (AVX-512 vs -fno-tree-vectorize, 1 thread)
MAX_FITTED_S = 0.04         # reference fit gave s = 0.017
GFLOPS_RAIL = 1000.0        # ~2x the 450 GFLOP/s peak measured here (honesty rail)


def omp_env(t):
    """Every measured OMP run: explicit thread count, pinned + spread."""
    return {"OMP_NUM_THREADS": str(t),
            "OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}


def main():
    try:
        from common import bench as cb
    except Exception as e:  # noqa: BLE001
        print(f"cannot import common.bench: {e} — finish Module 1 Lab 4 first.")
        print("FAIL")
        return 1
    try:
        import amdahl
    except Exception as e:  # noqa: BLE001
        print(f"cannot import amdahl.py from {LAB}: {e}")
        print("FAIL")
        return 1

    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        print(f"build failed:\n{b.stderr}")
        print("FAIL")
        return 1

    binary = LAB / "omp_matmul"
    novec_bin = LAB / "omp_matmul_novec"
    try:
        serial = cb.best_of(lambda: cb.run_binary(
            [str(binary), str(N), str(REPS), "serial"], env_extra=omp_env(1)),
            BEST_OF, key="best")
        sweep = {}
        for t in SWEEP:
            sweep[t] = cb.best_of(lambda t=t: cb.run_binary(
                [str(binary), str(N), str(REPS), "omp"], env_extra=omp_env(t)),
                BEST_OF, key="best")
        novec = cb.best_of(lambda: cb.run_binary(
            [str(novec_bin), str(N), str(REPS), "omp"], env_extra=omp_env(1)),
            BEST_OF, key="best")
    except NotImplementedError as e:
        print(f"common.bench is not finished: NotImplementedError {e} — "
              "finish Module 1 Lab 4 first.")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's specified failure (nonzero exit)
        print("a run failed — the binary aborts while a TODO kernel is "
              f"unimplemented:\n{e}")
        print("FAIL")
        return 1

    bs = int(serial.get("bs", 0))
    t1 = sweep[1]["best"]
    times = [sweep[t]["best"] for t in SWEEP]
    gfs = [sweep[t]["gflops"] for t in SWEEP]

    print(f"n={N} reps={REPS} best_of={BEST_OF} bs={bs} "
          "(OMP_PROC_BIND=spread OMP_PLACES=cores)")
    print(f"serial        @   1t: best {serial['best']:.3e} s  "
          f"{serial['gflops']:8.2f} GFLOP/s")
    for t in SWEEP:
        sp = t1 / sweep[t]["best"]
        print(f"omp           @ {t:>3}t: best {sweep[t]['best']:.3e} s  "
              f"{sweep[t]['gflops']:8.2f} GFLOP/s  speedup {sp:6.2f}x  "
              f"eff {sp / t:4.2f}")
    print(f"omp (no SIMD) @   1t: best {novec['best']:.3e} s  "
          f"{novec['gflops']:8.2f} GFLOP/s")

    try:
        s_fit = amdahl.fit_serial_fraction(SWEEP, times)
        eff = amdahl.efficiency(SWEEP, times)
        amdahl.plot_scaling(SWEEP, gfs, s_fit, LAB / "scaling.png",
                            title=f"OpenMP matmul strong scaling "
                                  f"(n={N}, bs={bs})")
    except NotImplementedError as e:
        print(f"amdahl.py is not finished: NotImplementedError {e}")
        print("FAIL")
        return 1

    ratio_1t = sweep[1]["gflops"] / serial["gflops"]
    sp16 = t1 / sweep[16]["best"]
    sp64 = t1 / sweep[64]["best"]
    vec_ratio = sweep[1]["gflops"] / novec["gflops"]
    eff64 = eff[SWEEP.index(64)]
    ceiling = (f"(Amdahl ceiling 1/s = {1.0 / s_fit:.0f}x)" if s_fit > 0
               else "(s = 0: no Amdahl ceiling)")
    print(f"omp@1 vs serial: {ratio_1t:.2f}x   vec vs novec @1t: "
          f"{vec_ratio:.2f}x")
    print(f"fitted serial fraction s = {s_fit:.4f} {ceiling}")
    print(f"efficiency @ 64t: {eff64:.2f}")
    print(f"wrote {LAB / 'scaling.png'}")

    out = {
        "n": N, "bs": bs, "reps": REPS, "best_of": BEST_OF,
        "serial_1t": {"best": serial["best"], "gflops": serial["gflops"]},
        "sweep": {str(t): {"best": sweep[t]["best"],
                           "gflops": sweep[t]["gflops"]} for t in SWEEP},
        "novec_1t": {"best": novec["best"], "gflops": novec["gflops"]},
        "fitted_s": s_fit,
        "context": {
            "machine": platform.node(),
            "command": f"OMP_NUM_THREADS=<T> OMP_PROC_BIND=spread "
                       f"OMP_PLACES=cores ./omp_matmul {N} {REPS} <variant>",
            "flags": "-O3 -march=native -fopenmp "
                     "(novec: + -fno-tree-vectorize; see Makefile)",
        },
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {LAB / 'measurements.json'}")

    oks = []
    lo, hi = OMP_1T_VS_SERIAL_BAND
    oks.append(cb.check(f"omp@1 within {lo}-{hi}x of serial",
                        lo <= ratio_1t <= hi,
                        f"{ratio_1t:.2f}x — did the pragma change the loop "
                        "order, or privatize something it shouldn't?"))
    oks.append(cb.check(f"speedup@16 >= {MIN_SPEEDUP_16}x",
                        sp16 >= MIN_SPEEDUP_16,
                        f"measured {sp16:.1f}x — is the pragma on the tile "
                        "loops, and the affinity env actually set?"))
    oks.append(cb.check(f"speedup@64 >= {MIN_SPEEDUP_64}x",
                        sp64 >= MIN_SPEEDUP_64,
                        f"measured {sp64:.1f}x — if @16 passed, how many "
                        "chunks does your parallel loop have? "
                        "(README §2.2, collapse)"))
    oks.append(cb.check(f"vec/novec @1t >= {MIN_VEC_VS_NOVEC_1T}x",
                        vec_ratio >= MIN_VEC_VS_NOVEC_1T,
                        f"measured {vec_ratio:.2f}x — check -fopt-info-vec "
                        "on the hot loop (README §2.4)"))
    oks.append(cb.check(f"fitted s <= {MAX_FITTED_S}",
                        s_fit <= MAX_FITTED_S,
                        f"s = {s_fit:.4f} — something serializes: too few "
                        "chunks, a schedule mismatch, or a hidden critical "
                        "section"))
    peak = max(gfs + [serial["gflops"], novec["gflops"]])
    oks.append(cb.check(f"honesty rail: every point <= {GFLOPS_RAIL} GFLOP/s",
                        peak <= GFLOPS_RAIL,
                        f"{peak:.0f} GFLOP/s is beyond aggregate fp64 "
                        "reality here — the harness is timing deleted work"))
    png = LAB / "scaling.png"
    oks.append(cb.check("plot_scaling wrote scaling.png",
                        png.exists() and png.stat().st_size > 5_000,
                        str(png)))
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
