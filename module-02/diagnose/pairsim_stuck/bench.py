#!/usr/bin/env python3
"""pairsim_stuck gate: is the ticket closed?

The ticket: pairsim is correct but 16 cores barely beat one. Closed means the
SAME binary, same size, gets a near-linear win from 16 threads AND lands at a
sane absolute pair rate — a fix that helps a bit is not a fix (the ticket's
own history says so).

PASS requires ALL of (thresholds calibrated 2026-07 on the course machine
against the solutions-branch fix):
  - @16T >= MIN_SPEEDUP_16 x over @1T, same binary, E=8192
  - mpairs @16T >= MIN_MPAIRS_16      (absolute floor, ~0.7x reference)
  - mpairs @16T <= MPAIRS_RAIL        (honesty rail: above what this machine
                                       can do => the harness is measuring
                                       deleted work)

Once the speedup gate holds, also prints mpairs @64T as INFORMATION, not a
gate — full-width numbers on this shared VM are too noisy to gate on; the
contract lives at 16 threads. (While the ticket is open the @64T run is
skipped: it would just make you wait several extra minutes for a FAIL.)

Each point is best-of-BEST_OF invocations (REPS timed calls inside each);
measured OMP runs get OMP_PROC_BIND=spread OMP_PLACES=cores.

Correctness is pytest's job — and it must STAY green through your fix.
"""
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

E, REPS, BEST_OF = 8192, 2, 2
T_CHECK = 16          # the gate thread count
T_INFO = 64           # informational only — never gated

MIN_SPEEDUP_16 = 12.0   # calibrated — reference fixed 15.6x; shipped ~0.07x
                        # @16T, and a half-fix plateaus near 8x
MIN_MPAIRS_16 = 330.0   # calibrated — ~0.7x reference (476 mpairs @16T fixed)
MPAIRS_RAIL = 950.0     # ~2x reference @16T: beyond it, work was deleted


def omp_env(threads):
    return {"OMP_NUM_THREADS": str(threads),
            "OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}


def main():
    try:
        from common import bench as cb
    except Exception as e:  # noqa: BLE001
        print(f"cannot import common.bench: {e}")
        print("FAIL")
        return 1

    try:
        b = subprocess.run(["make", "-C", str(LAB)], capture_output=True,
                           text=True)
        if b.returncode != 0:
            print(f"build failed:\n{b.stderr}")
            print("FAIL")
            return 1

        def measure(threads):
            return cb.best_of(
                lambda: cb.run_binary([str(LAB / "pairsim"), str(E), str(REPS)],
                                      env_extra=omp_env(threads),
                                      timeout=1800),
                BEST_OF, key="best")

        r1 = measure(1)
        r16 = measure(T_CHECK)

        speedup = r1["best"] / r16["best"]
        print(f"E={E} reps={REPS} best_of={BEST_OF}")
        print(f"threads= 1: best {r1['best']:.3e} s   "
              f"{r1['mpairs']:8.1f} mpairs")
        print(f"threads={T_CHECK}: best {r16['best']:.3e} s   "
              f"{r16['mpairs']:8.1f} mpairs")
        print(f"speedup @{T_CHECK}T vs 1T: {speedup:5.2f}x  "
              f"(target >= {MIN_SPEEDUP_16}x)")
        if speedup >= MIN_SPEEDUP_16:
            r64 = cb.run_binary([str(LAB / "pairsim"), str(E), str(REPS)],
                                env_extra=omp_env(T_INFO), timeout=1800)
            print(f"threads={T_INFO}: best {r64['best']:.3e} s   "
                  f"{r64['mpairs']:8.1f} mpairs   "
                  "(information only, not gated)")
        else:
            print(f"threads={T_INFO}: skipped while the @{T_CHECK}T gate "
                  "fails (no point waiting on it)")

        oks = [
            cb.check(
                f"{T_CHECK} threads buy >= {MIN_SPEEDUP_16}x",
                speedup >= MIN_SPEEDUP_16,
                f"the ticket stands: {T_CHECK} threads buy {speedup:.1f}x — "
                "bring evidence to findings.md, then fix. (README §2.7 for "
                "the toolkit; TUTOR.md rule 4: findings before fixes.)"),
            cb.check(
                f"absolute rate @{T_CHECK}T >= {MIN_MPAIRS_16:.0f} mpairs",
                r16["mpairs"] >= MIN_MPAIRS_16,
                f"{r16['mpairs']:.1f} mpairs — if the speedup gate passes but "
                "this floor fails, the box may be loaded (re-run); if it "
                "persists, compare @1T mpairs with the shipped code's — did "
                "the per-pair work grow?"),
            cb.check(
                f"rate @{T_CHECK}T is below the rail "
                f"({MPAIRS_RAIL:.0f} mpairs)",
                r16["mpairs"] <= MPAIRS_RAIL,
                f"{r16['mpairs']:.1f} mpairs at {T_CHECK} threads is beyond "
                "this machine — the harness is measuring deleted work (is "
                "the histogram still filled from every pair?)"),
        ]
        return cb.finish(oks)
    except NotImplementedError as e:  # noqa: BLE001
        print(f"common.bench is not finished: NotImplementedError {e}")
        print("finish Module 1 Lab 4 first.")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's specified failure (nonzero exit)
        print(f"pairsim failed to run:\n{e}")
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
