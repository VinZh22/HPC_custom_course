#!/usr/bin/env python3
"""Lab 4 bench gate: on a length-sorted corpus, the schedule clause IS the
speedup.

The corpus is sorted by document length (it was bucketed for a batching
experiment, the way real pipelines bucket for padding). schedule(static)
deals contiguous doc ranges out in order, so the giant documents at the end
all land on the last threads and everyone else waits at the implicit
barrier; dynamic deals docs as threads free up. Same code, same corpus —
the sweep below only changes OMP_SCHEDULE, so every ratio is a pure
scheduling price. This is the CPU side of "the GPU is starving on data"
(Modules 3/7).

PASS requires ALL of (gates calibrated 2026-07 on the course machine —
Xeon Platinum 8558 VM slice, gcc 13.3, -O3 -march=native -fopenmp;
reference-solution numbers in parentheses):
  - static@16      >= MIN_SPEEDUP_STATIC_16 x serial    (imbalanced is not
    broken: the balanced prefix of the corpus still parallelizes — ref 4.6x)
  - dynamic,16@16  >= MIN_DYNAMIC_VS_STATIC_16 x static@16   (the lesson —
    reference 3.3x)
  - dynamic,16@16  >= MIN_SPEEDUP_DYN_16 x serial       (reference 15.2x)
  - dynamic,16@64  >= MIN_SPEEDUP_DYN_64 x serial       (reference 45.8x —
    the gate is from measurement, not from the core count)
  - every rate <= MBPS_RAIL                             (honesty rail: above
    it the compiler deleted work or timing stopped covering it)

If dynamic ≈ static at 16 threads, suspect the code before the machine: is
schedule(runtime) actually in the pragma, and is OMP_SCHEDULE reaching the
run? If 16 threads scale and 64 don't, count the barrier wait — the longest
document bounds the tail (README §2.5).

Each number is best-of-BEST_OF invocations (REPS timed passes inside each) —
shared-machine policy from module-00. Measured OMP runs are pinned with
OMP_PROC_BIND=spread, OMP_PLACES=cores. Runtime ~2-3 minutes.
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

D = 24576        # ~8.3M words, ~54 MB of text — big enough that a rep is
                 # tens of ms even at high thread counts
REPS = 3
BEST_OF = 2
T_SWEEP = [1, 4, 16, 64]
SCHEDULES = ["static", "dynamic,16", "guided"]
T_MID = 16       # gate anchor: dynamic-vs-static comparison happens here
T_HI = 64        # gate anchor: the scaling-limit gate happens here

MIN_SPEEDUP_STATIC_16 = 2.5       # calibrated — reference measured 4.6x
                                  # (static@16 vs serial; the tail-heavy
                                  # last chunk bounds it far below 16x)
MIN_DYNAMIC_VS_STATIC_16 = 2.0    # calibrated — reference 3.3x on the
                                  # sorted corpus (dynamic,16@16 / static@16)
MIN_SPEEDUP_DYN_16 = 10.0         # calibrated — reference 15.2x
                                  # (dynamic,16@16 vs serial)
MIN_SPEEDUP_DYN_64 = 30.0         # calibrated — reference 45.8x
                                  # (dynamic,16@64 vs serial; guided@64
                                  # measured 49.6x)
MBPS_RAIL = 20000.0               # honesty rail, ~2.3x the best rate the
                                  # reference measured (8660 MB/s, guided@64)


def omp_env(threads, schedule):
    return {"OMP_NUM_THREADS": str(threads), "OMP_SCHEDULE": schedule,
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

        binpath = str(LAB / "tokenize")

        def measure(variant, threads, schedule):
            return cb.best_of(
                lambda: cb.run_binary([binpath, str(D), str(REPS), variant],
                                      env_extra=omp_env(threads, schedule)),
                BEST_OF, key="best")

        serial = measure("serial", 1, "static")
        grid = {(sched, t): measure("omp", t, sched)
                for sched in SCHEDULES for t in T_SWEEP}

        print(f"docs={D} bytes={int(serial['bytes'])} reps={REPS} "
              f"best_of={BEST_OF} (OMP_PROC_BIND=spread, OMP_PLACES=cores)")
        print(f"{'serial':>12} @1 : best {serial['best']:.3e} s   "
              f"{serial['mbps']:7.1f} MB/s")
        print("\nMB/s (speedup vs serial) by schedule x threads:")
        print(f"{'OMP_SCHEDULE':>12}" +
              "".join(f"{'T=' + str(t):>19}" for t in T_SWEEP))
        for sched in SCHEDULES:
            cells = []
            for t in T_SWEEP:
                r = grid[(sched, t)]
                cells.append(f"{r['mbps']:9.1f} ({r['mbps'] / serial['mbps']:5.2f}x)")
            print(f"{sched:>12}" + "".join(f"{c:>19}" for c in cells))

        s_static16 = grid[("static", T_MID)]["mbps"] / serial["mbps"]
        s_dyn16 = grid[("dynamic,16", T_MID)]["mbps"] / serial["mbps"]
        s_dyn_hi = grid[("dynamic,16", T_HI)]["mbps"] / serial["mbps"]
        dyn_vs_static = (grid[("dynamic,16", T_MID)]["mbps"]
                         / grid[("static", T_MID)]["mbps"])

        out = {
            "docs": D, "reps": REPS, "best_of": BEST_OF,
            "serial": serial,
            "grid": {f"{sched}@T={t}": grid[(sched, t)]
                     for sched in SCHEDULES for t in T_SWEEP},
            "context": {
                "machine": platform.node(),
                "command": ("OMP_NUM_THREADS=<T> OMP_SCHEDULE=<sched> "
                            f"./tokenize {D} {REPS} <variant>"),
                "flags": "-O3 -march=native -fopenmp (see Makefile)",
                "binding": "OMP_PROC_BIND=spread OMP_PLACES=cores",
            },
        }
        (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"wrote {LAB / 'measurements.json'}")

        oks = []
        oks.append(cb.check(
            f"static@{T_MID} >= {MIN_SPEEDUP_STATIC_16}x serial",
            s_static16 >= MIN_SPEEDUP_STATIC_16,
            f"only {s_static16:.2f}x — static on this corpus is imbalanced, "
            "not broken; below this even the balanced prefix isn't running "
            "in parallel — is the pragma on the doc loop at all?"))
        oks.append(cb.check(
            f"dynamic,16@{T_MID} >= {MIN_DYNAMIC_VS_STATIC_16}x static@{T_MID}",
            dyn_vs_static >= MIN_DYNAMIC_VS_STATIC_16,
            f"only {dyn_vs_static:.2f}x — dynamic ≈ static means the "
            "schedule never changed: is schedule(runtime) actually in the "
            "pragma, and is OMP_SCHEDULE reaching the run? (README §2.2)"))
        oks.append(cb.check(
            f"dynamic,16@{T_MID} >= {MIN_SPEEDUP_DYN_16}x serial",
            s_dyn16 >= MIN_SPEEDUP_DYN_16,
            f"only {s_dyn16:.2f}x — with a good schedule this loop is "
            "embarrassingly parallel at 16 threads; a critical/atomic per "
            "doc, or per-doc malloc, would cost exactly this way"))
        oks.append(cb.check(
            f"dynamic,16@{T_HI} >= {MIN_SPEEDUP_DYN_64}x serial",
            s_dyn_hi >= MIN_SPEEDUP_DYN_64,
            f"only {s_dyn_hi:.2f}x — if {T_MID} threads scaled and {T_HI} "
            "didn't, count the barrier wait: the longest document bounds "
            "the tail (README §2.5 — Amdahl wearing a load-imbalance "
            "costume)"))
        top = max([serial] + list(grid.values()), key=lambda r: r["mbps"])
        oks.append(cb.check(
            f"honesty rail: every rate <= {MBPS_RAIL:.0f} MB/s",
            top["mbps"] <= MBPS_RAIL,
            f"{top['mbps']:.0f} MB/s is beyond what this tokenizer can move "
            "through one socket — the compiler deleted work or timing "
            "stopped covering it"))
        return cb.finish(oks)
    except NotImplementedError as e:  # noqa: BLE001
        print(f"common.bench is not finished: NotImplementedError {e}")
        print("finish Module 1 Lab 4 first")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's failure path (nonzero exit)
        print(f"the tokenize binary failed — if stderr mentions TODO 1, "
              f"implement it and get pytest green first:\n{e}")
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
