#!/usr/bin/env python3
"""Lab 2 bench gate: what does an 8-byte counter cost when it shares a cache
line with 7 other threads' counters?

All three parallel variants compute the SAME counts from the SAME per-thread-
slot idea — only the memory layout differs, so every ratio below is a pure
layout price. Gates calibrated 2026-07 on the course machine (Xeon Platinum
8558 VM slice, gcc 13.3, -O3 -march=native -fopenmp); reference-solution
numbers in parentheses.

PASS requires ALL of:
  - padded  >= MIN_PADDED_VS_COLUMNS x columns        @T=16  (the only change
    is the counter stride — reference measured ~59x)
  - private >= MIN_PRIVATE_VS_PADDED x padded         @T=16  (same fix,
    different idiom; this gate catches a critical/atomic inside the hot loop)
  - private @T=16 >= MIN_PRIVATE_SPEEDUP_VS_SERIAL x serial @T=1  (reference
    ~16x, near-linear: the 256 MB label array nearly fits this machine's
    260 MiB L3, so 16 threads are not yet bandwidth-starved — §2.3/§2.5; the
    gate is a low floor because that residency is fragile on a shared box)
  - every variant <= GEPS_RAIL Geps (labels cost 1 B/element and mostly
    stream from L3 here, so tens of Geps are real — hundreds mean the
    compiler deleted work)

Also printed, NOT gated: columns @T=16 vs columns @T=1 — the same code gets
absolutely SLOWER as threads are added; single-threaded, the bug costs
nothing catastrophic, because false sharing is a coherence cost and needs
at least two caches to exist.

Each number is best-of-BEST_OF invocations (REPS timed passes inside each) —
shared-machine policy from module-00. Measured OMP runs are pinned with
OMP_PROC_BIND=spread, OMP_PLACES=cores. Runtime ~2-4 minutes.
"""
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))

N = 1 << 28    # 268M labels = 256 MB — far past every cache level
REPS = 3
BEST_OF = 2
T_MEASURE = 16  # enough sharers to make line ping-pong expensive; small
                # enough to leave the shared box usable for others

MIN_PADDED_VS_COLUMNS = 6.0         # calibrated — reference measured 59x @T=16
MIN_PRIVATE_VS_PADDED = 0.85        # calibrated — reference 7.4x (stack-
                                    # local codegen beats a heap table here,
                                    # and how well padded does depends on the
                                    # stride you chose); the gate is a floor
                                    # against a critical/atomic in the hot
                                    # loop, which lands ~10x lower
MIN_PRIVATE_SPEEDUP_VS_SERIAL = 5.0  # calibrated — reference 16.3x (the
                                     # array nearly fits L3; see docstring)
GEPS_RAIL = 150.0                   # ~3x best measured (48.6 Geps, private
                                    # @16); L3-resident labels can beat the
                                    # 72 GB/s STREAM number, but not this

VARIANTS_16 = ["columns", "padded", "private"]


def measure(cb, variant, threads):
    env = {"OMP_NUM_THREADS": str(threads),
           "OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}
    return cb.best_of(
        lambda: cb.run_binary([str(LAB / "hist"), str(N), str(REPS), variant],
                              env_extra=env),
        BEST_OF, key="best")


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

        serial1 = measure(cb, "serial", 1)
        r16 = {v: measure(cb, v, T_MEASURE) for v in VARIANTS_16}
        columns1 = measure(cb, "columns", 1)

        rows = ([("serial @1", serial1), ("columns @1", columns1)]
                + [(f"{v} @{T_MEASURE}", r16[v]) for v in VARIANTS_16])
        print(f"n={N} reps={REPS} best_of={BEST_OF} "
              f"threads={T_MEASURE} (OMP_PROC_BIND=spread, OMP_PLACES=cores)")
        for name, d in rows:
            print(f"{name:>12}: best {d['best']:.3e} s   {d['geps']:7.3f} Geps")

        pad_vs_col = r16["columns"]["best"] / r16["padded"]["best"]
        priv_vs_pad = r16["padded"]["best"] / r16["private"]["best"]
        priv_vs_ser = serial1["best"] / r16["private"]["best"]
        col16_vs_col1 = columns1["best"] / r16["columns"]["best"]
        print(f"padded  vs columns @{T_MEASURE}: {pad_vs_col:6.2f}x  "
              f"(target >= {MIN_PADDED_VS_COLUMNS}x)")
        print(f"private vs padded  @{T_MEASURE}: {priv_vs_pad:6.2f}x  "
              f"(target >= {MIN_PRIVATE_VS_PADDED}x)")
        print(f"private @{T_MEASURE} vs serial @1: {priv_vs_ser:6.2f}x  "
              f"(target >= {MIN_PRIVATE_SPEEDUP_VS_SERIAL}x)")
        print(f"columns @{T_MEASURE} vs columns @1: {col16_vs_col1:6.2f}x  "
              "(no gate — same code, more caches: the bug needs at least "
              "two caches to cost anything)")

        oks = []
        oks.append(cb.check(
            f"padded >= {MIN_PADDED_VS_COLUMNS}x columns @T={T_MEASURE}",
            pad_vs_col >= MIN_PADDED_VS_COLUMNS,
            f"only {pad_vs_col:.2f}x — are two threads' hot slots really on "
            "different cache lines? check your stride/padding math (§2.3)"))
        oks.append(cb.check(
            f"private >= {MIN_PRIVATE_VS_PADDED}x padded @T={T_MEASURE}",
            priv_vs_pad >= MIN_PRIVATE_VS_PADDED,
            f"only {priv_vs_pad:.2f}x — a per-element atomic or critical "
            "inside the hot loop? merge once per thread, AFTER the loop"))
        oks.append(cb.check(
            f"private @T={T_MEASURE} >= {MIN_PRIVATE_SPEEDUP_VS_SERIAL}x serial @1",
            priv_vs_ser >= MIN_PRIVATE_SPEEDUP_VS_SERIAL,
            f"only {priv_vs_ser:.2f}x — is the parallel for really splitting "
            "the range (threads= in the output echoes what you asked for)?"))
        top_name, top = max(rows, key=lambda r: r[1]["geps"])
        oks.append(cb.check(
            f"honesty rail: fastest variant <= {GEPS_RAIL} Geps",
            top["geps"] <= GEPS_RAIL,
            f"{top_name} at {top['geps']:.2f} Geps outruns DRAM at 1 B/element "
            "— the compiler deleted the loop or timing stopped covering it"))
        return cb.finish(oks)
    except NotImplementedError as e:  # noqa: BLE001
        print(f"common.bench is not finished: NotImplementedError {e}")
        print("finish Module 1 Lab 4 first")
        print("FAIL")
        return 1
    except RuntimeError as e:  # run_binary's failure path (nonzero exit)
        print(f"a driven binary failed — if stderr mentions bins, implement "
              f"the TODOs and get pytest green first:\n{e}")
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
