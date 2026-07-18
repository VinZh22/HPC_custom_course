#!/usr/bin/env python3
"""Lab 1 bench gate: does each rung of the ladder buy what the memory
hierarchy says it should?

Two stages:
  n=1024 — all three variants (the ladder itself)
  n=2048 — reordered + blocked only: 32 MB/matrix no longer sits comfortably
           in cache, so this is where blocking must actually earn its keep
           (at n=1024 a 260 MB L3 hides most of the difference)

PASS requires ALL of (targets calibrated on the course machine — Xeon Platinum
8558 VM slice, gcc 13.3, -O3 -march=native; see solutions branch results.md):
  - reordered >= 4x naive            @1024   (measured reference: ~11x)
  - blocked   >= 6x naive            @1024   (measured reference: ~13x)
  - blocked   >= 6.0 GFLOP/s         @1024   (reference: ~11)
  - blocked   >= 1.2x reordered      @2048   (reference: ~1.45x)
  - blocked   >= 8.0 GFLOP/s         @2048   (reference: ~11)
  - every variant <= 60 GFLOP/s      (above single-core fp64 matmul reality
                                      here => the harness is measuring deleted
                                      work — keep()? memset outside timing?)

Each number is best-of-BEST_OF invocations (each REPS timed calls inside): on a
shared/virtualized machine the fastest sample is the closest to the uncontended
hardware (same policy as module-00 lab 2).

Also writes measurements.json — Lab 2 places the n=1024 ladder on your roofline.

Self-contained on purpose: you turn this logic into common/bench in Lab 4
(stated deviation, module README).
"""
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent

REPS, BEST_OF = 3, 2
LADDER = ["naive", "reordered", "blocked"]

REORDER_MIN_SPEEDUP_1024 = 4.0
BLOCKED_MIN_SPEEDUP_1024 = 6.0
BLOCKED_MIN_GFLOPS_1024 = 6.0
BLOCKED_VS_REORDERED_2048 = 1.2
BLOCKED_MIN_GFLOPS_2048 = 8.0
GFLOPS_RAIL = 60.0


def die(msg):
    print(msg)
    print("FAIL")
    sys.exit(1)


def parse(out):
    rows = {}
    for m in re.finditer(r"variant=(\w+) best=([-+0-9.eE]+) median=([-+0-9.eE]+) "
                         r"gflops=([-+0-9.eE]+)", out):
        rows[m.group(1)] = {"best": float(m.group(2)),
                            "median": float(m.group(3)),
                            "gflops": float(m.group(4))}
    return rows


def run_variants(n, variants, reps):
    """Best-of-BEST_OF invocations per variant at size n."""
    best = {}
    for _ in range(BEST_OF):
        for v in variants:
            p = subprocess.run([str(LAB / "matmul"), str(n), str(reps), v],
                               capture_output=True, text=True, timeout=1800)
            if p.returncode != 0:
                die(f"matmul n={n} {v} exited {p.returncode}:\n{p.stderr}")
            rows = parse(p.stdout)
            if v not in rows:
                die(f"no 'variant={v} ...' line in output:\n{p.stdout}")
            if v not in best or rows[v]["gflops"] > best[v]["gflops"]:
                best[v] = rows[v]
    return best


def main():
    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        die(f"build failed:\n{b.stderr}")

    r1024 = run_variants(1024, LADDER, REPS)
    r2048 = run_variants(2048, ["reordered", "blocked"], 2)

    print(f"reps={REPS} best_of={BEST_OF}")
    for v in LADDER:
        print(f"n=1024 {v:>10}: best {r1024[v]['best']:.3e} s   "
              f"{r1024[v]['gflops']:6.2f} GFLOP/s")
    for v in ("reordered", "blocked"):
        print(f"n=2048 {v:>10}: best {r2048[v]['best']:.3e} s   "
              f"{r2048[v]['gflops']:6.2f} GFLOP/s")

    sp_reord = r1024["reordered"]["gflops"] / r1024["naive"]["gflops"]
    sp_block = r1024["blocked"]["gflops"] / r1024["naive"]["gflops"]
    sp_2048 = r2048["blocked"]["gflops"] / r2048["reordered"]["gflops"]
    print(f"@1024 reordered vs naive:   {sp_reord:5.1f}x  "
          f"(target >= {REORDER_MIN_SPEEDUP_1024}x)")
    print(f"@1024 blocked   vs naive:   {sp_block:5.1f}x  "
          f"(target >= {BLOCKED_MIN_SPEEDUP_1024}x, "
          f">= {BLOCKED_MIN_GFLOPS_1024} GFLOP/s)")
    print(f"@2048 blocked vs reordered: {sp_2048:5.2f}x  "
          f"(target >= {BLOCKED_VS_REORDERED_2048}x, "
          f">= {BLOCKED_MIN_GFLOPS_2048} GFLOP/s)")

    out = {
        "n": 1024, "reps": REPS, "best_of": BEST_OF,
        "variants": {v: r1024[v] for v in LADDER},
        "n2048": {v: r2048[v] for v in ("reordered", "blocked")},
        "context": {
            "machine": platform.node(),
            "command": "./matmul <n> <reps> <variant>",
            "flags": "-O3 -march=native (see Makefile)",
        },
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {LAB / 'measurements.json'}")

    for n, rows in (("1024", r1024), ("2048", r2048)):
        for v, d in rows.items():
            if d["gflops"] > GFLOPS_RAIL:
                die(f"n={n} {v}: {d['gflops']:.0f} GFLOP/s is beyond single-core "
                    "fp64 matmul reality here — the harness is measuring deleted "
                    "work.")
    if sp_reord < REORDER_MIN_SPEEDUP_1024:
        die(f"reordered speedup {sp_reord:.1f}x < {REORDER_MIN_SPEEDUP_1024}x — "
            "is the innermost loop walking B and C contiguously? (README §1.3)")
    if sp_block < BLOCKED_MIN_SPEEDUP_1024:
        die(f"blocked speedup {sp_block:.1f}x < {BLOCKED_MIN_SPEEDUP_1024}x — "
            "blocking should add cache reuse on top of the reordered order.")
    if r1024["blocked"]["gflops"] < BLOCKED_MIN_GFLOPS_1024:
        die(f"blocked {r1024['blocked']['gflops']:.1f} GFLOP/s @1024 < "
            f"{BLOCKED_MIN_GFLOPS_1024} — try other DEFAULT_BS values against "
            "your lscpu cache sizes.")
    if sp_2048 < BLOCKED_VS_REORDERED_2048:
        die(f"blocked is only {sp_2048:.2f}x reordered at n=2048 (target >= "
            f"{BLOCKED_VS_REORDERED_2048}x). At 32 MB/matrix the reuse must come "
            "from YOUR tiles, not from the L3 — check what a tile of B actually "
            "fits in (README §1.3).")
    if r2048["blocked"]["gflops"] < BLOCKED_MIN_GFLOPS_2048:
        die(f"blocked {r2048['blocked']['gflops']:.1f} GFLOP/s @2048 < "
            f"{BLOCKED_MIN_GFLOPS_2048} — blocking that works shouldn't slow "
            "down when the matrix grows; check tile sizing.")

    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
