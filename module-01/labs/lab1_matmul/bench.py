#!/usr/bin/env python3
"""Lab 1 bench gate: does each rung of the ladder buy what the memory
hierarchy says it should?

Two stages:
  n=1024 — all three variants (the ladder itself), at your DEFAULT_BS
  n=2048 — reordered vs blocked, where blocked gets the best of three sane
           tile sizes (bs = 64 / 96 / 128): the gate tests that YOUR TILING
           WORKS, not that you guessed the calibrated block size; tuning
           DEFAULT_BS is still your experiment. A "blocked" that secretly
           ignores bs measures ~1.0x reordered and fails cleanly.

PASS requires ALL of (targets calibrated on the course machine — Xeon Platinum
8558 VM slice, gcc 13.3, -O3 -march=native; see solutions branch results.md):
  - reordered >= 4x naive                    @1024   (reference: ~11-16x)
  - blocked   >= 6x naive                    @1024   (reference: ~13-23x)
  - blocked   >= 6.0 GFLOP/s                 @1024   (reference: ~11-12)
  - best blocked >= 1.2x reordered           @2048   (reference: ~1.4x)
  - best blocked >= 8.0 GFLOP/s              @2048   (reference: ~10-12)
  - every variant <= 60 GFLOP/s              (above single-core fp64 matmul
                                              reality here => the harness is
                                              measuring deleted work)

If the ratios pass but an ABSOLUTE floor fails, suspect matmul_flops (TODO 4)
before your tiling — ratios cancel the FLOP count, floors don't.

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
BS_SWEEP_2048 = (64, 128, 256, 375, 512, 1024)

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


def run_one(n, variant, reps, bs=None):
    """Best-of-BEST_OF invocations of a single variant."""
    best = None
    cmd = [str(LAB / "matmul"), str(n), str(reps), variant]
    if bs is not None:
        cmd.append(str(bs))
    for _ in range(BEST_OF):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if p.returncode != 0:
            die(f"matmul n={n} {variant} exited {p.returncode}:\n{p.stderr}")
        rows = parse(p.stdout)
        if variant not in rows:
            die(f"no 'variant={variant} ...' line in output:\n{p.stdout}")
        if best is None or rows[variant]["gflops"] > best["gflops"]:
            best = rows[variant]
    return best


def main():
    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        die(f"build failed:\n{b.stderr}")

    r1024 = {v: run_one(1024, v, REPS) for v in LADDER}
    reord_2048 = run_one(2048, "reordered", 2)
    blocked_2048_by_bs = {bs: run_one(2048, "blocked", 2, bs=bs)
                          for bs in BS_SWEEP_2048}
    best_bs = max(blocked_2048_by_bs, key=lambda b: blocked_2048_by_bs[b]["gflops"])
    blocked_2048 = blocked_2048_by_bs[best_bs]

    print(f"reps={REPS} best_of={BEST_OF}")
    for v in LADDER:
        print(f"n=1024 {v:>10}: best {r1024[v]['best']:.3e} s   "
              f"{r1024[v]['gflops']:6.2f} GFLOP/s")
    print(f"n=2048  reordered: best {reord_2048['best']:.3e} s   "
          f"{reord_2048['gflops']:6.2f} GFLOP/s")
    for bs in BS_SWEEP_2048:
        d = blocked_2048_by_bs[bs]
        tag = "  <- best" if bs == best_bs else ""
        print(f"n=2048 blocked bs={bs:<3}: best {d['best']:.3e} s   "
              f"{d['gflops']:6.2f} GFLOP/s{tag}")

    sp_reord = r1024["reordered"]["gflops"] / r1024["naive"]["gflops"]
    sp_block = r1024["blocked"]["gflops"] / r1024["naive"]["gflops"]
    sp_2048 = blocked_2048["gflops"] / reord_2048["gflops"]
    print(f"@1024 reordered vs naive:   {sp_reord:5.1f}x  "
          f"(target >= {REORDER_MIN_SPEEDUP_1024}x)")
    print(f"@1024 blocked   vs naive:   {sp_block:5.1f}x  "
          f"(target >= {BLOCKED_MIN_SPEEDUP_1024}x, "
          f">= {BLOCKED_MIN_GFLOPS_1024} GFLOP/s)")
    print(f"@2048 blocked vs reordered: {sp_2048:5.2f}x at bs={best_bs}  "
          f"(target >= {BLOCKED_VS_REORDERED_2048}x, "
          f">= {BLOCKED_MIN_GFLOPS_2048} GFLOP/s)")

    out = {
        "n": 1024, "reps": REPS, "best_of": BEST_OF,
        "variants": {v: r1024[v] for v in LADDER},
        "n2048": {"reordered": reord_2048,
                  "blocked": dict(blocked_2048, best_bs=best_bs)},
        "context": {
            "machine": platform.node(),
            "command": "./matmul <n> <reps> <variant> [bs]",
            "flags": "-O3 -march=native (see Makefile)",
        },
    }
    (LAB / "measurements.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {LAB / 'measurements.json'}")

    rails = list(r1024.items()) + [("reordered@2048", reord_2048),
                                   ("blocked@2048", blocked_2048)]
    for v, d in rails:
        if d["gflops"] > GFLOPS_RAIL:
            die(f"{v}: {d['gflops']:.0f} GFLOP/s is beyond single-core fp64 "
                "matmul reality here — the harness is measuring deleted work.")
    if sp_reord < REORDER_MIN_SPEEDUP_1024:
        die(f"reordered speedup {sp_reord:.1f}x < {REORDER_MIN_SPEEDUP_1024}x — "
            "is the innermost loop walking B and C contiguously? (README §1.3)")
    if sp_block < BLOCKED_MIN_SPEEDUP_1024:
        die(f"blocked speedup {sp_block:.1f}x < {BLOCKED_MIN_SPEEDUP_1024}x — "
            "blocking should add cache reuse on top of the reordered order.")
    if r1024["blocked"]["gflops"] < BLOCKED_MIN_GFLOPS_1024:
        die(f"blocked {r1024['blocked']['gflops']:.1f} GFLOP/s @1024 < "
            f"{BLOCKED_MIN_GFLOPS_1024} — if the speedup ratios above look "
            "healthy, check matmul_flops (TODO 4) before touching the tiling.")
    if sp_2048 < BLOCKED_VS_REORDERED_2048:
        die(f"blocked is only {sp_2048:.2f}x reordered at n=2048, at every "
            f"tile size in {BS_SWEEP_2048} (target >= "
            f"{BLOCKED_VS_REORDERED_2048}x). The reuse must come from YOUR "
            "tiles — is the bs argument actually shaping the loops? "
            "(README §1.3)")
    if blocked_2048["gflops"] < BLOCKED_MIN_GFLOPS_2048:
        die(f"blocked {blocked_2048['gflops']:.1f} GFLOP/s @2048 < "
            f"{BLOCKED_MIN_GFLOPS_2048} — if the ratios pass, suspect "
            "matmul_flops (TODO 4); if they fail too, check tile sizing.")

    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
