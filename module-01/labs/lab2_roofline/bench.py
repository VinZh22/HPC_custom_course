#!/usr/bin/env python3
"""Lab 2 gate: is your roofline internally consistent — and does it predict?

This lab's target is consistency rather than raw speed (stated deviation,
module README): the measurements are made by provided tools; your work is the
model around them. PASS requires ALL of:

  - 60 <= peak_gflops <= 200   (the provided peakflops tool hits ~120 here;
                                well under = build/flags problem; far above =
                                the compiler deleted the loop — one core
                                cannot exceed clock x lanes x 2 x ports)
  - peak >= 2x scalar          (if SIMD doesn't show, something is off)
  - 4 <= bw_gbs <= 60          (single-THREAD stream; the 96-thread number
                                from module-00 does not belong here)
  - ridge_ai == peak/bw        (your ridge_ai(), at the measured point)
  - dot_dram lands on the memory roof: measured GFLOP/s within [0.4x, 2.5x]
    of attainable_gflops(ai_dot, peak, bw) — the roofline PREDICTED your
    module-00 kernel's ceiling from two machine numbers. That's the point.
    (The exact AI value is pinned by test_correctness; this window checks
    the kernel really ran DRAM-resident.)
  - matmul kernels present with ai = n/16, none above 1.05x the compute roof
  - roofline.png written and non-trivial

Needs Lab 1 finished (measurements.json). Runtime ~1 minute.
"""
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent

MIN_PEAK, MAX_PEAK, MIN_PEAK_VS_SCALAR = 60.0, 200.0, 2.0
BW_RANGE = (4.0, 60.0)
DOT_PRED_WINDOW = (0.4, 2.5)  # measured/predicted; reference lands ~0.6-0.8 here


def die(msg):
    print(msg)
    print("FAIL")
    sys.exit(1)


def main():
    p = subprocess.run([sys.executable, str(LAB / "roofline.py")],
                       capture_output=True, text=True, timeout=1800)
    print(p.stdout, end="")
    if p.returncode != 0:
        die(f"roofline.py failed:\n{p.stderr[-3000:]}")

    kv = {k: float(v) for k, v in
          re.findall(r"\b(peak_gflops|scalar_gflops|bw_gbs|theory_gflops|"
                     r"ridge_ai)=([-+0-9.eE]+)", p.stdout)}
    kernels = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in
               re.finditer(r"kernel=(\w+) ai=([-+0-9.eE]+) gflops=([-+0-9.eE]+)",
                           p.stdout)}
    plot = re.search(r"plot=(\S+)", p.stdout)

    for field in ("peak_gflops", "scalar_gflops", "bw_gbs", "ridge_ai"):
        if field not in kv:
            die(f"missing {field}= line in roofline.py output")

    peak, scalar, bw = kv["peak_gflops"], kv["scalar_gflops"], kv["bw_gbs"]
    if peak < MIN_PEAK:
        die(f"peak {peak:.0f} GFLOP/s < {MIN_PEAK} — the provided tool reaches "
            "~120 here; check the Makefile was used as shipped (zmm flags).")
    if peak > MAX_PEAK:
        die(f"peak {peak:.0f} GFLOP/s > {MAX_PEAK}: no single core does that "
            "in fp64 — the compiler collapsed the timing loop (peakflops.c "
            "explains how it once happened).")
    if peak < MIN_PEAK_VS_SCALAR * scalar:
        die(f"peak ({peak:.0f}) < {MIN_PEAK_VS_SCALAR}x scalar ({scalar:.0f}) — "
            "the vectorized build isn't vectorized.")
    if not BW_RANGE[0] <= bw <= BW_RANGE[1]:
        die(f"bw_gbs={bw:.1f} outside {BW_RANGE} — is stream really running "
            "with OMP_NUM_THREADS=1?")
    if abs(kv["ridge_ai"] - peak / bw) > 1e-3 * (peak / bw):
        die(f"ridge_ai={kv['ridge_ai']:.3f} but peak/bw={peak / bw:.3f} — "
            "check ridge_ai() (TODO 3).")

    if "dot_dram" not in kernels:
        die("no kernel=dot_dram line — the module-00 dot product placement "
            "is missing.")
    ai, measured = kernels["dot_dram"]
    predicted = min(peak, ai * bw)
    ratio = measured / predicted
    print(f"dot_dram: predicted {predicted:.2f} GFLOP/s from the roofline, "
          f"measured {measured:.2f}  (ratio {ratio:.2f})")
    if not DOT_PRED_WINDOW[0] <= ratio <= DOT_PRED_WINDOW[1]:
        die(f"dot_dram measured/predicted = {ratio:.2f}, outside "
            f"{DOT_PRED_WINDOW}: either ai_dot (TODO 4) is wrong, or the "
            "kernel isn't DRAM-resident. n must stay >> L3.")

    mm = {k: v for k, v in kernels.items() if k.startswith("matmul_")}
    if len(mm) < 3:
        die(f"expected 3 matmul kernels placed, found {sorted(mm)} — is Lab 1's "
            "measurements.json complete?")
    for name, (ai, gf) in mm.items():
        if abs(ai - 64.0) > 1e-6:
            die(f"{name}: ai={ai} but the minimum-traffic AI at n=1024 is "
                "1024/16 = 64 — check ai_matmul_min_traffic (TODO 5).")
        if gf > 1.05 * peak:
            die(f"{name}: {gf:.0f} GFLOP/s is above your measured compute roof "
                f"({peak:.0f}) — one of the two measurements is lying.")

    if not plot:
        die("no plot=<path> line — plot_roofline (TODO 6) must save the figure.")
    path = Path(plot.group(1))
    if not path.exists() or path.stat().st_size < 5_000:
        die(f"{path} missing or trivially small — is the figure actually drawn?")

    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
