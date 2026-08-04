#!/usr/bin/env python3
"""Lab 2 — your machine's roofline, with your kernels on it.     Tier 1 skeleton.

Implement the five TODO functions (the roofline math) and the plot; the
measurement plumbing (building/running peakflops, STREAM, the module-00 dot
product) is provided — it's the same subprocess/parse glue as every bench.py.

Needs Lab 1 finished first: reads ../lab1_matmul/measurements.json (re-run
Lab 1's bench after any matmul change — this file is a snapshot, not live).

Run from the repo root:  python3 module-01/labs/lab2_roofline/roofline.py
Output (parsed by bench.py and the tests — keep the format):
  peak_gflops=<x> scalar_gflops=<y> bw_gbs=<z>
  theory_gflops=<t> ridge_ai=<r>
  kernel=<name> ai=<a> gflops=<g>        (one line per placed kernel)
  plot=<path>
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
M0_DOT = REPO / "module-00" / "labs" / "lab2_dotprod"

# Plug YOUR machine's numbers in here (lscpu + the module-00 cluster report):
# the datasheet BASE clock in GHz — deliberately the "paper" number, so you can
# see how far the measured peak lands above it (that gap is turbo; §1.4) —
# fp64 SIMD lanes per vector register (AVX-512: 512/64 = 8), FMA ports per core.
CPU_GHZ = 2.1
SIMD_LANES_F64 = 8
FMA_PORTS = 2

# Big enough that the vectors can't hide in any cache (>> L3) — the dot product
# must stream from DRAM for its roofline placement to be honest.
DOT_N = 30_000_000

# ------------------------------- your part --------------------------------


def theoretical_peak_gflops(ghz, simd_lanes_f64, fma_ports):
    """Paper peak fp64 GFLOP/s of ONE core (module-00 README §0.7 formula).

    An FMA counts as 2 FLOPs, and each FMA port retires one full-width vector
    FMA per cycle.
    """
    return 2*ghz*simd_lanes_f64*fma_ports


def attainable_gflops(ai, peak_gflops, bw_gbs):
    """The roofline itself: best-case GFLOP/s for a kernel of arithmetic
    intensity `ai` (FLOPs/byte) on a machine with the given compute peak and
    memory bandwidth. One min(), two regimes."""
    return min(ai*bw_gbs, peak_gflops)


def ridge_ai(peak_gflops, bw_gbs):
    """The AI where the two roofline regimes meet. Left of it: memory-bound.
    Right of it: compute-bound."""
    return peak_gflops/bw_gbs


def ai_dot(n):
    """Arithmetic intensity of dot(x, y) on two fp64 vectors of length n:
    FLOPs performed / bytes that must move from DRAM (you counted both in
    module-00 lab 2)."""
    return 1/8


def ai_matmul_min_traffic(n):
    """AI of an n x n fp64 matmul under MINIMUM COMPULSORY traffic: each of
    A, B is read once, C is read and written once — 4·n² doubles total.
    (A cache-oblivious ideal; real kernels move more. That gap is Lab 1.)"""
    return n * (1/16)


def plot_roofline(peak_gflops, scalar_gflops, bw_gbs, kernels, out_path):
    """TODO 6 — the roofline plot (log-log). Requirements:
      - x axis: arithmetic intensity (FLOPs/byte), y axis: GFLOP/s, both log.
      - the memory roof: the line gflops = ai * bw_gbs, drawn up to where it
        meets each compute roof.
      - two horizontal compute roofs: peak_gflops (vector+FMA) and
        scalar_gflops (what unvectorized code can hope for), labeled.
      - the ridge point of the main roof marked (ridge_ai()).
      - each (name, ai, gflops) in `kernels` as a labeled point.
      - saved to out_path (PNG). matplotlib is imported for you below.
    Plotting is TUTOR.md "unrestricted zone" — ask Claude anything about
    matplotlib itself; what belongs on the plot is specified above.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: F401

    fig, ax = plt.subplots()

    ax.set_xscale("log")
    ax.set_yscale("log")

    x0, y0 = 0, 0
    x1, y1 = ridge_ai(peak_gflops, bw_gbs), peak_gflops

    ax.plot([x0, x1], [y0, y1], label="memory roof")

    ax.plot(x1, y1, marker="o", color="red")

    for name, ai, gflops in kernels:
        ax.plot(ai, gflops, label=name, marker="x", color="black")

    ax.axhline(peak_gflops, linestyle="--", label="peak GFLOP/s")

    ax.axhline(scalar_gflops, linestyle="--", label="scalar GFLOP/s")

    ax.set_xlabel("Arithmetic Intensity (FLOPs/byte)")
    ax.set_ylabel("GFLOP/s")
    ax.legend()
    fig.savefig(out_path)
    plt.close(fig)

    
# ------------------------------ provided glue ------------------------------


def _run(cmd, env_extra=None, timeout=1800):
    env = dict(os.environ, **(env_extra or {}))
    p = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=timeout, env=env)
    if p.returncode != 0:
        sys.exit(f"command failed ({' '.join(map(str, cmd))}):\n{p.stderr}")
    return p.stdout


def _keyvals(text):
    return {k: float(v) for k, v in re.findall(r"(\w+)=([-+0-9.eE]+)", text)}


def build_tools():
    _run(["make", "-C", str(LAB)])
    _run(["make", "-C", str(M0_DOT)])


def measure_peak(binary, iters):
    """Best of 3 invocations of ./peakflops or ./peakflops_scalar."""
    return max(_keyvals(_run([str(LAB / binary), str(iters)]))["gflops"]
               for _ in range(3))


def measure_stream_1t_gbs():
    """Single-thread STREAM Triad, in GB/s (the memory roof for ONE core —
    one core cannot pull the whole socket's bandwidth; README §1.2)."""
    out = _run([str(LAB / "stream")],
               env_extra={"OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "true"})
    m = re.search(r"Triad:\s+([0-9.]+)", out)
    if not m:
        sys.exit(f"could not find Triad line in STREAM output:\n{out[-2000:]}")
    return float(m.group(1)) / 1000.0  # STREAM prints MB/s


def measure_dot_gflops():
    """Module-00 dot product, DRAM-resident (n=DOT_N), measured GFLOP/s."""
    out = _run([str(M0_DOT / "dotprod_O3"), str(DOT_N), "5"])
    return _keyvals(out)["gflops"]


def load_matmul_measurements():
    path = LAB.parent / "lab1_matmul" / "measurements.json"
    if not path.exists():
        sys.exit(f"{path} not found — finish Lab 1 (its bench.py writes it) first.")
    data = json.loads(path.read_text())
    return data["n"], {v: d["gflops"] for v, d in data["variants"].items()}


def main():
    build_tools()

    peak = measure_peak("peakflops", 200_000_000)      # ~0.5 s per pass
    scalar = measure_peak("peakflops_scalar", 40_000_000)  # scalar is ~12x slower
    bw = measure_stream_1t_gbs()
    theory = theoretical_peak_gflops(CPU_GHZ, SIMD_LANES_F64, FMA_PORTS)
    ridge = ridge_ai(peak, bw)

    print(f"peak_gflops={peak:.2f} scalar_gflops={scalar:.2f} bw_gbs={bw:.2f}")
    print(f"theory_gflops={theory:.2f} ridge_ai={ridge:.3f}")

    kernels = [("dot_dram", ai_dot(DOT_N), measure_dot_gflops())]
    n, matmul = load_matmul_measurements()
    for name, gflops in matmul.items():
        kernels.append((f"matmul_{name}", ai_matmul_min_traffic(n), gflops))

    for name, ai, gf in kernels:
        print(f"kernel={name} ai={ai:.4f} gflops={gf:.2f}")
    # the roofline used as a *prediction* (TODO 2 at work — bench checks the
    # measured dot lands near this):
    print(f"dot_predicted={attainable_gflops(ai_dot(DOT_N), peak, bw):.2f}")

    out_path = LAB / "roofline.png"
    plot_roofline(peak, scalar, bw, kernels, out_path)
    print(f"plot={out_path}")


if __name__ == "__main__":
    main()
