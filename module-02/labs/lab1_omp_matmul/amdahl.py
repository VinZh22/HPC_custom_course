"""Lab 1 — the scaling math: Amdahl's law, the fit, the plot.   Tier 1 skeleton.

Four TODO functions. bench.py imports this file to fit YOUR measured thread
sweep and draw scaling.png; test_correctness.py pins each function on
synthetic data first, so you can finish this before the C part (README §2.5).

Conventions: `threads` and `times` (or `gflops`) are equal-length sequences
from the bench sweep; the entry with threads == 1 defines T(1); times are
best-of seconds.
"""


def amdahl_speedup(p, s):
    """TODO 1 — Amdahl's law (README §2.5).

    Speedup of a program whose serial fraction is `s` (0 ≤ s ≤ 1) when its
    parallel part is spread over `p` workers:  1 / (s + (1 - s) / p).
    Scalar in, float out.
    """
    raise NotImplementedError("TODO 1: amdahl_speedup (README §2.5)")


def fit_serial_fraction(threads, times):
    """TODO 2 — fit s to a measured strong-scaling sweep (README §2.5).

    Return the s ∈ [0, 1] minimizing the squared error between the measured
    speedups T(1)/T(p) and amdahl_speedup(p, s), over all sweep points.
    Method is your choice — a grid search at 1e-4 resolution is entirely
    fine (the objective is 1-D and cheap; think before reaching for scipy).
    Must recover the s of synthetically generated Amdahl times to ≤ 1e-3
    (the tests check s_true ∈ {0.0, 0.02, 0.2}).
    """
    raise NotImplementedError("TODO 2: fit_serial_fraction (README §2.5)")


def efficiency(threads, times):
    """TODO 3 — parallel efficiency per sweep point (README §2.5).

    Return a list, same length as `threads`: T(1) / (T(p) · p) for each p.
    Ideal scaling gives 1.0 everywhere; what you measured won't.
    """
    raise NotImplementedError("TODO 3: efficiency (README §2.5)")


def plot_scaling(threads, gflops, s_fit, out_path,
                 title="OpenMP matmul strong scaling"):
    """TODO 4 — the strong-scaling plot bench.py saves as scaling.png.

    log2 x-axis (thread counts are powers-of-two-ish). Three curves:
      - measured GFLOP/s vs threads, with markers;
      - ideal linear scaling: a straight reference line through the
        1-thread point (1-thread GFLOP/s × p);
      - the Amdahl fit: 1-thread GFLOP/s × amdahl_speedup(p, s_fit).
    Legend, grid, axis labels, title; save a PNG to `out_path`.

    matplotlib on this box: import it INSIDE this function, use the Agg
    backend, and set os.environ.setdefault("MPLCONFIGDIR",
    tempfile.gettempdir()) BEFORE importing pyplot (the default config dir
    is not writable here) — same recipe as common/bench's plot_roofline.
    """
    raise NotImplementedError("TODO 4: plot_scaling (README §2.5)")
