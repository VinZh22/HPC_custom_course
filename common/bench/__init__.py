"""common.bench v1 — the course-wide benchmark harness.        Tier 2 skeleton.

You already wrote all of this once: run/parse/best-of in module-00 lab 2's
bench.py and module-01 lab 1's, the math and the plot in module-01 lab 2.
Lab 4 is the refactor: ONE implementation, importable everywhere. Every later
module benches through this package — build it to last (v2 grows GPU timing
in Module 3, scaling plots in Module 5).

Contract (function-by-function docstrings below; tests in
module-01/labs/lab4_bench_harness/ pin every behavior):

    from common.bench import run_binary, gflops, plot_roofline, check, finish

No third-party deps beyond matplotlib. Keep it a single file until v2 forces
otherwise. TUTOR.md note: this file IS a Module 1 lab — the hint ladder
applies until Lab 4's tests are green and its bench PASSes.
"""
import os
import re
import subprocess

__all__ = [
    "parse_keyvals", "run_binary", "best_of",
    "gflops", "gbps", "arithmetic_intensity",
    "attainable_gflops", "ridge_ai", "plot_roofline",
    "check", "finish",
]


# ------------------------------ run & parse -------------------------------


def parse_keyvals(text: str):
    """Every course binary prints `key=<number>` fields (module-00 convention).
    Return {key: float} for all such fields in `text`; ignore anything whose
    value doesn't parse as a float. (Your module-00 bench.py regex, verbatim.)
    """
    matches = re.findall(r"(\w+)=([-+0-9.eE]+)", text)
    res = {}
    for key, val in matches:
        try:
            val_float = float(val)
            res[key] = val_float
        except ValueError:
            pass

    return res


def run_binary(cmd, timeout=600, env_extra=None):
    """Run `cmd` (a list, subprocess-style); return parse_keyvals(stdout).

    - On non-zero exit: raise RuntimeError whose message includes the command
      and stderr (a silent 139 cost you an afternoon once — never again).
    - `env_extra`: dict merged over os.environ (e.g. {"OMP_NUM_THREADS": "1"}).
    """
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env_extra)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {p.returncode}\n{p.stderr}")
    return parse_keyvals(text=p.stdout)



def best_of(fn, k, key="best", minimize=True):
    """Call `fn` (no args, returns a dict) `k` times; return the run with the
    smallest `run[key]` (largest if minimize=False). The shared-machine
    policy from module-00: the quietest run is the machine, the rest is
    neighbors."""
    res = fn()
    for _ in range(k-1):
        run = fn()
        if minimize:
            if res[key] > run[key]:
                res = run
        else:
            if res[key] < run[key]:
                res = run

    return res


# ------------------------------ the numbers -------------------------------


def gflops(flops, seconds):
    """FLOPs + seconds -> GFLOP/s."""
    return (flops * 1e-9)/seconds


def gbps(nbytes, seconds):
    """Bytes moved + seconds -> GB/s (decimal GB, like STREAM)."""
    return (nbytes * 1e-9)/seconds


def arithmetic_intensity(flops, nbytes):
    """FLOPs per byte — the x axis of every roofline you'll ever draw."""
    return flops/nbytes


# ------------------------------ roofline ----------------------------------


def attainable_gflops(ai, peak_gflops, bw_gbs):
    """min(compute roof, ai * memory roof) — Lab 2's TODO 2, now housed here."""
    return min(ai*bw_gbs, peak_gflops)


def ridge_ai(peak_gflops, bw_gbs):
    """The AI where memory-bound becomes compute-bound — Lab 2's TODO 3."""
    return peak_gflops/bw_gbs


def plot_roofline(peak_gflops, bw_gbs, kernels, out_path,
                  scalar_gflops=None, title="Roofline"):
    """Lab 2's TODO 6, generalized: log-log roofline saved to out_path (PNG).
    `kernels` is a list of (name, ai, gflops) placed as labeled points;
    `scalar_gflops`, if given, is drawn as a second (lower) compute roof.
    Import matplotlib inside and use the Agg backend (CI has no display)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: F401

    fig, ax = plt.subplots()

    ax.set_xscale("log")
    ax.set_yscale("log")

    x0, y0 = 0.000001, 0.000001
    x1, y1 = ridge_ai(peak_gflops, bw_gbs), peak_gflops

    ax.plot([x0, x1], [y0, y1], label="memory roof")

    ax.plot(x1, y1, marker="o", color="red")

    for name, ai, gflops in kernels:
        ax.plot(ai, gflops, label=name, marker="x", color="black")

    ax.axhline(peak_gflops, linestyle="--", label="peak GFLOP/s")

    if scalar_gflops:
        ax.axhline(scalar_gflops, linestyle="--", label="scalar GFLOP/s")

    ax.set_xlabel("Arithmetic Intensity (FLOPs/byte)")
    ax.set_ylabel("GFLOP/s")
    ax.legend()
    fig.savefig(out_path)
    plt.close(fig)


# ------------------------------ gates --------------------------------------


def check(name, ok, detail=""):
    """Print one gate line and return `ok`:
        [ ok ] <name>            or        [FAIL] <name> — <detail>
    (Same visual language as module-00's check_env.py.)"""
    print(f"[{" ok " if ok else "FAIL"}] {name} {"- "+detail if not ok else ""}")
    return ok

def finish(oks):
    """The one-line verdict every bench.py ends with: print "PASS" if all
    `oks` are truthy (else "FAIL") and return the matching exit code (0/1),
    ready for sys.exit()."""
    passed = True
    for ok in oks:
        if not ok:
            passed = False
            break

    if passed:
        print("PASS")
        return 0

    else:
        print("FAIL")
        return 1
