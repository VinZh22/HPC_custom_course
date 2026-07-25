"""Correctness tests for pairsim_stuck, reference = NumPy on bit-identical inputs.

NOTE: these pass on the SHIPPED (slow) code too — the ticket is about speed,
not numbers. They exist so your fix can't quietly change the histogram.

Run from the repo root:  pytest module-02/diagnose/pairsim_stuck
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "pairsim"

E_REF, DIM, NBINS = 512, 64, 32


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run(e=E_REF, reps=1, threads=1):
    build()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r = subprocess.run([str(BIN), str(e), str(reps)],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return {k: float(v) for k, v in
            re.findall(r"(\w+)=([-+0-9.eE]+)", r.stdout)}


def hist_of(kv):
    missing = [b for b in range(NBINS) if f"hist{b}" not in kv]
    assert not missing, f"histogram keys missing from output: hist{missing}"
    return np.array([int(kv[f"hist{b}"]) for b in range(NBINS)])


def lcg_fill(n, seed):
    """Bit-exact replica of fill() in pairsim.c — (s>>8)/2^24 is exact in fp32."""
    s = seed
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((s >> 8) / 16777216.0)
    return out


def reference_hist(e):
    """The histogram in matrix form: fp64 Gram of the fp32 embeddings, cosine,
    bin, upper triangle. fp64 accumulation of exact fp32 products — summation
    order differs from C, but no similarity lands within an ulp of a bin edge
    at this seed/size (verified empirically), so the comparison is exact."""
    A64 = lcg_fill(e * DIM, 1).reshape(e, DIM).astype(np.float64)
    G = A64 @ A64.T
    nrm = np.sqrt(np.diag(G))
    sim = G / np.outer(nrm, nrm)
    bins = np.clip(((sim + 1.0) * 0.5 * NBINS).astype(int), 0, NBINS - 1)
    iu = np.triu_indices(e, k=1)
    return np.bincount(bins[iu], minlength=NBINS)


REF = reference_hist(E_REF)


@pytest.mark.parametrize("threads", [1, 8])
def test_histogram_matches_numpy(threads):
    got = hist_of(run(threads=threads))
    bad = np.nonzero(got != REF)[0]
    assert not bad.size, (
        f"histogram disagrees with NumPy at T={threads}, bins {bad.tolist()}: "
        f"got {got[bad].tolist()}, expected {REF[bad].tolist()} — "
        "pair counts must not depend on the thread count")


def test_deterministic_across_runs():
    a = hist_of(run(threads=8))
    b = hist_of(run(threads=8))
    assert np.array_equal(a, b), \
        "two identical T=8 runs produced different histograms"


def test_output_format():
    # bench.py parses these fields — keep the contract.
    out = run(e=E_REF, reps=2, threads=4)
    for key in ("n", "dim", "reps", "threads", "nbins", "best", "median",
                "mpairs"):
        assert key in out, f"no {key}= field in output"
    assert (out["n"], out["dim"], out["nbins"]) == (E_REF, DIM, NBINS)
    assert out["threads"] == 4, \
        "threads= must echo OMP_NUM_THREADS (bench.py trusts it)"
    assert 0 < out["best"] <= out["median"], "implausible best/median"
    assert out["mpairs"] > 0
    total = int(hist_of(out).sum())
    assert total == E_REF * (E_REF - 1) // 2, \
        f"histogram holds {total} pairs, expected all {E_REF * (E_REF - 1) // 2}"


def test_valgrind_clean():
    # Runs the plain-ISA build (pairsim_vg): valgrind cannot decode AVX-512.
    # 2 threads, small E — valgrind serializes threads, keep it quick.
    # definite leaks only: libgomp parks thread stacks as "possibly lost".
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite",
         str(LAB / "pairsim_vg"), "256", "1"],
        capture_output=True, text=True, timeout=600,
        env=dict(os.environ, OMP_NUM_THREADS="2"))
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"
