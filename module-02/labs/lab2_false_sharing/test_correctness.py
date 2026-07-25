"""Correctness tests for Lab 2 (false-sharing histogram).

Reference = a bit-exact Python replica of the C LCG + numpy bincount.
Counts are integers, so every comparison is EXACT — a single lost or
duplicated increment fails.

Run from the repo root:  pytest module-02/labs/lab2_false_sharing
"""
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "hist"

NBINS = 16
N = 1 << 22  # 4M labels — every thread gets real work, still fast to check

PARALLEL_VARIANTS = ["columns", "padded", "private"]


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run_hist(n, variant, threads, reps=1, binary=BIN):
    build()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r = subprocess.run([str(binary), str(n), str(reps), variant],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, \
        (f"run failed (exit {r.returncode}) — if stderr says a variant left "
         f"the bins wrong, implement that TODO first:\n{r.stderr}")
    return r.stdout


def bins_from(out):
    """Parse the 'bin0=... bin15=...' line(s); single-variant runs have one."""
    got = re.findall(r"bin(\d+)=(\d+)", out)
    assert got, f"no 'bin0=... bin15=...' line in output:\n{out[:2000]}"
    assert len(got) == NBINS, \
        f"expected exactly {NBINS} binK=<count> fields, got {len(got)}"
    bins = np.zeros(NBINS, dtype=np.int64)
    for k, v in got:
        bins[int(k)] = int(v)
    return bins


def lcg_labels(n):
    """Bit-exact replica of fill_labels() in hist.c (seed 1), vectorized by
    state-doubling: k LCG steps compose to s -> (A*s + C) mod 2^32."""
    a, c, mask = 1664525, 1013904223, 0xFFFFFFFF
    s = np.array([(1 * a + c) & mask], dtype=np.uint64)  # state behind labels[0]
    A, C = a, c  # jump-by-len(s) coefficients
    while len(s) < n:
        s = np.concatenate([s, (s * A + C) & mask])
        A, C = (A * A) & mask, (A * C + C) & mask
    return ((s[:n] >> 8) % NBINS).astype(np.int64)


@lru_cache(maxsize=4)
def expected_bins(n):
    return np.bincount(lcg_labels(n), minlength=NBINS)


def test_serial_reference_matches_replica():
    # Validates the provided serial code against the Python replica — if THIS
    # fails, suspect the test environment, not your TODOs.
    got = bins_from(run_hist(N, "serial", 1))
    np.testing.assert_array_equal(got, expected_bins(N),
                                  err_msg="provided hist_serial disagrees with "
                                          "the Python LCG replica")


@pytest.mark.parametrize("threads", [1, 8])
@pytest.mark.parametrize("variant", PARALLEL_VARIANTS)
def test_parallel_bins_exact(variant, threads):
    got = bins_from(run_hist(N, variant, threads))
    assert int(got.sum()) == N, \
        (f"{variant} @T={threads}: bins sum to {got.sum()}, expected {N} — "
         "lost or duplicated increments; does each thread write only its own "
         "slots, and does the merge visit every thread's slots exactly once?")
    np.testing.assert_array_equal(
        got, expected_bins(N),
        err_msg=(f"{variant} @T={threads}: totals match but per-bin counts "
                 "don't — increments landed in the wrong slot; check the "
                 "table indexing math"))


def test_deterministic():
    # Same input, same integer counts — thread scheduling must not leak into
    # the results (it can't: every increment lands in exactly one slot).
    a = re.findall(r"bin\d+=\d+", run_hist(N, "all", 8))
    b = re.findall(r"bin\d+=\d+", run_hist(N, "all", 8))
    assert a == b, "two identical runs printed different counts"


def test_output_format():
    # bench.py parses these fields through common.bench — keep the contract.
    out = run_hist(N, "all", 4, reps=2)
    assert re.search(rf"^n={N} reps=2 threads=4 nbins={NBINS}$", out, re.M), \
        (f"header line must be 'n=<N> reps=<R> threads=<T> nbins={NBINS}' "
         f"with threads echoing OMP_NUM_THREADS; got:\n{out.splitlines()[0]}")
    rows = re.findall(r"variant=(\w+) threads=(\d+) best=([-+0-9.eE]+) "
                      r"median=([-+0-9.eE]+) geps=([-+0-9.eE]+)", out)
    assert [r[0] for r in rows] == ["serial"] + PARALLEL_VARIANTS, \
        f"expected one line per variant (serial, columns, padded, private):\n{out}"
    for name, threads, best, median, geps in rows:
        assert threads == "4", f"{name}: threads={threads} must echo OMP_NUM_THREADS"
        assert float(best) > 0 and float(median) >= float(best), \
            f"{name}: implausible best/median"
        assert float(geps) > 0, f"{name}: geps must be > 0"
    # one bins line per variant, each summing to N
    bins_lines = [l for l in out.splitlines() if l.startswith("bin0=")]
    assert len(bins_lines) == 4, \
        f"expected one bins line after each variant, got {len(bins_lines)}"
    for name, line in zip(["serial"] + PARALLEL_VARIANTS, bins_lines):
        total = sum(int(v) for v in re.findall(r"bin\d+=(\d+)", line))
        assert total == N, f"{name}: bins line sums to {total}, expected {N}"


def test_valgrind_clean():
    # The columns/padded variants heap-allocate their counter tables — losing
    # or overrunning them is this lab's natural memory bug. Plain-ISA build
    # (hist_vg): valgrind cannot decode AVX-512. Definite leaks only: libgomp
    # keeps its thread pool alive by design ("still reachable" is fine).
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    env = dict(os.environ, OMP_NUM_THREADS="2")
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite",
         str(LAB / "hist_vg"), str(1 << 20), "1", "all"],
        capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"
