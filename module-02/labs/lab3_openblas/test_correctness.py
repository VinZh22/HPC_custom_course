"""Correctness tests for Lab 3 (OpenBLAS dgemm driver), reference = NumPy on
bit-identical inputs.

Run from the repo root:  pytest module-02/labs/lab3_openblas

Tier 2: dgemm_bench.c starts as a spec comment and nothing else — everything
below fails until you have written the whole driver. The spec comment at the
top of dgemm_bench.c is the contract these tests enforce.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "dgemm_bench"

VARIANT_RE = re.compile(
    r"variant=openblas threads=(\d+) best=([-+0-9.eE]+) "
    r"median=([-+0-9.eE]+) gflops=([-+0-9.eE]+)")


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, (
        "build failed — Tier 2: you write ALL of dgemm_bench.c yourself, "
        f"from the spec comment at the top of the file:\n{r.stdout}\n{r.stderr}")


def run_bin(n, reps, threads, dump=False):
    """Run the binary with OPENBLAS_NUM_THREADS pinned; return stdout."""
    build()
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads))
    if dump:
        env["MATMUL_DUMP"] = "1"
    r = subprocess.run([str(BIN), str(n), str(reps)],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return r.stdout


def parse_matrix(out, n):
    lines = out.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("# C")]
    assert starts, (f"no '# C n n' dump found in output — implement the "
                    f"MATMUL_DUMP=1 path of the spec:\n{out[:2000]}")
    rows = [[float(x) for x in lines[starts[0] + 1 + i].split()] for i in range(n)]
    return np.array(rows)


def lcg_fill(n, seed):
    """Bit-exact replica of the module-00 LCG fill the spec mandates."""
    s = seed
    out = np.empty(n)
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (s >> 8) / 16777216.0
    return out


def expected_C(n):
    A = lcg_fill(n * n, 1).reshape(n, n)
    B = lcg_fill(n * n, 2).reshape(n, n)
    return A @ B


# dgemm's result is deterministic for a FIXED thread count, but NOT guaranteed
# bit-identical ACROSS thread counts (partial sums are reduced in a different
# order). So each thread count is compared against NumPy with a tolerance —
# never one dump against another bitwise.
@pytest.mark.parametrize("threads", [1, 4])
def test_matches_numpy(threads):
    C = parse_matrix(run_bin(64, 1, threads, dump=True), 64)
    np.testing.assert_allclose(
        C, expected_C(64), rtol=1e-10, atol=1e-10,
        err_msg=(f"dgemm result disagrees with NumPy at n=64, "
                 f"OPENBLAS_NUM_THREADS={threads} — check the fill seeds "
                 "(A=1, B=2), CblasRowMajor, and that all three leading "
                 "dimensions are n"))


@pytest.mark.parametrize("threads", [1, 4])
def test_threads_field(threads):
    # The threads= field must report what OpenBLAS actually got, not a guess:
    # openblas_get_num_threads() after the env var is read. Verified stable
    # for the pthread build on the course machine (1 -> 1, 4 -> 4).
    out = run_bin(64, 1, threads)
    m = VARIANT_RE.search(out)
    assert m, f"no spec-format 'variant=openblas ...' line in:\n{out}"
    assert int(m.group(1)) == threads, (
        f"threads={m.group(1)} but OPENBLAS_NUM_THREADS={threads} — are you "
        "printing openblas_get_num_threads(), and is the env var reaching "
        "the process? (OMP_NUM_THREADS does not control the pthread build)")


def test_output_format():
    # bench.py parses these fields through common.bench — keep the contract.
    out = run_bin(64, 2, 2)
    assert re.search(r"n=64 reps=2 threads=\d+", out), (
        f"missing/misformatted header line 'n=<N> reps=<R> threads=<T>' in:\n{out}")
    m = VARIANT_RE.search(out)
    assert m, (f"no 'variant=openblas threads=<T> best=<s> median=<s> "
               f"gflops=<g>' line in:\n{out}")
    best, median, gflops = float(m.group(2)), float(m.group(3)), float(m.group(4))
    assert best > 0 and median >= best, "implausible best/median"
    # gflops is printed as flops/best/1e9, so this pins the FLOP count: the
    # classic n^3-instead-of-2n^3 slip fails here, not as a bench shortfall.
    implied_flops = gflops * best * 1e9
    assert implied_flops == pytest.approx(2 * 64**3, rel=0.05), (
        f"the printed GFLOP/s implies {implied_flops:.3g} FLOPs for n=64, "
        f"expected 2*64^3 = {2 * 64**3} — a multiply-add is 2 FLOPs")


def test_usage_exit_codes():
    build()
    r = subprocess.run([str(BIN), "0"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2, "n=0 must be rejected with exit code 2 (spec)"
    r = subprocess.run([str(BIN), "64", "0"], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 2, "reps=0 must be rejected with exit code 2 (spec)"


def test_valgrind_clean():
    # Runs the plain-ISA build (dgemm_bench_vg): valgrind can't decode
    # AVX-512 in YOUR code; OpenBLAS dispatches its own kernels at runtime
    # from the CPUID valgrind fakes, so it stays runnable. Measured on the
    # course machine with OPENBLAS_NUM_THREADS=1: 0 bytes in use at exit —
    # the full strict leak gate holds, no OpenBLAS exceptions needed.
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite,possible",
         str(LAB / "dgemm_bench_vg"), "64", "1"],
        capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"
