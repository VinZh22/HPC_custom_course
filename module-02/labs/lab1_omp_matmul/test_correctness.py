"""Correctness tests for Module 2 Lab 1 (OpenMP matmul + amdahl.py).

References: NumPy on bit-identical inputs (values), the binary against itself
across runs and thread counts (determinism — the race detector of this lab),
and synthetic Amdahl data for the Python side.

Run from the repo root:  pytest module-02/labs/lab1_omp_matmul
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "omp_matmul"

sys.path.insert(0, str(LAB))
import amdahl  # noqa: E402


# ------------------------------- C helpers --------------------------------


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run_dump(n, variant, bs=None, threads=4, reps=1):
    """Run one variant with MATMUL_DUMP=1 and return the printed C matrix.

    reps >= 1 so the timing loop (and its untouched-C guard) always runs
    before the dump — the dump is from a real timed configuration.
    """
    build()
    env = dict(os.environ, MATMUL_DUMP="1", OMP_NUM_THREADS=str(threads))
    cmd = [str(BIN), str(n), str(reps), variant]
    if bs is not None:
        cmd.append(str(bs))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return parse_matrix(r.stdout, n)


def parse_matrix(out, n):
    lines = out.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("# C")]
    assert starts, f"no '# C n n' dump found in output:\n{out[:2000]}"
    rows = [[float(x) for x in lines[starts[0] + 1 + i].split()] for i in range(n)]
    return np.array(rows)


def lcg_fill(n, seed):
    """Bit-exact replica of fill() in omp_matmul.c."""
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


# -------------------------------- C tests ---------------------------------


@pytest.mark.parametrize("n", [64, 100])
def test_serial_matches_numpy(n):
    # OMP_NUM_THREADS is set anyway — the serial kernel must not care.
    C = run_dump(n, "serial", threads=4)
    np.testing.assert_allclose(C, expected_C(n), rtol=1e-10, atol=1e-10,
                               err_msg=f"serial disagrees with NumPy at n={n} — "
                                       "re-check the kernel you pasted from "
                                       "module-01 (tile-edge min() clamping?)")


@pytest.mark.parametrize("n,bs", [(64, None), (100, None), (100, 32)])
def test_omp_matches_numpy(n, bs):
    # bs=32 at n=100: tile edges under parallelism — the classic place where
    # a wrong chunk/tile mapping reads or writes across a tile boundary.
    C = run_dump(n, "omp", bs=bs, threads=8)
    np.testing.assert_allclose(C, expected_C(n), rtol=1e-10, atol=1e-10,
                               err_msg=f"omp disagrees with NumPy at n={n} "
                                       f"bs={bs or 'default'} — a wrong result "
                                       "under threads usually means a shared "
                                       "loop index or two threads on one C "
                                       "tile (README §2.1)")


def test_omp_deterministic_across_runs_and_threads():
    # THE race detector of this lab. A correct tiling gives every C tile one
    # owner and keeps the k-accumulation order fixed, so the result is
    # BIT-identical: run to run, and 8 threads vs 1 thread.
    dumps8 = [run_dump(192, "omp", bs=64, threads=8) for _ in range(3)]
    dump1 = run_dump(192, "omp", bs=64, threads=1)
    for i, d in enumerate(dumps8[1:], start=2):
        assert np.array_equal(dumps8[0], d), (
            f"omp run {i} differs bitwise from run 1 at the same thread count "
            "— nondeterminism across identical runs is a data race: who owns "
            "each C tile? (README §2.1)")
    assert np.array_equal(dumps8[0], dump1), (
        "omp at 8 threads differs bitwise from 1 thread — a race, or the "
        "k-accumulation order changed with the thread count: keep the kk loop "
        "sequential inside each C-tile owner (README §2.1)")


def test_valgrind_clean():
    # Runs the plain-ISA build (omp_matmul_vg): valgrind can't decode AVX-512.
    # Leak gate is 'definite' ONLY — libgomp parks thread stacks that valgrind
    # reports as "possibly lost"; that's libgomp's business, not a lab bug.
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    env = dict(os.environ, OMP_NUM_THREADS="2")
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite",
         str(LAB / "omp_matmul_vg"), "100", "1", "all", "64"],
        capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"


def test_output_format():
    # bench.py parses these fields through common.bench — keep the contract.
    build()
    env = dict(os.environ, OMP_NUM_THREADS="6")
    r = subprocess.run([str(BIN), "64", "2", "all"],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    got = re.findall(r"variant=(\w+) threads=(\d+) best=([-+0-9.eE]+) "
                     r"median=([-+0-9.eE]+) gflops=([-+0-9.eE]+)", r.stdout)
    assert [g[0] for g in got] == ["serial", "omp"], \
        f"expected one line per variant (serial, omp), got:\n{r.stdout}"
    for name, threads, best, median, gflops in got:
        assert int(threads) == 6, \
            (f"{name}: threads={threads} but OMP_NUM_THREADS=6 — the variant "
             "line must echo the environment's thread count")
        assert float(best) > 0 and float(median) >= float(best), \
            f"{name}: implausible best/median"
        # gflops is printed as flops/best/1e9, so this pins the FLOP count:
        # the n^3-instead-of-2n^3 slip fails here, not as a bench mystery.
        implied_flops = float(gflops) * float(best) * 1e9
        assert implied_flops == pytest.approx(2 * 64**3, rel=0.05), \
            (f"{name}: printed GFLOP/s implies {implied_flops:.3g} FLOPs at "
             f"n=64, expected 2*64^3 = {2 * 64**3}")


# ------------------------------ amdahl tests ------------------------------


def test_amdahl_speedup_known_answers():
    assert amdahl.amdahl_speedup(64, 0.0) == pytest.approx(64.0), \
        "s=0 (no serial part) must scale perfectly: speedup(p, 0) = p"
    for p in (2, 8, 64, 128):
        assert amdahl.amdahl_speedup(p, 1.0) == pytest.approx(1.0), \
            "all-serial code (s=1) cannot speed up at any p"
    assert amdahl.amdahl_speedup(1, 0.3) == pytest.approx(1.0), \
        "one worker = no speedup, whatever s is"
    sp = [amdahl.amdahl_speedup(p, 0.05) for p in (1, 2, 4, 8, 16, 32)]
    assert all(b > a for a, b in zip(sp, sp[1:])), \
        "for s < 1, speedup must be strictly monotone in p"


@pytest.mark.parametrize("s_true", [0.0, 0.02, 0.2])
def test_fit_recovers_synthetic_s(s_true):
    threads = [1, 2, 4, 8, 16, 32, 64, 128]
    t1 = 3.7
    times = [t1 / amdahl.amdahl_speedup(p, s_true) for p in threads]
    s_fit = amdahl.fit_serial_fraction(threads, times)
    assert s_fit == pytest.approx(s_true, abs=1e-3), \
        (f"fit returned s={s_fit}, but the times were generated with "
         f"s={s_true} — check the objective: squared error on SPEEDUPS "
         "T(1)/T(p) (README §2.5)")


def test_efficiency_ideal_is_one():
    threads = [1, 2, 4, 8]
    times = [1.0 / p for p in threads]  # perfect strong scaling
    eff = amdahl.efficiency(threads, times)
    assert len(eff) == len(threads), "one efficiency per sweep point"
    assert list(eff) == pytest.approx([1.0] * len(threads)), \
        "ideal scaling has efficiency exactly 1.0 at every p"


def test_plot_scaling_smoke(tmp_path):
    threads = [1, 2, 4, 8, 16, 32, 64, 128]
    gfs = [12.0 * amdahl.amdahl_speedup(p, 0.01) for p in threads]
    out = tmp_path / "scaling.png"
    amdahl.plot_scaling(threads, gfs, 0.01, out)
    assert out.exists() and out.stat().st_size > 5_000, \
        "plot_scaling must save a real PNG to out_path (Agg backend)"
