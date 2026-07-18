"""Correctness tests for Lab 1 (matmul ladder), reference = NumPy on bit-identical inputs.

Run from the repo root:  pytest module-01/labs/lab1_matmul
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "matmul"

VARIANTS = ["naive", "reordered", "blocked"]


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run_dump(n, variant, bs=64):
    """Run one variant with MATMUL_DUMP=1 and return the printed C matrix."""
    build()
    env = dict(os.environ, MATMUL_DUMP="1")
    r = subprocess.run([str(BIN), str(n), "1", variant, str(bs)],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return parse_matrix(r.stdout, n)


def parse_matrix(out, n):
    lines = out.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("# C")]
    assert starts, f"no '# C n n' dump found in output:\n{out[:2000]}"
    rows = [[float(x) for x in lines[starts[0] + 1 + i].split()] for i in range(n)]
    return np.array(rows)


def lcg_fill(n, seed):
    """Bit-exact replica of fill() in matmul.c."""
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


@pytest.mark.parametrize("variant", VARIANTS)
def test_small_square(variant):
    C = run_dump(64, variant)
    np.testing.assert_allclose(C, expected_C(64), rtol=1e-10, atol=1e-10,
                               err_msg=f"{variant} disagrees with NumPy at n=64")


@pytest.mark.parametrize("variant", VARIANTS)
def test_awkward_size(variant):
    # n=100: not a power of two, not a multiple of any sane block size —
    # catches swapped indices and (for blocked) missing tile-edge handling.
    C = run_dump(100, variant)
    np.testing.assert_allclose(C, expected_C(100), rtol=1e-10, atol=1e-10,
                               err_msg=f"{variant} disagrees with NumPy at n=100")


@pytest.mark.parametrize("bs", [1, 32, 64, 256])
def test_blocked_any_block_size(bs):
    # bs=1 (degenerate), bs>n (one tile), and in-between must all be correct.
    C = run_dump(100, "blocked", bs=bs)
    np.testing.assert_allclose(C, expected_C(100), rtol=1e-10, atol=1e-10,
                               err_msg=f"blocked is wrong for bs={bs} at n=100")


def test_valgrind_clean():
    # Tile-edge index bugs read out of bounds long before they corrupt results.
    # Runs the plain-ISA build (matmul_vg): valgrind cannot decode AVX-512.
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite,possible",
         str(LAB / "matmul_vg"), "100", "1", "all", "64"],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"


def test_output_format():
    # bench.py and Lab 2 parse these fields — keep the contract.
    build()
    r = subprocess.run([str(BIN), "64", "2", "all"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = re.findall(r"variant=(\w+) best=([-+0-9.eE]+) median=([-+0-9.eE]+) "
                     r"gflops=([-+0-9.eE]+)", r.stdout)
    assert [g[0] for g in got] == VARIANTS, \
        f"expected one line per variant (naive, reordered, blocked), got:\n{r.stdout}"
    for name, best, median, gflops in got:
        assert float(best) > 0 and float(median) >= float(best), \
            f"{name}: implausible best/median"
        assert float(gflops) > 0, \
            f"{name}: gflops=0 — implement TODO 4 (matmul_flops)"
        # gflops is printed as flops/best/1e9, so this pins the FLOP count
        # itself: the classic n^3-instead-of-2n^3 slip fails here, not as a
        # mysterious bench shortfall.
        implied_flops = float(gflops) * float(best) * 1e9
        assert implied_flops == pytest.approx(2 * 64**3, rel=0.05), \
            (f"{name}: the printed GFLOP/s implies {implied_flops:.3g} FLOPs "
             f"for n=64, expected 2*64^3 = {2 * 64**3} — check TODO 4 "
             "(a multiply-add is 2 FLOPs)")
