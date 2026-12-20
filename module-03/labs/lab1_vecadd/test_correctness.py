"""Correctness tests for Module 3 Lab 1 (CUDA vector add)."""
import os
import re
import subprocess
from pathlib import Path
import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "vecadd"


def lcg_float32(n: int, seed: int) -> np.ndarray:
    s = np.uint64(seed)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s * np.uint64(1664525) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
        out[i] = np.float32(np.uint32(s >> np.uint64(8))) / np.float32(16777216.0)
    return out


@pytest.fixture(scope="module", autouse=True)
def build_binary():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"make failed:\n{r.stderr}"


@pytest.mark.parametrize("n", [1, 31, 32, 257, 1025, 4096])
def test_vecadd_exact(n):
    env = {**os.environ, "VECADD_DUMP": "1"}
    r = subprocess.run([str(BIN), str(n), "2"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, f"binary failed:\n{r.stderr}"
    lines = r.stdout.splitlines()
    idx = next(i for i, l in enumerate(lines) if l.startswith("# C "))
    vals = np.array([float(x) for x in lines[idx + 1 : idx + 1 + n]], dtype=np.float32)
    ref = lcg_float32(n, 1) + lcg_float32(n, 2)
    np.testing.assert_allclose(vals, ref, rtol=1e-6, atol=1e-7)


def test_output_format():
    r = subprocess.run([str(BIN), "100000", "3"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert re.search(r"variant=vecadd\s+best=[0-9.eE+-]+\s+median=[0-9.eE+-]+\s+gbps=[0-9.eE+-]+", r.stdout)


def test_compute_sanitizer():
    r = subprocess.run(["make", "-C", str(LAB), "memcheck"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"compute-sanitizer failed:\n{r.stdout}\n{r.stderr}"
