"""Correctness tests for Module 3 Diagnose (transpose_slow)."""
import os
import subprocess
from pathlib import Path
import numpy as np
import pytest

DIR = Path(__file__).resolve().parent
BIN = DIR / "transpose"


def lcg_mat(n: int, seed: int = 1) -> np.ndarray:
    s = np.uint64(seed)
    out = np.empty(n * n, dtype=np.float32)
    for i in range(n * n):
        s = (s * np.uint64(1664525) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
        out[i] = np.float32(np.uint32(s >> np.uint64(8))) / np.float32(16777216.0)
    return out.reshape(n, n)


def parse_dump(stdout: str, n: int) -> np.ndarray:
    lines = stdout.splitlines()
    idx = next(i for i, l in enumerate(lines) if l.startswith("# OUT "))
    return np.array([[float(x) for x in lines[idx + 1 + r].split()] for r in range(n)], dtype=np.float32)


@pytest.fixture(scope="module", autouse=True)
def build_binary():
    r = subprocess.run(["make", "-C", str(DIR)], capture_output=True, text=True)
    assert r.returncode == 0, f"make failed:\n{r.stderr}"


@pytest.mark.parametrize("n", [32, 65, 130])
def test_transpose_exact(n):
    env = {**os.environ, "DUMP_OUT": "1"}
    r = subprocess.run([str(BIN), str(n), "1", "transpose"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, f"transpose@{n} failed:\n{r.stderr}"
    got = parse_dump(r.stdout, n)
    ref = lcg_mat(n, 1).T
    np.testing.assert_array_equal(got, ref)


def test_compute_sanitizer():
    r = subprocess.run(["make", "-C", str(DIR), "memcheck"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"compute-sanitizer failed:\n{r.stdout}\n{r.stderr}"
