"""Correctness tests for Module 3 Lab 3 (Softmax & LayerNorm)."""
import os
import subprocess
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parent
BIN = LAB / "softmax_ln"


def lcg_arr(n: int, seed: int, shift: float = 0.0) -> np.ndarray:
    s = np.uint64(seed)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s * np.uint64(1664525) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
        out[i] = (np.float32(np.uint32(s >> np.uint64(8))) / np.float32(16777216.0) - np.float32(0.5)) * np.float32(4.0) + np.float32(shift)
    return out


def parse_dump(stdout: str, rows: int) -> np.ndarray:
    lines = stdout.splitlines()
    idx = next(i for i, l in enumerate(lines) if l.startswith("# OUT "))
    return np.array([[float(x) for x in lines[idx + 1 + r].split()] for r in range(rows)], dtype=np.float32)


@pytest.fixture(scope="module", autouse=True)
def build_binary():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"make failed:\n{r.stderr}"


@pytest.mark.parametrize("d,shift", [(64, 0.0), (768, 0.0), (1000, 80.0)])
def test_softmax_matches_torch(d, shift):
    rows = 8
    env = {**os.environ, "DUMP_OUT": "1"}
    r = subprocess.run([str(BIN), str(rows), str(d), "1", "softmax", str(shift)],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, f"softmax failed:\n{r.stderr}"
    got = parse_dump(r.stdout, rows)
    x = torch.from_numpy(lcg_arr(rows * d, 1, shift).reshape(rows, d))
    ref = F.softmax(x, dim=-1).numpy()
    assert np.isfinite(got).all(), "NaN/Inf detected — did you subtract row max before expf()?"
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("d,shift", [(64, 0.0), (768, 0.0), (1000, 50.0)])
def test_layernorm_matches_torch(d, shift):
    rows = 8
    env = {**os.environ, "DUMP_OUT": "1"}
    r = subprocess.run([str(BIN), str(rows), str(d), "1", "layernorm", str(shift)],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, f"layernorm failed:\n{r.stderr}"
    got = parse_dump(r.stdout, rows)
    x = torch.from_numpy(lcg_arr(rows * d, 1, shift).reshape(rows, d))
    g = torch.from_numpy(lcg_arr(d, 2, 1.0))
    b = torch.from_numpy(lcg_arr(d, 3, 0.0))
    ref = F.layer_norm(x, (d,), g, b, eps=1e-5).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_compute_sanitizer():
    r = subprocess.run(["make", "-C", str(LAB), "memcheck"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"compute-sanitizer failed:\n{r.stdout}\n{r.stderr}"
