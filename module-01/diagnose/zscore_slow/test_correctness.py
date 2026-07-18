"""Correctness tests for zscore_slow, reference = NumPy on bit-identical inputs.

NOTE: these pass on the SHIPPED (slow) code too — the defect is not in the
numbers. They exist so your fix can't quietly change the results.

Run from the repo root:  pytest module-01/diagnose/zscore_slow
"""
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent
S, F = 1024, 64  # small: the pure-Python LCG replica must stay fast


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run(s=S, f=F):
    build()
    r = subprocess.run([str(LAB / "zscore"), str(s), str(f)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return {k: float(v) for k, v in
            re.findall(r"(\w+)=([-+0-9.eE]+)", r.stdout)}


def lcg_fill(n, seed):
    """Bit-exact replica of fill() in zscore.c."""
    s = seed
    out = np.empty(n)
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (s >> 8) / 16777216.0
    return out


X = lcg_fill(S * F, 1).reshape(S, F)
Z = (X - X.mean(axis=0)) / X.std(axis=0)  # population std, like the C code


def test_prestats_feature0():
    out = run()
    assert out["mean0"] == pytest.approx(X[:, 0].mean(), rel=1e-9)
    assert out["std0"] == pytest.approx(X[:, 0].std(), rel=1e-9)


def test_standardized_values():
    out = run()
    assert out["col0_mean"] == pytest.approx(0.0, abs=1e-9), \
        "feature 0 must have mean ~0 after standardization"
    assert out["row7_sum"] == pytest.approx(Z[7].sum(), rel=1e-9), \
        "standardized values disagree with NumPy"


def test_shape_line():
    out = run()
    assert (out["samples"], out["features"]) == (S, F)
