"""Correctness tests for Lab 2 (roofline math) — pure known-answer tests,
no benchmarks run here (that's bench.py's job).

Run from the repo root:  pytest module-01/labs/lab2_roofline
"""
import importlib.util
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parent


def _load():
    spec = importlib.util.spec_from_file_location("roofline_lab2", LAB / "roofline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["roofline_lab2"] = mod
    spec.loader.exec_module(mod)
    return mod


rl = _load()


def test_theoretical_peak():
    # 2 GHz x 8 lanes x 2 flops/FMA x 2 ports = 64 GFLOP/s
    assert rl.theoretical_peak_gflops(2.0, 8, 2) == pytest.approx(64.0)
    # scalar, single port: 2 GHz x 1 x 2 x 1 = 4
    assert rl.theoretical_peak_gflops(2.0, 1, 1) == pytest.approx(4.0)


def test_attainable_memory_bound():
    # ai=0.125, bw=10 GB/s -> 1.25 GFLOP/s, far under a 100 GFLOP/s roof
    assert rl.attainable_gflops(0.125, 100.0, 10.0) == pytest.approx(1.25)


def test_attainable_compute_bound():
    # huge ai -> clipped at the compute roof
    assert rl.attainable_gflops(1000.0, 100.0, 10.0) == pytest.approx(100.0)


def test_attainable_at_ridge():
    r = rl.ridge_ai(100.0, 10.0)
    assert r == pytest.approx(10.0)
    # at the ridge, both regimes meet the roof
    assert rl.attainable_gflops(r, 100.0, 10.0) == pytest.approx(100.0)


def test_ai_dot():
    # 2n flops / 16n bytes: n cancels — dot's AI is 1/8 at ANY size
    assert rl.ai_dot(1_000) == pytest.approx(0.125)
    assert rl.ai_dot(30_000_000) == pytest.approx(0.125)


def test_ai_matmul_min_traffic():
    # 2n^3 flops / 32n^2 bytes = n/16
    assert rl.ai_matmul_min_traffic(1024) == pytest.approx(64.0)
    assert rl.ai_matmul_min_traffic(16) == pytest.approx(1.0)


def test_plot_smoke(tmp_path):
    out = tmp_path / "roofline.png"
    kernels = [("dot_dram", 0.125, 1.5),
               ("matmul_naive", 64.0, 0.9),
               ("matmul_blocked", 64.0, 11.0)]
    rl.plot_roofline(120.0, 10.0, 13.0, kernels, out)
    assert out.exists() and out.stat().st_size > 5_000, \
        "plot_roofline must save a real PNG to out_path"
