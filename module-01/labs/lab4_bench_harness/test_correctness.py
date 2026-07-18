"""Correctness tests for Lab 4 (common/bench v1) — the API contract.

Every behavior later modules will lean on is pinned here.

Run from the repo root:  pytest module-01/labs/lab4_bench_harness
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from common import bench as cb  # noqa: E402


# ------------------------------ run & parse -------------------------------


def test_parse_keyvals():
    out = cb.parse_keyvals("n=1024 reps=3 bs=64\nvariant=naive best=1.5e-3 "
                           "gflops=2.0\nnote=hello")
    assert out["n"] == 1024.0
    assert out["best"] == pytest.approx(1.5e-3)
    assert out["gflops"] == 2.0
    assert "note" not in out, "non-numeric values must be ignored"
    assert "variant" not in out


def test_run_binary_ok():
    out = cb.run_binary([sys.executable, "-c", "print('a=1.5 b=2')"])
    assert out == {"a": 1.5, "b": 2.0}


def test_run_binary_failure_raises():
    with pytest.raises(RuntimeError) as exc:
        cb.run_binary([sys.executable, "-c",
                       "import sys; sys.stderr.write('boom'); sys.exit(3)"])
    assert "boom" in str(exc.value), \
        "the RuntimeError must carry stderr — silent failures are banned"


def test_run_binary_env_extra():
    out = cb.run_binary([sys.executable, "-c",
                         "import os; print(f'v={os.environ[\"COURSE_X\"]}')"],
                        env_extra={"COURSE_X": "7"})
    assert out == {"v": 7.0}


def test_best_of():
    seq = iter([{"best": 3.0}, {"best": 1.0}, {"best": 2.0}])
    assert cb.best_of(lambda: next(seq), 3)["best"] == 1.0
    seq2 = iter([{"gflops": 3.0}, {"gflops": 9.0}])
    assert cb.best_of(lambda: next(seq2), 2, key="gflops",
                      minimize=False)["gflops"] == 9.0


# ------------------------------ the numbers -------------------------------


def test_perf_math():
    assert cb.gflops(2e9, 2.0) == pytest.approx(1.0)
    assert cb.gbps(3.2e9, 2.0) == pytest.approx(1.6)
    assert cb.arithmetic_intensity(64.0, 512.0) == pytest.approx(0.125)


def test_roofline_math():
    assert cb.attainable_gflops(0.125, 100.0, 10.0) == pytest.approx(1.25)
    assert cb.attainable_gflops(1000.0, 100.0, 10.0) == pytest.approx(100.0)
    assert cb.ridge_ai(100.0, 10.0) == pytest.approx(10.0)


def test_plot_roofline(tmp_path):
    out = tmp_path / "r.png"
    cb.plot_roofline(120.0, 13.0,
                     [("dot", 0.125, 1.5), ("mm", 64.0, 11.0)],
                     out, scalar_gflops=10.0)
    assert out.exists() and out.stat().st_size > 5_000


# ------------------------------ gates --------------------------------------


def test_check(capsys):
    assert cb.check("thing works", True) is True
    assert cb.check("thing broken", False, "why it broke") is False
    got = capsys.readouterr().out
    assert "[ ok ] thing works" in got
    assert "[FAIL] thing broken" in got and "why it broke" in got


def test_finish(capsys):
    assert cb.finish([True, True]) == 0
    assert cb.finish([True, False]) == 1
    got = capsys.readouterr().out.splitlines()
    assert got == ["PASS", "FAIL"]
