"""Correctness tests for Lab 4 (tokenizer pipeline), reference = the provided
serial path on the same binary — the omp variant must reproduce it EXACTLY
(all three totals are commutative integer sums, so any schedule and any
thread count must give bit-identical results).

Run from the repo root:  pytest module-02/labs/lab4_tokenizer_pipeline
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parent
BIN = LAB / "tokenize"

D = 2048  # same corpus shape as the default D=24576, ~12x fewer docs

GRID = [(1, "static"), (1, "dynamic,16"), (1, "guided"),
        (8, "static"), (8, "dynamic,16"), (8, "guided")]


def build():
    r = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"


def run(variant, threads, schedule, d=D, reps=1):
    build()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_SCHEDULE=schedule)
    r = subprocess.run([str(BIN), str(d), str(reps), variant],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, f"run failed (exit {r.returncode}):\n{r.stderr}"
    return r.stdout


def counters(out):
    m = re.search(r"tokens=(\d+) unk=(\d+) checksum=(\d+)", out)
    assert m, f"no 'tokens= unk= checksum=' line in output:\n{out[:2000]}"
    return tuple(int(g) for g in m.groups())


_serial_cache = {}


def serial_truth():
    """The provided serial path is the reference; run it once per session."""
    if D not in _serial_cache:
        _serial_cache[D] = counters(run("serial", 1, "static"))
    return _serial_cache[D]


@pytest.mark.parametrize("threads,schedule", GRID)
def test_omp_matches_serial(threads, schedule):
    got = counters(run("omp", threads, schedule))
    assert got == serial_truth(), (
        f"omp T={threads} OMP_SCHEDULE={schedule}: (tokens, unk, checksum) = "
        f"{got} != serial {serial_truth()} — partial results lost or raced: "
        "how are the three accumulators combined across threads? (README §2.2)")


def test_deterministic_across_runs():
    # dynamic hands docs out in a different order every run — the totals
    # must not care (commutative sums; nothing shared is racing).
    a = counters(run("omp", 8, "dynamic"))
    b = counters(run("omp", 8, "dynamic"))
    assert a == b, (
        f"two identical runs disagree: {a} vs {b} — a data race on the "
        "accumulators (README §2.1); the schedule only changes doc ORDER")


def test_unk_fraction_plausible():
    # 15% of corpus words carry a digit-corrupted tail; the resulting UNK
    # fraction pins that the OOV machinery (digit splits + failed lookups)
    # actually ran. Way off either bound = generator or tokenizer damage.
    tokens, unk, _ = serial_truth()
    assert 0.10 < unk / tokens < 0.20, (
        f"unk/tokens = {unk}/{tokens} = {unk / tokens:.3f}, expected in "
        "(0.10, 0.20) — did the vocab lookup or the corrupted-word path change?")


def test_valgrind_clean():
    # Per-thread scratch that never gets merged back tends to never get freed
    # either. Runs the plain-ISA build (valgrind can't decode AVX-512); only
    # definite leaks fail — libgomp parks its thread pool at exit and valgrind
    # reports that as still-reachable/possibly-lost noise.
    build()
    assert shutil.which("valgrind"), \
        "valgrind not installed — it's part of the Module 0 toolchain"
    env = dict(os.environ, OMP_NUM_THREADS="2", OMP_SCHEDULE="static")
    r = subprocess.run(
        ["valgrind", "--error-exitcode=99", "--leak-check=full",
         "--errors-for-leak-kinds=definite",
         str(LAB / "tokenize_vg"), "256", "1", "all"],
        capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, \
        f"valgrind found problems:\n{r.stderr[-3000:]}"


def test_output_format():
    # bench.py parses these fields through common.bench — keep the contract.
    out = run("all", 2, "dynamic,16", reps=2)
    m = re.search(r"docs=(\d+) bytes=(\d+) threads=(\d+) schedule=(\S+)", out)
    assert m, f"missing 'docs= bytes= threads= schedule=' header line:\n{out}"
    assert m.group(1) == str(D) and int(m.group(2)) > 0
    assert m.group(3) == "2", \
        f"header threads={m.group(3)} must echo OMP_NUM_THREADS=2"
    assert m.group(4) == "dynamic,16", (
        f"schedule={m.group(4)} must echo OMP_SCHEDULE=dynamic,16 — is the "
        "omp loop schedule(runtime), and is omp_get_schedule() reporting it?")
    got = re.findall(r"variant=(\w+) threads=(\d+) best=([-+0-9.eE]+) "
                     r"median=([-+0-9.eE]+) mbps=([-+0-9.eE]+)", out)
    assert [g[0] for g in got] == ["serial", "omp"], \
        f"expected one line per variant (serial, omp), got:\n{out}"
    for name, threads, best, median, mbps in got:
        assert float(best) > 0 and float(median) >= float(best), \
            f"{name}: implausible best/median"
        assert float(mbps) > 0, f"{name}: mbps must be positive"
    assert got[0][1] == "1", "serial line prints threads=1"
    assert got[1][1] == "2", "omp line threads= must echo OMP_NUM_THREADS"
    assert len(re.findall(r"tokens=\d+ unk=\d+ checksum=\d+", out)) == 2, \
        "each variant prints its tokens/unk/checksum line after its timing"
