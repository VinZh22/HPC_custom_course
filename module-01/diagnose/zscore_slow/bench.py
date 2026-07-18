#!/usr/bin/env python3
"""zscore_slow gate: is the throughput plausible for streaming compute?

PASS requires:
  - mbps >= 800 at the default 1 GB size       (the fixed code lands around
    1600-2000 here; the shipped code around 290 — calibrated 2026-07-18)
  - mbps <= 30000                              (above DRAM reality for three
    passes single-threaded — the timer or the work went missing)

The run is pinned to one thread (OMP_NUM_THREADS=1): the ticket is about
where one core's cycles go — throwing cores at it is not the fix.

Correctness is pytest's job (and it must STAY green through your fix).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent

MIN_MBPS = 800.0
MAX_MBPS = 30000.0


def die(msg):
    print(msg)
    print("FAIL")
    sys.exit(1)


def main():
    b = subprocess.run(["make", "-C", str(LAB)], capture_output=True, text=True)
    if b.returncode != 0:
        die(f"build failed:\n{b.stderr}")

    p = subprocess.run([str(LAB / "zscore")], capture_output=True, text=True,
                       timeout=1800,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
    if p.returncode != 0:
        die(f"zscore exited {p.returncode}:\n{p.stderr}")
    print(p.stdout, end="")

    kv = {k: float(v) for k, v in
          re.findall(r"(\w+)=([-+0-9.eE]+)", p.stdout)}
    if "mbps" not in kv:
        die("no mbps= line in output")
    if kv["mbps"] > MAX_MBPS:
        die(f"{kv['mbps']:.0f} MB/s for three passes on one core is beyond "
            "DRAM reality — the measurement is broken.")
    if kv["mbps"] < MIN_MBPS:
        die(f"{kv['mbps']:.1f} MB/s < {MIN_MBPS:.0f} — that is the ticket. "
            "Bring cachegrind evidence to findings.md before you fix it.")

    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
