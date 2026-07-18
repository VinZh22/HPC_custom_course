# Symptom — zscore_slow

The ticket, as the data-eng team filed it:

> `zscore` (build: `make`, run: `./zscore`) standardizes a 1 GB feature table.
> It is correct — the numbers match pandas to the last digit — but it reports
> `mbps=~290`, single-threaded, on a machine whose *single core* streams
> several **GB**/s (your own module-00 numbers say so). pandas does the same
> table in under a second.
>
> - `iostat` shows zero disk traffic during the run (the table is generated
>   in memory), so it's not I/O.
> - CPU is pinned at 100% the whole time — so it's not idling either.
> - It got "tuned" in Q3 (there's a comment) and nobody re-measured.
>
> 100% CPU and 100% correct, yet 5-7x too slow. Find out where the cycles go.

## Your job

1. Reproduce: `make && ./zscore` — note the `mbps=` line (that number is the
   whole ticket).
2. Get **cache evidence**, not vibes: the README (§1.6) shows how to run
   `valgrind --tool=cachegrind` and read miss rates per line with
   `cg_annotate`. Full size under cachegrind is slow — a reduced run like
   `./zscore 8192 512` shows the same pathology in ~a minute.
3. Write hypothesis + the convicting cachegrind lines into
   [findings.md](findings.md) **before** touching the code (TUTOR.md rule 4).
4. Fix it. Done when:
   - `pytest module-01/diagnose/zscore_slow` stays green (correctness must
     survive your fix — it passes on the defective code too, the bug is not
     in the numbers), and
   - `python3 module-01/diagnose/zscore_slow/bench.py` prints PASS.

Claude will not name the defect (that would delete the exercise). Bring a
hypothesis and cachegrind output, and it will confirm, refute, or nudge.
