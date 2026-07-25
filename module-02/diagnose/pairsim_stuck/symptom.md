# Symptom — pairsim_stuck

The ticket, as the data team filed it:

> `pairsim` (build: `make`, run: `OMP_NUM_THREADS=16 ./pairsim`) audits
> embedding-set similarity before dedup: all-pairs cosine similarity over
> 8192 embeddings, bucketed into a 32-bin histogram. It is **correct** — the
> histogram matches the notebook bin for bin — but the parallelization is
> upside down: one core does the default size in ~1.4 s, and 16 cores
> take ~19 s. **Longer. With 16 cores.** And CPU shows 100% on all 16
> cores the whole time — it's clearly working hard, so where does the work go?
>
> Someone already went in and deleted the obvious suspect. Their report:
> "we got about half of the speedup we hoped for, then it flattened — and
> more threads made it WORSE at 64." They reverted everything (correctness
> first; the numbers people are waiting on this histogram) and filed this
> ticket. You get the original code.

## Your job

1. Reproduce: `make`, then `OMP_NUM_THREADS=1 ./pairsim` vs
   `OMP_NUM_THREADS=16 ./pairsim` — the `mpairs=` lines are the whole
   ticket. Iterate on a smaller size (`./pairsim 4096 1`) so you're not
   waiting on the default one.
2. Get **evidence**, not vibes — and note `perf` does not work on this VM
   (module README §2.7). The §2.7 toolkit does:
   - **Differential runs** — the program is its own profiler: sweep
     `OMP_NUM_THREADS` over 1, 2, 4, 8, 16 and tabulate `mpairs=`. The
     shape of that curve is evidence.
   - **gdb stack sampling** — 100% CPU says the threads are busy; the
     backtraces say what they are busy *doing*. Attaching to a running pid
     is blocked on this VM (container policy — same story as `perf`), so
     launch pairsim UNDER gdb with lots of reps and interrupt it a few
     times, e.g.:

     ```
     ( sleep 5; for i in 1 2 3; do kill -INT $(pgrep -n pairsim); sleep 3; done ) &
     OMP_NUM_THREADS=16 gdb -batch -ex 'set pagination off' -ex run \
         -ex 'thread apply all bt 4' -ex continue \
         -ex 'thread apply all bt 4' -ex continue \
         -ex 'thread apply all bt 4' -ex kill \
         --args ./pairsim 8192 20
     ```

     (Each SIGINT stops the program inside gdb; gdb prints one round of
     backtraces and continues.) Where are the threads REALLY?
3. Write hypothesis + pasted evidence into [findings.md](findings.md)
   **before** touching the code (TUTOR.md rule 4). There are **two distinct
   root causes** in this ticket — the reverted engineer's "then it
   flattened" is your hint that the first fix is not the whole story. Find
   and document both, evidence each.
4. Fix them. Done when:
   - `pytest module-02/diagnose/pairsim_stuck` stays green (it passes on the
     shipped code too — the bug is performance, not correctness), and
   - `python3 module-02/diagnose/pairsim_stuck/bench.py` prints PASS.

Claude will not name either defect (TUTOR.md) — bring hypotheses and
evidence, and it will confirm, refute, or nudge.
