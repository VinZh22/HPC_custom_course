# Module 2 — CPU Parallelism: Threads, SIMD, OpenMP

**Weeks 3–4 · ≈ 12–15 h total · [Course plan: Module 2](../COURSE_PLAN.md)**
**Deliverables:** OpenMP matmul passing tests + bench with strong-scaling plot ·
measured false-sharing bug + two fixes · OpenBLAS gap table at matched threads ·
parallel tokenizer with a scheduling win · fixed `diagnose/` exercise with
stack-sampling evidence

## Why this module exists

Module 1 ended with one core doing ~12 GFLOP/s while 127 siblings idled. This module is
your first parallel programming: races, synchronization, scaling laws — learned on CPUs,
where the tools are honest and a bug is a wrong number instead of a device hang. Every
concept transfers: Module 3 replays ownership and reductions with 100k GPU threads,
Module 4 turns "combine private copies" into all-reduce across nodes, and the scaling
vocabulary you calibrate here (Amdahl, efficiency, the four suspects) is how every
distributed-training discussion in Modules 5–8 is conducted.

## Format deviations in this module

[MODULE_FORMAT.md](../MODULE_FORMAT.md) requires deviations to be conscious and stated:

| Deviation | Reason |
|---|---|
| COURSE_PLAN's "paragraph applying Amdahl's law" deliverable is replaced by `amdahl.py` (Lab 1): you implement the model, fit the serial fraction to your own sweep, and the gate checks the fit | Format decision 2026-07-17: no free-text commentary deliverables — the Amdahl reasoning became executable instead of prose |
| Lab 3's gate is calibrated near what a clean tiled+OpenMP kernel really achieves (measured ~0.1× of OpenBLAS at 1 thread, ~0.25× at 16), not COURSE_PLAN's "aim for ≥50%" | The 50% was aspirational: closing it requires register blocking + packing (§2.6, Goto reading) — a rewarding rabbit hole, not a two-week module's gate. The gate tests honest measurement of the gap, the reading explains it |
| Lab 3's bench drives Lab 1's binary (cross-lab dependency) | Same call as module-01 Lab 4 re-driving Lab 1: "yours vs OpenBLAS" must be *your* kernel, freshly measured at matched thread counts |
| Diagnose evidence is gdb stack sampling + differential runs, not `perf` | No PMU in this VM — `perf` denies even software events (verified). Same substitution logic as module-01's cachegrind |

## Mental models

1. **A data race is not an error message — it's a silently wrong number.** Two threads
   touch the same location, at least one writes, nothing orders them: the language calls
   it undefined, the machine calls it Tuesday. The cheapest correct synchronization is
   *ownership* — partition the output so no two threads ever write the same bytes.
   That's how your parallel matmul stays bit-identical to serial.
2. **Between cores, the unit of truth is the cache line.** Coherence (§2.3) operates on
   64-byte lines, not your 8-byte variables. Two threads writing *adjacent* counters are,
   as far as the machine cares, writing the same place — the line ping-pongs between
   cores at ~100+ cycles a bounce. False sharing: all of the cost of sharing, none of
   the sharing.
3. **Amdahl is a ceiling you can compute before you start.** Speedup ≤ 1/(s + (1−s)/p).
   At p = 128, a 1% serial fraction caps you at 56×; 5% caps you at ~17× (and no p,
   however large, ever beats 1/s = 20×). Don't guess s —
   fit it to your own curve (Lab 1 does).
4. **When scaling breaks there are only four suspects:** not enough parallel work
   (granularity), someone serializing (synchronization), a shared pipe full (this
   socket's 72.6 GB/s is *everyone's* ceiling), or unequal shares (imbalance). Different
   suspects, different fixes — convict with evidence before fixing (§2.7).
5. **Threads multiply SIMD; they don't replace it.** This socket is 128 cores × 8 fp64
   lanes × 2 FMA ports. Scalar code forfeits ~8× on every core *simultaneously* — a
   forfeit no thread count can buy back.
6. **A reduction is private copies + combine.** The pattern that turns "128 threads race
   on one accumulator" into "128 partials, one merge". You write it today with OpenMP,
   again inside a GPU block in Module 3, again as all-reduce in Module 4. Same idea,
   three scales.
7. **BLAS is the standard of comparison, not the enemy.** After Lab 3 you'll know — with
   numbers — exactly what you're paying for when you *don't* write the kernel yourself,
   and what the last 8× costs when you do.

## Concepts

### 2.1 Threads, shared memory, and races

A process owns an address space; its threads share it — same heap, same globals, one
pointer works in all of them. That sharing is the whole point (no copies, no messages)
and the whole problem (nothing stops two threads from touching the same bytes).

OpenMP's model is **fork–join**: the program runs serial until a `#pragma omp parallel`
region forks a team of threads (`OMP_NUM_THREADS`), they execute the region, then join
back to one. `#pragma omp parallel for` splits a loop's iterations across the team.
Variables declared outside the region are shared by default; loop indices and locals
declared inside are private. When in doubt, `default(none)` forces you to say which is
which — cheap insurance.

A **data race**: two threads access the same location, at least one access is a write,
and no synchronization orders them. C calls this undefined behavior — not "you get one
of the two values" but "the compiler was allowed to assume this never happens". Races
are why parallel code can be wrong *quietly*: the histogram is off by 0.3%, the loss
curve looks fine, the model is subtly broken.

The tools, in ascending cost-awareness:
- `#pragma omp critical` — one thread at a time through the block. Correct, and a
  serialization point: put it in a hot loop and you've built a 128-thread queue
  (mental model 4, suspect 2).
- `#pragma omp atomic` — hardware-assisted single-operation exclusivity. Cheaper than
  critical, still a shared-line fight when contended (§2.3 explains why).
- `reduction(+:x)` — the right idiom for accumulation: each thread gets a private `x`,
  OpenMP combines them at the end. Contention: zero. Lab 4's counters and every
  gradient all-reduce you'll ever run are this.
- **Ownership** — restructure so no two threads write the same bytes. No runtime cost
  at all. Your parallel matmul: each C tile has exactly one owner.

One subtlety you'll meet twice: fp addition is not associative, and `reduction`
explicitly licenses reordering — so a reduction's bits can differ run to run and
thread-count to thread-count. When bit-reproducibility matters, you either fix the
combine order or use ownership. Lab 1's tests demand the parallel matmul be
*bit-identical* to serial — that's a designed consequence of ownership (each C element
accumulates in its original k-order, on one thread). Lab 4's checksum is designed
commutative (a sum of per-doc integers) so *any* schedule gives the same answer.
Neither is an accident; that's what "designing for determinism" means.

### 2.2 OpenMP mechanics: schedules, collapse, affinity

`#pragma omp parallel for` needs two decisions from you:

**Who gets which iterations — `schedule(...)`:**

| Schedule | How it deals iterations | Cost | Right when |
|---|---|---|---|
| `static` (default) | contiguous blocks, decided before the loop runs | ~0 | iterations cost the same |
| `static, c` | round-robin chunks of c | ~0 | costs vary *periodically* |
| `dynamic, c` | threads pull chunks of c from a shared queue | per-chunk sync | costs vary unpredictably |
| `guided` | dynamic with shrinking chunks (big first, small last) | less than dynamic | long loops, moderate skew |
| `runtime` | whatever `OMP_SCHEDULE` says | — | experiments (Lab 4 sweeps it) |

`schedule(static)` on uniform work is unbeatable (zero overhead, perfect locality).
On *skewed* work it's a trap: the thread that drew the expensive block finishes last
while everyone else waits at the loop-end barrier — load imbalance is Amdahl's law
wearing a costume (the wait is serial time). `dynamic` buys balance with a per-chunk
transaction; chunk size trades that overhead against granularity. Lab 4 measures this
trade on a corpus whose document lengths are sorted — worst case for static.

**How much parallel work exists — `collapse(n)`:** a parallel loop with 22 iterations
cannot feed 128 threads (suspect 1: granularity). `collapse(2)` fuses the next loop in:
at n=2048, bs=96, the tile loops have ~22 iterations each — collapsed, 484 chunks.
Rule: count chunks before you count threads; you want chunks ≫ threads (for static,
a small integer multiple; for dynamic, more).

**Where threads run — affinity:** `OMP_PROC_BIND=spread` pins threads apart (one per
core, maximizing cache and bandwidth per thread); `close` packs them. `OMP_PLACES=cores`
makes "apart" mean physical cores. On this VM slice (one NUMA node, no SMT) affinity
buys stability more than locality — the benches set `spread` so runs are comparable.
On real two-socket metal this section becomes first-touch NUMA placement and matters
enormously; the cluster report says you don't pay that tax here.

**What not to do:** nested `parallel` regions (with nesting enabled —
`OMP_MAX_ACTIVE_LEVELS>1` — a parallel region inside a parallel region forks *teams
per thread*: 128 × 128 threads, oversubscription, context-switch soup; with libgomp's
default the inner region silently runs on a team of 1, which is the same bug wearing
a "where did my parallelism go?" costume); `omp_set_num_threads()` calls sprinkled in
code (the environment is the contract);
and parallelizing inner loops when an outer loop exists (fork/join per outer iteration —
pure overhead).

### 2.3 Cache coherence and false sharing

Every core has private L1/L2; they all cache the same DRAM. The machine keeps this
coherent per 64-byte line with a MESI-style protocol: a line in a core's cache is
**M**odified, **E**xclusive, **S**hared, or **I**nvalid. Reading a line others read is
fine (everyone holds it Shared). *Writing* requires exclusive ownership — the writing
core must first invalidate every other copy, and the next core to touch the line must
fetch it back from the writer. One writer, occasional readers: cheap. Two cores
*alternating writes to the same line*: the line ping-pongs — invalidate, transfer,
invalidate, transfer — at a hundred-plus cycles per bounce, thousands of times per
millisecond.

Now the trap: coherence tracks *lines*, not variables. `counts[16][nthreads]` with each
thread updating its own column is race-free — and eight threads' hot counters sit in
each 64-byte line, ping-ponging on every increment. That is **false sharing**: the
threads share nothing logically and everything physically. Lab 2 measures the damage,
then proves the mechanism with a fix whose *only* change is layout (pad each thread's
slots to their own line) — the definition of a controlled experiment. The idiomatic fix
is stronger still: accumulate in stack-locals (private by construction — a thread's
stack lines are touched by that thread alone) and merge once.

The 64-byte rule of thumb: any per-thread mutable state should be ≥ 64 bytes apart from
any other thread's. `alignas(64)`/`aligned_alloc(64, …)` for arrays of per-thread slots,
or better, don't build per-thread slots in shared arrays at all.

On metal you'd convict false sharing with `perf c2c` (it samples cache-to-cache
transfers and names the guilty line). No PMU here — the differential experiment *is*
the conviction (§2.7): same code, one layout change, measure.

### 2.4 SIMD and the compiler: keeping the 8 lanes you paid for

Module 1 established the per-core arithmetic: AVX-512 = 8 fp64 lanes, 2 FMA ports,
measured 121 GFLOP/s vectorized vs ~10 scalar. This module adds: *who* vectorizes, and
what stops them.

At `-O3 -march=native`, gcc auto-vectorizes loops it can prove safe. Ask it what it did:
`-fopt-info-vec` (successes), `-fopt-info-vec-missed` (refusals, with reasons — the more
useful of the two). The classic blockers:

- **Possible aliasing.** If `C` might overlap `A`, vectorizing changes semantics, so gcc
  won't. `restrict` on pointer parameters is your no-aliasing promise.
- **Non-unit stride in the inner loop.** Gather is possible but rarely profitable —
  reorder loops so the inner one is stride-1 (you did this in Module 1 for cache lines;
  the same reorder is the vectorization unlock).
- **fp reductions.** `for (…) sum += x[i]` — vectorizing means reassociating, and gcc
  won't touch fp ordering without `-ffast-math`. Note the symmetry with §2.1: OpenMP's
  `reduction` clause is you *granting that license* at the loop level.
- **Data-dependent branches** in the body (masking exists, but don't count on it).

`#pragma omp simd` asserts "vectorize this, I promise it's safe" — useful when gcc is
being conservative; a lie if it isn't safe.

A taste of doing it by hand (intrinsics), so the option is real to you:

```c
#include <immintrin.h>
__m512d acc = _mm512_setzero_pd();
for (size_t k = 0; k < n; k += 8)   /* n multiple of 8; a, b 64-byte aligned
                                       (aligned_alloc) — else _mm512_loadu_pd */
    acc = _mm512_fmadd_pd(_mm512_load_pd(a + k),
                          _mm512_load_pd(b + k), acc);
double dot = _mm512_reduce_add_pd(acc);
```

One accumulator chain — latency-bound, exactly the module-01 §1.1 ILP trap; a real
kernel carries several `acc`s. This is the bottom rung of the ladder OpenBLAS climbed
all the way up (§2.6). You are not gated on intrinsics in this module; you are gated on
*not losing* auto-vectorization (Lab 1 measures your kernel against a
`-fno-tree-vectorize` build of itself).

### 2.5 Amdahl, Gustafson, and reading a scaling curve

Split a program into a serial fraction s and a perfectly parallel fraction (1−s):

```
T(p) = T(1) · (s + (1−s)/p)      ⇒      speedup(p) = 1 / (s + (1−s)/p)  ≤  1/s
```

That's **Amdahl's law** — a hyperbola that flattens at 1/s. It's brutal at modern core
counts: s = 2% → ceiling 50×, and you're at half the ceiling by p ≈ 50. "Serial" here
is anything that doesn't shrink with p: the un-parallelized setup loop, the critical
section (its *total* time is fixed), the barrier wait behind the slowest thread —
which is why load imbalance shows up in the fit as extra s.

**Fitting s beats asserting s.** Lab 1's `amdahl.py` fits s to your measured sweep by
least squares; the number it prints is your kernel's honest serial-ish overhead, and the
gap between the fit and the measurement at high p tells you when a *different* suspect
(bandwidth, granularity) took over from Amdahl.

**Gustafson's answer:** at fixed problem size (that's **strong scaling** — what Lab 1
measures), Amdahl always wins eventually. But real workloads grow: give each of p
workers a fixed-size share (**weak scaling**) and speedup(p) = s + (1−s)·p — near-linear
forever, if per-worker work stays constant. Both laws are true; they answer different
questions ("how much faster is *this* job?" vs "how much bigger a job can I run?").
Distributed training speaks both dialects: fixed global batch across more GPUs is
strong scaling; growing the batch with the cluster is weak scaling — and Module 5's
efficiency numbers will be read exactly like Lab 1's curve.

**Parallel efficiency** = speedup/p. Above 0.8, healthy; the thread count where it
crosses 0.5 is usually money wasted. When the curve breaks, run the four suspects
(mental model 4) in order of cheapness: count your chunks (granularity), look for locks
(§2.7 sampling), compute aggregate bytes/s against 72.6 GB/s (bandwidth), compare
per-thread times (imbalance).

### 2.6 Why you still shouldn't write your own BLAS

Your Module 1 blocked kernel: ~12 GFLOP/s on one core — about 10% of the core's 121
GFLOP/s peak. OpenBLAS dgemm: ~85–90% of that peak on a single core (107 GFLOP/s
measured here). At high thread counts its per-core efficiency slides too — at n=2048,
64 threads buy it only ~11× over one, because a 2048³ problem leaves each of 64 cores
too little work to hide everything behind — but it stays 3–10× ahead of your kernel
at every matched thread count (Lab 3 puts numbers on exactly this). The gap is not
compiler flags or heroics; it's four techniques stacked (Goto & van de Geijn, the
reading, is the blueprint):

- **Register blocking / the microkernel.** The innermost unit is a tiny (e.g. 8×6)
  C-tile held entirely *in zmm registers* across the whole k-loop — hundreds of FMAs
  per C-element load/store, enough independent chains to saturate both FMA ports
  (your kernel: C streams through L1, one chain, ports half-idle).
- **Packing.** Before the hot loop, copy each A/B tile into a contiguous, aligned
  buffer laid out in exactly the order the microkernel reads — every load stride-1
  and TLB-friendly, amortized over bs reuses.
- **Multi-level blocking.** Tiles nested for registers, L1, L2, and L3 *simultaneously*
  (your kernel blocked for one level).
- **Per-microarchitecture kernels.** The microkernel shapes and prefetch distances are
  hand-tuned per CPU family and dispatched at runtime.

One practical note for Lab 3: the course machine's OpenBLAS is the *pthread* build —
it brings its own thread pool, ignores `OMP_NUM_THREADS`, obeys
`OPENBLAS_NUM_THREADS`, and when neither is set defaults to its compiled cap (64
here, not 128 — measured). Matched-thread-count comparisons must set both env vars
explicitly; the bench does.

Lab 3 measures your kernel against this, at matched thread counts, and the honest
number lands near a tenth of OpenBLAS at 1 thread and a quarter at 16 (measured
0.11 and 0.23 here). The lab's lesson is calibration, not
humiliation: know what the standard is, know what closing the gap costs, and know that
"we'll just write a custom kernel" is a sentence that should scare you in a design
review. (The same economics, with tensor cores, is why Module 3 benches every kernel
you write against cuBLAS.)

### 2.7 Seeing threads on this VM: three tools that work

`perf` is locked out here (no PMU passthrough; even `perf stat -e task-clock` is
denied — verified on this machine). You still have everything you need:

**1. Differential measurement** — the course's default weapon. Change exactly one thing
(layout, schedule, thread count, one pragma); measure; the delta is the evidence. Lab 2
convicts false sharing with a layout swap; Lab 4 convicts static scheduling with an
`OMP_SCHEDULE` sweep. A differential experiment doesn't tell you *where* — it tells you
*what*; pair it with tool 2 for where.

**2. gdb stack sampling** (the "poor man's profiler") — where are the threads *right
now*? One catch on this machine: attaching to a running process (`gdb -p`) is blocked
by the container (ptrace is allowed only on gdb's own children — verified, and `sudo`
doesn't help). So run the program *under* gdb and interrupt it mid-flight by signalling
the inferior:

```bash
( sleep 3; pkill -INT -x your_program ) &          # fires while it runs
OMP_NUM_THREADS=16 gdb -batch -ex 'set pagination off' \
    -ex 'set debuginfod enabled off' -ex run \
    -ex 'thread apply all bt 4' -ex 'kill inferiors 1' \
    --args ./your_program args 2>/dev/null | grep -E '^(Thread|#[0-2] )'
```

gdb intercepts the SIGINT as a stop, prints every thread's stack, and exits. Repeat a
few times (vary the sleep) and read the samples like a histogram — 16 threads × 5
samples is 80 sightings; where were they? (libgomp has no debug symbols here, so some
internal frames show as `??` — the exported `GOMP_*` names and the split between
"in my function" and "in libgomp" are what you read.)
- in your kernel function: computing (good);
- in `GOMP_critical_start` / `GOMP_critical_end` / gomp mutex internals: queued on a
  lock — 100% CPU while spinning, 0% progress (suspect 2);
- in libgomp `??` frames *after their loop body stopped appearing* — typically the
  loop-end barrier: finished early, waiting for a straggler (suspect 4). The
  fingerprint that separates this from a lock fight: *some* threads are still deep in
  your function while the rest idle in libgomp;
- in `gomp_iter_dynamic_next`: paying scheduling overhead (chunk too small).

**2b. The wait-policy flip** — one env var that splits "working" from "waiting":
`OMP_WAIT_POLICY=passive` makes waiting OpenMP threads *sleep* (futex) instead of
spin-waiting. Re-run under bash's `time` (there is no `/usr/bin/time` here) and compare
`user` to `real`: healthy parallel code has user ≈ threads × real under both policies.
If flipping to passive collapses `user` (and `sys` balloons with futex traffic — wall
time may even *improve*, since spinners stop stealing cycles from whoever holds the
lock), most of that "100% CPU" was threads waiting, not working. Measured on this
machine with a contended-lock toy: default `real 10.4s / user 132s` → passive
`real 2.9s / user 2.3s / sys 42s`. Zero tools, one differential — and it composes with
tool 2 (the samples tell you *where* they wait).

That mapping — stack frame to suspect — is the single most job-transferable trick in
this module; it works on any Linux box, container or metal, no counters needed.

**3. valgrind --tool=callgrind --separate-threads=yes** — per-thread instruction
counts when you need exact attribution (`callgrind_annotate` per thread). Caveat:
valgrind serializes threads, so *timing* under it is fiction; instruction counts and
their per-thread imbalance are honest. cachegrind (module-01 §1.6) remains your
single-thread cache tool; note it doesn't simulate coherence, so false sharing is
invisible to it — tool 1 covers that hole.

`htop` per-core meters round it out: all cores pegged tells you threads are *running*;
it cannot tell you whether they're progressing (see tool 2, suspect 2 — spinning is
indistinguishable from working to a CPU meter).

## Vocabulary

You should be able to use these in a professional conversation after this module:

| Term | One-liner |
|---|---|
| process vs thread | address space vs execution stream sharing one |
| fork–join | OpenMP's model: serial → team → serial |
| shared / private | visible to the team vs per-thread copy |
| data race | unordered concurrent access, ≥1 write — undefined behavior |
| critical section | one-thread-at-a-time block; a serialization point |
| atomic | hardware single-op exclusivity; cheaper, still contends |
| reduction | private copies + combine; the accumulation idiom |
| ownership | partition writes so no synchronization is needed |
| cache coherence / MESI | per-line Modified/Exclusive/Shared/Invalid protocol |
| line ping-pong | alternating writers bouncing ownership of one line |
| false sharing | distinct variables, same 64 B line — ping-pong without sharing |
| schedule static/dynamic/guided | pre-dealt blocks / work queue / shrinking chunks |
| chunk | the unit of iteration dealing; granularity knob |
| collapse(n) | fuse n nested loops into one iteration space |
| granularity | chunks ≫ threads or threads starve |
| load imbalance | unequal shares; everyone waits for the slowest |
| barrier | the loop-end rendezvous where imbalance is paid |
| oversubscription | more runnable threads than cores; context-switch tax |
| affinity / pinning | OMP_PROC_BIND/OMP_PLACES; threads stay put |
| first-touch | NUMA pages land near the first writer (matters off-VM) |
| strong / weak scaling | fixed problem, more workers / grown problem, more workers |
| Amdahl's law | speedup ≤ 1/(s + (1−s)/p); ceiling 1/s |
| serial fraction | everything that doesn't shrink with p — fit it, don't guess it |
| parallel efficiency | speedup / p |
| auto-vectorization | compiler SIMD; check -fopt-info-vec, unblock with restrict |
| intrinsics | hand-placed SIMD (`_mm512_fmadd_pd`) |
| microkernel / packing / register blocking | what BLAS does that you don't (§2.6) |
| stack sampling | gdb-batch backtraces as a poor-man's profiler |

## Reading

**Required (before or alongside the labs):**

- Eijkhout, *Parallel Programming in MPI and OpenMP* (free online) — the OpenMP
  chapters: parallel regions & loop parallelism before Lab 1; the reductions chapter
  with it; the loop-schedules chapter before Lab 4. Short chapters; read with the
  pragmas in front of you.
- Drepper, *What Every Programmer Should Know About Memory* — §6.4.1 (concurrency and
  false sharing; you read §3 and §6.1–6.2 in module-01) — before Lab 2.
- Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication* — teed up at
  the end of module-01; read for real between Lab 1 and Lab 3. Skim the math, absorb
  Fig. 4–9 (the blocking hierarchy and packing).
- LLNL OpenMP tutorial (hpc-tutorials.llnl.gov/openmp/) — not cover-to-cover; keep it
  open as the pragma/clause reference while coding.

**Depth (optional):**

- Hager & Wellein, *Introduction to High Performance Computing for Scientists and
  Engineers* — ch. 6–7 (shared-memory parallelism and its performance) for a second,
  more formal pass over this module.
- Amdahl (1967) and Gustafson (1988) — the originals are 3 and 2 pages; worth reading
  once in your life.
- McKenney, *Is Parallel Programming Hard, And, If So, What Can You Do About It?* —
  ch. 3 ("Hardware and its Habits") deepens §2.3.
- Drepper §8 (memory and threads) — the full coherence story.

## How to work through this module

1. Labs in order **1 → 2 → 3 → 4** (3 re-drives 1's binary; 2 is self-contained but its
   §2.3 reading pays off in the diagnose). The diagnose exercise any time after Lab 1 —
   §2.7 is its toolkit.
2. Per lab: implement → `pytest <lab dir>` green → `python3 <lab dir>/bench.py` PASS →
   paste numbers into `results.md` → tick PROGRESSION.md.
3. Every bench in this module runs through `common/bench` — Module 1 Lab 4 must be done.
   Benches set `OMP_PROC_BIND=spread OMP_PLACES=cores` themselves; do the same in
   manual experiments or your numbers won't be comparable.
4. Questions to [`questions.md`](questions.md) as you work; Claude answers in place
   (TUTOR.md rules: trivia directly, core-logic via the hint ladder).
5. Shared-machine etiquette: the full-sweep benches take minutes at high thread counts —
   check `htop` before benching, and prefer best-of policy over averaging (module-00
   convention, unchanged).

## Labs

### Lab 1 — Your matmul, on 128 cores (`labs/lab1_omp_matmul/`) — 3–4 h — Tier 1

- **Goal:** parallelize your module-01 blocked matmul with OpenMP; measure the strong-
  scaling curve from 1 to 128 threads; fit Amdahl's s to it; measure the SIMD forfeit.
- **Spec:** implement `matmul_blocked_serial` (paste your module-01 kernel) and
  `matmul_omp` (same tiling + OpenMP; the skeleton poses the three design questions:
  which loops parallelize, who owns each C tile, what schedule) in `omp_matmul.c`;
  implement the four functions of `amdahl.py` (`amdahl_speedup`, `fit_serial_fraction`,
  `efficiency`, `plot_scaling`). Threads come from `OMP_NUM_THREADS`; output format in
  the file header. The parallel kernel must stay **bit-identical** to serial (§2.1
  ownership — the tests check).
- **Correctness:** `pytest module-02/labs/lab1_omp_matmul` — serial & omp vs NumPy on
  bit-identical inputs, awkward sizes and tile edges under parallelism, three-run
  determinism at 8 threads, valgrind (plain-ISA build), output format, amdahl.py
  known answers + synthetic-fit recovery.
- **Bench target** (`bench.py`, n=2048, calibrated here): omp@1 within [0.7, 1.15]× of
  serial; speedup ≥ 11× at 16 threads and ≥ 24× at 64 (the 64-gate is where a
  granularity-starved parallelization fails — count your chunks, §2.2); vectorized ≥
  2× the `-fno-tree-vectorize` build at 1 thread; fitted s ≤ 0.04; honesty rail
  1000 GFLOP/s. Writes `measurements.json` + `scaling.png`.
- **Done when:** tests green + bench PASS + results.md filled (plot + json committed).

### Lab 2 — The 8-byte write that costs a cache line (`labs/lab2_false_sharing/`) — 1.5–2 h — Tier 1

- **Goal:** build the false-sharing bug *on purpose*, measure its cost, then prove the
  mechanism with a fix whose only change is memory layout — and retire the pattern with
  the idiomatic fix.
- **Spec:** class-frequency counting over 2²⁸ synthetic labels (`hist.c`). Three TODOs,
  same signature, identical results: `hist_columns` (per-thread *columns* in a shared
  `bins × threads` table — race-free and wrong-by-layout), `hist_padded` (same scheme,
  each thread's slots on their own cache lines — you work out the stride), and
  `hist_private` (stack-local bins + one merge). Serial reference and harness provided.
- **Correctness:** `pytest module-02/labs/lab2_false_sharing` — exact counts vs a NumPy
  LCG replica for every variant at 1 and 8 threads, determinism, valgrind, format.
- **Bench target** (16 threads, calibrated here): padded ≥ 6× columns; private ≥
  0.85× padded; private ≥ 5× serial; honesty rail 150 Gelem/s. The bench
  also prints columns@1T — see for yourself that the bug is invisible single-threaded.
- **Done when:** tests green + bench PASS + results.md filled.

### Lab 3 — The standard of comparison (`labs/lab3_openblas/`) — ~2 h — Tier 2

- **Goal:** measure your Lab 1 kernel against OpenBLAS dgemm at matched thread counts;
  own the gap number and what buys it (§2.6).
- **Spec (Tier 2 — empty file + this contract):** write `dgemm_bench.c` from scratch:
  n×n fp64 LCG-filled matrices, `cblas_dgemm` (row-major, no-trans, α=1 β=0), module-
  standard timing harness (warm-up, reps, best/median, `keep()`), `MATMUL_DUMP=1` dump,
  `variant=openblas threads=… best=… median=… gflops=…` output; thread count via
  `OPENBLAS_NUM_THREADS` (pthread build — `OMP_NUM_THREADS` does *not* reach it),
  reported via `openblas_get_num_threads()`. Full contract in the file header.
  Prereqs: Lab 1 done (its binary is the "yours" side); `libopenblas-dev` is installed
  on the course machine.
- **Correctness:** `pytest module-02/labs/lab3_openblas` — dump vs NumPy, threads=
  responds to the env, FLOP pin, valgrind.
- **Bench target** (n=2048, T ∈ {1, 16, 64}, calibrated here): openblas@1 within
  40–160 GFLOP/s (sanity window); yours/openblas ≥ 0.10 at 16 threads (reference
  ratio ≈ 0.23 — the README §2.6 story, stated deviation from the plan's 50%);
  openblas@64 ≥ 6× openblas@1; honesty rail. Writes `blas_gap.json`.
- **Done when:** tests green + bench PASS + results.md filled.

### Lab 4 — What DataLoader workers do all day (`labs/lab4_tokenizer_pipeline/`) — 2.5–3 h — Tier 1

- **Goal:** parallelize a real input-pipeline job — tokenize a corpus (split, lowercase,
  hash-vocab lookup, count) — and turn scheduling policy into a measured decision. The
  corpus arrives sorted by document length (it was bucketed for a batching experiment):
  `schedule(static)`'s worst case.
- **Spec:** `tokenize.c` provides the deterministic corpus/vocab generator, the hash
  table, per-doc tokenizer, and serial driver. One TODO: `tokenize_corpus_omp` —
  parallel over documents with `schedule(runtime)` (the bench sweeps `OMP_SCHEDULE`),
  three accumulators combined the right way (§2.1/§2.2 — the skeleton poses the
  question). Output format in the header; totals must equal serial *exactly* under
  every schedule and thread count (the checksum is designed commutative).
- **Correctness:** `pytest module-02/labs/lab4_tokenizer_pipeline` — parallel totals ==
  serial under {static, dynamic, guided} × {1, 8} threads, determinism, OOV-rate
  plausibility, valgrind, format.
- **Bench target** (calibrated here): dynamic@16 ≥ 2× static@16 on the sorted
  corpus (the headline gate) and ≥ 10× serial; static@16 still ≥ 2.5× serial;
  dynamic@64 ≥ 30× serial; honesty rail. Writes
  `measurements.json`.
- **Done when:** tests green + bench PASS + results.md filled.

### Diagnose — `diagnose/pairsim_stuck/` — 1.5–2 h

- **Start with** [`symptom.md`](diagnose/pairsim_stuck/symptom.md): a correct all-pairs
  similarity audit that shows 100% CPU on all 16 cores and barely beats one. Reproduce;
  convict with the §2.7 toolkit (stack samples + differential runs); findings.md
  **before** any fix (TUTOR.md rule 4) — the ticket suggests one fix won't close it;
  fix, keep `pytest` green, `bench.py` PASS ends it.

## Self-check — MCQs

Answer all ten, then check the key at the bottom. (TUTOR.md: the key is not discussed
before you've answered.)

**Q1.** 16 threads each increment their *own* slot of `uint64_t counts[16]`. This is:
a) a data race — undefined behavior b) race-free and fast c) race-free but likely
false sharing: the 16 slots span two cache lines that ping-pong between all cores
d) a compiler error without `atomic`

**Q2.** Your OpenMP matmul gives bit-identical results to serial; your OpenMP
`reduction(+:sum)` dot product doesn't. Why is the second acceptable?
a) it isn't — it's a race b) reduction reorders fp addition (non-associative), which
the clause explicitly licenses; ownership in the matmul preserves the original order
c) the dot product overflows d) gcc bug

**Q3.** s = 2% serial fraction, p = 64 threads. Amdahl says speedup ≈
a) 62× b) 50× c) 28× d) 6×

**Q4.** Documents sorted by length, `schedule(static)`, 16 threads: the last thread
gets the longest documents. The measured symptom is:
a) a data race b) 15 threads idle at the loop-end barrier while one finishes — the
wait is serial time, so it fits Amdahl's curve like extra s c) false sharing
d) TLB thrashing

**Q5.** Your tile loops have 22 and 22 iterations; you have 128 threads. Without
`collapse(2)`, the best possible speedup of the outer parallel loop is about:
a) 128× b) 64× c) 22× d) 11×

**Q6.** Two threads' hot counters must not share a cache line. The minimal reliable
separation is:
a) 8 bytes b) 16 bytes c) 64 bytes d) 4096 bytes

**Q7.** Aggregate STREAM bandwidth here is ~72.6 GB/s. Which kernel keeps scaling to
high thread counts?
a) the blocked matmul (high AI — compute-bound per core) b) saxpy over a DRAM-sized
array c) memcpy d) any kernel, with enough threads

**Q8.** The single biggest reason OpenBLAS dgemm beats your tiled+OpenMP kernel ~8×
per core is:
a) it uses -Ofast b) a register-blocked microkernel (C tile in zmm registers through
the whole k-loop, both FMA ports saturated) fed by packed, stride-1 tile buffers
c) it skips the FLOPs with Strassen d) inline assembly is inherently faster

**Q9.** `htop` shows all 16 cores at 100%, yet the job is barely faster than serial.
gdb stack samples show 14 threads in `GOMP_critical_start`/`gomp_mutex_lock`. The
correct reading is:
a) the machine is broken b) 100% CPU means progress; look elsewhere c) the threads
are queued on a lock — burning cycles waiting, not working; CPU meters can't tell
spinning from progress d) need more threads

**Q10.** `OMP_PROC_BIND=spread OMP_PLACES=cores` does what, and why do the benches set
it?
a) enables hyperthreading b) pins each thread to its own physical core, spread apart —
stable, comparable measurements (and on NUMA metal, locality) c) raises priority
d) disables the OS scheduler

## Done when

- [ ] Lab 1 — tests green + bench PASS + results.md (scaling.png + measurements.json committed)
- [ ] Lab 2 — tests green + bench PASS + results.md
- [ ] Lab 3 — tests green + bench PASS + results.md (blas_gap.json committed)
- [ ] Lab 4 — tests green + bench PASS + results.md (measurements.json committed)
- [ ] Diagnose — findings.md (stack-sample evidence) + tests green + bench PASS
- [ ] Self-check answered; PROGRESSION.md updated

Then compare against the `solutions` branch (allowed once each lab's gates are green),
and start [Module 3](../COURSE_PLAN.md#module-3--gpu-architecture--cuda-programming-weeks-58).

---

## MCQ answer key

<details>
<summary>Open after answering all ten.</summary>

1. **c** — no race (distinct locations), but 8-byte slots share 64-byte lines:
   coherence ping-pong. Lab 2 is this question, measured.
2. **b** — reduction = private partials combined in unspecified order; fp addition
   isn't associative, so bits may differ. Ownership keeps serial accumulation order.
3. **c** — 1/(0.02 + 0.98/64) = 1/0.0353 ≈ 28. The ceiling (1/s) is 50; p=64 gets
   just over half of it.
4. **b** — imbalance is paid at the barrier; the straggler's excess is effectively
   serial time (mental model 4, suspect 4).
5. **c** — 22 chunks cannot occupy more than 22 threads; 106 starve. collapse(2)
   makes 484 chunks.
6. **c** — coherence tracks 64-byte lines; separate lines, no ping-pong. (4096 works
   too but wastes a page per counter — c is the *minimal reliable* answer.)
7. **a** — compute-bound kernels scale with cores; bandwidth-bound kernels stop when
   aggregate demand hits the socket ceiling, no matter the thread count.
8. **b** — §2.6: microkernel + packing + multi-level blocking + per-uarch tuning.
   Flags and assembly aesthetics are noise next to register-level reuse.
9. **c** — spinning on a lock is 100% CPU and 0% progress; stack samples distinguish
   them, CPU meters can't (§2.7).
10. **b** — pinning spread across physical cores: reproducible placement, full
    per-thread cache/bandwidth; on multi-socket metal it also keeps threads near
    their memory.

</details>
