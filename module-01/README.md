# Module 1 — Hardware Architecture & the Performance Mental Model

**Weeks 1–2 · ≈ 10–13 h total · [Course plan: Module 1](../COURSE_PLAN.md)**
**Deliverables:** matmul ladder passing tests + bench · roofline plot with your kernels on it ·
transformer FLOP count verified against the profiler · `common/bench` v1 · fixed `diagnose/`
exercise with cachegrind evidence

## Why this module exists

Module 0 gave you a toolchain, honest timing, and your machine's five numbers. This module
builds the mental model that turns those numbers into predictions: why code is slow, and the
one diagram — the roofline — on which every optimization in this course will be judged.
Module 2 then takes today's tiled matmul and parallelizes it across cores; nothing in Modules
2–8 escapes the memory hierarchy you map here.

## Format deviations in this module

[MODULE_FORMAT.md](../MODULE_FORMAT.md) requires deviations to be conscious and stated:

| Deviation | Reason |
|---|---|
| Labs 1–3 have self-contained bench scripts | `common/bench` is built in Lab 4 *of this module*; the chicken-and-egg resolves there — Lab 4's gate re-drives Lab 1's binary and Lab 2's roofline math through your harness |
| Labs 2–4 gates check consistency/agreement, not speed | They are measurement-and-model labs: the "target" is that your model predicts the measurement (dot within its roofline window, FLOP count within profiler tolerance, harness reproducing Lab 1's numbers within 1%) |
| Lab 4's code lives in `common/bench/`, not in its lab dir | That *is* the deliverable — a shared package; the lab dir keeps its tests, gate, and results.md |
| A `diagnose/` exercise appears (format says Module 2+) | Same call as Module 0: the memory-hierarchy story only lands when you convict a realistic program with cache evidence; cachegrind is §1.6 content |

## Mental models

1. **Memory moves in lines of 64 bytes.** Touch one `double` and the machine fetches eight.
   Use all eight (stride-1) and memory is fast; use one and throw seven away (large stride)
   and your effective bandwidth is 1/8th — before latency even enters.
2. **Data has a home, and distance is time.** Registers → L1 → L2 → L3 → DRAM spans roughly
   1 → 4 → 14 → ~50 → ~300 cycles. The same FLOP costs nothing or everything depending on
   where its operands live. *Locality* — reusing what's close (temporal) and using neighbors
   of what you fetched (spatial) — is the entire game.
3. **Every kernel has a budget: FLOPs per byte.** Arithmetic intensity (AI) is a property of
   the *algorithm*; peak FLOP/s and bandwidth are properties of the *machine*. The roofline
   `min(peak, AI × BW)` combines them into a ceiling you can compute before writing code.
4. **The roofline is a ceiling, not a promise.** Measuring far below it doesn't refute the
   model — it tells you which resource you're wasting (moving more bytes than compulsory, or
   leaving SIMD/ILP on the table). The gap *is* the diagnosis.
5. **One core cannot drink the whole pipe.** A core sustains only as many outstanding cache
   misses as it has miss buffers (~10–20); bandwidth = concurrency × 64 B ÷ latency. That's
   why your 1-thread STREAM is ~13 GB/s on a socket that does 72 GB/s with 96 threads.
6. **In deep learning, count only the matmuls.** A transformer step is 2·m·n·k per matmul,
   backward ≈ 2× forward, ≈ 6·N·D for a training run. Softmax, LayerNorm, GELU are
   rounding errors in FLOPs — but *not* in bytes (that asymmetry is Module 3's fusion story
   and FlashAttention's reason to exist).

## Concepts

### 1.1 A CPU core, in five ideas

You need just enough microarchitecture to reason about throughput:

- **Pipelining.** An instruction is executed in stages (fetch, decode, execute, …); the core
  works on many instructions at different stages simultaneously. Consequence: an instruction
  has a *latency* (cycles until its result exists) and a *throughput* (how many can start per
  cycle) — and they differ. An fp64 FMA on this machine: latency ~4 cycles, throughput 2/cycle.
- **Superscalar + out-of-order.** The core has multiple execution ports (this Xeon: 2 fp FMA
  ports) and reorders independent instructions to keep them fed.
- **Instruction-level parallelism (ILP).** The reordering only helps if independent work
  *exists*. One accumulator chain `acc = acc*m + a` serializes on latency: 2 flops every 4
  cycles. Independent chains fill the pipes: that's why `peakflops.c` (Lab 2) carries 128
  accumulators, and why your Module 0 dot product can't reach peak with one `res +=`.
- **SIMD.** One AVX-512 instruction operates on 8 doubles. Peak fp64 = clock × 8 (lanes)
  × 2 (FMA = mul+add) × 2 (ports) — the §0.7 formula. Scalar code forfeits 8× before
  anything else goes wrong.
- **Branch prediction.** The pipeline guesses where branches go and unwinds when wrong
  (~15–20 cycles). Hot numerical loops with predictable trip counts are essentially free of
  this; data-dependent branching inside inner loops is not. (That's the whole story until
  GPUs make divergence a first-class problem in Module 3.)

### 1.2 The memory hierarchy — the single most important topic

Your machine (from `lscpu` — per-core L1/L2, shared L3):

| Level | Size (here) | Latency (typical) | What it means |
|---|---|---|---|
| registers | ~2 KB | 0 cy | where FLOPs happen |
| L1d | 48 KB /core | ~4 cy | your innermost tile lives here |
| L2 | 2 MB /core | ~14 cy | your blocked working set |
| L3 | 260 MB shared | ~50–80 cy | last stop before DRAM, shared by all cores |
| DRAM | 503 GB | ~100 ns (~300 cy) | STREAM measures this |

- **Cache lines.** Transfers are 64-byte lines, always. Stride-1 access amortizes a miss
  over 8 doubles; stride ≥ 64 B pays one miss *per element*. The `A[i*n + k]` walk is
  stride-1 in `k` and stride-`8n` bytes in `i` — same data, opposite cost.
- **Spatial & temporal locality.** Spatial: use the rest of the line you just paid for.
  Temporal: touch data again before it's evicted. Caches are built on the bet that programs
  have both; optimization means making the bet true.
- **Miss-level parallelism (mental model 5).** Latency ~100 ns and line 64 B mean one
  in-flight miss = 0.64 GB/s. A core with ~15–20 miss buffers tops out around 10–15 GB/s
  regardless of what the DIMMs could deliver. Filling the socket takes many cores — Module 2.
- **The TLB, in one paragraph.** Address translation is cached too (~2000 entries for 4 KB
  pages on this core's L2 STLB). A 4 KB-strided walk touches a new page *every access* — on a big array that's
  a TLB miss (a page-table walk: extra memory accesses!) on top of the cache miss. Large
  strides don't just waste lines; they defeat translation. You will meet this in `diagnose/`.
- **NUMA (preview).** Two-socket machines have near and far DRAM (~1.5–2× latency). Your VM
  presents one node, so it waits until Module 2's affinity discussion; the cluster report
  already records the layout.

### 1.3 The matmul cache story (Lab 1's theory)

`C = A·B`, all `n × n` row-major. The triple loop does 2n³ FLOPs on 3n² data — arithmetic
says massive reuse is *available*. Whether the memory system *sees* it depends on the loop
order, because the innermost loop sets the stride of every array it touches:

```
for i:  for j:  for k:  C[i*n+j] += A[i*n+k] * B[k*n+j];
                 ^^^ inner loop k:  A stride-1 · B stride-n (!) · C stays put
```

`B[k*n+j]` with `k` innermost jumps `8n` bytes per iteration: one cache line fetched, one
double used, and at n=1024 a new 4 KB page every step. Alternative orders change which
arrays stream: work out what each of the six permutations does to `A`, `B`, `C` before you
code (that reasoning *is* TODO 2 — the bench checks your conclusion). Two effects compound:
stride-1 inner loops amortize whole lines, *and* gcc's auto-vectorizer only turns
contiguous inner loops into SIMD (`-fopt-info-vec` shows its decisions — the reorder is
also a vectorization unlock).

**Why blocking, when reordering already streams nicely?** Streaming has no *reuse* in the
near caches: in a streaming order, by the time a row panel of B is needed again (the next
`i` iteration) it has long left L1/L2 — every element of B gets re-fetched n times over the
run. On this machine that re-supply comes from the shared L3 (at n=1024 *and* n=2048 all
three matrices fit its 260 MB — DRAM isn't even the bottleneck; L3 latency and bandwidth
are). Restructure into `bs × bs` tiles and one tile of B (`8·bs²` bytes) is reused `bs`
times while sitting in a *near* cache. Size the working set (~3 tiles) against L2:
`3·8·bs²` ≤ 2 MB → bs ≤ ~280. Measured here, the curve climbs from bs=16 (≈7 GFLOP/s)
through bs=96 (≈11.5) and flattens over ~64–128 — measure, don't guess (that's what
`DEFAULT_BS` is for). L1-sized tiles (bs ≤ ~40) look attractive on paper but leave
throughput on the table unless you add register-level blocking — out of scope today
(Goto & van de Geijn, in the reading, is that story). The reference gains a steady ~1.4×
over plain reordering at both sizes; bench.py checks the win at n=2048 across
bs ∈ {64, 96, 128}.

Reality check for later: your best blocked kernel today lands around 10% of the core's
peak. OpenBLAS gets ~90% with register-tiling, packing, and prefetch — Module 2 Lab 3
benches against it, and Kirk & Hwu ch. 5–6 replays this exact ladder on a GPU in Module 3.

### 1.4 Arithmetic intensity & the roofline

For a kernel: `AI = FLOPs / bytes moved to-from memory` (units: FLOP/byte). For a machine:
a compute roof (GFLOP/s) and a memory roof (GB/s). Attainable performance:

```
GFLOP/s(AI) = min( peak_GFLOP/s , AI × BW_GB/s )

  GFLOP/s ↑ (log)                    ridge point: AI* = peak / BW
   peak ────────────────●━━━━━━━━━━━━━━  ← compute-bound territory
                    ╱   AI*
                 ╱   ← memory-bound: every extra byte costs you FLOPs
              ╱
           AI (log) →
```

- **Left of the ridge** (AI < peak/BW): memory-bound — more FLOP/s requires moving fewer
  bytes (fusion, blocking) or more bandwidth (more cores, HBM…). **Right**: compute-bound —
  requires more FLOPs/s (SIMD, more cores, tensor cores).
- Worked examples (fp64): dot product = 2n FLOPs / 16n bytes = **0.125** at any n. Matmul
  at *minimum compulsory traffic* (A and B read once, C read and written — 4·n² doubles
  total) = 2n³ / 32n² = **n/16** — at
  n=1024 that's 64, far right of any CPU ridge. SAXPY 0.083, stencil ~0.2–0.5, transformer
  decode step ~1 (Module 6). Low-AI kernels are *permanently* memory-bound: no cleverness
  changes their algorithm's byte budget.
- **Effective AI.** The roofline uses bytes *actually moved*. Naive matmul's strided B
  multiplies real traffic ~8× (whole line per double), collapsing effective AI toward ~0.25
  — the same kernel teleports from "compute-bound on paper" to "memory-bound in practice".
  When Lab 2 shows naive far under the roof at AI 64, that's the plot telling you the
  traffic wasn't compulsory.
- **Which peak? Which bandwidth?** The roofs must match the execution scenario: single-core
  kernels get single-core roofs (1-thread STREAM ~13 GB/s here, not the socket's 72), scalar
  code gets the scalar roof (~10 GFLOP/s here, not 121). Lab 2 draws both compute roofs
  so the "SIMD forfeit" is visible. Also: *measured* peak (121 GFLOP/s) exceeds the base-
  clock paper formula (2.1 GHz → 67) because the core turboes to ~3.8 GHz under this load —
  another reason this course measures instead of believing datasheets.

### 1.5 FLOPs accounting for deep learning

The convention every paper and profiler shares: a `[m×k] @ [k×n]` matmul is **2·m·n·k**
FLOPs, and *only matmuls are counted* — softmax/LayerNorm/GELU/residuals are O(elements)
elementwise work, negligible in FLOPs (though decidedly not in bytes: at AI < 1 they're
memory-bound, which is why Module 3 fuses them and why FlashAttention exists).

Per transformer layer, forward, batch·seq = B·S tokens, model width d, heads H, MLP width d_ff:

| Piece | FLOPs | Note |
|---|---|---|
| Q, K, V projections | 3 · 2·B·S·d² | |
| Q·Kᵀ | 2·B·S²·d | full S×S — the causal mask discards half *after* paying |
| attn·V | 2·B·S²·d | the other S² matmul |
| output projection | 2·B·S·d² | |
| MLP up + down | 2 · 2·B·S·d·d_ff | the biggest single term when d_ff = 4d |
| lm_head (once) | 2·B·S·d·V | not per-layer |

**Backward ≈ 2× forward**: each forward `Y = X·W` needs `dX = dY·Wᵀ` *and* `dW = Xᵀ·dY`.
So training step ≈ 3× forward. Summing the d² terms over L layers gives the famous estimate
**FLOPs ≈ 6·N·D** (N = matmul parameters, D = tokens): exact for the weight matmuls,
ignoring the S² attention terms — good to ~10–20% when S ≪ 6·d, drifting as context grows.

**MFU** (Model FLOPs Utilization) = achieved model FLOP/s ÷ hardware peak FLOP/s, using
*analytic* model FLOPs (6·N·D-style), not whatever the kernels actually executed
(recomputation doesn't get credit). It's the honest scaling metric — `nvidia-smi` "100%
GPU-util" only means "some kernel was resident", and good large-scale training lands around
MFU 0.3–0.5. You now have everything MFU needs: FLOPs/token by hand (Lab 3) and peak from
the cluster report.

### 1.6 Seeing misses: cachegrind

`perf` reads real hardware counters but is often blind inside VMs (no PMU passthrough —
your case). **cachegrind** simulates the cache instead: exact, repeatable, VM-proof, ~30×
slower — shrink the input, the *ratios* survive.

```bash
valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=cg.out ./prog args...
cg_annotate cg.out             # per-function, then per-line miss counts
```

(`--cache-sim=yes` is required: since valgrind 3.22 cachegrind only counts
instructions by default — without it you get no miss data at all.)

Read: `D1mr/D1mw` (L1 data read/write misses), `DLmr/DLmw` (last-level = "went to DRAM").
A healthy streaming loop misses on ~1 access in 8 (one per line of doubles); a hot line
missing on nearly every access has a memory-access pathology worth explaining. Simulated
caches differ from your real ones (no prefetcher, idealized replacement) — trust it for
*which line is pathological*, not for exact percentages. Per-line miss counts are exactly
the kind of evidence a diagnose `findings.md` asks for.

## Vocabulary

You should be able to use these in a professional conversation after this module:

| Term | One-liner |
|---|---|
| pipelining | overlapping instruction stages; latency ≠ throughput |
| superscalar | multiple execution ports issuing per cycle |
| ILP | independent instructions available to fill those ports |
| FMA | fused multiply-add: 2 FLOPs, one instruction, one rounding |
| AVX-512 / SIMD lane | one instruction, 8 fp64 elements |
| branch misprediction | pipeline flush, ~15–20 cycles |
| cache line | 64-byte unit of every memory transfer |
| spatial / temporal locality | use the whole line / reuse before eviction |
| working set | bytes a loop touches repeatedly; compare it to a cache size |
| cache blocking / tiling | restructuring loops so the working set fits a level |
| compulsory traffic | bytes an algorithm must move even with a perfect cache |
| TLB | cache of page translations; large strides thrash it |
| memory-level parallelism | in-flight misses; per-core bandwidth = MLP × 64 B / latency |
| arithmetic intensity | FLOPs per byte moved — the roofline's x axis |
| roofline / ridge point | min(peak, AI·BW) / the AI where the regimes meet |
| memory-bound / compute-bound | left / right of the ridge |
| STREAM Triad | sustained bandwidth; 1-thread vs socket are different numbers |
| 2·m·n·k | FLOPs of one matmul — the atom of DL accounting |
| 6·N·D | training FLOPs estimate; backward = 2× forward inside it |
| MFU | achieved model FLOP/s ÷ peak — the honest utilization metric |
| cachegrind | simulated cache profiler; per-line miss evidence, VM-proof |

## Reading

**Required (before or alongside the labs):**

- Drepper, *What Every Programmer Should Know About Memory* — **§3 (CPU caches)** before
  Lab 1; **§6.1–6.2** (bypassing/optimizing cache use) before the diagnose exercise.
  Skip the DRAM-electronics depth of §2 on first pass.
- Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model*
  (CACM 2009) — short; read before Lab 2.
- EleutherAI, *Transformer Math 101* — before Lab 3 (the 6ND arithmetic, done carefully).

**Depth (optional):**

- Hennessy & Patterson, *Computer Architecture* (6th ed.) — Ch. 2 + Appendix B (memory
  hierarchy): skim for the diagrams and latency tables, don't read cover-to-cover.
- Drepper §1–2, 4–5 — how DRAM actually works; NUMA internals (pays off in Module 2).
- PaLM paper, Appendix B — MFU defined precisely by the people who coined it.
- Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication* — what the last
  10× over your blocked kernel costs (read after Lab 1, before Module 2 Lab 3).

## How to work through this module

1. Labs in order: **1 → 2 → 3 → 4** (2 reads 1's `measurements.json`; 4 re-drives 1 and 2).
   The diagnose exercise anytime after Lab 1 — it uses §1.6.
2. Per lab: implement → `pytest <lab dir>` green → `python3 <lab dir>/bench.py` PASS →
   paste numbers into its `results.md` → tick PROGRESSION.md.
3. Questions go to [`questions.md`](questions.md) as you work; Claude answers in place
   (TUTOR.md rules: trivia directly, core-logic via the hint ladder).
4. `-march=native` caveat from Module 0 stands: rebuild per machine, flags are part of
   every recorded result.

## Labs

### Lab 1 — The matmul ladder (`labs/lab1_matmul/`) — 3–4 h — Tier 1

- **Goal:** feel the memory hierarchy move a number you care about: same FLOPs, same
  result, a 13–23× throughput spread (the exact figure moves with machine contention) —
  from loop order and tiling alone.
- **Spec** — implement four TODOs in `matmul.c` (harness, fill, main provided; all
  matrices n×n row-major fp64, C zeroed by the harness before each call):

  | TODO | Contract |
  |---|---|
  | `matmul_naive` | exactly `for i / for j / for k`, `C[i*n+j] += A[i*n+k]·B[k*n+j]` |
  | `matmul_reordered` | same three loops, permuted — you pick the order (§1.3) |
  | `matmul_blocked` | bs×bs tiling, reordered order inside tiles; any n, any bs ≥ 1 |
  | `matmul_flops(n)` | the FLOP count the GFLOP/s lines divide by |

- **Correctness:** `pytest module-01/labs/lab1_matmul` — vs NumPy on bit-identical inputs
  at n=64/100, blocked at bs ∈ {1, 32, 64, 256} (tile-edge handling), valgrind gate,
  output-format contract.
- **Bench target** (`bench.py`, calibrated on this machine): at n=1024 —
  reordered ≥ 4× naive, blocked ≥ 6× naive and ≥ 6 GFLOP/s; at n=2048 — blocked at the
  best of bs ∈ {64, 96, 128} (the gate tests your *tiling*, not your tuning) ≥ 1.2×
  reordered and ≥ 8 GFLOP/s; everything ≤ 60 GFLOP/s (honesty rail).
  Writes `measurements.json` for Lab 2.
- **Done when:** tests green + bench PASS + `results.md` filled.

### Lab 2 — Your roofline (`labs/lab2_roofline/`) — 2–3 h — Tier 1

- **Goal:** compute your machine's single-core roofline from measurements you run, then
  place the module-00 dot product and the Lab 1 ladder on it. The gate checks the model
  *predicts*: dot's measured GFLOP/s must land in a window around `AI × BW`.
- **Spec** — six TODOs in `roofline.py` (measurement plumbing provided):
  `theoretical_peak_gflops` (the §0.7 formula) · `attainable_gflops` (the roofline) ·
  `ridge_ai` · `ai_dot` · `ai_matmul_min_traffic` · `plot_roofline` (log-log, two compute
  roofs, ridge marked, kernels as labeled points → `roofline.png`).
  Provided tools: `peakflops.c` (read it — §1.1 in 40 lines) built vectorized *and*
  scalar, 1-thread STREAM reusing module-00's `stream.c`, and the module-00 `dotprod_O3`
  run DRAM-resident (n = 3·10⁷ — why not 2·10⁵? see MCQ 4).
- **Correctness:** `pytest module-01/labs/lab2_roofline` — known-answer tests on all five
  math TODOs + plot smoke test.
- **Gate** (`bench.py`): peak in [60, 200] GFLOP/s and ≥ 2× scalar; 1-thread BW in
  [4, 60] GB/s; `ridge_ai` consistent; **dot measured/predicted ∈ [0.4, 2.5]**; matmul
  points at AI 64 under 1.05× the roof; `roofline.png` exists. Consistency, not speed
  (stated deviation).
- **Done when:** tests green + bench PASS + `results.md` filled (plot committed).

### Lab 3 — Count a transformer (`labs/lab3_transformer_flops/`) — 2–3 h — Tier 1

- **Goal:** FLOP-account a real model by hand and have the PyTorch profiler agree to 2% —
  after this, "how many FLOPs is a training step" is mental arithmetic, and MFU is yours.
- **Spec** — eleven TODO functions in `count_flops.py` (§1.5 has every formula; `gpt.py`
  is the provided reference model — explicit-matmul attention so the profiler sees
  everything): per-component forward counts → block → lm_head → `flops_forward` →
  `flops_forward_backward` → `flops_6nd` → `mfu`.
- **Correctness:** `pytest module-01/labs/lab3_transformer_flops` — hand-checkable tiny
  config (every expected value computable on paper), composition identities, and a
  profiler cross-check on a small model.
- **Gate** (`bench.py`, provided): profiles the default config forward and fwd+bwd on CPU;
  forward ratio ∈ [0.98, 1.02], fwd+bwd ∈ [0.93, 1.07], 6ND within [0.80, 1.20]× of exact.
  Agreement, not speed (stated deviation).
- **Done when:** tests green + bench PASS + `results.md` filled.

### Lab 4 — `common/bench` v1 (`labs/lab4_bench_harness/`) — ~2 h — Tier 2

- **Goal:** the course-wide harness, refactored out of code you have now written twice
  (module-00 lab 2 + this module's labs 1–2). Every later module benches through it.
- **Spec:** implement `common/bench/__init__.py` — signatures and per-function contracts
  are in the file: `parse_keyvals`, `run_binary`, `best_of`, `gflops`, `gbps`,
  `arithmetic_intensity`, `attainable_gflops`, `ridge_ai`, `plot_roofline`, `check`,
  `finish`. No starter bodies (Tier 2): the tests pin every behavior.
- **Correctness:** `pytest module-01/labs/lab4_bench_harness` — the API contract.
- **Gate** (`bench.py`, provided): re-drives the Lab 1 binary and Lab 2's roofline math
  through *your* harness and checks it reproduces Lab 1's numbers (gflops agreement ≤ 1%,
  plot regenerated from `measurements.json`; the roofs are reused reference values, not
  re-measured — gates stay fast). Uses your own `check`/`finish` for its output.
- **Done when:** tests green + bench PASS + `results.md` filled. From Module 2 on,
  `common/bench` is load-bearing; treat its tests as a public API you've committed to.

### Diagnose — `diagnose/zscore_slow/` — 1–1.5 h

- **Start with** [`symptom.md`](diagnose/zscore_slow/symptom.md): correct program, 100%
  CPU, ~5–7× below what one core should stream. Reproduce, convict with cachegrind (§1.6),
  fill `findings.md` **before** fixing (TUTOR.md rule 4), fix, keep tests green, bench PASS.

## Self-check — MCQs

Answer all ten, then check the key at the bottom of this file. (TUTOR.md: the key is not
discussed before you've answered.)

**Q1.** `double a[N]` and you read `a[0]`. What arrives in L1?
a) the 4 KB page b) `a[0]` only c) `a[0]`–`a[7]` (one 64-byte line) d) depends on `-O` level

**Q2.** In naive `ijk` matmul, the inner `k` loop reads `B[k*n+j]`. The performance
problem is:
a) one cache line fetched per element used, plus a new page each step at large n b) too many
FLOPs c) the compiler cannot inline the loop d) false sharing between A and B

**Q3.** Your blocked kernel uses bs=96 tiles, so its working set is ~3·8·96² ≈ 220 KB.
Which cache level is that sized for, and what does it buy?
a) L1 — 220 KB fits in the 48 KB L1d b) L3 — tiling exists to avoid DRAM c) registers —
gcc keeps whole tiles in zmm d) L2 — each tile element gets reused ~96 times from a near
cache instead of being re-fetched from the shared L3 every time

**Q4.** Lab 2 runs the dot product at n = 3·10⁷ instead of module-00's 2·10⁵ because:
a) bigger n gives more FLOPs and thus more GFLOP/s b) the timer is too coarse for 2·10⁵
c) at 2·10⁵ the vectors (3.2 MB) live in cache, so the measurement wouldn't be a *DRAM*
roofline point d) NumPy needs large arrays

**Q5.** Dot product AI is 0.125 FLOP/byte; this machine's single-core ridge is ~9. Which
statement is right?
a) with AVX-512 the dot product could reach peak b) it's memory-bound at any vector length
that misses cache, and only more *bandwidth* (not more FLOP/s) raises its ceiling c) it's
compute-bound for small n d) fusing it with another kernel raises its GFLOP/s ceiling

**Q6.** Naive matmul has minimum-traffic AI 64 (compute-bound on paper) yet measures well
under 1 GFLOP/s here, below even the scalar roof. The roofline-consistent explanation:
a) the model doesn't apply to matmul b) its *actual* traffic is far above compulsory (strided
B: ~8× line waste, no reuse), so its effective AI is tiny and it's memory-bound in practice
c) the FLOP count is wrong d) the compiler removed work

**Q7.** One thread of STREAM gets ~13 GB/s; 96 threads get ~72 GB/s. Why can't one core do it?
a) the OS throttles single threads b) one core lacks the vector width c) the other cores'
caches are unavailable d) a core sustains only ~10–20 outstanding misses; bandwidth ≈
MLP × 64 B ÷ latency caps it far below the socket's DIMMs

**Q8.** `peakflops` measures 121 GFLOP/s but clock × 8 × 2 × 2 with the 2.1 GHz base gives 67.
a) the core turboes to ~3.8 GHz under this load — the paper formula used the wrong clock
b) the tool double-counts FMA c) AVX-512 does 16 doubles per instruction d) L1 bandwidth
adds FLOPs

**Q9.** Backward pass ≈ 2× forward FLOPs because:
a) gradients are fp32 b) the optimizer step is included c) activations are recomputed
d) each forward matmul Y=XW needs two backward matmuls (dX = dY·Wᵀ, dW = Xᵀ·dY)

**Q10.** A training job shows `nvidia-smi` GPU-util 100% but MFU 0.08. What does that mean?
a) impossible — 100% util implies high MFU b) kernels are resident all the time but deliver
a small fraction of peak model FLOP/s (small batches, memory-bound ops, launch overhead…) —
util measures occupancy-in-time, MFU measures useful work c) MFU is miscomputed, it must
count recomputation d) the datasheet peak is sparse-only

## Done when

- [ ] Lab 1 — tests green + bench PASS + results.md
- [ ] Lab 2 — tests green + bench PASS + results.md (`roofline.png` committed)
- [ ] Lab 3 — tests green + bench PASS + results.md
- [ ] Lab 4 — tests green + bench PASS + results.md (`common/bench` v1 live)
- [ ] Diagnose — findings.md (cachegrind evidence) + tests green + bench PASS
- [ ] Self-check answered; PROGRESSION.md updated

Then compare against the `solutions` branch (allowed once each lab's gates are green), and
start [Module 2](../COURSE_PLAN.md#module-2--cpu-parallelism-threads-simd-openmp-weeks-34).

---

## MCQ answer key

<details>
<summary>Open after answering all ten.</summary>

1. **c** — transfers happen in 64-byte lines; 8 fp64 values. (Prefetchers may pull more,
   but the guarantee is the line.)
2. **a** — stride-n access: 1/8th of each line used, and at large n a TLB page per step.
3. **d** — ~220 KB targets the 2 MB L2 (48 KB L1 can't hold it); while resident, each
   B-tile element serves ~bs multiply-adds instead of a fresh far-cache fetch.
4. **c** — a roofline point is defined by where the bytes come from; cache-resident dot is
   a different (higher) roof.
5. **b** — AI 0.125 ≪ ridge 9: memory-bound territory; the ceiling is AI × BW.
6. **b** — the roofline is a ceiling given *actual* bytes; excess traffic collapses
   effective AI. The gap is the diagnosis (mental model 4).
7. **d** — per-core miss concurrency × 64 B ÷ ~100 ns ≈ 10–15 GB/s; the socket needs many
   cores' worth of in-flight misses.
8. **a** — turbo. Measure the clock during the run, or trust measured peak over paper.
9. **d** — two matmuls of the same shape-cost as the forward one; hence training ≈ 3× fwd.
10. **b** — GPU-util is "a kernel was running", not "the FLOPs were useful"; low MFU with
    full util is the classic small-work signature.

</details>
