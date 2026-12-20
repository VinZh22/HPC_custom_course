# Course Progression

Single source of truth for where the learner is. Claude reads this at the start of every
session instead of asking for context, and updates it whenever a lab or module changes state.

**Legend:** `⬜ not started` · `🔶 in progress` · `✅ done` (tests green + bench PASS) ·
`✅🅰 done with override: solve`

## Current Status

- **Current module:** 1 — labs 1–4 all ✅ (verified 2026-08-04); diagnose + MCQs remain
- **Current lab:** 1 / Diagnose (`diagnose/zscore_slow`) — in progress, gate still FAILing
- **Next action:** finish zscore_slow — bench reports 250.5 MB/s against the 800 target,
  and findings.md has a hypothesis but no cachegrind evidence, root cause, fix, or
  before/after numbers. Per TUTOR.md rule 4, complete Evidence + Root cause *before*
  changing the code. Then answer the ten self-check MCQs and Module 1 closes.
- **Last updated:** 2026-08-04 (labs 1–4 gates re-verified green and committed;
  `common/bench` v1 is now load-bearing for Module 2+)

## Modules

| # | Module | Status |
|---|---|---|
| 0 | Setup, C Refresher & Know Your Cluster | ✅ |
| 1 | Hardware Architecture & the Performance Mental Model | 🔶 |
| 2 | CPU Parallelism: Threads, SIMD, OpenMP | ⬜ |
| 3 | GPU Architecture & CUDA Programming | ⬜ |
| 4 | Communication: MPI, Collectives & NCCL | ⬜ |
| 5 | Distributed Training: FSDP2, `torch.compile`, 5D Parallelism & FP8 | ⬜ |
| 5B | *(Optional Track)* Compiler-Driven Distributed ML: JAX, XLA & Pallas | ⬜ |
| 6 | Optimized Inference & Serving | ⬜ |
| 7 | Distributed RL & Post-Training Runtime Systems | ⬜ |
| 8 | Clusters, Systems & Production Concerns | ⬜ |
| 9 | Capstone | ⬜ |

<!-- When a module is scaffolded, add a "## Module XX" section here with one checkbox per
lab (from its README.md) and a one-line Notes field. No narrative — details live in the
module's lab-notebook.md and report.md files. Labs are checked ✅ only with evidence. -->

## Module 03 — GPU Architecture & CUDA Programming

- [ ] Lab 1 — vector add & HBM3e floor (`labs/lab1_vecadd`): tests green + bench PASS
  + results.md
- [ ] Lab 2 — SGEMM ladder vs cuBLAS + H200 roofline (`labs/lab2_matmul`): tests green
  + bench PASS + results.md (`roofline_m3.png` + `measurements.json` committed)
- [ ] Lab 3 — warp-shuffled Softmax & LayerNorm (`labs/lab3_softmax_layernorm`): tests
  green + bench PASS + results.md
- [ ] Lab 4 — fused Bias + GELU + LayerNorm CUDA, Tier 2 (`labs/lab4_fused_cuda`):
  tests green + bench PASS + results.md
- [ ] Lab 5 — fused Bias + GELU + LayerNorm Triton (`labs/lab5_fused_triton`): tests
  green + bench PASS + results.md
- [ ] Lab 6 — Nsight Systems + PyTorch profiler (`labs/lab6_nsys_profile`): tests green
  + bench PASS + results.md (`profile_summary.json` committed)
- [ ] Diagnose — `transpose_slow`: findings.md (two root causes, evidence per §3.8
  toolkit) + tests stay green + bench PASS
- [ ] Self-check MCQs answered (Appendix of `module-03/module-03.pdf`)

Notes: scaffolded 2026-12-20 under the Typst coursebook format (`module-03.typ` →
`module-03.pdf` + 9 vector SVG figures in `figures/`). Calibrated to NVIDIA H200 SXM
(`sm_90`, 132 SMs, 4.8 TB/s HBM3e, 67 TFLOP/s FP32, 989 TFLOP/s BF16 dense); `ncu`
blocked by container `ERR_NVGPUCTRPERM`, substituted with `nsys` + `ptxas -v` +
`cudaEvent` + `compute-sanitizer`.

## Module 02 — CPU Parallelism: Threads, SIMD, OpenMP

- [ ] Lab 1 — OpenMP matmul + Amdahl (`labs/lab1_omp_matmul`): tests green + bench PASS
  + results.md (scaling.png + measurements.json committed). Depends on Module 1 Lab 1
  (the kernel) and Lab 4 (common/bench).
- [ ] Lab 2 — false sharing on purpose (`labs/lab2_false_sharing`): tests green + bench
  PASS + results.md
- [ ] Lab 3 — vs OpenBLAS, Tier 2 (`labs/lab3_openblas`): tests green + bench PASS +
  results.md (blas_gap.json committed). Depends on Lab 1's binary.
- [ ] Lab 4 — tokenizer pipeline scheduling (`labs/lab4_tokenizer_pipeline`): tests
  green + bench PASS + results.md (measurements.json committed)
- [ ] Diagnose — pairsim_stuck: findings.md (two root causes, evidence per §2.7
  toolkit) + tests stay green + bench PASS
- [ ] Self-check MCQs answered (key at the bottom of module-02/README.md)

Notes: scaffolded 2026-07-19, calibrated + committed 2026-07-25 (results-only format).
Bench gates calibrated on the course machine from quiet reference-solution runs;
reference solutions + filled results live on the `solutions` branch. Labs assume
Module 1 is done first (order matters: M1L1 kernel and M1L4 harness are prerequisites).

## Module 01 — Hardware Architecture & the Performance Mental Model

- [x] Lab 1 — matmul ladder ✅ tests 12/12 + bench PASS (2026-08-04); 13.7× reordered and
  16.7× blocked vs naive @1024, 1.90× blocked vs reordered @2048 at bs=375 — all targets
  cleared; `measurements.json` committed (labs 2 and 4 both read it)
- [x] Lab 2 — roofline ✅ tests 7/7 + bench PASS (2026-08-04); peak 119.6 / scalar 10.1 /
  BW 12.87 GB/s, ridge AI 9.29, dot_dram measured 0.62× its roofline prediction;
  `roofline.png` committed
- [x] Lab 3 — transformer FLOPs ✅ tests 6/6 + bench PASS (2026-08-04); analytic vs
  profiler ratio_fwd 1.0003 and ratio_fwd_bwd 1.0001, 6·N·D within 0.94× of exact
- [x] Lab 4 — common/bench v1 ✅ tests 10/10 + bench PASS (2026-08-04); all six harness
  gates green, `roofline_v1.png` committed. Known latent bug not covered by the tests:
  `plot_roofline` unconditionally draws `scalar_gflops` despite its `None` default, so
  callers that omit it will crash — worth fixing before Module 2 leans on it.
- [ ] Diagnose — zscore_slow: 🔶 in progress. Tests 3/3 green but **bench FAILs**
  (250.5 MB/s vs the 800 target — defect not yet fixed). findings.md has a Hypothesis
  only; Evidence (cachegrind), Root cause, Fix and the before/after `mbps=` table are
  still stubs.
- [ ] Self-check MCQs answered (key at the bottom of module-01/README.md)

Notes: scaffolded 2026-07-18 under the results-only format (MODULE_FORMAT.md decision
2026-07-17). Bench targets calibrated on the course machine 2026-07-18; reference
solutions with their measured numbers live on the `solutions` branch. Labs 1–4 committed
2026-08-04 after re-running every gate on the course machine (Xeon Platinum 8558, 128
logical cores); all lab code learner-written. results.md `PASS` lines and evidence
checkboxes were backfilled by Claude from those verified runs. Module stays 🔶 — the
diagnose exercise and the MCQs are the only things left.

## Module 00 — Setup, C Refresher & Know Your Cluster

- [x] Lab 0 — environment gate ✅ (all REQUIRED ok 2026-07-16; single direct-access GPU
  server, scheduler MISS recorded as valid in cluster report)
- [x] Lab 1 — ✅ tests green incl. valgrind (4/4, re-verified 2026-07-17), `size_t`
  indices fixed after review; notebook-prediction requirement dropped with the
  lab-notebook deliverable (format decision 2026-07-17)
- [x] Lab 2 — ✅ code all learner-written, review-clean (warm-up, keep() in timed
  region, correct median, no leak); tests 4/4 + bench PASS, stable 4.0× over 5 runs
  (2026-07-17; bench gate switched to best-vs-best scoring for shared-machine noise);
  report.md gap analysis completed by Claude (learner-authorized, format change)
- [x] Diagnose — ✅ all three defects found and fixed by learner, tests 2/2 incl.
  valgrind clean (2026-07-17); findings.md Defect 1 evidence + after-fix summary
  backfilled by Claude (learner-authorized — the applied fix matched the diagnosis)
- [x] Lab 3 — ✅ check_report PASS (2026-07-17); STREAM valid (array ≈4× L3, Triad
  72.6 GB/s, VM caveat recorded), §2 dense GPU peaks with datasheet URL, topology
  interpretation expanded by Claude

Notes: scaffolded 2026-07-12; closed ✅ 2026-07-17. All code learner-written, all gates
verified green same day. Interpretation/commentary sections completed by Claude per the
2026-07-17 format decision (see MODULE_FORMAT.md): future modules use results-only
deliverables + MCQ self-checks + questions.md; lab-notebook.md dropped as a deliverable.
Reference solutions on the `solutions` branch — comparison now unlocked.
