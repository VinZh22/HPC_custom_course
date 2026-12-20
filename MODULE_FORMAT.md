# Module Format — How Every Module of This Course Is Built

This document is the template for generating course modules. Every module follows this
structure (or deviates from it consciously, with a stated reason). The goal of the format:
train *applied* performance engineering — the loop of **implement → measure → verify** —
not academic knowledge recall.

> **Format decision (2026-07-17, learner):** no prediction or free-text commentary
> deliverables. The written output per lab is measured results + their context only.
> Understanding checks, where needed, are MCQs with a self-checkable answer key. Each
> module carries a `questions.md` where the learner writes questions and Claude answers
> them in place. Module 0 predates this decision and was closed under the old format.
>
> **Format decision (2026-12-20, learner):** module knowledge files (Module 2 onward) are
> authored as graduate-coursebook-level **Typst** chapters (`module-XX/module-XX.typ`,
> compiled to `module-XX/module-XX.pdf`) with bespoke vector SVG figures
> (`module-XX/figures/`), rather than terse Markdown summaries with ASCII diagrams. Prose
> must read naturally with flowing educational narrative rather than compressed bullet
> points. Use `module-02/module-02.typ` and `module-02/figures/generate_figures.py` as the
> reference style.

## Core principles

1. **Every lab is a contract.** A lab = spec + correctness tests + an executable performance
   target. It is done when tests are green AND the benchmark prints PASS. No lab is
   "read and understood" — it is measured.
2. **Measure and record.** Each lab ends with the measured numbers recorded next to their
   context (hardware, compiler + flags, exact command). A number without context is noise;
   a number with context is the unit of knowledge in this course. No prediction or
   commentary writing is required.
3. **De-scaffold over time.** First contact with a concept gets a skeleton; second contact
   gets a blank file and a spec. By mid-course, labs are "match the reference within
   tolerance, hit the perf bar" with no starter code.
4. **Diagnosis is a first-class exercise type.** Each module (Module 2 onward) includes at
   least one deliberately slow or subtly broken program to diagnose under a profiler.
   This is the most job-like exercise that exists.
5. **Work compounds.** Later modules import earlier work: the Module 1 benchmark harness is
   used everywhere; Module 3 kernels plug into the Module 5 training loop; the Module 5
   model is served in Module 6. Nothing is throwaway — never generate a standalone
   one-off harness where `common/bench` or an earlier module's artifact fits.
6. **Results, MCQs, and a question channel — not learner essays.** The learner's written
   deliverable per lab remains a lean `results.md` (numbers + context, fillable from
   program output). When a concept needs an understanding check, ship an MCQ block with a
   separate final-page Answer Key in `module-XX.typ`. Each module keeps a `questions.md`
   where the learner writes questions while working and Claude answers them in place
   (TUTOR.md rules still govern what can be answered for unfinished labs). Meanwhile, the
   *authored* module chapter (`module-XX.typ` → `module-XX.pdf`) is a rich, self-contained
   graduate coursebook chapter with natural prose and publication-grade figures (format
   decision 2026-12-20).

## Directory template

```
module-XX/
  module-XX.typ              # primary coursebook chapter (Typst source) — see anatomy below
  module-XX.pdf              # compiled A4 PDF (`typst compile module-XX.typ`)
  figures/
    generate_figures.py      # pure-stdlib Python generator for all chapter SVGs
    figNN_<slug>.svg         # publication-grade vector figures embedded by module-XX.typ
  labs/
    labN_<slug>/
      <code>.{c,cu,py}       # tier-1: skeleton with TODOs / tier-2: empty + spec
      test_correctness.py    # validates against a reference implementation
      bench.py               # runs the benchmark; perf target encoded, prints PASS/FAIL
      results.md             # measured numbers + context (hardware, flags, command) — no commentary
  diagnose/
    <slug>/                  # "why is this slow/wrong?" exercise: code + symptom description
  questions.md               # learner-written questions; Claude answers them in place

common/                      # shared across modules, built by the learner
  bench/                     # timing, roofline, plotting utilities (built in Module 1)
```

## Coursebook chapter anatomy (`module-XX.typ` → `module-XX.pdf`)

Author every new module chapter directly in **Typst** (never as a terse `README.md`
replacement) using `module-02/module-02.typ` as the canonical template and visual system.

### Tone, depth, and pedagogical flow

- **Graduate coursebook voice:** Write at the level of *Computer Architecture: A
  Quantitative Approach*, *CS:APP*, *Hager & Wellein*, or *Programming Massively Parallel
  Processors*. Explain *why* hardware behaves the way it does, derive quantitative models
  step by step, and ground every calculation in the learner's measured cluster numbers
  (`module-00/cluster-report.md`).
- **Flowing prose, not bullet-soup:** Core explanatory sections (`X.1`–`X.k`) and Mental
  Models must read smoothly as complete, natural, educational paragraphs with clear
  transitions between ideas. Avoid telegraphic sentence fragments or chaining bullet points
  together as a substitute for explanation. Reserve tables and bulleted lists for genuinely
  tabular or reference material (protocol state tables, scheduling comparisons, glossary,
  curated reading lists, and structured lab specification cards).
- **No spoilers:** Never reveal `diagnose/` root causes or `solutions`-branch code inside
  the chapter.

### Typesetting, figures, and verification

- **Zero external Typst packages:** Keep `module-XX.typ` self-contained (Typst ≥ 0.12;
  `typst` CLI installed at `~/.local/bin/typst`, bundled fonts: `Libertinus Serif`,
  `DejaVu Sans`, `DejaVu Sans Mono`). Use the cohesive editorial palette and semantic
  components from `module-02/module-02.typ` (`mental-model`, `law-box`, `pitfall`,
  `note-box`, `lab-card`), booktabs tables, numbered chapter equations `(X.1)`, and
  clean running headers/footers.
- **Bespoke vector figures (`figures/`):** Illustrate every major architectural mechanism,
  memory layout, protocol, and mathematical scaling curve with custom SVG figures generated
  reproducibly by a pure-stdlib Python script (`figures/generate_figures.py`) matching the
  chapter palette. Audit generated SVGs for valid XML and zero text overlap or clipping.
- **Compile and visually QA before shipping:** Compile with `typst compile module-XX.typ`
  (must succeed with **zero errors and zero warnings**), render pages with `pdftoppm -png`,
  and visually inspect them to catch any orphan lines, split cards, equation-subscript
  glitches, or figure label collisions.

### Required chapter sections

1. **Chapter banner, motivation, roadmap & format deviations** — fits cleanly on Page 1:
   title banner with metadata (weeks, effort, target hardware, prerequisites), a narrative
   "Why This Chapter Matters" abstract connecting the previous and next modules, a
   deliverables summary, a chapter roadmap (`outline`), and any conscious format deviations.
2. **Mental models** — the handful of durable first principles everything else hangs on,
   each written as a cohesive 3–4 sentence mini-essay.
3. **Core concepts (`X.1`–`X.k`)** — flowing graduate-level exposition with formal laws
   (`law-box`), mathematical derivations, worked cluster calculations, `pitfall` hardware
   hazard boxes, short illustrative code snippets, and embedded vector SVG figures.
4. **Laboratory specifications & diagnosis exercise** — narrative workflow & shared-machine
   etiquette followed by intact (`breakable: false`) `lab-card` specs (goal, specification,
   correctness, bench gate, done-when, tier, estimated hours) and a symptom-only `diagnose/`
   card.
5. **Technical glossary & curated reading** — compact two-column vocabulary reference plus
   pointed reading pointers (chapter/section granularity), split into *required paired with
   labs* and *optional graduate depth*.
6. **Self-check examination** — 10 conceptual/quantitative MCQs testing load-bearing traps,
   followed by a Module Completion Checklist.
7. **Appendix: Self-check answer key** — placed on its own final page (`#pagebreak()`) with
   a concise quantitative justification for every answer.

## Lab anatomy

- **Spec**: precise enough to implement from alone (function signature, shapes, dtypes,
  tolerance). Lives in the lab's `lab-card` in `module-XX.typ` and as a docstring in the
  code file.
- **Scaffolding tier** (stated explicitly in the spec):
  - *Tier 1 — first contact*: boilerplate done (allocation, launch, argument parsing),
    `TODO` markers on the core logic only.
  - *Tier 2 — consolidation*: empty file + spec + tests. Used on second+ encounter with
    a concept, and for everything from Module 5 onward unless the concept is brand new.
- **test_correctness.py**: compares against a trustworthy reference (NumPy, PyTorch,
  cuBLAS, `MPI_Allreduce`, single-GPU baseline) with explicit tolerances. Must be runnable
  with plain `pytest`.
- **bench.py**: uses `common/bench`; encodes the performance target as an assertion
  (e.g., `>= 0.6 * cublas_gflops`, `>= 0.85 scaling efficiency at 4 GPUs`); prints a
  one-line PASS/FAIL plus the measured numbers; saves a plot when relevant.
- **results.md** (a few lines, fillable by pasting program/bench output), fixed template:
  1. Measured result (hardware, compiler + versions, exact command line)
  2. Profiler/bench evidence when the lab produced any (trace excerpt, plot path)
  No prediction, gap-analysis, or free-text interpretation sections. If the lab has a
  conceptual trap worth checking, encode it as an MCQ in the module's self-check instead.

## Diagnosis exercises (`diagnose/`)

Deliberately defective code with a realistic symptom description, e.g. "this scales to
2 threads then stops improving" or "GPU utilization is 95% but it's slower than the naive
version". The learner must find the cause *with profiler evidence* before fixing it — the
deliverable is the pasted evidence and a root-cause `file:line`, not an essay.
Defects are drawn from real failure classes: false sharing, uncoalesced access, missing
compute/comm overlap, tiny-message collectives, input-starved GPU, sync-in-hot-loop.

## Solutions policy

Reference solutions live on the `solutions` branch, never on `main`. Each solution includes
its own results.md showing the numbers it achieved, so the learner can compare after — not
before — their own attempt.

## Role of Claude as course author

When generating a module, Claude produces: the graduate-level Typst coursebook chapter
(`module-XX.typ`), its reproducible vector figure generator (`figures/generate_figures.py`
and `figures/figNN_*.svg`), the compiled and visually verified PDF (`module-XX.pdf`), lab
skeletons/specs, reference implementations (on `solutions`), correctness tests, bench
scripts with targets calibrated to the learner's hardware (see
`module-00/cluster-report.md`), and diagnosis exercises. When the module is scaffolded, add
its lab checklist to PROGRESSION.md.

All interaction with the learner working through the material — hints, debugging,
report review, revealing anything — is governed by TUTOR.md, not this file.
