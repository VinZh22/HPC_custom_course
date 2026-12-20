# Symptom — transpose_slow

The ticket, as the inference team filed it:

> `transpose` (build: `make`, run: `./transpose 8192 10 all`) performs an
> out-of-place `fp32` matrix transpose (`8192 x 8192`, 536 MB total read +
> write) on an NVIDIA H200. It is **bit-exact** — every test in
> `test_correctness.py` passes — and it even stages tiles through shared
> memory. Yet its effective bandwidth is a fraction of the `copy` baseline
> running right next to it on the exact same byte count.
>
> Someone already spotted the first obvious mistake in the write-back loop and
> got a big jump, yet reported: "bandwidth still stalled noticeably below
> `copy`, and we couldn't figure out why the on-chip staging wasn't running at
> full speed." They reverted to keep git clean and handed you the ticket.

## Your job

1. Reproduce: `make`, then `./transpose 8192 10 all` (pin an idle GPU via
   `CUDA_VISIBLE_DEVICES`). Compare `variant=copy` against `variant=transpose`.
2. Gather **evidence**, not guesses — remember `ncu` is unavailable on this
   container (`ERR_NVGPUCTRPERM`, Chapter 3 §3.8), so use the §3.8 toolkit:
   - `cudaEvent` bandwidth ratio (`transpose / copy`) across sizes (e.g.,
     `N = 4096, 8192, 8193` — notice what happens when `N` is a power of two vs.
     not!).
   - `nsys profile --stats=true ./transpose 8192 10 all` to verify kernel
     execution time vs. launch overhead.
   - `nvcc --ptxas-options=-v` to check register/shared-memory occupancy.
   - Controlled single-variable differentials to prove each mechanism
     separately.
3. Fill Hypothesis + Evidence + Root cause (`file:line`) in
   [findings.md](findings.md) **before** modifying `transpose.cu`
   (TUTOR.md rule 4). There are **two distinct memory-hierarchy defects**.
4. Fix both defects. Done when:
   - `pytest module-03/diagnose/transpose_slow` stays green, and
   - `python3 module-03/diagnose/transpose_slow/bench.py` prints `PASS`.

Claude will not name either defect (TUTOR.md) — bring hypotheses and evidence,
and it will confirm, refute, or nudge.
