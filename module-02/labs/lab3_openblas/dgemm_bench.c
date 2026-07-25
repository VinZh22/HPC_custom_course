/*
 * Lab 3 — dgemm_bench: time OpenBLAS's dgemm on this machine.      Tier 2.
 *
 * Tier 2 = no starter code. You write this whole file from the spec below —
 * you built exactly this kind of timing driver in Module 0 Lab 2 and worked
 * inside two more in Module 1; this is the consolidation pass. The contract
 * is binding: test_correctness.py and bench.py parse the output verbatim.
 *
 * WHAT THE PROGRAM DOES
 *   Usage:  ./dgemm_bench [N [REPS]]        (defaults: N=2048, REPS=3)
 *   - Allocate n x n fp64 matrices A, B, C on the heap (row-major).
 *   - Fill A with the module-00 LCG at seed 1 and B at seed 2 (the tests
 *     replicate it bit-exactly in Python):
 *         s = s * 1664525u + 1013904223u;   x = (double)(s >> 8) / 16777216.0
 *   - Compute C = A * B with ONE library call (#include <cblas.h>):
 *         cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
 *                     n, n, n, 1.0, A, n, B, n, 0.0, C, n);
 *     beta = 0.0 — so, unlike module-01's += kernels (where the harness
 *     zeroed C outside the timed region), NO zeroing is needed between
 *     reps. Work out why before you rely on it.
 *   - One warm-up call, untimed. Guard: if C[0] is still 0.0 after the
 *     warm-up, print a clear message to stderr and exit 1 (inputs are in
 *     (0,1) — a real dgemm cannot leave it at zero).
 *   - Then REPS timed calls (CLOCK_MONOTONIC), keep() on an element of C
 *     inside the timed region each rep; report best + median over the reps
 *     (insertion sort — reps is tiny).
 *
 * THREADS
 *   The course OpenBLAS is the pthread build: it brings its own thread pool
 *   and reads OPENBLAS_NUM_THREADS — OMP_NUM_THREADS does NOT control it
 *   (README §2.6). Take no thread count from argv; report what you actually
 *   got via openblas_get_num_threads() (declared in cblas.h).
 *
 * OUTPUT — space-separated key=value lines, exactly:
 *   n=<N> reps=<REPS> threads=<openblas_get_num_threads()>
 *   variant=openblas threads=<T> best=<seconds> median=<seconds> gflops=<g>
 *   where <g> = 2*n^3 / best / 1e9 (a multiply-add is 2 FLOPs, as always).
 *   env MATMUL_DUMP=1 → additionally dump C in the module-01 format:
 *   a "# C n n" header line, then n rows of n "%.17g"-formatted values.
 *
 * EXIT CODES + HYGIENE
 *   2 on bad usage (n == 0 or reps <= 0, with a usage line on stderr);
 *   1 on allocation failure. free() everything — the valgrind test gates on
 *   it. Zero warnings under -Wall -Wextra. size_t for sizes and indices;
 *   cblas dimensions are blasint (an int) — cast at the call site.
 *
 * Build: make (links -lopenblas; also builds dgemm_bench_vg for valgrind).
 * Done when: pytest module-02/labs/lab3_openblas is green, bench.py PASSes.
 */
