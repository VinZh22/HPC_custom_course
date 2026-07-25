/*
 * Lab 1 — your matmul, on 128 cores: OpenMP strong scaling.    Tier 1 skeleton.
 *
 * Two kernels to write (TODO 1–2); the timing harness, fill, and main are
 * provided — same shape as module-01 lab 1. matmul_flops is provided this
 * time: you earned 2n³ in module 01, no need to re-earn it.
 *
 * All matrices are n × n, row-major, heap-allocated:  A[i*n + k], B[k*n + j],
 * C[i*n + j].  Kernels may assume C is all zeros on entry (the harness zeroes
 * it before every call, outside the timed region).
 *
 * Thread count comes from the ENVIRONMENT (OMP_NUM_THREADS), never from argv —
 * bench.py sweeps it per run, together with the affinity vars (README §2.2).
 *
 * Usage:   ./omp_matmul [N [REPS [VARIANT [BS]]]]
 *          VARIANT ∈ {serial, omp, all}      (default: all)
 *          BS = tile size for both kernels   (default: DEFAULT_BS)
 *          env MATMUL_DUMP=1 → after timing, print C ("# C n n" + rows) for
 *          the tests to compare against NumPy. Use small N with this.
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<N> reps=<REPS> bs=<BS> threads=<omp_get_max_threads()>
 *   variant=<name> threads=<T> best=<seconds> median=<seconds> gflops=<x>
 * (threads is repeated on each variant line so parse_keyvals sees it
 *  per-variant.)
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Tile size used when no BS argument is given. Start from the value you
 * tuned in module-01; re-tune if the parallel sweep disagrees — 128 cores
 * share one L3, the cache budget per core is not what it was at one core. */
#define DEFAULT_BS 96

/* ------------------------------ provided ------------------------------ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic 32-bit LCG fill (seeds 1 for A, 2 for B) — the tests
 * reproduce it bit-exactly in Python. */
static void fill(double *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (double)(s >> 8) / 16777216.0; /* in [0, 1) */
    }
}

/* DoNotOptimize: the result is "used", so -O3 can't delete the computation. */
static void keep(double v) { __asm__ __volatile__("" : : "g"(v) : "memory"); }

/* Every kernel has this signature. */
typedef void (*mm_fn)(const double *A, const double *B, double *C,
                      size_t n, size_t bs);

/* FLOPs of one n × n matmul — module-01's TODO 4, provided this time. */
static double matmul_flops(size_t n) {
    return 2.0 * (double)n * (double)n * (double)n; /* n³ multiply-adds */
}

/* ------------------------------ your part ----------------------------- */

/* TODO 1 — serial baseline: paste your module-01 matmul_blocked here (with
 * its min() edge clamping) and re-verify — pytest runs it against NumPy.
 * This is the T(1) that every speedup in this lab is measured against. */
void matmul_blocked_serial(const double *A, const double *B, double *C,
                           size_t n, size_t bs) {
    (void)A; (void)B; (void)C; (void)n; (void)bs;
    /* TODO 1 */
}

/* TODO 2 — the SAME tiled loop nest, parallelized with OpenMP. Before you
 * type a pragma, answer three questions:
 *   (a) which loop(s) carry the parallelism — and how many iterations do
 *       they have at n=2048, bs=96? Count them. Is that enough chunks for
 *       128 threads, or does one loop alone starve most of the socket?
 *       (README §2.2: collapse)
 *   (b) which loops must NOT be parallelized — who owns each C tile? Two
 *       threads writing one C element is a race; the tests catch it as
 *       nondeterminism across runs and thread counts (README §2.1).
 *   (c) what schedule fits tiles that all cost the same? (README §2.2)
 * One more constraint: the k-tile loop (kk) must stay sequential inside each
 * C-tile owner, so the k-accumulation order — and therefore every bit of the
 * result — is identical to serial at any thread count. The tests check
 * exactly that. */
void matmul_omp(const double *A, const double *B, double *C,
                size_t n, size_t bs) {
    (void)A; (void)B; (void)C; (void)n; (void)bs;
    /* TODO 2 */
}

/* ---------------------------- provided main ---------------------------- */

/* Module-00 harness shape: warm-up, per-rep timing, keep() inside the timed
 * region, best + median. C is zeroed before every call, outside the timed
 * region. */
static void time_variant(const char *name, mm_fn f, const double *A,
                         const double *B, double *C, size_t n, size_t bs,
                         int reps) {
    double *t = malloc((size_t)reps * sizeof *t);
    if (!t) { perror("malloc"); exit(1); }

    memset(C, 0, n * n * sizeof *C);
    f(A, B, C, n, bs);                      /* warm-up, untimed */
    keep(C[0]);
    if (C[0] == 0.0) {                      /* inputs are in (0,1): a real matmul
                                             * cannot leave C[0] at zero */
        fprintf(stderr, "variant=%s left C untouched — implement its TODO first\n",
                name);
        exit(1);
    }

    for (int r = 0; r < reps; r++) {
        memset(C, 0, n * n * sizeof *C);
        double t0 = now_sec();
        f(A, B, C, n, bs);
        keep(C[(n - 1) * n + (n - 1)]);
        t[r] = now_sec() - t0;
    }

    /* insertion sort — reps is tiny */
    for (int i = 1; i < reps; i++) {
        double v = t[i];
        int j = i - 1;
        while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; j--; }
        t[j + 1] = v;
    }
    double best = t[0];
    double median = (reps % 2) ? t[reps / 2]
                               : 0.5 * (t[reps / 2 - 1] + t[reps / 2]);
    free(t);

    if (median <= 0.0) {
        fprintf(stderr, "variant=%s produced no measurable time — kernel not "
                        "implemented?\n", name);
        exit(1);
    }
    printf("variant=%s threads=%d best=%.3e median=%.3e gflops=%.2f\n",
           name, omp_get_max_threads(), best, median,
           matmul_flops(n) / best / 1e9);
}

static void dump_matrix(const char *name, const double *M, size_t n) {
    printf("# %s %zu %zu\n", name, n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++)
            printf("%.17g%c", M[i * n + j], j + 1 == n ? '\n' : ' ');
    }
}

int main(int argc, char **argv) {
    size_t n   = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 1024;
    int reps   = argc > 2 ? atoi(argv[2]) : 3;
    const char *variant = argc > 3 ? argv[3] : "all";
    size_t bs  = argc > 4 ? (size_t)strtoul(argv[4], NULL, 10) : DEFAULT_BS;
    if (n == 0 || reps <= 0 || bs == 0) {
        fprintf(stderr, "usage: %s [N [REPS [VARIANT [BS]]]]\n", argv[0]);
        return 2;
    }

    double *A = malloc(n * n * sizeof *A);
    double *B = malloc(n * n * sizeof *B);
    double *C = malloc(n * n * sizeof *C);
    if (!A || !B || !C) {
        fprintf(stderr, "allocation failed (n=%zu)\n", n);
        free(A); free(B); free(C);
        return 1;
    }
    fill(A, n * n, 1);
    fill(B, n * n, 2);

    printf("n=%zu reps=%d bs=%zu threads=%d\n", n, reps, bs,
           omp_get_max_threads());

    const struct { const char *name; mm_fn f; } table[] = {
        { "serial", matmul_blocked_serial },
        { "omp",    matmul_omp            },
    };
    int ran = 0;
    for (size_t v = 0; v < sizeof table / sizeof table[0]; v++) {
        if (strcmp(variant, "all") && strcmp(variant, table[v].name))
            continue;
        time_variant(table[v].name, table[v].f, A, B, C, n, bs, reps);
        ran = 1;
        if (getenv("MATMUL_DUMP")) {
            memset(C, 0, n * n * sizeof *C);
            table[v].f(A, B, C, n, bs);
            dump_matrix("C", C, n);
        }
    }
    if (!ran) {
        fprintf(stderr, "unknown variant '%s'\n", variant);
        free(A); free(B); free(C);
        return 2;
    }

    free(A); free(B); free(C);
    return 0;
}
