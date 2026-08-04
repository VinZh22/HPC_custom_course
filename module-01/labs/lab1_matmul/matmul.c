/*
 * Lab 1 — the matmul ladder: naive → reordered → blocked.        Tier 1 skeleton.
 *
 * Implement the three kernels (TODO 1–3) and the FLOP count (TODO 4); the
 * timing harness, fill, and main are provided — they are the same logic you
 * wrote yourself in Module 0 Lab 2.
 *
 * All matrices are n × n, row-major, heap-allocated:  A[i*n + k], B[k*n + j],
 * C[i*n + j].  Kernels may assume C is all zeros on entry (the harness zeroes
 * it before every call, outside the timed region).
 *
 * Usage:   ./matmul [N [REPS [VARIANT [BS]]]]
 *          VARIANT ∈ {naive, reordered, blocked, all}   (default: all)
 *          BS = block size for the blocked variant      (default: DEFAULT_BS)
 *          env MATMUL_DUMP=1 → after timing, print C ("# C n n" + rows) for
 *          the tests to compare against NumPy. Use small N with this.
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<N> reps=<REPS> bs=<BS>
 *   variant=<name> best=<seconds> median=<seconds> gflops=<x>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Block size used when no BS argument is given. Tune it: bench.py uses this
 * default, and the best value is a property of YOUR cache sizes (lscpu). */
#define DEFAULT_BS 64

/* ------------------------------ provided ------------------------------ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic 32-bit LCG fill — the tests reproduce it bit-exactly in Python. */
static void fill(double *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (double)(s >> 8) / 16777216.0; /* in [0, 1) */
    }
}

/* DoNotOptimize: the result is "used", so -O3 can't delete the computation. */
static void keep(double v) { __asm__ __volatile__("" : : "g"(v) : "memory"); }

/* Every kernel has this signature; naive and reordered ignore `bs`. */
typedef void (*mm_fn)(const double *A, const double *B, double *C,
                      size_t n, size_t bs);

/* ------------------------------ your part ----------------------------- */

/* TODO 1 — naive: the textbook triple loop, in exactly this order:
 *   for i (rows of C) / for j (cols of C) / for k (the dot product).
 * Nothing clever. This is the baseline everything else is measured against. */
void matmul_naive(const double *A, const double *B, double *C,
                  size_t n, size_t bs) {
    (void)bs;
    // suppose C is empty
    for (size_t i=0; i<n; i++){
        for (size_t j=0; j<n; j++){
            for (size_t k=0; k<n; k++){
                C[i*n + j] += A[i*n + k] * B[k*n + j];
            }
        }
    }
}

/* TODO 2 — reordered: the SAME three loops, in a different order — nothing
 * else changes. Work out what each permutation does to the arrays' access
 * strides (README §1.3 — that reasoning is the exercise), then check your
 * choice against the measurement: bench.py requires a real speedup. */
void matmul_reordered(const double *A, const double *B, double *C,
                      size_t n, size_t bs) {
    (void)bs;
    // suppose C is empty
    for (size_t i=0; i<n; i++){
        for (size_t k=0; k<n; k++){
            for (size_t j=0; j<n; j++){
                C[i*n + j] += A[i*n + k] * B[k*n + j];
            }
        }
    }
}

static inline size_t min_size(size_t a, size_t b) {
    return (a < b) ? a : b;
}

/* TODO 3 — blocked (tiled): three outer loops walk bs × bs tiles; inside a
 * tile, use your reordered loop order. Handle n not divisible by bs (the
 * tests check n=100 with bs=64): clamp every tile edge with a min().
 * Correctness first, then tune DEFAULT_BS against your cache sizes. */
void matmul_blocked(const double *A, const double *B, double *C,
                    size_t n, size_t bs) {
    // not sure if padding for cases where n not divisible by bs is worth it
    size_t tile_n = n/bs;
    if (tile_n*bs != n) tile_n++;
    for (size_t i_tile=0; i_tile<tile_n; i_tile++){
        for (size_t j_tile=0; j_tile<tile_n; j_tile++){
            for (size_t k_tile=0; k_tile<tile_n; k_tile++){
                for (size_t i=i_tile*bs; i<min_size(n, i_tile*bs + bs); i++){
                    for (size_t k=k_tile*bs; k<min_size(n, k_tile*bs + bs); k++){
                        for (size_t j=j_tile*bs; j<min_size(n, j_tile*bs + bs); j++){
                            C[i*n + j] += A[i*n + k] * B[k*n + j];
                        }
                    }
                }
            }
        }
    }
}

/* TODO 4 — FLOPs of one n × n matmul (multiplies + adds, as in Module 0). */
static double matmul_flops(size_t n) {
    return 2*n*n*n;
}

/* ---------------------------- provided main ---------------------------- */

/* Same harness you built in Module 0 Lab 2: warm-up, per-rep timing,
 * keep() inside the timed region, best + median. C is zeroed before every
 * call, outside the timed region (zeroing is O(n²) — noise next to O(n³),
 * but there's no reason to time it). */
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
    printf("variant=%s best=%.3e median=%.3e gflops=%.2f\n",
           name, best, median, matmul_flops(n) / best / 1e9);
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

    printf("n=%zu reps=%d bs=%zu\n", n, reps, bs);

    const struct { const char *name; mm_fn f; } table[] = {
        { "naive",     matmul_naive     },
        { "reordered", matmul_reordered },
        { "blocked",   matmul_blocked   },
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
