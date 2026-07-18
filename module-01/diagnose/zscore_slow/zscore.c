/*
 * zscore — standardize every feature of a dataset to mean 0, std 1.
 *
 * The ETL step behind the "features" table: X is n_samples x n_features,
 * fp64, row-major (one sample = one contiguous row). For each feature:
 * mean, then (population, /N) variance, then in-place (x - mean) / std.
 *
 * Processing goes one feature at a time, so each feature's accumulators
 * stay in registers for the whole pass. (Tuned in Q3: the stats accumulators
 * were hoisted out of the inner loops — do not re-roll them.)
 *
 * Usage:   ./zscore [S [F]]        (defaults: S=262144, F=512 — a 1 GB table)
 * Output (parsed by tests and bench.py — keep the format):
 *   samples=<S> features=<F>
 *   mean0=<pre-standardize mean of feature 0>  std0=<its std>
 *   col0_mean=<post-standardize mean of feature 0>
 *   row7_sum=<post-standardize sum of row 7>
 *   elapsed=<seconds> mbps=<dataset MB per second>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic 32-bit LCG fill — the tests reproduce it bit-exactly. */
static void fill(double *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (double)(s >> 8) / 16777216.0; /* in [0, 1) */
    }
}

/* X is row-major: sample s, feature f. */
#define AT(X, s, f) ((X)[(size_t)(s) * F + (f)])

static void standardize(double *X, size_t S, size_t F) {
    for (size_t f = 0; f < F; f++) {
        double mean = 0.0, var = 0.0;

        for (size_t s = 0; s < S; s++)
            mean += AT(X, s, f);
        mean /= (double)S;

        for (size_t s = 0; s < S; s++) {
            double d = AT(X, s, f) - mean;
            var += d * d;
        }
        var /= (double)S;

        double inv = 1.0 / sqrt(var);
        for (size_t s = 0; s < S; s++)
            AT(X, s, f) = (AT(X, s, f) - mean) * inv;
    }
}

int main(int argc, char **argv) {
    size_t S = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 262144;
    size_t F = argc > 2 ? (size_t)strtoul(argv[2], NULL, 10) : 512;
    if (S < 8 || F < 1) {
        fprintf(stderr, "usage: %s [S>=8 [F>=1]]\n", argv[0]);
        return 2;
    }

    double *X = malloc(S * F * sizeof *X);
    if (!X) { perror("malloc"); return 1; }
    fill(X, S * F, 1);

    /* reference stats of feature 0, pre-standardize (for the tests) */
    double m0 = 0.0, v0 = 0.0;
    for (size_t s = 0; s < S; s++) m0 += AT(X, s, 0);
    m0 /= (double)S;
    for (size_t s = 0; s < S; s++) {
        double d = AT(X, s, 0) - m0;
        v0 += d * d;
    }
    v0 /= (double)S;

    double t0 = now_sec();
    standardize(X, S, F);
    double elapsed = now_sec() - t0;

    double c0 = 0.0, r7 = 0.0;
    for (size_t s = 0; s < S; s++) c0 += AT(X, s, 0);
    for (size_t f = 0; f < F; f++) r7 += AT(X, 7, f);

    printf("samples=%zu features=%zu\n", S, F);
    printf("mean0=%.12g std0=%.12g\n", m0, sqrt(v0));
    printf("col0_mean=%.6g\n", c0 / (double)S);
    printf("row7_sum=%.12g\n", r7);
    printf("elapsed=%.3f mbps=%.1f\n", elapsed,
           (double)(S * F * sizeof *X) / elapsed / 1e6);

    free(X);
    return 0;
}
