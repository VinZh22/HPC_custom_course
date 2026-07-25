/*
 * pairsim — all-pairs cosine-similarity histogram over an embedding set.
 *
 * The near-duplicate audit we run on every dataset drop: E synthetic
 * embeddings (dim 64, fp32), and for every pair i < j the cosine similarity
 *     sim = <e_i, e_j> / (|e_i| |e_j|)
 * bucketed into a 32-bin histogram over [-1, 1]:
 *     bin = (int)((sim + 1) * 0.5 * 32), clamped to [0, 31].
 * Dots and norms accumulate in fp64 (products of fp32 values are exact in
 * fp64); norms are precomputed once, serially. Parallelized over i with
 * OpenMP — this runs once per drop and the drops got big.
 *
 * Usage:   ./pairsim [E [REPS]]          (defaults: E=8192, REPS=2)
 *          E >= 2; thread count comes from OMP_NUM_THREADS.
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<E> dim=64 reps=<R> threads=<T> nbins=32
 *   variant=pairsim threads=<T> best=<seconds> median=<seconds> mpairs=<x>
 *   hist0=<count> ... hist31=<count>     (4 lines, 8 bins per line)
 * where mpairs = E*(E-1)/2 / best / 1e6, and the histogram is from the last
 * timed run (every run recomputes it from the same data — identical each time).
 */
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DIM   64
#define NBINS 32

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic 32-bit LCG fill — the tests reproduce it bit-exactly.
 * (s>>8) is a 24-bit integer, so the fp32 value is exact. */
static void fill(float *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (float)((double)(s >> 8) / 16777216.0); /* in [0, 1) */
    }
}

/* DoNotOptimize: the result is "used", so -O3 can't delete the computation. */
static void keep(double v) { __asm__ __volatile__("" : : "g"(v) : "memory"); }

/* All-pairs cosine histogram. Caller zeroes hist before every call. */
static void pair_hist(const float *emb, const double *norms, size_t E,
                      unsigned long long *hist) {
    /* static schedule: equal chunks per thread, zero scheduling overhead */
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < E; i++) {
        const float *a = emb + i * DIM;
        for (size_t j = i + 1; j < E; j++) {
            const float *b = emb + j * DIM;
            double dot = 0.0;
            for (size_t k = 0; k < DIM; k++)
                dot += (double)a[k] * (double)b[k];
            double sim = dot / (norms[i] * norms[j]);
            int bin = (int)((sim + 1.0) * 0.5 * (double)NBINS);
            if (bin < 0) bin = 0;
            if (bin > NBINS - 1) bin = NBINS - 1;
            /* histogram update made thread-safe after the Q3 race report
             * (the race was real: unsynchronized counts came out wrong). */
            #pragma omp critical
            hist[bin]++;
        }
    }
}

int main(int argc, char **argv) {
    size_t E = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 8192;
    int reps = argc > 2 ? atoi(argv[2]) : 2;
    if (E < 2 || reps <= 0) {
        fprintf(stderr, "usage: %s [E>=2 [REPS>=1]]\n", argv[0]);
        return 2;
    }

    float *emb    = malloc(E * DIM * sizeof *emb);
    double *norms = malloc(E * sizeof *norms);
    double *t     = malloc((size_t)reps * sizeof *t);
    if (!emb || !norms || !t) {
        fprintf(stderr, "allocation failed (E=%zu)\n", E);
        free(emb); free(norms); free(t);
        return 1;
    }
    fill(emb, E * DIM, 1);

    /* norms, serial: fp64 accumulation of exact fp32 products */
    for (size_t i = 0; i < E; i++) {
        const float *a = emb + i * DIM;
        double ss = 0.0;
        for (size_t k = 0; k < DIM; k++)
            ss += (double)a[k] * (double)a[k];
        norms[i] = sqrt(ss);
    }

    double pairs = (double)E * (double)(E - 1) / 2.0;
    int T = omp_get_max_threads();
    unsigned long long hist[NBINS];

    printf("n=%zu dim=%d reps=%d threads=%d nbins=%d\n", E, DIM, reps, T, NBINS);

    /* warm-up (untimed) + sanity: every pair lands in exactly one bin */
    memset(hist, 0, sizeof hist);
    pair_hist(emb, norms, E, hist);
    unsigned long long total = 0;
    for (int b = 0; b < NBINS; b++)
        total += hist[b];
    if ((double)total != pairs) {
        fprintf(stderr, "histogram holds %llu pairs, expected %.0f — abort\n",
                total, pairs);
        free(emb); free(norms); free(t);
        return 1;
    }

    for (int r = 0; r < reps; r++) {
        memset(hist, 0, sizeof hist);
        double t0 = now_sec();
        pair_hist(emb, norms, E, hist);
        keep((double)hist[NBINS - 1]);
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

    printf("variant=pairsim threads=%d best=%.3e median=%.3e mpairs=%.2f\n",
           T, best, median, pairs / best / 1e6);
    for (int b = 0; b < NBINS; b++)
        printf("hist%d=%llu%c", b, hist[b], (b % 8 == 7) ? '\n' : ' ');

    free(emb); free(norms); free(t);
    return 0;
}
