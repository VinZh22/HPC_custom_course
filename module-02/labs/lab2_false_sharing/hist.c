/*
 * Lab 2 — false sharing: the 8-byte write that costs a cache line.  Tier 1.
 *
 * Class-frequency histogram over a uint8_t label stream — what you'd run to
 * weight a sampler or check dataset balance. You implement THREE parallel
 * variants (TODO 1–3). One of them is a deliberate performance bug: build it
 * exactly as specified, measure what it costs, then read README §2.3.
 * The harness, LCG fill, and serial reference are provided.
 *
 * Labels are in [0, NBINS), NBINS = 16. Deterministic LCG fill, seed 1 (the
 * tests replicate it bit-exactly in Python):
 *     s = s*1664525u + 1013904223u;   labels[i] = (s >> 8) % NBINS;
 *
 * All variants share one signature:
 *     void hist_X(const uint8_t *labels, size_t n, uint64_t *bins);
 * `bins` is the caller's uint64_t[NBINS], zeroed by the harness before each
 * call — the variant must leave the final counts there.
 *
 * Usage:   ./hist [N [REPS [VARIANT]]]
 *          N default 1<<28 (256 MB of labels), REPS default 3,
 *          VARIANT ∈ {serial, columns, padded, private, all} (default: all).
 *          Thread count comes from OMP_NUM_THREADS.
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<N> reps=<R> threads=<T> nbins=16
 *   variant=<name> threads=<T> best=<sec> median=<sec> geps=<x>
 *   bin0=<c> bin1=<c> ... bin15=<c>     (one line after each variant's timing,
 *                                        counts from that variant's last run)
 * geps = N / best / 1e9: giga-elements per second (1 label = 1 byte).
 */
#include <inttypes.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NBINS 16

/* ------------------------------ provided ------------------------------ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic 32-bit LCG fill — the tests reproduce it bit-exactly. */
static void fill_labels(uint8_t *labels, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        labels[i] = (uint8_t)((s >> 8) % NBINS);
    }
}

/* DoNotOptimize: the result is "used", so -O3 can't delete the computation. */
static void keep(double v) { __asm__ __volatile__("" : : "g"(v) : "memory"); }

/* The serial reference — also the baseline bench.py measures against. */
void hist_serial(const uint8_t *labels, size_t n, uint64_t *bins) {
    for (size_t i = 0; i < n; i++)
        bins[labels[i]]++;
}

/* ------------------------------ your part ----------------------------- */

/* TODO 1 — columns: the "obviously fine" lock-free layout. Allocate ONE
 * shared heap table of exactly NBINS*T counters (T = omp_get_max_threads()),
 * indexed counts[label*T + t]. Split the label stream across threads with a
 * parallel for; thread t increments ONLY column t — its own slots, so there
 * is provably no race and no lock. After the parallel region, sum each
 * label's row of per-thread columns into bins[], and free the table.
 * Implement it EXACTLY like this — it is the layout a reasonable person
 * writes to "avoid locks". Measure first; README §2.3 explains what the
 * bench will show you. */
void hist_columns(const uint8_t *labels, size_t n, uint64_t *bins) {
    (void)labels; (void)n; (void)bins;
    /* TODO 1 */
}

/* TODO 2 — padded: same idea (every thread owns private slots in one shared
 * heap table); the ONLY change is memory layout. Give each thread its own
 * ROW of NBINS counters and pad the row length so that no two threads' rows
 * ever touch the same cache line — how many bytes must separate two threads'
 * hot slots? (README §2.3). Allocate the table with aligned_alloc(64, ...)
 * so "each row starts on a line boundary" is actually true (mind that
 * aligned_alloc requires size to be a multiple of the alignment), zero it
 * yourself (aligned_alloc doesn't), merge the rows into bins[] after the
 * parallel region, free the table. If your padding math is right, the bench
 * ratio against columns IS the price of cache-line ping-pong. */
void hist_padded(const uint8_t *labels, size_t n, uint64_t *bins) {
    (void)labels; (void)n; (void)bins;
    /* TODO 2 */
}

/* TODO 3 — private: the idiomatic fix — no shared table at all. Each thread
 * counts into a stack-local uint64_t[NBINS], then merges its 16 totals into
 * bins[] once at the end (critical or atomic — 16 additions per thread, the
 * cost is irrelevant). Contrast with an atomic per ELEMENT: why is one merge
 * per thread cheap and 2^28 atomic increments not? (README §2.1–§2.3). */
void hist_private(const uint8_t *labels, size_t n, uint64_t *bins) {
    (void)labels; (void)n; (void)bins;
    /* TODO 3 */
}

/* ---------------------------- provided main ---------------------------- */

typedef void (*hist_fn)(const uint8_t *labels, size_t n, uint64_t *bins);

/* Same harness shape as module-01 lab 1: warm-up outside timing, keep()
 * inside the timed region, best + median over reps. bins is zeroed before
 * every call; after the warm-up the counts must sum to exactly n — the
 * untouched-output guard for this lab. */
static void time_variant(const char *name, hist_fn f, const uint8_t *labels,
                         size_t n, int reps) {
    int T = omp_get_max_threads();
    uint64_t bins[NBINS];
    double *t = malloc((size_t)reps * sizeof *t);
    if (!t) { perror("malloc"); exit(1); }

    memset(bins, 0, sizeof bins);
    f(labels, n, bins);                     /* warm-up, untimed */
    keep((double)bins[0]);
    uint64_t total = 0;
    for (int b = 0; b < NBINS; b++) total += bins[b];
    if (total != (uint64_t)n) {
        fprintf(stderr, "variant=%s: bins sum to %" PRIu64 " but n=%zu — the "
                        "final counts must land in the caller's bins[] "
                        "(implement its TODO first)\n", name, total, n);
        exit(1);
    }

    for (int r = 0; r < reps; r++) {
        memset(bins, 0, sizeof bins);
        double t0 = now_sec();
        f(labels, n, bins);
        keep((double)bins[NBINS - 1]);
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
    printf("variant=%s threads=%d best=%.3e median=%.3e geps=%.3f\n",
           name, T, best, median, (double)n / best / 1e9);
    for (int b = 0; b < NBINS; b++)
        printf("bin%d=%" PRIu64 "%c", b, bins[b], b + 1 == NBINS ? '\n' : ' ');
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : ((size_t)1 << 28);
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    const char *variant = argc > 3 ? argv[3] : "all";
    if (n == 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [N [REPS [VARIANT]]]\n", argv[0]);
        return 2;
    }

    uint8_t *labels = malloc(n);
    if (!labels) {
        fprintf(stderr, "allocation failed (n=%zu)\n", n);
        return 1;
    }
    fill_labels(labels, n, 1);

    printf("n=%zu reps=%d threads=%d nbins=%d\n",
           n, reps, omp_get_max_threads(), NBINS);

    const struct { const char *name; hist_fn f; } table[] = {
        { "serial",  hist_serial  },
        { "columns", hist_columns },
        { "padded",  hist_padded  },
        { "private", hist_private },
    };
    int ran = 0;
    for (size_t v = 0; v < sizeof table / sizeof table[0]; v++) {
        if (strcmp(variant, "all") && strcmp(variant, table[v].name))
            continue;
        time_variant(table[v].name, table[v].f, labels, n, reps);
        ran = 1;
    }
    if (!ran) {
        fprintf(stderr, "unknown variant '%s'\n", variant);
        free(labels);
        return 2;
    }

    free(labels);
    return 0;
}
