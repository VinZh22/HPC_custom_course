/*
 * Lab 4 — tokenizer pipeline: what DataLoader workers do all day.   Tier 1.
 *
 * Tokenize a corpus — lowercase, split, vocab-lookup, count — parallelized
 * over documents. The corpus is SORTED BY LENGTH (it was bucketed for a
 * batching experiment, like real pipelines bucket for padding), so how the
 * docs are dealt to threads is not a detail: it is the whole lesson, and
 * bench.py measures it by sweeping OMP_SCHEDULE. You implement one function
 * (TODO 1); the corpus generator, vocab hash table, per-doc tokenizer, serial
 * reference, and timing harness are provided.
 *
 * Synthetic corpus, fully deterministic (tests trust the provided serial
 * path as ground truth; they do NOT replicate the generator):
 *   - Vocab: VOCAB_N = 32768 words of 3-8 lowercase letters. Word i comes
 *     from its own LCG stream seeded with (i+1)*2654435761u:
 *     len = 3 + u%6, letters 'a' + u%26  (u = next LCG draw, module-00 LCG:
 *     s = s*1664525u + 1013904223u, draw = (s >> 8) % k). Duplicate strings
 *     keep the FIRST id (the table maps each string to one id).
 *   - Vocab hash table: open addressing, FNV-1a 64-bit hash, power-of-two
 *     capacity 65536, linear probing. vocab_lookup(word, len) -> id or -1
 *     (UNK). Built once, serially, before any timing.
 *   - Corpus: D docs. Doc d has L(d) = 40 + floor(1200 * (d/(D-1))^3) words
 *     — sorted ascending, heavy tail at the end (max ~1240, mean ~340; at
 *     the default D=24576 that is ~8.3M words, ~54 MB of text). Each word,
 *     from one LCG stream seeded 1: 85% a vocab word (id = u%32768), 15%
 *     corrupted (a vocab word with its LAST letter flipped to a digit
 *     '0'+u%10 — non-alpha, so the tokenizer must end the token there).
 *     Words joined by single spaces, every doc ends with '\n', all docs in
 *     one big buffer; offsets[] (D+1 entries) gives doc d as bytes
 *     [offsets[d], offsets[d+1]).
 *
 * Per-doc result {tokens, unk, checksum}: checksum += (id+2)*(pos_in_doc+1)
 * as uint64 (id=-1 -> term 1*(pos+1)). All three totals are commutative
 * integer sums over docs, so ANY doc-processing order gives bit-identical
 * corpus totals — that is what makes the omp variant testable at every
 * schedule.
 *
 * Usage:   ./tokenize [D [REPS [VARIANT]]]
 *          D default 24576, REPS default 3,
 *          VARIANT ∈ {serial, omp, all} (default: all).
 *          Thread count comes from OMP_NUM_THREADS; the schedule of the omp
 *          variant comes from OMP_SCHEDULE (it must use schedule(runtime))
 *          and is echoed back via omp_get_schedule(). With OMP_SCHEDULE
 *          unset, libgomp's runtime default applies — tests and bench.py
 *          always set it explicitly.
 * Output (parsed by tests and bench.py — keep the format):
 *   docs=<D> bytes=<corpus bytes> threads=<T> schedule=<name>,<chunk>
 *   variant=<serial|omp> threads=<T> best=<sec> median=<sec> mbps=<x>
 *   tokens=<total> unk=<u> checksum=<c>    (one line after each variant's
 *                                           timing, from its last run)
 * mbps = bytes / best / 1e6. The serial variant prints threads=1.
 * (schedule='s value contains a comma — common.bench's parse_keyvals drops
 * non-float values, so it never sees it; tests parse it with their own regex.)
 */
#include <ctype.h>
#include <inttypes.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_N      32768
#define VOCAB_CAP    65536   /* power of two, load factor 0.5 */
#define MAX_WORD_LEN 8
#define CORRUPT_PCT  15      /* % of corpus words with a digit-corrupted tail */

/* ------------------------------ provided ------------------------------ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* DoNotOptimize: the result is "used", so -O3 can't delete the computation. */
static void keep(double v) { __asm__ __volatile__("" : : "g"(v) : "memory"); }

/* Module-00 LCG, integer draw in [0, k). All corpus data comes from this. */
static unsigned lcg_u(unsigned *s, unsigned k) {
    *s = *s * 1664525u + 1013904223u;
    return (*s >> 8) % k;
}

/* ----------------------- vocab + hash table (provided) ----------------- */

static char          *g_vocab;  /* word i at g_vocab + i*MAX_WORD_LEN        */
static unsigned char *g_vlen;   /* its length, 3..8 (no NUL terminators)     */
static int32_t       *g_table;  /* open-addressed slots: vocab id, or -1     */

static uint64_t fnv1a64(const char *s, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* id of `word` (exact bytes, length-checked), or -1 if not in the vocab. */
static int32_t vocab_lookup(const char *word, size_t len) {
    size_t slot = (size_t)(fnv1a64(word, len) & (VOCAB_CAP - 1));
    while (g_table[slot] >= 0) {
        int32_t id = g_table[slot];
        if (g_vlen[id] == len &&
            memcmp(g_vocab + (size_t)id * MAX_WORD_LEN, word, len) == 0)
            return id;
        slot = (slot + 1) & (VOCAB_CAP - 1);
    }
    return -1;
}

static void vocab_insert(const char *word, size_t len, int32_t id) {
    size_t slot = (size_t)(fnv1a64(word, len) & (VOCAB_CAP - 1));
    while (g_table[slot] >= 0) {
        int32_t other = g_table[slot];
        if (g_vlen[other] == len &&
            memcmp(g_vocab + (size_t)other * MAX_WORD_LEN, word, len) == 0)
            return; /* duplicate string: first id wins */
        slot = (slot + 1) & (VOCAB_CAP - 1);
    }
    g_table[slot] = id;
}

static void build_vocab(void) {
    g_vocab = malloc((size_t)VOCAB_N * MAX_WORD_LEN);
    g_vlen  = malloc(VOCAB_N);
    g_table = malloc(VOCAB_CAP * sizeof *g_table);
    if (!g_vocab || !g_vlen || !g_table) { perror("malloc"); exit(1); }
    for (size_t i = 0; i < VOCAB_CAP; i++) g_table[i] = -1;
    for (int32_t i = 0; i < VOCAB_N; i++) {
        unsigned s = ((unsigned)i + 1u) * 2654435761u; /* per-word seed */
        size_t len = 3 + lcg_u(&s, 6);
        char *w = g_vocab + (size_t)i * MAX_WORD_LEN;
        for (size_t k = 0; k < len; k++)
            w[k] = (char)('a' + lcg_u(&s, 26));
        g_vlen[i] = (unsigned char)len;
        vocab_insert(w, len, i);
    }
}

/* --------------------------- corpus (provided) -------------------------- */

/* Doc d's word count: 40 + floor(1200 * (d/(D-1))^3) — ascending, cubic tail. */
static size_t doc_len(size_t d, size_t ndocs) {
    double t = ndocs > 1 ? (double)d / (double)(ndocs - 1) : 0.0;
    return 40 + (size_t)(1200.0 * t * t * t);
}

/* Generate one doc's words from LCG stream `s`. If out != NULL, write the
 * bytes (words joined by ' ', final byte '\n'); return the byte count either
 * way — the same draws are made in both passes, so pass 1 (count) and pass 2
 * (fill) stay in lockstep. Corruption flips the LAST letter to a digit: the
 * word keeps its length and is guaranteed OOV as far as the byte-walking
 * tokenizer is concerned (the digit ends the token early). */
static size_t gen_doc(unsigned *s, size_t nwords, char *out) {
    size_t nbytes = 0;
    for (size_t w = 0; w < nwords; w++) {
        unsigned corrupt = lcg_u(s, 100) < CORRUPT_PCT;
        unsigned id      = lcg_u(s, VOCAB_N);
        unsigned digit   = corrupt ? lcg_u(s, 10) : 0;
        size_t   wl      = g_vlen[id];
        if (out) {
            memcpy(out + nbytes, g_vocab + (size_t)id * MAX_WORD_LEN, wl);
            if (corrupt)
                out[nbytes + wl - 1] = (char)('0' + digit);
            out[nbytes + wl] = (w + 1 < nwords) ? ' ' : '\n';
        }
        nbytes += wl + 1;
    }
    return nbytes;
}

/* --------------------- per-doc tokenizer (provided) --------------------- */

typedef struct { uint64_t tokens, unk, checksum; } counts_t;

/* Walk the doc's bytes: tokens are maximal alpha runs (digits, spaces and
 * '\n' all end a token), lowercased (input is already lowercase — tolower
 * keeps it honest), looked up in the vocab. pos_in_doc counts tokens from 0.
 * Tokens longer than MAX_WORD_LEN cannot be vocab words: UNK without lookup
 * (cannot happen with this generator, but the tokenizer doesn't know that). */
static void tokenize_doc(const char *text, size_t len, counts_t *out) {
    uint64_t tokens = 0, unk = 0, checksum = 0;
    char buf[MAX_WORD_LEN];
    size_t i = 0;
    while (i < len) {
        if (!isalpha((unsigned char)text[i])) { i++; continue; }
        size_t wl = 0;
        while (i < len && isalpha((unsigned char)text[i])) {
            if (wl < sizeof buf)
                buf[wl] = (char)tolower((unsigned char)text[i]);
            wl++;
            i++;
        }
        int32_t id = (wl <= MAX_WORD_LEN) ? vocab_lookup(buf, wl) : -1;
        checksum += (uint64_t)(id + 2) * (tokens + 1); /* pos_in_doc = tokens */
        if (id < 0) unk++;
        tokens++;
    }
    out->tokens = tokens; out->unk = unk; out->checksum = checksum;
}

/* The serial reference — also the baseline bench.py measures against. */
static counts_t tokenize_corpus_serial(const char *buf, const size_t *offsets,
                                       size_t ndocs) {
    counts_t total = {0, 0, 0};
    for (size_t d = 0; d < ndocs; d++) {
        counts_t c;
        tokenize_doc(buf + offsets[d], offsets[d + 1] - offsets[d], &c);
        total.tokens   += c.tokens;
        total.unk      += c.unk;
        total.checksum += c.checksum;
    }
    return total;
}

/* ------------------------------ your part ----------------------------- */

/* TODO 1 — omp: the same doc loop, run by a team of threads.
 *   - `parallel for` over the docs, with `schedule(runtime)`: bench.py
 *     sweeps OMP_SCHEDULE across static / dynamic,16 / guided, and
 *     schedule(runtime) is what lets an environment variable pick the
 *     policy per run (README §2.2). Without it there is nothing to sweep.
 *   - The three totals are shared sums, updated once per doc — 24k updates.
 *     A reduction, atomics on each update, or per-thread partials merged at
 *     the end? Work out which one serializes the loop and which costs one
 *     combine per thread (README §2.1/§2.2), then check: omp at T=1 should
 *     track serial within noise.
 *   - All three sums are commutative uint64 adds, so any doc order gives
 *     bit-identical totals — test_correctness.py holds you to EXACT equality
 *     with serial at every schedule.
 * The docs are sorted by length: doc d's work is offsets[d+1]-offsets[d]
 * bytes, and the last few hundred docs are ~30x the first ones. Who ends up
 * holding those under each schedule is bench.py's whole story (§2.5). */
static counts_t tokenize_corpus_omp(const char *buf, const size_t *offsets,
                                    size_t ndocs) {
    (void)buf; (void)offsets; (void)ndocs;
    counts_t total = {0, 0, 0};
    /* TODO 1 */
    return total;
}

/* ---------------------------- provided main ---------------------------- */

typedef counts_t (*tok_fn)(const char *buf, const size_t *offsets,
                           size_t ndocs);

/* Same harness shape as module-01 lab 1: warm-up outside timing, keep()
 * inside the timed region, best + median over reps. A corpus of real words
 * cannot tokenize to zero tokens — that is the untouched-output guard. */
static void time_variant(const char *name, tok_fn f, const char *buf,
                         const size_t *offsets, size_t ndocs, size_t nbytes,
                         int reps, int threads) {
    double *t = malloc((size_t)reps * sizeof *t);
    if (!t) { perror("malloc"); exit(1); }

    counts_t c = f(buf, offsets, ndocs);        /* warm-up, untimed */
    keep((double)c.checksum);
    if (c.tokens == 0) {
        fprintf(stderr, "variant=%s left the counters untouched (tokens=0) — "
                        "implement TODO 1 first\n", name);
        exit(1);
    }

    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        c = f(buf, offsets, ndocs);
        keep((double)c.checksum);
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
        fprintf(stderr, "variant=%s produced no measurable time\n", name);
        exit(1);
    }
    printf("variant=%s threads=%d best=%.3e median=%.3e mbps=%.1f\n",
           name, threads, best, median, (double)nbytes / best / 1e6);
    printf("tokens=%" PRIu64 " unk=%" PRIu64 " checksum=%" PRIu64 "\n",
           c.tokens, c.unk, c.checksum);
}

static const char *sched_name(omp_sched_t kind) {
    switch ((int)kind & 0x7fffffff) { /* mask omp_sched_monotonic (OpenMP 5) */
    case omp_sched_static:  return "static";
    case omp_sched_dynamic: return "dynamic";
    case omp_sched_guided:  return "guided";
    case omp_sched_auto:    return "auto";
    default:                return "unknown";
    }
}

int main(int argc, char **argv) {
    size_t ndocs = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 24576;
    int reps     = argc > 2 ? atoi(argv[2]) : 3;
    const char *variant = argc > 3 ? argv[3] : "all";
    if (ndocs == 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [D [REPS [VARIANT]]]\n", argv[0]);
        return 2;
    }

    build_vocab();

    /* Corpus generation — all of it OUTSIDE any timed region. Pass 1 counts
     * bytes, pass 2 fills; both replay the same LCG stream from seed 1. */
    size_t *offsets = malloc((ndocs + 1) * sizeof *offsets);
    if (!offsets) { perror("malloc"); exit(1); }
    unsigned s = 1;
    offsets[0] = 0;
    for (size_t d = 0; d < ndocs; d++)
        offsets[d + 1] = offsets[d] + gen_doc(&s, doc_len(d, ndocs), NULL);
    char *corpus = malloc(offsets[ndocs]);
    if (!corpus) {
        fprintf(stderr, "allocation failed (%zu bytes)\n", offsets[ndocs]);
        return 1;
    }
    s = 1;
    for (size_t d = 0; d < ndocs; d++)
        gen_doc(&s, doc_len(d, ndocs), corpus + offsets[d]);

    int T = omp_get_max_threads();
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    printf("docs=%zu bytes=%zu threads=%d schedule=%s,%d\n",
           ndocs, offsets[ndocs], T, sched_name(kind), chunk);

    const struct { const char *name; tok_fn f; int threads; } table[] = {
        { "serial", tokenize_corpus_serial, 1 },
        { "omp",    tokenize_corpus_omp,    T },
    };
    int ran = 0;
    for (size_t v = 0; v < sizeof table / sizeof table[0]; v++) {
        if (strcmp(variant, "all") && strcmp(variant, table[v].name))
            continue;
        time_variant(table[v].name, table[v].f, corpus, offsets, ndocs,
                     offsets[ndocs], reps, table[v].threads);
        ran = 1;
    }
    if (!ran) {
        fprintf(stderr, "unknown variant '%s'\n", variant);
        free(corpus); free(offsets);
        free(g_vocab); free(g_vlen); free(g_table);
        return 2;
    }

    free(corpus); free(offsets);
    free(g_vocab); free(g_vlen); free(g_table);
    return 0;
}
