/*
 * peakflops — measure this core's achievable fp64 FLOP rate.       PROVIDED TOOL.
 *
 * You don't write this one (squeezing peak FLOPs out of a core is a dark art,
 * not this module's lesson) — but read it: every trick in it is a Module 0/1
 * concept.
 *
 *  - Many INDEPENDENT fused multiply-add chains: one chain is latency-bound
 *    (each FMA waits ~4 cycles for the previous one); 128 accumulators = 16
 *    zmm registers of chains keep both FMA ports busy every cycle (ILP,
 *    README §1.1).
 *  - No memory traffic in the hot loop — accumulators live in registers, so
 *    this measures the COMPUTE roof, not the memory one.
 *  - acc = acc*m + a with m just below 1: fixed point a/(1-m) = 1.0, so the
 *    values never overflow and never become denormal (denormal math can be
 *    100x slower and would poison the measurement).
 *  - Accumulators fold into a printed checksum — keep()-style DCE defense.
 *  - The Makefile builds it twice: -O3 -march=native -mprefer-vector-width=512
 *    (vfmadd on zmm: 8 doubles/instruction) and -O2 -fno-tree-vectorize
 *    (scalar). The two numbers are two compute roofs of your roofline.
 *
 * Usage:   ./peakflops [ITERS [M [A]]]      (M, A: see the comment at acc[])
 * Output:  nacc=<chains> time=<s> gflops=<x> checksum=<y>
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifndef NACC
#define NACC 128   /* 16 zmm chains: covers FMA latency x 2 ports, with margin */
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    long iters = argc > 1 ? atol(argv[1]) : 200000000L;
    if (iters <= 0) { fprintf(stderr, "usage: %s [ITERS>0]\n", argv[0]); return 2; }

    double acc[NACC];
    for (int j = 0; j < NACC; j++) acc[j] = 1.0 + (double)j * 1e-12;
    /* Fixed point a/(1-m) = 1.0: accumulators never overflow, never denormal.
     * m and a are parsed at RUNTIME on purpose: with compile-time constants,
     * gcc 13 solves the affine recurrence acc_N = m^N·(acc_0 − p) + p in
     * closed form and the whole "benchmark" runs in 27 ms flat. The compiler
     * is the benchmark's adversary (module-00 §0.3) — and it is smarter than
     * you think. (bench.py's upper rail exists exactly for this failure.) */
    const double m = strtod(argc > 2 ? argv[2] : "0.999999999", NULL);
    const double a = strtod(argc > 3 ? argv[3] : "1e-9", NULL);

    for (long i = 0; i < iters / 20; i++) {   /* warm-up: spin the clock up */
#pragma GCC unroll 128
        for (int j = 0; j < NACC; j++) acc[j] = acc[j] * m + a;
    }

    double t0 = now_sec();
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 128
        for (int j = 0; j < NACC; j++) acc[j] = acc[j] * m + a;
    }
    double dt = now_sec() - t0;

    double checksum = 0.0;
    for (int j = 0; j < NACC; j++) checksum += acc[j];

    double flops = 2.0 * (double)NACC * (double)iters;   /* one FMA = 2 flops */
    printf("nacc=%d time=%.6f gflops=%.3f checksum=%.15g\n",
           NACC, dt, flops / dt / 1e9, checksum);
    return 0;
}
