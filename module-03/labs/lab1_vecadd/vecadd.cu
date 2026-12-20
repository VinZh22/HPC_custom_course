/*
 * Lab 1 — Vector Add & HBM3e Bandwidth Floor.                      Tier 1.
 *
 * Goal: master the CUDA launch model, grid-stride loops, explicit error
 * checking, and cudaEvent timing while measuring how close a streaming
 * kernel gets to our H200's 4,800 GB/s HBM3e ceiling.
 *
 * Contract:
 *   Usage:  ./vecadd [N [REPS]]          (defaults: N=67108864 (2^26), REPS=5)
 *   - Deterministic LCG fill on host (seed 1 for a, seed 2 for b; tests
 *     replicate this bit-exactly in Python):
 *         s = s * 1664525u + 1013904223u;
 *         x[i] = (float)(s >> 8) / 16777216.0f;
 *   - Compute c[i] = a[i] + b[i] on GPU via a grid-stride kernel.
 *   - One untimed warm-up launch, then REPS cudaEvent-timed launches.
 *   - Effective bytes moved per call: 3 * N * sizeof(float) (read a, read b,
 *     write c).  gbps = (3.0 * N * 4.0) / best_sec / 1e9.
 *   - env VECADD_DUMP=1 -> print "# C <N>" followed by first min(N, 4096)
 *     elements formatted as "%.9g" one per line (use small N in tests).
 *
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<N> reps=<REPS> bytes=<3*N*4>
 *   variant=vecadd best=<seconds> median=<seconds> gbps=<GB/s>
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err__));                              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static void fill_lcg(float *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (float)(s >> 8) / 16777216.0f;
    }
}

static void insertion_sort(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

/* ------------------------------ your part ----------------------------- */

/* TODO 1 — Implement a coalesced grid-stride vector addition kernel:
 *   c[i] = a[i] + b[i]  for all 0 <= i < n.
 * Use size_t for idx and stride so large N never overflows 32-bit int.
 */
__global__ void vecadd_kernel(const float *__restrict__ a,
                              const float *__restrict__ b,
                              float *__restrict__ c,
                              size_t n) {
    (void)a;
    (void)b;
    (void)c;
    (void)n;
}

/* TODO 2 — Launch vecadd_kernel (1 warm-up + `reps` timed calls using
 * cudaEventRecord / cudaEventSynchronize / cudaEventElapsedTime) and fill
 * `best_sec` and `median_sec`.
 *
 * Notes:
 *   - Choose block = 256 threads and a grid large enough to saturate all
 *     132 H200 SMs (e.g., min(ceil(n/block), 32 * num_sms) or full ceil).
 *   - Always check cudaGetLastError() right after the launch!
 *   - Return 0 on success; remove the abort once TODO 1 & TODO 2 are done.
 */
static int launch_vecadd(const float *d_a, const float *d_b, float *d_c,
                         size_t n, int reps,
                         double *best_sec, double *median_sec) {
    (void)d_a;
    (void)d_b;
    (void)d_c;
    (void)n;
    (void)reps;
    (void)best_sec;
    (void)median_sec;
    fprintf(stderr, "TODO: implement vecadd_kernel and launch_vecadd in vecadd.cu\n");
    return 1;
}

/* ------------------------------ provided ------------------------------ */

int main(int argc, char **argv) {
    size_t n = (argc > 1) ? strtoull(argv[1], NULL, 10) : (1ULL << 26);
    int reps = (argc > 2) ? atoi(argv[2]) : 5;
    if (n == 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [N [REPS]]\n", argv[0]);
        return 2;
    }

    size_t nbytes = n * sizeof(float);
    float *h_a = (float *)malloc(nbytes);
    float *h_b = (float *)malloc(nbytes);
    float *h_c = (float *)calloc(n, sizeof(float));
    if (!h_a || !h_b || !h_c) {
        fprintf(stderr, "host malloc failed\n");
        return 1;
    }
    fill_lcg(h_a, n, 1u);
    fill_lcg(h_b, n, 2u);

    float *d_a = NULL, *d_b = NULL, *d_c = NULL;
    CUDA_CHECK(cudaMalloc(&d_a, nbytes));
    CUDA_CHECK(cudaMalloc(&d_b, nbytes));
    CUDA_CHECK(cudaMalloc(&d_c, nbytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_c, 0, nbytes));

    double best_sec = 0.0, median_sec = 0.0;
    if (launch_vecadd(d_a, d_b, d_c, n, reps, &best_sec, &median_sec) != 0) {
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        free(h_a); free(h_b); free(h_c);
        return 1;
    }

    CUDA_CHECK(cudaMemcpy(h_c, d_c, nbytes, cudaMemcpyDeviceToHost));

    double total_bytes = 3.0 * (double)nbytes;
    double gbps = total_bytes / best_sec / 1e9;
    printf("n=%zu reps=%d bytes=%.0f\n", n, reps, total_bytes);
    printf("variant=vecadd best=%.6e median=%.6e gbps=%.2f\n",
           best_sec, median_sec, gbps);

    const char *dump = getenv("VECADD_DUMP");
    if (dump && dump[0] == '1') {
        size_t limit = n < 4096 ? n : 4096;
        printf("# C %zu\n", limit);
        for (size_t i = 0; i < limit; i++) {
            printf("%.9g\n", h_c[i]);
        }
    }

    /* Silence unused helper warning until student uses insertion_sort. */
    (void)insertion_sort;

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
    return 0;
}
