/*
 * Diagnose exercise — transpose_slow.
 *
 * Out-of-place fp32 square matrix transpose: out[j * N + i] = in[i * N + j].
 * Correct (passes every test in test_correctness.py), yet dramatically slower
 * than the provided coalesced copy baseline on our H200.
 *
 * Read symptom.md and fill findings.md BEFORE modifying this file.
 *
 * Usage:   ./transpose [N [REPS [copy|transpose|all]]]
 *          defaults: N=8192, REPS=10, VARIANT=all
 *          env DUMP_OUT=1 -> print "# OUT N N" + rows (use small N!).
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TILE 32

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

/* Reference coalesced copy baseline (same 2 * N^2 * 4 bytes of HBM traffic). */
__global__ void copy_kernel(const float *__restrict__ in,
                            float *__restrict__ out, int N) {
    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    if (row < N && col < N) {
        out[(size_t)row * N + col] = in[(size_t)row * N + col];
    }
}

/* Shipped transpose kernel — numerically exact, unexpectedly slow. */
__global__ void transpose_kernel(const float *__restrict__ in,
                                 float *__restrict__ out, int N) {
    __shared__ float tile[TILE][TILE];

    int in_col = blockIdx.x * TILE + threadIdx.x;
    int in_row = blockIdx.y * TILE + threadIdx.y;

    if (in_row < N && in_col < N) {
        tile[threadIdx.y][threadIdx.x] = in[(size_t)in_row * N + in_col];
    }
    __syncthreads();

    int out_row = blockIdx.x * TILE + threadIdx.x;
    int out_col = blockIdx.y * TILE + threadIdx.y;
    if (out_row < N && out_col < N) {
        out[(size_t)out_row * N + out_col] = tile[threadIdx.y][threadIdx.x];
    }
}

static void run_variant(const char *variant, const float *d_in, float *d_out,
                        float *h_out, int N, int reps, int do_dump) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    int is_copy = (strcmp(variant, "copy") == 0);

    auto launch = [&]() {
        if (is_copy) {
            copy_kernel<<<grid, block>>>(d_in, d_out, N);
        } else {
            transpose_kernel<<<grid, block>>>(d_in, d_out, N);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    /* 2 warm-ups */
    launch();
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));
    double *times = (double *)malloc((size_t)reps * sizeof(double));
    for (int r = 0; r < reps; r++) {
        CUDA_CHECK(cudaEventRecord(ev_s));
        launch();
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
        times[r] = (double)ms * 1e-3;
    }
    insertion_sort(times, reps);
    double best = times[0], median = times[reps / 2];
    double bytes = 2.0 * (double)N * (double)N * sizeof(float);
    double gbps = bytes / best / 1e9;
    printf("variant=%s best=%.6e median=%.6e gbps=%.2f\n",
           variant, best, median, gbps);

    if (do_dump) {
        CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)N * N * sizeof(float),
                              cudaMemcpyDeviceToHost));
        printf("# OUT %d %d\n", N, N);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%s%.9g", j ? " " : "", h_out[(size_t)i * N + j]);
            }
            putchar('\n');
        }
    }
    free(times);
    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 8192;
    int reps = (argc > 2) ? atoi(argv[2]) : 10;
    const char *which = (argc > 3) ? argv[3] : "all";
    if (N <= 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [N [REPS [copy|transpose|all]]]\n", argv[0]);
        return 2;
    }

    size_t elems = (size_t)N * (size_t)N;
    size_t nbytes = elems * sizeof(float);
    float *h_in = (float *)malloc(nbytes);
    float *h_out = (float *)calloc(elems, sizeof(float));
    fill_lcg(h_in, elems, 1u);

    float *d_in = NULL, *d_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_in, nbytes));
    CUDA_CHECK(cudaMalloc(&d_out, nbytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, nbytes, cudaMemcpyHostToDevice));

    int do_dump = (getenv("DUMP_OUT") && getenv("DUMP_OUT")[0] == '1');
    printf("n=%d reps=%d tile=%d\n", N, reps, TILE);

    if (strcmp(which, "all") == 0) {
        run_variant("copy", d_in, d_out, h_out, N, reps, do_dump);
        run_variant("transpose", d_in, d_out, h_out, N, reps, do_dump);
    } else {
        run_variant(which, d_in, d_out, h_out, N, reps, do_dump);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out);
    return 0;
}
