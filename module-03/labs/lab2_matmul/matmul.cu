/*
 * Lab 2 — CUDA SGEMM Ladder vs. cuBLAS & H200 Roofline.            Tier 1.
 *
 * Goal: climb from naive global-memory SGEMM (AI = 0.25 FLOP/B) to shared-
 * memory tiled SGEMM (AI = T/4 = 8 FLOP/B at T=32), benchmark both against
 * cublasSgemm (FP32 pedantic, non-TF32), and place all variants on the H200
 * roofline.
 *
 * All matrices are M x K (A), K x N (B), M x N (C), row-major fp32 on device.
 * (This binary takes square N for simplicity, or M N K when 5 args passed.)
 *
 * Usage:   ./matmul [N [REPS [VARIANT]]]
 *          VARIANT in {naive, tiled, cublas, all}  (default: all)
 *          env MATMUL_DUMP=1 -> dump C as "# C N N" + rows (use small N!).
 *
 * Output (parsed by tests and bench.py — keep the format):
 *   n=<N> reps=<REPS> tile=32
 *   variant=<name> best=<sec> median=<sec> tflops=<TFLOP/s>
 */
#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n", __FILE__,  \
                    __LINE__, (int)st__);                                    \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static void fill_lcg(float *x, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (float)(s >> 8) / 16777216.0f - 0.5f; /* centered in [-0.5, 0.5) */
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

/* TODO 1 — Naive SGEMM: 1 thread per output element C[row * N + col].
 * Guard (row < N && col < N), accumulate in a float register `acc`, write once.
 */
__global__ void matmul_naive_kernel(const float *__restrict__ A,
                                    const float *__restrict__ B,
                                    float *__restrict__ C,
                                    int N) {
    (void)A; (void)B; (void)C; (void)N;
}

/* TODO 2 — Shared-memory tiled SGEMM (TILE x TILE = 32 x 32).
 * Loop over phases ph = 0 .. (N + TILE - 1) / TILE - 1:
 *   1. Collaboratively load As[ty][tx] and Bs[ty][tx] (0.0f if out of bounds).
 *   2. __syncthreads();
 *   3. Accumulate TILE multiply-adds from As and Bs into register `acc`.
 *   4. __syncthreads();
 * Write C[row * N + col] = acc if in bounds.
 */
__global__ void matmul_tiled_kernel(const float *__restrict__ A,
                                    const float *__restrict__ B,
                                    float *__restrict__ C,
                                    int N) {
    (void)A; (void)B; (void)C; (void)N;
}

/* Change these flags to 1 once you have implemented TODO 1 and TODO 2. */
#define IMPL_NAIVE 0
#define IMPL_TILED 0

/* ------------------------------ provided ------------------------------ */

static int run_cublas(cublasHandle_t handle, const float *d_A, const float *d_B,
                      float *d_C, int N) {
    /* Row-major C = A * B  <==>  Col-major C^T = B^T * A^T */
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N));
    return 0;
}

static int launch_variant(const char *variant, cublasHandle_t handle,
                          const float *d_A, const float *d_B, float *d_C, int N) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    if (strcmp(variant, "naive") == 0) {
        if (!IMPL_NAIVE) {
            fprintf(stderr, "TODO: implement matmul_naive_kernel and set IMPL_NAIVE=1\n");
            return 1;
        }
        matmul_naive_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    if (strcmp(variant, "tiled") == 0) {
        if (!IMPL_TILED) {
            fprintf(stderr, "TODO: implement matmul_tiled_kernel and set IMPL_TILED=1\n");
            return 1;
        }
        matmul_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    if (strcmp(variant, "cublas") == 0) {
        return run_cublas(handle, d_A, d_B, d_C, N);
    }
    fprintf(stderr, "unknown variant: %s\n", variant);
    return 2;
}

static int bench_one(const char *variant, cublasHandle_t handle,
                     const float *d_A, const float *d_B, float *d_C,
                     float *h_C, int N, int reps, int do_dump) {
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    /* 1 untimed warm-up */
    if (launch_variant(variant, handle, d_A, d_B, d_C, N) != 0) return 1;
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    double *times = (double *)malloc((size_t)reps * sizeof(double));
    for (int r = 0; r < reps; r++) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        if (launch_variant(variant, handle, d_A, d_B, d_C, N) != 0) return 1;
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times[r] = (double)ms * 1e-3;
    }
    insertion_sort(times, reps);
    double best = times[0];
    double median = times[reps / 2];
    double flops = 2.0 * (double)N * (double)N * (double)N;
    double tflops = flops / best / 1e12;
    printf("variant=%s best=%.6e median=%.6e tflops=%.3f\n",
           variant, best, median, tflops);

    if (do_dump) {
        CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)N * N * sizeof(float),
                              cudaMemcpyDeviceToHost));
        printf("# C %d %d\n", N, N);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%s%.7g", j ? " " : "", h_C[(size_t)i * N + j]);
            }
            putchar('\n');
        }
    }
    free(times);
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    return 0;
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 4096;
    int reps = (argc > 2) ? atoi(argv[2]) : 3;
    const char *which = (argc > 3) ? argv[3] : "all";
    if (N <= 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [N [REPS [naive|tiled|cublas|all]]]\n", argv[0]);
        return 2;
    }

    size_t elems = (size_t)N * (size_t)N;
    size_t nbytes = elems * sizeof(float);
    float *h_A = (float *)malloc(nbytes);
    float *h_B = (float *)malloc(nbytes);
    float *h_C = (float *)calloc(elems, sizeof(float));
    fill_lcg(h_A, elems, 1u);
    fill_lcg(h_B, elems, 2u);

    float *d_A = NULL, *d_B = NULL, *d_C = NULL;
    CUDA_CHECK(cudaMalloc(&d_A, nbytes));
    CUDA_CHECK(cudaMalloc(&d_B, nbytes));
    CUDA_CHECK(cudaMalloc(&d_C, nbytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, nbytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    /* Keep cuBLAS strictly on FP32 SIMT cores so the comparison is apples-to-apples. */
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

    int do_dump = (getenv("MATMUL_DUMP") && getenv("MATMUL_DUMP")[0] == '1');
    printf("n=%d reps=%d tile=%d\n", N, reps, TILE);

    int rc = 0;
    if (strcmp(which, "all") == 0) {
        const char *vs[3] = {"naive", "tiled", "cublas"};
        for (int i = 0; i < 3 && rc == 0; i++) {
            rc = bench_one(vs[i], handle, d_A, d_B, d_C, h_C, N, reps, do_dump);
        }
    } else {
        rc = bench_one(which, handle, d_A, d_B, d_C, h_C, N, reps, do_dump);
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
    return rc;
}
