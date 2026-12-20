/*
 * Lab 3 — Warp-Shuffled Softmax & LayerNorm.                       Tier 1.
 *
 * Goal: implement numerically stable row-wise Softmax and LayerNorm CUDA
 * kernels using register-level warp shuffle reductions (__shfl_down_sync)
 * and two-level block reductions, saturating HBM3e bandwidth on transformer
 * hidden sizes (e.g., rows=8192, D=4096).
 *
 * Usage:   ./softmax_ln [ROWS [D [REPS [VARIANT [SHIFT]]]]]
 *          VARIANT in {softmax, layernorm, all}  (default: all)
 *          SHIFT   float added to every input element (default: 0.0; tests
 *                  pass 80.0 to catch non-max-subtracted Softmax overflow!)
 *          env DUMP_OUT=1 -> print "# OUT ROWS D" + rows (use small sizes!).
 *
 * Output (parsed by tests and bench.py — keep the format):
 *   rows=<R> d=<D> reps=<REPS> shift=<SHIFT>
 *   variant=<name> best=<sec> median=<sec> gbps=<GB/s>
 * (Effective bytes = 2 * ROWS * D * sizeof(float): 1 read + 1 write.)
 */
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_THREADS 256
#define EPS 1e-5f

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err__));                              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static void fill_lcg(float *x, size_t n, unsigned seed, float shift) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 4.0f + shift;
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

/* TODO 1 — Warp-level max and sum reductions using __shfl_down_sync. */
__device__ __forceinline__ float warp_reduce_max(float val) {
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    return val;
}

/* TODO 2 — Safe row-wise Softmax kernel (1 block = 1 row of length D).
 * Subtract row maximum before expf() so SHIFT=80.0f never overflows to NaN!
 * Tip: 2-level reduction (thread-local stride loop -> warp_reduce -> 8-float
 * shared array -> warp 0 final shuffle -> broadcast via shared memory).
 */
__global__ void softmax_kernel(const float *__restrict__ x,
                               float *__restrict__ out,
                               int D) {
    (void)x; (void)out; (void)D;
}

/* TODO 3 — Row-wise LayerNorm kernel (1 block = 1 row of length D):
 *   mean = (1/D) * sum_j x[j]
 *   var  = (1/D) * sum_j (x[j] - mean)^2
 *   out[j] = gamma[j] * (x[j] - mean) * rsqrtf(var + eps) + beta[j]
 */
__global__ void layernorm_kernel(const float *__restrict__ x,
                                 const float *__restrict__ gamma,
                                 const float *__restrict__ beta,
                                 float *__restrict__ out,
                                 int D, float eps) {
    (void)x; (void)gamma; (void)beta; (void)out; (void)D; (void)eps;
}

/* Set to 1 once implemented. */
#define IMPL_SOFTMAX 0
#define IMPL_LAYERNORM 0

/* ------------------------------ provided ------------------------------ */

static int run_one(const char *variant, const float *d_x, const float *d_gamma,
                   const float *d_beta, float *d_out, float *h_out,
                   int rows, int D, int reps, int do_dump) {
    int is_sm = (strcmp(variant, "softmax") == 0);
    int is_ln = (strcmp(variant, "layernorm") == 0);
    if (!is_sm && !is_ln) {
        fprintf(stderr, "unknown variant: %s\n", variant);
        return 2;
    }
    if (is_sm && !IMPL_SOFTMAX) {
        fprintf(stderr, "TODO: implement softmax_kernel and set IMPL_SOFTMAX=1\n");
        return 1;
    }
    if (is_ln && !IMPL_LAYERNORM) {
        fprintf(stderr, "TODO: implement layernorm_kernel and set IMPL_LAYERNORM=1\n");
        return 1;
    }

    auto launch = [&]() {
        if (is_sm) {
            softmax_kernel<<<rows, BLOCK_THREADS>>>(d_x, d_out, D);
        } else {
            layernorm_kernel<<<rows, BLOCK_THREADS>>>(d_x, d_gamma, d_beta, d_out, D, EPS);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    /* 1 warm-up */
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
    double bytes = 2.0 * (double)rows * (double)D * sizeof(float);
    double gbps = bytes / best / 1e9;
    printf("variant=%s best=%.6e median=%.6e gbps=%.2f\n",
           variant, best, median, gbps);

    if (do_dump) {
        CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)rows * D * sizeof(float),
                              cudaMemcpyDeviceToHost));
        printf("# OUT %d %d\n", rows, D);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < D; c++) {
                printf("%s%.7g", c ? " " : "", h_out[(size_t)r * D + c]);
            }
            putchar('\n');
        }
    }
    free(times);
    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    return 0;
}

int main(int argc, char **argv) {
    int rows = (argc > 1) ? atoi(argv[1]) : 8192;
    int D = (argc > 2) ? atoi(argv[2]) : 4096;
    int reps = (argc > 3) ? atoi(argv[3]) : 5;
    const char *which = (argc > 4) ? argv[4] : "all";
    float shift = (argc > 5) ? (float)atof(argv[5]) : 0.0f;
    if (rows <= 0 || D <= 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [ROWS [D [REPS [softmax|layernorm|all [SHIFT]]]]]\n", argv[0]);
        return 2;
    }

    size_t elems = (size_t)rows * (size_t)D;
    float *h_x = (float *)malloc(elems * sizeof(float));
    float *h_out = (float *)calloc(elems, sizeof(float));
    float *h_gamma = (float *)malloc((size_t)D * sizeof(float));
    float *h_beta = (float *)malloc((size_t)D * sizeof(float));
    fill_lcg(h_x, elems, 1u, shift);
    fill_lcg(h_gamma, (size_t)D, 2u, 1.0f);
    fill_lcg(h_beta, (size_t)D, 3u, 0.0f);

    float *d_x = NULL, *d_out = NULL, *d_gamma = NULL, *d_beta = NULL;
    CUDA_CHECK(cudaMalloc(&d_x, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, (size_t)D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta, (size_t)D * sizeof(float), cudaMemcpyHostToDevice));

    int do_dump = (getenv("DUMP_OUT") && getenv("DUMP_OUT")[0] == '1');
    printf("rows=%d d=%d reps=%d shift=%.1f\n", rows, D, reps, shift);

    int rc = 0;
    if (strcmp(which, "all") == 0) {
        rc = run_one("softmax", d_x, d_gamma, d_beta, d_out, h_out, rows, D, reps, do_dump);
        if (rc == 0) {
            rc = run_one("layernorm", d_x, d_gamma, d_beta, d_out, h_out, rows, D, reps, do_dump);
        }
    } else {
        rc = run_one(which, d_x, d_gamma, d_beta, d_out, h_out, rows, D, reps, do_dump);
    }

    (void)warp_reduce_max;
    (void)warp_reduce_sum;

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_gamma)); CUDA_CHECK(cudaFree(d_beta));
    free(h_x); free(h_out); free(h_gamma); free(h_beta);
    return rc;
}
