/*
 * Lab 4 — Fused Bias + GELU + LayerNorm in CUDA.      Tier 2 consolidation.
 *
 * Goal: eliminate two full intermediate HBM3e tensor round trips by fusing
 *     out = LayerNorm(GELU_tanh(x + bias), gamma, beta, eps=1e-5)
 * into a single CUDA kernel and proving the memory-traffic win over the
 * provided unfused 3-kernel baseline.
 *
 * GELU (tanh approximation, matching torch.nn.functional.gelu(..., approximate='tanh')):
 *   gelu(u) = 0.5f * u * (1.0f + tanhf(0.7978845608f * (u + 0.044715f * u * u * u)))
 *
 * Usage:   ./fused_ops [ROWS [D [REPS [unfused|fused|all]]]]
 *          defaults: ROWS=16384, D=4096, REPS=5, VARIANT=all
 *          env DUMP_OUT=1 -> print "# OUT ROWS D" + rows (use small sizes!).
 *
 * Output (parsed by tests and bench.py — keep the format):
 *   rows=<R> d=<D> reps=<REPS>
 *   variant=<unfused|fused> best=<sec> median=<sec> gbps=<effective_2pass_GB/s>
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS 1e-5f
#define SQRT_2_OVER_PI 0.7978845608028654f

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
        x[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f + shift;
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

/* --------------------- provided unfused 3-kernel baseline -------------- */

__device__ __forceinline__ float gelu_tanh(float u) {
    float c = u + 0.044715f * u * u * u;
    return 0.5f * u * (1.0f + tanhf(SQRT_2_OVER_PI * c));
}

__global__ void unfused_bias_kernel(const float *__restrict__ x,
                                    const float *__restrict__ b,
                                    float *__restrict__ y,
                                    int rows, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * (size_t)D;
    for (size_t i = idx; i < total; i += (size_t)gridDim.x * blockDim.x) {
        y[i] = x[i] + b[i % (size_t)D];
    }
}

__global__ void unfused_gelu_kernel(const float *__restrict__ y,
                                    float *__restrict__ z,
                                    size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = idx; i < total; i += (size_t)gridDim.x * blockDim.x) {
        z[i] = gelu_tanh(y[i]);
    }
}

__device__ __forceinline__ float ref_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void unfused_ln_kernel(const float *__restrict__ z,
                                  const float *__restrict__ gamma,
                                  const float *__restrict__ beta,
                                  float *__restrict__ out,
                                  int D, float eps) {
    int row = blockIdx.x;
    const float *zr = z + (size_t)row * D;
    float *orow = out + (size_t)row * D;
    __shared__ float smem[8];

    float sum = 0.0f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) sum += zr[j];
    sum = ref_warp_sum(sum);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        w = ref_warp_sum(w);
        if (threadIdx.x == 0) smem[0] = w / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float var_sum = 0.0f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float d = zr[j] - mean;
        var_sum += d * d;
    }
    var_sum = ref_warp_sum(var_sum);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = var_sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        w = ref_warp_sum(w);
        if (threadIdx.x == 0) smem[0] = rsqrtf(w / (float)D + eps);
    }
    __syncthreads();
    float rstd = smem[0];

    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        orow[j] = gamma[j] * (zr[j] - mean) * rstd + beta[j];
    }
}

/* ------------------------------ your part ----------------------------- */

/* TODO (Tier 2) — Design and launch your fused Bias + GELU + LayerNorm
 * kernel from scratch.
 *
 * Requirements:
 *   - Must read `d_x` from HBM ONLY ONCE per row (stage GELU(x + b) in
 *     registers or dynamic shared memory — note D <= 4096 floats = 16 KiB,
 *     easily fitting inside H200's 228 KiB/SM shared memory!).
 *   - Must compute exact LayerNorm with eps = EPS and write `d_out` once.
 *   - Must work for arbitrary D (including non-multiples of 32 like 127).
 *   - Return 0 on success once implemented.
 */
static int launch_fused(const float *d_x, const float *d_b,
                        const float *d_gamma, const float *d_beta,
                        float *d_out, int rows, int D) {
    (void)d_x; (void)d_b; (void)d_gamma; (void)d_beta;
    (void)d_out; (void)rows; (void)D;
    fprintf(stderr, "TODO: implement fused Bias+GELU+LayerNorm kernel in launch_fused()\n");
    return 1;
}

/* ------------------------------ provided ------------------------------ */

static int launch_unfused(const float *d_x, const float *d_b,
                          const float *d_gamma, const float *d_beta,
                          float *d_tmp1, float *d_tmp2, float *d_out,
                          int rows, int D) {
    size_t total = (size_t)rows * (size_t)D;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    unfused_bias_kernel<<<blocks, threads>>>(d_x, d_b, d_tmp1, rows, D);
    unfused_gelu_kernel<<<blocks, threads>>>(d_tmp1, d_tmp2, total);
    unfused_ln_kernel<<<rows, 256>>>(d_tmp2, d_gamma, d_beta, d_out, D, EPS);
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int bench_one(const char *variant, const float *d_x, const float *d_b,
                     const float *d_gamma, const float *d_beta,
                     float *d_tmp1, float *d_tmp2, float *d_out, float *h_out,
                     int rows, int D, int reps, int do_dump) {
    int is_fused = (strcmp(variant, "fused") == 0);
    int is_unfused = (strcmp(variant, "unfused") == 0);
    if (!is_fused && !is_unfused) {
        fprintf(stderr, "unknown variant: %s\n", variant);
        return 2;
    }
    auto run = [&]() -> int {
        return is_fused
                   ? launch_fused(d_x, d_b, d_gamma, d_beta, d_out, rows, D)
                   : launch_unfused(d_x, d_b, d_gamma, d_beta, d_tmp1, d_tmp2, d_out, rows, D);
    };

    if (run() != 0) return 1;
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));
    double *times = (double *)malloc((size_t)reps * sizeof(double));
    for (int r = 0; r < reps; r++) {
        CUDA_CHECK(cudaEventRecord(ev_s));
        if (run() != 0) return 1;
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
        times[r] = (double)ms * 1e-3;
    }
    insertion_sort(times, reps);
    double best = times[0], median = times[reps / 2];
    double eff_bytes = 2.0 * (double)rows * (double)D * sizeof(float);
    double gbps = eff_bytes / best / 1e9;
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
    int rows = (argc > 1) ? atoi(argv[1]) : 16384;
    int D = (argc > 2) ? atoi(argv[2]) : 4096;
    int reps = (argc > 3) ? atoi(argv[3]) : 5;
    const char *which = (argc > 4) ? argv[4] : "all";
    if (rows <= 0 || D <= 0 || reps <= 0) {
        fprintf(stderr, "usage: %s [ROWS [D [REPS [unfused|fused|all]]]]\n", argv[0]);
        return 2;
    }

    size_t elems = (size_t)rows * (size_t)D;
    float *h_x = (float *)malloc(elems * sizeof(float));
    float *h_out = (float *)calloc(elems, sizeof(float));
    float *h_b = (float *)malloc((size_t)D * sizeof(float));
    float *h_g = (float *)malloc((size_t)D * sizeof(float));
    float *h_beta = (float *)malloc((size_t)D * sizeof(float));
    fill_lcg(h_x, elems, 1u, 0.0f);
    fill_lcg(h_b, (size_t)D, 2u, 0.0f);
    fill_lcg(h_g, (size_t)D, 3u, 1.0f);
    fill_lcg(h_beta, (size_t)D, 4u, 0.0f);

    float *d_x, *d_b, *d_g, *d_beta, *d_tmp1, *d_tmp2, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp1, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp2, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, (size_t)D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g, (size_t)D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta, (size_t)D * sizeof(float), cudaMemcpyHostToDevice));

    int do_dump = (getenv("DUMP_OUT") && getenv("DUMP_OUT")[0] == '1');
    printf("rows=%d d=%d reps=%d\n", rows, D, reps);

    int rc = 0;
    if (strcmp(which, "all") == 0) {
        rc = bench_one("unfused", d_x, d_b, d_g, d_beta, d_tmp1, d_tmp2, d_out, h_out, rows, D, reps, do_dump);
        if (rc == 0) {
            rc = bench_one("fused", d_x, d_b, d_g, d_beta, d_tmp1, d_tmp2, d_out, h_out, rows, D, reps, do_dump);
        }
    } else {
        rc = bench_one(which, d_x, d_b, d_g, d_beta, d_tmp1, d_tmp2, d_out, h_out, rows, D, reps, do_dump);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_tmp1)); CUDA_CHECK(cudaFree(d_tmp2));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_beta));
    free(h_x); free(h_out); free(h_b); free(h_g); free(h_beta);
    return rc;
}
