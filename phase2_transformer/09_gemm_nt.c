// ============================================================
// Transformer Step 9: GEMM with B transposed (C = A × B^T)
//
// C[M,N] = A[M,K] × B[N,K]^T
// i.e., C[i,j] = sum_k A[i,k] * B[j,k]
//
// This is the core operation in attention: scores = Q × K^T / scale
// Using a dedicated kernel avoids an explicit transpose of K.
//
// Variants:
//   naive     — direct global memory (baseline)
//   tiled     — local memory tiling for B^T access pattern
//   tiled_vec4— float4 vectorization
//
// Usage:
//   ./09_gemm_nt [M] [N] [K]
//   ./09_gemm_nt 64 64 64      # typical attention score shape
//   ./09_gemm_nt 512 512 512   # larger benchmark
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "transformer.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// ============================================================
// Kernel: naive — one thread per output element
// ============================================================
static const char *K_GEMM_NT_NAIVE = "\n"
"__kernel void gemm_nt_naive(__global const float *A,              \n"
"                            __global const float *B,              \n"
"                            __global float *C,                    \n"
"                            const int M, const int N,             \n"
"                            const int K, const float scale) {     \n"
"    int i = get_global_id(0);  // row of A                       \n"
"    int j = get_global_id(1);  // row of B (column of B^T)       \n"
"    if (i >= M || j >= N) return;                                 \n"
"    float sum = 0.0f;                                             \n"
"    for (int k = 0; k < K; k++)                                   \n"
"        sum += A[i * K + k] * B[j * K + k];                     \n"
"    C[i * N + j] = sum * scale;                                   \n"
"}                                                                 \n";

// ============================================================
// Kernel: tiled — cooperative load of A rows and B rows
//
// Key insight: B^T means B is accessed by row (good coalescing),
// but A[i,k] and B[j,k] access different rows for the same k.
// We tile along K: load blocks of columns from A and B.
//
// Workgroup: TILE_M × TILE_N
// Local memory: tileA[TILE_M][TILE_K], tileB[TILE_N][TILE_K]
// Each thread loads 1 element from A and 1 from B per tile.
// ============================================================
static const char *K_GEMM_NT_TILED = "\n"
"__kernel void gemm_nt_tiled(__global const float *A,              \n"
"                            __global const float *B,              \n"
"                            __global float *C,                    \n"
"                            const int M, const int N,             \n"
"                            const int K, const float scale) {     \n"
"    int i = get_global_id(0);                                     \n"
"    int j = get_global_id(1);                                     \n"
"    if (i >= M || j >= N) return;                                 \n"
"                                                                  \n"
"    __local float tileA[TILE_M][TILE_K];                          \n"
"    __local float tileB[TILE_K][TILE_N];                          \n"
"                                                                  \n"
"    int li = get_local_id(0);                                     \n"
"    int lj = get_local_id(1);                                     \n"
"                                                                  \n"
"    float sum = 0.0f;                                             \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n"
"                                                                  \n"
"    for (int t = 0; t < numTiles; t++) {                          \n"
"        int kBase = t * TILE_K;                                   \n"
"                                                                  \n"
"        // Load A tile: A[i, kBase + lj]                          \n"
"        if (li < TILE_M && lj < TILE_K) {                         \n"
"            int k = kBase + lj;                                    \n"
"            tileA[li][lj] = (i < M && k < K) ? A[i * K + k] : 0.0f;\n"
"        }                                                         \n"
"                                                                  \n"
"        // Load B tile: B[j, kBase + li] (B^T access)             \n"
"        // Note: we load B[j, k] where k = kBase+li              \n"
"        if (li < TILE_K && lj < TILE_N) {                         \n"
"            int k = kBase + li;                                    \n"
"            tileB[li][lj] = (j < N && k < K) ? B[j * K + k] : 0.0f;\n"
"        }                                                         \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"                                                                  \n"
"        // MAC: sum += A[i, kBase+k] * B[j, kBase+k]             \n"
"        for (int k = 0; k < TILE_K; k++)                          \n"
"            sum += tileA[li][k] * tileB[k][lj];                  \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"    }                                                             \n"
"    C[i * N + j] = sum * scale;                                   \n"
"}                                                                 \n";

// ============================================================
// Kernel: tiled + float4 — each thread computes 4 columns of C
// Workgroup: TILE_M × (TILE_N/4)
// Loads B as float4, uses float4 MAC
// ============================================================
static const char *K_GEMM_NT_V4 = "\n"
"__kernel void gemm_nt_v4(__global const float *A,                 \n"
"                         __global const float *B,                 \n"
"                         __global float *C,                       \n"
"                         const int M, const int N,                \n"
"                         const int K, const float scale) {        \n"
"    int i = get_global_id(0);                                     \n"
"    int j4 = get_global_id(1);                                    \n"
"    int j = j4 * 4;                                               \n"
"    if (i >= M || j >= N) return;                                 \n"
"                                                                  \n"
"    __local float tileA[TILE_M][TILE_K];                          \n"
"    __local float tileB[TILE_K][TILE_N];                          \n"
"                                                                  \n"
"    int li = get_local_id(0);                                     \n"
"    int lj = get_local_id(1);                                     \n"
"                                                                  \n"
"    float4 sum = (float4)(0.0f);                                  \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n"
"                                                                  \n"
"    for (int t = 0; t < numTiles; t++) {                          \n"
"        int kBase = t * TILE_K;                                   \n"
"                                                                  \n"
"        // Each thread loads 4 elements from A (along K)          \n"
"        int kA = kBase + lj * 4;                                   \n"
"        for (int x = 0; x < 4 && (kA + x) < K; x++)              \n"
"            tileA[li][lj * 4 + x] =                               \n"
"                (i < M) ? A[i * K + (kA + x)] : 0.0f;            \n"
"                                                                  \n"
"        // Each thread loads 1 element from B (along K),          \n"
"        // 4 adjacent columns (float4)                            \n"
"        int kB = kBase + li;                                       \n"
"        if (kB < K && li < TILE_K) {                              \n"
"            tileB[li][lj * 4 + 0] = (j+0 < N) ? B[(j+0) * K + kB] : 0.0f;\n"
"            tileB[li][lj * 4 + 1] = (j+1 < N) ? B[(j+1) * K + kB] : 0.0f;\n"
"            tileB[li][lj * 4 + 2] = (j+2 < N) ? B[(j+2) * K + kB] : 0.0f;\n"
"            tileB[li][lj * 4 + 3] = (j+3 < N) ? B[(j+3) * K + kB] : 0.0f;\n"
"        }                                                         \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"                                                                  \n"
"        for (int k = 0; k < TILE_K; k++) {                        \n"
"            float a = tileA[li][k];                               \n"
"            sum.x += a * tileB[k][lj * 4 + 0];                   \n"
"            sum.y += a * tileB[k][lj * 4 + 1];                   \n"
"            sum.z += a * tileB[k][lj * 4 + 2];                   \n"
"            sum.w += a * tileB[k][lj * 4 + 3];                   \n"
"        }                                                         \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"    }                                                             \n"
"                                                                  \n"
"    int idx = i * N + j;                                          \n"
"    if (j + 0 < N) C[idx + 0] = sum.x * scale;                    \n"
"    if (j + 1 < N) C[idx + 1] = sum.y * scale;                    \n"
"    if (j + 2 < N) C[idx + 2] = sum.z * scale;                    \n"
"    if (j + 3 < N) C[idx + 3] = sum.w * scale;                    \n"
"}                                                                 \n";

// ============================================================
// CPU reference
// ============================================================
static void gemm_nt_cpu(const float *A, const float *B, float *C,
                         int M, int N, int K, float scale) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * K + k] * B[j * K + k];
            C[i * N + j] = sum * scale;
        }
    }
}

// ============================================================
// OpenCL helpers
// ============================================================
static cl_context ctx;
static cl_command_queue queue;
static cl_device_id dev;

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    queue = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");
}

static cl_program build_prog(const char *src, const char *opts) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz + 1);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz] = 0;
        fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }
    return p;
}

static double run_kernel_2d(const char *src, const char *name,
                             const char *opts, cl_kernel *out_k) {
    // Build and return kernel; timing is done by caller
    (void)out_k;
    cl_program prog = build_prog(src, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, name, &err);
    CHECK_CL(err, "k");
    return 0.0;  // simplified
}

// ============================================================
// Benchmark a GEMM NT kernel variant
// ============================================================
static double bench_gemm_nt(const char *src, const char *name, const char *opts,
                             cl_mem A, cl_mem B, cl_mem C,
                             int M, int N, int K, float scale,
                             size_t wg_x, size_t wg_y,
                             int warmup, int iters) {
    cl_program prog = build_prog(src, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, name, &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "a5");
    CHECK_CL(clSetKernelArg(k, 6, sizeof(float), &scale), "a6");

    size_t g[2] = {align_up(M, wg_x), align_up(N, wg_y)};
    size_t l[2] = {wg_x, wg_y};

    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    double total_ms = 0.0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
        clFinish(queue);

        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        total_ms += (e - s) / 1e6;
        clReleaseEvent(evt);
    }

    clReleaseKernel(k);
    clReleaseProgram(prog);
    return total_ms / iters;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int M = 64, N = 64, K = 64;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);

    // Ensure N multiple of 4 for vec4 variants
    int N_align = ((N + 3) / 4) * 4;
    float scale = 1.0f / sqrtf((float)K);  // typical attention scaling

    printf("=== GEMM NT: C[%d,%d] = A[%d,%d] × B[%d,%d]^T ===\n", M, N_align, M, K, N_align, K);
    printf("Scale: 1/sqrt(%d) = %.4f\n", K, scale);
    printf("FLOPs: %.2f GFLOP\n\n", 2.0 * M * N_align * K / 1e9);

    // Allocate
    float *A = rand_float_array(M * K);
    float *B = rand_float_array(N_align * K);  // B stored as [N, K]
    float *C_cpu = malloc(M * N_align * sizeof(float));
    float *C_gpu = malloc(M * N_align * sizeof(float));

    gemm_nt_cpu(A, B, C_cpu, M, N_align, K, scale);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    cl_uint cu;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dname, cu);

    // GPU buffers
    cl_int err;
    cl_mem d_A = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  M * K * sizeof(float), NULL, &err);
    cl_mem d_B = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  N_align * K * sizeof(float), NULL, &err);
    cl_mem d_C = clCreateBuffer(ctx, CL_MEM_READ_WRITE, M * N_align * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(queue, d_A, CL_TRUE, 0, M * K * sizeof(float), A, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_B, CL_TRUE, 0, N_align * K * sizeof(float), B, 0, NULL, NULL);

    // ============================================================
    // Compare: naive vs tiled vs tiled+vec4
    // ============================================================
    printf("  %-18s %10s %10s %10s\n", "Kernel", "Time(us)", "GFLOPS", "vs naive");
    printf("  %-18s %10s %10s %10s\n", "──────", "───────", "──────", "────────");

    double ms_naive = bench_gemm_nt(K_GEMM_NT_NAIVE, "gemm_nt_naive", "",
                                     d_A, d_B, d_C, M, N_align, K, scale,
                                     16, 16, 3, 5);
    double gflops_naive = 2.0 * M * N_align * K / (ms_naive / 1000.0) / 1e9;
    printf("  %-18s %9.0fus %9.1f %9s\n", "naive", ms_naive * 1000, gflops_naive, "1.00x");

    double ms_tiled = bench_gemm_nt(K_GEMM_NT_TILED, "gemm_nt_tiled",
                                     "-DTILE_M=16 -DTILE_K=16 -DTILE_N=16",
                                     d_A, d_B, d_C, M, N_align, K, scale,
                                     16, 16, 3, 5);
    double gflops_tiled = 2.0 * M * N_align * K / (ms_tiled / 1000.0) / 1e9;
    printf("  %-18s %9.0fus %9.1f %8.2fx\n", "tiled", ms_tiled * 1000, gflops_tiled, ms_naive / ms_tiled);

    double ms_v4 = bench_gemm_nt(K_GEMM_NT_V4, "gemm_nt_v4",
                                  "-DTILE_M=16 -DTILE_K=16 -DTILE_N=16",
                                  d_A, d_B, d_C, M, N_align, K, scale,
                                  16, 4, 3, 5);
    double gflops_v4 = 2.0 * M * N_align * K / (ms_v4 / 1000.0) / 1e9;
    printf("  %-18s %9.0fus %9.1f %8.2fx\n", "tiled+vec4", ms_v4 * 1000, gflops_v4, ms_naive / ms_v4);

    // Verify
    clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, M * N_align * sizeof(float), C_gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(C_cpu, C_gpu, M * N_align, &max_err, &err_cnt);
    printf("\n  Verification: max_err=%.6f, errors(>1e-3)=%d  %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Tile size auto-tune
    // ============================================================
    printf("\n=== Auto-tune: Tile Size (M=%d,N=%d,K=%d) ===\n\n", M, N_align, K);
    printf("  %-14s %10s %10s\n", "Config", "Time(us)", "GFLOPS");
    printf("  %-14s %10s %10s\n", "──────", "───────", "──────");

    struct { int tile_m; int tile_k; int tile_n; size_t wx; size_t wy; } configs[] = {
        {8,  8,  8,  8,  8},
        {16, 16, 16, 16, 16},
        {32, 16, 32, 16, 32},
        {32, 32, 32, 16, 32},
        {16, 32, 16, 16, 16},
        {0, 0, 0, 0, 0},
    };

    double best_ms = 1e9;
    char best_cfg[64] = "";

    for (int i = 0; configs[i].tile_m > 0; i++) {
        int tm = configs[i].tile_m, tk = configs[i].tile_k, tn = configs[i].tile_n;
        char opts[128];
        snprintf(opts, sizeof(opts),
                 "-DTILE_M=%d -DTILE_K=%d -DTILE_N=%d", tm, tk, tn);

        double ms = bench_gemm_nt(K_GEMM_NT_TILED, "gemm_nt_tiled", opts,
                                   d_A, d_B, d_C, M, N_align, K, scale,
                                   configs[i].wx, configs[i].wy, 2, 3);
        double gf = 2.0 * M * N_align * K / (ms / 1000.0) / 1e9;

        char label[32];
        snprintf(label, sizeof(label), "tile=%dx%dx%d", tm, tk, tn);
        printf("  %-14s %9.0fus %9.1f", label, ms * 1000, gf);
        if (ms < best_ms) {
            best_ms = ms;
            snprintf(best_cfg, sizeof(best_cfg), "%s", label);
            printf("  < best");
        }
        printf("\n");
    }
    printf("\n  Best: %s (%.0f us, %.1f GFLOPS)\n", best_cfg, best_ms * 1000,
           2.0 * M * N_align * K / (best_ms / 1000.0) / 1e9);

    // ============================================================
    // Shape sweep: typical attention score shapes
    // ============================================================
    printf("\n=== Shape Sweep (typical attention patterns) ===\n\n");
    printf("  %-6s %-6s %-6s %10s %10s\n", "M", "N", "K", "Time(us)", "GFLOPS");
    printf("  %-6s %-6s %-6s %10s %10s\n", "──", "──", "──", "───────", "──────");

    struct { int m; int n; int k; const char *desc; } shapes[] = {
        {16,  16,  64,  "tiny attn"},
        {32,  32,  64,  "small attn"},
        {64,  64,  64,  "medium attn (1 head)"},
        {128, 128, 64,  "large seq attn"},
        {64,  64,  512, "full d_model QK^T"},
        {0, 0, 0, NULL},
    };

    for (int i = 0; shapes[i].desc; i++) {
        int sm = shapes[i].m, sn = ((shapes[i].n + 3) / 4) * 4, sk = shapes[i].k;
        float scl = 1.0f / sqrtf((float)sk);

        float *tA = rand_float_array(sm * sk);
        float *tB = rand_float_array(sn * sk);

        cl_mem td_A = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sm * sk * sizeof(float), NULL, &err);
        cl_mem td_B = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sn * sk * sizeof(float), NULL, &err);
        cl_mem td_C = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sm * sn * sizeof(float), NULL, &err);

        clEnqueueWriteBuffer(queue, td_A, CL_TRUE, 0, sm * sk * sizeof(float), tA, 0, NULL, NULL);
        clEnqueueWriteBuffer(queue, td_B, CL_TRUE, 0, sn * sk * sizeof(float), tB, 0, NULL, NULL);

        double ms = bench_gemm_nt(K_GEMM_NT_TILED, "gemm_nt_tiled",
                                   "-DTILE_M=16 -DTILE_K=16 -DTILE_N=16",
                                   td_A, td_B, td_C, sm, sn, sk, scl,
                                   16, 16, 2, 3);
        double gf = 2.0 * sm * sn * sk / (ms / 1000.0) / 1e9;

        printf("  %-6d %-6d %-6d %9.0fus %9.1f  (%s)\n",
               sm, sn, sk, ms * 1000, gf, shapes[i].desc);

        clReleaseMemObject(td_A); clReleaseMemObject(td_B); clReleaseMemObject(td_C);
        free(tA); free(tB);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"gemm_nt\",\"M\":%d,\"N\":%d,\"K\":%d,"
           "\"best_tiled_us\":%.0f,\"best_gflops\":%.1f}\n",
           M, N_align, K, best_ms * 1000,
           2.0 * M * N_align * K / (best_ms / 1000.0) / 1e9);

    // Cleanup
    clReleaseMemObject(d_A); clReleaseMemObject(d_B); clReleaseMemObject(d_C);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(A); free(B); free(C_cpu); free(C_gpu);

    return (err_cnt == 0) ? 0 : 1;
}
