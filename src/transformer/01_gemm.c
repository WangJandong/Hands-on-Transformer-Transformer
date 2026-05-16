// ============================================================
// Transformer Step 1: GEMM (General Matrix Multiply)
//
// C[M,N] = A[M,K] × B[K,N]   (row-major layout)
//
// Three kernel variants with increasing optimization:
//   1. naive    — direct global memory access, baseline
//   2. tiled    — local memory tiling to reduce global reads
//   3. tiled_v4 — tiling + float4 vectorized loads/compute/store
//
// Plus auto-tuning: sweep tile size & workgroup configs
// on the Adreno 830 to find the optimal combination.
//
// Usage:
//   ./01_gemm [M] [N] [K]
//   ./01_gemm 512 512 512    # default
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
// Kernel Sources
// ============================================================

// --- Naive: every thread reads directly from global memory ---
// Each element of A is read N times, each element of B is read M times.
// Memory: 2*M*N*K floats read from global (!!)
static const char *K_GEMM_NAIVE = "\n"
"__kernel void gemm_naive(__global const float *A,                 \n"
"                         __global const float *B,                 \n"
"                         __global float *C,                       \n"
"                         const int M, const int N, const int K) { \n"
"    int row = get_global_id(0);                                   \n"
"    int col = get_global_id(1);                                   \n"
"    if (row >= M || col >= N) return;                             \n"
"    float sum = 0.0f;                                             \n"
"    for (int k = 0; k < K; k++)                                   \n"
"        sum += A[row * K + k] * B[k * N + col];                  \n"
"    C[row * N + col] = sum;                                       \n"
"}                                                                 \n";

// --- Tiled: cooperative load into local memory ---
// Each global element is read only once per tile reuse.
// Workgroup = TILE_X × TILE_Y, each thread loads 1 element of A and B per tile.
// TILE_K is compiled as a constant for loop unrolling.
static const char *K_GEMM_TILED = "\n"
"__kernel void gemm_tiled(__global const float *A,                 \n"
"                         __global const float *B,                 \n"
"                         __global float *C,                       \n"
"                         const int M, const int N, const int K) { \n"
"    int row = get_global_id(0);                                   \n"
"    int col = get_global_id(1);                                   \n"
"    if (row >= M || col >= N) return;                             \n"
"                                                                  \n"
"    __local float tileA[TILE_Y][TILE_K];                          \n"
"    __local float tileB[TILE_K][TILE_X];                          \n"
"                                                                  \n"
"    int localRow = get_local_id(0);                               \n"
"    int localCol = get_local_id(1);                               \n"
"                                                                  \n"
"    float sum = 0.0f;                                             \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n"
"                                                                  \n"
"    // Each thread loads one element from A and one from B         \n"
"    // into local memory per tile                                  \n"
"    for (int t = 0; t < numTiles; t++) {                          \n"
"        int kBase = t * TILE_K;                                   \n"
"        int kOffA = kBase + localCol;                              \n"
"        int kOffB = kBase + localRow;                              \n"
"                                                                  \n"
"        // Load A tile (with bounds check for partial tiles)      \n"
"        if (row < M && kOffA < K)                                 \n"
"            tileA[localRow][localCol] = A[row * K + kOffA];      \n"
"        else                                                      \n"
"            tileA[localRow][localCol] = 0.0f;                    \n"
"                                                                  \n"
"        // Load B tile                                            \n"
"        if (kOffB < K && col < N)                                 \n"
"            tileB[localRow][localCol] = B[kOffB * N + col];      \n"
"        else                                                      \n"
"            tileB[localRow][localCol] = 0.0f;                    \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"                                                                  \n"
"        // MAC from local memory                                  \n"
"        for (int k = 0; k < TILE_K; k++)                          \n"
"            sum += tileA[localRow][k] * tileB[k][localCol];      \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"    }                                                             \n"
"    C[row * N + col] = sum;                                       \n"
"}                                                                 \n";

// --- Tiled + float4: each thread computes 4 columns ---
// Workgroup = TILE_Y × (TILE_X/4). N must be a multiple of 4.
// Loads B as float4, accumulates float4 dot products.
static const char *K_GEMM_TILED_V4 = "\n"
"__kernel void gemm_tiled_v4(__global const float *A,              \n"
"                            __global const float *B,              \n"
"                            __global float *C,                    \n"
"                            const int M, const int N, const int K) {\n"
"    int row = get_global_id(0);                                   \n"
"    int col4 = get_global_id(1);   // column index / 4            \n"
"    int col = col4 * 4;                                           \n"
"    if (row >= M || col >= N) return;                             \n"
"                                                                  \n"
"    __local float tileA[TILE_Y][TILE_K];                          \n"
"    __local float tileB[TILE_K][TILE_X];                          \n"
"                                                                  \n"
"    int localRow = get_local_id(0);                               \n"
"    int localCol = get_local_id(1);                               \n"
"    int wgCols = TILE_X / 4;  // workgroup width in threads       \n"
"                                                                  \n"
"    float4 sum = (float4)(0.0f);                                  \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n"
"                                                                  \n"
"    for (int t = 0; t < numTiles; t++) {                          \n"
"        int kBase = t * TILE_K;                                   \n"
"                                                                  \n"
"        // Each thread loads 4 elements of A (along K dimension)  \n"
"        // and 4x4=16 is handled by having TILE_Y rows and wgCols cols\n"
"        int kOffA = kBase + localCol * 4;                          \n"
"        for (int i = 0; i < 4 && (kOffA + i) < K; i++)           \n"
"            tileA[localRow][localCol * 4 + i] =                  \n"
"                (row < M && (kOffA + i) < K)                      \n"
"                    ? A[row * K + (kOffA + i)] : 0.0f;           \n"
"                                                                  \n"
"        // Each thread loads TILE_K/4 rows of B (4 columns each)  \n"
"        int kOffB = kBase + localRow;                              \n"
"        if (kOffB < K) {                                          \n"
"            int bIdx = kOffB * N + col;                           \n"
"            tileB[localRow][localCol * 4 + 0] = (col + 0 < N) ? B[bIdx + 0] : 0.0f;\n"
"            tileB[localRow][localCol * 4 + 1] = (col + 1 < N) ? B[bIdx + 1] : 0.0f;\n"
"            tileB[localRow][localCol * 4 + 2] = (col + 2 < N) ? B[bIdx + 2] : 0.0f;\n"
"            tileB[localRow][localCol * 4 + 3] = (col + 3 < N) ? B[bIdx + 3] : 0.0f;\n"
"        }                                                         \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"                                                                  \n"
"        for (int k = 0; k < TILE_K; k++) {                        \n"
"            float a = tileA[localRow][k];                         \n"
"            sum.x += a * tileB[k][localCol * 4 + 0];             \n"
"            sum.y += a * tileB[k][localCol * 4 + 1];             \n"
"            sum.z += a * tileB[k][localCol * 4 + 2];             \n"
"            sum.w += a * tileB[k][localCol * 4 + 3];             \n"
"        }                                                         \n"
"                                                                  \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"    }                                                             \n"
"                                                                  \n"
"    int idx = row * N + col;                                      \n"
"    if (col + 0 < N) C[idx + 0] = sum.x;                          \n"
"    if (col + 1 < N) C[idx + 1] = sum.y;                          \n"
"    if (col + 2 < N) C[idx + 2] = sum.z;                          \n"
"    if (col + 3 < N) C[idx + 3] = sum.w;                          \n"
"}                                                                 \n";

// ============================================================
// CPU reference GEMM (for verification)
// ============================================================
static void gemm_cpu(const float *A, const float *B, float *C,
                     int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

// ============================================================
// OpenCL setup (shared across all benchmarks in this file)
// ============================================================
typedef struct {
    cl_platform_id platform;
    cl_device_id device;
    cl_context ctx;
    cl_command_queue queue;
    char device_name[256];
    cl_uint compute_units;
    size_t max_wg_size;
} cl_env_t;

static void cl_init(cl_env_t *env) {
    cl_int err;
    CHECK_CL(clGetPlatformIDs(1, &env->platform, NULL), "platform");
    CHECK_CL(clGetDeviceIDs(env->platform, CL_DEVICE_TYPE_GPU, 1,
                            &env->device, NULL), "device");
    clGetDeviceInfo(env->device, CL_DEVICE_NAME, sizeof(env->device_name),
                    env->device_name, NULL);
    clGetDeviceInfo(env->device, CL_DEVICE_MAX_COMPUTE_UNITS,
                    sizeof(env->compute_units), &env->compute_units, NULL);
    clGetDeviceInfo(env->device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                    sizeof(env->max_wg_size), &env->max_wg_size, NULL);

    env->ctx = clCreateContext(NULL, 1, &env->device, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    env->queue = clCreateCommandQueueWithProperties(env->ctx, env->device,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
    CHECK_CL(err, "queue");

    printf("Device: %s | CUs: %u | Max WG: %zu\n\n",
           env->device_name, env->compute_units, env->max_wg_size);
}

static void cl_teardown(cl_env_t *env) {
    clReleaseCommandQueue(env->queue);
    clReleaseContext(env->ctx);
}

// ============================================================
// Build kernel with optional compile options
// ============================================================
static cl_kernel build_kernel(cl_env_t *env, const char *src,
                               const char *name,
                               const char *opts,
                               cl_program *out_prog) {
    cl_int err;
    cl_program prog = clCreateProgramWithSource(env->ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "clCreateProgramWithSource");

    err = clBuildProgram(prog, 1, &env->device, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, env->device, CL_PROGRAM_BUILD_LOG,
                              0, NULL, &sz);
        char *log = (char *)malloc(sz + 1);
        clGetProgramBuildInfo(prog, env->device, CL_PROGRAM_BUILD_LOG,
                              sz, log, NULL);
        log[sz] = 0;
        fprintf(stderr, "Build error for %s:\n%s\n", name, log);
        free(log);
        exit(1);
    }

    cl_kernel k = clCreateKernel(prog, name, &err);
    CHECK_CL(err, "clCreateKernel");
    *out_prog = prog;
    return k;
}

// ============================================================
// Run a GEMM kernel and return time in ms
// ============================================================
typedef struct {
    const char *name;
    double ms;
    double gflops;
    double bw_gb_s;  // memory bandwidth
} bench_result_t;

static bench_result_t run_gemm(cl_env_t *env,
                                const char *src, const char *kname,
                                const char *build_opts,
                                cl_mem buf_a, cl_mem buf_b, cl_mem buf_c,
                                int M, int N, int K,
                                size_t wg_x, size_t wg_y,
                                int warmup_iters, int timed_iters) {
    cl_program prog;
    cl_kernel k = build_kernel(env, src, kname, build_opts, &prog);

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &buf_a), "arg0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &buf_b), "arg1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &buf_c), "arg2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "arg3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "arg4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "arg5");

    size_t global[2] = {align_up(M, wg_x), align_up(N, wg_y)};
    size_t local[2]  = {wg_x, wg_y};

    // Warmup
    for (int i = 0; i < warmup_iters; i++) {
        CHECK_CL(clEnqueueNDRangeKernel(env->queue, k, 2, NULL,
                                         global, local, 0, NULL, NULL),
                 "warmup");
    }
    clFinish(env->queue);

    // Timed runs
    double total_ms = 0.0;
    cl_event evt;
    for (int i = 0; i < timed_iters; i++) {
        CHECK_CL(clEnqueueNDRangeKernel(env->queue, k, 2, NULL,
                                         global, local, 0, NULL, &evt),
                 "timed");
        clFinish(env->queue);

        cl_ulong start_ns, end_ns;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START,
                                sizeof(cl_ulong), &start_ns, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,
                                sizeof(cl_ulong), &end_ns, NULL);
        total_ms += (end_ns - start_ns) / 1e6;
        clReleaseEvent(evt);
    }

    double avg_ms = total_ms / timed_iters;
    // GFLOPS: 2*M*N*K FLOPs per multiply
    double flops = 2.0 * M * N * K;
    double gflops = flops / (avg_ms / 1000.0) / 1e9;
    // Memory: read A(M*K) + B(K*N), write C(M*N)
    double bytes = (size_t)(M * K + K * N + M * N) * sizeof(float);
    double bw_gb_s = bytes / (avg_ms / 1000.0) / 1e9;

    clReleaseKernel(k);
    clReleaseProgram(prog);

    bench_result_t r = {kname, avg_ms, gflops, bw_gb_s};
    return r;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int M = 512, N = 512, K = 512;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);

    // Ensure N is multiple of 4 for vec4 kernels
    N = ((N + 3) / 4) * 4;

    size_t a_bytes = M * K * sizeof(float);
    size_t b_bytes = K * N * sizeof(float);
    size_t c_bytes = M * N * sizeof(float);

    printf("=== GEMM Benchmark: C[%d,%d] = A[%d,%d] × B[%d,%d] ===\n\n",
           M, N, M, K, K, N);
    printf("FLOPs: %.2f GFLOP | Data: %.1f MB\n\n",
           2.0 * M * N * K / 1e9,
           (a_bytes + b_bytes + c_bytes) / 1024.0 / 1024.0);

    // Allocate host memory
    float *A = rand_float_array(M * K);
    float *B = rand_float_array(K * N);
    float *C_cpu = (float *)malloc(c_bytes);
    float *C_gpu = (float *)malloc(c_bytes);

    // CPU reference
    gemm_cpu(A, B, C_cpu, M, N, K);

    // Setup OpenCL
    cl_env_t env;
    cl_init(&env);

    // Create GPU buffers
    cl_int err;
    cl_mem buf_a = clCreateBuffer(env.ctx, CL_MEM_READ_ONLY, a_bytes, NULL, &err);
    CHECK_CL(err, "buf_a");
    cl_mem buf_b = clCreateBuffer(env.ctx, CL_MEM_READ_ONLY, b_bytes, NULL, &err);
    CHECK_CL(err, "buf_b");
    cl_mem buf_c = clCreateBuffer(env.ctx, CL_MEM_READ_WRITE, c_bytes, NULL, &err);
    CHECK_CL(err, "buf_c");

    // Upload
    clEnqueueWriteBuffer(env.queue, buf_a, CL_TRUE, 0, a_bytes, A, 0, NULL, NULL);
    clEnqueueWriteBuffer(env.queue, buf_b, CL_TRUE, 0, b_bytes, B, 0, NULL, NULL);

    // ============================================================
    // Benchmark 1: Compare naive vs tiled vs tiled+vec4
    // ============================================================
    printf("--- Kernel Variant Comparison (tile=16x16, wg=16x16) ---\n");
    printf("  %-18s %10s %10s %10s\n", "Kernel", "Time(ms)", "GFLOPS", "BW(GB/s)");
    printf("  %-18s %10s %10s %10s\n", "──────", "───────", "──────", "───────");

    bench_result_t r;

    // Naive (1D workgroup along rows, 1 thread per column)
    // We need a special run for naive since it uses different workgroup
    {
        cl_program prog;
        cl_kernel k = build_kernel(&env, K_GEMM_NAIVE, "gemm_naive", "", &prog);
        CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &buf_a), "n0");
        CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &buf_b), "n1");
        CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &buf_c), "n2");
        CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "n3");
        CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "n4");
        CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "n5");

        size_t g[2] = {align_up(M, 16), align_up(N, 16)};
        size_t l[2] = {16, 16};

        clEnqueueNDRangeKernel(env.queue, k, 2, NULL, g, l, 0, NULL, NULL);
        clFinish(env.queue);

        cl_event evt;
        clEnqueueNDRangeKernel(env.queue, k, 2, NULL, g, l, 0, NULL, &evt);
        clFinish(env.queue);

        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START,
                                sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,
                                sizeof(cl_ulong), &e, NULL);
        double ms = (e - s) / 1e6;
        double gflops = 2.0 * M * N * K / (ms / 1000.0) / 1e9;

        printf("  %-18s %9.3fms %9.1f %9.1f\n",
               "naive", ms, gflops,
               (a_bytes + b_bytes + c_bytes) / (ms / 1000.0) / 1e9);

        clReleaseEvent(evt);
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // Tiled: 16x16
    r = run_gemm(&env, K_GEMM_TILED, "gemm_tiled",
                 "-DTILE_Y=16 -DTILE_K=16 -DTILE_X=16",
                 buf_a, buf_b, buf_c, M, N, K,
                 16, 16, 3, 5);
    printf("  %-18s %9.3fms %9.1f %9.1f\n",
           r.name, r.ms, r.gflops, r.bw_gb_s);
    double tiled_ms = r.ms;

    // Tiled + float4: workgroup 16x4 (each thread handles 4 columns)
    r = run_gemm(&env, K_GEMM_TILED_V4, "gemm_tiled_v4",
                 "-DTILE_Y=16 -DTILE_K=16 -DTILE_X=16",
                 buf_a, buf_b, buf_c, M, N, K,
                 16, 4, 3, 5);
    printf("  %-18s %9.3fms %9.1f %9.1f  (%.2fx vs tiled)\n",
           r.name, r.ms, r.gflops, r.bw_gb_s,
           tiled_ms / r.ms);

    // ============================================================
    // Read back and verify best kernel result
    // ============================================================
    clEnqueueReadBuffer(env.queue, buf_c, CL_TRUE, 0, c_bytes, C_gpu,
                        0, NULL, NULL);

    float max_err;
    int err_count;
    compare_arrays(C_cpu, C_gpu, M * N, &max_err, &err_count);
    printf("\n  Verification vs CPU: max_err=%.6f, errors(>1e-3)=%d  %s\n",
           max_err, err_count, err_count == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Benchmark 2: Auto-tune tile size for tiled kernel
    // ============================================================
    printf("\n=== Auto-tune: Tile Size (M=N=K=%d) ===\n\n", M);
    printf("  %-12s %10s %10s %10s\n", "Config", "Time(ms)", "GFLOPS", "BW(GB/s)");
    printf("  %-12s %10s %10s %10s\n", "──────", "───────", "──────", "───────");

    struct { int tile; size_t wg_x; size_t wg_y; } configs[] = {
        {8,  8,  8},
        {16, 16, 16},
        {32, 16, 16},  // tile 32 needs bigger workgroup
        {32, 32, 8},   // try different workgroup shapes
        {0, 0, 0}      // sentinel
    };

    double best_ms = 1e9;
    char best_cfg[64] = "";

    for (int i = 0; configs[i].tile > 0; i++) {
        int t = configs[i].tile;
        size_t wx = configs[i].wg_x;
        size_t wy = configs[i].wg_y;

        char opts[128];
        snprintf(opts, sizeof(opts),
                 "-DTILE_Y=%d -DTILE_K=%d -DTILE_X=%d", t, t, t);

        r = run_gemm(&env, K_GEMM_TILED, "gemm_tiled", opts,
                     buf_a, buf_b, buf_c, M, N, K, wx, wy, 2, 3);

        char label[32];
        snprintf(label, sizeof(label), "tile=%d wg=%zux%zu", t, wx, wy);

        printf("  %-12s %9.3fms %9.1f %9.1f", label, r.ms, r.gflops, r.bw_gb_s);
        if (r.ms < best_ms) {
            best_ms = r.ms;
            snprintf(best_cfg, sizeof(best_cfg), "%s", label);
            printf("  < best");
        }
        printf("\n");
    }
    printf("\n  Best: %s (%.3f ms, %.1f GFLOPS)\n", best_cfg, best_ms,
           2.0 * M * N * K / (best_ms / 1000.0) / 1e9);

    // ============================================================
    // Benchmark 3: FP32 peak — scaled-up matrix for bandwidth test
    // ============================================================
    if (M <= 1024) {
        int big = 1024;
        printf("\n=== Large Matrix Test (%d×%d×%d) ===\n\n", big, big, big);

        size_t big_a = big * big * sizeof(float);
        size_t big_bc = big * big * sizeof(float);

        cl_mem buf_ba = clCreateBuffer(env.ctx, CL_MEM_READ_ONLY, big_a, NULL, &err);
        cl_mem buf_bb = clCreateBuffer(env.ctx, CL_MEM_READ_ONLY, big_a, NULL, &err);
        cl_mem buf_bc = clCreateBuffer(env.ctx, CL_MEM_READ_WRITE, big_bc, NULL, &err);

        float *bigA = rand_float_array(big * big);
        float *bigB = rand_float_array(big * big);
        clEnqueueWriteBuffer(env.queue, buf_ba, CL_TRUE, 0, big_a, bigA, 0, NULL, NULL);
        clEnqueueWriteBuffer(env.queue, buf_bb, CL_TRUE, 0, big_a, bigB, 0, NULL, NULL);

        r = run_gemm(&env, K_GEMM_TILED_V4, "gemm_tiled_v4",
                     "-DTILE_Y=16 -DTILE_K=16 -DTILE_X=16",
                     buf_ba, buf_bb, buf_bc, big, big, big,
                     16, 4, 2, 3);
        printf("  tiled_v4: %7.3f ms | %.1f GFLOPS | %.1f GB/s\n",
               r.ms, r.gflops, r.bw_gb_s);

        clReleaseMemObject(buf_ba); clReleaseMemObject(buf_bb);
        clReleaseMemObject(buf_bc);
        free(bigA); free(bigB);
    }

    // Summary
    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"gemm\",\"M\":%d,\"N\":%d,\"K\":%d,"
           "\"device\":\"%s\",\"cu\":%u}\n",
           M, N, K, env.device_name, env.compute_units);

    // Cleanup
    clReleaseMemObject(buf_a); clReleaseMemObject(buf_b); clReleaseMemObject(buf_c);
    cl_teardown(&env);
    free(A); free(B); free(C_cpu); free(C_gpu);

    return (err_count == 0) ? 0 : 1;
}
