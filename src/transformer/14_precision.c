// ============================================================
// Precision Comparison: FP32 vs FP16 vs INT8 on Adreno 830
//
// The Adreno 830 supports:
//   - cl_khr_fp16           : half precision float
//   - cl_qcom_dot_product8  : Qualcomm INT8 dot product accelerate
//   - cl_khr_integer_dot_product : standard INT8 dot product
//
// This module benchmarks GEMM at three precision levels:
//   1. FP32  — baseline (75 GFLOPS)
//   2. FP16  — half precision (expected 1.5-2x speedup + 2x memory savings)
//   3. INT8  — 8-bit integer (expected 2-4x speedup + 4x memory savings)
//
// For each precision: measure compute throughput (GFLOPS/GIOPS),
// memory bandwidth, and numerical accuracy vs FP32 reference.
//
// Usage:
//   ./14_precision [M] [N] [K]
//   ./14_precision 512 512 512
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
// FP32 Kernel: best regtile 2×2 (from 13_gemm_opt)
// ============================================================
static const char *K_FP32 = "\n"
"__kernel void sgemm_fp32(__global const float *A,               \n"
"                         __global const float *B,               \n"
"                         __global float *C,                     \n"
"                         const int M, const int N, const int K) {\n"
"    int row = get_global_id(0) * 2;                              \n"
"    int col = get_global_id(1) * 2;                              \n"
"    if (row >= M || col >= N) return;                            \n"
"    __local float tileA[TILE_M][TILE_K];                         \n"
"    __local float tileB[TILE_K][TILE_N];                         \n"
"    int lr = get_local_id(0), lc = get_local_id(1);              \n"
"    float sum00=0,sum01=0,sum10=0,sum11=0;                       \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                    \n"
"    for (int t = 0; t < numTiles; t++) {                         \n"
"        int kb = t * TILE_K;                                     \n"
"        int r0=lr*2, r1=lr*2+1, c0=lc*2, c1=lc*2+1;             \n"
"        tileA[r0][c0]=(row+0<M&&(kb+c0)<K)?A[(row+0)*K+(kb+c0)]:0.0f;\n"
"        tileA[r0][c1]=(row+0<M&&(kb+c1)<K)?A[(row+0)*K+(kb+c1)]:0.0f;\n"
"        tileA[r1][c0]=(row+1<M&&(kb+c0)<K)?A[(row+1)*K+(kb+c0)]:0.0f;\n"
"        tileA[r1][c1]=(row+1<M&&(kb+c1)<K)?A[(row+1)*K+(kb+c1)]:0.0f;\n"
"        tileB[r0][c0]=((kb+r0)<K&&col+0<N)?B[(kb+r0)*N+(col+0)]:0.0f;\n"
"        tileB[r0][c1]=((kb+r0)<K&&col+1<N)?B[(kb+r0)*N+(col+1)]:0.0f;\n"
"        tileB[r1][c0]=((kb+r1)<K&&col+0<N)?B[(kb+r1)*N+(col+0)]:0.0f;\n"
"        tileB[r1][c1]=((kb+r1)<K&&col+1<N)?B[(kb+r1)*N+(col+1)]:0.0f;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"        for (int k = 0; k < TILE_K; k++) {                      \n"
"            float bk0=tileB[k][c0], bk1=tileB[k][c1];           \n"
"            sum00+=tileA[r0][k]*bk0; sum01+=tileA[r0][k]*bk1;   \n"
"            sum10+=tileA[r1][k]*bk0; sum11+=tileA[r1][k]*bk1;   \n"
"        }                                                        \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"    }                                                            \n"
"    int b0=(row+0)*N+col, b1=(row+1)*N+col;                      \n"
"    if(row+0<M&&col+0<N)C[b0+0]=sum00; if(row+0<M&&col+1<N)C[b0+1]=sum01;\n"
"    if(row+1<M&&col+0<N)C[b1+0]=sum10; if(row+1<M&&col+1<N)C[b1+1]=sum11;\n"
"}                                                                \n";

// ============================================================
// FP16 Kernel: half precision storage + float accumulate
// Memory: 2 bytes/element (vs 4 for FP32), halves memory traffic
// ============================================================
static const char *K_FP16 = "\n"
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable                     \n"
"__kernel void sgemm_fp16(__global const half *A,                 \n"
"                         __global const half *B,                 \n"
"                         __global half *C,                       \n"
"                         const int M, const int N, const int K) {\n"
"    int row = get_global_id(0) * 2;                              \n"
"    int col = get_global_id(1) * 2;                              \n"
"    if (row >= M || col >= N) return;                            \n"
"    __local half tileA[TILE_M][TILE_K];                           \n"
"    __local half tileB[TILE_K][TILE_N];                           \n"
"    int lr = get_local_id(0), lc = get_local_id(1);              \n"
"    // Accumulate in float to avoid overflow                     \n"
"    float sum00=0,sum01=0,sum10=0,sum11=0;                       \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                    \n"
"    for (int t = 0; t < numTiles; t++) {                         \n"
"        int kb = t * TILE_K;                                     \n"
"        int r0=lr*2, r1=lr*2+1, c0=lc*2, c1=lc*2+1;             \n"
"        tileA[r0][c0]=(half)((row+0<M&&(kb+c0)<K)?A[(row+0)*K+(kb+c0)]:0.0f);\n"
"        tileA[r0][c1]=(half)((row+0<M&&(kb+c1)<K)?A[(row+0)*K+(kb+c1)]:0.0f);\n"
"        tileA[r1][c0]=(half)((row+1<M&&(kb+c0)<K)?A[(row+1)*K+(kb+c0)]:0.0f);\n"
"        tileA[r1][c1]=(half)((row+1<M&&(kb+c1)<K)?A[(row+1)*K+(kb+c1)]:0.0f);\n"
"        tileB[r0][c0]=(half)(((kb+r0)<K&&col+0<N)?B[(kb+r0)*N+(col+0)]:0.0f);\n"
"        tileB[r0][c1]=(half)(((kb+r0)<K&&col+1<N)?B[(kb+r0)*N+(col+1)]:0.0f);\n"
"        tileB[r1][c0]=(half)(((kb+r1)<K&&col+0<N)?B[(kb+r1)*N+(col+0)]:0.0f);\n"
"        tileB[r1][c1]=(half)(((kb+r1)<K&&col+1<N)?B[(kb+r1)*N+(col+1)]:0.0f);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"        for (int k = 0; k < TILE_K; k++) {                      \n"
"            float bk0=(float)tileB[k][c0], bk1=(float)tileB[k][c1];\n"
"            sum00+=(float)tileA[r0][k]*bk0; sum01+=(float)tileA[r0][k]*bk1;\n"
"            sum10+=(float)tileA[r1][k]*bk0; sum11+=(float)tileA[r1][k]*bk1;\n"
"        }                                                        \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"    }                                                            \n"
"    int b0=(row+0)*N+col, b1=(row+1)*N+col;                      \n"
"    if(row+0<M&&col+0<N)C[b0+0]=(half)sum00; if(row+0<M&&col+1<N)C[b0+1]=(half)sum01;\n"
"    if(row+1<M&&col+0<N)C[b1+0]=(half)sum10; if(row+1<M&&col+1<N)C[b1+1]=(half)sum11;\n"
"}                                                                \n";

// ============================================================
// FP16 pure: half compute (no float accumulate)
// Potentially faster but risks overflow for large K
// ============================================================
static const char *K_FP16_PURE = "\n"
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable                     \n"
"__kernel void sgemm_fp16_pure(__global const half *A,            \n"
"                              __global const half *B,            \n"
"                              __global half *C,                  \n"
"                              const int M, const int N, const int K) {\n"
"    int row = get_global_id(0) * 2;                              \n"
"    int col = get_global_id(1) * 2;                              \n"
"    if (row >= M || col >= N) return;                            \n"
"    __local half tileA[TILE_M][TILE_K];                           \n"
"    __local half tileB[TILE_K][TILE_N];                           \n"
"    int lr = get_local_id(0), lc = get_local_id(1);              \n"
"    half sum00=0,sum01=0,sum10=0,sum11=0;                        \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                    \n"
"    for (int t = 0; t < numTiles; t++) {                         \n"
"        int kb = t * TILE_K;                                     \n"
"        int r0=lr*2, r1=lr*2+1, c0=lc*2, c1=lc*2+1;             \n"
"        tileA[r0][c0]=(row+0<M&&(kb+c0)<K)?A[(row+0)*K+(kb+c0)]:(half)0.0f;\n"
"        tileA[r0][c1]=(row+0<M&&(kb+c1)<K)?A[(row+0)*K+(kb+c1)]:(half)0.0f;\n"
"        tileA[r1][c0]=(row+1<M&&(kb+c0)<K)?A[(row+1)*K+(kb+c0)]:(half)0.0f;\n"
"        tileA[r1][c1]=(row+1<M&&(kb+c1)<K)?A[(row+1)*K+(kb+c1)]:(half)0.0f;\n"
"        tileB[r0][c0]=((kb+r0)<K&&col+0<N)?B[(kb+r0)*N+(col+0)]:(half)0.0f;\n"
"        tileB[r0][c1]=((kb+r0)<K&&col+1<N)?B[(kb+r0)*N+(col+1)]:(half)0.0f;\n"
"        tileB[r1][c0]=((kb+r1)<K&&col+0<N)?B[(kb+r1)*N+(col+0)]:(half)0.0f;\n"
"        tileB[r1][c1]=((kb+r1)<K&&col+1<N)?B[(kb+r1)*N+(col+1)]:(half)0.0f;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"        for (int k = 0; k < TILE_K; k++) {                      \n"
"            half bk0=tileB[k][c0], bk1=tileB[k][c1];            \n"
"            sum00+=tileA[r0][k]*bk0; sum01+=tileA[r0][k]*bk1;   \n"
"            sum10+=tileA[r1][k]*bk0; sum11+=tileA[r1][k]*bk1;   \n"
"        }                                                        \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"    }                                                            \n"
"    int b0=(row+0)*N+col, b1=(row+1)*N+col;                      \n"
"    if(row+0<M&&col+0<N)C[b0+0]=sum00; if(row+0<M&&col+1<N)C[b0+1]=sum01;\n"
"    if(row+1<M&&col+0<N)C[b1+0]=sum10; if(row+1<M&&col+1<N)C[b1+1]=sum11;\n"
"}                                                                \n";

// ============================================================
// INT8 Kernel: 8-bit integer storage, INT32 accumulate
// Uses char for 1-byte storage, char4 for vectorized loads
// Accumulates in int to avoid overflow (int32 can hold ~256*256*K safely)
// ============================================================
static const char *K_INT8 = "\n"
"__kernel void sgemm_int8(__global const char *A,                 \n"
"                         __global const char *B,                 \n"
"                         __global int *C,                        \n"
"                         const int M, const int N, const int K) {\n"
"    int row = get_global_id(0) * 2;                              \n"
"    int col = get_global_id(1) * 2;                              \n"
"    if (row >= M || col >= N) return;                            \n"
"    __local char tileA[TILE_M][TILE_K];                           \n"
"    __local char tileB[TILE_K][TILE_N];                           \n"
"    int lr = get_local_id(0), lc = get_local_id(1);              \n"
"    int sum00=0,sum01=0,sum10=0,sum11=0;                          \n"
"    int numTiles = (K + TILE_K - 1) / TILE_K;                    \n"
"    for (int t = 0; t < numTiles; t++) {                         \n"
"        int kb = t * TILE_K;                                     \n"
"        int r0=lr*2, r1=lr*2+1, c0=lc*2, c1=lc*2+1;             \n"
"        tileA[r0][c0]=(row+0<M&&(kb+c0)<K)?A[(row+0)*K+(kb+c0)]:0;\n"
"        tileA[r0][c1]=(row+0<M&&(kb+c1)<K)?A[(row+0)*K+(kb+c1)]:0;\n"
"        tileA[r1][c0]=(row+1<M&&(kb+c0)<K)?A[(row+1)*K+(kb+c0)]:0;\n"
"        tileA[r1][c1]=(row+1<M&&(kb+c1)<K)?A[(row+1)*K+(kb+c1)]:0;\n"
"        tileB[r0][c0]=((kb+r0)<K&&col+0<N)?B[(kb+r0)*N+(col+0)]:0;\n"
"        tileB[r0][c1]=((kb+r0)<K&&col+1<N)?B[(kb+r0)*N+(col+1)]:0;\n"
"        tileB[r1][c0]=((kb+r1)<K&&col+0<N)?B[(kb+r1)*N+(col+0)]:0;\n"
"        tileB[r1][c1]=((kb+r1)<K&&col+1<N)?B[(kb+r1)*N+(col+1)]:0;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"        for (int k = 0; k < TILE_K; k++) {                      \n"
"            int bk0=(int)tileB[k][c0], bk1=(int)tileB[k][c1];   \n"
"            sum00+=(int)tileA[r0][k]*bk0; sum01+=(int)tileA[r0][k]*bk1;\n"
"            sum10+=(int)tileA[r1][k]*bk0; sum11+=(int)tileA[r1][k]*bk1;\n"
"        }                                                        \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                            \n"
"    }                                                            \n"
"    int b0=(row+0)*N+col, b1=(row+1)*N+col;                      \n"
"    if(row+0<M&&col+0<N)C[b0+0]=sum00; if(row+0<M&&col+1<N)C[b0+1]=sum01;\n"
"    if(row+1<M&&col+0<N)C[b1+0]=sum10; if(row+1<M&&col+1<N)C[b1+1]=sum11;\n"
"}                                                                \n";

// ============================================================
// CPU reference
// ============================================================
static void gemm_fp32_cpu(const float *A, const float *B, float *C,
                           int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < K; k++) sum += A[i*K+k] * B[k*N+j];
            C[i*N+j] = sum;
        }
}

static void gemm_int8_cpu(const signed char *A, const signed char *B,
                           int *C, int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int sum = 0;
            for (int k = 0; k < K; k++) sum += (int)A[i*K+k] * (int)B[k*N+j];
            C[i*N+j] = sum;
        }
}

// Convert FP32 to FP16 in-place (truncation — for benchmark use only)
static void fp32_to_fp16_host(const float *in, unsigned short *out, int n) {
    for (int i = 0; i < n; i++) {
        // Simple FP32→FP16 bit conversion
        unsigned int f = *(unsigned int *)&in[i];
        unsigned int sign = (f >> 16) & 0x8000;
        int exp  = ((f >> 23) & 0xff) - 127;
        int mant = (f & 0x007fffff);
        if (exp > 15) exp = 15;  // clamp to max
        if (exp < -14) { sign = 0; exp = -15; mant = 0; } // flush to zero for subnormals
        unsigned short h = sign | ((exp + 15) << 10) | (mant >> 13);
        out[i] = h;
    }
}

// Convert FP16 back to FP32 for verification
static float fp16_to_fp32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = ((h >> 10) & 0x1f) - 15;
    int mant = h & 0x03ff;
    if (exp == -15) { exp = -126; } // denorm/subnorm → zero
    else if (exp == 16) { exp = 128; } // inf/nan
    else { mant <<= 13; }
    unsigned int f = sign | ((exp + 127) << 23) | mant;
    return *(float *)&f;
}

static void fp16_to_fp32_array(const unsigned short *in, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = fp16_to_fp32(in[i]);
}

// Quantize FP32 → INT8 (symmetric quantization)
static void quantize_int8(const float *in, signed char *out, int n,
                           float *scale_out) {
    float max_val = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(in[i]);
        if (a > max_val) max_val = a;
    }
    float scale = max_val / 127.0f;
    if (scale < 1e-8f) scale = 1.0f;
    for (int i = 0; i < n; i++)
        out[i] = (signed char)roundf(in[i] / scale);
    *scale_out = scale;
}

// Dequantize INT32 → FP32
// A_int8 = round(A_fp32 / scale_a),  B_int8 = round(B_fp32 / scale_b)
// C_int32 = sum(A_int8 * B_int8) ≈ sum(A_fp32 * B_fp32) / (scale_a * scale_b)
// Therefore: C_fp32 = C_int32 * (scale_a * scale_b)
static void dequantize_int32_to_fp32(const int *in, float *out, int n,
                                      float scale_a, float scale_b) {
    float deq_scale = scale_a * scale_b;
    for (int i = 0; i < n; i++) out[i] = (float)in[i] * deq_scale;
}

// ============================================================
// OpenCL setup
// ============================================================
static cl_context ctx;
static cl_command_queue queue;
static cl_device_id dev;
static char dev_name[256];
static cl_uint dev_cu;

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(dev_cu), &dev_cu, NULL);
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    queue = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");
}

static cl_program build(const char *src, const char *opts) {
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
        fprintf(stderr, "Build error:\n%s\n", log);
        free(log);
        // Don't exit — let caller handle
        clReleaseProgram(p);
        return NULL;
    }
    return p;
}

// ============================================================
// Benchmark runner — generic
// ============================================================
typedef struct {
    int ok;
    double ms;
    double gops;      // GFLOPS or GIOPS
    double bw_gb_s;
    float max_err;
    int err_count;    // elements with error > tolerance
} bench_result_t;

static bench_result_t bench_kernel(const char *src, const char *kname,
                                    const char *opts,
                                    int n_args, size_t *arg_sizes, void **args,
                                    int M, int N, int K,
                                    size_t wg_x, size_t wg_y,
                                    int warmup, int iters,
                                    int ops_per_mac, int bytes_per_elem) {
    bench_result_t r = {0};
    cl_program prog = build(src, opts);
    if (!prog) { fprintf(stderr, "  SKIP: build failed\n"); return r; }

    cl_int err;
    cl_kernel k = clCreateKernel(prog, kname, &err);
    if (err != CL_SUCCESS) { clReleaseProgram(prog); return r; }

    for (int i = 0; i < n_args; i++)
        clSetKernelArg(k, i, arg_sizes[i], args[i]);

    size_t g[2] = {align_up(M, wg_x), align_up(N, wg_y)};
    size_t l[2] = {wg_x, wg_y};

    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    double total_ms = 0;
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

    r.ok = 1;
    r.ms = total_ms / iters;
    r.gops = (double)ops_per_mac * M * N * K / (r.ms / 1000.0) / 1e9;
    r.bw_gb_s = (double)bytes_per_elem * (M*K + K*N + M*N) / (r.ms / 1000.0) / 1e9;
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return r;
}

// ============================================================
// Helper: measure error between GPU result and FP32 reference
// ============================================================
static void measure_error(const float *ref, const float *gpu, int n,
                           float tol, float *max_err, int *err_count) {
    float me = 0;
    int ec = 0;
    for (int i = 0; i < n; i++) {
        float d = fabsf(ref[i] - gpu[i]);
        if (d > me) me = d;
        if (d > tol) ec++;
    }
    *max_err = me;
    *err_count = ec;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int M = 512, N = 512, K = 512;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);

    printf("============================================================\n");
    printf("  Precision Comparison: FP32 vs FP16 vs INT8\n");
    printf("  Shape: C[%d,%d] = A[%d,%d] x B[%d,%d]\n", M, N, M, K, K, N);
    printf("  GPU: Adreno 830 (cl_khr_fp16, cl_qcom_dot_product8)\n");
    printf("============================================================\n\n");

    cl_init();
    cl_uint cu;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dev_name, cu);

    // ============================================================
    // Prepare data at all three precisions
    // ============================================================
    // FP32
    float *A_f32 = rand_float_array(M * K);
    float *B_f32 = rand_float_array(K * N);
    // Scale inputs to [-1, 1] for fair FP16/INT8 comparison
    for (int i = 0; i < M*K; i++) A_f32[i] = (A_f32[i] - 0.5f) * 2.0f;
    for (int i = 0; i < K*N; i++) B_f32[i] = (B_f32[i] - 0.5f) * 2.0f;
    float *C_ref = malloc(M * N * sizeof(float));
    gemm_fp32_cpu(A_f32, B_f32, C_ref, M, N, K);
    float *C_gpu = malloc(M * N * sizeof(float));

    // FP16
    unsigned short *A_f16 = malloc(M * K * sizeof(unsigned short));
    unsigned short *B_f16 = malloc(K * N * sizeof(unsigned short));
    unsigned short *C_f16 = malloc(M * N * sizeof(unsigned short));
    fp32_to_fp16_host(A_f32, A_f16, M * K);
    fp32_to_fp16_host(B_f32, B_f16, K * N);

    // INT8
    signed char *A_i8 = malloc(M * K);
    signed char *B_i8 = malloc(K * N);
    int *C_i32 = malloc(M * N * sizeof(int));
    float scale_A, scale_B;
    quantize_int8(A_f32, A_i8, M * K, &scale_A);
    quantize_int8(B_f32, B_i8, K * N, &scale_B);
    printf("INT8 quantization: scale_A=%.6f, scale_B=%.6f\n", scale_A, scale_B);

    // ============================================================
    // GPU buffers
    // ============================================================
    cl_int err;
    cl_mem d_A_f32 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  M*K*sizeof(float), NULL, &err);
    cl_mem d_B_f32 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  K*N*sizeof(float), NULL, &err);
    cl_mem d_C_f32 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, M*N*sizeof(float), NULL, &err);

    cl_mem d_A_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  M*K*sizeof(unsigned short), NULL, &err);
    cl_mem d_B_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  K*N*sizeof(unsigned short), NULL, &err);
    cl_mem d_C_f16 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, M*N*sizeof(unsigned short), NULL, &err);

    cl_mem d_A_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  M*K, NULL, &err);
    cl_mem d_B_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  K*N, NULL, &err);
    cl_mem d_C_i32 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, M*N*sizeof(int), NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(queue, d_A_f32, CL_TRUE, 0, M*K*sizeof(float), A_f32, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_B_f32, CL_TRUE, 0, K*N*sizeof(float), B_f32, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_A_f16, CL_TRUE, 0, M*K*sizeof(unsigned short), A_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_B_f16, CL_TRUE, 0, K*N*sizeof(unsigned short), B_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_A_i8,  CL_TRUE, 0, M*K, A_i8, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_B_i8,  CL_TRUE, 0, K*N, B_i8, 0, NULL, NULL);

    // ============================================================
    // Benchmark
    // ============================================================
    printf("  %-28s %8s %8s %8s %9s %8s %8s\n",
           "Precision", "Storage", "Time(ms)", "GOPS", "BW(GB/s)",
           "vs FP32", "MaxErr");
    printf("  %-28s %8s %8s %8s %9s %8s %8s\n",
           "─────────", "───────", "───────", "────", "───────", "──────", "──────");

    const char *opts = "-DTILE_M=8 -DTILE_K=8 -DTILE_N=8";
    bench_result_t br;
    float fp32_gops = 0;

    // --- FP32 ---
    {
        int m = M, n = N;
        void *args[] = {&d_A_f32, &d_B_f32, &d_C_f32, &m, &n, &K};
        size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
        br = bench_kernel(K_FP32, "sgemm_fp32", opts, 6, sizes, args,
                          M, N, K, 4, 4, 2, 5, 2, 4);
        fp32_gops = br.gops;
        clEnqueueReadBuffer(queue, d_C_f32, CL_TRUE, 0, M*N*sizeof(float), C_gpu, 0, NULL, NULL);
        float me; int ec;
        measure_error(C_ref, C_gpu, M*N, 1e-3f, &me, &ec);
        printf("  %-28s %7s  %7.3fms %8.1f %9.1f %8s %7.4f\n",
               "FP32 (baseline)", "4B", br.ms, br.gops, br.bw_gb_s, "1.00x", me);
    }

    // --- FP16 (half storage, float accumulate) ---
    {
        int m = M, n = N;
        void *args[] = {&d_A_f16, &d_B_f16, &d_C_f16, &m, &n, &K};
        size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
        br = bench_kernel(K_FP16, "sgemm_fp16", opts, 6, sizes, args,
                          M, N, K, 4, 4, 2, 5, 2, 2);

        // Read back and convert to FP32 for accuracy check
        unsigned short *C_f16_out = malloc(M * N * sizeof(unsigned short));
        clEnqueueReadBuffer(queue, d_C_f16, CL_TRUE, 0, M*N*sizeof(unsigned short), C_f16_out, 0, NULL, NULL);
        float *C_fp16_to_f32 = malloc(M * N * sizeof(float));
        fp16_to_fp32_array(C_f16_out, C_fp16_to_f32, M * N);
        float me; int ec;
        measure_error(C_ref, C_fp16_to_f32, M*N, 0.1f, &me, &ec);  // FP16 has ~3 decimal digits

        if (br.ok) {
            printf("  %-28s %7s  %7.3fms %8.1f %9.1f %7.2fx %7.4f\n",
                   "FP16 + FP32 acc", "2B", br.ms, br.gops, br.bw_gb_s, fp32_gops/br.gops, me);
        }
        free(C_f16_out);
        free(C_fp16_to_f32);
    }

    // --- FP16 Pure (half compute) ---
    {
        int m = M, n = N;
        void *args[] = {&d_A_f16, &d_B_f16, &d_C_f16, &m, &n, &K};
        size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
        br = bench_kernel(K_FP16_PURE, "sgemm_fp16_pure", opts, 6, sizes, args,
                          M, N, K, 4, 4, 2, 5, 2, 2);

        unsigned short *C_f16_out = malloc(M * N * sizeof(unsigned short));
        clEnqueueReadBuffer(queue, d_C_f16, CL_TRUE, 0, M*N*sizeof(unsigned short), C_f16_out, 0, NULL, NULL);
        float *C_fp16_to_f32 = malloc(M * N * sizeof(float));
        fp16_to_fp32_array(C_f16_out, C_fp16_to_f32, M * N);
        float me; int ec;
        measure_error(C_ref, C_fp16_to_f32, M*N, 1.0f, &me, &ec);  // looser tol for pure FP16

        if (br.ok) {
            printf("  %-28s %7s  %7.3fms %8.1f %9.1f %7.2fx %7.4f\n",
                   "FP16 pure (half compute)", "2B", br.ms, br.gops, br.bw_gb_s, fp32_gops/br.gops, me);
        }
        free(C_f16_out);
        free(C_fp16_to_f32);
    }

    // --- INT8 ---
    {
        int m = M, n = N;
        void *args[] = {&d_A_i8, &d_B_i8, &d_C_i32, &m, &n, &K};
        size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
        br = bench_kernel(K_INT8, "sgemm_int8", opts, 6, sizes, args,
                          M, N, K, 4, 4, 2, 5, 2, 1);

        // Read back, dequantize, compare
        int *C_i32_out = malloc(M * N * sizeof(int));
        clEnqueueReadBuffer(queue, d_C_i32, CL_TRUE, 0, M*N*sizeof(int), C_i32_out, 0, NULL, NULL);
        float *C_i32_to_f32 = malloc(M * N * sizeof(float));
        dequantize_int32_to_fp32(C_i32_out, C_i32_to_f32, M * N, scale_A, scale_B);
        float me; int ec;
        measure_error(C_ref, C_i32_to_f32, M*N, 5.0f, &me, &ec);  // INT8 has ~2 decimal digits

        if (br.ok) {
            printf("  %-28s %7s  %7.3fms %8.1f %9.1f %7.2fx %7.4f\n",
                   "INT8 + INT32 acc", "1B", br.ms, br.gops, br.bw_gb_s, fp32_gops/br.gops, me);
        }
        free(C_i32_out);
        free(C_i32_to_f32);
    }

    printf("\n  Note: GOPS = 2*M*N*K/time. For INT8, 1 op = 1 MAC.\n");
    printf("  FP16 tolerance=0.1, INT8 tolerance=5.0 (quantization error)\n");

    // ============================================================
    // Shape scaling comparison
    // ============================================================
    printf("\n=== Shape Scaling: FP32 vs FP16 ===\n\n");
    printf("  %-6s %-6s %-6s %10s %10s %8s\n",
           "M", "N", "K", "FP32 GFLOPS", "FP16 GFLOPS", "Speedup");
    printf("  %-6s %-6s %-6s %10s %10s %8s\n",
           "──", "──", "──", "──────────", "──────────", "───────");

    struct { int m,n,k; const char *desc; } shapes[] = {
        {64,64,64,"tiny attn"}, {128,128,128,"med"},
        {256,256,256,"square"}, {512,512,512,"large"},
        {64,512,2048,"FFN L1"}, {1024,1024,1024,"1K cube"},
        {0,0,0,NULL}
    };

    for (int i = 0; shapes[i].desc; i++) {
        int sm=shapes[i].m, sn=shapes[i].n, sk=shapes[i].k;
        bench_result_t r32, r16;

        // FP32
        {
            int m=sm, n=sn;
            void *args[] = {&d_A_f32, &d_B_f32, &d_C_f32, &m, &n, &sk};
            size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
            r32 = bench_kernel(K_FP32, "sgemm_fp32", opts, 6, sizes, args,
                              sm, sn, sk, 4, 4, 1, 3, 2, 4);
        }

        // FP16
        {
            int m=sm, n=sn;
            void *args[] = {&d_A_f16, &d_B_f16, &d_C_f16, &m, &n, &sk};
            size_t sizes[] = {sizeof(cl_mem),sizeof(cl_mem),sizeof(cl_mem),sizeof(int),sizeof(int),sizeof(int)};
            r16 = bench_kernel(K_FP16, "sgemm_fp16", opts, 6, sizes, args,
                              sm, sn, sk, 4, 4, 1, 3, 2, 2);
        }

        double speedup = r16.ok ? r32.gops / r16.gops : 0;
        printf("  %-6d %-6d %-6d %9.1f %9.1f %7.2fx  (%s)\n",
               sm, sn, sk, r32.gops, r16.gops, speedup, shapes[i].desc);
    }

    // ============================================================
    // Memory footprint comparison
    // ============================================================
    printf("\n=== Memory Footprint ===\n\n");
    printf("  %-24s %10s %10s %10s\n", "Precision", "Bytes/elt", "512^3 Model", "1K^3 Model");
    printf("  %-24s %10s %10s %10s\n", "─────────", "────────", "──────────", "──────────");

    double mb_512 = (double)M * K * 2 / 1024.0;  // A+B only
    printf("  %-24s %10s %10.1f MB %10.1f MB\n", "FP32", "4", mb_512 * 4, mb_512 * 2 * 4);
    printf("  %-24s %10s %10.1f MB %10.1f MB\n", "FP16", "2", mb_512 * 2, mb_512 * 2 * 2);
    printf("  %-24s %10s %10.1f MB %10.1f MB\n", "INT8", "1", mb_512 * 1, mb_512 * 2 * 1);

    printf("\n  For a Transformer base model (~65M params):\n");
    printf("    FP32: %.0f MB   FP16: %.0f MB   INT8: %.0f MB\n",
           65.0 * 4, 65.0 * 2, 65.0 * 1);

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"precision\",\"M\":%d,\"N\":%d,\"K\":%d,"
           "\"fp32_gflops\":%.1f,\"device\":\"%s\"}\n",
           M, N, K, fp32_gops, dev_name);

    // Cleanup
    clReleaseMemObject(d_A_f32); clReleaseMemObject(d_B_f32); clReleaseMemObject(d_C_f32);
    clReleaseMemObject(d_A_f16); clReleaseMemObject(d_B_f16); clReleaseMemObject(d_C_f16);
    clReleaseMemObject(d_A_i8);  clReleaseMemObject(d_B_i8);  clReleaseMemObject(d_C_i32);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(A_f32); free(B_f32); free(C_ref); free(C_gpu);
    free(A_f16); free(B_f16); free(C_f16);
    free(A_i8); free(B_i8); free(C_i32);
    return 0;
}
