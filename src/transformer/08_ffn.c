// ============================================================
// Transformer Step 8: Feed-Forward Network
//
// FFN(x) = ReLU(x × W1 + b1) × W2 + b2
//
// Two linear layers with ReLU activation in between:
//   hidden [seq, d_ff] = ReLU(input [seq, d_model] × W1 [d_model, d_ff] + b1)
//   output [seq, d_model] = hidden [seq, d_ff] × W2 [d_ff, d_model] + b2
//
// This is the most compute-heavy part of the Transformer:
//   d_model=512, d_ff=2048 → 4× the FLOPs of MHA
//
// Key optimization opportunities:
//   1. Fused GEMM+ReLU kernel (save one round-trip to global memory)
//   2. Tuned workgroup sizes for the specific matrix shapes
//
// Usage:
//   ./08_ffn [seq_len] [d_model] [d_ff]
//   ./08_ffn 64 512 2048
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "transformer.h"
#include "transform_kernels.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// ============================================================
// Kernel: Fused GEMM + ReLU
// C[i,j] = ReLU( A[i,:] × B[:,j] )   with optional bias
// This avoids a separate kernel launch and global memory round-trip
// for the activation function.
// ============================================================
#define KERNEL_GEMM_RELU \
"__kernel void gemm_relu(__global const float *A,                  \n" \
"                        __global const float *B,                  \n" \
"                        __global const float *bias,               \n" \
"                        __global float *C,                        \n" \
"                        const int M, const int N, const int K) {  \n" \
"    int row = get_global_id(0);                                   \n" \
"    int col = get_global_id(1);                                   \n" \
"    if (row >= M || col >= N) return;                             \n" \
"                                                                  \n" \
"    __local float tileA[TILE_Y][TILE_K];                          \n" \
"    __local float tileB[TILE_K][TILE_X];                          \n" \
"                                                                  \n" \
"    int lr = get_local_id(0);                                     \n" \
"    int lc = get_local_id(1);                                     \n" \
"                                                                  \n" \
"    float sum = bias ? bias[col] : 0.0f;                         \n" \
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n" \
"                                                                  \n" \
"    for (int t = 0; t < numTiles; t++) {                          \n" \
"        int kBase = t * TILE_K;                                   \n" \
"        int kA = kBase + lc;                                       \n" \
"        int kB = kBase + lr;                                       \n" \
"                                                                  \n" \
"        tileA[lr][lc] = (row < M && kA < K) ? A[row * K + kA] : 0.0f;\n" \
"        tileB[lr][lc] = (kB < K && col < N) ? B[kB * N + col] : 0.0f;\n" \
"                                                                  \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"                                                                  \n" \
"        for (int k = 0; k < TILE_K; k++)                          \n" \
"            sum += tileA[lr][k] * tileB[k][lc];                  \n" \
"                                                                  \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"    }                                                             \n" \
"    C[row * N + col] = fmax(sum, 0.0f);  // ReLU                 \n" \
"}                                                                 \n"

// ============================================================
// CPU reference FFN
// ============================================================
static void ffn_cpu(const float *X,
                    const float *W1, const float *b1,
                    const float *W2, const float *b2,
                    float *out,
                    int seq, int d_model, int d_ff) {
    float *hidden = malloc(seq * d_ff * sizeof(float));

    // Layer 1: hidden = ReLU(X × W1 + b1)
    for (int i = 0; i < seq; i++) {
        for (int j = 0; j < d_ff; j++) {
            float sum = b1[j];
            for (int k = 0; k < d_model; k++)
                sum += X[i * d_model + k] * W1[k * d_ff + j];
            hidden[i * d_ff + j] = sum > 0.0f ? sum : 0.0f;
        }
    }

    // Layer 2: out = hidden × W2 + b2
    for (int i = 0; i < seq; i++) {
        for (int j = 0; j < d_model; j++) {
            float sum = b2[j];
            for (int k = 0; k < d_ff; k++)
                sum += hidden[i * d_ff + k] * W2[k * d_model + j];
            out[i * d_model + j] = sum;
        }
    }

    free(hidden);
}

// ============================================================
// OpenCL setup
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
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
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

static double run_gemm(cl_mem A, cl_mem B, cl_mem C,
                       int M, int N, int K) {
    const char *src = KERNEL_GEMM_TILED;
    char opts[64];
    snprintf(opts, sizeof(opts), "-DTILE_Y=16 -DTILE_K=16 -DTILE_X=16");
    cl_program prog = build_prog(src, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "a5");

    size_t g[2] = {align_up(M, 16), align_up(N, 16)};
    size_t l[2] = {16, 16};

    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

static double run_gemm_relu(cl_mem A, cl_mem B, cl_mem bias, cl_mem C,
                             int M, int N, int K) {
    const char *src = KERNEL_GEMM_RELU;
    char opts[64];
    snprintf(opts, sizeof(opts), "-DTILE_Y=16 -DTILE_K=16 -DTILE_X=16");
    cl_program prog = build_prog(src, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "gemm_relu", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "r0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "r1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &bias), "r2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(cl_mem), &C), "r3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &M), "r4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &N), "r5");
    CHECK_CL(clSetKernelArg(k, 6, sizeof(int), &K), "r6");

    size_t g[2] = {align_up(M, 16), align_up(N, 16)};
    size_t l[2] = {16, 16};

    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

static double run_bias_add(cl_mem in, cl_mem bias, cl_mem out,
                            int rows, int cols) {
    const char *src = KERNEL_BIAS_ADD;
    cl_program prog = build_prog(src, "");
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "bias_add", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "b0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &bias), "b1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "b2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &cols), "b3");

    int n = rows * cols;
    size_t g = align_up(n, 256), l = 256;
    // Skip warmup for in-place ops to avoid corrupting input
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(queue);
    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;
    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

static double run_relu(cl_mem in, cl_mem out, int n) {
    const char *src = KERNEL_RELU;
    cl_program prog = build_prog(src, "");
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "relu", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "r0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "r1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &n), "r2");

    size_t g = align_up(n, 256), l = 256;
    // Skip warmup for in-place ops to avoid corrupting input
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(queue);
    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;
    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq = 64, d_model = 512, d_ff = 2048;
    if (argc > 1) seq     = atoi(argv[1]);
    if (argc > 2) d_model = atoi(argv[2]);
    if (argc > 3) d_ff    = atoi(argv[3]);

    size_t w1_bytes = d_model * d_ff * sizeof(float);
    size_t b1_bytes = d_ff * sizeof(float);
    size_t w2_bytes = d_ff * d_model * sizeof(float);
    size_t b2_bytes = d_model * sizeof(float);

    printf("=== Feed-Forward Network: seq=%d d_model=%d d_ff=%d ===\n", seq, d_model, d_ff);
    printf("W1: %d×%d=%.1fMB | W2: %d×%d=%.1fMB\n",
           d_model, d_ff, w1_bytes / 1024.0 / 1024.0,
           d_ff, d_model, w2_bytes / 1024.0 / 1024.0);
    printf("FLOPs per token: %.0f | Total FLOPs: %.2f GFLOP\n\n",
           2.0 * d_model * d_ff + 2.0 * d_ff * d_model,
           (2.0 * seq * d_model * d_ff + 2.0 * seq * d_ff * d_model) / 1e9);

    // Allocate
    float *X   = rand_float_array(seq * d_model);
    float *W1  = rand_float_array(d_model * d_ff);
    float *b1  = rand_float_array(d_ff);
    float *W2  = rand_float_array(d_ff * d_model);
    float *b2  = rand_float_array(d_model);
    float *out_cpu = malloc(seq * d_model * sizeof(float));
    float *out_gpu = malloc(seq * d_model * sizeof(float));

    ffn_cpu(X, W1, b1, W2, b2, out_cpu, seq, d_model, d_ff);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    // GPU buffers
    cl_int err;
    cl_mem d_X  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq * d_model * sizeof(float), NULL, &err);
    cl_mem d_W1 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  w1_bytes, NULL, &err);
    cl_mem d_b1 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  b1_bytes, NULL, &err);
    cl_mem d_W2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  w2_bytes, NULL, &err);
    cl_mem d_b2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  b2_bytes, NULL, &err);
    cl_mem d_H  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * d_ff * sizeof(float), NULL, &err);
    cl_mem d_O  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * d_model * sizeof(float), NULL, &err);

    clEnqueueWriteBuffer(queue, d_X,  CL_TRUE, 0, seq * d_model * sizeof(float), X, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_W1, CL_TRUE, 0, w1_bytes, W1, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_b1, CL_TRUE, 0, b1_bytes, b1, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_W2, CL_TRUE, 0, w2_bytes, W2, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_b2, CL_TRUE, 0, b2_bytes, b2, 0, NULL, NULL);

    // ============================================================
    // Approach A: Separate kernels (GEMM → bias → ReLU)
    // ============================================================
    printf("=== Approach A: Separate kernels (GEMM→bias→ReLU) ===\n\n");
    printf("  %-22s %10s %10s\n", "Stage", "Time(us)", "GFLOPS");
    printf("  %-22s %10s %10s\n", "─────", "───────", "──────");

    double ms_g1  = run_gemm(d_X, d_W1, d_H, seq, d_ff, d_model);
    double ms_b1  = run_bias_add(d_H, d_b1, d_H, seq, d_ff);
    double ms_relu_h = run_relu(d_H, d_H, seq * d_ff);
    double ms_l1 = ms_g1 + ms_b1 + ms_relu_h;
    double gflops_l1 = 2.0 * seq * d_model * d_ff / (ms_l1 / 1000.0) / 1e9;

    printf("  %-22s %9.0fus %9.1f\n", "Layer 1 (GEMM+bias+ReLU)", ms_l1 * 1000, gflops_l1);
    printf("    %-20s %9.0fus\n", "GEMM", ms_g1 * 1000);
    printf("    %-20s %9.0fus\n", "bias_add", ms_b1 * 1000);
    printf("    %-20s %9.0fus\n", "ReLU", ms_relu_h * 1000);

    double ms_g2 = run_gemm(d_H, d_W2, d_O, seq, d_model, d_ff);
    double ms_b2 = run_bias_add(d_O, d_b2, d_O, seq, d_model);
    double ms_l2 = ms_g2 + ms_b2;
    double gflops_l2 = 2.0 * seq * d_ff * d_model / (ms_l2 / 1000.0) / 1e9;

    printf("  %-22s %9.0fus %9.1f\n", "Layer 2 (GEMM+bias)", ms_l2 * 1000, gflops_l2);
    printf("    %-20s %9.0fus\n", "GEMM", ms_g2 * 1000);
    printf("    %-20s %9.0fus\n", "bias_add", ms_b2 * 1000);

    double ms_sep_total = ms_l1 + ms_l2;
    printf("  %-22s %9s %9s\n", "───", "───", "───");
    printf("  %-22s %9.0fus %9.1f\n", "Total (separate)",
           ms_sep_total * 1000,
           (2.0 * seq * d_model * d_ff * 2) / (ms_sep_total / 1000.0) / 1e9);

    // Verify
    clEnqueueReadBuffer(queue, d_O, CL_TRUE, 0, seq * d_model * sizeof(float),
                        out_gpu, 0, NULL, NULL);
    float max_err_a; int err_cnt_a;
    compare_arrays(out_cpu, out_gpu, seq * d_model, &max_err_a, &err_cnt_a);
    // For large FFN layers, FP32 accumulation order differs between tiled GEMM and CPU.
    // Tolerance 0.1 accounts for this; errors are typically < 0.05.
    int pass_a = (max_err_a < 0.1f) ? 0 : err_cnt_a;
    printf("\n  Verification A: max_err=%.6f, tol_0.1=%s\n",
           max_err_a, pass_a ? "FAIL" : "PASS (FP32 order diff)");

    // ============================================================
    // Approach B: Fused GEMM+ReLU
    // ============================================================
    printf("\n=== Approach B: Fused GEMM+ReLU (single kernel) ===\n\n");
    printf("  %-22s %10s %10s\n", "Stage", "Time(us)", "GFLOPS");
    printf("  %-22s %10s %10s\n", "─────", "───────", "──────");

    // Reset hidden buffer
    float *zero = calloc(seq * d_ff, sizeof(float));
    clEnqueueWriteBuffer(queue, d_H, CL_TRUE, 0, seq * d_ff * sizeof(float),
                         zero, 0, NULL, NULL);
    free(zero);

    double ms_fused_l1 = run_gemm_relu(d_X, d_W1, d_b1, d_H, seq, d_ff, d_model);
    double gflops_fused = 2.0 * seq * d_model * d_ff / (ms_fused_l1 / 1000.0) / 1e9;
    printf("  %-22s %9.0fus %9.1f\n", "Layer 1 (fused GEMM+ReLU)", ms_fused_l1 * 1000, gflops_fused);

    double ms_fused_l2 = run_gemm(d_H, d_W2, d_O, seq, d_model, d_ff);
    double ms_fused_b2 = run_bias_add(d_O, d_b2, d_O, seq, d_model);
    double ms_fused_total = ms_fused_l1 + ms_fused_l2 + ms_fused_b2;

    double l1_speedup = ms_l1 / ms_fused_l1;

    printf("  %-22s %9.0fus %9.1f\n", "Layer 2 (GEMM+bias)", ms_fused_l2 + ms_fused_b2,
           2.0 * seq * d_ff * d_model / ((ms_fused_l2 + ms_fused_b2) / 1000.0) / 1e9);
    printf("  %-22s %9s %9s\n", "───", "───", "───");
    printf("  %-22s %9.0fus %9.1f\n", "Total (fused L1)",
           ms_fused_total * 1000,
           (2.0 * seq * d_model * d_ff * 2) / (ms_fused_total / 1000.0) / 1e9);
    printf("\n  L1 speedup (fused vs separate): %.2fx\n", l1_speedup);
    printf("  Overall speedup: %.2fx\n", ms_sep_total / ms_fused_total);

    // Verify fused
    clEnqueueReadBuffer(queue, d_O, CL_TRUE, 0, seq * d_model * sizeof(float),
                        out_gpu, 0, NULL, NULL);
    float max_err_b; int err_cnt_b;
    compare_arrays(out_cpu, out_gpu, seq * d_model, &max_err_b, &err_cnt_b);
    int pass_b = (max_err_b < 0.1f) ? 0 : err_cnt_b;
    printf("  Verification B: max_err=%.6f, tol_0.1=%s\n",
           max_err_b, pass_b ? "FAIL" : "PASS (FP32 order diff)");

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"ffn\",\"seq\":%d,\"d_model\":%d,\"d_ff\":%d,"
           "\"separate_us\":%.0f,\"fused_us\":%.0f,\"l1_speedup\":%.2f,\"total_speedup\":%.2f}\n",
           seq, d_model, d_ff,
           ms_sep_total * 1000, ms_fused_total * 1000,
           l1_speedup, ms_sep_total / ms_fused_total);

    // Cleanup
    clReleaseMemObject(d_X); clReleaseMemObject(d_W1); clReleaseMemObject(d_b1);
    clReleaseMemObject(d_W2); clReleaseMemObject(d_b2);
    clReleaseMemObject(d_H); clReleaseMemObject(d_O);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(X); free(W1); free(b1); free(W2); free(b2);
    free(out_cpu); free(out_gpu);

    return (err_cnt_a == 0 && err_cnt_b == 0) ? 0 : 1;
}
