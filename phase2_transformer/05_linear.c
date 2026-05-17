// ============================================================
// Transformer Step 5: Linear Layer (Fully Connected)
//
// Linear(x) = x × W + b
//   where x is [batch, in_features], W is [in_features, out_features]
//
// This is the most fundamental building block — a Transformer has
// dozens of linear layers. We compose our tiled GEMM with bias_add.
//
// Key learning: how matrix shape affects performance.
// The Transformer alternates between:
//   - "tall-skinny" matrices: [seq_len ≪ d_model]
//   - "square-ish" projection within attention
//
// Usage:
//   ./05_linear [seq_len] [in_feat] [out_feat]
//   ./05_linear 64 512 2048   # FFN first layer
//   ./05_linear 64 512 512    # MHA output projection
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
// CPU reference
// ============================================================
static void linear_cpu(const float *x, const float *w, const float *b,
                       float *y, int M, int K, int N) {
    // y = x × w + b,  x:[M,K], w:[K,N], b:[N]
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = b ? b[j] : 0.0f;
            for (int k = 0; k < K; k++)
                sum += x[i * K + k] * w[k * N + j];
            y[i * N + j] = sum;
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

// ============================================================
// Run GEMM kernel, return time in ms
// ============================================================
static double run_gemm(cl_mem A, cl_mem B, cl_mem C,
                       int M, int N, int K,
                       int tile, size_t wg_x, size_t wg_y) {
    char opts[128];
    snprintf(opts, sizeof(opts), "-DTILE_Y=%d -DTILE_K=%d -DTILE_X=%d",
             tile, tile, tile);

    const char *src = KERNEL_GEMM_TILED;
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

    size_t g[2] = {align_up(M, wg_x), align_up(N, wg_y)};
    size_t l[2] = {wg_x, wg_y};

    // Warmup
    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    // Timed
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

// ============================================================
// Run bias_add, return time in ms
// ============================================================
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

    // Note: skip warmup for in-place bias_add to avoid corrupting input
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
    // Default: FFN first layer shape (most typical in Transformer)
    int M = 64, K = 512, N = 2048;
    if (argc > 1) M = atoi(argv[1]);  // seq_len / batch
    if (argc > 2) K = atoi(argv[2]);  // in_features
    if (argc > 3) N = atoi(argv[3]);  // out_features

    size_t x_bytes = M * K * sizeof(float);
    size_t w_bytes = K * N * sizeof(float);
    size_t b_bytes = N * sizeof(float);
    size_t y_bytes = M * N * sizeof(float);

    printf("=== Linear Layer: [%d,%d] × [%d,%d] + [%d] = [%d,%d] ===\n",
           M, K, K, N, N, M, N);
    printf("Weights: %.1f MB | FLOPs: %.2f GFLOP\n\n",
           (w_bytes + b_bytes) / 1024.0 / 1024.0,
           2.0 * M * K * N / 1e9);

    // Allocate
    float *x = rand_float_array(M * K);
    float *w = rand_float_array(K * N);
    float *b = rand_float_array(N);
    float *y_cpu = malloc(y_bytes);
    float *y_gpu = malloc(y_bytes);

    linear_cpu(x, w, b, y_cpu, M, K, N);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    // GPU buffers
    cl_int err;
    cl_mem d_x = clCreateBuffer(ctx, CL_MEM_READ_ONLY, x_bytes, NULL, &err);
    cl_mem d_w = clCreateBuffer(ctx, CL_MEM_READ_ONLY, w_bytes, NULL, &err);
    cl_mem d_b = clCreateBuffer(ctx, CL_MEM_READ_ONLY, b_bytes, NULL, &err);
    cl_mem d_y = clCreateBuffer(ctx, CL_MEM_READ_WRITE, y_bytes, NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(queue, d_x, CL_TRUE, 0, x_bytes, x, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_w, CL_TRUE, 0, w_bytes, w, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_b, CL_TRUE, 0, b_bytes, b, 0, NULL, NULL);

    // ============================================================
    // Benchmark: GEMM + Bias (end-to-end linear layer)
    // ============================================================
    printf("  %-16s %10s %10s %10s\n", "Stage", "Time(us)", "GFLOPS", "% of total");
    printf("  %-16s %10s %10s %10s\n", "─────", "───────", "──────", "──────────");

    double ms_gemm = run_gemm(d_x, d_w, d_y, M, N, K, 16, 16, 16);
    double gemm_gflops = 2.0 * M * K * N / (ms_gemm / 1000.0) / 1e9;
    printf("  %-16s %9.0fus %9.1f\n", "GEMM (tiled)", ms_gemm * 1000, gemm_gflops);

    double ms_bias = run_bias_add(d_y, d_b, d_y, M, N);
    printf("  %-16s %9.0fus %9s\n", "bias_add", ms_bias * 1000, "-");

    double ms_total = ms_gemm + ms_bias;
    printf("  %-16s %9.0fus %9s %9s\n", "───", "───", "───", "───");
    printf("  %-16s %9.0fus %9.1f %9s\n", "Total linear",
           ms_total * 1000,
           2.0 * M * K * N / (ms_total / 1000.0) / 1e9, "");
    printf("  %-16s %9.0fus %9s %8.0f%%\n", "  (GEMM)", ms_gemm * 1000, "",
           ms_gemm / ms_total * 100);
    printf("  %-16s %9.0fus %9s %8.0f%%\n", "  (bias)", ms_bias * 1000, "",
           ms_bias / ms_total * 100);

    // Verify
    clEnqueueReadBuffer(queue, d_y, CL_TRUE, 0, y_bytes, y_gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(y_cpu, y_gpu, M * N, &max_err, &err_cnt);
    printf("\n  Verification: max_err=%.6f, errors=%d  %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Shape sweep: vary in_features and out_features
    // ============================================================
    printf("\n=== Shape Sweep (seq_len=%d) ===\n\n", M);
    printf("  %-6s %-6s %12s %10s %10s\n",
           "in_feat", "out_feat", "Time(us)", "GFLOPS", "Eff BW");
    printf("  %-6s %-6s %12s %10s %10s\n",
           "───────", "───────", "───────", "──────", "──────");

    struct { int k; int n; const char *label; } shapes[] = {
        {512,  512,  "MHA Q/K/V/O proj"},
        {512,  2048, "FFN up-proj"},
        {2048, 512,  "FFN down-proj"},
        {64,   64,   "small attn score"},
        {0, 0, NULL}
    };

    for (int i = 0; shapes[i].label; i++) {
        int kk = shapes[i].k, nn = shapes[i].n;
        size_t xb = M * kk * sizeof(float);
        size_t wb = kk * nn * sizeof(float);
        size_t yb = M * nn * sizeof(float);

        float *tx = rand_float_array(M * kk);
        float *tw = rand_float_array(kk * nn);
        float *tref = malloc(yb);

        cl_mem dx = clCreateBuffer(ctx, CL_MEM_READ_ONLY, xb, NULL, &err);
        cl_mem dw = clCreateBuffer(ctx, CL_MEM_READ_ONLY, wb, NULL, &err);
        cl_mem dy = clCreateBuffer(ctx, CL_MEM_READ_WRITE, yb, NULL, &err);

        clEnqueueWriteBuffer(queue, dx, CL_TRUE, 0, xb, tx, 0, NULL, NULL);
        clEnqueueWriteBuffer(queue, dw, CL_TRUE, 0, wb, tw, 0, NULL, NULL);

        double ms = run_gemm(dx, dw, dy, M, nn, kk, 16, 16, 16);
        double gflops = 2.0 * M * kk * nn / (ms / 1000.0) / 1e9;
        double bw = (xb + wb + yb) / (ms / 1000.0) / 1e9;

        printf("  %-6d %-6d %11.0fus %9.1f %9.1f GB/s  (%s)\n",
               kk, nn, ms * 1000, gflops, bw, shapes[i].label);

        clEnqueueReadBuffer(queue, dy, CL_TRUE, 0, yb, tref, 0, NULL, NULL);
        // Quick sanity: first element non-zero
        printf("    sample: y[0]=%.4f\n", tref[0]);

        clReleaseMemObject(dx); clReleaseMemObject(dw); clReleaseMemObject(dy);
        free(tx); free(tw); free(tref);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"linear\",\"M\":%d,\"K\":%d,\"N\":%d,"
           "\"gemm_us\":%.0f,\"bias_us\":%.0f,\"total_us\":%.0f}\n",
           M, K, N, ms_gemm * 1000, ms_bias * 1000, ms_total * 1000);

    // Cleanup
    clReleaseMemObject(d_x); clReleaseMemObject(d_w);
    clReleaseMemObject(d_b); clReleaseMemObject(d_y);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(x); free(w); free(b); free(y_cpu); free(y_gpu);

    return (err_cnt == 0) ? 0 : 1;
}
