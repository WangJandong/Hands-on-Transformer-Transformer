// ============================================================
// Transformer Step 3: Softmax (numerically stable)
//
// softmax(x_i) = exp(x_i - max) / sum(exp(x_j - max))
//
// Applied row-wise on a 2D tensor [rows, cols].
// The max-subtract trick prevents overflow from large exponents.
//
// Three implementations:
//   1. naive_3pass — three kernel launches (max → exp+sum → normalize)
//   2. online      — single-pass per row using parallel reduction
//   3. fused       — workgroup handles a row, reduces max/sum with local memory
//
// In the Transformer, softmax operates on attention scores [seq, seq],
// typically seq_len ∈ [10, 128] at inference, so cols is small.
//
// Usage:
//   ./03_softmax [rows] [cols]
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
// Kernel: 3-pass softmax (simplest, separates concerns)
// ============================================================

// Pass 1: find max per row → output [rows]
static const char *K_SOFTMAX_MAX = "\n"
"__kernel void softmax_max(__global const float *in,               \n"
"                          __global float *row_max,                \n"
"                          const int cols) {                       \n"
"    int row = get_global_id(0);                                   \n"
"    float m = in[row * cols];                                     \n"
"    for (int c = 1; c < cols; c++) {                              \n"
"        float v = in[row * cols + c];                             \n"
"        if (v > m) m = v;                                        \n"
"    }                                                             \n"
"    row_max[row] = m;                                             \n"
"}                                                                 \n";

// Pass 2: exp(x - max) and compute sum per row
static const char *K_SOFTMAX_EXP_SUM = "\n"
"__kernel void softmax_exp_sum(__global const float *in,           \n"
"                              __global const float *row_max,      \n"
"                              __global float *out,                \n"
"                              __global float *row_sum,            \n"
"                              const int cols) {                   \n"
"    int row = get_global_id(0);                                   \n"
"    float m = row_max[row];                                       \n"
"    float s = 0.0f;                                               \n"
"    for (int c = 0; c < cols; c++) {                              \n"
"        float v = exp(in[row * cols + c] - m);                   \n"
"        out[row * cols + c] = v;                                  \n"
"        s += v;                                                   \n"
"    }                                                             \n"
"    row_sum[row] = s;                                             \n"
"}                                                                 \n";

// Pass 3: divide by sum
static const char *K_SOFTMAX_DIV = "\n"
"__kernel void softmax_div(__global float *out,                    \n"
"                          __global const float *row_sum,          \n"
"                          const int cols) {                       \n"
"    int row = get_global_id(0);                                   \n"
"    float s = row_sum[row];                                       \n"
"    for (int c = 0; c < cols; c++)                                \n"
"        out[row * cols + c] /= s;                                 \n"
"}                                                                 \n";

// ============================================================
// Kernel: Fused softmax (one kernel per row, uses local reduction)
// ============================================================
// Workgroup handles one row. First finds max (reduction),
// then computes exp+sum (reduction), then normalizes.
// workgroup size must be >= cols.
// KERNEL_SOFTMAX_FUSED from transform_kernels.h (supports cols up to 1024)

// ============================================================
// CPU reference: stable softmax
// ============================================================
static void softmax_cpu(const float *in, float *out, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        // find max
        float m = in[r * cols];
        for (int c = 1; c < cols; c++) {
            if (in[r * cols + c] > m) m = in[r * cols + c];
        }
        // exp + sum
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = expf(in[r * cols + c] - m);
            out[r * cols + c] = v;
            sum += v;
        }
        // normalize
        for (int c = 0; c < cols; c++) {
            out[r * cols + c] /= sum;
        }
    }
}

// ============================================================
// OpenCL helpers
// ============================================================
static cl_context cl_ctx;
static cl_command_queue cl_queue;
static cl_device_id cl_dev;

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &cl_dev, NULL), "dev");
    cl_ctx = clCreateContext(NULL, 1, &cl_dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    cl_queue = clCreateCommandQueueWithProperties(cl_ctx, cl_dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
    CHECK_CL(err, "q");
}

// ============================================================
// 3-pass softmax
// ============================================================
static double softmax_3pass(cl_mem d_in, cl_mem d_out,
                             cl_mem d_max, cl_mem d_sum,
                             int rows, int cols) {
    cl_int err;
    cl_program prog;
    cl_kernel k_max, k_exp, k_div;

    // Build all three kernels from combined source
    char combined[4096];
    snprintf(combined, sizeof(combined), "%s\n%s\n%s",
             K_SOFTMAX_MAX, K_SOFTMAX_EXP_SUM, K_SOFTMAX_DIV);

    const char *src = combined;
    prog = clCreateProgramWithSource(cl_ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(prog, 1, &cl_dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1);
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0;
        fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }

    k_max = clCreateKernel(prog, "softmax_max", &err); CHECK_CL(err, "kmax");
    k_exp = clCreateKernel(prog, "softmax_exp_sum", &err); CHECK_CL(err, "kexp");
    k_div = clCreateKernel(prog, "softmax_div", &err); CHECK_CL(err, "kdiv");

    // Set args
    CHECK_CL(clSetKernelArg(k_max, 0, sizeof(cl_mem), &d_in), "max0");
    CHECK_CL(clSetKernelArg(k_max, 1, sizeof(cl_mem), &d_max), "max1");
    CHECK_CL(clSetKernelArg(k_max, 2, sizeof(int), &cols), "max2");

    CHECK_CL(clSetKernelArg(k_exp, 0, sizeof(cl_mem), &d_in), "exp0");
    CHECK_CL(clSetKernelArg(k_exp, 1, sizeof(cl_mem), &d_max), "exp1");
    CHECK_CL(clSetKernelArg(k_exp, 2, sizeof(cl_mem), &d_out), "exp2");
    CHECK_CL(clSetKernelArg(k_exp, 3, sizeof(cl_mem), &d_sum), "exp3");
    CHECK_CL(clSetKernelArg(k_exp, 4, sizeof(int), &cols), "exp4");

    CHECK_CL(clSetKernelArg(k_div, 0, sizeof(cl_mem), &d_out), "div0");
    CHECK_CL(clSetKernelArg(k_div, 1, sizeof(cl_mem), &d_sum), "div1");
    CHECK_CL(clSetKernelArg(k_div, 2, sizeof(int), &cols), "div2");

    size_t g1 = align_up(rows, 64), l1 = 64;

    // Warmup
    clEnqueueNDRangeKernel(cl_queue, k_max, 1, NULL, &g1, &l1, 0, NULL, NULL);
    clEnqueueNDRangeKernel(cl_queue, k_exp, 1, NULL, &g1, &l1, 0, NULL, NULL);
    clEnqueueNDRangeKernel(cl_queue, k_div, 1, NULL, &g1, &l1, 0, NULL, NULL);
    clFinish(cl_queue);

    // Timed — full pipeline
    cl_event e1, e2, e3;
    clEnqueueNDRangeKernel(cl_queue, k_max, 1, NULL, &g1, &l1, 0, NULL, &e1);
    clEnqueueNDRangeKernel(cl_queue, k_exp, 1, NULL, &g1, &l1, 1, &e1, &e2);
    clEnqueueNDRangeKernel(cl_queue, k_div, 1, NULL, &g1, &l1, 1, &e2, &e3);
    clFinish(cl_queue);

    cl_ulong start_ns, end_ns;
    clGetEventProfilingInfo(e1, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
    clGetEventProfilingInfo(e3, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
    double ms = (end_ns - start_ns) / 1e6;

    clReleaseEvent(e1); clReleaseEvent(e2); clReleaseEvent(e3);
    clReleaseKernel(k_max); clReleaseKernel(k_exp); clReleaseKernel(k_div);
    clReleaseProgram(prog);

    return ms;
}

// ============================================================
// Fused softmax
// ============================================================
static double softmax_fused(cl_mem d_in, cl_mem d_out, int rows, int cols) {
    cl_int err;
    const char *k_src = KERNEL_SOFTMAX_FUSED;
    cl_program prog = clCreateProgramWithSource(cl_ctx, 1, &k_src, NULL, &err);
    CHECK_CL(err, "prog");

    // Need workgroup size >= cols for reduction; use next power of 2
    int lsz = 32;
    while (lsz < cols) lsz *= 2;
    if (lsz > 256) lsz = 256;  // cap at 256

    char opts[32];
    snprintf(opts, sizeof(opts), "-DLSZ=%d", lsz);
    err = clBuildProgram(prog, 1, &cl_dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1);
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0;
        fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }

    cl_kernel k = clCreateKernel(prog, "softmax_fused", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &d_in), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &d_out), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &cols), "a2");

    size_t g = rows * lsz, l = lsz;

    // Warmup
    clEnqueueNDRangeKernel(cl_queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(cl_queue);

    // Timed
    cl_event evt;
    clEnqueueNDRangeKernel(cl_queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(cl_queue);

    cl_ulong start_ns, end_ns;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
    double ms = (end_ns - start_ns) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);

    return ms;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    // Typical attention score shapes: [seq_len, seq_len]
    int rows = 64, cols = 64;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);

    int n = rows * cols;
    size_t bytes = n * sizeof(float);
    size_t row_bytes = rows * sizeof(float);

    printf("=== Softmax Benchmark: [%d, %d] = %d elements\n\n", rows, cols, n);

    float *in  = rand_float_array(n);
    // Scale inputs to reasonable range for softmax
    for (int i = 0; i < n; i++) in[i] = (in[i] - 0.5f) * 10.0f;

    float *ref = malloc(bytes);
    float *gpu = malloc(bytes);

    softmax_cpu(in, ref, rows, cols);

    cl_init();

    char name[256];
    clGetDeviceInfo(cl_dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    printf("Device: %s\n\n", name);

    cl_int err;
    cl_mem d_in  = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_out = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    cl_mem d_max = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, row_bytes, NULL, &err);
    cl_mem d_sum = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, row_bytes, NULL, &err);

    clEnqueueWriteBuffer(cl_queue, d_in, CL_TRUE, 0, bytes, in, 0, NULL, NULL);

    // --- 3-pass softmax ---
    printf("  %-20s %10s %10s %10s\n", "Method", "Time(us)", "BW(GB/s)", "Verified");
    printf("  %-20s %10s %10s %10s\n", "──────", "───────", "───────", "───────");

    double ms3 = softmax_3pass(d_in, d_out, d_max, d_sum, rows, cols);
    double bw3 = (bytes * 3) / (ms3 / 1000.0) / 1e9;  // read in + write intermediate + read

    clEnqueueReadBuffer(cl_queue, d_out, CL_TRUE, 0, bytes, gpu, 0, NULL, NULL);

    float max_err3; int err_cnt3;
    compare_arrays(ref, gpu, n, &max_err3, &err_cnt3);

    printf("  %-20s %9.1fus %9.2f %9s\n",
           "3-pass", ms3 * 1000, bw3, err_cnt3 == 0 ? "PASS" : "FAIL");

    // --- Fused softmax ---
    double ms_fused = softmax_fused(d_in, d_out, rows, cols);
    double bw_fused = (bytes * 2) / (ms_fused / 1000.0) / 1e9;  // read once, write once

    clEnqueueReadBuffer(cl_queue, d_out, CL_TRUE, 0, bytes, gpu, 0, NULL, NULL);

    float max_err_f; int err_cnt_f;
    compare_arrays(ref, gpu, n, &max_err_f, &err_cnt_f);

    printf("  %-20s %9.1fus %9.2f %9s  (%.2fx vs 3-pass)\n",
           "fused", ms_fused * 1000, bw_fused,
           err_cnt_f == 0 ? "PASS" : "FAIL",
           ms3 / ms_fused);

    // --- Scale test: vary cols (seq_len) ---
    printf("\n=== Scale Test: rows=%d, vary cols ===\n\n", rows);
    printf("  %-8s %12s %12s %12s\n", "cols", "3pass(us)", "fused(us)", "speedup");
    printf("  %-8s %12s %12s %12s\n", "────", "────────", "────────", "───────");

    for (int c = 16; c <= 256; c *= 2) {
        // Resize input for this test
        size_t cb = rows * c * sizeof(float);
        float *test_in = rand_float_array(rows * c);
        for (int i = 0; i < rows * c; i++) test_in[i] = (test_in[i] - 0.5f) * 10.0f;

        cl_mem d_tin  = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, cb, NULL, &err);
        cl_mem d_tout = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, cb, NULL, &err);
        cl_mem d_tmax = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, rows * sizeof(float), NULL, &err);
        cl_mem d_tsum = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, rows * sizeof(float), NULL, &err);

        clEnqueueWriteBuffer(cl_queue, d_tin, CL_TRUE, 0, cb, test_in, 0, NULL, NULL);

        double m3 = softmax_3pass(d_tin, d_tout, d_tmax, d_tsum, rows, c);
        double mf = softmax_fused(d_tin, d_tout, rows, c);

        printf("  %-8d %11.0fus %11.0fus %11.1fx\n", c, m3 * 1000, mf * 1000, m3 / mf);

        clReleaseMemObject(d_tin); clReleaseMemObject(d_tout);
        clReleaseMemObject(d_tmax); clReleaseMemObject(d_tsum);
        free(test_in);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"softmax\",\"rows\":%d,\"cols\":%d," \
           "\"3pass_us\":%.1f,\"fused_us\":%.1f,\"speedup\":%.2f}\n",
           rows, cols, ms3 * 1000, ms_fused * 1000, ms3 / ms_fused);

    // Cleanup
    clReleaseMemObject(d_in); clReleaseMemObject(d_out);
    clReleaseMemObject(d_max); clReleaseMemObject(d_sum);
    clReleaseCommandQueue(cl_queue); clReleaseContext(cl_ctx);
    free(in); free(ref); free(gpu);

    return (err_cnt3 == 0 && err_cnt_f == 0) ? 0 : 1;
}
