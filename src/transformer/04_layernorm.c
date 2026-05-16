// ============================================================
// Transformer Step 4: Layer Normalization
//
// LayerNorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta
//
// Applied row-wise on [rows, cols].
// Unlike BatchNorm, LayerNorm normalizes across features (cols)
// independently for each sample (row).
//
// Two implementations:
//   1. naive    — three passes (mean → var → normalize)
//   2. fused    — single pass with Welford's online algorithm and local reduction
//
// Usage:
//   ./04_layernorm [rows] [cols]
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
// Kernel: 3-pass (mean → var → norm)
// ============================================================

// Pass 1: compute mean per row
static const char *K_LN_MEAN = "\n"
"__kernel void layernorm_mean(__global const float *in,            \n"
"                             __global float *mean,                \n"
"                             const int cols) {                    \n"
"    int row = get_global_id(0);                                   \n"
"    float s = 0.0f;                                               \n"
"    for (int c = 0; c < cols; c++)                                \n"
"        s += in[row * cols + c];                                 \n"
"    mean[row] = s / (float)cols;                                  \n"
"}                                                                 \n";

// Pass 2: compute variance per row
static const char *K_LN_VAR = "\n"
"__kernel void layernorm_var(__global const float *in,             \n"
"                            __global const float *mean,           \n"
"                            __global float *var,                  \n"
"                            const int cols) {                     \n"
"    int row = get_global_id(0);                                   \n"
"    float m = mean[row];                                          \n"
"    float s = 0.0f;                                               \n"
"    for (int c = 0; c < cols; c++) {                              \n"
"        float d = in[row * cols + c] - m;                        \n"
"        s += d * d;                                               \n"
"    }                                                             \n"
"    var[row] = s / (float)cols;                                   \n"
"}                                                                 \n";

// Pass 3: normalize + scale + shift
static const char *K_LN_NORM = "\n"
"__kernel void layernorm_norm(__global const float *in,            \n"
"                             __global const float *mean,          \n"
"                             __global const float *var,           \n"
"                             __global const float *gamma,         \n"
"                             __global const float *beta,          \n"
"                             __global float *out,                 \n"
"                             const int cols,                      \n"
"                             const float eps) {                   \n"
"    int row = get_global_id(0);                                   \n"
"    float m = mean[row];                                          \n"
"    float v = var[row];                                           \n"
"    float inv_std = 1.0f / sqrt(v + eps);                        \n"
"    for (int c = 0; c < cols; c++) {                              \n"
"        float x = (in[row * cols + c] - m) * inv_std;            \n"
"        out[row * cols + c] = x * gamma[c] + beta[c];            \n"
"    }                                                             \n"
"}                                                                 \n";

// ============================================================
// Kernel: Fused LayerNorm (one workgroup per row)
// ============================================================
// Uses two-stage reduction in local memory.
// Workgroup handles one row: first reduction finds mean, second finds var,
// then normalizes.
// KERNEL_LAYERNORM_FUSED from transform_kernels.h (supports cols up to 1024)

// ============================================================
// CPU reference: LayerNorm
// ============================================================
static void layernorm_cpu(const float *in, const float *gamma, const float *beta,
                          float *out, int rows, int cols, float eps) {
    for (int r = 0; r < rows; r++) {
        // mean
        float mean = 0.0f;
        for (int c = 0; c < cols; c++) mean += in[r * cols + c];
        mean /= cols;

        // variance
        float var = 0.0f;
        for (int c = 0; c < cols; c++) {
            float d = in[r * cols + c] - mean;
            var += d * d;
        }
        var /= cols;

        // normalize + scale + shift
        float inv_std = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < cols; c++) {
            float x = (in[r * cols + c] - mean) * inv_std;
            out[r * cols + c] = x * gamma[c] + beta[c];
        }
    }
}

// ============================================================
// OpenCL setup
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
// 3-pass layernorm
// ============================================================
static double layernorm_3pass(cl_mem d_in, cl_mem d_out,
                               cl_mem d_gamma, cl_mem d_beta,
                               cl_mem d_mean, cl_mem d_var,
                               int rows, int cols, float eps) {
    cl_int err;
    cl_program prog;
    cl_kernel k_mean, k_var, k_norm;

    char combined[4096];
    snprintf(combined, sizeof(combined), "%s\n%s\n%s",
             K_LN_MEAN, K_LN_VAR, K_LN_NORM);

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

    k_mean = clCreateKernel(prog, "layernorm_mean", &err); CHECK_CL(err, "km");
    k_var  = clCreateKernel(prog, "layernorm_var", &err); CHECK_CL(err, "kv");
    k_norm = clCreateKernel(prog, "layernorm_norm", &err); CHECK_CL(err, "kn");

    // Set args
    CHECK_CL(clSetKernelArg(k_mean, 0, sizeof(cl_mem), &d_in), "m0");
    CHECK_CL(clSetKernelArg(k_mean, 1, sizeof(cl_mem), &d_mean), "m1");
    CHECK_CL(clSetKernelArg(k_mean, 2, sizeof(int), &cols), "m2");

    CHECK_CL(clSetKernelArg(k_var, 0, sizeof(cl_mem), &d_in), "v0");
    CHECK_CL(clSetKernelArg(k_var, 1, sizeof(cl_mem), &d_mean), "v1");
    CHECK_CL(clSetKernelArg(k_var, 2, sizeof(cl_mem), &d_var), "v2");
    CHECK_CL(clSetKernelArg(k_var, 3, sizeof(int), &cols), "v3");

    CHECK_CL(clSetKernelArg(k_norm, 0, sizeof(cl_mem), &d_in), "n0");
    CHECK_CL(clSetKernelArg(k_norm, 1, sizeof(cl_mem), &d_mean), "n1");
    CHECK_CL(clSetKernelArg(k_norm, 2, sizeof(cl_mem), &d_var), "n2");
    CHECK_CL(clSetKernelArg(k_norm, 3, sizeof(cl_mem), &d_gamma), "n3");
    CHECK_CL(clSetKernelArg(k_norm, 4, sizeof(cl_mem), &d_beta), "n4");
    CHECK_CL(clSetKernelArg(k_norm, 5, sizeof(cl_mem), &d_out), "n5");
    CHECK_CL(clSetKernelArg(k_norm, 6, sizeof(int), &cols), "n6");
    CHECK_CL(clSetKernelArg(k_norm, 7, sizeof(float), &eps), "n7");

    size_t g1 = align_up(rows, 64), l1 = 64;

    // Warmup
    clEnqueueNDRangeKernel(cl_queue, k_mean, 1, NULL, &g1, &l1, 0, NULL, NULL);
    clEnqueueNDRangeKernel(cl_queue, k_var,  1, NULL, &g1, &l1, 0, NULL, NULL);
    clEnqueueNDRangeKernel(cl_queue, k_norm, 1, NULL, &g1, &l1, 0, NULL, NULL);
    clFinish(cl_queue);

    // Timed
    cl_event e1, e2, e3;
    clEnqueueNDRangeKernel(cl_queue, k_mean, 1, NULL, &g1, &l1, 0, NULL, &e1);
    clEnqueueNDRangeKernel(cl_queue, k_var,  1, NULL, &g1, &l1, 1, &e1, &e2);
    clEnqueueNDRangeKernel(cl_queue, k_norm, 1, NULL, &g1, &l1, 1, &e2, &e3);
    clFinish(cl_queue);

    cl_ulong start_ns, end_ns;
    clGetEventProfilingInfo(e1, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
    clGetEventProfilingInfo(e3, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
    double ms = (end_ns - start_ns) / 1e6;

    clReleaseEvent(e1); clReleaseEvent(e2); clReleaseEvent(e3);
    clReleaseKernel(k_mean); clReleaseKernel(k_var); clReleaseKernel(k_norm);
    clReleaseProgram(prog);

    return ms;
}

// ============================================================
// Fused layernorm
// ============================================================
static double layernorm_fused(cl_mem d_in, cl_mem d_out,
                               cl_mem d_gamma, cl_mem d_beta,
                               int rows, int cols, float eps) {
    cl_int err;
    const char *k_src = KERNEL_LAYERNORM_FUSED;
    cl_program prog = clCreateProgramWithSource(cl_ctx, 1, &k_src, NULL, &err);
    CHECK_CL(err, "prog");

    int lsz = 32;
    while (lsz < cols) lsz *= 2;
    if (lsz > 256) lsz = 256;

    err = clBuildProgram(prog, 1, &cl_dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1);
        clGetProgramBuildInfo(prog, cl_dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0;
        fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }

    cl_kernel k = clCreateKernel(prog, "layernorm_fused", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &d_in), "f0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &d_gamma), "f1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &d_beta), "f2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(cl_mem), &d_out), "f3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &cols), "f4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(float), &eps), "f5");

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
    int rows = 64, cols = 512;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);

    int n = rows * cols;
    size_t bytes = n * sizeof(float);
    size_t row_bytes = rows * sizeof(float);
    float eps = 1e-5f;

    printf("=== LayerNorm Benchmark: [%d, %d] = %d elements\n\n", rows, cols, n);

    float *in    = rand_float_array(n);
    float *gamma = rand_float_array(cols);
    float *beta  = rand_float_array(cols);

    float *ref = malloc(bytes);
    float *gpu = malloc(bytes);

    layernorm_cpu(in, gamma, beta, ref, rows, cols, eps);

    cl_init();

    char name[256];
    clGetDeviceInfo(cl_dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    printf("Device: %s\n\n", name);

    cl_int err;
    cl_mem d_in    = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_gamma = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, cols * sizeof(float), NULL, &err);
    cl_mem d_beta  = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, cols * sizeof(float), NULL, &err);
    cl_mem d_out   = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    cl_mem d_mean  = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, row_bytes, NULL, &err);
    cl_mem d_var   = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, row_bytes, NULL, &err);

    clEnqueueWriteBuffer(cl_queue, d_in,    CL_TRUE, 0, bytes, in, 0, NULL, NULL);
    clEnqueueWriteBuffer(cl_queue, d_gamma, CL_TRUE, 0, cols * sizeof(float), gamma, 0, NULL, NULL);
    clEnqueueWriteBuffer(cl_queue, d_beta,  CL_TRUE, 0, cols * sizeof(float), beta, 0, NULL, NULL);

    printf("  %-20s %10s %10s %10s\n", "Method", "Time(us)", "BW(GB/s)", "Verified");
    printf("  %-20s %10s %10s %10s\n", "──────", "───────", "───────", "───────");

    // 3-pass
    double ms3 = layernorm_3pass(d_in, d_out, d_gamma, d_beta,
                                  d_mean, d_var, rows, cols, eps);
    double bw3 = (bytes * 3) / (ms3 / 1000.0) / 1e9;

    clEnqueueReadBuffer(cl_queue, d_out, CL_TRUE, 0, bytes, gpu, 0, NULL, NULL);

    float max_err3; int err_cnt3;
    compare_arrays(ref, gpu, n, &max_err3, &err_cnt3);
    printf("  %-20s %9.1fus %9.2f %9s\n",
           "3-pass", ms3 * 1000, bw3, err_cnt3 == 0 ? "PASS" : "FAIL");

    // Fused
    double ms_fused = layernorm_fused(d_in, d_out, d_gamma, d_beta,
                                       rows, cols, eps);
    double bw_fused = (bytes * 2) / (ms_fused / 1000.0) / 1e9;

    clEnqueueReadBuffer(cl_queue, d_out, CL_TRUE, 0, bytes, gpu, 0, NULL, NULL);

    float max_err_f; int err_cnt_f;
    compare_arrays(ref, gpu, n, &max_err_f, &err_cnt_f);
    printf("  %-20s %9.1fus %9.2f %9s  (%.2fx vs 3-pass)\n",
           "fused", ms_fused * 1000, bw_fused,
           err_cnt_f == 0 ? "PASS" : "FAIL",
           ms3 / ms_fused);

    // Scale test
    printf("\n=== Scale Test: rows=%d, vary cols ===\n\n", rows);
    printf("  %-8s %12s %12s %12s\n", "cols", "3pass(us)", "fused(us)", "speedup");
    printf("  %-8s %12s %12s %12s\n", "────", "────────", "────────", "───────");

    for (int c = 64; c <= 1024; c *= 2) {
        size_t cb = rows * c * sizeof(float);
        float *test_in = rand_float_array(rows * c);
        float *test_gamma = rand_float_array(c);
        float *test_beta = rand_float_array(c);

        cl_mem d_tin    = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, cb, NULL, &err);
        cl_mem d_tout   = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, cb, NULL, &err);
        cl_mem d_tgamma = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, c * sizeof(float), NULL, &err);
        cl_mem d_tbeta  = clCreateBuffer(cl_ctx, CL_MEM_READ_ONLY, c * sizeof(float), NULL, &err);
        cl_mem d_tmean  = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, rows * sizeof(float), NULL, &err);
        cl_mem d_tvar   = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, rows * sizeof(float), NULL, &err);

        clEnqueueWriteBuffer(cl_queue, d_tin,    CL_TRUE, 0, cb, test_in, 0, NULL, NULL);
        clEnqueueWriteBuffer(cl_queue, d_tgamma, CL_TRUE, 0, c * sizeof(float), test_gamma, 0, NULL, NULL);
        clEnqueueWriteBuffer(cl_queue, d_tbeta,  CL_TRUE, 0, c * sizeof(float), test_beta, 0, NULL, NULL);

        double m3 = layernorm_3pass(d_tin, d_tout, d_tgamma, d_tbeta,
                                     d_tmean, d_tvar, rows, c, eps);
        double mf = layernorm_fused(d_tin, d_tout, d_tgamma, d_tbeta,
                                     rows, c, eps);

        printf("  %-8d %11.0fus %11.0fus %11.1fx\n", c, m3 * 1000, mf * 1000, m3 / mf);

        clReleaseMemObject(d_tin); clReleaseMemObject(d_tout);
        clReleaseMemObject(d_tgamma); clReleaseMemObject(d_tbeta);
        clReleaseMemObject(d_tmean); clReleaseMemObject(d_tvar);
        free(test_in); free(test_gamma); free(test_beta);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"layernorm\",\"rows\":%d,\"cols\":%d,"
           "\"3pass_us\":%.1f,\"fused_us\":%.1f,\"speedup\":%.2f}\n",
           rows, cols, ms3 * 1000, ms_fused * 1000, ms3 / ms_fused);

    // Cleanup
    clReleaseMemObject(d_in); clReleaseMemObject(d_gamma);
    clReleaseMemObject(d_beta); clReleaseMemObject(d_out);
    clReleaseMemObject(d_mean); clReleaseMemObject(d_var);
    clReleaseCommandQueue(cl_queue); clReleaseContext(cl_ctx);
    free(in); free(gamma); free(beta); free(ref); free(gpu);

    return (err_cnt3 == 0 && err_cnt_f == 0) ? 0 : 1;
}
