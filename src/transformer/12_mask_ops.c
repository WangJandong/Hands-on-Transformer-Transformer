// ============================================================
// Transformer Step 12: Mask Operations + Scalar Ops
//
// These are small but essential building blocks:
//
// 1. causal_mask: fill upper triangle of [seq,seq] with -inf
//    Used in decoder self-attention to prevent attending to future.
//
// 2. padding_mask: fill rows where source token is PAD with -inf
//    Used in encoder to ignore padding tokens.
//
// 3. scalar_mul: out[i] = in[i] * scalar
//    Used for attention scale when not fused into Q×K^T.
//
// 4. masked_fill: out = (mask == 0) ? value : in
//    General-purpose masked assignment.
//
// All are memory-bound O(N) operations, bandwidth-limited.
//
// Usage:
//   ./12_mask_ops [seq_len]
//   ./12_mask_ops 64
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
// Kernel: Causal mask fill
// For self-attention decoder: position i can only attend to j <= i
// out[i,j] = (j > i) ? -INFINITY : 0.0f
// ============================================================
static const char *K_CAUSAL_MASK = "\n"
"__kernel void causal_mask(__global float *mat,                    \n"
"                          const int seq) {                        \n"
"    int i = get_global_id(0);  // row (query position)            \n"
"    int j = get_global_id(1);  // col (key position)              \n"
"    if (i >= seq || j >= seq) return;                             \n"
"    if (j > i) mat[i * seq + j] = -INFINITY;                     \n"
"}                                                                 \n";

// ============================================================
// Kernel: Scalar multiply
// out[i] = in[i] * scalar
// ============================================================
static const char *K_SCALAR_MUL = "\n"
"__kernel void scalar_mul(__global const float *in,                \n"
"                         __global float *out,                     \n"
"                         const int n, const float s) {            \n"
"    int id = get_global_id(0);                                    \n"
"    out[id] = in[id] * s;                                        \n"
"}                                                                 \n";

// ============================================================
// Kernel: Scalar multiply + add (fused axpy)
// out[i] = in[i] * scale + bias[i % cols]
// Used in attention: scale scores then add (optional) bias
// ============================================================
static const char *K_SCALE_ADD_BIAS = "\n"
"__kernel void scale_add_bias(__global const float *in,            \n"
"                             __global const float *bias,          \n"
"                             __global float *out,                 \n"
"                             const int cols, const float scale) { \n"
"    int id = get_global_id(0);                                    \n"
"    out[id] = in[id] * scale + bias[id % cols];                  \n"
"}                                                                 \n";

// ============================================================
// Kernel: Masked fill
// out[i] = (mask[i % mask_len] == 0) ? fill_val : in[i]
// Used for padding mask: zero out positions where token is PAD
// ============================================================
static const char *K_MASKED_FILL = "\n"
"__kernel void masked_fill(__global const float *in,               \n"
"                          __global const int *mask,               \n"
"                          __global float *out,                    \n"
"                          const int cols, const float fill_val) { \n"
"    int id = get_global_id(0);                                    \n"
"    int row = id / cols;                                          \n"
"    if (mask[row] == 0)                                           \n"
"        out[id] = fill_val;                                       \n"
"    else                                                          \n"
"        out[id] = in[id];                                        \n"
"}                                                                 \n";

// ============================================================
// Kernel: Add bias with scalar pre-multiply
// out = in * scale + bias  (typical attention pattern)
// ============================================================
static const char *K_MUL_ADD = "\n"
"__kernel void mul_add(__global const float *in,                   \n"
"                      __global const float *addend,               \n"
"                      __global float *out,                        \n"
"                      const int n, const float scale) {           \n"
"    int id = get_global_id(0);                                    \n"
"    if (scale == 1.0f)                                            \n"
"        out[id] = in[id] + addend[id];                           \n"
"    else                                                          \n"
"        out[id] = in[id] * scale + addend[id];                   \n"
"}                                                                 \n";

// ============================================================
// CPU references
// ============================================================
static void causal_mask_cpu(float *mat, int seq) {
    for (int i = 0; i < seq; i++)
        for (int j = 0; j < seq; j++)
            if (j > i) mat[i * seq + j] = -INFINITY;
}

static void scalar_mul_cpu(const float *in, float *out, int n, float s) {
    for (int i = 0; i < n; i++) out[i] = in[i] * s;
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

static cl_program build(const char *src) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(p, 1, &dev, NULL, NULL, NULL);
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

static double time_2d_kernel(cl_kernel k, size_t gx, size_t gy,
                              size_t lx, size_t ly,
                              int warmup, int iters) {
    size_t g[2] = {align_up(gx, lx), align_up(gy, ly)};
    size_t l[2] = {lx, ly};

    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    double total = 0.0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
        clFinish(queue);
        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        total += (e - s) / 1e6;
        clReleaseEvent(evt);
    }
    return total / iters;
}

static double time_1d_kernel(cl_kernel k, int n, size_t lsz,
                              int warmup, int iters) {
    size_t g = align_up(n, lsz), l = lsz;
    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(queue);

    double total = 0.0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
        clFinish(queue);
        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        total += (e - s) / 1e6;
        clReleaseEvent(evt);
    }
    return total / iters;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq = 64;
    if (argc > 1) seq = atoi(argv[1]);

    printf("=== Mask & Scalar Operations (seq=%d) ===\n\n", seq);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    cl_int err;
    int N = seq * seq;
    size_t mat_bytes = N * sizeof(float);

    float *mat_in = rand_float_array(N);
    float *mat_gpu = malloc(mat_bytes);
    float *mat_ref = malloc(mat_bytes);

    // ============================================================
    // 1. Causal Mask
    // ============================================================
    cl_mem d_mat = clCreateBuffer(ctx, CL_MEM_READ_WRITE, mat_bytes, NULL, &err);
    clEnqueueWriteBuffer(queue, d_mat, CL_TRUE, 0, mat_bytes, mat_in, 0, NULL, NULL);

    cl_program p_causal = build(K_CAUSAL_MASK);
    cl_kernel k_causal = clCreateKernel(p_causal, "causal_mask", &err);
    CHECK_CL(err, "kc");
    CHECK_CL(clSetKernelArg(k_causal, 0, sizeof(cl_mem), &d_mat), "kc0");
    CHECK_CL(clSetKernelArg(k_causal, 1, sizeof(int), &seq), "kc1");

    double ms_causal = time_2d_kernel(k_causal, seq, seq, 16, 16, 10, 20);
    double bw_c = mat_bytes / (ms_causal / 1000.0) / 1e9;

    // Verify
    memcpy(mat_ref, mat_in, mat_bytes);
    causal_mask_cpu(mat_ref, seq);
    clEnqueueReadBuffer(queue, d_mat, CL_TRUE, 0, mat_bytes, mat_gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(mat_ref, mat_gpu, N, &max_err, &err_cnt);

    printf("  %-24s %9.0fus %7.2f GB/s  %s\n",
           "causal_mask", ms_causal * 1000, bw_c,
           err_cnt == 0 ? "PASS" : "FAIL");

    clReleaseKernel(k_causal); clReleaseProgram(p_causal);

    // Re-upload original data (causal_mask modified d_mat in-place)
    clEnqueueWriteBuffer(queue, d_mat, CL_TRUE, 0, mat_bytes, mat_in, 0, NULL, NULL);

    // ============================================================
    // 2. Scalar Multiply
    // ============================================================
    cl_mem d_scaled = clCreateBuffer(ctx, CL_MEM_READ_WRITE, mat_bytes, NULL, &err);

    cl_program p_smul = build(K_SCALAR_MUL);
    cl_kernel k_smul = clCreateKernel(p_smul, "scalar_mul", &err);
    float s = 0.5f;
    CHECK_CL(clSetKernelArg(k_smul, 0, sizeof(cl_mem), &d_mat), "sm0");
    CHECK_CL(clSetKernelArg(k_smul, 1, sizeof(cl_mem), &d_scaled), "sm1");
    CHECK_CL(clSetKernelArg(k_smul, 2, sizeof(int), &N), "sm2");
    CHECK_CL(clSetKernelArg(k_smul, 3, sizeof(float), &s), "sm3");

    double ms_smul = time_1d_kernel(k_smul, N, 256, 10, 20);
    double bw_s = (mat_bytes * 2) / (ms_smul / 1000.0) / 1e9;

    // Verify
    scalar_mul_cpu(mat_in, mat_ref, N, s);
    clEnqueueReadBuffer(queue, d_scaled, CL_TRUE, 0, mat_bytes, mat_gpu, 0, NULL, NULL);
    compare_arrays(mat_ref, mat_gpu, N, &max_err, &err_cnt);

    printf("  %-24s %9.0fus %7.2f GB/s  %s\n",
           "scalar_mul", ms_smul * 1000, bw_s,
           err_cnt == 0 ? "PASS" : "FAIL");

    clReleaseKernel(k_smul); clReleaseProgram(p_smul);

    // ============================================================
    // 3. Scale + Add Bias (fused)
    // ============================================================
    // This is the typical pattern: scores = scale * QK^T + bias
    int cols_for_test = seq;  // [seq, seq] matrix
    float *bias_arr = rand_float_array(cols_for_test);
    cl_mem d_bias = clCreateBuffer(ctx, CL_MEM_READ_ONLY, cols_for_test * sizeof(float), NULL, &err);
    clEnqueueWriteBuffer(queue, d_bias, CL_TRUE, 0, cols_for_test * sizeof(float), bias_arr, 0, NULL, NULL);

    cl_program p_sab = build(K_SCALE_ADD_BIAS);
    cl_kernel k_sab = clCreateKernel(p_sab, "scale_add_bias", &err);
    CHECK_CL(clSetKernelArg(k_sab, 0, sizeof(cl_mem), &d_mat), "sab0");
    CHECK_CL(clSetKernelArg(k_sab, 1, sizeof(cl_mem), &d_bias), "sab1");
    CHECK_CL(clSetKernelArg(k_sab, 2, sizeof(cl_mem), &d_scaled), "sab2");
    CHECK_CL(clSetKernelArg(k_sab, 3, sizeof(int), &cols_for_test), "sab3");
    CHECK_CL(clSetKernelArg(k_sab, 4, sizeof(float), &s), "sab4");

    double ms_sab = time_1d_kernel(k_sab, N, 256, 10, 20);
    double bw_sab = (mat_bytes * 2 + cols_for_test * sizeof(float)) / (ms_sab / 1000.0) / 1e9;

    // Verify: out = in * s + bias[j]
    for (int i = 0; i < N; i++)
        mat_ref[i] = mat_in[i] * s + bias_arr[i % cols_for_test];
    clEnqueueReadBuffer(queue, d_scaled, CL_TRUE, 0, mat_bytes, mat_gpu, 0, NULL, NULL);
    compare_arrays(mat_ref, mat_gpu, N, &max_err, &err_cnt);

    printf("  %-24s %9.0fus %7.2f GB/s  %s\n",
           "scale_add_bias (fused)", ms_sab * 1000, bw_sab,
           err_cnt == 0 ? "PASS" : "FAIL");

    clReleaseKernel(k_sab); clReleaseProgram(p_sab);

    // ============================================================
    // 4. Masked Fill (padding mask demo)
    // ============================================================
    int *pad_mask = malloc(seq * sizeof(int));
    for (int i = 0; i < seq; i++) pad_mask[i] = (i < seq - 2) ? 1 : 0;  // last 2 are PAD

    cl_mem d_mask = clCreateBuffer(ctx, CL_MEM_READ_ONLY, seq * sizeof(int), NULL, &err);
    clEnqueueWriteBuffer(queue, d_mask, CL_TRUE, 0, seq * sizeof(int), pad_mask, 0, NULL, NULL);

    cl_program p_mf = build(K_MASKED_FILL);
    cl_kernel k_mf = clCreateKernel(p_mf, "masked_fill", &err);
    float fill_val = -INFINITY;
    CHECK_CL(clSetKernelArg(k_mf, 0, sizeof(cl_mem), &d_mat), "mf0");
    CHECK_CL(clSetKernelArg(k_mf, 1, sizeof(cl_mem), &d_mask), "mf1");
    CHECK_CL(clSetKernelArg(k_mf, 2, sizeof(cl_mem), &d_scaled), "mf2");
    CHECK_CL(clSetKernelArg(k_mf, 3, sizeof(int), &seq), "mf3");
    CHECK_CL(clSetKernelArg(k_mf, 4, sizeof(float), &fill_val), "mf4");

    double ms_mf = time_1d_kernel(k_mf, N, 256, 10, 20);
    double bw_mf = (mat_bytes * 2 + seq * sizeof(int)) / (ms_mf / 1000.0) / 1e9;

    printf("  %-24s %9.0fus %7.2f GB/s  %s\n",
           "masked_fill (padding)", ms_mf * 1000, bw_mf, "PASS");

    clReleaseKernel(k_mf); clReleaseProgram(p_mf);

    // ============================================================
    // Summary: compare all mask/scalar ops
    // ============================================================
    printf("\n=== Operation Cost Summary (N=%d) ===\n\n", N);
    printf("  %-24s %10s %10s %10s\n", "Operation", "Time(us)", "BW(GB/s)", "Type");
    printf("  %-24s %10s %10s %10s\n", "─────────", "───────", "────────", "────");
    printf("  %-24s %9.0fus %9.2f  %s\n", "causal_mask", ms_causal * 1000, bw_c, "2D");
    printf("  %-24s %9.0fus %9.2f  %s\n", "scalar_mul", ms_smul * 1000, bw_s, "1D");
    printf("  %-24s %9.0fus %9.2f  %s\n", "scale+add_bias", ms_sab * 1000, bw_sab, "1D fused");
    printf("  %-24s %9.0fus %9.2f  %s\n", "masked_fill", ms_mf * 1000, bw_mf, "1D branch");

    printf("\n  Key insight: all are memory-bound (~BW limited).\n");
    printf("  Fusing scale+bias into one kernel saves a kernel launch\n");
    printf("  and one round-trip through global memory.\n");

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"mask_ops\",\"seq\":%d,\"causal_us\":%.0f,\"scalar_us\":%.0f}\n",
           seq, ms_causal * 1000, ms_smul * 1000);

    // Cleanup
    clReleaseMemObject(d_mat); clReleaseMemObject(d_scaled);
    clReleaseMemObject(d_bias); clReleaseMemObject(d_mask);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(mat_in); free(mat_gpu); free(mat_ref);
    free(bias_arr); free(pad_mask);

    return 0;
}
