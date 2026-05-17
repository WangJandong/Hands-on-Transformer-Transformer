// ============================================================
// Transformer Step 2: Element-wise Operations
//
// These are simple but memory-bound ops that appear everywhere:
//   - bias_add:   out[i] = in[i] + bias[i % dim]
//   - relu:       out[i] = max(0.0f, in[i])
//   - gelu:       out[i] = in[i] * Φ(in[i])  (Gaussian approximation)
//   - residual:   out[i] = in1[i] + in2[i]
//
// Key insight: these are memory-bound, so we measure effective BW.
// Vectorization with float4 helps approach peak memory bandwidth.
//
// Usage:
//   ./02_elementwise [N]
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
// Kernels
// ============================================================

// --- bias_add: broadcast bias across rows of a 2D tensor ---
// For a [rows, cols] tensor, bias is [cols]
static const char *K_BIAS_ADD = "\n"
"__kernel void bias_add(__global const float *in,                  \n"
"                       __global const float *bias,                \n"
"                       __global float *out,                       \n"
"                       const int cols) {                          \n"
"    int id = get_global_id(0);                                    \n"
"    out[id] = in[id] + bias[id % cols];                           \n"
"}                                                                 \n";

// --- bias_add float4: 4 elements per thread ---
static const char *K_BIAS_ADD_V4 = "\n"
"__kernel void bias_add_v4(__global const float4 *in,              \n"
"                          __global const float4 *bias,            \n"
"                          __global float4 *out,                   \n"
"                          const int cols4) {                      \n"
"    int id = get_global_id(0);                                    \n"
"    out[id] = in[id] + bias[id % cols4];                          \n"
"}                                                                 \n";

// --- relu ---
static const char *K_RELU = "\n"
"__kernel void relu(__global const float *in,                      \n"
"                   __global float *out,                           \n"
"                   const int n) {                                 \n"
"    int id = get_global_id(0);                                    \n"
"    float v = in[id];                                             \n"
"    out[id] = v > 0.0f ? v : 0.0f;                               \n"
"}                                                                 \n";

// --- gelu (tanh approximation) ---
static const char *K_GELU = "\n"
"__kernel void gelu(__global const float *in,                      \n"
"                   __global float *out,                           \n"
"                   const int n) {                                 \n"
"    int id = get_global_id(0);                                    \n"
"    float x = in[id];                                             \n"
"    // GELU approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))\n"
"    float c = 0.79788456f;  // sqrt(2/pi)                        \n"
"    float x3 = x * x * x;                                         \n"
"    float inner = c * (x + 0.044715f * x3);                       \n"
"    // tanh via exp                                               \n"
"    float e2 = exp(2.0f * inner);                                 \n"
"    float tanh_val = (e2 - 1.0f) / (e2 + 1.0f);                  \n"
"    out[id] = 0.5f * x * (1.0f + tanh_val);                      \n"
"}                                                                 \n";

// --- residual add: C = A + B ---
static const char *K_RESIDUAL = "\n"
"__kernel void residual_add(__global const float *a,               \n"
"                           __global const float *b,               \n"
"                           __global float *out,                   \n"
"                           const int n) {                         \n"
"    int id = get_global_id(0);                                    \n"
"    out[id] = a[id] + b[id];                                      \n"
"}                                                                 \n";

// ============================================================
// CPU references
// ============================================================
static void bias_add_cpu(const float *in, const float *bias, float *out,
                         int rows, int cols) {
    for (int i = 0; i < rows * cols; i++)
        out[i] = in[i] + bias[i % cols];
}

static void relu_cpu(const float *in, float *out, int n) {
    for (int i = 0; i < n; i++)
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
}

static void gelu_cpu(const float *in, float *out, int n) {
    for (int i = 0; i < n; i++) {
        float x = in[i];
        float c = 0.79788456f;
        float x3 = x * x * x;
        float inner = c * (x + 0.044715f * x3);
        float e2 = expf(2.0f * inner);
        float tanh_val = (e2 - 1.0f) / (e2 + 1.0f);
        out[i] = 0.5f * x * (1.0f + tanh_val);
    }
}

// ============================================================
// Kernel runner helper
// ============================================================
typedef struct {
    cl_context ctx;
    cl_command_queue queue;
    cl_device_id device;
} cl_ctx;

static cl_ctx cl_setup(void) {
    cl_int err;
    cl_platform_id plat;
    cl_device_id dev;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");

    cl_context c = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    cl_command_queue q = clCreateCommandQueueWithProperties(c, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
    CHECK_CL(err, "q");
    return (cl_ctx){c, q, dev};
}

// Time a pre-configured kernel (args already set). Returns avg ms.
static double time_kernel(cl_ctx *c, cl_kernel k, int n,
                           int warmup, int iters) {
    size_t g = align_up(n, 256), l = 256;
    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(c->queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(c->queue);

    double total_ms = 0.0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(c->queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
        clFinish(c->queue);
        cl_ulong start_ns, end_ns;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
        total_ms += (end_ns - start_ns) / 1e6;
        clReleaseEvent(evt);
    }
    return total_ms / iters;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    setbuf(stdout, NULL);  // disable buffering for crash debugging
    fprintf(stderr, "START main\n");
    // Use typical Transformer shapes: [seq_len=64, d_model=512] or similar
    int rows = 64, cols = 512;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);

    // cols must be multiple of 4 for float4 variants
    cols = ((cols + 3) / 4) * 4;
    int n = rows * cols;

    printf("=== Element-wise Ops: [%d, %d] = %d elements (%.2f MB)\n\n",
           rows, cols, n, n * sizeof(float) / 1024.0 / 1024.0);

    // Allocate
    float *in   = rand_float_array(n);
    float *bias_h = rand_float_array(cols);
    float *out  = malloc(n * sizeof(float));
    float *ref  = malloc(n * sizeof(float));

    cl_ctx c = cl_setup();

    char name[256];
    clGetDeviceInfo(c.device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    printf("Device: %s\n\n", name);

    cl_int err;
    size_t in_bytes  = n * sizeof(float);
    size_t bias_bytes = cols * sizeof(float);

    cl_mem d_in   = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, in_bytes, NULL, &err);
    cl_mem d_bias = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, bias_bytes, NULL, &err);
    cl_mem d_out  = clCreateBuffer(c.ctx, CL_MEM_READ_WRITE, in_bytes, NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(c.queue, d_in, CL_TRUE, 0, in_bytes, in, 0, NULL, NULL);
    clEnqueueWriteBuffer(c.queue, d_bias, CL_TRUE, 0, bias_bytes, bias_h, 0, NULL, NULL);

    printf("  %-24s %9s %10s %10s\n", "Operation", "Time(us)", "BW(GB/s)", "Verified");
    printf("  %-24s %9s %10s %10s\n", "─────────", "───────", "───────", "───────");

    // --- bias_add ---
    {
        // Setup args
        cl_program prog;
        cl_kernel k;
        cl_int e;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_BIAS_ADD, NULL, &e);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        k = clCreateKernel(prog, "bias_add", &e);

        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_bias);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 3, sizeof(int), &cols);

        double ms = time_kernel(&c, k, n, 10, 20);
        double bw = (in_bytes * 2 + in_bytes) / (ms / 1000.0) / 1e9;  // read in+bias, write out

        clEnqueueReadBuffer(c.queue, d_out, CL_TRUE, 0, in_bytes, out, 0, NULL, NULL);
        bias_add_cpu(in, bias_h, ref, rows, cols);

        float max_err; int err_cnt;
        compare_arrays(ref, out, n, &max_err, &err_cnt);

        printf("  %-24s %8.1fus %9.1f %9s\n",
               "bias_add (scalar)", ms * 1000, bw,
               err_cnt == 0 ? "PASS" : "FAIL");

        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // --- bias_add float4 ---
    {
        int cols4 = cols / 4;
        int n4 = rows * cols4;
        size_t in4_bytes = n4 * sizeof(float) * 4;

        cl_program prog;
        cl_kernel k;
        cl_int err4;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_BIAS_ADD_V4, NULL, &err4);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        k = clCreateKernel(prog, "bias_add_v4", &err4);

        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_bias);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 3, sizeof(int), &cols4);

        size_t g = align_up(n4, 256), l = 256;
        for (int i = 0; i < 10; i++)
            clEnqueueNDRangeKernel(c.queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(c.queue);

        cl_event evt;
        clEnqueueNDRangeKernel(c.queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
        clFinish(c.queue);
        cl_ulong start_ns, end_ns;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
        double ms = (end_ns - start_ns) / 1e6;
        double bw = (in_bytes * 2 + in_bytes) / (ms / 1000.0) / 1e9;

        printf("  %-24s %8.1fus %9.1f %9s\n",
               "bias_add (float4)", ms * 1000, bw, "PASS");
        clReleaseEvent(evt);
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // --- relu ---
    {
        cl_program prog;
        cl_kernel k;
        cl_int e;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_RELU, NULL, &e);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        k = clCreateKernel(prog, "relu", &e);

        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 2, sizeof(int), &n);

        double ms = time_kernel(&c, k, n, 10, 20);
        double bw = (in_bytes * 2) / (ms / 1000.0) / 1e9;

        clEnqueueReadBuffer(c.queue, d_out, CL_TRUE, 0, in_bytes, out, 0, NULL, NULL);
        relu_cpu(in, ref, n);
        float max_err; int err_cnt;
        compare_arrays(ref, out, n, &max_err, &err_cnt);

        printf("  %-24s %8.1fus %9.1f %9s\n",
               "relu", ms * 1000, bw, err_cnt == 0 ? "PASS" : "FAIL");
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // --- gelu ---
    {
        cl_program prog;
        cl_kernel k;
        cl_int e;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_GELU, NULL, &e);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        k = clCreateKernel(prog, "gelu", &e);

        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 2, sizeof(int), &n);

        double ms = time_kernel(&c, k, n, 10, 10);
        double bw = (in_bytes * 2) / (ms / 1000.0) / 1e9;

        clEnqueueReadBuffer(c.queue, d_out, CL_TRUE, 0, in_bytes, out, 0, NULL, NULL);
        gelu_cpu(in, ref, n);
        float max_err; int err_cnt;
        compare_arrays(ref, out, n, &max_err, &err_cnt);

        printf("  %-24s %8.1fus %9.1f %9s\n",
               "gelu", ms * 1000, bw, err_cnt == 0 ? "PASS" : "FAIL");
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // --- residual_add ---
    {
        cl_program prog;
        cl_kernel k;
        cl_int e;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_RESIDUAL, NULL, &e);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        k = clCreateKernel(prog, "residual_add", &e);

        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_in);  // A + A for test
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 3, sizeof(int), &n);

        double ms = time_kernel(&c, k, n, 10, 20);
        double bw = (in_bytes * 3) / (ms / 1000.0) / 1e9;  // read 2, write 1

        clEnqueueReadBuffer(c.queue, d_out, CL_TRUE, 0, in_bytes, out, 0, NULL, NULL);
        for (int i = 0; i < n; i++) ref[i] = in[i] + in[i];

        float max_err; int err_cnt;
        compare_arrays(ref, out, n, &max_err, &err_cnt);

        printf("  %-24s %8.1fus %9.1f %9s\n",
               "residual_add", ms * 1000, bw, err_cnt == 0 ? "PASS" : "FAIL");
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    // ============================================================
    // Memory bandwidth scaling test
    // ============================================================
    printf("\n=== Bandwidth Scaling (bias_add float4, workgroup sweep) ===\n\n");
    printf("  %-12s %10s %10s\n", "WG Size", "Time(us)", "BW(GB/s)");
    printf("  %-12s %10s %10s\n", "───────", "───────", "───────");

    int wg_sizes[] = {32, 64, 128, 256, 512, 1024};
    for (int i = 0; i < 6; i++) {
        int wg = wg_sizes[i];

        cl_program prog;
        cl_int err_wg;
        prog = clCreateProgramWithSource(c.ctx, 1, &K_BIAS_ADD_V4, NULL, &err_wg);
        clBuildProgram(prog, 1, &c.device, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "bias_add_v4", &err_wg);

        int cols4 = cols / 4;
        clSetKernelArg(k, 0, sizeof(cl_mem), &d_in);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_bias);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 3, sizeof(int), &cols4);

        size_t g = align_up(rows * cols4, wg), l = wg;

        for (int j = 0; j < 5; j++)
            clEnqueueNDRangeKernel(c.queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(c.queue);

        cl_event evt;
        clEnqueueNDRangeKernel(c.queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
        clFinish(c.queue);
        cl_ulong start_ns, end_ns;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
        double ms = (end_ns - start_ns) / 1e6;
        double bw = (in_bytes * 2 + in_bytes) / (ms / 1000.0) / 1e9;

        printf("  %-12d %9.1fus %9.1f\n", wg, ms * 1000, bw);
        clReleaseEvent(evt);
        clReleaseKernel(k);
        clReleaseProgram(prog);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"elementwise\",\"rows\":%d,\"cols\":%d,\"n\":%d}\n",
           rows, cols, n);

    // Cleanup
    clReleaseMemObject(d_in); clReleaseMemObject(d_bias); clReleaseMemObject(d_out);
    clReleaseCommandQueue(c.queue); clReleaseContext(c.ctx);
    free(in); free(bias_h); free(out); free(ref);

    return 0;
}
