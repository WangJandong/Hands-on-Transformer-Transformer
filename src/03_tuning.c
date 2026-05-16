// ============================================================
// OpenCL 进阶 3: Kernel 性能调优 — Auto-tuning Workgroup Size
//
// 核心问题：workgroup 多大最快？
// 太小 → 硬件利用率低，太多 workgroup 调度开销
// 太大 → 寄存器压力大，occupancy 下降
// 最佳值取决于硬件，只能实测。
//
// 本节对比：
//   1. Reductions (求和): 不同 workgroup 大小 + local memory 策略
//   2. Auto-tuning: 自动扫参数空间找最优 workgroup
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include "compat.h"

#define CHECK_CL(e, m) do { if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } } while(0)

#define N (16 * 1024 * 1024)  // 16M elements to reduce

// ---- Reduction：Global-only（基准）----
static const char *K_REDUCE_GLOBAL = "\n"
"__kernel void reduce_global(__global const float *in,           \n"
"                            __global float *out,                \n"
"                            const int n) {                      \n"
"    int gid = get_global_id(0);                                 \n"
"    int gsz = get_global_size(0);                               \n"
"    float sum = 0.0f;                                           \n"
"    for (int i = gid; i < n; i += gsz)                          \n"
"        sum += in[i];                                          \n"
"    out[gid] = sum;                                             \n"
"}                                                               \n";

// ---- Reduction：Local memory tree reduce（优化版）----
static const char *K_REDUCE_LOCAL = "\n"
"__kernel void reduce_local(__global const float *in,            \n"
"                           __global float *out,                 \n"
"                           const int n,                         \n"
"                           __local float *scratch) {            \n"
"    int gid = get_global_id(0);                                 \n"
"    int gsz = get_global_size(0);                               \n"
"    int lid = get_local_id(0);                                  \n"
"    int lsz = get_local_size(0);                                \n"
"                                                                \n"
"    // Phase 1: 每个 work-item 累加自己负责的部分                \n"
"    float sum = 0.0f;                                           \n"
"    for (int i = gid; i < n; i += gsz)                          \n"
"        sum += in[i];                                          \n"
"    scratch[lid] = sum;                                         \n"
"    barrier(CLK_LOCAL_MEM_FENCE);                               \n"
"                                                                \n"
"    // Phase 2: tree reduce within work-group                   \n"
"    for (int s = lsz / 2; s > 0; s >>= 1) {                     \n"
"        if (lid < s) scratch[lid] += scratch[lid + s];         \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                           \n"
"    }                                                           \n"
"                                                                \n"
"    if (lid == 0) out[get_group_id(0)] = scratch[0];           \n"
"}                                                               \n";

// ---- Matrix-vector multiply for mem bandwidth test ----
static const char *K_MATMULVEC = "\n"
"__kernel void matvec(__global const float *mat,                 \n"
"                     __global const float *vec,                 \n"
"                     __global float *out,                       \n"
"                     const int cols) {                          \n"
"    int row = get_global_id(0);                                 \n"
"    float sum = 0.0f;                                           \n"
"    for (int c = 0; c < cols; c++)                              \n"
"        sum += mat[row * cols + c] * vec[c];                   \n"
"    out[row] = sum;                                             \n"
"}                                                               \n";

// ---- Vectorized matvec (float4) ----
static const char *K_MATMULVEC_VEC4 = "\n"
"__kernel void matvec_vec4(__global const float4 *mat,           \n"
"                          __global const float4 *vec,           \n"
"                          __global float *out,                  \n"
"                          const int cols4) {                    \n"
"    int row = get_global_id(0);                                 \n"
"    float4 sum = (float4)(0.0f);                                \n"
"    for (int c = 0; c < cols4; c++)                             \n"
"        sum += mat[row * cols4 + c] * vec[c];                  \n"
"    out[row] = sum.x + sum.y + sum.z + sum.w;                  \n"
"}                                                               \n";

// ---- Run reduction with given workgroup size ----
static double run_reduce(cl_context ctx, cl_command_queue q,
                         cl_device_id dev, cl_mem in, cl_mem out,
                         int wg_size, const char *kname) {
    cl_int err;
    const char *src = K_REDUCE_LOCAL;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");

    char opts[64];
    snprintf(opts, sizeof(opts), "-DWG_SIZE=%d", wg_size);
    clBuildProgram(prog, 1, &dev, opts, NULL, NULL);

    cl_kernel k = clCreateKernel(prog, kname, &err);
    CHECK_CL(err, "kernel");

    int n = N, num_groups = (N + wg_size - 1) / wg_size;
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in),  "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &n),    "a2");

    if (kname[7] == 'l') {  // reduce_local needs scratch buffer
        cl_int err2 = clSetKernelArg(k, 3, wg_size * sizeof(float), NULL);
        CHECK_CL(err2, "scratch");
    }

    // Warmup
    size_t g = num_groups * wg_size, l = wg_size;
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(q);

    // Timed
    cl_event evt;
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(q);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,   sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;
    double bw = (double)N * sizeof(float) / (ms / 1000.0) / 1e9;  // GB/s

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

// ---- Run matvec with given workgroup size ----
static double run_matvec(cl_context ctx, cl_command_queue q,
                         cl_device_id dev, cl_mem mat, cl_mem vec,
                         cl_mem out, int rows, int cols,
                         int wg_size, int vec4) {
    cl_int err;
    const char *src = vec4 ? K_MATMULVEC_VEC4 : K_MATMULVEC;
    const char *kname = vec4 ? "matvec_vec4" : "matvec";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    cl_kernel k = clCreateKernel(prog, kname, &err);
    CHECK_CL(err, "kernel");

    int c = vec4 ? cols / 4 : cols;
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &mat),  "m0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &vec),  "m1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out),  "m2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &c),     "m3");

    // Warmup
    size_t g = rows, l = wg_size;
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(q);

    cl_event evt;
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(q);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,   sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;
    double bw = (double)rows * cols * sizeof(float) / (ms / 1000.0) / 1e9;  // GB/s (read only, approx)

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

int main() {
    size_t bytes = N * sizeof(float);

    // Init
    float *data = malloc(bytes);
    for (int i = 0; i < N; i++) data[i] = 1.0f;

    // Setup
    cl_platform_id plat;
    cl_device_id dev;
    cl_int err;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");

    char name[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    cl_uint cu;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    size_t wg_max;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg_max), &wg_max, NULL);

    printf("Device: %s\n", name);
    printf("Compute Units: %u, Max WorkGroup: %zu\n\n", cu, wg_max);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");

    cl_mem buf_in  = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err); CHECK_CL(err, "in");
    cl_mem buf_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CHECK_CL(err, "out");

    clEnqueueWriteBuffer(q, buf_in, CL_TRUE, 0, bytes, data, 0, NULL, NULL);

    // ================================================================
    // Benchmark 1: Reduction — auto-tune workgroup size
    // ================================================================
    printf("=== Reduction (N=%d) — workgroup auto-tune ===\n\n", N);
    printf("  WG Size    Time (ms)    BW (GB/s)\n");
    printf("  ───────    ─────────    ─────────  \n");

    int best_wg = 0;
    double best_ms = 1e9;
    int wg_sizes[] = {32, 64, 128, 256, 512, 1024};
    int n_sizes = sizeof(wg_sizes) / sizeof(wg_sizes[0]);

    for (int i = 0; i < n_sizes; i++) {
        int wg = wg_sizes[i];
        if (wg > (int)wg_max) break;
        double ms = run_reduce(ctx, q, dev, buf_in, buf_out, wg, "reduce_local");
        double bw = (double)N * sizeof(float) / (ms / 1000.0) / 1e9;
        printf("  %6d      %6.3f ms    %6.1f GB/s", wg, ms, bw);
        if (ms < best_ms) { best_ms = ms; best_wg = wg; printf("  ◄ best"); }
        printf("\n");
    }
    printf("\n  Optimal workgroup: %d (%.3f ms)\n\n", best_wg, best_ms);

    // ================================================================
    // Benchmark 2: Vectorization — scalar vs float4
    // ================================================================
    printf("=== Matvec (4096×4096) — scalar vs float4 ===\n\n");

    int rows = 4096, cols = 4096;
    size_t mat_bytes = rows * cols * sizeof(float);
    size_t vec_bytes = cols * sizeof(float);
    size_t out_bytes = rows * sizeof(float);

    float *mat = malloc(mat_bytes);
    float *vec = malloc(vec_bytes);
    for (int i = 0; i < rows * cols; i++) mat[i] = (float)(rand()) / RAND_MAX;
    for (int i = 0; i < cols; i++) vec[i] = (float)(rand()) / RAND_MAX;

    cl_mem buf_mat = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  mat_bytes, NULL, &err); CHECK_CL(err, "ma");
    cl_mem buf_vec = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  vec_bytes, NULL, &err); CHECK_CL(err, "mv");
    cl_mem buf_res = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, out_bytes, NULL, &err); CHECK_CL(err, "mr");

    clEnqueueWriteBuffer(q, buf_mat, CL_TRUE, 0, mat_bytes, mat, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, buf_vec, CL_TRUE, 0, vec_bytes, vec, 0, NULL, NULL);

    printf("  Kernel          Time (ms)    BW (GB/s)\n");
    printf("  ──────          ─────────    ─────────  \n");

    double ms_scalar = run_matvec(ctx, q, dev, buf_mat, buf_vec, buf_res, rows, cols, 64, 0);
    double bw_scalar = (double)rows * cols * sizeof(float) / (ms_scalar / 1000.0) / 1e9;
    printf("  scalar           %6.3f ms    %6.1f\n", ms_scalar, bw_scalar);

    double ms_vec4 = run_matvec(ctx, q, dev, buf_mat, buf_vec, buf_res, rows, cols, 64, 1);
    double bw_vec4 = (double)rows * cols * sizeof(float) / (ms_vec4 / 1000.0) / 1e9;
    printf("  float4           %6.3f ms    %6.1f  (%.1fx speedup)\n",
           ms_vec4, bw_vec4, ms_scalar / ms_vec4);

    // ================================================================
    // Benchmark 3: Matvec workgroup auto-tune for float4
    // ================================================================
    printf("\n=== Matvec float4 — workgroup auto-tune ===\n\n");
    printf("  WG Size    Time (ms)\n");
    printf("  ───────    ─────────  \n");

    best_wg = 0; best_ms = 1e9;
    for (int i = 0; i < n_sizes; i++) {
        int wg = wg_sizes[i];
        if (wg > (int)wg_max) break;
        double ms = run_matvec(ctx, q, dev, buf_mat, buf_vec, buf_res, rows, cols, wg, 1);
        printf("  %6d      %6.3f ms", wg, ms);
        if (ms < best_ms) { best_ms = ms; best_wg = wg; printf("  ◄ best"); }
        printf("\n");
    }
    printf("\n  Optimal workgroup for float4 matvec: %d (%.3f ms)\n", best_wg, best_ms);

    printf("\n--- JSON ---\n");
    printf("{\"reduce_best_wg\":%d,\"reduce_ms\":%.3f,\"matvec_scalar_ms\":%.3f,\"matvec_vec4_ms\":%.3f,\"speedup\":%.2f}\n",
           best_wg, best_ms, ms_scalar, ms_vec4, ms_scalar / ms_vec4);

    // Cleanup
    clReleaseMemObject(buf_in); clReleaseMemObject(buf_out);
    clReleaseMemObject(buf_mat); clReleaseMemObject(buf_vec); clReleaseMemObject(buf_res);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(data); free(mat); free(vec);
    return 0;
}
