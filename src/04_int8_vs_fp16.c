// ============================================================
// Benchmark: INT8 vs FP16 — 算力还是带宽？
//
// 三种场景:
//   1. 纯带宽:  逐元素操作 (几乎不计算，只测访存)
//   2. 纯计算:  矩阵乘法 (大量计算，访存占比低)
//   3. 混合:    向量点积 (贴近推理实际)
//
// 每个场景用 INT8 (char4) 和 FP16 (half4) 各跑一次，
// 对比吞吐量 (GB/s) 和计算时间。
// ============================================================
#include "compat.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK_CL(e, m) do { if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } } while(0)

// ================================================================
// Scenario 1: 纯带宽 — 逐元素运算
// 计算量极小 (一次加法/MAD)，瓶颈在内存带宽
// INT8 读写的字节数是 FP16 的 1/2
// ================================================================
static const char *K_BANDWIDTH_FP16 =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable              \n"
    "__kernel void bw_fp16(__global const half *a,              \n"
    "                      __global const half *b,              \n"
    "                      __global half *c,                    \n"
    "                      const int n) {                       \n"
    "    int id = get_global_id(0);                             \n"
    "    if (id < n) c[id] = a[id] * b[id] + a[id];            \n"
    "}                                                          \n";

static const char *K_BANDWIDTH_INT8 =
    "__kernel void bw_int8(__global const char4 *a,             \n"
    "                      __global const char4 *b,             \n"
    "                      __global char4 *c,                   \n"
    "                      const int n4) {                      \n"
    "    int id = get_global_id(0);                             \n"
    "    if (id < n4) {                                         \n"
    "        char4 va = a[id], vb = b[id];                      \n"
    "        c[id] = (char4)(va.s0*vb.s0 + va.s0,              \n"
    "                        va.s1*vb.s1 + va.s1,              \n"
    "                        va.s2*vb.s2 + va.s2,              \n"
    "                        va.s3*vb.s3 + va.s3);             \n"
    "    }                                                      \n"
    "}                                                          \n";

// ================================================================
// Scenario 2: 纯计算 — 矩阵乘法 (内积很大)
// 两个 N×N 矩阵相乘，每个输出元素做 2×N 次运算
// N 足够大时，计算时间 >> 访存时间
// ================================================================

#define MAT_N 512

static const char *K_MATMUL_FP16 =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable              \n"
    "__kernel void matmul_fp16(__global const half *A,          \n"
    "                          __global const half *B,          \n"
    "                          __global float *C,               \n"
    "                          const int N) {                   \n"
    "    int row = get_global_id(0), col = get_global_id(1);    \n"
    "    float sum = 0.0f;                                      \n"
    "    for (int k = 0; k < N; k++)                            \n"
    "        sum += (float)A[row * N + k] * (float)B[k * N + col];\n"
    "    C[row * N + col] = sum;                                \n"
    "}                                                          \n";

static const char *K_MATMUL_INT8 =
    "__kernel void matmul_int8(__global const char *A,          \n"
    "                          __global const char *B,          \n"
    "                          __global int *C,                 \n"
    "                          const int N) {                   \n"
    "    int row = get_global_id(0), col = get_global_id(1);    \n"
    "    int sum = 0;                                           \n"
    "    for (int k = 0; k < N; k++)                            \n"
    "        sum += A[row * N + k] * B[k * N + col];           \n"
    "    C[row * N + col] = sum;                                \n"
    "}                                                          \n";

// ================================================================
// Scenario 3: 混合 — 向量点积 (推理中最常见的 reduce 操作)
// 两个大向量做点积，计算/访存比例适中
// ================================================================
static const char *K_DOT_FP16 =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable              \n"
    "__kernel void dot_fp16(__global const half *a,             \n"
    "                       __global const half *b,             \n"
    "                       __global float *out,                \n"
    "                       const int n) {                      \n"
    "    int gid = get_global_id(0), gsz = get_global_size(0); \n"
    "    float sum = 0.0f;                                      \n"
    "    for (int i = gid; i < n; i += gsz)                     \n"
    "        sum += (float)a[i] * (float)b[i];                 \n"
    "    out[gid] = sum;                                        \n"
    "}                                                          \n";

static const char *K_DOT_INT8 =
    "__kernel void dot_int8(__global const char *a,             \n"
    "                       __global const char *b,             \n"
    "                       __global int *out,                  \n"
    "                       const int n) {                      \n"
    "    int gid = get_global_id(0), gsz = get_global_size(0); \n"
    "    int sum = 0;                                           \n"
    "    for (int i = gid; i < n; i += gsz)                     \n"
    "        sum += a[i] * b[i];                               \n"
    "    out[gid] = sum;                                        \n"
    "}                                                          \n";

int main() {
    // ---- Setup ----
    cl_platform_id plat;
    cl_device_id dev;
    cl_int err;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");

    char dname[128];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");

    // ============================================================
    // Benchmark 1: 纯带宽 — 逐元素运算
    // ============================================================
    printf("=== 1. Memory-Bound: Element-wise MAD ===\n");
    printf("    (8M elements, almost zero compute per byte)\n\n");

    int bw_n = 8 * 1024 * 1024;  // 8M elements
    size_t bw_bytes_fp16 = bw_n * sizeof(unsigned short);  // 2 bytes/elem
    size_t bw_bytes_int8 = bw_n * sizeof(char);            // 1 byte/elem

    // Allocate
    unsigned short *h_f16 = malloc(bw_bytes_fp16 * 3);  // a, b, c
    char *h_i8 = malloc(bw_bytes_int8 * 3);

    for (int i = 0; i < bw_n; i++) {
        h_f16[i] = (unsigned short)((i % 100) << 8);  // 伪 FP16 值
        h_i8[i] = (char)(i % 127);
    }

    // FP16 buffers (use 2-byte half)
    cl_mem b_f16_a = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bw_bytes_fp16, NULL, &err); CHECK_CL(err, "f16a");
    cl_mem b_f16_b = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bw_bytes_fp16, NULL, &err); CHECK_CL(err, "f16b");
    cl_mem b_f16_c = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bw_bytes_fp16, NULL, &err); CHECK_CL(err, "f16c");

    // INT8 buffers (use char4 = 4 bytes)
    size_t n4 = bw_n / 4;
    size_t bw_bytes_i8_4 = n4 * 4;  // same as bw_bytes_int8 but aligned
    cl_mem b_i8_a = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bw_bytes_i8_4, NULL, &err); CHECK_CL(err, "i8a");
    cl_mem b_i8_b = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bw_bytes_i8_4, NULL, &err); CHECK_CL(err, "i8b");
    cl_mem b_i8_c = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bw_bytes_i8_4, NULL, &err); CHECK_CL(err, "i8c");

    clEnqueueWriteBuffer(q, b_f16_a, CL_TRUE, 0, bw_bytes_fp16, h_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_f16_b, CL_TRUE, 0, bw_bytes_fp16, h_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_i8_a, CL_TRUE, 0, bw_bytes_i8_4, h_i8, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_i8_b, CL_TRUE, 0, bw_bytes_i8_4, h_i8, 0, NULL, NULL);

    int bw_n_arg = bw_n;
    int bw_n4_arg = (int)n4;

    // Manual run for FP16 bandwidth
    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_BANDWIDTH_FP16, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "bw_fp16", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_f16_a);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_f16_b);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_f16_c);
        clSetKernelArg(k, 3, sizeof(int), &bw_n_arg);
        size_t g1 = (bw_n + 255) / 256 * 256, l1 = 256;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        // BW = (2 reads + 1 write) * bytes / time
        double gb = 3.0 * bw_bytes_fp16 / (ms / 1000.0) / 1e9;
        printf("  FP16:  %8.3f ms   %7.1f GB/s\n", ms, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }
    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_BANDWIDTH_INT8, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "bw_int8", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_i8_a);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_i8_b);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_i8_c);
        clSetKernelArg(k, 3, sizeof(int), &bw_n4_arg);
        size_t g1 = (n4 + 255) / 256 * 256, l1 = 256;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        double gb = 3.0 * bw_bytes_i8_4 / (ms / 1000.0) / 1e9;
        printf("  INT8:  %8.3f ms   %7.1f GB/s\n", ms, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }

    // ============================================================
    // Benchmark 2: 纯计算 — 矩阵乘法
    // ============================================================
    printf("\n=== 2. Compute-Bound: Matrix Mul %dx%d ===\n", MAT_N, MAT_N);
    printf("    (%.0fK FLOPs per output element)\n\n", 2.0 * MAT_N / 1000);

    int mn = MAT_N;
    size_t mat_bytes_fp16 = mn * mn * sizeof(unsigned short);
    size_t mat_bytes_i8   = mn * mn * sizeof(char);
    size_t mat_bytes_out  = mn * mn * sizeof(float);
    size_t mat_bytes_iout = mn * mn * sizeof(int);

    unsigned short *h_mat_f16 = malloc(mat_bytes_fp16);
    char *h_mat_i8 = malloc(mat_bytes_i8);
    for (int i = 0; i < mn * mn; i++) {
        h_mat_f16[i] = (unsigned short)((i % 100) << 8);
        h_mat_i8[i] = (char)(i % 127);
    }

    cl_mem b_mA_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  mat_bytes_fp16, NULL, &err); CHECK_CL(err, "mA");
    cl_mem b_mB_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  mat_bytes_fp16, NULL, &err); CHECK_CL(err, "mB");
    cl_mem b_mC_f16 = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, mat_bytes_out,  NULL, &err); CHECK_CL(err, "mC");
    cl_mem b_mA_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  mat_bytes_i8,   NULL, &err); CHECK_CL(err, "mA");
    cl_mem b_mB_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  mat_bytes_i8,   NULL, &err); CHECK_CL(err, "mB");
    cl_mem b_mC_i8  = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, mat_bytes_iout, NULL, &err); CHECK_CL(err, "mC");

    clEnqueueWriteBuffer(q, b_mA_f16, CL_TRUE, 0, mat_bytes_fp16, h_mat_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_mB_f16, CL_TRUE, 0, mat_bytes_fp16, h_mat_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_mA_i8,  CL_TRUE, 0, mat_bytes_i8,   h_mat_i8,  0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_mB_i8,  CL_TRUE, 0, mat_bytes_i8,   h_mat_i8,  0, NULL, NULL);

    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_MATMUL_FP16, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "matmul_fp16", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_mA_f16);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_mB_f16);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_mC_f16);
        clSetKernelArg(k, 3, sizeof(int), &mn);
        size_t g2[2] = {mn, mn}, l2[2] = {16, 16};
        clEnqueueNDRangeKernel(q, k, 2, NULL, g2, l2, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 2, NULL, g2, l2, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        double flops = 2.0 * mn * mn * mn;
        double gflops = flops / (ms / 1000.0) / 1e9;
        double gb = (2.0 * mat_bytes_fp16) / (ms / 1000.0) / 1e9;  // read A+B
        printf("  FP16:  %8.3f ms   %7.1f GFLOPS   %6.1f GB/s\n", ms, gflops, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }
    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_MATMUL_INT8, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "matmul_int8", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_mA_i8);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_mB_i8);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_mC_i8);
        clSetKernelArg(k, 3, sizeof(int), &mn);
        size_t g2[2] = {mn, mn}, l2[2] = {16, 16};
        clEnqueueNDRangeKernel(q, k, 2, NULL, g2, l2, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 2, NULL, g2, l2, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        double ops = 2.0 * mn * mn * mn;
        double gops = ops / (ms / 1000.0) / 1e9;
        double gb = (2.0 * mat_bytes_i8) / (ms / 1000.0) / 1e9;
        printf("  INT8:  %8.3f ms   %7.1f GOPS     %6.1f GB/s\n", ms, gops, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }

    // ============================================================
    // Benchmark 3: 混合 — 向量点积
    // ============================================================
    printf("\n=== 3. Mixed: Vector Dot Product ===\n");
    printf("    (reduce over 16M elements)\n\n");

    int dot_n = 16 * 1024 * 1024;  // 16M
    size_t dot_bytes_fp16 = dot_n * sizeof(unsigned short);
    size_t dot_bytes_i8   = dot_n * sizeof(char);
    size_t dot_out_fp16 = ((dot_n + 255) / 256) * sizeof(float);
    size_t dot_out_i8   = ((dot_n + 255) / 256) * sizeof(int);

    cl_mem b_dA_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  dot_bytes_fp16, NULL, &err); CHECK_CL(err, "dA");
    cl_mem b_dB_f16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  dot_bytes_fp16, NULL, &err); CHECK_CL(err, "dB");
    cl_mem b_dC_f16 = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, dot_out_fp16,   NULL, &err); CHECK_CL(err, "dC");
    cl_mem b_dA_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  dot_bytes_i8,   NULL, &err); CHECK_CL(err, "dA");
    cl_mem b_dB_i8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  dot_bytes_i8,   NULL, &err); CHECK_CL(err, "dB");
    cl_mem b_dC_i8  = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, dot_out_i8,     NULL, &err); CHECK_CL(err, "dC");

    clEnqueueWriteBuffer(q, b_dA_f16, CL_TRUE, 0, dot_bytes_fp16, h_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_dB_f16, CL_TRUE, 0, dot_bytes_fp16, h_f16, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_dA_i8,  CL_TRUE, 0, dot_bytes_i8,   h_i8,  0, NULL, NULL);
    clEnqueueWriteBuffer(q, b_dB_i8,  CL_TRUE, 0, dot_bytes_i8,   h_i8,  0, NULL, NULL);

    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_DOT_FP16, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "dot_fp16", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_dA_f16);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_dB_f16);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_dC_f16);
        clSetKernelArg(k, 3, sizeof(int), &dot_n);
        size_t g1 = ((dot_n + 255) / 256) * 256, l1 = 256;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        double gb = (2.0 * dot_bytes_fp16) / (ms / 1000.0) / 1e9;
        printf("  FP16:  %8.3f ms   %7.1f GB/s\n", ms, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }
    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &K_DOT_INT8, NULL, &err);
        clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(prog, "dot_int8", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &b_dA_i8);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_dB_i8);
        clSetKernelArg(k, 2, sizeof(cl_mem), &b_dC_i8);
        clSetKernelArg(k, 3, sizeof(int), &dot_n);
        size_t g1 = ((dot_n + 255) / 256) * 256, l1 = 256;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, NULL); clFinish(q);
        cl_event evt;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g1, &l1, 0, NULL, &evt); clFinish(q);
        double ms = cl_event_duration_ms(evt);
        double gb = (2.0 * dot_bytes_i8) / (ms / 1000.0) / 1e9;
        printf("  INT8:  %8.3f ms   %7.1f GB/s\n", ms, gb);
        clReleaseEvent(evt); clReleaseKernel(k); clReleaseProgram(prog);
    }

    // Summary
    printf("\n--- JSON ---\n");
    printf("{\"device\":\"%s\"}\n", dname);

    // Cleanup
    clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(h_f16); free(h_i8); free(h_mat_f16); free(h_mat_i8);
    return 0;
}
