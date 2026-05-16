// ============================================================
// OpenCL 进阶 1: Local Memory — 矩阵乘法分块 (tiling)
//
// 矩阵乘法是最经典的 local memory 用例。
// 问题：C = A × B，A 和 B 各 1024×1024 = 1M 个 float。
// 朴素实现每个 work-item 直接从 global memory 读 A 的整行 + B 的整列，
// 每个元素被重复读 N 次，带宽浪费严重。
//
// 分块方案：把矩阵切成小块 (tile)，每个 work-group 把一小块 A 和 B
// 从 global 拷到 local memory，work-item 从极快的 local memory 读，
// 算完当前 tile 再 load 下一块。每个 global 元素只被读一次。
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "compat.h"

#define CHECK_CL(e, m) do { if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } } while(0)

#define N 1024
#define TILE 16  // 分块大小：适配 work-group 16×16

// ---- 朴素版本（仅用 global memory）----
static const char *KERNEL_NAIVE = "\n"
"__kernel void matmul_naive(__global const float *A,             \n"
"                           __global const float *B,             \n"
"                           __global float *C,                   \n"
"                           const int N) {                       \n"
"    int row = get_global_id(0);                                 \n"
"    int col = get_global_id(1);                                 \n"
"    float sum = 0.0f;                                           \n"
"    for (int k = 0; k < N; k++)                                 \n"
"        sum += A[row * N + k] * B[k * N + col];                \n"
"    C[row * N + col] = sum;                                     \n"
"}                                                               \n";

// ---- 分块版本（使用 local memory）----
static const char *KERNEL_TILED = "\n"
"__kernel void matmul_tiled(__global const float *A,            \n"
"                           __global const float *B,            \n"
"                           __global float *C,                  \n"
"                           const int N) {                      \n"
"    // 每个 work-item 的全局坐标                               \n"
"    int row = get_global_id(0);                                 \n"
"    int col = get_global_id(1);                                 \n"
"                                                                \n"
"    // local memory：work-group 共享，存放当前 tile 的数据      \n"
"    __local float tileA[16][16];                                \n"
"    __local float tileB[16][16];                                \n"
"                                                                \n"
"    // work-item 在 work-group 内的局部坐标                     \n"
"    int localRow = get_local_id(0);                             \n"
"    int localCol = get_local_id(1);                             \n"
"                                                                \n"
"    float sum = 0.0f;                                           \n"
"    int numTiles = N / 16;                                      \n"
"                                                                \n"
"    for (int t = 0; t < numTiles; t++) {                        \n"
"        // 每个 work-item 拷一个元素到 local memory               \n"
"        // work-group 里 16×16=256 个 work-item，                \n"
"        // 协作把 16×16 的 tileA 和 tileB 填满                    \n"
"        tileA[localRow][localCol] =                             \n"
"            A[row * N + (t * 16 + localCol)];                  \n"
"        tileB[localRow][localCol] =                             \n"
"            B[(t * 16 + localRow) * N + col];                  \n"
"                                                                \n"
"        // 【关键】barrier：确保所有 work-item 都写完            \n"
"        // tileA 和 tileB 之后，才能开始读                       \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                           \n"
"                                                                \n"
"        // 从 local memory 读，非常快                            \n"
"        for (int k = 0; k < 16; k++)                             \n"
"            sum += tileA[localRow][k] * tileB[k][localCol];    \n"
"                                                                \n"
"        // barreir：读完再写下一块，防止覆盖                      \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                           \n"
"    }                                                           \n"
"    C[row * N + col] = sum;                                     \n"
"}                                                               \n";

static double run_kernel(cl_context ctx, cl_command_queue q,
                         cl_device_id dev, const char *src,
                         const char *name, cl_mem buf_a, cl_mem buf_b,
                         cl_mem buf_c) {
    cl_int err;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "program");
    err = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz] = 0;
        fprintf(stderr, "Build error for %s:\n%s\n", name, log);
        free(log);
        exit(1);
    }
    cl_kernel k = clCreateKernel(prog, name, &err);
    CHECK_CL(err, "kernel");

    int n = N;
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &buf_a), "a");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &buf_b), "b");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &buf_c), "c");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &n), "n");

    // Warmup
    size_t g[2] = {N, N}, l[2] = {16, 16};
    cl_event evt;
    clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(q);

    // Timed run
    cl_event evt2;
    clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, &evt2);
    clFinish(q);

    cl_ulong start_ns, end_ns;
    clGetEventProfilingInfo(evt2, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_ns, NULL);
    clGetEventProfilingInfo(evt2, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_ns, NULL);
    double ms = (end_ns - start_ns) / 1e6;

    // GFLOPS: 2*N^3 operations / time
    double flops = 2.0 * N * N * N;
    double gflops = flops / (ms / 1000.0) / 1e9;

    clReleaseEvent(evt);
    clReleaseEvent(evt2);
    clReleaseKernel(k);
    clReleaseProgram(prog);

    printf("  %-20s  %7.3f ms  %7.1f GFLOPS\n", name, ms, gflops);
    return ms;
}

int main() {
    size_t bytes = N * N * sizeof(float);

    // Init input matrices
    float *A = malloc(bytes), *B = malloc(bytes), *C = malloc(bytes);
    for (int i = 0; i < N * N; i++) { A[i] = (float)(i % 100) / 100.0f; B[i] = (float)((i + 50) % 100) / 100.0f; }

    // Setup OpenCL
    cl_platform_id plat;
    cl_device_id dev;
    cl_int err;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");

    // Create buffers
    cl_mem buf_a = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bytes, NULL, &err); CHECK_CL(err, "ba");
    cl_mem buf_b = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bytes, NULL, &err); CHECK_CL(err, "bb");
    cl_mem buf_c = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &err); CHECK_CL(err, "bc");

    clEnqueueWriteBuffer(q, buf_a, CL_TRUE, 0, bytes, A, 0, NULL, NULL);
    clEnqueueWriteBuffer(q, buf_b, CL_TRUE, 0, bytes, B, 0, NULL, NULL);

    printf("Matrix multiply %dx%d (tile=%d)\n\n", N, N, TILE);

    // Run both kernels
    run_kernel(ctx, q, dev, KERNEL_NAIVE, "matmul_naive",
               buf_a, buf_b, buf_c);
    run_kernel(ctx, q, dev, KERNEL_TILED, "matmul_tiled",
               buf_a, buf_b, buf_c);

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"matmul\",\"size\":%d}\n", N);

    // Cleanup
    clReleaseMemObject(buf_a); clReleaseMemObject(buf_b); clReleaseMemObject(buf_c);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(A); free(B); free(C);
    return 0;
}
