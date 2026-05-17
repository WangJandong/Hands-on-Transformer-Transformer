// ============================================================
// OpenCL 进阶 2: 多 Kernel 流水线
//
// 场景：图像处理流水线 — 亮度调节 → 高斯模糊 → 锐化
//
// 关键概念：
// - 用 event 串联多个 kernel，中间结果不出 device
// - 三个 kernel 依次执行，后一个等前一个的 event
// - 数据全程留在 GPU 上，零 host↔device 拷贝
//
// 数据流：
//   input ──► [brightness] ──► [blur] ──► [sharpen] ──► output
//             buf_in          buf_tmp1      buf_tmp2      buf_out
// 每个 kernel 只依赖前一个 kernel 的输出 buffer 和 event
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "compat.h"

#define CHECK_CL(e, m) do { if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } } while(0)

#define W 2048
#define H 2048
#define N (W * H)

// Kernel 1: 亮度调整
static const char *K_BRIGHTNESS = "\n"
"__kernel void brightness(__global const float *in,             \n"
"                         __global float *out,                  \n"
"                         const float factor,                   \n"
"                         const int n) {                        \n"
"    int id = get_global_id(0);                                 \n"
"    if (id < n) out[id] = in[id] * factor;                    \n"
"}                                                              \n";

// Kernel 2: 3×3 高斯模糊 (近似)
static const char *K_BLUR = "\n"
"__kernel void blur(__global const float *in,                   \n"
"                   __global float *out,                        \n"
"                   const int w, const int h) {                 \n"
"    int x = get_global_id(0);                                  \n"
"    int y = get_global_id(1);                                  \n"
"    if (x == 0 || x >= w-1 || y == 0 || y >= h-1) {           \n"
"        out[y * w + x] = in[y * w + x];                      \n"
"        return;                                                \n"
"    }                                                          \n"
"    // 3×3 Gaussian weights                                    \n"
"    const float K[9] = {1,2,1, 2,4,2, 1,2,1};                \n"
"    float sum = 0.0f;                                          \n"
"    for (int dy = -1; dy <= 1; dy++)                           \n"
"        for (int dx = -1; dx <= 1; dx++) {                     \n"
"            int idxY = y + dy, idxX = x + dx;                  \n"
"            float val = in[idxY * w + idxX];                  \n"
"            float wgt  = K[(dy+1)*3 + (dx+1)];                \n"
"            sum += val * wgt;                                  \n"
"        }                                                      \n"
"    out[y * w + x] = sum / 16.0f;                             \n"
"}                                                              \n";

// Kernel 3: 锐化 (Unsharp mask: out = in + amount * (in - blurred))
static const char *K_SHARPEN = "\n"
"__kernel void sharpen(__global const float *in,                \n"
"                      __global float *out,                     \n"
"                      const int n) {                           \n"
"    int id = get_global_id(0);                                 \n"
"    if (id < n) {                                              \n"
"        // 简单锐化：放大边缘，公式做减法以体现差异               \n"
"        float center = in[id];                                 \n"
"        // 用相邻像素估算模糊版                                 \n"
"        float neighbors = 0.0f;                                \n"
"        if (id > 1)   neighbors += in[id-1];                  \n"
"        if (id < n-2) neighbors += in[id+1];                  \n"
"        neighbors /= 2.0f;                                     \n"
"        out[id] = center + 0.3f * (center - neighbors);       \n"
"    }                                                          \n"
"}                                                              \n";

int main() {
    size_t bytes = N * sizeof(float);

    // Init input image with a sine pattern
    float *in  = malloc(bytes);
    float *out = malloc(bytes);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            in[y * W + x] = sinf(x * 0.01f) * cosf(y * 0.01f) + 0.5f;

    // Setup OpenCL
    cl_platform_id plat;
    cl_device_id dev;
    cl_int err;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");

    char name[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    printf("Device: %s\n", name);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");

    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");

    // Create 4 buffers (input + 2 temp + output)
    cl_mem buf_in  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  bytes, NULL, &err); CHECK_CL(err, "in");
    cl_mem buf_t1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CHECK_CL(err, "t1");
    cl_mem buf_t2  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CHECK_CL(err, "t2");
    cl_mem buf_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CHECK_CL(err, "out");

    // Upload input
    clEnqueueWriteBuffer(q, buf_in, CL_TRUE, 0, bytes, in, 0, NULL, NULL);

    // ---- Build all kernels ----
    // 把三个 kernel 源码拼在一起一次编译
    char combined[4096];
    snprintf(combined, sizeof(combined), "%s\n%s\n%s", K_BRIGHTNESS, K_BLUR, K_SHARPEN);

    const char *src_ptr = combined;
    cl_program prog = clCreateProgramWithSource(ctx, 1,
        &src_ptr, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0; fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }

    cl_kernel k_bright = clCreateKernel(prog, "brightness", &err); CHECK_CL(err, "kb");
    cl_kernel k_blur    = clCreateKernel(prog, "blur",       &err); CHECK_CL(err, "kbl");
    cl_kernel k_sharp   = clCreateKernel(prog, "sharpen",    &err); CHECK_CL(err, "ks");

    // Set static args
    float factor = 1.2f;
    int n = N, w = W, h = H;
    CHECK_CL(clSetKernelArg(k_bright, 0, sizeof(cl_mem), &buf_in),  "kb0");
    CHECK_CL(clSetKernelArg(k_bright, 1, sizeof(cl_mem), &buf_t1),  "kb1");
    CHECK_CL(clSetKernelArg(k_bright, 2, sizeof(float),  &factor),  "kb2");
    CHECK_CL(clSetKernelArg(k_bright, 3, sizeof(int),    &n),       "kb3");

    CHECK_CL(clSetKernelArg(k_blur, 0, sizeof(cl_mem), &buf_t1),    "kbl0");
    CHECK_CL(clSetKernelArg(k_blur, 1, sizeof(cl_mem), &buf_t2),    "kbl1");
    CHECK_CL(clSetKernelArg(k_blur, 2, sizeof(int),   &w),          "kbl2");
    CHECK_CL(clSetKernelArg(k_blur, 3, sizeof(int),   &h),          "kbl3");

    CHECK_CL(clSetKernelArg(k_sharp, 0, sizeof(cl_mem), &buf_t2),   "ks0");
    CHECK_CL(clSetKernelArg(k_sharp, 1, sizeof(cl_mem), &buf_out),  "ks1");
    CHECK_CL(clSetKernelArg(k_sharp, 2, sizeof(int),   &n),         "ks2");

    // ---- Execute pipeline with events ----
    // 核心：每个 kernel 等前一个的 event，形成依赖链
    // 中间数据不出 GPU，三个 kernel 可以连续提交

    cl_event evt_bright, evt_blur, evt_sharp;
    size_t g1[1] = {(n + 63) / 64 * 64}, l1[1] = {64};
    size_t g2[2] = {W, H}, l2[2] = {16, 16};

    // Warmup
    clEnqueueNDRangeKernel(q, k_bright, 1, NULL, g1, l1, 0, NULL, NULL);
    clEnqueueNDRangeKernel(q, k_blur,    2, NULL, g2, l2, 0, NULL, NULL);
    clEnqueueNDRangeKernel(q, k_sharp,   1, NULL, g1, l1, 0, NULL, NULL);
    clFinish(q);

    // Timed: 整条流水线
    // Step 1: brightness — 无依赖
    CHECK_CL(clEnqueueNDRangeKernel(q, k_bright, 1, NULL, g1, l1,
                                     0, NULL, &evt_bright), "br");
    // Step 2: blur — 等 brightness 写完 buf_t1
    CHECK_CL(clEnqueueNDRangeKernel(q, k_blur, 2, NULL, g2, l2,
                                     1, &evt_bright, &evt_blur), "bl");
    // Step 3: sharpen — 等 blur 写完 buf_t2
    CHECK_CL(clEnqueueNDRangeKernel(q, k_sharp, 1, NULL, g1, l1,
                                     1, &evt_blur, &evt_sharp), "sh");
    clFinish(q);

    // Timing
    cl_ulong t0, t1, t2, t3;
    clGetEventProfilingInfo(evt_bright, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &t0, NULL);
    clGetEventProfilingInfo(evt_bright, CL_PROFILING_COMMAND_END,   sizeof(cl_ulong), &t1, NULL);
    clGetEventProfilingInfo(evt_blur,   CL_PROFILING_COMMAND_END,   sizeof(cl_ulong), &t2, NULL);
    clGetEventProfilingInfo(evt_sharp,  CL_PROFILING_COMMAND_END,   sizeof(cl_ulong), &t3, NULL);

    printf("Pipeline (%dx%d image):\n\n", W, H);
    printf("  Kernel        Duration    Cumulative  \n");
    printf("  ─────────     ────────    ──────────  \n");
    printf("  brightness    %6.3f ms   %6.3f ms  \n", (t1-t0)/1e6, (t1-t0)/1e6);
    printf("  blur          %6.3f ms   %6.3f ms  \n", (t2-t1)/1e6, (t2-t0)/1e6);
    printf("  sharpen       %6.3f ms   %6.3f ms  \n", (t3-t2)/1e6, (t3-t0)/1e6);
    printf("  ──────────────────────────────────   \n");
    printf("  Total                  %6.3f ms  \n", (t3-t0)/1e6);

    // Read back final result
    clEnqueueReadBuffer(q, buf_out, CL_TRUE, 0, bytes, out, 0, NULL, NULL);

    // Quick sanity: first 5 pixels before/after
    printf("\nSample pixels:\n");
    printf("  idx   input    output\n");
    for (int i = 0; i < 5; i++)
        printf("  %3d   %6.3f   %6.3f\n", i, in[i], out[i]);

    printf("\n--- JSON ---\n");
    printf("{\"pipeline\":[\"brightness\",\"blur\",\"sharpen\"],\"total_ms\":%.3f}\n", (t3-t0)/1e6);

    // Cleanup
    clReleaseEvent(evt_bright); clReleaseEvent(evt_blur); clReleaseEvent(evt_sharp);
    clReleaseKernel(k_bright); clReleaseKernel(k_blur); clReleaseKernel(k_sharp);
    clReleaseProgram(prog);
    clReleaseMemObject(buf_in); clReleaseMemObject(buf_t1); clReleaseMemObject(buf_t2); clReleaseMemObject(buf_out);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(in); free(out);
    return 0;
}
