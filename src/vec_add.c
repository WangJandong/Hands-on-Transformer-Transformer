// OpenCL vector addition with profiling + data export
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compat.h"

#define CHECK_CL(err, msg) do { \
    if (err != CL_SUCCESS) { \
        fprintf(stderr, "ERROR %s: %d\n", msg, err); \
        exit(1); \
    } \
} while(0)

static const char *KERNEL_SRC =
    "__kernel void vec_add(__global const float *a,           \n"
    "                      __global const float *b,           \n"
    "                      __global float *c,                 \n"
    "                      const int n) {                     \n"
    "    int id = get_global_id(0);                           \n"
    "    if (id < n) c[id] = a[id] + b[id];                  \n"
    "}                                                        \n";

int main(int argc, char **argv) {
    int n = 1 << 20; // 1M elements
    const char *outfile = NULL;
    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) outfile = argv[2];

    size_t bytes = n * sizeof(float);
    printf("Vector add: %d elements (%zu MB)\n", n, bytes / 1024 / 1024);

    // Allocate and init host memory
    float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
    for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = (float)(n - i); }

    // Platform
    cl_platform_id platform;
    CHECK_CL(clGetPlatformIDs(1, &platform, NULL), "clGetPlatformIDs");
    char info[256];
    clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(info), info, NULL);
    printf("Platform: %s\n", info);

    // Device
    cl_device_id device;
    CHECK_CL(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL),
             "clGetDeviceIDs");
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(info), info, NULL);
    printf("Device:   %s\n", info);

    // Context & queue
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_CL(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueueWithProperties(
        ctx, device,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES,
                                CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
    CHECK_CL(err, "clCreateCommandQueue");

    // Buffers
    cl_mem buf_a = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err);
    CHECK_CL(err, "buf_a");
    cl_mem buf_b = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err);
    CHECK_CL(err, "buf_b");
    cl_mem buf_c = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    CHECK_CL(err, "buf_c");

    CHECK_CL(clEnqueueWriteBuffer(queue, buf_a, CL_TRUE, 0, bytes, a, 0, NULL, NULL), "write a");
    CHECK_CL(clEnqueueWriteBuffer(queue, buf_b, CL_TRUE, 0, bytes, b, 0, NULL, NULL), "write b");

    // Build program & kernel
    cl_program prog = clCreateProgramWithSource(ctx, 1, &KERNEL_SRC, NULL, &err);
    CHECK_CL(err, "clCreateProgramWithSource");
    err = clBuildProgram(prog, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz + 1);
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz] = 0;
        fprintf(stderr, "Build error:\n%s\n", log);
        free(log);
        exit(1);
    }
    cl_kernel kernel = clCreateKernel(prog, "vec_add", &err);
    CHECK_CL(err, "clCreateKernel");

    // Set args
    CHECK_CL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf_a), "arg0");
    CHECK_CL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &buf_b), "arg1");
    CHECK_CL(clSetKernelArg(kernel, 2, sizeof(cl_mem), &buf_c), "arg2");
    CHECK_CL(clSetKernelArg(kernel, 3, sizeof(int), &n), "arg3");

    // Execute with profiling
    cl_event evt;
    size_t global = (n + 63) / 64 * 64;
    size_t local = 64;
    CHECK_CL(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, &local,
                                     0, NULL, &evt),
             "kernel");
    clFinish(queue);

    // Kernel timing
    cl_ulong start_ns, end_ns;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong),
                            &start_ns, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong),
                            &end_ns, NULL);
    double kernel_ms = (end_ns - start_ns) / 1e6;
    printf("Kernel time: %.3f ms\n", kernel_ms);

    // Read result
    CHECK_CL(clEnqueueReadBuffer(queue, buf_c, CL_TRUE, 0, bytes, c, 0, NULL, NULL), "read");

    // Verify
    int errors = 0;
    for (int i = 0; i < n; i++) {
        if (c[i] != a[i] + b[i]) {
            if (errors < 5)
                fprintf(stderr, "  Mismatch[%d]: %.0f+%.0f=%.0f (got %.0f)\n",
                        i, a[i], b[i], a[i] + b[i], c[i]);
            errors++;
        }
    }
    printf("Verification: %s (%d errors)\n", errors ? "FAILED" : "PASSED", errors);

    // Export result data for local analysis
    if (outfile) {
        FILE *f = fopen(outfile, "w");
        if (f) {
            // CSV: index, a, b, c, expected
            fprintf(f, "idx,a,b,c,expected\n");
            for (int i = 0; i < n; i++)
                fprintf(f, "%d,%.6f,%.6f,%.6f,%.6f\n",
                        i, a[i], b[i], c[i], a[i] + b[i]);
            fclose(f);
            printf("Data exported: %s (%d rows)\n", outfile, n);
        } else {
            fprintf(stderr, "Failed to write %s\n", outfile);
        }
    }

    // Summary JSON for machine parsing
    printf("\n--- JSON ---\n");
    printf("{\"n\":%d,\"kernel_ms\":%.3f,\"errors\":%d,\"device\":\"%s\"}\n",
           n, kernel_ms, errors, info);

    // Cleanup
    clReleaseEvent(evt);
    clReleaseMemObject(buf_a); clReleaseMemObject(buf_b); clReleaseMemObject(buf_c);
    clReleaseKernel(kernel); clReleaseProgram(prog);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(a); free(b); free(c);

    return errors ? 1 : 0;
}
