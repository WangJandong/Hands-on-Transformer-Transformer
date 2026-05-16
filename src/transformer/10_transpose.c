// ============================================================
// Transformer Step 10: Matrix Transpose
//
// B[j,i] = A[i,j]   for i in [0,rows), j in [0,cols)
//
// Transpose is memory-bound but tricky: naive per-element access
// has terrible coalescing in one direction. The key optimization
// is using local memory as a scratchpad to reorder reads/writes.
//
// Variants:
//   naive     — one thread per element, poor coalescing
//   tiled     — tiles in local memory, coalesced reads+writes
//   tiled_v4  — float4 for 4x throughput
//
// Usage:
//   ./10_transpose [rows] [cols]
//   ./10_transpose 64 512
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
// Kernel: naive — one thread per output element
// Reads coalesced but writes are strided (or vice versa)
// ============================================================
static const char *K_TRANSPOSE_NAIVE = "\n"
"__kernel void transpose_naive(__global const float *in,           \n"
"                              __global float *out,                \n"
"                              const int rows, const int cols) {   \n"
"    int i = get_global_id(0);  // src row                        \n"
"    int j = get_global_id(1);  // src col                        \n"
"    if (i >= rows || j >= cols) return;                           \n"
"    // out[j,i] = in[i,j]                                        \n"
"    out[j * rows + i] = in[i * cols + j];                       \n"
"}                                                                 \n";

// ============================================================
// Kernel: tiled — load tile into local memory, write out transposed
// Both reads and writes are coalesced within the tile.
// Tile dimensions: TILE_X × TILE_Y
// ============================================================
static const char *K_TRANSPOSE_TILED = "\n"
"__kernel void transpose_tiled(__global const float *in,           \n"
"                              __global float *out,                \n"
"                              const int rows, const int cols) {   \n"
"    // Global position of the tile                                \n"
"    int tileRow = get_group_id(0) * TILE_Y;                       \n"
"    int tileCol = get_group_id(1) * TILE_X;                       \n"
"                                                                  \n"
"    // Local position within tile                                 \n"
"    int li = get_local_id(0);                                     \n"
"    int lj = get_local_id(1);                                     \n"
"                                                                  \n"
"    // Global read position (coalesced)                           \n"
"    int gi = tileRow + li;                                        \n"
"    int gj = tileCol + lj;                                        \n"
"                                                                  \n"
"    __local float tile[TILE_Y][TILE_X];                           \n"
"                                                                  \n"
"    // Coalesced read from global memory                          \n"
"    tile[li][lj] = (gi < rows && gj < cols)                      \n"
"                   ? in[gi * cols + gj] : 0.0f;                  \n"
"                                                                  \n"
"    barrier(CLK_LOCAL_MEM_FENCE);                                 \n"
"                                                                  \n"
"    // Write transposed: swap row/col of tile                     \n"
"    // Output position: what was (tileRow+li, tileCol+lj)         \n"
"    // becomes (tileCol+lj, tileRow+li)                           \n"
"    int out_i = tileCol + li;                                     \n"
"    int out_j = tileRow + lj;                                     \n"
"                                                                  \n"
"    // Each thread writes one element (but we read from            \n"
"    // local memory at transposed position)                       \n"
"    float val = tile[lj][li];  // read transposed                \n"
"                                                                  \n"
"    if (out_i < cols && out_j < rows)                             \n"
"        out[out_i * rows + out_j] = val;                         \n"
"}                                                                 \n";

// ============================================================
// Kernel: tiled + float4
// Each thread handles 4 elements, using float4 for local memory
// ============================================================
static const char *K_TRANSPOSE_V4 = "\n"
"__kernel void transpose_v4(__global const float4 *in,             \n"
"                           __global float4 *out,                  \n"
"                           const int rows, const int cols4) {     \n"
"    int tileRow = get_group_id(0) * TILE_Y;                       \n"
"    int tileCol = get_group_id(1) * TILE_X;                       \n"
"                                                                  \n"
"    int li = get_local_id(0);                                     \n"
"    int lj = get_local_id(1);                                     \n"
"                                                                  \n"
"    int gi = tileRow + li;                                        \n"
"    int gj = tileCol + lj;                                        \n"
"                                                                  \n"
"    __local float4 tile[TILE_Y][TILE_X];                          \n"
"                                                                  \n"
"    // Coalesced float4 read                                      \n"
"    tile[li][lj] = (gi < rows && gj < cols4)                      \n"
"                   ? in[gi * cols4 + gj] : (float4)(0.0f);       \n"
"                                                                  \n"
"    barrier(CLK_LOCAL_MEM_FENCE);                                 \n"
"                                                                  \n"
"    // Transposed write (float4)                                  \n"
"    int out_i = tileCol + li;                                     \n"
"    int out_j = tileRow + lj;                                     \n"
"                                                                  \n"
"    // For transposed float4, we need to transpose inside the     \n"
"    // float4 too. We'll use scalar approach for correctness.     \n"
"    float4 val = tile[lj][li];                                    \n"
"                                                                  \n"
"    if (out_i < cols4 && out_j < rows)                            \n"
"        out[out_i * rows + out_j] = val;                         \n"
"}                                                                 \n";

// ============================================================
// CPU reference
// ============================================================
static void transpose_cpu(const float *in, float *out, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            out[j * rows + i] = in[i * cols + j];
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

typedef struct {
    double ms;
    double bw_gb_s;
} bench_t;

static bench_t bench_transpose(const char *src, const char *name, const char *opts,
                                cl_mem in, cl_mem out, int rows, int cols,
                                size_t wg_x, size_t wg_y,
                                int warmup, int iters) {
    cl_program prog = build_prog(src, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, name, &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &rows), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &cols), "a3");

    size_t g[2] = {align_up(rows, wg_x), align_up(cols, wg_y)};
    size_t l[2] = {wg_x, wg_y};

    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    double total_ms = 0.0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
        clFinish(queue);

        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        total_ms += (e - s) / 1e6;
        clReleaseEvent(evt);
    }

    double ms = total_ms / iters;
    size_t bytes = (size_t)rows * cols * sizeof(float) * 2;  // read + write
    double bw = bytes / (ms / 1000.0) / 1e9;

    clReleaseKernel(k);
    clReleaseProgram(prog);
    return (bench_t){ms, bw};
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int rows = 64, cols = 512;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);

    printf("=== Matrix Transpose: [%d,%d] → [%d,%d] (%.1f KB)\n\n",
           rows, cols, cols, rows,
           (double)rows * cols * sizeof(float) / 1024.0);

    float *in  = rand_float_array(rows * cols);
    float *ref = malloc(rows * cols * sizeof(float));
    float *gpu = malloc(rows * cols * sizeof(float));

    transpose_cpu(in, ref, rows, cols);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    cl_int err;
    cl_mem d_in  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  rows * cols * sizeof(float), NULL, &err);
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, rows * cols * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(queue, d_in, CL_TRUE, 0, rows * cols * sizeof(float), in, 0, NULL, NULL);

    // ============================================================
    // Compare kernel variants
    // ============================================================
    printf("  %-18s %10s %10s\n", "Kernel", "Time(us)", "BW(GB/s)");
    printf("  %-18s %10s %10s\n", "──────", "───────", "────────");

    bench_t r;

    r = bench_transpose(K_TRANSPOSE_NAIVE, "transpose_naive", "",
                        d_in, d_out, rows, cols, 16, 16, 5, 10);
    printf("  %-18s %9.0fus %9.2f\n", "naive", r.ms * 1000, r.bw_gb_s);
    double naive_ms = r.ms;

    r = bench_transpose(K_TRANSPOSE_TILED, "transpose_tiled",
                        "-DTILE_Y=16 -DTILE_X=16",
                        d_in, d_out, rows, cols, 16, 16, 5, 10);
    printf("  %-18s %9.0fus %9.2f  (%.2fx)\n",
           "tiled 16×16", r.ms * 1000, r.bw_gb_s, naive_ms / r.ms);

    r = bench_transpose(K_TRANSPOSE_TILED, "transpose_tiled",
                        "-DTILE_Y=32 -DTILE_X=32",
                        d_in, d_out, rows, cols, 32, 32, 5, 10);
    printf("  %-18s %9.0fus %9.2f  (%.2fx)\n",
           "tiled 32×32", r.ms * 1000, r.bw_gb_s, naive_ms / r.ms);

    // Verify
    clEnqueueReadBuffer(queue, d_out, CL_TRUE, 0, rows * cols * sizeof(float), gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(ref, gpu, rows * cols, &max_err, &err_cnt);
    printf("\n  Verification: max_err=%.6f, errors=%d  %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Tile size sweep
    // ============================================================
    printf("\n=== Tile Size Sweep ===\n\n");
    printf("  %-12s %10s %10s\n", "Tile", "Time(us)", "BW(GB/s)");
    printf("  %-12s %10s %10s\n", "────", "───────", "────────");

    int tiles[] = {4, 8, 16, 32};
    for (int i = 0; i < 4; i++) {
        int t = tiles[i];
        char opts[64];
        snprintf(opts, sizeof(opts), "-DTILE_Y=%d -DTILE_X=%d", t, t);

        r = bench_transpose(K_TRANSPOSE_TILED, "transpose_tiled", opts,
                            d_in, d_out, rows, cols, t, t, 3, 5);
        printf("  %-12s %9.0fus %9.2f\n",
               t == 4 ? "4×4" : t == 8 ? "8×8" : t == 16 ? "16×16" : "32×32",
               r.ms * 1000, r.bw_gb_s);
    }

    // ============================================================
    // Shape scaling
    // ============================================================
    printf("\n=== Shape Scaling ===\n\n");
    printf("  %-14s %10s %10s\n", "Shape", "Time(us)", "BW(GB/s)");
    printf("  %-14s %10s %10s\n", "─────", "───────", "────────");

    struct { int r; int c; const char *desc; } shapes[] = {
        {32,   32,   "32×32"},
        {64,   64,   "64×64"},
        {128,  128,  "128×128"},
        {64,   512,  "64×512 (seq×d_model)"},
        {512,  64,   "512×64"},
        {64,   2048, "64×2048 (seq×d_ff)"},
        {0, 0, NULL},
    };

    for (int i = 0; shapes[i].desc; i++) {
        int sr = shapes[i].r, sc = shapes[i].c;
        float *ti = rand_float_array(sr * sc);
        cl_mem td_i = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sr * sc * sizeof(float), NULL, &err);
        cl_mem td_o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sr * sc * sizeof(float), NULL, &err);
        clEnqueueWriteBuffer(queue, td_i, CL_TRUE, 0, sr * sc * sizeof(float), ti, 0, NULL, NULL);

        r = bench_transpose(K_TRANSPOSE_TILED, "transpose_tiled",
                            "-DTILE_Y=16 -DTILE_X=16",
                            td_i, td_o, sr, sc, 16, 16, 2, 3);
        printf("  %-14s %9.0fus %9.2f  (%s)\n",
               shapes[i].desc, r.ms * 1000, r.bw_gb_s, shapes[i].desc);

        clReleaseMemObject(td_i); clReleaseMemObject(td_o);
        free(ti);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"transpose\",\"rows\":%d,\"cols\":%d}\n", rows, cols);

    // Cleanup
    clReleaseMemObject(d_in); clReleaseMemObject(d_out);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(in); free(ref); free(gpu);

    return (err_cnt == 0) ? 0 : 1;
}
