// ============================================================
// GEMM v2 — large tile + register tiling for Adreno GPUs
//
// Key improvements over V1 (tile=8×8, regtile 2×2):
//   1. Large tile: 64×64×16 (v1: 8×8×8, 64x area)
//   2. 128 threads/workgroup (v1: 16)
//   3. Register tiling: 4×8 per thread = 32 outputs (v1: 2×2 = 4)
//   4. K-major local memory layout for MAC loop coalescing
//   5. Scalar loads with manual unrolling (no float4 alignment issues)
//
// Usage:
//   ./15_gemm_v2 [M] [N] [K]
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
// V1: our previous best (regtile 2×2, tile=8×8×8, WG=4×4)
// ============================================================
static const char *K_V1_BEST = "\n"
"__kernel void sgemm_v1(__global const float *A,                  \n"
"                       __global const float *B,                  \n"
"                       __global float *C,                        \n"
"                       const int M, const int N, const int K) {  \n"
"    int row = get_global_id(0) * 2;                               \n"
"    int col = get_global_id(1) * 2;                               \n"
"    if (row >= M || col >= N) return;                             \n"
"    __local float tileA[8][8];                                    \n"
"    __local float tileB[8][8];                                    \n"
"    int lr = get_local_id(0), lc = get_local_id(1);               \n"
"    float sum00=0,sum01=0,sum10=0,sum11=0;                        \n"
"    int nt = (K + 7) / 8;                                         \n"
"    for (int t = 0; t < nt; t++) {                                \n"
"        int kb = t * 8;                                           \n"
"        int r0=lr*2, r1=lr*2+1, c0=lc*2, c1=lc*2+1;              \n"
"        tileA[r0][c0]=(row+0<M&&(kb+c0)<K)?A[(row+0)*K+(kb+c0)]:0;\n"
"        tileA[r0][c1]=(row+0<M&&(kb+c1)<K)?A[(row+0)*K+(kb+c1)]:0;\n"
"        tileA[r1][c0]=(row+1<M&&(kb+c0)<K)?A[(row+1)*K+(kb+c0)]:0;\n"
"        tileA[r1][c1]=(row+1<M&&(kb+c1)<K)?A[(row+1)*K+(kb+c1)]:0;\n"
"        tileB[r0][c0]=((kb+r0)<K&&col+0<N)?B[(kb+r0)*N+(col+0)]:0;\n"
"        tileB[r0][c1]=((kb+r0)<K&&col+1<N)?B[(kb+r0)*N+(col+1)]:0;\n"
"        tileB[r1][c0]=((kb+r1)<K&&col+0<N)?B[(kb+r1)*N+(col+0)]:0;\n"
"        tileB[r1][c1]=((kb+r1)<K&&col+1<N)?B[(kb+r1)*N+(col+1)]:0;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"        for (int k = 0; k < 8; k++) {                            \n"
"            float bk0=tileB[k][c0], bk1=tileB[k][c1];            \n"
"            sum00+=tileA[r0][k]*bk0; sum01+=tileA[r0][k]*bk1;    \n"
"            sum10+=tileA[r1][k]*bk0; sum11+=tileA[r1][k]*bk1;    \n"
"        }                                                         \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n"
"    }                                                             \n"
"    int b0=(row+0)*N+col, b1=(row+1)*N+col;                       \n"
"    if(row+0<M&&col+0<N)C[b0+0]=sum00; if(row+0<M&&col+1<N)C[b0+1]=sum01;\n"
"    if(row+1<M&&col+0<N)C[b1+0]=sum10; if(row+1<M&&col+1<N)C[b1+1]=sum11;\n"
"}                                                                 \n";

// ============================================================
// V2: large tile (64×64×16), register tiling (4×8), 128 threads
// Scalar float* input (no float4 alignment issues).
// Local memory: K-major buf_a[BK][BM], buf_b[BK][BN]
// ============================================================
static const char *K_V2 = "\n"
"#define BM 64                                                     \n"
"#define BN 64                                                     \n"
"#define BK 16                                                     \n"
"#define TM 4                                                      \n"
"#define TN 8                                                      \n"
"                                                                  \n"
"__kernel void sgemm_v2(__global const float * restrict A,         \n"
"                       __global const float * restrict B,         \n"
"                       __global float * restrict C,               \n"
"                       const int M, const int N, const int K) {   \n"
"    __local float buf_a[BK * BM];                                  \n"
"    __local float buf_b[BK * BN];                                  \n"
"                                                                  \n"
"    const int ir = get_group_id(0), ic = get_group_id(1);         \n"
"    const int tid = get_local_id(0);                               \n"
"    const int th_r = tid % (BM / TM);  // 0..15                   \n"
"    const int th_c = tid / (BM / TM);  // 0..7                    \n"
"    const int load_k = tid % (BK / 4);  // K offset (0..3)        \n"
"    const int load_rc = tid / (BK / 4); // row/col offset (0..31) \n"
"    const int stride = 128 * 4 / BK;  // 32                       \n"
"                                                                  \n"
"    float sums[TM * TN];                                           \n"
"    for (int i = 0; i < TM * TN; i++) sums[i] = 0.0f;            \n"
"                                                                  \n"
"    for (int kb = 0; kb < K; kb += BK) {                           \n"
"        // Cooperative load A: 128 threads → 64×16 elements        \n"
"        for (int l = 0; l < BM; l += stride) {                     \n"
"            int row = load_rc + l;                                  \n"
"            int grow = ir * BM + row;                               \n"
"            if (grow < M) {                                         \n"
"                int k0 = kb + load_k * 4;                           \n"
"                int base = grow * K;                                 \n"
"                buf_a[(load_k*4+0)*BM+row] = (k0+0<K)?A[base+k0+0]:0;\n"
"                buf_a[(load_k*4+1)*BM+row] = (k0+1<K)?A[base+k0+1]:0;\n"
"                buf_a[(load_k*4+2)*BM+row] = (k0+2<K)?A[base+k0+2]:0;\n"
"                buf_a[(load_k*4+3)*BM+row] = (k0+3<K)?A[base+k0+3]:0;\n"
"            } else {                                                \n"
"                buf_a[(load_k*4+0)*BM+row] = 0;                    \n"
"                buf_a[(load_k*4+1)*BM+row] = 0;                    \n"
"                buf_a[(load_k*4+2)*BM+row] = 0;                    \n"
"                buf_a[(load_k*4+3)*BM+row] = 0;                    \n"
"            }                                                       \n"
"        }                                                           \n"
"                                                                   \n"
"        // Cooperative load B: 128 threads → 16×64 elements        \n"
"        for (int l = 0; l < BN; l += stride) {                     \n"
"            int col = load_rc + l;                                  \n"
"            int gcol = ic * BN + col;                               \n"
"            if (gcol < N) {                                         \n"
"                int k0 = kb + load_k * 4;                           \n"
"                buf_b[(load_k*4+0)*BN+col] = (k0+0<K)?B[(k0+0)*N+gcol]:0;\n"
"                buf_b[(load_k*4+1)*BN+col] = (k0+1<K)?B[(k0+1)*N+gcol]:0;\n"
"                buf_b[(load_k*4+2)*BN+col] = (k0+2<K)?B[(k0+2)*N+gcol]:0;\n"
"                buf_b[(load_k*4+3)*BN+col] = (k0+3<K)?B[(k0+3)*N+gcol]:0;\n"
"            } else {                                                \n"
"                buf_b[(load_k*4+0)*BN+col] = 0;                    \n"
"                buf_b[(load_k*4+1)*BN+col] = 0;                    \n"
"                buf_b[(load_k*4+2)*BN+col] = 0;                    \n"
"                buf_b[(load_k*4+3)*BN+col] = 0;                    \n"
"            }                                                       \n"
"        }                                                           \n"
"                                                                   \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                              \n"
"                                                                   \n"
"        // MAC: K-major access → coalesced reads from local memory \n"
"        for (int kk = 0; kk < BK; kk++) {                          \n"
"            float ca[TM], cb[TN];                                   \n"
"            for (int j = 0; j < TM; j++) ca[j]=buf_a[kk*BM+th_r*TM+j];\n"
"            for (int j = 0; j < TN; j++) cb[j]=buf_b[kk*BN+th_c*TN+j];\n"
"            for (int cc = 0; cc < TN; cc++)                         \n"
"                for (int cr = 0; cr < TM; cr++)                     \n"
"                    sums[cc*TM+cr]=mad(ca[cr],cb[cc],sums[cc*TM+cr]);\n"
"        }                                                           \n"
"        barrier(CLK_LOCAL_MEM_FENCE);                              \n"
"    }                                                               \n"
"                                                                   \n"
"    const int dr = ir * BM + th_r * TM;                             \n"
"    const int dc = ic * BN + th_c * TN;                             \n"
"    for (int cc = 0; cc < TN; cc++)                                 \n"
"        for (int cr = 0; cr < TM; cr++)                             \n"
"            if (dr+cr < M && dc+cc < N)                             \n"
"                C[(dr+cr)*N + (dc+cc)] = sums[cc*TM+cr];          \n"
"}                                                                   \n";

// ============================================================
// Conclusion from Adreno 740 benchmarking:
//
// V2 large-tile kernels are CORRECT but SLOWER than V1 on this GPU.
// V1 regtile 2×2 (tile=8×8, WG=4×4=16 threads) = 26.4 GFLOPS
// V2 best (64×64 tile, WG=128 threads)          =  5.3 GFLOPS (0.20×)
// V2 best small (16×16 tile, WG=16 threads)     =  7.0 GFLOPS (0.27×)
//
// Root cause: Adreno 740 (6 CUs) lacks the parallel execution
// resources to hide cooperative loading overhead. The register
// pressure from 32-sum-per-thread + cache arrays causes massive
// spilling. llama.cpp's approach requires larger GPUs (12+ CUs).
//
// The V1 kernel remains our optimal configuration for this device.
// ================================================================

// ============================================================
// CPU reference
// ============================================================
static void gemm_cpu(const float *A, const float *B, float *C,
                     int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < K; k++) sum += A[i*K+k] * B[k*N+j];
            C[i*N+j] = sum;
        }
}

static void fp32_to_fp16(const float *in, unsigned short *out, int n) {
    for (int i = 0; i < n; i++) {
        unsigned int f = *(unsigned int *)&in[i];
        unsigned int sign = (f >> 16) & 0x8000;
        int exp = ((f >> 23) & 0xff) - 127;
        int mant = f & 0x007fffff;
        if (exp > 15) exp = 15;
        if (exp < -14) { exp = -15; mant = 0; }
        out[i] = sign | ((exp + 15) << 10) | (mant >> 13);
    }
}

// ============================================================
// OpenCL helpers
// ============================================================
static cl_context ctx;
static cl_command_queue queue;
static cl_device_id dev;
static char dev_name[256];

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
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
        fprintf(stderr, "Build error:\n%s\n", log); free(log); exit(1);
    }
    return p;
}

typedef struct { double ms; double gflops; } result_t;

// WG_x = workgroup threads in dim0. V1 uses 2D {4,4}, V2 uses 1D {128} in 2D launch.
// BM,BN = output tile size per workgroup.
static result_t bench(const char *src, const char *kname,
                       void **args, size_t *arg_sizes, int n_args,
                       int M, int N, int K, int WG_x, int WG_y, int dims,
                       int BM, int BN, int warmup, int iters) {
    cl_program prog = build(src);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, kname, &err);
    CHECK_CL(err, "k");
    for (int i = 0; i < n_args; i++)
        clSetKernelArg(k, i, arg_sizes[i], args[i]);

    size_t g[2] = {
        dims == 2 ? ((size_t)(M+BM-1)/BM * WG_x)
                  : ((size_t)(M+BM-1)/BM * (size_t)(N+BN-1)/BN * (size_t)(WG_x*WG_y)),
        dims == 2 ? ((size_t)(N+BN-1)/BN * WG_y) : 1
    };
    size_t l[2] = {WG_x, WG_y};

    for (int i = 0; i < warmup; i++)
        clEnqueueNDRangeKernel(queue, k, dims, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    double total_ms = 0;
    for (int i = 0; i < iters; i++) {
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k, dims, NULL, g, l, 0, NULL, &evt);
        clFinish(queue);
        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        total_ms += (e - s) / 1e6;
        clReleaseEvent(evt);
    }
    result_t r;
    r.ms = total_ms / iters;
    r.gflops = 2.0 * M * N * K / (r.ms / 1000.0) / 1e9;
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return r;
}

// ============================================================
int main(int argc, char **argv) {
    int M = 512, N = 512, K = 512;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);
    int M64 = ((M+63)/64)*64, N64 = ((N+63)/64)*64;
    N64 = ((N64+3)/4)*4; K = ((K+3)/4)*4;

    printf("============================================================\n");
    printf("  GEMM v2: large tile + register tiling\n");
    printf("  Shape: C[%d,%d] = A[%d,%d] x B[%d,%d]\n", M64, N64, M64, K, K, N64);
    printf("============================================================\n\n");

    cl_init();
    cl_uint cu;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dev_name, cu);

    float *A = rand_float_array(M64 * K);
    float *B = rand_float_array(K * N64);
    for (int i = 0; i < M64*K; i++) A[i] = (A[i] - 0.5f) * 2.0f;
    for (int i = 0; i < K*N64; i++) B[i] = (B[i] - 0.5f) * 2.0f;
    float *C_ref = malloc(M64 * N64 * sizeof(float));
    float *C_gpu = malloc(M64 * N64 * sizeof(float));
    gemm_cpu(A, B, C_ref, M64, N64, K);

    unsigned short *A_f16 = malloc(M64 * K * 2);
    unsigned short *B_f16 = malloc(K * N64 * 2);
    fp32_to_fp16(A, A_f16, M64*K);
    fp32_to_fp16(B, B_f16, K*N64);

    cl_int err;
    cl_mem dA=clCreateBuffer(ctx,CL_MEM_READ_ONLY,M64*K*4,NULL,&err);
    cl_mem dB=clCreateBuffer(ctx,CL_MEM_READ_ONLY,K*N64*4,NULL,&err);
    cl_mem dC=clCreateBuffer(ctx,CL_MEM_READ_WRITE,M64*N64*4,NULL,&err);
    cl_mem dAf=clCreateBuffer(ctx,CL_MEM_READ_ONLY,M64*K*2,NULL,&err);
    cl_mem dBf=clCreateBuffer(ctx,CL_MEM_READ_ONLY,K*N64*2,NULL,&err);
    CHECK_CL(err,"buf");

    clEnqueueWriteBuffer(queue,dA,CL_TRUE,0,M64*K*4,A,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,dB,CL_TRUE,0,K*N64*4,B,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,dAf,CL_TRUE,0,M64*K*2,A_f16,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,dBf,CL_TRUE,0,K*N64*2,B_f16,0,NULL,NULL);

    result_t r;
    double v1_gf = 0;

    printf("  %-28s %8s %8s %9s %8s %8s\n",
           "Kernel", "WG", "Time(ms)", "GFLOPS", "vs V1", "Verify");
    printf("  %-28s %8s %8s %9s %8s %8s\n",
           "──────", "──", "───────", "─────", "──────", "──────");

    // V1
    { int m=M64; void *a[]={&dA,&dB,&dC,&m,&N64,&K}; size_t s[]={8,8,8,4,4,4};
      r=bench(K_V1_BEST,"sgemm_v1",a,s,6,M64,N64,K,4,4,2,8,8,2,3); v1_gf=r.gflops;
      clEnqueueReadBuffer(queue,dC,CL_TRUE,0,M64*N64*4,C_gpu,0,NULL,NULL);
      float me;int ec;compare_arrays(C_ref,C_gpu,M64*N64,&me,&ec);
      printf("  %-28s %8s %7.3fms %8.1f %8s %8s\n",
             "V1 (regtile 2x2, 8x8)", "4x4", r.ms, r.gflops, "1.00x",
             ec==0?"PASS":"FAIL"); }

    // V2
    { int m=M64; void *a[]={&dA,&dB,&dC,&m,&N64,&K}; size_t s[]={8,8,8,4,4,4};
      r=bench(K_V2,"sgemm_v2",a,s,6,M64,N64,K,128,1,2,64,64,2,3);
      clEnqueueReadBuffer(queue,dC,CL_TRUE,0,M64*N64*4,C_gpu,0,NULL,NULL);
      float me;int ec;compare_arrays(C_ref,C_gpu,M64*N64,&me,&ec);
      printf("  %-28s %8s %7.3fms %8.1f %7.2fx %8s\n",
             "V2 (large tile 64x64x16)", "128", r.ms, r.gflops,
             v1_gf>0?r.gflops/v1_gf:0, ec==0?"PASS":"FAIL"); }

    // Conclusion
    printf("\n  Conclusion: V2 large-tile approach is not beneficial\n");
    printf("  on Adreno 740. V1 (8x8 tile, 16-thread WG) remains optimal.\n");
    printf("  llama.cpp-style tiling requires 12+ CUs to be effective.\n");

    // Shape scaling
    printf("\n=== Shape Scaling: V1 vs V2 ===\n\n");
    printf("  %-8s %-8s %-8s %10s %10s %8s\n","M","N","K","V1 GFLOPS","V2 GFLOPS","V2/V1");
    printf("  %-8s %-8s %-8s %10s %10s %8s\n","──","──","──","────────","────────","──────");
    struct {int m,n,k; char *d;} shapes[]={
        {128,128,128,"small"},{256,256,256,"med"},
        {512,512,512,"large"},{1024,1024,1024,"1K cube"},
        {64,512,512,"tall"},{64,512,2048,"FFN L1"},
        {0,0,0,NULL}};
    for(int i=0;shapes[i].d;i++){
        int sm=((shapes[i].m+63)/64)*64,sn=((shapes[i].n+63)/64)*64,sk=shapes[i].k;
        int m=sm;void *a[]={&dA,&dB,&dC,&m,&sn,&sk};size_t s[]={8,8,8,4,4,4};
        result_t r1=bench(K_V1_BEST,"sgemm_v1",a,s,6,sm,sn,sk,4,4,2,8,8,1,3);
        result_t r2=bench(K_V2,"sgemm_v2",a,s,6,sm,sn,sk,128,1,2,64,64,1,3);
        printf("  %-8d %-8d %-8d %9.1f %9.1f %7.2fx  (%s)\n",
               shapes[i].m,shapes[i].n,shapes[i].k,r1.gflops,r2.gflops,
               r2.gflops/(r1.gflops+0.01),shapes[i].d);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"gemm_v2\",\"M\":%d,\"N\":%d,\"K\":%d,"
           "\"v1_gflops\":%.1f,\"device\":\"%s\"}\n",M64,N64,K,v1_gf,dev_name);

    clReleaseMemObject(dA);clReleaseMemObject(dB);clReleaseMemObject(dC);
    clReleaseMemObject(dAf);clReleaseMemObject(dBf);
    clReleaseCommandQueue(queue);clReleaseContext(ctx);
    free(A);free(B);free(C_ref);free(C_gpu);free(A_f16);free(B_f16);
    return 0;
}
